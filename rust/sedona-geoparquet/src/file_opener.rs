// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
use std::{collections::HashMap, fmt, sync::Arc};

use arrow_array::{Array, RecordBatch};
use arrow_schema::{DataType, SchemaRef};
use datafusion::datasource::{listing::PartitionedFile, physical_plan::parquet::ParquetAccessPlan};
use datafusion::physical_expr_common::physical_expr::snapshot_physical_expr;
use datafusion_common::{
    Result,
    cast::{as_binary_array, as_binary_view_array, as_large_binary_array},
    exec_err,
};
use datafusion_datasource::{
    FileRange,
    morsel::{Morsel, MorselPlan, MorselPlanner, Morselizer},
};
use datafusion_datasource_parquet::{RowGroupAccessPlanFilter, metadata::DFParquetMetadata};
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_plan::metrics::{
    ExecutionPlanMetricsSet, MetricBuilder, MetricType, MetricValue, PruningMetrics,
};
use futures::StreamExt;
use object_store::ObjectStore;
use parquet::{
    arrow::arrow_reader::{RowSelection, RowSelector},
    basic::LogicalType,
    file::{
        metadata::{PageIndexPolicy, ParquetMetaData, RowGroupMetaData},
        page_index::{column_index::ColumnIndexMetaData, offset_index::OffsetIndexMetaData},
        statistics::Statistics,
    },
    geospatial::statistics::GeospatialStatistics,
};
use sedona_expr::{
    spatial_filter::{SpatialFilter, SpatialFilterFactory, TableGeoStatistics},
    statistics::GeoStatistics,
};
use sedona_geometry::{
    bounding_box::BoundingBox,
    bounds::WkbBounder2DFactory,
    interval::{Interval, IntervalTrait},
    types::{GeometryTypeAndDimensions, GeometryTypeAndDimensionsSet},
};
use sedona_schema::{datatypes::SedonaType, matchers::ArgMatcher};

use crate::{
    metadata::{GeoParquetColumnEncoding, GeoParquetMetadata},
    options::TableGeoParquetOptions,
};

#[derive(Clone)]
pub(crate) struct GeoParquetFileOpenerMetrics {
    /// How many file ranges are pruned or matched by [`SpatialFilter`]
    ///
    /// Note on "file range": an opener may read only part of a file rather than the
    /// entire file; that portion is referred to as the "file range". See [`PartitionedFile`]
    /// for details.
    files_ranges_spatial_pruned: PruningMetrics,
    /// How many row groups are pruned or matched by [`SpatialFilter`]
    ///
    /// Note: row groups skipped during the file-level pruning step are not counted
    /// again here.
    row_groups_spatial_pruned: PruningMetrics,
    /// How many data pages (or aligned row spans across bbox covering columns)
    /// are pruned or matched by [`SpatialFilter`]
    ///
    /// Note: pages in row groups skipped during file-level or row-group-level
    /// pruning are not counted again here.
    pages_spatial_pruned: PruningMetrics,
}

impl GeoParquetFileOpenerMetrics {
    pub fn new(execution_plan_global_metrics: &ExecutionPlanMetricsSet) -> Self {
        let files_ranges_spatial_pruned = PruningMetrics::new();
        MetricBuilder::new(execution_plan_global_metrics)
            .with_type(MetricType::Summary)
            .build(MetricValue::PruningMetrics {
                name: "files_ranges_spatial_pruned".into(),
                pruning_metrics: files_ranges_spatial_pruned.clone(),
            });

        let row_groups_spatial_pruned = PruningMetrics::new();
        MetricBuilder::new(execution_plan_global_metrics)
            .with_type(MetricType::Summary)
            .build(MetricValue::PruningMetrics {
                name: "row_groups_spatial_pruned".into(),
                pruning_metrics: row_groups_spatial_pruned.clone(),
            });

        let pages_spatial_pruned = PruningMetrics::new();
        MetricBuilder::new(execution_plan_global_metrics)
            .with_type(MetricType::Summary)
            .build(MetricValue::PruningMetrics {
                name: "pages_spatial_pruned".into(),
                pruning_metrics: pages_spatial_pruned.clone(),
            });

        Self {
            files_ranges_spatial_pruned,
            row_groups_spatial_pruned,
            pages_spatial_pruned,
        }
    }
}

/// Geo-aware wrapper around a native Parquet [`Morselizer`].
///
/// GeoParquet needs the footer before it can apply its spatial row-group pruning.
/// The first planner therefore represents that metadata I/O phase. Once complete,
/// it attaches the resulting [`ParquetAccessPlan`] to the file and delegates all
/// subsequent morsel planning to Parquet's native implementation.
pub(crate) struct GeoParquetMorselizer {
    pub inner: Arc<dyn Morselizer>,
    pub object_store: Arc<dyn ObjectStore>,
    pub metadata_size_hint: Option<usize>,
    pub predicate: Option<Arc<dyn PhysicalExpr>>,
    pub file_schema: SchemaRef,
    pub enable_pruning: bool,
    pub enable_page_index: bool,
    pub metrics: GeoParquetFileOpenerMetrics,
    pub options: TableGeoParquetOptions,
    pub metadata_cache: Option<Arc<FileMetadataCache>>,
    pub bounder_factory: WkbBounder2DFactory,
}

impl fmt::Debug for GeoParquetMorselizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeoParquetMorselizer")
            .finish_non_exhaustive()
    }
}

impl Morselizer for GeoParquetMorselizer {
    fn plan_file(&self, file: PartitionedFile) -> Result<Box<dyn MorselPlanner>> {
        Ok(Box::new(GeoParquetMetadataPlanner {
            inner: self.inner.clone(),
            file: Some(file),
            object_store: self.object_store.clone(),
            metadata_size_hint: self.metadata_size_hint,
            predicate: self.predicate.clone(),
            file_schema: self.file_schema.clone(),
            enable_pruning: self.enable_pruning,
            enable_page_index: self.enable_page_index,
            metrics: self.metrics.clone(),
            options: self.options.clone(),
            metadata_cache: self.metadata_cache.clone(),
            bounder_factory: self.bounder_factory.clone(),
        }))
    }
}

struct GeoParquetMetadataPlanner {
    inner: Arc<dyn Morselizer>,
    file: Option<PartitionedFile>,
    object_store: Arc<dyn ObjectStore>,
    metadata_size_hint: Option<usize>,
    predicate: Option<Arc<dyn PhysicalExpr>>,
    file_schema: SchemaRef,
    enable_pruning: bool,
    enable_page_index: bool,
    metrics: GeoParquetFileOpenerMetrics,
    options: TableGeoParquetOptions,
    metadata_cache: Option<Arc<FileMetadataCache>>,
    bounder_factory: WkbBounder2DFactory,
}

impl fmt::Debug for GeoParquetMetadataPlanner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeoParquetMetadataPlanner")
            .finish_non_exhaustive()
    }
}

impl MorselPlanner for GeoParquetMetadataPlanner {
    fn plan(mut self: Box<Self>) -> Result<Option<MorselPlan>> {
        let file = self
            .file
            .take()
            .expect("GeoParquet planner may only be planned once");
        Ok(Some(MorselPlan::new().with_pending_planner(async move {
            let page_index_policy = if !self.enable_page_index {
                Some(PageIndexPolicy::Skip)
            } else if self.enable_pruning && self.predicate.is_some() {
                Some(PageIndexPolicy::Optional)
            } else {
                None
            };
            let parquet_metadata = DFParquetMetadata::new(&self.object_store, &file.object_meta)
                .with_metadata_size_hint(self.metadata_size_hint)
                .with_file_metadata_cache(self.metadata_cache)
                .with_page_index_policy(page_index_policy)
                .fetch_metadata()
                .await?;
            let mut access_plan = ParquetAccessPlan::new_all(parquet_metadata.num_row_groups());
            let metadata = GeoParquetMetadata::try_from_parquet_metadata(
                &parquet_metadata,
                self.options.geometry_columns.inner(),
            )?;

            if self.enable_pruning
                && let (Some(predicate), Some(metadata)) =
                    (self.predicate.as_ref(), metadata.as_ref())
            {
                // Resolve dynamic filters (e.g., pushed down from a join) to their
                // current value so that a filter updated before this file is opened
                // can prune it.
                let predicate = snapshot_physical_expr(Arc::clone(predicate))?;
                let spatial_filter = SpatialFilterFactory::default()
                    .with_bounder_factory(self.bounder_factory.clone())
                    .try_from_expr(&predicate)?;
                filter_access_plan_using_geoparquet_file_metadata(
                    &self.file_schema,
                    &mut access_plan,
                    &spatial_filter,
                    metadata,
                    &self.metrics,
                )?;
                if !access_plan.row_group_indexes().is_empty() {
                    // The GeoParquetMetadata refers to bbox covering columns as e.g.
                    // {"xmin": ["bbox", "xmin"]}, so resolve them once to flattened leaf indices.
                    let covering_specs =
                        parse_column_coverings(&self.file_schema, &parquet_metadata, metadata)?;
                    let has_covering = covering_specs.iter().any(|spec| spec.is_some());
                    if has_covering {
                        filter_access_plan_using_geoparquet_covering(
                            &self.file_schema,
                            &mut access_plan,
                            &spatial_filter,
                            &covering_specs,
                            &parquet_metadata,
                            &self.metrics,
                        )?;
                    }
                    filter_access_plan_using_native_geostats(
                        &mut access_plan,
                        &spatial_filter,
                        &parquet_metadata,
                        &self.metrics,
                    )?;
                    if self.enable_page_index && has_covering {
                        filter_access_plan_using_geoparquet_covering_pages(
                            &self.file_schema,
                            &mut access_plan,
                            &spatial_filter,
                            &covering_specs,
                            &parquet_metadata,
                            &self.metrics,
                            file.range.as_ref(),
                        )?;
                    }
                }
            }

            let validation_columns = if self.options.validate {
                metadata
                    .as_ref()
                    .map(|metadata| wkb_validation_columns(&self.file_schema, metadata))
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let planner = self.inner.plan_file(file.with_extension(access_plan))?;
            Ok(Box::new(GeoParquetValidationPlanner::new(
                planner,
                Arc::new(validation_columns),
            )) as Box<dyn MorselPlanner>)
        })))
    }
}

struct GeoParquetValidationPlanner {
    inner: Box<dyn MorselPlanner>,
    validation_columns: Arc<Vec<(usize, String)>>,
}

impl GeoParquetValidationPlanner {
    fn new(inner: Box<dyn MorselPlanner>, validation_columns: Arc<Vec<(usize, String)>>) -> Self {
        Self {
            inner,
            validation_columns,
        }
    }
}

impl fmt::Debug for GeoParquetValidationPlanner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeoParquetValidationPlanner")
            .finish_non_exhaustive()
    }
}

impl MorselPlanner for GeoParquetValidationPlanner {
    fn plan(self: Box<Self>) -> Result<Option<MorselPlan>> {
        let Some(mut plan) = self.inner.plan()? else {
            return Ok(None);
        };
        let columns = self.validation_columns;
        let morsels = plan
            .take_morsels()
            .into_iter()
            .map(|inner| {
                Box::new(GeoParquetValidationMorsel {
                    inner,
                    validation_columns: columns.clone(),
                }) as Box<dyn Morsel>
            })
            .collect();
        let planners = plan
            .take_ready_planners()
            .into_iter()
            .map(|inner| Box::new(Self::new(inner, columns.clone())) as Box<dyn MorselPlanner>)
            .collect();
        let pending = plan.take_pending_planner();
        let mut wrapped = MorselPlan::new()
            .with_morsels(morsels)
            .with_planners(planners);
        if let Some(pending) = pending {
            wrapped.set_pending_planner(async move {
                let inner = pending.await?;
                Ok(Box::new(Self::new(inner, columns)) as Box<dyn MorselPlanner>)
            });
        }
        Ok(Some(wrapped))
    }
}

struct GeoParquetValidationMorsel {
    inner: Box<dyn Morsel>,
    validation_columns: Arc<Vec<(usize, String)>>,
}

impl fmt::Debug for GeoParquetValidationMorsel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeoParquetValidationMorsel")
            .finish_non_exhaustive()
    }
}

impl Morsel for GeoParquetValidationMorsel {
    fn into_stream(self: Box<Self>) -> futures::stream::BoxStream<'static, Result<RecordBatch>> {
        if self.validation_columns.is_empty() {
            return self.inner.into_stream();
        }
        let columns = self.validation_columns;
        Box::pin(self.inner.into_stream().map(move |result| {
            let batch = result?;
            validate_wkb_batch(&batch, &columns)?;
            Ok(batch)
        }))
    }
}

fn wkb_validation_columns(
    file_schema: &SchemaRef,
    metadata: &GeoParquetMetadata,
) -> Vec<(usize, String)> {
    file_schema
        .fields()
        .iter()
        .enumerate()
        .filter_map(|(column_index, field)| {
            metadata
                .columns
                .get(field.name())
                .and_then(|column_metadata| {
                    if matches!(column_metadata.encoding, GeoParquetColumnEncoding::WKB) {
                        Some((column_index, field.name().clone()))
                    } else {
                        None
                    }
                })
        })
        .collect()
}

fn validate_wkb_batch(batch: &RecordBatch, validation_columns: &[(usize, String)]) -> Result<()> {
    for (column_index, column_name) in validation_columns {
        let column = batch.column(*column_index);
        validate_wkb_array(column.as_ref(), column_name)?;
    }
    Ok(())
}

fn validate_wkb_array(array: &dyn Array, column_name: &str) -> Result<()> {
    match array.data_type() {
        DataType::Binary => {
            let array = as_binary_array(array)?;
            validate_wkb_values(array.iter(), column_name)?;
        }
        DataType::LargeBinary => {
            let array = as_large_binary_array(array)?;
            validate_wkb_values(array.iter(), column_name)?;
        }
        DataType::BinaryView => {
            let array = as_binary_view_array(array)?;
            validate_wkb_values(array.iter(), column_name)?;
        }
        other => {
            return exec_err!(
                "Expected Binary/LargeBinary/BinaryView storage for WKB validation in column '{}' but got {}",
                column_name,
                other
            );
        }
    }

    Ok(())
}

fn validate_wkb_values<'a>(
    values: impl IntoIterator<Item = Option<&'a [u8]>>,
    column_name: &str,
) -> Result<()> {
    for (row_index, maybe_wkb) in values.into_iter().enumerate() {
        if let Some(wkb_bytes) = maybe_wkb
            && let Err(e) = wkb::reader::read_wkb(wkb_bytes)
        {
            return exec_err!(
                "WKB validation failed for column '{}' at row {}: {}",
                column_name,
                row_index,
                e
            );
        }
    }

    Ok(())
}

/// Filter an access plan using the GeoParquet file metadata
///
/// Inspects the GeoParquetMetadata for a bbox at the column metadata level
/// and skips all row groups in the file if the spatial_filter evaluates to false.
fn filter_access_plan_using_geoparquet_file_metadata(
    file_schema: &SchemaRef,
    access_plan: &mut ParquetAccessPlan,
    spatial_filter: &SpatialFilter,
    metadata: &GeoParquetMetadata,
    metrics: &GeoParquetFileOpenerMetrics,
) -> Result<()> {
    let column_geo_stats = geoparquet_file_geo_stats(file_schema, metadata)?;
    let table_geo_stats =
        TableGeoStatistics::try_from_stats_and_schema(&column_geo_stats, file_schema)?;
    if !spatial_filter.evaluate(&table_geo_stats)? {
        metrics.files_ranges_spatial_pruned.add_pruned(1);
        for i in access_plan.row_group_indexes() {
            access_plan.skip(i);
        }
    } else {
        metrics.files_ranges_spatial_pruned.add_matched(1);
    }

    Ok(())
}

/// Filter an access plan using the GeoParquet bbox covering, if present
///
/// Iterates through an existing access plan and skips row groups based on
/// the statistics of bbox columns (if specified in the GeoParquet column metadata).
fn filter_access_plan_using_geoparquet_covering(
    file_schema: &SchemaRef,
    access_plan: &mut ParquetAccessPlan,
    spatial_filter: &SpatialFilter,
    covering_specs: &[Option<[usize; 4]>],
    parquet_metadata: &ParquetMetaData,
    metrics: &GeoParquetFileOpenerMetrics,
) -> Result<()> {
    let row_group_indices_to_scan = access_plan.row_group_indexes();

    // What we're about to do is a bit of work, so skip it if we can.
    if row_group_indices_to_scan.is_empty() {
        return Ok(());
    }

    // Iterate through the row groups
    for i in row_group_indices_to_scan {
        // Generate row group statistics based on the covering statistics
        let row_group_column_geo_stats =
            row_group_covering_geo_stats(parquet_metadata.row_group(i), covering_specs);
        let row_group_geo_stats = TableGeoStatistics::try_from_stats_and_schema(
            &row_group_column_geo_stats,
            file_schema,
        )?;

        // Evaluate predicate!
        if !spatial_filter.evaluate(&row_group_geo_stats)? {
            metrics.row_groups_spatial_pruned.add_pruned(1);
            access_plan.skip(i);
        } else {
            metrics.row_groups_spatial_pruned.add_matched(1);
        }
    }

    Ok(())
}

/// Return whether `filter` can ever evaluate to `false` solely from XY bbox
/// bounds on columns satisfying `has_xy_covering`.
fn spatial_filter_uses_xy_bounds(
    filter: &SpatialFilter,
    has_xy_covering: &impl Fn(&str) -> bool,
) -> bool {
    match filter {
        SpatialFilter::Intersects(column, _) | SpatialFilter::Covers(column, _, _) => {
            has_xy_covering(column.name())
        }
        SpatialFilter::LiteralFalse => true,
        SpatialFilter::HasZ(_) | SpatialFilter::Unknown => false,
        SpatialFilter::And(lhs, rhs) => {
            spatial_filter_uses_xy_bounds(lhs, has_xy_covering)
                || spatial_filter_uses_xy_bounds(rhs, has_xy_covering)
        }
        SpatialFilter::Or(lhs, rhs) => {
            spatial_filter_uses_xy_bounds(lhs, has_xy_covering)
                && spatial_filter_uses_xy_bounds(rhs, has_xy_covering)
        }
    }
}

/// Filter pages within surviving row groups using GeoParquet bbox covering page indexes.
///
/// Each covering leaf column (`xmin`, `ymin`, `xmax`, `ymax`) may have independent
/// page boundaries in Parquet. This partitions each row group at the union of all
/// page boundaries across active covering columns so every evaluated row span is
/// strictly contained within a single page of each leaf column. Any missing,
/// mismatched, non-monotonic, null-page, non-finite, or inverted bound fails open
/// (keeps the affected rows).
fn filter_access_plan_using_geoparquet_covering_pages(
    file_schema: &SchemaRef,
    access_plan: &mut ParquetAccessPlan,
    spatial_filter: &SpatialFilter,
    covering_specs: &[Option<[usize; 4]>],
    parquet_metadata: &ParquetMetaData,
    metrics: &GeoParquetFileOpenerMetrics,
    file_range: Option<&FileRange>,
) -> Result<()> {
    if !spatial_filter_uses_xy_bounds(spatial_filter, &|_| true) {
        return Ok(());
    }

    if let Some(range) = file_range {
        let current = std::mem::replace(access_plan, ParquetAccessPlan::new_all(0));
        let mut filter = RowGroupAccessPlanFilter::new(current);
        filter.prune_by_range(parquet_metadata.row_groups(), range);
        *access_plan = filter.build();
    }

    let row_group_indices_to_scan = access_plan.row_group_indexes();
    if row_group_indices_to_scan.is_empty() {
        return Ok(());
    }

    let Some(all_column_indexes) = parquet_metadata.column_index() else {
        return Ok(());
    };
    let Some(all_offset_indexes) = parquet_metadata.offset_index() else {
        return Ok(());
    };

    for rg_idx in row_group_indices_to_scan {
        let Some(rg_column_indexes) = all_column_indexes.get(rg_idx) else {
            continue;
        };
        let Some(rg_offset_indexes) = all_offset_indexes.get(rg_idx) else {
            continue;
        };
        let Ok(num_rows) = usize::try_from(parquet_metadata.row_group(rg_idx).num_rows()) else {
            continue;
        };
        if num_rows == 0 {
            continue;
        }

        // Collect validated per-leaf page bounds for each geometry column that has
        // usable page indexes for all 4 bbox leaves in this row group.
        let active_coverings: Vec<(&str, [Vec<PageBound>; 4])> = file_schema
            .fields()
            .iter()
            .zip(covering_specs.iter())
            .filter_map(|(field, maybe_indices)| {
                let indices = (*maybe_indices)?;
                let bounds = [
                    covering_column_page_bounds(
                        rg_column_indexes.get(indices[0])?,
                        rg_offset_indexes.get(indices[0])?,
                        num_rows,
                    )?,
                    covering_column_page_bounds(
                        rg_column_indexes.get(indices[1])?,
                        rg_offset_indexes.get(indices[1])?,
                        num_rows,
                    )?,
                    covering_column_page_bounds(
                        rg_column_indexes.get(indices[2])?,
                        rg_offset_indexes.get(indices[2])?,
                        num_rows,
                    )?,
                    covering_column_page_bounds(
                        rg_column_indexes.get(indices[3])?,
                        rg_offset_indexes.get(indices[3])?,
                        num_rows,
                    )?,
                ];
                Some((field.name().as_str(), bounds))
            })
            .collect();

        if active_coverings.is_empty()
            || !spatial_filter_uses_xy_bounds(spatial_filter, &|name| {
                active_coverings.iter().any(|(col, _)| *col == name)
            })
        {
            continue;
        }

        let (selectors, matched_spans, pruned_spans, selected_rows) =
            evaluate_covering_page_spans(spatial_filter, &active_coverings, num_rows)?;

        metrics.pages_spatial_pruned.add_matched(matched_spans);
        metrics.pages_spatial_pruned.add_pruned(pruned_spans);

        if pruned_spans == 0 {
            continue;
        }
        if selected_rows == 0 {
            access_plan.skip(rg_idx);
        } else {
            access_plan.scan_selection(rg_idx, RowSelection::from(selectors));
        }
    }

    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct PageBound {
    start_row: usize,
    end_row: usize,
    min_max: Option<(f64, f64)>,
}

/// Extract validated page row intervals and `(min, max)` bounds for one bbox leaf column.
///
/// Returns `None` if the column index is missing/unsupported, lengths disagree,
/// or page offsets are empty, out of bounds, or not strictly increasing.
fn covering_column_page_bounds(
    column_index: &ColumnIndexMetaData,
    offset_index: &OffsetIndexMetaData,
    num_rows: usize,
) -> Option<Vec<PageBound>> {
    let locations = offset_index.page_locations();
    let num_pages = locations.len();
    if num_pages == 0 || num_rows == 0 {
        return None;
    }

    // Validate page locations first so subsequent accesses are guaranteed in range
    // and partition [0, num_rows) without gaps, overlaps, or split rows.
    let mut starts = Vec::with_capacity(num_pages);
    for (i, loc) in locations.iter().enumerate() {
        let start = usize::try_from(loc.first_row_index).ok()?;
        if i == 0 {
            if start != 0 {
                return None;
            }
        } else if start <= starts[i - 1] {
            return None;
        }
        if start >= num_rows {
            return None;
        }
        starts.push(start);
    }

    let mut bounds = Vec::with_capacity(num_pages);
    match column_index {
        ColumnIndexMetaData::FLOAT(idx) => {
            if idx.num_pages() != num_pages as u64
                || idx.min_values().len() != num_pages
                || idx.max_values().len() != num_pages
            {
                return None;
            }
            for i in 0..num_pages {
                let end_row = starts.get(i + 1).copied().unwrap_or(num_rows);
                let min_max = if idx.is_null_page(i) {
                    None
                } else {
                    valid_covering_min_max(idx.min_values()[i] as f64, idx.max_values()[i] as f64)
                };
                bounds.push(PageBound {
                    start_row: starts[i],
                    end_row,
                    min_max,
                });
            }
        }
        ColumnIndexMetaData::DOUBLE(idx) => {
            if idx.num_pages() != num_pages as u64
                || idx.min_values().len() != num_pages
                || idx.max_values().len() != num_pages
            {
                return None;
            }
            for i in 0..num_pages {
                let end_row = starts.get(i + 1).copied().unwrap_or(num_rows);
                let min_max = if idx.is_null_page(i) {
                    None
                } else {
                    valid_covering_min_max(idx.min_values()[i], idx.max_values()[i])
                };
                bounds.push(PageBound {
                    start_row: starts[i],
                    end_row,
                    min_max,
                });
            }
        }
        _ => return None,
    }

    Some(bounds)
}

fn valid_covering_min_max(lo: f64, hi: f64) -> Option<(f64, f64)> {
    if lo.is_finite() && hi.is_finite() && lo <= hi {
        Some((lo, hi))
    } else {
        None
    }
}

fn bbox_from_covering_bounds(
    xmin: Option<(f64, f64)>,
    ymin: Option<(f64, f64)>,
    xmax: Option<(f64, f64)>,
    ymax: Option<(f64, f64)>,
) -> Option<BoundingBox> {
    let (xmin, ymin, xmax, ymax) = (xmin?, ymin?, xmax?, ymax?);
    if xmin.0.is_finite()
        && xmax.1.is_finite()
        && ymin.0.is_finite()
        && ymax.1.is_finite()
        && xmin.0 <= xmax.1
        && ymin.0 <= ymax.1
    {
        Some(BoundingBox::xy((xmin.0, xmax.1), (ymin.0, ymax.1)))
    } else {
        None
    }
}

/// Partition `[0, num_rows)` across the union of all page boundaries of active
/// covering columns, evaluate `spatial_filter` on each elementary row span, and
/// return coalesced [`RowSelector`]s along with `(matched, pruned, selected_rows)`.
fn evaluate_covering_page_spans(
    spatial_filter: &SpatialFilter,
    active_coverings: &[(&str, [Vec<PageBound>; 4])],
    num_rows: usize,
) -> Result<(Vec<RowSelector>, usize, usize, usize)> {
    let mut boundaries: Vec<usize> = Vec::new();
    for (_, leaves) in active_coverings {
        for leaf in leaves {
            for page in leaf {
                boundaries.push(page.start_row);
            }
        }
    }
    boundaries.push(num_rows);
    boundaries.sort_unstable();
    boundaries.dedup();

    let mut cursors: Vec<[usize; 4]> = vec![[0; 4]; active_coverings.len()];
    let mut selectors: Vec<RowSelector> = Vec::new();
    let mut matched_spans = 0usize;
    let mut pruned_spans = 0usize;
    let mut selected_rows = 0usize;

    for span in boundaries.windows(2) {
        let start = span[0];
        let end = span[1];
        let span_rows = end - start;

        let mut stats_by_name = HashMap::with_capacity(active_coverings.len());
        for (col_idx, (field_name, leaves)) in active_coverings.iter().enumerate() {
            let mut leaf_bounds = [None; 4];
            for k in 0..4 {
                let leaf = &leaves[k];
                let cursor = &mut cursors[col_idx][k];
                while *cursor + 1 < leaf.len() && leaf[*cursor].end_row <= start {
                    *cursor += 1;
                }
                leaf_bounds[k] = leaf[*cursor].min_max;
            }
            if let Some(bbox) = bbox_from_covering_bounds(
                leaf_bounds[0],
                leaf_bounds[1],
                leaf_bounds[2],
                leaf_bounds[3],
            ) {
                stats_by_name.insert(
                    (*field_name).to_string(),
                    GeoStatistics::unspecified().with_bbox(Some(bbox)),
                );
            }
        }

        let keep = spatial_filter.evaluate(&TableGeoStatistics::ByName(stats_by_name))?;
        if keep {
            matched_spans += 1;
            selected_rows += span_rows;
        } else {
            pruned_spans += 1;
        }

        let skip = !keep;
        if let Some(last) = selectors.last_mut()
            && last.skip == skip
        {
            last.row_count += span_rows;
        } else {
            selectors.push(if skip {
                RowSelector::skip(span_rows)
            } else {
                RowSelector::select(span_rows)
            });
        }
    }

    Ok((selectors, matched_spans, pruned_spans, selected_rows))
}

/// Filter an access plan using the Parquet GeoStatistics, if present
///
/// Iterates through an existing access plan and skips row groups based on
/// the Parquet format GeoStatistics (i.e., Geometry/Geography Parquet types).
fn filter_access_plan_using_native_geostats(
    access_plan: &mut ParquetAccessPlan,
    spatial_filter: &SpatialFilter,
    parquet_metadata: &ParquetMetaData,
    metrics: &GeoParquetFileOpenerMetrics,
) -> Result<()> {
    let row_group_indices_to_scan = access_plan.row_group_indexes();

    // What we're about to do is a bit of work, so skip it if we can.
    if row_group_indices_to_scan.is_empty() {
        return Ok(());
    }

    // Collect the file's top-level native geometry or geography columns as
    // (file field name, leaf column index). The file's column order and column
    // set may differ from the table schema, so statistics are keyed by name.
    let parquet_schema = parquet_metadata.file_metadata().schema_descr();
    let top_level_fields = parquet_schema.root_schema().get_fields();
    let native_geo_columns = top_level_column_indices(parquet_metadata)
        .into_iter()
        .zip(top_level_fields)
        .filter(|(column_index, _)| {
            matches!(
                parquet_schema.column(*column_index).logical_type_ref(),
                Some(LogicalType::Geometry(_)) | Some(LogicalType::Geography(_))
            )
        })
        .map(|(column_index, field)| (field.name(), column_index))
        .collect::<Vec<_>>();

    // If there are no native geometry or geography columns, don't iterate through
    // the row groups. This has the side-effect of ensuring the row_groups_spatial_pruned
    // matched count is not double counted except in the rare case where we prune
    // based on both.
    if native_geo_columns.is_empty() {
        return Ok(());
    }

    // Iterate through the row groups
    for i in row_group_indices_to_scan {
        let row_group_geo_stats =
            row_group_native_geo_stats(parquet_metadata.row_group(i), &native_geo_columns);

        // Evaluate predicate!
        if !spatial_filter.evaluate(&row_group_geo_stats)? {
            metrics.row_groups_spatial_pruned.add_pruned(1);
            access_plan.skip(i);
        } else {
            metrics.row_groups_spatial_pruned.add_matched(1);
        }
    }

    Ok(())
}

/// Calculates a Vec of [GeoStatistics] based on GeoParquet file-level metadata
///
/// Each element is either a [GeoStatistics] populated with a [BoundingBox]
/// or [GeoStatistics::unspecified], which is a value that will ensure that
/// any spatial predicate that references those statistics will evaluate to
/// true.
fn geoparquet_file_geo_stats(
    file_schema: &SchemaRef,
    metadata: &GeoParquetMetadata,
) -> Result<Vec<GeoStatistics>> {
    file_schema
        .fields()
        .iter()
        .map(|field| -> Result<GeoStatistics> {
            // If this column is in the GeoParquet metadata, construct actual statistics
            // (otherwise, construct unspecified statistics)
            if let Some(column_metadata) = metadata.columns.get(field.name()) {
                Ok(column_metadata.to_geo_statistics())
            } else {
                Ok(GeoStatistics::unspecified())
            }
        })
        .collect()
}

/// Calculates a Vec of [GeoStatistics] based on GeoParquet covering columns
///
/// Each element is either a [GeoStatistics] populated with a [BoundingBox]
/// or [GeoStatistics::unspecified], which is a value that will ensure that
/// any spatial predicate that references those statistics will evaluate to
/// true.
fn row_group_covering_geo_stats(
    row_group_metadata: &RowGroupMetaData,
    covering_specs: &[Option<[usize; 4]>],
) -> Vec<GeoStatistics> {
    covering_specs
        .iter()
        .map(|covering_column_indices| {
            if let Some(indices) = covering_column_indices {
                let stats = indices
                    .map(|j| row_group_metadata.column(j).statistics())
                    .map(|maybe_stats| match maybe_stats {
                        Some(stats) => column_stats_min_max(stats),
                        None => None,
                    });
                match (stats[0], stats[1], stats[2], stats[3]) {
                    (Some(xmin), Some(ymin), Some(xmax), Some(ymax)) => {
                        GeoStatistics::unspecified()
                            .with_bbox(Some(BoundingBox::xy((xmin.0, xmax.1), (ymin.0, ymax.1))))
                    }
                    _ => GeoStatistics::unspecified(),
                }
            } else {
                GeoStatistics::unspecified()
            }
        })
        .collect()
}

/// Parse raw Parquet Statistics into a (min, max) tuple
///
/// If statistics are present, are exact, and are of the appropriate type,
/// return a tuple of the min, max values. Returns `None` otherwise.
fn column_stats_min_max(stats: &Statistics) -> Option<(f64, f64)> {
    match stats {
        Statistics::Float(value_statistics) => {
            if value_statistics.min_is_exact() && value_statistics.max_is_exact() {
                // *_is_exact() checks that values are present so we can unwrap them
                Some((
                    *value_statistics.min_opt().unwrap() as f64,
                    *value_statistics.max_opt().unwrap() as f64,
                ))
            } else {
                None
            }
        }
        Statistics::Double(value_statistics) => {
            if value_statistics.min_is_exact() && value_statistics.max_is_exact() {
                Some((
                    *value_statistics.min_opt().unwrap(),
                    *value_statistics.max_opt().unwrap(),
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Calculates column indices for xmin, xmax, ymin, and ymax
///
/// We need to build a map from Vec<String> (i.e., ["bbox", "xmin"]) to column integers,
/// because that is how column statistics are retrieved from a row group.
/// Nested column statistics aren't handled by arrow-rs or datafusion:
/// (e.g. https://github.com/apache/arrow-rs/pull/7365), but we might need to do this
/// anyway.
fn parse_column_coverings(
    file_schema: &SchemaRef,
    parquet_metadata: &ParquetMetaData,
    metadata: &GeoParquetMetadata,
) -> Result<Vec<Option<[usize; 4]>>> {
    let mut column_index_map: HashMap<Vec<String>, usize> = HashMap::new();
    let schema_descr = parquet_metadata.file_metadata().schema_descr();
    for (i, col) in schema_descr.columns().iter().enumerate() {
        let path_vec = col.path().parts().to_vec();
        column_index_map.insert(path_vec, i);
    }

    file_schema
        .fields()
        .iter()
        .map(|field| -> Result<_> {
            if !metadata.columns.contains_key(field.name()) {
                return Ok(None);
            }

            if let Some(covering_spec) = metadata.bbox_covering(Some(field.name()))? {
                let indices = [
                    covering_spec.xmin,
                    covering_spec.ymin,
                    covering_spec.xmax,
                    covering_spec.ymax,
                ]
                .map(|path| column_index_map.get(&path));

                match (indices[0], indices[1], indices[2], indices[3]) {
                    (Some(xmin), Some(ymin), Some(xmax), Some(ymax)) => {
                        Ok(Some([*xmin, *ymin, *xmax, *ymax]))
                    }
                    _ => Ok(None),
                }
            } else {
                Ok(None)
            }
        })
        .collect()
}

/// Calculates [TableGeoStatistics] based on Parquet-native GeoStatistics
///
/// Statistics are keyed by the file's column names. Each named column gets a
/// [GeoStatistics] populated from its native statistics or
/// [GeoStatistics::unspecified] if it has none; columns not listed are treated
/// as unspecified when the predicate is evaluated.
fn row_group_native_geo_stats(
    row_group_metadata: &RowGroupMetaData,
    columns: &[(&str, usize)],
) -> TableGeoStatistics {
    let stats = columns
        .iter()
        .map(|(name, column_index)| {
            let native_geo_stats_opt = row_group_metadata.column(*column_index).geo_statistics();
            let geo_stats = native_geo_stats_opt
                .map(parquet_geo_stats_to_sedona_geo_stats)
                .unwrap_or(GeoStatistics::unspecified());
            (name.to_string(), geo_stats)
        })
        .collect();
    TableGeoStatistics::ByName(stats)
}

/// Convert Parquet [GeospatialStatistics] into Sedona [GeoStatistics]
///
/// This also sanity checks the Parquet statistics for non-finite or non-sensical
/// ranges, treating the information as unknown if it fails the sanity check.
fn parquet_geo_stats_to_sedona_geo_stats(
    parquet_geo_stats: &GeospatialStatistics,
) -> GeoStatistics {
    let mut out = GeoStatistics::unspecified();

    if let Some(native_bbox) = parquet_geo_stats.bounding_box() {
        let x_range = (native_bbox.get_xmin(), native_bbox.get_xmax());
        let y_range = (native_bbox.get_ymin(), native_bbox.get_ymax());
        let z_range = match (native_bbox.get_zmin(), native_bbox.get_zmax()) {
            (Some(lo), Some(hi)) => Some(Interval::new(lo, hi)),
            _ => None,
        };
        let m_range = match (native_bbox.get_mmin(), native_bbox.get_mmax()) {
            (Some(lo), Some(hi)) => Some(Interval::new(lo, hi)),
            _ => None,
        };

        let bbox = BoundingBox::xyzm(x_range, y_range, z_range, m_range);

        // Sanity check the bbox statistics. If the sanity check fails, don't set
        // a bounding box for pruning. Note that the x width can be < 0 (wraparound).
        let mut bbox_is_valid =
            bbox.x().width().is_finite() && bbox.y().width().is_finite() && bbox.y().width() >= 0.0;
        if let Some(z) = bbox.z() {
            bbox_is_valid = bbox_is_valid && z.width().is_finite() && z.width() >= 0.0;
        }
        if let Some(m) = bbox.m() {
            bbox_is_valid = bbox_is_valid && m.width().is_finite() && m.width() >= 0.0;
        }

        if bbox_is_valid {
            out = out.with_bbox(Some(bbox));
        }
    }

    if let Some(native_geometry_types) = parquet_geo_stats.geospatial_types() {
        let mut geometry_types = GeometryTypeAndDimensionsSet::new();
        let mut geometry_types_valid = true;
        for wkb_id in native_geometry_types {
            if *wkb_id < 0 {
                geometry_types_valid = false;
                break;
            }

            match GeometryTypeAndDimensions::try_from_wkb_id(*wkb_id as u32) {
                Ok(type_and_dim) => geometry_types.insert_or_ignore(&type_and_dim),
                Err(_) => {
                    geometry_types_valid = false;
                    break;
                }
            }
        }

        if !geometry_types.is_empty() && geometry_types_valid {
            out = out.with_geometry_types(Some(geometry_types))
        }
    }

    out
}

/// Calculates column indices for the top-level fields of the Parquet file
///
/// We need to build a list of top-level indices, where the indices refer to the
/// flattened list of columns (e.g., `.column(i)` in row group metadata). Each
/// top-level field contributes the index of its first leaf, so a nested field
/// (several leaves) keeps its place and the list lines up with the file's
/// top-level fields.
fn top_level_column_indices(parquet_metadata: &ParquetMetaData) -> Vec<usize> {
    let mut top_level_indices = Vec::new();
    let schema_descr = parquet_metadata.file_metadata().schema_descr();
    for i in 0..schema_descr.num_columns() {
        if schema_descr.get_column_root_idx(i) == top_level_indices.len() {
            top_level_indices.push(i);
        }
    }

    top_level_indices
}

/// Returns true if there are any fields with GeoArrow metadata
///
/// This is used to defer to the parent implementation if there is no
/// geometry present in the data source.
pub fn storage_schema_contains_geo(schema: &SchemaRef) -> bool {
    let matcher = ArgMatcher::is_geometry_or_geography();
    for field in schema.fields() {
        match SedonaType::from_storage_field(field) {
            Ok(sedona_type) => {
                if matcher.match_type(&sedona_type) {
                    return true;
                }
            }
            Err(_) => return false,
        }
    }

    false
}

#[cfg(test)]
mod test {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, BinaryArray, BinaryViewArray, Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_physical_expr::expressions::Column;
    use parquet::{
        arrow::ArrowSchemaConverter,
        file::{
            metadata::{
                ColumnChunkMetaData, FileMetaData, ParquetMetaDataBuilder, RowGroupMetaData,
            },
            statistics::ValueStatistics,
        },
    };
    use sedona_schema::datatypes::{WKB_GEOGRAPHY, WKB_GEOMETRY};

    use super::*;

    #[test]
    fn file_stats() {
        let file_schema = Schema::new(vec![
            Field::new("not_geo", DataType::Binary, true),
            WKB_GEOMETRY.to_storage_field("some_geo", true).unwrap(),
        ]);

        let geoparquet_metadata_with_stats = GeoParquetMetadata::try_new(
            r#"{
                "columns": {
                    "some_geo": {
                        "encoding": "WKB",
                        "geometry_types": ["Point Z", "Linestring ZM"],
                        "bbox": [1.0, 2.0, 3.0, 4.0]
                    }
                },
                "version": "1.1.0",
                "primary_column": "some_geo"
            }"#,
        )
        .unwrap();

        let geoparquet_metadata_without_stats = GeoParquetMetadata::try_new(
            r#"{
                "columns": {
                    "some_geo": {
                        "encoding": "WKB",
                        "geometry_types": []
                    }
                },
                "version": "1.1.0",
                "primary_column": "some_geo"
            }"#,
        )
        .unwrap();

        assert_eq!(
            geoparquet_file_geo_stats(&file_schema.clone().into(), &geoparquet_metadata_with_stats)
                .unwrap(),
            vec![
                GeoStatistics::unspecified(),
                GeoStatistics::unspecified()
                    .with_bbox(Some(BoundingBox::xy((1.0, 3.0), (2.0, 4.0))))
                    .try_with_str_geometry_types(Some(&["Point Z", "Linestring ZM"]))
                    .unwrap()
            ]
        );

        assert_eq!(
            geoparquet_file_geo_stats(
                &file_schema.clone().into(),
                &geoparquet_metadata_without_stats
            )
            .unwrap(),
            vec![GeoStatistics::unspecified(), GeoStatistics::unspecified()]
        );
    }

    #[test]
    fn row_group_stats() {
        let file_schema = file_schema_with_covering();
        let parquet_schema = Arc::new(
            ArrowSchemaConverter::new()
                .convert(file_schema.as_ref())
                .unwrap(),
        );
        let covering_specs = [None, Some([2, 3, 4, 5]), None];

        let row_group_metadata_without_covering_stats =
            RowGroupMetaData::builder(parquet_schema.clone())
                .set_column_metadata(
                    (0..6)
                        .map(|i| {
                            ColumnChunkMetaData::builder(parquet_schema.column(i))
                                .build()
                                .unwrap()
                        })
                        .collect(),
                )
                .build()
                .unwrap();

        assert_eq!(
            row_group_covering_geo_stats(
                &row_group_metadata_without_covering_stats,
                &covering_specs
            ),
            vec![
                GeoStatistics::unspecified(),
                GeoStatistics::unspecified(),
                GeoStatistics::unspecified()
            ]
        );

        let xmin_stats = Statistics::Double(ValueStatistics::new(
            Some(-2.0),
            Some(-1.0),
            None,
            None,
            false,
        ));
        let ymin_stats = Statistics::Double(ValueStatistics::new(
            Some(0.0),
            Some(1.0),
            None,
            None,
            false,
        ));
        let xmax_stats = Statistics::Double(ValueStatistics::new(
            Some(2.0),
            Some(3.0),
            None,
            None,
            false,
        ));
        let ymax_stats = Statistics::Double(ValueStatistics::new(
            Some(4.0),
            Some(5.0),
            None,
            None,
            false,
        ));

        let row_group_metadata_with_covering_stats =
            RowGroupMetaData::builder(parquet_schema.clone())
                .add_column_metadata(
                    ColumnChunkMetaData::builder(parquet_schema.column(0))
                        .build()
                        .unwrap(),
                )
                .add_column_metadata(
                    ColumnChunkMetaData::builder(parquet_schema.column(1))
                        .build()
                        .unwrap(),
                )
                .add_column_metadata(
                    ColumnChunkMetaData::builder(parquet_schema.column(2))
                        .set_statistics(xmin_stats)
                        .build()
                        .unwrap(),
                )
                .add_column_metadata(
                    ColumnChunkMetaData::builder(parquet_schema.column(3))
                        .set_statistics(ymin_stats)
                        .build()
                        .unwrap(),
                )
                .add_column_metadata(
                    ColumnChunkMetaData::builder(parquet_schema.column(4))
                        .set_statistics(xmax_stats)
                        .build()
                        .unwrap(),
                )
                .add_column_metadata(
                    ColumnChunkMetaData::builder(parquet_schema.column(5))
                        .set_statistics(ymax_stats)
                        .build()
                        .unwrap(),
                )
                .build()
                .unwrap();

        assert_eq!(
            row_group_covering_geo_stats(&row_group_metadata_with_covering_stats, &covering_specs),
            vec![
                GeoStatistics::unspecified(),
                GeoStatistics::unspecified()
                    .with_bbox(Some(BoundingBox::xy((-2.0, 3.0), (0.0, 5.0)))),
                GeoStatistics::unspecified()
            ]
        );
    }

    #[test]
    fn native_geo_stats_nested_column_before_geometry() {
        // Parquet columns: not_geo (0), bbox.xmin..bbox.ymax (1..=4), some_geo (5)
        let file_schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("not_geo", DataType::Binary, true),
            Field::new(
                "bbox",
                DataType::Struct(
                    vec![
                        Field::new("xmin", DataType::Float64, true),
                        Field::new("ymin", DataType::Float64, true),
                        Field::new("xmax", DataType::Float64, true),
                        Field::new("ymax", DataType::Float64, true),
                    ]
                    .into(),
                ),
                true,
            ),
            WKB_GEOMETRY.to_storage_field("some_geo", true).unwrap(),
        ]));
        let parquet_schema = Arc::new(
            ArrowSchemaConverter::new()
                .convert(file_schema.as_ref())
                .unwrap(),
        );

        let mut columns: Vec<_> = (0..5)
            .map(|i| {
                ColumnChunkMetaData::builder(parquet_schema.column(i))
                    .build()
                    .unwrap()
            })
            .collect();
        columns.push(
            ColumnChunkMetaData::builder(parquet_schema.column(5))
                .set_geo_statistics(Box::new(GeospatialStatistics::new(
                    Some(parquet::geospatial::bounding_box::BoundingBox::new(
                        1.0, 2.0, 3.0, 4.0,
                    )),
                    None,
                )))
                .build()
                .unwrap(),
        );
        let row_group_metadata = RowGroupMetaData::builder(parquet_schema.clone())
            .set_column_metadata(columns)
            .build()
            .unwrap();
        let parquet_metadata = ParquetMetaDataBuilder::new(FileMetaData::new(
            0,
            0,
            None,
            None,
            parquet_schema.clone(),
            None,
        ))
        .add_row_group(row_group_metadata)
        .build();

        // One index per top-level field; the struct contributes its first leaf
        let indices = top_level_column_indices(&parquet_metadata);
        assert_eq!(indices, vec![0, 1, 5]);

        // some_geo resolves to leaf 5, so its bbox (x 1..2, y 3..4) prunes a
        // window it doesn't intersect and keeps one it does
        let metrics = GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new());
        let mut access_plan = ParquetAccessPlan::new_all(1);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::Intersects(
                Column::new("some_geo", 2),
                BoundingBox::xy((10.0, 11.0), (10.0, 11.0)),
            ),
            &parquet_metadata,
            &metrics,
        )
        .unwrap();
        assert_eq!(access_plan.row_group_indexes(), Vec::<usize>::new());

        let mut access_plan = ParquetAccessPlan::new_all(1);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::Intersects(
                Column::new("some_geo", 2),
                BoundingBox::xy((1.5, 1.6), (3.5, 3.6)),
            ),
            &parquet_metadata,
            &metrics,
        )
        .unwrap();
        assert_eq!(access_plan.row_group_indexes(), vec![0]);
    }

    #[test]
    fn native_geo_stats_file_column_order_differs_from_table() {
        // Table schema is (id, geom, other_geom); the file stores (id, other_geom, geom)
        let file_schema = Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            WKB_GEOMETRY.to_storage_field("other_geom", true).unwrap(),
            WKB_GEOMETRY.to_storage_field("geom", true).unwrap(),
        ]);
        let parquet_schema = Arc::new(ArrowSchemaConverter::new().convert(&file_schema).unwrap());
        assert!(matches!(
            parquet_schema.column(2).logical_type_ref(),
            Some(LogicalType::Geometry(_))
        ));

        // Row group 0: geom near the origin, other_geom far away. Row group 1: the reverse.
        let row_group_0 = RowGroupMetaData::builder(parquet_schema.clone())
            .set_column_metadata(vec![
                ColumnChunkMetaData::builder(parquet_schema.column(0))
                    .build()
                    .unwrap(),
                ColumnChunkMetaData::builder(parquet_schema.column(1))
                    .set_geo_statistics(Box::new(GeospatialStatistics::new(
                        Some(parquet::geospatial::bounding_box::BoundingBox::new(
                            100.0, 101.0, 100.0, 101.0,
                        )),
                        None,
                    )))
                    .build()
                    .unwrap(),
                ColumnChunkMetaData::builder(parquet_schema.column(2))
                    .set_geo_statistics(Box::new(GeospatialStatistics::new(
                        Some(parquet::geospatial::bounding_box::BoundingBox::new(
                            0.0, 1.0, 0.0, 1.0,
                        )),
                        None,
                    )))
                    .build()
                    .unwrap(),
            ])
            .build()
            .unwrap();
        let row_group_1 = RowGroupMetaData::builder(parquet_schema.clone())
            .set_column_metadata(vec![
                ColumnChunkMetaData::builder(parquet_schema.column(0))
                    .build()
                    .unwrap(),
                ColumnChunkMetaData::builder(parquet_schema.column(1))
                    .set_geo_statistics(Box::new(GeospatialStatistics::new(
                        Some(parquet::geospatial::bounding_box::BoundingBox::new(
                            0.0, 1.0, 0.0, 1.0,
                        )),
                        None,
                    )))
                    .build()
                    .unwrap(),
                ColumnChunkMetaData::builder(parquet_schema.column(2))
                    .set_geo_statistics(Box::new(GeospatialStatistics::new(
                        Some(parquet::geospatial::bounding_box::BoundingBox::new(
                            100.0, 101.0, 100.0, 101.0,
                        )),
                        None,
                    )))
                    .build()
                    .unwrap(),
            ])
            .build()
            .unwrap();
        let parquet_metadata = ParquetMetaDataBuilder::new(FileMetaData::new(
            0,
            0,
            None,
            None,
            parquet_schema.clone(),
            None,
        ))
        .add_row_group(row_group_0)
        .add_row_group(row_group_1)
        .build();

        // geom is column 1 of the table but column 2 of the file
        let mut access_plan = ParquetAccessPlan::new_all(2);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::Intersects(
                Column::new("geom", 1),
                BoundingBox::xy((-1.0, 2.0), (-1.0, 2.0)),
            ),
            &parquet_metadata,
            &GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new()),
        )
        .unwrap();
        assert_eq!(access_plan.row_group_indexes(), vec![0]);
    }

    #[test]
    fn native_geo_stats_file_missing_table_column() {
        // Table schema is (id, added, geom); the file was written before `added` existed
        let file_schema = Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            WKB_GEOMETRY.to_storage_field("geom", true).unwrap(),
        ]);
        let parquet_schema = Arc::new(ArrowSchemaConverter::new().convert(&file_schema).unwrap());

        let row_group_0 = RowGroupMetaData::builder(parquet_schema.clone())
            .set_column_metadata(vec![
                ColumnChunkMetaData::builder(parquet_schema.column(0))
                    .build()
                    .unwrap(),
                ColumnChunkMetaData::builder(parquet_schema.column(1))
                    .set_geo_statistics(Box::new(GeospatialStatistics::new(
                        Some(parquet::geospatial::bounding_box::BoundingBox::new(
                            0.0, 1.0, 0.0, 1.0,
                        )),
                        None,
                    )))
                    .build()
                    .unwrap(),
            ])
            .build()
            .unwrap();
        let row_group_1 = RowGroupMetaData::builder(parquet_schema.clone())
            .set_column_metadata(vec![
                ColumnChunkMetaData::builder(parquet_schema.column(0))
                    .build()
                    .unwrap(),
                ColumnChunkMetaData::builder(parquet_schema.column(1))
                    .set_geo_statistics(Box::new(GeospatialStatistics::new(
                        Some(parquet::geospatial::bounding_box::BoundingBox::new(
                            100.0, 101.0, 100.0, 101.0,
                        )),
                        None,
                    )))
                    .build()
                    .unwrap(),
            ])
            .build()
            .unwrap();
        let parquet_metadata = ParquetMetaDataBuilder::new(FileMetaData::new(
            0,
            0,
            None,
            None,
            parquet_schema.clone(),
            None,
        ))
        .add_row_group(row_group_0)
        .add_row_group(row_group_1)
        .build();

        // geom is column 2 of the table but the file has only two columns
        let mut access_plan = ParquetAccessPlan::new_all(2);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::Intersects(
                Column::new("geom", 2),
                BoundingBox::xy((-1.0, 2.0), (-1.0, 2.0)),
            ),
            &parquet_metadata,
            &GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new()),
        )
        .unwrap();
        assert_eq!(access_plan.row_group_indexes(), vec![0]);
    }

    #[test]
    fn column_stats() {
        // Good: Double + both min and max present
        assert_eq!(
            column_stats_min_max(&Statistics::Double(ValueStatistics::new(
                Some(-1.0),
                Some(1.0),
                None,
                None,
                false
            ))),
            Some((-1.0, 1.0))
        );

        // Good: Float + both min and max present
        assert_eq!(
            column_stats_min_max(&Statistics::Float(ValueStatistics::new(
                Some(-1.0),
                Some(1.0),
                None,
                None,
                false
            ))),
            Some((-1.0, 1.0))
        );

        // Bad: Double with no min value
        assert_eq!(
            column_stats_min_max(&Statistics::Double(ValueStatistics::new(
                None,
                Some(1.0),
                None,
                None,
                false
            ))),
            None
        );

        // Bad: Double with no max value
        assert_eq!(
            column_stats_min_max(&Statistics::Double(ValueStatistics::new(
                Some(-1.0),
                None,
                None,
                None,
                false
            ))),
            None
        );

        // Bad: Float with no min value
        assert_eq!(
            column_stats_min_max(&Statistics::Float(ValueStatistics::new(
                None,
                Some(1.0),
                None,
                None,
                false
            ))),
            None
        );

        // Bad: Float with no max value
        assert_eq!(
            column_stats_min_max(&Statistics::Float(ValueStatistics::new(
                Some(-1.0),
                None,
                None,
                None,
                false
            ))),
            None
        );

        // Bad: not Float or Double
        assert_eq!(
            column_stats_min_max(&Statistics::Int32(ValueStatistics::new(
                Some(-1),
                Some(1),
                None,
                None,
                false
            ))),
            None
        );
    }

    #[test]
    fn parse_coverings() {
        let geoparquet_metadata_without_covering = GeoParquetMetadata::try_new(
            r#"{
                "columns": {
                    "some_geo": {
                        "encoding": "WKB",
                        "geometry_types": []
                    }
                },
                "version": "1.1.0",
                "primary_column": "some_geo"
            }"#,
        )
        .unwrap();

        let geoparquet_metadata_with_invalid_covering = GeoParquetMetadata::try_new(
            r#"{
                "columns": {
                    "some_geo": {
                        "encoding": "WKB",
                        "geometry_types": [],
                        "covering": {
                            "bbox": {
                                "xmin": ["column_that_does_not_exist", "xmin"],
                                "ymin": ["column_that_does_not_exist", "ymin"],
                                "xmax": ["column_that_does_not_exist", "xmax"],
                                "ymax": ["column_that_does_not_exist", "ymax"]
                            }
                        }
                    }
                },
                "version": "1.1.0",
                "primary_column": "some_geo"
            }"#,
        )
        .unwrap();

        let parquet_schema = ArrowSchemaConverter::new()
            .convert(file_schema_with_covering().as_ref())
            .unwrap();
        let parquet_file_metadata =
            FileMetaData::new(0, 0, None, None, Arc::new(parquet_schema), None);
        let parquet_metadata = ParquetMetaDataBuilder::new(parquet_file_metadata).build();

        // Should return the correct (flattened) indices
        assert_eq!(
            parse_column_coverings(
                &file_schema_with_covering(),
                &parquet_metadata,
                &geoparquet_metadata_with_covering()
            )
            .unwrap(),
            vec![None, Some([2, 3, 4, 5]), None]
        );

        // If there is no covering in the GeoParquet metadata, should return all Nones
        assert_eq!(
            parse_column_coverings(
                &file_schema_with_covering(),
                &parquet_metadata,
                &geoparquet_metadata_without_covering
            )
            .unwrap(),
            vec![None, None, None]
        );

        // If there is a covering in the GeoParquet metadata but the columns don't exist,
        // we should also return all Nones
        // If there is no covering in the GeoParquet metadata, should return all Nones
        assert_eq!(
            parse_column_coverings(
                &file_schema_with_covering(),
                &parquet_metadata,
                &geoparquet_metadata_with_invalid_covering
            )
            .unwrap(),
            vec![None, None, None]
        );
    }

    #[test]
    fn schema_contains_geo() {
        let other_field = Field::new("not_geo", arrow_schema::DataType::Binary, true);
        let geometry_field = WKB_GEOMETRY.to_storage_field("geom", true).unwrap();
        let geography_field = WKB_GEOGRAPHY.to_storage_field("geog", true).unwrap();

        assert!(!storage_schema_contains_geo(&Schema::new([]).into()));
        assert!(!storage_schema_contains_geo(
            &Schema::new(vec![other_field.clone()]).into()
        ));

        assert!(storage_schema_contains_geo(
            &Schema::new(vec![geometry_field.clone()]).into()
        ));
        assert!(storage_schema_contains_geo(
            &Schema::new(vec![geography_field.clone()]).into()
        ));
    }

    #[test]
    fn parquet_geo_stats_empty() {
        let parquet_stats = GeospatialStatistics::new(None, None);
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        assert_eq!(result, GeoStatistics::unspecified());
    }

    #[test]
    fn parquet_geo_stats_valid_bbox_xy() {
        let parquet_stats = GeospatialStatistics::new(
            Some(parquet::geospatial::bounding_box::BoundingBox::new(
                -180.0, 180.0, -90.0, 90.0,
            )),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        assert_eq!(
            result,
            GeoStatistics::unspecified()
                .with_bbox(Some(BoundingBox::xy((-180.0, 180.0), (-90.0, 90.0))))
        );
    }

    #[test]
    fn parquet_geo_stats_valid_bbox_xyz() {
        let parquet_stats = GeospatialStatistics::new(
            Some(
                parquet::geospatial::bounding_box::BoundingBox::new(-180.0, 180.0, -90.0, 90.0)
                    .with_zrange(0.0, 1000.0),
            ),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        let expected_bbox = BoundingBox::xyzm(
            (-180.0, 180.0),
            (-90.0, 90.0),
            Some(Interval::new(0.0, 1000.0)),
            None,
        );
        assert_eq!(
            result,
            GeoStatistics::unspecified().with_bbox(Some(expected_bbox))
        );
    }

    #[test]
    fn parquet_geo_stats_valid_bbox_xyzm() {
        let parquet_stats = GeospatialStatistics::new(
            Some(
                parquet::geospatial::bounding_box::BoundingBox::new(-180.0, 180.0, -90.0, 90.0)
                    .with_zrange(0.0, 1000.0)
                    .with_mrange(0.0, 100.0),
            ),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        let expected_bbox = BoundingBox::xyzm(
            (-180.0, 180.0),
            (-90.0, 90.0),
            Some(Interval::new(0.0, 1000.0)),
            Some(Interval::new(0.0, 100.0)),
        );
        assert_eq!(
            result,
            GeoStatistics::unspecified().with_bbox(Some(expected_bbox))
        );
    }

    #[test]
    fn parquet_geo_stats_invalid_bbox_infinite_x() {
        let parquet_stats = GeospatialStatistics::new(
            Some(parquet::geospatial::bounding_box::BoundingBox::new(
                f64::NEG_INFINITY,
                f64::INFINITY,
                -90.0,
                90.0,
            )),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Should return unspecified because x width is not finite
        assert_eq!(result.bbox(), None);
    }

    #[test]
    fn parquet_geo_stats_invalid_bbox_nan_x() {
        let parquet_stats = GeospatialStatistics::new(
            Some(parquet::geospatial::bounding_box::BoundingBox::new(
                f64::NAN,
                f64::NAN,
                -90.0,
                90.0,
            )),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Should return unspecified because x width is not finite
        assert_eq!(result.bbox(), None);
    }

    #[test]
    fn parquet_geo_stats_invalid_bbox_infinite_y() {
        let parquet_stats = GeospatialStatistics::new(
            Some(parquet::geospatial::bounding_box::BoundingBox::new(
                -180.0,
                180.0,
                f64::NEG_INFINITY,
                f64::INFINITY,
            )),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Should return unspecified because y width is not finite
        assert_eq!(result.bbox(), None);
    }

    #[test]
    fn parquet_geo_stats_invalid_bbox_negative_y_width() {
        let parquet_stats = GeospatialStatistics::new(
            Some(parquet::geospatial::bounding_box::BoundingBox::new(
                -180.0, 180.0, 1.0, -1.0,
            )),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Should return unspecified because y width is less than zero
        assert_eq!(result.bbox(), None);
    }

    #[test]
    fn parquet_geo_stats_invalid_bbox_infinite_z() {
        let parquet_stats = GeospatialStatistics::new(
            Some(
                parquet::geospatial::bounding_box::BoundingBox::new(-180.0, 180.0, -90.0, 90.0)
                    .with_zrange(f64::NEG_INFINITY, f64::INFINITY),
            ),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Should return unspecified because z width is not finite
        assert_eq!(result.bbox(), None);
    }

    #[test]
    fn parquet_geo_stats_invalid_bbox_negative_z_width() {
        let parquet_stats = GeospatialStatistics::new(
            Some(
                parquet::geospatial::bounding_box::BoundingBox::new(-180.0, 180.0, -90.0, 90.0)
                    .with_zrange(100.0, -100.0),
            ),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Should return unspecified because z width is less than 0
        assert_eq!(result.bbox(), None);
    }

    #[test]
    fn parquet_geo_stats_invalid_bbox_infinite_m() {
        let parquet_stats = GeospatialStatistics::new(
            Some(
                parquet::geospatial::bounding_box::BoundingBox::new(-180.0, 180.0, -90.0, 90.0)
                    .with_mrange(f64::NEG_INFINITY, f64::INFINITY),
            ),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Should return unspecified because m width is not finite
        assert_eq!(result.bbox(), None);
    }

    #[test]
    fn parquet_geo_stats_invalid_bbox_negative_m_width() {
        let parquet_stats = GeospatialStatistics::new(
            Some(
                parquet::geospatial::bounding_box::BoundingBox::new(-180.0, 180.0, -90.0, 90.0)
                    .with_mrange(50.0, -50.0),
            ),
            None,
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Should return unspecified because m width is less than 0
        assert_eq!(result.bbox(), None);
    }

    #[test]
    fn parquet_geo_stats_valid_geometry_types() {
        let parquet_stats = GeospatialStatistics::new(None, Some(vec![1, 2, 3]));
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        assert!(result.geometry_types().is_some());
    }

    #[test]
    fn parquet_geo_stats_invalid_geometry_types_negative() {
        let parquet_stats = GeospatialStatistics::new(None, Some(vec![1, -1, 3]));
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Should return unspecified geometry types because of negative value
        assert_eq!(result.geometry_types(), None);
    }

    #[test]
    fn parquet_geo_stats_invalid_geometry_types_unknown_wkb_id() {
        let parquet_stats = GeospatialStatistics::new(None, Some(vec![1, 999999]));
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Should return unspecified geometry types because of unknown WKB id
        assert_eq!(result.geometry_types(), None);
    }

    #[test]
    fn parquet_geo_stats_empty_geometry_types() {
        let parquet_stats = GeospatialStatistics::new(None, Some(vec![]));
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Empty geometry types should result in None
        assert_eq!(result.geometry_types(), None);
    }

    #[test]
    fn parquet_geo_stats_combined_valid() {
        let parquet_stats = GeospatialStatistics::new(
            Some(parquet::geospatial::bounding_box::BoundingBox::new(
                -180.0, 180.0, -90.0, 90.0,
            )),
            Some(vec![1, 2]), // Point, LineString
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        assert!(result.bbox().is_some());
        assert!(result.geometry_types().is_some());
    }

    #[test]
    fn parquet_geo_stats_valid_bbox_invalid_geometry_types() {
        let parquet_stats = GeospatialStatistics::new(
            Some(parquet::geospatial::bounding_box::BoundingBox::new(
                -180.0, 180.0, -90.0, 90.0,
            )),
            Some(vec![-1]), // Invalid negative
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Bbox should be valid, geometry types should be None
        assert!(result.bbox().is_some());
        assert_eq!(result.geometry_types(), None);
    }

    #[test]
    fn parquet_geo_stats_invalid_bbox_valid_geometry_types() {
        let parquet_stats = GeospatialStatistics::new(
            Some(parquet::geospatial::bounding_box::BoundingBox::new(
                f64::NAN,
                180.0,
                -90.0,
                90.0,
            )),
            Some(vec![1, 2]),
        );
        let result = parquet_geo_stats_to_sedona_geo_stats(&parquet_stats);
        // Bbox should be None, geometry types should be valid
        assert_eq!(result.bbox(), None);
        assert!(result.geometry_types().is_some());
    }

    #[test]
    fn validate_wkb_array_binary() {
        let valid_point_wkb: [u8; 21] = [
            0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
        ];

        let valid_array: BinaryArray = [Some(valid_point_wkb.as_slice()), None].iter().collect();
        validate_wkb_array(&valid_array, "geom").unwrap();

        let invalid_array: BinaryArray = [Some(&b"\x01"[..]), None].iter().collect();
        let err = validate_wkb_array(&invalid_array, "geom").unwrap_err();
        assert!(err.to_string().contains("WKB validation failed"));
    }

    #[test]
    fn validate_wkb_array_binary_view() {
        let valid_point_wkb: [u8; 21] = [
            0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
        ];

        let valid_array: BinaryViewArray =
            [Some(valid_point_wkb.as_slice()), None].iter().collect();
        validate_wkb_array(&valid_array, "geom").unwrap();

        let invalid_array: BinaryViewArray = [Some(&b"\x01"[..]), None].iter().collect();
        let err = validate_wkb_array(&invalid_array, "geom").unwrap_err();
        assert!(err.to_string().contains("WKB validation failed"));
    }

    #[test]
    fn validate_wkb_batch_errors_on_invalid_wkb() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("geom", DataType::Binary, true),
        ]));

        let id_column: ArrayRef = Arc::new(Int64Array::from(vec![Some(1)]));
        let geom_array: BinaryArray = [Some(&b"\x01"[..])].iter().collect();
        let geom_column: ArrayRef = Arc::new(geom_array);

        let batch = RecordBatch::try_new(schema, vec![id_column, geom_column]).unwrap();
        let validation_columns = vec![(1, "geom".to_string())];
        let err = validate_wkb_batch(&batch, &validation_columns).unwrap_err();
        assert!(err.to_string().contains("WKB validation failed"));
    }

    fn file_schema_with_covering() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("not_geo", DataType::Binary, true),
            WKB_GEOMETRY.to_storage_field("some_geo", true).unwrap(),
            Field::new(
                "bbox",
                DataType::Struct(
                    vec![
                        Field::new("xmin", DataType::Float64, true),
                        Field::new("ymin", DataType::Float64, true),
                        Field::new("xmax", DataType::Float64, true),
                        Field::new("ymax", DataType::Float64, true),
                    ]
                    .into(),
                ),
                true,
            ),
        ]))
    }

    fn geoparquet_metadata_with_covering() -> GeoParquetMetadata {
        GeoParquetMetadata::try_new(
            r#"{
                "columns": {
                    "some_geo": {
                        "encoding": "WKB",
                        "geometry_types": [],
                        "covering": {
                            "bbox": {
                                "xmin": ["bbox", "xmin"],
                                "ymin": ["bbox", "ymin"],
                                "xmax": ["bbox", "xmax"],
                                "ymax": ["bbox", "ymax"]
                            }
                        }
                    }
                },
                "version": "1.1.0",
                "primary_column": "some_geo"
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn covering_page_spans_misaligned_and_null_and_invalid_bounds() {
        let col_geom = Column::new("geom", 0);

        // xmin has 2 wider pages ([0..20), [20..40)); ymin/xmax/ymax have 4 pages of 10 rows.
        // Page 0 of xmin covers x in [0, 10], which spans both ymin/xmax/ymax pages [0..10) and [10..20).
        let active_coverings = [(
            "geom",
            [
                vec![
                    PageBound {
                        start_row: 0,
                        end_row: 20,
                        min_max: Some((0.0, 10.0)),
                    },
                    PageBound {
                        start_row: 20,
                        end_row: 40,
                        min_max: Some((20.0, 30.0)),
                    },
                ],
                vec![
                    PageBound {
                        start_row: 0,
                        end_row: 10,
                        min_max: Some((0.0, 0.0)),
                    },
                    PageBound {
                        start_row: 10,
                        end_row: 20,
                        min_max: Some((10.0, 10.0)),
                    },
                    PageBound {
                        start_row: 20,
                        end_row: 30,
                        min_max: Some((20.0, 20.0)),
                    },
                    PageBound {
                        start_row: 30,
                        end_row: 40,
                        min_max: Some((30.0, 30.0)),
                    },
                ],
                vec![
                    PageBound {
                        start_row: 0,
                        end_row: 10,
                        min_max: Some((1.0, 1.0)),
                    },
                    PageBound {
                        start_row: 10,
                        end_row: 20,
                        min_max: Some((11.0, 11.0)),
                    },
                    PageBound {
                        start_row: 20,
                        end_row: 30,
                        min_max: Some((21.0, 21.0)),
                    },
                    PageBound {
                        start_row: 30,
                        end_row: 40,
                        min_max: Some((31.0, 31.0)),
                    },
                ],
                vec![
                    PageBound {
                        start_row: 0,
                        end_row: 10,
                        min_max: Some((1.0, 1.0)),
                    },
                    PageBound {
                        start_row: 10,
                        end_row: 20,
                        min_max: Some((11.0, 11.0)),
                    },
                    PageBound {
                        start_row: 20,
                        end_row: 30,
                        min_max: Some((21.0, 21.0)),
                    },
                    PageBound {
                        start_row: 30,
                        end_row: 40,
                        min_max: Some((31.0, 31.0)),
                    },
                ],
            ],
        )];

        // Query x in [5, 6], y in [10.2, 10.8] must keep span [10..20) because xmin's
        // wider page [0..20) overlaps x in [5, 6], while skipping [0..10) and [20..40).
        let filter =
            SpatialFilter::Intersects(col_geom.clone(), BoundingBox::xy((5.0, 6.0), (10.2, 10.8)));
        let (selectors, matched, pruned, selected_rows) =
            evaluate_covering_page_spans(&filter, &active_coverings, 40).unwrap();
        assert_eq!(matched, 1);
        assert_eq!(pruned, 3);
        assert_eq!(selected_rows, 10);
        assert_eq!(
            selectors,
            vec![
                RowSelector::skip(10),
                RowSelector::select(10),
                RowSelector::skip(20),
            ]
        );

        // OR predicate keeps both matching spans without coalescing across the skipped middle.
        let or_filter = SpatialFilter::Or(
            Box::new(SpatialFilter::Intersects(
                col_geom.clone(),
                BoundingBox::xy((0.2, 0.8), (0.2, 0.8)),
            )),
            Box::new(SpatialFilter::Intersects(
                col_geom.clone(),
                BoundingBox::xy((20.2, 20.8), (20.2, 20.8)),
            )),
        );
        let (selectors, matched, pruned, selected_rows) =
            evaluate_covering_page_spans(&or_filter, &active_coverings, 40).unwrap();
        assert_eq!(matched, 2);
        assert_eq!(pruned, 2);
        assert_eq!(selected_rows, 20);
        assert_eq!(
            selectors,
            vec![
                RowSelector::select(10),
                RowSelector::skip(10),
                RowSelector::select(10),
                RowSelector::skip(10),
            ]
        );

        // ST_HasZ must never prune on 2D bbox covering pages.
        let has_z = SpatialFilter::HasZ(col_geom);
        let (_, matched, pruned, selected_rows) =
            evaluate_covering_page_spans(&has_z, &active_coverings, 40).unwrap();
        assert_eq!(matched, 4);
        assert_eq!(pruned, 0);
        assert_eq!(selected_rows, 40);

        // Validate min/max and bbox sanity guards fail open on NaN, Inf, and inverted ranges.
        assert_eq!(valid_covering_min_max(f64::NAN, 1.0), None);
        assert_eq!(valid_covering_min_max(f64::NEG_INFINITY, 1.0), None);
        assert_eq!(valid_covering_min_max(5.0, 2.0), None);
        assert_eq!(valid_covering_min_max(1.0, 2.0), Some((1.0, 2.0)));
        assert_eq!(
            bbox_from_covering_bounds(
                Some((10.0, 12.0)),
                Some((0.0, 1.0)),
                Some((2.0, 4.0)),
                Some((2.0, 3.0)),
            ),
            None
        );
        assert_eq!(
            bbox_from_covering_bounds(
                Some((0.0, 1.0)),
                Some((5.0, 6.0)),
                Some((2.0, 3.0)),
                Some((1.0, 2.0)),
            ),
            None
        );
    }

    #[test]
    fn covering_page_spans_multi_column_and_covers_and_null_pages() {
        let col_a = Column::new("geom_a", 0);
        let col_b = Column::new("geom_b", 1);

        type RangeOpt = Option<(f64, f64)>;
        let mk_pages = |xs: [(RangeOpt, RangeOpt); 3]| {
            let mk_col = |vals: [RangeOpt; 3]| {
                vec![
                    PageBound {
                        start_row: 0,
                        end_row: 10,
                        min_max: vals[0],
                    },
                    PageBound {
                        start_row: 10,
                        end_row: 20,
                        min_max: vals[1],
                    },
                    PageBound {
                        start_row: 20,
                        end_row: 30,
                        min_max: vals[2],
                    },
                ]
            };
            [
                mk_col([xs[0].0, xs[1].0, xs[2].0]),
                mk_col([xs[0].1, xs[1].1, xs[2].1]),
                mk_col([xs[0].0, xs[1].0, xs[2].0]),
                mk_col([xs[0].1, xs[1].1, xs[2].1]),
            ]
        };

        let active_coverings = [
            (
                "geom_a",
                mk_pages([
                    (None, None), // null page -> must fail open
                    (Some((10.0, 12.0)), Some((10.0, 12.0))),
                    (Some((30.0, 32.0)), Some((30.0, 32.0))),
                ]),
            ),
            (
                "geom_b",
                mk_pages([
                    (Some((100.0, 102.0)), Some((100.0, 102.0))),
                    (Some((100.0, 102.0)), Some((100.0, 102.0))),
                    (Some((10.0, 12.0)), Some((10.0, 12.0))),
                ]),
            ),
        ];

        // geom_a matches page 0 (unknown/null) and page 1; geom_b matches page 2 -> all kept.
        let or_filter = SpatialFilter::Or(
            Box::new(SpatialFilter::Intersects(
                col_a.clone(),
                BoundingBox::xy((10.5, 11.5), (10.5, 11.5)),
            )),
            Box::new(SpatialFilter::Intersects(
                col_b,
                BoundingBox::xy((10.5, 11.5), (10.5, 11.5)),
            )),
        );
        let (_, matched, pruned, selected_rows) =
            evaluate_covering_page_spans(&or_filter, &active_coverings, 30).unwrap();
        assert_eq!((matched, pruned, selected_rows), (3, 0, 30));

        // Planar Covers: page 1 ([10, 12]^2) covers [10.5, 11.5]^2, page 0 fails open (null), page 2 skipped.
        let covers_filter = SpatialFilter::Covers(
            col_a,
            BoundingBox::xy((10.5, 11.5), (10.5, 11.5)),
            sedona_geometry::types::Edges::Planar,
        );
        let (selectors, matched, pruned, selected_rows) =
            evaluate_covering_page_spans(&covers_filter, &active_coverings, 30).unwrap();
        assert_eq!((matched, pruned, selected_rows), (2, 1, 20));
        assert_eq!(
            selectors,
            vec![RowSelector::select(20), RowSelector::skip(10)]
        );
    }

    #[test]
    fn covering_page_bounds_rejects_malformed_offsets() {
        use parquet::file::page_index::offset_index::{OffsetIndexMetaData, PageLocation};

        let make_offset = |first_rows: &[i64]| OffsetIndexMetaData {
            page_locations: first_rows
                .iter()
                .map(|&first_row_index| PageLocation {
                    offset: 0,
                    compressed_page_size: 16,
                    first_row_index,
                })
                .collect(),
            unencoded_byte_array_data_bytes: None,
        };

        assert!(
            covering_column_page_bounds(&ColumnIndexMetaData::NONE, &make_offset(&[0]), 10)
                .is_none()
        );
        assert!(
            covering_column_page_bounds(&ColumnIndexMetaData::NONE, &make_offset(&[]), 10)
                .is_none()
        );
        assert!(
            covering_column_page_bounds(&ColumnIndexMetaData::NONE, &make_offset(&[1, 5]), 10)
                .is_none()
        );
        assert!(
            covering_column_page_bounds(&ColumnIndexMetaData::NONE, &make_offset(&[0, 5, 5]), 10)
                .is_none()
        );
        assert!(
            covering_column_page_bounds(&ColumnIndexMetaData::NONE, &make_offset(&[-1, 5]), 10)
                .is_none()
        );
        assert!(
            covering_column_page_bounds(&ColumnIndexMetaData::NONE, &make_offset(&[0, 10]), 10)
                .is_none()
        );
    }

    #[test]
    fn covering_pages_skip_all_and_preserve_existing_selection() {
        let file_schema = file_schema_with_covering();
        let covering_specs = [None, Some([2, 3, 4, 5]), None];

        // Write a real Parquet file with 1 RG of 30 rows and 3 pages of 10 rows each.
        let bbox_fields: arrow_schema::Fields = vec![
            Field::new("xmin", DataType::Float64, true),
            Field::new("ymin", DataType::Float64, true),
            Field::new("xmax", DataType::Float64, true),
            Field::new("ymax", DataType::Float64, true),
        ]
        .into();
        let schema = Arc::new(Schema::new(vec![
            Field::new("not_geo", DataType::Binary, true),
            WKB_GEOMETRY.to_storage_field("some_geo", true).unwrap(),
            Field::new("bbox", DataType::Struct(bbox_fields.clone()), true),
        ]));
        let not_geo: BinaryArray = vec![Some(&b"a"[..]); 30].into_iter().collect();
        let geom: BinaryArray = vec![Some(&b"\x01"[..]); 30].into_iter().collect();
        let xmins: Vec<f64> = (0..30).map(|i| (i / 10 * 10) as f64).collect();
        let ymins: Vec<f64> = (0..30).map(|i| (i / 10 * 10) as f64).collect();
        let xmaxs: Vec<f64> = (0..30).map(|i| (i / 10 * 10 + 1) as f64).collect();
        let ymaxs: Vec<f64> = (0..30).map(|i| (i / 10 * 10 + 1) as f64).collect();
        let bbox = arrow_array::StructArray::new(
            bbox_fields,
            vec![
                Arc::new(arrow_array::Float64Array::from(xmins)) as ArrayRef,
                Arc::new(arrow_array::Float64Array::from(ymins)) as ArrayRef,
                Arc::new(arrow_array::Float64Array::from(xmaxs)) as ArrayRef,
                Arc::new(arrow_array::Float64Array::from(ymaxs)) as ArrayRef,
            ],
            None,
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(not_geo), Arc::new(geom), Arc::new(bbox)],
        )
        .unwrap();

        let mut file = tempfile::tempfile().unwrap();
        let props = parquet::file::properties::WriterProperties::builder()
            .set_compression(parquet::basic::Compression::UNCOMPRESSED)
            .set_statistics_enabled(parquet::file::properties::EnabledStatistics::Page)
            .set_max_row_group_row_count(Some(100))
            .set_data_page_row_count_limit(10)
            .build();
        {
            let mut writer =
                parquet::arrow::ArrowWriter::try_new(&mut file, schema, Some(props)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        let parquet_metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Required)
            .parse_and_finish(&file)
            .unwrap();

        // 1. Disjoint window inside the RG bbox -> skips entire row group.
        let metrics = GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new());
        let mut plan = ParquetAccessPlan::new_all(1);
        filter_access_plan_using_geoparquet_covering_pages(
            &file_schema,
            &mut plan,
            &SpatialFilter::Intersects(
                Column::new("some_geo", 1),
                BoundingBox::xy((5.0, 6.0), (5.0, 6.0)),
            ),
            &covering_specs,
            &parquet_metadata,
            &metrics,
            None,
        )
        .unwrap();
        assert!(plan.row_group_indexes().is_empty());
        assert_eq!(metrics.pages_spatial_pruned.matched(), 0);
        assert_eq!(metrics.pages_spatial_pruned.pruned(), 3);

        // 2. Intersects with pre-existing RowSelection ([skip(5), select(25)]).
        let metrics = GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new());
        let mut plan = ParquetAccessPlan::new_all(1);
        plan.scan_selection(
            0,
            RowSelection::from(vec![RowSelector::skip(5), RowSelector::select(25)]),
        );
        filter_access_plan_using_geoparquet_covering_pages(
            &file_schema,
            &mut plan,
            &SpatialFilter::Intersects(
                Column::new("some_geo", 1),
                BoundingBox::xy((10.2, 10.8), (10.2, 10.8)),
            ),
            &covering_specs,
            &parquet_metadata,
            &metrics,
            None,
        )
        .unwrap();
        assert_eq!(
            plan.into_overall_row_selection(parquet_metadata.row_groups())
                .unwrap(),
            Some(RowSelection::from(vec![
                RowSelector::skip(10),
                RowSelector::select(10),
                RowSelector::skip(10),
            ]))
        );
        assert_eq!(metrics.pages_spatial_pruned.matched(), 1);
        assert_eq!(metrics.pages_spatial_pruned.pruned(), 2);

        // 3. Filters that cannot prune via XY bbox covering skip page evaluation
        // and do not touch metrics.
        for filter in [
            SpatialFilter::Unknown,
            SpatialFilter::And(
                Box::new(SpatialFilter::Unknown),
                Box::new(SpatialFilter::Unknown),
            ),
            SpatialFilter::HasZ(Column::new("some_geo", 1)),
            SpatialFilter::Or(
                Box::new(SpatialFilter::Intersects(
                    Column::new("some_geo", 1),
                    BoundingBox::xy((5.0, 6.0), (5.0, 6.0)),
                )),
                Box::new(SpatialFilter::Unknown),
            ),
            SpatialFilter::Intersects(
                Column::new("other_geo", 2),
                BoundingBox::xy((5.0, 6.0), (5.0, 6.0)),
            ),
            SpatialFilter::Or(
                Box::new(SpatialFilter::Intersects(
                    Column::new("some_geo", 1),
                    BoundingBox::xy((5.0, 6.0), (5.0, 6.0)),
                )),
                Box::new(SpatialFilter::Intersects(
                    Column::new("other_geo", 2),
                    BoundingBox::xy((5.0, 6.0), (5.0, 6.0)),
                )),
            ),
        ] {
            let metrics = GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new());
            let mut plan = ParquetAccessPlan::new_all(1);
            filter_access_plan_using_geoparquet_covering_pages(
                &file_schema,
                &mut plan,
                &filter,
                &covering_specs,
                &parquet_metadata,
                &metrics,
                None,
            )
            .unwrap();
            assert_eq!(plan.row_group_indexes(), vec![0], "{filter:?}");
            assert_eq!(metrics.pages_spatial_pruned.matched(), 0, "{filter:?}");
            assert_eq!(metrics.pages_spatial_pruned.pruned(), 0, "{filter:?}");
        }

        // 3b. And(Intersects(covered, ...), Unknown) still prunes disjoint pages.
        let metrics = GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new());
        let mut plan = ParquetAccessPlan::new_all(1);
        filter_access_plan_using_geoparquet_covering_pages(
            &file_schema,
            &mut plan,
            &SpatialFilter::And(
                Box::new(SpatialFilter::Intersects(
                    Column::new("some_geo", 1),
                    BoundingBox::xy((10.2, 10.8), (10.2, 10.8)),
                )),
                Box::new(SpatialFilter::Unknown),
            ),
            &covering_specs,
            &parquet_metadata,
            &metrics,
            None,
        )
        .unwrap();
        assert_eq!(metrics.pages_spatial_pruned.matched(), 1);
        assert_eq!(metrics.pages_spatial_pruned.pruned(), 2);

        // 3c. Out-of-range file splits skip page evaluation when prune_by_range runs first;
        // in-range splits still prune pages normally.
        let col0 = parquet_metadata.row_group(0).column(0);
        let rg_offset = col0
            .dictionary_page_offset()
            .unwrap_or_else(|| col0.data_page_offset());
        let out_of_range = FileRange {
            start: rg_offset + 1,
            end: rg_offset + 2,
        };
        let metrics = GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new());
        let mut plan = ParquetAccessPlan::new_all(1);
        filter_access_plan_using_geoparquet_covering_pages(
            &file_schema,
            &mut plan,
            &SpatialFilter::Intersects(
                Column::new("some_geo", 1),
                BoundingBox::xy((5.0, 6.0), (5.0, 6.0)),
            ),
            &covering_specs,
            &parquet_metadata,
            &metrics,
            Some(&out_of_range),
        )
        .unwrap();
        assert!(plan.row_group_indexes().is_empty());
        assert_eq!(metrics.pages_spatial_pruned.matched(), 0);
        assert_eq!(metrics.pages_spatial_pruned.pruned(), 0);

        let in_range = FileRange {
            start: rg_offset,
            end: rg_offset + 1,
        };
        let metrics = GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new());
        let mut plan = ParquetAccessPlan::new_all(1);
        filter_access_plan_using_geoparquet_covering_pages(
            &file_schema,
            &mut plan,
            &SpatialFilter::Intersects(
                Column::new("some_geo", 1),
                BoundingBox::xy((10.2, 10.8), (10.2, 10.8)),
            ),
            &covering_specs,
            &parquet_metadata,
            &metrics,
            Some(&in_range),
        )
        .unwrap();
        assert_eq!(plan.row_group_indexes(), vec![0]);
        assert_eq!(metrics.pages_spatial_pruned.matched(), 1);
        assert_eq!(metrics.pages_spatial_pruned.pruned(), 2);

        // 4. Metadata without page index fails open cleanly.
        let no_page_index =
            parquet::file::metadata::ParquetMetaDataBuilder::from(parquet_metadata.clone())
                .set_column_index(None)
                .build();
        let metrics = GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new());
        let mut plan = ParquetAccessPlan::new_all(1);
        filter_access_plan_using_geoparquet_covering_pages(
            &file_schema,
            &mut plan,
            &SpatialFilter::Intersects(
                Column::new("some_geo", 1),
                BoundingBox::xy((5.0, 6.0), (5.0, 6.0)),
            ),
            &covering_specs,
            &no_page_index,
            &metrics,
            None,
        )
        .unwrap();
        assert_eq!(plan.row_group_indexes(), vec![0]);
        assert_eq!(metrics.pages_spatial_pruned.matched(), 0);
        assert_eq!(metrics.pages_spatial_pruned.pruned(), 0);
    }

    #[test]
    fn covering_page_bounds_rejects_mismatched_column_index() {
        use parquet::file::page_index::offset_index::{OffsetIndexMetaData, PageLocation};

        let make_offset = |first_rows: &[i64]| OffsetIndexMetaData {
            page_locations: first_rows
                .iter()
                .map(|&first_row_index| PageLocation {
                    offset: 0,
                    compressed_page_size: 16,
                    first_row_index,
                })
                .collect(),
            unencoded_byte_array_data_bytes: None,
        };

        // Write a 2-page Double column to get a real ColumnIndexMetaData::DOUBLE with 2 pages.
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, true)]));
        let vals = arrow_array::Float64Array::from((0..20).map(|i| i as f64).collect::<Vec<_>>());
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(vals)]).unwrap();
        let mut file = tempfile::tempfile().unwrap();
        let props = parquet::file::properties::WriterProperties::builder()
            .set_compression(parquet::basic::Compression::UNCOMPRESSED)
            .set_statistics_enabled(parquet::file::properties::EnabledStatistics::Page)
            .set_max_row_group_row_count(Some(100))
            .set_data_page_row_count_limit(10)
            .build();
        {
            let mut writer =
                parquet::arrow::ArrowWriter::try_new(&mut file, schema, Some(props)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }
        let parquet_metadata = parquet::file::metadata::ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Required)
            .parse_and_finish(&file)
            .unwrap();
        let col_idx = &parquet_metadata.column_index().unwrap()[0][0];
        let offset_idx = &parquet_metadata.offset_index().unwrap()[0][0];

        assert_eq!(
            covering_column_page_bounds(col_idx, offset_idx, 20)
                .unwrap()
                .len(),
            2
        );
        assert!(covering_column_page_bounds(col_idx, &make_offset(&[0, 5, 10]), 20).is_none());
    }
}
