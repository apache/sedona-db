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
use arrow_schema::{DataType, Field, SchemaRef};
use datafusion::datasource::{listing::PartitionedFile, physical_plan::parquet::ParquetAccessPlan};
use datafusion::physical_expr_common::physical_expr::snapshot_physical_expr;
use datafusion_common::{
    Result,
    cast::{as_binary_array, as_binary_view_array, as_large_binary_array},
    exec_err,
};
use datafusion_datasource::morsel::{Morsel, MorselPlan, MorselPlanner, Morselizer};
use datafusion_datasource_parquet::metadata::DFParquetMetadata;
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_plan::metrics::{
    ExecutionPlanMetricsSet, MetricBuilder, MetricType, MetricValue, PruningMetrics,
};
use futures::StreamExt;
use object_store::ObjectStore;
use parquet::{
    basic::{ConvertedType, LogicalType, Repetition},
    file::{
        metadata::{ParquetMetaData, RowGroupMetaData},
        statistics::Statistics,
    },
    geospatial::statistics::GeospatialStatistics,
    schema::types::{SchemaDescriptor, Type as ParquetType},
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
use sedona_schema::{
    datatypes::SedonaType,
    matchers::{ArgMatcher, TypeMatcher},
};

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

        Self {
            files_ranges_spatial_pruned,
            row_groups_spatial_pruned,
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
            let parquet_metadata = DFParquetMetadata::new(&self.object_store, &file.object_meta)
                .with_metadata_size_hint(self.metadata_size_hint)
                .with_file_metadata_cache(self.metadata_cache)
                .fetch_metadata()
                .await?;
            let mut access_plan = ParquetAccessPlan::new_all(parquet_metadata.num_row_groups());
            let metadata = GeoParquetMetadata::try_from_parquet_metadata(
                &parquet_metadata,
                self.options.geometry_columns.inner(),
            )?;

            if self.enable_pruning
                && let Some(predicate) = self.predicate.as_ref()
            {
                // Resolve dynamic filters (e.g., pushed down from a join) to their
                // current value so that a filter updated before this file is opened
                // can prune it.
                let predicate = snapshot_physical_expr(Arc::clone(predicate))?;
                let spatial_filter = SpatialFilterFactory::default()
                    .with_bounder_factory(self.bounder_factory.clone())
                    .try_from_expr(&predicate)?;
                if let Some(metadata) = metadata.as_ref() {
                    filter_access_plan_using_geoparquet_file_metadata(
                        &self.file_schema,
                        &mut access_plan,
                        &spatial_filter,
                        metadata,
                        &self.metrics,
                    )?;
                    filter_access_plan_using_geoparquet_covering(
                        &self.file_schema,
                        &mut access_plan,
                        &spatial_filter,
                        metadata,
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
    metadata: &GeoParquetMetadata,
    parquet_metadata: &ParquetMetaData,
    metrics: &GeoParquetFileOpenerMetrics,
) -> Result<()> {
    let row_group_indices_to_scan = access_plan.row_group_indexes();

    // What we're about to do is a bit of work, so skip it if we can.
    if row_group_indices_to_scan.is_empty() {
        return Ok(());
    }

    // The GeoParquetMetadata refers to bbox covering columns as e.g. {"xmin": ["bbox", "xmin"]},
    // but we need flattened integer references to retrieve min/max statistics for each of these.
    let covering_specs = parse_column_coverings(file_schema, parquet_metadata, metadata)?;

    // If there are no covering specs, don't iterate through the row groups
    // This has the side-effect of ensuring the row_groups_spatial_pruned matched count is not
    // double counted except in the rare case where we prune based on both.
    if covering_specs.iter().all(|spec| spec.is_none()) {
        return Ok(());
    }

    // Iterate through the row groups
    for i in row_group_indices_to_scan {
        // Generate row group statistics based on the covering statistics
        let row_group_column_geo_stats =
            row_group_covering_geo_stats(parquet_metadata.row_group(i), &covering_specs);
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

    // Collect the file's top-level and struct-nested native geometry or geography
    // columns as (field path, leaf column index). The file's column order and column
    // set may differ from the table schema, so statistics are keyed by path.
    let parquet_schema = parquet_metadata.file_metadata().schema_descr();
    let native_geo_columns = collect_native_geo_columns(parquet_schema);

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
/// Statistics are keyed by the file's column paths (top-level or struct-nested).
/// Each listed column gets a [GeoStatistics] populated from its native statistics
/// or [GeoStatistics::unspecified] if it has none; paths not listed are treated
/// as unspecified when the predicate is evaluated.
fn row_group_native_geo_stats(
    row_group_metadata: &RowGroupMetaData,
    columns: &[(Vec<String>, usize)],
) -> TableGeoStatistics {
    let stats = columns
        .iter()
        .map(|(path, column_index)| {
            let native_geo_stats_opt = row_group_metadata.column(*column_index).geo_statistics();
            let geo_stats = native_geo_stats_opt
                .map(parquet_geo_stats_to_sedona_geo_stats)
                .unwrap_or(GeoStatistics::unspecified());
            (path.clone(), geo_stats)
        })
        .collect();
    TableGeoStatistics::ByPath(stats)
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

/// Collects all top-level and struct-nested native Parquet Geometry/Geography
/// leaf columns as `(field_path, leaf_column_index)`.
///
/// Descends only into plain non-repeated struct groups (excluding lists, maps,
/// variants, and repeated fields), while advancing the leaf column index across
/// every primitive column in DFS order so indices match [`SchemaDescriptor::column`].
fn collect_native_geo_columns(parquet_schema: &SchemaDescriptor) -> Vec<(Vec<String>, usize)> {
    let mut columns = Vec::new();
    let mut leaf_index = 0;
    let mut path = Vec::new();

    collect_native_geo_children(
        parquet_schema.root_schema().get_fields(),
        true,
        &mut path,
        &mut leaf_index,
        &mut columns,
    );

    debug_assert_eq!(leaf_index, parquet_schema.num_columns());
    columns
}

fn collect_native_geo_children(
    fields: &[parquet::schema::types::TypePtr],
    struct_path_valid: bool,
    path: &mut Vec<String>,
    leaf_index: &mut usize,
    columns: &mut Vec<(Vec<String>, usize)>,
) {
    let mut name_counts: HashMap<&str, usize> = if struct_path_valid {
        HashMap::with_capacity(fields.len())
    } else {
        HashMap::new()
    };
    if struct_path_valid {
        for field in fields {
            *name_counts.entry(field.name()).or_insert(0) += 1;
        }
    }
    for field in fields {
        let unique = struct_path_valid && name_counts.get(field.name()).copied() == Some(1);
        collect_native_geo_columns_impl(field.as_ref(), unique, path, leaf_index, columns);
    }
}

fn collect_native_geo_columns_impl(
    parquet_type: &ParquetType,
    struct_path_valid: bool,
    path: &mut Vec<String>,
    leaf_index: &mut usize,
    columns: &mut Vec<(Vec<String>, usize)>,
) {
    match parquet_type {
        ParquetType::PrimitiveType { basic_info, .. } => {
            let column_index = *leaf_index;
            *leaf_index += 1;

            if struct_path_valid
                && basic_info.repetition() != Repetition::REPEATED
                && matches!(
                    basic_info.logical_type_ref(),
                    Some(LogicalType::Geometry(_)) | Some(LogicalType::Geography(_))
                )
            {
                path.push(basic_info.name().to_string());
                columns.push((path.clone(), column_index));
                path.pop();
            }
        }
        ParquetType::GroupType { basic_info, fields } => {
            let is_plain_struct = struct_path_valid
                && basic_info.repetition() != Repetition::REPEATED
                && basic_info.logical_type_ref().is_none()
                && basic_info.converted_type() == ConvertedType::NONE;

            if is_plain_struct {
                path.push(basic_info.name().to_string());
                collect_native_geo_children(fields, true, path, leaf_index, columns);
                path.pop();
            } else {
                collect_native_geo_children(fields, false, path, leaf_index, columns);
            }
        }
    }
}

/// Returns true if there are any top-level or struct-nested fields with GeoArrow metadata
///
/// This is used to defer to the parent implementation if there is no
/// geometry present in the data source.
pub fn storage_schema_contains_geo(schema: &SchemaRef) -> bool {
    let matcher = ArgMatcher::is_geometry_or_geography();
    schema
        .fields()
        .iter()
        .any(|field| field_contains_geo(field, matcher.as_ref()))
}

fn field_contains_geo(field: &Field, matcher: &dyn TypeMatcher) -> bool {
    match SedonaType::from_storage_field(field) {
        Ok(sedona_type) => {
            if matcher.match_type(&sedona_type) {
                return true;
            }
            if let SedonaType::Arrow(DataType::Struct(children)) = sedona_type {
                return children
                    .iter()
                    .any(|child| field_contains_geo(child, matcher));
            }
            false
        }
        Err(_) => false,
    }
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
    use sedona_expr::spatial_filter::ColumnPath;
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

        // Only `some_geo` is a native geometry column, at leaf index 5
        let native_cols =
            collect_native_geo_columns(parquet_metadata.file_metadata().schema_descr());
        assert_eq!(native_cols, vec![(vec!["some_geo".to_string()], 5)]);

        // some_geo resolves to leaf 5, so its bbox (x 1..2, y 3..4) prunes a
        // window it doesn't intersect and keeps one it does
        let metrics = GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new());
        let mut access_plan = ParquetAccessPlan::new_all(1);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::Intersects(
                ColumnPath::new(Column::new("some_geo", 2)),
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
                ColumnPath::new(Column::new("some_geo", 2)),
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
                ColumnPath::new(Column::new("geom", 1)),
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
                ColumnPath::new(Column::new("geom", 2)),
                BoundingBox::xy((-1.0, 2.0), (-1.0, 2.0)),
            ),
            &parquet_metadata,
            &GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new()),
        )
        .unwrap();
        assert_eq!(access_plan.row_group_indexes(), vec![0]);
    }

    #[test]
    fn native_geo_stats_nested_struct_and_skips_lists_and_maps() {
        // Leaves:
        // 0: id
        // 1: items.list.element (List<Geometry> -> skipped)
        // 2: props.key_value.key (Map<Utf8, Geometry> -> skipped)
        // 3: props.key_value.value (Map<Utf8, Geometry> -> skipped)
        // 4: a.b.geom (nested Struct -> collected as ["a", "b", "geom"])
        // 5: a.geog (nested Struct -> collected as ["a", "geog"])
        // 6: "a.geog" (top-level dotted name -> collected as ["a.geog"])
        let file_schema = Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new_list(
                "items",
                WKB_GEOMETRY.to_storage_field("element", true).unwrap(),
                true,
            ),
            Field::new_map(
                "props",
                "key_value",
                Field::new("key", DataType::Utf8, false),
                WKB_GEOMETRY.to_storage_field("value", true).unwrap(),
                false,
                true,
            ),
            Field::new(
                "a",
                DataType::Struct(
                    vec![
                        Field::new(
                            "b",
                            DataType::Struct(
                                vec![WKB_GEOMETRY.to_storage_field("geom", true).unwrap()].into(),
                            ),
                            true,
                        ),
                        WKB_GEOGRAPHY.to_storage_field("geog", true).unwrap(),
                    ]
                    .into(),
                ),
                true,
            ),
            WKB_GEOMETRY.to_storage_field("a.geog", true).unwrap(),
        ]);
        let parquet_schema = Arc::new(ArrowSchemaConverter::new().convert(&file_schema).unwrap());

        let native_cols = collect_native_geo_columns(&parquet_schema);
        assert_eq!(
            native_cols,
            vec![
                (
                    vec!["a".to_string(), "b".to_string(), "geom".to_string()],
                    4
                ),
                (vec!["a".to_string(), "geog".to_string()], 5),
                (vec!["a.geog".to_string()], 6),
            ]
        );

        let make_rg = |nested_geom_x: f64, nested_geog_x: f64, dotted_x: f64| {
            let mut cols: Vec<_> = (0..4)
                .map(|i| {
                    ColumnChunkMetaData::builder(parquet_schema.column(i))
                        .build()
                        .unwrap()
                })
                .collect();
            for (leaf_idx, x) in [(4, nested_geom_x), (5, nested_geog_x), (6, dotted_x)] {
                cols.push(
                    ColumnChunkMetaData::builder(parquet_schema.column(leaf_idx))
                        .set_geo_statistics(Box::new(GeospatialStatistics::new(
                            Some(parquet::geospatial::bounding_box::BoundingBox::new(
                                x,
                                x + 1.0,
                                0.0,
                                1.0,
                            )),
                            None,
                        )))
                        .build()
                        .unwrap(),
                );
            }
            RowGroupMetaData::builder(parquet_schema.clone())
                .set_column_metadata(cols)
                .build()
                .unwrap()
        };

        let parquet_metadata = ParquetMetaDataBuilder::new(FileMetaData::new(
            0,
            0,
            None,
            None,
            parquet_schema.clone(),
            None,
        ))
        .add_row_group(make_rg(0.0, 50.0, 100.0))
        .add_row_group(make_rg(100.0, 0.0, 50.0))
        .build();

        // Deeply nested a.b.geom prunes row group 1
        let mut access_plan = ParquetAccessPlan::new_all(2);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::Intersects(
                ColumnPath::new_nested(Column::new("a", 3), ["b", "geom"]),
                BoundingBox::xy((-1.0, 2.0), (-1.0, 2.0)),
            ),
            &parquet_metadata,
            &GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new()),
        )
        .unwrap();
        assert_eq!(access_plan.row_group_indexes(), vec![0]);

        // Nested a.geog prunes row group 0, distinct from top-level "a.geog"
        let mut access_plan = ParquetAccessPlan::new_all(2);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::Intersects(
                ColumnPath::new_nested(Column::new("a", 3), ["geog"]),
                BoundingBox::xy((-1.0, 2.0), (-1.0, 2.0)),
            ),
            &parquet_metadata,
            &GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new()),
        )
        .unwrap();
        assert_eq!(access_plan.row_group_indexes(), vec![1]);

        // Top-level dotted column "a.geog" has stats at x=100 (rg0) and x=50 (rg1)
        let mut access_plan = ParquetAccessPlan::new_all(2);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::Intersects(
                ColumnPath::new(Column::new("a.geog", 4)),
                BoundingBox::xy((-1.0, 2.0), (-1.0, 2.0)),
            ),
            &parquet_metadata,
            &GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new()),
        )
        .unwrap();
        assert_eq!(access_plan.row_group_indexes(), Vec::<usize>::new());

        // Map key lookup props['key_value'] must not match any native geo column -> keeps all
        let mut access_plan = ParquetAccessPlan::new_all(2);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::Intersects(
                ColumnPath::new_nested(Column::new("props", 2), ["key_value", "value"]),
                BoundingBox::xy((-1.0, 2.0), (-1.0, 2.0)),
            ),
            &parquet_metadata,
            &GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new()),
        )
        .unwrap();
        assert_eq!(access_plan.row_group_indexes(), vec![0, 1]);
    }

    #[test]
    fn native_geo_stats_skips_ambiguous_duplicate_paths() {
        // Leaves:
        // 0: s.geom (POINT Z -> has_z = true)
        // 1: s.geom (POINT -> has_z = false; duplicate sibling name)
        // 2: s.mixed (Binary non-geo)
        // 3: s.mixed (Geometry; collides with non-geo sibling)
        // 4: s.ok (unique Geometry -> still pruned)
        // 5: dup.geom (first dup struct)
        // 6: dup.geom (second dup struct)
        // 7: top (first top-level Geometry)
        // 8: top (second top-level Geometry)
        let file_schema = Schema::new(vec![
            Field::new(
                "s",
                DataType::Struct(
                    vec![
                        WKB_GEOMETRY.to_storage_field("geom", true).unwrap(),
                        WKB_GEOMETRY.to_storage_field("geom", true).unwrap(),
                        Field::new("mixed", DataType::Binary, true),
                        WKB_GEOMETRY.to_storage_field("mixed", true).unwrap(),
                        WKB_GEOMETRY.to_storage_field("ok", true).unwrap(),
                    ]
                    .into(),
                ),
                true,
            ),
            Field::new(
                "dup",
                DataType::Struct(vec![WKB_GEOMETRY.to_storage_field("geom", true).unwrap()].into()),
                true,
            ),
            Field::new(
                "dup",
                DataType::Struct(vec![WKB_GEOMETRY.to_storage_field("geom", true).unwrap()].into()),
                true,
            ),
            WKB_GEOMETRY.to_storage_field("top", true).unwrap(),
            WKB_GEOMETRY.to_storage_field("top", true).unwrap(),
        ]);
        let parquet_schema = Arc::new(ArrowSchemaConverter::new().convert(&file_schema).unwrap());

        assert_eq!(
            collect_native_geo_columns(&parquet_schema),
            vec![(vec!["s".to_string(), "ok".to_string()], 4)]
        );

        let point_z_stats = GeospatialStatistics::new(
            Some(
                parquet::geospatial::bounding_box::BoundingBox::new(1.0, 1.0, 2.0, 2.0)
                    .with_zrange(3.0, 3.0),
            ),
            None,
        );
        let point_2d_stats = GeospatialStatistics::new(
            Some(parquet::geospatial::bounding_box::BoundingBox::new(
                1.0, 1.0, 2.0, 2.0,
            )),
            None,
        );
        let make_col = |idx: usize, stats: Option<GeospatialStatistics>| {
            let mut b = ColumnChunkMetaData::builder(parquet_schema.column(idx));
            if let Some(s) = stats {
                b = b.set_geo_statistics(Box::new(s));
            }
            b.build().unwrap()
        };
        let rg = RowGroupMetaData::builder(parquet_schema.clone())
            .set_column_metadata(vec![
                make_col(0, Some(point_z_stats)),
                make_col(1, Some(point_2d_stats.clone())),
                make_col(2, None),
                make_col(3, Some(point_2d_stats.clone())),
                make_col(4, Some(point_2d_stats.clone())),
                make_col(5, Some(point_2d_stats.clone())),
                make_col(6, Some(point_2d_stats.clone())),
                make_col(7, Some(point_2d_stats.clone())),
                make_col(8, Some(point_2d_stats)),
            ])
            .build()
            .unwrap();
        let parquet_metadata =
            ParquetMetaDataBuilder::new(FileMetaData::new(0, 0, None, None, parquet_schema, None))
                .add_row_group(rg)
                .build();

        // Duplicate s.geom (POINT Z followed by POINT) must NOT prune ST_HasZ(s.geom).
        let mut access_plan = ParquetAccessPlan::new_all(1);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::HasZ(ColumnPath::new_nested(Column::new("s", 0), ["geom"])),
            &parquet_metadata,
            &GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new()),
        )
        .unwrap();
        assert_eq!(access_plan.row_group_indexes(), vec![0]);

        // Duplicate s.mixed, dup.geom, and top must fail open too.
        for path in [
            ColumnPath::new_nested(Column::new("s", 0), ["mixed"]),
            ColumnPath::new_nested(Column::new("dup", 1), ["geom"]),
            ColumnPath::new(Column::new("top", 3)),
        ] {
            let mut access_plan = ParquetAccessPlan::new_all(1);
            filter_access_plan_using_native_geostats(
                &mut access_plan,
                &SpatialFilter::Intersects(
                    path.clone(),
                    BoundingBox::xy((100.0, 101.0), (0.0, 1.0)),
                ),
                &parquet_metadata,
                &GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new()),
            )
            .unwrap();
            assert_eq!(access_plan.row_group_indexes(), vec![0], "{path:?}");
        }

        // Unique sibling s.ok still prunes normally.
        let mut access_plan = ParquetAccessPlan::new_all(1);
        filter_access_plan_using_native_geostats(
            &mut access_plan,
            &SpatialFilter::Intersects(
                ColumnPath::new_nested(Column::new("s", 0), ["ok"]),
                BoundingBox::xy((100.0, 101.0), (0.0, 1.0)),
            ),
            &parquet_metadata,
            &GeoParquetFileOpenerMetrics::new(&ExecutionPlanMetricsSet::new()),
        )
        .unwrap();
        assert!(access_plan.row_group_indexes().is_empty());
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
        let nested_struct_field = Field::new(
            "some_struct",
            DataType::Struct(vec![other_field.clone(), geometry_field.clone()].into()),
            true,
        );
        let deeply_nested_struct_field = Field::new(
            "outer",
            DataType::Struct(
                vec![Field::new(
                    "inner",
                    DataType::Struct(vec![geography_field.clone()].into()),
                    true,
                )]
                .into(),
            ),
            true,
        );
        let non_geo_struct_field = Field::new(
            "plain_struct",
            DataType::Struct(vec![other_field.clone()].into()),
            true,
        );
        let list_geo_field = Field::new_list("geom_list", geometry_field.clone(), true);

        assert!(!storage_schema_contains_geo(&Schema::new([]).into()));
        assert!(!storage_schema_contains_geo(
            &Schema::new(vec![other_field.clone()]).into()
        ));
        assert!(!storage_schema_contains_geo(
            &Schema::new(vec![non_geo_struct_field]).into()
        ));
        assert!(!storage_schema_contains_geo(
            &Schema::new(vec![list_geo_field]).into()
        ));

        assert!(storage_schema_contains_geo(
            &Schema::new(vec![geometry_field.clone()]).into()
        ));
        assert!(storage_schema_contains_geo(
            &Schema::new(vec![geography_field.clone()]).into()
        ));
        assert!(storage_schema_contains_geo(
            &Schema::new(vec![other_field.clone(), nested_struct_field]).into()
        ));
        assert!(storage_schema_contains_geo(
            &Schema::new(vec![other_field, deeply_nested_struct_field]).into()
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
}
