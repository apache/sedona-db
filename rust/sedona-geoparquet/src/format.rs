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

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use arrow_schema::{FieldRef, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::{
    config::{ConfigField, ConfigOptions},
    datasource::{
        file_format::{
            FileFormat, FileFormatFactory,
            file_compression_type::FileCompressionType,
            parquet::{ParquetFormat, ParquetFormatFactory},
        },
        physical_plan::{
            FileOpener, FileScanConfig, FileScanConfigBuilder, FileSinkConfig, FileSource,
        },
        table_schema::TableSchema,
    },
};
use datafusion_catalog::{Session, memory::DataSourceExec};
use datafusion_common::{
    DataFusionError,
    tree_node::{Transformed, TreeNode, TreeNodeRecursion},
};
use datafusion_common::{GetExt, Result, Statistics, plan_err};
use datafusion_datasource::morsel::Morselizer;
use datafusion_datasource_parquet::metadata::DFParquetMetadata;
use datafusion_datasource_parquet::{CachedParquetFileReaderFactory, ParquetFileReaderFactory};
use datafusion_execution::cache::cache_manager::FileMetadataCache;
use datafusion_physical_expr::{
    LexRequirement, PhysicalExpr, expressions::Column, projection::ProjectionExprs,
};
use datafusion_physical_plan::{
    ExecutionPlan, filter_pushdown::FilterPushdownPropagation, metrics::ExecutionPlanMetricsSet,
};
use futures::{StreamExt, TryStreamExt};
use object_store::{ObjectMeta, ObjectStore};

use sedona_common::{SedonaOptions, sedona_internal_datafusion_err, sedona_internal_err};

use sedona_expr::metadata_preserving_column::MetadataPreservingColumn;
use sedona_geometry::bounds::WkbBounder2DFactory;
use sedona_schema::extension_type::ExtensionType;

use crate::{
    file_opener::{GeoParquetFileOpenerMetrics, GeoParquetMorselizer, storage_schema_contains_geo},
    metadata::{GeoParquetColumnEncoding, GeoParquetMetadata},
    options::TableGeoParquetOptions,
    writer::create_geoparquet_writer_physical_plan,
};
use datafusion::datasource::physical_plan::ParquetSource;

/// GeoParquet FormatFactory
///
/// A DataFusion FormatFactory provides a means to allow creating a table
/// or referencing one from a SQL context like COPY TO.
#[derive(Debug, Default)]
pub struct GeoParquetFormatFactory {
    inner: ParquetFormatFactory,
    options: Option<TableGeoParquetOptions>,
}

impl GeoParquetFormatFactory {
    /// Creates an instance of [GeoParquetFormatFactory]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            inner: ParquetFormatFactory::new(),
            options: None,
        }
    }

    /// Creates an instance of [GeoParquetFormatFactory] with customized default options
    pub fn new_with_options(options: TableGeoParquetOptions) -> Self {
        Self {
            inner: ParquetFormatFactory::new_with_options(options.inner.clone()),
            options: Some(options),
        }
    }
}

impl FileFormatFactory for GeoParquetFormatFactory {
    fn create(
        &self,
        state: &dyn Session,
        format_options: &HashMap<String, String>,
    ) -> Result<Arc<dyn FileFormat>> {
        let mut options_mut = self.options.clone().unwrap_or_default();
        let mut format_options_mut = format_options.clone();

        // Remove GeoParquet-specific options that will cause an error if passed
        // to inner.create() and ensure they are reflected by the GeoParquet
        // options. These are prefixed with `format` when passed by
        // DataFusion SQL. DataFusion takes care of lowercasing these values before
        // they are passed here.
        for key in TableGeoParquetOptions::TABLE_OPTIONS_KEYS {
            if let Some(value) = format_options_mut.remove(key) {
                options_mut.set(key.strip_prefix("format.").unwrap(), &value)?;
            }
        }

        let inner_format = self.inner.create(state, &format_options_mut)?;
        if let Some(parquet_format) = inner_format.downcast_ref::<ParquetFormat>() {
            options_mut.inner = parquet_format.options().clone();
            Ok(Arc::new(GeoParquetFormat::new(options_mut)))
        } else {
            sedona_internal_err!(
                "Unexpected format from ParquetFormatFactory: {:?}",
                inner_format
            )
        }
    }

    fn default(&self) -> std::sync::Arc<dyn FileFormat> {
        Arc::new(ParquetFormat::default())
    }
}

impl GetExt for GeoParquetFormatFactory {
    fn get_ext(&self) -> String {
        self.inner.get_ext()
    }
}

/// GeoParquet FileFormat
///
/// This [FileFormat] wraps the [ParquetFormat]. The primary purpose of the
/// FileFormat is to be able to be used in a ListingTable (i.e., multi file table).
/// Here we also use it to implement a basic `TableProvider` that give us most if
/// not all of the features of the underlying Parquet reader.
#[derive(Debug, Default)]
pub struct GeoParquetFormat {
    options: TableGeoParquetOptions,
}

impl GeoParquetFormat {
    /// Create a new instance of the file format
    pub fn new(options: TableGeoParquetOptions) -> Self {
        Self { options }
    }

    fn inner(&self) -> ParquetFormat {
        ParquetFormat::new().with_options(self.options.inner.clone())
    }
}

#[async_trait]
impl FileFormat for GeoParquetFormat {
    fn get_ext(&self) -> String {
        ParquetFormatFactory::new().get_ext()
    }

    fn get_ext_with_compression(
        &self,
        file_compression_type: &FileCompressionType,
    ) -> Result<String> {
        self.inner().get_ext_with_compression(file_compression_type)
    }

    fn compression_type(&self) -> Option<FileCompressionType> {
        self.inner().compression_type()
    }

    async fn infer_schema(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        objects: &[ObjectMeta],
    ) -> Result<SchemaRef> {
        if objects.is_empty() {
            return plan_err!(
                "Can't infer Parquet schema for zero objects. Does the input path exist?"
            );
        }

        // First, try the underlying format without schema metadata. This should work
        // for regular Parquet reads and will at least ensure that the underlying schemas
        // are compatible.
        let inner_schema_without_metadata =
            self.inner().infer_schema(state, store, objects).await?;

        let file_metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();

        // Collect metadata separately. We can in theory do our own schema
        // inference too to save an extra server request, but then we have to
        // copy more ParquetFormat code. It may be that caching at the object
        // store level is the way to go here.
        let metadatas: Vec<_> = futures::stream::iter(objects)
            .map(|object| {
                let metadata_cache = file_metadata_cache.clone();
                async move {
                    DFParquetMetadata::new(store.as_ref(), object)
                        .with_metadata_size_hint(self.inner().metadata_size_hint())
                        .with_file_metadata_cache(Some(metadata_cache))
                        .fetch_metadata()
                        .await
                }
            })
            .boxed() // Workaround https://github.com/rust-lang/rust/issues/64552
            .buffered(
                state
                    .config_options()
                    .execution
                    .meta_fetch_concurrency
                    .get(),
            )
            .try_collect()
            .await?;

        // "Not seen" and "No geometry metadata" are identical here. When merging new
        // metadata we check definitions for individual fields to ensure consistency
        // but it is OK to have a file without geometry. Exactly how this gets merged
        // and adapted changed in DataFusion 52...the method here is prone to inconsistency
        // when some files contain geometry and some do not. Column overrides can be used
        // as a workaround in this situation.
        let mut geoparquet_metadata: Option<GeoParquetMetadata> = None;
        for metadata in &metadatas {
            let this_geoparquet_metadata = GeoParquetMetadata::try_from_parquet_metadata(
                metadata,
                self.options.geometry_columns.inner(),
            )?;

            match (geoparquet_metadata.as_mut(), this_geoparquet_metadata) {
                (Some(existing_metadata), Some(this_metadata)) => {
                    existing_metadata.try_update(&this_metadata)?;
                }
                (None, Some(this_metadata)) => {
                    geoparquet_metadata.replace(this_metadata);
                }
                (None, None) => {}
                (Some(_), None) => {}
            }
        }

        // Geometry columns have been inferred from metadata, next combine column
        // metadata from options with the inferred ones
        let inferred_geo_cols = match geoparquet_metadata {
            Some(geo_metadata) => geo_metadata.columns,
            None => HashMap::new(),
        };

        if inferred_geo_cols.is_empty() {
            return Ok(inner_schema_without_metadata);
        }

        let mut remaining: HashSet<String> = inferred_geo_cols.keys().cloned().collect();
        let new_fields: Result<Vec<_>> = inner_schema_without_metadata
            .fields()
            .iter()
            .map(|field| {
                if let Some(geo_column) = inferred_geo_cols.get(field.name()) {
                    remaining.remove(field.name());
                    let encoding = geo_column.encoding;
                    match encoding {
                        GeoParquetColumnEncoding::WKB => {
                            let extension = ExtensionType::new(
                                "geoarrow.wkb",
                                field.data_type().clone(),
                                Some(geo_column.to_geoarrow_metadata()?),
                            );
                            Ok(Arc::new(
                                extension.to_field(field.name(), field.is_nullable()),
                            ))
                        }
                        _ => plan_err!("Unsupported GeoParquet encoding: {}", encoding),
                    }
                } else {
                    Ok(field.clone())
                }
            })
            .collect();

        if !remaining.is_empty() {
            let mut missing: Vec<_> = remaining.into_iter().collect();
            missing.sort();
            return plan_err!(
                "Geometry columns not found in schema: {}",
                missing.join(", ")
            );
        }

        Ok(Arc::new(Schema::new(new_fields?)))
    }

    async fn infer_stats(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> Result<Statistics> {
        // We don't do anything special here to insert GeoStatistics because pruning
        // happens elsewhere. These might be useful for a future optimizer or analyzer
        // pass that can insert optimizations based on geometry type.
        self.inner()
            .infer_stats(state, store, table_schema, object)
            .await
    }

    async fn create_physical_plan(
        &self,
        state: &dyn Session,
        config: FileScanConfig,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        // A copy of ParquetSource::create_physical_plan() that ensures the underlying
        // DataSourceExec is backed by a GeoParquetFileSource instead of a ParquetFileSource
        let mut metadata_size_hint = None;

        if let Some(metadata) = self.inner().metadata_size_hint() {
            metadata_size_hint = Some(metadata);
        }

        let mut source = config
            .file_source()
            .downcast_ref::<GeoParquetFileSource>()
            .cloned()
            .ok_or_else(|| sedona_internal_datafusion_err!("Expected GeoParquetFileSource"))?;

        source = source.with_options(self.options.clone());

        if let Some(metadata_size_hint) = metadata_size_hint {
            source = source.with_metadata_size_hint(metadata_size_hint)
        }

        // Use the CachedParquetFileReaderFactory so the inner ParquetOpener's
        // metadata fetches go through the file metadata cache.
        let file_metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        let object_store = state
            .runtime_env()
            .object_store(config.object_store_url.clone())?;
        source.metadata_cache = Some(file_metadata_cache.clone());
        source = source.with_parquet_file_reader_factory(Arc::new(
            CachedParquetFileReaderFactory::new(object_store, file_metadata_cache),
        ));

        // Inject bounder factory from SedonaOptions for geography pruning support
        if let Some(sedona_options) = state.config().options().extensions.get::<SedonaOptions>() {
            source.bounder_factory = sedona_options.runtime.bounder_factory().clone();
        }

        let conf = FileScanConfigBuilder::from(config)
            .with_source(Arc::new(source))
            .build();

        // Build the inner plan
        let inner_plan = DataSourceExec::from_data_source(conf);
        Ok(inner_plan)
    }

    async fn create_writer_physical_plan(
        &self,
        input: Arc<dyn ExecutionPlan>,
        session: &dyn Session,
        conf: FileSinkConfig,
        order_requirements: Option<LexRequirement>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let session_config_options = session.config().options();
        create_geoparquet_writer_physical_plan(
            input,
            conf,
            order_requirements,
            &self.options,
            session_config_options,
        )
    }

    fn file_source(&self, table_schema: TableSchema) -> Arc<dyn FileSource> {
        let mut source = GeoParquetFileSource::try_from_file_source(
            self.inner().file_source(table_schema),
            None,
            None,
        )
        .unwrap();
        source.options = self.options.clone();

        // DataFusion 52 has an issue where field metadata (like ARROW:extension:name)
        // is stripped when evaluating embedded projections in ParquetOpener. This is
        // because the batch schema comes from the parquet reader (which doesn't have
        // extension metadata), and Column::return_field() looks up fields from that schema.
        // This isn't a bug in DataFusion because we're the ones that advertised the table
        // schema as having metadata'd expressions in the first place.
        //
        // We fix this by wrapping Column expressions with MetadataPreservingColumn,
        // which stores the correct field from the file schema and returns it from
        // return_field() regardless of the input schema.
        let initial_projection = source.projection().cloned().unwrap_or_else(|| {
            let indices: Vec<usize> =
                (0..source.table_schema().table_schema().fields().len()).collect();
            ProjectionExprs::from_indices(&indices, source.table_schema().table_schema())
        });
        let projection_with_types = wrap_columns_with_metadata_preserving(
            initial_projection,
            source.table_schema().table_schema(),
        )
        .map(|projection_with_types| source.try_pushdown_projection(&projection_with_types));

        // These are both failable but we can't fail here, so defer the error so that it is
        // communicated on file open.
        match projection_with_types {
            Ok(Ok(Some(modified))) => modified,
            Err(err) | Ok(Err(err)) => Arc::new(source.with_deferred_error(err)),
            _ => Arc::new(source),
        }
    }
}

/// Geo aware wrapper around a [ParquetSource]
///
/// The primary reason for this is to (1) ensure that the schema we pass
/// to the Parquet file opener is the raw/unwrapped schema and (2) provide a
/// custom [Morselizer] that implements pruning based on a predicate and
/// column statistics. We have to keep a copy of `metadata_size_hint` and
/// `predicate` because the [ParquetSource] marks these fields as private
/// and we need them for our custom file opener.
#[derive(Debug, Clone)]
pub struct GeoParquetFileSource {
    inner: ParquetSource,
    metadata_size_hint: Option<usize>,
    predicate: Option<Arc<dyn PhysicalExpr>>,
    options: TableGeoParquetOptions,
    metadata_cache: Option<Arc<FileMetadataCache>>,
    /// Factory for creating bounders used for spatial pruning
    ///
    /// Enables spatial pruning for both GEOMETRY and GEOGRAPHY columns.
    /// This is typically obtained from `SedonaOptions::runtime.bounder_factory()`.
    bounder_factory: WkbBounder2DFactory,
    deferred_error: Option<Arc<DataFusionError>>,
}

impl GeoParquetFileSource {
    /// Create a new file source based on [TableParquetOptions]
    pub fn new(table_schema: TableSchema, options: TableGeoParquetOptions) -> Self {
        Self {
            inner: ParquetSource::new(table_schema)
                .with_table_parquet_options(options.inner.clone()),
            metadata_size_hint: None,
            predicate: None,
            options,
            metadata_cache: None,
            bounder_factory: WkbBounder2DFactory::default(),
            deferred_error: None,
        }
    }

    /// Construct with a deferred error from a previously unfailable operation
    pub fn with_deferred_error(mut self, deferred_error: DataFusionError) -> Self {
        self.deferred_error = Some(Arc::new(deferred_error));
        self
    }

    /// Set the bounder factory for spatial pruning support
    ///
    /// This factory is used for spatial pruning of GEOMETRY and GEOGRAPHY columns.
    /// Typically obtained from `SedonaOptions::runtime.bounder_factory()`.
    pub fn with_bounder_factory(mut self, factory: WkbBounder2DFactory) -> Self {
        self.bounder_factory = factory;
        self
    }

    pub fn with_options(&self, options: TableGeoParquetOptions) -> Self {
        Self {
            options,
            ..self.clone()
        }
    }

    /// Create a new file source based on an arbitrary file source
    ///
    /// Panics if the provided [FileSource] is not a [ParquetSource].
    /// This is needed because some functions from which this needs to be
    /// called do not return errors.
    pub fn from_file_source(
        inner: Arc<dyn FileSource>,
        metadata_size_hint: Option<usize>,
        predicate: Option<Arc<dyn PhysicalExpr>>,
    ) -> Self {
        Self::try_from_file_source(inner, metadata_size_hint, predicate).unwrap()
    }

    /// Create a new file source based on an arbitrary file source
    ///
    /// Returns an error if the provided [FileSource] is not a [ParquetSource].
    pub fn try_from_file_source(
        inner: Arc<dyn FileSource>,
        metadata_size_hint: Option<usize>,
        predicate: Option<Arc<dyn PhysicalExpr>>,
    ) -> Result<Self> {
        if let Some(parquet_source) = inner.downcast_ref::<ParquetSource>() {
            let parquet_source = parquet_source.clone();
            // Extract the predicate from the existing source if it exists so we can keep a copy of it
            let new_predicate = match (parquet_source.filter(), predicate) {
                (None, None) => None,
                (None, Some(specified_predicate)) => Some(specified_predicate),
                (Some(inner_predicate), None) => Some(inner_predicate),
                (Some(inner_predicate), Some(specified_predicate)) => {
                    // Sanity check: predicate in `GeoParquetFileSource` is init
                    // from its inner ParquetSource's predicate, they should be
                    // equivalent.
                    if Arc::ptr_eq(&inner_predicate, &specified_predicate) {
                        Some(inner_predicate)
                    } else {
                        return sedona_internal_err!(
                            "Inner predicate should be equivalent to the predicate in `GeoParquetFileSource`"
                        );
                    }
                }
            };

            Ok(Self {
                inner: parquet_source.clone(),
                metadata_size_hint,
                predicate: new_predicate,
                options: TableGeoParquetOptions::from(
                    parquet_source.table_parquet_options().clone(),
                ),
                metadata_cache: None,
                bounder_factory: WkbBounder2DFactory::default(),
                deferred_error: None,
            })
        } else {
            sedona_internal_err!("GeoParquetFileSource constructed from non-ParquetSource")
        }
    }

    /// Apply a predicate to the [FileSource]
    pub fn with_predicate(&self, predicate: Arc<dyn PhysicalExpr>) -> Self {
        Self {
            inner: self.inner.with_predicate(predicate.clone()),
            metadata_size_hint: self.metadata_size_hint,
            predicate: Some(predicate),
            options: self.options.clone(),
            metadata_cache: self.metadata_cache.clone(),
            bounder_factory: self.bounder_factory.clone(),
            deferred_error: self.deferred_error.clone(),
        }
    }

    /// Apply a metadata size hint to the inner [ParquetSource]
    pub fn with_metadata_size_hint(&self, hint: usize) -> Self {
        Self {
            inner: self.inner.clone().with_metadata_size_hint(hint),
            metadata_size_hint: Some(hint),
            predicate: self.predicate.clone(),
            options: self.options.clone(),
            metadata_cache: self.metadata_cache.clone(),
            bounder_factory: self.bounder_factory.clone(),
            deferred_error: self.deferred_error.clone(),
        }
    }

    /// Apply a [ParquetFileReaderFactory] to the inner [ParquetSource]
    pub fn with_parquet_file_reader_factory(
        &self,
        factory: Arc<dyn ParquetFileReaderFactory>,
    ) -> Self {
        Self {
            inner: self.inner.clone().with_parquet_file_reader_factory(factory),
            metadata_size_hint: self.metadata_size_hint,
            predicate: self.predicate.clone(),
            options: self.options.clone(),
            metadata_cache: self.metadata_cache.clone(),
            bounder_factory: self.bounder_factory.clone(),
            deferred_error: self.deferred_error.clone(),
        }
    }
}

impl FileSource for GeoParquetFileSource {
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        if self.inner.apply_expressions(f)? == TreeNodeRecursion::Stop {
            return Ok(TreeNodeRecursion::Stop);
        }
        if let Some(predicate) = &self.predicate {
            return f(predicate);
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn create_file_opener(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> Result<Arc<dyn FileOpener>> {
        if let Some(err) = &self.deferred_error {
            return sedona_internal_err!("Error constructing GeoParquetFileSource: {err}");
        }

        let _ = (object_store, base_config, partition);
        sedona_internal_err!("GeoParquetFileSource supports the Morsel API; use create_morselizer")
    }

    fn create_morselizer(
        &self,
        object_store: Arc<dyn ObjectStore>,
        base_config: &FileScanConfig,
        partition: usize,
    ) -> Result<Box<dyn Morselizer>> {
        if let Some(err) = &self.deferred_error {
            return sedona_internal_err!("Error constructing GeoParquetFileSource: {err}");
        }

        let inner = self
            .inner
            .create_morselizer(object_store.clone(), base_config, partition)?;
        if !storage_schema_contains_geo(base_config.file_schema()) {
            return Ok(inner);
        }

        Ok(Box::new(GeoParquetMorselizer {
            inner: Arc::from(inner),
            object_store,
            metadata_size_hint: self.metadata_size_hint,
            predicate: self.predicate.clone(),
            file_schema: base_config.file_schema().clone(),
            enable_pruning: self.options.inner.global.pruning,
            enable_page_index: self.options.inner.global.enable_page_index,
            // HACK: Since there is no public API to set inner's metrics, so we use
            // inner's metrics as the ExecutionPlan-global metrics
            metrics: GeoParquetFileOpenerMetrics::new(self.inner.metrics()),
            options: self.options.clone(),
            metadata_cache: self.metadata_cache.clone(),
            bounder_factory: self.bounder_factory.clone(),
        }))
    }

    fn try_pushdown_filters(
        &self,
        filters: Vec<Arc<dyn PhysicalExpr>>,
        config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn FileSource>>> {
        if let Some(err) = &self.deferred_error {
            return sedona_internal_err!("Error constructing GeoParquetFileSource: {err}");
        }

        let inner_result = self.inner.try_pushdown_filters(filters.clone(), config)?;
        match &inner_result.updated_node {
            Some(updated_node) => {
                let mut updated_inner = Self::try_from_file_source(
                    updated_node.clone(),
                    self.metadata_size_hint,
                    // TODO should this be None?
                    None,
                )?;
                updated_inner.options = self.options.clone();
                updated_inner.metadata_cache = self.metadata_cache.clone();
                updated_inner.bounder_factory = self.bounder_factory.clone();
                Ok(inner_result.with_updated_node(Arc::new(updated_inner)))
            }
            None => Ok(inner_result),
        }
    }

    fn with_batch_size(&self, batch_size: usize) -> Arc<dyn FileSource> {
        let mut source = Self::from_file_source(
            self.inner.with_batch_size(batch_size),
            self.metadata_size_hint,
            self.predicate.clone(),
        );
        source.options = self.options.clone();
        source.metadata_cache = self.metadata_cache.clone();
        source.bounder_factory = self.bounder_factory.clone();
        source.deferred_error = self.deferred_error.clone();
        Arc::new(source)
    }

    fn try_pushdown_projection(
        &self,
        projection: &ProjectionExprs,
    ) -> Result<Option<Arc<dyn FileSource>>> {
        if let Some(err) = &self.deferred_error {
            return sedona_internal_err!("Error constructing GeoParquetFileSource: {err}");
        }

        let inner_result = self.inner.try_pushdown_projection(projection)?;

        match inner_result {
            Some(updated_inner) => {
                let mut updated_source = Self::try_from_file_source(
                    updated_inner,
                    self.metadata_size_hint,
                    self.predicate.clone(),
                )?;
                updated_source.options = self.options.clone();
                updated_source.metadata_cache = self.metadata_cache.clone();
                updated_source.bounder_factory = self.bounder_factory.clone();
                Ok(Some(Arc::new(updated_source)))
            }
            None => Ok(None),
        }
    }

    fn projection(&self) -> Option<&ProjectionExprs> {
        self.inner.projection()
    }

    fn metrics(&self) -> &ExecutionPlanMetricsSet {
        // We can and probably should insert some of our own metrics here for easier
        // debugging (e.g., time spent fetching our metadata and number of files/
        // row groups pruned).
        self.inner.metrics()
    }

    fn table_schema(&self) -> &TableSchema {
        self.inner.table_schema()
    }

    fn file_type(&self) -> &str {
        self.inner.file_type()
    }
}

/// Wrap Column expressions in a projection with MetadataPreservingColumn.
///
/// This ensures that field metadata (like GeoArrow extension types) is preserved
/// when the projection is evaluated, even when the input schema lacks metadata.
fn wrap_columns_with_metadata_preserving(
    projection: ProjectionExprs,
    table_schema: &Schema,
) -> Result<ProjectionExprs> {
    projection.try_map_exprs(|expr| wrap_expr_columns(expr, table_schema))
}

/// Recursively wrap all Column expressions in an expression tree with MetadataPreservingColumn.
/// Only wraps columns that have Arrow extension metadata that needs preserving because that is
/// the only metadata we added that the Parquet read may not be aware of.
fn wrap_expr_columns(
    expr: Arc<dyn PhysicalExpr>,
    file_schema: &Schema,
) -> Result<Arc<dyn PhysicalExpr>> {
    expr.transform_down(|node| {
        if let Some(column) = node.downcast_ref::<Column>() {
            let index = column.index();

            if index >= file_schema.fields().len() {
                return sedona_internal_err!(
                    "Unexpected projection expression in GeoParquet source: index {index} out of bounds"
                );
            }

            let field = file_schema.field(index);
            // Only wrap columns that have extension metadata
            if field.metadata().contains_key("ARROW:extension:name") {
                let field: FieldRef = Arc::new(field.clone());
                let wrapped = Arc::new(MetadataPreservingColumn::new(column.clone(), field));
                // Use Jump to skip visiting children - the wrapped Column is now a child
                // of MetadataPreservingColumn and we don't want to wrap it again
                return Ok(Transformed::new(
                    wrapped as Arc<dyn PhysicalExpr>,
                    true,
                    TreeNodeRecursion::Jump,
                ));
            }
        }
        Ok(Transformed::no(node))
    })
    .map(|t| t.data)
}

#[cfg(test)]
mod test {
    use std::ops::Deref;

    use arrow_array::RecordBatch;
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::datasource::file_format::FileFormat;
    use datafusion::datasource::physical_plan::{FileScanConfigBuilder, ParquetSource};
    use datafusion::datasource::table_schema::TableSchema;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::{
        execution::SessionStateBuilder,
        prelude::{ParquetReadOptions, SessionContext, col},
    };
    use datafusion_common::ScalarValue;
    use datafusion_expr::{Expr, Operator, ScalarUDF, Signature, SimpleScalarUDF, Volatility};
    use datafusion_physical_expr::expressions::{
        BinaryExpr, Column, DynamicFilterPhysicalExpr, Literal, lit,
    };
    use datafusion_physical_expr::{PhysicalExpr, ScalarFunctionExpr};
    use datafusion_physical_plan::{collect, display::DisplayableExecutionPlan};

    use rstest::rstest;
    use sedona_geometry::types::Edges;
    use sedona_schema::crs::deserialize_crs;
    use sedona_schema::datatypes::{SedonaType, WKB_GEOMETRY};
    use sedona_schema::schema::SedonaSchema;
    use sedona_testing::create::create_scalar;
    use sedona_testing::data::{geoarrow_data_dir, test_geoparquet};

    use super::*;

    fn setup_context() -> SessionContext {
        let mut state = SessionStateBuilder::new_with_default_features().build();
        state
            .register_file_format(Arc::new(GeoParquetFormatFactory::new()), true)
            .unwrap();
        SessionContext::new_with_state(state).enable_url_table()
    }

    #[tokio::test]
    async fn format_from_url_table() {
        let ctx = setup_context();
        let example = test_geoparquet("example", "geometry").unwrap();
        let df = ctx.table(&example).await.unwrap();

        // Check that the logical plan resulting from a read has the correct schema
        assert_eq!(
            df.schema().clone().strip_qualifiers().field_names(),
            ["wkt", "geometry"]
        );

        let sedona_types = df
            .schema()
            .sedona_types()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(sedona_types.len(), 2);
        assert_eq!(sedona_types[0], SedonaType::Arrow(DataType::Utf8View));
        assert_eq!(sedona_types[1], SedonaType::WkbView(Edges::Planar, None));

        // Check that the batches resulting from the actual execution also have
        // the correct schema
        let batches = df.collect().await.unwrap();
        assert_eq!(batches.len(), 1);
        let sedona_types = batches[0]
            .schema()
            .sedona_types()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(sedona_types.len(), 2);
        assert_eq!(sedona_types[0], SedonaType::Arrow(DataType::Utf8View));
        assert_eq!(sedona_types[1], SedonaType::WkbView(Edges::Planar, None));

        // Check that the content is the same as if it were read by the normal reader
        let unwrapped_batches: Vec<_> = batches
            .into_iter()
            .map(|batch| {
                let fields_without_metadata: Vec<_> = batch
                    .schema()
                    .clone()
                    .fields()
                    .iter()
                    .map(|f| f.deref().clone().with_metadata(HashMap::new()))
                    .collect();
                let schema = Schema::new_with_metadata(fields_without_metadata, HashMap::new());
                RecordBatch::try_new(Arc::new(schema), batch.columns().to_vec()).unwrap()
            })
            .collect();

        let batches_from_parquet = ctx
            .read_parquet(example, ParquetReadOptions::default())
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();

        assert_eq!(unwrapped_batches, batches_from_parquet)
    }

    #[tokio::test]
    async fn projection_without_spatial() {
        let example = test_geoparquet("example", "geometry").unwrap();
        let ctx = setup_context();

        // Completely deselect all geometry columns
        let df = ctx
            .table(&example)
            .await
            .unwrap()
            .select(vec![col("wkt")])
            .unwrap();

        let sedona_types = df
            .schema()
            .sedona_types()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(sedona_types.len(), 1);
        assert_eq!(sedona_types[0], SedonaType::Arrow(DataType::Utf8View));
    }

    #[tokio::test]
    async fn multiple_files() {
        let ctx = setup_context();
        let data_dir = geoarrow_data_dir().unwrap();
        let df = ctx
            .table(format!("{data_dir}/example/files/*_geo.parquet"))
            .await
            .unwrap();

        let sedona_types = df
            .schema()
            .sedona_types()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(sedona_types.len(), 2);
        assert_eq!(sedona_types[0], SedonaType::Arrow(DataType::Utf8View));
        assert_eq!(sedona_types[1], SedonaType::WkbView(Edges::Planar, None));

        // Make sure all the rows show up!
        let batches = df.collect().await.unwrap();
        let mut total_size = 0;
        for batch in batches {
            total_size += batch.num_rows();
        }
        assert_eq!(total_size, 244);
    }

    #[tokio::test]
    async fn file_that_does_not_exist() {
        let ctx = setup_context();
        let err = ctx.table("file_does_not_exist.parquet").await.unwrap_err();
        assert_eq!(
            err.message(),
            "failed to resolve schema: file_does_not_exist"
        );
    }

    #[tokio::test]
    async fn format_from_external_table() {
        let ctx = setup_context();
        let example = test_geoparquet("example", "geometry").unwrap();
        ctx.sql(&format!(
            r#"
            CREATE EXTERNAL TABLE test
            STORED AS PARQUET
            LOCATION '{example}'
            OPTIONS ('geometry_columns' '{{"geometry": {{"encoding": "WKB", "crs": "EPSG:3857"}}}}');
            "#
        ))
        .await
        .unwrap();

        let df = ctx.table("test").await.unwrap();

        // Check that the logical plan resulting from a read has the correct schema
        assert_eq!(
            df.schema().clone().strip_qualifiers().field_names(),
            ["wkt", "geometry"]
        );

        let sedona_types = df
            .schema()
            .sedona_types()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(sedona_types.len(), 2);
        assert_eq!(sedona_types[0], SedonaType::Arrow(DataType::Utf8View));
        assert_eq!(
            sedona_types[1],
            SedonaType::WkbView(Edges::Planar, deserialize_crs("EPSG:3857").unwrap())
        );
    }

    #[rstest]
    #[tokio::test]
    async fn pruning_geoparquet_metadata(#[values("st_intersects", "st_contains")] udf_name: &str) {
        let data_dir = geoarrow_data_dir().unwrap();
        let ctx = setup_context();

        let udf: ScalarUDF = SimpleScalarUDF::new_with_signature(
            udf_name,
            Signature::any(2, Volatility::Immutable),
            DataType::Boolean,
            Arc::new(|_args| Ok(ScalarValue::Boolean(Some(true)).into())),
        )
        .into();

        let definitely_non_intersecting_scalar =
            create_scalar(Some("POINT (100 200)"), &WKB_GEOMETRY);
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();

        let df = ctx
            .table(format!("{data_dir}/example/files/*_geo.parquet"))
            .await
            .unwrap()
            .filter(udf.call(vec![
                col("geometry"),
                Expr::Literal(
                    definitely_non_intersecting_scalar,
                    Some(storage_field.metadata().into()),
                ),
            ]))
            .unwrap();

        let batches_out = df.collect().await.unwrap();
        assert!(batches_out.is_empty());

        let definitely_intersecting_scalar = create_scalar(Some("POINT (30 10)"), &WKB_GEOMETRY);
        let df = ctx
            .table(format!("{data_dir}/example/files/*_geo.parquet"))
            .await
            .unwrap()
            .filter(udf.call(vec![
                col("geometry"),
                Expr::Literal(
                    definitely_intersecting_scalar,
                    Some(storage_field.metadata().into()),
                ),
            ]))
            .unwrap();

        let batches_out = df.collect().await.unwrap();
        assert!(!batches_out.is_empty());
    }

    #[tokio::test]
    async fn pruning_with_dynamic_filter() {
        let data_dir = geoarrow_data_dir().unwrap();
        let ctx = setup_context();
        let plan = ctx
            .table(format!("{data_dir}/example/files/*_geo.parquet"))
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let file_scan_conf = plan
            .downcast_ref::<DataSourceExec>()
            .expect("plan root should be DataSourceExec")
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .expect("data source should be FileScanConfig")
            .clone();

        // Push a dynamic filter into the scan in the same way a join does
        let geometry: Arc<dyn PhysicalExpr> = Arc::new(Column::new(
            "geometry",
            plan.schema().index_of("geometry").unwrap(),
        ));
        let dynamic_filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&geometry)],
            lit(true),
        ));
        let pushdown = file_scan_conf
            .file_source()
            .try_pushdown_filters(
                vec![Arc::clone(&dynamic_filter) as Arc<dyn PhysicalExpr>],
                &ConfigOptions::default(),
            )
            .unwrap();
        let scan_conf = FileScanConfigBuilder::from(file_scan_conf)
            .with_source(pushdown.updated_node.unwrap())
            .build();

        let udf: Arc<ScalarUDF> = Arc::new(
            SimpleScalarUDF::new_with_signature(
                "st_intersects",
                Signature::any(2, Volatility::Immutable),
                DataType::Boolean,
                Arc::new(|_args| Ok(ScalarValue::Boolean(Some(true)).into())),
            )
            .into(),
        );
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();

        // The filter has not been updated yet: nothing is pruned
        let scan = DataSourceExec::from_data_source(scan_conf.clone());
        let batches_out = collect(scan.clone(), ctx.task_ctx()).await.unwrap();
        assert!(!batches_out.is_empty());
        let metrics = DisplayableExecutionPlan::with_metrics(scan.as_ref())
            .indent(true)
            .to_string();
        assert!(metrics.contains("files_ranges_spatial_pruned=37 total \u{2192} 37 matched"));

        // Update the filter to a window that intersects no file before the scan
        // opens any file: every file is pruned
        dynamic_filter
            .update(Arc::new(ScalarFunctionExpr::new(
                "st_intersects",
                Arc::clone(&udf),
                vec![
                    Arc::clone(&geometry),
                    Arc::new(Literal::new_with_metadata(
                        create_scalar(Some("POINT (100 200)"), &WKB_GEOMETRY),
                        Some(storage_field.metadata().into()),
                    )),
                ],
                Arc::new(Field::new("", DataType::Boolean, true)),
                Arc::new(ConfigOptions::default()),
            )))
            .unwrap();
        let scan = DataSourceExec::from_data_source(scan_conf.clone());
        let batches_out = collect(scan.clone(), ctx.task_ctx()).await.unwrap();
        assert!(batches_out.is_empty());
        let metrics = DisplayableExecutionPlan::with_metrics(scan.as_ref())
            .indent(true)
            .to_string();
        // Both scans share the file source's metrics: the 37 files of the
        // second scan are all pruned
        assert!(metrics.contains("files_ranges_spatial_pruned=74 total \u{2192} 37 matched"));
    }

    #[tokio::test]
    async fn should_not_prune_geoparquet_metadata_after_disabling_pruning() {
        let data_dir = geoarrow_data_dir().unwrap();
        let ctx = setup_context();
        ctx.sql("SET datafusion.execution.parquet.pruning TO false")
            .await
            .expect("Disabling parquet pruning failed");

        let udf: ScalarUDF = SimpleScalarUDF::new_with_signature(
            "st_intersects",
            Signature::any(2, Volatility::Immutable),
            DataType::Boolean,
            Arc::new(|_args| Ok(ScalarValue::Boolean(Some(true)).into())),
        )
        .into();

        let definitely_non_intersecting_scalar =
            create_scalar(Some("POINT (100 200)"), &WKB_GEOMETRY);
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();

        let df = ctx
            .table(format!("{data_dir}/example/files/*_geo.parquet"))
            .await
            .unwrap()
            .filter(udf.call(vec![
                col("geometry"),
                Expr::Literal(
                    definitely_non_intersecting_scalar,
                    Some(storage_field.metadata().into()),
                ),
            ]))
            .unwrap();

        // Even if the query window does not intersect with the data, we should not prune
        // any files because pruning has been disabled. We can retrieve the data here
        // because the dummy UDF always returns true.
        let batches_out = df.collect().await.unwrap();
        assert!(!batches_out.is_empty());
    }

    #[tokio::test]
    async fn geoparquet_format_factory() {
        let ctx = SessionContext::new();
        let format_factory = Arc::new(GeoParquetFormatFactory::new());
        let dyn_format = format_factory
            .create(&ctx.state(), &HashMap::new())
            .unwrap();
        assert!(dyn_format.downcast_ref::<GeoParquetFormat>().is_some());
    }

    #[tokio::test]
    async fn create_physical_plan_installs_cached_reader_factory() {
        // The inner ParquetOpener uses its own ParquetFileReaderFactory for
        // metadata fetches; if it is left at DataFusion's default it bypasses
        // the file metadata cache. create_physical_plan must install a custom
        // factory so that per-query metadata reads are cached.
        let ctx = setup_context();
        let format = GeoParquetFormat::new(TableGeoParquetOptions::default());
        let schema = Arc::new(Schema::new(vec![
            WKB_GEOMETRY.to_storage_field("geometry", true).unwrap(),
        ]));
        let table_schema = TableSchema::from(schema);
        let file_source = format.file_source(table_schema);
        let conf =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), file_source).build();

        let plan = format
            .create_physical_plan(&ctx.state(), conf)
            .await
            .unwrap();

        let data_source_exec = plan
            .downcast_ref::<DataSourceExec>()
            .expect("plan root should be DataSourceExec");
        let file_scan_conf = data_source_exec
            .data_source()
            .downcast_ref::<FileScanConfig>()
            .expect("data source should be FileScanConfig");
        let geo_source = file_scan_conf
            .file_source()
            .downcast_ref::<GeoParquetFileSource>()
            .expect("file source should be GeoParquetFileSource");
        assert!(geo_source.inner.parquet_file_reader_factory().is_some());
    }

    #[tokio::test]
    async fn test_with_predicate() {
        // Create a test schema
        let schema = Arc::new(Schema::new(vec![Field::new(
            "test",
            DataType::Int32,
            false,
        )]));
        let table_schema = TableSchema::from(schema);

        // Create a parquet source with the correct constructor signature
        let parquet_source = ParquetSource::new(table_schema);

        // Create a simple predicate (column > 0)
        let column = Arc::new(Column::new("test", 0));
        let value = Arc::new(Literal::new(ScalarValue::Int32(Some(0))));
        let predicate: Arc<dyn PhysicalExpr> =
            Arc::new(BinaryExpr::new(column, Operator::Gt, value));

        // Create GeoParquetFileSource and apply predicate
        let geo_source =
            GeoParquetFileSource::try_from_file_source(Arc::new(parquet_source), None, None)
                .unwrap();
        let geo_source_with_predicate = geo_source.with_predicate(predicate);
        assert!(geo_source_with_predicate.inner.filter().is_some());
    }

    /// Test that columns with extension metadata are correctly wrapped
    #[test]
    fn test_wrap_expr_columns_wraps_geometry_column() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "ARROW:extension:name".to_string(),
            "geoarrow.wkb".to_string(),
        );
        let file_schema = Schema::new(vec![
            Field::new("geometry", DataType::Binary, true).with_metadata(metadata),
        ]);

        // Column expression for the geometry column (index 0 in file schema)
        let geometry_column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("geometry", 0));

        let result = wrap_expr_columns(geometry_column, &file_schema).unwrap();

        // The result should be wrapped in MetadataPreservingColumn
        assert!(result.downcast_ref::<MetadataPreservingColumn>().is_some());
    }

    /// Test that columns without extension metadata are not wrapped
    #[test]
    fn test_wrap_expr_columns_skips_non_geometry_column() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "ARROW:extension:name".to_string(),
            "geoarrow.wkb".to_string(),
        );
        let file_schema = Schema::new(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("geometry", DataType::Binary, true).with_metadata(metadata),
        ]);

        // Column expression for a non-geometry column (no extension metadata)
        let name_column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("name", 0));

        let result = wrap_expr_columns(name_column, &file_schema).unwrap();

        // The result should NOT be wrapped (still a Column)
        assert!(result.downcast_ref::<Column>().is_some());
    }

    /// Test that column index out of file schema bounds returns an error
    #[test]
    fn test_wrap_expr_columns_errors_on_out_of_bounds_index() {
        let file_schema = Schema::new(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("age", DataType::Int32, true),
        ]);

        // Column expression with index 5, but schema only has 2 fields (indices 0 and 1)
        let out_of_bounds_column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("phantom", 5));

        let result = wrap_expr_columns(out_of_bounds_column, &file_schema);

        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("index 5 out of bounds"),
            "Error message should mention out of bounds index, got: {err_msg}"
        );
    }

    /// Integration test for projection with multiple derived columns plus geometry accessor
    /// Regression test for https://github.com/apache/sedona-db/issues/1115
    #[tokio::test]
    async fn projection_with_derived_columns_and_geometry_accessor() {
        let ctx = setup_context();
        let example = test_geoparquet("example", "geometry").unwrap();

        // Query that adds multiple literal columns alongside the scanned geometry
        // This mimics: SELECT 'a' AS c1, 'b' AS c2, geometry FROM ...
        let df = ctx
            .sql(&format!(
                "SELECT 'a' AS c1, 'b' AS c2, geometry FROM '{}' LIMIT 1",
                example
            ))
            .await
            .unwrap();

        // This should not panic - the issue was "index out of bounds" when
        // projection pushdown tried to wrap columns with indices beyond the
        // file schema's bounds
        let batches = df.collect().await.unwrap();
        assert!(!batches.is_empty());
        assert_eq!(batches[0].num_columns(), 3);

        // Verify the geometry column's extension metadata survives into the batch schema
        let batch_schema = batches[0].schema();
        let geometry_field = batch_schema.field(2);
        assert_eq!(geometry_field.name(), "geometry");
        assert_eq!(
            geometry_field.metadata().get("ARROW:extension:name"),
            Some(&"geoarrow.wkb".to_string()),
            "Geometry column should preserve geoarrow extension metadata"
        );
    }

    #[tokio::test]
    async fn page_level_pruning_geoparquet_covering() {
        use arrow_array::{ArrayRef, BinaryArray, Float64Array, Int64Array, StructArray};
        use arrow_schema::Fields;
        use parquet::{
            arrow::ArrowWriter,
            basic::Compression,
            file::{
                metadata::KeyValue,
                properties::{EnabledStatistics, WriterProperties},
            },
        };
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let path = dir.path().join("paged_bbox_v11.parquet");

        let bbox_fields: Fields = vec![
            Field::new("xmin", DataType::Float64, true),
            Field::new("ymin", DataType::Float64, true),
            Field::new("xmax", DataType::Float64, true),
            Field::new("ymax", DataType::Float64, true),
        ]
        .into();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("geometry", DataType::Binary, true),
            Field::new("bbox", DataType::Struct(bbox_fields.clone()), true),
        ]));

        // 40 rows in a single row group split into 4 pages of 10 rows each.
        let ids: Vec<i64> = (0..40).collect();
        let wkbs: Vec<&[u8]> = vec![&[0x01u8]; 40];
        let xmins: Vec<f64> = (0..40).map(|i| (i / 10 * 10) as f64).collect();
        let ymins: Vec<f64> = (0..40).map(|i| (i / 10 * 10) as f64).collect();
        let xmaxs: Vec<f64> = (0..40).map(|i| (i / 10 * 10 + 1) as f64).collect();
        let ymaxs: Vec<f64> = (0..40).map(|i| (i / 10 * 10 + 1) as f64).collect();

        let bbox = StructArray::new(
            bbox_fields,
            vec![
                Arc::new(Float64Array::from(xmins)) as ArrayRef,
                Arc::new(Float64Array::from(ymins)) as ArrayRef,
                Arc::new(Float64Array::from(xmaxs)) as ArrayRef,
                Arc::new(Float64Array::from(ymaxs)) as ArrayRef,
            ],
            None,
        );

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids)) as ArrayRef,
                Arc::new(BinaryArray::from_vec(wkbs)) as ArrayRef,
                Arc::new(bbox) as ArrayRef,
            ],
        )
        .unwrap();

        let geo_meta = r#"{
            "version": "1.1.0",
            "primary_column": "geometry",
            "columns": {
                "geometry": {
                    "encoding": "WKB",
                    "geometry_types": ["Point"],
                    "bbox": [0.0, 0.0, 31.0, 31.0],
                    "covering": {
                        "bbox": {
                            "xmin": ["bbox", "xmin"],
                            "ymin": ["bbox", "ymin"],
                            "xmax": ["bbox", "xmax"],
                            "ymax": ["bbox", "ymax"]
                        }
                    }
                }
            }
        }"#;

        let props = WriterProperties::builder()
            .set_compression(Compression::UNCOMPRESSED)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_max_row_group_row_count(Some(100))
            .set_data_page_row_count_limit(10)
            .set_key_value_metadata(Some(vec![KeyValue::new(
                "geo".to_string(),
                geo_meta.to_string(),
            )]))
            .build();

        let file = std::fs::File::create(&path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let ctx = setup_context();
        let udf: ScalarUDF = SimpleScalarUDF::new_with_signature(
            "st_intersects",
            Signature::any(2, Volatility::Immutable),
            DataType::Boolean,
            Arc::new(|_args| Ok(ScalarValue::Boolean(Some(true)).into())),
        )
        .into();

        let window = create_scalar(
            Some("POLYGON ((10.2 10.2, 10.8 10.2, 10.8 10.8, 10.2 10.8, 10.2 10.2))"),
            &WKB_GEOMETRY,
        );
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();

        let df = ctx
            .table(path.to_str().unwrap())
            .await
            .unwrap()
            .filter(udf.call(vec![
                col("geometry"),
                Expr::Literal(window, Some(storage_field.metadata().into())),
            ]))
            .unwrap();

        let batches_out = df.collect().await.unwrap();
        let returned_ids: Vec<i64> = batches_out
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        // Dummy UDF always returns true, so only page 1 (rows 10..20) should be returned
        // once page-level bbox pruning skips pages 0, 2, and 3.
        assert_eq!(returned_ids, (10..20).collect::<Vec<i64>>());

        // Verify EXPLAIN ANALYZE reports the page-level spatial pruning metric.
        let df_explain = ctx
            .table(path.to_str().unwrap())
            .await
            .unwrap()
            .filter(udf.call(vec![
                col("geometry"),
                Expr::Literal(
                    create_scalar(
                        Some("POLYGON ((10.2 10.2, 10.8 10.2, 10.8 10.8, 10.2 10.8, 10.2 10.2))"),
                        &WKB_GEOMETRY,
                    ),
                    Some(storage_field.metadata().into()),
                ),
            ]))
            .unwrap()
            .explain(false, true)
            .unwrap();
        let explain_batches = df_explain.collect().await.unwrap();
        let explain_text = format!("{explain_batches:?}");
        assert!(
            explain_text.contains("pages_spatial_pruned=4 total \\u{2192} 1 matched")
                || explain_text.contains("pages_spatial_pruned=4 total \u{2192} 1 matched"),
            "Expected pages_spatial_pruned metric in explain analyze output, got: {explain_text}"
        );
    }

    struct PagedBboxFileOptions<'a> {
        geoparquet_version: &'a str,
        native_geo: bool,
        use_float32: bool,
        null_first_page: bool,
        include_z_covering: bool,
        stats_enabled: parquet::file::properties::EnabledStatistics,
        max_row_group_rows: usize,
        page_rows: usize,
        num_rows: usize,
    }

    fn write_paged_bbox_test_file(path: &std::path::Path, opts: &PagedBboxFileOptions<'_>) {
        use arrow_array::{
            ArrayRef, BinaryArray, Float32Array, Float64Array, Int64Array, StructArray,
        };
        use arrow_schema::Fields;
        use parquet::{
            arrow::ArrowWriter,
            basic::Compression,
            file::{metadata::KeyValue, properties::WriterProperties},
        };

        let coord_type = if opts.use_float32 {
            DataType::Float32
        } else {
            DataType::Float64
        };
        let mut fields = vec![
            Field::new("xmin", coord_type.clone(), true),
            Field::new("ymin", coord_type.clone(), true),
            Field::new("xmax", coord_type.clone(), true),
            Field::new("ymax", coord_type.clone(), true),
        ];
        if opts.include_z_covering {
            fields.push(Field::new("zmin", coord_type.clone(), true));
            fields.push(Field::new("zmax", coord_type.clone(), true));
        }
        let bbox_fields: Fields = fields.into();

        let geom_field = if opts.native_geo {
            WKB_GEOMETRY.to_storage_field("geometry", true).unwrap()
        } else {
            Field::new("geometry", DataType::Binary, true)
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            geom_field,
            Field::new("bbox", DataType::Struct(bbox_fields.clone()), true),
        ]));

        let ids: Vec<i64> = (0..opts.num_rows as i64).collect();
        let wkbs: Vec<&[u8]> = vec![&[0x01u8]; opts.num_rows];
        let coord_opt = |i: usize, offset: f64| -> Option<f64> {
            if opts.null_first_page && i < opts.page_rows {
                None
            } else {
                Some(((i / opts.page_rows) * 10) as f64 + offset)
            }
        };
        let mk_col = |offset: f64| -> ArrayRef {
            if opts.use_float32 {
                Arc::new(Float32Array::from(
                    (0..opts.num_rows)
                        .map(|i| coord_opt(i, offset).map(|v| v as f32))
                        .collect::<Vec<_>>(),
                ))
            } else {
                Arc::new(Float64Array::from(
                    (0..opts.num_rows)
                        .map(|i| coord_opt(i, offset))
                        .collect::<Vec<_>>(),
                ))
            }
        };

        let mut bbox_arrays = vec![mk_col(0.0), mk_col(0.0), mk_col(1.0), mk_col(1.0)];
        if opts.include_z_covering {
            bbox_arrays.push(mk_col(0.0));
            bbox_arrays.push(mk_col(5.0));
        }
        let bbox = StructArray::new(bbox_fields, bbox_arrays, None);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(ids)) as ArrayRef,
                Arc::new(BinaryArray::from_vec(wkbs)) as ArrayRef,
                Arc::new(bbox) as ArrayRef,
            ],
        )
        .unwrap();

        let z_covering = if opts.include_z_covering {
            r#", "zmin": ["bbox", "zmin"], "zmax": ["bbox", "zmax"]"#
        } else {
            ""
        };
        let geometry_types = if opts.include_z_covering {
            r#"["Point Z"]"#
        } else {
            r#"["Point"]"#
        };
        let geoparquet_version = opts.geoparquet_version;
        let geo_meta = format!(
            r#"{{
                "version": "{geoparquet_version}",
                "primary_column": "geometry",
                "columns": {{
                    "geometry": {{
                        "encoding": "WKB",
                        "geometry_types": {geometry_types},
                        "bbox": [0.0, 0.0, 31.0, 31.0],
                        "covering": {{
                            "bbox": {{
                                "xmin": ["bbox", "xmin"],
                                "ymin": ["bbox", "ymin"],
                                "xmax": ["bbox", "xmax"],
                                "ymax": ["bbox", "ymax"]{z_covering}
                            }}
                        }}
                    }}
                }}
            }}"#
        );

        let props = WriterProperties::builder()
            .set_compression(Compression::UNCOMPRESSED)
            .set_dictionary_enabled(false)
            .set_statistics_enabled(opts.stats_enabled)
            .set_max_row_group_row_count(Some(opts.max_row_group_rows))
            .set_data_page_row_count_limit(opts.page_rows)
            .set_write_batch_size(opts.page_rows)
            .set_key_value_metadata(Some(vec![KeyValue::new("geo".to_string(), geo_meta)]))
            .build();

        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
        let mut offset = 0;
        while offset < batch.num_rows() {
            let len = opts.page_rows.min(batch.num_rows() - offset);
            writer.write(&batch.slice(offset, len)).unwrap();
            offset += len;
        }
        writer.close().unwrap();
    }

    async fn query_dummy_spatial_ids(
        ctx: &SessionContext,
        path: &std::path::Path,
        udf_name: &str,
        wkt: &str,
    ) -> Vec<i64> {
        use arrow_array::Int64Array;

        let udf: ScalarUDF = SimpleScalarUDF::new_with_signature(
            udf_name,
            Signature::any(2, Volatility::Immutable),
            DataType::Boolean,
            Arc::new(|_args| Ok(ScalarValue::Boolean(Some(true)).into())),
        )
        .into();
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let window = create_scalar(Some(wkt), &WKB_GEOMETRY);
        let df = ctx
            .table(path.to_str().unwrap())
            .await
            .unwrap()
            .filter(udf.call(vec![
                col("geometry"),
                Expr::Literal(window, Some(storage_field.metadata().into())),
            ]))
            .unwrap();
        df.collect()
            .await
            .unwrap()
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect()
    }

    #[rstest]
    #[tokio::test]
    async fn page_level_pruning_geoparquet_2_0_with_bbox_column(
        #[values("st_intersects", "st_covers", "st_contains", "st_within")] udf_name: &str,
    ) {
        use parquet::file::properties::EnabledStatistics;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let path = dir.path().join("paged_bbox_v20.parquet");
        write_paged_bbox_test_file(
            &path,
            &PagedBboxFileOptions {
                geoparquet_version: "2.0.0",
                native_geo: true,
                use_float32: false,
                null_first_page: false,
                include_z_covering: false,
                stats_enabled: EnabledStatistics::Page,
                max_row_group_rows: 100,
                page_rows: 10,
                num_rows: 40,
            },
        );

        let ctx = setup_context();
        let ids = query_dummy_spatial_ids(
            &ctx,
            &path,
            udf_name,
            "POLYGON ((10.2 10.2, 10.8 10.2, 10.8 10.8, 10.2 10.8, 10.2 10.2))",
        )
        .await;
        assert_eq!(ids, (10..20).collect::<Vec<i64>>());
    }

    #[tokio::test]
    async fn page_level_pruning_distance_predicate() {
        use arrow_array::Int64Array;
        use datafusion::prelude::lit;
        use parquet::file::properties::EnabledStatistics;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let path = dir.path().join("paged_bbox_dist.parquet");
        write_paged_bbox_test_file(
            &path,
            &PagedBboxFileOptions {
                geoparquet_version: "1.1.0",
                native_geo: false,
                use_float32: false,
                null_first_page: false,
                include_z_covering: false,
                stats_enabled: EnabledStatistics::Page,
                max_row_group_rows: 100,
                page_rows: 10,
                num_rows: 40,
            },
        );

        let ctx = setup_context();
        let dist_udf: ScalarUDF = SimpleScalarUDF::new_with_signature(
            "st_distance",
            Signature::any(2, Volatility::Immutable),
            DataType::Float64,
            Arc::new(|_args| Ok(ScalarValue::Float64(Some(0.0)).into())),
        )
        .into();
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let point = create_scalar(Some("POINT (20.5 20.5)"), &WKB_GEOMETRY);
        let df = ctx
            .table(path.to_str().unwrap())
            .await
            .unwrap()
            .filter(
                dist_udf
                    .call(vec![
                        col("geometry"),
                        Expr::Literal(point, Some(storage_field.metadata().into())),
                    ])
                    .lt_eq(lit(0.5f64)),
            )
            .unwrap();
        let ids: Vec<i64> = df
            .collect()
            .await
            .unwrap()
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(ids, (20..30).collect::<Vec<i64>>());
    }

    #[tokio::test]
    async fn page_level_pruning_respects_disable_page_index_and_pruning() {
        use parquet::file::properties::EnabledStatistics;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let path = dir.path().join("paged_bbox_flags.parquet");
        write_paged_bbox_test_file(
            &path,
            &PagedBboxFileOptions {
                geoparquet_version: "1.1.0",
                native_geo: false,
                use_float32: false,
                null_first_page: false,
                include_z_covering: false,
                stats_enabled: EnabledStatistics::Page,
                max_row_group_rows: 100,
                page_rows: 10,
                num_rows: 40,
            },
        );
        let window_wkt = "POLYGON ((10.2 10.2, 10.8 10.2, 10.8 10.8, 10.2 10.8, 10.2 10.2))";

        // Disabling page index skips page pruning while still allowing the file/RG scan.
        let ctx = setup_context();
        ctx.sql("SET datafusion.execution.parquet.enable_page_index TO false")
            .await
            .unwrap();
        assert_eq!(
            query_dummy_spatial_ids(&ctx, &path, "st_intersects", window_wkt).await,
            (0..40).collect::<Vec<i64>>()
        );

        // Disabling pruning entirely skips file, row-group, and page pruning.
        let ctx = setup_context();
        ctx.sql("SET datafusion.execution.parquet.pruning TO false")
            .await
            .unwrap();
        assert_eq!(
            query_dummy_spatial_ids(&ctx, &path, "st_intersects", window_wkt).await,
            (0..40).collect::<Vec<i64>>()
        );

        // Chunk-only statistics (no page index) fail open and return all rows.
        let chunk_only_path = dir.path().join("chunk_only.parquet");
        write_paged_bbox_test_file(
            &chunk_only_path,
            &PagedBboxFileOptions {
                geoparquet_version: "1.1.0",
                native_geo: false,
                use_float32: false,
                null_first_page: false,
                include_z_covering: false,
                stats_enabled: EnabledStatistics::Chunk,
                max_row_group_rows: 100,
                page_rows: 10,
                num_rows: 40,
            },
        );
        let ctx = setup_context();
        assert_eq!(
            query_dummy_spatial_ids(&ctx, &chunk_only_path, "st_intersects", window_wkt).await,
            (0..40).collect::<Vec<i64>>()
        );
    }

    #[tokio::test]
    async fn page_level_pruning_float32_null_page_and_3d_covering() {
        use parquet::file::properties::EnabledStatistics;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let path = dir.path().join("paged_bbox_f32_3d_null.parquet");
        write_paged_bbox_test_file(
            &path,
            &PagedBboxFileOptions {
                geoparquet_version: "1.1.0",
                native_geo: false,
                use_float32: true,
                null_first_page: true,
                include_z_covering: true,
                stats_enabled: EnabledStatistics::Page,
                max_row_group_rows: 100,
                page_rows: 10,
                num_rows: 40,
            },
        );

        // Confirm the writer actually emitted 4 pages with an all-null page 0 for bbox.xmin.
        let file = std::fs::File::open(&path).unwrap();
        let pm = parquet::file::metadata::ParquetMetaDataReader::new()
            .with_page_index_policy(parquet::file::metadata::PageIndexPolicy::Required)
            .parse_and_finish(&file)
            .unwrap();
        let xmin_col_idx = &pm.column_index().unwrap()[0][2];
        assert_eq!(xmin_col_idx.num_pages(), 4);
        assert!(xmin_col_idx.is_null_page(0));
        assert!(!xmin_col_idx.is_null_page(1));

        let ctx = setup_context();
        // Page 0 has null bbox (kept, fail-open), page 1 matches [10, 11]^2, pages 2 and 3 skipped.
        let mut expected: Vec<i64> = (0..10).collect();
        expected.extend(10..20);
        let ids = query_dummy_spatial_ids(
            &ctx,
            &path,
            "st_intersects",
            "POLYGON ((10.2 10.2, 10.8 10.2, 10.8 10.8, 10.2 10.8, 10.2 10.2))",
        )
        .await;
        assert_eq!(ids, expected);

        // ST_HasZ must never prune on 2D XY bbox covering pages.
        let has_z_udf: ScalarUDF = SimpleScalarUDF::new_with_signature(
            "st_hasz",
            Signature::any(1, Volatility::Immutable),
            DataType::Boolean,
            Arc::new(|_args| Ok(ScalarValue::Boolean(Some(true)).into())),
        )
        .into();
        let df = ctx
            .table(path.to_str().unwrap())
            .await
            .unwrap()
            .filter(has_z_udf.call(vec![col("geometry")]))
            .unwrap();
        let count: usize = df
            .collect()
            .await
            .unwrap()
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(count, 40);
    }

    #[tokio::test]
    async fn page_level_pruning_composes_with_row_group_pruning_and_filter_pushdown() {
        use arrow_array::Int64Array;
        use datafusion::prelude::lit;
        use parquet::file::properties::EnabledStatistics;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let path = dir.path().join("paged_bbox_multi_rg.parquet");
        // 2 row groups (0..20, 20..40) with 2 pages of 10 rows each.
        write_paged_bbox_test_file(
            &path,
            &PagedBboxFileOptions {
                geoparquet_version: "2.0.0",
                native_geo: true,
                use_float32: false,
                null_first_page: false,
                include_z_covering: false,
                stats_enabled: EnabledStatistics::Page,
                max_row_group_rows: 20,
                page_rows: 10,
                num_rows: 40,
            },
        );

        let ctx = setup_context();
        ctx.sql("SET datafusion.execution.parquet.pushdown_filters TO true")
            .await
            .unwrap();
        let udf: ScalarUDF = SimpleScalarUDF::new_with_signature(
            "st_intersects",
            Signature::any(2, Volatility::Immutable),
            DataType::Boolean,
            Arc::new(|_args| Ok(ScalarValue::Boolean(Some(true)).into())),
        )
        .into();
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let window = create_scalar(
            Some("POLYGON ((20.2 20.2, 20.8 20.2, 20.8 20.8, 20.2 20.8, 20.2 20.2))"),
            &WKB_GEOMETRY,
        );
        let df = ctx
            .table(path.to_str().unwrap())
            .await
            .unwrap()
            .filter(
                udf.call(vec![
                    col("geometry"),
                    Expr::Literal(window, Some(storage_field.metadata().into())),
                ])
                .and(col("id").gt_eq(lit(25i64))),
            )
            .unwrap();
        let ids: Vec<i64> = df
            .collect()
            .await
            .unwrap()
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        // RG 0 skipped by covering RG pruning, page 3 (30..40) skipped by page pruning,
        // and rows 20..25 filtered by DataFusion's pushed-down id >= 25 predicate.
        assert_eq!(ids, (25..30).collect::<Vec<i64>>());
    }
}
