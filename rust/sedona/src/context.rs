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
    collections::{HashMap, VecDeque},
    sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard},
};

use crate::exec::{create_plan_from_sql, resolve_sedona_catalog_ddl};
use crate::lazy_object_store::LazyObjectStoreRegistry;
use crate::object_storage::{
    ensure_object_store_registered_with_options, register_object_store_and_config_extensions,
};
use crate::read::{read_provider, resolve_read_format};
use crate::type_planner::SedonaTypePlanner;
use crate::url_table::install_sedona_url_table;
use crate::{
    catalog::SedonaCatalogRegistry,
    random_geometry_provider::RandomGeometryFunction,
    show::{show_dataframe, DisplayTableOptions},
};
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Schema};
use async_trait::async_trait;
use datafusion::datasource::file_format::{format_as_file_type, FileFormatFactory};
use datafusion::datasource::{provider_as_source, MemTable, TableProvider};
use datafusion::physical_optimizer::sanity_checker::SanityCheckPlan;
use datafusion::{
    common::plan_err,
    error::{DataFusionError, Result},
    execution::{
        context::DataFilePaths,
        runtime_env::{RuntimeEnv, RuntimeEnvBuilder},
        SessionStateBuilder,
    },
    prelude::{CsvReadOptions, DataFrame, JsonReadOptions, SessionConfig, SessionContext},
    sql::parser::{DFParser, Statement},
};
use datafusion::{dataframe::DataFrameWriteOptions, execution::memory_pool::MemoryLimit};
use datafusion_common::config::{CsvOptions, JsonOptions};
use datafusion_common::{not_impl_err, ParamValues, TableReference};
use datafusion_expr::dml::InsertOp;
use datafusion_expr::sqlparser::dialect::{dialect_from_str, Dialect};
use datafusion_expr::{
    AggregateUDFImpl, LogicalPlan, LogicalPlanBuilder, ScalarUDF, ScalarUDFImpl, SortExpr,
    UNNAMED_TABLE,
};
use datafusion_physical_plan::ExecutionPlan;
use parking_lot::Mutex;
use sedona_catalog::SedonaCatalogList;
use sedona_common::{sedona_internal_datafusion_err, SedonaOptions};
use sedona_datasource::format::ExternalFormatFactory;
use sedona_datasource::spec::ExternalFormatSpec;
use sedona_expr::scalar_udf::{IntoScalarKernelRefs, SedonaScalarUDF};
use sedona_expr::{
    aggregate_udf::{IntoSedonaAccumulatorRefs, SedonaAggregateUDF},
    function_set::FunctionSet,
};
use sedona_geoparquet::options::TableGeoParquetOptions;
use sedona_geoparquet::{
    format::GeoParquetFormatFactory,
    provider::{geoparquet_listing_table, GeoParquetReadOptions},
};
#[cfg(feature = "pointcloud")]
use sedona_pointcloud::las::{
    format::{Extension, LasFormatFactory},
    options::{GeometryEncoding, LasExtraBytes, LasOptions},
};
use sedona_raster_functions::rs_ensure_loaded::RsEnsureLoaded;
use sedona_schema::schema::SedonaSchema;
#[cfg(feature = "gpu")]
use sedona_spatial_join_gpu::options::GpuOptions;

use datafusion_execution::memory_pool::arrow::ArrowMemoryPool;
use datafusion_execution::memory_pool::MemoryConsumer;
use sedona_common::option::DEFAULT_RASTER_CACHE_MAX_BYTES;
use sedona_query_planner::{
    optimizer::{
        register_ensure_loaded_optimizer, register_sedona_analyzer_rules,
        register_spatial_join_logical_optimizer, register_spatial_order_optimizer,
    },
    query_planner::SedonaQueryPlanner,
    raster_materialization::RasterMaterializationRule,
};
use sedona_raster::chunk_cache::{InMemoryChunkCache, RasterChunkCache};
use sedona_raster::chunk_codec::ChunkCodec;
use sedona_raster::io_budget::RasterIoBudget;
use sedona_raster::raster_loader::{AsyncRasterLoader, RasterLoaderConfig, RasterLoaderRegistry};

/// Sedona SessionContext wrapper
///
/// As Sedona extends DataFusion, we also extend its context and include the
/// default geometry-specific functions and datasources (which may vary depending
/// on the feature flags used to build the sedona crate). This provides a common
/// interface for configuring the behaviour of
pub struct SedonaContext {
    pub ctx: SessionContext,
    catalogs: Arc<SedonaCatalogRegistry>,
    functions: RwLock<FunctionSet>,
    /// Per-session registry of async raster byte loaders, keyed by
    /// `outdb_format`. Held behind an `Arc<RwLock<…>>` so the registered
    /// `RS_EnsureLoaded` UDF instance and any extension crates' `register(&ctx)`
    /// entry points observe the same map. See
    /// [`SedonaContext::register_raster_loader`].
    raster_loader_registry: Arc<RwLock<RasterLoaderRegistry>>,
    /// Per-session cache of loaded OutDb band bytes, shared with the
    /// `RS_EnsureLoaded` UDF through the same config extension as the
    /// registry. See [`SedonaContext::raster_chunk_cache`].
    raster_chunk_cache: Arc<dyn RasterChunkCache>,
    /// The session's budget of blocking raster file operations, shared by
    /// the GDAL loader's pixel reads and `RS_FromPath`'s header opens. See
    /// [`SedonaContext::raster_io_budget`].
    raster_io_budget: RasterIoBudget,
}

impl SedonaContext {
    /// Creates a new context with default options
    pub fn new() -> Self {
        // This will panic only if the default build settings are
        // incorrect which we test!
        let state_builder = SessionStateBuilder::new_with_default_features()
            .with_type_planner(Arc::new(SedonaTypePlanner));
        let state_builder = register_sedona_analyzer_rules(state_builder).unwrap();
        let state_builder = register_spatial_order_optimizer(state_builder).unwrap();
        Self::finish_new(SessionContext::new_with_state(state_builder.build()), false).unwrap()
    }

    /// Creates a new context with default interactive options
    ///
    /// Initializes a context from the current environment and registers access
    /// to the local file system.
    pub async fn new_local_interactive() -> Result<Self> {
        let rt_builder = RuntimeEnvBuilder::new();
        let runtime_env = rt_builder.build_arc()?;
        Self::new_local_interactive_with_runtime_env(runtime_env).await
    }

    pub async fn new_local_interactive_with_runtime_env(
        runtime_env: Arc<RuntimeEnv>,
    ) -> Result<Self> {
        // These three objects enable configuring various elements of the runtime.
        // Eventually we probably want to have a common set of configuration parameters
        // exposed via the CLI/Python as arguments, via ADBC as connection options,
        // and perhaps for all of these initializing them optionally from environment
        // variables.
        let session_config = SessionConfig::from_env()?.with_information_schema(true);
        let mut session_config = session_config.with_option_extension(SedonaOptions::default());
        let target_partitions = session_config.target_partitions();

        // Always register the PROJ LazyProjEngine by default (if PROJ is not configured
        // before it is used an error will be raised).
        let opts = session_config
            .options_mut()
            .extensions
            .get_mut::<SedonaOptions>()
            .ok_or_else(|| sedona_internal_datafusion_err!("SedonaOptions not available"))?;
        opts.runtime = opts
            .runtime
            .with_crs_engine(Arc::new(sedona_proj::transform::LazyProjEngine));

        // Set the spilled batch in-memory size threshold to 5% of the per-partition memory limit,
        // with a minimum of 10MB. Batches larger than this threshold will be broken into smaller batches
        // before writing to spill files. This is to avoid overshooting memory limit when reading super
        // large spilled batches.
        const SPILLED_BATCH_THRESHOLD_PERCENT_DIVISOR: usize = 20; // 5% == 1 / 20
        const MIN_SPILLED_BATCH_IN_MEMORY_THRESHOLD_BYTES: usize = 10 * 1024 * 1024; // 10MB

        // Likewise scale the byte budget for one batch of materialized rasters
        // (`sedona.raster.max_batch_bytes`, applied per partition) to 1/8 of the
        // per-partition limit, floored at 16MB and never above the unbounded
        // default: 16 GiB on 16 partitions gives a 1 GiB share and a 128 MiB
        // budget; 2 GiB on 16 partitions hits the 16 MiB floor. A later
        // `SET sedona.raster.max_batch_bytes` overrides this.
        const RASTER_BATCH_BUDGET_DIVISOR: usize = 8;
        const MIN_RASTER_MAX_BATCH_BYTES: usize = 16 * 1024 * 1024; // 16MB

        // The raster chunk cache keeps loaded OutDb bytes across queries. Its
        // budget only counts entries that no batch references, and every
        // entry is claimed from the memory pool, so under a memory limit it is
        // capped at an eighth of the limit rather than the unbounded default.
        // Provisional, to be tuned with the rest of bounded execution.
        const RASTER_CACHE_LIMIT_DIVISOR: usize = 8;
        if let MemoryLimit::Finite(memory_limit) = runtime_env.memory_pool.memory_limit() {
            let per_partition_memory_limit = memory_limit.div_ceil(target_partitions);
            opts.spatial_join.spilled_batch_in_memory_size_threshold = per_partition_memory_limit
                .div_ceil(SPILLED_BATCH_THRESHOLD_PERCENT_DIVISOR)
                .max(MIN_SPILLED_BATCH_IN_MEMORY_THRESHOLD_BYTES);
            opts.raster.max_batch_bytes = (per_partition_memory_limit
                / RASTER_BATCH_BUDGET_DIVISOR)
                .max(MIN_RASTER_MAX_BATCH_BYTES)
                .min(opts.raster.max_batch_bytes);
            opts.raster.cache_max_bytes =
                DEFAULT_RASTER_CACHE_MAX_BYTES.min(memory_limit / RASTER_CACHE_LIMIT_DIVISOR);
        }

        // Register the spatial join planner extension
        #[allow(unused_mut)]
        let mut planner = SedonaQueryPlanner::new();
        #[cfg(feature = "spatial-join")]
        {
            use sedona_spatial_join::physical_planner::DefaultSpatialJoinPhysicalPlanner;

            planner = planner.with_spatial_join_physical_planner(Arc::new(
                DefaultSpatialJoinPhysicalPlanner::new(),
            ));

            // Register the geography join after the default planner
            // If a query is not supported, it falls back to the default planner.
            #[cfg(feature = "s2geography")]
            {
                use sedona_spatial_join_geography::physical_planner::GeographySpatialJoinPhysicalPlanner;

                planner = planner.with_spatial_join_physical_planner(Arc::new(
                    GeographySpatialJoinPhysicalPlanner::new(),
                ));
            }

            // Register the GPU join after the default planner
            // If a query is not supported, it falls back to the default planner.
            #[cfg(feature = "gpu")]
            {
                use sedona_spatial_join_gpu::physical_planner::GpuSpatialJoinPhysicalPlanner;

                planner = planner.with_spatial_join_physical_planner(Arc::new(
                    GpuSpatialJoinPhysicalPlanner::new(),
                ));
            }

            // Register the raster join last so it is consulted before the GPU
            // planner (planners are tried in reverse registration order). It
            // recognizes raster/geometry predicates and declines everything else
            // with `None`, so a raster predicate is handled here rather than
            // reaching the GPU planner — which would otherwise hard-error on a
            // raster operand when `GpuOptions.fallback_to_cpu` is false. Anything
            // it declines falls through to the GPU/geography/default planners.
            {
                use sedona_spatial_join_raster::physical_planner::RasterSpatialJoinPhysicalPlanner;

                planner = planner.with_spatial_join_physical_planner(Arc::new(
                    RasterSpatialJoinPhysicalPlanner::new(),
                ));
            }
        }

        // Register the geography bounder for spherical edge types. This enables geography
        // statistics in Parquet files and geography row-group pruning.
        #[cfg(feature = "s2geography")]
        {
            opts.runtime = opts.runtime.with_bounder(
                sedona_geometry::types::Edges::Spherical,
                Arc::new(sedona_s2geography::rect_bounder::WkbGeographyBounder::default()),
            )?;
        }

        // Inject the statically-set accumulator factory, which allows arrow-rs Parquet writer
        // to write Geography statistics based on the geography bounders in our SedonaRuntime.
        let init_result =
            sedona_geoparquet::statistics_accumulator::SedonaGeoStatsAccumulatorFactory::try_init(
                &opts.runtime,
            );
        if let Err(init_err) = init_result {
            if !matches!(init_err, DataFusionError::ParquetError(_)) {
                return Err(init_err);
            }
        }

        #[cfg(feature = "pointcloud")]
        let session_config = session_config.with_option_extension(
            LasOptions::default()
                .with_geometry_encoding(GeometryEncoding::Wkb)
                .with_las_extra_bytes(LasExtraBytes::Typed),
        );

        #[cfg(feature = "gpu")]
        let session_config = session_config.with_option_extension(GpuOptions::default());

        let mut state_builder = SessionStateBuilder::new()
            .with_default_features()
            .with_runtime_env(runtime_env)
            .with_config(session_config)
            .with_type_planner(Arc::new(SedonaTypePlanner));

        state_builder = register_sedona_analyzer_rules(state_builder)?;
        state_builder = register_spatial_join_logical_optimizer(state_builder)?;
        state_builder = register_ensure_loaded_optimizer(state_builder)?;
        state_builder = register_spatial_order_optimizer(state_builder)?;
        // Plan raster materialization: byte-bounded load batches, spread by
        // raster source (see `sedona_query_planner::raster_materialization`).
        state_builder =
            state_builder.with_physical_optimizer_rule(Arc::new(RasterMaterializationRule));
        // It runs after DataFusion's own `SanityCheckPlan`, so check again:
        // a rewrite that broke a parent's ordering or distribution
        // requirement fails at planning rather than returning wrong rows.
        state_builder =
            state_builder.with_physical_optimizer_rule(Arc::new(SanityCheckPlan::new()));
        state_builder = state_builder.with_query_planner(Arc::new(planner));

        let mut state = state_builder.build();

        // Register GeoParquet file format
        state.register_file_format(Arc::new(GeoParquetFormatFactory::new()), true)?;

        // GeoTIFF is one concrete registration of the generic GDAL raster
        // reader. Additional GDAL-supported extensions can use the same
        // parameterized factory without changing the reader implementation.
        for factory in sedona_raster_gdal::register::default_file_format_factories() {
            state.register_file_format(factory, false)?;
        }

        #[cfg(feature = "pointcloud")]
        {
            state.register_file_format(Arc::new(LasFormatFactory::new(Extension::Laz)), false)?;
            state.register_file_format(Arc::new(LasFormatFactory::new(Extension::Las)), false)?;
        }

        // Enable dynamic file query (i.e., select * from 'filename').
        // Uses SedonaDB's resolver instead of DataFusion's
        // `enable_url_table` so directory-shaped external formats (Zarr)
        // resolve to a single-object table rather than a listing over the
        // directory's contents.
        let ctx = SessionContext::new_with_state(state);

        // Load the configured catalogs before finishing context setup below.
        ctx.refresh_catalogs().await?;

        // Install URL resolution before the session catalog registry so it is
        // part of the built-in fallback rather than another outer wrapper.
        install_sedona_url_table(&ctx);

        Self::finish_new(ctx, true)
    }

    fn finish_new(ctx: SessionContext, dynamic_object_store: bool) -> Result<Self> {
        // The cache's budget starts at `sedona.raster.cache_max_bytes`
        // (derived above under a memory limit, the default otherwise) and
        // follows `SET` from then on (see below). Every cached allocation is
        // claimed from the session's memory pool for as long as any holder
        // keeps it alive.
        let cache_max_bytes = ctx
            .state()
            .config()
            .options()
            .extensions
            .get::<SedonaOptions>()
            .map(|opts| opts.raster.cache_max_bytes)
            .unwrap_or(DEFAULT_RASTER_CACHE_MAX_BYTES);
        let pool = ArrowMemoryPool::new(
            Arc::clone(&ctx.runtime_env().memory_pool),
            MemoryConsumer::new("RasterChunkCache"),
        );
        let raster_chunk_cache: Arc<dyn RasterChunkCache> =
            Arc::new(InMemoryChunkCache::new(cache_max_bytes).with_memory_pool(Arc::new(pool)));

        let catalogs = Arc::new(SedonaCatalogRegistry::new(
            ctx.state().catalog_list().clone(),
            ctx.state_weak_ref(),
            dynamic_object_store,
        ));
        ctx.register_catalog_list(catalogs.clone());

        let mut out = Self {
            ctx,
            catalogs,
            functions: RwLock::new(FunctionSet::new()),
            raster_loader_registry: Arc::new(RwLock::new(RasterLoaderRegistry::new())),
            raster_chunk_cache,
            raster_io_budget: RasterIoBudget::default(),
        };

        // Work around https://github.com/apache/datafusion/issues/24933:
        // physical scalar subqueries discard Arrow field metadata.
        // Read before the session state is locked below: `runtime_env()`
        // takes that lock itself.
        let mut object_stores = Arc::clone(&out.ctx.runtime_env().object_store_registry);
        if dynamic_object_store {
            object_stores = Arc::new(LazyObjectStoreRegistry::new(object_stores));
        }
        let state_ref = out.ctx.state_ref();
        let mut state = state_ref.write();
        state
            .config_mut()
            .options_mut()
            .optimizer
            .enable_physical_uncorrelated_scalar_subquery = false;

        // The default context does not yet carry Sedona's configuration
        // extension, while the interactive context was configured above.
        let extensions = &mut state.config_mut().options_mut().extensions;
        if extensions.get::<SedonaOptions>().is_none() {
            extensions.insert(SedonaOptions::default());
        }

        // SedonaContext::new() does not pass through the interactive
        // constructor, so install the default geography bounder here as well.
        #[cfg(feature = "s2geography")]
        {
            use sedona_geometry::types::Edges;

            let options = extensions
                .get_mut::<SedonaOptions>()
                .expect("SedonaOptions was installed above");
            if options
                .runtime
                .bounder_factory()
                .bounder_for_edge_type(Edges::Spherical)
                .is_none()
            {
                options.runtime = options.runtime.with_bounder(
                    Edges::Spherical,
                    Arc::new(sedona_s2geography::rect_bounder::WkbGeographyBounder::default()),
                )?;
            }
        }

        // Stash a clone of the shared registry handle inside
        // `ConfigOptions` via the `RasterLoaderConfig` extension. The
        // RS_EnsureLoaded UDF reads from there at dispatch time —
        // `ScalarUDFImpl::invoke_with_args` only receives
        // `Arc<ConfigOptions>`, so this is the path that keeps the
        // registry reachable at the UDF's invocation site. Mirrors how
        // `SedonaRuntime` works inside `SedonaOptions`.
        //
        // Writes through `SedonaContext::register_raster_loader` (which
        // mutates the Arc held in `out.raster_loader_registry`) are immediately
        // visible to UDF reads through this config extension because
        // both handles share the same `RwLock`.
        //
        // The same extension carries the session's I/O budget, which the GDAL
        // loader registered below also draws on, so `RS_FromPath`'s header
        // opens and the loader's pixel reads are capped together.
        //
        // `install` sizes the budget and the cache from
        // `sedona.raster.gdal_open_concurrency` and `sedona.raster.cache_max_bytes`
        // and hands both to the runtime as the session's `RasterResources`:
        // `SET` resizes them through it as it happens. Each query reads its
        // options from the snapshot taken when it was planned, and none of
        // them resizes anything, so a query planned before a `SET` cannot
        // undo it.
        let loader_config =
            RasterLoaderConfig::from_handle(Arc::clone(&out.raster_loader_registry))
                .with_cache(Arc::clone(&out.raster_chunk_cache))
                .with_io_budget(out.raster_io_budget.clone())
                .with_object_stores(Arc::clone(&object_stores));
        let fetch_limits = loader_config.fetch_limits();
        loader_config.install(extensions);
        drop(state);

        // Register the RS_EnsureLoaded UDF. It pulls the registry out of
        // `args.config_options` at dispatch time, so it doesn't need to
        // close over the Arc itself — the UDF instance is
        // session-agnostic. The logical optimizer rule registered above
        // (`register_ensure_loaded_optimizer`) resolves this UDF from the
        // function registry at rewrite time, so it must be registered
        // before any query is planned.
        out.ctx
            .register_udf(ScalarUDF::new_from_impl(RsEnsureLoaded::new()));

        // Register the GDAL raster byte loader. `sedona-raster-gdal` is a
        // mandatory dep on `sedona`, but libgdal itself is dlopen'd
        // lazily by `sedona-gdal` (workspace-default-features = false),
        // so this registration is safe on systems without libgdal —
        // the loader's `load()` call will surface a clean "libgdal not
        // found" error when first invoked, but registration and import
        // succeed regardless.
        out.register_raster_loader(Arc::new(
            sedona_raster_gdal::GdalLoader::new().with_budget(out.raster_io_budget.clone()),
        ));
        out.register_chunk_codec(Arc::new(sedona_raster_gdal::GdalCodec::new()));
        // `sedona.zarr` reads its array's chunks while decoding, through the
        // session's stores and request slots but its own byte budget.
        out.register_chunk_codec(Arc::new(sedona_raster_zarr::ZarrCodec::new(
            sedona_raster::chunk_codec::ChunkIo::new(object_stores, fetch_limits.for_decoders()),
        )));

        // Register table functions
        out.ctx.register_udtf(
            "sd_random_geometry",
            Arc::new(RandomGeometryFunction::default()),
        );

        out.register_function_set(sedona_raster_gdal::register::default_function_set());

        // Always register default function set
        out.register_function_set(sedona_functions::register::default_function_set());

        // Use geoarrow-c's fast WKT/WKB parsers and Ryu-backed WKT writer.
        out.register_scalar_kernels(sedona_geoarrow_c::register::scalar_kernels().into_iter())?;

        // Register geos scalar kernels if built with geos support
        #[cfg(feature = "geos")]
        out.register_scalar_kernels(sedona_geos::register::scalar_kernels().into_iter())?;

        // Register geos aggregate UDFs if built with geos support
        #[cfg(feature = "geos")]
        out.register_aggregate_udfs(sedona_geos::register::aggregate_udfs().into_iter())?;

        // Register geo kernels if built with geo support
        #[cfg(feature = "geo")]
        out.register_scalar_kernels(sedona_geo::register::scalar_kernels().into_iter())?;

        #[cfg(feature = "tg")]
        out.register_scalar_kernels(sedona_tg::register::scalar_kernels().into_iter())?;

        // Register geo aggregate UDFs if built with geo support
        #[cfg(feature = "geo")]
        out.register_aggregate_udfs(sedona_geo::register::aggregate_udfs().into_iter())?;

        // Register s2geography scalar kernels if built with s2geography support
        #[cfg(feature = "s2geography")]
        out.register_s2geography()?;

        // Always register raster functions
        out.register_function_set(sedona_raster_functions::register::default_function_set());

        Ok(out)
    }

    #[cfg(feature = "s2geography")]
    fn register_s2geography(&mut self) -> Result<()> {
        use sedona_functions::sd_order_lnglat;

        self.register_scalar_kernels(sedona_s2geography::register::scalar_kernels()?.into_iter())?;

        let sd_order_kernel =
            sd_order_lnglat::OrderLngLat::new(sedona_s2geography::utils::s2_cell_id_from_lnglat);
        self.register_scalar_kernels([("sd_order", sd_order_kernel)].into_iter())?;

        self.register_aggregate_udfs(sedona_s2geography::register::aggregate_udfs().into_iter())?;

        Ok(())
    }

    /// Register an async raster byte loader under a `format` key.
    ///
    /// Each loader declares the band `outdb_format` values it handles via
    /// `AsyncRasterLoader::supports_format`. At query time the
    /// `RS_EnsureLoaded` UDF matches each OutDb band's format against the
    /// registered loaders (most-recently-registered first) and dispatches
    /// the byte fetch through the first that accepts it.
    ///
    /// Used by both compiled-in backends (`sedona-raster-gdal`, the catch-all,
    /// registered first at bootstrap) and out-of-tree extensions
    /// (`sedona-raster-zarr::register(&ctx)` from user code after
    /// construction). Loaders registered later win for the formats they
    /// claim, so registration order matters: the catch-all goes first.
    pub fn register_raster_loader(&self, loader: Arc<dyn AsyncRasterLoader>) {
        // Lock poisoning here would mean a previous registrant panicked
        // mid-write — recover-by-ignoring matches how DataFusion handles
        // session-state writes elsewhere.
        if let Ok(mut guard) = self.raster_loader_registry.write() {
            guard.register(loader);
        }
    }

    /// Register a [`ChunkCodec`] for the codec name it reports. Bands whose
    /// `codecs` start with that name load through it; a later registration
    /// for the same name replaces an earlier one.
    pub fn register_chunk_codec(&self, codec: Arc<dyn ChunkCodec>) {
        if let Ok(mut guard) = self.raster_loader_registry.write() {
            guard.register_codec(codec);
        }
    }

    /// Register a foreign catalog list for this session.
    ///
    /// Later registrations take precedence over earlier foreign catalogs and
    /// DataFusion's built-in catalogs when names overlap in Sedona SQL. Foreign
    /// objects are not exposed through the synchronous DataFusion catalog API.
    pub fn register_catalog_list(&self, catalogs: Arc<dyn SedonaCatalogList>) {
        self.catalogs.register_foreign(catalogs);
    }

    /// Return the registry used to resolve built-in and foreign catalogs.
    pub fn catalog_registry(&self) -> &SedonaCatalogRegistry {
        &self.catalogs
    }

    /// Return the provider for a table resolved with Sedona catalog precedence.
    ///
    /// This is the catalog-aware counterpart to
    /// [`SessionContext::table_provider`]. Foreign catalogs registered later
    /// take precedence over earlier registrations and built-in catalogs.
    pub async fn table_provider(
        &self,
        table_ref: impl Into<TableReference>,
    ) -> Result<Arc<dyn TableProvider>> {
        let table_ref = table_ref.into();
        self.catalogs
            .table(table_ref.clone())
            .await?
            .ok_or_else(|| DataFusionError::Plan(format!("No table named '{}'", table_ref.table())))
    }

    /// Return a [`DataFrame`] for a table resolved with Sedona catalog precedence.
    ///
    /// Unlike [`SessionContext::table`], this also resolves tables from foreign
    /// [`SedonaCatalogList`] implementations.
    pub async fn table(&self, table_ref: impl Into<TableReference>) -> Result<DataFrame> {
        let table_ref = table_ref.into();
        let provider = self.table_provider(table_ref.clone()).await?;
        let plan =
            LogicalPlanBuilder::scan(table_ref, provider_as_source(provider), None)?.build()?;
        Ok(DataFrame::new(self.ctx.state(), plan))
    }

    /// The session's cache of loaded OutDb band bytes: inspect its
    /// [`stats`](RasterChunkCache::stats) or [`clear`](RasterChunkCache::clear)
    /// it. Its budget follows `sedona.raster.cache_max_bytes`, resized by
    /// each `SET`.
    pub fn raster_chunk_cache(&self) -> &Arc<dyn RasterChunkCache> {
        &self.raster_chunk_cache
    }

    /// The session's budget of blocking raster file operations in flight:
    /// the GDAL loader's pixel reads and `RS_FromPath`'s header opens both
    /// take a permit from it per file. Its limit follows
    /// `sedona.raster.gdal_open_concurrency`, resized by each `SET`.
    /// Exposed for observability ([`in_use`](RasterIoBudget::in_use),
    /// [`peak_in_use`](RasterIoBudget::peak_in_use)).
    pub fn raster_io_budget(&self) -> &RasterIoBudget {
        &self.raster_io_budget
    }

    fn functions(&self) -> Result<RwLockReadGuard<'_, FunctionSet>> {
        self.functions
            .read()
            .map_err(|_| sedona_internal_datafusion_err!("Function registry lock poisoned"))
    }

    fn functions_mut(&self) -> Result<RwLockWriteGuard<'_, FunctionSet>> {
        self.functions
            .write()
            .map_err(|_| sedona_internal_datafusion_err!("Function registry lock poisoned"))
    }

    pub fn scalar_udf(&self, name: &str) -> Result<Option<SedonaScalarUDF>> {
        Ok(self.functions()?.scalar_udf(name).cloned())
    }

    pub fn scalar_udf_names(&self) -> Result<Vec<String>> {
        Ok(self
            .ctx
            .state()
            .scalar_functions()
            .keys()
            .cloned()
            .collect())
    }

    pub fn register_sedona_scalar_udf(&self, udf: SedonaScalarUDF) -> Result<()> {
        let name = udf.name().to_string();
        let mut functions = self.functions_mut()?;
        functions.insert_scalar_udf(udf);
        let udf = functions.scalar_udf(&name).unwrap().clone();
        drop(functions);

        self.ctx.register_udf(udf.into());
        Ok(())
    }

    /// Append kernels as overloads to a scalar UDF, creating it if absent.
    ///
    /// Unlike [`Self::register_sedona_scalar_udf`], which replaces any
    /// same-named UDF outright, this appends `kernels` to the existing UDF of
    /// that name (creating a new UDF if none exists yet). Because a
    /// [`SedonaScalarUDF`] resolves kernels newest-first, an appended kernel
    /// whose signature matches an existing overload wins for that signature —
    /// a per-signature ("kernel-level") override — while the function's other
    /// overloads stay reachable. Mirrors [`Self::register_scalar_kernels`] but
    /// runs behind `&self` via the interior-mutable `functions` lock, so it is
    /// callable from the `&self` Python registration path.
    pub fn append_sedona_scalar_kernels(
        &self,
        name: &str,
        kernels: impl IntoScalarKernelRefs,
    ) -> Result<()> {
        let mut functions = self.functions_mut()?;
        let udf = functions.add_scalar_udf_impl(name, kernels)?.clone();
        drop(functions);

        self.ctx.register_udf(udf.into());
        Ok(())
    }

    /// Append overloads after validating metadata and volatility against the existing UDF.
    pub fn append_sedona_scalar_udf(&self, udf: SedonaScalarUDF) -> Result<()> {
        let mut functions = self.functions_mut()?;
        let udf = functions.add_scalar_udf(udf)?.clone();
        drop(functions);
        self.ctx.register_udf(udf.into());
        Ok(())
    }

    pub fn register_sedona_aggregate_udf(&self, udf: SedonaAggregateUDF) -> Result<()> {
        let name = udf.name().to_string();
        let mut functions = self.functions_mut()?;
        functions.insert_aggregate_udf(udf);
        let udf = functions.aggregate_udf(&name).unwrap().clone();
        drop(functions);

        self.ctx.register_udaf(udf.into());
        Ok(())
    }

    /// Register all functions in a [FunctionSet] with this context
    pub fn register_function_set(&mut self, function_set: FunctionSet) {
        let mut functions = self
            .functions
            .write()
            .expect("fresh SedonaContext function registry lock should not be poisoned");
        for udf in function_set.scalar_udfs() {
            functions.insert_scalar_udf(udf.clone());
            self.ctx.register_udf(udf.clone().into());
        }

        for udf in function_set.aggregate_udfs() {
            functions.insert_aggregate_udf(udf.clone());
            self.ctx.register_udaf(udf.clone().into());
        }
    }

    /// Register a collection of kernels with this context
    pub fn register_scalar_kernels<'a>(
        &mut self,
        kernels: impl Iterator<Item = (&'a str, impl IntoScalarKernelRefs)>,
    ) -> Result<()> {
        let mut functions = self.functions_mut()?;
        for (name, kernel) in kernels {
            let udf = functions.add_scalar_udf_impl(name, kernel)?;
            self.ctx.register_udf(udf.clone().into());
        }

        Ok(())
    }

    pub fn register_aggregate_kernels<'a>(
        &mut self,
        kernels: impl Iterator<Item = (&'a str, impl IntoSedonaAccumulatorRefs)>,
    ) -> Result<()> {
        let mut functions = self.functions_mut()?;
        for (name, kernel) in kernels {
            let udf = functions.add_aggregate_udf_kernel(name, kernel)?;
            self.ctx.register_udaf(udf.clone().into());
        }

        Ok(())
    }

    pub fn register_aggregate_udfs(
        &mut self,
        udfs: impl Iterator<Item = SedonaAggregateUDF>,
    ) -> Result<()> {
        let mut functions = self.functions_mut()?;
        for udf in udfs {
            let udf = functions.add_aggregate_udf(udf)?;
            self.ctx.register_udaf(udf.clone().into());
        }

        Ok(())
    }

    /// Execute a physical plan immediately and wrap its results in an in-memory
    /// [`DataFrame`] so repeated collections do not re-execute side effects.
    async fn collect_plan(&self, plan: Arc<dyn ExecutionPlan>) -> Result<DataFrame> {
        let schema = plan.schema();
        let batches = datafusion_physical_plan::collect(plan, self.ctx.task_ctx()).await?;
        let table = MemTable::try_new(schema, vec![batches])?;
        self.ctx.read_table(Arc::new(table))
    }

    fn parse_sql(&self, sql: &str) -> Result<VecDeque<Statement>> {
        let task_ctx = self.ctx.task_ctx();
        let dialect = &task_ctx.session_config().options().sql_parser.dialect;
        let dialect = ThreadSafeDialect::try_new(dialect)?;

        dialect.parse(sql)
    }

    async fn execute_statement(&self, statement: Statement) -> Result<DataFrame> {
        let plan = create_plan_from_sql(self, statement.clone()).await?;
        if let Some(plan) = resolve_sedona_catalog_ddl(self, &plan, &statement).await? {
            // Like DataFusion's built-in DDL, finish catalog mutations before
            // planning the next statement. Return results that can be collected
            // repeatedly without executing the DDL again.
            self.collect_plan(plan).await
        } else {
            let df = self.ctx.execute_logical_plan(plan).await?;
            // Execute DML statements (INSERT, UPDATE, DELETE, TRUNCATE, MERGE)
            // eagerly like DDL and SET so mutations complete during `.sql()` /
            // `multi_sql()` and repeated collects do not re-run them.
            execute_dml_if_bound(df).await
        }
    }

    /// Creates a [`DataFrame`] from SQL query text that may contain one or more
    /// statements
    pub async fn multi_sql(&self, sql: &str) -> Result<Vec<DataFrame>> {
        let statements = self.parse_sql(sql)?;
        let mut results = Vec::with_capacity(statements.len());
        for statement in statements {
            results.push(self.execute_statement(statement).await?);
        }

        Ok(results)
    }

    /// Creates a [`DataFrame`] from SQL query text containing a single statement
    pub async fn sql(&self, sql: &str) -> Result<DataFrame> {
        let mut statements = self.parse_sql(sql)?;
        if statements.len() != 1 {
            return plan_err!("Expected single SQL statement");
        }

        let statement = statements
            .pop_front()
            .ok_or_else(|| sedona_internal_datafusion_err!("Expected single SQL statement"))?;
        self.execute_statement(statement).await
    }

    /// Creates a [`DataFrame`] for reading a Parquet file with Geo type support
    ///
    /// This is the geo-enabled version of [SessionContext::read_parquet].
    pub async fn read_parquet<P: DataFilePaths>(
        &self,
        table_paths: P,
        options: GeoParquetReadOptions<'_>,
    ) -> Result<DataFrame> {
        let urls = table_paths.to_urls()?;

        // Pre-register object store with our custom options before creating GeoParquetReadOptions
        if !urls.is_empty() {
            // Extract the table options from GeoParquetReadOptions for object store registration
            let table_options_map = options.table_options().cloned().unwrap_or_default();

            // TODO: Consider registering object stores per-bucket instead of per-scheme to avoid
            // authentication conflicts. Currently, if a user first accesses a public S3 bucket with
            // aws.skip_signature=true and then tries to access a private bucket, the cached object
            // store will still have skip_signature enabled, preventing authentication to the private
            // bucket. A per-bucket registration approach would solve this by using bucket-specific
            // cache keys like "s3://bucket-name" instead of just "s3://".
            ensure_object_store_registered_with_options(
                &mut self.ctx.state(),
                urls[0].as_str(),
                Some(&table_options_map),
            )
            .await?;
        }

        let provider = geoparquet_listing_table(&self.ctx, urls, options).await?;

        self.ctx.read_table(Arc::new(provider))
    }

    /// Creates a [`DataFrame`] from a file format factory.
    ///
    /// When `format` is `None`, a registered factory is resolved from the path
    /// extension. A supplied factory does not need to be registered. Reader
    /// options are passed to [`FileFormatFactory::create`] using the same
    /// key/value convention as SQL `CREATE EXTERNAL TABLE`; object-store options
    /// such as `aws.*` configure the store for each path. Formats that declare
    /// themselves single-object formats are scanned without listing contents.
    /// Directory listings are always filtered using an explicitly supplied
    /// factory's extension. For individual paths, `check_extension` controls
    /// whether extension-derived settings such as compression are applied.
    pub async fn read<P: DataFilePaths>(
        &self,
        table_paths: P,
        options: &HashMap<String, String>,
        format: Option<Arc<dyn FileFormatFactory>>,
        check_extension: bool,
    ) -> Result<DataFrame> {
        self.read_with_partitioning(table_paths, options, format, check_extension, None)
            .await
    }

    /// Internal variant of [`Self::read`] retaining the bindings' existing
    /// hive-partitioning override.
    pub async fn read_with_partitioning<P: DataFilePaths>(
        &self,
        table_paths: P,
        options: &HashMap<String, String>,
        format: Option<Arc<dyn FileFormatFactory>>,
        check_extension: bool,
        partitioning: Option<Vec<(String, DataType)>>,
    ) -> Result<DataFrame> {
        let urls = table_paths.to_urls()?;
        let format = resolve_read_format(&self.ctx.state(), &urls, format, check_extension)?;
        let provider = read_provider(&self.ctx, urls, options, format, partitioning).await?;
        self.ctx.read_table(provider)
    }

    /// Creates a [`DataFrame`] for reading a [ExternalFormatSpec]
    ///
    /// The `partitioning` parameter controls hive-style partition discovery:
    /// - `None`: auto-discover partition columns from directory structure
    /// - `Some(vec![])`: disable partition discovery
    /// - `Some(vec![...])`: use explicit partition columns
    pub async fn read_external_format<P: DataFilePaths>(
        &self,
        spec: Arc<dyn ExternalFormatSpec>,
        table_paths: P,
        options: Option<&HashMap<String, String>>,
        check_extension: bool,
        partitioning: Option<Vec<(String, DataType)>>,
    ) -> Result<DataFrame> {
        let urls = table_paths.to_urls()?;
        let factory = Arc::new(ExternalFormatFactory::new(spec));
        let format = resolve_read_format(&self.ctx.state(), &urls, Some(factory), check_extension)?;
        let options = options.cloned().unwrap_or_default();
        let provider = read_provider(&self.ctx, urls, &options, format, partitioning).await?;

        self.ctx.read_table(provider)
    }

    /// Creates a [`DataFrame`] for reading CSV file(s).
    ///
    /// `options` carries object-store / cloud credentials (e.g. `aws.*`,
    /// `gcs.*`) used to register the object store before reading, matching
    /// [`Self::read_parquet`]. `delimiter` must be a single byte.
    pub async fn read_csv(
        &self,
        table_paths: Vec<String>,
        options: &HashMap<String, String>,
        has_header: bool,
        delimiter: &str,
    ) -> Result<DataFrame> {
        let bytes = delimiter.as_bytes();
        if bytes.len() != 1 {
            return plan_err!("CSV delimiter must be a single byte, got {delimiter:?}");
        }

        let urls = table_paths.clone().to_urls()?;
        if !urls.is_empty() {
            ensure_object_store_registered_with_options(
                &mut self.ctx.state(),
                urls[0].as_str(),
                Some(options),
            )
            .await?;
        }

        let csv_options = CsvReadOptions::new()
            .has_header(has_header)
            .delimiter(bytes[0]);
        self.ctx.read_csv(table_paths, csv_options).await
    }

    /// Creates a [`DataFrame`] for reading newline-delimited JSON file(s).
    ///
    /// `options` carries object-store / cloud credentials used to register
    /// the object store before reading, matching [`Self::read_parquet`].
    pub async fn read_json(
        &self,
        table_paths: Vec<String>,
        options: &HashMap<String, String>,
    ) -> Result<DataFrame> {
        let urls = table_paths.clone().to_urls()?;
        if !urls.is_empty() {
            ensure_object_store_registered_with_options(
                &mut self.ctx.state(),
                urls[0].as_str(),
                Some(options),
            )
            .await?;
        }

        self.ctx
            .read_json(table_paths, JsonReadOptions::default())
            .await
    }
}

impl Default for SedonaContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Sedona-specific [`DataFrame`] actions
///
/// This trait, implemented for [`DataFrame`], extends the DataFrame API to make it
/// ergonomic to work with dataframes that contain geometry columns. Currently these
/// are limited to output functions, as geometry columns currently require special
/// handling when written or exported to an external system.
#[async_trait]
pub trait SedonaDataFrame {
    /// Build a table of the first `limit` results in this DataFrame
    ///
    /// This will limit the query, project columns needed for display, and build a table.
    async fn show_sedona<'a>(
        self,
        ctx: &SedonaContext,
        limit: Option<usize>,
        options: DisplayTableOptions<'a>,
    ) -> Result<String>;

    async fn write_geoparquet(
        self,
        ctx: &SedonaContext,
        path: &str,
        options: SedonaWriteOptions,
        writer_options: Option<TableGeoParquetOptions>,
    ) -> Result<Vec<RecordBatch>>;

    /// Write this DataFrame to CSV file(s), rejecting geometry columns
    ///
    /// CSV has no geometry representation, so a geometry (or nested geometry)
    /// column is a hard error with a message pointing at the required
    /// text projection, rather than silently writing an opaque encoding.
    async fn write_sedona_csv(
        self,
        path: &str,
        has_header: bool,
        delimiter: u8,
    ) -> Result<Vec<RecordBatch>>;

    /// Write this DataFrame to newline-delimited JSON file(s), rejecting
    /// geometry columns (see [`Self::write_sedona_csv`]).
    async fn write_sedona_json(self, path: &str) -> Result<Vec<RecordBatch>>;

    /// Bind parameter values to this DataFrame, executing bound DML plans eagerly.
    ///
    /// For non-DML plans (or plans that still contain unbound placeholders),
    /// this behaves like [`DataFrame::with_param_values`]. For a DML plan whose
    /// placeholders are all bound, the mutation executes once during binding
    /// and the returned [`DataFrame`] wraps the resulting in-memory count
    /// batches so repeated collections do not re-run the write.
    async fn with_sedona_param_values(
        self,
        param_values: impl Into<ParamValues> + Send,
    ) -> Result<DataFrame>;
}

/// Execute a fully bound DML [`DataFrame`] immediately and wrap its results in
/// an in-memory [`DataFrame`] so repeated collections do not re-execute the
/// mutation. Non-DML plans and DML plans with remaining unbound placeholders
/// are returned unchanged.
async fn execute_dml_if_bound(df: DataFrame) -> Result<DataFrame> {
    if matches!(df.logical_plan(), LogicalPlan::Dml(_))
        && df.logical_plan().get_parameter_names()?.is_empty()
    {
        let plan = df.create_physical_plan().await?;
        let schema = plan.schema();
        let task_ctx = Arc::new(df.task_ctx());
        let batches = datafusion_physical_plan::collect(plan, task_ctx).await?;
        let (state, _) = df.into_parts();
        let table = MemTable::try_new(schema, vec![batches])?;
        Ok(DataFrame::new(
            state,
            LogicalPlanBuilder::scan(UNNAMED_TABLE, provider_as_source(Arc::new(table)), None)?
                .build()?,
        ))
    } else {
        Ok(df)
    }
}

#[async_trait]
impl SedonaDataFrame for DataFrame {
    async fn show_sedona<'a>(
        self,
        ctx: &SedonaContext,
        limit: Option<usize>,
        options: DisplayTableOptions<'a>,
    ) -> Result<String> {
        show_dataframe(ctx, self, limit, options).await
    }

    async fn write_geoparquet(
        self,
        ctx: &SedonaContext,
        path: &str,
        options: SedonaWriteOptions,
        writer_options: Option<TableGeoParquetOptions>,
    ) -> Result<Vec<RecordBatch>, DataFusionError> {
        if options.insert_op != InsertOp::Append {
            return not_impl_err!(
                "{} is not implemented for DataFrame::write_geoparquet.",
                options.insert_op
            );
        }

        // A remote output path (e.g., s3://) needs its object store registered.
        // SQL COPY ... TO registers it while planning the statement
        // (create_plan_from_sql); this plan is built directly, so the store is
        // registered here, the same way.
        register_object_store_and_config_extensions(ctx, &[path], &options.storage_options).await?;

        let format = if let Some(parquet_opts) = writer_options {
            Arc::new(GeoParquetFormatFactory::new_with_options(parquet_opts))
        } else {
            Arc::new(GeoParquetFormatFactory::new())
        };

        let file_type = format_as_file_type(format);

        let plan = if options.sort_by.is_empty() {
            self.into_unoptimized_plan()
        } else {
            LogicalPlanBuilder::from(self.into_unoptimized_plan())
                .sort(options.sort_by)?
                .build()?
        };

        let plan = LogicalPlanBuilder::copy_to(
            plan,
            path.into(),
            file_type,
            Default::default(),
            options.partition_by,
        )?
        .build()?;

        DataFrame::new(ctx.ctx.state(), plan).collect().await
    }

    async fn write_sedona_csv(
        self,
        path: &str,
        has_header: bool,
        delimiter: u8,
    ) -> Result<Vec<RecordBatch>, DataFusionError> {
        reject_geometry_columns(self.schema().as_arrow(), "CSV")?;
        let csv_options = CsvOptions {
            has_header: Some(has_header),
            delimiter,
            ..Default::default()
        };
        self.write_csv(path, DataFrameWriteOptions::new(), Some(csv_options))
            .await
    }

    async fn write_sedona_json(self, path: &str) -> Result<Vec<RecordBatch>, DataFusionError> {
        reject_geometry_columns(self.schema().as_arrow(), "JSON")?;
        self.write_json(path, DataFrameWriteOptions::new(), None::<JsonOptions>)
            .await
    }

    async fn with_sedona_param_values(
        self,
        param_values: impl Into<ParamValues> + Send,
    ) -> Result<DataFrame> {
        let df = self.with_param_values(param_values)?;
        execute_dml_if_bound(df).await
    }
}

/// Reject a schema that contains geometry/geography columns (including columns
/// nested inside a struct, list, or map) for a text output format that has no
/// geometry representation, with a message naming the columns and the required
/// text projection. Lives here (not in the Python binding) so R can reuse it.
///
/// The nested-aware geometry detection is provided by
/// [`SedonaSchema::geometry_column_indices_recursive`].
fn reject_geometry_columns(schema: &Schema, format: &str) -> Result<()> {
    let geometry_columns: Vec<&str> = schema
        .geometry_column_indices_recursive()?
        .into_iter()
        .map(|i| schema.field(i).name().as_str())
        .collect();

    if !geometry_columns.is_empty() {
        return plan_err!(
            "Cannot write geometry column(s) {:?} to {}: this format has no geometry \
             representation. Convert them to text first (e.g. SELECT ST_AsText(geom) AS geom) \
             before writing.",
            geometry_columns,
            format
        );
    }

    Ok(())
}

/// A Sedona-specific copy of [DataFrameWriteOptions]
///
/// This is needed because [DataFrameWriteOptions] has private fields, so we
/// can't use it in our interfaces. This object can be converted to a
/// [DataFrameWriteOptions] using `.into()`.
pub struct SedonaWriteOptions {
    /// Controls how new data should be written to the table, determining whether
    /// to append, overwrite, or replace existing data.
    pub insert_op: InsertOp,
    /// Controls if all partitions should be coalesced into a single output file
    /// Generally will have slower performance when set to true.
    pub single_file_output: bool,
    /// Sets which columns should be used for hive-style partitioned writes by name.
    /// Can be set to empty vec![] for non-partitioned writes.
    pub partition_by: Vec<String>,
    /// Sets which columns should be used for sorting the output by name.
    /// Can be set to empty vec![] for non-sorted writes.
    pub sort_by: Vec<SortExpr>,
    /// Options for the object store a remote output path is written to (e.g.,
    /// `aws.region`), as for reading
    pub storage_options: HashMap<String, String>,
}

impl From<SedonaWriteOptions> for DataFrameWriteOptions {
    fn from(value: SedonaWriteOptions) -> Self {
        DataFrameWriteOptions::new()
            .with_insert_operation(value.insert_op)
            .with_single_file_output(value.single_file_output)
            .with_partition_by(value.partition_by)
            .with_sort_by(value.sort_by)
    }
}

impl SedonaWriteOptions {
    /// Create a new SedonaWriteOptions with default values
    pub fn new() -> Self {
        SedonaWriteOptions {
            insert_op: InsertOp::Append,
            single_file_output: false,
            partition_by: vec![],
            sort_by: vec![],
            storage_options: HashMap::new(),
        }
    }

    /// Set the insert operation
    pub fn with_insert_operation(mut self, insert_op: InsertOp) -> Self {
        self.insert_op = insert_op;
        self
    }

    /// Set the single_file_output value to true or false
    pub fn with_single_file_output(mut self, single_file_output: bool) -> Self {
        self.single_file_output = single_file_output;
        self
    }

    /// Sets the partition_by columns for output partitioning
    pub fn with_partition_by(mut self, partition_by: Vec<String>) -> Self {
        self.partition_by = partition_by;
        self
    }

    /// Sets the sort_by columns for output sorting
    pub fn with_sort_by(mut self, sort_by: Vec<SortExpr>) -> Self {
        self.sort_by = sort_by;
        self
    }

    /// Sets the options for the object store a remote output path is written to
    pub fn with_storage_options(mut self, storage_options: HashMap<String, String>) -> Self {
        self.storage_options = storage_options;
        self
    }
}

impl Default for SedonaWriteOptions {
    fn default() -> Self {
        Self::new()
    }
}

// Because Dialect/dialect_from_str is not marked as Send, using the async
// function in certain contexts will fail to compile. Here we use a wrapper
// to ensure that that the Dialect can be specified and parsed in any async
// function.
#[derive(Debug)]
struct ThreadSafeDialect {
    inner: Mutex<Box<dyn Dialect>>,
}

unsafe impl Send for ThreadSafeDialect {}

impl ThreadSafeDialect {
    pub fn try_new(dialect: &datafusion::config::Dialect) -> Result<Self> {
        if let Some(box_dialect) = dialect_from_str(dialect) {
            Ok(Self {
                inner: box_dialect.into(),
            })
        } else {
            plan_err!("Unsupported SQL dialect: {dialect}")
        }
    }

    pub fn parse(&self, sql: &str) -> Result<VecDeque<Statement>> {
        let dialect = self.inner.lock();
        DFParser::parse_sql_with_dialect(sql, dialect.as_ref())
    }
}

#[cfg(test)]
mod tests {

    use arrow_array::{create_array, ArrayRef, RecordBatchIterator, RecordBatchReader};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::{assert_batches_eq, datasource::file_format::csv::CsvFormatFactory};
    use sedona_datasource::spec::{Object, OpenReaderArgs};
    use sedona_geometry::types::Edges;
    use sedona_schema::{crs::deserialize_crs, datatypes::SedonaType, schema::SedonaSchema};
    use sedona_testing::data::test_geoparquet;
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn disables_physical_uncorrelated_scalar_subqueries() {
        let ctx = SedonaContext::new();
        assert!(
            !ctx.ctx
                .state()
                .config_options()
                .optimizer
                .enable_physical_uncorrelated_scalar_subquery
        );
    }

    #[tokio::test]
    async fn select_struct_field_after_unnest_st_dump() {
        // Regression for https://github.com/apache/sedona-db/issues/1232.
        use datafusion::{functions::core::expr_fn::get_field, prelude::col};

        for ctx in [
            SedonaContext::new(),
            SedonaContext::new_local_interactive().await.unwrap(),
        ] {
            let df = ctx
                .sql(
                    r#"
                    SELECT ST_Dump(
                        ST_GeomFromText('MULTIPOINT (0 0, 1 1)')
                    ) AS dump
                    "#,
                )
                .await
                .unwrap()
                .unnest_columns(&["dump"])
                .unwrap()
                .select(vec![get_field(col("dump"), "geom").alias("geometry")])
                .unwrap();

            let batches = df.collect().await.unwrap();
            assert_eq!(
                batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
                2
            );
        }
    }

    #[tokio::test]
    async fn ordered_sedona_aggregates_respect_order_sensitivity() {
        let ctx = SedonaContext::new();

        let values = "FROM (VALUES (2, ST_Point(2, 2)), (1, ST_Point(1, 1))) AS t(x, g)";

        let sql = format!("SELECT ST_Collect_Agg(g ORDER BY x) {values}");
        let err = ctx.sql(&sql).await.unwrap().collect().await.unwrap_err();
        assert!(
            err.to_string()
                .contains("ORDER BY is not supported for aggregate function st_collect_agg"),
            "unexpected error: {err}"
        );

        for function in [
            "ST_Analyze_Agg",
            "ST_Envelope_Agg",
            "ST_ConvexHull_Agg",
            "ST_Intersection_Agg",
            "ST_Union_Agg",
            "ST_Polygonize_Agg",
        ] {
            let sql = format!("SELECT {function}(g ORDER BY x) {values}");
            ctx.sql(&sql)
                .await
                .unwrap()
                .collect()
                .await
                .unwrap_or_else(|err| panic!("{function} unexpectedly failed: {err}"));
        }

        // DataFusion's own ordered aggregates remain available.
        ctx.sql("SELECT array_agg(x ORDER BY x) FROM (VALUES (2), (1)) AS t(x)")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn ordered_sedona_aggregates_in_subqueries_are_rejected() {
        let ctx = SedonaContext::new();

        let sql = r#"
            SELECT ST_AsText((
                SELECT ST_Collect_Agg(g ORDER BY x)
                FROM (VALUES
                    (2, ST_Point(2, 2)),
                    (1, ST_Point(1, 1))
                ) AS t(x, g)
            ))
        "#;
        let err = ctx.sql(sql).await.unwrap().collect().await.unwrap_err();
        assert!(
            err.to_string()
                .contains("ORDER BY is not supported for aggregate function st_collect_agg"),
            "unexpected error: {err}"
        );
    }

    #[cfg(feature = "s2geography")]
    #[tokio::test]
    async fn geography_bounds_default_context() {
        let ctx = SedonaContext::new();
        ctx.ctx
            .sql("SELECT ST_XMin(ST_GeogFromText('POINT (1 2)'))")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn outdb_registry_has_gdal_at_bootstrap_and_accepts_runtime_registration() {
        use arrow_buffer::Buffer;
        use sedona_raster::raster_loader::{
            AsyncRasterLoader, RasterLoadRequest, RasterLoadResult,
        };

        let ctx = SedonaContext::new();
        // GDAL is the catch-all backend, registered at bootstrap: it resolves
        // any format, including the unset `None` that RS_FromPath emits.
        // Extension backends like Zarr add themselves later via
        // `register_raster_loader`.
        {
            let reg = ctx.raster_loader_registry.read().unwrap();
            let loader = reg
                .get(None)
                .expect("fresh SedonaContext should register the GDAL backend at bootstrap");
            assert_eq!(loader.name(), "gdal");
        }

        // Mock runtime registration on top of the bootstrap state.
        #[derive(Debug)]
        struct MockLoader;
        #[async_trait]
        impl AsyncRasterLoader for MockLoader {
            fn name(&self) -> &str {
                "mock"
            }
            fn supports_format(&self, format: Option<&str>) -> bool {
                format == Some("mock")
            }
            async fn load(
                &self,
                reqs: &[&RasterLoadRequest],
            ) -> std::result::Result<Vec<RasterLoadResult>, arrow_schema::ArrowError> {
                Ok(reqs
                    .iter()
                    .map(|req| {
                        RasterLoadResult::unresolved(Buffer::from_vec(Vec::<u8>::new()), req)
                    })
                    .collect())
            }
        }
        ctx.register_raster_loader(Arc::new(MockLoader));
        {
            let reg = ctx.raster_loader_registry.read().unwrap();
            // The mock wins for its own format (most-recently-registered)...
            assert_eq!(reg.get(Some("mock")).unwrap().name(), "mock");
            // ...while everything else, including the unset `None`, still
            // falls through to the GDAL catch-all.
            assert_eq!(reg.get(None).unwrap().name(), "gdal");
        }

        // RS_EnsureLoaded is registered as a UDF at session bootstrap.
        let udf = ctx
            .ctx
            .state()
            .scalar_functions()
            .get("rs_ensureloaded")
            .cloned();
        assert!(
            udf.is_some(),
            "RS_EnsureLoaded should be registered by SedonaContext::new()"
        );
    }

    #[tokio::test]
    async fn rs_ensureloaded_batches_are_bounded_by_raster_max_batch_bytes() {
        use arrow_array::{ArrayRef, RecordBatch};
        use arrow_buffer::Buffer;
        use arrow_schema::{Field, Schema};
        use datafusion::arrow::util::pretty::pretty_format_batches;
        use datafusion::datasource::MemTable;
        use sedona_raster::builder::{RasterBuilder, StartBandArgs};
        use sedona_raster::raster_loader::{
            AsyncRasterLoader, RasterLoadRequest, RasterLoadResult,
        };
        use sedona_schema::datatypes::SedonaType;
        use sedona_schema::raster::BandDataType;
        use std::sync::Mutex;

        /// Records how many requests each `load()` carried and returns
        /// correctly sized zero buffers.
        #[derive(Debug, Default)]
        struct CountingLoader {
            calls: Mutex<Vec<usize>>,
        }
        #[async_trait]
        impl AsyncRasterLoader for CountingLoader {
            fn name(&self) -> &str {
                "mock"
            }
            fn supports_format(&self, format: Option<&str>) -> bool {
                format == Some("mock")
            }
            async fn load(
                &self,
                reqs: &[&RasterLoadRequest],
            ) -> std::result::Result<Vec<RasterLoadResult>, arrow_schema::ArrowError> {
                self.calls.lock().unwrap().push(reqs.len());
                Ok(reqs
                    .iter()
                    .map(|req| {
                        let elements: i64 = req.source_shape.iter().product();
                        let len = elements as usize * req.data_type.byte_size();
                        RasterLoadResult::unresolved(Buffer::from_vec(vec![0u8; len]), req)
                    })
                    .collect())
            }
        }

        // The interactive constructor is the one that installs the planner
        // rules (`new()` only wraps an existing SessionContext).
        let ctx = SedonaContext::new_local_interactive().await.unwrap();
        let loader = Arc::new(CountingLoader::default());
        ctx.register_raster_loader(loader.clone());

        // Six 16 × 16 UInt8 OutDb rasters: 256 bytes each once loaded. Each
        // has its own URI: identical requests are deduplicated within a
        // slice and served from the chunk cache across slices, and this test
        // measures slicing and bundling, not that.
        let mut b = RasterBuilder::new(6);
        for i in 0..6 {
            let uri = format!("mock://tile/{i}");
            b.start_raster_nd(
                &[0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
                &["y", "x"],
                &[16, 16],
                None,
            )
            .unwrap();
            b.start_band(StartBandArgs {
                outdb_uri: Some(&uri),
                outdb_format: Some("mock"),
                ..StartBandArgs::new(&["y", "x"], &[16, 16], BandDataType::UInt8)
            })
            .unwrap();
            b.band_data_writer().append_value([0u8; 0]);
            b.finish_band().unwrap();
            b.finish_raster().unwrap();
        }
        let rasters: ArrayRef = Arc::new(b.finish().unwrap());
        let raster_field = SedonaType::Raster.to_storage_field("rast", true).unwrap();
        let field = Field::new("rast", rasters.data_type().clone(), true)
            .with_metadata(raster_field.metadata().clone());
        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![rasters]).unwrap();
        // An empty batch ahead of the rows: it must pass through without an
        // invocation (scans after pruning produce these).
        let table = MemTable::try_new(
            Arc::clone(&schema),
            vec![vec![RecordBatch::new_empty(schema), batch]],
        )
        .unwrap();
        ctx.ctx.register_table("tiles", Arc::new(table)).unwrap();

        // One partition keeps the observed batch sequence deterministic (the
        // projection above the exec preserves batch boundaries).
        ctx.sql("SET datafusion.execution.target_partitions = 1")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        // A 600-byte budget fits two 256-byte rasters per slice.
        ctx.sql("SET sedona.raster.max_batch_bytes = 600")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();

        let explain = ctx
            .sql("EXPLAIN SELECT RS_EnsureLoaded(rast) AS r FROM tiles")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let plan = pretty_format_batches(&explain).unwrap().to_string();
        assert!(plan.contains("RasterBatchSplitExec"), "{plan}");

        let batches = ctx
            .sql("SELECT RS_EnsureLoaded(rast) AS r FROM tiles")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let rows: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
        assert_eq!(rows, vec![2, 2, 2]);
        // Each slice reaches the loader as one bundled call carrying its rows.
        assert_eq!(*loader.calls.lock().unwrap(), vec![2, 2, 2]);
    }

    #[tokio::test]
    async fn basic_sql() -> Result<()> {
        let ctx = SedonaContext::new();

        let batches = ctx
            .sql("SELECT ST_AsText(ST_Point(30, 10)) AS geom")
            .await?
            .collect()
            .await?;
        assert_batches_eq!(
            [
                "+---------------+",
                "| geom          |",
                "+---------------+",
                "| POINT (30 10) |",
                "+---------------+",
            ],
            &batches
        );

        Ok(())
    }

    #[cfg(feature = "gdal")]
    #[tokio::test]
    async fn gdal_raster_file_format_reads_metadata_and_native_tiles() -> Result<()> {
        let ctx = SedonaContext::new_local_interactive().await?;
        let path = sedona_testing::data::test_raster("landsat8.tif")?;

        let batches = ctx
            .sql(&format!(
                "SELECT RS_Width(raster) AS width, RS_Height(raster) AS height FROM '{path}'"
            ))
            .await?
            .collect()
            .await?;
        assert_batches_eq!(
            [
                "+-------+--------+",
                "| width | height |",
                "+-------+--------+",
                "| 512   | 512    |",
                "+-------+--------+",
            ],
            &batches
        );

        let options = HashMap::from([("tile".to_string(), "true".to_string())]);
        let tiled = ctx.read(&path, &options, None, false).await?;
        let schema = tiled.schema().as_arrow();
        assert_eq!(schema.fields().len(), 1);
        assert_eq!(schema.field(0).name(), "raster");
        assert_eq!(
            SedonaType::from_storage_field(schema.field(0))?,
            SedonaType::Raster
        );
        assert_eq!(tiled.count().await?, 4);

        Ok(())
    }

    #[tokio::test]
    async fn nested_expressions_sql() -> Result<()> {
        let ctx = SedonaContext::new();

        // Test get_field on a struct
        let batches = ctx
            .sql("SELECT get_field(named_struct('a', 1, 'b', 2), 'a') AS a")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+---+",
                "| a |",
                "+---+",
                "| 1 |",
                "+---+",
            ],
            &batches
        );

        // Test map_extract on a map
        let batches = ctx
            .sql("SELECT map_extract(map {'x': 10, 'y': 20}, 'x') AS x")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+------+",
                "| x    |",
                "+------+",
                "| [10] |",
                "+------+",
            ],
            &batches
        );

        // Test map bracket notation shorthand (returns scalar, not array)
        let batches = ctx
            .sql("SELECT map {'x': 10, 'y': 20}['x'] AS x")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+",
                "| x  |",
                "+----+",
                "| 10 |",
                "+----+",
            ],
            &batches
        );

        // Test struct dot notation and map bracket notation on table columns
        ctx.sql(
            "CREATE TABLE nested_test AS SELECT \
             named_struct('a', 1, 'b', 2) AS s, \
             map {'x': 10, 'y': 20} AS m",
        )
        .await?
        .collect()
        .await?;

        // Struct field access via dot notation on column
        let batches = ctx
            .sql("SELECT s.a FROM nested_test")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+------------------+",
                "| nested_test.s[a] |",
                "+------------------+",
                "| 1                |",
                "+------------------+",
            ],
            &batches
        );

        // Map key access via bracket notation on column
        let batches = ctx
            .sql("SELECT m['x'] FROM nested_test")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+------------------+",
                "| nested_test.m[x] |",
                "+------------------+",
                "| 10               |",
                "+------------------+",
            ],
            &batches
        );

        Ok(())
    }

    #[tokio::test]
    async fn show() {
        let ctx = SedonaContext::new();
        let tbl = ctx
            .sql("SELECT 1 as one")
            .await
            .unwrap()
            .show_sedona(&ctx, None, DisplayTableOptions::default())
            .await
            .unwrap();

        #[rustfmt::skip]
        assert_eq!(
            tbl.lines().collect::<Vec<_>>(),
            vec![
                "+-----+",
                "| one |",
                "+-----+",
                "|   1 |",
                "+-----+"
            ]
        );
    }

    #[tokio::test]
    async fn show_explain() {
        let ctx = SedonaContext::new();
        for limit in [None, Some(10)] {
            let tbl = ctx
                .sql("EXPLAIN SELECT 1 as one")
                .await
                .unwrap()
                .show_sedona(&ctx, limit, DisplayTableOptions::default())
                .await
                .unwrap();

            #[rustfmt::skip]
            assert_eq!(
                tbl.lines().collect::<Vec<_>>(),
                vec![
                    "+---------------+---------------------------------+",
                    "|   plan_type   |               plan              |",
                    "+---------------+---------------------------------+",
                    "| logical_plan  | Projection: Int64(1) AS one     |",
                    "|               |   EmptyRelation: rows=1         |",
                    "| physical_plan | ProjectionExec: expr=[1 as one] |",
                    "|               |   PlaceholderRowExec            |",
                    "|               |                                 |",
                    "+---------------+---------------------------------+",
                ]
            );
        }
    }

    #[tokio::test]
    async fn write_geoparquet() {
        let tmpdir = tempdir().unwrap();
        let tmp_parquet = tmpdir.path().join("tmp.parquet");
        let ctx = SedonaContext::new();
        ctx.sql("SELECT 1 as one")
            .await
            .unwrap()
            .write_parquet(
                &tmp_parquet.to_string_lossy(),
                DataFrameWriteOptions::default(),
                None,
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn write_geoparquet_local_and_file_url() {
        let tmpdir = tempdir().unwrap();
        let ctx = SedonaContext::new();
        let path = tmpdir.path().join("local.parquet");
        let url = format!("file://{}", tmpdir.path().join("url.parquet").display());
        for target in [path.to_string_lossy().to_string(), url] {
            ctx.sql("SELECT 1 as one")
                .await
                .unwrap()
                .write_geoparquet(&ctx, &target, SedonaWriteOptions::new(), None)
                .await
                .unwrap();
        }
        assert!(path.exists());
        assert!(tmpdir.path().join("url.parquet").exists());
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn write_geoparquet_registers_the_remote_object_store() {
        // The store for a remote output path is registered with the given
        // options before writing (an invalid one is rejected by the store's
        // configuration, without any network access); without registration
        // the write found no object store at all.
        let ctx = SedonaContext::new();
        let options = SedonaWriteOptions::new().with_storage_options(HashMap::from([(
            "aws.not_an_option".to_string(),
            "true".to_string(),
        )]));
        let err = ctx
            .sql("SELECT 1 as one")
            .await
            .unwrap()
            .write_geoparquet(&ctx, "s3://bucket/out.parquet", options, None)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("not_an_option") && err.contains("AwsOptions"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn write_geoparquet_applies_options_to_a_registered_store() {
        // A store registered earlier for the bucket (by an anonymous read, say)
        // must not swallow the write's own options: the invalid one here is
        // only rejected if they are applied.
        let ctx = SedonaContext::new();
        let anonymous = HashMap::from([
            ("aws.skip_signature".to_string(), "true".to_string()),
            ("aws.region".to_string(), "us-west-2".to_string()),
        ]);
        ensure_object_store_registered_with_options(
            &mut ctx.ctx.state(),
            "s3://bucket/in.parquet",
            Some(&anonymous),
        )
        .await
        .unwrap();
        let options = SedonaWriteOptions::new().with_storage_options(HashMap::from([(
            "aws.not_an_option".to_string(),
            "true".to_string(),
        )]));
        let err = ctx
            .sql("SELECT 1 as one")
            .await
            .unwrap()
            .write_geoparquet(&ctx, "s3://bucket/out.parquet", options, None)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("not_an_option") && err.contains("AwsOptions"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn geoparquet_format() {
        // Make sure that our context can be set up to identify and read
        // GeoParquet files
        let ctx = SedonaContext::new_local_interactive().await.unwrap();
        let example = test_geoparquet("example", "geometry").unwrap();
        let df = ctx.ctx.table(example.clone()).await.unwrap();
        let sedona_types = df
            .schema()
            .sedona_types()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(sedona_types.len(), 2);
        assert_eq!(sedona_types[0], SedonaType::Arrow(DataType::Utf8View));
        // The example fixture explicitly declares `"crs": null`.
        assert_eq!(sedona_types[1], SedonaType::WkbView(Edges::Planar, None));

        // Ensure read_parquet() works
        let df = ctx
            .read_parquet(example.clone(), GeoParquetReadOptions::default())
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

        // The generic read path resolves the same registered GeoParquet
        // factory used by SQL URL tables.
        let df = ctx
            .read(example, &HashMap::new(), None, false)
            .await
            .unwrap();
        assert_eq!(
            df.schema().sedona_types().nth(1).unwrap().unwrap(),
            SedonaType::WkbView(Edges::Planar, None)
        );
    }

    #[tokio::test]
    async fn geoparquet_constant_geometry() {
        // The Parquet reader replaces a column that is constant or missing in a file with a
        // literal, which has to keep the geometry type
        let tmpdir = tempdir().unwrap();
        let dir = tmpdir.path().to_string_lossy();
        let ctx = SedonaContext::new_local_interactive().await.unwrap();
        for (name, query) in [
            ("same", "SELECT 1 AS id, ST_Point(1, 2) AS geometry"),
            ("null", "SELECT 2 AS id, ST_GeomFromText(NULL) AS geometry"),
            ("missing", "SELECT 3 AS id"),
        ] {
            ctx.sql(&format!(
                "COPY ({query}) TO '{dir}/{name}.parquet' STORED AS PARQUET"
            ))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        }

        let batches = ctx
            .sql(&format!(
                "SELECT id, ST_AsText(geometry) AS wkt FROM '{dir}/' ORDER BY id"
            ))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_batches_eq!(
            [
                "+----+-------------+",
                "| id | wkt         |",
                "+----+-------------+",
                "| 1  | POINT (1 2) |",
                "| 2  |             |",
                "| 3  |             |",
                "+----+-------------+",
            ],
            &batches
        );
    }

    #[tokio::test]
    async fn union_of_different_crs_has_no_crs() {
        let ctx = SedonaContext::new_local_interactive().await.unwrap();
        let lnglat = "SELECT 1 AS id, ST_SetSRID(ST_Point(1, 2), 4326) AS g";
        let mercator = "SELECT 2 AS id, ST_SetSRID(ST_Point(100000, 2), 3857) AS g";
        let no_crs = "SELECT 3 AS id, ST_Point(3, 4) AS g";
        let lnglat_or_null = &format!("SELECT * FROM ({lnglat} UNION ALL SELECT 4, NULL)");

        for (left, right) in [
            (lnglat, mercator),
            (mercator, lnglat),
            (lnglat, no_crs),
            (no_crs, lnglat),
            (lnglat_or_null, mercator),
        ] {
            let union = format!("({left} UNION ALL {right})");
            let batches = ctx
                .sql(&format!(
                    "SELECT DISTINCT ST_SRID(g) AS srid FROM {union} WHERE id < 4"
                ))
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            #[rustfmt::skip]
            assert_batches_eq!(
                [
                    "+------+",
                    "| srid |",
                    "+------+",
                    "| 0    |",
                    "+------+",
                ],
                &batches
            );

            // Instead of a transformation from the CRS of the other input
            let err = ctx
                .sql(&format!("SELECT ST_Transform(g, 4326) FROM {union}"))
                .await
                .unwrap()
                .collect()
                .await
                .unwrap_err();
            assert!(err.message().contains("unset CRS"), "{err}");
        }
    }

    #[tokio::test]
    async fn read_csv_with_format_options() {
        use datafusion::datasource::file_format::csv::CsvFormatFactory;

        let tmpdir = tempdir().unwrap();
        let csv = tmpdir.path().join("values.csv");
        std::fs::write(&csv, "id;value\n1;one\n2;two\n").unwrap();
        let ctx = SedonaContext::new_local_interactive().await.unwrap();
        let options = HashMap::from([("delimiter".to_string(), ";".to_string())]);

        let batches = ctx
            .read(csv.to_string_lossy().to_string(), &options, None, false)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();

        assert_batches_eq!(
            [
                "+----+-------+",
                "| id | value |",
                "+----+-------+",
                "| 1  | one   |",
                "| 2  | two   |",
                "+----+-------+",
            ],
            &batches
        );

        // An explicit factory is usable without resolving it from the session
        // registry, including for a path whose suffix does not identify it.
        let extensionless = tmpdir.path().join("values.data");
        std::fs::write(&extensionless, "id;value\n3;three\n").unwrap();
        let batches = ctx
            .read(
                extensionless.to_string_lossy().to_string(),
                &options,
                Some(Arc::new(CsvFormatFactory::new())),
                false,
            )
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_batches_eq!(
            [
                "+----+-------+",
                "| id | value |",
                "+----+-------+",
                "| 3  | three |",
                "+----+-------+",
            ],
            &batches
        );
    }

    #[tokio::test]
    async fn read_directory_with_explicit_format_filters_by_extension() {
        let tmpdir = tempdir().unwrap();
        std::fs::write(tmpdir.path().join("included.csv"), "id,value\n1,one\n").unwrap();
        std::fs::write(tmpdir.path().join("ignored.txt"), "id,value\n2,two\n").unwrap();

        let ctx = SedonaContext::new_local_interactive().await.unwrap();
        let path = tmpdir.path().to_string_lossy().to_string();
        let format = || Some(Arc::new(CsvFormatFactory::new()) as Arc<dyn FileFormatFactory>);

        let batches = ctx
            .read(path, &HashMap::new(), format(), false)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();

        assert_batches_eq!(
            [
                "+----+-------+",
                "| id | value |",
                "+----+-------+",
                "| 1  | one   |",
                "+----+-------+",
            ],
            &batches
        );
    }

    #[tokio::test]
    async fn read_explicit_json_and_parquet_without_expected_extension() {
        let tmpdir = tempdir().unwrap();
        let ctx = SedonaContext::new_local_interactive().await.unwrap();

        let json = tmpdir.path().join("records");
        std::fs::write(&json, "{\"id\":1,\"value\":\"one\"}\n").unwrap();
        let json_format = ctx.ctx.state().get_file_format_factory("json").unwrap();
        let batches = ctx
            .read(
                json.to_string_lossy().to_string(),
                &HashMap::new(),
                Some(json_format),
                false,
            )
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_batches_eq!(
            [
                "+----+-------+",
                "| id | value |",
                "+----+-------+",
                "| 1  | one   |",
                "+----+-------+",
            ],
            &batches
        );

        let source = test_geoparquet("example", "geometry").unwrap();
        let parquet = tmpdir.path().join("items");
        std::fs::copy(source, &parquet).unwrap();
        let parquet_format = ctx.ctx.state().get_file_format_factory("parquet").unwrap();
        let df = ctx
            .read(
                parquet.to_string_lossy().to_string(),
                &HashMap::new(),
                Some(parquet_format),
                false,
            )
            .await
            .unwrap();
        // The example fixture explicitly declares `"crs": null`.
        assert_eq!(
            df.schema().sedona_types().nth(1).unwrap().unwrap(),
            SedonaType::WkbView(Edges::Planar, None)
        );
    }

    #[derive(Debug)]
    struct ExampleSpec {}

    #[async_trait]
    impl ExternalFormatSpec for ExampleSpec {
        async fn infer_schema(&self, _location: &Object) -> Result<Schema> {
            Ok(Schema::new(vec![Field::new("x", DataType::Utf8, true)]))
        }

        async fn open_reader(
            &self,
            _args: &OpenReaderArgs,
        ) -> Result<Box<dyn RecordBatchReader + Send>> {
            let batch = RecordBatch::try_from_iter([(
                "x",
                create_array!(Utf8, ["one", "two", "three", "four"]) as ArrayRef,
            )])
            .unwrap();
            let schema = batch.schema();
            Ok(Box::new(RecordBatchIterator::new([Ok(batch)], schema)))
        }

        fn with_options(
            &self,
            options: &HashMap<String, String>,
        ) -> Result<Arc<dyn ExternalFormatSpec>> {
            // Ensure we fail if we see any key/value options to ensure aws/gcs options
            // are stripped.
            if !options.is_empty() {
                return not_impl_err!("key/value options not implemented");
            }

            Ok(Arc::new(Self {}))
        }
    }

    #[tokio::test]
    async fn external_format() {
        let ctx = SedonaContext::new_local_interactive().await.unwrap();
        let spec = Arc::new(ExampleSpec {});
        let file_that_exists = test_geoparquet("example", "geometry").unwrap();

        // Ensure read_external_format() works
        let df = ctx
            .read_external_format(spec.clone(), file_that_exists.clone(), None, false, None)
            .await
            .unwrap();
        let batches = df.collect().await.unwrap();

        assert_batches_eq!(
            [
                "+-------+",
                "| x     |",
                "+-------+",
                "| one   |",
                "| two   |",
                "| three |",
                "| four  |",
                "+-------+",
            ],
            &batches
        );

        // Ensure that key/value options used by aws/gcs are stripped
        let kv_options = HashMap::from([("key".to_string(), "value".to_string())]);
        ctx.read_external_format(
            spec.clone(),
            file_that_exists.clone(),
            Some(&kv_options),
            false,
            None,
        )
        .await
        .expect_err("should error for unsupported key/value options");

        let kv_options = HashMap::from([
            ("gcs.something".to_string(), "value".to_string()),
            ("aws.something".to_string(), "value".to_string()),
        ]);
        ctx.read_external_format(
            spec.clone(),
            file_that_exists.clone(),
            Some(&kv_options),
            false,
            None,
        )
        .await
        .expect("should succeed because aws and gcs options were stripped");
    }

    #[tokio::test]
    async fn format_from_external_table() {
        let ctx = SedonaContext::new_local_interactive().await.unwrap();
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

        let df = ctx.ctx.table("test").await.unwrap();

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

    #[tokio::test]
    async fn test_auto_configure_spilled_batch_threshold() {
        use crate::context_builder::SedonaContextBuilder;
        use sedona_common::option::SedonaOptions;

        // Specify a memory limit (10GB), spilled batch threshold will also be limited,
        // but no lower than 10MB due to the minimum floor.
        let memory_limit: usize = 10 * 1024 * 1024 * 1024;
        let ctx = SedonaContextBuilder::new()
            .with_memory_limit(memory_limit)
            .build()
            .await
            .unwrap();
        let state = ctx.ctx.state();
        let opts = state
            .config_options()
            .extensions
            .get::<SedonaOptions>()
            .expect("SedonaOptions not found");
        assert!(opts.spatial_join.spilled_batch_in_memory_size_threshold >= 10 * 1024 * 1024);

        // Explicitly disable the memory limit; spilled batch threshold should be unlimited
        // (0 means unlimited)
        let ctx = SedonaContextBuilder::new()
            .without_memory_limit()
            .build()
            .await
            .unwrap();
        let state = ctx.ctx.state();
        let opts = state
            .config_options()
            .extensions
            .get::<SedonaOptions>()
            .expect("SedonaOptions not found");
        assert_eq!(opts.spatial_join.spilled_batch_in_memory_size_threshold, 0);
    }

    #[tokio::test]
    async fn raster_cache_budget_follows_the_memory_limit() {
        use crate::context_builder::SedonaContextBuilder;
        use sedona_common::option::SedonaOptions;

        // 1 GiB limit: an eighth of it, below the 512 MiB default.
        let ctx = SedonaContextBuilder::new()
            .with_memory_limit(1024 * 1024 * 1024)
            .build()
            .await
            .unwrap();
        let state = ctx.ctx.state();
        let opts = state
            .config_options()
            .extensions
            .get::<SedonaOptions>()
            .unwrap();
        assert_eq!(opts.raster.cache_max_bytes, 128 * 1024 * 1024);
        assert_eq!(ctx.raster_chunk_cache().max_bytes(), 128 * 1024 * 1024);

        // 16 GiB limit: capped at the default.
        let ctx = SedonaContextBuilder::new()
            .with_memory_limit(16 * 1024 * 1024 * 1024)
            .build()
            .await
            .unwrap();
        let state = ctx.ctx.state();
        let opts = state
            .config_options()
            .extensions
            .get::<SedonaOptions>()
            .unwrap();
        assert_eq!(opts.raster.cache_max_bytes, DEFAULT_RASTER_CACHE_MAX_BYTES);

        // No limit: the default.
        let ctx = SedonaContextBuilder::new()
            .without_memory_limit()
            .build()
            .await
            .unwrap();
        assert_eq!(
            ctx.raster_chunk_cache().max_bytes(),
            DEFAULT_RASTER_CACHE_MAX_BYTES
        );
    }

    /// Test geography literal bounding via the WkbBounder2DFactory → SpatialFilterFactory path.
    ///
    /// This covers antimeridian wraparound, distance expansion (~100km), and NULL handling.
    #[cfg(feature = "s2geography")]
    #[tokio::test]
    async fn test_geography_literal_bounder() {
        use datafusion::physical_expr::expressions::Literal as PhysicalLiteral;
        use sedona_common::option::SedonaOptions;
        use sedona_expr::spatial_filter::SpatialFilterFactory;
        use sedona_geometry::interval::IntervalTrait;
        use sedona_schema::datatypes::{WKB_GEOGRAPHY, WKB_VIEW_GEOGRAPHY};
        use sedona_testing::create::create_scalar;

        let ctx = SedonaContext::new_local_interactive().await.unwrap();

        // Derive the factory from the context's SedonaOptions (which has the geography
        // bounder registered during context creation when s2geography feature is enabled)
        let state = ctx.ctx.state();
        let sedona_options = state
            .config_options()
            .extensions
            .get::<SedonaOptions>()
            .expect("SedonaOptions should be registered");
        let factory = SpatialFilterFactory::default()
            .with_bounder_factory(sedona_options.runtime.bounder_factory().clone());

        for sedona_type in [WKB_GEOGRAPHY, WKB_VIEW_GEOGRAPHY] {
            let storage_field = sedona_type.to_storage_field("", true).unwrap();

            // Test antimeridian wraparound bounds
            let scalar = create_scalar(Some("MULTIPOINT ((-179 42), (179 43))"), &sedona_type);
            let literal =
                PhysicalLiteral::new_with_metadata(scalar, Some(storage_field.metadata().into()));
            let raw_bounds = factory.literal_bounds(&literal, None).unwrap();

            // Should produce a wraparound interval crossing the antimeridian
            assert!(
                raw_bounds.x().is_wraparound(),
                "Expected wraparound x interval for antimeridian-crossing input"
            );
            // Check x bounds are reasonable (near ±179)
            assert!(
                raw_bounds.x().lo() > 178.99999 && raw_bounds.x().lo() <= 179.0,
                "x.lo() {} should be near 179",
                raw_bounds.x().lo()
            );
            assert!(
                raw_bounds.x().hi() >= -179.0 && raw_bounds.x().hi() < -178.99999,
                "x.hi() {} should be near -179",
                raw_bounds.x().hi()
            );
            // Check y bounds
            assert!(
                raw_bounds.y().lo() > 41.0 && raw_bounds.y().lo() <= 42.0,
                "y.lo() {} should be near 42",
                raw_bounds.y().lo()
            );
            assert!(
                raw_bounds.y().hi() >= 43.0 && raw_bounds.y().hi() < 44.0,
                "y.hi() {} should be near 43",
                raw_bounds.y().hi()
            );

            // Test distance expansion (~100km ≈ 0.9 degrees)
            let expanded_bounds = factory.literal_bounds(&literal, Some(100_000.0)).unwrap();
            assert!(
                expanded_bounds.x().is_wraparound(),
                "Expanded bounds should still be wraparound"
            );
            // Expanded bounds should be larger than raw bounds
            assert!(
                raw_bounds.x().lo() - expanded_bounds.x().lo() > 0.5,
                "Expanded x.lo() should be > 0.5 degrees larger"
            );
            assert!(
                expanded_bounds.x().hi() - raw_bounds.x().hi() > 0.5,
                "Expanded x.hi() should be > 0.5 degrees larger"
            );
            assert!(
                raw_bounds.y().lo() - expanded_bounds.y().lo() > 0.5,
                "Expanded y.lo() should be > 0.5 degrees larger"
            );
            assert!(
                expanded_bounds.y().hi() - raw_bounds.y().hi() > 0.5,
                "Expanded y.hi() should be > 0.5 degrees larger"
            );

            // Test NULL literal → empty bounds
            let null_scalar = create_scalar(None, &sedona_type);
            let null_literal = PhysicalLiteral::new_with_metadata(
                null_scalar,
                Some(storage_field.metadata().into()),
            );
            let null_bounds = factory.literal_bounds(&null_literal, None).unwrap();
            assert!(
                null_bounds.is_empty(),
                "NULL literal should produce empty bounds"
            );
        }
    }

    /// Test that LazyProjEngine is properly wired up through the global PROJ engine.
    ///
    /// This covers the three CrsEngine methods: to_projjson, get_transform_crs_to_crs,
    /// and get_transform_pipeline.
    #[cfg(feature = "proj")]
    #[tokio::test]
    async fn test_lazy_proj_engine() {
        use sedona_common::option::SedonaOptions;

        let ctx = SedonaContext::new_local_interactive().await.unwrap();

        // Derive the CrsEngine from the context's SedonaOptions
        let state = ctx.ctx.state();
        let sedona_options = state
            .config_options()
            .extensions
            .get::<SedonaOptions>()
            .expect("SedonaOptions should be registered");
        let engine = sedona_options.runtime.crs_engine();

        // Test to_projjson: convert EPSG:4326 to PROJJSON
        let projjson = engine.to_projjson("EPSG:4326").unwrap();
        assert!(
            projjson.contains("WGS 84") || projjson.contains("\"id\""),
            "PROJJSON should contain WGS 84 or id field: {}",
            projjson
        );

        // Test get_transform_crs_to_crs: WGS84 to Web Mercator
        let transform = engine
            .get_transform_crs_to_crs("EPSG:4326", "EPSG:3857", None, "")
            .unwrap();
        let mut coord = (0.0, 0.0); // (lng, lat) = (0, 0)
        transform.transform_coord(&mut coord).unwrap();
        // (0, 0) in WGS84 should transform to (0, 0) in Web Mercator
        assert!(
            coord.0.abs() < 1.0 && coord.1.abs() < 1.0,
            "Origin should map to near-origin in Web Mercator: {:?}",
            coord
        );

        // Test get_transform_pipeline: a simple pipeline that does nothing
        let pipeline_transform = engine.get_transform_pipeline("+proj=noop", "").unwrap();
        let mut coord2 = (10.0, 20.0);
        pipeline_transform.transform_coord(&mut coord2).unwrap();
        assert!(
            (coord2.0 - 10.0).abs() < 1e-10 && (coord2.1 - 20.0).abs() < 1e-10,
            "noop pipeline should preserve coordinates: {:?}",
            coord2
        );
    }

    /// Builds a one-row table `t(rast)` whose raster has one OutDb band
    /// served by `format`, registered on `ctx`.
    async fn register_outdb_table(ctx: &SedonaContext, uri: &str, format: &str) {
        use arrow_array::RecordBatch;
        use sedona_raster::builder::{RasterBuilder, StartBandArgs};
        use sedona_schema::raster::BandDataType;

        let mut b = RasterBuilder::new(1);
        b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[4, 8], None)
            .unwrap();
        b.start_band(StartBandArgs {
            name: Some("band0"),
            outdb_uri: Some(uri),
            outdb_format: Some(format),
            ..StartBandArgs::new(&["y", "x"], &[4, 8], BandDataType::UInt8)
        })
        .unwrap();
        b.band_data_writer().append_value([0u8; 0]);
        b.finish_band().unwrap();
        b.finish_raster().unwrap();
        let rasters: ArrayRef = Arc::new(b.finish().unwrap());
        let field = SedonaType::Raster.to_storage_field("rast", true).unwrap();
        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema, vec![rasters]).unwrap();
        ctx.ctx.register_batch("t", batch).unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn raster_io_budget_is_shared_and_follows_the_session_setting() {
        let ctx = SedonaContext::new();
        let budget = ctx.raster_io_budget().clone();
        assert_eq!(
            budget.limit(),
            sedona_common::option::DEFAULT_RASTER_GDAL_OPEN_CONCURRENCY
        );
        let state = ctx.ctx.state();
        let extension = state
            .config()
            .options()
            .extensions
            .get::<RasterLoaderConfig>()
            .unwrap();
        assert!(extension.io_budget().ptr_eq(&budget));

        let path = sedona_testing::data::test_raster("test4.tiff").unwrap();
        let run = |sql: String| {
            let ctx = ctx.ctx.clone();
            async move { ctx.sql(&sql).await.unwrap().collect().await.unwrap() }
        };

        // SET resizes the budget that RS_FromPath opens files under.
        run("SET sedona.raster.gdal_open_concurrency = 3".to_string()).await;
        run(format!("SELECT RS_Width(RS_FromPath('{path}'))")).await;
        assert_eq!(budget.limit(), 3);
        assert!(budget.peak_in_use() >= 1);

        // And the one the GDAL loader reads pixels under for RS_EnsureLoaded.
        run("SET sedona.raster.gdal_open_concurrency = 5".to_string()).await;
        run(format!("SELECT RS_EnsureLoaded(RS_FromPath('{path}'))")).await;
        assert_eq!(budget.limit(), 5);
        assert_eq!(budget.in_use(), 0);
        assert_eq!(budget.available(), 5);
    }

    #[tokio::test]
    async fn rs_ensureloaded_serves_repeated_queries_from_the_chunk_cache() {
        use arrow_buffer::Buffer;
        use sedona_raster::raster_loader::{
            AsyncRasterLoader, RasterLoadRequest, RasterLoadResult,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        /// Counts the requests it serves.
        #[derive(Debug, Default)]
        struct CountingLoader {
            requests: AtomicUsize,
        }
        #[async_trait]
        impl AsyncRasterLoader for CountingLoader {
            fn name(&self) -> &str {
                "counting"
            }
            fn supports_format(&self, format: Option<&str>) -> bool {
                format == Some("counting")
            }
            async fn load(
                &self,
                reqs: &[&RasterLoadRequest],
            ) -> std::result::Result<Vec<RasterLoadResult>, arrow_schema::ArrowError> {
                self.requests.fetch_add(reqs.len(), Ordering::Relaxed);
                Ok(reqs
                    .iter()
                    .map(|req| RasterLoadResult::unresolved(Buffer::from_vec(vec![9u8; 32]), req))
                    .collect())
            }
        }

        let ctx = SedonaContext::new();
        let loader = Arc::new(CountingLoader::default());
        ctx.register_raster_loader(loader.clone());
        register_outdb_table(&ctx, "counting://a", "counting").await;

        let run = |ctx: &SedonaContext| {
            let ctx = ctx.ctx.clone();
            async move {
                ctx.sql("SELECT RS_EnsureLoaded(rast) FROM t")
                    .await
                    .unwrap()
                    .collect()
                    .await
                    .unwrap()
            }
        };

        // First query loads; the second is served from the cache.
        run(&ctx).await;
        run(&ctx).await;
        assert_eq!(loader.requests.load(Ordering::Relaxed), 1);
        let stats = ctx.raster_chunk_cache().stats();
        assert_eq!((stats.inserts, stats.hits), (1, 1));
        // The pool is charged for the cached allocation while it lives.
        assert_eq!(ctx.ctx.runtime_env().memory_pool.reserved(), 32);

        // Disabling the cache from SQL drops what was held at once.
        ctx.ctx
            .sql("SET sedona.raster.cache_max_bytes = 0")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(ctx.raster_chunk_cache().stats().entries, 0);
        assert_eq!(ctx.ctx.runtime_env().memory_pool.reserved(), 0);
        run(&ctx).await;
        assert_eq!(loader.requests.load(Ordering::Relaxed), 2);
        assert_eq!(ctx.raster_chunk_cache().stats().entries, 0);
        assert_eq!(ctx.ctx.runtime_env().memory_pool.reserved(), 0);
    }

    #[tokio::test]
    async fn a_query_planned_before_set_keeps_the_new_raster_limits() {
        use arrow_buffer::Buffer;
        use sedona_raster::raster_loader::{
            AsyncRasterLoader, RasterLoadRequest, RasterLoadResult,
        };

        /// Serves every band with the same bytes.
        #[derive(Debug)]
        struct ConstantLoader;
        #[async_trait]
        impl AsyncRasterLoader for ConstantLoader {
            fn name(&self) -> &str {
                "constant"
            }
            fn supports_format(&self, format: Option<&str>) -> bool {
                format == Some("constant")
            }
            async fn load(
                &self,
                reqs: &[&RasterLoadRequest],
            ) -> std::result::Result<Vec<RasterLoadResult>, arrow_schema::ArrowError> {
                Ok(reqs
                    .iter()
                    .map(|req| RasterLoadResult::unresolved(Buffer::from_vec(vec![9u8; 32]), req))
                    .collect())
            }
        }

        let ctx = SedonaContext::new();
        ctx.register_raster_loader(Arc::new(ConstantLoader));
        register_outdb_table(&ctx, "constant://a", "constant").await;

        // Planned under the default limits, run after both are changed.
        let planned = ctx
            .ctx
            .sql("SELECT RS_EnsureLoaded(rast) FROM t")
            .await
            .unwrap();
        for sql in [
            "SET sedona.raster.gdal_open_concurrency = 2",
            "SET sedona.raster.cache_max_bytes = 0",
        ] {
            ctx.ctx.sql(sql).await.unwrap().collect().await.unwrap();
        }
        assert_eq!(ctx.raster_io_budget().limit(), 2);
        assert_eq!(ctx.raster_chunk_cache().max_bytes(), 0);

        planned.collect().await.unwrap();
        assert_eq!(ctx.raster_io_budget().limit(), 2);
        assert_eq!(ctx.raster_chunk_cache().max_bytes(), 0);
        assert_eq!(ctx.raster_chunk_cache().stats().entries, 0);
    }

    #[tokio::test]
    async fn test_ffi_use_async_default_and_sql_override() {
        use sedona_common::option::SedonaOptions;

        let ctx = SedonaContext::new_local_interactive().await.unwrap();
        let show_default = ctx
            .sql("SHOW sedona.ffi.use_async")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_batches_eq!(
            [
                "+----------------------+-------+",
                "| name                 | value |",
                "+----------------------+-------+",
                "| sedona.ffi.use_async | true  |",
                "+----------------------+-------+",
            ],
            &show_default
        );
        assert!(
            ctx.ctx
                .state()
                .config_options()
                .extensions
                .get::<SedonaOptions>()
                .unwrap()
                .ffi
                .use_async
        );

        ctx.sql("SET sedona.ffi.use_async TO false")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let show_override = ctx
            .sql("SHOW sedona.ffi.use_async")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_batches_eq!(
            [
                "+----------------------+-------+",
                "| name                 | value |",
                "+----------------------+-------+",
                "| sedona.ffi.use_async | false |",
                "+----------------------+-------+",
            ],
            &show_override
        );
        assert!(
            !ctx.ctx
                .state()
                .config_options()
                .extensions
                .get::<SedonaOptions>()
                .unwrap()
                .ffi
                .use_async
        );
    }

    #[tokio::test]
    async fn dml_sql_executes_eagerly_and_collect_is_idempotent() -> Result<()> {
        let ctx = SedonaContext::new();
        ctx.sql("CREATE TABLE dml_test (id INT, val INT)").await?;

        // INSERT executes during .sql() without collecting the returned DataFrame.
        let insert_df = ctx
            .sql("INSERT INTO dml_test VALUES (1, 10), (2, 20)")
            .await?;
        let rows = ctx
            .sql("SELECT id, val FROM dml_test ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+-----+",
                "| id | val |",
                "+----+-----+",
                "| 1  | 10  |",
                "| 2  | 20  |",
                "+----+-----+",
            ],
            &rows
        );

        // Collecting the INSERT DataFrame repeatedly returns the row count
        // without inserting rows again.
        for batches in [
            insert_df.clone().collect().await?,
            insert_df.collect().await?,
        ] {
            #[rustfmt::skip]
            assert_batches_eq!(
                [
                    "+-------+",
                    "| count |",
                    "+-------+",
                    "| 2     |",
                    "+-------+",
                ],
                &batches
            );
        }
        let rows = ctx
            .sql("SELECT id, val FROM dml_test ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+-----+",
                "| id | val |",
                "+----+-----+",
                "| 1  | 10  |",
                "| 2  | 20  |",
                "+----+-----+",
            ],
            &rows
        );

        // UPDATE executes during .sql() and repeated collects do not re-apply it.
        let update_df = ctx
            .sql("UPDATE dml_test SET val = val + 5 WHERE id = 2")
            .await?;
        let rows = ctx
            .sql("SELECT id, val FROM dml_test ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+-----+",
                "| id | val |",
                "+----+-----+",
                "| 1  | 10  |",
                "| 2  | 25  |",
                "+----+-----+",
            ],
            &rows
        );
        for batches in [
            update_df.clone().collect().await?,
            update_df.collect().await?,
        ] {
            #[rustfmt::skip]
            assert_batches_eq!(
                [
                    "+-------+",
                    "| count |",
                    "+-------+",
                    "| 1     |",
                    "+-------+",
                ],
                &batches
            );
        }
        let rows = ctx
            .sql("SELECT id, val FROM dml_test ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+-----+",
                "| id | val |",
                "+----+-----+",
                "| 1  | 10  |",
                "| 2  | 25  |",
                "+----+-----+",
            ],
            &rows
        );

        // DELETE executes during .sql() and repeated collects do not re-apply it.
        let delete_df = ctx.sql("DELETE FROM dml_test WHERE id = 1").await?;
        let rows = ctx
            .sql("SELECT id, val FROM dml_test ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+-----+",
                "| id | val |",
                "+----+-----+",
                "| 2  | 25  |",
                "+----+-----+",
            ],
            &rows
        );
        for batches in [
            delete_df.clone().collect().await?,
            delete_df.collect().await?,
        ] {
            #[rustfmt::skip]
            assert_batches_eq!(
                [
                    "+-------+",
                    "| count |",
                    "+-------+",
                    "| 1     |",
                    "+-------+",
                ],
                &batches
            );
        }

        Ok(())
    }

    #[tokio::test]
    async fn dml_multi_sql_executes_in_order_and_stops_on_error() -> Result<()> {
        let ctx = SedonaContext::new();
        let results = ctx
            .multi_sql(
                "CREATE TABLE multi_dml (id INT, val INT);
                 INSERT INTO multi_dml VALUES (1, 10), (2, 20);
                 UPDATE multi_dml SET val = 200 WHERE id = 2;
                 DELETE FROM multi_dml WHERE id = 1;
                 SELECT id, val FROM multi_dml ORDER BY id",
            )
            .await?;
        assert_eq!(results.len(), 5);

        // Collecting only the final SELECT must observe all preceding DML statements.
        let rows = results[4].clone().collect().await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+-----+",
                "| id | val |",
                "+----+-----+",
                "| 2  | 200 |",
                "+----+-----+",
            ],
            &rows
        );

        // Collecting the DML DataFrames multiple times preserves counts without mutating.
        for (df, expected_count) in [(&results[1], "2"), (&results[2], "1"), (&results[3], "1")] {
            for batches in [df.clone().collect().await?, df.clone().collect().await?] {
                assert_batches_eq!(
                    [
                        "+-------+",
                        "| count |",
                        "+-------+",
                        &format!("| {expected_count:<5} |"),
                        "+-------+",
                    ],
                    &batches
                );
            }
        }
        let rows = ctx
            .sql("SELECT id, val FROM multi_dml ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+-----+",
                "| id | val |",
                "+----+-----+",
                "| 2  | 200 |",
                "+----+-----+",
            ],
            &rows
        );

        // A DML execution error must fail in multi_sql() and prevent subsequent statements.
        let err = ctx
            .multi_sql(
                "INSERT INTO multi_dml VALUES (3, 30);
                 INSERT INTO multi_dml SELECT 4, 1 / 0;
                 INSERT INTO multi_dml VALUES (5, 50)",
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().to_lowercase().contains("divide by zero"),
            "unexpected error: {err}"
        );
        let rows = ctx
            .sql("SELECT id, val FROM multi_dml ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+-----+",
                "| id | val |",
                "+----+-----+",
                "| 2  | 200 |",
                "| 3  | 30  |",
                "+----+-----+",
            ],
            &rows
        );

        Ok(())
    }

    #[tokio::test]
    async fn sql_multi_statement_dml_errors_before_executing() -> Result<()> {
        let ctx = SedonaContext::new();
        ctx.sql("CREATE TABLE single_stmt_dml (id INT)").await?;

        let err = ctx
            .sql("INSERT INTO single_stmt_dml VALUES (2); INSERT INTO single_stmt_dml VALUES (3)")
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("Expected single SQL statement"),
            "unexpected error: {err}"
        );

        let rows = ctx
            .sql("SELECT id FROM single_stmt_dml")
            .await?
            .collect()
            .await?;
        assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);

        Ok(())
    }

    #[tokio::test]
    async fn explain_dml_stays_lazy_and_does_not_mutate() -> Result<()> {
        let ctx = SedonaContext::new();
        ctx.sql("CREATE TABLE explain_dml (id INT)").await?;

        let explain_df = ctx
            .sql("EXPLAIN INSERT INTO explain_dml VALUES (1)")
            .await?;
        let rows = ctx
            .sql("SELECT id FROM explain_dml")
            .await?
            .collect()
            .await?;
        assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);

        let explain_batches = explain_df.collect().await?;
        let plan_text =
            datafusion::arrow::util::pretty::pretty_format_batches(&explain_batches)?.to_string();
        assert!(plan_text.contains("Dml"), "{plan_text}");

        let rows = ctx
            .sql("SELECT id FROM explain_dml")
            .await?
            .collect()
            .await?;
        assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);

        Ok(())
    }

    #[tokio::test]
    async fn prepared_and_parameterized_dml_sql() -> Result<()> {
        use datafusion_common::ScalarValue;

        let ctx = SedonaContext::new();
        ctx.sql("CREATE TABLE param_dml (id INT)").await?;

        // PREPARE + EXECUTE of DML executes eagerly on EXECUTE.
        let results = ctx
            .multi_sql(
                "PREPARE ins(INT) AS INSERT INTO param_dml VALUES ($1);
                 EXECUTE ins(42)",
            )
            .await?;
        assert_eq!(results.len(), 2);
        let rows = ctx
            .sql("SELECT id FROM param_dml ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+",
                "| id |",
                "+----+",
                "| 42 |",
                "+----+",
            ],
            &rows
        );
        for batches in [
            results[1].clone().collect().await?,
            results[1].clone().collect().await?,
        ] {
            #[rustfmt::skip]
            assert_batches_eq!(
                [
                    "+-------+",
                    "| count |",
                    "+-------+",
                    "| 1     |",
                    "+-------+",
                ],
                &batches
            );
        }

        // Unbound placeholders remain lazy and reusable; binding executes DML once.
        let df = ctx.sql("INSERT INTO param_dml VALUES ($1)").await?;
        let rows = ctx
            .sql("SELECT id FROM param_dml ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);

        let bound = df
            .clone()
            .with_sedona_param_values(vec![ScalarValue::Int32(Some(99))])
            .await?;
        // Row 99 must be visible immediately after binding, before collecting `bound`.
        let rows = ctx
            .sql("SELECT id FROM param_dml ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+",
                "| id |",
                "+----+",
                "| 42 |",
                "| 99 |",
                "+----+",
            ],
            &rows
        );

        // Collecting the same bound result twice returns the same count without re-inserting.
        for counts in [bound.clone().collect().await?, bound.collect().await?] {
            #[rustfmt::skip]
            assert_batches_eq!(
                [
                    "+-------+",
                    "| count |",
                    "+-------+",
                    "| 1     |",
                    "+-------+",
                ],
                &counts
            );
        }
        let rows = ctx
            .sql("SELECT id FROM param_dml ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+----+",
                "| id |",
                "+----+",
                "| 42 |",
                "| 99 |",
                "+----+",
            ],
            &rows
        );

        // The unbound DataFrame stays reusable for subsequent bindings.
        let bound_second = df
            .with_sedona_param_values(vec![ScalarValue::Int32(Some(100))])
            .await?;
        let rows = ctx
            .sql("SELECT id FROM param_dml ORDER BY id")
            .await?
            .collect()
            .await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+-----+",
                "| id  |",
                "+-----+",
                "| 42  |",
                "| 99  |",
                "| 100 |",
                "+-----+",
            ],
            &rows
        );
        let counts = bound_second.collect().await?;
        #[rustfmt::skip]
        assert_batches_eq!(
            [
                "+-------+",
                "| count |",
                "+-------+",
                "| 1     |",
                "+-------+",
            ],
            &counts
        );

        Ok(())
    }

    #[tokio::test]
    async fn custom_table_provider_dml_executes_once_during_sql() -> Result<()> {
        use arrow_array::UInt64Array;
        use arrow_schema::SchemaRef;
        use datafusion::catalog::Session;
        use datafusion::datasource::TableType;
        use datafusion::physical_expr::EquivalenceProperties;
        use datafusion_common::tree_node::TreeNodeRecursion;
        use datafusion_execution::TaskContext;
        use datafusion_expr::Expr;
        use datafusion_physical_plan::memory::MemoryStream;
        use datafusion_physical_plan::{
            DisplayAs, DisplayFormatType, ExecutionPlan, PhysicalExpr, PlanProperties,
            SendableRecordBatchStream,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct CountingDmlExec {
            executions: Arc<AtomicUsize>,
            count_value: u64,
            properties: Arc<PlanProperties>,
        }

        impl CountingDmlExec {
            fn new(executions: Arc<AtomicUsize>, count_value: u64) -> Self {
                let schema = Arc::new(Schema::new(vec![Field::new(
                    "count",
                    DataType::UInt64,
                    false,
                )]));
                let properties = Arc::new(PlanProperties::new(
                    EquivalenceProperties::new(schema),
                    datafusion_physical_plan::Partitioning::UnknownPartitioning(1),
                    datafusion_physical_plan::execution_plan::EmissionType::Incremental,
                    datafusion_physical_plan::execution_plan::Boundedness::Bounded,
                ));
                Self {
                    executions,
                    count_value,
                    properties,
                }
            }
        }

        impl DisplayAs for CountingDmlExec {
            fn fmt_as(
                &self,
                _t: DisplayFormatType,
                f: &mut std::fmt::Formatter<'_>,
            ) -> std::fmt::Result {
                write!(f, "CountingDmlExec")
            }
        }

        impl ExecutionPlan for CountingDmlExec {
            fn name(&self) -> &str {
                "CountingDmlExec"
            }

            fn properties(&self) -> &Arc<PlanProperties> {
                &self.properties
            }

            fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
                vec![]
            }

            fn with_new_children(
                self: Arc<Self>,
                children: Vec<Arc<dyn ExecutionPlan>>,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                if !children.is_empty() {
                    return datafusion_common::internal_err!(
                        "CountingDmlExec does not have children"
                    );
                }
                Ok(self)
            }

            fn apply_expressions(
                &self,
                _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
            ) -> Result<TreeNodeRecursion> {
                Ok(TreeNodeRecursion::Continue)
            }

            fn execute(
                &self,
                _partition: usize,
                _context: Arc<TaskContext>,
            ) -> Result<SendableRecordBatchStream> {
                self.executions.fetch_add(1, Ordering::SeqCst);
                let schema = self.schema();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(UInt64Array::from(vec![self.count_value]))],
                )?;
                Ok(Box::pin(MemoryStream::try_new(vec![batch], schema, None)?))
            }
        }

        #[derive(Debug)]
        struct CountingDmlTable {
            schema: SchemaRef,
            insert_runs: Arc<AtomicUsize>,
            update_runs: Arc<AtomicUsize>,
            delete_runs: Arc<AtomicUsize>,
            truncate_runs: Arc<AtomicUsize>,
        }

        #[async_trait]
        impl TableProvider for CountingDmlTable {
            fn schema(&self) -> SchemaRef {
                Arc::clone(&self.schema)
            }

            fn table_type(&self) -> TableType {
                TableType::Base
            }

            async fn scan(
                &self,
                _state: &dyn Session,
                projection: Option<&Vec<usize>>,
                _filters: &[Expr],
                _limit: Option<usize>,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                let schema = match projection {
                    Some(indices) => Arc::new(self.schema.project(indices)?),
                    None => Arc::clone(&self.schema),
                };
                Ok(Arc::new(datafusion_physical_plan::empty::EmptyExec::new(
                    schema,
                )))
            }

            async fn insert_into(
                &self,
                _state: &dyn Session,
                _input: Arc<dyn ExecutionPlan>,
                _insert_op: InsertOp,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                Ok(Arc::new(CountingDmlExec::new(
                    Arc::clone(&self.insert_runs),
                    10,
                )))
            }

            async fn update(
                &self,
                _state: &dyn Session,
                _assignments: Vec<(String, Expr)>,
                _filters: Vec<Expr>,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                Ok(Arc::new(CountingDmlExec::new(
                    Arc::clone(&self.update_runs),
                    20,
                )))
            }

            async fn delete_from(
                &self,
                _state: &dyn Session,
                _filters: Vec<Expr>,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                Ok(Arc::new(CountingDmlExec::new(
                    Arc::clone(&self.delete_runs),
                    30,
                )))
            }

            async fn truncate(&self, _state: &dyn Session) -> Result<Arc<dyn ExecutionPlan>> {
                Ok(Arc::new(CountingDmlExec::new(
                    Arc::clone(&self.truncate_runs),
                    40,
                )))
            }
        }

        let ctx = SedonaContext::new();
        let insert_runs = Arc::new(AtomicUsize::new(0));
        let update_runs = Arc::new(AtomicUsize::new(0));
        let delete_runs = Arc::new(AtomicUsize::new(0));
        let truncate_runs = Arc::new(AtomicUsize::new(0));
        let table = Arc::new(CountingDmlTable {
            schema: Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, true)])),
            insert_runs: Arc::clone(&insert_runs),
            update_runs: Arc::clone(&update_runs),
            delete_runs: Arc::clone(&delete_runs),
            truncate_runs: Arc::clone(&truncate_runs),
        });
        ctx.ctx.register_table("custom_dml", table)?;

        for (sql, counter, expected_count) in [
            ("INSERT INTO custom_dml VALUES (1)", &insert_runs, 10u64),
            ("UPDATE custom_dml SET id = 2", &update_runs, 20u64),
            ("DELETE FROM custom_dml WHERE id = 2", &delete_runs, 30u64),
            ("TRUNCATE TABLE custom_dml", &truncate_runs, 40u64),
        ] {
            let df = ctx.sql(sql).await?;
            assert_eq!(counter.load(Ordering::SeqCst), 1, "{sql}");

            for batches in [df.clone().collect().await?, df.collect().await?] {
                assert_eq!(batches.len(), 1, "{sql}");
                let counts = batches[0]
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap();
                assert_eq!(counts.value(0), expected_count, "{sql}");
            }
            assert_eq!(counter.load(Ordering::SeqCst), 1, "{sql} re-executed");
        }

        Ok(())
    }
}
