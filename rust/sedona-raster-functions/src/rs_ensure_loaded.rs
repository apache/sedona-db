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

//! `RS_EnsureLoaded(raster) -> raster` — scalar UDF that materialises
//! the pixel bytes of any OutDb bands in the input raster column.
//!
//! Walks every input row, identifies bands whose `data` column is empty
//! (the schema-OutDb discriminator), resolves each band's `codecs` to a
//! [`ChunkCodec`] through the [`RasterLoaderRegistry`] held on `SedonaContext`,
//! groups the bands by codec,
//! and assembles an output `RecordBatch` of the same row count whose
//! `data` columns are populated with the loaded bytes. InDb bands pass
//! through unchanged. Other band/raster metadata is preserved verbatim.
//!
//! The codecs are async ([`ChunkCodec`]), but the UDF is an
//! ordinary synchronous `ScalarUDFImpl`: it runs the load on a dedicated
//! tokio runtime (see [`loader_runtime`]) and blocks the calling thread
//! until the batch is loaded. A sync UDF is planned and evaluated like any
//! other scalar function, so it works in every expression position (nested
//! in another call, in a join filter, in a `CASE` branch) and keeps lazy
//! evaluation where the enclosing expression is lazy. DataFusion's async
//! UDFs are restricted to projections, filters and aggregates and are
//! always evaluated for every row of the batch.

use std::collections::HashMap;
use std::future::Future;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock, RwLock, mpsc};

use arrow_array::{Array, ArrayRef, StructArray};
use arrow_buffer::Buffer;
use arrow_schema::{DataType, FieldRef};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, exec_datafusion_err, plan_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use sedona_common::{sedona_internal_datafusion_err, sedona_internal_err};
use sedona_raster::array::RasterStructArray;
use sedona_raster::builder::{RasterBuilder, RasterOverrides};
use sedona_raster::chunk::{BandChunk, fill_buffer};
use sedona_raster::chunk_cache::{CachedChunk, ChunkKey, NoChunkCache, RasterChunkCache};
use sedona_raster::chunk_codec::{ChunkCodec, ChunkIo, ChunkLoadRequest, StandardCodecs, load};
use sedona_raster::raster_loader::{RasterLoadResult, RasterLoaderConfig, RasterLoaderRegistry};
use sedona_raster::traits::{BandOverrides, BandRef, Override, RasterRef};
use sedona_raster::view_entries::ViewEntries;
use sedona_schema::raster::BandDataType;
use tokio::runtime::{Builder, Handle, Runtime, RuntimeFlavor};

/// `SedonaScalarUDF` metadata key marking a UDF whose kernels read raster
/// pixel bytes. A raster function sets it (value `"true"`) via
/// `with_metadata`; the `RS_EnsureLoaded` optimizer rule keys off it to
/// decide whether to wrap raster arguments with byte materialisation.
///
/// This crate owns the key. The optimizer rule lives in
/// `sedona-query-planner`, which can't depend on this crate, so it carries
/// a duplicate of the same string literal — keep the two in sync.
pub const NEEDS_PIXELS_METADATA_KEY: &str = "needs_pixels";

/// `SedonaScalarUDF` metadata key marking a UDF whose returned raster is
/// already fully materialised in-database. A raster function sets it (value
/// `"true"`) via `with_metadata`; the `RS_EnsureLoaded` optimizer rule keys
/// off it to skip wrapping an argument that is itself such a call (its result
/// is already loaded, so a wrap would be redundant).
///
/// Only set this on functions that guarantee in-database output for loaded
/// input. Like [`NEEDS_PIXELS_METADATA_KEY`], the optimizer rule carries a
/// duplicate of the string literal — keep the two in sync.
pub const RETURNS_BYTES_METADATA_KEY: &str = "returns_bytes";

/// Scalar UDF that resolves OutDb bands by dispatching through the
/// [`RasterLoaderRegistry`] stashed in `ConfigOptions` as a
/// [`RasterLoaderConfig`] extension. The UDF instance itself is
/// session-agnostic — it pulls the registry handle out of
/// `args.config_options.extensions.get::<RasterLoaderConfig>()` at
/// dispatch time, which mirrors how `SedonaRuntime` flows through the
/// session's options.
#[derive(Debug)]
pub struct RsEnsureLoaded {
    signature: Signature,
}

impl Default for RsEnsureLoaded {
    fn default() -> Self {
        Self::new()
    }
}

impl RsEnsureLoaded {
    pub fn new() -> Self {
        Self {
            // `any(1, ...)` accepts whatever single-arg type the caller
            // passes; we validate "argument is a Raster Struct" in
            // `return_field_from_args` and at runtime.
            //
            // `Stable` (not `Volatile`) so DataFusion's CSE pass can
            // deduplicate identical RS_EnsureLoaded(col) calls injected
            // by the optimizer rule. Semantic: within a single query the
            // byte materialisation is deterministic for fixed inputs;
            // across queries the underlying storage may change, so the
            // result isn't `Immutable`. Note that the simplifier does fold
            // `Stable` calls whose arguments are constant, so a call over a
            // constant raster is evaluated at plan time. `RS_FromPath` is
            // `Volatile` and never folded, but an OutDb reference written as
            // a constant `RS_FromStruct` is loaded then.
            signature: Signature::any(1, Volatility::Stable),
        }
    }
}

/// The process-wide tokio runtime the loaders run on.
///
/// `invoke_with_args` is synchronous and is called on whatever thread
/// DataFusion evaluates the expression on — usually a worker of the
/// session's own runtime. The loader futures cannot be driven there: a
/// worker that blocks waiting on its own runtime deadlocks once every
/// worker is waiting. So the loads run on this separate runtime, whose
/// workers are never blocked by query execution, and the calling thread
/// only waits for the result (see [`block_on_loader_runtime`]).
///
/// Multi-threaded with tokio's default worker count: a load fetches
/// chunks a few ahead of the one being decoded, and codecs decode on the
/// blocking pool. The threads sit idle while nothing is loading.
///
/// Like any tokio runtime held in a Python process, the workers do not
/// survive `fork()`: a forked child that inherits an initialised runtime
/// must not call `RS_EnsureLoaded`. Spawn-start multiprocessing is
/// unaffected.
fn loader_runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        Builder::new_multi_thread()
            .thread_name("sedona-raster-loader")
            .enable_all()
            .build()
            .expect("build the raster loader runtime")
    })
}

/// Run `fut` on the [`loader_runtime`] and block until it completes.
///
/// When the calling thread is a worker of a multi-threaded tokio runtime,
/// the wait goes through `block_in_place`, which hands the worker's other
/// tasks to another thread for the duration so the session's runtime keeps
/// making progress. On a current-thread runtime, or outside any runtime,
/// the thread simply blocks. The loader runtime is separate, so the wait
/// cannot deadlock as long as a loader needs nothing from the caller's
/// runtime: every loader runs its blocking work and I/O on the loader
/// runtime (`spawn_blocking` inside a loader lands there too). A loader
/// that awaited a task living on the caller's runtime would hang a
/// current-thread caller.
///
/// The future is detached: once spawned it runs to completion even if the
/// query that asked for it is dropped, and the caller cannot be
/// interrupted while it waits. Cancellation therefore happens between
/// slices, never inside a load.
fn block_on_loader_runtime<F>(fut: F) -> Result<ArrayRef>
where
    F: Future<Output = Result<ArrayRef>> + Send + 'static,
{
    let (tx, rx) = mpsc::sync_channel(1);
    loader_runtime().spawn(async move {
        // The receiver only goes away when the caller gave up waiting,
        // which it never does; nothing to do if the send fails.
        let _ = tx.send(fut.await);
    });
    let wait = move || {
        rx.recv().unwrap_or_else(|_| {
            sedona_internal_err!(
                "RS_EnsureLoaded: the load task ended without a result (it panicked)"
            )
        })
    };
    match Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(wait)
        }
        _ => wait(),
    }
}

/// True if any band of any row of `rasters` is OutDb (has no bytes yet).
fn has_outdb_band(rasters: &RasterStructArray<'_>) -> Result<bool> {
    for raster_idx in 0..rasters.len() {
        if rasters.is_null(raster_idx) {
            continue;
        }
        let raster = rasters.get(raster_idx).map_err(|e| {
            sedona_internal_datafusion_err!(
                "RS_EnsureLoaded: bad input raster row {raster_idx}: {e}"
            )
        })?;
        for band_idx in 0..raster.num_bands() {
            let band = raster.band(band_idx).map_err(|e| {
                sedona_internal_datafusion_err!(
                    "RS_EnsureLoaded: bad input band ({raster_idx},{band_idx}): {e}"
                )
            })?;
            if !band.is_indb() {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Pull the shared registry handle out of a `ConfigOptions`. Returns a
/// helpful error if the [`RasterLoaderConfig`] extension isn't installed
/// — that only happens if a caller bypasses `SedonaContext::new` to
/// build their own session, in which case naming the extension is the
/// right diagnostic.
fn registry_handle_from_config(
    config: &ConfigOptions,
) -> Result<Arc<RwLock<RasterLoaderRegistry>>> {
    config
        .extensions
        .get::<RasterLoaderConfig>()
        .map(|cfg| cfg.registry.handle())
        .ok_or_else(|| {
            sedona_internal_datafusion_err!(
                "RasterLoaderConfig is not registered in this session's ConfigOptions; \
                 RS_EnsureLoaded cannot dispatch without it. Use SedonaContext::new() \
                 or insert the extension manually."
            )
        })
}

/// The chunk and `codecs` an OutDb band is loaded from. Whether the codec
/// can read that form of chunk (a container codec reads whole objects; the
/// standard codecs also read byte ranges and inline bytes) is the codec's
/// to check.
fn loadable_chunk(band: &dyn BandRef) -> std::result::Result<(OwnedChunk, String), String> {
    let Some(chunk) = band.chunk() else {
        return Err("has no data and no chunk to load it from".to_string());
    };
    if chunk.uri.is_none() && chunk.inline.is_none() {
        return Err("has a chunk with neither a uri nor inline bytes".to_string());
    }
    let Some(codecs) = band.codecs() else {
        return Err(format!(
            "has a chunk ({chunk:?}) but no codecs to decode it"
        ));
    };
    Ok((OwnedChunk::from(&chunk), codecs.to_string()))
}

/// A band's chunk, owned so a load can be planned before any `await`.
#[derive(Debug, Clone)]
struct OwnedChunk {
    uri: Option<String>,
    offset: Option<i64>,
    size: Option<i64>,
    checksum: Option<String>,
    inline: Option<Vec<u8>>,
}

impl OwnedChunk {
    fn from(chunk: &BandChunk<'_>) -> Self {
        Self {
            uri: chunk.uri.map(str::to_string),
            offset: chunk.offset,
            size: chunk.size,
            checksum: chunk.checksum.map(str::to_string),
            inline: chunk.inline.map(<[u8]>::to_vec),
        }
    }

    fn as_ref(&self) -> BandChunk<'_> {
        BandChunk {
            uri: self.uri.as_deref(),
            offset: self.offset,
            size: self.size,
            checksum: self.checksum.as_deref(),
            inline: self.inline.as_deref(),
        }
    }
}

fn lookup_codec(
    registry: &Arc<RwLock<RasterLoaderRegistry>>,
    codecs: &str,
) -> Result<Arc<dyn ChunkCodec>> {
    let guard = registry.read().map_err(|e| {
        sedona_internal_datafusion_err!("raster loader registry lock poisoned: {e}")
    })?;
    guard
        .codec_for(codecs)
        .map_err(|e| exec_datafusion_err!("RS_EnsureLoaded: {e}"))
}

/// What the session's codecs read through. A session built without
/// `SedonaContext::new` may have no object stores attached.
fn chunk_io_from_config(config: &ConfigOptions) -> Result<ChunkIo> {
    config
        .extensions
        .get::<RasterLoaderConfig>()
        .and_then(RasterLoaderConfig::chunk_io)
        .ok_or_else(|| {
            sedona_internal_datafusion_err!(
                "RS_EnsureLoaded: this session's RasterLoaderConfig has no object stores \
                 attached; use SedonaContext::new() or attach them with \
                 RasterLoaderConfig::with_object_stores"
            )
        })
}

/// The session's chunk cache. Its budget is `sedona.raster.cache_max_bytes`,
/// kept current by `SET`, so reading it here never resizes it. A session
/// without one (a bare DataFusion context, or a loader config built without
/// a cache) gets a [`NoChunkCache`], so the load path never branches on it.
fn chunk_cache_from_config(config: &ConfigOptions) -> Arc<dyn RasterChunkCache> {
    match config.extensions.get::<RasterLoaderConfig>() {
        Some(loader_config) => loader_config.cache(),
        None => Arc::new(NoChunkCache),
    }
}

// One RsEnsureLoaded per session by construction — equality and hash
// are by identity (i.e. by name). DataFusion needs these to deduplicate
// `ScalarUDF` instances in the function registry; the struct holds no
// per-session state of its own.
impl PartialEq for RsEnsureLoaded {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for RsEnsureLoaded {}
impl Hash for RsEnsureLoaded {
    fn hash<H: Hasher>(&self, state: &mut H) {
        "rs_ensureloaded".hash(state);
    }
}

impl ScalarUDFImpl for RsEnsureLoaded {
    fn name(&self) -> &str {
        "rs_ensureloaded"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        // Never called in practice — `return_field_from_args` below is the
        // authoritative output-type source and carries the raster
        // extension metadata that a bare `DataType` would drop. Provided
        // only to satisfy the trait.
        sedona_internal_err!(
            "RS_EnsureLoaded::return_type should not be called; return_field_from_args is authoritative"
        )
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        // Identity on schema: the output raster has the same fields as the
        // input — only the `data` column's bytes change. Return the input
        // field verbatim so its `"sedona.raster"` extension metadata
        // survives; building a fresh `Field` from the bare `DataType`
        // (as the default `return_type`-based path does) would strip the
        // extension and downstream code would stop recognising the column
        // as a Raster.
        if args.arg_fields.len() != 1 {
            return plan_err!(
                "RS_EnsureLoaded expects exactly one argument, got {}",
                args.arg_fields.len()
            );
        }
        let field = &args.arg_fields[0];
        if !matches!(field.data_type(), DataType::Struct(_)) {
            return plan_err!(
                "RS_EnsureLoaded expects a Raster (Struct) argument, got {}",
                field.data_type()
            );
        }
        Ok(Arc::clone(field))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.args.len() != 1 {
            return sedona_internal_err!("RS_EnsureLoaded() expects a single argument");
        }

        let input_array = args.args[0].to_array(args.number_rows)?;
        // Already loaded (or nothing to load): the raster is returned as is.
        // This is the common case for a redundant call, such as a user's
        // explicit `RS_EnsureLoaded` under a pixel function the planner
        // wraps again, and costs one pass over the band metadata.
        let input_struct = input_array
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| {
                sedona_internal_datafusion_err!(
                    "RS_EnsureLoaded: expected StructArray input, got {:?}",
                    input_array.data_type()
                )
            })?;
        if !has_outdb_band(&RasterStructArray::try_new(input_struct)?)? {
            return Ok(ColumnarValue::Array(input_array));
        }

        let registry = registry_handle_from_config(&args.config_options)?;
        let cache = chunk_cache_from_config(&args.config_options);
        let io = chunk_io_from_config(&args.config_options)?;
        let output = block_on_loader_runtime(async move {
            ensure_loaded(
                &input_array,
                |codecs| lookup_codec(&registry, codecs),
                &io,
                cache.as_ref(),
            )
            .await
        })?;
        Ok(ColumnarValue::Array(output))
    }
}

/// Where a band's bytes come from once the batch has been planned.
enum BandBytes {
    /// InDb: the input band is derived into the output as-is — metadata,
    /// view, and a zero-copy share of its bytes — via [`BandRef::copy_into`].
    InDb,
    /// OutDb: result `pos` of the bundled `load()` issued for codec `group`.
    OutDb { group: usize, pos: usize },
    /// OutDb, served from the session's [`RasterChunkCache`]: whole-source
    /// bytes from an earlier load, laid out in `source_shape`, under the
    /// band's own view.
    Cached(CachedChunk),
}

/// One OutDb band's load request, owned so it can be assembled before any
/// `await` (keeping the future straightforwardly `Send`) and borrowed by
/// the [`ChunkLoadRequest`] slice for the duration of the codec call.
struct LoadRequestPlan {
    /// The band's cache key, kept for storing the result; `None` for a
    /// chunk that is not cached (inline bytes).
    key: Option<ChunkKey>,
    chunk: OwnedChunk,
    codecs: String,
    fill_value: Option<Vec<u8>>,
    dim_names: Vec<String>,
    source_shape: Vec<i64>,
    view: ViewEntries,
    data_type: BandDataType,
}

/// One bundled `load()` call: every OutDb band of the batch whose codecs
/// resolved to `codec`, in `(raster_idx, band_idx)` order.
struct CodecGroup {
    codec: Arc<dyn ChunkCodec>,
    requests: Vec<LoadRequestPlan>,
}

/// `ChunkLoadRequest::dim_names` is parallel to the *source* shape, while
/// [`BandRef::dim_names`] names the *visible* axes. The two only differ when
/// the view permutes axes: map each visible name back to the source axis it
/// reads from, falling back to visible order if the view is not a
/// permutation of the source axes.
fn source_order_dim_names(visible: &[&str], view: &ViewEntries) -> Vec<String> {
    let visible_order = || visible.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    if view.len() != visible.len() {
        return visible_order();
    }
    let mut by_source: Vec<Option<String>> = vec![None; visible.len()];
    for (name, entry) in visible.iter().zip(view.iter()) {
        let Some(slot) = usize::try_from(entry.source_axis)
            .ok()
            .and_then(|axis| by_source.get_mut(axis))
        else {
            return visible_order();
        };
        if slot.is_some() {
            return visible_order();
        }
        *slot = Some(name.to_string());
    }
    by_source.into_iter().flatten().collect()
}

/// Resolve OutDb bands in `input` and return a new raster StructArray with
/// `data` populated.
///
/// Three passes:
///
/// 1. **Plan.** Walk every raster/band. An OutDb band is first looked up
///    in `cache` by a digest of `(chunk, codecs, data_type)`; a hit needs
///    no load. A miss is assigned to a codec group — one group per
///    [`ChunkCodec`] its `codecs` resolve to (a batch can mix
///    `sedona.gdal`, `sedona.zarr`, standard codecs and extension codecs),
///    each distinct `codecs` resolved through `lookup` once per call —
///    unless an identical request (same key, source shape and view) is
///    already planned, in which case it shares that slot.
/// 2. **Load.** Issue one [`load`] per group carrying every request for
///    that codec, so a chunk that several bands name is fetched once.
///    Groups are awaited in turn. Whole-source results are then stored in
///    `cache`, and the output is built from the cached buffer so the two
///    share one allocation.
/// 3. **Build.** Walk the rasters again and assemble the output: InDb
///    bands are derived as-is (zero-copy, view preserved); OutDb bands
///    take the loaded bytes with the layout the loader reported; cached
///    bands take the cached whole-source bytes under their own view.
///
/// Peak memory is unchanged from a per-band dispatch: the output column
/// holds every loaded buffer at once either way.
async fn ensure_loaded<F>(
    input_array: &ArrayRef,
    mut lookup: F,
    io: &ChunkIo,
    cache: &dyn RasterChunkCache,
) -> Result<ArrayRef>
where
    F: FnMut(&str) -> Result<Arc<dyn ChunkCodec>>,
{
    let input_struct = input_array
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| {
            sedona_internal_datafusion_err!(
                "RS_EnsureLoaded: expected StructArray input, got {:?}",
                input_array.data_type()
            )
        })?;

    let rasters = RasterStructArray::try_new(input_struct)?;

    // ---- Pass 1: plan -------------------------------------------------
    let mut bands_by_raster: Vec<Option<Vec<BandBytes>>> = Vec::with_capacity(rasters.len());
    let mut groups: Vec<CodecGroup> = Vec::new();
    // Each distinct `codecs` is resolved through the registry once per
    // call, and groups are keyed on the *resolved codec*: two codec lists
    // that resolve to the same implementation share one `load()`.
    let mut codec_by_codecs: HashMap<String, Arc<dyn ChunkCodec>> = HashMap::new();
    let mut group_by_codec: HashMap<usize, usize> = HashMap::new();
    // Requests already planned in this batch, by cache key. A later band
    // naming the same bytes shares the first's slot instead of asking the
    // loader twice — but only when its source shape and view agree: a
    // loader may resolve a view, so two views over one chunk are not one
    // request.
    let mut planned: HashMap<ChunkKey, (usize, usize)> = HashMap::new();

    for raster_idx in 0..rasters.len() {
        if rasters.is_null(raster_idx) {
            bands_by_raster.push(None);
            continue;
        }

        let raster = rasters.get(raster_idx).map_err(|e| {
            sedona_internal_datafusion_err!(
                "RS_EnsureLoaded: bad input raster row {raster_idx}: {e}"
            )
        })?;

        let mut bands = Vec::with_capacity(raster.num_bands());
        for band_idx in 0..raster.num_bands() {
            let band = raster.band(band_idx).map_err(|e| {
                sedona_internal_datafusion_err!(
                    "RS_EnsureLoaded: bad input band ({raster_idx},{band_idx}): {e}"
                )
            })?;
            if band.is_indb() {
                bands.push(BandBytes::InDb);
                continue;
            }

            // Standard codecs and a fill value but no chunk: a chunk its
            // writer left out because it holds only fill (an empty inner
            // chunk of a Zarr shard). A container codec always needs its
            // chunk, and without a fill value there is nothing to fill
            // with; both fall through to the "no chunk" error below.
            let left_out = match (band.chunk(), band.codecs(), band.fill_value()) {
                (None, Some(codecs), Some(_)) => {
                    let codec = match codec_by_codecs.get(codecs) {
                        Some(codec) => Arc::clone(codec),
                        None => {
                            let codec = lookup(codecs)?;
                            codec_by_codecs.insert(codecs.to_string(), Arc::clone(&codec));
                            codec
                        }
                    };
                    codec.name() == StandardCodecs.name()
                }
                _ => false,
            };
            if left_out {
                let source_shape = band.raw_source_shape().to_vec();
                let bytes = fill_buffer(&source_shape, band.data_type(), band.fill_value())
                    .map_err(|e| {
                        exec_datafusion_err!("RS_EnsureLoaded: band ({raster_idx},{band_idx}) {e}")
                    })?;
                bands.push(BandBytes::Cached(CachedChunk {
                    bytes,
                    source_shape,
                    dim_names: source_order_dim_names(&band.dim_names(), band.view()),
                }));
                continue;
            }

            let (chunk, codecs) = loadable_chunk(band.as_ref()).map_err(|e| {
                exec_datafusion_err!("RS_EnsureLoaded: band ({raster_idx},{band_idx}) {e}")
            })?;
            let key = ChunkKey::for_chunk(
                &chunk.as_ref(),
                &codecs,
                band.data_type(),
                band.fill_value(),
            );
            let dim_names = source_order_dim_names(&band.dim_names(), band.view());
            if let Some(cached) = key.as_ref().and_then(|key| cache.get(key)) {
                // A stale entry whose layout no longer matches the band's
                // metadata is treated as a miss rather than trusted.
                if cached.source_shape == band.raw_source_shape() && cached.dim_names == dim_names {
                    bands.push(BandBytes::Cached(cached));
                    continue;
                }
            }
            if let Some(&(group, pos)) = key.as_ref().and_then(|key| planned.get(key)) {
                let first = &groups[group].requests[pos];
                if first.source_shape == band.raw_source_shape()
                    && first.dim_names == dim_names
                    && &first.view == band.view()
                {
                    bands.push(BandBytes::OutDb { group, pos });
                    continue;
                }
            }

            let codec = match codec_by_codecs.get(&codecs) {
                Some(codec) => Arc::clone(codec),
                None => {
                    let codec = lookup(&codecs)?;
                    codec_by_codecs.insert(codecs.clone(), Arc::clone(&codec));
                    codec
                }
            };
            let codec_id = Arc::as_ptr(&codec) as *const () as usize;
            let group = *group_by_codec.entry(codec_id).or_insert_with(|| {
                groups.push(CodecGroup {
                    codec,
                    requests: Vec::new(),
                });
                groups.len() - 1
            });
            let requests = &mut groups[group].requests;
            let pos = requests.len();
            if let Some(key) = key {
                planned.entry(key).or_insert((group, pos));
            }
            bands.push(BandBytes::OutDb { group, pos });
            requests.push(LoadRequestPlan {
                key,
                chunk,
                codecs,
                fill_value: band.fill_value().map(<[u8]>::to_vec),
                dim_names,
                // Raw source extent plus the band's view: a codec may honour
                // the view and return only the visible region, or ignore it
                // and return the full source. Its `RasterLoadResult` says
                // which, and pass 3 builds the output band from that.
                source_shape: band.raw_source_shape().to_vec(),
                view: band.view().clone(),
                data_type: band.data_type(),
            });
        }
        bands_by_raster.push(Some(bands));
    }

    // ---- Pass 2: load, one call per codec ------------------------------
    let mut group_results: Vec<Vec<RasterLoadResult>> = Vec::with_capacity(groups.len());
    for group in &groups {
        // `ChunkLoadRequest` borrows; keep the borrowed `&str` dim names
        // alive alongside the requests for the duration of the call.
        let dim_name_refs: Vec<Vec<&str>> = group
            .requests
            .iter()
            .map(|plan| plan.dim_names.iter().map(String::as_str).collect())
            .collect();
        let requests: Vec<ChunkLoadRequest<'_>> = group
            .requests
            .iter()
            .zip(&dim_name_refs)
            .map(|(plan, dim_names)| ChunkLoadRequest {
                chunk: plan.chunk.as_ref(),
                codecs: &plan.codecs,
                dim_names,
                source_shape: &plan.source_shape,
                view: &plan.view,
                data_type: plan.data_type,
                fill_value: plan.fill_value.as_deref(),
            })
            .collect();
        let request_refs: Vec<(&dyn ChunkCodec, &ChunkLoadRequest<'_>)> = requests
            .iter()
            .map(|req| (group.codec.as_ref(), req))
            .collect();

        // `load` returns one result per request, in request order.
        let results = load(io, &request_refs).await.map_err(|e| {
            exec_datafusion_err!(
                "RS_EnsureLoaded: codec '{}' failed loading {} band(s): {e}",
                group.codec.name(),
                request_refs.len()
            )
        })?;
        let results = cache_results(cache, &group.requests, results);
        group_results.push(results);
    }

    // ---- Pass 3: build ------------------------------------------------
    let mut builder = RasterBuilder::new(rasters.len());
    for (raster_idx, bands) in bands_by_raster.iter().enumerate() {
        let Some(bands) = bands else {
            builder.append_null().map_err(|e| {
                sedona_internal_datafusion_err!("RS_EnsureLoaded: append_null failed: {e}")
            })?;
            continue;
        };

        let raster = rasters.get(raster_idx).map_err(|e| {
            sedona_internal_datafusion_err!(
                "RS_EnsureLoaded: bad input raster row {raster_idx}: {e}"
            )
        })?;
        builder
            .start_raster_from(&raster, RasterOverrides::default())
            .map_err(|e| {
                sedona_internal_datafusion_err!(
                    "RS_EnsureLoaded: start_raster_from failed at row {raster_idx}: {e}"
                )
            })?;

        for (band_idx, bytes) in bands.iter().enumerate() {
            let band = raster.band(band_idx).map_err(|e| {
                sedona_internal_datafusion_err!(
                    "RS_EnsureLoaded: bad input band ({raster_idx},{band_idx}): {e}"
                )
            })?;
            match bytes {
                BandBytes::InDb => {
                    band.copy_into(&mut builder, BandOverrides::default())
                        .map_err(|e| {
                            sedona_internal_datafusion_err!(
                                "RS_EnsureLoaded: InDb passthrough failed at \
                                 ({raster_idx},{band_idx}): {e}"
                            )
                        })?;
                }
                BandBytes::Cached(chunk) => {
                    // Whole-source bytes shared with the cache (and with
                    // every other batch that hit), laid out in
                    // `chunk.source_shape`; the band's own view stays.
                    if expected_bytes(&chunk.source_shape, band.data_type())
                        != Some(chunk.bytes.len())
                    {
                        return sedona_internal_err!(
                            "RS_EnsureLoaded: cached entry for band ({raster_idx},{band_idx}) \
                             holds {} bytes for shape {:?}",
                            chunk.bytes.len(),
                            chunk.source_shape
                        );
                    }
                    band.copy_into(
                        &mut builder,
                        BandOverrides {
                            source_shape: Some(&chunk.source_shape),
                            data: Override::Set(&chunk.bytes),
                            ..Default::default()
                        },
                    )
                    .map_err(|e| {
                        sedona_internal_datafusion_err!(
                            "RS_EnsureLoaded: cached derive failed at \
                             ({raster_idx},{band_idx}): {e}"
                        )
                    })?;
                }
                BandBytes::OutDb { group, pos } => {
                    let result = &group_results[*group][*pos];
                    // `result.source_shape` + `result.view` describe the bytes
                    // the loader actually produced (full source with the
                    // band's view echoed, or the visible region under an
                    // identity view), so the output band carries exactly that
                    // pair. Validate the byte count against it so an
                    // under-sized loader output surfaces here, not as garbage
                    // bytes downstream.
                    let expected_bytes = result
                        .source_shape
                        .iter()
                        .try_fold(1i64, |acc, &d| acc.checked_mul(d))
                        .and_then(|elems| elems.checked_mul(band.data_type().byte_size() as i64))
                        .ok_or_else(|| {
                            sedona_internal_datafusion_err!(
                                "RS_EnsureLoaded: band ({raster_idx},{band_idx}) byte count \
                                 overflows i64"
                            )
                        })?;
                    let got = result.bytes.len();
                    if got as i64 != expected_bytes {
                        return sedona_internal_err!(
                            "RS_EnsureLoaded: band ({raster_idx},{band_idx}) expected \
                             {expected_bytes} bytes but its codec returned {got}"
                        );
                    }
                    // Whichever layout the loader chose, it must not change
                    // what the band exposes. `finish_raster` only validates
                    // the spatial axes against the raster, so check the whole
                    // visible shape here.
                    let visible = result.view.visible_shape();
                    if visible != band.shape() {
                        return sedona_internal_err!(
                            "RS_EnsureLoaded: band ({raster_idx},{band_idx}) codec returned \
                             visible shape {visible:?}, expected {:?}",
                            band.shape()
                        );
                    }
                    // Derive the output band from the input band, swapping in
                    // the layout the loader produced and its bytes (shared
                    // zero-copy into the output `BinaryView` column).
                    let mut overrides = BandOverrides {
                        source_shape: Some(&result.source_shape),
                        view: Override::Set(&result.view),
                        data: Override::Set(&result.bytes),
                        ..Default::default()
                    };
                    // A codec that resolved the view returned part of what
                    // the chunk holds. The band is now that part, and the
                    // chunk read with its shape and view would be another.
                    if result.source_shape != band.raw_source_shape() || result.view != *band.view()
                    {
                        overrides.chunk = Override::Clear;
                        overrides.codecs = Override::Clear;
                        overrides.fill_value = Override::Clear;
                    }
                    band.copy_into(&mut builder, overrides).map_err(|e| {
                        sedona_internal_datafusion_err!(
                            "RS_EnsureLoaded: OutDb derive failed at \
                             ({raster_idx},{band_idx}): {e}"
                        )
                    })?;
                }
            }
            builder.finish_band().map_err(|e| {
                sedona_internal_datafusion_err!(
                    "RS_EnsureLoaded: finish_band failed at ({raster_idx},{band_idx}): {e}"
                )
            })?;
        }

        builder.finish_raster().map_err(|e| {
            sedona_internal_datafusion_err!(
                "RS_EnsureLoaded: finish_raster failed at row {raster_idx}: {e}"
            )
        })?;
    }

    let output_struct = builder.finish().map_err(|e| {
        sedona_internal_datafusion_err!("RS_EnsureLoaded: builder.finish failed: {e}")
    })?;
    Ok(Arc::new(output_struct) as ArrayRef)
}

/// Bytes a whole-source load of `shape` × `data_type` must produce.
fn expected_bytes(shape: &[i64], data_type: BandDataType) -> Option<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
        .and_then(|elems| elems.checked_mul(data_type.byte_size()))
}

/// Store each whole-source result in `cache` and switch it to the cached
/// buffer, so the output batch and the cache share one allocation. A
/// result whose layout differs from its request (a loader that resolved
/// the view) is not the full source and is left alone; so is one whose
/// byte count is wrong, which pass 3 then reports. All of a load's
/// results go in as one batch, so the cache takes its lock once per load.
fn cache_results(
    cache: &dyn RasterChunkCache,
    requests: &[LoadRequestPlan],
    mut results: Vec<RasterLoadResult>,
) -> Vec<RasterLoadResult> {
    let mut positions = Vec::new();
    let mut entries = Vec::new();
    for (pos, (result, plan)) in results.iter_mut().zip(requests).enumerate() {
        let whole_source = result.source_shape == plan.source_shape && result.view == plan.view;
        let sized = expected_bytes(&plan.source_shape, plan.data_type) == Some(result.bytes.len());
        let Some(key) = plan.key else {
            continue;
        };
        if !(whole_source && sized) {
            continue;
        }
        let bytes = std::mem::replace(&mut result.bytes, Buffer::from_vec(Vec::<u8>::new()));
        positions.push(pos);
        entries.push((
            key,
            CachedChunk {
                bytes,
                source_shape: result.source_shape.clone(),
                dim_names: plan.dim_names.clone(),
            },
        ));
    }
    for (pos, bytes) in positions.into_iter().zip(cache.insert_batch(entries)) {
        results[pos].bytes = bytes;
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_execution::object_store::{DefaultObjectStoreRegistry, ObjectStoreRegistry};
    use sedona_common::option::SedonaOptions;
    use sedona_raster::chunk::BandChunk;
    use sedona_raster::chunk_cache::{ChunkCacheStats, ENTRY_OVERHEAD, InMemoryChunkCache};
    use sedona_raster::view_entries::ViewEntry;
    use std::sync::Mutex;

    use arrow_array::Array;
    use arrow_buffer::Buffer;
    use async_trait::async_trait;
    use sedona_raster::array::RasterStructArray;
    use sedona_raster::builder::{RasterBuilder, StartBandArgs};
    use sedona_raster::chunk_codec::{FetchedChunk, StandardCodecs};
    use sedona_raster::fetch_limits::FetchLimits;
    use sedona_raster::raster_loader::{RasterLoadResult, RasterLoaderRegistry};
    use sedona_raster::traits::RasterRef;
    use sedona_schema::raster::BandDataType;

    /// `(uri, source_shape, data_type, dim_names)` of one recorded request.
    type SeenRequest = (String, Vec<i64>, BandDataType, Vec<String>);

    /// Records load requests and returns a deterministic byte pattern.
    #[derive(Debug, Default)]
    struct RecordingLoader {
        seen: Mutex<Vec<SeenRequest>>,
    }

    #[async_trait]
    impl ChunkCodec for RecordingLoader {
        fn name(&self) -> &str {
            "recording"
        }
        async fn decode(
            &self,
            req: &ChunkLoadRequest<'_>,
            _chunk: FetchedChunk,
        ) -> Result<RasterLoadResult, arrow_schema::ArrowError> {
            self.seen.lock().unwrap().push((
                req.chunk.uri.unwrap().to_string(),
                req.source_shape.to_vec(),
                req.data_type,
                req.dim_names.iter().map(|s| s.to_string()).collect(),
            ));
            let elements: i64 = req.source_shape.iter().copied().product();
            let len = elements as usize * req.data_type.byte_size();
            // Fill with a recognisable pattern: byte i = (i % 251) as u8.
            let bytes: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            Ok(unresolved(Buffer::from_vec(bytes), req))
        }
    }

    /// Build a 1-row raster with one OutDb band ready for the loader to
    /// materialise.
    fn build_outdb_input(uri: &str, codec: &str, source_shape: &[i64]) -> StructArray {
        let codecs = format!(r#"["{codec}"]"#);
        let mut b = RasterBuilder::new(1);
        b.start_raster_nd(
            &[0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
            &["y", "x"],
            source_shape,
            None,
        )
        .unwrap();
        b.start_band(StartBandArgs {
            name: Some("band0"),
            chunk: Some(BandChunk::whole_object(uri)),
            codecs: Some(&codecs),
            ..StartBandArgs::new(&["y", "x"], source_shape, BandDataType::UInt8)
        })
        .unwrap();
        // OutDb bands write empty data.
        b.band_data_writer().append_value([0u8; 0]);
        b.finish_band().unwrap();
        b.finish_raster().unwrap();
        b.finish().unwrap()
    }

    #[tokio::test]
    async fn ensure_loaded_fills_a_band_whose_chunk_was_left_out() {
        // An empty inner chunk of a shard: codecs and a fill value, no
        // chunk. It loads as fill without calling any codec.
        let mut b = RasterBuilder::new(1);
        b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[2, 3], None)
            .unwrap();
        b.start_band(StartBandArgs {
            codecs: Some(r#"[{"configuration":{"endian":"little"},"name":"bytes"}]"#),
            fill_value: Some(&[9]),
            ..StartBandArgs::new(&["y", "x"], &[2, 3], BandDataType::UInt8)
        })
        .unwrap();
        b.band_data_writer().append_value([0u8; 0]);
        b.finish_band().unwrap();
        b.finish_raster().unwrap();
        let input: ArrayRef = Arc::new(b.finish().unwrap());

        let out = ensure_loaded(
            &input,
            |_| Ok(Arc::new(StandardCodecs) as Arc<dyn ChunkCodec>),
            &test_io(),
            &NoChunkCache,
        )
        .await
        .unwrap();
        assert_eq!(band_bytes_and_ptr(&out, 0).0, vec![9u8; 6]);
    }

    #[tokio::test]
    async fn ensure_loaded_fills_a_missing_object_with_each_rows_own_fill_value() {
        // Rows naming one missing object load once each when their fill
        // values differ, both within a batch and from the cache.
        let uri = "file:///sedona-db-no-such-store.zarr/c/0/0";
        let input = |fills: &[u8]| -> ArrayRef {
            let mut b = RasterBuilder::new(fills.len());
            for fill in fills {
                b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[2, 3], None)
                    .unwrap();
                b.start_band(StartBandArgs {
                    chunk: Some(BandChunk::whole_object(uri)),
                    codecs: Some(r#"[{"configuration":{"endian":"little"},"name":"bytes"}]"#),
                    fill_value: Some(&[*fill]),
                    ..StartBandArgs::new(&["y", "x"], &[2, 3], BandDataType::UInt8)
                })
                .unwrap();
                b.band_data_writer().append_value([0u8; 0]);
                b.finish_band().unwrap();
                b.finish_raster().unwrap();
            }
            Arc::new(b.finish().unwrap())
        };
        let io = ChunkIo::new(
            Arc::new(DefaultObjectStoreRegistry::new()),
            FetchLimits::default(),
        );
        let cache = InMemoryChunkCache::new(1 << 20);
        for fills in [&[7u8, 9][..], &[9, 5]] {
            let out = ensure_loaded(
                &input(fills),
                |_| Ok(Arc::new(StandardCodecs) as Arc<dyn ChunkCodec>),
                &io,
                &cache,
            )
            .await
            .unwrap();
            for (row, fill) in fills.iter().enumerate() {
                assert_eq!(band_bytes_and_ptr(&out, row).0, vec![*fill; 6]);
            }
        }
    }

    #[tokio::test]
    async fn ensure_loaded_errors_on_a_missing_chunk_it_cannot_fill() {
        // A container codec always needs its chunk, and standard codecs
        // without a fill value have nothing to fill with.
        for (codecs, fill_value) in [
            (
                r#"[{"configuration":{"band":1},"name":"sedona.gdal"}]"#,
                Some(&[9u8][..]),
            ),
            (
                r#"[{"configuration":{"endian":"little"},"name":"bytes"}]"#,
                None,
            ),
        ] {
            let mut b = RasterBuilder::new(1);
            b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[2, 3], None)
                .unwrap();
            b.start_band(StartBandArgs {
                codecs: Some(codecs),
                fill_value,
                ..StartBandArgs::new(&["y", "x"], &[2, 3], BandDataType::UInt8)
            })
            .unwrap();
            b.band_data_writer().append_value([0u8; 0]);
            b.finish_band().unwrap();
            b.finish_raster().unwrap();
            let input: ArrayRef = Arc::new(b.finish().unwrap());

            let gdal = Arc::new(MarkerLoader::new("sedona.gdal"));
            let err = ensure_loaded(
                &input,
                |codecs| {
                    Ok(if codecs.contains("sedona.gdal") {
                        Arc::clone(&gdal) as Arc<dyn ChunkCodec>
                    } else {
                        Arc::new(StandardCodecs) as Arc<dyn ChunkCodec>
                    })
                },
                &test_io(),
                &NoChunkCache,
            )
            .await
            .unwrap_err();
            assert!(err.to_string().contains("no chunk"), "{codecs}: {err}");
        }
    }

    /// Build a 1-row raster with one InDb band — bytes are inline,
    /// `chunk`/`codecs` are null.
    fn build_indb_input(source_shape: &[i64], data: &[u8]) -> StructArray {
        let mut b = RasterBuilder::new(1);
        b.start_raster_nd(
            &[0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
            &["y", "x"],
            source_shape,
            None,
        )
        .unwrap();
        b.start_band(StartBandArgs {
            name: Some("band0"),
            ..StartBandArgs::new(&["y", "x"], source_shape, BandDataType::UInt8)
        })
        .unwrap();
        b.band_data_writer().append_value(data);
        b.finish_band().unwrap();
        b.finish_raster().unwrap();
        b.finish().unwrap()
    }

    /// A registry holding only `codec`, under its name.
    fn registry_with(codec: Arc<dyn ChunkCodec>) -> Arc<RwLock<RasterLoaderRegistry>> {
        let mut reg = RasterLoaderRegistry::new();
        reg.register_codec(codec);
        Arc::new(RwLock::new(reg))
    }

    /// What the mock codecs are handed: every chunk URI the tests name
    /// reads as an empty object, since the mocks decode from the request.
    fn test_io() -> ChunkIo {
        ChunkIo::new(any_object_stores(), FetchLimits::default())
    }

    /// Object stores that serve any path as an empty object, for every URI
    /// scheme and authority the tests use.
    fn any_object_stores() -> Arc<DefaultObjectStoreRegistry> {
        let registry = DefaultObjectStoreRegistry::new();
        let store: Arc<dyn object_store::ObjectStore> = Arc::new(EmptyObjects::default());
        for base in [
            "file://",
            "mock://a",
            "mock://b",
            "mock://c",
            "mock://mock",
            "mock://v",
            "rec://a",
            "gated://a",
            "s3://bucket",
        ] {
            let url = url::Url::parse(base).unwrap();
            registry.register_store(&url, Arc::clone(&store));
        }
        Arc::new(registry)
    }

    /// An in-memory store that creates any object it is asked for, empty.
    #[derive(Debug, Default)]
    struct EmptyObjects {
        inner: object_store::memory::InMemory,
    }

    impl std::fmt::Display for EmptyObjects {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "EmptyObjects")
        }
    }

    #[async_trait]
    impl object_store::ObjectStore for EmptyObjects {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            use object_store::ObjectStoreExt;
            if self.inner.head(location).await.is_err() {
                self.inner
                    .put(location, object_store::PutPayload::new())
                    .await?;
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    /// The whole source for `req`, under its own view.
    fn unresolved(bytes: Buffer, req: &ChunkLoadRequest<'_>) -> RasterLoadResult {
        RasterLoadResult {
            bytes,
            source_shape: req.source_shape.to_vec(),
            view: req.view.clone(),
        }
    }

    /// Regression guard: `RS_EnsureLoaded`'s declared output field must
    /// keep the `"sedona.raster"` extension metadata. If it ever reverts
    /// to a bare-`DataType` return path the output column stops being
    /// recognised as a Raster, and the analyzer rule (which wraps raster
    /// args of needs_bytes UDFs) would both fail to detect already-wrapped
    /// args and break downstream raster kernels reading the result.
    #[test]
    fn return_field_preserves_raster_extension() {
        use datafusion_expr::ReturnFieldArgs;
        use sedona_schema::datatypes::SedonaType;

        let raster_field = SedonaType::Raster.to_storage_field("rast", true).unwrap();
        let arg_fields = [Arc::new(raster_field)];
        let args = ReturnFieldArgs {
            arg_fields: &arg_fields,
            scalar_arguments: &[None],
        };

        let out = RsEnsureLoaded::new().return_field_from_args(args).unwrap();

        // The output must round-trip back to SedonaType::Raster — proving
        // the extension type survived, not just the raw Struct DataType.
        assert!(
            matches!(SedonaType::from_storage_field(&out), Ok(SedonaType::Raster)),
            "output field lost its raster extension: {out:?}"
        );
    }

    #[test]
    fn return_field_rejects_non_raster_arg() {
        use arrow_schema::{DataType, Field};
        use datafusion_expr::ReturnFieldArgs;

        let arg_fields = [Arc::new(Field::new("n", DataType::Int32, true))];
        let args = ReturnFieldArgs {
            arg_fields: &arg_fields,
            scalar_arguments: &[None],
        };
        let err = RsEnsureLoaded::new()
            .return_field_from_args(args)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Raster"), "{err}");
    }

    #[tokio::test]
    async fn ensure_loaded_populates_outdb_band_data() {
        let input_struct = build_outdb_input("file:///tmp/foo.tif", "mock", &[2, 3]);
        let input: ArrayRef = Arc::new(input_struct);

        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let loader_dyn: Arc<dyn ChunkCodec> = loader.clone();
        let reg: Arc<dyn ChunkCodec> = loader_dyn;

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let out_rasters = RasterStructArray::try_new(out_struct).unwrap();
        assert_eq!(out_rasters.len(), 1);
        let r = out_rasters.get(0).unwrap();
        let band = r.band(0).unwrap();
        // Loader filled 6 bytes (2 × 3 × UInt8) with the (i % 251) pattern.
        assert_eq!(
            band.nd_buffer().unwrap().as_contiguous().unwrap(),
            &[0, 1, 2, 3, 4, 5]
        );
        // chunk / codecs are preserved as provenance.
        assert_eq!(
            band.chunk(),
            Some(BandChunk::whole_object("file:///tmp/foo.tif"))
        );
        assert_eq!(band.codecs(), Some(r#"["mock"]"#));

        // Loader saw one request.
        let seen = loader.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].0, "file:///tmp/foo.tif");
        assert_eq!(seen[0].1, vec![2, 3]);
        assert_eq!(seen[0].2, BandDataType::UInt8);
    }

    #[tokio::test]
    async fn ensure_loaded_passes_through_indb_bands_without_calling_loader() {
        let pixels: Vec<u8> = (10..16).collect(); // 6 bytes
        let input_struct = build_indb_input(&[2, 3], &pixels);
        let input: ArrayRef = Arc::new(input_struct);

        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let loader_dyn: Arc<dyn ChunkCodec> = loader.clone();
        let reg: Arc<dyn ChunkCodec> = loader_dyn;

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let out_rasters = RasterStructArray::try_new(out_struct).unwrap();
        let r = out_rasters.get(0).unwrap();
        let band = r.band(0).unwrap();
        assert_eq!(band.nd_buffer().unwrap().as_contiguous().unwrap(), &pixels);

        // Loader was never called.
        assert!(loader.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn ensure_loaded_indb_passthrough_is_zero_copy() {
        // 32 bytes (> the 12-byte inline threshold) so the band data is
        // block-backed and eligible for buffer sharing rather than a copy.
        let pixels: Vec<u8> = (0..32).collect();
        let input_struct = build_indb_input(&[4, 8], &pixels);

        // Pointer to the input band's backing bytes, captured before the input
        // is moved into the call (the backing Buffer is refcounted, so the move
        // doesn't reallocate).
        let in_ptr = {
            let in_rasters = RasterStructArray::try_new(&input_struct).unwrap();
            let r = in_rasters.get(0).unwrap();
            let band = r.band(0).unwrap();
            let ndb = band.nd_buffer().unwrap();
            ndb.as_contiguous().unwrap().as_ptr()
        };

        let input: ArrayRef = Arc::new(input_struct);
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let loader_dyn: Arc<dyn ChunkCodec> = loader.clone();
        let reg: Arc<dyn ChunkCodec> = loader_dyn;

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let out_rasters = RasterStructArray::try_new(out_struct).unwrap();
        let r = out_rasters.get(0).unwrap();
        let band = r.band(0).unwrap();
        let out_bytes = band.nd_buffer().unwrap().as_contiguous().unwrap();

        assert_eq!(out_bytes, pixels.as_slice());
        assert_eq!(
            out_bytes.as_ptr(),
            in_ptr,
            "InDb passthrough must share the source buffer (zero-copy), not re-copy"
        );
        assert!(loader.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn ensure_loaded_outdb_append_is_zero_copy() {
        // A loader that hands back a stable, pre-allocated buffer; the output
        // band must reference that same allocation rather than copy it.
        #[derive(Debug)]
        struct StableBufferLoader {
            buffer: Buffer,
        }
        #[async_trait]
        impl ChunkCodec for StableBufferLoader {
            fn name(&self) -> &str {
                "stable"
            }
            async fn decode(
                &self,
                req: &ChunkLoadRequest<'_>,
                _chunk: FetchedChunk,
            ) -> Result<RasterLoadResult, arrow_schema::ArrowError> {
                Ok(unresolved(self.buffer.clone(), req))
            }
        }

        // 32 bytes (> inline threshold) so the loaded buffer is shared.
        let bytes: Vec<u8> = (0..32).collect();
        let buffer = Buffer::from_vec(bytes.clone());
        let loaded_ptr = buffer.as_ptr();

        let input_struct = build_outdb_input("file:///tmp/foo.tif", "mock", &[4, 8]);
        let input: ArrayRef = Arc::new(input_struct);
        let loader_dyn: Arc<dyn ChunkCodec> = Arc::new(StableBufferLoader { buffer });
        let reg: Arc<dyn ChunkCodec> = loader_dyn;

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let out_rasters = RasterStructArray::try_new(out_struct).unwrap();
        let r = out_rasters.get(0).unwrap();
        let band = r.band(0).unwrap();
        let out_bytes = band.nd_buffer().unwrap().as_contiguous().unwrap();

        assert_eq!(out_bytes, bytes.as_slice());
        assert_eq!(
            out_bytes.as_ptr(),
            loaded_ptr,
            "OutDb append must share the loader's buffer (zero-copy), not re-copy"
        );
    }

    #[tokio::test]
    async fn ensure_loaded_sends_unregistered_codecs_to_the_standard_codecs() {
        let input_struct = build_outdb_input("s3://bucket/foo.zarr", "zarr", &[2, 3]);
        let input: ArrayRef = Arc::new(input_struct);
        let reg = Arc::new(RwLock::new(RasterLoaderRegistry::new()));

        let err = ensure_loaded(
            &input,
            |codecs| lookup_codec(&reg, codecs),
            &test_io(),
            &NoChunkCache,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains(&format!("codec '{}'", StandardCodecs.name())),
            "{err}"
        );
    }

    #[tokio::test]
    async fn ensure_loaded_errors_on_undersized_loader_output() {
        let input_struct = build_outdb_input("file:///tmp/foo.tif", "mock", &[2, 3]);
        let input: ArrayRef = Arc::new(input_struct);

        #[derive(Debug, Default)]
        struct ShortLoader;

        #[async_trait]
        impl ChunkCodec for ShortLoader {
            fn name(&self) -> &str {
                "short"
            }
            async fn decode(
                &self,
                req: &ChunkLoadRequest<'_>,
                _chunk: FetchedChunk,
            ) -> Result<RasterLoadResult, arrow_schema::ArrowError> {
                // Return one too few bytes (5 instead of 6).
                Ok(unresolved(Buffer::from_vec(vec![0u8; 5]), req))
            }
        }

        let loader_dyn: Arc<dyn ChunkCodec> = Arc::new(ShortLoader);
        let reg: Arc<dyn ChunkCodec> = loader_dyn;

        let err = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("expected") && msg.contains("codec returned"),
            "expected diagnostic about expected vs actual loader bytes, got: {msg}"
        );
    }

    /// `[4, 8]` source (32 bytes, so block-backed rather than inline) with
    /// the view selecting only source row 1, so the band's visible shape is
    /// `[1, 8]` and the raster's spatial shape matches it.
    fn row1_view() -> ViewEntries {
        ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 1,
                step: 1,
                steps: 1,
            },
            ViewEntry {
                source_axis: 1,
                start: 0,
                step: 1,
                steps: 8,
            },
        ])
    }

    /// One-row raster whose single `[4, 8]` UInt8 band carries [`row1_view`].
    /// `data` is `Some` for an InDb band, `None` for an OutDb one.
    fn build_viewed_input(data: Option<&[u8]>) -> ArrayRef {
        let view = row1_view();
        let mut b = RasterBuilder::new(1);
        b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[1, 8], None)
            .unwrap();
        b.start_band(StartBandArgs {
            name: Some("band0"),
            view: Some(&view),
            chunk: data
                .is_none()
                .then(|| BandChunk::whole_object("file:///tmp/foo.tif")),
            codecs: data.is_none().then_some(r#"["mock"]"#),
            ..StartBandArgs::new(&["y", "x"], &[4, 8], BandDataType::UInt8)
        })
        .unwrap();
        b.band_data_writer().append_value(data.unwrap_or(&[]));
        b.finish_band().unwrap();
        b.finish_raster().unwrap();
        Arc::new(b.finish().unwrap())
    }

    #[tokio::test]
    async fn ensure_loaded_keeps_view_when_loader_returns_full_source() {
        // The loader ignores the view and returns the whole `[2, 3]` source
        // (`RasterLoadResult::unresolved` echoes the request's view). The
        // output band must keep the band's view over the full bytes.
        let input = build_viewed_input(None);
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let out_rasters = RasterStructArray::try_new(out_struct).unwrap();
        let r = out_rasters.get(0).unwrap();
        let band = r.band(0).unwrap();
        assert_eq!(band.shape(), &[1, 8]);
        assert_eq!(band.raw_source_shape(), &[4, 8]);
        assert_eq!(band.view(), &row1_view());
        assert!(band.is_indb());
        // The chunk still describes the band.
        assert_eq!(band.chunk().unwrap().uri, Some("file:///tmp/foo.tif"));
        // Full source bytes were kept; the view selects row 1 of them.
        let full: Vec<u8> = (0..32).collect();
        assert_eq!(band.nd_buffer().unwrap().buffer, full.as_slice());
        assert_eq!(
            band.nd_buffer().unwrap().as_contiguous().unwrap(),
            &full[8..16]
        );
        // The loader was asked for the raw source under the band's view.
        let seen = loader.seen.lock().unwrap();
        assert_eq!(seen[0].1, vec![4, 8]);
    }

    #[tokio::test]
    async fn ensure_loaded_accepts_loader_resolved_view() {
        // A loader that honours the view returns only the visible region with
        // an identity view over it; the output band is then a plain `[1, 3]`.
        #[derive(Debug)]
        struct ResolvingLoader;
        #[async_trait]
        impl ChunkCodec for ResolvingLoader {
            fn name(&self) -> &str {
                "resolving"
            }
            async fn decode(
                &self,
                req: &ChunkLoadRequest<'_>,
                _chunk: FetchedChunk,
            ) -> Result<RasterLoadResult, arrow_schema::ArrowError> {
                let visible = req.view.visible_shape();
                Ok(RasterLoadResult {
                    bytes: Buffer::from_vec((100u8..108).collect()),
                    view: ViewEntries::identity_for_shape(&visible),
                    source_shape: visible,
                })
            }
        }

        let input = build_viewed_input(None);
        let reg: Arc<dyn ChunkCodec> = Arc::new(ResolvingLoader);
        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let out_rasters = RasterStructArray::try_new(out_struct).unwrap();
        let r = out_rasters.get(0).unwrap();
        let band = r.band(0).unwrap();
        assert_eq!(band.shape(), &[1, 8]);
        assert_eq!(band.raw_source_shape(), &[1, 8]);
        assert!(band.view().is_identity(&[1, 8]));
        assert_eq!(
            band.nd_buffer().unwrap().as_contiguous().unwrap(),
            &(100u8..108).collect::<Vec<u8>>()[..]
        );
        // The chunk under the new shape and view would be other pixels.
        assert!(band.chunk().is_none());
        assert!(band.codecs().is_none());

        // The same when the resolved view covers the source in another
        // order, which leaves the shape as it was.
        let reversed = ViewEntries::new(vec![ViewEntry {
            source_axis: 0,
            start: 7,
            step: -1,
            steps: 8,
        }]);
        let mut b = RasterBuilder::new(1);
        b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["x"], &[8], None)
            .unwrap();
        b.start_band(StartBandArgs {
            view: Some(&reversed),
            chunk: Some(BandChunk::whole_object("file:///tmp/foo.tif")),
            codecs: Some(r#"["mock"]"#),
            ..StartBandArgs::new(&["x"], &[8], BandDataType::UInt8)
        })
        .unwrap();
        b.band_data_writer().append_value([]);
        b.finish_band().unwrap();
        b.finish_raster().unwrap();
        let input: ArrayRef = Arc::new(b.finish().unwrap());
        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();
        let out_rasters =
            RasterStructArray::try_new(out.as_any().downcast_ref::<StructArray>().unwrap())
                .unwrap();
        let r = out_rasters.get(0).unwrap();
        let band = r.band(0).unwrap();
        assert_eq!(band.raw_source_shape(), &[8]);
        assert!(band.chunk().is_none());
    }

    #[tokio::test]
    async fn ensure_loaded_passes_through_indb_band_with_non_identity_view() {
        // 32-byte source (block-backed, so sharing is observable); the view
        // selects row 1 of the `[4, 8]` grid.
        let source: Vec<u8> = (0..32).collect();
        let input = build_viewed_input(Some(&source));
        let in_ptr = {
            let s = input.as_any().downcast_ref::<StructArray>().unwrap();
            let rs = RasterStructArray::try_new(s).unwrap();
            let r = rs.get(0).unwrap();
            let band = r.band(0).unwrap();
            band.nd_buffer().unwrap().buffer.as_ptr()
        };
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let out_rasters = RasterStructArray::try_new(out_struct).unwrap();
        let r = out_rasters.get(0).unwrap();
        let band = r.band(0).unwrap();
        assert_eq!(band.shape(), &[1, 8]);
        assert_eq!(band.raw_source_shape(), &[4, 8]);
        assert_eq!(band.view(), &row1_view());
        assert_eq!(
            band.nd_buffer().unwrap().as_contiguous().unwrap(),
            &source[8..16]
        );
        assert_eq!(
            band.nd_buffer().unwrap().buffer.as_ptr(),
            in_ptr,
            "viewed InDb passthrough must share the source buffer (zero-copy)"
        );
        assert!(loader.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn ensure_loaded_preserves_null_raster_rows() {
        // Build a 2-row input: one OutDb band, one null raster row.
        let mut b = RasterBuilder::new(2);
        b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[2, 3], None)
            .unwrap();
        b.start_band(StartBandArgs {
            name: Some("band0"),
            chunk: Some(BandChunk::whole_object("file:///tmp/foo.tif")),
            codecs: Some(r#"["mock"]"#),
            ..StartBandArgs::new(&["y", "x"], &[2, 3], BandDataType::UInt8)
        })
        .unwrap();
        b.band_data_writer().append_value([0u8; 0]);
        b.finish_band().unwrap();
        b.finish_raster().unwrap();
        b.append_null().unwrap();
        let input_struct = b.finish().unwrap();
        let input: ArrayRef = Arc::new(input_struct);

        let loader_dyn: Arc<dyn ChunkCodec> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader_dyn;

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        assert_eq!(out.len(), 2);
        assert!(!out.is_null(0));
        assert!(out.is_null(1));
    }

    /// Records each `load` call's request URIs and fills every returned
    /// buffer with a marker byte parsed from the URI's `#<n>` suffix, so a
    /// test can verify both bundling (one call carrying every request) and
    /// that results are scattered back to the right band.
    #[derive(Debug)]
    struct MarkerLoader {
        name: String,
        /// The chunk URI of each band decoded, in decode order.
        calls: Mutex<Vec<String>>,
    }

    impl MarkerLoader {
        fn new(name: &str) -> Self {
            Self {
                name: name.to_string(),
                calls: Mutex::default(),
            }
        }

        fn marker(uri: &str) -> u8 {
            uri.rsplit('/').next().unwrap().parse().unwrap()
        }
    }

    #[async_trait]
    impl ChunkCodec for MarkerLoader {
        fn name(&self) -> &str {
            &self.name
        }
        async fn decode(
            &self,
            req: &ChunkLoadRequest<'_>,
            _chunk: FetchedChunk,
        ) -> Result<RasterLoadResult, arrow_schema::ArrowError> {
            self.calls
                .lock()
                .unwrap()
                .push(req.chunk.uri.unwrap().to_string());
            let elements: i64 = req.source_shape.iter().product();
            let len = elements as usize * req.data_type.byte_size();
            Ok(unresolved(
                Buffer::from_vec(vec![Self::marker(req.chunk.uri.unwrap()); len]),
                req,
            ))
        }
    }

    enum BandSpec {
        InDb(Vec<u8>),
        OutDb { uri: String, format: String },
    }

    fn outdb(format: &str, marker: u8) -> BandSpec {
        BandSpec::OutDb {
            uri: format!("mock://{format}/{marker}"),
            format: format.to_string(),
        }
    }

    /// Build an N-row input of `[2, 3]` UInt8 bands; a `None` row is a null
    /// raster.
    fn build_rows(rows: &[Option<Vec<BandSpec>>]) -> ArrayRef {
        let mut b = RasterBuilder::new(rows.len());
        for row in rows {
            let Some(bands) = row else {
                b.append_null().unwrap();
                continue;
            };
            b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[2, 3], None)
                .unwrap();
            for (i, spec) in bands.iter().enumerate() {
                let name = format!("band{i}");
                let base = StartBandArgs::new(&["y", "x"], &[2, 3], BandDataType::UInt8);
                match spec {
                    BandSpec::InDb(pixels) => {
                        b.start_band(StartBandArgs {
                            name: Some(&name),
                            ..base
                        })
                        .unwrap();
                        b.band_data_writer().append_value(pixels);
                    }
                    BandSpec::OutDb { uri, format } => {
                        let codecs = format!(r#"["{format}"]"#);
                        b.start_band(StartBandArgs {
                            name: Some(&name),
                            chunk: Some(BandChunk::whole_object(uri)),
                            codecs: Some(&codecs),
                            ..base
                        })
                        .unwrap();
                        b.band_data_writer().append_value([0u8; 0]);
                    }
                }
                b.finish_band().unwrap();
            }
            b.finish_raster().unwrap();
        }
        Arc::new(b.finish().unwrap())
    }

    fn band_bytes(out: &ArrayRef, raster_idx: usize, band_idx: usize) -> Vec<u8> {
        let s = out.as_any().downcast_ref::<StructArray>().unwrap();
        let rasters = RasterStructArray::try_new(s).unwrap();
        let r = rasters.get(raster_idx).unwrap();
        let band = r.band(band_idx).unwrap();
        band.nd_buffer().unwrap().as_contiguous().unwrap().to_vec()
    }

    #[tokio::test]
    async fn ensure_loaded_decodes_every_band_of_the_batch_once() {
        // 3 rows × 2 OutDb bands of one format → exactly one load() carrying
        // all 6 requests in (row, band) order.
        let input = build_rows(&[
            Some(vec![outdb("mock", 1), outdb("mock", 2)]),
            Some(vec![outdb("mock", 3), outdb("mock", 4)]),
            Some(vec![outdb("mock", 5), outdb("mock", 6)]),
        ]);
        let loader = Arc::new(MarkerLoader::new("marker"));
        let reg: Arc<dyn ChunkCodec> = loader.clone();

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        let mut calls = loader.calls.lock().unwrap().clone();
        calls.sort();
        assert_eq!(
            calls,
            (1..=6)
                .map(|m| format!("mock://mock/{m}"))
                .collect::<Vec<_>>(),
            "every band is decoded once"
        );
        for (r, b, m) in [
            (0, 0, 1u8),
            (0, 1, 2),
            (1, 0, 3),
            (1, 1, 4),
            (2, 0, 5),
            (2, 1, 6),
        ] {
            assert_eq!(band_bytes(&out, r, b), vec![m; 6], "raster {r} band {b}");
        }
    }

    #[tokio::test]
    async fn ensure_loaded_groups_by_loader_and_scatters_results_in_order() {
        // Two loaders, three formats, interleaved across rows and bands, plus
        // a null row. Each loader is called exactly once, each format is
        // resolved through the registry exactly once, and every band gets
        // its own loader's bytes back.
        // `alpha` claims two formats: both must land in its single call.
        let input = build_rows(&[
            Some(vec![outdb("a", 1), outdb("b", 2)]),
            None,
            Some(vec![outdb("b", 3), outdb("a", 4)]),
            Some(vec![outdb("c", 5)]),
        ]);
        // `alpha` decodes codecs "a" and "c", `beta` codec "b".
        let alpha = Arc::new(MarkerLoader::new("alpha"));
        let beta = Arc::new(MarkerLoader::new("beta"));
        let mut lookups = 0usize;
        let out = ensure_loaded(
            &input,
            |codecs| {
                lookups += 1;
                let codec: Arc<dyn ChunkCodec> = if codecs.contains(r#""b""#) {
                    beta.clone()
                } else {
                    alpha.clone()
                };
                Ok(codec)
            },
            &test_io(),
            &NoChunkCache,
        )
        .await
        .unwrap();

        assert_eq!(lookups, 3, "each distinct format resolves once per call");
        let sorted = |codec: &MarkerLoader| {
            let mut calls = codec.calls.lock().unwrap().clone();
            calls.sort();
            calls
        };
        assert_eq!(sorted(&alpha), ["mock://a/1", "mock://a/4", "mock://c/5"]);
        assert_eq!(sorted(&beta), ["mock://b/2", "mock://b/3"]);
        assert!(out.is_null(1));
        for (r, b, m) in [(0, 0, 1u8), (0, 1, 2), (2, 0, 3), (2, 1, 4), (3, 0, 5)] {
            assert_eq!(band_bytes(&out, r, b), vec![m; 6], "raster {r} band {b}");
        }
    }

    #[tokio::test]
    async fn ensure_loaded_mixes_indb_and_outdb_bands_within_a_raster() {
        let pixels: Vec<u8> = (10..16).collect();
        let input = build_rows(&[Some(vec![
            BandSpec::InDb(pixels.clone()),
            outdb("mock", 9),
            BandSpec::InDb(pixels.clone()),
        ])]);
        let loader = Arc::new(MarkerLoader::new("marker"));
        let reg: Arc<dyn ChunkCodec> = loader.clone();

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        assert_eq!(*loader.calls.lock().unwrap(), ["mock://mock/9"]);
        assert_eq!(band_bytes(&out, 0, 0), pixels);
        assert_eq!(band_bytes(&out, 0, 1), vec![9u8; 6]);
        assert_eq!(band_bytes(&out, 0, 2), pixels);
    }

    #[tokio::test]
    async fn ensure_loaded_names_codec_and_request_count_on_load_failure() {
        #[derive(Debug)]
        struct FailingLoader;
        #[async_trait]
        impl ChunkCodec for FailingLoader {
            fn name(&self) -> &str {
                "failing"
            }
            async fn decode(
                &self,
                _req: &ChunkLoadRequest<'_>,
                _chunk: FetchedChunk,
            ) -> Result<RasterLoadResult, arrow_schema::ArrowError> {
                Err(arrow_schema::ArrowError::ExternalError("boom".into()))
            }
        }

        let input = build_rows(&[Some(vec![outdb("mock", 1)]), Some(vec![outdb("mock", 2)])]);
        let reg: Arc<dyn ChunkCodec> = Arc::new(FailingLoader);
        let err = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("codec 'failing' failed loading 2 band(s)") && err.contains("boom"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn ensure_loaded_rejects_loader_that_changes_a_non_spatial_visible_shape() {
        // A ["t", "y", "x"] band, source [3, 1, 8], view slicing `t` to one
        // step (visible [1, 1, 8]). `finish_raster` only checks y/x, so a
        // loader that hands back the full source under an identity view would
        // silently turn the band into [3, 1, 8] without this guard.
        let view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 1,
                step: 1,
                steps: 1,
            },
            ViewEntry {
                source_axis: 1,
                start: 0,
                step: 1,
                steps: 1,
            },
            ViewEntry {
                source_axis: 2,
                start: 0,
                step: 1,
                steps: 8,
            },
        ]);
        let mut b = RasterBuilder::new(1);
        b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[1, 8], None)
            .unwrap();
        b.start_band(StartBandArgs {
            view: Some(&view),
            chunk: Some(BandChunk::whole_object("file:///tmp/cube.zarr")),
            codecs: Some(r#"["mock"]"#),
            ..StartBandArgs::new(&["t", "y", "x"], &[3, 1, 8], BandDataType::UInt8)
        })
        .unwrap();
        b.band_data_writer().append_value([0u8; 0]);
        b.finish_band().unwrap();
        b.finish_raster().unwrap();
        let input: ArrayRef = Arc::new(b.finish().unwrap());

        #[derive(Debug)]
        struct IdentityViewLoader;
        #[async_trait]
        impl ChunkCodec for IdentityViewLoader {
            fn name(&self) -> &str {
                "identity-view"
            }
            async fn decode(
                &self,
                req: &ChunkLoadRequest<'_>,
                _chunk: FetchedChunk,
            ) -> Result<RasterLoadResult, arrow_schema::ArrowError> {
                Ok(RasterLoadResult {
                    bytes: Buffer::from_vec(vec![0u8; 24]),
                    source_shape: req.source_shape.to_vec(),
                    view: ViewEntries::identity_for_shape(req.source_shape),
                })
            }
        }

        let reg: Arc<dyn ChunkCodec> = Arc::new(IdentityViewLoader);
        let err = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("visible shape [3, 1, 8], expected [1, 1, 8]"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn ensure_loaded_sends_source_order_dim_names_for_a_transposed_view() {
        // Source axes are (y=4, x=8); the view transposes them so the band's
        // visible axes are ["x", "y"] with shape [8, 4]. The request must
        // name the axes in *source* order, parallel to `source_shape`.
        let transposed = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 1,
                start: 0,
                step: 1,
                steps: 8,
            },
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 4,
            },
        ]);
        let mut b = RasterBuilder::new(1);
        b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[4, 8], None)
            .unwrap();
        b.start_band(StartBandArgs {
            view: Some(&transposed),
            chunk: Some(BandChunk::whole_object("file:///tmp/foo.tif")),
            codecs: Some(r#"["mock"]"#),
            ..StartBandArgs::new(&["x", "y"], &[4, 8], BandDataType::UInt8)
        })
        .unwrap();
        b.band_data_writer().append_value([0u8; 0]);
        b.finish_band().unwrap();
        b.finish_raster().unwrap();
        let input: ArrayRef = Arc::new(b.finish().unwrap());

        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();
        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        let seen = loader.seen.lock().unwrap();
        assert_eq!(seen[0].1, vec![4, 8]);
        assert_eq!(seen[0].3, vec!["y".to_string(), "x".to_string()]);
        drop(seen);
        // The band itself is unchanged: still transposed, still [8, 4].
        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let out_rasters = RasterStructArray::try_new(out_struct).unwrap();
        let r = out_rasters.get(0).unwrap();
        let band = r.band(0).unwrap();
        assert_eq!(band.dim_names(), vec!["x", "y"]);
        assert_eq!(band.shape(), &[8, 4]);
        assert_eq!(band.view(), &transposed);
    }

    #[test]
    fn source_order_dim_names_falls_back_to_visible_order_for_non_permutations() {
        // Identity view: unchanged.
        let identity = ViewEntries::identity_for_shape(&[4, 8]);
        assert_eq!(
            source_order_dim_names(&["y", "x"], &identity),
            vec!["y", "x"]
        );
        // Two visible axes reading the same source axis: not a permutation.
        let doubled = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 4,
            },
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 4,
            },
        ]);
        assert_eq!(
            source_order_dim_names(&["a", "b"], &doubled),
            vec!["a", "b"]
        );
    }

    #[tokio::test]
    async fn ensure_loaded_handles_an_empty_batch() {
        let input: ArrayRef = Arc::new(RasterBuilder::new(0).finish().unwrap());
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();
        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();
        assert_eq!(out.len(), 0);
        assert!(loader.seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn ensure_loaded_handles_a_raster_with_no_bands() {
        let mut b = RasterBuilder::new(1);
        b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[2, 3], None)
            .unwrap();
        b.finish_raster().unwrap();
        let input: ArrayRef = Arc::new(b.finish().unwrap());
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();
        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();
        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let out_rasters = RasterStructArray::try_new(out_struct).unwrap();
        assert_eq!(out_rasters.len(), 1);
        assert!(!out.is_null(0));
        assert_eq!(out_rasters.get(0).unwrap().num_bands(), 0);
        assert!(loader.seen.lock().unwrap().is_empty());
    }

    /// `uris.len()` rows, each one OutDb `UInt8` band of `source_shape`
    /// under the `"mock"` format.
    fn build_outdb_rows(uris: &[&str], source_shape: &[i64]) -> ArrayRef {
        build_outdb_rows_typed(uris, source_shape, BandDataType::UInt8)
    }

    fn build_outdb_rows_typed(
        uris: &[&str],
        source_shape: &[i64],
        dtype: BandDataType,
    ) -> ArrayRef {
        let mut b = RasterBuilder::new(uris.len());
        for uri in uris {
            b.start_raster_nd(
                &[0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
                &["y", "x"],
                source_shape,
                None,
            )
            .unwrap();
            b.start_band(StartBandArgs {
                name: Some("band0"),
                chunk: Some(BandChunk::whole_object(uri)),
                codecs: Some(r#"["mock"]"#),
                ..StartBandArgs::new(&["y", "x"], source_shape, dtype)
            })
            .unwrap();
            b.band_data_writer().append_value([0u8; 0]);
            b.finish_band().unwrap();
            b.finish_raster().unwrap();
        }
        Arc::new(b.finish().unwrap())
    }

    /// The visible bytes of band 0 of `row`, and the address they live at.
    fn band_bytes_and_ptr(out: &ArrayRef, row: usize) -> (Vec<u8>, usize) {
        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let rasters = RasterStructArray::try_new(out_struct).unwrap();
        let r = rasters.get(row).unwrap();
        let band = r.band(0).unwrap();
        let nd = band.nd_buffer().unwrap();
        let bytes = nd.as_contiguous().unwrap();
        (bytes.to_vec(), bytes.as_ptr() as usize)
    }

    #[tokio::test]
    async fn ensure_loaded_serves_repeated_requests_from_the_cache() {
        let input = build_outdb_rows(&["mock://a"], &[4, 8]);
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();
        let cache = InMemoryChunkCache::new(1 << 20);

        let first = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &cache)
            .await
            .unwrap();
        let second = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &cache)
            .await
            .unwrap();

        assert_eq!(
            loader.seen.lock().unwrap().len(),
            1,
            "second call must not load"
        );
        let (a, ptr_a) = band_bytes_and_ptr(&first, 0);
        let (b, ptr_b) = band_bytes_and_ptr(&second, 0);
        assert_eq!(a, b);
        assert_eq!(ptr_a, ptr_b, "a hit must share the cached allocation");
        let stats = cache.stats();
        assert_eq!((stats.inserts, stats.hits, stats.misses), (1, 1, 1));
        // Both outputs still hold the block, so it is shared, not idle.
        let weight = 32 + ENTRY_OVERHEAD;
        assert_eq!((stats.shared_bytes, stats.idle_bytes), (weight, 0));
        drop(first);
        drop(second);
        assert_eq!(cache.stats().idle_bytes, weight);
    }

    #[tokio::test]
    async fn ensure_loaded_dedupes_identical_requests_within_a_batch() {
        // Dedupe is independent of the cache: identical requests reach the
        // loader once and share one buffer, cache or not.
        let input = build_outdb_rows(&["mock://a", "mock://a", "mock://b"], &[4, 8]);
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &NoChunkCache)
            .await
            .unwrap();

        let seen: Vec<String> = loader
            .seen
            .lock()
            .unwrap()
            .iter()
            .map(|(uri, ..)| uri.clone())
            .collect();
        assert_eq!(seen, vec!["mock://a".to_string(), "mock://b".to_string()]);
        let (_, p0) = band_bytes_and_ptr(&out, 0);
        let (_, p1) = band_bytes_and_ptr(&out, 1);
        let (_, p2) = band_bytes_and_ptr(&out, 2);
        assert_eq!(p0, p1, "duplicate rows share the one loaded buffer");
        assert_ne!(p0, p2);
    }

    /// Like [`row1_view`] but selecting row 2 of the `[4, 8]` source.
    fn row2_view() -> ViewEntries {
        ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 2,
                step: 1,
                steps: 1,
            },
            ViewEntry {
                source_axis: 1,
                start: 0,
                step: 1,
                steps: 8,
            },
        ])
    }

    /// One row per view, each an OutDb band over the same `mock://v`
    /// `[4, 8]` source with that view.
    fn build_viewed_rows(views: &[ViewEntries]) -> ArrayRef {
        let mut b = RasterBuilder::new(views.len());
        for view in views {
            b.start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[1, 8], None)
                .unwrap();
            b.start_band(StartBandArgs {
                name: Some("band0"),
                view: Some(view),
                chunk: Some(BandChunk::whole_object("mock://v")),
                codecs: Some(r#"["mock"]"#),
                ..StartBandArgs::new(&["y", "x"], &[4, 8], BandDataType::UInt8)
            })
            .unwrap();
            b.band_data_writer().append_value([0u8; 0]);
            b.finish_band().unwrap();
            b.finish_raster().unwrap();
        }
        Arc::new(b.finish().unwrap())
    }

    #[tokio::test]
    async fn ensure_loaded_keeps_each_bands_view_over_one_cached_chunk() {
        // Two views over the same chunk are two requests to the loader (a
        // loader may resolve a view), but one cache entry: the second call
        // hits for both and each band keeps its own view over the full
        // source bytes.
        let input = build_viewed_rows(&[row1_view(), row2_view()]);
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();
        let cache = InMemoryChunkCache::new(1 << 20);

        ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &cache)
            .await
            .unwrap();
        assert_eq!(
            loader.seen.lock().unwrap().len(),
            2,
            "views differ: no dedupe"
        );
        assert_eq!(cache.stats().inserts, 1, "one chunk behind both views");

        let out = ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &cache)
            .await
            .unwrap();
        assert_eq!(
            loader.seen.lock().unwrap().len(),
            2,
            "both served from cache"
        );
        assert_eq!(cache.stats().hits, 2);

        let full: Vec<u8> = (0..32).collect();
        let out_struct = out.as_any().downcast_ref::<StructArray>().unwrap();
        let rasters = RasterStructArray::try_new(out_struct).unwrap();
        for (row, (view, expected)) in [(row1_view(), &full[8..16]), (row2_view(), &full[16..24])]
            .into_iter()
            .enumerate()
        {
            let r = rasters.get(row).unwrap();
            let band = r.band(0).unwrap();
            assert_eq!(band.view(), &view);
            assert_eq!(band.raw_source_shape(), &[4, 8]);
            assert_eq!(band.nd_buffer().unwrap().as_contiguous().unwrap(), expected);
        }
        let (_, p0) = band_bytes_and_ptr(&out, 0);
        let (_, p1) = band_bytes_and_ptr(&out, 1);
        // Same block, different offsets into it.
        assert_eq!(p1 - p0, 8);
    }

    #[tokio::test]
    async fn ensure_loaded_does_not_cache_a_loader_resolved_result() {
        // A loader that returns only the visible region did not produce the
        // full source, so its result must not be stored under the key.
        #[derive(Debug, Default)]
        struct ResolvingLoader {
            calls: Mutex<usize>,
        }
        #[async_trait]
        impl ChunkCodec for ResolvingLoader {
            fn name(&self) -> &str {
                "resolving"
            }
            async fn decode(
                &self,
                req: &ChunkLoadRequest<'_>,
                _chunk: FetchedChunk,
            ) -> Result<RasterLoadResult, arrow_schema::ArrowError> {
                *self.calls.lock().unwrap() += 1;
                let visible = req.view.visible_shape();
                Ok(RasterLoadResult {
                    bytes: Buffer::from_vec((100u8..108).collect()),
                    view: ViewEntries::identity_for_shape(&visible),
                    source_shape: visible,
                })
            }
        }

        let input = build_viewed_input(None);
        let loader = Arc::new(ResolvingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();
        let cache = InMemoryChunkCache::new(1 << 20);
        for _ in 0..2 {
            ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &cache)
                .await
                .unwrap();
        }
        assert_eq!(*loader.calls.lock().unwrap(), 2);
        assert_eq!(cache.stats().inserts, 0);
    }

    #[test]
    fn chunk_cache_from_config_returns_the_session_cache() {
        let reg = registry_with(Arc::new(RecordingLoader::default()));
        let cache: Arc<dyn RasterChunkCache> = Arc::new(InMemoryChunkCache::new(1 << 20));

        // No loader config at all: a cache that keeps nothing, not an error.
        let mut config = ConfigOptions::default();
        let none = chunk_cache_from_config(&config);
        assert_eq!(none.max_bytes(), 0);
        assert_eq!(none.stats(), ChunkCacheStats::default());

        // A loader config without a cache attached behaves the same.
        config
            .extensions
            .insert(RasterLoaderConfig::from_handle(Arc::clone(&reg)));
        assert_eq!(chunk_cache_from_config(&config).max_bytes(), 0);

        config
            .extensions
            .insert(RasterLoaderConfig::from_handle(reg).with_cache(cache.clone()));
        // Reading the cache leaves its budget alone: `SET` sizes it.
        config.extensions.insert(SedonaOptions::default());

        let found = chunk_cache_from_config(&config);
        assert!(Arc::ptr_eq(&found, &cache));
        assert_eq!(cache.max_bytes(), 1 << 20);
    }

    #[tokio::test]
    async fn ensure_loaded_keeps_one_entry_per_data_type_for_a_uri() {
        // Same URI, two dtypes: two keys, two loads, two entries.
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();
        let cache = InMemoryChunkCache::new(1 << 20);
        for dtype in [BandDataType::UInt8, BandDataType::UInt16] {
            let input = build_outdb_rows_typed(&["mock://a"], &[4, 8], dtype);
            for _ in 0..2 {
                ensure_loaded(&input, |_| Ok(Arc::clone(&reg)), &test_io(), &cache)
                    .await
                    .unwrap();
            }
        }
        assert_eq!(loader.seen.lock().unwrap().len(), 2);
        let stats = cache.stats();
        assert_eq!((stats.entries, stats.inserts, stats.hits), (2, 2, 2));
    }

    #[tokio::test]
    async fn ensure_loaded_ignores_the_cache_for_indb_bands_and_null_rows() {
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let reg: Arc<dyn ChunkCodec> = loader.clone();
        let cache = InMemoryChunkCache::new(1 << 20);

        let data: Vec<u8> = (0..32).collect();
        let indb: ArrayRef = Arc::new(build_indb_input(&[4, 8], &data));
        let out = ensure_loaded(&indb, |_| Ok(Arc::clone(&reg)), &test_io(), &cache)
            .await
            .unwrap();
        assert_eq!(band_bytes_and_ptr(&out, 0).0, data);

        let mut b = RasterBuilder::new(1);
        b.append_null().unwrap();
        let nulls: ArrayRef = Arc::new(b.finish().unwrap());
        let out = ensure_loaded(&nulls, |_| Ok(Arc::clone(&reg)), &test_io(), &cache)
            .await
            .unwrap();
        assert!(out.is_null(0));

        assert!(loader.seen.lock().unwrap().is_empty());
        assert_eq!(cache.stats(), ChunkCacheStats::default());
    }

    /// `ScalarFunctionArgs` for one call of the UDF over `input`, with
    /// `registry` installed in the config as a `SedonaContext` would.
    fn scalar_args(
        input: ArrayRef,
        registry: Arc<RwLock<RasterLoaderRegistry>>,
    ) -> ScalarFunctionArgs {
        let mut config = ConfigOptions::default();
        config.extensions.insert(
            RasterLoaderConfig::from_handle(registry).with_object_stores(any_object_stores()),
        );
        let field: FieldRef = Arc::new(
            sedona_schema::datatypes::SedonaType::Raster
                .to_storage_field("rast", true)
                .unwrap(),
        );
        ScalarFunctionArgs {
            number_rows: input.len(),
            args: vec![ColumnarValue::Array(input)],
            arg_fields: vec![Arc::clone(&field)],
            return_field: field,
            config_options: Arc::new(config),
        }
    }

    #[test]
    fn invoke_loads_outdb_bands_outside_any_runtime() {
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let input: ArrayRef = Arc::new(build_outdb_input("rec://a", "recording", &[2, 3]));
        let out = RsEnsureLoaded::new()
            .invoke_with_args(scalar_args(input, registry_with(loader.clone())))
            .unwrap()
            .to_array(1)
            .unwrap();
        assert_eq!(
            band_bytes_and_ptr(&out, 0).0,
            (0..6).map(|i| (i % 251) as u8).collect::<Vec<u8>>()
        );
        assert_eq!(loader.seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn invoke_loads_outdb_bands_from_a_current_thread_runtime() {
        // The calling thread owns a current-thread runtime and blocks it
        // while waiting; the load still completes on the loader runtime.
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let input: ArrayRef = Arc::new(build_outdb_input("rec://a", "recording", &[2, 3]));
        let out = RsEnsureLoaded::new()
            .invoke_with_args(scalar_args(input, registry_with(loader.clone())))
            .unwrap()
            .to_array(1)
            .unwrap();
        assert_eq!(band_bytes_and_ptr(&out, 0).0.len(), 6);
        assert_eq!(loader.seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn invoke_waits_without_parking_a_multi_thread_runtime_worker() {
        // A one-worker session runtime, as a DataFusion partition runs on.
        // The loader only completes once a second task on that runtime has
        // fired its gate, and that task is only polled after the loader
        // started waiting, so this passes only if the wait inside
        // `invoke_with_args` hands the worker's core to another thread
        // (`block_in_place`) instead of parking it.
        use std::time::Duration;
        use tokio::sync::oneshot;

        #[derive(Debug)]
        struct GatedLoader {
            started: Mutex<Option<oneshot::Sender<()>>>,
            gate: Mutex<Option<oneshot::Receiver<()>>>,
        }
        #[async_trait]
        impl ChunkCodec for GatedLoader {
            fn name(&self) -> &str {
                "gated"
            }
            async fn decode(
                &self,
                req: &ChunkLoadRequest<'_>,
                _chunk: FetchedChunk,
            ) -> Result<RasterLoadResult, arrow_schema::ArrowError> {
                let started = self.started.lock().unwrap().take().expect("one load");
                let gate = self.gate.lock().unwrap().take().expect("one load");
                let _ = started.send(());
                gate.await
                    .map_err(|_| arrow_schema::ArrowError::ExternalError("gate dropped".into()))?;
                Ok(unresolved(Buffer::from_vec(vec![0u8; 6]), req))
            }
        }

        let (started_tx, started_rx) = oneshot::channel();
        let (gate_tx, gate_rx) = oneshot::channel();
        let registry = registry_with(Arc::new(GatedLoader {
            started: Mutex::new(Some(started_tx)),
            gate: Mutex::new(Some(gate_rx)),
        }));
        let input: ArrayRef = Arc::new(build_outdb_input("gated://a", "gated", &[2, 3]));

        let session = Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        let handle = session.handle().clone();
        std::thread::spawn(move || {
            let result = handle.block_on(async move {
                tokio::spawn(async move {
                    started_rx.await.unwrap();
                    gate_tx.send(()).unwrap();
                });
                tokio::spawn(async move {
                    RsEnsureLoaded::new()
                        .invoke_with_args(scalar_args(input, registry))
                        .and_then(|value| value.to_array(1))
                })
                .await
                .unwrap()
            });
            let _ = done_tx.send(result);
        });
        match done_rx.recv_timeout(Duration::from_secs(30)) {
            Ok(out) => assert_eq!(band_bytes_and_ptr(&out.unwrap(), 0).0.len(), 6),
            Err(_) => {
                // The worker is parked for good; don't wait for it on drop.
                session.shutdown_background();
                panic!("the wait parked the only worker of the session runtime");
            }
        }
        session.shutdown_background();
    }

    #[test]
    fn invoke_returns_the_input_as_is_when_nothing_is_outdb() {
        let loader: Arc<RecordingLoader> = Arc::new(RecordingLoader::default());
        let input: ArrayRef = Arc::new(build_indb_input(&[2, 2], &[1, 2, 3, 4]));
        let out = RsEnsureLoaded::new()
            .invoke_with_args(scalar_args(
                Arc::clone(&input),
                registry_with(loader.clone()),
            ))
            .unwrap()
            .to_array(1)
            .unwrap();
        assert!(Arc::ptr_eq(&input, &out), "in-db input must pass through");
        assert!(loader.seen.lock().unwrap().is_empty());
    }

    #[test]
    fn invoke_reports_a_loader_error_instead_of_hanging() {
        #[derive(Debug)]
        struct FailingLoader;
        #[async_trait]
        impl ChunkCodec for FailingLoader {
            fn name(&self) -> &str {
                "failing"
            }
            async fn decode(
                &self,
                _req: &ChunkLoadRequest<'_>,
                _chunk: FetchedChunk,
            ) -> Result<RasterLoadResult, arrow_schema::ArrowError> {
                Err(arrow_schema::ArrowError::ExternalError("boom".into()))
            }
        }
        let input: ArrayRef = Arc::new(build_outdb_input("rec://a", "failing", &[2, 3]));
        let err = RsEnsureLoaded::new()
            .invoke_with_args(scalar_args(input, registry_with(Arc::new(FailingLoader))))
            .unwrap_err()
            .to_string();
        assert!(err.contains("codec 'failing' failed"), "{err}");
    }
}
