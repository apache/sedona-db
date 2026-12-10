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

//! Zarr backend implementing [`sedona_raster::raster_loader::AsyncRasterLoader`].
//!
//! Resolves a band's store URI and `sedona.zarr` codec back into a Zarr
//! array or chunk read.
//! Whole-array anchors may materialize several chunks, and ordinary
//! unit-stride views are pushed into Zarr subset reads. For an array stored with
//! the `sharding_indexed` codec the indices address an inner chunk, and
//! the read fetches just that chunk's byte range out of its shard (plus
//! the shard's index, once per shard and opened array) rather than
//! decoding the whole shard.
//!
//! `load` groups request anchors by store and array so requests share open
//! handles. It then resolves each view to a chunk or array subset and fetches
//! each distinct region of an array once per batch. Reads in flight
//! are bounded by the loader's I/O budget ([`ZarrLoader::concurrency`]),
//! which every concurrent `load` call on the loader and its clones shares:
//! DataFusion runs one call per partition at once, and the budget is what
//! the store sees in total, not per partition. Requests that name the
//! same region share the loaded bytes. Across calls the loader keeps the
//! store clients and opened arrays (see [`ZarrLoader`]), so a later batch
//! over the same group pays neither again. All I/O goes through `zarrs`'s
//! async API over `object_store`, so nothing blocks the caller's runtime.
//!
//! Registered against the per-session
//! [`RasterLoaderRegistry`](sedona_raster::raster_loader::RasterLoaderRegistry);
//! the loader claims the `sedona.zarr` codec via `supports_codec`. As an out-of-tree plugin, `sedona-raster-zarr` does
//! not depend on `sedona` — callers wire the registration themselves from
//! their `SedonaContext` setup:
//!
//! ```ignore
//! ctx.register_raster_loader(std::sync::Arc::new(sedona_raster_zarr::ZarrLoader::new()));
//! ```

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use arrow_buffer::Buffer;
use arrow_schema::ArrowError;
use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt, stream};
use lru::LruCache;
use object_store::ObjectStore;
use object_store::path::Path as ObjectPath;
use sedona_common::sedona_internal_datafusion_err;
use sedona_raster::band_builder::MAX_BAND_DATA_LEN;
use sedona_raster::chunk::{Codec, ZARR_CODEC};
use sedona_raster::raster_loader::{AsyncRasterLoader, RasterLoadRequest, RasterLoadResult};
use sedona_raster::view_entries::ViewEntries;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use zarrs::array::{
    Array, ArrayBytes, ArrayError, ArrayShardedExt, ArraySubset, AsyncArrayShardedReadableExt,
    AsyncArrayShardedReadableExtCache, ChunkGrid, CodecOptions, update_array_bytes,
};
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::{
    AsyncMaybeBytesIterator, AsyncReadableListableStorage, AsyncReadableStorage,
    AsyncReadableStorageTraits, MaybeBytes, StorageError, StoreKey,
};

use crate::dtype::zarr_to_band_data_type;
use crate::source_uri::{
    ZarrAnchor, object_store_for_uri, storage_at, store_client_key, store_prefix,
};

/// Diagnostic name for the Zarr raster loader (reported via
/// [`AsyncRasterLoader::name`]). The loader is dispatched by the
/// `sedona.zarr` codec name.
pub const ZARR_FORMAT: &str = "zarr";

/// Default I/O budget: chunk reads in flight at once across every
/// concurrent `load` call on a loader (all partitions together), not per
/// call.
///
/// Chosen from `benches/zarr_io_concurrency.rs` (256 chunks of 16 KiB,
/// one caller and eight callers sharing the budget, Apple M-series, 12
/// cores). Against an HTTP store adding 10 ms to every request, time halves
/// with every doubling of the budget up to 64 (3.2 s at 1, 415 ms at 8,
/// 114 ms at 32, 64 ms at 64, with one or eight callers alike) and is worse
/// again at 128 (89-104 ms). Against the page-cached local filesystem the
/// best budget is 8 to 16 (3.2 ms with one caller, 4.1 ms with eight) and
/// 64 costs 21% more with one caller (3.9 ms) and 5% more with eight
/// (4.3 ms). 64 also equals the fan-out eight partitions had before the
/// budget was shared (8 per call). Memory in flight is the budget times
/// the chunk size, so a larger default was not taken.
pub const DEFAULT_LOAD_CONCURRENCY: usize = 64;

/// Default number of opened arrays a loader keeps across `load` calls.
pub const DEFAULT_ARRAY_HANDLE_CAPACITY: usize = 256;

/// Default time an opened array stays usable. A `load` that needs the
/// array after this re-reads its metadata, which is the only guard
/// against an array rewritten or removed under a running session: with
/// a live handle, a chunk whose key has been deleted comes back as the
/// array's fill value rather than as an open error, and a rewritten shard
/// is read through its cached index, until the TTL lapses.
pub const DEFAULT_ARRAY_HANDLE_TTL: Duration = Duration::from_secs(300);

/// Async raster byte loader for Zarr-backed bands.
///
/// `AnchorPlan` identifies the distinct stores and arrays in a batch.
/// After resolving each view, `load` uses `ReadKey` to deduplicate reads
/// by array and region (a chunk or an array subset). Across calls the loader keeps two
/// kinds of handle, never chunk bytes: the `ObjectStore` client per
/// scheme and authority (a connection pool; see `store_client_key`) and
/// the opened [`Array`] per `(store URI, array path)`, whose open is a
/// metadata round trip. Clones share the same handles.
///
/// Building the store client here is the in-process bridge until a
/// credentialed store can be passed in from DataFusion's
/// `ObjectStoreRegistry`; see the loader-FFI follow-up. Because the client
/// is kept, the environment (credentials, endpoint, region) is read once
/// per scheme and authority for the life of the loader, not on every call.
#[derive(Debug, Clone)]
pub struct ZarrLoader {
    concurrency: usize,
    /// Shared by the storage backing every opened array, including cached
    /// shard decoders, so codec fan-out cannot bypass the budget.
    budget: Arc<IoBudget>,
    handles: Arc<HandleCache>,
}

/// In-flight storage reads, for tests and benchmarks.
#[derive(Debug, Default)]
struct IoCounters {
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
}

impl IoCounters {
    fn enter(&self, permits: usize) {
        let now = self.in_flight.fetch_add(permits, Ordering::SeqCst) + permits;
        self.peak_in_flight.fetch_max(now, Ordering::SeqCst);
    }

    fn exit(&self, permits: usize) {
        self.in_flight.fetch_sub(permits, Ordering::SeqCst);
    }
}

/// Bound actual storage reads: zarrs' codec concurrency is only a target,
/// and its nested chunk/shard scheduling can exceed that target.
#[derive(Debug)]
struct IoBudget {
    batch_limit: usize,
    permits: Arc<Semaphore>,
    io: Arc<IoCounters>,
}

impl IoBudget {
    fn new(concurrency: usize) -> Self {
        Self {
            batch_limit: concurrency.min(u32::MAX as usize),
            permits: Arc::new(Semaphore::new(concurrency)),
            io: Arc::new(IoCounters::default()),
        }
    }

    async fn acquire(&self, count: u32) -> Result<IoPermit, StorageError> {
        let permit = self
            .permits
            .clone()
            .acquire_many_owned(count)
            .await
            .map_err(|_| StorageError::Other("Zarr loader: I/O budget closed".into()))?;
        self.io.enter(permit.num_permits());
        Ok(IoPermit {
            permit,
            io: self.io.clone(),
        })
    }
}

struct IoPermit {
    permit: OwnedSemaphorePermit,
    io: Arc<IoCounters>,
}

impl Drop for IoPermit {
    fn drop(&mut self) {
        self.io.exit(self.permit.num_permits());
    }
}

struct BudgetedStorage {
    inner: AsyncReadableStorage,
    budget: Arc<IoBudget>,
}

#[async_trait]
impl AsyncReadableStorageTraits for BudgetedStorage {
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        let _permit = self.budget.acquire(1).await?;
        self.inner.get(key).await
    }

    async fn get_partial(
        &self,
        key: &StoreKey,
        range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        let _permit = self.budget.acquire(1).await?;
        self.inner.get_partial(key, range).await
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        mut ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        // Give the store adjacent ranges together so it can coalesce them.
        // Reserve for the worst case where every range needs a separate request.
        let mut bytes = Vec::new();
        loop {
            let batch: Vec<_> = ranges.by_ref().take(self.budget.batch_limit).collect();
            if batch.is_empty() {
                break;
            }
            let _permits = self.budget.acquire(batch.len() as u32).await?;
            let Some(mut values) = self
                .inner
                .get_partial_many(key, Box::new(batch.into_iter()))
                .await?
            else {
                return Ok(None);
            };
            while let Some(value) = values.try_next().await? {
                bytes.push(Ok(value));
            }
        }
        Ok(Some(stream::iter(bytes).boxed()))
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        let _permit = self.budget.acquire(1).await?;
        self.inner.size_key(key).await
    }

    fn supports_get_partial(&self) -> bool {
        self.inner.supports_get_partial()
    }
}

impl Default for ZarrLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl ZarrLoader {
    pub fn new() -> Self {
        let budget = Arc::new(IoBudget::new(DEFAULT_LOAD_CONCURRENCY));
        Self {
            concurrency: DEFAULT_LOAD_CONCURRENCY,
            budget: budget.clone(),
            handles: Arc::new(HandleCache::new(
                DEFAULT_ARRAY_HANDLE_CAPACITY,
                DEFAULT_ARRAY_HANDLE_TTL,
                budget,
            )),
        }
    }

    /// The I/O budget: chunk reads in flight at once, counted across every
    /// concurrent `load` call on this loader and its clones. Clamped to at
    /// least 1. Starts a fresh budget and handle cache, so configure before
    /// the loader is shared.
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        debug_assert!(
            Arc::strong_count(&self.handles) == 1,
            "configure the I/O budget before sharing the loader"
        );
        self.concurrency = concurrency.max(1);
        self.budget = Arc::new(IoBudget::new(self.concurrency));
        // Cached decoders retain their storage and budget. Reopen them when
        // configuring a new budget, rather than leaving reads on the old one.
        self.handles = Arc::new(HandleCache::new(
            self.handles.capacity,
            self.handles.ttl,
            self.budget.clone(),
        ));
        self
    }

    /// The configured I/O budget: the maximum number of chunk reads in
    /// flight at once across all concurrent calls.
    pub fn concurrency(&self) -> usize {
        self.concurrency
    }

    /// Peak reserved I/O permits, including shard-index reads. A batched read
    /// reserves one per range even when the store coalesces several ranges.
    pub fn peak_in_flight(&self) -> usize {
        self.budget.io.peak_in_flight.load(Ordering::SeqCst)
    }

    /// Number of opened arrays kept across calls. Clamped to at least 1.
    /// Starts a fresh handle cache, so configure before the loader is
    /// shared.
    pub fn with_array_handle_capacity(mut self, capacity: usize) -> Self {
        debug_assert!(
            Arc::strong_count(&self.handles) == 1,
            "configure the handle cache before sharing the loader"
        );
        self.handles = Arc::new(HandleCache::new(
            capacity,
            self.handles.ttl,
            self.budget.clone(),
        ));
        self
    }

    /// How long an opened array stays usable before it is re-opened.
    /// `Duration::ZERO` re-opens on every call. Starts a fresh handle
    /// cache, so configure before the loader is shared.
    pub fn with_array_handle_ttl(mut self, ttl: Duration) -> Self {
        debug_assert!(
            Arc::strong_count(&self.handles) == 1,
            "configure the handle cache before sharing the loader"
        );
        self.handles = Arc::new(HandleCache::new(
            self.handles.capacity,
            ttl,
            self.budget.clone(),
        ));
        self
    }

    /// Counters for the cross-call handle reuse, for tests and diagnostics.
    pub fn handle_stats(&self) -> HandleStats {
        self.handles.stats()
    }
}

/// Counters exposed by [`ZarrLoader::handle_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct HandleStats {
    /// `ObjectStore` clients reused for a scheme and authority seen before.
    pub store_hits: u64,
    /// `ObjectStore` clients built: one per distinct scheme and authority.
    pub store_misses: u64,
    /// Array opens avoided by an unexpired handle from an earlier call.
    pub array_hits: u64,
    /// Arrays opened, each a metadata round trip: first use, or the handle
    /// had expired or been evicted.
    pub array_misses: u64,
}

/// An opened array together with the shard-index caches its chunk reads
/// go through. The caches are what make a sharded array's inner-chunk
/// reads cheap: a shard's index is fetched and decoded on the first read
/// into that shard and reused by every later read into it, by this call
/// and by later calls while the handle lives. Each holds the shard's
/// decoded index (16 bytes per inner chunk) and nothing of the pixel data;
/// they are dropped with the handle. For an unsharded array the one cache
/// stays empty and reads go straight to the chunk.
///
/// There is one cache per shard, not one per array, because zarrs' cache
/// holds its lock while it fetches an index. Shared by every shard, it
/// would make the first reads of different shards wait for each other's
/// fetches; per shard, only reads of the same shard wait, and they would
/// have waited for that index anyway.
///
/// This per-shard map is a workaround for zarrs 0.23. Unreleased zarrs
/// removes `ArrayShardedReadableExt` in favour of `ArrayCached` and async
/// chunk caches that load each key once without a cache-wide lock. Remove
/// the map when we move to the zarrs release that has them.
struct OpenedArray {
    array: Array<dyn AsyncReadableStorageTraits>,
    /// The inner-chunk grid, for finding the shard an inner chunk is in;
    /// `None` for an unsharded array.
    subchunk_grid: Option<ChunkGrid>,
    shards: Mutex<HashMap<Vec<u64>, Arc<AsyncArrayShardedReadableExtCache>>>,
}

impl OpenedArray {
    fn new(array: Array<dyn AsyncReadableStorageTraits>) -> Self {
        let subchunk_grid = array.is_sharded().then(|| array.subchunk_grid());
        Self {
            array,
            subchunk_grid,
            shards: Mutex::new(HashMap::new()),
        }
    }

    /// The shard-index cache for the shard holding inner chunk
    /// `chunk_indices`, or the array's one cache when it is unsharded.
    fn shard_cache(
        &self,
        chunk_indices: &[u64],
    ) -> Result<Arc<AsyncArrayShardedReadableExtCache>, String> {
        let shard = match &self.subchunk_grid {
            Some(grid) => {
                let subset = grid
                    .subset(chunk_indices)
                    .map_err(|e| e.to_string())?
                    .ok_or("inner chunk is outside the array")?;
                let shards = self
                    .array
                    .chunks_in_array_subset(&subset)
                    .map_err(|e| e.to_string())?
                    .ok_or("inner chunk is outside the shard grid")?;
                shards.start().to_vec()
            }
            None => Vec::new(),
        };
        Ok(self.cache_for_shard(shard))
    }

    fn cache_for_shard(&self, shard: Vec<u64>) -> Arc<AsyncArrayShardedReadableExtCache> {
        lock(&self.shards)
            .entry(shard)
            .or_insert_with(|| Arc::new(AsyncArrayShardedReadableExtCache::new(&self.array)))
            .clone()
    }

    /// Effective inner-chunk shape in array axis order.
    fn chunk_shape(&self, indices: &[u64]) -> Result<Vec<u64>, ArrowError> {
        if let Some(shape) = self.array.effective_subchunk_shape() {
            return Ok(shape.iter().map(|n| n.get()).collect());
        }
        self.array
            .chunk_shape(indices)
            .map(|shape| shape.iter().map(|n| n.get()).collect())
            .map_err(|e| {
                ArrowError::ExternalError(Box::new(sedona_internal_datafusion_err!(
                    "failed to query Zarr chunk shape for {}: {e}",
                    self.array.path()
                )))
            })
    }

    async fn read_subset(
        &self,
        subset: &ArraySubset,
        options: &CodecOptions,
    ) -> Result<ArrayBytes<'static>, ArrayError> {
        if self.subchunk_grid.is_none() {
            return self
                .array
                .async_retrieve_array_subset_opt(subset, options)
                .await;
        }

        let shards = self.array.chunks_in_array_subset(subset)?.ok_or_else(|| {
            ArrayError::InvalidArraySubset(subset.clone(), self.array.shape().to_vec())
        })?;
        let num_shards = shards.num_elements_usize();
        if num_shards <= 1 {
            let cache = self.cache_for_shard(shards.start().to_vec());
            return self
                .array
                .async_retrieve_array_subset_sharded_opt(&cache, subset, options)
                .await;
        }

        // Partition on physical shard boundaries so each read shares its index
        // with chunk reads of the same shard. BudgetedStorage caps actual I/O
        // across these reads and every other load using the same loader.
        let concurrency = options.concurrent_target().min(num_shards);
        let shard_options =
            options.with_concurrent_target(options.concurrent_target() / concurrency);
        let mut reads = stream::iter(shards.indices())
            .map(|indices| {
                let options = &shard_options;
                async move {
                    let overlap = self.array.chunk_subset(&indices)?.overlap(subset)?;
                    let cache = self.cache_for_shard(indices.to_vec());
                    let bytes = self
                        .array
                        .async_retrieve_array_subset_sharded_opt::<ArrayBytes>(
                            &cache, &overlap, options,
                        )
                        .await?;
                    Ok::<_, ArrayError>((overlap.relative_to(subset.start())?, bytes))
                }
            })
            .buffer_unordered(concurrency);

        // Scatter each completed rectangle into the C-order output, releasing
        // its temporary buffer before polling for another shard.
        let dtype = self.array.data_type();
        let element_size = dtype.fixed_size().ok_or_else(|| {
            ArrayError::UnsupportedMethod("variable-length Zarr band data".to_owned())
        })?;
        let mut output = ArrayBytes::new_flen(vec![0; subset.num_elements_usize() * element_size]);
        while let Some((destination, bytes)) = reads.try_next().await? {
            output =
                update_array_bytes(output, subset.shape(), &destination, &bytes, dtype.size())?;
        }
        Ok(output)
    }
}

type SharedArray = Arc<OpenedArray>;

struct ArrayHandle {
    array: SharedArray,
    opened_at: Instant,
}

/// `(store URI, array path)`: what identifies an opened array.
/// An opened array's identity: the store client (by address), the path
/// prefix within it, and the array path. Keyed on the client rather than
/// the URI so a store re-registered under the same URI gets a fresh open,
/// and two spellings of one store share it. The address cannot be reused
/// while the key is live: a cached handle's storage holds the client.
type ArrayKey = (usize, String, String);

/// Taken by the calls racing to open one array, so that one of them does.
type OpenGate = Arc<tokio::sync::Mutex<()>>;

/// Removes an array's gate from `opening` when the call holding it finishes
/// or is dropped. Only that gate: a later call may have put in a new one.
struct GateRelease<'a> {
    opening: &'a Mutex<HashMap<ArrayKey, OpenGate>>,
    key: &'a ArrayKey,
    gate: &'a OpenGate,
}

impl Drop for GateRelease<'_> {
    fn drop(&mut self) {
        let mut opening = lock(self.opening);
        if opening
            .get(self.key)
            .is_some_and(|gate| Arc::ptr_eq(gate, self.gate))
        {
            opening.remove(self.key);
        }
    }
}

/// The cross-call state of a [`ZarrLoader`]. The map locks are held only
/// around map access, never across an await. Calls racing to open the same
/// array (partitions loading chunks of one array at once) take that array's
/// gate in `opening` in turn: the first opens it and the rest find the
/// handle in the cache, so an array is opened once however its rows are
/// partitioned.
struct HandleCache {
    budget: Arc<IoBudget>,
    capacity: usize,
    ttl: Duration,
    stores: Mutex<HashMap<String, Arc<dyn ObjectStore>>>,
    arrays: Mutex<LruCache<ArrayKey, ArrayHandle>>,
    /// One gate per array being opened right now.
    opening: Mutex<HashMap<ArrayKey, OpenGate>>,
    store_hits: AtomicU64,
    store_misses: AtomicU64,
    array_misses: AtomicU64,
    array_hits: AtomicU64,
}

impl HandleCache {
    fn new(capacity: usize, ttl: Duration, budget: Arc<IoBudget>) -> Self {
        let capacity = capacity.max(1);
        Self {
            budget,
            capacity,
            ttl,
            stores: Mutex::new(HashMap::new()),
            arrays: Mutex::new(LruCache::new(
                NonZeroUsize::new(capacity).expect("capacity clamped to at least 1"),
            )),
            opening: Mutex::new(HashMap::new()),
            store_hits: AtomicU64::new(0),
            store_misses: AtomicU64::new(0),
            array_misses: AtomicU64::new(0),
            array_hits: AtomicU64::new(0),
        }
    }

    fn stats(&self) -> HandleStats {
        HandleStats {
            store_hits: self.store_hits.load(Ordering::Relaxed),
            store_misses: self.store_misses.load(Ordering::Relaxed),
            array_misses: self.array_misses.load(Ordering::Relaxed),
            array_hits: self.array_hits.load(Ordering::Relaxed),
        }
    }

    /// The `ObjectStore` client for `store_uri`, built on first use.
    fn store(&self, store_uri: &str) -> Result<Arc<dyn ObjectStore>, ArrowError> {
        let key = store_client_key(store_uri)?;
        // Built under the lock: every load resolves its stores before the
        // per-array open gate, so concurrent cold loads would each build one.
        let mut stores = lock(&self.stores);
        if let Some(store) = stores.get(&key) {
            self.store_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(store.clone());
        }
        let store = object_store_for_uri(store_uri)?;
        self.store_misses.fetch_add(1, Ordering::Relaxed);
        stores.insert(key, store.clone());
        Ok(store)
    }

    /// The opened array at `array_path` in `store_uri`, reusing an
    /// unexpired handle from an earlier call or from a concurrent one.
    /// `store` and `prefix` are the store's client and its root within it;
    /// `store_uri` is only for messages.
    async fn array(
        &self,
        store_uri: &str,
        (store, prefix): (Arc<dyn ObjectStore>, ObjectPath),
        array_path: &str,
    ) -> Result<SharedArray, ArrowError> {
        let key: ArrayKey = (
            Arc::as_ptr(&store) as *const () as usize,
            prefix.to_string(),
            array_path.to_string(),
        );
        if let Some(array) = self.cached(&key) {
            return Ok(array);
        }
        let gate = lock(&self.opening)
            .entry(key.clone())
            .or_insert_with(|| OpenGate::new(tokio::sync::Mutex::new(())))
            .clone();
        let _opening = gate.lock().await;
        // Later callers start from the cache; the ones still queued on this
        // gate hold their own reference to it and re-check the cache too.
        // Removed on drop so a call cancelled during the open leaves no entry.
        let _release = GateRelease {
            opening: &self.opening,
            key: &key,
            gate: &gate,
        };
        // Another call may have opened it while this one waited for the gate.
        if let Some(array) = self.cached(&key) {
            return Ok(array);
        }
        self.open(
            store_uri,
            storage_at(store, &prefix),
            array_path,
            key.clone(),
        )
        .await
    }

    /// The unexpired handle for `key`, counted as a hit.
    fn cached(&self, key: &ArrayKey) -> Option<SharedArray> {
        let mut arrays = lock(&self.arrays);
        if let Some(handle) = arrays.get(key) {
            if handle.opened_at.elapsed() < self.ttl {
                self.array_hits.fetch_add(1, Ordering::Relaxed);
                return Some(handle.array.clone());
            }
            arrays.pop(key);
        }
        None
    }

    /// Open the array and cache its handle, counted as a miss.
    async fn open(
        &self,
        store_uri: &str,
        storage: AsyncReadableListableStorage,
        array_path: &str,
        key: ArrayKey,
    ) -> Result<SharedArray, ArrowError> {
        let storage: AsyncReadableStorage = Arc::new(BudgetedStorage {
            inner: storage,
            budget: self.budget.clone(),
        });
        let array = Array::async_open(storage, array_path).await.map_err(|e| {
            ArrowError::ExternalError(Box::new(sedona_internal_datafusion_err!(
                "failed to open Zarr array {array_path} in {store_uri}: {e}"
            )))
        })?;
        self.array_misses.fetch_add(1, Ordering::Relaxed);
        let array: SharedArray = Arc::new(OpenedArray::new(array));
        lock(&self.arrays).put(
            key,
            ArrayHandle {
                array: array.clone(),
                opened_at: Instant::now(),
            },
        );
        Ok(array)
    }
}

impl fmt::Debug for HandleCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HandleCache")
            .field("capacity", &self.capacity)
            .field("ttl", &self.ttl)
            .field("stats", &self.stats())
            .finish()
    }
}

/// A poisoned lock only means another `load` panicked mid-update; the
/// maps stay usable, so recover rather than propagate.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A batch of array/chunk anchors reduced to its distinct stores and arrays.
#[derive(Debug, PartialEq, Eq)]
struct AnchorPlan {
    /// Distinct store URIs.
    stores: Vec<String>,
    /// Distinct `(store index, absolute array path)` pairs.
    arrays: Vec<(usize, String)>,
    /// Parsed anchor for each request, in request order.
    requests: Vec<PlannedAnchor>,
}

#[derive(Debug, PartialEq, Eq)]
struct PlannedAnchor {
    array: usize,
    chunk_indices: Option<Vec<u64>>,
}

impl AnchorPlan {
    fn build<'a>(
        requests: impl IntoIterator<Item = (&'a str, &'a Codec)>,
    ) -> Result<Self, ArrowError> {
        let mut plan = Self {
            stores: Vec::new(),
            arrays: Vec::new(),
            requests: Vec::new(),
        };
        let mut store_ids = HashMap::new();
        let mut array_ids = HashMap::new();

        for (uri, codec) in requests {
            let anchor = ZarrAnchor::from_codec(uri, codec)?;
            let array_path = if anchor.array_path.starts_with('/') {
                anchor.array_path
            } else {
                format!("/{}", anchor.array_path)
            };
            let store = intern(&mut store_ids, &mut plan.stores, anchor.store_uri);
            let array = intern(&mut array_ids, &mut plan.arrays, (store, array_path));
            plan.requests.push(PlannedAnchor {
                array,
                chunk_indices: anchor.chunk_indices,
            });
        }
        Ok(plan)
    }
}

/// One physical read. Array subsets may cross any number of chunks; edge
/// chunks use a subset to exclude fill padding beyond the array boundary.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ReadRegion {
    Chunk(Vec<u64>),
    ArraySubset { start: Vec<u64>, shape: Vec<u64> },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ReadKey {
    array: usize,
    region: ReadRegion,
}

struct PlannedOutput {
    read: usize,
    source_shape: Vec<i64>,
    view: ViewEntries,
}

/// Index of `key` in `items`, appending it (and recording it in `ids`) on
/// first sight.
fn intern<K: Clone + Eq + Hash>(ids: &mut HashMap<K, usize>, items: &mut Vec<K>, key: K) -> usize {
    if let Some(&id) = ids.get(&key) {
        return id;
    }
    let id = items.len();
    items.push(key.clone());
    ids.insert(key, id);
    id
}

#[async_trait]
impl AsyncRasterLoader for ZarrLoader {
    fn name(&self) -> &str {
        ZARR_FORMAT
    }

    /// Bands whose codec is `sedona.zarr`: `chunk.uri` is the store and the
    /// codec names the array and, optionally, the chunk.
    fn supports_codec(&self, codec: &str) -> bool {
        codec == ZARR_CODEC
    }

    async fn load(&self, reqs: &[&RasterLoadRequest]) -> Result<Vec<RasterLoadResult>, ArrowError> {
        let resolve =
            |store_uri: &str| Ok((self.handles.store(store_uri)?, store_prefix(store_uri)?));
        self.load_with(reqs, &resolve).await
    }
}

/// Resolves a store URI to its client and the store's root within it, from
/// which array paths resolve.
pub(crate) type ResolveStore<'a> =
    &'a (dyn Fn(&str) -> Result<(Arc<dyn ObjectStore>, ObjectPath), ArrowError> + Send + Sync);

impl ZarrLoader {
    /// [`AsyncRasterLoader::load`], opening each store's storage with
    /// `resolve` (the loader's own stores, or the session's).
    pub(crate) async fn load_with(
        &self,
        reqs: &[&RasterLoadRequest<'_>],
        resolve: ResolveStore<'_>,
    ) -> Result<Vec<RasterLoadResult>, ArrowError> {
        let plan = AnchorPlan::build(reqs.iter().map(|req| (req.uri, req.codec)))?;

        // Each distinct store is resolved once, before any array is opened,
        // so every array of a store in this batch reads through one client
        // even if the store is replaced while the batch is opening arrays.
        let stores = plan
            .stores
            .iter()
            .map(|store_uri| resolve(store_uri))
            .collect::<Result<Vec<_>, ArrowError>>()?;

        // One opened array per distinct array in the batch. The open is a
        // metadata round trip, so it is paid once per batch here and, via
        // the handle cache, usually not even that across batches.
        let mut arrays: Vec<SharedArray> = Vec::with_capacity(plan.arrays.len());
        for (store, array_path) in &plan.arrays {
            arrays.push(
                self.handles
                    .array(&plan.stores[*store], stores[*store].clone(), array_path)
                    .await?,
            );
        }

        // Validate and reduce requests to distinct physical reads. The read
        // key includes its subset, so two views of one array only share bytes
        // when they resolve to the same region.
        let mut reads = Vec::new();
        let mut read_ids = HashMap::new();
        let mut outputs = Vec::with_capacity(reqs.len());
        for (req, anchor) in reqs.iter().zip(&plan.requests) {
            let array = &arrays[anchor.array];
            let array_path = &plan.arrays[anchor.array].1;
            let file_dtype = zarr_to_band_data_type(array.array.data_type())?;
            if file_dtype != req.data_type {
                return Err(ArrowError::ExternalError(Box::new(
                    sedona_internal_datafusion_err!(
                        "Zarr OutDb band metadata claims {:?} but array {} is {:?} ({})",
                        req.data_type,
                        array_path,
                        file_dtype,
                        req.uri
                    ),
                )));
            }

            req.view.validate(req.source_shape).map_err(|e| {
                ArrowError::InvalidArgumentError(format!(
                    "Zarr OutDb request has an invalid view for source_shape {:?}: {e}",
                    req.source_shape
                ))
            })?;

            let array_shape = array.array.shape();
            let mut chunk_origin = None;
            let mut edge_chunk = false;
            let expected_shape = match &anchor.chunk_indices {
                Some(indices) => {
                    if indices.len() != array_shape.len() {
                        return Err(ArrowError::InvalidArgumentError(format!(
                            "Zarr chunk anchor has {} indices but array {array_path} has {} dimensions ({})",
                            indices.len(),
                            array_shape.len(),
                            req.uri
                        )));
                    }
                    let shape = array.chunk_shape(indices)?;
                    let origin = offset_chunk_subset(array, indices, &vec![0; indices.len()])?;
                    let clipped = shape
                        .iter()
                        .zip(&origin)
                        .zip(array_shape)
                        .map(|((&chunk, &start), &extent)| chunk.min(extent.saturating_sub(start)))
                        .collect();
                    edge_chunk = shape != clipped;
                    chunk_origin = Some(origin);
                    clipped
                }
                None => array_shape.to_vec(),
            };
            let expected_shape_i64 = shape_i64(&expected_shape, req.uri)?;
            if req.source_shape != expected_shape_i64 {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "Zarr OutDb source_shape {:?} does not match {} shape {:?} ({})",
                    req.source_shape,
                    if anchor.chunk_indices.is_some() {
                        "chunk"
                    } else {
                        "array"
                    },
                    expected_shape_i64,
                    req.uri
                )));
            }

            let native = native_subset(req.view);
            let (region, source_shape, view) = match (&anchor.chunk_indices, native) {
                (Some(indices), _) if !edge_chunk && req.view.is_identity(req.source_shape) => (
                    ReadRegion::Chunk(indices.clone()),
                    req.source_shape.to_vec(),
                    req.view.clone(),
                ),
                (Some(indices), Some((local_start, shape))) => {
                    let start = offset_chunk_subset(array, indices, &local_start)?;
                    if subset_in_bounds(&start, &shape, array_shape) {
                        let visible_shape = shape_i64(&shape, req.uri)?;
                        let identity = ViewEntries::identity_for_shape(&visible_shape);
                        (
                            ReadRegion::ArraySubset { start, shape },
                            visible_shape,
                            identity,
                        )
                    } else {
                        (
                            ReadRegion::Chunk(indices.clone()),
                            req.source_shape.to_vec(),
                            req.view.clone(),
                        )
                    }
                }
                (Some(_), None) if edge_chunk => (
                    ReadRegion::ArraySubset {
                        start: chunk_origin.expect("chunk anchor has an origin"),
                        shape: expected_shape.clone(),
                    },
                    req.source_shape.to_vec(),
                    req.view.clone(),
                ),
                (Some(indices), None) => (
                    ReadRegion::Chunk(indices.clone()),
                    req.source_shape.to_vec(),
                    req.view.clone(),
                ),
                (None, Some((start, shape))) => {
                    let visible_shape = shape_i64(&shape, req.uri)?;
                    let identity = ViewEntries::identity_for_shape(&visible_shape);
                    (
                        ReadRegion::ArraySubset { start, shape },
                        visible_shape,
                        identity,
                    )
                }
                (None, None) => (
                    ReadRegion::ArraySubset {
                        start: vec![0; array_shape.len()],
                        shape: array_shape.to_vec(),
                    },
                    req.source_shape.to_vec(),
                    req.view.clone(),
                ),
            };

            // Check the physical read after view pushdown and before any pixel I/O.
            let read_shape = match &region {
                ReadRegion::ArraySubset { shape, .. } => shape,
                ReadRegion::Chunk(_) => &expected_shape,
            };
            let bytes = read_shape
                .iter()
                .try_fold(file_dtype.byte_size() as u64, |n, &extent| {
                    n.checked_mul(extent)
                });
            if !read_shape.contains(&0) && bytes.is_none_or(|n| n > MAX_BAND_DATA_LEN as u64) {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "Loading Zarr array {array_path} with read shape {read_shape:?} and type \
                     {file_dtype:?} exceeds the {MAX_BAND_DATA_LEN}-byte BinaryView limit per band. \
                     Read with `tile=True` or apply RS_LazyTile() before loading pixels."
                )));
            }

            let read = intern(
                &mut read_ids,
                &mut reads,
                ReadKey {
                    array: anchor.array,
                    region,
                },
            );
            outputs.push(PlannedOutput {
                read,
                source_shape,
                view,
            });
        }

        // Fetch distinct regions concurrently. The storage adapter enforces
        // the shared I/O budget even when zarrs fans a region out over chunks.
        // Results complete out of order, so retain the index for scattering.
        let mut fetches = Vec::with_capacity(reads.len());
        for (read_idx, read) in reads.iter().enumerate() {
            let array: &OpenedArray = &arrays[read.array];
            let (store, array_path) = &plan.arrays[read.array];
            let store_uri = plan.stores[*store].as_str();
            fetches.push(async move {
                retrieve_region(array, store_uri, array_path, &read.region, self.concurrency)
                    .await
                    .map(|buffer| (read_idx, buffer))
            });
        }
        let fetched: Vec<(usize, Buffer)> = stream::iter(fetches)
            .buffer_unordered(self.concurrency)
            .try_collect()
            .await?;
        let mut buffers: Vec<Option<Buffer>> = vec![None; reads.len()];
        for (read_idx, buffer) in fetched {
            buffers[read_idx] = Some(buffer);
        }

        // Scatter back in request order. Requests naming the same region
        // share one loaded `Buffer` (refcounted clone, no copy).
        outputs
            .into_iter()
            .map(|output| {
                let buffer = buffers[output.read].clone().ok_or_else(|| {
                    ArrowError::ExternalError(Box::new(sedona_internal_datafusion_err!(
                        "Zarr loader: read {} of {} was never fetched",
                        output.read,
                        reads.len()
                    )))
                })?;
                Ok(RasterLoadResult {
                    bytes: buffer,
                    source_shape: output.source_shape,
                    view: output.view,
                })
            })
            .collect()
    }
}

/// Return a rectangular, unit-stride subset in source-axis order. Views with
/// permutation, stride, reversal, or broadcast retain the full-source fallback.
fn native_subset(view: &ViewEntries) -> Option<(Vec<u64>, Vec<u64>)> {
    let mut start = Vec::with_capacity(view.len());
    let mut shape = Vec::with_capacity(view.len());
    for (axis, entry) in view.iter().enumerate() {
        if entry.source_axis != axis as i64 || entry.step != 1 {
            return None;
        }
        // An empty axis selects no coordinates, so its view start is unconstrained.
        start.push(if entry.steps == 0 {
            0
        } else {
            u64::try_from(entry.start).ok()?
        });
        shape.push(u64::try_from(entry.steps).ok()?);
    }
    Some((start, shape))
}

fn shape_i64(shape: &[u64], uri: &str) -> Result<Vec<i64>, ArrowError> {
    shape
        .iter()
        .map(|&n| {
            i64::try_from(n).map_err(|_| {
                ArrowError::InvalidArgumentError(format!(
                    "Zarr dimension {n} exceeds i64::MAX ({uri})"
                ))
            })
        })
        .collect()
}

fn offset_chunk_subset(
    array: &OpenedArray,
    chunk_indices: &[u64],
    local_start: &[u64],
) -> Result<Vec<u64>, ArrowError> {
    let origin = match &array.subchunk_grid {
        Some(grid) => grid
            .chunk_origin(chunk_indices)
            .map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?
            .ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "invalid Zarr inner chunk indices {chunk_indices:?}"
                ))
            })?,
        None => array.array.chunk_origin(chunk_indices).map_err(|e| {
            ArrowError::InvalidArgumentError(format!(
                "invalid Zarr chunk indices {chunk_indices:?}: {e}"
            ))
        })?,
    };
    origin
        .iter()
        .zip(local_start)
        .map(|(&base, &local)| {
            base.checked_add(local).ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "Zarr chunk subset offset overflows u64: {base} + {local}"
                ))
            })
        })
        .collect()
}

fn subset_in_bounds(start: &[u64], shape: &[u64], array_shape: &[u64]) -> bool {
    start
        .iter()
        .zip(shape)
        .zip(array_shape)
        .all(|((&start, &shape), &extent)| {
            start.checked_add(shape).is_some_and(|end| end <= extent)
        })
}

async fn retrieve_region(
    opened: &OpenedArray,
    store_uri: &str,
    array_path: &str,
    region: &ReadRegion,
    concurrent_target: usize,
) -> Result<Buffer, ArrowError> {
    match region {
        ReadRegion::Chunk(indices) => retrieve_chunk(opened, store_uri, array_path, indices).await,
        ReadRegion::ArraySubset { start, shape } => {
            retrieve_array_subset(
                opened,
                store_uri,
                array_path,
                start,
                shape,
                concurrent_target,
            )
            .await
        }
    }
}

/// Read a rectangular array subset, assembling all intersecting chunks in
/// C-order. The codec concurrency target encourages parallel reads; the
/// storage adapter enforces the loader-wide I/O limit.
async fn retrieve_array_subset(
    opened: &OpenedArray,
    store_uri: &str,
    array_path: &str,
    start: &[u64],
    shape: &[u64],
    concurrent_target: usize,
) -> Result<Buffer, ArrowError> {
    let subset = ArraySubset::new_with_start_shape(start.to_vec(), shape.to_vec()).map_err(|e| {
        ArrowError::InvalidArgumentError(format!(
            "invalid Zarr subset start={start:?} shape={shape:?} for {array_path} in {store_uri}: {e}"
        ))
    })?;
    let options = CodecOptions::default()
        .with_chunk_concurrent_minimum(1)
        .with_concurrent_target(concurrent_target);
    let bytes = opened.read_subset(&subset, &options)
        .await
        .map_err(|e| {
            ArrowError::ExternalError(Box::new(sedona_internal_datafusion_err!(
                "failed to retrieve subset start={start:?} shape={shape:?} from {array_path} in {store_uri}: {e}"
            )))
        })?;
    let raw = bytes.into_fixed().map_err(|_| {
        ArrowError::InvalidArgumentError(format!(
            "array {array_path} in {store_uri}: variable-length subset bytes are not supported"
        ))
    })?;
    Ok(Buffer::from_vec(raw.into_owned()))
}

/// Read one chunk's raw bytes out of an already-open array.
///
/// `chunk_indices` are on the grid the reader walks: the inner-chunk grid
/// of a sharded array, the chunk grid of any other. zarrs' subchunk read
/// falls through to a plain chunk read for an unsharded array, so there
/// is one path for both. Within a shard, reads of distinct inner chunks
/// proceed concurrently once the shard's index is cached; the first read
/// into a shard fetches the index while holding that shard's cache lock,
/// so the other reads of that shard wait for that one small ranged
/// request. Reads of other shards do not.
async fn retrieve_chunk(
    opened: &OpenedArray,
    store_uri: &str,
    array_path: &str,
    chunk_indices: &[u64],
) -> Result<Buffer, ArrowError> {
    let shards = opened.shard_cache(chunk_indices).map_err(|e| {
        ArrowError::ExternalError(Box::new(sedona_internal_datafusion_err!(
            "failed to find the shard of chunk {chunk_indices:?} in {array_path} in {store_uri}: {e}"
        )))
    })?;
    let bytes = opened
        .array
        .async_retrieve_subchunk_opt::<ArrayBytes<'static>>(
            &shards,
            chunk_indices,
            &CodecOptions::default(),
        )
        .await
        .map_err(|e| {
            ArrowError::ExternalError(Box::new(sedona_internal_datafusion_err!(
                "failed to retrieve chunk {chunk_indices:?} from {array_path} in {store_uri}: {e}"
            )))
        })?;
    let raw = bytes.into_fixed().map_err(|_| {
        ArrowError::InvalidArgumentError(format!(
            "array {array_path} in {store_uri}: variable-length chunk bytes are not supported"
        ))
    })?;
    Ok(Buffer::from_vec(raw.into_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sedona_raster::view_entries::{ViewEntries, ViewEntry};
    use std::sync::Arc;

    use sedona_schema::raster::BandDataType;
    use tempfile::TempDir;
    use zarrs::array::ArrayBuilder;
    use zarrs::array::{FillValue, data_type as zarr_dtype};
    use zarrs::group::GroupBuilder;
    use zarrs_filesystem::FilesystemStore;

    use crate::source_uri::ZarrAnchor;
    use sedona_raster::chunk::GDAL_CODEC;

    /// A band's `chunk.uri` and `sedona.zarr` codec for one chunk.
    fn chunk_anchor(store_uri: &str, array_path: &str, indices: &[u64]) -> (String, Codec) {
        let anchor = ZarrAnchor::chunk(store_uri, array_path, indices);
        (anchor.store_uri.clone(), anchor.codec())
    }

    /// A band's `chunk.uri` and `sedona.zarr` codec for a whole array.
    fn array_anchor(store_uri: &str, array_path: &str) -> (String, Codec) {
        let anchor = ZarrAnchor::array(store_uri, array_path);
        (anchor.store_uri.clone(), anchor.codec())
    }

    /// Build a Zarr group at `<tempdir>/store.zarr` containing one array
    /// `temperature` of UInt8 with shape [2, 3] and chunk shape [2, 3]
    /// (one chunk). Returns the store URI and array path.
    fn build_uint8_zarr(dir: &TempDir) -> (String, &'static str, Vec<u8>) {
        let store_path = dir.path().join("store.zarr");
        let store = Arc::new(FilesystemStore::new(&store_path).unwrap());

        // Root group metadata — Zarr v3 stores need this for
        // `Group::open(store, "/")` to succeed.
        GroupBuilder::new()
            .build(store.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();

        let array = ArrayBuilder::new(
            vec![2, 3],
            vec![2, 3],
            zarr_dtype::uint8(),
            FillValue::from(0u8),
        )
        .build(store.clone(), "/temperature")
        .unwrap();
        array.store_metadata().unwrap();

        let pixels: Vec<u8> = vec![10, 11, 12, 13, 14, 15];
        array.store_chunk(&[0, 0], pixels.clone()).unwrap();

        let store_uri = format!("file://{}", store_path.display());
        (store_uri, "temperature", pixels)
    }

    #[tokio::test]
    async fn zarr_loader_reads_uint8_chunk() {
        let tmp = TempDir::new().unwrap();
        let (store_uri, array_path, expected_pixels) = build_uint8_zarr(&tmp);
        let (uri, codec) = chunk_anchor(&store_uri, array_path, &[0, 0]);

        let loader = ZarrLoader::new();
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]),
            data_type: BandDataType::UInt8,
        };
        let result = loader.load(&[&req]).await.unwrap();
        assert_eq!(result[0].bytes.as_slice(), expected_pixels.as_slice());
    }

    #[tokio::test]
    async fn zarr_loader_materializes_a_full_array_across_chunks() {
        let tmp = TempDir::new().unwrap();
        let store_uri = build_two_array_zarr(&tmp);
        let (uri, codec) = array_anchor(&store_uri, "temperature");
        let shape = [2, 6];
        let view = ViewEntries::identity_for_shape(&shape);
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &shape,
            view: &view,
            data_type: BandDataType::UInt8,
        };

        let result = ZarrLoader::new().load(&[&req]).await.unwrap();
        assert_eq!(result[0].source_shape, shape);
        assert!(result[0].view.is_identity(&shape));
        assert_eq!(
            result[0].bytes.as_slice(),
            &[10, 11, 12, 20, 21, 22, 13, 14, 15, 23, 24, 25]
        );
    }

    #[tokio::test]
    async fn oversized_array_requires_a_smaller_read() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
        // Exactly 2 GiB of decoded pixels, one byte over the BinaryView limit.
        ArrayBuilder::new(vec![32768, 32768], vec![2, 2], zarr_dtype::uint16(), 0u16)
            .build(store, "/large")
            .unwrap()
            .store_metadata()
            .unwrap();
        let (uri, codec) = array_anchor(&format!("file://{}", tmp.path().display()), "large");
        let shape = [32768, 32768];
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &shape,
            view: &ViewEntries::identity_for_shape(&shape),
            data_type: BandDataType::UInt16,
        };
        let loader = ZarrLoader::new();
        let message = loader.load(&[&req]).await.unwrap_err().to_string();
        for detail in [
            "2147483647-byte BinaryView limit",
            "tile=True",
            "RS_LazyTile()",
        ] {
            assert!(message.contains(detail), "{message}");
        }

        let tile = RasterLoadRequest {
            view: &ViewEntries::identity_for_shape(&[2, 2]),
            ..req
        };
        let result = loader.load(&[&tile]).await.unwrap();
        assert_eq!(result[0].source_shape, [2, 2]);
        assert_eq!(result[0].bytes.as_slice(), &[0; 8]);
    }

    #[tokio::test]
    async fn zarr_loader_pushes_a_cross_chunk_view_into_the_array_read() {
        let tmp = TempDir::new().unwrap();
        let store_uri = build_two_array_zarr(&tmp);
        let (uri, codec) = array_anchor(&store_uri, "temperature");
        let view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 2,
            },
            ViewEntry {
                source_axis: 1,
                start: 2,
                step: 1,
                steps: 3,
            },
        ]);
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &[2, 6],
            view: &view,
            data_type: BandDataType::UInt8,
        };

        let result = ZarrLoader::new().load(&[&req]).await.unwrap();
        assert_eq!(result[0].bytes.as_slice(), &[12, 20, 21, 15, 23, 24]);
        assert_eq!(result[0].source_shape, [2, 3]);
        assert!(result[0].view.is_identity(&[2, 3]));
    }

    #[tokio::test]
    async fn zarr_loader_reads_empty_axis_with_start_past_array_extent() {
        let tmp = TempDir::new().unwrap();
        let (uri, codec) = array_anchor(&build_two_array_zarr(&tmp), "temperature");
        let view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 2,
            },
            ViewEntry {
                source_axis: 1,
                start: 10,
                step: 1,
                steps: 0,
            },
        ]);
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &[2, 6],
            view: &view,
            data_type: BandDataType::UInt8,
        };

        let result = ZarrLoader::new().load(&[&req]).await.unwrap();
        assert!(result[0].bytes.is_empty());
        assert_eq!(result[0].source_shape, [2, 0]);
        assert!(result[0].view.is_identity(&[2, 0]));
    }

    #[tokio::test]
    async fn zarr_loader_pushes_a_view_into_one_chunk() {
        let tmp = TempDir::new().unwrap();
        let store_uri = build_two_array_zarr(&tmp);
        let (uri, codec) = chunk_anchor(&store_uri, "temperature", &[0, 0]);
        let view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 2,
            },
            ViewEntry {
                source_axis: 1,
                start: 1,
                step: 1,
                steps: 2,
            },
        ]);
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &view,
            data_type: BandDataType::UInt8,
        };

        let result = ZarrLoader::new().load(&[&req]).await.unwrap();
        assert_eq!(result[0].bytes.as_slice(), &[11, 12, 14, 15]);
        assert_eq!(result[0].source_shape, [2, 2]);
        assert!(result[0].view.is_identity(&[2, 2]));
    }

    #[tokio::test]
    async fn chunk_crop_uses_rectangular_grid_origin() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
        let array = ArrayBuilder::new(
            [1, 7],
            r#"{"name":"rectangular","configuration":{"chunk_shape":[1,[2,3,2]]}}"#,
            zarr_dtype::uint8(),
            FillValue::from(0u8),
        )
        .build(store, "/pixels")
        .unwrap();
        array.store_metadata().unwrap();
        array
            .store_array_subset(&array.subset_all(), &[0u8, 1, 2, 3, 4, 5, 6])
            .unwrap();

        let store_uri = format!("file://{}", tmp.path().display());
        let loader = ZarrLoader::new();
        let (middle_chunk, middle_codec) = chunk_anchor(&store_uri, "pixels", &[0, 1]);
        let req = RasterLoadRequest {
            uri: &middle_chunk,
            codec: &middle_codec,
            dim_names: &["y", "x"],
            source_shape: &[1, 3],
            view: &ViewEntries::identity_for_shape(&[1, 3]),
            data_type: BandDataType::UInt8,
        };
        let result = loader.load(&[&req]).await.unwrap();
        assert_eq!(result[0].bytes.as_slice(), &[2, 3, 4]);

        let (uri, codec) = chunk_anchor(&store_uri, "pixels", &[0, 2]);
        let view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 1,
            },
            ViewEntry {
                source_axis: 1,
                start: 0,
                step: 1,
                steps: 1,
            },
        ]);
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &[1, 2],
            view: &view,
            data_type: BandDataType::UInt8,
        };
        let result = loader.load(&[&req]).await.unwrap();
        assert_eq!(result[0].bytes.as_slice(), &[5]);
    }

    #[tokio::test]
    async fn edge_chunk_load_excludes_fill_padding_for_identity_and_reversed_views() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
        let array = ArrayBuilder::new([3, 5], [2, 2], zarr_dtype::uint8(), 0u8)
            .build(store, "/pixels")
            .unwrap();
        array.store_metadata().unwrap();
        array
            .store_array_subset(&array.subset_all(), (1u8..=15).collect::<Vec<_>>())
            .unwrap();

        let store_uri = format!("file://{}", tmp.path().display());
        let loader = ZarrLoader::new();
        let (corner, corner_codec) = chunk_anchor(&store_uri, "pixels", &[1, 2]);
        let identity = ViewEntries::identity_for_shape(&[1, 1]);
        let corner_req = RasterLoadRequest {
            uri: &corner,
            codec: &corner_codec,
            dim_names: &["y", "x"],
            source_shape: &[1, 1],
            view: &identity,
            data_type: BandDataType::UInt8,
        };
        let result = loader.load(&[&corner_req]).await.unwrap();
        assert_eq!(result[0].bytes.as_slice(), &[15]);
        assert_eq!(result[0].source_shape, [1, 1]);

        let (edge, edge_codec) = chunk_anchor(&store_uri, "pixels", &[1, 1]);
        let reversed = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 1,
            },
            ViewEntry {
                source_axis: 1,
                start: 1,
                step: -1,
                steps: 2,
            },
        ]);
        let edge_req = RasterLoadRequest {
            uri: &edge,
            codec: &edge_codec,
            dim_names: &["y", "x"],
            source_shape: &[1, 2],
            view: &reversed,
            data_type: BandDataType::UInt8,
        };
        let result = loader.load(&[&edge_req]).await.unwrap();
        assert_eq!(result[0].bytes.as_slice(), &[13, 14]);
        assert_eq!(result[0].source_shape, [1, 2]);
        assert_eq!(result[0].view, reversed);
    }

    #[tokio::test]
    async fn array_names_with_uri_delimiters_select_the_requested_array() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
        for (name, pixel) in [("a", 10u8), ("a&b", 20), ("a+b", 19), ("a b", 8)] {
            let array = ArrayBuilder::new([1, 1], [1, 1], zarr_dtype::uint8(), 0u8)
                .build(store.clone(), &format!("/{name}"))
                .unwrap();
            array.store_metadata().unwrap();
            array.store_chunk(&[0, 0], vec![pixel]).unwrap();
        }
        let store_uri = format!("file://{}", tmp.path().display());
        let loader = ZarrLoader::new();
        for ((uri, codec), pixel) in [
            (array_anchor(&store_uri, "a&b"), 20),
            (chunk_anchor(&store_uri, "a&b", &[0, 0]), 20),
            (chunk_anchor(&store_uri, "a+b", &[0, 0]), 19),
            (chunk_anchor(&store_uri, "a b", &[0, 0]), 8),
        ] {
            let view = ViewEntries::identity_for_shape(&[1, 1]);
            let req = RasterLoadRequest {
                uri: &uri,
                codec: &codec,
                dim_names: &["y", "x"],
                source_shape: &[1, 1],
                view: &view,
                data_type: BandDataType::UInt8,
            };
            assert_eq!(
                loader.load(&[&req]).await.unwrap()[0].bytes.as_slice(),
                &[pixel]
            );
        }
    }

    /// A sharded array's anchor indexes an inner chunk: the bytes come
    /// back for that 2×2 block alone, not the 4×4 shard it sits in. The
    /// array has one shard; the second load reuses its index.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn zarr_loader_opens_an_array_once_under_concurrent_loads() {
        // Partitions loading chunks of one array at the same time (the
        // planner spreads a raster's rows over partitions) must not each
        // open it: the first call opens, the rest reuse the handle.
        let tmp = TempDir::new().unwrap();
        let (store_uri, array_path, pixels) = build_uint8_zarr(&tmp);
        let (uri, codec) = chunk_anchor(&store_uri, array_path, &[0, 0]);
        let loader = ZarrLoader::new();
        let loads = (0..8).map(|_| {
            let loader = loader.clone();
            let uri = uri.clone();
            let codec = codec.clone();
            tokio::spawn(async move {
                let req = RasterLoadRequest {
                    uri: &uri,
                    codec: &codec,
                    dim_names: &["y", "x"],
                    source_shape: &[2, 3],
                    view: &ViewEntries::identity_for_shape(&[2, 3]),
                    data_type: BandDataType::UInt8,
                };
                loader.load(&[&req]).await.unwrap()[0].bytes.clone()
            })
        });
        for loaded in futures::future::join_all(loads).await {
            assert_eq!(loaded.unwrap().as_slice(), pixels.as_slice());
        }
        let stats = loader.handle_stats();
        assert_eq!(stats.array_misses, 1, "{stats:?}");
        assert_eq!(stats.array_hits, 7, "{stats:?}");
        assert_eq!(stats.store_misses, 1, "{stats:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn range_reads_are_batched_within_the_io_budget() {
        use object_store::ObjectStoreExt;
        use object_store::memory::InMemory;
        use object_store::path::Path;
        use object_store::throttle::{ThrottleConfig, ThrottledStore};
        use zarrs_object_store::AsyncObjectStore;

        let memory = InMemory::new();
        memory
            .put(&Path::from("shard"), vec![0, 1, 2, 3, 4].into())
            .await
            .unwrap();
        let latency = Duration::from_millis(100);
        let storage = BudgetedStorage {
            inner: Arc::new(AsyncObjectStore::new(ThrottledStore::new(
                memory,
                ThrottleConfig {
                    wait_get_per_call: latency,
                    ..Default::default()
                },
            ))),
            budget: Arc::new(IoBudget::new(3)),
        };
        let key = StoreKey::new("shard").unwrap();
        let ranges = [4, 2, 1, 0, 3]
            .into_iter()
            .map(|i| ByteRange::FromStart(i, Some(1)));
        let start = tokio::time::Instant::now();
        let bytes: Vec<_> = storage
            .get_partial_many(&key, Box::new(ranges))
            .await
            .unwrap()
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            bytes.iter().map(|v| v[0]).collect::<Vec<_>>(),
            [4, 2, 1, 0, 3]
        );
        // Two batches of three and two ranges, each with a HEAD and a get_ranges.
        assert_eq!(start.elapsed(), 4 * latency);
        assert_eq!(storage.budget.io.peak_in_flight.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn canceled_storage_reads_release_io_budget() {
        use object_store::memory::InMemory;
        use object_store::throttle::{ThrottleConfig, ThrottledStore};
        use zarrs_object_store::AsyncObjectStore;

        let budget = Arc::new(IoBudget::new(1));
        let storage = BudgetedStorage {
            inner: Arc::new(AsyncObjectStore::new(ThrottledStore::new(
                InMemory::new(),
                ThrottleConfig {
                    wait_get_per_call: Duration::from_secs(60),
                    ..Default::default()
                },
            ))),
            budget: budget.clone(),
        };
        let key = StoreKey::new("pixels/c/0/0").unwrap();
        let mut read = Box::pin(storage.get(&key));
        assert!(futures::poll!(&mut read).is_pending());
        assert_eq!(budget.permits.available_permits(), 0);
        assert_eq!(budget.io.in_flight.load(Ordering::SeqCst), 1);
        drop(read);
        assert_eq!(budget.permits.available_permits(), 1);
        assert_eq!(budget.io.in_flight.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn canceled_array_opens_release_gate_entries() {
        use object_store::memory::InMemory;
        use object_store::throttle::{ThrottleConfig, ThrottledStore};

        let cache = HandleCache::new(1, Duration::from_secs(300), Arc::new(IoBudget::new(1)));
        let store = Arc::new(ThrottledStore::new(
            InMemory::new(),
            ThrottleConfig {
                wait_get_per_call: Duration::from_secs(60),
                ..Default::default()
            },
        ));
        lock(&cache.stores).insert("file://".into(), store);

        for i in 0..16 {
            let path = format!("/array{i}");
            let uri = "file:///review.zarr";
            let resolved = (cache.store(uri).unwrap(), store_prefix(uri).unwrap());
            let mut opening = Box::pin(cache.array(uri, resolved, &path));
            assert!(futures::poll!(&mut opening).is_pending());
            drop(opening);
        }

        assert_eq!(lock(&cache.arrays).len(), 0);
        assert_eq!(lock(&cache.opening).len(), 0);
    }

    /// Concurrent first reads of different shards share the opened array
    /// but fetch their shard indexes at the same time. Every store call
    /// waits 100 ms of paused (virtual) time, so a batch that fetched the
    /// 32 indexes one after another would take over 3.2 s.
    #[tokio::test(start_paused = true)]
    async fn cold_reads_of_different_shards_fetch_their_indexes_concurrently() {
        use object_store::ObjectStoreExt;
        use object_store::memory::InMemory;
        use object_store::path::Path;
        use object_store::throttle::{ThrottleConfig, ThrottledStore};

        // 32 shards of shape [4, 4] side by side, each four 2×2 inner chunks.
        let tmp = TempDir::new().unwrap();
        let filesystem = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
        let array = ArrayBuilder::new(
            vec![4, 128],
            vec![4, 4],
            zarr_dtype::uint8(),
            FillValue::from(0u8),
        )
        .dimension_names(Some(["y", "x"]))
        .subchunk_shape(vec![2, 2])
        .build(filesystem, "/sharded")
        .unwrap();
        array.store_metadata().unwrap();
        let memory = InMemory::new();
        let metadata = std::fs::read(tmp.path().join("sharded/zarr.json")).unwrap();
        memory
            .put(
                &Path::from("review.zarr/sharded/zarr.json"),
                metadata.into(),
            )
            .await
            .unwrap();
        for shard in 0..32u8 {
            let pixels: Vec<u8> = (0..16u8).map(|v| v + shard).collect();
            array.store_chunk(&[0, shard as u64], pixels).unwrap();
            let key = format!("sharded/c/0/{shard}");
            let bytes = std::fs::read(tmp.path().join(&key)).unwrap();
            memory
                .put(&Path::from(format!("review.zarr/{key}")), bytes.into())
                .await
                .unwrap();
        }
        let store = Arc::new(ThrottledStore::new(
            memory,
            ThrottleConfig {
                wait_get_per_call: Duration::from_millis(100),
                ..Default::default()
            },
        ));

        let loader = ZarrLoader::new();
        lock(&loader.handles.stores).insert("file://".into(), store);
        let start = tokio::time::Instant::now();
        let loads = (0..32u8).map(|shard| {
            let loader = loader.clone();
            tokio::spawn(async move {
                // Inner chunk (0, 2 * shard) is the first one of that shard.
                let (uri, codec) =
                    chunk_anchor("file:///review.zarr", "sharded", &[0, 2 * shard as u64]);
                let req = RasterLoadRequest {
                    uri: &uri,
                    codec: &codec,
                    dim_names: &["y", "x"],
                    source_shape: &[2, 2],
                    view: &ViewEntries::identity_for_shape(&[2, 2]),
                    data_type: BandDataType::UInt8,
                };
                let loaded = loader.load(&[&req]).await.unwrap()[0].bytes.clone();
                assert_eq!(loaded.as_slice(), [shard, shard + 1, shard + 4, shard + 5]);
            })
        });
        for load in futures::future::join_all(loads).await {
            load.unwrap();
        }
        let elapsed = start.elapsed();

        assert!(elapsed < Duration::from_secs(1), "{elapsed:?}");
        let stats = loader.handle_stats();
        assert_eq!(stats.array_misses, 1, "{stats:?}");
        assert_eq!(stats.array_hits, 31, "{stats:?}");
    }

    #[tokio::test]
    async fn zarr_loader_reads_one_inner_chunk_of_a_sharded_array() {
        let tmp = TempDir::new().unwrap();
        let store_path = tmp.path().join("store.zarr");
        let store = Arc::new(FilesystemStore::new(&store_path).unwrap());
        GroupBuilder::new()
            .build(store.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();
        let array = ArrayBuilder::new(
            vec![4, 4],
            vec![4, 4],
            zarr_dtype::uint8(),
            FillValue::from(0u8),
        )
        .dimension_names(Some(["y", "x"]))
        .subchunk_shape(vec![2, 2])
        .build(store.clone(), "/temperature")
        .unwrap();
        array.store_metadata().unwrap();
        // Pixel (y, x) holds 10*y + x.
        let pixels: Vec<u8> = (0..4u8)
            .flat_map(|y| (0..4u8).map(move |x| 10 * y + x))
            .collect();
        array.store_chunk(&[0, 0], pixels).unwrap();

        let store_uri = format!("file://{}", store_path.display());
        let (uri, codec) = chunk_anchor(&store_uri, "temperature", &[1, 0]);
        let loader = ZarrLoader::new();
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &[2, 2],
            view: &ViewEntries::identity_for_shape(&[2, 2]),
            data_type: BandDataType::UInt8,
        };
        for _ in 0..2 {
            let result = loader.load(&[&req]).await.unwrap();
            assert_eq!(result[0].bytes.as_slice(), &[20, 21, 30, 31]);
        }
        assert_eq!(loader.handle_stats().array_misses, 1);
    }

    #[tokio::test]
    async fn zarr_loader_errors_when_dtype_disagrees_with_array() {
        let tmp = TempDir::new().unwrap();
        let (store_uri, array_path, _) = build_uint8_zarr(&tmp);
        let (uri, codec) = chunk_anchor(&store_uri, array_path, &[0, 0]);

        let loader = ZarrLoader::new();
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]), // Array is UInt8 but the band claims Int16.
            data_type: BandDataType::Int16,
        };
        let err = loader.load(&[&req]).await.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("metadata claims") && (msg.contains("UInt8") || msg.contains("Int16")),
            "expected dtype-mismatch diagnostic, got: {msg}"
        );
    }

    #[tokio::test]
    async fn zarr_loader_errors_on_malformed_codec() {
        let loader = ZarrLoader::new();
        let codec = Codec::new(ZARR_CODEC, Default::default()); // no `array`
        let req = RasterLoadRequest {
            uri: "file:///tmp/foo.zarr",
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]),
            data_type: BandDataType::UInt8,
        };
        let err = loader.load(&[&req]).await.unwrap_err();
        assert!(
            err.to_string().contains("no `array`"),
            "expected missing-array diagnostic, got: {err}"
        );
    }

    #[tokio::test]
    async fn zarr_loader_errors_on_missing_array_path() {
        let tmp = TempDir::new().unwrap();
        let (store_uri, _, _) = build_uint8_zarr(&tmp);
        // Anchor a chunk against a non-existent array.
        let (uri, codec) = chunk_anchor(&store_uri, "nonexistent", &[0, 0]);

        let loader = ZarrLoader::new();
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]),
            data_type: BandDataType::UInt8,
        };
        let err = loader.load(&[&req]).await.unwrap_err();
        assert!(
            err.to_string().contains("/nonexistent") && err.to_string().contains(&store_uri),
            "expected diagnostic to name the missing array path and its store, got: {err}"
        );
    }

    #[tokio::test]
    async fn zarr_loader_errors_on_unsupported_scheme() {
        // `s3`/`http` are supported now; an unsupported scheme (e.g. `gs://`)
        // is rejected at store construction, without touching the network.
        let loader = ZarrLoader::new();
        let (uri, codec) = chunk_anchor("gs://bucket/foo.zarr", "temperature", &[0, 0]);
        let req = RasterLoadRequest {
            uri: &uri,
            codec: &codec,
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]),
            data_type: BandDataType::UInt8,
        };
        let err = loader.load(&[&req]).await.unwrap_err();
        assert!(
            err.to_string().contains("unsupported Zarr URI scheme"),
            "expected unsupported-scheme rejection, got: {err}"
        );
    }

    /// Two arrays, each shape `[2, 6]` chunked `[2, 3]` (two chunks apiece),
    /// every chunk holding distinct pixels: temperature chunks are 10..16
    /// and 20..26, pressure chunks are 30..36 and 40..46.
    fn build_two_array_zarr(dir: &TempDir) -> String {
        let store_path = dir.path().join("store.zarr");
        let store = Arc::new(FilesystemStore::new(&store_path).unwrap());
        GroupBuilder::new()
            .build(store.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();
        for (name, base) in [("temperature", 10u8), ("pressure", 30u8)] {
            let array = ArrayBuilder::new(
                vec![2, 6],
                vec![2, 3],
                zarr_dtype::uint8(),
                FillValue::from(0u8),
            )
            .build(store.clone(), &format!("/{name}"))
            .unwrap();
            array.store_metadata().unwrap();
            array
                .store_chunk(&[0, 0], (base..base + 6).collect::<Vec<u8>>())
                .unwrap();
            array
                .store_chunk(&[0, 1], (base + 10..base + 16).collect::<Vec<u8>>())
                .unwrap();
        }
        format!("file://{}", store_path.display())
    }

    #[test]
    fn anchor_plan_dedupes_stores_and_arrays() {
        let anchors = [
            chunk_anchor("file:///a.zarr", "t", &[0, 0]),
            chunk_anchor("file:///a.zarr", "t", &[0, 1]),
            chunk_anchor("file:///a.zarr", "/p", &[0, 0]),
            chunk_anchor("file:///b.zarr", "t", &[0, 0]),
            array_anchor("file:///a.zarr", "t"),
        ];
        let plan =
            AnchorPlan::build(anchors.iter().map(|(uri, codec)| (uri.as_str(), codec))).unwrap();
        assert_eq!(plan.stores, vec!["file:///a.zarr", "file:///b.zarr"]);
        assert_eq!(
            plan.arrays,
            vec![
                (0, "/t".to_string()),
                (0, "/p".to_string()),
                (1, "/t".to_string())
            ]
        );
        assert_eq!(
            plan.requests,
            vec![
                PlannedAnchor {
                    array: 0,
                    chunk_indices: Some(vec![0, 0])
                },
                PlannedAnchor {
                    array: 0,
                    chunk_indices: Some(vec![0, 1])
                },
                PlannedAnchor {
                    array: 1,
                    chunk_indices: Some(vec![0, 0])
                },
                PlannedAnchor {
                    array: 2,
                    chunk_indices: Some(vec![0, 0])
                },
                PlannedAnchor {
                    array: 0,
                    chunk_indices: None
                },
            ]
        );
    }

    #[test]
    fn load_plan_rejects_malformed_anchor() {
        let codec = Codec::new(GDAL_CODEC, Default::default());
        let err = AnchorPlan::build([("file:///a.zarr", &codec)]).unwrap_err();
        assert!(err.to_string().contains("not a Zarr codec"), "{err}");
    }

    #[test]
    fn with_concurrency_clamps_to_at_least_one() {
        assert_eq!(ZarrLoader::new().concurrency(), DEFAULT_LOAD_CONCURRENCY);
        assert_eq!(ZarrLoader::new().with_concurrency(0).concurrency(), 1);
        assert_eq!(ZarrLoader::new().with_concurrency(3).concurrency(), 3);
        assert_eq!(
            ZarrLoader::new()
                .with_concurrency(3)
                .budget
                .permits
                .available_permits(),
            3
        );
    }

    /// Eight concurrent calls on clones of one loader with a budget of two
    /// never have more than two chunk reads in flight between them.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_loads_share_one_io_budget() {
        let tmp = TempDir::new().unwrap();
        let store_uri = build_two_array_zarr(&tmp);
        let uris = two_array_uris(&store_uri);
        let loader = ZarrLoader::new().with_concurrency(2);

        let mut tasks = Vec::new();
        for _ in 0..8 {
            let loader = loader.clone();
            let uris = uris.clone();
            tasks.push(tokio::spawn(async move {
                load_two_arrays(&loader, &uris).await
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }

        let peak = loader.peak_in_flight();
        assert!((1..=2).contains(&peak), "peak in flight {peak}");
    }

    #[tokio::test]
    async fn zarr_loader_batches_requests_across_arrays_and_chunks() {
        let tmp = TempDir::new().unwrap();
        let store_uri = build_two_array_zarr(&tmp);
        let view = ViewEntries::identity_for_shape(&[2, 3]);
        let uris = [
            chunk_anchor(&store_uri, "temperature", &[0, 0]),
            chunk_anchor(&store_uri, "pressure", &[0, 1]),
            chunk_anchor(&store_uri, "temperature", &[0, 1]),
            chunk_anchor(&store_uri, "pressure", &[0, 0]),
            // Duplicate anchor: must come back with the same bytes, shared.
            chunk_anchor(&store_uri, "temperature", &[0, 0]),
        ];
        let reqs: Vec<RasterLoadRequest> = uris
            .iter()
            .map(|(uri, codec)| RasterLoadRequest {
                uri,
                codec,
                dim_names: &["y", "x"],
                source_shape: &[2, 3],
                view: &view,
                data_type: BandDataType::UInt8,
            })
            .collect();
        let req_refs: Vec<&RasterLoadRequest> = reqs.iter().collect();
        let expected: [Vec<u8>; 5] = [
            (10..16).collect(),
            (40..46).collect(),
            (20..26).collect(),
            (30..36).collect(),
            (10..16).collect(),
        ];

        // Serial and fanned-out must agree, and both must preserve request order.
        for concurrency in [1, DEFAULT_LOAD_CONCURRENCY] {
            let results = ZarrLoader::new()
                .with_concurrency(concurrency)
                .load(&req_refs)
                .await
                .unwrap();
            assert_eq!(results.len(), 5);
            for (i, (result, want)) in results.iter().zip(&expected).enumerate() {
                assert_eq!(
                    result.bytes.as_slice(),
                    want.as_slice(),
                    "request {i} at concurrency {concurrency}"
                );
            }
            assert_eq!(
                results[0].bytes.as_ptr(),
                results[4].bytes.as_ptr(),
                "duplicate anchors must share one loaded buffer"
            );
        }
    }

    #[tokio::test]
    async fn zarr_loader_batch_fails_when_any_request_dtype_disagrees() {
        let tmp = TempDir::new().unwrap();
        let store_uri = build_two_array_zarr(&tmp);
        let view = ViewEntries::identity_for_shape(&[2, 3]);
        let (good, good_codec) = chunk_anchor(&store_uri, "temperature", &[0, 0]);
        let (bad, bad_codec) = chunk_anchor(&store_uri, "pressure", &[0, 0]);
        let reqs = [
            RasterLoadRequest {
                uri: &good,
                codec: &good_codec,
                dim_names: &["y", "x"],
                source_shape: &[2, 3],
                view: &view,
                data_type: BandDataType::UInt8,
            },
            RasterLoadRequest {
                uri: &bad,
                codec: &bad_codec,
                dim_names: &["y", "x"],
                source_shape: &[2, 3],
                view: &view,
                // Array is UInt8 but this band claims Int16.
                data_type: BandDataType::Int16,
            },
        ];
        let err = ZarrLoader::new()
            .load(&[&reqs[0], &reqs[1]])
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("metadata claims") && err.contains("/pressure"),
            "expected the dtype-mismatch diagnostic naming the array, got: {err}"
        );
    }

    fn two_array_uris(store_uri: &str) -> Vec<(String, Codec)> {
        vec![
            chunk_anchor(store_uri, "temperature", &[0, 0]),
            chunk_anchor(store_uri, "pressure", &[0, 1]),
        ]
    }

    async fn load_two_arrays(
        loader: &ZarrLoader,
        uris: &[(String, Codec)],
    ) -> Vec<RasterLoadResult> {
        let view = ViewEntries::identity_for_shape(&[2, 3]);
        let reqs: Vec<RasterLoadRequest> = uris
            .iter()
            .map(|(uri, codec)| RasterLoadRequest {
                uri,
                codec,
                dim_names: &["y", "x"],
                source_shape: &[2, 3],
                view: &view,
                data_type: BandDataType::UInt8,
            })
            .collect();
        let refs: Vec<&RasterLoadRequest> = reqs.iter().collect();
        loader.load(&refs).await.unwrap()
    }

    #[tokio::test]
    async fn zarr_loader_reuses_array_handles_across_calls() {
        let tmp = TempDir::new().unwrap();
        let store_uri = build_two_array_zarr(&tmp);
        let uris = two_array_uris(&store_uri);
        let loader = ZarrLoader::new();

        // Both arrays of the batch read through one lookup of their store.
        let first = load_two_arrays(&loader, &uris).await;
        assert_eq!(
            loader.handle_stats(),
            HandleStats {
                store_hits: 0,
                store_misses: 1,
                array_hits: 0,
                array_misses: 2,
            }
        );

        // A batch of cached arrays still looks up their store once: the
        // cache is keyed on the store client.
        let second = load_two_arrays(&loader, &uris).await;
        assert_eq!(
            loader.handle_stats(),
            HandleStats {
                store_hits: 1,
                store_misses: 1,
                array_hits: 2,
                array_misses: 2,
            }
        );
        for (a, b) in first.iter().zip(&second) {
            assert_eq!(a.bytes.as_slice(), b.bytes.as_slice());
        }

        // A clone shares the handles rather than starting its own.
        let clone = loader.clone();
        load_two_arrays(&clone, &uris).await;
        assert_eq!(loader.handle_stats().array_hits, 4);
        assert_eq!(loader.handle_stats().array_misses, 2);

        // A second group under the same scheme and authority (`file://`)
        // shares the store client: its arrays are new opens, the client
        // is not rebuilt.
        let other = TempDir::new().unwrap();
        let other_uris = two_array_uris(&build_two_array_zarr(&other));
        load_two_arrays(&loader, &other_uris).await;
        assert_eq!(loader.handle_stats().store_misses, 1);
        assert_eq!(loader.handle_stats().store_hits, 3);
        assert_eq!(loader.handle_stats().array_misses, 4);
    }

    #[tokio::test]
    async fn zarr_loader_reopens_arrays_once_the_handle_ttl_expires() {
        let tmp = TempDir::new().unwrap();
        let store_uri = build_two_array_zarr(&tmp);
        let uris = two_array_uris(&store_uri);
        let loader = ZarrLoader::new().with_array_handle_ttl(Duration::ZERO);

        load_two_arrays(&loader, &uris).await;
        load_two_arrays(&loader, &uris).await;
        // Arrays are re-opened; the store client has no TTL and is kept.
        assert_eq!(
            loader.handle_stats(),
            HandleStats {
                store_hits: 1,
                store_misses: 1,
                array_hits: 0,
                array_misses: 4,
            }
        );
    }

    #[tokio::test]
    async fn zarr_loader_bounds_the_number_of_kept_array_handles() {
        let tmp = TempDir::new().unwrap();
        let store_uri = build_two_array_zarr(&tmp);
        let uris = two_array_uris(&store_uri);
        // Room for one array while every call touches two: each open evicts
        // the other, so nothing is ever reused. Zero clamps to one.
        let loader = ZarrLoader::new().with_array_handle_capacity(0);

        load_two_arrays(&loader, &uris).await;
        load_two_arrays(&loader, &uris).await;
        assert_eq!(
            loader.handle_stats(),
            HandleStats {
                store_hits: 1,
                store_misses: 1,
                array_hits: 0,
                array_misses: 4,
            }
        );
    }
}
