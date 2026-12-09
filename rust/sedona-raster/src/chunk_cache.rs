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

//! Session-scoped cache of loaded OutDb band bytes.
//!
//! [`RasterChunkCache`] is the interface `RS_EnsureLoaded` caches through.
//! Before dispatching to a loader it looks each OutDb band up by
//! [`ChunkKey`] — the band's `outdb_uri` plus its data type — and
//! afterwards it stores what the loader returned, as the bytes and the
//! source shape they are laid out in. A Zarr anchor URI names one chunk
//! and a GDAL URI names one band, so the unit cached is the unit loaded.
//! The requesting band's own view is re-applied by the caller on a hit,
//! which is why only whole-source ("unresolved") results belong here: the
//! caller checks that before inserting.
//!
//! [`InMemoryChunkCache`] is what a `SedonaContext` builds, and the rest
//! of this page describes it. [`NoChunkCache`] keeps nothing, for a
//! session built without a cache. A tier that keeps evicted entries on
//! local disk (DataFusion's `DiskManager` would be the natural home) or in
//! an object store would implement the same trait: a hit may hand back
//! bytes read from anywhere, and such a tier evicts by plain byte LRU,
//! since nothing outside memory is refcounted. It only pays off where the
//! tier is faster than the store the loader reads from, so it would be
//! opt-in.
//!
//! # Zero-copy hits
//!
//! A hit hands back a zero-copy buffer over the cached [`Buffer`]'s
//! allocation. The raster builder attaches it as a shared data block of
//! the output `BinaryView` column, so a hit costs no pixel copy and every
//! downstream operator that keeps view blocks shared keeps sharing it.
//!
//! # Idle versus shared entries
//!
//! Because hits share the allocation, evicting an entry only frees memory
//! when the cache is its last holder. An entry with a buffer outstanding
//! is *shared* with some in-flight batch, costs the cache nothing extra,
//! and is by definition hot; an entry with none outstanding is *idle* —
//! it is what the budget counts and what eviction removes.
//!
//! The cache learns about a release when it happens, rather than finding
//! idle entries by scanning refcounts. Every buffer it hands out — on a
//! hit and as an insert's return value — is built with
//! [`Buffer::from_custom_allocation`] over the bytes the cache keeps, and
//! its owner is a lease: the entry's key and identity, a weak reference
//! back to the cache, and a clone of the stored bytes. Arrow clones of a
//! leased buffer (a slice, a `BinaryView` data block) share the one
//! lease, so the lease drops exactly when the last clone does. The drop
//! decrements the entry's lease count; at zero the entry's bytes join the
//! idle total and idle entries are evicted down to the budget there and
//! then, on the dropping thread. The idle index holds the key and entry
//! identity of every idle entry, including entries with zero capacity, in
//! the same LRU order as the entries map. Taking a first lease removes the
//! index record. A release moves the entry at its key to the most recently
//! used end of both lists if the entry is idle afterwards, even when a
//! stale identity leaves the replacement's lease count unchanged.
//! Eviction checks each candidate's identity and lease count and walks
//! only the idle index, regardless of the number of shared entries.
//!
//! Stored and incoming buffers can themselves be leases on this cache.
//! Discarded buffers are dropped only after releasing the cache lock, on
//! eviction, replacement, clear, and when an existing entry wins an
//! insert. Their destructors can then safely take the lock to release a
//! lease. A lease keeps its bytes readable even after its entry is gone.
//!
//! This is also why the structure is a plain map and LRU list rather than
//! an off-the-shelf cache: a weigher fixed at insert time cannot see
//! leases, so evicting a shared entry would look like progress and free
//! nothing.
//!
//! # Identity and staleness
//!
//! The key is the URI and the data type; the entry also records the source
//! shape and source-order dimension names the bytes were laid out over,
//! and a lookup only counts as a hit when those match the requesting band
//! (a stale entry is a miss, and an insert with a different layout replaces
//! it). The `outdb_format` is not part of the key: two loaders registered
//! for the same URI string would alias, which no in-tree loader does.
//! Bytes behind a URI are assumed not to change for the life of the
//! session. A store rewritten under a running session serves the old bytes
//! until the entry is evicted; `SET sedona.raster.cache_max_bytes = 0`
//! (then back) or [`RasterChunkCache::clear`] drops everything.
//!
//! # Accounting
//!
//! With a [`MemoryPool`], each cached allocation is claimed via
//! [`Buffer::claim`] so the pool charges it until the allocation is
//! actually freed — when the last holder drops, not when the cache
//! evicts. Before inserting, the cache checks the pool's remaining room
//! and skips the insert if it would exceed the pool's capacity.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use arrow_buffer::{Buffer, MemoryPool, alloc::Allocation};
use lru::LruCache;
use sedona_schema::raster::BandDataType;

/// What `RS_EnsureLoaded` caches loaded OutDb bytes through; see the
/// [module docs](self) for what is stored and why.
///
/// One instance serves every partition and call of a session, so each
/// method takes `&self` and must tolerate concurrent callers. Nothing here
/// can fail: a load never fails because of its cache.
pub trait RasterChunkCache: Send + Sync + fmt::Debug {
    /// The entry for `key`, if one is held. The bytes may share the cached
    /// allocation, and the lookup may promote the entry.
    fn get(&self, key: &ChunkKey) -> Option<CachedChunk>;

    /// Store each chunk under its key and return, in order, the buffer the
    /// caller should use from now on: the cached one where the entry was
    /// stored, so that the caller's output and the cache share a single
    /// allocation, and the caller's own bytes unchanged where it was not.
    /// All of a load's results arrive together so an implementation can
    /// account for them once.
    fn insert_batch(&self, entries: Vec<(ChunkKey, CachedChunk)>) -> Vec<Buffer>;

    /// [`Self::insert_batch`] for one entry.
    fn insert(&self, key: ChunkKey, chunk: CachedChunk) -> Buffer {
        self.insert_batch(vec![(key, chunk)])
            .pop()
            .expect("one buffer per entry")
    }

    /// The budget, in bytes, for entries only the cache holds. Zero means
    /// the cache is disabled.
    fn max_bytes(&self) -> usize;

    /// Change the budget. `sedona.raster.cache_max_bytes` reaches the cache
    /// through here before every load, so a `SET` applies live: lowering
    /// the budget evicts down to the new value, and zero clears the cache
    /// and disables it until raised again.
    fn set_max_bytes(&self, max_bytes: usize);

    /// Evict idle entries down to the budget. A release already evicts as
    /// it happens, so no caller needs to run this before a load; it
    /// remains as an explicit checkpoint for a caller that wants the
    /// budget enforced at a particular point.
    fn trim(&self);

    /// Drop every entry. Bytes shared with in-flight batches live on until
    /// those batches drop.
    fn clear(&self);

    /// Counters and a snapshot of what is held.
    fn stats(&self) -> ChunkCacheStats;
}

/// Identity of a cached load: the band's `outdb_uri` and data type. The
/// data type is defensive — a URI identifies its bytes, but a mismatched
/// dtype request must never alias an entry.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ChunkKey {
    pub uri: String,
    pub data_type: BandDataType,
}

/// A cached whole-source load: the bytes, the shape they are laid out in,
/// and the source-order dimension names that shape is over. The view is
/// deliberately absent; the requesting band's own view is re-applied on a
/// hit.
#[derive(Debug, Clone, PartialEq)]
pub struct CachedChunk {
    pub bytes: Buffer,
    pub source_shape: Vec<i64>,
    pub dim_names: Vec<String>,
}

impl CachedChunk {
    /// Whether `other` describes the same layout: shape, dimension order
    /// and byte count. Bytes are not compared.
    pub fn same_layout(&self, other: &CachedChunk) -> bool {
        self.source_shape == other.source_shape
            && self.dim_names == other.dim_names
            && self.bytes.len() == other.bytes.len()
    }
}

/// Counters and a snapshot of the cache's contents.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChunkCacheStats {
    /// Lookups that found an entry.
    pub hits: u64,
    /// Lookups that found nothing.
    pub misses: u64,
    /// Entries stored.
    pub inserts: u64,
    /// Inserts skipped: cache disabled, entry over budget, or pool full.
    pub skipped: u64,
    /// Entries removed: idle ones to make room, plus everything dropped
    /// by [`RasterChunkCache::clear`] or a budget of zero.
    pub evictions: u64,
    /// Entries currently held.
    pub entries: usize,
    /// Bytes of entries only the cache holds — what the budget counts.
    pub idle_bytes: usize,
    /// Bytes of entries some batch still references — the query's cost,
    /// not the cache's.
    pub shared_bytes: usize,
}

/// One held entry: the cached chunk plus its lease bookkeeping. The `id`
/// distinguishes this entry from a later one stored under the same key,
/// so a lease released after its entry was replaced does not count
/// against the replacement.
struct Entry {
    chunk: CachedChunk,
    id: u64,
    /// Buffers currently handed out over this entry's bytes.
    leases: usize,
}

struct Inner {
    /// All entries in most-recently-used order.
    entries: LruCache<ChunkKey, Entry>,
    /// The idle subset of `entries`, in the same order, mapping keys to
    /// entry ids. Eviction starts at the least-recently-used end here.
    idle: LruCache<ChunkKey, u64>,
    max_bytes: usize,
    evictions: u64,
    /// Running total of the weights of entries with no lease outstanding.
    idle_bytes: usize,
    /// Running total of the weights of entries with a lease outstanding.
    shared_bytes: usize,
    next_id: u64,
}

impl Inner {
    fn weight(chunk: &CachedChunk) -> usize {
        // Capacity, not length: that is what the allocation occupies and
        // what `Buffer::claim` charges.
        chunk.bytes.capacity()
    }

    /// Promote the entry and take a lease, updating both byte totals and
    /// the idle index on the first lease regardless of weight.
    fn take_lease(&mut self, key: &ChunkKey) -> Option<&Entry> {
        let entry = self.entries.get_mut(key)?;
        if entry.leases == 0 {
            self.idle.pop(key);
            let weight = Self::weight(&entry.chunk);
            self.idle_bytes -= weight;
            self.shared_bytes += weight;
        }
        entry.leases += 1;
        Some(entry)
    }

    /// Detach idle entries, least recently used first, until at least
    /// `needed` bytes are removed or the idle index is exhausted. The
    /// caller keeps their buffers alive until it has unlocked.
    fn evict_idle(&mut self, mut needed: usize, discarded: &mut Vec<Buffer>) {
        while needed > 0 {
            let Some((key, id)) = self.idle.pop_lru() else {
                break;
            };
            if let Some(entry) = self.entries.peek(&key)
                && entry.id == id
                && entry.leases == 0
            {
                needed = needed.saturating_sub(Self::weight(&entry.chunk));
                self.remove(&key, discarded);
            }
        }
    }

    /// Evict idle entries down to the budget.
    fn trim(&mut self, discarded: &mut Vec<Buffer>) {
        self.evict_idle(self.idle_bytes.saturating_sub(self.max_bytes), discarded);
    }

    /// Record a release: the entry stored under `key` as `id` has one
    /// fewer buffer outstanding. At zero the entry goes idle and the
    /// budget is enforced straight away. Any entry at `key` is promoted,
    /// even if the release leaves its lease count unchanged.
    fn release(&mut self, key: &ChunkKey, id: u64, discarded: &mut Vec<Buffer>) {
        let Some(entry) = self.entries.get_mut(key) else {
            return;
        };
        if entry.id != id || entry.leases == 0 {
            if entry.leases == 0 {
                self.idle.promote(key);
            }
            return;
        }
        entry.leases -= 1;
        if entry.leases > 0 {
            return;
        }
        let weight = Self::weight(&entry.chunk);
        let id = entry.id;
        self.shared_bytes -= weight;
        self.idle_bytes += weight;
        self.idle.put(key.clone(), id);
        self.trim(discarded);
    }

    /// Detach the entry for `key`, if any, adjusting the byte totals and
    /// deferring the buffer's drop until after unlocking.
    fn remove(&mut self, key: &ChunkKey, discarded: &mut Vec<Buffer>) {
        let Some(entry) = self.entries.pop(key) else {
            return;
        };
        let weight = Self::weight(&entry.chunk);
        discarded.push(entry.chunk.bytes);
        if entry.leases == 0 {
            self.idle.pop(key);
            self.idle_bytes -= weight;
        } else {
            self.shared_bytes -= weight;
        }
        self.evictions += 1;
    }

    /// Reset all bookkeeping and return the entries for drop outside the lock.
    fn clear(&mut self) -> LruCache<ChunkKey, Entry> {
        let entries = std::mem::replace(&mut self.entries, LruCache::unbounded());
        self.idle.clear();
        self.idle_bytes = 0;
        self.shared_bytes = 0;
        self.evictions += entries.len() as u64;
        entries
    }
}

/// A Vec also drops the remaining buffers if a destructor panics. The
/// detached LruCache's destructor would stop at the first panic.
fn drop_entries(entries: LruCache<ChunkKey, Entry>) {
    let buffers: Vec<_> = entries
        .into_iter()
        .map(|(_, entry)| entry.chunk.bytes)
        .collect();
    drop(buffers);
}

/// The owner of a buffer the cache hands out, built with
/// [`Buffer::from_custom_allocation`] over the stored bytes. It keeps
/// those bytes alive — including the memory pool's charge on them — past
/// the entry's own eviction or replacement, and its drop is the release
/// the cache counts: Arrow clones of the buffer share the one lease, so
/// it drops when the last clone does.
struct Lease {
    key: ChunkKey,
    id: u64,
    /// A clone of the stored buffer, kept only to keep its allocation
    /// alive; never read.
    _bytes: Buffer,
    inner: Weak<Mutex<Inner>>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.upgrade() {
            let mut discarded = Vec::new();
            lock(&inner).release(&self.key, self.id, &mut discarded);
        }
    }
}

/// The in-memory [`RasterChunkCache`]: an LRU map of whole-source entries
/// whose budget counts only the entries that no batch still references,
/// each allocation charged to an optional [`MemoryPool`]. See the
/// [module docs](self).
pub struct InMemoryChunkCache {
    inner: Arc<Mutex<Inner>>,
    pool: Option<Arc<dyn MemoryPool>>,
    hits: AtomicU64,
    misses: AtomicU64,
    inserts: AtomicU64,
    skipped: AtomicU64,
}

impl InMemoryChunkCache {
    /// A cache holding up to `max_bytes` of idle entries. Zero disables
    /// it: every lookup misses and nothing is stored.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                entries: LruCache::unbounded(),
                idle: LruCache::unbounded(),
                max_bytes,
                evictions: 0,
                idle_bytes: 0,
                shared_bytes: 0,
                next_id: 0,
            })),
            pool: None,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            inserts: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
        }
    }

    /// Charge cached allocations to `pool` for as long as they live, and
    /// skip inserts the pool has no room for.
    pub fn with_memory_pool(mut self, pool: Arc<dyn MemoryPool>) -> Self {
        self.pool = Some(pool);
        self
    }

    /// Build the buffer handed out for `entry`: a zero-copy view of the
    /// stored bytes whose owner is a lease on the entry. Callers hold the
    /// cache lock and have already counted the lease.
    fn leased_buffer(&self, key: &ChunkKey, entry: &Entry) -> Buffer {
        let stored = &entry.chunk.bytes;
        let owner: Arc<dyn Allocation> = Arc::new(Lease {
            key: key.clone(),
            id: entry.id,
            _bytes: stored.clone(),
            inner: Arc::downgrade(&self.inner),
        });
        // SAFETY: the lease owns a clone of the stored buffer, so the
        // allocation behind `stored` outlives every buffer built over it:
        // the lease is dropped only when the last such buffer is, and its
        // own clone drops after that.
        let ptr = std::ptr::NonNull::new(stored.as_ptr() as *mut u8)
            .unwrap_or(std::ptr::NonNull::dangling());
        unsafe { Buffer::from_custom_allocation(ptr, stored.len(), owner) }
    }
}

impl RasterChunkCache for InMemoryChunkCache {
    /// Promotes the entry to most recently used.
    fn get(&self, key: &ChunkKey) -> Option<CachedChunk> {
        let mut inner = lock(&self.inner);
        if inner.max_bytes == 0 {
            return None;
        }
        if let Some(entry) = inner.take_lease(key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(CachedChunk {
                source_shape: entry.chunk.source_shape.clone(),
                dim_names: entry.chunk.dim_names.clone(),
                bytes: self.leased_buffer(key, entry),
            })
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// A buffer is shrunk to its length first when nothing else holds it,
    /// since a decode may leave spare capacity and both the budget and the
    /// pool charge capacity.
    ///
    /// An insert is skipped, and its bytes handed back unchanged, when the
    /// cache is disabled, when the entry alone exceeds the budget, or when
    /// the memory pool has no room for it even after evicting idle entries.
    /// An existing entry for the key with the same layout wins over the new
    /// bytes; one with a different layout is stale and is replaced.
    ///
    /// The batch holds the lock across inserts unless it needs to drop
    /// removed entries to make room in the memory pool. After reacquiring
    /// the lock, admission rechecks the key, budget, and pool room.
    ///
    /// An incoming buffer that loses to an existing entry is also dropped
    /// after unlocking. If a later item needs pool room, the batch drops
    /// these buffers along with removed entries before rechecking the pool.
    fn insert_batch(&self, entries: Vec<(ChunkKey, CachedChunk)>) -> Vec<Buffer> {
        let mut out = Vec::with_capacity(entries.len());
        let mut discarded = Vec::new();
        let mut entries = entries.into_iter();
        let mut pending;
        // Unlock before dropping the current input, unprocessed inputs,
        // discarded buffers or leased outputs, including during unwind.
        let mut inner = lock(&self.inner);
        'next_entry: for input in &mut entries {
            pending = Some(input);
            let mut tried_pool_eviction = false;
            loop {
                let budget = inner.max_bytes;
                if budget == 0 {
                    break;
                }

                let (key, chunk) = pending.as_mut().expect("pending input");
                let key = &*key;
                if let Some(existing) = inner.entries.peek(key) {
                    if existing.chunk.same_layout(chunk) {
                        let entry = inner.take_lease(key).expect("existing entry");
                        out.push(self.leased_buffer(key, entry));
                        discarded.push(pending.take().expect("pending input").1.bytes);
                        continue 'next_entry;
                    }
                    inner.remove(key, &mut discarded);
                }

                chunk.bytes.shrink_to_fit();
                let weight = Inner::weight(chunk);
                if weight > budget {
                    break;
                }
                let over_budget = inner.idle_bytes.saturating_sub(budget - weight);
                inner.evict_idle(over_budget, &mut discarded);
                if let Some(pool) = &self.pool {
                    let room = pool_room(pool.as_ref());
                    if room < weight {
                        // Give back previous removals before selecting any
                        // additional victims. Eviction only frees pool room
                        // once the corresponding allocations are dropped.
                        if discarded.is_empty() && !tried_pool_eviction {
                            inner.evict_idle(weight - room, &mut discarded);
                            tried_pool_eviction = true;
                        }
                        if discarded.is_empty() {
                            break;
                        }
                        drop(inner);
                        discarded.clear();
                        inner = lock(&self.inner);
                        continue;
                    }
                    chunk.bytes.claim(pool.as_ref());
                }

                let id = inner.next_id;
                inner.next_id += 1;
                inner.shared_bytes += weight;
                let (key, chunk) = pending.take().expect("pending input");
                // The key was absent or its stale entry was detached above.
                inner.entries.put(
                    key.clone(),
                    Entry {
                        chunk,
                        id,
                        leases: 1,
                    },
                );
                let entry = inner.entries.peek(&key).expect("inserted entry");
                out.push(self.leased_buffer(&key, entry));
                self.inserts.fetch_add(1, Ordering::Relaxed);
                continue 'next_entry;
            }
            self.skipped.fetch_add(1, Ordering::Relaxed);
            out.push(pending.take().expect("pending input").1.bytes);
        }
        drop(inner);
        out
    }

    fn max_bytes(&self) -> usize {
        lock(&self.inner).max_bytes
    }

    fn set_max_bytes(&self, max_bytes: usize) {
        let mut discarded = Vec::new();
        let mut inner = lock(&self.inner);
        inner.max_bytes = max_bytes;
        if max_bytes == 0 {
            let entries = inner.clear();
            drop(inner);
            drop_entries(entries);
        } else {
            inner.trim(&mut discarded);
        }
    }

    /// Idle entries over the budget go, least recently used first.
    /// Releases already keep the idle total at the budget, so this is a
    /// checkpoint rather than the mechanism.
    fn trim(&self) {
        let mut discarded = Vec::new();
        let mut inner = lock(&self.inner);
        if inner.max_bytes > 0 {
            inner.trim(&mut discarded);
        }
    }

    fn clear(&self) {
        let entries = lock(&self.inner).clear();
        drop_entries(entries);
    }

    /// The idle and shared byte counts are the running totals the leases
    /// maintain, read under the lock.
    fn stats(&self) -> ChunkCacheStats {
        let inner = lock(&self.inner);
        ChunkCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            inserts: self.inserts.load(Ordering::Relaxed),
            skipped: self.skipped.load(Ordering::Relaxed),
            evictions: inner.evictions,
            entries: inner.entries.len(),
            idle_bytes: inner.idle_bytes,
            shared_bytes: inner.shared_bytes,
        }
    }
}

impl fmt::Debug for InMemoryChunkCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InMemoryChunkCache")
            .field("max_bytes", &self.max_bytes())
            .field("pool", &self.pool.is_some())
            .field("stats", &self.stats())
            .finish()
    }
}

/// A [`RasterChunkCache`] that keeps nothing: every lookup misses, every
/// insert hands the caller's bytes straight back, the budget reads as zero
/// and setting it changes nothing, and the counters stay at zero. A loader
/// config built without a cache carries one, so `RS_EnsureLoaded` never
/// branches on whether a session has a cache.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoChunkCache;

impl RasterChunkCache for NoChunkCache {
    fn get(&self, _key: &ChunkKey) -> Option<CachedChunk> {
        None
    }

    fn insert_batch(&self, entries: Vec<(ChunkKey, CachedChunk)>) -> Vec<Buffer> {
        entries.into_iter().map(|(_, chunk)| chunk.bytes).collect()
    }

    fn max_bytes(&self) -> usize {
        0
    }

    fn set_max_bytes(&self, _max_bytes: usize) {}

    fn trim(&self) {}

    fn clear(&self) {}

    fn stats(&self) -> ChunkCacheStats {
        ChunkCacheStats::default()
    }
}

/// Bytes the pool can still take. Computed from `capacity` and `used`
/// rather than `MemoryPool::available`, which some adapters (DataFusion's)
/// report as `isize::MIN` when an unbounded capacity does not fit an
/// `isize`.
fn pool_room(pool: &dyn MemoryPool) -> usize {
    pool.capacity().saturating_sub(pool.used())
}

/// Pool hooks run between cache updates, and unwinding unlocks before
/// dropping buffers. The bookkeeping is safe to use after such a panic.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::Duration;

    fn key(name: &str) -> ChunkKey {
        ChunkKey {
            uri: name.to_string(),
            data_type: BandDataType::UInt8,
        }
    }

    fn chunk(len: usize) -> CachedChunk {
        CachedChunk {
            bytes: Buffer::from_vec(vec![7u8; len]),
            source_shape: vec![len as i64],
            dim_names: vec!["x".to_string()],
        }
    }

    fn assert_completes(f: impl FnOnce() + Send + 'static) {
        let (done, completed) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            f();
            let _ = done.send(());
        });
        if let Err(RecvTimeoutError::Timeout) = completed.recv_timeout(Duration::from_secs(5)) {
            panic!("cache operation timed out");
        }
        worker.join().unwrap();
    }

    #[test]
    fn hit_shares_the_cached_allocation() {
        let cache = InMemoryChunkCache::new(1024);
        let stored = cache.insert(key("a"), chunk(100));
        let hit = cache.get(&key("a")).expect("hit");
        assert_eq!(hit.bytes.as_ptr(), stored.as_ptr());
        assert_eq!(hit.source_shape, vec![100]);
        assert_eq!(hit.dim_names, vec!["x".to_string()]);
        assert!(cache.get(&key("b")).is_none());
        let stats = cache.stats();
        assert_eq!((stats.hits, stats.misses, stats.inserts), (1, 1, 1));
        // `stored` and `hit` are still alive, so the entry is shared.
        assert_eq!(stats.shared_bytes, 100);
        assert_eq!(stats.idle_bytes, 0);
        drop(stored);
        drop(hit);
        assert_eq!(cache.stats().idle_bytes, 100);
    }

    #[test]
    fn a_disabled_cache_stores_nothing_and_never_hits() {
        let cache = InMemoryChunkCache::new(0);
        let c = chunk(10);
        let ptr = c.bytes.as_ptr();
        let returned = cache.insert(key("a"), c);
        assert_eq!(returned.as_ptr(), ptr);
        assert!(cache.get(&key("a")).is_none());
        let stats = cache.stats();
        assert_eq!((stats.entries, stats.skipped, stats.misses), (0, 1, 0));
    }

    #[test]
    fn an_entry_over_the_whole_budget_is_skipped() {
        let cache = InMemoryChunkCache::new(50);
        cache.insert(key("big"), chunk(100));
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(cache.stats().skipped, 1);
    }

    #[test]
    fn eviction_takes_idle_entries_lru_first_and_leaves_shared_ones() {
        let cache = InMemoryChunkCache::new(300);
        for name in ["a", "b", "c"] {
            cache.insert(key(name), chunk(100));
        }
        // Hold `a` as a batch would. It is the least recently used entry
        // but shared, so it neither counts nor gets evicted; `d` fits
        // beside the 200 idle bytes of `b` and `c` without evicting.
        let held = cache.get(&key("a")).unwrap();
        cache.insert(key("d"), chunk(100));
        assert_eq!(cache.stats().evictions, 0);
        // `e` pushes idle bytes over budget: the idle LRU victim is `b`.
        cache.insert(key("e"), chunk(100));
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.get(&key("b")).is_none());
        for name in ["a", "c", "d", "e"] {
            assert!(cache.get(&key(name)).is_some(), "{name}");
        }

        // Once the holder drops, `a` is idle. The lookups above promoted
        // it, so touch the others to make it least recently used again.
        drop(held);
        for name in ["c", "d", "e"] {
            cache.get(&key(name));
        }
        // 400 idle bytes plus `f` need 200 freed: `a` then `c`.
        cache.insert(key("f"), chunk(100));
        assert_eq!(cache.stats().evictions, 3);
        assert!(cache.get(&key("a")).is_none());
        assert!(cache.get(&key("c")).is_none());
        assert_eq!(cache.stats().idle_bytes, 300);
    }

    #[test]
    fn shared_entries_do_not_count_against_the_budget() {
        let cache = InMemoryChunkCache::new(200);
        let held_a = cache.insert(key("a"), chunk(100));
        let held_b = cache.insert(key("b"), chunk(100));
        // Both are shared, so a third fits without evicting either.
        cache.insert(key("c"), chunk(100));
        let stats = cache.stats();
        assert_eq!(stats.entries, 3);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.shared_bytes, 200);
        assert_eq!(stats.idle_bytes, 100);
        drop(held_a);
        drop(held_b);
        // Now 300 idle bytes sit over a 200 budget; the next insert trims.
        cache.insert(key("d"), chunk(100));
        assert_eq!(cache.stats().idle_bytes, 200);
    }

    #[test]
    fn trim_evicts_idle_bytes_over_budget_without_an_insert() {
        let cache = InMemoryChunkCache::new(200);
        let held: Vec<Buffer> = ["a", "b", "c"]
            .into_iter()
            .map(|name| cache.insert(key(name), chunk(100)))
            .collect();
        // Nothing to trim while a batch holds everything.
        cache.trim();
        assert_eq!(cache.stats().entries, 3);
        drop(held);
        cache.trim();
        let stats = cache.stats();
        assert_eq!(stats.entries, 2);
        assert_eq!(stats.idle_bytes, 200);
        assert!(cache.get(&key("a")).is_none(), "LRU idle entry went first");
    }

    #[test]
    fn lowering_the_budget_evicts_and_zero_clears() {
        let cache = InMemoryChunkCache::new(300);
        for name in ["a", "b", "c"] {
            cache.insert(key(name), chunk(100));
        }
        cache.set_max_bytes(150);
        assert_eq!(cache.stats().entries, 1);
        assert!(cache.get(&key("c")).is_some());
        cache.set_max_bytes(0);
        assert_eq!(cache.stats().entries, 0);
        assert!(cache.get(&key("c")).is_none());
        cache.set_max_bytes(300);
        cache.insert(key("z"), chunk(10));
        assert!(cache.get(&key("z")).is_some());
    }

    #[test]
    fn an_existing_entry_with_the_same_layout_wins_over_a_duplicate_insert() {
        let cache = InMemoryChunkCache::new(1024);
        let stored = cache.insert(key("a"), chunk(10));
        let returned = cache.insert(key("a"), chunk(10));
        assert_eq!(returned.as_ptr(), stored.as_ptr());
        assert_eq!(cache.stats().inserts, 1);
    }

    #[test]
    fn an_existing_entry_with_a_different_layout_is_replaced() {
        let cache = InMemoryChunkCache::new(1024);
        let old = cache.insert(key("a"), chunk(12));
        // Same URI and dtype, same byte count, transposed layout: the new
        // bytes must win and the stale entry must go, even while held.
        let transposed = CachedChunk {
            bytes: Buffer::from_vec(vec![1u8; 12]),
            source_shape: vec![3, 4],
            dim_names: vec!["y".to_string(), "x".to_string()],
        };
        let new_ptr = transposed.bytes.as_ptr();
        let returned = cache.insert(key("a"), transposed);
        assert_eq!(returned.as_ptr(), new_ptr);
        assert_ne!(returned.as_ptr(), old.as_ptr());
        let hit = cache.get(&key("a")).unwrap();
        assert_eq!(hit.source_shape, vec![3, 4]);
        let stats = cache.stats();
        assert_eq!((stats.entries, stats.inserts, stats.evictions), (1, 2, 1));
    }

    #[test]
    fn insert_shrinks_spare_capacity_when_it_owns_the_allocation() {
        let cache = InMemoryChunkCache::new(1024);
        let mut vec = Vec::with_capacity(512);
        vec.extend_from_slice(&[1u8; 64]);
        let bytes = Buffer::from_vec(vec);
        assert!(bytes.capacity() >= 512);
        let stored = cache.insert(
            key("a"),
            CachedChunk {
                bytes,
                source_shape: vec![64],
                dim_names: vec!["x".to_string()],
            },
        );
        assert_eq!(stored.len(), 64);
        assert_eq!(stored.capacity(), 64);
        assert_eq!(cache.stats().shared_bytes, 64);
    }

    #[test]
    fn a_batch_is_inserted_under_one_idle_scan() {
        let cache = InMemoryChunkCache::new(150);
        cache.insert(key("old"), chunk(100));
        let entries: Vec<(ChunkKey, CachedChunk)> = ["a", "b", "c"]
            .into_iter()
            .map(|name| (key(name), chunk(100)))
            .collect();
        let held = cache.insert_batch(entries);
        assert_eq!(held.len(), 3);
        // The batch's own entries are shared and do not count, so only
        // `old` was idle: it goes for the first of them to fit, and the
        // rest fit beside 0 idle bytes.
        let stats = cache.stats();
        assert_eq!(stats.entries, 3);
        assert_eq!(stats.evictions, 1);
        assert!(cache.get(&key("old")).is_none());
    }

    #[test]
    fn no_chunk_cache_keeps_nothing_and_ignores_its_budget() {
        let cache: &dyn RasterChunkCache = &NoChunkCache;
        let c = chunk(10);
        let ptr = c.bytes.as_ptr();
        let returned = cache.insert(key("a"), c);
        assert_eq!(returned.as_ptr(), ptr);
        assert!(cache.get(&key("a")).is_none());
        cache.set_max_bytes(1 << 20);
        assert_eq!(cache.max_bytes(), 0);
        cache.trim();
        cache.clear();
        assert_eq!(cache.stats(), ChunkCacheStats::default());
    }

    /// A pool with a hard capacity, since arrow's tracking pool is
    /// unbounded.
    #[derive(Debug)]
    struct CappedPool {
        capacity: usize,
        used: Arc<AtomicUsize>,
    }

    #[derive(Debug)]
    struct CappedReservation {
        size: usize,
        used: Arc<AtomicUsize>,
    }

    impl arrow_buffer::MemoryReservation for CappedReservation {
        fn size(&self) -> usize {
            self.size
        }
        fn resize(&mut self, new_size: usize) {
            if new_size >= self.size {
                self.used.fetch_add(new_size - self.size, Ordering::Relaxed);
            } else {
                self.used.fetch_sub(self.size - new_size, Ordering::Relaxed);
            }
            self.size = new_size;
        }
    }

    impl Drop for CappedReservation {
        fn drop(&mut self) {
            self.used.fetch_sub(self.size, Ordering::Relaxed);
        }
    }

    impl MemoryPool for CappedPool {
        fn reserve(&self, size: usize) -> Box<dyn arrow_buffer::MemoryReservation> {
            self.used.fetch_add(size, Ordering::Relaxed);
            Box::new(CappedReservation {
                size,
                used: self.used.clone(),
            })
        }
        fn available(&self) -> isize {
            self.capacity as isize - self.used.load(Ordering::Relaxed) as isize
        }
        fn used(&self) -> usize {
            self.used.load(Ordering::Relaxed)
        }
        fn capacity(&self) -> usize {
            self.capacity
        }
    }

    #[test]
    fn the_pool_is_charged_until_the_last_holder_drops() {
        let used = Arc::new(AtomicUsize::new(0));
        let pool = Arc::new(CappedPool {
            capacity: 1024,
            used: used.clone(),
        });
        let cache = InMemoryChunkCache::new(1024).with_memory_pool(pool);
        let held = cache.insert(key("a"), chunk(100));
        assert_eq!(used.load(Ordering::Relaxed), 100);
        // Evicting while a batch still holds the block frees nothing.
        cache.clear();
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(used.load(Ordering::Relaxed), 100);
        drop(held);
        assert_eq!(used.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_full_pool_skips_the_insert_after_evicting_idle_entries() {
        let used = Arc::new(AtomicUsize::new(0));
        let pool = Arc::new(CappedPool {
            capacity: 150,
            used: used.clone(),
        });
        let cache = InMemoryChunkCache::new(1024).with_memory_pool(pool);
        let held = cache.insert(key("a"), chunk(100));
        // `a` is shared and fills most of the pool: `b` cannot be charged.
        let b = chunk(100);
        let b_ptr = b.bytes.as_ptr();
        let returned = cache.insert(key("b"), b);
        assert_eq!(returned.as_ptr(), b_ptr);
        assert_eq!(cache.stats().skipped, 1);
        assert_eq!(used.load(Ordering::Relaxed), 100);
        // Once `a` is idle it can be evicted to make room for `b`.
        drop(held);
        cache.insert(key("b"), chunk(100));
        let stats = cache.stats();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.evictions, 1);
        assert_eq!(used.load(Ordering::Relaxed), 100);
    }

    #[test]
    fn a_superseded_input_frees_pool_room_for_a_later_batch_item() {
        let pool = Arc::new(CappedPool {
            capacity: 100,
            used: Arc::new(AtomicUsize::new(0)),
        });
        let cache = InMemoryChunkCache::new(1024).with_memory_pool(pool.clone());
        let existing = cache.insert(key("a"), chunk(40));
        let duplicate = chunk(40);
        duplicate.bytes.claim(pool.as_ref());
        assert_eq!(pool.used(), 80);

        let returned = cache.insert_batch(vec![(key("a"), duplicate), (key("b"), chunk(40))]);
        assert!(returned[0].ptr_eq(&existing));
        assert!(cache.get(&key("b")).is_some());
        let stats = cache.stats();
        assert_eq!((stats.inserts, stats.skipped, stats.evictions), (2, 0, 0));
        assert_eq!(pool.used(), 80);
    }

    #[test]
    fn a_panicking_pool_hook_unlocks_before_batch_buffers_drop() {
        #[derive(Debug)]
        struct PanickingPool(CappedPool);

        impl MemoryPool for PanickingPool {
            fn reserve(&self, size: usize) -> Box<dyn arrow_buffer::MemoryReservation> {
                assert_ne!(size, 20, "injected reserve panic");
                self.0.reserve(size)
            }

            fn available(&self) -> isize {
                self.0.available()
            }

            fn used(&self) -> usize {
                self.0.used()
            }

            fn capacity(&self) -> usize {
                self.0.capacity()
            }
        }

        assert_completes(|| {
            let cache = InMemoryChunkCache::new(1024);
            drop(cache.insert(key("source"), chunk(20)));
            let input = cache.get(&key("source")).unwrap();
            let unprocessed = cache.get(&key("source")).unwrap();
            let cache = cache.with_memory_pool(Arc::new(PanickingPool(CappedPool {
                capacity: 1024,
                used: Arc::new(AtomicUsize::new(0)),
            })));
            let result = catch_unwind(AssertUnwindSafe(|| {
                cache.insert_batch(vec![
                    (key("first"), chunk(10)),
                    (key("alias"), input),
                    (key("unprocessed"), unprocessed),
                ])
            }));
            assert!(result.is_err());
            let stats = cache.stats();
            assert_eq!(
                (stats.entries, stats.idle_bytes, stats.shared_bytes),
                (2, 30, 0)
            );
            drop(cache.insert(key("fresh"), chunk(5)));
            assert_eq!(cache.stats().idle_bytes, 35);
        });
    }

    #[test]
    fn clear_resets_the_cache_even_if_a_buffer_destructor_panics() {
        struct PanickingOwner([u8; 10]);

        impl Drop for PanickingOwner {
            fn drop(&mut self) {
                panic!("injected buffer destructor panic");
            }
        }

        let pool = Arc::new(CappedPool {
            capacity: 1024,
            used: Arc::new(AtomicUsize::new(0)),
        });
        let cache = InMemoryChunkCache::new(1024).with_memory_pool(pool.clone());
        let owner = Arc::new(PanickingOwner([7; 10]));
        let ptr = std::ptr::NonNull::from(&owner.0).cast();
        // SAFETY: the bytes belong to the owner, which the buffer retains.
        let bytes = unsafe { Buffer::from_custom_allocation(ptr, 10, owner) };
        drop(cache.insert(
            key("panicking"),
            CachedChunk {
                bytes,
                source_shape: vec![10],
                dim_names: vec!["x".to_string()],
            },
        ));
        let held = cache.insert(key("shared"), chunk(20));
        drop(cache.insert(key("idle"), chunk(30)));

        assert!(catch_unwind(AssertUnwindSafe(|| cache.clear())).is_err());
        let stats = cache.stats();
        assert_eq!(
            (
                stats.entries,
                stats.evictions,
                stats.idle_bytes,
                stats.shared_bytes
            ),
            (0, 3, 0, 0)
        );
        assert!(lock(&cache.inner).idle.is_empty());
        assert_eq!(pool.used(), 20);
        drop(held);
        assert_eq!(pool.used(), 0);
        drop(cache.insert(key("fresh"), chunk(5)));
        assert_eq!(cache.stats().idle_bytes, 5);
    }

    #[test]
    fn a_release_evicts_down_to_the_budget_without_a_trim_or_insert() {
        let cache = InMemoryChunkCache::new(200);
        let held_a = cache.insert(key("a"), chunk(100));
        let held_b = cache.insert(key("b"), chunk(100));
        // `c` is idle as soon as its insert returns: 100 idle bytes, at
        // no point over the budget.
        cache.insert(key("c"), chunk(100));
        let stats = cache.stats();
        assert_eq!(
            (stats.entries, stats.evictions, stats.idle_bytes),
            (3, 0, 100)
        );
        // Releasing `b` takes the idle total to the budget, no further.
        drop(held_b);
        let stats = cache.stats();
        assert_eq!(
            (stats.entries, stats.evictions, stats.idle_bytes),
            (3, 0, 200)
        );
        // Releasing `a` pushes idle bytes over the budget, so the release
        // itself evicts the least recently used idle entry — `c`, since
        // the releases just touched `a` and `b`. No trim or insert runs.
        drop(held_a);
        let stats = cache.stats();
        assert_eq!(
            (stats.entries, stats.evictions, stats.idle_bytes),
            (2, 1, 200)
        );
        assert!(cache.get(&key("c")).is_none());
        assert!(cache.get(&key("a")).is_some());
        assert!(cache.get(&key("b")).is_some());
    }

    #[test]
    fn leased_bytes_stay_readable_after_the_entry_is_cleared() {
        let cache = InMemoryChunkCache::new(1024);
        let held = cache.insert(key("a"), chunk(100));
        cache.clear();
        assert_eq!(cache.stats().entries, 0);
        // The lease keeps the bytes alive and readable.
        assert_eq!(held.len(), 100);
        assert!(held.as_slice().iter().all(|&b| b == 7));
        // Its release finds no entry and changes nothing.
        drop(held);
        let stats = cache.stats();
        assert_eq!(
            (stats.entries, stats.idle_bytes, stats.shared_bytes),
            (0, 0, 0)
        );
    }

    #[test]
    fn a_release_after_replacement_does_not_count_against_the_new_entry() {
        let cache = InMemoryChunkCache::new(1024);
        let old = cache.insert(key("a"), chunk(10));
        let transposed = CachedChunk {
            bytes: Buffer::from_vec(vec![1u8; 12]),
            source_shape: vec![3, 4],
            dim_names: vec!["y".to_string(), "x".to_string()],
        };
        let new = cache.insert(key("a"), transposed);
        // The old lease's release must not idle the replacement.
        drop(old);
        let stats = cache.stats();
        assert_eq!(
            (stats.entries, stats.idle_bytes, stats.shared_bytes),
            (1, 0, 12)
        );
        drop(new);
        assert_eq!(cache.stats().idle_bytes, 12);
    }

    #[test]
    fn a_stale_release_promotes_the_idle_replacement() {
        let cache = InMemoryChunkCache::new(100);
        let old = cache.insert(key("a"), chunk(5));
        drop(cache.insert(key("a"), chunk(10)));
        drop(cache.insert(key("peer"), chunk(10)));

        drop(old);
        cache.set_max_bytes(10);
        assert!(cache.get(&key("peer")).is_none());
        assert_eq!(cache.get(&key("a")).unwrap().bytes.len(), 10);
        assert_eq!(cache.stats().idle_bytes, 10);
    }

    #[test]
    fn removing_an_entry_that_stores_a_lease_does_not_deadlock() {
        assert_completes(|| {
            let cache = InMemoryChunkCache::new(25);
            let store_alias = || {
                drop(cache.insert(key("a"), chunk(10)));
                let hit = cache.get(&key("a")).unwrap();
                drop(cache.insert(key("b"), hit));
            };

            store_alias();
            let stats = cache.stats();
            assert_eq!((stats.idle_bytes, stats.shared_bytes), (10, 10));
            cache.clear();
            assert_eq!(cache.stats().entries, 0);

            store_alias();
            let replacement = cache.insert(key("b"), chunk(12));
            let stats = cache.stats();
            assert_eq!((stats.idle_bytes, stats.shared_bytes), (10, 12));
            drop(replacement);
            cache.clear();

            let held = cache.insert(key("c"), chunk(16));
            store_alias();
            // The release evicts idle b, dropping its lease on a. That
            // release makes a idle and in turn evicts c.
            drop(held);
            let stats = cache.stats();
            assert_eq!(
                (stats.entries, stats.idle_bytes, stats.shared_bytes),
                (1, 10, 0)
            );
            assert!(cache.get(&key("a")).is_some());
        });
    }

    #[test]
    fn first_lease_on_an_empty_entry_removes_its_idle_record() {
        for duplicate in [false, true] {
            let cache = InMemoryChunkCache::new(100);
            let a = key("a");
            drop(cache.insert(a.clone(), chunk(0)));
            assert!(lock(&cache.inner).idle.contains(&a));

            let empty = if duplicate {
                cache.insert(a.clone(), chunk(0))
            } else {
                cache.get(&a).unwrap().bytes
            };
            assert!(!lock(&cache.inner).idle.contains(&a));
            let replacement = cache.insert(a.clone(), chunk(60));
            drop(cache.insert(key("peer"), chunk(30)));
            cache.set_max_bytes(10);

            assert!(cache.get(&key("a")).unwrap().bytes.ptr_eq(&replacement));
            drop(empty);
            let stats = cache.stats();
            assert_eq!(
                (stats.entries, stats.idle_bytes, stats.shared_bytes),
                (1, 0, 60)
            );
        }
    }

    #[test]
    fn eviction_skips_idle_records_with_the_wrong_id_or_an_active_lease() {
        let cache = InMemoryChunkCache::new(200);
        let held = cache.insert(key("shared"), chunk(100));
        drop(cache.insert(key("stale"), chunk(30)));
        {
            let mut inner = lock(&cache.inner);
            let shared_id = inner.entries.peek(&key("shared")).unwrap().id;
            inner.idle.put(key("stale"), shared_id);
            inner.idle.put(key("shared"), shared_id);
        }
        drop(cache.insert(key("peer"), chunk(40)));

        cache.set_max_bytes(35);
        let stats = cache.stats();
        assert_eq!(
            (stats.entries, stats.idle_bytes, stats.shared_bytes),
            (2, 30, 100)
        );
        assert!(lock(&cache.inner).idle.is_empty());
        assert!(cache.get(&key("peer")).is_none());
        drop(held);
    }

    #[test]
    fn inserting_a_hit_back_under_its_own_key_does_not_deadlock() {
        let cache = InMemoryChunkCache::new(1024);
        cache.insert(key("a"), chunk(10));
        let hit = cache.get(&key("a")).unwrap();
        // The hit's bytes are a lease on this cache. Inserting them back
        // under their own key makes the existing entry win and discards
        // the incoming buffer; if that drop ran under the cache lock, the
        // lease's release would take the lock again and hang here.
        let returned = cache.insert(key("a"), hit);
        assert_eq!(returned.len(), 10);
        assert_eq!(cache.stats().entries, 1);
        drop(returned);
        // The discarded lease released on drop, so the entry is idle.
        assert_eq!(cache.stats().idle_bytes, 10);
    }

    #[test]
    fn clones_of_a_leased_buffer_share_the_one_release() {
        let cache = InMemoryChunkCache::new(1024);
        let held = cache.insert(key("a"), chunk(100));
        let clone = held.clone();
        drop(held);
        // The clone shares the lease, so the entry is still shared.
        assert_eq!(cache.stats().shared_bytes, 100);
        assert_eq!(cache.stats().idle_bytes, 0);
        drop(clone);
        assert_eq!(cache.stats().idle_bytes, 100);
    }
}
