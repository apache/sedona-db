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

//! Session-wide limits on reading chunks: how many object-store requests
//! are in flight, and how many fetched bytes are waiting to be decoded.
//!
//! A session holds one [`FetchLimits`] for all of its queries and
//! partitions, and every [`ChunkIo`](crate::chunk_codec::ChunkIo) reads
//! through it:
//!
//! - **Requests.** Every store a `ChunkIo` resolves is wrapped in a
//!   [`LimitedStore`], which takes one of the session's request slots for
//!   each read and holds it until the response body has been read
//!   (`sedona.raster.fetch_concurrency`). Decoding holds none.
//! - **Bytes.** A chunk's bytes are reserved before its body is read and
//!   stay reserved until the codec has decoded them
//!   (`sedona.raster.fetch_buffer_bytes`), so a session that decodes more
//!   slowly than it reads stops reading rather than buffering without
//!   bound.
//!
//! How many chunks one call reads ahead of its decoding is the codec's
//! business; the limits here are shared by every call.
//!
//! ## Why nothing deadlocks
//!
//! Each limit is a fair (first come, first served) semaphore. Reserving
//! waits only for bytes that other chunks are holding, and a chunk that
//! holds a reservation is either being read (a spawned task that finishes
//! on its own) or waiting to be decoded, and decoding needs no further
//! reservation. So every reservation is eventually returned.
//!
//! Nothing waits for bytes while it holds a request slot: bytes are
//! reserved first and a slot taken second. A whole object's size is known
//! only from its response, so a reader that cannot reserve it at once
//! drops the response (and its slot), waits for the bytes, and asks again.
//!
//! A reservation larger than the whole budget takes the whole budget: it
//! waits until nothing else is reserved, then goes alone.
//!
//! Both limits can change while permits are out ([`FetchLimits::set_fetch_concurrency`],
//! [`FetchLimits::set_buffer_bytes`]). Growing admits waiters at once;
//! shrinking takes effect as permits come back.

use std::fmt;
use std::ops::Range;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::task::{Context, Poll};

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::BoxStream;
use futures::{Stream, StreamExt};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

pub use sedona_common::option::{
    DEFAULT_RASTER_DECODER_FETCH_BUFFER_BYTES, DEFAULT_RASTER_FETCH_BUFFER_BYTES,
    DEFAULT_RASTER_FETCH_CONCURRENCY,
};

/// The session's limits on reading chunks. See the [module docs](self).
/// Clones share the limits.
#[derive(Debug, Clone)]
pub struct FetchLimits {
    requests: Arc<Resizable>,
    bytes: Arc<Resizable>,
    /// The budget [`FetchLimits::for_decoders`] reserves from.
    decoder_bytes: Arc<Resizable>,
    stores: Arc<Mutex<Vec<WrappedStore>>>,
}

/// A store [`FetchLimits::limit_store`] wrapped, and its wrapper, held
/// weakly so that neither outlives its other users.
#[derive(Debug)]
struct WrappedStore {
    inner: Weak<dyn ObjectStore>,
    limited: Weak<dyn ObjectStore>,
}

impl Default for FetchLimits {
    fn default() -> Self {
        Self::new(
            DEFAULT_RASTER_FETCH_CONCURRENCY,
            DEFAULT_RASTER_FETCH_BUFFER_BYTES,
        )
    }
}

impl FetchLimits {
    /// Limits of `fetch_concurrency` requests in flight and `buffer_bytes`
    /// fetched but not yet decoded. Values below 1 are treated as 1.
    pub fn new(fetch_concurrency: usize, buffer_bytes: usize) -> Self {
        Self {
            requests: Arc::new(Resizable::new(fetch_concurrency)),
            bytes: Arc::new(Resizable::new(buffer_bytes)),
            decoder_bytes: Arc::new(Resizable::new(DEFAULT_RASTER_DECODER_FETCH_BUFFER_BYTES)),
            stores: Arc::default(),
        }
    }

    /// The limits for reads a codec makes while decoding a band: the same
    /// request slots, but bytes reserved from a budget of their own. The
    /// band being decoded holds part of the main budget until its decode
    /// ends, so a decode waiting on that budget for more could wait on
    /// itself, and on every other partition doing the same.
    pub fn for_decoders(&self) -> Self {
        Self {
            requests: Arc::clone(&self.requests),
            bytes: Arc::clone(&self.decoder_bytes),
            decoder_bytes: Arc::clone(&self.decoder_bytes),
            stores: Arc::clone(&self.stores),
        }
    }

    /// The most bytes fetched by codecs while decoding and not yet decoded
    /// at once (see [`FetchLimits::for_decoders`]).
    pub fn decoder_buffer_bytes(&self) -> usize {
        self.decoder_bytes.limit()
    }

    /// Change the most bytes fetched by codecs while decoding and not yet
    /// decoded at once.
    pub fn set_decoder_buffer_bytes(&self, limit: usize) {
        self.decoder_bytes.resize(limit);
    }

    /// Whether `self` and `other` are the same limits.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.requests, &other.requests)
    }

    /// The most requests in flight at once.
    pub fn fetch_concurrency(&self) -> usize {
        self.requests.limit()
    }

    /// Change the most requests in flight at once.
    pub fn set_fetch_concurrency(&self, limit: usize) {
        self.requests.resize(limit);
    }

    /// The most bytes fetched but not yet decoded at once.
    pub fn buffer_bytes(&self) -> usize {
        self.bytes.limit()
    }

    /// Change the most bytes fetched but not yet decoded at once.
    pub fn set_buffer_bytes(&self, limit: usize) {
        self.bytes.resize(limit);
    }

    /// `store`, taking one of these limits' request slots for each read.
    ///
    /// The same store gets the same wrapper for as long as anything holds
    /// it, so a reader that keys state on a store's identity (the Zarr
    /// codec's opened arrays) sees one store, not a new one per call.
    pub fn limit_store(&self, store: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
        let mut stores = self.stores.lock().unwrap_or_else(PoisonError::into_inner);
        let found = stores.iter().find_map(|wrapped| {
            let inner = wrapped.inner.upgrade()?;
            Arc::ptr_eq(&inner, &store)
                .then(|| wrapped.limited.upgrade())
                .flatten()
        });
        if let Some(limited) = found {
            return limited;
        }
        stores.retain(|wrapped| wrapped.limited.strong_count() > 0);
        let limited: Arc<dyn ObjectStore> = Arc::new(LimitedStore {
            inner: Arc::clone(&store),
            requests: Arc::clone(&self.requests),
        });
        stores.push(WrappedStore {
            inner: Arc::downgrade(&store),
            limited: Arc::downgrade(&limited),
        });
        limited
    }

    /// Wait until `bytes` can be reserved, and reserve them until the
    /// returned reservation is dropped. More than the whole budget reserves
    /// the whole budget.
    pub async fn reserve_bytes(&self, bytes: u64) -> ByteReservation {
        let bytes = usize::try_from(bytes).unwrap_or(usize::MAX);
        ByteReservation(self.bytes.acquire(bytes).await)
    }

    /// The requests in flight now.
    pub fn in_flight_requests(&self) -> usize {
        self.requests.in_use.load(Ordering::Acquire)
    }

    /// Reserve `bytes` if they can be reserved now, without waiting.
    pub fn try_reserve_bytes(&self, bytes: u64) -> Option<ByteReservation> {
        let bytes = usize::try_from(bytes).unwrap_or(usize::MAX);
        self.bytes.try_acquire(bytes).map(ByteReservation)
    }

    /// The most requests ever in flight at once. For tests and benchmarks.
    pub fn peak_requests(&self) -> usize {
        self.requests.peak_in_use.load(Ordering::Acquire)
    }

    /// The most bytes ever reserved at once. For tests and benchmarks.
    pub fn peak_reserved_bytes(&self) -> usize {
        self.bytes.peak_in_use.load(Ordering::Acquire)
    }

    /// The bytes reserved now.
    pub fn reserved_bytes(&self) -> usize {
        self.bytes.in_use.load(Ordering::Acquire)
    }
}

/// Bytes reserved from [`FetchLimits`], returned when dropped.
#[derive(Debug)]
pub struct ByteReservation(Permit);

impl ByteReservation {
    /// How many bytes this holds: what was asked for, or the whole budget
    /// when that was less.
    pub fn bytes(&self) -> usize {
        self.0.units
    }
}

/// A fair semaphore whose size can change while permits are out.
///
/// The semaphore holds `limit` permits in total. A shrink forgets the free
/// permits at once and the rest as they are returned (`debt`); a grow first
/// cancels debt, then adds permits.
#[derive(Debug)]
struct Resizable {
    semaphore: Arc<Semaphore>,
    limit: AtomicUsize,
    debt: AtomicUsize,
    /// Signalled on every resize, so a waiter can re-clamp its request to
    /// the new limit (a request larger than the semaphore never resolves).
    resized: Notify,
    in_use: AtomicUsize,
    peak_in_use: AtomicUsize,
}

impl Resizable {
    fn new(limit: usize) -> Self {
        let limit = Self::clamp(limit);
        Self {
            semaphore: Arc::new(Semaphore::new(limit)),
            limit: AtomicUsize::new(limit),
            debt: AtomicUsize::new(0),
            resized: Notify::new(),
            in_use: AtomicUsize::new(0),
            peak_in_use: AtomicUsize::new(0),
        }
    }

    fn clamp(limit: usize) -> usize {
        limit.clamp(1, Semaphore::MAX_PERMITS)
    }

    fn limit(&self) -> usize {
        self.limit.load(Ordering::Acquire)
    }

    fn resize(&self, limit: usize) {
        let new = Self::clamp(limit);
        let old = self.limit.swap(new, Ordering::AcqRel);
        if new > old {
            let paid = take_up_to(&self.debt, new - old);
            self.semaphore.add_permits(new - old - paid);
        } else if new < old {
            // Owe the shrink first, so a permit returned meanwhile pays it
            // rather than going back, then forget what is free.
            self.debt.fetch_add(old - new, Ordering::AcqRel);
            self.pay_debt();
        }
        self.resized.notify_waiters();
    }

    /// Forget free permits towards the debt. Permits freed while forgetting
    /// are forgotten on the next pass.
    fn pay_debt(&self) {
        loop {
            let owed = take_up_to(&self.debt, usize::MAX);
            if owed == 0 {
                return;
            }
            let forgotten = self.semaphore.forget_permits(owed);
            self.debt.fetch_add(owed - forgotten, Ordering::AcqRel);
            if forgotten == 0 || forgotten == owed {
                return;
            }
        }
    }

    /// Take `units` (clamped as [`Self::acquire`] does) if they are free now.
    fn try_acquire(self: &Arc<Self>, units: usize) -> Option<Permit> {
        // A waiter cancelled after a shrink gave its permits back unpaid.
        self.pay_debt();
        let want = units.min(self.limit()).min(u32::MAX as usize);
        let permit = Arc::clone(&self.semaphore)
            .try_acquire_many_owned(want as u32)
            .ok()?;
        Some(self.held(permit, want))
    }

    fn held(self: &Arc<Self>, permit: OwnedSemaphorePermit, units: usize) -> Permit {
        let in_use = self.in_use.fetch_add(units, Ordering::AcqRel) + units;
        self.peak_in_use.fetch_max(in_use, Ordering::AcqRel);
        Permit {
            permit: Some(permit),
            units,
            owner: Arc::clone(self),
        }
    }

    /// Wait for `units` (at most the current limit, and at most what one
    /// tokio acquire can take) and hold them until the permit is dropped.
    async fn acquire(self: &Arc<Self>, units: usize) -> Permit {
        loop {
            // A waiter holds the permits handed to it so far, which a shrink
            // cannot forget. Restarting after a resize gives them back to the
            // semaphore, not to the debt, so pay the debt from them here.
            self.pay_debt();
            let resized = self.resized.notified();
            let mut resized = std::pin::pin!(resized);
            resized.as_mut().enable();
            let want = units.min(self.limit()).min(u32::MAX as usize);
            tokio::select! {
                permit = Arc::clone(&self.semaphore).acquire_many_owned(want as u32) => {
                    let permit = permit.expect("the semaphore is never closed");
                    return self.held(permit, want);
                }
                // The limit changed: ask again for what now fits.
                _ = resized => {}
            }
        }
    }
}

/// Subtract up to `amount` from `counter`, returning how much was taken.
fn take_up_to(counter: &AtomicUsize, amount: usize) -> usize {
    let mut current = counter.load(Ordering::Acquire);
    loop {
        let take = current.min(amount);
        if take == 0 {
            return 0;
        }
        match counter.compare_exchange_weak(
            current,
            current - take,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return take,
            Err(actual) => current = actual,
        }
    }
}

/// Units held from a [`Resizable`]; returned (or, to pay a shrink's debt,
/// forgotten) when dropped.
#[derive(Debug)]
struct Permit {
    permit: Option<OwnedSemaphorePermit>,
    units: usize,
    owner: Arc<Resizable>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.owner.in_use.fetch_sub(self.units, Ordering::AcqRel);
        let Some(mut permit) = self.permit.take() else {
            return;
        };
        let owed = take_up_to(&self.owner.debt, permit.num_permits());
        if owed > 0
            && let Some(owed) = permit.split(owed)
        {
            owed.forget();
        }
    }
}

/// An [`ObjectStore`] whose reads each hold one of a [`FetchLimits`]'
/// request slots, from sending the request until the response body has
/// been read or dropped. Like `object_store`'s `LimitStore`, except that
/// every store wrapped by one `FetchLimits` shares its slots. Writes,
/// lists and deletes pass through unlimited: chunk reading does none.
#[derive(Debug)]
pub struct LimitedStore {
    inner: Arc<dyn ObjectStore>,
    requests: Arc<Resizable>,
}

impl fmt::Display for LimitedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LimitedStore({})", self.inner)
    }
}

#[async_trait]
impl ObjectStore for LimitedStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let permit = self.requests.acquire(1).await;
        let result = self.inner.get_opts(location, options).await?;
        // A streamed body keeps the slot until it is read or dropped. A
        // local file's body is read later from the file; like `LimitStore`,
        // its slot goes with the response.
        let payload = match result.payload {
            GetResultPayload::Stream(stream) => {
                GetResultPayload::Stream(PermitStream { stream, permit }.boxed())
            }
            other => other,
        };
        Ok(GetResult { payload, ..result })
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        let _permit = self.requests.acquire(1).await;
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// A response body that holds its request slot until read or dropped.
struct PermitStream {
    stream: BoxStream<'static, object_store::Result<Bytes>>,
    #[allow(dead_code)]
    permit: Permit,
}

impl Stream for PermitStream {
    type Item = object_store::Result<Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.stream.poll_next_unpin(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.stream.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;
    use std::time::Duration;

    async fn blocked<T>(future: impl Future<Output = T>) -> bool {
        tokio::time::timeout(Duration::from_millis(50), future)
            .await
            .is_err()
    }

    #[tokio::test]
    async fn a_shrink_while_a_reservation_waits_holds_the_new_limit() {
        let limits = FetchLimits::new(4, 100);
        let held = limits.reserve_bytes(10).await;
        // The waiter is handed the 90 free bytes while it waits for 95.
        let mut waiter = std::pin::pin!(limits.reserve_bytes(95));
        assert!(futures::poll!(waiter.as_mut()).is_pending());

        // It restarts for 20 and gives back the 90, which pay the shrink:
        // with 10 held, it waits for the other 10.
        limits.set_buffer_bytes(20);
        assert!(futures::poll!(waiter.as_mut()).is_pending());
        assert!(
            limits.try_reserve_bytes(1).is_none(),
            "10 held + 10 handed to the waiter"
        );
        assert_eq!(limits.reserved_bytes(), 10);

        drop(held);
        let waited = waiter.await;
        assert_eq!(waited.bytes(), 20);
        assert!(limits.try_reserve_bytes(1).is_none(), "20 of 20 reserved");
        assert_eq!(limits.peak_reserved_bytes(), 20);
    }

    #[tokio::test]
    async fn a_reservation_cancelled_after_a_shrink_pays_for_it() {
        let limits = FetchLimits::new(4, 100);
        let _held = limits.reserve_bytes(10).await;
        {
            // Handed the 90 free bytes, then dropped after the shrink.
            let mut waiter = std::pin::pin!(limits.reserve_bytes(95));
            assert!(futures::poll!(waiter.as_mut()).is_pending());
            limits.set_buffer_bytes(20);
        }
        assert!(limits.try_reserve_bytes(11).is_none(), "10 of 20 held");
        assert!(limits.try_reserve_bytes(10).is_some());
    }

    #[tokio::test]
    async fn byte_reservations_wait_for_room_and_follow_the_limit() {
        let limits = FetchLimits::new(4, 100);
        let a = limits.reserve_bytes(60).await;
        assert!(blocked(limits.reserve_bytes(50)).await, "110 > 100");
        let b = limits.reserve_bytes(40).await;
        assert_eq!(limits.reserved_bytes(), 100);

        // More than the whole budget takes the whole budget, once free.
        drop((a, b));
        let whole = limits.reserve_bytes(1_000).await;
        assert_eq!(whole.bytes(), 100);
        assert!(blocked(limits.reserve_bytes(1)).await);
        drop(whole);

        // Shrinking with bytes out takes effect as they come back.
        let c = limits.reserve_bytes(80).await;
        limits.set_buffer_bytes(50);
        assert!(blocked(limits.reserve_bytes(10)).await, "80 out of 50");
        drop(c);
        let d = limits.reserve_bytes(50).await;
        assert!(blocked(limits.reserve_bytes(1)).await, "limit 50");
        drop(d);

        // Growing admits at once.
        let e = limits.reserve_bytes(50).await;
        limits.set_buffer_bytes(150);
        let f = limits.reserve_bytes(100).await;
        assert_eq!(limits.reserved_bytes(), 150);
        assert_eq!(limits.peak_reserved_bytes(), 150);
        drop((e, f));
        assert_eq!(limits.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn a_waiter_larger_than_a_shrunk_budget_still_gets_the_whole_budget() {
        let limits = FetchLimits::new(4, 100);
        let held = limits.reserve_bytes(100).await;
        let waiter = tokio::spawn({
            let limits = limits.clone();
            async move { limits.reserve_bytes(90).await.bytes() }
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        // The waiter wanted 90; the budget is now 40, so it takes 40.
        limits.set_buffer_bytes(40);
        drop(held);
        let got = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("the waiter re-clamps to the new budget")
            .unwrap();
        assert_eq!(got, 40);
    }

    #[tokio::test]
    async fn decoders_reserve_from_their_own_budget_and_share_request_slots() {
        let limits = FetchLimits::new(2, 100);
        limits.set_decoder_buffer_bytes(10);
        let decoders = limits.for_decoders();
        // The main budget is full, yet a decoder's read still gets bytes.
        let _band = limits.reserve_bytes(100).await;
        let read = decoders.try_reserve_bytes(10).expect("a budget of its own");
        assert!(decoders.try_reserve_bytes(1).is_none());
        assert_eq!(limits.reserved_bytes(), 100);
        assert_eq!(decoders.reserved_bytes(), 10);
        drop(read);
        assert_eq!(decoders.reserved_bytes(), 0);
        // A resize through the session's limits reaches the decoders'.
        limits.set_decoder_buffer_bytes(20);
        assert_eq!(decoders.buffer_bytes(), 20);
        // Request slots are the session's.
        decoders.set_fetch_concurrency(5);
        assert_eq!(limits.fetch_concurrency(), 5);
    }

    #[test]
    fn a_store_keeps_its_wrapper_while_the_wrapper_is_held() {
        let limits = FetchLimits::default();
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let first = limits.limit_store(Arc::clone(&store));
        assert!(Arc::ptr_eq(&first, &limits.limit_store(Arc::clone(&store))));
        // Another store gets its own.
        let other = limits.limit_store(Arc::new(InMemory::new()));
        assert!(!Arc::ptr_eq(&first, &other));
        // Once nothing holds the wrapper, the next call makes a new one and
        // the dead entries go.
        drop((first, other));
        let _again = limits.limit_store(Arc::clone(&store));
        assert_eq!(limits.stores.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn limited_stores_share_request_slots_until_bodies_are_read() {
        let limits = FetchLimits::new(2, 1 << 20);
        let first = limits.limit_store(Arc::new(InMemory::new()));
        let second = limits.limit_store(Arc::new(InMemory::new()));
        for store in [&first, &second] {
            store
                .put(&Path::from("a"), vec![1u8, 2, 3].into())
                .await
                .unwrap();
        }

        // Two unread bodies, one per store, hold both slots.
        let one = first.get(&Path::from("a")).await.unwrap();
        let two = second.get(&Path::from("a")).await.unwrap();
        assert!(blocked(first.get(&Path::from("a"))).await);
        assert_eq!(limits.peak_requests(), 2);

        // Reading a body gives its slot back.
        assert_eq!(&one.bytes().await.unwrap()[..], [1, 2, 3]);
        let three = second.get(&Path::from("a")).await.unwrap();
        drop((two, three));

        limits.set_fetch_concurrency(3);
        let a = Path::from("a");
        let held: Vec<_> = futures::future::join_all((0..3).map(|_| first.get(&a))).await;
        assert!(blocked(first.get(&Path::from("a"))).await);
        assert_eq!(limits.peak_requests(), 3);
        drop(held);
    }
}
