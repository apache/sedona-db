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

//! Loading a band from its chunk and codecs.
//!
//! [`load`] is the one way bands are loaded: it fetches each band's
//! [`BandChunk`] through a [`ChunkIo`], the session's way to read objects,
//! and hands the bytes to the [`ChunkCodec`] the band's `codecs` resolve to
//! through the
//! [`RasterLoaderRegistry`](crate::raster_loader::RasterLoaderRegistry). A
//! codec only decodes: bytes in, the band's buffer out. The standard Zarr
//! v3 codecs ([`StandardCodecs`]) decode one chunk, and a GDAL codec
//! decodes a whole file.
//!
//! Every codec receives the band's view and may apply it, returning only
//! the visible region; its [`RasterLoadResult`] says whether it did.

use std::fmt;
use std::ops::Range;
use std::path::Component;
use std::sync::Arc;

use arrow_schema::ArrowError;
use async_trait::async_trait;
use bytes::Bytes;
use datafusion_execution::object_store::ObjectStoreRegistry;
use futures::{Stream, StreamExt};
use object_store::path::Path as ObjectPath;
use object_store::{GetOptions, GetResult, ObjectStore};
use sedona_schema::raster::BandDataType;
use url::Url;

use crate::chunk::{BandChunk, ETAG_CHECKSUM_PREFIX, decode_chunk, fill_buffer};
use crate::fetch_limits::{ByteReservation, FetchLimits};
use crate::raster_loader::RasterLoadResult;
use crate::view_entries::ViewEntries;

/// The most bytes [`ChunkIo::fetch`] reads for one chunk (4 GiB), the same
/// cap the GDAL loader puts on one decoded read.
pub const MAX_CHUNK_FETCH_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// One band to load: where its encoded bytes are, how to decode them, and
/// the layout to decode them into.
#[derive(Debug, Clone, Copy)]
pub struct ChunkLoadRequest<'a> {
    /// The band's chunk.
    pub chunk: BandChunk<'a>,
    /// The band's `codecs` JSON, as stored.
    pub codecs: &'a str,
    /// Per-axis names parallel to `source_shape`.
    pub dim_names: &'a [&'a str],
    /// The decoded chunk's shape in `dim_names` order.
    pub source_shape: &'a [i64],
    /// The band's view over `source_shape`. An implementation may apply
    /// it and return only the visible region, or return the whole chunk;
    /// its [`RasterLoadResult`] says which.
    pub view: &'a ViewEntries,
    /// Pixel type the band claims.
    pub data_type: BandDataType,
    /// The little-endian value of one element where the chunk holds no
    /// data; zero when `None`.
    pub fill_value: Option<&'a [u8]>,
}

/// Decodes bands whose `codecs` start with a codec it is registered for,
/// from their chunks' bytes as [`load`] fetched them. See the
/// [module docs](self).
#[async_trait]
pub trait ChunkCodec: Send + Sync + fmt::Debug {
    /// The codec name this implementation is registered for, matched
    /// against the first codec of a band's `codecs`.
    fn name(&self) -> &str;

    /// Decode `req`'s band from its chunk's bytes.
    ///
    /// Decoding is CPU work: run it on the blocking pool, not on the
    /// caller's runtime. `chunk` holds its share of the session's buffer
    /// budget until it is dropped, so keep it until the bytes are no longer
    /// needed and no longer.
    async fn decode(
        &self,
        req: &ChunkLoadRequest<'_>,
        chunk: FetchedChunk,
    ) -> Result<RasterLoadResult, ArrowError>;

    /// Whether a band with a `fill_value` whose chunk is a whole object that
    /// does not exist is all fill, as a chunk a Zarr writer left out is. A
    /// codec whose chunk is a file or an array's metadata keeps the default:
    /// that object missing is an error.
    fn missing_object_is_fill(&self) -> bool {
        false
    }
}

/// The session's means of reading objects: its object stores, resolved by
/// URL as DataFusion resolves table locations, read under the session's
/// [`FetchLimits`].
#[derive(Clone)]
pub struct ChunkIo {
    stores: Arc<dyn ObjectStoreRegistry>,
    limits: FetchLimits,
    max_fetch_bytes: u64,
}

/// How many chunks one call fetches ahead of the one it is decoding (see
/// [`fetch_ahead`]).
pub const READ_AHEAD: usize = 2;

impl ChunkIo {
    /// Read through `stores` under `limits`.
    pub fn new(stores: Arc<dyn ObjectStoreRegistry>, limits: FetchLimits) -> Self {
        Self {
            stores,
            limits,
            max_fetch_bytes: MAX_CHUNK_FETCH_BYTES,
        }
    }

    #[cfg(test)]
    fn with_max_fetch_bytes(mut self, max_fetch_bytes: u64) -> Self {
        self.max_fetch_bytes = max_fetch_bytes;
        self
    }

    /// The limits every read through this takes part in.
    pub fn limits(&self) -> &FetchLimits {
        &self.limits
    }

    /// The session's store for `uri` and the object's path within it. A
    /// bare path is a local file. A URL with a query or a fragment is an
    /// error: an object key's `?` or `#` must be percent-encoded. Each read
    /// through the store takes one of the session's request slots
    /// ([`FetchLimits::limit_store`]).
    pub fn store(&self, uri: &str) -> Result<(Arc<dyn ObjectStore>, ObjectPath), ArrowError> {
        let url = parse_uri(uri)?;
        if url.query().is_some() || url.fragment().is_some() {
            return Err(ArrowError::InvalidArgumentError(format!(
                "chunk uri '{uri}' has a query or fragment; percent-encode '?' and '#' \
                 in an object key"
            )));
        }
        let store = self
            .stores
            .get_store(&url)
            .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
        let path = ObjectPath::from_url_path(url.path())
            .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
        Ok((self.limits.limit_store(store), path))
    }

    /// The chunk's encoded bytes: its `inline` bytes, or the `offset` and
    /// `size` byte range of `uri`, or all of `uri` when neither is set.
    /// A read of more than [`MAX_CHUNK_FETCH_BYTES`] is an error, checked
    /// before any bytes are read. A chunk whose `checksum` is `ETAG:<etag>`
    /// is read only if the object still has that etag (`If-Match`), so an
    /// object replaced at the same uri is an error rather than other bytes.
    ///
    /// A read reserves its bytes from the session's buffer budget before
    /// reading the body (a range before it is requested, a whole object
    /// once its size is known) and holds them in the returned
    /// [`FetchedChunk`]: drop it once its bytes are decoded. The request
    /// runs in its own task, so it finishes, and gives its request slot
    /// back, whether or not this future is polled; dropping this future
    /// stops it. Inline bytes reserve nothing.
    pub async fn fetch(&self, chunk: &BandChunk<'_>) -> Result<FetchedChunk, ArrowError> {
        chunk
            .validate()
            .map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?;
        if let Some(inline) = chunk.inline {
            return Ok(FetchedChunk {
                bytes: Bytes::copy_from_slice(inline),
                reservation: None,
            });
        }
        let uri = chunk
            .uri
            .expect("validated: a chunk without inline bytes has a uri");
        let (store, path) = self.store(uri)?;
        let read = ObjectRead {
            uri: uri.to_string(),
            range: byte_range(chunk),
            etag: chunk
                .checksum
                .and_then(|checksum| checksum.strip_prefix(ETAG_CHECKSUM_PREFIX))
                .map(str::to_string),
            max_fetch_bytes: self.max_fetch_bytes,
        };
        if let Some(range) = &read.range
            && range.end - range.start > self.max_fetch_bytes
        {
            return Err(read.too_large(range.end - range.start));
        }
        let limits = self.limits.clone();
        AbortOnDrop(tokio::spawn(
            async move { read.run(store, path, limits).await },
        ))
        .await
        .map_err(|e| ArrowError::ExternalError(Box::new(e)))?
    }
}

impl fmt::Debug for ChunkIo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChunkIo")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

/// A chunk's fetched bytes and the part of the session's buffer budget
/// they hold, returned when the last clone of this is dropped.
#[derive(Debug, Clone)]
pub struct FetchedChunk {
    bytes: Bytes,
    reservation: Option<Arc<ByteReservation>>,
}

impl FetchedChunk {
    /// The fetched bytes.
    pub fn bytes(&self) -> &Bytes {
        &self.bytes
    }

    /// How many bytes of the session's buffer budget this holds.
    pub fn reserved_bytes(&self) -> usize {
        self.reservation.as_ref().map_or(0, |r| r.bytes())
    }
}

impl std::ops::Deref for FetchedChunk {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

/// One object read, moved into the task that runs it.
struct ObjectRead {
    uri: String,
    range: Option<Range<u64>>,
    etag: Option<String>,
    max_fetch_bytes: u64,
}

impl ObjectRead {
    async fn run(
        self,
        store: Arc<dyn ObjectStore>,
        path: ObjectPath,
        limits: FetchLimits,
    ) -> Result<FetchedChunk, ArrowError> {
        // A range's size is known up front, so its bytes are reserved before
        // a request slot is taken.
        let reserved = match &self.range {
            Some(range) => Some(limits.reserve_bytes(range.end - range.start).await),
            None => None,
        };
        let options = GetOptions::default()
            .with_if_match(self.etag.clone())
            .with_range(self.range.clone());
        let result = store
            .get_opts(&path, options)
            .await
            .map_err(|e| self.read_error(e))?;
        let (result, reservation) = match reserved {
            Some(reservation) => (result, reservation),
            None if result.meta.size > self.max_fetch_bytes => {
                return Err(self.too_large(result.meta.size));
            }
            // A whole object's size is known once its headers arrive. Its
            // bytes are reserved before its body is read, without waiting
            // while the response holds a request slot (see
            // `crate::fetch_limits`).
            None => match limits.try_reserve_bytes(result.meta.size) {
                Some(reservation) => (result, reservation),
                None => self.read_again(store, &path, result, &limits).await?,
            },
        };
        let bytes = result.bytes().await.map_err(|e| self.read_error(e))?;
        if let Some(range) = &self.range
            && bytes.len() as u64 != range.end - range.start
        {
            return Err(ArrowError::InvalidArgumentError(format!(
                "chunk range {range:?} of '{}' returned {} bytes; the object ends \
                 before the range does",
                self.uri,
                bytes.len()
            )));
        }
        Ok(FetchedChunk {
            bytes,
            reservation: Some(Arc::new(reservation)),
        })
    }

    /// A whole object whose bytes could not be reserved when `first`
    /// arrived: give up `first` and its request slot, wait for the bytes,
    /// then read the same version of the object (its etag, or failing that
    /// its modification time) as a range of the size `first` reported.
    async fn read_again(
        &self,
        store: Arc<dyn ObjectStore>,
        path: &ObjectPath,
        first: GetResult,
        limits: &FetchLimits,
    ) -> Result<(GetResult, ByteReservation), ArrowError> {
        let size = first.meta.size;
        let version = self.etag.clone().or_else(|| first.meta.e_tag.clone());
        let modified = first.meta.last_modified;
        drop(first);
        let reservation = limits.reserve_bytes(size).await;
        let mut options = GetOptions::default()
            .with_if_match(version.clone())
            .with_range(Some(0..size));
        if version.is_none() {
            options.if_unmodified_since = Some(modified);
        }
        let result = store.get_opts(path, options).await.map_err(|e| match e {
            object_store::Error::Precondition { .. } if self.etag.is_none() => {
                ArrowError::InvalidArgumentError(format!(
                    "chunk '{}' changed while it was being read",
                    self.uri
                ))
            }
            e => self.read_error(e),
        })?;
        if result.meta.size != size {
            return Err(ArrowError::InvalidArgumentError(format!(
                "chunk '{}' changed while it was being read",
                self.uri
            )));
        }
        Ok((result, reservation))
    }

    fn too_large(&self, size: u64) -> ArrowError {
        ArrowError::InvalidArgumentError(format!(
            "chunk '{}' is {size} bytes, more than the {} a chunk may be \
             fetched with; reference a byte range of it instead",
            self.uri, self.max_fetch_bytes
        ))
    }

    fn read_error(&self, e: object_store::Error) -> ArrowError {
        match (e, &self.etag) {
            (object_store::Error::Precondition { .. }, Some(etag)) => {
                ArrowError::InvalidArgumentError(format!(
                    "chunk '{}' has changed since it was referenced: its etag \
                     is no longer '{etag}'",
                    self.uri
                ))
            }
            (e, _) => ArrowError::ExternalError(Box::new(e)),
        }
    }
}

/// A spawned task, aborted when this is dropped.
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Future for AbortOnDrop<T> {
    type Output = Result<T, tokio::task::JoinError>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        std::pin::Pin::new(&mut self.0).poll(cx)
    }
}

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Fetch `chunks`, at most [`READ_AHEAD`] ahead of the one the caller is
/// working on, yielding each with its index in `chunks` as it arrives,
/// whatever the order, each with its own result so that the caller can
/// tell which chunk failed. The caller decodes one chunk at a time between
/// polls and drops it when done.
///
/// While the caller decodes, the fetches already started go on (each runs
/// in its own task); new ones start when the caller next polls. So a call
/// holds at most `READ_AHEAD + 1` chunks' reservations: the one being
/// decoded and those fetched or in flight behind it. Keeping each call's
/// read-ahead short leaves the session's buffer budget to be shared
/// between calls, so one partition cannot hold it all while others have
/// nothing to decode.
pub fn fetch_ahead<'a>(
    io: &'a ChunkIo,
    chunks: Vec<BandChunk<'a>>,
) -> impl Stream<Item = (usize, Result<FetchedChunk, ArrowError>)> + 'a {
    // Futures do nothing until polled, so building them all up front
    // starts no fetch early.
    let fetches: Vec<_> = chunks
        .into_iter()
        .enumerate()
        .map(|(idx, chunk)| fetch_indexed(io, idx, chunk))
        .collect();
    futures::stream::iter(fetches).buffer_unordered(READ_AHEAD + 1)
}

/// `chunk`'s fetch tagged with its index.
async fn fetch_indexed(
    io: &ChunkIo,
    idx: usize,
    chunk: BandChunk<'_>,
) -> (usize, Result<FetchedChunk, ArrowError>) {
    (idx, io.fetch(&chunk).await)
}

/// The `offset..offset + size` range of a validated chunk, if it has one.
fn byte_range(chunk: &BandChunk<'_>) -> Option<Range<u64>> {
    let size = u64::try_from(chunk.size?).ok()?;
    let offset = chunk.offset.map_or(0, |o| o as u64);
    Some(offset..offset + size)
}

fn parse_uri(uri: &str) -> Result<Url, ArrowError> {
    if let Ok(url) = Url::parse(uri)
        && url.scheme().len() > 1
    {
        return Ok(url);
    }
    // A bare path, or a Windows drive letter that parsed as a scheme.
    let path = std::path::absolute(uri).map_err(|e| {
        ArrowError::InvalidArgumentError(format!("cannot resolve local path '{uri}': {e}"))
    })?;
    // Object store paths have no `.` or `..` segments; resolve them here,
    // as a file URL would (without following symlinks).
    let mut normalized = std::path::PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other),
        }
    }
    Url::from_file_path(&normalized).map_err(|()| {
        ArrowError::InvalidArgumentError(format!("cannot turn '{uri}' into a file URL"))
    })
}

/// Load each request's band with the codec paired with it, returning one
/// result per request, in order.
///
/// Each distinct chunk is fetched once, however many bands of the batch
/// name it ([`fetch_ahead`]: a few ahead of the one being decoded, under
/// the session's limits), and each of those bands is decoded from it in
/// turn, one decode at a time, in the order the chunks arrive. A chunk's
/// reservation goes once its last band is decoded. A band with a
/// `fill_value` whose chunk is a whole object that does not exist is all
/// fill if its codec says so ([`ChunkCodec::missing_object_is_fill`]).
pub async fn load(
    io: &ChunkIo,
    reqs: &[(&dyn ChunkCodec, &ChunkLoadRequest<'_>)],
) -> Result<Vec<RasterLoadResult>, ArrowError> {
    // The checksum is part of the key: bands that name one object with
    // different checksums each have theirs checked.
    let mut chunk_of = std::collections::HashMap::new();
    let mut chunks = Vec::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (req_idx, (_, req)) in reqs.iter().enumerate() {
        let chunk = req.chunk;
        let key = (
            chunk.uri,
            chunk.offset,
            chunk.size,
            chunk.checksum,
            chunk.inline,
        );
        let idx = *chunk_of.entry(key).or_insert_with(|| {
            chunks.push(chunk);
            members.push(Vec::new());
            chunks.len() - 1
        });
        members[idx].push(req_idx);
    }

    let mut results: Vec<Option<RasterLoadResult>> = reqs.iter().map(|_| None).collect();
    let mut fetched = std::pin::pin!(fetch_ahead(io, chunks));
    while let Some((idx, chunk)) = fetched.next().await {
        match chunk {
            Ok(chunk) => {
                for &req_idx in &members[idx] {
                    let (codec, req) = reqs[req_idx];
                    results[req_idx] = Some(codec.decode(req, chunk.clone()).await?);
                }
            }
            Err(e) => {
                for &req_idx in &members[idx] {
                    let (codec, req) = reqs[req_idx];
                    if !codec.missing_object_is_fill() || !reads_as_fill(req, &e) {
                        return Err(e);
                    }
                    results[req_idx] = Some(fill(req)?);
                }
            }
        }
    }
    Ok(results
        .into_iter()
        .map(|result| result.expect("every chunk was fetched or the call returned its error"))
        .collect())
}

/// The standard Zarr v3 codecs: a band's chunk bytes decoded with
/// [`decode_chunk`]. Whatever the registry has no other implementation for
/// resolves here. The whole chunk is returned, view unresolved.
#[derive(Debug, Default)]
pub struct StandardCodecs;

#[async_trait]
impl ChunkCodec for StandardCodecs {
    fn name(&self) -> &str {
        "standard"
    }

    fn missing_object_is_fill(&self) -> bool {
        true
    }

    /// Decode on the blocking pool, then let the chunk's reservation go.
    async fn decode(
        &self,
        req: &ChunkLoadRequest<'_>,
        chunk: FetchedChunk,
    ) -> Result<RasterLoadResult, ArrowError> {
        let codecs = req.codecs.to_string();
        let shape = req.source_shape.to_vec();
        let data_type = req.data_type;
        let fill_value = req.fill_value.map(<[u8]>::to_vec);
        let decoded = tokio::task::spawn_blocking(move || {
            let decoded = decode_chunk(
                &codecs,
                chunk.bytes(),
                &shape,
                data_type,
                fill_value.as_deref(),
            );
            drop(chunk);
            decoded
        })
        .await
        .map_err(|e| ArrowError::ExternalError(Box::new(e)))?
        .map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?;
        Ok(RasterLoadResult {
            bytes: decoded,
            source_shape: req.source_shape.to_vec(),
            view: req.view.clone(),
        })
    }
}

/// As in Zarr, a band with a `fill_value` whose chunk is a whole object
/// that does not exist holds only fill: writers leave out chunks that
/// would be all fill.
fn reads_as_fill(req: &ChunkLoadRequest<'_>, e: &ArrowError) -> bool {
    let whole_object = req.chunk.inline.is_none() && req.chunk.size.is_none();
    whole_object && req.fill_value.is_some() && is_not_found(e)
}

/// The request's band, all fill.
fn fill(req: &ChunkLoadRequest<'_>) -> Result<RasterLoadResult, ArrowError> {
    let decoded = fill_buffer(req.source_shape, req.data_type, req.fill_value)
        .map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?;
    Ok(RasterLoadResult {
        bytes: decoded,
        source_shape: req.source_shape.to_vec(),
        view: req.view.clone(),
    })
}

/// Whether a read failed because the object does not exist.
pub fn is_not_found(e: &ArrowError) -> bool {
    matches!(
        e,
        ArrowError::ExternalError(source)
            if matches!(
                source.downcast_ref::<object_store::Error>(),
                Some(object_store::Error::NotFound { .. })
            )
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster_loader::{RasterLoaderConfig, RasterLoaderRegistry};
    use datafusion_execution::object_store::DefaultObjectStoreRegistry;
    use object_store::ObjectStoreExt;
    use std::sync::RwLock;

    #[tokio::test]
    async fn fetch_reads_whole_objects_ranges_and_inline_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunk.bin");
        std::fs::write(&path, b"0123456789").unwrap();
        let path = path.to_str().unwrap();
        let file_url = Url::from_file_path(path).unwrap().to_string();
        let io = ChunkIo::new(
            Arc::new(DefaultObjectStoreRegistry::new()),
            FetchLimits::default(),
        );

        for uri in [path, file_url.as_str()] {
            let whole = io.fetch(&BandChunk::whole_object(uri)).await.unwrap();
            assert_eq!(&whole[..], b"0123456789");
        }
        let range = BandChunk {
            uri: Some(path),
            offset: Some(2),
            size: Some(3),
            ..Default::default()
        };
        assert_eq!(&io.fetch(&range).await.unwrap()[..], b"234");
        let from_start = BandChunk {
            offset: None,
            ..range
        };
        assert_eq!(&io.fetch(&from_start).await.unwrap()[..], b"012");
        let inline = BandChunk {
            uri: Some("/does/not/exist"),
            inline: Some(b"abc"),
            ..Default::default()
        };
        assert_eq!(&io.fetch(&inline).await.unwrap()[..], b"abc");

        let parent = format!(
            "{}/../{}/chunk.bin",
            dir.path().display(),
            dir.path().file_name().unwrap().to_str().unwrap()
        );
        let whole = io.fetch(&BandChunk::whole_object(&parent)).await.unwrap();
        assert_eq!(&whole[..], b"0123456789");

        let missing = BandChunk::whole_object("/does/not/exist");
        assert!(io.fetch(&missing).await.is_err());
        let fragment = format!("{file_url}#band=2");
        let err = io
            .fetch(&BandChunk::whole_object(&fragment))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("query or fragment"), "{err}");
        let past_end = BandChunk {
            uri: Some(path),
            offset: Some(8),
            size: Some(4),
            ..Default::default()
        };
        let err = io.fetch(&past_end).await.unwrap_err().to_string();
        assert!(err.contains("returned 2 bytes"), "{err}");

        // Reads over the cap fail before any bytes are read.
        let capped = io.clone().with_max_fetch_bytes(5);
        let err = capped
            .fetch(&BandChunk::whole_object(path))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("is 10 bytes, more than the 5"), "{err}");
        let err = capped
            .fetch(&BandChunk {
                size: Some(6),
                ..range
            })
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("is 6 bytes"), "{err}");
        assert_eq!(&capped.fetch(&range).await.unwrap()[..], b"234");
        let offset_only = BandChunk {
            uri: Some(path),
            offset: Some(2),
            ..Default::default()
        };
        let err = io.fetch(&offset_only).await.unwrap_err().to_string();
        assert!(err.contains("offset but no size"), "{err}");
    }

    #[tokio::test]
    async fn fetch_reads_an_etag_checksum_only_while_the_object_has_that_etag() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tile.bin");
        std::fs::write(&path, [11u8, 11, 11, 11]).unwrap();
        let path = path.to_str().unwrap();
        let io = ChunkIo::new(
            Arc::new(DefaultObjectStoreRegistry::new()),
            FetchLimits::new(1, 1 << 20),
        );
        let (store, object) = io.store(path).unwrap();
        let etag = store.head(&object).await.unwrap().e_tag.unwrap();
        let checksum = format!("ETAG:{etag}");
        let whole = BandChunk {
            checksum: Some(&checksum),
            ..BandChunk::whole_object(path)
        };
        let range = BandChunk {
            offset: Some(1),
            size: Some(2),
            ..whole
        };
        assert_eq!(&io.fetch(&whole).await.unwrap()[..], [11, 11, 11, 11]);
        assert_eq!(&io.fetch(&range).await.unwrap()[..], [11, 11]);

        // Replaced at the same uri: both reads fail rather than return the
        // new bytes.
        std::fs::write(path, [99u8, 99, 99, 99, 99]).unwrap();
        for chunk in [whole, range] {
            let err = io.fetch(&chunk).await.unwrap_err().to_string();
            assert!(err.contains("has changed since it was referenced"), "{err}");
        }

        // A checksum of another kind is not an etag and is not sent.
        let other = BandChunk {
            checksum: Some("SHA256:abc"),
            ..whole
        };
        assert_eq!(&io.fetch(&other).await.unwrap()[..], [99, 99, 99, 99, 99]);
    }

    #[tokio::test]
    async fn standard_codecs_fetch_and_decode_each_chunk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiles.bin");
        // Two 2x2 little-endian u16 chunks, back to back.
        let values: Vec<u8> = (1u16..=8).flat_map(u16::to_le_bytes).collect();
        std::fs::write(&path, &values).unwrap();
        let path = path.to_str().unwrap();
        let io = ChunkIo::new(
            Arc::new(DefaultObjectStoreRegistry::new()),
            // One request in flight at a time; results still come back in order.
            FetchLimits::new(1, 1 << 20),
        );
        let codecs = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let view = ViewEntries::identity_for_shape(&[2, 2]);
        let second = ChunkLoadRequest {
            chunk: BandChunk {
                uri: Some(path),
                offset: Some(8),
                size: Some(8),
                ..Default::default()
            },
            codecs,
            dim_names: &["y", "x"],
            source_shape: &[2, 2],
            view: &view,
            data_type: BandDataType::UInt16,
            fill_value: None,
        };
        let inline = ChunkLoadRequest {
            chunk: BandChunk {
                inline: Some(&values[..8]),
                ..Default::default()
            },
            ..second
        };

        let results = load(
            &io,
            &[(&StandardCodecs, &second), (&StandardCodecs, &inline)],
        )
        .await
        .unwrap();
        assert_eq!(results[0].bytes.as_slice(), &values[8..]);
        assert_eq!(results[1].bytes.as_slice(), &values[..8]);
        assert_eq!(results[0].source_shape, vec![2, 2]);
        assert_eq!(results[0].view, view);

        let short = ChunkLoadRequest {
            chunk: BandChunk {
                inline: Some(&values[..6]),
                ..Default::default()
            },
            ..second
        };
        assert!(load(&io, &[(&StandardCodecs, &short)]).await.is_err());
    }

    /// An in-memory store whose GET of `slow` waits until `last` has been
    /// requested, and whose GETs of `held/...` wait until released.
    #[derive(Debug)]
    struct GatedStore {
        inner: object_store::memory::InMemory,
        last_requested: tokio::sync::Notify,
        released: tokio::sync::Semaphore,
        delay: std::time::Duration,
        gets: std::sync::atomic::AtomicUsize,
    }

    impl GatedStore {
        fn new() -> Self {
            Self {
                inner: object_store::memory::InMemory::new(),
                last_requested: tokio::sync::Notify::new(),
                released: tokio::sync::Semaphore::new(0),
                delay: std::time::Duration::ZERO,
                gets: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn release(&self) {
            self.released
                .add_permits(tokio::sync::Semaphore::MAX_PERMITS / 2);
        }
    }

    impl fmt::Display for GatedStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "GatedStore")
        }
    }

    #[async_trait]
    impl ObjectStore for GatedStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            match location.as_ref() {
                "slow" => self.last_requested.notified().await,
                "last" => self.last_requested.notify_one(),
                held if held.starts_with("held/") => {
                    let _ = self.released.acquire().await.unwrap();
                }
                _ => {}
            }
            self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            tokio::time::sleep(self.delay).await;
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectPath>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    const BYTES_CODECS: &str = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;

    /// `store` at memory://gated, read under `limits`.
    fn gated_io(store: Arc<GatedStore>, limits: FetchLimits) -> ChunkIo {
        let registry = DefaultObjectStoreRegistry::new();
        registry.register_store(&Url::parse("memory://gated").unwrap(), store);
        ChunkIo::new(Arc::new(registry), limits)
    }

    /// Write a `size`-byte object at each of `names`, every byte `value`.
    async fn put_all(store: &GatedStore, names: &[String], size: usize) {
        for (value, name) in names.iter().enumerate() {
            store
                .put(
                    &ObjectPath::from(name.as_str()),
                    vec![value as u8; size].into(),
                )
                .await
                .unwrap();
        }
    }

    /// `UInt8` requests for all of each of `uris`, a `shape[0]`-byte range,
    /// so each reserves its bytes before it is requested.
    fn byte_requests<'a>(
        uris: &'a [String],
        shape: &'a [i64],
        view: &'a ViewEntries,
    ) -> Vec<ChunkLoadRequest<'a>> {
        uris.iter()
            .map(|uri| ChunkLoadRequest {
                chunk: BandChunk {
                    uri: Some(uri),
                    offset: Some(0),
                    size: Some(shape[0]),
                    ..Default::default()
                },
                codecs: BYTES_CODECS,
                dim_names: &["x"],
                source_shape: shape,
                view,
                data_type: BandDataType::UInt8,
                fill_value: None,
            })
            .collect()
    }

    #[tokio::test]
    async fn standard_codecs_do_not_hold_finished_loads_behind_a_slow_one() {
        let store = Arc::new(GatedStore::new());
        let names: Vec<String> = ["slow", "fast", "mid", "last"].map(String::from).into();
        put_all(&store, &names, 1).await;
        // `slow` finishes only once `last` has been requested, which needs
        // the read-ahead room `fast` gives back once it is decoded.
        let io = gated_io(store, FetchLimits::default());
        let uris: Vec<String> = names
            .iter()
            .map(|n| format!("memory://gated/{n}"))
            .collect();
        let view = ViewEntries::identity_for_shape(&[1]);
        let reqs = byte_requests(&uris, &[1], &view);
        let reqs: Vec<(&dyn ChunkCodec, _)> =
            reqs.iter().map(|r| (&StandardCodecs as _, r)).collect();

        let results = tokio::time::timeout(std::time::Duration::from_secs(10), load(&io, &reqs))
            .await
            .expect("a decoded chunk gave its read-ahead room back")
            .unwrap();
        let bytes: Vec<&[u8]> = results.iter().map(|r| r.bytes.as_slice()).collect();
        assert_eq!(bytes, [[0u8].as_slice(), &[1], &[2], &[3]]);
    }

    #[tokio::test]
    async fn bands_naming_one_chunk_fetch_it_once_and_each_decode_it() {
        let store = Arc::new(GatedStore::new());
        let names: Vec<String> = ["shared", "other"].map(String::from).into();
        put_all(&store, &names, 4).await;
        let limits = FetchLimits::new(4, 1 << 20);
        let io = gated_io(Arc::clone(&store), limits.clone());
        let uris: Vec<String> = ["shared", "other", "shared"]
            .iter()
            .map(|n| format!("memory://gated/{n}"))
            .collect();
        let view = ViewEntries::identity_for_shape(&[4]);
        let reqs = byte_requests(&uris, &[4], &view);
        let reqs: Vec<(&dyn ChunkCodec, _)> =
            reqs.iter().map(|r| (&StandardCodecs as _, r)).collect();

        let results = load(&io, &reqs).await.unwrap();
        let bytes: Vec<&[u8]> = results.iter().map(|r| r.bytes.as_slice()).collect();
        assert_eq!(bytes, [[0u8; 4].as_slice(), &[1; 4], &[0; 4]]);
        assert_eq!(store.gets.load(std::sync::atomic::Ordering::SeqCst), 2);
        // The shared chunk's reservation went once both of its bands were
        // decoded.
        assert_eq!(limits.reserved_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_loads_share_the_session_limits() {
        // 32 objects of 1 KiB, loaded by 8 calls of 4 at once, under 3
        // requests and 5 KiB of the session's buffer.
        let mut store = GatedStore::new();
        store.delay = std::time::Duration::from_millis(5);
        let store = Arc::new(store);
        let names: Vec<String> = (0..32).map(|i| format!("tile{i}")).collect();
        put_all(&store, &names, 1024).await;
        let limits = FetchLimits::new(3, 5 * 1024);
        let io = gated_io(store, limits.clone());
        let uris: Vec<String> = names
            .iter()
            .map(|n| format!("memory://gated/{n}"))
            .collect();
        let view = ViewEntries::identity_for_shape(&[1024]);
        let reqs = byte_requests(&uris, &[1024], &view);

        let calls = reqs.chunks(4).map(|batch| {
            let batch: Vec<(&dyn ChunkCodec, _)> =
                batch.iter().map(|r| (&StandardCodecs as _, r)).collect();
            let io = io.clone();
            async move { load(&io, &batch).await }
        });
        let results = futures::future::try_join_all(calls).await.unwrap();
        for (i, result) in results.iter().flatten().enumerate() {
            assert_eq!(result.bytes.as_slice(), vec![i as u8; 1024]);
        }
        // The calls together wanted more of both, and got only these.
        assert_eq!(limits.peak_requests(), 3);
        assert_eq!(limits.peak_reserved_bytes(), 5 * 1024);
        // Every reservation was returned once its chunk was decoded.
        assert_eq!(limits.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn one_call_reads_only_a_few_chunks_ahead() {
        let store = Arc::new(GatedStore::new());
        let names: Vec<String> = (0..20).map(|i| format!("tile{i}")).collect();
        put_all(&store, &names, 100).await;
        let limits = FetchLimits::new(64, 1 << 20);
        let io = gated_io(store, limits.clone());
        let uris: Vec<String> = names
            .iter()
            .map(|n| format!("memory://gated/{n}"))
            .collect();
        let view = ViewEntries::identity_for_shape(&[100]);
        let reqs = byte_requests(&uris, &[100], &view);
        let reqs: Vec<(&dyn ChunkCodec, _)> =
            reqs.iter().map(|r| (&StandardCodecs as _, r)).collect();

        load(&io, &reqs).await.unwrap();
        // The chunk being decoded and READ_AHEAD behind it, however much
        // of the budget is free.
        assert!(
            limits.peak_reserved_bytes() <= (READ_AHEAD + 1) * 100,
            "{}",
            limits.peak_reserved_bytes()
        );
    }

    #[tokio::test]
    async fn loads_that_together_want_more_than_the_budget_both_finish() {
        // Each call alone fits in the budget of 2 chunks a few times over in
        // read-ahead; together they want 6 chunks' bytes at once.
        let store = Arc::new(GatedStore::new());
        let names: Vec<String> = (0..12).map(|i| format!("tile{i}")).collect();
        put_all(&store, &names, 100).await;
        let limits = FetchLimits::new(64, 200);
        let io = gated_io(store, limits.clone());
        let uris: Vec<String> = names
            .iter()
            .map(|n| format!("memory://gated/{n}"))
            .collect();
        let view = ViewEntries::identity_for_shape(&[100]);
        let reqs = byte_requests(&uris, &[100], &view);
        let (first, second): (Vec<_>, Vec<_>) =
            reqs.iter().enumerate().partition(|(i, _)| i % 2 == 0);
        let first: Vec<(&dyn ChunkCodec, _)> = first
            .into_iter()
            .map(|(_, r)| (&StandardCodecs as _, r))
            .collect();
        let second: Vec<(&dyn ChunkCodec, _)> = second
            .into_iter()
            .map(|(_, r)| (&StandardCodecs as _, r))
            .collect();

        let (a, b) = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            futures::future::join(load(&io, &first), load(&io, &second)),
        )
        .await
        .expect("neither call waits forever on the other's reservations");
        assert_eq!(a.unwrap().len(), 6);
        assert_eq!(b.unwrap().len(), 6);
        assert_eq!(limits.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn a_call_still_gets_bytes_while_another_holds_a_long_batch_and_cancelling_returns_them()
    {
        // The long call's reads hang. It may take only READ_AHEAD + 1 of the
        // budget's 4 chunks, so a second call still gets one.
        let store = Arc::new(GatedStore::new());
        let held: Vec<String> = (0..10).map(|i| format!("held/{i}")).collect();
        put_all(&store, &held, 100).await;
        put_all(&store, &["free".to_string()], 100).await;
        let limits = FetchLimits::new(64, 400);
        let io = gated_io(Arc::clone(&store), limits.clone());
        let view = ViewEntries::identity_for_shape(&[100]);
        let held_uris: Vec<String> = held.iter().map(|n| format!("memory://gated/{n}")).collect();
        let held_reqs = byte_requests(&held_uris, &[100], &view);
        let held_reqs: Vec<(&dyn ChunkCodec, _)> = held_reqs
            .iter()
            .map(|r| (&StandardCodecs as _, r))
            .collect();
        let free_uri = ["memory://gated/free".to_string()];
        let free_reqs = byte_requests(&free_uri, &[100], &view);

        let mut long = Box::pin(load(&io, &held_reqs));
        // Let the long call start its reads.
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), long.as_mut())
                .await
                .is_err()
        );
        let short = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            load(&io, &[(&StandardCodecs, &free_reqs[0])]),
        )
        .await
        .expect("the long call left room in the budget")
        .unwrap();
        assert_eq!(short[0].bytes.as_slice(), [0u8; 100]);

        // Dropping the long call stops its reads and returns their slots and
        // reservations, even though the store never answered them.
        drop(long);
        for _ in 0..100 {
            if limits.in_flight_requests() == 0 && limits.reserved_bytes() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(limits.in_flight_requests(), 0);
        assert_eq!(limits.reserved_bytes(), 0);
        store.release();
    }

    /// Whether `future` is still pending after a short while.
    async fn pending<T>(future: impl Future<Output = T>) -> bool {
        tokio::time::timeout(std::time::Duration::from_millis(50), future)
            .await
            .is_err()
    }

    #[tokio::test]
    async fn a_whole_object_waits_for_bytes_without_holding_a_request_slot() {
        // One request slot, 100 bytes, 50 held elsewhere. A 40-byte range
        // reserves its bytes and queues for the slot behind a 60-byte whole
        // object, which learns its size only once it has the slot and then
        // cannot reserve it. Waiting with its response open would hold the
        // slot the range needs, while the range holds bytes it needs.
        let store = Arc::new(GatedStore::new());
        for (name, value, size) in [("blocker", 0u8, 1), ("whole", 7, 60), ("part", 8, 40)] {
            store
                .put(&ObjectPath::from(name), vec![value; size].into())
                .await
                .unwrap();
        }
        let limits = FetchLimits::new(1, 100);
        let io = gated_io(store, limits.clone());
        let held = limits.reserve_bytes(50).await;
        let (blocker_store, blocker_path) = io.store("memory://gated/blocker").unwrap();
        let blocker = blocker_store.get(&blocker_path).await.unwrap();

        let whole_chunk = BandChunk::whole_object("memory://gated/whole");
        let mut whole = Box::pin(io.fetch(&whole_chunk));
        assert!(pending(whole.as_mut()).await, "queued for the slot");
        let part_chunk = BandChunk {
            uri: Some("memory://gated/part"),
            offset: Some(0),
            size: Some(40),
            ..Default::default()
        };
        let mut part = Box::pin(io.fetch(&part_chunk));
        assert!(
            pending(part.as_mut()).await,
            "reserved, queued for the slot"
        );
        assert_eq!(limits.reserved_bytes(), 90);

        drop(blocker);
        let part = tokio::time::timeout(std::time::Duration::from_secs(10), part)
            .await
            .expect("the whole object gave its request slot back")
            .unwrap();
        assert_eq!(&part[..], [8u8; 40]);
        drop((part, held));
        let whole = tokio::time::timeout(std::time::Duration::from_secs(10), whole)
            .await
            .expect("the whole object gets its bytes once they are free")
            .unwrap();
        assert_eq!(&whole[..], [7u8; 60]);
        assert_eq!(whole.reserved_bytes(), 60);
    }

    #[tokio::test]
    async fn a_whole_object_read_again_fails_if_it_changed_meanwhile() {
        let store = Arc::new(GatedStore::new());
        store
            .put(&ObjectPath::from("whole"), vec![1u8; 60].into())
            .await
            .unwrap();
        let limits = FetchLimits::new(4, 100);
        let io = gated_io(Arc::clone(&store), limits.clone());
        let held = limits.reserve_bytes(50).await;
        let whole = BandChunk::whole_object("memory://gated/whole");
        let mut whole = Box::pin(io.fetch(&whole));
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), whole.as_mut())
                .await
                .is_err()
        );
        // Replaced while the read waited for its bytes.
        store
            .put(&ObjectPath::from("whole"), vec![2u8; 60].into())
            .await
            .unwrap();
        drop(held);
        let err = whole.await.unwrap_err().to_string();
        assert!(err.contains("changed"), "{err}");
    }

    #[tokio::test]
    async fn a_missing_whole_object_with_a_fill_value_loads_as_fill() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("c/0/0");
        let missing = missing.to_str().unwrap();
        let io = ChunkIo::new(
            Arc::new(DefaultObjectStoreRegistry::new()),
            FetchLimits::default(),
        );
        let view = ViewEntries::identity_for_shape(&[2, 2]);
        let req = ChunkLoadRequest {
            chunk: BandChunk::whole_object(missing),
            codecs: r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#,
            dim_names: &["y", "x"],
            source_shape: &[2, 2],
            view: &view,
            data_type: BandDataType::UInt16,
            fill_value: Some(&[7, 0]),
        };
        let results = load(&io, &[(&StandardCodecs, &req)]).await.unwrap();
        assert_eq!(results[0].bytes.as_slice(), [7, 0].repeat(4).as_slice());

        // Without a fill value, or for a byte range, a missing object is
        // an error.
        let no_fill = ChunkLoadRequest {
            fill_value: None,
            ..req
        };
        assert!(load(&io, &[(&StandardCodecs, &no_fill)]).await.is_err());
        let range = ChunkLoadRequest {
            chunk: BandChunk {
                offset: Some(0),
                size: Some(8),
                ..BandChunk::whole_object(missing)
            },
            ..req
        };
        assert!(load(&io, &[(&StandardCodecs, &range)]).await.is_err());
        // So is a file missing for a codec that reads whole files.
        let file_codec = NamedCodec("test.container");
        assert!(load(&io, &[(&file_codec, &req)]).await.is_err());
    }

    #[derive(Debug)]
    struct NamedCodec(&'static str);

    #[async_trait]
    impl ChunkCodec for NamedCodec {
        fn name(&self) -> &str {
            self.0
        }

        async fn decode(
            &self,
            _req: &ChunkLoadRequest<'_>,
            _chunk: FetchedChunk,
        ) -> Result<RasterLoadResult, ArrowError> {
            unreachable!("dispatch only")
        }
    }

    #[test]
    fn registry_routes_by_the_first_codec_name() {
        let mut registry = RasterLoaderRegistry::new();
        registry.register_codec(Arc::new(NamedCodec("sedona.gdal")));
        registry.register_codec(Arc::new(NamedCodec("test.container")));

        let name = |codecs: &str| registry.codec_for(codecs).unwrap().name().to_string();
        assert_eq!(
            name(r#"[{"name":"sedona.gdal","configuration":{"band":1}}]"#),
            "sedona.gdal"
        );
        assert_eq!(name(r#"["test.container","zstd"]"#), "test.container");
        assert_eq!(name(r#"["bytes","zstd"]"#), "standard");
        // Only the first codec picks the implementation.
        assert_eq!(name(r#"["bytes","sedona.gdal"]"#), "standard");
        assert!(registry.codec_for("[]").is_err());
        assert!(registry.codec_for("not json").is_err());
    }

    #[test]
    fn loader_config_has_chunk_io_once_object_stores_are_attached() {
        let registry = Arc::new(RwLock::new(RasterLoaderRegistry::new()));
        let config = RasterLoaderConfig::from_handle(registry);
        assert!(config.chunk_io().is_none());
        let config = config.with_object_stores(Arc::new(DefaultObjectStoreRegistry::new()));
        assert!(config.chunk_io().is_some());
    }
}
