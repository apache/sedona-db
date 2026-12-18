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
//! A [`ChunkCodec`] turns bands' [`BandChunk`]s into their buffers. The
//! core resolves a band's `codecs` to one implementation through the
//! [`RasterLoaderRegistry`](crate::raster_loader::RasterLoaderRegistry)
//! and calls it with a [`ChunkIo`], the session's way to read objects.
//! What an implementation reads is its own business: the standard Zarr
//! v3 codecs ([`StandardCodecs`]) fetch the chunk's bytes and decode them,
//! a GDAL codec decodes a whole file's bytes, and a Zarr store codec reads
//! the array the chunk's `uri` names. The core does not tell them apart.
//!
//! Every implementation receives the band's view and may apply it,
//! returning only the visible region; its [`RasterLoadResult`] says
//! whether it did.

use std::fmt;
use std::ops::Range;
use std::path::Component;
use std::sync::Arc;

use arrow_schema::ArrowError;
use async_trait::async_trait;
use bytes::Bytes;
use datafusion_execution::object_store::ObjectStoreRegistry;
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path as ObjectPath;
use object_store::{GetOptions, ObjectStore};
use sedona_schema::raster::BandDataType;
use url::Url;

use crate::chunk::{BandChunk, ETAG_CHECKSUM_PREFIX, decode_chunk};
use crate::io_budget::RasterIoBudget;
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

/// Loads bands whose `codecs` start with a codec it is registered for. See
/// the [module docs](self).
///
/// A call carries every band of a batch that resolved to this
/// implementation, so it can share work across them (one open of a file
/// several bands read) and must return one result per request, in order.
#[async_trait]
pub trait ChunkCodec: Send + Sync + fmt::Debug {
    /// The codec name this implementation is registered for, matched
    /// against the first codec of a band's `codecs`.
    fn name(&self) -> &str;

    /// Load each request's band.
    async fn load(
        &self,
        reqs: &[&ChunkLoadRequest<'_>],
        io: &ChunkIo,
    ) -> Result<Vec<RasterLoadResult>, ArrowError>;
}

/// The session's means of reading objects, handed to every
/// [`ChunkCodec`] call: its object stores, resolved by URL as DataFusion
/// resolves table locations, and its budget of blocking raster I/O.
#[derive(Clone)]
pub struct ChunkIo {
    stores: Arc<dyn ObjectStoreRegistry>,
    budget: RasterIoBudget,
    max_fetch_bytes: u64,
}

impl ChunkIo {
    /// Read through `stores`; blocking readers share `budget`.
    pub fn new(stores: Arc<dyn ObjectStoreRegistry>, budget: RasterIoBudget) -> Self {
        Self {
            stores,
            budget,
            max_fetch_bytes: MAX_CHUNK_FETCH_BYTES,
        }
    }

    #[cfg(test)]
    fn with_max_fetch_bytes(mut self, max_fetch_bytes: u64) -> Self {
        self.max_fetch_bytes = max_fetch_bytes;
        self
    }

    /// The budget a blocking reader takes a permit of per file it reads
    /// (see [`crate::io_budget`]). [`Self::fetch`] reads asynchronously
    /// and takes none: the budget has no async wait, by design.
    pub fn budget(&self) -> &RasterIoBudget {
        &self.budget
    }

    /// The most fetches one `load` call keeps in flight at once: the
    /// budget's limit (`sedona.raster.io_concurrency`). It bounds the bytes
    /// a call holds before decoding, not fetches across the session; each
    /// partition's calls get their own.
    pub fn fetch_concurrency(&self) -> usize {
        self.budget.limit().max(1)
    }

    /// The session's store for `uri` and the object's path within it. A
    /// bare path is a local file. A URL with a query or a fragment is an
    /// error: an object key's `?` or `#` must be percent-encoded.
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
        Ok((store, path))
    }

    /// The chunk's encoded bytes: its `inline` bytes, or the `offset` and
    /// `size` byte range of `uri`, or all of `uri` when neither is set.
    /// A read of more than [`MAX_CHUNK_FETCH_BYTES`] is an error, checked
    /// before any bytes are read. A chunk whose `checksum` is `ETAG:<etag>`
    /// is read only if the object still has that etag (`If-Match`), so an
    /// object replaced at the same uri is an error rather than other bytes.
    pub async fn fetch(&self, chunk: &BandChunk<'_>) -> Result<Bytes, ArrowError> {
        chunk
            .validate()
            .map_err(|e| ArrowError::InvalidArgumentError(e.to_string()))?;
        if let Some(inline) = chunk.inline {
            return Ok(Bytes::copy_from_slice(inline));
        }
        let uri = chunk
            .uri
            .expect("validated: a chunk without inline bytes has a uri");
        let (store, path) = self.store(uri)?;
        let range = byte_range(chunk);
        let too_large = |size: u64| {
            ArrowError::InvalidArgumentError(format!(
                "chunk '{uri}' is {size} bytes, more than the {} a chunk may be \
                 fetched with; reference a byte range of it instead",
                self.max_fetch_bytes
            ))
        };
        if let Some(range) = &range
            && range.end - range.start > self.max_fetch_bytes
        {
            return Err(too_large(range.end - range.start));
        }
        let etag = chunk
            .checksum
            .and_then(|checksum| checksum.strip_prefix(ETAG_CHECKSUM_PREFIX));
        let options = GetOptions::default()
            .with_if_match(etag)
            .with_range(range.clone());
        let read = match store.get_opts(&path, options).await {
            Ok(result) if range.is_none() && result.meta.size > self.max_fetch_bytes => {
                return Err(too_large(result.meta.size));
            }
            Ok(result) => result.bytes().await,
            Err(e) => Err(e),
        };
        let bytes = read.map_err(|e| match (e, etag) {
            (object_store::Error::Precondition { .. }, Some(etag)) => {
                ArrowError::InvalidArgumentError(format!(
                    "chunk '{uri}' has changed since it was referenced: its etag \
                     is no longer '{etag}'"
                ))
            }
            (e, _) => ArrowError::ExternalError(Box::new(e)),
        })?;
        if let Some(range) = range
            && bytes.len() as u64 != range.end - range.start
        {
            return Err(ArrowError::InvalidArgumentError(format!(
                "chunk range {range:?} of '{uri}' returned {} bytes; the object ends \
                 before the range does",
                bytes.len()
            )));
        }
        Ok(bytes)
    }
}

impl fmt::Debug for ChunkIo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChunkIo")
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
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

/// The standard Zarr v3 codecs: each band's chunk bytes are fetched and
/// decoded with [`decode_chunk`]. Whatever the registry has no other
/// implementation for resolves here. The whole chunk is returned, view
/// unresolved.
#[derive(Debug, Default)]
pub struct StandardCodecs;

#[async_trait]
impl ChunkCodec for StandardCodecs {
    fn name(&self) -> &str {
        "standard"
    }

    async fn load(
        &self,
        reqs: &[&ChunkLoadRequest<'_>],
        io: &ChunkIo,
    ) -> Result<Vec<RasterLoadResult>, ArrowError> {
        // At most `fetch_concurrency` chunks are fetched or decoding at
        // once. Decoding (decompression) runs on the blocking pool. A load
        // gives its slot back as soon as it finishes, whatever order the
        // loads finish in, so a slow fetch holds only its own slot; results
        // are placed by request index. Futures do nothing until polled, so
        // building them all up front starts no work early.
        let loads: Vec<_> = reqs
            .iter()
            .enumerate()
            .map(|(idx, req)| indexed(idx, fetch_and_decode(req, io)))
            .collect();
        let mut finished = futures::stream::iter(loads).buffer_unordered(io.fetch_concurrency());
        let mut results: Vec<Option<RasterLoadResult>> = reqs.iter().map(|_| None).collect();
        while let Some((idx, result)) = finished.try_next().await? {
            results[idx] = Some(result);
        }
        Ok(results
            .into_iter()
            .map(|result| result.expect("every load finished or the call returned its error"))
            .collect())
    }
}

/// `load`'s result tagged with its request index.
async fn indexed<T>(
    idx: usize,
    load: impl Future<Output = Result<T, ArrowError>>,
) -> Result<(usize, T), ArrowError> {
    load.await.map(|result| (idx, result))
}

/// Fetch one request's chunk and decode it on the blocking pool.
async fn fetch_and_decode(
    req: &ChunkLoadRequest<'_>,
    io: &ChunkIo,
) -> Result<RasterLoadResult, ArrowError> {
    let bytes = io.fetch(&req.chunk).await?;
    let codecs = req.codecs.to_string();
    let shape = req.source_shape.to_vec();
    let data_type = req.data_type;
    let fill_value = req.fill_value.map(<[u8]>::to_vec);
    let decoded = tokio::task::spawn_blocking(move || {
        decode_chunk(&codecs, &bytes, &shape, data_type, fill_value.as_deref())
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
            RasterIoBudget::default(),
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
            RasterIoBudget::new(1),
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
            // One fetch in flight at a time; results still come back in order.
            RasterIoBudget::new(1),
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

        let results = StandardCodecs.load(&[&second, &inline], &io).await.unwrap();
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
        assert!(StandardCodecs.load(&[&short], &io).await.is_err());
    }

    /// An in-memory store whose GET of `slow` waits until `last` has been
    /// requested.
    #[derive(Debug)]
    struct GatedStore {
        inner: object_store::memory::InMemory,
        last_requested: tokio::sync::Notify,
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
                _ => {}
            }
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

    #[tokio::test]
    async fn standard_codecs_do_not_hold_finished_loads_behind_a_slow_one() {
        let store = Arc::new(GatedStore {
            inner: object_store::memory::InMemory::new(),
            last_requested: tokio::sync::Notify::new(),
        });
        for (name, value) in [("slow", 1u8), ("fast", 2), ("last", 3)] {
            store
                .put(&ObjectPath::from(name), vec![value].into())
                .await
                .unwrap();
        }
        let registry = DefaultObjectStoreRegistry::new();
        registry.register_store(&Url::parse("memory://gated").unwrap(), store);
        // Two loads at a time. `slow` finishes only once `last` has been
        // requested, which needs the slot `fast` gives back on finishing.
        let io = ChunkIo::new(Arc::new(registry), RasterIoBudget::new(2));
        let codecs = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let view = ViewEntries::identity_for_shape(&[1]);
        let request = |uri| ChunkLoadRequest {
            chunk: BandChunk::whole_object(uri),
            codecs,
            dim_names: &["x"],
            source_shape: &[1],
            view: &view,
            data_type: BandDataType::UInt8,
            fill_value: None,
        };
        let (slow, fast, last) = (
            request("memory://gated/slow"),
            request("memory://gated/fast"),
            request("memory://gated/last"),
        );

        let results = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            StandardCodecs.load(&[&slow, &fast, &last], &io),
        )
        .await
        .expect("a finished load gave its slot back")
        .unwrap();
        let bytes: Vec<&[u8]> = results.iter().map(|r| r.bytes.as_slice()).collect();
        assert_eq!(bytes, [[1u8].as_slice(), &[2], &[3]]);
    }

    #[derive(Debug)]
    struct NamedCodec(&'static str);

    #[async_trait]
    impl ChunkCodec for NamedCodec {
        fn name(&self) -> &str {
            self.0
        }

        async fn load(
            &self,
            _reqs: &[&ChunkLoadRequest<'_>],
            _io: &ChunkIo,
        ) -> Result<Vec<RasterLoadResult>, ArrowError> {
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
