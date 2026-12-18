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

//! The `sedona.zarr` chunk codec: a band read out of a whole Zarr store.
//!
//! A band whose `codecs` is `[{"name": "sedona.zarr", "configuration":
//! {"array": "<path>"}}]` holds a Zarr store as its chunk: `chunk.uri` is
//! the store root and `array` the array's path in it. The codec opens the
//! array through the session's object stores (via [`ChunkIo::store`]) and
//! reads the region the band's view covers, so only the chunks under the
//! view are fetched. It is the one codec besides `sedona.gdal` that does its
//! own I/O, because a container's layout is only known once it is opened.
//!
//! A band holding one Zarr chunk does not use this codec: it carries the
//! chunk's byte range and the array's own codecs, which the standard codecs
//! decode.

use arrow_schema::ArrowError;
use async_trait::async_trait;
use sedona_raster::chunk::{ZARR_CODEC, parse_codecs};
use sedona_raster::chunk_codec::{ChunkCodec, ChunkIo, ChunkLoadRequest};
use sedona_raster::raster_loader::{RasterLoadRequest, RasterLoadResult};

use crate::raster_loader::ZarrLoader;
use crate::source_uri::build_array_anchor;

/// The `sedona.zarr` codec. It keeps the Zarr loader's caches of opened
/// arrays and shard indexes across calls.
#[derive(Debug, Default)]
pub struct ZarrCodec {
    loader: ZarrLoader,
}

impl ZarrCodec {
    /// A `sedona.zarr` codec with the Zarr loader's default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// A `sedona.zarr` codec reading through `loader` (for its concurrency
    /// and cache settings).
    pub fn with_loader(loader: ZarrLoader) -> Self {
        Self { loader }
    }
}

/// The array path a `sedona.zarr` band reads, and its store root.
fn array_of<'a>(req: &ChunkLoadRequest<'a>) -> Result<(&'a str, String), ArrowError> {
    let invalid = |msg: String| ArrowError::InvalidArgumentError(msg);
    let codecs = parse_codecs(req.codecs).map_err(|e| invalid(e.to_string()))?;
    let [codec] = codecs.as_slice() else {
        return Err(invalid(format!(
            "'{ZARR_CODEC}' must be the only codec of a band, got {}",
            req.codecs
        )));
    };
    if codec.name != ZARR_CODEC {
        return Err(invalid(format!(
            "codec '{}' is not '{ZARR_CODEC}'",
            codec.name
        )));
    }
    let array = codec
        .config_str("array")
        .map_err(|e| invalid(e.to_string()))?
        .ok_or_else(|| invalid(format!("'{ZARR_CODEC}' needs an `array` configuration")))?;
    if let Some(key) = codec.configuration.keys().find(|key| *key != "array") {
        return Err(invalid(format!(
            "'{ZARR_CODEC}' reads a whole array and takes only `array`, got `{key}`"
        )));
    }
    let chunk = req.chunk;
    let store = match chunk.uri {
        Some(uri) if chunk.offset.is_none() && chunk.size.is_none() && chunk.inline.is_none() => {
            uri
        }
        _ => {
            return Err(invalid(format!(
                "a '{ZARR_CODEC}' chunk is a whole store: a uri with no offset, size or \
                 inline bytes, got {chunk:?}"
            )));
        }
    };
    if store.contains('#') {
        return Err(invalid(format!(
            "'{ZARR_CODEC}' store uri '{store}' has a fragment; percent-encode '#' in a key"
        )));
    }
    Ok((store, array.to_string()))
}

#[async_trait]
impl ChunkCodec for ZarrCodec {
    fn name(&self) -> &str {
        ZARR_CODEC
    }

    async fn load(
        &self,
        reqs: &[&ChunkLoadRequest<'_>],
        io: &ChunkIo,
    ) -> Result<Vec<RasterLoadResult>, ArrowError> {
        // The Zarr loader addresses an array by an anchor URI, the store
        // root with the array path in its fragment.
        let anchors = reqs
            .iter()
            .map(|req| {
                let (store, array) = array_of(req)?;
                Ok(build_array_anchor(store, &array))
            })
            .collect::<Result<Vec<_>, ArrowError>>()?;
        let loads: Vec<RasterLoadRequest<'_>> = reqs
            .iter()
            .zip(&anchors)
            .map(|(req, anchor)| RasterLoadRequest {
                uri: anchor,
                dim_names: req.dim_names,
                source_shape: req.source_shape,
                view: req.view,
                data_type: req.data_type,
            })
            .collect();
        let loads: Vec<&RasterLoadRequest<'_>> = loads.iter().collect();
        let resolve = |store_uri: &str| io.store(store_uri);
        self.loader.load_with(&loads, &resolve).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use datafusion_execution::object_store::{DefaultObjectStoreRegistry, ObjectStoreRegistry};
    use sedona_raster::chunk::{BandChunk, zarr_codecs};
    use sedona_raster::fetch_limits::FetchLimits;
    use sedona_raster::view_entries::{ViewEntries, ViewEntry};
    use sedona_schema::raster::BandDataType;
    use tempfile::TempDir;
    use zarrs::array::{ArrayBuilder, FillValue, data_type as zarr_dtype};
    use zarrs::group::GroupBuilder;
    use zarrs_filesystem::FilesystemStore;

    /// A store with a 2 x 6 UInt8 array `temperature` in 2 x 3 chunks: the
    /// left chunk holds `base..base + 6`, the right `base + 10..base + 16`.
    fn build_store(dir: &TempDir, base: u8) -> String {
        let path = dir.path().join("store.zarr");
        let store = Arc::new(FilesystemStore::new(&path).unwrap());
        GroupBuilder::new()
            .build(store.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();
        let array = ArrayBuilder::new(
            vec![2, 6],
            vec![2, 3],
            zarr_dtype::uint8(),
            FillValue::from(0u8),
        )
        .build(store, "/temperature")
        .unwrap();
        array.store_metadata().unwrap();
        array
            .store_chunk(&[0, 0], (base..base + 6).collect::<Vec<_>>())
            .unwrap();
        array
            .store_chunk(&[0, 1], (base + 10..base + 16).collect::<Vec<_>>())
            .unwrap();
        path.to_str().unwrap().to_string()
    }

    fn io() -> ChunkIo {
        ChunkIo::new(
            Arc::new(DefaultObjectStoreRegistry::new()),
            FetchLimits::default(),
        )
    }

    #[tokio::test]
    async fn zarr_codec_reads_an_array_of_a_store_through_the_session_stores() {
        let tmp = TempDir::new().unwrap();
        let path = build_store(&tmp, 10);
        let file_url = format!("file://{path}");
        let codecs = zarr_codecs("temperature");
        let whole = ViewEntries::identity_for_shape(&[2, 6]);
        // Columns 2..5: across both chunks.
        let window = ViewEntries::new(vec![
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
        let request = |uri, view| ChunkLoadRequest {
            chunk: BandChunk::whole_object(uri),
            codecs: &codecs,
            dim_names: &["y", "x"],
            source_shape: &[2, 6],
            view,
            data_type: BandDataType::UInt8,
            fill_value: None,
        };
        let by_path = request(&path, &whole);
        let by_url = request(&file_url, &window);

        let results = ZarrCodec::new()
            .load(&[&by_path, &by_url], &io())
            .await
            .unwrap();
        assert_eq!(
            results[0].bytes.as_slice(),
            &[10, 11, 12, 20, 21, 22, 13, 14, 15, 23, 24, 25]
        );
        assert_eq!(results[1].bytes.as_slice(), &[12, 20, 21, 15, 23, 24]);
        assert_eq!(results[1].source_shape, [2, 3]);
        assert!(results[1].view.is_identity(&[2, 3]));
    }

    #[tokio::test]
    async fn zarr_codec_reuses_an_opened_array_across_loads() {
        // The session wraps each store to limit its requests; the array
        // opened by one load is still found by the next.
        let tmp = TempDir::new().unwrap();
        let path = build_store(&tmp, 10);
        let codecs = zarr_codecs("temperature");
        let view = ViewEntries::identity_for_shape(&[2, 6]);
        let req = ChunkLoadRequest {
            chunk: BandChunk::whole_object(&path),
            codecs: &codecs,
            dim_names: &["y", "x"],
            source_shape: &[2, 6],
            view: &view,
            data_type: BandDataType::UInt8,
            fill_value: None,
        };
        let (codec, io) = (ZarrCodec::new(), io());
        for _ in 0..3 {
            codec.load(&[&req], &io).await.unwrap();
        }
        let stats = codec.loader.handle_stats();
        assert_eq!((stats.array_misses, stats.array_hits), (1, 2));
    }

    #[tokio::test]
    async fn zarr_codec_reopens_an_array_when_its_store_is_replaced() {
        let (first, second) = (TempDir::new().unwrap(), TempDir::new().unwrap());
        build_store(&first, 10);
        build_store(&second, 50);
        let registry = Arc::new(DefaultObjectStoreRegistry::new());
        let io = ChunkIo::new(registry.clone(), FetchLimits::default());
        let url = url::Url::parse("mem://bucket").unwrap();
        let codecs = zarr_codecs("temperature");
        let view = ViewEntries::identity_for_shape(&[2, 6]);
        let req = ChunkLoadRequest {
            chunk: BandChunk::whole_object("mem://bucket/store.zarr"),
            codecs: &codecs,
            dim_names: &["y", "x"],
            source_shape: &[2, 6],
            view: &view,
            data_type: BandDataType::UInt8,
            fill_value: None,
        };
        let codec = ZarrCodec::new();
        let mut firsts = Vec::new();
        for dir in [&first, &second] {
            let store = object_store::local::LocalFileSystem::new_with_prefix(dir.path()).unwrap();
            registry.register_store(&url, Arc::new(store));
            let results = codec.load(&[&req], &io).await.unwrap();
            firsts.push(results[0].bytes.as_slice()[0]);
        }
        assert_eq!(firsts, [10, 50]);
    }

    #[tokio::test]
    async fn zarr_codec_resolves_only_the_session_stores() {
        let codecs = zarr_codecs("temperature");
        let view = ViewEntries::identity_for_shape(&[2, 6]);
        let req = ChunkLoadRequest {
            chunk: BandChunk::whole_object("s3://no-such-bucket/store.zarr"),
            codecs: &codecs,
            dim_names: &["y", "x"],
            source_shape: &[2, 6],
            view: &view,
            data_type: BandDataType::UInt8,
            fill_value: None,
        };
        let err = ZarrCodec::new().load(&[&req], &io()).await.unwrap_err();
        assert!(err.to_string().contains("s3://no-such-bucket"), "{err}");
    }

    #[tokio::test]
    async fn zarr_codec_rejects_bands_it_cannot_read() {
        let view = ViewEntries::identity_for_shape(&[2, 6]);
        let load = |codecs: String, chunk: BandChunk<'static>| {
            let view = view.clone();
            async move {
                let req = ChunkLoadRequest {
                    chunk,
                    codecs: &codecs,
                    dim_names: &["y", "x"],
                    source_shape: &[2, 6],
                    view: &view,
                    data_type: BandDataType::UInt8,
                    fill_value: None,
                };
                ZarrCodec::new()
                    .load(&[&req], &io())
                    .await
                    .unwrap_err()
                    .to_string()
            }
        };
        let store = BandChunk::whole_object("/tmp/store.zarr");
        for (codecs, chunk, message) in [
            (r#"["sedona.zarr"]"#.to_string(), store, "needs an `array`"),
            (
                r#"[{"name":"sedona.zarr","configuration":{"array":1}}]"#.to_string(),
                store,
                "array",
            ),
            (
                r#"[{"name":"sedona.zarr","configuration":{"array":"a","chunk":[0,0]}}]"#
                    .to_string(),
                store,
                "takes only `array`",
            ),
            (r#"["zstd"]"#.to_string(), store, "is not 'sedona.zarr'"),
            (
                format!(
                    r#"[{},"zstd"]"#,
                    &zarr_codecs("a")[1..zarr_codecs("a").len() - 1]
                ),
                store,
                "only codec",
            ),
            (
                zarr_codecs("a"),
                BandChunk {
                    offset: Some(0),
                    size: Some(10),
                    ..store
                },
                "whole store",
            ),
            (
                zarr_codecs("a"),
                BandChunk::whole_object("/tmp/store.zarr#frag"),
                "fragment",
            ),
        ] {
            let err = load(codecs, chunk).await;
            assert!(err.contains(message), "{err}");
        }
    }
}
