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

//! The `sedona.gdal` chunk codec: GDAL decodes a whole file's bytes.
//!
//! A band whose `codecs` is `[{"name": "sedona.gdal", "configuration":
//! {"band": N}}]` holds a complete file GDAL can open (a GeoTIFF, a PNG, a
//! VRT, …) as its chunk, usually a whole object and possibly a byte range
//! that spans one file embedded in another. The codec fetches those bytes
//! through the session's [`ChunkIo`], hands them to GDAL as a `/vsimem/`
//! file, and reads band `N` (1-based, default 1) out of it.
//!
//! GDAL does no I/O of its own here, with one exception: a VRT's sources
//! are opened by GDAL, outside the session's object stores. A VRT's
//! relative source paths resolve against `/vsimem/`, so only absolute
//! sources are found.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use arrow_schema::ArrowError;
use async_trait::async_trait;
use datafusion_common::DataFusionError;
use datafusion_common_runtime::SpawnedTask;
use futures::StreamExt;
use sedona_raster::chunk::{GDAL_CODEC, parse_codecs};
use sedona_raster::chunk_codec::{ChunkCodec, ChunkIo, ChunkLoadRequest, fetch_ahead};
use sedona_raster::raster_loader::RasterLoadResult;

use crate::gdal_common::with_gdal;
use crate::raster_loader::{CancelOnDrop, GdalLoader, ReadShape, read_file};

/// Loads `sedona.gdal` bands. See the [module docs](self).
#[derive(Debug, Default)]
pub struct GdalCodec;

impl GdalCodec {
    /// A `sedona.gdal` codec.
    pub fn new() -> Self {
        Self
    }
}

/// Source of unique `/vsimem/` names.
static MEM_FILE_ID: AtomicU64 = AtomicU64::new(0);

/// `/vsimem/` files that are unlinked when this is dropped, so a load that
/// fails or is cancelled leaves none behind.
#[derive(Default)]
struct MemFiles(Vec<String>);

impl Drop for MemFiles {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        let _ = with_gdal(|gdal| {
            for name in &self.0 {
                let _ = gdal.unlink_mem_file(name);
            }
            Ok(())
        });
    }
}

/// The band (1-based) a request's `sedona.gdal` codec reads.
fn band_of(req: &ChunkLoadRequest<'_>) -> Result<usize, ArrowError> {
    let invalid = |msg: String| ArrowError::InvalidArgumentError(msg);
    let codecs = parse_codecs(req.codecs).map_err(|e| invalid(e.to_string()))?;
    let [codec] = codecs.as_slice() else {
        return Err(invalid(format!(
            "'{GDAL_CODEC}' must be the only codec of a band, got {}",
            req.codecs
        )));
    };
    if codec.name != GDAL_CODEC {
        return Err(invalid(format!(
            "codec '{}' is not '{GDAL_CODEC}'",
            codec.name
        )));
    }
    let band = codec
        .config_i64("band")
        .map_err(|e| invalid(e.to_string()))?
        .unwrap_or(1);
    usize::try_from(band)
        .ok()
        .filter(|band| *band >= 1)
        .ok_or_else(|| {
            invalid(format!(
                "'{GDAL_CODEC}' band must be at least 1, got {band}"
            ))
        })
}

/// What names the chunk in errors: its `uri`, or a note that it is inline.
fn chunk_label<'a>(req: &ChunkLoadRequest<'a>) -> &'a str {
    req.chunk.uri.unwrap_or("<inline chunk>")
}

/// The file name GDAL sees for a chunk: the last segment of its `uri`, so
/// drivers that look at the extension still can.
fn file_name<'a>(req: &ChunkLoadRequest<'a>) -> &'a str {
    req.chunk
        .uri
        .and_then(|uri| uri.rsplit('/').next())
        .filter(|name| !name.is_empty())
        .unwrap_or("chunk")
}

#[async_trait]
impl ChunkCodec for GdalCodec {
    fn name(&self) -> &str {
        GDAL_CODEC
    }

    async fn load(
        &self,
        reqs: &[&ChunkLoadRequest<'_>],
        io: &ChunkIo,
    ) -> Result<Vec<RasterLoadResult>, ArrowError> {
        // One `/vsimem/` file per distinct chunk, so bands of one file are
        // fetched once and read from one open dataset.
        let mut paths: Vec<String> = Vec::new();
        let mut chunks = Vec::new();
        let mut members: Vec<Vec<usize>> = Vec::new();
        let mut file_of = HashMap::new();
        let mut reads = Vec::with_capacity(reqs.len());
        for (req_idx, req) in reqs.iter().enumerate() {
            let band = band_of(req)?;
            // The checksum is part of the key: rows that name one file
            // with different checksums each have theirs checked.
            let key = (
                req.chunk.uri,
                req.chunk.offset,
                req.chunk.size,
                req.chunk.checksum,
                req.chunk.inline,
            );
            let file = *file_of.entry(key).or_insert_with(|| {
                let id = MEM_FILE_ID.fetch_add(1, Ordering::Relaxed);
                paths.push(format!("/vsimem/sedona_chunk_{id}_{}", file_name(req)));
                chunks.push(req.chunk);
                members.push(Vec::new());
                paths.len() - 1
            });
            members[file].push(req_idx);
            reads.push(Some(GdalLoader::validate_read(
                chunk_label(req),
                paths[file].clone(),
                band,
                &ReadShape {
                    dim_names: req.dim_names,
                    source_shape: req.source_shape,
                    view: req.view,
                    data_type: req.data_type,
                },
            )?));
        }

        // Files are fetched a few ahead (`fetch_ahead`) and read one at a
        // time on the blocking pool, in the order they arrive: each is
        // copied into GDAL's memory, its windows read, and its copy
        // unlinked. Its reservation of the session's buffer goes once that
        // is done. GDAL opens nothing outside memory here, so no permit of
        // the GDAL I/O budget is taken.
        let cancel = Arc::new(AtomicBool::new(false));
        let _cancel_on_drop = CancelOnDrop(Arc::clone(&cancel));
        let mut file_reqs: Vec<_> = members
            .into_iter()
            .map(|member_idxs| {
                member_idxs
                    .into_iter()
                    .map(|i| (i, reads[i].take().expect("each request reads one file")))
                    .collect::<Vec<_>>()
            })
            .map(Some)
            .collect();
        let mut paths: Vec<Option<String>> = paths.into_iter().map(Some).collect();
        let mut results: Vec<Option<RasterLoadResult>> = reqs.iter().map(|_| None).collect();
        let mut fetched = std::pin::pin!(fetch_ahead(io, chunks));
        while let Some((file, chunk)) = fetched.next().await {
            let mut chunk = chunk?;
            let path = paths[file].take().expect("each file is fetched once");
            let file_reqs = file_reqs[file].take().expect("each file is fetched once");
            let cancel = Arc::clone(&cancel);
            let read = SpawnedTask::spawn_blocking(move || {
                let bytes = chunk.take_bytes();
                with_gdal(|gdal| {
                    gdal.create_mem_file(&path, &bytes)
                        .map_err(|e| DataFusionError::External(Box::new(e)))
                })?;
                // GDAL holds its own copy, unlinked when this returns.
                drop(bytes);
                let _mem_file = MemFiles(vec![path]);
                let read = read_file(file_reqs, &cancel);
                // The reservation goes with the copy it accounts for.
                drop(_mem_file);
                drop(chunk);
                read
            });
            let read = read
                .await
                .map_err(|e| {
                    ArrowError::ExternalError(Box::new(
                        sedona_common::sedona_internal_datafusion_err!(
                            "GDAL chunk codec task panicked: {e}"
                        ),
                    ))
                })?
                .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
            for (req_idx, result) in read {
                results[req_idx] = Some(result);
            }
        }
        Ok(results
            .into_iter()
            .map(|result| result.expect("every file was read or the call returned its error"))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use datafusion_execution::object_store::DefaultObjectStoreRegistry;
    use object_store::ObjectStoreExt;
    use sedona_gdal::raster::types::Buffer as GdalBuffer;
    use sedona_raster::chunk::{BandChunk, gdal_codecs};
    use sedona_raster::fetch_limits::FetchLimits;
    use sedona_raster::view_entries::{ViewEntries, ViewEntry};
    use sedona_schema::raster::BandDataType;

    #[tokio::test]
    async fn gdal_codec_reads_bands_of_a_fetched_file() {
        // An 8x8 two-band UInt8 GeoTIFF: band 1 counts up, band 2 down.
        let dir = tempfile::tempdir().unwrap();
        let path = dir
            .path()
            .join("two-band.tif")
            .to_string_lossy()
            .to_string();
        with_gdal(|gdal| {
            let driver = gdal.get_driver_by_name("GTiff").unwrap();
            let dataset = driver.create_with_band_type::<u8>(&path, 8, 8, 2).unwrap();
            for band in [1, 2] {
                let pixels: Vec<u8> = (0..64u8)
                    .map(|i| if band == 1 { i } else { 255 - i })
                    .collect();
                let mut buffer = GdalBuffer::new((8, 8), pixels);
                dataset
                    .rasterband(band)
                    .unwrap()
                    .write((0, 0), (8, 8), &mut buffer)
                    .unwrap();
            }
            Ok(())
        })
        .unwrap();
        let file_bytes = std::fs::read(&path).unwrap();
        let io = ChunkIo::new(
            Arc::new(DefaultObjectStoreRegistry::new()),
            // One request in flight at a time.
            FetchLimits::new(1, 1 << 20),
        );

        let full = ViewEntries::identity_for_shape(&[8, 8]);
        let band_1 = gdal_codecs(1);
        let band_2 = gdal_codecs(2);
        let fetched_band_1 = ChunkLoadRequest {
            chunk: BandChunk::whole_object(&path),
            codecs: &band_1,
            dim_names: &["y", "x"],
            source_shape: &[8, 8],
            view: &full,
            data_type: BandDataType::UInt8,
            fill_value: None,
        };
        let fetched_band_2 = ChunkLoadRequest {
            codecs: &band_2,
            ..fetched_band_1
        };
        // Rows 2..5, columns 4..6, read as a window.
        let window = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 2,
                step: 1,
                steps: 3,
            },
            ViewEntry {
                source_axis: 1,
                start: 4,
                step: 1,
                steps: 2,
            },
        ]);
        let inline_window = ChunkLoadRequest {
            chunk: BandChunk {
                inline: Some(&file_bytes),
                ..Default::default()
            },
            view: &window,
            ..fetched_band_1
        };

        let results = GdalCodec::new()
            .load(&[&fetched_band_1, &inline_window, &fetched_band_2], &io)
            .await
            .unwrap();
        assert_eq!(results[0].bytes.as_slice(), (0..64u8).collect::<Vec<_>>());
        assert_eq!(
            results[2].bytes.as_slice(),
            (0..64u8).map(|i| 255 - i).collect::<Vec<_>>()
        );
        assert_eq!(results[0].source_shape, vec![8, 8]);
        assert_eq!(results[1].bytes.as_slice(), &[20, 21, 28, 29, 36, 37]);
        assert_eq!(results[1].source_shape, vec![3, 2]);
        assert!(results[1].view.is_identity(&[3, 2]));
        // The fetched file's bytes were reserved until it was read, and the
        // inline one reserved nothing.
        assert_eq!(io.limits().peak_reserved_bytes(), file_bytes.len());
        assert_eq!(io.limits().reserved_bytes(), 0);

        // Reading a band the file does not have, or a pixel type it does
        // not hold, fails.
        let band_3 = gdal_codecs(3);
        let missing_band = ChunkLoadRequest {
            codecs: &band_3,
            ..fetched_band_1
        };
        assert!(GdalCodec::new().load(&[&missing_band], &io).await.is_err());
        let wrong_type = ChunkLoadRequest {
            data_type: BandDataType::UInt16,
            ..fetched_band_1
        };
        let err = GdalCodec::new()
            .load(&[&wrong_type], &io)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("UInt8"), "{err}");
    }

    #[tokio::test]
    async fn gdal_codec_checks_each_checksum_of_a_file_it_fetches() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tile.tif").to_string_lossy().to_string();
        let write_tif = |dest: &str, value: u8| {
            with_gdal(|gdal| {
                let driver = gdal.get_driver_by_name("GTiff").unwrap();
                let dataset = driver.create_with_band_type::<u8>(dest, 2, 2, 1).unwrap();
                let mut buffer = GdalBuffer::new((2, 2), vec![value; 4]);
                dataset
                    .rasterband(1)
                    .unwrap()
                    .write((0, 0), (2, 2), &mut buffer)
                    .unwrap();
                Ok(())
            })
            .unwrap();
        };
        write_tif(&path, 11);
        let io = ChunkIo::new(
            Arc::new(DefaultObjectStoreRegistry::new()),
            FetchLimits::new(1, 1 << 20),
        );
        let (store, object) = io.store(&path).unwrap();
        let etag = store.head(&object).await.unwrap().e_tag.unwrap();
        let stale = format!("ETAG:{etag}");
        // Replace the file (a new inode, so a new etag).
        let replacement = dir.path().join("new.tif").to_string_lossy().to_string();
        write_tif(&replacement, 99);
        std::fs::rename(&replacement, &path).unwrap();

        let full = ViewEntries::identity_for_shape(&[2, 2]);
        let codecs = gdal_codecs(1);
        let unchecked = ChunkLoadRequest {
            chunk: BandChunk::whole_object(&path),
            codecs: &codecs,
            dim_names: &["y", "x"],
            source_shape: &[2, 2],
            view: &full,
            data_type: BandDataType::UInt8,
            fill_value: None,
        };
        let checked = ChunkLoadRequest {
            chunk: BandChunk {
                checksum: Some(&stale),
                ..BandChunk::whole_object(&path)
            },
            ..unchecked
        };
        // The unchecked row comes first; the stale row is still checked.
        let err = GdalCodec::new()
            .load(&[&unchecked, &checked], &io)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("has changed since it was referenced"), "{err}");
        let results = GdalCodec::new().load(&[&unchecked], &io).await.unwrap();
        assert_eq!(results[0].bytes.as_slice(), &[99; 4]);
    }

    #[tokio::test]
    async fn gdal_codec_rejects_codecs_it_does_not_own() {
        let io = ChunkIo::new(
            Arc::new(DefaultObjectStoreRegistry::new()),
            FetchLimits::default(),
        );
        let full = ViewEntries::identity_for_shape(&[1, 1]);
        for (codecs, expected) in [
            (
                r#"[{"name":"sedona.gdal","configuration":{"band":0}}]"#,
                "at least 1",
            ),
            (r#"["sedona.gdal","zstd"]"#, "only codec"),
            (r#"["zstd"]"#, "is not 'sedona.gdal'"),
        ] {
            let req = ChunkLoadRequest {
                chunk: BandChunk::whole_object("/unused.tif"),
                codecs,
                dim_names: &["y", "x"],
                source_shape: &[1, 1],
                view: &full,
                data_type: BandDataType::UInt8,
                fill_value: None,
            };
            let err = GdalCodec::new()
                .load(&[&req], &io)
                .await
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected), "{codecs}: {err}");
        }
    }
}
