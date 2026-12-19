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

//! The `sedona.zarr` chunk codec: a band that is a whole Zarr array.
//!
//! A band whose `codecs` is `[{"name": "sedona.zarr"}]` has the array's
//! `zarr.json` as its chunk (`<store>/<array>/zarr.json`), or its `.zarray`
//! when it is a Zarr v2 array. Decoding it
//! parses the metadata, reads the array's chunks under the band's view from
//! beside it, decodes each with the array's codecs, and returns the region
//! as one row-major buffer. A rectangular view reads only the chunks under
//! it and is returned resolved; any other view reads the whole array and is
//! returned for the caller to apply. A chunk whose key does not exist is the
//! array's fill value. A sharded array is read a whole shard at a time.
//!
//! It is the one codec that reads while decoding. Its reads go through the
//! session's object stores and request slots, a few chunks ahead of the
//! one being decoded, but reserve their bytes from the decoders' budget
//! ([`FetchLimits::for_decoders`](sedona_raster::fetch_limits::FetchLimits::for_decoders)):
//! the band being decoded already holds part of the main one.

use std::sync::Arc;

use arrow_buffer::Buffer;
use arrow_schema::ArrowError;
use async_trait::async_trait;
use futures::StreamExt;
use sedona_raster::band_builder::MAX_BAND_DATA_LEN;
use sedona_raster::chunk::{BandChunk, ZARR_CODEC, decode_chunk, parse_codecs};
use sedona_raster::chunk_codec::{
    ChunkCodec, ChunkIo, ChunkLoadRequest, FetchedChunk, READ_AHEAD, is_not_found,
};
use sedona_raster::raster_loader::RasterLoadResult;
use sedona_raster::view_entries::ViewEntries;
use sedona_schema::raster::BandDataType;
use zarrs::array::{Array, ArrayMetadata, ArrayMetadataOptions, ArraySubset};
use zarrs::config::MetadataConvertVersion;
use zarrs::storage::store::MemoryStore;

use crate::dtype::zarr_to_band_data_type;

/// The names a band's chunk `uri` may end in: an array's metadata object in
/// Zarr v3 and v2.
const ZARR_JSON: &str = "zarr.json";
const ZARRAY: &str = ".zarray";

/// Decodes `sedona.zarr` bands. See the [module docs](self).
#[derive(Debug)]
pub struct ZarrCodec {
    io: ChunkIo,
}

impl ZarrCodec {
    /// A `sedona.zarr` codec reading arrays' chunks through `io`. In a
    /// session, `io` reads the session's object stores under its
    /// [`FetchLimits::for_decoders`](sedona_raster::fetch_limits::FetchLimits::for_decoders).
    pub fn new(io: ChunkIo) -> Self {
        Self { io }
    }
}

fn invalid(msg: String) -> ArrowError {
    ArrowError::InvalidArgumentError(msg)
}

/// Check that `sedona.zarr` is a band's only codec, with no configuration,
/// and split its chunk's uri into the directory the array's metadata is in,
/// ending in `/` (where its chunk keys resolve), and the metadata's name.
fn split_metadata_uri<'a>(
    req: &ChunkLoadRequest<'a>,
) -> Result<(&'a str, &'static str), ArrowError> {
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
    if let Some(key) = codec.configuration.keys().next() {
        return Err(invalid(format!(
            "'{ZARR_CODEC}' takes no configuration, got `{key}`"
        )));
    }
    let chunk = req.chunk;
    let whole_object = chunk.offset.is_none() && chunk.size.is_none() && chunk.inline.is_none();
    chunk
        .uri
        .filter(|_| whole_object)
        .and_then(|uri| {
            [ZARR_JSON, ZARRAY].into_iter().find_map(|name| {
                let root = uri.strip_suffix(name)?;
                root.ends_with('/').then_some((root, name))
            })
        })
        .ok_or_else(|| {
            invalid(format!(
                "a '{ZARR_CODEC}' chunk is an array's whole `{ZARR_JSON}` or `{ZARRAY}` object, \
                 got {chunk:?}"
            ))
        })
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

/// One chunk of the array under the band's region.
struct PlannedChunk {
    uri: String,
    origin: Vec<u64>,
    shape: Vec<u64>,
}

/// What decoding a band's `zarr.json` needs to read and assemble its
/// region.
struct Plan {
    /// The array's codecs, as JSON.
    codecs: Arc<str>,
    /// One element of the array's fill value.
    fill: Arc<[u8]>,
    data_type: BandDataType,
    element: usize,
    /// The region read, in array coordinates.
    start: Vec<u64>,
    shape: Vec<u64>,
    /// What the result reports: the region's shape and identity view for
    /// a rectangular view, else the array's shape and the band's view.
    source_shape: Vec<i64>,
    view: ViewEntries,
    /// The chunks under the region.
    chunks: Vec<PlannedChunk>,
    /// The region, filled with the fill value.
    output: Vec<u8>,
}

/// Parse a band's array metadata (`name` at `root`), check it against the
/// band, and plan the region and chunks to read.
fn plan(
    root: &str,
    name: &str,
    chunk: FetchedChunk,
    band_type: BandDataType,
    band_shape: &[i64],
    band_view: &ViewEntries,
) -> Result<Plan, ArrowError> {
    let metadata = if name == ZARRAY {
        serde_json::from_slice(chunk.bytes()).map(ArrayMetadata::V2)
    } else {
        serde_json::from_slice(chunk.bytes()).map(ArrayMetadata::V3)
    }
    .map_err(|e| invalid(format!("'{root}{name}' is not Zarr array metadata: {e}")))?;
    drop(chunk);
    // The array is only read for its layout; its storage is never used.
    let array = Array::new_with_metadata(Arc::new(MemoryStore::new()), "/", metadata)
        .map_err(|e| invalid(format!("cannot read Zarr array metadata at '{root}': {e}")))?;
    let ArrayMetadata::V3(converted) = array.metadata_opt(
        &ArrayMetadataOptions::default().with_metadata_convert_version(MetadataConvertVersion::V3),
    ) else {
        return Err(invalid(format!(
            "the metadata of '{root}' did not convert to Zarr v3"
        )));
    };
    let codecs: Arc<str> = serde_json::to_string(&converted.codecs)
        .map_err(|e| ArrowError::ExternalError(Box::new(e)))?
        .into();

    let data_type = zarr_to_band_data_type(array.data_type())?;
    if data_type != band_type {
        return Err(invalid(format!(
            "the band claims {band_type:?} but the Zarr array at '{root}' is {data_type:?}"
        )));
    }
    let array_shape: Vec<i64> = array
        .shape()
        .iter()
        .map(|&n| i64::try_from(n))
        .collect::<Result<_, _>>()
        .map_err(|_| invalid(format!("the Zarr array at '{root}' is too large")))?;
    if band_shape != array_shape {
        return Err(invalid(format!(
            "the band's source_shape {band_shape:?} is not the shape {array_shape:?} of the \
             Zarr array at '{root}'"
        )));
    }
    band_view
        .validate(band_shape)
        .map_err(|e| invalid(format!("invalid view for '{root}': {e}")))?;

    // A rectangular view reads only its region and is resolved here.
    let (start, shape, source_shape, view) = match native_subset(band_view) {
        Some((start, shape)) => {
            let visible: Vec<i64> = shape.iter().map(|&n| n as i64).collect();
            let view = ViewEntries::identity_for_shape(&visible);
            (start, shape, visible, view)
        }
        None => (
            vec![0; array.shape().len()],
            array.shape().to_vec(),
            array_shape,
            band_view.clone(),
        ),
    };
    let element = data_type.byte_size();
    let len = shape
        .iter()
        .try_fold(element as u64, |n, &d| n.checked_mul(d))
        .filter(|&n| n <= MAX_BAND_DATA_LEN as u64)
        .ok_or_else(|| {
            invalid(format!(
                "reading {shape:?} of the Zarr array at '{root}' exceeds the \
                 {MAX_BAND_DATA_LEN}-byte limit per band"
            ))
        })? as usize;
    let fill: Arc<[u8]> = array.fill_value().as_ne_bytes().into();
    let output = fill.repeat(len / element);

    let chunks = if len == 0 {
        Vec::new()
    } else {
        let region = ArraySubset::new_with_start_shape(start.clone(), shape.clone())
            .map_err(|e| invalid(e.to_string()))?;
        let grid = array
            .chunks_in_array_subset(&region)
            .map_err(|e| invalid(e.to_string()))?
            .ok_or_else(|| {
                invalid(format!(
                    "cannot find the chunks of '{root}' under {shape:?}"
                ))
            })?;
        grid.indices()
            .into_iter()
            .map(|indices| {
                let subset = array
                    .chunk_subset(&indices)
                    .map_err(|e| invalid(e.to_string()))?;
                Ok(PlannedChunk {
                    uri: format!("{root}{}", array.chunk_key(&indices)),
                    origin: subset.start().to_vec(),
                    shape: subset.shape().to_vec(),
                })
            })
            .collect::<Result<Vec<_>, ArrowError>>()?
    };
    Ok(Plan {
        codecs,
        fill,
        data_type,
        element,
        start,
        shape,
        source_shape,
        view,
        chunks,
        output,
    })
}

#[async_trait]
impl ChunkCodec for ZarrCodec {
    fn name(&self) -> &str {
        ZARR_CODEC
    }

    async fn decode(
        &self,
        req: &ChunkLoadRequest<'_>,
        chunk: FetchedChunk,
    ) -> Result<RasterLoadResult, ArrowError> {
        let (root, name) = split_metadata_uri(req)?;
        let root = root.to_string();
        let (source_shape, view, data_type) =
            (req.source_shape.to_vec(), req.view.clone(), req.data_type);
        // Planning is CPU work, and so is filling a large output.
        let plan = tokio::task::spawn_blocking(move || {
            plan(&root, name, chunk, data_type, &source_shape, &view)
        })
        .await
        .map_err(|e| ArrowError::ExternalError(Box::new(e)))??;
        let Plan {
            codecs,
            fill,
            data_type,
            element,
            start,
            shape,
            source_shape,
            view,
            chunks,
            mut output,
        } = plan;

        // Chunks are fetched a few ahead and decoded one at a time on the
        // blocking pool, each copied into the output as it arrives.
        let fetches: Vec<_> = chunks
            .iter()
            .enumerate()
            .map(|(idx, planned)| self.fetch_indexed(idx, &planned.uri))
            .collect();
        let mut fetched = futures::stream::iter(fetches).buffer_unordered(READ_AHEAD + 1);
        while let Some((idx, result)) = fetched.next().await {
            let bytes = match result {
                Ok(bytes) => bytes,
                Err(e) if is_not_found(&e) => continue,
                Err(e) => return Err(e),
            };
            let planned = &chunks[idx];
            let chunk_shape: Vec<i64> = planned.shape.iter().map(|&n| n as i64).collect();
            let origin = planned.origin.clone();
            let (start, shape) = (start.clone(), shape.clone());
            let (codecs, fill) = (Arc::clone(&codecs), Arc::clone(&fill));
            output = tokio::task::spawn_blocking(move || {
                let decoded = decode_chunk(&codecs, &bytes, &chunk_shape, data_type, Some(&fill))
                    .map_err(|e| invalid(e.to_string()))?;
                drop(bytes);
                copy_overlap(
                    &decoded,
                    &origin,
                    &chunk_shape,
                    &mut output,
                    &start,
                    &shape,
                    element,
                );
                Ok::<_, ArrowError>(output)
            })
            .await
            .map_err(|e| ArrowError::ExternalError(Box::new(e)))??;
        }
        Ok(RasterLoadResult {
            bytes: Buffer::from_vec(output),
            source_shape,
            view,
        })
    }
}

impl ZarrCodec {
    /// The chunk at `uri`'s fetch, tagged with its index.
    async fn fetch_indexed(
        &self,
        idx: usize,
        uri: &str,
    ) -> (usize, Result<FetchedChunk, ArrowError>) {
        (idx, self.io.fetch(&BandChunk::whole_object(uri)).await)
    }
}

/// Copy the part of a decoded chunk (`chunk`, C order, `chunk_shape`
/// elements from `chunk_origin`) that lies in the output region
/// (`output`, C order, `out_shape` elements from `out_start`).
fn copy_overlap(
    chunk: &[u8],
    chunk_origin: &[u64],
    chunk_shape: &[i64],
    output: &mut [u8],
    out_start: &[u64],
    out_shape: &[u64],
    element: usize,
) {
    let dims = out_shape.len();
    if dims == 0 {
        output[..element].copy_from_slice(&chunk[..element]);
        return;
    }
    let mut lo = Vec::with_capacity(dims);
    let mut hi = Vec::with_capacity(dims);
    for d in 0..dims {
        let from = chunk_origin[d].max(out_start[d]);
        let to = (chunk_origin[d] + chunk_shape[d] as u64).min(out_start[d] + out_shape[d]);
        if from >= to {
            return;
        }
        lo.push(from);
        hi.push(to);
    }
    // Element strides of the chunk and the output.
    let strides = |shape: &mut dyn Iterator<Item = u64>| {
        let shape: Vec<u64> = shape.collect();
        let mut strides = vec![1u64; dims];
        for d in (0..dims.saturating_sub(1)).rev() {
            strides[d] = strides[d + 1] * shape[d + 1];
        }
        strides
    };
    let chunk_strides = strides(&mut chunk_shape.iter().map(|&n| n as u64));
    let out_strides = strides(&mut out_shape.iter().copied());
    // Copy one run along the last axis per position on the others.
    let last = dims - 1;
    let run = (hi[last] - lo[last]) as usize * element;
    let mut at = lo.clone();
    loop {
        let src: u64 = (0..dims)
            .map(|d| (at[d] - chunk_origin[d]) * chunk_strides[d])
            .sum();
        let dst: u64 = (0..dims)
            .map(|d| (at[d] - out_start[d]) * out_strides[d])
            .sum();
        let (src, dst) = (src as usize * element, dst as usize * element);
        output[dst..dst + run].copy_from_slice(&chunk[src..src + run]);
        // Advance the positions on every axis but the last.
        let mut d = last;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            at[d] += 1;
            if at[d] < hi[d] {
                break;
            }
            at[d] = lo[d];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use datafusion_execution::object_store::{DefaultObjectStoreRegistry, ObjectStoreRegistry};
    use sedona_raster::chunk::zarr_codecs;
    use sedona_raster::chunk_codec::load;
    use sedona_raster::fetch_limits::FetchLimits;
    use sedona_raster::view_entries::ViewEntry;
    use sedona_schema::raster::BandDataType;
    use tempfile::TempDir;
    use zarrs::array::{ArrayBuilder, FillValue, data_type as zarr_dtype};
    use zarrs_filesystem::FilesystemStore;

    /// A 2 x 6 UInt8 array at `<dir>/store.zarr/<name>` in 2 x 3 chunks:
    /// the left chunk holds 10..16, the right 20..26. Returns its
    /// `zarr.json` path.
    fn build_array(dir: &TempDir, name: &str) -> String {
        let path = dir.path().join("store.zarr");
        let store = Arc::new(FilesystemStore::new(&path).unwrap());
        let array = ArrayBuilder::new(
            vec![2, 6],
            vec![2, 3],
            zarr_dtype::uint8(),
            FillValue::from(0u8),
        )
        .build(store, &format!("/{name}"))
        .unwrap();
        array.store_metadata().unwrap();
        array
            .store_chunk(&[0, 0], (10..16u8).collect::<Vec<_>>())
            .unwrap();
        array
            .store_chunk(&[0, 1], (20..26u8).collect::<Vec<_>>())
            .unwrap();
        path.join(name)
            .join(ZARR_JSON)
            .to_str()
            .unwrap()
            .to_string()
    }

    /// The session's I/O under `limits`, and a codec reading under its
    /// decoders' limits.
    fn session(limits: FetchLimits) -> (ChunkIo, ZarrCodec) {
        let stores: Arc<dyn ObjectStoreRegistry> = Arc::new(DefaultObjectStoreRegistry::new());
        let codec = ZarrCodec::new(ChunkIo::new(Arc::clone(&stores), limits.for_decoders()));
        (ChunkIo::new(stores, limits), codec)
    }

    fn request<'a>(
        zarr_json: &'a str,
        codecs: &'a str,
        source_shape: &'a [i64],
        view: &'a ViewEntries,
    ) -> ChunkLoadRequest<'a> {
        ChunkLoadRequest {
            chunk: BandChunk::whole_object(zarr_json),
            codecs,
            dim_names: &["y", "x"],
            source_shape,
            view,
            data_type: BandDataType::UInt8,
            fill_value: None,
        }
    }

    #[tokio::test]
    async fn zarr_codec_reads_an_array_and_a_window_across_its_chunks() {
        let tmp = TempDir::new().unwrap();
        let zarr_json = build_array(&tmp, "temperature");
        let file_url = format!("file://{zarr_json}");
        let limits = FetchLimits::default();
        let (io, codec) = session(limits.clone());
        let codecs = zarr_codecs();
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
        let by_path = request(&zarr_json, &codecs, &[2, 6], &whole);
        let by_url = request(&file_url, &codecs, &[2, 6], &window);

        let results = load(&io, &[(&codec, &by_path), (&codec, &by_url)])
            .await
            .unwrap();
        assert_eq!(
            results[0].bytes.as_slice(),
            &[10, 11, 12, 20, 21, 22, 13, 14, 15, 23, 24, 25]
        );
        assert_eq!(results[0].source_shape, vec![2, 6]);
        assert_eq!(results[1].bytes.as_slice(), &[12, 20, 21, 15, 23, 24]);
        assert_eq!(results[1].source_shape, vec![2, 3]);
        assert!(results[1].view.is_identity(&[2, 3]));
        // The `zarr.json`s (two spellings, so two reads) were read under the
        // session's budget and the chunks (6 bytes each, two at most at
        // once) under the decoders'; nothing is left reserved.
        let zarr_json_len = std::fs::metadata(&zarr_json).unwrap().len() as usize;
        assert!(
            (zarr_json_len..=2 * zarr_json_len).contains(&limits.peak_reserved_bytes()),
            "{}",
            limits.peak_reserved_bytes()
        );
        assert!(
            (6..=12).contains(&limits.for_decoders().peak_reserved_bytes()),
            "{}",
            limits.for_decoders().peak_reserved_bytes()
        );
        assert_eq!(limits.reserved_bytes(), 0);
        assert_eq!(limits.for_decoders().reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn zarr_codec_fills_missing_chunks_and_clips_edge_chunks() {
        // A 3 x 5 array in 2 x 2 chunks with fill value 7, where chunk
        // [0, 1] holds 1s and every other chunk but [1, 2] holds 2s.
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("store.zarr");
        let store = Arc::new(FilesystemStore::new(&path).unwrap());
        let array = ArrayBuilder::new(
            vec![3, 5],
            vec![2, 2],
            zarr_dtype::uint8(),
            FillValue::from(7u8),
        )
        .build(store, "/a")
        .unwrap();
        array.store_metadata().unwrap();
        for chunk in [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1]] {
            let value = if chunk == [0, 1] { 1u8 } else { 2 };
            array.store_chunk(&chunk, vec![value; 4]).unwrap();
        }
        let zarr_json = path.join("a/zarr.json").to_str().unwrap().to_string();
        let (io, codec) = session(FetchLimits::default());
        let codecs = zarr_codecs();
        let whole = ViewEntries::identity_for_shape(&[3, 5]);
        // Every other column: not a rectangle, so the whole array comes
        // back with the view for the caller to apply.
        let strided = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 3,
            },
            ViewEntry {
                source_axis: 1,
                start: 0,
                step: 2,
                steps: 3,
            },
        ]);
        let whole_req = request(&zarr_json, &codecs, &[3, 5], &whole);
        let strided_req = request(&zarr_json, &codecs, &[3, 5], &strided);

        let results = load(&io, &[(&codec, &whole_req), (&codec, &strided_req)])
            .await
            .unwrap();
        #[rustfmt::skip]
        let expected = [
            2, 2, 1, 1, 2,
            2, 2, 1, 1, 2,
            2, 2, 2, 2, 7,
        ];
        assert_eq!(results[0].bytes.as_slice(), &expected);
        assert_eq!(results[1].bytes.as_slice(), &expected);
        assert_eq!(results[1].source_shape, vec![3, 5]);
        assert_eq!(results[1].view, strided);
    }

    #[tokio::test]
    async fn zarr_codec_reads_a_sharded_array_a_shard_at_a_time() {
        // A 4 x 8 array in two 4 x 4 shards of 2 x 2 inner chunks, with
        // only the left shard written.
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("store.zarr");
        let store = Arc::new(FilesystemStore::new(&path).unwrap());
        let array = ArrayBuilder::new(
            vec![4, 8],
            vec![4, 4],
            zarr_dtype::uint8(),
            FillValue::from(0u8),
        )
        .subchunk_shape(vec![2, 2])
        .build(store, "/sharded")
        .unwrap();
        array.store_metadata().unwrap();
        array
            .store_chunk(&[0, 0], (0..16u8).collect::<Vec<_>>())
            .unwrap();
        let zarr_json = path.join("sharded/zarr.json").to_str().unwrap().to_string();
        let (io, codec) = session(FetchLimits::default());
        let codecs = zarr_codecs();
        // Rows 1..3, columns 2..6: across both shards.
        let window = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 1,
                step: 1,
                steps: 2,
            },
            ViewEntry {
                source_axis: 1,
                start: 2,
                step: 1,
                steps: 4,
            },
        ]);
        let req = request(&zarr_json, &codecs, &[4, 8], &window);

        let results = load(&io, &[(&codec, &req)]).await.unwrap();
        assert_eq!(results[0].bytes.as_slice(), &[6, 7, 0, 0, 10, 11, 0, 0]);
    }

    #[tokio::test]
    async fn zarr_codec_reads_a_zarr_v2_array() {
        // Big-endian, written by hand as zarr-python 2 lays it out: 2 x 3
        // in 2 x 2 chunks, the second one missing its padding column.
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("v2");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(
            dir.join(".zarray"),
            r#"{"zarr_format":2,"shape":[2,3],"chunks":[2,2],"dtype":">u2",
                "compressor":null,"fill_value":0,"order":"C","filters":null}"#,
        )
        .unwrap();
        std::fs::write(dir.join("0.0"), [0, 1, 0, 2, 0, 4, 0, 5]).unwrap();
        std::fs::write(dir.join("0.1"), [0, 3, 0, 0, 1, 0, 0, 0]).unwrap();
        let zarray = dir.join(ZARRAY).to_str().unwrap().to_string();
        let (io, codec) = session(FetchLimits::default());
        let whole = ViewEntries::identity_for_shape(&[2, 3]);
        let codecs = zarr_codecs();
        let req = ChunkLoadRequest {
            data_type: BandDataType::UInt16,
            ..request(&zarray, &codecs, &[2, 3], &whole)
        };

        let results = load(&io, &[(&codec, &req)]).await.unwrap();
        let expected: Vec<u8> = [1u16, 2, 3, 4, 5, 256]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        assert_eq!(results[0].bytes.as_slice(), expected);
    }

    #[tokio::test]
    async fn zarr_codec_reads_an_empty_axis_that_starts_past_the_array() {
        let tmp = TempDir::new().unwrap();
        let zarr_json = build_array(&tmp, "temperature");
        let (io, codec) = session(FetchLimits::default());
        let codecs = zarr_codecs();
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
        let req = request(&zarr_json, &codecs, &[2, 6], &view);

        let results = load(&io, &[(&codec, &req)]).await.unwrap();
        assert!(results[0].bytes.is_empty());
        assert_eq!(results[0].source_shape, [2, 0]);
        assert!(results[0].view.is_identity(&[2, 0]));
    }

    #[tokio::test]
    async fn zarr_codec_places_chunks_of_a_rectangular_grid() {
        // Columns in chunks of 2, 3 and 2.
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
        let zarr_json = tmp.path().join("pixels").join(ZARR_JSON);
        let (io, codec) = session(FetchLimits::default());
        let codecs = zarr_codecs();
        let whole = ViewEntries::identity_for_shape(&[1, 7]);
        let req = request(zarr_json.to_str().unwrap(), &codecs, &[1, 7], &whole);

        let results = load(&io, &[(&codec, &req)]).await.unwrap();
        assert_eq!(results[0].bytes.as_slice(), &[0, 1, 2, 3, 4, 5, 6]);
    }

    #[tokio::test]
    async fn zarr_codec_rejects_a_region_over_the_band_limit() {
        // Exactly 2 GiB of pixels, one byte over the limit.
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
        ArrayBuilder::new([32768, 32768], [2, 2], zarr_dtype::uint16(), 0u16)
            .build(store, "/large")
            .unwrap()
            .store_metadata()
            .unwrap();
        let zarr_json = tmp.path().join("large").join(ZARR_JSON);
        let (io, codec) = session(FetchLimits::default());
        let codecs = zarr_codecs();
        let whole = ViewEntries::identity_for_shape(&[32768, 32768]);
        let corner = ViewEntries::identity_for_shape(&[2, 2]);
        let whole = ChunkLoadRequest {
            data_type: BandDataType::UInt16,
            ..request(
                zarr_json.to_str().unwrap(),
                &codecs,
                &[32768, 32768],
                &whole,
            )
        };
        let corner = ChunkLoadRequest {
            view: &corner,
            ..whole
        };

        let message = load(&io, &[(&codec, &whole)])
            .await
            .unwrap_err()
            .to_string();
        assert!(message.contains("2147483647-byte limit"), "{message}");
        let results = load(&io, &[(&codec, &corner)]).await.unwrap();
        assert_eq!(results[0].bytes.as_slice(), &[0; 8]);
    }

    #[tokio::test]
    async fn zarr_codec_reads_do_not_wait_on_the_bands_budget() {
        // The session's budget holds exactly one `zarr.json`. Once the first
        // is decoded the second, fetched ahead, takes all of it while the
        // first reads its chunks: from the decoders' budget, so they do not
        // wait for the second, which waits for them.
        let tmp = TempDir::new().unwrap();
        let first = build_array(&tmp, "first");
        let second = build_array(&tmp, "second");
        let zarr_json_len = std::fs::metadata(&first).unwrap().len() as usize;
        assert_eq!(
            zarr_json_len,
            std::fs::metadata(&second).unwrap().len() as usize
        );
        let (io, codec) = session(FetchLimits::new(64, zarr_json_len));
        let codecs = zarr_codecs();
        let whole = ViewEntries::identity_for_shape(&[2, 6]);
        let first_req = request(&first, &codecs, &[2, 6], &whole);
        let second_req = request(&second, &codecs, &[2, 6], &whole);

        let results = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            load(&io, &[(&codec, &first_req), (&codec, &second_req)]),
        )
        .await
        .expect("a decoder's reads do not wait on the band budget")
        .unwrap();
        assert_eq!(results[0].bytes, results[1].bytes);
    }

    #[tokio::test]
    async fn zarr_codec_rejects_bands_it_does_not_own() {
        let tmp = TempDir::new().unwrap();
        let zarr_json = build_array(&tmp, "temperature");
        let (io, codec) = session(FetchLimits::default());
        let whole = ViewEntries::identity_for_shape(&[2, 6]);
        let codecs = zarr_codecs();
        let good = request(&zarr_json, &codecs, &[2, 6], &whole);
        let metadata = io.fetch(&good.chunk).await.unwrap();
        let store_root = tmp.path().join("store.zarr").to_str().unwrap().to_string();
        let ranged = BandChunk {
            offset: Some(0),
            size: Some(4),
            ..good.chunk
        };

        let cases: Vec<(ChunkLoadRequest<'_>, &str)> = vec![
            (
                ChunkLoadRequest {
                    codecs: r#"[{"name":"sedona.zarr","configuration":{"array":"t"}}]"#,
                    ..good
                },
                "takes no configuration",
            ),
            (
                ChunkLoadRequest {
                    codecs: r#"["sedona.zarr","zstd"]"#,
                    ..good
                },
                "only codec",
            ),
            (
                ChunkLoadRequest {
                    codecs: r#"["zstd"]"#,
                    ..good
                },
                "is not 'sedona.zarr'",
            ),
            (
                ChunkLoadRequest {
                    chunk: BandChunk::whole_object(&store_root),
                    ..good
                },
                "whole `zarr.json`",
            ),
            (
                ChunkLoadRequest {
                    chunk: ranged,
                    ..good
                },
                "whole `zarr.json`",
            ),
            (
                ChunkLoadRequest {
                    data_type: BandDataType::UInt16,
                    ..good
                },
                "is UInt8",
            ),
            (
                ChunkLoadRequest {
                    source_shape: &[6, 2],
                    ..good
                },
                "is not the shape [2, 6]",
            ),
        ];
        for (req, expected) in cases {
            let err = codec
                .decode(&req, metadata.clone())
                .await
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected), "{expected}: {err}");
        }

        // Bytes that are not Zarr v3 array metadata.
        let not_metadata = io
            .fetch(&BandChunk {
                inline: Some(br#"{"zarr_format": 2}"#),
                ..Default::default()
            })
            .await
            .unwrap();
        let err = codec
            .decode(&good, not_metadata)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("is not Zarr array metadata"), "{err}");
    }
}
