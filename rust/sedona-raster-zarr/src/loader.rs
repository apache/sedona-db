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

//! Zarr group → N-D raster streaming reader.
//!
//! [`ZarrChunkReader`] emits either one full-group raster row or walks the
//! group's chunk grid lazily and emits one raster row per chunk position,
//! with one band per array in the group.
//! For an array stored with the `sharding_indexed` codec the grid is the
//! inner-chunk grid, not the shard grid: a shard is only a container of
//! inner chunks, and reading it whole would make the row size follow the
//! shard size rather than the chunk shape the writer chose.
//!
//! A whole-group row's bands are `sedona.zarr` reads: `chunk.uri` is the
//! array's `zarr.json`, from which the codec reads the array. A tiled row's bands are
//! native chunk references, as VirtualiZarr writes them: `chunk.uri` is the
//! chunk's object (for a sharded array, its shard, with the inner chunk's
//! byte range read from the shard index when the group is opened), `codecs`
//! the array's own codecs (the inner chunk's, when sharded) and
//! `fill_value` the array's. A chunk the writer left out reads as fill.
//! The `data` column stays empty until `RS_EnsureLoaded` reads it.

use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_schema::{ArrowError, Schema, SchemaRef};
use futures::StreamExt;
use sedona_common::sedona_internal_datafusion_err;
use sedona_raster::builder::{RasterBuilder, StartBandArgs};
use sedona_raster::chunk::{
    BandChunk, Codec, codecs_json, decode_chunk, parse_codecs, zarr_codecs,
};
use sedona_raster::geo_transform::geotransform_from_bbox_and_spatial_shape;
use sedona_raster::traits::is_spatial_dim_pair;
use sedona_raster::view_entries::{ViewEntries, ViewEntry};
use sedona_schema::datatypes::SedonaType;
use sedona_schema::raster::BandDataType;
#[cfg(test)]
use zarrs::array::ArrayBytes;
use zarrs::array::{Array, ArrayMetadata, ArrayMetadataOptions, ArrayShardedExt};
use zarrs::config::MetadataConvertVersion;
use zarrs::group::Group;
use zarrs::node::NodeMetadata;
use zarrs::storage::byte_range::ByteRange;
use zarrs::storage::{AsyncReadableListableStorage, AsyncReadableListableStorageTraits};

use crate::coords;
use crate::dtype::zarr_to_band_data_type;
use crate::geozarr::{GroupGeoMetadata, crs_from_cf_attributes, geotransform_from_cf_attributes};

/// Streaming reader over a Zarr group, optionally tiled by its chunk grid.
///
/// Each `next()` call emits one `RecordBatch` containing up to
/// `batch_size` rows in tiled mode, or the single full-group row. The reader holds the
/// open group, parsed metadata, and the current chunk-grid position —
/// metadata parsing happens once in [`ZarrChunkReader::try_new`] and
/// the per-row work is just transform arithmetic + codec formatting.
///
/// Rows always emit OutDb-style: `data` is empty, and each band's `chunk`
/// and `codecs` say where its bytes are and how to decode them (see the
/// module docs).
pub struct ZarrChunkReader {
    schema: SchemaRef,
    group_uri: String,
    array_infos: Vec<ArrayInfo>,
    geo: GroupGeoMetadata,
    group_transform: [f64; 6],
    spatial_dim_indices: Vec<usize>,
    /// Owned copy of `array_infos[0].dim_names[i]` for `i` in
    /// `spatial_dim_indices`. Kept here so `next()` doesn't need to
    /// rebuild the `&str` slice each row.
    spatial_dims_names: Vec<String>,
    /// Current position in the chunk grid (row-major, C-order).
    chunk_indices: Vec<u64>,
    /// Emit one row per inner chunk when true; one row for the full group
    /// when false.
    tile: bool,
    /// Whether the grid has been exhausted.
    exhausted: bool,
    batch_size: usize,
}

impl std::fmt::Debug for ZarrChunkReader {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.debug_struct("ZarrChunkReader")
            .field("group_uri", &self.group_uri)
            .field("num_arrays", &self.array_infos.len())
            .field("chunk_indices", &self.chunk_indices)
            .field("tile", &self.tile)
            .field("exhausted", &self.exhausted)
            .field("batch_size", &self.batch_size)
            .finish()
    }
}

impl ZarrChunkReader {
    /// Open a Zarr group and read its metadata up front. With `tile = true`,
    /// the reader emits one raster row per inner chunk. With `tile = false`,
    /// it emits one row for the full group.
    ///
    /// `arrays`:
    /// - `None` — read every multi-dimensional array. 1-D arrays
    ///   (typical xarray coord variables) are auto-skipped.
    /// - `Some(names)` — read exactly the named arrays, as bands in that
    ///   order (band `i` of every row is `names[i]`). Unknown names
    ///   error. 1-D arrays are always rejected (a raster band needs
    ///   ≥ 2 dimensions); naming one explicitly errors with a clear
    ///   message.
    ///
    /// `batch_size` controls how many chunk rows are emitted per
    /// `RecordBatch`. Must be ≥ 1; callers typically pass
    /// `SessionConfig::batch_size` (defaults to 8192).
    pub async fn try_new(
        storage: AsyncReadableListableStorage,
        group_uri: &str,
        arrays: Option<&[String]>,
        batch_size: usize,
        tile: bool,
    ) -> Result<Self, ArrowError> {
        let batch_size = batch_size.max(1);
        let OpenedGroup {
            array_infos,
            geo,
            group_transform,
            spatial_dim_indices,
        } = open_and_validate(storage, group_uri, arrays, tile).await?;

        let (spatial_dims_names, _) = raster_spatial_metadata(
            &array_infos[0].dim_names,
            &array_infos[0].chunk_shape,
            &spatial_dim_indices,
        );

        let schema = Self::output_schema()?;

        let chunk_indices = vec![0u64; array_infos[0].chunk_grid_shape.len()];

        Ok(Self {
            schema,
            group_uri: group_uri.to_string(),
            array_infos,
            geo,
            group_transform,
            spatial_dim_indices,
            spatial_dims_names,
            chunk_indices,
            tile,
            exhausted: false,
            batch_size,
        })
    }

    /// Append one raster row at the current `chunk_indices` to the
    /// in-progress builder. Does not advance the cursor.
    fn emit_one_row(&self, builder: &mut RasterBuilder) -> Result<(), ArrowError> {
        let row_transform = if self.tile {
            compute_row_transform(
                &self.group_transform,
                &self.chunk_indices,
                &self.array_infos[0].chunk_shape,
                &self.spatial_dim_indices,
            )
        } else {
            self.group_transform
        };
        let spatial_shape = if self.tile {
            let shape = clipped_chunk_shape(&self.array_infos[0], &self.chunk_indices);
            raster_spatial_metadata(
                &self.array_infos[0].dim_names,
                &shape,
                &self.spatial_dim_indices,
            )
            .1
        } else {
            raster_spatial_metadata(
                &self.array_infos[0].dim_names,
                &self.array_infos[0].shape,
                &self.spatial_dim_indices,
            )
            .1
        };
        let spatial_dims_ref: Vec<&str> =
            self.spatial_dims_names.iter().map(String::as_str).collect();
        let crs_str = self.geo.crs.as_deref();
        builder.start_raster_nd(&row_transform, &spatial_dims_ref, &spatial_shape, crs_str)?;

        for info in &self.array_infos {
            let dim_names_ref: Vec<&str> = info.dim_names.iter().map(String::as_str).collect();
            let nodata_ref = info.nodata.as_deref();
            // `data.is_empty()` is the InDb/OutDb discriminator; this reader
            // always emits empty `data`.
            if let Some(tile) = &info.tile {
                let native = tile.chunk_at(&self.group_uri, info, &self.chunk_indices)?;
                // A stored chunk always has the full chunk shape; at the
                // array's far edges the row sees only its in-bounds part.
                let source_shape: Vec<i64> = info.chunk_shape.iter().map(|&n| n as i64).collect();
                let clipped = clipped_chunk_shape(info, &self.chunk_indices);
                let view = (clipped != info.chunk_shape).then(|| {
                    ViewEntries::new(
                        clipped
                            .iter()
                            .enumerate()
                            .map(|(axis, &steps)| ViewEntry {
                                source_axis: axis as i64,
                                start: 0,
                                step: 1,
                                steps: steps as i64,
                            })
                            .collect(),
                    )
                });
                builder.start_band(StartBandArgs {
                    name: Some(info.path.as_str()),
                    nodata: nodata_ref,
                    view: view.as_ref(),
                    chunk: native.as_ref().map(NativeChunk::as_band_chunk),
                    codecs: Some(&tile.codecs),
                    fill_value: Some(&tile.fill_value),
                    ..StartBandArgs::new(&dim_names_ref, &source_shape, info.data_type)
                })?;
            } else {
                // The whole array: its metadata object, decoded by
                // `sedona.zarr`.
                let metadata_uri = format!(
                    "{}/{}/{}",
                    self.group_uri.trim_end_matches('/'),
                    encode_key_path(info.path.trim_matches('/')),
                    info.metadata_name
                );
                let codecs = zarr_codecs();
                let source_shape: Vec<i64> = info.shape.iter().map(|&n| n as i64).collect();
                builder.start_band(StartBandArgs {
                    name: Some(info.path.as_str()),
                    nodata: nodata_ref,
                    chunk: Some(BandChunk::whole_object(&metadata_uri)),
                    codecs: Some(&codecs),
                    ..StartBandArgs::new(&dim_names_ref, &source_shape, info.data_type)
                })?;
            }
            builder.band_data_writer().append_value([0u8; 0]);
            builder.finish_band()?;
        }
        Ok(builder.finish_raster()?)
    }
}

impl Iterator for ZarrChunkReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.exhausted {
            return None;
        }
        let mut builder = RasterBuilder::new(self.batch_size);
        let mut rows_emitted = 0usize;
        while rows_emitted < self.batch_size {
            if let Err(e) = self.emit_one_row(&mut builder) {
                self.exhausted = true;
                return Some(Err(e));
            }
            rows_emitted += 1;
            if !self.tile {
                self.exhausted = true;
                break;
            }
            if !advance_chunk_indices(
                &mut self.chunk_indices,
                &self.array_infos[0].chunk_grid_shape,
            ) {
                self.exhausted = true;
                break;
            }
        }
        if rows_emitted == 0 {
            return None;
        }
        let struct_arr = match builder.finish() {
            Ok(arr) => arr,
            Err(e) => return Some(Err(e.into())),
        };
        Some(RecordBatch::try_new(
            self.schema.clone(),
            vec![Arc::new(struct_arr)],
        ))
    }
}

impl ZarrChunkReader {
    /// The schema of every reader: one nullable `raster` column. It does
    /// not depend on the group, so a planner can have it without opening
    /// one.
    pub fn output_schema() -> Result<SchemaRef, ArrowError> {
        let raster_field = SedonaType::Raster
            .to_storage_field("raster", true)
            .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
        Ok(Arc::new(Schema::new(vec![raster_field])))
    }
}

impl RecordBatchReader for ZarrChunkReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// Per-array metadata extracted once at group open and reused for every
/// chunk position. Caching this avoids re-reading Zarr metadata for each
/// of the (potentially thousands of) chunk rows.
struct ArrayInfo {
    /// Array path within the store, used to locate the array's `zarr.json`
    /// and surface in band names.
    path: String,
    /// The name of the array's metadata object: `zarr.json`, or `.zarray`
    /// for a Zarr v2 array.
    metadata_name: &'static str,
    /// SedonaDB BandDataType corresponding to this array's zarrs dtype.
    data_type: BandDataType,
    /// Dimension names in array order. Required to be `Some(_)` for every
    /// dim; missing names error at validation time.
    dim_names: Vec<String>,
    /// Chunk grid shape, one entry per dimension. Used to enumerate
    /// chunk positions and validated to match across arrays. For a
    /// sharded array this is the inner-chunk grid (zarrs' "subchunk
    /// grid"), so a store with one shard per array still yields one row
    /// per inner chunk.
    chunk_grid_shape: Vec<u64>,
    /// Chunk shape (elements per chunk per dim); the inner-chunk shape
    /// for a sharded array. Same for every chunk position — ragged
    /// final chunks are not emitted as separate short rows.
    chunk_shape: Vec<u64>,
    /// Full array shape (extent per dim). Used to validate that a spatial
    /// coordinate array's length matches the data extent before deriving a
    /// geotransform from it.
    shape: Vec<u64>,
    /// Encoded fill value in native-endian byte representation, for the
    /// `nodata` field. None when the array has no fill value declared.
    nodata: Option<Vec<u8>>,
    /// How tiled rows reference this array's chunks; `None` when the group
    /// is read whole.
    tile: Option<TileLayout>,
}

/// Where a tiled row's band finds its chunk and how it decodes it.
struct TileLayout {
    /// The open array, for its chunk keys.
    array: Array<dyn AsyncReadableListableStorageTraits>,
    /// The `codecs` of every chunk: the array's codecs, or for a sharded
    /// array its inner chunks' codecs.
    codecs: String,
    /// One element of the fill value, little-endian.
    fill_value: Vec<u8>,
    /// For a sharded array, each inner chunk's byte range within its shard,
    /// by row-major inner-chunk index; `None` for an inner chunk the shard
    /// does not hold.
    shards: Option<ShardRanges>,
}

struct ShardRanges {
    /// Inner chunks per shard along each dimension.
    per_shard: Vec<u64>,
    ranges: Vec<Option<(u64, u64)>>,
}

/// A tiled band's chunk reference, owned until the band is written.
struct NativeChunk {
    uri: String,
    range: Option<(u64, u64)>,
}

impl NativeChunk {
    fn as_band_chunk(&self) -> BandChunk<'_> {
        BandChunk {
            uri: Some(&self.uri),
            offset: self.range.map(|(offset, _)| offset as i64),
            size: self.range.map(|(_, size)| size as i64),
            ..Default::default()
        }
    }
}

impl TileLayout {
    /// The chunk of inner chunk `indices`, or `None` when its shard holds
    /// none (it reads as fill).
    fn chunk_at(
        &self,
        group_uri: &str,
        info: &ArrayInfo,
        indices: &[u64],
    ) -> Result<Option<NativeChunk>, ArrowError> {
        let (key, range) = match &self.shards {
            None => (self.array.chunk_key(indices), None),
            Some(shards) => {
                let linear = row_major_index(indices, &info.chunk_grid_shape);
                let Some(range) = shards.ranges[linear] else {
                    return Ok(None);
                };
                let shard: Vec<u64> = indices
                    .iter()
                    .zip(&shards.per_shard)
                    .map(|(&i, &n)| i / n)
                    .collect();
                (self.array.chunk_key(&shard), Some(range))
            }
        };
        let uri = format!(
            "{}/{}",
            group_uri.trim_end_matches('/'),
            encode_key_path(key.as_str())
        );
        Ok(Some(NativeChunk { uri, range }))
    }
}

/// A store key as a URI path: each `/`-separated segment percent-encoded
/// outside the unreserved set, so the chunk URI decodes back to the key
/// (an array named `a%41` or `a#b` stays itself).
fn encode_key_path(key: &str) -> String {
    let mut out = String::with_capacity(key.len());
    for byte in key.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn row_major_index(indices: &[u64], grid: &[u64]) -> usize {
    indices
        .iter()
        .zip(grid)
        .fold(0u64, |linear, (&i, &n)| linear * n + i) as usize
}

/// How many shards' indexes are read at once when opening a sharded array.
const SHARD_INDEX_CONCURRENCY: usize = 32;

impl TileLayout {
    /// Read `array`'s codecs and, when it is sharded, every inner chunk's
    /// byte range from the shard indexes.
    async fn open(
        array: Array<dyn AsyncReadableListableStorageTraits>,
        inner_grid: &[u64],
        inner_shape: &[u64],
    ) -> Result<Self, ArrowError> {
        let path = array.path().to_string();
        let invalid =
            |msg: String| ArrowError::InvalidArgumentError(format!("array {path}: {msg}"));
        let ArrayMetadata::V3(metadata) = array.metadata_opt(
            &ArrayMetadataOptions::default()
                .with_metadata_convert_version(MetadataConvertVersion::V3),
        ) else {
            return Err(invalid("metadata did not convert to Zarr v3".to_string()));
        };
        let codecs_value = serde_json::to_string(&metadata.codecs)
            .map_err(|e| invalid(format!("cannot write its codecs: {e}")))?;
        let mut codecs = parse_codecs(&codecs_value).map_err(|e| invalid(e.to_string()))?;
        let fill_value = array.fill_value().as_ne_bytes().to_vec();

        // Inner chunks are byte ranges of their shard only when sharding is
        // the array's only top-level codec; with another codec beside it
        // (a transpose before it, or compression over the whole shard) the
        // rows are whole shards, decoded with the full codec list.
        let shards = if array.is_exclusively_sharded() {
            let inner = codecs[0]
                .configuration
                .get("codecs")
                .ok_or_else(|| invalid("its sharding codec lists no inner codecs".to_string()))?
                .to_string();
            let sharding = codecs.remove(0);
            codecs = parse_codecs(&inner).map_err(|e| invalid(e.to_string()))?;
            Some(read_shard_ranges(&array, &sharding, inner_grid, inner_shape).await?)
        } else {
            None
        };
        Ok(Self {
            array,
            codecs: codecs_json(&codecs),
            fill_value,
            shards,
        })
    }
}

/// Every inner chunk's byte range within its shard, one shard index read
/// per shard ([`SHARD_INDEX_CONCURRENCY`] at a time). The index is decoded
/// here rather than through zarrs, which adds an empty inner chunk's
/// `u64::MAX` offset and size without checking.
async fn read_shard_ranges(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    sharding: &Codec,
    inner_grid: &[u64],
    inner_shape: &[u64],
) -> Result<ShardRanges, ArrowError> {
    let path = array.path().to_string();
    let invalid = |msg: String| ArrowError::InvalidArgumentError(format!("array {path}: {msg}"));
    let shard_grid = array.chunk_grid_shape().to_vec();
    let shard_shape = array
        .chunk_shape(&vec![0u64; shard_grid.len()])
        .map_err(|e| invalid(format!("cannot read its shard shape: {e}")))?;
    let per_shard: Vec<u64> = shard_shape
        .iter()
        .zip(inner_shape)
        .map(|(shard, &inner)| shard.get() / inner)
        .collect();

    // The index is `per_shard` x 2 little-endian u64s (offset, size),
    // encoded with `index_codecs`: `bytes` and optionally `crc32c`, which
    // keep its size fixed.
    let index_codecs = match sharding.configuration.get("index_codecs") {
        Some(value) => parse_codecs(&value.to_string()).map_err(|e| invalid(e.to_string()))?,
        None => {
            return Err(invalid(
                "its sharding codec has no index_codecs".to_string(),
            ));
        }
    };
    let mut index_size: u64 = per_shard.iter().product::<u64>() * 16;
    for codec in &index_codecs {
        match codec.name.as_str() {
            "bytes" => {}
            "crc32c" => index_size += 4,
            other => {
                return Err(invalid(format!(
                    "shard index codec '{other}' is not supported (only bytes and crc32c)"
                )));
            }
        }
    }
    let index_codecs = codecs_json(&index_codecs);
    let index_range = match sharding
        .configuration
        .get("index_location")
        .and_then(|v| v.as_str())
    {
        None | Some("end") => ByteRange::Suffix(index_size),
        Some("start") => ByteRange::FromStart(0, Some(index_size)),
        Some(other) => return Err(invalid(format!("unknown shard index_location '{other}'"))),
    };
    let mut index_shape: Vec<i64> = per_shard.iter().map(|&n| n as i64).collect();
    index_shape.push(2);

    let storage = array.storage();
    let shard_count: usize = shard_grid.iter().map(|&n| n as usize).product();
    let total: usize = inner_grid.iter().map(|&n| n as usize).product();
    let reads = (0..shard_count).map(|linear_shard| {
        let shard = unravel(linear_shard as u64, &shard_grid);
        let key = array.chunk_key(&shard);
        let (storage, index_codecs, index_shape, per_shard) = (
            Arc::clone(&storage),
            &index_codecs,
            &index_shape,
            &per_shard,
        );
        let invalid = &invalid;
        async move {
            let encoded = storage
                .get_partial(&key, index_range)
                .await
                .map_err(|e| invalid(format!("cannot read shard {shard:?}'s index: {e}")))?;
            // A shard never written holds only fill.
            let Some(encoded) = encoded else {
                return Ok(Vec::new());
            };
            let index = decode_chunk(
                index_codecs,
                &encoded,
                index_shape,
                BandDataType::UInt64,
                None,
            )
            .map_err(|e| invalid(format!("shard {shard:?} has a bad index: {e}")))?;
            let entries: Vec<u64> = index
                .as_slice()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .collect();
            let mut out = Vec::new();
            let mut local = vec![0u64; shard.len()];
            loop {
                let inner: Vec<u64> = shard
                    .iter()
                    .zip(per_shard)
                    .zip(&local)
                    .map(|((&s, &n), &l)| s * n + l)
                    .collect();
                if inner.iter().zip(inner_grid).all(|(&i, &n)| i < n) {
                    let entry = row_major_index(&local, per_shard);
                    let (offset, size) = (entries[2 * entry], entries[2 * entry + 1]);
                    let range = if offset == u64::MAX && size == u64::MAX {
                        None
                    } else if offset
                        .checked_add(size)
                        .is_none_or(|end| end > i64::MAX as u64)
                    {
                        return Err(invalid(format!(
                            "shard {shard:?} indexes inner chunk {inner:?} at offset {offset} \
                             size {size}, past any object"
                        )));
                    } else {
                        Some((offset, size))
                    };
                    out.push((row_major_index(&inner, inner_grid), range));
                }
                if !advance_chunk_indices(&mut local, per_shard) {
                    break;
                }
            }
            Ok::<_, ArrowError>(out)
        }
    });
    let mut ranges = vec![None; total];
    let mut stream = futures::stream::iter(reads).buffer_unordered(SHARD_INDEX_CONCURRENCY);
    while let Some(shard) = stream.next().await {
        for (linear, range) in shard? {
            ranges[linear] = range;
        }
    }
    drop(stream);
    Ok(ShardRanges { per_shard, ranges })
}

/// The row-major `linear` position in `grid` as per-dimension indices.
fn unravel(mut linear: u64, grid: &[u64]) -> Vec<u64> {
    let mut indices = vec![0u64; grid.len()];
    for (index, &n) in indices.iter_mut().zip(grid).rev() {
        *index = linear % n;
        linear /= n;
    }
    indices
}

/// Bundle of group-level state returned by [`open_and_validate`].
struct OpenedGroup {
    array_infos: Vec<ArrayInfo>,
    geo: GroupGeoMetadata,
    group_transform: [f64; 6],
    spatial_dim_indices: Vec<usize>,
}

/// Open the Zarr group, parse and validate group metadata, and return
/// everything `ZarrChunkReader` needs to iterate without further I/O
/// (apart from per-chunk byte fetches by future resolvers).
async fn open_and_validate(
    storage: AsyncReadableListableStorage,
    group_uri: &str,
    arrays_filter: Option<&[String]>,
    tile: bool,
) -> Result<OpenedGroup, ArrowError> {
    let group = Group::async_open(storage.clone(), "/").await.map_err(|e| {
        ArrowError::ExternalError(Box::new(sedona_internal_datafusion_err!(
            "failed to open Zarr group at {group_uri}: {e}"
        )))
    })?;

    let mut geo = GroupGeoMetadata::from_attributes(group.attributes())?;

    let arrays = match arrays_filter {
        // Explicit filter: open each named array directly, skipping the
        // listing step. This is the only viable path against backends
        // that don't expose directory listing (plain HTTPS without
        // WebDAV, S3-via-HttpStore) and is strictly less I/O than
        // list-then-filter when the user already knows what they want.
        // A 1-D array named explicitly is a user error — surface it
        // immediately rather than letting the spatial-dim resolver
        // fail with a confusing message downstream.
        Some(names) => {
            let arrays = open_named_arrays(&storage, names, group_uri).await?;
            for (name, array) in names.iter().zip(arrays.iter()) {
                if array.shape().len() < 2 {
                    return Err(ArrowError::InvalidArgumentError(format!(
                        "array {name:?} has rank {} (shape {:?}); a raster band \
                         requires at least 2 dimensions and cannot be read.",
                        array.shape().len(),
                        array.shape()
                    )));
                }
            }
            arrays
        }
        // Discovery: list direct children of the group and try to open
        // each as an array. Per-array open failures are logged + skipped
        // rather than poisoning the whole group, so a single malformed
        // sibling (e.g. ITS_LIVE's U-typed coord variables with null
        // fill values) doesn't take the whole read offline. 1-D arrays
        // (typical xarray coord variables) are silently dropped so a
        // canonical xarray layout reads cleanly.
        None => {
            let arrays = enumerate_child_arrays(&group, &storage, group_uri).await?;
            if arrays.is_empty() {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "Zarr group at {group_uri} has no child arrays"
                )));
            }
            // Sort by path so band order is deterministic: zarrs's store
            // listing order is implementation-defined (filesystem stores
            // happen to enumerate alphabetically, but that is not a
            // contract). With an explicit `arrays` list the caller's order
            // is the band order, so only this arm sorts.
            let mut kept: Vec<_> = arrays.into_iter().filter(|a| a.shape().len() > 1).collect();
            kept.sort_by(|a, b| a.path().as_str().cmp(b.path().as_str()));
            if kept.is_empty() {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "Zarr group at {group_uri} contains only 1-D arrays (typical \
                     xarray-style coord variables); a raster band requires at least \
                     2 dimensions, so this group has nothing readable as a raster"
                )));
            }
            kept
        }
    };

    // CF / rioxarray groups declare their CRS — and often the affine
    // `GeoTransform` — on a separate scalar grid-mapping variable (commonly
    // `spatial_ref`) rather than in the group attributes. When the group
    // attributes left either unresolved, consult that variable before we drop
    // the open array handles.
    let cf_transform = if geo.crs.is_none() || geo.transform.is_none() {
        let cf = cf_georeference_from_grid_mapping(&storage, &arrays).await;
        if geo.crs.is_none() {
            geo.crs = cf.crs;
        }
        // Only relevant when the group declared no `spatial:transform`; otherwise
        // the explicit group transform wins in `resolve_group_transform`.
        geo.transform.is_none().then_some(cf.transform).flatten()
    } else {
        None
    };

    let array_infos = collect_array_infos(arrays, tile).await?;

    // Spatial-dim resolution. Two configurations are accepted:
    //   - dim_names ends with a recognized spatial pair — ["y", "x"],
    //     ["lat", "lon"], or ["latitude", "longitude"] (canonical for
    //     georeferenced 2-D and time-series rasters); the spatial extent
    //     is the chunk's last two dims.
    //   - `spatial:dims` attribute on the group explicitly names them.
    // Anything else errors with a clear message — silently picking dims
    // would produce wrong per-row transforms.
    let spatial_dim_indices =
        resolve_spatial_dim_indices(&array_infos[0].dim_names, geo.spatial_dims.as_deref())?;
    validate_group_constraints(&array_infos, &spatial_dim_indices, tile)?;

    // Effective transform + CRS. An explicit transform wins (GeoZarr
    // `spatial:transform`, then the CF `GeoTransform`); failing that a
    // `spatial:bbox`; failing that the spatial coordinate arrays (the common
    // CF / non-GeoZarr case); failing that identity pixel coords.
    let group_transform = resolve_group_transform(
        &storage,
        group_uri,
        &mut geo,
        cf_transform,
        &array_infos,
        &spatial_dim_indices,
    )
    .await?;

    // chunk_grid_shape comes from untrusted Zarr metadata; bound-check the
    // product so a hostile or malformed grid can't make per-batch
    // RasterBuilder capacity (or downstream consumers) overflow.
    array_infos[0]
        .chunk_grid_shape
        .iter()
        .try_fold(1usize, |acc, &n| {
            usize::try_from(n).ok().and_then(|n| acc.checked_mul(n))
        })
        .ok_or_else(|| {
            ArrowError::InvalidArgumentError(format!(
                "chunk grid shape {:?} overflows usize",
                array_infos[0].chunk_grid_shape
            ))
        })?;

    Ok(OpenedGroup {
        array_infos,
        geo,
        group_transform,
        spatial_dim_indices,
    })
}

/// Resolve the group's GDAL geotransform. An explicit `spatial:transform` wins;
/// failing that a `spatial:bbox`; failing that the spatial coordinate arrays;
/// failing that the identity pixel transform. Infers and sets `geo.crs` from the
/// spatial dim names when deriving from a bbox or coordinate arrays and none is
/// declared.
async fn resolve_group_transform(
    storage: &AsyncReadableListableStorage,
    group_uri: &str,
    geo: &mut GroupGeoMetadata,
    cf_transform: Option<[f64; 6]>,
    array_infos: &[ArrayInfo],
    spatial_dim_indices: &[usize],
) -> Result<[f64; 6], ArrowError> {
    // An explicit transform wins, GeoZarr `spatial:transform` first and then the
    // CF `GeoTransform` from the grid-mapping variable (both already GDAL order).
    if let Some(t) = geo.transform {
        return Ok(t);
    }
    if let Some(t) = cf_transform {
        log::debug!(
            "Zarr group at {group_uri} has no `spatial:transform`; using the CF \
             `GeoTransform` from the grid-mapping variable"
        );
        return Ok(t);
    }
    // spatial_dim_indices is validated upstream to be [y_index, x_index].
    let y_axis = spatial_dim_indices[0];
    let x_axis = spatial_dim_indices[1];

    // A declared `spatial:bbox` is a stronger georeferencing signal than CF
    // coordinate arrays, so try it first. An unusable bbox is non-fatal — warn
    // and fall through to the coordinate arrays.
    if let Some(t) = transform_from_bbox(group_uri, geo, array_infos, y_axis, x_axis) {
        return Ok(t);
    }
    transform_from_coordinate_arrays(storage, group_uri, geo, array_infos, y_axis, x_axis).await
}

/// Try to derive a transform from `spatial:bbox` and the array's *own* shape (no
/// separate `spatial:shape` attribute that could drift). Returns `None` — so the
/// caller falls back to coordinate arrays — when there is no bbox or it is
/// unusable. Infers `geo.crs` from the spatial dim names when none is declared.
fn transform_from_bbox(
    group_uri: &str,
    geo: &mut GroupGeoMetadata,
    array_infos: &[ArrayInfo],
    y_axis: usize,
    x_axis: usize,
) -> Option<[f64; 6]> {
    let bbox = geo.bbox?;
    let height = array_infos[0].shape[y_axis];
    let width = array_infos[0].shape[x_axis];
    match geotransform_from_bbox_and_spatial_shape(bbox, height, width, geo.registration.as_deref())
    {
        Ok(gt) => {
            // Mirror the coordinate-array path: when the group declares no CRS,
            // infer a geographic one from the spatial dim names (lat/lon).
            // Generic y/x stay CRS-less (attach via RS_SetCRS).
            if geo.crs.is_none()
                && let Some(inferred) = coords::infer_geographic_crs(
                    &array_infos[0].dim_names[y_axis],
                    &array_infos[0].dim_names[x_axis],
                )
            {
                geo.crs = Some(inferred.to_string());
            }
            log::debug!(
                "Zarr group at {group_uri} has no `spatial:transform`; derived a \
                 geotransform from `spatial:bbox` and the {height}x{width} array shape"
            );
            Some(gt)
        }
        Err(e) => {
            log::warn!(
                "Zarr group at {group_uri}: `spatial:bbox` is unusable ({e}); \
                 falling back to coordinate arrays for georeferencing"
            );
            None
        }
    }
}

/// Derive a transform from the spatial coordinate arrays, falling back to the
/// identity pixel transform when they are absent or unusable. Errors if a CRS is
/// declared but no transform can be derived (silently using pixel coordinates
/// would produce wrong spatial-join results). Infers `geo.crs` from the spatial
/// dim names when none is declared and the coordinates are usable.
async fn transform_from_coordinate_arrays(
    storage: &AsyncReadableListableStorage,
    group_uri: &str,
    geo: &mut GroupGeoMetadata,
    array_infos: &[ArrayInfo],
    y_axis: usize,
    x_axis: usize,
) -> Result<[f64; 6], ArrowError> {
    let y_name = array_infos[0].dim_names[y_axis].clone();
    let x_name = array_infos[0].dim_names[x_axis].clone();
    let x_vals = coords::read_coord_values(storage, &x_name).await?;
    let y_vals = coords::read_coord_values(storage, &y_name).await?;

    // A coordinate array must span the data extent along its axis; a length
    // mismatch is a malformed coord variable that would yield a wrong scale, so
    // refuse to derive a transform from it.
    let x_ok = x_vals
        .as_ref()
        .is_none_or(|v| v.len() as u64 == array_infos[0].shape[x_axis]);
    let y_ok = y_vals
        .as_ref()
        .is_none_or(|v| v.len() as u64 == array_infos[0].shape[y_axis]);
    if !(x_ok && y_ok) {
        log::warn!(
            "Zarr group at {group_uri}: a spatial coordinate array's length does not \
             match the data extent; ignoring coordinates for georeferencing"
        );
    }
    let derived = match (x_ok && y_ok, x_vals, y_vals) {
        (true, Some(x), Some(y)) => coords::transform_from_coords(&x, &y),
        _ => None,
    };
    match derived {
        Some(t) => {
            // Regular CF coordinate arrays imply geographic lon/lat; infer the
            // CRS from the dim names only when none was declared. Generic y/x stay
            // CRS-less (attach via RS_SetCRS).
            let crs_note = if let Some(declared) = geo.crs.as_deref() {
                format!("keeping the declared CRS {declared:?}")
            } else if let Some(inferred) = coords::infer_geographic_crs(&y_name, &x_name) {
                geo.crs = Some(inferred.to_string());
                format!("inferred CRS {inferred} from the dim names")
            } else {
                "no CRS inferred (spatial dims are not lat/lon) — set one with RS_SetCRS"
                    .to_string()
            };
            log::debug!(
                "Zarr group at {group_uri} has no `spatial:transform`; derived a \
                 geotransform from the {x_name:?}/{y_name:?} coordinate arrays; {crs_note}"
            );
            Ok(t)
        }
        // CRS-without-transform and no usable coordinate arrays is almost always
        // malformed metadata; error rather than silently using pixel coordinates
        // in spatial joins.
        None if geo.crs.is_some() => Err(ArrowError::InvalidArgumentError(format!(
            "Zarr group at {group_uri} declares a CRS but has neither a \
             `spatial:transform` attribute nor regularly-spaced numeric spatial \
             coordinate arrays; refusing to fall back to the identity transform \
             because that would silently produce wrong results in spatial joins. \
             Declare `spatial:transform`, provide regular coordinate arrays, or \
             remove the CRS to read this as a non-georeferenced datacube."
        ))),
        // No CRS and no usable coordinates: index space, with a breadcrumb so
        // spatial-join surprises are debuggable.
        None => {
            log::warn!(
                "Zarr group at {group_uri} has no `spatial:transform` and no usable \
                 spatial coordinate arrays; falling back to the identity \
                 pixel-coordinate transform [0, 1, 0, 0, 0, -1]. Spatial operations \
                 against this raster will use pixel coordinates."
            );
            Ok([0.0, 1.0, 0.0, 0.0, 0.0, -1.0])
        }
    }
}

/// Open arrays at the explicit paths requested by the caller, skipping
/// the group listing step entirely. Used when `arrays_filter` is `Some`
/// — the canonical path for backends that can't list (plain HTTPS / S3
/// behind HttpStore) and a strict subset of work for any other backend.
async fn open_named_arrays(
    storage: &AsyncReadableListableStorage,
    names: &[String],
    group_uri: &str,
) -> Result<Vec<Array<dyn AsyncReadableListableStorageTraits>>, ArrowError> {
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let normalized = name.trim_start_matches('/');
        let path = format!("/{normalized}");
        let array = Array::async_open(storage.clone(), &path)
            .await
            .map_err(|e| {
                ArrowError::InvalidArgumentError(format!(
                    "Zarr group at {group_uri} has no array named {name:?} \
                     (or its metadata could not be parsed): {e}"
                ))
            })?;
        out.push(array);
    }
    Ok(out)
}

/// CRS and/or affine transform read from a CF grid-mapping variable.
#[derive(Default)]
struct CfGeoreference {
    crs: Option<String>,
    transform: Option<[f64; 6]>,
}

/// Resolve the CRS and affine `GeoTransform` from a CF / rioxarray grid-mapping
/// variable.
///
/// rioxarray writes the CRS (and usually the `GeoTransform`) to a scalar
/// variable (conventionally `spatial_ref`, sometimes `crs`) carrying `crs_wkt` /
/// `spatial_ref` and `GeoTransform` attributes, linked from each data variable
/// via the CF `grid_mapping` attribute — or, as rioxarray does, listed in the
/// data variable's `coordinates` attribute. That variable is a 0-D scalar, so it
/// never appears among the rank ≥ 2 data arrays and must be opened on its own.
///
/// Candidate names are gathered in priority order — `grid_mapping` targets
/// first, then `coordinates` tokens, then the conventional `spatial_ref` /
/// `crs` — and the first candidate that opens and carries either a CRS or a
/// `GeoTransform` wins (both are read from that one variable). A candidate that
/// is missing, unreadable, or carries neither is skipped, so a group without a
/// grid-mapping variable simply stays unreferenced.
async fn cf_georeference_from_grid_mapping(
    storage: &AsyncReadableListableStorage,
    data_arrays: &[Array<dyn AsyncReadableListableStorageTraits>],
) -> CfGeoreference {
    let candidates = cf_crs_candidate_names(data_arrays.iter().map(|a| a.attributes()));
    for name in candidates {
        let path = format!("/{}", name.trim_start_matches('/'));
        let array = match Array::async_open(storage.clone(), &path).await {
            Ok(array) => array,
            // An absent candidate and a transient/permission failure look
            // alike here; georeferencing is optional so we keep trying, but
            // leave a breadcrumb so a genuinely broken store stays traceable.
            Err(e) => {
                log::debug!("Zarr grid-mapping candidate {name:?}: open failed: {e}");
                continue;
            }
        };
        let attrs = array.attributes();
        let crs = match crs_from_cf_attributes(attrs) {
            Ok(crs) => crs,
            // A malformed CRS attribute on a candidate variable shouldn't take
            // the whole read offline; log and treat it as absent.
            Err(e) => {
                log::warn!("Zarr grid-mapping variable {name:?}: ignoring CRS: {e}");
                None
            }
        };
        let transform = geotransform_from_cf_attributes(attrs);
        // The first variable that carries either is the grid-mapping variable;
        // both come from it, so stop here.
        if crs.is_some() || transform.is_some() {
            return CfGeoreference { crs, transform };
        }
    }
    CfGeoreference::default()
}

/// Gather candidate grid-mapping variable names from the data arrays'
/// attributes, in the order they should be tried: every `grid_mapping`
/// target, then every `coordinates` token, then the conventional
/// `spatial_ref` / `crs`. De-duplicated, first occurrence wins.
///
/// CF 1.7+ allows an extended `grid_mapping` form, `"<crs var>: <coord>
/// <coord> ..."`, where the grid-mapping variable name carries a trailing
/// colon; we strip it so that name resolves. The colon-less coordinate names
/// in that form are tried too — harmless, they carry no CRS attribute.
fn cf_crs_candidate_names<'a>(
    array_attrs: impl Iterator<Item = &'a serde_json::Map<String, serde_json::Value>>,
) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let mut push = |s: &str| {
        for tok in s.split_whitespace() {
            let tok = tok.trim_end_matches(':');
            if !tok.is_empty() && !names.iter().any(|n| n == tok) {
                names.push(tok.to_string());
            }
        }
    };
    let attrs: Vec<_> = array_attrs.collect();
    for key in ["grid_mapping", "coordinates"] {
        for a in &attrs {
            if let Some(s) = a.get(key).and_then(|v| v.as_str()) {
                push(s);
            }
        }
    }
    for conventional in ["spatial_ref", "crs"] {
        push(conventional);
    }
    names
}

/// Discover the group's direct child arrays.
///
/// Discovery goes through zarrs's [`Group::async_children`], which uses
/// the group's V3 `consolidated_metadata` block when present (no
/// per-node storage reads) and otherwise lists the store. Listing is
/// unsupported on some backends — plain HTTPS / S3-behind-`HttpStore`
/// answer directory listing with `405 Method Not Allowed` — so a store
/// that has neither consolidated metadata nor listing yields an
/// actionable error pointing at the `arrays` option rather than a raw
/// store error.
///
/// Each array is then built from its already-parsed metadata. Per-array
/// failures are logged at warn level and the child is skipped — a single
/// malformed sibling array (e.g. an xarray-style coord variable with a
/// dtype zarrs can't yet parse) can no longer poison the whole group.
/// Subgroups are skipped via the `NodeMetadata::Group` arm.
async fn enumerate_child_arrays(
    group: &Group<dyn AsyncReadableListableStorageTraits>,
    storage: &AsyncReadableListableStorage,
    group_uri: &str,
) -> Result<Vec<Array<dyn AsyncReadableListableStorageTraits>>, ArrowError> {
    let children = group.async_children(false).await.map_err(|e| {
        ArrowError::ExternalError(Box::new(sedona_internal_datafusion_err!(
            "failed to discover child arrays of Zarr group at {group_uri}: {e}. \
             If this store has no consolidated metadata and does not support \
             directory listing (for example a plain HTTPS server), pass the \
             `arrays` option to name the arrays to read."
        )))
    })?;

    let mut arrays = Vec::with_capacity(children.len());
    for node in children {
        let path = node.path().to_string();
        match NodeMetadata::from(node) {
            NodeMetadata::Array(metadata) => {
                match Array::new_with_metadata(storage.clone(), &path, metadata) {
                    Ok(array) => arrays.push(array),
                    Err(e) => log::warn!(
                        "skipping Zarr child {path} in {group_uri}: not usable as an array ({e})"
                    ),
                }
            }
            NodeMetadata::Group(_) => {}
        }
    }
    Ok(arrays)
}

/// Collect per-array metadata from open zarrs `Array` handles, in the
/// order given: that order becomes the band order of every row.
async fn collect_array_infos(
    arrays: Vec<Array<dyn AsyncReadableListableStorageTraits>>,
    tile: bool,
) -> Result<Vec<ArrayInfo>, ArrowError> {
    let mut out = Vec::with_capacity(arrays.len());
    for array in arrays {
        let path = array.path().to_string();
        let data_type = zarr_to_band_data_type(array.data_type())?;
        let dim_names = resolve_dim_names(&array, &path)?;
        // For a sharded array zarrs' chunk grid is the shard grid and its
        // subchunk grid is the inner-chunk grid; for any other array the
        // two are the same grid. Rows follow the inner chunks, so a shard
        // is never decoded whole. The effective subchunk shape accounts
        // for array-to-array codecs ahead of the sharding codec; when
        // zarrs cannot determine it, its subchunk grid is the shard grid
        // and the shard shape is the matching row shape.
        // Tiled rows of an array that is sharded but not exclusively are
        // whole shards (see `TileLayout::open`).
        let whole_shards = tile && array.is_sharded() && !array.is_exclusively_sharded();
        let chunk_grid_shape = if whole_shards {
            array.chunk_grid_shape().to_vec()
        } else {
            array.subchunk_grid_shape()
        };
        let subchunk_shape = if whole_shards {
            None
        } else {
            array.effective_subchunk_shape()
        };
        let chunk_shape: Vec<u64> = match subchunk_shape {
            Some(shape) => shape.iter().map(|n| n.get()).collect(),
            None => array
                .chunk_shape(&vec![0u64; chunk_grid_shape.len()])
                .map_err(|e| {
                    ArrowError::ExternalError(Box::new(sedona_internal_datafusion_err!(
                        "array {path}: failed to query chunk shape: {e}"
                    )))
                })?
                .iter()
                .map(|n| n.get())
                .collect(),
        };
        let shape = array.shape().to_vec();
        let fill_bytes = array.fill_value().as_ne_bytes();
        let nodata = if fill_bytes.is_empty() {
            None
        } else {
            Some(fill_bytes.to_vec())
        };
        let metadata_name = match array.metadata() {
            ArrayMetadata::V3(_) => "zarr.json",
            ArrayMetadata::V2(_) => ".zarray",
        };
        let tile = if tile {
            Some(TileLayout::open(array, &chunk_grid_shape, &chunk_shape).await?)
        } else {
            None
        };
        out.push(ArrayInfo {
            path,
            metadata_name,
            data_type,
            dim_names,
            chunk_grid_shape,
            chunk_shape,
            shape,
            nodata,
            tile,
        });
    }
    Ok(out)
}

/// Resolve dimension names for an array, supporting both Zarr v3
/// (first-class `dimension_names` field) and Zarr v2 with the xarray
/// `_ARRAY_DIMENSIONS` attribute. Errors if neither carries a complete
/// set of named dimensions matching the array's rank.
fn resolve_dim_names<S: ?Sized>(array: &Array<S>, path: &str) -> Result<Vec<String>, ArrowError> {
    let rank = array.shape().len();

    if let Some(names) = array.dimension_names() {
        return names
            .iter()
            .enumerate()
            .map(|(i, n)| {
                n.clone().ok_or_else(|| {
                    ArrowError::InvalidArgumentError(format!(
                        "array {path}: dimension {i} has no name; every Zarr array \
                         dimension must be named",
                    ))
                })
            })
            .collect();
    }

    // Zarr v2 fallback: xarray's `_ARRAY_DIMENSIONS` convention. v2 had no
    // first-class dimension_names field and zarrs's v2->v3 converter
    // preserves attributes verbatim without lifting this one.
    if let Some(value) = array.attributes().get("_ARRAY_DIMENSIONS") {
        let arr = value.as_array().ok_or_else(|| {
            ArrowError::InvalidArgumentError(format!(
                "array {path}: _ARRAY_DIMENSIONS must be a JSON array of strings; got {value}"
            ))
        })?;
        if arr.len() != rank {
            return Err(ArrowError::InvalidArgumentError(format!(
                "array {path}: _ARRAY_DIMENSIONS has {} entries but array has rank {rank}",
                arr.len()
            )));
        }
        return arr
            .iter()
            .enumerate()
            .map(|(i, v)| {
                v.as_str().map(str::to_string).ok_or_else(|| {
                    ArrowError::InvalidArgumentError(format!(
                        "array {path}: _ARRAY_DIMENSIONS[{i}] must be a string; got {v}"
                    ))
                })
            })
            .collect();
    }

    Err(ArrowError::InvalidArgumentError(format!(
        "array {path}: no dimension names found. Zarr v3 arrays must set \
         `dimension_names`; Zarr v2 arrays must set the `_ARRAY_DIMENSIONS` \
         attribute (xarray convention)."
    )))
}

/// Tiled bands share a chunk layout. All bands share dimension names and
/// spatial extents, since every raster row has one spatial shape.
fn validate_group_constraints(
    infos: &[ArrayInfo],
    spatial_dim_indices: &[usize],
    tile: bool,
) -> Result<(), ArrowError> {
    let first = &infos[0];
    for other in &infos[1..] {
        if tile && other.chunk_grid_shape != first.chunk_grid_shape {
            return Err(ArrowError::InvalidArgumentError(format!(
                "arrays {} and {} have different chunk grid shapes ({:?} vs {:?}); \
                 every array in the group must share the same chunk grid. \
                 Pass `arrays = [...]` to read only compatible arrays.",
                first.path, other.path, first.chunk_grid_shape, other.chunk_grid_shape
            )));
        }
        if tile && other.chunk_shape != first.chunk_shape {
            return Err(ArrowError::InvalidArgumentError(format!(
                "arrays {} and {} have different chunk shapes ({:?} vs {:?}); \
                 every array in the group must share the same chunk shape. \
                 Pass `arrays = [...]` to read only compatible arrays.",
                first.path, other.path, first.chunk_shape, other.chunk_shape
            )));
        }
        if other.dim_names != first.dim_names {
            return Err(ArrowError::InvalidArgumentError(format!(
                "arrays {} and {} have different dimension names ({:?} vs {:?}); \
                 every array in the group must declare identical dim_names. \
                 Pass `arrays = [...]` to read only compatible arrays.",
                first.path, other.path, first.dim_names, other.dim_names
            )));
        }
        for &axis in spatial_dim_indices {
            if other.shape[axis] != first.shape[axis] {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "arrays {} and {} have different extents along spatial dimension {:?} \
                     ({} vs {}). Pass `arrays=[...]` to select compatible arrays.",
                    first.path,
                    other.path,
                    first.dim_names[axis],
                    first.shape[axis],
                    other.shape[axis]
                )));
            }
        }
    }
    Ok(())
}

/// The stored chunk may include fill padding beyond the array boundary.
fn clipped_chunk_shape(info: &ArrayInfo, indices: &[u64]) -> Vec<u64> {
    info.shape
        .iter()
        .zip(&info.chunk_shape)
        .zip(indices)
        .map(|((&extent, &chunk), &index)| {
            chunk.min(extent.saturating_sub(index.saturating_mul(chunk)))
        })
        .collect()
}

/// Pick the `(y_index, x_index)` axes of an array's dim_names.
///
/// If `spatial_dims` is provided via the group's `spatial:dims` attribute,
/// look up those names by position. Otherwise, default to the last two
/// dims and require they form a recognized spatial pair — `[y, x]`,
/// `[lat, lon]`, or `[latitude, longitude]` (in that order), the common
/// CF / GeoZarr-2D conventions. Anything else errors.
fn resolve_spatial_dim_indices(
    dim_names: &[String],
    spatial_dims: Option<&[String]>,
) -> Result<Vec<usize>, ArrowError> {
    if let Some(spatial) = spatial_dims {
        let mut idx = Vec::with_capacity(spatial.len());
        for s in spatial {
            let i = dim_names.iter().position(|n| n == s).ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "spatial:dims declared name {s:?} not found in array dim_names {dim_names:?}",
                ))
            })?;
            idx.push(i);
        }
        return Ok(idx);
    }
    let n = dim_names.len();
    if n < 2 {
        return Err(ArrowError::InvalidArgumentError(format!(
            "at least 2 dimensions are required to resolve spatial axes; got {dim_names:?}",
        )));
    }
    if !is_spatial_dim_pair(&dim_names[n - 2], &dim_names[n - 1]) {
        return Err(ArrowError::InvalidArgumentError(format!(
            "the last two dim_names must be a recognized spatial pair \
             ([\"y\", \"x\"], [\"lat\", \"lon\"], or [\"latitude\", \"longitude\"]) \
             when `spatial:dims` is not declared; got {dim_names:?}",
        )));
    }
    Ok(vec![n - 2, n - 1])
}

/// Build the raster-level `(spatial_dims, spatial_shape)` for a chunk in the
/// X-first GIS order that `RasterRef::width()`/`height()`/`x_dim()`/`y_dim()`
/// and the GDAL geotransform expect (X/width at index 0).
///
/// `spatial_dim_indices` is in file (C-)order — the slowest-varying spatial
/// axis first, i.e. `[y_index, x_index]` for the 2-D case (see
/// [`resolve_spatial_dim_indices`]). Bands keep their natural C-order
/// `dim_names`/`shape` (matching the chunk's physical pixel layout); only
/// this logical raster-level descriptor is reordered, so reversing the
/// index list yields fastest-axis-first `[x, y]`. No pixel data is moved.
fn raster_spatial_metadata(
    dim_names: &[String],
    chunk_shape: &[u64],
    spatial_dim_indices: &[usize],
) -> (Vec<String>, Vec<i64>) {
    spatial_dim_indices
        .iter()
        .rev()
        .map(|&i| (dim_names[i].clone(), chunk_shape[i] as i64))
        .unzip()
}

/// Per-chunk transform: translate the group's transform so the chunk's
/// `[0, 0]` element maps to the chunk's spatial origin.
fn compute_row_transform(
    group_transform: &[f64; 6],
    chunk_indices: &[u64],
    chunk_shape: &[u64],
    spatial_dim_indices: &[usize],
) -> [f64; 6] {
    // GDAL GeoTransform layout: [origin_x, scale_x, skew_x, origin_y, skew_y, scale_y].
    // Translation along x = chunk_x_index × chunk_x_size in pixel-coordinate space,
    // converted to world coordinates via the affine.
    //
    // spatial_dim_indices is validated upstream to be [y_index, x_index].
    // Index 0 is the y axis, index 1 is the x axis.
    let y_axis = spatial_dim_indices[0];
    let x_axis = spatial_dim_indices[1];
    let x_offset = (chunk_indices[x_axis] * chunk_shape[x_axis]) as f64;
    let y_offset = (chunk_indices[y_axis] * chunk_shape[y_axis]) as f64;
    let [ox, sx, kx, oy, ky, sy] = *group_transform;
    [
        ox + sx * x_offset + kx * y_offset,
        sx,
        kx,
        oy + ky * x_offset + sy * y_offset,
        ky,
        sy,
    ]
}

/// Advance `chunk_indices` row-major over `chunk_grid_shape`. Returns
/// `true` while there are positions left, `false` when the grid is
/// exhausted (and the indices wrap back to all-zero).
fn advance_chunk_indices(chunk_indices: &mut [u64], chunk_grid_shape: &[u64]) -> bool {
    for i in (0..chunk_indices.len()).rev() {
        chunk_indices[i] += 1;
        if chunk_indices[i] < chunk_grid_shape[i] {
            return true;
        }
        chunk_indices[i] = 0;
    }
    false
}

/// Retrieve a single chunk's bytes as a fresh `Vec<u8>`.
///
/// Uses `ArrayBytes::Fixed`, so this errors for variable-length element
/// types — those don't have a `BandDataType` counterpart anyway, so the
/// dtype check in `collect_array_infos` rejects them upstream.
///
/// The sync chunk-decode path, exercised by the unit test below against a
/// filesystem fixture. Queries read chunks through the codecs instead.
#[cfg(test)]
fn retrieve_chunk_bytes<S>(array: &Array<S>, chunk_indices: &[u64]) -> Result<Vec<u8>, ArrowError>
where
    S: ?Sized + zarrs::storage::ReadableStorageTraits + 'static,
{
    let bytes = array
        .retrieve_chunk::<ArrayBytes<'static>>(chunk_indices)
        .map_err(|e| {
            ArrowError::ExternalError(Box::new(sedona_internal_datafusion_err!(
                "failed to retrieve chunk {:?} from {}: {e}",
                chunk_indices,
                array.path()
            )))
        })?;
    let raw = bytes.into_fixed().map_err(|_| {
        ArrowError::InvalidArgumentError(format!(
            "array {}: variable-length chunk bytes are not supported",
            array.path()
        ))
    })?;
    Ok(raw.into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tempfile::TempDir;
    use zarrs::array::ArrayBuilder;
    use zarrs::array::data_type;
    use zarrs_filesystem::FilesystemStore;

    use crate::{object_store_for_uri, open_storage_from_uri};

    /// Direct coverage for `retrieve_chunk_bytes`. The function is the
    /// only pixel-byte read primitive in the crate today; previously it
    /// was exercised through `group_to_indb_rasters` integration tests,
    /// which are gone now that the loader only emits OutDb anchors. The
    /// follow-up `RS_EnsureLoaded` resolver will call this directly.
    #[test]
    fn retrieve_chunk_bytes_returns_decoded_chunk() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());

        // 1×4 UInt8 array with chunks of size [1, 2] → chunk grid [1, 2].
        let arr = ArrayBuilder::new(vec![1u64, 4u64], vec![1u64, 2u64], data_type::uint8(), 0u8)
            .dimension_names(Some(["y", "x"]))
            .build(store.clone(), "/band")
            .unwrap();
        arr.store_metadata().unwrap();
        arr.store_chunk(&[0u64, 0u64], vec![10u8, 11u8]).unwrap();
        arr.store_chunk(&[0u64, 1u64], vec![20u8, 21u8]).unwrap();

        let chunk_0 = retrieve_chunk_bytes(&arr, &[0, 0]).unwrap();
        assert_eq!(chunk_0, vec![10u8, 11u8]);

        let chunk_1 = retrieve_chunk_bytes(&arr, &[0, 1]).unwrap();
        assert_eq!(chunk_1, vec![20u8, 21u8]);
    }

    /// Reader-level check of the array-to-band mapping: an explicit
    /// `arrays` list is the band order, discovery sorts by path.
    async fn band_paths(uri: &str, names: Option<&[String]>) -> Vec<String> {
        let storage = open_storage_from_uri(uri, object_store_for_uri(uri).unwrap()).unwrap();
        let reader = ZarrChunkReader::try_new(storage, uri, names, 8, true)
            .await
            .unwrap();
        reader
            .array_infos
            .iter()
            .map(|info| info.path.clone())
            .collect()
    }

    #[tokio::test]
    async fn arrays_option_order_is_band_order() {
        use zarrs::group::GroupBuilder;

        let tmp = TempDir::new().unwrap();
        let store_path = tmp.path().join("g.zarr");
        let store = Arc::new(FilesystemStore::new(&store_path).unwrap());
        GroupBuilder::new()
            .build(store.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();
        for name in ["b2", "a0", "a1"] {
            let arr =
                ArrayBuilder::new(vec![2u64, 2u64], vec![2u64, 2u64], data_type::uint8(), 0u8)
                    .dimension_names(Some(["y", "x"]))
                    .build(store.clone(), &format!("/{name}"))
                    .unwrap();
            arr.store_metadata().unwrap();
        }
        let uri = format!("file://{}", store_path.display());
        let names = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        assert_eq!(
            band_paths(&uri, Some(&names(&["a1", "a0"]))).await,
            ["/a1", "/a0"]
        );
        assert_eq!(
            band_paths(&uri, Some(&names(&["b2", "a0", "a1"]))).await,
            ["/b2", "/a0", "/a1"]
        );
        assert_eq!(
            band_paths(&uri, Some(&names(&["b2", "a1"]))).await,
            ["/b2", "/a1"]
        );
        // Discovery: deterministic, sorted by path regardless of store order.
        assert_eq!(band_paths(&uri, None).await, ["/a0", "/a1", "/b2"]);
    }

    #[tokio::test]
    async fn full_group_requires_matching_spatial_extents() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
        zarrs::group::GroupBuilder::new()
            .build(store.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();
        for (name, shape) in [("/a", [4, 6]), ("/b", [3, 5])] {
            ArrayBuilder::new(shape.to_vec(), vec![2, 3], data_type::uint8(), 0u8)
                .dimension_names(Some(["y", "x"]))
                .build(store.clone(), name)
                .unwrap()
                .store_metadata()
                .unwrap();
        }

        let uri = format!("file://{}", tmp.path().display());
        let storage = open_storage_from_uri(&uri, object_store_for_uri(&uri).unwrap()).unwrap();
        let err = ZarrChunkReader::try_new(storage.clone(), &uri, None, 8, false)
            .await
            .unwrap_err();
        let ArrowError::InvalidArgumentError(message) = err else {
            panic!("unexpected error: {err}");
        };
        for detail in [
            "/a",
            "/b",
            "spatial dimension \"y\"",
            "4 vs 3",
            "arrays=[...]",
        ] {
            assert!(message.contains(detail), "{message}");
        }

        let err = ZarrChunkReader::try_new(storage, &uri, None, 8, true)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("different extents"));
    }

    #[tokio::test]
    async fn full_group_accepts_different_chunk_grids() {
        let tmp = TempDir::new().unwrap();
        let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
        zarrs::group::GroupBuilder::new()
            .build(store.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();
        for (name, chunks) in [("/a", [2, 3]), ("/b", [4, 2])] {
            ArrayBuilder::new(vec![4, 6], chunks.to_vec(), data_type::uint8(), 0u8)
                .dimension_names(Some(["y", "x"]))
                .build(store.clone(), name)
                .unwrap()
                .store_metadata()
                .unwrap();
        }

        let uri = format!("file://{}", tmp.path().display());
        let storage = open_storage_from_uri(&uri, object_store_for_uri(&uri).unwrap()).unwrap();
        let reader = ZarrChunkReader::try_new(storage.clone(), &uri, None, 8, false)
            .await
            .unwrap();
        assert_eq!(
            reader.map(|batch| batch.unwrap().num_rows()).sum::<usize>(),
            1
        );

        let err = ZarrChunkReader::try_new(storage, &uri, None, 8, true)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("different chunk grid shapes"));
    }

    /// A sharded array reads as one row per inner chunk, not per shard.
    /// One 4×4 shard holding 2×2 inner chunks must give a 2×2 grid of
    /// 2×2 rows, the same as the unsharded array with 2×2 chunks.
    #[tokio::test]
    async fn sharded_array_rows_follow_inner_chunks() {
        use zarrs::group::GroupBuilder;

        let tmp = TempDir::new().unwrap();
        let store_path = tmp.path().join("g.zarr");
        let store = Arc::new(FilesystemStore::new(&store_path).unwrap());
        GroupBuilder::new()
            .build(store.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();
        // Shard shape [4, 4] (zarrs' "chunk" of a sharded array), inner
        // chunk shape [2, 2].
        ArrayBuilder::new(vec![4u64, 4u64], vec![4u64, 4u64], data_type::uint8(), 0u8)
            .dimension_names(Some(["y", "x"]))
            .subchunk_shape(vec![2u64, 2u64])
            .build(store.clone(), "/sharded")
            .unwrap()
            .store_metadata()
            .unwrap();
        ArrayBuilder::new(vec![4u64, 4u64], vec![2u64, 2u64], data_type::uint8(), 0u8)
            .dimension_names(Some(["y", "x"]))
            .build(store.clone(), "/plain")
            .unwrap()
            .store_metadata()
            .unwrap();
        let uri = format!("file://{}", store_path.display());

        for name in ["sharded", "plain"] {
            let storage = open_storage_from_uri(&uri, object_store_for_uri(&uri).unwrap()).unwrap();
            let reader =
                ZarrChunkReader::try_new(storage, &uri, Some(&[name.to_string()]), 8, true)
                    .await
                    .unwrap();
            assert_eq!(reader.array_infos[0].chunk_grid_shape, [2, 2], "{name}");
            assert_eq!(reader.array_infos[0].chunk_shape, [2, 2], "{name}");
            let rows: usize = reader.map(|batch| batch.unwrap().num_rows()).sum();
            assert_eq!(rows, 4, "{name}");

            let storage = open_storage_from_uri(&uri, object_store_for_uri(&uri).unwrap()).unwrap();
            let reader =
                ZarrChunkReader::try_new(storage, &uri, Some(&[name.to_string()]), 8, false)
                    .await
                    .unwrap();
            let rows: usize = reader.map(|batch| batch.unwrap().num_rows()).sum();
            assert_eq!(rows, 1, "full-array mode for {name}");
        }
    }

    /// Tiled rows are native chunk references that the standard codecs
    /// decode to the array's values: a sharded array's inner chunks as byte
    /// ranges of their shard (an inner chunk its shard leaves out, and a
    /// shard never written, as fill with no chunk), and an unsharded array's
    /// chunks as whole objects (a missing one reads as fill), clipped by a
    /// view at the ragged edge.
    #[tokio::test]
    async fn tiled_rows_decode_to_the_array_through_the_standard_codecs() {
        use datafusion_execution::object_store::DefaultObjectStoreRegistry;
        use sedona_raster::array::RasterStructArray;
        use sedona_raster::chunk_codec::{ChunkIo, ChunkLoadRequest, StandardCodecs, load};
        use sedona_raster::fetch_limits::FetchLimits;
        use sedona_raster::traits::RasterRef;
        use zarrs::array::ArraySubset;
        use zarrs::group::GroupBuilder;

        let tmp = TempDir::new().unwrap();
        let store_path = tmp.path().join("g.zarr");
        let store = Arc::new(FilesystemStore::new(&store_path).unwrap());
        GroupBuilder::new()
            .build(store.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();
        // 4 x 6, fill 99. Sharded: 4 x 4 shards of 2 x 2 inner chunks (inner
        // grid 2 x 3). Plain: 3 x 4 chunks (grid 2 x 2, ragged edges).
        let sharded = ArrayBuilder::new(vec![4u64, 6], vec![4u64, 4], data_type::uint8(), 99u8)
            .dimension_names(Some(["y", "x"]))
            .subchunk_shape(vec![2u64, 2])
            .build(store.clone(), "/sharded")
            .unwrap();
        sharded.store_metadata().unwrap();
        // Sharded with gzip over the whole shard: rows are whole 4 x 4
        // shards (grid 1 x 2).
        let wrapped = ArrayBuilder::new(vec![4u64, 6], vec![4u64, 4], data_type::uint8(), 99u8)
            .dimension_names(Some(["y", "x"]))
            .array_to_bytes_codec(
                zarrs::array::codec::ShardingCodecBuilder::new(
                    vec![std::num::NonZeroU64::new(2).unwrap(); 2],
                    &data_type::uint8(),
                )
                .build_arc(),
            )
            .bytes_to_bytes_codecs(vec![Arc::new(
                zarrs::array::codec::GzipCodec::new(5).unwrap(),
            )])
            .build(store.clone(), "/wrapped")
            .unwrap();
        wrapped.store_metadata().unwrap();
        let plain = ArrayBuilder::new(vec![4u64, 6], vec![3u64, 4], data_type::uint8(), 99u8)
            .dimension_names(Some(["y", "x"]))
            .build(store.clone(), "/plain")
            .unwrap();
        plain.store_metadata().unwrap();
        // Write rows 0..2, columns 0..4 only: in the sharded array that is
        // inner chunks (0,0) and (0,1) of shard (0,0), so inner chunks
        // (1,0) and (1,1) are left out of it and shard (0,1) is never
        // written; in the plain array, chunks (0,1), (1,0), (1,1) are never
        // written.
        let written: Vec<u8> = (0..8).collect();
        let region = ArraySubset::new_with_ranges(&[0..2, 0..4]);
        sharded
            .store_array_subset(&region, written.clone())
            .unwrap();
        wrapped
            .store_array_subset(&region, written.clone())
            .unwrap();
        plain.store_array_subset(&region, written).unwrap();
        let expected = |y: usize, x: usize| {
            if y < 2 && x < 4 {
                (y * 4 + x) as u8
            } else {
                99
            }
        };

        let uri = format!("file://{}", store_path.display());
        let io = ChunkIo::new(
            Arc::new(DefaultObjectStoreRegistry::new()),
            FetchLimits::default(),
        );
        for (name, chunk_shape, sharded) in [
            ("sharded", [2usize, 2], true),
            ("wrapped", [4, 4], false),
            ("plain", [3, 4], false),
        ] {
            let storage = open_storage_from_uri(&uri, object_store_for_uri(&uri).unwrap()).unwrap();
            let reader =
                ZarrChunkReader::try_new(storage, &uri, Some(&[name.to_string()]), 64, true)
                    .await
                    .unwrap();
            let grid = reader.array_infos[0].chunk_grid_shape.clone();
            let batches: Vec<_> = reader.map(|batch| batch.unwrap()).collect();
            let column = batches[0].column(0).as_any().downcast_ref().unwrap();
            let rasters = RasterStructArray::try_new(column).unwrap();
            assert_eq!(rasters.len() as u64, grid.iter().product::<u64>(), "{name}");
            let mut left_out = 0;
            for row in 0..rasters.len() {
                let (cy, cx) = (row / grid[1] as usize, row % grid[1] as usize);
                let raster = rasters.get(row).unwrap();
                let band = raster.band(0).unwrap();
                assert_eq!(band.fill_value(), Some([99u8].as_slice()));
                let codecs = band.codecs().unwrap();
                assert_eq!(
                    codecs.contains("sharding_indexed"),
                    name == "wrapped",
                    "{name}: {codecs}"
                );
                let decoded = match band.chunk() {
                    None => {
                        assert!(sharded, "{name}: only a shard leaves chunks out");
                        left_out += 1;
                        vec![99u8; chunk_shape[0] * chunk_shape[1]]
                    }
                    Some(chunk) => {
                        assert_eq!(chunk.size.is_some(), sharded, "{name}");
                        let dims = band.dim_names();
                        let request = ChunkLoadRequest {
                            chunk,
                            codecs: band.codecs().unwrap(),
                            dim_names: &dims,
                            source_shape: band.raw_source_shape(),
                            view: band.view(),
                            data_type: band.data_type(),
                            fill_value: band.fill_value(),
                        };
                        load(&io, &[(&StandardCodecs, &request)]).await.unwrap()[0]
                            .bytes
                            .to_vec()
                    }
                };
                // The decoded chunk is the full chunk shape; the view keeps
                // its in-bounds part.
                assert_eq!(band.raw_source_shape(), chunk_shape.map(|n| n as i64));
                let visible = band.view().visible_shape();
                for y in 0..visible[0] as usize {
                    for x in 0..visible[1] as usize {
                        let (gy, gx) = (cy * chunk_shape[0] + y, cx * chunk_shape[1] + x);
                        assert_eq!(
                            decoded[y * chunk_shape[1] + x],
                            expected(gy, gx),
                            "{name} chunk ({cy},{cx}) pixel ({y},{x})"
                        );
                    }
                }
            }
            // Inner chunks (1,0), (1,1) of shard (0,0) and (0,2), (1,2) of
            // the unwritten shard (0,1).
            assert_eq!(left_out, if sharded { 4 } else { 0 }, "{name}");
        }
    }

    #[test]
    fn encode_key_path_round_trips_through_a_uri() {
        let key = "a%41 b#c?/é/c/0/1";
        let encoded = encode_key_path(key);
        assert_eq!(encoded, "a%2541%20b%23c%3F/%C3%A9/c/0/1");
        let url = url::Url::parse(&format!("s3://bucket/g.zarr/{encoded}")).unwrap();
        assert_eq!(url.query(), None);
        assert_eq!(url.fragment(), None);
        let path = object_store::path::Path::from_url_path(url.path()).unwrap();
        assert_eq!(path.as_ref(), format!("g.zarr/{key}"));
    }

    #[test]
    fn advance_chunk_indices_walks_row_major() {
        // 2×3 grid; outer axis varies slowest.
        let shape = vec![2u64, 3u64];
        let mut idx = vec![0u64, 0u64];
        let mut visited = vec![idx.clone()];
        while advance_chunk_indices(&mut idx, &shape) {
            visited.push(idx.clone());
        }
        // Expected row-major traversal of a 2×3 grid (last axis fastest):
        //   (0,0) (0,1) (0,2) (1,0) (1,1) (1,2)
        let expected = vec![
            vec![0, 0],
            vec![0, 1],
            vec![0, 2],
            vec![1, 0],
            vec![1, 1],
            vec![1, 2],
        ];
        assert_eq!(visited, expected);
    }

    #[test]
    fn advance_chunk_indices_signals_exhaustion_via_wraparound() {
        // After the last position (1,2) the next advance must return false
        // and reset back to all-zero.
        let shape = vec![2u64, 3u64];
        let mut idx = vec![1u64, 2u64];
        assert!(!advance_chunk_indices(&mut idx, &shape));
        assert_eq!(idx, vec![0, 0]);
    }

    #[test]
    fn advance_chunk_indices_single_position_grid_exits_immediately() {
        let shape = vec![1u64];
        let mut idx = vec![0u64];
        assert!(!advance_chunk_indices(&mut idx, &shape));
    }

    #[test]
    fn compute_row_transform_translates_to_chunk_origin_no_skew() {
        // 2-D y,x array with chunk [2, 2] and group origin (10, 20).
        // Chunk (1, 2) in row-major should map to origin (10 + 2*2, 20 + 2*1*(-1))
        // for transform [10, 1, 0, 20, 0, -1]: x_off = 4, y_off = 2.
        let group_t = [10.0, 1.0, 0.0, 20.0, 0.0, -1.0];
        let chunk_shape = vec![2u64, 2u64];
        let chunk_idx = vec![1u64, 2u64];
        let t = compute_row_transform(&group_t, &chunk_idx, &chunk_shape, &[0, 1]);
        // y_axis=0, x_axis=1 → x_off=2*2=4, y_off=1*2=2
        assert_eq!(t[0], 10.0 + 4.0); // origin_x
        assert_eq!(t[3], 20.0 - 2.0); // origin_y after y_off=2 with sy=-1
        // Scale/skew carry through unchanged.
        assert_eq!(t[1], 1.0);
        assert_eq!(t[2], 0.0);
        assert_eq!(t[4], 0.0);
        assert_eq!(t[5], -1.0);
    }

    #[test]
    fn resolve_spatial_dim_indices_default_yx() {
        let names = vec!["time".into(), "y".into(), "x".into()];
        let idx = resolve_spatial_dim_indices(&names, None).unwrap();
        assert_eq!(idx, vec![1, 2]);
    }

    #[test]
    fn raster_spatial_metadata_is_x_first_for_nonsquare_chunk() {
        // Band is C-order [time, lat, lon] with a deliberately non-square
        // chunk: lat=2 (height), lon=3 (width). resolve_spatial_dim_indices
        // returns [lat_idx, lon_idx] = [1, 2] (y-first, file order).
        let dim_names = vec!["time".to_string(), "lat".to_string(), "lon".to_string()];
        let chunk_shape = vec![1u64, 2, 3];
        let (dims, shape) = raster_spatial_metadata(&dim_names, &chunk_shape, &[1, 2]);
        // Raster-level descriptor must be X-first so width()=shape[0]=lon=3
        // and height()=shape[1]=lat=2 (not the band's C-order [lat, lon]).
        assert_eq!(dims, vec!["lon".to_string(), "lat".to_string()]);
        assert_eq!(shape, vec![3, 2]);
    }

    #[test]
    fn resolve_spatial_dim_indices_default_latlon() {
        let names = vec!["time".into(), "lat".into(), "lon".into()];
        let idx = resolve_spatial_dim_indices(&names, None).unwrap();
        assert_eq!(idx, vec![1, 2]);
    }

    #[test]
    fn resolve_spatial_dim_indices_default_latitude_longitude() {
        let names = vec!["latitude".into(), "longitude".into()];
        let idx = resolve_spatial_dim_indices(&names, None).unwrap();
        assert_eq!(idx, vec![0, 1]);
    }

    #[test]
    fn resolve_spatial_dim_indices_default_rejects_wrong_order() {
        let names = vec!["x".into(), "y".into()];
        let err = resolve_spatial_dim_indices(&names, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("[\"y\", \"x\"]"), "{err}");
    }

    #[test]
    fn resolve_spatial_dim_indices_explicit_lookup() {
        let names = vec!["lat".into(), "lon".into(), "time".into()];
        let spatial = vec!["lat".to_string(), "lon".to_string()];
        let idx = resolve_spatial_dim_indices(&names, Some(&spatial)).unwrap();
        assert_eq!(idx, vec![0, 1]);
    }

    fn attrs(json: serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
        json.as_object().unwrap().clone()
    }

    #[test]
    fn cf_crs_candidate_names_prioritizes_grid_mapping_then_coordinates() {
        // grid_mapping target wins, coordinates tokens follow (real coord
        // vars like `time` get tried too — harmless, they carry no CRS), and
        // the conventional names are appended last.
        let a = attrs(serde_json::json!({
            "grid_mapping": "crs",
            "coordinates": "spatial_ref time"
        }));
        let got = cf_crs_candidate_names(std::iter::once(&a));
        assert_eq!(got, vec!["crs", "spatial_ref", "time"]);
    }

    #[test]
    fn cf_crs_candidate_names_falls_back_to_conventional() {
        // No grid_mapping / coordinates anywhere: try the conventional names.
        let a = attrs(serde_json::json!({"units": "K"}));
        let got = cf_crs_candidate_names(std::iter::once(&a));
        assert_eq!(got, vec!["spatial_ref", "crs"]);
    }

    #[test]
    fn cf_crs_candidate_names_strips_extended_grid_mapping_colon() {
        // CF 1.7+ extended form: the colon-suffixed token is the grid-mapping
        // variable; the rest are the coordinates it applies to.
        let a = attrs(serde_json::json!({"grid_mapping": "crs: lon lat"}));
        let got = cf_crs_candidate_names(std::iter::once(&a));
        // `crs` (colon stripped) first, then the coord tokens, then the
        // conventional `spatial_ref` (`crs` already present, deduped).
        assert_eq!(got, vec!["crs", "lon", "lat", "spatial_ref"]);
    }

    #[test]
    fn cf_crs_candidate_names_dedupes_across_arrays() {
        let a = attrs(serde_json::json!({"coordinates": "spatial_ref time"}));
        let b = attrs(serde_json::json!({"coordinates": "spatial_ref lat lon"}));
        let got = cf_crs_candidate_names([&a, &b].into_iter());
        assert_eq!(got, vec!["spatial_ref", "time", "lat", "lon", "crs"]);
    }

    #[test]
    fn resolve_spatial_dim_indices_explicit_missing_errors() {
        let names = vec!["a".into(), "b".into()];
        let spatial = vec!["nope".to_string()];
        let err = resolve_spatial_dim_indices(&names, Some(&spatial))
            .unwrap_err()
            .to_string();
        assert!(err.contains("nope"), "{err}");
    }
}
