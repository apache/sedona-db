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

//! View-aware Zarr v3 chunk decoding with zero-copy fast paths and `zarrs`
//! fallback.
//!
//! [`crate::chunk::decode_chunk`] always decodes through `zarrs` into a fresh
//! contiguous buffer. Many common Zarr v3 codec chains do not need a pixel
//! copy at all:
//!
//! - A native (little-endian) `bytes` codec (or any `bytes` configuration for
//!   1-byte data types) is already the band's pixel buffer and can be returned
//!   zero-copy over the caller's [`Buffer`].
//! - Leading `transpose` codecs can be represented as an axis permutation in
//!   [`ViewEntries`] over the stored shape rather than moving pixel bytes —
//!   both for uncompressed chunks (`transpose` + `bytes`, zero-copy) and for
//!   compressed / checksummed / big-endian / sharded chunks (`transpose` +
//!   `bytes` + `gzip`/`zstd`/`numcodecs.zlib`/`blosc`/`crc32c`, eliminating
//!   the transpose data move while `zarrs` handles the remaining codecs).
//!
//! [`CodecPipeline`] compiles a Zarr v3 codec list once for a given chunk
//! shape and data type, selects the fastest valid strategy, and falls back to
//! `zarrs` for anything outside the fast paths.

use std::num::NonZeroU64;

use arrow_buffer::Buffer;
use sedona_schema::raster::BandDataType;
use serde_json::Value;
use zarrs::array::{ArrayToBytesCodecTraits, CodecChain, CodecOptions, FillValue};
use zarrs::metadata::v3::MetadataV3;

use crate::array::check_view_buffer_bounds;
use crate::chunk::zarr_data_type;
use crate::error::RasterError;
use crate::raster_loader::RasterLoadResult;
use crate::traits::NdBuffer;
use crate::view_entries::{ViewEntries, ViewEntry};

/// Execution strategy selected by [`CodecPipeline::compile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeStrategy {
    /// Zero-copy fast path: returns the input [`Buffer`] directly (no pixel
    /// copy or allocation), with any leading `transpose` codecs expressed in
    /// [`DecodedChunk::view`].
    ZeroCopyView,
    /// Delegates the non-transpose remainder of the chain (compression,
    /// checksum, sharding, big-endian `bytes`, etc.) to `zarrs`, with any
    /// leading `transpose` codecs still folded into [`DecodedChunk::view`].
    ZarrsFallback,
}

/// Result of decoding a chunk through [`CodecPipeline`] or
/// [`decode_chunk_view`].
///
/// Holds the backing `bytes` buffer together with the natural C-order
/// `source_shape` of `bytes` and the [`ViewEntries`] that maps the requested
/// logical shape onto `source_shape`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedChunk {
    /// Decoded pixel bytes in C-order over `source_shape` (little-endian).
    /// When [`DecodeStrategy::ZeroCopyView`] is used, this is the caller's
    /// input [`Buffer`] returned without copying pixel data.
    pub bytes: Buffer,
    /// Natural C-order extent of `bytes`. Equals the requested logical shape
    /// when no `transpose` was folded into `view`; otherwise the permuted
    /// stored shape.
    pub source_shape: Vec<i64>,
    /// View mapping the requested logical shape onto `source_shape`.
    pub view: ViewEntries,
    /// Pixel element data type.
    pub data_type: BandDataType,
}

impl DecodedChunk {
    /// Logical (visible) shape exposed by this decoded chunk.
    pub fn logical_shape(&self) -> Vec<i64> {
        self.view.visible_shape()
    }

    /// Borrow the decoded chunk as a stride-aware [`NdBuffer`] without copying
    /// pixel data.
    pub fn nd_buffer(&self) -> Result<NdBuffer<'_>, RasterError> {
        build_nd_buffer(
            self.bytes.as_slice(),
            &self.source_shape,
            &self.view,
            self.data_type,
        )
    }

    /// Convert this decoded chunk into a [`RasterLoadResult`], optionally
    /// composing a caller-supplied `requested_view` (over the logical shape)
    /// onto this chunk's view.
    pub fn into_load_result(
        self,
        requested_view: Option<&ViewEntries>,
    ) -> Result<RasterLoadResult, RasterError> {
        let view = match requested_view {
            Some(req) => {
                let composed = self.view.compose(req)?;
                composed.validate(&self.source_shape)?;
                composed
            }
            None => self.view,
        };
        Ok(RasterLoadResult {
            bytes: self.bytes,
            source_shape: self.source_shape,
            view,
        })
    }

    /// Materialize the visible logical pixels in C-order into caller-provided
    /// `out` scratch space, reusing `out`'s existing capacity across calls.
    pub fn materialize_into(&self, out: &mut Vec<u8>) -> Result<(), RasterError> {
        let nd = self.nd_buffer()?;
        materialize_nd_buffer_into(&nd, out)
    }
}

/// View-aware Zarr v3 chunk decoder compiled for a fixed `(codecs, shape,
/// data_type)`.
#[derive(Debug)]
pub struct CodecPipeline {
    codecs_json: String,
    stored_shape: Vec<i64>,
    stored_shape_nz: Vec<NonZeroU64>,
    transpose_view: ViewEntries,
    data_type: BandDataType,
    expected_byte_len: usize,
    backend: PipelineBackend,
}

#[derive(Debug)]
enum PipelineBackend {
    ZeroCopyBytes,
    ByteSwapBytes,
    Zarrs(CodecChain),
}

impl CodecPipeline {
    /// Compile a Zarr v3 `codecs` JSON string for chunks of logical `shape`
    /// and element `data_type`.
    ///
    /// Leading valid `transpose` codecs are folded into a strided
    /// [`ViewEntries`] over the stored shape. If the remaining chain is a
    /// single native-endian `bytes` codec (or any `bytes` configuration for
    /// 1-byte data types), [`DecodeStrategy::ZeroCopyView`] is selected;
    /// otherwise the remaining chain is compiled once with `zarrs`.
    pub fn compile(
        codecs: &str,
        shape: &[i64],
        data_type: BandDataType,
    ) -> Result<Self, RasterError> {
        let invalid = RasterError::Invalid;

        // Zarr decodes to native order; every Sedona band buffer is
        // little-endian.
        if cfg!(target_endian = "big") {
            return Err(invalid(
                "decoding chunks needs a little-endian host".to_string(),
            ));
        }

        let logical_shape_nz = validate_shape(shape)?;
        let element_size = data_type.byte_size();
        let total_bytes = logical_shape_nz
            .iter()
            .try_fold(element_size as u64, |acc, d| acc.checked_mul(d.get()))
            .filter(|&bytes| bytes <= isize::MAX as u64)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| invalid(format!("chunk shape {shape:?} is too large to decode")))?;

        let metadata: Vec<MetadataV3> = serde_json::from_str(codecs)
            .map_err(|e| invalid(format!("invalid codecs JSON '{codecs}': {e}")))?;

        let ndim = shape.len();
        let mut combined_order: Vec<usize> = (0..ndim).collect();
        let mut peeled = 0usize;

        for entry in &metadata {
            match parse_leading_transpose(entry, ndim)? {
                TransposeMatch::Valid(order) => {
                    combined_order = order.iter().map(|&idx| combined_order[idx]).collect();
                    peeled += 1;
                }
                TransposeMatch::NotFastPath => break,
            }
        }

        let stored_shape: Vec<i64> = combined_order.iter().map(|&axis| shape[axis]).collect();
        let stored_shape_nz: Vec<NonZeroU64> = combined_order
            .iter()
            .map(|&axis| logical_shape_nz[axis])
            .collect();

        // Build the inverse permutation view mapping logical axes onto stored
        // axes: stored axis `m` holds logical axis `combined_order[m]`, so
        // logical axis `k` reads from `source_axis = inv[k]`.
        let mut inv = vec![0usize; ndim];
        for (stored_axis, &logical_axis) in combined_order.iter().enumerate() {
            inv[logical_axis] = stored_axis;
        }
        let transpose_view = ViewEntries::try_new(
            (0..ndim)
                .map(|logical_axis| ViewEntry {
                    source_axis: inv[logical_axis] as i64,
                    start: 0,
                    step: 1,
                    steps: shape[logical_axis],
                })
                .collect(),
            &stored_shape,
        )?;

        let remaining = &metadata[peeled..];
        let backend = if remaining.len() == 1 && is_zero_copy_bytes(&remaining[0], data_type) {
            PipelineBackend::ZeroCopyBytes
        } else if remaining.len() == 1 && is_byte_swap_bytes(&remaining[0], data_type) {
            PipelineBackend::ByteSwapBytes
        } else {
            let chain = CodecChain::from_metadata(remaining)
                .map_err(|e| invalid(format!("cannot decode codecs '{codecs}': {e}")))?;
            PipelineBackend::Zarrs(chain)
        };

        Ok(Self {
            codecs_json: codecs.to_string(),
            stored_shape,
            stored_shape_nz,
            transpose_view,
            data_type,
            expected_byte_len: total_bytes,
            backend,
        })
    }

    /// Strategy selected for this pipeline.
    pub fn strategy(&self) -> DecodeStrategy {
        match self.backend {
            PipelineBackend::ZeroCopyBytes => DecodeStrategy::ZeroCopyView,
            PipelineBackend::ByteSwapBytes | PipelineBackend::Zarrs(_) => {
                DecodeStrategy::ZarrsFallback
            }
        }
    }

    /// True iff one or more non-identity `transpose` codecs were folded into
    /// the returned view.
    pub fn has_folded_transpose(&self) -> bool {
        !self.transpose_view.is_identity(&self.stored_shape)
    }

    /// Natural C-order shape of the decoded backing buffer (equals the logical
    /// shape unless a non-identity `transpose` was folded).
    pub fn stored_shape(&self) -> &[i64] {
        &self.stored_shape
    }

    /// View mapping the logical chunk shape onto [`Self::stored_shape`].
    pub fn view(&self) -> &ViewEntries {
        &self.transpose_view
    }

    /// Decode an owned [`Buffer`] into a [`DecodedChunk`].
    ///
    /// When [`Self::strategy`] is [`DecodeStrategy::ZeroCopyView`], `bytes` is
    /// validated and returned directly with no pixel copy or allocation.
    pub fn decode(
        &self,
        bytes: Buffer,
        fill_value: Option<&[u8]>,
    ) -> Result<DecodedChunk, RasterError> {
        let validated_fill = validate_fill_value(fill_value, self.data_type)?;
        let decoded_bytes = match &self.backend {
            PipelineBackend::ZeroCopyBytes => {
                self.check_input_len(bytes.len())?;
                bytes
            }
            PipelineBackend::ByteSwapBytes => {
                self.check_input_len(bytes.len())?;
                let mut out = Vec::with_capacity(self.expected_byte_len);
                byte_swap_into(bytes.as_slice(), self.data_type.byte_size(), &mut out);
                Buffer::from_vec(out)
            }
            PipelineBackend::Zarrs(chain) => {
                let decoded = self.decode_with_zarrs(chain, bytes.as_slice(), validated_fill)?;
                Buffer::from_vec(decoded)
            }
        };

        Ok(DecodedChunk {
            bytes: decoded_bytes,
            source_shape: self.stored_shape.clone(),
            view: self.transpose_view.clone(),
            data_type: self.data_type,
        })
    }

    /// Decode a borrowed byte slice into an [`NdBuffer`], avoiding any copy on
    /// the zero-copy fast path and writing into caller-owned `scratch` space
    /// without double-copying on fallback paths.
    ///
    /// Note: for `zarrs` fallback chains (`gzip`, `zstd`, `blosc`, `crc32c`,
    /// `sharding_indexed`), `zarrs 0.23`'s `CodecChain::decode_into` requires
    /// `unsafe_cell_slice::UnsafeCellSlice` (not re-exported by `zarrs`), so
    /// this moves `zarrs`'s decoded `Vec<u8>` directly into `*scratch` (zero
    /// extra copy) rather than copying into `scratch` a second time. For
    /// big-endian `bytes` chains, byte-swapping writes directly into
    /// `scratch`'s existing capacity with zero intermediate allocation.
    pub fn decode_into_scratch<'a>(
        &self,
        bytes: &'a [u8],
        fill_value: Option<&[u8]>,
        scratch: &'a mut Vec<u8>,
    ) -> Result<NdBuffer<'a>, RasterError> {
        let validated_fill = validate_fill_value(fill_value, self.data_type)?;
        let backing: &'a [u8] = match &self.backend {
            PipelineBackend::ZeroCopyBytes => {
                self.check_input_len(bytes.len())?;
                bytes
            }
            PipelineBackend::ByteSwapBytes => {
                self.check_input_len(bytes.len())?;
                byte_swap_into(bytes, self.data_type.byte_size(), scratch);
                scratch.as_slice()
            }
            PipelineBackend::Zarrs(chain) => {
                let decoded = self.decode_with_zarrs(chain, bytes, validated_fill)?;
                *scratch = decoded;
                scratch.as_slice()
            }
        };

        build_nd_buffer(
            backing,
            &self.stored_shape,
            &self.transpose_view,
            self.data_type,
        )
    }

    fn check_input_len(&self, actual_len: usize) -> Result<(), RasterError> {
        if actual_len != self.expected_byte_len {
            return Err(RasterError::Invalid(format!(
                "cannot decode chunk with codecs '{}': expected {} bytes for shape {:?} ({:?}), got {}",
                self.codecs_json,
                self.expected_byte_len,
                self.stored_shape,
                self.data_type,
                actual_len
            )));
        }
        Ok(())
    }

    fn decode_with_zarrs(
        &self,
        chain: &CodecChain,
        bytes: &[u8],
        fill_value: Vec<u8>,
    ) -> Result<Vec<u8>, RasterError> {
        let invalid = RasterError::Invalid;
        // One thread per decode: callers already decode many chunks at once
        // (one per partition), and zarrs' default fans a sharded decode out
        // across every CPU, oversubscribing them.
        let options = CodecOptions::default().with_concurrent_target(1);
        // zarrs panics on some corrupt input (a shard index entry whose offset
        // plus size overflows) instead of returning an error:
        // https://github.com/zarrs/zarrs/issues/559
        let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            chain.decode(
                bytes.into(),
                &self.stored_shape_nz,
                &zarr_data_type(self.data_type),
                &FillValue::new(fill_value),
                &options,
            )
        }))
        .map_err(|_| {
            invalid(format!(
                "decoding a chunk with codecs '{}' panicked; the chunk may be corrupt",
                self.codecs_json
            ))
        })?
        .map_err(|e| {
            invalid(format!(
                "cannot decode chunk with codecs '{}': {e}",
                self.codecs_json
            ))
        })?
        .into_fixed()
        .map_err(|e| {
            invalid(format!(
                "codecs '{}' decoded variable-length data: {e}",
                self.codecs_json
            ))
        })?;
        Ok(decoded.into_owned())
    }
}

/// Convenience wrapper for decoding a single chunk through [`CodecPipeline`].
///
/// For decoding multiple chunks that share the same `(codecs, shape,
/// data_type)`, compile a [`CodecPipeline`] once and call
/// [`CodecPipeline::decode`] or [`CodecPipeline::decode_into_scratch`].
pub fn decode_chunk_view(
    codecs: &str,
    bytes: Buffer,
    shape: &[i64],
    data_type: BandDataType,
    fill_value: Option<&[u8]>,
) -> Result<DecodedChunk, RasterError> {
    CodecPipeline::compile(codecs, shape, data_type)?.decode(bytes, fill_value)
}

enum TransposeMatch {
    Valid(Vec<usize>),
    NotFastPath,
}

fn parse_leading_transpose(meta: &MetadataV3, ndim: usize) -> Result<TransposeMatch, RasterError> {
    if meta.name() != "transpose" {
        return Ok(TransposeMatch::NotFastPath);
    }
    let Some(config) = meta.configuration() else {
        return Ok(TransposeMatch::NotFastPath);
    };
    if config.len() != 1 {
        return Ok(TransposeMatch::NotFastPath);
    }
    let Some(order_arr) = config.get("order").and_then(Value::as_array) else {
        return Ok(TransposeMatch::NotFastPath);
    };
    // Zarr v3 transpose requires a non-empty permutation; defer empty `order`
    // to zarrs so 0-D chunks error identically to `chunk::decode_chunk`.
    if order_arr.is_empty() {
        return Ok(TransposeMatch::NotFastPath);
    }

    let mut order = Vec::with_capacity(order_arr.len());
    for v in order_arr {
        let Some(axis_u64) = v.as_u64() else {
            return Ok(TransposeMatch::NotFastPath);
        };
        let Ok(axis) = usize::try_from(axis_u64) else {
            return Ok(TransposeMatch::NotFastPath);
        };
        order.push(axis);
    }

    // Validate permutation of 0..order.len() first. If it isn't even a valid
    // permutation of its own length, defer to zarrs to produce its error.
    let mut seen = vec![false; order.len()];
    for &axis in &order {
        if axis >= order.len() || seen[axis] {
            return Ok(TransposeMatch::NotFastPath);
        }
        seen[axis] = true;
    }

    // Valid permutation, but mismatched dimensionality against `shape`.
    if order.len() != ndim {
        return Err(RasterError::Invalid(format!(
            "transpose codec order length ({}) does not match chunk dimensionality ({ndim})",
            order.len()
        )));
    }

    Ok(TransposeMatch::Valid(order))
}

fn is_zero_copy_bytes(meta: &MetadataV3, data_type: BandDataType) -> bool {
    if meta.name() != "bytes" {
        return false;
    }
    let is_single_byte = data_type.byte_size() == 1;
    let Some(config) = meta.configuration() else {
        return is_single_byte;
    };
    if config.is_empty() {
        return is_single_byte;
    }
    if config.len() != 1 {
        return false;
    }
    match config.get("endian") {
        Some(Value::String(s)) if s == "little" => true,
        Some(Value::String(s)) if s == "big" => is_single_byte,
        Some(Value::Null) => is_single_byte,
        _ => false,
    }
}

fn is_byte_swap_bytes(meta: &MetadataV3, data_type: BandDataType) -> bool {
    if meta.name() != "bytes" || data_type.byte_size() <= 1 {
        return false;
    }
    let Some(config) = meta.configuration() else {
        return false;
    };
    if config.len() != 1 {
        return false;
    }
    matches!(config.get("endian"), Some(Value::String(s)) if s == "big")
}

fn byte_swap_into(src: &[u8], elem_size: usize, dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(src.len());
    for chunk in src.chunks_exact(elem_size) {
        for &b in chunk.iter().rev() {
            dst.push(b);
        }
    }
}

fn validate_shape(shape: &[i64]) -> Result<Vec<NonZeroU64>, RasterError> {
    shape
        .iter()
        .map(|&d| {
            u64::try_from(d)
                .ok()
                .and_then(NonZeroU64::new)
                .ok_or_else(|| {
                    RasterError::Invalid(format!("chunk shape {shape:?} must be positive"))
                })
        })
        .collect()
}

fn validate_fill_value(
    fill_value: Option<&[u8]>,
    data_type: BandDataType,
) -> Result<Vec<u8>, RasterError> {
    let element_size = data_type.byte_size();
    match fill_value {
        None => Ok(vec![0u8; element_size]),
        Some(fill) if fill.len() == element_size => Ok(fill.to_vec()),
        Some(fill) => Err(RasterError::Invalid(format!(
            "fill value is {} bytes, but one {data_type:?} element is {element_size}",
            fill.len()
        ))),
    }
}

fn build_nd_buffer<'a>(
    buffer: &'a [u8],
    source_shape: &[i64],
    view: &ViewEntries,
    data_type: BandDataType,
) -> Result<NdBuffer<'a>, RasterError> {
    view.validate(source_shape)?;
    let elem_size = data_type.byte_size();

    if source_shape.is_empty() {
        if buffer.len() < elem_size {
            return Err(RasterError::Invalid(format!(
                "buffer of length {} is smaller than 0-D {data_type:?} element ({elem_size} bytes)",
                buffer.len()
            )));
        }
        return Ok(NdBuffer {
            buffer,
            shape: Vec::new(),
            strides: Vec::new(),
            offset: 0,
            data_type,
        });
    }

    let mut src_strides = vec![0i64; source_shape.len()];
    src_strides[source_shape.len() - 1] = elem_size as i64;
    for k in (0..source_shape.len() - 1).rev() {
        src_strides[k] = src_strides[k + 1]
            .checked_mul(source_shape[k + 1])
            .ok_or_else(|| {
                RasterError::Invalid("source-stride product overflows i64".to_string())
            })?;
    }

    let mut strides = vec![0i64; view.len()];
    let mut byte_offset = 0i64;
    for (k, v) in view.iter().enumerate() {
        let src_stride = src_strides[v.source_axis as usize];
        strides[k] = v.step.checked_mul(src_stride).ok_or_else(|| {
            RasterError::Invalid("view step * source-stride overflows i64".to_string())
        })?;
        let start_off = v.start.checked_mul(src_stride).ok_or_else(|| {
            RasterError::Invalid("view start * source-stride overflows i64".to_string())
        })?;
        byte_offset = byte_offset.checked_add(start_off).ok_or_else(|| {
            RasterError::Invalid("view byte offset accumulation overflows i64".to_string())
        })?;
    }

    if byte_offset < 0 {
        return Err(RasterError::Invalid(
            "composed view byte offset is negative".to_string(),
        ));
    }

    let visible_shape = view.visible_shape();
    check_view_buffer_bounds(
        buffer.len(),
        &visible_shape,
        &strides,
        byte_offset,
        elem_size,
    )?;

    Ok(NdBuffer {
        buffer,
        shape: visible_shape,
        strides,
        offset: byte_offset as u64,
        data_type,
    })
}

fn materialize_nd_buffer_into(nd: &NdBuffer<'_>, out: &mut Vec<u8>) -> Result<(), RasterError> {
    out.clear();
    if nd.is_contiguous() {
        let slice = nd.as_contiguous()?;
        out.extend_from_slice(slice);
        return Ok(());
    }

    let elem_size = nd.data_type.byte_size();
    let total_elems = nd
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|du| acc.checked_mul(du))
        })
        .ok_or_else(|| RasterError::Invalid("view shape overflows usize".to_string()))?;
    let total_bytes = total_elems.checked_mul(elem_size).ok_or_else(|| {
        RasterError::Invalid("materialized byte size overflows usize".to_string())
    })?;

    out.reserve(total_bytes);
    if total_elems == 0 {
        return Ok(());
    }

    let ndim = nd.shape.len();
    let mut coords = vec![0i64; ndim];
    let last = ndim - 1;
    let inner_len = nd.shape[last] as usize;
    let inner_stride = nd.strides[last];
    let inner_contiguous = inner_stride == elem_size as i64;

    loop {
        let mut row_off = nd.offset as i64;
        for axis in 0..last {
            row_off += coords[axis] * nd.strides[axis];
        }

        if inner_contiguous {
            let start = row_off as usize;
            let end = start + inner_len * elem_size;
            out.extend_from_slice(&nd.buffer[start..end]);
        } else {
            let mut pos = row_off;
            for _ in 0..inner_len {
                let start = pos as usize;
                out.extend_from_slice(&nd.buffer[start..start + elem_size]);
                pos += inner_stride;
            }
        }

        if last == 0 {
            break;
        }
        let mut axis = last - 1;
        loop {
            coords[axis] += 1;
            if coords[axis] < nd.shape[axis] {
                break;
            }
            coords[axis] = 0;
            if axis == 0 {
                return Ok(());
            }
            axis -= 1;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::decode_chunk;

    fn encode(codecs: &str, values: &[u8], shape: &[u64], data_type: BandDataType) -> Vec<u8> {
        let metadata: Vec<MetadataV3> = serde_json::from_str(codecs).unwrap();
        let shape: Vec<NonZeroU64> = shape.iter().map(|&d| NonZeroU64::new(d).unwrap()).collect();
        CodecChain::from_metadata(&metadata)
            .unwrap()
            .encode(
                values.to_vec().into(),
                &shape,
                &zarr_data_type(data_type),
                &FillValue::new(vec![0u8; data_type.byte_size()]),
                &CodecOptions::default(),
            )
            .unwrap()
            .into_owned()
    }

    fn make_pattern_bytes(num_elems: usize, dt: BandDataType) -> Vec<u8> {
        let mut out = Vec::with_capacity(num_elems * dt.byte_size());
        for i in 0..num_elems {
            match dt {
                BandDataType::UInt8 => out.push((i as u8).wrapping_mul(7).wrapping_add(3)),
                BandDataType::Int8 => out.push(((i as i8).wrapping_mul(5)) as u8),
                BandDataType::UInt16 => out.extend_from_slice(&((i as u16) * 13 + 1).to_le_bytes()),
                BandDataType::Int16 => {
                    out.extend_from_slice(&(((i as i16) * 17) - 500).to_le_bytes())
                }
                BandDataType::UInt32 => {
                    out.extend_from_slice(&((i as u32) * 101 + 7).to_le_bytes())
                }
                BandDataType::Int32 => {
                    out.extend_from_slice(&(((i as i32) * 103) - 10_000).to_le_bytes())
                }
                BandDataType::UInt64 => {
                    out.extend_from_slice(&((i as u64) * 1009 + 11).to_le_bytes())
                }
                BandDataType::Int64 => {
                    out.extend_from_slice(&(((i as i64) * 1013) - 1_000_000).to_le_bytes())
                }
                BandDataType::Float32 => {
                    out.extend_from_slice(&((i as f32) * 0.25 - 10.5).to_le_bytes())
                }
                BandDataType::Float64 => {
                    out.extend_from_slice(&((i as f64) * 0.125 - 100.75).to_le_bytes())
                }
            }
        }
        out
    }

    #[test]
    fn zero_copy_bytes_reuses_input_buffer_without_copy() {
        let codecs = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let raw = make_pattern_bytes(12, BandDataType::UInt16);
        let input = Buffer::from_vec(raw.clone());
        let input_ptr = input.as_ptr();

        let pipeline = CodecPipeline::compile(codecs, &[3, 4], BandDataType::UInt16).unwrap();
        assert_eq!(pipeline.strategy(), DecodeStrategy::ZeroCopyView);
        assert!(!pipeline.has_folded_transpose());

        let decoded = pipeline.decode(input, None).unwrap();
        // Exact same backing allocation pointer — zero pixel copy.
        assert_eq!(decoded.bytes.as_ptr(), input_ptr);
        assert_eq!(decoded.source_shape, vec![3, 4]);
        assert!(decoded.view.is_identity(&[3, 4]));
        assert_eq!(
            decoded.nd_buffer().unwrap().as_contiguous().unwrap(),
            raw.as_slice()
        );

        // Compare against zarrs reference.
        let reference = decode_chunk(codecs, &raw, &[3, 4], BandDataType::UInt16, None).unwrap();
        assert_eq!(decoded.bytes.as_slice(), reference.as_slice());
    }

    #[test]
    fn zero_copy_single_byte_accepts_bare_empty_little_and_big_bytes() {
        let raw = make_pattern_bytes(12, BandDataType::UInt8);
        for codecs in [
            r#"["bytes"]"#,
            r#"[{"name":"bytes"}]"#,
            r#"[{"name":"bytes","configuration":{}}]"#,
            r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#,
            r#"[{"name":"bytes","configuration":{"endian":"big"}}]"#,
        ] {
            let input = Buffer::from_vec(raw.clone());
            let ptr = input.as_ptr();
            let pipeline = CodecPipeline::compile(codecs, &[3, 4], BandDataType::UInt8).unwrap();
            assert_eq!(
                pipeline.strategy(),
                DecodeStrategy::ZeroCopyView,
                "{codecs}"
            );
            let decoded = pipeline.decode(input, None).unwrap();
            assert_eq!(decoded.bytes.as_ptr(), ptr, "{codecs}");
            assert_eq!(decoded.bytes.as_slice(), raw.as_slice(), "{codecs}");
        }
    }

    #[test]
    fn zero_copy_sliced_input_buffer_preserves_slice_offset() {
        let codecs = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let mut backing = vec![0xAAu8; 8];
        let payload = make_pattern_bytes(6, BandDataType::Float32);
        backing.extend_from_slice(&payload);
        backing.extend_from_slice(&[0xBBu8; 4]);

        let full = Buffer::from_vec(backing);
        let sliced = full.slice_with_length(8, payload.len());
        let sliced_ptr = sliced.as_ptr();

        let decoded =
            decode_chunk_view(codecs, sliced, &[2, 3], BandDataType::Float32, None).unwrap();
        assert_eq!(decoded.bytes.as_ptr(), sliced_ptr);
        assert_eq!(decoded.bytes.as_slice(), payload.as_slice());
    }

    #[test]
    fn zero_copy_transpose_plus_bytes_returns_strided_view_without_copy() {
        // Interleaved RGB+NIR tile (C=4, H=5, W=6) stored as (H=5, W=6, C=4)
        // via transpose [1, 2, 0].
        let codecs = r#"[{"name":"transpose","configuration":{"order":[1,2,0]}},{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let shape_u64 = [4u64, 5, 6];
        let shape_i64 = [4i64, 5, 6];
        let logical = make_pattern_bytes(4 * 5 * 6, BandDataType::UInt16);
        let encoded = encode(codecs, &logical, &shape_u64, BandDataType::UInt16);

        let input = Buffer::from_vec(encoded.clone());
        let input_ptr = input.as_ptr();

        let pipeline = CodecPipeline::compile(codecs, &shape_i64, BandDataType::UInt16).unwrap();
        assert_eq!(pipeline.strategy(), DecodeStrategy::ZeroCopyView);
        assert!(pipeline.has_folded_transpose());
        assert_eq!(pipeline.stored_shape(), &[5, 6, 4]);

        let decoded = pipeline.decode(input, None).unwrap();
        // Zero-copy: backing buffer pointer is identical to the input Buffer!
        assert_eq!(decoded.bytes.as_ptr(), input_ptr);
        assert_eq!(decoded.logical_shape(), vec![4, 5, 6]);
        assert_eq!(decoded.source_shape, vec![5, 6, 4]);

        let nd = decoded.nd_buffer().unwrap();
        assert!(!nd.is_contiguous());
        assert!(nd.as_contiguous().is_err());
        // Byte strides for (H=5, W=6, C=4) of u16 (2 bytes):
        // stored strides: H -> 6*4*2=48, W -> 4*2=8, C -> 2.
        // logical (C, H, W) strides: [2, 48, 8].
        assert_eq!(nd.strides, vec![2, 48, 8]);
        assert_eq!(nd.offset, 0);

        // Materializing the view reproduces zarrs pixel-for-pixel.
        let mut materialized = Vec::new();
        decoded.materialize_into(&mut materialized).unwrap();
        let reference =
            decode_chunk(codecs, &encoded, &shape_i64, BandDataType::UInt16, None).unwrap();
        assert_eq!(materialized.as_slice(), reference.as_slice());
        assert_eq!(materialized.as_slice(), logical.as_slice());
    }

    #[test]
    fn transpose_with_compression_folds_transpose_into_view_and_matches_zarrs() {
        // The motivating case from #1700: interleaved RGB+NIR tile with DEFLATE
        // (and gzip / zstd / blosc / crc32c / big-endian bytes).
        let shape_u64 = [4u64, 8, 9];
        let shape_i64 = [4i64, 8, 9];
        let dtypes = [
            BandDataType::UInt8,
            BandDataType::UInt16,
            BandDataType::Int16,
            BandDataType::Float32,
            BandDataType::Float64,
        ];

        for dt in dtypes {
            let logical = make_pattern_bytes(4 * 8 * 9, dt);
            for codecs in [
                r#"[{"name":"transpose","configuration":{"order":[1,2,0]}},{"name":"bytes","configuration":{"endian":"little"}},{"name":"numcodecs.zlib","configuration":{"level":1}}]"#,
                r#"[{"name":"transpose","configuration":{"order":[1,2,0]}},{"name":"bytes","configuration":{"endian":"little"}},{"name":"gzip","configuration":{"level":1}}]"#,
                r#"[{"name":"transpose","configuration":{"order":[1,2,0]}},{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":1,"checksum":false}}]"#,
                r#"[{"name":"transpose","configuration":{"order":[1,2,0]}},{"name":"bytes","configuration":{"endian":"little"}},"crc32c"]"#,
                r#"[{"name":"transpose","configuration":{"order":[1,2,0]}},{"name":"bytes","configuration":{"endian":"big"}}]"#,
            ] {
                let encoded = encode(codecs, &logical, &shape_u64, dt);
                let pipeline = CodecPipeline::compile(codecs, &shape_i64, dt).unwrap();
                assert!(pipeline.has_folded_transpose(), "{dt:?} {codecs}");
                assert_eq!(pipeline.stored_shape(), &[8, 9, 4], "{dt:?} {codecs}");

                let decoded = pipeline
                    .decode(Buffer::from_vec(encoded.clone()), None)
                    .unwrap();
                let mut materialized = Vec::new();
                decoded.materialize_into(&mut materialized).unwrap();

                let reference = decode_chunk(codecs, &encoded, &shape_i64, dt, None).unwrap();
                assert_eq!(
                    materialized.as_slice(),
                    reference.as_slice(),
                    "mismatch for {dt:?} with {codecs}"
                );
                assert_eq!(materialized.as_slice(), logical.as_slice());
            }
        }
    }

    #[test]
    fn equivalence_across_all_dtypes_2d_and_3d_permutations() {
        let all_dtypes = [
            BandDataType::UInt8,
            BandDataType::Int8,
            BandDataType::UInt16,
            BandDataType::Int16,
            BandDataType::UInt32,
            BandDataType::Int32,
            BandDataType::UInt64,
            BandDataType::Int64,
            BandDataType::Float32,
            BandDataType::Float64,
        ];

        // 2D permutations
        for order in [[0, 1], [1, 0]] {
            let codecs = format!(
                r#"[{{"name":"transpose","configuration":{{"order":[{},{}]}}}},{{"name":"bytes","configuration":{{"endian":"little"}}}}]"#,
                order[0], order[1]
            );
            for dt in all_dtypes {
                let logical = make_pattern_bytes(3 * 5, dt);
                let encoded = encode(&codecs, &logical, &[3, 5], dt);
                let decoded = decode_chunk_view(
                    &codecs,
                    Buffer::from_vec(encoded.clone()),
                    &[3, 5],
                    dt,
                    None,
                )
                .unwrap();
                let mut mat = Vec::new();
                decoded.materialize_into(&mut mat).unwrap();
                let reference = decode_chunk(&codecs, &encoded, &[3, 5], dt, None).unwrap();
                assert_eq!(mat.as_slice(), reference.as_slice(), "2D {order:?} {dt:?}");
            }
        }

        // All 6 3D permutations
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let codecs = format!(
                r#"[{{"name":"transpose","configuration":{{"order":[{},{},{}]}}}},{{"name":"bytes","configuration":{{"endian":"little"}}}}]"#,
                order[0], order[1], order[2]
            );
            let logical = make_pattern_bytes(2 * 3 * 4, BandDataType::Float32);
            let encoded = encode(&codecs, &logical, &[2, 3, 4], BandDataType::Float32);
            let decoded = decode_chunk_view(
                &codecs,
                Buffer::from_vec(encoded.clone()),
                &[2, 3, 4],
                BandDataType::Float32,
                None,
            )
            .unwrap();
            let mut mat = Vec::new();
            decoded.materialize_into(&mut mat).unwrap();
            let reference =
                decode_chunk(&codecs, &encoded, &[2, 3, 4], BandDataType::Float32, None).unwrap();
            assert_eq!(mat.as_slice(), reference.as_slice(), "3D {order:?}");
        }
    }

    #[test]
    fn chained_transposes_compose_and_cancel_when_inverse() {
        let codecs = r#"[{"name":"transpose","configuration":{"order":[1,2,0]}},{"name":"transpose","configuration":{"order":[2,0,1]}},{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let logical = make_pattern_bytes(2 * 3 * 4, BandDataType::UInt16);
        let encoded = encode(codecs, &logical, &[2, 3, 4], BandDataType::UInt16);
        let input = Buffer::from_vec(encoded.clone());
        let ptr = input.as_ptr();

        let pipeline = CodecPipeline::compile(codecs, &[2, 3, 4], BandDataType::UInt16).unwrap();
        assert_eq!(pipeline.strategy(), DecodeStrategy::ZeroCopyView);
        // [1,2,0] followed by [2,0,1] cancels to identity!
        assert!(!pipeline.has_folded_transpose());
        assert_eq!(pipeline.stored_shape(), &[2, 3, 4]);

        let decoded = pipeline.decode(input, None).unwrap();
        assert_eq!(decoded.bytes.as_ptr(), ptr);
        assert_eq!(decoded.bytes.as_slice(), logical.as_slice());

        // Non-canceling chained transpose: [1, 2, 0] then [1, 0, 2] -> [2, 1, 0].
        let codecs2 = r#"[{"name":"transpose","configuration":{"order":[1,2,0]}},{"name":"transpose","configuration":{"order":[1,0,2]}},{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let encoded2 = encode(codecs2, &logical, &[2, 3, 4], BandDataType::UInt16);
        let decoded2 = decode_chunk_view(
            codecs2,
            Buffer::from_vec(encoded2.clone()),
            &[2, 3, 4],
            BandDataType::UInt16,
            None,
        )
        .unwrap();
        let mut mat = Vec::new();
        decoded2.materialize_into(&mut mat).unwrap();
        let reference =
            decode_chunk(codecs2, &encoded2, &[2, 3, 4], BandDataType::UInt16, None).unwrap();
        assert_eq!(mat.as_slice(), reference.as_slice());
    }

    #[test]
    fn fallback_chains_match_zarrs_including_blosc_and_sharding() {
        // Blosc
        let blosc = r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"blosc","configuration":{"cname":"lz4","clevel":5,"shuffle":"shuffle","typesize":2,"blocksize":0}}]"#;
        let logical_u16 = make_pattern_bytes(3 * 4, BandDataType::UInt16);
        let encoded_blosc = encode(blosc, &logical_u16, &[3, 4], BandDataType::UInt16);
        let pipe = CodecPipeline::compile(blosc, &[3, 4], BandDataType::UInt16).unwrap();
        assert_eq!(pipe.strategy(), DecodeStrategy::ZarrsFallback);
        let dec = pipe.decode(Buffer::from_vec(encoded_blosc), None).unwrap();
        assert_eq!(dec.bytes.as_slice(), logical_u16.as_slice());

        // Sharding with missing inner chunks filled by fill_value
        let sharded = r#"[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2],"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"],"index_location":"end"}}]"#;
        let encoded_shard = encode(sharded, &[0u8; 16], &[4, 4], BandDataType::UInt8);
        let dec_shard = decode_chunk_view(
            sharded,
            Buffer::from_vec(encoded_shard),
            &[4, 4],
            BandDataType::UInt8,
            Some(&[9]),
        )
        .unwrap();
        assert_eq!(dec_shard.bytes.as_slice(), &[9u8; 16]);

        // Non-square transpose + sharding_indexed: logical [4, 6] transposed
        // by [1, 0] -> stored [6, 4], which chunk_shape [3, 2] divides evenly
        // (would fail if stored_shape were wrongly kept as [4, 6]).
        let transposed_shard = r#"[{"name":"transpose","configuration":{"order":[1,0]}},{"name":"sharding_indexed","configuration":{"chunk_shape":[3,2],"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"],"index_location":"end"}}]"#;
        let logical_u8 = make_pattern_bytes(4 * 6, BandDataType::UInt8);
        let encoded_ts = encode(transposed_shard, &logical_u8, &[4, 6], BandDataType::UInt8);
        let pipe_ts =
            CodecPipeline::compile(transposed_shard, &[4, 6], BandDataType::UInt8).unwrap();
        assert!(pipe_ts.has_folded_transpose());
        assert_eq!(pipe_ts.stored_shape(), &[6, 4]);
        let dec_ts = pipe_ts
            .decode(Buffer::from_vec(encoded_ts.clone()), None)
            .unwrap();
        let mut mat = Vec::new();
        dec_ts.materialize_into(&mut mat).unwrap();
        let ref_ts = decode_chunk(
            transposed_shard,
            &encoded_ts,
            &[4, 6],
            BandDataType::UInt8,
            None,
        )
        .unwrap();
        assert_eq!(mat.as_slice(), ref_ts.as_slice());
    }

    #[test]
    fn decode_into_scratch_reuses_input_for_zero_copy_and_scratch_for_fallback() {
        // Zero-copy: borrows input slice directly, does not touch scratch.
        let bytes_codecs = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let raw = make_pattern_bytes(6, BandDataType::UInt16);
        let pipe = CodecPipeline::compile(bytes_codecs, &[2, 3], BandDataType::UInt16).unwrap();
        let mut scratch = Vec::new();
        {
            let nd = pipe.decode_into_scratch(&raw, None, &mut scratch).unwrap();
            assert_eq!(nd.buffer.as_ptr(), raw.as_ptr());
            assert_eq!(nd.as_contiguous().unwrap(), raw.as_slice());
        }
        assert!(scratch.is_empty());

        let raw2 = make_pattern_bytes(6, BandDataType::UInt16)
            .into_iter()
            .map(|b| b.wrapping_add(1))
            .collect::<Vec<_>>();

        // Big-endian transpose + bytes: writes directly into caller's scratch
        // buffer, reusing its allocation (ptr + capacity) across chunks.
        let be_codecs = r#"[{"name":"transpose","configuration":{"order":[1,0]}},{"name":"bytes","configuration":{"endian":"big"}}]"#;
        let pipe_be = CodecPipeline::compile(be_codecs, &[2, 3], BandDataType::UInt16).unwrap();
        let enc_be1 = encode(be_codecs, &raw, &[2, 3], BandDataType::UInt16);
        let enc_be2 = encode(be_codecs, &raw2, &[2, 3], BandDataType::UInt16);

        let mut be_scratch = Vec::with_capacity(64);
        let cap_before = be_scratch.capacity();
        let ptr_before = be_scratch.as_ptr();
        {
            let nd1 = pipe_be
                .decode_into_scratch(&enc_be1, None, &mut be_scratch)
                .unwrap();
            assert_eq!(nd1.buffer.as_ptr(), ptr_before);
            let mut mat = Vec::new();
            materialize_nd_buffer_into(&nd1, &mut mat).unwrap();
            assert_eq!(mat.as_slice(), raw.as_slice());
        }
        {
            let nd2 = pipe_be
                .decode_into_scratch(&enc_be2, None, &mut be_scratch)
                .unwrap();
            assert_eq!(nd2.buffer.as_ptr(), ptr_before);
            let mut mat = Vec::new();
            materialize_nd_buffer_into(&nd2, &mut mat).unwrap();
            assert_eq!(mat.as_slice(), raw2.as_slice());
        }
        assert_eq!(be_scratch.capacity(), cap_before);

        // Compressed zarrs fallback: moves decoded buffer into scratch without
        // double-copying and preserves folded transpose semantics.
        let zstd_codecs = r#"[{"name":"transpose","configuration":{"order":[1,0]}},{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":1,"checksum":false}}]"#;
        let pipe_zstd = CodecPipeline::compile(zstd_codecs, &[2, 3], BandDataType::UInt16).unwrap();
        let enc1 = encode(zstd_codecs, &raw, &[2, 3], BandDataType::UInt16);
        let enc2 = encode(zstd_codecs, &raw2, &[2, 3], BandDataType::UInt16);
        let mut zstd_scratch = Vec::new();
        {
            let nd1 = pipe_zstd
                .decode_into_scratch(&enc1, None, &mut zstd_scratch)
                .unwrap();
            let mut mat = Vec::new();
            materialize_nd_buffer_into(&nd1, &mut mat).unwrap();
            assert_eq!(mat.as_slice(), raw.as_slice());
        }
        {
            let nd2 = pipe_zstd
                .decode_into_scratch(&enc2, None, &mut zstd_scratch)
                .unwrap();
            let mut mat = Vec::new();
            materialize_nd_buffer_into(&nd2, &mut mat).unwrap();
            assert_eq!(mat.as_slice(), raw2.as_slice());
        }
    }

    #[test]
    fn into_load_result_composes_caller_slice_over_transposed_chunk() {
        // Logical (C=3, H=4, W=5) stored as (H=4, W=5, C=3).
        let codecs = r#"[{"name":"transpose","configuration":{"order":[1,2,0]}},{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let logical = make_pattern_bytes(3 * 4 * 5, BandDataType::UInt8);
        let encoded = encode(codecs, &logical, &[3, 4, 5], BandDataType::UInt8);
        let input = Buffer::from_vec(encoded);
        let ptr = input.as_ptr();

        let decoded =
            decode_chunk_view(codecs, input, &[3, 4, 5], BandDataType::UInt8, None).unwrap();

        // Caller wants sub-window C=1..3, H=1..3, W=2..5.
        let req_view = ViewEntries::try_new(
            vec![
                ViewEntry {
                    source_axis: 0,
                    start: 1,
                    step: 1,
                    steps: 2,
                },
                ViewEntry {
                    source_axis: 1,
                    start: 1,
                    step: 1,
                    steps: 2,
                },
                ViewEntry {
                    source_axis: 2,
                    start: 2,
                    step: 1,
                    steps: 3,
                },
            ],
            &[3, 4, 5],
        )
        .unwrap();

        let load_result = decoded.into_load_result(Some(&req_view)).unwrap();
        // Still zero-copy!
        assert_eq!(load_result.bytes.as_ptr(), ptr);
        assert_eq!(load_result.source_shape, vec![4, 5, 3]);
        assert_eq!(load_result.view.visible_shape(), vec![2, 2, 3]);

        // Verify materialized sub-window matches manual slice of logical data.
        let nd = build_nd_buffer(
            load_result.bytes.as_slice(),
            &load_result.source_shape,
            &load_result.view,
            BandDataType::UInt8,
        )
        .unwrap();
        let mut actual = Vec::new();
        materialize_nd_buffer_into(&nd, &mut actual).unwrap();

        let mut expected = Vec::new();
        for c in 1..3 {
            for h in 1..3 {
                for w in 2..5 {
                    expected.push(logical[c * 4 * 5 + h * 5 + w]);
                }
            }
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn rejects_invalid_inputs_and_edge_cases() {
        let bytes_le = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let vals = make_pattern_bytes(4, BandDataType::UInt16);

        // Short and oversized buffers on zero-copy fast path.
        assert!(
            decode_chunk_view(
                bytes_le,
                Buffer::from_vec(Vec::<u8>::new()),
                &[2, 2],
                BandDataType::UInt16,
                None
            )
            .is_err()
        );
        assert!(
            decode_chunk_view(
                bytes_le,
                Buffer::from_vec(vals[..6].to_vec()),
                &[2, 2],
                BandDataType::UInt16,
                None
            )
            .is_err()
        );
        let mut oversized = vals.clone();
        oversized.push(0);
        assert!(
            decode_chunk_view(
                bytes_le,
                Buffer::from_vec(oversized),
                &[2, 2],
                BandDataType::UInt16,
                None
            )
            .is_err()
        );

        // Invalid transpose permutations (duplicate axis, out-of-range, wrong rank, extra field).
        for bad_transpose in [
            r#"[{"name":"transpose","configuration":{"order":[0,0]}},{"name":"bytes","configuration":{"endian":"little"}}]"#,
            r#"[{"name":"transpose","configuration":{"order":[0,2]}},{"name":"bytes","configuration":{"endian":"little"}}]"#,
            r#"[{"name":"transpose","configuration":{"order":[1,2,0]}},{"name":"bytes","configuration":{"endian":"little"}}]"#,
            r#"[{"name":"transpose","configuration":{"order":[1,0],"extra":1}},{"name":"bytes","configuration":{"endian":"little"}}]"#,
            // Transpose without array-to-bytes codec.
            r#"[{"name":"transpose","configuration":{"order":[1,0]}}]"#,
            // Multiple array-to-bytes codecs.
            r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"bytes","configuration":{"endian":"little"}}]"#,
            // Unknown required codec.
            r#"[{"name":"sedona.gdal","configuration":{"band":1}}]"#,
            // Multi-byte bytes codec without endianness.
            r#"[{"name":"bytes","configuration":{}}]"#,
            // Unknown config field on bytes.
            r#"[{"name":"bytes","configuration":{"endian":"little","extra":1}}]"#,
            // Malformed JSON.
            r#"not json"#,
        ] {
            assert!(
                decode_chunk_view(
                    bad_transpose,
                    Buffer::from_vec(vals.clone()),
                    &[2, 2],
                    BandDataType::UInt16,
                    None
                )
                .is_err(),
                "{bad_transpose} should error"
            );
        }

        // Non-positive shape, overflow shape, wrong fill_value length.
        assert!(CodecPipeline::compile(bytes_le, &[2, 0], BandDataType::UInt16).is_err());
        assert!(CodecPipeline::compile(bytes_le, &[-1, 2], BandDataType::UInt16).is_err());
        assert!(
            CodecPipeline::compile(bytes_le, &[1i64 << 32, 1 << 32], BandDataType::UInt8).is_err()
        );
        assert!(
            decode_chunk_view(
                bytes_le,
                Buffer::from_vec(vals),
                &[2, 2],
                BandDataType::UInt16,
                Some(&[0])
            )
            .is_err()
        );

        // Corrupt shard index does not panic.
        let sharded = r#"[{"name":"sharding_indexed","configuration":{"chunk_shape":[1],"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"index_location":"end"}}]"#;
        let mut shard = Vec::new();
        for value in [u64::MAX - 1, 5, u64::MAX, u64::MAX] {
            shard.extend_from_slice(&value.to_le_bytes());
        }
        let err = decode_chunk_view(
            sharded,
            Buffer::from_vec(shard),
            &[2],
            BandDataType::UInt8,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("corrupt"), "{err}");

        // Empty transpose order on 0-D chunk must error consistently with zarrs.
        let empty_transpose = r#"[{"name":"transpose","configuration":{"order":[]}},{"name":"bytes","configuration":{"endian":"little"}}]"#;
        assert!(decode_chunk(empty_transpose, &[42], &[], BandDataType::UInt8, None).is_err());
        assert!(
            decode_chunk_view(
                empty_transpose,
                Buffer::from_vec(vec![42]),
                &[],
                BandDataType::UInt8,
                None
            )
            .is_err()
        );
    }

    #[test]
    fn empty_view_enforces_offset_bounds_and_materializes_empty() {
        let codecs = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let raw = make_pattern_bytes(4, BandDataType::UInt8);
        let decoded = decode_chunk_view(
            codecs,
            Buffer::from_vec(raw),
            &[2, 2],
            BandDataType::UInt8,
            None,
        )
        .unwrap();

        // Empty view whose `start` pushes `byte_offset` past `buffer.len()`
        // passes `ViewEntries::validate` (since `steps == 0`), but must be
        // rejected by `build_nd_buffer` to preserve `NdBuffer.offset <= len`.
        let oob_empty_view = ViewEntries::try_new(
            vec![
                ViewEntry {
                    source_axis: 0,
                    start: 999,
                    step: 1,
                    steps: 0,
                },
                ViewEntry {
                    source_axis: 1,
                    start: 0,
                    step: 1,
                    steps: 2,
                },
            ],
            &[2, 2],
        )
        .unwrap();
        let load_oob = decoded
            .clone()
            .into_load_result(Some(&oob_empty_view))
            .unwrap();
        assert!(
            build_nd_buffer(
                load_oob.bytes.as_slice(),
                &load_oob.source_shape,
                &load_oob.view,
                BandDataType::UInt8,
            )
            .is_err()
        );

        // In-bounds empty view succeeds and materializes to empty bytes.
        let ok_empty_view = ViewEntries::try_new(
            vec![
                ViewEntry {
                    source_axis: 0,
                    start: 0,
                    step: 1,
                    steps: 0,
                },
                ViewEntry {
                    source_axis: 1,
                    start: 0,
                    step: 1,
                    steps: 2,
                },
            ],
            &[2, 2],
        )
        .unwrap();
        let load_ok = decoded.into_load_result(Some(&ok_empty_view)).unwrap();
        let nd = build_nd_buffer(
            load_ok.bytes.as_slice(),
            &load_ok.source_shape,
            &load_ok.view,
            BandDataType::UInt8,
        )
        .unwrap();
        let mut mat = vec![1, 2, 3];
        materialize_nd_buffer_into(&nd, &mut mat).unwrap();
        assert!(mat.is_empty());
    }

    #[test]
    fn non_leading_transpose_and_1d_4d_shapes_match_zarrs() {
        // Non-leading transpose falls back to zarrs and matches decode_chunk.
        let non_leading = r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"transpose","configuration":{"order":[1,0]}}]"#;
        let logical_2d = make_pattern_bytes(6, BandDataType::UInt16);
        let encoded = encode(non_leading, &logical_2d, &[2, 3], BandDataType::UInt16);
        let pipe = CodecPipeline::compile(non_leading, &[2, 3], BandDataType::UInt16).unwrap();
        assert_eq!(pipe.strategy(), DecodeStrategy::ZarrsFallback);
        assert!(!pipe.has_folded_transpose());
        let dec = pipe
            .decode(Buffer::from_vec(encoded.clone()), None)
            .unwrap();
        let reference =
            decode_chunk(non_leading, &encoded, &[2, 3], BandDataType::UInt16, None).unwrap();
        assert_eq!(dec.bytes.as_slice(), reference.as_slice());

        // 1D zero-copy
        let bytes_le = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let logical_1d = make_pattern_bytes(7, BandDataType::Int32);
        let input_1d = Buffer::from_vec(logical_1d.clone());
        let ptr_1d = input_1d.as_ptr();
        let dec_1d =
            decode_chunk_view(bytes_le, input_1d, &[7], BandDataType::Int32, None).unwrap();
        assert_eq!(dec_1d.bytes.as_ptr(), ptr_1d);
        assert_eq!(dec_1d.bytes.as_slice(), logical_1d.as_slice());

        // 4D transpose + bytes zero-copy
        let codecs_4d = r#"[{"name":"transpose","configuration":{"order":[2,0,3,1]}},{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let logical_4d = make_pattern_bytes(2 * 3 * 4 * 5, BandDataType::Float64);
        let encoded_4d = encode(codecs_4d, &logical_4d, &[2, 3, 4, 5], BandDataType::Float64);
        let input_4d = Buffer::from_vec(encoded_4d.clone());
        let ptr_4d = input_4d.as_ptr();
        let dec_4d = decode_chunk_view(
            codecs_4d,
            input_4d,
            &[2, 3, 4, 5],
            BandDataType::Float64,
            None,
        )
        .unwrap();
        assert_eq!(dec_4d.bytes.as_ptr(), ptr_4d);
        assert_eq!(dec_4d.source_shape, vec![4, 2, 5, 3]);
        let mut mat_4d = Vec::new();
        dec_4d.materialize_into(&mut mat_4d).unwrap();
        let ref_4d = decode_chunk(
            codecs_4d,
            &encoded_4d,
            &[2, 3, 4, 5],
            BandDataType::Float64,
            None,
        )
        .unwrap();
        assert_eq!(mat_4d.as_slice(), ref_4d.as_slice());
    }
}
