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

//! Conversion between a raster and the plain struct it is stored as.
//!
//! A table stores a raster as a plain struct with the raster's fields minus
//! each band's in-memory `data` buffer (see
//! [`RasterSchema::stored_type`]). [`raster_from_struct`] turns such a
//! struct, as any table reader decodes it, into the raster storage array;
//! [`raster_to_struct`] turns a raster back into the stored struct.

use std::sync::Arc;

use crate::chunk::{BandChunk, parse_codecs};
use arrow_array::builder::{Int64Builder, StringViewBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, Int64Type, UInt32Type};
use arrow_array::{
    Array, ArrayRef, BinaryViewArray, GenericListArray, Int32Array, ListArray, OffsetSizeTrait,
    StructArray, UInt32Array, make_array,
};
use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_cast::{CastOptions, cast_with_options};
use arrow_schema::{DataType, Field};
use datafusion_common::{Result, exec_datafusion_err, exec_err, internal_err};
use sedona_schema::raster::{
    BandDataType, RasterSchema, band_chunk_indices, band_indices, column, raster_indices,
};

/// The codecs a stored band gets when its bytes come from the in-memory
/// `data` buffer: the buffer as it is, a C-order little-endian array.
pub const INLINE_BYTES_CODECS: &str = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;

/// Converts a struct with the stored raster shape into raster storage.
///
/// The struct must pass [`RasterSchema::check_stored_shape`]. Fields are
/// matched by name, leaves are cast to the raster's Arrow types (a string
/// to `Utf8View` is a relabel of the same bytes, and a non-negative `Int32`
/// `data_type` is reinterpreted as `UInt32` without copying), and fields the
/// raster does not have, such as `footprint`, are dropped. A band whose
/// chunk is inline bytes with only the `bytes` codec gets those bytes as its
/// `data` without a copy, so it is in memory as it was before it was
/// stored. Any other band gets an empty `data` buffer (unless the struct
/// carries one), and its chunk is decoded when a function needs its pixels.
///
/// Each row is checked, since a writer that knows nothing about rasters can
/// store any values: a required field may not be null, `data_type` must be
/// a known discriminant, and every band needs a chunk with a `uri` or
/// `inline` bytes (or, in memory, a `data` buffer). The error names the
/// row's position in the batch.
pub fn raster_from_struct(array: &StructArray) -> Result<StructArray> {
    if let Err(difference) = RasterSchema::check_stored_shape(array.data_type()) {
        return exec_err!("RS_FromStruct: {difference}");
    }
    let target = Field::new("raster", DataType::Struct(RasterSchema::fields()), true);
    let array: ArrayRef = Arc::new(array.clone());
    let raster = conform(&array, &target, "", &|_| false, &|row| row)?;
    let raster = raster.as_struct().clone();
    check_bands(&raster)?;
    share_inline_bytes(raster)
}

/// Converts raster storage into the stored raster struct
/// ([`RasterSchema::stored_type`]).
///
/// Each band drops its `data` buffer. A band whose bytes live only in
/// `data` (its `chunk` is null) gets an inline chunk holding those bytes,
/// with the `bytes` codec ([`INLINE_BYTES_CODECS`]), without a copy; a band
/// with a chunk keeps it as it is. `data_type` becomes `Int32`.
pub fn raster_to_struct(raster: &StructArray) -> Result<StructArray> {
    let DataType::Struct(stored_fields) = RasterSchema::stored_type() else {
        return internal_err!("the stored raster type is a struct");
    };
    let bands = raster.column(raster_indices::BANDS).as_list::<i32>();
    let band = bands.values().as_struct();

    let DataType::List(stored_band_item) = stored_fields
        .find(column::BANDS)
        .map(|(_, field)| field.data_type().clone())
        .unwrap_or(DataType::Null)
    else {
        return internal_err!("the stored bands field is a list");
    };
    let DataType::Struct(stored_band_fields) = stored_band_item.data_type() else {
        return internal_err!("the stored band is a struct");
    };

    let data_type = band
        .column(band_indices::DATA_TYPE)
        .as_primitive::<UInt32Type>();
    // Only the bands the (possibly sliced) list references are written.
    let first = bands.value_offsets()[0] as usize;
    let last = bands.value_offsets()[bands.len()] as usize;
    if let Some(value) = data_type
        .slice(first, last - first)
        .iter()
        .flatten()
        .find(|value| *value > i32::MAX as u32)
    {
        return exec_err!("RS_AsStruct: band data_type {value} does not fit in Int32");
    }
    let data_type: ArrayRef = Arc::new(Int32Array::new(
        ScalarBuffer::new(data_type.values().inner().clone(), 0, data_type.len()),
        data_type.nulls().cloned(),
    ));

    let chunk = band.column(band_indices::CHUNK).as_struct();
    let (codecs, chunk): (ArrayRef, ArrayRef) = if chunk.null_count() == 0 {
        (
            band.column(band_indices::CODECS).clone(),
            band.column(band_indices::CHUNK).clone(),
        )
    } else {
        inline_in_memory_bands(band)?
    };

    let band_columns = stored_band_fields
        .iter()
        .map(|field| match field.name().as_str() {
            column::DATATYPE => Ok(data_type.clone()),
            column::CODECS => Ok(codecs.clone()),
            column::CHUNK => Ok(chunk.clone()),
            name => band
                .column_by_name(name)
                .cloned()
                .ok_or_else(|| exec_datafusion_err!("raster band has no field '{name}'")),
        })
        .collect::<Result<Vec<_>>>()?;
    let band = StructArray::try_new(
        stored_band_fields.clone(),
        band_columns,
        band.nulls().cloned(),
    )?;
    let bands = ListArray::try_new(
        stored_band_item.clone(),
        bands.offsets().clone(),
        Arc::new(band),
        bands.nulls().cloned(),
    )?;

    let columns = stored_fields
        .iter()
        .map(|field| {
            if field.name() == column::BANDS {
                Ok(Arc::new(bands.clone()) as ArrayRef)
            } else {
                raster
                    .column_by_name(field.name())
                    .cloned()
                    .ok_or_else(|| exec_datafusion_err!("raster has no field '{}'", field.name()))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(StructArray::try_new(
        stored_fields,
        columns,
        raster.nulls().cloned(),
    )?)
}

/// The `codecs` and `chunk` columns of `band` with every null chunk
/// replaced by an inline chunk holding the band's `data`.
fn inline_in_memory_bands(band: &StructArray) -> Result<(ArrayRef, ArrayRef)> {
    let codecs = band.column(band_indices::CODECS).as_string_view();
    let data = band.column(band_indices::DATA).as_binary_view();
    let chunk = band.column(band_indices::CHUNK).as_struct();
    let uri = chunk.column(band_chunk_indices::URI).as_string_view();
    let offset = chunk
        .column(band_chunk_indices::OFFSET)
        .as_primitive::<Int64Type>();
    let size = chunk
        .column(band_chunk_indices::SIZE)
        .as_primitive::<Int64Type>();
    let content_type = chunk
        .column(band_chunk_indices::CONTENT_TYPE)
        .as_string_view();
    let checksum = chunk.column(band_chunk_indices::CHECKSUM).as_string_view();
    let inline = chunk.column(band_chunk_indices::INLINE).as_binary_view();
    let source_shape = band.column(band_indices::SOURCE_SHAPE).as_list::<i32>();

    let len = band.len();
    let mut codecs_out = StringViewBuilder::with_capacity(len);
    let mut uri_out = StringViewBuilder::with_capacity(len);
    let mut offset_out = Int64Builder::with_capacity(len);
    let mut size_out = Int64Builder::with_capacity(len);
    let mut content_type_out = StringViewBuilder::with_capacity(len);
    let mut checksum_out = StringViewBuilder::with_capacity(len);
    for row in 0..len {
        if chunk.is_null(row) {
            // An empty buffer is the band's pixels only when it has none;
            // otherwise the band is out-db with nothing to read it from.
            let elements = source_shape.value(row);
            let elements = elements.as_primitive::<Int64Type>();
            if data.value(row).is_empty() && !elements.values().contains(&0) {
                return exec_err!(
                    "RS_AsStruct: a band has neither pixels in memory nor a chunk to read them from"
                );
            }
            codecs_out.append_value(INLINE_BYTES_CODECS);
            uri_out.append_null();
            offset_out.append_null();
            size_out.append_null();
            content_type_out.append_null();
            checksum_out.append_null();
        } else {
            codecs_out.append_option(codecs.is_valid(row).then(|| codecs.value(row)));
            uri_out.append_option(uri.is_valid(row).then(|| uri.value(row)));
            offset_out.append_option(offset.is_valid(row).then(|| offset.value(row)));
            size_out.append_option(size.is_valid(row).then(|| size.value(row)));
            content_type_out
                .append_option(content_type.is_valid(row).then(|| content_type.value(row)));
            checksum_out.append_option(checksum.is_valid(row).then(|| checksum.value(row)));
        }
    }

    // The bytes of a null chunk's `inline` are the band's `data`, not a copy.
    let nulls = NullBuffer::from_iter((0..len).map(|b| chunk.is_null(b) || inline.is_valid(b)));
    let inline = replace_views(inline, data, |b| chunk.is_null(b), Some(nulls))?;

    let DataType::Struct(chunk_fields) = RasterSchema::chunk_type() else {
        return internal_err!("the chunk type is a struct");
    };
    let chunk = StructArray::try_new(
        chunk_fields,
        vec![
            Arc::new(uri_out.finish()),
            Arc::new(offset_out.finish()),
            Arc::new(size_out.finish()),
            Arc::new(content_type_out.finish()),
            Arc::new(checksum_out.finish()),
            Arc::new(inline),
        ],
        None,
    )?;
    Ok((Arc::new(codecs_out.finish()), Arc::new(chunk)))
}

/// Rebuilds `array` as `target`'s type. `masked(i)` says whether slot `i`
/// lies under a null parent, where a null in a required field is allowed;
/// `row(i)` maps slot `i` to its raster row, for errors.
fn conform(
    array: &ArrayRef,
    target: &Field,
    path: &str,
    masked: &dyn Fn(usize) -> bool,
    row: &dyn Fn(usize) -> usize,
) -> Result<ArrayRef> {
    let own_nulls = array.nulls().cloned();
    if !target.is_nullable()
        && let Some(nulls) = &own_nulls
        && let Some(slot) = (0..array.len()).find(|&i| nulls.is_null(i) && !masked(i))
    {
        return exec_err!(
            "RS_FromStruct: row {}: field '{path}' is null, but a raster requires it",
            row(slot)
        );
    }
    // A required field keeps no null buffer: its masked slots hold
    // placeholders, as readers that validate fully expect.
    let nulls = if target.is_nullable() {
        own_nulls.clone()
    } else {
        None
    };
    let masked_here =
        |i: usize| masked(i) || own_nulls.as_ref().is_some_and(|nulls| nulls.is_null(i));

    let out: ArrayRef = match target.data_type() {
        DataType::Struct(fields) => {
            let input = array.as_struct();
            let children = fields
                .iter()
                .map(|field| {
                    let child_path = join(path, field.name());
                    match input.column_by_name(field.name()) {
                        Some(child) => conform(child, field, &child_path, &masked_here, row),
                        // Only the in-memory buffer may be absent.
                        None if field.name() == column::DATA => Ok(Arc::new(
                            BinaryViewArray::from_iter_values(std::iter::repeat_n(
                                b"" as &[u8],
                                input.len(),
                            )),
                        )
                            as ArrayRef),
                        None => internal_err!("RS_FromStruct: field '{child_path}' is missing"),
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            Arc::new(StructArray::try_new(fields.clone(), children, nulls)?)
        }
        DataType::List(item) => match array.data_type() {
            DataType::List(_) => {
                conform_list(array.as_list::<i32>(), item, path, &masked_here, row, nulls)?
            }
            DataType::LargeList(_) => {
                conform_list(array.as_list::<i64>(), item, path, &masked_here, row, nulls)?
            }
            other => return internal_err!("RS_FromStruct: field '{path}' is {other}"),
        },
        DataType::UInt32 => match array.data_type() {
            DataType::UInt32 => array.clone(),
            DataType::Int32 => {
                let input = array.as_primitive::<Int32Type>();
                if let Some(slot) = (0..input.len())
                    .find(|&i| input.is_valid(i) && !masked(i) && input.value(i) < 0)
                {
                    return exec_err!(
                        "RS_FromStruct: row {}: field '{path}' is {}, which is not a band data type",
                        row(slot),
                        input.value(slot)
                    );
                }
                Arc::new(UInt32Array::new(
                    ScalarBuffer::new(input.values().inner().clone(), 0, input.len()),
                    own_nulls.clone(),
                ))
            }
            other => return internal_err!("RS_FromStruct: field '{path}' is {other}"),
        },
        target_type => {
            if array.data_type() == target_type {
                array.clone()
            } else {
                let options = CastOptions {
                    safe: false,
                    ..Default::default()
                };
                cast_with_options(array, target_type, &options)?
            }
        }
    };

    if !target.is_nullable() && out.null_count() > 0 {
        let data = out.to_data().into_builder().nulls(None).build()?;
        return Ok(make_array(data));
    }
    Ok(out)
}

fn conform_list<O: OffsetSizeTrait>(
    input: &GenericListArray<O>,
    item: &Arc<Field>,
    path: &str,
    masked: &dyn Fn(usize) -> bool,
    row: &dyn Fn(usize) -> usize,
    nulls: Option<NullBuffer>,
) -> Result<ArrayRef> {
    let offsets = input.value_offsets();
    // The list slot that holds value `j`, or `input.len()` for a value no
    // slot holds.
    let slot = |j: usize| {
        let after = offsets.partition_point(|offset| offset.as_usize() <= j);
        if after == 0 || after > input.len() || j >= offsets[input.len()].as_usize() {
            input.len()
        } else {
            after - 1
        }
    };
    let values_masked = |j: usize| {
        let slot = slot(j);
        slot >= input.len() || input.is_null(slot) || masked(slot)
    };
    let values_row = |j: usize| row(slot(j).min(input.len().saturating_sub(1)));
    let values = conform(
        input.values(),
        item,
        &format!("{path}[]"),
        &values_masked,
        &values_row,
    )?;
    let offsets = OffsetBuffer::new(ScalarBuffer::from(
        offsets
            .iter()
            .map(|offset| {
                i32::try_from(offset.as_usize())
                    .map_err(|_| exec_datafusion_err!("RS_FromStruct: list '{path}' is too long"))
            })
            .collect::<Result<Vec<_>>>()?,
    ));
    Ok(Arc::new(ListArray::try_new(
        item.clone(),
        offsets,
        values,
        nulls,
    )?))
}

/// Points the `data` of each band whose chunk is inline bytes with only the
/// `bytes` codec at those bytes, which already are the decoded buffer. The
/// band is then in memory, as it was before it was stored, and nothing is
/// copied. Other bands keep an empty `data` and are decoded when needed.
fn share_inline_bytes(raster: StructArray) -> Result<StructArray> {
    let bands = raster.column(raster_indices::BANDS).as_list::<i32>();
    let band = bands.values().as_struct();
    let data = band.column(band_indices::DATA).as_binary_view();
    let codecs = band.column(band_indices::CODECS).as_string_view();
    let source_shape = band.column(band_indices::SOURCE_SHAPE).as_list::<i32>();
    let data_type = band
        .column(band_indices::DATA_TYPE)
        .as_primitive::<UInt32Type>();
    let chunk = band.column(band_indices::CHUNK).as_struct();
    let inline = chunk.column(band_chunk_indices::INLINE).as_binary_view();

    let shares = (0..band.len())
        .map(|b| {
            if chunk.is_null(b)
                || inline.is_null(b)
                || codecs.is_null(b)
                || !data.value(b).is_empty()
            {
                return false;
            }
            let Some(data_type) = BandDataType::try_from_u32(data_type.value(b)) else {
                return false;
            };
            if !is_plain_bytes(codecs.value(b), data_type.byte_size()) {
                return false;
            }
            let shape = source_shape.value(b);
            let shape = shape.as_primitive::<Int64Type>();
            let len = shape
                .values()
                .iter()
                .try_fold(data_type.byte_size(), |len, &dim| {
                    usize::try_from(dim)
                        .ok()
                        .and_then(|dim| len.checked_mul(dim))
                });
            len == Some(inline.value(b).len())
        })
        .collect::<Vec<_>>();
    if !shares.contains(&true) {
        return Ok(raster);
    }

    let data = replace_views(data, inline, |b| shares[b], None)?;

    let mut band_columns = band.columns().to_vec();
    band_columns[band_indices::DATA] = Arc::new(data);
    let band = StructArray::try_new(band.fields().clone(), band_columns, band.nulls().cloned())?;
    let DataType::List(item) = bands.data_type() else {
        return internal_err!("the bands field is a list");
    };
    let bands = ListArray::try_new(
        item.clone(),
        bands.offsets().clone(),
        Arc::new(band),
        bands.nulls().cloned(),
    )?;
    let (fields, mut columns, nulls) = raster.into_parts();
    columns[raster_indices::BANDS] = Arc::new(bands);
    Ok(StructArray::try_new(fields, columns, nulls)?)
}

/// `array` with the values of `other` where `replace` says so, sharing the
/// buffers of both.
fn replace_views(
    array: &BinaryViewArray,
    other: &BinaryViewArray,
    replace: impl Fn(usize) -> bool,
    nulls: Option<NullBuffer>,
) -> Result<BinaryViewArray> {
    // A view longer than 12 bytes names its buffer by index: `other`'s
    // buffers follow `array`'s, so their indices shift.
    let shift = array.data_buffers().len() as u128;
    let views = (0..array.len())
        .map(|i| {
            if !replace(i) {
                return array.views()[i];
            }
            let view = other.views()[i];
            if (view as u32) > 12 {
                view + (shift << 64)
            } else {
                view
            }
        })
        .collect::<Vec<_>>();
    let buffers = array
        .data_buffers()
        .iter()
        .chain(other.data_buffers())
        .cloned()
        .collect::<Vec<_>>();
    Ok(BinaryViewArray::try_new(
        ScalarBuffer::from(views),
        buffers,
        nulls,
    )?)
}

/// Whether `codecs` is only the `bytes` codec, little-endian: the encoded
/// bytes are then the C-order little-endian buffer itself. Like Zarr, an
/// `endian` may be left out only for one-byte types.
fn is_plain_bytes(codecs: &str, byte_size: usize) -> bool {
    if codecs == INLINE_BYTES_CODECS {
        return true;
    }
    let Ok(codecs) = parse_codecs(codecs) else {
        return false;
    };
    match codecs.as_slice() {
        [codec] => {
            codec.name == "bytes"
                && match codec.config_str("endian") {
                    Ok(Some(endian)) => endian == "little",
                    Ok(None) => byte_size == 1,
                    Err(_) => false,
                }
        }
        _ => false,
    }
}

/// Checks the rules on each band that its types cannot express.
fn check_bands(raster: &StructArray) -> Result<()> {
    let transform = raster.column(raster_indices::TRANSFORM).as_list::<i32>();
    let bands = raster.column(raster_indices::BANDS).as_list::<i32>();
    let band = bands.values().as_struct();
    let data_type = band
        .column(band_indices::DATA_TYPE)
        .as_primitive::<UInt32Type>();
    let chunk = band.column(band_indices::CHUNK).as_struct();
    let uri = chunk.column(band_chunk_indices::URI).as_string_view();
    let offset = chunk
        .column(band_chunk_indices::OFFSET)
        .as_primitive::<Int64Type>();
    let size = chunk
        .column(band_chunk_indices::SIZE)
        .as_primitive::<Int64Type>();
    let checksum = chunk.column(band_chunk_indices::CHECKSUM).as_string_view();
    let inline = chunk.column(band_chunk_indices::INLINE).as_binary_view();
    let data = band.column(band_indices::DATA).as_binary_view();
    let offsets = bands.value_offsets();
    for row in 0..raster.len() {
        if raster.is_null(row) || bands.is_null(row) {
            continue;
        }
        let coefficients = transform.value_length(row);
        if coefficients != 6 {
            return exec_err!(
                "RS_FromStruct: row {row}: transform has {coefficients} coefficients, not 6"
            );
        }
        let first = offsets[row] as usize;
        for b in first..offsets[row + 1] as usize {
            let index = b - first + 1;
            let code = data_type.value(b);
            if BandDataType::try_from_u32(code).is_none() {
                return exec_err!(
                    "RS_FromStruct: row {row}: band {index} has data_type {code}, which is not a band data type"
                );
            }
            if chunk.is_null(b) {
                if data.value(b).is_empty() {
                    return exec_err!("RS_FromStruct: row {row}: band {index} has no chunk");
                }
                continue;
            }
            let band_chunk = BandChunk {
                uri: uri.is_valid(b).then(|| uri.value(b)),
                offset: offset.is_valid(b).then(|| offset.value(b)),
                size: size.is_valid(b).then(|| size.value(b)),
                checksum: checksum.is_valid(b).then(|| checksum.value(b)),
                inline: inline.is_valid(b).then(|| inline.value(b)),
            };
            if let Err(error) = band_chunk.validate() {
                return exec_err!("RS_FromStruct: row {row}: band {index}: {error}");
            }
        }
    }
    Ok(())
}

fn join(path: &str, name: &str) -> String {
    if path.is_empty() {
        name.to_string()
    } else {
        format!("{path}.{name}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::RasterStructArray;
    use crate::builder::{RasterBuilder, StartBandArgs};
    use crate::traits::RasterRef;
    use arrow_array::new_null_array;
    use arrow_schema::Fields;

    #[test]
    fn round_trip_inlines_in_memory_bands_and_keeps_chunks() {
        let transform = [10.0, 1.0, 0.0, 20.0, 0.0, -1.0];
        let gdal = r#"[{"name":"sedona.gdal","configuration":{"band":1}}]"#;
        let mut builder = RasterBuilder::new(3);
        builder
            .start_raster_nd(&transform, &["x", "y"], &[4, 4], Some("EPSG:32610"))
            .unwrap();
        builder
            .start_band(StartBandArgs {
                name: Some("red"),
                nodata: Some(&[0u8]),
                ..StartBandArgs::new(&["y", "x"], &[4, 4], BandDataType::UInt8)
            })
            .unwrap();
        // 16 bytes: longer than the 12 a view holds itself, so the bytes live
        // in a shared buffer.
        builder
            .band_data_writer()
            .append_value((0u8..16).collect::<Vec<_>>());
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();
        builder
            .start_raster_nd(&transform, &["x", "y"], &[4, 4], None)
            .unwrap();
        builder
            .start_band(StartBandArgs {
                codecs: Some(gdal),
                chunk: Some(BandChunk::whole_object("s3://bucket/scene.tif")),
                ..StartBandArgs::new(&["y", "x"], &[4, 4], BandDataType::Float32)
            })
            .unwrap();
        builder.band_data_writer().append_value([]);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();
        builder.append_null().unwrap();
        let raster = builder.finish().unwrap();

        let stored = raster_to_struct(&raster).unwrap();
        assert_eq!(stored.data_type(), &RasterSchema::stored_type());
        assert!(stored.is_null(2));
        let band = stored
            .column(raster_indices::BANDS)
            .as_list::<i32>()
            .values()
            .as_struct()
            .clone();
        assert!(band.column_by_name(column::DATA).is_none());
        assert_eq!(
            band.column_by_name(column::DATATYPE)
                .unwrap()
                .as_primitive::<Int32Type>()
                .values()
                .to_vec(),
            vec![1, 6]
        );
        let codecs = band
            .column_by_name(column::CODECS)
            .unwrap()
            .as_string_view();
        assert_eq!(codecs.value(0), INLINE_BYTES_CODECS);
        assert_eq!(codecs.value(1), gdal);
        let chunk = band.column_by_name(column::CHUNK).unwrap().as_struct();
        assert_eq!(chunk.null_count(), 0);
        let inline = chunk.column(band_chunk_indices::INLINE).as_binary_view();
        assert_eq!(inline.value(0), (0u8..16).collect::<Vec<_>>());
        assert!(inline.is_null(1));
        // The stored bytes are the raster's own buffer.
        let in_memory = RasterStructArray::try_new(&raster).unwrap();
        let first = in_memory.get(0).unwrap();
        assert_eq!(
            inline.value(0).as_ptr(),
            first.band(0).unwrap().nd_buffer().unwrap().buffer.as_ptr()
        );
        let uri = chunk.column(band_chunk_indices::URI).as_string_view();
        assert!(uri.is_null(0));
        assert_eq!(uri.value(1), "s3://bucket/scene.tif");

        let restored = raster_from_struct(&stored).unwrap();
        assert_eq!(
            restored.data_type(),
            &DataType::Struct(RasterSchema::fields())
        );
        let rasters = RasterStructArray::try_new(&restored).unwrap();
        assert!(rasters.is_null(2));
        let first = rasters.get(0).unwrap();
        assert_eq!(first.crs(), Some("EPSG:32610"));
        let red = first.band(0).unwrap();
        assert_eq!(red.name(), Some("red"));
        assert_eq!(red.data_type(), BandDataType::UInt8);
        assert_eq!(red.codecs(), Some(INLINE_BYTES_CODECS));
        assert_eq!(
            red.chunk().unwrap().inline,
            Some(&(0u8..16).collect::<Vec<_>>()[..])
        );
        // Inline bytes with only the bytes codec are the decoded buffer, so
        // the band is back in memory, sharing the stored bytes.
        assert!(red.is_indb());
        assert_eq!(
            red.nd_buffer().unwrap().buffer.as_ptr(),
            inline.value(0).as_ptr()
        );
        let second = rasters.get(1).unwrap();
        assert_eq!(second.crs(), None);
        let scene = second.band(0).unwrap();
        assert_eq!(scene.data_type(), BandDataType::Float32);
        assert_eq!(scene.codecs(), Some(gdal));
        assert!(!scene.is_indb());
        assert_eq!(scene.chunk().unwrap().uri, Some("s3://bucket/scene.tif"));
    }

    #[test]
    fn from_struct_matches_fields_by_name_and_drops_the_footprint() {
        let transform = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0];
        let mut builder = RasterBuilder::new(1);
        builder
            .start_raster_nd(&transform, &["x", "y"], &[1, 1], Some("OGC:CRS84"))
            .unwrap();
        builder
            .start_band(StartBandArgs::new(
                &["y", "x"],
                &[1, 1],
                BandDataType::UInt8,
            ))
            .unwrap();
        builder.band_data_writer().append_value([7u8]);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();
        let stored = raster_to_struct(&builder.finish().unwrap()).unwrap();

        // What a table reader hands back: another field order, a plain Utf8
        // crs, and the footprint, all nullable.
        let (fields, columns, nulls) = stored.into_parts();
        let mut reordered_fields = vec![Field::new("footprint", DataType::Binary, true)];
        let mut reordered_columns: Vec<ArrayRef> = vec![new_null_array(&DataType::Binary, 1)];
        for (field, column) in fields.iter().zip(columns).rev() {
            let column = if field.name() == column::CRS {
                cast_with_options(&column, &DataType::Utf8, &CastOptions::default()).unwrap()
            } else {
                column
            };
            reordered_fields.push(Field::new(field.name(), column.data_type().clone(), true));
            reordered_columns.push(column);
        }
        let read =
            StructArray::try_new(Fields::from(reordered_fields), reordered_columns, nulls).unwrap();

        let raster = raster_from_struct(&read).unwrap();
        assert_eq!(
            raster.data_type(),
            &DataType::Struct(RasterSchema::fields())
        );
        let rasters = RasterStructArray::try_new(&raster).unwrap();
        assert_eq!(rasters.get(0).unwrap().crs(), Some("OGC:CRS84"));
    }

    #[test]
    fn as_struct_rejects_an_out_db_band_with_no_chunk() {
        let transform = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0];
        let mut builder = RasterBuilder::new(1);
        builder
            .start_raster_nd(&transform, &["x", "y"], &[2, 2], None)
            .unwrap();
        builder
            .start_band(StartBandArgs::new(
                &["y", "x"],
                &[2, 2],
                BandDataType::UInt8,
            ))
            .unwrap();
        builder.band_data_writer().append_value([]);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();
        let raster = builder.finish().unwrap();
        assert_eq!(
            raster_to_struct(&raster).unwrap_err().strip_backtrace(),
            "Execution error: RS_AsStruct: a band has neither pixels in memory nor a chunk to read them from"
        );
    }

    #[test]
    fn from_struct_names_the_row_that_breaks_a_rule() {
        let transform = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0];
        let mut builder = RasterBuilder::new(2);
        for _ in 0..2 {
            builder
                .start_raster_nd(&transform, &["x", "y"], &[1, 1], None)
                .unwrap();
            builder
                .start_band(StartBandArgs::new(
                    &["y", "x"],
                    &[1, 1],
                    BandDataType::UInt8,
                ))
                .unwrap();
            builder.band_data_writer().append_value([7u8]);
            builder.finish_band().unwrap();
            builder.finish_raster().unwrap();
        }
        let stored = raster_to_struct(&builder.finish().unwrap()).unwrap();
        let (fields, columns, nulls) = stored.into_parts();

        // A null transform in the second row, as an unaware writer may store.
        let nullable_fields: Fields = fields
            .iter()
            .map(|field| Field::new(field.name(), field.data_type().clone(), true))
            .collect();
        let mut null_transform = columns.clone();
        let transform_data = null_transform[raster_indices::TRANSFORM]
            .to_data()
            .into_builder()
            .nulls(Some(arrow_buffer::NullBuffer::from(vec![true, false])))
            .build()
            .unwrap();
        null_transform[raster_indices::TRANSFORM] = make_array(transform_data);
        let read =
            StructArray::try_new(nullable_fields.clone(), null_transform, nulls.clone()).unwrap();
        assert_eq!(
            raster_from_struct(&read).unwrap_err().strip_backtrace(),
            "Execution error: RS_FromStruct: row 1: field 'transform' is null, but a raster requires it"
        );

        // A transform one coefficient short.
        let transform = columns[raster_indices::TRANSFORM].as_list::<i32>();
        let DataType::List(item) = transform.data_type() else {
            unreachable!()
        };
        let mut short_transform = columns.clone();
        short_transform[raster_indices::TRANSFORM] = Arc::new(
            ListArray::try_new(
                item.clone(),
                arrow_buffer::OffsetBuffer::from_lengths([6, 5]),
                transform.values().slice(0, 11),
                None,
            )
            .unwrap(),
        );
        let read =
            StructArray::try_new(nullable_fields.clone(), short_transform, nulls.clone()).unwrap();
        assert_eq!(
            raster_from_struct(&read).unwrap_err().strip_backtrace(),
            "Execution error: RS_FromStruct: row 1: transform has 5 coefficients, not 6"
        );

        // A band whose chunk is null has no bytes to read.
        let bands = columns[raster_indices::BANDS].as_list::<i32>();
        let band = bands.values().as_struct();
        let mut band_columns = band.columns().to_vec();
        let chunk_index = band.fields().find(column::CHUNK).unwrap().0;
        band_columns[chunk_index] = new_null_array(&RasterSchema::chunk_type(), band.len());
        let band = StructArray::try_new(band.fields().clone(), band_columns, None).unwrap();
        let DataType::List(item) = bands.data_type() else {
            unreachable!()
        };
        let bands = ListArray::try_new(item.clone(), bands.offsets().clone(), Arc::new(band), None)
            .unwrap();
        let mut no_chunk = columns.clone();
        no_chunk[raster_indices::BANDS] = Arc::new(bands);
        let read = StructArray::try_new(nullable_fields, no_chunk, nulls).unwrap();
        assert_eq!(
            raster_from_struct(&read).unwrap_err().strip_backtrace(),
            "Execution error: RS_FromStruct: row 0: band 1 has no chunk"
        );
    }
}
