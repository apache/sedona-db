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
use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Fields};

/// Schema for storing N-dimensional raster data in Apache Arrow format.
///
/// Each raster has a CRS, an affine transform, a list of spatial dimension
/// names (`spatial_dims`) and sizes (`spatial_shape`), and a list of bands.
/// Each band is an N-D chunk with named dimensions, a `source_shape`
/// describing the natural extent of its underlying buffer, and a `view`
/// describing the visible region of that buffer.
///
/// `spatial_dims` + `spatial_shape` are the raster-level source of truth for
/// the spatial grid — today length 2 (`["x","y"]`, `[width, height]`),
/// Z-ready for a future 3D phase. All bands must contain every name in
/// `spatial_dims` in their own `dim_names`, with the band's *visible* size
/// for that dim matching `spatial_shape`.
///
/// 2D rasters are represented as bands with `dim_names=["y","x"]` and
/// `source_shape=[height, width]`.
#[derive(Debug, PartialEq, Clone)]
pub struct RasterSchema;

impl RasterSchema {
    /// Returns the top-level fields for the raster schema structure.
    pub fn fields() -> Fields {
        Fields::from(vec![
            Field::new(column::CRS, Self::crs_type(), true), // Optional: may be inferred from data
            Field::new(column::TRANSFORM, Self::transform_type(), false),
            Field::new(column::SPATIAL_DIMS, Self::spatial_dims_type(), false),
            Field::new(column::SPATIAL_SHAPE, Self::spatial_shape_type(), false),
            Field::new(column::BANDS, Self::bands_type(), true),
        ])
    }

    /// Affine transform schema — 6-element GDAL GeoTransform:
    /// `[origin_x, scale_x, skew_x, origin_y, skew_y, scale_y]`
    pub fn transform_type() -> DataType {
        DataType::List(FieldRef::new(Field::new("item", DataType::Float64, false)))
    }

    /// Spatial dimension names schema — list of `Utf8View` strings, one per
    /// spatial axis. Today always `["x","y"]`; becomes `["x","y","z"]` if a
    /// future phase adds Z support.
    pub fn spatial_dims_type() -> DataType {
        DataType::List(FieldRef::new(Field::new("item", DataType::Utf8View, false)))
    }

    /// Spatial shape schema — list of `Int64` sizes in the same order as
    /// `spatial_dims`. Today `[width, height]`.
    pub fn spatial_shape_type() -> DataType {
        DataType::List(FieldRef::new(Field::new("item", DataType::Int64, false)))
    }

    /// Bands list schema
    pub fn bands_type() -> DataType {
        DataType::List(FieldRef::new(Field::new(
            column::BAND,
            Self::band_type(),
            false,
        )))
    }

    /// Individual band schema — flattened N-D band with dimension metadata.
    ///
    /// A band whose bytes live outside the row ("out-db") points at them with
    /// three fields:
    /// - `codecs` is a Zarr v3 codec list as JSON, applied to the chunk's
    ///   bytes to produce the band's buffer (e.g.
    ///   `[{"name":"sedona.gdal","configuration":{"band":1}}]`).
    /// - `chunk` is the one chunk reference (see [`Self::chunk_type`]). A null
    ///   `chunk` means the band is in-memory and `data` is authoritative, or,
    ///   when the band has standard `codecs`, a `fill_value` and no `data`,
    ///   that the writer left the chunk out and it loads as all fill.
    /// - `fill_value` is one pixel of `data_type`, little-endian, that a
    ///   missing chunk holds. When null, inner chunks missing from a shard
    ///   read as zero, and a missing chunk is an error. Independent of
    ///   `nodata`.
    ///
    /// `data` is the decoded buffer. A band with a `chunk` may also carry
    /// `data` after loading; that `data` is a cache of the decoded chunk.
    pub fn band_type() -> DataType {
        DataType::Struct(Fields::from(vec![
            Field::new(column::NAME, DataType::Utf8, true),
            Field::new(column::DIM_NAMES, Self::dim_names_type(), false),
            Field::new(column::SOURCE_SHAPE, Self::source_shape_type(), false),
            Field::new(column::DATATYPE, DataType::UInt32, false),
            Field::new(column::NODATA, DataType::Binary, true),
            Field::new(column::VIEW, Self::view_type(), true),
            Field::new(column::CODECS, DataType::Utf8View, true),
            Field::new(column::CHUNK, Self::chunk_type(), true),
            Field::new(column::FILL_VALUE, DataType::Binary, true),
            Field::new(column::DATA, DataType::BinaryView, false),
        ]))
    }

    /// Chunk reference schema: the fields of Iceberg V4's `file` type
    /// (Parquet's `FILE` logical type), so the band's chunk maps onto it
    /// column for column.
    ///
    /// - `uri`: the object to read.
    /// - `offset` / `size`: the byte range within `uri`. Both null reads the
    ///   whole object; `offset` requires `size`.
    /// - `content_type`: always null; `codecs` alone decides decoding.
    /// - `checksum`: `ETAG:<etag>` when the producer has one.
    /// - `inline`: the chunk's encoded bytes, used instead of fetching `uri`.
    pub fn chunk_type() -> DataType {
        DataType::Struct(Fields::from(vec![
            Field::new(column::CHUNK_URI, DataType::Utf8View, true),
            Field::new(column::CHUNK_OFFSET, DataType::Int64, true),
            Field::new(column::CHUNK_SIZE, DataType::Int64, true),
            Field::new(column::CHUNK_CONTENT_TYPE, DataType::Utf8View, true),
            Field::new(column::CHUNK_CHECKSUM, DataType::Utf8View, true),
            Field::new(column::CHUNK_INLINE, DataType::BinaryView, true),
        ]))
    }

    /// Dimension names list type
    pub fn dim_names_type() -> DataType {
        DataType::List(FieldRef::new(Field::new("item", DataType::Utf8, false)))
    }

    /// Source shape list type — the natural C-order extent of the band's
    /// `data` buffer (or outdb-resolved source) per dimension. The *visible*
    /// shape exposed to consumers is derived from `view`:
    /// `[entry.steps for entry in view]`.
    pub fn source_shape_type() -> DataType {
        DataType::List(FieldRef::new(Field::new("item", DataType::Int64, false)))
    }

    /// View list type — one entry per dimension in the band's *visible*
    /// order. Each entry is a `(source_axis, start, step, steps)` quadruple
    /// describing how the visible axis maps onto the band's source shape.
    /// The field is nullable: a null view denotes the identity view
    /// `[(i, 0, 1, source_shape[i]) for i in 0..ndim]` and is the canonical
    /// representation for any band whose data has not been sliced. See
    /// `RasterSchema` doc for full semantics.
    pub fn view_type() -> DataType {
        DataType::List(FieldRef::new(Field::new(
            "item",
            DataType::Struct(Fields::from(vec![
                Field::new("source_axis", DataType::Int64, false),
                Field::new("start", DataType::Int64, false),
                Field::new("step", DataType::Int64, false),
                Field::new("steps", DataType::Int64, false),
            ])),
            false,
        )))
    }

    /// Coordinate Reference System (CRS) schema - stores CRS as JSON string (PROJ or WKT format)
    pub fn crs_type() -> DataType {
        DataType::Utf8View
    }

    /// The raster as a plain struct for storage, as `RS_AsStruct` writes it.
    ///
    /// The fields are those of [`Self::fields`], except that each band drops
    /// the in-memory `data` buffer and stores `data_type` as `Int32`, since
    /// table formats such as Iceberg have no unsigned integers. The values
    /// are the same discriminants, so the bits are identical.
    pub fn stored_type() -> DataType {
        let band_fields = Self::band_type_fields()
            .iter()
            .filter(|field| field.name() != column::DATA)
            .map(|field| {
                if field.name() == column::DATATYPE {
                    Arc::new(Field::new(column::DATATYPE, DataType::Int32, false))
                } else {
                    field.clone()
                }
            })
            .collect::<Fields>();
        let bands = DataType::List(FieldRef::new(Field::new(
            column::BAND,
            DataType::Struct(band_fields),
            false,
        )));
        DataType::Struct(
            Self::fields()
                .iter()
                .map(|field| {
                    if field.name() == column::BANDS {
                        Arc::new(Field::new(column::BANDS, bands.clone(), true))
                    } else {
                        field.clone()
                    }
                })
                .collect(),
        )
    }

    /// Checks whether a struct has the stored raster shape, returning the
    /// first difference when it does not.
    ///
    /// A struct matches when it has every field of [`Self::stored_type`] with
    /// the same nesting; fields are matched by name, so their order does not
    /// matter. Nullability is not checked, because writers that know nothing
    /// about rasters often relax it; values are checked row by row instead.
    /// Each leaf accepts the Arrow types a reader may decode it as: any
    /// string type for a string, any binary type for a binary, `Int32` or
    /// `UInt32` for `data_type`, and `List` or `LargeList` for a list.
    ///
    /// Extra fields are allowed when they are nullable, since a later
    /// version of the shape may add optional fields. Two more are allowed
    /// whatever their nullability: the raster's `footprint`, which exists
    /// for file pruning, and a band's in-memory `data` buffer.
    pub fn check_stored_shape(data_type: &DataType) -> Result<(), String> {
        check_shape(data_type, &Self::stored_type(), "", true)
    }

    /// Whether a table column of this type is a stored raster.
    ///
    /// This is [`Self::check_stored_shape`] without the allowance for extra
    /// nullable fields: a struct with a field a raster would drop, at any
    /// level, is some other struct. A `footprint` and a band's `data` are
    /// still accepted.
    pub fn is_stored_column(data_type: &DataType) -> bool {
        check_shape(data_type, &Self::stored_type(), "", false).is_ok()
    }

    fn band_type_fields() -> Fields {
        match Self::band_type() {
            DataType::Struct(fields) => fields,
            _ => unreachable!("the band type is a struct"),
        }
    }
}

/// The raster-level field that holds the raster's footprint in a stored
/// raster struct. It is not part of the in-memory raster.
pub const FOOTPRINT: &str = "footprint";

fn check_shape(
    actual: &DataType,
    expected: &DataType,
    path: &str,
    allow_extra_nullable: bool,
) -> Result<(), String> {
    let at = if path.is_empty() {
        "the struct".to_string()
    } else {
        format!("field '{path}'")
    };
    match expected {
        DataType::Struct(expected_fields) => {
            let DataType::Struct(actual_fields) = actual else {
                return Err(format!("{at} is {actual}, expected a struct"));
            };
            for expected_field in expected_fields {
                let name = expected_field.name();
                let child = join_path(path, name);
                let Some((_, actual_field)) = actual_fields.find(name) else {
                    return Err(format!("field '{child}' is missing"));
                };
                check_shape(
                    actual_field.data_type(),
                    expected_field.data_type(),
                    &child,
                    allow_extra_nullable,
                )?;
            }
            for actual_field in actual_fields {
                let name = actual_field.name();
                if expected_fields.find(name).is_some() {
                    continue;
                }
                let child = join_path(path, name);
                if path == "bands[]" && name == column::DATA && !is_binary(actual_field.data_type())
                {
                    return Err(format!(
                        "field '{child}' is {}, expected a binary type",
                        actual_field.data_type()
                    ));
                }
                let allowed = (allow_extra_nullable && actual_field.is_nullable())
                    || (path.is_empty() && name == FOOTPRINT)
                    || (path == "bands[]"
                        && name == column::DATA
                        && is_binary(actual_field.data_type()));
                if !allowed {
                    return Err(format!(
                        "field '{child}' is not part of the raster struct and is not nullable"
                    ));
                }
            }
            Ok(())
        }
        DataType::List(expected_item) => match actual {
            DataType::List(actual_item) | DataType::LargeList(actual_item) => check_shape(
                actual_item.data_type(),
                expected_item.data_type(),
                &format!("{path}[]"),
                allow_extra_nullable,
            ),
            _ => Err(format!("{at} is {actual}, expected a list")),
        },
        DataType::Utf8 | DataType::Utf8View => {
            if matches!(
                actual,
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ) {
                Ok(())
            } else {
                Err(format!("{at} is {actual}, expected a string"))
            }
        }
        DataType::Binary | DataType::BinaryView => {
            if is_binary(actual) {
                Ok(())
            } else {
                Err(format!("{at} is {actual}, expected a binary"))
            }
        }
        DataType::Int32 => {
            if matches!(actual, DataType::Int32 | DataType::UInt32) {
                Ok(())
            } else {
                Err(format!("{at} is {actual}, expected Int32 or UInt32"))
            }
        }
        _ => {
            if actual == expected {
                Ok(())
            } else {
                Err(format!("{at} is {actual}, expected {expected}"))
            }
        }
    }
}

fn join_path(path: &str, name: &str) -> String {
    if path.is_empty() {
        name.to_string()
    } else {
        format!("{path}.{name}")
    }
}

fn is_binary(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView
    )
}

/// Band data type enumeration for raster bands.
///
/// Only supports basic numeric types.
/// In future versions, consider support for complex types used in
/// radar and other wave-based data.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Copy)]
pub enum BandDataType {
    UInt8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Float64 = 7,
    UInt64 = 8,
    Int64 = 9,
    // Int8 was added after the original 1-7 set (PR #589) and after the
    // 64-bit additions at 8-9. The discriminants are an Arrow-column
    // contract for the `band.data_type` UInt32 column — reordering would
    // silently misinterpret existing raster data, so new variants append.
    Int8 = 10,
}

impl BandDataType {
    /// The minimum representable value of this data type, as the little-endian
    /// bytes of the type itself. Conventionally used as a nodata sentinel when
    /// no explicit nodata is available — never a silent 0, which would be
    /// indistinguishable from real zero-valued pixels. Byte form (rather than
    /// `f64`) so `Int64`/`UInt64` minima stay exact.
    pub fn min_value_le_bytes(&self) -> Vec<u8> {
        match self {
            BandDataType::UInt8 => u8::MIN.to_le_bytes().to_vec(),
            BandDataType::UInt16 => u16::MIN.to_le_bytes().to_vec(),
            BandDataType::UInt32 => u32::MIN.to_le_bytes().to_vec(),
            BandDataType::UInt64 => u64::MIN.to_le_bytes().to_vec(),
            BandDataType::Int8 => i8::MIN.to_le_bytes().to_vec(),
            BandDataType::Int16 => i16::MIN.to_le_bytes().to_vec(),
            BandDataType::Int32 => i32::MIN.to_le_bytes().to_vec(),
            BandDataType::Int64 => i64::MIN.to_le_bytes().to_vec(),
            BandDataType::Float32 => f32::MIN.to_le_bytes().to_vec(),
            BandDataType::Float64 => f64::MIN.to_le_bytes().to_vec(),
        }
    }

    /// Byte size of a single pixel for this data type.
    pub fn byte_size(&self) -> usize {
        match self {
            BandDataType::UInt8 | BandDataType::Int8 => 1,
            BandDataType::UInt16 | BandDataType::Int16 => 2,
            BandDataType::UInt32 | BandDataType::Int32 | BandDataType::Float32 => 4,
            BandDataType::UInt64 | BandDataType::Int64 | BandDataType::Float64 => 8,
        }
    }

    /// Try to convert from a u32 discriminant value.
    pub fn try_from_u32(value: u32) -> Option<Self> {
        match value {
            1 => Some(BandDataType::UInt8),
            2 => Some(BandDataType::UInt16),
            3 => Some(BandDataType::Int16),
            4 => Some(BandDataType::UInt32),
            5 => Some(BandDataType::Int32),
            6 => Some(BandDataType::Float32),
            7 => Some(BandDataType::Float64),
            8 => Some(BandDataType::UInt64),
            9 => Some(BandDataType::Int64),
            10 => Some(BandDataType::Int8),
            _ => None,
        }
    }

    /// Java/Sedona-compatible pixel type name (e.g. `"UNSIGNED_8BITS"`).
    pub fn pixel_type_name(&self) -> &'static str {
        match self {
            BandDataType::UInt8 => "UNSIGNED_8BITS",
            BandDataType::UInt16 => "UNSIGNED_16BITS",
            BandDataType::Int16 => "SIGNED_16BITS",
            BandDataType::Int32 => "SIGNED_32BITS",
            BandDataType::Float32 => "REAL_32BITS",
            BandDataType::Float64 => "REAL_64BITS",
            // Extra types present in Rust but not in Java Sedona
            BandDataType::UInt32 => "UNSIGNED_32BITS",
            BandDataType::UInt64 => "UNSIGNED_64BITS",
            BandDataType::Int64 => "SIGNED_64BITS",
            BandDataType::Int8 => "SIGNED_8BITS",
        }
    }
}

/// Hard-coded column indices for performant access to nested struct fields.
/// These indices must match the exact order defined in the RasterSchema methods.
///
/// Using compile-time constants avoids string lookups and provides type safety
/// when accessing nested struct fields in Arrow arrays.
pub mod raster_indices {
    pub const CRS: usize = 0;
    pub const TRANSFORM: usize = 1;
    pub const SPATIAL_DIMS: usize = 2;
    pub const SPATIAL_SHAPE: usize = 3;
    pub const BANDS: usize = 4;
    pub const FIELD_COUNT: usize = 5;
}

pub mod band_indices {
    pub const NAME: usize = 0;
    pub const DIM_NAMES: usize = 1;
    pub const SOURCE_SHAPE: usize = 2;
    pub const DATA_TYPE: usize = 3;
    pub const NODATA: usize = 4;
    pub const VIEW: usize = 5;
    pub const CODECS: usize = 6;
    pub const CHUNK: usize = 7;
    pub const FILL_VALUE: usize = 8;
    pub const DATA: usize = 9;
    pub const FIELD_COUNT: usize = 10;
}

/// Field indices within the band's `chunk` struct.
pub mod band_chunk_indices {
    pub const URI: usize = 0;
    pub const OFFSET: usize = 1;
    pub const SIZE: usize = 2;
    pub const CONTENT_TYPE: usize = 3;
    pub const CHECKSUM: usize = 4;
    pub const INLINE: usize = 5;
    pub const FIELD_COUNT: usize = 6;
}

/// Field indices within the `view` struct (`(source_axis, start, step, steps)`).
pub mod band_view_indices {
    pub const SOURCE_AXIS: usize = 0;
    pub const START: usize = 1;
    pub const STEP: usize = 2;
    pub const STEPS: usize = 3;
    pub const FIELD_COUNT: usize = 4;
}

/// Column name constants used throughout the raster schema definition.
/// These string constants ensure consistency across schema creation and field access.
pub mod column {
    // Top-level raster fields
    pub const CRS: &str = "crs";
    pub const TRANSFORM: &str = "transform";
    pub const SPATIAL_DIMS: &str = "spatial_dims";
    pub const SPATIAL_SHAPE: &str = "spatial_shape";
    pub const BANDS: &str = "bands";
    pub const BAND: &str = "band";

    // Band fields
    pub const NAME: &str = "name";
    pub const DIM_NAMES: &str = "dim_names";
    pub const SOURCE_SHAPE: &str = "source_shape";
    pub const DATATYPE: &str = "data_type";
    pub const NODATA: &str = "nodata";
    pub const VIEW: &str = "view";
    pub const CODECS: &str = "codecs";
    pub const CHUNK: &str = "chunk";
    pub const FILL_VALUE: &str = "fill_value";
    pub const DATA: &str = "data";

    // Chunk struct fields
    pub const CHUNK_URI: &str = "uri";
    pub const CHUNK_OFFSET: &str = "offset";
    pub const CHUNK_SIZE: &str = "size";
    pub const CHUNK_CONTENT_TYPE: &str = "content_type";
    pub const CHUNK_CHECKSUM: &str = "checksum";
    pub const CHUNK_INLINE: &str = "inline";
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Tests that the top-level raster schema has the expected number and names of fields.
    #[test]
    fn test_raster_schema_fields() {
        let fields = RasterSchema::fields();
        assert_eq!(fields.len(), 5);
        assert_eq!(fields[0].name(), column::CRS);
        assert_eq!(fields[1].name(), column::TRANSFORM);
        assert_eq!(fields[2].name(), column::SPATIAL_DIMS);
        assert_eq!(fields[3].name(), column::SPATIAL_SHAPE);
        assert_eq!(fields[4].name(), column::BANDS);
    }

    /// Comprehensive test to verify all hard-coded indices match the actual schema.
    /// This ensures that performance optimizations using direct index access remain valid
    /// when the schema structure changes.
    #[test]
    fn test_hardcoded_indices_match_schema() {
        // Test raster-level indices
        let raster_fields = RasterSchema::fields();
        assert_eq!(raster_fields.len(), 5, "Expected exactly 5 raster fields");
        assert_eq!(
            raster_fields[raster_indices::CRS].name(),
            column::CRS,
            "Raster CRS index mismatch"
        );
        assert_eq!(
            raster_fields[raster_indices::TRANSFORM].name(),
            column::TRANSFORM,
            "Raster TRANSFORM index mismatch"
        );
        assert_eq!(
            raster_fields[raster_indices::SPATIAL_DIMS].name(),
            column::SPATIAL_DIMS,
            "Raster SPATIAL_DIMS index mismatch"
        );
        assert_eq!(
            raster_fields[raster_indices::SPATIAL_SHAPE].name(),
            column::SPATIAL_SHAPE,
            "Raster SPATIAL_SHAPE index mismatch"
        );
        assert_eq!(
            raster_fields[raster_indices::BANDS].name(),
            column::BANDS,
            "Raster BANDS index mismatch"
        );

        // Test band indices
        let band_type = RasterSchema::band_type();
        if let DataType::Struct(band_fields) = band_type {
            assert_eq!(band_fields.len(), 10, "Expected exactly 10 band fields");
            assert_eq!(band_fields[band_indices::NAME].name(), column::NAME);
            assert_eq!(
                band_fields[band_indices::DIM_NAMES].name(),
                column::DIM_NAMES
            );
            assert_eq!(
                band_fields[band_indices::SOURCE_SHAPE].name(),
                column::SOURCE_SHAPE
            );
            assert_eq!(
                band_fields[band_indices::DATA_TYPE].name(),
                column::DATATYPE
            );
            assert_eq!(band_fields[band_indices::NODATA].name(), column::NODATA);
            assert_eq!(band_fields[band_indices::VIEW].name(), column::VIEW);
            assert!(
                band_fields[band_indices::VIEW].is_nullable(),
                "view field must be nullable — null encodes the identity view"
            );
            assert_eq!(band_fields[band_indices::CODECS].name(), column::CODECS);
            assert_eq!(band_fields[band_indices::CHUNK].name(), column::CHUNK);
            assert_eq!(
                band_fields[band_indices::FILL_VALUE].name(),
                column::FILL_VALUE
            );
            assert_eq!(band_fields[band_indices::DATA].name(), column::DATA);
        } else {
            panic!("Expected Struct type for band");
        }
    }

    #[test]
    fn test_chunk_type_struct_shape() {
        let DataType::Struct(chunk_fields) = RasterSchema::chunk_type() else {
            panic!("Expected Struct type for chunk");
        };
        let expected = [
            (
                band_chunk_indices::URI,
                column::CHUNK_URI,
                DataType::Utf8View,
            ),
            (
                band_chunk_indices::OFFSET,
                column::CHUNK_OFFSET,
                DataType::Int64,
            ),
            (
                band_chunk_indices::SIZE,
                column::CHUNK_SIZE,
                DataType::Int64,
            ),
            (
                band_chunk_indices::CONTENT_TYPE,
                column::CHUNK_CONTENT_TYPE,
                DataType::Utf8View,
            ),
            (
                band_chunk_indices::CHECKSUM,
                column::CHUNK_CHECKSUM,
                DataType::Utf8View,
            ),
            (
                band_chunk_indices::INLINE,
                column::CHUNK_INLINE,
                DataType::BinaryView,
            ),
        ];
        assert_eq!(chunk_fields.len(), band_chunk_indices::FIELD_COUNT);
        for (index, name, data_type) in expected {
            assert_eq!(chunk_fields[index].name(), name);
            assert_eq!(chunk_fields[index].data_type(), &data_type);
            assert!(chunk_fields[index].is_nullable());
        }
    }

    #[test]
    fn test_view_type_struct_shape() {
        // The view struct must have exactly 4 Int64 fields in the order
        // expected by band_view_indices.
        let DataType::List(item_field) = RasterSchema::view_type() else {
            panic!("Expected List type for view");
        };
        let DataType::Struct(view_fields) = item_field.data_type() else {
            panic!("Expected Struct type inside view list");
        };
        assert_eq!(view_fields.len(), 4);
        assert_eq!(
            view_fields[band_view_indices::SOURCE_AXIS].name(),
            "source_axis"
        );
        assert_eq!(view_fields[band_view_indices::START].name(), "start");
        assert_eq!(view_fields[band_view_indices::STEP].name(), "step");
        assert_eq!(view_fields[band_view_indices::STEPS].name(), "steps");
        for f in view_fields.iter() {
            assert_eq!(f.data_type(), &DataType::Int64);
        }
    }

    #[test]
    fn test_band_data_type_byte_size() {
        assert_eq!(BandDataType::UInt8.byte_size(), 1);
        assert_eq!(BandDataType::Int8.byte_size(), 1);
        assert_eq!(BandDataType::UInt16.byte_size(), 2);
        assert_eq!(BandDataType::Int16.byte_size(), 2);
        assert_eq!(BandDataType::UInt32.byte_size(), 4);
        assert_eq!(BandDataType::Int32.byte_size(), 4);
        assert_eq!(BandDataType::Float32.byte_size(), 4);
        assert_eq!(BandDataType::UInt64.byte_size(), 8);
        assert_eq!(BandDataType::Int64.byte_size(), 8);
        assert_eq!(BandDataType::Float64.byte_size(), 8);
    }

    #[test]
    fn test_band_data_type_try_from_u32() {
        assert_eq!(BandDataType::try_from_u32(1), Some(BandDataType::UInt8));
        assert_eq!(BandDataType::try_from_u32(2), Some(BandDataType::UInt16));
        assert_eq!(BandDataType::try_from_u32(3), Some(BandDataType::Int16));
        assert_eq!(BandDataType::try_from_u32(4), Some(BandDataType::UInt32));
        assert_eq!(BandDataType::try_from_u32(5), Some(BandDataType::Int32));
        assert_eq!(BandDataType::try_from_u32(6), Some(BandDataType::Float32));
        assert_eq!(BandDataType::try_from_u32(7), Some(BandDataType::Float64));
        assert_eq!(BandDataType::try_from_u32(8), Some(BandDataType::UInt64));
        assert_eq!(BandDataType::try_from_u32(9), Some(BandDataType::Int64));
        assert_eq!(BandDataType::try_from_u32(10), Some(BandDataType::Int8));
        assert_eq!(BandDataType::try_from_u32(0), None);
        assert_eq!(BandDataType::try_from_u32(11), None);
        assert_eq!(BandDataType::try_from_u32(u32::MAX), None);
    }

    #[test]
    fn test_band_data_type_roundtrip_u32() {
        // Verify that discriminant → try_from_u32 round-trips for all variants
        let all_types = [
            BandDataType::UInt8,
            BandDataType::UInt16,
            BandDataType::Int16,
            BandDataType::UInt32,
            BandDataType::Int32,
            BandDataType::Float32,
            BandDataType::Float64,
            BandDataType::UInt64,
            BandDataType::Int64,
            BandDataType::Int8,
        ];
        for dt in all_types {
            let value = dt as u32;
            assert_eq!(
                BandDataType::try_from_u32(value),
                Some(dt),
                "Round-trip failed for {dt:?} (discriminant {value})"
            );
        }
    }

    #[test]
    fn test_band_data_type_pixel_type_name() {
        assert_eq!(BandDataType::UInt8.pixel_type_name(), "UNSIGNED_8BITS");
        assert_eq!(BandDataType::Int8.pixel_type_name(), "SIGNED_8BITS");
        assert_eq!(BandDataType::UInt16.pixel_type_name(), "UNSIGNED_16BITS");
        assert_eq!(BandDataType::Int16.pixel_type_name(), "SIGNED_16BITS");
        assert_eq!(BandDataType::UInt32.pixel_type_name(), "UNSIGNED_32BITS");
        assert_eq!(BandDataType::Int32.pixel_type_name(), "SIGNED_32BITS");
        assert_eq!(BandDataType::Float32.pixel_type_name(), "REAL_32BITS");
        assert_eq!(BandDataType::UInt64.pixel_type_name(), "UNSIGNED_64BITS");
        assert_eq!(BandDataType::Int64.pixel_type_name(), "SIGNED_64BITS");
        assert_eq!(BandDataType::Float64.pixel_type_name(), "REAL_64BITS");
    }

    #[test]
    fn stored_shape_accepts_the_stored_and_in_memory_layouts() {
        assert_eq!(
            RasterSchema::check_stored_shape(&RasterSchema::stored_type()),
            Ok(())
        );
        // The in-memory storage struct, with its `data` buffer and UInt32
        // data_type, has the shape too.
        assert_eq!(
            RasterSchema::check_stored_shape(&DataType::Struct(RasterSchema::fields())),
            Ok(())
        );
    }

    #[test]
    fn stored_shape_accepts_the_types_a_table_reader_decodes() {
        // What an Iceberg or Parquet reader that knows nothing of SedonaDB
        // hands back: plain strings and binaries, large lists with their own
        // item names, nullable fields, the footprint, an unknown optional
        // field, and the fields in another order.
        let string_list =
            DataType::LargeList(FieldRef::new(Field::new("element", DataType::Utf8, true)));
        let long_list =
            DataType::LargeList(FieldRef::new(Field::new("element", DataType::Int64, true)));
        let chunk = DataType::Struct(Fields::from(vec![
            Field::new("inline", DataType::LargeBinary, true),
            Field::new("checksum", DataType::Utf8, true),
            Field::new("content_type", DataType::Utf8, true),
            Field::new("size", DataType::Int64, true),
            Field::new("offset", DataType::Int64, true),
            Field::new("uri", DataType::LargeUtf8, true),
        ]));
        let view = DataType::List(FieldRef::new(Field::new(
            "element",
            DataType::Struct(Fields::from(vec![
                Field::new("steps", DataType::Int64, true),
                Field::new("step", DataType::Int64, true),
                Field::new("start", DataType::Int64, true),
                Field::new("source_axis", DataType::Int64, true),
            ])),
            true,
        )));
        let band = DataType::Struct(Fields::from(vec![
            Field::new("fill_value", DataType::Binary, true),
            Field::new("chunk", chunk, true),
            Field::new("codecs", DataType::Utf8, true),
            Field::new("view", view, true),
            Field::new("nodata", DataType::Binary, true),
            Field::new("data_type", DataType::Int32, true),
            Field::new("source_shape", long_list.clone(), true),
            Field::new("dim_names", string_list.clone(), true),
            Field::new("name", DataType::Utf8, true),
        ]));
        let raster = DataType::Struct(Fields::from(vec![
            Field::new("footprint", DataType::Binary, false),
            Field::new(
                "bands",
                DataType::List(FieldRef::new(Field::new("element", band, true))),
                true,
            ),
            Field::new("spatial_shape", long_list, true),
            Field::new("spatial_dims", string_list, true),
            Field::new(
                "transform",
                DataType::List(FieldRef::new(Field::new(
                    "element",
                    DataType::Float64,
                    true,
                ))),
                true,
            ),
            Field::new("crs", DataType::Utf8, true),
            Field::new("acquired", DataType::Utf8, true),
        ]));
        assert_eq!(RasterSchema::check_stored_shape(&raster), Ok(()));
    }

    #[test]
    fn stored_shape_names_the_first_difference() {
        let DataType::Struct(fields) = RasterSchema::stored_type() else {
            unreachable!()
        };

        let without_crs = DataType::Struct(
            fields
                .iter()
                .filter(|field| field.name() != column::CRS)
                .cloned()
                .collect(),
        );
        assert_eq!(
            RasterSchema::check_stored_shape(&without_crs),
            Err("field 'crs' is missing".to_string())
        );

        let int_data = DataType::Struct(
            fields
                .iter()
                .map(|field| {
                    if field.name() != column::BANDS {
                        return field.clone();
                    }
                    let DataType::List(item) = field.data_type() else {
                        unreachable!()
                    };
                    let DataType::Struct(band_fields) = item.data_type() else {
                        unreachable!()
                    };
                    let mut band_fields = band_fields.iter().cloned().collect::<Vec<_>>();
                    band_fields.push(Arc::new(Field::new(column::DATA, DataType::Int32, true)));
                    Arc::new(Field::new(
                        column::BANDS,
                        DataType::List(Arc::new(Field::new(
                            item.name(),
                            DataType::Struct(band_fields.into()),
                            item.is_nullable(),
                        ))),
                        field.is_nullable(),
                    ))
                })
                .collect(),
        );
        assert_eq!(
            RasterSchema::check_stored_shape(&int_data),
            Err("field 'bands[].data' is Int32, expected a binary type".to_string())
        );

        let float_transform = DataType::Struct(
            fields
                .iter()
                .map(|field| {
                    if field.name() == column::TRANSFORM {
                        Arc::new(Field::new(
                            column::TRANSFORM,
                            DataType::List(FieldRef::new(Field::new(
                                "item",
                                DataType::Float32,
                                false,
                            ))),
                            false,
                        ))
                    } else {
                        field.clone()
                    }
                })
                .collect(),
        );
        assert_eq!(
            RasterSchema::check_stored_shape(&float_transform),
            Err("field 'transform[]' is Float32, expected Float64".to_string())
        );

        let with_required_extra = DataType::Struct(
            fields
                .iter()
                .cloned()
                .chain([Arc::new(Field::new("tile_id", DataType::Int64, false))])
                .collect(),
        );
        assert_eq!(
            RasterSchema::check_stored_shape(&with_required_extra),
            Err("field 'tile_id' is not part of the raster struct and is not nullable".to_string())
        );

        // A nullable one is fine for a struct someone calls a raster, but does
        // not make a table column a raster.
        let with_extra = |name: &str| {
            let extra = Arc::new(Field::new(name, DataType::Binary, true));
            DataType::Struct(fields.iter().cloned().chain([extra]).collect())
        };
        assert_eq!(
            RasterSchema::check_stored_shape(&with_extra("cloud_cover")),
            Ok(())
        );
        assert!(!RasterSchema::is_stored_column(&with_extra("cloud_cover")));
        assert!(RasterSchema::is_stored_column(&with_extra(FOOTPRINT)));
        assert!(RasterSchema::is_stored_column(&RasterSchema::stored_type()));
        assert!(RasterSchema::is_stored_column(&DataType::Struct(
            RasterSchema::fields()
        )));

        assert_eq!(
            RasterSchema::check_stored_shape(&DataType::Utf8),
            Err("the struct is Utf8, expected a struct".to_string())
        );
    }
}
