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

//! `RS_EnsureContiguous(raster) -> raster` — synchronous scalar UDF that
//! materializes strided in-database band views into packed row-major
//! (C-order) buffers with canonical identity views, so downstream kernels that
//! require contiguous bytes can borrow them zero-copy via
//! [`NdBuffer::as_contiguous`](sedona_raster::traits::NdBuffer::as_contiguous).
//!
//! Each band takes one of three paths:
//!
//! - a contiguous in-database band (including a contiguous *non-identity*
//!   view such as an outer-axis slice) passes through zero-copy with its view
//!   intact;
//! - a strided in-database band (e.g. inner-axis crop, stepped slice,
//!   transpose, reverse, or broadcast) is materialized into a caller-managed
//!   scratch buffer reused across rows and written as a packed identity-view
//!   band over its visible shape;
//! - an out-of-database band has no loaded bytes to repack and passes through
//!   unchanged.
//!
//! When every row in a batch already satisfies the contiguous precondition (no
//! strided in-database bands), the input array is returned as-is without
//! rebuilding the raster struct array.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, StructArray};
use arrow_schema::{DataType, FieldRef};
use datafusion_common::{Result, plan_err};
use datafusion_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use sedona_common::{sedona_internal_datafusion_err, sedona_internal_err};
use sedona_raster::array::RasterStructArray;
use sedona_raster::builder::{RasterBuilder, RasterOverrides, StartBandArgs};
use sedona_raster::traits::{BandOverrides, RasterRef};

/// `SedonaScalarUDF` metadata key marking a UDF whose kernels require
/// contiguous band bytes (e.g. calling [`NdBuffer::as_contiguous`]). A raster
/// function sets it (value `"true"`) via `with_metadata`; the
/// `EnsureLoadedOptimizerRule` keys off it to wrap raster arguments with
/// `RS_EnsureContiguous`.
///
/// This crate owns the key. The optimizer rule lives in
/// `sedona-query-planner`, which cannot depend on this crate, so it carries a
/// duplicate of the same string literal — keep the two in sync.
pub const NEEDS_CONTIGUOUS_METADATA_KEY: &str = "needs_contiguous";

/// Synchronous scalar UDF that materializes strided in-database bands into
/// packed row-major layout. Stateless and session-agnostic.
#[derive(Debug)]
pub struct RsEnsureContiguous {
    signature: Signature,
}

impl Default for RsEnsureContiguous {
    fn default() -> Self {
        Self::new()
    }
}

impl RsEnsureContiguous {
    pub fn new() -> Self {
        Self {
            // `any(1, ...)` accepts whatever single-arg type the caller
            // passes; we validate that the argument is a Raster Struct in
            // `return_field_from_args` and at runtime.
            //
            // `Stable` (not `Volatile`) so DataFusion's CSE pass can
            // deduplicate identical `RS_EnsureContiguous(col)` calls injected
            // by the optimizer rule, matching `RS_EnsureLoaded`.
            signature: Signature::any(1, Volatility::Stable),
        }
    }
}

// One RsEnsureContiguous per session by construction — equality and hash are
// by identity (i.e. by name). DataFusion needs these to deduplicate
// `ScalarUDF` instances in the function registry; the struct holds no
// per-session state of its own.
impl PartialEq for RsEnsureContiguous {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for RsEnsureContiguous {}
impl Hash for RsEnsureContiguous {
    fn hash<H: Hasher>(&self, state: &mut H) {
        "rs_ensurecontiguous".hash(state);
    }
}

impl ScalarUDFImpl for RsEnsureContiguous {
    fn name(&self) -> &str {
        "rs_ensurecontiguous"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        // Never called in practice — `return_field_from_args` below is the
        // authoritative output-type source and carries the raster extension
        // metadata that a bare `DataType` would drop.
        sedona_internal_err!(
            "RS_EnsureContiguous::return_type should not be called; \
             return_field_from_args is authoritative"
        )
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        // Identity on schema: return the input field verbatim so its
        // `"sedona.raster"` extension metadata survives.
        if args.arg_fields.len() != 1 {
            return plan_err!(
                "RS_EnsureContiguous expects exactly one argument, got {}",
                args.arg_fields.len()
            );
        }
        let field = &args.arg_fields[0];
        if !matches!(field.data_type(), DataType::Struct(_)) {
            return plan_err!(
                "RS_EnsureContiguous expects a Raster (Struct) argument, got {}",
                field.data_type()
            );
        }
        Ok(Arc::clone(field))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.args.len() != 1 {
            return sedona_internal_err!("RS_EnsureContiguous() expects a single argument");
        }
        let input_array = args.args[0].to_array(args.number_rows)?;
        let output = ensure_contiguous(&input_array)?;
        Ok(ColumnarValue::Array(output))
    }
}

/// True if any in-database band of any non-null row in `rasters` has a
/// non-contiguous view.
fn has_strided_indb_band(rasters: &RasterStructArray<'_>) -> Result<bool> {
    for raster_idx in 0..rasters.len() {
        if rasters.is_null(raster_idx) {
            continue;
        }
        let raster = rasters.get(raster_idx).map_err(|e| {
            sedona_internal_datafusion_err!(
                "RS_EnsureContiguous: bad input raster row {raster_idx}: {e}"
            )
        })?;
        for band_idx in 0..raster.num_bands() {
            let band = raster.band(band_idx).map_err(|e| {
                sedona_internal_datafusion_err!(
                    "RS_EnsureContiguous: bad input band ({raster_idx},{band_idx}): {e}"
                )
            })?;
            if band.is_indb() {
                let ndb = band.nd_buffer().map_err(|e| {
                    sedona_internal_datafusion_err!(
                        "RS_EnsureContiguous: nd_buffer failed at ({raster_idx},{band_idx}): {e}"
                    )
                })?;
                if !ndb.is_contiguous() {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Materialize strided in-database bands in `input_array` into packed
/// row-major identity-view bands. If no band in the batch is strided, returns
/// `input_array` zero-copy.
fn ensure_contiguous(input_array: &ArrayRef) -> Result<ArrayRef> {
    let input_struct = input_array
        .as_any()
        .downcast_ref::<StructArray>()
        .ok_or_else(|| {
            sedona_internal_datafusion_err!(
                "RS_EnsureContiguous: expected StructArray input, got {:?}",
                input_array.data_type()
            )
        })?;

    let rasters = RasterStructArray::try_new(input_struct)?;
    if !has_strided_indb_band(&rasters)? {
        return Ok(Arc::clone(input_array));
    }

    let mut builder = RasterBuilder::new(rasters.len());
    // Reused across every strided band in the batch so materialization avoids
    // per-row heap allocations.
    let mut scratch = Vec::new();

    for raster_idx in 0..rasters.len() {
        if rasters.is_null(raster_idx) {
            builder.append_null().map_err(|e| {
                sedona_internal_datafusion_err!("RS_EnsureContiguous: append_null failed: {e}")
            })?;
            continue;
        }

        let raster = rasters.get(raster_idx).map_err(|e| {
            sedona_internal_datafusion_err!(
                "RS_EnsureContiguous: bad input raster row {raster_idx}: {e}"
            )
        })?;

        builder
            .start_raster_from(&raster, RasterOverrides::default())
            .map_err(|e| {
                sedona_internal_datafusion_err!(
                    "RS_EnsureContiguous: start_raster_from failed at row {raster_idx}: {e}"
                )
            })?;

        for band_idx in 0..raster.num_bands() {
            let band = raster.band(band_idx).map_err(|e| {
                sedona_internal_datafusion_err!(
                    "RS_EnsureContiguous: bad input band ({raster_idx},{band_idx}): {e}"
                )
            })?;

            if band.is_indb() {
                let ndb = band.nd_buffer().map_err(|e| {
                    sedona_internal_datafusion_err!(
                        "RS_EnsureContiguous: nd_buffer failed at ({raster_idx},{band_idx}): {e}"
                    )
                })?;
                if ndb.is_contiguous() {
                    // Contiguous in-database band (including contiguous
                    // non-identity views such as outer-axis slices): pass
                    // through zero-copy with view intact.
                    band.copy_into(&mut builder, BandOverrides::default())
                        .map_err(|e| {
                            sedona_internal_datafusion_err!(
                                "RS_EnsureContiguous: contiguous passthrough failed at \
                                 ({raster_idx},{band_idx}): {e}"
                            )
                        })?;
                    builder.finish_band().map_err(|e| {
                        sedona_internal_datafusion_err!(
                            "RS_EnsureContiguous: finish_band failed at ({raster_idx},{band_idx}): {e}"
                        )
                    })?;
                } else {
                    // Strided in-database band: materialize visible elements in
                    // C-order into reusable scratch and emit an identity-view
                    // band over the visible shape.
                    ndb.materialize_into(&mut scratch).map_err(|e| {
                        sedona_internal_datafusion_err!(
                            "RS_EnsureContiguous: materialize failed at ({raster_idx},{band_idx}): {e}"
                        )
                    })?;
                    let dim_names = band.dim_names();
                    builder
                        .start_band(StartBandArgs {
                            name: band.name(),
                            nodata: band.nodata(),
                            outdb_uri: band.outdb_uri(),
                            outdb_format: band.outdb_format(),
                            ..StartBandArgs::new(&dim_names, band.shape(), band.data_type())
                        })
                        .map_err(|e| {
                            sedona_internal_datafusion_err!(
                                "RS_EnsureContiguous: start_band failed at ({raster_idx},{band_idx}): {e}"
                            )
                        })?;
                    builder.band_data_writer().append_value(&scratch);
                    builder.finish_band().map_err(|e| {
                        sedona_internal_datafusion_err!(
                            "RS_EnsureContiguous: finish_band failed at ({raster_idx},{band_idx}): {e}"
                        )
                    })?;
                }
            } else {
                // OutDb band: no bytes to repack; pass through unchanged.
                band.copy_into(&mut builder, BandOverrides::default())
                    .map_err(|e| {
                        sedona_internal_datafusion_err!(
                            "RS_EnsureContiguous: outdb passthrough failed at \
                             ({raster_idx},{band_idx}): {e}"
                        )
                    })?;
                builder.finish_band().map_err(|e| {
                    sedona_internal_datafusion_err!(
                        "RS_EnsureContiguous: finish_band failed at ({raster_idx},{band_idx}): {e}"
                    )
                })?;
            }
        }

        builder.finish_raster().map_err(|e| {
            sedona_internal_datafusion_err!(
                "RS_EnsureContiguous: finish_raster failed at row {raster_idx}: {e}"
            )
        })?;
    }

    let finished = builder.finish().map_err(|e| {
        sedona_internal_datafusion_err!("RS_EnsureContiguous: builder finish failed: {e}")
    })?;
    Ok(Arc::new(finished))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::Field;
    use datafusion_common::config::ConfigOptions;
    use sedona_raster::view_entries::{ViewEntries, ViewEntry};
    use sedona_schema::datatypes::SedonaType;
    use sedona_schema::raster::BandDataType;

    fn raster_field(name: &str) -> FieldRef {
        Arc::new(SedonaType::Raster.to_storage_field(name, true).unwrap())
    }

    fn invoke(array: ArrayRef) -> ArrayRef {
        let udf = RsEnsureContiguous::new();
        let num_rows = array.len();
        let field = raster_field("rast");
        let out = udf
            .invoke_with_args(ScalarFunctionArgs {
                args: vec![ColumnarValue::Array(array)],
                arg_fields: vec![Arc::clone(&field)],
                number_rows: num_rows,
                return_field: field,
                config_options: Arc::new(ConfigOptions::default()),
            })
            .unwrap();
        match out {
            ColumnarValue::Array(arr) => arr,
            ColumnarValue::Scalar(_) => panic!("expected Array output"),
        }
    }

    #[test]
    fn udf_signature_and_schema() {
        let udf = RsEnsureContiguous::new();
        assert_eq!(udf.name(), "rs_ensurecontiguous");
        assert_eq!(udf.signature().volatility, Volatility::Stable);

        let field = raster_field("rast");
        let ret = udf
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[Arc::clone(&field)],
                scalar_arguments: &[None],
            })
            .unwrap();
        assert_eq!(ret, field);
        assert!(matches!(
            SedonaType::from_storage_field(&ret),
            Ok(SedonaType::Raster)
        ));

        // Rejects non-struct input
        let int_field = Arc::new(Field::new("x", DataType::Int32, true));
        assert!(
            udf.return_field_from_args(ReturnFieldArgs {
                arg_fields: &[int_field],
                scalar_arguments: &[None],
            })
            .is_err()
        );

        // Rejects wrong arity
        assert!(
            udf.return_field_from_args(ReturnFieldArgs {
                arg_fields: &[],
                scalar_arguments: &[],
            })
            .is_err()
        );
    }

    #[test]
    fn contiguous_batch_fast_path_is_zero_copy() {
        // Row 0: identity 2x2 UInt8 band.
        // Row 1: outer-axis slice over [t=3, y=2, x=2] taking t=1..3 (contiguous non-identity).
        let mut builder = RasterBuilder::new(2);

        builder
            .start_raster_nd(&[0.0, 1.0, 0.0, 2.0, 0.0, -1.0], &["y", "x"], &[2, 2], None)
            .unwrap();
        builder
            .start_band(StartBandArgs::new(
                &["y", "x"],
                &[2, 2],
                BandDataType::UInt8,
            ))
            .unwrap();
        builder.band_data_writer().append_value([1u8, 2, 3, 4]);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();

        let outer_view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 1,
                step: 1,
                steps: 2,
            },
            ViewEntry {
                source_axis: 1,
                start: 0,
                step: 1,
                steps: 2,
            },
            ViewEntry {
                source_axis: 2,
                start: 0,
                step: 1,
                steps: 2,
            },
        ]);
        let src_3d: Vec<u8> = (0..12).collect();
        builder
            .start_raster_nd(&[0.0, 1.0, 0.0, 2.0, 0.0, -1.0], &["y", "x"], &[2, 2], None)
            .unwrap();
        builder
            .start_band(StartBandArgs {
                view: Some(&outer_view),
                ..StartBandArgs::new(&["t", "y", "x"], &[3, 2, 2], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value(&src_3d);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();

        let input: ArrayRef = Arc::new(builder.finish().unwrap());
        let output = invoke(Arc::clone(&input));
        assert!(
            Arc::ptr_eq(&input, &output),
            "already-contiguous batch should return input ArrayRef zero-copy"
        );

        // Verify row 1's outer-axis slice view is still intact and contiguous.
        let out_struct = output.as_any().downcast_ref::<StructArray>().unwrap();
        let rasters = RasterStructArray::try_new(out_struct).unwrap();
        let r1 = rasters.get(1).unwrap();
        let band1 = r1.band(0).unwrap();
        assert!(!band1.view().is_identity(&[3, 2, 2]));
        assert_eq!(
            band1.nd_buffer().unwrap().as_contiguous().unwrap(),
            &src_3d[4..12]
        );
    }

    #[test]
    fn strided_views_materialize_to_packed_identity() {
        // Row 0: inner-axis crop (2x2 tile from 4x4 source, like RS_LazyTile).
        // Row 1: transposed 2x3 -> 3x2 view with band name, nodata, and CRS.
        // Row 2: stepped slice (step=2 along x and y) + negative reverse stride.
        // Row 3: broadcast view (step=0 along y).
        let mut builder = RasterBuilder::new(4);

        // Row 0: 4x4 source, crop y=1..3, x=1..3 -> [5, 6, 9, 10]
        let src4x4: Vec<u8> = (0..16).collect();
        let crop_view = ViewEntries::new(vec![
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
        ]);
        builder
            .start_raster_nd(
                &[10.0, 1.0, 0.0, 20.0, 0.0, -1.0],
                &["y", "x"],
                &[2, 2],
                Some("EPSG:4326"),
            )
            .unwrap();
        builder
            .start_band(StartBandArgs {
                name: Some("crop"),
                nodata: Some(&[255u8]),
                view: Some(&crop_view),
                ..StartBandArgs::new(&["y", "x"], &[4, 4], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value(&src4x4);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();

        // Row 1: 2x3 source [[0,1,2],[3,4,5]], transposed to 3x2 [[0,3],[1,4],[2,5]]
        let src2x3: Vec<u8> = (0..6).collect();
        let transpose_view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 1,
                start: 0,
                step: 1,
                steps: 3,
            },
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 2,
            },
        ]);
        builder
            .start_raster_nd(
                &[0.0, 1.0, 0.0, 3.0, 0.0, -1.0],
                &["y", "x"],
                &[3, 2],
                Some("EPSG:3857"),
            )
            .unwrap();
        builder
            .start_band(StartBandArgs {
                name: Some("transposed"),
                nodata: Some(&[0u8]),
                view: Some(&transpose_view),
                ..StartBandArgs::new(&["y", "x"], &[2, 3], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value(&src2x3);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();

        // Row 2: 4x4 source, y reversed (start=3, step=-2, steps=2 -> rows 3, 1),
        // x stepped (start=0, step=2, steps=2 -> cols 0, 2) -> [12, 14, 4, 6]
        let stepped_rev_view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 3,
                step: -2,
                steps: 2,
            },
            ViewEntry {
                source_axis: 1,
                start: 0,
                step: 2,
                steps: 2,
            },
        ]);
        builder
            .start_raster_nd(&[0.0, 1.0, 0.0, 2.0, 0.0, -1.0], &["y", "x"], &[2, 2], None)
            .unwrap();
        builder
            .start_band(StartBandArgs {
                view: Some(&stepped_rev_view),
                ..StartBandArgs::new(&["y", "x"], &[4, 4], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value(&src4x4);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();

        // Row 3: broadcast 1x3 source [10, 20, 30] to 2x3
        let broadcast_view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 0,
                steps: 2,
            },
            ViewEntry {
                source_axis: 1,
                start: 0,
                step: 1,
                steps: 3,
            },
        ]);
        builder
            .start_raster_nd(&[0.0, 1.0, 0.0, 2.0, 0.0, -1.0], &["y", "x"], &[2, 3], None)
            .unwrap();
        builder
            .start_band(StartBandArgs {
                view: Some(&broadcast_view),
                ..StartBandArgs::new(&["y", "x"], &[1, 3], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value([10u8, 20, 30]);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();

        let input: ArrayRef = Arc::new(builder.finish().unwrap());
        let output = invoke(input);
        let out_struct = output.as_any().downcast_ref::<StructArray>().unwrap();
        let rasters = RasterStructArray::try_new(out_struct).unwrap();

        // Row 0
        let r0 = rasters.get(0).unwrap();
        assert_eq!(r0.crs(), Some("EPSG:4326"));
        assert_eq!(r0.transform(), &[10.0, 1.0, 0.0, 20.0, 0.0, -1.0]);
        let b0 = r0.band(0).unwrap();
        assert_eq!(b0.name(), Some("crop"));
        assert_eq!(b0.nodata(), Some(&[255u8][..]));
        assert_eq!(b0.raw_source_shape(), &[2, 2]);
        assert!(b0.view().is_identity(&[2, 2]));
        assert_eq!(
            b0.nd_buffer().unwrap().as_contiguous().unwrap(),
            &[5, 6, 9, 10]
        );

        // Row 1
        let r1 = rasters.get(1).unwrap();
        assert_eq!(r1.crs(), Some("EPSG:3857"));
        let b1 = r1.band(0).unwrap();
        assert_eq!(b1.name(), Some("transposed"));
        assert_eq!(b1.nodata(), Some(&[0u8][..]));
        assert_eq!(b1.raw_source_shape(), &[3, 2]);
        assert!(b1.view().is_identity(&[3, 2]));
        assert_eq!(
            b1.nd_buffer().unwrap().as_contiguous().unwrap(),
            &[0, 3, 1, 4, 2, 5]
        );

        // Row 2
        let r2 = rasters.get(2).unwrap();
        let b2 = r2.band(0).unwrap();
        assert_eq!(b2.raw_source_shape(), &[2, 2]);
        assert!(b2.view().is_identity(&[2, 2]));
        assert_eq!(
            b2.nd_buffer().unwrap().as_contiguous().unwrap(),
            &[12, 14, 4, 6]
        );

        // Row 3
        let r3 = rasters.get(3).unwrap();
        let b3 = r3.band(0).unwrap();
        assert_eq!(b3.raw_source_shape(), &[2, 3]);
        assert!(b3.view().is_identity(&[2, 3]));
        assert_eq!(
            b3.nd_buffer().unwrap().as_contiguous().unwrap(),
            &[10, 20, 30, 10, 20, 30]
        );

        // Second pass hits the zero-copy fast path.
        let second = invoke(Arc::clone(&output));
        assert!(Arc::ptr_eq(&output, &second));
    }

    #[test]
    fn mixed_batch_preserves_null_empty_outdb_and_contiguous_zero_copy() {
        let mut builder = RasterBuilder::new(4);

        // Row 0: null
        builder.append_null().unwrap();

        // Row 1: empty (0 bands)
        builder
            .start_raster_nd(&[0.0, 1.0, 0.0, 0.0, 0.0, -1.0], &["y", "x"], &[0, 0], None)
            .unwrap();
        builder.finish_raster().unwrap();

        // Row 2: multi-band raster with [contiguous InDb, strided InDb, OutDb]
        let contig_data: Vec<u8> = (0..16).collect();
        let crop_view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 0,
                step: 1,
                steps: 2,
            },
            ViewEntry {
                source_axis: 1,
                start: 1,
                step: 1,
                steps: 2,
            },
        ]);
        builder
            .start_raster_nd(&[0.0, 1.0, 0.0, 2.0, 0.0, -1.0], &["y", "x"], &[2, 2], None)
            .unwrap();
        // Band 0: contiguous InDb (2x2)
        builder
            .start_band(StartBandArgs {
                name: Some("contig"),
                ..StartBandArgs::new(&["y", "x"], &[2, 2], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value(&contig_data[0..4]);
        builder.finish_band().unwrap();
        // Band 1: strided InDb (2x2 crop of 4x4) -> [1, 2, 5, 6]
        builder
            .start_band(StartBandArgs {
                name: Some("strided"),
                view: Some(&crop_view),
                ..StartBandArgs::new(&["y", "x"], &[4, 4], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value(&contig_data);
        builder.finish_band().unwrap();
        // Band 2: OutDb (empty bytes, URI preserved)
        builder
            .start_band(StartBandArgs {
                name: Some("outdb"),
                outdb_uri: Some("file:///tmp/example.tif#band=1"),
                outdb_format: Some("gdal"),
                ..StartBandArgs::new(&["y", "x"], &[2, 2], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value([]);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();

        // Row 3: pure contiguous InDb (larger than 12 bytes so BinaryView uses out-of-line buffer)
        let big_data: Vec<u8> = (0..64).collect();
        builder
            .start_raster_nd(&[0.0, 1.0, 0.0, 8.0, 0.0, -1.0], &["y", "x"], &[8, 8], None)
            .unwrap();
        builder
            .start_band(StartBandArgs::new(
                &["y", "x"],
                &[8, 8],
                BandDataType::UInt8,
            ))
            .unwrap();
        builder.band_data_writer().append_value(&big_data);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();

        let input: ArrayRef = Arc::new(builder.finish().unwrap());
        let in_struct = input.as_any().downcast_ref::<StructArray>().unwrap();
        let in_rasters = RasterStructArray::try_new(in_struct).unwrap();
        let in_big_ptr = in_rasters
            .get(3)
            .unwrap()
            .band(0)
            .unwrap()
            .nd_buffer()
            .unwrap()
            .as_contiguous()
            .unwrap()
            .as_ptr();

        let output = invoke(Arc::clone(&input));
        assert!(!Arc::ptr_eq(&input, &output));

        let out_struct = output.as_any().downcast_ref::<StructArray>().unwrap();
        let out_rasters = RasterStructArray::try_new(out_struct).unwrap();
        assert_eq!(out_rasters.len(), 4);
        assert!(out_rasters.is_null(0));
        assert_eq!(out_rasters.get(1).unwrap().num_bands(), 0);

        let r2 = out_rasters.get(2).unwrap();
        assert_eq!(r2.num_bands(), 3);
        assert_eq!(
            r2.band(0)
                .unwrap()
                .nd_buffer()
                .unwrap()
                .as_contiguous()
                .unwrap(),
            &[0, 1, 2, 3]
        );
        let r2_b1 = r2.band(1).unwrap();
        assert!(r2_b1.view().is_identity(&[2, 2]));
        assert_eq!(
            r2_b1.nd_buffer().unwrap().as_contiguous().unwrap(),
            &[1, 2, 5, 6]
        );
        let r2_b2 = r2.band(2).unwrap();
        assert!(!r2_b2.is_indb());
        assert_eq!(r2_b2.outdb_uri(), Some("file:///tmp/example.tif#band=1"));
        assert_eq!(r2_b2.outdb_format(), Some("gdal"));

        // Row 3's >12-byte contiguous buffer is shared zero-copy (same data pointer).
        let out_big_ptr = out_rasters
            .get(3)
            .unwrap()
            .band(0)
            .unwrap()
            .nd_buffer()
            .unwrap()
            .as_contiguous()
            .unwrap()
            .as_ptr();
        assert_eq!(
            in_big_ptr, out_big_ptr,
            "contiguous band in a mixed batch must share its backing buffer zero-copy"
        );
    }
}
