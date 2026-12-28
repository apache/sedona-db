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

use arrow_array::{Array, builder::BinaryBuilder};
use arrow_schema::DataType;
use datafusion_common::{
    cast::{as_int64_array, as_string_view_array},
    error::{DataFusionError, Result},
};
use datafusion_expr::{ColumnarValue, Volatility};
use sedona_expr::scalar_udf::{SedonaScalarKernel, SedonaScalarUDF};
use sedona_geometry::{
    interval::{Interval, IntervalTrait, WraparoundInterval},
    wkb_factory::{write_wkb_point, write_wkb_polygon},
};
use sedona_schema::{
    datatypes::{SedonaType, WKB_GEOMETRY},
    matchers::ArgMatcher,
};

use crate::{
    executor::WkbExecutor,
    st_envelope::write_envelope,
    st_geohash::{BASE32, precision_as_int64},
};

/// Construct the envelope of a GeoHash cell.
pub fn st_geomfromgeohash_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_geomfromgeohash",
        vec![Arc::new(GeoHashDecoder::Cell)],
        Volatility::Immutable,
    )
}

/// Construct the center point of a GeoHash cell.
pub fn st_pointfromgeohash_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_pointfromgeohash",
        vec![Arc::new(GeoHashDecoder::Center)],
        Volatility::Immutable,
    )
}

#[derive(Debug)]
enum GeoHashDecoder {
    Cell,
    Center,
}

impl SedonaScalarKernel for GeoHashDecoder {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        let mut matchers = vec![ArgMatcher::is_string()];
        if args.len() == 2 {
            matchers.push(ArgMatcher::is_integer());
        }
        ArgMatcher::new(matchers, WKB_GEOMETRY).match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        let executor = WkbExecutor::new(arg_types, args);
        let len = executor.num_iterations();
        let hashes = args[0].cast_to(&DataType::Utf8View, None)?.to_array(len)?;
        let precision = args
            .get(1)
            .map(|arg| precision_as_int64(arg, len))
            .transpose()?;
        let precision = precision.as_deref().map(as_int64_array).transpose()?;
        let item_bytes = match self {
            Self::Center => 21, // WKB header and one XY pair
            Self::Cell => 93,   // WKB header, two counts and five XY pairs
        };
        let mut builder = BinaryBuilder::with_capacity(len, item_bytes * len);

        for (i, hash) in as_string_view_array(&hashes)?.iter().enumerate() {
            // Like Apache Sedona, return NULL for negative precision or an invalid prefix.
            // PostGIS instead decodes the full hash for negative precision and errors on bad input.
            let limit = match precision {
                Some(values) if !values.is_null(i) => {
                    let value = values.value(i);
                    if value < 0 {
                        builder.append_null();
                        continue;
                    }
                    usize::try_from(value).unwrap_or(usize::MAX)
                }
                _ => usize::MAX, // Omitted or NULL precision selects the full hash.
            };
            let Some([west, south, east, north]) = hash.and_then(|s| decode_cell(s, limit)) else {
                builder.append_null();
                continue;
            };

            match self {
                Self::Center => {
                    write_wkb_point(&mut builder, (west.midpoint(east), south.midpoint(north)))
                }
                Self::Cell if west == east || south == north => {
                    write_envelope(
                        &WraparoundInterval::new(west, east),
                        &Interval::new(south, north),
                        &mut builder,
                    )?;
                    Ok(())
                }
                Self::Cell => write_wkb_polygon(
                    &mut builder,
                    [
                        (west, south),
                        (west, north),
                        (east, north),
                        (east, south),
                        (west, south),
                    ]
                    .into_iter(),
                ),
            }
            .map_err(|e| DataFusionError::External(e.into()))?;
            builder.append_value([]);
        }

        executor.finish(Arc::new(builder.finish()))
    }
}

/// Each bit halves the current interval, alternating longitude and latitude.
/// Five bits per character means the starting axis flips on each character.
fn decode_cell(hash: &str, limit: usize) -> Option<[f64; 4]> {
    let mut bounds = [-180.0_f64, -90.0, 180.0, 90.0];
    let mut axis = 0;
    for byte in hash.bytes().take(limit) {
        let value = BASE32.binary_search(&byte.to_ascii_lowercase()).ok()?;
        for bit in (0..5).rev() {
            let mid = bounds[axis].midpoint(bounds[axis + 2]);
            if value & (1 << bit) == 0 {
                bounds[axis + 2] = mid;
            } else {
                bounds[axis] = mid;
            }
            axis ^= 1;
        }
    }
    Some(bounds)
}

#[cfg(test)]
mod tests {
    use datafusion_common::ScalarValue;
    use sedona_testing::{
        compare::assert_array_equal, create::create_array, testers::ScalarUdfTester,
    };

    use super::*;

    #[test]
    fn decode_full_hash() {
        let tester = ScalarUdfTester::new(
            st_geomfromgeohash_udf().into(),
            vec![SedonaType::Arrow(DataType::Utf8)],
        );
        tester.assert_scalar_result_equals(
            tester.invoke_scalar("s").unwrap(),
            "POLYGON ((0 0, 0 45, 45 45, 45 0, 0 0))",
        );

        let tester = ScalarUdfTester::new(
            st_pointfromgeohash_udf().into(),
            vec![SedonaType::Arrow(DataType::Utf8View)],
        );
        tester.assert_scalar_result_equals(
            tester.invoke_scalar("S00T").unwrap(),
            "POINT (0.87890625 0.966796875)",
        );
        tester.assert_scalar_result_equals(tester.invoke_scalar("").unwrap(), "POINT (0 0)");
        tester.assert_scalar_result_equals(tester.invoke_scalar("a").unwrap(), ScalarValue::Null);
    }

    #[test]
    fn decode_collapsed_cell() {
        let tester = ScalarUdfTester::new(
            st_geomfromgeohash_udf().into(),
            vec![SedonaType::Arrow(DataType::Utf8)],
        );
        for (hash, expected) in [
            ("zzzzzzzzzzzzzzzzzzzzzz", "POINT (180 90)"),
            (
                "xbpbpbpbpbpbpbpbpbpbpb",
                "LINESTRING (180 0, 180 4.9960036108132044e-15)",
            ),
            (
                "upbpbpbpbpbpbpbpbpbpbp",
                "LINESTRING (0 90, 9.992007221626409e-15 90)",
            ),
        ] {
            tester.assert_scalar_result_equals(tester.invoke_scalar(hash).unwrap(), expected);
        }
    }

    #[test]
    fn decode_prefix_and_broadcast_precision() {
        let tester = ScalarUdfTester::new(
            st_geomfromgeohash_udf().into(),
            vec![
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::Int32),
            ],
        );
        let hashes =
            arrow_array::create_array!(Utf8, [Some("2131s12fd"), None, Some("s"), Some("a")]);
        let result = tester.invoke_array_scalar(hashes, 2_i32).unwrap();
        let expected = create_array(
            &[
                Some(
                    "POLYGON ((-180 -39.375, -180 -33.75, -168.75 -33.75, \
                     -168.75 -39.375, -180 -39.375))",
                ),
                None,
                Some("POLYGON ((0 0, 0 45, 45 45, 45 0, 0 0))"),
                None,
            ],
            &WKB_GEOMETRY,
        );
        assert_array_equal(&result, &expected, &WKB_GEOMETRY);
    }

    #[test]
    fn decode_per_row_precision() {
        let tester = ScalarUdfTester::new(
            st_pointfromgeohash_udf().into(),
            vec![
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::Int64),
            ],
        );
        let precision = arrow_array::create_array!(Int64, [Some(4), Some(0), None, Some(-1)]);
        let result = tester.invoke_scalar_array("s00twy01mt", precision).unwrap();
        let expected = create_array(
            &[
                Some("POINT (0.87890625 0.966796875)"),
                Some("POINT (0 0)"),
                Some("POINT (0.9999972581863403 0.9999999403953552)"),
                None,
            ],
            &WKB_GEOMETRY,
        );
        assert_array_equal(&result, &expected, &WKB_GEOMETRY);
    }

    #[test]
    fn decode_untyped_nulls() {
        let tester = ScalarUdfTester::new(
            st_pointfromgeohash_udf().into(),
            vec![
                SedonaType::Arrow(DataType::LargeUtf8),
                SedonaType::Arrow(DataType::Null),
            ],
        );
        let result = tester
            .invoke_scalar_scalar("9qqj7nmxncgyy4d0dbxqz0", ScalarValue::Null)
            .unwrap();
        tester.assert_scalar_result_equals(result, "POINT (-115.17281600000001 36.11464599999999)");

        for udf in [st_geomfromgeohash_udf(), st_pointfromgeohash_udf()] {
            let tester = ScalarUdfTester::new(udf.into(), vec![SedonaType::Arrow(DataType::Null)]);
            tester.assert_scalar_result_equals(
                tester.invoke_scalar(ScalarValue::Null).unwrap(),
                ScalarValue::Null,
            );
        }
    }

    #[test]
    fn decode_unsigned_precision() {
        let tester = ScalarUdfTester::new(
            st_geomfromgeohash_udf().into(),
            vec![
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::UInt64),
            ],
        );
        // 2^32 would truncate to zero on a 32-bit target with an unchecked cast.
        for precision in [None, Some(3), Some(1_u64 << 32), Some(u64::MAX)] {
            let result = tester
                .invoke_scalar_scalar("9q", ScalarValue::UInt64(precision))
                .unwrap();
            tester.assert_scalar_result_equals(
                result,
                "POLYGON ((-123.75 33.75, -123.75 39.375, -112.5 39.375, -112.5 33.75, -123.75 33.75))",
            );
        }
    }
}
