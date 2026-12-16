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

use arrow_array::builder::BinaryBuilder;
use arrow_schema::DataType;
use datafusion_common::{DataFusionError, cast::as_float64_array, error::Result};
use datafusion_expr::ColumnarValue;
use geo::algorithm::buffer::{Buffer, BufferStyle};
use geo_types::Polygon;
use sedona_expr::{
    item_crs::ItemCrsKernel,
    scalar_udf::{ScalarKernelRef, SedonaScalarKernel},
};
use sedona_functions::executor::WkbExecutor;
use sedona_geometry::is_empty::is_geometry_empty;
use sedona_geometry::wkb_factory::WKB_MIN_PROBABLE_BYTES;
use sedona_schema::{
    datatypes::{SedonaType, WKB_GEOMETRY},
    matchers::ArgMatcher,
};
use wkb::{
    Endianness,
    reader::Wkb,
    writer::{WriteOptions, write_geometry},
};

use crate::to_geo::item_to_geometry;

/// ST_Buffer() implementation using buffer calculation
pub fn st_buffer_impl() -> Vec<ScalarKernelRef> {
    ItemCrsKernel::wrap_impl(STBuffer {})
}

#[derive(Debug)]
struct STBuffer {}

impl SedonaScalarKernel for STBuffer {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        let matcher = ArgMatcher::new(
            vec![ArgMatcher::is_geometry(), ArgMatcher::is_numeric()],
            WKB_GEOMETRY,
        );

        matcher.match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        let executor = WkbExecutor::new(arg_types, args);
        let mut builder = BinaryBuilder::with_capacity(
            executor.num_iterations(),
            WKB_MIN_PROBABLE_BYTES * executor.num_iterations(),
        );

        let distance_value = args[1]
            .cast_to(&DataType::Float64, None)?
            .to_array(executor.num_iterations())?;
        let distance_array = as_float64_array(&distance_value)?;
        let mut distance_iter = distance_array.iter();

        executor.execute_wkb_void(|maybe_wkb| {
            match (maybe_wkb, distance_iter.next().unwrap()) {
                (Some(wkb), Some(distance)) => {
                    invoke_scalar(wkb, BufferStyle::new(distance), &mut builder)?;
                    builder.append_value([]);
                }
                _ => builder.append_null(),
            }

            Ok(())
        })?;

        executor.finish(Arc::new(builder.finish()))
    }
}

fn invoke_scalar(
    wkb: &Wkb,
    params: BufferStyle<f64>,
    writer: &mut impl std::io::Write,
) -> Result<()> {
    // PostGIS returns POLYGON EMPTY for all empty geometries
    let is_empty = is_geometry_empty(wkb).map_err(|e| DataFusionError::External(Box::new(e)))?;
    if is_empty {
        let empty_polygon = Polygon::<f64>::empty();
        write_geometry(
            writer,
            &empty_polygon,
            &WriteOptions {
                endianness: Endianness::LittleEndian,
            },
        )
        .map_err(|e| DataFusionError::External(Box::new(e)))?;
        return Ok(());
    }

    let geom = item_to_geometry(wkb)?;

    let buffer = geom.buffer_with_style(params);

    // Convert type to geo::Geometry
    let geometry = geo::Geometry::MultiPolygon(buffer);

    write_geometry(
        writer,
        &geometry,
        &WriteOptions {
            endianness: Endianness::LittleEndian,
        },
    )
    .map_err(|e| DataFusionError::External(Box::new(e)))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow_array::{ArrayRef, Float64Array};
    use datafusion_common::ScalarValue;
    use rstest::rstest;
    use sedona_expr::scalar_udf::SedonaScalarUDF;
    use sedona_schema::datatypes::{WKB_GEOMETRY, WKB_GEOMETRY_ITEM_CRS, WKB_VIEW_GEOMETRY};
    use sedona_testing::compare::assert_array_equal;
    use sedona_testing::create::create_array;
    use sedona_testing::testers::ScalarUdfTester;

    use super::*;

    #[rstest]
    fn udf(#[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType) {
        let udf = SedonaScalarUDF::from_impl("st_buffer", st_buffer_impl());
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![sedona_type.clone(), SedonaType::Arrow(DataType::Float64)],
        );
        tester.assert_return_type(WKB_GEOMETRY);

        // Check the envelope of the buffers
        let envelope_udf = sedona_functions::st_envelope::st_envelope_udf();
        let envelope_tester = ScalarUdfTester::new(envelope_udf.into(), vec![WKB_GEOMETRY]);

        let buffer_result = tester.invoke_scalar_scalar("POINT (1 2)", 2.0).unwrap();
        let envelope_result = envelope_tester.invoke_scalar(buffer_result).unwrap();
        let expected_envelope = "POLYGON((-1 0, -1 4, 3 4, 3 0, -1 0))";
        tester.assert_scalar_result_equals(envelope_result, expected_envelope);

        let result = tester
            .invoke_scalar_scalar(ScalarValue::Null, ScalarValue::Null)
            .unwrap();
        assert!(result.is_null());

        let input_wkt = vec![None, Some("POINT (0 0)")];
        let input_dist = 1;
        let expected_envelope: ArrayRef = create_array(
            &[None, Some("POLYGON((-1 -1, -1 1, 1 1, 1 -1, -1 -1))")],
            &WKB_GEOMETRY,
        );
        let buffer_result = tester
            .invoke_wkb_array_scalar(input_wkt, input_dist)
            .unwrap();
        let envelope_result = envelope_tester.invoke_array(buffer_result).unwrap();
        assert_array_equal(&envelope_result, &expected_envelope, &WKB_GEOMETRY);
    }

    #[rstest]
    fn test_array_distance(#[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType) {
        let udf = SedonaScalarUDF::from_impl("st_buffer", st_buffer_impl());
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![sedona_type.clone(), SedonaType::Arrow(DataType::Float64)],
        );

        // Check the envelope of the buffers
        let envelope_udf = sedona_functions::st_envelope::st_envelope_udf();
        let envelope_tester = ScalarUdfTester::new(envelope_udf.into(), vec![WKB_GEOMETRY]);

        let input_wkt = vec![
            Some("POINT (0 0)"),
            Some("POINT (10 10)"),
            Some("POINT (0 0)"),
        ];
        let input_dist: ArrayRef = Arc::new(Float64Array::from(vec![Some(1.0), Some(2.0), None]));
        let expected_envelope: ArrayRef = create_array(
            &[
                Some("POLYGON((-1 -1, -1 1, 1 1, 1 -1, -1 -1))"),
                Some("POLYGON((8 8, 8 12, 12 12, 12 8, 8 8))"),
                None,
            ],
            &WKB_GEOMETRY,
        );
        let buffer_result = tester
            .invoke_array_array(create_array(&input_wkt, &sedona_type), input_dist)
            .unwrap();
        let envelope_result = envelope_tester.invoke_array(buffer_result).unwrap();
        assert_array_equal(&envelope_result, &expected_envelope, &WKB_GEOMETRY);
    }

    #[test]
    fn test_empty_geometry() {
        let udf = SedonaScalarUDF::from_impl("st_buffer", st_buffer_impl());
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![WKB_GEOMETRY, SedonaType::Arrow(DataType::Float64)],
        );

        let input_wkt = vec![
            Some("POINT EMPTY"),
            Some("LINESTRING EMPTY"),
            Some("POLYGON EMPTY"),
            Some("MULTIPOINT EMPTY"),
            Some("MULTILINESTRING EMPTY"),
            Some("MULTIPOLYGON EMPTY"),
            Some("GEOMETRYCOLLECTION EMPTY"),
            Some("GEOMETRYCOLLECTION (POINT EMPTY)"),
        ];
        let input_dist = 2;

        let buffer_result = tester
            .invoke_wkb_array_scalar(input_wkt, input_dist)
            .unwrap();
        let expected: ArrayRef = create_array(
            &[
                Some("POLYGON EMPTY"),
                Some("POLYGON EMPTY"),
                Some("POLYGON EMPTY"),
                Some("POLYGON EMPTY"),
                Some("POLYGON EMPTY"),
                Some("POLYGON EMPTY"),
                Some("POLYGON EMPTY"),
                Some("POLYGON EMPTY"),
            ],
            &WKB_GEOMETRY,
        );
        assert_array_equal(&buffer_result, &expected, &WKB_GEOMETRY);
    }

    #[test]
    fn issue_1178_degenerate_interior_ring() {
        let udf = SedonaScalarUDF::from_impl("st_buffer", st_buffer_impl());
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![WKB_GEOMETRY, SedonaType::Arrow(DataType::Float64)],
        );
        let wkt = concat!(
            "POLYGON ((0 0, 208.1046 9.4235, 208.2609 6.2574, 0 0), ",
            "(103.4778 4.061, 103.476 4.0517, 103.4742 4.0415, ",
            "103.4706 4.0314, 103.4626 3.994, 103.4626 3.9847, ",
            "103.4608 3.9746, 103.459 3.9465, 104.5244 3.501, ",
            "104.5307 3.5096, 104.5477 3.522, 104.5558 3.5291, ",
            "104.5639 3.5376, 103.4778 4.061))"
        );

        let result = tester.invoke_scalar_scalar(wkt, 10.0).unwrap();
        assert!(!result.is_null());
    }

    #[rstest]
    fn udf_invoke_item_crs(#[values(WKB_GEOMETRY_ITEM_CRS.clone())] sedona_type: SedonaType) {
        let udf = SedonaScalarUDF::from_impl("st_buffer", st_buffer_impl());
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![sedona_type.clone(), SedonaType::Arrow(DataType::Float64)],
        );
        tester.assert_return_type(sedona_type);

        let result = tester.invoke_scalar_scalar("POINT (1 2)", 2.0).unwrap();
        // Just verify it returns a valid geometry without checking exact shape
        assert!(!result.is_null());
    }
}
