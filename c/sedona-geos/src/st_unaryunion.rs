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
use datafusion_common::{DataFusionError, Result};
use datafusion_expr::ColumnarValue;
use geos::Geom;
use sedona_expr::{
    item_crs::ItemCrsKernel,
    scalar_udf::{ScalarKernelRef, SedonaScalarKernel},
};
use sedona_geometry::wkb_factory::WKB_MIN_PROBABLE_BYTES;
use sedona_schema::datatypes::SedonaType;
use sedona_schema::{datatypes::WKB_GEOMETRY, matchers::ArgMatcher};

use crate::executor::GeosExecutor;
use crate::geos_to_wkb::write_geos_geometry;

/// ST_UnaryUnion() implementation using the geos crate
pub fn st_unary_union_impl() -> Vec<ScalarKernelRef> {
    ItemCrsKernel::wrap_impl(STUnaryUnion {})
}

#[derive(Debug)]
struct STUnaryUnion {}

impl SedonaScalarKernel for STUnaryUnion {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        let matcher = ArgMatcher::new(vec![ArgMatcher::is_geometry()], WKB_GEOMETRY);
        matcher.match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        let executor = GeosExecutor::new(arg_types, args);
        let mut builder = BinaryBuilder::with_capacity(
            executor.num_iterations(),
            WKB_MIN_PROBABLE_BYTES * executor.num_iterations(),
        );
        executor.execute_wkb_void(|maybe_wkb| {
            match maybe_wkb {
                Some(wkb) => {
                    invoke_scalar(wkb, &mut builder)?;
                    builder.append_value([]);
                }
                _ => builder.append_null(),
            }

            Ok(())
        })?;

        executor.finish(Arc::new(builder.finish()))
    }
}

fn invoke_scalar(geos_geom: &geos::Geometry, writer: &mut impl std::io::Write) -> Result<()> {
    let geometry = geos_geom
        .unary_union()
        .map_err(|e| DataFusionError::Execution(format!("Failed to perform unary union: {e}")))?;

    write_geos_geometry(&geometry, writer)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use datafusion_common::ScalarValue;
    use rstest::rstest;
    use sedona_expr::scalar_udf::SedonaScalarUDF;
    use sedona_schema::datatypes::{WKB_GEOMETRY, WKB_GEOMETRY_ITEM_CRS, WKB_VIEW_GEOMETRY};
    use sedona_testing::compare::{
        assert_array_equal_topologically, assert_scalar_equal_wkb_geometry_topologically,
    };
    use sedona_testing::create::create_array;
    use sedona_testing::testers::ScalarUdfTester;

    use super::*;

    #[rstest]
    fn udf(#[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType) {
        let udf = SedonaScalarUDF::from_impl("st_unary_union", st_unary_union_impl());
        let tester = ScalarUdfTester::new(udf.into(), vec![sedona_type]);
        tester.assert_return_type(WKB_GEOMETRY);

        let result = tester
            .invoke_scalar(
                "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((1 0, 2 0, 2 1, 1 1, 1 0)))",
            )
            .unwrap();
        assert_scalar_equal_wkb_geometry_topologically(
            &result,
            Some("POLYGON ((0 0, 0 1, 1 1, 2 1, 2 0, 1 0, 0 0))"),
        );

        let result = tester
            .invoke_scalar("MULTIPOINT ((0 0), (1 1), (2 2))")
            .unwrap();
        tester.assert_scalar_result_equals(result, "MULTIPOINT ((0 0), (1 1), (2 2))");

        let result = tester.invoke_scalar(ScalarValue::Null).unwrap();
        assert!(result.is_null());

        let input_wkt = vec![
            Some("MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((1 0, 2 0, 2 1, 1 1, 1 0)))"),
            Some("LINESTRING (0 0, 1 1, 2 2)"),
            Some("POINT EMPTY"),
            None,
        ];

        let expected = create_array(
            &[
                Some("POLYGON ((0 0, 0 1, 1 1, 2 1, 2 0, 1 0, 0 0))"),
                Some("LINESTRING (0 0, 1 1, 2 2)"),
                Some("POINT EMPTY"),
                None,
            ],
            &WKB_GEOMETRY,
        );
        assert_array_equal_topologically(
            &tester.invoke_wkb_array(input_wkt).unwrap(),
            &expected,
            &WKB_GEOMETRY,
        );
    }

    #[rstest]
    fn udf_invoke_item_crs(#[values(WKB_GEOMETRY_ITEM_CRS.clone())] sedona_type: SedonaType) {
        let udf = SedonaScalarUDF::from_impl("st_unary_union", st_unary_union_impl());
        let tester = ScalarUdfTester::new(udf.into(), vec![sedona_type.clone()]);
        tester.assert_return_type(sedona_type.clone());

        let result = tester
            .invoke_scalar(
                "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((1 0, 2 0, 2 1, 1 1, 1 0)))",
            )
            .unwrap();
        let expected = create_array(
            &[Some("POLYGON ((0 0, 0 1, 1 1, 2 1, 2 0, 1 0, 0 0))")],
            &sedona_type,
        );
        assert_array_equal_topologically(&result.to_array().unwrap(), &expected, &sedona_type);
    }
}
