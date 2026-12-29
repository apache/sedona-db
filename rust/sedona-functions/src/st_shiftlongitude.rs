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

use crate::executor::WkbExecutor;
use arrow_array::builder::BinaryBuilder;
use datafusion_common::error::{DataFusionError, Result};
use datafusion_expr::{ColumnarValue, Volatility};
use sedona_expr::{
    item_crs::ItemCrsKernel,
    scalar_udf::{SedonaScalarKernel, SedonaScalarUDF},
};
use sedona_geometry::{
    error::SedonaGeometryError,
    transform::{CrsTransform, transform},
    wkb_factory::WKB_MIN_PROBABLE_BYTES,
};

use sedona_schema::{
    datatypes::{SedonaType, WKB_GEOMETRY},
    matchers::ArgMatcher,
};

/// Shift each longitude between the [-180, 180] and [0, 360] conventions.
pub fn st_shiftlongitude_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_shiftlongitude",
        ItemCrsKernel::wrap_impl(vec![Arc::new(STShiftLongitude)]),
        Volatility::Immutable,
    )
}

#[derive(Debug)]
struct STShiftLongitude;

impl CrsTransform for STShiftLongitude {
    fn transform_coord(&self, coord: &mut (f64, f64)) -> Result<(), SedonaGeometryError> {
        if coord.0 < 0.0 {
            coord.0 += 360.0;
        } else if coord.0 > 180.0 {
            coord.0 -= 360.0;
        }
        Ok(())
    }
}

impl SedonaScalarKernel for STShiftLongitude {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        ArgMatcher::new(vec![ArgMatcher::is_geometry()], WKB_GEOMETRY).match_args(args)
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
        executor.execute_wkb_void(|item| {
            if let Some(wkb) = item {
                transform(wkb, self, &mut builder)
                    .map_err(|e| DataFusionError::External(e.into()))?;
                builder.append_value([]);
            } else {
                builder.append_null();
            }
            Ok(())
        })?;
        executor.finish(Arc::new(builder.finish()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sedona_schema::datatypes::WKB_GEOMETRY_ITEM_CRS;
    use sedona_testing::{
        compare::assert_array_equal, create::create_array, testers::ScalarUdfTester,
    };

    #[test]
    fn shift_longitude_scalar() {
        for data_type in [WKB_GEOMETRY, WKB_GEOMETRY_ITEM_CRS.clone()] {
            let tester =
                ScalarUdfTester::new(st_shiftlongitude_udf().into(), vec![data_type.clone()]);
            tester.assert_return_type(data_type);
            let result = tester.invoke_scalar("POINT ZM (-73.5 45 10 2)").unwrap();
            tester.assert_scalar_result_equals(result, "POINT ZM (286.5 45 10 2)");
        }
    }

    #[test]
    fn shift_longitude_array() {
        let tester = ScalarUdfTester::new(st_shiftlongitude_udf().into(), vec![WKB_GEOMETRY]);
        let input = vec![
            None,
            Some("POINT EMPTY"),
            Some("LINESTRING (-180 1, 0 2, 180 3, 360 4)"),
            Some("GEOMETRYCOLLECTION (POINT (181 3), LINESTRING (-1 5, 45 6))"),
            Some("POLYGON ((179 0, -179 0, -179 1, 179 0))"),
        ];
        let expected = create_array(
            &[
                None,
                Some("POINT EMPTY"),
                Some("LINESTRING (180 1, 0 2, 180 3, 0 4)"),
                Some("GEOMETRYCOLLECTION (POINT (-179 3), LINESTRING (359 5, 45 6))"),
                Some("POLYGON ((179 0, 181 0, 181 1, 179 0))"),
            ],
            &WKB_GEOMETRY,
        );
        let result = tester.invoke_wkb_array(input).unwrap();
        assert_array_equal(&result, &expected, &WKB_GEOMETRY);
    }
}
