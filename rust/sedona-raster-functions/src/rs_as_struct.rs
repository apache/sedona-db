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

use arrow_array::cast::AsArray;
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::{ColumnarValue, Volatility};
use sedona_expr::scalar_udf::{SedonaScalarKernel, SedonaScalarUDF};
use sedona_raster::raster_struct::raster_to_struct;
use sedona_schema::datatypes::SedonaType;
use sedona_schema::matchers::ArgMatcher;
use sedona_schema::raster::RasterSchema;

/// RS_AsStruct() scalar UDF implementation
///
/// Turns a raster into the plain struct a table stores it as.
pub fn rs_as_struct_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "rs_asstruct",
        vec![Arc::new(RsAsStruct {})],
        Volatility::Immutable,
    )
}

#[derive(Debug)]
struct RsAsStruct {}

impl SedonaScalarKernel for RsAsStruct {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        let matcher = ArgMatcher::new(
            vec![ArgMatcher::is_raster()],
            SedonaType::Arrow(RasterSchema::stored_type()),
        );
        matcher.match_args(args)
    }

    fn invoke_batch(
        &self,
        _arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        let array = args[0].to_array(1)?;
        let stored = raster_to_struct(array.as_struct())?;
        match &args[0] {
            ColumnarValue::Array(_) => Ok(ColumnarValue::Array(Arc::new(stored))),
            ColumnarValue::Scalar(_) => Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &stored, 0,
            )?)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Array;
    use datafusion_expr::ScalarUDF;
    use sedona_schema::datatypes::RASTER;
    use sedona_testing::rasters::generate_test_rasters;
    use sedona_testing::testers::ScalarUdfTester;

    #[test]
    fn udf_metadata() {
        let udf: ScalarUDF = rs_as_struct_udf().into();
        assert_eq!(udf.name(), "rs_asstruct");
    }

    #[test]
    fn returns_the_stored_struct() {
        let udf: ScalarUDF = rs_as_struct_udf().into();
        let tester = ScalarUdfTester::new(udf, vec![RASTER]);
        tester.assert_return_type(RasterSchema::stored_type());

        let rasters = generate_test_rasters(3, Some(1)).unwrap();
        let result = tester.invoke_array(Arc::new(rasters)).unwrap();
        assert_eq!(result.data_type(), &RasterSchema::stored_type());
        assert_eq!(result.len(), 3);
        assert!(result.is_null(1));
    }
}
