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
use datafusion_common::{Result, ScalarValue, plan_err};
use datafusion_expr::{ColumnarValue, Volatility};
use sedona_expr::scalar_udf::{SedonaScalarKernel, SedonaScalarUDF};
use sedona_raster::raster_struct::raster_from_struct;
use sedona_schema::datatypes::{RASTER, SedonaType};
use sedona_schema::raster::RasterSchema;

/// RS_FromStruct() scalar UDF implementation
///
/// Turns a plain struct with the stored raster shape, as a table reader
/// decodes it, into a raster. A raster is returned as it is.
pub fn rs_from_struct_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "rs_fromstruct",
        vec![Arc::new(RsFromStruct {})],
        Volatility::Immutable,
    )
}

#[derive(Debug)]
struct RsFromStruct {}

impl SedonaScalarKernel for RsFromStruct {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        let data_type = match args {
            [SedonaType::Raster] => return Ok(Some(RASTER)),
            [SedonaType::Arrow(data_type)] => data_type,
            _ => return Ok(None),
        };
        if !matches!(data_type, arrow_schema::DataType::Struct(_)) {
            return Ok(None);
        }
        match RasterSchema::check_stored_shape(data_type) {
            Ok(()) => Ok(Some(RASTER)),
            Err(difference) => plan_err!("RS_FromStruct: {difference}"),
        }
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        if arg_types[0] == RASTER {
            return Ok(args[0].clone());
        }
        let array = args[0].to_array(1)?;
        let raster = raster_from_struct(array.as_struct())?;
        match &args[0] {
            ColumnarValue::Array(_) => Ok(ColumnarValue::Array(Arc::new(raster))),
            ColumnarValue::Scalar(_) => Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &raster, 0,
            )?)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Array, ArrayRef};
    use arrow_schema::{DataType, Field, Fields};
    use datafusion_expr::ScalarUDF;
    use sedona_testing::rasters::generate_test_rasters;
    use sedona_testing::testers::ScalarUdfTester;

    use crate::rs_as_struct::rs_as_struct_udf;

    #[test]
    fn udf_metadata() {
        let udf: ScalarUDF = rs_from_struct_udf().into();
        assert_eq!(udf.name(), "rs_fromstruct");
    }

    #[test]
    fn return_type_checks_the_struct_shape() {
        let udf: ScalarUDF = rs_from_struct_udf().into();
        let tester = ScalarUdfTester::new(
            udf.clone(),
            vec![SedonaType::Arrow(RasterSchema::stored_type())],
        );
        assert_eq!(tester.return_type().unwrap(), RASTER);

        let tester = ScalarUdfTester::new(
            udf.clone(),
            vec![SedonaType::Arrow(DataType::Struct(Fields::from(vec![
                Field::new("crs", DataType::Utf8, true),
            ])))],
        );
        assert_eq!(
            tester.return_type().unwrap_err().strip_backtrace(),
            "Error during planning: RS_FromStruct: field 'transform' is missing"
        );

        let tester = ScalarUdfTester::new(udf, vec![SedonaType::Arrow(DataType::Utf8)]);
        assert!(tester.return_type().is_err());
    }

    #[test]
    fn reads_what_rs_asstruct_writes() {
        let rasters = generate_test_rasters(3, Some(1)).unwrap();
        let as_struct = ScalarUdfTester::new(rs_as_struct_udf().into(), vec![RASTER]);
        let stored = as_struct.invoke_array(Arc::new(rasters)).unwrap();

        let tester = ScalarUdfTester::new(
            rs_from_struct_udf().into(),
            vec![SedonaType::Arrow(RasterSchema::stored_type())],
        );
        let result = tester.invoke_array(stored).unwrap();
        assert_eq!(result.data_type(), RASTER.storage_type());
        assert_eq!(result.len(), 3);
        assert!(result.is_null(1));
    }

    #[test]
    fn returns_a_raster_unchanged() {
        let rasters: ArrayRef = Arc::new(generate_test_rasters(3, Some(1)).unwrap());
        let tester = ScalarUdfTester::new(rs_from_struct_udf().into(), vec![RASTER]);
        assert_eq!(tester.return_type().unwrap(), RASTER);
        let result = tester.invoke_array(rasters.clone()).unwrap();
        assert!(result.to_data().ptr_eq(&rasters.to_data()));
    }
}
