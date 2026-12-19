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

use std::{iter::zip, sync::Arc};

use arrow_array::builder::BooleanBuilder;
use arrow_schema::DataType;
use datafusion_common::{cast::as_string_view_array, error::Result, exec_err};
use datafusion_expr::{ColumnarValue, Volatility};
use sedona_expr::scalar_udf::{SedonaScalarKernel, SedonaScalarUDF};
use sedona_schema::{datatypes::SedonaType, matchers::ArgMatcher};

use crate::executor::WkbExecutor;

/// Test a DE-9IM matrix returned by ST_Relate against a pattern.
pub fn st_relatematch_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_relatematch",
        vec![Arc::new(STRelateMatch)],
        Volatility::Immutable,
    )
}

#[derive(Debug)]
struct STRelateMatch;

impl SedonaScalarKernel for STRelateMatch {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        ArgMatcher::new(
            vec![ArgMatcher::is_string(); 2],
            SedonaType::Arrow(DataType::Boolean),
        )
        .match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        let executor = WkbExecutor::new(arg_types, args);
        let len = executor.num_iterations();
        let matrices = args[0].cast_to(&DataType::Utf8View, None)?.to_array(len)?;
        let patterns = args[1].cast_to(&DataType::Utf8View, None)?.to_array(len)?;
        let matrices = as_string_view_array(&matrices)?;
        let patterns = as_string_view_array(&patterns)?;
        let mut builder = BooleanBuilder::with_capacity(len);

        for (matrix, pattern) in zip(matrices, patterns) {
            match (matrix, pattern) {
                (Some(m), Some(p)) => builder.append_value(matches_pattern(m, p)?),
                _ => builder.append_null(),
            }
        }

        executor.finish(Arc::new(builder.finish()))
    }
}

fn matches_pattern(matrix: &str, pattern: &str) -> Result<bool> {
    if matrix.len() != 9 || pattern.len() != 9 {
        return exec_err!("ST_RelateMatch requires a 9-character matrix and pattern");
    }

    // Validate all nine cells even when an earlier cell did not match.
    let mut matched = true;
    for (dimension, mask) in zip(matrix.bytes(), pattern.bytes()) {
        let dimension = dimension.to_ascii_uppercase();
        if !matches!(dimension, b'F' | b'0'..=b'2') {
            return exec_err!("ST_RelateMatch matrix must contain only F, 0, 1 or 2");
        }

        matched &= match mask.to_ascii_uppercase() {
            b'*' => true,
            b'T' => dimension != b'F',
            exact @ (b'F' | b'0'..=b'2') => dimension == exact,
            _ => return exec_err!("ST_RelateMatch pattern must contain only *, T, F, 0, 1 or 2"),
        };
    }
    Ok(matched)
}

#[cfg(test)]
mod tests {
    use arrow_array::{ArrayRef, create_array as arrow_array};
    use sedona_testing::{compare::assert_array_equal, testers::ScalarUdfTester};

    use super::*;

    fn tester() -> ScalarUdfTester {
        ScalarUdfTester::new(
            st_relatematch_udf().into(),
            vec![
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::Utf8View),
            ],
        )
    }

    #[test]
    fn scalar_matches() {
        let tester = tester();
        tester.assert_return_type(DataType::Boolean);
        for (matrix, pattern, expected) in [
            ("101202FFF", "TTTTTTFFF", true),
            ("0FFFFF212", "0FFFFF212", true),
            ("0FFFFF212", "1********", false),
            ("0FFFFF212", "t*f**f***", true),
            ("FF0FFF0F2", "T********", false),
            ("FF0FFF0F2", "*********", true),
        ] {
            let result = tester.invoke_scalar_scalar(matrix, pattern).unwrap();
            tester.assert_scalar_result_equals(result, expected);
        }
    }

    #[test]
    fn broadcast_pattern_and_propagate_nulls() {
        let tester = tester();
        let matrices = arrow_array!(Utf8, [Some("FF0FFF0F2"), Some("0FFFFF212"), None]);
        let result = tester.invoke_array_scalar(matrices, "FF*FF****").unwrap();
        let expected: ArrayRef = arrow_array!(Boolean, [Some(true), Some(false), None]);
        assert_array_equal(&result, &expected, &tester.return_type().unwrap());

        let patterns = arrow_array!(Utf8View, [Some("T********"), Some("F********"), None]);
        let result = tester.invoke_scalar_array("0FFFFF212", patterns).unwrap();
        assert_array_equal(&result, &expected, &tester.return_type().unwrap());
    }

    #[test]
    fn reject_invalid_matrices_and_patterns() {
        let tester = tester();
        for (matrix, pattern) in [
            ("FF0FFF0F", "*********"),
            ("FF0FFF0F2", "**********"),
            ("FF0FFF0F3", "*********"),
            ("FF0FFF0F2", "T*******X"),
        ] {
            assert!(tester.invoke_scalar_scalar(matrix, pattern).is_err());
        }
    }
}
