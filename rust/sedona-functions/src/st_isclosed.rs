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

use arrow_array::builder::BooleanBuilder;
use arrow_schema::DataType;
use datafusion_common::error::Result;
use datafusion_expr::Volatility;
use geo_traits::{
    CoordTrait, Dimensions, GeometryCollectionTrait, GeometryTrait, LineStringTrait,
    MultiLineStringTrait,
};
use sedona_common::sedona_internal_err;
use sedona_expr::item_crs::ItemCrsKernel;
use sedona_expr::scalar_udf::{SedonaScalarKernel, SedonaScalarUDF};
use sedona_geometry::is_empty::is_geometry_empty;
use sedona_schema::{datatypes::SedonaType, matchers::ArgMatcher};
use wkb::reader::Wkb;

use crate::executor::WkbExecutor;

pub fn st_isclosed_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_isclosed",
        ItemCrsKernel::wrap_impl(vec![Arc::new(STIsClosed {})]),
        Volatility::Immutable,
    )
}

#[derive(Debug)]
struct STIsClosed {}

impl SedonaScalarKernel for STIsClosed {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        let matcher = ArgMatcher::new(
            vec![ArgMatcher::is_geometry_or_geography()],
            SedonaType::Arrow(DataType::Boolean),
        );

        matcher.match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[datafusion_expr::ColumnarValue],
    ) -> Result<datafusion_expr::ColumnarValue> {
        let executor = WkbExecutor::new(arg_types, args);
        let mut builder = BooleanBuilder::with_capacity(executor.num_iterations());

        executor.execute_wkb_void(|maybe_item| {
            match maybe_item {
                Some(item) => {
                    builder.append_value(invoke_scalar(item)?);
                }
                None => builder.append_null(),
            }
            Ok(())
        })?;

        executor.finish(Arc::new(builder.finish()))
    }
}

fn invoke_scalar(item: &Wkb) -> Result<bool> {
    is_geometry_closed(item)
}

fn is_geometry_closed(item: &Wkb) -> Result<bool> {
    // Collections are checked member by member instead of with is_geometry_empty(), which can
    // search through every nested level and would repeat that search at each level. An empty
    // member is not closed, so a collection whose members are all empty is not closed either.
    if let geo_traits::GeometryType::GeometryCollection(geometry_collection) = item.as_type() {
        if geometry_collection.num_geometries() == 0 {
            return Ok(false);
        }
        return geometry_collection
            .geometries()
            .try_fold(true, |acc, item| {
                is_geometry_closed(item).map(|is_closed| acc && is_closed)
            });
    }

    if is_geometry_empty(&item).map_err(|e| {
        datafusion_common::error::DataFusionError::Execution(format!(
            "Failed to check if geometry is empty: {e}"
        ))
    })? {
        return Ok(false);
    }
    match item.as_type() {
        geo_traits::GeometryType::LineString(linestring) => Ok(is_linestring_closed(linestring)),
        geo_traits::GeometryType::MultiLineString(multilinestring) => Ok(multilinestring
            .line_strings()
            .all(|linestring| is_linestring_closed(&linestring))),
        geo_traits::GeometryType::Point(_)
        | geo_traits::GeometryType::MultiPoint(_)
        | geo_traits::GeometryType::Polygon(_)
        | geo_traits::GeometryType::MultiPolygon(_) => Ok(true),
        _ => sedona_internal_err!("Invalid geometry type"),
    }
}

/// Whether the first and last vertex are the same, including Z but not M, like PostGIS
///
/// An empty line is not closed.
fn is_linestring_closed(linestring: &impl LineStringTrait<T = f64>) -> bool {
    let num_coords = linestring.num_coords();
    let (Some(first), Some(last)) = (
        linestring.coord(0),
        linestring.coord(num_coords.saturating_sub(1)),
    ) else {
        return false;
    };

    let num_dims = match linestring.dim() {
        Dimensions::Xyz | Dimensions::Xyzm => 3,
        _ => 2,
    };
    (0..num_dims).all(|n| first.nth_or_panic(n) == last.nth_or_panic(n))
}

#[cfg(test)]
mod tests {
    use arrow_array::{ArrayRef, create_array as arrow_array};
    use datafusion_common::ScalarValue;
    use datafusion_expr::ScalarUDF;
    use rstest::rstest;
    use sedona_schema::datatypes::{
        WKB_GEOGRAPHY, WKB_GEOGRAPHY_ITEM_CRS, WKB_GEOMETRY, WKB_GEOMETRY_ITEM_CRS,
        WKB_VIEW_GEOGRAPHY, WKB_VIEW_GEOMETRY,
    };
    use sedona_testing::{compare::assert_array_equal, testers::ScalarUdfTester};

    use super::*;

    #[test]
    fn udf_metadata() {
        let udf: ScalarUDF = st_isclosed_udf().into();
        assert_eq!(udf.name(), "st_isclosed");
    }

    #[rstest]
    fn udf(
        #[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY, WKB_GEOGRAPHY, WKB_VIEW_GEOGRAPHY, WKB_GEOMETRY_ITEM_CRS.clone(), WKB_GEOGRAPHY_ITEM_CRS.clone())]
        sedona_type: SedonaType,
    ) {
        let tester = ScalarUdfTester::new(st_isclosed_udf().into(), vec![sedona_type.clone()]);

        tester.assert_return_type(DataType::Boolean);

        let result = tester
            .invoke_wkb_scalar(Some("LINESTRING(0 0, 1 1, 0 1, 0 0)"))
            .unwrap();
        tester.assert_scalar_result_equals(result, ScalarValue::Boolean(Some(true)));

        let result = tester.invoke_wkb_scalar(None).unwrap();
        tester.assert_scalar_result_equals(result, ScalarValue::Null);

        let input_wkt = vec![
            None,
            Some("LINESTRING(0 0, 1 1)"),
            Some("LINESTRING(0 0, 0 1, 1 1, 0 0)"),
            Some("MULTILINESTRING((0 0, 0 1, 1 1, 0 0),(0 0, 1 1))"),
            Some("POINT(0 0)"),
            Some("MULTIPOINT((0 0), (1 1))"),
            Some("LINESTRING EMPTY"),
            Some("POINT EMPTY"),
        ];
        let expected: ArrayRef = arrow_array!(
            Boolean,
            [
                None,
                Some(false),
                Some(true),
                Some(false),
                Some(true),
                Some(true),
                Some(false),
                Some(false)
            ]
        );
        assert_array_equal(
            &tester.invoke_wkb_array(input_wkt).unwrap(),
            &expected,
            &tester.return_type().unwrap(),
        );
    }

    #[rstest]
    #[case("LINESTRING Z (0 0 0, 0 1 1, 1 1 2, 0 0 3)", false)]
    #[case("LINESTRING Z (0 0 3, 0 1 1, 1 1 2, 0 0 3)", true)]
    #[case("LINESTRING ZM (0 0 0 1, 0 1 1 2, 1 1 2 3, 0 0 3 1)", false)]
    // The M value is a measure along the line, not a part of the position
    #[case("LINESTRING ZM (0 0 3 1, 0 1 1 2, 1 1 2 3, 0 0 3 4)", true)]
    #[case("LINESTRING M (0 0 1, 0 1 2, 1 1 3, 0 0 4)", true)]
    #[case(
        "MULTILINESTRING Z ((0 0 3, 0 1 1, 1 1 2, 0 0 3), (0 0 0, 0 1 1, 1 1 2, 0 0 3))",
        false
    )]
    #[case(
        "GEOMETRYCOLLECTION Z (LINESTRING Z (0 0 0, 0 1 1, 1 1 2, 0 0 3))",
        false
    )]
    #[case("MULTILINESTRING (EMPTY, (0 0, 0 1, 1 1, 0 0))", false)]
    fn udf_dimensions_and_empty_members(#[case] wkt: &str, #[case] expected: bool) {
        let tester = ScalarUdfTester::new(st_isclosed_udf().into(), vec![WKB_GEOMETRY]);
        let result = tester.invoke_wkb_scalar(Some(wkt)).unwrap();
        tester.assert_scalar_result_equals(result, ScalarValue::Boolean(Some(expected)));
    }

    #[test]
    fn udf_collections() {
        let tester = ScalarUdfTester::new(st_isclosed_udf().into(), vec![WKB_GEOMETRY]);

        // A collection is closed when it has members and all of them are closed. An empty
        // member is not closed, so neither is a collection whose members are all empty.
        let input_wkt = vec![
            Some("GEOMETRYCOLLECTION EMPTY"),
            Some("GEOMETRYCOLLECTION (POINT EMPTY)"),
            Some("GEOMETRYCOLLECTION (GEOMETRYCOLLECTION EMPTY)"),
            Some("GEOMETRYCOLLECTION (POINT EMPTY, POINT (0 0))"),
            Some("GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1))"),
            Some("GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 0 1, 1 1, 0 0))"),
            Some("GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (LINESTRING (0 0, 0 1, 1 1, 0 0)))"),
        ];
        let expected: ArrayRef = arrow_array!(
            Boolean,
            [
                Some(false),
                Some(false),
                Some(false),
                Some(false),
                Some(false),
                Some(true),
                Some(true)
            ]
        );
        assert_array_equal(
            &tester.invoke_wkb_array(input_wkt).unwrap(),
            &expected,
            &tester.return_type().unwrap(),
        );
    }
}
