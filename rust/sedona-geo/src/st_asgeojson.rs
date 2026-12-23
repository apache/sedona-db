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

use arrow_array::builder::StringBuilder;
use arrow_schema::DataType;
use datafusion_common::{
    error::{DataFusionError, Result},
    exec_err,
};
use datafusion_expr::ColumnarValue;
use geo_traits::{
    CoordTrait, Dimensions, GeometryCollectionTrait, GeometryTrait, GeometryType, LineStringTrait,
    MultiLineStringTrait, MultiPointTrait, MultiPolygonTrait, PointTrait, PolygonTrait,
};
use geojson::{Geometry, GeometryValue, Position};
use sedona_expr::{
    item_crs::ItemCrsKernel,
    scalar_udf::{ScalarKernelRef, SedonaScalarKernel},
};
use sedona_functions::executor::WkbExecutor;
use sedona_schema::{datatypes::SedonaType, matchers::ArgMatcher};
use wkb::reader::Wkb;

/// ST_AsGeoJSON() kernel implementation using WkbExecutor
pub fn st_asgeojson_impl() -> Vec<ScalarKernelRef> {
    ItemCrsKernel::wrap_impl(STAsGeoJSON {})
}

#[derive(Debug)]
struct STAsGeoJSON {}

impl SedonaScalarKernel for STAsGeoJSON {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        let matcher = ArgMatcher::new(
            vec![ArgMatcher::is_geometry()],
            SedonaType::Arrow(DataType::Utf8),
        );

        matcher.match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        let executor = WkbExecutor::new(arg_types, args);

        // Estimate the minimum probable memory requirement of the output.
        // GeoJSON is typically longer than WKT due to JSON formatting.
        let min_probable_geojson_size = executor.num_iterations() * 33;

        // Initialize an output builder of the appropriate type
        let mut builder =
            StringBuilder::with_capacity(executor.num_iterations(), min_probable_geojson_size);

        executor.execute_wkb_void(|maybe_wkb| {
            match maybe_wkb {
                Some(wkb) => {
                    let json_str = geom_to_geojson(wkb)?;
                    builder.append_value(&json_str);
                }
                None => builder.append_null(),
            };

            Ok(())
        })?;

        executor.finish(Arc::new(builder.finish()))
    }
}

/// Convert a WKB geometry to a GeoJSON string
fn geom_to_geojson(geom: &Wkb) -> Result<String> {
    let geojson_geom = Geometry::new(geojson_value(geom)?);
    serde_json::to_string(&geojson_geom).map_err(|err| DataFusionError::External(Box::new(err)))
}

/// Convert a WKB geometry to a GeoJSON geometry value
///
/// This reads the coordinates directly instead of converting to geo_types, which has no
/// Z values and cannot represent an empty point.
fn geojson_value(geom: &Wkb) -> Result<GeometryValue> {
    match geom.as_type() {
        GeometryType::Point(point) => Ok(GeometryValue::new_point(point_position(point))),
        GeometryType::LineString(line) => Ok(GeometryValue::new_line_string(positions(line))),
        GeometryType::Polygon(polygon) => Ok(GeometryValue::new_polygon(rings(polygon))),
        GeometryType::MultiPoint(points) => Ok(GeometryValue::new_multi_point(
            points.points().map(|point| point_position(&point)),
        )),
        GeometryType::MultiLineString(lines) => Ok(GeometryValue::new_multi_line_string(
            lines.line_strings().map(positions),
        )),
        GeometryType::MultiPolygon(polygons) => Ok(GeometryValue::new_multi_polygon(
            polygons.polygons().map(rings),
        )),
        GeometryType::GeometryCollection(collection) => {
            let geometries = collection
                .geometries()
                .map(|child| geojson_value(child).map(Geometry::new))
                .collect::<Result<Vec<_>>>()?;
            Ok(GeometryValue::new_geometry_collection(geometries))
        }
        _ => exec_err!("Unsupported geometry type for ST_AsGeoJSON()"),
    }
}

/// The rings of a polygon, exterior first. An empty polygon has none.
fn rings(polygon: &impl PolygonTrait<T = f64>) -> Vec<Vec<Position>> {
    polygon
        .exterior()
        .into_iter()
        .chain(polygon.interiors())
        .map(|ring| positions(&ring))
        .collect()
}

fn positions(line: &impl LineStringTrait<T = f64>) -> Vec<Position> {
    line.coords().map(|coord| position(&coord)).collect()
}

/// The position of a point, which has no elements for an empty point like in PostGIS
fn point_position(point: &impl PointTrait<T = f64>) -> Position {
    match point.coord() {
        Some(coord) => position(&coord),
        None => Position::from(vec![]),
    }
}

/// The position of a coordinate with its Z value, if any
///
/// GeoJSON has no M values: a third element is always an elevation.
fn position(coord: &impl CoordTrait<T = f64>) -> Position {
    match coord.dim() {
        Dimensions::Xyz | Dimensions::Xyzm => [coord.x(), coord.y(), coord.nth_or_panic(2)].into(),
        _ => [coord.x(), coord.y()].into(),
    }
}

#[cfg(test)]
mod tests {
    use datafusion_common::scalar::ScalarValue;
    use rstest::rstest;
    use sedona_expr::scalar_udf::SedonaScalarUDF;
    use sedona_schema::datatypes::{WKB_GEOMETRY, WKB_GEOMETRY_ITEM_CRS};
    use sedona_testing::testers::ScalarUdfTester;

    use super::*;

    #[rstest]
    fn test_simple_geojson(
        #[values(WKB_GEOMETRY, WKB_GEOMETRY_ITEM_CRS.clone())] sedona_type: SedonaType,
    ) {
        let kernel = st_asgeojson_impl();
        let udf = SedonaScalarUDF::from_impl("st_asgeojson", kernel);
        let tester = ScalarUdfTester::new(udf.into(), vec![sedona_type]);

        // Test with a simple point
        let result = tester.invoke_wkb_scalar(Some("POINT (1 2)")).unwrap();
        tester.assert_scalar_result_equals(result, r#"{"type":"Point","coordinates":[1.0,2.0]}"#);

        // Test with null
        let result = tester.invoke_wkb_scalar(None).unwrap();
        assert_eq!(result, ScalarValue::Utf8(None));
    }

    #[test]
    fn test_linestring() {
        let kernel = st_asgeojson_impl();
        let udf = SedonaScalarUDF::from_impl("st_asgeojson", kernel);
        let tester = ScalarUdfTester::new(udf.into(), vec![WKB_GEOMETRY]);

        let result = tester
            .invoke_wkb_scalar(Some("LINESTRING (0 0, 1 1, 2 2)"))
            .unwrap();
        tester.assert_scalar_result_equals(
            result,
            r#"{"type":"LineString","coordinates":[[0.0,0.0],[1.0,1.0],[2.0,2.0]]}"#,
        );
    }

    #[test]
    fn test_polygon() {
        let kernel = st_asgeojson_impl();
        let udf = SedonaScalarUDF::from_impl("st_asgeojson", kernel);
        let tester = ScalarUdfTester::new(udf.into(), vec![WKB_GEOMETRY]);

        let result = tester
            .invoke_wkb_scalar(Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"))
            .unwrap();
        tester.assert_scalar_result_equals(
            result,
            r#"{"type":"Polygon","coordinates":[[[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0],[0.0,0.0]]]}"#,
        );
    }

    #[test]
    fn test_geometry_collection() {
        let kernel = st_asgeojson_impl();
        let udf = SedonaScalarUDF::from_impl("st_asgeojson", kernel);
        let tester = ScalarUdfTester::new(udf.into(), vec![WKB_GEOMETRY]);

        let result = tester
            .invoke_wkb_scalar(Some("GEOMETRYCOLLECTION(POINT(1 2), LINESTRING(0 0, 1 1))"))
            .unwrap();
        tester.assert_scalar_result_equals(
            result,
            r#"{"type":"GeometryCollection","geometries":[{"type":"Point","coordinates":[1.0,2.0]},{"type":"LineString","coordinates":[[0.0,0.0],[1.0,1.0]]}]}"#,
        );
    }

    #[test]
    fn test_empty_point() {
        let kernel = st_asgeojson_impl();
        let udf = SedonaScalarUDF::from_impl("st_asgeojson", kernel);
        let tester = ScalarUdfTester::new(udf.into(), vec![WKB_GEOMETRY]);

        let result = tester.invoke_wkb_scalar(Some("POINT EMPTY")).unwrap();
        tester.assert_scalar_result_equals(result, r#"{"type":"Point","coordinates":[]}"#);
    }

    #[test]
    fn test_empty_polygon() {
        let kernel = st_asgeojson_impl();
        let udf = SedonaScalarUDF::from_impl("st_asgeojson", kernel);
        let tester = ScalarUdfTester::new(udf.into(), vec![WKB_GEOMETRY]);

        let result = tester.invoke_wkb_scalar(Some("POLYGON EMPTY")).unwrap();
        tester.assert_scalar_result_equals(result, r#"{"type":"Polygon","coordinates":[]}"#);
    }

    #[rstest]
    #[case("POINT Z (1 2 3)", r#"{"type":"Point","coordinates":[1.0,2.0,3.0]}"#)]
    #[case(
        "LINESTRING Z (0 0 1, 1 1 2)",
        r#"{"type":"LineString","coordinates":[[0.0,0.0,1.0],[1.0,1.0,2.0]]}"#
    )]
    #[case(
        "POLYGON Z ((0 0 1, 4 0 2, 4 4 3, 0 0 1), (2 1 5, 3 1 6, 3 2 7, 2 1 5))",
        r#"{"type":"Polygon","coordinates":[[[0.0,0.0,1.0],[4.0,0.0,2.0],[4.0,4.0,3.0],[0.0,0.0,1.0]],[[2.0,1.0,5.0],[3.0,1.0,6.0],[3.0,2.0,7.0],[2.0,1.0,5.0]]]}"#
    )]
    #[case(
        "MULTIPOINT Z ((1 2 3), (4 5 6))",
        r#"{"type":"MultiPoint","coordinates":[[1.0,2.0,3.0],[4.0,5.0,6.0]]}"#
    )]
    #[case(
        "MULTILINESTRING Z ((0 0 1, 1 1 2))",
        r#"{"type":"MultiLineString","coordinates":[[[0.0,0.0,1.0],[1.0,1.0,2.0]]]}"#
    )]
    #[case(
        "MULTIPOLYGON Z (((0 0 1, 1 0 2, 1 1 3, 0 0 1)))",
        r#"{"type":"MultiPolygon","coordinates":[[[[0.0,0.0,1.0],[1.0,0.0,2.0],[1.0,1.0,3.0],[0.0,0.0,1.0]]]]}"#
    )]
    #[case(
        "GEOMETRYCOLLECTION Z (POINT Z (1 2 3))",
        r#"{"type":"GeometryCollection","geometries":[{"type":"Point","coordinates":[1.0,2.0,3.0]}]}"#
    )]
    // The M value is not an elevation, so it is left out
    #[case("POINT M (1 2 3)", r#"{"type":"Point","coordinates":[1.0,2.0]}"#)]
    #[case(
        "POINT ZM (1 2 3 4)",
        r#"{"type":"Point","coordinates":[1.0,2.0,3.0]}"#
    )]
    // Empty members
    #[case(
        "GEOMETRYCOLLECTION (POINT EMPTY, POINT (3 3))",
        r#"{"type":"GeometryCollection","geometries":[{"type":"Point","coordinates":[]},{"type":"Point","coordinates":[3.0,3.0]}]}"#
    )]
    #[case(
        "MULTIPOINT (EMPTY, (1 2))",
        r#"{"type":"MultiPoint","coordinates":[[],[1.0,2.0]]}"#
    )]
    #[case("LINESTRING EMPTY", r#"{"type":"LineString","coordinates":[]}"#)]
    #[case(
        "GEOMETRYCOLLECTION EMPTY",
        r#"{"type":"GeometryCollection","geometries":[]}"#
    )]
    fn test_dimensions_and_empties(#[case] wkt: &str, #[case] expected: &str) {
        let kernel = st_asgeojson_impl();
        let udf = SedonaScalarUDF::from_impl("st_asgeojson", kernel);
        let tester = ScalarUdfTester::new(udf.into(), vec![WKB_GEOMETRY]);

        let result = tester.invoke_wkb_scalar(Some(wkt)).unwrap();
        tester.assert_scalar_result_equals(result, expected);
    }
}
