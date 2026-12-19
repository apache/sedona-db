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

use std::io::Write;
use std::sync::Arc;

use arrow_array::builder::BinaryBuilder;
use datafusion_common::{Result, exec_datafusion_err};
use datafusion_expr::{ColumnarValue, Volatility};
use geo_traits::{
    GeometryTrait, GeometryType, MultiLineStringTrait, MultiPointTrait, MultiPolygonTrait,
};
use sedona_expr::{
    item_crs::ItemCrsKernel,
    scalar_udf::{SedonaScalarKernel, SedonaScalarUDF},
};
use sedona_geometry::error::SedonaGeometryError;
use sedona_geometry::wkb_factory::write_wkb_geometrycollection_header;
use sedona_schema::{
    datatypes::{SedonaType, WKB_GEOGRAPHY, WKB_GEOMETRY},
    matchers::ArgMatcher,
};
use wkb::reader::Wkb;

use crate::executor::{WkbExecutor, visible_wkb_bytes};

/// ST_ForceCollection() returns a collection of the input's direct members.
pub fn st_forcecollection_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_forcecollection",
        ItemCrsKernel::wrap_impl(vec![
            Arc::new(STForceCollection {
                matcher: ArgMatcher::new(vec![ArgMatcher::is_geometry()], WKB_GEOMETRY),
            }),
            Arc::new(STForceCollection {
                matcher: ArgMatcher::new(vec![ArgMatcher::is_geography()], WKB_GEOGRAPHY),
            }),
        ]),
        Volatility::Immutable,
    )
}

#[derive(Debug)]
struct STForceCollection {
    matcher: ArgMatcher,
}

impl SedonaScalarKernel for STForceCollection {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        self.matcher.match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        let executor = WkbExecutor::new(arg_types, args);
        let rows = executor.num_iterations();
        let capacity = visible_wkb_bytes(&arg_types[0], &args[0], rows, vec![])?;
        let mut builder = BinaryBuilder::with_capacity(rows, capacity);

        executor.execute_wkb_void(|maybe_wkb| {
            if let Some(wkb) = maybe_wkb {
                write_collection(wkb, &mut builder)
                    .map_err(|e| exec_datafusion_err!("ST_ForceCollection error: {e}"))?;
                builder.append_value([]);
            } else {
                builder.append_null();
            }
            Ok(())
        })?;

        executor.finish(Arc::new(builder.finish()))
    }
}

fn write_collection(geom: &Wkb, writer: &mut impl Write) -> Result<(), SedonaGeometryError> {
    // Each part of a multi-geometry is already a complete WKB geometry.
    // Copy it as-is to retain empty members, coordinate dimensions and order.
    match geom.as_type() {
        GeometryType::GeometryCollection(_) => writer.write_all(geom.buf())?,
        GeometryType::MultiPoint(points) => {
            write_wkb_geometrycollection_header(writer, geom.dim(), points.num_points())?;
            for point in points.points() {
                writer.write_all(point.buf())?;
            }
        }
        GeometryType::MultiLineString(lines) => {
            write_wkb_geometrycollection_header(writer, geom.dim(), lines.num_line_strings())?;
            for line in lines.line_strings() {
                writer.write_all(line.buf())?;
            }
        }
        GeometryType::MultiPolygon(polygons) => {
            write_wkb_geometrycollection_header(writer, geom.dim(), polygons.num_polygons())?;
            for polygon in polygons.polygons() {
                writer.write_all(polygon.buf())?;
            }
        }
        _ => {
            write_wkb_geometrycollection_header(writer, geom.dim(), 1)?;
            writer.write_all(geom.buf())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use sedona_geometry::types::Edges;
    use sedona_schema::{
        crs::lnglat,
        datatypes::{WKB_GEOGRAPHY_ITEM_CRS, WKB_GEOMETRY_ITEM_CRS, WKB_VIEW_GEOMETRY},
    };
    use sedona_testing::{
        compare::assert_array_equal, create::create_array, testers::ScalarUdfTester,
    };

    use super::*;

    #[rstest]
    fn wraps_single_geometry(
        #[values(
            WKB_GEOMETRY,
            WKB_GEOGRAPHY,
            WKB_GEOMETRY_ITEM_CRS.clone(),
            WKB_GEOGRAPHY_ITEM_CRS.clone(),
            SedonaType::Wkb(Edges::Planar, lnglat())
        )]
        sedona_type: SedonaType,
    ) {
        let tester =
            ScalarUdfTester::new(st_forcecollection_udf().into(), vec![sedona_type.clone()]);
        tester.assert_return_type(sedona_type);

        let result = tester.invoke_scalar("POINT ZM (1 2 3 4)").unwrap();
        tester.assert_scalar_result_equals(result, "GEOMETRYCOLLECTION ZM (POINT ZM (1 2 3 4))");
    }

    #[rstest]
    fn direct_members(#[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType) {
        let tester = ScalarUdfTester::new(st_forcecollection_udf().into(), vec![sedona_type]);
        let nested = "GEOMETRYCOLLECTION (MULTIPOINT (1 2, 3 4), GEOMETRYCOLLECTION EMPTY)";
        let input = vec![
            None,
            Some("POINT EMPTY"),
            Some("LINESTRING M (1 2 3, 4 5 6)"),
            Some("MULTIPOINT Z (1 2 3, 4 5 6)"),
            Some("MULTILINESTRING ((0 1, 2 3), EMPTY)"),
            Some("MULTIPOLYGON (((0 0, 1 0, 0 1, 0 0)))"),
            Some("MULTIPOLYGON EMPTY"),
            Some("GEOMETRYCOLLECTION EMPTY"),
            Some(nested),
        ];
        let expected = create_array(
            &[
                None,
                Some("GEOMETRYCOLLECTION (POINT EMPTY)"),
                Some("GEOMETRYCOLLECTION M (LINESTRING M (1 2 3, 4 5 6))"),
                Some("GEOMETRYCOLLECTION Z (POINT Z (1 2 3), POINT Z (4 5 6))"),
                Some("GEOMETRYCOLLECTION (LINESTRING (0 1, 2 3), LINESTRING EMPTY)"),
                Some("GEOMETRYCOLLECTION (POLYGON ((0 0, 1 0, 0 1, 0 0)))"),
                Some("GEOMETRYCOLLECTION EMPTY"),
                Some("GEOMETRYCOLLECTION EMPTY"),
                Some(nested),
            ],
            &WKB_GEOMETRY,
        );
        assert_array_equal(
            &tester.invoke_wkb_array(input).unwrap(),
            &expected,
            &WKB_GEOMETRY,
        );
    }
}
