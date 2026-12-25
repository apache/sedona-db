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

use arrow_array::{cast::AsArray, Array, ArrayRef};
use arrow_schema::{DataType, Field, FieldRef};
use datafusion_common::{cast::as_binary_array, error::Result, DataFusionError, ScalarValue};
use datafusion_expr::{Accumulator, ColumnarValue};
use geos::{CoordDimensions, Geom, GeometryTypes};
use sedona_common::sedona_internal_err;
use sedona_expr::{
    aggregate_udf::{SedonaAccumulator, SedonaAccumulatorRef},
    item_crs::ItemCrsSedonaAccumulator,
};
use sedona_functions::executor::WkbExecutor;
use sedona_schema::{
    datatypes::{SedonaType, WKB_GEOMETRY},
    matchers::ArgMatcher,
};
use wkb::reader::read_wkb;

use crate::{geos_to_wkb::write_geos_geometry, wkb_to_geos::GEOSWkbFactory};

/// ST_Intersection_Agg() aggregate implementation using GEOS
pub fn st_intersection_agg_impl() -> Vec<SedonaAccumulatorRef> {
    ItemCrsSedonaAccumulator::wrap_impl(STIntersectionAgg {})
}

#[derive(Debug)]
struct STIntersectionAgg {}

impl SedonaAccumulator for STIntersectionAgg {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        let matcher = ArgMatcher::new(vec![ArgMatcher::is_geometry()], WKB_GEOMETRY);
        matcher.match_args(args)
    }

    fn accumulator(
        &self,
        args: &[SedonaType],
        _output_type: &SedonaType,
    ) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(IntersectionAccumulator::new(args[0].clone())))
    }

    fn state_fields(&self, _args: &[SedonaType]) -> Result<Vec<FieldRef>> {
        Ok(vec![
            Arc::new(Field::new("has_seen_input", DataType::Boolean, false)),
            Arc::new(Field::new("item", DataType::Binary, true)),
        ])
    }
}

enum IntersectionState {
    /// No non-null input geometry has been seen yet.
    Unseen,
    /// At least one non-null input geometry was seen and the intersection is empty.
    Empty,
    /// Non-empty running intersection geometry.
    Geometry(geos::Geometry),
}

impl std::fmt::Debug for IntersectionState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IntersectionState::Unseen => f.write_str("Unseen"),
            IntersectionState::Empty => f.write_str("Empty"),
            IntersectionState::Geometry(_) => f.write_str("Geometry(<geos::Geometry>)"),
        }
    }
}

#[derive(Debug)]
struct IntersectionAccumulator {
    input_type: SedonaType,
    state: IntersectionState,
    geom_heap_bytes: usize,
}

fn is_geos_empty(geom: &geos::Geometry) -> Result<bool> {
    geom.is_empty()
        .map_err(|e| DataFusionError::Execution(format!("Failed to check if empty: {e}")))
}

fn is_identical_2d_polygon(a: &geos::Geometry, b: &geos::Geometry) -> Result<bool> {
    let is_2d_polygon = |geom: &geos::Geometry| -> Result<bool> {
        let geom_type = geom
            .geometry_type()
            .map_err(|e| DataFusionError::Execution(format!("Failed to get geometry type: {e}")))?;
        if geom_type != GeometryTypes::Polygon {
            return Ok(false);
        }

        let dimension = geom.get_coordinate_dimension().map_err(|e| {
            DataFusionError::Execution(format!("Failed to get coordinate dimension: {e}"))
        })?;
        Ok(dimension == CoordDimensions::TwoD)
    };

    if !is_2d_polygon(a)? || !is_2d_polygon(b)? {
        return Ok(false);
    }

    a.equals_exact(b, 0.0).map_err(|e| {
        DataFusionError::Execution(format!("Failed to compare polygons for equality: {e}"))
    })
}

fn estimate_geos_heap_bytes(geom: &geos::Geometry) -> Result<usize> {
    let num_coords = geom.get_num_coordinates().map_err(|e| {
        DataFusionError::Execution(format!("Failed to get geometry coordinate count: {e}"))
    })?;
    let has_z = geom
        .has_z()
        .map_err(|e| DataFusionError::Execution(format!("Failed to check has_z: {e}")))?;
    let has_m = geom
        .has_m()
        .map_err(|e| DataFusionError::Execution(format!("Failed to check has_m: {e}")))?;
    let num_dims = 2 + usize::from(has_z) + usize::from(has_m);
    Ok(num_coords.saturating_mul(num_dims * size_of::<f64>()))
}

impl IntersectionAccumulator {
    fn new(input_type: SedonaType) -> Self {
        Self {
            input_type,
            state: IntersectionState::Unseen,
            geom_heap_bytes: 0,
        }
    }

    fn set_empty(&mut self) {
        self.state = IntersectionState::Empty;
        self.geom_heap_bytes = 0;
    }

    fn set_geometry(&mut self, geom: geos::Geometry) -> Result<()> {
        let heap_bytes = estimate_geos_heap_bytes(&geom)?;
        self.geom_heap_bytes = heap_bytes;
        self.state = IntersectionState::Geometry(geom);
        Ok(())
    }

    fn update_with_geos(&mut self, geom: geos::Geometry) -> Result<()> {
        match &self.state {
            IntersectionState::Empty => Ok(()),
            IntersectionState::Unseen => {
                if is_geos_empty(&geom)? {
                    self.set_empty();
                    Ok(())
                } else {
                    self.set_geometry(geom)
                }
            }
            IntersectionState::Geometry(current_geom) => {
                if is_geos_empty(&geom)? {
                    self.set_empty();
                    Ok(())
                } else if is_identical_2d_polygon(current_geom, &geom)? {
                    Ok(())
                } else {
                    let next = current_geom.intersection(&geom).map_err(|e| {
                        DataFusionError::Execution(format!("Failed to calculate intersection: {e}"))
                    })?;
                    if is_geos_empty(&next)? {
                        self.set_empty();
                        Ok(())
                    } else {
                        self.set_geometry(next)
                    }
                }
            }
        }
    }
}

impl Accumulator for IntersectionAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        if values.is_empty() {
            return sedona_internal_err!("No input arrays provided to accumulator in update_batch");
        }

        if matches!(self.state, IntersectionState::Empty) {
            return Ok(());
        }

        let arg_types = [self.input_type.clone()];
        let args = [ColumnarValue::Array(values[0].clone())];
        let executor = WkbExecutor::new(&arg_types, &args);
        let factory = GEOSWkbFactory::new();

        executor.execute_wkb_void(|maybe_item| {
            if matches!(self.state, IntersectionState::Empty) {
                return Ok(());
            }
            if let Some(item) = maybe_item {
                let geom = factory.create(item).map_err(|e| {
                    DataFusionError::Execution(format!("Failed to create geometry from WKB: {e}"))
                })?;
                self.update_with_geos(geom)?;
            }
            Ok(())
        })?;

        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        match &self.state {
            IntersectionState::Unseen | IntersectionState::Empty => Ok(ScalarValue::Binary(None)),
            IntersectionState::Geometry(geom) => {
                let mut wkb = Vec::new();
                write_geos_geometry(geom, &mut wkb)?;
                Ok(ScalarValue::Binary(Some(wkb)))
            }
        }
    }

    fn size(&self) -> usize {
        size_of_val(self) + self.geom_heap_bytes
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        let state = std::mem::replace(&mut self.state, IntersectionState::Unseen);
        self.geom_heap_bytes = 0;

        match state {
            IntersectionState::Unseen => Ok(vec![
                ScalarValue::Boolean(Some(false)),
                ScalarValue::Binary(None),
            ]),
            IntersectionState::Empty => Ok(vec![
                ScalarValue::Boolean(Some(true)),
                ScalarValue::Binary(None),
            ]),
            IntersectionState::Geometry(geom) => {
                let mut wkb = Vec::new();
                write_geos_geometry(&geom, &mut wkb)?;
                Ok(vec![
                    ScalarValue::Boolean(Some(true)),
                    ScalarValue::Binary(Some(wkb)),
                ])
            }
        }
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        if states.len() != 2 {
            return sedona_internal_err!(
                "Unexpected number of state fields for st_intersection_agg() (expected 2, got {})",
                states.len()
            );
        }

        let has_seen_input_array = states[0].as_boolean_opt().ok_or_else(|| {
            DataFusionError::Internal(format!(
                "Expected Boolean state field for st_intersection_agg(), got {}",
                states[0].data_type()
            ))
        })?;
        let item_array = as_binary_array(&states[1])?;

        if has_seen_input_array.len() != item_array.len() {
            return sedona_internal_err!(
                "Mismatched state array lengths for st_intersection_agg() ({} vs {})",
                has_seen_input_array.len(),
                item_array.len()
            );
        }

        let factory = GEOSWkbFactory::new();

        for i in 0..has_seen_input_array.len() {
            if has_seen_input_array.is_null(i) {
                return sedona_internal_err!(
                    "Unexpected null in has_seen_input state field for st_intersection_agg()"
                );
            }

            if !has_seen_input_array.value(i) {
                continue;
            }

            if item_array.is_null(i) {
                self.set_empty();
                return Ok(());
            }

            if matches!(self.state, IntersectionState::Empty) {
                continue;
            }

            let wkb = read_wkb(item_array.value(i))
                .map_err(|e| DataFusionError::Execution(format!("Failed to read WKB: {e}")))?;
            let geom = factory.create(&wkb).map_err(|e| {
                DataFusionError::Execution(format!("Failed to create geometry from WKB: {e}"))
            })?;
            self.update_with_geos(geom)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{BinaryArray, BooleanArray};
    use datafusion_expr::AggregateUDF;
    use rstest::rstest;
    use sedona_expr::aggregate_udf::SedonaAggregateUDF;
    use sedona_schema::datatypes::{WKB_GEOMETRY, WKB_GEOMETRY_ITEM_CRS, WKB_VIEW_GEOMETRY};
    use sedona_testing::{
        compare::assert_scalar_equal,
        create::{create_array, create_scalar, create_scalar_item_crs},
        testers::AggregateUdfTester,
    };

    use super::*;

    fn normalized(value: &ScalarValue) -> ScalarValue {
        match value {
            ScalarValue::Binary(Some(wkb)) => {
                let mut geometry = geos::Geometry::new_from_wkb(wkb).unwrap();
                geometry.normalize().unwrap();
                let mut normalized = Vec::new();
                write_geos_geometry(&geometry, &mut normalized).unwrap();
                ScalarValue::Binary(Some(normalized))
            }
            other => other.clone(),
        }
    }

    fn assert_intersection_equals(actual: &ScalarValue, expected_wkt: Option<&str>) {
        let expected = create_scalar(expected_wkt, &WKB_GEOMETRY);
        assert_scalar_equal(&normalized(actual), &normalized(&expected), &WKB_GEOMETRY);
    }

    fn create_udf() -> SedonaAggregateUDF {
        SedonaAggregateUDF::new(
            "st_intersection_agg",
            st_intersection_agg_impl(),
            datafusion_expr::Volatility::Immutable,
        )
    }

    #[test]
    fn udf_metadata() {
        let aggregate_udf: AggregateUDF = create_udf().into();
        assert_eq!(aggregate_udf.name(), "st_intersection_agg");
    }

    #[rstest]
    fn polygon_polygon_cases(#[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType) {
        let tester = AggregateUdfTester::new(create_udf().into(), vec![sedona_type]);
        assert_eq!(tester.return_type().unwrap(), WKB_GEOMETRY);

        // Basic polygon intersection
        let batches = vec![
            vec![Some("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))")],
            vec![Some("POLYGON((1 1, 3 1, 3 3, 1 3, 1 1))")],
        ];
        assert_intersection_equals(
            &tester.aggregate_wkt(batches).unwrap(),
            Some("POLYGON((1 1, 2 1, 2 2, 1 2, 1 1))"),
        );

        // Empty input and all-null input
        assert_intersection_equals(&tester.aggregate_wkt(vec![]).unwrap(), None);
        assert_intersection_equals(&tester.aggregate_wkt(vec![vec![None, None]]).unwrap(), None);

        // Single polygon input
        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![vec![Some("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))")]])
                .unwrap(),
            Some("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))"),
        );

        // Non-intersecting polygons
        let non_intersecting = vec![
            vec![Some("POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))")],
            vec![Some("POLYGON((2 2, 3 2, 3 3, 2 3, 2 2))")],
        ];
        assert_intersection_equals(&tester.aggregate_wkt(non_intersecting).unwrap(), None);

        // Input with nulls
        let nulls_input = vec![
            vec![Some("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))"), None],
            vec![Some("POLYGON((1 1, 3 1, 3 3, 1 3, 1 1))"), None],
        ];
        assert_intersection_equals(
            &tester.aggregate_wkt(nulls_input).unwrap(),
            Some("POLYGON((1 1, 2 1, 2 2, 1 2, 1 1))"),
        );

        // Fully contained polygon
        let contained = vec![
            vec![Some("POLYGON((0 0, 3 0, 3 3, 0 3, 0 0))")],
            vec![Some("POLYGON((1 1, 2 1, 2 2, 1 2, 1 1))")],
        ];
        assert_intersection_equals(
            &tester.aggregate_wkt(contained).unwrap(),
            Some("POLYGON((1 1, 2 1, 2 2, 1 2, 1 1))"),
        );
    }

    #[test]
    fn identical_2d_polygon_helper() {
        let parse = |wkt| geos::Geometry::new_from_wkt(wkt).unwrap();
        let polygon = parse("POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))");

        assert!(is_identical_2d_polygon(&polygon, &polygon).unwrap());
        assert!(
            is_identical_2d_polygon(&polygon, &parse("POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"))
                .unwrap()
        );

        // Rotated ring start is not structurally equal under equals_exact.
        assert!(
            !is_identical_2d_polygon(&polygon, &parse("POLYGON ((2 0, 2 2, 0 2, 0 0, 2 0))"))
                .unwrap()
        );
        assert!(
            !is_identical_2d_polygon(&polygon, &parse("POLYGON ((0 0, 2 0, 2 3, 0 2, 0 0))"))
                .unwrap()
        );
        assert!(!is_identical_2d_polygon(
            &polygon,
            &parse("MULTIPOLYGON (((0 0, 2 0, 2 2, 0 2, 0 0)))")
        )
        .unwrap());
        assert!(!is_identical_2d_polygon(
            &parse("POLYGON Z ((0 0 1, 2 0 1, 2 2 1, 0 2 1, 0 0 1))"),
            &parse("POLYGON Z ((0 0 1, 2 0 1, 2 2 1, 0 2 1, 0 0 1))")
        )
        .unwrap());
        assert!(!is_identical_2d_polygon(
            &parse("POLYGON M ((0 0 1, 2 0 1, 2 2 1, 0 2 1, 0 0 1))"),
            &parse("POLYGON M ((0 0 1, 2 0 1, 2 2 1, 0 2 1, 0 0 1))")
        )
        .unwrap());
    }

    #[test]
    fn duplicate_2d_polygons_across_batches() {
        let tester = AggregateUdfTester::new(create_udf().into(), vec![WKB_GEOMETRY]);
        let polygon = "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))";

        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![
                    vec![Some(polygon), Some(polygon)],
                    vec![Some(polygon), Some(polygon)],
                ])
                .unwrap(),
            Some(polygon),
        );
        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![
                    vec![Some(polygon), Some(polygon)],
                    vec![Some("POLYGON ((1 1, 3 1, 3 3, 1 3, 1 1))")],
                    vec![Some("POLYGON ((1 1, 2 1, 2 2, 1 2, 1 1))")],
                ])
                .unwrap(),
            Some("POLYGON ((1 1, 2 1, 2 2, 1 2, 1 1))"),
        );
    }

    #[rstest]
    fn polygon_multipolygon_cases(
        #[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType,
    ) {
        let tester = AggregateUdfTester::new(create_udf().into(), vec![sedona_type]);

        let poly_and_multi = vec![
            vec![Some("POLYGON((0 0, 3 0, 3 3, 0 3, 0 0))")],
            vec![Some(
                "MULTIPOLYGON(((1 1, 2 1, 2 2, 1 2, 1 1)), ((4 4, 5 4, 5 5, 4 5, 4 4)))",
            )],
        ];
        assert_intersection_equals(
            &tester.aggregate_wkt(poly_and_multi).unwrap(),
            Some("POLYGON((1 1, 2 1, 2 2, 1 2, 1 1))"),
        );

        let poly_and_nonoverlap_multi = vec![
            vec![Some("POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))")],
            vec![Some(
                "MULTIPOLYGON(((2 2, 3 2, 3 3, 2 3, 2 2)), ((4 4, 5 4, 5 5, 4 5, 4 4)))",
            )],
        ];
        assert_intersection_equals(
            &tester.aggregate_wkt(poly_and_nonoverlap_multi).unwrap(),
            None,
        );

        let multi_and_multi = vec![
            vec![Some(
                "MULTIPOLYGON(((0 0, 3 0, 3 3, 0 3, 0 0)), ((10 10, 12 10, 12 12, 10 12, 10 10)))",
            )],
            vec![Some(
                "MULTIPOLYGON(((1 1, 2 1, 2 2, 1 2, 1 1)), ((11 11, 12 11, 12 12, 11 12, 11 11)))",
            )],
        ];
        assert_intersection_equals(
            &tester.aggregate_wkt(multi_and_multi).unwrap(),
            Some("MULTIPOLYGON(((1 1,2 1,2 2,1 2,1 1)),((11 11,12 11,12 12,11 12,11 11)))"),
        );
    }

    #[rstest]
    fn multipolygon_multipolygon_cases(
        #[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType,
    ) {
        let tester = AggregateUdfTester::new(create_udf().into(), vec![sedona_type]);

        let multi_multi_case1 = vec![
            vec![Some(
                "MULTIPOLYGON(((0 0, 3 0, 3 3, 0 3, 0 0)), ((5 5, 8 5, 8 8, 5 8, 5 5)))",
            )],
            vec![Some(
                "MULTIPOLYGON(((2 2, 5 2, 5 5, 2 5, 2 2)), ((9 9, 12 9, 12 12, 9 12, 9 9)))",
            )],
        ];
        // GEOS preserves the shared corner vertex (5, 5) alongside the overlapping square.
        assert_intersection_equals(
            &tester.aggregate_wkt(multi_multi_case1).unwrap(),
            Some("GEOMETRYCOLLECTION (POINT (5 5), POLYGON ((2 2, 3 2, 3 3, 2 3, 2 2)))"),
        );

        let multi_multi_case2 = vec![
            vec![Some(
                "MULTIPOLYGON(((0 0, 1 0, 1 1, 0 1, 0 0)), ((5 5, 6 5, 6 6, 5 6, 5 5)))",
            )],
            vec![Some(
                "MULTIPOLYGON(((2 2, 3 2, 3 3, 2 3, 2 2)), ((7 7, 8 7, 8 8, 7 8, 7 7)))",
            )],
        ];
        assert_intersection_equals(&tester.aggregate_wkt(multi_multi_case2).unwrap(), None);

        let multi_multi_case3 = vec![
            vec![Some(
                "MULTIPOLYGON(((0 0, 4 0, 4 4, 0 4, 0 0)), ((10 10, 14 10, 14 14, 10 14, 10 10)))",
            )],
            vec![Some(
                "MULTIPOLYGON(((2 2, 6 2, 6 6, 2 6, 2 2)), ((12 12, 16 12, 16 16, 12 16, 12 12)))",
            )],
            vec![Some(
                "MULTIPOLYGON(((3 3, 5 3, 5 5, 3 5, 3 3)), ((13 13, 15 13, 15 15, 13 15, 13 13)))",
            )],
        ];
        assert_intersection_equals(
            &tester.aggregate_wkt(multi_multi_case3).unwrap(),
            Some("MULTIPOLYGON(((3 3,4 3,4 4,3 4,3 3)),((13 13,14 13,14 14,13 14,13 13)))"),
        );
    }

    #[rstest]
    fn disjoint_intersection_stays_empty(
        #[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType,
    ) {
        let tester = AggregateUdfTester::new(create_udf().into(), vec![sedona_type]);

        // Single batch: 3 pairwise-disjoint polygons must stay empty
        let single_batch = vec![vec![
            Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
            Some("POLYGON ((2 2, 3 2, 3 3, 2 3, 2 2))"),
            Some("POLYGON ((10 10, 11 10, 11 11, 10 11, 10 10))"),
        ]];
        assert_intersection_equals(&tester.aggregate_wkt(single_batch).unwrap(), None);

        // Multi-batch (tests state() / merge_batch()): empty partition merged with polygon stays empty
        let empty_then_poly = vec![
            vec![
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
                Some("POLYGON ((2 2, 3 2, 3 3, 2 3, 2 2))"),
            ],
            vec![Some("POLYGON ((10 10, 11 10, 11 11, 10 11, 10 10))")],
        ];
        assert_intersection_equals(&tester.aggregate_wkt(empty_then_poly).unwrap(), None);

        let poly_then_empty = vec![
            vec![Some("POLYGON ((10 10, 11 10, 11 11, 10 11, 10 10))")],
            vec![
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
                Some("POLYGON ((2 2, 3 2, 3 3, 2 3, 2 2))"),
            ],
        ];
        assert_intersection_equals(&tester.aggregate_wkt(poly_then_empty).unwrap(), None);

        // All-null partition does not poison a valid partition
        let null_and_poly = vec![
            vec![None, None],
            vec![Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))")],
            vec![None],
        ];
        assert_intersection_equals(
            &tester.aggregate_wkt(null_and_poly).unwrap(),
            Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
        );
    }

    #[rstest]
    fn non_polygonal_input_in_any_order(
        #[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType,
    ) {
        let tester = AggregateUdfTester::new(create_udf().into(), vec![sedona_type]);

        // Disjoint point and polygon in both orders
        for batches in [
            vec![vec![
                Some("POINT (5 5)"),
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
            ]],
            vec![vec![
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
                Some("POINT (5 5)"),
            ]],
        ] {
            assert_intersection_equals(&tester.aggregate_wkt(batches).unwrap(), None);
        }

        // Overlapping point and polygon in both orders
        for batches in [
            vec![vec![
                Some("POINT (0.5 0.5)"),
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
            ]],
            vec![vec![
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
                Some("POINT (0.5 0.5)"),
            ]],
        ] {
            assert_intersection_equals(
                &tester.aggregate_wkt(batches).unwrap(),
                Some("POINT (0.5 0.5)"),
            );
        }

        // LineString and Polygon in both orders
        for batches in [
            vec![vec![
                Some("LINESTRING (-1 0.5, 2 0.5)"),
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
            ]],
            vec![vec![
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
                Some("LINESTRING (-1 0.5, 2 0.5)"),
            ]],
        ] {
            assert_intersection_equals(
                &tester.aggregate_wkt(batches).unwrap(),
                Some("LINESTRING (0 0.5, 1 0.5)"),
            );
        }

        // Crossing linestrings -> point
        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![vec![
                    Some("LINESTRING (0 0, 2 2)"),
                    Some("LINESTRING (0 2, 2 0)"),
                ]])
                .unwrap(),
            Some("POINT (1 1)"),
        );

        // Identical and distinct points
        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![vec![Some("POINT (1 2)"), Some("POINT (1 2)")]])
                .unwrap(),
            Some("POINT (1 2)"),
        );
        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![vec![Some("POINT (1 2)"), Some("POINT (3 4)")]])
                .unwrap(),
            None,
        );

        // GeometryCollection and Polygon in both orders
        for batches in [
            vec![vec![
                Some("GEOMETRYCOLLECTION (POINT (0.5 0.5), LINESTRING (-1 0.5, 2 0.5))"),
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
            ]],
            vec![vec![
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
                Some("GEOMETRYCOLLECTION (POINT (0.5 0.5), LINESTRING (-1 0.5, 2 0.5))"),
            ]],
        ] {
            assert_intersection_equals(
                &tester.aggregate_wkt(batches).unwrap(),
                Some("LINESTRING (0 0.5, 1 0.5)"),
            );
        }
    }

    #[rstest]
    fn empty_geometry_inputs(#[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType) {
        let tester = AggregateUdfTester::new(create_udf().into(), vec![sedona_type]);

        for batches in [
            vec![vec![Some("POINT EMPTY")]],
            vec![vec![Some("LINESTRING EMPTY")]],
            vec![vec![Some("POLYGON EMPTY")]],
            vec![vec![Some("MULTIPOLYGON EMPTY")]],
            vec![vec![Some("GEOMETRYCOLLECTION EMPTY")]],
            vec![vec![Some("GEOMETRYCOLLECTION (POINT EMPTY)")]],
            vec![vec![
                Some("POINT EMPTY"),
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
            ]],
            vec![vec![
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
                Some("POINT EMPTY"),
            ]],
            vec![
                vec![Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))")],
                vec![Some("GEOMETRYCOLLECTION (POINT EMPTY)")],
            ],
        ] {
            assert_intersection_equals(&tester.aggregate_wkt(batches).unwrap(), None);
        }
    }

    #[test]
    fn state_distinguishes_unseen_from_empty_and_resets() {
        let mut acc = IntersectionAccumulator::new(WKB_GEOMETRY);
        assert_eq!(
            acc.state().unwrap(),
            vec![ScalarValue::Boolean(Some(false)), ScalarValue::Binary(None)]
        );

        let batch = create_array(
            &[
                Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
                Some("POLYGON ((2 2, 3 2, 3 3, 2 3, 2 2))"),
            ],
            &WKB_GEOMETRY,
        );
        acc.update_batch(&[batch]).unwrap();
        assert_eq!(acc.size(), size_of::<IntersectionAccumulator>());
        assert_eq!(
            acc.state().unwrap(),
            vec![ScalarValue::Boolean(Some(true)), ScalarValue::Binary(None)]
        );

        // state() resets back to Unseen
        assert_eq!(
            acc.state().unwrap(),
            vec![ScalarValue::Boolean(Some(false)), ScalarValue::Binary(None)]
        );
        assert_eq!(acc.evaluate().unwrap(), ScalarValue::Binary(None));

        // Merging a valid geometry preserves size() heap accounting
        let poly_batch = create_array(
            &[Some("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))")],
            &WKB_GEOMETRY,
        );
        acc.update_batch(&[poly_batch]).unwrap();
        assert!(acc.size() > size_of::<IntersectionAccumulator>());

        // Calling evaluate() does not reset internal state
        let eval1 = acc.evaluate().unwrap();
        let eval2 = acc.evaluate().unwrap();
        assert_eq!(eval1, eval2);

        // Invalid merge_batch state inputs return errors rather than panicking
        let mut err_acc = IntersectionAccumulator::new(WKB_GEOMETRY);
        assert!(err_acc.merge_batch(&[]).is_err());

        let has_seen_null = Arc::new(BooleanArray::from(vec![None])) as ArrayRef;
        let items = Arc::new(BinaryArray::from_opt_vec(vec![None])) as ArrayRef;
        assert!(err_acc.merge_batch(&[has_seen_null, items]).is_err());

        let has_seen_mismatch = Arc::new(BooleanArray::from(vec![true, false])) as ArrayRef;
        let items_mismatch = Arc::new(BinaryArray::from_opt_vec(vec![None])) as ArrayRef;
        assert!(err_acc
            .merge_batch(&[has_seen_mismatch, items_mismatch])
            .is_err());
    }

    #[test]
    fn keeps_z_and_m() {
        let tester = AggregateUdfTester::new(create_udf().into(), vec![WKB_GEOMETRY]);

        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![vec![Some("POINT Z (1 2 3)")]])
                .unwrap(),
            Some("POINT Z (1 2 3)"),
        );
        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![vec![Some("POINT M (1 2 4)")]])
                .unwrap(),
            Some("POINT M (1 2 4)"),
        );
        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![vec![Some("POINT ZM (1 2 3 4)")]])
                .unwrap(),
            Some("POINT ZM (1 2 3 4)"),
        );
        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![
                    vec![Some("POLYGON Z ((0 0 1, 2 0 1, 2 2 1, 0 2 1, 0 0 1))")],
                    vec![Some("POLYGON Z ((1 1 1, 3 1 1, 3 3 1, 1 3 1, 1 1 1))")],
                ])
                .unwrap(),
            Some("POLYGON Z ((1 1 1, 2 1 1, 2 2 1, 1 2 1, 1 1 1))"),
        );
    }

    #[test]
    fn udf_invoke_item_crs() {
        let sedona_type = WKB_GEOMETRY_ITEM_CRS.clone();
        let tester = AggregateUdfTester::new(create_udf().into(), vec![sedona_type.clone()]);
        assert_eq!(tester.return_type().unwrap(), sedona_type);

        let batches = vec![
            vec![Some("POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))")],
            vec![Some("POLYGON((1 1, 3 1, 3 3, 1 3, 1 1))")],
        ];
        let actual = tester.aggregate_wkt(batches).unwrap();
        let expected = create_scalar_item_crs(
            Some("POLYGON((1 1, 2 1, 2 2, 1 2, 1 1))"),
            None,
            &WKB_GEOMETRY,
        );

        let normalize_item_crs = |value: &ScalarValue| match value {
            ScalarValue::Struct(array) => {
                let (fields, columns, nulls) = array.as_ref().clone().into_parts();
                let item = ScalarValue::try_from_array(&columns[0], 0).unwrap();
                let normalized_item = normalized(&item).to_array().unwrap();
                let normalized_struct = arrow_array::StructArray::new(
                    fields,
                    vec![normalized_item, columns[1].clone()],
                    nulls,
                );
                ScalarValue::Struct(Arc::new(normalized_struct))
            }
            other => other.clone(),
        };

        assert_scalar_equal(
            &normalize_item_crs(&actual),
            &normalize_item_crs(&expected),
            &sedona_type,
        );
    }

    #[test]
    fn mixed_dimensions() {
        let tester = AggregateUdfTester::new(create_udf().into(), vec![WKB_GEOMETRY]);

        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![vec![Some("POINT (1 2)"), Some("POINT Z (1 2 3)")]])
                .unwrap(),
            Some("POINT Z (1 2 3)"),
        );
        assert_intersection_equals(
            &tester
                .aggregate_wkt(vec![vec![
                    Some("POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"),
                    Some("POLYGON Z ((1 1 5, 3 1 5, 3 3 5, 1 3 5, 1 1 5))"),
                ]])
                .unwrap(),
            Some("POLYGON Z ((1 1 5, 2 1 5, 2 2 5, 1 2 5, 1 1 5))"),
        );
    }
}
