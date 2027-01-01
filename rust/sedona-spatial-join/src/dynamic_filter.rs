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

//! Probe-side dynamic filters for [`SpatialJoinExec`](crate::SpatialJoinExec)
//!
//! Once the build side of a spatial join has been collected, every probe row that
//! can produce output must meet a build-side geometry, so it must also intersect
//! one of a few envelopes that together cover the build side. The join publishes
//! `ST_Intersects(<probe column>, <envelope>) OR ...` through a
//! [`DynamicFilterPhysicalExpr`] so that probe-side scans can skip files and row
//! groups that meet none of the envelopes.

use std::sync::Arc;

use arrow_schema::{FieldRef, Schema, SchemaRef};
use datafusion_common::{JoinSide, Result, ScalarValue, config::ConfigOptions};
use datafusion_expr::{JoinType, Operator, ScalarUDF};
use datafusion_physical_expr::{
    PhysicalExpr, ScalarFunctionExpr,
    expressions::{BinaryExpr, Column, DynamicFilterPhysicalExpr, Literal, lit},
};
use sedona_expr::{scalar_udf::SedonaScalarUDF, statistics::GeoStatistics};
use sedona_geometry::types::Edges;
use sedona_geometry::{
    bounding_box::BoundingBox,
    interval::IntervalTrait,
    wkb_factory::{wkb_linestring, wkb_point, wkb_rect},
};
use sedona_schema::datatypes::SedonaType;

use crate::{
    spatial_predicate::{DistancePredicate, RelationPredicate, SpatialPredicate},
    utils::bounds::Bounds2D,
};

/// The maximum number of build-side envelopes in a probe-side dynamic filter
///
/// More envelopes follow the build side more closely, which prunes more, but
/// each one is another `ST_Intersects` term that a scan evaluating the filter
/// row by row (e.g., with Parquet filter pushdown enabled) runs for every row.
pub(crate) const MAX_DYNAMIC_FILTER_ENVELOPES: usize = 16;

/// The probe-side column that a dynamic filter can be applied to
#[derive(Debug, Clone)]
pub(crate) struct DynamicFilterTarget {
    /// The probe-side geometry column
    pub column: Column,
    /// The field of `column`, whose metadata the envelope literals carry
    pub field: FieldRef,
    /// The distance by which build-side envelopes are expanded
    pub distance: f64,
}

impl DynamicFilterTarget {
    /// Find the probe-side column of a join that a dynamic filter can be applied to
    ///
    /// Returns `None` if dropping probe rows that meet no build-side envelope could
    /// change the output of the join: the join type must not emit unmatched probe
    /// rows, the predicate must only match geometries whose bounds intersect (after
    /// expanding the build side by a literal distance), and both sides must be
    /// planar geometries. The probe operand must be a bare column of the probe input.
    pub fn try_new(
        on: &SpatialPredicate,
        join_type: JoinType,
        build_schema: &Schema,
        probe_schema: &Schema,
    ) -> Result<Option<Self>> {
        let (_, probe_preserved) = join_type.on_lr_is_preserved();
        if !probe_preserved {
            return Ok(None);
        }

        let (build_expr, probe_expr, distance) = match on {
            SpatialPredicate::Relation(RelationPredicate { left, right, .. }) => (left, right, 0.0),
            SpatialPredicate::Distance(DistancePredicate {
                left,
                right,
                distance,
                distance_side: JoinSide::None,
                // A strict distance only matches fewer rows
                is_strict: _,
            }) => {
                let Some(distance) = distance.downcast_ref::<Literal>() else {
                    return Ok(None);
                };
                let distance = match distance.value().cast_to(&arrow_schema::DataType::Float64) {
                    Ok(ScalarValue::Float64(Some(distance)))
                        if distance.is_finite() && distance >= 0.0 =>
                    {
                        distance
                    }
                    _ => return Ok(None),
                };
                (left, right, distance)
            }
            SpatialPredicate::Distance(_) | SpatialPredicate::KNearestNeighbors(_) => {
                return Ok(None);
            }
        };

        let Some(column) = probe_expr.downcast_ref::<Column>() else {
            return Ok(None);
        };
        let Ok(field) = probe_schema.field_with_name(column.name()) else {
            return Ok(None);
        };
        if probe_schema.index_of(column.name()).ok() != Some(column.index()) {
            return Ok(None);
        }
        let field = Arc::new(field.clone());

        // The join compares coordinates whatever the CRSs are, and so does the filter
        let build_field = build_expr.return_field(build_schema)?;
        if !is_planar_geometry(&field) || !is_planar_geometry(&build_field) {
            return Ok(None);
        }

        Ok(Some(Self {
            column: column.clone(),
            field,
            distance,
        }))
    }

    /// Create a [`DynamicFilterPhysicalExpr`] for this column that does not filter anything yet
    pub fn create_dynamic_filter(&self) -> Arc<DynamicFilterPhysicalExpr> {
        Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(self.column.clone())],
            lit(true),
        ))
    }

    /// Check that `filter` was created for this column
    pub fn matches(&self, filter: &DynamicFilterPhysicalExpr) -> bool {
        let children = filter.children();
        children.len() == 1
            && children[0]
                .downcast_ref::<Column>()
                .is_some_and(|column| column == &self.column)
    }

    /// Build a filter expression that is true for every probe geometry that
    /// meets one of `envelopes` (after expanding them by the join distance)
    ///
    /// Returns a literal false if there are no envelopes, or `None` if an envelope
    /// can't be represented (e.g., it has infinite bounds).
    pub fn filter_expr(
        &self,
        envelopes: &[BoundingBox],
        st_intersects: &Arc<ScalarUDF>,
        probe_schema: &Schema,
        config: &Arc<ConfigOptions>,
    ) -> Result<Option<Arc<dyn PhysicalExpr>>> {
        let mut terms = Vec::with_capacity(envelopes.len());
        for envelope in envelopes {
            let Some(literal) = self.envelope_literal(envelope)? else {
                return Ok(None);
            };
            let term = ScalarFunctionExpr::try_new(
                Arc::clone(st_intersects),
                vec![Arc::new(self.column.clone()), literal],
                probe_schema,
                Arc::clone(config),
            )?;
            terms.push(Arc::new(term) as Arc<dyn PhysicalExpr>);
        }

        Ok(Some(
            terms
                .into_iter()
                .reduce(|lhs, rhs| Arc::new(BinaryExpr::new(lhs, Operator::Or, rhs)))
                .unwrap_or_else(|| lit(false)),
        ))
    }

    /// Create a geometry literal for an envelope expanded by the join distance
    ///
    /// The bounds are rounded outward to single precision the way the spatial index
    /// rounds them, so the literal covers every candidate the index can return.
    /// Degenerate envelopes are written as points or lines.
    fn envelope_literal(&self, envelope: &BoundingBox) -> Result<Option<Arc<dyn PhysicalExpr>>> {
        let expanded = envelope.expand_by(self.distance);
        let (x, y) = Bounds2D::new(*expanded.x(), *expanded.y()).into_inner();
        if [x.0, x.1, y.0, y.1].iter().any(|v| !v.is_finite()) || x.0 > x.1 || y.0 > y.1 {
            return Ok(None);
        }

        let (min_x, max_x, min_y, max_y) = (x.0 as f64, x.1 as f64, y.0 as f64, y.1 as f64);
        let wkb = if min_x == max_x && min_y == max_y {
            wkb_point((min_x, min_y))
        } else if min_x == max_x || min_y == max_y {
            wkb_linestring([(min_x, min_y), (max_x, max_y)].into_iter())
        } else {
            wkb_rect(min_x, min_y, max_x, max_y)
        }
        .map_err(|e| datafusion_common::DataFusionError::External(Box::new(e)))?;

        Ok(Some(Arc::new(Literal::new_with_metadata(
            ScalarValue::Binary(Some(wkb)),
            Some(self.field.metadata().into()),
        ))))
    }
}

/// A probe-side dynamic filter that a spatial join publishes its build side to
pub(crate) struct SpatialJoinDynamicFilter {
    filter: Arc<DynamicFilterPhysicalExpr>,
    target: DynamicFilterTarget,
    st_intersects: Arc<ScalarUDF>,
    probe_schema: SchemaRef,
    config: Arc<ConfigOptions>,
}

impl SpatialJoinDynamicFilter {
    pub fn new(
        filter: Arc<DynamicFilterPhysicalExpr>,
        target: DynamicFilterTarget,
        st_intersects: Arc<ScalarUDF>,
        probe_schema: SchemaRef,
        config: Arc<ConfigOptions>,
    ) -> Self {
        Self {
            filter,
            target,
            st_intersects,
            probe_schema,
            config,
        }
    }

    /// Publish envelopes that cover the build side and mark the filter complete
    ///
    /// If `envelopes` is `None` (the bounds of the build side are unknown), the
    /// filter keeps passing everything.
    pub fn finish(&self, envelopes: Option<Vec<BoundingBox>>) {
        if let Some(envelopes) = envelopes {
            let envelopes = reduce_envelopes(envelopes, MAX_DYNAMIC_FILTER_ENVELOPES);
            let result = self
                .target
                .filter_expr(
                    &envelopes,
                    &self.st_intersects,
                    &self.probe_schema,
                    &self.config,
                )
                .and_then(|expr| match expr {
                    Some(expr) => self.filter.update(expr),
                    None => Ok(()),
                });
            if let Err(e) = result {
                log::warn!("Failed to update spatial join dynamic filter: {e}");
            }
        }
        self.filter.mark_complete();
    }
}

/// Resolve the `ST_Intersects` function used in dynamic filters
///
/// Prefers the function registered in the session so that a scan that evaluates
/// the filter row by row uses the same implementation as queries; otherwise falls
/// back to the implementation this crate links.
pub(crate) fn st_intersects_udf(registered: Option<&Arc<ScalarUDF>>) -> Arc<ScalarUDF> {
    if let Some(udf) = registered {
        return Arc::clone(udf);
    }

    let kernels = sedona_geo::register::scalar_kernels()
        .into_iter()
        .find(|(name, _)| *name == "st_intersects")
        .map(|(_, kernels)| kernels)
        .unwrap_or_default();
    Arc::new(ScalarUDF::new_from_impl(SedonaScalarUDF::from_impl(
        "st_intersects",
        kernels,
    )))
}

/// Reduce `envelopes` to at most `max_count` envelopes that cover them
///
/// Empty envelopes are dropped. Envelopes that are next to each other in the input
/// are merged, so inputs ordered along a space-filling curve (such as the nodes of
/// one level of a packed R-tree) are merged into spatially compact groups.
pub(crate) fn reduce_envelopes(
    envelopes: impl IntoIterator<Item = BoundingBox>,
    max_count: usize,
) -> Vec<BoundingBox> {
    let envelopes: Vec<BoundingBox> = envelopes
        .into_iter()
        .filter(|envelope| !envelope.is_empty())
        .collect();
    if envelopes.len() <= max_count || max_count == 0 {
        return envelopes;
    }

    let chunk_size = envelopes.len().div_ceil(max_count);
    envelopes
        .chunks(chunk_size)
        .map(|chunk| {
            let mut merged = BoundingBox::empty();
            for envelope in chunk {
                merged.update_box(envelope);
            }
            merged
        })
        .collect()
}

/// Envelopes covering the build side according to its statistics
///
/// Returns `None` if the statistics don't bound the build side.
pub(crate) fn envelopes_from_statistics(stats: &GeoStatistics) -> Option<Vec<BoundingBox>> {
    match (stats.bbox(), stats.total_geometries()) {
        (Some(bbox), _) if bbox.x().is_wraparound() => None,
        (Some(bbox), _) if !bbox.is_empty() => Some(vec![bbox.clone()]),
        (_, Some(0)) => Some(vec![]),
        _ => None,
    }
}

fn is_planar_geometry(field: &arrow_schema::Field) -> bool {
    matches!(
        SedonaType::from_storage_field(field),
        Ok(SedonaType::Wkb(Edges::Planar, _)
            | SedonaType::WkbLarge(Edges::Planar, _)
            | SedonaType::WkbView(Edges::Planar, _))
    )
}

#[cfg(test)]
mod tests {
    use arrow_array::{BooleanArray, Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field};
    use datafusion_physical_expr::expressions::Column;
    use rstest::rstest;
    use sedona_expr::spatial_filter::{SpatialFilter, SpatialFilterFactory};
    use sedona_geometry::interval::Interval;
    use sedona_schema::{
        crs::lnglat,
        datatypes::{WKB_GEOGRAPHY, WKB_GEOMETRY, WKB_VIEW_GEOMETRY},
    };
    use sedona_testing::create::create_array;

    use super::*;
    use crate::spatial_predicate::{KNNPredicate, SpatialRelationType};

    #[rstest]
    #[case(JoinType::Inner, true)]
    #[case(JoinType::Left, true)]
    #[case(JoinType::LeftSemi, true)]
    #[case(JoinType::LeftAnti, true)]
    #[case(JoinType::LeftMark, true)]
    #[case(JoinType::RightSemi, true)]
    #[case(JoinType::Right, false)]
    #[case(JoinType::Full, false)]
    #[case(JoinType::RightAnti, false)]
    #[case(JoinType::RightMark, false)]
    fn target_join_types(#[case] join_type: JoinType, #[case] eligible: bool) {
        let build_schema = Schema::new(vec![WKB_GEOMETRY.to_storage_field("geom", true).unwrap()]);
        let probe_schema = Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            WKB_GEOMETRY.to_storage_field("geom", true).unwrap(),
        ]);
        let on = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            SpatialRelationType::Intersects,
        ));

        let target =
            DynamicFilterTarget::try_new(&on, join_type, &build_schema, &probe_schema).unwrap();
        assert_eq!(target.is_some(), eligible);
    }

    #[rstest]
    fn target_relations(
        #[values(
            SpatialRelationType::Intersects,
            SpatialRelationType::Contains,
            SpatialRelationType::Within,
            SpatialRelationType::Covers,
            SpatialRelationType::CoveredBy,
            SpatialRelationType::Touches,
            SpatialRelationType::Crosses,
            SpatialRelationType::Overlaps,
            SpatialRelationType::Equals
        )]
        relation_type: SpatialRelationType,
    ) {
        let build_schema = Schema::new(vec![WKB_GEOMETRY.to_storage_field("geom", true).unwrap()]);
        let probe_schema = Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            WKB_GEOMETRY.to_storage_field("geom", true).unwrap(),
        ]);
        let on = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            relation_type,
        ));

        let target =
            DynamicFilterTarget::try_new(&on, JoinType::Inner, &build_schema, &probe_schema)
                .unwrap()
                .unwrap();
        assert_eq!(target.column, Column::new("geom", 1));
        assert_eq!(target.field.as_ref(), probe_schema.field(1));
        assert_eq!(target.distance, 0.0);
    }

    #[test]
    fn target_distance() {
        let build_schema = Schema::new(vec![
            WKB_GEOMETRY.to_storage_field("geom", true).unwrap(),
            Field::new("dist", DataType::Float64, true),
        ]);
        let probe_schema = Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            WKB_GEOMETRY.to_storage_field("geom", true).unwrap(),
        ]);

        // A literal distance expands the build side
        let on = SpatialPredicate::Distance(DistancePredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            Arc::new(Literal::new(ScalarValue::Int64(Some(2)))),
            JoinSide::None,
        ));
        let target =
            DynamicFilterTarget::try_new(&on, JoinType::Inner, &build_schema, &probe_schema)
                .unwrap()
                .unwrap();
        assert_eq!(target.distance, 2.0);

        // A distance that varies by row, a negative distance and a null distance
        // can't be used
        for (distance, distance_side) in [
            (
                Arc::new(Column::new("dist", 1)) as Arc<dyn PhysicalExpr>,
                JoinSide::Left,
            ),
            (
                Arc::new(Literal::new(ScalarValue::Float64(Some(-1.0)))),
                JoinSide::None,
            ),
            (
                Arc::new(Literal::new(ScalarValue::Float64(None))),
                JoinSide::None,
            ),
        ] {
            let on = SpatialPredicate::Distance(DistancePredicate::new(
                Arc::new(Column::new("geom", 0)),
                Arc::new(Column::new("geom", 1)),
                distance,
                distance_side,
            ));
            let target =
                DynamicFilterTarget::try_new(&on, JoinType::Inner, &build_schema, &probe_schema)
                    .unwrap();
            assert!(target.is_none());
        }
    }

    #[test]
    fn target_ineligible_predicates() {
        let build_schema = Schema::new(vec![WKB_GEOMETRY.to_storage_field("geom", true).unwrap()]);
        let probe_schema = Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            WKB_GEOMETRY.to_storage_field("geom", true).unwrap(),
        ]);

        let knn = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 1)),
            Arc::new(Column::new("geom", 0)),
            5,
            false,
            JoinSide::Right,
        ));
        // The probe operand must be a column of the probe input
        let not_a_column = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Literal::new(ScalarValue::Binary(None))),
            SpatialRelationType::Intersects,
        ));
        let wrong_index = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 0)),
            SpatialRelationType::Intersects,
        ));

        for on in [knn, not_a_column, wrong_index] {
            let target =
                DynamicFilterTarget::try_new(&on, JoinType::Inner, &build_schema, &probe_schema)
                    .unwrap();
            assert!(target.is_none());
        }
    }

    #[rstest]
    #[case(WKB_GEOMETRY, WKB_GEOMETRY, true)]
    #[case(WKB_GEOMETRY, WKB_VIEW_GEOMETRY, true)]
    #[case(
        SedonaType::Wkb(Edges::Planar, lnglat()),
        SedonaType::WkbView(Edges::Planar, lnglat()),
        true
    )]
    #[case(WKB_GEOMETRY, SedonaType::Wkb(Edges::Planar, lnglat()), true)]
    #[case(WKB_GEOGRAPHY, WKB_GEOGRAPHY, false)]
    fn target_types(
        #[case] build_type: SedonaType,
        #[case] probe_type: SedonaType,
        #[case] eligible: bool,
    ) {
        let build_schema = Schema::new(vec![build_type.to_storage_field("geom", true).unwrap()]);
        let probe_schema = Schema::new(vec![probe_type.to_storage_field("geom", true).unwrap()]);
        let on = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 0)),
            SpatialRelationType::Intersects,
        ));

        let target =
            DynamicFilterTarget::try_new(&on, JoinType::Inner, &build_schema, &probe_schema)
                .unwrap();
        assert_eq!(target.is_some(), eligible);
    }

    #[test]
    fn filter_expr_prunes_and_evaluates() {
        let probe_type = SedonaType::Wkb(Edges::Planar, lnglat());
        let probe_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            probe_type.to_storage_field("geom", true).unwrap(),
        ]));
        let target = DynamicFilterTarget {
            column: Column::new("geom", 1),
            field: Arc::new(probe_schema.field(1).clone()),
            distance: 0.0,
        };
        let filter = target.create_dynamic_filter();
        assert!(target.matches(&filter));

        // A box, a point and a horizontal line
        let envelopes = [
            BoundingBox::xy((0.0, 1.0), (0.0, 1.0)),
            BoundingBox::xy((10.0, 10.0), (10.0, 10.0)),
            BoundingBox::xy((20.0, 30.0), (20.0, 20.0)),
        ];
        let expr = target
            .filter_expr(
                &envelopes,
                &st_intersects_udf(None),
                &probe_schema,
                &Arc::new(ConfigOptions::default()),
            )
            .unwrap()
            .unwrap();
        filter.update(Arc::clone(&expr)).unwrap();

        // The envelopes carry the probe column's type so that scans can prune with them
        let SpatialFilter::Or(lhs, distant_line) = SpatialFilterFactory::default()
            .try_from_expr(&filter.current().unwrap())
            .unwrap()
        else {
            panic!("expected an OR of the envelopes");
        };
        let SpatialFilter::Or(square, point) = *lhs else {
            panic!("expected an OR of the envelopes");
        };
        for (spatial_filter, (x, y)) in [
            (*square, ((0.0, 1.0), (0.0, 1.0))),
            (*point, ((10.0, 10.0), (10.0, 10.0))),
            (*distant_line, ((20.0, 30.0), (20.0, 20.0))),
        ] {
            let SpatialFilter::Intersects(column, bounds) = spatial_filter else {
                panic!("expected ST_Intersects()");
            };
            assert_eq!(column, Column::new("geom", 1));
            assert_eq!(bounds, BoundingBox::xy(x, y));
        }

        // The filter is also an exact expression that scans can evaluate row by row
        let batch = RecordBatch::try_new(
            Arc::clone(&probe_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
                create_array(
                    &[
                        Some("POINT (1 1)"),
                        Some("POINT (10 10)"),
                        Some("LINESTRING (25 0, 25 100)"),
                        Some("POINT (5 5)"),
                        None,
                    ],
                    &probe_type,
                ),
            ],
        )
        .unwrap();
        let result = filter
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            result.as_any().downcast_ref::<BooleanArray>().unwrap(),
            &BooleanArray::from(vec![Some(true), Some(true), Some(true), Some(false), None])
        );

        // Envelopes are expanded by the join distance
        let expanded_target = DynamicFilterTarget {
            distance: 0.5,
            ..target.clone()
        };
        let expr = expanded_target
            .filter_expr(
                &envelopes[1..2],
                &st_intersects_udf(None),
                &probe_schema,
                &Arc::new(ConfigOptions::default()),
            )
            .unwrap()
            .unwrap();
        let SpatialFilter::Intersects(_, bounds) = SpatialFilterFactory::default()
            .try_from_expr(&expr)
            .unwrap()
        else {
            panic!("expected ST_Intersects()");
        };
        assert_eq!(bounds, BoundingBox::xy((9.5, 10.5), (9.5, 10.5)));

        // An empty build side matches nothing
        let expr = target
            .filter_expr(
                &[],
                &st_intersects_udf(None),
                &probe_schema,
                &Arc::new(ConfigOptions::default()),
            )
            .unwrap()
            .unwrap();
        assert!(matches!(
            SpatialFilterFactory::default()
                .try_from_expr(&expr)
                .unwrap(),
            SpatialFilter::LiteralFalse
        ));

        // Unbounded envelopes can't be written as literals
        let expr = target
            .filter_expr(
                &[BoundingBox::xy(Interval::full(), (0.0, 1.0))],
                &st_intersects_udf(None),
                &probe_schema,
                &Arc::new(ConfigOptions::default()),
            )
            .unwrap();
        assert!(expr.is_none());
    }

    #[test]
    fn reduce_envelopes_merges_neighbours() {
        let envelopes = [
            BoundingBox::xy((0.0, 1.0), (0.0, 1.0)),
            BoundingBox::xy((1.0, 2.0), (0.0, 1.0)),
            BoundingBox::empty(),
            BoundingBox::xy((10.0, 11.0), (0.0, 1.0)),
            BoundingBox::xy((11.0, 12.0), (0.0, 1.0)),
            BoundingBox::xy((20.0, 21.0), (0.0, 1.0)),
        ];

        assert_eq!(reduce_envelopes(envelopes.clone(), 5), {
            let mut expected = envelopes.to_vec();
            expected.remove(2);
            expected
        });
        assert_eq!(
            reduce_envelopes(envelopes.clone(), 3),
            vec![
                BoundingBox::xy((0.0, 2.0), (0.0, 1.0)),
                BoundingBox::xy((10.0, 12.0), (0.0, 1.0)),
                BoundingBox::xy((20.0, 21.0), (0.0, 1.0)),
            ]
        );
        assert_eq!(
            reduce_envelopes(envelopes, 1),
            vec![BoundingBox::xy((0.0, 21.0), (0.0, 1.0))]
        );
    }

    #[test]
    fn envelopes_from_geo_statistics() {
        let stats = GeoStatistics::empty().with_bbox(Some(BoundingBox::xy((0.0, 1.0), (2.0, 3.0))));
        assert_eq!(
            envelopes_from_statistics(&stats),
            Some(vec![BoundingBox::xy((0.0, 1.0), (2.0, 3.0))])
        );
        assert_eq!(
            envelopes_from_statistics(&GeoStatistics::empty()),
            Some(vec![])
        );
        assert_eq!(
            envelopes_from_statistics(&GeoStatistics::unspecified()),
            None
        );
    }
}
