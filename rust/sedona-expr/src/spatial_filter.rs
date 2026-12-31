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
use std::{collections::HashMap, fmt::Debug, sync::Arc};

use arrow_schema::{DataType, Field, Schema};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{DataFusionError, Result, ScalarValue, exec_datafusion_err};
use datafusion_expr::{Expr, Operator};
use datafusion_physical_expr::{
    PhysicalExpr, ScalarFunctionExpr,
    expressions::{BinaryExpr, Column, Literal},
};
use geo_traits::Dimensions;
use sedona_common::sedona_internal_err;
use sedona_geometry::{
    bounding_box::BoundingBox,
    bounds::{WkbBounder2D, WkbBounder2DFactory, wkb_bounds_xy},
    interval::{Interval, IntervalTrait, WraparoundInterval},
    types::Edges,
};
use sedona_schema::{datatypes::SedonaType, schema::SedonaSchema};

use crate::{
    metadata_preserving_column::MetadataPreservingColumn,
    statistics::GeoStatistics,
    utils::{ParsedDistancePredicate, parse_distance_predicate},
};

// s2geography pads literal bounds by two radian epsilons (about 2.5e-14
// degrees), while file statistics may retain the original coordinates.
const GEOGRAPHY_MARGIN_DEGREES: f64 = 1e-13;

/// Simplified parsed spatial filter
///
/// This enumerator represents a parsed version of the [PhysicalExpr] provided as a
/// filter to an implementation of a table provider or file opener. This is intended
/// as a means by which to process an arbitrary PhysicalExpr against column statistics
/// to attempt pruning unnecessary files or parts of files specifically with respect
/// to a spatial filter (i.e., non-spatial filters we leave to an underlying
/// implementation).
#[derive(Debug, Clone)]
pub enum SpatialFilter {
    /// ST_Intersects(\<column\>, \<literal\>) or ST_Intersects(\<literal\>, \<column\>)
    Intersects(Column, BoundingBox),
    /// ST_Covers(\<column\>, \<literal\>) or ST_Covers(\<literal\>, \<column\>)
    Covers(Column, BoundingBox, Edges),
    /// ST_HasZ(\<column\>)
    HasZ(Column),
    /// Logical AND
    And(Box<SpatialFilter>, Box<SpatialFilter>),
    /// Logical OR
    Or(Box<SpatialFilter>, Box<SpatialFilter>),
    /// A literal FALSE, which is never true
    LiteralFalse,
    /// An expression we don't know about, which we assume could be true
    Unknown,
}

impl SpatialFilter {
    /// Compute the maximum extent of a filter for a specific column index
    ///
    /// Some spatial file formats have the ability to push down a bounding box
    /// into an index. This function allows deriving that bounding box based
    /// on what DataFusion provides, which is a physical expression.
    ///
    /// Note that this always succeeds; however, for a non-spatial expression or
    /// a non-spatial expression that is unsupported, the full bounding box is
    /// returned.
    pub fn filter_bbox(&self, column_name: &str) -> BoundingBox {
        match self {
            SpatialFilter::Intersects(column, bounding_box)
            | SpatialFilter::Covers(column, bounding_box, _) => {
                if column.name() == column_name {
                    return bounding_box.clone();
                }
            }
            SpatialFilter::And(lhs, rhs) => {
                let lhs_box = lhs.filter_bbox(column_name);
                let rhs_box = rhs.filter_bbox(column_name);
                if let Ok(bounds) = lhs_box.intersection(&rhs_box) {
                    return bounds;
                }
            }
            SpatialFilter::Or(lhs, rhs) => {
                let mut bounds = lhs.filter_bbox(column_name);
                bounds.update_box(&rhs.filter_bbox(column_name));
                return bounds;
            }
            SpatialFilter::LiteralFalse => {
                return BoundingBox::xy(Interval::empty(), Interval::empty());
            }
            SpatialFilter::HasZ(_) | SpatialFilter::Unknown => {}
        }

        BoundingBox::xy(Interval::full(), Interval::full())
    }

    /// Returns true if there is any chance the expression might be true
    ///
    /// In other words, returns false if and only if the expression is guaranteed
    /// to be false.
    pub fn evaluate(&self, table_stats: &TableGeoStatistics) -> Result<bool> {
        self.evaluate_internal(table_stats)
    }

    fn evaluate_internal(&self, table_stats: &TableGeoStatistics) -> Result<bool> {
        match self {
            SpatialFilter::Intersects(column, bounds) => Ok(Self::evaluate_intersects_bbox(
                table_stats.get(column)?,
                bounds,
            )),
            SpatialFilter::Covers(column, bounds, edges) => Ok(Self::evaluate_covers_bbox(
                table_stats.get(column)?,
                bounds,
                *edges,
            )),
            SpatialFilter::HasZ(column) => Ok(Self::evaluate_has_z(table_stats.get(column)?)),
            SpatialFilter::And(lhs, rhs) => Self::evaluate_and(lhs, rhs, table_stats),
            SpatialFilter::Or(lhs, rhs) => Self::evaluate_or(lhs, rhs, table_stats),
            SpatialFilter::LiteralFalse => Ok(false),
            SpatialFilter::Unknown => Ok(true),
        }
    }

    fn evaluate_intersects_bbox(column_stats: &GeoStatistics, bounds: &BoundingBox) -> bool {
        if let Some(bbox) = column_stats.bbox() {
            bbox.intersects(bounds)
        } else {
            true
        }
    }

    fn evaluate_covers_bbox(
        column_stats: &GeoStatistics,
        bounds: &BoundingBox,
        edges: Edges,
    ) -> bool {
        let Some(bbox) = column_stats.bbox() else {
            return true;
        };
        if edges != Edges::Spherical {
            return bbox.contains(bounds);
        }

        let x = bbox.x().expand_by(GEOGRAPHY_MARGIN_DEGREES);
        let y = bbox.y().expand_by(GEOGRAPHY_MARGIN_DEGREES);
        let (west, east) = (x.lo(), x.hi());
        // Writers can record a pole at a single longitude. Apply polar closure
        // to the padded bounds so they cover every longitude at either pole.
        let x = if y.intersects_value(90.0) || y.intersects_value(-90.0) || east - west >= 360.0 {
            WraparoundInterval::full()
        } else if west <= -180.0 {
            // Padding may carry an endpoint across the antimeridian.
            WraparoundInterval::new(west + 360.0, east)
        } else if east >= 180.0 {
            WraparoundInterval::new(west, east - 360.0)
        } else {
            x
        };
        BoundingBox::xyzm(x, y, *bbox.z(), *bbox.m()).contains(bounds)
    }

    fn evaluate_has_z(column_stats: &GeoStatistics) -> bool {
        if let Some(bbox) = column_stats.bbox()
            && let Some(z) = bbox.z()
            && z.is_empty()
        {
            return false;
        }

        if let Some(geometry_types) = column_stats.geometry_types() {
            for geometry_type in geometry_types {
                match geometry_type.dimensions() {
                    Dimensions::Xyz | Dimensions::Xyzm => return true,
                    _ => {}
                }
            }

            return false;
        }

        true
    }

    fn evaluate_and(lhs: &Self, rhs: &Self, table_stats: &TableGeoStatistics) -> Result<bool> {
        let maybe_lhs = lhs.evaluate_internal(table_stats)?;
        let maybe_rhs = rhs.evaluate_internal(table_stats)?;
        Ok(maybe_lhs && maybe_rhs)
    }

    fn evaluate_or(lhs: &Self, rhs: &Self, table_stats: &TableGeoStatistics) -> Result<bool> {
        let maybe_lhs = lhs.evaluate_internal(table_stats)?;
        let maybe_rhs = rhs.evaluate_internal(table_stats)?;
        Ok(maybe_lhs || maybe_rhs)
    }
}

/// Factory for creating [SpatialFilter] objects from expressions
#[derive(Debug, Clone, Default)]
pub struct SpatialFilterFactory {
    bounder_factory: WkbBounder2DFactory,
}

impl SpatialFilterFactory {
    /// Set the [WkbBounder2DFactory] for computing literal bounds
    pub fn with_bounder_factory(mut self, bounder_factory: WkbBounder2DFactory) -> Self {
        self.bounder_factory = bounder_factory;
        self
    }

    /// Construct a SpatialPredicate from a [PhysicalExpr]
    ///
    /// Parses expr to extract known expressions we can evaluate against statistics.
    pub fn try_from_expr(&self, expr: &Arc<dyn PhysicalExpr>) -> Result<SpatialFilter> {
        if let Some(spatial_filter) = self.try_from_range_predicate(expr)? {
            Ok(spatial_filter)
        } else if let Some(spatial_filter) = self.try_from_distance_predicate(expr)? {
            Ok(spatial_filter)
        } else if let Some(binary_expr) = expr.downcast_ref::<BinaryExpr>() {
            match binary_expr.op() {
                Operator::And => Ok(SpatialFilter::And(
                    Box::new(self.try_from_expr(binary_expr.left())?),
                    Box::new(self.try_from_expr(binary_expr.right())?),
                )),
                Operator::Or => Ok(SpatialFilter::Or(
                    Box::new(self.try_from_expr(binary_expr.left())?),
                    Box::new(self.try_from_expr(binary_expr.right())?),
                )),
                // Not a binary expression we know about
                _ => Ok(SpatialFilter::Unknown),
            }
        } else if let Some(literal) = expr.downcast_ref::<Literal>() {
            if let ScalarValue::Boolean(Some(value)) = literal.value() {
                match value {
                    true => Ok(SpatialFilter::Unknown),
                    false => Ok(SpatialFilter::LiteralFalse),
                }
            } else {
                // Not a literal we know about
                Ok(SpatialFilter::Unknown)
            }
        } else {
            // Not an expression we know about
            Ok(SpatialFilter::Unknown)
        }
    }

    /// Construct a SpatialPredicate from a logical [Expr].
    ///
    /// Parses `expr` to extract known expressions we can evaluate against statistics.
    /// Logical columns are resolved by name, so the index stored in the resulting
    /// [Column] is always zero.
    pub fn try_from_logical_expr(&self, expr: &Expr) -> Result<SpatialFilter> {
        let physical_expr = logical_to_physical_expr(expr)?;
        self.try_from_expr(&physical_expr)
    }

    fn try_from_range_predicate(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
    ) -> Result<Option<SpatialFilter>> {
        let Some(scalar_fun) = expr.downcast_ref::<ScalarFunctionExpr>() else {
            return Ok(None);
        };

        let raw_args = scalar_fun.args();
        let args = parse_args(raw_args);
        let fun_name = scalar_fun.fun().name();
        match fun_name {
            "st_intersects" | "st_touches" | "st_crosses" | "st_overlaps" => {
                if args.len() != 2 {
                    return sedona_internal_err!("unexpected argument count in filter evaluation");
                }

                match (&args[0], &args[1]) {
                    (ArgRef::Col(column), ArgRef::Lit(literal))
                    | (ArgRef::Lit(literal), ArgRef::Col(column)) => {
                        if !self.is_prunable_geospatial_literal(literal) {
                            return Ok(Some(SpatialFilter::Unknown));
                        }
                        match self.literal_bounds(literal, None) {
                            Ok(literal_bounds) => Ok(Some(SpatialFilter::Intersects(
                                column.clone(),
                                literal_bounds,
                            ))),
                            Err(e) => Err(DataFusionError::External(Box::new(e))),
                        }
                    }
                    // Not between a literal and a column
                    _ => Ok(Some(SpatialFilter::Unknown)),
                }
            }
            "st_equals" => {
                if args.len() != 2 {
                    return sedona_internal_err!("unexpected argument count in filter evaluation");
                }

                match (&args[0], &args[1]) {
                    (ArgRef::Col(column), ArgRef::Lit(literal))
                    | (ArgRef::Lit(literal), ArgRef::Col(column)) => {
                        self.containment_filter(column.clone(), literal).map(Some)
                    }
                    // Not between a literal and a column
                    _ => Ok(Some(SpatialFilter::Unknown)),
                }
            }
            "st_within" | "st_covered_by" | "st_coveredby" => {
                if args.len() != 2 {
                    return sedona_internal_err!("unexpected argument count in filter evaluation");
                }

                match (&args[0], &args[1]) {
                    (ArgRef::Col(column), ArgRef::Lit(literal)) => {
                        // column within/covered_by literal -> Intersects filter
                        if !self.is_prunable_geospatial_literal(literal) {
                            return Ok(Some(SpatialFilter::Unknown));
                        }
                        match self.literal_bounds(literal, None) {
                            Ok(literal_bounds) => Ok(Some(SpatialFilter::Intersects(
                                column.clone(),
                                literal_bounds,
                            ))),
                            Err(e) => Err(DataFusionError::External(Box::new(e))),
                        }
                    }
                    (ArgRef::Lit(literal), ArgRef::Col(column)) => {
                        // literal within/covered_by column -> Covers filter
                        self.containment_filter(column.clone(), literal).map(Some)
                    }
                    // Not between a literal and a column
                    _ => Ok(Some(SpatialFilter::Unknown)),
                }
            }
            "st_contains" | "st_covers" => {
                if args.len() != 2 {
                    return sedona_internal_err!("unexpected argument count in filter evaluation");
                }

                match (&args[0], &args[1]) {
                    (ArgRef::Col(column), ArgRef::Lit(literal)) => {
                        // column contains/covers literal -> Covers filter
                        // (column's bbox must fully cover literal's bbox)
                        self.containment_filter(column.clone(), literal).map(Some)
                    }
                    (ArgRef::Lit(literal), ArgRef::Col(column)) => {
                        // literal contains/covers column -> Intersects filter
                        // (if literal contains column, they must at least intersect)
                        if !self.is_prunable_geospatial_literal(literal) {
                            return Ok(Some(SpatialFilter::Unknown));
                        }
                        match self.literal_bounds(literal, None) {
                            Ok(literal_bounds) => Ok(Some(SpatialFilter::Intersects(
                                column.clone(),
                                literal_bounds,
                            ))),
                            Err(e) => Err(DataFusionError::External(Box::new(e))),
                        }
                    }
                    // Not between a literal and a column
                    _ => Ok(Some(SpatialFilter::Unknown)),
                }
            }
            "st_hasz" => {
                if args.len() != 1 {
                    return sedona_internal_err!("unexpected argument count in filter evaluation");
                }

                match &args[0] {
                    ArgRef::Col(column) => Ok(Some(SpatialFilter::HasZ(column.clone()))),
                    _ => Ok(Some(SpatialFilter::Unknown)),
                }
            }
            _ => Ok(None),
        }
    }

    fn try_from_distance_predicate(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
    ) -> Result<Option<SpatialFilter>> {
        let Some(ParsedDistancePredicate {
            arg0,
            arg1,
            arg_distance,
            ..
        }) = parse_distance_predicate(expr)
        else {
            return Ok(None);
        };

        let raw_args = [arg0, arg1, arg_distance];
        let args = parse_args(&raw_args);

        match (&args[0], &args[1], &args[2]) {
            (ArgRef::Col(column), ArgRef::Lit(literal), ArgRef::Lit(distance))
            | (ArgRef::Lit(literal), ArgRef::Col(column), ArgRef::Lit(distance)) => {
                if !self.is_prunable_geospatial_literal(literal) {
                    return Ok(Some(SpatialFilter::Unknown));
                }

                let ScalarValue::Float64(distance_opt) =
                    distance.value().cast_to(&DataType::Float64)?
                else {
                    return sedona_internal_err!("Unexpected cast result from scalar distance");
                };

                if let Some(distance) = distance_opt {
                    if distance.is_nan() || distance < 0.0 {
                        Ok(None)
                    } else {
                        let expanded_bounds = self.literal_bounds(literal, Some(distance))?;
                        Ok(Some(SpatialFilter::Intersects(
                            column.clone(),
                            expanded_bounds,
                        )))
                    }
                } else {
                    // Null distance
                    Ok(None)
                }
            }
            // Not between a literal and a column
            _ => Ok(Some(SpatialFilter::Unknown)),
        }
    }

    fn is_prunable_geospatial_literal(&self, literal: &Literal) -> bool {
        let Ok(literal_field) = literal.return_field(&Schema::empty()) else {
            return false;
        };
        let Ok(sedona_type) = SedonaType::from_storage_field(&literal_field) else {
            return false;
        };

        match sedona_type {
            SedonaType::Wkb(edges, _)
            | SedonaType::WkbLarge(edges, _)
            | SedonaType::WkbView(edges, _) => {
                self.bounder_factory.bounder_for_edge_type(edges).is_some()
            }
            _ => false,
        }
    }

    // Planar edges stay within their endpoints' XY bounds. Spherical edges can
    // reach a higher latitude or cross the antimeridian, and their bounds are
    // padded for roundoff. Containment therefore needs the literal's edge type.
    // DataFusion's logical and physical protobuf codecs preserve the WKB bytes
    // but drop the literal's Arrow extension metadata, which carries that type.
    // In that case we can still test for intersection with the vertex bounds.
    fn containment_filter(&self, column: Column, literal: &Literal) -> Result<SpatialFilter> {
        let field = literal.return_field(&Schema::empty())?;
        if field.extension_type_name().is_none() {
            return Ok(Self::untyped_containment_filter(column, literal.value()));
        }

        let Ok(
            SedonaType::Wkb(edges, _)
            | SedonaType::WkbLarge(edges, _)
            | SedonaType::WkbView(edges, _),
        ) = SedonaType::from_storage_field(&field)
        else {
            return Ok(SpatialFilter::Unknown);
        };
        let Some(bounder) = self.bounder_factory.bounder_for_edge_type(edges) else {
            return Ok(SpatialFilter::Unknown);
        };
        let bounds = Self::bound_literal(literal, bounder, None)?;
        Ok(SpatialFilter::Covers(column, bounds, edges))
    }

    fn untyped_containment_filter(column: Column, value: &ScalarValue) -> SpatialFilter {
        let (ScalarValue::Binary(Some(bytes))
        | ScalarValue::LargeBinary(Some(bytes))
        | ScalarValue::BinaryView(Some(bytes))) = value
        else {
            return SpatialFilter::Unknown;
        };
        let Ok(vertices) = wkb_bounds_xy(bytes) else {
            return SpatialFilter::Unknown;
        };
        if vertices.is_empty() {
            return SpatialFilter::Unknown;
        }

        // A geometry covering a nonempty literal must cover its vertices under
        // either edge model. Their XY box suffices for an intersection test.
        let mut bounds = vertices.expand_by(GEOGRAPHY_MARGIN_DEGREES);
        if vertices.y().lo() < -90.0 || vertices.y().hi() > 90.0 {
            // Keep both the original coordinates and any normalized geography.
            bounds.update_box(&BoundingBox::xy((-180, 180), (-90, 90)));
        } else if bounds.y().lo() <= -90.0
            || bounds.y().hi() >= 90.0
            || bounds.x().lo() <= -180.0
            || bounds.x().hi() >= 180.0
        {
            // A pole or a wrapped longitude can have a different X in the file.
            bounds.update_box(&BoundingBox::xy((-180, 180), *vertices.y()));
        }
        SpatialFilter::Intersects(column, bounds)
    }

    /// Compute bounding box for a literal geometry/geography value
    ///
    /// Optionally expand the bounds by a given distance (in meters for geography).
    pub fn literal_bounds(&self, literal: &Literal, distance: Option<f64>) -> Result<BoundingBox> {
        let literal_field = literal.return_field(&Schema::empty())?;
        let sedona_type = SedonaType::from_storage_field(&literal_field)?;

        let edges = match sedona_type {
            SedonaType::Wkb(edges, _)
            | SedonaType::WkbLarge(edges, _)
            | SedonaType::WkbView(edges, _) => edges,
            _ => {
                return sedona_internal_err!(
                    "Unexpected scalar type in filter expression ({sedona_type:?})"
                );
            }
        };

        let Some(bounder) = self.bounder_factory.bounder_for_edge_type(edges) else {
            return sedona_internal_err!("Can't resolve bounder for edge type {edges:?}");
        };

        Self::bound_literal(literal, bounder, distance)
    }

    fn bound_literal(
        literal: &Literal,
        mut bounder: Box<dyn WkbBounder2D>,
        distance: Option<f64>,
    ) -> Result<BoundingBox> {
        let wkb_bytes = match literal.value() {
            ScalarValue::Binary(maybe_vec)
            | ScalarValue::LargeBinary(maybe_vec)
            | ScalarValue::BinaryView(maybe_vec) => {
                if let Some(vec) = maybe_vec {
                    vec
                } else {
                    return Ok(BoundingBox::empty());
                }
            }
            value => {
                return sedona_internal_err!("Expected a WKB literal, got {}", value.data_type());
            }
        };

        bounder.update_wkb_bytes(wkb_bytes).map_err(|e| {
            exec_datafusion_err!("Error computing bounds for literal in pruning expression: {e}")
        })?;

        if let Some(distance) = distance {
            bounder
                .expand_by_distance(distance, None)
                .map_err(|e| exec_datafusion_err!("Error expanding literal bounds: {e}"))?;
        }

        let (x, y) = bounder.finish();
        Ok(BoundingBox::xy(x, y))
    }
}

/// Convert the small logical-expression subset understood by the spatial filter
/// parser to its physical counterparts. This keeps logical and physical parsing
/// on the same implementation path.
fn logical_to_physical_expr(expr: &Expr) -> Result<Arc<dyn PhysicalExpr>> {
    match expr {
        Expr::Column(column) => Ok(Arc::new(Column::new(&column.name, 0))),
        Expr::Literal(value, metadata) => Ok(Arc::new(Literal::new_with_metadata(
            value.clone(),
            metadata.clone(),
        ))),
        Expr::BinaryExpr(binary) => Ok(Arc::new(BinaryExpr::new(
            logical_to_physical_expr(&binary.left)?,
            binary.op,
            logical_to_physical_expr(&binary.right)?,
        ))),
        Expr::ScalarFunction(function) => {
            let args = function
                .args
                .iter()
                .map(logical_to_physical_expr)
                .collect::<Result<Vec<_>>>()?;
            let return_type = if function.func.name() == "st_distance" {
                DataType::Float64
            } else {
                DataType::Boolean
            };
            Ok(Arc::new(ScalarFunctionExpr::new(
                function.func.name(),
                Arc::clone(&function.func),
                args,
                Arc::new(Field::new("", return_type, true)),
                Arc::new(ConfigOptions::default()),
            )))
        }
        // Preserve an unsupported node as a physical expression that the shared
        // argument parser will classify as `Other`.
        _ => Ok(Arc::new(UnknownSentinelExpr)),
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct UnknownSentinelExpr;

impl std::fmt::Display for UnknownSentinelExpr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnknownSentinelExpr")
    }
}

impl PhysicalExpr for UnknownSentinelExpr {
    fn evaluate(
        &self,
        _batch: &arrow_array::RecordBatch,
    ) -> Result<datafusion_expr::ColumnarValue> {
        sedona_internal_err!("Unexpected call to evaluate()")
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(self)
    }

    fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnknownSentinelExpr")
    }
}

/// Table GeoStatistics
///
/// Enables providing a collection of GeoStatistics to [SpatialFilter::evaluate]
/// such that attempts to access out-of-bounds values results in a readable
/// error.
pub enum TableGeoStatistics {
    /// Provide statistics for every Column in the table. These must be
    /// [GeoStatistics::unspecified] for non-spatial columns.
    ///
    /// These are resolved using [Column::index].
    ByPosition(Vec<GeoStatistics>),

    /// Provide statistics for specific named columns. Columns not included
    /// are treated as [GeoStatistics::unspecified].
    ///
    /// These are resolved using [Column::name]. This may be used for logical
    /// expressions (where columns are resolved by name) or as a workaround
    /// for physical expressions where the index is relative to a projected
    /// schema <https://github.com/apache/sedona-db/issues/389>.
    ByName(HashMap<String, GeoStatistics>),
}

impl TableGeoStatistics {
    /// Construct TableGeoStatistics with no columns
    pub fn empty() -> Self {
        TableGeoStatistics::ByPosition(vec![])
    }

    /// Construct TableGeoStatistics from a slice of all column statistics and a schema
    pub fn try_from_stats_and_schema(
        column_stats: &[GeoStatistics],
        schema: &Schema,
    ) -> Result<Self> {
        let mut stats_map = HashMap::new();
        for i in schema.geometry_column_indices()? {
            stats_map.insert(schema.field(i).name().to_string(), column_stats[i].clone());
        }
        Ok(Self::ByName(stats_map))
    }

    /// For a given [Column], obtain [GeoStatistics]
    ///
    /// This will error if the provided statistics have an index out of bounds.
    /// Names that cannot be resolved will be treated as unspecified.
    fn get(&self, column: &Column) -> Result<&GeoStatistics> {
        match self {
            Self::ByPosition(items) => {
                if column.index() >= items.len() {
                    sedona_internal_err!(
                        "Can't obtain GeoStatistics for column at index {} from schema with {} columns",
                        column.index(),
                        items.len()
                    )
                } else {
                    Ok(&items[column.index()])
                }
            }
            Self::ByName(items) => {
                if let Some(item) = items.get(column.name()) {
                    Ok(item)
                } else {
                    Ok(&GeoStatistics::UNSPECIFIED)
                }
            }
        }
    }
}

// Useful for testing (create from a single GeoStatistics)
impl From<GeoStatistics> for TableGeoStatistics {
    fn from(value: GeoStatistics) -> Self {
        TableGeoStatistics::ByPosition(vec![value])
    }
}

/// Internal utility to help match physical expression types
enum ArgRef<'a> {
    Col(Column),
    Lit(&'a Literal),
    Other,
}

fn parse_args(args: &[Arc<dyn PhysicalExpr>]) -> Vec<ArgRef<'_>> {
    args.iter().map(parse_arg).collect::<Vec<_>>()
}

fn parse_arg(arg: &Arc<dyn PhysicalExpr>) -> ArgRef<'_> {
    if let Some(column_wrapper) = arg.downcast_ref::<MetadataPreservingColumn>() {
        return parse_arg(column_wrapper.inner());
    }

    if let Some(column) = arg.downcast_ref::<Column>() {
        ArgRef::Col(column.clone())
    } else if let Some(column_wrapper) = arg.downcast_ref::<MetadataPreservingColumn>() {
        if let Some(column) = column_wrapper.inner().downcast_ref::<Column>() {
            ArgRef::Col(column.clone())
        } else {
            ArgRef::Other
        }
    } else if let Some(literal) = arg.downcast_ref::<Literal>() {
        ArgRef::Lit(literal)
    } else {
        ArgRef::Other
    }
}

#[cfg(test)]
mod test {
    use arrow_schema::{DataType, Field};
    use datafusion_common::config::ConfigOptions;
    use datafusion_expr::{
        ScalarUDF, Signature, SimpleScalarUDF, Volatility, expr::ScalarFunction,
    };
    use rstest::rstest;
    use sedona_geometry::{
        bounding_box::BoundingBox, bounds::WkbGeometryBounder, interval::Interval, types::Edges,
    };
    use sedona_schema::datatypes::{WKB_GEOGRAPHY, WKB_GEOMETRY};
    use sedona_testing::create::create_scalar;

    use super::*;

    fn dummy_st_hasz() -> ScalarUDF {
        SimpleScalarUDF::new_with_signature(
            "st_hasz",
            Signature::any(2, Volatility::Immutable),
            DataType::Boolean,
            Arc::new(|_args| Ok(ScalarValue::Boolean(Some(true)).into())),
        )
        .into()
    }

    fn dummy_unrelated() -> ScalarUDF {
        SimpleScalarUDF::new_with_signature(
            "st_not_a_predicate",
            Signature::any(2, Volatility::Immutable),
            DataType::Boolean,
            Arc::new(|_args| Ok(ScalarValue::Boolean(Some(true)).into())),
        )
        .into()
    }

    fn create_dummy_spatial_function(name: &str, arg_count: usize) -> ScalarUDF {
        SimpleScalarUDF::new_with_signature(
            name,
            Signature::any(arg_count, Volatility::Immutable),
            DataType::Boolean,
            Arc::new(|_args| Ok(ScalarValue::Boolean(Some(true)).into())),
        )
        .into()
    }

    #[test]
    fn predicate_intersects() {
        let factory = SpatialFilterFactory::default();
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let literal = Literal::new_with_metadata(
            create_scalar(Some("POINT (1 2)"), &WKB_GEOMETRY),
            Some(storage_field.metadata().into()),
        );
        let bounds = factory.literal_bounds(&literal, None).unwrap();

        let stats_no_info = TableGeoStatistics::from(GeoStatistics::unspecified());
        let stats_intersecting = TableGeoStatistics::from(
            GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy((0.5, 1.5), (1.5, 2.5)))),
        );
        let col0 = Column::new("col0", 0);

        assert!(
            SpatialFilter::Intersects(col0.clone(), bounds.clone())
                .evaluate(&stats_no_info)
                .unwrap()
        );
        assert!(
            SpatialFilter::Intersects(col0.clone(), bounds.clone())
                .evaluate(&stats_intersecting)
                .unwrap()
        );

        let stats_empty_bbox = TableGeoStatistics::from(
            GeoStatistics::unspecified()
                .with_bbox(Some(BoundingBox::xy(Interval::empty(), Interval::empty()))),
        );

        assert!(
            !SpatialFilter::Intersects(col0.clone(), bounds.clone())
                .evaluate(&stats_empty_bbox)
                .unwrap()
        );

        let unrelated_literal = Literal::new(ScalarValue::Null);

        let err = factory
            .literal_bounds(&unrelated_literal, None)
            .unwrap_err();
        assert!(
            err.message()
                .contains("Unexpected scalar type in filter expression"),
            "Actual error was:\n{}",
            err.message()
        );
    }

    #[test]
    fn predicate_covers() {
        let factory = SpatialFilterFactory::default();
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let literal = Literal::new_with_metadata(
            create_scalar(Some("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))"), &WKB_GEOMETRY),
            Some(storage_field.metadata().into()),
        );
        let bounds = factory.literal_bounds(&literal, None).unwrap();

        let stats_no_info = TableGeoStatistics::from(GeoStatistics::unspecified());
        let stats_covered = TableGeoStatistics::from(
            GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy((0, 4), (0, 4)))),
        );
        let stats_not_covered = TableGeoStatistics::from(
            GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy((3.0, 3.0), (5.0, 5.0)))),
        );
        let col0 = Column::new("col0", 0);

        // Covers should return true when column bbox is fully contained in literal bounds
        assert!(
            SpatialFilter::Covers(col0.clone(), bounds.clone(), Edges::Planar)
                .evaluate(&stats_no_info)
                .unwrap()
        );
        assert!(
            SpatialFilter::Covers(col0.clone(), bounds.clone(), Edges::Planar)
                .evaluate(&stats_covered)
                .unwrap()
        );
        assert!(
            !SpatialFilter::Covers(col0.clone(), bounds.clone(), Edges::Planar)
                .evaluate(&stats_not_covered)
                .unwrap()
        );

        // A fixed margin in geometry units would hide this nearby miss.
        let tiny_bounds = BoundingBox::xy((0.0, 1e-15), (0.0, 1e-15));
        let tiny_stats = TableGeoStatistics::from(
            GeoStatistics::unspecified()
                .with_bbox(Some(BoundingBox::xy((3e-15, 3e-15), (3e-15, 3e-15)))),
        );
        assert!(
            !SpatialFilter::Covers(col0, tiny_bounds, Edges::Planar)
                .evaluate(&tiny_stats)
                .unwrap()
        );
    }

    #[test]
    fn predicate_covers_expands_statistics() {
        let column = Column::new("col0", 0);
        let literal_bounds =
            BoundingBox::xy((3.0 - 3e-14, 3.0 + 3e-14), (3.0 - 3e-14, 3.0 + 3e-14));
        let tight_stats = TableGeoStatistics::from(
            GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy((3.0, 3.0), (3.0, 3.0)))),
        );
        let distant_stats = TableGeoStatistics::from(
            GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy((4.0, 4.0), (4.0, 4.0)))),
        );

        assert!(
            SpatialFilter::Covers(column.clone(), literal_bounds.clone(), Edges::Spherical)
                .evaluate(&tight_stats)
                .unwrap()
        );
        assert!(
            !SpatialFilter::Covers(column.clone(), literal_bounds.clone(), Edges::Spherical)
                .evaluate(&distant_stats)
                .unwrap()
        );
        let wrapped_stats = TableGeoStatistics::from(
            GeoStatistics::unspecified()
                .with_bbox(Some(BoundingBox::xy((170.0, -170.0), (3.0, 3.0)))),
        );
        let antimeridian_bounds = BoundingBox::xy((179.0 - 3e-14, 179.0 + 3e-14), (3.0, 3.0));
        assert!(
            SpatialFilter::Covers(column.clone(), antimeridian_bounds, Edges::Spherical)
                .evaluate(&wrapped_stats)
                .unwrap()
        );
        assert!(
            SpatialFilter::Covers(column, literal_bounds, Edges::Spherical)
                .evaluate(&TableGeoStatistics::from(GeoStatistics::unspecified()))
                .unwrap()
        );
    }

    #[rstest]
    #[case((90.0, 180.0), (90.0, (-180.0_f64).next_up()), true)]
    #[case((-180.0, -90.0), (180.0_f64.next_down(), -90.0), true)]
    #[case((90.0, 180.0), (90.0, -179.0), false)]
    #[case((-180.0, -90.0), (179.0, -90.0), false)]
    #[case((170.0, -170.0), (0.0, 0.0), false)]
    #[case(((-180.0_f64).next_up(), 180.0), (-180.0, 180.0), true)]
    fn geography_containment_pads_across_antimeridian(
        #[case] stored_x: (f64, f64),
        #[case] literal_x: (f64, f64),
        #[case] expected: bool,
    ) {
        let stats = GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy(stored_x, (0, 1))));
        let literal = BoundingBox::xy(literal_x, (0, 1));
        assert_eq!(
            SpatialFilter::evaluate_covers_bbox(&stats, &literal, Edges::Spherical),
            expected
        );
    }

    #[rstest]
    fn geography_containment_accepts_narrow_pole_statistics(#[values(-90.0, 90.0)] pole: f64) {
        let stats =
            GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy((50, 50), (pole, pole))));
        let literal = BoundingBox::xy((-180, 180), (pole, pole));
        assert!(SpatialFilter::evaluate_covers_bbox(
            &stats,
            &literal,
            Edges::Spherical
        ));
        assert!(!SpatialFilter::evaluate_covers_bbox(
            &stats,
            &literal,
            Edges::Planar
        ));

        let opposite = BoundingBox::xy((-180, 180), (-pole, -pole));
        assert!(!SpatialFilter::evaluate_covers_bbox(
            &stats,
            &opposite,
            Edges::Spherical
        ));
    }

    #[test]
    fn geography_containment_predicates_use_covers() {
        // A planar bounder is sufficient here to exercise geography type dispatch.
        let factory = SpatialFilterFactory::default().with_bounder_factory(
            WkbBounder2DFactory::default()
                .with_bounder(Edges::Spherical, Arc::new(WkbGeometryBounder::default())),
        );
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("geography", 0));
        let field = WKB_GEOGRAPHY.to_storage_field("", true).unwrap();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new_with_metadata(
            create_scalar(Some("POINT (3 3)"), &WKB_GEOGRAPHY),
            Some(field.metadata().into()),
        ));

        for (name, reversed) in [
            ("st_equals", false),
            ("st_equals", true),
            ("st_contains", false),
            ("st_covers", false),
            ("st_within", true),
            ("st_covered_by", true),
            ("st_coveredby", true),
        ] {
            let args = if reversed {
                vec![literal.clone(), column.clone()]
            } else {
                vec![column.clone(), literal.clone()]
            };
            let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
                name,
                Arc::new(create_dummy_spatial_function(name, 2)),
                args,
                Arc::new(Field::new("", DataType::Boolean, true)),
                Arc::new(ConfigOptions::default()),
            ));
            assert!(
                matches!(
                    factory.try_from_expr(&expr).unwrap(),
                    SpatialFilter::Covers(_, _, Edges::Spherical)
                ),
                "{name} with reversed={reversed} should use containment pruning"
            );
        }
    }

    #[rstest]
    #[case("st_equals", false)]
    #[case("st_equals", true)]
    #[case("st_contains", false)]
    #[case("st_covers", false)]
    #[case("st_within", true)]
    #[case("st_covered_by", true)]
    #[case("st_coveredby", true)]
    fn containment_without_literal_metadata(#[case] name: &str, #[case] reversed: bool) {
        let column = datafusion_expr::col("g");
        let literal = Expr::Literal(
            create_scalar(Some("LINESTRING (179 0, 180 0)"), &WKB_GEOGRAPHY),
            None,
        );
        let args = if reversed {
            vec![literal, column]
        } else {
            vec![column, literal]
        };
        let expr = Expr::ScalarFunction(ScalarFunction {
            func: Arc::new(create_dummy_spatial_function(name, 2)),
            args,
        });
        let factory = SpatialFilterFactory::default();
        let filter = factory.try_from_logical_expr(&expr).unwrap();
        assert!(matches!(filter, SpatialFilter::Intersects(_, _)));

        // An overlapping group can survive even if it only contains one endpoint,
        // expressed on the opposite side of the antimeridian.
        let stats = |y| {
            TableGeoStatistics::from(
                GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy((-180, -180), (y, y)))),
            )
        };
        assert!(filter.evaluate(&stats(0)).unwrap());
        assert!(!filter.evaluate(&stats(40)).unwrap());
    }

    #[test]
    fn untyped_literal_bounds_keep_equivalent_coordinates() {
        use sedona_schema::datatypes::{WKB_LARGE_GEOMETRY, WKB_VIEW_GEOGRAPHY};

        for (wkt, storage, x, y) in [
            ("POINT (50 90)", WKB_VIEW_GEOGRAPHY, -40, 90),
            ("POINT (350 20)", WKB_LARGE_GEOMETRY, -10, 20),
            ("POINT (10 100)", WKB_GEOMETRY, 10, 100),
        ] {
            let value = create_scalar(Some(wkt), &storage);
            let filter =
                SpatialFilterFactory::untyped_containment_filter(Column::new("g", 0), &value);
            assert!(matches!(filter, SpatialFilter::Intersects(_, _)));
            let stats =
                GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy((x, x), (y, y))));
            assert!(filter.evaluate(&TableGeoStatistics::from(stats)).unwrap());
        }

        for value in [
            ScalarValue::Null,
            ScalarValue::Binary(None),
            ScalarValue::Binary(Some(vec![])),
            create_scalar(Some("POINT EMPTY"), &WKB_GEOMETRY),
        ] {
            assert!(matches!(
                SpatialFilterFactory::untyped_containment_filter(Column::new("g", 0), &value),
                SpatialFilter::Unknown
            ));
        }
    }

    #[test]
    fn predicate_has_z() {
        let col0 = Column::new("col0", 0);
        let has_z = SpatialFilter::HasZ(col0.clone());

        let stats_z_geometry_types = TableGeoStatistics::from(
            GeoStatistics::unspecified()
                .try_with_str_geometry_types(Some(&["POINT Z"]))
                .unwrap(),
        );
        let stats_z_bbox = TableGeoStatistics::from(GeoStatistics::unspecified().with_bbox(Some(
            BoundingBox::xyzm((0, 1), (2, 3), Some((4, 5).into()), None),
        )));
        let stats_no_info = TableGeoStatistics::from(GeoStatistics::unspecified());

        assert!(has_z.evaluate(&stats_z_geometry_types).unwrap());
        assert!(has_z.evaluate(&stats_z_bbox).unwrap());
        assert!(has_z.evaluate(&stats_no_info).unwrap());

        let stats_no_z_geometry_types = TableGeoStatistics::from(
            GeoStatistics::unspecified()
                .try_with_str_geometry_types(Some(&["POINT"]))
                .unwrap(),
        );
        let stats_no_z_bbox =
            TableGeoStatistics::from(GeoStatistics::unspecified().with_bbox(Some(
                BoundingBox::xyzm((0, 1), (2, 3), Some(Interval::empty()), None),
            )));

        assert!(!has_z.evaluate(&stats_no_z_geometry_types).unwrap());
        assert!(!has_z.evaluate(&stats_no_z_bbox).unwrap());
    }

    #[test]
    fn predicate_other() {
        assert!(
            !SpatialFilter::LiteralFalse
                .evaluate(&TableGeoStatistics::empty())
                .unwrap()
        );
        assert!(
            SpatialFilter::Unknown
                .evaluate(&TableGeoStatistics::empty())
                .unwrap()
        );

        assert!(
            SpatialFilter::And(
                Box::new(SpatialFilter::Unknown),
                Box::new(SpatialFilter::Unknown)
            )
            .evaluate(&TableGeoStatistics::empty())
            .unwrap()
        );

        assert!(
            !SpatialFilter::And(
                Box::new(SpatialFilter::Unknown),
                Box::new(SpatialFilter::LiteralFalse)
            )
            .evaluate(&TableGeoStatistics::empty())
            .unwrap()
        );

        assert!(
            SpatialFilter::Or(
                Box::new(SpatialFilter::Unknown),
                Box::new(SpatialFilter::Unknown)
            )
            .evaluate(&TableGeoStatistics::empty())
            .unwrap()
        );

        assert!(
            SpatialFilter::Or(
                Box::new(SpatialFilter::Unknown),
                Box::new(SpatialFilter::LiteralFalse)
            )
            .evaluate(&TableGeoStatistics::empty())
            .unwrap()
        );

        assert!(
            !SpatialFilter::Or(
                Box::new(SpatialFilter::LiteralFalse),
                Box::new(SpatialFilter::LiteralFalse)
            )
            .evaluate(&TableGeoStatistics::empty())
            .unwrap()
        );
    }

    #[test]
    fn predicate_from_expr_errors() {
        let factory = SpatialFilterFactory::default();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(ScalarValue::Null));
        let unrelated = dummy_unrelated();

        // Not a scalar function
        assert!(matches!(
            factory.try_from_expr(&literal).unwrap(),
            SpatialFilter::Unknown
        ));

        // Not a predicate
        let expr_no_args: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "intersects",
            Arc::new(unrelated),
            vec![],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        assert!(matches!(
            factory.try_from_expr(&expr_no_args).unwrap(),
            SpatialFilter::Unknown
        ));
    }

    #[test]
    fn predicate_from_logical_expr() {
        let factory = SpatialFilterFactory::default();
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let literal = Expr::Literal(
            create_scalar(Some("POINT (1 2)"), &WKB_GEOMETRY),
            Some(storage_field.metadata().clone().into()),
        );
        let intersects = create_dummy_spatial_function("st_intersects", 2);
        let spatial_expr = Expr::ScalarFunction(ScalarFunction {
            func: Arc::new(intersects),
            args: vec![datafusion_expr::col("geometry"), literal.clone()],
        });

        let predicate = factory.try_from_logical_expr(&spatial_expr).unwrap();
        let SpatialFilter::Intersects(column, bounds) = predicate else {
            panic!("expected an intersects filter");
        };
        assert_eq!(column.name(), "geometry");
        assert_eq!(column.index(), 0);
        assert!(bounds.contains(&BoundingBox::xy((1.0, 1.0), (2.0, 2.0))));

        let combined = spatial_expr.and(Expr::Literal(ScalarValue::Boolean(Some(false)), None));
        let predicate = factory.try_from_logical_expr(&combined).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::And(_, rhs) if matches!(*rhs, SpatialFilter::LiteralFalse))
        );

        let distance = create_dummy_spatial_function("st_dwithin", 3);
        let distance_expr = Expr::ScalarFunction(ScalarFunction {
            func: Arc::new(distance),
            args: vec![
                datafusion_expr::col("geometry"),
                literal.clone(),
                Expr::Literal(ScalarValue::Float64(Some(10.0)), None),
            ],
        });
        assert!(matches!(
            factory.try_from_logical_expr(&distance_expr).unwrap(),
            SpatialFilter::Intersects(_, _)
        ));

        let st_distance = create_dummy_spatial_function("st_distance", 2);
        let distance_comparison = Expr::ScalarFunction(ScalarFunction {
            func: Arc::new(st_distance),
            args: vec![datafusion_expr::col("geometry"), literal.clone()],
        })
        .lt_eq(Expr::Literal(ScalarValue::Float64(Some(10.0)), None));
        assert!(matches!(
            factory.try_from_logical_expr(&distance_comparison).unwrap(),
            SpatialFilter::Intersects(_, _)
        ));

        let unsupported = datafusion_expr::col("geometry").alias("aliased_geometry");
        assert!(matches!(
            factory.try_from_logical_expr(&unsupported).unwrap(),
            SpatialFilter::Unknown
        ));
    }

    #[rstest]
    fn predicate_from_expr_commutative_intersects_functions(
        #[values("st_intersects", "st_touches", "st_crosses", "st_overlaps")] func_name: &str,
    ) {
        let factory = SpatialFilterFactory::default();
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("geometry", 0));
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new_with_metadata(
            create_scalar(Some("POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"), &WKB_GEOMETRY),
            Some(storage_field.metadata().into()),
        ));

        // Test functions that should result in Intersects filter
        let func = create_dummy_spatial_function(func_name, 2);
        let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            func_name,
            Arc::new(func.clone()),
            vec![column.clone(), literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate = factory.try_from_expr(&expr).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::Intersects(_, _)),
            "Function {func_name} should produce Intersects filter"
        );

        // Test reversed argument order
        let expr_reversed: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            func_name,
            Arc::new(func),
            vec![literal.clone(), column.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate_reversed = factory.try_from_expr(&expr_reversed).unwrap();
        assert!(
            matches!(predicate_reversed, SpatialFilter::Intersects(_, _)),
            "Function {func_name} with reversed args should produce Intersects filter"
        );
    }

    #[rstest]
    fn predicate_from_expr_equals_function(#[values("st_equals")] func_name: &str) {
        let factory = SpatialFilterFactory::default();
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("geometry", 0));
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new_with_metadata(
            create_scalar(Some("POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"), &WKB_GEOMETRY),
            Some(storage_field.metadata().into()),
        ));

        // Test functions that should result in Covers filter
        let func = create_dummy_spatial_function(func_name, 2);
        let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            func_name,
            Arc::new(func.clone()),
            vec![column.clone(), literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate = factory.try_from_expr(&expr).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::Covers(_, _, Edges::Planar)),
            "Function {func_name} should produce Covers filter"
        );

        // Test reversed argument order
        let expr_reversed: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            func_name,
            Arc::new(func),
            vec![literal.clone(), column.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate_reversed = factory.try_from_expr(&expr_reversed).unwrap();
        assert!(
            matches!(
                predicate_reversed,
                SpatialFilter::Covers(_, _, Edges::Planar)
            ),
            "Function {func_name} with reversed args should produce Covers filter"
        );
    }

    #[rstest]
    fn predicate_from_expr_within_covered_by_functions(
        #[values("st_within", "st_covered_by", "st_coveredby")] func_name: &str,
    ) {
        let factory = SpatialFilterFactory::default();
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("geometry", 0));
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new_with_metadata(
            create_scalar(Some("POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"), &WKB_GEOMETRY),
            Some(storage_field.metadata().into()),
        ));

        // Test functions that should result in CoveredBy filter when column is first arg
        let func = create_dummy_spatial_function(func_name, 2);
        let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            func_name,
            Arc::new(func.clone()),
            vec![column.clone(), literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate = factory.try_from_expr(&expr).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::Intersects(_, _)),
            "Function {func_name} should produce Intersects filter"
        );

        // Test reversed argument order: should be converted to Intersects filter
        let expr_reversed: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            func_name,
            Arc::new(func),
            vec![literal.clone(), column.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate_reversed = factory.try_from_expr(&expr_reversed).unwrap();
        assert!(
            matches!(predicate_reversed, SpatialFilter::Covers(_, _, _)),
            "Function {func_name} with reversed args should produce Covers filter"
        );
    }

    #[rstest]
    fn predicate_from_expr_contains_covers_functions(
        #[values("st_contains", "st_covers")] func_name: &str,
    ) {
        let factory = SpatialFilterFactory::default();
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("geometry", 0));
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new_with_metadata(
            create_scalar(Some("POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"), &WKB_GEOMETRY),
            Some(storage_field.metadata().into()),
        ));

        // Test functions that should result in CoveredBy filter when column is first arg
        // (column contains/covers literal -> column's bbox must fully contain literal's bbox)
        let func = create_dummy_spatial_function(func_name, 2);
        let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            func_name,
            Arc::new(func.clone()),
            vec![column.clone(), literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate = factory.try_from_expr(&expr).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::Covers(_, _, _)),
            "Function {func_name} should produce CoveredBy filter"
        );

        // Test reversed argument order: should be converted to Intersects filter
        // (literal contains/covers column -> they must at least intersect)
        let expr_reversed: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            func_name,
            Arc::new(func),
            vec![literal.clone(), column.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate_reversed = factory.try_from_expr(&expr_reversed).unwrap();
        assert!(
            matches!(predicate_reversed, SpatialFilter::Intersects(_, _)),
            "Function {func_name} with reversed args should produce Intersects filter"
        );
    }

    #[test]
    fn predicate_from_expr_distance_functions() {
        let factory = SpatialFilterFactory::default();
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("geometry", 0));
        let storage_field = WKB_GEOMETRY.to_storage_field("", true).unwrap();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new_with_metadata(
            create_scalar(Some("POINT (1 2)"), &WKB_GEOMETRY),
            Some(storage_field.metadata().into()),
        ));
        let distance_literal: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Float64(Some(100.0))));

        // Test ST_DWithin function
        let st_dwithin = create_dummy_spatial_function("st_dwithin", 3);
        let dwithin_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "st_dwithin",
            Arc::new(st_dwithin.clone()),
            vec![column.clone(), literal.clone(), distance_literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate = factory.try_from_expr(&dwithin_expr).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::Intersects(_, _)),
            "ST_DWithin should produce Intersects filter with expanded bounds"
        );

        // Test ST_DWithin with reversed geometry arguments
        let dwithin_expr_reversed: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "st_dwithin",
            Arc::new(st_dwithin),
            vec![literal.clone(), column.clone(), distance_literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate_reversed = factory.try_from_expr(&dwithin_expr_reversed).unwrap();
        assert!(
            matches!(predicate_reversed, SpatialFilter::Intersects(_, _)),
            "ST_DWithin with reversed args should produce Intersects filter"
        );

        // Test ST_Distance <= threshold
        let st_distance = create_dummy_spatial_function("st_distance", 2);
        let distance_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "st_distance",
            Arc::new(st_distance.clone()),
            vec![column.clone(), literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let comparison_expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            distance_expr.clone(),
            Operator::LtEq,
            distance_literal.clone(),
        ));
        let predicate = factory.try_from_expr(&comparison_expr).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::Intersects(_, _)),
            "ST_Distance <= threshold should produce Intersects filter"
        );

        // Test threshold >= ST_Distance
        let comparison_expr_reversed: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            distance_literal.clone(),
            Operator::GtEq,
            distance_expr.clone(),
        ));
        let predicate_reversed = factory.try_from_expr(&comparison_expr_reversed).unwrap();
        assert!(
            matches!(predicate_reversed, SpatialFilter::Intersects(_, _)),
            "threshold >= ST_Distance should produce Intersects filter"
        );

        // Test with negative distance (should be treated as Unknown)
        let negative_distance: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Float64(Some(-10.0))));
        let st_dwithin = create_dummy_spatial_function("st_dwithin", 3);
        let dwithin_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "st_dwithin",
            Arc::new(st_dwithin.clone()),
            vec![column.clone(), literal.clone(), negative_distance],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate = factory.try_from_expr(&dwithin_expr).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::Unknown),
            "Negative distance should result in Unknown filter"
        );

        // Test with NaN distance (should be treated as Unknown)
        let nan_distance: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Float64(Some(f64::NAN))));
        let dwithin_expr_nan: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "st_dwithin",
            Arc::new(st_dwithin),
            vec![column.clone(), literal.clone(), nan_distance],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate_nan = factory.try_from_expr(&dwithin_expr_nan).unwrap();
        assert!(
            matches!(predicate_nan, SpatialFilter::Unknown),
            "NaN distance should result in Unknown filter"
        );
    }

    #[rstest]
    fn predicate_from_spatial_relation_function_errors(
        #[values(
            "st_intersects",
            "st_equals",
            "st_touches",
            "st_contains",
            "st_covers",
            "st_within",
            "st_covered_by",
            "st_coveredby",
            "st_crosses",
            "st_overlaps"
        )]
        func_name: &str,
    ) {
        let factory = SpatialFilterFactory::default();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(ScalarValue::Null));
        let st_intersects = create_dummy_spatial_function(func_name, 2);

        // Wrong number of args
        let expr_no_args: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "intersects",
            Arc::new(st_intersects.clone()),
            vec![],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        assert!(
            factory
                .try_from_expr(&expr_no_args)
                .unwrap_err()
                .message()
                .contains("unexpected argument count")
        );

        // Unsupported arg types
        let expr_wrong_types: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "intersects",
            Arc::new(st_intersects.clone()),
            vec![literal.clone(), literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        assert!(matches!(
            factory.try_from_expr(&expr_wrong_types).unwrap(),
            SpatialFilter::Unknown
        ));
    }

    #[rstest]
    fn range_predicate_involving_geography_should_be_transformed_to_unknown(
        #[values(
            "st_intersects",
            "st_equals",
            "st_touches",
            "st_contains",
            "st_covers",
            "st_within",
            "st_covered_by",
            "st_coveredby",
            "st_crosses",
            "st_overlaps"
        )]
        func_name: &str,
    ) {
        let factory = SpatialFilterFactory::default();
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("geometry", 0));
        let storage_field = WKB_GEOGRAPHY.to_storage_field("", true).unwrap();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new_with_metadata(
            create_scalar(Some("POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"), &WKB_GEOGRAPHY),
            Some(storage_field.metadata().into()),
        ));

        let func = create_dummy_spatial_function(func_name, 2);
        let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            func_name,
            Arc::new(func.clone()),
            vec![column.clone(), literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate = factory.try_from_expr(&expr).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::Unknown),
            "Function {func_name} involving geography should produce Unknown filter"
        );
    }

    #[test]
    fn distance_predicate_involving_geography_should_be_transformed_to_unknown() {
        let factory = SpatialFilterFactory::default();
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("geometry", 0));
        let storage_field = WKB_GEOGRAPHY.to_storage_field("", true).unwrap();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new_with_metadata(
            create_scalar(Some("POINT (1 2)"), &WKB_GEOGRAPHY),
            Some(storage_field.metadata().into()),
        ));
        let distance_literal: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Float64(Some(100.0))));

        // Test ST_DWithin function
        let st_dwithin = create_dummy_spatial_function("st_dwithin", 3);
        let dwithin_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "st_dwithin",
            Arc::new(st_dwithin.clone()),
            vec![column.clone(), literal.clone(), distance_literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate = factory.try_from_expr(&dwithin_expr).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::Unknown),
            "ST_DWithin involving geography should produce Unknown filter"
        );

        // Test ST_DWithin with reversed geometry arguments
        let dwithin_expr_reversed: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "st_dwithin",
            Arc::new(st_dwithin),
            vec![literal.clone(), column.clone(), distance_literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate_reversed = factory.try_from_expr(&dwithin_expr_reversed).unwrap();
        assert!(
            matches!(predicate_reversed, SpatialFilter::Unknown),
            "ST_DWithin involving geography should produce Unknown filter"
        );

        // Test ST_Distance <= threshold
        let st_distance = create_dummy_spatial_function("st_distance", 2);
        let distance_expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "st_distance",
            Arc::new(st_distance.clone()),
            vec![column.clone(), literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let comparison_expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            distance_expr.clone(),
            Operator::LtEq,
            distance_literal.clone(),
        ));
        let predicate = factory.try_from_expr(&comparison_expr).unwrap();
        assert!(
            matches!(predicate, SpatialFilter::Unknown),
            "ST_Distance <= threshold involving geography should produce Unknown filter"
        );

        // Test threshold >= ST_Distance
        let comparison_expr_reversed: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            distance_literal.clone(),
            Operator::GtEq,
            distance_expr.clone(),
        ));
        let predicate_reversed = factory.try_from_expr(&comparison_expr_reversed).unwrap();
        assert!(
            matches!(predicate_reversed, SpatialFilter::Unknown),
            "threshold >= ST_Distance involving geography should produce Unknown filter"
        );
    }

    #[test]
    fn predicate_from_expr_has_z() {
        let factory = SpatialFilterFactory::default();
        let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new("geometry", 0));
        let has_z = dummy_st_hasz();

        let expr: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "has_z",
            Arc::new(has_z.clone()),
            vec![column.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        let predicate = factory.try_from_expr(&expr).unwrap();
        assert!(matches!(predicate, SpatialFilter::HasZ(_)));
    }

    #[test]
    fn predicate_from_has_z_errors() {
        let factory = SpatialFilterFactory::default();
        let literal: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(ScalarValue::Null));
        let has_z = dummy_st_hasz();

        let expr_no_args: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "has_z",
            Arc::new(has_z.clone()),
            vec![],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        assert!(
            factory
                .try_from_expr(&expr_no_args)
                .unwrap_err()
                .message()
                .contains("unexpected argument count")
        );

        // Wrong arg types
        let expr_wrong_types: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "intersects",
            Arc::new(has_z.clone()),
            vec![literal.clone()],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));
        assert!(matches!(
            factory.try_from_expr(&expr_wrong_types).unwrap(),
            SpatialFilter::Unknown
        ));
    }

    #[test]
    fn predicate_from_binary() {
        let factory = SpatialFilterFactory::default();
        let literal_false: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Boolean(Some(false))));
        let literal_true: Arc<dyn PhysicalExpr> =
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true))));
        let binary_and: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            literal_false.clone(),
            Operator::And,
            literal_true.clone(),
        ));
        let binary_or: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            literal_false.clone(),
            Operator::Or,
            literal_true.clone(),
        ));

        if let SpatialFilter::And(lhs, rhs) = factory.try_from_expr(&binary_and).unwrap() {
            assert!(matches!(*lhs, SpatialFilter::LiteralFalse));
            assert!(matches!(*rhs, SpatialFilter::Unknown));
        } else {
            panic!("Parse incorrect!")
        }

        if let SpatialFilter::Or(lhs, rhs) = factory.try_from_expr(&binary_or).unwrap() {
            assert!(matches!(*lhs, SpatialFilter::LiteralFalse));
            assert!(matches!(*rhs, SpatialFilter::Unknown));
        } else {
            panic!("Parse incorrect!")
        }
    }

    #[test]
    fn table_geo_stats_position() {
        let column_stats =
            GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy((0.5, 1.5), (1.5, 2.5))));
        let table_stats = TableGeoStatistics::from(column_stats.clone());

        assert_eq!(
            table_stats.get(&Column::new("col0", 0)).unwrap(),
            &column_stats
        );
        assert!(table_stats.get(&Column::new("col1", 1)).is_err());
    }

    #[test]
    fn table_geo_stats_name() {
        let geo_stats =
            GeoStatistics::unspecified().with_bbox(Some(BoundingBox::xy((0.5, 1.5), (1.5, 2.5))));
        let schema = Schema::new(vec![
            Field::new("col0", DataType::Binary, true),
            WKB_GEOMETRY.to_storage_field("col1", true).unwrap(),
        ]);
        let table_stats = TableGeoStatistics::try_from_stats_and_schema(
            &[GeoStatistics::UNSPECIFIED, geo_stats.clone()],
            &schema,
        )
        .unwrap();

        assert_eq!(
            table_stats.get(&Column::new("col0", usize::MAX)).unwrap(),
            &GeoStatistics::UNSPECIFIED
        );
        assert_eq!(
            table_stats.get(&Column::new("col1", usize::MAX)).unwrap(),
            &geo_stats
        );
        assert_eq!(
            table_stats
                .get(&Column::new("col_not_in_schema", usize::MAX))
                .unwrap(),
            &GeoStatistics::UNSPECIFIED
        );
    }

    #[test]
    fn bounding_box() {
        let col_zero = Column::new("foofy", 0);
        let bbox_02 = BoundingBox::xy((0, 2), (0, 2));
        let bbox_13 = BoundingBox::xy((1, 3), (1, 3));

        assert_eq!(
            SpatialFilter::Intersects(col_zero.clone(), bbox_02.clone()).filter_bbox("foofy"),
            bbox_02
        );

        assert_eq!(
            SpatialFilter::Covers(col_zero.clone(), bbox_02.clone(), Edges::Planar)
                .filter_bbox("foofy"),
            bbox_02
        );

        assert_eq!(
            SpatialFilter::LiteralFalse.filter_bbox("foofy"),
            BoundingBox::xy(Interval::empty(), Interval::empty())
        );
        assert_eq!(
            SpatialFilter::HasZ(col_zero.clone()).filter_bbox("foofy"),
            BoundingBox::xy(Interval::full(), Interval::full())
        );
        assert_eq!(
            SpatialFilter::Unknown.filter_bbox("foofy"),
            BoundingBox::xy(Interval::full(), Interval::full())
        );

        let intersects_02 = SpatialFilter::Intersects(col_zero.clone(), bbox_02.clone());
        let intersects_13 = SpatialFilter::Intersects(col_zero.clone(), bbox_13.clone());
        assert_eq!(
            SpatialFilter::And(
                Box::new(intersects_02.clone()),
                Box::new(intersects_13.clone())
            )
            .filter_bbox("foofy"),
            BoundingBox::xy((1, 2), (1, 2))
        );

        assert_eq!(
            SpatialFilter::Or(
                Box::new(intersects_02.clone()),
                Box::new(intersects_13.clone())
            )
            .filter_bbox("foofy"),
            BoundingBox::xy((0, 3), (0, 3))
        );
    }
}
