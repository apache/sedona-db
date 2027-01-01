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
use std::marker::PhantomData;
use std::vec;

use std::{mem::size_of_val, sync::Arc};

use arrow_array::StructArray;
use arrow_array::builder::Float64Builder;
use arrow_array::builder::Int64Builder;
use arrow_array::{Array, ArrayRef, Float64Array, Int64Array};
use arrow_schema::{DataType, Field, FieldRef};
use datafusion_common::{
    ScalarValue,
    cast::as_binary_array,
    error::{DataFusionError, Result},
    exec_datafusion_err,
};
use datafusion_expr::{Accumulator, ColumnarValue, Volatility, utils::AggregateOrderSensitivity};
use sedona_common::{sedona_internal_datafusion_err, sedona_internal_err};
use sedona_expr::aggregate_udf::{SedonaAccumulatorRef, SedonaAggregateUDF};
use sedona_expr::item_crs::ItemCrsSedonaAccumulator;
use sedona_expr::{aggregate_udf::SedonaAccumulator, statistics::GeoStatistics};
use sedona_geometry::analyze::{GeometrySummary, analyze_wkb};
use sedona_geometry::bounding_box::BoundingBox;
use sedona_geometry::bounds::{WkbBounder2D, WkbGeometryBounder};
use sedona_geometry::interval::IntervalTrait;
use sedona_geometry::types::{
    GeometryTypeAndDimensions, GeometryTypeAndDimensionsSet, GeometryTypeId,
};
use sedona_schema::{datatypes::SedonaType, matchers::ArgMatcher};
use wkb::reader::Wkb;

use crate::executor::WkbBytesExecutor;

/// ST_Analyze_Agg() aggregate UDF
///
/// This function computes comprehensive statistics for a collection of geometries.
/// It returns a struct containing various metrics such as count, min/max coordinates,
/// mean size, and geometry type counts.
pub fn st_analyze_agg_udf() -> SedonaAggregateUDF {
    SedonaAggregateUDF::new(
        "st_analyze_agg",
        ItemCrsSedonaAccumulator::wrap_impl(st_analyze_agg_impl()),
        Volatility::Immutable,
    )
    .with_order_sensitivity(AggregateOrderSensitivity::Insensitive)
}

/// ST_Analyze_Agg() implementation for geometry types
///
/// This wrapper is exposed because it is used by the spatial join implementation.
pub fn st_analyze_agg_impl() -> Vec<SedonaAccumulatorRef> {
    st_analyze_agg_impl_for::<WkbGeometryBounder>(ArgMatcher::new(
        vec![ArgMatcher::is_geometry()],
        output_sedona_type(),
    ))
}

/// Create an ST_Analyze_Agg implementation backed by a particular edge bounder.
pub fn st_analyze_agg_impl_for<T>(matcher: ArgMatcher) -> Vec<SedonaAccumulatorRef>
where
    T: WkbBounder2D + Default + std::fmt::Debug + 'static,
{
    vec![Arc::new(STAnalyzeAgg::<T>::new(matcher))]
}

/// Return the logical output type of ST_Analyze_Agg.
pub fn output_sedona_type() -> SedonaType {
    let output_fields = STAnalyzeAgg::<WkbGeometryBounder>::output_fields();
    SedonaType::Arrow(DataType::Struct(output_fields.into()))
}

/// Generic ST_Analyze_Agg accumulator that works with any WkbBounder2D implementation
#[derive(Debug)]
pub struct STAnalyzeAgg<T> {
    matcher: ArgMatcher,
    _phantom: PhantomData<T>,
}

impl<T> STAnalyzeAgg<T> {
    /// Create a new STAnalyzeAgg with a specific ArgMatcher
    pub fn new(matcher: ArgMatcher) -> Self {
        Self {
            matcher,
            _phantom: Default::default(),
        }
    }
}

impl<T: WkbBounder2D + Default + std::fmt::Debug + 'static> SedonaAccumulator for STAnalyzeAgg<T> {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        self.matcher.match_args(args)
    }

    fn accumulator(
        &self,
        args: &[SedonaType],
        _output_type: &SedonaType,
    ) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(AnalyzeAccumulator::<T>::new(args[0].clone())))
    }

    fn state_fields(&self, _args: &[SedonaType]) -> Result<Vec<FieldRef>> {
        Ok(vec![Arc::new(Field::new(
            "analyze",
            DataType::Binary,
            true,
        ))])
    }
}

impl<T> STAnalyzeAgg<T> {
    fn create_float64_array(value: Option<f64>) -> Float64Array {
        match value {
            Some(v) => Float64Array::from(vec![v]),
            None => {
                let mut builder = Float64Builder::new();
                builder.append_null();
                builder.finish()
            }
        }
    }

    fn create_int64_array(value: Option<i64>) -> Int64Array {
        match value {
            Some(v) => Int64Array::from(vec![v]),
            None => {
                let mut builder = Int64Builder::new();
                builder.append_null();
                builder.finish()
            }
        }
    }

    pub fn output_fields() -> Vec<Field> {
        let output_fields = vec![
            Field::new("count", DataType::Int64, true),
            Field::new("minx", DataType::Float64, true),
            Field::new("miny", DataType::Float64, true),
            Field::new("maxx", DataType::Float64, true),
            Field::new("maxy", DataType::Float64, true),
            Field::new("mean_size_in_bytes", DataType::Int64, true),
            Field::new("mean_points_per_geometry", DataType::Float64, true),
            Field::new("puntal_count", DataType::Int64, true),
            Field::new("lineal_count", DataType::Int64, true),
            Field::new("polygonal_count", DataType::Int64, true),
            Field::new("geometrycollection_count", DataType::Int64, true),
            Field::new("mean_envelope_width", DataType::Float64, true),
            Field::new("mean_envelope_height", DataType::Float64, true),
            Field::new("mean_envelope_area", DataType::Float64, true),
        ];
        output_fields
    }

    fn output_arrays(stats: GeoStatistics) -> Vec<(FieldRef, ArrayRef)> {
        // Get total geometries count
        let total_geometries = stats.total_geometries().unwrap_or(0);

        // Handle bounding box values for empty collections
        let (min_x, min_y, max_x, max_y) = if let Some(bbox) = stats.bbox() {
            // Get actual values from the bbox
            (
                Some(bbox.x().lo()),
                Some(bbox.y().lo()),
                Some(bbox.x().hi()),
                Some(bbox.y().hi()),
            )
        } else if total_geometries == 0 {
            // When no geometries, use null values for bounds
            (None, None, None, None)
        } else {
            // This case shouldn't happen but default to zeros
            (Some(0.0), Some(0.0), Some(0.0), Some(0.0))
        };

        // Calculate means - use None for empty collections
        let mean_size_bytes = if total_geometries > 0 {
            Some(stats.total_size_bytes().unwrap_or(0) / total_geometries)
        } else {
            None
        };

        let mean_points = if total_geometries > 0 {
            Some(stats.total_points().unwrap_or(0) as f64 / total_geometries as f64)
        } else {
            None
        };

        // Calculate mean envelope dimensions
        let mean_envelope_width = if total_geometries > 0 {
            Some(stats.total_envelope_width().unwrap_or(0.0) / total_geometries as f64)
        } else {
            None
        };

        let mean_envelope_height = if total_geometries > 0 {
            Some(stats.total_envelope_height().unwrap_or(0.0) / total_geometries as f64)
        } else {
            None
        };

        let mean_envelope_area = if total_geometries > 0 {
            mean_envelope_width
                .zip(mean_envelope_height)
                .map(|(w, h)| w * h)
        } else {
            None
        };

        // Define output fields
        let fields = STAnalyzeAgg::<T>::output_fields();

        // Create arrays with proper null handling
        let values = vec![
            Arc::new(Int64Array::from(vec![total_geometries])) as ArrayRef,
            Arc::new(Self::create_float64_array(min_x)) as ArrayRef,
            Arc::new(Self::create_float64_array(min_y)) as ArrayRef,
            Arc::new(Self::create_float64_array(max_x)) as ArrayRef,
            Arc::new(Self::create_float64_array(max_y)) as ArrayRef,
            Arc::new(Self::create_int64_array(mean_size_bytes)) as ArrayRef,
            Arc::new(Self::create_float64_array(mean_points)) as ArrayRef,
            Arc::new(Int64Array::from(vec![stats.puntal_count().unwrap_or(0)])) as ArrayRef,
            Arc::new(Int64Array::from(vec![stats.lineal_count().unwrap_or(0)])) as ArrayRef,
            Arc::new(Int64Array::from(vec![stats.polygonal_count().unwrap_or(0)])) as ArrayRef,
            Arc::new(Int64Array::from(vec![
                stats.collection_count().unwrap_or(0),
            ])) as ArrayRef,
            Arc::new(Self::create_float64_array(mean_envelope_width)) as ArrayRef,
            Arc::new(Self::create_float64_array(mean_envelope_height)) as ArrayRef,
            Arc::new(Self::create_float64_array(mean_envelope_area)) as ArrayRef,
        ];

        // Pair fields with values
        fields.into_iter().map(Arc::new).zip(values).collect()
    }
}

#[derive(Debug)]
pub struct AnalyzeAccumulator<T: std::fmt::Debug> {
    input_type: SedonaType,
    stats: GeoStatistics,
    bounder: T,
    item_bounder: T,
}

impl<T: WkbBounder2D + Default + std::fmt::Debug> AnalyzeAccumulator<T> {
    pub fn new(input_type: SedonaType) -> Self {
        Self {
            input_type,
            stats: GeoStatistics::empty(),
            bounder: Default::default(),
            item_bounder: Default::default(),
        }
    }

    pub fn update_statistics_with_bbox(&mut self, geom: &Wkb, bbox: &BoundingBox) -> Result<()> {
        let summary = analyze_wkb(geom).map_err(|e| DataFusionError::External(Box::new(e)))?;

        self.ingest_geometry_summary(&summary, bbox)?;
        Ok(())
    }

    fn update_statistics(&mut self, wkb_bytes: &[u8]) -> Result<()> {
        // Use the generic bounder to compute bounds (we need individual item bounds for
        // some of the analysis)
        self.item_bounder.clear();
        self.item_bounder
            .update_wkb_bytes(wkb_bytes)
            .map_err(|e| exec_datafusion_err!("Bounding error: {e}"))?;
        let (x, y) = self.item_bounder.finish();
        let bbox = BoundingBox::xy(x, y);

        // Parse WKB for analysis
        let wkb = wkb::reader::read_wkb(wkb_bytes)
            .map_err(|e| exec_datafusion_err!("WKB parse error: {e}"))?;
        let summary = analyze_wkb(&wkb).map_err(|e| exec_datafusion_err!("Analysis error: {e}"))?;

        self.ingest_geometry_summary(&summary, &bbox)?;
        Ok(())
    }

    fn ingest_geometry_summary(
        &mut self,
        summary: &GeometrySummary,
        bbox: &BoundingBox,
    ) -> Result<()> {
        // Start with a clone of the current stats
        let mut stats = self.stats.clone();

        // Update each component of the statistics
        stats = self.update_basic_counts(stats, summary.size_bytes);
        stats = self.update_geometry_type_counts(stats, summary);
        stats = self.update_geometry_type_sizes(stats, summary, bbox);
        stats = self.update_point_count(stats, summary.point_count);
        stats = self.update_envelope_info(stats, bbox);
        stats = self.update_geometry_types(stats, summary.geometry_type);

        // Update the bounder with the bbox info
        self.bounder
            .update_bounds(*bbox.x(), *bbox.y())
            .map_err(|e| exec_datafusion_err!("Error updating bounds: {e}"))?;

        // Assign the updated stats back to self.stats
        self.stats = stats;

        Ok(())
    }

    pub fn finish(&self) -> GeoStatistics {
        let (x, y) = self.bounder.finish();
        if !x.is_empty() && !y.is_empty() {
            self.stats.clone().with_bbox(Some(BoundingBox::xy(x, y)))
        } else {
            self.stats.clone()
        }
    }

    // Update basic counts (total geometries and size)
    fn update_basic_counts(&self, stats: GeoStatistics, size_bytes: usize) -> GeoStatistics {
        let total_geometries = stats.total_geometries().unwrap_or(0) + 1;
        stats
            .clone()
            .with_total_geometries(total_geometries)
            .with_total_size_bytes(stats.total_size_bytes().unwrap_or(0) + size_bytes as i64)
    }

    // Update geometry type counts
    fn update_geometry_type_counts(
        &self,
        stats: GeoStatistics,
        analysis: &GeometrySummary,
    ) -> GeoStatistics {
        // Add the counts from analysis to existing stats
        let puntal = stats.puntal_count().unwrap_or(0) + analysis.puntal_count;
        let lineal = stats.lineal_count().unwrap_or(0) + analysis.lineal_count;
        let polygonal = stats.polygonal_count().unwrap_or(0) + analysis.polygonal_count;
        let collection = stats.collection_count().unwrap_or(0) + analysis.collection_count;

        stats
            .with_puntal_count(puntal)
            .with_lineal_count(lineal)
            .with_polygonal_count(polygonal)
            .with_collection_count(collection)
    }

    // Update the count of empty geometries, or the size of those that are not, of the type
    // of the geometry, which is empty if its bounding box is, and the count and size of the
    // multipoints that are not empty. A type whose count or size is unknown, as after merging
    // statistics computed without them, stays unknown.
    fn update_geometry_type_sizes(
        &self,
        stats: GeoStatistics,
        analysis: &GeometrySummary,
        bbox: &BoundingBox,
    ) -> GeoStatistics {
        let (size_bytes, empty) = if bbox.is_empty() {
            (0, 1)
        } else {
            (analysis.size_bytes as i64, 0)
        };
        let add =
            |size: Option<i64>, count: Option<i64>| Some((size? + size_bytes, count? + empty));
        if analysis.puntal_count > 0 {
            let stats = match add(
                stats.non_empty_puntal_size_bytes(),
                stats.empty_puntal_count(),
            ) {
                Some((size, count)) => stats
                    .with_non_empty_puntal_size_bytes(size)
                    .with_empty_puntal_count(count),
                None => stats,
            };
            if empty > 0 || analysis.geometry_type.geometry_type() != GeometryTypeId::MultiPoint {
                return stats;
            }
            match (
                stats.non_empty_multipoint_count(),
                stats.non_empty_multipoint_size_bytes(),
            ) {
                (Some(count), Some(size)) => stats
                    .with_non_empty_multipoint_count(count + 1)
                    .with_non_empty_multipoint_size_bytes(size + size_bytes),
                _ => stats,
            }
        } else if analysis.lineal_count > 0 {
            match add(
                stats.non_empty_lineal_size_bytes(),
                stats.empty_lineal_count(),
            ) {
                Some((size, count)) => stats
                    .with_non_empty_lineal_size_bytes(size)
                    .with_empty_lineal_count(count),
                None => stats,
            }
        } else if analysis.polygonal_count > 0 {
            match add(
                stats.non_empty_polygonal_size_bytes(),
                stats.empty_polygonal_count(),
            ) {
                Some((size, count)) => stats
                    .with_non_empty_polygonal_size_bytes(size)
                    .with_empty_polygonal_count(count),
                None => stats,
            }
        } else if analysis.collection_count > 0 {
            match add(
                stats.non_empty_collection_size_bytes(),
                stats.empty_collection_count(),
            ) {
                Some((size, count)) => stats
                    .with_non_empty_collection_size_bytes(size)
                    .with_empty_collection_count(count),
                None => stats,
            }
        } else {
            stats
        }
    }

    // Update point count statistics
    fn update_point_count(&self, stats: GeoStatistics, point_count: i64) -> GeoStatistics {
        let total_points = stats.total_points().unwrap_or(0) + point_count;
        stats.with_total_points(total_points)
    }

    // Update envelope dimensions and bounding box
    fn update_envelope_info(&self, stats: GeoStatistics, bbox: &BoundingBox) -> GeoStatistics {
        // Calculate envelope width and height from the bbox
        let envelope_width = if bbox.x().is_empty() {
            0.0
        } else if bbox.x().is_wraparound() {
            // This analyzer only uses a bounder that produces wraparound intervals
            // for geography types, which are bounded to -180, 180 in normal usage
            let (left, right) = bbox.x().split();
            left.intersection(&(-180.0, 180.0).into())
                .unwrap_or_default()
                .width()
                + right
                    .intersection(&(-180.0, 180.0).into())
                    .unwrap_or_default()
                    .width()
        } else {
            bbox.x().width()
        };
        let envelope_height = if bbox.y().is_empty() {
            0.0
        } else {
            bbox.y().width()
        };

        // Update envelope dimensions
        let total_width = stats.total_envelope_width().unwrap_or(0.0) + envelope_width;
        let total_height = stats.total_envelope_height().unwrap_or(0.0) + envelope_height;

        stats
            .with_total_envelope_width(total_width)
            .with_total_envelope_height(total_height)
    }

    // Update geometry types
    fn update_geometry_types(
        &self,
        stats: GeoStatistics,
        geometry_type: GeometryTypeAndDimensions,
    ) -> GeoStatistics {
        let current_types = stats.geometry_types();
        let types = if let Some(existing_types) = current_types {
            let mut new_types = existing_types.clone();
            new_types.insert_or_ignore(&geometry_type);
            Some(new_types)
        } else {
            let mut new_set = GeometryTypeAndDimensionsSet::new();
            new_set.insert_or_ignore(&geometry_type);
            Some(new_set)
        };

        stats.with_geometry_types(types)
    }

    fn execute_update(&mut self, executor: WkbBytesExecutor) -> Result<()> {
        executor.execute_wkb_void(|maybe_item| {
            if let Some(item) = maybe_item {
                self.update_statistics(item)?;
            }
            Ok(())
        })?;
        Ok(())
    }
}

impl<T: WkbBounder2D + Default + std::fmt::Debug + 'static> Accumulator for AnalyzeAccumulator<T> {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        if values.is_empty() {
            return sedona_internal_err!("No input arrays provided to accumulator");
        }
        let arg_types = [self.input_type.clone()];
        let arg_values = [ColumnarValue::Array(values[0].clone())];
        let executor = WkbBytesExecutor::new(&arg_types, &arg_values);
        self.execute_update(executor)?;
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let field_array_pairs = STAnalyzeAgg::<T>::output_arrays(self.finish());

        // Create the struct array with field values
        let struct_array = StructArray::from(field_array_pairs);

        // Return the ScalarValue::Struct with Arc<StructArray>
        Ok(ScalarValue::Struct(Arc::new(struct_array)))
    }

    fn size(&self) -> usize {
        let base_size = size_of_val(self);

        // Add approximate size for bbox if present
        let bbox_size = match self.stats.bbox() {
            Some(bbox) => size_of_val(bbox),
            None => 0,
        };

        // Add approximate size for geometry types if present
        let types_size = match self.stats.geometry_types() {
            Some(types) => {
                // GeometryTypeAndDimensionsSet is a u32 bitset
                let elem_size = size_of::<GeometryTypeAndDimensions>();
                let count = types.size();
                count * elem_size
            }
            None => 0,
        };

        base_size + bbox_size + types_size
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        if self.stats.total_geometries().unwrap_or(0) == 0 {
            // Return null if no data was processed
            return Ok(vec![ScalarValue::Binary(None)]);
        }

        // Serialize the statistics to JSON
        // Use finish() to include the bbox from the bounder
        let scalar = self.finish().to_scalar_value()?;
        Ok(vec![scalar])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        // Check input length (expecting 1 state field)
        if states.is_empty() {
            return sedona_internal_err!("No input arrays provided to accumulator in merge_batch");
        }

        let array = &states[0];
        let binary_array = as_binary_array(&array)?;

        for i in 0..binary_array.len() {
            if binary_array.is_null(i) {
                continue;
            }

            let serialized = binary_array.value(i);
            let other_stats: GeoStatistics = serde_json::from_slice(serialized)
                .map_err(|e| sedona_internal_datafusion_err!("Failed to deserialize stats: {e}"))?;

            // Use the merge method to combine statistics
            self.stats.merge(&other_stats);

            // Merge the boxes separately
            if let Some(bbox) = other_stats.bbox() {
                self.bounder
                    .update_bounds(*bbox.x(), *bbox.y())
                    .map_err(|e| exec_datafusion_err!("Failed to merge bounds: {e}"))?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use arrow_array::RecordBatch;
    use arrow_json::ArrayWriter;
    use arrow_schema::Schema;
    use rstest::rstest;
    use sedona_schema::datatypes::{WKB_GEOMETRY, WKB_GEOMETRY_ITEM_CRS, WKB_VIEW_GEOMETRY};
    use sedona_testing::create::{create_array, make_wkb};
    use sedona_testing::testers::AggregateUdfTester;
    use serde_json::Value;

    fn actual_result_json(struct_array: Arc<StructArray>) -> Value {
        // Create a schema that matches the struct array fields
        let fields = struct_array.fields().to_vec();
        let schema = Schema::new(fields);

        // Create a record batch with just the struct array converted to a column
        let columns: Vec<ArrayRef> = struct_array.columns().to_vec();
        let record_batch = RecordBatch::try_new(Arc::new(schema), columns).unwrap();

        // Serialize to JSON using Arrow's JSON writer
        let buf = Vec::new();
        let mut writer = ArrayWriter::new(buf);
        writer.write_batches(&[&record_batch]).unwrap();
        writer.finish().unwrap();

        // Get the JSON string
        let json_str = String::from_utf8(writer.into_inner()).unwrap();
        let json_value: Value = serde_json::from_str(&json_str).unwrap();

        // Get the first (and only) row from the JSON array
        json_value[0].clone()
    }

    #[rstest]
    fn basic_analyze_cases(#[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType) {
        let udaf = st_analyze_agg_udf();

        let tester = AggregateUdfTester::new(udaf.into(), vec![sedona_type.clone()]);

        // Basic point analysis
        let result = tester
            .aggregate_wkt(vec![vec![Some("POINT(0 0)"), Some("POINT(1 1)")]])
            .unwrap();

        assert!(matches!(result, ScalarValue::Struct(_)));

        if let ScalarValue::Struct(struct_array) = result {
            let actual_json = actual_result_json(struct_array);

            // Define the expected values
            let expected = serde_json::json!({
                "count": 2,
                "minx": 0.0,
                "miny": 0.0,
                "maxx": 1.0,
                "maxy": 1.0,
                "mean_size_in_bytes": 21,
                "mean_points_per_geometry": 1.0,
                "puntal_count": 2,
                "lineal_count": 0,
                "polygonal_count": 0,
                "geometrycollection_count": 0,
                "mean_envelope_width": 0.0,
                "mean_envelope_height": 0.0,
                "mean_envelope_area": 0.0,
            });

            // Single assertion to compare the entire structure
            assert_eq!(actual_json, expected);
        }
    }

    #[rstest]
    fn analyze_linestring(
        #[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY, WKB_GEOMETRY_ITEM_CRS.clone())]
        sedona_type: SedonaType,
    ) {
        let udaf = st_analyze_agg_udf();

        let tester = AggregateUdfTester::new(udaf.into(), vec![sedona_type.clone()]);

        // Batch with linestrings
        let result = tester
            .aggregate_wkt(vec![vec![
                Some("LINESTRING(0 0, 1 1, 2 2)"),
                Some("LINESTRING(0 0, 0 1, 1 1)"),
            ]])
            .unwrap();
        assert!(matches!(result, ScalarValue::Struct(_)));

        if let ScalarValue::Struct(struct_array) = result {
            let actual_json = actual_result_json(struct_array);

            let expected = serde_json::json!({
                "count": 2,
                "minx": 0.0,
                "miny": 0.0,
                "maxx": 2.0,
                "maxy": 2.0,
                "mean_size_in_bytes": 57, // Approximate size
                "mean_points_per_geometry": 3.0,
                "puntal_count": 0,
                "lineal_count": 2,
                "polygonal_count": 0,
                "geometrycollection_count": 0,
                "mean_envelope_width": 1.5,
                "mean_envelope_height": 1.5,
                "mean_envelope_area": 2.25,
            });

            assert_eq!(actual_json, expected);
        }
    }

    #[rstest]
    fn analyze_polygon(#[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType) {
        let udaf = st_analyze_agg_udf();

        let tester = AggregateUdfTester::new(udaf.into(), vec![sedona_type.clone()]);

        // Batch with polygons
        let result = tester
            .aggregate_wkt(vec![vec![
                Some("POLYGON((0 0, 0 3, 3 3, 3 0, 0 0))"),
                Some("POLYGON((1 1, 1 2, 2 2, 2 1, 1 1))"),
            ]])
            .unwrap();
        assert!(matches!(result, ScalarValue::Struct(_)));

        if let ScalarValue::Struct(struct_array) = result {
            let actual_json = actual_result_json(struct_array);

            let expected = serde_json::json!({
                "count": 2,
                "minx": 0.0,
                "miny": 0.0,
                "maxx": 3.0,
                "maxy": 3.0,
                "mean_size_in_bytes": 93, // Approximate size
                "mean_points_per_geometry": 5.0,
                "puntal_count": 0,
                "lineal_count": 0,
                "polygonal_count": 2,
                "geometrycollection_count": 0,
                "mean_envelope_width": 2.0,
                "mean_envelope_height": 2.0,
                "mean_envelope_area": 4.0,
            });

            assert_eq!(actual_json, expected);
        }
    }

    #[rstest]
    fn analyze_mixed_geometries(
        #[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType,
    ) {
        let udaf = st_analyze_agg_udf();

        let tester = AggregateUdfTester::new(udaf.into(), vec![sedona_type.clone()]);

        // Batch with mixed geometry types
        let result = tester
            .aggregate_wkt(vec![vec![
                Some("POINT(0 0)"),
                Some("LINESTRING(0 0, 1 1)"),
                Some("POLYGON((0 0, 0 2, 2 2, 2 0, 0 0))"),
                Some("MULTIPOINT((1 1), (2 2))"),
            ]])
            .unwrap();
        assert!(matches!(result, ScalarValue::Struct(_)));

        if let ScalarValue::Struct(struct_array) = result {
            let actual_json = actual_result_json(struct_array);

            let expected = serde_json::json!({
                "count": 4,
                "minx": 0.0,
                "miny": 0.0,
                "maxx": 2.0,
                "maxy": 2.0,
                "mean_size_in_bytes": 51, // Approximate size
                "mean_points_per_geometry": 2.5,
                "puntal_count": 2,
                "lineal_count": 1,
                "polygonal_count": 1,
                "geometrycollection_count": 0,
                "mean_envelope_width": 1.0,
                "mean_envelope_height": 1.0,
                "mean_envelope_area": 1.0,
            });

            assert_eq!(actual_json, expected);
        }
    }

    #[rstest]
    fn analyze_empty_input(#[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType) {
        let udaf = st_analyze_agg_udf();

        let tester = AggregateUdfTester::new(udaf.into(), vec![sedona_type.clone()]);

        // Empty batch
        let result = tester.aggregate_wkt(vec![vec![None, None]]).unwrap();
        assert!(matches!(result, ScalarValue::Struct(_)));

        if let ScalarValue::Struct(struct_array) = result {
            let actual_json = actual_result_json(struct_array);

            let expected = serde_json::json!({
                // Only count should be 0, all other values should be null
                "count": 0,
                "geometrycollection_count": 0,
                "lineal_count": 0,
                "maxx": null,
                "maxy": null,
                "minx": null,
                "miny": null,
                "polygonal_count": 0,
                "puntal_count": 0,
            });

            assert_eq!(actual_json, expected);
        }
    }

    // The accumulator counts the empty geometries of each class and sums the WKB size of the
    // others.
    #[rstest]
    fn analyze_sizes_and_empty_counts_by_class(
        #[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY)] sedona_type: SedonaType,
    ) {
        let puntal = [
            "POINT (0 0)",
            "POINT EMPTY",
            "MULTIPOINT ((0 0), (1 1))",
            "MULTIPOINT EMPTY",
        ];
        let lineal = [
            "LINESTRING (0 0, 1 1)",
            "LINESTRING EMPTY",
            "MULTILINESTRING ((0 0, 1 1))",
        ];
        let polygonal = [
            "POLYGON ((0 0, 1 0, 1 1, 0 0))",
            "POLYGON EMPTY",
            "MULTIPOLYGON EMPTY",
        ];
        let collection = [
            "GEOMETRYCOLLECTION (POINT (0 0))",
            "GEOMETRYCOLLECTION EMPTY",
        ];
        let wkts: Vec<Option<&str>> = [&puntal[..], &lineal, &polygonal, &collection]
            .concat()
            .into_iter()
            .map(Some)
            .chain([None])
            .collect();
        let mut accumulator = AnalyzeAccumulator::<WkbGeometryBounder>::new(sedona_type.clone());
        accumulator
            .update_batch(&[create_array(&wkts, &sedona_type)])
            .unwrap();
        let stats = accumulator.finish();

        let size =
            |wkts: &[&str]| -> i64 { wkts.iter().map(|wkt| make_wkb(wkt).len() as i64).sum() };
        assert_eq!(
            stats.non_empty_puntal_size_bytes(),
            Some(size(&[puntal[0], puntal[2]]))
        );
        assert_eq!(
            stats.non_empty_lineal_size_bytes(),
            Some(size(&[lineal[0], lineal[2]]))
        );
        assert_eq!(
            stats.non_empty_polygonal_size_bytes(),
            Some(size(&polygonal[..1]))
        );
        assert_eq!(
            stats.non_empty_collection_size_bytes(),
            Some(size(&collection[..1]))
        );
        assert_eq!(
            stats.total_size_bytes(),
            Some(size(&puntal) + size(&lineal) + size(&polygonal) + size(&collection))
        );
        assert_eq!(stats.empty_puntal_count(), Some(2));
        assert_eq!(stats.empty_lineal_count(), Some(1));
        assert_eq!(stats.empty_polygonal_count(), Some(2));
        assert_eq!(stats.empty_collection_count(), Some(1));
        assert_eq!(stats.non_empty_multipoint_count(), Some(1));
        assert_eq!(
            stats.non_empty_multipoint_size_bytes(),
            Some(size(&puntal[2..3]))
        );
    }

    // A state serialized without the sizes and the empty geometries of each class leaves them
    // unknown, as they stay when more geometries are analyzed.
    #[test]
    fn analyze_keeps_unknown_class_sizes_unknown() {
        let mut state = serde_json::to_value(GeoStatistics::empty()).unwrap();
        let fields = state.as_object_mut().unwrap();
        for class in ["puntal", "lineal", "polygonal", "collection"] {
            assert!(
                fields
                    .remove(&format!("non_empty_{class}_size_bytes"))
                    .is_some()
            );
            assert!(fields.remove(&format!("empty_{class}_count")).is_some());
        }
        assert!(fields.remove("non_empty_multipoint_count").is_some());
        assert!(fields.remove("non_empty_multipoint_size_bytes").is_some());
        let state = serde_json::to_vec(&state).unwrap();
        let states: ArrayRef =
            Arc::new(arrow_array::BinaryArray::from(vec![Some(state.as_slice())]));

        let mut accumulator = AnalyzeAccumulator::<WkbGeometryBounder>::new(WKB_GEOMETRY);
        accumulator.merge_batch(&[states]).unwrap();
        accumulator
            .update_batch(&[create_array(
                &[
                    Some("POINT (0 0)"),
                    Some("POINT EMPTY"),
                    Some("MULTIPOINT ((0 0), (1 1))"),
                ],
                &WKB_GEOMETRY,
            )])
            .unwrap();
        let stats = accumulator.finish();
        assert_eq!(stats.puntal_count(), Some(3));
        assert_eq!(stats.non_empty_puntal_size_bytes(), None);
        assert_eq!(stats.empty_puntal_count(), None);
        assert_eq!(stats.non_empty_multipoint_count(), None);
        assert_eq!(stats.non_empty_multipoint_size_bytes(), None);
    }
}
