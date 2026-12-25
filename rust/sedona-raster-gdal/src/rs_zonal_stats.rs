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

//! RS_ZonalStats / RS_ZonalStatsAll UDFs — summary statistics of the raster
//! pixels covered by a roi geometry.
//!
//! Both mirror Apache Sedona Spark's positional overloads verbatim so that
//! Spark SQL tends to run unchanged. `RS_ZonalStats` returns one statistic as a
//! `Float64`:
//!
//! - `RS_ZonalStats(raster, roi, stat)`
//! - `RS_ZonalStats(raster, roi, band, stat)`
//! - `RS_ZonalStats(raster, roi, band, stat, all_touched)`
//! - `RS_ZonalStats(raster, roi, band, stat, all_touched, exclude_no_data)`
//! - `RS_ZonalStats(raster, roi, band, stat, all_touched, exclude_no_data, lenient)`
//!
//! `RS_ZonalStatsAll` returns every statistic as a struct, with the same ladder
//! minus `stat`:
//!
//! - `RS_ZonalStatsAll(raster, roi)`
//! - `RS_ZonalStatsAll(raster, roi, band)`
//! - `RS_ZonalStatsAll(raster, roi, band, all_touched)`
//! - `RS_ZonalStatsAll(raster, roi, band, all_touched, exclude_no_data)`
//! - `RS_ZonalStatsAll(raster, roi, band, all_touched, exclude_no_data, lenient)`
//!
//! A pixel is included when its centre falls inside the roi (or that the roi
//! merely touches, with `all_touched`), optionally excluding the band's nodata
//! value. `all_touched` defaults to false, `exclude_no_data` to true, and
//! `lenient` to true. Unlike Sedona Spark, the band-less overloads do not
//! default to band 1 on a multiband raster: naming the band is required there
//! (a single-band raster resolves unambiguously).
//!
//! These functions operate on 2-D `(y, x)` bands. A band that is not a 2-D
//! spatial grid is rejected; computing a statistic per non-spatial plane of an
//! N-D band is not supported.

use std::sync::Arc;

use arrow_array::builder::{Float64Builder, Int64Builder};
use arrow_array::{ArrayRef, BooleanArray, Int64Array, StringArray, StructArray};
use arrow_buffer::{BooleanBufferBuilder, NullBuffer};
use arrow_schema::{DataType, Field, Fields};
use datafusion_common::cast::{as_boolean_array, as_int64_array, as_string_array};
use datafusion_common::config::ConfigOptions;
use datafusion_common::error::Result;
use datafusion_common::{ScalarValue, exec_datafusion_err, exec_err};
use datafusion_expr::{ColumnarValue, Volatility};

use sedona_common::sedona_internal_err;
use sedona_expr::scalar_udf::{SedonaScalarKernel, SedonaScalarUDF};
use sedona_gdal::gdal::Gdal;
use sedona_raster::array::RasterRefImpl;
use sedona_raster::error::RasterResultExt;
use sedona_raster::traits::RasterRef;
use sedona_raster_functions::RasterExecutor;
use sedona_raster_functions::crs_utils::{align_wkb_to_crs, resolve_crs, with_crs_engine};
use sedona_raster_functions::rs_ensure_loaded::NEEDS_PIXELS_METADATA_KEY;
use sedona_raster_functions::rs_spatial_predicates::raster_intersects_geom_wkb;
use sedona_schema::datatypes::SedonaType;
use sedona_schema::matchers::ArgMatcher;
use sedona_schema::raster::BandDataType;

use crate::gdal_common::{raster_geo_transform, with_gdal};
use crate::gdal_dataset_provider::configure_thread_local_options;
use crate::mask::{PixelWindow, envelope_window, rasterize_geometry_mask};

/// The statistics RS_ZonalStatsAll returns, in the order Sedona Spark reports
/// them. RS_ZonalStats selects one of these by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatType {
    Count,
    Sum,
    Mean,
    Median,
    Mode,
    StdDev,
    Variance,
    Min,
    Max,
}

impl StatType {
    /// Parse a statistic name (case-insensitive). Aliases match Sedona Spark
    /// (`avg`/`average` for mean, `sd` for stddev).
    fn from_str(s: &str) -> Option<StatType> {
        match s.to_lowercase().as_str() {
            "count" => Some(StatType::Count),
            "sum" => Some(StatType::Sum),
            "mean" | "avg" | "average" => Some(StatType::Mean),
            "median" => Some(StatType::Median),
            "mode" => Some(StatType::Mode),
            "stddev" | "sd" => Some(StatType::StdDev),
            "variance" => Some(StatType::Variance),
            "min" => Some(StatType::Min),
            "max" => Some(StatType::Max),
            _ => None,
        }
    }
}

/// Defaults for the trailing flags, applied by the narrower overloads that omit
/// them (matching Sedona Spark).
const DEFAULT_ALL_TOUCHED: bool = false;
const DEFAULT_EXCLUDE_NODATA: bool = true;
const DEFAULT_LENIENT: bool = true;

/// The resolved parameters for one row's zonal-stats computation, assembled from
/// the positional arguments the matched overload carried.
#[derive(Debug, Clone)]
struct ZonalStatsParams {
    /// 1-based band to compute over. `None` means "resolve the implicit band":
    /// band 1 for a single-band raster, an error for a multiband raster (naming
    /// the band is required rather than silently getting band 1). Only the
    /// band-less overloads leave this `None`.
    band: Option<i64>,
    /// Include every pixel the roi touches, not only those whose centre it
    /// covers.
    all_touched: bool,
    /// Skip pixels equal to the band's nodata value.
    exclude_no_data: bool,
    /// Return NULL when the roi does not intersect the raster, rather than
    /// erroring. Only the no-intersection case is softened; malformed geometry
    /// or an unreadable band always errors.
    lenient: bool,
}

/// Every statistic for a roi. `count` is always present (0 when the roi
/// selects no pixels); the remaining fields are `None` in exactly that
/// no-pixel case and `Some` otherwise, mirroring Sedona Spark (which returns
/// `count = 0` and NULL for the rest).
#[derive(Debug, Clone, PartialEq)]
struct ZonalStatistics {
    count: i64,
    sum: Option<f64>,
    mean: Option<f64>,
    median: Option<f64>,
    mode: Option<f64>,
    stddev: Option<f64>,
    variance: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
}

/// Whether a roi geometry intersects the raster. `NoIntersection` mirrors Sedona
/// Spark's `rsIntersects` gate (the caller turns it into NULL when `lenient`, an
/// error otherwise); `Collected` means the selected pixel values are in the
/// caller's scratch buffer, possibly empty for a roi that intersects the
/// footprint but selects no pixel centre (a `count = 0` result).
enum RoiCoverage {
    NoIntersection,
    Collected,
}

// =============================================================================
// RS_ZonalStats
// =============================================================================

/// `RS_ZonalStats` — one statistic as a `Float64`. `stat` is a statistic name
/// (`count`, `sum`, `mean`, `median`, `mode`, `stddev`, `variance`, `min`,
/// `max`). See the module docs for the full positional overload ladder.
pub fn rs_zonal_stats_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "rs_zonalstats",
        vec![
            Arc::new(RsZonalStats { arg_count: 3 }), // (raster, roi, stat)
            Arc::new(RsZonalStats { arg_count: 4 }), // (raster, roi, band, stat)
            Arc::new(RsZonalStats { arg_count: 5 }), // + all_touched
            Arc::new(RsZonalStats { arg_count: 6 }), // + exclude_no_data
            Arc::new(RsZonalStats { arg_count: 7 }), // + lenient
        ],
        Volatility::Immutable,
    )
    // Reads band pixels, so the planner materializes OutDb rasters via
    // RS_EnsureLoaded first. Strided in-database bands are repacked inside the
    // kernel for only the selected band, after the ROI overlap check, so unused
    // bands and non-intersecting tiles are never materialized.
    .with_metadata(NEEDS_PIXELS_METADATA_KEY, "true")
}

#[derive(Debug)]
struct RsZonalStats {
    /// Number of arguments in the matched signature (3..=7).
    arg_count: usize,
}

impl SedonaScalarKernel for RsZonalStats {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        // Argument order mirrors Sedona Spark: (raster, roi, [band,] stat,
        // [all_touched, [exclude_no_data, [lenient]]]). The 3-arg overload omits
        // band (its stat is at index 2); the 4+-arg overloads carry band at
        // index 2 and stat at index 3.
        let matchers = match self.arg_count {
            3 => vec![
                ArgMatcher::is_raster(),
                ArgMatcher::is_geometry_or_geography(),
                ArgMatcher::is_string(),
            ],
            4 => vec![
                ArgMatcher::is_raster(),
                ArgMatcher::is_geometry_or_geography(),
                ArgMatcher::is_integer(),
                ArgMatcher::is_string(),
            ],
            5 => vec![
                ArgMatcher::is_raster(),
                ArgMatcher::is_geometry_or_geography(),
                ArgMatcher::is_integer(),
                ArgMatcher::is_string(),
                ArgMatcher::is_boolean(),
            ],
            6 => vec![
                ArgMatcher::is_raster(),
                ArgMatcher::is_geometry_or_geography(),
                ArgMatcher::is_integer(),
                ArgMatcher::is_string(),
                ArgMatcher::is_boolean(),
                ArgMatcher::is_boolean(),
            ],
            7 => vec![
                ArgMatcher::is_raster(),
                ArgMatcher::is_geometry_or_geography(),
                ArgMatcher::is_integer(),
                ArgMatcher::is_string(),
                ArgMatcher::is_boolean(),
                ArgMatcher::is_boolean(),
                ArgMatcher::is_boolean(),
            ],
            _ => {
                return sedona_internal_err!(
                    "RS_ZonalStats: unexpected arg_count {}",
                    self.arg_count
                );
            }
        };
        let matcher = ArgMatcher::new(matchers, SedonaType::Arrow(DataType::Float64));
        matcher.match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        self.invoke_batch_from_args(arg_types, args, &SedonaType::Arrow(DataType::Null), 0, None)
    }

    fn invoke_batch_from_args(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
        _return_type: &SedonaType,
        _num_rows: usize,
        config_options: Option<&ConfigOptions>,
    ) -> Result<ColumnarValue> {
        let num_iterations = RasterExecutor::num_iterations_over(args);

        // band (index 2) only exists in the 4+-arg overloads; the 3-arg overload
        // leaves it implicit. stat is at index 2 (3-arg) or 3 (4+-arg).
        let has_band = self.arg_count >= 4;
        let stat_idx = if has_band { 3 } else { 2 };
        let stat_array = expand_string_arg(&args[stat_idx], num_iterations)?;
        let mut stat_iter = stat_array.iter();

        let band_array = has_band
            .then(|| expand_int64_arg(&args[2], num_iterations))
            .transpose()?;
        let mut band_iter = band_array.as_ref().map(|a| a.iter());

        // all_touched (index 4), exclude_no_data (index 5), lenient (index 6):
        // read from the column when the overload carries it, else the default.
        let all_touched_array = expand_flag(
            args,
            4,
            self.arg_count >= 5,
            DEFAULT_ALL_TOUCHED,
            num_iterations,
        )?;
        let exclude_no_data_array = expand_flag(
            args,
            5,
            self.arg_count >= 6,
            DEFAULT_EXCLUDE_NODATA,
            num_iterations,
        )?;
        let lenient_array = expand_flag(
            args,
            6,
            self.arg_count >= 7,
            DEFAULT_LENIENT,
            num_iterations,
        )?;
        let mut all_touched_iter = all_touched_array.iter();
        let mut exclude_no_data_iter = exclude_no_data_array.iter();
        let mut lenient_iter = lenient_array.iter();

        let mut builder = Float64Builder::with_capacity(num_iterations);
        let mut scratch: Vec<f64> = Vec::new();
        let mut mask_scratch: Vec<u8> = Vec::new();
        let mut band_scratch: Vec<u8> = Vec::new();

        // The executor only sees (raster, roi); the option columns are advanced
        // in lockstep below.
        let exec_arg_types = [arg_types[0].clone(), arg_types[1].clone()];
        let exec_args = [args[0].clone(), args[1].clone()];
        let executor =
            RasterExecutor::new_with_num_iterations(&exec_arg_types, &exec_args, num_iterations);

        with_gdal(|gdal| {
            configure_thread_local_options(gdal, config_options)?;
            with_crs_engine(config_options, |engine| {
                executor.execute_raster_wkb_crs_void(|raster_opt, wkb_opt, geom_crs| {
                    let stat_str = stat_iter.next().flatten();
                    let Some(params) = next_params(
                        &mut band_iter,
                        &mut all_touched_iter,
                        &mut exclude_no_data_iter,
                        &mut lenient_iter,
                    ) else {
                        builder.append_null();
                        return Ok(());
                    };

                    // A NULL stat, raster, or roi propagates to a NULL row.
                    let (Some(stat_str), Some(raster), Some(wkb)) = (stat_str, raster_opt, wkb_opt)
                    else {
                        builder.append_null();
                        return Ok(());
                    };
                    let stat_type = StatType::from_str(stat_str).ok_or_else(|| {
                        exec_datafusion_err!("RS_ZonalStats: unknown statistic {stat_str:?}")
                    })?;

                    // Reproject the roi into the raster's CRS, borrowing it
                    // unchanged when the CRSes already match; a CRS on exactly
                    // one side is an error, since it would mislocate the roi.
                    let raster_crs = resolve_crs(raster.crs())?;
                    let geom_wkb = align_wkb_to_crs(
                        wkb,
                        geom_crs,
                        raster_crs.as_deref(),
                        "geometry",
                        "raster",
                        engine,
                    )?;
                    match collect_zonal_values(
                        gdal,
                        raster,
                        &geom_wkb,
                        &params,
                        &mut scratch,
                        &mut mask_scratch,
                        &mut band_scratch,
                    )? {
                        // Compute only the requested statistic, not all of them.
                        RoiCoverage::Collected => {
                            match compute_single_statistic(&mut scratch, stat_type) {
                                Some(value) => builder.append_value(value),
                                None => builder.append_null(),
                            }
                        }
                        // The roi does not intersect the raster: NULL when
                        // lenient (the default), an error otherwise.
                        RoiCoverage::NoIntersection if params.lenient => builder.append_null(),
                        RoiCoverage::NoIntersection => return no_intersection_err(),
                    }
                    Ok(())
                })
            })?;

            let out: ArrayRef = Arc::new(builder.finish());
            RasterExecutor::finish_over(args, out)
        })
    }
}

// =============================================================================
// RS_ZonalStatsAll
// =============================================================================

/// `RS_ZonalStatsAll` — every statistic as a struct with fields `count, sum,
/// mean, median, mode, stddev, variance, min, max`. See the module docs for the
/// full positional overload ladder.
pub fn rs_zonal_stats_all_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "rs_zonalstatsall",
        vec![
            Arc::new(RsZonalStatsAll { arg_count: 2 }), // (raster, roi)
            Arc::new(RsZonalStatsAll { arg_count: 3 }), // (raster, roi, band)
            Arc::new(RsZonalStatsAll { arg_count: 4 }), // + all_touched
            Arc::new(RsZonalStatsAll { arg_count: 5 }), // + exclude_no_data
            Arc::new(RsZonalStatsAll { arg_count: 6 }), // + lenient
        ],
        Volatility::Immutable,
    )
    .with_metadata(NEEDS_PIXELS_METADATA_KEY, "true")
}

#[derive(Debug)]
struct RsZonalStatsAll {
    /// Number of arguments in the matched signature (2..=6).
    arg_count: usize,
}

impl SedonaScalarKernel for RsZonalStatsAll {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        // Argument order mirrors Sedona Spark: (raster, roi, [band,
        // [all_touched, [exclude_no_data, [lenient]]]]). The 2-arg overload omits
        // band; the 3+-arg overloads carry it at index 2.
        let mut matchers = vec![
            ArgMatcher::is_raster(),
            ArgMatcher::is_geometry_or_geography(),
        ];
        if self.arg_count >= 3 {
            matchers.push(ArgMatcher::is_integer()); // band
        }
        for _ in 4..=self.arg_count {
            matchers.push(ArgMatcher::is_boolean()); // all_touched, exclude_no_data, lenient
        }
        if self.arg_count < 2 || self.arg_count > 6 {
            return sedona_internal_err!(
                "RS_ZonalStatsAll: unexpected arg_count {}",
                self.arg_count
            );
        }
        let matcher = ArgMatcher::new(matchers, SedonaType::Arrow(zonal_stats_struct_type()));
        matcher.match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        self.invoke_batch_from_args(arg_types, args, &SedonaType::Arrow(DataType::Null), 0, None)
    }

    fn invoke_batch_from_args(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
        _return_type: &SedonaType,
        _num_rows: usize,
        config_options: Option<&ConfigOptions>,
    ) -> Result<ColumnarValue> {
        let num_iterations = RasterExecutor::num_iterations_over(args);

        // band (index 2) only exists in the 3+-arg overloads; the 2-arg overload
        // leaves it implicit. all_touched (index 3), exclude_no_data (index 4),
        // and lenient (index 5) follow.
        let band_array = (self.arg_count >= 3)
            .then(|| expand_int64_arg(&args[2], num_iterations))
            .transpose()?;
        let mut band_iter = band_array.as_ref().map(|a| a.iter());

        let all_touched_array = expand_flag(
            args,
            3,
            self.arg_count >= 4,
            DEFAULT_ALL_TOUCHED,
            num_iterations,
        )?;
        let exclude_no_data_array = expand_flag(
            args,
            4,
            self.arg_count >= 5,
            DEFAULT_EXCLUDE_NODATA,
            num_iterations,
        )?;
        let lenient_array = expand_flag(
            args,
            5,
            self.arg_count >= 6,
            DEFAULT_LENIENT,
            num_iterations,
        )?;
        let mut all_touched_iter = all_touched_array.iter();
        let mut exclude_no_data_iter = exclude_no_data_array.iter();
        let mut lenient_iter = lenient_array.iter();

        let mut builders = ZonalStatsBuilders::with_capacity(num_iterations);
        let mut scratch: Vec<f64> = Vec::new();
        let mut mask_scratch: Vec<u8> = Vec::new();
        let mut band_scratch: Vec<u8> = Vec::new();

        let exec_arg_types = [arg_types[0].clone(), arg_types[1].clone()];
        let exec_args = [args[0].clone(), args[1].clone()];
        let executor =
            RasterExecutor::new_with_num_iterations(&exec_arg_types, &exec_args, num_iterations);

        with_gdal(|gdal| {
            configure_thread_local_options(gdal, config_options)?;
            with_crs_engine(config_options, |engine| {
                executor.execute_raster_wkb_crs_void(|raster_opt, wkb_opt, geom_crs| {
                    let Some(params) = next_params(
                        &mut band_iter,
                        &mut all_touched_iter,
                        &mut exclude_no_data_iter,
                        &mut lenient_iter,
                    ) else {
                        builders.push_null();
                        return Ok(());
                    };

                    let (Some(raster), Some(wkb)) = (raster_opt, wkb_opt) else {
                        builders.push_null();
                        return Ok(());
                    };

                    let raster_crs = resolve_crs(raster.crs())?;
                    let geom_wkb = align_wkb_to_crs(
                        wkb,
                        geom_crs,
                        raster_crs.as_deref(),
                        "geometry",
                        "raster",
                        engine,
                    )?;
                    match collect_zonal_values(
                        gdal,
                        raster,
                        &geom_wkb,
                        &params,
                        &mut scratch,
                        &mut mask_scratch,
                        &mut band_scratch,
                    )? {
                        RoiCoverage::Collected => {
                            builders.push_stats(&compute_statistics(&mut scratch))
                        }
                        RoiCoverage::NoIntersection if params.lenient => builders.push_null(),
                        RoiCoverage::NoIntersection => return no_intersection_err(),
                    }
                    Ok(())
                })
            })?;

            let out: ArrayRef = Arc::new(builders.finish());
            RasterExecutor::finish_over(args, out)
        })
    }
}

/// Struct data type RS_ZonalStatsAll returns.
fn zonal_stats_struct_type() -> DataType {
    DataType::Struct(zonal_stats_struct_fields())
}

/// Fields of the RS_ZonalStatsAll struct, in Sedona Spark order. `count` is an
/// `Int64` (a whole pixel count); every other statistic is a `Float64`.
fn zonal_stats_struct_fields() -> Fields {
    Fields::from(vec![
        Field::new("count", DataType::Int64, true),
        Field::new("sum", DataType::Float64, true),
        Field::new("mean", DataType::Float64, true),
        Field::new("median", DataType::Float64, true),
        Field::new("mode", DataType::Float64, true),
        Field::new("stddev", DataType::Float64, true),
        Field::new("variance", DataType::Float64, true),
        Field::new("min", DataType::Float64, true),
        Field::new("max", DataType::Float64, true),
    ])
}

/// Column builders for the RS_ZonalStatsAll struct output: one typed builder per
/// field plus an outer struct-level validity buffer.
///
/// Building the columns directly and assembling the [`StructArray`] once at the
/// end avoids downcasting a `StructBuilder`'s boxed field builders on every row.
struct ZonalStatsBuilders {
    count: Int64Builder,
    /// `sum, mean, median, mode, stddev, variance, min, max` — Sedona Spark field
    /// order, matching [`zonal_stats_struct_fields`] after `count`.
    floats: [Float64Builder; 8],
    /// Struct-level null bitmap: `false` for a fully-NULL row (a NULL input or a
    /// non-intersecting roi under `lenient`).
    validity: BooleanBufferBuilder,
}

impl ZonalStatsBuilders {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            count: Int64Builder::with_capacity(capacity),
            floats: std::array::from_fn(|_| Float64Builder::with_capacity(capacity)),
            validity: BooleanBufferBuilder::new(capacity),
        }
    }

    /// Append one computed-stats row (the struct itself is valid). The float
    /// fields carry through the `Option`, so an empty roi records `count = 0`
    /// with the rest NULL.
    fn push_stats(&mut self, stats: &ZonalStatistics) {
        self.count.append_value(stats.count);
        let values = [
            stats.sum,
            stats.mean,
            stats.median,
            stats.mode,
            stats.stddev,
            stats.variance,
            stats.min,
            stats.max,
        ];
        for (builder, value) in self.floats.iter_mut().zip(values) {
            builder.append_option(value);
        }
        self.validity.append(true);
    }

    /// Append a fully-NULL struct row (a NULL input, or a non-intersecting roi
    /// when `lenient`). Every field is null and the struct itself is null.
    fn push_null(&mut self) {
        self.count.append_null();
        for builder in &mut self.floats {
            builder.append_null();
        }
        self.validity.append(false);
    }

    /// Assemble the accumulated columns into the struct array.
    fn finish(mut self) -> StructArray {
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(9);
        arrays.push(Arc::new(self.count.finish()));
        for builder in &mut self.floats {
            arrays.push(Arc::new(builder.finish()));
        }
        let nulls = NullBuffer::new(self.validity.finish());
        StructArray::new(zonal_stats_struct_fields(), arrays, Some(nulls))
    }
}

// =============================================================================
// Core computation
// =============================================================================

/// Collect the pixel values a roi geometry selects on one band into `scratch`.
///
/// Returns [`RoiCoverage::NoIntersection`] when the roi geometry does not
/// intersect the raster's footprint — a true geometry intersection (matching
/// Sedona Spark's `rsIntersects` gate), not a bounding-box overlap: a roi whose
/// envelope overlaps the raster but whose geometry is disjoint is a
/// no-intersection case. The caller turns that into NULL when `lenient`, an
/// error otherwise. A roi that intersects the footprint but whose selected
/// pixels are all outside the geometry or all nodata returns
/// [`RoiCoverage::Collected`] with `scratch` left empty (a `count = 0` result).
///
/// The caller computes the statistic(s) it needs from `scratch` — every one for
/// RS_ZonalStatsAll, only the requested one for RS_ZonalStats — so this shared
/// collection never computes statistics the caller would discard.
///
/// `scratch` is a reused buffer for the selected pixel values, `mask_scratch`
/// for the rasterized roi mask, and `band_scratch` for repacking a strided
/// selected band; all are reused so the per-row computation does not allocate a
/// fresh `Vec` each call.
fn collect_zonal_values(
    gdal: &Gdal,
    raster: &RasterRefImpl<'_>,
    geom_wkb: &[u8],
    params: &ZonalStatsParams,
    scratch: &mut Vec<f64>,
    mask_scratch: &mut Vec<u8>,
    band_scratch: &mut Vec<u8>,
) -> Result<RoiCoverage> {
    let num_bands = raster.num_bands();
    let band_num = resolve_band(params.band, num_bands)?;

    // `band_num` is 1-based (>= 1, guaranteed by `resolve_band`); `band` is 0-based.
    let band = raster
        .band(band_num - 1)
        .with_context(|| format!("RS_ZonalStats: failed to read band {band_num}"))?;
    if !band.is_spatial_2d() {
        return exec_err!(
            "RS_ZonalStats supports 2-D rasters only; band {band_num} is not a 2-D (y, x) grid"
        );
    }
    let data_type = band.data_type();
    let byte_size = data_type.byte_size();

    let transform = raster_geo_transform(raster)?;
    let width = usize::try_from(raster.width()?)
        .map_err(|_| exec_datafusion_err!("RS_ZonalStats: negative raster width"))?;
    let height = usize::try_from(raster.height()?)
        .map_err(|_| exec_datafusion_err!("RS_ZonalStats: negative raster height"))?;

    // No-intersection gate: a true geometry intersection between the roi and
    // the raster footprint (matching Sedona Spark's rsIntersects gate), not a
    // bounding-box overlap. A roi whose envelope overlaps the raster but whose
    // geometry is disjoint is a no-intersection case, not a count-0 case. The
    // roi is already in the raster's CRS here, so no transform is needed.
    if !raster_intersects_geom_wkb(raster, geom_wkb)? {
        return Ok(RoiCoverage::NoIntersection);
    }

    // Parse the roi and clamp its envelope to the raster grid for the pixel
    // window to rasterize. The gate above already established overlap; a
    // degenerate window (the roi only touches the raster boundary) selects no
    // pixels, so it is count 0 rather than no-intersection.
    let geometry = gdal
        .geometry_from_wkb(geom_wkb)
        .context("RS_ZonalStats: failed to parse geometry")?;
    let Some(window) = envelope_window(&geometry, &transform, width, height)? else {
        scratch.clear();
        return Ok(RoiCoverage::Collected);
    };

    // Rasterize the roi into a window-sized 0/1 mask (moves `geometry`, whose
    // only remaining use is the burn). The mask reuses `mask_scratch` across
    // rows rather than allocating a fresh buffer each call.
    rasterize_geometry_mask(
        gdal,
        geometry,
        &transform,
        &window,
        params.all_touched,
        mask_scratch,
    )?;

    // Read the selected band once. A strided view is repacked into the reused
    // scratch buffer only now, after the overlap check and band selection, so
    // unused bands and non-intersecting tiles are never materialized.
    let nd_buffer = band
        .nd_buffer()
        .with_context(|| format!("RS_ZonalStats: failed to read band {band_num}"))?;
    let band_bytes: &[u8] = if nd_buffer.is_contiguous() {
        nd_buffer.as_contiguous().with_context(|| {
            format!("RS_ZonalStats: failed to access contiguous band {band_num}")
        })?
    } else {
        nd_buffer.materialize_into(band_scratch).map_err(|e| {
            exec_datafusion_err!("RS_ZonalStats: failed to materialize band {band_num}: {e}")
        })?;
        band_scratch.as_slice()
    };
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(byte_size))
        .ok_or_else(|| exec_datafusion_err!("RS_ZonalStats: raster dimensions overflow"))?;
    if band_bytes.len() != expected {
        return sedona_internal_err!(
            "RS_ZonalStats: band {band_num} byte length {} does not match {width}x{height} of {data_type:?}",
            band_bytes.len()
        );
    }

    // Nodata is compared in the band's own byte representation, never through
    // f64 — an Int64/UInt64 nodata beyond 2^53 must not alias a nearby pixel.
    let nodata = if params.exclude_no_data {
        band.nodata()
    } else {
        None
    };
    if let Some(nd) = nodata
        && nd.len() != byte_size
    {
        return sedona_internal_err!(
            "RS_ZonalStats: band {band_num} nodata is {} bytes, expected {byte_size} for {data_type:?}",
            nd.len()
        );
    }

    scratch.clear();
    collect_masked_values(
        band_bytes,
        data_type,
        width,
        &window,
        mask_scratch,
        nodata,
        scratch,
    );

    Ok(RoiCoverage::Collected)
}

/// Resolve the 1-based band to use. `Some(b)` must be a valid 1-based index;
/// `None` defaults to band 1 for a single-band raster and errors for a
/// multiband raster (matching the codebase's `default_band` convention, which
/// refuses to silently pick band 1 when the choice is ambiguous).
fn resolve_band(band: Option<i64>, num_bands: usize) -> Result<usize> {
    match band {
        Some(b) => {
            if b < 1 {
                return exec_err!("RS_ZonalStats: band must be >= 1, got {b}");
            }
            let b = b as usize;
            if b > num_bands {
                return exec_err!("RS_ZonalStats: band {b} is out of range (1-{num_bands})");
            }
            Ok(b)
        }
        None => {
            if num_bands == 1 {
                Ok(1)
            } else {
                exec_err!(
                    "RS_ZonalStats: raster has {num_bands} bands; pass the band argument to \
                     choose one (only a single-band raster may omit it)"
                )
            }
        }
    }
}

/// Append every selected pixel value (masked in, and — when `nodata` is set —
/// not byte-equal to the nodata sentinel) to `out` as `f64`.
///
/// The data type is dispatched once, outside the loop, so the per-pixel body is
/// a fixed-width little-endian read plus the mask/nodata comparisons rather
/// than a per-pixel type match.
fn collect_masked_values(
    band_bytes: &[u8],
    data_type: BandDataType,
    width: usize,
    window: &PixelWindow,
    mask: &[u8],
    nodata: Option<&[u8]>,
    out: &mut Vec<f64>,
) {
    macro_rules! collect {
        ($t:ty, $n:literal) => {{
            for row in 0..window.height {
                let src_row = window.row_off + row;
                let mask_row = row * window.width;
                for col in 0..window.width {
                    if mask[mask_row + col] == 0 {
                        continue;
                    }
                    let idx = (src_row * width + window.col_off + col) * $n;
                    let px = &band_bytes[idx..idx + $n];
                    if let Some(nd) = nodata {
                        if px == nd {
                            continue;
                        }
                    }
                    let mut arr = [0u8; $n];
                    arr.copy_from_slice(px);
                    out.push(<$t>::from_le_bytes(arr) as f64);
                }
            }
        }};
    }

    match data_type {
        BandDataType::UInt8 => collect!(u8, 1),
        BandDataType::Int8 => collect!(i8, 1),
        BandDataType::UInt16 => collect!(u16, 2),
        BandDataType::Int16 => collect!(i16, 2),
        BandDataType::UInt32 => collect!(u32, 4),
        BandDataType::Int32 => collect!(i32, 4),
        BandDataType::UInt64 => collect!(u64, 8),
        BandDataType::Int64 => collect!(i64, 8),
        BandDataType::Float32 => collect!(f32, 4),
        BandDataType::Float64 => collect!(f64, 8),
    }
}

/// Compute every statistic from the selected pixel values (for
/// RS_ZonalStatsAll, which returns all of them).
///
/// An empty slice yields `count = 0` and NULL for the rest (Sedona Spark's
/// empty-roi shortcut). Variance is the sample (n-1) variance, matching Spark;
/// for a single pixel it is 0. Median is the linear-interpolated 50th
/// percentile, which reduces to the middle element (odd n) or the mean of the
/// two central elements (even n). Mode is the most frequent value, breaking ties
/// toward the larger value.
///
/// `values` is sorted in place (for min, max, median, and mode); the caller owns
/// it as reusable scratch.
fn compute_statistics(values: &mut [f64]) -> ZonalStatistics {
    let count = values.len() as i64;
    if values.is_empty() {
        return ZonalStatistics {
            count: 0,
            sum: None,
            mean: None,
            median: None,
            mode: None,
            stddev: None,
            variance: None,
            min: None,
            max: None,
        };
    }

    // A NaN pixel (e.g. a float band whose NaN nodata was not excluded) poisons
    // every statistic under numpy semantics. Return NaN for all of them rather
    // than letting f64::min / f64::max silently skip NaN while sum and mean
    // propagate it — an internally inconsistent, reference-diverging result.
    if values.iter().any(|v| v.is_nan()) {
        return ZonalStatistics {
            count,
            sum: Some(f64::NAN),
            mean: Some(f64::NAN),
            median: Some(f64::NAN),
            mode: Some(f64::NAN),
            stddev: Some(f64::NAN),
            variance: Some(f64::NAN),
            min: Some(f64::NAN),
            max: Some(f64::NAN),
        };
    }

    let sum: f64 = values.iter().sum();
    let mean = sum / count as f64;
    let variance = sample_variance(values, mean);
    let stddev = variance.sqrt();

    // min, max, median, and mode all read the values in sorted order: sort once
    // in place, then take the extremes from the ends instead of folding again.
    sort_values(values);
    let min = values[0];
    let max = values[values.len() - 1];
    let median = median_of_sorted(values);
    let mode = mode_of_sorted(values);

    ZonalStatistics {
        count,
        sum: Some(sum),
        mean: Some(mean),
        median: Some(median),
        mode: Some(mode),
        stddev: Some(stddev),
        variance: Some(variance),
        min: Some(min),
        max: Some(max),
    }
}

/// Compute only `stat` from the selected pixel values (for RS_ZonalStats, which
/// returns a single statistic). `values` is sorted in place only when the
/// requested statistic — median or mode — needs ordered data, so the simple
/// statistics do not pay for a sort.
///
/// Mirrors [`compute_statistics`]' empty/NaN semantics: `count` is always
/// defined (0 for an empty roi); every other statistic is NULL (`None`) for an
/// empty roi, and NaN when a NaN pixel is present.
fn compute_single_statistic(values: &mut [f64], stat: StatType) -> Option<f64> {
    if stat == StatType::Count {
        return Some(values.len() as f64);
    }
    if values.is_empty() {
        return None;
    }
    if values.iter().any(|v| v.is_nan()) {
        return Some(f64::NAN);
    }
    Some(match stat {
        // Count is handled before the value checks above.
        StatType::Count => unreachable!("count returns early"),
        StatType::Sum => values.iter().sum(),
        StatType::Mean => mean_of(values),
        StatType::Min => values.iter().copied().fold(f64::INFINITY, f64::min),
        StatType::Max => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        StatType::Variance => sample_variance(values, mean_of(values)),
        StatType::StdDev => sample_variance(values, mean_of(values)).sqrt(),
        StatType::Median => {
            sort_values(values);
            median_of_sorted(values)
        }
        StatType::Mode => {
            sort_values(values);
            mode_of_sorted(values)
        }
    })
}

/// The arithmetic mean of `values`, which must be non-empty.
fn mean_of(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The sample (n-1) variance of `values` about their precomputed `mean`,
/// matching Sedona Spark; 0 for a single value. Taking the mean as an argument
/// lets the all-statistics path reuse the mean it already computed rather than
/// summing again; the squared-deviation form (rather than the naive
/// sum-of-squares) avoids catastrophic cancellation. `values` must be non-empty
/// and NaN-free.
fn sample_variance(values: &[f64], mean: f64) -> f64 {
    let n = values.len();
    if n <= 1 {
        return 0.0;
    }
    let sum_sq: f64 = values.iter().map(|&v| (v - mean).powi(2)).sum();
    sum_sq / (n as f64 - 1.0)
}

/// Sort `values` ascending in place. Callers exclude NaN beforehand, so the
/// `partial_cmp` fallback is never exercised.
fn sort_values(values: &mut [f64]) {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
}

/// The linear-interpolated 50th percentile of `sorted` (ascending): the middle
/// element for an odd count, the mean of the two central elements for an even
/// count. `sorted` must be non-empty.
fn median_of_sorted(sorted: &[f64]) -> f64 {
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

/// The most frequent value in `sorted` (ascending), breaking ties toward the
/// larger value (matching Sedona Spark's `StatUtils.mode`). Equal values are
/// adjacent once sorted, so a single pass over the runs finds the mode without a
/// map. `sorted` must be non-empty.
fn mode_of_sorted(sorted: &[f64]) -> f64 {
    let mut best_val = sorted[0];
    let mut best_len = 1usize;
    let mut run_len = 1usize;
    for i in 1..sorted.len() {
        run_len = if sorted[i] == sorted[i - 1] {
            run_len + 1
        } else {
            1
        };
        // `>=` keeps the later — and, since ascending, larger — value on a tie.
        if run_len >= best_len {
            best_len = run_len;
            best_val = sorted[i];
        }
    }
    best_val
}

// =============================================================================
// Argument helpers
// =============================================================================

/// The error returned for a non-intersecting roi when `lenient` is off.
fn no_intersection_err<T>() -> Result<T> {
    exec_err!(
        "RS_ZonalStats: the roi geometry does not intersect the raster; \
         pass lenient => true to return NULL instead"
    )
}

/// Advance the option iterators one row (keeping every column in lockstep) and
/// assemble the resolved params, or return `None` when an explicit-but-NULL
/// value makes this a NULL output row.
///
/// A `band_iter` of `None` is the band-less overload, whose implicit band stays
/// `None` (resolved to band 1 for a single-band raster, an error otherwise). A
/// `Some` band iterator carrying a NULL, or any NULL flag, is a NULL row.
fn next_params<B, F>(
    band_iter: &mut Option<B>,
    all_touched_iter: &mut F,
    exclude_no_data_iter: &mut F,
    lenient_iter: &mut F,
) -> Option<ZonalStatsParams>
where
    B: Iterator<Item = Option<i64>>,
    F: Iterator<Item = Option<bool>>,
{
    // Advance every iterator first so a NULL-driven early return does not desync
    // the columns on the next row.
    let band_cell = band_iter.as_mut().map(|iter| iter.next().flatten());
    let all_touched = all_touched_iter.next().flatten();
    let exclude_no_data = exclude_no_data_iter.next().flatten();
    let lenient = lenient_iter.next().flatten();

    let band = match band_cell {
        None => None,              // band-less overload: implicit band
        Some(Some(b)) => Some(b),  // explicit band
        Some(None) => return None, // explicit NULL band -> NULL row
    };
    Some(ZonalStatsParams {
        band,
        all_touched: all_touched?,
        exclude_no_data: exclude_no_data?,
        lenient: lenient?,
    })
}

/// The boolean flag column at `args[index]` when the overload carries it
/// (`present`), otherwise a constant array of `default`.
fn expand_flag(
    args: &[ColumnarValue],
    index: usize,
    present: bool,
    default: bool,
    num_iterations: usize,
) -> Result<BooleanArray> {
    if present {
        let array = args[index]
            .clone()
            .cast_to(&DataType::Boolean, None)?
            .into_array(num_iterations)?;
        Ok(as_boolean_array(&array)?.clone())
    } else {
        let array = ScalarValue::Boolean(Some(default)).to_array_of_size(num_iterations)?;
        Ok(as_boolean_array(&array)?.clone())
    }
}

/// Cast a column to `Int64` and materialize it so its values can be iterated in
/// lockstep with the raster/roi rows.
fn expand_int64_arg(arg: &ColumnarValue, num_iterations: usize) -> Result<Int64Array> {
    let array = arg
        .clone()
        .cast_to(&DataType::Int64, None)?
        .into_array(num_iterations)?;
    Ok(as_int64_array(&array)?.clone())
}

/// Cast a column to `Utf8` and materialize it to a `StringArray` so its values
/// can be iterated in lockstep with the raster/roi rows.
fn expand_string_arg(arg: &ColumnarValue, num_iterations: usize) -> Result<StringArray> {
    let array = arg
        .clone()
        .cast_to(&DataType::Utf8, None)?
        .into_array(num_iterations)?;
    Ok(as_string_array(&array)?.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_type_from_str_matches_spark_aliases() {
        assert_eq!(StatType::from_str("count"), Some(StatType::Count));
        assert_eq!(StatType::from_str("COUNT"), Some(StatType::Count));
        assert_eq!(StatType::from_str("mean"), Some(StatType::Mean));
        assert_eq!(StatType::from_str("avg"), Some(StatType::Mean));
        assert_eq!(StatType::from_str("average"), Some(StatType::Mean));
        assert_eq!(StatType::from_str("stddev"), Some(StatType::StdDev));
        assert_eq!(StatType::from_str("sd"), Some(StatType::StdDev));
        assert_eq!(StatType::from_str("variance"), Some(StatType::Variance));
        assert_eq!(StatType::from_str("min"), Some(StatType::Min));
        assert_eq!(StatType::from_str("max"), Some(StatType::Max));
        assert_eq!(StatType::from_str("nonsense"), None);
    }

    #[test]
    fn resolve_band_defaults_and_bounds() {
        // Single-band raster may omit the band.
        assert_eq!(resolve_band(None, 1).unwrap(), 1);
        // Multiband raster must name the band.
        let err = resolve_band(None, 3).unwrap_err().to_string();
        assert!(err.contains("has 3 bands"), "{err}");
        // Explicit band is range-checked (1-based).
        assert_eq!(resolve_band(Some(2), 3).unwrap(), 2);
        assert!(
            resolve_band(Some(0), 3)
                .unwrap_err()
                .to_string()
                .contains(">= 1")
        );
        assert!(
            resolve_band(Some(4), 3)
                .unwrap_err()
                .to_string()
                .contains("out of range")
        );
    }

    #[test]
    fn statistics_of_one_to_five() {
        // count, sum, mean, min, max, median are exact; variance/stddev are the
        // sample (n-1) values: ((1-3)^2+..+(5-3)^2)/4 = 10/4 = 2.5.
        let mut values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let s = compute_statistics(&mut values);
        assert_eq!(s.count, 5);
        assert_eq!(s.sum, Some(15.0));
        assert_eq!(s.mean, Some(3.0));
        assert_eq!(s.min, Some(1.0));
        assert_eq!(s.max, Some(5.0));
        assert_eq!(s.median, Some(3.0));
        assert_eq!(s.variance, Some(2.5));
        assert_eq!(s.stddev, Some(2.5_f64.sqrt()));
    }

    #[test]
    fn single_statistic_matches_full_computation() {
        // RS_ZonalStats' single-stat path must return exactly what the full
        // RS_ZonalStatsAll path computes, only without the others. A tie (two
        // 4s) and an even count exercise mode and median.
        let sample = [4.0, 1.0, 4.0, 2.0, 5.0, 3.0];
        let mut all = sample;
        let full = compute_statistics(&mut all);
        let cases = [
            (StatType::Count, Some(full.count as f64)),
            (StatType::Sum, full.sum),
            (StatType::Mean, full.mean),
            (StatType::Median, full.median),
            (StatType::Mode, full.mode),
            (StatType::StdDev, full.stddev),
            (StatType::Variance, full.variance),
            (StatType::Min, full.min),
            (StatType::Max, full.max),
        ];
        for (stat, expected) in cases {
            let mut work = sample;
            assert_eq!(
                compute_single_statistic(&mut work, stat),
                expected,
                "single statistic {stat:?} diverged from the full computation"
            );
        }
    }

    #[test]
    fn statistics_empty_is_zero_count_and_nulls() {
        let mut values: Vec<f64> = vec![];
        let s = compute_statistics(&mut values);
        assert_eq!(s.count, 0);
        assert_eq!(s.sum, None);
        assert_eq!(s.mean, None);
        assert_eq!(s.median, None);
        assert_eq!(s.min, None);
        assert_eq!(s.max, None);
        assert_eq!(s.variance, None);
        // The single-stat path returns 0 for count, NULL for the rest.
        assert_eq!(
            compute_single_statistic(&mut values, StatType::Count),
            Some(0.0)
        );
        assert_eq!(compute_single_statistic(&mut values, StatType::Sum), None);
        assert_eq!(compute_single_statistic(&mut values, StatType::Mean), None);
    }

    #[test]
    fn statistics_single_value_has_zero_variance() {
        let mut values = vec![42.0];
        let s = compute_statistics(&mut values);
        assert_eq!(s.count, 1);
        assert_eq!(s.mean, Some(42.0));
        assert_eq!(s.median, Some(42.0));
        assert_eq!(s.variance, Some(0.0));
        assert_eq!(s.stddev, Some(0.0));
        assert_eq!(s.mode, Some(42.0));
    }

    #[test]
    fn median_even_count_averages_the_middle_pair() {
        let mut values = vec![4.0, 1.0, 3.0, 2.0];
        let s = compute_statistics(&mut values);
        assert_eq!(s.median, Some(2.5));
    }

    #[test]
    fn mode_breaks_ties_toward_the_larger_value() {
        // 1 and 3 each appear twice; the tie resolves to the larger, 3.
        let mut values = vec![1.0, 1.0, 3.0, 3.0, 2.0];
        assert_eq!(compute_statistics(&mut values).mode, Some(3.0));
        // A clear winner is returned as-is.
        let mut values = vec![7.0, 7.0, 7.0, 1.0, 2.0];
        assert_eq!(compute_statistics(&mut values).mode, Some(7.0));
    }

    #[test]
    fn statistics_with_nan_are_all_nan_except_count() {
        // A NaN pixel poisons every statistic (numpy semantics); count still
        // reflects the number of selected values. Guards against min/max
        // silently skipping NaN while sum/mean propagate it.
        let mut values = vec![1.0, f64::NAN, 3.0];
        let s = compute_statistics(&mut values);
        assert_eq!(s.count, 3);
        assert!(s.sum.unwrap().is_nan());
        assert!(s.mean.unwrap().is_nan());
        assert!(s.median.unwrap().is_nan());
        assert!(s.mode.unwrap().is_nan());
        assert!(s.min.unwrap().is_nan());
        assert!(s.max.unwrap().is_nan());
        assert!(s.variance.unwrap().is_nan());
        assert!(s.stddev.unwrap().is_nan());
    }
}

/// UDF-level tests: exercise the kernels end to end and pin the numbers against
/// values computed by hand (which agree with numpy — see the Python parity
/// tests for the rasterio/numpy cross-check).
#[cfg(test)]
mod udf_tests {
    use super::*;

    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float64Type, Int64Type};
    use arrow_array::{Array, StructArray};
    use datafusion_expr::ScalarUDF;
    use sedona_proj::error::SedonaProjError;
    use sedona_proj::transform::{LazyProjEngine, with_global_proj_engine};
    use sedona_raster_functions::crs_utils::crs_transform_wkb;
    use sedona_schema::crs::deserialize_crs;
    use sedona_schema::datatypes::{Edges, RASTER};
    use sedona_testing::create::make_wkb;
    use sedona_testing::raster_spec::RasterSpec;
    use sedona_testing::testers::ScalarUdfTester;

    // Struct field positions (Sedona Spark order).
    const COUNT: usize = 0;
    const SUM: usize = 1;
    const MEAN: usize = 2;
    const MEDIAN: usize = 3;
    const MODE: usize = 4;
    const STDDEV: usize = 5;
    const VARIANCE: usize = 6;
    const MIN: usize = 7;
    const MAX: usize = 8;

    /// A 4×2 UInt8 raster with pixel values 1..=8 (row-major), world extent
    /// x ∈ [0, 4], y ∈ [0, 2] with 1×1 north-up pixels. Pixel centres:
    /// row y=1.5 → 1,2,3,4 at x=0.5,1.5,2.5,3.5; row y=0.5 → 5,6,7,8.
    fn small_raster() -> RasterSpec {
        RasterSpec::d2(4, 2)
            .band_values(&[1u8, 2, 3, 4, 5, 6, 7, 8])
            .crs(None)
            .transform([0.0, 1.0, 0.0, 2.0, 0.0, -1.0])
    }

    /// The left half of `small_raster` (x ∈ [0, 2]) selects the four pixels
    /// {1, 2, 5, 6}.
    const LEFT_HALF: &str = "POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))";

    // ScalarValue constructors for the positional trailing arguments, so a call
    // reads close to its Sedona Spark SQL form: `[band(1), stat("sum"),
    // flag(true), flag(false)]` is `(raster, roi, 1, 'sum', true, false)`.
    fn band(b: i64) -> ScalarValue {
        ScalarValue::Int64(Some(b))
    }
    fn stat(s: &str) -> ScalarValue {
        ScalarValue::Utf8(Some(s.to_string()))
    }
    fn flag(b: bool) -> ScalarValue {
        ScalarValue::Boolean(Some(b))
    }

    /// Invoke a zonal-stats UDF on a scalar raster + roi with the given
    /// positional trailing arguments. Routing through the UDF (rather than a
    /// hand-picked kernel) exercises overload selection by argument count and
    /// type; the raw `ScalarValue` is returned so both value and error paths are
    /// testable.
    fn invoke_udf(
        udf: SedonaScalarUDF,
        spec: &RasterSpec,
        geom: ScalarValue,
        trailing: Vec<ScalarValue>,
    ) -> Result<ScalarValue> {
        let mut arg_types = vec![RASTER, SedonaType::Wkb(Edges::Planar, None)];
        let mut args = vec![
            ColumnarValue::Scalar(spec.scalar()),
            ColumnarValue::Scalar(geom),
        ];
        for value in trailing {
            arg_types.push(SedonaType::Arrow(value.data_type()));
            args.push(ColumnarValue::Scalar(value));
        }
        match ScalarUdfTester::new(udf.into(), arg_types).invoke(args)? {
            ColumnarValue::Scalar(s) => Ok(s),
            other => panic!("expected a scalar result, got {other:?}"),
        }
    }

    /// RS_ZonalStats over a scalar raster + roi with the given trailing args.
    fn call_stats(spec: &RasterSpec, wkt: &str, trailing: Vec<ScalarValue>) -> Result<ScalarValue> {
        let geom = ScalarValue::Binary(Some(make_wkb(wkt)));
        invoke_udf(rs_zonal_stats_udf(), spec, geom, trailing)
    }

    /// RS_ZonalStatsAll over a scalar raster + roi with the given trailing args.
    fn call_all(spec: &RasterSpec, wkt: &str, trailing: Vec<ScalarValue>) -> Result<ScalarValue> {
        let geom = ScalarValue::Binary(Some(make_wkb(wkt)));
        invoke_udf(rs_zonal_stats_all_udf(), spec, geom, trailing)
    }

    fn cv_f64(s: ScalarValue) -> Option<f64> {
        match s {
            ScalarValue::Float64(v) => v,
            other => panic!("expected a Float64 scalar, got {other:?}"),
        }
    }

    fn cv_struct(s: ScalarValue) -> Arc<StructArray> {
        match s {
            ScalarValue::Struct(s) => s,
            other => panic!("expected a struct scalar, got {other:?}"),
        }
    }

    fn f64_field(s: &StructArray, col: usize) -> Option<f64> {
        let c = s.column(col);
        (!c.is_null(0)).then(|| c.as_primitive::<Float64Type>().value(0))
    }

    fn i64_field(s: &StructArray, col: usize) -> Option<i64> {
        let c = s.column(col);
        (!c.is_null(0)).then(|| c.as_primitive::<Int64Type>().value(0))
    }

    #[test]
    fn single_stats_match_hand_computed_values() {
        let spec = small_raster();
        // Selected pixels {1, 2, 5, 6}: exact for the integer-selection stats.
        // The 3-arg overload leaves the band implicit (unambiguous single band).
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF, vec![stat("count")]).unwrap()),
            Some(4.0)
        );
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF, vec![stat("sum")]).unwrap()),
            Some(14.0)
        );
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF, vec![stat("mean")]).unwrap()),
            Some(3.5)
        );
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF, vec![stat("min")]).unwrap()),
            Some(1.0)
        );
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF, vec![stat("max")]).unwrap()),
            Some(6.0)
        );
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF, vec![stat("median")]).unwrap()),
            Some(3.5)
        );
        // All four values are unique, so every one is a mode; the tie resolves
        // to the largest (6), matching Sedona Spark.
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF, vec![stat("mode")]).unwrap()),
            Some(6.0)
        );

        // Sample (n-1) variance / stddev: float accumulation, so approximate.
        let var = cv_f64(call_stats(&spec, LEFT_HALF, vec![stat("variance")]).unwrap()).unwrap();
        assert!((var - 17.0 / 3.0).abs() < 1e-9, "variance was {var}");
        let sd = cv_f64(call_stats(&spec, LEFT_HALF, vec![stat("stddev")]).unwrap()).unwrap();
        assert!(
            (sd - (17.0_f64 / 3.0).sqrt()).abs() < 1e-9,
            "stddev was {sd}"
        );
    }

    #[test]
    fn all_returns_full_struct() {
        // The 2-arg overload leaves the band implicit.
        let s = cv_struct(call_all(&small_raster(), LEFT_HALF, vec![]).unwrap());
        assert!(!s.is_null(0), "the struct itself is valid");
        assert_eq!(i64_field(&s, COUNT), Some(4));
        assert_eq!(f64_field(&s, SUM), Some(14.0));
        assert_eq!(f64_field(&s, MEAN), Some(3.5));
        assert_eq!(f64_field(&s, MEDIAN), Some(3.5));
        assert_eq!(f64_field(&s, MODE), Some(6.0));
        assert_eq!(f64_field(&s, MIN), Some(1.0));
        assert_eq!(f64_field(&s, MAX), Some(6.0));
        assert!((f64_field(&s, VARIANCE).unwrap() - 17.0 / 3.0).abs() < 1e-9);
        assert!((f64_field(&s, STDDEV).unwrap() - (17.0_f64 / 3.0).sqrt()).abs() < 1e-9);
    }

    #[test]
    fn overloads_dispatch_by_arg_count() {
        // The 3-arg (raster, roi, stat) and 4-arg (raster, roi, band, stat)
        // overloads resolve by argument count and by the type at position 2 (a
        // stat string vs. a band integer). On a single-band raster both compute
        // the same mean over {1, 2, 5, 6}.
        let spec = small_raster();
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF, vec![stat("mean")]).unwrap()),
            Some(3.5)
        );
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF, vec![band(1), stat("mean")]).unwrap()),
            Some(3.5)
        );
        // RS_ZonalStatsAll: the 2-arg and 3-arg (band) overloads agree too.
        assert_eq!(
            i64_field(
                &cv_struct(call_all(&spec, LEFT_HALF, vec![]).unwrap()),
                COUNT
            ),
            Some(4)
        );
        assert_eq!(
            i64_field(
                &cv_struct(call_all(&spec, LEFT_HALF, vec![band(1)]).unwrap()),
                COUNT
            ),
            Some(4)
        );
    }

    #[test]
    fn roi_that_selects_no_pixel_centre_is_count_zero_not_null() {
        // A tiny roi inside the top-left pixel (centre 0.5, 1.5) but not
        // covering that centre: with all_touched off, no pixel is selected. The
        // roi still overlaps the raster extent, so count is 0 (not NULL).
        let tiny = "POLYGON((0.1 1.6, 0.4 1.6, 0.4 1.9, 0.1 1.9, 0.1 1.6))";
        assert_eq!(
            cv_f64(call_stats(&small_raster(), tiny, vec![stat("count")]).unwrap()),
            Some(0.0)
        );
        assert_eq!(
            cv_f64(call_stats(&small_raster(), tiny, vec![stat("sum")]).unwrap()),
            None
        );
        assert_eq!(
            cv_f64(call_stats(&small_raster(), tiny, vec![stat("mean")]).unwrap()),
            None
        );

        let s = cv_struct(call_all(&small_raster(), tiny, vec![]).unwrap());
        assert!(
            !s.is_null(0),
            "an intersecting-but-empty roi is a valid row"
        );
        assert_eq!(i64_field(&s, COUNT), Some(0));
        assert_eq!(f64_field(&s, SUM), None);
        assert_eq!(f64_field(&s, MEAN), None);
    }

    #[test]
    fn all_touched_selects_the_touched_pixel() {
        // The same tiny roi, with all_touched, burns the pixel it lies inside
        // (value 1) even though it misses the centre. all_touched first appears
        // in the 5-arg overload (raster, roi, band, stat, all_touched), so the
        // band must be named to reach it.
        let tiny = "POLYGON((0.1 1.6, 0.4 1.6, 0.4 1.9, 0.1 1.9, 0.1 1.6))";
        assert_eq!(
            cv_f64(
                call_stats(
                    &small_raster(),
                    tiny,
                    vec![band(1), stat("count"), flag(true)]
                )
                .unwrap()
            ),
            Some(1.0)
        );
        assert_eq!(
            cv_f64(
                call_stats(
                    &small_raster(),
                    tiny,
                    vec![band(1), stat("sum"), flag(true)]
                )
                .unwrap()
            ),
            Some(1.0)
        );
    }

    #[test]
    fn no_intersection_is_null_when_lenient_and_errors_when_strict() {
        let far = "POLYGON((100 100, 101 100, 101 101, 100 101, 100 100))";
        // Lenient (default): the whole value is NULL, including count.
        assert_eq!(
            cv_f64(call_stats(&small_raster(), far, vec![stat("count")]).unwrap()),
            None
        );
        assert!(cv_struct(call_all(&small_raster(), far, vec![]).unwrap()).is_null(0));

        // Strict (lenient => false): both functions error. RS_ZonalStats reaches
        // lenient only in its 7-arg overload, whose trailing flags are
        // (all_touched, exclude_no_data, lenient).
        let err = call_stats(
            &small_raster(),
            far,
            vec![band(1), stat("count"), flag(false), flag(true), flag(false)],
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("does not intersect"),
            "unexpected error: {err}"
        );
        // RS_ZonalStatsAll's 6-arg overload trails (all_touched, exclude_no_data,
        // lenient) after the band.
        let err = call_all(
            &small_raster(),
            far,
            vec![band(1), flag(false), flag(true), flag(false)],
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("does not intersect"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn bbox_overlapping_but_geometry_disjoint_roi_is_no_intersection() {
        // small_raster covers x ∈ [0, 4], y ∈ [0, 2]. This triangle lives on the
        // far side of the line x + y = 7, so its geometry is disjoint from the
        // raster (every raster point has x + y ≤ 6), yet its bounding box
        // [0, 7] × [0, 7] contains the whole raster. A bounding-box gate would
        // burn zero pixels and report count 0; the true-geometry gate (matching
        // Sedona Spark's rsIntersects) treats it as a no-intersection case.
        let disjoint = "POLYGON((7 0, 0 7, 7 7, 7 0))";

        // Lenient (default): NULL, not count 0.
        assert_eq!(
            cv_f64(call_stats(&small_raster(), disjoint, vec![stat("count")]).unwrap()),
            None
        );
        assert!(cv_struct(call_all(&small_raster(), disjoint, vec![]).unwrap()).is_null(0));

        // Strict (lenient => false): both functions error.
        let err = call_stats(
            &small_raster(),
            disjoint,
            vec![band(1), stat("count"), flag(false), flag(true), flag(false)],
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("does not intersect"),
            "unexpected error: {err}"
        );
        let err = call_all(
            &small_raster(),
            disjoint,
            vec![band(1), flag(false), flag(true), flag(false)],
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("does not intersect"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn nodata_pixels_are_excluded_by_default_and_kept_when_asked() {
        // A 2×2 UInt8 raster [10, 255, 20, 30] with nodata 255, world extent
        // x ∈ [0, 2], y ∈ [0, 2]; the roi covers all four pixels.
        let spec = RasterSpec::d2(2, 2)
            .band_values(&[10u8, 255, 20, 30])
            .nodata(255u8)
            .crs(None)
            .transform([0.0, 1.0, 0.0, 2.0, 0.0, -1.0]);
        // Default excludes the nodata pixel: {10, 20, 30}.
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF_FULL, vec![stat("count")]).unwrap()),
            Some(3.0)
        );
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF_FULL, vec![stat("sum")]).unwrap()),
            Some(60.0)
        );
        // exclude_no_data => false keeps it: {10, 255, 20, 30}. It first appears
        // in the 6-arg overload, whose trailing flags are (all_touched,
        // exclude_no_data).
        assert_eq!(
            cv_f64(
                call_stats(
                    &spec,
                    LEFT_HALF_FULL,
                    vec![band(1), stat("count"), flag(false), flag(false)]
                )
                .unwrap()
            ),
            Some(4.0)
        );
        assert_eq!(
            cv_f64(
                call_stats(
                    &spec,
                    LEFT_HALF_FULL,
                    vec![band(1), stat("sum"), flag(false), flag(false)]
                )
                .unwrap()
            ),
            Some(315.0)
        );
    }

    /// A roi covering the whole 2×2 nodata raster above.
    const LEFT_HALF_FULL: &str = "POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))";

    #[test]
    fn multiband_raster_requires_the_band_argument() {
        let spec = RasterSpec::d2(2, 2)
            .band_values(&[1u8, 2, 3, 4])
            .band_values(&[10u8, 20, 30, 40])
            .crs(None)
            .transform([0.0, 1.0, 0.0, 2.0, 0.0, -1.0]);
        // Omitting the band on a multiband raster errors rather than defaulting
        // to band 1 (this deliberately diverges from Sedona Spark). The 3-arg
        // RS_ZonalStats overload and the 2-arg RS_ZonalStatsAll overload both
        // leave the band implicit.
        let err = call_stats(&spec, LEFT_HALF_FULL, vec![stat("sum")])
            .unwrap_err()
            .to_string();
        assert!(err.contains("2 bands"), "unexpected error: {err}");
        let err = call_all(&spec, LEFT_HALF_FULL, vec![])
            .unwrap_err()
            .to_string();
        assert!(err.contains("2 bands"), "unexpected error: {err}");
        // Naming the band selects it (band 1 sums to 10, band 2 to 100).
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF_FULL, vec![band(1), stat("sum")]).unwrap()),
            Some(10.0)
        );
        assert_eq!(
            cv_f64(call_stats(&spec, LEFT_HALF_FULL, vec![band(2), stat("sum")]).unwrap()),
            Some(100.0)
        );
        // An out-of-range band errors.
        let err = call_stats(&spec, LEFT_HALF_FULL, vec![band(3), stat("sum")])
            .unwrap_err()
            .to_string();
        assert!(err.contains("out of range"), "unexpected error: {err}");
    }

    #[test]
    fn unknown_statistic_errors() {
        let err = call_stats(&small_raster(), LEFT_HALF, vec![stat("bogus")])
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown statistic"), "unexpected error: {err}");
    }

    #[test]
    fn null_raster_or_roi_yields_null() {
        // A NULL roi geometry propagates to a NULL result (3-arg overload).
        let null_roi = invoke_udf(
            rs_zonal_stats_udf(),
            &small_raster(),
            ScalarValue::Binary(None),
            vec![stat("count")],
        )
        .unwrap();
        assert_eq!(cv_f64(null_roi), None);

        // A NULL statistic name also yields NULL.
        let null_stat =
            call_stats(&small_raster(), LEFT_HALF, vec![ScalarValue::Utf8(None)]).unwrap();
        assert_eq!(cv_f64(null_stat), None);
    }

    #[test]
    fn reprojects_the_roi_into_the_raster_crs() {
        // The raster is EPSG:4326; the roi is supplied in EPSG:3857 (the
        // reprojected LEFT_HALF polygon). Reprojecting it back to the raster CRS
        // must recover the same four-pixel selection.
        let spec = small_raster().crs(Some("EPSG:4326"));
        let crs_4326 = deserialize_crs("EPSG:4326").unwrap().unwrap();
        let crs_3857 = deserialize_crs("EPSG:3857").unwrap().unwrap();
        let wkb_4326 = make_wkb(LEFT_HALF);
        let wkb_3857 = with_global_proj_engine(|engine| {
            crs_transform_wkb(&wkb_4326, crs_4326.as_ref(), crs_3857.as_ref(), engine)
                .map_err(|e| SedonaProjError::Invalid(e.to_string()))
        })
        .unwrap();

        let udf: ScalarUDF = rs_zonal_stats_udf().into();
        let arg_types = vec![
            RASTER,
            SedonaType::Wkb(Edges::Planar, Some(crs_3857)),
            SedonaType::Arrow(DataType::Utf8),
        ];
        let tester = ScalarUdfTester::new(udf, arg_types).with_crs_engine(Arc::new(LazyProjEngine));
        let result = tester
            .invoke_scalar_scalar_scalar(&spec, ScalarValue::Binary(Some(wkb_3857)), "count")
            .unwrap();
        assert_eq!(result, ScalarValue::Float64(Some(4.0)));
    }
}
