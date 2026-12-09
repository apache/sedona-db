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
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

use datafusion_common::{DataFusionError, Result};
use geos::{Geom, PreparedGeometry};
use parking_lot::Mutex;
use sedona_common::{ExecutionMode, SpatialJoinOptions, sedona_internal_err};
use sedona_expr::statistics::GeoStatistics;
use sedona_geos::wkb_to_geos::GEOSWkbFactory;
use wkb::reader::Wkb;

use crate::{
    index::IndexQueryResult,
    refine::{
        IndexQueryResultRefiner, PreparedProbe,
        exec_mode_selector::{
            ExecModeSelector, SelectOptimalMode, get_or_update_execution_mode, may_prepare_build,
        },
        prepared_size::{PreparedSize, PreparedSizeModel},
    },
    spatial_predicate::{RelationPredicate, SpatialPredicate, SpatialRelationType},
    utils::init_once_array::InitOnceArray,
};

/// Memory of GEOS prepared geometries once their segment indexes are built, which line and
/// polygon probes do. Points take about 270 bytes each, with or without Z. Multipoints take
/// about 400 bytes plus 160 per point: up to 4% less than 160 bytes plus 7.8 times their WKB
/// size for XY multipoints of 2 to 500 points, and up to 30% less for XYZ ones, whose WKB is
/// larger. Lines take 2.1 times their WKB size plus a fixed part on real data; polygons 4.2
/// times plus a fixed part.
const GEOS_SIZES: PreparedSizeModel = PreparedSizeModel {
    point: PreparedSize {
        bytes_per_geometry: 280,
        wkb_percent: 0,
    },
    multipoint: PreparedSize {
        bytes_per_geometry: 160,
        wkb_percent: 780,
    },
    lineal: PreparedSize {
        bytes_per_geometry: 1_000,
        wkb_percent: 220,
    },
    polygonal: PreparedSize {
        bytes_per_geometry: 1_600,
        wkb_percent: 430,
    },
};

/// GEOS-specific optimal mode selector that chooses the best execution mode
/// based on geometry complexity statistics.
struct GeosOptimalModeSelector {
    predicate: SpatialPredicate,
    min_points_for_build_preparation: f64,
}

impl GeosOptimalModeSelector {
    /// Both PrepareBuild and PrepareProbe works for ST_Intersects. We select PrepareBuild when the
    /// build side is more complex than the probe side and the build side is complex enough.
    /// This is because using prepared geometries on the build side has large overhead, using it
    /// on not so complex geometries will not worth it.
    fn select_intersects(&self, build_mean_points: f64, probe_mean_points: f64) -> ExecutionMode {
        if build_mean_points > probe_mean_points
            && build_mean_points >= self.min_points_for_build_preparation
        {
            ExecutionMode::PrepareBuild
        } else {
            ExecutionMode::PrepareProbe
        }
    }

    /// We may use PrepareBuild to evaluate the spatial predicate faster, but only when the build side
    /// is complex enough. Otherwise the overhead of using prepared geometries on the build side may
    /// not worth it. We don't select PrepareProbe here because it does not work with ST_Contains and
    /// ST_Covers.
    fn select_contains_covers(&self, build_mean_points: f64) -> ExecutionMode {
        if build_mean_points >= self.min_points_for_build_preparation {
            ExecutionMode::PrepareBuild
        } else {
            ExecutionMode::PrepareNone
        }
    }
}

impl SelectOptimalMode for GeosOptimalModeSelector {
    fn select(&self, build_stats: &GeoStatistics, probe_stats: &GeoStatistics) -> ExecutionMode {
        let build_mean_points = build_stats.mean_points_per_geometry().unwrap_or(0.0);
        let probe_mean_points = probe_stats.mean_points_per_geometry().unwrap_or(0.0);
        if matches!(
            &self.predicate,
            SpatialPredicate::Relation(RelationPredicate {
                relation_type: SpatialRelationType::Intersects,
                ..
            })
        ) {
            self.select_intersects(build_mean_points, probe_mean_points)
        } else {
            self.select_without_probe_stats(build_stats)
                .unwrap_or(ExecutionMode::PrepareNone)
        }
    }

    fn select_without_probe_stats(&self, build_stats: &GeoStatistics) -> Option<ExecutionMode> {
        match &self.predicate {
            SpatialPredicate::Distance(_) => Some(ExecutionMode::PrepareNone),
            SpatialPredicate::KNearestNeighbors(_) => Some(ExecutionMode::PrepareNone),
            SpatialPredicate::Relation(predicate) => match predicate.relation_type {
                SpatialRelationType::Intersects => {
                    // Build geometries are prepared only when they are more complex than probe
                    // geometries: if they are not prepared for probe geometries without points,
                    // they are not prepared whatever the probe side. Otherwise, need probe side
                    // statistics to determine optimal execution mode.
                    let build_mean_points = build_stats.mean_points_per_geometry().unwrap_or(0.0);
                    match self.select_intersects(build_mean_points, 0.0) {
                        ExecutionMode::PrepareBuild => None,
                        mode => Some(mode),
                    }
                }
                SpatialRelationType::Contains | SpatialRelationType::Covers => {
                    let build_mean_points = build_stats.mean_points_per_geometry().unwrap_or(0.0);
                    Some(self.select_contains_covers(build_mean_points))
                }
                SpatialRelationType::Within | SpatialRelationType::CoveredBy => {
                    Some(ExecutionMode::PrepareProbe)
                }
                _ => Some(ExecutionMode::PrepareNone),
            },
        }
    }

    fn may_select_prepare_build(&self) -> bool {
        // Intersects, Contains and Covers select PrepareBuild for complex build geometries
        matches!(
            &self.predicate,
            SpatialPredicate::Relation(RelationPredicate {
                relation_type: SpatialRelationType::Intersects
                    | SpatialRelationType::Contains
                    | SpatialRelationType::Covers,
                ..
            })
        )
    }
}

/// A refiner that uses the GEOS library to evaluate spatial predicates.
pub(crate) struct GeosRefiner {
    evaluator: Box<dyn GeosPredicateEvaluator>,
    prepared_geoms: InitOnceArray<Option<OwnedPreparedGeometry>>,
    mem_usage: AtomicUsize,
    exec_mode: OnceLock<ExecutionMode>,
    exec_mode_selector: Option<ExecModeSelector>,
    /// Whether Speculative mode may select PrepareBuild for some statistics.
    may_select_prepare_build: bool,
}

/// A wrapper around a GEOS Geometry and its corresponding PreparedGeometry.
///
/// This struct solves the self-referential lifetime problem by using unsafe transmutation
/// to extend the PreparedGeometry lifetime to 'static. This is safe because:
/// 1. The PreparedGeometry is created from self.geometry, which lives as long as self
/// 2. The PreparedGeometry is stored in self and will be dropped before self.geometry
/// 3. We only return references, never move the PreparedGeometry out
///
/// The PreparedGeometry is protected by a Mutex because it has internal mutable state
/// that is not thread-safe.
pub(crate) struct OwnedPreparedGeometry {
    geometry: geos::Geometry,
    /// PreparedGeometry references the original geometry `geometry` it is created from. The GEOS
    /// objects are allocated on the heap so moving `OwnedPreparedGeometry` does not move the
    /// underlying GEOS object, so we don't need to worry about pinning.
    ///
    /// `PreparedGeometry` is not thread-safe, because it has some lazily initialized internal states,
    /// so we need to use a `Mutex` to protect it.
    prepared_geometry: Mutex<PreparedGeometry<'static>>,
}

impl OwnedPreparedGeometry {
    /// Create a new OwnedPreparedGeometry from a GEOS Geometry.
    pub fn try_new(geometry: geos::Geometry) -> Result<Self> {
        let prepared = geometry.to_prepared_geom().map_err(|e| {
            DataFusionError::Execution(format!("Failed to create prepared geometry: {e}"))
        })?;

        // SAFETY: We're extending the lifetime of PreparedGeometry to 'static.
        // This is safe because:
        // 1. The PreparedGeometry is created from self.geometry, which lives as long as self
        // 2. The PreparedGeometry is stored in self.prepared_geometry, which also lives as long as self
        // 3. We only return references to the PreparedGeometry, never move it out
        // 4. The PreparedGeometry will be dropped when self is dropped, before self.geometry
        let prepared_static: PreparedGeometry<'static> = unsafe { std::mem::transmute(prepared) };

        Ok(Self {
            geometry,
            prepared_geometry: Mutex::new(prepared_static),
        })
    }

    /// Create a new OwnedPreparedGeometry from a Wkb value.
    pub fn try_from_wkb(wkb: &Wkb) -> Result<Self> {
        let geometry = wkb_to_geos_geometry(wkb)?;
        Self::try_new(geometry)
    }

    /// Get access to the prepared geometry via a Mutex.
    ///
    /// The returned reference has a lifetime tied to &self, which ensures memory safety.
    /// The 'static lifetime on PreparedGeometry indicates it doesn't borrow from external data.
    pub fn prepared(&self) -> &Mutex<PreparedGeometry<'static>> {
        &self.prepared_geometry
    }

    /// Get the original geometry (for testing purposes).
    pub fn geometry(&self) -> &geos::Geometry {
        &self.geometry
    }
}

// Thread-local GEOS WKB factory for reusing GEOSWkbFactory objects. This avoids some
// memory allocation/deallocation overhead for each `wkb_to_geos_geometry` call.
thread_local! {
    static GEOS_WKB_FACTORY: GEOSWkbFactory = GEOSWkbFactory::new();
}

fn wkb_to_geos_geometry(wkb: &Wkb) -> Result<geos::Geometry> {
    GEOS_WKB_FACTORY.with(|factory| {
        factory.create(wkb).map_err(|e| {
            DataFusionError::Execution(format!("Failed to create geometry from WKB: {e}"))
        })
    })
}

impl GeosRefiner {
    pub fn new(
        predicate: &SpatialPredicate,
        options: SpatialJoinOptions,
        num_build_geoms: usize,
        build_stats: GeoStatistics,
    ) -> Self {
        let evaluator: Box<dyn GeosPredicateEvaluator> = create_evaluator(predicate);

        let exec_mode = OnceLock::new();
        let mut may_select_prepare_build = false;
        let exec_mode_selector = match options.execution_mode {
            ExecutionMode::Speculative(n) => {
                let selector = GeosOptimalModeSelector {
                    predicate: predicate.clone(),
                    min_points_for_build_preparation: options.geos.min_points_for_build_preparation
                        as f64,
                };
                may_select_prepare_build = selector.may_select_prepare_build();
                if let Some(mode) = selector.select_without_probe_stats(&build_stats) {
                    exec_mode.set(mode).unwrap();
                    None
                } else {
                    Some(ExecModeSelector::new(build_stats, n, Arc::new(selector)))
                }
            }
            _ => {
                exec_mode.set(options.execution_mode).unwrap();
                None
            }
        };

        let prepared_geom_array_size =
            if matches!(exec_mode.get(), Some(ExecutionMode::PrepareBuild) | None) {
                num_build_geoms
            } else {
                0
            };

        let prepared_geoms = InitOnceArray::new(prepared_geom_array_size);
        let mem_usage = prepared_geoms.allocated_size();

        Self {
            evaluator,
            prepared_geoms,
            mem_usage: AtomicUsize::new(mem_usage),
            exec_mode,
            exec_mode_selector,
            may_select_prepare_build,
        }
    }

    fn refine_prepare_none(
        &self,
        probe: &Wkb<'_>,
        index_query_results: &[IndexQueryResult],
    ) -> Result<Vec<(i32, i32)>> {
        let mut build_batch_positions = Vec::with_capacity(index_query_results.len());
        let probe_geom = wkb_to_geos_geometry(probe)?;

        for index_result in index_query_results {
            if self
                .evaluator
                .evaluate(index_result.wkb, &probe_geom, index_result.distance)?
            {
                build_batch_positions.push(index_result.position);
            }
        }
        Ok(build_batch_positions)
    }

    fn refine_prepare_build(
        &self,
        probe: &Wkb<'_>,
        index_query_results: &[IndexQueryResult],
    ) -> Result<Vec<(i32, i32)>> {
        let mut build_batch_positions = Vec::with_capacity(index_query_results.len());
        let probe_geom = wkb_to_geos_geometry(probe)?;

        for index_result in index_query_results {
            let (prepared_geom, is_newly_created) = self
                .prepared_geoms
                .get_or_create(index_result.geom_idx, || {
                    OwnedPreparedGeometry::try_from_wkb(index_result.wkb).map(Some)
                })?;
            let Some(prepared_geom) = prepared_geom else {
                continue;
            };
            if is_newly_created {
                let prep_geom_size = estimate_prep_geom_in_mem_size(index_result.wkb);
                self.mem_usage.fetch_add(prep_geom_size, Ordering::Relaxed);
            }
            if self.evaluator.evaluate_prepare_build(
                prepared_geom,
                &probe_geom,
                index_result.distance,
            )? {
                build_batch_positions.push(index_result.position);
            }
        }
        Ok(build_batch_positions)
    }

    fn refine_prepare_probe(
        &self,
        probe: &Wkb<'_>,
        index_query_results: &[IndexQueryResult],
    ) -> Result<Vec<(i32, i32)>> {
        let mut build_batch_positions = Vec::with_capacity(index_query_results.len());
        let probe_prepared = OwnedPreparedGeometry::try_from_wkb(probe)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;

        for index_result in index_query_results {
            if self.evaluator.evaluate_prepare_probe(
                index_result.wkb,
                &probe_prepared,
                index_result.distance,
            )? {
                build_batch_positions.push(index_result.position);
            }
        }
        Ok(build_batch_positions)
    }
}

/// A probe converted or prepared by a [`GeosRefiner`] in its execution mode, for refining
/// its candidates in several calls.
///
/// Its loops are those of `refine_prepare_none`, `refine_prepare_build` and
/// `refine_prepare_probe`. `refine` keeps its own copy: it runs for every probe row, and
/// sharing the loops with this type costs about 1% more instructions on joins whose rows
/// have a single candidate.
enum GeosPreparedProbe<'a> {
    /// The probe as a GEOS geometry, evaluated against each candidate's WKB.
    Unprepared {
        refiner: &'a GeosRefiner,
        probe_geom: geos::Geometry,
    },
    /// The probe as a GEOS geometry, evaluated against each candidate prepared once and
    /// cached in the refiner.
    BuildPrepared {
        refiner: &'a GeosRefiner,
        probe_geom: geos::Geometry,
    },
    /// The prepared probe, evaluated against each candidate's WKB.
    ProbePrepared {
        refiner: &'a GeosRefiner,
        probe_prepared: OwnedPreparedGeometry,
    },
}

impl<'a> GeosPreparedProbe<'a> {
    fn try_new(refiner: &'a GeosRefiner, probe: &Wkb<'_>) -> Result<Self> {
        match refiner.actual_execution_mode() {
            ExecutionMode::PrepareNone => Ok(Self::Unprepared {
                refiner,
                probe_geom: wkb_to_geos_geometry(probe)?,
            }),
            ExecutionMode::PrepareBuild => Ok(Self::BuildPrepared {
                refiner,
                probe_geom: wkb_to_geos_geometry(probe)?,
            }),
            ExecutionMode::PrepareProbe => Ok(Self::ProbePrepared {
                refiner,
                probe_prepared: OwnedPreparedGeometry::try_from_wkb(probe)
                    .map_err(|e| DataFusionError::External(Box::new(e)))?,
            }),
            ExecutionMode::Speculative(_) => {
                sedona_internal_err!(
                    "Speculative execution mode should be translated to other execution modes"
                )
            }
        }
    }
}

impl PreparedProbe for GeosPreparedProbe<'_> {
    fn refine(
        &mut self,
        index_query_results: &[IndexQueryResult],
        matches: &mut Vec<(i32, i32)>,
    ) -> Result<()> {
        match self {
            Self::Unprepared {
                refiner,
                probe_geom,
            } => {
                for index_result in index_query_results {
                    if refiner.evaluator.evaluate(
                        index_result.wkb,
                        probe_geom,
                        index_result.distance,
                    )? {
                        matches.push(index_result.position);
                    }
                }
            }
            Self::BuildPrepared {
                refiner,
                probe_geom,
            } => {
                for index_result in index_query_results {
                    let (prepared_geom, is_newly_created) = refiner
                        .prepared_geoms
                        .get_or_create(index_result.geom_idx, || {
                            OwnedPreparedGeometry::try_from_wkb(index_result.wkb).map(Some)
                        })?;
                    let Some(prepared_geom) = prepared_geom else {
                        continue;
                    };
                    if is_newly_created {
                        let prep_geom_size = estimate_prep_geom_in_mem_size(index_result.wkb);
                        refiner
                            .mem_usage
                            .fetch_add(prep_geom_size, Ordering::Relaxed);
                    }
                    if refiner.evaluator.evaluate_prepare_build(
                        prepared_geom,
                        probe_geom,
                        index_result.distance,
                    )? {
                        matches.push(index_result.position);
                    }
                }
            }
            Self::ProbePrepared {
                refiner,
                probe_prepared,
            } => {
                for index_result in index_query_results {
                    if refiner.evaluator.evaluate_prepare_probe(
                        index_result.wkb,
                        probe_prepared,
                        index_result.distance,
                    )? {
                        matches.push(index_result.position);
                    }
                }
            }
        }
        Ok(())
    }
}

fn estimate_prep_geom_in_mem_size(wkb: &Wkb<'_>) -> usize {
    GEOS_SIZES.geometry_size(wkb)
}

impl IndexQueryResultRefiner for GeosRefiner {
    fn refine(
        &self,
        probe: &Wkb<'_>,
        index_query_results: &[IndexQueryResult],
    ) -> Result<Vec<(i32, i32)>> {
        let exec_mode = self.actual_execution_mode();
        match exec_mode {
            ExecutionMode::PrepareNone => self.refine_prepare_none(probe, index_query_results),
            ExecutionMode::PrepareBuild => self.refine_prepare_build(probe, index_query_results),
            ExecutionMode::PrepareProbe => self.refine_prepare_probe(probe, index_query_results),
            ExecutionMode::Speculative(_) => {
                sedona_internal_err!(
                    "Speculative execution mode should be translated to other execution modes"
                )
            }
        }
    }

    fn prepare_probe<'a>(
        &'a self,
        probe: &'a Wkb<'_>,
        _num_candidates: usize,
    ) -> Result<Option<Box<dyn PreparedProbe + 'a>>> {
        Ok(Some(Box::new(GeosPreparedProbe::try_new(self, probe)?)))
    }

    fn estimate_max_memory_usage(&self, build_stats: &GeoStatistics) -> usize {
        // The prepared geometry array is empty when the execution mode is already known
        // and is not PrepareBuild. When Speculative mode may select PrepareBuild for other
        // statistics, the index may combine this build partition with others and select it
        // from their combined statistics, so the estimate is kept.
        if self.prepared_geoms.is_empty() && !self.may_select_prepare_build {
            return 0;
        }

        GEOS_SIZES.estimate(build_stats)
    }

    fn may_prepare_build_geometries(&self) -> bool {
        may_prepare_build(
            &self.exec_mode,
            &self.exec_mode_selector,
            ExecutionMode::PrepareProbe,
        )
    }

    fn mem_usage(&self) -> usize {
        self.mem_usage.load(Ordering::Relaxed)
    }

    fn actual_execution_mode(&self) -> ExecutionMode {
        get_or_update_execution_mode(
            &self.exec_mode,
            &self.exec_mode_selector,
            ExecutionMode::PrepareProbe,
        )
    }

    fn need_more_probe_stats(&self) -> bool {
        self.exec_mode.get().is_none()
    }

    fn merge_probe_stats(&self, stats: GeoStatistics) {
        if let Some(selector) = self.exec_mode_selector.as_ref() {
            selector.merge_probe_stats(stats);
        }
    }
}

trait GeosPredicateEvaluator: Send + Sync {
    fn evaluate(&self, build: &Wkb, probe: &geos::Geometry, distance: Option<f64>) -> Result<bool>;

    fn evaluate_prepare_build(
        &self,
        build: &OwnedPreparedGeometry,
        probe: &geos::Geometry,
        distance: Option<f64>,
    ) -> Result<bool>;

    fn evaluate_prepare_probe(
        &self,
        build: &Wkb,
        probe: &OwnedPreparedGeometry,
        distance: Option<f64>,
    ) -> Result<bool>;
}

fn create_evaluator(predicate: &SpatialPredicate) -> Box<dyn GeosPredicateEvaluator> {
    match predicate {
        SpatialPredicate::Distance(_) => Box::new(GeosDistance),
        SpatialPredicate::Relation(predicate) => match predicate.relation_type {
            SpatialRelationType::Intersects => Box::new(GeosIntersects),
            SpatialRelationType::Contains => Box::new(GeosContains),
            SpatialRelationType::Within => Box::new(GeosWithin),
            SpatialRelationType::Covers => Box::new(GeosCovers),
            SpatialRelationType::CoveredBy => Box::new(GeosCoveredBy),
            SpatialRelationType::Touches => Box::new(GeosTouches),
            SpatialRelationType::Crosses => Box::new(GeosCrosses),
            SpatialRelationType::Overlaps => Box::new(GeosOverlaps),
            SpatialRelationType::Equals => Box::new(GeosEquals),
        },
        SpatialPredicate::KNearestNeighbors(_) => Box::new(GeosDistance), // Use distance for KNN
    }
}

struct GeosDistance;

impl GeosPredicateEvaluator for GeosDistance {
    fn evaluate(&self, build: &Wkb, probe: &geos::Geometry, distance: Option<f64>) -> Result<bool> {
        let Some(distance) = distance else {
            return Ok(false);
        };
        let build_geom = wkb_to_geos_geometry(build)?;
        let dist = build_geom
            .distance(probe)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        Ok(dist <= distance)
    }

    fn evaluate_prepare_build(
        &self,
        build: &OwnedPreparedGeometry,
        probe: &geos::Geometry,
        distance: Option<f64>,
    ) -> Result<bool> {
        let Some(distance) = distance else {
            return Ok(false);
        };
        let build_geom = build.geometry();
        let dist = build_geom
            .distance(probe)
            .map_err(|e| datafusion_common::DataFusionError::External(Box::new(e)))?;
        Ok(dist <= distance)
    }

    fn evaluate_prepare_probe(
        &self,
        build: &Wkb,
        probe: &OwnedPreparedGeometry,
        distance: Option<f64>,
    ) -> Result<bool> {
        let Some(distance) = distance else {
            return Ok(false);
        };
        let build_geom = wkb_to_geos_geometry(build)?;
        let probe_geom = probe.geometry();
        let dist = build_geom
            .distance(probe_geom)
            .map_err(|e| datafusion_common::DataFusionError::External(Box::new(e)))?;
        Ok(dist <= distance)
    }
}

// GeosEquals needs special handling since it uses covers + covered_by
#[derive(Debug)]
struct GeosEquals;

impl GeosPredicateEvaluator for GeosEquals {
    fn evaluate(
        &self,
        build: &Wkb,
        probe: &geos::Geometry,
        _distance: Option<f64>,
    ) -> Result<bool> {
        let build_geom = wkb_to_geos_geometry(build)?;
        let result = build_geom
            .equals(probe)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        Ok(result)
    }

    fn evaluate_prepare_build(
        &self,
        build: &OwnedPreparedGeometry,
        probe: &geos::Geometry,
        _distance: Option<f64>,
    ) -> Result<bool> {
        let equals = build
            .geometry()
            .equals(probe)
            .map_err(|e| datafusion_common::DataFusionError::External(Box::new(e)))?;
        Ok(equals)
    }

    fn evaluate_prepare_probe(
        &self,
        build: &Wkb,
        probe: &OwnedPreparedGeometry,
        _distance: Option<f64>,
    ) -> Result<bool> {
        let build_geom = wkb_to_geos_geometry(build)?;
        let equals = probe
            .geometry()
            .equals(&build_geom)
            .map_err(|e| datafusion_common::DataFusionError::External(Box::new(e)))?;
        Ok(equals)
    }
}

/// Macro to generate relation evaluators that use GEOS methods
macro_rules! impl_geos_evaluator {
    ($struct_name:ident, $geos_method:ident, $probe_geos_method:ident $(,)?) => {
        #[derive(Debug)]
        struct $struct_name;

        impl GeosPredicateEvaluator for $struct_name {
            fn evaluate(
                &self,
                build: &Wkb,
                probe: &geos::Geometry,
                _distance: Option<f64>,
            ) -> Result<bool> {
                let build_geom = wkb_to_geos_geometry(build)?;

                let result = build_geom
                    .$geos_method(probe)
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
                Ok(result)
            }

            fn evaluate_prepare_build(
                &self,
                build: &OwnedPreparedGeometry,
                probe: &geos::Geometry,
                _distance: Option<f64>,
            ) -> Result<bool> {
                let prepared = build.prepared().lock();
                prepared
                    .$geos_method(probe)
                    .map_err(|e| datafusion_common::DataFusionError::External(Box::new(e)))
            }

            fn evaluate_prepare_probe(
                &self,
                build: &Wkb,
                probe: &OwnedPreparedGeometry,
                _distance: Option<f64>,
            ) -> Result<bool> {
                let build_geom = wkb_to_geos_geometry(build)?;
                let prepared = probe.prepared().lock();
                prepared
                    .$probe_geos_method(&build_geom)
                    .map_err(|e| datafusion_common::DataFusionError::External(Box::new(e)))
            }
        }
    };
}

// Generate GEOS-based evaluators using the macro
impl_geos_evaluator!(GeosIntersects, intersects, intersects);
impl_geos_evaluator!(GeosContains, contains, within);
impl_geos_evaluator!(GeosWithin, within, contains);
impl_geos_evaluator!(GeosTouches, touches, touches);
impl_geos_evaluator!(GeosCrosses, crosses, crosses);
impl_geos_evaluator!(GeosOverlaps, overlaps, overlaps);
impl_geos_evaluator!(GeosCovers, covers, covered_by);
impl_geos_evaluator!(GeosCoveredBy, covered_by, covers);

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use sedona_testing::create::make_wkb;

    use super::*;

    #[test]
    fn test_owned_prepared_geometry_creation() {
        let wkb_buf = make_wkb("POINT(1.0 2.0)");
        let wkb = wkb::reader::read_wkb(&wkb_buf).unwrap();
        let owned_geom = OwnedPreparedGeometry::try_from_wkb(&wkb).unwrap();

        // Test that we can access the prepared geometry
        let mutex = owned_geom.prepared();
        let guard = mutex.lock();
        // If we got here without panic, the prepared geometry was created successfully
        drop(guard);
    }

    // Test cases for execution mode selection
    use crate::spatial_predicate::{DistancePredicate, RelationPredicate, SpatialRelationType};
    use datafusion_common::JoinSide;
    use datafusion_common::ScalarValue;
    use datafusion_physical_expr::PhysicalExpr;
    use datafusion_physical_expr::expressions::{Column, Literal};
    use sedona_common::DEFAULT_SPECULATIVE_THRESHOLD;
    use sedona_geometry::types::{
        GeometryTypeAndDimensions, GeometryTypeAndDimensionsSet, GeometryTypeId,
    };
    use std::sync::Arc;

    /// Helper function to create a dummy PhysicalExpr for testing
    fn create_dummy_column(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(name, index))
    }

    /// Helper function to create GeoStatistics with specific mean points per geometry
    fn create_geo_stats(total_geometries: i64, total_points: i64) -> GeoStatistics {
        GeoStatistics::empty()
            .with_total_geometries(total_geometries)
            .with_total_points(total_points)
    }

    /// Helper function to create a relation predicate
    fn create_relation_predicate(relation_type: SpatialRelationType) -> SpatialPredicate {
        SpatialPredicate::Relation(RelationPredicate::new(
            create_dummy_column("left_geom", 0),
            create_dummy_column("right_geom", 1),
            relation_type,
        ))
    }

    #[rstest]
    #[case(SpatialRelationType::Intersects)]
    #[case(SpatialRelationType::Contains)]
    #[case(SpatialRelationType::Within)]
    #[case(SpatialRelationType::Touches)]
    #[case(SpatialRelationType::Crosses)]
    #[case(SpatialRelationType::Overlaps)]
    #[case(SpatialRelationType::Covers)]
    #[case(SpatialRelationType::CoveredBy)]
    #[case(SpatialRelationType::Equals)]
    fn test_geos_evaluator_execution_modes_are_consistent(
        #[case] relation_type: SpatialRelationType,
    ) {
        let predicate = create_relation_predicate(relation_type);
        let evaluator = create_evaluator(&predicate);

        let build_buf = make_wkb("POLYGON((0 0, 0 10, 10 10, 10 0, 0 0))");
        let build = wkb::reader::read_wkb(&build_buf).unwrap();
        let prepared_build = OwnedPreparedGeometry::try_from_wkb(&build).unwrap();

        let probe_buf = make_wkb("POINT(5 5)");
        let probe = wkb::reader::read_wkb(&probe_buf).unwrap();
        let prepared_probe = OwnedPreparedGeometry::try_from_wkb(&probe).unwrap();

        let expected = evaluator
            .evaluate(&build, prepared_probe.geometry(), None)
            .unwrap();
        let prepare_build_result = evaluator
            .evaluate_prepare_build(&prepared_build, prepared_probe.geometry(), None)
            .unwrap();
        let prepare_probe_result = evaluator
            .evaluate_prepare_probe(&build, &prepared_probe, None)
            .unwrap();

        assert_eq!(prepare_build_result, expected);
        assert_eq!(prepare_probe_result, expected);
    }

    /// Helper function to create a distance predicate
    fn create_distance_predicate() -> SpatialPredicate {
        SpatialPredicate::Distance(DistancePredicate::new(
            create_dummy_column("left_geom", 0),
            create_dummy_column("right_geom", 1),
            Arc::new(Literal::new(ScalarValue::Float64(Some(100.0)))),
            JoinSide::None,
        ))
    }

    #[test]
    fn test_geos_refiner_distance_predicate_immediate_selection() {
        let predicate = create_distance_predicate();
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats);

        // Distance predicate should immediately select PrepareNone
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareNone);
        assert!(!refiner.need_more_probe_stats());
    }

    #[test]
    fn test_geos_refiner_intersects_needs_stats() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 8000); // 80 points per geometry (complex)
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats);

        // Intersects predicate should need probe stats to determine execution mode
        assert!(refiner.need_more_probe_stats());

        // Before probe stats, should return default mode
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareProbe);
    }

    // Build geometries of fewer than `geos.min_points_for_build_preparation` points on average
    // are not prepared whatever the probe side, nor geometries without points, which are not
    // more complex than any probe geometry
    #[rstest]
    #[case(50, 1000)] // 10 points per geometry
    #[case(0, 0)] // empty geometries
    fn test_geos_refiner_intersects_simple_build_immediate_selection(
        #[case] min_points_for_build_preparation: usize,
        #[case] total_points: i64,
    ) {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, total_points);
        let mut options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };
        options.geos.min_points_for_build_preparation = min_points_for_build_preparation;

        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats);

        // Intersects should immediately select PrepareProbe
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareProbe);
        assert!(!refiner.need_more_probe_stats());
        assert!(refiner.prepared_geoms.is_empty());
    }

    #[rstest]
    #[case(SpatialRelationType::Contains)]
    #[case(SpatialRelationType::Covers)]
    fn test_geos_refiner_contains_predicate_immediate_selection(
        #[case] relation_type: SpatialRelationType,
    ) {
        let predicate = create_relation_predicate(relation_type);
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = GeosRefiner::new(&predicate, options.clone(), 100, build_stats);

        // Contains predicate should immediately select PrepareNone, since build side is not complex enough
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareNone);
        assert!(!refiner.need_more_probe_stats());

        let build_stats = create_geo_stats(100, 8000);
        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats);

        // Contains predicate should immediately select PrepareBuild, since build side is complex enough
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareBuild);
        assert!(!refiner.need_more_probe_stats());
    }

    #[rstest]
    #[case(SpatialRelationType::Within)]
    #[case(SpatialRelationType::CoveredBy)]
    fn test_geos_refiner_within_predicate_immediate_selection(
        #[case] relation_type: SpatialRelationType,
    ) {
        let predicate = create_relation_predicate(relation_type);
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats);

        // Within predicate should immediately select PrepareProbe
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareProbe);
        assert!(!refiner.need_more_probe_stats());
    }

    #[rstest]
    #[case(SpatialRelationType::Touches)]
    #[case(SpatialRelationType::Crosses)]
    #[case(SpatialRelationType::Overlaps)]
    #[case(SpatialRelationType::Equals)]
    fn test_geos_refiner_other_predicates_immediate_selection(
        #[case] relation_type: SpatialRelationType,
    ) {
        let predicate = create_relation_predicate(relation_type);
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats);

        // Other predicates should immediately select PrepareNone
        assert_eq!(
            refiner.actual_execution_mode(),
            ExecutionMode::PrepareNone,
            "Failed for relation type: {relation_type:?}"
        );
        assert!(
            !refiner.need_more_probe_stats(),
            "Failed for relation type: {relation_type:?}"
        );
    }

    #[test]
    fn test_geos_refiner_intersects_with_stats_prefer_build() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 8000); // 80 points per geometry (complex)
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(50), // Use smaller threshold for testing
            ..Default::default()
        };

        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats);

        // Merge probe stats with simpler geometries (30 points per geometry)
        let probe_stats = create_geo_stats(50, 1500); // 30 points per geometry
        refiner.merge_probe_stats(probe_stats);

        // Build side has more complex geometries (80 > 30), should select PrepareBuild
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareBuild);
    }

    #[test]
    fn test_geos_refiner_intersects_with_stats_prefer_probe() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 3000); // 30 points per geometry
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats);

        // Merge probe stats with more complex geometries (80 points per geometry)
        let probe_stats = create_geo_stats(50, 4000); // 80 points per geometry
        refiner.merge_probe_stats(probe_stats);

        // Probe side has more complex geometries (80 > 30), should select PrepareProbe
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareProbe);
    }

    #[test]
    fn test_geos_refiner_non_speculative_mode() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };

        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats);

        // Non-speculative mode should immediately select the specified mode
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareBuild);
        assert!(!refiner.need_more_probe_stats());
    }

    #[rstest]
    // Intersects predicate scenarios
    #[case(
        SpatialRelationType::Intersects,
        100, 3000, // 30 points per geometry
        50, 4000,  // 80 points per geometry
        ExecutionMode::PrepareProbe
    )]
    #[case(
        SpatialRelationType::Intersects,
        100, 8000, // 80 points per geometry (>= 50)
        50, 1500,  // 30 points per geometry
        ExecutionMode::PrepareBuild
    )]
    #[case(
        SpatialRelationType::Intersects,
        100, 4000, // 40 points per geometry (< 50)
        50, 1500,  // 30 points per geometry
        ExecutionMode::PrepareProbe
    )]
    #[case(
        SpatialRelationType::Intersects,
        100, 5000, // 50 points per geometry
        50, 2500,  // 50 points per geometry
        ExecutionMode::PrepareProbe // Default when not build > probe
    )]
    // Contains predicate scenarios
    #[case(
        SpatialRelationType::Contains,
        100, 8000, // 80 points per geometry (>= 50)
        50, 1500,  // 30 points per geometry (irrelevant)
        ExecutionMode::PrepareBuild
    )]
    #[case(
        SpatialRelationType::Contains,
        100, 4000, // 40 points per geometry (< 50)
        50, 8000,  // 160 points per geometry (irrelevant)
        ExecutionMode::PrepareNone
    )]
    // Covers predicate scenarios
    #[case(
        SpatialRelationType::Covers,
        100, 6000, // 60 points per geometry (>= 50)
        50, 1000,  // 20 points per geometry (irrelevant)
        ExecutionMode::PrepareBuild
    )]
    #[case(
        SpatialRelationType::Covers,
        100, 3000, // 30 points per geometry (< 50)
        50, 8000,  // 160 points per geometry (irrelevant)
        ExecutionMode::PrepareNone
    )]
    fn test_geos_refiner_select_optimal_mode(
        #[case] predicate_type: SpatialRelationType,
        #[case] build_geom_count: i64,
        #[case] build_points: i64,
        #[case] probe_geom_count: i64,
        #[case] probe_points: i64,
        #[case] expected_mode: ExecutionMode,
    ) {
        let predicate = create_relation_predicate(predicate_type);

        let selector = GeosOptimalModeSelector {
            predicate: predicate.clone(),
            min_points_for_build_preparation: 50.0,
        };

        let build_stats = create_geo_stats(build_geom_count, build_points);
        let probe_stats = create_geo_stats(probe_geom_count, probe_points);
        let result = selector.select(&build_stats, &probe_stats);
        assert_eq!(result, expected_mode);
    }

    #[test]
    fn test_geos_refiner_prepared_geom_array_sizing() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 1000);
        let num_build_geoms = 500;

        // Test PrepareBuild mode - should allocate array for all build geometries
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let refiner = GeosRefiner::new(&predicate, options, num_build_geoms, build_stats.clone());
        assert!(refiner.prepared_geoms.len() == num_build_geoms);

        // Test PrepareProbe mode - should not allocate array for build geometries
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareProbe,
            ..Default::default()
        };
        let refiner = GeosRefiner::new(&predicate, options, num_build_geoms, build_stats.clone());
        assert!(refiner.prepared_geoms.is_empty());

        // Test PrepareNone mode - should not allocate array for build geometries
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareNone,
            ..Default::default()
        };
        let refiner = GeosRefiner::new(&predicate, options, num_build_geoms, build_stats);
        assert!(refiner.prepared_geoms.is_empty());
    }

    // With 10 points per build geometry, Speculative mode selects PrepareProbe for Intersects,
    // PrepareNone for Contains, PrepareProbe for Within and PrepareNone for Touches up front.
    // Intersects and Contains keep their estimate: their mode depends on the build statistics,
    // which may change when build partitions are combined.
    #[rstest]
    #[case(
        SpatialRelationType::Intersects,
        ExecutionMode::PrepareBuild,
        true,
        true
    )]
    #[case(
        SpatialRelationType::Intersects,
        ExecutionMode::PrepareProbe,
        false,
        false
    )]
    #[case(
        SpatialRelationType::Intersects,
        ExecutionMode::PrepareNone,
        false,
        false
    )]
    #[case(
        SpatialRelationType::Intersects,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        false,
        true
    )]
    #[case(SpatialRelationType::Contains, ExecutionMode::PrepareBuild, true, true)]
    #[case(
        SpatialRelationType::Contains,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        false,
        true
    )]
    #[case(
        SpatialRelationType::Within,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        false,
        false
    )]
    #[case(
        SpatialRelationType::Touches,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        false,
        false
    )]
    fn test_geos_refiner_estimate_follows_execution_mode(
        #[case] relation_type: SpatialRelationType,
        #[case] execution_mode: ExecutionMode,
        #[case] prepares_build: bool,
        #[case] reserves_memory: bool,
    ) {
        let predicate = create_relation_predicate(relation_type);
        let options = SpatialJoinOptions {
            execution_mode,
            ..Default::default()
        };
        // 100 build geometries of 10 points and 400 WKB bytes each
        let build_stats = create_geo_stats(100, 1000).with_total_size_bytes(40_000);
        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats.clone());
        assert_eq!(!refiner.prepared_geoms.is_empty(), prepares_build);

        let estimate = refiner.estimate_max_memory_usage(&build_stats);
        if reserves_memory {
            assert!(estimate > 0);
        } else {
            assert_eq!(estimate, 0);
        }
    }

    // A spatial partition's index may combine build partitions whose memory was estimated
    // separately, and Speculative mode chooses again from their combined statistics: polygons
    // of 31 points are not prepared on their own, but are once combined with polygons of 71
    // points (51 on average, at least `geos.min_points_for_build_preparation`).
    #[rstest]
    fn test_geos_refiner_estimates_cover_combined_build_partitions(
        #[values(SpatialRelationType::Contains, SpatialRelationType::Covers)]
        relation_type: SpatialRelationType,
    ) {
        let predicate = create_relation_predicate(relation_type);
        let options = SpatialJoinOptions::default();
        // 100 polygons of 31 points (509 WKB bytes each) and 100 of 71 points (1,149 bytes)
        let simple = create_geo_stats(100, 3_100)
            .with_polygonal_count(100)
            .with_total_size_bytes(50_900);
        let complex = create_geo_stats(100, 7_100)
            .with_polygonal_count(100)
            .with_total_size_bytes(114_900);
        let mut combined = simple.clone();
        combined.merge(&complex);

        let estimate = |stats: &GeoStatistics| {
            GeosRefiner::new(&predicate, options.clone(), 100, stats.clone())
                .estimate_max_memory_usage(stats)
        };
        let combined_refiner = GeosRefiner::new(&predicate, options.clone(), 200, combined.clone());
        assert!(!combined_refiner.prepared_geoms.is_empty());
        assert!(
            estimate(&simple) + estimate(&complex)
                >= combined_refiner.estimate_max_memory_usage(&combined)
        );
    }

    // The memory estimate relies on `may_select_prepare_build`, so it must say whether the
    // selector selects PrepareBuild for some statistics.
    #[rstest]
    fn test_geos_selector_may_select_prepare_build_matches_selection(
        #[values(
            create_relation_predicate(SpatialRelationType::Intersects),
            create_relation_predicate(SpatialRelationType::Contains),
            create_relation_predicate(SpatialRelationType::Within),
            create_relation_predicate(SpatialRelationType::Covers),
            create_relation_predicate(SpatialRelationType::CoveredBy),
            create_relation_predicate(SpatialRelationType::Touches),
            create_relation_predicate(SpatialRelationType::Crosses),
            create_relation_predicate(SpatialRelationType::Overlaps),
            create_relation_predicate(SpatialRelationType::Equals),
            create_distance_predicate()
        )]
        predicate: SpatialPredicate,
    ) {
        use crate::refine::test_util::selects_prepare_build;

        let selector = GeosOptimalModeSelector {
            predicate,
            min_points_for_build_preparation: SpatialJoinOptions::default()
                .geos
                .min_points_for_build_preparation
                as f64,
        };
        assert_eq!(
            selector.may_select_prepare_build(),
            selects_prepare_build(&selector)
        );
    }

    // The build side collector counts the memory estimated for prepared build geometries only
    // when `may_select_prepare_build_for` holds for the statistics of the whole build side.
    #[rstest]
    fn test_geos_selector_may_select_prepare_build_for_matches_selection(
        #[values(
            create_relation_predicate(SpatialRelationType::Intersects),
            create_relation_predicate(SpatialRelationType::Contains),
            create_relation_predicate(SpatialRelationType::Within),
            create_relation_predicate(SpatialRelationType::Covers),
            create_relation_predicate(SpatialRelationType::CoveredBy),
            create_relation_predicate(SpatialRelationType::Touches),
            create_relation_predicate(SpatialRelationType::Crosses),
            create_relation_predicate(SpatialRelationType::Overlaps),
            create_relation_predicate(SpatialRelationType::Equals),
            create_distance_predicate()
        )]
        predicate: SpatialPredicate,
    ) {
        use crate::refine::test_util::assert_may_select_prepare_build_for_matches_selection;

        let selector = GeosOptimalModeSelector {
            predicate,
            min_points_for_build_preparation: SpatialJoinOptions::default()
                .geos
                .min_points_for_build_preparation
                as f64,
        };
        assert_may_select_prepare_build_for_matches_selection(&selector);
    }

    // The index of a spatial partition whose prepared build geometries do not fit in memory
    // uses `execution_mode_without_build_preparation` instead of Speculative mode.
    #[rstest]
    fn test_geos_selector_mode_without_build_preparation_matches_selection(
        #[values(
            create_relation_predicate(SpatialRelationType::Intersects),
            create_relation_predicate(SpatialRelationType::Contains),
            create_relation_predicate(SpatialRelationType::Within),
            create_relation_predicate(SpatialRelationType::Covers),
            create_relation_predicate(SpatialRelationType::CoveredBy),
            create_relation_predicate(SpatialRelationType::Touches),
            create_relation_predicate(SpatialRelationType::Crosses),
            create_relation_predicate(SpatialRelationType::Overlaps),
            create_relation_predicate(SpatialRelationType::Equals),
            create_distance_predicate()
        )]
        predicate: SpatialPredicate,
    ) {
        use crate::refine::test_util::assert_mode_without_build_preparation_matches_selection;

        let selector = GeosOptimalModeSelector {
            predicate: predicate.clone(),
            min_points_for_build_preparation: SpatialJoinOptions::default()
                .geos
                .min_points_for_build_preparation
                as f64,
        };
        assert_mode_without_build_preparation_matches_selection(&selector, &predicate);
    }

    // GEOS prepares build geometries of at least `geos.min_points_for_build_preparation` (50)
    // points on average for `Intersects`, `Contains` and `Covers`: not polygons of 6 points,
    // nor of 31 points, but polygons of 31 and 71 points combined (51 on average).
    #[rstest]
    #[case(
        SpatialRelationType::Intersects,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        6,
        false
    )]
    #[case(
        SpatialRelationType::Intersects,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        80,
        true
    )]
    #[case(
        SpatialRelationType::Contains,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        31,
        false
    )]
    #[case(
        SpatialRelationType::Contains,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        51,
        true
    )]
    #[case(
        SpatialRelationType::Touches,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        80,
        false
    )]
    #[case(SpatialRelationType::Intersects, ExecutionMode::PrepareBuild, 6, true)]
    #[case(
        SpatialRelationType::Intersects,
        ExecutionMode::PrepareProbe,
        80,
        false
    )]
    fn test_geos_refiner_may_prepare_build_geometries_follows_build_statistics(
        #[case] relation_type: SpatialRelationType,
        #[case] execution_mode: ExecutionMode,
        #[case] mean_points: i64,
        #[case] may_prepare: bool,
    ) {
        let predicate = create_relation_predicate(relation_type);
        let options = SpatialJoinOptions {
            execution_mode,
            ..Default::default()
        };
        let build_stats = create_geo_stats(100, 100 * mean_points);
        let refiner = GeosRefiner::new(&predicate, options, 0, build_stats);
        assert_eq!(refiner.may_prepare_build_geometries(), may_prepare);
    }

    #[test]
    fn test_geos_refiner_may_prepare_build_geometries_follows_probe_selection() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 8000); // 80 points per geometry
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(50),
            ..Default::default()
        };
        let refiner = GeosRefiner::new(&predicate, options, 100, build_stats);
        assert!(refiner.may_prepare_build_geometries());

        // More complex probe geometries (100 points per geometry) select PrepareProbe
        refiner.merge_probe_stats(create_geo_stats(50, 5000));
        assert!(!refiner.may_prepare_build_geometries());
    }

    fn make_geos_refiner(
        predicate: &SpatialPredicate,
        execution_mode: ExecutionMode,
    ) -> Arc<dyn IndexQueryResultRefiner> {
        let options = SpatialJoinOptions {
            execution_mode,
            ..Default::default()
        };
        Arc::new(GeosRefiner::new(
            predicate,
            options,
            50,
            create_geo_stats(50, 250),
        ))
    }

    #[rstest]
    fn test_geos_refine_in_pieces_matches_one_call(
        #[values(
            ExecutionMode::PrepareNone,
            ExecutionMode::PrepareBuild,
            ExecutionMode::PrepareProbe
        )]
        execution_mode: ExecutionMode,
        #[values(
            SpatialRelationType::Intersects,
            SpatialRelationType::Contains,
            SpatialRelationType::Within,
            SpatialRelationType::Touches
        )]
        relation_type: SpatialRelationType,
        #[values("POLYGON ((0 0, 0 5, 5 5, 5 0, 0 0))", "POINT (2.5 2.5)")] probe: &str,
    ) {
        use crate::refine::test_util::*;

        let predicate = create_relation_predicate(relation_type);
        let probe_buf = make_wkb(probe);
        let probe = wkb::reader::read_wkb(&probe_buf).unwrap();
        let bufs = square_wkbs();
        let wkbs: Vec<_> = bufs
            .iter()
            .map(|buf| wkb::reader::read_wkb(buf).unwrap())
            .collect();
        let candidates = candidates(&wkbs, &[None]);

        let make_refiner = || make_geos_refiner(&predicate, execution_mode);
        let matches = assert_pieces_match_one_call(&make_refiner, &probe, &candidates).unwrap();
        if matches!(relation_type, SpatialRelationType::Intersects) {
            assert!(!matches.is_empty());
        }
    }

    #[rstest]
    fn test_geos_refine_in_pieces_distance(
        #[values(
            ExecutionMode::PrepareNone,
            ExecutionMode::PrepareBuild,
            ExecutionMode::PrepareProbe
        )]
        execution_mode: ExecutionMode,
    ) {
        use crate::refine::test_util::*;

        let predicate = create_distance_predicate();
        let probe_buf = make_wkb("POINT (0 0)");
        let probe = wkb::reader::read_wkb(&probe_buf).unwrap();
        let build_buf = make_wkb("POINT (3 4)");
        let wkbs = [wkb::reader::read_wkb(&build_buf).unwrap()];
        // The point is 5 away from the probe: only the distances 5 and 6 match.
        let candidates = candidates(&wkbs, &[Some(4.5), Some(5.0), Some(6.0), None]);

        let make_refiner = || make_geos_refiner(&predicate, execution_mode);
        let matches = assert_pieces_match_one_call(&make_refiner, &probe, &candidates).unwrap();
        let expected: Vec<(i32, i32)> = (0..200)
            .filter(|i| matches!(i % 4, 1 | 2))
            .map(|i| (0, i))
            .collect();
        assert_eq!(matches, expected);
    }

    #[rstest]
    fn test_geos_refine_in_pieces_unparseable_probe(
        #[values(
            ExecutionMode::PrepareNone,
            ExecutionMode::PrepareBuild,
            ExecutionMode::PrepareProbe
        )]
        execution_mode: ExecutionMode,
    ) {
        use crate::refine::test_util::*;

        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let probe_buf = two_point_ring_wkb();
        let probe = wkb::reader::read_wkb(&probe_buf).unwrap();
        let bufs = square_wkbs();
        let wkbs: Vec<_> = bufs
            .iter()
            .map(|buf| wkb::reader::read_wkb(buf).unwrap())
            .collect();
        let candidates = candidates(&wkbs, &[None]);

        // GEOS rejects a ring of 2 points, in one call and in pieces alike.
        let make_refiner = || make_geos_refiner(&predicate, execution_mode);
        let err = assert_pieces_match_one_call(&make_refiner, &probe, &candidates).unwrap_err();
        let refiner = make_refiner();
        let Err(pieces_err) = refine_in_pieces(refiner.as_ref(), &probe, &candidates, 7) else {
            panic!("pieces should fail");
        };
        let is_external = |e: &DataFusionError| matches!(e, DataFusionError::External(_));
        assert_eq!(is_external(&pieces_err), is_external(&err));
        if execution_mode == ExecutionMode::PrepareProbe {
            assert!(is_external(&err), "{err}");
        }
    }

    /// The estimate follows the class of the build geometries: points 280 bytes each,
    /// multipoints 160 bytes plus 7.8x their WKB size, lines 1,000 bytes plus 2.2x, polygons
    /// 1,600 bytes plus 4.3x.
    #[rstest]
    #[case(GeometryTypeId::Point, [100, 0, 0], 2_100, 28_000)]
    #[case(GeometryTypeId::MultiPoint, [100, 0, 0], 21_900, 16_000 + 170_820)]
    #[case(GeometryTypeId::LineString, [0, 100, 0], 100_000, 100_000 + 220_000)]
    #[case(GeometryTypeId::Polygon, [0, 0, 100], 100_000, 160_000 + 430_000)]
    fn test_geos_refiner_estimate_follows_geometry_class(
        #[case] geometry_type: GeometryTypeId,
        #[case] counts: [i64; 3],
        #[case] wkb_bytes: i64,
        #[case] expected: usize,
    ) {
        let [puntal, lineal, polygonal] = counts;
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let mut types = GeometryTypeAndDimensionsSet::new();
        types.insert_or_ignore(&GeometryTypeAndDimensions::new(
            geometry_type,
            geo_traits::Dimensions::Xy,
        ));
        let build_stats = GeoStatistics::empty()
            .with_total_geometries(puntal + lineal + polygonal)
            .with_puntal_count(puntal)
            .with_lineal_count(lineal)
            .with_polygonal_count(polygonal)
            .with_total_size_bytes(wkb_bytes)
            .with_geometry_types(Some(types));
        let refiner = GeosRefiner::new(
            &create_relation_predicate(SpatialRelationType::Intersects),
            options,
            100,
            build_stats.clone(),
        );
        assert_eq!(refiner.estimate_max_memory_usage(&build_stats), expected);
    }

    /// Each prepared build geometry counts the estimate of its class: a square of 93 WKB
    /// bytes counts 1,600 + 4.3 * 93 bytes, rounded up.
    #[test]
    fn test_geos_refiner_counts_prepared_geometries_by_class() {
        use crate::refine::test_util::*;

        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let refiner = make_geos_refiner(&predicate, ExecutionMode::PrepareBuild);
        let initial = refiner.mem_usage();
        let probe_buf = make_wkb("POLYGON ((0 0, 0 5, 5 5, 5 0, 0 0))");
        let probe = wkb::reader::read_wkb(&probe_buf).unwrap();
        let bufs = square_wkbs();
        assert!(bufs.iter().all(|buf| buf.len() == 93));
        let wkbs: Vec<_> = bufs
            .iter()
            .map(|buf| wkb::reader::read_wkb(buf).unwrap())
            .collect();

        refiner.refine(&probe, &candidates(&wkbs, &[None])).unwrap();
        assert_eq!(refiner.mem_usage(), initial + 50 * (1_600 + 400));
    }
}
