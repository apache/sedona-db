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
use std::{
    marker::PhantomData,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use datafusion_common::Result;
use sedona_common::{ExecutionMode, SpatialJoinOptions, TgIndexType, sedona_internal_err};
use sedona_expr::statistics::GeoStatistics;
use sedona_tg::tg::{self, BinaryPredicate};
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

/// Memory of tg geometries parsed with the YStripes index. Points take 3.1-3.3 times their
/// WKB size. Multipoints of 2 to 500 points take up to 11% less than 160 bytes plus 2.16
/// times their WKB size if XY, and up to 22% less if XYZ. Lines take 1.1-1.2 times their WKB
/// size plus a fixed part. Polygons take 1.5 times on real data but 2.8 times for regular
/// polygons such as buffers: their size depends on shape more than on type, so they keep
/// twice their WKB size.
const TG_YSTRIPES_SIZES: PreparedSizeModel = PreparedSizeModel {
    point: PreparedSize {
        bytes_per_geometry: 0,
        wkb_percent: 340,
    },
    multipoint: PreparedSize {
        bytes_per_geometry: 160,
        wkb_percent: 216,
    },
    lineal: PreparedSize {
        bytes_per_geometry: 120,
        wkb_percent: 120,
    },
    polygonal: PreparedSize {
        bytes_per_geometry: 0,
        wkb_percent: 200,
    },
};

/// Memory of tg geometries parsed with the Natural index: as with YStripes, except
/// polygons, which take 1.1 times their WKB size plus a fixed part.
const TG_NATURAL_SIZES: PreparedSizeModel = PreparedSizeModel {
    polygonal: PreparedSize {
        bytes_per_geometry: 120,
        wkb_percent: 115,
    },
    ..TG_YSTRIPES_SIZES
};

/// TG-specific optimal mode selector that chooses the best execution mode
/// based on geometry complexity and TG library characteristics.
struct TgOptimalModeSelector {
    predicate: SpatialPredicate,
}

impl TgOptimalModeSelector {
    fn select_intersects(
        &self,
        build_stats: &GeoStatistics,
        probe_stats: &GeoStatistics,
    ) -> ExecutionMode {
        let build_mean_points_per_geometry = build_stats.mean_points_per_geometry().unwrap_or(0.0);
        let probe_mean_points_per_geometry = probe_stats.mean_points_per_geometry().unwrap_or(0.0);

        let max_mean_points_per_geometry =
            build_mean_points_per_geometry.max(probe_mean_points_per_geometry);
        if max_mean_points_per_geometry <= 32.0 {
            // If the mean points per geometry is less than 32, the geometries are not complex enough to
            // benefit from prepared geometries. TG itself will skip creating index for such geometries.
            // Please refer to `default_index_spread` in tg.c for more details.
            //
            // We select PrepareProbe here because we want TG to automatically figure out whether to create
            // index for each individual probe geometry. We don't use PrepareBuild because it will take
            // lots of memory storing not-prepared geometries, while it does not trade much for the
            // performance.
            ExecutionMode::PrepareProbe
        } else {
            // Choose a more complex side to prepare the geometries
            if build_mean_points_per_geometry > probe_mean_points_per_geometry {
                ExecutionMode::PrepareBuild
            } else {
                ExecutionMode::PrepareProbe
            }
        }
    }

    fn select_contains_covers(&self, build_stats: &GeoStatistics) -> ExecutionMode {
        let build_mean_points = build_stats.mean_points_per_geometry().unwrap_or(0.0);
        if build_mean_points >= 32.0 {
            ExecutionMode::PrepareBuild
        } else {
            ExecutionMode::PrepareNone
        }
    }
}

impl SelectOptimalMode for TgOptimalModeSelector {
    fn select(&self, build_stats: &GeoStatistics, probe_stats: &GeoStatistics) -> ExecutionMode {
        if matches!(
            &self.predicate,
            SpatialPredicate::Relation(RelationPredicate {
                relation_type: SpatialRelationType::Intersects,
                ..
            })
        ) {
            self.select_intersects(build_stats, probe_stats)
        } else {
            self.select_without_probe_stats(build_stats)
                .unwrap_or(ExecutionMode::PrepareNone)
        }
    }

    fn select_without_probe_stats(&self, build_stats: &GeoStatistics) -> Option<ExecutionMode> {
        match &self.predicate {
            SpatialPredicate::Distance(_) => Some(ExecutionMode::PrepareNone),
            SpatialPredicate::KNearestNeighbors(_) => Some(ExecutionMode::PrepareNone),
            SpatialPredicate::Relation(predicate) => {
                match predicate.relation_type {
                    SpatialRelationType::Intersects => {
                        // Both PrepareBuild and PrepareProbe can be used for intersects predicate.
                        // Build geometries are prepared only when they are more complex than probe
                        // geometries: if they are not prepared for probe geometries without points,
                        // they are not prepared whatever the probe side. Otherwise, we need
                        // statistics from the probe side to select the optimal execution mode.
                        match self.select_intersects(build_stats, &GeoStatistics::empty()) {
                            ExecutionMode::PrepareBuild => None,
                            mode => Some(mode),
                        }
                    }
                    SpatialRelationType::Contains | SpatialRelationType::Covers => {
                        // PrepareBuild is the only execution mode that works for Contains and Covers.
                        // However, it needs additional memory so it is not always beneficial to
                        // use it.
                        Some(self.select_contains_covers(build_stats))
                    }
                    SpatialRelationType::Within | SpatialRelationType::CoveredBy => {
                        Some(ExecutionMode::PrepareProbe)
                    }
                    _ => {
                        // Other predicates cannot be accelerated by prepared geometries.
                        Some(ExecutionMode::PrepareNone)
                    }
                }
            }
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

/// A refiner that uses the tiny geometry library to evaluate spatial predicates.
pub(crate) struct TgRefiner {
    evaluator: Box<dyn TgPredicateEvaluator>,
    prepared_geoms: InitOnceArray<Option<tg::Geom>>,
    index_type: tg::IndexType,
    /// Memory of build geometries parsed with `index_type`
    prepared_sizes: PreparedSizeModel,
    mem_usage: AtomicUsize,
    exec_mode: OnceLock<ExecutionMode>,
    exec_mode_selector: Option<ExecModeSelector>,
    /// Whether Speculative mode may select PrepareBuild for some statistics.
    may_select_prepare_build: bool,
}

impl TgRefiner {
    pub fn try_new(
        predicate: &SpatialPredicate,
        options: SpatialJoinOptions,
        num_build_geoms: usize,
        build_stats: GeoStatistics,
    ) -> Result<Self> {
        let evaluator: Box<dyn TgPredicateEvaluator> = create_evaluator(predicate)?;
        let (index_type, prepared_sizes) = match options.tg.index_type {
            TgIndexType::Natural => (tg::IndexType::Natural, TG_NATURAL_SIZES),
            TgIndexType::YStripes => (tg::IndexType::YStripes, TG_YSTRIPES_SIZES),
        };

        let exec_mode = OnceLock::new();
        let mut may_select_prepare_build = false;
        let exec_mode_selector = match options.execution_mode {
            ExecutionMode::Speculative(n) => {
                let selector = TgOptimalModeSelector {
                    predicate: predicate.clone(),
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
        Ok(Self {
            evaluator,
            prepared_geoms,
            index_type,
            prepared_sizes,
            mem_usage: AtomicUsize::new(mem_usage),
            exec_mode,
            exec_mode_selector,
            may_select_prepare_build,
        })
    }

    fn refine_prepare_build(
        &self,
        probe: &wkb::reader::Wkb<'_>,
        index_query_results: &[IndexQueryResult],
    ) -> Result<Vec<(i32, i32)>> {
        let mut build_batch_positions = Vec::with_capacity(index_query_results.len());
        let probe_geom = tg::Geom::parse_wkb(probe.buf(), self.index_type)?;
        for index_result in index_query_results {
            let (build_geom, is_newly_created) =
                self.prepared_geoms
                    .get_or_create(index_result.geom_idx, || {
                        let geom = tg::Geom::parse_wkb(index_result.wkb.buf(), self.index_type)?;
                        Ok(Some(geom))
                    })?;
            let Some(build_geom) = build_geom else {
                continue;
            };
            if is_newly_created {
                let prep_geom_size = build_geom.memsize();
                self.mem_usage.fetch_add(prep_geom_size, Ordering::Relaxed);
            }
            if self
                .evaluator
                .evaluate(build_geom, &probe_geom, index_result.distance)?
            {
                build_batch_positions.push(index_result.position);
            }
        }
        Ok(build_batch_positions)
    }

    fn refine_not_prepare_build(
        &self,
        probe: &wkb::reader::Wkb<'_>,
        index_query_results: &[IndexQueryResult],
        probe_index_type: tg::IndexType,
    ) -> Result<Vec<(i32, i32)>> {
        let mut build_batch_positions = Vec::with_capacity(index_query_results.len());
        let probe_geom = tg::Geom::parse_wkb(probe.buf(), probe_index_type)?;
        for index_result in index_query_results {
            let build_geom = tg::Geom::parse_wkb(index_result.wkb.buf(), tg::IndexType::Unindexed)?;
            if self
                .evaluator
                .evaluate(&build_geom, &probe_geom, index_result.distance)?
            {
                build_batch_positions.push(index_result.position);
            }
        }
        Ok(build_batch_positions)
    }
}

/// A probe parsed by a [`TgRefiner`] in its execution mode, for refining its candidates
/// in several calls.
///
/// Its loops are those of `refine_prepare_build` and `refine_not_prepare_build`. `refine`
/// keeps its own copy: it runs for every probe row, and sharing the loops with this type
/// costs about 1% more instructions on joins whose rows have a single candidate.
enum TgPreparedProbe<'a> {
    /// Build geometries are parsed once and cached in the refiner.
    PrepareBuild {
        refiner: &'a TgRefiner,
        probe_geom: tg::Geom,
    },
    /// Build geometries are parsed for each evaluation; the probe is indexed in
    /// `PrepareProbe` mode and not in `PrepareNone` mode.
    NotPrepareBuild {
        refiner: &'a TgRefiner,
        probe_geom: tg::Geom,
    },
}

impl<'a> TgPreparedProbe<'a> {
    fn try_new(refiner: &'a TgRefiner, probe: &Wkb<'_>) -> Result<Self> {
        match refiner.actual_execution_mode() {
            ExecutionMode::PrepareNone => Ok(Self::NotPrepareBuild {
                refiner,
                probe_geom: tg::Geom::parse_wkb(probe.buf(), tg::IndexType::Unindexed)?,
            }),
            ExecutionMode::PrepareBuild => Ok(Self::PrepareBuild {
                refiner,
                probe_geom: tg::Geom::parse_wkb(probe.buf(), refiner.index_type)?,
            }),
            ExecutionMode::PrepareProbe => Ok(Self::NotPrepareBuild {
                refiner,
                probe_geom: tg::Geom::parse_wkb(probe.buf(), refiner.index_type)?,
            }),
            ExecutionMode::Speculative(_) => {
                sedona_internal_err!(
                    "Speculative execution mode should be translated to other execution modes"
                )
            }
        }
    }
}

impl PreparedProbe for TgPreparedProbe<'_> {
    fn refine(
        &mut self,
        index_query_results: &[IndexQueryResult],
        matches: &mut Vec<(i32, i32)>,
    ) -> Result<()> {
        match self {
            Self::PrepareBuild {
                refiner,
                probe_geom,
            } => {
                for index_result in index_query_results {
                    let (build_geom, is_newly_created) =
                        refiner
                            .prepared_geoms
                            .get_or_create(index_result.geom_idx, || {
                                let geom = tg::Geom::parse_wkb(
                                    index_result.wkb.buf(),
                                    refiner.index_type,
                                )?;
                                Ok(Some(geom))
                            })?;
                    let Some(build_geom) = build_geom else {
                        continue;
                    };
                    if is_newly_created {
                        let prep_geom_size = build_geom.memsize();
                        refiner
                            .mem_usage
                            .fetch_add(prep_geom_size, Ordering::Relaxed);
                    }
                    if refiner
                        .evaluator
                        .evaluate(build_geom, probe_geom, index_result.distance)?
                    {
                        matches.push(index_result.position);
                    }
                }
            }
            Self::NotPrepareBuild {
                refiner,
                probe_geom,
            } => {
                for index_result in index_query_results {
                    let build_geom =
                        tg::Geom::parse_wkb(index_result.wkb.buf(), tg::IndexType::Unindexed)?;
                    if refiner
                        .evaluator
                        .evaluate(&build_geom, probe_geom, index_result.distance)?
                    {
                        matches.push(index_result.position);
                    }
                }
            }
        }
        Ok(())
    }
}

impl IndexQueryResultRefiner for TgRefiner {
    fn refine(
        &self,
        probe: &Wkb<'_>,
        index_query_results: &[IndexQueryResult],
    ) -> Result<Vec<(i32, i32)>> {
        let exec_mode = self.actual_execution_mode();
        match exec_mode {
            ExecutionMode::PrepareNone => {
                self.refine_not_prepare_build(probe, index_query_results, tg::IndexType::Unindexed)
            }
            ExecutionMode::PrepareBuild => self.refine_prepare_build(probe, index_query_results),
            ExecutionMode::PrepareProbe => {
                self.refine_not_prepare_build(probe, index_query_results, self.index_type)
            }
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
        Ok(Some(Box::new(TgPreparedProbe::try_new(self, probe)?)))
    }

    fn estimate_max_memory_usage(&self, build_stats: &GeoStatistics) -> usize {
        // The prepared geometry array is empty when the execution mode is already known
        // and is not PrepareBuild. When Speculative mode may select PrepareBuild for other
        // statistics, the index may combine this build partition with others and select it
        // from their combined statistics, so the estimate is kept.
        if self.prepared_geoms.is_empty() && !self.may_select_prepare_build {
            return 0;
        }

        self.prepared_sizes.estimate(build_stats)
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

trait TgPredicateEvaluator: Send + Sync {
    fn evaluate(&self, build: &tg::Geom, probe: &tg::Geom, distance: Option<f64>) -> Result<bool>;
}

struct TgPredicateEvaluatorImpl<Op: BinaryPredicate + Send + Sync> {
    _marker: PhantomData<Op>,
}

impl<Op: BinaryPredicate + Send + Sync> TgPredicateEvaluatorImpl<Op> {
    pub fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<Op: BinaryPredicate + Send + Sync> TgPredicateEvaluator for TgPredicateEvaluatorImpl<Op> {
    fn evaluate(&self, build: &tg::Geom, probe: &tg::Geom, _distance: Option<f64>) -> Result<bool> {
        Ok(Op::evaluate(build, probe)?)
    }
}

fn create_evaluator(predicate: &SpatialPredicate) -> Result<Box<dyn TgPredicateEvaluator>> {
    let evaluator: Box<dyn TgPredicateEvaluator> = match predicate {
        SpatialPredicate::Distance(_) => {
            return sedona_internal_err!("Distance predicate is not supported for TG");
        }
        SpatialPredicate::KNearestNeighbors(_) => {
            return sedona_internal_err!("KNN predicate is not supported for TG");
        }
        SpatialPredicate::Relation(predicate) => match predicate.relation_type {
            SpatialRelationType::Intersects => {
                Box::new(TgPredicateEvaluatorImpl::<tg::Intersects>::new())
            }
            SpatialRelationType::Contains => {
                Box::new(TgPredicateEvaluatorImpl::<tg::Contains>::new())
            }
            SpatialRelationType::Within => Box::new(TgPredicateEvaluatorImpl::<tg::Within>::new()),
            SpatialRelationType::Covers => Box::new(TgPredicateEvaluatorImpl::<tg::Covers>::new()),
            SpatialRelationType::CoveredBy => {
                Box::new(TgPredicateEvaluatorImpl::<tg::CoveredBy>::new())
            }
            SpatialRelationType::Touches => {
                Box::new(TgPredicateEvaluatorImpl::<tg::Touches>::new())
            }
            SpatialRelationType::Equals => Box::new(TgPredicateEvaluatorImpl::<tg::Equals>::new()),
            _ => return sedona_internal_err!("Unsupported spatial relation type for TG"),
        },
    };
    Ok(evaluator)
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn test_tg_refiner_distance_predicate_unsupported() {
        let predicate = create_distance_predicate();
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        // Distance predicate should fail for TG
        let result = TgRefiner::try_new(&predicate, options, 100, build_stats);
        assert!(result.is_err());
    }

    #[test]
    fn test_tg_refiner_intersects_predicate_needs_stats() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 8000); // 80 points per geometry (complex)
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();

        // Intersects predicate should need probe stats to determine execution mode
        assert!(refiner.need_more_probe_stats());

        // Before probe stats, should return default mode
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareProbe);
    }

    #[test]
    fn test_tg_refiner_intersects_simple_build_immediate_selection() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 1000); // 10 points per geometry (simple)
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();

        // Build geometries of 32 points or fewer on average are not prepared whatever the probe
        // side, so Intersects should immediately select PrepareProbe
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareProbe);
        assert!(!refiner.need_more_probe_stats());
        assert!(refiner.prepared_geoms.is_empty());
    }

    #[test]
    fn test_tg_refiner_contains_predicate_immediate_selection() {
        let predicate = create_relation_predicate(SpatialRelationType::Contains);
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = TgRefiner::try_new(&predicate, options.clone(), 100, build_stats).unwrap();

        // Contains predicate should immediately select PrepareNone, since build side is not complex enough
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareNone);
        assert!(!refiner.need_more_probe_stats());

        let build_stats = create_geo_stats(100, 8000);
        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();

        // Contains predicate should immediately select PrepareBuild, since build side is complex enough
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareBuild);
        assert!(!refiner.need_more_probe_stats());
    }

    #[test]
    fn test_tg_refiner_covers_predicate_immediate_selection() {
        let predicate = create_relation_predicate(SpatialRelationType::Covers);
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = TgRefiner::try_new(&predicate, options.clone(), 100, build_stats).unwrap();

        // Covers predicate should immediately select PrepareNone, since build side is not complex enough
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareNone);
        assert!(!refiner.need_more_probe_stats());

        let build_stats = create_geo_stats(100, 8000);
        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();

        // Covers predicate should immediately select PrepareBuild, since build side is complex enough
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareBuild);
        assert!(!refiner.need_more_probe_stats());
    }

    #[test]
    fn test_tg_refiner_within_predicate_immediate_selection() {
        let predicate = create_relation_predicate(SpatialRelationType::Within);
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();

        // Within predicate should immediately select PrepareProbe
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareProbe);
        assert!(!refiner.need_more_probe_stats());
    }

    #[test]
    fn test_tg_refiner_covered_by_predicate_immediate_selection() {
        let predicate = create_relation_predicate(SpatialRelationType::CoveredBy);
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();

        // CoveredBy predicate should immediately select PrepareProbe
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareProbe);
        assert!(!refiner.need_more_probe_stats());
    }

    #[test]
    fn test_tg_refiner_intersects_with_simple_geometries() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 1000); // 10 points per geometry (simple)
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();

        // Merge probe stats with simple geometries (20 points per geometry)
        let probe_stats = create_geo_stats(50, 1000); // 20 points per geometry
        refiner.merge_probe_stats(probe_stats);

        // With simple geometries (max 20 points per geometry < 32 threshold), should select PrepareProbe
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareProbe);
    }

    #[test]
    fn test_tg_refiner_intersects_with_complex_geometries_prefer_build() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 8000); // 80 points per geometry (complex)
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(50), // Use smaller threshold for testing
            ..Default::default()
        };

        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();

        // Merge probe stats with simpler geometries (30 points per geometry)
        let probe_stats = create_geo_stats(50, 1500); // 30 points per geometry
        refiner.merge_probe_stats(probe_stats);

        // Build side has more complex geometries (80 > 30), should select PrepareBuild
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareBuild);
    }

    #[test]
    fn test_tg_refiner_intersects_with_complex_geometries_prefer_probe() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 3000); // 30 points per geometry
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
            ..Default::default()
        };

        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();

        // Merge probe stats with more complex geometries (80 points per geometry)
        let probe_stats = create_geo_stats(50, 4000); // 80 points per geometry
        refiner.merge_probe_stats(probe_stats);

        // Probe side has more complex geometries (80 > 30), should select PrepareProbe
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareProbe);
    }

    #[test]
    fn test_tg_refiner_non_speculative_mode() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 1000);
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };

        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();

        // Non-speculative mode should immediately select the specified mode
        assert_eq!(refiner.actual_execution_mode(), ExecutionMode::PrepareBuild);
        assert!(!refiner.need_more_probe_stats());
    }

    #[test]
    fn test_tg_refiner_select_optimal_mode_function() {
        // Test the select_optimal_mode function directly
        let build_stats = create_geo_stats(100, 1000); // 10 points per geometry
        let probe_stats = create_geo_stats(50, 1000); // 20 points per geometry
        let selector = TgOptimalModeSelector {
            predicate: create_relation_predicate(SpatialRelationType::Intersects),
        };

        // Simple geometries (max 20 < 32 threshold) should select PrepareProbe
        let result = selector.select(&build_stats, &probe_stats);
        assert_eq!(result, ExecutionMode::PrepareProbe);

        // Complex geometries should select based on which side is more complex
        let complex_build_stats = create_geo_stats(100, 8000); // 80 points per geometry
        let simple_probe_stats = create_geo_stats(50, 1500); // 30 points per geometry

        let result = selector.select(&complex_build_stats, &simple_probe_stats);
        assert_eq!(result, ExecutionMode::PrepareBuild);

        let simple_build_stats = create_geo_stats(100, 3000); // 30 points per geometry
        let complex_probe_stats = create_geo_stats(50, 4000); // 80 points per geometry

        let result = selector.select(&simple_build_stats, &complex_probe_stats);
        assert_eq!(result, ExecutionMode::PrepareProbe);
    }

    #[test]
    fn test_tg_refiner_prepared_geom_array_sizing() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 1000);
        let num_build_geoms = 500;

        // Test PrepareBuild mode - should allocate array for all build geometries
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let refiner =
            TgRefiner::try_new(&predicate, options, num_build_geoms, build_stats.clone()).unwrap();
        assert!(refiner.prepared_geoms.len() == num_build_geoms);

        // Test PrepareProbe mode - should not allocate array for build geometries
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareProbe,
            ..Default::default()
        };
        let refiner =
            TgRefiner::try_new(&predicate, options, num_build_geoms, build_stats.clone()).unwrap();
        assert!(refiner.prepared_geoms.is_empty());

        // Test PrepareNone mode - should not allocate array for build geometries
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareNone,
            ..Default::default()
        };
        let refiner =
            TgRefiner::try_new(&predicate, options, num_build_geoms, build_stats).unwrap();
        assert!(refiner.prepared_geoms.is_empty());
    }

    // With 10 points per build geometry, Speculative mode selects PrepareProbe for Intersects,
    // PrepareNone for Contains, PrepareProbe for Within and PrepareNone for Touches up front.
    // Intersects and Contains keep their estimate: their mode depends on the build statistics,
    // which may change when build partitions are combined.
    #[rstest::rstest]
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
    fn test_tg_refiner_estimate_follows_execution_mode(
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
        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats.clone()).unwrap();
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
    // points (51 on average).
    #[rstest::rstest]
    fn test_tg_refiner_estimates_cover_combined_build_partitions(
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
            TgRefiner::try_new(&predicate, options.clone(), 100, stats.clone())
                .unwrap()
                .estimate_max_memory_usage(stats)
        };
        let combined_refiner =
            TgRefiner::try_new(&predicate, options.clone(), 200, combined.clone()).unwrap();
        assert!(!combined_refiner.prepared_geoms.is_empty());
        assert!(
            estimate(&simple) + estimate(&complex)
                >= combined_refiner.estimate_max_memory_usage(&combined)
        );
    }

    // The memory estimate relies on `may_select_prepare_build`, so it must say whether the
    // selector selects PrepareBuild for some statistics.
    #[rstest::rstest]
    fn test_tg_selector_may_select_prepare_build_matches_selection(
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

        let selector = TgOptimalModeSelector { predicate };
        assert_eq!(
            selector.may_select_prepare_build(),
            selects_prepare_build(&selector)
        );
    }

    // The build side collector counts the memory estimated for prepared build geometries only
    // when `may_select_prepare_build_for` holds for the statistics of the whole build side.
    #[rstest::rstest]
    fn test_tg_selector_may_select_prepare_build_for_matches_selection(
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

        let selector = TgOptimalModeSelector { predicate };
        assert_may_select_prepare_build_for_matches_selection(&selector);
    }

    // The index of a spatial partition whose prepared build geometries do not fit in memory
    // uses `execution_mode_without_build_preparation` instead of Speculative mode.
    #[rstest::rstest]
    fn test_tg_selector_mode_without_build_preparation_matches_selection(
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

        let selector = TgOptimalModeSelector {
            predicate: predicate.clone(),
        };
        assert_mode_without_build_preparation_matches_selection(&selector, &predicate);
    }

    // tg prepares build geometries of more than 32 points on average for `Intersects`, and of
    // at least 32 points for `Contains` and `Covers`.
    #[rstest::rstest]
    #[case(
        SpatialRelationType::Intersects,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        6,
        false
    )]
    #[case(
        SpatialRelationType::Intersects,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        32,
        false
    )]
    #[case(
        SpatialRelationType::Intersects,
        ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD),
        33,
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
    fn test_tg_refiner_may_prepare_build_geometries_follows_build_statistics(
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
        let refiner = TgRefiner::try_new(&predicate, options, 0, build_stats).unwrap();
        assert_eq!(refiner.may_prepare_build_geometries(), may_prepare);
    }

    #[test]
    fn test_tg_refiner_may_prepare_build_geometries_follows_probe_selection() {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 8000); // 80 points per geometry
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(50),
            ..Default::default()
        };
        let refiner = TgRefiner::try_new(&predicate, options, 100, build_stats).unwrap();
        assert!(refiner.may_prepare_build_geometries());

        // More complex probe geometries (100 points per geometry) select PrepareProbe
        refiner.merge_probe_stats(create_geo_stats(50, 5000));
        assert!(!refiner.may_prepare_build_geometries());
    }

    #[rstest::rstest]
    fn test_tg_refine_in_pieces_matches_one_call(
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
        let make_refiner = || -> Arc<dyn IndexQueryResultRefiner> {
            let options = SpatialJoinOptions {
                execution_mode,
                ..Default::default()
            };
            Arc::new(
                TgRefiner::try_new(&predicate, options, 50, create_geo_stats(50, 250)).unwrap(),
            )
        };
        let probe_buf = sedona_testing::create::make_wkb(probe);
        let probe = wkb::reader::read_wkb(&probe_buf).unwrap();
        let bufs = square_wkbs();
        let wkbs: Vec<_> = bufs
            .iter()
            .map(|buf| wkb::reader::read_wkb(buf).unwrap())
            .collect();
        let candidates = candidates(&wkbs, &[None]);

        let matches = assert_pieces_match_one_call(&make_refiner, &probe, &candidates).unwrap();
        if matches!(relation_type, SpatialRelationType::Intersects) {
            assert!(!matches.is_empty());
        }
    }

    #[rstest::rstest]
    fn test_tg_refine_in_pieces_unparseable_probe(
        #[values(
            ExecutionMode::PrepareNone,
            ExecutionMode::PrepareBuild,
            ExecutionMode::PrepareProbe
        )]
        execution_mode: ExecutionMode,
    ) {
        use crate::refine::test_util::*;

        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let make_refiner = || -> Arc<dyn IndexQueryResultRefiner> {
            let options = SpatialJoinOptions {
                execution_mode,
                ..Default::default()
            };
            Arc::new(
                TgRefiner::try_new(&predicate, options, 50, create_geo_stats(50, 250)).unwrap(),
            )
        };
        let probe_buf = two_point_ring_wkb();
        let probe = wkb::reader::read_wkb(&probe_buf).unwrap();
        let bufs = square_wkbs();
        let wkbs: Vec<_> = bufs
            .iter()
            .map(|buf| wkb::reader::read_wkb(buf).unwrap())
            .collect();
        let candidates = candidates(&wkbs, &[None]);

        // Whether tg accepts this probe or not, pieces must do what one call does.
        let _ = assert_pieces_match_one_call(&make_refiner, &probe, &candidates);
    }

    /// The estimate follows the class of the build geometries and tg's index type: points
    /// 3.4x their WKB size, multipoints 160 bytes plus 2.16x, lines 120 bytes plus 1.2x,
    /// polygons 2x with YStripes and 120 bytes plus 1.15x with Natural.
    #[rstest::rstest]
    #[case(TgIndexType::YStripes, GeometryTypeId::Point, [100, 0, 0], 2_100, 7_140)]
    #[case(TgIndexType::Natural, GeometryTypeId::Point, [100, 0, 0], 2_100, 7_140)]
    #[case(TgIndexType::YStripes, GeometryTypeId::MultiPoint, [100, 0, 0], 21_900, 16_000 + 47_304)]
    #[case(TgIndexType::Natural, GeometryTypeId::MultiPoint, [100, 0, 0], 21_900, 16_000 + 47_304)]
    #[case(TgIndexType::YStripes, GeometryTypeId::LineString, [0, 100, 0], 100_000, 132_000)]
    #[case(TgIndexType::Natural, GeometryTypeId::LineString, [0, 100, 0], 100_000, 132_000)]
    #[case(TgIndexType::YStripes, GeometryTypeId::Polygon, [0, 0, 100], 100_000, 200_000)]
    #[case(TgIndexType::Natural, GeometryTypeId::Polygon, [0, 0, 100], 100_000, 12_000 + 115_000)]
    fn test_tg_refiner_estimate_follows_geometry_class(
        #[case] index_type: TgIndexType,
        #[case] geometry_type: GeometryTypeId,
        #[case] counts: [i64; 3],
        #[case] wkb_bytes: i64,
        #[case] expected: usize,
    ) {
        let [puntal, lineal, polygonal] = counts;
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            tg: sedona_common::TgOptions { index_type },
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
        let refiner = TgRefiner::try_new(
            &create_relation_predicate(SpatialRelationType::Intersects),
            options,
            100,
            build_stats.clone(),
        )
        .unwrap();
        assert_eq!(refiner.estimate_max_memory_usage(&build_stats), expected);
    }
}
