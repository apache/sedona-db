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

use datafusion_common::Result;
use sedona_common::{ExecutionMode, SpatialJoinOptions, SpatialLibrary};
use sedona_expr::statistics::GeoStatistics;
use wkb::reader::Wkb;

use crate::{index::IndexQueryResult, spatial_predicate::SpatialPredicate};

/// Trait for refining spatial index query results by evaluating exact geometric predicates.
///
/// This trait represents the second phase of the two-phase spatial join algorithm:
/// 1. **Filter phase**: R-tree index identifies candidate geometries based on bounding rectangles
/// 2. **Refinement phase**: This trait evaluates exact spatial predicates on candidates
///
/// The refinement phase eliminates false positives from the filter phase, ensuring that only
/// geometries that truly satisfy the spatial predicate are returned. Different spatial libraries
/// (Geo, GEOS, TG) provide their own implementations with varying performance characteristics
/// and geometric predicate support.
pub trait IndexQueryResultRefiner: Send + Sync {
    /// Refine index query results by evaluating the exact spatial predicate.
    ///
    /// Takes a probe geometry and a list of candidate build-side geometries from the R-tree
    /// index, then evaluates the configured spatial predicate (e.g., intersects, contains,
    /// within, distance) to determine which candidates are actual matches.
    ///
    /// # Arguments
    /// * `probe` - The probe geometry in WKB format to test against candidates
    /// * `index_query_results` - Candidate geometries from the R-tree filter phase, containing
    ///   WKB data, optional distance parameters, and position information
    ///
    /// # Returns
    /// * `Vec<(i32, i32)>` - Vector of (batch_index, row_index) pairs for geometries that
    ///   satisfy the spatial predicate
    ///
    /// # Performance
    /// This method may use prepared geometries or other optimizations based on the execution mode.
    /// The implementation should handle empty geometries gracefully by skipping them rather than
    /// failing.
    fn refine(
        &self,
        probe: &Wkb<'_>,
        index_query_results: &[IndexQueryResult],
    ) -> Result<Vec<(i32, i32)>>;

    /// Prepares `probe` once for refining its `num_candidates` candidates in several calls
    /// to [`PreparedProbe::refine`], so that the caller can yield to the scheduler between
    /// them without preparing the probe again.
    ///
    /// Together, the calls append exactly what one call to [`Self::refine`] with all the
    /// candidates returns, in the same order. Returns `None` if this refiner can only
    /// refine a probe's candidates in one call to [`Self::refine`], which is the default.
    fn prepare_probe<'a>(
        &'a self,
        _probe: &'a Wkb<'_>,
        _num_candidates: usize,
    ) -> Result<Option<Box<dyn PreparedProbe + 'a>>> {
        Ok(None)
    }

    /// Estimate the maximum memory usage of the refiner in bytes. Some refiner may hold prepared
    /// geometry in memory to accelerate predicate evaluations and consume non-trivial amount of
    /// memory. This method estimates the maximum memory usage based on the statistics of the build-side
    /// that will be processed. The estimation may not be accurate. The actual memory usage
    /// can be obtained from spatial join metrics (see [`crate::stream::SpatialJoinProbeMetrics`]
    /// for more details)
    ///
    /// # Arguments
    /// * `build_stats` - The statistics of build-side geometry batches that will be processed by the refiner.
    ///
    /// # Returns
    /// * `usize` - Estimated maximum memory usage in bytes
    fn estimate_max_memory_usage(&self, build_stats: &GeoStatistics) -> usize;

    /// Whether this refiner may prepare build geometries, given the build statistics it was
    /// created with and the probe statistics merged so far. The memory that
    /// [`Self::estimate_max_memory_usage`] estimates for them is needed only when this returns
    /// true, which it does by default.
    ///
    /// The build side collector asks a refiner that the factory creates from the statistics of
    /// all build partitions with `num_build_geoms` set to 0, so the answer must not depend on
    /// `num_build_geoms`.
    fn may_prepare_build_geometries(&self) -> bool {
        true
    }

    /// Get the current memory usage of the refiner in bytes.
    ///
    /// Used for updating memory usage metrics. Implementations should account for
    /// prepared geometry caches, internal data structures, and temporary computation buffers.
    ///
    /// # Returns
    /// * `usize` - Current memory usage in bytes
    fn mem_usage(&self) -> usize;

    /// Get the actual execution mode used by the refiner.
    ///
    /// # Returns
    /// * `ExecutionMode` - The actual execution mode used by the refiner
    fn actual_execution_mode(&self) -> ExecutionMode;

    /// Check if the refiner needs more probe statistics to determine the optimal execution mode.
    ///
    /// # Returns
    /// * `bool` - `true` if the refiner needs more probe statistics, `false` otherwise.
    fn need_more_probe_stats(&self) -> bool;

    /// Merge the probe statistics into the refiner.
    ///
    /// # Arguments
    /// * `stats` - The probe statistics to merge.
    fn merge_probe_stats(&self, stats: GeoStatistics);
}

/// A probe geometry prepared by [`IndexQueryResultRefiner::prepare_probe`], for refining
/// its candidates in several calls.
pub trait PreparedProbe: Send {
    /// Evaluates the spatial predicate between the prepared probe and
    /// `index_query_results`, and appends the positions of the matching candidates to
    /// `matches`, in the order of `index_query_results`.
    fn refine(
        &mut self,
        index_query_results: &[IndexQueryResult],
        matches: &mut Vec<(i32, i32)>,
    ) -> Result<()>;
}

pub trait IndexQueryResultRefinerFactory: Send + Sync + std::fmt::Debug {
    fn create_refiner(
        &self,
        predicate: &SpatialPredicate,
        options: SpatialJoinOptions,
        num_build_geoms: usize,
        build_stats: GeoStatistics,
    ) -> Result<Arc<dyn IndexQueryResultRefiner>>;
}

mod exec_mode_selector;
pub(crate) use exec_mode_selector::execution_mode_without_build_preparation;
pub mod geo;
pub mod geos;
mod prepared_size;
pub mod tg;

#[derive(Debug)]
pub(crate) struct DefaultIndexQueryResultRefinerFactory;

impl IndexQueryResultRefinerFactory for DefaultIndexQueryResultRefinerFactory {
    fn create_refiner(
        &self,
        predicate: &SpatialPredicate,
        options: SpatialJoinOptions,
        num_build_geoms: usize,
        build_stats: GeoStatistics,
    ) -> Result<Arc<dyn IndexQueryResultRefiner>> {
        match options.spatial_library {
            SpatialLibrary::Geo => Ok(Arc::new(geo::GeoRefiner::new(
                predicate,
                options,
                build_stats,
            ))),
            SpatialLibrary::Geos => Ok(Arc::new(geos::GeosRefiner::new(
                predicate,
                options,
                num_build_geoms,
                build_stats,
            ))),
            SpatialLibrary::Tg => {
                match tg::TgRefiner::try_new(
                    predicate,
                    options.clone(),
                    num_build_geoms,
                    build_stats.clone(),
                ) {
                    Ok(refiner) => Ok(Arc::new(refiner)),
                    // TG does not support all spatial predicates. Fall back to GEOS for crosses and
                    // overlaps, like ST_Crosses and ST_Overlaps. Geo may not notice that two lines
                    // share a segment if another line crosses it.
                    Err(_) if matches!(predicate, SpatialPredicate::Relation(_)) => Ok(Arc::new(
                        geos::GeosRefiner::new(predicate, options, num_build_geoms, build_stats),
                    )),
                    Err(_) => Ok(Arc::new(geo::GeoRefiner::new(
                        predicate,
                        options,
                        build_stats,
                    ))),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spatial_predicate::{RelationPredicate, SpatialRelationType};
    use datafusion_physical_expr::expressions::Column;
    use rstest::rstest;
    use sedona_testing::create::make_wkb;

    #[rstest]
    fn lines_that_share_a_crossed_segment_overlap(
        #[values(SpatialLibrary::Tg, SpatialLibrary::Geos)] spatial_library: SpatialLibrary,
        #[values((SpatialRelationType::Overlaps, true), (SpatialRelationType::Crosses, false))]
        relation: (SpatialRelationType, bool),
    ) {
        // GEOS 3.12 classifies this pair as crossing despite the shared segment.
        if ::geos::version().unwrap().starts_with("3.12.") {
            return;
        }

        let (relation_type, expected) = relation;
        let build = make_wkb("LINESTRING (0 0, 1 2, 4 3)");
        let probe = make_wkb("MULTILINESTRING ((0 0, 1 2), (0 2, 3 1))");
        let build = wkb::reader::read_wkb(&build).unwrap();
        let probe = wkb::reader::read_wkb(&probe).unwrap();

        let predicate = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("left", 0)),
            Arc::new(Column::new("right", 0)),
            relation_type,
        ));
        let options = SpatialJoinOptions {
            spatial_library,
            ..Default::default()
        };
        let refiner = DefaultIndexQueryResultRefinerFactory
            .create_refiner(&predicate, options, 1, GeoStatistics::empty())
            .unwrap();
        let candidates = [IndexQueryResult {
            wkb: &build,
            distance: None,
            geom_idx: 0,
            position: (0, 0),
        }];
        let matches = refiner.refine(&probe, &candidates).unwrap();
        assert_eq!(matches.len(), usize::from(expected));
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    use super::exec_mode_selector::SelectOptimalMode;
    use super::*;
    use crate::index::IndexQueryResult;
    use crate::spatial_predicate::{DistancePredicate, RelationPredicate, SpatialRelationType};
    use datafusion_common::{JoinSide, ScalarValue};
    use datafusion_physical_expr::PhysicalExpr;
    use datafusion_physical_expr::expressions::{Column, Literal};

    /// Helper function to create a dummy PhysicalExpr for testing
    fn create_dummy_column(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(name, index))
    }

    /// Statistics of `total_geometries` geometries with `total_points` points in total.
    pub(crate) fn create_geo_stats(total_geometries: i64, total_points: i64) -> GeoStatistics {
        GeoStatistics::empty()
            .with_total_geometries(total_geometries)
            .with_total_points(total_points)
    }

    /// Helper function to create a relation predicate
    pub(crate) fn create_relation_predicate(
        relation_type: SpatialRelationType,
    ) -> SpatialPredicate {
        SpatialPredicate::Relation(RelationPredicate::new(
            create_dummy_column("left_geom", 0),
            create_dummy_column("right_geom", 1),
            relation_type,
        ))
    }

    /// Helper function to create a distance predicate
    pub(crate) fn create_distance_predicate() -> SpatialPredicate {
        SpatialPredicate::Distance(DistancePredicate::new(
            create_dummy_column("left_geom", 0),
            create_dummy_column("right_geom", 1),
            Arc::new(Literal::new(ScalarValue::Float64(Some(100.0)))),
            JoinSide::None,
        ))
    }

    const MEAN_POINTS: [i64; 10] = [1, 10, 31, 32, 33, 49, 50, 51, 71, 1_000];

    /// Statistics of 100 geometries of `mean_points` points on average.
    fn stats_of_mean_points(mean_points: i64) -> GeoStatistics {
        GeoStatistics::empty()
            .with_total_geometries(100)
            .with_total_points(100 * mean_points)
    }

    /// Whether `selector` selects `PrepareBuild`, with or without probe statistics, for build
    /// geometries with the statistics `build_stats` and probe geometries of 1 to 1,000 points
    /// on average.
    fn selects_prepare_build_for(
        selector: &dyn SelectOptimalMode,
        build_stats: &GeoStatistics,
    ) -> bool {
        selector.select_without_probe_stats(build_stats) == Some(ExecutionMode::PrepareBuild)
            || MEAN_POINTS.iter().any(|&probe| {
                selector.select(build_stats, &stats_of_mean_points(probe))
                    == ExecutionMode::PrepareBuild
            })
    }

    /// Whether `selector` selects `PrepareBuild`, with or without probe statistics, for build
    /// and probe geometries of 1 to 1,000 points on average.
    pub(crate) fn selects_prepare_build(selector: &dyn SelectOptimalMode) -> bool {
        MEAN_POINTS
            .iter()
            .any(|&build| selects_prepare_build_for(selector, &stats_of_mean_points(build)))
    }

    /// Asserts that every mode other than `PrepareBuild` that `selector` selects for `predicate`,
    /// with or without probe statistics, for build geometries of 0 to 1,000 points on average
    /// and probe geometries of 1 to 1,000, is `execution_mode_without_build_preparation`, if
    /// `selector` may select `PrepareBuild`.
    pub(crate) fn assert_mode_without_build_preparation_matches_selection(
        selector: &dyn SelectOptimalMode,
        predicate: &SpatialPredicate,
    ) {
        if !selector.may_select_prepare_build() {
            return;
        }
        let expected = execution_mode_without_build_preparation(predicate);
        for build in std::iter::once(0).chain(MEAN_POINTS) {
            let build_stats = stats_of_mean_points(build);
            let without_probe_stats = selector.select_without_probe_stats(&build_stats);
            let with_probe_stats = MEAN_POINTS
                .iter()
                .map(|&probe| selector.select(&build_stats, &stats_of_mean_points(probe)));
            for mode in without_probe_stats.into_iter().chain(with_probe_stats) {
                if mode != ExecutionMode::PrepareBuild {
                    assert_eq!(
                        mode, expected,
                        "build geometries of {build} points on average"
                    );
                }
            }
        }
    }

    /// Asserts that `selector.may_select_prepare_build_for` holds for build geometries of 0 to
    /// 1,000 points on average exactly when `selector` selects `PrepareBuild` for them, with
    /// or without probe statistics, and probe geometries of 1 to 1,000 points on average.
    pub(crate) fn assert_may_select_prepare_build_for_matches_selection(
        selector: &dyn SelectOptimalMode,
    ) {
        for build in std::iter::once(0).chain(MEAN_POINTS) {
            let build_stats = stats_of_mean_points(build);
            assert_eq!(
                selector.may_select_prepare_build_for(&build_stats),
                selects_prepare_build_for(selector, &build_stats),
                "build geometries of {build} points on average"
            );
        }
    }

    /// WKB of 50 squares of side 2 on a grid around (0 0)–(5 5).
    pub(crate) fn square_wkbs() -> Vec<Vec<u8>> {
        (0..50)
            .map(|k| {
                let x = -1.0 + (k % 10) as f64 * 0.75;
                let y = -1.0 + (k / 10) as f64 * 1.5;
                let (x2, y2) = (x + 2.0, y + 2.0);
                sedona_testing::create::make_wkb(&format!(
                    "POLYGON (({x} {y}, {x} {y2}, {x2} {y2}, {x2} {y}, {x} {y}))"
                ))
            })
            .collect()
    }

    /// WKB of a polygon whose ring has only 2 points: well-formed WKB that a geometry
    /// library may reject.
    pub(crate) fn two_point_ring_wkb() -> Vec<u8> {
        let mut buf = vec![1u8];
        for n in [3u32, 1, 2] {
            buf.extend(n.to_le_bytes());
        }
        for v in [0.0f64, 0.0, 1.0, 1.0] {
            buf.extend(v.to_le_bytes());
        }
        buf
    }

    /// 200 candidates over `wkbs`, so that each build geometry comes back every
    /// `wkbs.len()` candidates, and pieces see the same build geometry again. Candidate `i`
    /// has the distance `distances[i % distances.len()]` and the position `(0, i)`.
    pub(crate) fn candidates<'a, 'b>(
        wkbs: &'b [Wkb<'a>],
        distances: &[Option<f64>],
    ) -> Vec<IndexQueryResult<'a, 'b>> {
        (0..200)
            .map(|i| IndexQueryResult {
                wkb: &wkbs[i % wkbs.len()],
                distance: distances[i % distances.len()],
                geom_idx: i % wkbs.len(),
                position: (0, i as i32),
            })
            .collect()
    }

    /// Refines `candidates` against `probe` with [`IndexQueryResultRefiner::prepare_probe`],
    /// in pieces of `piece_size`.
    pub(crate) fn refine_in_pieces(
        refiner: &dyn IndexQueryResultRefiner,
        probe: &Wkb<'_>,
        candidates: &[IndexQueryResult],
        piece_size: usize,
    ) -> Result<Vec<(i32, i32)>> {
        let mut prepared_probe = refiner
            .prepare_probe(probe, candidates.len())?
            .expect("the refiner should refine in pieces");
        let mut matches = Vec::new();
        for piece in candidates.chunks(piece_size) {
            prepared_probe.refine(piece, &mut matches)?;
        }
        Ok(matches)
    }

    /// Checks that refining `candidates` in pieces of several sizes gives what one call to
    /// `refine` gives: the same matches in the same order, or an error with the same
    /// message, and the same memory usage. Each run gets a fresh refiner from
    /// `make_refiner`, so that caches start empty. Returns the matches of one call.
    pub(crate) fn assert_pieces_match_one_call(
        make_refiner: &dyn Fn() -> Arc<dyn IndexQueryResultRefiner>,
        probe: &Wkb<'_>,
        candidates: &[IndexQueryResult],
    ) -> Result<Vec<(i32, i32)>> {
        let one_call_refiner = make_refiner();
        let one_call = one_call_refiner.refine(probe, candidates);
        for piece_size in [1, 7, 64, candidates.len()] {
            let refiner = make_refiner();
            let pieces = refine_in_pieces(refiner.as_ref(), probe, candidates, piece_size);
            match (&one_call, &pieces) {
                (Ok(expected), Ok(actual)) => {
                    assert_eq!(actual, expected, "pieces of {piece_size}")
                }
                (Err(expected), Err(actual)) => {
                    assert_eq!(actual.to_string(), expected.to_string())
                }
                _ => panic!("pieces of {piece_size}: {pieces:?}, one call: {one_call:?}"),
            }
            assert_eq!(
                refiner.mem_usage(),
                one_call_refiner.mem_usage(),
                "pieces of {piece_size}"
            );
        }
        one_call
    }
}

/// Shared tests of the execution mode selection and of the estimate of prepared build geometries
/// of the GEOS and tg refiners. Expected values that differ are listed per library.
#[cfg(test)]
mod tests {
    use super::exec_mode_selector::SelectOptimalMode;
    use super::test_util::*;
    use super::*;
    use crate::spatial_predicate::SpatialRelationType;
    use rstest::rstest;
    use sedona_common::{DEFAULT_SPECULATIVE_THRESHOLD, TgIndexType};
    use sedona_geometry::types::{
        GeometryTypeAndDimensions, GeometryTypeAndDimensionsSet, GeometryTypeId,
    };
    use std::iter::zip;

    const LIBRARIES: [SpatialLibrary; 2] = [SpatialLibrary::Geos, SpatialLibrary::Tg];
    const SPECULATIVE: ExecutionMode = ExecutionMode::Speculative(DEFAULT_SPECULATIVE_THRESHOLD);

    /// The refiner of `library`, GEOS or tg.
    fn refiner(
        library: SpatialLibrary,
        predicate: &SpatialPredicate,
        options: SpatialJoinOptions,
        num_build_geoms: usize,
        build_stats: GeoStatistics,
    ) -> Arc<dyn IndexQueryResultRefiner> {
        match library {
            SpatialLibrary::Geos => Arc::new(geos::GeosRefiner::new(
                predicate,
                options,
                num_build_geoms,
                build_stats,
            )),
            SpatialLibrary::Tg => Arc::new(
                tg::TgRefiner::try_new(predicate, options, num_build_geoms, build_stats).unwrap(),
            ),
            SpatialLibrary::Geo => unreachable!("these tests cover GEOS and tg"),
        }
    }

    // The memory estimate relies on `may_select_prepare_build`, so it must say whether the
    // selector selects PrepareBuild for some statistics. The build side collector counts the
    // memory estimated for prepared build geometries only when `may_select_prepare_build_for`
    // holds for the statistics of the whole build side, so it must say whether the selector
    // selects PrepareBuild for those build statistics. The index of a spatial partition
    // whose prepared build geometries do not fit in memory uses
    // `execution_mode_without_build_preparation` instead of Speculative mode, so it must be the
    // mode that the selector selects otherwise.
    #[rstest]
    fn test_selector_matches_selection(
        #[values(SpatialLibrary::Geos, SpatialLibrary::Tg)] library: SpatialLibrary,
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
        let selector: Box<dyn SelectOptimalMode> = match library {
            SpatialLibrary::Geos => {
                geos::optimal_mode_selector(&predicate, &SpatialJoinOptions::default())
            }
            SpatialLibrary::Tg => tg::optimal_mode_selector(&predicate),
            SpatialLibrary::Geo => unreachable!("these tests cover GEOS and tg"),
        };
        assert_eq!(
            selector.may_select_prepare_build(),
            selects_prepare_build(selector.as_ref())
        );
        assert_may_select_prepare_build_for_matches_selection(selector.as_ref());
        assert_mode_without_build_preparation_matches_selection(selector.as_ref(), &predicate);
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
    #[case(SpatialRelationType::Intersects, SPECULATIVE, false, true)]
    #[case(SpatialRelationType::Contains, ExecutionMode::PrepareBuild, true, true)]
    #[case(SpatialRelationType::Contains, SPECULATIVE, false, true)]
    #[case(SpatialRelationType::Within, SPECULATIVE, false, false)]
    #[case(SpatialRelationType::Touches, SPECULATIVE, false, false)]
    fn test_refiner_estimate_follows_execution_mode(
        #[case] relation_type: SpatialRelationType,
        #[case] execution_mode: ExecutionMode,
        #[case] prepares_build: bool,
        #[case] reserves_memory: bool,
        #[values(SpatialLibrary::Geos, SpatialLibrary::Tg)] library: SpatialLibrary,
    ) {
        let predicate = create_relation_predicate(relation_type);
        let options = SpatialJoinOptions {
            execution_mode,
            ..Default::default()
        };
        // 100 build geometries of 10 points and 400 WKB bytes each
        let build_stats = create_geo_stats(100, 1000).with_total_size_bytes(40_000);
        let refiner = refiner(library, &predicate, options, 100, build_stats.clone());
        // A new refiner reports only the allocation of its array of prepared build geometries
        assert_eq!(refiner.mem_usage() > 0, prepares_build);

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
    // points (51 on average, at least `geos.min_points_for_build_preparation` and tg's 32).
    #[rstest]
    fn test_refiner_estimates_cover_combined_build_partitions(
        #[values(SpatialLibrary::Geos, SpatialLibrary::Tg)] library: SpatialLibrary,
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
            refiner(library, &predicate, options.clone(), 100, stats.clone())
                .estimate_max_memory_usage(stats)
        };
        let combined_refiner = refiner(library, &predicate, options.clone(), 200, combined.clone());
        assert!(combined_refiner.mem_usage() > 0);
        assert!(
            estimate(&simple) + estimate(&complex)
                >= combined_refiner.estimate_max_memory_usage(&combined)
        );
    }

    // With the default options, GEOS may prepare build geometries of at least
    // `geos.min_points_for_build_preparation` (50) points on average for `Intersects`, `Contains`
    // and `Covers`, and tg of more than 32 points for `Intersects` and of at least 32 for
    // `Contains` and `Covers`.
    #[rstest]
    // Whether GEOS and tg may prepare build geometries
    #[case(SpatialRelationType::Intersects, SPECULATIVE, 6, [false, false])]
    #[case(SpatialRelationType::Intersects, SPECULATIVE, 32, [false, false])]
    #[case(SpatialRelationType::Intersects, SPECULATIVE, 33, [false, true])]
    #[case(SpatialRelationType::Intersects, SPECULATIVE, 80, [true, true])]
    #[case(SpatialRelationType::Contains, SPECULATIVE, 31, [false, false])]
    #[case(SpatialRelationType::Contains, SPECULATIVE, 32, [false, true])]
    #[case(SpatialRelationType::Contains, SPECULATIVE, 51, [true, true])]
    #[case(SpatialRelationType::Touches, SPECULATIVE, 80, [false, false])]
    #[case(SpatialRelationType::Intersects, ExecutionMode::PrepareBuild, 6, [true, true])]
    #[case(SpatialRelationType::Intersects, ExecutionMode::PrepareProbe, 80, [false, false])]
    fn test_refiner_may_prepare_build_geometries_follows_build_statistics(
        #[case] relation_type: SpatialRelationType,
        #[case] execution_mode: ExecutionMode,
        #[case] mean_points: i64,
        #[case] may_prepare: [bool; 2],
    ) {
        let predicate = create_relation_predicate(relation_type);
        let options = SpatialJoinOptions {
            execution_mode,
            ..Default::default()
        };
        let build_stats = create_geo_stats(100, 100 * mean_points);
        for (library, may_prepare) in zip(LIBRARIES, may_prepare) {
            let refiner = refiner(library, &predicate, options.clone(), 0, build_stats.clone());
            assert_eq!(
                refiner.may_prepare_build_geometries(),
                may_prepare,
                "{library:?}"
            );
        }
    }

    #[rstest]
    fn test_refiner_may_prepare_build_geometries_follows_probe_selection(
        #[values(SpatialLibrary::Geos, SpatialLibrary::Tg)] library: SpatialLibrary,
    ) {
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let build_stats = create_geo_stats(100, 8000); // 80 points per geometry
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::Speculative(50),
            ..Default::default()
        };
        let refiner = refiner(library, &predicate, options, 100, build_stats);
        assert!(refiner.may_prepare_build_geometries());

        // More complex probe geometries (100 points per geometry) select PrepareProbe
        refiner.merge_probe_stats(create_geo_stats(50, 5000));
        assert!(!refiner.may_prepare_build_geometries());
    }

    // The estimate follows the class of the build geometries, and tg's index type:
    // - GEOS: points 280 bytes each, multipoints 160 bytes plus 7.8x their WKB size, lines
    //   1,000 bytes plus 2.2x, polygons 1,600 bytes plus 4.3x;
    // - tg: points 3.4x their WKB size, multipoints 160 bytes plus 2.16x, lines 120 bytes plus
    //   1.2x, polygons 2x with YStripes and 120 bytes plus 1.15x with Natural.
    #[rstest]
    // The estimates of GEOS, tg with YStripes and tg with Natural
    #[case(GeometryTypeId::Point, [100, 0, 0], 2_100, [28_000, 7_140, 7_140])]
    #[case(GeometryTypeId::MultiPoint, [100, 0, 0], 21_900, [186_820, 63_304, 63_304])]
    #[case(GeometryTypeId::LineString, [0, 100, 0], 100_000, [320_000, 132_000, 132_000])]
    #[case(GeometryTypeId::Polygon, [0, 0, 100], 100_000, [590_000, 200_000, 127_000])]
    fn test_refiner_estimate_follows_geometry_class(
        #[case] geometry_type: GeometryTypeId,
        #[case] counts: [i64; 3],
        #[case] wkb_bytes: i64,
        #[case] expected: [usize; 3],
    ) {
        let [puntal, lineal, polygonal] = counts;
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
        let predicate = create_relation_predicate(SpatialRelationType::Intersects);
        let configurations = [
            (SpatialLibrary::Geos, None),
            (SpatialLibrary::Tg, Some(TgIndexType::YStripes)),
            (SpatialLibrary::Tg, Some(TgIndexType::Natural)),
        ];
        for ((library, index_type), expected) in zip(configurations, expected) {
            let mut options = SpatialJoinOptions {
                execution_mode: ExecutionMode::PrepareBuild,
                ..Default::default()
            };
            if let Some(index_type) = index_type {
                options.tg.index_type = index_type;
            }
            let refiner = refiner(library, &predicate, options, 100, build_stats.clone());
            assert_eq!(
                refiner.estimate_max_memory_usage(&build_stats),
                expected,
                "{library:?}, {index_type:?}"
            );
        }
    }
}
