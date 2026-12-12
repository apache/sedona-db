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
                    Err(_) => {
                        // TG does not support all spatial predicates. Fallback to Geo if TG fails to initialize
                        Ok(Arc::new(geo::GeoRefiner::new(
                            predicate,
                            options,
                            build_stats,
                        )))
                    }
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod test_util {
    use super::exec_mode_selector::SelectOptimalMode;
    use super::*;
    use crate::index::IndexQueryResult;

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
