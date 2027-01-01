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
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use sedona_common::ExecutionMode;
use sedona_expr::statistics::GeoStatistics;

use crate::spatial_predicate::{RelationPredicate, SpatialPredicate, SpatialRelationType};

/// The execution mode that the tg and GEOS refiners select in Speculative mode when they do not
/// prepare build geometries for `predicate`, one for which they may prepare them: PrepareProbe
/// for `Intersects`, and PrepareNone for `Contains` and `Covers`.
///
/// The index of a spatial partition whose prepared build geometries do not fit in memory uses
/// this mode instead of Speculative mode.
pub(crate) fn execution_mode_without_build_preparation(
    predicate: &SpatialPredicate,
) -> ExecutionMode {
    match predicate {
        SpatialPredicate::Relation(RelationPredicate {
            relation_type: SpatialRelationType::Intersects,
            ..
        }) => ExecutionMode::PrepareProbe,
        _ => ExecutionMode::PrepareNone,
    }
}

/// Trait for selecting the optimal execution mode based on build and probe statistics.
/// This allows for plugging in different selection strategies that can consider
/// various factors such as spatial predicate type, geometry complexity, etc.
pub(crate) trait SelectOptimalMode: Send + Sync {
    /// Select the optimal execution mode based on build and probe statistics.
    ///
    /// # Arguments
    /// * `build_stats` - Statistics from the build side geometries
    /// * `probe_stats` - Statistics from the probe side geometries
    ///
    /// # Returns
    /// * `ExecutionMode` - The optimal execution mode to use
    fn select(&self, build_stats: &GeoStatistics, probe_stats: &GeoStatistics) -> ExecutionMode;

    /// Select the optimal execution mode based on build statistics.
    ///
    /// # Arguments
    /// * `build_stats` - Statistics from the build side geometries
    ///
    /// # Returns
    /// * `Option<ExecutionMode>` - The optimal execution mode to use, or `None` if the
    ///   execution mode cannot be determined without probe statistics.
    fn select_without_probe_stats(&self, build_stats: &GeoStatistics) -> Option<ExecutionMode>;

    /// Whether `select` or `select_without_probe_stats` may return `PrepareBuild` for some
    /// statistics.
    ///
    /// The index of a spatial partition selects the execution mode again from the combined
    /// statistics of the build partitions it holds, so build geometries may be prepared even
    /// when the statistics of their own partition lead to another mode. Refiners keep their
    /// memory estimate for prepared build geometries when this returns true, and the build side
    /// collector counts it when [`Self::may_select_prepare_build_for`] holds for the statistics
    /// of all build partitions.
    fn may_select_prepare_build(&self) -> bool;

    /// Whether `select` or `select_without_probe_stats` may return `PrepareBuild` for build
    /// geometries with the statistics `build_stats` and some probe statistics.
    ///
    /// By default, this follows the mode that `select_without_probe_stats` returns for
    /// `build_stats`, if any, and is otherwise [`Self::may_select_prepare_build`].
    fn may_select_prepare_build_for(&self, build_stats: &GeoStatistics) -> bool {
        match self.select_without_probe_stats(build_stats) {
            Some(mode) => mode == ExecutionMode::PrepareBuild,
            None => self.may_select_prepare_build(),
        }
    }
}

/// Select the optimal execution mode for the refinement phase of spatial join
/// using the build-side and partial probe-side statistics.
pub(crate) struct ExecModeSelector {
    /// The build-side statistics.
    build_stats: GeoStatistics,
    /// The partial probe-side statistics.
    probe_stats: Mutex<GeoStatistics>,
    /// The minimum number of probe-side geometry to analyze before selecting the execution mode.
    min_required_count: usize,
    /// The optimal execution mode selected.
    optimal_mode: OnceLock<ExecutionMode>,
    /// The strategy for selecting the optimal execution mode.
    selector: Arc<dyn SelectOptimalMode>,
}

impl ExecModeSelector {
    pub(crate) fn new(
        build_stats: GeoStatistics,
        min_required_count: usize,
        selector: Arc<dyn SelectOptimalMode>,
    ) -> Self {
        Self {
            build_stats,
            probe_stats: Mutex::new(GeoStatistics::empty()),
            min_required_count,
            optimal_mode: OnceLock::new(),
            selector,
        }
    }

    pub(crate) fn merge_probe_stats(&self, stats: GeoStatistics) {
        let mut probe_stats = self.probe_stats.lock();
        probe_stats.merge(&stats);
        let analyzed_count = probe_stats.total_geometries().unwrap_or(0) as usize;
        if analyzed_count >= self.min_required_count {
            self.optimal_mode
                .get_or_init(|| self.select_optimal_mode(&probe_stats));
        }
    }

    pub(crate) fn optimal_mode(&self) -> Option<ExecutionMode> {
        self.optimal_mode.get().copied()
    }

    fn select_optimal_mode(&self, probe_stats: &GeoStatistics) -> ExecutionMode {
        self.selector.select(&self.build_stats, probe_stats)
    }

    /// Whether the selector may select `PrepareBuild` for the build statistics and some probe
    /// statistics.
    fn may_select_prepare_build(&self) -> bool {
        self.selector
            .may_select_prepare_build_for(&self.build_stats)
    }
}

/// Whether a refiner whose execution mode is `exec_mode`, or else is selected by
/// `exec_mode_selector`, or else is `default_exec_mode`, may prepare build geometries.
pub(crate) fn may_prepare_build(
    exec_mode: &OnceLock<ExecutionMode>,
    exec_mode_selector: &Option<ExecModeSelector>,
    default_exec_mode: ExecutionMode,
) -> bool {
    if let Some(mode) = exec_mode.get() {
        *mode == ExecutionMode::PrepareBuild
    } else if let Some(selector) = exec_mode_selector {
        match selector.optimal_mode() {
            Some(mode) => mode == ExecutionMode::PrepareBuild,
            None => {
                default_exec_mode == ExecutionMode::PrepareBuild
                    || selector.may_select_prepare_build()
            }
        }
    } else {
        default_exec_mode == ExecutionMode::PrepareBuild
    }
}

/// Get the current execution mode or update it with the optimal mode if it is not set.
/// If optimal mode is not selected yet, return the default execution mode without updating
/// the execution mode.
pub(crate) fn get_or_update_execution_mode(
    exec_mode: &OnceLock<ExecutionMode>,
    exec_mode_selector: &Option<ExecModeSelector>,
    default_exec_mode: ExecutionMode,
) -> ExecutionMode {
    if let Some(mode) = exec_mode.get() {
        *mode
    } else if let Some(selector) = exec_mode_selector {
        if let Some(mode) = selector.optimal_mode() {
            *exec_mode.get_or_init(|| mode)
        } else {
            default_exec_mode
        }
    } else {
        default_exec_mode
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockSelector;

    impl SelectOptimalMode for MockSelector {
        fn select(&self, _build: &GeoStatistics, _probe: &GeoStatistics) -> ExecutionMode {
            ExecutionMode::PrepareBuild
        }

        fn select_without_probe_stats(
            &self,
            _build_stats: &GeoStatistics,
        ) -> Option<ExecutionMode> {
            None
        }

        fn may_select_prepare_build(&self) -> bool {
            true
        }
    }

    /// Selects `PrepareBuild` only for probe geometries more complex than build geometries.
    struct ComplexProbeSelector;

    impl SelectOptimalMode for ComplexProbeSelector {
        fn select(&self, build: &GeoStatistics, probe: &GeoStatistics) -> ExecutionMode {
            let mean = |stats: &GeoStatistics| stats.mean_points_per_geometry().unwrap_or(0.0);
            if mean(probe) > mean(build) {
                ExecutionMode::PrepareBuild
            } else {
                ExecutionMode::PrepareProbe
            }
        }

        fn select_without_probe_stats(
            &self,
            _build_stats: &GeoStatistics,
        ) -> Option<ExecutionMode> {
            None
        }

        fn may_select_prepare_build(&self) -> bool {
            true
        }
    }

    /// Selects `PrepareNone` from probe statistics.
    struct PrepareNoneSelector;

    impl SelectOptimalMode for PrepareNoneSelector {
        fn select(&self, _build: &GeoStatistics, _probe: &GeoStatistics) -> ExecutionMode {
            ExecutionMode::PrepareNone
        }

        fn select_without_probe_stats(
            &self,
            _build_stats: &GeoStatistics,
        ) -> Option<ExecutionMode> {
            None
        }

        fn may_select_prepare_build(&self) -> bool {
            false
        }
    }

    fn create_stats_with_geom_count(count: i64) -> GeoStatistics {
        GeoStatistics::empty().with_total_geometries(count)
    }

    // Build geometries may be prepared in the modes that `get_or_update_execution_mode` may
    // return: the mode set, or else the mode selected, or else, until the selector selects
    // one, the default mode and any mode that the selector may select
    #[test]
    fn test_may_prepare_build_follows_execution_mode() {
        let build_stats = create_stats_with_geom_count(10).with_total_points(100);
        let selector = |selector: Arc<dyn SelectOptimalMode>, probe_points: Option<i64>| {
            let selector = ExecModeSelector::new(build_stats.clone(), 10, selector);
            if let Some(points) = probe_points {
                selector
                    .merge_probe_stats(create_stats_with_geom_count(10).with_total_points(points));
            }
            Some(selector)
        };
        let unset = OnceLock::new();
        let (build, probe) = (ExecutionMode::PrepareBuild, ExecutionMode::PrepareProbe);

        assert!(may_prepare_build(&OnceLock::from(build), &None, probe));
        assert!(!may_prepare_build(&OnceLock::from(probe), &None, build));
        assert!(may_prepare_build(&unset, &None, build));
        assert!(!may_prepare_build(&unset, &None, probe));

        let complex_probe = Arc::new(ComplexProbeSelector);
        assert!(may_prepare_build(
            &unset,
            &selector(complex_probe.clone(), None),
            probe
        ));
        assert!(may_prepare_build(
            &unset,
            &selector(complex_probe.clone(), Some(1000)),
            probe
        ));
        assert!(!may_prepare_build(
            &unset,
            &selector(complex_probe, Some(10)),
            build
        ));
        assert!(may_prepare_build(
            &unset,
            &selector(Arc::new(PrepareNoneSelector), None),
            build
        ));
        assert!(!may_prepare_build(
            &unset,
            &selector(Arc::new(PrepareNoneSelector), None),
            probe
        ));
    }

    // Without probe statistics, a selector may select PrepareBuild for some probe side
    // whenever it may select it at all
    #[test]
    fn test_may_select_prepare_build_for_without_probe_stats() {
        let build_stats = create_stats_with_geom_count(100).with_total_points(1000);
        assert!(ComplexProbeSelector.may_select_prepare_build_for(&build_stats));
    }

    #[test]
    fn test_exec_mode_selector_progression() {
        let build_stats = create_stats_with_geom_count(100);
        let selector = ExecModeSelector::new(build_stats, 50, Arc::new(MockSelector));

        // Initial state: no optimal mode is selected
        assert_eq!(selector.optimal_mode(), None);

        // Ingest first batch (20 < 50 threshold)
        let probe_stats_1 = create_stats_with_geom_count(20);
        selector.merge_probe_stats(probe_stats_1);
        assert_eq!(selector.optimal_mode(), None);

        // Ingest second batch (total: 20 + 25 = 45 < 50 threshold)
        let probe_stats_2 = create_stats_with_geom_count(25);
        selector.merge_probe_stats(probe_stats_2);
        assert_eq!(selector.optimal_mode(), None);

        // Ingest third batch (total: 45 + 10 = 55 >= 50 threshold)
        let probe_stats_3 = create_stats_with_geom_count(10);
        selector.merge_probe_stats(probe_stats_3);
        assert_eq!(selector.optimal_mode(), Some(ExecutionMode::PrepareBuild));

        // Further ingestion should not change the selected mode
        let probe_stats_4 = create_stats_with_geom_count(100);
        selector.merge_probe_stats(probe_stats_4);
        assert_eq!(selector.optimal_mode(), Some(ExecutionMode::PrepareBuild));
    }

    #[test]
    fn test_get_or_update_execution_mode_ready() {
        let exec_mode = OnceLock::new();
        exec_mode.set(ExecutionMode::PrepareProbe).unwrap();
        let selector = None;

        // Case 1: exec_mode is ready
        let result =
            get_or_update_execution_mode(&exec_mode, &selector, ExecutionMode::PrepareNone);
        assert_eq!(result, ExecutionMode::PrepareProbe);
    }

    #[test]
    fn test_get_or_update_execution_mode_neither_ready() {
        let exec_mode = OnceLock::new();
        let selector = None;

        // Case 2: exec_mode is not ready, exec_mode_selector is not ready either
        let result =
            get_or_update_execution_mode(&exec_mode, &selector, ExecutionMode::PrepareNone);
        assert_eq!(result, ExecutionMode::PrepareNone);
        // exec_mode should still be empty
        assert!(exec_mode.get().is_none());
    }

    #[test]
    fn test_get_or_update_execution_mode_selector_ready() {
        let exec_mode = OnceLock::new();
        let build_stats = create_stats_with_geom_count(100);
        let selector = ExecModeSelector::new(build_stats, 10, Arc::new(MockSelector));

        // Make selector ready by providing enough probe stats
        let probe_stats = create_stats_with_geom_count(20);
        selector.merge_probe_stats(probe_stats);

        // Case 3: exec_mode is not ready, exec_mode_selector has selected an optimal mode
        let result =
            get_or_update_execution_mode(&exec_mode, &Some(selector), ExecutionMode::PrepareNone);
        assert_eq!(result, ExecutionMode::PrepareBuild);
        // exec_mode should now be set
        assert_eq!(exec_mode.get(), Some(&ExecutionMode::PrepareBuild));
    }
}
