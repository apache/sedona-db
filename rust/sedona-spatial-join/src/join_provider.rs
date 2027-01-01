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

use arrow_schema::SchemaRef;
use datafusion_common::Result;
use datafusion_expr::JoinType;
use sedona_common::SpatialJoinOptions;
use sedona_expr::statistics::GeoStatistics;

use crate::{
    SpatialPredicate,
    index::{
        DefaultSpatialIndexBuilder,
        spatial_index_builder::{SpatialIndexBuilder, SpatialJoinBuildMetrics},
    },
    operand_evaluator::{DefaultGeometryArrayFactory, EvaluatedGeometryArrayFactory},
    refine::DefaultIndexQueryResultRefinerFactory,
};

/// Provider for join internals
///
/// This trait provides an extension point for overriding the evaluation
/// details of a spatial join. In particular it allows plugging in a custom
/// index for accelerated joins on specific hardware (e.g., GPU) and a custom
/// bounder for specific data types (e.g., geography).
pub trait SpatialJoinProvider: std::fmt::Debug + Send + Sync {
    /// Create a new [SpatialIndexBuilder]
    fn try_new_spatial_index_builder(
        &self,
        schema: SchemaRef,
        spatial_predicate: SpatialPredicate,
        options: SpatialJoinOptions,
        join_type: JoinType,
        probe_threads_count: usize,
        metrics: SpatialJoinBuildMetrics,
    ) -> Result<Box<dyn SpatialIndexBuilder>>;

    /// Estimate the amount of memory required by the index and refiner evaluating spatial predicates
    ///
    /// The estimated memory usage should not include the memory required for holding the build side
    /// batches.
    fn estimate_extra_memory_usage(
        &self,
        geo_stats: &GeoStatistics,
        spatial_predicate: &SpatialPredicate,
        options: &SpatialJoinOptions,
    ) -> usize;

    /// Estimate [`Self::estimate_extra_memory_usage`] in two parts: the memory of the index
    /// without the build geometries that the refiner prepares, and the memory of those.
    ///
    /// The build side collector counts the second part only when
    /// [`Self::may_prepare_build_geometries`] holds for the statistics of all build
    /// partitions. By default, the whole estimate is in the first part.
    fn estimate_index_and_prepared_build_memory_usage(
        &self,
        geo_stats: &GeoStatistics,
        spatial_predicate: &SpatialPredicate,
        options: &SpatialJoinOptions,
    ) -> (usize, usize) {
        (
            self.estimate_extra_memory_usage(geo_stats, spatial_predicate, options),
            0,
        )
    }

    /// Whether the refiner may prepare build geometries for a build side with the statistics
    /// `build_stats`. Returns true by default.
    ///
    /// The refiner of an index chooses from the statistics of the build geometries it holds:
    /// those of all build partitions for one index, but those of its own spatial partition
    /// when the build side is split into several.
    fn may_prepare_build_geometries(
        &self,
        _build_stats: &GeoStatistics,
        _spatial_predicate: &SpatialPredicate,
        _options: &SpatialJoinOptions,
    ) -> bool {
        true
    }

    fn evaluated_array_factory(&self) -> Arc<dyn EvaluatedGeometryArrayFactory>;
}

/// Default implementation of the [SpatialJoinProvider]
#[derive(Debug)]
pub struct DefaultSpatialJoinProvider;

impl SpatialJoinProvider for DefaultSpatialJoinProvider {
    fn try_new_spatial_index_builder(
        &self,
        schema: SchemaRef,
        spatial_predicate: SpatialPredicate,
        options: SpatialJoinOptions,
        join_type: JoinType,
        probe_threads_count: usize,
        metrics: SpatialJoinBuildMetrics,
    ) -> Result<Box<dyn SpatialIndexBuilder>> {
        let builder = DefaultSpatialIndexBuilder::new(
            schema,
            spatial_predicate,
            options,
            join_type,
            probe_threads_count,
            metrics,
        )?;
        Ok(Box::new(builder))
    }

    fn estimate_extra_memory_usage(
        &self,
        geo_stats: &GeoStatistics,
        spatial_predicate: &SpatialPredicate,
        options: &SpatialJoinOptions,
    ) -> usize {
        DefaultSpatialIndexBuilder::estimate_extra_memory_usage(
            geo_stats,
            spatial_predicate,
            options,
            Arc::new(DefaultIndexQueryResultRefinerFactory),
        )
    }

    fn estimate_index_and_prepared_build_memory_usage(
        &self,
        geo_stats: &GeoStatistics,
        spatial_predicate: &SpatialPredicate,
        options: &SpatialJoinOptions,
    ) -> (usize, usize) {
        DefaultSpatialIndexBuilder::estimate_index_and_prepared_build_memory_usage(
            geo_stats,
            spatial_predicate,
            options,
            Arc::new(DefaultIndexQueryResultRefinerFactory),
        )
    }

    fn may_prepare_build_geometries(
        &self,
        build_stats: &GeoStatistics,
        spatial_predicate: &SpatialPredicate,
        options: &SpatialJoinOptions,
    ) -> bool {
        DefaultSpatialIndexBuilder::may_prepare_build_geometries(
            build_stats,
            spatial_predicate,
            options,
            Arc::new(DefaultIndexQueryResultRefinerFactory),
        )
    }

    fn evaluated_array_factory(&self) -> Arc<dyn EvaluatedGeometryArrayFactory> {
        Arc::new(DefaultGeometryArrayFactory)
    }
}

#[cfg(test)]
mod tests {
    use datafusion_physical_expr::expressions::Column;
    use rstest::rstest;
    use sedona_common::SpatialLibrary;

    use super::*;
    use crate::{
        refine::IndexQueryResultRefinerFactory,
        spatial_predicate::{RelationPredicate, SpatialRelationType},
    };

    fn relation_predicate(relation_type: SpatialRelationType) -> SpatialPredicate {
        SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("build_geom", 0)),
            Arc::new(Column::new("probe_geom", 0)),
            relation_type,
        ))
    }

    /// Statistics of 100 polygons of `mean_points` points on average.
    fn polygon_stats(mean_points: i64) -> GeoStatistics {
        GeoStatistics::empty()
            .with_total_geometries(100)
            .with_total_points(100 * mean_points)
            .with_polygonal_count(100)
            .with_total_size_bytes(100 * (13 + 16 * mean_points))
    }

    // The prepared build geometries are what the refiner estimates; the rest of the extra
    // memory is what the index needs when the refiner prepares nothing, as for `Touches`.
    #[rstest]
    fn default_provider_estimates_prepared_build_memory_with_the_refiner(
        #[values(SpatialLibrary::Tg, SpatialLibrary::Geos)] spatial_library: SpatialLibrary,
    ) {
        let options = SpatialJoinOptions {
            spatial_library,
            ..Default::default()
        };
        let intersects = relation_predicate(SpatialRelationType::Intersects);
        let touches = relation_predicate(SpatialRelationType::Touches);
        let stats = polygon_stats(6);
        let provider = DefaultSpatialJoinProvider;

        let (index, prepared) =
            provider.estimate_index_and_prepared_build_memory_usage(&stats, &intersects, &options);
        let refiner = DefaultIndexQueryResultRefinerFactory
            .create_refiner(&intersects, options.clone(), 100, stats.clone())
            .unwrap();
        assert!(prepared > 0);
        assert_eq!(prepared, refiner.estimate_max_memory_usage(&stats));
        assert_eq!(
            index + prepared,
            provider.estimate_extra_memory_usage(&stats, &intersects, &options)
        );
        assert_eq!(
            index,
            provider.estimate_extra_memory_usage(&stats, &touches, &options)
        );
    }

    // For `Intersects`, GEOS prepares build geometries of at least 50 points on average, tg
    // of more than 32.
    #[rstest]
    #[case(SpatialLibrary::Tg, 6, false)]
    #[case(SpatialLibrary::Tg, 40, true)]
    #[case(SpatialLibrary::Geos, 40, false)]
    #[case(SpatialLibrary::Geos, 80, true)]
    fn default_provider_may_prepare_build_geometries_follows_the_refiner(
        #[case] spatial_library: SpatialLibrary,
        #[case] mean_points: i64,
        #[case] may_prepare: bool,
    ) {
        let options = SpatialJoinOptions {
            spatial_library,
            ..Default::default()
        };
        let intersects = relation_predicate(SpatialRelationType::Intersects);
        assert_eq!(
            DefaultSpatialJoinProvider.may_prepare_build_geometries(
                &polygon_stats(mean_points),
                &intersects,
                &options
            ),
            may_prepare
        );
    }
}
