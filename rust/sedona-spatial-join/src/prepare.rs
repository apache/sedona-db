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

use std::{mem, sync::Arc};

use arrow_schema::SchemaRef;
use datafusion_common::{JoinSide, Result, not_impl_err};
use datafusion_common_runtime::JoinSet;
use datafusion_execution::{
    SendableRecordBatchStream, TaskContext,
    memory_pool::{MemoryConsumer, MemoryReservation},
};
use datafusion_expr::JoinType;
use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
use fastrand::Rng;
use sedona_common::{NumSpatialPartitionsConfig, SedonaOptions, sedona_internal_err};
use sedona_expr::statistics::GeoStatistics;
use sedona_geometry::bounding_box::BoundingBox;

use crate::index::spatial_index_builder::SpatialJoinBuildMetrics;
use crate::join_provider::SpatialJoinProvider;
use crate::{
    index::{
        BuildPartition, BuildSideBatchesCollector, CollectBuildSideMetrics,
        build_side_collector::counts_prepared_build_memory,
        memory_plan::{MemoryPlan, PartitionMemorySummary, compute_memory_plan},
        partitioned_index_provider::PartitionedIndexProvider,
    },
    partitioning::{
        PartitionedSide, SpatialPartition, SpatialPartitioner,
        broadcast::BroadcastPartitioner,
        flat::FlatPartitioner,
        kdb::KDBPartitioner,
        round_robin::RoundRobinPartitioner,
        rtree::RTreePartitioner,
        stream_repartitioner::{SpilledPartition, SpilledPartitions, StreamRepartitioner},
    },
    probe::partitioned_stream_provider::ProbeStreamOptions,
    spatial_predicate::SpatialPredicate,
    utils::bbox_sampler::BoundingBoxSamples,
    utils::spill::SpillArtifact,
};

pub(crate) struct SpatialJoinComponents {
    pub partitioned_index_provider: Arc<PartitionedIndexProvider>,
    pub probe_stream_options: ProbeStreamOptions,
}

/// Builder for constructing `SpatialJoinComponents` from build-side streams.
///
/// Calling `build(...)` performs the full preparation flow:
/// - collect (and spill if needed) build-side batches,
/// - compute memory plan and pick single- or multi-partition mode,
/// - repartition the build side into spatial partitions in multi-partition mode,
/// - create the appropriate `PartitionedIndexProvider` for creating spatial indexes.
pub(crate) struct SpatialJoinComponentsBuilder {
    context: Arc<TaskContext>,
    build_schema: SchemaRef,
    spatial_predicate: SpatialPredicate,
    join_type: JoinType,
    probe_threads_count: usize,
    metrics: ExecutionPlanMetricsSet,
    join_provider: Arc<dyn SpatialJoinProvider>,
    seed: u64,
    sedona_options: SedonaOptions,
}

impl SpatialJoinComponentsBuilder {
    /// Create a new builder capturing the execution context and configuration
    /// required to produce `SpatialJoinComponents` from build-side streams.
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        context: Arc<TaskContext>,
        build_schema: SchemaRef,
        spatial_predicate: SpatialPredicate,
        join_type: JoinType,
        probe_threads_count: usize,
        metrics: ExecutionPlanMetricsSet,
        join_provider: Arc<dyn SpatialJoinProvider>,
        seed: u64,
    ) -> Self {
        let session_config = context.session_config();
        let sedona_options = session_config
            .options()
            .extensions
            .get::<SedonaOptions>()
            .cloned()
            .unwrap_or_default();
        Self {
            context,
            build_schema,
            spatial_predicate,
            join_type,
            probe_threads_count,
            metrics,
            join_provider,
            seed,
            sedona_options,
        }
    }

    /// Prepare and return `SpatialJoinComponents` for the given build-side
    /// streams. This drives the end-to-end preparation flow and returns a
    /// ready-to-use `SpatialJoinComponents` for the spatial join operator.
    pub async fn build(
        mut self,
        build_streams: Vec<SendableRecordBatchStream>,
    ) -> Result<SpatialJoinComponents> {
        let num_partitions = build_streams.len();
        if num_partitions == 0 {
            log::debug!("Build side has no data. Creating empty spatial index.");
            return self.create_spatial_join_components_for_empty_build_side();
        }

        let mut rng = Rng::with_seed(self.seed);
        let mut build_partitions = self
            .collect_build_partitions(build_streams, rng.u64(0..0xFFFF))
            .await?;

        // Determine the number of spatial partitions based on the memory reserved and the estimated amount of
        // memory required for loading the entire build side into a spatial index
        let memory_plan =
            compute_memory_plan(build_partitions.iter().map(PartitionMemorySummary::from))?;
        log::debug!("Computed memory plan for spatial join:\n{:#?}", memory_plan);
        let num_partitions = self.num_spatial_partitions(&memory_plan);

        // A partitioned KNN join merges each query row's nearest neighbours across the
        // spatial partitions after each partition has been joined. That merge can keep the
        // query side's unmatched rows, but not the object side's (that needs to know which
        // objects are among some query row's k nearest after the merge, #1541), nor semi,
        // anti or mark joins. Refuse those instead of returning wrong rows or panicking.
        if let (true, SpatialPredicate::KNearestNeighbors(knn)) =
            (num_partitions > 1, &self.spatial_predicate)
        {
            let supported = matches!(
                (self.join_type, knn.probe_side),
                (JoinType::Inner, _)
                    | (JoinType::Left, JoinSide::Left)
                    | (JoinType::Right, JoinSide::Right)
            );
            if !supported {
                return not_impl_err!(
                    "KNN {} joins with the query side on the {} are not supported when the \
                     object side is split into several spatial partitions ({num_partitions}), \
                     as when it does not fit in memory (apache/sedona-db#1541)",
                    self.join_type,
                    knn.probe_side
                );
            }
        }

        if num_partitions == 1 {
            log::debug!("Running single-partitioned in-memory spatial join");
            self.create_single_partitioned_spatial_join_components(build_partitions)
        } else {
            // Collect all memory reservations grown during build side collection
            let mut reservations = Vec::with_capacity(build_partitions.len());
            for partition in &mut build_partitions {
                reservations.push(partition.reservation.take());
            }

            // The refiner of each spatial partition chooses from the statistics of its own build
            // geometries whether to prepare them. If the memory plan did not count them, each
            // spatial partition reserves their memory before its index is built.
            let plan_counts_prepared_build_memory = counts_prepared_build_memory(
                self.join_provider.as_ref(),
                &self.spatial_predicate,
                &self.sedona_options.spatial_join,
                &build_partitions,
            );

            // Create the spatial partitioner for partitioning the build side. The actual number of
            // spatial partitions may be different from the requested number of partitions due to the
            // characteristics of the spatial partitioner (e.g., KDB).
            let build_partitioner = self.create_spatial_partitioner_for_build_side(
                num_partitions,
                &mut build_partitions,
                rng.u64(0..0xFFFF),
            )?;
            let num_partitions = build_partitioner.num_regular_partitions();
            log::debug!("Actual number of spatial partitions: {}", num_partitions);

            // Partition the build side into multiple spatial partitions, each partition can be fully
            // loaded into an in-memory spatial index
            let partitioned_spill_files_vec = self
                .repartition_build_side(build_partitions, build_partitioner, &memory_plan)
                .await?;

            let merged_spilled_partitions = merge_spilled_partitions(partitioned_spill_files_vec)?;
            log::debug!(
                "Build side spatial partitions:\n{}",
                merged_spilled_partitions.debug_str()
            );

            // Sanity check: Multi and None partitions must be empty. All the geometries in the build side
            // should fall into regular partitions
            for partition in [SpatialPartition::None, SpatialPartition::Multi] {
                let spilled_partition = merged_spilled_partitions.spilled_partition(partition)?;
                if !spilled_partition.spill_files().is_empty() {
                    return sedona_internal_err!(
                        "Build side spatial partitions {:?} should be empty",
                        partition
                    );
                }
            }

            // Create the probe side partitioner matching the build side partitioner
            let probe_partitioner = self.create_spatial_partitioner_for_probe_side(
                num_partitions,
                &merged_spilled_partitions,
            )?;

            self.create_multi_partitioned_spatial_join_components(
                merged_spilled_partitions,
                probe_partitioner,
                reservations,
                plan_counts_prepared_build_memory,
                &memory_plan,
            )
        }
    }

    /// Collect build-side batches from the provided streams and return a
    /// vector of `BuildPartition` entries representing the collected data.
    /// The collector may spill to disk according to the configured options.
    async fn collect_build_partitions(
        &mut self,
        build_streams: Vec<SendableRecordBatchStream>,
        seed: u64,
    ) -> Result<Vec<BuildPartition>> {
        let runtime_env = self.context.runtime_env();
        let session_config = self.context.session_config();
        let spill_compression = session_config.spill_compression();

        let num_partitions = build_streams.len();
        let mut collect_metrics_vec = Vec::with_capacity(num_partitions);
        let mut reservations = Vec::with_capacity(num_partitions);
        let memory_pool = self.context.memory_pool();
        for k in 0..num_partitions {
            let consumer = MemoryConsumer::new(format!("SpatialJoinCollectBuildSide[{k}]"))
                .with_can_spill(true);
            let reservation = consumer.register(memory_pool);
            reservations.push(reservation);
            collect_metrics_vec.push(CollectBuildSideMetrics::new(k, &self.metrics));
        }
        let collector = BuildSideBatchesCollector::new(
            self.spatial_predicate.clone(),
            self.sedona_options.spatial_join.clone(),
            Arc::clone(&runtime_env),
            spill_compression,
            self.join_provider.clone(),
        );
        let build_partitions = collector
            .collect_all(
                build_streams,
                reservations,
                collect_metrics_vec.clone(),
                self.sedona_options
                    .spatial_join
                    .concurrent_build_side_collection,
                seed,
            )
            .await?;

        Ok(build_partitions)
    }

    /// Construct a `SpatialPartitioner` (e.g. KDB) from collected samples so
    /// the build and probe sides can be partitioned spatially across
    /// `num_partitions`.
    fn create_spatial_partitioner_for_build_side(
        &self,
        num_partitions: usize,
        build_partitions: &mut Vec<BuildPartition>,
        seed: u64,
    ) -> Result<Box<dyn SpatialPartitioner>> {
        let build_partitioner: Box<dyn SpatialPartitioner> = if matches!(
            self.spatial_predicate,
            SpatialPredicate::KNearestNeighbors(_)
        ) {
            // Spatial partitioning does not work well for KNN joins, so we simply use round-robin
            // partitioning to spread the indexed data evenly to make each index fit in memory, and
            // the probe side will be broadcasted to all partitions by partitioning all of them to
            // the Multi partition.
            Box::new(RoundRobinPartitioner::new(num_partitions))
        } else {
            // Use spatial partitioners to partition the build side and the probe side, this will
            // reduce the amount of work needed for probing each partitioned index.
            // The KDB partitioner is built using the collected bounding box samples.
            let mut bbox_samples = BoundingBoxSamples::empty();
            let mut geo_stats = GeoStatistics::empty();
            let mut rng = Rng::with_seed(seed);
            for partition in build_partitions {
                let samples = mem::take(&mut partition.bbox_samples);
                bbox_samples = bbox_samples.combine(samples, &mut rng);
                geo_stats.merge(&partition.geo_statistics);
            }

            let extent = geo_stats.bbox().cloned().unwrap_or(BoundingBox::empty());
            let mut samples = bbox_samples.take_samples();
            let max_items_per_node = 1.max(samples.len() / num_partitions);
            let max_levels = num_partitions;

            log::debug!(
                "Number of samples: {}, max_items_per_node: {}, max_levels: {}",
                samples.len(),
                max_items_per_node,
                max_levels
            );
            rng.shuffle(&mut samples);
            let kdb_partitioner =
                KDBPartitioner::build(samples.into_iter(), max_items_per_node, max_levels, extent)?;
            log::debug!(
                "Built KDB spatial partitioner with {} partitions",
                num_partitions
            );
            log::debug!(
                "KDB partitioner debug info:\n{}",
                kdb_partitioner.debug_str()
            );

            Box::new(kdb_partitioner)
        };

        Ok(build_partitioner)
    }

    /// The number of partitions above which the probe side uses an RTree
    /// partitioner instead of a flat (linear-scan) partitioner.  Benchmarks
    /// show the crossover at ~36 partitions; 48 gives a comfortable margin.
    const RTREE_PARTITION_THRESHOLD: usize = 48;

    /// Construct a `SpatialPartitioner` for partitioning the probe side.
    /// Uses a flat linear-scan partitioner when the number of partitions is
    /// small, and switches to an RTree-based partitioner for larger counts.
    fn create_spatial_partitioner_for_probe_side(
        &self,
        num_partitions: usize,
        merged_spilled_partitions: &SpilledPartitions,
    ) -> Result<Box<dyn SpatialPartitioner>> {
        let probe_partitioner: Box<dyn SpatialPartitioner> = if matches!(
            self.spatial_predicate,
            SpatialPredicate::KNearestNeighbors(_)
        ) {
            Box::new(BroadcastPartitioner::new(num_partitions))
        } else {
            // Collect partition bounding boxes from the spilled partitions
            let mut partition_bounds = Vec::with_capacity(num_partitions);
            for k in 0..num_partitions {
                let partition = SpatialPartition::Regular(k as u32);
                let partition_bound = merged_spilled_partitions
                    .spilled_partition(partition)?
                    .bounding_box()
                    .cloned()
                    .unwrap_or(BoundingBox::empty());
                partition_bounds.push(partition_bound);
            }

            if num_partitions <= Self::RTREE_PARTITION_THRESHOLD {
                Box::new(FlatPartitioner::try_new(partition_bounds)?)
            } else {
                Box::new(RTreePartitioner::try_new(partition_bounds)?)
            }
        };
        Ok(probe_partitioner)
    }

    /// Repartition the collected build-side partitions using the provided
    /// `SpatialPartitioner`. Returns the spilled partitions for each spatial partition.
    async fn repartition_build_side(
        &self,
        build_partitions: Vec<BuildPartition>,
        build_partitioner: Box<dyn SpatialPartitioner>,
        memory_plan: &MemoryPlan,
    ) -> Result<Vec<SpilledPartitions>> {
        // Spawn each task for each build partition to repartition the data using the spatial partitioner for
        // the build/indexed side
        let runtime_env = self.context.runtime_env();
        let session_config = self.context.session_config();
        let target_batch_size = session_config.batch_size();
        let spill_compression = session_config.spill_compression();
        let spilled_batch_in_memory_size_threshold = self.spilled_batch_in_memory_size_threshold();
        let memory_for_intermittent_usage = self.memory_for_intermittent_usage(memory_plan);

        let mut join_set = JoinSet::new();
        let buffer_bytes_threshold = memory_for_intermittent_usage / build_partitions.len();
        for partition in build_partitions {
            let stream = partition.build_side_batch_stream;
            let metrics = &partition.metrics;
            let spill_metrics = metrics.spill_metrics();
            let runtime_env = Arc::clone(&runtime_env);
            let partitioner = build_partitioner.box_clone();
            join_set.spawn(async move {
                StreamRepartitioner::builder(
                    runtime_env,
                    partitioner,
                    PartitionedSide::BuildSide,
                    spill_metrics,
                )
                .spill_compression(spill_compression)
                .buffer_bytes_threshold(buffer_bytes_threshold)
                .target_batch_size(target_batch_size)
                .spilled_batch_in_memory_size_threshold(spilled_batch_in_memory_size_threshold)
                .build()
                .repartition_stream(stream)
                .await
            });
        }

        let results = join_set.join_all().await;
        let partitioned_spill_files_vec = results.into_iter().collect::<Result<Vec<_>>>()?;
        Ok(partitioned_spill_files_vec)
    }

    fn create_spatial_join_components_for_empty_build_side(self) -> Result<SpatialJoinComponents> {
        let session_config = self.context.session_config();
        let target_batch_size = session_config.batch_size();
        let spilled_batch_in_memory_size_threshold = self.spilled_batch_in_memory_size_threshold();

        let partitioned_index_provider = PartitionedIndexProvider::new_empty(
            self.build_schema,
            self.spatial_predicate,
            self.sedona_options.spatial_join,
            self.join_type,
            self.probe_threads_count,
            SpatialJoinBuildMetrics::new(0, &self.metrics),
            self.join_provider.clone(),
        );

        let probe_stream_options = ProbeStreamOptions {
            partitioner: None,
            target_batch_rows: target_batch_size,
            spill_compression: session_config.spill_compression(),
            buffer_bytes_threshold: 0,
            spilled_batch_in_memory_size_threshold,
        };

        Ok(SpatialJoinComponents {
            partitioned_index_provider: Arc::new(partitioned_index_provider),
            probe_stream_options,
        })
    }

    fn create_single_partitioned_spatial_join_components(
        self,
        build_partitions: Vec<BuildPartition>,
    ) -> Result<SpatialJoinComponents> {
        let session_config = self.context.session_config();
        let target_batch_size = session_config.batch_size();
        let spilled_batch_in_memory_size_threshold = self.spilled_batch_in_memory_size_threshold();
        let spill_compression = session_config.spill_compression();

        let partitioned_index_provider = PartitionedIndexProvider::new_single_partition(
            self.build_schema,
            self.spatial_predicate,
            self.sedona_options.spatial_join,
            self.join_type,
            self.probe_threads_count,
            build_partitions,
            SpatialJoinBuildMetrics::new(0, &self.metrics),
            self.join_provider.clone(),
        );

        let probe_stream_options = ProbeStreamOptions {
            partitioner: None,
            target_batch_rows: target_batch_size,
            spill_compression,
            buffer_bytes_threshold: 0,
            spilled_batch_in_memory_size_threshold,
        };

        Ok(SpatialJoinComponents {
            partitioned_index_provider: Arc::new(partitioned_index_provider),
            probe_stream_options,
        })
    }

    fn create_multi_partitioned_spatial_join_components(
        self,
        merged_spilled_partitions: SpilledPartitions,
        probe_partitioner: Box<dyn SpatialPartitioner>,
        reservations: Vec<MemoryReservation>,
        plan_counts_prepared_build_memory: bool,
        memory_plan: &MemoryPlan,
    ) -> Result<SpatialJoinComponents> {
        let session_config = self.context.session_config();
        let target_batch_size = session_config.batch_size();
        let spilled_batch_in_memory_size_threshold = self.spilled_batch_in_memory_size_threshold();
        let spill_compression = session_config.spill_compression();
        let memory_for_intermittent_usage = self.memory_for_intermittent_usage(memory_plan);

        let partitioned_index_provider = PartitionedIndexProvider::new_multi_partition(
            self.build_schema,
            self.spatial_predicate,
            self.sedona_options.spatial_join,
            self.join_type,
            self.probe_threads_count,
            merged_spilled_partitions,
            SpatialJoinBuildMetrics::new(0, &self.metrics),
            self.join_provider.clone(),
            reservations,
            plan_counts_prepared_build_memory,
        );

        let buffer_bytes_threshold = memory_for_intermittent_usage / self.probe_threads_count;
        let probe_stream_options = ProbeStreamOptions::new(
            Some(probe_partitioner),
            target_batch_size,
            spill_compression,
            buffer_bytes_threshold,
            spilled_batch_in_memory_size_threshold,
        );

        Ok(SpatialJoinComponents {
            partitioned_index_provider: Arc::new(partitioned_index_provider),
            probe_stream_options,
        })
    }

    fn num_spatial_partitions(&self, memory_plan: &MemoryPlan) -> usize {
        match self
            .sedona_options
            .spatial_join
            .debug
            .num_spatial_partitions
        {
            NumSpatialPartitionsConfig::Auto => memory_plan.num_partitions,
            NumSpatialPartitionsConfig::Fixed(n) => {
                log::debug!("Override number of spatial partitions to {}", n);
                n
            }
        }
    }

    fn spilled_batch_in_memory_size_threshold(&self) -> Option<usize> {
        if self
            .sedona_options
            .spatial_join
            .spilled_batch_in_memory_size_threshold
            == 0
        {
            None
        } else {
            Some(
                self.sedona_options
                    .spatial_join
                    .spilled_batch_in_memory_size_threshold,
            )
        }
    }

    fn memory_for_intermittent_usage(&self, memory_plan: &MemoryPlan) -> usize {
        match self
            .sedona_options
            .spatial_join
            .debug
            .memory_for_intermittent_usage
        {
            Some(value) => {
                log::debug!("Override memory for intermittent usage to {}", value);
                value
            }
            None => memory_plan.memory_for_intermittent_usage,
        }
    }
}

/// Aggregate the spill files and bounds of each spatial partition collected from all build partitions
fn merge_spilled_partitions(
    spilled_partitions_vec: Vec<SpilledPartitions>,
) -> Result<SpilledPartitions> {
    let Some(first) = spilled_partitions_vec.first() else {
        return sedona_internal_err!("spilled_partitions_vec cannot be empty");
    };

    let slots = first.slots();
    let total_slots = slots.total_slots();
    let mut merged_spill_files: Vec<Vec<SpillArtifact>> =
        (0..total_slots).map(|_| Vec::new()).collect();
    let mut partition_geo_stats: Vec<GeoStatistics> =
        (0..total_slots).map(|_| GeoStatistics::empty()).collect();
    let mut partition_num_rows: Vec<usize> = (0..total_slots).map(|_| 0).collect();

    for spilled_partitions in spilled_partitions_vec {
        let partitions = spilled_partitions.into_spilled_partitions()?;
        for (slot_idx, partition) in partitions.into_iter().enumerate() {
            let (spill_files, geo_stats, num_rows) = partition.into_inner();
            partition_geo_stats[slot_idx].merge(&geo_stats);
            merged_spill_files[slot_idx].extend(spill_files);
            partition_num_rows[slot_idx] += num_rows;
        }
    }

    let merged_partitions = merged_spill_files
        .into_iter()
        .zip(partition_geo_stats)
        .zip(partition_num_rows)
        .map(|((spill_files, geo_stats), num_rows)| {
            SpilledPartition::new(spill_files, geo_stats, num_rows)
        })
        .collect();

    Ok(SpilledPartitions::new(slots, merged_partitions))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partitioning::partition_slots::PartitionSlots;
    use crate::utils::spill::RecordBatchSpillWriter;
    use arrow_schema::Schema;
    use datafusion::config::SpillCompression;
    use datafusion_execution::runtime_env::RuntimeEnv;
    use datafusion_physical_plan::metrics::SpillMetrics;
    use sedona_geometry::interval::IntervalTrait;

    use crate::join_provider::DefaultSpatialJoinProvider;
    use crate::spatial_predicate::{RelationPredicate, SpatialRelationType};
    use arrow_array::{BinaryArray, Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field};
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion_execution::{config::SessionConfig, runtime_env::RuntimeEnvBuilder};
    use datafusion_physical_expr::expressions::Column;
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use rstest::rstest;
    use sedona_common::{
        ExecutionMode, SpatialJoinDebugOptions, SpatialJoinOptions, SpatialLibrary,
    };
    use sedona_geometry::wkb_factory::wkb_polygon;
    use sedona_schema::datatypes::WKB_GEOMETRY;

    /// A stream of `count` polygons whose rings have `points` points, from (`x` 0) on, in a
    /// `geom` column.
    fn polygon_stream(x: f64, count: usize, points: usize) -> Result<SendableRecordBatchStream> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            WKB_GEOMETRY.to_storage_field("geom", true)?,
        ]));
        let vertices = points - 1;
        let wkbs: Vec<Vec<u8>> = (0..count)
            .map(|k| {
                let ring: Vec<(f64, f64)> = (0..points)
                    .map(|i| {
                        let angle = std::f64::consts::TAU * (i % vertices) as f64 / vertices as f64;
                        (x + 3.0 * k as f64 + angle.cos(), angle.sin())
                    })
                    .collect();
                wkb_polygon(ring.into_iter()).unwrap()
            })
            .collect();
        let ids = Int32Array::from_iter_values(0..count as i32);
        let geoms = BinaryArray::from_iter_values(wkbs);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(geoms)])?;
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter([Ok(batch)]),
        )))
    }

    // The refiner of each spatial partition chooses from the statistics of its own build
    // geometries whether to prepare them. GEOS prepares them from 50 points per geometry on
    // average for `Contains`: 20 polygons of 6 points and 20 of 71 (38.5 on average) are not
    // counted in the memory plan, but the spatial partitions of those of 71 points prepare
    // them and reserve their memory for their index; 20 of 71 and 20 of 71 are counted in the
    // plan, and the spatial partitions prepare them without reserving more; for 20 of 6 and
    // 20 of 6, no spatial partition prepares them.
    #[rstest]
    #[case([(20, 6), (20, 71)], false, true)]
    #[case([(20, 71), (20, 71)], true, true)]
    #[case([(20, 6), (20, 6)], false, false)]
    #[tokio::test]
    async fn spatial_partitions_reserve_prepared_build_memory_not_counted_in_the_memory_plan(
        #[case] build_side: [(usize, usize); 2],
        #[case] counted_in_plan: bool,
        #[case] any_prepares: bool,
    ) -> Result<()> {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 30));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .build()?;
        let sedona_options = SedonaOptions {
            spatial_join: SpatialJoinOptions {
                spatial_library: SpatialLibrary::Geos,
                debug: SpatialJoinDebugOptions {
                    num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(2),
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };
        let context = Arc::new(
            TaskContext::default()
                .with_session_config(SessionConfig::new().with_option_extension(sedona_options))
                .with_runtime(Arc::new(runtime)),
        );
        let geom: Arc<dyn datafusion_physical_expr::PhysicalExpr> =
            Arc::new(Column::new("geom", 1));
        let predicate = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::clone(&geom),
            geom,
            SpatialRelationType::Contains,
        ));
        // The two build streams lie apart, so that no spatial partition holds polygons of both
        let mut build_streams = Vec::new();
        let mut schema = None;
        for (k, (count, points)) in build_side.into_iter().enumerate() {
            let stream = polygon_stream(1_000.0 * k as f64, count, points)?;
            schema = Some(stream.schema());
            build_streams.push(stream);
        }
        let components = SpatialJoinComponentsBuilder::new(
            context,
            schema.unwrap(),
            predicate,
            JoinType::Inner,
            1,
            ExecutionPlanMetricsSet::new(),
            Arc::new(DefaultSpatialJoinProvider),
            7,
        )
        .build(build_streams)
        .await?;

        let provider = components.partitioned_index_provider;
        assert!(provider.num_regular_partitions() > 1);
        let mut preparing = 0;
        for k in 0..provider.num_regular_partitions() as u32 {
            let before = pool.reserved();
            let index = provider
                .build_or_wait_for_index(k)
                .await
                .expect("partition exists")?;
            let prepares = index.get_actual_execution_mode() == ExecutionMode::PrepareBuild;
            assert_eq!(pool.reserved() > before, prepares && !counted_in_plan);
            preparing += usize::from(prepares);
            drop(index);
            provider.dispose_index(k);
            assert_eq!(pool.reserved(), before);
        }
        assert_eq!(preparing > 0, any_prepares);
        Ok(())
    }

    fn sample_geo_stats(bbox: (f64, f64, f64, f64), total_geometries: i64) -> GeoStatistics {
        GeoStatistics::empty()
            .with_bbox(Some(BoundingBox::xy((bbox.0, bbox.1), (bbox.2, bbox.3))))
            .with_total_geometries(total_geometries)
    }

    fn sample_partition(
        env: &Arc<RuntimeEnv>,
        labels: &[&str],
        bbox: (f64, f64, f64, f64),
        total_geometries: i64,
    ) -> Result<SpilledPartition> {
        let mut files = Vec::with_capacity(labels.len());
        for label in labels {
            files.push(
                RecordBatchSpillWriter::try_new(
                    Arc::clone(env),
                    Arc::new(Schema::empty()),
                    label,
                    SpillCompression::Uncompressed,
                    SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
                    None,
                )?
                .finish()?,
            );
        }
        Ok(SpilledPartition::new(
            files,
            sample_geo_stats(bbox, total_geometries),
            total_geometries as usize,
        ))
    }

    #[test]
    fn merge_spilled_partitions_combines_files_and_stats() -> Result<()> {
        let runtime_env = Arc::new(RuntimeEnv::default());
        let slots = PartitionSlots::new(2);

        let partitions_a = vec![
            sample_partition(&runtime_env, &["r0_a"], (0.0, 1.0, 0.0, 1.0), 10)?,
            sample_partition(&runtime_env, &["r1_a"], (10.0, 11.0, -1.0, 1.0), 5)?,
            sample_partition(&runtime_env, &["none_a"], (-5.0, -4.0, -5.0, -4.0), 2)?,
            SpilledPartition::empty(),
        ];
        let first = SpilledPartitions::new(slots, partitions_a);

        let partitions_b = vec![
            sample_partition(&runtime_env, &["r0_b1", "r0_b2"], (5.0, 6.0, 5.0, 6.0), 20)?,
            sample_partition(&runtime_env, &[], (12.0, 13.0, 2.0, 3.0), 8)?,
            SpilledPartition::empty(),
            sample_partition(&runtime_env, &["multi_b"], (50.0, 51.0, 50.0, 51.0), 1)?,
        ];
        let second = SpilledPartitions::new(slots, partitions_b);

        let merged = merge_spilled_partitions(vec![first, second])?;

        assert_eq!(merged.spill_file_count(), 6);

        let regular0 = merged.spilled_partition(SpatialPartition::Regular(0))?;
        assert_eq!(regular0.spill_files().len(), 3);
        assert_eq!(regular0.geo_statistics().total_geometries(), Some(30));
        let bbox0 = regular0.geo_statistics().bbox().unwrap();
        assert_eq!(bbox0.x().lo(), 0.0);
        assert_eq!(bbox0.x().hi(), 6.0);
        assert_eq!(bbox0.y().lo(), 0.0);
        assert_eq!(bbox0.y().hi(), 6.0);

        let regular1 = merged.spilled_partition(SpatialPartition::Regular(1))?;
        assert_eq!(regular1.spill_files().len(), 1);
        assert_eq!(regular1.geo_statistics().total_geometries(), Some(13));
        let bbox1 = regular1.geo_statistics().bbox().unwrap();
        assert_eq!(bbox1.x().lo(), 10.0);
        assert_eq!(bbox1.x().hi(), 13.0);
        assert_eq!(bbox1.y().lo(), -1.0);
        assert_eq!(bbox1.y().hi(), 3.0);

        let none_partition = merged.spilled_partition(SpatialPartition::None)?;
        assert_eq!(none_partition.spill_files().len(), 1);
        assert_eq!(none_partition.geo_statistics().total_geometries(), Some(2));

        let multi_partition = merged.spilled_partition(SpatialPartition::Multi)?;
        assert_eq!(multi_partition.spill_files().len(), 1);
        assert_eq!(multi_partition.geo_statistics().total_geometries(), Some(1));

        Ok(())
    }
}
