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

use std::{iter::zip, sync::Arc};

use datafusion::config::SpillCompression;
use datafusion_common::Result;
use datafusion_common_runtime::JoinSet;
use datafusion_execution::{
    SendableRecordBatchStream, memory_pool::MemoryReservation, runtime_env::RuntimeEnv,
};
use datafusion_physical_plan::metrics::{
    self, ExecutionPlanMetricsSet, MetricBuilder, SpillMetrics,
};
use futures::StreamExt;
use sedona_common::{SpatialJoinOptions, sedona_internal_err};
use sedona_expr::statistics::GeoStatistics;
use sedona_functions::st_analyze_agg::AnalyzeAccumulator;
use sedona_geometry::bounds::WkbGeometryBounder;
use sedona_schema::datatypes::WKB_GEOMETRY;

use crate::{
    evaluated_batch::{
        EvaluatedBatch,
        evaluated_batch_stream::{
            SendableEvaluatedBatchStream, evaluate::create_evaluated_build_stream,
            external::ExternalEvaluatedBatchStream, in_mem::InMemoryEvaluatedBatchStream,
        },
        spill::EvaluatedBatchSpillWriter,
    },
    index::memory_plan::{leveling_increments, try_grow_reservation},
    join_provider::SpatialJoinProvider,
    operand_evaluator::create_operand_evaluator,
    spatial_predicate::SpatialPredicate,
    utils::bbox_sampler::{BoundingBoxSampler, BoundingBoxSamples},
};

pub(crate) struct BuildPartition {
    pub num_rows: usize,
    pub build_side_batch_stream: SendableEvaluatedBatchStream,
    pub geo_statistics: GeoStatistics,

    /// Subset of build-side bounding boxes kept for building partitioners (e.g. KDB partitioner)
    /// when the indexed data cannot be fully loaded into memory.
    pub bbox_samples: BoundingBoxSamples,

    /// The estimated memory usage of building spatial index from all the data
    /// collected in this partition. The estimated memory used by the global
    /// spatial index will be the sum of these per-partition estimation.
    /// [`BuildSideBatchesCollector::collect`] leaves out the build geometries that
    /// the refiner prepares, which [`BuildSideBatchesCollector::collect_all`] adds
    /// if the refiner may prepare build geometries for the statistics of all partitions.
    pub estimated_spatial_index_memory_usage: usize,

    /// The estimated memory of the build geometries of this partition once prepared
    /// by the refiner.
    pub estimated_prepared_build_memory_usage: usize,

    /// Memory reservation for tracking the maximum memory usage when collecting
    /// the build side. This reservation won't be freed even when spilling is
    /// triggered. We deliberately only grow the memory reservation to probe
    /// the amount of memory available for loading spatial index into memory.
    /// The size of this reservation will be used to determine the maximum size of
    /// each spatial partition, as well as how many spatial partitions to create.
    pub reservation: MemoryReservation,

    /// Metrics collected during the build side collection phase
    pub metrics: CollectBuildSideMetrics,
}

/// Whether [`BuildSideBatchesCollector::collect_all`] counts the memory of the build geometries
/// that the refiner prepares in the estimates of `partitions`: if the refiner may prepare build
/// geometries for the statistics of all partitions combined, from which the refiner of an index
/// holding them all chooses whether to.
pub(crate) fn counts_prepared_build_memory(
    join_provider: &dyn SpatialJoinProvider,
    spatial_predicate: &SpatialPredicate,
    options: &SpatialJoinOptions,
    partitions: &[BuildPartition],
) -> bool {
    if partitions
        .iter()
        .all(|partition| partition.estimated_prepared_build_memory_usage == 0)
    {
        return false;
    }

    let mut build_stats = GeoStatistics::empty();
    for partition in partitions {
        build_stats.merge(&partition.geo_statistics);
    }
    join_provider.may_prepare_build_geometries(&build_stats, spatial_predicate, options)
}

/// Grows the reservation of each of `partitions` by its amount in `amounts`, or not at all if it
/// cannot. Returns whether each has grown.
fn grow_each_reservation(
    partitions: &[BuildPartition],
    amounts: &[usize],
    purpose: &str,
) -> Vec<bool> {
    partitions
        .iter()
        .zip(amounts)
        .map(|(partition, amount)| {
            if *amount == 0 {
                return true;
            }
            let result = try_grow_reservation(&partition.reservation, *amount);
            if let Err(e) = &result {
                log::debug!(
                    "Failed to grow reservation by {} bytes to account for {}. Current \
                    reservation: {} bytes. reason: {:?}",
                    amount,
                    purpose,
                    partition.reservation.size(),
                    e,
                );
            }
            result.is_ok()
        })
        .collect()
}

/// Grows the reservations of `partitions` by `amount` in total, raising those that hold the least
/// to a common level, or not at all. Returns whether they have grown, which they have not if
/// there are no partitions to grow by a positive amount.
fn grow_reservations_spread(partitions: &[BuildPartition], amount: usize) -> bool {
    let sizes: Vec<usize> = partitions
        .iter()
        .map(|partition| partition.reservation.size())
        .collect();
    let Some(increments) = leveling_increments(&sizes, amount) else {
        return amount == 0;
    };
    let mut grown: Vec<(&MemoryReservation, usize)> = Vec::with_capacity(partitions.len());
    for (partition, increment) in partitions.iter().zip(increments) {
        if increment == 0 {
            continue;
        }
        if try_grow_reservation(&partition.reservation, increment).is_err() {
            for (reservation, increment) in grown {
                reservation.shrink(increment);
            }
            return false;
        }
        grown.push((&partition.reservation, increment));
    }
    true
}

/// Grows the reservations of `partitions` by the memory of the prepared build geometries of each,
/// `prepared_build_mem`, and by a fifth more, as `collect` does for the index. Proceeds even when
/// the growth fails.
///
/// The memory and its margins are spread over all the reservations together, raising those that
/// hold the least to a common level, so that a pool that limits each consumer that can spill to its
/// share fits them whenever the shares of the build side do, however the build side is distributed
/// over the partitions; the memory plan counts the memory whichever reservation holds it. If a
/// reservation cannot grow by its part, those grown before it shrink back, and each partition
/// reserves its own prepared build geometries and then its own margin, or not at all if it cannot,
/// so the build side never reserves less than that way. No reservation takes part of an amount,
/// which would leave other operators no memory in a pool that has room for part of it only.
fn reserve_prepared_build_memory_of(partitions: &[BuildPartition], prepared_build_mem: &[usize]) {
    let margins: Vec<usize> = prepared_build_mem
        .iter()
        .map(|prepared| prepared / 5)
        .collect();
    let total = prepared_build_mem
        .iter()
        .chain(&margins)
        .fold(0usize, |total, amount| total.saturating_add(*amount));
    if grow_reservations_spread(partitions, total) {
        return;
    }
    // `collect` has reserved the index of every partition already, which may leave no room for
    // the margins, so the prepared build geometries of every partition are reserved before any
    // margin, which only those reserved get.
    let reserved =
        grow_each_reservation(partitions, prepared_build_mem, "prepared build geometries");
    let margins: Vec<usize> = margins
        .into_iter()
        .zip(reserved)
        .map(|(margin, reserved)| if reserved { margin } else { 0 })
        .collect();
    grow_each_reservation(
        partitions,
        &margins,
        "any underestimation of prepared build geometries",
    );
}

/// A collector for evaluating the spatial expression on build side batches and collect
/// them as asynchronous streams with additional statistics. The asynchronous streams
/// could then be fed into the spatial index builder to build an in-memory or external
/// spatial index, depending on the statistics collected by the collector.
#[derive(Clone)]
pub(crate) struct BuildSideBatchesCollector {
    spatial_predicate: SpatialPredicate,
    spatial_join_options: SpatialJoinOptions,
    runtime_env: Arc<RuntimeEnv>,
    spill_compression: SpillCompression,
    join_provider: Arc<dyn SpatialJoinProvider>,
}

#[derive(Clone)]
pub(crate) struct CollectBuildSideMetrics {
    /// Number of batches collected
    num_batches: metrics::Count,
    /// Number of rows collected
    num_rows: metrics::Count,
    /// Total in-memory size of batches collected. If the batches were spilled, this size is the
    /// in-memory size if we load all batches into memory. This does not represent the in-memory size
    /// of the resulting BuildPartition.
    total_size_bytes: metrics::Gauge,
    /// Total time taken to collect and process the build side batches. This does not include the time awaiting
    /// for batches from the input stream.
    time_taken: metrics::Time,
    /// Spill metrics of build partitions collecting phase
    spill_metrics: SpillMetrics,
}

impl CollectBuildSideMetrics {
    pub fn new(partition: usize, metrics: &ExecutionPlanMetricsSet) -> Self {
        Self {
            num_batches: MetricBuilder::new(metrics).counter("build_input_batches", partition),
            num_rows: MetricBuilder::new(metrics).counter("build_input_rows", partition),
            total_size_bytes: MetricBuilder::new(metrics)
                .gauge("build_input_total_size_bytes", partition),
            time_taken: MetricBuilder::new(metrics)
                .subset_time("build_input_collection_time", partition),
            spill_metrics: SpillMetrics::new(metrics, partition),
        }
    }

    pub fn spill_metrics(&self) -> SpillMetrics {
        self.spill_metrics.clone()
    }
}

impl BuildSideBatchesCollector {
    pub fn new(
        spatial_predicate: SpatialPredicate,
        spatial_join_options: SpatialJoinOptions,
        runtime_env: Arc<RuntimeEnv>,
        spill_compression: SpillCompression,
        join_provider: Arc<dyn SpatialJoinProvider>,
    ) -> Self {
        BuildSideBatchesCollector {
            spatial_predicate,
            spatial_join_options,
            runtime_env,
            spill_compression,
            join_provider,
        }
    }

    /// Collect build-side batches from the stream into a `BuildPartition`.
    ///
    /// This method grows the given memory reservation as if an in-memory spatial
    /// index will be built for all collected batches. If the reservation cannot
    /// be grown, batches are spilled to disk and the reservation is left at its
    /// peak value. It leaves out the build geometries that the refiner prepares,
    /// which [`Self::collect_all`] reserves once it knows whether the refiner
    /// prepares them.
    ///
    /// The reservation represents memory available for loading the spatial index.
    /// Across all partitions, the sum of their reservations forms a soft memory
    /// cap for subsequent spatial join operations. Reservations grown here are
    /// not released until the spatial join operator completes.
    async fn collect(
        &self,
        mut stream: SendableEvaluatedBatchStream,
        reservation: MemoryReservation,
        mut bbox_sampler: BoundingBoxSampler,
        metrics: CollectBuildSideMetrics,
    ) -> Result<BuildPartition> {
        let mut spill_writer_opt = None;
        let mut in_mem_batches: Vec<EvaluatedBatch> = Vec::new();
        let mut total_num_rows = 0;
        let mut total_size_bytes = 0;

        let mut analyzer = AnalyzeAccumulator::<WkbGeometryBounder>::new(WKB_GEOMETRY);

        // Reserve memory for holding bbox samples. This should be a small reservation.
        // We simply return error if the reservation cannot be fulfilled, since there's
        // too little memory for the collector and proceeding will risk overshooting the
        // memory limit.
        reservation.try_grow(bbox_sampler.estimate_maximum_memory_usage())?;

        while let Some(evaluated_batch) = stream.next().await {
            let build_side_batch = evaluated_batch?;
            let _timer = metrics.time_taken.timer();

            let geom_array = &build_side_batch.geom_array;
            for (wkb_opt, rect) in zip(geom_array.wkbs(), geom_array.rects()) {
                if let Some(wkb) = wkb_opt {
                    // We're using a geometry analyzer to get approximate statistics and
                    // the geometry analyzer can't handle wraparound intervals.
                    analyzer.update_statistics_with_bbox(
                        wkb,
                        &rect.bounding_box_no_wraparound(&(-180.0, 180.0).into()),
                    )?;
                    if !rect.is_empty() {
                        bbox_sampler.add_bbox(&rect.bounding_box());
                    }
                }
            }

            let num_rows = build_side_batch.num_rows();
            let in_mem_size = build_side_batch.in_mem_size()?;
            total_num_rows += num_rows;
            total_size_bytes += in_mem_size;

            metrics.num_batches.add(1);
            metrics.num_rows.add(num_rows);
            metrics.total_size_bytes.add(in_mem_size);

            match &mut spill_writer_opt {
                None => {
                    // Collected batches are in memory, no spilling happened for this partition before. We'll try
                    // storing this batch in memory first, and switch to writing everything to disk if we fail
                    // to grow the reservation.
                    in_mem_batches.push(build_side_batch);
                    if let Err(e) = reservation.try_grow(in_mem_size) {
                        log::debug!(
                            "Failed to grow reservation by {} bytes. Current reservation: {} bytes. \
                            num rows: {}, reason: {:?}, Spilling...",
                            in_mem_size,
                            reservation.size(),
                            num_rows,
                            e,
                        );
                        spill_writer_opt =
                            self.spill_in_mem_batches(&mut in_mem_batches, &metrics)?;
                    }
                }
                Some(spill_writer) => {
                    spill_writer.append(&build_side_batch)?;
                }
            }
        }

        let geo_statistics = analyzer.finish();
        // The refiner of an index holding all build partitions chooses whether to prepare
        // build geometries from their statistics, so `collect_all` reserves their memory
        // once those are known.
        let (index_mem, prepared_build_mem) = self
            .join_provider
            .estimate_index_and_prepared_build_memory_usage(
                &geo_statistics,
                &self.spatial_predicate,
                &self.spatial_join_options,
            );

        // Try to grow the reservation a bit more to account for any underestimation of
        // memory usage. We proceed even when the growth fails.
        let additional_reservation = index_mem + (index_mem + reservation.size()) / 5;
        if let Err(e) = reservation.try_grow(additional_reservation) {
            log::debug!(
                "Failed to grow reservation by {} bytes to account for spatial index building memory usage. \
                Current reservation: {} bytes. reason: {:?}",
                additional_reservation,
                reservation.size(),
                e,
            );
        }

        // If force spill is enabled, flush everything to disk regardless of whether the memory
        // is enough or not.
        if self.spatial_join_options.debug.force_spill && spill_writer_opt.is_none() {
            log::debug!(
                "Force spilling enabled. Spilling {} in-memory batches to disk.",
                in_mem_batches.len()
            );
            spill_writer_opt = self.spill_in_mem_batches(&mut in_mem_batches, &metrics)?;
        }

        let build_side_batch_stream: SendableEvaluatedBatchStream = match spill_writer_opt {
            Some(spill_writer) => {
                let spill_file = spill_writer.finish()?;
                if !in_mem_batches.is_empty() {
                    return sedona_internal_err!(
                        "In-memory batches should have been spilled when spill file exists"
                    );
                }
                Box::pin(ExternalEvaluatedBatchStream::try_from_spill_file(
                    spill_file,
                )?)
            }
            None => {
                let schema = stream.schema();
                Box::pin(InMemoryEvaluatedBatchStream::new(schema, in_mem_batches))
            }
        };

        let estimated_spatial_index_memory_usage = total_size_bytes + index_mem;

        Ok(BuildPartition {
            num_rows: total_num_rows,
            build_side_batch_stream,
            geo_statistics,
            bbox_samples: bbox_sampler.into_samples(),
            estimated_spatial_index_memory_usage,
            estimated_prepared_build_memory_usage: prepared_build_mem,
            reservation,
            metrics,
        })
    }

    pub async fn collect_all(
        &self,
        streams: Vec<SendableRecordBatchStream>,
        reservations: Vec<MemoryReservation>,
        metrics_vec: Vec<CollectBuildSideMetrics>,
        concurrent: bool,
        seed: u64,
    ) -> Result<Vec<BuildPartition>> {
        if streams.is_empty() {
            return Ok(vec![]);
        }

        assert_eq!(
            streams.len(),
            reservations.len(),
            "each build stream must have a reservation"
        );
        assert_eq!(
            streams.len(),
            metrics_vec.len(),
            "each build stream must have a metrics collector"
        );

        let mut partitions = if concurrent {
            self.collect_all_concurrently(streams, reservations, metrics_vec, seed)
                .await?
        } else {
            self.collect_all_sequentially(streams, reservations, metrics_vec, seed)
                .await?
        };
        self.reserve_prepared_build_memory(&mut partitions);
        Ok(partitions)
    }

    async fn collect_all_concurrently(
        &self,
        streams: Vec<SendableRecordBatchStream>,
        reservations: Vec<MemoryReservation>,
        metrics_vec: Vec<CollectBuildSideMetrics>,
        seed: u64,
    ) -> Result<Vec<BuildPartition>> {
        // Spawn task for each stream to scan all streams concurrently
        let mut join_set = JoinSet::new();
        for (partition_id, ((stream, metrics), reservation)) in streams
            .into_iter()
            .zip(metrics_vec)
            .zip(reservations)
            .enumerate()
        {
            let collector = self.clone();
            let evaluator = create_operand_evaluator(
                &self.spatial_predicate,
                self.join_provider.evaluated_array_factory(),
            );
            let bbox_sampler = BoundingBoxSampler::try_new(
                self.spatial_join_options.min_index_side_bbox_samples,
                self.spatial_join_options.max_index_side_bbox_samples,
                self.spatial_join_options
                    .target_index_side_bbox_sampling_rate,
                seed.wrapping_add(partition_id as u64),
            )?;
            join_set.spawn(async move {
                let evaluated_stream =
                    create_evaluated_build_stream(stream, evaluator, metrics.time_taken.clone());
                let result = collector
                    .collect(evaluated_stream, reservation, bbox_sampler, metrics)
                    .await;
                (partition_id, result)
            });
        }

        // Wait for all async tasks to finish. Results may be returned in arbitrary order,
        // so we need to reorder them by partition_id later.
        let results = join_set.join_all().await;

        // Reorder results according to partition ids
        let mut partitions: Vec<Option<BuildPartition>> = Vec::with_capacity(results.len());
        partitions.resize_with(results.len(), || None);
        for result in results {
            let (partition_id, partition_result) = result;
            let partition = partition_result?;
            partitions[partition_id] = Some(partition);
        }

        Ok(partitions.into_iter().map(|v| v.unwrap()).collect())
    }

    async fn collect_all_sequentially(
        &self,
        streams: Vec<SendableRecordBatchStream>,
        reservations: Vec<MemoryReservation>,
        metrics_vec: Vec<CollectBuildSideMetrics>,
        seed: u64,
    ) -> Result<Vec<BuildPartition>> {
        // Collect partitions sequentially (for JNI/embedded contexts)
        let mut results = Vec::with_capacity(streams.len());
        for (partition_id, ((stream, metrics), reservation)) in streams
            .into_iter()
            .zip(metrics_vec)
            .zip(reservations)
            .enumerate()
        {
            let evaluator = create_operand_evaluator(
                &self.spatial_predicate,
                self.join_provider.evaluated_array_factory(),
            );
            let bbox_sampler = BoundingBoxSampler::try_new(
                self.spatial_join_options.min_index_side_bbox_samples,
                self.spatial_join_options.max_index_side_bbox_samples,
                self.spatial_join_options
                    .target_index_side_bbox_sampling_rate,
                seed.wrapping_add(partition_id as u64),
            )?;

            let evaluated_stream =
                create_evaluated_build_stream(stream, evaluator, metrics.time_taken.clone());
            let result = self
                .collect(evaluated_stream, reservation, bbox_sampler, metrics)
                .await?;
            results.push(result);
        }
        Ok(results)
    }

    /// Counts the memory of the build geometries that the refiner prepares in the estimates
    /// of `partitions`, and tries to reserve it over their reservations, if the refiner may
    /// prepare build geometries for the statistics of all partitions combined, from which the
    /// refiner of an index holding them all chooses whether to.
    fn reserve_prepared_build_memory(&self, partitions: &mut [BuildPartition]) {
        if !counts_prepared_build_memory(
            self.join_provider.as_ref(),
            &self.spatial_predicate,
            &self.spatial_join_options,
            partitions,
        ) {
            log::debug!(
                "The refiner does not prepare build geometries for the statistics of the build \
                side, so the memory estimated for them is not counted"
            );
            return;
        }

        let mut prepared_build_mem = Vec::with_capacity(partitions.len());
        for partition in partitions.iter_mut() {
            let partition_prepared_build_mem = partition.estimated_prepared_build_memory_usage;
            partition.estimated_spatial_index_memory_usage = partition
                .estimated_spatial_index_memory_usage
                .saturating_add(partition_prepared_build_mem);
            prepared_build_mem.push(partition_prepared_build_mem);
        }

        reserve_prepared_build_memory_of(partitions, &prepared_build_mem);
    }

    fn spill_in_mem_batches(
        &self,
        in_mem_batches: &mut Vec<EvaluatedBatch>,
        metrics: &CollectBuildSideMetrics,
    ) -> Result<Option<EvaluatedBatchSpillWriter>> {
        if in_mem_batches.is_empty() {
            return Ok(None);
        }

        let build_side_batch = &in_mem_batches[0];

        let schema = build_side_batch.schema();
        let sedona_type = &build_side_batch.geom_array.sedona_type();
        let mut spill_writer = EvaluatedBatchSpillWriter::try_new(
            Arc::clone(&self.runtime_env),
            schema,
            sedona_type,
            "spilling build side batches",
            self.spill_compression,
            metrics.spill_metrics.clone(),
            if self
                .spatial_join_options
                .spilled_batch_in_memory_size_threshold
                == 0
            {
                None
            } else {
                Some(
                    self.spatial_join_options
                        .spilled_batch_in_memory_size_threshold,
                )
            },
        )?;

        for in_mem_batch in in_mem_batches.iter() {
            spill_writer.append(in_mem_batch)?;
        }

        in_mem_batches.clear();
        Ok(Some(spill_writer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::memory_plan::{PartitionMemorySummary, compute_memory_plan};
    use crate::join_provider::DefaultSpatialJoinProvider;
    use crate::{
        operand_evaluator::EvaluatedGeometryArray,
        spatial_predicate::{RelationPredicate, SpatialRelationType},
    };
    use arrow_array::{ArrayRef, BinaryArray, Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_execution::memory_pool::{
        FairSpillPool, GreedyMemoryPool, MemoryConsumer, MemoryPool, UnboundedMemoryPool,
    };
    use datafusion_physical_expr::expressions::Column;
    use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
    use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
    use futures::TryStreamExt;
    use rstest::rstest;
    use sedona_common::{SpatialJoinOptions, SpatialLibrary};
    use sedona_geometry::wkb_factory::wkb_point;
    use sedona_schema::datatypes::WKB_GEOMETRY;
    use sedona_testing::create::make_wkb;

    fn test_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]))
    }

    fn sample_batch(ids: &[i32], wkbs: Vec<Option<Vec<u8>>>) -> Result<EvaluatedBatch> {
        assert_eq!(ids.len(), wkbs.len());
        let id_array = Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef;
        let batch = RecordBatch::try_new(test_schema(), vec![id_array])?;
        let geom_values: Vec<Option<&[u8]>> = wkbs
            .iter()
            .map(|wkb_opt| wkb_opt.as_ref().map(|wkb| wkb.as_slice()))
            .collect();
        let geom_array: ArrayRef = Arc::new(BinaryArray::from(geom_values));
        let geom = EvaluatedGeometryArray::try_new(geom_array, &WKB_GEOMETRY)?;
        Ok(EvaluatedBatch {
            batch,
            geom_array: geom,
        })
    }

    fn build_collector() -> BuildSideBatchesCollector {
        build_collector_with(
            SpatialRelationType::Intersects,
            SpatialJoinOptions::default(),
        )
    }

    fn build_collector_with(
        relation_type: SpatialRelationType,
        options: SpatialJoinOptions,
    ) -> BuildSideBatchesCollector {
        let expr: Arc<dyn datafusion_physical_expr::PhysicalExpr> =
            Arc::new(Column::new("geom", 1));
        let predicate = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::clone(&expr),
            expr,
            relation_type,
        ));

        BuildSideBatchesCollector::new(
            predicate,
            options,
            Arc::new(RuntimeEnv::default()),
            SpillCompression::Uncompressed,
            Arc::new(DefaultSpatialJoinProvider),
        )
    }

    fn geos_options() -> SpatialJoinOptions {
        SpatialJoinOptions {
            spatial_library: SpatialLibrary::Geos,
            min_index_side_bbox_samples: 1,
            max_index_side_bbox_samples: 4,
            ..Default::default()
        }
    }

    /// WKB of a polygon around (`x` 0) whose ring has `points` points, the last closing it.
    fn polygon_wkb(x: f64, points: usize) -> Vec<u8> {
        let vertices = points - 1;
        let ring: Vec<String> = (0..points)
            .map(|i| {
                let angle = std::f64::consts::TAU * (i % vertices) as f64 / vertices as f64;
                format!("{} {}", x + angle.cos(), angle.sin())
            })
            .collect();
        make_wkb(&format!("POLYGON (({}))", ring.join(", ")))
    }

    /// A batch of 20 polygons whose rings have `points` points.
    fn polygon_batch(points: usize) -> Result<EvaluatedBatch> {
        let ids: Vec<i32> = (0..20).collect();
        let wkbs = (0..20)
            .map(|i| Some(polygon_wkb(3.0 * i as f64, points)))
            .collect();
        sample_batch(&ids, wkbs)
    }

    /// A stream of `count` polygons whose rings have `points` points, in a `geom` column.
    fn polygon_stream(count: usize, points: usize) -> Result<SendableRecordBatchStream> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            WKB_GEOMETRY.to_storage_field("geom", true)?,
        ]));
        let ids = Int32Array::from_iter_values(0..count as i32);
        let wkbs: Vec<Vec<u8>> = (0..count)
            .map(|i| polygon_wkb(3.0 * i as f64, points))
            .collect();
        let geoms = BinaryArray::from_iter_values(wkbs);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(geoms)])?;
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter([Ok(batch)]),
        )))
    }

    /// Collects with `collector`, reserving memory from `pool`, a build partition for each
    /// `(count, points)` of `partitions`, of `count` polygons whose rings have `points` points.
    async fn collect_polygons(
        collector: &BuildSideBatchesCollector,
        pool: &Arc<dyn MemoryPool>,
        partitions: &[(usize, usize)],
        concurrent: bool,
    ) -> Result<Vec<BuildPartition>> {
        let metrics_set = ExecutionPlanMetricsSet::new();
        let mut streams = Vec::new();
        let mut reservations = Vec::new();
        let mut metrics_vec = Vec::new();
        for (k, &(count, points)) in partitions.iter().enumerate() {
            streams.push(polygon_stream(count, points)?);
            reservations.push(
                MemoryConsumer::new(format!("build-side-test[{k}]"))
                    .with_can_spill(true)
                    .register(pool),
            );
            metrics_vec.push(CollectBuildSideMetrics::new(k, &metrics_set));
        }
        collector
            .collect_all(streams, reservations, metrics_vec, concurrent, 7)
            .await
    }

    fn memory_reservation(limit: usize) -> (MemoryReservation, Arc<dyn MemoryPool>) {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let consumer = MemoryConsumer::new("build-side-test").with_can_spill(true);
        let reservation = consumer.register(&pool);
        (reservation, pool)
    }

    fn build_stream(batches: Vec<EvaluatedBatch>) -> SendableEvaluatedBatchStream {
        let schema = batches
            .first()
            .map(|batch| batch.schema())
            .unwrap_or_else(test_schema);
        Box::pin(InMemoryEvaluatedBatchStream::new(schema, batches))
    }

    fn collect_ids(batches: &[EvaluatedBatch]) -> Vec<i32> {
        let mut ids = Vec::new();
        for batch in batches {
            let array = batch
                .batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            for i in 0..array.len() {
                ids.push(array.value(i));
            }
        }
        ids
    }

    #[tokio::test]
    async fn collect_keeps_batches_in_memory_when_capacity_suffices() -> Result<()> {
        let collector = build_collector();
        let (reservation, _pool) = memory_reservation(10 * 1024 * 1024);
        let sampler = BoundingBoxSampler::try_new(1, 4, 1.0, 7)?;
        let batch_a = sample_batch(
            &[0, 1],
            vec![
                Some(wkb_point((0.0, 0.0)).unwrap()),
                Some(wkb_point((1.0, 1.0)).unwrap()),
            ],
        )?;
        let batch_b = sample_batch(&[2], vec![Some(wkb_point((2.0, 2.0)).unwrap())])?;
        let stream = build_stream(vec![batch_a, batch_b]);
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = CollectBuildSideMetrics::new(0, &metrics_set);

        let partition = collector
            .collect(stream, reservation, sampler, metrics)
            .await?;
        let stream = partition.build_side_batch_stream;
        let is_external = stream.is_external();
        let batches: Vec<EvaluatedBatch> = stream.try_collect().await?;
        let metrics = &partition.metrics;
        assert!(!is_external, "Expected in-memory batches");
        assert_eq!(collect_ids(&batches), vec![0, 1, 2]);
        assert_eq!(partition.num_rows, 3);
        assert_eq!(metrics.num_batches.value(), 2);
        assert_eq!(metrics.num_rows.value(), 3);
        assert!(metrics.total_size_bytes.value() > 0);
        Ok(())
    }

    #[tokio::test]
    async fn collect_spills_when_reservation_cannot_grow() -> Result<()> {
        let collector = build_collector();
        let sampler = BoundingBoxSampler::try_new(1, 2, 1.0, 13)?;
        let bbox_mem = sampler.estimate_maximum_memory_usage();
        let (reservation, _pool) = memory_reservation(bbox_mem + 1);
        let batch_a = sample_batch(
            &[10, 11],
            vec![
                Some(wkb_point((5.0, 5.0)).unwrap()),
                Some(wkb_point((6.0, 6.0)).unwrap()),
            ],
        )?;
        let batch_b = sample_batch(&[12], vec![Some(wkb_point((7.0, 7.0)).unwrap())])?;
        let stream = build_stream(vec![batch_a, batch_b]);
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = CollectBuildSideMetrics::new(0, &metrics_set);

        let partition = collector
            .collect(stream, reservation, sampler, metrics)
            .await?;
        let stream = partition.build_side_batch_stream;
        let is_external = stream.is_external();
        let batches: Vec<EvaluatedBatch> = stream.try_collect().await?;
        let metrics = &partition.metrics;
        assert!(is_external, "Expected batches to spill to disk");
        assert_eq!(collect_ids(&batches), vec![10, 11, 12]);
        let spill_metrics = metrics.spill_metrics();
        assert!(spill_metrics.spill_file_count.value() >= 1);
        assert!(spill_metrics.spilled_rows.value() >= 1);
        Ok(())
    }

    // The refiner chooses whether to prepare build geometries from the statistics of all build
    // partitions, so `collect` reserves the memory of the index without them, which GEOS
    // estimates for polygons and `Intersects`.
    #[tokio::test]
    async fn collect_reserves_index_memory_without_prepared_build_geometries() -> Result<()> {
        let collector = build_collector_with(SpatialRelationType::Intersects, geos_options());
        let (reservation, _pool) = memory_reservation(10 * 1024 * 1024);
        let sampler = BoundingBoxSampler::try_new(1, 4, 1.0, 7)?;
        let bbox_mem = sampler.estimate_maximum_memory_usage();
        let stream = build_stream(vec![polygon_batch(6)?]);
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = CollectBuildSideMetrics::new(0, &metrics_set);

        let partition = collector
            .collect(stream, reservation, sampler, metrics)
            .await?;

        let (stats, predicate, options) = (
            &partition.geo_statistics,
            &collector.spatial_predicate,
            &collector.spatial_join_options,
        );
        let (index, prepared) = collector
            .join_provider
            .estimate_index_and_prepared_build_memory_usage(stats, predicate, options);
        let batches = partition.metrics.total_size_bytes.value();
        let collected = bbox_mem + batches;
        assert!(prepared > 0);
        assert_eq!(partition.estimated_prepared_build_memory_usage, prepared);
        assert_eq!(
            partition.estimated_spatial_index_memory_usage,
            batches + index
        );
        assert_eq!(
            partition.reservation.size(),
            collected + index + (index + collected) / 5
        );
        Ok(())
    }

    // The memory of prepared build geometries is counted, and reserved, only when the refiner
    // may prepare build geometries for the statistics of all build partitions. GEOS prepares
    // them from 50 points per geometry on average: for `Contains`, 20 polygons of 31 points
    // in one partition and 20 of 71 in another (51 on average), or 30 of 71 and 10 of 31 (61),
    // but not 20 of 31 in both, nor 10 of 71 and 30 of 31 (41); an empty partition does not
    // count; for `Intersects`, not polygons of 6 points.
    #[rstest]
    #[case(SpatialRelationType::Contains, [(20, 31), (20, 71)], true)]
    #[case(SpatialRelationType::Contains, [(30, 71), (10, 31)], true)]
    #[case(SpatialRelationType::Contains, [(0, 31), (20, 71)], true)]
    #[case(SpatialRelationType::Contains, [(20, 31), (20, 31)], false)]
    #[case(SpatialRelationType::Contains, [(10, 71), (30, 31)], false)]
    #[case(SpatialRelationType::Intersects, [(20, 6), (20, 6)], false)]
    #[case(SpatialRelationType::Intersects, [(20, 71), (20, 71)], true)]
    #[tokio::test]
    async fn collect_all_counts_prepared_build_memory_for_the_statistics_of_all_partitions(
        #[case] relation_type: SpatialRelationType,
        #[case] partitions: [(usize, usize); 2],
        #[case] counted: bool,
        #[values(false, true)] concurrent: bool,
    ) -> Result<()> {
        let options = geos_options();
        let collector = build_collector_with(relation_type, options.clone());
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(100 * 1024 * 1024));
        let bbox_mem = BoundingBoxSampler::try_new(
            options.min_index_side_bbox_samples,
            options.max_index_side_bbox_samples,
            options.target_index_side_bbox_sampling_rate,
            7,
        )?
        .estimate_maximum_memory_usage();

        let partitions = collect_polygons(&collector, &pool, &partitions, concurrent).await?;

        let mut reserved = 0;
        let mut counted_prepared = 0;
        let mut counted_margins = 0;
        for partition in &partitions {
            let (index, prepared) = collector
                .join_provider
                .estimate_index_and_prepared_build_memory_usage(
                    &partition.geo_statistics,
                    &collector.spatial_predicate,
                    &options,
                );
            let batches = partition.metrics.total_size_bytes.value();
            let collected = bbox_mem + batches;
            let counted_estimate = if counted { prepared } else { 0 };
            assert_eq!(prepared > 0, partition.num_rows > 0);
            assert_eq!(partition.estimated_prepared_build_memory_usage, prepared);
            assert_eq!(
                partition.estimated_spatial_index_memory_usage,
                batches + index + counted_estimate
            );
            reserved += collected + index + (index + collected) / 5;
            counted_prepared += counted_estimate;
            counted_margins += counted_estimate / 5;
        }
        // The prepared build geometries of every partition and their margins are reserved
        assert_eq!(
            pool.reserved(),
            reserved + counted_prepared + counted_margins
        );
        Ok(())
    }

    // `collect` reserves the index of every build partition before `collect_all` reserves
    // their prepared build geometries, so there may be no room left for the margins that one
    // reservation of both would have had. The prepared build geometries of every partition
    // are reserved before any margin, and the build side still fits in one index, whatever
    // the order and sizes of the partitions.
    #[rstest]
    #[tokio::test]
    async fn collect_all_reserves_prepared_build_memory_without_margin_when_it_does_not_fit(
        #[values([(60, 201), (2, 31)], [(2, 31), (60, 201)], [(30, 201), (30, 201)])]
        partitions: [(usize, usize); 2],
        #[values(false, true)] concurrent: bool,
    ) -> Result<()> {
        let collector = build_collector_with(SpatialRelationType::Contains, geos_options());

        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let measured = collect_polygons(&collector, &unbounded, &partitions, concurrent).await?;
        let prepared: usize = measured
            .iter()
            .map(|p| p.estimated_prepared_build_memory_usage)
            .sum();
        let margins: usize = measured
            .iter()
            .map(|p| p.estimated_prepared_build_memory_usage / 5)
            .sum();
        let index_reserved = unbounded.reserved() - (prepared + margins);
        let limit = index_reserved + prepared;

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let partitions = collect_polygons(&collector, &pool, &partitions, concurrent).await?;
        let plan = compute_memory_plan(partitions.iter().map(PartitionMemorySummary::from))?;
        assert_eq!(pool.reserved(), limit);
        assert_eq!(plan.num_partitions, 1);
        Ok(())
    }

    // The margin covers an underestimate of the prepared build geometries reserved, so a
    // partition whose prepared build geometries do not fit gets no margin either.
    #[rstest]
    #[tokio::test]
    async fn collect_all_reserves_no_margin_for_prepared_build_memory_it_cannot_reserve(
        #[values(false, true)] concurrent: bool,
    ) -> Result<()> {
        let collector = build_collector_with(SpatialRelationType::Contains, geos_options());
        let partitions = [(30, 201), (30, 201)];

        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let measured = collect_polygons(&collector, &unbounded, &partitions, concurrent).await?;
        let prepared = measured[0].estimated_prepared_build_memory_usage;
        assert_eq!(measured[1].estimated_prepared_build_memory_usage, prepared);
        let index_reserved = unbounded.reserved() - (2 * prepared + 2 * (prepared / 5));
        // Room for the prepared build geometries of one partition and both margins
        let limit = index_reserved + prepared + 2 * (prepared / 5);

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let _partitions = collect_polygons(&collector, &pool, &partitions, concurrent).await?;
        assert_eq!(pool.reserved(), index_reserved + prepared + prepared / 5);
        Ok(())
    }

    // The build side does not take part of the prepared build geometries of a partition, which
    // would leave other operators no memory in a pool that has room for part of them only.
    #[rstest]
    #[tokio::test]
    async fn collect_all_reserves_no_part_of_prepared_build_memory_that_does_not_fit(
        #[values(false, true)] concurrent: bool,
    ) -> Result<()> {
        let collector = build_collector_with(SpatialRelationType::Contains, geos_options());
        let partitions = [(30, 201), (30, 201)];

        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let measured = collect_polygons(&collector, &unbounded, &partitions, concurrent).await?;
        let prepared = measured[0].estimated_prepared_build_memory_usage;
        assert_eq!(measured[1].estimated_prepared_build_memory_usage, prepared);
        let index_reserved = unbounded.reserved() - (2 * prepared + 2 * (prepared / 5));

        let pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(index_reserved + prepared / 2));
        let _partitions = collect_polygons(&collector, &pool, &partitions, concurrent).await?;
        assert_eq!(pool.reserved(), index_reserved);
        Ok(())
    }

    // The prepared build geometries and their margin are spread over the reservations of the
    // build partitions, raising those that hold the least to a common level, so that a pool
    // that limits each consumer that can spill to its share fits them whenever the shares of
    // the build side do, even when one partition holds all the build geometries.
    #[rstest]
    #[tokio::test]
    async fn collect_all_spreads_prepared_build_memory_over_the_build_side_reservations(
        #[values(false, true)] concurrent: bool,
    ) -> Result<()> {
        let options = geos_options();
        let collector = build_collector_with(SpatialRelationType::Contains, options.clone());
        let partitions = [(20, 71), (0, 71), (0, 71), (0, 71)];
        let bbox_mem = BoundingBoxSampler::try_new(
            options.min_index_side_bbox_samples,
            options.max_index_side_bbox_samples,
            options.target_index_side_bbox_sampling_rate,
            7,
        )?
        .estimate_maximum_memory_usage();

        // What `collect` reserves for each partition, and the prepared build geometries
        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let measured = collect_polygons(&collector, &unbounded, &partitions, concurrent).await?;
        let collected: Vec<usize> = measured
            .iter()
            .map(|partition| {
                let (index, _) = collector
                    .join_provider
                    .estimate_index_and_prepared_build_memory_usage(
                        &partition.geo_statistics,
                        &collector.spatial_predicate,
                        &options,
                    );
                let collected = bbox_mem + partition.metrics.total_size_bytes.value();
                collected + index + (index + collected) / 5
            })
            .collect();
        let prepared: usize = measured
            .iter()
            .map(|partition| partition.estimated_prepared_build_memory_usage)
            .sum();
        let total = collected.iter().sum::<usize>() + prepared + prepared / 5;
        assert_eq!(unbounded.reserved(), total);

        // The share of each consumer holds what `collect` reserves for the first partition,
        // but not with the prepared build geometries, which the shares of all of them hold
        let share = collected[0].max(total.div_ceil(4));
        assert!(collected[0] + prepared > share);
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(4 * share));
        let partitions = collect_polygons(&collector, &pool, &partitions, concurrent).await?;
        let plan = compute_memory_plan(partitions.iter().map(PartitionMemorySummary::from))?;
        assert_eq!(pool.reserved(), total);
        assert_eq!(plan.num_partitions, 1);
        Ok(())
    }

    // When the shares of the build side cannot hold the prepared build geometries spread over
    // them, each partition reserves its own and their margin if its share holds them, as when
    // a partition holds most of the build side and the others fit.
    #[rstest]
    #[tokio::test]
    async fn collect_all_reserves_the_prepared_build_memory_of_each_partition_whose_share_holds_it(
        #[values(false, true)] concurrent: bool,
    ) -> Result<()> {
        let options = geos_options();
        let collector = build_collector_with(SpatialRelationType::Contains, options.clone());
        let partitions = [(40, 71), (5, 71), (5, 71), (5, 71)];
        let bbox_mem = BoundingBoxSampler::try_new(
            options.min_index_side_bbox_samples,
            options.max_index_side_bbox_samples,
            options.target_index_side_bbox_sampling_rate,
            7,
        )?
        .estimate_maximum_memory_usage();

        // What `collect` reserves for each partition, and its prepared build geometries
        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let measured = collect_polygons(&collector, &unbounded, &partitions, concurrent).await?;
        let collected: Vec<usize> = measured
            .iter()
            .map(|partition| {
                let (index, _) = collector
                    .join_provider
                    .estimate_index_and_prepared_build_memory_usage(
                        &partition.geo_statistics,
                        &collector.spatial_predicate,
                        &options,
                    );
                let collected = bbox_mem + partition.metrics.total_size_bytes.value();
                collected + index + (index + collected) / 5
            })
            .collect();
        let prepared: Vec<usize> = measured
            .iter()
            .map(|partition| partition.estimated_prepared_build_memory_usage)
            .collect();
        let total = collected.iter().sum::<usize>()
            + prepared.iter().sum::<usize>()
            + prepared.iter().map(|prepared| prepared / 5).sum::<usize>();

        // The share of each consumer holds what `collect` reserves for the first partition, and
        // the reservation of each other partition with its prepared build geometries and their
        // margin, but not the first one's, nor everything
        let share = (1..4)
            .map(|k| collected[k] + prepared[k] + prepared[k] / 5)
            .fold(collected[0], usize::max);
        assert!(collected[0] + prepared[0] > share);
        assert!(total > 4 * share);
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(4 * share));
        let _partitions = collect_polygons(&collector, &pool, &partitions, concurrent).await?;
        let expected = (1..4)
            .map(|k| collected[k] + prepared[k] + prepared[k] / 5)
            .fold(collected[0], |sum, reserved| sum + reserved);
        assert_eq!(pool.reserved(), expected);
        Ok(())
    }

    /// Build partitions without batches whose reservations from `pool` hold `sizes`. Every
    /// consumer registers before any grows, so a fair pool gives each its final share.
    fn partitions_reserving(pool: &Arc<dyn MemoryPool>, sizes: &[usize]) -> Vec<BuildPartition> {
        let metrics_set = ExecutionPlanMetricsSet::new();
        let partitions: Vec<BuildPartition> = (0..sizes.len())
            .map(|k| BuildPartition {
                num_rows: 0,
                build_side_batch_stream: build_stream(Vec::new()),
                geo_statistics: GeoStatistics::empty(),
                bbox_samples: BoundingBoxSamples::empty(),
                estimated_spatial_index_memory_usage: 0,
                estimated_prepared_build_memory_usage: 0,
                reservation: MemoryConsumer::new(format!("build-side-test[{k}]"))
                    .with_can_spill(true)
                    .register(pool),
                metrics: CollectBuildSideMetrics::new(k, &metrics_set),
            })
            .collect();
        for (partition, size) in partitions.iter().zip(sizes) {
            partition.reservation.try_grow(*size).unwrap();
        }
        partitions
    }

    // When the shares of the build side hold the prepared build geometries but not their
    // margins, the build side reserves no less than with each partition reserving its own and
    // then its margin: the prepared build geometries of a partition spread over the share of
    // another would leave no room there for the other's margin.
    #[test]
    fn reserve_prepared_build_memory_of_spreads_margins_with_prepared_build_memory() {
        // Shares of 1,000 bytes: the first partition has no room for its 50 bytes, the second
        // has room for its 700 bytes and their margin of 140.
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(2_000));
        let partitions = partitions_reserving(&pool, &[960, 150]);
        reserve_prepared_build_memory_of(&partitions, &[50, 700]);
        assert_eq!(pool.reserved(), 960 + 150 + 700 + 140);
    }

    /// WKB of a line from (`x` 0) of `points` points.
    fn line_wkb(x: f64, points: usize) -> Vec<u8> {
        let coords: Vec<String> = (0..points)
            .map(|i| format!("{} {}", x + i as f64 / points as f64, i % 2))
            .collect();
        make_wkb(&format!("LINESTRING ({})", coords.join(", ")))
    }

    /// Collects a build partition of `wkbs` with GEOS for `relation_type`, and returns the
    /// statistics of its geometries and the memory estimated for those the refiner prepares.
    async fn collect_geos(
        relation_type: SpatialRelationType,
        wkbs: Vec<Option<Vec<u8>>>,
    ) -> Result<(GeoStatistics, usize)> {
        let collector = build_collector_with(relation_type, geos_options());
        let (reservation, _pool) = memory_reservation(100 * 1024 * 1024);
        let sampler = BoundingBoxSampler::try_new(1, 4, 1.0, 7)?;
        let ids: Vec<i32> = (0..wkbs.len() as i32).collect();
        let stream = build_stream(vec![sample_batch(&ids, wkbs)?]);
        let metrics = CollectBuildSideMetrics::new(0, &ExecutionPlanMetricsSet::new());
        let partition = collector
            .collect(stream, reservation, sampler, metrics)
            .await?;
        Ok((
            partition.geo_statistics,
            partition.estimated_prepared_build_memory_usage,
        ))
    }

    // A build partition counts the empty geometries of each class and sums the WKB size of the
    // others, and does not count NULLs.
    #[tokio::test]
    async fn collect_counts_the_size_and_the_empty_geometries_of_each_class() -> Result<()> {
        let wkbs = vec![
            Some(polygon_wkb(0.0, 129)),
            Some(make_wkb("POLYGON EMPTY")),
            None,
            Some(make_wkb("MULTIPOINT ((0 0), (1 1))")),
            Some(make_wkb("POINT EMPTY")),
            Some(line_wkb(0.0, 65)),
            Some(make_wkb("GEOMETRYCOLLECTION EMPTY")),
        ];
        let size = |k: usize| wkbs[k].as_ref().map_or(0, |wkb| wkb.len() as i64);
        let expected = [
            (Some(size(3)), Some(1)),
            (Some(size(5)), Some(0)),
            (Some(size(0)), Some(1)),
            (Some(0), Some(1)),
        ];
        let total_size = (0..wkbs.len()).map(size).sum::<i64>();

        let (stats, _) = collect_geos(SpatialRelationType::Intersects, wkbs).await?;
        assert_eq!(
            [
                (
                    stats.non_empty_puntal_size_bytes(),
                    stats.empty_puntal_count()
                ),
                (
                    stats.non_empty_lineal_size_bytes(),
                    stats.empty_lineal_count()
                ),
                (
                    stats.non_empty_polygonal_size_bytes(),
                    stats.empty_polygonal_count()
                ),
                (
                    stats.non_empty_collection_size_bytes(),
                    stats.empty_collection_count()
                ),
            ],
            expected
        );
        assert_eq!(stats.total_size_bytes(), Some(total_size));
        assert_eq!(stats.total_geometries(), Some(6));
        Ok(())
    }

    // The memory of the build geometries that GEOS prepares is estimated class by class: two
    // multipoints among lines of 65 points add less than one more line, instead of raising
    // the multiple of the lines' WKB size to theirs, and empty polygons or points among
    // polygons of 129 points add nothing, as NULLs do not.
    #[tokio::test]
    async fn collect_estimates_prepared_build_memory_of_each_class() -> Result<()> {
        let lines = |count: usize| -> Vec<Option<Vec<u8>>> {
            (0..count)
                .map(|i| Some(line_wkb(4.0 * i as f64, 65)))
                .collect()
        };
        async fn estimate(
            relation_type: SpatialRelationType,
            wkbs: Vec<Option<Vec<u8>>>,
        ) -> Result<usize> {
            let (_, prepared) = collect_geos(relation_type, wkbs).await?;
            assert!(prepared > 0);
            Ok(prepared)
        }
        let intersects = SpatialRelationType::Intersects;
        let multipoint = Some(make_wkb("MULTIPOINT ((0 0), (0.5 0))"));
        let twenty_lines = estimate(intersects, lines(20)).await?;
        let one_more_line = estimate(intersects, lines(21)).await? - twenty_lines;
        let with_multipoints = [lines(20), vec![multipoint.clone(), multipoint]].concat();
        let two_multipoints = estimate(intersects, with_multipoints).await? - twenty_lines;
        assert!(two_multipoints < one_more_line);

        let polygons = |count: usize| -> Vec<Option<Vec<u8>>> {
            (0..count)
                .map(|i| Some(polygon_wkb(3.0 * i as f64, 129)))
                .collect()
        };
        let contains = SpatialRelationType::Contains;
        let twenty_polygons = estimate(contains, polygons(20)).await?;
        let one_more_polygon = estimate(contains, polygons(21)).await? - twenty_polygons;
        assert!(one_more_polygon > 0);
        let with_nulls = [polygons(20), vec![None; 20]].concat();
        assert_eq!(estimate(contains, with_nulls).await?, twenty_polygons);
        for empty in ["POLYGON EMPTY", "POINT EMPTY", "MULTIPOINT EMPTY"] {
            let with_empties = [polygons(20), vec![Some(make_wkb(empty)); 20]].concat();
            assert_eq!(estimate(contains, with_empties).await?, twenty_polygons);
        }
        Ok(())
    }

    #[tokio::test]
    async fn collect_handles_empty_stream() -> Result<()> {
        let collector = build_collector();
        let (reservation, _pool) = memory_reservation(1024);
        let sampler = BoundingBoxSampler::try_new(1, 2, 1.0, 19)?;
        let stream = build_stream(Vec::new());
        let metrics_set = ExecutionPlanMetricsSet::new();
        let metrics = CollectBuildSideMetrics::new(0, &metrics_set);

        let partition = collector
            .collect(stream, reservation, sampler, metrics)
            .await?;
        assert_eq!(partition.num_rows, 0);
        let stream = partition.build_side_batch_stream;
        let is_external = stream.is_external();
        let batches: Vec<EvaluatedBatch> = stream.try_collect().await?;
        let metrics = &partition.metrics;
        assert!(!is_external);
        assert!(batches.is_empty());
        assert_eq!(metrics.num_batches.value(), 0);
        assert_eq!(metrics.num_rows.value(), 0);
        Ok(())
    }
}
