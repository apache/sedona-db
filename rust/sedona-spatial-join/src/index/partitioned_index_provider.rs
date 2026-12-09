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

use crate::evaluated_batch::EvaluatedBatch;
use crate::evaluated_batch::evaluated_batch_stream::external::ExternalEvaluatedBatchStream;
use crate::evaluated_batch::evaluated_batch_stream::{
    EvaluatedBatchStream, SendableEvaluatedBatchStream,
};
use crate::index::spatial_index::{SpatialIndex, SpatialIndexRef};
use crate::index::spatial_index_builder::SpatialJoinBuildMetrics;
use crate::index::{BuildPartition, QueryResultMetrics};
use crate::join_provider::SpatialJoinProvider;
use crate::partitioning::stream_repartitioner::{SpilledPartition, SpilledPartitions};
use crate::refine::execution_mode_without_build_preparation;
use crate::utils::disposable_async_cell::DisposableAsyncCell;
use crate::{partitioning::SpatialPartition, spatial_predicate::SpatialPredicate};
use arrow::array::BooleanBufferBuilder;
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion_common::{DataFusionError, Result, SharedResult};
use datafusion_common_runtime::JoinSet;
use datafusion_execution::memory_pool::MemoryReservation;
use datafusion_expr::JoinType;
use futures::{Stream, StreamExt};
use parking_lot::Mutex;
use sedona_common::{ExecutionMode, SpatialJoinOptions, sedona_internal_err};
use sedona_expr::statistics::GeoStatistics;
use std::ops::{DerefMut, Range};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio::sync::mpsc;
use tokio::sync::mpsc::Receiver;
use wkb::reader::Wkb;

pub(crate) struct PartitionedIndexProvider {
    schema: SchemaRef,
    spatial_predicate: SpatialPredicate,
    options: SpatialJoinOptions,
    join_type: JoinType,
    probe_threads_count: usize,
    metrics: SpatialJoinBuildMetrics,

    /// Data on the build side to build index for
    data: BuildSideData,

    /// Async cells for indexes, one per regular partition
    index_cells: Vec<DisposableAsyncCell<SharedResult<SpatialIndexRef>>>,

    join_provider: Arc<dyn SpatialJoinProvider>,

    /// The memory reserved in the build side collection phase. We'll hold them until
    /// we don't need to build spatial indexes.
    reservations: Vec<Arc<MemoryReservation>>,

    /// Whether the index of each spatial partition whose refiner may prepare its build
    /// geometries grows `reservations` by their memory until it is dropped: when the build
    /// side is split into spatial partitions and the memory plan did not count it.
    reserves_prepared_build_memory: bool,
}

/// The memory of the build geometries that the refiner of an index prepares, by which
/// reservations of the build side have grown. Each shrinks by its part again when this is
/// dropped.
struct PreparedBuildMemory {
    grown: Vec<(Arc<MemoryReservation>, usize)>,
}

impl Drop for PreparedBuildMemory {
    fn drop(&mut self) {
        for (reservation, size) in &self.grown {
            reservation.shrink(*size);
        }
    }
}

/// Splits `amount` into the increments of reservations of the given `sizes` that raise those
/// holding the least to a common level, which makes the largest size after growing as small
/// as possible. The increments add up to `amount`. `None` if there are no reservations.
fn leveling_increments(sizes: &[usize], amount: usize) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&k| sizes[k]);
    // Find the reservations that grow, those that hold the least, and their total size after
    // growing: the next one holds at least as much as the level they reach.
    let mut num_grown = 0;
    let mut total = amount;
    for (position, &k) in order.iter().enumerate() {
        num_grown = position + 1;
        total = total.saturating_add(sizes[k]);
        match order.get(position + 1) {
            Some(&next) if sizes[next] < total.div_ceil(num_grown) => continue,
            _ => break,
        }
    }
    if num_grown == 0 {
        return None;
    }
    let level = total / num_grown;
    let remainder = total % num_grown;
    let mut increments = vec![0; sizes.len()];
    for (position, &k) in order[..num_grown].iter().enumerate() {
        let size = if position < remainder {
            level + 1
        } else {
            level
        };
        increments[k] = size.saturating_sub(sizes[k]);
    }
    Some(increments)
}

/// An index whose refiner prepares build geometries, which holds their memory until it is
/// dropped. The fields are dropped in order: the index, with the prepared build geometries,
/// before their memory is released.
struct IndexWithPreparedBuildMemory {
    index: SpatialIndexRef,
    _prepared_build_memory: PreparedBuildMemory,
}

#[async_trait]
impl SpatialIndex for IndexWithPreparedBuildMemory {
    fn schema(&self) -> SchemaRef {
        self.index.schema()
    }

    fn num_indexed_batches(&self) -> usize {
        self.index.num_indexed_batches()
    }

    fn get_indexed_batch(&self, batch_idx: usize) -> &RecordBatch {
        self.index.get_indexed_batch(batch_idx)
    }

    fn query_knn(
        &self,
        probe_wkb: &Wkb,
        k: u32,
        use_spheroid: bool,
        include_tie_breakers: bool,
        build_batch_positions: &mut Vec<(i32, i32)>,
        distances: Option<&mut Vec<f64>>,
    ) -> Result<QueryResultMetrics> {
        self.index.query_knn(
            probe_wkb,
            k,
            use_spheroid,
            include_tie_breakers,
            build_batch_positions,
            distances,
        )
    }

    async fn query_batch(
        &self,
        evaluated_batch: &Arc<EvaluatedBatch>,
        range: Range<usize>,
        max_result_size: usize,
        build_batch_positions: &mut Vec<(i32, i32)>,
        probe_indices: &mut Vec<u32>,
    ) -> Result<(QueryResultMetrics, usize)> {
        self.index
            .query_batch(
                evaluated_batch,
                range,
                max_result_size,
                build_batch_positions,
                probe_indices,
            )
            .await
    }

    fn need_more_probe_stats(&self) -> bool {
        self.index.need_more_probe_stats()
    }

    fn merge_probe_stats(&self, stats: GeoStatistics) {
        self.index.merge_probe_stats(stats)
    }

    fn visited_build_side(&self) -> Option<&Mutex<Vec<BooleanBufferBuilder>>> {
        self.index.visited_build_side()
    }

    fn report_probe_completed(&self) -> bool {
        self.index.report_probe_completed()
    }

    fn get_refiner_mem_usage(&self) -> usize {
        self.index.get_refiner_mem_usage()
    }

    fn get_actual_execution_mode(&self) -> ExecutionMode {
        self.index.get_actual_execution_mode()
    }
}

pub(crate) enum BuildSideData {
    SinglePartition(Mutex<Option<Vec<BuildPartition>>>),
    MultiPartition(Mutex<SpilledPartitions>),
}

impl PartitionedIndexProvider {
    /// Creates a provider of an index for each spatial partition of `partitioned_spill_files`.
    ///
    /// If `plan_counts_prepared_build_memory` is false, because the memory plan did not count
    /// the build geometries that the refiners prepare, the index of each spatial partition
    /// grows `reservations`, those of the build side, by their memory before it is built.
    #[allow(clippy::too_many_arguments)]
    pub fn new_multi_partition(
        schema: SchemaRef,
        spatial_predicate: SpatialPredicate,
        options: SpatialJoinOptions,
        join_type: JoinType,
        probe_threads_count: usize,
        partitioned_spill_files: SpilledPartitions,
        metrics: SpatialJoinBuildMetrics,
        join_provider: Arc<dyn SpatialJoinProvider>,
        reservations: Vec<MemoryReservation>,
        plan_counts_prepared_build_memory: bool,
    ) -> Self {
        let num_partitions = partitioned_spill_files.num_regular_partitions();
        let index_cells = (0..num_partitions)
            .map(|_| DisposableAsyncCell::new())
            .collect();

        Self {
            schema,
            spatial_predicate,
            options,
            join_type,
            probe_threads_count,
            metrics,
            data: BuildSideData::MultiPartition(Mutex::new(partitioned_spill_files)),
            index_cells,
            join_provider,
            reservations: reservations.into_iter().map(Arc::new).collect(),
            reserves_prepared_build_memory: !plan_counts_prepared_build_memory,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_single_partition(
        schema: SchemaRef,
        spatial_predicate: SpatialPredicate,
        options: SpatialJoinOptions,
        join_type: JoinType,
        probe_threads_count: usize,
        mut build_partitions: Vec<BuildPartition>,
        metrics: SpatialJoinBuildMetrics,
        join_provider: Arc<dyn SpatialJoinProvider>,
    ) -> Self {
        let reservations = build_partitions
            .iter_mut()
            .map(|p| Arc::new(p.reservation.take()))
            .collect();
        let index_cells = vec![DisposableAsyncCell::new()];
        Self {
            schema,
            spatial_predicate,
            options,
            join_type,
            probe_threads_count,
            metrics,
            data: BuildSideData::SinglePartition(Mutex::new(Some(build_partitions))),
            index_cells,
            join_provider,
            reservations,
            reserves_prepared_build_memory: false,
        }
    }

    pub fn new_empty(
        schema: SchemaRef,
        spatial_predicate: SpatialPredicate,
        options: SpatialJoinOptions,
        join_type: JoinType,
        probe_threads_count: usize,
        metrics: SpatialJoinBuildMetrics,
        join_provider: Arc<dyn SpatialJoinProvider>,
    ) -> Self {
        let build_partitions = Vec::new();
        Self::new_single_partition(
            schema,
            spatial_predicate,
            options,
            join_type,
            probe_threads_count,
            build_partitions,
            metrics,
            join_provider,
        )
    }

    pub fn num_regular_partitions(&self) -> usize {
        self.index_cells.len()
    }

    pub async fn build_or_wait_for_index(
        &self,
        partition_id: u32,
    ) -> Option<Result<SpatialIndexRef>> {
        let cell = match self.index_cells.get(partition_id as usize) {
            Some(cell) => cell,
            None => {
                return Some(sedona_internal_err!(
                    "partition_id {} exceeds {} partitions",
                    partition_id,
                    self.index_cells.len()
                ));
            }
        };
        if !cell.is_empty() {
            return get_index_from_cell(cell).await;
        }

        let res_index = {
            let opt_res_index = self.maybe_build_index(partition_id).await;
            match opt_res_index {
                Some(res_index) => res_index,
                None => {
                    // The build side data for building the index has already been consumed by someone else,
                    // we just need to wait for the task consumed the data to finish building the index.
                    return get_index_from_cell(cell).await;
                }
            }
        };

        match res_index {
            Ok(idx) => {
                if let Err(e) = cell.set(Ok(Arc::clone(&idx))) {
                    // This is probably because the cell has been disposed. No one
                    // will get the index from the cell so this failure is not a big deal.
                    log::debug!("Cannot set the index into the async cell: {:?}", e);
                }
                Some(Ok(idx))
            }
            Err(err) => {
                let err_arc = Arc::new(err);
                if let Err(e) = cell.set(Err(Arc::clone(&err_arc))) {
                    log::debug!(
                        "Cannot set the index build error into the async cell: {:?}",
                        e
                    );
                }
                Some(Err(DataFusionError::Shared(err_arc)))
            }
        }
    }

    async fn maybe_build_index(&self, partition_id: u32) -> Option<Result<SpatialIndexRef>> {
        match &self.data {
            BuildSideData::SinglePartition(build_partition_opt) => {
                if partition_id != 0 {
                    return Some(sedona_internal_err!(
                        "partition_id for single-partition index is not 0"
                    ));
                }

                // consume the build side data for building the index
                let build_partition_opt = {
                    let mut locked = build_partition_opt.lock();
                    std::mem::take(locked.deref_mut())
                };

                let Some(build_partition) = build_partition_opt else {
                    // already consumed by previous attempts, the result should be present in the channel.
                    return None;
                };
                Some(self.build_index_for_single_partition(build_partition).await)
            }
            BuildSideData::MultiPartition(partitioned_spill_files) => {
                // consume this partition of build side data for building index
                let spilled_partition = {
                    let mut locked = partitioned_spill_files.lock();
                    let partition = SpatialPartition::Regular(partition_id);
                    if !locked.can_take_spilled_partition(partition) {
                        // already consumed by previous attempts, the result should be present in the channel.
                        return None;
                    }
                    match locked.take_spilled_partition(partition) {
                        Ok(spilled_partition) => spilled_partition,
                        Err(e) => return Some(Err(e)),
                    }
                };
                Some(
                    self.build_index_for_spilled_partition(partition_id, spilled_partition)
                        .await,
                )
            }
        }
    }

    pub async fn wait_for_index(&self, partition_id: u32) -> Option<Result<SpatialIndexRef>> {
        let cell = match self.index_cells.get(partition_id as usize) {
            Some(cell) => cell,
            None => {
                return Some(sedona_internal_err!(
                    "partition_id {} exceeds {} partitions",
                    partition_id,
                    self.index_cells.len()
                ));
            }
        };

        get_index_from_cell(cell).await
    }

    pub fn dispose_index(&self, partition_id: u32) {
        if let Some(cell) = self.index_cells.get(partition_id as usize) {
            cell.dispose();
        }
    }

    pub fn num_loaded_indexes(&self) -> usize {
        self.index_cells
            .iter()
            .filter(|index_cell| index_cell.is_set())
            .count()
    }

    async fn build_index_for_single_partition(
        &self,
        build_partitions: Vec<BuildPartition>,
    ) -> Result<SpatialIndexRef> {
        let mut builder = self.join_provider.try_new_spatial_index_builder(
            Arc::clone(&self.schema),
            self.spatial_predicate.clone(),
            self.options.clone(),
            self.join_type,
            self.probe_threads_count,
            self.metrics.clone(),
        )?;

        for build_partition in build_partitions {
            let stream = build_partition.build_side_batch_stream;
            let geo_statistics = build_partition.geo_statistics;
            builder.add_stream(stream, geo_statistics).await?;
        }

        builder.finish()
    }

    async fn build_index_for_spilled_partition(
        &self,
        partition_id: u32,
        spilled_partition: SpilledPartition,
    ) -> Result<SpatialIndexRef> {
        let (spill_files, geo_statistics, _) = spilled_partition.into_inner();
        // Released when the index is dropped, or if it is not built, as when building it fails
        // or is cancelled
        let (options, prepared_build_memory) =
            self.reserve_prepared_build_memory(partition_id, &geo_statistics);
        let mut builder = self.join_provider.try_new_spatial_index_builder(
            Arc::clone(&self.schema),
            self.spatial_predicate.clone(),
            options,
            self.join_type,
            self.probe_threads_count,
            self.metrics.clone(),
        )?;

        // Spawn tasks to load indexed batches from spilled files concurrently
        let mut join_set: JoinSet<Result<(), DataFusionError>> = JoinSet::new();
        let (tx, rx) = mpsc::channel(spill_files.len() * 2 + 1);
        for spill_file in spill_files {
            let tx = tx.clone();
            join_set.spawn(async move {
                let result = async {
                    let mut stream = ExternalEvaluatedBatchStream::try_from_spill_file(spill_file)?;
                    while let Some(batch) = stream.next().await {
                        let indexed_batch = batch?;
                        if tx.send(Ok(indexed_batch)).await.is_err() {
                            return Ok(());
                        }
                    }
                    Ok::<(), DataFusionError>(())
                }
                .await;
                if let Err(e) = result {
                    let _ = tx.send(Err(e)).await;
                }
                Ok(())
            });
        }
        drop(tx);

        // Collect the loaded indexed batches and add them to the index builder
        let batch_stream = ReceiverBatchStream::new(rx, self.schema.clone(), true);
        let sendable_stream: SendableEvaluatedBatchStream = Box::pin(batch_stream);
        builder.add_stream(sendable_stream, geo_statistics).await?;
        // Ensure all tasks completed successfully
        while let Some(res) = join_set.join_next().await {
            if let Err(e) = res {
                if e.is_panic() {
                    std::panic::resume_unwind(e.into_panic());
                }
                return Err(DataFusionError::External(Box::new(e)));
            }
        }
        let index = builder.finish()?;

        Ok(match prepared_build_memory {
            Some(prepared_build_memory) => Arc::new(IndexWithPreparedBuildMemory {
                index,
                _prepared_build_memory: prepared_build_memory,
            }),
            None => index,
        })
    }

    /// Returns the options for building the index of spatial partition `partition_id`, whose
    /// build geometries have the statistics `build_stats`, and the memory reserved for the
    /// build geometries that its refiner prepares.
    ///
    /// The refiner of the index chooses from these statistics whether to prepare the build
    /// geometries. If the memory plan did not count their memory and the refiner may prepare
    /// them, the reservations of the build side grow by the memory that the refiner estimates
    /// for them. If they cannot, the refiner evaluates in the mode it selects when it does not
    /// prepare build geometries.
    fn reserve_prepared_build_memory(
        &self,
        partition_id: u32,
        build_stats: &GeoStatistics,
    ) -> (SpatialJoinOptions, Option<PreparedBuildMemory>) {
        let options = self.options.clone();
        if !self.reserves_prepared_build_memory
            || !self.join_provider.may_prepare_build_geometries(
                build_stats,
                &self.spatial_predicate,
                &options,
            )
        {
            return (options, None);
        }
        let (_, prepared_build_mem) = self
            .join_provider
            .estimate_index_and_prepared_build_memory_usage(
                build_stats,
                &self.spatial_predicate,
                &options,
            );
        if prepared_build_mem == 0 {
            return (options, None);
        }

        // Spread the memory over the reservations of the build side, raising those that hold
        // the least to a common level: a pool that limits each consumer that can spill to its
        // share then fits it whenever the shares of the build side do. The reservations hold
        // the memory grown, so that such a pool counts it while the index is loaded. If one of
        // them cannot grow, those grown before it shrink again when `grown` is dropped.
        let sizes: Vec<usize> = self
            .reservations
            .iter()
            .map(|reservation| reservation.size())
            .collect();
        let grown = leveling_increments(&sizes, prepared_build_mem)
            .ok_or_else(|| {
                DataFusionError::ResourcesExhausted(
                    "The build side holds no memory reservation".to_string(),
                )
            })
            .and_then(|increments| {
                let mut grown = PreparedBuildMemory { grown: Vec::new() };
                for (reservation, increment) in self.reservations.iter().zip(increments) {
                    if increment > 0 {
                        reservation.try_grow(increment)?;
                        grown.grown.push((Arc::clone(reservation), increment));
                    }
                }
                Ok(grown)
            });
        match grown {
            Ok(prepared_build_memory) => (options, Some(prepared_build_memory)),
            Err(e) => {
                let execution_mode =
                    execution_mode_without_build_preparation(&self.spatial_predicate);
                log::debug!(
                    "Failed to reserve {} bytes for the prepared build geometries of spatial \
                    partition {}, which are evaluated in {:?} instead. reason: {:?}",
                    prepared_build_mem,
                    partition_id,
                    execution_mode,
                    e,
                );
                let options = SpatialJoinOptions {
                    execution_mode,
                    ..options
                };
                (options, None)
            }
        }
    }
}

async fn get_index_from_cell(
    cell: &DisposableAsyncCell<SharedResult<SpatialIndexRef>>,
) -> Option<Result<SpatialIndexRef>> {
    match cell.get().await {
        Some(Ok(index)) => Some(Ok(index)),
        Some(Err(shared_err)) => Some(Err(DataFusionError::Shared(shared_err))),
        None => None,
    }
}
struct ReceiverBatchStream {
    rx: Receiver<Result<EvaluatedBatch>>, // Or Result<EvaluatedBatch, DataFusionError>
    schema: SchemaRef,
    is_external: bool,
}

impl ReceiverBatchStream {
    pub fn new(rx: Receiver<Result<EvaluatedBatch>>, schema: SchemaRef, is_external: bool) -> Self {
        Self {
            rx,
            schema,
            is_external,
        }
    }
}

impl Stream for ReceiverBatchStream {
    type Item = Result<EvaluatedBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // Delegate the streaming to the receiver's poll_recv method
        self.rx.poll_recv(cx)
    }
}

impl EvaluatedBatchStream for ReceiverBatchStream {
    fn is_external(&self) -> bool {
        self.is_external
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::join_provider::DefaultSpatialJoinProvider;
    use crate::operand_evaluator::EvaluatedGeometryArray;
    use crate::partitioning::partition_slots::PartitionSlots;
    use crate::utils::bbox_sampler::BoundingBoxSamples;
    use crate::{
        evaluated_batch::{
            EvaluatedBatch,
            evaluated_batch_stream::{
                SendableEvaluatedBatchStream, in_mem::InMemoryEvaluatedBatchStream,
            },
        },
        index::CollectBuildSideMetrics,
    };
    use arrow_array::{ArrayRef, BinaryArray, Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema, SchemaRef};
    use datafusion::config::SpillCompression;
    use datafusion_common::Result;
    use datafusion_execution::{
        memory_pool::{
            FairSpillPool, GreedyMemoryPool, MemoryConsumer, MemoryPool, TrackConsumersPool,
        },
        runtime_env::RuntimeEnv,
    };
    use datafusion_expr::JoinType;
    use datafusion_physical_expr::expressions::Column;
    use datafusion_physical_plan::metrics::{ExecutionPlanMetricsSet, SpillMetrics};

    use rstest::rstest;
    use sedona_common::{ExecutionMode, SpatialLibrary};
    use sedona_expr::statistics::GeoStatistics;
    use sedona_functions::st_analyze_agg::AnalyzeAccumulator;
    use sedona_geometry::bounds::WkbGeometryBounder;
    use sedona_geometry::wkb_factory::{wkb_point, wkb_polygon};
    use sedona_schema::datatypes::WKB_GEOMETRY;
    use std::iter::zip;
    use std::num::NonZeroUsize;

    use crate::evaluated_batch::spill::EvaluatedBatchSpillWriter;
    use crate::partitioning::stream_repartitioner::{SpilledPartition, SpilledPartitions};
    use crate::spatial_predicate::{RelationPredicate, SpatialRelationType};

    fn sample_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("geom", DataType::Binary, true),
            Field::new("id", DataType::Int32, false),
        ]))
    }

    fn sample_batch(ids: &[i32], wkbs: Vec<Option<Vec<u8>>>) -> Result<EvaluatedBatch> {
        assert_eq!(ids.len(), wkbs.len());
        let geom_values: Vec<Option<&[u8]>> = wkbs
            .iter()
            .map(|opt| opt.as_ref().map(|wkb| wkb.as_slice()))
            .collect();
        let geom_array: ArrayRef = Arc::new(BinaryArray::from_opt_vec(geom_values));
        let id_array: ArrayRef = Arc::new(Int32Array::from(ids.to_vec()));
        let batch = RecordBatch::try_new(sample_schema(), vec![geom_array.clone(), id_array])?;
        let geom = EvaluatedGeometryArray::try_new(geom_array, &WKB_GEOMETRY)?;
        Ok(EvaluatedBatch {
            batch,
            geom_array: geom,
        })
    }

    fn predicate() -> SpatialPredicate {
        SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 0)),
            SpatialRelationType::Intersects,
        ))
    }

    fn geo_stats_from_batches(batches: &[EvaluatedBatch]) -> Result<GeoStatistics> {
        let mut analyzer = AnalyzeAccumulator::<WkbGeometryBounder>::new(WKB_GEOMETRY);
        for batch in batches {
            for (wkb_opt, rect) in zip(batch.geom_array.wkbs(), batch.geom_array.rects()) {
                if let Some(wkb) = wkb_opt {
                    analyzer.update_statistics_with_bbox(
                        wkb,
                        &rect.bounding_box_no_wraparound(&(-180.0, 180.0).into()),
                    )?;
                }
            }
        }
        Ok(analyzer.finish())
    }

    fn new_reservation(memory_pool: Arc<dyn MemoryPool>) -> MemoryReservation {
        let consumer = MemoryConsumer::new("PartitionedIndexProviderTest");
        consumer.register(&memory_pool)
    }

    fn build_partition_from_batches(
        memory_pool: Arc<dyn MemoryPool>,
        batches: Vec<EvaluatedBatch>,
    ) -> Result<BuildPartition> {
        let schema = batches
            .first()
            .map(|batch| batch.schema())
            .unwrap_or_else(|| Arc::new(Schema::empty()));
        let geo_statistics = geo_stats_from_batches(&batches)?;
        let num_rows = batches.iter().map(|batch| batch.num_rows()).sum();
        let mut estimated_usage = 0;
        for batch in &batches {
            estimated_usage += batch.in_mem_size()?;
        }
        let stream: SendableEvaluatedBatchStream =
            Box::pin(InMemoryEvaluatedBatchStream::new(schema, batches));
        Ok(BuildPartition {
            num_rows,
            build_side_batch_stream: stream,
            geo_statistics,
            bbox_samples: BoundingBoxSamples::empty(),
            estimated_spatial_index_memory_usage: estimated_usage,
            estimated_prepared_build_memory_usage: 0,
            reservation: new_reservation(memory_pool),
            metrics: CollectBuildSideMetrics::new(0, &ExecutionPlanMetricsSet::new()),
        })
    }

    fn spill_partition_from_batches(
        runtime_env: Arc<RuntimeEnv>,
        batches: Vec<EvaluatedBatch>,
    ) -> Result<SpilledPartition> {
        if batches.is_empty() {
            return Ok(SpilledPartition::empty());
        }
        let schema = batches[0].schema();
        let sedona_type = batches[0].geom_array.sedona_type().clone();
        let mut writer = EvaluatedBatchSpillWriter::try_new(
            runtime_env,
            schema,
            &sedona_type,
            "partitioned-index-provider-test",
            SpillCompression::Uncompressed,
            SpillMetrics::new(&ExecutionPlanMetricsSet::new(), 0),
            None,
        )?;
        let mut num_rows = 0;
        for batch in &batches {
            num_rows += batch.num_rows();
            writer.append(batch)?;
        }
        let geo_statistics = geo_stats_from_batches(&batches)?;
        let spill_file = writer.finish()?;
        Ok(SpilledPartition::new(
            vec![spill_file],
            geo_statistics,
            num_rows,
        ))
    }

    fn make_spilled_partitions(
        runtime_env: Arc<RuntimeEnv>,
        partitions: Vec<Vec<EvaluatedBatch>>,
    ) -> Result<SpilledPartitions> {
        let slots = PartitionSlots::new(partitions.len());
        let mut spilled = Vec::with_capacity(slots.total_slots());
        for partition_batches in partitions {
            spilled.push(spill_partition_from_batches(
                Arc::clone(&runtime_env),
                partition_batches,
            )?);
        }
        spilled.push(SpilledPartition::empty());
        spilled.push(SpilledPartition::empty());
        Ok(SpilledPartitions::new(slots, spilled))
    }

    #[tokio::test]
    async fn single_partition_builds_once_and_is_cached() -> Result<()> {
        let memory_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let batches = vec![sample_batch(
            &[1, 2],
            vec![
                Some(wkb_point((10.0, 10.0)).unwrap()),
                Some(wkb_point((20.0, 20.0)).unwrap()),
            ],
        )?];
        let build_partition = build_partition_from_batches(Arc::clone(&memory_pool), batches)?;
        let metrics = ExecutionPlanMetricsSet::new();
        let provider = PartitionedIndexProvider::new_single_partition(
            sample_schema(),
            predicate(),
            SpatialJoinOptions::default(),
            JoinType::Inner,
            1,
            vec![build_partition],
            SpatialJoinBuildMetrics::new(0, &metrics),
            Arc::new(DefaultSpatialJoinProvider),
        );

        let first_index = provider
            .build_or_wait_for_index(0)
            .await
            .expect("partition exists")?;
        assert_eq!(first_index.num_indexed_batches(), 1);
        assert_eq!(provider.num_loaded_indexes(), 1);

        let cached_index = provider
            .wait_for_index(0)
            .await
            .expect("cached value must remain accessible")?;
        assert!(Arc::ptr_eq(&first_index, &cached_index));
        Ok(())
    }

    #[tokio::test]
    async fn multi_partition_concurrent_requests_share_indexes() -> Result<()> {
        let memory_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let runtime_env = Arc::new(RuntimeEnv::default());
        let partition_batches = vec![
            vec![sample_batch(
                &[10],
                vec![Some(wkb_point((0.0, 0.0)).unwrap())],
            )?],
            vec![sample_batch(
                &[20],
                vec![Some(wkb_point((50.0, 50.0)).unwrap())],
            )?],
        ];
        let spilled_partitions = make_spilled_partitions(runtime_env, partition_batches)?;
        let metrics = ExecutionPlanMetricsSet::new();
        let provider = Arc::new(PartitionedIndexProvider::new_multi_partition(
            sample_schema(),
            predicate(),
            SpatialJoinOptions::default(),
            JoinType::Inner,
            1,
            spilled_partitions,
            SpatialJoinBuildMetrics::new(0, &metrics),
            Arc::new(DefaultSpatialJoinProvider),
            vec![new_reservation(Arc::clone(&memory_pool))],
            true,
        ));

        let (idx_one, idx_two) = tokio::join!(
            provider.build_or_wait_for_index(0),
            provider.build_or_wait_for_index(0)
        );
        let idx_one = idx_one.expect("partition exists")?;
        let idx_two = idx_two.expect("partition exists")?;
        assert!(Arc::ptr_eq(&idx_one, &idx_two));
        assert_eq!(idx_one.num_indexed_batches(), 1);

        let second_partition = provider
            .build_or_wait_for_index(1)
            .await
            .expect("second partition exists")?;
        assert_eq!(second_partition.num_indexed_batches(), 1);
        assert_eq!(provider.num_loaded_indexes(), 2);
        Ok(())
    }

    /// WKB of a polygon around (`x` 0) whose ring has `points` points, the last closing it.
    fn polygon_wkb(x: f64, points: usize) -> Vec<u8> {
        let vertices = points - 1;
        let ring: Vec<(f64, f64)> = (0..points)
            .map(|i| {
                let angle = std::f64::consts::TAU * (i % vertices) as f64 / vertices as f64;
                (x + angle.cos(), angle.sin())
            })
            .collect();
        wkb_polygon(ring.into_iter()).unwrap()
    }

    /// A batch of 20 polygons whose rings have `points` points.
    fn polygon_batch(points: usize) -> Result<EvaluatedBatch> {
        let ids: Vec<i32> = (0..20).collect();
        let wkbs = (0..20)
            .map(|i| Some(polygon_wkb(3.0 * i as f64, points)))
            .collect();
        sample_batch(&ids, wkbs)
    }

    fn relation_predicate(relation_type: SpatialRelationType) -> SpatialPredicate {
        SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 0)),
            relation_type,
        ))
    }

    /// The name of the memory consumer of the `k`th reservation of the build side.
    fn build_side_consumer(k: usize) -> String {
        format!("SpatialJoinCollectBuildSide[{k}]")
    }

    /// A provider of the indexes of `num_partitions` spatial partitions of 20 polygons each,
    /// whose rings have `points` points, and the memory that the refiner estimates for the
    /// polygons of one spatial partition once prepared.
    ///
    /// With `build_side`, the build side holds a reservation from its pool of each size it
    /// lists, and the memory plan did not count the prepared build geometries; without, the
    /// plan counted them.
    fn polygon_provider_with(
        library: SpatialLibrary,
        predicate: &SpatialPredicate,
        points: usize,
        num_partitions: usize,
        build_side: Option<(&Arc<dyn MemoryPool>, &[usize])>,
    ) -> Result<(PartitionedIndexProvider, usize)> {
        let mut reservations = Vec::new();
        if let Some((pool, sizes)) = build_side {
            for (k, size) in sizes.iter().enumerate() {
                let reservation = MemoryConsumer::new(build_side_consumer(k))
                    .with_can_spill(true)
                    .register(pool);
                reservation.try_grow(*size)?;
                reservations.push(reservation);
            }
        }
        let options = SpatialJoinOptions {
            spatial_library: library,
            ..Default::default()
        };
        let (_, prepared_build_mem) = DefaultSpatialJoinProvider
            .estimate_index_and_prepared_build_memory_usage(
                &geo_stats_from_batches(&[polygon_batch(points)?])?,
                predicate,
                &options,
            );
        let partitions = (0..num_partitions)
            .map(|_| Ok(vec![polygon_batch(points)?]))
            .collect::<Result<Vec<_>>>()?;
        let spilled_partitions =
            make_spilled_partitions(Arc::new(RuntimeEnv::default()), partitions)?;
        let metrics = ExecutionPlanMetricsSet::new();
        let provider = PartitionedIndexProvider::new_multi_partition(
            sample_schema(),
            predicate.clone(),
            options,
            JoinType::Inner,
            1,
            spilled_partitions,
            SpatialJoinBuildMetrics::new(0, &metrics),
            Arc::new(DefaultSpatialJoinProvider),
            reservations,
            build_side.is_none(),
        );
        Ok((provider, prepared_build_mem))
    }

    /// [`polygon_provider_with`] of one spatial partition, whose build side holds an empty
    /// reservation from `pool`, if given.
    fn polygon_provider(
        library: SpatialLibrary,
        predicate: &SpatialPredicate,
        points: usize,
        pool: Option<&Arc<dyn MemoryPool>>,
    ) -> Result<(PartitionedIndexProvider, usize)> {
        const EMPTY: &[usize] = &[0];
        polygon_provider_with(
            library,
            predicate,
            points,
            1,
            pool.map(|pool| (pool, EMPTY)),
        )
    }

    // When the memory plan did not count the build geometries that the refiner of a spatial
    // partition prepares, as for polygons of 71 points, which tg and GEOS prepare for
    // `Contains` and may prepare for `Intersects`, the spatial partition reserves the memory
    // estimated for them before its index is built. The index holds it until it is dropped,
    // once disposed and released by all its users.
    #[rstest]
    #[tokio::test]
    async fn multi_partition_reserves_prepared_build_memory_until_the_index_is_dropped(
        #[values(SpatialLibrary::Tg, SpatialLibrary::Geos)] library: SpatialLibrary,
        #[values(SpatialRelationType::Contains, SpatialRelationType::Intersects)]
        relation_type: SpatialRelationType,
    ) -> Result<()> {
        let predicate = relation_predicate(relation_type);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(100 << 20));
        let (provider, prepared_build_mem) =
            polygon_provider(library, &predicate, 71, Some(&pool))?;
        assert!(prepared_build_mem > 0);

        let index = provider
            .build_or_wait_for_index(0)
            .await
            .expect("partition exists")?;
        assert_eq!(pool.reserved(), prepared_build_mem);
        if relation_type == SpatialRelationType::Contains {
            assert_eq!(
                index.get_actual_execution_mode(),
                ExecutionMode::PrepareBuild
            );
        } else {
            // The mode of `Intersects` depends on the probe side
            assert!(index.need_more_probe_stats());
        }

        provider.dispose_index(0);
        assert_eq!(pool.reserved(), prepared_build_mem);
        drop(index);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    // A spatial partition whose prepared build geometries do not fit in the memory pool builds
    // an index whose refiner does not prepare them: tg and GEOS evaluate `Intersects` with
    // prepared probe geometries instead, and `Contains` without prepared geometries. With two
    // reservations, the first grows by half of their memory before the second fails to, and
    // shrinks again.
    #[rstest]
    #[tokio::test]
    async fn multi_partition_does_not_prepare_build_geometries_whose_memory_it_cannot_reserve(
        #[values(SpatialLibrary::Tg, SpatialLibrary::Geos)] library: SpatialLibrary,
        #[values(SpatialRelationType::Contains, SpatialRelationType::Intersects)]
        relation_type: SpatialRelationType,
        #[values(1, 2)] num_reservations: usize,
    ) -> Result<()> {
        let predicate = relation_predicate(relation_type);
        let (_, prepared_build_mem) = polygon_provider(library, &predicate, 71, None)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(prepared_build_mem - 1));
        let (provider, _) = polygon_provider_with(
            library,
            &predicate,
            71,
            1,
            Some((&pool, &vec![0; num_reservations])),
        )?;

        let index = provider
            .build_or_wait_for_index(0)
            .await
            .expect("partition exists")?;
        assert_eq!(pool.reserved(), 0);
        assert!(!index.need_more_probe_stats());
        assert_eq!(
            index.get_actual_execution_mode(),
            execution_mode_without_build_preparation(&predicate)
        );
        Ok(())
    }

    // When the memory plan counted the build geometries that the refiners prepare, the refiner
    // of a spatial partition prepares them without another reservation.
    #[rstest]
    #[tokio::test]
    async fn multi_partition_prepares_build_geometries_that_the_memory_plan_counted(
        #[values(SpatialLibrary::Tg, SpatialLibrary::Geos)] library: SpatialLibrary,
    ) -> Result<()> {
        let predicate = relation_predicate(SpatialRelationType::Contains);
        let (provider, _) = polygon_provider(library, &predicate, 71, None)?;

        let index = provider
            .build_or_wait_for_index(0)
            .await
            .expect("partition exists")?;
        assert_eq!(
            index.get_actual_execution_mode(),
            ExecutionMode::PrepareBuild
        );
        Ok(())
    }

    // A spatial partition whose refiner does not prepare build geometries, as for polygons of 6
    // points, reserves no memory for them.
    #[rstest]
    #[tokio::test]
    async fn multi_partition_reserves_no_memory_for_build_geometries_that_are_not_prepared(
        #[values(SpatialLibrary::Tg, SpatialLibrary::Geos)] library: SpatialLibrary,
        #[values(SpatialRelationType::Contains, SpatialRelationType::Intersects)]
        relation_type: SpatialRelationType,
    ) -> Result<()> {
        let predicate = relation_predicate(relation_type);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(100 << 20));
        let (provider, _) = polygon_provider(library, &predicate, 6, Some(&pool))?;

        let index = provider
            .build_or_wait_for_index(0)
            .await
            .expect("partition exists")?;
        assert_eq!(pool.reserved(), 0);
        assert_eq!(
            index.get_actual_execution_mode(),
            execution_mode_without_build_preparation(&predicate)
        );
        Ok(())
    }

    // The reservations that hold the least grow to a common level, which the next one reaches
    // or exceeds, and those at the level after the division of the rest grow by one more.
    #[rstest]
    #[case(&[], 10, None)]
    #[case(&[5], 10, Some(vec![10]))]
    #[case(&[0, 0, 0, 0], 10, Some(vec![3, 3, 2, 2]))]
    #[case(&[8, 0], 4, Some(vec![0, 4]))]
    #[case(&[8, 0], 10, Some(vec![1, 9]))]
    #[case(&[8, 4, 0], 6, Some(vec![0, 1, 5]))]
    #[case(&[3, 3], usize::MAX, Some(vec![usize::MAX / 2 - 2, usize::MAX / 2 - 3]))]
    fn leveling_increments_raise_the_reservations_that_hold_the_least(
        #[case] sizes: &[usize],
        #[case] amount: usize,
        #[case] increments: Option<Vec<usize>>,
    ) {
        assert_eq!(leveling_increments(sizes, amount), increments);
    }

    // The memory of the prepared build geometries of a spatial partition is charged to the
    // build side, whose reservations the join holds until all spatial partitions are joined,
    // and not taken from the memory that the pool keeps for other consumers. It is spread over
    // the reservations of the build side, raising those that hold the least to a common level,
    // so that a pool that limits each consumer that can spill to its share fits it whenever
    // the shares of the build side do. Sizes are in quarters of the prepared build memory.
    #[rstest]
    // Four empty reservations, whose shares are each half of it, take a quarter each.
    #[case(8, &[0, 0, 0, 0], &[1, 1, 1, 1])]
    // The empty reservation rises to the size of the other.
    #[case(12, &[4, 0], &[4, 4])]
    // The two that hold the least rise to a common level below the size of the third.
    #[case(12, &[4, 2, 0], &[4, 3, 3])]
    #[tokio::test]
    async fn multi_partition_spreads_prepared_build_memory_over_the_build_side_reservations(
        #[case] pool_quarters: usize,
        #[case] initial_quarters: &[usize],
        #[case] final_quarters: &[usize],
    ) -> Result<()> {
        let predicate = relation_predicate(SpatialRelationType::Contains);
        let (_, prepared_build_mem) = polygon_provider(SpatialLibrary::Geos, &predicate, 71, None)?;
        let quarters = |count: usize| count * prepared_build_mem / 4;
        let tracking = Arc::new(TrackConsumersPool::new(
            FairSpillPool::new(quarters(pool_quarters)),
            NonZeroUsize::new(5).unwrap(),
        ));
        let pool: Arc<dyn MemoryPool> = Arc::clone(&tracking) as _;
        let initial: Vec<usize> = initial_quarters.iter().map(|q| quarters(*q)).collect();
        let (provider, _) = polygon_provider_with(
            SpatialLibrary::Geos,
            &predicate,
            71,
            1,
            Some((&pool, &initial)),
        )?;
        let reserved = || -> Vec<usize> {
            let metrics = tracking.metrics();
            (0..initial.len())
                .map(|k| {
                    let consumer = metrics
                        .iter()
                        .find(|consumer| consumer.name == build_side_consumer(k))
                        .expect("the consumer is registered");
                    assert!(consumer.can_spill);
                    consumer.reserved
                })
                .collect()
        };

        let index = provider
            .build_or_wait_for_index(0)
            .await
            .expect("partition exists")?;
        assert_eq!(
            index.get_actual_execution_mode(),
            ExecutionMode::PrepareBuild
        );
        let grown = reserved();
        assert_eq!(
            grown.iter().sum::<usize>(),
            initial.iter().sum::<usize>() + prepared_build_mem
        );
        for (size, q) in zip(&grown, final_quarters) {
            assert!(
                size.abs_diff(q * prepared_build_mem / 4) <= 1,
                "{grown:?} is not {final_quarters:?} quarters of {prepared_build_mem}"
            );
        }

        provider.dispose_index(0);
        drop(index);
        assert_eq!(reserved(), initial);
        Ok(())
    }

    // A pool that limits each consumer that can spill to its share checks the memory that the
    // reservation of the build side holds, here as much as the prepared build geometries: it
    // grows by theirs only if both fit in its share, here the whole pool.
    #[rstest]
    #[case(3, false)]
    #[case(4, true)]
    #[tokio::test]
    async fn multi_partition_reserves_prepared_build_memory_within_the_share_of_the_build_side(
        #[case] pool_size_in_halves: usize,
        #[case] reserves: bool,
    ) -> Result<()> {
        let predicate = relation_predicate(SpatialRelationType::Contains);
        let (_, prepared_build_mem) = polygon_provider(SpatialLibrary::Geos, &predicate, 71, None)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(
            prepared_build_mem * pool_size_in_halves / 2,
        ));
        let (provider, _) = polygon_provider_with(
            SpatialLibrary::Geos,
            &predicate,
            71,
            1,
            Some((&pool, &[prepared_build_mem])),
        )?;

        let index = provider
            .build_or_wait_for_index(0)
            .await
            .expect("partition exists")?;
        if reserves {
            assert_eq!(pool.reserved(), 2 * prepared_build_mem);
            assert_eq!(
                index.get_actual_execution_mode(),
                ExecutionMode::PrepareBuild
            );
        } else {
            assert_eq!(pool.reserved(), prepared_build_mem);
            assert_eq!(
                index.get_actual_execution_mode(),
                ExecutionMode::PrepareNone
            );
        }
        Ok(())
    }

    // The reservation of the build side holds the memory of the prepared build geometries of
    // every loaded index, so that a pool that limits each consumer that can spill to its share
    // counts all of them. Here the pool fits those of one spatial partition and not two: the
    // second spatial partition does not prepare its own while the index of the first is loaded.
    #[tokio::test]
    async fn multi_partition_counts_the_prepared_build_memory_of_every_loaded_index() -> Result<()>
    {
        let predicate = relation_predicate(SpatialRelationType::Contains);
        let (_, prepared_build_mem) = polygon_provider(SpatialLibrary::Geos, &predicate, 71, None)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(prepared_build_mem * 3 / 2));
        let (provider, _) =
            polygon_provider_with(SpatialLibrary::Geos, &predicate, 71, 2, Some((&pool, &[0])))?;

        let first = provider
            .build_or_wait_for_index(0)
            .await
            .expect("first partition exists")?;
        assert_eq!(
            first.get_actual_execution_mode(),
            ExecutionMode::PrepareBuild
        );
        let second = provider
            .build_or_wait_for_index(1)
            .await
            .expect("second partition exists")?;
        assert_eq!(
            second.get_actual_execution_mode(),
            ExecutionMode::PrepareNone
        );
        assert_eq!(pool.reserved(), prepared_build_mem);

        drop(first);
        provider.dispose_index(0);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    // The memory reserved for the prepared build geometries of a spatial partition is released
    // if the index is not built, as when the build is cancelled.
    #[tokio::test]
    async fn multi_partition_releases_prepared_build_memory_when_the_build_is_cancelled()
    -> Result<()> {
        let predicate = relation_predicate(SpatialRelationType::Contains);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(100 << 20));
        let (provider, prepared_build_mem) =
            polygon_provider(SpatialLibrary::Geos, &predicate, 71, Some(&pool))?;

        // Poll the build once: it reserves the memory, then waits for the spill files to be read
        let mut build = Box::pin(provider.build_or_wait_for_index(0));
        assert!(futures::poll!(&mut build).is_pending());
        assert_eq!(pool.reserved(), prepared_build_mem);
        drop(build);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }
}
