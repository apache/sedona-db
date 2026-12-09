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

use std::cmp::max;

use datafusion_common::{DataFusionError, Result};
use datafusion_execution::memory_pool::MemoryReservation;

use super::BuildPartition;

/// The memory accounting summary of a build side partition. This is collected
/// during the build side collection phase and used to estimate the memory usage for
/// running spatial join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PartitionMemorySummary {
    /// Number of rows in the partition.
    pub num_rows: usize,
    /// The total memory reserved when collecting this build side partition.
    pub reserved_memory: usize,
    /// The estimated memory usage for building the spatial index for all the data in
    /// this build side partition.
    pub estimated_index_memory_usage: usize,
}

impl From<&BuildPartition> for PartitionMemorySummary {
    fn from(partition: &BuildPartition) -> Self {
        Self {
            num_rows: partition.num_rows,
            reserved_memory: partition.reservation.size(),
            estimated_index_memory_usage: partition.estimated_spatial_index_memory_usage,
        }
    }
}

/// A detailed plan for memory usage during spatial join execution. The spatial join
/// could be spatial-partitioned if the reserved memory is not sufficient to hold the
/// entire spatial index.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct MemoryPlan {
    /// The total number of rows in the build side.
    pub num_rows: usize,
    /// The total memory reserved for the build side.
    pub reserved_memory: usize,
    /// The estimated memory usage for building the spatial index for the entire build side.
    /// It could be larger than [`Self::reserved_memory`], and in that case we need to
    /// partition the build side using spatial partitioning.
    pub estimated_index_memory_usage: usize,
    /// The memory budget for holding the spatial index. If the spatial join is partitioned,
    /// this is the memory budget for holding the spatial index of a single partition.
    pub memory_for_spatial_index: usize,
    /// The memory budget for intermittent usage, such as buffering data during repartitioning.
    pub memory_for_intermittent_usage: usize,
    /// The number of spatial partitions to split the build side into.
    pub num_partitions: usize,
}

/// Compute the memory plan for running spatial join based on the memory summaries of
/// build side partitions.
pub(crate) fn compute_memory_plan<I>(partition_summaries: I) -> Result<MemoryPlan>
where
    I: IntoIterator<Item = PartitionMemorySummary>,
{
    let mut num_rows = 0;
    let mut reserved_memory = 0;
    let mut estimated_index_memory_usage: usize = 0;

    for summary in partition_summaries {
        num_rows += summary.num_rows;
        reserved_memory += summary.reserved_memory;
        estimated_index_memory_usage =
            estimated_index_memory_usage.saturating_add(summary.estimated_index_memory_usage);
    }

    if reserved_memory == 0 && num_rows > 0 {
        return Err(DataFusionError::ResourcesExhausted(
            "Insufficient memory for spatial join".to_string(),
        ));
    }

    // Use 80% of reserved memory for holding the spatial index. The other 20% are reserved for
    // intermittent usage like repartitioning buffers.
    let memory_for_spatial_index =
        calculate_memory_for_spatial_index(reserved_memory, estimated_index_memory_usage);
    let memory_for_intermittent_usage = reserved_memory - memory_for_spatial_index;

    let num_partitions = if num_rows > 0 {
        max(
            1,
            estimated_index_memory_usage.div_ceil(memory_for_spatial_index),
        )
    } else {
        1
    };

    Ok(MemoryPlan {
        num_rows,
        reserved_memory,
        estimated_index_memory_usage,
        memory_for_spatial_index,
        memory_for_intermittent_usage,
        num_partitions,
    })
}

fn calculate_memory_for_spatial_index(
    reserved_memory: usize,
    estimated_index_memory_usage: usize,
) -> usize {
    if reserved_memory >= estimated_index_memory_usage {
        // Reserved memory is sufficient to hold the entire spatial index. Make sure that
        // the memory for spatial index is enough for holding the entire index. The rest
        // can be used for intermittent usage.
        estimated_index_memory_usage
    } else {
        // Reserved memory is not sufficient to hold the entire spatial index, We need to
        // partition the dataset using spatial partitioning. Use 80% of reserved memory
        // for holding the partitioned spatial index. The rest is used for intermittent usage.
        let reserved_portion = reserved_memory.saturating_mul(80) / 100;
        if reserved_portion == 0 {
            reserved_memory
        } else {
            reserved_portion
        }
    }
}

/// Splits `amount` into the increments of reservations of the given `sizes` that raise those
/// holding the least to a common level, which makes the largest size after growing as small
/// as possible. The increments add up to `amount`. `None` if there are no reservations.
pub(crate) fn leveling_increments(sizes: &[usize], amount: usize) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&k| sizes[k]);
    // Find the reservations that grow, those that hold the least, and their total size after
    // growing: the next one holds at least as much as the level they reach. The total is
    // counted in `u128`, in which it does not overflow.
    let mut num_grown = 0;
    let mut total = amount as u128;
    for (position, &k) in order.iter().enumerate() {
        num_grown = position + 1;
        total += sizes[k] as u128;
        match order.get(position + 1) {
            Some(&next) if (sizes[next] as u128) < total.div_ceil(num_grown as u128) => continue,
            _ => break,
        }
    }
    if num_grown == 0 {
        return None;
    }
    let level = total / num_grown as u128;
    let remainder = total % num_grown as u128;
    let mut increments = vec![0; sizes.len()];
    for (position, &k) in order[..num_grown].iter().enumerate() {
        let size = if (position as u128) < remainder {
            level + 1
        } else {
            level
        };
        // At most `amount`, as the reservations that grow hold at most the level
        increments[k] = (size - sizes[k] as u128) as usize;
    }
    Some(increments)
}

/// Grows `reservation` by `additional` bytes, failing as when the pool has no room if its size
/// would not fit in `usize`: a pool may add the two unchecked, as `FairSpillPool` does.
pub(crate) fn try_grow_reservation(
    reservation: &MemoryReservation,
    additional: usize,
) -> Result<()> {
    if reservation.size().checked_add(additional).is_none() {
        return Err(DataFusionError::ResourcesExhausted(format!(
            "Cannot grow a reservation of {} bytes by {additional} bytes",
            reservation.size()
        )));
    }
    reservation.try_grow(additional)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_execution::memory_pool::{FairSpillPool, MemoryConsumer, MemoryPool};
    use rstest::rstest;
    use std::sync::Arc;

    fn summary(
        num_rows: usize,
        reserved_memory: usize,
        estimated_usage: usize,
    ) -> PartitionMemorySummary {
        PartitionMemorySummary {
            num_rows,
            reserved_memory,
            estimated_index_memory_usage: estimated_usage,
        }
    }

    #[test]
    fn memory_plan_errors_when_no_memory_but_rows_exist() {
        let err = compute_memory_plan(vec![summary(10, 0, 512)]).unwrap_err();
        assert!(matches!(
            err,
            DataFusionError::ResourcesExhausted(msg) if msg.contains("Insufficient memory")
        ));
    }

    #[test]
    fn memory_plan_partitions_large_jobs() {
        let plan =
            compute_memory_plan(vec![summary(100, 2_000, 1_500), summary(150, 1_000, 3_500)])
                .expect("plan should succeed");

        assert_eq!(plan.num_rows, 250);
        assert_eq!(plan.reserved_memory, 3_000);
        assert_eq!(plan.memory_for_spatial_index, 2_400);
        assert_eq!(plan.memory_for_intermittent_usage, 600);
        assert_eq!(plan.num_partitions, 3);
    }

    #[test]
    fn memory_plan_handles_zero_rows() {
        let plan = compute_memory_plan(vec![summary(0, 0, 0)]).expect("plan should succeed");
        assert_eq!(plan.num_partitions, 1);
        assert_eq!(plan.memory_for_spatial_index, 0);
        assert_eq!(plan.memory_for_intermittent_usage, 0);
    }

    #[test]
    fn memory_plan_uses_entire_reservation_when_fraction_rounds_down() {
        let plan = compute_memory_plan(vec![summary(10, 1, 1)]).expect("plan should succeed");
        assert_eq!(plan.memory_for_spatial_index, 1);
        assert_eq!(plan.memory_for_intermittent_usage, 0);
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
    #[case(&[3, 3], usize::MAX, Some(vec![usize::MAX / 2 + 1, usize::MAX / 2]))]
    fn leveling_increments_raise_the_reservations_that_hold_the_least(
        #[case] sizes: &[usize],
        #[case] amount: usize,
        #[case] increments: Option<Vec<usize>>,
    ) {
        assert_eq!(leveling_increments(sizes, amount), increments);
    }

    // An estimate that does not fit saturates the estimate of the build side.
    #[test]
    fn memory_plan_saturates_the_estimated_index_memory_usage() {
        let plan =
            compute_memory_plan(vec![summary(1, 100, usize::MAX), summary(1, 100, 10)]).unwrap();
        assert_eq!(plan.estimated_index_memory_usage, usize::MAX);
    }

    /// A reservation of `size` bytes from `pool`, of a consumer that can spill.
    fn reservation_of(pool: &Arc<dyn MemoryPool>, size: usize) -> MemoryReservation {
        let reservation = MemoryConsumer::new("test")
            .with_can_spill(true)
            .register(pool);
        reservation.try_grow(size).unwrap();
        reservation
    }

    // Growth that would not fit in `usize` fails instead of overflowing in the pool, as it
    // would in `FairSpillPool`, which adds it to the size of the reservation unchecked.
    #[test]
    fn try_grow_reservation_fails_instead_of_overflowing() {
        let pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(1_000));
        let reservation = reservation_of(&pool, 1);
        assert!(try_grow_reservation(&reservation, usize::MAX).is_err());
        assert_eq!(reservation.size(), 1);
        assert!(try_grow_reservation(&reservation, 10).is_ok());
        assert_eq!(reservation.size(), 11);
    }
}
