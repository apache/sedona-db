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

pub(crate) mod build_side_collector;
pub(crate) mod default_spatial_index;
pub mod default_spatial_index_builder;
mod knn_adapter;
pub(crate) mod memory_plan;
pub(crate) mod partitioned_index_provider;
pub mod spatial_index;
pub mod spatial_index_builder;

pub(crate) use build_side_collector::{
    BuildPartition, BuildSideBatchesCollector, CollectBuildSideMetrics,
};
pub(crate) use default_spatial_index_builder::DefaultSpatialIndexBuilder;

use wkb::reader::Wkb;

/// The result of a spatial index query
pub struct IndexQueryResult<'a, 'b> {
    pub wkb: &'b Wkb<'a>,
    pub distance: Option<f64>,
    pub geom_idx: usize,
    pub position: (i32, i32),
}

// Public definitions for extensions that define their own indexing
pub use spatial_index::SpatialIndex;
pub use spatial_index::SpatialIndexRef;
pub use spatial_index_builder::SpatialIndexBuilder;

/// The metrics for a spatial index query
#[derive(Debug)]
pub struct QueryResultMetrics {
    pub count: usize,
    pub candidate_count: usize,
}

#[cfg(test)]
pub(crate) mod test_util {
    use std::iter::zip;
    use std::sync::Arc;

    use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
    use sedona_geometry::wkb_factory::wkb_polygon;

    /// WKB of a polygon around (`x` 0) whose ring has `points` points, the last closing it.
    pub(crate) fn polygon_wkb(x: f64, points: usize) -> Vec<u8> {
        let vertices = points - 1;
        let ring: Vec<(f64, f64)> = (0..points)
            .map(|i| {
                let angle = std::f64::consts::TAU * (i % vertices) as f64 / vertices as f64;
                (x + angle.cos(), angle.sin())
            })
            .collect();
        wkb_polygon(ring.into_iter()).unwrap()
    }

    /// The name of the memory consumer of the `k`th reservation of the build side.
    pub(crate) fn build_side_consumer(k: usize) -> String {
        format!("SpatialJoinCollectBuildSide[{k}]")
    }

    /// Reservations of the build side from `pool` that hold `sizes`. Every consumer registers
    /// before any grows, so a fair pool gives each its final share.
    pub(crate) fn build_side_reservations(
        pool: &Arc<dyn MemoryPool>,
        sizes: &[usize],
    ) -> Vec<MemoryReservation> {
        let reservations: Vec<MemoryReservation> = (0..sizes.len())
            .map(|k| {
                MemoryConsumer::new(build_side_consumer(k))
                    .with_can_spill(true)
                    .register(pool)
            })
            .collect();
        for (reservation, size) in zip(&reservations, sizes) {
            reservation.try_grow(*size).unwrap();
        }
        reservations
    }
}
