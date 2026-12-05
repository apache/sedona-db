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
#pragma once

#include "gpuspatial/loader/device_geometries.hpp"
#include "gpuspatial/utils/array_view.hpp"

#include "rmm/cuda_stream_view.hpp"
#include "rmm/device_uvector.hpp"

#include <cstdint>

namespace gpuspatial {

/**
 * @brief GPU-accelerated pairwise Euclidean distance engine.
 *
 * Computes exact 2D Euclidean distances between pairs of GPU geometries using
 * three-tier load-balanced parallelism based on per-pair work W = elems(g1) * elems(g2):
 *   - Tier 1 (Small,  W <  warp_work_threshold):  1 Thread / pair
 *   - Tier 2 (Medium, W <  block_work_threshold): 1 Warp (32 threads) / pair
 *   - Tier 3 (Large,  W >= block_work_threshold): 1 Block (256 threads) / pair
 *     with coalesced shared-memory vertex tiling and early exit on intersection (0.0).
 */
template <typename POINT_T, typename INDEX_T>
class DistanceEngine {
 public:
  using point_t = POINT_T;
  using scalar_t = typename POINT_T::scalar_t;
  using index_t = INDEX_T;

  struct Config {
    uint64_t warp_work_threshold = 64;     // [64, 4096) -> Warp-per-pair
    uint64_t block_work_threshold = 4096;  // >= 4096    -> Block-per-pair
  };

  DistanceEngine() = default;
  explicit DistanceEngine(const Config& config) : config_(config) {}

  void set_config(const Config& config) { config_ = config; }
  const Config& get_config() const { return config_; }

  /**
   * @brief Compute element-wise Euclidean distances between two equal-length arrays
   *        of GPU geometries: distances[i] = distance(geoms1[i], geoms2[i]).
   *        Empty geometries produce +infinity.
   */
  void ComputeDistances(const rmm::cuda_stream_view& stream,
                        const DeviceGeometries<POINT_T, INDEX_T>& geoms1,
                        const DeviceGeometries<POINT_T, INDEX_T>& geoms2,
                        rmm::device_uvector<scalar_t>& distances) const;

  /**
   * @brief Compute Euclidean distances for indexed geometry pairs:
   *        distances[k] = distance(geoms1[ids1[k]], geoms2[ids2[k]]).
   *        Empty geometries produce +infinity.
   */
  void ComputeDistances(const rmm::cuda_stream_view& stream,
                        const DeviceGeometries<POINT_T, INDEX_T>& geoms1,
                        const DeviceGeometries<POINT_T, INDEX_T>& geoms2,
                        ArrayView<INDEX_T> ids1, ArrayView<INDEX_T> ids2,
                        rmm::device_uvector<scalar_t>& distances) const;

 private:
  Config config_;
};

}  // namespace gpuspatial
