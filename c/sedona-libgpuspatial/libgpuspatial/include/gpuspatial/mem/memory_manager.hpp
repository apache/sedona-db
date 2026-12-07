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
#include "rmm/mr/cuda_async_memory_resource.hpp"
#include "rmm/mr/per_device_resource.hpp"
#include "rmm/mr/pool_memory_resource.hpp"
#include "rmm/mr/tracking_resource_adaptor.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <tuple>
namespace gpuspatial {
namespace detail {

/**
 * @brief Computes available device memory for an RMM pool resource without
 * double-counting concurrent pool growth.
 *
 * Samples pool_size() before and after reading CUDA free memory and tracked
 * allocations, retrying if the pool grew concurrently. On fallback, uses the
 * pre-growth pool_size() so concurrent growth conservatively underestimates
 * rather than double-counting newly pooled bytes.
 */
template <typename PoolSizeFn, typename DeviceMemFn, typename UsedBytesFn>
size_t compute_available_pool_device_memory(PoolSizeFn&& get_pool_size,
                                            DeviceMemFn&& get_device_mem,
                                            UsedBytesFn&& get_used_bytes,
                                            int max_retries = 8) {
  size_t pool_before = 0;
  size_t pool_after = 0;
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  size_t used = 0;

  // Sample pool_size() before reading CUDA free memory so concurrent pool
  // growth can never be double-counted (RMM's pool_memory_resource only grows
  // monotonically). Retry if the pool expanded mid-sample to avoid
  // under-counting the newly pooled bytes. max_retries defensively bounds the
  // loop against non-monotonic/oscillating pools or synthetic test callbacks;
  // even if all retries are exhausted, using pool_before still conservatively
  // underestimates rather than overestimating.
  for (int attempt = 0; attempt < max_retries; ++attempt) {
    pool_before = get_pool_size();
    std::tie(free_bytes, total_bytes) = get_device_mem();
    used = get_used_bytes();
    pool_after = get_pool_size();
    if (pool_before == pool_after) {
      break;
    }
  }

  size_t pool_free = (pool_before > used) ? (pool_before - used) : 0;
  size_t avail = free_bytes + pool_free;
  size_t max_possible = (total_bytes > used) ? (total_bytes - used) : 0;
  if (avail > max_possible) {
    avail = max_possible;
  }

  // Safety Buffer: 5% of total device capacity, capped at half of available
  // memory so a busy high-VRAM GPU does not zero out gigabytes of usable memory.
  size_t safety_buffer = std::min(static_cast<size_t>(total_bytes * 0.05), avail / 2);

  return avail - safety_buffer;
}

}  // namespace detail
/** @brief An optional singleton memory manager to use asynchronous memory allocation and
 * memory pool with RAPIDS's RMM memory resources.
 * Once the memory manager is initialized, all GPU memory allocations will use the RMM's
 * memory allocator. The user should call Shutdown() to cleanly release RMM resources
 * before program exit.
 */
class MemoryManager {
 public:
  static MemoryManager& instance();

  MemoryManager(const MemoryManager&) = delete;
  MemoryManager& operator=(const MemoryManager&) = delete;

  /**
   * @brief Initializes the memory resources.
   * @param use_pool Whether to use RMM pool allocator
   * @param init_pool_precent Initial pool size as percent of total GPU memory
   */
  void Init(bool use_pool, int init_pool_precent = 50);

  /**
   * @brief Estimates free memory available in bytes
   * If using a pool: Returns unpooled CUDA free memory plus unused pool capacity,
   * minus a 5% total-VRAM safety reserve (capped at half of available memory).
   * If direct: Returns actual CUDA free memory.
   */
  size_t get_available_device_memory() const;

  /**
   * @brief Estimates free host memory available in bytes
   */
  static size_t get_available_host_memory();
  /**
   * @brief Cleanly resets RMM resources. Automatically called on destruction.
   */
  void Shutdown();

 private:
  MemoryManager() = default;
  ~MemoryManager();

  // --- Type Aliases ---
  using CudaMR = rmm::mr::cuda_async_memory_resource;
  using PoolMR = rmm::mr::pool_memory_resource;
  using Tracker = rmm::mr::tracking_resource_adaptor;

  // --- State ---
  bool is_initialized_ = false;
  bool use_pool_ = false;

  std::optional<PoolMR> pool_mr_;
  std::optional<Tracker> tracker_;
};
}  // namespace gpuspatial
