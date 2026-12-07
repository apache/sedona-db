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
#include <gtest/gtest.h>

#include "gpuspatial/mem/memory_manager.hpp"

#include <utility>

namespace gpuspatial {
namespace {

constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr size_t kMiB = 1024ULL * 1024ULL;

TEST(MemoryManagerTest, ConcurrentPoolGrowthDoesNotDoubleCount) {
  // Simulates a 48 GiB GPU with 24 GiB pooled (all used), 20 GiB CUDA free
  // (4 GiB non-RMM overhead), and another thread growing the pool by 16 GiB
  // right after available_device_memory() is read on the first attempt.
  const size_t total = 48 * kGiB;
  size_t pool_size = 24 * kGiB;
  size_t free_cuda = 20 * kGiB;
  size_t used = 24 * kGiB;
  bool grew = false;

  auto get_pool_size = [&]() { return pool_size; };
  auto get_device_mem = [&]() -> std::pair<size_t, size_t> {
    auto snapshot = std::make_pair(free_cuda, total);
    if (!grew) {
      grew = true;
      pool_size += 16 * kGiB;
      free_cuda -= 16 * kGiB;
    }
    return snapshot;
  };
  auto get_used = [&]() { return used; };

  size_t avail = detail::compute_available_pool_device_memory(get_pool_size, get_device_mem,
                                                              get_used);
  const size_t expected_reserve = static_cast<size_t>(total * 0.05);
  EXPECT_EQ(avail, 20 * kGiB - expected_reserve);
}

TEST(MemoryManagerTest, ContinuousPoolGrowthExhaustingRetriesNeverOverestimates) {
  // Even if every attempt sees a concurrent pool growth, using pool_before
  // guarantees we never double-count the newly pooled bytes.
  const size_t total = 48 * kGiB;
  size_t pool_size = 24 * kGiB;
  size_t free_cuda = 20 * kGiB;
  size_t used = 24 * kGiB;

  auto get_pool_size = [&]() { return pool_size; };
  auto get_device_mem = [&]() -> std::pair<size_t, size_t> {
    auto snapshot = std::make_pair(free_cuda, total);
    pool_size += 16 * kGiB;
    free_cuda -= 16 * kGiB;
    return snapshot;
  };
  auto get_used = [&]() { return used; };

  size_t avail = detail::compute_available_pool_device_memory(
      get_pool_size, get_device_mem, get_used, /*max_retries=*/1);
  const size_t expected_reserve = static_cast<size_t>(total * 0.05);
  EXPECT_LE(avail, 20 * kGiB - expected_reserve);
  EXPECT_EQ(avail, 20 * kGiB - expected_reserve);
}

TEST(MemoryManagerTest, BusyGpuSafetyBufferDoesNotZeroOutUsableMemory) {
  // On a busy 48 GiB GPU with 2 GiB actually available, a naive 5% total-VRAM
  // reserve (2.4 GiB) would return 0. Capping the reserve at avail / 2 preserves
  // 1 GiB of usable budget.
  const size_t total = 48 * kGiB;
  const size_t pool_size = 44 * kGiB;
  const size_t used = 43 * kGiB;
  const size_t free_cuda = 1 * kGiB;  // total avail = 1 GiB + 1 GiB = 2 GiB

  size_t avail = detail::compute_available_pool_device_memory(
      [&]() { return pool_size; },
      [&]() { return std::make_pair(free_cuda, total); },
      [&]() { return used; });
  EXPECT_EQ(avail, 1 * kGiB);
}

TEST(MemoryManagerTest, ZeroFreeMemoryReturnsZero) {
  const size_t total = 48 * kGiB;
  size_t avail = detail::compute_available_pool_device_memory(
      [&]() { return 48 * kGiB; },
      [&]() { return std::make_pair(size_t{0}, total); },
      [&]() { return 48 * kGiB; });
  EXPECT_EQ(avail, 0u);
}

TEST(MemoryManagerTest, GetAvailableHostMemoryIsPositive) {
  EXPECT_GT(MemoryManager::get_available_host_memory(), 0u);
  EXPECT_GT(MemoryManager::get_available_host_memory(), 1 * kMiB);
}

}  // namespace
}  // namespace gpuspatial
