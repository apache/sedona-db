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

#include "gpuspatial/mem/memory_manager.hpp"
#include "gpuspatial/utils/logger.hpp"
#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#else  // POSIX (BSD, Solaris, etc.)
#include <unistd.h>
#endif

#include <fstream>
#include <mutex>
#include <string>

namespace gpuspatial {
namespace detail {
inline long long get_free_physical_memory() {
#if defined(_WIN32)
  // --- Windows ---
  MEMORYSTATUSEX status;
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status)) {
    return (long long)status.ullAvailPhys;
  }
  return 0;

#elif defined(__linux__)
  // --- Linux (/proc/meminfo MemAvailable, falling back to sysinfo) ---
  // MemAvailable accounts for reclaimable page cache, whereas sysinfo.freeram
  // only reports completely unused pages and can drop near zero after reading
  // large datasets.
  std::ifstream meminfo("/proc/meminfo");
  std::string key;
  long long val_kb = 0;
  std::string unit;
  while (meminfo >> key >> val_kb >> unit) {
    if (key == "MemAvailable:") {
      return val_kb * 1024LL;
    }
  }
  struct sysinfo info;
  if (sysinfo(&info) == 0) {
    return (long long)info.freeram * (long long)info.mem_unit;
  }
  return 0;

#else
  // --- Generic POSIX ---
  // _SC_AVPHYS_PAGES: The number of physical memory pages not currently in use.
  long pages = sysconf(_SC_AVPHYS_PAGES);
  long page_size = sysconf(_SC_PAGESIZE);

  if (pages > 0 && page_size > 0) {
    return (long long)pages * (long long)page_size;
  }
  return 0;
#endif
}
}  // namespace detail

MemoryManager& MemoryManager::instance() {
  // Use a heap allocation to bypass automatic static destruction.
  // This prevents the destructor from running after RMM has already been torn down.
  // This is an intentional memory leak.
  static MemoryManager* instance = new MemoryManager();
  return *instance;
}

MemoryManager::~MemoryManager() { Shutdown(); }

void MemoryManager::Shutdown() {
  GPUSPATIAL_LOG_INFO("Shutdown MemoryManager and releasing all resources.");
  if (is_initialized_) {
    rmm::mr::reset_current_device_resource();
    tracker_.reset();
    pool_mr_.reset();
    is_initialized_ = false;
  }
}

void MemoryManager::Init(bool use_pool, int init_pool_precent) {
  static std::mutex init_mtx;
  std::lock_guard<std::mutex> lock(init_mtx);

  if (is_initialized_) {
    GPUSPATIAL_LOG_WARN(
        "MemoryManager is already initialized. Skipping re-initialization.");
    return;
  }
  GPUSPATIAL_LOG_INFO("Init Memory Manager");
  CudaMR cuda_mr{};
  use_pool_ = use_pool;

  if (use_pool_) {
    auto safe_precent = std::max(0, std::min(init_pool_precent, 100));
    auto pool_bytes = rmm::percent_of_free_device_memory(safe_precent);

    GPUSPATIAL_LOG_INFO("Creating RMM pool memory resource with size %zu MB",
                        pool_bytes / 1024 / 1024);

    pool_mr_.emplace(cuda_mr, pool_bytes);
    tracker_.emplace(*pool_mr_);
  } else {
    tracker_.emplace(cuda_mr);
  }

  rmm::mr::set_current_device_resource(*tracker_);
  is_initialized_ = true;
}

size_t MemoryManager::get_available_device_memory() const {
  auto [free_bytes, total_bytes] = rmm::available_device_memory();
  if (!is_initialized_ || !use_pool_ || !tracker_.has_value() || !pool_mr_.has_value()) {
    return free_bytes;
  }

  // --- POOL STRATEGY ---
  // Available memory is unpooled CUDA free memory plus unused capacity inside
  // the RMM pool.
  size_t pool_total = pool_mr_->pool_size();
  size_t used = tracker_->get_allocated_bytes();
  size_t pool_free = (pool_total > used) ? (pool_total - used) : 0;
  size_t avail = free_bytes + pool_free;

  // Safety Buffer: 5% of TOTAL capacity (not just pool capacity)
  size_t safety_buffer = static_cast<size_t>(total_bytes * 0.05);

  return (avail > safety_buffer) ? (avail - safety_buffer) : 0;
}

size_t MemoryManager::get_available_host_memory() {
  return detail::get_free_physical_memory();
}
}  // namespace gpuspatial
