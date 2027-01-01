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
#include "gpuspatial/relate/distance.hpp"
#include "gpuspatial/relate/distance_engine.cuh"
#include "gpuspatial/utils/exception.hpp"
#include "gpuspatial/utils/logger.hpp"

#include "rmm/device_uvector.hpp"
#include "rmm/exec_policy.hpp"

#include <thrust/iterator/counting_iterator.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>

namespace gpuspatial {
namespace detail {
namespace dist_engine {

constexpr int kWarpSize = 32;
constexpr int kTier1BlockSize = 256;
constexpr int kTier2BlockSize = 256;  // 8 warps per block
constexpr int kTier3BlockSize = 256;  // 1 block per large pair
constexpr int kTileSegs = kTier3BlockSize;

template <typename SCALAR_T>
DEV_HOST_INLINE SCALAR_T inf_distance() {
  return std::numeric_limits<SCALAR_T>::infinity();
}

template <typename T>
struct is_point : std::false_type {};
template <typename S, int D>
struct is_point<Point<S, D>> : std::true_type {};

template <typename T>
struct is_multi_point : std::false_type {};
template <typename P>
struct is_multi_point<MultiPoint<P>> : std::true_type {};

template <typename T>
struct is_multi_line : std::false_type {};
template <typename P, typename I>
struct is_multi_line<MultiLineString<P, I>> : std::true_type {};

template <typename T>
struct is_multi_poly : std::false_type {};
template <typename P, typename I>
struct is_multi_poly<MultiPolygon<P, I>> : std::true_type {};

// ============================================================================
// Section 1: Warp & Block Reduction Primitives
// ============================================================================

template <typename SCALAR_T>
__device__ __forceinline__ SCALAR_T warp_reduce_min(SCALAR_T val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    SCALAR_T other = __shfl_down_sync(0xffffffffu, val, offset);
    val = std::fmin(val, other);
  }
  return val;
}

__device__ __forceinline__ int warp_reduce_sum(int val) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

template <typename SCALAR_T>
__device__ __forceinline__ SCALAR_T block_reduce_min(SCALAR_T val,
                                                     SCALAR_T* s_warp_vals) {
  int lane = threadIdx.x & (kWarpSize - 1);
  int warp_id = threadIdx.x / kWarpSize;
  int num_warps = blockDim.x / kWarpSize;

  val = warp_reduce_min(val);
  if (lane == 0) s_warp_vals[warp_id] = val;
  __syncthreads();

  SCALAR_T res = inf_distance<SCALAR_T>();
  if (warp_id == 0) {
    if (lane < num_warps) res = s_warp_vals[lane];
    res = warp_reduce_min(res);
  }
  if (threadIdx.x == 0) s_warp_vals[0] = res;
  __syncthreads();
  return s_warp_vals[0];
}

__device__ __forceinline__ int block_reduce_sum(int val, int* s_warp_vals) {
  int lane = threadIdx.x & (kWarpSize - 1);
  int warp_id = threadIdx.x / kWarpSize;
  int num_warps = blockDim.x / kWarpSize;

  val = warp_reduce_sum(val);
  if (lane == 0) s_warp_vals[warp_id] = val;
  __syncthreads();

  int res = 0;
  if (warp_id == 0) {
    if (lane < num_warps) res = s_warp_vals[lane];
    res = warp_reduce_sum(res);
  }
  if (threadIdx.x == 0) s_warp_vals[0] = res;
  __syncthreads();
  return s_warp_vals[0];
}

// Broadcast a POINT_T from `src_lane` across the warp via registers.
template <typename POINT_T>
__device__ __forceinline__ POINT_T warp_broadcast_point(const POINT_T& pt, int src_lane) {
  using scalar_t = typename POINT_T::scalar_t;
  POINT_T out;
  if constexpr (std::is_same_v<scalar_t, double>) {
    double x = __shfl_sync(0xffffffffu, pt.x(), src_lane);
    double y = __shfl_sync(0xffffffffu, pt.y(), src_lane);
    out.set_coordinate(0, x);
    out.set_coordinate(1, y);
  } else {
    float x = __shfl_sync(0xffffffffu, pt.x(), src_lane);
    float y = __shfl_sync(0xffffffffu, pt.y(), src_lane);
    out.set_coordinate(0, x);
    out.set_coordinate(1, y);
  }
  return out;
}

// ============================================================================
// Section 2: O(1) Geometry Element Count (No Vertex Reads)
// ============================================================================

template <typename POINT_T, typename INDEX_T>
__device__ __forceinline__ uint32_t geom_elem_count(
    const PointArrayView<POINT_T, INDEX_T>&, INDEX_T) {
  return 1u;
}

template <typename POINT_T, typename INDEX_T>
__device__ __forceinline__ uint32_t geom_elem_count(
    const MultiPointArrayView<POINT_T, INDEX_T>& view, INDEX_T id) {
  const auto& ps = view.get_prefix_sum();
  return static_cast<uint32_t>(ps[id + 1] - ps[id]);
}

template <typename POINT_T, typename INDEX_T>
__device__ __forceinline__ uint32_t geom_elem_count(
    const LineStringArrayView<POINT_T, INDEX_T>& view, INDEX_T id) {
  const auto& ps = view.get_prefix_sum();
  INDEX_T n = ps[id + 1] - ps[id];
  return (n > 1) ? static_cast<uint32_t>(n - 1) : 0u;
}

template <typename POINT_T, typename INDEX_T>
__device__ __forceinline__ uint32_t geom_elem_count(
    const MultiLineStringArrayView<POINT_T, INDEX_T>& view, INDEX_T id) {
  const auto& ps_g = view.get_prefix_sum_geoms();
  const auto& ps_p = view.get_prefix_sum_parts();
  return static_cast<uint32_t>(ps_p[ps_g[id + 1]] - ps_p[ps_g[id]]);
}

template <typename POINT_T, typename INDEX_T>
__device__ __forceinline__ uint32_t geom_elem_count(
    const PolygonArrayView<POINT_T, INDEX_T>& view, INDEX_T id) {
  const auto& ps_p = view.get_prefix_sum_polygons();
  const auto& ps_r = view.get_prefix_sum_rings();
  return static_cast<uint32_t>(ps_r[ps_p[id + 1]] - ps_r[ps_p[id]]);
}

template <typename POINT_T, typename INDEX_T>
__device__ __forceinline__ uint32_t geom_elem_count(
    const MultiPolygonArrayView<POINT_T, INDEX_T>& view, INDEX_T id) {
  const auto& ps_g = view.get_prefix_sum_geoms();
  const auto& ps_p = view.get_prefix_sum_parts();
  const auto& ps_r = view.get_prefix_sum_rings();
  return static_cast<uint32_t>(ps_r[ps_p[ps_g[id + 1]]] - ps_r[ps_p[ps_g[id]]]);
}

template <typename POINT_T, typename INDEX_T>
__device__ __forceinline__ uint32_t geom_elem_count(
    const GeometryCollectionArrayView<POINT_T, INDEX_T>& view, INDEX_T id) {
  // Use 1-thread fallback for GeometryCollection pairs (keep work = 1 -> Tier 1).
  (void)view;
  (void)id;
  return 1u;
}

// ============================================================================
// Section 3: Warp-Cooperative Coalesced Distance Primitives (32 threads / pair)
// ============================================================================

// Conservative FP32 point-to-segment-AABB lower bound.
// Returns true if point p and segment (p1, p2) are guaranteed farther apart than
// `best_dist_sq_upper` (safe to skip exact FP64 point_segment_distance_sq).
template <typename POINT_T>
__device__ __forceinline__ bool point_seg_aabb_can_prune(float px, float py,
                                                         const POINT_T& p1,
                                                         const POINT_T& p2,
                                                         float best_dist_sq_upper) {
  float x1 = static_cast<float>(p1.x()), x2 = static_cast<float>(p2.x());
  float y1 = static_cast<float>(p1.y()), y2 = static_cast<float>(p2.y());
  float min_x = fminf(x1, x2), max_x = fmaxf(x1, x2);
  float min_y = fminf(y1, y2), max_y = fmaxf(y1, y2);
  float dx = fmaxf(0.0f, fmaxf(min_x - px, px - max_x));
  float dy = fmaxf(0.0f, fmaxf(min_y - py, py - max_y));
  return (dx * dx + dy * dy) > best_dist_sq_upper;
}

// Fast FP32 conservative segment-AABB lower bound.
// Returns true if segment A and segment B are guaranteed farther apart than
// `best_dist_sq_upper` (safe to skip exact FP64 segment_segment_distance_sq).
__device__ __forceinline__ bool aabb_aabb_can_prune(float a_min_x, float a_max_x,
                                                    float a_min_y, float a_max_y,
                                                    float b_min_x, float b_max_x,
                                                    float b_min_y, float b_max_y,
                                                    float best_dist_sq_upper) {
  float dx = fmaxf(0.0f, fmaxf(a_min_x - b_max_x, b_min_x - a_max_x));
  float dy = fmaxf(0.0f, fmaxf(a_min_y - b_max_y, b_min_y - a_max_y));
  return (dx * dx + dy * dy) > best_dist_sq_upper;
}

// Single coalesced pass over a LinearRing computing PointLocation and optionally min dist_sq.
// All 32 lanes receive identical return values and out_min_dist_sq.
template <bool COMPUTE_DIST, typename POINT_T>
__device__ PointLocation warp_ring_locate_and_distance_sq(
    const LinearRing<POINT_T>& ring, const POINT_T& p,
    typename POINT_T::scalar_t& out_min_dist_sq) {
  using scalar_t = typename POINT_T::scalar_t;
  int lane = threadIdx.x & (kWarpSize - 1);
  size_t n_segs = ring.num_segments();
  if (n_segs == 0) {
    out_min_dist_sq = inf_distance<scalar_t>();
    return PointLocation::kOutside;
  }

  scalar_t local_min = inf_distance<scalar_t>();
  float local_min_upper = std::numeric_limits<float>::infinity();
  int local_wn = 0;
  bool on_boundary = false;
  scalar_t py = p.y();
  float px_f = static_cast<float>(p.x());
  float py_f = static_cast<float>(p.y());

  for (size_t i = lane; i < n_segs; i += kWarpSize) {
    const auto& p1 = ring.get_point(i);
    const auto& p2 = ring.get_point(i + 1);

    if constexpr (COMPUTE_DIST) {
      if (!point_seg_aabb_can_prune(px_f, py_f, p1, p2, local_min_upper)) {
        scalar_t d_sq = LineSegment<POINT_T>(p1, p2).distance_sq(p);
        if (d_sq < local_min) {
          local_min = d_sq;
          local_min_upper = static_cast<float>(d_sq) * 1.001f + 1e-5f;
        }
      }
    }

    if (p1 == p2) {
      if (p == p1) on_boundary = true;
      continue;
    }

    scalar_t y1 = p1.y();
    scalar_t y2 = p2.y();
    if ((y1 <= py && py <= y2) || (y2 <= py && py <= y1)) {
      LineSegment<POINT_T> seg(p1, p2);
      int side = seg.orientation(p);
      if (side == 0 && seg.point_in_bbox(p)) {
        on_boundary = true;
      }
      bool is_rising = (y1 <= py) && (py < y2) && (side == 1);
      bool is_falling = (y2 <= py) && (py < y1) && (side == -1);
      local_wn += static_cast<int>(is_rising) - static_cast<int>(is_falling);
    }
  }

  if (__any_sync(0xffffffffu, on_boundary)) {
    out_min_dist_sq = scalar_t{0};
    return PointLocation::kBoundary;
  }

  if constexpr (COMPUTE_DIST) {
    scalar_t min_d = warp_reduce_min(local_min);
    out_min_dist_sq = __shfl_sync(0xffffffffu, min_d, 0);
  }
  int total_wn = warp_reduce_sum(local_wn);
  total_wn = __shfl_sync(0xffffffffu, total_wn, 0);
  return (total_wn == 0) ? PointLocation::kOutside : PointLocation::kInside;
}

template <typename POINT_T, typename INDEX_T>
__device__ typename POINT_T::scalar_t warp_point_poly_distance_sq(
    const POINT_T& p, const Polygon<POINT_T, INDEX_T>& poly) {
  using scalar_t = typename POINT_T::scalar_t;
  if (p.empty() || poly.empty()) return inf_distance<scalar_t>();
  scalar_t ext_dist_sq = inf_distance<scalar_t>();
  PointLocation ext_loc =
      warp_ring_locate_and_distance_sq<true>(poly.get_ring(0), p, ext_dist_sq);
  if (ext_loc == PointLocation::kBoundary) return scalar_t{0};
  if (ext_loc == PointLocation::kOutside) return ext_dist_sq;

  for (size_t r = 1; r < poly.num_rings(); ++r) {
    auto hole = poly.get_ring(r);
    if (hole.empty()) continue;
    scalar_t hole_dist_sq = inf_distance<scalar_t>();
    PointLocation hole_loc =
        warp_ring_locate_and_distance_sq<true>(hole, p, hole_dist_sq);
    if (hole_loc == PointLocation::kBoundary) return scalar_t{0};
    if (hole_loc == PointLocation::kInside) return hole_dist_sq;
  }
  return scalar_t{0};
}

template <typename POINT_T, typename INDEX_T>
__device__ PointLocation warp_poly_locate_point(const Polygon<POINT_T, INDEX_T>& poly,
                                                const POINT_T& p) {
  using scalar_t = typename POINT_T::scalar_t;
  if (p.empty() || poly.empty()) return PointLocation::kOutside;
  scalar_t dummy = scalar_t{0};
  PointLocation ext_loc =
      warp_ring_locate_and_distance_sq<false>(poly.get_ring(0), p, dummy);
  if (ext_loc != PointLocation::kInside) return ext_loc;
  for (size_t r = 1; r < poly.num_rings(); ++r) {
    auto hole = poly.get_ring(r);
    if (hole.empty()) continue;
    PointLocation hloc = warp_ring_locate_and_distance_sq<false>(hole, p, dummy);
    if (hloc == PointLocation::kBoundary) return PointLocation::kBoundary;
    if (hloc == PointLocation::kInside) return PointLocation::kOutside;
  }
  return PointLocation::kInside;
}

template <typename POINT_T>
__device__ typename POINT_T::scalar_t warp_point_seg_array_distance_sq(
    const POINT_T& p, const POINT_T* verts, size_t n_segs) {
  using scalar_t = typename POINT_T::scalar_t;
  int lane = threadIdx.x & (kWarpSize - 1);
  scalar_t local_min = inf_distance<scalar_t>();
  float local_min_upper = std::numeric_limits<float>::infinity();
  float px_f = static_cast<float>(p.x());
  float py_f = static_cast<float>(p.y());
  for (size_t base = 0; base < n_segs; base += kWarpSize) {
    size_t i = base + lane;
    if (i < n_segs) {
      const auto& p1 = verts[i];
      const auto& p2 = verts[i + 1];
      if (!point_seg_aabb_can_prune(px_f, py_f, p1, p2, local_min_upper)) {
        scalar_t d_sq = LineSegment<POINT_T>(p1, p2).distance_sq(p);
        if (d_sq < local_min) {
          local_min = d_sq;
          local_min_upper = static_cast<float>(d_sq) * 1.001f + 1e-5f;
        }
      }
    }
    if (__any_sync(0xffffffffu, local_min == scalar_t{0})) return scalar_t{0};
  }
  scalar_t res = warp_reduce_min(local_min);
  return __shfl_sync(0xffffffffu, res, 0);
}

// Warp-tiled segment-array vs segment-array distance with coalesced vertex loads,
// FP32 AABB pruning, and register-shuffle reuse (32x32 warp tiles, zero shared memory).
template <typename POINT_T>
__device__ typename POINT_T::scalar_t warp_seg_seg_distance_sq(const POINT_T* v1,
                                                               size_t n_segs1,
                                                               const POINT_T* v2,
                                                               size_t n_segs2) {
  using scalar_t = typename POINT_T::scalar_t;
  // Always parallelize the longer segment array across the 32 warp lanes (v2)
  // and broadcast the shorter segment array via shuffle (v1) to maximize lane utilization.
  if (n_segs1 > n_segs2) {
    const POINT_T* tv = v1; v1 = v2; v2 = tv;
    size_t tn = n_segs1; n_segs1 = n_segs2; n_segs2 = tn;
  }

  int lane = threadIdx.x & (kWarpSize - 1);
  scalar_t local_min = inf_distance<scalar_t>();
  float local_min_upper = std::numeric_limits<float>::infinity();

  for (size_t i0 = 0; i0 < n_segs1; i0 += kWarpSize) {
    size_t tile1 = (i0 + kWarpSize < n_segs1) ? kWarpSize : (n_segs1 - i0);
    POINT_T a1{}, a2{};
    float a_min_x = 0.0f, a_max_x = 0.0f, a_min_y = 0.0f, a_max_y = 0.0f;
    if (lane < static_cast<int>(tile1)) {
      a1 = v1[i0 + lane];
      a2 = v1[i0 + lane + 1];
      float a1x = static_cast<float>(a1.x()), a2x = static_cast<float>(a2.x());
      float a1y = static_cast<float>(a1.y()), a2y = static_cast<float>(a2.y());
      a_min_x = fminf(a1x, a2x);
      a_max_x = fmaxf(a1x, a2x);
      a_min_y = fminf(a1y, a2y);
      a_max_y = fmaxf(a1y, a2y);
    }

    for (size_t j0 = 0; j0 < n_segs2; j0 += kWarpSize) {
      size_t tile2 = (j0 + kWarpSize < n_segs2) ? kWarpSize : (n_segs2 - j0);
      POINT_T b1{}, b2{};
      float b_min_x = 0.0f, b_max_x = 0.0f, b_min_y = 0.0f, b_max_y = 0.0f;
      bool active_b = (lane < static_cast<int>(tile2));
      if (active_b) {
        b1 = v2[j0 + lane];
        b2 = v2[j0 + lane + 1];
        float b1x = static_cast<float>(b1.x()), b2x = static_cast<float>(b2.x());
        float b1y = static_cast<float>(b1.y()), b2y = static_cast<float>(b2.y());
        b_min_x = fminf(b1x, b2x);
        b_max_x = fmaxf(b1x, b2x);
        b_min_y = fminf(b1y, b2y);
        b_max_y = fmaxf(b1y, b2y);
      }

      // Broadcast each segment of tile1 via shuffle while each lane holds its tile2 seg.
      for (int k = 0; k < static_cast<int>(tile1); ++k) {
        POINT_T sa1 = warp_broadcast_point(a1, k);
        POINT_T sa2 = warp_broadcast_point(a2, k);
        float sa_min_x = __shfl_sync(0xffffffffu, a_min_x, k);
        float sa_max_x = __shfl_sync(0xffffffffu, a_max_x, k);
        float sa_min_y = __shfl_sync(0xffffffffu, a_min_y, k);
        float sa_max_y = __shfl_sync(0xffffffffu, a_max_y, k);
        if (active_b && !aabb_aabb_can_prune(sa_min_x, sa_max_x, sa_min_y, sa_max_y,
                                             b_min_x, b_max_x, b_min_y, b_max_y,
                                             local_min_upper)) {
          scalar_t d_sq =
              LineSegment<POINT_T>(sa1, sa2).distance_sq(LineSegment<POINT_T>(b1, b2));
          if (d_sq < local_min) {
            local_min = d_sq;
            local_min_upper = static_cast<float>(d_sq) * 1.001f + 1e-5f;
          }
        }
      }
      if (__any_sync(0xffffffffu, local_min == scalar_t{0})) return scalar_t{0};
    }
  }
  scalar_t res = warp_reduce_min(local_min);
  return __shfl_sync(0xffffffffu, res, 0);
}

// Warp-level dispatcher for all non-GC geometry pairs.
template <typename G1, typename G2>
__device__ typename G1::point_t::scalar_t warp_distance_sq(const G1& g1, const G2& g2) {
  using scalar_t = typename G1::point_t::scalar_t;
  if constexpr (is_multi_point<G1>::value && is_point<G2>::value) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    int lane = threadIdx.x & (kWarpSize - 1);
    scalar_t local_min = inf_distance<scalar_t>();
    for (size_t i = lane; i < g1.num_points(); i += kWarpSize) {
      const auto& pt = g1.get_point(i);
      if (!pt.empty()) {
        local_min = std::fmin(local_min, pt.distance_sq(g2));
      }
    }
    return __shfl_sync(0xffffffffu, warp_reduce_min(local_min), 0);
  } else if constexpr (is_point<G1>::value && is_multi_point<G2>::value) {
    return warp_distance_sq(g2, g1);
  } else if constexpr (is_multi_point<G1>::value && is_multi_point<G2>::value) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    int lane = threadIdx.x & (kWarpSize - 1);
    scalar_t local_min = inf_distance<scalar_t>();
    size_t n1 = g1.num_points(), n2 = g2.num_points();
    for (size_t i = 0; i < n1; ++i) {
      const auto& p1 = g1.get_point(i);
      if (p1.empty()) continue;
      for (size_t j = lane; j < n2; j += kWarpSize) {
        const auto& p2 = g2.get_point(j);
        if (!p2.empty()) {
          local_min = std::fmin(local_min, p1.distance_sq(p2));
        }
      }
      if (__any_sync(0xffffffffu, local_min == scalar_t{0})) return scalar_t{0};
    }
    return __shfl_sync(0xffffffffu, warp_reduce_min(local_min), 0);
  } else if constexpr (is_multi_point<G1>::value) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    scalar_t best = inf_distance<scalar_t>();
    for (size_t i = 0; i < g1.num_points(); ++i) {
      const auto& pt = g1.get_point(i);
      if (pt.empty()) continue;
      best = std::fmin(best, warp_distance_sq(pt, g2));
      if (best == scalar_t{0}) return scalar_t{0};
    }
    return best;
  } else if constexpr (is_multi_point<G2>::value) {
    return warp_distance_sq(g2, g1);
  } else if constexpr (is_multi_line<G1>::value) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    scalar_t best = inf_distance<scalar_t>();
    for (size_t i = 0; i < g1.num_line_strings(); ++i) {
      auto ls = g1.get_line_string(i);
      if (ls.empty()) continue;
      best = std::fmin(best, warp_distance_sq(ls, g2));
      if (best == scalar_t{0}) return scalar_t{0};
    }
    return best;
  } else if constexpr (is_multi_line<G2>::value) {
    return warp_distance_sq(g2, g1);
  } else if constexpr (is_multi_poly<G1>::value) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    scalar_t best = inf_distance<scalar_t>();
    for (size_t i = 0; i < g1.num_polygons(); ++i) {
      auto poly = g1.get_polygon(i);
      if (poly.empty()) continue;
      best = std::fmin(best, warp_distance_sq(poly, g2));
      if (best == scalar_t{0}) return scalar_t{0};
    }
    return best;
  } else if constexpr (is_multi_poly<G2>::value) {
    return warp_distance_sq(g2, g1);
  } else if constexpr (is_point<G1>::value && is_point<G2>::value) {
    return g1.distance_sq(g2);
  } else if constexpr (is_point<G1>::value) {
    // G2 is LineString or Polygon
    if constexpr (std::is_same_v<G2, LineString<G1>>) {
      if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
      return warp_point_seg_array_distance_sq(g1, g2.get_vertices().data(),
                                              g2.num_segments());
    } else {
      return warp_point_poly_distance_sq(g1, g2);
    }
  } else if constexpr (is_point<G2>::value) {
    return warp_distance_sq(g2, g1);
  } else if constexpr (std::is_same_v<G1, LineString<typename G1::point_t>> &&
                       std::is_same_v<G2, LineString<typename G2::point_t>>) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    return warp_seg_seg_distance_sq(g1.get_vertices().data(), g1.num_segments(),
                                    g2.get_vertices().data(), g2.num_segments());
  } else if constexpr (std::is_same_v<G1, LineString<typename G1::point_t>>) {
    // LineString vs Polygon
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    if (warp_poly_locate_point(g2, g1.get_point(0)) != PointLocation::kOutside) {
      return scalar_t{0};
    }
    scalar_t best = inf_distance<scalar_t>();
    for (size_t r = 0; r < g2.num_rings(); ++r) {
      auto ring = g2.get_ring(r);
      if (ring.empty()) continue;
      best = std::fmin(best, warp_seg_seg_distance_sq(g1.get_vertices().data(),
                                                      g1.num_segments(),
                                                      &ring.get_point(0),
                                                      ring.num_segments()));
      if (best == scalar_t{0}) return scalar_t{0};
    }
    return best;
  } else if constexpr (std::is_same_v<G2, LineString<typename G2::point_t>>) {
    return warp_distance_sq(g2, g1);
  } else {
    // Polygon vs Polygon
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    if (warp_poly_locate_point(g2, g1.get_ring(0).get_point(0)) !=
        PointLocation::kOutside) {
      return scalar_t{0};
    }
    if (warp_poly_locate_point(g1, g2.get_ring(0).get_point(0)) !=
        PointLocation::kOutside) {
      return scalar_t{0};
    }
    scalar_t best = inf_distance<scalar_t>();
    for (size_t r1 = 0; r1 < g1.num_rings(); ++r1) {
      auto ring1 = g1.get_ring(r1);
      if (ring1.empty()) continue;
      for (size_t r2 = 0; r2 < g2.num_rings(); ++r2) {
        auto ring2 = g2.get_ring(r2);
        if (ring2.empty()) continue;
        best = std::fmin(best, warp_seg_seg_distance_sq(&ring1.get_point(0),
                                                        ring1.num_segments(),
                                                        &ring2.get_point(0),
                                                        ring2.num_segments()));
        if (best == scalar_t{0}) return scalar_t{0};
      }
    }
    return best;
  }
}

// ============================================================================
// Section 4: Block-Cooperative Shared-Memory Tiled Primitives (256 threads / pair)
// ============================================================================

template <typename POINT_T>
struct BlockSharedStorage {
  using scalar_t = typename POINT_T::scalar_t;
  POINT_T s_v1[kTileSegs + 1];
  POINT_T s_v2[kTileSegs + 1];
  float s_b_min_x[kTileSegs];
  float s_b_max_x[kTileSegs];
  float s_b_min_y[kTileSegs];
  float s_b_max_y[kTileSegs];
  float s_t2_bbox[4];
  scalar_t s_warp_val[kTier3BlockSize / kWarpSize];
  int s_warp_int[kTier3BlockSize / kWarpSize];
  uint32_t s_best_upper_u32;
  int s_flag;
};

template <bool COMPUTE_DIST, typename POINT_T>
__device__ PointLocation block_ring_locate_and_distance_sq(
    const LinearRing<POINT_T>& ring, const POINT_T& p,
    typename POINT_T::scalar_t& out_min_dist_sq, BlockSharedStorage<POINT_T>& smem) {
  using scalar_t = typename POINT_T::scalar_t;
  size_t n_segs = ring.num_segments();
  if (n_segs == 0) {
    out_min_dist_sq = inf_distance<scalar_t>();
    return PointLocation::kOutside;
  }

  if (threadIdx.x == 0) {
    smem.s_flag = 0;
    smem.s_best_upper_u32 = __float_as_uint(std::numeric_limits<float>::infinity());
  }
  __syncthreads();

  scalar_t local_min = inf_distance<scalar_t>();
  int local_wn = 0;
  scalar_t py = p.y();
  float px_f = static_cast<float>(p.x());
  float py_f = static_cast<float>(p.y());

  for (size_t i = threadIdx.x; i < n_segs; i += blockDim.x) {
    const auto& p1 = ring.get_point(i);
    const auto& p2 = ring.get_point(i + 1);

    if constexpr (COMPUTE_DIST) {
      float best_upper = __uint_as_float(smem.s_best_upper_u32);
      if (!point_seg_aabb_can_prune(px_f, py_f, p1, p2, best_upper)) {
        scalar_t d_sq = LineSegment<POINT_T>(p1, p2).distance_sq(p);
        if (d_sq < local_min) {
          local_min = d_sq;
          float cand_upper = static_cast<float>(d_sq) * 1.001f + 1e-5f;
          atomicMin(&smem.s_best_upper_u32, __float_as_uint(cand_upper));
        }
      }
    }

    if (p1 == p2) {
      if (p == p1) smem.s_flag = 1;
      continue;
    }

    scalar_t y1 = p1.y();
    scalar_t y2 = p2.y();
    if ((y1 <= py && py <= y2) || (y2 <= py && py <= y1)) {
      LineSegment<POINT_T> seg(p1, p2);
      int side = seg.orientation(p);
      if (side == 0 && seg.point_in_bbox(p)) {
        smem.s_flag = 1;
      }
      bool is_rising = (y1 <= py) && (py < y2) && (side == 1);
      bool is_falling = (y2 <= py) && (py < y1) && (side == -1);
      local_wn += static_cast<int>(is_rising) - static_cast<int>(is_falling);
    }
  }
  __syncthreads();

  if (smem.s_flag != 0) {
    out_min_dist_sq = scalar_t{0};
    return PointLocation::kBoundary;
  }

  if constexpr (COMPUTE_DIST) {
    out_min_dist_sq = block_reduce_min(local_min, smem.s_warp_val);
  }
  int total_wn = block_reduce_sum(local_wn, smem.s_warp_int);
  return (total_wn == 0) ? PointLocation::kOutside : PointLocation::kInside;
}

template <typename POINT_T, typename INDEX_T>
__device__ typename POINT_T::scalar_t block_point_poly_distance_sq(
    const POINT_T& p, const Polygon<POINT_T, INDEX_T>& poly,
    BlockSharedStorage<POINT_T>& smem) {
  using scalar_t = typename POINT_T::scalar_t;
  if (p.empty() || poly.empty()) return inf_distance<scalar_t>();
  scalar_t ext_dist_sq = inf_distance<scalar_t>();
  PointLocation ext_loc =
      block_ring_locate_and_distance_sq<true>(poly.get_ring(0), p, ext_dist_sq, smem);
  if (ext_loc == PointLocation::kBoundary) return scalar_t{0};
  if (ext_loc == PointLocation::kOutside) return ext_dist_sq;

  for (size_t r = 1; r < poly.num_rings(); ++r) {
    auto hole = poly.get_ring(r);
    if (hole.empty()) continue;
    scalar_t hole_dist_sq = inf_distance<scalar_t>();
    PointLocation hole_loc =
        block_ring_locate_and_distance_sq<true>(hole, p, hole_dist_sq, smem);
    if (hole_loc == PointLocation::kBoundary) return scalar_t{0};
    if (hole_loc == PointLocation::kInside) return hole_dist_sq;
  }
  return scalar_t{0};
}

template <typename POINT_T, typename INDEX_T>
__device__ PointLocation block_poly_locate_point(const Polygon<POINT_T, INDEX_T>& poly,
                                                 const POINT_T& p,
                                                 BlockSharedStorage<POINT_T>& smem) {
  using scalar_t = typename POINT_T::scalar_t;
  if (p.empty() || poly.empty()) return PointLocation::kOutside;
  scalar_t dummy = scalar_t{0};
  PointLocation ext_loc =
      block_ring_locate_and_distance_sq<false>(poly.get_ring(0), p, dummy, smem);
  if (ext_loc != PointLocation::kInside) return ext_loc;
  for (size_t r = 1; r < poly.num_rings(); ++r) {
    auto hole = poly.get_ring(r);
    if (hole.empty()) continue;
    PointLocation hloc = block_ring_locate_and_distance_sq<false>(hole, p, dummy, smem);
    if (hloc == PointLocation::kBoundary) return PointLocation::kBoundary;
    if (hloc == PointLocation::kInside) return PointLocation::kOutside;
  }
  return PointLocation::kInside;
}

template <typename POINT_T>
__device__ typename POINT_T::scalar_t block_point_seg_array_distance_sq(
    const POINT_T& p, const POINT_T* verts, size_t n_segs,
    BlockSharedStorage<POINT_T>& smem) {
  using scalar_t = typename POINT_T::scalar_t;
  if (threadIdx.x == 0) {
    smem.s_best_upper_u32 = __float_as_uint(std::numeric_limits<float>::infinity());
  }
  __syncthreads();

  scalar_t local_min = inf_distance<scalar_t>();
  float px_f = static_cast<float>(p.x());
  float py_f = static_cast<float>(p.y());
  for (size_t i = threadIdx.x; i < n_segs; i += blockDim.x) {
    const auto& p1 = verts[i];
    const auto& p2 = verts[i + 1];
    float best_upper = __uint_as_float(smem.s_best_upper_u32);
    if (!point_seg_aabb_can_prune(px_f, py_f, p1, p2, best_upper)) {
      scalar_t d_sq = LineSegment<POINT_T>(p1, p2).distance_sq(p);
      if (d_sq < local_min) {
        local_min = d_sq;
        float cand_upper = static_cast<float>(d_sq) * 1.001f + 1e-5f;
        atomicMin(&smem.s_best_upper_u32, __float_as_uint(cand_upper));
      }
    }
  }
  return block_reduce_min(local_min, smem.s_warp_val);
}

// 256x256 Shared-Memory Vertex-Tiled Segment-Segment Distance.
// Always parallelizes the longer ring (v1) across all 256 threads while caching the
// shorter ring (v2), its FP32 segment AABBs, and its tile-level AABB in shared memory.
// Shares the tightest distance upper bound block-wide via atomicMin for aggressive pruning.
template <typename POINT_T>
__device__ typename POINT_T::scalar_t block_seg_seg_distance_sq(
    const POINT_T* v1, size_t n_segs1, const POINT_T* v2, size_t n_segs2,
    BlockSharedStorage<POINT_T>& smem) {
  using scalar_t = typename POINT_T::scalar_t;
  if (n_segs1 < n_segs2) {
    const POINT_T* tv = v1; v1 = v2; v2 = tv;
    size_t tn = n_segs1; n_segs1 = n_segs2; n_segs2 = tn;
  }

  if (threadIdx.x == 0) {
    smem.s_flag = 0;
    smem.s_best_upper_u32 = __float_as_uint(std::numeric_limits<float>::infinity());
  }
  __syncthreads();

  scalar_t local_min = inf_distance<scalar_t>();

  // Outer loop over the shorter ring (v2) so small rings (e.g. buildings) load once.
  for (size_t j0 = 0; j0 < n_segs2; j0 += kTileSegs) {
    if (smem.s_flag != 0) break;
    size_t tile2 = (j0 + kTileSegs < n_segs2) ? kTileSegs : (n_segs2 - j0);
    if (threadIdx.x < tile2) {
      smem.s_v2[threadIdx.x] = v2[j0 + threadIdx.x];
    }
    if (threadIdx.x == 0) {
      smem.s_v2[tile2] = v2[j0 + tile2];
    }
    __syncthreads();

    if (threadIdx.x < tile2) {
      float b1x = static_cast<float>(smem.s_v2[threadIdx.x].x());
      float b2x = static_cast<float>(smem.s_v2[threadIdx.x + 1].x());
      float b1y = static_cast<float>(smem.s_v2[threadIdx.x].y());
      float b2y = static_cast<float>(smem.s_v2[threadIdx.x + 1].y());
      smem.s_b_min_x[threadIdx.x] = fminf(b1x, b2x);
      smem.s_b_max_x[threadIdx.x] = fmaxf(b1x, b2x);
      smem.s_b_min_y[threadIdx.x] = fminf(b1y, b2y);
      smem.s_b_max_y[threadIdx.x] = fmaxf(b1y, b2y);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      float t_min_x = smem.s_b_min_x[0], t_max_x = smem.s_b_max_x[0];
      float t_min_y = smem.s_b_min_y[0], t_max_y = smem.s_b_max_y[0];
      for (size_t k = 1; k < tile2; ++k) {
        t_min_x = fminf(t_min_x, smem.s_b_min_x[k]);
        t_max_x = fmaxf(t_max_x, smem.s_b_max_x[k]);
        t_min_y = fminf(t_min_y, smem.s_b_min_y[k]);
        t_max_y = fmaxf(t_max_y, smem.s_b_max_y[k]);
      }
      smem.s_t2_bbox[0] = t_min_x;
      smem.s_t2_bbox[1] = t_max_x;
      smem.s_t2_bbox[2] = t_min_y;
      smem.s_t2_bbox[3] = t_max_y;
    }
    __syncthreads();

    const float t2_min_x = smem.s_t2_bbox[0];
    const float t2_max_x = smem.s_t2_bbox[1];
    const float t2_min_y = smem.s_t2_bbox[2];
    const float t2_max_y = smem.s_t2_bbox[3];

    // Inner loop streams the longer ring (v1) directly from L1 cache with zero barriers.
    for (size_t i = threadIdx.x; i < n_segs1; i += blockDim.x) {
      if (smem.s_flag != 0) break;
      POINT_T a1 = v1[i];
      POINT_T a2 = v1[i + 1];
      float a1x = static_cast<float>(a1.x()), a2x = static_cast<float>(a2.x());
      float a1y = static_cast<float>(a1.y()), a2y = static_cast<float>(a2.y());
      float a_min_x = fminf(a1x, a2x), a_max_x = fmaxf(a1x, a2x);
      float a_min_y = fminf(a1y, a2y), a_max_y = fmaxf(a1y, a2y);

      float best_upper = __uint_as_float(smem.s_best_upper_u32);
      if (aabb_aabb_can_prune(a_min_x, a_max_x, a_min_y, a_max_y, t2_min_x, t2_max_x,
                              t2_min_y, t2_max_y, best_upper)) {
        continue;
      }

      for (size_t k = 0; k < tile2; ++k) {
        if (aabb_aabb_can_prune(a_min_x, a_max_x, a_min_y, a_max_y,
                                smem.s_b_min_x[k], smem.s_b_max_x[k],
                                smem.s_b_min_y[k], smem.s_b_max_y[k], best_upper)) {
          continue;
        }
        scalar_t d_sq = LineSegment<POINT_T>(a1, a2).distance_sq(
            LineSegment<POINT_T>(smem.s_v2[k], smem.s_v2[k + 1]));
        if (d_sq < local_min) {
          local_min = d_sq;
          if (d_sq == scalar_t{0}) {
            smem.s_flag = 1;
            atomicMin(&smem.s_best_upper_u32, 0u);
            break;
          }
          best_upper = static_cast<float>(d_sq) * 1.001f + 1e-5f;
          atomicMin(&smem.s_best_upper_u32, __float_as_uint(best_upper));
        }
      }
    }
    __syncthreads();
  }

  if (smem.s_flag != 0) return scalar_t{0};
  return block_reduce_min(local_min, smem.s_warp_val);
}

template <typename G1, typename G2, typename POINT_T>
__device__ typename POINT_T::scalar_t block_distance_sq(
    const G1& g1, const G2& g2, BlockSharedStorage<POINT_T>& smem) {
  using scalar_t = typename POINT_T::scalar_t;
  if constexpr (is_multi_point<G1>::value && is_point<G2>::value) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    scalar_t local_min = inf_distance<scalar_t>();
    for (size_t i = threadIdx.x; i < g1.num_points(); i += blockDim.x) {
      const auto& pt = g1.get_point(i);
      if (!pt.empty()) {
        local_min = std::fmin(local_min, pt.distance_sq(g2));
      }
    }
    return block_reduce_min(local_min, smem.s_warp_val);
  } else if constexpr (is_point<G1>::value && is_multi_point<G2>::value) {
    return block_distance_sq(g2, g1, smem);
  } else if constexpr (is_multi_point<G1>::value && is_multi_point<G2>::value) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    size_t n1 = g1.num_points(), n2 = g2.num_points();
    scalar_t local_min = inf_distance<scalar_t>();
    for (size_t i0 = 0; i0 < n1; i0 += kTileSegs) {
      size_t t1 = (i0 + kTileSegs < n1) ? kTileSegs : (n1 - i0);
      if (threadIdx.x < t1) smem.s_v1[threadIdx.x] = g1.get_point(i0 + threadIdx.x);
      __syncthreads();
      bool active = (threadIdx.x < t1) && !smem.s_v1[threadIdx.x].empty();
      POINT_T p1 = active ? smem.s_v1[threadIdx.x] : POINT_T{};
      for (size_t j0 = 0; j0 < n2; j0 += kTileSegs) {
        size_t t2 = (j0 + kTileSegs < n2) ? kTileSegs : (n2 - j0);
        if (threadIdx.x < t2) smem.s_v2[threadIdx.x] = g2.get_point(j0 + threadIdx.x);
        __syncthreads();
        if (active) {
          for (size_t k = 0; k < t2; ++k) {
            if (!smem.s_v2[k].empty()) {
              local_min = std::fmin(local_min, p1.distance_sq(smem.s_v2[k]));
            }
          }
        }
        __syncthreads();
      }
    }
    return block_reduce_min(local_min, smem.s_warp_val);
  } else if constexpr (is_multi_point<G1>::value) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    scalar_t best = inf_distance<scalar_t>();
    for (size_t i = 0; i < g1.num_points(); ++i) {
      const auto& pt = g1.get_point(i);
      if (pt.empty()) continue;
      best = std::fmin(best, block_distance_sq(pt, g2, smem));
      if (best == scalar_t{0}) return scalar_t{0};
    }
    return best;
  } else if constexpr (is_multi_point<G2>::value) {
    return block_distance_sq(g2, g1, smem);
  } else if constexpr (is_multi_line<G1>::value) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    scalar_t best = inf_distance<scalar_t>();
    for (size_t i = 0; i < g1.num_line_strings(); ++i) {
      auto ls = g1.get_line_string(i);
      if (ls.empty()) continue;
      best = std::fmin(best, block_distance_sq(ls, g2, smem));
      if (best == scalar_t{0}) return scalar_t{0};
    }
    return best;
  } else if constexpr (is_multi_line<G2>::value) {
    return block_distance_sq(g2, g1, smem);
  } else if constexpr (is_multi_poly<G1>::value) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    scalar_t best = inf_distance<scalar_t>();
    for (size_t i = 0; i < g1.num_polygons(); ++i) {
      auto poly = g1.get_polygon(i);
      if (poly.empty()) continue;
      best = std::fmin(best, block_distance_sq(poly, g2, smem));
      if (best == scalar_t{0}) return scalar_t{0};
    }
    return best;
  } else if constexpr (is_multi_poly<G2>::value) {
    return block_distance_sq(g2, g1, smem);
  } else if constexpr (is_point<G1>::value && is_point<G2>::value) {
    return g1.distance_sq(g2);
  } else if constexpr (is_point<G1>::value) {
    if constexpr (std::is_same_v<G2, LineString<G1>>) {
      if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
      return block_point_seg_array_distance_sq(g1, g2.get_vertices().data(),
                                               g2.num_segments(), smem);
    } else {
      return block_point_poly_distance_sq(g1, g2, smem);
    }
  } else if constexpr (is_point<G2>::value) {
    return block_distance_sq(g2, g1, smem);
  } else if constexpr (std::is_same_v<G1, LineString<typename G1::point_t>> &&
                       std::is_same_v<G2, LineString<typename G2::point_t>>) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    return block_seg_seg_distance_sq(g1.get_vertices().data(), g1.num_segments(),
                                     g2.get_vertices().data(), g2.num_segments(), smem);
  } else if constexpr (std::is_same_v<G1, LineString<typename G1::point_t>>) {
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    if (block_poly_locate_point(g2, g1.get_point(0), smem) != PointLocation::kOutside) {
      return scalar_t{0};
    }
    scalar_t best = inf_distance<scalar_t>();
    for (size_t r = 0; r < g2.num_rings(); ++r) {
      auto ring = g2.get_ring(r);
      if (ring.empty()) continue;
      best = std::fmin(best, block_seg_seg_distance_sq(g1.get_vertices().data(),
                                                       g1.num_segments(),
                                                       &ring.get_point(0),
                                                       ring.num_segments(), smem));
      if (best == scalar_t{0}) return scalar_t{0};
    }
    return best;
  } else if constexpr (std::is_same_v<G2, LineString<typename G2::point_t>>) {
    return block_distance_sq(g2, g1, smem);
  } else {
    // Polygon vs Polygon
    if (g1.empty() || g2.empty()) return inf_distance<scalar_t>();
    if (block_poly_locate_point(g2, g1.get_ring(0).get_point(0), smem) !=
        PointLocation::kOutside) {
      return scalar_t{0};
    }
    if (block_poly_locate_point(g1, g2.get_ring(0).get_point(0), smem) !=
        PointLocation::kOutside) {
      return scalar_t{0};
    }
    scalar_t best = inf_distance<scalar_t>();
    for (size_t r1 = 0; r1 < g1.num_rings(); ++r1) {
      auto ring1 = g1.get_ring(r1);
      if (ring1.empty()) continue;
      for (size_t r2 = 0; r2 < g2.num_rings(); ++r2) {
        auto ring2 = g2.get_ring(r2);
        if (ring2.empty()) continue;
        best = std::fmin(best, block_seg_seg_distance_sq(&ring1.get_point(0),
                                                         ring1.num_segments(),
                                                         &ring2.get_point(0),
                                                         ring2.num_segments(), smem));
        if (best == scalar_t{0}) return scalar_t{0};
      }
    }
    return best;
  }
}

// ============================================================================
// Section 5: Classification, Partitioning & Three-Tier Distance Kernels
// ============================================================================

template <typename VIEW1_T, typename VIEW2_T, typename INDEX_T>
__global__ void ClassifyWorkKernel(VIEW1_T view1, VIEW2_T view2, const INDEX_T* ids1,
                                   const INDEX_T* ids2, size_t n_pairs,
                                   uint64_t warp_thresh, uint64_t block_thresh,
                                   uint8_t* pair_tiers, uint32_t* tier_counts) {
  __shared__ uint32_t s_counts[3];
  if (threadIdx.x < 3) s_counts[threadIdx.x] = 0;
  __syncthreads();

  size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int tier = -1;
  if (k < n_pairs) {
    INDEX_T id1 = ids1 ? ids1[k] : static_cast<INDEX_T>(k);
    INDEX_T id2 = ids2 ? ids2[k] : static_cast<INDEX_T>(k);
    uint64_t w = static_cast<uint64_t>(geom_elem_count(view1, id1)) *
                 static_cast<uint64_t>(geom_elem_count(view2, id2));
    if (w >= block_thresh) {
      tier = 2;
    } else if (w >= warp_thresh) {
      tier = 1;
    } else {
      tier = 0;
    }
    pair_tiers[k] = static_cast<uint8_t>(tier);
    atomicAdd(&s_counts[tier], 1u);
  }
  __syncthreads();

  if (threadIdx.x < 3 && s_counts[threadIdx.x] > 0) {
    atomicAdd(&tier_counts[threadIdx.x], s_counts[threadIdx.x]);
  }
}

__global__ void PartitionWorkKernel(const uint8_t* pair_tiers, size_t n_pairs,
                                    uint32_t* t1_ids, uint32_t* t2_ids, uint32_t* t3_ids,
                                    uint32_t* cursors) {
  __shared__ uint32_t s_counts[3];
  __shared__ uint32_t s_base[3];
  if (threadIdx.x < 3) s_counts[threadIdx.x] = 0;
  __syncthreads();

  size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint8_t tier = 3;
  uint32_t pos = 0;
  if (k < n_pairs) {
    tier = pair_tiers[k];
    pos = atomicAdd(&s_counts[tier], 1u);
  }
  __syncthreads();

  if (threadIdx.x < 3 && s_counts[threadIdx.x] > 0) {
    s_base[threadIdx.x] = atomicAdd(&cursors[threadIdx.x], s_counts[threadIdx.x]);
  }
  __syncthreads();

  if (k < n_pairs) {
    uint32_t dst = s_base[tier] + pos;
    if (tier == 0) {
      t1_ids[dst] = static_cast<uint32_t>(k);
    } else if (tier == 1) {
      t2_ids[dst] = static_cast<uint32_t>(k);
    } else {
      t3_ids[dst] = static_cast<uint32_t>(k);
    }
  }
}

template <typename VIEW1_T, typename VIEW2_T, typename INDEX_T, typename SCALAR_T>
__global__ void DistanceDirectPointPairKernel(VIEW1_T view1, VIEW2_T view2,
                                              const INDEX_T* ids1, const INDEX_T* ids2,
                                              size_t n_pairs, SCALAR_T* out_dist) {
  size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= n_pairs) return;
  INDEX_T id1 = ids1 ? ids1[k] : static_cast<INDEX_T>(k);
  INDEX_T id2 = ids2 ? ids2[k] : static_cast<INDEX_T>(k);
  out_dist[k] = distance(view1[id1], view2[id2]);
}

template <typename VIEW1_T, typename VIEW2_T, typename INDEX_T, typename SCALAR_T>
__global__ void DistanceTier1ThreadKernel(VIEW1_T view1, VIEW2_T view2,
                                          const INDEX_T* ids1, const INDEX_T* ids2,
                                          const uint32_t* tier1_pairs, size_t n_tier1,
                                          SCALAR_T* out_dist) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_tier1) return;
  uint32_t k = tier1_pairs[idx];
  INDEX_T id1 = ids1 ? ids1[k] : static_cast<INDEX_T>(k);
  INDEX_T id2 = ids2 ? ids2[k] : static_cast<INDEX_T>(k);
  out_dist[k] = distance(view1[id1], view2[id2]);
}

template <typename VIEW1_T, typename VIEW2_T, typename INDEX_T, typename SCALAR_T>
__global__ void DistanceTier2WarpKernel(VIEW1_T view1, VIEW2_T view2, const INDEX_T* ids1,
                                        const INDEX_T* ids2, const uint32_t* tier2_pairs,
                                        size_t n_tier2, SCALAR_T* out_dist) {
  constexpr int kWarpsPerBlock = kTier2BlockSize / kWarpSize;
  int lane = threadIdx.x & (kWarpSize - 1);
  int warp_in_block = threadIdx.x / kWarpSize;
  size_t w_idx = static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
  if (w_idx >= n_tier2) return;

  uint32_t k = tier2_pairs[w_idx];
  INDEX_T id1 = ids1 ? ids1[k] : static_cast<INDEX_T>(k);
  INDEX_T id2 = ids2 ? ids2[k] : static_cast<INDEX_T>(k);
  SCALAR_T d_sq = warp_distance_sq(view1[id1], view2[id2]);
  if (lane == 0) {
    out_dist[k] = std::isinf(d_sq) ? d_sq : std::sqrt(d_sq);
  }
}

template <typename POINT_T, typename VIEW1_T, typename VIEW2_T, typename INDEX_T,
          typename SCALAR_T>
__global__ void DistanceTier3BlockKernel(VIEW1_T view1, VIEW2_T view2,
                                         const INDEX_T* ids1, const INDEX_T* ids2,
                                         const uint32_t* tier3_pairs, size_t n_tier3,
                                         SCALAR_T* out_dist) {
  if (blockIdx.x >= n_tier3) return;
  __shared__ BlockSharedStorage<POINT_T> smem;

  uint32_t k = tier3_pairs[blockIdx.x];
  INDEX_T id1 = ids1 ? ids1[k] : static_cast<INDEX_T>(k);
  INDEX_T id2 = ids2 ? ids2[k] : static_cast<INDEX_T>(k);
  SCALAR_T d_sq = block_distance_sq(view1[id1], view2[id2], smem);
  if (threadIdx.x == 0) {
    out_dist[k] = std::isinf(d_sq) ? d_sq : std::sqrt(d_sq);
  }
}

// ============================================================================
// Section 6: Typed Host Dispatcher
// ============================================================================

template <typename POINT_T, typename INDEX_T, typename VIEW1_T, typename VIEW2_T>
void RunThreeTierDistances(const rmm::cuda_stream_view& stream,
                           const typename DistanceEngine<POINT_T, INDEX_T>::Config& cfg,
                           const VIEW1_T& view1, const VIEW2_T& view2,
                           const INDEX_T* ids1, const INDEX_T* ids2, size_t n_pairs,
                           rmm::device_uvector<typename POINT_T::scalar_t>& distances) {
  distances.resize(n_pairs, stream);
  if (n_pairs == 0) return;

  // Fast path for Point-Point or GeometryCollection (single coalesced launch).
  constexpr bool kIsPointPoint =
      std::is_same_v<VIEW1_T, PointArrayView<POINT_T, INDEX_T>> &&
      std::is_same_v<VIEW2_T, PointArrayView<POINT_T, INDEX_T>>;
  constexpr bool kHasGC =
      std::is_same_v<VIEW1_T, GeometryCollectionArrayView<POINT_T, INDEX_T>> ||
      std::is_same_v<VIEW2_T, GeometryCollectionArrayView<POINT_T, INDEX_T>>;

  if constexpr (kIsPointPoint || kHasGC) {
    int grid = static_cast<int>((n_pairs + kTier1BlockSize - 1) / kTier1BlockSize);
    DistanceDirectPointPairKernel<<<grid, kTier1BlockSize, 0, stream>>>(
        view1, view2, ids1, ids2, n_pairs, distances.data());
    return;
  } else {
    // 1. Classify pairs into Tier 1 / Tier 2 / Tier 3 in O(1) per pair.
    rmm::device_uvector<uint8_t> pair_tiers(n_pairs, stream);
    rmm::device_uvector<uint32_t> d_tier_counts(3, stream);
    CUDA_CHECK(cudaMemsetAsync(d_tier_counts.data(), 0, 3 * sizeof(uint32_t), stream));

    int grid = static_cast<int>((n_pairs + kTier1BlockSize - 1) / kTier1BlockSize);
    ClassifyWorkKernel<<<grid, kTier1BlockSize, 0, stream>>>(
        view1, view2, ids1, ids2, n_pairs, cfg.warp_work_threshold,
        cfg.block_work_threshold, pair_tiers.data(), d_tier_counts.data());

    uint32_t h_counts[3] = {0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(h_counts, d_tier_counts.data(), 3 * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, stream));
    stream.synchronize();

    size_t n1 = h_counts[0], n2 = h_counts[1], n3 = h_counts[2];
    rmm::device_uvector<uint32_t> t1_ids(n1, stream);
    rmm::device_uvector<uint32_t> t2_ids(n2, stream);
    rmm::device_uvector<uint32_t> t3_ids(n3, stream);
    rmm::device_uvector<uint32_t> cursors(3, stream);
    CUDA_CHECK(cudaMemsetAsync(cursors.data(), 0, 3 * sizeof(uint32_t), stream));

    PartitionWorkKernel<<<grid, kTier1BlockSize, 0, stream>>>(
        pair_tiers.data(), n_pairs, t1_ids.data(), t2_ids.data(), t3_ids.data(),
        cursors.data());

    // 2. Launch non-empty tiers.
    if (n1 > 0) {
      int g1 = static_cast<int>((n1 + kTier1BlockSize - 1) / kTier1BlockSize);
      DistanceTier1ThreadKernel<<<g1, kTier1BlockSize, 0, stream>>>(
          view1, view2, ids1, ids2, t1_ids.data(), n1, distances.data());
    }
    if (n2 > 0) {
      constexpr int kWarpsPerBlock = kTier2BlockSize / kWarpSize;
      int g2 = static_cast<int>((n2 + kWarpsPerBlock - 1) / kWarpsPerBlock);
      DistanceTier2WarpKernel<<<g2, kTier2BlockSize, 0, stream>>>(
          view1, view2, ids1, ids2, t2_ids.data(), n2, distances.data());
    }
    if (n3 > 0) {
      DistanceTier3BlockKernel<POINT_T>
          <<<static_cast<uint32_t>(n3), kTier3BlockSize, 0, stream>>>(
              view1, view2, ids1, ids2, t3_ids.data(), n3, distances.data());
    }
  }
}

template <typename POINT_T, typename INDEX_T, typename VIEW1_T>
void DispatchSecond(const rmm::cuda_stream_view& stream,
                    const typename DistanceEngine<POINT_T, INDEX_T>::Config& cfg,
                    const VIEW1_T& view1,
                    const DeviceGeometries<POINT_T, INDEX_T>& geoms2, const INDEX_T* ids1,
                    const INDEX_T* ids2, size_t n_pairs,
                    rmm::device_uvector<typename POINT_T::scalar_t>& distances) {
  switch (geoms2.get_geometry_type()) {
    case GeometryType::kPoint:
      RunThreeTierDistances<POINT_T, INDEX_T>(
          stream, cfg, view1,
          geoms2.template GetGeometryArrayView<PointArrayView<POINT_T, INDEX_T>>(), ids1,
          ids2, n_pairs, distances);
      break;
    case GeometryType::kMultiPoint:
      RunThreeTierDistances<POINT_T, INDEX_T>(
          stream, cfg, view1,
          geoms2.template GetGeometryArrayView<MultiPointArrayView<POINT_T, INDEX_T>>(),
          ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kLineString:
      RunThreeTierDistances<POINT_T, INDEX_T>(
          stream, cfg, view1,
          geoms2.template GetGeometryArrayView<LineStringArrayView<POINT_T, INDEX_T>>(),
          ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kMultiLineString:
      RunThreeTierDistances<POINT_T, INDEX_T>(
          stream, cfg, view1,
          geoms2
              .template GetGeometryArrayView<MultiLineStringArrayView<POINT_T, INDEX_T>>(),
          ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kPolygon:
      RunThreeTierDistances<POINT_T, INDEX_T>(
          stream, cfg, view1,
          geoms2.template GetGeometryArrayView<PolygonArrayView<POINT_T, INDEX_T>>(),
          ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kMultiPolygon:
      RunThreeTierDistances<POINT_T, INDEX_T>(
          stream, cfg, view1,
          geoms2.template GetGeometryArrayView<MultiPolygonArrayView<POINT_T, INDEX_T>>(),
          ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kGeometryCollection:
      RunThreeTierDistances<POINT_T, INDEX_T>(
          stream, cfg, view1,
          geoms2.template GetGeometryArrayView<
              GeometryCollectionArrayView<POINT_T, INDEX_T>>(),
          ids1, ids2, n_pairs, distances);
      break;
    default:
      assert(false);
  }
}

template <typename POINT_T, typename INDEX_T>
void DispatchFirst(const rmm::cuda_stream_view& stream,
                   const typename DistanceEngine<POINT_T, INDEX_T>::Config& cfg,
                   const DeviceGeometries<POINT_T, INDEX_T>& geoms1,
                   const DeviceGeometries<POINT_T, INDEX_T>& geoms2, const INDEX_T* ids1,
                   const INDEX_T* ids2, size_t n_pairs,
                   rmm::device_uvector<typename POINT_T::scalar_t>& distances) {
  switch (geoms1.get_geometry_type()) {
    case GeometryType::kPoint:
      DispatchSecond<POINT_T, INDEX_T>(
          stream, cfg,
          geoms1.template GetGeometryArrayView<PointArrayView<POINT_T, INDEX_T>>(),
          geoms2, ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kMultiPoint:
      DispatchSecond<POINT_T, INDEX_T>(
          stream, cfg,
          geoms1.template GetGeometryArrayView<MultiPointArrayView<POINT_T, INDEX_T>>(),
          geoms2, ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kLineString:
      DispatchSecond<POINT_T, INDEX_T>(
          stream, cfg,
          geoms1.template GetGeometryArrayView<LineStringArrayView<POINT_T, INDEX_T>>(),
          geoms2, ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kMultiLineString:
      DispatchSecond<POINT_T, INDEX_T>(
          stream, cfg,
          geoms1
              .template GetGeometryArrayView<MultiLineStringArrayView<POINT_T, INDEX_T>>(),
          geoms2, ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kPolygon:
      DispatchSecond<POINT_T, INDEX_T>(
          stream, cfg,
          geoms1.template GetGeometryArrayView<PolygonArrayView<POINT_T, INDEX_T>>(),
          geoms2, ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kMultiPolygon:
      DispatchSecond<POINT_T, INDEX_T>(
          stream, cfg,
          geoms1.template GetGeometryArrayView<MultiPolygonArrayView<POINT_T, INDEX_T>>(),
          geoms2, ids1, ids2, n_pairs, distances);
      break;
    case GeometryType::kGeometryCollection:
      DispatchSecond<POINT_T, INDEX_T>(
          stream, cfg,
          geoms1.template GetGeometryArrayView<
              GeometryCollectionArrayView<POINT_T, INDEX_T>>(),
          geoms2, ids1, ids2, n_pairs, distances);
      break;
    default:
      assert(false);
  }
}

}  // namespace dist_engine
}  // namespace detail

template <typename POINT_T, typename INDEX_T>
void DistanceEngine<POINT_T, INDEX_T>::ComputeDistances(
    const rmm::cuda_stream_view& stream, const DeviceGeometries<POINT_T, INDEX_T>& geoms1,
    const DeviceGeometries<POINT_T, INDEX_T>& geoms2,
    rmm::device_uvector<scalar_t>& distances) const {
  assert(geoms1.num_features() == geoms2.num_features());
  detail::dist_engine::DispatchFirst<POINT_T, INDEX_T>(
      stream, config_, geoms1, geoms2, nullptr, nullptr, geoms1.num_features(),
      distances);
}

template <typename POINT_T, typename INDEX_T>
void DistanceEngine<POINT_T, INDEX_T>::ComputeDistances(
    const rmm::cuda_stream_view& stream, const DeviceGeometries<POINT_T, INDEX_T>& geoms1,
    const DeviceGeometries<POINT_T, INDEX_T>& geoms2, ArrayView<INDEX_T> ids1,
    ArrayView<INDEX_T> ids2, rmm::device_uvector<scalar_t>& distances) const {
  assert(ids1.size() == ids2.size());
  detail::dist_engine::DispatchFirst<POINT_T, INDEX_T>(
      stream, config_, geoms1, geoms2, ids1.data(), ids2.data(), ids1.size(), distances);
}

template class DistanceEngine<Point<double, 2>, uint32_t>;
template class DistanceEngine<Point<float, 2>, uint32_t>;
template class DistanceEngine<Point<double, 2>, uint64_t>;
template class DistanceEngine<Point<float, 2>, uint64_t>;

}  // namespace gpuspatial
