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

#include "gpuspatial/geom/ray_crossing_counter.hpp"
#include "gpuspatial/relate/intersection_matrix.hpp"
#include "gpuspatial/relate/segment_relate_ops.cuh"
#include "gpuspatial/rt/launch_parameters.cuh"
#include "gpuspatial/utils/cuda_utils.hpp"
#include "gpuspatial/utils/floating_point.hpp"
#include "gpuspatial/utils/helpers.cuh"
#include "shader_config.hpp"

#include <optix_device.h>
#include <type_traits>
#include <utility>

#ifndef DEV_INLINE
#define DEV_INLINE __device__ __forceinline__
#endif

namespace gpuspatial {
namespace detail {

enum { SURFACE_RAY_TYPE = 0, RAY_TYPE_COUNT };

template <typename PARAMS_T>
DEV_INLINE bool IsProbeEmpty(const PARAMS_T& params, uint32_t probe_idx) {
  return !params.probe_polygons.empty() ? params.probe_polygons[probe_idx].empty()
                                        : params.probe_multi_polygons[probe_idx].empty();
}

template <typename POINT_T, typename INDEX_T>
DEV_INLINE bool IsBVHEmpty(
    const LaunchParamsPolygonPolygonQuery<POINT_T, INDEX_T>& params, uint32_t bvh_idx) {
  return params.bvh_polygons[bvh_idx].empty();
}

template <typename POINT_T, typename INDEX_T>
DEV_INLINE bool IsBVHEmpty(
    const LaunchParamsMultiPolygonPolygonQuery<POINT_T, INDEX_T>& params,
    uint32_t bvh_idx) {
  return params.bvh_multi_polygons[bvh_idx].empty();
}

/**
 * Fast-path check for empty geometries in DE-9IM relate queries.
 * Inspects params to determine whether probe or BVH geometry is empty.
 * Sets the appropriate disjoint/empty intersection matrix and returns true if either
 * geometry is empty.
 */
template <typename PARAMS_T>
DEV_INLINE bool HandleEmptyGeometries(const PARAMS_T& params, uint32_t pair_idx,
                                      uint32_t thread_idx) {
  auto probe_idx = params.query_probe_ids[pair_idx];
  auto bvh_idx = params.query_bvh_ids[pair_idx];
  bool probe_empty = IsProbeEmpty(params, probe_idx);
  bool bvh_empty = IsBVHEmpty(params, bvh_idx);

  if (probe_empty || bvh_empty) {
    if (thread_idx == 0) {
      int im = IntersectionMatrix::EXTER_EXTER_2D;
      if (!probe_empty) {
        im |= IntersectionMatrix::INTER_EXTER_2D | IntersectionMatrix::BOUND_EXTER_1D;
      }
      if (!bvh_empty) {
        im |= IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D;
      }
      atomicOr(const_cast<int*>(&params.IMs[pair_idx]),
               params.transpose ? IntersectionMatrix::Transpose(im) : im);
    }
    return true;
  }
  return false;
}

/**
 * Checks bounding box disjointness between probe and BVH geometries.
 * If disjoint, populates the standard 5-bit disjoint DE-9IM matrix.
 * Otherwise, initializes EXTER_EXTER_2D.
 */
template <typename PARAMS_T, typename MBR_T>
DEV_INLINE bool HandleDisjointMBRs(const PARAMS_T& params, uint32_t pair_idx,
                                   uint32_t thread_idx, const MBR_T& probe_mbr,
                                   const MBR_T& bvh_mbr) {
  if (!probe_mbr.intersects(bvh_mbr)) {
    if (thread_idx == 0) {
      int im = IntersectionMatrix::INTER_EXTER_2D | IntersectionMatrix::BOUND_EXTER_1D |
               IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::EXTER_BOUND_1D |
               IntersectionMatrix::EXTER_EXTER_2D;
      atomicOr(const_cast<int*>(&params.IMs[pair_idx]),
               params.transpose ? IntersectionMatrix::Transpose(im) : im);
    }
    return true;
  }
  if (thread_idx == 0) {
    int base_im = IntersectionMatrix::EXTER_EXTER_2D;
    atomicOr(const_cast<int*>(&params.IMs[pair_idx]),
             params.transpose ? IntersectionMatrix::Transpose(base_im) : base_im);
  }
  return false;
}

/**
 * Checks whether the current accumulated DE-9IM matrix has reached a state where
 * all key boundary-interior / boundary-exterior interactions are established,
 * permitting an early exit from segment evaluation.
 */
DEV_INLINE bool ShouldEarlyExitRelate(int cur_im, bool transpose) {
  if (transpose) {
    return (cur_im & IntersectionMatrix::INTER_BOUND_2D) &&
           (cur_im & IntersectionMatrix::EXTER_BOUND_2D);
  } else {
    return (cur_im & IntersectionMatrix::BOUND_INTER_2D) &&
           (cur_im & IntersectionMatrix::BOUND_EXTER_2D) &&
           (cur_im & IntersectionMatrix::BOUND_BOUND_1D);
  }
}

template <typename PARAMS_T>
struct RelateIntersectionShaderImpl;

template <typename POINT_T, typename INDEX_T>
struct RelateIntersectionShaderImpl<LaunchParamsPolygonPolygonQuery<POINT_T, INDEX_T>> {
  DEV_INLINE static void execute(
      const LaunchParamsPolygonPolygonQuery<POINT_T, INDEX_T>& params) {
    using point_t = ShaderPointType;
    using scalar_t = typename point_t::scalar_t;
    auto aabb_id = optixGetPrimitiveIndex();
    uint32_t p0 = optixGetPayload_0();
    uint32_t p1 = optixGetPayload_1();

    bool is_seg_mode = (p0 & detail::RAY_MODE_SEG) != 0;
    auto hit_poly_idx = params.aabb_poly_ids[aabb_id];
    auto hit_ring_idx = params.aabb_ring_ids[aabb_id];
    const auto& vertex_offsets = params.aabb_vertex_offsets[aabb_id];

    if (!is_seg_mode) {
      uint32_t target_ring_idx = p0 & ~detail::RAY_MODE_SEG;
      uint32_t target_poly_idx = p1;
      if (hit_poly_idx != target_poly_idx || hit_ring_idx != target_ring_idx) {
        return;
      }
      auto ring = params.bvh_polygons[target_poly_idx].get_ring(target_ring_idx);

      uint32_t p3 = optixGetPayload_3();
      uint32_t crossing_count = detail::UnpackPIPCrossingCount(p3);
      uint32_t point_on_seg = detail::UnpackPIPPointOnSegment(p3);
      double px = detail::UnpackDouble(optixGetPayload_4(), optixGetPayload_5());
      double py = detail::UnpackDouble(optixGetPayload_6(), optixGetPayload_7());
      point_t q(static_cast<scalar_t>(px), static_cast<scalar_t>(py));

      RayCrossingCounter locator(crossing_count, point_on_seg);
      for (auto v_off = vertex_offsets.first; v_off < vertex_offsets.second; ++v_off) {
        const auto& v1 = ring.get_point(v_off);
        const auto& v2 = ring.get_point(v_off + 1);
        locator.countSegment(q, v1, v2);
      }

      uint32_t new_p3 = detail::PackPIPCrossingPayload(locator.get_crossing_count(),
                                                       locator.get_point_on_segment());
      optixSetPayload_3(new_p3);
    } else {
      uint32_t abs_v_idx = p0 & ~detail::RAY_MODE_SEG;
      uint32_t target_poly_idx = p1 & detail::BVH_GEOM_ID_MASK;
      if (hit_poly_idx != target_poly_idx) {
        return;
      }
      const auto& probe_verts = !params.probe_polygons.empty()
                                    ? params.probe_polygons.get_vertices()
                                    : params.probe_multi_polygons.get_vertices();
      auto ring = params.bvh_polygons[target_poly_idx].get_ring(hit_ring_idx);
      const auto& v1 = probe_verts[abs_v_idx];
      const auto& v2 = probe_verts[abs_v_idx + 1];

      uint32_t bb_flags = p1 & detail::SEG_FLAGS_MASK;
      double t_cur = detail::UnpackDouble(optixGetPayload_2(), optixGetPayload_3());
      double t_next = detail::UnpackDouble(optixGetPayload_4(), optixGetPayload_5());
      double t_collinear_end =
          detail::UnpackDouble(optixGetPayload_6(), optixGetPayload_7());

      for (auto v_off = vertex_offsets.first; v_off < vertex_offsets.second; ++v_off) {
        const auto& q1 = ring.get_point(v_off);
        const auto& q2 = ring.get_point(v_off + 1);
        detail::AnalyzeSegmentIntersection(v1, v2, q1, q2, t_cur, bb_flags, t_next,
                                           t_collinear_end);
      }

      optixSetPayload_1((bb_flags & detail::SEG_FLAGS_MASK) |
                        (target_poly_idx & detail::BVH_GEOM_ID_MASK));
      uint32_t next_hi, next_lo, col_hi, col_lo;
      detail::PackDouble(t_next, next_hi, next_lo);
      detail::PackDouble(t_collinear_end, col_hi, col_lo);
      optixSetPayload_4(next_hi);
      optixSetPayload_5(next_lo);
      optixSetPayload_6(col_hi);
      optixSetPayload_7(col_lo);
    }
  }
};

template <typename POINT_T, typename INDEX_T>
struct RelateIntersectionShaderImpl<
    LaunchParamsMultiPolygonPolygonQuery<POINT_T, INDEX_T>> {
  DEV_INLINE static void execute(
      const LaunchParamsMultiPolygonPolygonQuery<POINT_T, INDEX_T>& params) {
    using point_t = ShaderPointType;
    using scalar_t = typename point_t::scalar_t;
    auto aabb_id = optixGetPrimitiveIndex();
    uint32_t p0 = optixGetPayload_0();
    uint32_t p1 = optixGetPayload_1();

    bool is_seg_mode = (p0 & detail::RAY_MODE_SEG) != 0;
    auto hit_multi_poly_idx = params.aabb_multi_poly_ids[aabb_id];
    auto hit_part_idx = params.aabb_part_ids[aabb_id];
    auto hit_ring_idx = params.aabb_ring_ids[aabb_id];
    const auto& vertex_offsets = params.aabb_vertex_offsets[aabb_id];

    if (!is_seg_mode) {
      uint32_t target_ring_idx = p0 & ~detail::RAY_MODE_SEG;
      uint32_t target_multi_poly_idx = p1;
      uint32_t target_part_idx = optixGetPayload_2();
      if (hit_multi_poly_idx != target_multi_poly_idx ||
          hit_part_idx != target_part_idx || hit_ring_idx != target_ring_idx) {
        return;
      }
      auto ring = params.bvh_multi_polygons[target_multi_poly_idx]
                      .get_polygon(target_part_idx)
                      .get_ring(target_ring_idx);

      uint32_t p3 = optixGetPayload_3();
      uint32_t crossing_count = detail::UnpackPIPCrossingCount(p3);
      uint32_t point_on_seg = detail::UnpackPIPPointOnSegment(p3);
      double px = detail::UnpackDouble(optixGetPayload_4(), optixGetPayload_5());
      double py = detail::UnpackDouble(optixGetPayload_6(), optixGetPayload_7());
      point_t q(static_cast<scalar_t>(px), static_cast<scalar_t>(py));

      RayCrossingCounter locator(crossing_count, point_on_seg);
      for (auto v_off = vertex_offsets.first; v_off < vertex_offsets.second; ++v_off) {
        const auto& v1 = ring.get_point(v_off);
        const auto& v2 = ring.get_point(v_off + 1);
        locator.countSegment(q, v1, v2);
      }

      uint32_t new_p3 = detail::PackPIPCrossingPayload(locator.get_crossing_count(),
                                                       locator.get_point_on_segment());
      optixSetPayload_3(new_p3);
    } else {
      uint32_t abs_v_idx = p0 & ~detail::RAY_MODE_SEG;
      uint32_t reordered_mp_idx = p1 & detail::BVH_GEOM_ID_MASK;
      uint32_t target_multi_poly_idx = params.uniq_bvh_ids[reordered_mp_idx];
      uint32_t ray_z = static_cast<uint32_t>(optixGetWorldRayOrigin().z);
      uint32_t target_part_idx = ray_z - params.uniq_part_begins[reordered_mp_idx];

      if (hit_multi_poly_idx != target_multi_poly_idx ||
          hit_part_idx != target_part_idx) {
        return;
      }

      const auto& probe_verts = !params.probe_polygons.empty()
                                    ? params.probe_polygons.get_vertices()
                                    : params.probe_multi_polygons.get_vertices();
      auto ring = params.bvh_multi_polygons[target_multi_poly_idx]
                      .get_polygon(target_part_idx)
                      .get_ring(hit_ring_idx);
      const auto& v1 = probe_verts[abs_v_idx];
      const auto& v2 = probe_verts[abs_v_idx + 1];

      uint32_t bb_flags = p1 & detail::SEG_FLAGS_MASK;
      double t_cur = detail::UnpackDouble(optixGetPayload_2(), optixGetPayload_3());
      double t_next = detail::UnpackDouble(optixGetPayload_4(), optixGetPayload_5());
      double t_collinear_end =
          detail::UnpackDouble(optixGetPayload_6(), optixGetPayload_7());

      for (auto v_off = vertex_offsets.first; v_off < vertex_offsets.second; ++v_off) {
        const auto& q1 = ring.get_point(v_off);
        const auto& q2 = ring.get_point(v_off + 1);
        detail::AnalyzeSegmentIntersection(v1, v2, q1, q2, t_cur, bb_flags, t_next,
                                           t_collinear_end);
      }

      optixSetPayload_1((bb_flags & detail::SEG_FLAGS_MASK) |
                        (reordered_mp_idx & detail::BVH_GEOM_ID_MASK));
      uint32_t next_hi, next_lo, col_hi, col_lo;
      detail::PackDouble(t_next, next_hi, next_lo);
      detail::PackDouble(t_collinear_end, col_hi, col_lo);
      optixSetPayload_4(next_hi);
      optixSetPayload_5(next_lo);
      optixSetPayload_6(col_hi);
      optixSetPayload_7(col_lo);
    }
  }
};

/**
 * OptiX __intersection__ entrypoint dispatched via RelateIntersectionShaderImpl
 * specialization.
 */
template <typename PARAMS_T>
DEV_INLINE void RelateIntersectionShader(const PARAMS_T& params) {
  RelateIntersectionShaderImpl<PARAMS_T>::execute(params);
}

/**
 * Sweeps along a single probe segment [v1, v2] from t = 0 to t = 1, advancing from
 * event to event and testing intermediate open spans for point location against the BVH.
 * Guaranteed to terminate without infinite loops via the stagnation guard (t_next <=
 * t_cur + eps).
 */
template <typename POINT_T, typename TRACE_SEG_FN, typename LOCATE_PT_FN>
DEV_INLINE int SweepSegment(const POINT_T& v1, const POINT_T& v2, uint32_t abs_v_idx,
                            TRACE_SEG_FN&& trace_segment_fn,
                            LOCATE_PT_FN&& locate_point_fn) {
  using scalar_t = typename POINT_T::scalar_t;
  double dx = static_cast<double>(v2.x()) - static_cast<double>(v1.x());
  double dy = static_cast<double>(v2.y()) - static_cast<double>(v1.y());
  double L = fmax(fabs(dx), fabs(dy));
  float3 seg_dir =
      (L > 0.0) ? float3{static_cast<float>(dx / L), static_cast<float>(dy / L), 0.0f}
                : float3{1.0f, 0.0f, 0.0f};
  float seg_tmin = 0.0f;
  float seg_tmax = (L > 0.0) ? next_float_from_double(L, 1, 4) : 0.0f;

  double t_cur = 0.0;
  constexpr double eps = static_cast<double>(detail::ParamTolerance<scalar_t>());
  int seg_im = 0;

  while (t_cur < 1.0 - eps) {
    uint32_t bb_flags = 0;
    double t_next = 1.0;
    double t_collinear_end = t_cur;
    trace_segment_fn(seg_dir, seg_tmin, seg_tmax, abs_v_idx, t_cur, bb_flags, t_next,
                     t_collinear_end);

    if (bb_flags & detail::SEG_HIT_1D) {
      seg_im |= IntersectionMatrix::BOUND_BOUND_1D;
    } else if (bb_flags & detail::SEG_HIT_0D) {
      seg_im |= IntersectionMatrix::BOUND_BOUND_0D;
    }
    if (bb_flags & detail::SEG_PROPER_CROSS) {
      seg_im |= IntersectionMatrix::BOUND_INTER_1D | IntersectionMatrix::INTER_INTER_2D |
                IntersectionMatrix::EXTER_INTER_2D | IntersectionMatrix::BOUND_EXTER_1D |
                IntersectionMatrix::INTER_EXTER_2D | IntersectionMatrix::EXTER_EXTER_2D;
    }

    if ((bb_flags & detail::SEG_HIT_ANY) == 0 && t_cur == 0.0) {
      POINT_T mid(static_cast<scalar_t>(0.5 * (v1.x() + v2.x())),
                  static_cast<scalar_t>(0.5 * (v1.y() + v2.y())));
      PointLocation loc = locate_point_fn(mid);
      if (loc == PointLocation::kInside) {
        seg_im |= IntersectionMatrix::BOUND_INTER_1D |
                  IntersectionMatrix::INTER_INTER_2D | IntersectionMatrix::EXTER_INTER_2D;
      } else if (loc == PointLocation::kOutside) {
        seg_im |= IntersectionMatrix::BOUND_EXTER_1D |
                  IntersectionMatrix::INTER_EXTER_2D | IntersectionMatrix::EXTER_EXTER_2D;
      }
      break;
    }

    if (t_collinear_end > t_cur + eps) {
      t_cur = t_collinear_end;
      continue;
    }

    // Stagnation guard: if t_next cannot make forward progress,
    // break to avoid infinite loops due to floating-point precision.
    if (t_next <= t_cur + eps) {
      break;
    }

    double t_mid = 0.5 * (t_cur + t_next);
    POINT_T mid(static_cast<scalar_t>(static_cast<double>(v1.x()) + t_mid * dx),
                static_cast<scalar_t>(static_cast<double>(v1.y()) + t_mid * dy));
    PointLocation loc = locate_point_fn(mid);
    if (loc == PointLocation::kInside) {
      seg_im |= IntersectionMatrix::BOUND_INTER_1D | IntersectionMatrix::INTER_INTER_2D |
                IntersectionMatrix::EXTER_INTER_2D;
    } else if (loc == PointLocation::kOutside) {
      seg_im |= IntersectionMatrix::BOUND_EXTER_1D | IntersectionMatrix::INTER_EXTER_2D |
                IntersectionMatrix::EXTER_EXTER_2D;
    }
    t_cur = t_next;
  }

  return seg_im;
}

/**
 * Tests segment envelope against BVH MBR, runs SweepSegment, and accumulates results.
 */
template <typename POINT_T, typename PARAMS_T, typename TRACE_SEG_FN,
          typename LOCATE_PT_FN>
DEV_INLINE void EvaluateSegmentAndAccumulate(const POINT_T& v1, const POINT_T& v2,
                                             uint32_t abs_v_idx, float bvh_min_x,
                                             float bvh_max_x, float bvh_min_y,
                                             float bvh_max_y, const PARAMS_T& params,
                                             uint32_t pair_idx, int& local_im,
                                             TRACE_SEG_FN&& trace_seg_fn,
                                             LOCATE_PT_FN&& locate_point_fn) {
  if (v1 == v2) return;

  float seg_min_x = fminf(static_cast<float>(v1.x()), static_cast<float>(v2.x()));
  float seg_max_x = fmaxf(static_cast<float>(v1.x()), static_cast<float>(v2.x()));
  float seg_min_y = fminf(static_cast<float>(v1.y()), static_cast<float>(v2.y()));
  float seg_max_y = fmaxf(static_cast<float>(v1.y()), static_cast<float>(v2.y()));
  if (seg_max_x < bvh_min_x || seg_min_x > bvh_max_x || seg_max_y < bvh_min_y ||
      seg_min_y > bvh_max_y) {
    local_im |= IntersectionMatrix::BOUND_EXTER_1D | IntersectionMatrix::INTER_EXTER_2D |
                IntersectionMatrix::EXTER_EXTER_2D;
    return;
  }

  int seg_im = SweepSegment(v1, v2, abs_v_idx, trace_seg_fn, locate_point_fn);

  if (seg_im != 0) {
    local_im |= seg_im;
    if (seg_im &
        (IntersectionMatrix::BOUND_INTER_1D | IntersectionMatrix::BOUND_BOUND_1D)) {
      atomicOr(const_cast<int*>(&params.IMs[pair_idx]),
               params.transpose ? IntersectionMatrix::Transpose(seg_im) : seg_im);
    }
  }
}

/**
 * Distributes segments of a probe polygon or multipolygon across cooperative threads
 * using round-robin striding, evaluating each segment via eval_seg_fn.
 */
template <typename PARAMS_T, typename EVAL_SEG_FN>
DEV_INLINE void ProcessProbeSegments(const PARAMS_T& params, uint32_t probe_idx,
                                     uint32_t pair_idx, uint32_t thread_idx,
                                     uint32_t num_threads, EVAL_SEG_FN&& eval_seg_fn) {
  using point_t = ShaderPointType;
  uint32_t seg_counter = 0;
  bool early_exited = false;

  auto process_poly = [&](const Polygon<point_t, uint32_t>& poly) {
    if (early_exited) return;
    for (uint32_t ring_idx = 0; ring_idx < poly.num_rings(); ++ring_idx) {
      if (early_exited) return;
      auto ring = poly.get_ring(ring_idx);
      if (ring.empty()) continue;
      uint32_t ring_v_begin = poly.get_prefix_sum_rings()[ring_idx];
      uint32_t n_segs = ring.num_segments();
      for (uint32_t s = 0; s < n_segs; ++s, ++seg_counter) {
        if (seg_counter % num_threads != thread_idx) continue;
        if (ShouldEarlyExitRelate(params.IMs[pair_idx], params.transpose)) {
          early_exited = true;
          return;
        }
        eval_seg_fn(ring.get_point(s), ring.get_point(s + 1), ring_v_begin + s);
      }
    }
  };

  if (!params.probe_polygons.empty()) {
    process_poly(params.probe_polygons[probe_idx]);
  } else {
    const auto& mp = params.probe_multi_polygons[probe_idx];
    for (uint32_t part = 0; part < mp.num_polygons(); ++part) {
      if (early_exited) break;
      process_poly(mp.get_polygon(part));
    }
  }
}

/**
 * Final thread reduction and interior point resolution.
 * If all boundary segments were collinearly covered (neither boundary-in-interior nor
 * boundary-in-exterior was recorded), finds a guaranteed interior point in the probe
 * and locates it within the BVH geometry to distinguish equality/containment from
 * disjointness.
 */
template <typename PARAMS_T, typename LOCATE_PT_FN>
DEV_INLINE void FinalizePolygonRelate(const PARAMS_T& params, uint32_t pair_idx,
                                      uint32_t probe_idx, uint32_t num_threads,
                                      LOCATE_PT_FN&& locate_point_fn) {
  using point_t = ShaderPointType;
  uint32_t finished =
      atomicAdd(const_cast<uint32_t*>(&params.finished_count[pair_idx]), 1);
  if (finished == num_threads - 1) {
    int cur = params.IMs[pair_idx];
    bool has_b_in_i, has_b_in_e;
    if (params.transpose) {
      has_b_in_i = (cur & IntersectionMatrix::INTER_BOUND_2D) != 0;
      has_b_in_e = (cur & IntersectionMatrix::EXTER_BOUND_2D) != 0;
    } else {
      has_b_in_i = (cur & IntersectionMatrix::BOUND_INTER_2D) != 0;
      has_b_in_e = (cur & IntersectionMatrix::BOUND_EXTER_2D) != 0;
    }

    if (!params.probe_polygons.empty()) {
      if (!has_b_in_i && !has_b_in_e) {
        point_t interior_pt;
        if (detail::FindPolygonInteriorPoint(params.probe_polygons[probe_idx],
                                             interior_pt)) {
          PointLocation loc = locate_point_fn(interior_pt);
          int int_im = 0;
          if (loc == PointLocation::kInside) {
            int_im = IntersectionMatrix::INTER_INTER_2D;
          } else if (loc == PointLocation::kOutside) {
            int_im = IntersectionMatrix::INTER_EXTER_2D;
          } else {
            int_im =
                IntersectionMatrix::INTER_INTER_2D | IntersectionMatrix::INTER_EXTER_2D;
          }
          atomicOr(const_cast<int*>(&params.IMs[pair_idx]),
                   params.transpose ? IntersectionMatrix::Transpose(int_im) : int_im);
        }
      }
    } else {
      bool has_i_in_i = (cur & IntersectionMatrix::INTER_INTER_2D) != 0;
      bool has_i_in_e =
          (cur & (params.transpose ? IntersectionMatrix::EXTER_INTER_2D
                                   : IntersectionMatrix::INTER_EXTER_2D)) != 0;
      bool has_b_on_b_1d = (cur & IntersectionMatrix::BOUND_BOUND_1D) != 0;

      if ((!has_i_in_i || !has_i_in_e) &&
          ((!has_b_in_i && !has_b_in_e) || has_b_on_b_1d)) {
        const auto& mp = params.probe_multi_polygons[probe_idx];
        bool found_inside = has_i_in_i;
        bool found_outside = has_i_in_e;
        for (uint32_t p = 0; p < mp.num_polygons(); ++p) {
          point_t interior_pt;
          if (detail::FindPolygonInteriorPoint(mp.get_polygon(p), interior_pt)) {
            PointLocation loc = locate_point_fn(interior_pt);
            if (loc == PointLocation::kInside) {
              found_inside = true;
            } else if (loc == PointLocation::kOutside) {
              found_outside = true;
            } else {
              found_inside = true;
              found_outside = true;
            }
            if (found_inside && found_outside) {
              break;
            }
          }
        }
        int int_im = 0;
        if (found_inside && !has_i_in_i) {
          int_im |= IntersectionMatrix::INTER_INTER_2D;
        }
        if (found_outside && !has_i_in_e) {
          int_im |= IntersectionMatrix::INTER_EXTER_2D;
        }
        if (int_im != 0) {
          atomicOr(const_cast<int*>(&params.IMs[pair_idx]),
                   params.transpose ? IntersectionMatrix::Transpose(int_im) : int_im);
        }
      }
    }
  }
}

}  // namespace detail
}  // namespace gpuspatial
