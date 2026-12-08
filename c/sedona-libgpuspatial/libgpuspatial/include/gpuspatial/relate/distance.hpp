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

#include "gpuspatial/geom/box.hpp"
#include "gpuspatial/geom/geometry_collection.hpp"
#include "gpuspatial/geom/line_segment.hpp"
#include "gpuspatial/geom/line_string.hpp"
#include "gpuspatial/geom/multi_line_string.hpp"
#include "gpuspatial/geom/multi_point.hpp"
#include "gpuspatial/geom/multi_polygon.hpp"
#include "gpuspatial/geom/point.hpp"
#include "gpuspatial/geom/polygon.hpp"
#include "gpuspatial/utils/cuda_utils.hpp"

#include <cmath>
#include <limits>

namespace gpuspatial {

// ============================================================================
// MBR Bounding-Box Distance Helpers (delegate to Box methods)
// ============================================================================

template <typename BOX_POINT_T, typename POINT_T>
DEV_HOST_INLINE auto box_min_dist_sq(const Box<BOX_POINT_T>& box, const POINT_T& pt) {
  return box.min_distance_sq(pt);
}

template <typename BOX_POINT_T, typename POINT_T>
DEV_HOST_INLINE auto box_max_dist_sq(const Box<BOX_POINT_T>& box, const POINT_T& pt) {
  return box.max_distance_sq(pt);
}

template <typename BOX_POINT_T>
DEV_HOST_INLINE auto box_min_dist_sq(const Box<BOX_POINT_T>& b1,
                                     const Box<BOX_POINT_T>& b2) {
  return b1.min_distance_sq(b2);
}

template <typename BOX_POINT_T>
DEV_HOST_INLINE auto box_max_dist_sq(const Box<BOX_POINT_T>& b1,
                                     const Box<BOX_POINT_T>& b2) {
  return b1.max_distance_sq(b2);
}

// ============================================================================
// Public Geometry Distance API (delegate to geometry class methods)
// ============================================================================

template <typename G1, typename G2>
DEV_HOST_INLINE auto distance_sq(const G1& g1, const G2& g2) {
  return g1.distance_sq(g2);
}

template <typename G1, typename G2>
DEV_HOST_INLINE auto distance(const G1& g1, const G2& g2) {
  return g1.distance(g2);
}

}  // namespace gpuspatial
