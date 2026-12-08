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
#include "gpuspatial/geom/point.hpp"
#include "gpuspatial/utils/cuda_utils.hpp"
#include "gpuspatial/utils/floating_point.hpp"

namespace gpuspatial {
template <typename POINT_T>
class LineSegment {
  using point_t = POINT_T;
  using scalar_t = typename point_t::scalar_t;
  static constexpr int n_dim = point_t::n_dim;
  using box_t = Box<point_t>;

 public:
  LineSegment() = default;
  DEV_HOST LineSegment(const point_t& p1, const point_t& p2) : p1_(p1), p2_(p2) {}

  DEV_HOST_INLINE const point_t& get_p1() const { return p1_; }

  DEV_HOST_INLINE const point_t& get_p2() const { return p2_; }

  DEV_HOST_INLINE point_t centroid() const {
    point_t c;
    for (int i = 0; i < n_dim; i++) {
      c.set_coordinate(i, (p1_.get_coordinate(i) + p2_.get_coordinate(i)) / 2.0);
    }
    return c;
  }

  DEV_HOST_INLINE int orientation(const point_t& q) const {
    auto d_x = (q.x() - p1_.x());
    auto d_y = (q.y() - p1_.y());
    typename point_t::scalar_t constexpr zero = 0.0;

    if (float_equal(d_x, zero) && float_equal(d_y, zero)) {
      return 0;
    }
    auto v1 = d_x * (p2_.y() - p1_.y());
    auto v2 = (p2_.x() - p1_.x()) * d_y;

    if (float_equal(v1, v2)) {
      return 0;
    }
    auto side = v1 - v2;
    return side < 0 ? -1 : 1;
  }

  DEV_HOST_INLINE box_t get_mbr() const {
    point_t min_p, max_p;
    for (int dim = 0; dim < n_dim; dim++) {
      min_p.set_coordinate(dim, std::numeric_limits<scalar_t>::max());
      max_p.set_coordinate(dim, std::numeric_limits<scalar_t>::lowest());
    }

    for (int dim = 0; dim < n_dim; dim++) {
      auto v1 = p1_.get_coordinate(dim);
      auto v2 = p2_.get_coordinate(dim);
      auto min_v = std::min(v1, v2);
      auto max_v = std::max(v1, v2);
      min_p.set_coordinate(dim, std::min(min_p.get_coordinate(dim), min_v));
      max_p.set_coordinate(dim, std::max(max_p.get_coordinate(dim), max_v));
    }
    return box_t(min_p, max_p);
  }

  template <typename point_type = POINT_T,
            typename std::enable_if<point_type::n_dim == 2, bool>::type = true>
  DEV_HOST_INLINE bool covers(const point_type& q) const {
    auto side = ((q.x() - p1_.x()) * (p2_.y() - p1_.y()) -
                 (p2_.x() - p1_.x()) * (q.y() - p1_.y()));

    if (side == 0) {
      return (p1_.x() <= q.x() && q.x() <= p2_.x()) ||
             (p1_.x() >= q.x() && q.x() >= p2_.x()) ||
             (p1_.y() <= q.y() && q.y() <= p2_.y()) ||
             (p1_.y() >= q.y() && q.y() >= p2_.y());
    }
    return false;
  }

  template <typename point_type = POINT_T,
            typename std::enable_if<point_type::n_dim == 2, bool>::type = true>
  DEV_HOST_INLINE PointLocation locate_point(const point_t& q) const {
    if (orientation(q) == 0) {
      if (((p1_.x() <= q.x() && q.x() <= p2_.x()) ||
           (p2_.x() <= q.x() && q.x() <= p1_.x())) &&
          ((p1_.y() <= q.y() && q.y() <= p2_.y()) ||
           (p2_.y() <= q.y() && q.y() <= p1_.y()))) {
        if ((p1_.x() == q.x() && p1_.y() == q.y()) ||
            (p2_.x() == q.x() && p2_.y() == q.y()))
          return PointLocation::kBoundary;
        return PointLocation::kInside;
      }
    }

    return PointLocation::kOutside;
  }

  DEV_HOST_INLINE bool point_in_bbox(const point_t& q) const {
    scalar_t qx = q.x();
    scalar_t qy = q.y();
    scalar_t x1 = p1_.x();
    scalar_t y1 = p1_.y();
    scalar_t x2 = p2_.x();
    scalar_t y2 = p2_.y();
    return qx >= std::fmin(x1, x2) && qx <= std::fmax(x1, x2) &&
           qy >= std::fmin(y1, y2) && qy <= std::fmax(y1, y2);
  }

  DEV_HOST_INLINE bool intersects(const LineSegment& other) const {
    scalar_t a1x = p1_.x(), a1y = p1_.y();
    scalar_t a2x = p2_.x(), a2y = p2_.y();
    scalar_t b1x = other.p1_.x(), b1y = other.p1_.y();
    scalar_t b2x = other.p2_.x(), b2y = other.p2_.y();

    if (std::fmax(a1x, a2x) < std::fmin(b1x, b2x) ||
        std::fmax(b1x, b2x) < std::fmin(a1x, a2x) ||
        std::fmax(a1y, a2y) < std::fmin(b1y, b2y) ||
        std::fmax(b1y, b2y) < std::fmin(a1y, a2y)) {
      return false;
    }

    int o1 = orientation(other.p1_);
    int o2 = orientation(other.p2_);
    int o3 = other.orientation(p1_);
    int o4 = other.orientation(p2_);

    if (o1 != o2 && o3 != o4) return true;
    if (o1 == 0 && point_in_bbox(other.p1_)) return true;
    if (o2 == 0 && point_in_bbox(other.p2_)) return true;
    if (o3 == 0 && other.point_in_bbox(p1_)) return true;
    if (o4 == 0 && other.point_in_bbox(p2_)) return true;
    return false;
  }

  DEV_HOST_INLINE scalar_t distance_sq(const point_t& p) const {
    if (p.empty() || p1_.empty() || p2_.empty()) {
      return std::numeric_limits<scalar_t>::infinity();
    }
    scalar_t ax = p1_.x();
    scalar_t ay = p1_.y();
    scalar_t vx = p2_.x() - ax;
    scalar_t vy = p2_.y() - ay;
    scalar_t wx = p.x() - ax;
    scalar_t wy = p.y() - ay;

    scalar_t len_sq = vx * vx + vy * vy;
    if (len_sq == scalar_t{0}) {
      return wx * wx + wy * wy;
    }
    scalar_t r = (wx * vx + wy * vy) / len_sq;
    if (r <= scalar_t{0}) {
      return wx * wx + wy * wy;
    }
    if (r >= scalar_t{1}) {
      scalar_t dx = p.x() - p2_.x();
      scalar_t dy = p.y() - p2_.y();
      return dx * dx + dy * dy;
    }
    // Perpendicular squared distance via cross product: avoids catastrophic cancellation
    // from computing proj = A + r * (B - A) when p is far from a short segment.
    scalar_t cross = (ay - p.y()) * vx - (ax - p.x()) * vy;
    return (cross * cross) / len_sq;
  }

  DEV_HOST_INLINE scalar_t distance_sq(const LineSegment& other) const {
    if (intersects(other)) {
      return scalar_t{0};
    }
    scalar_t d1 = other.distance_sq(p1_);
    scalar_t d2 = other.distance_sq(p2_);
    scalar_t d3 = distance_sq(other.p1_);
    scalar_t d4 = distance_sq(other.p2_);
    return std::fmin(std::fmin(d1, d2), std::fmin(d3, d4));
  }

  template <typename OTHER_T>
  DEV_HOST_INLINE scalar_t distance(const OTHER_T& other) const {
    scalar_t d_sq = distance_sq(other);
    return std::isinf(d_sq) ? d_sq : std::sqrt(d_sq);
  }

 private:
  point_t p1_, p2_;
};

}  // namespace gpuspatial
