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
#include "gpuspatial/geom/geometry_type.hpp"
#include "gpuspatial/geom/line_string.hpp"
#include "gpuspatial/geom/multi_line_string.hpp"
#include "gpuspatial/geom/multi_point.hpp"
#include "gpuspatial/geom/multi_polygon.hpp"
#include "gpuspatial/geom/point.hpp"
#include "gpuspatial/geom/polygon.hpp"
#include "gpuspatial/utils/array_view.hpp"

namespace gpuspatial {

template <typename POINT_T, typename INDEX_T>
class GeometryCollection {
 public:
  using point_t = POINT_T;
  using scalar_t = typename point_t::scalar_t;
  using line_segments_view_t = LineString<point_t>;
  using box_t = Box<Point<float, point_t::n_dim>>;

  GeometryCollection() = default;

  DEV_HOST GeometryCollection(const ArrayView<GeometryType>& feature_types,
                              const ArrayView<INDEX_T>& ps_num_parts,
                              const ArrayView<INDEX_T>& ps_num_rings,
                              const ArrayView<INDEX_T>& ps_num_points,
                              const ArrayView<point_t>& vertices, const box_t& mbr)
      : feature_types_(feature_types),
        ps_num_parts_(ps_num_parts),
        ps_num_rings_(ps_num_rings),
        ps_num_points_(ps_num_points),
        vertices_(vertices),
        mbr_(mbr) {}

  DEV_HOST_INLINE INDEX_T num_geometries() const { return feature_types_.size(); }

  DEV_HOST_INLINE GeometryType get_type(INDEX_T geometry_idx) const {
    return feature_types_[geometry_idx];
  }

  DEV_HOST_INLINE POINT_T get_point(INDEX_T geometry_idx) const {
    assert(feature_types_[geometry_idx] == GeometryType::kPoint);
    auto part_begin = ps_num_parts_[geometry_idx];
    auto ring_begin = ps_num_rings_[part_begin];
    auto point_begin = ps_num_points_[ring_begin];
    return vertices_[point_begin];
  }

  DEV_HOST_INLINE LineString<POINT_T> get_line_string(INDEX_T geometry_idx) const {
    assert(feature_types_[geometry_idx] == GeometryType::kLineString);
    auto part_begin = ps_num_parts_[geometry_idx];
    auto ring_begin = ps_num_rings_[part_begin];
    auto point_begin = ps_num_points_[ring_begin];
    auto point_end = ps_num_points_[ring_begin + 1];
    ArrayView<point_t> vertices(const_cast<POINT_T*>(vertices_.data()) + point_begin,
                                point_end - point_begin);

    return {vertices, mbr_};
  }

  DEV_HOST_INLINE Polygon<POINT_T, INDEX_T> get_polygon(INDEX_T geometry_idx) const {
    assert(feature_types_[geometry_idx] == GeometryType::kPolygon);
    auto part_begin = ps_num_parts_[geometry_idx];
    auto part_end = ps_num_parts_[geometry_idx + 1];
    if (part_begin == part_end) return {};
    auto ring_begin = ps_num_rings_[part_begin];
    auto ring_end = ps_num_rings_[part_begin + 1];
    ArrayView<INDEX_T> ps_num_points(
        const_cast<INDEX_T*>(ps_num_points_.data()) + ring_begin,
        ring_end - ring_begin + 1);
    return {ps_num_points, vertices_, mbr_};
  }

  DEV_HOST_INLINE MultiPoint<POINT_T> get_multi_point(INDEX_T geometry_idx) const {
    assert(feature_types_[geometry_idx] == GeometryType::kMultiPoint);
    auto part_begin = ps_num_parts_[geometry_idx];
    auto part_end = ps_num_parts_[geometry_idx + 1];
    if (part_begin == part_end) return {};
    auto ring_begin = ps_num_rings_[part_begin];
    auto point_begin = ps_num_points_[ring_begin];
    auto point_end = ps_num_points_[ring_begin + 1];
    ArrayView<POINT_T> vertices(const_cast<POINT_T*>(vertices_.data()) + point_begin,
                                point_end - point_begin);
    return {vertices, mbr_};
  }

  DEV_HOST_INLINE MultiLineString<POINT_T, INDEX_T> get_multi_linestring(
      INDEX_T geometry_idx) const {
    assert(feature_types_[geometry_idx] == GeometryType::kMultiLineString);
    auto part_begin = ps_num_parts_[geometry_idx];
    auto part_end = ps_num_parts_[geometry_idx + 1];
    if (part_begin == part_end) return {};
    auto ring_begin = ps_num_rings_[part_begin];
    auto ring_end = ps_num_rings_[part_begin + 1];
    ArrayView<INDEX_T> ps_num_points(
        const_cast<INDEX_T*>(ps_num_points_.data()) + ring_begin,
        ring_end - ring_begin + 1);

    return {ps_num_points, vertices_, mbr_};
  }

  DEV_HOST_INLINE MultiPolygon<POINT_T, INDEX_T> get_multi_polygon(
      INDEX_T geometry_idx) const {
    assert(feature_types_[geometry_idx] == GeometryType::kMultiPolygon);
    auto part_begin = ps_num_parts_[geometry_idx];
    auto part_end = ps_num_parts_[geometry_idx + 1];
    if (part_begin == part_end) return {};
    ArrayView<INDEX_T> ps_num_rings(
        const_cast<INDEX_T*>(ps_num_rings_.data()) + part_begin,
        part_end - part_begin + 1);
    return {ps_num_rings, ps_num_points_, vertices_, mbr_};
  }

  DEV_HOST_INLINE const box_t& get_mbr() const { return mbr_; }

  DEV_HOST_INLINE bool empty() const {
    for (INDEX_T i = 0; i < num_geometries(); ++i) {
      switch (get_type(i)) {
        case GeometryType::kPoint:
          if (!get_point(i).empty()) return false;
          break;
        case GeometryType::kMultiPoint:
          if (!get_multi_point(i).empty()) return false;
          break;
        case GeometryType::kLineString:
          if (!get_line_string(i).empty()) return false;
          break;
        case GeometryType::kMultiLineString:
          if (!get_multi_linestring(i).empty()) return false;
          break;
        case GeometryType::kPolygon:
          if (!get_polygon(i).empty()) return false;
          break;
        case GeometryType::kMultiPolygon:
          if (!get_multi_polygon(i).empty()) return false;
          break;
        default:
          break;
      }
    }
    return true;
  }

  template <typename OTHER_T>
  DEV_HOST_INLINE scalar_t distance_sq(const OTHER_T& other) const {
    if (empty() || other.empty()) {
      return std::numeric_limits<scalar_t>::infinity();
    }
    scalar_t best = std::numeric_limits<scalar_t>::infinity();
    for (INDEX_T i = 0; i < num_geometries(); ++i) {
      scalar_t d_sq = std::numeric_limits<scalar_t>::infinity();
      switch (get_type(i)) {
        case GeometryType::kPoint:
          d_sq = get_point(i).distance_sq(other);
          break;
        case GeometryType::kMultiPoint:
          d_sq = get_multi_point(i).distance_sq(other);
          break;
        case GeometryType::kLineString:
          d_sq = get_line_string(i).distance_sq(other);
          break;
        case GeometryType::kMultiLineString:
          d_sq = get_multi_linestring(i).distance_sq(other);
          break;
        case GeometryType::kPolygon:
          d_sq = get_polygon(i).distance_sq(other);
          break;
        case GeometryType::kMultiPolygon:
          d_sq = get_multi_polygon(i).distance_sq(other);
          break;
        default:
          break;
      }
      if (d_sq < best) {
        best = d_sq;
        if (best == scalar_t{0}) return scalar_t{0};
      }
    }
    return best;
  }

  template <typename OTHER_T>
  DEV_HOST_INLINE scalar_t distance(const OTHER_T& other) const {
    scalar_t d_sq = distance_sq(other);
    return std::isinf(d_sq) ? d_sq : std::sqrt(d_sq);
  }

 private:
  ArrayView<GeometryType> feature_types_;
  ArrayView<INDEX_T> ps_num_parts_;
  ArrayView<INDEX_T> ps_num_rings_;
  ArrayView<INDEX_T> ps_num_points_;
  ArrayView<POINT_T> vertices_;
  box_t mbr_;
};

/**
 * This class can represent an array of polygons or multi-polygons
 * @tparam POINT_T
 */
template <typename POINT_T, typename INDEX_T>
class GeometryCollectionArrayView {
 public:
  using point_t = POINT_T;
  using box_t = Box<Point<float, point_t::n_dim>>;
  using geometry_t = MultiPolygon<point_t, INDEX_T>;
  GeometryCollectionArrayView() = default;

  DEV_HOST GeometryCollectionArrayView(const ArrayView<GeometryType>& feature_types,
                                       const ArrayView<INDEX_T>& ps_num_geoms,
                                       const ArrayView<INDEX_T>& ps_num_parts,
                                       const ArrayView<INDEX_T>& ps_num_rings,
                                       const ArrayView<INDEX_T>& ps_num_points,
                                       const ArrayView<point_t>& vertices,
                                       const ArrayView<box_t>& mbrs)
      : feature_types_(feature_types),
        ps_num_geoms_(ps_num_geoms),
        ps_num_parts_(ps_num_parts),
        ps_num_rings_(ps_num_rings),
        ps_num_points_(ps_num_points),
        vertices_(vertices),
        mbrs_(mbrs) {}

  DEV_HOST_INLINE size_t size() const {
    return ps_num_geoms_.empty() ? 0 : ps_num_geoms_.size() - 1;
  }

  DEV_HOST_INLINE bool empty() const { return size() == 0; }

  DEV_HOST_INLINE GeometryCollection<point_t, INDEX_T> operator[](size_t i) {
    auto geom_begin = ps_num_geoms_[i];
    auto geom_end = ps_num_geoms_[i + 1];

    ArrayView<GeometryType> feature_types(feature_types_.data() + geom_begin,
                                          geom_end - geom_begin);
    ArrayView<INDEX_T> ps_num_parts(ps_num_parts_.data() + geom_begin,
                                    geom_end - geom_begin + 1);

    return {feature_types,  ps_num_parts, ps_num_rings_,
            ps_num_points_, vertices_,    mbrs_[i]};
  }

  DEV_HOST_INLINE GeometryCollection<point_t, INDEX_T> operator[](size_t i) const {
    auto geom_begin = ps_num_geoms_[i];
    auto geom_end = ps_num_geoms_[i + 1];

    ArrayView<GeometryType> feature_types(
        const_cast<GeometryType*>(feature_types_.data()) + geom_begin,
        geom_end - geom_begin);
    ArrayView<INDEX_T> ps_num_parts(
        const_cast<INDEX_T*>(ps_num_parts_.data()) + geom_begin,
        geom_end - geom_begin + 1);

    return {feature_types,  ps_num_parts, ps_num_rings_,
            ps_num_points_, vertices_,    mbrs_[i]};
  }

  DEV_HOST_INLINE ArrayView<GeometryType> get_feature_types() const {
    return feature_types_;
  }

  DEV_HOST_INLINE ArrayView<INDEX_T> get_prefix_sum_num_geoms() const {
    return ps_num_geoms_;
  }

  DEV_HOST_INLINE ArrayView<INDEX_T> get_prefix_sum_num_parts() const {
    return ps_num_parts_;
  }

  DEV_HOST_INLINE ArrayView<INDEX_T> get_prefix_sum_num_rings() const {
    return ps_num_rings_;
  }

  DEV_HOST_INLINE ArrayView<INDEX_T> get_prefix_sum_num_points() const {
    return ps_num_points_;
  }
  DEV_HOST_INLINE ArrayView<point_t> get_vertices() const { return vertices_; }

  DEV_HOST_INLINE ArrayView<box_t> get_mbrs() const { return mbrs_; }

  DEV_HOST_INLINE PointArrayView<point_t, INDEX_T> get_point_array_view() const {
    return {vertices_};
  }

  DEV_HOST_INLINE MultiPointArrayView<point_t, INDEX_T> get_multi_point_array_view(
      const ArrayView<box_t>& ring_mbrs) const {
    return {ps_num_points_, vertices_, ring_mbrs};
  }

  DEV_HOST_INLINE LineStringArrayView<point_t, INDEX_T> get_line_string_array_view(
      const ArrayView<box_t>& ring_mbrs) const {
    return {ps_num_points_, vertices_, ring_mbrs};
  }

  DEV_HOST_INLINE MultiLineStringArrayView<point_t, INDEX_T>
  get_multi_line_string_array_view(const ArrayView<box_t>& part_mbrs) const {
    return {ps_num_rings_, ps_num_points_, vertices_, part_mbrs};
  }

  DEV_HOST_INLINE PolygonArrayView<point_t, INDEX_T> get_polygon_array_view(
      const ArrayView<box_t>& part_mbrs) const {
    return {ps_num_rings_, ps_num_points_, vertices_, part_mbrs};
  }

  DEV_HOST_INLINE MultiPolygonArrayView<point_t, INDEX_T> get_multi_polygon_array_view(
      const ArrayView<box_t>& geom_mbrs) const {
    return {ps_num_parts_, ps_num_rings_, ps_num_points_, vertices_, geom_mbrs};
  }

  DEV_HOST_INLINE INDEX_T locate_geom(INDEX_T geom_idx) const {
    auto it = thrust::upper_bound(thrust::seq, ps_num_geoms_.begin(), ps_num_geoms_.end(),
                                  geom_idx);
    assert(it != ps_num_geoms_.end());
    return thrust::distance(ps_num_geoms_.begin(), it) - 1;
  }

  DEV_HOST_INLINE INDEX_T locate_part(INDEX_T part_idx) const {
    auto it = thrust::upper_bound(thrust::seq, ps_num_parts_.begin(), ps_num_parts_.end(),
                                  part_idx);
    assert(it != ps_num_parts_.end());
    INDEX_T geom_idx = thrust::distance(ps_num_parts_.begin(), it) - 1;
    return locate_geom(geom_idx);
  }

  DEV_HOST_INLINE INDEX_T locate_ring(INDEX_T ring_idx) const {
    auto it = thrust::upper_bound(thrust::seq, ps_num_rings_.begin(), ps_num_rings_.end(),
                                  ring_idx);
    assert(it != ps_num_rings_.end());
    INDEX_T part_idx = thrust::distance(ps_num_rings_.begin(), it) - 1;
    return locate_part(part_idx);
  }

  DEV_HOST_INLINE INDEX_T locate_vertex(INDEX_T vertex_idx) const {
    auto it = thrust::upper_bound(thrust::seq, ps_num_points_.begin(),
                                  ps_num_points_.end(), vertex_idx);
    assert(it != ps_num_points_.end());
    INDEX_T ring_idx = thrust::distance(ps_num_points_.begin(), it) - 1;
    return locate_ring(ring_idx);
  }

 private:
  ArrayView<GeometryType> feature_types_;
  ArrayView<INDEX_T> ps_num_geoms_;
  ArrayView<INDEX_T> ps_num_parts_;
  ArrayView<INDEX_T> ps_num_rings_;
  ArrayView<INDEX_T> ps_num_points_;
  ArrayView<POINT_T> vertices_;
  ArrayView<box_t> mbrs_;
};

}  // namespace gpuspatial
