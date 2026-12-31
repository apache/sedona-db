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

// One test input in this file is from the test suite of the JTS Topology Suite
// (https://github.com/locationtech/jts), used under the Eclipse Distribution
// License 1.0. See the LICENSE file at the root of this repository.

#include "array_stream.hpp"
#include "gpuspatial/loader/device_geometries.hpp"
#include "gpuspatial/loader/parallel_wkb_loader.hpp"
#include "gpuspatial/relate/distance.hpp"
#include "nanoarrow/nanoarrow.hpp"
#include "test_common.hpp"

#include <geoarrow/geoarrow.h>
#include <geos/geom/Geometry.h>
#include <geos/io/WKTReader.h>
#include <geos/operation/distance/DistanceOp.h>
#include <gtest/gtest.h>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// ============================================================================
// Note on Floating-Point & Semantic Differences vs. GEOS
// ============================================================================
// 1. Empty geometries: GPU distance()/distance_sq() returns +inf (matching
//    PostGIS/Sedona NULL/no-distance semantics), whereas GEOS C++
//    DistanceOp::distance() returns 0.0.
// 2. 1-ULP FMA contraction: nvcc defaults to --fmad=true and contracts
//    dx*dx + dy*dy into a single fma.rn.f64 (1 rounding), while prebuilt
//    x86-64 GEOS uses separate mul + add (2 roundings).
// 3. Up to 2-ULP interior perpendicular distance (0 < r < 1):
//    LineSegment::distance_sq() defers sqrt via (cross * cross) / len_sq,
//    whereas GEOS Distance::pointToSegment() computes
//    fabs(cross / len_sq) * sqrt(len_sq) (3 roundings vs. 2).
// ============================================================================

namespace gpuspatial {
namespace {

using point_t = Point<double, 2>;
using index_t = uint32_t;

// ============================================================================
// GPU Kernel to Evaluate distance() on DeviceGeometries
// ============================================================================

template <typename VIEW1_T, typename VIEW2_T>
__global__ void EvalDistanceKernel(VIEW1_T v1, VIEW2_T v2, double* out_dist) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out_dist[0] = distance(v1[0], v2[0]);
  }
}

template <typename VIEW1_T>
double DispatchSecondDistance(rmm::cuda_stream_view stream, const VIEW1_T& v1,
                              const DeviceGeometries<point_t, index_t>& g2) {
  rmm::device_uvector<double> d_out(1, stream);
  switch (g2.get_geometry_type()) {
    case GeometryType::kPoint:
      EvalDistanceKernel<<<1, 1, 0, stream>>>(
          v1, g2.GetGeometryArrayView<PointArrayView<point_t, index_t>>(), d_out.data());
      break;
    case GeometryType::kMultiPoint:
      EvalDistanceKernel<<<1, 1, 0, stream>>>(
          v1, g2.GetGeometryArrayView<MultiPointArrayView<point_t, index_t>>(),
          d_out.data());
      break;
    case GeometryType::kLineString:
      EvalDistanceKernel<<<1, 1, 0, stream>>>(
          v1, g2.GetGeometryArrayView<LineStringArrayView<point_t, index_t>>(),
          d_out.data());
      break;
    case GeometryType::kMultiLineString:
      EvalDistanceKernel<<<1, 1, 0, stream>>>(
          v1, g2.GetGeometryArrayView<MultiLineStringArrayView<point_t, index_t>>(),
          d_out.data());
      break;
    case GeometryType::kPolygon:
      EvalDistanceKernel<<<1, 1, 0, stream>>>(
          v1, g2.GetGeometryArrayView<PolygonArrayView<point_t, index_t>>(),
          d_out.data());
      break;
    case GeometryType::kMultiPolygon:
      EvalDistanceKernel<<<1, 1, 0, stream>>>(
          v1, g2.GetGeometryArrayView<MultiPolygonArrayView<point_t, index_t>>(),
          d_out.data());
      break;
    case GeometryType::kGeometryCollection:
      EvalDistanceKernel<<<1, 1, 0, stream>>>(
          v1, g2.GetGeometryArrayView<GeometryCollectionArrayView<point_t, index_t>>(),
          d_out.data());
      break;
    default:
      ADD_FAILURE() << "Unsupported geometry type";
      return -1.0;
  }
  double h_out = 0.0;
  CUDA_CHECK(
      cudaMemcpyAsync(&h_out, d_out.data(), sizeof(double), cudaMemcpyDeviceToHost, stream));
  stream.synchronize();
  return h_out;
}

double EvalGpuDistance(rmm::cuda_stream_view stream,
                       const DeviceGeometries<point_t, index_t>& g1,
                       const DeviceGeometries<point_t, index_t>& g2) {
  switch (g1.get_geometry_type()) {
    case GeometryType::kPoint:
      return DispatchSecondDistance(
          stream, g1.GetGeometryArrayView<PointArrayView<point_t, index_t>>(), g2);
    case GeometryType::kMultiPoint:
      return DispatchSecondDistance(
          stream, g1.GetGeometryArrayView<MultiPointArrayView<point_t, index_t>>(), g2);
    case GeometryType::kLineString:
      return DispatchSecondDistance(
          stream, g1.GetGeometryArrayView<LineStringArrayView<point_t, index_t>>(), g2);
    case GeometryType::kMultiLineString:
      return DispatchSecondDistance(
          stream, g1.GetGeometryArrayView<MultiLineStringArrayView<point_t, index_t>>(),
          g2);
    case GeometryType::kPolygon:
      return DispatchSecondDistance(
          stream, g1.GetGeometryArrayView<PolygonArrayView<point_t, index_t>>(), g2);
    case GeometryType::kMultiPolygon:
      return DispatchSecondDistance(
          stream, g1.GetGeometryArrayView<MultiPolygonArrayView<point_t, index_t>>(), g2);
    case GeometryType::kGeometryCollection:
      return DispatchSecondDistance(
          stream,
          g1.GetGeometryArrayView<GeometryCollectionArrayView<point_t, index_t>>(), g2);
    default:
      ADD_FAILURE() << "Unsupported geometry type";
      return -1.0;
  }
}

DeviceGeometries<point_t, index_t> LoadSingleWkt(rmm::cuda_stream_view stream,
                                                 const std::string& wkt) {
  nanoarrow::UniqueArrayStream arr_stream;
  ArrayStreamFromWKT({{wkt}}, GEOARROW_TYPE_WKB, arr_stream.get());

  nanoarrow::UniqueSchema schema;
  nanoarrow::UniqueArray array;
  ArrowError error;
  ArrowErrorSet(&error, "");
  NANOARROW_THROW_NOT_OK(ArrowArrayStreamGetSchema(arr_stream.get(), schema.get(), &error));
  NANOARROW_THROW_NOT_OK(ArrowArrayStreamGetNext(arr_stream.get(), array.get(), &error));

  nanoarrow::UniqueArrayView array_view;
  NANOARROW_THROW_NOT_OK(
      ArrowArrayViewInitFromSchema(array_view.get(), schema.get(), &error));
  NANOARROW_THROW_NOT_OK(ArrowArrayViewSetArray(array_view.get(), array.get(), &error));

  ParallelWkbLoader<point_t, index_t> loader;
  loader.Init();
  loader.Parse(stream, array_view.get(), 0, array_view->length);
  return loader.Finish(stream);
}

void CheckDistanceAgainstGeos(rmm::cuda_stream_view stream, const std::string& wkt1,
                              const std::string& wkt2, double tol = 1e-9) {
  SCOPED_TRACE("wkt1=" + wkt1 + " | wkt2=" + wkt2);
  geos::io::WKTReader reader;
  auto geos1 = reader.read(wkt1);
  auto geos2 = reader.read(wkt2);
  bool any_empty = geos1->isEmpty() || geos2->isEmpty();

  auto g1 = LoadSingleWkt(stream, wkt1);
  auto g2 = LoadSingleWkt(stream, wkt2);

  double d12 = EvalGpuDistance(stream, g1, g2);
  double d21 = EvalGpuDistance(stream, g2, g1);

  if (any_empty) {
    EXPECT_TRUE(std::isinf(d12));
    EXPECT_TRUE(std::isinf(d21));
    return;
  }

  double expected = geos::operation::distance::DistanceOp::distance(*geos1, *geos2);
  EXPECT_NEAR(d12, expected, tol);
  EXPECT_NEAR(d21, expected, tol);
}

// Returns the WKT of a polygon with num_vertices vertices around the point (cx, cy).
// The vertices are at evenly spaced angles, each at a distance from the point picked
// between min_radius and max_radius, so the ring never crosses itself.
std::string MakeStarPolygonWkt(double cx, double cy, double min_radius, double max_radius,
                               size_t num_vertices, uint32_t seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> radius_dist(min_radius, max_radius);
  const double step = 2.0 * std::acos(-1.0) / static_cast<double>(num_vertices);

  std::vector<std::pair<double, double>> ring;
  ring.reserve(num_vertices + 1);
  for (size_t i = 0; i < num_vertices; ++i) {
    double radius = radius_dist(gen);
    double theta = step * static_cast<double>(i);
    ring.emplace_back(cx + radius * std::cos(theta), cy + radius * std::sin(theta));
  }
  ring.push_back(ring.front());

  std::ostringstream ss;
  ss.precision(17);
  ss << "POLYGON((";
  for (size_t i = 0; i < ring.size(); ++i) {
    if (i > 0) ss << ", ";
    ss << ring[i].first << " " << ring[i].second;
  }
  ss << "))";
  return ss.str();
}

}  // namespace

// ============================================================================
// 1. Points against Multi-Part Geometries, Segments, EMPTY & Large Polygons
// ============================================================================

TEST(GpuDistanceTest, PointsAgainstMultiPartGeometries) {
  rmm::cuda_stream stream;

  const std::string kLine = "LINESTRING(-5 12, 20 12, 45 30, 45 55)";
  const std::string kMultiLine =
      "MULTILINESTRING((60 -10, 80 5, 95 5), (-5 12, 20 12, 45 30, 45 55))";
  // An L-shaped polygon with a rectangular hole
  const std::string kPolyWithHole =
      "POLYGON((60 20, 100 20, 100 50, 80 50, 80 70, 60 70, 60 20), "
      "(66 26, 66 44, 76 44, 76 26, 66 26))";
  // The L-shaped polygon and a pentagon with a triangular hole
  const std::string kMultiPolyWithHoles =
      "MULTIPOLYGON(((60 20, 100 20, 100 50, 80 50, 80 70, 60 70, 60 20), "
      "(66 26, 66 44, 76 44, 76 26, 66 26)), "
      "((130 90, 170 90, 180 120, 150 140, 120 120, 130 90), "
      "(140 105, 160 105, 150 120, 140 105)))";
  const std::string kCollection = "GEOMETRYCOLLECTION(" + kMultiPolyWithHoles + ", " +
                                  kMultiLine +
                                  ", MULTIPOINT((-30 -30), (200 10)), POINT(0 90))";

  const std::vector<std::string> targets = {
      "POINT(8 15)", "MULTIPOINT((8 15), (120 -40))",
      kLine,         kMultiLine,
      kPolyWithHole, kMultiPolyWithHoles,
      kCollection,   "GEOMETRYCOLLECTION EMPTY",
  };
  const std::vector<std::string> probes = {
      "POINT(0 0)",
      // In the hole of the L-shaped polygon
      "POINT(70 35)",
      // In the hole of the pentagon
      "POINT(150 110)",
      // In the solid part of the L-shaped polygon
      "POINT(90 30)",
      "MULTIPOINT((0 0), (-90 40))",
      "MULTIPOINT((-150 0), (70 35))",
      "MULTIPOINT((300 -80), (150 110))",
  };

  for (const auto& probe : probes) {
    for (const auto& target : targets) {
      CheckDistanceAgainstGeos(stream, probe, target);
    }
  }
}

TEST(GpuDistanceTest, DisjointAndCollinearSegments) {
  rmm::cuda_stream stream;

  // Two squares side by side
  CheckDistanceAgainstGeos(stream, "POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))",
                           "POLYGON((2.5 0.5, 3.5 0.5, 3.5 1.5, 2.5 1.5, 2.5 0.5))");
  // A closed line and an open line that do not touch
  CheckDistanceAgainstGeos(stream, "LINESTRING(0 0, 2 0, 2 2, 0 2, 0 0)",
                           "LINESTRING(4 -1, 9 3, 9 12)");
  // A segment that lies on another one, with coordinates that are not exact in binary
  CheckDistanceAgainstGeos(stream, "LINESTRING(0.1 0.3, 0.7 2.1)",
                           "LINESTRING(0 0, 1 3)");
  // Disjoint collinear segments. From the JTS unit test
  // BaseDistanceTest.testDisjointCollinearSegments.
  CheckDistanceAgainstGeos(stream, "LINESTRING(0.0 0.0, 9.9 1.4)",
                           "LINESTRING(11.88 1.68, 21.78 3.08)");

  // Exact and irrational distances with a tight tolerance
  CheckDistanceAgainstGeos(stream, "POINT(1 2)", "POINT(4 6)", 1e-12);
  CheckDistanceAgainstGeos(stream, "LINESTRING(0 0, 2 2)", "LINESTRING(5 1, 1 5)", 1e-12);
}

TEST(GpuDistanceTest, EmptyGeometriesAndEmptyComponents) {
  rmm::cuda_stream stream;

  // Both sides empty
  CheckDistanceAgainstGeos(stream, "POINT EMPTY", "LINESTRING EMPTY");
  // A collection that holds only empty geometries is empty
  CheckDistanceAgainstGeos(stream, "GEOMETRYCOLLECTION(POINT EMPTY, LINESTRING EMPTY)",
                           "LINESTRING EMPTY");
  CheckDistanceAgainstGeos(stream, "GEOMETRYCOLLECTION(POINT EMPTY)",
                           "GEOMETRYCOLLECTION(POINT(4 3))");
  // Empty components of a collection are skipped
  CheckDistanceAgainstGeos(
      stream, "GEOMETRYCOLLECTION(POINT EMPTY, LINESTRING(0 0, 6 0))", "POINT(3 4)");
  CheckDistanceAgainstGeos(stream, "GEOMETRYCOLLECTION(LINESTRING EMPTY, POINT(5 12))",
                           "POINT(0 0)");
  CheckDistanceAgainstGeos(stream, "GEOMETRYCOLLECTION(POINT(-6 0), POINT EMPTY)",
                           "GEOMETRYCOLLECTION(POINT(2 0), LINESTRING(0 0, 2 0))");
  // A MultiPolygon with an empty polygon
  CheckDistanceAgainstGeos(stream, "MULTIPOLYGON(EMPTY, ((10 10, 14 10, 12 13, 10 10)))",
                           "POLYGON((0 0, 3 0, 0 3, 0 0))");
}

TEST(GpuDistanceTest, LargePolygons) {
  rmm::cuda_stream stream;

  // Two polygons with many vertices that are far apart
  std::string poly1 = MakeStarPolygonWkt(-12, 5, 2.0, 6.0, 800, 1);
  std::string poly2 = MakeStarPolygonWkt(9, -17, 1.5, 5.0, 600, 2);
  CheckDistanceAgainstGeos(stream, poly1, poly2);
}

// ============================================================================
// 2. Polygons with Holes, Containment & All 49 Type Combinations
// ============================================================================

TEST(GpuDistanceTest, PolygonHolesAndContainment) {
  rmm::cuda_stream stream;
  const std::string kDonut =
      "POLYGON((0 0, 20 0, 20 20, 0 20, 0 0), (5 5, 15 5, 15 15, 5 15, 5 5))";

  // Point inside hole -> positive distance to hole boundary (5.0)
  CheckDistanceAgainstGeos(stream, "POINT(10 10)", kDonut);
  // Point on hole boundary -> 0.0
  CheckDistanceAgainstGeos(stream, "POINT(5 10)", kDonut);
  // Point inside polygon ring (between exterior and hole) -> 0.0
  CheckDistanceAgainstGeos(stream, "POINT(2 10)", kDonut);
  // Point outside exterior -> positive distance (3.0)
  CheckDistanceAgainstGeos(stream, "POINT(-3 10)", kDonut);

  // LineString strictly inside hole -> positive distance to hole boundary (2.0)
  CheckDistanceAgainstGeos(stream, "LINESTRING(7 10, 13 10)", kDonut);
  // LineString strictly inside solid ring -> 0.0
  CheckDistanceAgainstGeos(stream, "LINESTRING(1 1, 3 3)", kDonut);
  // LineString crossing from hole into polygon -> 0.0
  CheckDistanceAgainstGeos(stream, "LINESTRING(10 10, 17 10)", kDonut);

  // Polygon strictly inside hole -> positive distance (2.0)
  CheckDistanceAgainstGeos(stream, "POLYGON((7 7, 13 7, 13 13, 7 13, 7 7))", kDonut);
  // Polygon strictly inside solid ring -> 0.0
  CheckDistanceAgainstGeos(stream, "POLYGON((1 1, 4 1, 4 4, 1 4, 1 1))", kDonut);
  // Polygon completely enclosing donut -> 0.0
  CheckDistanceAgainstGeos(stream, "POLYGON((-5 -5, 25 -5, 25 25, -5 25, -5 -5))",
                           kDonut);
}

TEST(GpuDistanceTest, All49TypeCombinations) {
  rmm::cuda_stream stream;
  std::vector<std::string> geoms = {
      "POINT(0 0)",
      "MULTIPOINT((1 1), (2 3), EMPTY)",
      "LINESTRING(4 0, 6 2, 8 0)",
      "MULTILINESTRING((10 0, 12 2), (14 0, 16 2))",
      "POLYGON((20 0, 24 0, 24 4, 20 4, 20 0), (21 1, 23 1, 23 3, 21 3, 21 1))",
      "MULTIPOLYGON(((30 0, 32 0, 32 2, 30 2, 30 0)), ((35 0, 37 0, 37 2, 35 2, 35 0)))",
      "GEOMETRYCOLLECTION(POINT(40 0), LINESTRING(42 0, 44 2), POLYGON((46 0, 48 0, 48 2, 46 2, 46 0)))",
  };

  for (size_t i = 0; i < geoms.size(); ++i) {
    for (size_t j = 0; j < geoms.size(); ++j) {
      CheckDistanceAgainstGeos(stream, geoms[i], geoms[j]);
    }
  }
}

TEST(GpuDistanceTest, ScalarTypeInferenceFloatAndDouble) {
  using point_f = Point<float, 2>;
  using point_d = Point<double, 2>;

  point_f pf1(0.0f, 0.0f), pf2(3.0f, 4.0f);
  point_d pd1(0.0, 0.0), pd2(3.0, 4.0);

  auto df = distance(pf1, pf2);
  auto dd = distance(pd1, pd2);
  auto dfd = distance(pf1, pd2);
  auto ddf = distance(pd1, pf2);
  static_assert(std::is_same_v<decltype(df), float>);
  static_assert(std::is_same_v<decltype(dd), double>);
  static_assert(std::is_same_v<decltype(dfd), double>);
  static_assert(std::is_same_v<decltype(ddf), double>);
  EXPECT_FLOAT_EQ(df, 5.0f);
  EXPECT_DOUBLE_EQ(dd, 5.0);
  EXPECT_DOUBLE_EQ(dfd, 5.0);
  EXPECT_DOUBLE_EQ(ddf, 5.0);

  LineSegment<point_f> seg_f(point_f(0.0f, 0.0f), point_f(10.0f, 0.0f));
  auto d_seg_f = seg_f.distance(point_f(5.0f, 3.0f));
  static_assert(std::is_same_v<decltype(d_seg_f), float>);
  EXPECT_FLOAT_EQ(d_seg_f, 3.0f);

  Box<point_f> bf(point_f(0.0f, 0.0f), point_f(1.0f, 1.0f));
  auto d_bf_pf = bf.min_distance_sq(point_f(4.0f, 5.0f));
  auto d_bf_pd = bf.min_distance_sq(point_d(4.0, 5.0));
  static_assert(std::is_same_v<decltype(d_bf_pf), float>);
  static_assert(std::is_same_v<decltype(d_bf_pd), double>);
  EXPECT_FLOAT_EQ(d_bf_pf, 25.0f);
  EXPECT_DOUBLE_EQ(d_bf_pd, 25.0);
}

}  // namespace gpuspatial
