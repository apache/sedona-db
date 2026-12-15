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
#include "array_stream.hpp"
#include "test_common.hpp"

#include "gpuspatial/index/rt_spatial_index.hpp"
#include "gpuspatial/loader/device_geometries.hpp"
#include "gpuspatial/refine/rt_spatial_refiner.hpp"

#include "nanoarrow/nanoarrow.hpp"

#include <geos/geom/prep/PreparedGeometry.h>
#include <geos/geom/prep/PreparedGeometryFactory.h>
#include <geos/index/strtree/STRtree.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <chrono>
#include <iomanip>
#include <thread>

#include "gpuspatial/index/rt_spatial_index.cuh"
#include "gpuspatial/refine/rt_spatial_refiner.cuh"
#include "gpuspatial/relate/relate_engine.cuh"

namespace gpuspatial {

void TestJoiner(ArrowSchema* build_schema, std::vector<ArrowArray*>& build_arrays,
                ArrowSchema* probe_schema, std::vector<ArrowArray*>& probe_arrays,
                Predicate predicate, bool pipelined = false) {
  using namespace TestUtils;
  using coord_t = double;
  using fpoint_t = Point<coord_t, 2>;
  using box_t = Box<fpoint_t>;

  auto rt_engine = std::make_shared<RTEngine>();
  {
    std::string ptx_root = TestUtils::GetTestShaderPath();
    auto config = get_default_rt_config(ptx_root);
    rt_engine->Init(config);
  }

  RTSpatialIndexConfig idx_config;
  idx_config.rt_engine = rt_engine;
  auto rt_index = CreateRTSpatialIndex<coord_t, 2>(idx_config);

  RTSpatialRefinerConfig refiner_config;
  refiner_config.rt_engine = rt_engine;
  if (pipelined) {
    refiner_config.pipeline_batches = 10;
  }
  auto rt_refiner = CreateRTSpatialRefiner(refiner_config);

  // Initialize GEOS C++ components
  auto geos_factory = geos::geom::GeometryFactory::create();
  geos::io::WKBReader wkb_reader(*geos_factory);
  geos::index::strtree::STRtree tree(10);

  // Storage for GEOS geometries to ensure they outlive the tree
  // The STRtree stores raw pointers, so we must own the objects
  std::vector<std::unique_ptr<geos::geom::Geometry>> build_geoms_storage;
  size_t total_build_length = 0;
  for (auto& array : build_arrays) {
    total_build_length += array->length;
  }
  build_geoms_storage.reserve(total_build_length);

  size_t tail_build = 0;
  ArrowError error;

  // --- Build Phase ---
  for (auto& array : build_arrays) {
    nanoarrow::UniqueArrayView array_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(array_view.get(), build_schema, &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowArrayViewSetArray(array_view.get(), array, &error), NANOARROW_OK)
        << error.message;

    std::vector<box_t> rects;
    rects.reserve(array->length);

    for (int64_t i = 0; i < array->length; i++) {
      // Parse WKB
      ArrowStringView wkb_view = ArrowArrayViewGetStringUnsafe(array_view.get(), i);
      // Copy the view to a buffer because WKBReader reads from istream or byte array
      // We can cast directly if the underlying type allows
      std::stringstream iss;
      auto geom = wkb_reader.read(reinterpret_cast<const unsigned char*>(wkb_view.data),
                                  wkb_view.size_bytes);

      // Calculate Envelope for GPU Index
      const geos::geom::Envelope* env = geom->getEnvelopeInternal();

      double xmin = 0, ymin = 0, xmax = -1, ymax = -1;
      if (!env->isNull()) {
        xmin = env->getMinX();
        ymin = env->getMinY();
        xmax = env->getMaxX();
        ymax = env->getMaxY();
      }

      box_t bbox(fpoint_t((float)xmin, (float)ymin), fpoint_t((float)xmax, (float)ymax));
      rects.push_back(bbox);

      // Store User Data (global offset)
      size_t global_offset = tail_build + i;
      geom->setUserData((void*)global_offset);

      // Insert into GEOS STRtree
      tree.insert(env, geom.get());

      // Transfer ownership to storage vector
      build_geoms_storage.push_back(std::move(geom));
    }

    rt_index->PushBuild(rects.data(), rects.size());
    tail_build += array->length;

    rt_refiner->PushBuild(array_view.get());
  }

  rt_index->FinishBuilding();
  rt_refiner->FinishBuilding();

  // --- Probe Phase ---
  for (auto& probe_array : probe_arrays) {
    nanoarrow::UniqueArrayView probe_view;
    ASSERT_EQ(ArrowArrayViewInitFromSchema(probe_view.get(), probe_schema, &error),
              NANOARROW_OK)
        << error.message;
    ASSERT_EQ(ArrowArrayViewSetArray(probe_view.get(), probe_array, &error), NANOARROW_OK)
        << error.message;

    std::vector<box_t> queries;
    std::vector<std::unique_ptr<geos::geom::Geometry>> probe_geoms;
    probe_geoms.reserve(probe_array->length);

    for (int64_t i = 0; i < probe_array->length; i++) {
      ArrowBufferView wkb_view = ArrowArrayViewGetBytesUnsafe(probe_view.get(), i);
      auto geom = wkb_reader.read(wkb_view.data.as_uint8, wkb_view.size_bytes);

      const geos::geom::Envelope* env = geom->getEnvelopeInternal();

      double xmin = 0, ymin = 0, xmax = -1, ymax = -1;
      if (!env->isNull()) {
        xmin = env->getMinX();
        ymin = env->getMinY();
        xmax = env->getMaxX();
        ymax = env->getMaxY();
      }

      box_t bbox(fpoint_t((float)xmin, (float)ymin), fpoint_t((float)xmax, (float)ymax));
      queries.push_back(bbox);

      // Store user data as local offset for verification logic
      geom->setUserData((void*)i);
      probe_geoms.push_back(std::move(geom));
    }

    std::vector<uint32_t> build_indices, stream_indices;

    // GPU Probe
    rt_index->Probe(queries.data(), queries.size(), &build_indices, &stream_indices);

    // GPU Refine
    auto new_size = rt_refiner->Refine(probe_view.get(), predicate, build_indices.data(),
                                       stream_indices.data(), build_indices.size());

    build_indices.resize(new_size);
    stream_indices.resize(new_size);

    // --- CPU Verification (GEOS C++) ---
    std::vector<uint32_t> expected_build_indices;
    std::vector<uint32_t> expected_stream_indices;

    ComputeGeosJoin(build_schema, build_arrays, probe_schema,
                    std::vector<ArrowArray*>{probe_array}, predicate,
                    expected_build_indices, expected_stream_indices);

    // Assertions
    ASSERT_EQ(expected_build_indices.size(), build_indices.size());
    ASSERT_EQ(expected_stream_indices.size(), stream_indices.size());

    TestUtils::sort_vectors_by_index(expected_build_indices, expected_stream_indices);
    TestUtils::sort_vectors_by_index(build_indices, stream_indices);

    for (size_t j = 0; j < build_indices.size(); j++) {
      ASSERT_EQ(expected_build_indices[j], build_indices[j]);
      ASSERT_EQ(expected_stream_indices[j], stream_indices[j]);
    }
  }
}

TEST(JoinerTest, PIPContains) {
  using namespace TestUtils;
  auto fs = std::make_shared<arrow::fs::LocalFileSystem>();

  std::vector<std::string> polys{
      GetTestDataPath("synthetic_pip/polygons.parquet"),
      GetTestDataPath("countries/natural-earth_countries_geo.parquet")};
  std::vector<std::string> points{GetTestDataPath("synthetic_pip/points.parquet"),
                                  GetTestDataPath("countries/generated_points.parquet")};

  for (int i = 0; i < polys.size(); i++) {
    auto poly_path = TestUtils::GetTestDataPath(polys[i]);
    auto point_path = TestUtils::GetCanonicalPath(points[i]);
    auto poly_arrays = ReadParquet(poly_path, "geometry", 1000);
    auto point_arrays = ReadParquet(point_path, "geometry", 1000);
    std::vector<nanoarrow::UniqueArray> poly_uniq_arrays, point_uniq_arrays;
    std::vector<nanoarrow::UniqueSchema> poly_uniq_schema, point_uniq_schema;

    for (auto& arr : poly_arrays) {
      ARROW_THROW_NOT_OK(arrow::ExportArray(*arr, poly_uniq_arrays.emplace_back().get(),
                                            poly_uniq_schema.emplace_back().get()));
    }
    for (auto& arr : point_arrays) {
      ARROW_THROW_NOT_OK(arrow::ExportArray(*arr, point_uniq_arrays.emplace_back().get(),
                                            point_uniq_schema.emplace_back().get()));
    }

    std::vector<ArrowArray*> poly_c_arrays, point_c_arrays;
    for (auto& arr : poly_uniq_arrays) {
      poly_c_arrays.push_back(arr.get());
    }
    for (auto& arr : point_uniq_arrays) {
      point_c_arrays.push_back(arr.get());
    }
    TestJoiner(poly_uniq_schema[0].get(), poly_c_arrays, point_uniq_schema[0].get(),
               point_c_arrays, Predicate::kContains);
  }
}

TEST(JoinerTest, PIPContainsPipelined) {
  using namespace TestUtils;
  auto fs = std::make_shared<arrow::fs::LocalFileSystem>();

  std::vector<std::string> polys{
      GetTestDataPath("synthetic_pip/polygons.parquet"),
      GetTestDataPath("countries/natural-earth_countries_geo.parquet")};
  std::vector<std::string> points{GetTestDataPath("synthetic_pip/points.parquet"),
                                  GetTestDataPath("countries/generated_points.parquet")};

  for (int i = 0; i < polys.size(); i++) {
    auto poly_path = TestUtils::GetTestDataPath(polys[i]);
    auto point_path = TestUtils::GetCanonicalPath(points[i]);
    auto poly_arrays = ReadParquet(poly_path, "geometry", 1000);
    auto point_arrays = ReadParquet(point_path, "geometry", 1000);
    std::vector<nanoarrow::UniqueArray> poly_uniq_arrays, point_uniq_arrays;
    std::vector<nanoarrow::UniqueSchema> poly_uniq_schema, point_uniq_schema;

    for (auto& arr : poly_arrays) {
      ARROW_THROW_NOT_OK(arrow::ExportArray(*arr, poly_uniq_arrays.emplace_back().get(),
                                            poly_uniq_schema.emplace_back().get()));
    }
    for (auto& arr : point_arrays) {
      ARROW_THROW_NOT_OK(arrow::ExportArray(*arr, point_uniq_arrays.emplace_back().get(),
                                            point_uniq_schema.emplace_back().get()));
    }

    std::vector<ArrowArray*> poly_c_arrays, point_c_arrays;
    for (auto& arr : poly_uniq_arrays) {
      poly_c_arrays.push_back(arr.get());
    }
    for (auto& arr : point_uniq_arrays) {
      point_c_arrays.push_back(arr.get());
    }
    TestJoiner(poly_uniq_schema[0].get(), poly_c_arrays, point_uniq_schema[0].get(),
               point_c_arrays, Predicate::kContains, true);
  }
}

TEST(JoinerTest, PIPWithin) {
  using namespace TestUtils;
  auto fs = std::make_shared<arrow::fs::LocalFileSystem>();

  std::vector<std::string> polys{
      GetTestDataPath("synthetic_pip/polygons.parquet"),
      GetTestDataPath("countries/natural-earth_countries_geo.parquet")};
  std::vector<std::string> points{GetTestDataPath("synthetic_pip/points.parquet"),
                                  GetTestDataPath("countries/generated_points.parquet")};

  for (int i = 0; i < polys.size(); i++) {
    auto poly_path = TestUtils::GetTestDataPath(polys[i]);
    auto point_path = TestUtils::GetCanonicalPath(points[i]);
    auto poly_arrays = ReadParquet(poly_path, "geometry", 1000);
    auto point_arrays = ReadParquet(point_path, "geometry", 1000);
    std::vector<nanoarrow::UniqueArray> poly_uniq_arrays, point_uniq_arrays;
    std::vector<nanoarrow::UniqueSchema> poly_uniq_schema, point_uniq_schema;

    for (auto& arr : poly_arrays) {
      ARROW_THROW_NOT_OK(arrow::ExportArray(*arr, poly_uniq_arrays.emplace_back().get(),
                                            poly_uniq_schema.emplace_back().get()));
    }
    for (auto& arr : point_arrays) {
      ARROW_THROW_NOT_OK(arrow::ExportArray(*arr, point_uniq_arrays.emplace_back().get(),
                                            point_uniq_schema.emplace_back().get()));
    }

    std::vector<ArrowArray*> poly_c_arrays, point_c_arrays;
    for (auto& arr : poly_uniq_arrays) {
      poly_c_arrays.push_back(arr.get());
    }
    for (auto& arr : point_uniq_arrays) {
      point_c_arrays.push_back(arr.get());
    }
    TestJoiner(point_uniq_schema[0].get(), point_c_arrays, poly_uniq_schema[0].get(),
               poly_c_arrays, Predicate::kWithin);
  }
}

TEST(JoinerTest, PolygonPolygonIntersects) {
  using namespace TestUtils;
  auto fs = std::make_shared<arrow::fs::LocalFileSystem>();

  std::vector<std::string> polys1{GetTestDataPath("synthetic_poly/polygons1.parquet")};
  std::vector<std::string> polys2{GetTestDataPath("synthetic_poly/polygons2.parquet")};

  for (int i = 0; i < polys1.size(); i++) {
    auto poly1_path = TestUtils::GetTestDataPath(polys1[i]);
    auto poly2_path = TestUtils::GetCanonicalPath(polys2[i]);
    auto poly1_arrays = ReadParquet(poly1_path, "geometry", 1000);
    auto point2_arrays = ReadParquet(poly2_path, "geometry", 1000);
    std::vector<nanoarrow::UniqueArray> poly1_uniq_arrays, poly2_uniq_arrays;
    std::vector<nanoarrow::UniqueSchema> poly1_uniq_schema, poly2_uniq_schema;

    for (auto& arr : poly1_arrays) {
      ARROW_THROW_NOT_OK(arrow::ExportArray(*arr, poly1_uniq_arrays.emplace_back().get(),
                                            poly1_uniq_schema.emplace_back().get()));
    }
    for (auto& arr : point2_arrays) {
      ARROW_THROW_NOT_OK(arrow::ExportArray(*arr, poly2_uniq_arrays.emplace_back().get(),
                                            poly2_uniq_schema.emplace_back().get()));
    }

    std::vector<ArrowArray*> poly1_c_arrays, poly2_c_arrays;
    for (auto& arr : poly1_uniq_arrays) {
      poly1_c_arrays.push_back(arr.get());
    }
    for (auto& arr : poly2_uniq_arrays) {
      poly2_c_arrays.push_back(arr.get());
    }
    TestJoiner(poly1_uniq_schema[0].get(), poly1_c_arrays, poly2_uniq_schema[0].get(),
               poly2_c_arrays, Predicate::kIntersects);
  }
}

namespace {

[[maybe_unused]] bool EvaluatePreparedGeosPredicate(
    Predicate predicate, const geos::geom::prep::PreparedGeometry* prep_build,
    const geos::geom::Geometry* build_geom, const geos::geom::Geometry* probe_geom) {
  switch (predicate) {
    case Predicate::kIntersects:
      return prep_build->intersects(probe_geom);
    case Predicate::kContains:
      return prep_build->contains(probe_geom);
    case Predicate::kCovers:
      return prep_build->covers(probe_geom);
    case Predicate::kWithin:
      return prep_build->within(probe_geom);
    case Predicate::kCoveredBy:
      return prep_build->coveredBy(probe_geom);
    case Predicate::kTouches:
      return prep_build->touches(probe_geom);
    case Predicate::kDisjoint:
      return prep_build->disjoint(probe_geom);
    case Predicate::kEquals:
      return build_geom->equals(probe_geom);
    default:
      throw std::out_of_range("Unsupported predicate");
  }
}

std::string ResolveTestDataPath(const std::string& rel_file) {
  const char* env_dir = std::getenv("GPUSPATIAL_TEST_DIR");
  if (env_dir != nullptr && std::string_view(env_dir) != "") {
    std::filesystem::path p = std::filesystem::path(env_dir) / rel_file;
    if (std::filesystem::exists(p)) {
      return p.string();
    }
  }
  std::filesystem::path fallback =
      std::filesystem::path(__FILE__).parent_path() / "data" / rel_file;
  if (std::filesystem::exists(fallback)) {
    return fallback.string();
  }
  try {
    return TestUtils::GetTestDataPath(rel_file);
  } catch (...) {
    return "";
  }
}

std::string ResolveSyntheticPolyPath(const std::string& rel_file) {
  return ResolveTestDataPath(rel_file);
}

}  // namespace

void RunPolygonBenchmarkSuite(const std::string& suite_name, ArrowSchema* build_schema,
                              ArrowArray* build_array, ArrowSchema* probe_schema,
                              ArrowArray* probe_array) {
  using namespace TestUtils;
  using coord_t = double;
  using fpoint_t = Point<coord_t, 2>;
  using box_t = Box<fpoint_t>;
  using Clock = std::chrono::high_resolution_clock;

  ArrowError error;
  nanoarrow::UniqueArrayView build_view, probe_view;
  ASSERT_EQ(ArrowArrayViewInitFromSchema(build_view.get(), build_schema, &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(build_view.get(), build_array, &error), NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewInitFromSchema(probe_view.get(), probe_schema, &error),
            NANOARROW_OK);
  ASSERT_EQ(ArrowArrayViewSetArray(probe_view.get(), probe_array, &error), NANOARROW_OK);

  int64_t n_build = build_array->length;
  int64_t n_probe = probe_array->length;

  std::vector<ArrowBufferView> build_wkbs(n_build), probe_wkbs(n_probe);
  std::vector<box_t> build_boxes(n_build), probe_boxes(n_probe);

  for (int64_t i = 0; i < n_build; ++i) {
    build_wkbs[i] = ArrowArrayViewGetBytesUnsafe(build_view.get(), i);
  }
  for (int64_t i = 0; i < n_probe; ++i) {
    probe_wkbs[i] = ArrowArrayViewGetBytesUnsafe(probe_view.get(), i);
  }

  unsigned int num_threads = std::max(1u, std::thread::hardware_concurrency());

  // 1. Multi-threaded GEOS WKB parse
  std::vector<std::unique_ptr<geos::geom::Geometry>> geos_build_geoms(n_build);
  std::vector<std::unique_ptr<geos::geom::Geometry>> geos_probe_geoms(n_probe);

  auto t_geos_parse_start = Clock::now();
  {
    std::vector<std::thread> workers;
    for (unsigned int tid = 0; tid < num_threads; ++tid) {
      workers.emplace_back([&, tid]() {
        auto local_factory = geos::geom::GeometryFactory::create();
        geos::io::WKBReader local_reader(*local_factory);
        for (int64_t i = tid; i < n_build; i += num_threads) {
          geos_build_geoms[i] =
              local_reader.read(build_wkbs[i].data.as_uint8, build_wkbs[i].size_bytes);
          const auto* env = geos_build_geoms[i]->getEnvelopeInternal();
          build_boxes[i] = box_t(fpoint_t(env->getMinX(), env->getMinY()),
                                 fpoint_t(env->getMaxX(), env->getMaxY()));
        }
        for (int64_t i = tid; i < n_probe; i += num_threads) {
          geos_probe_geoms[i] =
              local_reader.read(probe_wkbs[i].data.as_uint8, probe_wkbs[i].size_bytes);
          const auto* env = geos_probe_geoms[i]->getEnvelopeInternal();
          probe_boxes[i] = box_t(fpoint_t(env->getMinX(), env->getMinY()),
                                 fpoint_t(env->getMaxX(), env->getMaxY()));
        }
      });
    }
    for (auto& w : workers) w.join();
  }
  double geos_parse_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_geos_parse_start).count();

  // 2. GEOS STRtree Filtering Stage
  // 2a. GEOS STRtree Build
  auto t_geos_idx_build_start = Clock::now();
  geos::index::strtree::STRtree geos_rtree(10);
  for (int64_t i = 0; i < n_build; ++i) {
    geos_rtree.insert(geos_build_geoms[i]->getEnvelopeInternal(),
                      reinterpret_cast<void*>(static_cast<uintptr_t>(i)));
  }
  geos_rtree.build();
  double geos_idx_build_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_geos_idx_build_start).count();

  // 2b. GEOS STRtree Query / Probe
  auto t_geos_idx_probe_start = Clock::now();
  std::vector<std::vector<std::pair<uint32_t, uint32_t>>> thread_cands(num_threads);
  {
    std::vector<std::thread> workers;
    for (unsigned int tid = 0; tid < num_threads; ++tid) {
      workers.emplace_back([&, tid]() {
        std::vector<void*> matches;
        for (int64_t p_id = tid; p_id < n_probe; p_id += num_threads) {
          matches.clear();
          geos_rtree.query(geos_probe_geoms[p_id]->getEnvelopeInternal(), matches);
          for (void* m : matches) {
            uint32_t b_id = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(m));
            thread_cands[tid].emplace_back(b_id, static_cast<uint32_t>(p_id));
          }
        }
      });
    }
    for (auto& w : workers) w.join();
  }

  std::vector<uint32_t> cand_build_indices, cand_probe_indices;
  for (const auto& tc : thread_cands) {
    for (const auto& pr : tc) {
      cand_build_indices.push_back(pr.first);
      cand_probe_indices.push_back(pr.second);
    }
  }
  double geos_idx_probe_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_geos_idx_probe_start).count();
  size_t num_candidates = cand_build_indices.size();

  if (num_candidates == 0) {
    std::cout << "\n[" << suite_name << "] No candidate bounding box pairs found.\n";
    return;
  }

  // 3. GEOS PreparedGeometry build based ONLY on the filtering results
  auto t_geos_ref_prep_start = Clock::now();
  std::vector<uint32_t> unique_cand_b = cand_build_indices;
  std::sort(unique_cand_b.begin(), unique_cand_b.end());
  unique_cand_b.erase(std::unique(unique_cand_b.begin(), unique_cand_b.end()),
                      unique_cand_b.end());

  std::vector<std::unique_ptr<geos::geom::prep::PreparedGeometry>> geos_prep_build(n_build);
  {
    std::vector<std::thread> workers;
    for (unsigned int tid = 0; tid < num_threads; ++tid) {
      workers.emplace_back([&, tid]() {
        for (size_t k = tid; k < unique_cand_b.size(); k += num_threads) {
          uint32_t b_id = unique_cand_b[k];
          geos_prep_build[b_id] =
              geos::geom::prep::PreparedGeometryFactory::prepare(geos_build_geoms[b_id].get());
        }
      });
    }
    for (auto& w : workers) w.join();
  }
  double geos_ref_prep_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_geos_ref_prep_start).count();

  // 4. GEOS Refine (Intersects predicate only)
  std::vector<uint8_t> geos_keep(num_candidates, 0);
  auto t_geos_ref_eval_start = Clock::now();
  {
    std::vector<std::thread> workers;
    for (unsigned int tid = 0; tid < num_threads; ++tid) {
      workers.emplace_back([&, tid]() {
        for (size_t k = 0; k < num_candidates; ++k) {
          uint32_t b_id = cand_build_indices[k];
          if (b_id % num_threads != tid) continue;
          uint32_t p_id = cand_probe_indices[k];
          if (geos_prep_build[b_id]->intersects(geos_probe_geoms[p_id].get())) {
            geos_keep[k] = 1;
          }
        }
      });
    }
    for (auto& w : workers) w.join();
  }
  double geos_ref_eval_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_geos_ref_eval_start).count();
  double geos_filter_ms = geos_idx_build_ms + geos_idx_probe_ms;
  double geos_refine_ms = geos_parse_ms + geos_ref_prep_ms + geos_ref_eval_ms;
  double geos_total_e2e_ms = geos_filter_ms + geos_refine_ms;

  std::vector<std::pair<uint32_t, uint32_t>> geos_pairs;
  for (size_t k = 0; k < num_candidates; ++k) {
    if (geos_keep[k]) {
      geos_pairs.emplace_back(cand_build_indices[k], cand_probe_indices[k]);
    }
  }
  std::sort(geos_pairs.begin(), geos_pairs.end());

  // 5. GPU Pipeline
  auto rt_engine = std::make_shared<RTEngine>();
  rt_engine->Init(get_default_rt_config(TestUtils::GetTestShaderPath()));

  // A. GPU Spatial Index Build (PushBuild + FinishBuilding)
  auto t_gpu_idx_build_start = Clock::now();
  RTSpatialIndexConfig idx_config;
  idx_config.rt_engine = rt_engine;
  auto rt_index = CreateRTSpatialIndex<coord_t, 2>(idx_config);
  rt_index->PushBuild(build_boxes.data(), build_boxes.size());
  rt_index->FinishBuilding();
  double gpu_idx_build_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_gpu_idx_build_start).count();

  // B. GPU Spatial Index Probe
  auto t_gpu_idx_probe_start = Clock::now();
  std::vector<uint32_t> gpu_idx_b, gpu_idx_p;
  rt_index->Probe(probe_boxes.data(), probe_boxes.size(), &gpu_idx_b, &gpu_idx_p);
  double gpu_idx_probe_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_gpu_idx_probe_start).count();

  // C. GPU RTSpatialRefiner Build (PushBuild + FinishBuilding)
  auto t_gpu_ref_build_start = Clock::now();
  RTSpatialRefinerConfig refiner_config;
  refiner_config.rt_engine = rt_engine;
  auto rt_refiner = CreateRTSpatialRefiner(refiner_config);
  rt_refiner->PushBuild(build_view.get());
  rt_refiner->FinishBuilding();
  double gpu_ref_build_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_gpu_ref_build_start).count();

  // D. GPU RTSpatialRefiner Refine on candidate pairs
  std::vector<uint32_t> gpu_b = cand_build_indices;
  std::vector<uint32_t> gpu_p = cand_probe_indices;
  auto t_gpu_ref_eval_start = Clock::now();
  size_t gpu_count = rt_refiner->Refine(probe_view.get(), Predicate::kIntersects,
                                        gpu_b.data(), gpu_p.data(), gpu_b.size());
  double gpu_ref_eval_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - t_gpu_ref_eval_start).count();
  gpu_b.resize(gpu_count);
  gpu_p.resize(gpu_count);

  std::vector<std::pair<uint32_t, uint32_t>> gpu_pairs;
  for (size_t k = 0; k < gpu_count; ++k) {
    gpu_pairs.emplace_back(gpu_b[k], gpu_p[k]);
  }
  std::sort(gpu_pairs.begin(), gpu_pairs.end());

  double gpu_filter_ms = gpu_idx_build_ms + gpu_idx_probe_ms;
  double gpu_refine_ms = gpu_ref_build_ms + gpu_ref_eval_ms;
  double gpu_total_e2e_ms = gpu_filter_ms + gpu_refine_ms;

  std::cout << "\n====================================================================\n"
            << "[" << suite_name << "] Polygon Intersects Benchmark & Parity (Threads = "
            << num_threads << ")\n"
            << "Build polygons: " << n_build << ", Probe polygons: " << n_probe
            << ", Candidate pairs: " << num_candidates << "\n"
            << "Unique candidate build polygons prepared: " << unique_cand_b.size()
            << " / " << n_build << "\n"
            << "--------------------------------------------------------------------\n"
            << std::left << std::setw(28) << "STAGE"
            << " | " << std::setw(12) << "GPU"
            << " | " << std::setw(14) << "GEOS (MT " + std::to_string(num_threads) + "T)"
            << " | SPEEDUP\n"
            << "--------------------------------------------------------------------\n"
            << std::setw(28) << "1. Filter (Index R-tree)"
            << " | " << std::setw(9) << std::fixed << std::setprecision(2) << gpu_filter_ms << " ms"
            << " | " << std::setw(11) << geos_filter_ms << " ms"
            << " | " << (geos_filter_ms / std::max(0.001, gpu_filter_ms)) << "x\n"
            << std::setw(28) << "2. Refine (Spatial Refine)"
            << " | " << std::setw(9) << gpu_refine_ms << " ms"
            << " | " << std::setw(11) << geos_refine_ms << " ms"
            << " | " << (geos_refine_ms / std::max(0.001, gpu_refine_ms)) << "x\n"
            << "--------------------------------------------------------------------\n"
            << std::setw(28) << "TOTAL END-TO-END"
            << " | " << std::setw(9) << gpu_total_e2e_ms << " ms"
            << " | " << std::setw(11) << geos_total_e2e_ms << " ms"
            << " | " << (geos_total_e2e_ms / std::max(0.001, gpu_total_e2e_ms)) << "x\n"
            << "====================================================================\n"
            << "Details GPU: build=" << gpu_ref_build_ms << " ms, eval=" << gpu_ref_eval_ms << " ms\n"
            << "Details GEOS: parse=" << geos_parse_ms << " ms, prep=" << geos_ref_prep_ms << " ms, eval=" << geos_ref_eval_ms << " ms\n"
            << "Hits: " << gpu_pairs.size() << " | Parity: "
            << (gpu_pairs == geos_pairs ? "MATCH" : "MISMATCH") << "\n"
            << "====================================================================\n";

  EXPECT_EQ(gpu_pairs, geos_pairs) << "GPU RT vs GEOS mismatch on Intersects";
}

TEST(JoinerTest, SpatialBenchBuildingVsZoneBenchmark) {
  using namespace TestUtils;

  const std::string building_path = ResolveTestDataPath("spatialbench/building");
  const std::string zone_path = ResolveTestDataPath("spatialbench/zone");

  if (building_path.empty() || zone_path.empty() ||
      !std::filesystem::exists(building_path) || !std::filesystem::exists(zone_path)) {
    GTEST_SKIP() << "SpatialBench dataset not found at test/data/spatialbench";
  }

  // Load building (build side)
  auto build_arrays = ReadParquet(building_path, "b_boundary", 65536);
  ASSERT_FALSE(build_arrays.empty());
  std::shared_ptr<arrow::Array> build_arr =
      (build_arrays.size() == 1) ? build_arrays[0]
                                 : arrow::Concatenate(build_arrays).ValueOrDie();

  // Load all zone partitions (probe side)
  auto probe_arrays = ReadParquet(zone_path, "z_boundary", 65536);
  ASSERT_FALSE(probe_arrays.empty());
  std::shared_ptr<arrow::Array> probe_arr =
      (probe_arrays.size() == 1) ? probe_arrays[0]
                                 : arrow::Concatenate(probe_arrays).ValueOrDie();

  nanoarrow::UniqueArray build_uarray, probe_uarray;
  nanoarrow::UniqueSchema build_uschema, probe_uschema;
  ARROW_THROW_NOT_OK(
      arrow::ExportArray(*build_arr, build_uarray.get(), build_uschema.get()));
  ARROW_THROW_NOT_OK(
      arrow::ExportArray(*probe_arr, probe_uarray.get(), probe_uschema.get()));

  RunPolygonBenchmarkSuite("SpatialBench SF-1 (building vs full zone)",
                           build_uschema.get(), build_uarray.get(),
                           probe_uschema.get(), probe_uarray.get());
}

TEST(JoinerTest, PolygonPolygonMultiThreadBenchmarkAndParity) {
  using namespace TestUtils;

  // Suite 1: Synthetic Polygons (10,000 x 10,000 ~7-vertex polygons)
  {
    auto poly1_path = ResolveSyntheticPolyPath("synthetic_poly/polygons1.parquet");
    auto poly2_path = ResolveSyntheticPolyPath("synthetic_poly/polygons2.parquet");

    if (std::filesystem::exists(poly1_path) && std::filesystem::exists(poly2_path)) {
      auto poly1_arrays = ReadParquet(poly1_path, "geometry", 10000);
      auto poly2_arrays = ReadParquet(poly2_path, "geometry", 10000);

      std::vector<nanoarrow::UniqueArray> build_uniq_arrays, probe_uniq_arrays;
      std::vector<nanoarrow::UniqueSchema> build_uniq_schema, probe_uniq_schema;
      for (auto& arr : poly1_arrays) {
        ARROW_THROW_NOT_OK(arrow::ExportArray(*arr, build_uniq_arrays.emplace_back().get(),
                                              build_uniq_schema.emplace_back().get()));
      }
      for (auto& arr : poly2_arrays) {
        ARROW_THROW_NOT_OK(arrow::ExportArray(*arr, probe_uniq_arrays.emplace_back().get(),
                                              probe_uniq_schema.emplace_back().get()));
      }
      RunPolygonBenchmarkSuite("Synthetic ~7-Vertex Polygons", build_uniq_schema[0].get(),
                               build_uniq_arrays[0].get(), probe_uniq_schema[0].get(),
                               probe_uniq_arrays[0].get());
    }
  }

  // Suite 2: Complex Polygons (10,000 x 10,000 256-vertex polygons with varying radii)
  {
    auto make_wavy_poly_wkt = [](double cx, double cy, double base_r, int n_verts,
                                 double phase) {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(6) << "POLYGON ((";
      double first_x = 0.0, first_y = 0.0;
      for (int k = 0; k < n_verts; ++k) {
        double angle = 2.0 * M_PI * k / n_verts;
        double r = base_r * (1.0 + 0.15 * std::sin(7.0 * angle + phase));
        double x = cx + r * std::cos(angle);
        double y = cy + r * std::sin(angle);
        if (k == 0) {
          first_x = x;
          first_y = y;
        }
        oss << x << " " << y << ", ";
      }
      oss << first_x << " " << first_y << "))";
      return oss.str();
    };

    std::vector<std::string> build_wkts, probe_wkts;
    const int grid_n = 100;  // 100 x 100 = 10,000 complex polygons per side
    const int n_verts = 256;
    for (int gx = 0; gx < grid_n; ++gx) {
      for (int gy = 0; gy < grid_n; ++gy) {
        double cx = gx * 10.0;
        double cy = gy * 10.0;
        build_wkts.push_back(make_wavy_poly_wkt(cx, cy, 8.0, n_verts, 0.1 * (gx + gy)));
        // Half of probes are smaller (some contained/within), half are shifted/overlapping
        if ((gx + gy) % 4 == 0) {
          probe_wkts.push_back(
              make_wavy_poly_wkt(cx, cy, 4.0, n_verts, 0.2 * (gx + gy)));
        } else {
          probe_wkts.push_back(make_wavy_poly_wkt(cx + 4.5, cy + 3.5, 7.5, n_verts,
                                                  0.3 * (gx + gy)));
        }
      }
    }

    nanoarrow::UniqueArrayStream build_stream, probe_stream;
    ArrayStreamFromWKT({build_wkts}, GEOARROW_TYPE_WKB, build_stream.get());
    ArrayStreamFromWKT({probe_wkts}, GEOARROW_TYPE_WKB, probe_stream.get());

    nanoarrow::UniqueSchema build_schema, probe_schema;
    nanoarrow::UniqueArray build_arr, probe_arr;
    ArrowError error;
    ASSERT_EQ(ArrowArrayStreamGetSchema(build_stream.get(), build_schema.get(), &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStreamGetNext(build_stream.get(), build_arr.get(), &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStreamGetSchema(probe_stream.get(), probe_schema.get(), &error),
              NANOARROW_OK);
    ASSERT_EQ(ArrowArrayStreamGetNext(probe_stream.get(), probe_arr.get(), &error),
              NANOARROW_OK);

    RunPolygonBenchmarkSuite("Complex 256-Vertex Polygons", build_schema.get(),
                             build_arr.get(), probe_schema.get(), probe_arr.get());
  }
}

}  // namespace gpuspatial
