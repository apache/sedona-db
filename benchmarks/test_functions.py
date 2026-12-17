# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
from scalar import benchmark_scalar, scalar_cases
from sedonadb.testing import PostGISSingleThread, SedonaDBSingleThread


class TestBenchFunctions:
    @scalar_cases(
        ["polygons_simple", "polygons_complex"],
        geopolars_tables=["polygons_simple", "polygons_complex"],
    )
    def test_st_area(self, benchmark, eng, table):
        benchmark_scalar(
            benchmark, eng, table, "ST_Area(geom1)", lambda geo: geo.area("geom1")
        )

    @scalar_cases(["points_simple"])
    def test_st_azimuth(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_Azimuth(geom1, geom2)")

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_buffer(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_Buffer(geom1, 2.0)")

    @scalar_cases(
        ["polygons_simple", "polygons_complex"],
        geopolars_tables=["polygons_simple", "polygons_complex"],
    )
    def test_st_centroid(self, benchmark, eng, table):
        benchmark_scalar(
            benchmark,
            eng,
            table,
            "ST_Centroid(geom1)",
            lambda geo: geo.to_wkb(geo.centroid("geom1")),
        )

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_dimension(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_Dimension(geom1)")

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_dump(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_Dump(geom1)")

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_envelope(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_Envelope(geom1)")

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_flipcoordinates(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_FlipCoordinates(geom1)")

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_geometrytype(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_GeometryType(geom1)")

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_hasm(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_HasM(geom1)")

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_hasz(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_HasZ(geom1)")

    @scalar_cases(
        ["collections_simple", "collections_complex"],
        engines=(SedonaDBSingleThread, PostGISSingleThread),
    )
    def test_st_iscollection(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_IsCollection(geom1)")

    @scalar_cases(
        ["segments_large", "collections_simple", "collections_complex"],
        geopolars_tables=["segments_large"],
    )
    def test_st_length(self, benchmark, eng, table):
        benchmark_scalar(
            benchmark, eng, table, "ST_Length(geom1)", lambda geo: geo.length("geom1")
        )

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_numgeometries(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_NumGeometries(geom1)")

    @scalar_cases(
        ["polygons_simple", "polygons_complex"],
        geopolars_tables=["polygons_simple", "polygons_complex"],
    )
    def test_st_perimeter(self, benchmark, eng, table):
        benchmark_scalar(
            benchmark,
            eng,
            table,
            "ST_Perimeter(geom1)",
            lambda geo: geo.length(geo.boundary("geom1")),
        )

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_points(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_Points(geom1)")

    @scalar_cases(["collections_simple", "segments_large"])
    def test_st_pointn(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_PointN(geom1, 3)")

    @scalar_cases(
        ["collections_simple", "segments_large"], geopolars_tables=["segments_large"]
    )
    def test_st_reverse(self, benchmark, eng, table):
        benchmark_scalar(
            benchmark,
            eng,
            table,
            "ST_Reverse(geom1)",
            lambda geo: geo.to_wkb(geo.reverse("geom1")),
        )

    @scalar_cases(["collections_simple", "segments_large"])
    def test_st_start_point(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_StartPoint(geom1)")

    @scalar_cases(["collections_simple", "segments_large"])
    def test_st_end_point(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_EndPoint(geom1)")

    @scalar_cases(["collections_simple", "collections_complex"])
    def test_st_zmflag(self, benchmark, eng, table):
        benchmark_scalar(benchmark, eng, table, "ST_ZmFlag(geom1)")
