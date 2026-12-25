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
import json
import os
from functools import lru_cache

import pytest
from sedonadb.testing import SedonaDB, SedonaDBSingleThread


@lru_cache(maxsize=1)
def item_crs_input(num_rows):
    options = json.dumps(
        {
            "geom_type": "Point",
            "num_rows": num_rows,
            # Match DataFusion's default batch size rather than sd_random_geometry's 1024.
            "rows_per_batch": 8192,
            # Northern hemisphere points keep UTM zone EPSG codes in 32601..32660.
            "bounds": [-180.0, 0.0, 180.0, 90.0],
            "seed": 9547290,
        }
    )
    return SedonaDBSingleThread().execute_and_collect(f"""
        SELECT
            (32601 + floor((ST_X(geometry) + 180) / 6))::INTEGER AS utm_srid,
            3857 AS srid_array,
            ST_SetSRID(geometry, 4326) AS geom,
            ST_SetSRID(geometry, id - id + 4326) AS item_crs
        FROM sd_random_geometry('{options}')
    """)


def _benchmark_query(benchmark, eng, query):
    num_rows = int(os.environ.get("SEDONADB_BENCH_ROWS", "100000"))
    with eng.create_or_skip() as engine:
        engine.create_table_arrow("pts", item_crs_input(num_rows))
        benchmark(engine.execute_and_collect, query)


class TestBenchItemCrs:
    @pytest.mark.parametrize("eng", [SedonaDBSingleThread])
    @pytest.mark.parametrize("crs", ["type_level", "item_level"])
    def test_st_transform(self, benchmark, eng, crs):
        target = "3857" if crs == "type_level" else "srid_array"
        _benchmark_query(
            benchmark, eng, f"SELECT ST_Transform(geom, {target}) FROM pts"
        )

    @pytest.mark.parametrize("eng", [SedonaDBSingleThread])
    @pytest.mark.parametrize("crs", ["type_level", "item_level"])
    def test_st_setsrid(self, benchmark, eng, crs):
        target = "3857" if crs == "type_level" else "srid_array"
        _benchmark_query(benchmark, eng, f"SELECT ST_SetSRID(geom, {target}) FROM pts")

    @pytest.mark.parametrize("eng", [SedonaDBSingleThread])
    @pytest.mark.parametrize("crs", ["type_level", "item_level"])
    def test_st_intersects(self, benchmark, eng, crs):
        col = "geom" if crs == "type_level" else "item_crs"
        _benchmark_query(benchmark, eng, f"SELECT ST_Intersects({col}, {col}) FROM pts")

    @pytest.mark.parametrize("eng", [SedonaDBSingleThread])
    @pytest.mark.parametrize("crs", ["type_level", "item_level"])
    def test_st_envelope(self, benchmark, eng, crs):
        col = "geom" if crs == "type_level" else "item_crs"
        _benchmark_query(benchmark, eng, f"SELECT ST_Envelope({col}) FROM pts")

    @pytest.mark.parametrize("eng", [SedonaDB])
    def test_utm_buffer(self, benchmark, eng):
        _benchmark_query(
            benchmark,
            eng,
            "SELECT ST_Transform(ST_Buffer(ST_Transform(geom, utm_srid), 1000), 4326) "
            "AS buffered FROM pts",
        )
