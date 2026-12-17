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
from sedonadb.testing import (
    DuckDBSingleThread,
    PostGISSingleThread,
    SedonaDBSingleThread,
)

SQL_ENGINES = (SedonaDBSingleThread, PostGISSingleThread, DuckDBSingleThread)
GEOPOLARS = "GeoPolarsSingleThread"

# Geometry type and vertex range for each of the original scalar workloads.
TABLES = {
    "points_simple": ("Point", None),
    "segments_large": ("LineString", [2, 10]),
    "polygons_simple": ("Polygon", [10, 10]),
    "polygons_complex": ("Polygon", [500, 500]),
    "collections_simple": ("GeometryCollection", [10, 10]),
    "collections_complex": ("GeometryCollection", [500, 500]),
}


def scalar_cases(tables, engines=SQL_ENGINES, *, geopolars_tables=()):
    cases = []
    for table in tables:
        cases.extend((table, engine) for engine in engines)
        if table in geopolars_tables:
            cases.append((table, GEOPOLARS))
    return pytest.mark.parametrize("table,eng", cases)


@lru_cache(maxsize=1)
def scalar_input(table):
    geom_type, vertices = TABLES[table]
    options = {
        "geom_type": geom_type,
        "num_rows": int(os.environ.get("SEDONADB_BENCH_ROWS", "100000")),
        "size": [1.0, 15.0],
    }
    if vertices is not None:
        options["num_vertices"] = vertices

    # Pair two seeded samples by generator ID so every engine sees the same rows.
    left = json.dumps(dict(options, seed=42, bounds=[0.0, 0.0, 80.0, 100.0]))
    right = json.dumps(dict(options, seed=43, bounds=[20.0, 0.0, 100.0, 100.0]))
    return SedonaDBSingleThread().execute_and_collect(f"""
        SELECT l.geometry AS geom1, r.geometry AS geom2
        FROM sd_random_geometry('{left}') l
        JOIN sd_random_geometry('{right}') r USING (id)
    """)


def benchmark_scalar(benchmark, eng, table, projection, geo_expr=None):
    if eng == GEOPOLARS:
        if geo_expr is None:
            pytest.fail(
                f"{table} is in geopolars_tables but this test passes no geo_expr"
            )

        # Polars initializes its process-wide thread pool on first use.
        os.environ.setdefault("POLARS_MAX_THREADS", "1")
        geo = pytest.importorskip("geopolars")
        import polars as pl

        if pl.thread_pool_size() != 1:
            pytest.fail(
                "Run single-thread GeoPolars benchmarks with POLARS_MAX_THREADS=1"
            )
        dtype = {
            "Point": geo.PointXY,
            "LineString": geo.LineStringXY,
            "Polygon": geo.PolygonXY,
        }[TABLES[table][0]]
        frame = pl.from_arrow(scalar_input(table)).select(
            geo.from_wkb("geom1", dtype), geo.from_wkb("geom2", dtype)
        )
        expr = geo_expr(geo)
        benchmark(lambda: frame.select(expr).to_arrow())
    else:
        with eng.create_or_skip() as engine:
            engine.create_table_arrow(table, scalar_input(table))
            benchmark(engine.execute_and_collect, f"SELECT {projection} FROM {table}")
