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
import re
import tempfile
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import sedonadb
from sedonadb.testing import PostGIS, SedonaDB, random_geometry, skip_if_not_exists
from shapely.geometry import Point


@pytest.mark.parametrize(
    "join_type", ["INNER JOIN", "LEFT OUTER JOIN", "RIGHT OUTER JOIN"]
)
@pytest.mark.parametrize(
    "on",
    [
        "ST_Intersects(sjoin_point.geometry, sjoin_polygon.geometry)",
        "ST_Within(sjoin_point.geometry, sjoin_polygon.geometry)",
        "ST_Contains(sjoin_polygon.geometry, sjoin_point.geometry)",
        "ST_DWithin(sjoin_point.geometry, sjoin_polygon.geometry, 1.0)",
        "ST_DWithin(sjoin_point.geometry, sjoin_polygon.geometry, sjoin_point.dist / 100)",
        "ST_DWithin(sjoin_point.geometry, sjoin_polygon.geometry, sjoin_polygon.dist / 100)",
    ],
)
def test_spatial_join(join_type, on):
    with (
        SedonaDB.create_or_skip() as eng_sedonadb,
        PostGIS.create_or_skip() as eng_postgis,
    ):
        df_point = random_geometry("Point", 100, seed=42)
        df_polygon = random_geometry(
            "Polygon", 100, hole_rate=0.5, num_vertices=(2, 10), seed=43
        )

        eng_sedonadb.create_table_arrow("sjoin_point", df_point)
        eng_sedonadb.create_table_arrow("sjoin_polygon", df_polygon)
        eng_postgis.create_table_arrow("sjoin_point", df_point)
        eng_postgis.create_table_arrow("sjoin_polygon", df_polygon)

        sql = f"""
               SELECT sjoin_point.id id0, sjoin_polygon.id id1
               FROM sjoin_point {join_type} sjoin_polygon
               ON {on}
               ORDER BY id0, id1
               """

        sedonadb_results = eng_sedonadb.execute_and_collect(sql).to_pandas()
        assert len(sedonadb_results) > 0
        eng_postgis.assert_query_result(sql, sedonadb_results)


def test_spatial_left_join_with_empty_left_side(con):
    left = con.sql("SELECT ST_Point(0.0, 0.0) AS g, 1 AS x").alias("l")
    left_empty = left.filter(left["x"] > 99)
    right = con.sql("SELECT ST_Point(0.0, 0.0) AS g2, 2 AS y").alias("r")

    result = left_empty.join(
        right,
        on=left_empty["g"].funcs.st_intersects(right["g2"]),
        how="left",
    ).to_arrow_table()

    assert result.num_rows == 0
    assert result.schema.names == ["g", "x", "g2", "y"]


def _plan_text(df):
    query_plan = df.to_pandas()
    return "\n".join(query_plan.iloc[:, 1].astype(str).tolist())


def _spatial_join_side_file_names(plan_text):
    """Extract the left/right parquet file names used by `SpatialJoinExec`.

    Example input:
        SpatialJoinExec: join_type=Inner, on=ST_intersects(geo_right@0, geo_left@0)
          ProjectionExec: expr=[geometry@0 as geo_right]
            DataSourceExec: file_groups={1 group: [[.../natural-earth_countries_geo.parquet]]}, projection=[geometry], file_type=parquet
          ProbeShuffleExec: partitioning=RoundRobinBatch(1)
            ProjectionExec: expr=[geometry@0 as geo_left]
              DataSourceExec: file_groups={1 group: [[.../natural-earth_cities_geo.parquet]]}, projection=[geometry], file_type=parquet

    Example output:
        ["natural-earth_countries_geo", "natural-earth_cities_geo"]
    """
    spatial_join_idx = plan_text.find("SpatialJoinExec:")
    assert spatial_join_idx != -1, plan_text

    file_names = re.findall(
        r"DataSourceExec:.*?/([^/\]]+)\.parquet", plan_text[spatial_join_idx:]
    )
    assert len(file_names) >= 2, plan_text
    return file_names[:2]


def test_spatial_join_reordering_can_be_disabled_e2e(geoarrow_data):
    path_left = (
        geoarrow_data / "natural-earth" / "files" / "natural-earth_cities_geo.parquet"
    )
    path_right = (
        geoarrow_data
        / "natural-earth"
        / "files"
        / "natural-earth_countries_geo.parquet"
    )
    skip_if_not_exists(path_left)
    skip_if_not_exists(path_right)

    with SedonaDB.create_or_skip() as eng_sedonadb:
        sql = f"""
            SELECT t1.name
            FROM '{path_left}' AS t1
            JOIN '{path_right}' AS t2
            ON ST_Intersects(t1.geometry, t2.geometry)
        """

        # Test 1: regular run swaps the join order
        plan_text = _plan_text(eng_sedonadb.con.sql(f"EXPLAIN {sql}"))
        print(f"Plan with reordering enabled:\n{plan_text}")
        assert _spatial_join_side_file_names(plan_text) == [
            "natural-earth_countries_geo",
            "natural-earth_cities_geo",
        ], plan_text

        result_with_reordering = (
            eng_sedonadb.execute_and_collect(sql)
            .to_pandas()
            .sort_values("name")
            .reset_index(drop=True)
        )
        assert len(result_with_reordering) > 0

        # Test 2: with config disabled, join won't reorder
        eng_sedonadb.con.sql(
            "SET sedona.spatial_join.spatial_join_reordering TO false"
        ).execute()

        plan_text = _plan_text(eng_sedonadb.con.sql(f"EXPLAIN {sql}"))
        print(f"Plan with reordering disabled:\n{plan_text}")
        assert _spatial_join_side_file_names(plan_text) == [
            "natural-earth_cities_geo",
            "natural-earth_countries_geo",
        ], plan_text

        result_without_reordering = (
            eng_sedonadb.execute_and_collect(sql)
            .to_pandas()
            .sort_values("name")
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            result_without_reordering,
            result_with_reordering,
        )


@pytest.mark.parametrize(
    "join_type",
    [
        "LEFT SEMI JOIN",
        "LEFT ANTI JOIN",
        "RIGHT SEMI JOIN",
        "RIGHT ANTI JOIN",
    ],
)
@pytest.mark.parametrize(
    "on",
    [
        "ST_Intersects(sjoin_point.geometry, sjoin_polygon.geometry)",
        "ST_Within(sjoin_point.geometry, sjoin_polygon.geometry)",
        "ST_Contains(sjoin_polygon.geometry, sjoin_point.geometry)",
        "ST_DWithin(sjoin_point.geometry, sjoin_polygon.geometry, 1.0)",
        "ST_DWithin(sjoin_point.geometry, sjoin_polygon.geometry, sjoin_point.dist / 100)",
        "ST_DWithin(sjoin_point.geometry, sjoin_polygon.geometry, sjoin_polygon.dist / 100)",
    ],
)
def test_spatial_join_semi_anti(join_type, on):
    with (
        SedonaDB.create_or_skip() as eng_sedonadb,
        PostGIS.create_or_skip() as eng_postgis,
    ):
        options = json.dumps(
            {
                "geom_type": "Point",
                "polygon_hole_rate": 0.5,
                "num_parts_range": [2, 10],
                "vertices_per_linestring_range": [2, 10],
                "seed": 42,
            }
        )
        df_point = eng_sedonadb.execute_and_collect(
            f"SELECT * FROM sd_random_geometry('{options}') LIMIT 100"
        )
        options = json.dumps(
            {
                "geom_type": "Polygon",
                "polygon_hole_rate": 0.5,
                "num_parts_range": [2, 10],
                "vertices_per_linestring_range": [2, 10],
                "seed": 43,
            }
        )
        df_polygon = eng_sedonadb.execute_and_collect(
            f"SELECT * FROM sd_random_geometry('{options}') LIMIT 100"
        )
        eng_sedonadb.create_table_arrow("sjoin_point", df_point)
        eng_sedonadb.create_table_arrow("sjoin_polygon", df_polygon)
        eng_postgis.create_table_arrow("sjoin_point", df_point)
        eng_postgis.create_table_arrow("sjoin_polygon", df_polygon)

        is_left = join_type.startswith("LEFT")
        is_semi = "SEMI" in join_type

        if is_left:
            sedona_sql = f"""
                SELECT sjoin_point.id id0
                FROM sjoin_point {join_type} sjoin_polygon
                ON {on}
                ORDER BY id0
            """
            exists = f"EXISTS (SELECT 1 FROM sjoin_polygon WHERE {on})"
            where = exists if is_semi else f"NOT {exists}"
            postgis_sql = f"""
                SELECT sjoin_point.id id0
                FROM sjoin_point
                WHERE {where}
                ORDER BY id0
            """
        else:
            sedona_sql = f"""
                SELECT sjoin_polygon.id id1
                FROM sjoin_point {join_type} sjoin_polygon
                ON {on}
                ORDER BY id1
            """
            exists = f"EXISTS (SELECT 1 FROM sjoin_point WHERE {on})"
            where = exists if is_semi else f"NOT {exists}"
            postgis_sql = f"""
                SELECT sjoin_polygon.id id1
                FROM sjoin_polygon
                WHERE {where}
                ORDER BY id1
            """

        sedonadb_results = eng_sedonadb.execute_and_collect(sedona_sql).to_pandas()
        assert len(sedonadb_results) > 0
        eng_postgis.assert_query_result(postgis_sql, sedonadb_results)


@pytest.mark.parametrize(
    "outer",
    ["point", "polygon"],
)
@pytest.mark.parametrize(
    "on",
    [
        "ST_Intersects(sjoin_point.geometry, sjoin_polygon.geometry)",
        "ST_Within(sjoin_point.geometry, sjoin_polygon.geometry)",
        "ST_DWithin(sjoin_point.geometry, sjoin_polygon.geometry, 1.0)",
    ],
)
def test_spatial_mark_join_via_correlated_exists(outer, on):
    with (
        SedonaDB.create_or_skip() as eng_sedonadb,
        PostGIS.create_or_skip() as eng_postgis,
    ):
        options = json.dumps(
            {
                "geom_type": "Point",
                "polygon_hole_rate": 0.5,
                "num_parts_range": [2, 10],
                "vertices_per_linestring_range": [2, 10],
                "seed": 42,
            }
        )
        df_point = eng_sedonadb.execute_and_collect(
            f"SELECT * FROM sd_random_geometry('{options}') LIMIT 100"
        )
        options = json.dumps(
            {
                "geom_type": "Polygon",
                "polygon_hole_rate": 0.5,
                "num_parts_range": [2, 10],
                "vertices_per_linestring_range": [2, 10],
                "seed": 43,
            }
        )
        df_polygon = eng_sedonadb.execute_and_collect(
            f"SELECT * FROM sd_random_geometry('{options}') LIMIT 100"
        )
        eng_sedonadb.create_table_arrow("sjoin_point", df_point)
        eng_sedonadb.create_table_arrow("sjoin_polygon", df_polygon)
        eng_postgis.create_table_arrow("sjoin_point", df_point)
        eng_postgis.create_table_arrow("sjoin_polygon", df_polygon)

        if outer == "point":
            sql = f"""
                SELECT sjoin_point.id id0
                FROM sjoin_point
                WHERE sjoin_point.id = 1 OR EXISTS (SELECT 1 FROM sjoin_polygon WHERE {on})
                ORDER BY id0
            """
        else:
            sql = f"""
                SELECT sjoin_polygon.id id1, ST_AsBinary(sjoin_polygon.geometry) geom
                FROM sjoin_polygon
                WHERE sjoin_polygon.id = 1 OR EXISTS (SELECT 1 FROM sjoin_point WHERE {on})
                ORDER BY id1
            """

        # Verify the physical query plan contains a Mark join
        query_plan = eng_sedonadb.execute_and_collect(f"EXPLAIN {sql}").to_pandas()
        plan_text = "\n".join(query_plan.iloc[:, 1].astype(str).tolist())
        assert any(
            "SpatialJoinExec" in line and ("LeftMark" in line or "RightMark" in line)
            for line in plan_text.splitlines()
        ), plan_text

        sedonadb_results = eng_sedonadb.execute_and_collect(sql).to_pandas()
        assert len(sedonadb_results) > 0
        eng_postgis.assert_query_result(sql, sedonadb_results)


def test_query_window_in_subquery():
    with (
        SedonaDB.create_or_skip() as eng_sedonadb,
        PostGIS.create_or_skip() as eng_postgis,
    ):
        df_point = random_geometry("Point", 100, seed=100)
        df_polygon = random_geometry(
            "Polygon", 100, hole_rate=0.5, num_vertices=(2, 10), size=(50, 60), seed=999
        )

        eng_sedonadb.create_table_arrow("sjoin_point", df_point)
        eng_sedonadb.create_table_arrow("sjoin_polygon", df_polygon)
        eng_postgis.create_table_arrow("sjoin_point", df_point)
        eng_postgis.create_table_arrow("sjoin_polygon", df_polygon)

        # This should be optimized to a spatial join
        sql = """
               SELECT id FROM sjoin_point AS L
               WHERE ST_Intersects(L.geometry, (SELECT R.geometry FROM sjoin_polygon AS R WHERE R.id = 1))
               ORDER BY id
               """

        # Verify that the physical query plan should contain a SpatialJoinExec
        query_plan = eng_sedonadb.execute_and_collect(f"EXPLAIN {sql}").to_pandas()
        assert "SpatialJoinExec" in query_plan.iloc[1, 1]

        sedonadb_results = eng_sedonadb.execute_and_collect(sql).to_pandas()
        assert len(sedonadb_results) > 0
        eng_postgis.assert_query_result(sql, sedonadb_results)


def test_non_optimizable_subquery():
    with (
        SedonaDB.create_or_skip() as eng_sedonadb,
        PostGIS.create_or_skip() as eng_postgis,
    ):
        df_main = random_geometry("Point", 100, seed=42)
        df_subquery = random_geometry("Point", 100, seed=43)

        eng_sedonadb.create_table_arrow("sjoin_main", df_main)
        eng_sedonadb.create_table_arrow("sjoin_subquery", df_subquery)
        eng_postgis.create_table_arrow("sjoin_main", df_main)
        eng_postgis.create_table_arrow("sjoin_subquery", df_subquery)

        # This cannot be optimized to a spatial join, but the query result should still be correct
        sql = """
               SELECT id FROM sjoin_main AS L
               WHERE ST_DWithin(L.geometry, ST_Point(10, 10), (SELECT R.dist FROM sjoin_subquery AS R WHERE R.id = 1))
               ORDER BY id
               """
        sedonadb_results = eng_sedonadb.execute_and_collect(sql).to_pandas()
        assert len(sedonadb_results) > 0
        eng_postgis.assert_query_result(sql, sedonadb_results)


def test_spatial_join_with_pandas_metadata(con):
    # Previous versions of SedonaDB failed to execute this because of a mismatched
    # schema. Attempts to simplify this reproducer weren't able to recreate the
    # initial error (PhysicalOptimizer rule 'join_selection' failed).
    # https://github.com/apache/sedona-db/issues/477

    # 1. Generate Data
    n_points = 1000
    n_polys = 10

    # Points
    rng = np.random.Generator(np.random.MT19937(49791))
    lons = rng.uniform(-6, 2, n_points)
    lats = rng.uniform(50, 59, n_points)
    pts_df = pd.DataFrame(
        {"idx": range(n_points), "geometry": [Point(x, y) for x, y in zip(lons, lats)]}
    )
    pts_gdf = gpd.GeoDataFrame(pts_df, crs="EPSG:4326")

    # Polygons (Centers buffered)
    plons = rng.uniform(-6, 2, n_polys)
    plats = rng.uniform(50, 59, n_polys)
    poly_centers = gpd.GeoDataFrame(
        {"geometry": [Point(x, y) for x, y in zip(plons, plats)]}, crs="EPSG:4326"
    )
    # Simple buffer in degrees (test data so we don't need the GeoPandas warning here)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        polys_gdf = poly_centers.buffer(0.1).to_frame(name="geometry")

    # 2. Load
    con.create_data_frame(pts_gdf).to_view("points", overwrite=True)
    con.create_data_frame(polys_gdf).to_view("polygons", overwrite=True)

    # 3. Intersection
    query = """
        SELECT p.idx
        FROM points AS p, polygons AS poly
        WHERE ST_Intersects(p.geometry, poly.geometry)
        ORDER BY p.idx
    """

    res = con.sql(query).to_pandas()
    pd.testing.assert_frame_equal(res, pd.DataFrame({"idx": [304, 342, 490, 705]}))


@pytest.mark.parametrize(
    "query",
    [
        "SELECT p.id id0, b.id id1 FROM probe p JOIN build b "
        "ON ST_Intersects(p.geometry, b.geometry)",
        "SELECT p.id id0, b.id id1 FROM probe p JOIN build b "
        "ON ST_DWithin(p.geometry, b.geometry, 5)",
        "SELECT p.id id0, b.id id1 FROM build b LEFT JOIN probe p "
        "ON ST_Contains(b.geometry, p.geometry)",
    ],
)
def test_spatial_join_dynamic_filter_prunes_probe_files(query):
    # Four GeoParquet files, each holding a cluster of points far from the others
    probe_gdfs = [
        gpd.GeoDataFrame(
            {
                "id": range(i * 100, i * 100 + 100),
                "geometry": [Point(i * 1000 + j % 10, j // 10) for j in range(100)],
            },
            crs="EPSG:3857",
        )
        for i in range(4)
    ]
    # The build side only meets the clusters in the first and third files
    build_gdf = gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=gpd.GeoSeries.from_wkt(
            [
                "POLYGON ((2.5 2.5, 6.5 2.5, 6.5 6.5, 2.5 6.5, 2.5 2.5))",
                "POLYGON ((2000.5 0.5, 2003.5 0.5, 2003.5 3.5, 2000.5 3.5, 2000.5 0.5))",
            ]
        ),
        crs="EPSG:3857",
    )

    with tempfile.TemporaryDirectory() as td:
        for i, gdf in enumerate(probe_gdfs):
            gdf.to_parquet(Path(td) / f"probe_{i}.parquet")

        results = {}
        # With Parquet filter pushdown, the scan also evaluates the filter row by row
        for dynamic_filter_pushdown, parquet_pushdown in [
            ("true", "false"),
            ("true", "true"),
            ("false", "false"),
        ]:
            con = sedonadb.connect()
            con.sql(
                "SET datafusion.optimizer.enable_join_dynamic_filter_pushdown "
                f"TO {dynamic_filter_pushdown}"
            ).execute()
            con.sql(
                f"SET datafusion.execution.parquet.pushdown_filters TO {parquet_pushdown}"
            ).execute()
            con.read_parquet(td).to_view("probe")
            con.create_data_frame(build_gdf).to_view("build")

            explained = con.sql(query).explain("analyze").to_pandas()
            match = re.search(
                r"files_ranges_spatial_pruned=(\d+) total \u2192 (\d+) matched",
                explained.iloc[0, 1],
            )
            assert match is not None
            results[(dynamic_filter_pushdown, parquet_pushdown)] = (
                (int(match.group(1)), int(match.group(2))),
                con.sql(query)
                .to_pandas()
                .sort_values(["id0", "id1"])
                .reset_index(drop=True),
            )

    # The scan skips the files that meet no build geometry
    pruned, expected = results[("true", "false")]
    assert pruned == (4, 2)
    assert len(expected) > 0
    pruned, actual = results[("true", "true")]
    assert pruned == (4, 2)
    pd.testing.assert_frame_equal(actual, expected)
    # Without the dynamic filter the scan has no spatial predicate to prune with
    pruned, actual = results[("false", "false")]
    assert pruned == (0, 0)
    pd.testing.assert_frame_equal(actual, expected)
