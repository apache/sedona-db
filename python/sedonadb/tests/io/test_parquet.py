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
from pathlib import Path

import geopandas
import geopandas.testing
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import sedonadb
import shapely
from pyarrow import parquet
from sedonadb._lib import SedonaError
from sedonadb.testing import DuckDB, SedonaDB, geom_or_null, skip_if_not_exists


@pytest.mark.parametrize("name", ["water-junc", "water-point"])
def test_read_whole_geoparquet(geoarrow_data, name):
    # Checks a read of some non-trivial files and ensures we match a GeoPandas read
    eng = SedonaDB()
    path = geoarrow_data / "ns-water" / "files" / f"ns-water_{name}_geo.parquet"
    skip_if_not_exists(path)

    gdf = geopandas.read_parquet(path).sort_values(by="OBJECTID").reset_index(drop=True)

    eng.create_view_parquet("tab", path)
    result = eng.execute_and_collect("""SELECT * FROM tab ORDER BY "OBJECTID";""")
    eng.assert_result(result, gdf)


@pytest.mark.parametrize("name", ["water-junc", "water-point"])
def test_read_whole_parquet_native(geoarrow_data, name):
    # Checks a read of some non-trivial files and ensures we match a pyarrow read
    eng = SedonaDB()
    path = geoarrow_data / "ns-water" / "files" / f"ns-water_{name}.parquet"
    skip_if_not_exists(path)

    tab = parquet.read_table(path)
    gdf = (
        geopandas.GeoDataFrame.from_arrow(tab)
        .sort_values(by="OBJECTID")
        .reset_index(drop=True)
    )

    eng.create_view_parquet("tab", path)
    result = eng.execute_and_collect("""SELECT * FROM tab ORDER BY "OBJECTID";""")
    eng.assert_result(result, gdf)


@pytest.mark.parametrize("name", ["geoparquet-1.0.0", "geoparquet-1.1.0", "plain"])
def test_read_sedona_testing(sedona_testing, name):
    # Checks a read of trivial files (some GeoParquet and some not) against a DuckDB read
    duckdb = DuckDB.create_or_skip()
    sedonadb = SedonaDB()
    path = sedona_testing / "data" / "parquet" / f"{name}.parquet"
    skip_if_not_exists(path)

    duckdb.create_view_parquet("tab", path)
    result_duckdb = duckdb.execute_and_collect("SELECT * FROM tab")
    df_duckdb = duckdb.result_to_pandas(result_duckdb)

    # DuckDB never returns CRSes
    kwargs = {}
    if isinstance(df_duckdb, geopandas.GeoDataFrame):
        kwargs["check_crs"] = False

    sedonadb.create_view_parquet("tab", path)
    sedonadb.assert_query_result("SELECT * FROM tab", df_duckdb, **kwargs)


@pytest.mark.parametrize("name", ["water-junc", "water-point"])
@pytest.mark.parametrize(
    "predicate",
    [
        "intersects",
        "coveredby",
        "within",
        "equals",
        "disjoint",
    ],
)
def test_read_geoparquet_prune_points(geoarrow_data, name, predicate):
    # Note that this doesn't check that pruning actually occurred, just that
    # for a query where we should be pruning automatically that we don't omit results.
    eng = SedonaDB()
    path = geoarrow_data / "ns-water" / "files" / f"ns-water_{name}_geo.parquet"
    skip_if_not_exists(path)

    gdf = geopandas.read_parquet(path)

    # Roughly a diamond around Gaspereau Lake, Nova Scotia, in UTM zone 20
    wkt_filter = """
        POLYGON ((
            371000 4978000, 376000 4972000, 381000 4978000,
            376000 4983000, 371000 4978000
        ))
    """

    # Use a wkt_filter that will lead to non-empty results
    if predicate == "equals":
        wkt_filter = gdf.geometry.iloc[0].wkt

    poly_filter = shapely.from_wkt(wkt_filter)

    if predicate == "equals":
        # Geopandas does not have an equals predicate, so we use the == operator
        mask = gdf.geometry == poly_filter
    elif predicate == "coveredby":
        mask = gdf.geometry.covered_by(poly_filter)
    else:
        mask = getattr(gdf.geometry, predicate)(poly_filter)

    gdf = gdf[mask].sort_values(by="OBJECTID").reset_index(drop=True)
    gdf = gdf[["OBJECTID", "geometry"]]

    # Make sure this isn't a bogus test
    assert len(gdf) > 0

    with tempfile.TemporaryDirectory() as td:
        # Write using GeoPandas, which implements GeoParquet 1.1 bbox covering
        # Write tiny row groups so that many bounding boxes have to be checked
        tmp_parquet = Path(td) / f"{name}.parquet"
        geopandas.read_parquet(path).to_parquet(
            tmp_parquet,
            schema_version="1.1.0",
            write_covering_bbox=True,
            row_group_size=1024,
        )
        assert "Geometry" not in repr(parquet.ParquetFile(tmp_parquet).schema)

        eng.create_view_parquet("tab", tmp_parquet)
        result = eng.execute_and_collect(
            f"""
            SELECT "OBJECTID", geometry FROM tab
            WHERE ST_{predicate}(geometry, ST_SetCRS({geom_or_null(wkt_filter)}, '{gdf.crs.to_json()}'))
            ORDER BY "OBJECTID";
        """
        )
        eng.assert_result(result, gdf)

        # Write a file with Parquet Geometry and ensure a correct result
        parquet.write_table(
            pa.table(gdf.to_arrow()),
            tmp_parquet,
            row_group_size=1024,
            store_schema=False,
        )
        assert "Geometry" in repr(parquet.ParquetFile(tmp_parquet).schema)

        eng.create_view_parquet("tab", tmp_parquet)
        result = eng.execute_and_collect(
            f"""
            SELECT "OBJECTID", geometry FROM tab
            WHERE ST_{predicate}(geometry, ST_SetCRS({geom_or_null(wkt_filter)}, '{gdf.crs.to_json()}'))
            ORDER BY "OBJECTID";
        """
        )
        eng.assert_result(result, gdf)

        # Write a dataset with one file per row group to check file pruning correctness
        ds_dir = Path(td) / "ds"
        ds_dir.mkdir()
        ds_paths = []

        with parquet.ParquetFile(tmp_parquet) as f:
            for i in range(f.metadata.num_row_groups):
                tab = f.read_row_group(i, ["OBJECTID", "geometry"])
                df = geopandas.GeoDataFrame.from_arrow(tab)
                ds_path = ds_dir / f"file{i}.parquet"
                df.to_parquet(ds_path)
                ds_paths.append(ds_path)

        # Check a query against the same dataset without the bbox column but with file-level
        # geoparquet metadata bounding boxes
        eng.create_view_parquet("tab_dataset", ds_paths)
        result = eng.execute_and_collect(
            f"""
            SELECT * FROM tab_dataset
            WHERE ST_{predicate}(geometry, ST_SetCRS({geom_or_null(wkt_filter)}, '{gdf.crs.to_json()}'))
            ORDER BY "OBJECTID";
        """
        )
        eng.assert_result(result, gdf)


@pytest.mark.parametrize(
    "predicate",
    [
        "contains",
        "covers",
        "touches",
        "crosses",
        "overlaps",
    ],
)
def test_read_geoparquet_prune_polygons(sedona_testing, predicate):
    # Note that this doesn't check that pruning actually occurred, just that
    # for a query where we should be pruning automatically that we don't omit results.
    eng = SedonaDB()
    path = sedona_testing / "data" / "parquet" / "geoparquet-1.0.0.parquet"
    skip_if_not_exists(path)

    # A point inside of a polygon for contains / covers
    wkt_filter = "POINT (33.60 -5.54)"

    # Use a wkt_filter that will lead to non-empty results
    if predicate == "touches":
        # A point on the boundary of a polygon
        wkt_filter = "POINT (33.90371119710453 -0.9500000000000001)"
    elif predicate == "overlaps":
        # A polygon that intersects the polygon but neither contain each other
        wkt_filter = "POLYGON ((33 -1.9, 33.00 0, 34 0, 34 -1.9, 33 -1.9))"
    elif predicate == "crosses":
        # A linestring that intersects the polygon but is not contained by it
        wkt_filter = "LINESTRING (33 -1.9, 33.00 0, 34 0, 34 -1.9, 33 -1.9)"

    poly_filter = shapely.from_wkt(wkt_filter)

    gdf = geopandas.read_parquet(path)
    if predicate == "equals":
        # Geopandas does not have an equals predicate, so we use the == operator
        mask = gdf.geometry == poly_filter
    elif predicate == "coveredby":
        mask = gdf.geometry.covered_by(poly_filter)
    else:
        mask = getattr(gdf.geometry, predicate)(poly_filter)

    gdf = gdf[mask].sort_values(by="pop_est").reset_index(drop=True)
    gdf = gdf[["pop_est", "geometry"]]

    # Make sure this isn't a bogus test
    assert len(gdf) > 0

    with tempfile.TemporaryDirectory() as td:
        # Write using GeoPandas, which implements GeoParquet 1.1 bbox covering
        # Write tiny row groups so that many bounding boxes have to be checked
        tmp_parquet = Path(td) / "geoparquet-1.0.0.parquet"
        geopandas.read_parquet(path).to_parquet(
            tmp_parquet,
            schema_version="1.1.0",
            write_covering_bbox=True,
            row_group_size=1024,
        )

        eng.create_view_parquet("tab", tmp_parquet)
        result = eng.execute_and_collect(
            f"""
            SELECT "pop_est", geometry FROM tab
            WHERE ST_{predicate}(geometry, ST_SetCRS({geom_or_null(wkt_filter)}, '{gdf.crs.to_json()}'))
            ORDER BY "pop_est";
        """
        )
        eng.assert_result(result, gdf)

        # Write a dataset with one file per row group to check file pruning correctness
        ds_dir = Path(td) / "ds"
        ds_dir.mkdir()
        ds_paths = []

        with parquet.ParquetFile(tmp_parquet) as f:
            for i in range(f.metadata.num_row_groups):
                tab = f.read_row_group(i, ["pop_est", "geometry"])
                df = geopandas.GeoDataFrame.from_arrow(tab)
                ds_path = ds_dir / f"file{i}.parquet"
                df.to_parquet(ds_path)
                ds_paths.append(ds_path)

        # Check a query against the same dataset without the bbox column but with file-level
        # geoparquet metadata bounding boxes
        eng.create_view_parquet("tab_dataset", ds_paths)
        result = eng.execute_and_collect(
            f"""
            SELECT * FROM tab_dataset
            WHERE ST_{predicate}(geometry, ST_SetCRS({geom_or_null(wkt_filter)}, '{gdf.crs.to_json()}'))
            ORDER BY "pop_est";
        """
        )
        eng.assert_result(result, gdf)


@pytest.mark.parametrize("name", ["water-junc", "water-point"])
def test_write_geoparquet_geometry(con, geoarrow_data, name):
    # Checks a read and write of some non-trivial files and ensures we match GeoPandas
    path = geoarrow_data / "ns-water" / "files" / f"ns-water_{name}_geo.parquet"
    skip_if_not_exists(path)

    gdf = geopandas.read_parquet(path).sort_values(by="OBJECTID").reset_index(drop=True)

    with tempfile.TemporaryDirectory() as td:
        tmp_parquet = Path(td) / "tmp.parquet"
        con.create_data_frame(gdf).to_parquet(tmp_parquet)

        gdf_roundtrip = geopandas.read_parquet(tmp_parquet)
        geopandas.testing.assert_geodataframe_equal(gdf_roundtrip, gdf)


def test_write_geoparquet_options(geoarrow_data):
    path = geoarrow_data / "ns-water" / "files" / "ns-water_water-point_geo.parquet"
    skip_if_not_exists(path)

    # Create a dedicated context here because we are about to mess with options
    con = sedonadb.connect()
    gdf = geopandas.read_parquet(path).sort_values(by="OBJECTID").reset_index(drop=True)

    with tempfile.TemporaryDirectory() as td:
        tmp_parquet = Path(td) / "tmp.parquet"

        # Set a very tiny row group size on purpose
        con.sql("SET datafusion.execution.parquet.max_row_group_size = 1024").execute()
        con.create_data_frame(gdf).to_parquet(tmp_parquet)

        gdf_roundtrip = geopandas.read_parquet(tmp_parquet)
        geopandas.testing.assert_geodataframe_equal(gdf_roundtrip, gdf)

        metadata = parquet.read_metadata(tmp_parquet)
        assert metadata.row_group(0).num_rows == 1024

        # Set via keyword arg and ensure that value is respected
        con.sql(
            "SET datafusion.execution.parquet.max_row_group_size = 1000000"
        ).execute()
        con.create_data_frame(gdf).to_parquet(
            tmp_parquet,
            max_row_group_size=1024,
        )

        gdf_roundtrip = geopandas.read_parquet(tmp_parquet)
        geopandas.testing.assert_geodataframe_equal(gdf_roundtrip, gdf)

        metadata = parquet.read_metadata(tmp_parquet)
        assert metadata.row_group(0).num_rows == 1024

        # Ensure compression is respected
        size_with_default_compression = tmp_parquet.stat().st_size
        con.create_data_frame(gdf).to_parquet(
            tmp_parquet,
            compression="uncompressed",
        )
        assert tmp_parquet.stat().st_size > (size_with_default_compression * 2)


def test_write_sort_by_geometry(con):
    if "s2geography" not in sedonadb.__features__:
        pytest.skip("Ordering currently requires build with feature s2geography")

    con.funcs.table.sd_random_geometry(
        "Point", 10000, seed=948, bounds=[-50, -50, 50, 50]
    ).to_view("pts", overwrite=True)
    df = con.sql("SELECT id, ST_SetSRID(geometry, 4326) AS geometry FROM pts")

    # Write sorted and unsorted output and ensure we have improved the locality
    with tempfile.TemporaryDirectory() as td:
        df.to_parquet(Path(td) / "unsorted.parquet")
        df.to_parquet(Path(td) / "sorted.parquet", sort_by="geometry")

        gdf_unsorted = geopandas.read_parquet(Path(td) / "unsorted.parquet").to_crs(
            3857
        )
        gdf_sorted = geopandas.read_parquet(Path(td) / "sorted.parquet").to_crs(3857)

        neighbour_distance_unsorted = gdf_unsorted.geometry.distance(
            gdf_unsorted.geometry.shift(1)
        ).median()
        neighbour_distance_sorted = gdf_sorted.geometry.distance(
            gdf_sorted.geometry.shift(1)
        ).median()

        assert neighbour_distance_sorted < (neighbour_distance_unsorted / 20)


def test_write_geoparquet_1_1(con, geoarrow_data):
    # Checks GeoParquet 1.1 support specifically
    path = geoarrow_data / "ns-water" / "files" / "ns-water_water-junc_geo.parquet"
    skip_if_not_exists(path)

    gdf = geopandas.read_parquet(path).sort_values(by="OBJECTID").reset_index(drop=True)

    with tempfile.TemporaryDirectory() as td:
        tmp_parquet = Path(td) / "tmp.parquet"
        con.create_data_frame(gdf).to_parquet(
            tmp_parquet, sort_by="OBJECTID", geoparquet_version="1.1"
        )

        file_kv_metadata = parquet.ParquetFile(tmp_parquet).metadata.metadata
        assert b"geo" in file_kv_metadata
        geo_metadata = json.loads(file_kv_metadata[b"geo"])
        assert geo_metadata["version"] == "1.1.0"
        geo_column = geo_metadata["columns"]["geometry"]
        assert geo_column["covering"] == {
            "bbox": {
                "xmin": ["bbox", "xmin"],
                "ymin": ["bbox", "ymin"],
                "xmax": ["bbox", "xmax"],
                "ymax": ["bbox", "ymax"],
            }
        }

        # This should still roundtrip through GeoPandas because GeoPandas removes
        # the bbox column on read
        gdf_roundtrip = geopandas.read_parquet(tmp_parquet)
        assert all(gdf.columns == gdf_roundtrip.columns)
        geopandas.testing.assert_geodataframe_equal(gdf_roundtrip, gdf)

        # ...but the bbox column should still be there
        df_roundtrip = con.read_parquet(tmp_parquet).to_pandas()
        assert "bbox" in df_roundtrip.columns

        # An attempt to rewrite this should fail because it would have to overwrite
        # the bbox column
        tmp_parquet2 = Path(td) / "tmp2.parquet"
        with pytest.raises(
            SedonaError, match="Can't overwrite GeoParquet 1.1 bbox column 'bbox'"
        ):
            con.read_parquet(tmp_parquet).to_parquet(
                tmp_parquet2, geoparquet_version="1.1"
            )

        # ...unless we pass the appropriate option
        con.read_parquet(tmp_parquet).to_parquet(
            tmp_parquet2, geoparquet_version="1.1", overwrite_bbox_columns=True
        )
        df_roundtrip = con.read_parquet(tmp_parquet2).to_pandas()
        assert "bbox" in df_roundtrip.columns


def test_write_geoparquet_bbox_columns_option(con):
    # Bounding box columns can be requested or omitted independently of the version
    df = con.sql("SELECT ST_Point(1, 2) AS geometry")

    with tempfile.TemporaryDirectory() as td:
        tmp_parquet = Path(td) / "tmp.parquet"

        df.to_parquet(tmp_parquet, geoparquet_version="1.1", write_bbox_columns=False)
        geo_metadata = json.loads(
            parquet.ParquetFile(tmp_parquet).metadata.metadata[b"geo"]
        )
        assert geo_metadata["version"] == "1.1.0"
        assert "covering" not in geo_metadata["columns"]["geometry"]
        assert parquet.ParquetFile(tmp_parquet).schema_arrow.names == ["geometry"]

        df.to_parquet(tmp_parquet, geoparquet_version="2.0", write_bbox_columns=True)
        geo_metadata = json.loads(
            parquet.ParquetFile(tmp_parquet).metadata.metadata[b"geo"]
        )
        assert geo_metadata["version"] == "2.0.0"
        assert geo_metadata["columns"]["geometry"]["covering"]["bbox"]["xmin"] == [
            "bbox",
            "xmin",
        ]
        assert parquet.ParquetFile(tmp_parquet).schema_arrow.names == [
            "bbox",
            "geometry",
        ]

        with pytest.raises(
            SedonaError, match="Bounding box columns require GeoParquet 1.1 or 2.0"
        ):
            df.to_parquet(
                tmp_parquet, geoparquet_version="1.0", write_bbox_columns=True
            )


def test_write_geoparquet_ensure_projjson_crs(con):
    df = con.sql("SELECT ST_Point(1, 2, 'EPSG:3857') AS geometry")

    with tempfile.TemporaryDirectory() as td:
        tmp_parquet = Path(td) / "tmp.parquet"
        df.to_parquet(tmp_parquet)

        file_kv_metadata = parquet.ParquetFile(tmp_parquet).metadata.metadata
        assert b"geo" in file_kv_metadata
        geo_metadata = json.loads(file_kv_metadata[b"geo"])
        crs = geo_metadata["columns"]["geometry"]["crs"]
        assert crs != "EPSG:3857"
        assert crs["id"]["authority"] == "EPSG"
        assert crs["id"]["code"] == 3857


def test_write_geoparquet_unknown(con):
    with pytest.raises(SedonaError, match="Unexpected GeoParquet version string"):
        con.sql("SELECT 1 as one").to_parquet(
            "unused", geoparquet_version="not supported"
        )


def test_write_geoparquet_geography(con, geoarrow_data):
    # Checks a read and write of geography (roundtrip, since nobody else can read/write)
    path = (
        geoarrow_data
        / "natural-earth"
        / "files"
        / "natural-earth_countries-geography_geo.parquet"
    )
    skip_if_not_exists(path)

    table = con.read_parquet(path).to_arrow_table()

    with tempfile.TemporaryDirectory() as td:
        tmp_parquet = Path(td) / "tmp.parquet"
        con.create_data_frame(table).to_parquet(tmp_parquet)

        table_roundtrip = con.read_parquet(tmp_parquet).to_arrow_table()
        assert table_roundtrip == table


def test_write_geoparquet_2_0(con, geoarrow_data):
    # Checks a read and write of geography (roundtrip, since nobody else can read/write)
    path = (
        geoarrow_data
        / "natural-earth"
        / "files"
        / "natural-earth_countries_geo.parquet"
    )
    skip_if_not_exists(path)

    table = con.read_parquet(path).to_arrow_table()

    with tempfile.TemporaryDirectory() as td:
        tmp_parquet = Path(td) / "tmp.parquet"
        con.create_data_frame(table).to_parquet(tmp_parquet, geoparquet_version="2.0")

        table_roundtrip = con.read_parquet(tmp_parquet).to_arrow_table()
        assert table_roundtrip == table

        # Check for metadata and logical type
        with parquet.ParquetFile(tmp_parquet) as file:
            file_kv_metadata = file.metadata.metadata
            assert b"geo" in file_kv_metadata
            geo_metadata = json.loads(file_kv_metadata[b"geo"])
            assert geo_metadata["version"] == "2.0.0"

            assert json.loads(
                file.metadata.schema.column(2).logical_type.to_json()
            ) == {"Type": "Geometry"}


def test_write_geoparquet_no_metadata(con, geoarrow_data):
    # Checks a read and write of geography (roundtrip, since nobody else can read/write)
    path = (
        geoarrow_data
        / "natural-earth"
        / "files"
        / "natural-earth_countries_geo.parquet"
    )
    skip_if_not_exists(path)

    table = con.read_parquet(path).to_arrow_table()

    with tempfile.TemporaryDirectory() as td:
        tmp_parquet = Path(td) / "tmp.parquet"
        con.create_data_frame(table).to_parquet(tmp_parquet, geoparquet_version="none")

        table_roundtrip = con.read_parquet(tmp_parquet).to_arrow_table()
        assert table_roundtrip == table

        # Check for absent metadata and but correct logical type
        with parquet.ParquetFile(tmp_parquet) as file:
            file_kv_metadata = file.metadata.metadata
            assert file_kv_metadata is None or b"geo" not in file_kv_metadata

            assert json.loads(
                file.metadata.schema.column(2).logical_type.to_json()
            ) == {"Type": "Geometry"}
            geo_stats = file.metadata.row_group(0).column(2).geo_statistics
            assert geo_stats is not None
            assert geo_stats.geospatial_types == [3, 6]
            assert geo_stats.xmin <= -180
            assert geo_stats.xmax >= 180


def test_write_geoparquet_geography_no_metadata(con, geoarrow_data):
    # Checks a read and write of geography (roundtrip, since nobody else can read/write)
    path = (
        geoarrow_data
        / "natural-earth"
        / "files"
        / "natural-earth_countries-geography_geo.parquet"
    )
    skip_if_not_exists(path)

    table = con.read_parquet(path).to_arrow_table()

    with tempfile.TemporaryDirectory() as td:
        tmp_parquet = Path(td) / "tmp.parquet"
        con.create_data_frame(table).to_parquet(tmp_parquet, geoparquet_version="none")

        table_roundtrip = con.read_parquet(tmp_parquet).to_arrow_table()
        assert table_roundtrip == table

        # Check for absent metadata and but correct logical type
        with parquet.ParquetFile(tmp_parquet) as file:
            file_kv_metadata = file.metadata.metadata
            assert file_kv_metadata is None or b"geo" not in file_kv_metadata

            assert json.loads(
                file.metadata.schema.column(2).logical_type.to_json()
            ) == {"Type": "Geography"}

            # We should only have stats if s2geography is enabled
            geo_stats = file.metadata.row_group(0).column(2).geo_statistics
            if "s2geography" not in sedonadb.__features__:
                assert geo_stats is None
            else:
                assert geo_stats is not None
                assert geo_stats.geospatial_types == [3, 6]
                assert geo_stats.xmin == -180
                assert geo_stats.xmax == 180


def write_points(path, crs, **columns):
    gdf = geopandas.GeoDataFrame(columns, geometry=[shapely.Point(1, 2)], crs=crs)
    gdf.to_parquet(path)
    return path


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("EPSG:4326", "EPSG:3857"),
        ("EPSG:3857", "EPSG:4326"),
        ("EPSG:4326", None),
        (None, "EPSG:4326"),
    ],
)
def test_read_parquet_paths_different_crs(con, tmp_path, first, second):
    a = write_points(tmp_path / "a.parquet", first)
    b = write_points(tmp_path / "b.parquet", second)

    # A list of paths and their directory should give the same error
    for paths in ([a, b], tmp_path):
        with pytest.raises(
            SedonaError, match="Different GeoParquet CRS for column geometry"
        ):
            con.read_parquet(paths)


@pytest.mark.parametrize("crs", ["EPSG:3857", None])
def test_read_parquet_paths_same_crs(con, tmp_path, crs):
    a = write_points(tmp_path / "a.parquet", crs, id=[1])
    b = write_points(tmp_path / "b.parquet", crs, id=[2])

    result = con.read_parquet([b, a]).sort("id").to_pandas()
    expected = geopandas.GeoDataFrame(
        {"id": [1, 2]}, geometry=[shapely.Point(1, 2)] * 2, crs=crs
    )
    geopandas.testing.assert_geodataframe_equal(result, expected)


def test_read_parquet_paths_different_columns(con, tmp_path):
    # The name of the first path sorts last, its columns should still come first
    a = write_points(tmp_path / "b.parquet", "EPSG:3857", id=[1])
    b = write_points(tmp_path / "a.parquet", "EPSG:3857", extra=["x"], id=[2])

    tab = con.read_parquet([a, b]).sort("id").to_arrow_table()
    assert tab.column_names == ["id", "geometry", "extra"]
    assert tab["extra"].to_pylist() == [None, "x"]

    tab = con.read_parquet([b, a]).sort("id").to_arrow_table()
    assert tab.column_names == ["extra", "id", "geometry"]
    assert tab["extra"].to_pylist() == [None, "x"]


@pytest.mark.parametrize("geometry_first", [True, False])
def test_read_parquet_paths_some_without_geometry(con, tmp_path, geometry_first):
    points = write_points(tmp_path / "points.parquet", "EPSG:3857", id=[1])
    plain = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"id": [2]}), plain)

    paths = [points, plain] if geometry_first else [plain, points]
    result = con.read_parquet(paths).sort("id").to_pandas()
    assert result["id"].tolist() == [1, 2]
    assert result["geometry"].crs == "EPSG:3857"
    assert result["geometry"].iloc[0] == shapely.Point(1, 2)
    assert result["geometry"].iloc[1] is None


def test_read_parquet_validate_wkb_single_valid_row(con, tmp_path):
    valid_wkb = bytes.fromhex("0101000000000000000000F03F0000000000000040")

    table = pa.table({"id": [1], "geom": [valid_wkb]})
    path = tmp_path / "single_valid_wkb.parquet"
    pq.write_table(table, path)

    geometry_columns = json.dumps({"geom": {"encoding": "WKB"}})

    tab = con.read_parquet(
        path, geometry_columns=geometry_columns, validate=False
    ).to_arrow_table()
    assert tab["geom"].type.extension_name == "geoarrow.wkb"
    assert len(tab) == 1

    tab = con.read_parquet(
        path, geometry_columns=geometry_columns, validate=True
    ).to_arrow_table()
    assert tab["geom"].type.extension_name == "geoarrow.wkb"
    assert len(tab) == 1


def test_read_parquet_validate_wkb_single_invalid_row(con, tmp_path):
    invalid_wkb = b"\x01"

    table = pa.table({"id": [1], "geom": [invalid_wkb]})
    path = tmp_path / "single_invalid_wkb.parquet"
    pq.write_table(table, path)

    geometry_columns = json.dumps({"geom": {"encoding": "WKB"}})

    tab = con.read_parquet(
        path, geometry_columns=geometry_columns, validate=False
    ).to_arrow_table()
    assert tab["geom"].type.extension_name == "geoarrow.wkb"
    assert len(tab) == 1

    with pytest.raises(
        sedonadb._lib.SedonaError,
        match=r"WKB validation failed",
    ):
        con.read_parquet(
            path, geometry_columns=geometry_columns, validate=True
        ).to_arrow_table()


def test_read_parquet_validate_wkb_partial_invalid_rows(con, tmp_path):
    valid_wkb = bytes.fromhex("0101000000000000000000F03F0000000000000040")
    invalid_wkb = b"\x01"

    table = pa.table(
        {
            "id": [1, 2, 3],
            "geom": [valid_wkb, invalid_wkb, valid_wkb],
        }
    )
    path = tmp_path / "partial_invalid_wkb.parquet"
    pq.write_table(table, path)

    geometry_columns = json.dumps({"geom": {"encoding": "WKB"}})

    tab = con.read_parquet(
        path, geometry_columns=geometry_columns, validate=False
    ).to_arrow_table()
    assert tab["geom"].type.extension_name == "geoarrow.wkb"
    assert len(tab) == 3

    with pytest.raises(
        sedonadb._lib.SedonaError,
        match=r"WKB validation failed",
    ):
        con.read_parquet(
            path, geometry_columns=geometry_columns, validate=True
        ).to_arrow_table()


def test_prune_geography_equals_full_longitude(con, tmp_path):
    if "s2geography" not in sedonadb.__features__:
        pytest.skip("Python package built without s2geography")

    path = tmp_path / "full_longitude.parquet"
    line = "LINESTRING (179 0, 180 0)"
    con.sql(
        f"""SELECT ST_GeogFromText(wkt) AS g
            FROM (VALUES ('{line}'), ('POINT (50 90)')) AS t(wkt)"""
    ).to_parquet(path, geoparquet_version="2.0")

    with parquet.ParquetFile(path) as f:
        assert f.metadata.num_row_groups == 1
        stats = f.metadata.row_group(0).column(0).geo_statistics
        assert (stats.xmin, stats.xmax) == (-180, 180)

    assert (
        con.sql(
            f"""SELECT * FROM "{path}" WHERE ST_Equals(g, ST_GeogFromText('{line}'))"""
        ).count()
        == 1
    )


def test_prune_geography_parquet():
    """Test that geography parquet files can be pruned with statistics crossing the antimeridian."""
    if "s2geography" not in sedonadb.__features__:
        pytest.skip("Python package built without s2geography")

    con = sedonadb.connect()

    # Create random points crossing the antimeridian (bounds=[170, 10, 190, 30]
    # which wraps to [170, 10, -170, 30]). Create a non-trivial number of row groups
    # so we can check pruning.
    con.funcs.table.sd_random_geometry(
        "Point", 100_000, seed=59837, bounds=[170, 10, 190, 30]
    ).to_view("pts", overwrite=True)

    with tempfile.TemporaryDirectory() as td:
        tmp_parquet = Path(td) / "geog.parquet"

        # Write as geography with small row groups to enable pruning
        con.sql(
            "SELECT ST_SetSRID(ST_GeogFromWKB(ST_AsBinary(geometry)), 4326) as geog FROM pts"
        ).to_parquet(
            tmp_parquet,
            geoparquet_version="2.0",
            max_row_group_size=10_000,
            sort_by=["geog"],
        )

        # Verify the parquet file has geography statistics with antimeridian wraparound
        with parquet.ParquetFile(tmp_parquet) as f:
            assert f.metadata.num_row_groups > 1

            # Check that at least one row group has wraparound statistics (xmin > xmax)
            has_wraparound = False
            for i in range(f.metadata.num_row_groups):
                stats = f.metadata.row_group(i).column(0).geo_statistics
                if stats is not None and stats.xmin > stats.xmax:
                    has_wraparound = True
                    break
            assert has_wraparound, (
                "Expected at least one row group with antimeridian wraparound"
            )

        # Query 1: Query crossing the antimeridian - should match results
        query_antimeridian = f"""
            SELECT * FROM "{tmp_parquet}" WHERE
            ST_Intersects(geog, ST_SetSRID(ST_GeogFromText(
                'POLYGON ((179 20, -179 20, -179 22, 179 22, 179 20))'
            ), 4326))
        """
        result_count = con.sql(query_antimeridian).count()
        assert result_count > 0, "Expected results from antimeridian-crossing query"

        # Query 2: Query a small region that should only match some row groups
        # This queries the far west side (around 170-172 longitude)
        query_partial = f"""
            SELECT * FROM "{tmp_parquet}" WHERE
            ST_Intersects(geog, ST_SetSRID(ST_GeogFromText(
                'POLYGON ((170 10, 172 10, 172 12, 170 12, 170 10))'
            ), 4326))
        """

        # Verify the query returns results
        result_count = con.sql(query_partial).count()
        assert result_count > 0, "Expected some results from partial region query"

        # Verify pruning occurred via EXPLAIN ANALYZE
        explained = con.sql(query_partial).explain("analyze").to_pandas()
        plan_text = explained.iloc[0, 1]

        # Check that spatial pruning metrics are reported
        assert "row_groups_spatial_pruned" in plan_text, (
            "Expected row_groups_spatial_pruned in explain output"
        )

        # Verify that pruning actually reduced the number of row groups scanned
        match = re.search(
            r"row_groups_spatial_pruned=(\d+) total .* (\d+) matched", plan_text
        )

        # Make sure we actually had a match
        assert match

        # Check that we actually reduced row groups with spatial pruning
        total = int(match.group(1))
        matched = int(match.group(2))
        assert matched < total, (
            f"Expected pruning to reduce row groups: {matched} matched out of {total}"
        )


@pytest.mark.parametrize("geoparquet_version", ["1.1", "2.0"])
@pytest.mark.parametrize(
    ("x", "distance"),
    [
        # 1.0 - 0.7 is 0.30000000000000004
        (0.3, 0.7),
        # 1.0 - -5e-17 is 1.0
        (-5e-17, 1.0),
    ],
)
@pytest.mark.parametrize(
    "predicate",
    [
        "ST_DWithin(geom, ST_SetSRID(ST_Point(1, 0), 4326), {distance})",
        "ST_Distance(geom, ST_SetSRID(ST_Point(1, 0), 4326)) <= {distance}",
    ],
)
def test_prune_keeps_point_at_exact_distance(
    con, tmp_path, geoparquet_version, x, distance, predicate
):
    # The matching point is the edge of the file's bounding box
    points = con.sql(
        f"""
        SELECT id, ST_SetSRID(ST_Point(x, 0), 4326) AS geom
        FROM (VALUES (1, {x!r}), (2, -5.0)) AS t(id, x)
        """
    ).to_memtable()
    path = tmp_path / "points.parquet"
    points.to_parquet(path, geoparquet_version=geoparquet_version)

    points.to_view("points", overwrite=True)
    con.read_parquet(path).to_view("points_file", overwrite=True)
    where = predicate.format(distance=distance)
    for table in ("points", "points_file"):
        result = con.sql(f"SELECT id FROM {table} WHERE {where}").to_arrow_table()
        assert result["id"].to_pylist() == [1], table


def test_prune_native_geometry_file_column_order(con, tmp_path):
    # Regression test for https://github.com/apache/sedona-db/issues/1687:
    # b.parquet stores geom and other_geom in the opposite order of the table
    con.sql(
        """
        SELECT
            1 AS id,
            ST_SetSRID(ST_Point(0, 0), 4326) AS geom,
            ST_SetSRID(ST_Point(100, 100), 4326) AS other_geom
        """
    ).to_parquet(tmp_path / "a.parquet", geoparquet_version="2.0")
    con.sql(
        """
        SELECT
            2 AS id,
            ST_SetSRID(ST_Point(100, 100), 4326) AS other_geom,
            ST_SetSRID(ST_Point(0, 0), 4326) AS geom
        """
    ).to_parquet(tmp_path / "b.parquet", geoparquet_version="2.0")

    con.read_parquet(tmp_path).to_view("t", overwrite=True)
    assert con.sql("SELECT * FROM t").columns == ["id", "geom", "other_geom"]
    result = con.sql(
        """
        SELECT id FROM t
        WHERE ST_Intersects(
            geom,
            ST_SetSRID(ST_GeomFromWKT('POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))'), 4326)
        )
        ORDER BY id
        """
    ).to_arrow_table()
    assert result["id"].to_pylist() == [1, 2]


def test_prune_native_geometry_file_missing_column(con, tmp_path):
    # Regression test for https://github.com/apache/sedona-db/issues/1687:
    # b.parquet lacks the `added` column that precedes geom in the table
    con.sql(
        "SELECT 1 AS id, 'x' AS added, ST_SetSRID(ST_Point(0, 0), 4326) AS geom"
    ).to_parquet(tmp_path / "a.parquet", geoparquet_version="2.0")
    con.sql("SELECT 2 AS id, ST_SetSRID(ST_Point(0, 0), 4326) AS geom").to_parquet(
        tmp_path / "b.parquet", geoparquet_version="2.0"
    )

    con.read_parquet(tmp_path).to_view("t", overwrite=True)
    assert con.sql("SELECT * FROM t").columns == ["id", "added", "geom"]
    result = con.sql(
        """
        SELECT id FROM t
        WHERE ST_Intersects(
            geom,
            ST_SetSRID(ST_GeomFromWKT('POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))'), 4326)
        )
        ORDER BY id
        """
    ).to_arrow_table()
    assert result["id"].to_pylist() == [1, 2]


def test_read_partitioned_parquet(con):
    t = con.funcs.table.sd_random_geometry(seed=3847)
    t = t.select(
        id=t.id,
        geom=con.funcs.st_setsrid(t.geometry, 3857),
        grp=con.funcs.floor(t.id / 100).cast(pa.string()),
    )

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "out_dir"

        t.to_parquet(out_dir, partition_by="grp")

        # Test default partitioning read behaviour (autodiscover)
        result = con.read_parquet(out_dir)
        assert result.columns == t.columns
        geopandas.testing.assert_geodataframe_equal(
            result.sort("id").to_pandas(),
            t.sort("id").to_pandas(),
        )

        # Test auto-discovery of partition columns (partitioning=None)
        result = con.read_parquet(out_dir, partitioning=None)
        assert result.columns == t.columns
        geopandas.testing.assert_geodataframe_equal(
            result.sort("id").to_pandas(),
            t.sort("id").to_pandas(),
        )

        # Explicit partitioning (list)
        result_explicit = con.read_parquet(out_dir, partitioning=["grp"])
        assert result_explicit.columns == t.columns
        geopandas.testing.assert_geodataframe_equal(
            result_explicit.sort("id").to_pandas(),
            t.sort("id").to_pandas(),
        )

        # Explicit partitioning (str)
        result_explicit = con.read_parquet(out_dir, partitioning="grp")
        assert result_explicit.columns == t.columns
        geopandas.testing.assert_geodataframe_equal(
            result_explicit.sort("id").to_pandas(),
            t.sort("id").to_pandas(),
        )

        # partitioning=[] disables auto-discovery
        result_disabled = con.read_parquet(out_dir, partitioning=[])
        assert result_disabled.columns == ["id", "geom"]
        geopandas.testing.assert_geodataframe_equal(
            result_disabled.sort("id").to_pandas(),
            t.sort("id").to_pandas()[["id", "geom"]],
        )


def test_st_accessor_with_multiple_non_geometry_columns_from_scan(con, tmp_path):
    """Regression test for https://github.com/apache/sedona-db/issues/1115

    Tests that queries combining 2+ non-geometry columns with an ST_* accessor
    function on a geometry column from a file scan work correctly when
    materializing to Arrow.

    The issue was a panic ("index out of bounds") in schema.rs during Arrow
    export when projection pushdown created Column expressions with indices
    beyond the original file schema's bounds.
    """
    # Create a simple parquet file with just a geometry column
    geom = pa.array(
        [
            shapely.to_wkb(shapely.geometry.Point(1, 2)),
            shapely.to_wkb(shapely.geometry.Point(3, 4)),
        ],
        type=pa.binary(),
    )
    path = tmp_path / "repro.parquet"
    pq.write_table(pa.table({"geometry": geom}), path)

    # Register the raw parquet file as a view
    con.read_parquet(path).to_view("raw", overwrite=True)

    # Create a view with 2 extra non-geometry columns plus the scanned geometry
    # (transformed via ST_SetSRID/ST_GeomFromWKB)
    con.sql("""
        CREATE OR REPLACE VIEW g1 AS
        SELECT 'a' AS c1, 'b' AS c2, ST_SetSRID(ST_GeomFromWKB(geometry), 4326) AS geometry
        FROM raw
    """).execute()

    # Add an ST_* accessor function - this combination triggers the bug
    con.sql(
        "CREATE OR REPLACE VIEW t AS SELECT *, ST_IsEmpty(geometry) AS _e FROM g1"
    ).execute()

    # This should not panic - the issue was "index out of bounds: the len is 2 but the index is 2"
    # when iterating through the Arrow reader
    result = con.sql("SELECT * FROM t").to_arrow_table()

    assert len(result) == 2
    assert result.column_names == ["c1", "c2", "geometry", "_e"]

    # Verify values are correct
    assert result["c1"].to_pylist() == ["a", "a"]
    assert result["c2"].to_pylist() == ["b", "b"]
    assert result["_e"].to_pylist() == [False, False]  # Points are not empty


@pytest.mark.parametrize("constructor", ["ST_GeomFromText", "ST_GeogFromText"])
def test_write_sort_by_spatial_matches_sql(con, tmp_path, constructor):
    if "s2geography" not in sedonadb.__features__:
        pytest.skip("Spatial ordering requires the S2 kernel")

    query = f"""
        SELECT id, {constructor}(wkt, 4326) AS geom
        FROM (VALUES
            (1, 'POINT (30 10)'), (2, 'POINT (-100 40)'),
            (3, NULL), (4, 'POINT (10 -40)'), (5, 'POINT (30 10)')
        ) t(id, wkt)
    """
    path = tmp_path / "sorted.parquet"
    con.sql(query).to_parquet(path, sort_by=["geom", "id"])
    expected = (
        con.sql(f"SELECT id FROM ({query}) ORDER BY sd_order(geom) NULLS LAST, id")
        .to_arrow_table()["id"]
        .to_pylist()
    )
    assert con.read_parquet(path).to_arrow_table()["id"].to_pylist() == expected
