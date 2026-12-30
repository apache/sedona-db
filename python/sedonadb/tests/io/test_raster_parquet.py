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

"""Raster columns written to Parquet and read back, with no conversion in SQL."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sedonadb.raster import Raster, RasterType


def test_in_memory_rasters_round_trip(con, tmp_path):
    path = tmp_path / "rasters.parquet"
    df = con.sql(
        "SELECT * FROM (VALUES (1, RS_Example()), "
        "(2, RS_FromGDALRaster(CAST(NULL AS BYTEA)))) AS t(id, rast)"
    )
    df.to_parquet(path)

    band = pq.read_schema(path).field("rast").type.field("bands").type.value_type
    assert "data" not in [band.field(i).name for i in range(band.num_fields)]
    assert band.field("data_type").type == pa.int32()

    read = con.read_parquet(path).sort("id").to_arrow_table()
    assert isinstance(read.schema.field("rast").type, RasterType)
    assert read["id"].to_pylist() == [1, 2]
    assert read["rast"][1].as_py() is None
    actual = read["rast"][0].as_py()
    expected = con.sql("SELECT RS_Example()").item()
    assert actual.transform == expected.transform
    assert len(actual.bands) == len(expected.bands) == 3
    for actual_band, expected_band in zip(actual.bands, expected.bands):
        np.testing.assert_array_equal(actual_band.to_numpy(), expected_band.to_numpy())
        assert actual_band.nodata == expected_band.nodata


def test_empty_raster_table_round_trips(con, tmp_path):
    path = tmp_path / "empty.parquet"
    con.sql("SELECT 1 AS id, RS_Example() AS rast LIMIT 0").to_parquet(path)
    read = con.read_parquet(path).to_arrow_table()
    assert read.num_rows == 0
    assert isinstance(read.schema.field("rast").type, RasterType)


def test_raster_next_to_geometry_round_trips(con, tmp_path):
    path = tmp_path / "both.parquet"
    df = con.sql("SELECT ST_Point(1, 2, 4326) AS geometry, RS_Example() AS rast")
    expected = df.to_arrow_table()["geometry"].to_pylist()
    for version in ["1.0", "1.1", "2.0", "none"]:
        df.to_parquet(path, geoparquet_version=version)
        con.read_parquet(path).to_view("both", overwrite=True)
        read = con.sql(
            "SELECT geometry, RS_Width(rast) AS width FROM both WHERE ST_X(geometry) = 1"
        ).to_arrow_table()
        assert read["geometry"].to_pylist() == expected
        assert read["width"].to_pylist() == [64]


def test_gdal_raster_keeps_its_reference(con, tmp_path):
    pytest.importorskip("rasterio")
    from sedonadb.raster_testing import write_geotiff

    pixels = np.arange(6, dtype="uint16").reshape(1, 2, 3)
    write_geotiff(tmp_path / "pixels.tif", pixels, bbox=(10.0, 20.0, 13.0, 22.0))
    con.read(tmp_path / "pixels.tif").to_view("tif", overwrite=True)

    # A band that was loaded still has its chunk, so its pixels are not stored.
    for i, raster in enumerate(["raster", "RS_EnsureLoaded(raster)"]):
        path = tmp_path / f"rasters{i}.parquet"
        con.sql(f"SELECT {raster} AS rast FROM tif").to_parquet(path)
        band = pq.read_table(path)["rast"][0].as_py()["bands"][0]
        assert band["chunk"]["uri"].endswith("pixels.tif")
        assert band["chunk"]["inline"] is None
        assert "data" not in band

        con.read_parquet(path).to_view("stored", overwrite=True)
        loaded = con.sql("SELECT RS_EnsureLoaded(rast) FROM stored").item()
        np.testing.assert_array_equal(loaded.bands[0].to_numpy(), pixels[0])

    # Reading the column does not open the file.
    (tmp_path / "pixels.tif").unlink()
    read = con.sql("SELECT rast, RS_Width(rast) AS width FROM stored").to_arrow_table()
    assert read["width"].to_pylist() == [3]
    assert len(read["rast"][0].as_py().bands[0].source_data) == 0


def test_file_written_by_another_engine(con, tmp_path):
    """Plain Arrow types, relaxed nullability, other list item names, the
    fields in another order and a footprint. The bands are byte ranges of one
    object."""
    pixels = np.arange(12, dtype="<i2").reshape(2, 2, 3)
    (tmp_path / "pixels.bin").write_bytes(b"head" + pixels.tobytes())
    chunk = pa.struct(
        [
            ("inline", pa.binary()),
            ("checksum", pa.string()),
            ("content_type", pa.string()),
            ("size", pa.int64()),
            ("offset", pa.int64()),
            ("uri", pa.string()),
        ]
    )
    view = pa.struct(
        [
            ("steps", pa.int64()),
            ("step", pa.int64()),
            ("start", pa.int64()),
            ("source_axis", pa.int64()),
        ]
    )
    band = pa.struct(
        [
            ("fill_value", pa.binary()),
            ("chunk", chunk),
            ("codecs", pa.string()),
            ("view", pa.list_(pa.field("element", view))),
            ("nodata", pa.binary()),
            ("data_type", pa.int32()),
            ("source_shape", pa.list_(pa.field("element", pa.int64()))),
            ("dim_names", pa.list_(pa.field("element", pa.string()))),
            ("name", pa.string()),
        ]
    )
    raster = pa.struct(
        [
            ("footprint", pa.binary()),
            ("bands", pa.list_(pa.field("element", band))),
            ("spatial_shape", pa.list_(pa.field("element", pa.int64()))),
            ("spatial_dims", pa.list_(pa.field("element", pa.string()))),
            ("transform", pa.list_(pa.field("element", pa.float64()))),
            ("crs", pa.string()),
        ]
    )
    # The band data type code of an int16 band, from a raster SedonaDB stores.
    int16 = con.sql(
        "SELECT RS_AsStruct(RS_MakeEmptyRaster(1, 'S', 1, 1, 0.0, 0.0, 1.0)) AS rast"
    ).to_arrow_table()["rast"][0]
    data_type = int16.as_py()["bands"][0]["data_type"]
    value = {
        "footprint": b"not read",
        "crs": "OGC:CRS84",
        "transform": [10.0, 1.0, 0.0, 22.0, 0.0, -1.0],
        "spatial_dims": ["x", "y"],
        "spatial_shape": [3, 2],
        "bands": [
            {
                "dim_names": ["y", "x"],
                "source_shape": [2, 3],
                "data_type": data_type,
                "codecs": '[{"name":"bytes","configuration":{"endian":"little"}}]',
                "chunk": {
                    "uri": (tmp_path / "pixels.bin").as_uri(),
                    "offset": 4 + 12 * i,
                    "size": 12,
                },
            }
            for i in range(2)
        ],
    }
    table = pa.table({"id": [1, 2], "rast": pa.array([value, None], raster)})
    pq.write_table(table, tmp_path / "theirs.parquet", store_schema=False)

    theirs = con.read_parquet(tmp_path / "theirs.parquet")
    # Stored again, the raster has the layout SedonaDB writes.
    theirs.to_parquet(tmp_path / "ours.parquet")
    ours = con.read_parquet(tmp_path / "ours.parquet")
    for df in [theirs, ours, con.create_data_frame(table)]:
        assert isinstance(pa.schema(df.schema).field("rast").type, RasterType)
        df.to_view("stored", overwrite=True)
        read = con.sql("SELECT RS_EnsureLoaded(rast) AS rast FROM stored ORDER BY id")
        first, second = read.to_arrow_table()["rast"].to_pylist()
        assert second is None
        assert [band.chunk["offset"] for band in first.bands] == [4, 16]
        for actual, expected in zip(first.bands, pixels):
            np.testing.assert_array_equal(actual.to_numpy(), expected)


def test_file_with_the_in_memory_layout_reads_as_raster(con, tmp_path):
    """Before rasters were stored as the plain struct, a file held the raster's
    Arrow storage, pixels in `data` and all."""
    rast = con.sql("SELECT RS_Example() AS rast").to_arrow_table()["rast"].chunk(0)
    pq.write_table(pa.table({"rast": rast.storage}), tmp_path / "old.parquet")
    actual = con.read_parquet(tmp_path / "old.parquet").to_arrow_table()["rast"][0]
    for actual_band, expected_band in zip(actual.as_py().bands, rast[0].as_py().bands):
        np.testing.assert_array_equal(actual_band.to_numpy(), expected_band.to_numpy())


def test_projection_and_filters_are_pushed_down(con, tmp_path):
    path = tmp_path / "rasters.parquet"
    con.sql(
        "SELECT value AS id, RS_Example() AS rast FROM generate_series(0, 7)"
    ).to_parquet(path, sort_by="id", max_row_group_size=2)
    con.read_parquet(path).to_view("stored", overwrite=True)

    def plan(sql):
        rows = con.sql(f"EXPLAIN ANALYZE {sql}").to_arrow_table()["plan"].to_pylist()
        return "\n".join(rows)

    other_column = plan("SELECT id FROM stored WHERE id = 5")
    assert "projection=[id]," in other_column
    assert "row_groups_pruned_statistics=4 total → 1 matched" in other_column

    raster_column = plan("SELECT RS_Width(rast) AS width FROM stored WHERE id = 5")
    assert "rs_fromstruct" in raster_column
    assert "row_groups_pruned_statistics=4 total → 1 matched" in raster_column

    # Pixels are loaded above the scan, in batches bounded by bytes.
    loaded = plan("SELECT RS_EnsureLoaded(rast) FROM stored")
    scan = loaded.index("DataSourceExec")
    assert loaded.index("RasterBatchSplitExec") < scan
    assert "rs_ensureloaded" not in loaded[scan:]

    # A condition on the raster runs above the scan, next to one below it.
    count = con.sql(
        "SELECT count(*) FROM stored WHERE RS_Width(rast) = 64 AND id > 5"
    ).item()
    assert count == 2


def test_sql_copy_external_table_and_insert(con, tmp_path):
    directory = tmp_path / "rasters"
    directory.mkdir()
    con.sql(
        f"COPY (SELECT 1 AS id, RS_Example() AS rast) TO '{directory}/a.parquet'"
    ).execute()
    url_table = con.sql(f"SELECT RS_Width(rast) FROM '{directory}/a.parquet'")
    assert url_table.item() == 64

    con.sql(
        f"CREATE EXTERNAL TABLE rasters STORED AS PARQUET LOCATION '{directory}/'"
    ).execute()
    con.sql("INSERT INTO rasters VALUES (2, RS_Example())").execute()
    read = con.sql(
        "SELECT id, RS_Width(rast) AS width FROM rasters ORDER BY id"
    ).to_arrow_table()
    assert read.to_pylist() == [
        {"id": 1, "width": 64},
        {"id": 2, "width": 64},
    ]
    con.sql("DROP TABLE rasters").execute()


def test_directory_with_a_file_without_the_raster_column(con, tmp_path):
    con.sql(
        "SELECT value AS id, CASE WHEN value = 1 THEN RS_Example() END AS rast "
        "FROM generate_series(1, 2)"
    ).to_parquet(tmp_path / "a.parquet")
    pq.write_table(pa.table({"id": [3]}), tmp_path / "c.parquet")
    con.read_parquet(tmp_path).to_view("stored", overwrite=True)

    ids = con.sql("SELECT id FROM stored ORDER BY id").to_arrow_table()
    assert ids["id"].to_pylist() == [1, 2, 3]
    for raster in ["rast", "RS_EnsureLoaded(rast)"]:
        widths = con.sql(f"SELECT RS_Width({raster}) AS w FROM stored ORDER BY id")
        assert widths.to_arrow_table()["w"].to_pylist() == [64, None, None]
    rasters = con.sql("SELECT rast FROM stored ORDER BY id").to_arrow_table()["rast"]
    assert [raster is None for raster in rasters.to_pylist()] == [False, True, True]
    matched = con.sql("SELECT id FROM stored WHERE RS_Width(rast) = 64")
    assert matched.to_arrow_table()["id"].to_pylist() == [1]


def test_two_raster_columns(con, tmp_path):
    path = tmp_path / "rasters.parquet"
    con.sql(
        "SELECT RS_Example() AS a, 1 AS id, "
        "RS_MakeEmptyRaster(2, 'S', 3, 4, 0.0, 0.0, 1.0) AS b"
    ).to_parquet(path)
    con.read_parquet(path).to_view("stored", overwrite=True)
    read = con.sql("SELECT RS_Width(b) AS b, RS_Width(a) AS a FROM stored")
    assert read.to_arrow_table().to_pylist() == [{"b": 3, "a": 64}]
    only_b = con.sql("SELECT b FROM stored").item()
    assert [band.to_numpy().shape for band in only_b.bands] == [(4, 3), (4, 3)]


def test_hive_partitioned_rasters(con, tmp_path):
    con.sql(
        f"COPY (SELECT value AS id, RS_Example() AS rast, "
        f"CAST(2020 + value AS VARCHAR) AS year FROM generate_series(1, 2)) "
        f"TO '{tmp_path}/' STORED AS PARQUET PARTITIONED BY (year)"
    ).execute()
    con.read_parquet(tmp_path).to_view("stored", overwrite=True)
    read = con.sql(
        "SELECT year, RS_Width(rast) AS width, id FROM stored WHERE year = '2022'"
    )
    assert read.to_arrow_table().to_pylist() == [{"year": "2022", "width": 64, "id": 2}]


def test_insert_into_a_table_with_another_struct_layout(con, tmp_path):
    stored = con.sql("SELECT RS_AsStruct(RS_Example()) AS s").to_arrow_table()["s"]
    fields = {field.name: field for field in stored.type}
    columns = {name: stored.chunk(0).field(name) for name in fields}
    columns["crs"] = columns["crs"].cast(pa.large_string())
    columns["spatial_shape"] = columns["spatial_shape"].cast(pa.large_list(pa.int64()))
    rast = pa.StructArray.from_arrays(
        [columns[name] for name in reversed(fields)], names=list(reversed(fields))
    )
    pq.write_table(pa.table({"id": [1], "rast": rast}), tmp_path / "a.parquet")

    con.sql(
        f"CREATE EXTERNAL TABLE theirs STORED AS PARQUET LOCATION '{tmp_path}/'"
    ).execute()
    con.sql("INSERT INTO theirs VALUES (2, RS_Example()), (3, NULL)").execute()
    for path in tmp_path.glob("*.parquet"):
        assert pq.read_schema(path).field("rast").type.names == list(reversed(fields))
    first, second, third = (
        con.sql("SELECT RS_EnsureLoaded(rast) AS rast FROM theirs ORDER BY id")
        .to_arrow_table()["rast"]
        .to_pylist()
    )
    assert third is None
    assert second.crs == first.crs
    for actual, expected in zip(second.bands, first.bands, strict=True):
        np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
    con.sql("DROP TABLE theirs").execute()


def test_structs_that_are_not_rasters_are_untouched(con, tmp_path):
    stored = con.sql("SELECT RS_AsStruct(RS_Example()) AS s").to_arrow_table()["s"]
    fields = list(stored.type)
    without_crs = pa.StructArray.from_arrays(
        [stored.chunk(0).field(f.name) for f in fields if f.name != "crs"],
        fields=[f for f in fields if f.name != "crs"],
    )
    required_extra = pa.StructArray.from_arrays(
        [*stored.chunk(0).flatten(), pa.array([1])],
        fields=[*fields, pa.field("tile", pa.int64(), nullable=False)],
    )
    table = pa.table({"without_crs": without_crs, "required_extra": required_extra})
    pq.write_table(table, tmp_path / "structs.parquet")
    read = con.read_parquet(tmp_path / "structs.parquet").to_arrow_table()
    assert read.to_pylist() == table.to_pylist()


def test_struct_with_an_unknown_field_stays_a_struct(con, tmp_path):
    stored = con.sql("SELECT RS_AsStruct(RS_Example()) AS s").to_arrow_table()["s"]
    stored = stored.chunk(0)
    bands = stored.field("bands")
    band = pa.StructArray.from_arrays(
        [*bands.values.flatten(), pa.array(["red", "green", "blue"])],
        fields=[*bands.type.value_type, pa.field("common_name", pa.string())],
    )
    in_bands = pa.StructArray.from_arrays(
        [
            pa.ListArray.from_arrays(bands.offsets, band)
            if field.name == "bands"
            else stored.field(field.name)
            for field in stored.type
        ],
        names=stored.type.names,
    )
    at_the_top = pa.StructArray.from_arrays(
        [*stored.flatten(), pa.array([12.5])],
        fields=[*stored.type, pa.field("cloud_cover", pa.float64())],
    )
    table = pa.table({"id": [1], "extended": at_the_top, "in_bands": in_bands})
    pq.write_table(table, tmp_path / "theirs.parquet")

    # Written again by SedonaDB, the fields are still there.
    con.read_parquet(tmp_path / "theirs.parquet").to_parquet(tmp_path / "ours.parquet")
    for name in ["theirs", "ours"]:
        df = con.read_parquet(tmp_path / f"{name}.parquet")
        assert df.to_arrow_table().to_pylist() == table.to_pylist()
        df.to_view("stored", overwrite=True)
        read = con.sql(
            "SELECT extended['cloud_cover'] AS cloud_cover, "
            "in_bands['bands'][2]['common_name'] AS name, "
            "RS_Width(RS_FromStruct(extended)) AS extended, "
            "RS_Width(RS_FromStruct(in_bands)) AS in_bands "
            "FROM stored WHERE extended['cloud_cover'] < 20"
        )
        assert read.to_arrow_table().to_pylist() == [
            {"cloud_cover": 12.5, "name": "green", "extended": 64, "in_bands": 64}
        ]


def test_rs_fromstruct_returns_a_raster_unchanged(con, tmp_path):
    (tmp_path / "pixels.bin").write_bytes(bytes(6))
    lazy = Raster.lazy(
        uri=(tmp_path / "pixels.bin").as_uri(),
        shape=(2, 3),
        dtype="UInt8",
        codecs='[{"name":"bytes"}]',
    )._array
    rasters = pa.concat_arrays([lazy, pa.nulls(1, lazy.type)])
    con.create_data_frame(pa.table({"id": [1, 2], "rast": rasters})).to_parquet(
        tmp_path / "rasters.parquet"
    )
    # Loading the pixels would need the file.
    (tmp_path / "pixels.bin").unlink()
    con.read_parquet(tmp_path / "rasters.parquet").to_view("stored", overwrite=True)
    unloaded, null = (
        con.sql("SELECT RS_FromStruct(rast) AS rast FROM stored ORDER BY id")
        .to_arrow_table()["rast"]
        .to_pylist()
    )
    assert null is None
    assert unloaded.bands[0].chunk["uri"].endswith("pixels.bin")
    assert len(unloaded.bands[0].source_data) == 0


def test_nested_rasters_stay_structs(con, tmp_path):
    path = tmp_path / "nested.parquet"
    con.sql(
        "SELECT named_struct('r', RS_Example()) AS s, [RS_Example()] AS l"
    ).to_parquet(path)
    con.read_parquet(path).to_view("nested", overwrite=True)
    read = con.sql("SELECT * FROM nested").to_arrow_table()
    assert pa.types.is_struct(read.schema.field("s").type.field("r").type)
    assert pa.types.is_struct(read.schema.field("l").type.value_type)

    expected = con.sql("SELECT RS_Example()").item().bands[0].to_numpy()
    for nested in ["s['r']", "l[1]"]:
        actual = con.sql(f"SELECT RS_FromStruct({nested}) FROM nested").item()
        np.testing.assert_array_equal(actual.bands[0].to_numpy(), expected)


def test_view_of_an_explicit_struct_stays_a_struct(con):
    con.sql("SELECT RS_AsStruct(RS_Example()) AS s").to_view("structs", overwrite=True)
    read = con.sql("SELECT s FROM structs").to_arrow_table()
    assert pa.types.is_struct(read.schema.field("s").type)
