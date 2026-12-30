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

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def test_in_memory_raster_round_trips_through_plain_parquet(con, tmp_path):
    stored = con.sql("SELECT RS_AsStruct(RS_Example()) AS rast").to_arrow_table()
    # Without the Arrow schema in the file, the struct reads back with plain
    # string and binary types, as a reader that knows nothing of SedonaDB
    # decodes it.
    pq.write_table(stored, tmp_path / "rasters.parquet", store_schema=False)
    con.read_parquet(tmp_path / "rasters.parquet").to_view("stored", overwrite=True)
    read = con.sql("SELECT rast FROM stored").to_arrow_table()
    assert read.schema.field("rast").type.field("crs").type == pa.string()

    expected = con.sql(
        "SELECT RS_Metadata(RS_Example()) AS metadata, RS_EnsureLoaded(RS_Example()) AS rast"
    ).to_arrow_table()
    actual = con.sql(
        "SELECT RS_Metadata(RS_FromStruct(rast)) AS metadata, "
        "RS_EnsureLoaded(RS_FromStruct(rast)) AS rast FROM stored"
    ).to_arrow_table()
    assert actual["metadata"] == expected["metadata"]
    expected_bands = expected["rast"][0].as_py().bands
    actual_bands = actual["rast"][0].as_py().bands
    assert len(actual_bands) == len(expected_bands) == 3
    for actual_band, expected_band in zip(actual_bands, expected_bands):
        np.testing.assert_array_equal(actual_band.to_numpy(), expected_band.to_numpy())


def test_out_db_raster_keeps_its_chunk_through_plain_parquet(con, tmp_path):
    pytest.importorskip("rasterio")
    from sedonadb.raster_testing import write_geotiff

    pixels = np.arange(6, dtype="uint16").reshape(1, 2, 3)
    write_geotiff(tmp_path / "pixels.tif", pixels, bbox=(10.0, 20.0, 13.0, 22.0))
    con.read(tmp_path / "pixels.tif").to_view("tif", overwrite=True)

    stored = con.sql("SELECT RS_AsStruct(raster) AS rast FROM tif").to_arrow_table()
    chunk = stored["rast"][0].as_py()["bands"][0]["chunk"]
    assert chunk["uri"].endswith("pixels.tif")
    assert chunk["inline"] is None

    pq.write_table(stored, tmp_path / "rasters.parquet", store_schema=False)
    con.read_parquet(tmp_path / "rasters.parquet").to_view("stored", overwrite=True)
    loaded = con.sql("SELECT RS_EnsureLoaded(RS_FromStruct(rast)) FROM stored").item()
    np.testing.assert_array_equal(loaded.bands[0].to_numpy(), pixels[0])


def test_edited_and_windowed_rasters_store_their_own_pixels(con, tmp_path):
    """A band whose pixels no longer match its file is stored with its
    pixels, not with the reference to the file."""
    pytest.importorskip("rasterio")
    from sedonadb.raster_testing import write_geotiff

    pixels = np.arange(16, dtype="uint8").reshape(1, 4, 4)
    write_geotiff(tmp_path / "pixels.tif", pixels, bbox=(0.0, 0.0, 4.0, 4.0))
    con.read(tmp_path / "pixels.tif").to_view("tif", overwrite=True)

    def stored(raster):
        return con.sql(
            f"SELECT RS_EnsureLoaded(RS_FromStruct(RS_AsStruct({raster}))) FROM tif"
        ).item()

    edited = pixels[0].copy()
    edited[0, 1] = 99
    set_value = "RS_SetValue(raster, 1, 2, 1, 99.0)"
    np.testing.assert_array_equal(stored(set_value).bands[0].to_numpy(), edited)
    # Stored once with its pixels inline, then edited.
    set_inline = "RS_SetValue(RS_FromStruct(RS_AsStruct(RS_SetValue(raster, 1, 1, 1, 50.0))), 1, 2, 1, 99.0)"
    edited[0, 0] = 50
    np.testing.assert_array_equal(stored(set_inline).bands[0].to_numpy(), edited)

    # Tiles read as windows of the file.
    con.sql(
        "SELECT t['tile'] AS tile FROM "
        "(SELECT UNNEST(RS_LazyTile(raster, 2, 2)) AS t FROM tif)"
    ).to_view("tiles", overwrite=True)
    tiles = con.sql(
        "SELECT RS_EnsureLoaded(RS_FromStruct(RS_AsStruct(RS_EnsureLoaded(tile)))) "
        "AS tile FROM tiles"
    ).to_arrow_table()["tile"]
    actual = sorted(t.as_py().bands[0].to_numpy().tolist() for t in tiles)
    corners = [(0, 0), (0, 2), (2, 0), (2, 2)]
    assert actual == [pixels[0, y : y + 2, x : x + 2].tolist() for y, x in corners]


def test_rs_fromstruct_names_the_field_a_struct_lacks(con):
    with pytest.raises(Exception, match="RS_FromStruct: field 'transform' is missing"):
        con.sql(
            "SELECT RS_FromStruct(named_struct('crs', 'EPSG:4326'))"
        ).to_arrow_table()
