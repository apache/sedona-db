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

"""Tile rows of an MRF refer to the byte ranges its index gives."""

import json
import re
import struct

import numpy as np
import pytest
import shapely

rasterio = pytest.importorskip("rasterio")

# Three by two pages of 64, the last of each cropped by the image's edge.
WIDTH, HEIGHT, PAGE = 150, 100, 64
CORNERS = [(y, x) for y in (0, 64) for x in (0, 64, 128)]


@pytest.fixture(autouse=True)
def mrf_driver():
    with rasterio.Env() as env:
        if "MRF" not in env.drivers():
            pytest.skip("this GDAL was built without its MRF driver")


@pytest.fixture()
def lerc(tmp_path):
    """Skips when GDAL's MRF driver was built without LERC."""
    try:
        write_mrf(tmp_path / "probe.mrf", "lerc", "pixel")
    except rasterio.errors.RasterioError:
        pytest.skip("this GDAL's MRF driver was built without LERC")


def write_mrf(path, compress, interleave, dtype="uint8", bands=4, **options):
    pixels = np.random.default_rng(0).integers(1, 200, (bands, HEIGHT, WIDTH))
    pixels = pixels.astype(dtype)
    with rasterio.open(
        path,
        "w",
        driver="MRF",
        width=WIDTH,
        height=HEIGHT,
        count=bands,
        dtype=dtype,
        crs="EPSG:26915",
        transform=rasterio.transform.from_origin(1000, 9000, 2, 2),
        compress=compress,
        interleave=interleave,
        blocksize=PAGE,
        **options,
    ) as dst:
        dst.write(pixels)
    return pixels


def read_index(path):
    """The byte ranges in an index: big-endian offset and size pairs."""
    return list(struct.iter_unpack(">QQ", path.with_suffix(".idx").read_bytes()))


@pytest.mark.parametrize("interleave", ["pixel", "band"])
@pytest.mark.parametrize(
    ("compress", "dtype", "options"),
    [
        ("none", "uint8", {}),
        ("none", "uint16", {"netbyteorder": True}),
        ("deflate", "uint8", {}),
        ("deflate", "uint16", {}),
        ("deflate", "float32", {"options": "GZ:ON"}),
    ],
)
def test_tiles_hold_the_pixels_gdal_reads(
    con, tmp_path, compress, dtype, options, interleave
):
    path = tmp_path / "t.mrf"
    write_mrf(path, compress, interleave, dtype, **options)
    con.read(path, options={"tile": True}).to_view("tiles", overwrite=True)
    rows = con.sql(
        "SELECT RS_EnsureLoaded(raster) AS raster FROM tiles "
        "ORDER BY RS_UpperLeftY(raster) DESC, RS_UpperLeftX(raster)"
    ).to_arrow_table()["raster"]
    with rasterio.open(path) as src:
        expected = src.read()
    assert len(rows) == 6
    for (y, x), raster in zip(CORNERS, rows.to_pylist()):
        bands = [band.to_numpy() for band in raster.bands]
        # An interleaved page is one band, with an axis for the file's bands.
        if interleave == "pixel":
            assert len(bands) == 1
            actual = bands[0]
        else:
            assert len(bands) == 4
            actual = np.stack(bands)
        assert actual.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(actual, expected[:, y : y + PAGE, x : x + PAGE])


@pytest.mark.parametrize("interleave", ["pixel", "band"])
def test_lerc_tiles_refer_to_the_ranges_in_the_index(con, tmp_path, lerc, interleave):
    path = tmp_path / "t.mrf"
    write_mrf(path, "lerc", interleave)
    # Overviews come after the full resolution in the index.
    with rasterio.open(path, "r+") as dst:
        dst.build_overviews([2, 4], rasterio.enums.Resampling.nearest)
    index = read_index(path)
    # Nothing here reads the pixels.
    data_file = path.with_suffix(".lrc")
    data_file.unlink()

    con.read(path, options={"tile": True}).to_view("tiles", overwrite=True)
    table = con.sql(
        "SELECT raster, RS_BandPath(raster) AS path, RS_Width(raster) AS width, "
        "RS_Height(raster) AS height, ST_AsText(RS_ConvexHull(raster)) AS footprint, "
        "RS_SRID(raster) AS srid FROM tiles "
        "ORDER BY RS_UpperLeftY(raster) DESC, RS_UpperLeftX(raster)"
    ).to_pandas()

    bands_per_tile = 1 if interleave == "pixel" else 4
    assert len(table) == 6
    assert len(index) > 6 * bands_per_tile
    for tile, ((y, x), row) in enumerate(zip(CORNERS, table.itertuples())):
        width, height = min(PAGE, WIDTH - x), min(PAGE, HEIGHT - y)
        assert (row.width, row.height, row.srid) == (width, height, 26915)
        left, top = 1000 + 2 * x, 9000 - 2 * y
        footprint = shapely.from_wkt(row.footprint)
        assert footprint.bounds == (left, top - 2 * height, left + 2 * width, top)
        assert row.path == data_file.as_uri()
        assert len(row.raster.bands) == bands_per_tile
        for i, band in enumerate(row.raster.bands):
            chunk = band.chunk
            assert chunk["uri"] == data_file.as_uri()
            assert (chunk["offset"], chunk["size"]) == index[tile * bands_per_tile + i]
            codecs = [codec["name"] for codec in json.loads(band.codecs)]
            if interleave == "pixel":
                assert codecs == ["transpose", "imagecodecs_lerc"]
                assert band.source_shape == (4, PAGE, PAGE)
                assert band.shape == (4, height, width)
            else:
                assert codecs == ["imagecodecs_lerc"]
                assert band.source_shape == (PAGE, PAGE)
                assert band.shape == (height, width)


def test_loading_a_lerc_tile_names_the_missing_codec(con, tmp_path, lerc):
    write_mrf(tmp_path / "t.mrf", "lerc", "pixel")
    con.read(tmp_path / "t.mrf", options={"tile": True}).to_view("t", overwrite=True)
    with pytest.raises(Exception, match="imagecodecs_lerc"):
        con.sql("SELECT RS_EnsureLoaded(raster) FROM t").to_arrow_table()


@pytest.mark.parametrize("compress", ["none", "lerc"])
@pytest.mark.parametrize(("nodata", "fill"), [(-7, -7), (None, 0)])
def test_tiles_left_out_of_the_file_are_filled(
    con, tmp_path, lerc, compress, nodata, fill
):
    path = tmp_path / "t.mrf"
    with rasterio.open(
        path,
        "w",
        driver="MRF",
        width=128,
        height=64,
        count=1,
        dtype="int16",
        nodata=nodata,
        transform=rasterio.transform.from_origin(1000, 9000, 2, 2),
        compress=compress,
        blocksize=64,
    ) as dst:
        window = rasterio.windows.Window(64, 0, 64, 64)
        dst.write(np.full((1, 64, 64), 3, "int16"), window=window)
    assert read_index(path)[0][1] == 0
    con.read(path, options={"tile": True}).to_view("t", overwrite=True)
    band = (
        con.sql(
            "SELECT RS_EnsureLoaded(raster) AS raster FROM t "
            "WHERE RS_UpperLeftX(raster) = 1000"
        )
        .to_arrow_table()["raster"][0]
        .as_py()
        .bands[0]
    )
    assert band.chunk is None
    assert band.nodata == nodata
    np.testing.assert_array_equal(band.to_numpy(), np.full((64, 64), fill, "int16"))


def test_projection_may_be_an_epsg_code(con, tmp_path):
    path = tmp_path / "t.mrf"
    write_mrf(path, "none", "pixel")
    header, count = re.subn(
        "<Projection>.*</Projection>",
        "<Projection>EPSG:26915</Projection>",
        path.read_text(),
        flags=re.DOTALL,
    )
    assert count == 1
    path.write_text(header)
    con.read(path, options={"tile": True}).to_view("t", overwrite=True)
    srids = con.sql("SELECT DISTINCT RS_SRID(raster) AS srid FROM t").to_pandas()
    assert srids["srid"].tolist() == [26915]


def test_unsupported_mrfs_say_why(con, tmp_path):
    write_mrf(tmp_path / "png.mrf", "png", "pixel")
    with pytest.raises(Exception, match="no codec is known for its PNG compression"):
        con.read(tmp_path / "png.mrf", options={"tile": True}).to_arrow_table()

    write_mrf(tmp_path / "short.mrf", "none", "pixel")
    index = tmp_path / "short.idx"
    index.write_bytes(index.read_bytes()[:-16])
    with pytest.raises(Exception, match="short.idx"):
        con.read(tmp_path / "short.mrf", options={"tile": True}).to_arrow_table()
    index.unlink()
    with pytest.raises(Exception, match="cannot read its index"):
        con.read(tmp_path / "short.mrf", options={"tile": True}).to_arrow_table()

    with pytest.raises(Exception, match="set the 'tile' option"):
        con.read(tmp_path / "short.mrf").to_arrow_table()
