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

"""Tile rows of TIFFs: tiles decoded by codecs hold the pixels GDAL reads."""

import http.server
import json
import struct
import threading

import numpy as np
import pytest
import sedonadb

rasterio = pytest.importorskip("rasterio")
rasterio_shutil = pytest.importorskip("rasterio.shutil")

TILE = 64


def write_tiff(path, pixels, **options):
    """Write `[band, y, x]` pixels, by default in tiles of 64x64, with the
    upper left corner at (1000, 9000) and pixels of 2x3."""
    bands, height, width = pixels.shape
    profile = {"tiled": True, "blockxsize": TILE, "blockysize": TILE, **options}
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=bands,
        dtype=pixels.dtype,
        crs="EPSG:26915",
        transform=rasterio.transform.from_origin(1000, 9000, 2, 3),
        **profile,
    ) as dst:
        dst.write(pixels)


def random_pixels(dtype, shape=(3, 150, 150)):
    return np.random.default_rng(0).integers(0, 100, shape).astype(dtype)


def read_tiles(con, path):
    """Each tile's codec names, stored raster and loaded raster, by the row
    and column of its upper left pixel."""
    con.read(path, options={"tile": True}).to_view("tiles", overwrite=True)
    table = con.sql(
        "SELECT RS_UpperLeftX(raster) AS x, RS_UpperLeftY(raster) AS y, "
        "raster AS stored, RS_EnsureLoaded(raster) AS loaded FROM tiles"
    ).to_arrow_table()
    tiles = {}
    for row in table.to_pylist():
        corner = (int(9000 - row["y"]) // 3, int(row["x"] - 1000) // 2)
        codecs = [codec["name"] for codec in json.loads(row["stored"].bands[0].codecs)]
        tiles[corner] = (codecs, row["stored"], row["loaded"])
    assert len(tiles) == table.num_rows
    return tiles


@pytest.mark.parametrize("interleave", ["pixel", "band"])
@pytest.mark.parametrize(
    ("dtype", "options", "codecs"),
    [
        ("uint8", {}, ["bytes"]),
        ("int8", {"compress": "deflate"}, ["bytes", "numcodecs.zlib"]),
        ("uint16", {"compress": "zstd"}, ["bytes", "zstd"]),
        ("int32", {"compress": "deflate", "endianness": "big"}, None),
        ("float32", {"compress": "deflate", "bigtiff": "yes"}, None),
        ("float64", {"endianness": "big", "bigtiff": "yes"}, ["bytes"]),
    ],
)
def test_tiles_hold_the_pixels_of_the_file(
    con, tmp_path, dtype, options, codecs, interleave
):
    pixels = random_pixels(dtype)
    write_tiff(tmp_path / "t.tif", pixels, interleave=interleave, **options)
    codecs = codecs or ["bytes", "numcodecs.zlib"]
    if interleave == "pixel":
        codecs = ["transpose", *codecs]

    # The image crops the last tiles across and down to 22 of 64 pixels.
    tiles = read_tiles(con, tmp_path / "t.tif")
    assert len(tiles) == 9
    for (y, x), (actual_codecs, stored, loaded) in tiles.items():
        expected = pixels[:, y : y + TILE, x : x + TILE]
        assert actual_codecs == codecs
        assert (stored.height, stored.width) == expected.shape[1:]
        bands = [band.to_numpy() for band in loaded.bands]
        if interleave == "pixel":
            assert len(bands) == 1
            bands = bands[0]
        np.testing.assert_array_equal(np.stack(bands), expected)
        assert bands[0].dtype == np.dtype(dtype)


TRANSPOSE = {"name": "transpose", "configuration": {"order": [1, 2, 0]}}
LITTLE = {"name": "bytes", "configuration": {"endian": "little"}}
BIG = {"name": "bytes", "configuration": {"endian": "big"}}
ZLIB = {"name": "numcodecs.zlib", "configuration": {"level": 6}}
ZSTD = {"name": "zstd", "configuration": {"level": 3, "checksum": False}}


def predictor(name, axis):
    return {"name": name, "configuration": {"axis": axis, "dist": 1}}


@pytest.mark.parametrize(
    ("dtype", "options", "codecs"),
    [
        (
            "uint8",
            {"compress": "lzw", "interleave": "band"},
            [LITTLE, {"name": "imagecodecs_lzw", "configuration": {}}],
        ),
        (
            "uint16",
            {
                "compress": "deflate",
                "predictor": 2,
                "endianness": "big",
                "interleave": "pixel",
            },
            [TRANSPOSE, predictor("imagecodecs_delta", -2), BIG, ZLIB],
        ),
        (
            "int32",
            {"compress": "zstd", "predictor": 2, "interleave": "band"},
            [predictor("imagecodecs_delta", -1), LITTLE, ZSTD],
        ),
        (
            "float32",
            {"compress": "deflate", "predictor": 3, "interleave": "pixel"},
            [TRANSPOSE, predictor("imagecodecs_floatpred", -2), ZLIB],
        ),
        (
            "float64",
            {"compress": "zstd", "predictor": 3, "interleave": "band"},
            [predictor("imagecodecs_floatpred", -1), ZSTD],
        ),
        (
            "float32",
            {"compress": "lerc_zstd", "interleave": "pixel"},
            [
                TRANSPOSE,
                {"name": "imagecodecs_lerc", "configuration": {"compression": "zstd"}},
            ],
        ),
        (
            "uint8",
            {"compress": "jpeg", "photometric": "ycbcr", "interleave": "pixel"},
            [
                TRANSPOSE,
                {
                    "name": "imagecodecs_jpeg",
                    "configuration": {
                        "colorspace_data": "RGB",
                        "colorspace_jpeg": "YCbCr",
                    },
                },
            ],
        ),
        (
            "uint16",
            {"compress": "packbits", "interleave": "band"},
            [LITTLE, {"name": "imagecodecs_packbits", "configuration": {}}],
        ),
        (
            "uint8",
            {"compress": "lzma", "interleave": "band"},
            [LITTLE, {"name": "imagecodecs_lzma", "configuration": {}}],
        ),
        (
            "uint8",
            {"nbits": 7, "compress": "deflate", "interleave": "pixel"},
            [
                TRANSPOSE,
                {
                    "name": "imagecodecs_packints",
                    "configuration": {"bitspersample": 7, "runlen": 192},
                },
                ZLIB,
            ],
        ),
        (
            "uint8",
            {"nbits": 1, "compress": "ccittfax4", "interleave": "band"},
            [{"name": "imagecodecs_ccittfax4", "configuration": {}}],
        ),
        (
            "uint8",
            {"compress": "webp", "webp_lossless": "yes", "interleave": "pixel"},
            [
                TRANSPOSE,
                {"name": "imagecodecs_webp", "configuration": {"hasalpha": False}},
            ],
        ),
    ],
)
def test_tiles_refer_to_what_no_codec_here_decodes(
    con, tmp_path, dtype, options, codecs
):
    write_tiff(tmp_path / "t.tif", random_pixels(dtype, (3, 100, 192)), **options)
    con.read(tmp_path / "t.tif", options={"tile": True}).to_view("t", overwrite=True)
    interior = "FROM t WHERE RS_Height(raster) = 64 AND RS_UpperLeftX(raster) = 1256"
    raster = con.sql(f"SELECT raster {interior}").item()

    with rasterio.open(tmp_path / "t.tif") as src:
        for band_idx, band in enumerate(raster.bands, start=1):
            for item, field in [("BLOCK_OFFSET", "offset"), ("BLOCK_SIZE", "size")]:
                stored = src.get_tag_item(f"{item}_2_0", "TIFF", bidx=band_idx)
                assert band.chunk[field] == int(stored)
    actual = json.loads(raster.bands[0].codecs)
    tables = actual[-1]["configuration"].pop("tables", None)
    assert (tables is not None) == (options["compress"] == "jpeg")
    assert actual == codecs

    # Metadata reads as it does for any tile; pixels need the codec.
    metadata = con.sql(f"SELECT RS_Metadata(raster) {interior}").item()
    assert (metadata["upperLeftX"], metadata["upperLeftY"]) == (1256, 9000)
    assert (metadata["gridWidth"], metadata["gridHeight"]) == (64, 64)
    assert (metadata["tileWidth"], metadata["tileHeight"]) == (64, 64)
    missing = next(
        codec["name"] for codec in codecs if codec["name"].startswith("imagecodecs")
    )
    with pytest.raises(sedonadb._lib.SedonaError, match=missing):
        con.sql(f"SELECT RS_EnsureLoaded(raster) {interior}").to_arrow_table()

    # Without tiles, GDAL reads the file.
    con.read(tmp_path / "t.tif").to_view("whole", overwrite=True)
    loaded = con.sql("SELECT RS_EnsureLoaded(raster) FROM whole").item()
    with rasterio.open(tmp_path / "t.tif") as src:
        np.testing.assert_array_equal(
            np.stack([band.to_numpy() for band in loaded.bands]), src.read()
        )


@pytest.mark.parametrize(
    ("dtype", "options", "reason"),
    [
        ("uint8", {"photometric": "cmyk", "count": 4}, "CMYK"),
        ("uint8", {"photometric": "cielab"}, "CIELab"),
        ("uint16", {"compress": "lerc", "endianness": "big"}, "big-endian"),
        (
            "uint8",
            {"compress": "lerc", "count": 4, "alpha": "yes", "interleave": "pixel"},
            "alpha",
        ),
    ],
)
def test_layouts_no_codecs_describe_are_errors(con, tmp_path, dtype, options, reason):
    options = dict(options)
    pixels = random_pixels(dtype, (options.pop("count", 3), 64, 64))
    write_tiff(tmp_path / "t.tif", pixels, **options)
    write_tiff(tmp_path / "fine.tif", pixels)
    for path in [tmp_path / "t.tif", tmp_path]:
        with pytest.raises(sedonadb._lib.SedonaError, match=reason) as error:
            con.read(path, format="tif", options={"tile": True}).to_arrow_table()
        assert "t.tif' by tile" in str(error.value)
        assert "without the 'tile' option" in str(error.value)
    con.read(tmp_path / "t.tif").to_arrow_table()


def test_interleaved_bands_of_different_nodata_are_an_error(con, tmp_path):
    for interleave in ["pixel", "band"]:
        path = tmp_path / f"{interleave}.tif"
        write_tiff(path, random_pixels("uint8", (2, 64, 64)), interleave=interleave)
        path.with_suffix(".tif.aux.xml").write_text(
            "<PAMDataset>"
            '<PAMRasterBand band="1"><NoDataValue>1</NoDataValue></PAMRasterBand>'
            '<PAMRasterBand band="2"><NoDataValue>2</NoDataValue></PAMRasterBand>'
            "</PAMDataset>"
        )
    with pytest.raises(sedonadb._lib.SedonaError, match="different nodata"):
        read_tiles(con, tmp_path / "pixel.tif")
    ((_, stored, _),) = read_tiles(con, tmp_path / "band.tif").values()
    assert [band.nodata for band in stored.bands] == [1, 2]


def test_single_band_tiles_have_no_band_axis(con, tmp_path):
    pixels = random_pixels("uint8", (1, 128, 128))
    write_tiff(tmp_path / "t.tif", pixels, compress="deflate")
    codecs, _, loaded = read_tiles(con, tmp_path / "t.tif")[(64, 0)]
    assert codecs == ["bytes", "numcodecs.zlib"]
    np.testing.assert_array_equal(loaded.bands[0].to_numpy(), pixels[0, 64:, :64])


@pytest.mark.parametrize(
    ("options", "codecs"),
    [
        ({"count": 1}, ["bytes"]),
        ({"count": 1, "compress": "deflate"}, ["bytes", "numcodecs.zlib"]),
        ({"count": 3, "interleave": "pixel"}, ["transpose", "bytes"]),
        ({"count": 3, "interleave": "band"}, ["bytes"]),
        (
            {"count": 3, "interleave": "band", "compress": "zstd"},
            ["bytes", "zstd"],
        ),
    ],
)
def test_strips_are_tiles_as_wide_as_the_image(con, tmp_path, options, codecs):
    options = dict(options)
    pixels = random_pixels("int16", (options.pop("count"), 23, 150))
    write_tiff(tmp_path / "t.tif", pixels, tiled=False, blockysize=5, **options)
    tiles = read_tiles(con, tmp_path / "t.tif")
    assert sorted(tiles) == [(0, 0), (5, 0), (10, 0), (15, 0), (20, 0)]
    for (y, _), (actual_codecs, stored, loaded) in tiles.items():
        assert actual_codecs == codecs
        bands = [band.to_numpy() for band in loaded.bands]
        if "transpose" in codecs:
            bands = bands[0]
        np.testing.assert_array_equal(np.stack(bands), pixels[:, y : y + 5])
    # The last strip is stored with the rows it has, not padded to five.
    if codecs[-1] == "bytes":
        size = 3 * 150 * 2 * (3 if "transpose" in codecs else 1)
        assert tiles[(20, 0)][1].bands[0].chunk["size"] == size


def test_a_strip_gdal_splits_is_one_tile(con, tmp_path):
    pixels = random_pixels("uint8", (3, 2500, 40))
    write_tiff(
        tmp_path / "t.tif",
        pixels,
        tiled=False,
        blockysize=2500,
        interleave="pixel",
        compress="deflate",
    )
    with rasterio.open(tmp_path / "t.tif") as src:
        assert src.block_shapes[0] == (1, 40)
    ((codecs, _, loaded),) = read_tiles(con, tmp_path / "t.tif").values()
    assert codecs == ["transpose", "bytes", "numcodecs.zlib"]
    np.testing.assert_array_equal(loaded.bands[0].to_numpy(), pixels)


@pytest.mark.parametrize(("nodata", "fill"), [(7, 7), (None, 0)])
def test_tiles_left_out_of_a_sparse_file_are_nodata(con, tmp_path, nodata, fill):
    with rasterio.open(
        tmp_path / "t.tif",
        "w",
        driver="GTiff",
        width=150,
        height=64,
        count=2,
        dtype="int16",
        nodata=nodata,
        transform=rasterio.transform.from_origin(1000, 9000, 2, 3),
        tiled=True,
        blockxsize=64,
        blockysize=64,
        sparse_ok=True,
    ) as dst:
        window = rasterio.windows.Window(64, 0, 64, 64)
        dst.write(np.full((2, 64, 64), 3, "int16"), window=window)
    tiles = read_tiles(con, tmp_path / "t.tif")
    for corner, width in [((0, 0), 64), ((0, 128), 22)]:
        codecs, stored, loaded = tiles[corner]
        assert codecs == ["transpose", "bytes"]
        assert stored.bands[0].chunk is None
        assert loaded.bands[0].nodata == nodata
        np.testing.assert_array_equal(
            loaded.bands[0].to_numpy(), np.full((2, 64, width), fill)
        )
    np.testing.assert_array_equal(
        tiles[(0, 64)][2].bands[0].to_numpy(), np.full((2, 64, 64), 3)
    )


@pytest.mark.parametrize(
    ("dtype", "nodata", "fill"),
    [("uint8", 300, 255), ("int16", -99999, -32768), ("int16", -1.5, -2)],
)
def test_nodata_that_does_not_fit_fills_as_gdal_does(
    con, tmp_path, dtype, nodata, fill
):
    path = tmp_path / "t.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=64,
        height=64,
        count=1,
        dtype=dtype,
        nodata=1,
        sparse_ok=True,
        transform=rasterio.transform.from_origin(1000, 9000, 2, 3),
    ):
        pass
    # GDAL does not write such a value, so replace the text of the tag, which
    # moves to the end of the file.
    data = bytearray(path.read_bytes())
    at = data.index(struct.pack("<HHI", 42113, 2, 2))
    text = f"{nodata}\0".encode()
    if len(text) <= 4:
        value = text.ljust(4, b"\0")
    else:
        value = struct.pack("<I", len(data))
        data += text
    data[at : at + 12] = struct.pack("<HHI", 42113, 2, len(text)) + value
    path.write_bytes(data)

    with rasterio.open(path) as src:
        assert (src.read() == fill).all()
    for _, _, loaded in read_tiles(con, path).values():
        assert (loaded.bands[0].to_numpy() == fill).all()


def test_cog_tiles_are_of_the_full_resolution_image(con, tmp_path):
    pixels = random_pixels("uint8", (3, 1024, 1024))
    with rasterio.MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            width=1024,
            height=1024,
            count=3,
            dtype="uint8",
            transform=rasterio.transform.from_origin(1000, 9000, 2, 3),
        ) as dst:
            dst.write(pixels)
            dst.write_mask(np.eye(1024, dtype="uint8") * 255)
        rasterio_shutil.copy(
            memory.name,
            tmp_path / "t.tif",
            driver="COG",
            compress="deflate",
            blocksize=256,
        )
    with rasterio.open(tmp_path / "t.tif") as src:
        assert src.overviews(1) == [2, 4]
        assert src.mask_flag_enums[0] == [rasterio.enums.MaskFlags.per_dataset]

    tiles = read_tiles(con, tmp_path / "t.tif")
    assert len(tiles) == 16
    for (y, x), (codecs, _, loaded) in tiles.items():
        assert codecs == ["transpose", "bytes", "numcodecs.zlib"]
        np.testing.assert_array_equal(
            loaded.bands[0].to_numpy(), pixels[:, y : y + 256, x : x + 256]
        )


def test_a_tile_index_past_the_first_read(con, tmp_path):
    """64 tiles across and down, whose offsets and sizes take 32 kB."""
    pixels = random_pixels("uint8", (1, 1024, 1024))
    write_tiff(tmp_path / "t.tif", pixels, blockxsize=16, blockysize=16)
    tiles = read_tiles(con, tmp_path / "t.tif")
    assert len(tiles) == 4096
    for (y, x), (codecs, _, loaded) in tiles.items():
        assert codecs == ["bytes"]
        np.testing.assert_array_equal(
            loaded.bands[0].to_numpy(), pixels[0, y : y + 16, x : x + 16]
        )


def test_tiles_name_the_file_they_are_in(con, tmp_path):
    """The names decode to, or are cut short to, one another."""
    values = {"a b.tif": 1, "a%20b.tif": 2, "a%2520b.tif": 3, "a#b.tif": 4, "a": 5}
    for name, value in values.items():
        write_tiff(tmp_path / name, np.full((1, 64, 64), value, "uint8"))
    con.read(tmp_path, format="tif", options={"tile": True}).to_view(
        "named", overwrite=True
    )
    actual = con.sql("SELECT RS_Value(raster, 1, 1, 1) AS value FROM named")
    assert sorted(actual.to_pandas()["value"]) == [1, 2, 3, 4]


def test_requests_of_reading_tiles(tmp_path):
    """One read of each file's header, and one of each tile that is loaded."""
    pixels = random_pixels("uint8", (3, 256, 256))
    files = {}
    for name in ["a.tif", "b.tif"]:
        write_tiff(tmp_path / name, pixels, compress="deflate", interleave="pixel")
        files[f"/{name}"] = (tmp_path / name).read_bytes()
    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            data = files.get(self.path, b"")
            start, end = 0, len(data)
            if "Range" in self.headers:
                start, last = self.headers["Range"].removeprefix("bytes=").split("-")
                start, end = int(start), min(int(last) + 1, end)
            # GDAL reads the header too, on its own.
            if self.command == "GET" and "GDAL" not in self.headers["User-Agent"]:
                requests.append((self.path, start, end - start))
            self.send_response(206 if "Range" in self.headers else 200)
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(data)}")
            self.send_header("Content-Length", str(end - start))
            self.send_header("Last-Modified", "Mon, 01 Jan 2024 00:00:00 GMT")
            self.send_header("ETag", '"1"')
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(data[start:end])

        do_HEAD = do_GET

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        con = sedonadb.connect()
        base = f"http://127.0.0.1:{server.server_port}"
        for name in files:
            con.read(f"{base}{name}", options={"tile": True}).to_view(
                "remote", overwrite=True
            )
            corner = "RS_UpperLeftX(raster) = 1128 AND RS_UpperLeftY(raster) >= 8808"
            requests.clear()
            table = con.sql(
                "SELECT raster AS stored, RS_EnsureLoaded(raster) AS loaded "
                f"FROM remote WHERE {corner}"
            ).to_arrow_table()
            assert table.num_rows == 2
            chunks = [row.as_py().bands[0].chunk for row in table["stored"]]
            assert requests[0] == (name, 0, 16 * 1024)
            assert sorted(requests[1:]) == sorted(
                (name, chunk["offset"], chunk["size"]) for chunk in chunks
            )
    finally:
        server.shutdown()
        server.server_close()


def test_a_file_replaced_after_it_was_indexed_fails(tmp_path):
    con = sedonadb.connect()
    path = tmp_path / "t.tif"
    write_tiff(path, np.full((1, 64, 64), 1, "uint8"))
    stored = con.read(path, options={"tile": True}).to_arrow_table()
    con.create_data_frame(stored).to_view("stored")
    write_tiff(tmp_path / "new.tif", np.full((1, 64, 64), 2, "uint8"))
    (tmp_path / "new.tif").replace(path)
    with pytest.raises(sedonadb._lib.SedonaError, match="has changed since"):
        con.sql("SELECT RS_EnsureLoaded(raster) FROM stored").to_arrow_table()


@pytest.mark.parametrize("interleave", ["pixel", "band"])
def test_functions_read_tiles(con, tmp_path, interleave):
    pixels = random_pixels("uint8", (3, 64, 64))
    write_tiff(
        tmp_path / "t.tif", pixels, compress="deflate", nodata=0, interleave=interleave
    )
    con.read(tmp_path / "t.tif", options={"tile": True}).to_view("t", overwrite=True)

    # GDAL opens files itself, but not their tiles.
    for call in ["RS_AsGeoTiff(raster)", "RS_Polygonize(raster, 1)"]:
        with pytest.raises(sedonadb._lib.SedonaError, match="RS_EnsureLoaded first"):
            con.sql(f"SELECT {call} FROM t").to_arrow_table()
    con.read(tmp_path / "t.tif").to_view("whole", overwrite=True)
    plan = con.sql("SELECT RS_AsGeoTiff(raster) FROM whole").explain().to_pandas()
    assert "rs_ensureloaded" not in plan.to_string().lower()

    tiff = con.sql("SELECT RS_AsGeoTiff(RS_EnsureLoaded(raster)) FROM t").item()
    with rasterio.MemoryFile(tiff) as file, file.open() as src:
        np.testing.assert_array_equal(src.read(), pixels)
    polygons = con.sql("SELECT RS_Polygonize(RS_EnsureLoaded(raster), 1) FROM t").item()
    assert {polygon["value"] for polygon in polygons} == set(pixels[0].flat)
    metadata = con.sql("SELECT RS_Metadata(raster) FROM t").item()
    assert (metadata["tileWidth"], metadata["tileHeight"]) == (64, 64)
    burned = con.sql(
        "SELECT RS_AsRaster(RS_ConvexHull(raster), raster, 'D', false, 1.0) FROM t"
    ).item()
    np.testing.assert_array_equal(burned.bands[0].to_numpy(), np.ones((64, 64)))


@pytest.mark.parametrize("corner", [(0, 64), (64, 0), (64, 64)])
def test_functions_leave_out_the_padding_of_edge_tiles(con, tmp_path, corner):
    """GDAL pads with copies of the edge, so the file is given a padding of
    255, which no function may see."""
    padded = np.full((3, 128, 128), 255, "uint8")
    pixels = random_pixels("uint8", (3, 100, 90))
    padded[:, :100, :90] = pixels
    y, x = corner
    pixels = pixels[:, y : y + TILE, x : x + TILE]
    _, height, width = pixels.shape
    for interleave in ["band", "pixel"]:
        path = tmp_path / f"{interleave}.tif"
        write_tiff(path, padded, interleave=interleave)
        data = path.read_bytes()
        # Crop the image: the values of ImageWidth and ImageLength.
        for tag, size in [(256, 90), (257, 100)]:
            entry = struct.pack("<HHIH", tag, 3, 1, 128)
            assert data.count(entry) == 1
            data = data.replace(entry, struct.pack("<HHIH", tag, 3, 1, size))
        path.write_bytes(data)
        con.read(path, options={"tile": True}).to_view(interleave, overwrite=True)

    def query(expr, interleave="band"):
        return con.sql(
            f"SELECT {expr} FROM {interleave} WHERE RS_UpperLeftX(raster) = "
            f"{1000 + 2 * x} AND RS_UpperLeftY(raster) = {9000 - 3 * y}"
        ).item()

    for interleave in ["band", "pixel"]:
        metadata = query("RS_Metadata(raster)", interleave)
        assert (metadata["gridWidth"], metadata["gridHeight"]) == (width, height)
        area = query("ST_Area(RS_ConvexHull(raster))", interleave)
        assert area == width * 2 * height * 3
        tiff = query("RS_AsGeoTiff(RS_EnsureLoaded(raster))", interleave)
        with rasterio.MemoryFile(tiff) as file:
            with file.open() as src:
                np.testing.assert_array_equal(src.read(), pixels)
        polygons = query("RS_Polygonize(RS_EnsureLoaded(raster), 1)", interleave)
        assert {polygon["value"] for polygon in polygons} == set(pixels[0].flat)

    assert query("RS_SummaryStats(raster, 'count', 2)") == width * height
    assert query("RS_SummaryStats(raster, 'max', 2)") == pixels[1].max()
    assert query(f"RS_Value(raster, {width}, {height}, 3)") == pixels[2, -1, -1]
    assert query(f"RS_Value(raster, {width + 1}, 1, 3)") is None

    # These need contiguous pixels, which a cropped tile's are not, except in
    # a `[y, x]` band that is cropped only at the bottom.
    contiguous = [
        ("RS_DimToBand(raster, 'band')", "pixel"),
        ("RS_Slice(raster, 'band', 0)", "pixel"),
    ]
    if width < TILE:
        contiguous.append(("RS_BandToDim(raster, 'band')", "band"))
    for expr, interleave in contiguous:
        with pytest.raises(sedonadb._lib.SedonaError, match="contiguous"):
            query(expr, interleave)


def test_files_of_different_layouts_in_one_read(con, tmp_path):
    pixels = random_pixels("uint8", (3, 128, 128))
    write_tiff(tmp_path / "a.tif", pixels, compress="deflate", interleave="pixel")
    write_tiff(tmp_path / "b.tif", pixels, compress="deflate", interleave="band")
    write_tiff(tmp_path / "c.tif", pixels, compress="zstd", interleave="band")
    write_tiff(tmp_path / "d.tif", pixels, tiled=False, interleave="pixel")
    con.read(tmp_path, format="tif", options={"tile": True}).to_view(
        "mixed", overwrite=True
    )
    layouts = con.sql(
        "SELECT RS_NumBands(raster) AS bands, RS_DimSize(raster, 'band', 1) AS samples, "
        "count(*) AS tiles FROM mixed GROUP BY 1, 2 ORDER BY 1"
    ).to_pandas()
    assert layouts["bands"].tolist() == [1, 3]
    assert layouts["samples"].fillna(0).tolist() == [3, 0]
    assert layouts["tiles"].tolist() == [4 + 2, 4 + 4]

    # CASE runs RS_DimToBand only on the tiles that have the dimension.
    total = (
        "CASE WHEN RS_DimSize(raster, 'band', 1) IS NULL "
        "THEN RS_SummaryStats(raster, 'sum', 3) "
        "ELSE RS_SummaryStats(RS_DimToBand(raster, 'band'), 'sum', 3) END"
    )
    actual = con.sql(f"SELECT sum({total}) FROM mixed WHERE {total} >= 0").item()
    assert actual == 4 * pixels[2].sum(dtype="int64")
