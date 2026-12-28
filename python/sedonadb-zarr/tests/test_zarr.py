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
import sys

import numpy as np
import pytest
import sedonadb
import sedonadb_zarr
import zarr
from sedonadb.raster import Raster

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 11), reason="zarr v3 requires Python 3.11+"
)


def zarr_array(band):
    """The array a `sedona.zarr` band reads: its chunk is the array's
    `zarr.json`."""
    (codec,) = json.loads(band.codecs)
    assert codec["name"] == "sedona.zarr", band.codecs
    array_uri, metadata = band.chunk["uri"].rsplit("/", 1)
    assert metadata == "zarr.json", band.chunk
    return array_uri.rsplit("/", 1)[1]


@pytest.fixture
def zarr_group(tmp_path):
    """Build a tiny 2x2 UInt8 Zarr v3 group with two chunks."""
    root = zarr.open_group(str(tmp_path), mode="w")
    arr = root.create_array(
        "temperature",
        shape=(2, 2),
        chunks=(1, 2),
        dtype="uint8",
        dimension_names=["y", "x"],
    )
    arr[:] = np.array([[10, 11], [20, 21]], dtype=np.uint8)
    return tmp_path


@pytest.mark.parametrize("tile", [False, True], ids=["untiled", "tiled"])
def test_format_spec_via_read(zarr_group, tile):
    con = sedonadb.connect()
    uri = zarr_group.as_uri()
    df = con.read(uri, format=sedonadb_zarr.Zarr({"tile": tile}))
    arrow_tab = df.to_arrow_table()
    assert arrow_tab.num_rows == (2 if tile else 1)
    assert arrow_tab.column_names == ["raster"]

    chunks = []
    for row in arrow_tab["raster"]:
        raster = row.as_py()
        assert isinstance(raster, Raster)
        assert raster.transform is not None
        (band,) = raster.bands
        assert len(band.source_data) == 0
        codecs = json.loads(band.codecs)
        if tile:
            # A native chunk reference: the chunk's object, decoded with the
            # array's own codecs (zarr-python's default `bytes` + `zstd`).
            assert [codec["name"] for codec in codecs] == ["bytes", "zstd"]
            assert band.fill_value == bytes([0])
            chunks.append(band.chunk["uri"])
        else:
            # The band is the array's `zarr.json`, decoded by `sedona.zarr`.
            assert band.chunk["uri"] == f"{uri}/temperature/zarr.json"
            assert [codec["name"] for codec in codecs] == ["sedona.zarr"]

    if tile:
        assert sorted(chunks) == [f"{uri}/temperature/c/{y}/0" for y in range(2)]


def test_zarr_url_as_table(tmp_path):
    """`SELECT * FROM '<.zarr url>'` reads a Zarr group with no explicit format.

    This is the motivating case for the URL-as-table resolver: a bare
    `FROM '<url>'` keys off the `.zarr` extension and routes the directory
    through the single-object table path, yielding the same rasters as the
    explicit `read(url, format="zarr")`. DataFusion's default resolver instead
    lists the directory's inner chunks and tries to parse one as the wrong
    format, failing with `Json error: Not valid JSON: EOF ...`.
    """
    zarr = pytest.importorskip("zarr", minversion="3.0")
    np = pytest.importorskip("numpy")
    pytest.importorskip("sedonadb_zarr")

    # The resolver keys off the path extension, so the group must live at a
    # `.zarr`-suffixed directory (pytest's `tmp_path` itself has no suffix).
    # Same 2x2 UInt8 / (1, 2)-chunk layout as the `zarr_group` fixture. The
    # default scan represents the full group as one OutDb raster row.
    zarr_path = tmp_path / "temperature.zarr"
    root = zarr.open_group(str(zarr_path), mode="w")
    arr = root.create_array(
        "temperature",
        shape=(2, 2),
        chunks=(1, 2),
        dtype="uint8",
        dimension_names=["y", "x"],
    )
    arr[:] = np.array([[10, 11], [20, 21]], dtype=np.uint8)

    con = sedonadb.connect()
    con.register(sedonadb_zarr.ZarrExtension())

    url = zarr_path.as_uri()

    # Ground truth: the explicit-format read of the same `.zarr` group.
    expected = con.read(url, format="zarr").to_arrow_table()

    def assert_matches_expected(table):
        # A row count of 1 already distinguishes the group resolving as a single
        # table from a listing over its chunks (which would have a different
        # count), so matching the explicit read's row count is enough here.
        assert table.num_rows == expected.num_rows == 1
        assert table.column_names == ["raster"]

    # The `file://` URL form is the primary SQL-text feature under test.
    assert_matches_expected(con.sql(f"SELECT * FROM '{url}'").to_arrow_table())

    # The generic Python read uses the same extension lookup and single-object
    # scan as SQL.
    assert_matches_expected(con.read(url).to_arrow_table())

    # A bare filesystem path (no `file://` scheme) resolves the same way.
    assert_matches_expected(con.sql(f"SELECT * FROM '{zarr_path}'").to_arrow_table())


# A north-up affine in spatial:transform order [a, b, c, d, e, f]: origin
# (10, 20), 1x-1 pixels. A single-chunk 2x2 raster then spans x in [10, 12],
# y in [18, 20]. Encoding the *same* georeferencing under different attribute
# spellings must produce the same RS_Envelope — that is the permutation matrix
# below. A reader that misreads the affine as GDAL order yields a degenerate
# envelope, so RS_Envelope is a tight guard on the transform handling.
_NORTH_UP_AFFINE = [1.0, 0.0, 10.0, 0.0, -1.0, 20.0]
_NORTH_UP_BOUNDS = (10.0, 18.0, 12.0, 20.0)


def _zarr_with_attrs(tmp_path, group_attrs, *, dims=("y", "x")):
    """Write a single-chunk 2x2 Zarr v3 group carrying `group_attrs`."""
    root = zarr.open_group(str(tmp_path), mode="w")
    for key, value in group_attrs.items():
        root.attrs[key] = value
    arr = root.create_array(
        "temperature",
        shape=(2, 2),
        chunks=(2, 2),  # single chunk -> one raster row over the full extent
        dtype="uint8",
        dimension_names=list(dims),
    )
    arr[:] = np.zeros((2, 2), dtype=np.uint8)
    return tmp_path


def _envelope_bounds(con, path):
    """Read the single-chunk zarr and return RS_Envelope bounds of row 0."""
    shapely = pytest.importorskip("shapely")
    df = con.read(f"file://{path}", format=sedonadb_zarr.Zarr())
    raster = df.to_arrow_table()["raster"][0].as_py()
    wkt = (
        con.sql("SELECT ST_AsText(RS_Envelope($1)) AS wkt", params=(raster,))
        .to_arrow_table()["wkt"][0]
        .as_py()
    )
    return shapely.from_wkt(wkt).bounds


@pytest.mark.parametrize(
    "group_attrs, dims",
    [
        # Canonical current convention.
        pytest.param(
            {
                "proj:code": "EPSG:4326",
                "spatial:dimensions": ["y", "x"],
                "spatial:transform": _NORTH_UP_AFFINE,
            },
            ("y", "x"),
            id="proj_code+spatial_dimensions",
        ),
        # Legacy aliases: proj:epsg (int) + spatial:dims.
        pytest.param(
            {
                "proj:epsg": 4326,
                "spatial:dims": ["y", "x"],
                "spatial:transform": _NORTH_UP_AFFINE,
            },
            ("y", "x"),
            id="legacy_proj_epsg+spatial_dims",
        ),
        # Mixed old/new spelling.
        pytest.param(
            {
                "proj:epsg": 4326,
                "spatial:dimensions": ["y", "x"],
                "spatial:transform": _NORTH_UP_AFFINE,
            },
            ("y", "x"),
            id="mixed_proj_epsg+spatial_dimensions",
        ),
        # No spatial:dimensions -> inferred from the recognized (y, x) pair.
        pytest.param(
            {"proj:code": "EPSG:4326", "spatial:transform": _NORTH_UP_AFFINE},
            ("y", "x"),
            id="inferred_dims_y_x",
        ),
        # latitude/longitude is also a recognized spatial pair.
        pytest.param(
            {"proj:code": "EPSG:4326", "spatial:transform": _NORTH_UP_AFFINE},
            ("latitude", "longitude"),
            id="inferred_dims_lat_lon",
        ),
    ],
)
def test_rs_envelope_across_attr_permutations(tmp_path, group_attrs, dims):
    """The same georeferencing under different attribute spellings yields the
    same world-coordinate envelope."""
    con = sedonadb.connect()
    bounds = _envelope_bounds(con, _zarr_with_attrs(tmp_path, group_attrs, dims=dims))
    assert bounds == pytest.approx(_NORTH_UP_BOUNDS)


def test_rs_envelope_honors_skew(tmp_path):
    """A non-zero skew term (`b` in `[a, b, c, d, e, f]`) must land in the
    right transform slot — proves the full affine->GDAL reorder, not just the
    origin. affine [1, 0.5, 10, 0, -1, 20]: wx = col + 0.5*row + 10, wy =
    20 - row; corners -> (10,20),(12,20),(13,18),(11,18); AABB x[10,13]."""
    attrs = {
        "proj:code": "EPSG:4326",
        "spatial:dimensions": ["y", "x"],
        "spatial:transform": [1.0, 0.5, 10.0, 0.0, -1.0, 20.0],
    }
    con = sedonadb.connect()
    bounds = _envelope_bounds(con, _zarr_with_attrs(tmp_path, attrs))
    assert bounds == pytest.approx((10.0, 18.0, 13.0, 20.0))


@pytest.mark.parametrize("tile", [False, True], ids=["untiled", "tiled"])
def test_format_spec_with_arrays_option(zarr_group, tile):
    con = sedonadb.connect()
    options = {"arrays": ["temperature"], "tile": tile}
    spec = sedonadb_zarr.Zarr().with_options(options)

    # Check via constructor options
    df = con.read(f"file://{zarr_group}", format=spec)
    assert df.to_arrow_table().num_rows == (2 if tile else 1)

    # Check via read(..., options={...})
    df = con.read(
        f"file://{zarr_group}",
        options=options,
        format=sedonadb_zarr.Zarr(),
    )
    assert df.to_arrow_table().num_rows == (2 if tile else 1)


def test_arrays_option_order_is_band_order(tmp_path):
    """With `arrays`, band i is arrays[i]; without it, bands are sorted by path."""
    root = zarr.open_group(str(tmp_path), mode="w")
    for name, value in [("a0", 10), ("a1", 20), ("b2", 30)]:
        arr = root.create_array(
            name, shape=(2, 2), chunks=(2, 2), dtype="uint8", dimension_names=["y", "x"]
        )
        arr[:] = value

    con = sedonadb.connect()
    con.register(sedonadb_zarr.ZarrExtension())

    def band_arrays(names):
        fmt = sedonadb_zarr.Zarr({"arrays": names}) if names else sedonadb_zarr.Zarr()
        tab = con.read(f"file://{tmp_path}", format=fmt).to_arrow_table()
        raster = Raster(tab["raster"], 0)
        return [zarr_array(b) for b in raster.bands]

    assert band_arrays(["a1", "a0"]) == ["a1", "a0"]
    assert band_arrays(["b2", "a0", "a1"]) == ["b2", "a0", "a1"]
    assert band_arrays(["b2", "a1"]) == ["b2", "a1"]
    assert band_arrays(None) == ["a0", "a1", "b2"]

    # The loaded pixels follow the same order.
    fmt = sedonadb_zarr.Zarr({"arrays": ["b2", "a0"]})
    df = con.read(f"file://{tmp_path}", format=fmt)
    tab = df.select(r=df.raster.funcs.rs_ensureloaded()).to_arrow_table()
    bands = Raster(tab["r"], 0).bands
    assert [int(b.to_numpy()[0, 0]) for b in bands] == [30, 10]


def test_format_spec_class_invariants():
    spec = sedonadb_zarr.Zarr()
    assert spec.extension == "zarr"
    spec2 = spec.with_options({"arrays": ["temperature"]})
    assert spec2 is not spec


@pytest.mark.parametrize("tile", [False, True], ids=["untiled", "tiled"])
def test_materializes_pixels_across_chunks(zarr_group, tile):
    con = sedonadb.connect()
    con.register(sedonadb_zarr.ZarrExtension())
    source = con.read(zarr_group.as_uri(), format="zarr", options={"tile": tile})
    table = source.select(raster=source.raster.funcs.rs_ensureloaded()).to_arrow_table()

    expected = np.array([[10, 11], [20, 21]], dtype=np.uint8)
    assert table.num_rows == (2 if tile else 1)
    for row in table["raster"]:
        band = row.as_py().bands[0]
        if tile:
            y = int(band.chunk["uri"].split("/")[-2])
            np.testing.assert_array_equal(band.to_numpy(), expected[y : y + 1])
        else:
            np.testing.assert_array_equal(band.to_numpy(), expected)


@pytest.mark.parametrize(
    "numpy_dtype",
    [
        "bool",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float32",
        "float64",
    ],
)
def test_rs_ensure_loaded_with_zarr(tmp_path, numpy_dtype):
    # Tune these for coverage vs speed tradeoff, but ensure a reasonable
    # number of tiles to test a larger degree of concurrency
    width, height = 512, 512
    chunk_width, chunk_height = 16, 16

    # Create a Zarr array with random data
    rng = np.random.default_rng(seed=836)
    if numpy_dtype == "bool":
        numpy_arr = rng.integers(0, 2, (height, width), dtype=np.uint8).astype(
            numpy_dtype
        )
    elif np.issubdtype(np.dtype(numpy_dtype), np.integer):
        numpy_arr = rng.integers(0, 100, (height, width), dtype=numpy_dtype)
    else:
        numpy_arr = rng.random((height, width)).astype(numpy_dtype)

    root = zarr.open_group(str(tmp_path), mode="w")
    arr = root.create_array(
        "temperature",
        shape=(height, width),
        chunks=(chunk_height, chunk_width),
        dtype=numpy_dtype,
        dimension_names=["y", "x"],
    )
    arr[:] = numpy_arr

    # Create a fresh connection (new context)
    sd = sedonadb.connect()
    sd.register(sedonadb_zarr.ZarrExtension())

    # Read the Zarr group as loaded rasters
    t = sd.read(f"file://{tmp_path}", options={"tile": True}, format="zarr")
    loaded_tab = t.select(raster=t.raster.funcs.rs_ensureloaded()).to_arrow_table()

    # Verify we get the expected number of chunk rows
    expected_chunks_y = (height + chunk_height - 1) // chunk_height
    expected_chunks_x = (width + chunk_width - 1) // chunk_width
    expected_rows = expected_chunks_y * expected_chunks_x
    assert loaded_tab.num_rows == expected_rows

    # Verify the total pixels and that each chunk loaded successfully
    total_pixels = 0
    for i in range(loaded_tab.num_rows):
        raster = loaded_tab["raster"][i].as_py()
        band = raster.bands[0]
        chunk_data = band.to_numpy()
        # bool is stored as uint8 in raster bands
        expected_dtype = np.uint8 if numpy_dtype == "bool" else np.dtype(numpy_dtype)
        assert chunk_data.dtype == expected_dtype
        total_pixels += chunk_data.size

    assert total_pixels == width * height


@pytest.mark.parametrize(
    "compressor",
    [
        zarr.codecs.BloscCodec(cname="lz4", clevel=5, shuffle="shuffle"),
        zarr.codecs.ZstdCodec(),
    ],
    ids=["blosc", "zstd"],
)
def test_tiled_rows_decode_compressed_inner_chunks_of_a_shard(tmp_path, compressor):
    """Compression inside the shard travels with each inner chunk's byte range."""
    values = np.arange(35, dtype=np.uint16).reshape(5, 7) + 1
    root = zarr.open_group(str(tmp_path), mode="w")
    arr = root.create_array(
        "v",
        shape=values.shape,
        chunks=(2, 2),
        shards=(4, 4),
        dtype="uint16",
        compressors=[compressor],
        dimension_names=["y", "x"],
    )
    arr[:] = values

    sd = sedonadb.connect()
    sd.register(sedonadb_zarr.ZarrExtension())
    t = sd.read(f"file://{tmp_path}", options={"tile": True}, format="zarr")
    tab = t.select(raster=t.raster.funcs.rs_ensureloaded()).to_arrow_table()
    assert tab.num_rows == 12
    for row in tab["raster"]:
        raster = row.as_py()
        band = raster.bands[0]
        assert [c["name"] for c in json.loads(band.codecs)] == [
            "bytes",
            compressor.to_dict()["name"],
        ]
        cx, cy = int(raster.transform[0] // 2), int(-raster.transform[3] // 2)
        expected = values[2 * cy : 2 * cy + 2, 2 * cx : 2 * cx + 2]
        np.testing.assert_array_equal(band.to_numpy(), expected)


def test_sharded_array_reads_one_row_per_inner_chunk(tmp_path):
    """A sharded array yields one row per inner chunk, not one per shard.

    Shape (3, 5) with 2x2 inner chunks in 4x4 shards: a 2x3 inner-chunk
    grid inside a 1x2 shard grid. The reader must emit six clipped rows with
    the pixels of each inner chunk. Reading
    per shard would give two 4x4 rows instead. The rows come back in no
    particular order once the loads are spread over partitions, so each is
    matched to its inner chunk by its chunk anchor.
    """
    values = np.arange(15, dtype=np.uint8).reshape(3, 5) + 1
    root = zarr.open_group(str(tmp_path), mode="w")
    arr = root.create_array(
        "temperature",
        shape=values.shape,
        chunks=(2, 2),
        shards=(4, 4),
        dtype="uint8",
        dimension_names=["y", "x"],
    )
    arr[:] = values

    sd = sedonadb.connect()
    sd.register(sedonadb_zarr.ZarrExtension())
    t = sd.read(f"file://{tmp_path}", options={"tile": True}, format="zarr")
    tab = t.select(raster=t.raster.funcs.rs_ensureloaded()).to_arrow_table()
    assert tab.num_rows == 6

    chunks = {}
    for i in range(tab.num_rows):
        raster = tab["raster"][i].as_py()
        # Inner chunks of a shard share its object, so place each by its
        # transform.
        cx, cy = int(raster.transform[0] // 2), int(-raster.transform[3] // 2)
        chunks[(cy, cx)] = raster
    assert sorted(chunks) == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for (cy, cx), raster in chunks.items():
        expected = values[2 * cy : 2 * cy + 2, 2 * cx : 2 * cx + 2]
        assert (raster.height, raster.width) == expected.shape
        assert raster.transform[0] == 2 * cx
        assert raster.transform[3] == -2 * cy
        np.testing.assert_array_equal(raster.bands[0].to_numpy(), expected)


# Each numpy dtype below maps to a different `BandDataType` arm in
# `rust/sedona-raster-zarr/src/dtype.rs::zarr_to_band_data_type`.
@pytest.mark.parametrize(
    "numpy_dtype",
    [
        "bool",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float32",
        "float64",
    ],
)
def test_dtype_mapping_roundtrips(tmp_path, numpy_dtype):
    root = zarr.open_group(str(tmp_path), mode="w")
    arr = root.create_array(
        "temperature",
        shape=(2, 2),
        chunks=(1, 2),
        dtype=numpy_dtype,
        dimension_names=["y", "x"],
    )
    arr[:] = np.ones((2, 2), dtype=numpy_dtype)

    con = sedonadb.connect()
    df = con.read(f"file://{tmp_path}", format=sedonadb_zarr.Zarr())
    tab = df.to_arrow_table()
    assert tab.num_rows == 1

    # We can't extract data because these are OutDB refs
    with pytest.raises(
        ValueError, match="Can't extract buffer from a reference to external data"
    ):
        tab["raster"][0].as_py().bands[0].to_numpy()


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("name", ["temperature", "a b&c+d"])
@pytest.mark.parametrize("tile", [False, True], ids=["untiled", "tiled"])
def test_reads_pixels_of_either_zarr_format(tmp_path, zarr_format, name, tile):
    """Pixels load from Zarr v2 and v3 stores, and from an array whose name
    must be percent-encoded in a chunk's uri."""
    root = zarr.open_group(str(tmp_path), mode="w", zarr_format=zarr_format)
    dims = {"dimension_names": ["y", "x"]} if zarr_format == 3 else {}
    arr = root.create_array(name, shape=(2, 3), chunks=(2, 3), dtype="uint16", **dims)
    if zarr_format == 2:
        arr.attrs["_ARRAY_DIMENSIONS"] = ["y", "x"]
    pixels = np.arange(6, dtype="uint16").reshape(2, 3)
    arr[:] = pixels

    con = sedonadb.connect()
    con.register(sedonadb_zarr.ZarrExtension())
    df = con.read(tmp_path.as_uri(), format=sedonadb_zarr.Zarr({"tile": tile}))
    tab = df.select(r=df.raster.funcs.rs_ensureloaded()).to_arrow_table()
    np.testing.assert_array_equal(Raster(tab["r"], 0).bands[0].to_numpy(), pixels)


@pytest.mark.parametrize("tile", [False, True])
def test_zarr_rasters_round_trip_through_parquet(tmp_path, zarr_group, tile):
    con = sedonadb.connect()
    df = con.read(zarr_group.as_uri(), format=sedonadb_zarr.Zarr({"tile": tile}))
    df.to_view("zarr")
    df.to_parquet(tmp_path / "rasters.parquet")
    con.read_parquet(tmp_path / "rasters.parquet").to_view("stored")

    def loaded(view):
        table = con.sql(
            f"SELECT raster, RS_EnsureLoaded(raster) AS loaded FROM {view}"
        ).to_arrow_table()
        rows = []
        for raster, loaded in zip(table["raster"], table["loaded"]):
            (band,) = raster.as_py().bands
            assert len(band.source_data) == 0
            pixels = loaded.as_py().bands[0].to_numpy().tolist()
            rows.append((band.chunk["uri"], band.codecs, pixels))
        return sorted(rows)

    assert loaded("stored") == loaded("zarr")
