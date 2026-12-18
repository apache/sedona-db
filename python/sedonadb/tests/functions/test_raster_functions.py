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

import math

import numpy as np
import pandas as pd
import pytest
import sedonadb
from shapely import wkt

from sedonadb.testing import SedonaDB
from sedonadb.raster import Raster


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("RS_NumBands(RS_Example())", 3),
        ("RS_Width(RS_Example())", 64),
        ("RS_Height(RS_Example())", 32),
        ("RS_BandPixelType(RS_Example(), 1)", "UNSIGNED_8BITS"),
        ("RS_BandNoDataValue(RS_Example(), 1)", 127.0),
        ("RS_ScaleX(RS_Example())", 2.0),
        ("RS_ScaleY(RS_Example())", 2.0),
        ("RS_SkewX(RS_Example())", 1.0),
        ("RS_SkewY(RS_Example())", 1.0),
        ("RS_UpperLeftX(RS_Example())", 43.08),
        ("RS_UpperLeftY(RS_Example())", 79.07),
    ],
)
def test_rs_function(expr, expected):
    eng = SedonaDB()
    eng.assert_query_result(f"SELECT {expr}", expected)


# EPSG:3857 as WKT (carries an embedded EPSG authority) and a bespoke Lambert
# Conformal Conic WKT with no authority code anywhere.
WKT_3857 = (
    'PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
    'AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
    'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
    'AUTHORITY["EPSG","4326"]],PROJECTION["Mercator_1SP"],'
    'PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],'
    'PARAMETER["false_easting",0],PARAMETER["false_northing",0],'
    'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","3857"]]'
)
WKT_LCC_NO_AUTHORITY = (
    'PROJCS["Custom LCC",GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563]]],'
    'PROJECTION["Lambert_Conformal_Conic_2SP"],'
    'PARAMETER["standard_parallel_1",33],PARAMETER["standard_parallel_2",45],'
    'PARAMETER["latitude_of_origin",39],PARAMETER["central_meridian",-96],'
    'UNIT["metre",1]]'
)


# WKT1/WKT2 CRS strings round-trip through RS_SetCRS/RS_CRS unchanged, whether or
# not they carry an embedded authority.
@pytest.mark.parametrize("wkt", [WKT_3857, WKT_LCC_NO_AUTHORITY])
def test_rs_setcrs_wkt_roundtrips(wkt):
    eng = SedonaDB()
    eng.assert_query_result(f"SELECT RS_CRS(RS_SetCRS(RS_Example(), '{wkt}'))", wkt)


def test_rs_srid_from_wkt():
    """A WKT carrying an EPSG authority resolves to that SRID."""
    eng = SedonaDB()
    eng.assert_query_result(
        f"SELECT RS_SRID(RS_SetCRS(RS_Example(), '{WKT_3857}'))", 3857
    )


def test_rs_srid_from_authorityless_wkt_is_zero(con):
    """A WKT with no authority code anywhere is a valid, usable CRS but has no
    integer SRID, so RS_SRID yields 0 (the same value as a missing CRS) rather
    than erroring. RS_CRS still carries the full definition."""
    result = con.sql(
        f"SELECT RS_SRID(RS_SetCRS(RS_Example(), '{WKT_LCC_NO_AUTHORITY}')) AS srid"
    ).to_arrow_table()
    assert result["srid"][0].as_py() == 0


def test_rs_ensureloaded(con, sedona_testing):
    path = sedona_testing / "data/raster/sentinel2.tif"
    t = con.sql("SELECT RS_FromPath($1) AS raster", params=(str(path),))
    tab = t.select(raster=t.raster.funcs.rs_ensureloaded()).to_arrow_table()
    r = tab["raster"][0].as_py()
    assert r.height == 512
    assert r.width == 512

    assert len(r.bands) == 1
    b = r.bands[0]
    assert b.shape == (512, 512)
    arr = b.to_numpy()
    assert arr.shape == (512, 512)
    assert arr.dtype == "uint16"
    assert arr[0, 0] == 2324


def test_rs_ensureloaded_many_files_in_one_batch(con, sedona_testing):
    """A batch of OutDb rasters from many different files is read file by
    file in parallel; every row must still get its own file's pixels.

    Each fixture's mean is computed alone, then all of them are loaded
    together, repeated and interleaved, in one batch and compared row by row.
    """
    names = ["test1.tiff", "test2.tif", "test3.tif", "test4.tiff", "test5.tiff"]
    paths = [str(sedona_testing / "data/raster" / name) for name in names]

    def mean_of(path):
        return (
            con.sql(
                "SELECT RS_SummaryStats(RS_FromPath($1), 'mean', 1) AS m",
                params=(path,),
            )
            .to_arrow_table()["m"][0]
            .as_py()
        )

    expected = {path: mean_of(path) for path in paths}
    assert len(set(expected.values())) > 1, "fixtures should be distinguishable"

    rows = [paths[(i * 3) % len(paths)] for i in range(40)]
    df = pd.DataFrame({"i": range(len(rows)), "path": rows})
    con.create_data_frame(df).to_view("ensureloaded_many_files", overwrite=True)
    result = (
        con.sql(
            """
            SELECT i, path, RS_SummaryStats(RS_FromPath(path), 'mean', 1) AS m
            FROM ensureloaded_many_files ORDER BY i
            """
        )
        .to_arrow_table()
        .to_pylist()
    )
    assert len(result) == len(rows)
    for row in result:
        assert row["m"] == expected[row["path"]], row


# Point sampling. RS_Example fills band `b` with the constant value `b`, except
# the top-left pixel which is set to the nodata value (127). (74.58, 110.57) is
# the centroid of pixel (10, 10) (0-based) in the raster's OGC:CRS84 space; the
# point and raster share a CRS so no reprojection happens. A point far outside
# the footprint yields NULL. RS_Example is multiband, so the band is given
# explicitly. (The `needs_pixels` -> RS_EnsureLoaded planner path is covered
# against a real OutDb raster by `test_rs_ensureloaded`.)
@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (
            "RS_Value(RS_Example(), ST_Point(74.58, 110.57, 'OGC:CRS84'), 1)",
            1.0,
        ),
        (
            "RS_Value(RS_Example(), ST_Point(74.58, 110.57, 'OGC:CRS84'), 2)",
            2.0,
        ),
        (
            "RS_Value(RS_Example(), ST_Point(74.58, 110.57, 'OGC:CRS84'), 3)",
            3.0,
        ),
        ("RS_Value(RS_Example(), ST_Point(0.0, 0.0, 'OGC:CRS84'), 1)", None),
        # POINT EMPTY has no location to sample -> NULL (not an error).
        (
            "RS_Value(RS_Example(), ST_GeomFromText('POINT EMPTY', 'OGC:CRS84'), 1)",
            None,
        ),
    ],
)
def test_rs_value_point(expr, expected):
    SedonaDB().assert_query_result(f"SELECT {expr}", expected)


def test_rs_value_default_band_requires_single_band(con):
    # RS_Example has 3 bands, so omitting the band is ambiguous and errors.
    with pytest.raises(Exception, match="specify which band"):
        con.sql(
            "SELECT RS_Value(RS_Example(), ST_Point(74.58, 110.57, 'OGC:CRS84'))"
        ).to_arrow_table()


# RS_WorldToRasterCoord and its X/Y variants map a world coordinate into the
# raster's pixel space. The two argument forms — a pair of ordinates, or a
# single point geometry — are the same mapping, so both are exercised against
# the same expectation. Pixel coordinates are 1-based, as in PostGIS
# ST_WorldToRasterCoord. RS_Example is skewed (scale 2, skew 1), and (10, 20)
# maps outside the grid: the mapping extrapolates rather than clamping.
@pytest.mark.parametrize(
    "coord",
    [
        pytest.param("10.0, 20.0", id="ordinates"),
        pytest.param("ST_Point(10.0, 20.0)", id="point"),
    ],
)
@pytest.mark.parametrize(
    ("fn", "expected"),
    [
        ("RS_WorldToRasterCoordX", -1),
        ("RS_WorldToRasterCoordY", -27),
        ("RS_WorldToRasterCoord", "POINT (-1 -27)"),
    ],
)
def test_rs_worldtorastercoord(fn, expected, coord):
    SedonaDB().assert_query_result(f"SELECT {fn}(RS_Example(), {coord})", expected)


def test_rs_worldtorastercoord_empty_point_is_null():
    # POINT EMPTY has no location to map, so it yields NULL rather than an
    # error — matching how the two-ordinate form treats a null ordinate.
    SedonaDB().assert_query_result(
        "SELECT RS_WorldToRasterCoordX(RS_Example(), ST_GeomFromText('POINT EMPTY'))",
        None,
    )


def test_rs_value_matches_rasterio(con):
    """Cross-check RS_Value against rasterio on a random raster.

    Builds an in-memory raster from a random numpy array with a known
    geotransform and no CRS (so neither engine reprojects), then samples a dense
    set of points and asserts RS_Value returns exactly what rasterio reads at the
    same world coordinates. Points cover every pixel center plus four off-center
    positions per pixel (toward the corners, kept inside the pixel to avoid floor
    ambiguity at exact boundaries) and a batch of random interior points.
    """

    pytest.importorskip("rasterio")
    from rasterio.io import MemoryFile
    from rasterio.transform import Affine

    rng = np.random.default_rng(42)
    height, width = 7, 5
    data = rng.random((height, width)) * 1000.0

    # Raster spans world bbox x[100, 110], y[479, 500] as 5 cols x 7 rows
    # (2-wide, 3-tall north-up pixels, no skew). Shared verbatim by both engines.
    xmin, ymin, xmax, ymax = 100.0, 479.0, 110.0, 500.0
    gdal_transform = (
        xmin,
        (xmax - xmin) / width,
        0.0,
        ymax,
        0.0,
        -(ymax - ymin) / height,
    )
    affine = Affine.from_gdal(*gdal_transform)

    # Sample points in pixel space (col_frac, row_frac).
    pixel_points = []
    for row in range(height):
        for col in range(width):
            for du, dv in [
                (0.5, 0.5),
                (0.25, 0.25),
                (0.75, 0.75),
                (0.25, 0.75),
                (0.75, 0.25),
            ]:
                pixel_points.append((col + du, row + dv))
    n_random = 150
    rand_cols = rng.integers(0, width, n_random)
    rand_rows = rng.integers(0, height, n_random)
    pixel_points.extend(
        zip(
            rand_cols + rng.uniform(0.1, 0.9, n_random),
            rand_rows + rng.uniform(0.1, 0.9, n_random),
        )
    )

    # Map pixel-space positions to world coordinates via the shared affine.
    xs, ys = zip(*(affine @ (u, v) for u, v in pixel_points))

    # rasterio reference: a real GDAL read of the same array (no CRS).
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="float64",
            transform=affine,
        ) as dst:
            dst.write(data, 1)
        with mem.open() as src:
            expected = [vals[0] for vals in src.sample(list(zip(xs, ys)))]

    # sedonadb: sample the same points via RS_Value over a scalar raster.
    raster = Raster.from_numpy(data, transform=gdal_transform)
    pts = con.create_data_frame(pd.DataFrame({"idx": range(len(xs)), "x": xs, "y": ys}))
    view = "test_rs_value_matches_rasterio_pts"
    pts.to_view(view)
    try:
        got = (
            con.sql(
                f"SELECT RS_Value($1, ST_Point(x, y)) AS v FROM {view} ORDER BY idx",
                params=(raster,),
            )
            .to_arrow_table()["v"]
            .to_pylist()
        )
    finally:
        con.drop_view(view)

    assert got == expected


def test_rs_geotransform():
    # RS_Example's geotransform is scaleX=2, skewX=1, skewY=1, scaleY=2 with
    # upper-left (43.08, 79.07). The expected struct follows Sedona Spark's
    # RS_GeoTransform decomposition: magnitudes sqrt(scaleX^2 + skewY^2) and
    # sqrt(scaleY^2 + skewX^2), thetaI = -acos(scaleX / magnitudeI) (negative
    # because skewY > 0), and thetaIJ positive because its sign test stays
    # under pi/2 for this south-up transform. The thetaIJ expression repeats
    # the implementation's operation order: sqrt(5)**2 is 5.000000000000001,
    # so this is acos(4 / that), not acos(0.8).
    eng = SedonaDB()
    magnitude = math.sqrt(5.0)
    eng.assert_query_result(
        "SELECT RS_GeoTransform(RS_Example())",
        [
            (
                {
                    "magnitudeI": magnitude,
                    "magnitudeJ": magnitude,
                    "thetaI": -math.acos(2.0 / magnitude),
                    "thetaIJ": math.acos(4.0 / (magnitude * magnitude)),
                    "offsetX": 43.08,
                    "offsetY": 79.07,
                },
            )
        ],
    )


@pytest.mark.parametrize(
    "georeference",
    [
        # The string form: scaleX, skewY, skewX, scaleY, upperLeftX, upperLeftY
        # — the same order RS_GeoReference emits, so the pair round-trips.
        pytest.param("'2 0 0 -3 100 200'", id="string"),
        # The numeric form takes the components directly, in a different order:
        # upperLeftX, upperLeftY, scaleX, scaleY, skewX, skewY.
        pytest.param("100, 200, 2, -3, 0, 0", id="numeric"),
    ],
)
def test_rs_setgeoreference_roundtrips_with_getter(georeference):
    # Both argument forms set the same transform, and RS_GeoReference reads it
    # back in world-file order.
    eng = SedonaDB()
    eng.assert_query_result(
        f"SELECT RS_GeoReference(RS_SetGeoReference(RS_Example(), {georeference}))",
        "2.0000000000\n0.0000000000\n0.0000000000\n-3.0000000000\n100.0000000000\n200.0000000000",
    )


def test_rs_setgeoreference_numeric_skew():
    # The numeric form carries skew into the right slots: the getter emits
    # scaleX, skewY, skewX, scaleY, upperLeftX, upperLeftY.
    eng = SedonaDB()
    eng.assert_query_result(
        "SELECT RS_GeoReference(RS_SetGeoReference(RS_Example(), 100, 200, 2, -3, 0.25, 0.5))",
        "2.0000000000\n0.5000000000\n0.2500000000\n-3.0000000000\n100.0000000000\n200.0000000000",
    )


def test_rs_setgeoreference_esri_shifts_to_corner():
    # ESRI upper-left is the pixel center; the stored (GDAL) upper-left is the
    # corner: 101 - 2*0.5 = 100 and 198.5 - (-3)*0.5 = 200.
    eng = SedonaDB()
    eng.assert_query_result(
        "SELECT RS_GeoReference(RS_SetGeoReference(RS_Example(), '2 0 0 -3 101 198.5', 'ESRI'))",
        "2.0000000000\n0.0000000000\n0.0000000000\n-3.0000000000\n100.0000000000\n200.0000000000",
    )


def test_rs_setgeoreference_esri_skewed_roundtrips():
    # The ESRI center shift maps through the full affine (scale and skew
    # halves), so a skewed georeference round-trips exactly through the
    # setter/getter pair in the ESRI convention.
    eng = SedonaDB()
    eng.assert_query_result(
        "SELECT RS_GeoReference(RS_SetGeoReference(RS_Example(), '2 0.5 0.25 -3 100 200', 'ESRI'), 'ESRI')",
        "2.0000000000\n0.5000000000\n0.2500000000\n-3.0000000000\n100.0000000000\n200.0000000000",
    )


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        # Three-arg form targets a specific band; read it back with the getter.
        ("RS_BandNoDataValue(RS_SetBandNoDataValue(RS_Example(), 1, 0), 1)", 0.0),
        ("RS_BandNoDataValue(RS_SetBandNoDataValue(RS_Example(), 2, 255), 2)", 255.0),
        # A null nodata value clears the addressed band's nodata (band 1 starts
        # at 127), so the getter then reads back null for that band.
        (
            "RS_BandNoDataValue(RS_SetBandNoDataValue(RS_Example(), 1, CAST(NULL AS DOUBLE)), 1)",
            None,
        ),
    ],
)
def test_rs_setbandnodatavalue(expr, expected):
    SedonaDB().assert_query_result(f"SELECT {expr}", expected)


@pytest.mark.parametrize("value", ["0", "CAST(NULL AS DOUBLE)"])
def test_rs_setbandnodatavalue_two_arg_requires_single_band(value):
    # The 2-arg form is ambiguous on a multiband raster (RS_Example has multiple
    # bands), so it errors rather than silently setting only band 1. A null value
    # clears the band's nodata rather than short-circuiting to a null raster, so
    # it hits the same ambiguity and errors too.
    with pytest.raises(Exception, match="specify which band"):
        SedonaDB().assert_query_result(
            f"SELECT RS_SetBandNoDataValue(RS_Example(), {value})", None
        )


# RS_Values samples one pixel per sub-point and returns a List<Double> in input
# order. Same raster facts as `test_rs_value_point`: band `b` is filled with `b`,
# (74.58, 110.57) is the centroid of pixel (10, 10), and (44.58, 80.57) is the
# centroid of the top-left pixel (0, 0), which is set to nodata. A point far
# outside the footprint yields a NULL element; the whole result is never NULL
# here because the geometry is non-null.
@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        # Two in-bounds points + one outside, on band 1.
        (
            "RS_Values(RS_Example(), ST_GeomFromText('MULTIPOINT (74.58 110.57, 74.58 110.57, 0 0)', 'OGC:CRS84'), 1)",
            [1.0, 1.0, None],
        ),
        # Explicit band selects the plane; nodata corner and outside are NULL.
        (
            "RS_Values(RS_Example(), ST_GeomFromText('MULTIPOINT (74.58 110.57, 44.58 80.57, 0 0)', 'OGC:CRS84'), 2)",
            [2.0, None, None],
        ),
        (
            "RS_Values(RS_Example(), ST_GeomFromText('MULTIPOINT (74.58 110.57)', 'OGC:CRS84'), 3)",
            [3.0],
        ),
        # A bare Point is accepted and yields a one-element list.
        (
            "RS_Values(RS_Example(), ST_Point(74.58, 110.57, 'OGC:CRS84'), 1)",
            [1.0],
        ),
        # An empty MultiPoint is an empty list (not NULL).
        (
            "RS_Values(RS_Example(), ST_GeomFromText('MULTIPOINT EMPTY', 'OGC:CRS84'), 1)",
            [],
        ),
    ],
)
def test_rs_values_multipoint(expr, expected):
    SedonaDB().assert_query_result(f"SELECT {expr}", [(expected,)])


def test_rs_values_default_band_requires_single_band(con):
    # RS_Example has 3 bands, so omitting the band is ambiguous and errors.
    with pytest.raises(Exception, match="specify which band"):
        con.sql(
            "SELECT RS_Values(RS_Example(), ST_GeomFromText('MULTIPOINT (74.58 110.57)', 'OGC:CRS84'))"
        ).to_arrow_table()


def test_rs_values_ensureloaded_outdb(con, sedona_testing):
    """RS_Values over an OutDb raster exercises the needs_pixels ->
    RS_EnsureLoaded planner path end to end: the raster from RS_FromPath carries
    no pixels, so the planner must materialise it before the kernel samples.

    sentinel2.tif's top-left pixel holds 2324 (see test_rs_ensureloaded); its
    world center is derived from the raster's own georeference so the test does
    not hard-code the file's geotransform.
    """
    path = sedona_testing / "data/raster/sentinel2.tif"
    t = con.sql("SELECT RS_FromPath($1) AS raster", params=(str(path),))
    view = "test_rs_values_ensureloaded_outdb_raster"
    t.to_view(view)
    try:
        # `.to_pylist()` converts the whole (one-row) table in one pass;
        # indexing a column with `[0]` first would force a chunk-combining
        # copy in pyarrow.
        meta = (
            con.sql(
                f"SELECT RS_GeoReference(raster) AS georef, RS_SRID(raster) AS srid FROM {view}"
            )
            .to_arrow_table()
            .to_pylist()[0]
        )
        georef = [float(v) for v in meta["georef"].split()]
        scale_x, skew_y, skew_x, scale_y, ul_x, ul_y = georef
        srid = meta["srid"]
        # World center of pixel (0, 0): upper-left corner + half a pixel step.
        cx = ul_x + 0.5 * scale_x + 0.5 * skew_x
        cy = ul_y + 0.5 * skew_y + 0.5 * scale_y

        values = (
            con.sql(
                f"""
            SELECT RS_Values(
                raster,
                ST_GeomFromText('MULTIPOINT ({cx} {cy})', 'EPSG:{srid}'),
                1
            ) AS v FROM {view}
            """
            )
            .to_arrow_table()["v"]
            .to_pylist()
        )
        assert values == [[2324.0]]
    finally:
        con.drop_view(view)


def test_rs_values_matches_rasterio(con):
    """Cross-check RS_Values against rasterio on a random raster.

    The plural counterpart of `test_rs_value_matches_rasterio`: the same dense
    set of sample points is passed as a single MultiPoint, so one `RS_Values`
    call returns a list that must match rasterio's per-point reads element for
    element, in order.
    """
    pytest.importorskip("rasterio")
    from rasterio.io import MemoryFile
    from rasterio.transform import Affine

    rng = np.random.default_rng(42)
    height, width = 7, 5
    data = rng.random((height, width)) * 1000.0

    # Raster spans world bbox x[100, 110], y[479, 500] as 5 cols x 7 rows
    # (2-wide, 3-tall north-up pixels, no skew). Shared verbatim by both engines.
    xmin, ymin, xmax, ymax = 100.0, 479.0, 110.0, 500.0
    gdal_transform = (
        xmin,
        (xmax - xmin) / width,
        0.0,
        ymax,
        0.0,
        -(ymax - ymin) / height,
    )
    affine = Affine.from_gdal(*gdal_transform)

    # Sample points in pixel space (col_frac, row_frac): every pixel center plus
    # four off-center positions (kept inside the pixel to avoid floor ambiguity),
    # then a batch of random interior points.
    pixel_points = []
    for row in range(height):
        for col in range(width):
            for du, dv in [
                (0.5, 0.5),
                (0.25, 0.25),
                (0.75, 0.75),
                (0.25, 0.75),
                (0.75, 0.25),
            ]:
                pixel_points.append((col + du, row + dv))
    n_random = 150
    rand_cols = rng.integers(0, width, n_random)
    rand_rows = rng.integers(0, height, n_random)
    pixel_points.extend(
        zip(
            rand_cols + rng.uniform(0.1, 0.9, n_random),
            rand_rows + rng.uniform(0.1, 0.9, n_random),
        )
    )

    # Map pixel-space positions to world coordinates via the shared affine.
    xs, ys = zip(*(affine @ (u, v) for u, v in pixel_points))

    # rasterio reference: a real GDAL read of the same array (no CRS).
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="float64",
            transform=affine,
        ) as dst:
            dst.write(data, 1)
        with mem.open() as src:
            expected = [vals[0] for vals in src.sample(list(zip(xs, ys)))]

    # sedonadb: sample every point in one MultiPoint via a single RS_Values call.
    raster = Raster.from_numpy(data, transform=gdal_transform)
    wkt = "MULTIPOINT (" + ", ".join(f"{x} {y}" for x, y in zip(xs, ys)) + ")"
    got = (
        con.sql(
            "SELECT RS_Values($1, ST_GeomFromText($2)) AS v",
            params=(raster, wkt),
        )
        .to_arrow_table()["v"]
        .to_pylist()[0]
    )

    assert got == expected


# RS_AsGeoTiff smoke coverage: the GDAL-backed export is tested in depth in
# Rust (rust/sedona-raster-gdal/src/rs_as_geotiff.rs); these only guard that
# the function is registered in the Python build and returns GeoTIFF bytes.
@pytest.mark.parametrize(
    "expr",
    [
        "RS_AsGeoTiff(RS_Example())",
        "RS_AsGeoTiff(RS_Example(), 16)",
        "RS_AsGeoTiff(RS_Example(), 'DEFLATE', 0.85)",
        "RS_AsGeoTiff(RS_Example(), 'LZW', 0.85, 16, 16)",
    ],
)
def test_rs_asgeotiff_returns_tiff_bytes(con, expr):
    result = con.sql(f"SELECT {expr} AS t").to_arrow_table()["t"][0].as_py()
    assert result[:2] in (b"II", b"MM"), "should start with a TIFF byte-order mark"


def test_rs_asgeotiff_out_of_range_quality_errors(con):
    # Quality is a 0.0-1.0 fraction; a 0-100 style value errors rather than
    # silently clamping to maximum quality.
    with pytest.raises(Exception, match="between 0.0 and 1.0"):
        con.sql("SELECT RS_AsGeoTiff(RS_Example(), 'JPEG', 75)").to_arrow_table()


# Cross-check RS_AsGeoTiff against rasterio: export a random raster of each
# band data type and confirm rasterio decodes the bytes back to the identical
# array, dtype, and geotransform. The DEFLATE/LZW variants also exercise the
# per-dtype predictor selection (horizontal differencing for integers,
# floating-point prediction for float bands).
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "int32", "float32", "float64"])
@pytest.mark.parametrize("compression_args", ["", ", 'DEFLATE', 0.85", ", 'LZW', 0.85"])
def test_rs_asgeotiff_roundtrips_contents(con, dtype, compression_args):
    pytest.importorskip("rasterio")
    from rasterio.io import MemoryFile

    rng = np.random.default_rng(7)
    data = (rng.random((5, 4)) * 100).astype(dtype)
    gdal_transform = (10.0, 1.0, 0.0, 20.0, 0.0, -1.0)
    raster = Raster.from_numpy(data, transform=gdal_transform)

    tiff_bytes = (
        con.sql(
            f"SELECT RS_AsGeoTiff($1{compression_args}) AS t",
            params=(raster,),
        )
        .to_arrow_table()["t"]
        .to_pylist()[0]
    )
    with MemoryFile(bytes(tiff_bytes)) as mem, mem.open() as src:
        decoded = src.read(1)
        assert decoded.dtype == data.dtype
        np.testing.assert_array_equal(decoded, data)
        assert src.transform.to_gdal() == gdal_transform


def _rs_as_raster_sql(
    pixel_type, all_touched, burn_value, nodata_value, use_geometry_extent
):
    return f"""
        WITH src AS (SELECT RS_FromPath($1) AS raster)
        SELECT RS_AsRaster(
            ST_GeomFromText('POLYGON((2 8, 2 5, 5 5, 5 8, 2 8))', 'EPSG:4326'),
            raster,
            '{pixel_type}',
            {str(all_touched).upper()},
            {burn_value},
            {nodata_value},
            {str(use_geometry_extent).upper()}
        ) AS raster
        FROM src
    """


@pytest.mark.parametrize(
    ("all_touched", "use_geometry_extent"),
    [(False, False), (False, True), (True, False)],
)
def test_rs_as_raster_matches_rasterio(
    con, sedona_testing, all_touched, use_geometry_extent
):
    pytest.importorskip("rasterio")
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    path = sedona_testing / "data/raster/test4.tiff"
    transform = (0.0, 1.0, 0.0, 10.0, 0.0, -1.0)

    table = con.sql(
        _rs_as_raster_sql("float64", all_touched, 7.0, 0.0, use_geometry_extent),
        params=(str(path),),
    ).to_arrow_table()
    result = Raster(table["raster"], 0)

    got = result.bands[0].to_numpy()
    geom = wkt.loads("POLYGON((2 8, 2 5, 5 5, 5 8, 2 8))")

    if use_geometry_extent:
        expected_shape = (3, 3)
        expected_transform = (2.0, 1.0, 0.0, 8.0, 0.0, -1.0)
    else:
        expected_shape = (10, 10)
        expected_transform = transform

    expected = rasterize(
        [(geom, 7.0)],
        out_shape=expected_shape,
        transform=Affine.from_gdal(*expected_transform),
        all_touched=all_touched,
        fill=0.0,
        dtype="float64",
    )

    assert tuple(result.transform) == expected_transform
    assert result.width == expected_shape[1]
    assert result.height == expected_shape[0]
    np.testing.assert_array_equal(got, expected)


def test_rs_as_raster_all_touched_changes_pixels(con, sedona_testing):
    pytest.importorskip("rasterio")
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    path = sedona_testing / "data/raster/test4.tiff"
    transform = (0.0, 1.0, 0.0, 10.0, 0.0, -1.0)
    geom = "POLYGON((1.9 8.9, 1.9 6.1, 3.1 6.1, 3.1 8.9, 1.9 8.9))"

    false_result = (
        con.sql(
            f"WITH src AS (SELECT RS_FromPath($1) AS raster) SELECT RS_AsRaster(ST_GeomFromText('{geom}', 'EPSG:4326'), raster, 'uint8', FALSE, 1, 0, FALSE) AS raster FROM src",
            params=(str(path),),
        )
        .to_arrow_table()["raster"][0]
        .as_py()
    )
    true_result = (
        con.sql(
            f"WITH src AS (SELECT RS_FromPath($1) AS raster) SELECT RS_AsRaster(ST_GeomFromText('{geom}', 'EPSG:4326'), raster, 'uint8', TRUE, 1, 0, FALSE) AS raster FROM src",
            params=(str(path),),
        )
        .to_arrow_table()["raster"][0]
        .as_py()
    )

    false_pixels = false_result.bands[0].to_numpy()
    true_pixels = true_result.bands[0].to_numpy()

    geom = wkt.loads(geom)
    expected_false = rasterize(
        [(geom, 1)],
        out_shape=(10, 10),
        transform=Affine.from_gdal(*transform),
        all_touched=False,
        fill=0,
        dtype="uint8",
    )
    expected_true = rasterize(
        [(geom, 1)],
        out_shape=(10, 10),
        transform=Affine.from_gdal(*transform),
        all_touched=True,
        fill=0,
        dtype="uint8",
    )

    np.testing.assert_array_equal(false_pixels, expected_false)
    np.testing.assert_array_equal(true_pixels, expected_true)
    assert np.count_nonzero(true_pixels) >= np.count_nonzero(false_pixels)
    assert not np.array_equal(true_pixels, false_pixels)


def test_rs_as_raster_rejects_fractional_integer_nodata(con, sedona_testing):
    path = sedona_testing / "data/raster/test4.tiff"

    with pytest.raises(Exception, match="initial fill value must be an integer"):
        con.sql(
            """
            WITH src AS (SELECT RS_FromPath($1) AS raster)
            SELECT RS_AsRaster(
                ST_GeomFromText('POLYGON((0 2, 0 0, 2 0, 2 2, 0 2))', 'EPSG:4326'),
                raster,
                'uint8',
                FALSE,
                1,
                1.5,
                FALSE
            )
            FROM src
            """,
            params=(str(path),),
        ).to_arrow_table()


def test_rs_as_raster_sets_output_nodata(con, sedona_testing):
    path = sedona_testing / "data/raster/test4.tiff"
    tab = con.sql(
        """
        WITH src AS (SELECT RS_FromPath($1) AS raster)
        SELECT
            RS_AsRaster(
                ST_GeomFromText('POLYGON((0 10, 0 9, 1 9, 1 10, 0 10))', 'EPSG:4326'),
                raster,
                'uint8',
                FALSE,
                5,
                9,
                FALSE
            ) AS raster,
            RS_BandNoDataValue(
                RS_AsRaster(
                    ST_GeomFromText('POLYGON((0 10, 0 9, 1 9, 1 10, 0 10))', 'EPSG:4326'),
                    raster,
                    'uint8',
                    FALSE,
                    5,
                    9,
                    FALSE
                ),
                1
            ) AS nodata
        FROM src
        """,
        params=(str(path),),
    ).to_arrow_table()

    assert tab["nodata"][0].as_py() == 9.0
    raster = tab["raster"][0].as_py()
    expected = np.full((10, 10), 9, dtype="uint8")
    expected[0, 0] = 5
    np.testing.assert_array_equal(raster.bands[0].to_numpy(), expected)


# RS_FromPath opens a batch's files concurrently. These run many rows through
# one batch (interleaved files, repeats and NULLs) and check every row against
# the same file read on its own.
FROMPATH_FILES = ["test1.tiff", "test4.tiff", "test5.tiff", "sentinel2.tif"]


def _frompath_rows(sedona_testing, n=40):
    files = [str(sedona_testing / "data/raster" / f) for f in FROMPATH_FILES]
    return [None if i % 7 == 3 else files[(i * 3) % len(files)] for i in range(n)]


def _frompath_view(con, rows, name):
    df = pd.DataFrame({"id": range(len(rows)), "path": pd.array(rows, dtype="string")})
    con.create_data_frame(df).to_view(name, overwrite=True)


def test_rs_frompath_many_files_in_one_batch(con, sedona_testing):
    rows = _frompath_rows(sedona_testing)
    _frompath_view(con, rows, "frompath_many")
    metadata = """
        RS_Width(r) AS width, RS_Height(r) AS height, RS_NumBands(r) AS bands,
        RS_GeoReference(r) AS georef, RS_SRID(r) AS srid,
        RS_BandPixelType(r, 1) AS dtype, RS_BandNoDataValue(r, 1) AS nodata
    """
    got = con.sql(
        f"SELECT id, {metadata} FROM (SELECT id, RS_FromPath(path) AS r FROM frompath_many) ORDER BY id"
    ).to_pandas()
    assert len(got) == len(rows)

    for i, path in enumerate(rows):
        row = got.iloc[i]
        if path is None:
            assert pd.isna(row["width"])
            continue
        alone = (
            con.sql(
                f"SELECT {metadata} FROM (SELECT RS_FromPath($1) AS r)", params=(path,)
            )
            .to_pandas()
            .iloc[0]
        )
        for col in alone.index:
            if pd.isna(alone[col]):
                assert pd.isna(row[col]), (i, col)
            else:
                assert row[col] == alone[col], (i, col)


def test_rs_frompath_batch_reports_first_missing_file(con, sedona_testing):
    rows = _frompath_rows(sedona_testing, 12)
    rows[5] = "/definitely/missing/first.tif"
    rows[9] = "/definitely/missing/second.tif"
    _frompath_view(con, rows, "frompath_missing")
    with pytest.raises(
        Exception, match="Failed to open raster file '/definitely/missing/first.tif'"
    ):
        con.sql(
            "SELECT RS_Width(RS_FromPath(path)) FROM frompath_missing"
        ).to_arrow_table()


def test_rs_summarystats_of_rs_frompath_many_rows(con, sedona_testing):
    # A pixel-reading function directly over RS_FromPath: the planner wraps
    # the argument in RS_EnsureLoaded, so this checks that shape still plans
    # and loads every row.
    rows = _frompath_rows(sedona_testing)
    _frompath_view(con, rows, "frompath_stats")
    got = con.sql(
        """
        SELECT id, RS_SummaryStats(RS_FromPath(path), 'mean', 1) AS m
        FROM frompath_stats ORDER BY id
        """
    ).to_pandas()

    means = {}
    for path in set(p for p in rows if p is not None):
        means[path] = (
            con.sql(
                "SELECT RS_SummaryStats(RS_FromPath($1), 'mean', 1) AS m",
                params=(path,),
            )
            .to_pandas()["m"]
            .iloc[0]
        )
    for i, path in enumerate(rows):
        if path is None:
            assert pd.isna(got["m"].iloc[i])
        else:
            assert got["m"].iloc[i] == means[path], i


@pytest.mark.parametrize("gdal_open_concurrency", [1, 4])
def test_rs_frompath_and_loads_under_a_small_io_budget(
    sedona_testing, gdal_open_concurrency
):
    # RS_FromPath's opens and the pixel loads after them share the session's
    # I/O budget. At a budget of 1 they take turns; the results must match
    # the default budget's. A connection of its own, so the setting does not
    # outlive the test.
    con = sedonadb.connect()
    rows = _frompath_rows(sedona_testing)
    _frompath_view(con, rows, "frompath_budget")
    query = """
        SELECT id, RS_Width(RS_FromPath(path)) AS w,
               RS_SummaryStats(RS_FromPath(path), 'mean', 1) AS m
        FROM frompath_budget ORDER BY id
    """
    expected = con.sql(query).to_pandas()
    con.sql(
        f"SET sedona.raster.gdal_open_concurrency = {gdal_open_concurrency}"
    ).execute()
    got = con.sql(query).to_pandas()
    pd.testing.assert_frame_equal(got, expected)


def test_rs_intersects_rs_frompath_in_join(con, sedona_testing):
    # RS_FromPath as the raster side of a spatial join predicate. Each point
    # is the centre of one file's footprint, so it matches that file (and
    # any other file whose footprint covers it).
    rows = [p for p in _frompath_rows(sedona_testing, 12) if p is not None]
    _frompath_view(con, rows, "frompath_join_rasters")
    # Points in one CRS (the files use three), so they fit one geometry column.
    centres = con.sql(
        """
        SELECT path AS point_path,
               ST_AsText(ST_Transform(
                   ST_Centroid(RS_Envelope(RS_FromPath(path))), 'EPSG:4326'
               )) AS wkt
        FROM (SELECT DISTINCT path FROM frompath_join_rasters)
        """
    ).to_pandas()
    con.create_data_frame(centres).to_view("frompath_join_centres", overwrite=True)
    con.sql(
        """
        SELECT point_path, ST_SetSRID(ST_GeomFromText(wkt), 4326) AS geom
        FROM frompath_join_centres
        """
    ).to_view("frompath_join_points", overwrite=True)

    query = """
        SELECT r.id, p.point_path
        FROM frompath_join_rasters r
        JOIN frompath_join_points p
          ON RS_Intersects(RS_FromPath(r.path), p.geom)
    """
    plan = con.sql(f"EXPLAIN {query}").to_pandas().to_string()
    assert "SpatialJoin" in plan, plan

    got = con.sql(query).to_pandas()
    matched = set(zip(got["id"], got["point_path"]))
    for i, path in enumerate(rows):
        assert (i, path) in matched, (i, path)


# Pixel functions over an OutDb raster (RS_FromPath) whose raster argument
# already has a loader somewhere below it. The planner wraps the argument in
# RS_EnsureLoaded regardless; the inner loader materialises the pixels and
# the outer call passes them through. These shapes used to fail with
# 'async functions should not be called directly'.


@pytest.fixture()
def grid_tiff(tmp_path):
    """A 3x3 single-band GeoTIFF holding 1..9 row by row."""
    pytest.importorskip("rasterio")
    from sedonadb.raster_testing import write_geotiff

    path = tmp_path / "grid.tif"
    pixels = np.arange(1, 10, dtype="float64").reshape(1, 3, 3)
    write_geotiff(path, pixels, bbox=(0.0, 0.0, 3.0, 3.0))
    return str(path)


def test_pixel_function_over_metadata_function_over_pixel_function(con, grid_tiff):
    """RS_SetSRID neither reads pixels nor promises loaded output."""
    sql = """
        SELECT RS_Value(
            RS_SetSRID(RS_SetValue(RS_FromPath($1), 1, 2, 2, 70), 4326), 2, 2, 1)
    """
    got = con.sql(sql, params=(grid_tiff,)).to_arrow_table().column(0)
    assert got.to_pylist() == [70.0]


def test_summary_stats_over_nodata_change_over_clip(con, grid_tiff):
    """Pixels 2..9 remain once 1 is the nodata value."""
    sql = """
        SELECT RS_SummaryStats(
            RS_SetBandNoDataValue(
                RS_Clip(RS_FromPath($1), 1,
                        ST_GeomFromText('POLYGON ((0 0, 3 0, 3 3, 0 3, 0 0))')),
                1, 1),
            'mean', 1)
    """
    got = con.sql(sql, params=(grid_tiff,)).to_arrow_table().column(0)
    assert got.to_pylist() == [44.0 / 8.0]


def test_pixel_function_with_loader_in_a_non_raster_argument(con, grid_tiff):
    """The loader feeds only the nodata value (the width, 3); the raster that
    reaches RS_Value is the unloaded RS_FromPath and still needs loading."""
    sql = """
        SELECT RS_Value(
            RS_SetBandNoDataValue(
                RS_FromPath($1), 1, RS_Width(RS_EnsureLoaded(RS_FromPath($1)))),
            2, 2, 1)
    """
    got = con.sql(sql, params=(grid_tiff,)).to_arrow_table().column(0)
    assert got.to_pylist() == [5.0]


def test_pixel_function_in_a_case_branch_loads_only_its_rows(con, grid_tiff):
    """A pixel function in a CASE branch is evaluated only for the rows that
    reach it. The other row names a GeoTIFF that does not exist, so loading
    it would fail: the CASE must stay lazy around the loader."""
    got = con.sql(
        """
        SELECT CASE WHEN ok THEN RS_Value(RS_FromPath(path), 2, 2, 1) ELSE -1 END AS v
        FROM (VALUES (true, $1), (false, '/nonexistent/missing.tif')) AS t(ok, path)
        ORDER BY v
        """,
        params=(grid_tiff,),
    ).to_arrow_table()
    assert got["v"].to_pylist() == [-1.0, 5.0]


def test_aggregate_over_pixel_function_across_partitions(con, grid_tiff):
    """With several partitions the planner builds a partial and a final
    aggregate stage carrying the same expressions. Only the partial stage
    reads rows and loads rasters; the final stage reads partial state, where
    the raster column does not exist."""
    con.sql("SET datafusion.execution.target_partitions TO 4").execute()
    sql = """
        SELECT id, SUM(RS_Value(RS_FromPath(path), 2, 2, 1)) AS s
        FROM (VALUES (1, $1), (1, $1), (2, $1)) AS t(id, path)
        GROUP BY id
        ORDER BY id
    """
    plan = con.sql("EXPLAIN " + sql, params=(grid_tiff,)).to_arrow_table()
    physical = plan.column("plan").to_pylist()[1]
    assert "mode=Partial" in physical, physical
    assert "mode=Final" in physical, physical
    assert physical.count("RasterBatchSplitExec") == 1, physical

    got = con.sql(sql, params=(grid_tiff,)).to_arrow_table()
    assert got["id"].to_pylist() == [1, 2]
    assert got["s"].to_pylist() == [10.0, 5.0]
