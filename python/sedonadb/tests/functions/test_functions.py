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
import math

import pyarrow as pa
import pytest
import sedonadb
import shapely
from sedonadb.testing import PostGIS, SedonaDB, geom_or_null, val_or_null


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", 0.0),
        ("LINESTRING EMPTY", 0.0),
        ("POLYGON EMPTY", 0.0),
        ("MULTIPOINT EMPTY", 0.0),
        ("MULTILINESTRING EMPTY", 0.0),
        ("MULTIPOLYGON EMPTY", 0.0),
        ("GEOMETRYCOLLECTION EMPTY", 0.0),
        ("POINT (5 2)", 0.0),
        ("MULTIPOINT ((0 0), (1 1))", 0.0),
        ("LINESTRING (0 0, 1 1)", 0.0),
        ("MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))", 0.0),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 1.0),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((0 0, 1 0, 1 1, 0 1, 0 0)))",
            2.0,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1), GEOMETRYCOLLECTION (POLYGON ((0 0, -1 0, -1 -1, 0 -1, 0 0))))",
            2.0,
        ),
    ],
)
def test_st_area(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Area({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (
            "POINT (1 1)",
            b"\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\xf0\x3f\x00\x00\x00\x00\x00\x00\xf0\x3f",
        ),
        (
            "POINT EMPTY",
            b"\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\xf8\x7f\x00\x00\x00\x00\x00\x00\xf8\x7f",
        ),
        (
            "LINESTRING (0 0, 1 2, 3 4)",
            b"\x01\x02\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xf0\x3f\x00\x00\x00\x00\x00\x00\x00\x40\x00\x00\x00\x00\x00\x00\x08\x40\x00\x00\x00\x00\x00\x00\x10\x40",
        ),
        ("LINESTRING EMPTY", b"\x01\x02\x00\x00\x00\x00\x00\x00\x00"),
        (
            "POINT ZM (0 0 0 0)",
            b"\x01\xb9\x0b\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        ),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)))",
            b"\x01\x07\x00\x00\x00\x02\x00\x00\x00\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x03\x00\x00\x00\x01\x00\x00\x00\x05\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xf0?\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xf0?\x00\x00\x00\x00\x00\x00\xf0?\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xf0?\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        ),
    ],
)
def test_st_asbinary(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_AsBinary({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB])
def test_st_aswkb_alias(eng):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        "SELECT ST_AsWKB(ST_Point(1, 2)) = ST_AsBinary(ST_Point(1, 2))", True
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom"),
    [
        None,
        "POINT EMPTY",
        "LINESTRING EMPTY",
        "POLYGON EMPTY",
        "MULTIPOINT EMPTY",
        "MULTILINESTRING EMPTY",
        "MULTIPOLYGON EMPTY",
        "GEOMETRYCOLLECTION EMPTY",
        "POINT(1 1)",
        "LINESTRING(0 0,1 1)",
        "POLYGON((0 0,1 0,1 1,0 1,0 0))",
        "MULTIPOINT((0 0),(1 1))",
        "MULTILINESTRING((0 0,1 1),(1 1,2 2))",
        "MULTIPOLYGON(((0 0,1 0,1 1,0 1,0 0)),((0 0,1 0,1 1,0 1,0 0)))",
        "GEOMETRYCOLLECTION(POINT(0 0),POLYGON((0 0,1 0,1 1,0 1,0 0)),LINESTRING(0 0,1 1),GEOMETRYCOLLECTION(POLYGON((0 0,-1 0,-1 -1,0 -1,0 0))))",
        "POINT Z(0 0 0)",
        "POINT ZM(0 0 0 0)",
        "LINESTRING M(0 0 0,1 1 1)",
    ],
)
def test_st_astext(eng, geom):
    eng = eng.create_or_skip()
    # Ignore whitespace while retaining coordinate order, dimensions, and nesting.
    eng.assert_query_result(
        f"SELECT replace(ST_AsText({geom_or_null(geom)}), ' ', '')",
        geom.replace(" ", "") if geom is not None else None,
    )


@pytest.mark.parametrize("eng", [SedonaDB])
def test_st_astext_precision(eng):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        "SELECT ST_AsText(ST_Point(1.123456789, 2.5), 6)",
        "POINT (1.123457 2.5)",
    )


@pytest.mark.parametrize("eng", [SedonaDB])
def test_st_aswkt_alias(eng):
    eng = eng.create_or_skip()
    eng.assert_query_result("SELECT ST_AsWKT(ST_Point(1, 2))", "POINT (1 2)")


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        # Note: Using coordinates with decimal values instead of integers
        # because PostGIS returns integer coordinates in GeoJSON when the geometry has integer
        # coordinates, while SedonaDB always returns floats. See issue #472.
        (None, None),
        ("POINT EMPTY", '{"type":"Point","coordinates":[]}'),
        ("LINESTRING EMPTY", '{"type":"LineString","coordinates":[]}'),
        ("POLYGON EMPTY", '{"type":"Polygon","coordinates":[]}'),
        ("MULTIPOINT EMPTY", '{"type":"MultiPoint","coordinates":[]}'),
        ("MULTILINESTRING EMPTY", '{"type":"MultiLineString","coordinates":[]}'),
        ("MULTIPOLYGON EMPTY", '{"type":"MultiPolygon","coordinates":[]}'),
        ("GEOMETRYCOLLECTION EMPTY", '{"type":"GeometryCollection","geometries":[]}'),
        ("POINT (1.5 2.5)", '{"type":"Point","coordinates":[1.5,2.5]}'),
        (
            "LINESTRING (0.5 0.5, 1.5 1.5)",
            '{"type":"LineString","coordinates":[[0.5,0.5],[1.5,1.5]]}',
        ),
        (
            "POLYGON ((0.5 0.5, 1.5 0.5, 1.5 1.5, 0.5 1.5, 0.5 0.5))",
            '{"type":"Polygon","coordinates":[[[0.5,0.5],[1.5,0.5],[1.5,1.5],[0.5,1.5],[0.5,0.5]]]}',
        ),
        (
            "MULTIPOINT ((0.5 0.5), (1.5 1.5))",
            '{"type":"MultiPoint","coordinates":[[0.5,0.5],[1.5,1.5]]}',
        ),
        (
            "MULTILINESTRING ((0.5 0.5, 1.5 1.5), (2.5 2.5, 3.5 3.5))",
            '{"type":"MultiLineString","coordinates":[[[0.5,0.5],[1.5,1.5]],[[2.5,2.5],[3.5,3.5]]]}',
        ),
        (
            "MULTIPOLYGON (((0.5 0.5, 1.5 0.5, 1.5 1.5, 0.5 1.5, 0.5 0.5)), ((2.5 2.5, 3.5 2.5, 3.5 3.5, 2.5 3.5, 2.5 2.5)))",
            '{"type":"MultiPolygon","coordinates":[[[[0.5,0.5],[1.5,0.5],[1.5,1.5],[0.5,1.5],[0.5,0.5]]],[[[2.5,2.5],[3.5,2.5],[3.5,3.5],[2.5,3.5],[2.5,2.5]]]]}',
        ),
        (
            "GEOMETRYCOLLECTION (POINT (0.5 0.5), LINESTRING (1.5 1.5, 2.5 2.5))",
            '{"type":"GeometryCollection","geometries":[{"type":"Point","coordinates":[0.5,0.5]},{"type":"LineString","coordinates":[[1.5,1.5],[2.5,2.5]]}]}',
        ),
        # Z values are kept and M values are left out
        (
            "POINT Z (0.5 1.5 2.5)",
            '{"type":"Point","coordinates":[0.5,1.5,2.5]}',
        ),
        (
            "LINESTRING ZM (0.5 0.5 1.5 2.5, 1.5 1.5 3.5 4.5)",
            '{"type":"LineString","coordinates":[[0.5,0.5,1.5],[1.5,1.5,3.5]]}',
        ),
        (
            "POINT M (0.5 1.5 2.5)",
            '{"type":"Point","coordinates":[0.5,1.5]}',
        ),
        (
            "MULTIPOINT (EMPTY, (0.5 1.5))",
            '{"type":"MultiPoint","coordinates":[[],[0.5,1.5]]}',
        ),
    ],
)
def test_st_asgeojson(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_AsGeoJSON({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom1", "geom2", "expected"),
    [
        # TODO: PostGIS fails without explicit ::GEOMETRY type cast, but casting
        # doesn't work on SedonaDB yet.
        # (None, None, None),
        ("POINT (0 0)", None, None),
        (None, "POINT (0 0)", None),
        ("POINT (0 0)", "POINT (0 0)", None),
        ("POINT (0 0)", "POINT (1 1)", 0.7853981633974483),  # 45 / 180 * PI
        ("POINT (0 0)", "POINT (-1 -1)", 3.9269908169872414),  # 225 / 180 * PI
    ],
)
def test_st_azimuth(eng, geom1, geom2, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_Azimuth({geom_or_null(geom1)}, {geom_or_null(geom2)})",
        expected,
        numeric_epsilon=1e-8,
    )


# fmt: off
@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "a", "b", "d", "e", "xoff", "yoff", "expected"),
    [
        (
            None,
            1.0, 0.0,
            0.0, 2.0,
            1.0, 3.0,
            None
        ),
        (
            "POINT (1 2)",
            None, 0.0,
            0.0, 2.0,
            1.0, 3.0,
            None
        ),
        (
            "POINT (1 2)",
            1.0, 0.0,
            0.0, 2.0,
            1.0, None,
            None
        ),
        (
            "POINT (1 2)",
            1.0, 0.0,
            0.0, 1.0,
            0.0, 0.0,
            "POINT (1 2)"
        ),
        (
            "POINT (1 2)",
            2.0, 0.0,
            0.0, 2.0,
            1.0, 3.0,
            "POINT (3 7)"
        ),
        (
            "POINT (1 2)",
            2.0, 3.0,
            5.0, 7.0,
            1.0, 1.0,
            "POINT (9 20)"
        ),
        (
            "LINESTRING (0 0, 1 1)",
            1.0, 0.0,
            0.0, 1.0,
            1.0, 2.0,
            "LINESTRING (1 2, 2 3)"
        ),
    ],
)
def test_st_affine_2d(eng, geom, a, b, d, e, xoff, yoff, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        "SELECT ST_Affine("
        f"{geom_or_null(geom)}, "
        f"{val_or_null(a)}, {val_or_null(b)}, {val_or_null(d)}, {val_or_null(e)}, "
        f"{val_or_null(xoff)}, {val_or_null(yoff)})",
        expected,
    )
# fmt: on


# fmt: off
@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "a", "b", "c", "d", "e", "f", "g", "h", "i", "xoff", "yoff", "zoff", "expected"),
    [
        (
            None,
            1.0, 0.0, 0.0,
            0.0, 2.0, 0.0,
            0.0, 0.0, 2.0,
            1.0, 3.0, 5.0,
            None
        ),
        (
            "POINT Z (1 2 3)",
            None, 0.0, 0.0,
            0.0, 2.0, 0.0,
            0.0, 0.0, 2.0,
            1.0, 3.0, 5.0,
            None
        ),
        (
            "POINT Z (1 2 3)",
            2.0, 0.0, 0.0,
            0.0, 2.0, 0.0,
            0.0, 0.0, 2.0,
            1.0, 3.0, None,
            None
        ),
        (
            "POINT Z (1 2 3)",
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, 0.0,
            "POINT Z (1 2 3)",
        ),
        (
            "POINT Z (1 2 3)",
            2.0, 0.0, 0.0,
            0.0, 2.0, 0.0,
            0.0, 0.0, 2.0,
            1.0, 3.0, 5.0,
            "POINT Z (3 7 11)",
        ),
        (
            "POINT Z (1 2 3)",
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,
            10.0, 11.0, 12.0,
            "POINT Z (24 43 62)",
        ),
    ],
)
def test_st_affine_3d(
    eng, geom, a, b, c, d, e, f, g, h, i, xoff, yoff, zoff, expected
):
    eng = eng.create_or_skip()
    query = (
        "SELECT ST_Affine("
        f"{geom_or_null(geom)}, "
        f"{val_or_null(a)}, {val_or_null(b)}, {val_or_null(c)}, "
        f"{val_or_null(d)}, {val_or_null(e)}, {val_or_null(f)}, "
        f"{val_or_null(g)}, {val_or_null(h)}, {val_or_null(i)}, "
        f"{val_or_null(xoff)}, {val_or_null(yoff)}, {val_or_null(zoff)})"
    )
    eng.assert_query_result(query, expected)
# fmt: on


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "sx", "sy", "expected"),
    [
        (None, 1.0, 1.0, None),
        ("POINT (1 2)", None, 1.0, None),
        ("POINT (1 2)", 1.0, None, None),
        ("POINT EMPTY", 1.0, 1.0, "POINT EMPTY"),
        ("POINT (1 2)", 1.0, 1.0, "POINT (1 2)"),
        ("POINT (1 2)", 2.0, 3.0, "POINT (2 6)"),
        ("LINESTRING (0 0, 1 1)", 2.0, 3.0, "LINESTRING (0 0, 2 3)"),
        (
            "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
            2.0,
            3.0,
            "POLYGON ((0 0, 2 0, 2 3, 0 3, 0 0))",
        ),
        (
            "MULTIPOINT (1 2, 3 4)",
            2.0,
            3.0,
            "MULTIPOINT (2 6, 6 12)",
        ),
        (
            "MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))",
            2.0,
            3.0,
            "MULTILINESTRING ((0 0, 2 3), (4 6, 6 9))",
        ),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)))",
            2.0,
            3.0,
            "MULTIPOLYGON (((0 0, 2 0, 2 3, 0 3, 0 0)))",
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (0 0, 1 1))",
            2.0,
            3.0,
            "GEOMETRYCOLLECTION (POINT (2 6), LINESTRING (0 0, 2 3))",
        ),
        ("POINT Z (1 2 3)", 2.0, 3.0, "POINT Z (2 6 3)"),
        ("POINT M (1 2 3)", 2.0, 3.0, "POINT M (2 6 3)"),
        ("POINT ZM (1 2 3 4)", 2.0, 3.0, "POINT ZM (2 6 3 4)"),
    ],
)
def test_st_scale_2d(eng, geom, sx, sy, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_Scale({geom_or_null(geom)}, {val_or_null(sx)}, {val_or_null(sy)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "sx", "sy", "sz", "expected"),
    [
        (None, 1.0, 1.0, 1.0, None),
        ("POINT Z (1 2 3)", None, 1.0, 1.0, None),
        ("POINT Z (1 2 3)", 1.0, 1.0, None, None),
        ("POINT EMPTY", 1.0, 1.0, 1.0, "POINT EMPTY"),
        ("POINT Z EMPTY", 1.0, 1.0, 1.0, "POINT Z EMPTY"),
        ("POINT Z (1 2 3)", 1.0, 1.0, 1.0, "POINT Z (1 2 3)"),
        ("POINT Z (1 2 3)", 2.0, 3.0, 4.0, "POINT Z (2 6 12)"),
        ("POINT ZM (1 2 3 4)", 2.0, 3.0, 4.0, "POINT ZM (2 6 12 4)"),
        ("LINESTRING Z (0 0 0, 1 1 1)", 2.0, 3.0, 4.0, "LINESTRING Z (0 0 0, 2 3 4)"),
        (
            "POLYGON Z ((0 0 0, 1 0 2, 1 1 4, 0 1 2, 0 0 0))",
            2.0,
            3.0,
            4.0,
            "POLYGON Z ((0 0 0, 2 0 8, 2 3 16, 0 3 8, 0 0 0))",
        ),
        ("POINT (1 2)", 2.0, 3.0, 4.0, "POINT (2 6)"),
        ("POINT M (1 2 3)", 2.0, 3.0, 4.0, "POINT M (2 6 3)"),
    ],
)
def test_st_scale_3d(eng, geom, sx, sy, sz, expected):
    eng = eng.create_or_skip()
    query = (
        "SELECT ST_Scale("
        f"{geom_or_null(geom)}, {val_or_null(sx)}, {val_or_null(sy)}, {val_or_null(sz)})"
    )
    eng.assert_query_result(query, expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "angle", "expected"),
    [
        (None, 0, None),
        ("POINT (1 2)", None, None),
        ("POINT EMPTY", 0, "POINT EMPTY"),
        ("POINT Z EMPTY", 0, "POINT Z EMPTY"),
        ("POINT (1 2)", 0, "POINT (1 2)"),
        ("POINT (1 2)", math.pi / 2, "POINT (-2 1)"),
        ("POINT (1 2)", math.pi, "POINT (-1 -2)"),
        ("POINT Z (1 2 3)", math.pi, "POINT Z (-1 -2 3)"),
        ("POINT M (1 2 3)", math.pi, "POINT M (-1 -2 3)"),
        ("POINT ZM (1 2 3 4)", math.pi, "POINT ZM (-1 -2 3 4)"),
        ("LINESTRING (0 0, 1 2)", math.pi, "LINESTRING (0 0, -1 -2)"),
        ("LINESTRING Z (0 0 0, 1 2 3)", math.pi, "LINESTRING Z (0 0 0, -1 -2 3)"),
        (
            "POLYGON ((0 0, 1 2, 2 3, 2 1, 0 0))",
            math.pi,
            "POLYGON ((0 0, -1 -2, -2 -3, -2 -1, 0 0))",
        ),
        (
            "POLYGON Z ((0 0 0, 1 2 4, 2 3 4, 2 1 4, 0 0 0))",
            math.pi,
            "POLYGON Z ((0 0 0, -1 -2 4, -2 -3 4, -2 -1 4, 0 0 0))",
        ),
    ],
)
def test_st_rotate(eng, geom, angle, expected):
    eng = eng.create_or_skip()
    query = f"SELECT ST_Rotate({geom_or_null(geom)}, {val_or_null(angle)})"
    eng.assert_query_result(query, expected, wkt_precision=12)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "angle", "expected"),
    [
        (None, 0, None),
        ("POINT (1 2)", None, None),
        ("POINT Z (1 2 3)", math.pi, "POINT Z (1 -2 -3)"),
    ],
)
def test_st_rotate_x(eng, geom, angle, expected):
    eng = eng.create_or_skip()
    query = f"SELECT ST_RotateX({geom_or_null(geom)}, {val_or_null(angle)})"
    eng.assert_query_result(query, expected, wkt_precision=12)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "angle", "expected"),
    [
        (None, 0, None),
        ("POINT (1 2)", None, None),
        ("POINT Z (1 2 3)", math.pi, "POINT Z (-1 2 -3)"),
    ],
)
def test_st_rotate_y(eng, geom, angle, expected):
    eng = eng.create_or_skip()
    query = f"SELECT ST_RotateY({geom_or_null(geom)}, {val_or_null(angle)})"
    eng.assert_query_result(query, expected, wkt_precision=12)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected_boundary"),
    [
        (None, None),
        ("LINESTRING(1 1, 0 0, -1 1)", "MULTIPOINT (1 1, -1 1)"),
        ("POLYGON((1 1,0 0, -1 1, 1 1))", "LINESTRING (1 1, 0 0, -1 1, 1 1)"),
        (
            "LINESTRING(100 150,50 60, 70 80, 160 170)",
            "MULTIPOINT (100 150, 160 170)",
        ),
        (
            "POLYGON (( 10 130, 50 190, 110 190, 140 150, 150 80, 100 10, 20 40, 10 130 ), ( 70 40, 100 50, 120 80, 80 110, 50 90, 70 40 ))",
            "MULTILINESTRING ((10 130, 50 190, 110 190, 140 150, 150 80, 100 10, 20 40, 10 130), (70 40, 100 50, 120 80, 80 110, 50 90, 70 40))",
        ),
        (
            "MULTILINESTRING ((1 1, 2 2), (3 3, 4 4))",
            "MULTIPOINT (1 1, 2 2, 3 3, 4 4)",
        ),
        (
            "MULTILINESTRING ((10 10, 20 20), (30 30, 40 40, 30 30))",
            "MULTIPOINT (10 10, 20 20)",
        ),
        ("POLYGON((0 0, 0 1, 1 1, 1 0, 0 0))", "LINESTRING (0 0, 0 1, 1 1, 1 0, 0 0)"),
        (
            "MULTIPOLYGON (((0 0, 0 1, 1 1, 1 0, 0 0)), ((10 10, 10 11, 11 11, 11 10, 10 10)))",
            "MULTILINESTRING ((0 0, 0 1, 1 1, 1 0, 0 0), (10 10, 10 11, 11 11, 11 10, 10 10))",
        ),
        (
            "MULTIPOLYGON (((0 0, 0 10, 10 10, 10 0, 0 0), (2 2, 2 8, 8 8, 8 2, 2 2)))",
            "MULTILINESTRING ((0 0, 0 10, 10 10, 10 0, 0 0), (2 2, 2 8, 8 8, 8 2, 2 2))",  # Note: Order of points in inner ring may vary by implementation, but boundary is correct.
        ),
        (
            "GEOMETRYCOLLECTION(POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)), GEOMETRYCOLLECTION(LINESTRING(10 10, 10 20)))",
            "GEOMETRYCOLLECTION (MULTIPOINT (10 10, 10 20), LINESTRING (0 0, 0 1, 1 1, 1 0, 0 0))",
        ),
        (
            "GEOMETRYCOLLECTION(LINESTRING(1 1,2 2),GEOMETRYCOLLECTION(POLYGON((3 3,4 4,5 5,3 3)),GEOMETRYCOLLECTION(LINESTRING(6 6,7 7),POLYGON((8 8,9 9,10 10,8 8)))))",
            "GEOMETRYCOLLECTION (MULTIPOINT (1 1, 2 2, 6 6, 7 7), MULTILINESTRING ((3 3, 4 4, 5 5, 3 3), (8 8, 9 9, 10 10, 8 8)))",
        ),
        (
            "GEOMETRYCOLLECTION(LINESTRING(10 10,20 20),GEOMETRYCOLLECTION(POLYGON((30 30,40 40,50 50,30 30)),GEOMETRYCOLLECTION(LINESTRING(60 60,70 70),LINESTRING(80 80,90 90))))",
            "GEOMETRYCOLLECTION (MULTIPOINT (10 10, 20 20, 60 60, 70 70, 80 80, 90 90), LINESTRING (30 30, 40 40, 50 50, 30 30))",
        ),
        (
            "GEOMETRYCOLLECTION(POLYGON((1 1,2 2,3 3,1 1)),GEOMETRYCOLLECTION(LINESTRING(4 4,5 5),GEOMETRYCOLLECTION(POLYGON((6 6,7 7,8 8,6 6)),LINESTRING(9 9,10 10))))",
            "GEOMETRYCOLLECTION (MULTIPOINT (4 4, 5 5, 9 9, 10 10), MULTILINESTRING ((1 1, 2 2, 3 3, 1 1), (6 6, 7 7, 8 8, 6 6)))",
        ),
        (
            "GEOMETRYCOLLECTION(LINESTRING(1 1,1 10,10 10,10 1,1 1),GEOMETRYCOLLECTION(LINESTRING(2 2,2 9,9 9,9 2,2 2),GEOMETRYCOLLECTION(POLYGON((3 3,3 8,8 8,8 3,3 3)),POLYGON((4 4,4 7,7 7,7 4,4 4)))))",
            "MULTILINESTRING ((3 3, 3 8, 8 8, 8 3, 3 3), (4 4, 4 7, 7 7, 7 4, 4 4))",
        ),
        (
            "GEOMETRYCOLLECTION(POLYGON((0 0,10 0,10 10,0 10,0 0)),GEOMETRYCOLLECTION(LINESTRING(1 1,9 9),GEOMETRYCOLLECTION(LINESTRING(1 9,9 1),POLYGON((2 2,8 2,8 8,2 8,2 2)))))",
            "GEOMETRYCOLLECTION (MULTIPOINT (1 1, 9 9, 1 9, 9 1), MULTILINESTRING ((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 8 2, 8 8, 2 8, 2 2)))",
        ),
        (
            "GEOMETRYCOLLECTION(GEOMETRYCOLLECTION(GEOMETRYCOLLECTION(LINESTRING(1 2,3 4),POLYGON((5 6,7 8,9 10,5 6))),POLYGON((11 12,13 14,15 16,11 12))),LINESTRING(17 18,19 20))",
            "GEOMETRYCOLLECTION (MULTIPOINT (1 2, 3 4, 17 18, 19 20), MULTILINESTRING ((5 6, 7 8, 9 10, 5 6), (11 12, 13 14, 15 16, 11 12)))",
        ),
    ],
)
def test_st_boundary(eng, geom, expected_boundary):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_Boundary({geom_or_null(geom)})", expected_boundary
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "is_empty"),
    [
        ("POINT (5 10)", True),
        ("POINT (0 0)", True),
        ("POINT (-1 -5)", True),
        ("MULTIPOINT (100 200)", True),
        ("MULTIPOINT (5 10, 15 20)", True),
        ("MULTIPOINT (1 1, 2 2, 3 3, 1 1)", True),
        ("LINESTRING(10 10, 20 20, 30 10, 10 10)", True),
        ("MULTILINESTRING ((0 0, 0 1, 1 0, 0 0), (10 10, 10 20, 20 10, 10 10))", True),
    ],
)
def test_st_boundary_empty(eng, geom, is_empty):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_IsEmpty(ST_Boundary({geom_or_null(geom)}))", is_empty
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "dist", "expected_area"),
    [
        (None, None, None),
        (None, 1.0, None),
        ("POINT (1 1)", None, None),
        ("POINT (1 1)", 0, 0),
        ("POINT EMPTY", 1, 0),
        ("LINESTRING EMPTY", 1.0, 0),
        ("POLYGON EMPTY", 1.0, 0),
        ("POINT (0 0)", 1.0, 3.121445152258052),
        ("POINT (0 0)", 2.0, 12.485780609032208),
        ("LINESTRING (0 0, 1 1)", 1.0, 5.949872277004242),
        ("LINESTRING (0 0, 1 1)", 2.0, 18.14263485852459),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 2.0, 21.48578060903221),
        ("MULTIPOINT ((0 0), (1 1))", 1.0, 5.682167728387077),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)))",
            1.0,
            8.121445152256216,
        ),
    ],
)
def test_st_buffer(eng, geom, dist, expected_area):
    eng = eng.create_or_skip()

    eng.assert_query_result(
        f"SELECT ST_Area(ST_Buffer({geom_or_null(geom)}, {val_or_null(dist)}))",
        expected_area,
        numeric_epsilon=1e-9,
    )


def test_st_buffer_degenerate_interior_ring():
    eng = SedonaDB.create_or_skip()
    wkt = (
        "POLYGON ((0 0, 208.1046 9.4235, 208.2609 6.2574, 0 0), "
        "(103.4778 4.061, 103.476 4.0517, 103.4742 4.0415, "
        "103.4706 4.0314, 103.4626 3.994, 103.4626 3.9847, "
        "103.4608 3.9746, 103.459 3.9465, 104.5244 3.501, "
        "104.5307 3.5096, 104.5477 3.522, 104.5558 3.5291, "
        "104.5639 3.5376, 103.4778 4.061))"
    )

    eng.assert_query_result(
        f"SELECT ST_IsValid(ST_Buffer({geom_or_null(wkt)}, 10.0))", True
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        ("POINT EMPTY", "POLYGON EMPTY"),
        ("LINESTRING EMPTY", "POLYGON EMPTY"),
        ("POLYGON EMPTY", "POLYGON EMPTY"),
        ("MULTIPOINT EMPTY", "POLYGON EMPTY"),
        ("MULTILINESTRING EMPTY", "POLYGON EMPTY"),
        ("MULTIPOLYGON EMPTY", "POLYGON EMPTY"),
        ("GEOMETRYCOLLECTION EMPTY", "POLYGON EMPTY"),
    ],
)
def test_st_buffer_empty(eng, geom, expected):
    eng = SedonaDB.create_or_skip()

    eng.assert_query_result(
        f"SELECT ST_Buffer({geom_or_null(geom)}, {2.0})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "dist", "buffer_style_parameters", "expected_area"),
    [
        (None, None, None, None),
        ("POINT(100 90)", 50, "'quad_segs=8'", 7803.612880645131),
        (
            "LINESTRING(50 50,150 150,150 50)",
            10,
            "'endcap=round join=round'",
            5016.204476944362,
        ),
        (
            "POLYGON((0 0, 0 10, 10 10, 10 0, 0 0))",
            2,
            "'join=miter'",
            196.0,
        ),
        (
            "LINESTRING(0 0, 10 0)",
            5,
            "'endcap=square'",
            200.0,
        ),
        (
            "POINT(0 0)",
            10,
            "'quad_segs=4'",
            306.1467458920718,
        ),
        (
            "POINT(0 0)",
            10,
            "'quad_segs=16'",
            313.654849054594,
        ),
        (
            "LINESTRING(0 0, 100 0, 100 100)",
            5,
            "'join=bevel'",
            2065.536128806451,
        ),
        (
            "LINESTRING(0 0, 50 0)",
            10,
            "'endcap=flat'",
            1000.0,
        ),
        (
            "POLYGON((0 0, 0 20, 20 20, 20 0, 0 0))",
            -2,
            "'join=round'",
            256.0,
        ),
        (
            "POLYGON((0 0, 0 100, 100 100, 100 0, 0 0), (20 20, 20 80, 80 80, 80 20, 20 20))",
            5,
            "'join=round quad_segs=4'",
            9576.536686473019,
        ),
        (
            "MULTIPOINT((10 10), (30 30))",
            5,
            "'quad_segs=8'",
            156.0722576129026,
        ),
        (
            "GEOMETRYCOLLECTION(POINT(10 10), LINESTRING(50 50, 60 60))",
            3,
            "'endcap=round join=round'",
            141.0388264830308,
        ),
        (
            "POLYGON((0 0, 0 10, 10 10, 10 0, 0 0))",
            0,
            "'join=miter'",
            100.0,
        ),
        (
            "POINT(0 0)",
            0.1,
            "'quad_segs=8'",
            0.031214451522580514,
        ),
        (
            "LINESTRING(0 0, 50 0, 50 50)",
            10,
            "'join=miter miter_limit=2'",
            2312.1445152258043,
        ),
        (
            "LINESTRING(0 0, 0 100)",
            10,
            "'side=left'",
            1000.0,
        ),
        # GEOS version difference: GEOS 3.9 (PostGIS) returns 16285.08 with artifacts
        # GEOS 3.12+ (SedonaDB) returns 12713.61 without artifacts (more accurate)
        # See: https://github.com/libgeos/geos/commit/091f6d99
        (
            "LINESTRING (50 50, 150 150, 150 50)",
            100,
            "'side=right'",
            12713.605978550266,
        ),
        (
            "POLYGON ((50 50, 50 150, 150 150, 150 50, 50 50))",
            20,
            "'side=left'",
            10000.0,  # GEOS 3.9 (PostGIS): 19248.58
        ),
        (
            "POLYGON ((50 50, 50 150, 150 150, 150 50, 50 50))",
            20,
            "'side=right endcap=flat'",
            6400.0,  # GEOS 3.9 (PostGIS): 3600.0
        ),
        (
            "LINESTRING (50 50, 150 150, 150 50)",
            100,
            "'side=both'",
            69888.089291866,
        ),
    ],
)
def test_st_buffer_style_parameters(
    eng, geom, dist, buffer_style_parameters, expected_area
):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_Area(ST_Buffer({geom_or_null(geom)}, {val_or_null(dist)}, {val_or_null(buffer_style_parameters)}))",
        expected_area,
        numeric_epsilon=eng.geography_numeric_epsilon(),
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("LINESTRING (0 0, 1 0, 1 1, 0 0)", "POLYGON ((0 0, 1 1, 1 0, 0 0))"),
        (
            "MULTILINESTRING ((0 0, 1 0, 1 1, 0 0), (2 2, 3 2, 3 3, 2 2))",
            "MULTIPOLYGON (((1 1, 1 0, 0 0, 1 1)), ((3 3, 3 2, 2 2, 3 3)))",
        ),
        (
            "POLYGON ((0 0, 1 0, 1 1, 0 0))",
            "POLYGON ((0 0, 1 1, 1 0, 0 0))",
        ),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)))",
            "POLYGON ((0 0, 1 1, 1 0, 0 0))",
        ),
    ],
)
def test_st_buildarea(eng, geom, expected):
    eng = eng.create_or_skip()
    result = f"ST_BuildArea({geom_or_null(geom)})"
    if expected is None:
        eng.assert_query_result(f"SELECT {result}", None)
    else:
        eng.assert_query_result(
            f"SELECT ST_Equals({result}, {geom_or_null(expected)})", True
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        ("LINESTRING EMPTY", "POLYGON EMPTY"),
        ("MULTILINESTRING EMPTY", "POLYGON EMPTY"),
    ],
)
def test_st_buildarea_empty_linework(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_BuildArea({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        ("POINT (0 0)", None),
        (
            "POLYGON ((0 0, 1 0, 1 1, 0 0))",
            "POLYGON ((0 0, 1 1, 1 0, 0 0))",
        ),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)))",
            "POLYGON ((0 0, 1 1, 1 0, 0 0))",
        ),
    ],
)
def test_st_buildarea_non_linework(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_BuildArea({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT (0 0)", "POINT (0 0)"),
        ("LINESTRING (0 0, 1 1)", "POINT (0.5 0.5)"),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", "POINT (0.5 0.5)"),
        ("MULTIPOINT ((0 0), (1 1))", "POINT (0.5 0.5)"),
        ("MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))", "POINT (1 1)"),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((0 0, 1 0, 1 1, 0 1, 0 0)))",
            "POINT (0.5 0.5)",
        ),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)))",
            "POINT (0.5 0.5)",
        ),
        ("POINT EMPTY", "POINT EMPTY"),
        ("LINESTRING EMPTY", "POINT EMPTY"),
        ("POLYGON EMPTY", "POINT EMPTY"),
        ("MULTIPOINT EMPTY", "POINT EMPTY"),
        ("MULTILINESTRING EMPTY", "POINT EMPTY"),
        ("MULTIPOLYGON EMPTY", "POINT EMPTY"),
        ("GEOMETRYCOLLECTION EMPTY", "POINT EMPTY"),
        ("GEOMETRYCOLLECTION (POINT EMPTY)", "POINT EMPTY"),
    ],
)
def test_st_centroid(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Centroid({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        # POINTS - Always simple (single point has no self-intersections)
        ("POINT (1 1)", True),
        ("POINT EMPTY", True),  # Empty geometry is simple
        # MULTIPOINTS
        ("MULTIPOINT (1 1, 2 2, 3 3)", True),  # Distinct points
        ("MULTIPOINT (1 1, 2 2, 1 1)", False),  # Duplicate points make it non-simple
        ("MULTIPOINT EMPTY", True),  # Empty multipoint
        # LINESTRINGS
        ("LINESTRING (0 0, 1 1)", True),  # Simple straight line
        ("LINESTRING (0 0, 1 1, 2 2)", True),  # Simple line, collinear points
        ("LINESTRING (0 0, 1 1, 0 1, 1 0)", False),  # Self-intersecting (bowtie shape)
        ("LINESTRING(1 1,2 2,2 3.5,1 3,1 2,2 1)", False),  # Complex self-intersection
        (
            "LINESTRING (0 0, 1 1, 0 0)",
            False,
        ),  # Closed loop with repeated start/end but intersects at interior
        ("LINESTRING (0 0, 1 1, 1 0, 0 0)", True),  # Simple closed ring (triangle)
        ("LINESTRING EMPTY", True),  # Empty linestring
        # POLYGONS
        ("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))", True),  # Simple rectangle
        (
            "POLYGON ((0 0, 1 1, 0 1, 1 0, 0 0))",
            False,
        ),  # Bowtie polygon - self-intersecting
        (
            "POLYGON((1 2, 3 4, 5 6, 1 2))",
            False,
        ),  # Degenerate polygon - zero-area Triangle
        (
            "POLYGON((0 0, 2 0, 1 1, 2 2, 0 2, 1 1, 0 0))",
            False,
        ),  # Star shape with self-intersection
        (
            "POLYGON ((0 0, 3 0, 3 3, 0 3, 0 0), (1 1, 2 1, 2 2, 1 2, 1 1))",
            True,
        ),  # Polygon with hole, valid
        (
            "POLYGON ((0 0, 3 0, 3 3, 0 3, 0 0), (1 1, 0 2, 2 2, 1 1))",
            True,
        ),  # Valid OGC Polygon (is also considered 'Simple' by OGC standard)
        # MULTILINESTRINGS
        (
            "MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))",
            True,
        ),  # Touching at endpoints only
        ("MULTILINESTRING ((0 0, 2 2), (0 2, 2 0))", False),  # Lines cross in middle
        ("MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))", True),  # Disjoint lines
        (
            "MULTILINESTRING ((0 0, 1 1, 2 2), (2 2, 3 3))",
            True,
        ),  # Connected at endpoint
        (
            "MULTILINESTRING ((0 0, 2 0, 2 2, 0 2, 0 0), (1 1, 3 1, 3 3, 1 3, 1 1))",
            False,
        ),  # Not simple: The two rings overlap and intersect (2 1), violating the MULTILINESTRING simplicity rule.
        ("MULTILINESTRING ((0 0, 2 2), (1 0, 1 2))", False),  # Lines intersect at (1,1)
        ("MULTILINESTRING EMPTY", True),  # Empty multilinestring
        # MULTIPOLYGONS
        ("MULTIPOLYGON (((0 0, 0 1, 1 1, 1 0, 0 0)))", True),  # Single simple polygon
        (
            "MULTIPOLYGON (((0 0, 0 2, 2 2, 2 0, 0 0)), ((3 0, 3 2, 5 2, 5 0, 3 0)))",
            True,
        ),  # Two disjoint polygons
        (
            "MULTIPOLYGON (((0 0, 0 2, 2 2, 2 0, 0 0)), ((1 1, 1 3, 3 3, 3 1, 1 1)))",
            True,
        ),  # Touching at point
        (
            "MULTIPOLYGON (((0 0, 0 3, 3 3, 3 0, 0 0)), ((1 1, 1 2, 2 2, 2 1, 1 1)))",
            True,
        ),  # One inside another (donut)
        (
            "MULTIPOLYGON (((0 0, 0 2, 2 2, 2 0, 0 0)), ((0 0, 0 1, 1 1, 1 0, 0 0)))",
            True,
        ),  # Simple: The boundaries do not cross
        ("MULTIPOLYGON EMPTY", True),  # Empty multipolygon
        # GEOMETRYCOLLECTIONS
        (
            "GEOMETRYCOLLECTION (POINT (1 1), LINESTRING (0 0, 1 1))",
            True,
        ),  # Simple components
        (
            "GEOMETRYCOLLECTION (LINESTRING (0 0, 2 2), LINESTRING (0 2, 2 0))",
            True,
        ),
        ("GEOMETRYCOLLECTION EMPTY", True),  # Empty collection
        # EDGE CASES
        ("POINT (1 1)", True),  # Repeated for completeness
        (
            "LINESTRING (1 1, 1 1)",
            True,
        ),  # Simple: Start and end points are the only intersecting points.
        (
            "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0), (0.2 0.2, 0.2 0.8, 0.8 0.8, 0.8 0.2, 0.2 0.2))",
            True,
        ),  # Proper hole
        (
            "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0), (0.5 0.5, 1.5 0.5, 1.5 1.5, 0.5 1.5, 0.5 0.5))",
            True,
        ),  # Another valid hole
        (
            "LINESTRING (0 0, 1 0, 1 1, 0 1, 0.5 1, 0.5 0)",
            False,
        ),  # Self-touching at non-endpoint
    ],
)
def test_st_issimple(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_IsSimple({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT (0 0)", True),
        ("POINT EMPTY", True),
        ("LINESTRING (0 0, 1 1)", True),
        ("LINESTRING (0 0, 1 1, 1 0, 0 1)", True),
        (
            "MULTILINESTRING ((0 0, 1 1), (0 0, 1 1, 1 0, 0 1))",
            True,
        ),
        ("LINESTRING EMPTY", True),
        # Invalid LineStrings
        ("LINESTRING (0 0, 0 0)", False),  # Degenerate - both points identical
        ("LINESTRING (0 0, 0 0, 0 0)", False),  # All points identical
        # Invalid MultiLineStrings
        ("MULTILINESTRING ((0 0, 0 0), (1 1, 2 2))", False),  # Degenerate component
        (
            "MULTILINESTRING ((0 0, 0 0), (1 1, 1 1))",
            False,
        ),  # Multiple degenerate components
        ("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))", True),
        ("POLYGON EMPTY", True),
        ("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))", True),
        # Invalid Polygons
        # Self-intersecting polygon (bowtie)
        ("POLYGON ((0 0, 1 1, 0 1, 1 0, 0 0))", False),
        # Inner ring shares an edge with the outer ring
        ("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (0 0, 0 1, 1 1, 1 0, 0 0))", False),
        # Self-intersecting polygon (figure-8)
        ("POLYGON((0 0, 2 0, 1 1, 2 2, 0 2, 1 1, 0 0))", False),
        # Inner ring touches the outer ring at a point
        (
            "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (1 10, 1 9, 2 9, 2 10, 1 10))",
            False,
        ),
        # Overlapping polygons in a multipolygon
        (
            "MULTIPOLYGON (((0 0, 2 0, 2 2, 0 2, 0 0)), ((1 1, 3 1, 3 3, 1 3, 1 1)))",
            False,
        ),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((2 2, 3 2, 3 3, 2 3, 2 2)))",
            True,
        ),
        # Geometry collection with an invalid polygon
        ("GEOMETRYCOLLECTION (POLYGON ((0 0, 1 1, 0 1, 1 0, 0 0)))", False),
        ("GEOMETRYCOLLECTION (POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))", True),
    ],
)
def test_st_isvalid(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_IsValid({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "pctconvex", "expected"),
    [
        (None, None, None),
        ("POINT EMPTY", 0.2, "POLYGON EMPTY"),
        ("POINT (2.5 3.1)", 0.1, "POINT (2.5 3.1)"),
        ("LINESTRING EMPTY", 0.3, "POLYGON EMPTY"),
        (
            "LINESTRING (50 50, 150 150, 150 50)",
            0.1,
            "POLYGON ((50 50, 150 150, 150 50, 50 50))",
        ),
        (
            "LINESTRING (100 150, 50 60, 70 80, 160 170)",
            0.3,
            "POLYGON ((70 80, 50 60, 100 150, 160 170, 70 80))",
        ),
        ("POLYGON EMPTY", 0.3, "POLYGON EMPTY"),
        (
            "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))",
            0.1,
            "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))",
        ),
        ("MULTIPOINT EMPTY", 0.3, "POLYGON EMPTY"),
        (
            "MULTIPOINT ((0 0), (10 0), (0 10), (10 10), (5 5))",
            1.0,
            "POLYGON ((0 0, 0 10, 10 10, 10 0, 0 0))",
        ),
        (
            "MULTIPOINT ((0 0), (12 0), (11 11), (0 10), (2 2), (9 3), (7 8), (3 7))",
            0.1,
            "POLYGON ((2 2, 0 0, 0 10, 3 7, 7 8, 11 11, 9 3, 12 0, 2 2))",
        ),
        (
            "GEOMETRYCOLLECTION(POINT(40 10),LINESTRING(10 10,20 20,10 40),POLYGON((40 40,20 45,45 30,40 40)))",
            0.1,
            "POLYGON ((20 20, 10 40, 20 45, 40 40, 45 30, 40 10, 10 10, 20 20))",
        ),
    ],
)
def test_st_concavehull(eng, geom, pctconvex, expected):
    eng = eng.create_or_skip()
    if expected is None:
        eng.assert_query_result(
            f"SELECT ST_ConcaveHull({geom_or_null(geom)}, {val_or_null(pctconvex)})",
            expected,
        )
    elif "EMPTY" in expected.upper():
        eng.assert_query_result(
            f"SELECT ST_IsEmpty(ST_ConcaveHull({geom_or_null(geom)}, {val_or_null(pctconvex)}))",
            True,
        )
    else:
        eng.assert_query_result(
            f"SELECT ST_Equals(ST_ConcaveHull({geom_or_null(geom)}, {val_or_null(pctconvex)}), {geom_or_null(expected)})",
            True,
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "pctconvex", "allow_holes", "expected"),
    [
        (None, None, None, None),
        ("POINT EMPTY", 0.1, True, "POLYGON EMPTY"),
        ("POINT (2.5 3.1)", 0.1, True, "POINT (2.5 3.1)"),
        ("LINESTRING EMPTY", 0.2, True, "POLYGON EMPTY"),
        (
            "LINESTRING (100 150, 50 60, 70 80, 160 170)",
            0.2,
            True,
            "POLYGON ((50 60, 100 150, 160 170, 70 80, 50 60))",
        ),
        # The following cases are the remaining ones from the Rust example
        (
            "LINESTRING (100 150, 50 60, 70 80, 160 170)",
            0.2,
            False,
            "POLYGON ((70 80, 50 60, 100 150, 160 170, 70 80))",
        ),
        (
            "POLYGON ((70 80, 50 60, 100 150, 160 170, 70 80))",
            0.2,
            False,
            "POLYGON ((70 80, 50 60, 100 150, 160 170, 70 80))",
        ),
        (
            "POLYGON ((70 80, 50 60, 100 150, 160 170, 70 80))",
            0.2,
            True,
            "POLYGON ((70 80, 50 60, 100 150, 160 170, 70 80))",
        ),
        ("MULTIPOINT EMPTY", 0.2, False, "POLYGON EMPTY"),
        (
            "MULTIPOINT ((10 40), (40 30), (20 20), (30 10))",
            0.1,
            True,
            "POLYGON ((40 30, 30 10, 20 20, 10 40, 40 30))",
        ),
        (
            "MULTIPOINT ((10 40), (40 30), (20 20), (30 10))",
            0.1,
            False,
            "POLYGON ((20 20, 10 40, 40 30, 30 10, 20 20))",
        ),
        ("MULTILINESTRING EMPTY", 0.1, False, "POLYGON EMPTY"),
        (
            "MULTILINESTRING ((10 10, 20 20, 10 40), (40 40, 30 30, 40 20, 30 10))",
            0.1,
            True,
            "POLYGON ((30 30, 40 40, 40 20, 30 10, 10 10, 20 20, 10 40, 30 30))",
        ),
        (
            "MULTILINESTRING ((10 10, 20 20, 10 40), (40 40, 30 30, 40 20, 30 10))",
            0.1,
            False,
            "POLYGON ((20 20, 10 40, 30 30, 40 40, 40 20, 30 10, 10 10, 20 20))",
        ),
        ("GEOMETRYCOLLECTION EMPTY", 0.1, True, "POLYGON EMPTY"),
        (
            "GEOMETRYCOLLECTION (MULTIPOINT((1 1), (3 3)), POINT(5 6), LINESTRING(4 5, 5 6))",
            0.1,
            True,
            "POLYGON ((1 1, 4 5, 5 6, 3 3, 1 1))",
        ),
        (
            "GEOMETRYCOLLECTION (MULTIPOINT((1 1), (3 3)), POINT(5 6), LINESTRING(4 5, 5 6))",
            0.1,
            False,
            "POLYGON ((3 3, 1 1, 4 5, 5 6, 3 3))",
        ),
    ],
)
def test_st_concavehull_allow_holes(eng, geom, pctconvex, allow_holes, expected):
    eng = eng.create_or_skip()
    if expected is None:
        eng.assert_query_result(
            f"SELECT ST_ConcaveHull({geom_or_null(geom)}, {val_or_null(pctconvex)})",
            expected,
        )
    elif "EMPTY" in expected.upper():
        eng.assert_query_result(
            f"SELECT ST_IsEmpty(ST_ConcaveHull({geom_or_null(geom)}, {val_or_null(pctconvex)}, {val_or_null(allow_holes)}))",
            True,
        )
    else:
        eng.assert_query_result(
            f"SELECT ST_Equals(ST_ConcaveHull({geom_or_null(geom)}, {val_or_null(pctconvex)}, {val_or_null(allow_holes)}), {geom_or_null(expected)})",
            True,
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT (0 0)", "POINT (0 0)"),
        ("MULTIPOINT (0 0, 1 1)", "LINESTRING (0 0, 1 1)"),
        ("MULTIPOINT (0 0, 1 1, 1 0)", "POLYGON ((0 0, 1 1, 1 0, 0 0))"),
        ("MULTIPOINT (0 0, 1 1, 1 0, 0.5 0.25)", "POLYGON ((0 0, 1 1, 1 0, 0 0))"),
    ],
)
def test_st_convexhull(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_ConvexHull({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT (0 0)", "POINT (0 0)"),
        ("POINT EMPTY", "POINT EMPTY"),
        ("LINESTRING (0 0, 1 1, 2 2)", "LINESTRING (0 0, 1 1, 2 2)"),
        ("LINESTRING EMPTY", "LINESTRING EMPTY"),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))"),
        ("MULTIPOINT ((0 0), (1 1), (2 2))", "MULTIPOINT (0 0, 1 1, 2 2)"),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((1 0, 2 0, 2 1, 1 1, 1 0)))",
            "POLYGON ((0 0, 0 1, 1 1, 2 1, 2 0, 1 0, 0 0))",
        ),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((2 2, 3 2, 3 3, 2 3, 2 2)))",
            "MULTIPOLYGON (((0 1, 1 1, 1 0, 0 0, 0 1)), ((2 3, 3 3, 3 2, 2 2, 2 3)))",
        ),
        (
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), POLYGON ((1 0, 2 0, 2 1, 1 1, 1 0)))",
            "POLYGON ((0 0, 0 1, 1 1, 2 1, 2 0, 1 0, 0 0))",
        ),
    ],
)
def test_st_unaryunion(eng, geom, expected):
    eng = eng.create_or_skip()

    if expected is None:
        eng.assert_query_result(f"SELECT ST_UnaryUnion({geom_or_null(geom)})", expected)
    elif "EMPTY" in expected.upper():
        eng.assert_query_result(
            f"SELECT ST_IsEmpty(ST_UnaryUnion({geom_or_null(geom)}))", True
        )
    else:
        eng.assert_query_result(
            f"SELECT ST_Equals(ST_UnaryUnion({geom_or_null(geom)}), {geom_or_null(expected)})",
            True,
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        ("POINT M EMPTY", "POINT M EMPTY"),
        ("POINT Z EMPTY", "POINT Z EMPTY"),
        ("POINT ZM EMPTY", "POINT ZM EMPTY"),
        ("POINT M (0 1 2)", "POINT M(0 1 2)"),
        ("POINT Z (0 0 0)", "POINT Z(0 0 0)"),
        ("POINT ZM (1 2 3 4)", "POINT ZM(1 2 3 4)"),
        ("LINESTRING Z (0 0 0, 1 1 1)", "LINESTRING Z(0 0 0,1 1 1)"),
        ("LINESTRING ZM (0 0 1 2, 1 1 3 4)", "LINESTRING ZM(0 0 1 2,1 1 3 4)"),
        (
            "POLYGON Z ((0 0 10, 4 0 10, 4 4 10, 0 4 10, 0 0 10))",
            "POLYGON Z((0 0 10,4 0 10,4 4 10,0 4 10,0 0 10))",
        ),
        (
            "POLYGON ZM ((0 0 10 1, 4 0 10 2, 4 4 10 3, 0 4 10 4, 0 0 10 5))",
            "POLYGON ZM((0 0 10 1,4 0 10 2,4 4 10 3,0 4 10 4,0 0 10 5))",
        ),
        ("MULTIPOINT Z ((0 0 0), (1 1 1))", "MULTIPOINT Z((0 0 0),(1 1 1))"),
        ("MULTIPOINT ZM ((0 0 1 2), (1 1 3 4))", "MULTIPOINT ZM((0 0 1 2),(1 1 3 4))"),
        # Polygons overlap, so it's reduced to a single one
        (
            "MULTIPOLYGON Z (((0 0 10, 4 0 10, 4 4 10, 0 4 10, 0 0 10)), ((1 1 5, 1 2 5, 2 2 5, 2 1 5, 1 1 5)))",
            "POLYGON Z((0 4 10,4 4 10,4 0 10,0 0 10,0 4 10))",
        ),
        ("GEOMETRYCOLLECTION Z EMPTY", "GEOMETRYCOLLECTION Z EMPTY"),
        ("GEOMETRYCOLLECTION ZM EMPTY", "GEOMETRYCOLLECTION ZM EMPTY"),
        (
            "GEOMETRYCOLLECTION Z(POINT Z(1 2 3), LINESTRING Z(0 0 0,1 1 1))",
            "GEOMETRYCOLLECTION Z(POINT Z(1 2 3),LINESTRING Z(0 0 0,1 1 1))",
        ),
        # dimension specified on nested geometries, but not outer geometrycollection
        (
            "GEOMETRYCOLLECTION (POINT Z(1 2 3), LINESTRING Z(0 0 0,1 1 1))",
            "GEOMETRYCOLLECTION Z(POINT Z(1 2 3),LINESTRING Z(0 0 0,1 1 1))",
        ),
        # Skipping GeometryCollection ZM tests because geos unary_union() doesn't seem to work properly for them yet.
    ],
)
def test_st_unaryunion_zm(eng, geom, expected):
    is_postgis = eng == PostGIS
    eng = eng.create_or_skip()
    if "EMPTY" in expected.upper():
        eng.assert_query_result(
            f"SELECT ST_IsEmpty(ST_UnaryUnion({geom_or_null(geom)}))", True
        )
    elif is_postgis and ("M(" in expected or "M (" in expected):
        pytest.skip("PostGIS doesn't support M dimensions")
    elif geom.startswith("MULTIPOLYGON Z "):
        # Compare the dissolved polygon including Z, allowing its ring to rotate.
        eng.assert_query_result(
            f"SELECT ST_AsBinary(ST_Normalize(ST_UnaryUnion({geom_or_null(geom)}))) = "
            f"ST_AsBinary(ST_Normalize({geom_or_null(expected)}))",
            True,
        )
    else:
        # Test for exact string equality
        # Remove all spaces from both the actual and expected results to ignore formatting differences
        eng.assert_query_result(
            f"SELECT replace(ST_AsText(ST_UnaryUnion({geom_or_null(geom)})), ' ', '')",
            expected.replace(" ", ""),
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
def test_st_makeline(eng):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        "SELECT ST_MakeLine(ST_Point(0, 1), ST_Point(2, 3))", "LINESTRING (0 1, 2 3)"
    )

    eng.assert_query_result(
        "SELECT ST_MakeLine(ST_Point(0, 1), ST_GeomFromText('LINESTRING (0 1, 2 3)'))",
        "LINESTRING (0 1, 2 3)",
    )

    eng.assert_query_result(
        "SELECT ST_MakeLine(ST_Point(0, 1), ST_GeomFromText('LINESTRING (2 3, 4 5)'))",
        "LINESTRING (0 1, 2 3, 4 5)",
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", 0),
        ("LINESTRING EMPTY", 1),
        ("POLYGON EMPTY", 2),
        ("MULTIPOINT EMPTY", 0),
        ("MULTILINESTRING EMPTY", 1),
        ("MULTIPOLYGON EMPTY", 2),
        ("GEOMETRYCOLLECTION EMPTY", 0),
        ("POINT (0 0)", 0),
        ("LINESTRING (0 0, 1 1)", 1),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 2),
        ("MULTIPOINT ((0 0), (1 1))", 0),
        ("MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))", 1),
        ("MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((0 0, 1 0, 1 1, 0 1, 0 0)))", 2),
        # Ensure GeometryCollections with different nested geometries are handled correctly
        ("GEOMETRYCOLLECTION (POINT (0 0))", 0),
        ("GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1))", 1),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)))",
            2,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), GEOMETRYCOLLECTION (LINESTRING (0 0, 1 1)))",
            1,
        ),
        ("POINT Z (0 0 0)", 0),
        ("POINT ZM (0 0 0 0)", 0),
    ],
)
def test_st_dimension(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Dimension({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT ZM (1 2 3 4)", "GEOMETRYCOLLECTION ZM (POINT ZM (1 2 3 4))"),
        ("POINT EMPTY", "GEOMETRYCOLLECTION (POINT EMPTY)"),
        ("LINESTRING EMPTY", "GEOMETRYCOLLECTION (LINESTRING EMPTY)"),
        ("POLYGON EMPTY", "GEOMETRYCOLLECTION (POLYGON EMPTY)"),
        ("MULTIPOINT Z EMPTY", "GEOMETRYCOLLECTION Z EMPTY"),
        (
            "MULTIPOINT M ((3 4 5), (1 2 3))",
            "GEOMETRYCOLLECTION M (POINT M (3 4 5), POINT M (1 2 3))",
        ),
        (
            "MULTILINESTRING (EMPTY, (1 2, 3 4))",
            "GEOMETRYCOLLECTION (LINESTRING EMPTY, LINESTRING (1 2, 3 4))",
        ),
        (
            "MULTIPOLYGON (((0 0, 1 0, 0 1, 0 0)))",
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 1 0, 0 1, 0 0)))",
        ),
        (
            "GEOMETRYCOLLECTION (MULTIPOINT ((1 2), (3 4)), GEOMETRYCOLLECTION EMPTY)",
            "GEOMETRYCOLLECTION (MULTIPOINT ((1 2), (3 4)), GEOMETRYCOLLECTION EMPTY)",
        ),
    ],
)
def test_st_forcecollection(eng, geom, expected):
    eng = eng.create_or_skip()
    # PostGIS WKB serialization collapses collections containing only empty members.
    # Compare WKT inside each engine so the number and types of members are visible.
    eng.assert_query_result(
        f"SELECT ST_AsText(ST_ForceCollection({geom_or_null(geom)})) "
        f"IS NOT DISTINCT FROM ST_AsText({geom_or_null(expected)}::geometry)",
        True,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize("function", ["ST_ForceCollection", "ST_ShiftLongitude"])
def test_collection_and_longitude_preserve_srid(eng, function):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"""
        SELECT ST_SRID({function}(ST_SetSRID(ST_Point(-10, 5), srid)))
        FROM (VALUES (4269), (4326)) AS t(srid) ORDER BY srid
        """,
        [("4269",), ("4326",)],
    )


@pytest.mark.parametrize(
    "wkt",
    [
        "POINT (1 2)",
        "POINT EMPTY",
        "LINESTRING (1 1, 2 2)",
        "POLYGON ((1 1, 2 2, 2 1, 1 1))",
        "MULTIPOINT (0 1, 1 2)",
        "MULTIPOINT EMPTY",
        "MULTILINESTRING ((1 1, 2 2), EMPTY, (3 3, 4 4))",
        "MULTIPOLYGON (((1 1, 2 2, 2 1, 1 1)), EMPTY, ((3 3, 4 4, 4 3, 3 3)))",
        "GEOMETRYCOLLECTION (POINT (1 2), GEOMETRYCOLLECTION (MULTILINESTRING ((1 1, 2 2), EMPTY, (3 3, 4 4)), LINESTRING (1 1, 2 2)))",
        "GEOMETRYCOLLECTION EMPTY",
        "MULTIPOINT Z ((0 1 2), (1 2 3))",
    ],
)
def test_st_geometries(wkt):
    # A geometry's direct members, one level deep, as shapely.get_parts gives
    # them: a nested collection is a member, where ST_Dump recurses into it.
    eng = SedonaDB.create_or_skip()
    table = eng.con.sql(
        f"SELECT ST_Geometries({geom_or_null(wkt)}) AS g"
    ).to_arrow_table()
    members = table.column("g").to_pylist()[0]
    expected = shapely.get_parts(shapely.from_wkt(wkt))
    assert [shapely.from_wkb(m).wkt for m in members] == [g.wkt for g in expected]


def test_st_geometries_null():
    eng = SedonaDB.create_or_skip()
    table = eng.con.sql("SELECT ST_Geometries(NULL) AS g").to_arrow_table()
    assert table.column("g").to_pylist() == [None]


@pytest.mark.parametrize(
    ("constructor", "expected"),
    [
        ("ST_SetSRID(ST_GeomFromText('MULTIPOINT (0 1, 1 2)'), 3857)", {"crs"}),
        ("ST_GeogFromWKT('MULTIPOINT (0 1, 1 2)')", {"crs", "edges"}),
    ],
)
def test_st_geometries_members_keep_the_input_type(constructor, expected):
    # Each list item has the input's spatial type: its CRS, and for
    # geography its spherical edges.
    eng = SedonaDB.create_or_skip()
    df = eng.con.sql(
        f"SELECT {constructor} AS g, ST_Geometries({constructor}) AS parts"
    )
    schema = pa.schema(df.schema)
    item_name, item_meta = _extension(schema.field("parts").type.value_field)
    input_name, input_meta = _extension(schema.field("g"))
    assert item_name == input_name == "geoarrow.wkb"
    assert expected <= set(item_meta)
    assert item_meta == input_meta


@pytest.mark.parametrize("constructor", ["ST_GeomFromText", "ST_GeogFromWKT"])
@pytest.mark.parametrize(
    ("function", "member"), [("ST_Geometries", "part"), ("ST_Dump", "part.geom")]
)
def test_geometry_list_item_crs(constructor, function, member):
    # A CRS column produces item_crs inputs. Unnested members must retain that
    # CRS and their spatial metadata so other geometry functions can use them.
    con = sedonadb.connect()
    result = con.sql(
        f"""
        WITH input AS (
            SELECT ST_SetSRID({constructor}(wkt), srid) AS geom
            FROM (VALUES
                ('MULTIPOINT (1 2, 3 4)', 4326),
                ('POINT (5 6)', 4269),
                ('POINT (7 8)', 0)
            ) AS t(wkt, srid)
        ), parts AS (
            SELECT UNNEST({function}(geom)) AS part FROM input
        )
        SELECT ST_AsText({member}) AS wkt, ST_SRID({member}) AS srid
        FROM parts ORDER BY wkt
        """
    ).to_arrow_table()
    assert result.to_pydict() == {
        "wkt": ["POINT (1 2)", "POINT (3 4)", "POINT (5 6)", "POINT (7 8)"],
        "srid": [4326, 4326, 4269, 0],
    }


def _extension(field):
    """A field's extension name and metadata, whether or not the extension
    type is registered with pyarrow (geoarrow-pyarrow registers it)."""
    if isinstance(field.type, pa.ExtensionType):
        serialized = field.type.__arrow_ext_serialize__() or b"{}"
        return field.type.extension_name, json.loads(serialized)
    return (
        field.metadata[b"ARROW:extension:name"].decode(),
        json.loads(field.metadata[b"ARROW:extension:metadata"]),
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
def test_st_dump(eng):
    is_postgis = eng == PostGIS
    eng = eng.create_or_skip()

    cases = [
        {"input": "POINT (1 2)", "expected": [{"path": [], "geom": "POINT (1 2)"}]},
        {
            "input": "LINESTRING (1 1, 2 2)",
            "expected": [{"path": [], "geom": "LINESTRING (1 1, 2 2)"}],
        },
        {
            "input": "POLYGON ((1 1, 2 2, 2 1, 1 1))",
            "expected": [{"path": [], "geom": "POLYGON ((1 1, 2 2, 2 1, 1 1))"}],
        },
        {
            "input": "MULTIPOINT (0 1, 1 2)",
            "expected": [
                {
                    "path": [1],
                    "geom": "POINT (0 1)",
                },
                {
                    "path": [2],
                    "geom": "POINT (1 2)",
                },
            ],
        },
        {
            "input": "MULTILINESTRING ((1 1, 2 2), EMPTY, (3 3, 4 4))",
            "expected": [
                {
                    "path": [1],
                    "geom": "LINESTRING (1 1, 2 2)",
                },
                {
                    "path": [2],
                    "geom": "LINESTRING EMPTY",
                },
                {
                    "path": [3],
                    "geom": "LINESTRING (3 3, 4 4)",
                },
            ],
        },
        {
            "input": "MULTIPOLYGON (((1 1, 2 2, 2 1, 1 1)), EMPTY, ((3 3, 4 4, 4 3, 3 3)))",
            "expected": [
                {
                    "path": [1],
                    "geom": "POLYGON ((1 1, 2 2, 2 1, 1 1))",
                },
                {
                    "path": [2],
                    "geom": "POLYGON EMPTY",
                },
                {
                    "path": [3],
                    "geom": "POLYGON ((3 3, 4 4, 4 3, 3 3))",
                },
            ],
        },
        {
            "input": "GEOMETRYCOLLECTION (POINT (1 2), MULTILINESTRING ((1 1, 2 2), EMPTY, (3 3, 4 4)), LINESTRING (1 1, 2 2))",
            "expected": [
                {
                    "path": [1],
                    "geom": "POINT (1 2)",
                },
                {
                    "path": [2, 1],
                    "geom": "LINESTRING (1 1, 2 2)",
                },
                {
                    "path": [2, 2],
                    "geom": "LINESTRING EMPTY",
                },
                {
                    "path": [2, 3],
                    "geom": "LINESTRING (3 3, 4 4)",
                },
                {
                    "path": [3],
                    "geom": "LINESTRING (1 1, 2 2)",
                },
            ],
        },
        {
            "input": "GEOMETRYCOLLECTION (POINT (1 2), GEOMETRYCOLLECTION (MULTILINESTRING ((1 1, 2 2), EMPTY, (3 3, 4 4)), LINESTRING (1 1, 2 2)))",
            "expected": [
                {
                    "path": [1],
                    "geom": "POINT (1 2)",
                },
                {
                    "path": [2, 1, 1],
                    "geom": "LINESTRING (1 1, 2 2)",
                },
                {
                    "path": [2, 1, 2],
                    "geom": "LINESTRING EMPTY",
                },
                {
                    "path": [2, 1, 3],
                    "geom": "LINESTRING (3 3, 4 4)",
                },
                {
                    "path": [2, 2],
                    "geom": "LINESTRING (1 1, 2 2)",
                },
            ],
        },
    ]

    for case in cases:
        if is_postgis:
            result = eng.execute_and_collect(
                f"SELECT ST_Dump({geom_or_null(case['input'])})"
            )
        else:
            result = eng.execute_and_collect(
                f"SELECT unnest(ST_Dump({geom_or_null(case['input'])}))"
            )
        df = eng.result_to_pandas(result)

        for i in df.index:
            actual = df.iat[i, 0]
            expected = case["expected"][i]
            assert list(actual.keys()) == ["path", "geom"]
            if actual["path"].size == 0:
                assert len(expected["path"]) == 0
            else:
                actual["path"] == expected["path"]
            assert actual["geom"] == shapely.from_wkt(expected["geom"]).wkb


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("LINESTRING EMPTY", "GEOMETRYCOLLECTION EMPTY"),
        ("POLYGON EMPTY", "GEOMETRYCOLLECTION EMPTY"),
        (
            "LINESTRING (0 0, 1 0, 0.5 1)",
            "GEOMETRYCOLLECTION (POLYGON ((0.5 1, 0 0, 1 0, 0.5 1)))",
        ),
        (
            "POLYGON ((0 0, 1 0, 0.5 1, 0 0))",
            "GEOMETRYCOLLECTION (POLYGON ((0.5 1, 0 0, 1 0, 0.5 1)))",
        ),
        (
            "MULTIPOINT ((0 0), (1 0), (0.5 1))",
            "GEOMETRYCOLLECTION (POLYGON ((0.5 1, 0 0, 1 0, 0.5 1)))",
        ),
    ],
)
def test_st_delaunaytriangles(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_DelaunayTriangles({geom_or_null(geom)})", expected
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "tolerance", "expected"),
    [
        (None, None, None),
        (
            "MULTIPOINT ((0 0), (1 0), (0.5 1))",
            0.0,
            "GEOMETRYCOLLECTION (POLYGON ((0.5 1, 0 0, 1 0, 0.5 1)))",
        ),
        (
            "MULTIPOINT ((0 0), (0.001 0), (1 0), (0.5 1))",
            1.0,
            "GEOMETRYCOLLECTION (POLYGON ((0.5 1, 0 0, 1 0, 0.5 1)))",
        ),
    ],
)
def test_st_delaunaytriangles_tolerance(eng, geom, tolerance, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_DelaunayTriangles({geom_or_null(geom)}, {val_or_null(tolerance)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "only_edges", "expected"),
    [
        (None, False, None),
        (
            "MULTIPOINT ((0 0), (1 0), (0.5 1))",
            False,
            "GEOMETRYCOLLECTION (POLYGON ((0.5 1, 0 0, 1 0, 0.5 1)))",
        ),
        (
            "MULTIPOINT ((0 0), (1 0), (0.5 1))",
            True,
            "MULTILINESTRING ((0.5 1, 1 0), (0 0, 0.5 1), (0 0, 1 0))",
        ),
    ],
)
def test_st_delaunaytriangles_flags(eng, geom, only_edges, expected):
    eng = eng.create_or_skip()
    flag = 1 if only_edges else 0
    eng.assert_query_result(
        f"SELECT ST_DelaunayTriangles({geom_or_null(geom)}, 0.0, {flag})", expected
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", "POINT EMPTY"),
        ("POLYGON EMPTY", "POLYGON EMPTY"),
        ("LINESTRING EMPTY", "LINESTRING EMPTY"),
        ("MULTIPOINT EMPTY", "MULTIPOINT EMPTY"),
        ("MULTILINESTRING EMPTY", "MULTILINESTRING EMPTY"),
        ("MULTIPOLYGON EMPTY", "MULTIPOLYGON EMPTY"),
        ("GEOMETRYCOLLECTION EMPTY", "GEOMETRYCOLLECTION EMPTY"),
        ("POINT (0 0)", "POINT (0 0)"),
        ("LINESTRING (0 0, 1 1)", "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))"),
        ("LINESTRING (0 0, 0 1)", "LINESTRING (0 0, 0 1)"),
        ("MULTIPOINT ((0 0), (1 1))", "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))"),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1), POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
            "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))",
        ),
    ],
)
def test_st_envelope(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Envelope({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        # Both engines return LINESTRING EMPTY for POLYGON EMPTY, not NULL
        ("POLYGON EMPTY", "LINESTRING EMPTY"),
        ("LINESTRING EMPTY", None),
        (
            "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
            "LINESTRING (0 0, 1 0, 1 1, 0 1, 0 0)",
        ),
        (
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))",
            "LINESTRING (0 0, 4 0, 4 4, 0 4, 0 0)",
        ),
        ("POINT (0 0)", None),
        ("LINESTRING (0 0, 1 1)", None),
        ("MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)))", None),
    ],
)
def test_st_exteriorring(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_ExteriorRing({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", "POINT EMPTY"),
        ("POLYGON EMPTY", "POLYGON EMPTY"),
        ("LINESTRING EMPTY", "LINESTRING EMPTY"),
        ("MULTIPOINT EMPTY", "MULTIPOINT EMPTY"),
        ("MULTILINESTRING EMPTY", "MULTILINESTRING EMPTY"),
        ("MULTIPOLYGON EMPTY", "MULTIPOLYGON EMPTY"),
        ("GEOMETRYCOLLECTION EMPTY", "GEOMETRYCOLLECTION EMPTY"),
        ("POINT (0 1)", "POINT (1 0)"),
        ("LINESTRING (0 1, 2 3)", "LINESTRING (1 0, 3 2)"),
        ("MULTIPOINT (0 1, 2 3)", "MULTIPOINT (1 0, 3 2)"),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
            "GEOMETRYCOLLECTION (POINT (2 1), LINESTRING (4 3, 6 5), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)))",
        ),
    ],
)
def test_st_flipcoordinates(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_FlipCoordinates({geom_or_null(geom)})", expected
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected_2d", "expected_3d"),
    [
        (None, None, None),
        ("POINT EMPTY", "POINT EMPTY", "POINT Z EMPTY"),
        ("POLYGON EMPTY", "POLYGON EMPTY", "POLYGON Z EMPTY"),
        ("LINESTRING EMPTY", "LINESTRING EMPTY", "LINESTRING Z EMPTY"),
        ("MULTIPOINT EMPTY", "MULTIPOINT EMPTY", "MULTIPOINT Z EMPTY"),
        ("MULTILINESTRING EMPTY", "MULTILINESTRING EMPTY", "MULTILINESTRING Z EMPTY"),
        ("MULTIPOLYGON EMPTY", "MULTIPOLYGON EMPTY", "MULTIPOLYGON Z EMPTY"),
        (
            "GEOMETRYCOLLECTION EMPTY",
            "GEOMETRYCOLLECTION EMPTY",
            "GEOMETRYCOLLECTION Z EMPTY",
        ),
        ("POINT (0 1)", "POINT (0 1)", "POINT Z (0 1 5)"),
        (
            "LINESTRING (0 1, 2 3)",
            "LINESTRING (0 1, 2 3)",
            "LINESTRING Z (0 1 5, 2 3 5)",
        ),
        (
            "MULTIPOINT (0 1, 2 3)",
            "MULTIPOINT (0 1, 2 3)",
            "MULTIPOINT Z (0 1 5, 2 3 5)",
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
            "GEOMETRYCOLLECTION Z (POINT Z (1 2 5), LINESTRING Z (3 4 5, 5 6 5), POLYGON Z ((0 0 5, 0 1 5, 1 1 5, 1 0 5, 0 0 5)))",
        ),
    ],
)
def test_st_force_dim(eng, geom, expected_2d, expected_3d):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Force2D({geom_or_null(geom)})", expected_2d)
    eng.assert_query_result(f"SELECT ST_Force3D({geom_or_null(geom)}, 5)", expected_3d)


@pytest.mark.parametrize("eng", [SedonaDB])
def test_st_force3dz_alias(eng):
    eng = eng.create_or_skip()
    eng.assert_query_result("SELECT ST_Force3DZ(ST_Point(1, 2), 3)", "POINT Z (1 2 3)")


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "m", "expected_without_m", "expected_with_m"),
    [
        (None, 5, None, None),
        (
            "POINT EMPTY",
            5,
            "POINT M EMPTY",
            "POINT M EMPTY",
        ),
        ("POINT (0 1)", 5, "POINT M (0 1 0)", "POINT M (0 1 5)"),
        ("POINT Z (0 1 2)", 5, "POINT M (0 1 0)", "POINT M (0 1 5)"),
        ("POINT M (0 1 3)", 5, "POINT M (0 1 3)", "POINT M (0 1 3)"),
        ("POINT ZM (0 1 2 3)", 5, "POINT M (0 1 3)", "POINT M (0 1 3)"),
        ("POINT (0 1)", None, "POINT M (0 1 0)", None),
    ],
)
def test_st_force3dm(eng, geom, m, expected_without_m, expected_with_m):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_Force3DM({geom_or_null(geom)})", expected_without_m
    )
    eng.assert_query_result(
        f"SELECT ST_Force3DM({geom_or_null(geom)}, {val_or_null(m)})", expected_with_m
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "z", "m", "expected_without_defaults", "expected_with_defaults"),
    [
        (None, 5, 7, None, None),
        (
            "POINT EMPTY",
            5,
            7,
            "POINT ZM EMPTY",
            "POINT ZM EMPTY",
        ),
        ("POINT (0 1)", 5, 7, "POINT ZM (0 1 0 0)", "POINT ZM (0 1 5 7)"),
        ("POINT Z (0 1 2)", 5, 7, "POINT ZM (0 1 2 0)", "POINT ZM (0 1 2 7)"),
        ("POINT M (0 1 3)", 5, 7, "POINT ZM (0 1 0 3)", "POINT ZM (0 1 5 3)"),
        ("POINT ZM (0 1 2 3)", 5, 7, "POINT ZM (0 1 2 3)", "POINT ZM (0 1 2 3)"),
        ("POINT (0 1)", None, 7, "POINT ZM (0 1 0 0)", None),
        ("POINT (0 1)", 5, None, "POINT ZM (0 1 0 0)", None),
    ],
)
def test_st_force4d(eng, geom, z, m, expected_without_defaults, expected_with_defaults):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_Force4D({geom_or_null(geom)})", expected_without_defaults
    )
    eng.assert_query_result(
        f"SELECT ST_Force4D({geom_or_null(geom)}, {val_or_null(z)}, {val_or_null(m)})",
        expected_with_defaults,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", "ST_Point"),
        ("POLYGON EMPTY", "ST_Polygon"),
        ("LINESTRING EMPTY", "ST_LineString"),
        ("MULTIPOINT EMPTY", "ST_MultiPoint"),
        ("MULTILINESTRING EMPTY", "ST_MultiLineString"),
        ("MULTIPOLYGON EMPTY", "ST_MultiPolygon"),
        ("GEOMETRYCOLLECTION EMPTY", "ST_GeometryCollection"),
        ("POINT (0 0)", "ST_Point"),
        ("LINESTRING (0 0, 1 1)", "ST_LineString"),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", "ST_Polygon"),
        ("MULTIPOINT ((0 0), (1 1))", "ST_MultiPoint"),
        ("MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))", "ST_MultiLineString"),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((0 0, 1 0, 1 1, 0 1, 0 0)))",
            "ST_MultiPolygon",
        ),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1), POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
            "ST_GeometryCollection",
        ),
    ],
)
def test_st_geometrytype(eng, geom, expected):
    if eng == PostGIS and geom is None:
        # PostGIS ST_GeometryType doesn't work unless we explicitly cast to null
        arg = "NULL::geometry"
    else:
        arg = geom_or_null(geom)

    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_GeometryType({arg})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "precision", "expected"),
    [
        (None, 10, None),
        # Increasing precision on one point: each result is a prefix of the next,
        # so a wrong bit order or a dropped bit shows up as a diverging suffix.
        ("POINT (21.4234 52.0423)", 1, "u"),
        ("POINT (21.4234 52.0423)", 5, "u3r0p"),
        ("POINT (21.4234 52.0423)", 10, "u3r0pd0037"),
        ("POINT (21.4234 52.0423)", 12, "u3r0pd0037ug"),
        # Western and southern hemispheres, to pin the longitude/latitude signs.
        ("POINT (-122.4194 37.7749)", 9, "9q8yyk8yt"),
        ("POINT (-43.2 -22.9)", 8, "75cm8znt"),
        # Non-point geometries hash the center of their bounding box, so the
        # linestring and the multipoint below share a bounding box (10 10,
        # 40 40) and therefore a geohash.
        ("LINESTRING (30 10, 10 30, 40 40)", 10, "ss3y0zh7w1"),
        ("MULTIPOINT ((10 40), (40 30), (20 20), (30 10))", 10, "ss3y0zh7w1"),
        ("POLYGON ((35 10, 45 45, 15 40, 10 20, 35 10))", 10, "ssgs3y0zh7"),
        # A coordinate sitting exactly on a cell boundary. Both engines resolve
        # the tie the same way -- a value equal to the midpoint goes to the
        # upper half (`value >= mid`) -- so (0 0), which lands on the first
        # split of both axes, agrees. PostGIS pins the same value in its own
        # suite (cu_algorithm.c asserts (0, 0) at precision 16 is
        # "s000000000000000").
        ("POINT (0 0)", 10, "s000000000"),
        # Every empty geometry has no bounding box to hash, so both engines
        # return NULL. In PostGIS, lwgeom_geohash() bails out when
        # lwgeom_calculate_gbox_cartesian() reports LW_FAILURE -- which it does
        # for an empty point array, an empty ring list, and an empty collection
        # -- and the ST_GeoHash() wrapper turns that into a SQL NULL rather than
        # an error.
        ("POINT EMPTY", 10, None),
        ("LINESTRING EMPTY", 10, None),
        ("POLYGON EMPTY", 10, None),
        ("MULTIPOINT EMPTY", 10, None),
        ("MULTILINESTRING EMPTY", 10, None),
        ("MULTIPOLYGON EMPTY", 10, None),
        ("GEOMETRYCOLLECTION EMPTY", 10, None),
    ],
)
def test_st_geohash(eng, geom, precision, expected):
    if eng == PostGIS and geom is None:
        # As in ST_GeometryType above, PostGIS needs the NULL cast to resolve
        # the overload.
        arg = "NULL::geometry"
    else:
        arg = geom_or_null(geom)

    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_GeoHash({arg}, {precision})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        # Without a precision, a point is hashed at the 20 character maximum.
        # PostGIS reaches the same place by a different route: its `maxchars`
        # defaults to 0, and lwgeom_geohash_precision() returns
        # GEOHASH_MAX_DOUBLE_PRECISION_CHARS (20) for a zero-extent box. Each
        # expected value extends the shorter hash pinned for the same point in
        # test_st_geohash above, so a wrong tail shows up as a diverging suffix.
        ("POINT (21.4234 52.0423)", "u3r0pd0037ugg6hm1kb1"),
        ("POINT (-122.4194 37.7749)", "9q8yyk8ytpxr8wwhcg8j"),
        ("POINT EMPTY", None),
    ],
)
def test_st_geohash_no_precision(eng, geom, expected):
    # Non-point geometries are not compared here: SedonaDB errors (a precision
    # must be stated), whereas PostGIS derives one from the bounding box.
    if eng == PostGIS and geom is None:
        arg = "NULL::geometry"
    else:
        arg = geom_or_null(geom)

    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_GeoHash({arg})", expected)


def test_st_geohash_no_precision_requires_point():
    eng = SedonaDB.create_or_skip()
    with pytest.raises(Exception, match="only defined for POINT"):
        eng.execute_and_collect(
            "SELECT ST_GeoHash(ST_GeomFromText('LINESTRING (30 10, 10 30, 40 40)'))"
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    "geom",
    [
        "POINT (190.0 50.0)",
        "POINT (-190.0 50.0)",
        "POINT (50.0 100.0)",
        "POINT (50.0 -100.0)",
    ],
)
def test_st_geohash_out_of_range_untagged_diverges_from_postgis(eng, geom):
    # The one place the two engines deliberately disagree. With no CRS to say
    # the coordinates are degrees, a coordinate outside [-180, 180] x [-90, 90]
    # is NULL in SedonaDB, matching Apache Sedona (GeometryGeoHashEncoder
    # .calculate returns null), because a Spark query that returns nulls here
    # should keep returning nulls after migrating. PostGIS' geometry overload
    # instead raises "Geohash requires inputs in decimal degrees": its
    # lwgeom_geohash() range check runs once the bounding box is computed, and
    # calls lwerror() rather than returning NULL. Pinned on both sides so the
    # divergence is verified rather than merely asserted in a comment.
    #
    # An undeclared CRS is accepted (see test_st_geohash_accepts_wgs84_and_
    # undeclared_crs) but does not earn wrapping: accepting it is passive, while
    # wrapping it would invent a location for coordinates of unknown provenance.
    # It also keeps faith with Apache Sedona, which has no CRS concept at all, so
    # every geometry migrated from Spark arrives here undeclared. Tagging the
    # same geometry 4326 opts into wrapping; see
    # test_st_geohash_wraps_longitude_for_lnglat_crs below.
    raises = eng == PostGIS
    sql = f"SELECT ST_GeoHash({geom_or_null(geom)}, 10)"
    eng = eng.create_or_skip()

    if raises:
        with pytest.raises(Exception):
            eng.execute_and_collect(sql)
    else:
        eng.assert_query_result(sql, None)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("out_of_range", "equivalent"),
    [
        # Longitude is cyclic, so each of these denotes exactly the same
        # meridian as its in-range counterpart.
        ("POINT (190.0 50.0)", "POINT (-170.0 50.0)"),
        ("POINT (-190.0 50.0)", "POINT (170.0 50.0)"),
        # More than one turn.
        ("POINT (541.0 50.0)", "POINT (-179.0 50.0)"),
        ("POINT (-541.0 50.0)", "POINT (179.0 50.0)"),
    ],
)
def test_st_geohash_wraps_longitude_for_lnglat_crs(eng, out_of_range, equivalent):
    # Once the CRS says the coordinates are lon/lat degrees, an out-of-range
    # longitude is an unambiguous spelling of an in-range one, so it hashes to
    # the same value instead of dropping to NULL. Returning NULL here silently
    # drops rows from any filter or join keyed on the geohash, which is the
    # accident this avoids.
    #
    # PostGIS reaches the same place through its geography type, which is lon/lat
    # by definition and coerces on input ("Coordinate values were coerced into
    # range [-180 -90, 180 90] for GEOGRAPHY"). Its geometry overload has no CRS
    # semantics to lean on and still raises, which is why this test casts to
    # geography on the PostGIS side and sets SRID 4326 on the SedonaDB side --
    # the two are the same statement about the input, spelled per engine.
    eng_cls = eng
    eng = eng.create_or_skip()

    if eng_cls == PostGIS:
        lhs = f"ST_GeoHash({geom_or_null(out_of_range)}::geography, 12)"
        rhs = f"ST_GeoHash({geom_or_null(equivalent)}::geography, 12)"
    else:
        lhs = f"ST_GeoHash(ST_SetSRID({geom_or_null(out_of_range)}, 4326), 12)"
        rhs = f"ST_GeoHash(ST_SetSRID({geom_or_null(equivalent)}, 4326), 12)"

    expected = eng.execute_and_collect(f"SELECT {rhs}").column(0)[0].as_py()
    assert expected is not None
    eng.assert_query_result(f"SELECT {lhs}", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    "geom",
    [
        "POINT (50.0 100.0)",
        "POINT (50.0 -100.0)",
        # Out of range on both axes: latitude is checked first, and no amount of
        # longitude wrapping rescues it.
        "POINT (190.0 100.0)",
    ],
)
def test_st_geohash_never_wraps_latitude(eng, geom):
    # Latitude is not cyclic, so an out-of-range value has no reading that
    # recovers a real location and stays NULL even under a lon/lat CRS.
    #
    # This is the one half of PostGIS' geography coercion that SedonaDB declines
    # to copy. PostGIS reflects latitude back over the pole while leaving the
    # longitude untouched (POINT (50 100) becomes POINT (50 80)), which is a
    # third location again -- going over the pole from longitude 50 comes down
    # at -130, not 50. A plausible-looking hash for the wrong place is worse
    # than a NULL, so SedonaDB nulls and PostGIS' geography path is not matched
    # here.
    eng_cls = eng
    eng = eng.create_or_skip()

    if eng_cls == PostGIS:
        # Pin the divergence rather than assert it in a comment: PostGIS returns
        # a hash for the reflected point.
        sql = f"SELECT ST_GeoHash({geom_or_null(geom)}::geography, 12)"
        result = eng.execute_and_collect(sql).column(0)[0].as_py()
        assert result is not None
    else:
        sql = f"SELECT ST_GeoHash(ST_SetSRID({geom_or_null(geom)}, 4326), 12)"
        eng.assert_query_result(sql, None)


@pytest.mark.parametrize(
    "geom",
    [
        "POINT (190.0 50.0)",
        "POINT (-190.0 50.0)",
        "POINT (541.0 50.0)",
    ],
)
def test_st_geohash_rejects_non_wgs84_crs(geom):
    # A geohash is defined against the WGS84 datum, so anything else is refused
    # rather than hashed. The refusal happens while the query is planned, before
    # any row is read, so it cannot fail partway through a large scan.
    #
    # SedonaDB-only: PostGIS ignores SRID entirely on the geometry overload
    # (ST_GeoHash of POINT (10 20) returns the same value whether it is tagged
    # 4326, 3857 or 26918), so it has no comparable behavior to pin.
    eng = SedonaDB.create_or_skip()
    sql = f"SELECT ST_GeoHash(ST_SetSRID({geom_or_null(geom)}, 3857), 12)"
    with pytest.raises(Exception, match="requires WGS84"):
        eng.execute_and_collect(sql)


@pytest.mark.parametrize("srid", [3857, 26918, 4269])
def test_st_geohash_rejects_non_wgs84_crs_in_range(srid):
    # The case the CRS check really exists for. These coordinates are inside
    # [-180, 180] x [-90, 90], so no domain check catches them, and without the
    # CRS check EPSG:3857 POINT (10 20) -- ten metres east and twenty metres
    # north of the origin, in the Gulf of Guinea -- would hash as 10 degrees
    # east, 20 degrees north, in Chad.
    #
    # EPSG:4269 (NAD83) is refused too. Its units are degrees, but its datum is
    # not WGS84: NAD83 sits one to two metres away and NAD27 up to a hundred,
    # which is many cells wide at high precision.
    eng = SedonaDB.create_or_skip()
    sql = f"SELECT ST_GeoHash(ST_SetSRID(ST_GeomFromText('POINT (10 20)'), {srid}), 12)"
    with pytest.raises(Exception, match="requires WGS84"):
        eng.execute_and_collect(sql)


@pytest.mark.parametrize("srid", [4326, 0])
def test_st_geohash_accepts_wgs84_and_undeclared_crs(srid):
    # WGS84 is accepted, and so is an undeclared CRS: rejecting the latter would
    # break every ST_GeomFromText() call, which carries no CRS at all.
    eng = SedonaDB.create_or_skip()
    sql = f"SELECT ST_GeoHash(ST_SetSRID(ST_GeomFromText('POINT (10 20)'), {srid}), 10)"
    eng.assert_query_result(sql, "s5x1g8cu2y")


@pytest.mark.parametrize(
    "precision_sql",
    [
        "arrow_cast('20', 'UInt64')",
        "arrow_cast('9223372036854775807', 'UInt64')",  # i64::MAX
        "arrow_cast('9223372036854775808', 'UInt64')",  # i64::MAX + 1
        "arrow_cast('18446744073709551615', 'UInt64')",  # u64::MAX
        "arrow_cast('4294967295', 'UInt32')",
        "arrow_cast('9223372036854775807', 'Int64')",
    ],
)
def test_st_geohash_precision_wider_than_i64(precision_sql):
    # The signature accepts UInt64, whose upper half does not fit in an i64, so
    # a precision above i64::MAX used to fail with "Can't cast value ... to type
    # Int64" rather than encoding. Precision is capped at 20 characters, so
    # every value here means the same thing and returns the same hash.
    eng = SedonaDB.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_GeoHash(ST_Point(1, 2), {precision_sql})", "s02equ04ven09qv80meq"
    )


@pytest.mark.parametrize("lat", [100, 91, 270, -91, -100])
def test_st_geohash_geography_rejects_out_of_range_latitude(lat):
    # Validate the original latitude before S2 can clamp it to a pole.
    if "s2geography" not in sedonadb.__features__:
        pytest.skip("Geography bounds require a build with feature s2geography")

    eng = SedonaDB.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_GeoHash(ST_GeogFromText('POINT (50 {lat})'), 12)", None
    )


def test_st_geohash_geography_keeps_the_poles_and_wrapping():
    # A polar point keeps its input longitude even though its spherical bounds
    # cover every longitude. Out-of-range longitudes still wrap as usual.
    if "s2geography" not in sedonadb.__features__:
        pytest.skip("Geography bounds require a build with feature s2geography")

    eng = SedonaDB.create_or_skip()
    eng.assert_query_result(
        "SELECT ST_GeoHash(ST_GeogFromText('POINT (50 90)'), 12)", "vpgxczbzuryp"
    )
    eng.assert_query_result(
        "SELECT ST_GeoHash(ST_GeogFromText('POINT (50 -90)'), 12)", "j0581b0bh2n0"
    )
    eng.assert_query_result(
        "SELECT ST_GeoHash(ST_GeogFromText('POINT (50 90)')) = "
        "ST_GeoHash(ST_Point(50, 90))",
        True,
    )
    eng.assert_query_result(
        "SELECT ST_GeoHash(ST_GeogFromText('POINT (190 50)'), 12)", "b0zh7w1z0gs3"
    )
    eng.assert_query_result(
        "SELECT ST_GeoHash(ST_GeogFromText('POINT (-170 50)'), 12)", "b0zh7w1z0gs3"
    )

    # Non-points hash the center of their spherical bounds after validation.
    eng.assert_query_result(
        "SELECT ST_GeoHash(ST_GeogFromText('LINESTRING (50 80, 60 100)'), 12)", None
    )
    eng.assert_query_result(
        "SELECT ST_GeoHash(ST_GeogFromText('LINESTRING (50 80, 60 85)'), 12)",
        "vnxj7d9v2fsm",
    )


def _item_crs_table(eng):
    """A table whose geometry column carries a per-row (item-level) CRS

    ST_SetSRID() with a non-constant SRID returns an item_crs type, which is the
    only way rows in one column can disagree about their CRS.
    """
    eng.execute_and_collect(
        """
        CREATE OR REPLACE TABLE geohash_mixed AS SELECT * FROM (VALUES
            (1, 3857,  'POINT (10 20)'),
            (2, 4326,  'POINT (10 20)'),
            (3, 4326,  'POINT (190 50)'),
            (4, 26918, 'POINT (10 20)')
        ) AS v(id, srid, wkt)
        """
    )
    return "ST_SetSRID(ST_GeomFromText(wkt), srid)"


def test_st_geohash_item_crs_rejects_non_wgs84_rows():
    # A per-row CRS is held to the same rule as a type-level one. Before this,
    # rows 1 and 4 were hashed as though their metres were degrees.
    eng = SedonaDB.create_or_skip()
    g = _item_crs_table(eng)
    with pytest.raises(Exception, match="requires WGS84"):
        eng.execute_and_collect(f"SELECT ST_GeoHash({g}, 12) FROM geohash_mixed")


def test_st_geohash_item_crs_filtered_to_wgs84_rows():
    # Selecting only the WGS84 rows is the natural way to use a mixed column,
    # and it works: WHERE is planned below the projection (FilterExec under
    # ProjectionExec), so the rejected rows never reach ST_GeoHash.
    #
    # Row 3 is the one that changed. It declares 4326 with longitude 190, and
    # now wraps to the same value a type-level 4326 column gives, instead of
    # returning NULL because the per-row CRS was invisible.
    eng = SedonaDB.create_or_skip()
    g = _item_crs_table(eng)
    # Rows 2 and 3 in id order; rows 1 (3857) and 4 (26918) are filtered out.
    eng.assert_query_result(
        f"SELECT ST_GeoHash({g}, 12) FROM geohash_mixed "
        f"WHERE ST_SRID({g}) = 4326 ORDER BY id",
        [("s5x1g8cu2yhr",), ("b0zh7w1z0gs3",)],
    )


def test_st_geohash_item_crs_agrees_with_type_level_crs():
    # The inconsistency this closes: identical coordinates, identical CRS,
    # differing only in whether the CRS rides on the type or the row.
    eng = SedonaDB.create_or_skip()
    g = _item_crs_table(eng)
    item_level = (
        eng.execute_and_collect(
            f"SELECT ST_GeoHash({g}, 12) FROM geohash_mixed WHERE id = 3"
        )
        .column(0)[0]
        .as_py()
    )
    type_level = (
        eng.execute_and_collect(
            "SELECT ST_GeoHash(ST_SetSRID(ST_GeomFromText('POINT (190 50)'), 4326), 12)"
        )
        .column(0)[0]
        .as_py()
    )
    assert item_level == type_level == "b0zh7w1z0gs3"


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
def test_st_geohash_antimeridian_bbox_diverges_from_postgis(eng):
    # A geometry whose bounding box straddles the antimeridian, where SedonaDB
    # is deliberately more accurate than PostGIS.
    #
    # LINESTRING (179 0, 181 0) is two degrees long and centered on longitude
    # 180. SedonaDB wraps the bounding *interval* (179..181 -> the two-degree
    # wraparound interval 179..-179) and hashes its center, 180.
    #
    # PostGIS coerces each *vertex* on the way into geography --
    #   SELECT ST_AsText('LINESTRING (179 0, 181 0)'::geography)
    #     -> LINESTRING(179 0,-179 0)
    # -- and then bounds those with a bbox that knows nothing about wraparound,
    # turning a two-degree span across the antimeridian into a 358-degree span
    # the other way around. Its center lands on longitude 0, so PostGIS returns
    # the geohash of POINT (0 0): the antipode of the right answer.
    #
    # Pinned on both sides so the divergence is verified rather than merely
    # asserted in a comment. Wrapping the interval instead of the vertices is
    # what buys the difference; see normalize_longitude() in st_geohash.rs.
    geom = "LINESTRING (179.0 0.0, 181.0 0.0)"
    eng_cls = eng
    eng = eng.create_or_skip()

    if eng_cls == PostGIS:
        # Same value as ST_GeoHash('POINT (0 0)'::geography, 12).
        eng.assert_query_result(
            f"SELECT ST_GeoHash({geom_or_null(geom)}::geography, 12)", "s00000000000"
        )
    else:
        # Same value as ST_GeoHash(ST_SetSRID('POINT (180 0)', 4326), 12).
        eng.assert_query_result(
            f"SELECT ST_GeoHash(ST_SetSRID({geom_or_null(geom)}, 4326), 12)",
            "xbpbpbpbpbpb",
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("args", "cell", "center"),
    [
        ("NULL", None, None),
        ("NULL, 1", None, None),
        ("NULL, NULL", None, None),
        ("NULL, -1", None, None),
        (
            "''",
            "POLYGON ((-180 -90, -180 90, 180 90, 180 -90, -180 -90))",
            "POINT (0 0)",
        ),
        ("'s'", "POLYGON ((0 0, 0 45, 45 45, 45 0, 0 0))", "POINT (22.5 22.5)"),
        ("'S00t', 1", "POLYGON ((0 0, 0 45, 45 45, 45 0, 0 0))", "POINT (22.5 22.5)"),
        (
            "'9q', NULL",
            "POLYGON ((-123.75 33.75, -123.75 39.375, -112.5 39.375, -112.5 33.75, -123.75 33.75))",
            "POINT (-118.125 36.5625)",
        ),
        (
            "'s00t', 0",
            "POLYGON ((-180 -90, -180 90, 180 90, 180 -90, -180 -90))",
            "POINT (0 0)",
        ),
        ("'s', 9", "POLYGON ((0 0, 0 45, 45 45, 45 0, 0 0))", "POINT (22.5 22.5)"),
        ("'s', -1", "POLYGON ((0 0, 0 45, 45 45, 45 0, 0 0))", "POINT (22.5 22.5)"),
        ("'sa', 1", "POLYGON ((0 0, 0 45, 45 45, 45 0, 0 0))", "POINT (22.5 22.5)"),
    ],
)
def test_st_fromgeohash(eng, args, cell, center):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_GeomFromGeoHash({args}), ST_PointFromGeoHash({args})",
        (cell, center),
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geohash", "expected"),
    [
        ("zzzzzzzzzzzzzzzzzzzzzz", "POINT (180 90)"),
        ("xbpbpbpbpbpbpbpbpbpbpb", "LINESTRING (180 0, 180 4.9960036108132044e-15)"),
        ("upbpbpbpbpbpbpbpbpbpbp", "LINESTRING (0 90, 9.992007221626409e-15 90)"),
    ],
)
def test_st_geomfromgeohash_collapsed_cell(eng, geohash, expected):
    eng = eng.create_or_skip()
    # WKB preserves the tiny difference between the endpoints of each line.
    eng.assert_query_result(
        f"""
        SELECT ST_IsValid(cell) AND ST_AsBinary(cell) = ST_AsBinary({geom_or_null(expected)})
        FROM (SELECT ST_GeomFromGeoHash('{geohash}') AS cell) AS t
        """,
        True,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize("function", ["ST_GeomFromGeoHash", "ST_PointFromGeoHash"])
@pytest.mark.parametrize("args", ["'sa'", "'sa', 2", "'sa', NULL", "'sa', -1"])
def test_st_fromgeohash_invalid_input(eng, function, args):
    eng = eng.create_or_skip()
    with pytest.raises(Exception, match="(?i)invalid.*character"):
        eng.execute_and_collect(f"SELECT {function}({args})")


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("wkt", "expected"),
    [
        (None, None),
        ("POINT (0 0)", "POINT (0 0)"),
        ("LINESTRING EMPTY", "LINESTRING EMPTY"),
        ("MULTIPOINT ((0 0), (1 1))", "MULTIPOINT (0 0, 1 1)"),
        ("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))", "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))"),
    ],
)
def test_st_geogfromtext(eng, wkt, expected):
    if wkt is not None:
        wkt = f"'{wkt}'"
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_GeogFromText({val_or_null(wkt)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("wkt", "expected"),
    [
        (None, None),
        ("POINT (0 0)", "POINT (0 0)"),
        ("LINESTRING EMPTY", "LINESTRING EMPTY"),
        ("MULTIPOINT ((0 0), (1 1))", "MULTIPOINT (0 0, 1 1)"),
        ("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))", "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))"),
    ],
)
def test_st_geomfromtext(eng, wkt, expected):
    if wkt is not None:
        wkt = f"'{wkt}'"
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_GeomFromText({val_or_null(wkt)})", expected)


@pytest.mark.parametrize(
    "storage_type", [pa.string(), pa.large_string(), pa.string_view()]
)
def test_st_geomfromtext_string_storage(storage_type):
    eng = SedonaDB()
    eng.create_table_arrow(
        "wkt_input",
        pa.table(
            {
                "wkt": pa.array(
                    ["POINT (1 2)", None, "LINESTRING EMPTY"], type=storage_type
                )
            }
        ),
    )
    eng.assert_query_result(
        "SELECT ST_GeomFromText(wkt) FROM wkt_input",
        [("POINT (1 2)",), (None,), ("LINESTRING EMPTY",)],
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("wkt", "srid", "expected"),
    [
        (None, None, None),
        ("POINT (0 0)", None, None),
        ("POINT (0 0)", 0, 0),
        ("POINT (0 0)", 4326, 4326),
        ("POINT (0 0)", "4326", 4326),
    ],
)
def test_st_geomfromtext_with_srid(eng, wkt, srid, expected):
    if wkt is not None:
        wkt = f"'{wkt}'"
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_SRID(ST_GeomFromText({val_or_null(wkt)}, {val_or_null(srid)}))",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB])
def test_st_geometryfromtext_alias(eng):
    eng = eng.create_or_skip()
    eng.assert_query_result("SELECT ST_GeometryFromText('POINT (1 2)')", "POINT (1 2)")


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("ewkt", "expected", "expected_srid"),
    [
        (None, None, None),
        ("SRID=4326;POINT (0 0)", "POINT(0 0)", 4326),
        ("SRID=3857;POINT (0 0)", "POINT(0 0)", 3857),
        ("SRID=0;POINT (0 0)", "POINT(0 0)", 0),
    ],
)
def test_st_geomfromewkt(eng, ewkt, expected, expected_srid):
    if ewkt is not None:
        ewkt = f"'{ewkt}'"
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT replace(ST_AsText(ST_GeomFromEWKT({val_or_null(ewkt)})), ' (', '(')",
        expected,
    )
    eng.assert_query_result(
        f"SELECT ST_SRID(ST_GeomFromEWKT({val_or_null(ewkt)}))",
        expected_srid,
    )


# --- ST_XxxFromText typed constructors ---

# (fn_name, matching_wkt, wrong_wkt)
_TYPED_CONSTRUCTOR_CASES = [
    ("ST_PointFromText", "POINT (1 2)", "LINESTRING (0 0, 1 1)"),
    ("ST_LineFromText", "LINESTRING (0 0, 1 1)", "POINT (1 2)"),
    ("ST_PolygonFromText", "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", "POINT (1 2)"),
    # geoarrow-c renders MULTIPOINT without per-point parens
    ("ST_MPointFromText", "MULTIPOINT (0 0, 1 1)", "POINT (1 2)"),
    ("ST_MLineFromText", "MULTILINESTRING ((0 0, 1 1))", "POINT (1 2)"),
    ("ST_MPolyFromText", "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)))", "POINT (1 2)"),
    (
        "ST_GeomCollFromText",
        "GEOMETRYCOLLECTION (POINT (0 0))",
        "POINT (1 2)",
    ),
]


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(("fn_name", "wkt", "_wrong"), _TYPED_CONSTRUCTOR_CASES)
def test_typed_geom_constructors_accept_correct_type(eng, fn_name, wkt, _wrong):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT {fn_name}('{wkt}')", wkt)


@pytest.mark.parametrize("eng", [SedonaDB])
@pytest.mark.parametrize(
    ("fn_name", "_matching", "wrong_wkt"), _TYPED_CONSTRUCTOR_CASES
)
def test_typed_geom_constructors_reject_wrong_type(eng, fn_name, _matching, wrong_wkt):
    # PostGIS typed constructors are aliases for ST_GeomFromText and do not validate type
    eng = eng.create_or_skip()
    with pytest.raises(Exception):
        eng.assert_query_result(f"SELECT {fn_name}('{wrong_wkt}')", None)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(("fn_name", "wkt", "_wrong"), _TYPED_CONSTRUCTOR_CASES)
def test_typed_geom_constructors_accept_srid(eng, fn_name, wkt, _wrong):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_SRID({fn_name}('{wkt}', 4326))", 4326)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("fn_name", "empty_wkt"),
    [
        ("ST_PointFromText", "POINT EMPTY"),
        ("ST_LineFromText", "LINESTRING EMPTY"),
        ("ST_PolygonFromText", "POLYGON EMPTY"),
        ("ST_MPointFromText", "MULTIPOINT EMPTY"),
        ("ST_MLineFromText", "MULTILINESTRING EMPTY"),
        ("ST_MPolyFromText", "MULTIPOLYGON EMPTY"),
        ("ST_GeomCollFromText", "GEOMETRYCOLLECTION EMPTY"),
    ],
)
def test_typed_geom_constructors_accept_matching_empty(eng, fn_name, empty_wkt):
    """Each constructor accepts its own EMPTY type (correct type, empty geometry)."""
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT {fn_name}('{empty_wkt}')", empty_wkt)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    "fn_name",
    [fn for fn, _, _ in _TYPED_CONSTRUCTOR_CASES],
)
def test_typed_geom_constructors_null_input(eng, fn_name):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT {fn_name}(NULL)", None)


@pytest.mark.parametrize("eng", [SedonaDB])
def test_st_linestringfromtext_alias(eng):
    # PostGIS does not have ST_LineStringFromText
    eng = eng.create_or_skip()
    eng.assert_query_result(
        "SELECT ST_LineStringFromText('LINESTRING (0 0, 1 1)')", "LINESTRING (0 0, 1 1)"
    )


@pytest.mark.parametrize("eng", [SedonaDB])
@pytest.mark.parametrize(
    ("fn_name", "wkt", "wrong_empty"),
    [
        ("ST_PointFromText", "POINT (1 2)", "LINESTRING EMPTY"),
        ("ST_LineFromText", "LINESTRING (0 0, 1 1)", "POINT EMPTY"),
        ("ST_PolygonFromText", "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", "POINT EMPTY"),
        ("ST_MPointFromText", "MULTIPOINT ((0 0))", "LINESTRING EMPTY"),
        ("ST_MLineFromText", "MULTILINESTRING ((0 0, 1 1))", "POINT EMPTY"),
        (
            "ST_MPolyFromText",
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)))",
            "POINT EMPTY",
        ),
        ("ST_GeomCollFromText", "GEOMETRYCOLLECTION (POINT (0 0))", "LINESTRING EMPTY"),
    ],
)
def test_typed_geom_constructors_reject_wrong_empty(eng, fn_name, wkt, wrong_empty):
    """EMPTY of wrong type is rejected just like non-empty wrong type."""
    # PostGIS typed constructors are aliases for ST_GeomFromText and do not validate type
    eng = eng.create_or_skip()
    with pytest.raises(Exception):
        eng.assert_query_result(f"SELECT {fn_name}('{wrong_empty}')", None)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom"),
    [
        "POINT (1 1)",
        "POINT EMPTY",
        "LINESTRING EMPTY",
        "POLYGON EMPTY",
        "GEOMETRYCOLLECTION EMPTY",
        "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
        "MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))",
        "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1), POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
    ],
)
def test_st_geogfromwkb(eng, geom):
    eng = eng.create_or_skip()

    if geom is None:
        wkb = val_or_null(None)
    else:
        wkb = shapely.from_wkt(geom).wkb
        if isinstance(eng, SedonaDB):
            wkb = "0x" + wkb.hex()
        elif isinstance(eng, PostGIS):
            wkb = r"\x" + wkb.hex()
            wkb = f"'{wkb}'::bytea"
        else:
            raise
    eng.assert_query_result(f"SELECT ST_GeogFromWKB({wkb})", geom)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom"),
    [
        "POINT (1 1)",
        "POINT EMPTY",
        "LINESTRING EMPTY",
        "POLYGON EMPTY",
        "GEOMETRYCOLLECTION EMPTY",
        "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
        "MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))",
        "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1), POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
    ],
)
def test_st_geomfromwkb(eng, geom):
    eng = eng.create_or_skip()

    if geom is None:
        wkb = val_or_null(None)
    else:
        wkb = shapely.from_wkt(geom).wkb
        if isinstance(eng, SedonaDB):
            wkb = "0x" + wkb.hex()
        elif isinstance(eng, PostGIS):
            wkb = r"\x" + wkb.hex()
            wkb = f"'{wkb}'::bytea"
        else:
            raise
    eng.assert_query_result(f"SELECT ST_GeomFromWKB({wkb})", geom)


# --- ST_XxxFromWKB typed constructors ---


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("fn_name", "matching_wkt"),
    [
        ("ST_PointFromWKB", "POINT (1 2)"),
        ("ST_LineStringFromWKB", "LINESTRING (0 0, 1 1)"),
    ],
)
def test_typed_wkb_constructors_accept_correct_type(eng, fn_name, matching_wkt):
    eng = eng.create_or_skip()

    wkb = shapely.from_wkt(matching_wkt).wkb
    if isinstance(eng, SedonaDB):
        wkb = "0x" + wkb.hex()
    elif isinstance(eng, PostGIS):
        wkb = r"\x" + wkb.hex()
        wkb = f"'{wkb}'::bytea"
    else:
        raise
    eng.assert_query_result(f"SELECT {fn_name}({wkb})", matching_wkt)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("fn_name", "wrong_wkt"),
    [
        ("ST_PointFromWKB", "LINESTRING (0 0, 1 1)"),
        ("ST_LineStringFromWKB", "POINT (1 2)"),
    ],
)
def test_typed_wkb_constructors_null_wrong_type(eng, fn_name, wrong_wkt):
    eng = eng.create_or_skip()

    wkb = shapely.from_wkt(wrong_wkt).wkb
    if isinstance(eng, SedonaDB):
        wkb = "0x" + wkb.hex()
    elif isinstance(eng, PostGIS):
        wkb = r"\x" + wkb.hex()
        wkb = f"'{wkb}'::bytea"
    else:
        raise
    eng.assert_query_result(f"SELECT {fn_name}({wkb})", None)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize("fn_name", ["ST_PointFromWKB", "ST_LineStringFromWKB"])
def test_typed_wkb_constructors_null_input(eng, fn_name):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT {fn_name}(NULL)", None)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("fn_name", "matching_wkt"),
    [
        ("ST_PointFromWKB", "POINT (1 2)"),
        ("ST_LineStringFromWKB", "LINESTRING (0 0, 1 1)"),
    ],
)
def test_typed_wkb_constructors_accept_srid(eng, fn_name, matching_wkt):
    eng = eng.create_or_skip()

    wkb = shapely.from_wkt(matching_wkt).wkb
    if isinstance(eng, SedonaDB):
        wkb = "0x" + wkb.hex()
    elif isinstance(eng, PostGIS):
        wkb = r"\x" + wkb.hex()
        wkb = f"'{wkb}'::bytea"
    else:
        raise
    eng.assert_query_result(f"SELECT ST_SRID({fn_name}({wkb}, 4326))", 4326)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
def test_st_linefromwkb_alias(eng):
    eng = eng.create_or_skip()

    wkb = shapely.from_wkt("LINESTRING (0 0, 1 1)").wkb
    if isinstance(eng, SedonaDB):
        wkb = "0x" + wkb.hex()
    elif isinstance(eng, PostGIS):
        wkb = r"\x" + wkb.hex()
        wkb = f"'{wkb}'::bytea"
    else:
        raise
    eng.assert_query_result(f"SELECT ST_LineFromWKB({wkb})", "LINESTRING (0 0, 1 1)")


# `ST_GeomFromWKBUnchecked` is not available in PostGIS
@pytest.mark.parametrize("eng", [SedonaDB])
@pytest.mark.parametrize(
    ("geom"),
    [
        "POINT (1 1)",
        "POINT EMPTY",
        "LINESTRING EMPTY",
        "POLYGON EMPTY",
        "GEOMETRYCOLLECTION EMPTY",
        "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
        "MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))",
        "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1), POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
    ],
)
def test_st_geomfromwkbunchecked(eng, geom):
    eng = eng.create_or_skip()

    wkb = shapely.from_wkt(geom).wkb
    wkb = "0x" + wkb.hex()

    eng.assert_query_result(f"SELECT ST_GeomFromWKBUnchecked({wkb})", geom)


@pytest.mark.parametrize("eng", [SedonaDB])
def test_st_geomfromwkbunchecked_invalid_wkb(eng):
    eng = eng.create_or_skip()

    # Invalid WKB payload can still convert to geometry column
    eng.assert_query_result(
        "SELECT ST_AsBinary(ST_GeomFromWKBUnchecked(0x01))", b"\x01"
    )

    # Using invalid WKB elsewhere may result in undefined behavior.
    with pytest.raises(
        sedonadb._lib.SedonaError,
        match="Expected uint32 but found end of buffer",
    ):
        eng.execute_and_collect("SELECT ST_AsText(ST_GeomFromWKBUnchecked(0x01))")


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "index", "expected"),
    [
        # 1. POINT
        ("POINT(1 1)", 1, "POINT (1 1)"),  # n=1 (Valid)
        ("POINT(1 1)", 2, None),  # n=2 (OOB)
        ("POINT(1 1)", 99, None),  # n=99 (Large OOB)
        # 2. LINESTRING
        ("LINESTRING(2 2, 3 3, 4 4)", 1, "LINESTRING (2 2, 3 3, 4 4)"),  # n=1 (Valid)
        (None, 2, None),  # Null input (n=2)
        ("LINESTRING(2 2, 3 3, 4 4)", 0, None),  # n=0 (OOB)
        # 3. POLYGON
        (
            "POLYGON((0 0, 1 0, 1 1, 0 0))",
            1,
            "POLYGON ((0 0, 1 0, 1 1, 0 0))",
        ),  # n=1 (Valid)
        ("POLYGON((0 0, 1 0, 1 1, 0 0))", 3, None),  # n=3 (OOB)
        # 4. MULTIPOINT
        ("MULTIPOINT((1 1), (2 2), (3 3))", 2, "POINT (2 2)"),  # n=2 (Valid)
        ("MULTIPOINT((1 1), (2 2), (3 3))", 3, "POINT (3 3)"),  # n=3 (Valid)
        (None, 0, None),  # Null Input (n=0)
        ("MULTIPOINT((1 1), (2 2), (3 3))", 1, "POINT (1 1)"),  # n=1 (Valid)
        ("MULTIPOINT((1 1), (2 2), (3 3))", 0, None),  # n=0 (OOB)
        # 5. MULTILINESTRING
        (
            "MULTILINESTRING((1 1, 2 2), (3 3, 4 4))",
            1,
            "LINESTRING (1 1, 2 2)",
        ),  # n=1 (Valid)
        ("MULTILINESTRING((1 1, 2 2), (3 3, 4 4))", 3, None),  # n=3 (OOB)
        (
            "MULTILINESTRING((1 1, 2 2), (3 3, 4 4))",
            2,
            "LINESTRING (3 3, 4 4)",
        ),  # n=2 (Valid)
        # 6. MULTIPOLYGON
        (
            "MULTIPOLYGON(((0 0, 1 1, 0 1, 0 0)), ((5 5, 6 6, 5 6, 5 5)))",
            2,
            "POLYGON ((5 5, 6 6, 5 6, 5 5))",
        ),  # n=2 (Valid)
        ("MULTIPOLYGON(((0 0, 1 1, 0 1, 0 0)))", 2, None),  # n=2 (OOB)
        (
            "MULTIPOLYGON(((0 0, 1 1, 0 1, 0 0)), ((5 5, 6 6, 5 6, 5 5)))",
            1,
            "POLYGON ((0 0, 1 1, 0 1, 0 0))",
        ),  # n=1 (Valid)
        ("MULTIPOLYGON EMPTY", 1, None),  # Empty Multi (n=1)
        # 7. GEOMETRYCOLLECTION
        (
            "GEOMETRYCOLLECTION(POINT(10 10), LINESTRING(20 20, 30 30), POLYGON((1 1, 2 2, 1 2, 1 1)))",
            1,
            "POINT (10 10)",
        ),  # n=1 (Point)
        (
            "GEOMETRYCOLLECTION(POINT(10 10), LINESTRING(20 20, 30 30), POLYGON((1 1, 2 2, 1 2, 1 1)))",
            2,
            "LINESTRING (20 20, 30 30)",
        ),  # n=2 (LineString)
        ("GEOMETRYCOLLECTION(POINT(10 10))", 2, None),  # n=2 (OOB)
        (
            "GEOMETRYCOLLECTION(POINT(1 1), GEOMETRYCOLLECTION(LINESTRING(2 2, 3 3)))",
            1,
            "POINT (1 1)",
        ),  # n=1 (Nested: Point)
        (
            "GEOMETRYCOLLECTION(POINT(1 1), GEOMETRYCOLLECTION(LINESTRING(2 2, 3 3)))",
            2,
            "GEOMETRYCOLLECTION (LINESTRING (2 2, 3 3))",
        ),  # n=2 (Nested: GC)
        ("GEOMETRYCOLLECTION(POINT(1 1))", 0, None),  # n=0 (OOB)
    ],
)
def test_st_geometryn(eng, geom, index, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_GeometryN({geom_or_null(geom)}, {val_or_null(index)})", expected
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", False),
        ("POINT Z EMPTY", True),
        ("POINT M EMPTY", False),
        ("POINT ZM EMPTY", True),
        ("POINT Z (0 0 0)", True),
        ("POINT M (0 0 0)", False),
        ("POINT ZM (0 0 0 0)", True),
        ("LINESTRING EMPTY", False),
        ("LINESTRING Z EMPTY", True),
        ("LINESTRING Z (0 0 0, 1 1 1)", True),
        ("POLYGON EMPTY", False),
        ("MULTIPOINT ((0 0), (1 1))", False),
        ("MULTIPOINT Z ((0 0 0))", True),
        ("MULTIPOINT ZM ((0 0 0 0))", True),
        ("GEOMETRYCOLLECTION EMPTY", False),
        # Z-dim specified only in the nested geometry
        ("GEOMETRYCOLLECTION (POINT Z (0 0 0))", True),
        # Z-dim specified on both levels
        ("GEOMETRYCOLLECTION Z (POINT Z (0 0 0))", True),
        ("GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (POINT Z (0 0 0)))", True),
    ],
)
def test_st_hasz(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_HasZ({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "index", "expected"),
    [
        # I. Null/Empty/Non-Polygon Inputs
        # NULL input
        (None, 1, None),
        # POINT
        ("POINT (0 0)", 1, None),
        # POINT EMPTY
        ("POINT EMPTY", 1, None),
        # LINESTRING
        ("LINESTRING (0 0, 0 1, 1 2)", 1, None),
        # LINESTRING EMPTY
        ("LINESTRING EMPTY", 1, None),
        # MULTIPOINT
        ("MULTIPOINT ((0 0), (1 1))", 1, None),
        # MULTIPOLYGON (Interior rings are within constituent Polygons, not the MultiPolygon itself)
        ("MULTIPOLYGON (((1 1, 1 3, 3 3, 3 1, 1 1)))", 1, None),
        # GEOMETRYCOLLECTION
        ("GEOMETRYCOLLECTION (POINT(1 1))", 1, None),
        # II. Polygon Edge Cases
        # POLYGON EMPTY
        ("POLYGON EMPTY", 1, None),
        # Polygon with NO interior rings, index=1
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 1, None),
        # Invalid index n=0 (Assuming 1-based indexing means n=0 is invalid/out of range)
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 0, None),
        # Index n too high (index=2, but 0 holes)
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 2, None),
        # III. Valid Polygon with Interior Ring(s)
        # Polygon: ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))
        # Single hole, index=1
        (
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))",
            1,
            "LINESTRING (1 1, 1 2, 2 2, 2 1, 1 1)",
        ),
        # Single hole, negative index=-1
        (
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))",
            -1,
            None,
        ),
        # Single hole, index=2 (index too high)
        ("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))", 2, None),
        # Polygon: ((0 0, 6 0, 6 6, 0 6, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1), (4 4, 4 5, 5 5, 5 4, 4 4))
        # Two holes, index=1 (first hole)
        (
            "POLYGON ((0 0, 6 0, 6 6, 0 6, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1), (4 4, 4 5, 5 5, 5 4, 4 4))",
            1,
            "LINESTRING (1 1, 1 2, 2 2, 2 1, 1 1)",
        ),
        # Two holes, index=2 (second hole)
        (
            "POLYGON ((0 0, 6 0, 6 6, 0 6, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1), (4 4, 4 5, 5 5, 5 4, 4 4))",
            2,
            "LINESTRING (4 4, 4 5, 5 5, 5 4, 4 4)",
        ),
        # Two holes, index=3 (index too high)
        (
            "POLYGON ((0 0, 6 0, 6 6, 0 6, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1), (4 4, 4 5, 5 5, 5 4, 4 4))",
            3,
            None,
        ),
        # IV. Invalid/Malformed Polygon Input
        #  External hole (WKT is syntactically valid, second ring is usually treated as a hole by parsers regardless of validity)
        (
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (5 5, 5 6, 6 6, 6 5, 5 5))",
            1,
            "LINESTRING (5 5, 5 6, 6 6, 6 5, 5 5)",
        ),
        # Intersecting holes (WKT is syntactically valid)
        (
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 1 3, 3 3, 3 1, 1 1), (2 2, 2 2.5, 2.5 2.5, 2.5 2, 2 2))",
            2,
            "LINESTRING (2 2, 2 2.5, 2.5 2.5, 2.5 2, 2 2)",
        ),
        # Z Dimensions
        ("POINT Z (1 1 5)", 1, None),
        (
            "POLYGON Z ((0 0 10, 4 0 10, 4 4 10, 0 4 10, 0 0 10), (1 1 5, 1 2 5, 2 2 5, 2 1 5, 1 1 5))",
            1,
            "LINESTRING Z (1 1 5, 1 2 5, 2 2 5, 2 1 5, 1 1 5)",
        ),
        ("POLYGON Z ((0 0 10, 4 0 10, 4 4 10, 0 4 10, 0 0 10))", 1, None),
        # M Dimensions
        ("LINESTRING M (0 0 1, 1 1 2)", 1, None),
        ("POLYGON M ((0 0 1, 4 0 2, 4 4 3, 0 4 4, 0 0 5))", 1, None),
        (
            "POLYGON M ((0 0 1, 4 0 2, 4 4 3, 0 4 4, 0 0 5), (1 1 6, 1 2 7, 2 2 8, 2 1 9, 1 1 10))",
            1,
            "LINESTRING M (1 1 6, 1 2 7, 2 2 8, 2 1 9, 1 1 10)",
        ),
        # ZM Dimensions
        ("POLYGON ZM EMPTY", 1, None),
        (
            "POLYGON ZM ((0 0 10 1, 4 0 10 2, 4 4 10 3, 0 4 10 4, 0 0 10 5), (1 1 5 6, 1 2 5 7, 2 2 5 8, 2 1 5 9, 1 1 5 10))",
            2,
            None,
        ),
        (
            "POLYGON ZM ((0 0 10 1, 4 0 10 2, 4 4 10 3, 0 4 10 4, 0 0 10 5), (1 1 5 6, 1 2 5 7, 2 2 5 8, 2 1 5 9, 1 1 5 10))",
            1,
            "LINESTRING ZM (1 1 5 6, 1 2 5 7, 2 2 5 8, 2 1 5 9, 1 1 5 10)",
        ),
    ],
)
def test_st_interiorringn(eng, geom, index, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_InteriorRingN({geom_or_null(geom)}, {val_or_null(index)})", expected
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", False),
        ("POINT Z EMPTY", False),
        ("POINT M EMPTY", True),
        ("POINT ZM EMPTY", True),
        ("POINT Z (0 0 0)", False),
        ("POINT M (0 0 0)", True),
        ("POINT ZM (0 0 0 0)", True),
        ("LINESTRING EMPTY", False),
        ("LINESTRING M EMPTY", True),
        ("LINESTRING M (0 0 0, 1 1 1)", True),
        ("POLYGON EMPTY", False),
        ("MULTIPOINT ((0 0), (1 1))", False),
        ("GEOMETRYCOLLECTION EMPTY", False),
        ("GEOMETRYCOLLECTION (POINT M (0 0 0))", True),
        ("GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (POINT M (0 0 0)))", True),
    ],
)
def test_st_hasm(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_HasM({geom_or_null(geom)})", expected)


@pytest.mark.parametrize(
    ("geom", "has_z", "has_m"),
    [
        ("GEOMETRYCOLLECTION (POINT (0 0), POINT Z (1 1 1))", True, False),
        ("GEOMETRYCOLLECTION (POINT (0 0), POINT M (1 1 1))", False, True),
        ("GEOMETRYCOLLECTION (POINT (0 0), POINT M EMPTY)", False, True),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), GEOMETRYCOLLECTION (POINT ZM (1 1 1 1)))",
            True,
            True,
        ),
        ("GEOMETRYCOLLECTION (POINT (0 0), POINT (1 1))", False, False),
    ],
)
def test_st_haszm_of_a_later_member(geom, has_z, has_m):
    # A collection has Z (or M) when any member does, empty or not, as in
    # GEOS. PostGIS can't mix dimensions in a collection, so SedonaDB only.
    eng = SedonaDB.create_or_skip()
    eng.assert_query_result(f"SELECT ST_HasZ({geom_or_null(geom)})", has_z)
    eng.assert_query_result(f"SELECT ST_HasM({geom_or_null(geom)})", has_m)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", True),
        ("LINESTRING EMPTY", True),
        ("POLYGON EMPTY", True),
        ("MULTIPOINT EMPTY", True),
        ("MULTILINESTRING EMPTY", True),
        ("MULTIPOLYGON EMPTY", True),
        ("GEOMETRYCOLLECTION EMPTY", True),
        ("POINT (0 0)", False),
        ("LINESTRING (0 0, 1 1)", False),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", False),
        ("MULTIPOINT ((0 0), (1 1))", False),
        ("MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))", False),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((0 0, 1 0, 1 1, 0 1, 0 0)))",
            False,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)))",
            False,
        ),
        ("MULTILINESTRING (EMPTY)", True),
        ("MULTIPOLYGON (EMPTY)", True),
        ("GEOMETRYCOLLECTION (POINT EMPTY)", True),
        ("GEOMETRYCOLLECTION (POINT EMPTY, LINESTRING EMPTY)", True),
        ("GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (POINT EMPTY))", True),
        ("MULTILINESTRING (EMPTY, (0 0, 1 1))", False),
        ("GEOMETRYCOLLECTION (POINT EMPTY, POINT (1 2))", False),
    ],
)
def test_st_isempty(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_IsEmpty({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("LINESTRING(0 0, 1 1)", False),
        ("LINESTRING(0 0, 0 1, 1 1, 0 0)", True),
        ("MULTILINESTRING((0 0, 0 1, 1 1, 0 0),(0 0, 1 1))", False),
        ("POINT(0 0)", True),
        ("MULTIPOINT((0 0), (1 1))", True),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", True),
        ("GEOMETRYCOLLECTION (LINESTRING(0 0, 0 1, 1 1, 0 0))", True),
        (
            "GEOMETRYCOLLECTION (LINESTRING(0 0, 0 1, 1 1, 0 0), LINESTRING(0 0, 1 1))",
            False,
        ),
        ("POINT EMPTY", False),
        ("LINESTRING EMPTY", False),
        ("POLYGON EMPTY", False),
        ("MULTIPOINT EMPTY", False),
        ("MULTILINESTRING EMPTY", False),
        ("MULTIPOLYGON EMPTY", False),
        ("GEOMETRYCOLLECTION EMPTY", False),
        ("GEOMETRYCOLLECTION (LINESTRING EMPTY)", False),
    ],
)
def test_st_isclosed(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_IsClosed({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", False),
        ("LINESTRING EMPTY", False),
        ("POLYGON EMPTY", False),
        ("MULTIPOINT EMPTY", True),
        ("MULTILINESTRING EMPTY", True),
        ("MULTIPOLYGON EMPTY", True),
        ("GEOMETRYCOLLECTION EMPTY", True),
        ("GEOMETRYCOLLECTION (LINESTRING EMPTY)", True),
        ("POINT(0 0)", False),
        ("LINESTRING(0 0, 1 1)", False),
        ("POLYGON((0 0, 1 0, 0 1, 0 0))", False),
        ("MULTIPOINT((0 0), (1 1))", True),
        ("MULTILINESTRING((0 0, 0 1, 1 1, 0 0),(0 0, 1 1))", True),
        ("MULTIPOLYGON(((0 0, 1 0, 1 1, 0 1, 0 0)))", True),
        ("GEOMETRYCOLLECTION (LINESTRING(0 0, 0 1, 1 1, 0 0))", True),
        (
            "GEOMETRYCOLLECTION (LINESTRING(0 0, 0 1, 1 1, 0 0), MULTIPOINT((2 2), (3 3)))",
            True,
        ),
    ],
)
def test_st_iscollection(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_IsCollection({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected_cw", "expected_ccw"),
    [
        (None, None, None),
        ("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))", True, False),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", False, True),
        (
            "POLYGON ((0 0, 0 4, 4 4, 4 0, 0 0), (1 1, 2 1, 2 2, 1 2, 1 1))",
            True,
            False,
        ),
        (
            "POLYGON ((0 0, 0 4, 4 4, 4 0, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))",
            False,
            False,
        ),
        (
            "MULTIPOLYGON (((0 0, 0 1, 1 1, 1 0, 0 0)), ((5 5, 6 5, 6 6, 5 6, 5 5)))",
            False,
            False,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 1), POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
            True,
            False,
        ),
        ("LINESTRING (0 0, 1 1)", True, True),
        ("POLYGON EMPTY", True, True),
        ("GEOMETRYCOLLECTION EMPTY", True, True),
        (
            "POLYGON ((10000000 10000000, 10000000.1 10000000, 10000000.1 10000000.1, 10000000 10000000.1, 10000000 10000000))",
            False,
            True,
        ),
        (
            "POLYGON ((10000000 10000000, 10000000 10000000.1, 10000000.1 10000000.1, 10000000.1 10000000, 10000000 10000000))",
            True,
            False,
        ),
    ],
)
def test_st_ispolygoncw_ccw(eng, geom, expected_cw, expected_ccw):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_IsPolygonCW({geom_or_null(geom)})", expected_cw)
    eng.assert_query_result(
        f"SELECT ST_IsPolygonCCW({geom_or_null(geom)})", expected_ccw
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        # Valid rings (closed + simple)
        ("LINESTRING(0 0, 0 1, 1 1, 1 0, 0 0)", True),
        ("LINESTRING(0 0, 1 0, 1 1, 0 0)", True),
        ("LINESTRING(0 0, 2 2, 1 2, 0 0)", True),
        # Closed but self-intersecting - bowtie shape (not simple)
        ("LINESTRING(0 0, 0 1, 1 0, 1 1, 0 0)", False),
        # Not closed
        ("LINESTRING(0 0, 1 1)", False),
        ("LINESTRING(2 0, 2 2, 3 3)", False),
        ("LINESTRING(0 0, 2 2)", False),
        # Empty geometries
        ("LINESTRING EMPTY", False),
        ("POINT EMPTY", False),
        ("POLYGON EMPTY", False),
        ("MULTIPOLYGON EMPTY", False),
        ("GEOMETRYCOLLECTION EMPTY", False),
    ],
)
def test_st_isring(eng, geom, expected):
    """Test ST_IsRing with LineString geometries.

    ST_IsRing returns true if the geometry is a closed and simple LineString.
    """
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_IsRing({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom"),
    [
        "POINT(0 0)",
        "MULTIPOINT((0 0), (1 1))",
        "POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))",
        "MULTILINESTRING((0 0, 0 1, 1 1, 1 0, 0 0))",
        "GEOMETRYCOLLECTION(LINESTRING(0 0, 0 1, 1 1, 1 0, 0 0))",
    ],
)
def test_st_isring_non_linestring_error(eng, geom):
    """Test that ST_IsRing throws errors for non-LineString non-empty geometries.

    Both SedonaDB and PostGIS throw errors when ST_IsRing is called on
    non-LineString geometry types (PostGIS compatibility).
    """
    eng = eng.create_or_skip()

    with pytest.raises(Exception, match="linear|linestring"):
        eng.assert_query_result(f"SELECT ST_IsRing(ST_GeomFromText('{geom}'))", None)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("MULTILINESTRING ((0 0, 1 0), (1 0, 1 1))", "LINESTRING (0 0, 1 0, 1 1)"),
        # opposite direction
        (
            "MULTILINESTRING ((0 0, 1 0), (1 1, 1 0))",
            "LINESTRING (0 0, 1 0, 1 1)",
        ),
        # non-touching
        (
            "MULTILINESTRING ((0 0, 1 0), (8 8, 9 9))",
            "MULTILINESTRING ((0 0, 1 0), (8 8, 9 9))",
        ),
        # empty cases
        ("POINT EMPTY", "POINT EMPTY"),
        ("LINESTRING EMPTY", "LINESTRING EMPTY"),
        ("POLYGON EMPTY", "POLYGON EMPTY"),
        ("MULTIPOINT EMPTY", "MULTIPOINT EMPTY"),
        ("MULTILINESTRING EMPTY", "MULTILINESTRING EMPTY"),
        ("MULTIPOLYGON EMPTY", "MULTIPOLYGON EMPTY"),
        ("GEOMETRYCOLLECTION EMPTY", "GEOMETRYCOLLECTION EMPTY"),
        # Note that the behaviour on non-multilinestring geometry is not documented.
        # But, we test such cases here as well to detect if there's any difference.
        ("POINT (0 0)", "GEOMETRYCOLLECTION EMPTY"),
        ("LINESTRING (0 0, 1 0)", "LINESTRING (0 0, 1 0)"),
        ("POLYGON ((0 0, 0 1, 1 0, 0 0))", "LINESTRING (0 0, 0 1, 1 0, 0 0)"),
    ],
)
def test_st_linemerge(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_LineMerge({geom_or_null(geom)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        ("MULTILINESTRING ((0 0, 1 0), (1 0, 1 1))", "LINESTRING (0 0, 1 0, 1 1)"),
        (
            "MULTILINESTRING ((0 0, 1 0), (1 1, 1 0))",
            "MULTILINESTRING ((0 0, 1 0), (1 1, 1 0))",
        ),
        (
            "MULTILINESTRING ((0 0, 1 0), (8 8, 9 9))",
            "MULTILINESTRING ((0 0, 1 0), (8 8, 9 9))",
        ),
    ],
)
def test_st_linemerge_directed(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_LineMerge({geom_or_null(geom)}, true)",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
def test_st_linemerge_directed_per_row(eng):
    # directed is read for each row, and a missing one gives a missing result
    eng = eng.create_or_skip()
    eng.assert_query_result(
        """SELECT ST_LineMerge(ST_GeomFromText(wkt), directed) FROM (VALUES
            (1, 'MULTILINESTRING ((0 0, 1 0), (1 1, 1 0))', false),
            (2, 'MULTILINESTRING ((0 0, 1 0), (1 1, 1 0))', true),
            (3, 'MULTILINESTRING ((0 0, 1 0), (1 1, 1 0))', NULL)
        ) AS t(id, wkt, directed) ORDER BY id""",
        [
            ("LINESTRING (0 0, 1 0, 1 1)",),
            ("MULTILINESTRING ((0 0, 1 0), (1 1, 1 0))",),
            (None,),
        ],
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", 0),
        ("LINESTRING EMPTY", 0),
        ("POINT (0 0)", 0),
        ("LINESTRING (0 0, 0 1)", 1),
        ("MULTIPOINT ((0 0), (1 1))", 0),
        ("MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))", 2.8284271247461903),
        # Polygons contribute 0 because perimeters aren't included in the length calculation
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 0),
        ("MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((0 0, 1 0, 1 1, 0 1, 0 0)))", 0),
        (
            "GEOMETRYCOLLECTION (LINESTRING (0 0, 1 1), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1))",
            2.8284271247461903,
        ),
    ],
)
def test_st_length(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Length({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("line", "point", "expected"),
    [
        (None, None, None),
        ("LINESTRING (0 0, 0 1)", "POINT (0 0.5)", 0.5),
        ("LINESTRING (0 0, 0 10)", "POINT (0 0)", 0.0),
        ("LINESTRING (0 0, 0 10)", "POINT (0 10)", 1.0),
        ("LINESTRING (0 0, 0 10)", "POINT (0 5)", 0.5),
        # Point off line — projects to nearest point
        ("LINESTRING (0 0, 10 0)", "POINT (5 5)", 0.5),
    ],
)
def test_st_linelocatepoint(eng, line, point, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_LineLocatePoint({geom_or_null(line)}, {geom_or_null(point)})",
        expected,
        numeric_epsilon=1e-10,
    )


@pytest.mark.parametrize("eng", [SedonaDB])
@pytest.mark.parametrize(
    ("line", "point", "expected"),
    [
        ("LINESTRING EMPTY", "POINT (0 0)", None),
        ("LINESTRING (0 0, 1 1)", "POINT EMPTY", None),
    ],
)
def test_st_linelocatepoint_empty_inputs(eng, line, point, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_LineLocatePoint({geom_or_null(line)}, {geom_or_null(point)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
def test_st_linelocatepoint_non_linestring_errors(eng):
    eng = eng.create_or_skip()
    with pytest.raises(Exception, match="(LineString)|(linestring)|(line)"):
        eng.execute_and_collect(
            "SELECT ST_LineLocatePoint(ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 0))'), ST_GeomFromText('POINT (0.5 0.5)'))"
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom1", "geom2", "expected"),
    [
        (None, None, None),
        ("POINT (0 0)", "POINT (3 4)", 5.0),
        ("POINT (0 0)", "LINESTRING (0 0, 3 4)", 5.0),
        ("LINESTRING (0 0, 10 0)", "LINESTRING (0 10, 10 10)", 200.0**0.5),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", "POINT (5 0)", 26.0**0.5),
        (
            "MULTIPOINT ((0 0), (10 0))",
            "MULTIPOINT ((0 10), (10 10))",
            200.0**0.5,
        ),
        ("LINESTRING EMPTY", "POINT (0 0)", None),
        ("POINT EMPTY", "POINT (0 0)", None),
        ("POINT (0 0)", "LINESTRING EMPTY", None),
        ("POINT (0 0)", "POINT EMPTY", None),
        ("LINESTRING EMPTY", "LINESTRING EMPTY", None),
    ],
)
def test_st_maxdistance(eng, geom1, geom2, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_MaxDistance({geom_or_null(geom1)}, {geom_or_null(geom2)})",
        expected,
        numeric_epsilon=1e-10,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "grid_size", "expected"),
    [
        (None, 0.001, None),
        ("POINT (1.123456789 2.987654321)", 0.001, "POINT (1.123 2.988)"),
        ("POINT (0.1 0.2)", 1.0, "POINT (0 0)"),
        ("LINESTRING (1.3 2.7, 3.2 4.8)", 1.0, "LINESTRING (1 3, 3 5)"),
        (
            "POLYGON ((0.1 0.1, 0.9 0.1, 0.9 0.9, 0.1 0.9, 0.1 0.1))",
            1.0,
            "POLYGON ((0 1, 1 1, 1 0, 0 0, 0 1))",
        ),
        # Empty geometry input is a no-op: empty in -> empty out, input
        # dimensionality preserved (no Z promotion).
        ("POINT EMPTY", 1.0, "POINT EMPTY"),
        ("LINESTRING EMPTY", 1.0, "LINESTRING EMPTY"),
        ("POLYGON EMPTY", 1.0, "POLYGON EMPTY"),
    ],
)
def test_st_reduceprecision(eng, geom, grid_size, expected):
    eng = eng.create_or_skip()
    result = f"ST_ReducePrecision({geom_or_null(geom)}, {val_or_null(grid_size)})"
    if expected is None or expected.endswith(" EMPTY"):
        eng.assert_query_result(f"SELECT {result}", expected)
    else:
        eng.assert_query_result(
            f"SELECT ST_Equals({result}, {geom_or_null(expected)})", True
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        ("POINT Z EMPTY", "POINT Z EMPTY"),
        ("POINT M EMPTY", "POINT M EMPTY"),
        ("POINT ZM EMPTY", "POINT ZM EMPTY"),
        ("LINESTRING Z EMPTY", "LINESTRING Z EMPTY"),
        ("LINESTRING M EMPTY", "LINESTRING M EMPTY"),
        ("LINESTRING ZM EMPTY", "LINESTRING ZM EMPTY"),
        ("POLYGON Z EMPTY", "POLYGON Z EMPTY"),
        ("POLYGON M EMPTY", "POLYGON M EMPTY"),
        ("POLYGON ZM EMPTY", "POLYGON ZM EMPTY"),
        (None, None),
        ("POINT EMPTY", "POINT EMPTY"),
        ("LINESTRING EMPTY", "LINESTRING EMPTY"),
        ("POLYGON EMPTY", "POLYGON EMPTY"),
        ("MULTIPOINT EMPTY", "MULTIPOINT EMPTY"),
        ("MULTILINESTRING EMPTY", "MULTILINESTRING EMPTY"),
        ("MULTIPOLYGON EMPTY", "MULTIPOLYGON EMPTY"),
        ("GEOMETRYCOLLECTION EMPTY", "GEOMETRYCOLLECTION EMPTY"),
        ("POINT (0 0)", "POINT (0 0)"),
        ("LINESTRING (0 0, 1 1)", "LINESTRING (0 0, 1 1)"),
        (
            "POLYGON ((1 1, 1 0, 0 0, 0 1, 1 1))",
            "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))",
        ),
        (
            "POLYGON ((5 5, 5 0, 0 0, 0 5, 5 5), (4 4, 1 4, 1 1, 4 1, 4 4))",
            "POLYGON ((0 0, 0 5, 5 5, 5 0, 0 0), (1 1, 4 1, 4 4, 1 4, 1 1))",
        ),
        ("MULTIPOINT (2 2, 1 1, 0 0)", "MULTIPOINT (2 2, 1 1, 0 0)"),
        (
            "MULTILINESTRING ((2 2, 1 1), (4 4, 3 3))",
            "MULTILINESTRING ((3 3, 4 4), (1 1, 2 2))",
        ),
        (
            "MULTIPOLYGON (((3 3, 3 2, 2 2, 2 3, 3 3)), ((1 1, 1 0, 0 0, 0 1, 1 1)))",
            "MULTIPOLYGON (((2 2, 2 3, 3 3, 3 2, 2 2)), ((0 0, 0 1, 1 1, 1 0, 0 0)))",
        ),
        (
            "GEOMETRYCOLLECTION (LINESTRING (2 2, 1 1), POLYGON ((1 1, 1 0, 0 0, 0 1, 1 1)), POINT (5 5))",
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)), LINESTRING (1 1, 2 2), POINT (5 5))",
        ),
        # Already-normalized input should be unchanged
        (
            "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))",
            "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))",
        ),
        # Z coordinates must survive normalization reordering
        (
            "POLYGON Z ((1 1 5, 1 0 5, 0 0 5, 0 1 5, 1 1 5))",
            "POLYGON Z ((0 0 5, 0 1 5, 1 1 5, 1 0 5, 0 0 5))",
        ),
        # SedonaDB preserves M; PostGIS drops it during ST_Normalize in this environment
        (
            "POLYGON M ((1 1 7, 1 0 7, 0 0 7, 0 1 7, 1 1 7))",
            "POLYGON M ((0 0 7, 0 1 7, 1 1 7, 1 0 7, 0 0 7))",
        ),
        # SedonaDB preserves ZM; PostGIS drops M during ST_Normalize in this environment
        (
            "POLYGON ZM ((1 1 5 7, 1 0 5 7, 0 0 5 7, 0 1 5 7, 1 1 5 7))",
            "POLYGON ZM ((0 0 5 7, 0 1 5 7, 1 1 5 7, 1 0 5 7, 0 0 5 7))",
        ),
    ],
)
def test_st_normalize(eng, geom, expected):
    eng = eng.create_or_skip()
    if isinstance(eng, PostGIS):
        # PostGIS drops dimensional flags on empty simple geometries.
        if geom is not None and geom.endswith(" EMPTY"):
            expected = f"{geom.split()[0]} EMPTY"
        # PostGIS drops M during ST_Normalize for these cases in our test environment.
        if geom == "POLYGON M ((1 1 7, 1 0 7, 0 0 7, 0 1 7, 1 1 7))":
            expected = "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))"
        elif geom == "POLYGON ZM ((1 1 5 7, 1 0 5 7, 0 0 5 7, 0 1 5 7, 1 1 5 7))":
            expected = "POLYGON Z ((0 0 5, 0 1 5, 1 1 5, 1 0 5, 0 0 5))"

    eng.assert_query_result(f"SELECT ST_Normalize({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", 0),
        ("LINESTRING EMPTY", 0),
        ("POLYGON EMPTY", 0),
        ("MULTIPOINT EMPTY", 0),
        ("MULTILINESTRING EMPTY", 0),
        ("MULTIPOLYGON EMPTY", 0),
        ("GEOMETRYCOLLECTION EMPTY", 0),
        ("GEOMETRYCOLLECTION (LINESTRING EMPTY, MULTIPOINT ((0 0), (1 1), (2 2)))", 2),
        ("POINT(0 0)", 1),
        ("LINESTRING(0 0, 1 1)", 1),
        ("POLYGON((0 0, 1 0, 0 1, 0 0))", 1),
        ("MULTIPOINT ((0 0), (1 1), (2 2))", 3),
        ("MULTILINESTRING((0 0, 0 1, 1 1, 0 0), (0 0, 1 1))", 2),
        ("MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((0 0, 1 0, 1 1, 0 1, 0 0)))", 2),
        ("GEOMETRYCOLLECTION (MULTIPOINT ((0 0), (1 1), (2 2)))", 1),
        (
            "GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (POINT (0 0), POINT (1 1)), MULTIPOINT((2 2), (3 3)))",
            2,
        ),
    ],
)
def test_st_numgeometries(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_NumGeometries({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", 0),
        ("LINESTRING EMPTY", 0),
        ("POINT (0 0)", 0),
        ("LINESTRING (0 0, 0 1)", 0),
        ("MULTIPOINT ((0 0), (1 1))", 0),
        ("MULTILINESTRING ((0 0, 1 1), (1 1, 2 2))", 0),
        # Polygons contribute 0 because perimeters aren't included in the length calculation
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 4),
        ("MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((0 0, 1 0, 1 1, 0 1, 0 0)))", 8),
        (
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)))",
            8,
        ),
    ],
)
def test_st_perimeter(eng, geom, expected):
    if eng == PostGIS and geom is None:
        # PostGIS ST_Perimeter doesn't work unless we explicitly cast to null
        arg = "NULL::geometry"
    else:
        arg = geom_or_null(geom)

    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Perimeter({arg})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("LINESTRING EMPTY", "LINESTRING EMPTY"),
        ("LINESTRING(0 0, 1 1, 2 2)", "LINESTRING (2 2, 1 1, 0 0)"),
        ("POINT (1 2)", "POINT (1 2)"),
        ("POLYGON ((0 0, 1 0, 2 2, 1 2, 0 0))", "POLYGON ((0 0, 1 2, 2 2, 1 0, 0 0))"),
        # Note MultiPoints don't change since each point is separate (e.g not a line string)
        ("MULTIPOINT (1 2, 3 4)", "MULTIPOINT (1 2, 3 4)"),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 2, 0 0)), ((5 5, 6 0, 7 1, 0 1, 5 5)))",
            "MULTIPOLYGON (((0 0, 0 2, 1 1, 1 0, 0 0)), ((5 5, 0 1, 7 1, 6 0, 5 5)))",
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (5 6, 3 4), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)))",
        ),
    ],
)
def test_st_reverse(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Reverse({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("min_x", "min_y", "max_x", "max_y", "expected"),
    [
        (None, 2, 3, 4, None),
        (1, None, 3, 4, None),
        (1, 2, None, 4, None),
        (1, 2, 3, None, None),
        (1, 2, 3, 4, "POLYGON ((1 2, 1 4, 3 4, 3 2, 1 2))"),
        (
            1.234,
            2.234,
            3.345,
            3.345,
            "POLYGON ((1.234 2.234, 1.234 3.345, 3.345 3.345, 3.345 2.234, 1.234 2.234))",
        ),
        (-10, -20, 10, 20, "POLYGON ((-10 -20, -10 20, 10 20, 10 -20, -10 -20))"),
    ],
)
def test_st_makeenvelope(eng, min_x, min_y, max_x, max_y, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        "SELECT ST_MakeEnvelope("
        f"{val_or_null(min_x)}, {val_or_null(min_y)}, "
        f"{val_or_null(max_x)}, {val_or_null(max_y)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("min_x", "min_y", "max_x", "max_y", "srid", "expected"),
    [
        (None, 2, 3, 4, 4326, None),
        (1, 2, 3, 4, None, None),
        (1, 2, 3, 4, 0, 0),
        (1, 2, 3, 4, 4326, 4326),
    ],
)
def test_st_makeenvelope_with_srid(eng, min_x, min_y, max_x, max_y, srid, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        "SELECT ST_SRID(ST_MakeEnvelope("
        f"{val_or_null(min_x)}, {val_or_null(min_y)}, "
        f"{val_or_null(max_x)}, {val_or_null(max_y)}, {val_or_null(srid)}))",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (None, None, None),
        (1, None, None),
        (None, 1, None),
        (1, 1, "POINT (1 1)"),
        (1.0, 1.0, "POINT (1 1)"),
        (10, -1.5, "POINT (10 -1.5)"),
    ],
)
def test_st_point(eng, x, y, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_Point({val_or_null(x)}, {val_or_null(y)})", expected
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("x", "y", "srid", "expected"),
    [
        (None, None, None, None),
        (1, 1, None, None),
        (1, 1, 0, 0),
        (1, 1, 4326, 4326),
        (1, 1, "4326", 4326),
    ],
)
def test_st_point_with_srid(eng, x, y, srid, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_SRID(ST_Point({val_or_null(x)}, {val_or_null(y)}, {val_or_null(srid)}))",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("x", "y", "z", "expected"),
    [
        (None, None, None, None),
        (1, None, None, None),
        (None, 1, None, None),
        (None, None, 1, None),
        (1, 1, 1, "POINT Z (1 1 1)"),
        (1.0, 1.0, 1.0, "POINT Z (1 1 1)"),
        (10, -1.5, 1.0, "POINT Z (10 -1.5 1)"),
    ],
)
def test_st_pointz(eng, x, y, z, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_PointZ({val_or_null(x)}, {val_or_null(y)}, {val_or_null(z)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("x", "y", "m", "expected"),
    [
        (None, None, None, None),
        (1, None, None, None),
        (None, 1, None, None),
        (None, None, 1, None),
        (1, 1, 1, "POINT M (1 1 1)"),
        (1.0, 1.0, 1.0, "POINT M (1 1 1)"),
        (10, -1.5, 1.0, "POINT M (10 -1.5 1)"),
    ],
)
def test_st_pointm(eng, x, y, m, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_PointM({val_or_null(x)}, {val_or_null(y)}, {val_or_null(m)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geometry", "expected", "expected_n"),
    [
        ("POINT (1 2)", "MULTIPOINT (1 2)", 1),
        ("LINESTRING (1 2, 3 4, 5 6)", "MULTIPOINT (1 2, 3 4, 5 6)", 3),
        (
            "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))",
            "MULTIPOINT (0 0, 10 0, 10 10, 0 10, 0 0)",
            5,
        ),
        (
            "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (1 1, 3 1, 1 3, 1 1))",
            "MULTIPOINT (0 0, 10 0, 10 10, 0 10, 0 0, 1 1, 3 1, 1 3, 1 1)",
            9,
        ),
        ("MULTIPOINT (1 2, 3 4, 5 6, 7 8)", "MULTIPOINT (1 2, 3 4, 5 6, 7 8)", 4),
        (
            "MULTILINESTRING ((1 2, 3 4), EMPTY, (5 6, 7 8))",
            "MULTIPOINT (1 2, 3 4, 5 6, 7 8)",
            4,
        ),
        (
            "MULTIPOLYGON (((0 0, 10 0, 10 10, 0 10, 0 0)), EMPTY, ((0 0, 5 0, 0 5, 0 0), (1 1, 3 1, 1 3, 1 1)))",
            "MULTIPOINT (0 0, 10 0, 10 10, 0 10, 0 0, 0 0, 5 0, 0 5, 0 0, 1 1, 3 1, 1 3, 1 1)",
            13,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING EMPTY, LINESTRING (3 4, 5 6))",
            "MULTIPOINT (1 2, 3 4, 5 6)",
            3,
        ),
        ("LINESTRING Z (1 2 3, 4 5 6, 7 8 9)", "MULTIPOINT Z (1 2 3, 4 5 6, 7 8 9)", 3),
        ("LINESTRING M (1 2 3, 4 5 6, 7 8 9)", "MULTIPOINT M (1 2 3, 4 5 6, 7 8 9)", 3),
        (
            "LINESTRING ZM (1 2 3 4, 5 6 7 8, 9 0 1 2)",
            "MULTIPOINT ZM (1 2 3 4, 5 6 7 8, 9 0 1 2)",
            3,
        ),
        ("POINT EMPTY", "MULTIPOINT EMPTY", 0),
        ("LINESTRING EMPTY", "MULTIPOINT EMPTY", 0),
        ("POLYGON EMPTY", "MULTIPOINT EMPTY", 0),
        ("MULTIPOINT EMPTY", "MULTIPOINT EMPTY", 0),
        ("MULTILINESTRING EMPTY", "MULTIPOINT EMPTY", 0),
        ("MULTIPOLYGON EMPTY", "MULTIPOINT EMPTY", 0),
        ("GEOMETRYCOLLECTION EMPTY", "MULTIPOINT EMPTY", 0),
        (None, None, None),
    ],
)
def test_st_points(eng, geometry, expected, expected_n):
    is_postgis = eng is PostGIS
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_Points({geom_or_null(geometry)})",
        expected,
    )
    eng.assert_query_result(
        f"SELECT ST_NPoints({geom_or_null(geometry)})",
        expected_n,
    )
    if not is_postgis:
        # ST_NumPoints is an alias for ST_NPoints in SedonaDB.
        # PostGIS still treats ST_NumPoints as LineString-only despite documentation.
        eng.assert_query_result(
            f"SELECT ST_NumPoints({geom_or_null(geometry)})",
            expected_n,
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geometry", "n", "expected"),
    [
        ("LINESTRING (1 2, 3 4, 5 6)", 1, "POINT (1 2)"),
        ("LINESTRING (1 2, 3 4, 5 6)", 2, "POINT (3 4)"),
        ("LINESTRING (1 2, 3 4, 5 6)", -1, "POINT (5 6)"),
        ("LINESTRING Z (1 2 3, 3 4 5, 5 6 7)", 1, "POINT Z (1 2 3)"),
        ("LINESTRING Z (1 2 3, 3 4 5, 5 6 7)", 2, "POINT Z (3 4 5)"),
        ("LINESTRING Z (1 2 3, 3 4 5, 5 6 7)", -1, "POINT Z (5 6 7)"),
        ("LINESTRING ZM (1 2 3 4, 3 4 5 6, 5 6 7 8)", 1, "POINT ZM (1 2 3 4)"),
        ("LINESTRING ZM (1 2 3 4, 3 4 5 6, 5 6 7 8)", 2, "POINT ZM (3 4 5 6)"),
        ("LINESTRING ZM (1 2 3 4, 3 4 5 6, 5 6 7 8)", -1, "POINT ZM (5 6 7 8)"),
        # invalid n
        ("LINESTRING (1 2, 3 4, 5 6)", 0, None),
        ("LINESTRING (1 2, 3 4, 5 6)", 4, None),
        ("LINESTRING (1 2, 3 4, 5 6)", -4, None),
        # other geometries
        ("POINT (1 2)", 1, None),
        ("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))", 1, None),
        ("MULTILINESTRING ((1 2, 3 4), (5 6, 7 8))", 1, None),
        ("GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6))", 1, None),
        # empty geometries
        ("POINT EMPTY", 1, None),
        ("LINESTRING EMPTY", 1, None),
        ("POLYGON EMPTY", 1, None),
        ("MULTIPOINT EMPTY", 1, None),
        ("MULTILINESTRING EMPTY", 1, None),
        ("MULTIPOLYGON EMPTY", 1, None),
        ("GEOMETRYCOLLECTION EMPTY", 1, None),
        # null
        (None, None, None),
        (None, 1, None),
    ],
)
def test_st_pointn(eng, geometry, n, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_PointN({geom_or_null(geometry)}, {val_or_null(n)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
def test_st_pointn_index_column(eng):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        """
        SELECT ST_PointN(ST_GeomFromText('LINESTRING (1 2, 3 4, 5 6)'), n)
        FROM (VALUES (1, 2), (2, NULL), (3, -1), (4, 0), (5, 4)) AS t(id, n)
        ORDER BY id
        """,
        [("POINT (3 4)",), (None,), ("POINT (5 6)",), (None,), (None,)],
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        ("POINT Z EMPTY", "POINT Z EMPTY"),
        ("LINESTRING Z EMPTY", "POINT Z EMPTY"),
        ("POLYGON Z EMPTY", "POINT Z EMPTY"),
        (None, None),
        ("POINT EMPTY", "POINT EMPTY"),
        ("LINESTRING EMPTY", "POINT EMPTY"),
        ("POLYGON EMPTY", "POINT EMPTY"),
        ("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))", "POINT (2 2)"),
        (
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))",
            "POINT (2 3)",
        ),
        ("LINESTRING (0 0, 1 1, 2 0)", "POINT (1 1)"),
        ("POINT (1 2)", "POINT (1 2)"),
        ("MULTIPOLYGON (((0 0, 4 0, 4 4, 0 4, 0 0)))", "POINT (2 2)"),
        ("MULTIPOINT ((2 3))", "POINT (2 3)"),
        (
            "MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))",
            "POINT (1 1)",
        ),
        (
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0)), POINT (10 10))",
            "POINT (2 2)",
        ),
    ],
)
def test_st_pointonsurface(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_PointOnSurface({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geometry", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("LINESTRING EMPTY", None),
        ("POLYGON EMPTY", None),
        ("MULTIPOINT EMPTY", None),
        ("MULTILINESTRING EMPTY", None),
        ("MULTIPOLYGON EMPTY", None),
        ("GEOMETRYCOLLECTION EMPTY", None),
        ("LINESTRING (1 2, 3 4, 5 6)", "POINT (1 2)"),
        ("LINESTRING Z (1 2 3, 3 4 5, 5 6 7)", "POINT Z (1 2 3)"),
        ("LINESTRING M (1 2 3, 3 4 5, 5 6 7)", "POINT M (1 2 3)"),
        ("LINESTRING ZM (1 2 3 4, 3 4 5 6, 5 6 7 8)", "POINT ZM (1 2 3 4)"),
        ("POINT (1 2)", "POINT (1 2)"),
        ("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))", "POINT (0 0)"),
        ("MULTIPOINT (0 0, 10 0, 10 10, 0 10, 0 0)", "POINT (0 0)"),
        ("MULTILINESTRING ((1 2, 3 4), (5 6, 7 8))", "POINT (1 2)"),
        ("MULTIPOLYGON (((0 0, 10 0, 10 10, 0 10, 0 0)))", "POINT (0 0)"),
        ("GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6))", "POINT (1 2)"),
        (
            "GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6))))",
            "POINT (1 2)",
        ),
    ],
)
def test_st_start_point(eng, geometry, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_StartPoint({geom_or_null(geometry)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geometry", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("LINESTRING EMPTY", None),
        ("POLYGON EMPTY", None),
        ("MULTIPOINT EMPTY", None),
        ("MULTILINESTRING EMPTY", None),
        ("MULTIPOLYGON EMPTY", None),
        ("GEOMETRYCOLLECTION EMPTY", None),
        ("LINESTRING (1 2, 3 4, 5 6)", "POINT (5 6)"),
        ("LINESTRING Z (1 2 3, 3 4 5, 5 6 7)", "POINT Z (5 6 7)"),
        ("LINESTRING M (1 2 3, 3 4 5, 5 6 7)", "POINT M (5 6 7)"),
        ("LINESTRING ZM (1 2 3 4, 3 4 5 6, 5 6 7 8)", "POINT ZM (5 6 7 8)"),
        ("POINT (1 2)", None),
        ("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))", None),
        ("MULTILINESTRING ((1 2, 3 4), (5 6, 7 8))", None),
    ],
)
def test_st_end_point(eng, geometry, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_EndPoint({geom_or_null(geometry)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("x", "y", "z", "m", "expected"),
    [
        (None, None, None, None, None),
        (1, None, None, None, None),
        (None, 1, None, None, None),
        (None, None, 1, None, None),
        (None, None, None, 1, None),
        (1, 1, 1, 1, "POINT ZM (1 1 1 1)"),
        (1.0, 1.0, 1.0, 1.0, "POINT ZM (1 1 1 1)"),
        (10, -1.5, 1.0, 1.0, "POINT ZM (10 -1.5 1 1)"),
    ],
)
def test_st_pointzm(eng, x, y, z, m, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_PointZM({val_or_null(x)}, {val_or_null(y)}, {val_or_null(z)}, {val_or_null(m)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (
            "LINESTRING(0 0, 0 1, 1 1, 1 0, 0 0)",
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
        ),
        (
            "POLYGON((0 0, 10 0, 10 10, 0 10, 0 0))",
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 0 10, 10 10, 10 0, 0 0)))",
        ),
        (
            "POLYGON((0 0, 10 0, 10 10, 0 10, 0 0), (2 2, 2 8, 8 8, 8 2, 2 2))",
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 0 10, 10 10, 10 0, 0 0), (2 2, 8 2, 8 8, 2 8, 2 2)), POLYGON ((2 2, 2 8, 8 8, 8 2, 2 2)))",
        ),
        (
            "MULTILINESTRING((0 0, 0 1, 1 1, 1 0, 0 0), (10 10, 10 11, 11 11, 11 10, 10 10))",
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)), POLYGON ((10 10, 10 11, 11 11, 11 10, 10 10)))",
        ),
        (
            "MULTILINESTRING((0 0, 10 0), (10 0, 10 10), (10 10, 0 0))",
            "GEOMETRYCOLLECTION (POLYGON ((10 0, 0 0, 10 10, 10 0)))",
        ),
        (
            "MULTIPOLYGON(((0 0, 1 0, 0 1, 0 0)), ((10 10, 11 10, 10 11, 10 10)))",
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 0 1, 1 0, 0 0)), POLYGON ((10 10, 10 11, 11 10, 10 10)))",
        ),
        (
            "GEOMETRYCOLLECTION(POINT(5 5), LINESTRING(0 0, 0 1, 1 1, 1 0, 0 0))",
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0)))",
        ),
        (
            "GEOMETRYCOLLECTION(GEOMETRYCOLLECTION(LINESTRING(0 0, 10 0)), LINESTRING(10 0, 10 10), LINESTRING(10 10, 0 0))",
            "GEOMETRYCOLLECTION (POLYGON ((10 0, 0 0, 10 10, 10 0)))",
        ),
        ("LINESTRING(0 0, 10 10)", "GEOMETRYCOLLECTION EMPTY"),
        ("POINT(0 0)", "GEOMETRYCOLLECTION EMPTY"),
        ("MULTIPOINT((0 0), (1 1))", "GEOMETRYCOLLECTION EMPTY"),
        ("LINESTRING EMPTY", "GEOMETRYCOLLECTION EMPTY"),
    ],
)
def test_st_polygonize(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Polygonize({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT Z EMPTY", None),
        ("POINT M EMPTY", None),
        ("POINT ZM EMPTY", None),
        ("POINT (1 2)", None),
        ("POINT Z (1 2 3)", None),
        ("POINT M (1 2 3.2)", 3.2),
        ("POINT ZM (1 2 3 -4)", -4),
    ],
)
def test_st_m(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_M({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT Z EMPTY", None),
        ("POINT M EMPTY", None),
        ("POINT ZM EMPTY", None),
        ("POINT (1.1 2)", 1.1),
        ("POINT Z (1 2 3)", 1),
        ("POINT M (1 2 3)", 1),
        ("POINT ZM (1 2 3 -4)", 1),
    ],
)
def test_st_x(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_X({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT Z EMPTY", None),
        ("POINT M EMPTY", None),
        ("POINT ZM EMPTY", None),
        ("POINT (1 2)", 2),
        ("POINT Z (1 2 3)", 2),
        ("POINT M (1 2 3)", 2),
        ("POINT ZM (1 2.2 3 -4)", 2.2),
    ],
)
def test_st_y(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Y({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT Z EMPTY", None),
        ("POINT M EMPTY", None),
        ("POINT ZM EMPTY", None),
        ("POINT (1 2)", None),
        ("POINT Z (1 2 3)", 3),
        ("POINT M (1 2 3)", None),
        ("POINT ZM (1 2 3 -4)", 3),
    ],
)
def test_st_z(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_Z({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT (1 2)", 1),
        ("POINT Z (1 2 3)", 1),
        ("POINT M (1 2 3)", 1),
        ("POINT ZM (1 2 3 4)", 1),
        ("MULTILINESTRING ((-1.1 0, 1 1), (2 2, 3 3))", -1.1),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 0),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1))",
            0,
        ),
        (
            "GEOMETRYCOLLECTION ZM (POINT ZM (1 2 3 4), LINESTRING ZM (3 4 5 6, 7 8 9 10), POLYGON ZM ((0 0 0 0, 1 0 0 0, 0 1 0 0, 0 0 0 0)))",
            0,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), GEOMETRYCOLLECTION (POINT (10 10)))",
            1,
        ),
    ],
)
def test_st_xmin(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_XMin({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT (1 2)", 2),
        ("POINT Z (1 2 3)", 2),
        ("POINT M (1 2 3)", 2),
        ("POINT ZM (1 2 3 4)", 2),
        ("MULTILINESTRING ((0 0, 1 1), (2 -2.2, 3 3))", -2.2),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 0),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1))",
            0,
        ),
        (
            "GEOMETRYCOLLECTION ZM (POINT ZM (1 2 3 4), LINESTRING ZM (3 4 5 6, 7 8 9 10), POLYGON ZM ((0 0 0 0, 1 0 0 0, 0 1 0 0, 0 0 0 0)))",
            0,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), GEOMETRYCOLLECTION (POINT (10 10)))",
            2,
        ),
    ],
)
def test_st_ymin(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_YMin({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT (1 2)", 1),
        ("POINT Z (1 2 3)", 1),
        ("POINT M (1 2 3)", 1),
        ("POINT ZM (1 2 3 4)", 1),
        ("MULTILINESTRING ((0 0, 1 1), (2 2, 3.3 3))", 3.3),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 1),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1))",
            1,
        ),
        (
            "GEOMETRYCOLLECTION ZM (POINT ZM (1 2 3 4), LINESTRING ZM (3 4 5 6, 7 8 9 10), POLYGON ZM ((0 0 0 0, 1 0 0 0, 0 1 0 0, 0 0 0 0)))",
            7,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), GEOMETRYCOLLECTION (POINT (10 10)))",
            10,
        ),
    ],
)
def test_st_xmax(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_XMax({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT (1 2)", 2),
        ("POINT Z (1 2 3)", 2),
        ("POINT M (1 2 3)", 2),
        ("POINT ZM (1 2 3 4)", 2),
        ("MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))", 3),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 1),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1))",
            1,
        ),
        (
            "GEOMETRYCOLLECTION ZM (POINT ZM (1 2 3 4), LINESTRING ZM (3 4 5 6, 7 8 9 10), POLYGON ZM ((0 0 0 0, 1 0 0 0, 0 1 0 0, 0 0 0 0)))",
            8,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), GEOMETRYCOLLECTION (POINT (10 10)))",
            10,
        ),
    ],
)
def test_st_ymax(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_YMax({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT (1 2)", None),
        ("POINT Z (1 2 3)", 3),
        ("POINT M (1 2 3)", None),
        ("POINT ZM (1 2 3 4)", 3),
        ("MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))", None),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", None),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1))",
            None,
        ),
        (
            "GEOMETRYCOLLECTION ZM (POINT ZM (1 2 3 4), LINESTRING ZM (3 4 5 6, 7 8 9 10), POLYGON ZM ((0 0 0 0, 1 0 0 0, 0 1 0 0, 0 0 0 0)))",
            0,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), GEOMETRYCOLLECTION (POINT (10 10)))",
            None,
        ),
        ("GEOMETRYCOLLECTION (LINESTRING Z (1 2 3, 4 5 6))", 3),
        ("GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (LINESTRING Z (1 2 3, 4 5 6)))", 3),
    ],
)
def test_st_zmin(eng, geom, expected):
    # PostGIS returns 0 instead of null for non-empty geometries that don't have a Z coordinate
    if eng == PostGIS and (
        expected is None and geom is not None and "EMPTY" not in geom
    ):
        expected = 0

    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_ZMin({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT (1 2)", None),
        ("POINT Z (1 2 3)", 3),
        ("POINT M (1 2 3)", None),
        ("POINT ZM (1 2 3 4)", 3),
        ("MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))", None),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", None),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1))",
            None,
        ),
        (
            "GEOMETRYCOLLECTION ZM (POINT ZM (1 2 3 4), LINESTRING ZM (3 4 5 6, 7 8 9 10), POLYGON ZM ((0 0 0 0, 1 0 0 0, 0 1 0 0, 0 0 0 0)))",
            9,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), GEOMETRYCOLLECTION (POINT (10 10)))",
            None,
        ),
        ("GEOMETRYCOLLECTION (LINESTRING Z (1 2 3, 4 5 6))", 6),
        ("GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (LINESTRING Z (1 2 3, 4 5 6)))", 6),
    ],
)
def test_st_zmax(eng, geom, expected):
    # PostGIS returns 0 instead of null for non-empty geometries that don't have a Z coordinate
    if eng == PostGIS and (
        expected is None and geom is not None and "EMPTY" not in geom
    ):
        expected = 0

    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_ZMax({geom_or_null(geom)})", expected)


# Note: PostGIS doesn't support MMin/MMax, so we only test SedonaDB
@pytest.mark.parametrize("eng", [SedonaDB])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT (1 2)", None),
        ("POINT Z (1 2 3)", None),
        ("POINT M (1 2 3)", 3),
        ("POINT ZM (1 2 3 4)", 4),
        ("MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))", None),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", None),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1))",
            None,
        ),
        (
            "GEOMETRYCOLLECTION ZM (POINT ZM (1 2 3 4), LINESTRING ZM (3 4 5 6, 7 8 9 10), POLYGON ZM ((0 0 0 -1.1, 1 0 0 0, 0 1 0 0, 0 0 0 0)))",
            -1.1,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), GEOMETRYCOLLECTION (POINT (10 10)))",
            None,
        ),
        ("GEOMETRYCOLLECTION (LINESTRING M (1 2 3, 4 5 6))", 3),
        ("GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (LINESTRING M (1 2 3, 4 5 6)))", 3),
        ("GEOMETRYCOLLECTION (POINT (0 0), LINESTRING M (1 2 3, 4 5 6))", 3),
    ],
)
def test_st_mmin(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_MMin({geom_or_null(geom)})", expected)


# Note: PostGIS doesn't support MMin/MMax, so we only test SedonaDB
@pytest.mark.parametrize("eng", [SedonaDB])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("POINT (1 2)", None),
        ("POINT Z (1 2 3)", None),
        ("POINT M (1 2 3)", 3),
        ("POINT ZM (1 2 3 4)", 4),
        ("MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))", None),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", None),
        (
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0)), LINESTRING (0 0, 1 1))",
            None,
        ),
        (
            "GEOMETRYCOLLECTION ZM (POINT ZM (1 2 3 4), LINESTRING ZM (3 4 5 6, 7 8 9 10), POLYGON ZM ((0 0 0 0, 1 0 0 0, 0 1 0 0, 0 0 0 0)))",
            10,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (3 4, 5 6), GEOMETRYCOLLECTION (POINT (10 10)))",
            None,
        ),
        ("GEOMETRYCOLLECTION (LINESTRING M (1 2 3, 4 5 6))", 6),
        ("GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (LINESTRING M (1 2 3, 4 5 6)))", 6),
        ("GEOMETRYCOLLECTION (POINT (0 0), LINESTRING M (1 2 3, 4 5 6))", 6),
    ],
)
def test_st_mmax(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_MMax({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        ("POINT EMPTY", "POINT EMPTY"),
        ("LINESTRING EMPTY", "LINESTRING EMPTY"),
        (None, None),
        ("POINT Z EMPTY", "POINT Z EMPTY"),
        ("POINT M EMPTY", "POINT M EMPTY"),
        ("POINT ZM EMPTY", "POINT ZM EMPTY"),
        ("LINESTRING Z EMPTY", "LINESTRING Z EMPTY"),
        ("LINESTRING M EMPTY", "LINESTRING M EMPTY"),
        ("LINESTRING ZM EMPTY", "LINESTRING ZM EMPTY"),
        ("POLYGON Z EMPTY", "POLYGON Z EMPTY"),
        ("POLYGON M EMPTY", "POLYGON M EMPTY"),
        ("POLYGON ZM EMPTY", "POLYGON ZM EMPTY"),
        # Already valid polygon should remain unchanged
        (
            "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))",
            "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))",
        ),
        # Self-intersecting polygon (bowtie) should be fixed
        (
            "POLYGON ((0 0, 2 2, 2 0, 0 2, 0 0))",
            "MULTIPOLYGON (((0 2, 1 1, 0 0, 0 2)), ((2 0, 1 1, 2 2, 2 0)))",
        ),
        # Polygon with incorrect ring orientation should be fixed
        (
            "POLYGON ((0 0, 0 3, 3 3, 3 0, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))",
            "POLYGON ((0 0, 0 3, 3 3, 3 0, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))",
        ),
        # Polygon with repeated points should be cleaned (Note: JTS 'make valid' might preserve the duplicate points in WKT but the effective geometry is valid)
        (
            "POLYGON ((0 0, 0 1, 0 1, 1 1, 1 0, 0 0, 0 0))",
            "POLYGON ((0 0, 0 1, 0 1, 1 1, 1 0, 0 0, 0 0))",
        ),
        # LineString that is already valid
        (
            "LINESTRING (0 0, 1 1, 2 2)",
            "LINESTRING (0 0, 1 1, 2 2)",
        ),
        # LineString with repeated points should be simplified
        (
            "LINESTRING (0 0, 0 0, 1 1, 1 1, 2 2)",
            "LINESTRING (0 0, 0 0, 1 1, 1 1, 2 2)",
        ),
        # MultiPolygon with invalid components (two bowtie polygons)
        (
            "MULTIPOLYGON (((0 0, 1 1, 1 0, 0 1, 0 0)), ((2 2, 3 3, 3 2, 2 3, 2 2)))",
            "MULTIPOLYGON (((0.5 0.5, 0 0, 0 1, 0.5 0.5)), ((0.5 0.5, 1 1, 1 0, 0.5 0.5)), ((2.5 2.5, 2 2, 2 3, 2.5 2.5)), ((2.5 2.5, 3 3, 3 2, 2.5 2.5)))",
        ),
        # Point geometry (always valid)
        (
            "POINT (1 1)",
            "POINT (1 1)",
        ),
        # GeometryCollection with mixed valid/invalid geometries
        (
            "GEOMETRYCOLLECTION (POINT (1 1), POLYGON ((0 0, 2 2, 2 0, 0 2, 0 0)))",
            "GEOMETRYCOLLECTION (POINT (1 1), MULTIPOLYGON (((0 2, 1 1, 0 0, 0 2)), ((2 0, 1 1, 2 2, 2 0))))",
        ),
        # Empty geometry
        (
            "POLYGON EMPTY",
            "POLYGON EMPTY",
        ),
        # Polygon with spike (almost self-intersecting)
        (
            "POLYGON ((0 0, 3 0, 3 3, 2 1, 1 3, 0 3, 0 0))",
            "POLYGON ((0 0, 3 0, 3 3, 2 1, 1 3, 0 3, 0 0))",
        ),
    ],
)
def test_st_makevalid(eng, geom, expected):
    eng = eng.create_or_skip()
    # PostGIS drops dimensional flags on empty simple geometries.
    if isinstance(eng, PostGIS) and geom is not None and geom.endswith(" EMPTY"):
        expected = f"{geom.split()[0]} EMPTY"
    result = f"ST_MakeValid({geom_or_null(geom)})"
    if expected is None or expected.endswith(" EMPTY") or geom == expected:
        eng.assert_query_result(f"SELECT {result}", expected)
    else:
        # Keep collection members observable even when they overlap spatially.
        eng.assert_query_result(
            f"SELECT ST_AsBinary(ST_Normalize({result})) = "
            f"ST_AsBinary(ST_Normalize({geom_or_null(expected)}))",
            True,
        )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        (
            "POINT (1 1)",
            float("inf"),
        ),
        (
            "LINESTRING (0 0, 1 1, 2 2)",
            1.4142135623730951,
        ),
        (
            "LINESTRING (5 107, 54 84, 101 100)",
            49.64876634922564,
        ),
        (
            "LINESTRING(0 0,0 0,1 1,1 1,2 2)",
            1.4142135623730951,
        ),
        (
            "POLYGON((0 0,0 3,3 3,3 0,0 0),(1 1,1 2,2 2,2 1,1 1))",
            1.0,
        ),
        (
            "POLYGON((0 0,0 1,0 1,1 1,1 0,0 0,0 0))",
            1.0,
        ),
        (
            "POLYGON EMPTY",
            float("inf"),
        ),
        (
            "POLYGON((0 0,3 0,3 3,2 1,1 3,0 3,0 0))",
            1.0,
        ),
        (
            "MULTIPOINT (10 40, 40 30)",
            31.622776601683793,
        ),
        (
            "MULTIPOINT ((10 10), (20 20), (30 30))",
            14.142135623730951,
        ),
        (
            "MULTILINESTRING ((10 10, 20 20), (30 30, 40 40))",
            14.142135623730951,
        ),
        (
            "MULTILINESTRING ((5 5, 10 5, 10 15), (20 20, 25 10))",
            5.0,
        ),
        (
            "MULTIPOLYGON(((26 125, 26 200, 126 200, 126 125, 26 125 ),( 51 150, 101 150, 76 175, 51 150 )),(( 151 100, 151 200, 176 175, 151 100 )))",
            25.0,
        ),
        (
            "GEOMETRYCOLLECTION(POINT(1 1),MULTIPOLYGON(((0 2,1 1,0 0,0 2)),((2 0,1 1,2 2,2 0))))",
            1.0,
        ),
    ],
)
def test_st_minimum_clearance(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_MinimumClearance({geom_or_null(geom)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (
            None,
            None,
        ),
        (
            "POLYGON ((0 0, 1 0, 1 1, 0.5 3.2e-4, 0 0))",
            "LINESTRING (0.5 0.00032, 0.5 0)",
        ),
        (
            "MULTIPOLYGON(((26 125, 26 200, 126 200, 126 125, 26 125 ),( 51 150, 101 150, 76 175, 51 150 )),(( 151 100, 151 200, 176 175, 151 100 )))",
            "LINESTRING (76 175, 76 150)",
        ),
        (
            "LINESTRING (5 107, 54 84, 101 100)",
            "LINESTRING (54 84, 101 100)",
        ),
        (
            "POLYGON((0 0,0 3,3 3,3 0,0 0),(1 1,1 2,2 2,2 1,1 1))",
            "LINESTRING (1 1, 1 2)",
        ),
        (
            "POLYGON((0 0,0 1,0 1,1 1,1 0,0 0,0 0))",
            "LINESTRING (0 0, 0 1)",
        ),
        (
            "LINESTRING (0 0, 1 1, 2 2)",
            "LINESTRING (0 0, 1 1)",
        ),
        (
            "MULTIPOLYGON(((0.5 0.5,0 0,0 1,0.5 0.5)),((0.5 0.5,1 1,1 0,0.5 0.5)),((2.5 2.5,2 2,2 3,2.5 2.5)),((2.5 2.5,3.5 3.5,3.5 1.5,2.5 2.5)))",
            "LINESTRING (2.5 2.5, 2 2.5)",
        ),
        (
            "POINT (1 1)",
            "LINESTRING EMPTY",
        ),
        (
            "GEOMETRYCOLLECTION(POINT(1 1),MULTIPOLYGON(((0 2,1 1,0 0,0 2)),((2 0,1 1,2 2,2 0))))",
            "LINESTRING (1 1, 2 1)",
        ),
        (
            "POLYGON EMPTY",
            "LINESTRING EMPTY",
        ),
        (
            "POLYGON((0 0,3 0,3 3,2 1,1 3,0 3,0 0))",
            "LINESTRING (1 3, 0 3)",
        ),
    ],
)
def test_st_minimum_clearance_line(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_MinimumClearanceLine({geom_or_null(geom)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT (0 0)", "Valid Geometry"),
        ("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))", "Valid Geometry"),
        ("POLYGON ((0 0, 1 1, 0 1, 1 0, 0 0))", "Self-intersection%"),
        ("POLYGON((0 0, 2 0, 1 1, 2 2, 0 2, 1 1, 0 0))", "Ring Self-intersection%"),
    ],
)
def test_st_isvalidreason(eng, geom, expected):
    eng = eng.create_or_skip()
    if expected is not None and "%" in str(expected):
        query = f"SELECT ST_IsValidReason({geom_or_null(geom)}) LIKE '{expected}'"
        eng.assert_query_result(query, True)
    else:
        query = f"SELECT ST_IsValidReason({geom_or_null(geom)})"
        eng.assert_query_result(query, expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "tolerance", "expected"),
    [
        ("POINT Z EMPTY", 1, "POINT Z EMPTY"),
        ("POINT M EMPTY", 1, "POINT M EMPTY"),
        ("POINT ZM EMPTY", 1, "POINT ZM EMPTY"),
        ("LINESTRING Z EMPTY", 1, "LINESTRING Z EMPTY"),
        ("LINESTRING M EMPTY", 1, "LINESTRING M EMPTY"),
        ("LINESTRING ZM EMPTY", 1, "LINESTRING ZM EMPTY"),
        ("POLYGON Z EMPTY", 1, "POLYGON Z EMPTY"),
        ("POLYGON M EMPTY", 1, "POLYGON M EMPTY"),
        ("POLYGON ZM EMPTY", 1, "POLYGON ZM EMPTY"),
        # TODO: PostGIS fails without explicit ::GEOMETRY type cast, but casting
        # doesn't work on SedonaDB yet.
        # (None, 2, None),
        # (None, None, None),
        ("LINESTRING (0 0, 1 1, 2 2)", None, None),
        ("LINESTRING (0 0, 1 1, 2 0, 3 1, 4 0)", 1.5, "LINESTRING (0 0, 4 0)"),
        (
            "LINESTRING (0 0, 1 1, 2 0, 3 1, 4 0)",
            0.0,
            "LINESTRING (0 0, 1 1, 2 0, 3 1, 4 0)",
        ),
        (
            "POLYGON ((0 0, 0 10, 1 11, 10 10, 10 0, 0 0))",
            1.5,
            "POLYGON ((0 0, 0 10, 10 10, 10 0, 0 0))",
        ),
        ("POINT (10 20)", 10.0, "POINT (10 20)"),
        ("LINESTRING EMPTY", 1.0, "LINESTRING EMPTY"),
        ("POINT EMPTY", 1.0, "POINT EMPTY"),
        ("POLYGON EMPTY", 1.0, "POLYGON EMPTY"),
        ("LINESTRING (0 0, 0 1)", 1.0, "LINESTRING (0 0, 0 1)"),
        (
            "LINESTRING (0 0, 0 10, 0 51, 50 20, 30 20, 7 32)",
            2.0,
            "LINESTRING (0 0, 0 51, 50 20, 30 20, 7 32)",
        ),
        (
            "LINESTRING (0 0, 0 10, 0 51, 50 20, 30 20, 7 32)",
            10.0,
            "LINESTRING (0 0, 0 51, 50 20, 7 32)",
        ),
        (
            "LINESTRING (0 0, 0 10, 0 51, 50 20, 30 20, 7 32)",
            50.0,
            "LINESTRING (0 0, 7 32)",
        ),
        ("MULTIPOINT ((0 0), (1 1))", 1.0, "MULTIPOINT (0 0, 1 1)"),
        (
            "POLYGON ((0 0, 1 0, 2 0, 3 0, 4 0, 4 1, 4 2, 4 3, 4 4, 3 4, 2 4, 1 4, 0 4, 0 3, 0 2, 0 1, 0 0))",
            1.5,
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))",
        ),
        # Collapsed
        ("LINESTRING(0 0, 1 0, 2 0.1, 3 0)", 5.0, "LINESTRING (0 0, 3 0)"),
        ("LINESTRING(0 0, 0.1 0.1, 0.2 0.2)", 1.0, "LINESTRING (0 0, 0.2 0.2)"),
        (
            "MULTIPOINT((0 0), (0.1 0.1), (5 5))",
            1.0,
            "MULTIPOINT (0 0, 0.1 0.1, 5 5)",
        ),
        (
            "MULTILINESTRING((0 0, 5 0.1, 10 0), (20 20, 21 21, 22 22))",
            1.0,
            "MULTILINESTRING ((0 0, 10 0), (20 20, 22 22))",
        ),
        (
            "MULTIPOLYGON(((0 0, 0.1 0, 0.1 0.1, 0 0.1, 0 0)), ((10 10, 20 10, 20 20, 10 20, 10 10)))",
            1.0,
            "MULTIPOLYGON (((10 10, 20 10, 20 20, 10 20, 10 10)))",
        ),
        (
            "POLYGON((0 0, 0 100, 1 101, 100 100, 100 0, 0 0), (20 20, 20 80, 21 81, 80 80, 80 20, 20 20))",
            10.0,
            "POLYGON ((0 0, 0 100, 100 100, 100 0, 0 0), (20 20, 20 80, 80 80, 80 20, 20 20))",
        ),
        (
            "POLYGON((0 0, 0 100, 100 100, 100 0, 0 0), (40 40, 40.1 40, 40.1 40.1, 40 40.1, 40 40))",
            1.0,
            "POLYGON ((0 0, 0 100, 100 100, 100 0, 0 0))",
        ),
        (
            "MULTILINESTRING((0 0, 1 0.1, 2 0.2, 3 0), (10 10, 11 10, 12 10), (20 20, 21 25, 22 20))",
            1.0,
            "MULTILINESTRING ((0 0, 3 0), (10 10, 12 10), (20 20, 21 25, 22 20))",
        ),
        (
            "MULTIPOLYGON(((0 0, 100 0, 100 100, 0 100, 0 0)), ((200 200, 200.1 200, 200.1 200.1, 200 200.1, 200 200)))",
            1.0,
            "MULTIPOLYGON (((0 0, 100 0, 100 100, 0 100, 0 0)))",
        ),
        (
            "MULTIPOLYGON(((0 0, 10 0, 10 10, 0 10, 0 0)), ((20 20, 20.1 20, 20.1 20.1, 20 20.1, 20 20)), ((30 30, 40 30, 40 40, 30 40, 30 30)))",
            1.0,
            "MULTIPOLYGON (((0 0, 10 0, 10 10, 0 10, 0 0)), ((30 30, 40 30, 40 40, 30 40, 30 30)))",
        ),
        (
            "GEOMETRYCOLLECTION(POINT(0 0), LINESTRING(10 10, 11 10.1, 12 10), POLYGON((20 20, 30 20, 30 30, 20 30, 20 20)))",
            1.0,
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (10 10, 12 10), POLYGON ((20 20, 30 20, 30 30, 20 30, 20 20)))",
        ),
        (
            "GEOMETRYCOLLECTION(GEOMETRYCOLLECTION(POINT(0 0)), LINESTRING(10 10, 11 10.1, 12 10))",
            1.0,
            "GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (POINT (0 0)), LINESTRING (10 10, 12 10))",
        ),
        (
            "GEOMETRYCOLLECTION(MULTIPOINT((0 0), (1 1)), MULTILINESTRING((10 10, 11 10.1, 12 10), (20 20, 21 21)))",
            1.0,
            "GEOMETRYCOLLECTION (MULTIPOINT (0 0, 1 1), MULTILINESTRING ((10 10, 12 10), (20 20, 21 21)))",
        ),
        ("LINESTRING(0 0, 1 0, 2 0, 3 0, 4 0, 5 0)", 0.0, "LINESTRING (0 0, 5 0)"),
        ("LINESTRING(0 0, 1 0.01, 2 0.02, 3 0.01, 4 0)", 0.1, "LINESTRING (0 0, 4 0)"),
        (
            "LINESTRING(0 0, 0.00001 0.00001, 0.00002 0.00002)",
            1.0,
            "LINESTRING (0 0, 0.00002 0.00002)",
        ),
        (
            "LINESTRING(0 0, 10 0, 10 10, 5 15, 0 10, 0 0)",
            5.0,
            "LINESTRING (0 0, 10 0, 5 15, 0 0)",
        ),
    ],
)
def test_st_simplify(eng, geom, tolerance, expected):
    # PostGIS incorrectly returns LINESTRING EMPTY here, so we skip this case for PostGIS.
    if eng == PostGIS and geom == "POLYGON EMPTY":
        pytest.skip("PostGIS's result for POLYGON EMPTY is incorrect")
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_Simplify({geom_or_null(geom)}, {val_or_null(tolerance)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "tolerance", "expected"),
    [
        ("POINT Z EMPTY", 1, "POINT Z EMPTY"),
        ("POINT M EMPTY", 1, "POINT M EMPTY"),
        ("POINT ZM EMPTY", 1, "POINT ZM EMPTY"),
        ("LINESTRING Z EMPTY", 1, "LINESTRING Z EMPTY"),
        ("LINESTRING M EMPTY", 1, "LINESTRING M EMPTY"),
        ("LINESTRING ZM EMPTY", 1, "LINESTRING ZM EMPTY"),
        ("POLYGON Z EMPTY", 1, "POLYGON Z EMPTY"),
        ("POLYGON M EMPTY", 1, "POLYGON M EMPTY"),
        ("POLYGON ZM EMPTY", 1, "POLYGON ZM EMPTY"),
        # removes intermediate point
        (
            "LINESTRING (0 0, 0 10, 0 51, 50 20, 30 20, 7 32)",
            2,
            "LINESTRING (0 0, 0 51, 50 20, 30 20, 7 32)",
        ),
        # Short linestring preserves endpoints
        (
            "LINESTRING (0 0, 0 10)",
            20,
            "LINESTRING (0 0, 0 10)",
        ),
        # Null handling
        (None, 2, None),
        (None, None, None),
        ("LINESTRING (0 0, 0 10)", None, None),
        # Empty geometries
        ("LINESTRING EMPTY", 2, "LINESTRING EMPTY"),
        ("POINT EMPTY", 2, "POINT EMPTY"),
        ("POLYGON EMPTY", 2, "POLYGON EMPTY"),
        #  inner ring simplified
        (
            "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (5 5, 5 6, 6 6, 8 5, 5 5))",
            20,
            "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (5 5, 5 6, 8 5, 5 5))",
        ),
        # second polygon's inner ring simplified
        (
            "MULTIPOLYGON (((100 100, 100 130, 130 130, 130 100, 100 100)), ((0 0, 10 0, 10 10, 0 10, 0 0), (5 5, 5 6, 6 6, 8 5, 5 5)))",
            20,
            "MULTIPOLYGON (((100 100, 100 130, 130 130, 130 100, 100 100)), ((0 0, 10 0, 10 10, 0 10, 0 0), (5 5, 5 6, 8 5, 5 5)))",
        ),
    ],
)
def test_st_simplifypreservetopology(eng, geom, tolerance, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_SimplifyPreserveTopology({geom_or_null(geom)}, {val_or_null(tolerance)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("input", "reference", "tolerance", "expected"),
    [
        (None, None, None, None),
        (None, "POINT (1 2)", 0.5, None),
        ("POINT (1 2)", None, 0.5, None),
        ("POINT (1 2)", "POINT (1 2)", None, None),
        (
            "POINT EMPTY",
            "POINT (1 2)",
            0.5,
            "POINT EMPTY",
        ),
        (
            "LINESTRING EMPTY",
            "POINT (1 2)",
            0.5,
            "LINESTRING EMPTY",
        ),
        (
            "POLYGON EMPTY",
            "POINT (1 2)",
            0.5,
            "POLYGON EMPTY",
        ),
        (
            "MULTIPOLYGON EMPTY",
            "POINT (1 2)",
            0.5,
            "MULTIPOLYGON EMPTY",
        ),
        (
            "GEOMETRYCOLLECTION EMPTY",
            "POINT (1 2)",
            0.5,
            "GEOMETRYCOLLECTION EMPTY",
        ),
        (
            "MULTIPOLYGON(((26 125, 26 200, 126 200, 126 125, 26 125 ),( 51 150, 101 150, 76 175, 51 150 )),(( 151 100, 151 200, 176 175, 151 100 )))",
            "LINESTRING (5 107, 54 84, 101 100)",
            25.0 * 1.01,
            "MULTIPOLYGON (((26 125, 26 200, 126 200, 126 125, 101 100, 26 125), (51 150, 101 150, 76 175, 51 150)), ((151 100, 151 200, 176 175, 151 100)))",
        ),
        (
            "MULTIPOLYGON((( 26 125, 26 200, 126 200, 126 125, 26 125 ),( 51 150, 101 150, 76 175, 51 150 )),(( 151 100, 151 200, 176 175, 151 100 )))",
            "LINESTRING (5 107, 54 84, 101 100)",
            25.0 * 1.25,
            "MULTIPOLYGON (((5 107, 26 200, 126 200, 126 125, 101 100, 54 84, 5 107), (51 150, 101 150, 76 175, 51 150)), ((151 100, 151 200, 176 175, 151 100)))",
        ),
        (
            "LINESTRING (5 107, 54 84, 101 100)",
            "MULTIPOLYGON(((26 125, 26 200, 126 200, 126 125, 26 125),(51 150, 101 150, 76 175, 51 150 )),((151 100, 151 200, 176 175, 151 100)))",
            25.0 * 1.01,
            "LINESTRING (5 107, 26 125, 54 84, 101 100)",
        ),
        (
            "LINESTRING (5 107, 54 84, 101 100)",
            "MULTIPOLYGON(((26 125, 26 200, 126 200, 126 125, 26 125),(51 150, 101 150, 76 175, 51 150 )),((151 100, 151 200, 176 175, 151 100)))",
            25.0 * 1.25,
            "LINESTRING (26 125, 54 84, 101 100)",
        ),
        (
            "POINT (1.1 2.1)",
            "POINT (1 2)",
            0.5,
            "POINT (1 2)",
        ),  # Should snap to reference
        (
            "POINT (5.9 6.9)",
            "POINT (6 7)",
            0.5,
            "POINT (6 7)",
        ),  # Should snap to reference
        (
            "LINESTRING (0.9 0.9, 2.1 2.1, 4.9 4.9)",
            "POINT (1 1)",
            0.5,
            "LINESTRING (1 1, 2.1 2.1, 4.9 4.9)",  # First and last vertices snap
        ),
        (
            "LINESTRING (10.1 10.1, 12 12)",
            "MULTIPOINT ((5 5), (10 10))",
            0.5,
            "LINESTRING (10 10, 12 12)",  # First vertex snaps
        ),
        (
            "POLYGON ((0.9 0.9, 0.9 3.1, 3.1 3.1, 3.1 0.9, 0.9 0.9))",
            "LINESTRING (1 1, 1 3, 3 3, 3 1, 1 1)",
            0.5,
            "POLYGON ((1 1, 1 3, 3 3, 3 1, 1 1))",  # All vertices snap
        ),
        (
            "POLYGON ((5 5, 5 8, 8 8, 8 5, 5 5))",
            "LINESTRING (4.9 4.9, 4.9 8.1, 8.1 8.1, 8.1 4.9, 4.9 4.9)",
            0.5,
            "POLYGON ((4.9 4.9, 4.9 8.1, 8.1 8.1, 8.1 4.9, 4.9 4.9))",  # Partial snapping
        ),
        (
            "MULTILINESTRING ((0.9 0.9, 2 2), (3.1 3.1, 4 4))",
            "MULTIPOINT ((1 1), (3 3))",
            0.5,
            "MULTILINESTRING ((1 1, 2 2), (3 3, 4 4))",  # Endpoints snap
        ),
        (
            "MULTIPOINT (0.9 0.9, 2.1 2.1, 3.9 3.9)",
            "LINESTRING (1 1, 2 2, 3 3, 4 4)",
            0.5,
            "MULTIPOINT (1 1, 2 2, 4 4)",  # Points snap to line
        ),
        (
            "POINT (1.1 2.1)",
            "POINT (1 2)",
            0.5,
            "POINT (1 2)",
        ),  # Snaps within tolerance
        (
            "POINT (1.6 2.6)",
            "POINT (1 2)",
            0.5,
            "POINT (1.6 2.6)",
        ),  # No snap (outside tolerance)
        (
            "LINESTRING (0 0, 10 10)",
            "POINT (5 5)",
            1.0,
            "LINESTRING (0 0, 5 5, 10 10)",  # Vertex inserted on line
        ),
        ("POINT (5 5)", "POINT (5 5)", 0.0, "POINT (5 5)"),  # Exact match, no change
        (
            "POLYGON ((0.9 0.9, 0.9 5.1, 5.1 5.1, 5.1 0.9, 0.9 0.9), (1.9 1.9, 1.9 4.1, 4.1 4.1, 4.1 1.9, 1.9 1.9))",
            "POLYGON ((1 1, 1 5, 5 5, 5 1, 1 1), (2 2, 2 4, 4 4, 4 2, 2 2))",
            0.5,
            "POLYGON ((1 1, 1 5, 5 5, 5 1, 1 1), (2 2, 2 4, 4 4, 4 2, 2 2))",
        ),
        (
            "LINESTRING (0.1 0.1, 0.2 0.2, 0.3 0.3, 0.4 0.4, 0.5 0.5, 0.6 0.6, 0.7 0.7, 0.8 0.8, 0.9 0.9)",
            "LINESTRING (0 0, 1 1)",
            0.5,
            "LINESTRING (0 0, 0.2 0.2, 0.3 0.3, 0.4 0.4, 0.5 0.5, 0.6 0.6, 0.7 0.7, 0.8 0.8, 1 1)",
        ),
        (
            "POINT (1 2)",
            "POINT (3 4)",
            0.5,
            "POINT (1 2)",
        ),  # No snap (outside tolerance)
    ],
)
def test_st_snap(eng, input, reference, tolerance, expected):
    # PostGIS incorrectly returns LINESTRING EMPTY here, so we skip this case for PostGIS.
    if eng == PostGIS and input == "POLYGON EMPTY":
        pytest.skip("PostGIS's result for POLYGON EMPTY is incorrect")
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_Snap({geom_or_null(input)}, {geom_or_null(reference)}, {val_or_null(tolerance)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", 0),
        ("POINT Z EMPTY", 2),
        ("POINT M EMPTY", 1),
        ("POINT ZM EMPTY", 3),
        ("POINT Z (0 0 0)", 2),
        ("POINT M (0 0 0)", 1),
        ("POINT ZM (0 0 0 0)", 3),
        ("LINESTRING EMPTY", 0),
        ("LINESTRING Z EMPTY", 2),
        ("LINESTRING Z (0 0 0, 1 1 1)", 2),
        ("POLYGON EMPTY", 0),
        ("MULTIPOINT ((0 0), (1 1))", 0),
        ("MULTIPOINT Z ((0 0 0))", 2),
        ("MULTIPOINT ZM ((0 0 0 0))", 3),
        ("GEOMETRYCOLLECTION EMPTY", 0),
        ("GEOMETRYCOLLECTION (POINT Z (0 0 0))", 2),
        ("GEOMETRYCOLLECTION Z (POINT Z (0 0 0))", 2),
        ("GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (POINT Z (0 0 0)))", 2),
    ],
)
def test_st_zmflag(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(f"SELECT ST_ZmFlag({geom_or_null(geom)})", expected)


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT EMPTY", None),
        ("LINESTRING EMPTY", None),
        ("POLYGON EMPTY", 0),
        ("MULTIPOINT EMPTY", None),
        ("MULTILINESTRING EMPTY", None),
        ("MULTIPOLYGON EMPTY", None),
        ("GEOMETRYCOLLECTION EMPTY", None),
        ("POINT (1 2)", None),
        ("LINESTRING (0 0, 1 1, 2 2)", None),
        ("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))", 0),
        ("MULTIPOINT ((0 0), (1 1))", None),
        ("MULTILINESTRING ((0 0, 0 1, 1 1, 0 0),(0 0, 1 1))", None),
        ("GEOMETRYCOLLECTION (LINESTRING (0 0, 0 1, 1 1, 0 0))", None),
        (
            "POLYGON ((0 0,6 0,6 6,0 6,0 0),(2 2,4 2,4 4,2 4,2 2))",
            1,
        ),
        (
            "POLYGON ((0 0,10 0,10 6,0 6,0 0), (1 1,2 1,2 5,1 5,1 1),(8 5,8 4,9 4,9 5,8 5))",
            2,
        ),
        (
            "MULTIPOLYGON (((0 0, 5 0, 5 5, 0 5, 0 0), (1 1, 2 1, 2 2, 1 2, 1 1)),((10 10, 14 10, 14 14, 10 14, 10 10)))",
            None,
        ),
        (
            "GEOMETRYCOLLECTION (POINT (1 2),POLYGON ((0 0, 3 0, 3 3, 0 3, 0 0)))",
            None,
        ),
    ],
)
def test_st_numinteriorrings_basic(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_NumInteriorRings({geom_or_null(geom)})",
        expected,
    )
    eng.assert_query_result(
        f"SELECT ST_NumInteriorRing({geom_or_null(geom)})",
        expected,
    )


@pytest.mark.parametrize("eng", [SedonaDB, PostGIS])
@pytest.mark.parametrize(
    ("geom", "expected"),
    [
        (None, None),
        ("POINT (1 2)", 0),
        ("LINESTRING (0 0, 1 1, 2 2)", 0),
        ("MULTIPOINT ((0 0), (1 1))", 0),
        ("MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))", 0),
        ("POINT EMPTY", 0),
        ("MULTIPOINT EMPTY", 0),
        ("LINESTRING EMPTY", 0),
        ("MULTILINESTRING EMPTY", 0),
        ("MULTIPOINT ((0 0), (1 1))", 0),
        ("MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))", 0),
        ("POINT EMPTY", 0),
        ("MULTIPOINT EMPTY", 0),
        ("LINESTRING EMPTY", 0),
        ("MULTILINESTRING EMPTY", 0),
        ("GEOMETRYCOLLECTION EMPTY", 0),
        ("POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))", 1),
        ("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1))", 2),
        (
            "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0), (1 1, 1 2, 2 2, 2 1, 1 1), (5 5, 5 6, 6 6, 6 5, 5 5))",
            3,
        ),
        (
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((10 10, 20 10, 20 20, 10 20, 10 10), (12 12, 12 14, 14 14, 14 12, 12 12)))",
            3,
        ),
        ("POLYGON Z ((0 0 1, 1 0 1, 1 1 1, 0 1 1, 0 0 1))", 1),
        ("GEOMETRYCOLLECTION(POINT(1 1), POLYGON((0 0, 1 0, 1 1, 0 0)))", 1),
        (
            "GEOMETRYCOLLECTION(POINT(2 3), LINESTRING(0 0, 1 1, 2 2), POLYGON((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 2 1, 2 2, 1 2, 1 1)), MULTIPOLYGON(((5 5, 6 5, 6 6, 5 6, 5 5)), ((10 10, 12 10, 12 12, 10 12, 10 10), (10.5 10.5, 11 10.5, 11 11, 10.5 11, 10.5 10.5))), GEOMETRYCOLLECTION(POLYGON((20 20, 22 20, 22 22, 20 22, 20 20)), POINT(30 30)))",
            6,
        ),
    ],
)
def test_st_NRings(eng, geom, expected):
    eng = eng.create_or_skip()
    eng.assert_query_result(
        f"SELECT ST_NRings({geom_or_null(geom)})",
        expected,
    )
