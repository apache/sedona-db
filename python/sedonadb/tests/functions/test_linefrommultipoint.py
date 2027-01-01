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

import pyarrow as pa
import pytest
from sedonadb.testing import PostGIS, SedonaDB, geom_or_null


DIMENSIONS = [
    pytest.param("", "4 3, 4 3, 1 2, -5 6", 0, id="xy"),
    pytest.param(" Z", "4 3 7, 4 3 7, 1 2 8, -5 6 9", 2, id="xyz"),
    pytest.param(" M", "4 3 10, 4 3 10, 1 2 11, -5 6 12", 1, id="xym"),
    pytest.param(" ZM", "4 3 7 10, 4 3 7 10, 1 2 8 11, -5 6 9 12", 3, id="xyzm"),
]

EMPTY_GEOMETRIES = [
    "POINT{dims} EMPTY",
    "LINESTRING{dims} EMPTY",
    "POLYGON{dims} EMPTY",
    "MULTIPOINT{dims} EMPTY",
    "MULTILINESTRING{dims} EMPTY",
    "MULTIPOLYGON{dims} EMPTY",
    "GEOMETRYCOLLECTION{dims} EMPTY",
    "MULTIPOINT{dims} (EMPTY)",
    "MULTIPOINT{dims} (EMPTY, EMPTY)",
    "MULTILINESTRING{dims} (EMPTY, EMPTY)",
    "MULTIPOLYGON{dims} (EMPTY, EMPTY)",
    "GEOMETRYCOLLECTION{dims} (POINT{dims} EMPTY, "
    "GEOMETRYCOLLECTION{dims} (LINESTRING{dims} EMPTY))",
]

UNSUPPORTED_GEOMETRIES = [
    "POINT (1 2)",
    "LINESTRING (1 2, 3 4)",
    "POLYGON ((0 0, 1 0, 0 1, 0 0))",
    "MULTILINESTRING ((1 2, 3 4))",
    "MULTIPOLYGON (((0 0, 1 0, 0 1, 0 0)))",
    "GEOMETRYCOLLECTION (POINT (1 2), POINT (3 4))",
    "GEOMETRYCOLLECTION (MULTIPOINT (1 2, 3 4))",
]


@pytest.fixture(params=[SedonaDB, PostGIS], ids=["sedonadb", "postgis"])
def eng(request):
    with request.param.create_or_skip() as eng:
        yield eng


@pytest.mark.parametrize(("dims", "coords", "zmflag"), DIMENSIONS)
@pytest.mark.parametrize("parenthesized", [False, True])
def test_st_linefrommultipoint(eng, dims, coords, zmflag, parenthesized):
    # Exact WKT checks vertex order, duplicates, every ordinate, and the
    # distinction between XYZ and XYM. Topological equality would miss these.
    points = coords
    if parenthesized:
        points = ", ".join(f"({coord})" for coord in coords.split(", "))
    geom = geom_or_null(f"MULTIPOINT{dims} ({points})")
    eng.assert_query_result(
        f"SELECT g, ST_Zmflag(g) FROM (SELECT ST_LineFromMultiPoint({geom}) AS g) t",
        (f"LINESTRING{dims} ({coords})", str(zmflag)),
    )


@pytest.mark.parametrize("dims", ["", " Z", " M", " ZM"])
@pytest.mark.parametrize("geometry", EMPTY_GEOMETRIES)
def test_st_linefrommultipoint_empty(eng, dims, geometry):
    geom = geom_or_null(geometry.format(dims=dims))
    sql = f"SELECT ST_LineFromMultiPoint({geom})"
    if isinstance(eng, PostGIS) and not geometry.startswith("MULTIPOINT"):
        # PostGIS rejects other input types, even when empty. SedonaDB treats
        # all empty types alike, including collections of empty members.
        with pytest.raises(Exception, match="input must be a multipoint"):
            eng.execute_and_collect(sql)
    else:
        eng.assert_query_result(sql, f"LINESTRING{dims} EMPTY")


def test_st_linefrommultipoint_null(eng):
    eng.assert_query_result("SELECT ST_LineFromMultiPoint(NULL)", None)


@pytest.mark.parametrize("geometry", UNSUPPORTED_GEOMETRIES)
def test_st_linefrommultipoint_unsupported(eng, geometry):
    sql = f"SELECT ST_LineFromMultiPoint({geom_or_null(geometry)})"
    if isinstance(eng, PostGIS):
        # SedonaDB returns NULL for non-empty inputs of unsupported types;
        # PostGIS raises an error instead.
        with pytest.raises(Exception, match="input must be a multipoint"):
            eng.execute_and_collect(sql)
    else:
        eng.assert_query_result(sql, None)


@pytest.mark.parametrize(("dims", "coords", "zmflag"), DIMENSIONS)
def test_st_linefrommultipoint_empty_members(eng, dims, coords, zmflag):
    points = ", EMPTY, ".join(f"({coord})" for coord in coords.split(", "))
    geom = geom_or_null(f"MULTIPOINT{dims} (EMPTY, {points}, EMPTY)")
    sql = f"SELECT g, ST_Zmflag(g) FROM (SELECT ST_LineFromMultiPoint({geom}) AS g) t"
    if isinstance(eng, PostGIS):
        # PostGIS accepts all-empty MultiPoints but errors when empty points
        # are mixed with vertices. SedonaDB skips the empty members.
        with pytest.raises(Exception, match="n=0 and npoints=0"):
            eng.execute_and_collect(sql)
    else:
        eng.assert_query_result(sql, (f"LINESTRING{dims} ({coords})", str(zmflag)))


@pytest.mark.parametrize(("dims", "coords", "zmflag"), DIMENSIONS)
@pytest.mark.parametrize("empty_members", [False, True])
def test_st_linefrommultipoint_single_point(eng, dims, coords, zmflag, empty_members):
    coord = coords.split(", ")[0]
    points = f"EMPTY, ({coord}), EMPTY" if empty_members else f"({coord})"
    geom = geom_or_null(f"MULTIPOINT{dims} ({points})")
    sql = f"SELECT ST_LineFromMultiPoint({geom})"
    if isinstance(eng, PostGIS):
        # PostGIS creates a one-vertex LineString (invalid WKB for many
        # readers), so inspect its text without passing through such a reader.
        if empty_members:
            with pytest.raises(Exception, match="n=0 and npoints=0"):
                eng.execute_and_collect(sql)
        else:
            eng.assert_query_result(
                "SELECT replace(ST_AsText(g), ' ', ''), ST_Zmflag(g) "
                f"FROM ({sql}) AS t(g)",
                (f"LINESTRING{dims}({coord})".replace(" ", ""), str(zmflag)),
            )
    else:
        with pytest.raises(Exception, match="zero or at least two points"):
            eng.execute_and_collect(sql)


def test_st_linefrommultipoint_array(eng):
    wkts = [
        None,
        "MULTIPOINT ZM (4 3 7 10, 4 3 7 10, 1 2 8 11)",
        "MULTIPOINT Z EMPTY",
        "MULTIPOINT M (4 3 10, 1 2 11)",
        "MULTIPOINT EMPTY",
        None,
        "MULTIPOINT Z (4 3 7, 1 2 8)",
        "MULTIPOINT M EMPTY",
        "MULTIPOINT (4 3, 1 2)",
        "MULTIPOINT ZM EMPTY",
    ]
    expected = [
        None if wkt is None else wkt.replace("MULTIPOINT", "LINESTRING") for wkt in wkts
    ]
    if isinstance(eng, SedonaDB):
        wkts.extend(["POINT (1 2)", "POLYGON EMPTY", "MULTIPOINT (3 4, 1 2)"])
        expected.extend([None, "LINESTRING EMPTY", "LINESTRING (3 4, 1 2)"])

    eng.create_table_arrow(
        "linefrommultipoint_inputs", pa.table({"id": range(len(wkts)), "wkt": wkts})
    )
    eng.assert_query_result(
        "SELECT id, ST_LineFromMultiPoint(ST_GeomFromText(wkt)) "
        "FROM linefrommultipoint_inputs ORDER BY id",
        [(str(i), wkt) for i, wkt in enumerate(expected)],
    )


@pytest.mark.parametrize(("dims", "coords", "zmflag"), DIMENSIONS)
def test_st_linefrommultipoint_geography(dims, coords, zmflag):
    # PostGIS has no geography overload. Exercise SedonaDB's overload with
    # the same dimensions, empty types, nulls, and unsupported inputs.
    with SedonaDB.create_or_skip() as eng:
        wkts = [f"MULTIPOINT{dims} ({coords})", None]
        wkts.extend(geometry.format(dims=dims) for geometry in EMPTY_GEOMETRIES)
        wkts.extend(UNSUPPORTED_GEOMETRIES)
        expected = [f"LINESTRING{dims} ({coords})", None]
        expected.extend([f"LINESTRING{dims} EMPTY"] * len(EMPTY_GEOMETRIES))
        expected.extend([None] * len(UNSUPPORTED_GEOMETRIES))
        eng.create_table_arrow(
            "linefrommultipoint_geographies",
            pa.table({"id": range(len(wkts)), "wkt": wkts}),
        )
        eng.assert_query_result(
            "SELECT id, g, ST_Zmflag(g), ST_SRID(g) FROM ("
            "SELECT id, ST_LineFromMultiPoint(ST_GeogFromText(wkt)) AS g "
            "FROM linefrommultipoint_geographies) t ORDER BY id",
            [
                (
                    str(i),
                    wkt,
                    None if wkt is None else str(zmflag),
                    None if wkt is None else "4326",
                )
                for i, wkt in enumerate(expected)
            ],
        )
