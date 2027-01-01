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
import shapely
import geopandas
import pandas as pd
import geoarrow.pyarrow as ga
import geopandas.testing

from sedonadb.expr.literal import (
    ScalarGeometry,
    _resolve_arrow_array,
    _resolve_py_value,
    lit,
)
from sedonadb.expr.expression import Expr
import pytest


def test_basic_python_literal():
    assert pa.array(lit(1)) == pa.array([1])
    assert pa.array(lit("one")) == pa.array(["one"])
    assert pa.array(lit(None)) == pa.array([None])


def test_already_arrow_literal():
    assert pa.array(lit(pa.array([1]))) == pa.array([1])


def test_arrow_scalar_literal():
    non_geo_array = pa.array([1])
    assert pa.array(lit(non_geo_array[0])) == pa.array([1])

    # Check non-null
    geo_array = ga.with_crs(ga.as_wkb(["POINT (0 1)"]), ga.OGC_CRS84)
    lit_array = pa.array(lit(geo_array[0]))
    assert lit_array.type.crs.to_json_dict()["id"] == {
        "authority": "OGC",
        "code": "CRS84",
    }

    # Check null (type and CRS should propagate)
    geo_array = ga.with_crs(ga.as_wkb(pa.array([None], pa.binary())), ga.OGC_CRS84)
    lit_array = pa.array(lit(geo_array[0]))
    assert lit_array.type.crs.to_json_dict()["id"] == {
        "authority": "OGC",
        "code": "CRS84",
    }


# We need to test all geometry types for shapely because these have all different
# Python class names depending on the geometry type
@pytest.mark.parametrize(
    "wkt",
    [
        "POINT (0 1)",
        "LINESTRING (0 0, 1 1, 2 0)",
        "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
        "MULTIPOINT ((0 0), (1 1))",
        "MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))",
        "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), ((2 2, 3 2, 3 3, 2 3, 2 2)))",
        "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 1))",
    ],
)
def test_shapely_literal(wkt):
    shapely_obj = shapely.from_wkt(wkt)
    literal = lit(shapely_obj)

    array = pa.array(literal)
    assert array == ga.as_wkb([wkt])


def test_shapely_linearring():
    shapely_obj = shapely.from_wkt("LINEARRING (0 0, 1 0, 0 1, 0 0)")
    literal = lit(shapely_obj)

    array = pa.array(literal)
    assert array == ga.as_wkb(["LINESTRING (0 0, 1 0, 0 1, 0 0)"])


@pytest.mark.parametrize(
    "type",
    [ga.wkb(), ga.large_wkb()],
    ids=["wkb", "large_wkb"],
)
def test_shapely_array(type):
    values = [shapely.Point(1, 2), None, shapely.Point(3, 4)]
    array = _resolve_arrow_array(values, type)

    assert array.type == type
    assert ga.as_wkb(array).storage.to_pylist() == shapely.to_wkb(values).tolist()


@pytest.mark.parametrize("type", [ga.wkb(), ga.large_wkb()])
@pytest.mark.parametrize("values", [[], [None], [None, shapely.Point(1, 2).wkb, None]])
def test_wkb_list_array(type, values):
    array = _resolve_arrow_array(values, type)

    assert array.type == type
    assert array.storage.to_pylist() == values


@pytest.mark.parametrize("source_type", [ga.wkb(), ga.wkt(), ga.point()])
@pytest.mark.parametrize("target_type", [ga.wkb(), ga.large_wkb(), ga.wkb_view()])
def test_geoarrow_scalar_list_array(source_type, target_type):
    source = ga.as_geoarrow(["POINT (1 2)", None], type=source_type)
    result = _resolve_arrow_array([None, source[0], source[1]], target_type)

    assert result.type == target_type
    assert result.storage.to_pylist() == [None, shapely.Point(1, 2).wkb, None]


def test_resolve_array_requires_target_type():
    with pytest.raises(ValueError, match="without a target type"):
        _resolve_arrow_array([1], None)


@pytest.mark.parametrize("values", [[], [None], [1, None, 2]])
def test_resolve_array_plain_list(values):
    result = _resolve_arrow_array(values, pa.int32())
    assert result.equals(pa.array(values, pa.int32()))


def test_resolve_array_same_type_preserves_slice_and_buffers():
    source = pa.array([99, 1, None, 2], pa.int32()).slice(1)
    result = _resolve_arrow_array(source, pa.int32())
    assert result.equals(source)
    assert result.offset == source.offset
    assert result.buffers()[1].address == source.buffers()[1].address


def test_resolve_array_cast():
    source = pa.array([99, 1, None, 2], pa.int32()).slice(1)
    result = _resolve_arrow_array(source, pa.float64())
    assert result.equals(pa.array([1.0, None, 2.0], pa.float64()))


def test_resolve_array_cast_rejects_overflow():
    with pytest.raises(pa.ArrowInvalid):
        _resolve_arrow_array(pa.array([128]), pa.int8())


@pytest.mark.parametrize(
    "target_type",
    [
        ga.wkt(),
        ga.point(),
        pa.field(
            "custom",
            pa.int64(),
            metadata={b"ARROW:extension:name": b"test.unregistered"},
        ),
    ],
)
@pytest.mark.parametrize("values", [[None], pa.array([None])])
def test_resolve_array_rejects_unsupported_extension(values, target_type):
    # Unregistered extensions must not silently fall back to their storage type.
    with pytest.raises(TypeError, match="Unsupported cast to extension"):
        _resolve_arrow_array(values, target_type)


def test_geometry_array_rejects_non_wkb_extension():
    source = ga.wkt().wrap_array(pa.array(["POINT (1 2)"]))
    with pytest.raises(TypeError, match="Unsupported cast from"):
        _resolve_arrow_array(source, ga.wkb())


def test_geometry_array_rejects_non_list():
    with pytest.raises(TypeError, match="Can't create geometry array from tuple"):
        _resolve_arrow_array((shapely.Point(1, 2),), ga.wkb())


def test_shapely_geography_array_preserves_type():
    type = ga.wkb().with_edge_type(ga.EdgeType.SPHERICAL).with_crs(ga.OGC_CRS84)
    array = _resolve_arrow_array([shapely.Point(1, 2), None], type)

    assert array.type == type
    assert array.type.edge_type == ga.EdgeType.SPHERICAL
    assert array.type.crs == ga.OGC_CRS84


@pytest.mark.parametrize("source_type", [ga.wkb(), ga.large_wkb(), ga.wkb_view()])
@pytest.mark.parametrize("target_type", [ga.wkb(), ga.large_wkb(), ga.wkb_view()])
@pytest.mark.parametrize("extension", [False, True])
def test_geometry_array_storage_cast(source_type, target_type, extension):
    source_type = source_type.with_crs(ga.OGC_CRS84).with_edge_type(
        ga.EdgeType.SPHERICAL
    )
    target_type = target_type.with_crs(ga.OGC_CRS84).with_edge_type(
        ga.EdgeType.SPHERICAL
    )
    values = shapely.to_wkb([shapely.Point(1, 2), None], flavor="iso").tolist()
    source = pa.array(values, source_type.storage_type)
    if extension:
        source = source_type.wrap_array(source)

    result = _resolve_arrow_array(source, target_type)

    result.validate(full=True)
    assert result.type == target_type
    assert result.storage.to_pylist() == values


@pytest.mark.parametrize("target_type", [ga.wkb(), ga.large_wkb(), ga.wkb_view()])
@pytest.mark.parametrize("values", [[], [None], [shapely.Point(1, 2, 3), None]])
def test_shapely_array_wkb_storage(target_type, values):
    result = _resolve_arrow_array(values, target_type)

    result.validate(full=True)
    assert result.type == target_type
    assert result.storage.to_pylist() == shapely.to_wkb(values, flavor="iso").tolist()


@pytest.mark.parametrize(
    "source_type",
    [ga.wkb().with_crs(ga.OGC_CRS84), ga.wkb().with_edge_type(ga.EdgeType.SPHERICAL)],
)
def test_geometry_array_rejects_metadata_change(source_type):
    source = source_type.wrap_array(pa.array([None], pa.binary()))
    with pytest.raises(TypeError, match="different CRS or edge type"):
        _resolve_arrow_array(source, ga.large_wkb())


@pytest.mark.parametrize("kind", ["empty", "null", "mixed"])
def test_raster_array(kind):
    from sedonadb._lib import raster_type
    from sedonadb.raster import Raster

    pixels = np.arange(6, dtype=np.uint8).reshape(2, 3)
    raster = Raster.from_numpy(pixels)
    values = {"empty": [], "null": [None, None], "mixed": [raster, None, raster]}[kind]

    result = _resolve_arrow_array(values, raster_type())

    result.validate(full=True)
    assert result.type == pa.array(raster).type
    assert len(result) == len(values)
    assert result.is_null().to_pylist() == [value is None for value in values]
    for i, value in enumerate(values):
        if value is not None:
            assert result.slice(i, 1).equals(pa.array(value))
            np.testing.assert_array_equal(result[i].as_py().to_numpy(), pixels[None])


def test_raster_array_reuses_raster_storage(monkeypatch):
    from sedonadb._lib import raster_type
    from sedonadb.raster import Raster

    pixels = np.arange(6, dtype=np.uint8).reshape(2, 3)
    raster = Raster.from_numpy(pixels)

    def fail_arrow_c_array(*args, **kwargs):
        raise AssertionError("canonical Raster storage should be reused directly")

    monkeypatch.setattr(Raster, "__arrow_c_array__", fail_arrow_c_array)
    result = _resolve_arrow_array([raster, None, raster], raster_type())

    result.validate(full=True)
    assert result.is_null().to_pylist() == [False, True, False]
    np.testing.assert_array_equal(result[0].as_py().to_numpy(), pixels[None])
    np.testing.assert_array_equal(result[2].as_py().to_numpy(), pixels[None])


def test_raster_array_rejects_invalid_element():
    from sedonadb._lib import raster_type

    with pytest.raises(TypeError, match="list of Raster or None"):
        _resolve_arrow_array([None, 1], raster_type())


def test_raster_array_same_type():
    from sedonadb._lib import raster_type
    from sedonadb.raster import Raster

    raster = Raster.from_numpy(np.arange(1024, dtype=np.uint8).reshape(32, 32))
    source = _resolve_arrow_array([raster, None], raster_type())
    result = _resolve_arrow_array(source, raster_type())
    assert result.equals(source)
    source_data = source.storage.field("bands").values.field("data")
    result_data = result.storage.field("bands").values.field("data")
    assert result_data.buffers()[2].address == source_data.buffers()[2].address


def test_raster_array_rejects_non_list():
    from sedonadb._lib import raster_type

    with pytest.raises(TypeError, match="list of Raster or None"):
        _resolve_arrow_array((None,), raster_type())


def test_raster_array_rejects_different_array_type():
    from sedonadb._lib import raster_type

    with pytest.raises(TypeError, match="Unsupported cast to extension"):
        _resolve_arrow_array(pa.array([None]), raster_type())


def test_geopandas_literal():
    geoseries = geopandas.GeoSeries.from_wkt(["POINT (0 1)"], crs=3857)

    # Check GeoSeries literal
    literal = lit(geoseries)
    array = pa.array(literal)
    assert array.type.crs.to_json_dict()["id"] == {"authority": "EPSG", "code": 3857}

    geopandas.testing.assert_geoseries_equal(
        geopandas.GeoSeries.from_arrow(array), geoseries
    )

    # Check GeoDataFrame literal
    geodf = geopandas.GeoDataFrame({"geom": geoseries})
    literal = lit(geodf)
    array = pa.array(literal)
    assert array.type.crs.to_json_dict()["id"] == {"authority": "EPSG", "code": 3857}

    geopandas.testing.assert_geoseries_equal(
        geopandas.GeoSeries.from_arrow(array), geoseries
    )

    # Check GeoSeries literal where the first value was None (CRS and type should
    # still propagate)
    geoseries = geopandas.GeoSeries([None], crs=3857)
    literal = lit(geoseries)
    array = pa.array(literal)
    assert array.type.crs.to_json_dict()["id"] == {"authority": "EPSG", "code": 3857}

    geopandas.testing.assert_geoseries_equal(
        geopandas.GeoSeries.from_arrow(array), geoseries
    )


def test_pandas_literal():
    series = pd.Series([1])
    pd.testing.assert_series_equal(pa.array(lit(series)).to_pandas(), series)

    df = pd.DataFrame({"x": series})
    pd.testing.assert_series_equal(pa.array(lit(df)).to_pandas(), series)

    with pytest.raises(ValueError, match="with length != 1"):
        pa.array(lit(pd.Series([])))

    with pytest.raises(ValueError, match=r"with shape != \(1, 1\)"):
        pa.array(lit(pd.DataFrame({"x": []})))

    with pytest.raises(ValueError, match=r"with shape != \(1, 1\)"):
        pa.array(lit(pd.DataFrame({"x": [1], "y": [2]})))


def test_sedonadb_literal(con):
    df = con.sql("SELECT 1 as one")
    assert pa.array(lit(df)) == pa.array([1])

    with pytest.raises(ValueError, match="number of columns != 1"):
        df = con.sql("SELECT 1 as one, 2 as two")
        pa.array(lit(df))

    with pytest.raises(ValueError, match="size != 1 row"):
        df = con.sql("SELECT 1 as one WHERE false")
        pa.array(lit(df))


def test_crs_literal():
    import pyproj

    crs = pyproj.CRS("EPSG:26920")
    assert pa.array(lit(crs)) == pa.array([crs.to_json()])

    # Ensure this is also the case for whatever GeoSeries.crs returns
    geoseries = geopandas.GeoSeries.from_wkt(["POINT (0 1)"], crs="EPSG:26920")
    assert pa.array(lit(geoseries.crs)) == pa.array([crs.to_json()])

    # Make sure geoarrow.pyarrow CRSes also work here

    # A ProjjsonCrs
    ga_crs = ga.wkb().with_crs(crs).crs
    assert pa.array(lit(ga_crs)) == pa.array([crs.to_json()])

    # A StringCrs
    ga_crs = ga.wkb().with_crs("EPSG:26920").crs
    assert pa.array(lit(ga_crs)) == pa.array([crs.to_json()])


def test_literal_funcs(con):
    literal = con.lit(5.0)
    e = literal.funcs.sqrt()
    assert isinstance(e, Expr)
    assert repr(e) == "Expr(sqrt(Float64(5)))"


def test_contextless_literal():
    literal = lit(5.0)

    with pytest.raises(ValueError, match="Can't pipe Literal"):
        literal.funcs


def test_geoarrow_scalar_keeps_edge_type():
    # The scalar path rebuilt the type from CRS alone, so a spherical
    # (geography) scalar came back as planar geometry.
    spherical = ga.wkb().with_edge_type(ga.EdgeType.SPHERICAL).with_crs(ga.OGC_CRS84)
    for payload in (shapely.Point(1, 1).wkb, None):
        lit_array = pa.array(lit(pa.scalar(payload, spherical)))
        assert lit_array.type.edge_type == ga.EdgeType.SPHERICAL
        assert lit_array.type.crs.to_json_dict()["id"] == {
            "authority": "OGC",
            "code": "CRS84",
        }
        assert lit_array.null_count == (1 if payload is None else 0)


@pytest.mark.parametrize(
    "make",
    [
        lambda wkt: ga.as_wkt([wkt])[0],
        lambda wkt: ga.as_geoarrow([wkt])[0],
        lambda wkt: pa.scalar(shapely.from_wkt(wkt).wkb, ga.large_wkb()),
    ],
    ids=["wkt", "native", "large_wkb"],
)
def test_geoarrow_non_wkb_scalar_literal(make):
    # Only the WKB scalar class was registered; other GeoArrow scalars fell
    # through to pa.array([obj]) and failed. They all expose their WKB.
    scalar = make("POINT (1 2)")
    assert pa.array(lit(scalar)) == ga.as_wkb(["POINT (1 2)"])


@pytest.mark.parametrize(
    "type",
    [ga.wkt(), ga.point(), ga.wkb().with_crs(ga.OGC_CRS84)],
    ids=["wkt", "native", "wkb_with_crs"],
)
def test_geoarrow_null_scalar_literal(type):
    lit_array = pa.array(lit(pa.scalar(None, type)))
    assert lit_array.null_count == 1
    assert lit_array.type.extension_name == "geoarrow.wkb"
    if type.crs is not None:
        assert lit_array.type.crs.to_json_dict()["id"] == {
            "authority": "OGC",
            "code": "CRS84",
        }


def test_null_arrow_scalar_literal():
    # A null nested scalar is not accepted by pa.array([obj]); the typed
    # one-element array is.
    for type in (
        pa.list_(pa.int64()),
        pa.map_(pa.string(), pa.int64()),
        pa.struct([("a", pa.int32())]),
    ):
        lit_array = pa.array(lit(pa.scalar(None, type)))
        assert lit_array.type == type
        assert lit_array.null_count == 1
    # Valid nested scalars were already fine and still are.
    assert pa.array(lit(pa.scalar([1, 2]))).to_pylist() == [[1, 2]]


def test_pandas_missing_literal():
    assert pa.array(lit(pd.NA)) == pa.array([None])
    nat = pa.array(lit(pd.NaT))
    assert nat.type == pa.timestamp("ns")
    assert nat.null_count == 1


def test_pandas_timestamp_literal():
    # pa.array([Timestamp]) resolves at microseconds and silently drops
    # nanoseconds.
    stamp = pd.Timestamp("2026-01-01 00:00:00.000000001")
    lit_array = pa.array(lit(stamp))
    assert lit_array.type == pa.timestamp("ns")
    assert lit_array[0].as_py() == stamp

    aware = pd.Timestamp("2026-01-01 00:00:00.000000001", tz="America/Los_Angeles")
    lit_array = pa.array(lit(aware))
    assert lit_array.type == pa.timestamp("ns", "America/Los_Angeles")
    assert lit_array[0].as_py() == aware

    # A coarser-unit Timestamp keeps its unit rather than being forced to ns
    # (2500 is outside the ns range).
    coarse = pd.Timestamp("2500-01-01").as_unit("s")
    lit_array = pa.array(lit(coarse))
    assert lit_array.type == pa.timestamp("s")
    assert lit_array[0].as_py() == coarse


def test_pandas_timedelta_literal():
    lit_array = pa.array(lit(pd.Timedelta(1)))
    assert lit_array.type == pa.duration("ns")
    assert lit_array[0].as_py() == pd.Timedelta(1)


@pytest.mark.parametrize(
    "value,expected",
    [
        (
            np.datetime64("2500-01-01", "D"),
            pa.array([np.datetime64("2500-01-01T00:00:00", "s")]),
        ),
        (
            np.datetime64("2500", "Y"),
            pa.array([np.datetime64("2500-01-01T00:00:00", "s")]),
        ),
        (
            np.datetime64("2026-01-01T00:00:00.000000001", "ns"),
            pa.array([np.datetime64("2026-01-01T00:00:00.000000001", "ns")]),
        ),
        (np.datetime64(10**6, "fs"), pa.array([np.datetime64(1, "ns")])),
        (np.timedelta64(2, "D"), pa.array([np.timedelta64(2 * 86400, "s")])),
        (np.timedelta64(3, "W"), pa.array([np.timedelta64(3 * 7 * 86400, "s")])),
        (np.timedelta64(5, "ms"), pa.array([np.timedelta64(5, "ms")])),
    ],
    ids=["day", "year", "ns", "fs_exact", "td_day", "td_week", "td_ms"],
)
def test_numpy_temporal_literal(value, expected):
    # pyarrow only understands the four Arrow units; other units convert at a
    # lossless resolution rather than being rejected or forced to ns.
    assert pa.array(lit(value)) == expected


def test_numpy_temporal_nat_literal():
    # Explicit units: newer NumPy deprecates the unit-less ("generic") NaT.
    for value, type in (
        (np.datetime64("NaT", "ns"), pa.timestamp("ns")),
        (np.timedelta64("NaT", "ns"), pa.duration("ns")),
        (np.datetime64("NaT", "D"), pa.timestamp("ns")),
    ):
        lit_array = pa.array(lit(value))
        assert lit_array.type == type
        assert lit_array.null_count == 1


def test_numpy_temporal_literal_errors():
    # A timedelta in months or years has no fixed length.
    with pytest.raises(ValueError, match="unambiguous unit"):
        pa.array(lit(np.timedelta64(1, "M")))
    # A sub-nanosecond value with no exact nanosecond form.
    with pytest.raises(ValueError, match="loses precision"):
        pa.array(lit(np.datetime64(1, "fs")))
    # A coarse value whose seconds form overflows int64.
    with pytest.raises(OverflowError):
        pa.array(lit(np.timedelta64(2**62, "D")))


def test_numpy_masked_literal():
    assert pa.array(lit(np.ma.masked)) == pa.array([None])


def test_numpy_zero_dim_array_literal():
    # A 0-d array is one value, resolved as its typed scalar (dtype kept).
    lit_array = pa.array(lit(np.array(np.int32(5))))
    assert lit_array == pa.array([5], pa.int32())
    lit_array = pa.array(lit(np.array(np.datetime64("2500-01-01"))))
    assert lit_array == pa.array([np.datetime64("2500-01-01T00:00:00", "s")])
    # Arrays with dimensions keep resolving as a single list value.
    assert pa.array(lit(np.array([1, 2]))).to_pylist() == [[1, 2]]


def test_numpy_void_literal():
    assert pa.array(lit(np.void(b"ab"))) == pa.array([b"ab"])
    record = np.array([(3, 1.5)], dtype=[("c", "int16"), ("r", "float32")])[0]
    lit_array = pa.array(lit(record))
    assert lit_array.type == pa.struct([("c", pa.int16()), ("r", pa.float32())])
    assert lit_array.to_pylist() == [{"c": 3, "r": 1.5}]


def test_scalar_geometry():
    point_type = ga.wkb().with_crs("EPSG:3857")
    values = point_type.wrap_array(pa.array([None, shapely.Point(0, 1).wkb]))
    point = ScalarGeometry(values, 1)

    assert point.crs == point_type.crs
    assert point.wkb == shapely.Point(0, 1).wkb
    assert point.to_shapely().equals(shapely.Point(0, 1))
    assert point.__geo_interface__ == {"type": "Point", "coordinates": (0.0, 1.0)}
    assert shapely.geometry.shape(point).equals(shapely.Point(0, 1))
    assert repr(point) == "ScalarGeometry geometry<Wkb(epsg:3857)>\n<POINT (0 1)>"

    # As a literal, it is the one value with its type
    assert pa.array(lit(point)).equals(values.slice(1, 1))
    assert pa.array(lit(point)).type.crs == point_type.crs


def test_scalar_geometry_equality():
    point_type = ga.wkb().with_crs("EPSG:3857")
    wkbs = [shapely.Point(0, 1).wkb, shapely.Point(0, 1).wkb, shapely.Point(1, 1).wkb]
    point, same, other = (
        ScalarGeometry(point_type.wrap_array(pa.array(wkbs)), i) for i in range(3)
    )
    assert point == same and hash(point) == hash(same)
    assert point != other
    assert len({point, same, other}) == 2

    # Whatever the storage of the WKB or the spelling of the CRS
    for value_type, storage in (
        (ga.large_wkb().with_crs("EPSG:3857"), pa.large_binary()),
        (ga.wkb().with_crs("epsg:3857"), pa.binary()),
    ):
        value = ScalarGeometry(value_type.wrap_array(pa.array(wkbs[:1], storage)))
        assert point == value and hash(point) == hash(value)

    # Of another CRS or kind, the same WKB is another value
    for value_type in (
        ga.wkb(),
        ga.wkb().with_crs("EPSG:4326"),
        point_type.with_edge_type(ga.EdgeType.SPHERICAL),
    ):
        assert point != ScalarGeometry(value_type.wrap_array(pa.array(wkbs[:1])))
    assert point != shapely.Point(0, 1)


def test_scalar_geography():
    spherical = ga.wkb().with_edge_type(ga.EdgeType.SPHERICAL).with_crs(ga.OGC_CRS84)
    point = ScalarGeometry(spherical.wrap_array(pa.array([shapely.Point(0, 1).wkb])))
    assert pa.array(lit(point)).type.edge_type == ga.EdgeType.SPHERICAL
    assert repr(point).startswith("ScalarGeometry geography<Wkb(ogc:crs84, Spherical)>")


def test_scalar_geometry_repr_truncates_long_values():
    line = shapely.LineString([(i, i) for i in range(100)])
    value = ScalarGeometry(ga.wkb().wrap_array(pa.array([line.wkb])))
    header, wkt = repr(value).split("\n")
    assert header == "ScalarGeometry geometry<Wkb>"
    assert wkt == f"<{line.wkt[:67]}...>"


@pytest.mark.parametrize(
    "values",
    [
        pa.array([1, None, 3]),
        pa.array(["a", None, "c"]).slice(1),
        pa.array([[1], None, [2, 3]]),
        pa.array([[1, 2], [3, 4]], pa.list_(pa.int64(), 2)),
        pa.array([{"a": 1, "b": [2]}, None, {"a": None, "b": None}]),
        pa.array(
            [[("k", 1)], None, [("k", 2), ("l", None)]],
            pa.map_(pa.string(), pa.int64()),
        ),
    ],
)
def test_resolve_py_value_as_py(values):
    # Without a geometry or a raster, a value is what pyarrow gives
    assert [
        _resolve_py_value(values, i) for i in range(len(values))
    ] == values.to_pylist()


def test_resolve_py_value_geometry():
    point_type = ga.wkb().with_crs("EPSG:3857")
    points = point_type.wrap_array(pa.array([None, shapely.Point(0, 1).wkb]))
    assert _resolve_py_value(points, 0) is None
    point = _resolve_py_value(points, 1)
    assert isinstance(point, ScalarGeometry)
    assert point.wkb == shapely.Point(0, 1).wkb and point.crs == point_type.crs


def test_resolve_py_value_nested_geometry():
    # pyarrow's as_py() gives the geometries inside a list, a struct or a map as
    # WKB, without their CRS
    point_type = ga.wkb().with_crs("EPSG:3857")
    wkbs = [shapely.Point(0, 1).wkb, None, shapely.Point(1, 2).wkb]
    points = point_type.wrap_array(pa.array(wkbs))
    offsets = pa.array([0, 1, 3], pa.int32())

    def check(value, wkb):
        if wkb is None:
            assert value is None
        else:
            assert isinstance(value, ScalarGeometry)
            assert value.wkb == wkb and value.crs == point_type.crs

    items = _resolve_py_value(pa.ListArray.from_arrays(offsets, points), 1)
    assert len(items) == 2
    check(items[0], None)
    check(items[1], wkbs[2])

    structs = pa.StructArray.from_arrays([pa.array([1, 2, 3]), points], ["a", "geom"])
    fields = _resolve_py_value(structs, 2)
    assert list(fields) == ["a", "geom"] and fields["a"] == 3
    check(fields["geom"], wkbs[2])

    keys = pa.array(["p", "q", "r"])
    entries = _resolve_py_value(pa.MapArray.from_arrays(offsets, keys, points), 1)
    assert [key for key, _ in entries] == ["q", "r"]
    check(entries[0][1], None)
    check(entries[1][1], wkbs[2])


def test_resolve_py_value_raster_shares_buffers():
    from sedonadb._lib import raster_type
    from sedonadb.raster import Raster

    raster = Raster.from_numpy(np.arange(1024, dtype=np.uint8).reshape(32, 32))
    source = _resolve_arrow_array([None, raster], raster_type())
    assert _resolve_py_value(source, 0) is None

    # The raster refers to the array's pixels rather than copying them
    result = _resolve_py_value(source, 1)
    assert isinstance(result, Raster)
    source_data = source.storage.field("bands").values.field("data")
    result_data = pa.array(result).storage.field("bands").values.field("data")
    assert result_data.buffers()[2].address == source_data.buffers()[2].address

    # and so do the rasters inside a list
    rasters = pa.ListArray.from_arrays(pa.array([0, 2], pa.int32()), source)
    items = _resolve_py_value(rasters, 0)
    assert items[0] is None
    item_data = pa.array(items[1]).storage.field("bands").values.field("data")
    assert item_data.buffers()[2].address == source_data.buffers()[2].address
