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

"""Tests for Python-backed raster loaders."""

import numpy as np
import pyarrow as pa

import sedonadb
from sedonadb.raster import Raster
from sedonadb.raster_loader import RasterLoader, RasterLoadResult


class MockRasterLoader(RasterLoader):
    """A mock raster loader for testing."""

    def __init__(self, name: str = "mock"):
        self._name = name
        self._load_calls = []

    def name(self) -> str:
        return self._name

    def decode(self, request, data):
        """Record the call and return zeros of the band's shape."""
        self._load_calls.append((request, data))
        total_bytes = request.data_type.byte_size
        for dim in request.source_shape:
            total_bytes *= dim
        return RasterLoadResult.unresolved(bytes(total_bytes), request)


def test_py_raster_loader_creation():
    """The wrapper carries the codec name the loader decodes."""
    loader = MockRasterLoader(name="test_codec")
    wrapper = loader.__sedonadb_raster_loader__()

    assert wrapper.name() == "test_codec"


def test_py_raster_loader_registration(tmp_path):
    """rs_ensureloaded fetches the band's chunk and hands its bytes to a
    registered Python loader's decode."""
    path = tmp_path / "data"
    path.write_bytes(b"encoded chunk")
    uri = path.as_uri()
    loader = MockRasterLoader(name="test_codec")

    # Connect and register our mock loader
    sd = sedonadb.connect()
    sd.register(loader)

    # Create an OutDb raster read with our custom codec
    raster = Raster.lazy(
        uri=uri,
        shape=(4, 4),
        dtype="UInt8",
        codecs='[{"configuration":{"level":3},"name":"test_codec"}]',
    )

    # Create a table with the OutDb raster
    table = pa.table({"raster": raster._array})
    df = sd.create_data_frame(table)

    # Call rs_ensureloaded - this should invoke our mock loader
    loaded_tab = df.select(raster=df.raster.funcs.rs_ensureloaded()).to_arrow_table()
    assert len(loaded_tab) == 1

    # Verify the loader was called
    assert len(loader._load_calls) > 0, "Mock loader was not invoked"

    # One band, decoded once, with the fetched bytes
    assert len(loader._load_calls) == 1
    req, data = loader._load_calls[0]
    assert data == b"encoded chunk"
    assert req.uri == uri
    assert (req.offset, req.size, req.inline) == (None, None, None)
    assert req.codec_name == "test_codec"
    assert req.codec_configuration == {"level": 3}
    assert req.codecs == '[{"configuration":{"level":3},"name":"test_codec"}]'
    assert req.source_shape == [4, 4]
    assert req.data_type.name == "uint8"


def test_codec_without_a_configuration_reaches_the_loader_as_an_empty_dict(tmp_path):
    path = tmp_path / "chunk.bin"
    path.write_bytes(b"encoded chunk")
    for codecs in (
        '["test_codec"]',
        '[{"name":"test_codec"}]',
        '[{"configuration":null,"name":"test_codec"}]',
    ):
        loader = MockRasterLoader(name="test_codec")
        sd = sedonadb.connect()
        sd.register(loader)
        raster = Raster.lazy(path.as_uri(), (4, 4), "uint8", codecs=codecs)
        df = sd.create_data_frame(pa.table({"raster": raster._array}))
        df.select(raster=df.raster.funcs.rs_ensureloaded()).to_arrow_table()
        ((req, _),) = loader._load_calls
        assert req.codec_configuration == {}


def test_rs_ensureloaded_input_is_partitioned_by_raster_source(tmp_path):
    """A small catalog's rows are hash-partitioned by raster source under the
    split that feeds rs_ensureloaded, so loading is not confined to the
    partitions a whole-batch round-robin reaches, rows of one raster stay
    together (each raster loaded once), and results match a single-partition
    run."""
    # 32 rows reading two bands of 8 files (rows that differ only by the
    # codec's band), plus in-db and null rows that have no file to group by.
    # One batch, which a round-robin would deal to a single partition.
    uris = []
    for i in range(8):
        path = tmp_path / f"r{i}.tif"
        path.write_bytes(bytes([i]))
        uris.append(path.as_uri())
    lazy = [
        Raster.lazy(
            uri=uris[i % 8],
            shape=(4, 4),
            dtype="UInt8",
            codecs=(
                '[{"configuration":{"band":%d},"name":"test_codec"}]' % (i // 8 % 2 + 1)
            ),
        )._array
        for i in range(32)
    ]
    in_db = [
        Raster.from_numpy(np.full((4, 4), i, dtype=np.uint8))._array for i in range(2)
    ]
    rasters = pa.concat_arrays([*lazy, *in_db, pa.nulls(1, lazy[0].type)])
    table = pa.table(
        {"id": pa.array(range(len(rasters)), pa.int32()), "raster": rasters}
    )
    sql = "SELECT id, RS_EnsureLoaded(raster) AS raster FROM catalog"

    results = {}
    for target_partitions in (1, 4):
        loader = MockRasterLoader(name="test_codec")
        sd = sedonadb.connect()
        sd.register(loader)
        sd.sql(
            f"SET datafusion.execution.target_partitions TO {target_partitions}"
        ).execute()
        sd.create_data_frame(table).to_view("catalog")

        plan = "\n".join(
            sd.sql(f"EXPLAIN {sql}").to_pandas().iloc[:, 1].astype(str).tolist()
        )
        lines = [line.strip() for line in plan.splitlines()]
        split_at = next(
            i for i, line in enumerate(lines) if line.startswith("RasterBatchSplitExec")
        )
        # The hash repartition sits directly under the split, and it replaces
        # the planner's round-robin instead of stacking on it.
        spread = f"partitioning=Hash([raster_source(raster@1)], {target_partitions})"
        assert (spread in lines[split_at + 1]) == (target_partitions > 1), plan
        assert "RoundRobinBatch" not in plan, plan

        loaded = sd.sql(sql).to_arrow_table()
        storage = [r for c in loaded["raster"].chunks for r in c.storage.to_pylist()]
        rows = [
            {"id": id, "raster": raster}
            for id, raster in zip(loaded["id"].to_pylist(), storage)
        ]
        results[target_partitions] = sorted(rows, key=lambda row: row["id"])
        assert len(rows) == 35
        assert results[target_partitions][-1]["raster"] is None
        sources = [
            (req.uri, data, req.codec_configuration["band"])
            for req, data in loader._load_calls
        ]
        assert sorted(sources) == sorted(
            (uris[i], bytes([i]), band) for i in range(8) for band in (1, 2)
        )

    assert results[4] == results[1]


def test_view_entry_creation():
    """Test PyViewEntry creation and attributes."""
    from sedonadb._lib import PyViewEntry

    view = PyViewEntry(source_axis=0, start=10, step=2, steps=5)

    assert view.source_axis == 0
    assert view.start == 10
    assert view.step == 2
    assert view.steps == 5


def test_raster_load_result_creation():
    """Test PyRasterLoadResult creation."""
    from sedonadb._lib import PyViewEntry, PyRasterLoadResult

    view = PyViewEntry(source_axis=0, start=0, step=1, steps=100)
    result = PyRasterLoadResult(
        bytes=bytes(100),
        source_shape=[100],
        view=[view],
    )

    assert len(result.bytes) == 100
    assert result.source_shape == [100]
    assert len(result.view) == 1
    assert result.view[0].steps == 100


def test_raster_load_result_resolved():
    """Test RasterLoadResult.resolved creates identity view."""
    result = RasterLoadResult.resolved(bytes(24), shape=[2, 3, 4])

    assert len(result.bytes) == 24
    assert result.source_shape == [2, 3, 4]
    assert len(result.view) == 3

    # Check identity mapping
    for i, (dim, entry) in enumerate(zip([2, 3, 4], result.view)):
        assert entry.source_axis == i
        assert entry.start == 0
        assert entry.step == 1
        assert entry.steps == dim
