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

from typing import List

import numpy as np
import pyarrow as pa

import sedonadb
from sedonadb.raster import Raster
from sedonadb.raster_loader import RasterLoader, RasterLoadResult


class MockRasterLoader(RasterLoader):
    """A mock raster loader for testing."""

    def __init__(self, name: str = "mock", supported_codecs: List[str] = ("mock",)):
        self._name = name
        self._supported_codecs = list(supported_codecs)
        self._load_calls = []

    def name(self) -> str:
        return self._name

    def supports_codec(self, codec: str) -> bool:
        return codec in self._supported_codecs

    def load(self, requests):
        """Load raster data - returns mock bytes for testing."""
        self._load_calls.append(requests)
        results = []
        for req in requests:
            # Create mock bytes based on source_shape and data_type
            total_bytes = 1
            for dim in req.source_shape:
                total_bytes *= dim
            total_bytes *= req.data_type.byte_size

            # Return zeros as mock data
            mock_bytes = bytes(total_bytes)
            results.append(RasterLoadResult.unresolved(mock_bytes, req))
        return results


def test_py_raster_loader_creation():
    """Test that we can create a PyRasterLoaderWrapper from Python callables."""
    loader = MockRasterLoader(name="test_loader")
    wrapper = loader.__sedonadb_raster_loader__()

    assert wrapper.name() == "test_loader"
    assert wrapper.supports_codec("mock") is True
    assert wrapper.supports_codec("sedona.zarr") is False


def test_py_raster_loader_supports_codec():
    """Test codec support checking."""
    loader = MockRasterLoader(
        name="zarr_loader", supported_codecs=["sedona.zarr", "zarr-v3"]
    )
    wrapper = loader.__sedonadb_raster_loader__()

    assert wrapper.name() == "zarr_loader"
    assert wrapper.supports_codec("sedona.zarr") is True
    assert wrapper.supports_codec("zarr-v3") is True
    assert wrapper.supports_codec("sedona.gdal") is False


def test_py_raster_loader_registration():
    """Test that rs_ensureloaded invokes a registered Python raster loader."""
    loader = MockRasterLoader(name="mock_loader", supported_codecs=["test_codec"])

    # Connect and register our mock loader
    sd = sedonadb.connect()
    sd.register(loader)

    # Create an OutDb raster read with our custom codec
    raster = Raster.lazy(
        uri="test://mock/data",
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

    # Check the request details
    requests = loader._load_calls[0]
    assert len(requests) == 1
    req = requests[0]
    assert req.uri == "test://mock/data"
    assert req.codec_name == "test_codec"
    assert req.codec_configuration == {"level": 3}
    assert req.codecs == '[{"configuration":{"level":3},"name":"test_codec"}]'
    assert req.source_shape == [4, 4]
    assert req.data_type.name == "uint8"


def test_rs_ensureloaded_input_is_partitioned_by_raster_source():
    """A small catalog's rows are hash-partitioned by raster source under the
    split that feeds rs_ensureloaded, so loading is not confined to the
    partitions a whole-batch round-robin reaches, rows of one raster stay
    together (each raster loaded once), and results match a single-partition
    run."""
    # 32 rows reading two bands of 8 files (rows that differ only by the
    # codec's band), plus in-db and null rows that have no file to group by.
    # One batch, which a round-robin would deal to a single partition.
    lazy = [
        Raster.lazy(
            uri=f"test://mock/r{i % 8}.tif",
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
        loader = MockRasterLoader(name="mock_loader", supported_codecs=["test_codec"])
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

        rows = sd.sql(sql).to_arrow_table().to_pylist()
        results[target_partitions] = sorted(rows, key=lambda row: row["id"])
        assert len(rows) == 35
        assert results[target_partitions][-1]["raster"] is None
        sources = [
            (req.uri, req.codec_configuration["band"])
            for requests in loader._load_calls
            for req in requests
        ]
        assert sorted(sources) == sorted(
            (f"test://mock/r{i}.tif", band) for i in range(8) for band in (1, 2)
        )

    assert results[4] == results[1]


def test_raster_loader_sedonadb_raster_loader_method():
    """Test that the __sedonadb_raster_loader__ method works correctly."""
    loader = MockRasterLoader(name="test_loader", supported_codecs=["sedona.zarr"])
    wrapper = loader.__sedonadb_raster_loader__()

    assert wrapper.name() == "test_loader"
    assert wrapper.supports_codec("sedona.zarr") is True
    assert wrapper.supports_codec("sedona.gdal") is False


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
