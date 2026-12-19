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

"""Zarr support for SedonaDB.

```python
import sedona.db
from sedonadb_zarr import ZarrExtension

sd = sedona.db.connect()
sd.register(ZarrExtension())
sd.read("file:///path/to/foo.zarr").show()
```

Importing `sedonadb_zarr` is opt-in — applications that don't import
it pay no runtime cost.
"""

from typing import Any, Mapping, Optional

from sedonadb.context import SedonaContext
from sedonadb.datasource import ExternalFormatSpec
from sedonadb.utility import sedona  # noqa: F401

from sedonadb_zarr._lib import PyZarrChunkReader, zarr_schema


class _ZarrSchema:
    """The fixed Zarr scan schema, exported through the Arrow PyCapsule
    interface."""

    def __arrow_c_schema__(self):
        return zarr_schema()


class ZarrExtension:
    """SedonaDB Zarr extension entrypoint

    This interface enables registration of Zarr components with a Python
    SedonaContext.

    Examples:
        >>> from sedonadb_zarr import ZarrExtension
        >>> sd = sedona.db.connect()
        >>> sd.register(ZarrExtension())
    """

    def __sedonadb_extension__(self, sd: SedonaContext, **kwargs) -> None:
        if kwargs:
            raise ValueError("Registration options not supported for ZarrExtension")

        # Register the Zarr() format as a FileFormatFactory for SQL and
        # .read(..., format="zarr"). The bands it reads load through
        # SedonaDB's built-in `sedona.zarr` codec.
        sd.register(Zarr())


class Zarr(ExternalFormatSpec):
    """`ExternalFormatSpec` for Zarr groups.

    This is registered automatically when registering the module with a
    SedonaContext. Use with `sd.read(uri, format=Zarr())` or format="zarr"
    after registering the extension:

    ```python
    sd.read("file:///path/to/foo.zarr", format="zarr")
    ```

    Args:
        options: Supported options include
            - `arrays` (`list[str]`) — explicit subset of group arrays to read,
              in band order: band `i` of every row is `arrays[i]`. Without it,
              discovered arrays are read as bands sorted by path.
            - `tile` (`bool`) — emit one raster row per Zarr inner chunk. The
              default (`False`) emits one raster row for the full group.
    """

    _SUPPORTED_OPTIONS = frozenset({"arrays", "tile"})

    def __init__(self, options: Optional[Mapping[str, Any]] = None):
        self._options: dict = dict(options) if options else {}

    @property
    def extension(self) -> str:
        return "zarr"

    @property
    def list_single_object(self) -> bool:
        # Zarr groups are directories; the DataFusion listing layer
        # returns zero objects at a `.zarr` prefix.
        return True

    def with_options(self, options: Mapping[str, Any]) -> "Zarr":
        unknown = set(options) - self._SUPPORTED_OPTIONS
        if unknown:
            raise ValueError(
                f"Zarr: unknown option(s) {sorted(unknown)!r}; "
                f"supported: {sorted(self._SUPPORTED_OPTIONS)!r}"
            )
        merged = {**self._options, **options}
        return Zarr(merged)

    def infer_schema(self, src):
        # Every Zarr scan yields one `raster` column, so planning needs no
        # read of the group (opening a tiled group reads its shard indexes).
        return _ZarrSchema()

    def open_reader(self, args: Any) -> PyZarrChunkReader:
        uri = args.src.to_url()
        if uri is None:
            raise ValueError("Zarr: could not resolve a URL from the source object")
        arrays = self._options.get("arrays")
        tile = self._options.get("tile", False)
        if isinstance(tile, str):
            normalized = tile.lower()
            if normalized not in {"true", "false"}:
                raise ValueError(
                    f"Zarr: invalid value for 'tile': {tile!r} (expected true or false)"
                )
            tile = normalized == "true"
        elif not isinstance(tile, bool):
            raise ValueError(
                f"Zarr: invalid value for 'tile': {tile!r} (expected a boolean)"
            )
        batch_size = args.batch_size if args.batch_size is not None else 8192
        return PyZarrChunkReader(uri, arrays, batch_size, tile)


__all__ = ["Zarr", "ZarrExtension"]
