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

"""Raster loader interface for Python-backed raster data sources."""

from typing import Any, Sequence, Union

from sedonadb._lib import (
    PyRasterLoadRequest,
    PyRasterLoadResult,
    PyViewEntry,
    py_raster_loader,
)


class RasterLoadResult:
    """Result of loading raster data.

    This class provides convenience constructors for creating raster load results.
    Use :meth:`unresolved` when returning the full source data (letting the engine
    apply the view), or :meth:`resolved` when returning pre-sliced data.
    """

    @staticmethod
    def unresolved(
        data: Union[bytes, bytearray], request: PyRasterLoadRequest
    ) -> PyRasterLoadResult:
        """Create a result with unresolved view (full source data).

        The returned bytes represent the full source array. The engine will
        apply the view from the request to extract the needed slice.

        Args:
            data: The raw bytes of the full source array.
            request: The original load request (view is preserved).

        Returns:
            A :class:`PyRasterLoadResult` ready to return from :meth:`RasterLoader.decode`.
        """
        return PyRasterLoadResult.unresolved(data, request)

    @staticmethod
    def resolved(data: Any, shape: Sequence[int]) -> PyRasterLoadResult:
        """Create a result with resolved view (pre-sliced data).

        The returned bytes represent the final sliced array matching `shape`.
        The view is set to identity (each axis starts at 0, step 1).

        Args:
            data: The raw bytes of the pre-sliced array.
            shape: The shape of the returned array.

        Returns:
            A :class:`PyRasterLoadResult` ready to return from :meth:`RasterLoader.decode`.
        """
        # Identity view: each dimension maps 1:1 from source
        view = [
            PyViewEntry(source_axis=i, start=0, step=1, steps=dim)
            for i, dim in enumerate(shape)
        ]
        return PyRasterLoadResult(
            bytes=data,
            source_shape=list(shape),
            view=view,
        )


class RasterLoader:
    """Abstract base class for codecs implemented in Python.

    A loader decodes the bands whose first codec is the one it names. Register
    it with a SedonaDB context via `sd.register(loader)`; a later registration
    for the same codec name replaces an earlier one, including a built-in codec.
    Bands whose codecs no registered loader names decode with the standard
    Zarr codecs.

    The loader is invoked during `RS_EnsureLoaded` to materialize out-of-database
    (OutDb) raster references into in-memory data. Codecs turn bytes into
    pixels: SedonaDB fetches each band's chunk and hands the bytes to
    :meth:`decode`; a loader does no I/O of its own.
    """

    def name(self) -> str:
        """Return the name of the codec this loader decodes.

        Returns:
            A codec name, e.g. `"mycompany.format"`.
        """
        raise NotImplementedError()

    def decode(self, request: PyRasterLoadRequest, data: bytes) -> PyRasterLoadResult:
        """Decode one band's chunk.

        SedonaDB fetches the band's chunk through the session's object stores
        (or takes it from the band when held inline) and calls this once per
        band with those bytes. Bands that share a chunk share one fetch.

        Args:
            request: The band to decode, with:
                - `uri`: The object the chunk was read from (the band's
                  `chunk.uri`), or `None` when the chunk's bytes are inline
                - `offset`, `size`: The chunk's byte range in `uri`, or `None`
                  for the whole object
                - `inline`: The chunk's encoded bytes when held inline, else
                  `None`
                - `codec_name`: The name of the band's first codec, this
                  loader's
                - `codec_configuration`: That codec's configuration, a `dict`,
                  empty when it has none
                - `codecs`: The band's codecs as a JSON list
                - `dim_names`: Dimension names
                - `source_shape`: The shape of the source array
                - `view`: A sequence of view entries describing the slice
                - `data_type`: A data type object with `name` and `byte_size`
            data: The chunk's encoded bytes.

        Returns:
            The decoded band. Use :meth:`RasterLoadResult.unresolved` when
            returning the full source, or :meth:`RasterLoadResult.resolved`
            when returning pre-sliced data.
        """
        raise NotImplementedError()

    def __sedonadb_raster_loader__(self):
        """Return the internal wrapper for registration with SedonaDB.

        This method is called automatically when registering the loader
        with a SedonaDB context via `sd.register(loader)`.
        """
        return py_raster_loader(self.name(), self.decode)
