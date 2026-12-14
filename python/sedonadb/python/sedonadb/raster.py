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
import struct
import warnings
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, Optional

import pyarrow as pa

from sedonadb._lib import geotransform_from_bbox, raster_type

if TYPE_CHECKING:
    import geoarrow.types as gat
    import numpy as np


class Raster:
    """Python representation of a sedona.raster scalar value."""

    @staticmethod
    def lazy(
        uri: str,
        shape: Iterable[int],
        dtype: str,
        *,
        format: Optional[str] = None,
        crs: Any = None,
        dim_names: Optional[Iterable[str]] = None,
        codecs: Optional[str] = None,
    ) -> "Raster":
        """Create a lazy raster that references external data without loading it.

        This creates a raster with a single band that points to an external data
        source (e.g., a file on disk or cloud storage) without reading the actual
        pixel data into memory.

        Args:
            uri: The URI of the external data source (e.g., file path or cloud URL).
                This URI is not validated unless the pixels are read.
            shape: The shape of the raster. The trailing two axes are the spatial
                `(y, x)` pair; any leading axes are extra (e.g. time) dimensions.
            dtype: The pixel data type (e.g., 'uint8', 'float32', 'int16').
            format: Deprecated; use `codecs`. A codec name to read the data with.
                If neither `format` nor `codecs` is given, the data is read
                through GDAL (band 1 of the file at `uri`).
            crs: The coordinate reference system. Can be any value accepted by
                geoarrow.types.type_spec (e.g., string, pyproj.CRS).
            dim_names: Names of the dimensions. Defaults to `["y", "x"]` for a 2-D
                shape; required when the shape has more than two dimensions.

            codecs: The band's codecs, a JSON list of Zarr v3 codec entries
                (e.g. `'[{"configuration":{"band":2},"name":"sedona.gdal"}]'`).
                A registered raster loader that accepts the codec name reads
                the data.

        Returns:
            A new Raster instance with a single band referencing the external data.

        Examples:
            >>> raster = Raster.lazy("s3://bucket/image.tif", (1024, 2048), "uint8")
            >>> cube = Raster.lazy(
            ...     "s3://bucket/cube.zarr", (12, 1024, 2048), "float32",
            ...     dim_names=["time", "y", "x"],
            ... )
        """
        shape = list(shape)
        if len(shape) < 2:
            raise ValueError("lazy() requires at least two (y, x) dimensions")
        dim_names = _resolve_dim_names(len(shape), dim_names)

        dtype = dtype.lower()
        if dtype not in BAND_DATA_TYPE_IDS:
            raise ValueError(f"Unsupported raster dtype: {dtype}")

        if codecs is None:
            if format is None:
                codecs = gdal_codecs(1)
            else:
                codecs = json.dumps([format], separators=(",", ":"))
        elif format is not None:
            raise ValueError("pass either codecs or format, not both")

        return _build_raster(
            dim_names,
            shape,
            BAND_DATA_TYPE_IDS[dtype],
            data=b"",
            crs=crs,
            chunk_uri=uri,
            codecs=codecs,
        )

    @staticmethod
    def from_numpy(
        array: "np.ndarray",
        *,
        dim_names: Optional[Iterable[str]] = None,
        crs: Any = None,
        nodata: Any = None,
        transform: Optional[Iterable[float]] = None,
        bbox: Optional[Iterable[float]] = None,
        registration: Optional[str] = None,
    ) -> "Raster":
        """Create an in-database raster from a NumPy array, holding pixels inline.

        The mirror of `lazy`: identical dimension/CRS conventions, but the
        pixel data is carried in the raster rather than referenced by URI.

        Contiguous arrays with more than 12 bytes share their pixel buffer.
        Smaller arrays are copied into Arrow's inline binary view storage.

        Args:
            array: The pixel data. The trailing two axes are the spatial `(y, x)`
                pair; any leading axes are extra (e.g. time) dimensions. The dtype
                must be a supported raster type (uint8, int16, float32, ...).
            dim_names: Names of the dimensions. Defaults to `["y", "x"]` for a 2-D
                array; required when the array has more than two dimensions.
            crs: The coordinate reference system (any value accepted by
                geoarrow.types.type_spec).
            nodata: Optional nodata sentinel, packed in the array's dtype.
            transform: Optional GDAL-order geotransform
                `[origin_x, scale_x, skew_x, origin_y, skew_y, scale_y]`;
                defaults to a north-up identity. Mutually exclusive with `bbox`.
            bbox: Optional spatial bounding box `[xmin, ymin, xmax, ymax]` to
                derive a north-up geotransform from, using the array's trailing
                `(y, x)` shape. Mutually exclusive with `transform`.
            registration: How `bbox` maps to the grid, either `"pixel"` (the
                default: the bbox is the grid's outer edge) or `"node"` (the bbox
                endpoints are the centers of the border cells). Only meaningful
                together with `bbox`.

        Returns:
            A new Raster instance with a single in-database band.

        Examples:
            >>> import numpy as np
            >>> cube = Raster.from_numpy(
            ...     np.arange(2 * 3 * 4, dtype="uint8").reshape(2, 3, 4),
            ...     dim_names=["time", "y", "x"],
            ... )
        """
        shape = list(array.shape)
        if len(shape) < 2:
            raise ValueError(
                "from_numpy() requires an array with at least two (y, x) dimensions"
            )
        dim_names = _resolve_dim_names(len(shape), dim_names)

        dtype = str(array.dtype)
        if dtype not in BAND_DATA_TYPE_IDS:
            raise ValueError(f"Unsupported raster dtype: {dtype}")

        if bbox is not None:
            if transform is not None:
                raise ValueError("bbox and transform are mutually exclusive")
            # The trailing (y, x) axes are the spatial pair; the bbox->transform
            # math lives in Rust (geotransform_from_bbox_and_spatial_shape).
            height, width = shape[-2], shape[-1]
            transform = geotransform_from_bbox(list(bbox), height, width, registration)

        return _build_raster(
            dim_names,
            shape,
            BAND_DATA_TYPE_IDS[dtype],
            data=array,
            crs=crs,
            nodata=nodata,
            transform=transform,
        )

    def __init__(self, array, i=0):
        """Create a Raster from an Arrow array at index i."""
        # It is convenient to handle this case because this is what to_arrow_table()
        # returns.
        if isinstance(array, pa.ChunkedArray):
            for chunk in array.chunks:
                if i < len(chunk):
                    chunk = (
                        chunk.storage if isinstance(chunk, pa.ExtensionArray) else chunk
                    )
                    self._array = chunk.slice(i, 1)
                    return
                i -= len(chunk)
            raise IndexError("Index out of bounds for chunked array")

        if isinstance(array, pa.ExtensionArray):
            array = array.storage

        # Use slice directly - pa.array() would copy
        self._array = array.slice(i, 1)

    @classmethod
    def _from_batch(cls, batch: "_RasterBatch", index: int) -> "Raster":
        """Build a row wrapper over fields resolved once for an Arrow batch."""
        raster = cls.__new__(cls)
        raster._array = batch.storage.slice(index, 1)
        raster._batch = batch
        raster._index = index
        return raster

    def _py_field(self, k):
        """Extract a field value as a Python object."""
        if hasattr(self, "_batch"):
            return self._batch.fields[k][self._index].as_py()
        return self._array.field(k)[0].as_py()

    @property
    def crs(self) -> "gat.Crs":
        """The coordinate reference system of this raster."""
        import geoarrow.types as gat

        return gat.type_spec(crs=self._py_field("crs")).crs

    @property
    def width(self) -> int:
        """The width of this raster in pixels."""
        return self._py_field("spatial_shape")[0]

    @property
    def height(self) -> int:
        """The height of this raster in pixels."""
        return self._py_field("spatial_shape")[1]

    @property
    def transform(self) -> list[float]:
        """The affine transform coefficients for this raster."""
        return self._py_field("transform")

    @property
    def bands(self) -> list["Band"]:
        """The list of bands in this raster."""
        if hasattr(self, "_batch"):
            start, stop = self._batch.band_range(self._index)
            return [Band._from_batch(self._batch.bands, i) for i in range(start, stop)]
        bands_array = self._array.field("bands").flatten()
        return [Band(bands_array, i) for i in range(len(bands_array))]

    def to_numpy(self) -> "np.ndarray":
        """Convert this raster's bands to a single `(band, ...)` numpy array.

        A single-band raster returns a view of the band's buffer, zero-copy
        when `Band.to_numpy` is. Stacking a multiband raster allocates a new
        contiguous array and copies each band into it, because every band
        lives in its own buffer. All bands must share one shape and dtype;
        mixed-dtype rasters raise rather than silently promoting.
        """
        import numpy as np

        bands = self.bands
        if not bands:
            raise ValueError("Raster has no bands")
        dtypes = {band.data_type for band in bands}
        if len(dtypes) > 1:
            raise ValueError(
                f"Bands have mixed data types {sorted(dtypes)}; "
                "convert them individually with Band.to_numpy()"
            )
        if len(bands) == 1:
            return np.expand_dims(bands[0].to_numpy(), 0)
        return np.stack([band.to_numpy() for band in bands])

    def __repr__(self) -> str:
        """Return a string representation of this raster."""
        return f"<Raster {self.width}x{self.height}, {len(self.bands)} band(s)>"

    def __arrow_c_array__(self, requested_schema=None):
        """Implement the array protocol so this works with lit()"""
        extension_type = RasterType(self._array.type)
        extension_array = extension_type.wrap_array(self._array)
        return extension_array.__arrow_c_array__(requested_schema=requested_schema)


class Band:
    """Python representation of a raster band."""

    def __init__(self, array, i=0):
        """Create a Band from an Arrow array at index i."""
        # Use slice directly - pa.array() would copy
        self._array = array.slice(i, 1)

    @classmethod
    def _from_batch(cls, batch: "_BandBatch", index: int) -> "Band":
        """Build a band wrapper over fields resolved once for an Arrow batch."""
        band = cls.__new__(cls)
        band._array = batch.array.slice(index, 1)
        band._batch = batch
        band._index = index
        return band

    def _py_field(self, k):
        """Extract a field value as a Python object."""
        if hasattr(self, "_batch"):
            return self._batch.fields[k][self._index].as_py()
        return self._array.field(k)[0].as_py()

    @property
    def name(self) -> Optional[str]:
        """The name of this band, if any."""
        return self._py_field("name")

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of this band's data after applying any views."""
        views = self._py_field("view")
        if views:
            return tuple(view["steps"] for view in views)

        return self.source_shape

    @property
    def source_shape(self) -> tuple[int, ...]:
        """The shape of this band's source data."""
        return tuple(self._py_field("source_shape"))

    @property
    def codecs(self) -> Optional[str]:
        """The band's codecs: a JSON list of Zarr v3 codec entries naming how
        to decode the chunk's bytes, or None for a band without a chunk."""
        return self._py_field("codecs")

    @property
    def chunk(self) -> Optional[dict]:
        """Where the band's encoded bytes live, or None: a dict with `uri`,
        `offset` and `size` (a byte range; both None reads the whole object),
        `content_type`, `checksum` and `inline` (the encoded bytes
        themselves)."""
        return self._py_field("chunk")

    @property
    def fill_value(self) -> Optional[bytes]:
        """The value of pixels the chunk does not cover, as raw bytes in the
        band's dtype, or None."""
        return self._py_field("fill_value")

    @property
    def outdb_uri(self) -> Optional[str]:
        """Deprecated: the URI of the band's chunk (`chunk["uri"]`), if any."""
        warnings.warn(
            "Band.outdb_uri is deprecated; use Band.chunk['uri']",
            DeprecationWarning,
            stacklevel=2,
        )
        chunk = self.chunk
        return None if chunk is None else chunk["uri"]

    @property
    def data_type(self) -> str:
        """The pixel data type name (e.g., 'uint8', 'float32')."""
        type_id = self._py_field("data_type")
        return BAND_DATA_TYPES[type_id].lower()

    @property
    def nodata(self):
        """The band's nodata sentinel unpacked in the band's dtype, or None.

        Integer bands return an int (exact for the full Int64/UInt64 range);
        floating bands return a float.
        """
        raw = self._py_field("nodata")
        if raw is None:
            return None
        type_id = self._py_field("data_type")
        return struct.unpack("<" + BAND_DATA_TYPE_STRUCT_CHARS[type_id], raw)[0]

    @property
    def source_data(self) -> memoryview:
        """The raw source data buffer as a memoryview.

        Zero-copy for out-of-line BinaryView data by decoding the view descriptor
        and resolving the correct variadic buffer. Falls back to copying for
        inline data (≤12 bytes).
        """
        # Try zero-copy path for out-of-line data
        if hasattr(self, "_batch"):
            data_array = self._batch.fields["data"]
            index = self._index
            buffers = self._batch.data_buffers
        else:
            data_array = self._array.field("data")
            index = 0
            buffers = None

        result = _get_binary_view_buffer(data_array, index=index, buffers=buffers)
        if result is not None:
            return result

        # Fallback: inline data or missing buffer - must copy
        return memoryview(data_array[index].as_buffer())

    @property
    def source_data_size(self) -> int:
        """The number of bytes consumed by soure_data if it were loaded"""
        buffer_type_id = self._py_field("data_type")
        buffer_type_char = BAND_DATA_TYPE_STRUCT_CHARS[buffer_type_id]
        element_size = struct.calcsize(buffer_type_char)
        return math.prod(self.source_shape) * element_size

    @property
    def data_size(self) -> int:
        """The number of bytes consumed by data if it were loaded"""
        buffer_type_id = self._py_field("data_type")
        buffer_type_char = BAND_DATA_TYPE_STRUCT_CHARS[buffer_type_id]
        element_size = struct.calcsize(buffer_type_char)
        return math.prod(self.shape) * element_size

    @property
    def data(self) -> memoryview:
        """The band data as a typed, shaped memoryview."""
        buffer_type_id = self._py_field("data_type")
        buffer_type_char = BAND_DATA_TYPE_STRUCT_CHARS[buffer_type_id]

        # Shapes that contain zeroes are supported by memroyview.cast().
        # Callers should check data_size for empty handling with non-numpy views
        # if they want to avoid a numpy dependency.
        if self.data_size == 0:
            return memoryview(self.to_numpy())

        source_data = self.source_data
        if self.chunk is not None and len(source_data) == 0:
            raise ValueError("Can't extract buffer from a reference to external data.")

        # A view is a strided window of the source; a memoryview cannot
        # express it, so it goes through numpy (one copy).
        views = self._py_field("view")
        if views:
            return memoryview(np_copy_contiguous(self.to_numpy()))

        return source_data.cast(buffer_type_char, self.shape)

    def to_numpy(self) -> "np.ndarray":
        """Convert this band's data to a numpy array (zero-copy when possible).

        A band with a view returns a read-only strided window of its source.
        """
        import numpy as np

        if self.data_size == 0:
            return np.empty(self.shape, dtype=self.data_type)

        views = self._py_field("view")
        if not views:
            return np.array(self.data, dtype=self.data_type, copy=False).reshape(
                self.shape
            )

        source_data = self.source_data
        if self.chunk is not None and len(source_data) == 0:
            raise ValueError("Can't extract buffer from a reference to external data.")
        source = np.frombuffer(source_data, dtype=self.data_type).reshape(
            self.source_shape
        )
        # Output axis i walks source axis `source_axis` from `start` by
        # `step` (0 repeats, negative reverses) for `steps` elements.
        offset = sum(
            view["start"] * source.strides[view["source_axis"]] for view in views
        )
        strides = [view["step"] * source.strides[view["source_axis"]] for view in views]
        flat = np.frombuffer(source_data, dtype=np.uint8)
        return np.lib.stride_tricks.as_strided(
            flat[offset:].view(self.data_type),
            shape=self.shape,
            strides=strides,
            writeable=False,
        )

    def __repr__(self) -> str:
        """Return a string representation of this band."""
        name_part = f" {self.name!r}" if self.name else ""
        return f"<Band{name_part} {self.data_type} {'x'.join(map(str, self.shape))}>"


def np_copy_contiguous(array):
    """A C-contiguous copy of `array`."""
    import numpy as np

    return np.ascontiguousarray(array).copy()


class _BandBatch:
    """Band arrays and pixel buffers shared by all wrappers in one batch."""

    def __init__(self, array: pa.StructArray):
        self.array = array
        self.fields = {field.name: array.field(i) for i, field in enumerate(array.type)}
        self._data_buffers = None

    @property
    def data_buffers(self):
        # BinaryViewArray.buffers() builds the list containing every variadic
        # pixel buffer. Resolve it only if pixels are accessed, and only once.
        if self._data_buffers is None:
            self._data_buffers = self.fields["data"].buffers()
        return self._data_buffers


class _RasterBatch:
    """Raster and flattened band arrays shared by all wrappers in one batch."""

    def __init__(self, storage: pa.StructArray):
        self.storage = storage
        self.fields = {
            field.name: storage.field(i) for i, field in enumerate(storage.type)
        }

        bands = self.fields["bands"]
        offsets = bands.offsets.to_pylist()
        first_offset = offsets[0]
        self.band_offsets = [offset - first_offset for offset in offsets]
        self.band_validity = bands.is_valid().to_pylist() if bands.null_count else None
        # Keep hidden values in null list slots so offsets still address the
        # original bands. flatten() would remove those values and shift rows.
        self.bands = _BandBatch(
            bands.values.slice(first_offset, offsets[-1] - first_offset)
        )

    def band_range(self, index: int) -> tuple[int, int]:
        if self.band_validity is not None and not self.band_validity[index]:
            return 0, 0
        return self.band_offsets[index], self.band_offsets[index + 1]


def _iter_rasters(array) -> Iterator[Optional[Raster]]:
    """Iterate over an Arrow raster array without re-resolving fields per row.

    The raster fields, flattened band fields, and BinaryView pixel buffers are
    shared by every yielded :class:`Raster` and :class:`Band` wrapper in each
    Arrow chunk. Pixel buffers remain zero-copy and are resolved lazily on the
    first pixel access. Null raster elements are yielded as ``None``.
    """
    if isinstance(array, pa.ChunkedArray):
        for chunk in array.chunks:
            yield from _iter_rasters(chunk)
        return

    storage = array.storage if isinstance(array, pa.ExtensionArray) else array
    if not isinstance(storage, pa.StructArray):
        raise TypeError(f"Expected a raster StructArray, not {type(storage).__name__}")

    batch = _RasterBatch(storage)
    # Indexing a struct scalar just to check validity resolves its children,
    # including every variadic pixel buffer. Read validity once per batch.
    validity = storage.is_valid().to_pylist() if storage.null_count else None
    for i in range(len(storage)):
        yield Raster._from_batch(batch, i) if validity is None or validity[i] else None


class RasterScalar(pa.ExtensionScalar):
    """Scalar type for sedona.raster extension arrays."""

    def as_py(self):
        if not self.is_valid:
            return None
        return Raster(pa.array([self.value]))


class RasterArray(pa.ExtensionArray):
    """Array type for sedona.raster extension arrays."""

    def to_pandas(self, **kwargs):
        """Convert to a Pandas Series of Raster objects (zero-copy where possible)."""
        import pandas as pd

        _check_pandas_version()

        # Create Raster objects that reference the underlying storage directly
        rasters = list(_iter_rasters(self))
        return pd.array(rasters, dtype=object)


class RasterType(pa.ExtensionType):
    """PyArrow extension type for sedona.raster.

    This extension type wraps a struct storage type representing raster data.
    """

    def __init__(self, storage_type: Any = None):
        """Create a RasterType with the given storage type.

        Parameters
        ----------
        storage_type : pa.DataType
            The underlying Arrow storage type (must be a struct type).
        """
        if storage_type is None:
            storage_type = RASTER_STORAGE_TYPE

        if not pa.types.is_struct(storage_type):
            raise TypeError(f"storage_type must be a struct type, not {storage_type}")
        super().__init__(storage_type, EXTENSION_NAME)

    def __arrow_ext_serialize__(self) -> bytes:
        """Serialize extension type metadata."""
        return b""

    @classmethod
    def __arrow_ext_deserialize__(
        cls, storage_type: pa.DataType, serialized: bytes
    ) -> "RasterType":
        return RasterType(storage_type)

    def __arrow_ext_class__(self):
        return RasterArray

    def __arrow_ext_scalar_class__(self):
        return RasterScalar

    def to_pandas_dtype(self):
        """Return the Pandas dtype for this extension type."""
        return RasterDtype()


class RasterDtype:
    """Pandas-compatible dtype for Raster arrays.

    This dtype enables conversion from Arrow to Pandas with zero-copy
    Raster objects that reference the underlying Arrow buffers.
    """

    name = "raster"
    na_value = None

    def __repr__(self):
        return "RasterDtype()"

    def __eq__(self, other):
        return isinstance(other, RasterDtype)

    def __hash__(self):
        return hash("RasterDtype")

    @classmethod
    def __from_arrow__(cls, arr):
        """Convert an Arrow array to a numpy array of Raster objects.

        This is called by PyArrow when converting to Pandas. Each Raster
        object wraps a slice of the Arrow array for zero-copy access.
        """
        import pandas as pd

        _check_pandas_version()

        # Handle ChunkedArray by iterating over chunks
        if isinstance(arr, pa.ChunkedArray):
            rasters = []
            for chunk in arr.chunks:
                rasters.extend(_iter_rasters(chunk))
            return pd.array(rasters, dtype=object)

        # Handle single array
        rasters = list(_iter_rasters(arr))
        return pd.array(rasters, dtype=object)


def register_extension_type():
    """Register the sedona.raster extension type with PyArrow.

    This should be called once at module initialization to enable
    automatic deserialization of sedona.raster arrays from IPC.
    """
    # Create a dummy storage type for registration - the actual storage
    # type will be determined during deserialization
    dummy_storage = pa.struct([("_placeholder", pa.int32())])
    try:
        pa.register_extension_type(RasterType(dummy_storage))
    except pa.ArrowKeyError:
        # Already registered
        pass


# The storage type for a raster. To ensure we get this exactly right,
# import from Rust via the Arrow PyCapsule interface.
RASTER_STORAGE_TYPE = pa.DataType._import_from_c_capsule(
    raster_type().__arrow_c_schema__()
)


EXTENSION_NAME = "sedona.raster"

# Band data type IDs (matches sedona-schema BandDataType enum discriminants)
BAND_DATA_TYPES = {
    1: "UInt8",
    2: "UInt16",
    3: "Int16",
    4: "UInt32",
    5: "Int32",
    6: "Float32",
    7: "Float64",
    8: "UInt64",
    9: "Int64",
    10: "Int8",
}

BAND_DATA_TYPE_IDS = {v.lower(): k for k, v in BAND_DATA_TYPES.items()}

# Python struct module format characters for band data types
BAND_DATA_TYPE_STRUCT_CHARS = {
    1: "B",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "d",
    8: "Q",
    9: "q",
    10: "b",
}


def _get_binary_view_buffer(
    data_array: pa.BinaryViewArray, index: int = 0, buffers=None
) -> Optional[memoryview]:
    """Extract a zero-copy memoryview from a BinaryViewArray element.

    Decodes the BinaryView format to resolve the correct variadic buffer
    for out-of-line data. Returns None for inline data (≤12 bytes) which
    requires copying. This in theory should be possible with a normal
    pyarrow array[index].as_py().as_buffer(); however, something about
    this operation forces a copy with the current PyArrow version.

    Args:
        data_array: A BinaryViewArray (may be sliced).
        index: The element index within the array (after any slicing).
        buffers: An optional cached result of ``data_array.buffers()``.

    Returns:
        A memoryview pointing directly into the variadic buffer for out-of-line
        data, or None if the data is inline and must be copied.
    """
    # BinaryView layout: [validity, views, variadic_buffers...]
    # Each view is 16 bytes:
    #   - Inline (len ≤ 12): length:i4, data:12bytes
    #   - Out-of-line (len > 12): length:i4, prefix:4bytes, buf_idx:i4, offset:i4
    if buffers is None:
        buffers = data_array.buffers()
    if len(buffers) < 2 or buffers[1] is None:
        return None

    views_buf = memoryview(buffers[1])
    # Account for array offset (e.g., from slicing) plus the requested index
    array_offset = data_array.offset + index
    view_start = array_offset * 16
    view_end = view_start + 16
    if view_end > len(views_buf):
        raise IndexError(
            f"index {index} is out of bounds for BinaryViewArray with "
            f"{len(views_buf) // 16} elements"
        )
    view_bytes = views_buf[view_start:view_end]

    # Decode length from first 4 bytes
    length = struct.unpack_from("=I", view_bytes, 0)[0]

    if length <= 12:
        # Inline data - caller must copy
        return None

    # Out-of-line: decode buffer_index and offset
    buf_idx = struct.unpack_from("=I", view_bytes, 8)[0]
    offset = struct.unpack_from("=I", view_bytes, 12)[0]

    # Variadic buffers start at index 2
    variadic_buf_idx = 2 + buf_idx
    if variadic_buf_idx >= len(buffers) or buffers[variadic_buf_idx] is None:
        raise IndexError(
            f"BinaryView references buffer index {buf_idx} but only "
            f"{len(buffers) - 2} variadic buffers are available"
        )

    data_buf = memoryview(buffers[variadic_buf_idx])
    return data_buf[offset : offset + length]


def _wrap_data_zero_copy(data) -> pa.BinaryViewArray:
    """Wrap data as a single-element BinaryViewArray without copying.

    For contiguous buffers larger than 12 bytes, this creates a zero-copy
    view. Smaller buffers are copied into the binary view's inline storage.
    """
    import numpy as np

    view = memoryview(data)
    if not view.c_contiguous:
        # Must copy if not contiguous
        data = np.ascontiguousarray(data)
        view = memoryview(data)

    nbytes = view.nbytes
    if nbytes == 0:
        return pa.array([b""], type=pa.binary_view())
    elif nbytes >= 2**31:
        raise ValueError(f"Can't store {nbytes} (>2GB) in a single raster band")

    # Build BinaryArray zero-copy using from_buffers, then cast to binary_view
    # BinaryArray buffers: [validity, offsets, data]
    offsets = pa.py_buffer(np.array([0, nbytes], dtype=np.int32))
    data_buffer = pa.py_buffer(view)
    binary_array = pa.BinaryArray.from_buffers(
        pa.binary(),
        length=1,
        buffers=[None, offsets, data_buffer],
    )

    # Cast to binary_view is zero-copy at array buffer level
    return binary_array.cast(pa.binary_view())


def _resolve_dim_names(ndim, dim_names):
    """Resolve a band's dimension names. The trailing two are the spatial
    ``(y, x)`` pair; a 2-D raster defaults to ``["y", "x"]`` and higher
    dimensionalities must name every axis explicitly."""
    if dim_names is None:
        if ndim == 2:
            return ["y", "x"]
        raise ValueError(
            f"dim_names is required for a {ndim}-dimensional raster "
            "(only 2-D defaults to ['y', 'x'])"
        )
    dim_names = list(dim_names)
    if len(dim_names) != ndim:
        raise ValueError(
            f"dim_names has {len(dim_names)} entries but the raster has {ndim} dimensions"
        )
    return dim_names


def gdal_codecs(band: int) -> str:
    """The `codecs` of a band read through GDAL: band `band` (1-based) of the
    file at the chunk's uri. Spelled as SedonaDB writes it (keys sorted, no
    whitespace) so equal codecs compare equal."""
    return json.dumps(
        [{"name": "sedona.gdal", "configuration": {"band": band}}],
        sort_keys=True,
        separators=(",", ":"),
    )


_CHUNK_TYPE = pa.struct(
    [
        pa.field("uri", pa.string_view()),
        pa.field("offset", pa.int64()),
        pa.field("size", pa.int64()),
        pa.field("content_type", pa.string_view()),
        pa.field("checksum", pa.string_view()),
        pa.field("inline", pa.binary_view()),
    ]
)


def _chunk_array(uri):
    """A one-row `chunk` column: the whole object at `uri`, or null."""
    if uri is None:
        return pa.array([None], type=_CHUNK_TYPE)
    return pa.array(
        [
            {
                "uri": uri,
                "offset": None,
                "size": None,
                "content_type": None,
                "checksum": None,
                "inline": None,
            }
        ],
        type=_CHUNK_TYPE,
    )


def _build_raster(
    dim_names,
    shape,
    data_type_id,
    *,
    data,
    crs=None,
    nodata=None,
    transform=None,
    chunk_uri=None,
    codecs=None,
):
    """Assemble a single-band raster from its components, shared by the
    `Raster.lazy` (OutDb) and `Raster.from_numpy` (InDb) constructors. The
    trailing two `dim_names`/`shape` entries are the spatial `(y, x)` axes."""
    if crs is not None:
        import geoarrow.types as gat

        crs = gat.type_spec(crs=crs).crs.to_json()
    nodata_bytes = None
    if nodata is not None:
        nodata_bytes = struct.pack(
            "<" + BAND_DATA_TYPE_STRUCT_CHARS[data_type_id], nodata
        )

    # spatial_dims / spatial_shape reference the trailing (y, x) axes, in x,y order.
    y_name, x_name = dim_names[-2], dim_names[-1]
    height, width = shape[-2], shape[-1]

    # Build band struct array with zero-copy data field
    band_data_array = _wrap_data_zero_copy(data)

    band_struct = pa.StructArray.from_arrays(
        [
            pa.array([None], type=pa.utf8()),  # name
            pa.array([list(dim_names)], type=pa.list_(pa.utf8())),  # dim_names
            pa.array([list(shape)], type=pa.list_(pa.int64())),  # source_shape
            pa.array([data_type_id], type=pa.uint32()),  # data_type
            pa.array([nodata_bytes], type=pa.binary()),  # nodata
            pa.array(
                [None],
                type=pa.list_(
                    pa.struct(
                        [  # view
                            pa.field("source_axis", pa.int64()),
                            pa.field("start", pa.int64()),
                            pa.field("step", pa.int64()),
                            pa.field("steps", pa.int64()),
                        ]
                    )
                ),
            ),
            pa.array([codecs], type=pa.string_view()),  # codecs
            _chunk_array(chunk_uri),  # chunk
            pa.array([None], type=pa.binary()),  # fill_value
            band_data_array,  # data (zero-copy)
        ],
        names=[
            "name",
            "dim_names",
            "source_shape",
            "data_type",
            "nodata",
            "view",
            "codecs",
            "chunk",
            "fill_value",
            "data",
        ],
    )

    # Wrap band in a list array (single element list containing one band)
    bands_list = pa.ListArray.from_arrays(
        pa.array([0, 1], type=pa.int32()),
        band_struct,
    )

    transform_values = (
        list(transform) if transform is not None else [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]
    )

    # Build raster struct array
    raster_struct = pa.StructArray.from_arrays(
        [
            pa.array([crs], type=pa.string_view()),  # crs
            pa.array([transform_values], type=pa.list_(pa.float64())),  # transform
            pa.array(
                [[x_name, y_name]], type=pa.list_(pa.string_view())
            ),  # spatial_dims
            pa.array([[width, height]], type=pa.list_(pa.int64())),  # spatial_shape
            bands_list,  # bands
        ],
        names=["crs", "transform", "spatial_dims", "spatial_shape", "bands"],
    )

    # Cast to the canonical storage type to ensure nullability matches
    raster_struct = raster_struct.cast(RASTER_STORAGE_TYPE)

    return Raster(raster_struct)


def _check_pandas_version():
    """Check that pandas version is >= 3.0 for raster to_pandas conversion.

    Older Pandas versions have an issue with Arrow conversion for the
    current strategy of Raster array -> Pandas conversion. This may
    be able to be worked around (the original error was a BlockManager
    error regarding a 1D/2D block).

    Raises:
        ImportError: If pandas version is less than 3.0.
    """
    import pandas as pd
    from packaging.version import Version

    if Version(pd.__version__) < Version("3.0"):
        raise ImportError(
            f"Converting raster columns to pandas requires pandas >= 3.0, "
            f"but found pandas {pd.__version__}. Use .to_arrow_table() instead."
        )
