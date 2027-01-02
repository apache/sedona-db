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
"""pandas/GeoPandas-style Series backed by a SedonaDB expression."""

import decimal
import math
import numbers
import operator
import warnings

import pyarrow as pa
from sedonadb.expr import Expr, lit

from sedonadb_geopandas._temporal import (
    coerce_duration_scalar,
    duration_arith_expr,
    normalize_temporal_scalar,
)


def is_scalar(value):
    """Whether `value` is a single value that can be broadcast to every row.

    Checking for `__array__` alone is not enough in either direction: a list or
    tuple has no `__array__` yet is a sequence, while a NumPy scalar has one and
    *is* a single value. So sequences are rejected explicitly, and anything
    array-like is judged by its dimensionality — 0-d is a scalar, anything else
    holds multiple values and has no defined row alignment here.

    Shared by operators and assignment so the two cannot disagree about what
    counts as a scalar.
    """
    if isinstance(value, (str, bytes, bytearray)):
        return True
    # An Arrow scalar is one value even when it implements __len__ (a
    # ListScalar's length is its element count, not a row count).
    if isinstance(value, pa.Scalar):
        return True
    if isinstance(value, (list, tuple, set, frozenset, dict, range)):
        return False
    if hasattr(value, "__array__"):
        return getattr(value, "ndim", None) == 0
    # Non-sequence objects (numbers, shapely geometries, None, ...) broadcast.
    return not hasattr(value, "__len__")


def normalize_scalar(value):
    """Normalize an accepted scalar into the value a literal should hold.

    A 0-d NumPy array is unwrapped (and its content normalized in turn),
    masked values and `pandas.NA` become `None` (SQL null), and NumPy scalars
    become typed Arrow scalars, which keeps their dtype and lets callers such
    as `isin` tell kinds apart. Callers apply this only after `is_scalar` has
    accepted the value.

    Temporal scalars are handed to `_temporal.normalize_temporal_scalar`,
    which chooses units losslessly and keeps timezones.
    """
    try:
        import numpy as np

        # A structured masked record must come before the generic mask check:
        # np.ma.is_masked itself raises on the mask dtype. A fully masked
        # record is missing; otherwise it broadcasts as a typed struct with
        # each masked field as null.
        if isinstance(value, np.ma.mvoid):
            names = value.dtype.names or ()
            fields_vals = {name: value[name] for name in names}
            if names and all(v is np.ma.masked for v in fields_vals.values()):
                return None
            try:
                fields = [
                    (name, pa.from_numpy_dtype(value.dtype[name])) for name in names
                ]
            except (pa.ArrowNotImplementedError, ValueError) as err:
                raise TypeError(
                    f"Cannot represent a structured NumPy scalar of dtype "
                    f"{value.dtype} faithfully; use a typed Arrow struct "
                    f"scalar instead"
                ) from err
            payload = {
                name: None if v is np.ma.masked else v.item()
                for name, v in fields_vals.items()
            }
            return pa.scalar(payload, type=pa.struct(fields))
        # A 0-d structured masked container unwraps to its record form first:
        # the generic mask check below itself raises on structured dtypes.
        # (np.ma.masked has no field names, so it never matches here.)
        if (
            isinstance(value, np.ma.MaskedArray)
            and value.ndim == 0
            and value.dtype.names
        ):
            # Unwrap through the base MaskedArray view: MaskedRecords' own
            # [()] returns another 0-d MaskedRecords, recursing forever,
            # while the base view yields the record form.
            return normalize_scalar(value.view(np.ma.MaskedArray)[()])
        # A masked value's .item() would expose the hidden data, silently turning
        # a missing value into a real number; masked means missing.
        if value is np.ma.masked or np.ma.is_masked(value):
            return None
        # A 0-D array is unwrapped first and the result re-normalized: the
        # wrapped value may itself need handling below (an object-dtype 0-d
        # array can hold a NumPy temporal). Temporal dtypes unwrap via [()]
        # because .item() would flatten them to integer ticks.
        if isinstance(value, np.ndarray) and value.ndim == 0:
            # [()] keeps the typed NumPy scalar; .item() would promote it to a
            # Python int/float (and flatten temporals to integer ticks).
            return normalize_scalar(value[()])
        # NumPy temporal scalars need unit-faithful handling: lit() rejects
        # most NumPy units directly, and .item() would flatten them to ticks.
        if isinstance(value, (np.datetime64, np.timedelta64)):
            return normalize_temporal_scalar(value)
        if isinstance(value, np.void):
            if value.dtype.fields is None:
                # A plain void's payload is its bytes.
                return value.item()
            # A structured scalar flattened to a tuple loses its field names
            # and dtypes (int16 became float64 inside a list column); a typed
            # Arrow struct keeps both. Exotic field dtypes with no Arrow
            # mapping are rejected rather than stored lossily.
            try:
                fields = [
                    (name, pa.from_numpy_dtype(value.dtype[name]))
                    for name in value.dtype.names
                ]
            except (pa.ArrowNotImplementedError, ValueError) as err:
                raise TypeError(
                    f"Cannot represent a structured NumPy scalar of dtype "
                    f"{value.dtype} faithfully; use a typed Arrow struct "
                    f"scalar instead"
                ) from err
            payload = {name: value[name].item() for name in value.dtype.names}
            return pa.scalar(payload, type=pa.struct(fields))
        if isinstance(value, np.generic) and not isinstance(
            value, (str, bytes, np.void)
        ):
            # A typed Arrow scalar keeps the NumPy dtype: .item() would
            # promote int8/float32 to int64/float64 columns and overflow
            # uint64 values past int64, which the engine supports natively.
            # (np.void has no Arrow scalar form; it falls through to .item(),
            # which yields its bytes.)
            return pa.scalar(value)
    except ImportError:
        pass
    if hasattr(value, "__array__") and getattr(value, "ndim", None) == 0:
        value = value.item()
    # Temporal Arrow scalars need sentinel-aware handling.
    if isinstance(value, pa.Scalar) and (
        pa.types.is_duration(value.type) or pa.types.is_timestamp(value.type)
    ):
        return normalize_temporal_scalar(value)
    try:
        import pandas as pd

        # pandas temporal scalars need unit- and zone-faithful handling. NaT
        # is an instance of neither Timestamp nor Timedelta but is just as
        # temporal, and assigns as a datetime missing value the way pandas
        # assigns it.
        if value is pd.NaT or isinstance(value, (pd.Timestamp, pd.Timedelta)):
            return normalize_temporal_scalar(value)
        # NaN is deliberately left as-is — pandas keeps NaN a float value; only
        # the NA sentinel becomes SQL null.
        if value is pd.NA:
            return None
    except ImportError:
        pass
    return value


def _logical_type(dtype):
    """`dtype` with any dictionary or run-end encoding unwrapped."""
    while pa.types.is_dictionary(dtype) or pa.types.is_run_end_encoded(dtype):
        dtype = dtype.value_type
    return dtype


def _matching_key(value, dtype):
    """`value` (an expression of logical type `dtype`) as a key that compares
    as pandas compares values, with the type it then has: a float's NaN is
    missing and -0.0 is 0.0, where the engine's float ordering tells both
    apart. For grouping, deduplicating, and joining on keys."""
    if pa.types.is_floating(dtype):
        return value.funcs.nanvl(lit(None)) + lit(0.0), pa.float64()
    return value, dtype


def _placeholder(dtype):
    """A value of `dtype` to stand in for a missing key."""
    if pa.types.is_boolean(dtype):
        return pa.scalar(False)
    if (
        pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or pa.types.is_string_view(dtype)
    ):
        return pa.scalar("", dtype)
    if pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype):
        return pa.scalar(b"", dtype)
    if pa.types.is_decimal(dtype):
        return pa.scalar(decimal.Decimal(0), dtype)
    if (
        pa.types.is_list(dtype)
        or pa.types.is_large_list(dtype)
        or pa.types.is_map(dtype)
    ):
        return pa.scalar([], dtype)
    if pa.types.is_fixed_size_list(dtype):
        return pa.scalar([None] * dtype.list_size, dtype)
    if pa.types.is_struct(dtype):
        return pa.scalar({}, dtype)
    for source in (pa.int64(), pa.int32()):
        try:
            return pa.array([0], source).cast(dtype)[0]
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
            continue
    raise TypeError(f"Values of type {dtype} can't be compared as keys")


def _key_columns(value, dtype, key, missing):
    """Columns `key` and `missing` holding a matching key `value` (of type
    `dtype`) so that keys compare as plain equality, a missing key matching a
    missing one as pandas has it: the key with a placeholder for a missing
    value, and whether it was missing. Plain equality keeps a join a hash
    join, and lets per-group results be joined back on the keys."""
    if pa.types.is_null(dtype):
        stand_in = lit(False)  # only missing keys, all alike
    else:
        stand_in = value.funcs.coalesce(lit(_placeholder(dtype)))
    return [stand_in.alias(key), value.is_null().alias(missing)]


def _with_crs(value, geography, crs, ctx):
    """A geometry (or geography) `value` with `crs` (a CRS from a column's
    type), or with none: the geography constructor assigns CRS84, which SRID
    0 clears without touching the value."""
    if crs is not None:
        return value.funcs.st_setcrs(ctx.lit(crs.to_json()))
    if geography:
        return value.funcs.st_setsrid(ctx.lit(0))
    return value


def _geometry_from_wkb(wkb, geography, crs, ctx):
    """A geometry, or geography if `geography`, built from `wkb`, with `crs`:
    WKB carries neither the spatial kind nor the CRS. Built from those alone,
    not from a frame, so it applies to any frame's columns, aggregates
    included."""
    value = wkb.funcs.st_geogfromwkb() if geography else wkb.funcs.st_geomfromwkb()
    return _with_crs(value, geography, crs, ctx)


def _numeric_value(other):
    """Resolve an operand to its numeric payload, unwrapping supported wrappers.

    A `Literal` or Arrow scalar is one value by the shared scalar contract, so a
    type decision (is this integer division? is this a numeric duration operand?)
    must look through the wrapper at the payload rather than judging the wrapper
    itself.
    """
    from sedonadb.expr import Literal

    value = other
    if isinstance(value, Literal):
        # Resolve through the literal's Arrow value rather than its raw Python
        # payload: SedonaDB accepts one-element containers (an Arrow array, a
        # pandas Series or one-cell frame) as single-value literals, and the
        # payload alone does not reveal that. Conversion and validation errors
        # propagate as-is — the resolver's own message (a Series of length
        # != 1, say) is more precise than any downstream type-check error.
        # The exception is a plain Python int past int64: the resolver's
        # failure for it names the wrong problem, so it is reported as the
        # overflow it is, matching the unwrapped-integer behavior. Only plain
        # ints qualify: a NumPy integer carries its own width and resolves as
        # that Arrow type (np.uint64(2**63) is a valid uint64 literal).
        raw = value._value
        if isinstance(raw, int) and not -(2**63) <= raw < 2**63:
            raise OverflowError(f"{raw} overflows the signed 64-bit range")
        value = _literal_value(value).as_py()
    if is_scalar(value):
        value = normalize_scalar(value)
    try:
        if isinstance(value, pa.Scalar):
            value = value.as_py()
    except ImportError:
        pass
    return value


def _literal_value(literal):
    """The one value `literal` holds, as an Arrow scalar, encodings unwrapped.

    Read through the literal's Arrow form, since SedonaDB accepts one-element
    containers (an Arrow array, a pandas Series or one-cell frame) as
    single-value literals; a literal resolving to any other number of values
    is rejected rather than read as its first.
    """
    import pyarrow.compute as pc

    arr = pa.array(literal)
    if len(arr) != 1:
        raise ValueError(
            f"Can't use a Literal resolving to {len(arr)} values as a single value"
        )
    while pa.types.is_dictionary(arr.type) or pa.types.is_run_end_encoded(arr.type):
        if pa.types.is_dictionary(arr.type):
            arr = arr.dictionary_decode()
        else:
            arr = pc.run_end_decode(arr)
    return arr[0]


def _operand(df, other):
    """Coerce the right-hand side of an operator into something usable.

    A `Series` is unwrapped to its expression, but only if it came from the same
    source frame as `df`: combining columns from two different frames has no
    defined meaning here (there is no row alignment) and would otherwise build a
    plan that silently returns wrong rows. A `Literal` passes through, since it
    holds a value rather than a column reference (`lit()` is a useful escape hatch
    for specifying a literal that carries a CRS). Other scalars pass through
    unchanged. A pandas/numpy array-like is rejected with a clear message, since it
    would otherwise fail obscurely as a multi-element literal.
    """
    from sedonadb.expr import Expr, Literal

    if isinstance(other, Series):
        if other._df is not df:
            raise ValueError(
                "Cannot combine Series that come from different DataFrames: "
                "there is no row alignment, so the result would be silently "
                "wrong. Reference columns of a single frame, or join the two "
                "frames first."
            )
        return other._expr
    if isinstance(other, Literal):
        return other
    if isinstance(other, Expr):
        # A bare expression records no origin, so a column reference built against
        # another frame would resolve against this one and quietly contribute this
        # frame's values. Same reasoning as assignment, which also refuses these.
        raise TypeError(
            "Cannot combine with a bare expression: an expression does not "
            "record which frame its columns came from, so one built against "
            "another frame would silently resolve against this one. Use a "
            "Series read from the same frame, or a literal."
        )
    if not is_scalar(other):
        raise TypeError(
            f"Operating against a {type(other).__name__} isn't supported (there "
            f"is no row alignment). Operate within this frame, or collect with "
            f"to_pandas() first."
        )
    # A 0-d value such as a NumPy scalar reaches here and broadcasts, matching
    # what assignment accepts; normalization unwraps it into something a
    # literal can actually hold.
    return normalize_scalar(other)


# Default for `replace()`'s `value`, telling "not given" from None, a value.
_NO_VALUE = object()


def _column_name(value):
    """`value`, a name for a column: a string."""
    if not isinstance(value, str):
        raise TypeError(f"A column name is a string, not a {type(value).__name__}")
    return value


def _replacement_pairs(to_replace, value):
    """The `(old, new)` pairs of values `replace()` takes as pandas does: a
    value and its replacement, a list of values and one replacement or a list
    of as many, or a dict of values to their replacements."""
    if isinstance(to_replace, dict):
        if value is not _NO_VALUE:
            raise TypeError(
                "replace() takes a dict of values to their replacements without a value"
            )
        pairs = list(to_replace.items())
    elif value is _NO_VALUE:
        raise TypeError(
            "replace() needs a value to replace with, or a dict of values to "
            "their replacements"
        )
    elif is_scalar(to_replace):
        if not is_scalar(value):
            raise TypeError(
                f"replace() replaces a single value with a single value, not a "
                f"{type(value).__name__}"
            )
        pairs = [(to_replace, value)]
    else:
        olds = list(to_replace)
        if is_scalar(value):
            pairs = [(old, value) for old in olds]
        else:
            news = list(value)
            if len(news) != len(olds):
                raise ValueError(
                    f"Replacement lists must match in length. Expecting "
                    f"{len(olds)} got {len(news)}"
                )
            pairs = list(zip(olds, news))
    for pair in pairs:
        for item in pair:
            if isinstance(item, Series) or not is_scalar(item):
                raise TypeError(
                    f"replace() replaces values with values, not a "
                    f"{type(item).__name__}"
                )
    return pairs


class Series:
    """A single column of a lazy SedonaDB frame, in the shape of a pandas Series.

    **EXPERIMENTAL.** A `Series` pairs a source SedonaDB `DataFrame` with an
    expression over its columns. Comparisons produce a boolean `Series` usable
    as a filter mask (`gdf[gdf["pop"] > 1000]`). Nothing is computed until
    `to_pandas()`.
    """

    # Without this, `np.array([...]) + series` never reaches our reflected
    # operator: NumPy broadcasts element-by-element and returns an object array
    # of lazy Series. Opting out of ufunc dispatch makes NumPy defer, so the
    # whole array reaches `__radd__` and is rejected by `_operand` like any
    # other multi-element operand.
    __array_ufunc__ = None

    def __init__(self, df, expr, name):
        self._df = df
        self._expr = expr
        self._name = name

    # -- element-wise comparisons -> boolean mask --------------------------
    def __gt__(self, other):
        return self._compare(other, operator.gt)

    def __ge__(self, other):
        return self._compare(other, operator.ge)

    def __lt__(self, other):
        return self._compare(other, operator.lt)

    def __le__(self, other):
        return self._compare(other, operator.le)

    def __eq__(self, other):
        return self._compare(other, operator.eq)

    def __ne__(self, other):
        return self._compare(other, operator.ne)

    def _compare(self, other, op):
        """`self <op> other`, compared as pandas compares.

        A missing value on either side (null, or NaN in a float column)
        compares False, and True for `!=`, so the result is never null and a
        mask built from it keeps or drops the rows pandas would. The engine
        alone answers null for a null, orders floats totally (NaN above every
        number, -0.0 below 0.0), and so differs from pandas on all of these.
        """
        from sedonadb.expr import Literal
        from sedonadb_geopandas._frame import _is_missing

        rhs = _operand(self._df, other)
        # A literal is missing if the value it holds is.
        value = _literal_value(other) if isinstance(other, Literal) else other
        if isinstance(other, Series):
            missing = self._missing() | other._missing()
        elif _is_missing(normalize_scalar(value)):
            missing = self._expr.is_null() | lit(True)
        else:
            missing = self._missing()
        expr = op(
            _zero_normalized(self._df, self._expr), _zero_normalized(self._df, rhs)
        )
        if op is operator.ne:
            expr = expr | missing
        else:
            expr = expr & ~missing
        return Series(self._df, expr, self._name)

    # -- boolean composition of masks --------------------------------------
    def __and__(self, other):
        return Series(self._df, self._expr & _operand(self._df, other), self._name)

    def __or__(self, other):
        return Series(self._df, self._expr | _operand(self._df, other), self._name)

    def __invert__(self):
        return Series(self._df, ~self._expr, self._name)

    # -- arithmetic --------------------------------------------------------
    # The reflected forms build `other <op> self._expr`; for a scalar left
    # operand Python falls through to the underlying expression's reflected
    # operator, so no special-casing is needed here.
    def __add__(self, other):
        return Series(self._df, self._expr + self._binary_operand(other), self._name)

    def __radd__(self, other):
        return Series(self._df, self._binary_operand(other) + self._expr, self._name)

    def __sub__(self, other):
        return Series(self._df, self._expr - self._binary_operand(other), self._name)

    def __rsub__(self, other):
        return Series(self._df, self._binary_operand(other) - self._expr, self._name)

    def __mul__(self, other):
        if self._is_duration():
            return self._duration_arith("*", other)
        return Series(self._df, self._expr * self._binary_operand(other), self._name)

    def __rmul__(self, other):
        if self._is_duration():
            return self._duration_arith("*", other)
        return Series(self._df, self._binary_operand(other) * self._expr, self._name)

    # `/` is true division here, as in pandas. The engine follows SQL, where
    # dividing two integers truncates (`1 / 2` is 0), so an integer expression is
    # cast to double first — but only when the *other* operand is also
    # integer-like. The cast is scoped that tightly because it is lossy
    # elsewhere: an integer divided by a Decimal must stay in decimal arithmetic
    # (forcing double gives 1/Decimal("0.1") -> binary rounding), and durations
    # are handled separately below. Dictionary and run-end encoding are
    # unwrapped before deciding, so an encoded integer column does not silently
    # truncate.
    # `//` is deliberately not implemented rather than mapped onto SQL division,
    # which truncates toward zero where Python floors.
    def __truediv__(self, other):
        if self._is_duration():
            return self._duration_arith("/", other)
        return Series(
            self._df,
            self._for_division(other) / self._binary_operand(other),
            self._name,
        )

    def __rtruediv__(self, other):
        return Series(
            self._df,
            self._binary_operand(other) / self._for_division(other),
            self._name,
        )

    def __neg__(self):
        return Series(self._df, -self._expr, self._name)

    def _binary_operand(self, other):
        """`_operand`, plus lossless unit coercion for duration scalars.

        The engine widens mixed-unit duration arithmetic to its interval
        type, which materializes as DateOffset objects rather than
        timedeltas, so a duration scalar operand against a duration column
        is rebuilt in the column's own unit first. Arithmetic operators only:
        comparisons across units are already correct, and requiring an exact
        conversion there would reject valid comparisons (a µs column against
        1500 ns).
        """
        value = _operand(self._df, other)
        if isinstance(value, pa.Scalar) and pa.types.is_duration(value.type):
            dtype = self._dtype()
            if pa.types.is_duration(dtype) and dtype != value.type:
                value = coerce_duration_scalar(dtype, value)
        return value

    def _dtype(self):
        """This expression's logical Arrow type, with encodings unwrapped.

        Dictionary and run-end encoding change how values are stored, not
        what they are, so a dictionary<int64> or run_end_encoded<..., int64>
        column is integer for division purposes. Read from the projected
        schema, which is a plan build, not an execution.
        """
        return _logical_type(self._stored_dtype())

    def _stored_dtype(self):
        """This expression's Arrow type as stored, encodings included."""
        return pa.schema(self._df.select(self._expr.alias("x")).schema).field("x").type

    def _is_categorical(self):
        """Whether pandas reads this column as a categorical: whether it is
        dictionary-encoded."""
        return pa.types.is_dictionary(self._stored_dtype())

    def _key(self):
        """This column as a key that compares as pandas compares values, with
        its type (see `_matching_key`)."""
        stored = self._stored_dtype()
        dtype = _logical_type(stored)
        value = self._expr if dtype == stored else self._expr.cast(dtype)
        return _matching_key(value, dtype)

    def _decoded(self):
        """This expression with any dictionary or run-end encoding cast away.

        Some functions (`isnan()`, some aggregates) accept only the plain
        type, not an encoded one.
        """
        stored = self._stored_dtype()
        dtype = _logical_type(stored)
        return self._expr if dtype == stored else self._expr.cast(dtype)

    def _is_duration(self):
        return pa.types.is_duration(self._dtype())

    def _for_division(self, other):
        """This expression, cast to double only for integer/integer division."""
        import numbers

        if not pa.types.is_integer(self._dtype()):
            return self._expr
        if isinstance(other, Series):
            other_integer = pa.types.is_integer(other._dtype())
        else:
            # Look through Literal / Arrow-scalar wrappers: `series / lit(2)` is
            # integer division just as much as `series / 2` is.
            resolved = _numeric_value(other)
            other_integer = isinstance(resolved, numbers.Integral) and not isinstance(
                resolved, bool
            )
        if other_integer:
            return self._expr.cast(pa.float64())
        return self._expr

    def _duration_arith(self, op, other):
        """Duration * number and duration / number, as in pandas."""
        return Series(
            self._df,
            duration_arith_expr(self._dtype(), self._expr, op, other),
            self._name,
        )

    # -- missing values, membership, and casting ---------------------------

    def _is_floating(self):
        return pa.types.is_floating(self._dtype())

    def _missing(self):
        """True where this column holds a missing value.

        pandas treats NaN in a float column as missing too, not only null.
        """
        expr = self._expr.is_null()
        if self._is_floating():
            expr = expr | self._decoded().funcs.isnan()
        return expr.funcs.coalesce(lit(True))

    def isna(self):
        """Whether each value is missing (null, or NaN in a float column).

        As in GeoPandas, an empty geometry is not missing.
        """
        return Series(self._df, self._missing(), self._name)

    isnull = isna

    def notna(self):
        """Whether each value is present: the inverse of `isna()`."""
        return Series(self._df, ~self._missing(), self._name)

    notnull = notna

    def fillna(self, value):
        """Replace missing values (null, or NaN in a float column) with `value`.

        `value` is a scalar or a Series from this frame, of the same kind of
        value as this column (a column holds one kind of value).
        """
        if value is None:
            raise ValueError("Must specify a fill 'value'")
        if not isinstance(value, Series) and not is_scalar(value):
            raise TypeError(
                f"fillna() takes a single value or a Series of this frame, got "
                f"{type(value).__name__}"
            )
        return self._replace(~self._missing(), value, "fillna")

    def replace(self, to_replace=None, value=_NO_VALUE, *, regex=False):
        """Replace values, as pandas' `Series.replace()` does without regular
        expressions.

        `to_replace` is a value, replaced by `value`; a list of values, each
        replaced by `value` or by the value at its place in a list `value`; or
        a dict of values to their replacements, without `value`. A missing
        value (None or NaN) matches the missing values. Values are replaced
        all at once (`{1: 2, 2: 3}` makes a 1 a 2, not a 3), and match as
        pandas compares them: 1 matches 1.0 but not True, and 0.0 matches
        -0.0. A value of another kind than this column holds matches nothing;
        a replacement of another kind raises, a column holding one kind of
        value, where pandas makes it a column of Python objects.
        """
        if regex:
            raise NotImplementedError("replace() does not support regex")
        return self._replaced(_replacement_pairs(to_replace, value))

    def _replaced(self, pairs):
        """This column with the `(old, new)` value `pairs` replaced, all at
        once."""
        result = self
        # Each pair is put where its old value is in this column as it was,
        # so that a replacement is not replaced again; where pairs share an
        # old value, the last replaces it, as in pandas.
        for old, new in pairs:
            if self._holds(old):
                result = result._replace(~self._equals(old), new, "replace")
        return result

    def _equals(self, value):
        """Where this column holds `value` (never null). A missing `value`
        matches the missing values, and an integer beyond int64 as `isin()`
        matches it: exactly, as a value of this column's type."""
        from sedonadb_geopandas._frame import _is_missing

        if _is_missing(normalize_scalar(value)):
            return self._missing()
        if _beyond_int64(value):
            return self.isin([value])._expr
        return self._compare(value, operator.eq)._expr

    def _holds(self, value):
        """Whether a scalar `value` is the kind of value this column holds."""
        if _beyond_int64(value):
            # A number, though no literal holds it without a type.
            return _kind(self._dtype()) == "number"
        try:
            self._replacement(value, "fillna")
        except TypeError:
            return False
        return True

    def copy(self, deep=True):
        """This column. Its data is never changed in place, so `deep` changes
        nothing."""
        return type(self)(self._df, self._expr, self._name)

    def isin(self, values):
        """Whether each value is one of `values`.

        As in pandas, values compare without coercion across kinds (a number
        never matches a string, while True matches 1 and 1 matches 1.0), and a
        missing value is a member only when `values` holds a missing marker
        that pandas matches for this column's type: NaN but not None in a float
        column, for instance.
        """
        if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
            raise TypeError(
                f"only list-like objects are allowed to be passed to isin(), you "
                f"passed a {type(values).__name__!r}"
            )
        if isinstance(values, Series):
            raise TypeError(
                "isin() takes plain values, not a lazy Series; collect it first"
            )
        from sedonadb_geopandas._frame import _is_missing

        given = list(values)
        present, any_missing = [], False
        for value in given:
            normalized = normalize_scalar(value)
            if _is_missing(normalized):
                any_missing = True
            else:
                present.append(normalized)
        dtype = self._dtype()
        present = self._members(dtype, present)
        # False, as an expression over this column: a bare literal is not an
        # expression, so `~`, `isna()` or `astype()` on the result would fail.
        expr = self._expr.is_null() & lit(False)
        if present:
            expr = self._isin(present).funcs.coalesce(lit(False))
        if any_missing:
            # The stored type, since an encoding can change the pandas dtype:
            # a dictionary column becomes a categorical, whose missing value
            # is NaN. The values as given, all of them: pandas' answer for a
            # missing value can depend on the whole list (NumPy's NaT matches
            # a missing geometry only on its own).
            matches_null, matches_nan = _missing_members(
                self._stored_dtype(), dtype, given
            )
            if matches_null:
                expr = expr | self._expr.is_null()
            if matches_nan:
                expr = expr | self._decoded().funcs.isnan().funcs.coalesce(lit(False))
        return Series(self._df, expr, self._name)

    def _isin(self, values):
        """The membership expression for compatible, non-missing `values`."""
        return self._expr.isin(values)

    def _members(self, dtype, values):
        """The `values`, none missing, that `isin()` can match in this column
        of `dtype`, in its terms (see `_comparable`)."""
        return _comparable(dtype, values)

    def astype(self, dtype):
        """Cast to `dtype` (a NumPy/pandas dtype name, Python type, or Arrow type).

        As in pandas, casting a missing value to an integer type raises, and a
        float's fractional part is truncated. Casting to `bool` follows
        truthiness: a number is True unless it is zero (NaN is True), a string
        unless it is empty, and a missing value as pandas treats the missing
        value of this column's type. Casting to a string keeps missing values
        missing (pandas' `"string"` dtype, not `str`, which writes the text
        "nan"), and a float's text is Arrow's formatting ("1" and "NaN" rather
        than "1.0" and "nan"). Casting to `object` leaves the values as they
        are: an Arrow-backed column has no object type.
        """
        if _is_object_dtype(dtype):
            return Series(self._df, self._expr, self._name)
        target = _arrow_type(dtype)
        source = self._dtype()
        if pa.types.is_boolean(target):
            truth = _truthiness(self._expr, source)
            if truth is not None:
                return Series(self._df, truth, self._name)
        expr = self._expr.cast(target)
        if pa.types.is_integer(target):
            # The engine casts a null to a null silently (and NaN with its own
            # message); pandas raises for any missing value, an integer
            # column's included.
            expr = expr + _fail_where(
                self._missing(),
                "Cannot convert non-finite values (NA or inf) to integer",
            ).cast(target)
        return Series(self._df, expr, self._name)

    __hash__ = None

    # -- selection, bounds, and rounding -----------------------------------
    def where(self, cond, other=None):
        """This column where `cond` is true, and `other` elsewhere, as in pandas.

        `cond` is a boolean Series from this frame, or a callable that takes
        this Series and returns one; a value is kept only where `cond` is
        true, so a missing condition replaces it, as in pandas. `other` is a
        scalar or a Series from this frame, of the same kind of value as this
        column (a column holds one kind of value); by default, the replaced
        values are missing.
        """
        keep = self._condition(cond, "where").funcs.coalesce(lit(False))
        return self._replace(keep, other, "where")

    def mask(self, cond, other=None):
        """This column, with `other` where `cond` is true, as in pandas.

        The inverse of `where()`: a value is kept only where `cond` is false,
        so a missing condition replaces it here too.
        """
        keep = (~self._condition(cond, "mask")).funcs.coalesce(lit(False))
        return self._replace(keep, other, "mask")

    def _condition(self, cond, method):
        """`cond` (or what a callable `cond` returns for this Series) as a
        boolean expression over this frame."""
        if callable(cond) and not isinstance(cond, Series):
            cond = cond(self)
        if not isinstance(cond, Series):
            if is_scalar(cond):
                # pandas' message: a single value is not a condition per row.
                raise ValueError("Array conditional must be same shape as self")
            raise TypeError(
                f"{method}() takes a boolean Series from this frame as its "
                f"condition, not a {type(cond).__name__} (there is no row "
                f"alignment)"
            )
        _operand(self._df, cond)
        dtype = cond._dtype()
        if not pa.types.is_boolean(dtype):
            raise ValueError(f"Boolean array expected for the condition, not {dtype}")
        return cond._decoded()

    def _replace(self, keep, other, method):
        """This column where `keep` (never null) is true, and `other` elsewhere."""
        chosen = self._decoded()
        dtype = self._dtype()
        replacement = self._replacement(other, method)
        if replacement is None:
            if pa.types.is_null(dtype):
                # Nothing but missing values either way.
                return Series(self._df, chosen, self._name)
            replacement = lit(pa.scalar(None, dtype))
        else:
            replacement, other_dtype = replacement
            target = _common_type(dtype, other_dtype)
            if target is not None and target != dtype and _fits(replacement, dtype):
                # A scalar this column's own type holds exactly leaves the
                # column as it is: a finer unit could overflow its values.
                target = dtype
            if target is not None:
                chosen, replacement = _cast(chosen, target), _cast(replacement, target)
        return Series(self._df, _choose(keep, chosen, replacement), self._name)

    def _replacement(self, other, method):
        """`other`, to put in this column, with its type (None if missing); a
        TypeError if it is another kind of value than the column holds."""
        from sedonadb.expr import Literal

        if _absent(other):
            return None
        replacement = _operand(self._df, other)
        if not isinstance(replacement, (Expr, Literal)):
            replacement = lit(replacement)
        dtype = self._dtype()
        other_dtype = _logical_type(
            pa.schema(self._df.select(replacement.alias("x")).schema).field("x").type
        )
        # A column of the null type holds no kind of value yet, and a null of
        # the null type fits any column.
        if (
            not pa.types.is_null(dtype)
            and not pa.types.is_null(other_dtype)
            and _value_kind(dtype) != _value_kind(other_dtype)
        ):
            raise TypeError(
                f"{method}() can't put a {other_dtype} value in a {dtype} "
                f"column: a column holds one kind of value"
            )
        return replacement, other_dtype

    def clip(self, lower=None, upper=None):
        """Each value limited to the range from `lower` to `upper`, as in pandas.

        A bound is a scalar or a Series from this frame. A missing bound (None
        or NaN, or a missing value of a Series bound) is no bound, and a
        missing value stays missing. Two scalar bounds in the wrong order are
        swapped, as pandas does.
        """
        if not isinstance(lower, Series) and not isinstance(upper, Series):
            if not _absent(lower) and not _absent(upper):
                try:
                    if _plain(lower) > _plain(upper):
                        lower, upper = upper, lower
                except TypeError:
                    pass
        result = self
        if not _absent(lower):
            result = result._bounded(lower, operator.ge)
        if not _absent(upper):
            result = result._bounded(upper, operator.le)
        return result

    def _bounded(self, bound, op):
        """This column, with `bound` wherever a value fails `value <op> bound`.

        As in pandas, a missing value is kept, as is any value where a Series
        bound is missing; comparisons follow pandas (-0.0 meets a bound of 0.0).
        """
        keep = self._compare(bound, op)._expr | self._missing()
        if isinstance(bound, Series):
            keep = keep | bound._missing()
        return self._replace(keep, bound, "clip")

    def between(self, left, right, inclusive="both"):
        """Whether each value lies between `left` and `right`, as in pandas.

        `inclusive` is "both", "neither", "left", or "right". A bound is a
        scalar or a Series from this frame; a missing value or bound compares
        False.
        """
        operators = {
            "both": (operator.ge, operator.le),
            "left": (operator.ge, operator.lt),
            "right": (operator.gt, operator.le),
            "neither": (operator.gt, operator.lt),
        }
        if not isinstance(inclusive, str) or inclusive not in operators:
            raise ValueError(
                "Inclusive has to be either string of 'both','left', 'right', "
                "or 'neither'."
            )
        above, below = operators[inclusive]
        return self._compare(left, above) & self._compare(right, below)

    def round(self, decimals=0):
        """Each value rounded to `decimals` places, half to even, as in pandas.

        A negative `decimals` rounds to tens, hundreds, and so on. As in pandas
        (NumPy), a float is scaled, rounded half to even, and scaled back in its
        own precision; an integer is unchanged unless `decimals` is negative,
        and a boolean is unchanged.
        """
        if not isinstance(decimals, numbers.Integral) or isinstance(decimals, bool):
            raise TypeError(f"decimals must be an integer, got {decimals!r}")
        dtype = self._dtype()
        expr = self._decoded()
        if pa.types.is_boolean(dtype) or (pa.types.is_integer(dtype) and decimals >= 0):
            return Series(self._df, expr, self._name)
        if pa.types.is_integer(dtype):
            factor = lit(10.0**-decimals)
            rounded = _half_even(expr.cast(pa.float64()) / factor, pa.float64())
            return Series(self._df, (rounded * factor).cast(dtype), self._name)
        if not pa.types.is_floating(dtype):
            raise TypeError(f"round() needs an integer or float column, not {dtype}")
        scale = 10.0 ** abs(decimals)
        if pa.types.is_float16(dtype):
            import numpy as np

            # The engine has no float16 arithmetic, so each step is computed
            # in float32 and rounded to float16, which, float32 having more
            # than twice the precision, is what float16 arithmetic gives. The
            # scale is a float16 too (infinite if it overflows), as in NumPy.
            precision = pa.float32()

            def step(v):
                return v.cast(pa.float16()).cast(pa.float32())

            with np.errstate(over="ignore"):
                scale = float(np.float16(scale))
        else:
            precision = dtype

            def step(v):
                return v

        value = expr.cast(precision)
        factor = lit(pa.scalar(scale, precision))
        if decimals >= 0:
            rounded = step(_half_even(step(value * factor), precision) / factor)
        else:
            rounded = step(_half_even(step(value / factor), precision) * factor)
        return Series(self._df, rounded.cast(dtype), self._name)

    def abs(self):
        """The absolute value of each element, as in pandas.

        Numbers and timedeltas; a boolean column is returned unchanged.
        """
        dtype = self._dtype()
        expr = self._decoded()
        if pa.types.is_boolean(dtype):
            return Series(self._df, expr, self._name)
        if _kind(dtype) == "number":
            return Series(self._df, expr.funcs.abs(), self._name)
        if pa.types.is_duration(dtype):
            # The engine's abs() takes numbers only; a duration's magnitude is
            # that of its count of units.
            magnitude = expr.cast(pa.int64()).funcs.abs().cast(dtype)
            return Series(self._df, magnitude, self._name)
        raise TypeError(f"abs() needs a numeric or timedelta column, not {dtype}")

    def __abs__(self):
        return self.abs()

    # -- row selection -----------------------------------------------------
    def dropna(self):
        """This column without its missing values.

        Dropping rows makes a new frame: the result can't be combined with a
        Series of the original one (there is no row alignment).
        """
        return type(self)(self._df.filter(~self._missing()), self._expr, self._name)

    def head(self, n=5):
        """At most `n` values of this column, as a Series of a new frame.

        Which values come back isn't guaranteed: the frame has no inherent
        row order.
        """
        if not isinstance(n, numbers.Integral) or n < 0:
            raise ValueError(
                f"head() needs a non-negative number of rows, got {n!r} (this "
                f"frame has no row order to count back from)"
            )
        return type(self)(self._df.limit(n), self._expr, self._name)

    def tail(self, n=5):
        """The last `n` values of this column, as a Series of a new frame.

        Last in the order of a sorted column (see `sort_values()`), as in
        pandas; otherwise which values come back isn't guaranteed, as for
        `head()`. This computes the number of rows.
        """
        from sedonadb_geopandas._frame import _tail_offset

        offset = _tail_offset(self._df, n)
        return type(self)(self._df.limit(n, offset=offset), self._expr, self._name)

    def sort_values(
        self, *, ascending=True, na_position="last", ignore_index=False, key=None
    ):
        """This column sorted, as a Series of a new frame, as in pandas.

        As in pandas, NaN in a float column sorts as missing, placed by
        `na_position`. There is no index, so `ignore_index` changes nothing,
        and `key` is not supported. As for `DataFrame.sort_values()`, an
        operation that does not keep the order (a join, an aggregation) may
        not keep it.
        """
        if key is not None:
            raise NotImplementedError("sort_values() does not support key")
        if not isinstance(ascending, bool):
            raise TypeError(f"ascending must be a bool, got {ascending!r}")
        frame = self._frame().sort_values(
            self._name, ascending=ascending, na_position=na_position
        )
        return type(self)(frame._df, frame._df[self._name], self._name)

    def drop_duplicates(self, *, keep="first", ignore_index=False):
        """This column without duplicate values, as a Series of a new frame,
        as in pandas.

        Values compare as `DataFrame.drop_duplicates()` compares them: NaN and
        a missing value are one value, as are -0.0 and 0.0, and geometries
        compare by their WKB. Without a row order, `keep="first"` and
        `keep="last"` keep one of each duplicate value; `keep=False` drops
        every value that has a duplicate. There is no index, so `ignore_index`
        changes nothing.
        """
        frame = self._frame().drop_duplicates(keep=keep)
        return type(self)(frame._df, frame._df[self._name], self._name)

    def _frame(self):
        """This column alone, as a frame."""
        from sedonadb_geopandas._frame import GeoDataFrame

        return GeoDataFrame(self._df.select(self._expr.alias(self._name)), None)

    # -- name, type, and size ----------------------------------------------
    @property
    def name(self):
        """The name of this column."""
        return self._name

    @name.setter
    def name(self, value):
        self._name = _column_name(value)

    def rename(self, index=None, *, inplace=False):
        """This column under the name `index`, as pandas' `Series.rename()`
        names a Series.

        A mapping or a function would relabel the index, which there is none
        of. A name is a string: a column of a frame has one.
        """
        if callable(index) or hasattr(index, "keys"):
            raise NotImplementedError(
                "rename() names this column: there is no index to relabel"
            )
        name = _column_name(index)
        if inplace:
            self._name = name
            return None
        return type(self)(self._df, self._expr, name)

    @property
    def dtype(self):
        """The pandas dtype of this column, as `to_pandas()` gives it when no
        value is missing.

        Whether a value is missing isn't known before the column is
        computed, so an integer column with a missing value has an integer
        dtype here, where pandas makes its values floats. A categorical
        column's categories are those of its values, so its dtype computes
        it.
        """
        df = self._df.select(self._expr.alias(self._name))
        return _pandas_dtypes(df)[self._name]

    def __len__(self):
        return self._df.count()

    @property
    def shape(self):
        """The number of values, as a tuple (this computes it)."""
        return (len(self),)

    @property
    def size(self):
        """The number of values (this computes it)."""
        return len(self)

    @property
    def empty(self):
        """Whether this column has no values (this computes whether it has one)."""
        return self._df.limit(1).count() == 0

    @property
    def ndim(self):
        return 1

    # -- reductions (computed) ---------------------------------------------
    def _valued(self):
        """This column, decoded, with every missing value as SQL null.

        pandas skips missing values in reductions, and in a float column NaN
        is missing; the engine's aggregates would count it, propagate it, or
        sort it last. `nanvl()` tests each value for NaN, where an equality
        test against NaN would miss a NaN of another sign or payload (the
        engine's float ordering tells them apart).
        """
        expr = self._decoded()
        if self._is_floating():
            expr = expr.funcs.nanvl(lit(None))
        return expr

    def _reduce(self, aggregate):
        """Compute one aggregate over this column as a pandas scalar."""
        return self._df.agg(aggregate.alias("x")).to_pandas()["x"].iloc[0]

    def _numeric(self, method):
        """This column's values for an arithmetic reduction, booleans as 0/1."""
        kind = _kind(self._dtype())
        if kind == "bool":
            return self._valued().cast(pa.int64())
        if kind == "number":
            return self._valued()
        raise TypeError(
            f"{method}() needs a numeric or boolean column, not {self._dtype()}"
        )

    def _has_order(self):
        dtype = self._dtype()
        return _kind(dtype) in ("number", "bool", "string") or _is_temporal(dtype)

    def _ordered(self, method):
        if self._has_order():
            return self._valued()
        raise TypeError(f"{method}() is not supported for {self._dtype()}")

    def _distinct_values(self, method):
        dtype = self._dtype()
        if isinstance(dtype, pa.ExtensionType):
            raise NotImplementedError(f"{method}() is not supported for geometry")
        # As keys compare, in the column's own type.
        values, key_type = _matching_key(self._decoded(), dtype)
        if key_type != dtype:
            values = values.cast(dtype)
        return self._df.select(values.alias("x"))

    def _aggregate(self, func, ddof=1, min_count=0, skipna=True):
        """The aggregate expression for the reduction `func` of this column,
        skipping missing values as pandas does, and a function finishing its
        result (identity but for geometry).

        Shared by this column's own reductions, a frame's, and grouped
        aggregation.
        """
        if func == "sum":
            total = self._numeric("sum").funcs.sum()
            if min_count > 0:
                # Missing, as in pandas, with fewer than min_count values.
                enough = self._valued().funcs.count() >= lit(min_count)
                return _choose(enough, total, lit(None)), _same
            return total.funcs.coalesce(lit(0)), _same
        if func in ("mean", "median"):
            name = "avg" if func == "mean" else "median"
            values = self._numeric(func).cast(pa.float64())
            return getattr(values.funcs, name)(), _same
        if func == "std":
            return self._spread("std", ddof, "stddev", "stddev_pop"), _same
        if func == "var":
            return self._spread("var", ddof, "var_samp", "var_pop"), _same
        if func == "sem":
            spread = self._spread("sem", ddof, "stddev", "stddev_pop")
            count = self._numeric("sem").funcs.count().cast(pa.float64())
            return spread / count.funcs.sqrt(), _same
        if func == "any":
            truth = self._truth("any", skipna)
            return truth.funcs.bool_or().funcs.coalesce(lit(False)), _same
        if func == "all":
            truth = self._truth("all", skipna)
            return truth.funcs.bool_and().funcs.coalesce(lit(True)), _same
        if func in ("min", "max"):
            return getattr(self._ordered(func).funcs, func)(), _same
        if func in ("first", "last"):
            # A value that is not missing: with no row order to take the first
            # or last by, the smallest or the largest, or any for a type
            # without an order.
            if not self._has_order():
                return self._expr.funcs.array_agg(), _any_value
            extreme = "min" if func == "first" else "max"
            return getattr(self._ordered(func).funcs, extreme)(), _same
        if func == "count":
            return self._valued().funcs.count(), _same
        raise ValueError(f"{func!r} is not a supported aggregation")

    def sum(self, min_count=0):
        """The sum of the values, skipping missing ones; 0 when there are none
        (missing with fewer than `min_count` values).

        Computes the result. As in pandas, booleans count as 0 and 1.
        """
        return self._reduce(self._aggregate("sum", min_count=min_count)[0])

    def mean(self):
        """The mean of the values, skipping missing ones; NaN when there are none."""
        return self._reduce(self._aggregate("mean")[0])

    def median(self):
        """The median of the values, skipping missing ones; NaN when there are none."""
        return self._reduce(self._aggregate("median")[0])

    def std(self, ddof=1):
        """The standard deviation, skipping missing values (`ddof` 1 or 0)."""
        return self._reduce(self._aggregate("std", ddof=ddof)[0])

    def var(self, ddof=1):
        """The variance, skipping missing values (`ddof` 1 or 0)."""
        return self._reduce(self._aggregate("var", ddof=ddof)[0])

    def _spread(self, method, ddof, sample, population):
        if ddof not in (0, 1):
            raise NotImplementedError(
                f"{method}() supports ddof=1 or ddof=0, got {ddof!r}"
            )
        values = self._numeric(method).cast(pa.float64())
        return getattr(values.funcs, sample if ddof == 1 else population)()

    def min(self):
        """The smallest value, skipping missing ones; NaN when there are none."""
        return self._extreme("min")

    def max(self):
        """The largest value, skipping missing ones; NaN when there are none."""
        return self._extreme("max")

    def _extreme(self, method):
        result = self._reduce(self._aggregate(method)[0])
        return math.nan if result is None else result

    def sem(self, ddof=1):
        """The standard error of the mean, skipping missing values (`ddof` 1
        or 0); NaN with too few values."""
        return self._reduce(self._aggregate("sem", ddof=ddof)[0])

    def skew(self, skipna=True):
        """The skewness of the values, bias-corrected as pandas computes it,
        skipping missing values (any makes it NaN if `skipna=False`); NaN with
        fewer than three values, or with none that differ (as pandas 3 has
        it: pandas 2 says 0)."""
        return _shapes([self], "skew", skipna)[0]

    def kurt(self, skipna=True):
        """The excess kurtosis (Fisher's) of the values, bias-corrected as
        pandas computes it, skipping missing values; NaN with fewer than four
        values, or with none that differ."""
        return _shapes([self], "kurt", skipna)[0]

    kurtosis = kurt

    def any(self, *, skipna=True):
        """Whether any value is true, as Python reads it (not 0, not empty),
        skipping missing values; with `skipna=False`, a missing value is as
        true as pandas reads it. False if there are no values."""
        return self._reduce(self._aggregate("any", skipna=skipna)[0])

    def all(self, *, skipna=True):
        """Whether every value is true (see `any()`); True if there are no
        values."""
        return self._reduce(self._aggregate("all", skipna=skipna)[0])

    def _truth(self, method, skipna):
        """This column's values as booleans for `any()` and `all()`, as
        Python reads them; missing where a value is missing if `skipna`."""
        truth = self._value_truth(method)
        if skipna:
            truth = _choose(~self._missing(), truth, lit(pa.scalar(None, pa.bool_())))
        return truth

    def _value_truth(self, method):
        """This column's values as booleans, a missing value as pandas reads it."""
        dtype = self._dtype()
        if pa.types.is_timestamp(dtype) or pa.types.is_date(dtype):
            # As pandas 3 (pandas 2 reads them as counts of units).
            raise TypeError(f"'{method}' with datetime64 dtypes is not supported")
        if pa.types.is_duration(dtype):
            # True unless zero; NaT, a count of units to pandas, is true.
            truth = (self._decoded().cast(pa.int64()) != lit(0)).funcs.coalesce(
                lit(True)
            )
        elif pa.types.is_null(dtype):
            # Nothing but missing values, which pandas reads as None: false.
            truth = self._decoded().is_not_null()
        else:
            truth = _truthiness(self._decoded(), dtype)
        if truth is None:
            raise TypeError(f"{method}() is not supported for {dtype}")
        return truth

    def count(self):
        """The number of values that are not missing (NaN counts as missing)."""
        return self._reduce(self._aggregate("count")[0])

    def quantile(self, q=0.5, interpolation="linear"):
        """The `q` quantile(s), skipping missing values, interpolated linearly.

        A single `q` gives a number; a list gives a pandas Series indexed by
        `q`, as in pandas.
        """
        if interpolation != "linear":
            raise NotImplementedError(
                f"quantile() supports interpolation='linear' only, got {interpolation!r}"
            )
        many = not isinstance(q, numbers.Real)
        qs = [float(value) for value in (q if many else [q])]
        if any(not 0 <= value <= 1 for value in qs):
            raise ValueError("percentiles should all be in the interval [0, 1]")
        values = self._numeric("quantile").cast(pa.float64())
        results = []
        if qs:
            row = _one_row(self._df.agg(*_quantile_aggregates(values, qs, "q")))
            results = _interpolated(row, "q", qs)
        if not many:
            return results[0]
        import pandas as pd

        index = pd.Index(qs, dtype="float64")
        return pd.Series(results, index=index, name=self._name, dtype="float64")

    def nunique(self, dropna=True):
        """The number of distinct values, a missing value counting once if
        `dropna=False`. Geometries are distinct if their WKB is, as GeoPandas
        tells them apart."""
        if isinstance(self._dtype(), pa.ExtensionType):
            wkb = self._decoded().funcs.st_asbinary()
            distinct = self._df.select(wkb.alias("x")).distinct()
        else:
            distinct = self._distinct_values("nunique").distinct()
        if dropna:
            return self._reduce_on(distinct, distinct["x"].funcs.count())
        return distinct.count()

    def _reduce_on(self, df, aggregate):
        return df.agg(aggregate.alias("n")).to_pandas()["n"].iloc[0]

    def unique(self):
        """The distinct values, as pandas' `unique()` returns them.

        A missing value appears once. Unlike pandas, the values are not in
        order of first appearance: a lazy frame has no row order.
        """
        distinct = self._distinct_values("unique").distinct()
        return distinct.to_pandas()["x"].unique()

    def value_counts(self, normalize=False, sort=True, ascending=False, dropna=True):
        """How often each distinct value occurs, as a pandas Series, as in pandas.

        Values with the same count are ordered by value, since a lazy frame has
        no order of first appearance to break ties by (and with `sort=False`,
        the values are in value order). A dictionary-encoded column's values
        come back decoded, not as a categorical.
        """
        import pandas as pd

        values = self._distinct_values("value_counts")
        if dropna:
            values = values.filter(values["x"].is_not_null())
        # Rows per value, a missing one included (count of the value would
        # skip it).
        counts = (
            values.group_by("x")
            .agg(values._ctx.lit(1).funcs.count().alias("n"))
            .to_pandas()
        )
        keys = counts["x"]
        if keys.dtype == "float16":
            # pandas has no float16 index; it promotes such keys to float32.
            keys = keys.astype("float32")
        result = pd.Series(
            counts["n"].to_numpy(),
            index=pd.Index(keys, name=self._name),
            name="proportion" if normalize else "count",
        )
        result = result.sort_index(na_position="last", kind="stable")
        if sort:
            result = result.sort_values(ascending=ascending, kind="stable")
        if normalize:
            result = result / result.sum()
        return result

    def mode(self, dropna=True):
        """The most frequent value(s), sorted, as a pandas Series, as in pandas.

        Values compare as `value_counts()` compares them: NaN is a missing
        value, which counts with `dropna=False`, and -0.0 is 0.0. Of a
        categorical, a categorical of its categories, in their order.
        """
        import pandas as pd

        if self._is_categorical():
            return self._categorical_mode(dropna)
        counts = self.value_counts(sort=False, dropna=dropna)
        if not len(counts):
            # No values: an empty Series of this column's dtype.
            return pd.Series([], dtype=self.dtype, name=self._name)
        # In value order, a missing value last, as value_counts(sort=False)
        # gives them.
        modes = counts.index[counts == counts.max()]
        return pd.Series(modes, name=self._name)

    def _categorical_mode(self, dropna):
        """mode() of a categorical: its codes', of its categories, in their
        order, a missing value (code -1) first, as pandas has them.

        Each value counted is matched to its category as it is: value_counts()
        holds integers counted with a missing value as floats, which can't
        tell 2**63 + 1 from 2**63 + 2.
        """
        import numpy as np
        import pandas as pd
        import pyarrow.compute as pc

        values = self._distinct_values("mode")
        if dropna:
            values = values.filter(values["x"].is_not_null())
        counts = values.group_by("x").agg(values._ctx.lit(1).funcs.count().alias("n"))
        counts = counts.to_arrow_table()
        keys, n = counts["x"], counts["n"].to_numpy()
        # Its categories, which computing the dtype computes the column for.
        dtype = self.dtype
        present = pc.is_valid(keys)
        codes = np.full(len(keys), -1)
        codes[present.to_numpy()] = dtype.categories.get_indexer(
            pc.filter(keys, present).to_pandas()
        )
        modes = np.sort(codes[n == n.max()]) if len(n) else codes
        categorical = pd.Categorical.from_codes(modes, dtype=dtype)
        return pd.Series(categorical, name=self._name)

    def nlargest(self, n=5, keep="first"):
        """The `n` largest values, largest first, as a Series of a new frame,
        as in pandas: missing values come after them, if there are fewer
        than `n`.

        Which of tied values are kept isn't guaranteed (there is no row
        order), so `keep="first"` and `keep="last"` are alike; `keep="all"`
        keeps every value tied with the `n`-th.
        """
        return self._extremes(n, keep, "nlargest")

    def nsmallest(self, n=5, keep="first"):
        """The `n` smallest values, smallest first (see `nlargest()`)."""
        return self._extremes(n, keep, "nsmallest")

    def _extremes(self, n, keep, method):
        if keep not in ("first", "last", "all"):
            raise ValueError('keep must be either "first", "last" or "all"')
        if not isinstance(n, numbers.Integral) or isinstance(n, bool):
            raise TypeError(f"{method}() needs an integer n, not {n!r}")
        dtype = self._dtype()
        if not (
            _kind(dtype) in ("number", "bool")
            or pa.types.is_timestamp(dtype)
            or pa.types.is_duration(dtype)
        ):
            raise TypeError(f"Cannot use method '{method}' with dtype {self.dtype}")
        largest = method == "nlargest"
        # Missing values last, as pandas fills up with them past the values.
        ordered = self.sort_values(ascending=not largest)
        n = max(int(n), 0)
        if keep != "all" or n == 0:
            return ordered.head(n)
        # The n-th of the values, and every value tied with it; with fewer
        # values than n, all of them and every missing value, as in pandas.
        present = self.dropna()
        nth = present.sort_values(ascending=not largest)
        nth = nth._df.limit(1, offset=n - 1).select(nth._expr.alias("x"))
        nth = nth.to_pandas()["x"]
        if not len(nth):
            return ordered
        tied = present._compare(nth.iloc[0], operator.ge if largest else operator.le)
        kept = type(self)(present._df.filter(tied._expr), self._expr, self._name)
        return kept.sort_values(ascending=not largest)

    def describe(self, percentiles=None, include=None, exclude=None):
        """A summary of the values, as a pandas Series, as pandas'
        `describe()`.

        For numbers: count, mean, std, min, percentiles and max; for
        durations the same, for timestamps the same without std; for
        booleans, strings, categoricals (of numbers too, as pandas describes
        them) and geometries (alike if their WKB is): count, unique, top (the
        most frequent value) and freq. Of values as frequent as each other,
        top is the smallest (of geometries, the one of the smallest WKB), as
        there is no order of first appearance to break the tie by; of a
        categorical's, the first category, as in pandas. Which percentiles
        are reported is as pandas has it, and they are interpolated as pandas
        does.
        """
        return _descriptions([self], percentiles)[0]

    def _described_measures(self, row, i, quantiles, labels):
        """This column's description from the statistics `_descriptions()`
        computed into `row` as column `i`, and its `quantiles`: floats for
        numbers, pandas timestamps or timedeltas for times."""
        import pandas as pd

        def number(value):
            return math.nan if value is None or pd.isna(value) else float(value)

        dtype = self._dtype()
        if _kind(dtype) == "number":
            values = [
                row[f"n{i}"],
                row[f"mean{i}"],
                row[f"std{i}"],
                row[f"min{i}"],
                *quantiles,
                row[f"max{i}"],
            ]
            values = [number(value) for value in values]
            index = ["count", "mean", "std", "min", *labels, "max"]
            return pd.Series(values, index=index, name=self._name, dtype="float64")
        names = ["mean"] if pa.types.is_timestamp(dtype) else ["mean", "std"]
        # A mean, spread or percentile of times between two counts of their
        # unit is cut toward zero, as pandas does; read back through Arrow,
        # in the column's unit and time zone. (A timestamp has no spread.)
        computed = [row[f"{name}{i}"] for name in names] + list(quantiles)
        ticks = [None if pd.isna(value) else int(value) for value in computed]
        times = pa.array(ticks, pa.int64()).cast(dtype).to_pandas().tolist()
        means, percentiles = times[: len(names)], times[len(names) :]
        values = [
            int(row[f"n{i}"]),
            *means,
            row[f"min{i}"],
            *percentiles,
            row[f"max{i}"],
        ]
        values = [pd.NaT if value is None else value for value in values]
        index = ["count", *names, "min", *labels, "max"]
        return pd.Series(values, index=index, name=self._name, dtype=object)

    def _described_values(self):
        """This column's description as values counted: count, unique, top,
        freq. Of a categorical's values as frequent as each other, top is the
        first category, as pandas counts them in category order."""
        import pandas as pd

        counts = self.value_counts()
        if self._is_categorical() and len(counts):
            order = {value: j for j, value in enumerate(self.dtype.categories)}
            counts = counts.sort_index(key=lambda index: index.map(order))
            counts = counts.sort_values(ascending=False, kind="stable")
        count = int(counts.sum())
        index = ["count", "unique", "top", "freq"]
        if not len(counts):
            values = [count, 0, math.nan, math.nan]
            return pd.Series(values, index=index, name=self._name, dtype=object)
        # Of the dtype pandas infers: of numbers for a categorical of them.
        values = [count, len(counts), counts.index[0], counts.iloc[0]]
        return pd.Series(values, index=index, name=self._name)

    def _described_geometries(self):
        """This column of geometries' description, as GeoPandas' (a pandas
        one of Python objects): count, unique, top and freq, geometries alike
        if their WKB is. Of geometries as frequent as each other, top is the
        one of the smallest WKB."""
        import pandas as pd
        import shapely

        counts = self._geometry_counts()
        top = counts.sort(counts["n"].desc(), counts["x"].asc()).limit(1).to_pandas()
        sizes = _one_row(
            counts.agg(
                counts["n"].funcs.sum().alias("count"),
                counts._ctx.lit(1).funcs.count().alias("unique"),
            )
        )
        count = 0 if pd.isna(sizes["count"]) else int(sizes["count"])
        if len(top):
            top, freq = shapely.from_wkb(top["x"].iloc[0]), top["n"].iloc[0]
        else:
            top, freq = math.nan, math.nan
        index = ["count", "unique", "top", "freq"]
        values = [count, int(sizes["unique"]), top, freq]
        return pd.Series(values, index=index, name=self._name, dtype=object)

    def _geometry_counts(self, dropna=True):
        """A frame of this column of geometries' distinct WKB (`x`) and how
        many rows have each (`n`), a missing one among them unless `dropna`."""
        wkb = self._df.select(self._decoded().funcs.st_asbinary().alias("x"))
        if dropna:
            wkb = wkb.filter(wkb["x"].is_not_null())
        return wkb.group_by("x").agg(wkb._ctx.lit(1).funcs.count().alias("n"))

    @property
    def hasnans(self):
        """Whether a value is missing (NaN included); this computes it."""
        return self._df.filter(self._missing()).limit(1).count() > 0

    @property
    def is_unique(self):
        """Whether no two values are alike, as pandas tells (two missing values
        are alike); this computes it."""
        from sedonadb_geopandas._relational import _unique

        key, _ = self._key()
        return _unique(self._df.select(key.alias("x")), ["x"])

    def agg(self, func=None, *args, **kwargs):
        """This column reduced by the reduction named `func`, or by each of a
        list of names (as a pandas Series indexed by them), as pandas'
        `agg()`."""
        if isinstance(func, str):
            return self._by_name(func)(*args, **kwargs)
        if isinstance(func, (list, tuple)):
            import pandas as pd

            results = [self._by_name(name)(*args, **kwargs) for name in func]
            return pd.Series(results, index=list(func), name=self._name)
        raise NotImplementedError(
            f"agg() takes reductions by name, not {type(func).__name__}"
        )

    aggregate = agg

    def _by_name(self, name):
        if name not in _REDUCTIONS:
            raise AttributeError(
                f"'{name}' is not a valid function for '{type(self).__name__}' object"
            )
        return getattr(self, name)

    # -- materialization ---------------------------------------------------
    def to_pandas(self):
        """Execute and return this column as a pandas (or GeoPandas) Series."""
        return self._df.select(self._expr.alias(self._name)).to_pandas()[self._name]

    def __repr__(self):
        # Cheap: show the underlying expression rather than executing.
        return f"<{type(self).__name__} {self._expr!r} (lazy; call .to_pandas())>"

    # -- accessors ---------------------------------------------------------
    # Last in the class: a property named `str` hides the builtin from the
    # rest of the class body.
    @property
    def str(self):
        """String methods for a column of strings, as pandas' `Series.str`
        (an AttributeError for other columns, as in pandas)."""
        from sedonadb_geopandas._accessors import StringMethods

        return StringMethods(self)

    @property
    def dt(self):
        """Date and time properties for a column of timestamps or durations,
        as pandas' `Series.dt` (an AttributeError for other columns)."""
        from sedonadb_geopandas._accessors import datetime_properties

        return datetime_properties(self)


def _zero_normalized(df, expr):
    """`expr` (a column expression or a scalar), with -0.0 as 0.0 if it is
    floating.

    The engine orders floats totally, so -0.0 compares below 0.0, while
    pandas (IEEE) holds them equal; adding 0.0 turns -0.0 into 0.0. An
    encoded column is decoded first, since the encoding hides the float.
    """
    from sedonadb.expr import Literal

    if isinstance(expr, float):
        return expr + 0.0
    if isinstance(expr, pa.Scalar):
        if pa.types.is_floating(expr.type) and expr.is_valid:
            return pa.scalar(expr.as_py() + 0.0, type=expr.type)
        return expr
    if isinstance(expr, Literal):
        value = _literal_value(expr)
        if pa.types.is_floating(value.type):
            return Literal(_zero_normalized(df, value), expr._ctx)
        return expr
    if not isinstance(expr, Expr):
        return expr
    stored = pa.schema(df.select(expr.alias("x")).schema).field("x").type
    dtype = _logical_type(stored)
    if not pa.types.is_floating(dtype):
        return expr
    return (expr if dtype == stored else expr.cast(dtype)) + lit(0.0)


# The reductions `agg()` takes by name.
_REDUCTIONS = (
    "all",
    "any",
    "count",
    "kurt",
    "kurtosis",
    "max",
    "mean",
    "median",
    "min",
    "nunique",
    "sem",
    "skew",
    "std",
    "sum",
    "var",
)


def _shapes(columns, method, skipna):
    """The skewness or kurtosis (`method`) of each Series of `columns`, of one
    frame, as pandas computes them, in three scans.

    The first tells values that differ (min and max) from those that do not,
    whose skewness is undefined, without the rounding of a mean making them
    differ. The second is the mean of the values less the smallest, which is
    exact for nearby values; the third, their central moments about it. Sums
    of powers of the values, in one scan, would lose the moments to rounding
    for values far from 0, such as timestamps or projected coordinates.

    The values less the smallest are divided by their range, which the
    skewness and kurtosis do not depend on, so that neither their mean nor
    the powers of their deviations overflow or underflow for values of any
    magnitude; for a range past float64's (values near its largest either
    way), halves of the values are. Infinite values give NaN, as in pandas.
    """
    df = columns[0]._df
    values = [column._numeric(method).cast(pa.float64()) for column in columns]
    first = []
    for i, (column, value) in enumerate(zip(columns, values)):
        first += [
            value.funcs.count().alias(f"n{i}"),
            value.funcs.min().alias(f"lo{i}"),
            value.funcs.max().alias(f"hi{i}"),
            column._missing().cast(pa.int64()).funcs.sum().alias(f"x{i}"),
        ]
    bounds = _one_row(df.agg(*first))
    shifted = []
    for i, value in enumerate(values):
        lo = float(bounds[f"lo{i}"]) if bounds[f"n{i}"] else 0.0
        hi = float(bounds[f"hi{i}"]) if bounds[f"n{i}"] else 0.0
        # Halving is exact, and keeps the range of finite values finite.
        half = 1.0 if math.isfinite(hi - lo) else 0.5
        scale = hi * half - lo * half
        if not (math.isfinite(scale) and scale > 0):
            # Values all alike, whose result is NaN whatever this is, or
            # infinite, which make the moments NaN.
            scale = 1.0
        shifted.append((value * lit(half) - lit(lo * half)) / lit(scale))
    means = _one_row(
        df.agg(*[value.funcs.avg().alias(f"m{i}") for i, value in enumerate(shifted)])
    )
    second = []
    for i, value in enumerate(shifted):
        mean = means[f"m{i}"]
        deviation = value - lit(0.0 if mean != mean else float(mean))
        square = deviation * deviation
        second += [
            square.funcs.sum().alias(f"a{i}"),
            (square * deviation).funcs.sum().alias(f"b{i}"),
            (square * square).funcs.sum().alias(f"c{i}"),
        ]
    sums = _one_row(df.agg(*second))
    results = []
    for i in range(len(columns)):
        n = int(bounds[f"n{i}"])
        if (
            (not skipna and bounds[f"x{i}"])
            or n == 0
            or bounds[f"lo{i}"] == bounds[f"hi{i}"]
        ):
            results.append(math.nan)
            continue
        m2, m3, m4 = (float(sums[f"{k}{i}"]) for k in "abc")
        if abs(m3) < 1e-14:
            # Rounding error, as pandas 2 takes it (its `_zero_out_fperr()`), so
            # that values symmetric about their mean have a skewness of 0. Of
            # values scaled to a range of 1, the cut-off doesn't depend on their
            # scale, and m2 and m4 (at least 1/2 and 1/8) never fall below it.
            m3 = 0.0
        results.append(_shape(method, n, m2, m3, m4))
    return results


def _one_row(df):
    """The values of a frame of one row, by column name, each of its column's
    pandas type: a row of a pandas frame would share one."""
    table = df.to_pandas()
    return {name: table[name].iloc[0] for name in table.columns}


def _percentiles(percentiles):
    """The percentiles pandas' describe() reports for `percentiles`, and their
    labels ("25%"). pandas checks them and decides which (pandas 2 adds the
    median, pandas 3 does not), so its description of the values 0 and 1,
    whose percentiles are themselves, tells which."""
    import pandas as pd

    probe = pd.Series([0.0, 1.0]).describe(percentiles=percentiles)
    # Between min and max.
    labels = list(probe.index[4:-1])
    return [float(probe[label]) for label in labels], labels


def _descriptions(columns, percentiles):
    """pandas' description of each Series of `columns`, of one frame: the
    statistics of every column of numbers or times in one scan."""
    qs, labels = _percentiles(percentiles)
    results = [None] * len(columns)
    aggregates, measured = [], []
    for i, column in enumerate(columns):
        dtype = column._dtype()
        if column._is_categorical():
            # Counted, as pandas describes a categorical, of numbers too.
            results[i] = column._described_values()
        elif _kind(dtype) == "number" or (
            pa.types.is_timestamp(dtype) or pa.types.is_duration(dtype)
        ):
            measured.append(i)
            values = column._valued()
            # Times as counts of their unit; min and max in their own type.
            ticks = values if _kind(dtype) == "number" else values.cast(pa.int64())
            ticks = ticks.cast(pa.float64())
            aggregates += [
                ticks.funcs.count().alias(f"n{i}"),
                ticks.funcs.avg().alias(f"mean{i}"),
                ticks.funcs.stddev().alias(f"std{i}"),
                values.funcs.min().alias(f"min{i}"),
                values.funcs.max().alias(f"max{i}"),
                *_quantile_aggregates(ticks, qs, f"q{i}_"),
            ]
        elif _kind(dtype) in ("bool", "string") or pa.types.is_null(dtype):
            results[i] = column._described_values()
        elif isinstance(dtype, pa.ExtensionType):
            results[i] = column._described_geometries()
        else:
            raise NotImplementedError(f"describe() is not supported for {dtype}")
    if measured:
        row = _one_row(columns[0]._df.agg(*aggregates))
        for i in measured:
            quantiles = _interpolated(row, f"q{i}_", qs)
            results[i] = columns[i]._described_measures(row, i, quantiles, labels)
    return results


def _numpy_quantile(q):
    """`q` as numpy reads it from pandas, which passes it as a percentage."""
    return (q * 100.0) / 100.0


def _quantile_aggregates(values, qs, key):
    """Aggregates of the values on either side of each quantile in `qs` of
    `values` (float64, missing values null), as columns `{key}lo{j}` and
    `{key}hi{j}`, and of their number, as `{key}n`, for `_interpolated()`.

    The engine's percentile_cont() quantizes its interpolation weight to
    millionths (DataFusion 54), so the two values are taken from the sorted
    values, at the position numpy reads ((n - 1) * q), and interpolated as
    numpy interpolates them.
    """
    n = values.funcs.count()
    ordered = values.funcs.array_agg().funcs.array_compact().funcs.array_sort()
    aggregates = [n.alias(f"{key}n")]
    for j, q in enumerate(qs):
        position = (n - lit(1)).cast(pa.float64()) * lit(_numpy_quantile(q))
        below = position.funcs.floor().cast(pa.int64()) + lit(1)
        above = (below + lit(1)).funcs.least(n)
        aggregates += [
            ordered.funcs.array_element(below).alias(f"{key}lo{j}"),
            ordered.funcs.array_element(above).alias(f"{key}hi{j}"),
        ]
    return aggregates


def _interpolated(row, key, qs):
    """The quantiles `qs` from the values `_quantile_aggregates()` put in
    `row`, interpolated linearly, operation for operation as numpy does."""
    n = row[f"{key}n"]
    results = []
    for j, q in enumerate(qs):
        if not n:
            results.append(math.nan)
            continue
        position = (int(n) - 1) * _numpy_quantile(q)
        t = position - math.floor(position)
        a, b = float(row[f"{key}lo{j}"]), float(row[f"{key}hi{j}"])
        difference = b - a
        results.append(b - difference * (1 - t) if t >= 0.5 else a + difference * t)
    return results


def _shape(method, n, m2, m3, m4):
    """pandas' skewness or kurtosis of `n` values from their central moments'
    sums `m2`, `m3` and `m4`."""
    if method == "skew":
        if n < 3:
            return math.nan
        return n * (n - 1) ** 0.5 / (n - 2) * (m3 / m2**1.5)
    if n < 4:
        return math.nan
    adjustment = 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return n * (n + 1) * (n - 1) * m4 / ((n - 2) * (n - 3) * m2**2) - adjustment


def _buffer_style(style, names, argument):
    """A buffer style as a GEOS parameter name.

    Accepts the name, Shapely's `BufferCapStyle`/`BufferJoinStyle` enum
    member, or its integer code (1, 2, 3 in the order of `names`), as
    GeoPandas does.
    """
    value = getattr(style, "value", style)
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        if 1 <= value <= len(names):
            return names[value - 1]
    elif value in names:
        return value
    raise ValueError(f"{argument} must be one of {list(names)}, got {style!r}")


def _kind(arrow_type):
    """ "number", "bool", "string", or "other", for comparing kinds."""
    if pa.types.is_boolean(arrow_type):
        return "bool"
    if (
        pa.types.is_integer(arrow_type)
        or pa.types.is_floating(arrow_type)
        or pa.types.is_decimal(arrow_type)
    ):
        return "number"
    if (
        pa.types.is_string(arrow_type)
        or pa.types.is_large_string(arrow_type)
        or pa.types.is_string_view(arrow_type)
    ):
        return "string"
    return "other"


def _is_temporal(arrow_type):
    return (
        pa.types.is_timestamp(arrow_type)
        or pa.types.is_date(arrow_type)
        or pa.types.is_duration(arrow_type)
        or pa.types.is_time(arrow_type)
    )


def _beyond_int64(value):
    """Whether `value` is a plain integer no int64 holds."""
    return isinstance(value, int) and not -(2**63) <= value < 2**63


def _pandas_dtypes(df):
    """The pandas dtype `df.to_pandas()` gives each column, as a pandas
    Series: from a query of no rows, except a categorical column's, whose
    categories are those of its values (unused ones too), so that column is
    computed."""
    import pandas as pd

    dtypes = df.limit(0).to_pandas().dtypes
    categorical = [
        name for name, dtype in dtypes.items() if isinstance(dtype, pd.CategoricalDtype)
    ]
    if categorical:
        computed = df.select(*categorical).to_pandas().dtypes
        dtypes = dtypes.copy()
        for name in categorical:
            dtypes[name] = computed[name]
    return dtypes


def _comparable(dtype, values):
    """The `values` an `isin` on a column of `dtype` can match, in its terms.

    pandas matches by value without coercing across kinds: a number never
    equals a string, while True equals 1 and 1 equals 1.0. SQL would coerce a
    string to a number (or fail to), and refuses to compare a boolean with a
    number, so values of another kind are dropped and booleans and numbers
    are converted to the column's kind. Other column types take every value.
    """
    column = _kind(dtype)
    if column == "other":
        return values
    comparable = []
    for value in values:
        plain = value
        if isinstance(value, pa.Scalar):
            kind, plain = _kind(value.type), value.as_py()
        elif isinstance(value, bool):
            kind = "bool"
        elif isinstance(value, numbers.Number):
            kind = "number"
        elif isinstance(value, str):
            kind = "string"
        else:
            kind = "other"
        if kind == column:
            # A typed scalar is kept as given: unwrapping a large unsigned
            # value would leave an integer no literal can hold. A plain one
            # beyond int64 is typed as the column, and dropped if it cannot be
            # exactly: then it matches nothing (pandas compares exactly, so
            # 2**64 + 1 does not match the float 2**64).
            if isinstance(value, int) and not -(2**63) <= value < 2**63:
                try:
                    if pa.types.is_floating(dtype):
                        if float(value) != value:
                            continue
                        value = float(value)
                    else:
                        value = pa.scalar(value, type=dtype)
                except (pa.ArrowException, OverflowError):
                    continue
            comparable.append(value)
        elif column == "number" and kind == "bool":
            comparable.append(int(plain))
        elif column == "bool" and kind == "number" and plain in (0, 1):
            comparable.append(bool(plain))
    return comparable


def _pandas_missing(dtype, nan=False):
    """A one-element pandas Series holding this type's missing value (or NaN),
    converted as `to_pandas()` converts it, or None without pandas.

    Which missing marker matches a missing value, and whether that value is
    truthy, depends on its pandas dtype: a float column holds NaN, a string
    column None in pandas 2 and NaN in pandas 3, a dictionary column a
    categorical's NaN. Asking the installed pandas keeps the answers in step
    with what `to_pandas()` returns. Geometry (an extension type here) is a
    missing GeoSeries element, so GeoPandas answers for it.
    """
    if isinstance(dtype, pa.ExtensionType):
        if nan:
            return None
        try:
            import geopandas
        except ImportError:
            return None
        return geopandas.GeoSeries([None])
    try:
        import pandas  # noqa: F401
    except ImportError:
        return None
    try:
        return pa.array([float("nan") if nan else None], type=dtype).to_pandas()
    except (pa.ArrowException, TypeError, ValueError):
        return None


def _is_null_marker(marker):
    """Whether Arrow reads `marker` as a null: None, NumPy's NaT, or a null
    Arrow scalar."""
    import numpy as np

    if marker is None:
        return True
    if isinstance(marker, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(marker))
    return isinstance(marker, pa.Scalar) and not marker.is_valid


def _is_nan_marker(marker):
    """A floating-point NaN, NumPy's included (np.float32 is not a float)."""
    if isinstance(marker, pa.Scalar):
        marker = marker.as_py() if marker.is_valid else None
    return isinstance(marker, numbers.Real) and marker != marker


def _missing_members(stored, dtype, values):
    """Whether a null, and a NaN, of a column are members of `values`.

    pandas (GeoPandas, for geometry) decides when it is installed, given the
    whole list as passed to `isin`: `stored` is the column's type as stored,
    `dtype` without encodings. Without it, Arrow's reading applies: a null
    is matched by what Arrow reads as a null, and a NaN by a NaN.
    """
    floating = pa.types.is_floating(dtype)
    answers = []
    for nan in (False, True):
        if nan and not floating:
            answers.append(False)
            continue
        series = _pandas_missing(stored, nan)
        if series is not None:
            answers.append(bool(series.isin(values).iloc[0]))
        elif nan:
            answers.append(any(_is_nan_marker(value) for value in values))
        else:
            answers.append(any(_is_null_marker(value) for value in values))
    return tuple(answers)


def _truthiness(expr, dtype):
    """`expr` as a boolean the way Python's `bool()` reads it, or None if this
    type has no truthiness here (the engine's cast then applies).
    """
    kind = _kind(dtype)
    if kind == "bool":
        truth = expr
    elif kind == "number":
        # Adding 0.0 makes -0.0 0.0, which the engine's float ordering tells
        # apart from it: -0.0 is false.
        if pa.types.is_floating(dtype):
            expr = expr + lit(0.0)
        truth = expr != lit(0)
    elif kind == "string":
        truth = expr != lit("")
    else:
        return None
    # A missing value is as truthy as pandas reads it; without pandas, as
    # Python reads None.
    missing = _pandas_missing(dtype)
    return truth.funcs.coalesce(
        lit(bool(missing is not None and missing.astype(bool).iloc[0]))
    )


def _is_object_dtype(dtype):
    import numpy as np

    try:
        return np.dtype(dtype) == np.dtype(object)
    except TypeError:
        return False


def _arrow_type(dtype):
    """The Arrow type for a pandas-style `astype` target."""
    if isinstance(dtype, pa.DataType):
        return dtype
    if dtype in (str, "str", "string"):
        return pa.string()
    import numpy as np

    try:
        return pa.from_numpy_dtype(np.dtype(dtype))
    except (TypeError, pa.ArrowNotImplementedError) as err:
        raise TypeError(f"astype() does not support dtype {dtype!r}") from err


def _fail_where(condition, message):
    """An int64 expression that is 0 where `condition` is not true and raises
    `message` where it is.

    A lazy expression has no way to raise for a particular row except by
    failing to evaluate there, so the failure is a cast: rows that pass cast
    the string "0", and failing rows cast `message`, which fails with that
    message in the error. Adding the result leaves passing values unchanged.
    """
    passing = (~condition).funcs.coalesce(lit(True))
    flag = passing.funcs.nullif(lit(True)).cast(pa.string())
    text = flag.funcs.replace(lit("false"), lit(message))
    return text.funcs.coalesce(lit("0")).cast(pa.int64())


def _same(value):
    return value


def _any_value(values):
    """One of the collected `values` that is not missing."""
    return values.funcs.array_any_value()


def _choose(keep, chosen, other):
    """`chosen` where `keep` (never null) is true, and `other` elsewhere.

    The engine has no CASE expression here, so the two are put in a list and
    the one wanted is taken from it by position (1 for `chosen`, 2 for
    `other`), which keeps either exactly as it is, whatever its type. `other`
    has to be typed (a null included) for the list to unify.
    """
    position = keep.cast(pa.int64()) * lit(-1) + lit(2)
    return chosen.funcs.make_array(other).funcs.array_element(position)


_TIME_UNITS = ["s", "ms", "us", "ns"]


def _common_type(dtype, other):
    """The type to give both sides of a selection where the engine's own
    unification would lose something, or None where it would not.

    Two timestamps or two durations take the finer of their units (and this
    column's time zone): the engine takes the coarser unit of two timestamps,
    truncating, and turns two durations into an interval. A column of the
    null type takes the other's type, and a null of the null type this
    column's.
    """
    if pa.types.is_null(dtype):
        return other
    if pa.types.is_null(other):
        return dtype
    for test, build in (
        (pa.types.is_timestamp, lambda unit: pa.timestamp(unit, dtype.tz)),
        (pa.types.is_duration, pa.duration),
    ):
        if test(dtype) and test(other):
            return build(max(dtype.unit, other.unit, key=_TIME_UNITS.index))
    return None


def _fits(value, dtype):
    """Whether `value`, if a literal, converts to `dtype` exactly."""
    from sedonadb.expr import Literal

    if not isinstance(value, Literal):
        return False
    try:
        # A safe cast refuses to lose anything (a finer unit's remainder).
        _literal_value(value).cast(dtype)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
        return False
    return True


def _cast(value, dtype):
    """An expression or literal, cast to `dtype`."""
    from sedonadb.expr import Literal

    if isinstance(value, Literal):
        return lit(_literal_value(value).cast(dtype))
    return value.cast(dtype)


def _half_even(value, dtype):
    """`value` (of floating `dtype`) rounded to an integer, half to even, as
    NumPy's `rint`.

    The engine's round() sends halves away from zero. The magnitude is
    rounded (up above a half, and at a half when its floor is odd), then the
    sign restored, which also keeps a negative value that rounds to zero at
    -0.0, as NumPy does. NaN and infinities pass through.
    """

    def number(v):
        return lit(pa.scalar(v, dtype))

    magnitude = value.funcs.abs()
    floor = magnitude.funcs.floor()
    fraction = magnitude - floor
    odd = (floor / number(2.0)).funcs.floor() * number(2.0) != floor
    up = (fraction > number(0.5)) | ((fraction == number(0.5)) & odd)
    rounded = floor + up.cast(dtype)
    # The sign bit, -0.0's too, which compares equal to 0.0 in DataFusion 55
    # (earlier versions order it below). atan2(±0.0, -1.0) is ±pi, and atan2
    # with -1.0 is never zero, so its sign compares the same in either.
    negative = value.funcs.atan2(number(-1.0)) < number(0.0)
    return rounded * (number(1.0) - number(2.0) * negative.cast(dtype))


def _absent(value):
    """Whether `value` is a missing scalar: None, NaN, pandas.NA, or a literal
    holding one."""
    from sedonadb.expr import Literal
    from sedonadb_geopandas._frame import _is_missing

    if isinstance(value, Series):
        return False
    if isinstance(value, Literal):
        value = _literal_value(value)
    return is_scalar(value) and _is_missing(normalize_scalar(value))


def _plain(value):
    """A scalar operand as a plain Python value, for comparing two bounds."""
    from sedonadb.expr import Literal

    if isinstance(value, Literal):
        value = _literal_value(value)
    value = normalize_scalar(value)
    return value.as_py() if isinstance(value, pa.Scalar) else value


def _value_kind(dtype):
    """The kind of value an Arrow type holds, for telling which values a
    column can take: number, bool, string, a temporal kind, or the type."""
    kind = _kind(dtype)
    if kind != "other":
        return kind
    if pa.types.is_timestamp(dtype):
        # Time zone-aware and naive times don't mix, as in pandas.
        return "timestamp" if dtype.tz is None else "timestamp with a time zone"
    for name, test in (("date", pa.types.is_date), ("duration", pa.types.is_duration)):
        if test(dtype):
            return name
    return str(dtype)


def _same_crs(current, crs):
    """Whether an existing CRS and a requested one denote the same CRS."""
    import pyproj

    if crs is None:
        return False
    try:
        return pyproj.CRS.from_user_input(
            current.to_json()
        ) == pyproj.CRS.from_user_input(crs)
    except pyproj.exceptions.CRSError:
        return False


def _normalize_crs(crs):
    """`crs` as PROJJSON, a form the engine keeps as given.

    Stamping a user string directly lets the engine canonicalize it
    ("EPSG:4326" becomes OGC:CRS84) and rejects forms GeoPandas accepts, such
    as the integer 4326. Parsing through pyproj accepts every form GeoPandas
    does and rejects invalid input up front.
    """
    import pyproj

    try:
        return pyproj.CRS.from_user_input(crs).to_json()
    except pyproj.exceptions.CRSError as err:
        raise ValueError(f"Invalid CRS {crs!r}: {err}") from err


def _number(value, method, name):
    """`value` as a float, for a parameter GeoPandas takes as one number."""
    number = _numeric_value(value)
    if not isinstance(number, numbers.Real) or isinstance(number, bool):
        raise TypeError(
            f"{method}() {name} must be a number, got {type(value).__name__}"
        )
    return float(number)


def _frame_of(method, *values):
    """The frame of the Series among `values` (a ValueError if they come
    from different frames), for a constructor that builds a column there."""
    series = [value for value in values if isinstance(value, Series)]
    if not series:
        raise TypeError(
            f"{method}() needs a Series of a frame to build the column in: "
            f"load the data as a frame first (from_geopandas, read_file, ...)"
        )
    df = series[0]._df
    for value in series[1:]:
        _operand(df, value)
    return df


def _coordinate(df, value, method, name):
    """A coordinate for a constructor, as a float64 expression: a numeric
    Series of `df` (or one of only missing values, of Arrow's null type, as an
    all-None column loads), or a number."""
    if isinstance(value, Series):
        expr = _operand(df, value)
        dtype = value._dtype()
        if _kind(dtype) != "number" and not pa.types.is_null(dtype):
            raise TypeError(
                f"{method}() {name} must be a numeric Series or a number, got a "
                f"Series of {dtype}"
            )
        return expr.cast(pa.float64())
    return df._ctx.lit(pa.scalar(_number(value, method, name), pa.float64()))


def _encoded_input(data, method, index, on_invalid):
    """The frame and expression of `data`, a Series of WKT or WKB, after
    checking a constructor's arguments. Any dictionary or run-end encoding is
    cast away, as the engine's parsers take only the plain types."""
    if index is not None:
        raise NotImplementedError(f"{method}() cannot take an index: there is no index")
    if on_invalid != "raise":
        raise NotImplementedError(
            f"{method}() supports on_invalid='raise' only, got {on_invalid!r}"
        )
    if not isinstance(data, Series):
        raise TypeError(
            f"{method}() data must be a Series of a frame, got "
            f"{type(data).__name__}: load the data as a frame first "
            f"(from_geopandas, read_file, ...)"
        )
    return data._df, data._decoded()


def _labeled(df, geometry, crs):
    """A constructed geometry column of `df`, named "geometry", labeled
    with `crs` if given."""
    series = GeoSeries(df, geometry, "geometry")
    return series if crs is None else series.set_crs(crs)


def _snapped(value):
    """A sine, cosine, or tangent as Shapely's affine transformations use
    it: 0 where it is within rounding of 0 (so a quarter turn is exact)."""
    return 0.0 if abs(value) < 2.5e-16 else value


def _empty(geometry):
    """Whether a geometry expression is empty as GeoPandas (GEOS) defines
    it: it has no coordinates. The engine's `ST_IsEmpty` calls a collection
    of empty parts (`MULTIPOINT (EMPTY)`) non-empty."""
    return geometry.geo.n_points() == lit(0)


class _CoordinateIndexer:
    """The `cx` indexer: `cx[xmin:xmax, ymin:ymax]` gives `select(key)`."""

    def __init__(self, select):
        self._select = select

    def __getitem__(self, key):
        return self._select(key)


def _check_align(align):
    """GeoPandas' `align` argument.

    There is no index to align on: operands are always columns of the same
    frame, matched row by row, which is what GeoPandas does with
    `align=False`. Asking for index alignment is an error rather than being
    silently ignored.
    """
    if align:
        raise ValueError(
            "align=True is not supported: there is no index; columns of the "
            "same frame are always matched row by row"
        )


class GeoSeries(Series):
    """A geometry column, in the shape of a `geopandas.GeoSeries`.

    **EXPERIMENTAL.** Element-wise geometry operations (`buffer`, `centroid`, …)
    return a new `GeoSeries`; measures (`area`, `length`) return a numeric
    `Series`. Each delegates to the corresponding `ST_*` function via SedonaDB's
    `.geo` accessor.
    """

    def _geo(self, expr):
        """A geometry result, keeping this column's name."""
        return GeoSeries(self._df, expr, self._name)

    def _is_geography(self):
        """Whether this column holds geography (spherical edges)."""
        schema = self._df.select(self._expr.alias("x")).schema
        edge_type = getattr(schema.field("x").type, "edge_type", "")
        return "SPHERICAL" in str(edge_type).upper()

    def _flag(self, expr, name):
        """A boolean property: GeoPandas answers False for a missing geometry."""
        from sedonadb.expr import lit

        return Series(self._df, expr.funcs.coalesce(lit(False)), name)

    def _parameter(self, value, method, name, valid=None, nan=True):
        """A numeric parameter of a geometry method, as a float64 expression.

        One number, or a numeric `Series` of this frame applied row by row, as
        GeoPandas takes an array. A NaN gives a missing result, as Shapely
        mostly does; with `nan=False` it is refused instead, when the method
        is called or, for a row, when the result is computed. `valid`, a test
        on one number and what it requires, refuses a number outside the
        parameter's range when the method is called; a row outside it fails
        in the engine when the result is computed.
        """
        value = self._parameter_value(value, method, name, valid, nan)
        if isinstance(value, Expr):
            return value
        return lit(pa.scalar(value, pa.float64()))

    def _parameter_value(self, value, method, name, valid=None, nan=True):
        """As `_parameter`, but one number stays a float (None for a NaN),
        for arithmetic that a literal does not take."""
        message = f"{method}() {name} must not be NaN"
        if isinstance(value, Series):
            expr = _operand(self._df, value)
            if _kind(value._dtype()) != "number":
                raise TypeError(
                    f"{method}() {name} must be a number or a numeric Series of "
                    f"this frame, got a Series of {value._dtype()}"
                )
            expr = expr.cast(pa.float64())
            if nan:
                return expr.funcs.nanvl(lit(pa.scalar(None, pa.float64())))
            return expr + _fail_where(expr.funcs.isnan(), message)
        # Validated like any other operand (arrays are rejected), then
        # resolved to a plain number, so NumPy, Arrow, and lit() scalars are
        # accepted like floats.
        _operand(self._df, value)
        number = _numeric_value(value)
        if not isinstance(number, numbers.Real) or isinstance(number, bool):
            raise TypeError(
                f"{method}() {name} must be a number or a numeric Series of this "
                f"frame, got {type(value).__name__}"
            )
        if math.isnan(number):
            if not nan:
                raise ValueError(message)
            return None
        if valid is not None and not valid[0](number):
            raise ValueError(f"{method}() {name} must be {valid[1]}, got {value!r}")
        return float(number)

    # -- properties --------------------------------------------------------

    @property
    def geom_type(self):
        """The geometry type of each element (`"Point"`, `"Polygon"`, ...).

        `ST_GeometryType` without its `ST_` prefix, so the names match
        GeoPandas. A missing geometry gives a missing type. A `LinearRing`
        reads as `"LineString"`, as it does in GeoPandas after a WKB round
        trip, since WKB has no ring type.
        """
        from sedonadb.expr import lit

        expr = self._expr.geo.geometry_type().funcs.replace(lit("ST_"), lit(""))
        return Series(self._df, expr, "geom_type")

    @property
    def is_valid(self):
        """Whether each geometry is valid (`ST_IsValid`); False if missing."""
        return self._flag(self._expr.geo.is_valid(), "is_valid")

    @property
    def is_empty(self):
        """Whether each geometry is empty; False if missing.

        As in GeoPandas (GEOS), a geometry is empty when it has no
        coordinates, so a collection of empty parts (`MULTILINESTRING
        (EMPTY)`) is empty too, where the engine's `ST_IsEmpty` says it is
        not.
        """
        return self._flag(_empty(self._expr), "is_empty")

    @property
    def is_simple(self):
        """Whether each geometry is simple (`ST_IsSimple`); False if missing.

        Unlike GeoPandas, a geometry collection whose parts are simple is
        simple here; GEOS leaves simplicity undefined for collections and
        GeoPandas reports False.
        """
        return self._flag(self._expr.geo.is_simple(), "is_simple")

    @property
    def has_z(self):
        """Whether each geometry has Z coordinates (`ST_HasZ`); False if missing.

        As in GeoPandas, a collection has Z when any of its members does,
        empty or not.
        """
        return self._flag(self._expr.geo.has_z(), "has_z")

    @property
    def has_m(self):
        """Whether each geometry has M values (`ST_HasM`); False if missing.

        As in GeoPandas, a collection has M when any of its members does,
        empty or not.
        """
        return self._flag(self._expr.geo.has_m(), "has_m")

    def _is_line(self):
        """Whether each geometry is a single line (a ring reads as one)."""
        return self._expr.geo.geometry_type() == lit("ST_LineString")

    @property
    def is_closed(self):
        """Whether each line's ends meet (`ST_IsClosed`); False if missing.

        As in GeoPandas, only a `LineString` or `MultiLineString` can be
        closed, and only if none of its lines is empty: the engine calls every
        point and polygon closed, as PostGIS does, and passes over an empty
        line in a `MultiLineString`; those answers are replaced with False
        here.
        """
        geo = self._expr.geo
        multi = geo.geometry_type() == lit("ST_MultiLineString")
        linear = self._is_line() | multi
        # An empty line: a line with no coordinates, or a line of a
        # multi-line that a planar simplification without tolerance drops.
        # That drops nothing else, as every line keeps its two end points,
        # however degenerate; a geography's spherical simplification can drop
        # a degenerate line (one that doubles back, or has no length), so a
        # geography's lines are simplified as planar ones.
        planar = geo.to_geometry().geo if self._is_geography() else geo
        dropped = planar.simplify(0.0).geo.num_geometries() < geo.num_geometries()
        empty_line = _empty(self._expr) | (multi & dropped)
        closed = geo.is_closed() & linear & ~empty_line
        return self._flag(closed, "is_closed")

    @property
    def is_ring(self):
        """Whether each geometry is a closed, simple line; False if missing.

        GEOS' definition, which GeoPandas follows: a `LineString` (or ring)
        that is closed (`ST_IsClosed`) and simple (`ST_IsSimple`). Any other
        geometry, a `MultiLineString` included, is not a ring; the engine's
        `ST_IsRing` would raise for those rather than answer False.
        """
        expr = self._is_line() & self._expr.geo.is_closed() & self._expr.geo.is_simple()
        return self._flag(expr, "is_ring")

    @property
    def x(self):
        """The X coordinate of each point (`ST_X`); NaN for empty or missing.

        As in GeoPandas this is defined for points only, but the frame is
        lazy, so a non-point raises when the result is computed rather than
        when the property is read.
        """
        return Series(self._df, self._expr.geo.x(), "x")

    @property
    def y(self):
        """The Y coordinate of each point (`ST_Y`); see `x`."""
        return Series(self._df, self._expr.geo.y(), "y")

    @property
    def z(self):
        """The Z coordinate of each point (`ST_Z`); see `x`."""
        return Series(self._df, self._expr.geo.z(), "z")

    @property
    def m(self):
        """The M coordinate of each point (`ST_M`); see `x`."""
        return Series(self._df, self._expr.geo.m(), "m")

    @property
    def bounds(self):
        """The bounds of each geometry, as a frame of minx, miny, maxx, maxy.

        Lazy like everything else here (a `GeoDataFrame` without a geometry
        column); empty or missing geometries give missing bounds.
        """
        from sedonadb_geopandas._frame import GeoDataFrame

        expr = self._expr.geo
        frame = self._df.select(
            expr.x_min().alias("minx"),
            expr.y_min().alias("miny"),
            expr.x_max().alias("maxx"),
            expr.y_max().alias("maxy"),
        )
        return GeoDataFrame(frame, geometry=None)

    @property
    def geometry(self):
        """This series, as a GeoPandas `GeoSeries.geometry` is."""
        return self

    @property
    def type(self):
        """The geometry type of each element: `geom_type`, as in GeoPandas."""
        return self.geom_type

    @property
    def unary_union(self):
        """`union_all()`, under the name GeoPandas has deprecated, with its
        warning."""
        warnings.warn(
            "The 'unary_union' attribute is deprecated, use the 'union_all()' "
            "method instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.union_all()

    def to_json(self, show_bbox=True, drop_id=False, to_wgs84=False, **kwargs):
        """This column as GeoJSON text, as `GeoSeries.to_json` writes it:
        computed, then written by GeoPandas; see `GeoDataFrame.to_json`."""
        return self.to_geopandas().to_json(
            show_bbox=show_bbox, drop_id=drop_id, to_wgs84=to_wgs84, **kwargs
        )

    def plot(self, *args, **kwargs):
        """A plot of this column, as `GeoSeries.plot` draws it: computed,
        then drawn by GeoPandas."""
        return self.to_geopandas().plot(*args, **kwargs)

    def explore(self, *args, **kwargs):
        """An interactive map of this column, as `GeoSeries.explore` draws
        it: computed, then drawn by GeoPandas (which needs folium, matplotlib
        and mapclassify)."""
        return self.to_geopandas().explore(*args, **kwargs)

    def estimate_utm_crs(self, datum_name="WGS 84"):
        """The UTM CRS of the zone at the center of these geometries' bounds,
        as GeoPandas estimates it: a `pyproj.CRS`.

        The bounds are computed (an aggregate, empty and missing geometries
        left out) and transformed to longitude and latitude (EPSG:4326),
        across the antimeridian where they cross it. GeoPandas transforms
        them only from a projected CRS, taking a geographic CRS's coordinates
        as degrees east of Greenwich, which gives the wrong zone for one in
        other units or with another prime meridian (NTF (Paris), in grads).
        """
        import numpy as np
        import pyproj
        from pyproj.aoi import AreaOfInterest
        from pyproj.database import query_utm_crs_info

        if self.crs is None:
            raise RuntimeError("crs must be set to estimate UTM CRS.")
        crs = pyproj.CRS.from_user_input(self.crs.to_json())
        transformer = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        minx, miny, maxx, maxy = transformer.transform_bounds(*self.total_bounds)
        y_center = np.mean([miny, maxy])
        if minx > maxx:
            # Across the antimeridian: the center of [minx, maxx + 360], back
            # in [-180, 180).
            x_center = (np.mean([minx, maxx + 360]) + 180) % 360 - 180
        else:
            x_center = np.mean([minx, maxx])
        zones = query_utm_crs_info(
            datum_name=datum_name,
            area_of_interest=AreaOfInterest(
                west_lon_degree=x_center,
                south_lat_degree=y_center,
                east_lon_degree=x_center,
                north_lat_degree=y_center,
            ),
        )
        if not zones:
            raise RuntimeError("Unable to determine UTM CRS")
        return pyproj.CRS.from_epsg(zones[0].code)

    @property
    def total_bounds(self):
        """The bounds of all geometries together, as `[minx, miny, maxx, maxy]`.

        Computes the result (an aggregate), unlike the lazy properties.
        Empty and missing geometries are ignored; all NaN if nothing is left.
        """
        import numpy as np

        bounds = self.bounds._df
        row = bounds.agg(
            bounds["minx"].funcs.min().alias("minx"),
            bounds["miny"].funcs.min().alias("miny"),
            bounds["maxx"].funcs.max().alias("maxx"),
            bounds["maxy"].funcs.max().alias("maxy"),
        ).to_pandas()
        return np.array(
            [row[c].iloc[0] for c in ("minx", "miny", "maxx", "maxy")], dtype=float
        )

    def get_coordinates(
        self, include_z=False, ignore_index=False, index_parts=False, *, include_m=False
    ):
        """The coordinates of every vertex, as a frame of x and y (and z or m,
        with `include_z` or `include_m`), as in GeoPandas.

        One row per vertex, in order, a ring's closing vertex included; a
        missing Z or M is NaN, and empty or missing geometries have none.
        Lazy, as for `bounds`, but the result has a different number of rows,
        so it belongs to a new frame (as for `explode()`). `ignore_index` is
        accepted for compatibility; `index_parts=True` is not supported,
        since there is no index.
        """
        from sedonadb_geopandas._frame import GeoDataFrame, _explode_parts

        if index_parts:
            raise NotImplementedError(
                "get_coordinates() cannot number parts with index_parts=True: "
                "there is no index"
            )
        # ST_Points gives every vertex as a multipoint, exploded to one point
        # per row.
        vertices = _explode_parts(
            self._df.select(self._expr.geo.points().alias("vertex")), "vertex"
        )
        point = vertices["vertex"].geo
        columns = [point.x().alias("x"), point.y().alias("y")]
        if include_z:
            columns.append(point.z().alias("z"))
        if include_m:
            columns.append(point.m().alias("m"))
        return GeoDataFrame(vertices.select(*columns), geometry=None)

    def clip(self, mask, keep_geom_type=False, sort=False):
        """The geometries that intersect `mask`, clipped to it, as
        `GeoSeries.clip` (`geopandas.clip`) clips them, rather than pandas'
        clipping of values to a range. The result belongs to a new frame of
        this column alone; see `GeoDataFrame.clip`."""
        from sedonadb_geopandas._clip import clip

        return clip(self, mask, keep_geom_type, sort)

    @property
    def cx(self):
        """Coordinate indexer: `cx[xmin:xmax, ymin:ymax]` keeps the geometries
        that intersect that box, as in GeoPandas (see `_in_box`).

        Keeping some rows makes a new frame, as for `dropna()`.
        """
        return _CoordinateIndexer(
            lambda key: GeoSeries(
                self._df.filter(self._in_box(key)), self._expr, self._name
            )
        )

    def _in_box(self, key):
        """Whether each geometry intersects the box `key` selects in `cx`.

        The box is one in coordinates, as in GeoPandas, so a geography is
        tested as planar geometry: a spherical box's edges would bow away
        from its corners. A number is a range of that one value, and a step
        is ignored with a warning, as in GeoPandas.

        An open side is unbounded: it is closed at each geometry's own bound,
        and a geometry wholly past the other side is left out explicitly, as
        the box would otherwise turn around to reach it. GeoPandas closes an
        open side at the bounds of all the geometries, which would need them
        computed (and which reaches back to the geometries at the edge for a
        range starting past it).
        """
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("cx takes an x and a y range: cx[xmin:xmax, ymin:ymax]")
        ctx = self._df._ctx
        geometry, crs = self._expr, self.crs
        if self._is_geography():
            geometry, crs = geometry.geo.as_binary().funcs.st_geomfromwkb(), None

        def bound(value):
            return None if value is None else ctx.lit(_number(value, "cx", "bounds"))

        sides, within = [], []
        for bounds, low, high in (
            (key[0], geometry.geo.x_min(), geometry.geo.x_max()),
            (key[1], geometry.geo.y_min(), geometry.geo.y_max()),
        ):
            if not isinstance(bounds, slice):
                bounds = slice(bounds, bounds)
            if bounds.step is not None:
                warnings.warn("Ignoring step - full interval is used.", stacklevel=4)
            start, stop = bound(bounds.start), bound(bounds.stop)
            sides += [low if start is None else start, high if stop is None else stop]
            if stop is None and start is not None:
                within.append(high >= start)
            if start is None and stop is not None:
                within.append(low <= stop)
        xmin, xmax, ymin, ymax = sides
        box = _with_crs(xmin.funcs.st_makeenvelope(ymin, xmax, ymax), False, crs, ctx)
        result = geometry.geo.intersects(box)
        for condition in within:
            result = result & condition
        return result

    # -- measures ---------------------------------------------------------

    def is_valid_reason(self):
        """Why each geometry is invalid, or `"Valid Geometry"` (`ST_IsValidReason`).

        GEOS' wording, as in GeoPandas; missing for a missing geometry.
        """
        return Series(self._df, self._expr.geo.is_valid_reason(), "is_valid_reason")

    def _count(self, expr, name):
        """A count as GeoPandas gives it: 32-bit, and 0 for a missing geometry."""
        int32 = pa.int32()
        count = expr.cast(int32).funcs.coalesce(lit(pa.scalar(0, int32)))
        return Series(self._df, count, name)

    def count_coordinates(self):
        """The number of coordinates in each geometry (`ST_NPoints`)."""
        return self._count(self._expr.geo.n_points(), "count_coordinates")

    def count_geometries(self):
        """The number of parts of each geometry (`ST_NumGeometries`).

        As in GeoPandas, a single-part geometry is one part even when empty
        (the engine counts none), and a multi-part geometry or collection
        counts its parts.
        """
        int32 = pa.int32()
        parts = self._expr.geo.num_geometries().cast(int32)
        # A missing geometry takes the engine's count, missing, and so 0.
        collection = self._expr.geo.is_collection().funcs.coalesce(lit(True))
        count = _choose(collection, parts, lit(pa.scalar(1, int32)))
        return self._count(count, "count_geometries")

    def count_interior_rings(self):
        """The number of holes in each polygon (`ST_NumInteriorRings`).

        0 for any other geometry, a `MultiPolygon` included, as in GeoPandas.
        """
        return self._count(self._expr.geo.num_interior_rings(), "count_interior_rings")

    def minimum_clearance(self):
        """The minimum clearance of each geometry (`ST_MinimumClearance`).

        The smallest distance a vertex could move to make the geometry
        invalid; infinite where no move can (a single point, say), as in
        GeoPandas.
        """
        return Series(self._df, self._expr.geo.minimum_clearance(), "minimum_clearance")

    def minimum_clearance_line(self):
        """The line along which each geometry's minimum clearance is measured
        (`ST_MinimumClearanceLine`); empty where the clearance is infinite."""
        return self._geo(self._expr.geo.minimum_clearance_line())

    # -- constructive methods ---------------------------------------------

    def buffer(
        self,
        distance,
        resolution=16,
        cap_style="round",
        join_style="round",
        mitre_limit=5.0,
        single_sided=False,
    ):
        """Buffer each geometry by `distance` (`ST_Buffer`), as in GeoPandas.

        The style arguments and their defaults are GeoPandas', passed to the
        engine as GEOS buffer parameters; styles may be given as names,
        Shapely's `BufferCapStyle`/`BufferJoinStyle` enums, or their integer
        codes, as in GeoPandas. The resolution matters even at its default:
        without it the engine approximates a quarter circle with 8 segments
        rather than GeoPandas' 16.
        """
        from sedonadb.expr import lit

        cap = _buffer_style(cap_style, ("round", "flat", "square"), "cap_style")
        join = _buffer_style(join_style, ("round", "mitre", "bevel"), "join_style")
        params = f"quad_segs={int(resolution)} endcap={cap}"
        if self._is_geography():
            # Spherical buffering accepts only these two parameters.
            if join != "round" or mitre_limit != 5.0 or single_sided:
                raise NotImplementedError(
                    "buffer() on geography supports resolution and cap_style "
                    "only; join_style, mitre_limit and single_sided need "
                    "planar geometry"
                )
        else:
            params += f" join={join} mitre_limit={float(mitre_limit)}"
            if single_sided:
                params += " side=left" if distance >= 0 else " side=right"
        return self._geo(self._expr.geo.buffer(distance, lit(params)))

    @property
    def envelope(self):
        """The bounding rectangle of each geometry (`ST_Envelope`).

        The envelope of an empty geometry is `POINT EMPTY`, as in GeoPandas,
        whatever the empty geometry's type (the engine keeps the type), and a
        box with no width or no height is a polygon with no area, as GeoPandas
        (GEOS) gives it, where the engine gives a line. For a geography column
        the engine's envelope is a planar longitude/latitude box (geometry, not
        geography), and it stays one here.
        """
        import shapely

        envelope = self._flat_boxes(self._expr.geo.envelope())
        return self._geo(self._empty_as(envelope, shapely.Point()))

    def _empty_as(self, result, empty):
        """`result`, but `empty` (a Shapely geometry) where this geometry is
        empty, as GeoPandas defines it (see `_empty`)."""
        replacement = self._df._ctx.lit(empty.wkb)
        return self._replace_where(_empty(self._expr), replacement, result)

    def _replace_where(self, condition, replacement, result):
        """`result`, but `replacement` (WKB) where `condition` is true.

        The choice is made on WKB, and the result rebuilt with `result`'s own
        spatial kind and CRS: the engine's result type, which need not be this
        column's (a geography's envelope is planar geometry).
        """
        ctx = self._df._ctx
        # Per row: the replacement where the condition holds, the result's
        # WKB otherwise. nvl2 picks its second argument where the first is
        # non-null, and all three must share a type, hence the binary flag.
        holds = condition.funcs.nullif(ctx.lit(False))
        flag = holds.cast(pa.string()).cast(pa.binary())
        wkb = flag.funcs.nvl2(replacement, result.geo.as_binary())
        result_type = self._df.select(result.alias("x")).schema.field("x").type
        spherical = "SPHERICAL" in str(getattr(result_type, "edge_type", "")).upper()
        return _geometry_from_wkb(wkb, spherical, result_type.crs, ctx)

    def _flat_boxes(self, envelope):
        """`envelope`, with each box that has no width or no height as a
        polygon with no area rather than a line.

        The engine gives a line there, as PostGIS does; GEOS, and so
        GeoPandas, gives a polygon with the box's corners (and a point only
        when the box has neither width nor height, as the engine does too).
        """
        geo = envelope.geo
        flat = (geo.geometry_type() == lit("ST_LineString")).funcs.coalesce(lit(False))
        corners = geo.x_min().funcs.st_makeenvelope(
            geo.y_min(), geo.x_max(), geo.y_max()
        )
        # ST_MakeEnvelope goes round the box clockwise, GEOS counterclockwise.
        box = corners.geo.reverse().geo.as_binary()
        return self._replace_where(flat, box, envelope)

    @property
    def convex_hull(self):
        """The convex hull of each geometry (`ST_ConvexHull`)."""
        return self._geo(self._expr.geo.convex_hull())

    @property
    def boundary(self):
        """The boundary of each geometry (`ST_Boundary`).

        Unlike GeoPandas, which gives None for a geometry collection (GEOS
        does not define its boundary), this returns the collection of its
        parts' boundaries.
        """
        return self._geo(self._expr.geo.boundary())

    @property
    def exterior(self):
        """The exterior ring of each polygon (`ST_ExteriorRing`); None otherwise."""
        return self._geo(self._expr.geo.exterior_ring())

    def simplify(self, tolerance, preserve_topology=True):
        """Simplify each geometry within `tolerance`.

        `ST_SimplifyPreserveTopology` by default, as in GeoPandas, or
        `ST_Simplify` (Douglas-Peucker) with `preserve_topology=False`.

        Two differences with `preserve_topology=False`: when parts of a
        multi-part geometry collapse, the result stays multi-part (a
        `MultiPolygon` with one surviving part) where GeoPandas returns the
        single part (a `Polygon`); and an empty 2D point or line stays 2D,
        where GEOS' Douglas-Peucker returns a 3D empty (`POINT Z EMPTY`). A Z
        or M empty input currently loses its Z/M dimension in this and other
        GEOS-backed operations (apache/sedona-db#1384).
        """
        if preserve_topology:
            return self._geo(self._expr.geo.simplify_preserve_topology(tolerance))
        return self._geo(self._expr.geo.simplify(tolerance))

    def normalize(self):
        """Each geometry in normalized form (`ST_Normalize`)."""
        return self._geo(self._expr.geo.normalize())

    def make_valid(self, method="linework"):
        """Repair each invalid geometry (`ST_MakeValid`).

        Only GeoPandas' default `method="linework"` is supported.
        """
        if method != "linework":
            raise NotImplementedError(
                f"make_valid() supports method='linework' only, got {method!r}"
            )
        return self._geo(self._expr.geo.make_valid())

    def representative_point(self):
        """A point guaranteed to lie on each geometry (`ST_PointOnSurface`)."""
        return self._geo(self._expr.geo.point_on_surface())

    def concave_hull(self, ratio=0.0, allow_holes=False):
        """The concave hull of each geometry (`ST_ConcaveHull`).

        `ratio` runs from 0 (the tightest hull) to 1 (the convex hull), and
        `allow_holes` lets the hull have holes, as in GeoPandas.
        """
        ratio = self._parameter(
            ratio, "concave_hull", "ratio", (lambda x: 0 <= x <= 1, "between 0 and 1")
        )
        return self._geo(self._expr.funcs.st_concavehull(ratio, bool(allow_holes)))

    def segmentize(self, max_segment_length):
        """Add vertices so that no segment is longer than `max_segment_length`
        (`ST_Segmentize`); an infinite length adds none, as in GeoPandas.

        Two differences from GeoPandas, where GEOS does more than densify: an
        invalid polygon is densified as it is rather than repaired, and a
        multi-line with one part stays multi-part rather than becoming a
        single line. On a geography column the length is in meters, along
        great circles.
        """
        if not isinstance(max_segment_length, Series):
            value = _numeric_value(max_segment_length)
            if isinstance(value, numbers.Real) and value == math.inf:
                return self._geo(self._expr)
        length = self._parameter(
            max_segment_length,
            "segmentize",
            "max_segment_length",
            (lambda x: x > 0, "positive"),
        )
        if not isinstance(max_segment_length, Series):
            return self._geo(self._expr.geo.segmentize(length))
        # Row by row, the engine refuses an infinite length, so those rows
        # get a missing length instead, and keep their geometry.
        infinite = (length == lit(math.inf)).funcs.coalesce(lit(False))
        finite = _choose(~infinite, length, lit(pa.scalar(None, pa.float64())))
        segmented = self._expr.geo.segmentize(finite)
        original = self._expr.geo.as_binary()
        return self._geo(self._replace_where(infinite, original, segmented))

    def reverse(self):
        """Each geometry with its vertices in reverse order (`ST_Reverse`)."""
        return self._geo(self._expr.geo.reverse())

    def set_precision(self, grid_size, mode="valid_output"):
        """Snap each geometry's coordinates to a grid of `grid_size`
        (`ST_ReducePrecision`); 0 leaves the coordinates as they are.

        Only GeoPandas' default `mode="valid_output"` is supported. As in
        GeoPandas, an invalid geometry may raise (when the result is
        computed), or come back invalid, or collapse to an empty one.
        """
        if mode not in ("valid_output", 0):
            raise NotImplementedError(
                f"set_precision() supports mode='valid_output' only, got {mode!r}"
            )
        grid_size = self._parameter(grid_size, "set_precision", "grid_size")
        return self._geo(self._expr.geo.reduce_precision(grid_size))

    def line_merge(self, directed=False):
        """Each geometry's lines, merged into as few lines as possible
        (`ST_LineMerge`).

        A polygon's rings merge as lines, and other parts (the points of a
        collection) are left out. A geometry with no lines or rings merges to
        an empty geometry collection, as in GeoPandas, empty input included
        (the engine keeps an empty input's type). With `directed=True`, lines
        merge only where one ends where the next starts.
        """
        import shapely

        merged = self._expr.funcs.st_linemerge(bool(directed))
        return self._geo(self._empty_as(merged, shapely.GeometryCollection()))

    def force_2d(self):
        """Each geometry without Z or M values (`ST_Force2D`)."""
        return self._geo(self._expr.geo.force2d())

    def force_3d(self, z=0):
        """Each geometry with Z values (`ST_Force3D`): `z` where it has none.

        `z` is a number or a numeric `Series` of this frame; NaN is refused,
        as in GeoPandas. A geometry that has Z keeps its values, and M values
        are dropped. GeoPandas leaves a geometry with M but no Z as it is, and
        replaces the Z values of one with both.
        """
        z = self._parameter(z, "force_3d", "z", nan=False)
        return self._geo(self._expr.geo.force3d(z))

    def get_geometry(self, index):
        """The part at `index` of each geometry (`ST_GeometryN`), counting
        from 0, or back from the end when negative, as in GeoPandas.

        A single-part geometry is its own part 0; missing where there is no
        such part. `index` is an integer or an integer `Series` of this frame.
        """
        # From the end, the position counts back from the number of parts as
        # GeoPandas counts them (a single-part geometry has one, even empty).
        count = self.count_geometries()._expr.cast(pa.int64())
        one = lit(1)
        if isinstance(index, Series):
            position = _operand(self._df, index)
            if not pa.types.is_integer(index._dtype()):
                raise TypeError(
                    f"get_geometry() index must be an integer or an integer "
                    f"Series of this frame, got a Series of {index._dtype()}"
                )
            position = position.cast(pa.int64())
            forward = (position >= lit(0)).funcs.coalesce(lit(True))
            n = _choose(forward, position + one, count + position + one)
        else:
            _operand(self._df, index)
            value = _numeric_value(index)
            if not isinstance(value, numbers.Integral) or isinstance(value, bool):
                raise TypeError(
                    f"get_geometry() index must be an integer or an integer "
                    f"Series of this frame, got {type(index).__name__}"
                )
            n = lit(int(value) + 1) if value >= 0 else count + lit(int(value) + 1)
        return self._geo(self._expr.geo.geometry_n(n))

    # -- affine transformations -------------------------------------------
    #
    # As in GeoPandas, each follows Shapely's `shapely.affinity` step for
    # step (the same matrix, the same rounding of a near-zero sine or cosine,
    # the same arithmetic for the offsets), so the coordinates are the same
    # to the last bit. Unlike Shapely, M values are kept: Shapely drops them,
    # and writes NaN over the Z and M values of a geometry with both.

    def affine_transform(self, matrix):
        """Each geometry under the affine transformation `matrix` (`ST_Affine`).

        `[a, b, d, e, xoff, yoff]` for 2D, or `[a, b, c, d, e, f, g, h, i,
        xoff, yoff, zoff]` for 3D, as in GeoPandas.
        """
        values = [_number(v, "affine_transform", "matrix") for v in matrix]
        if len(values) not in (6, 12):
            raise ValueError(
                f"affine_transform() matrix must have 6 or 12 elements, got {len(values)}"
            )
        return self._geo(self._expr.geo.affine(*values))

    def translate(self, xoff=0.0, yoff=0.0, zoff=0.0):
        """Each geometry shifted by the given offsets (`ST_Translate`)."""
        offsets = [
            _number(v, "translate", n)
            for v, n in ((xoff, "xoff"), (yoff, "yoff"), (zoff, "zoff"))
        ]
        return self._geo(self._expr.geo.translate(*offsets))

    def rotate(self, angle, origin="center", use_radians=False):
        """Each geometry rotated counterclockwise by `angle` about `origin`
        (`ST_Affine`).

        `origin` is `"center"` (each geometry's bounding box center, the
        default), `"centroid"` (each geometry's centroid), or a point, as a
        Shapely `Point` or an `(x, y)` tuple, as in GeoPandas. `angle` is in
        degrees, or radians with `use_radians=True`.
        """
        angle = _number(angle, "rotate", "angle")
        if not use_radians:
            angle = angle * math.pi / 180.0
        cosp, sinp = _snapped(math.cos(angle)), _snapped(math.sin(angle))
        x0, y0, _ = self._origin(origin, "rotate")
        xoff = x0 - x0 * cosp + y0 * sinp
        yoff = y0 - x0 * sinp - y0 * cosp
        return self._geo(self._expr.geo.affine(cosp, -sinp, sinp, cosp, xoff, yoff))

    def scale(self, xfact=1.0, yfact=1.0, zfact=1.0, origin="center"):
        """Each geometry scaled by the given factors about `origin`
        (`ST_Affine`); `origin` as for `rotate`, with Z 0 unless a 3D point
        gives it."""
        xfact, yfact, zfact = (
            _number(v, "scale", n)
            for v, n in ((xfact, "xfact"), (yfact, "yfact"), (zfact, "zfact"))
        )
        x0, y0, z0 = self._origin(origin, "scale")
        return self._geo(
            self._expr.geo.affine(
                xfact,
                0.0,
                0.0,
                0.0,
                yfact,
                0.0,
                0.0,
                0.0,
                zfact,
                x0 - x0 * xfact,
                y0 - y0 * yfact,
                z0 - z0 * zfact,
            )
        )

    def skew(self, xs=0.0, ys=0.0, origin="center", use_radians=False):
        """Each geometry sheared by the angles `xs` (along x) and `ys` (along
        y) about `origin` (`ST_Affine`); angles and `origin` as for `rotate`."""
        xs, ys = _number(xs, "skew", "xs"), _number(ys, "skew", "ys")
        if not use_radians:
            xs, ys = xs * math.pi / 180.0, ys * math.pi / 180.0
        tanx, tany = _snapped(math.tan(xs)), _snapped(math.tan(ys))
        x0, y0, _ = self._origin(origin, "skew")
        return self._geo(
            self._expr.geo.affine(1.0, tanx, tany, 1.0, y0 * -tanx, x0 * -tany)
        )

    def _origin(self, origin, method):
        """The origin of an affine transformation, as Shapely interprets it:
        each geometry's bounding box center or centroid (expressions, with Z
        0), or one point given as a Shapely `Point` or a 2- or 3-tuple
        (numbers, with Z 0 unless given)."""
        geo = self._expr.geo
        if isinstance(origin, str):
            if origin == "center":
                x0 = (geo.x_max() + geo.x_min()) / 2.0
                y0 = (geo.y_max() + geo.y_min()) / 2.0
            elif origin == "centroid":
                # The engine fails on the centroid of a collection of empty
                # parts (MULTIPOINT (EMPTY)), so empties are left out.
                centroid = self._present().geo.centroid().geo
                x0, y0 = centroid.x(), centroid.y()
            else:
                raise ValueError(f"{method}() origin {origin!r} is not recognized")
            # An empty geometry has neither bounds nor a centroid, and any
            # origin leaves it as it is (a missing one stays missing anyway).
            zero = lit(0.0)
            return x0.funcs.coalesce(zero), y0.funcs.coalesce(zero), 0.0
        if getattr(origin, "geom_type", None) == "Point":
            origin = origin.coords[0]
        try:
            point = [_number(v, method, "origin") for v in origin]
        except TypeError:
            raise TypeError(
                f"{method}() origin must be 'center', 'centroid', a Point, or an "
                f"(x, y) or (x, y, z) tuple, got {origin!r}"
            ) from None
        if len(point) not in (2, 3):
            raise ValueError(
                f"{method}() origin must have 2 or 3 coordinates, got {len(point)}"
            )
        return point[0], point[1], point[2] if len(point) == 3 else 0.0

    # -- positions along lines --------------------------------------------

    def interpolate(self, distance, normalized=False):
        """The point `distance` along each line (`ST_LineInterpolatePoint`),
        or that fraction of its length with `normalized=True`.

        As in GeoPandas, a negative distance counts back from the end, a
        distance past either end stops there, and an empty line gives an
        empty point; `distance` is a number or a numeric `Series` of this
        frame. One engine limit: a multi-line raises when the result is
        computed, as the engine interpolates along single lines only.
        """
        import shapely

        geo = self._expr.geo
        along = self._parameter_value(distance, "interpolate", "distance")
        # Where a negative distance counts back from: the end of the line.
        end = 1.0 if normalized else geo.length()
        if along is None:
            fraction = lit(pa.scalar(None, pa.float64()))
        else:
            if isinstance(along, Expr):
                backward = (along < lit(0.0)).funcs.coalesce(lit(False))
                along = _choose(backward, along + end, along)
            elif along < 0:
                along = along + end
            if normalized:
                fraction = along
            else:
                # Of a line of no length, its only point (the engine gives an
                # empty point for the infinite or NaN fraction a division by
                # its length would give); past either end of any other line,
                # the engine stops at that end.
                has_length = (end > lit(0.0)).funcs.coalesce(lit(False))
                fraction = _choose(has_length, along / end, lit(0.0))
        # The engine refuses an empty line, so it is given a missing line
        # instead, and the result for it is an empty point.
        point = self._present().geo.line_interpolate_point(fraction)
        if along is None:
            # A NaN distance has no point, as in GeoPandas, whatever the line.
            return self._geo(point)
        result = self._empty_as(point, shapely.Point())
        if isinstance(along, Expr):
            # Nor has a row's NaN distance (missing by now), which an empty
            # line or a line of no length would otherwise give one.
            missing = lit(pa.scalar(None, pa.binary()))
            result = self._replace_where(along.is_null(), missing, result)
        return self._geo(result)

    def _present(self):
        """This geometry where it is not empty (see `_empty`), and missing
        where it is: for engine functions that fail on an empty geometry,
        where GeoPandas leaves it out or defines the result another way."""
        missing = lit(pa.scalar(None, pa.binary()))
        return self._replace_where(_empty(self._expr), missing, self._expr)

    def project(self, other, normalized=False, align=None):
        """The distance along each line to the point on it nearest `other`
        (`ST_LineLocatePoint`), or that fraction of its length with
        `normalized=True`.

        `other` is a point, scalar or a `GeoSeries` of this frame. On a line
        of no length, the point is at 0 either way, as current GEOS gives it
        (older GEOS, and so GeoPandas with it, divided the distance by the
        length, giving NaN normalized); an empty line or point gives NaN.
        A multi-line raises when the result is computed: the engine locates
        points along single lines only.
        """
        _check_align(align)
        fraction = self._expr.geo.line_locate_point(self._other(other))
        if normalized:
            return Series(self._df, fraction, "project")
        return Series(self._df, fraction * self._expr.geo.length(), "project")

    def explode(self, ignore_index=False, index_parts=False):
        """One element per part of each multi-part geometry, as in GeoPandas.

        Parts are taken one level deep, and a geometry with no parts (or a
        missing one) yields none; see `GeoDataFrame.explode`. The result has a
        different number of rows, so it belongs to a new frame and cannot be
        combined with columns of this one. `ignore_index` is accepted for
        compatibility; `index_parts=True` is not supported, since there is no
        index.
        """
        from sedonadb_geopandas._frame import _explode_parts

        if index_parts:
            raise NotImplementedError(
                "explode() cannot number parts with index_parts=True: there is no index"
            )
        exploded = _explode_parts(
            self._df.select(self._expr.alias(self._name)), self._name
        )
        return GeoSeries(exploded, exploded[self._name], self._name)

    # -- aggregates ------------------------------------------------------

    def _collected(self, name):
        """A new one-row frame holding all of this column's geometries
        collected into one, as `name`, and that geometry: missing if there
        are none, which the engine's aggregate skips."""
        collected = self._df.agg(self._expr.geo.collect_agg().alias(name))
        return collected, collected[name]

    def _built_parts(self, build, name, node):
        """What `build` makes of all of this column's geometries together,
        one part per row, as GeoPandas explodes it: a `GeoSeries` named
        `name` in a new frame. With `node`, the geometries are unioned first,
        which nodes lines where they cross; otherwise only collected. With
        no geometries, or nothing built, no rows."""
        from sedonadb_geopandas._frame import _explode_parts

        collected, geometry = self._collected(name)
        if node:
            geometry = geometry.geo.unary_union()
        built = collected.select(build(geometry).alias(name))
        # An empty result is nothing built, though not always an empty
        # collection (ST_BuildArea of empty geometries is an empty polygon),
        # which exploding would keep as a row.
        built = built.filter(~_empty(built[name]))
        built = _explode_parts(built, name)
        return GeoSeries(built, built[name], name)

    def union_all(self, method="unary", *, grid_size=None):
        """All the geometries unioned into one, as a `GeoSeries` of one row.

        Lazy, unlike GeoPandas, which returns the Shapely geometry:
        `to_pandas()` gives it as a series of one. The result belongs to a new
        frame, so it cannot be combined with columns of this one. Missing
        geometries are skipped, and the union of none is an empty geometry
        collection, as in GeoPandas.

        The geometries are collected and then unioned, as in `dissolve()`,
        since `ST_Union_Agg` drops points and lines (apache/sedona-db#1093).
        Only `method="unary"` is supported, and not `grid_size`.
        """
        if method != "unary":
            raise NotImplementedError(
                f"union_all() supports method='unary' only, got {method!r}"
            )
        if grid_size is not None:
            raise NotImplementedError("union_all() does not support grid_size")
        ctx = self._df._ctx
        collected, geometry = self._collected(self._name)
        empty = ctx.lit("GEOMETRYCOLLECTION EMPTY").funcs.st_geomfromwkt()
        wkb = (
            geometry.geo.unary_union()
            .geo.as_binary()
            .funcs.coalesce(empty.geo.as_binary())
        )
        # WKB carries neither the spatial kind nor the CRS: both are restored.
        unioned = _geometry_from_wkb(wkb, self._is_geography(), self.crs, ctx)
        unioned = collected.select(unioned.alias(self._name))
        return GeoSeries(unioned, unioned[self._name], self._name)

    def delaunay_triangles(self, tolerance=0.0, only_edges=False):
        """The Delaunay triangulation of the vertices of all the geometries
        together, one triangle per row (one edge, with `only_edges`), as in
        GeoPandas.

        The result belongs to a new frame, as for `explode()`. `tolerance`
        snaps vertices closer than it together: one number, as there is one
        triangulation, and a NaN gives no triangles, as in GeoPandas.
        """
        if isinstance(tolerance, Series):
            raise TypeError(
                "delaunay_triangles() tolerance must be a number, not a Series: "
                "all the geometries are triangulated together"
            )
        tolerance = self._parameter(tolerance, "delaunay_triangles", "tolerance")
        flags = lit(1 if only_edges else 0)
        return self._built_parts(
            lambda geometry: geometry.geo.delaunay_triangles(tolerance, flags),
            self._name,
            node=False,
        )

    def polygonize(self, node=True, full=False):
        """The polygons that the lines of all the geometries together enclose,
        one per row, named "polygons", as in GeoPandas.

        The result belongs to a new frame, as for `explode()`. With `node`,
        the lines are first unioned, which nodes them where they cross;
        without it, only lines that meet at their ends form polygons.
        `full=True` (the cut edges, dangles, and invalid rings as well) is not
        supported.
        """
        if full:
            raise NotImplementedError("polygonize() does not support full=True")
        return self._built_parts(
            lambda geometry: geometry.geo.polygonize(), "polygons", node
        )

    def build_area(self, node=True):
        """The area that the lines of all the geometries together enclose, as
        polygons with holes, one per row, named "polygons", as in GeoPandas.

        The result belongs to a new frame, as for `explode()`. With `node`,
        the lines are first unioned, which nodes them where they cross;
        otherwise they are only collected.
        """
        return self._built_parts(
            lambda geometry: geometry.geo.build_area(), "polygons", node
        )

    # -- binary operations -----------------------------------------------

    def _compare(self, other, op):
        from sedonadb.expr import Literal

        if op not in (operator.eq, operator.ne):
            return super()._compare(other, op)

        rhs = _operand(self._df, other)
        if not isinstance(rhs, Expr):
            rhs = self._df._ctx.lit(rhs)
        schema = self._df.select(rhs.alias("x")).schema
        if schema.geometry_column_indices:
            left, right = self._expr.geo.as_binary(), rhs.geo.as_binary()
            # GeoPandas compares geometries structurally and two missing
            # geometries compare equal.
            equal = (left == right).funcs.coalesce(left.is_null() & right.is_null())
        elif other is None or (
            isinstance(other, (Literal, pa.Scalar))
            and pa.types.is_null(pa.schema(schema).field("x").type)
        ):
            equal = self._expr.is_null()
        else:
            # A geometry never compares equal to a value of another kind.
            equal = self._expr.is_null() & lit(False)
        return Series(self._df, equal if op is operator.eq else ~equal, self._name)

    def _other(self, other):
        """The right-hand side of a binary geometry operation, as an expression.

        A `GeoDataFrame` stands for its active geometry column, as in
        GeoPandas; see `_geometry_value` for the rest.
        """
        from sedonadb_geopandas._frame import GeoDataFrame

        if isinstance(other, GeoDataFrame):
            other = other.geometry
        return self._geometry_value(other)

    def _geometry_value(self, other):
        """A geometry value to combine with this column, as an expression.

        A `GeoSeries` must come from this same frame (there is no row
        alignment), as for arithmetic. A geometry scalar, bare Shapely or
        wrapped in `lit()`, takes this column's spatial kind, since the engine
        has no kernel pairing geography with geometry. It takes this column's
        CRS when it has none of its own, as it would in GeoPandas and as an
        assigned geometry does (the engine refuses mismatched CRS); a literal
        that carries its own CRS keeps it.
        """
        from sedonadb.expr import Literal
        from shapely.geometry.base import BaseGeometry

        ctx = self._df._ctx
        value = _operand(self._df, other)
        if isinstance(value, BaseGeometry):
            return self._as_column_kind(ctx.lit(value), own_crs=None)
        if not isinstance(value, Literal):
            return value
        # Rebound to this frame's context, so functions can be applied to it
        # (a bare lit() has none).
        expr = ctx.lit(value)
        projected = self._df.select(expr.alias("x")).schema
        if not projected.geometry_column_indices:
            return expr
        return self._as_column_kind(expr, own_crs=projected.field("x").type.crs)

    def _key(self):
        """A geometry compares as a key by its WKB, as in GeoPandas."""
        return self._expr.geo.as_binary(), pa.binary()

    def _as_column_kind(self, expr, own_crs):
        """A geometry scalar with this column's spatial kind and a CRS.

        `own_crs` is the CRS the scalar carries itself, if any; otherwise this
        column's applies (or none, if the column has none).
        """
        geography = self._is_geography()
        scalar = self._df.select(expr.alias("x")).schema.field("x").type
        scalar_geography = "SPHERICAL" in str(getattr(scalar, "edge_type", "")).upper()
        if geography and not scalar_geography:
            # Re-entered through WKB as geography. The geography constructor
            # synthesizes CRS84, so the CRS is always applied explicitly below.
            expr = expr.geo.as_binary().funcs.st_geogfromwkb()
        crs = own_crs if own_crs is not None else self.crs
        return _with_crs(expr, geography, crs, self._df._ctx)

    def _predicate(self, name, other, align=None):
        """A GeoPandas binary predicate: False where either side is missing."""
        from sedonadb.expr import lit

        _check_align(align)
        expr = getattr(self._expr.geo, name)(self._other(other))
        return Series(self._df, expr.funcs.coalesce(lit(False)), name)

    def intersects(self, other, align=None):
        """Whether each geometry intersects `other` (`ST_Intersects`)."""
        return self._predicate("intersects", other, align)

    def contains(self, other, align=None):
        """Whether each geometry contains `other` (`ST_Contains`)."""
        return self._predicate("contains", other, align)

    def within(self, other, align=None):
        """Whether each geometry is within `other` (`ST_Within`)."""
        return self._predicate("within", other, align)

    def touches(self, other, align=None):
        """Whether each geometry touches `other` (`ST_Touches`)."""
        return self._predicate("touches", other, align)

    def crosses(self, other, align=None):
        """Whether each geometry crosses `other` (`ST_Crosses`)."""
        return self._predicate("crosses", other, align)

    def overlaps(self, other, align=None):
        """Whether each geometry overlaps `other` (`ST_Overlaps`)."""
        return self._predicate("overlaps", other, align)

    def covers(self, other, align=None):
        """Whether each geometry covers `other` (`ST_Covers`)."""
        return self._predicate("covers", other, align)

    def covered_by(self, other, align=None):
        """Whether each geometry is covered by `other` (`ST_CoveredBy`)."""
        return self._predicate("covered_by", other, align)

    def disjoint(self, other, align=None):
        """Whether each geometry is disjoint from `other` (`ST_Disjoint`)."""
        return self._predicate("disjoint", other, align)

    def contains_properly(self, other, align=None):
        """Whether each geometry contains `other` with none of it on its
        boundary: `ST_Relate` with the pattern `T**FF*FF*`, as GEOS defines
        it. False where either side is missing."""
        _check_align(align)
        expr = self._expr.geo.relate(self._other(other), lit("T**FF*FF*"))
        return Series(self._df, expr.funcs.coalesce(lit(False)), "contains_properly")

    def geom_equals(self, other, align=None):
        """Whether each geometry equals `other` topologically (`ST_Equals`)."""
        from sedonadb.expr import lit

        _check_align(align)
        other_expr = self._other(other)
        # Two empty geometries are equal, whatever their types, as in
        # GeoPandas; the engine says they are not.
        both_empty = _empty(self._expr) & _empty(other_expr)
        expr = self._expr.geo.equals(other_expr) | both_empty
        return Series(self._df, expr.funcs.coalesce(lit(False)), "geom_equals")

    def relate(self, other, align=None):
        """The DE-9IM matrix of each geometry with `other` (`ST_Relate`), as
        a 9-character string; missing where either side is missing."""
        _check_align(align)
        expr = self._expr.geo.relate(self._other(other))
        return Series(self._df, expr, "relate")

    def relate_pattern(self, other, pattern, align=None):
        """Whether each geometry's DE-9IM matrix with `other` matches
        `pattern` (`ST_Relate`); False where either side is missing.

        `pattern` is 9 characters, each one of `T`, `F`, `*`, `0`, `1`, `2`
        (either case), as in GeoPandas.
        """
        _check_align(align)
        if (
            not isinstance(pattern, str)
            or len(pattern) != 9
            or set(pattern.upper()) - set("TF*012")
        ):
            # Checked here: GEOS would only refuse it once computed.
            raise ValueError(
                f"relate_pattern() pattern must be 9 characters of T, F, *, 0, 1, "
                f"or 2, got {pattern!r}"
            )
        expr = self._expr.geo.relate(self._other(other), lit(pattern))
        return Series(self._df, expr.funcs.coalesce(lit(False)), "relate_pattern")

    def dwithin(self, other, distance, align=None):
        """Whether each geometry is within `distance` of `other` (`ST_DWithin`).

        False where either side is missing or empty.
        """
        from sedonadb.expr import lit

        _check_align(align)
        other_expr = self._other(other)
        # `distance` may be one number or a numeric Series of this frame,
        # applied row by row as in GeoPandas.
        row_wise = isinstance(distance, Series)
        if row_wise:
            threshold = _operand(self._df, distance).cast(pa.float64())
        else:
            # Validated like any other operand (arrays are rejected), then
            # resolved to a plain number through the same path division uses,
            # so NumPy, Arrow, and lit() scalars are accepted like floats.
            _operand(self._df, distance)
            value = _numeric_value(distance)
            if not isinstance(value, numbers.Real) or isinstance(value, bool):
                raise TypeError(
                    f"dwithin() distance must be a number or a numeric Series of "
                    f"this frame, got {type(distance).__name__}"
                )
            if math.isnan(value):
                # Nothing is within NaN; the engine orders NaN above every
                # number, so the comparison alone would say True.
                return Series(self._df, lit(False), "dwithin")
            threshold = lit(float(value))
        # Measured through ST_Distance, so a row-wise threshold works and an
        # empty operand (a missing distance) is never within.
        within = self._expr.geo.distance(other_expr) <= threshold
        if row_wise:
            # The same NaN rule, per row.
            within = within & ~threshold.funcs.isnan()
        return Series(self._df, within.funcs.coalesce(lit(False)), "dwithin")

    def distance(self, other, align=None):
        """The distance from each geometry to `other` (`ST_Distance`).

        Missing where either side is missing or empty, as in GeoPandas.
        """
        _check_align(align)
        other_expr = self._other(other)
        return Series(self._df, self._expr.geo.distance(other_expr), "distance")

    def hausdorff_distance(self, other, align=None, densify=None):
        """The Hausdorff distance from each geometry to `other`
        (`ST_HausdorffDistance`).

        `densify`, a fraction in (0, 1], splits each segment into equal parts
        of at most that fraction of its length first, as in GeoPandas.
        Missing where either side is missing or empty, as in GeoPandas.
        """
        _check_align(align)
        other_expr = self._other(other)
        if densify is None:
            expr = self._expr.geo.hausdorff_distance(other_expr)
        else:
            value = _numeric_value(densify)
            if (
                not isinstance(value, numbers.Real)
                or isinstance(value, bool)
                or not 0 < value <= 1
            ):
                # Checked here: GEOS would only refuse it once computed.
                raise ValueError(
                    f"hausdorff_distance() densify must be a fraction in (0, 1], "
                    f"got {densify!r}"
                )
            expr = self._expr.geo.hausdorff_distance(other_expr, float(value))
        return Series(self._df, expr, "hausdorff_distance")

    def intersection(self, other, align=None):
        """The intersection of each geometry with `other` (`ST_Intersection`)."""
        _check_align(align)
        return self._geo(self._expr.geo.intersection(self._other(other)))

    def union(self, other, align=None):
        """The union of each geometry with `other` (`ST_Union`)."""
        _check_align(align)
        return self._geo(self._expr.geo.union(self._other(other)))

    def difference(self, other, align=None):
        """Each geometry minus `other` (`ST_Difference`)."""
        _check_align(align)
        return self._geo(self._expr.geo.difference(self._other(other)))

    def symmetric_difference(self, other, align=None):
        """The symmetric difference of each geometry and `other` (`ST_SymDifference`)."""
        _check_align(align)
        return self._geo(self._expr.geo.sym_difference(self._other(other)))

    def shortest_line(self, other, align=None):
        """The shortest line from each geometry to `other`
        (`ST_ShortestLine`); missing where either is empty or missing, as in
        GeoPandas."""
        _check_align(align)
        return self._geo(self._expr.geo.shortest_line(self._other(other)))

    def snap(self, other, tolerance, align=None):
        """Each geometry with its vertices snapped to `other`'s within
        `tolerance` (`ST_Snap`).

        `tolerance` is a number or a numeric `Series` of this frame. An empty
        geometry stays as it is, where GeoPandas (GEOS) can give a 3D empty,
        or one of another type (`POLYGON EMPTY` becomes `LINEARRING Z EMPTY`).
        """
        _check_align(align)
        tolerance = self._parameter(tolerance, "snap", "tolerance")
        return self._geo(self._expr.geo.snap(self._other(other), tolerance))

    # -- serialization and CRS --------------------------------------------

    def _isin(self, values):
        # Membership uses WKB equality, preserving coordinate order instead
        # of spatial equality. Make the comparison explicit on both sides.
        ctx = self._df._ctx
        return self._expr.geo.as_binary().isin(
            [ctx.lit(value).geo.as_binary() for value in values]
        )

    def _members(self, dtype, values):
        # A value that is not a geometry matches none, as in GeoPandas, where
        # the engine would refuse to compare it with a geometry. (Which
        # missing values match is read from all the values, which GeoPandas
        # answers from.)
        return [value for value in values if self._holds(value)]

    def astype(self, dtype):
        """This column as `dtype`, as GeoPandas casts geometries: to a string
        type, each geometry's WKT (see `to_wkt()`), and to `object` or
        `"geometry"`, the geometries as they are. A geometry is no other type.
        """
        if _is_object_dtype(dtype) or str(dtype) == "geometry":
            return self.copy()
        if dtype in (str, "str", "string") or (
            isinstance(dtype, pa.DataType) and _kind(dtype) == "string"
        ):
            return self.to_wkt()
        raise TypeError(f"astype() can't make a geometry column {dtype!r}")

    def to_wkt(self):
        """Each geometry as WKT text, rounded to GeoPandas' default 6 places."""
        return Series(self._df, self._expr.geo.as_text(6), self._name)

    def to_wkb(self, hex=False):
        """Each geometry as ISO WKB bytes (`ST_AsBinary`).

        Equivalent to GeoPandas' `to_wkb(flavor="iso")`; GeoPandas' default
        extended flavor encodes Z/M dimensions differently. `hex=True` gives
        upper-case hex text, as Shapely writes it.
        """
        wkb = self._expr.geo.as_binary()
        if hex:
            # Upper case, as Shapely writes it.
            wkb = wkb.funcs.encode(lit("hex")).funcs.upper()
        return Series(self._df, wkb, self._name)

    @classmethod
    def from_xy(cls, x, y, z=None, index=None, crs=None):
        """Points from x and y (and z) coordinates (`ST_Point`, `ST_PointZ`),
        as in GeoPandas.

        Each coordinate is a numeric Series, all of one frame, or a number;
        at least one is a Series, and the points belong to its frame, so they
        can be assigned there. A missing coordinate gives a missing point,
        where GeoPandas reads it as NaN and gives a point with a NaN
        coordinate; a NaN that is there is kept. `index` is not supported, as
        there is no index; `crs` labels the points.
        """
        if index is not None:
            raise NotImplementedError(
                "from_xy() cannot take an index: there is no index"
            )
        df = _frame_of("from_xy", x, y, z)
        x, y = _coordinate(df, x, "from_xy", "x"), _coordinate(df, y, "from_xy", "y")
        if z is None:
            point = x.funcs.st_point(y)
        else:
            point = x.funcs.st_pointz(y, _coordinate(df, z, "from_xy", "z"))
        return _labeled(df, point, crs)

    @classmethod
    def from_wkt(cls, data, index=None, crs=None, on_invalid="raise"):
        """Geometries parsed from WKT text (`ST_GeomFromWKT`), as in GeoPandas.

        `data` is a string Series, and the geometries belong to its frame;
        missing text gives a missing geometry. Invalid text raises when the
        result is computed (the frame is lazy), and only
        `on_invalid="raise"` is supported. The engine's parser refuses a few
        forms GEOS reads, such as `MULTIPOINT (EMPTY)` or a NaN coordinate.
        `index` is not supported, as there is no index; `crs` labels the
        geometries.
        """
        df, text = _encoded_input(data, "from_wkt", index, on_invalid)
        dtype = data._dtype()
        # A column of only missing values (as an all-None column loads) is
        # of Arrow's null type, which the parser takes as is.
        if _kind(dtype) != "string" and not pa.types.is_null(dtype):
            raise TypeError(
                f"from_wkt() data must be a string Series, got a Series of {dtype}"
            )
        return _labeled(df, text.funcs.st_geomfromwkt(), crs)

    @classmethod
    def from_wkb(cls, data, index=None, crs=None, on_invalid="raise"):
        """Geometries parsed from WKB (`ST_GeomFromWKB`), as in GeoPandas.

        `data` is a binary Series, or a string Series of hex (either case),
        and the geometries belong to its frame; missing WKB gives a missing
        geometry. Invalid WKB raises when the result is computed, and only
        `on_invalid="raise"` is supported. `index` is not supported, as there
        is no index; `crs` labels the geometries.
        """
        df, wkb = _encoded_input(data, "from_wkb", index, on_invalid)
        dtype = data._dtype()
        if pa.types.is_null(dtype):
            # Only missing values, as an all-None column loads.
            wkb = wkb.cast(pa.binary())
        elif _kind(dtype) == "string":
            wkb = wkb.funcs.decode(lit("hex"))
        elif not (
            pa.types.is_binary(dtype)
            or pa.types.is_large_binary(dtype)
            or pa.types.is_binary_view(dtype)
        ):
            raise TypeError(
                f"from_wkb() data must be a binary Series, or a string Series of "
                f"hex, got a Series of {dtype}"
            )
        return _labeled(df, wkb.funcs.st_geomfromwkb(), crs)

    @classmethod
    def from_file(cls, filename, **kwargs):
        """The geometry of a GDAL/OGR file, as `GeoSeries.from_file` reads it:
        the active geometry of `read_file`, named `"geometry"`."""
        from sedonadb_geopandas._io import read_file

        frame = read_file(filename, **kwargs)
        return GeoSeries(frame._df, frame._df[frame._geometry_name], "geometry")

    def to_file(self, filename, driver=None, index=None, **kwargs):
        """Write a GDAL/OGR file, as `GeoSeries.to_file` does: a frame of this
        series alone, as its column named `"geometry"`; see
        `GeoDataFrame.to_file`."""
        from sedonadb_geopandas._frame import GeoDataFrame

        frame = GeoDataFrame(self._df.select(self._expr.alias("geometry")), "geometry")
        frame.to_file(filename, driver, index=index, **kwargs)

    def set_crs(self, crs=None, epsg=None, inplace=False, allow_override=False):
        """Label each geometry with a CRS without transforming coordinates.

        GeoPandas' signature and rules: `crs` takes precedence over `epsg`;
        passing neither clears the CRS; replacing a different existing CRS
        requires `allow_override=True` (use `GeoDataFrame.to_crs` to
        reproject). With `inplace=True` this GeoSeries changes and is
        returned, as in GeoPandas.
        """
        current = self.crs
        if crs is None and epsg is not None:
            crs = f"EPSG:{int(epsg)}"
        if crs is not None:
            crs = _normalize_crs(crs)
        if current is not None and not allow_override and not _same_crs(current, crs):
            raise ValueError(
                "The GeoSeries already has a CRS which is not equal to the passed "
                "CRS. Specify 'allow_override=True' to allow replacing the existing "
                "CRS without doing any transformation. If you actually want to "
                "transform the geometries, use 'to_crs' instead."
            )
        ctx = self._df._ctx
        if crs is None:
            # SRID 0 means "no CRS" and keeps the values; ST_SetCRS(NULL)
            # propagates the null and would erase every geometry.
            expr = (
                self._expr if current is None else self._expr.geo.set_srid(ctx.lit(0))
            )
        else:
            expr = self._expr.geo.set_crs(ctx.lit(crs))
        if inplace:
            self._expr = expr
            return self
        return self._geo(expr)

    def to_crs(self, crs=None, epsg=None):
        """Each geometry transformed to `crs` (`ST_Transform`).

        GeoPandas' signature and rules: `crs` takes precedence over `epsg`,
        one of them is required, and geometries without a CRS can't be
        transformed. The result is labeled with the CRS as given, as in
        GeoPandas, rather than the engine's canonical form of it (OGC:CRS84
        for EPSG:4326).
        """
        if crs is None and epsg is None:
            raise ValueError("Must pass either crs or epsg.")
        if self.crs is None:
            raise ValueError(
                "Cannot transform naive geometries. Please set a crs on the "
                "object first."
            )
        if crs is None:
            crs = f"EPSG:{int(epsg)}"
        target = self._df._ctx.lit(_normalize_crs(crs))
        return self._geo(self._expr.geo.transform(target))

    @property
    def crs(self):
        """The CRS of this column, from the frame's schema."""
        schema = self._df.select(self._expr.alias("x")).schema
        return schema.field("x").type.crs

    @property
    def centroid(self):
        """The centroid of each geometry (`ST_Centroid`)."""
        return self._geo(self._expr.geo.centroid())

    @property
    def area(self):
        """The area of each geometry (`ST_Area`) as a numeric `Series`."""
        return Series(self._df, self._expr.geo.area(), "area")

    @property
    def length(self):
        """The length of each geometry, as in GeoPandas: a polygon's is its
        perimeter, holes included, and a collection's sums its parts'.

        `ST_Length` plus `ST_Perimeter`: the engine, as PostGIS, measures lines
        with the one and polygons with the other.
        """
        length = self._expr.geo.length() + self._expr.geo.perimeter()
        return Series(self._df, length, "length")

    def fillna(self, value=None):
        """Replace missing geometries with `value`, as in GeoPandas.

        `value` is a Shapely geometry, or None for an empty geometry
        collection (GeoPandas' default). It takes this column's spatial kind
        and CRS. Empty geometries are not missing and stay as they are.
        """
        import shapely
        from shapely.geometry.base import BaseGeometry

        if value is None:
            value = shapely.GeometryCollection()
        if not isinstance(value, BaseGeometry):
            raise TypeError(
                f"GeoSeries.fillna() takes a geometry, got {type(value).__name__}"
            )
        ctx = self._df._ctx
        # coalesce() drops the geometry type, so the choice is made on WKB
        # and the result rebuilt with this column's spatial kind and CRS.
        wkb = self._expr.geo.as_binary().funcs.coalesce(ctx.lit(value.wkb))
        rebuilt = self._as_column_kind(wkb.funcs.st_geomfromwkb(), own_crs=None)
        return self._geo(rebuilt)

    def _replace(self, keep, other, method):
        """As for any column, on geometry: `other` is a geometry (bare Shapely
        or wrapped in `lit()`), a GeoSeries from this frame, or missing (the
        default, as in GeoPandas).

        The choice is made on WKB, as in `fillna()`, and the result rebuilt
        with this column's spatial kind and CRS. A replacement in another CRS
        is refused, as the engine refuses mixing CRS in an operation.
        """
        replacement = self._replacement(other, method)
        if replacement is None:
            replacement = lit(pa.scalar(None, pa.binary()))
        else:
            replacement = replacement[0].cast(pa.binary())
        wkb = _choose(keep, self._expr.geo.as_binary().cast(pa.binary()), replacement)
        rebuilt = self._as_column_kind(wkb.funcs.st_geomfromwkb(), own_crs=None)
        return self._geo(rebuilt)

    def _aggregate(self, func, ddof=1, min_count=0, skipna=True):
        """As for any column, for geometry: `count`, `any`/`all` (see
        `_value_truth()`), `first`/`last`, which take the smallest or largest
        WKB (a geometry that is not missing, as there is no row order), and
        `union`, for `dissolve()`, which gives an empty geometry collection for
        a group of missing ones. These rebuild the geometry with this column's
        spatial kind and CRS once aggregated."""
        if func == "count":
            return self._expr.funcs.count(), _same
        if func not in ("first", "last", "union"):
            # any() and all(), or refused as for any column that holds no
            # numbers.
            return super()._aggregate(
                func, ddof=ddof, min_count=min_count, skipna=skipna
            )
        ctx = self._df._ctx
        geography, crs = self._is_geography(), self.crs
        if func == "union":
            # Collected and then unioned, as in union_all(). The union is for
            # the finished result: a function around an aggregate is not an
            # aggregate expression.
            def union(value):
                empty = ctx.lit("GEOMETRYCOLLECTION EMPTY").funcs.st_geomfromwkt()
                wkb = value.geo.unary_union().geo.as_binary()
                wkb = wkb.funcs.coalesce(empty.geo.as_binary())
                return _geometry_from_wkb(wkb, geography, crs, ctx)

            return self._expr.geo.collect_agg(), union
        extreme = "min" if func == "first" else "max"
        wkb = getattr(self._expr.geo.as_binary().funcs, extreme)()

        def rebuild(value):
            # From the aggregated WKB, not this column's frame, which has no
            # aggregate result to resolve it against.
            return _geometry_from_wkb(value, geography, crs, ctx)

        return wkb, rebuild

    def _value_truth(self, method):
        """True unless empty, as Shapely (and so GeoPandas) reads a geometry;
        a missing one is false, as pandas reads None."""
        return (~self._expr.funcs.st_isempty()).funcs.coalesce(lit(False))

    def mode(self, dropna=True):
        """The most frequent geometries, as a GeoPandas GeoSeries with this
        column's CRS (GeoPandas' drops it), geometries alike if their WKB is,
        as in `describe()`; in WKB order, a missing one last, as a lazy frame
        has no order of first appearance."""
        import pandas as pd

        counts = self._geometry_counts(dropna)
        most = _one_row(counts.agg(counts["n"].funcs.max().alias("n")))["n"]
        if pd.isna(most):
            modes = counts.limit(0)
        else:
            modes = counts.filter(counts["n"] == lit(int(most)))
        modes = modes.sort(modes["x"].asc())
        geometry = _geometry_from_wkb(
            modes["x"], self._is_geography(), self.crs, self._df._ctx
        )
        return modes.select(geometry.alias(self._name)).to_pandas()[self._name]

    def _replacement(self, other, method):
        """`other` as WKB, to put in this column, with its type (None if
        missing); a TypeError if it is not a geometry, and a ValueError if it
        is in another CRS."""
        from sedonadb.expr import Literal

        if _absent(other):
            return None
        expr = self._geometry_value(other)
        projected = None
        if isinstance(expr, (Expr, Literal)):
            projected = self._df.select(expr.alias("x")).schema
        if projected is None or not projected.geometry_column_indices:
            raise TypeError(
                f"GeoSeries.{method}() takes a geometry, not {type(other).__name__}"
            )
        crs, other_crs = self.crs, projected.field("x").type.crs
        if (crs is None) != (other_crs is None) or (
            crs is not None and not _same_crs(crs, other_crs.to_json())
        ):
            raise ValueError(
                f"GeoSeries.{method}() can't take a geometry in another CRS "
                f"({other_crs}) than this column's ({crs})"
            )
        return expr.geo.as_binary(), pa.binary()

    def to_geopandas(self):
        """Execute and return this column as a `geopandas.GeoSeries`."""
        return self.to_pandas()

    def to_arrow(self, geometry_encoding="WKB", interleaved=True, include_z=None):
        """Compute this column as a pyarrow Array, as `GeoSeries.to_arrow` does.

        **EXPERIMENTAL.** GeoArrow WKB, with the CRS (and spherical edges, for
        geography). GeoPandas gives an object with `__arrow_c_array__`; an
        Array is one. Only `geometry_encoding="WKB"` is supported, so
        `interleaved` and `include_z` do nothing, as in GeoPandas with WKB.
        """
        from sedonadb_geopandas._arrow import series_to_arrow

        return series_to_arrow(self, geometry_encoding)

    @classmethod
    def from_arrow(cls, arr, **kwargs):
        """A series of a GeoArrow array, as `GeoSeries.from_arrow` reads it.

        **EXPERIMENTAL.** `arr` is anything with `__arrow_c_array__` and a
        GeoArrow extension type (WKB, WKT, or a native encoding), held in
        memory in a frame of its own. Of GeoPandas' keyword arguments, `crs`
        (which must agree with the array's own, if it has one) and `name` are
        taken, and `context`, an optional SedonaDB context.
        """
        from sedonadb_geopandas._arrow import series_from_arrow

        return series_from_arrow(arr, **kwargs)
