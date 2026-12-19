<!---
  Licensed to the Apache Software Foundation (ASF) under one
  or more contributor license agreements.  See the NOTICE file
  distributed with this work for additional information
  regarding copyright ownership.  The ASF licenses this file
  to you under the Apache License, Version 2.0 (the
  "License"); you may not use this file except in compliance
  with the License.  You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

  Unless required by applicable law or agreed to in writing,
  software distributed under the License is distributed on an
  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  KIND, either express or implied.  See the License for the
  specific language governing permissions and limitations
  under the License.
-->

# Data Types

SedonaDB executes on top of Apache Arrow and DataFusion, adding spatial vector
types (`geometry`, `geography`), N-dimensional rasters (`raster`), and
pass-through support for custom Arrow extension types.

One detail that surprises contributors coming from traditional SQL engines is
that SedonaDB's user-facing "data types" behave less like a fixed list of rigid
storage types and more like **type-matching families** (`ArgMatcher` variants).
A single logical type such as `geometry` or `string` accepts several Arrow
physical layouts interchangeably, while CRS and edge metadata travel as Arrow
field metadata rather than inside Arrow's `DataType` enum.

This page documents both layers of the model: the concrete physical types
(`SedonaType`) stored on Arrow fields, and the logical argument matchers
(`ArgMatcher`) that define function signatures and dispatch.

## Spatial and Arrow types at a glance

| Logical type | SQL / display name | Arrow extension name | Physical Arrow storage | CRS level |
| --- | --- | --- | --- | --- |
| Geometry | `geometry` | `geoarrow.wkb` (`edges` omitted / `planar`) | `Binary`, `LargeBinary`, or `BinaryView` | Column-level (optional) |
| Geography | `geography` | `geoarrow.wkb` (`"edges":"spherical"`) | `Binary`, `LargeBinary`, or `BinaryView` | Column-level (geographic) |
| Item-CRS vector | `struct` (`GEOMETRY(ANY)` / `GEOGRAPHY(ANY)`) | *(none — plain struct)* | `Struct<item: Wkb*, crs: Utf8View>` | Row-level |
| Raster | `raster` | `sedona.raster` | Fixed 5-field `Struct` | Row-level (inside each raster) |
| Standard Arrow | `int32`, `utf8`, `binary`, `list`, … | *(none)* | Any Arrow `DataType` | None |
| Custom extension | `<extension_name>` | Any other `ARROW:extension:name` | Original storage `DataType` | Defined by extension |

### SQL type declarations and display names

In SQL `CREATE TABLE` and `CAST` statements, SedonaDB's `SedonaTypePlanner`
plans `GEOMETRY` and `GEOGRAPHY` custom types:

- `GEOMETRY` (defaults to `OGC:CRS84`), `GEOMETRY('EPSG:3857')`, and
  `GEOMETRY(ANY)` (row-level CRS).
- `GEOGRAPHY` (defaults to `OGC:CRS84`, spherical edges),
  `GEOGRAPHY('EPSG:4269')`, `GEOGRAPHY('EPSG:4269', spherical)`, and
  `GEOGRAPHY(ANY)` (row-level CRS).

When printing tables (`show()`) or formatting no-matching-kernel errors,
SedonaDB collapses physical encoding variants via
`SedonaType::logical_type_name()`:

- `Wkb` / `WkbLarge` / `WkbView` render as `geometry` (planar) or `geography`
  (spherical).
- `Utf8` / `LargeUtf8` / `Utf8View` render as `utf8`.
- `Binary` / `LargeBinary` / `BinaryView` / `FixedSizeBinary` render as
  `binary`.
- `List` / `LargeList` / `ListView` / `LargeListView` / `FixedSizeList` render
  as `list`.
- `Dictionary` and `RunEndEncoded` render using their inner value type.
- `Raster` renders as `raster`, and `UnrecognizedExtension` renders as its raw
  `extension_name`.

## Concrete types: `SedonaType`

Inside Rust, every Arrow `Field` is parsed by `SedonaType::from_storage_field()`
into one of six concrete variants in `sedona-schema`:

- **`SedonaType::Arrow(DataType)`** — any standard Arrow type without extension
  metadata. This variant also carries `ItemCRS` structs (see below).
- **`SedonaType::Wkb(Edges, Crs)`** — `geoarrow.wkb` backed by Arrow `Binary`
  (32-bit offsets).
- **`SedonaType::WkbLarge(Edges, Crs)`** — `geoarrow.wkb` backed by Arrow
  `LargeBinary` (64-bit offsets, useful for batches exceeding 2 GiB of WKB
  bytes or external Arrow producers that emit large binary).
- **`SedonaType::WkbView(Edges, Crs)`** — `geoarrow.wkb` backed by Arrow
  `BinaryView` (inlines short values and avoids buffer copies on slices;
  produced by Parquet readers and `ST_GeomFromWKB` / `ST_GeogFromWKB`).
- **`SedonaType::Raster`** — `sedona.raster` backed by a fixed Arrow `Struct`
  with no extension metadata.
- **`SedonaType::UnrecognizedExtension(ExtensionType)`** — any Arrow field
  carrying an `ARROW:extension:name` other than `geoarrow.wkb` or
  `sedona.raster` (for example `geoarrow.point` or an out-of-tree plugin UDT).
  SedonaDB preserves `(extension_name, storage_type, extension_metadata)`
  verbatim without attempting to parse the metadata, so unrecognized extension
  columns can still be read, displayed under their real extension name, and
  matched by custom kernels without modifying `sedona-schema`.

Because `Wkb`, `WkbLarge`, and `WkbView` all carry WKB bytes under the
same `geoarrow.wkb` extension name, spatial kernels accept all three
interchangeably without forcing upfront casts. When exporting to external
libraries that do not yet support view, dictionary, or run-end encodings (or
EWKB type-code flags), `SD_SimplifyStorage` normalizes storage to plain
`Binary` / `Utf8` and standard ISO WKB.

### Sentinel constants (`WKB_*` and `RASTER`)

`sedona_schema::datatypes` exposes sentinel constants and `LazyLock` static
values so kernels can write concise return types and signatures without
repeating `SedonaType::Wkb(Edges::..., Crs::...)`:

| Group | Sentinels | Edges | CRS |
| --- | --- | --- | --- |
| Geometry | `WKB_GEOMETRY`, `WKB_LARGE_GEOMETRY`, `WKB_VIEW_GEOMETRY` | `Planar` | `None` |
| Geography (CRS-less) | `WKB_GEOGRAPHY`, `WKB_LARGE_GEOGRAPHY`, `WKB_VIEW_GEOGRAPHY` | `Spherical` | `None` |
| Geography (WGS84) | `WKB_GEOGRAPHY_WGS84`, `WKB_LARGE_GEOGRAPHY_WGS84`, `WKB_VIEW_GEOGRAPHY_WGS84` | `Spherical` | `OGC:CRS84` |
| Item-CRS geometry | `WKB_GEOMETRY_ITEM_CRS`, `WKB_LARGE_GEOMETRY_ITEM_CRS`, `WKB_VIEW_GEOMETRY_ITEM_CRS` | `Planar` | Per-row (`Utf8View`) |
| Item-CRS geography | `WKB_GEOGRAPHY_ITEM_CRS`, `WKB_LARGE_GEOGRAPHY_ITEM_CRS`, `WKB_VIEW_GEOGRAPHY_ITEM_CRS` | `Spherical` | Per-row (`Utf8View`) |
| Raster | `RASTER` | — | Per-raster (`crs` field) |

Using CRS-less sentinels such as `WKB_GEOMETRY` or `WKB_GEOGRAPHY` as a
kernel's output type works directly with `ArgMatcher::match_args()`, which
automatically copies the reconciled input CRS onto the returned WKB type.
Constructors with no spatial input (such as `ST_GeogPoint` and
`ST_GeogFromWKT`) use the `*_WGS84` sentinels to attach `OGC:CRS84` by default.

## Row-level CRS: `ItemCRS`

`ItemCRS` is **not** a separate `SedonaType` enum variant. Instead,
`SedonaType::new_item_crs(&item)` constructs a `SedonaType::Arrow` struct with
a fixed two-field shape:

```
Struct(
    item: Wkb | WkbLarge | WkbView (with column-level CRS stripped),
    crs:  Utf8View (nullable; NULL means no CRS)
)
```

Key rules for `ItemCRS`:

- **Only WKB vector types can be wrapped.** Calling `new_item_crs` on a
  non-WKB type returns an error, and any column-level CRS on `item` is stripped
  so a value never carries both column-level and row-level CRS at once.
- **Strict field-type check.** `SedonaType::is_item_crs()` verifies that the
  struct has exactly two fields named `item` and `crs` **and** that `crs` has
  type `Utf8View`. A struct with the same field names but a `Utf8` or `Int64`
  `crs` field is treated as an ordinary struct rather than an `ItemCRS` column.
- **Where it arises.** `ItemCRS` is produced by `ST_GeomFromEWKT` and
  `ST_GeomFromEWKB`, by `ST_SetCRS` / `ST_SetSRID` / `ST_Transform` and
  SRID-accepting constructors when the CRS argument is a column instead of a
  constant scalar, and by `GEOMETRY(ANY)` / `GEOGRAPHY(ANY)` type declarations.
- **Automatic function support.** Most scalar and aggregate kernels support
  `ItemCRS` through `ItemCrsKernel` and `ItemCrsSedonaAccumulator` wrappers,
  which unwrap `item` for the inner kernel, check CRS compatibility per row (or
  per group) at execution time, and re-wrap spatial results with the propagated
  CRS.

## Raster storage schema

`SedonaType::Raster` uses Arrow extension name `sedona.raster` with no
extension metadata and a fixed five-field Arrow `Struct` layout:

- `crs: Utf8View` (nullable) — per-raster CRS string (authority code, PROJJSON,
  or WKT). Rasters never have a column-level CRS.
- `transform: List<Float64>` — 6-element GDAL GeoTransform
  `[origin_x, scale_x, skew_x, origin_y, skew_y, scale_y]`.
- `spatial_dims: List<Utf8View>` — spatial axis names (currently `["x", "y"]`).
- `spatial_shape: List<Int64>` — visible spatial extent matching `spatial_dims`
  (currently `[width, height]`).
- `bands: List<Struct<...>>` (nullable) — N-dimensional bands, each carrying
  `name`, `dim_names`, `source_shape`, `data_type` (`UInt32` discriminant of
  `BandDataType`: 8/16/32/64-bit signed/unsigned integers and 32/64-bit
  floats), `nodata`, nullable `view` (a list of `(source_axis, start, step,
  steps)` descriptors where `NULL` means the identity view), nullable `codecs`
  (a JSON list of Zarr v3 codecs that decode the band's chunk), nullable `chunk`
  (where its encoded bytes are: `uri`, `offset`, `size`, `content_type`,
  `checksum`, and `inline`), nullable `fill_value` (the value of elements the
  chunk does not hold), and `data` (`BinaryView`, the decoded pixels; empty for
  a band that has not been loaded).

## Logical argument types: `ArgMatcher`

Because Arrow represents one logical concept with multiple physical types and
DataFusion's built-in `Signature` does not inspect Arrow extension metadata,
SedonaDB defines function signatures with `ArgMatcher` — a sequence of
`TypeMatcher` predicates paired with an output `SedonaType`. In practice, these
matchers are the data-type vocabulary of SedonaDB's SQL functions:

| Matcher | Matches | `type_if_null()` |
| --- | --- | --- |
| `is_geometry()` | `Wkb`, `WkbLarge`, or `WkbView` with `Edges::Planar` (any CRS) | `WKB_GEOMETRY` |
| `is_geography()` | `Wkb`, `WkbLarge`, or `WkbView` with `Edges::Spherical` (any CRS) | `WKB_GEOGRAPHY` |
| `is_geometry_or_geography()` | Any `Wkb`, `WkbLarge`, or `WkbView` (planar or spherical, any CRS) | `None` |
| `is_raster()` | `SedonaType::Raster` | `RASTER` |
| `is_item_crs()` | Any struct satisfying `is_item_crs()` (shape only; prefer `is_item_crs_of` for inputs) | `None` |
| `is_item_crs_of(inner)` | `is_item_crs()` whose unwrapped `item` matches `inner` | `None` |
| `is_extension(name)` | `SedonaType::UnrecognizedExtension` with matching `extension_name` | `None` |
| `is_string()` | `Utf8`, `Utf8View`, `LargeUtf8` | `Utf8` |
| `is_binary()` | `Binary`, `LargeBinary`, `BinaryView` (plain Arrow only, not `geoarrow.wkb`) | `Binary` |
| `is_boolean()` | `Boolean` | `Boolean` |
| `is_integer()` | Any Arrow integer (`Int8`–`Int64`, `UInt8`–`UInt64`) | `Int64` |
| `is_numeric()` | Any Arrow numeric type (integers, floats, decimals) | `Float64` |
| `is_list_of(item)` | `List`, `LargeList`, `ListView`, `LargeListView`, `FixedSizeList` whose element `DataType` matches `item` | `List<item.type_if_null()>` |
| `is_null()` | `SedonaType::Arrow(DataType::Null)` | `None` |
| `is_arrow(data_type)` | Exact `SedonaType::Arrow(data_type)` | `Arrow(data_type)` |
| `is_exact(sedona_type)` | `SedonaType::match_signature()` (ignores CRS on WKB; exact on Arrow and extensions) | `sedona_type` |
| `is_any()` | Any `SedonaType` | `None` |
| `optional(matcher)` | Makes `matcher` skippable when absent or non-matching | Delegates to `matcher` |
| `or(matchers)` | Succeeds if any inner matcher matches | `None` |

### What `ArgMatcher::match_args()` does beyond type matching

Matching an argument list with `ArgMatcher::match_args()` handles three
cross-cutting rules consistently across kernels:

1. **Literal `NULL` arguments match any `TypeMatcher`.** In `matches()`, an
   untyped `Arrow(DataType::Null)` argument satisfies any matcher so SQL calls
   like `ST_Area(NULL)` or unbound parameters still resolve to a kernel.
   Kernels that need concrete storage types for `NULL` inputs can call
   `ArgMatcher::types_if_null()`, which substitutes each matcher's
   `type_if_null()`.
2. **Column-level CRS compatibility is checked automatically.** All arguments
   matching `is_geometry_or_geography()` must have equal CRSes under
   [SedonaDB's CRS equality rule](crs.md#equality-how-sedonadb-compares-two-crses);
   otherwise `match_args()` returns a planning error (`Mismatched CRS
   arguments`).
3. **Output CRS is propagated automatically.** If the matcher's `out_type` is a
   WKB variant (`Wkb`, `WkbLarge`, or `WkbView`), `match_args()` attaches the
   matched input CRS to it via `with_crs()`.

## Internals / design

- **Arrow extension metadata is the wire contract.** `ExtensionType` in
  `sedona-schema` wraps and unwraps Arrow's standard `ARROW:extension:name` and
  `ARROW:extension:metadata` field keys. Because `arrow-rs`'s `DataType` does
  not carry field metadata, `SedonaScalarUDF` translates `Field`s into
  `SedonaType`s at the DataFusion `return_field_from_args()` /
  `invoke_with_args()` boundary, and converts the return `SedonaType` back to a
  `Field`. Using standard GeoArrow extension metadata keeps zero-copy interop
  with `geoarrow-rs`, `geoarrow-c`, and Arrow C Data Interface FFI.
- **Reverse-order kernel dispatch.** A `SedonaScalarUDF` holds a list of
  `SedonaScalarKernel` implementations and resolves them in **reverse order**,
  dispatching to the first kernel whose `return_type_from_args_and_scalars()`
  returns `Ok(Some(out_type))`. This lets later-registered extension crates
  (such as `sedona-geos`, `sedona-tg`, `sedona-s2geography`, or out-of-tree
  plugins) override fallback kernels or add overloads (like spherical geography
  implementations) for the same SQL function name. It is also why
  `ItemCrsKernel::wrap_impl()` places the `ItemCRS` wrapper kernels *before*
  the plain kernels: plain inputs match first, and `ItemCRS` wrappers only run
  when at least one argument is an `ItemCRS` struct.
- **Extensible UDTs without a central registry.** Because
  `SedonaType::UnrecognizedExtension` carries an arbitrary extension triple and
  `ArgMatcher::is_extension("...")` dispatches on its name, an external crate
  can introduce a new Arrow extension type with full type discrimination and
  readable schema output without adding variants to `sedona-schema`.

## See also

- [Coordinate Reference Systems](crs.md) — CRS forms, verbatim preservation,
  column-level vs. row-level CRS, and equality rules.
- [Geography and Edges](geography.md) — planar vs. spherical edge
  interpolation, geographic parameters, and CRS validation errors.
- [Working with SQL in SedonaDB](../working-with-sql-sedonadb.md) — SQL
  comparison restrictions and array syntax for spatial types.
