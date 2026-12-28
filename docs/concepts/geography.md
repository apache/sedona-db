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

# Geography and Edges

A geometry and a geography store the exact same WKB coordinates, but SedonaDB
interprets the **edges** connecting consecutive vertices differently. That
choice — flat straight lines on a plane versus great-circle arcs on a sphere —
governs predicates, measurements, spatial joins, and which Coordinate Reference
Systems (CRSes) a column is allowed to carry.

This page explains how SedonaDB distinguishes **planar** and **spherical**
edges, how to create and convert between `geometry` and `geography`, how
geography interacts with CRS geographic parameters, and why assigning a
projected CRS to a geography raises an error.

## Planar vs. spherical edges

Vector spatial data in SedonaDB carries an edge interpolation mode alongside
its CRS:

- **Geometry (planar edges)** treats coordinates as points on a 2D Cartesian
  plane and connects consecutive vertices with straight Euclidean line
  segments. Distance, length, and area are computed in the linear or angular
  units of the column's CRS — if the coordinates are in degrees (for example
  `EPSG:4326`), planar `ST_Distance` returns degrees and `ST_Area` returns
  square degrees, not meters.
- **Geography (spherical edges)** treats coordinates as `(longitude, latitude)`
  degrees on a sphere and connects consecutive vertices with shortest
  great-circle (geodesic) arcs. Distance, length, and `ST_DWithin` thresholds
  are in **meters**, and `ST_Area` returns **square meters**.

This difference changes both measurements and spatial relationships:

- **Curved vs. straight paths.** Between `(-10, 50)` and `(10, 50)`, a planar
  line stays at latitude 50°, whereas a spherical edge follows the great circle
  northward to roughly latitude 50.4° at the midpoint. A point at `(0, 50.2)`
  lies on opposite sides of the two edges.
- **Antimeridian and poles.** A spherical edge from `(170, 60)` to `(-175, 60)`
  takes the short path across the ±180° antimeridian rather than wrapping the
  long way across the globe.
- **No implicit mixing.** `geometry` and `geography` are distinct logical
  types. Passing one of each to a binary operation such as `ST_Intersects` or
  `ST_Distance` fails at planning time with a no-matching-kernel error; convert
  one side explicitly so both share an edge model.
- **Structural functions accept both.** Functions that inspect coordinates or
  WKB structure without interpreting edges accept either `geometry` or
  `geography`: accessors and formatters (`ST_X`, `ST_Y`, `ST_AsText`,
  `ST_AsBinary`) return scalar or plain binary values (dropping edges and CRS),
  while spatial-returning functions (`ST_FlipCoordinates`, `ST_Force2D`)
  preserve the input's edges and CRS.

When SedonaDB is built with the `s2geography` feature enabled, spherical
operations are executed by `s2geography` / `s2geometry`, and spatial joins on
geography columns (`ST_Intersects`, `ST_Contains`, `ST_Within`, `ST_Equals`,
and `ST_DWithin`) use a geography-aware spatial index that handles longitude
wraparound at ±180°.

## Creating and converting between geometry and geography

### Constructors and default CRSes

Geometry and geography constructors differ in their default CRS when no SRID or
CRS argument is given:

```sql
-- Geometry constructors default to no CRS
SELECT ST_CRS(ST_Point(-122.35, 47.62));
-- => NULL

-- Geography constructors default to OGC:CRS84 (WGS84 lon/lat)
SELECT ST_CRS(ST_GeogPoint(-122.35, 47.62));
-- => OGC:CRS84
```

`ST_GeogPoint`, `ST_GeogFromWKT` (alias `ST_GeogFromText`), and
`ST_GeogFromWKB` all default to `OGC:CRS84`. Passing an explicit SRID or CRS
overrides that default and validates that it is a geographic CRS:

```sql
SELECT ST_GeogFromWKT('POINT (-122.35 47.62)', 4269);
```

### SQL type declarations

In `CREATE TABLE` and `CAST` expressions, SedonaDB's SQL type planner accepts
optional CRS and edge modifiers:

- `GEOMETRY` (defaults to `OGC:CRS84`), `GEOMETRY('EPSG:3857')`, and
  `GEOMETRY(ANY)` (row-level CRS).
- `GEOGRAPHY` (defaults to `OGC:CRS84` with spherical edges),
  `GEOGRAPHY('EPSG:4269')`, `GEOGRAPHY('EPSG:4269', spherical)`, and
  `GEOGRAPHY(ANY)` (row-level CRS).

`GEOGRAPHY` currently accepts only `spherical` as its second modifier; any
other value (such as `planar` or `rhumb`) fails at planning time.

### Metadata-only conversion vs. tessellation

SedonaDB provides two families of functions for converting between `geometry`
and `geography`, depending on whether vertices should stay untouched or edges
should be densified:

- **`ST_ToGeography(geom)` / `ST_ToGeometry(geog)`** change only the edge
  interpretation metadata and keep every vertex coordinate and the existing CRS
  as-is. Use these for points, short edges, or when re-tagging data that was
  already stored as lon/lat.
- **`ST_TessellateGeog(geom, tolerance)` / `ST_TessellateGeom(geog, tolerance)`**
  insert vertices along edges so that the converted line segments or spherical
  arcs stay within `tolerance` meters of the original edge shape. Use these
  when converting long lines or large polygons between planar and spherical
  models. When a geography edge crosses the antimeridian, `ST_TessellateGeom`
  wraps output longitudes past ±180° to keep the planar geometry continuous.

## How geography interacts with CRS geographic parameters

Because spherical edge math treats coordinates as degrees on a sphere, a
projected CRS (whose coordinates are in meters or feet on a flat projection) is
not valid for a `geography` column. SedonaDB checks whether a CRS is suitable
for geography — and derives its spherical radius in meters — through the
`geographic_params()` method on the CRS definition, without calling PROJ.

How `geographic_params()` resolves depends on which of the
[three CRS forms](crs.md#the-three-forms-of-a-crs) you supply:

- **Authority code.** Because the core schema crate (`sedona-schema`) is
  PROJ-free, it recognizes a curated set of geographic authority codes directly:
  - `OGC:CRS84` / `EPSG:4326` (WGS84): spherical radius `6371010.0` m
    (`S2Earth::RadiusMeters()`, kept constant so results do not drift across
    datum-ensemble updates).
  - `OGC:CRS83` / `EPSG:4269` (NAD83 / GRS 1980): mean radius
    `(2a + b) / 3` from `a = 6378137.0` and `1/f = 298.257222101`.
  - `OGC:CRS27` / `EPSG:4267` (NAD27 / Clarke 1866): mean radius
    `(2a + b) / 3` from `a = 6378206.4` and `b = 6356583.8`.

  Any other bare `AUTHORITY:CODE` string — including projected CRSes like
  `EPSG:3857` and less common geographic EPSG codes not in this table — has no
  derived geographic parameters on its own. To attach another geographic CRS to
  a geography column, supply it as **PROJJSON** or **WKT** so its ellipsoid is
  self-describing.
- **PROJJSON.** Must declare `"type": "GeographicCRS"` and carry an
  `ellipsoid` object under `datum` or `datum_ensemble`. A spherical ellipsoid
  with `"radius"` uses that value directly (for example, planetary CRSes such
  as Mars `IAU:49900`); an oblate ellipsoid computes the mean spherical radius
  `(2a + b) / 3` from `"semi_major_axis"` plus either `"inverse_flattening"` or
  `"semi_minor_axis"`. A `"ProjectedCRS"` (or an object without `"type"`)
  returns no geographic parameters; a `"GeographicCRS"` with a missing or
  malformed ellipsoid raises an error.
- **WKT (WKT1 / WKT2).** If the top-level authority code matches one of the
  curated codes above, that stable radius is used. Otherwise, when the root CRS
  keyword is geographic (`GEOGCS`, `GEOGCRS`, `GEODCRS`, or `GEODETICCRS`), the
  in-crate WKT parser reads the `ELLIPSOID` / `SPHEROID` parameters (`a` and
  `1/f`, treating `1/f = 0` as a sphere of radius `a` and otherwise computing
  `(2a + b) / 3`). Projected roots such as `PROJCS` or `PROJCRS` always return
  no geographic parameters, even though they nest a base geographic CRS.

Note on spherical radius usage: `GeographicCrsParams` currently serves both as
the geographic-CRS validation gate and as the schema-level home for radius
parameters. Current `s2geography` scalar kernels (`ST_Distance`, `ST_Area`,
`ST_Length`, `ST_DWithin`, etc.) evaluate measurements using S2's standard
Earth radius (`6371010.0` m).

## Errors when assigning a non-geographic CRS to geography

Whenever you attach a non-geographic CRS (or an unrecognized authority code
without ellipsoid metadata) to a `geography` value, SedonaDB rejects it rather
than silently running spherical math on projected coordinates.

This check runs across the entry points that assign or validate a geography
CRS:

- **Checked at planning time** (for a constant/column-level CRS):
  - `ST_SetCRS(geog, crs)` and `ST_SetSRID(geog, srid)`
  - Geography constructors with an explicit CRS/SRID (`ST_GeogPoint`,
    `ST_GeogFromWKT`, `ST_GeogFromWKB`)
  - `ST_ToGeography(geom)` when the input geometry has a non-geographic
    column-level CRS
  - SQL type declarations and casts such as `GEOGRAPHY('EPSG:3857')` or
    `CAST(expr AS GEOGRAPHY('EPSG:3857'))`
- **Checked at execution time**:
  - `ST_Transform(geog, target_crs)` when `target_crs` is non-geographic (both
    for constant and column CRS arguments; its return-type planning does not
    run the geographic-CRS check)
  - Row-level (`ItemCRS`) CRS arguments passed as a column to `ST_SetCRS`,
    `ST_SetSRID`, or SRID-accepting constructors

For a column-level CRS checked via `validate_crs_for_type` (such as
`ST_SetCRS`), SedonaDB reports:

```sql
SELECT ST_SetCRS(ST_GeogPoint(-122.35, 47.62), 'EPSG:3857');
```

```
Error during planning: Can't assign non-geographic CRS epsg:3857 to column of type Wkb(Spherical)
```

For a **row-level** (`ItemCRS`) CRS — when the CRS argument is a column rather
than a constant — the check runs per row during execution:

```
Execution error: Can't assign non-geographic CRS item EPSG:3857 to column of type Wkb(Spherical)
```

A few subtleties to keep in mind:

- **Geometry accepts any CRS.** Assigning a geographic CRS such as `EPSG:4326`
  to a `geometry` column is always valid; it keeps planar edge semantics. The
  restriction is one-way: only `geography` rejects non-geographic CRSes.
- **Unset CRS (`NULL` / SRID `0`) is currently allowed on geography.** Clearing
  a CRS with `ST_SetSRID(geog, 0)` or calling `ST_ToGeography` on a CRS-less
  geometry succeeds today, though geographies should normally carry an explicit
  geographic CRS and this allowance may tighten in the future.
- **How to move between projected geometry and geography.** To turn a projected
  geometry into a geography, reproject it to lon/lat first and then switch
  edges:

  ```sql
  SELECT ST_ToGeography(ST_Transform(geom, 'OGC:CRS84')) FROM projected_table;
  ```

  In the other direction, `ST_Transform(geog, 'EPSG:3857')` fails because
  `ST_Transform` preserves spherical edges while trying to assign a projected
  CRS. Convert to planar geometry first (or tessellate if edges are long):

  ```sql
  SELECT ST_Transform(ST_ToGeometry(geog), 'EPSG:3857') FROM geog_table;
  ```

## Internals / design

- **`Edges` is a parameter on the physical WKB type.** In `sedona-geometry`,
  `Edges` is a `#[non_exhaustive]` enum with `Planar` and `Spherical` variants.
  `SedonaType::Wkb(Edges, Crs)` (along with `WkbLarge` and `WkbView`) carries
  `Edges` as part of the type rather than duplicating the WKB storage variants.
  Structural kernels can match both with `ArgMatcher::is_geometry_or_geography()`,
  while edge-sensitive kernels dispatch separately via `ArgMatcher::is_geometry()`
  and `ArgMatcher::is_geography()`.
- **GeoArrow and Parquet mapping.** In GeoArrow `ARROW:extension:metadata`,
  `Edges::Planar` omits the `"edges"` key (matching the GeoArrow default), and
  `Edges::Spherical` serializes as `"edges":"spherical"`. When reading or
  writing Parquet native `GEOMETRY` / `GEOGRAPHY` logical types (or GeoParquet
  metadata), `GEOMETRY` maps to `Edges::Planar` and `GEOGRAPHY` with an unset
  or `SPHERICAL` algorithm maps to `Edges::Spherical`. Ellipsoidal edge
  algorithms (`VINCENTY`, `ANDOYER`, `THOMAS`, `KARNEY`) are not yet supported
  and fail deserialization with an unsupported edges error.
- **Validation stays PROJ-free.** Both `validate_crs_for_type` (column-level)
  and `validate_crs_array_for_type` (row-level) live in `sedona-functions` and
  rely purely on `sedona-schema`'s `geographic_params()`, matching the same
  PROJ-free core design described in [Coordinate Reference Systems](crs.md#internals-design).

## See also

- [Coordinate Reference Systems](crs.md) — CRS representations, verbatim
  preservation, column-level vs. row-level CRS, and CRS equality.
- [Data Types](data-types.md) — how `SedonaType`, `WKB_*` sentinels, `ItemCRS`,
  `Raster`, and `ArgMatcher` fit together.
