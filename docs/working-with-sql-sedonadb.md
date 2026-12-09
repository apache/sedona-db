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

# Working with SQL in SedonaDB

This page details several nuances of using SQL in SedonaDB.

## Geometry Comparison and Equality

Geometry and geography values require explicit comparison semantics. SQL
comparison operators (`=`, `<>`, `<`, `<=`, `>`, `>=`, and
`IS [NOT] DISTINCT FROM`) reject these types. This also applies to equality
joins, `IN`, `BETWEEN`, `ANY`/`ALL`, and the implicit comparisons in simple
`CASE`, `NULLIF`, `LEAST`, and `GREATEST` expressions.

Choose the operation that expresses your intent:

- Use `ST_Equals(a, b)` for spatial equality.
- Use `ST_AsBinary(a) = ST_AsBinary(b)` for exact WKB byte equality.
  Binary comparisons distinguish different encodings of the same shape and
  do not compare column CRS metadata.
- Use `ST_AsBinary(geom)` as the key for WKB byte ordering or deduplication.
- Use `SD_Order(geom)` for a spatial ordering key. With S2 enabled,
  `ORDER BY geom` uses this key automatically.

Operations that implicitly group or deduplicate geometry values also require
explicit keys: `GROUP BY`, `SELECT DISTINCT`, `DISTINCT ON`, distinct
aggregates, window `PARTITION BY`, and `UNION`, `INTERSECT`, and `EXCEPT`.
`INTERSECT ALL` and `EXCEPT ALL` still compare values and have the same
restriction. `UNION ALL` remains supported. For example:

```sql
SELECT ARRAY_AGG(
    DISTINCT ST_AsBinary(geom)
    ORDER BY ST_AsBinary(geom)
)
FROM features;
```

The resulting array contains binary values. Convert the values back to
geometry explicitly if needed, supplying the appropriate CRS.

`MIN(geom)` and `MAX(geom)` are also rejected. Use `MIN(ST_AsBinary(geom))`
for the minimum WKB bytes, or select a geometry with an explicit spatial
ordering:

```sql
SELECT geom FROM features ORDER BY SD_Order(geom), id LIMIT 1;
```

Spatial ordering keys can be shared by different geometries. For pagination,
use the same keys in both the filter and `ORDER BY`, including a unique
tie-breaker. For non-null geometry and ID columns, a subsequent page can use
parameters `$1` (the last spatial key) and `$2` (the last ID):

```sql
SELECT *
FROM features
WHERE SD_Order(geom) > $1
   OR (SD_Order(geom) = $1 AND id > $2)
ORDER BY SD_Order(geom), id
LIMIT 100;
```

Null checks (`geom IS NULL`, `geom IS NOT NULL`), numeric comparisons such as
`ST_X(geom) > 0`, and spatial predicates remain supported.

## Creating Arrays of Spatial Types in SQL

When constructing an array of spatial objects (like `ST_POINT`) in SedonaDB, you must use bracket notation `[...]` instead of the standard `ARRAY()` function.

### The Incorrect Method: `ARRAY()`

Attempting to use the `ARRAY()` function to create an array of spatial types is not supported and results in a planning error. SedonaDB does not recognize `ARRAY` as a valid function for this operation.

```python title="Example (Fails)"
>>> sd.sql("SELECT ARRAY(ST_POINT(1,2), ST_POINT(3,4))")
...
Error during planning: Invalid function 'array'
```

### The Correct Method: Brackets

To correctly build an array, enclose your comma-separated spatial objects in **square brackets `[]`**. This syntax
successfully creates a list that contains the spatial data structures.

```python title="Example (Works)"
>>> sd.sql("SELECT [ST_POINT(1,2), ST_POINT(3,4)]").show()
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│            make_array(st_point(Int64(1),Int64(2)),st_point(Int64(3),Int64(4)))           │
│                                           list                                           │
╞══════════════════════════════════════════════════════════════════════════════════════════╡
│ [0101000000000000000000f03f0000000000000040, 010100000000000000000008400000000000001040] │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

This approach correctly instructs SedonaDB to construct an array containing the two `ST_POINT` objects.

## Integer and Decimal Arguments to Double-Precision Functions

Some functions require a double-precision (`Float64`) numeric argument, for example because the library implementing them only works with doubles. Integer and decimal values passed in such a position are cast to `Float64` for you when the query is planned, so `1` or `CAST(1.5 AS DECIMAL(10, 2))` work where `1.5` does, and `EXPLAIN` shows the cast. This only happens when no implementation of the function accepts the argument as given, and it never applies to non-numeric arguments. A decimal with more than about 15 significant digits loses precision when it becomes a double, which is the same precision coordinates themselves have.

## Temporary Views Not Supported in SQL

SedonaDB does not support the `CREATE TEMP VIEW` or `CREATE TEMPORARY VIEW` SQL commands. Executing these statements results in an error.

Attempting to create a temporary view directly with `sd.sql()` fails, as shown below.

```python title="Unsupported Example"
>>> sd.sql("CREATE TEMP VIEW b AS SELECT * FROM '/path/to/building.parquet'")
Traceback (most recent call last):
  ...
sedonadb._lib.SedonaError: Temporary views not supported
```

### Recommended View Alternative

The correct way to create a view is to load your data and use `to_view()`.

This approach provides the same functionality and is the standard practice in Spark-based environments.

```python title="Working Example"
# Step 1: Load your data into a DataFrame first
>>> building_df = sd.read_parquet("/path/to/building.parquet")

# Step 2: Register the DataFrame as a temporary view
>>> building_df.to_view("b")

# Step 3: You can now successfully query the view using SQL
>>> sd.sql("SELECT * FROM b LIMIT 5").show()
```

## Reading Files Directly in SQL

You can query a file directly in a `FROM` clause by quoting its path or URL, with no separate `read_*` call. This works for Parquet out of the box:

```python
>>> sd.sql("SELECT * FROM '/path/to/buildings.parquet' LIMIT 5").show()
```

The common single-file OGR formats (`.fgb`, `.gpkg`, `.shp`, `.geojson`) are auto-registered on each connection, so their file URLs resolve the same way. Reading them requires `pyogrio` to be installed — if it isn't, you get a clear error at read time. This behavior is **experimental** and may change:

```python
>>> sd.sql("SELECT * FROM 'file:///path/to/roads.fgb'").show()
```

The geometry column name is set by the underlying OGR driver, not by SedonaDB: FlatGeobuf, GeoJSON, and Shapefile expose an unnamed geometry field, which reads back as `wkb_geometry`, whereas GeoPackage carries its stored geometry-column name (for example `geom`).
