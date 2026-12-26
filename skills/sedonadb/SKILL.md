---
name: sedonadb
description: Use when writing or debugging Apache SedonaDB Python DataFrame or spatial SQL queries, including GeoParquet reads, spatial predicates, and Arrow results. Targets the in-process engine.
---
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

# SedonaDB Python and spatial SQL

Use the project's existing SedonaDB context when one is available. A view
registered in one context cannot be queried from a fresh connection.

## Start with the data

- Read GeoParquet with `sd.read_parquet(path)` or wrap an existing Arrow table
  or GeoDataFrame with `sd.create_data_frame(data)`.
- Check `df.schema` for column names, geometry types and coordinate reference
  systems (CRS). Use `df.head(5).show()` for a small preview.
- Use `df["name"]` to refer to a column, especially if its name is also a
  DataFrame method. Use `sd.funcs` for spatial expressions. Keep filtering
  and projection in the query before converting results to Python.

## Combine DataFrame expressions and SQL

This example uses Cartesian coordinates in the same units as the radius.
The point at (3, 4) is exactly on the boundary and must be included.

```python
import sedonadb

sd = sedonadb.connect()
sites = sd.sql("SELECT * FROM (VALUES (1, 0, 0), (2, 3, 4), (3, 6, 0)) AS t(id, x, y)")
f = sd.funcs
points = sites.select("id", geom=f.st_point(sites.x, sites.y))
points.to_view("sites")

nearby = sd.sql(
    "SELECT id FROM sites WHERE ST_Distance(geom, ST_Point(0, 0)) <= $radius ORDER BY id",
    params={"radius": 5},
)
assert nearby.to_arrow_table()["id"].to_pylist() == [1, 2]
```

Bind values with `params`. For a DataFrame-only query, reuse the same
expressions without registering a view.

```python
distance = f.st_distance(points.geom, f.st_point(0, 0))
result = points.filter(distance <= 5).select("id").sort("id")
assert result.to_arrow_table().equals(nearby.to_arrow_table())
```

## Check spatial semantics and execution

- For planar geometry, distances use coordinate units. For a distance in
  metres, transform both operands to an appropriate projected CRS in metres.
  `ST_SetSRID` labels coordinates and `ST_Transform` changes them.
- For spatial joins, alias both inputs and qualify columns. Test a point
  inside, on the boundary and outside before choosing between
  `ST_Contains` and `ST_Covers`.
- Inspect the plan with `result.explain().show()`. A view stores a query
  plan. Use `to_memtable()` to materialize a reusable result that fits in
  memory, or iterate over `to_arrow_reader()` for batches.

Check the [Python API](../../docs/reference/python.md) and the
[SQL function sources](../../docs/reference/sql/) for the target revision.
