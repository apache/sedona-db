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
# Python API Reference

## Query a DataFrame from SQL

Use the same connection to create a DataFrame and query its view. For example,
build points with the connection's spatial functions, then select their
coordinates using a named SQL parameter.

```python
import sedonadb

sd = sedonadb.connect()
rows = sd.sql("SELECT * FROM (VALUES (1, 2), (3, 4)) AS t(x, y)")
points = rows.select(geom=sd.funcs.st_point(rows.x, rows.y))
points.to_view("points")
query = sd.sql(
    "SELECT ST_Y(geom) AS y FROM points WHERE ST_X(geom) > $min_x",
    params={"min_x": 1},
)
assert query.to_arrow_table()["y"].to_pylist() == [4.0]
```

[`to_view()`][sedonadb.dataframe.DataFrame.to_view] registers the query
plan. Use [`to_memtable()`][sedonadb.dataframe.DataFrame.to_memtable] when
you want to execute the plan once and reuse its result in memory.

## API

::: sedonadb.context

::: sedonadb.dataframe

::: sedonadb.testing

::: sedonadb.raster

::: sedonadb.raster_testing

::: sedonadb.dbapi

::: sedonadb.udf
