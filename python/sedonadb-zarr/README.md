<!--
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

# sedonadb-zarr

Zarr support for [SedonaDB](https://sedona.apache.org/) as an opt-in plugin package. Reads Zarr v3 groups (with sharding, vlen-utf8 dims, etc.) as a column of N-D rasters:

```python
import sedona.db
from sedonadb_zarr import ZarrExtension

sd = sedona.db.connect()
sd.register(ZarrExtension())
sd.read("file:///path/to/foo.zarr").show()
```

By default each Zarr group is one raster row with one band per array. Pass
`options={"tile": True}` to emit one row per inner chunk instead. For arrays
stored with the `sharding_indexed` codec, tiled rows are inner chunks rather
than shards. Edge tiles are clipped to the array extent, excluding stored fill
padding. Full-array materialization and rectangular raster views load and
assemble only the intersecting chunks. Full-group reads allow arrays with
different chunk grids when their spatial dimensions have matching extents.

The main `sedonadb` package does not bundle Zarr support — applications that don't import `sedonadb_zarr` pay no runtime cost.

## Architecture

A maturin-built mixed Rust/Python package. The Rust side is a thin PyO3 shim around `sedona-raster-zarr` exposing `PyZarrChunkReader` (implementing `__arrow_c_stream__`).
