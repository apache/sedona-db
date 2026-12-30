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

# Release Notes

## SedonaDB 0.7.0

### Breaking Changes

Raster support is experimental, and this release changes how a raster points at pixels stored outside it. These have no deprecation period:

* **Saved rasters:** a band's `outdb_uri` and `outdb_format` are replaced by `codecs`, `chunk` and `fill_value`. Raster columns saved by an earlier version can't be read; create them again from their source.
* **`Raster.lazy(format=...)`:** formats such as `"tif"` and `"gdal"` no longer work. Leave `format` out to read band 1 through GDAL, or pass `codecs`, for example `codecs='[{"name":"sedona.gdal","configuration":{"band":2}}]'`.
* **`RasterLoader`:** `supports_format()` and `load()` are no longer called. Return the codec's name from `name()`, and implement `decode(request, data)`, which gets one band's encoded bytes. SedonaDB now does the reading.
* **`ZarrExtension(io_concurrency=...)`:** removed. Use `SET sedona.raster.fetch_concurrency = 32`, which applies to every raster read in the session.
* **Files read through GDAL (`RS_FromPath`):** SedonaDB now reads the whole file and passes its bytes to GDAL. Files that need another file beside them, and paths that are not a plain file or object URL, can no longer be loaded: VRTs with relative sources, ENVI files, NetCDF subdatasets, `/vsizip/` and `/vsicurl/` paths, and URLs with a query string, such as signed URLs.

## SedonaDB 0.6.0

### Highlights

* Expanded GeoPandas-compatible API (sedonadb-geopandas): sjoin, sjoin_nearest, overlay, clip, explode, merge, concat, groupby, file and Arrow IO, and most GeoSeries properties and methods
* GEOMETRY and GEOGRAPHY types in SQL (CREATE TABLE, CAST)
* Spatial ordering: ORDER BY on a geometry column sorts by SD_Order, and comparisons of geometry values must be written explicitly
* GeoTIFF files (.tif, .tiff) readable as tables, as one lazy out-of-database raster per file or one per GDAL block
* New raster functions: RS_LazyTile, RS_Stack_Aggr
* Raster band codec model (standard, sedona.gdal, and sedona.zarr codecs) and concurrent out-of-database raster reads under one shared I/O budget
* New spatial functions: ST_Geometries, ST_ForceCollection, ST_ShiftLongitude, ST_RelateMatch, ST_IsPolygonCW, ST_IsPolygonCCW, ST_GeomFromGeoHash, ST_PointFromGeoHash
* Geometry support for ST_ClosestPoint, ST_ShortestLine, and ST_LongestLine
* ST_AsText precision argument; WKT reading and writing moved to geoarrow-c
* GEOS-backed ST_Union_Agg, ST_Intersection_Agg, and planar ST_Buffer
* ST_KNN can return ties
* GPU spatial join: OptiX ray-tracing engine for polygon-polygon relate and GeometryCollection support
* Python: item-wise UDFs, DataFrame.item(), an opt-out for PROJ/GDAL auto-configuration, a typed package, and smaller wheels
* R: s2geography enabled by default, runtime GDAL and PROJ configuration, and unnest helpers
* Correctness fixes for ST_Touches, ST_Contains, and ST_Covers, and for the predicate direction of spatial joins

### Behavior Changes

* Comparison operators (`=`, `<`, ...), equality joins, GROUP BY, DISTINCT, UNION, and window PARTITION BY on geometry or geography values now fail when the query is planned; they previously compared WKB bytes. Use ST_Equals(a, b) for spatial equality, ST_AsBinary(geom) to compare or group by WKB bytes, or SD_Order(geom) for a spatial sort key. UNION ALL is unaffected. See [Geometry Comparison and Equality](working-with-sql-sedonadb.md#geometry-comparison-and-equality) (#1617)
* ORDER BY on a geometry column sorts by SD_Order in builds with s2geography enabled, which include the Python and R packages; it previously sorted by WKB bytes (#1617)
* ST_AsText and ST_AsWKT write a space after the geometry type and after each comma: `POINT (1 2)` and `LINESTRING (0 0, 1 1)` instead of `POINT(1 2)` and `LINESTRING(0 0,1 1)`. Very small and very large ordinates are written in exponent form, for example `1e-5` instead of `0.00001` (#1448)
* Planar ST_Buffer, ST_Union_Agg, and ST_Intersection_Agg return a POLYGON when the result has one part; they previously always returned a MULTIPOLYGON. ST_Union_Agg and ST_Intersection_Agg also accept input that is not polygonal, for which they previously returned NULL (#1468, #1703, #1710)
* ST_SRID and RS_SRID return 0 for a valid CRS that has no authority code; they previously raised an error (#1108)
* ST_Affine applies its coefficients in the order PostGIS uses, so calls written against the previous order return different results (#1488)
* INSERT and other DML statements run as soon as they are passed to `sd.sql()` in Python or `sd_sql()` in R; they previously ran only when the result was collected (#1682)
* The sedonadb Python package requires Python 3.10 or later (#1539)

### New Features

* feat(python/sedonadb-geopandas): Add sjoin, sjoin_nearest, overlay, and clip (#1142, #1529, #1530, #1578)
* feat(python/sedonadb-geopandas): Add merge, concat, explode, and GeoDataFrame.groupby() aggregation (#1402, #1472, #1473)
* feat(python/sedonadb-geopandas): Add GeoSeries properties, measures, binary predicates, DE-9IM relations, distance, and set operations (#1354, #1355, #1486)
* feat(python/sedonadb-geopandas): Add GeoSeries constructive methods, affine transformations, and line positions (#1487, #1490)
* feat(python/sedonadb-geopandas): Add GeoSeries union_all, delaunay_triangles, polygonize, build_area, m, to_crs, shortest_line, contains_properly, get_coordinates, and cx (#1512, #1514)
* feat(python/sedonadb-geopandas): Give GeoDataFrame the geometry methods it shares with GeoSeries (#1517)
* feat(python/sedonadb-geopandas): Add read_parquet, read_file, to_parquet, to_file, from_file, list_layers, to_arrow, from_arrow, to_feather, and read_feather (#1403, #1526, #1527)
* feat(python/sedonadb-geopandas): Add points_from_xy, GeoSeries from_xy/from_wkt/from_wkb, GeoDataFrame to_wkt/to_wkb, GeoJSON conversion, plotting, estimate_utm_crs, and show_versions (#1516, #1528)
* feat(python/sedonadb-geopandas): Add Series reductions, value counts, missing-value handling, isin, astype, where, mask, clip, between, round, abs, dropna, head, and the .str and .dt accessors (#1371, #1451, #1469, #1569)
* feat(python/sedonadb-geopandas): Add GeoDataFrame dropna, fillna, drop_duplicates, copy, assign, tail, shape, pandas' types, and reductions and summaries of columns and frames (#1470, #1563, #1570)
* feat(rust): Add spatial ordering with explicit geometry comparisons (#1617)
* feat(rust/sedona): Plan geometry and geography SQL types (#1581)
* feat(rust/sedona-functions): Add geometry support for ST_ClosestPoint, ST_ShortestLine, and ST_LongestLine (#1367)
* feat(rust/sedona-functions): Add ST_Geometries (#1445)
* feat(rust/sedona-functions): Add ST_IsPolygonCW and ST_IsPolygonCCW (#1467)
* feat(rust/sedona-functions): Add ST_ForceCollection (#1714)
* feat(rust/sedona-functions): Add ST_ShiftLongitude (#1711)
* feat(rust/sedona-functions): Add ST_RelateMatch for matching DE-9IM strings (#1715)
* feat(rust/sedona-functions): Add ST_GeomFromGeoHash and ST_PointFromGeoHash (#1712)
* feat(c/sedona-geoarrow-c): Support a precision argument in ST_AsText (#1448)
* feat(c/sedona-geos): Implement ST_Union_Agg and ST_Intersection_Agg with GEOS (#1468, #1710)
* feat(rust/sedona-spatial-join): Let ST_KNN ask for ties with a fifth argument (#1577)
* feat(rust/sedona-raster-gdal): Add the GDAL raster file format and register .tif/.tiff readers (#1586)
* feat(rust/sedona-raster-gdal): Add RS_LazyTile views (#1613)
* feat(rust/sedona-raster-functions): Add RS_Stack_Aggr (#1376)
* feat(rust/sedona-raster-functions): Make RS_EnsureLoaded a synchronous UDF (#1475)
* feat(rust/sedona-raster): Add the band codec model and standard-codec decoding (#1663)
* feat(rust/sedona-raster): Add the chunk codec interface and the sedona.gdal codec (#1667)
* feat(rust/sedona-raster-zarr): Add the sedona.zarr codec for whole-store reads (#1674)
* feat(rust/sedona-raster-zarr): Support full-array Zarr reads (#1615)
* feat(rust/sedona-raster): Key the raster chunk cache on a digest and evict an entry when its last buffer is released (#1649, #1662)
* feat(rust/sedona-raster): Abbreviate PROJJSON and WKT CRSes in raster display (#1493)
* feat(rust/sedona-geoparquet): Add a write_bbox_columns option independent of the GeoParquet version (#1492)
* feat(rust/sedona-geoparquet): Prune files using the current value of dynamic filters (#1775)
* feat(rust/sedona): Expose catalog table lookup (#1444)
* feat(rust/sedona): Project only the columns needed for table previews (#1596)
* feat(rust/sedona-schema): Add SedonaType::with_crs (#1646, #1656)
* feat(rust/sedona-geometry): Merge wraparound intervals within finite bounds (#1644)
* feat(python/sedonadb): Add item-wise Python UDFs (#1466)
* feat(python/sedonadb): Add DataFrame.item() for a query of a single value (#1579)
* feat(python/sedonadb): Add ConfigurationWarning and an opt-out for PROJ/GDAL auto-configuration (#1479)
* feat(python): Support directory-shaped formats for the pyogrio format (#1661)
* feat(r): Enable s2geography by default (#1372)
* feat(r/sedonadb): Configure GDAL and PROJ at runtime (#1449)
* feat(r): Add longer and wider unnest helpers (#1477)
* feat(c/sedona-libgpuspatial): Add an OptiX ray-tracing engine for polygon-polygon relate (#1505, #1507, #1551)
* feat(c/sedona-libgpuspatial): Support GeometryCollection in RelateEngine by splitting into typed sub-arrays (#1484)
* feat(c/sedona-libgpuspatial): Add distance methods to geometry classes (#1635)
* feat(c/sedona-extension): Support table provider inserts over FFI (#1616)
* feat(c/sedona-extension): Support ExecutionPlan fetch limits across the ABI (#1684)
* feat(c/sedona-extension): Support function metadata in the scalar function FFI (#1511)
* feat(c/sedona-extension): Version DataFusion protobuf expression requests (#1659)
* feat(c/sedona-extension): Use async stream mode by default for the FFI adapter (#1665)

### Bug Fixes

* fix(rust/sedona-spatial-join): Preserve the predicate direction for GEOS predicates and for covers (#1443, #1612)
* fix(rust/sedona-spatial-join): Use GEOS for joins on ST_Crosses and ST_Overlaps (#1757)
* fix(rust/sedona-spatial-join): Emit unmatched KNN LEFT probe rows with a null right side (#1519)
* fix(rust/sedona-spatial-join): Restore fast KNN node bounds for planar and spheroid queries (#1421)
* fix(rust/sedona-spatial-join): Yield to the scheduler so that long joins can be cancelled (#1610, #1619)
* fix(rust/sedona-spatial-join): Do not reserve memory for prepared build geometries that are never created (#1626)
* fix(rust/sedona-spatial-join): Prevent a null dereference on cache insertion (#1766)
* fix(rust/sedona-spatial-join): Enable DataFusion's sql feature for tests only (#1524)
* fix(rust/sedona-query-planner): Leave out pairs at exactly the distance in ST_Distance < joins (#1736)
* fix(rust/sedona-query-planner): Restore equivalent CRS metadata after Union (#1520)
* fix(c/sedona-tg): Correct ST_Touches for overlapping lines that share an endpoint, GeometryCollections, and triangles that share an edge (#1653, #1666, #1694, #1754)
* fix(c/sedona-tg): Correct line containment: lines that run along polygon boundaries, multipoints on a line's boundary, and closed LineStrings (#1680, #1685, #1756)
* fix(c/sedona-tg): Make line covers line terminate and check every segment (#1654)
* fix(c/sedona-tg): Unify and correct robust orientation (#1683)
* fix(c/sedona-tg): Skip empty members when parsing multi geometries from WKB (#1672)
* fix(c/sedona-geos): Return false from ST_IsValid, and the GEOS error from ST_IsValidReason, for geometries GEOS cannot build or validate (#1401, #1406)
* fix(c/sedona-geos): Preserve Z/M in empty simple geometries (#1396)
* fix(c/sedona-geos): Read ST_LineMerge's directed argument per row (#1509)
* fix(rust/sedona-geo-generic-alg): Skip empty members of collections and multi geometries in distance (#1408, #1722)
* fix(rust/sedona-geo-generic-alg): Port georust/geo fixes made since the fork (#1555)
* fix(rust/sedona-geometry): Treat a geometry whose members are all empty as empty (#1600)
* fix(rust/sedona-geometry): Round outward when expanding bounds by a distance (#1761)
* fix(rust/sedona-expr): Fix geography containment bounding (#1650)
* fix(rust/sedona-expr): Keep the geometry type of columns that are constant in a GeoParquet file (#1745)
* fix: Return 0 from SRID extraction for a valid authority-less CRS (#1108)
* fix(rust/sedona-functions): Apply ST_Affine's coefficients as PostGIS does (#1488)
* fix(rust/sedona-functions): Interpolate Z and M, and return an empty point for an empty line, in ST_LineInterpolatePoint (#1564, #1728)
* fix(rust/sedona-functions): Return the vertex for equal fractions and end exactly on vertices in ST_LineSubstring (#1716, #1724)
* fix(rust/sedona-functions): Keep the original vertices exact in ST_Segmentize (#1755)
* fix(rust/sedona-functions): Give a collection Z or M when any member has it (#1491)
* fix(rust/sedona-functions): Write ST_Points MultiPoint in union dimensions (#1521)
* fix(rust/sedona-functions): Check collections member by member in ST_IsClosed (#1602)
* fix(rust/sedona-functions): Read a column of indexes in ST_PointN (#1734)
* fix(rust/sedona-functions): Match PostGIS DE-9IM patterns (#1760)
* fix(rust/sedona-functions): Reject an invalid SRID in ST_GeomFromEWKT (#1733)
* fix(rust/sedona-functions): Return NULL from ST_AsBinary for an untyped NULL (#1769)
* fix(rust/sedona-functions): Write EWKB geometries as ISO WKB in SD_SimplifyStorage (#1574)
* fix(rust/sedona-functions): Allocate exact output buffers in ST_Reverse and ST_Rotate (#1465, #1609)
* fix(rust/sedona-functions): Handle early emission in the grouped envelope accumulator (#1550)
* fix(rust/sedona-functions): Keep the state of ST_Collect_Agg when it is evaluated (#1729)
* fix(rust): Preserve item-level CRS in ST_Dump and ST_Geometries (#1566)
* fix(rust/sedona-functions): Skip null rows that still hold an item in item-level CRS columns (#1737)
* fix(rust/sedona-geo): Keep Z values and empty points in ST_AsGeoJSON (#1723)
* fix(c/sedona-s2geography): Accept decimal numeric arguments (#1594)
* fix(c/sedona-s2geography): Preserve polygon ring closure in ST_TessellateGeog (#1776)
* fix(rust/sedona-geoparquet): Fix GeoParquet leaves mapping to Arrow fields (#1430)
* fix(rust/sedona-geoparquet): Preserve an explicit null CRS (#1447)
* fix(rust/sedona-geoparquet): Name native geometry statistics by the file's column names (#1688)
* fix(rust/sedona-datasource): Merge a pushed-down projection with the existing one (#1454)
* fix(rust/sedona): Write GeoParquet to remote URLs (#1453)
* fix(rust/sedona): Execute DML SQL statements eagerly during .sql() (#1682)
* fix(rust/sedona): Let CREATE DATABASE fall back past catalog lists that cannot create one (#1410)
* fix(rust/sedona): Make an object store when a raster chunk is on a new bucket or host (#1771)
* fix(zarr): Read sharded arrays one row per inner chunk, not per shard (#1418)
* fix(rust/sedona-raster-zarr): Open an array once when concurrent loads race for it (#1546)
* fix(rust/sedona-raster): Resize the raster I/O budget and chunk cache on SET (#1677)
* fix(rust/sedona-raster-gdal): Preserve object paths for GDAL, open local files named by a file:/path URI, and keep the root of a Windows file URI path without a drive letter (#1614, #1625, #1628)
* fix(rust/sedona-raster-gdal): Support reference rasters that are not north-up in RS_AsRaster (#1747)
* fix(c/sedona-gdal): Wait for in-flight GDAL calls before GDAL's static destructors at exit (#1391)
* fix(c/sedona-extension): Propagate literal column defaults (#1630)
* fix(c/sedona-libgpuspatial): Compute child geometry MBRs for GeometryCollection views (#1561)
* fix(python/sedonadb): Convert results to Arrow without geoarrow-pyarrow (#1573)
* fix(python/sedonadb): Match exact column names in drop() and unnest() (#1732)
* fix(python/sedonadb): Compare Parquet pyarrow types by value and not by string (#1424)
* fix(python/sedonadb-geopandas): Compare missing values and signed zeros as pandas does (#1452, #1568)
* fix(python/sedonadb-geopandas): Multiply and divide durations by integral floats exactly (#1482)
* fix(python/sedonadb-geopandas): Give a flat envelope as a polygon, and a polygon's perimeter as its length, as GeoPandas does (#1489, #1518)
* fix(r/sedonadb): Fix Windows builds: PROJ libraries and data, R-universe, and linking with Rtools and Rust >= 1.101 (#1681, #1730, #1778)
* fix(r/sedonadb): Reuse compatible Rtools spatial libraries and retry the macOS bootstrap (#1768)

### Improvements

* perf(rust/sedona-geo): Use GEOS for planar ST_Buffer (#1703)
* perf(rust/sedona-raster-gdal): Open and read OutDb files concurrently under one shared I/O budget (#1385)
* perf(rust/sedona-query-planner): Hash-partition EnsureLoadedExec input by raster source (#1417)
* perf(rust/sedona-raster): Skip chunk cache dedup when every buffer is unique (#1676)
* perf(rust/sedona-raster): Cache parsed codec chains (#1719)
* perf(raster): Count unfiltered pixels from the validated shape (#1669)
* perf(rust/sedona-spatial-join): Skip the point-in-polygon test for KNN items whose box is away from the probe (#1557)
* perf(rust/sedona-functions): Add a GroupsAccumulator for ST_Collect_Agg (#1556)
* perf(c/sedona-tg): Defer ring convexity checks until needed and skip small array indexes for point comparisons (#1701, #1704)
* chore(rust): Update to DataFusion 55.2.0 (#1316)
* chore(python): Reduce sedonadb wheel size (#1446)
* chore(python/sedonadb): Mark the Python package as typed (#1623)
* build(python): Raise the minimum Python version to 3.10 (#1539)
* chore(deps): Upgrade RMM to 26.10 for libgpuspatial (#1633)
* chore(deps): Update mimalloc and libmimalloc-sys to 3.7 (#1753, #1787)
* chore(rust): Bump las to 0.11.3 and laz to 0.14.0 (#1603)
* feat(benchmarks): Compare GeoPolars scalar operations and add item-level CRS operation benchmarks (#1675, #1725)
* docs: Add Geography/Edges and Data Types concept pages (#1721)
* docs: Document point-to-polygon matches on shared boundaries (#1638)
* docs(python): Include Python methods in the table of contents (#1608)

## SedonaDB 0.5.0

### Highlights

* One code path for reading registered file formats from SQL, Python, and R
* New raster functions: RS_MakeEmptyRaster, RS_Stack, RS_SetValue, RS_SummaryStats, RS_SummaryStatsAll, RS_BandIsNoData, RS_MinConvexHull, RS_GeoTransform, RS_ReplaceBandNoDataValue
* New raster overloads: RS_Value by grid coordinate, RS_WorldToRasterCoord with a point geometry, RS_SetGeoReference with numeric arguments
* Raster pixel coordinates count from 1, as in PostGIS
* Byte-bounded raster batches (sedona.raster.max_batch_bytes) and a session cache of loaded out-of-database band bytes
* New spatial functions: ST_MakeEnvelope, ST_GeoHash, ST_PointFromWKB, ST_LineFromWKB, ST_LineStringFromWKB, and the ST_Force3DZ alias
* GeoPandas-compatible API (sedonadb-geopandas): column assignment, dissolve, and Series arithmetic
* Extensible table providers: physical expressions, table references, metrics, catalogs, and async execution across the FFI boundary

### Behavior Changes

* RS_RasterToWorldCoord, RS_RasterToWorldCoordX, RS_RasterToWorldCoordY, RS_WorldToRasterCoord, RS_WorldToRasterCoordX, and RS_WorldToRasterCoordY count pixel columns and rows from 1, as PostGIS does: the upper-left pixel is (1, 1) and was (0, 0). Queries that pass or expect 0-based pixel coordinates address the neighboring pixel (#1363)
* ST_Distance returns NULL, and ST_DWithin returns false, when an argument is an empty geometry; they previously returned 0 and true (#1369)

### New Features

* feat(rust/sedona): Unify registered-format reads (#1324)
* feat(rust/sedona-catalog): Simplify the catalog extension and integrate it with SQL planning (#1382)
* feat(rust/sedona-functions): Add ST_MakeEnvelope (#1183)
* feat(rust/sedona-functions): Implement ST_GeoHash (#1163)
* feat(rust/sedona-functions): Add typed WKB constructors (ST_PointFromWKB, ST_LineFromWKB, ST_LineStringFromWKB) (#1255)
* feat(rust/sedona-functions): Add the Sedona Spark ST_Force3DZ alias for ST_Force3D (#1162)
* feat(rust/sedona-expr): Parse logical spatial filters (#1207)
* feat(rust/sedona-raster-functions): Add RS_MakeEmptyRaster (#1309)
* feat(rust/sedona-raster-functions): Add RS_Stack (#1362)
* feat(rust/sedona-raster-functions): Add RS_SetValue (#1360)
* feat(rust/sedona-raster-functions): Add RS_SummaryStats and RS_SummaryStatsAll (#1352, #1359)
* feat(rust/sedona-raster-functions): Add RS_BandIsNoData (#1350)
* feat(rust/sedona-raster-functions): Add RS_ReplaceBandNoDataValue (#1343)
* feat(rust/sedona-raster-functions): Add RS_MinConvexHull (#1351)
* feat(rust/sedona-raster-functions): Add the RS_GeoTransform composite accessor (#1221)
* feat(rust/sedona-raster-functions): Add an RS_Value grid-coordinate overload (#1312)
* feat(rust/sedona-raster-functions): Add RS_WorldToRasterCoord, RS_WorldToRasterCoordX, and RS_WorldToRasterCoordY point-geometry overloads (#1314)
* feat(rust/sedona-raster-functions): Add an RS_SetGeoReference numeric overload (#1313)
* feat(raster): Byte-bounded batches for RS_EnsureLoaded (EnsureLoadedExec and sedona.raster.max_batch_bytes) (#1252, #1305)
* feat(rust/sedona-raster): Session cache of loaded OutDb band bytes with refcount-aware eviction (#1323)
* feat(rust/sedona-raster-zarr): Keep store clients and opened arrays across load calls (#1321)
* feat(rust/sedona-raster-zarr): One I/O budget per loader, shared by every partition (#1347)
* feat(rust/sedona-raster): Trinary Override for BandOverrides and array-level column overrides for metadata setters (#1158, #1198)
* feat(python/sedonadb): Construct a DataFrame from a DataFrame (#1209)
* feat(python/sedonadb-geopandas): Add column assignment (#1195)
* feat(python/sedonadb-geopandas): Add dissolve (#1246)
* feat(python/sedonadb-geopandas): Add Series arithmetic, duration arithmetic, and temporal column handling (#1325, #1344)
* feat(c/sedona-extension): Support PhysicalExpr for SedonaExpr import/export (#1261)
* feat(c/sedona-extension): Propagate table references (#1317)
* feat(c/sedona-extension): Add Metrics support to execution plans over FFI (#1329)
* feat(c/sedona-extension): Add a catalog stack to the sedona-extension FFI (#1330)
* feat(c/sedona-extension): Implement async FFI execution (#1333)
* feat(r/sedonadb): Support the s2geography feature on R builds (#1306)
* feat(r/sedonadb): Expose Parquet read options (#1322)

### Bug Fixes

* fix(rust/sedona-raster-functions): Count raster pixel coordinates from 1, as PostGIS does (#1363)
* fix(rust/sedona-raster): Align RS_Rotation with Sedona Spark's formula (#1223)
* fix(rust/sedona-raster-functions): Name the band and its source file in RS_Value's out-of-range error (#1358)
* fix(rust/sedona-raster-gdal): Read a file nodata value the band type cannot hold as none (#1357)
* fix(rust/sedona-raster): Carry band names through copy_raster_from (#1192)
* fix(rust/sedona-raster): Cap view-backed data at the signed length limit (#1349)
* fix(rust/sedona-raster-zarr): Keep the arrays option's order as the band order (#1339)
* fix(rust/sedona-raster-gdal): Make sedona-proj a dev-only dependency (#1208)
* fix(rust/sedona-query-planner): Treat columns produced by RS_EnsureLoaded as loaded (#1310)
* fix(rust/sedona-query-planner): Reject unsupported aggregate ordering (#1335)
* fix(rust/sedona-geo-generic-alg,rust/sedona-geos): Handle empty geometries in distance functions (#1369)
* fix(rust/sedona-schema): Accept LargeBinary WKB storage (#1318)
* fix: Require a spatial item in item_crs input matchers (#1194)
* fix(rust): Count all per-group heap in the size() of the ItemCrs, union/intersection, and envelope accumulators (#1227)
* fix(rust/sedona-spatial-join): Account for the KNN geometry cache backbone in the memory estimate (#1315)
* fix(rust/sedona-spatial-join): Account for sliced list children (#1319)
* fix(python/sedonadb): Serialize pyogrio reader lifecycles (#1187)
* fix(python/sedonadb): Resolve GeoArrow scalars with their edge type, and common scalar values (#1229)

### Improvements

* perf(raster): Bundle RS_EnsureLoaded loader requests per batch; dedupe Zarr opens and fan out chunk reads (#1251)
* perf(rust/sedona-functions): Replace ST_Collect_Agg's per-group hash sets with the type/dimension bitset (#1225)
* chore: Upgrade DataFusion to 54.1.0 (#1226)
* chore(rust): Migrate the workspace crates to the Rust 2024 edition (#1260, #1268 to #1285, #1287 to #1291)
* chore(rust): Upgrade geo to 0.33.1, and update geos and i_overlay (#1228, #1366)
* chore(c/sedona-tg): Update tg (#1353)
* chore(rust/sedona-adbc): Update ADBC to 0.24.0 (#1253)
* chore(rust): Scope the DataFusion "sql" feature to the engine crate (#1263)
* chore(deps): Bump aws-lc-sys to 0.44.0 to fix the jitterentropy build under conda-forge (#1185)
* refactor(rust/sedona-raster): Add RasterError to replace ArrowError plumbing (#1144)
* test(integration): Add a SedonaDB vs Sedona Spark raster parity suite and run it in CI (#1159, #1217)
* docs(r): Publish a pkgdown site with documentation (#1332)

## SedonaDB 0.4.1

### Highlights

* Experimental GeoPandas-compatible API package (sedonadb-geopandas)
* GDAL-backed raster processing functions (RS_Clip, RS_Resample, RS_Tile, RS_ZonalStats, RS_AsRaster, RS_Polygonize, RS_AsGeoTiff, RS_FromGDALRaster, RS_ReprojectMatch)
* Raster-vector spatial join (RS_Intersects, RS_Contains, RS_Within)
* Expanded Python DataFrame API (mutate, rename, unnest, union, intersect, except_, CSV and JSON read/write)
* New spatial functions: ST_BuildArea, ST_DelaunayTriangles, ST_ExteriorRing, ST_PointOnSurface, ST_HausdorffDistance, ST_LineLocatePoint, ST_MaxDistance, ST_ReducePrecision, ST_ConvexHull_Agg
* FFI table provider with filter pushdown across the FFI boundary
* Free-threaded Python support
* Point-coordinate fast paths for ST_Distance, ST_DWithin, ST_Azimuth, ST_X, ST_Y
* Memory limit and spatial join robustness fixes

### New Features

* feat(python/sedonadb-geopandas): GeoPandas-compatible API package (experimental) (#1052)
* feat(rust/sedona-raster-gdal): Add RS_Clip, RS_Resample, RS_ZonalStats/RS_ZonalStatsAll, RS_AsGeoTiff, RS_Polygonize, RS_AsRaster, RS_FromGDALRaster (#1000, #1064, #1066, #1028, #955, #956, #1030)
* feat: Add RS_Tile raster tiling function (#1065)
* feat: Add RS_ReprojectMatch (#1068)
* feat(rust/sedona-raster-functions): Add RS_Value and RS_Values for sampling raster values (#974, #1027)
* feat(rust/sedona-raster-functions): Add RS_SetGeoReference and RS_SetBandNoDataValue (#1003)
* feat(rust/sedona-raster): Persist and read non-identity band views (#1113)
* feat(rust/sedona-spatial-join-raster): Raster-vector spatial join (RS_Intersects/Contains/Within) (#1073)
* feat(rust/sedona-raster-zarr): Read CF spatial_ref GeoTransform georeferencing and derive transform from spatial:bbox (#975, #1009)
* feat: Implement ST_BuildArea, ST_DelaunayTriangles, ST_ExteriorRing, ST_PointOnSurface, ST_NumInteriorRing alias (#990)
* feat(c/sedona-geos): Add ST_HausdorffDistance (#1039)
* feat(c/sedona-geos): Add geometry support for ST_LineLocatePoint, ST_MaxDistance, ST_ReducePrecision (#994)
* feat(rust/sedona-geo): Add ST_ConvexHull_Agg (#1043)
* feat(rust/sedona-functions): Implement typed geometry constructors (ST_PointFromText and friends) (#993)
* feat(rust/sedona-functions): Add ST_NumPoints alias for ST_NPoints (#989)
* feat(c/sedona-s2geography): Parameterize S2_CoveringCellIds (min_level, max_level, max_cells) (#1023)
* feat(python/sedonadb): Add DataFrame.mutate and rename (#1010)
* feat(python/sedonadb): Add DataFrame.unnest (#1050)
* feat(python/sedonadb): Add DataFrame.union, union_distinct, intersect, intersect_distinct, except_ (#965, #1006)
* feat(python/sedonadb): Add DataFrame.to_csv and to_json (#1044)
* feat(python/sedonadb): Add read_csv and read_json (#1034)
* feat(python/sedonadb): Add a native scalar UDF import path for plugins (#1146)
* feat(python/sedonadb): Raster.from_numpy(bbox=, registration=) and zero-copy raster IO to/from numpy (#999, #1119)
* feat(c/sedona-extension): Add FFI table provider, exec plan, and synchronous stream exchange (#1004)
* feat(c/sedona-extension): Push Expr filters into the TableProvider across the FFI boundary (#1094)
* feat(sedona-datasource): Resolve directory-shaped formats as URL tables (#1125)
* feat(rust/sedona): Auto-register common OGR formats so file URLs work as tables (#1124)
* feat(rust/sedona-schema): SedonaType::UnrecognizedExtension for user-defined types (#1129)
* feat(r/sedonadb): Add SQL translation for nested field (#1171)
* feat(python/sedonadb): Upgrade PyO3 and enable free-threaded Python support (#1012, #1017)

### Bug Fixes

* fix(rust/sedona): Disable the default memory limit to avoid excessive spilling (#1155)
* fix(rust/sedona-spatial-join): Fix geography scalar functions failing over spatial join output (#1153)
* fix(rust/sedona-spatial-join): Handle empty left join build side (#1167)
* fix(c/sedona-s2geography): Make geography ring orientation less surprising for rings with crossing edges (#1143)
* fix(rust): Return zero distance for crossing linestrings (#1164)
* fix(rust/sedona-geoparquet): Handle intermediary columns in projection expressions in GeoParquet reader (#1116)
* fix(python/sedonadb): Share one Tokio runtime across contexts (#1128)
* fix(python/sedonadb): Free-threading-safe Tokio runtime teardown; re-enable cp314t macOS wheels (#1067)
* fix(python/sedonadb): Serialize pyogrio open/close (#1051)
* fix(sedona-gdal): Skip GDALClose during interpreter shutdown (#1135)
* fix(sedona-proj): Add missing PJ_INFO fields to match PROJ's ABI (#1127)
* fix(c/sedona-tg): Fix polygon hole containment and collection point containment boundary predicates (#1022, #1042)
* fix(rust/sedona-functions): Fix scalar iteration with num_iterations > 1 (#1041)
* fix(rust/sedona-raster-functions): Exact ESRI/NODE georeference for skewed rasters (#1049)
* fix(rust/sedona): Accept aws.allow_http and aws.session_token; reject dead AWS options (#1013)
* fix(python/sedonadb-geopandas): Add missing geoarrow-pyarrow dependency (#1134)
* fix(r/sedonadb): Fix build on Windows ARM64 (#1137)

### Improvements

* perf(rust): Point-coordinate fast paths for ST_Distance/ST_DWithin/ST_Azimuth (#1008)
* perf(rust/sedona-functions): Fast-path ST_X/ST_Y Point coordinates via read_point_xy (#1005)
* perf(rust/sedona-spatial-join-raster): Pin raster operand to the probe side (#1074)
* refactor(rust/sedona-common): Consolidate CrsEngine and Bounder into SedonaOptions (#1001)
* refactor(rust): Route ST_Transform and sd_order through the injected CRS engine (#1102)
* docs: Add Coordinate Reference Systems concept page (#1126)
* docs: Add missing geography kernels to SQL function reference pages (#1141)
* docs(r/sdplyr): Add README for the sdplyr package (#1147)
* ci(python/sedonadb-geopandas): Run tests, build wheels, and verify in releases (#1095)

## SedonaDB 0.4.0

### Highlights

* Packaging for conda-forge
* Python DataFrame API (select, filter, join, group_by, sort, and composable expressions)
* R dplyr interface (sdplyr)
* Expanded geography support (structural functions, accessors, envelopes, spatial join, GeoParquet pruning)
* GPU-accelerated spatial join via libgpuspatial integration
* GeoParquet 2.0/Parquet-native geometry and geography write support with partitioned datasets
* N-dimensional raster type with GDAL and Zarr support, lazy loading, and cloud storage backends
* New raster functions: RS_FromPath, RS_MetaData, RS_Contains, RS_Intersects, RS_Within, RS_IsEmpty
* New spatial functions: ST_Relate, ST_Normalize, ST_LineSubstring, ST_Segmentize, ST_TessellateGeom, ST_TessellateGeog

### New Features

* feat(python/sedonadb): Add Expr foundation, operator overloads, and context-aware piped expressions (#807, #823, #901)
* feat(python/sedonadb): Add DataFrame.select, filter/where, __getitem__, sort, drop, agg, group_by().agg(), join, cross_join, distinct/distinct_on (#832, #835, #846, #852, #859, #871, #887, #893, #908, #925, #961)
* feat(python/sedonadb): Add Python aggregate UDF decorator (#937)
* feat(python/sedonadb): Expose scalar and aggregate UDFs from context registry (#885)
* feat(python/sedonadb): Expose simplified Arrow stream export (#873)
* feat(python/sedonadb): Add Python GDAL configuration API (#689)
* feat(python/sedonadb): Support layer names and archive sub-paths for pyogrio sources (#778)
* feat(python/sedonadb): Enable Zarr read via sedonadb-zarr (#916)
* feat(rust/sedona,python/sedonadb): Support nested expressions in Python and SQL (#973)
* feat(r/sdplyr): Add sdplyr package (dplyr method implementations) with filter translation (#931, #972)
* feat(r/sedonafns): Add generated Sedona documentation as an R package (#851)
* feat(r/sedonadb): Add spatial join syntax, join type helpers, and join expression evaluation (#781, #814)
* feat(rust/sedona-functions,c/sedona-geos): Implement geography kernels for structural transformations and accessors (#844)
* feat(c/sedona-s2geography): Add ST_(X|Y)(Min|Max), ST_Envelope, ST_Envelope_Agg, and ST_Analyze_Agg implementations for geography (#850)
* feat(c/sedona-s2geography,rust/sedona-functions): Add ST_Segmentize, ST_TessellateGeom, ST_TessellateGeog (#867)
* feat(rust/sedona-functions,c/sedona-proj): Support geography in CRS/SRID functions (#848)
* feat(rust/sedona-functions): Add geography and CRS propagation to ST_Dump (#847)
* feat(rust/sedona-expr): Add pruning capability for geography type (#806)
* feat(rust/sedona-spatial-join-geography): Implement spatial join for geography type (#775)
* feat(rust/sedona-spatial-join-gpu): Integrate libgpuspatial into sedona-spatial-join (#722)
* feat(python/sedonadb): Enable GPU feature in Python package and add spatial join tests (#768)
* feat(docker): Publish multi-arch GPU image with multi-CUDA-arch support (#872, #909)
* feat(c/sedona-libgpuspatial): Interface, robustness, synchronization, and RMM upgrades (#717, #718, #719, #721, #767)
* feat(rust/sedona-raster): N-dimensional raster type extension and dimension query/manipulation functions (#749, #750)
* feat(c/sedona-gdal): Add crate with dynamically loaded GDAL bindings and wrapper utilities (#681, #695, #696, #697, #698, #699)
* feat(rust/sedona-raster-gdal): Add GDAL foundation library, in-db raster loading, RS_FromPath, RS_MetaData (#787, #811, #812, #831, #833)
* feat(rust): Lazy raster loading support for Zarr and GDAL (#886)
* feat(rust/sedona-raster): Zero-copy band data in RS_EnsureLoaded and zero-copy raster access from pyarrow arrays (#917, #942)
* feat(rust/sedona-raster-functions): Add RS_Contains, RS_Intersects, RS_Within, RS_IsEmpty (#615, #944)
* feat(rust/sedona-raster-gdal): Pass N-D rasters through the GDAL bridge via plane stacking (#928)
* feat(rust/sedona-raster-zarr,python/sedonadb-zarr): Add sedona-raster-zarr crate and sedona-zarr plugin (#858)
* feat(rust/sedona-raster-zarr): Cloud storage backends (S3, GCS, Azure, HTTP) via object_store (#888)
* feat(rust/sedona-raster-zarr): Georeferencing from coordinate arrays, CF/rioxarray CRS conventions, zlib codec (#954, #985, #987)
* feat(raster): Accept lat/lon and latitude/longitude spatial dimension names (#910)
* feat(rust/sedona-query-planner): Skip RS_EnsureLoaded on args returning loaded bytes (#979)
* feat(rust/sedona-geoparquet): Add GeoParquet 2.0/Parquet-native geometry and geography support to Parquet writer (#805)
* feat(rust/sedona-geoparquet,rust/sedona-datasource): Add support for partition columns and discovery (#906)
* feat(c/sedona-geos): Add ST_Relate implementation and boolean variant (#691, #741)
* feat(c/sedona-geos): Add ST_Normalize (#802)
* feat(rust/sedona-functions): Add ST_LineSubstring (#777)
* feat(rust/sedona-schema): Support WKT1/WKT2 CRS strings in deserialize_crs (#953)
* feat(rust/sedona-spatial-join): Make SpatialIndex a trait; configurable SpatialIndexBuilder and EvaluatedGeometryArray (#645, #737)
* feat(rust/sedona-spatial-join): Add config to disable spatial join reordering (#733)

### Bug Fixes

* fix(rust/sedona-query-planner): RS_EnsureLoaded idempotency, metadata preservation, and column-name preservation (#969, #976, #978)
* fix(rust): Clean up CRS string handling (preserve definitions, consolidate equality/SRID) (#962)
* fix(c/sedona-gdal): Resolve MEMDataset::Create on GDAL 3.13 and use MEMCreate C-API when available (#963)
* fix(python/sedonadb): Ensure PROJ and GDAL are detected on Windows + Conda (#980)
* fix(rust/sedona-pointcloud): Fix projection regression (#825)
* fix(rust/sedona-geo): Support array distances in ST_Buffer (#881)
* fix(rust/sedona-spatial-join): Improve evaluated batch memory accounting, implement EvaluatedGeometryArray::concat, fix customized join provider (#766, #784, #884)
* fix(rust/sedona-geoparquet): Cache metadata in inner ParquetOpener (#843)
* fix(rust/sedona-raster): Classify 0-element bands as InDb; make is_indb required (#929)
* fix(rust/sedona-raster-zarr): Discover child arrays via consolidated metadata; parse spatial:transform as affine order (#943, #950)
* fix(c/sedona-proj): Allow bound parameter for CRS argument of ST_Transform (#904)

### Improvements

* perf(rust/sedona-functions): Improve performance of ST_Reverse() (#912)
* perf(rust/sedona-spatial-join): Use row count first to decide join order (#725)
* refactor(rust/sedona-query-planner): Move query planner and utilities to dedicated crate (#735)
* refactor(c/sedona-s2geography): Move s2geography UDFs to extension ABI (#683)
* refactor(python/sedonadb): Refactor registration of extension components (#940)
* feat(rust/sedona-testing): Add ergonomic raster function test harness (#945)
* chore: Ensure workspace can be built and verified under GDAL 3.13 (#984)
* docs: Add GPU acceleration guide for spatial joins (#774)
* docs(examples): Add "Working with Zarr and NDArray data in SedonaDB" tutorial (#938)
* docs: Add conda installation method to docs (#786)
* docs: Add release notes for SedonaDB 0.1.0, 0.2.0, and 0.3.0 (#771)

## SedonaDB 0.3.0

### Highlights

* GPU spatial join library integration
* LAS/LAZ point cloud format support
* Raster function expansion (RS_BandPath, RS_GeoReference, RS_NumBands, RS_ConvexHull, RS_SetSRID, RS_SetCRS)
* Partitioned KNN join for larger-than-memory datasets
* Auto-repartition probe side for balanced spatial join workload
* SedonaFairSpillPool memory pool with CLI memory limit support
* Parameter binding support in Python and R
* GDAL/OGR read and write support via pyogrio
* GeoParquet configuration options via SQL

### New Features

* feat(rust/sedona-pointcloud): Initial LAZ format support (#471)
* feat(rust/sedona-pointcloud): Add laz chunk statistics (#604)
* feat(rust/sedona-pointcloud): Add LAS support (#628)
* feat(c/sedona-libgpuspatial): Add Rust Wrapper (#586)
* feat(c/sedona-libgpuspatial): Refactoring GPU Spatial Join Library (#556)
* feat(rust/sedona-functions): Add raster display support to SD_Format (#591)
* feat(rust/sedona-functions): Implement ST_Force2D, ST_Force3D, ST_Force3DM, ST_Force4D (#606, #620)
* feat(rust/sedona-functions): Implement ST_KNN() simplified call (#667)
* feat(rust/sedona-functions): Add sd_simplifystorage utility (#650)
* feat(rust/sedona-functions): Add item SRID support to geometry constructors (#574)
* feat(rust/sedona-raster-functions): Add RS_BandPath (#603)
* feat(rust/sedona-raster-functions): Add RS_GeoReference (#601)
* feat(rust/sedona-raster-functions): Add RS_NumBands (#602)
* feat(rust/sedona-raster-functions): Add RS_SetSRID/RS_SetCRS with batch-local cache refactoring (#630)
* feat(rust/sedona-raster-functions): Add RS_ConvexHull and item-level CRS to RS_Envelope (#597)
* feat(rust/sedona-geoparquet): Ensure GeoParquet configuration options for read and write can be passed via SQL (#607)
* feat(rust/sedona-geoparquet): Support WKB validation in read_parquet() (#578)
* feat(rust/sedona-spatial-join): Support partitioned KNN join to handle larger than memory object side (#573)
* feat(rust/sedona-spatial-join): Auto-repartition probe side for balancing spatial join workload (#610)
* feat(rust/sedona-spatial-join): Automatic query-side filter pushdown for KNN joins (#641)
* feat(rust/sedona): Add SedonaFairSpillPool memory pool and CLI memory limit support (#599)
* feat(rust/sedona): Auto-configure spilled batch in-memory size threshold based on global memory limit (#680)
* feat(rust/sedona-schema): Improve deserialization of authority/code CRSes (#666)
* feat(rust/sedona-geometry): Let CrsTransform handle M coordinate (#619)
* feat(python/sedonadb): Implement parameter binding (#575)
* feat(python/sedonadb): Handle crs-like objects in parameterized queries (#660)
* feat(python/sedonadb): Expose memory pool and runtime configuration in Python bindings (#608)
* feat(python/sedonadb): Write GDAL/OGR via pyogrio (#632)
* feat(python/sedonadb): Add sort by geometry support in to_parquet() (#642)
* feat(r/sedonadb): Implement GDAL read via sf/arrow in R bindings (#670)
* feat(r/sedonadb): Add R bindings for parameterized queries (#662)
* feat(r/sedonadb): Port Python configuration options changes to R (#658)
* feat(r/sedonadb): Improve DataFrame API for R bindings (#651)
* feat(docs): Add PostGIS integration guide with GeoPandas and ADBC examples (#543)

### Bug Fixes

* fix(rust/sedona-spatial-join): Wrap probe-side repartition in ProbeShuffleExec to prevent optimizer stripping (#677)
* fix(rust/sedona-spatial-join): Prevent filter pushdown past KNN joins (#611)
* fix(rust/sedona-spatial-join): Reimplement planner for spatial join (#562)
* fix(rust/sedona-geoparquet): Ensure that GeoParquet files are always written with PROJJSON CRSes (#669)
* fix(rust/sedona-functions): Ensure WkbView types can be aggregated using the groups accumulator for ST_Envelope_Agg (#656)
* fix(rust/sedona-functions): Propagate NULL for scalar NULL SRID/CRS in ST_SetSRID/ST_SetCRS (#629)
* fix(rust/sedona): Fix panic when displaying very long content (#565)
* fix(rust/sedona): Fix false feature flag (#618)
* fix(raster): RS_Envelope returns axis-aligned bounding box for skewed rasters (#594)
* fix(c/sedona-geos): Support export of geometries with M values from GEOS (#640)
* fix(python/sedonadb): Add pandas < 3.0 Series entry to SPECIAL_CASED_LITERALS (#609)

### Improvements

* docs: Add memory management and spill configuration guide (#679)
* chore(docs/reference/sql): Migrate function documentation defined in Rust into Markdown (#616)
* chore(docs/reference): Migrate sql.md to new functions format (#585)
* chore(rust): Remove documentation field from SedonaScalarUDF and SedonaAggregateUDF (#633)
* refactor(rust/sedona-raster): Pre-downcast band metadata arrays in RasterStructArray (#588)
* refactor(rust/sedona-raster-functions): Extract CachedCrsToSRIDMapping and simplify SRID/CRS logic (#590)

## SedonaDB 0.2.0

### Highlights

* GeoParquet 1.1 write support
* GDAL/OGR format support via pyogrio in Python
* KNN join refactored with new geo-index trait and lock-free shared geometry cache
* New spatial functions: ST_Reverse, ST_Dump, ST_Translate, ST_Points, ST_NPoints, ST_PointN, ST_StartPoint, ST_EndPoint, ST_GeometryN, ST_Azimuth, ST_IsClosed, ST_IsCollection, ST_ZMFlag, ST_Buffer (full params)
* GEOS-backed functions: ST_IsValid, ST_IsValidReason, ST_IsRing, ST_IsSimple, ST_UnaryUnion, ST_Simplify, ST_SimplifyPreserveTopology, ST_Boundary, ST_Snap, ST_Polygonize, ST_MakeValid, ST_MinimumClearance, ST_MinimumClearanceLine
* Raster functions: RS_Width, RS_Height, RS_Example
* R package with FFI support, Parquet write, and runtime PROJ linking
* Python UDFs support
* Example Rust project
* Spatial predicate pruning with Covers filter for ST_Equals, overlaps, and crosses
* DataSourceExec metrics for spatial predicate pruning
* Ordering framework for geometry/geography types

### New Features

* feat(rust/sedona-geoparquet): GeoParquet 1.1 write support (#175)
* feat(rust/sedona-functions): Implement ST_Reverse, ST_Dump, ST_Translate, ST_Points, ST_NPoints, ST_PointN, ST_StartPoint, ST_EndPoint, ST_GeometryN, ST_IsClosed, ST_IsCollection, ST_ZMFlag, ST_Azimuth (#219, #257, #260, #265, #267, #269, #255, #245, #317, #183)
* feat(rust/sedona-functions): Add SRID argument to ST_Point() (#275)
* feat(rust/sedona-functions): Implement ordering framework for geometry/geography (#360)
* feat(rust/sedona-functions): Add ST_GeometryFromText alias for ST_GeomFromWKT (#213)
* feat(rust/sedona-functions): Implement ST_Crosses and ST_Overlaps predicates (#204)
* feat(c/sedona-geos): Implement ST_IsValid, ST_IsValidReason, ST_IsRing, ST_IsSimple, ST_UnaryUnion, ST_Simplify, ST_SimplifyPreserveTopology, ST_Boundary, ST_Snap, ST_Polygonize (scalar and aggregate), ST_MakeValid, ST_MinimumClearance, ST_MinimumClearanceLine, ST_Reverse (#229, #230, #231, #239, #234, #295, #298, #299, #286, #328, #312, #314, #316, #288)
* feat(c/sedona-geos): Plumb remaining parameters for ST_Buffer (#241)
* feat(rust/sedona-raster-functions): Add RS_Width, RS_Height, RS_Example (#268, #302, #307)
* feat(rust/sedona-raster-functions): Add affine transformation parameter functions (#311)
* feat(rust/sedona-expr): Use Covers filter for ST_Equals for more GeoParquet pruning (#216)
* feat(rust/sedona-expr): Implement SpatialFilter for overlaps and crosses for GeoParquet pruning (#217)
* feat(rust/sedona-datasource): Implement generic RecordBatchReader-based format (#251)
* feat(python/sedonadb): Implement GDAL/OGR formats via pyogrio (#283)
* feat(python/sedonadb): Implement Python UDFs (#228)
* feat(python/sedonadb): Implement DataFrame.columns (#226)
* feat(r/sedonadb): Add FFI support for ScalarUDF and TableProvider (#214)
* feat(r/sedonadb): Add sd_write_parquet() to R bindings (#210)
* feat(r/sedonadb): Add support for runtime linking of PROJ (#166)
* feat(examples/sedonadb-rust): Add example Rust project (#320)
* feat: Add metrics in DataSourceExec related to spatial predicate pruning (#173)
* feat: Refactor KNN join with new geo-index trait and lock-free shared geometry cache (#169)

### Bug Fixes

* fix(rust/sedona-geoparquet): Don't use ProjectionExec to create GeoParquet 1.1 bounding box columns (#398)
* fix(rust/sedona-expr): Fix GeoParquet pruning when number of final columns is less than the geometry column index (#385)
* fix(rust/sedona-expr): Resolve filter expression bounding box by name and not by index (#384)
* fix(python/sedonadb): Fix GDAL/OGR read on Windows (#371)
* fix(python/sedonadb): Ensure global Parquet options are considered on write (#367)
* fix(python/sedonadb): Fix failing test on MacOS wheel builds (#324)
* fix(rust/sedona-geoparquet): Ensure reading a Parquet file that doesn't exist errors (#366)
* fix(rust/sedona,python/sedonadb): Ensure empty batches are not included in RecordBatchReader output (#207)
* fix: Support projection pushdown for RecordBatchReader provider (#197)
* fix(r/sedonadb): Fix build on Windows for path restriction (#208)
* fix(r/sedonadb): Add -Wno-pedantic to avoid compile error (#181)
* fix(c/sedona-c2geography): Remove outdated feature cxx17 from abseil in vcpkg.json (#235)

### Improvements

* perf: Optimize RasterStructArray::get to avoid repeatedly extracting arrays from struct array (#306)
* perf(rust/sedona-geometry,rust/sedona-functions): Optimize st_has(z/m) using WKBBytesExecutor + Implement new WKBHeader (#171)
* chore: Upgrade Datafusion (v50) and Arrow (v56) dependencies (#237)
* chore: Add sedona-geo-traits-ext and sedona-geo-generic-alg to the workspace (#203, #194, #195)
* docs: Add delta lake documentation (#238)
* docs: Add benchmark results and fix typos (#142)

## SedonaDB 0.1.0

This is the initial release of SedonaDB, a native Rust implementation of Apache Sedona built on Apache DataFusion and Apache Arrow.

### Highlights

* Native Rust spatial query engine built on Apache DataFusion
* GeoParquet read support with spatial predicate pushdown
* Spatial join support (range join, KNN join)
* Core spatial functions (ST_Point, ST_Buffer, ST_Contains, ST_Intersects, ST_Within, ST_DWithin, ST_Distance, and more)
* Python bindings (SedonaContext, DataFrame API)
* R bindings
* S2 geography support
* CRS transformation via PROJ
