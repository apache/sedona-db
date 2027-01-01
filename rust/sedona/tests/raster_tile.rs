// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Exercise lazy tiling together with Sedona's raster loading rules.
use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::catalog::MemTable;
use datafusion::physical_plan::{collect, displayable};
use sedona::context::SedonaContext;
use sedona_schema::{datatypes::SedonaType, raster::BandDataType};
use sedona_testing::raster_spec::RasterSpec;
use std::sync::Arc;

#[tokio::test]
async fn lazy_tiles_preserve_metadata_across_partitions() {
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    let raster = RasterSpec::d2(5, 3)
        .crs(None)
        .band(BandDataType::UInt8)
        .build();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        SedonaType::Raster.to_storage_field("rast", false).unwrap(),
    ]));
    let partitions = (0..2)
        .map(|id| {
            vec![RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from(vec![id])),
                    Arc::new(raster.clone()),
                ],
            )
            .unwrap()]
        })
        .collect();
    ctx.ctx
        .register_table(
            "r",
            Arc::new(MemTable::try_new(schema, partitions).unwrap()),
        )
        .unwrap();

    let sql = "SELECT id, t.x AS x, t.y AS y, RS_Width(t.tile) AS width
        FROM (SELECT id, UNNEST(RS_LazyTile(rast, 2, 2)) AS t FROM r)
        ORDER BY id, y, x";
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let text = displayable(plan.as_ref()).indent(true).to_string();
    assert!(text.contains("UnnestExec"), "{text}");
    assert!(
        !text.contains("rs_ensureloaded"),
        "metadata-only tiling must stay lazy: {text}"
    );
    let batches = collect(plan, ctx.ctx.task_ctx()).await.unwrap();
    datafusion::assert_batches_eq!(
        [
            "+----+---+---+-------+",
            "| id | x | y | width |",
            "+----+---+---+-------+",
            "| 0  | 0 | 0 | 2     |",
            "| 0  | 1 | 0 | 2     |",
            "| 0  | 2 | 0 | 1     |",
            "| 0  | 0 | 1 | 2     |",
            "| 0  | 1 | 1 | 2     |",
            "| 0  | 2 | 1 | 1     |",
            "| 1  | 0 | 0 | 2     |",
            "| 1  | 1 | 0 | 2     |",
            "| 1  | 2 | 0 | 1     |",
            "| 1  | 0 | 1 | 2     |",
            "| 1  | 1 | 1 | 2     |",
            "| 1  | 2 | 1 | 1     |",
            "+----+---+---+-------+",
        ],
        &batches
    );

    let df = ctx
        .sql("SELECT UNNEST(RS_LazyTile(rast, 1, 1)) AS t FROM r LIMIT 1")
        .await
        .unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    assert!(displayable(plan.as_ref())
        .indent(true)
        .to_string()
        .contains("UnnestExec"));
    let batches = collect(plan, ctx.ctx.task_ctx()).await.unwrap();
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
}

use arrow_buffer::Buffer;
use arrow_schema::ArrowError;
use async_trait::async_trait;
use sedona_raster::array::RasterStructArray;
use sedona_raster::raster_loader::{AsyncRasterLoader, RasterLoadRequest, RasterLoadResult};
use sedona_raster::traits::RasterRef;
use sedona_raster::view_entries::ViewEntries;
use std::sync::Mutex;

/// Window-reading backend: each value is its flat index in the source shape.
#[derive(Debug, Default)]
struct RecordingLoader {
    requests: Mutex<Vec<ViewEntries>>,
    load_bytes: Mutex<Vec<usize>>,
}

#[async_trait]
impl AsyncRasterLoader for RecordingLoader {
    fn name(&self) -> &str {
        "tile-test"
    }
    fn supports_format(&self, format: Option<&str>) -> bool {
        format == Some("tile-test")
    }
    async fn load(
        &self,
        requests: &[&RasterLoadRequest],
    ) -> Result<Vec<RasterLoadResult>, ArrowError> {
        self.load_bytes.lock().unwrap().push(
            requests
                .iter()
                .map(|req| {
                    req.view
                        .as_slice()
                        .iter()
                        .map(|v| v.steps as usize)
                        .product::<usize>()
                })
                .sum(),
        );
        requests
            .iter()
            .map(|req| {
                assert_eq!(req.uri, "missing://source#band=1");

                self.requests.lock().unwrap().push(req.view.clone());
                let v = req.view.as_slice();
                let shape: Vec<i64> = v.iter().map(|axis| axis.steps).collect();
                let count = shape.iter().product::<i64>();
                let mut values = Vec::new();
                for mut index in 0..count {
                    let mut source_index = vec![0; shape.len()];
                    for axis in (0..shape.len()).rev() {
                        source_index[v[axis].source_axis as usize] =
                            v[axis].start + (index % shape[axis]) * v[axis].step;
                        index /= shape[axis];
                    }
                    let flat = source_index
                        .iter()
                        .zip(req.source_shape)
                        .fold(0, |flat, (&index, &size)| flat * size + index);
                    values.push(flat as u8);
                }
                Ok(RasterLoadResult {
                    bytes: Buffer::from_vec(values),
                    view: ViewEntries::identity_for_shape(&shape),
                    source_shape: shape,
                })
            })
            .collect()
    }
}

async fn lazy_context() -> (SedonaContext, Arc<RecordingLoader>) {
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    ctx.sql("SET sedona.raster.cache_max_bytes = 0")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let loader = Arc::new(RecordingLoader::default());
    ctx.register_raster_loader(loader.clone());
    let raster = RasterSpec::d2(5, 3)
        .crs(None)
        .band(BandDataType::UInt8)
        .name("values")
        .nodata(255u8)
        .outdb("missing://source#band=1", Some("tile-test"))
        .build();
    let schema = Arc::new(Schema::new(vec![SedonaType::Raster
        .to_storage_field("rast", false)
        .unwrap()]));
    ctx.ctx
        .register_batch(
            "r",
            RecordBatch::try_new(schema, vec![Arc::new(raster)]).unwrap(),
        )
        .unwrap();
    (ctx, loader)
}

#[tokio::test]
async fn scalar_lists_and_unnested_tiles_do_not_load_pixels() {
    use datafusion_common::cast::{as_list_array, as_struct_array};
    let (ctx, loader) = lazy_context().await;
    for args in ["2, 2", "make_array(1), 2, 2"] {
        let sql = format!("SELECT RS_LazyTile(rast, {args}) AS tiles FROM r");
        let df = ctx.sql(&sql).await.unwrap();
        let plan = df.create_physical_plan().await.unwrap();
        let text = displayable(plan.as_ref()).indent(true).to_string();
        assert!(!text.contains("rs_ensureloaded"), "{text}");
        let batches = collect(plan, ctx.ctx.task_ctx()).await.unwrap();
        let list = as_list_array(batches[0].column(0)).unwrap();
        assert_eq!(list.value_length(0), 6);
        let items = as_struct_array(list.values()).unwrap();
        let tiles = RasterStructArray::try_new(as_struct_array(items.column(2)).unwrap()).unwrap();
        let tile = tiles.get(4).unwrap();
        assert_eq!((tile.width().unwrap(), tile.height().unwrap()), (2, 1));
        let band = tile.band(0).unwrap();
        assert!(!band.is_indb());
        assert_eq!(band.raw_source_shape(), &[3, 5]);
        assert_eq!(band.name(), Some("values"));
        assert_eq!(band.nodata(), Some([255u8].as_slice()));
        assert_eq!(band.view().as_slice()[0].start, 2);
        assert_eq!(band.view().as_slice()[1].start, 2);
        assert_eq!(band.outdb_format(), Some("tile-test"));

        let sql = format!(
            "SELECT RS_Width(t.tile) FROM (SELECT UNNEST(RS_LazyTile(rast, {args})) t FROM r)"
        );
        let df = ctx.sql(&sql).await.unwrap();
        let plan = df.create_physical_plan().await.unwrap();
        assert!(displayable(plan.as_ref())
            .indent(true)
            .to_string()
            .contains("UnnestExec"));
        assert_eq!(
            collect(plan, ctx.ctx.task_ctx())
                .await
                .unwrap()
                .iter()
                .map(|b| b.num_rows())
                .sum::<usize>(),
            6
        );
    }
    assert!(loader.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn filter_before_loading_reads_only_the_selected_tile() {
    use datafusion_common::cast::as_struct_array;
    let (ctx, loader) = lazy_context().await;
    let sql = "SELECT RS_EnsureLoaded(t.tile) AS tile
        FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) t FROM r)
        WHERE t.x = 1 AND t.y = 0";
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let text = displayable(plan.as_ref()).indent(true).to_string();
    assert!(text.contains("UnnestExec"), "{text}");
    assert!(text.contains("RasterBatchSplitExec"), "{text}");
    let batches = collect(plan, ctx.ctx.task_ctx()).await.unwrap();
    let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
    let tiles = RasterStructArray::try_new(as_struct_array(batch.column(0)).unwrap()).unwrap();
    let tile = tiles.get(0).unwrap();
    let band = tile.band(0).unwrap();
    assert_eq!(
        band.nd_buffer().unwrap().as_contiguous().unwrap(),
        &[2, 3, 7, 8]
    );
    let requests = loader.requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].as_slice()[0].steps, 2);
    assert_eq!(requests[0].as_slice()[1].start, 2);
    assert_eq!(requests[0].as_slice()[1].steps, 2);
}

#[tokio::test]
async fn retiling_composes_views_and_pixel_functions_load_downstream() {
    let (ctx, loader) = lazy_context().await;
    let sql = "SELECT RS_Value(u.tile, 1, 1, 1) AS value FROM (
        SELECT UNNEST(RS_LazyTile(t.tile, 1, 1)) u FROM (
            SELECT UNNEST(RS_LazyTile(rast, 3, 2)) t FROM r
        ) WHERE t.x = 1 AND t.y = 1
    ) WHERE u.x = 1";
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    datafusion::assert_batches_eq!(
        [
            "+-------+",
            "| value |",
            "+-------+",
            "| 14.0  |",
            "+-------+"
        ],
        &batches
    );
    let requests = loader.requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    let v = requests[0].as_slice();
    assert_eq!(
        (v[0].start, v[0].steps, v[1].start, v[1].steps),
        (2, 1, 4, 1)
    );
}

#[tokio::test]
async fn rs_tile_padding_loads_pixels() {
    use datafusion_common::cast::as_struct_array;
    for args in ["2, 2, true, 99", "make_array(1), 2, 2, true, 99"] {
        let (ctx, loader) = lazy_context().await;
        let sql = format!("SELECT t.tile FROM (SELECT UNNEST(RS_Tile(rast, {args})) t FROM r) WHERE t.x = 2 AND t.y = 1");
        let batches = ctx.sql(&sql).await.unwrap().collect().await.unwrap();
        let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
        let tiles = RasterStructArray::try_new(as_struct_array(batch.column(0)).unwrap()).unwrap();
        let tile = tiles.get(0).unwrap();
        let band = tile.band(0).unwrap();
        assert!(band.is_indb());
        assert_eq!(
            band.nd_buffer().unwrap().as_contiguous().unwrap(),
            &[14, 99, 99, 99]
        );
        let requests = loader.requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].is_identity(&[3, 5]));
    }
}

#[tokio::test]
async fn padding_a_lazy_tile_from_the_full_source_cache_uses_its_view() {
    use datafusion_common::cast::as_struct_array;
    let (ctx, loader) = lazy_context().await;
    ctx.sql("SET sedona.raster.cache_max_bytes = 1024")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    // Warm the cache with the full source. The later load will share those bytes
    // with a non-contiguous 2x2 view instead of resolving the window in the loader.
    ctx.sql("SELECT RS_EnsureLoaded(rast) FROM r")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let sql = "SELECT u.tile FROM (
        SELECT UNNEST(RS_Tile(t.tile, 3, 3, true, 99)) u FROM (
            SELECT UNNEST(RS_LazyTile(rast, 2, 2)) t FROM r
        ) WHERE t.x = 1 AND t.y = 0
    )";
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
    let tiles = RasterStructArray::try_new(as_struct_array(batch.column(0)).unwrap()).unwrap();
    let tile = tiles.get(0).unwrap();
    let band = tile.band(0).unwrap();
    assert_eq!(
        band.nd_buffer().unwrap().as_contiguous().unwrap(),
        &[2, 3, 99, 7, 8, 99, 99, 99, 99]
    );
    assert_eq!(
        loader.requests.lock().unwrap().len(),
        1,
        "reuse the warm source cache"
    );
}

#[tokio::test]
async fn lazy_tile_rejects_padding_and_tile_still_loads_pixels() {
    let (ctx, loader) = lazy_context().await;
    for args in [
        "2, 2, false",
        "2, 2, true, 99",
        "make_array(1), 2, 2, false",
    ] {
        let error = match ctx
            .sql(&format!("SELECT RS_LazyTile(rast, {args}) FROM r"))
            .await
        {
            Ok(_) => panic!("padding overload must be rejected"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("rs_lazytile"), "{error}");
        assert!(error.contains("No kernel matching arguments"), "{error}");
    }
    assert!(loader.requests.lock().unwrap().is_empty());
    let batches = ctx
        .sql("SELECT t.tile FROM (SELECT UNNEST(RS_Tile(rast, 2, 2)) t FROM r)")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    assert_eq!(loader.requests.lock().unwrap().len(), 1);
    let rasters = RasterStructArray::try_new(
        datafusion_common::cast::as_struct_array(batches[0].column(0)).unwrap(),
    )
    .unwrap();
    assert!(rasters.get(0).unwrap().band(0).unwrap().is_indb());
}

#[tokio::test]
async fn plain_unnest_rebatches_before_pixel_consumption() {
    let (ctx, loader) = lazy_context().await;
    ctx.sql("SET sedona.raster.max_batch_bytes = 4")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let plan = ctx.sql("SELECT RS_Value(t.tile, 1, 1, 1) AS value FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) t FROM r)")
        .await.unwrap().create_physical_plan().await.unwrap();
    let text = displayable(plan.as_ref()).indent(true).to_string();
    assert!(text.contains("UnnestExec"), "{text}");
    assert!(text.contains("RasterBatchSplitExec"), "{text}");
    assert!(text.contains("rs_ensureloaded"), "{text}");
    let batches = collect(plan, ctx.ctx.task_ctx()).await.unwrap();
    assert_eq!(
        batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
        6
    );
    assert!(
        batches.len() > 1,
        "pixel results should arrive in multiple batches"
    );
    let mut values: Vec<f64> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow_array::Float64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    values.sort_by(f64::total_cmp);
    assert_eq!(values, vec![0., 2., 4., 10., 12., 14.]);
    let loads = loader.load_bytes.lock().unwrap();
    assert!(loads.len() > 1);
    assert!(loads.iter().all(|&bytes| bytes <= 4), "{loads:?}");
    assert_eq!(loads.iter().sum::<usize>(), 15);
}

#[tokio::test]
async fn indb_tiles_and_retiles_share_the_original_pixel_buffer() {
    use datafusion_common::cast::as_struct_array;
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    // More than 12 bytes, so Arrow stores this in a shared backing buffer.
    let source = RasterSpec::d2(5, 3)
        .crs(None)
        .band_values(&(0..15u8).collect::<Vec<_>>())
        .build();
    let rasters = RasterStructArray::try_new(&source).unwrap();
    let raster = rasters.get(0).unwrap();
    let band = raster.band(0).unwrap();
    let source_ptr = band.nd_buffer().unwrap().buffer.as_ptr();
    let schema = Arc::new(Schema::new(vec![SedonaType::Raster
        .to_storage_field("rast", false)
        .unwrap()]));
    ctx.ctx
        .register_batch(
            "r",
            RecordBatch::try_new(schema, vec![Arc::new(source.clone())]).unwrap(),
        )
        .unwrap();
    let batches = ctx
        .sql("SELECT t.tile FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) t FROM r)")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut count = 0;
    for batch in &batches {
        let tiles = RasterStructArray::try_new(as_struct_array(batch.column(0)).unwrap()).unwrap();
        for row in 0..batch.num_rows() {
            let tile = tiles.get(row).unwrap();
            let band = tile.band(0).unwrap();
            assert_eq!(band.nd_buffer().unwrap().buffer.as_ptr(), source_ptr);
            assert_eq!(band.raw_source_shape(), &[3, 5]);
            count += 1;
        }
    }
    assert_eq!(count, 6);
    let batches = ctx
        .sql(
            "SELECT u.tile, RS_Value(u.tile, 1, 1, 1) AS value FROM (
        SELECT UNNEST(RS_LazyTile(t.tile, 1, 1)) u FROM (
            SELECT UNNEST(RS_LazyTile(rast, 3, 2)) t FROM r
        ) WHERE t.x = 1 AND t.y = 1
    ) WHERE u.x = 1",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = batches.iter().find(|batch| batch.num_rows() > 0).unwrap();
    let tiles = RasterStructArray::try_new(as_struct_array(batch.column(0)).unwrap()).unwrap();
    let tile = tiles.get(0).unwrap();
    let band = tile.band(0).unwrap();
    let buffer = band.nd_buffer().unwrap();
    assert_eq!(buffer.buffer.as_ptr(), source_ptr);
    assert_eq!(buffer.offset, 14);
    assert_eq!(band.view().as_slice()[0].start, 2);
    assert_eq!(band.view().as_slice()[1].start, 4);
    assert_eq!(band.shape(), vec![1, 1]);
    assert_eq!(
        batch
            .column(1)
            .as_any()
            .downcast_ref::<arrow_array::Float64Array>()
            .unwrap()
            .value(0),
        14.
    );
}

#[tokio::test]
async fn tile_errors_identify_the_called_function() {
    let (ctx, _) = lazy_context().await;
    for name in ["RS_Tile", "RS_LazyTile"] {
        for (args, message) in [
            ("0, 2", "tile_width and tile_height must be >= 1"),
            ("make_array(2), 2, 2", "band 2 is out of range"),
            (
                "make_array(CAST(NULL AS BIGINT)), 2, 2",
                "band index must not be null",
            ),
        ] {
            let error = ctx
                .sql(&format!("SELECT {name}(rast, {args}) FROM r"))
                .await
                .unwrap()
                .collect()
                .await
                .unwrap_err()
                .to_string();
            assert!(error.contains(&format!("{name}: {message}")), "{error}");
        }
    }
}

fn register_raster(ctx: &SedonaContext, name: &str, raster: arrow_array::StructArray) {
    let schema = Arc::new(Schema::new(vec![SedonaType::Raster
        .to_storage_field("rast", false)
        .unwrap()]));
    ctx.ctx
        .register_batch(
            name,
            RecordBatch::try_new(schema, vec![Arc::new(raster)]).unwrap(),
        )
        .unwrap();
}

#[tokio::test]
async fn lazy_tiles_and_retiles_preserve_georeferencing() {
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    let spec = RasterSpec::d2(5, 3)
        .crs(Some("EPSG:3857"))
        .transform([100., 2., 0.5, 200., 0.25, -3.])
        .band(BandDataType::UInt8);
    for source in [
        spec.clone().build(),
        spec.outdb("missing://not-read", Some("gdal")).build(),
    ] {
        register_raster(&ctx, "georef", source);
        let first = "SELECT t.tile AS rast FROM (SELECT UNNEST(RS_LazyTile(rast, 3, 2)) t FROM georef) WHERE t.x = 1 AND t.y = 1";
        let second = format!("SELECT t.tile AS rast FROM (SELECT UNNEST(RS_LazyTile(rast, 1, 1)) t FROM ({first})) WHERE t.x = 1");
        for (query, x, y) in [(first.to_string(), 107., 194.75), (second, 109., 195.)] {
            let batches = ctx
                .sql(&format!(
                    "SELECT RS_UpperLeftX(rast), RS_UpperLeftY(rast), RS_SRID(rast) FROM ({query})"
                ))
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
            let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
            assert_eq!(
                datafusion_common::ScalarValue::try_from_array(batch.column(0), 0).unwrap(),
                datafusion_common::ScalarValue::Float64(Some(x))
            );
            assert_eq!(
                datafusion_common::ScalarValue::try_from_array(batch.column(1), 0).unwrap(),
                datafusion_common::ScalarValue::Float64(Some(y))
            );
            assert_eq!(
                datafusion_common::ScalarValue::try_from_array(batch.column(2), 0)
                    .unwrap()
                    .to_string(),
                "3857"
            );
        }
        ctx.ctx.deregister_table("georef").unwrap();
    }
}

#[tokio::test]
async fn nd_retiling_and_padding_use_composed_cached_views() {
    use datafusion_common::cast::as_struct_array;
    use sedona_raster::builder::{RasterBuilder, RasterOverrides};
    use sedona_raster::traits::{BandOverrides, Override};
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    let loader = Arc::new(RecordingLoader::default());
    ctx.register_raster_loader(loader.clone());
    let source = RasterSpec::nd(&["time", "y", "x"], &[3, 4, 5])
        .crs(None)
        .band(BandDataType::UInt8)
        .outdb("missing://source#band=1", Some("tile-test"))
        .build();
    register_raster(&ctx, "full_source", source.clone());
    let warm = ctx
        .sql("SELECT RS_EnsureLoaded(rast) FROM full_source")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let warm_rasters =
        RasterStructArray::try_new(as_struct_array(warm[0].column(0)).unwrap()).unwrap();
    let warm_raster = warm_rasters.get(0).unwrap();
    let warm_band = warm_raster.band(0).unwrap();
    let source_ptr = warm_band.nd_buffer().unwrap().buffer.as_ptr();
    // Begin with a non-identity time view, so composition must preserve the
    // leading-axis offset as well as the two spatial offsets.
    let rasters = RasterStructArray::try_new(&source).unwrap();
    let raster = rasters.get(0).unwrap();
    let mut entries = ViewEntries::identity_for_shape(&[3, 4, 5])
        .as_slice()
        .to_vec();
    entries[0].start = 1;
    entries[0].steps = 2;
    let view = ViewEntries::new(entries);
    let mut builder = RasterBuilder::new(1);
    builder
        .start_raster_from(&raster, RasterOverrides::default())
        .unwrap();
    raster
        .band(0)
        .unwrap()
        .copy_into(
            &mut builder,
            BandOverrides {
                view: Override::Set(&view),
                ..Default::default()
            },
        )
        .unwrap();
    builder.finish_band().unwrap();
    builder.finish_raster().unwrap();
    register_raster(&ctx, "time_view", builder.finish().unwrap());
    let first = "SELECT t.tile AS rast FROM (SELECT UNNEST(RS_LazyTile(rast, 4, 3)) t FROM time_view) WHERE t.x = 0 AND t.y = 0";
    let retiled = format!("SELECT t.tile AS rast FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) t FROM ({first})) WHERE t.x = 1 AND t.y = 0");
    let batches = ctx
        .sql(&format!("SELECT RS_EnsureLoaded(rast) FROM ({retiled})"))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let tiles = RasterStructArray::try_new(as_struct_array(batches[0].column(0)).unwrap()).unwrap();
    let tile = tiles.get(0).unwrap();
    let band = tile.band(0).unwrap();
    assert_eq!(band.raw_source_shape(), &[3, 4, 5]);
    assert_eq!(band.shape(), &[2, 2, 2]);
    let entries = band.view().as_slice();
    assert_eq!(
        entries
            .iter()
            .map(|v| (v.source_axis, v.start, v.step, v.steps))
            .collect::<Vec<_>>(),
        vec![(0, 1, 1, 2), (1, 0, 1, 2), (2, 2, 1, 2)]
    );
    let buffer = band.nd_buffer().unwrap();
    assert_eq!(buffer.offset, 22);
    assert_eq!(buffer.strides, &[20, 5, 1]);
    assert!(!buffer.is_contiguous());
    assert_eq!(buffer.buffer.as_ptr(), source_ptr);
    let batches = ctx
        .sql(&format!(
            "SELECT t.tile FROM (SELECT UNNEST(RS_Tile(rast, 3, 3, true, 99)) t FROM ({retiled}))"
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let tiles = RasterStructArray::try_new(as_struct_array(batches[0].column(0)).unwrap()).unwrap();
    let tile = tiles.get(0).unwrap();
    let band = tile.band(0).unwrap();
    assert_eq!(band.shape(), &[2, 3, 3]);
    assert_eq!(
        band.nd_buffer().unwrap().as_contiguous().unwrap(),
        &[22, 23, 99, 27, 28, 99, 99, 99, 99, 42, 43, 99, 47, 48, 99, 99, 99, 99]
    );
    assert_eq!(
        loader.requests.lock().unwrap().len(),
        1,
        "all tile reads must reuse the cached full source"
    );
}

#[cfg(feature = "gdal")]
#[tokio::test]
async fn gdal_default_cache_preserves_lazy_tile_descriptions_and_values() {
    use datafusion_common::cast::as_struct_array;
    use sedona_gdal::raster::types::Buffer as GdalBuffer;

    async fn check_geotiff_export(ctx: &SedonaContext) {
        for function in ["RS_LazyTile", "RS_Tile"] {
            let batches = ctx
                .sql(&format!(
                    "SELECT RS_FromGDALRaster(RS_AsGeoTiff(RS_EnsureLoaded(t.tile))) AS rast
                     FROM (SELECT UNNEST({function}(rast, 2, 2)) t FROM geotiff)
                     WHERE t.x = 1 AND t.y = 0"
                ))
                .await
                .unwrap()
                .collect()
                .await
                .unwrap();
            let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
            let rasters =
                RasterStructArray::try_new(as_struct_array(batch.column(0)).unwrap()).unwrap();
            let raster = rasters.get(0).unwrap();
            assert_eq!(raster.width().unwrap(), 2);
            assert_eq!(raster.height().unwrap(), 2);
            assert_eq!(raster.transform(), &[2., 1., 0., 0., 0., -1.]);
            assert_eq!(
                raster
                    .band(0)
                    .unwrap()
                    .nd_buffer()
                    .unwrap()
                    .as_contiguous()
                    .unwrap(),
                &[2, 3, 7, 8]
            );
        }
    }

    let tmp = tempfile::TempDir::new().unwrap();
    let path = tmp.path().join("lazy-tiles.tif");
    sedona_gdal::global::with_global_gdal(|gdal| {
        let driver = gdal.get_driver_by_name("GTiff").unwrap();
        let dataset = driver
            .create_with_band_type::<u8>(path.to_str().unwrap(), 5, 3, 1)
            .unwrap();
        dataset
            .set_geo_transform(&[0., 1., 0., 0., 0., -1.])
            .unwrap();
        dataset
            .rasterband(1)
            .unwrap()
            .write(
                (0, 0),
                (5, 3),
                &mut GdalBuffer::new((5, 3), (0..15u8).collect()),
            )
            .unwrap();
    })
    .unwrap();
    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    // Keep default caching and the context's real GdalLoader.
    let metadata = ctx
        .sql(&format!(
            "SELECT RS_FromPath('{}') AS rast",
            path.to_str().unwrap().replace('\'', "''")
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    ctx.ctx
        .register_batch("geotiff", metadata[0].clone())
        .unwrap();
    // Export succeeds for a cold window read and must also succeed when the
    // full source is cached and the same tile becomes a strided buffer view.
    check_geotiff_export(&ctx).await;
    let warm = ctx
        .sql("SELECT RS_EnsureLoaded(rast) FROM geotiff")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let sources = RasterStructArray::try_new(as_struct_array(warm[0].column(0)).unwrap()).unwrap();
    let source = sources.get(0).unwrap();
    let band = source.band(0).unwrap();
    let source_ptr = band.nd_buffer().unwrap().buffer.as_ptr();
    // Keep the warm result alive: matching its buffer pointer below proves
    // cache reuse rather than a newly allocated packed window from GDAL.
    let batches = ctx
        .sql(
            "SELECT RS_EnsureLoaded(t.tile) AS tile, RS_Value(t.tile, 2, 2, 1) AS value
         FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) t FROM geotiff)
         WHERE t.x = 1 AND t.y = 0",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
    let tiles = RasterStructArray::try_new(as_struct_array(batch.column(0)).unwrap()).unwrap();
    let tile = tiles.get(0).unwrap();
    let band = tile.band(0).unwrap();
    assert_eq!(band.raw_source_shape(), &[3, 5]);
    assert_eq!(band.shape(), &[2, 2]);
    let buffer = band.nd_buffer().unwrap();
    assert_eq!(buffer.buffer.as_ptr(), source_ptr);
    assert_eq!(buffer.offset, 2);
    assert_eq!(buffer.strides, &[5, 1]);
    assert!(!buffer.is_contiguous());
    assert_eq!(
        batch
            .column(1)
            .as_any()
            .downcast_ref::<arrow_array::Float64Array>()
            .unwrap()
            .value(0),
        8.
    );
    check_geotiff_export(&ctx).await;
}

#[tokio::test]
async fn lazy_tile_works_with_contiguous_requiring_udfs_via_ensure_contiguous() {
    use arrow_array::cast::as_struct_array;
    use sedona_raster::array::RasterStructArray;
    use sedona_raster::traits::RasterRef;

    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    // 4x4 two-band raster so RS_LazyTile(rast, 2, 2) produces strided 2x2
    // views (source stride 4 != width 2).
    let b0: Vec<u8> = (1..=16).collect();
    let b1: Vec<u8> = (101..=116).collect();
    let raster = RasterSpec::d2(4, 4)
        .transform([0.0, 1.0, 0.0, 4.0, 0.0, -1.0])
        .crs(None)
        .band_values(&b0)
        .band_values(&b1)
        .build();
    let schema = Arc::new(Schema::new(vec![SedonaType::Raster
        .to_storage_field("rast", false)
        .unwrap()]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(raster)]).unwrap();
    ctx.ctx.register_batch("r", batch).unwrap();

    // Verify the logical plan injects rs_ensurecontiguous for RS_BandToDim and
    // produces the exact same bytes as eager RS_Tile.
    let df = ctx
        .sql(
            "SELECT RS_BandToDim(t.tile, 'b') AS stacked
             FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) AS t FROM r)
             WHERE t.x = 0 AND t.y = 0",
        )
        .await
        .unwrap();
    let plan_str = df
        .clone()
        .into_optimized_plan()
        .unwrap()
        .display_indent()
        .to_string();
    assert!(
        plan_str.contains("rs_ensurecontiguous"),
        "expected optimizer to inject rs_ensurecontiguous:\n{plan_str}"
    );
    let lazy_batches = df.collect().await.unwrap();
    let lazy_batch = lazy_batches.iter().find(|b| b.num_rows() > 0).unwrap();
    let lazy_arr = RasterStructArray::try_new(as_struct_array(lazy_batch.column(0))).unwrap();
    let lazy_raster = lazy_arr.get(0).unwrap();
    let lazy_band = lazy_raster.band(0).unwrap();
    assert_eq!(lazy_band.shape(), &[2, 2, 2]);
    assert_eq!(
        lazy_band.nd_buffer().unwrap().as_contiguous().unwrap(),
        &[1, 2, 5, 6, 101, 102, 105, 106]
    );

    // RS_Slice on RS_LazyTile output (after stacking bands into a dim).
    let sliced_batches = ctx
        .sql(
            "SELECT RS_Slice(RS_BandToDim(t.tile, 'b'), 'b', 1) AS sliced
             FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) AS t FROM r)
             WHERE t.x = 0 AND t.y = 0",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let sliced_batch = sliced_batches.iter().find(|b| b.num_rows() > 0).unwrap();
    let sliced_arr = RasterStructArray::try_new(as_struct_array(sliced_batch.column(0))).unwrap();
    assert_eq!(
        sliced_arr
            .get(0)
            .unwrap()
            .band(0)
            .unwrap()
            .nd_buffer()
            .unwrap()
            .as_contiguous()
            .unwrap(),
        &[101, 102, 105, 106]
    );

    // RS_Clip still requires contiguous band bytes via the planner, while
    // zonal stats repack only the selected band after the overlap check.
    let clip_sql =
        "SELECT RS_Clip(t.tile, 1, ST_GeomFromText('POLYGON((0 2, 2 2, 2 4, 0 4, 0 2))'))
         FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) AS t FROM r)";
    let plan_str = ctx
        .sql(clip_sql)
        .await
        .unwrap()
        .into_optimized_plan()
        .unwrap()
        .display_indent()
        .to_string();
    assert!(
        plan_str.contains("rs_ensurecontiguous"),
        "expected optimizer to inject rs_ensurecontiguous for `{clip_sql}`:\n{plan_str}"
    );
    for sql in [
        "SELECT RS_ZonalStats(t.tile, ST_GeomFromText('POLYGON((0 2, 2 2, 2 4, 0 4, 0 2))'), 'sum')
         FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) AS t FROM r)",
        "SELECT RS_ZonalStatsAll(t.tile, ST_GeomFromText('POLYGON((0 2, 2 2, 2 4, 0 4, 0 2))'), 1)
         FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) AS t FROM r)",
    ] {
        let plan_str = ctx
            .sql(sql)
            .await
            .unwrap()
            .into_optimized_plan()
            .unwrap()
            .display_indent()
            .to_string();
        assert!(
            !plan_str.contains("rs_ensurecontiguous"),
            "expected optimizer not to inject rs_ensurecontiguous for `{sql}`:\n{plan_str}"
        );
    }
}

#[cfg(feature = "gdal")]
#[tokio::test]
async fn lazy_tile_works_with_gdal_clip_and_zonal_stats_via_ensure_contiguous() {
    use arrow_array::cast::as_struct_array;
    use sedona_raster::array::RasterStructArray;
    use sedona_raster::traits::RasterRef;

    let ctx = SedonaContext::new_local_interactive().await.unwrap();
    let b0: Vec<u8> = (1..=16).collect();
    let raster = RasterSpec::d2(4, 4)
        .transform([0.0, 1.0, 0.0, 4.0, 0.0, -1.0])
        .crs(None)
        .band_values(&b0)
        .build();
    let schema = Arc::new(Schema::new(vec![SedonaType::Raster
        .to_storage_field("rast", false)
        .unwrap()]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(raster)]).unwrap();
    ctx.ctx.register_batch("r", batch).unwrap();

    // RS_Clip on RS_LazyTile output
    let clip_batches = ctx
        .sql(
            "SELECT RS_Clip(t.tile, 1, ST_GeomFromText('POLYGON((0 2, 2 2, 2 4, 0 4, 0 2))'))
             FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) AS t FROM r)
             WHERE t.x = 0 AND t.y = 0",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let clip_batch = clip_batches.iter().find(|b| b.num_rows() > 0).unwrap();
    let clip_arr = RasterStructArray::try_new(as_struct_array(clip_batch.column(0))).unwrap();
    assert_eq!(
        clip_arr
            .get(0)
            .unwrap()
            .band(0)
            .unwrap()
            .nd_buffer()
            .unwrap()
            .as_contiguous()
            .unwrap(),
        &[1, 2, 5, 6]
    );

    // RS_ZonalStats on RS_LazyTile output
    let zonal_batches = ctx
        .sql(
            "SELECT RS_ZonalStats(t.tile, ST_GeomFromText('POLYGON((0 2, 2 2, 2 4, 0 4, 0 2))'), 'sum')
             FROM (SELECT UNNEST(RS_LazyTile(rast, 2, 2)) AS t FROM r)
             WHERE t.x = 0 AND t.y = 0",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let zonal_batch = zonal_batches.iter().find(|b| b.num_rows() > 0).unwrap();
    let sum_val = zonal_batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Float64Array>()
        .unwrap()
        .value(0);
    // Top-left 2x2 tile of 1..=16 is [1, 2, 5, 6] => sum = 14.0
    assert_eq!(sum_val, 14.0);
}

#[cfg(feature = "gdal")]
#[tokio::test]
async fn zonal_stats_materialize_only_selected_band_after_overlap_check() {
    use arrow_array::{Float64Array, StructArray};
    use sedona_raster::builder::{RasterBuilder, StartBandArgs};
    use sedona_raster::view_entries::{ViewEntries, ViewEntry};

    let ctx = SedonaContext::new_local_interactive().await.unwrap();

    // 2x2 two-band raster. Band 1 is a normal contiguous band; band 2 is an
    // unused broadcast band with an extra leading dimension whose materialized
    // size exceeds the 2 GiB band limit. Selecting band 1 must never touch it.
    let mut builder = RasterBuilder::new(1);
    builder
        .start_raster_nd(&[0.0, 1.0, 0.0, 2.0, 0.0, -1.0], &["x", "y"], &[2, 2], None)
        .unwrap();
    builder
        .start_band(StartBandArgs::new(
            &["y", "x"],
            &[2, 2],
            BandDataType::UInt8,
        ))
        .unwrap();
    builder.band_data_writer().append_value(vec![1u8, 2, 3, 4]);
    builder.finish_band().unwrap();

    let huge = 1_000_000_000i64;
    let view = ViewEntries::new(vec![
        ViewEntry {
            source_axis: 0,
            start: 0,
            step: 0,
            steps: huge,
        },
        ViewEntry {
            source_axis: 1,
            start: 0,
            step: 1,
            steps: 2,
        },
        ViewEntry {
            source_axis: 2,
            start: 0,
            step: 1,
            steps: 2,
        },
    ]);
    builder
        .start_band(StartBandArgs {
            view: Some(&view),
            ..StartBandArgs::new(&["z", "y", "x"], &[1, 2, 2], BandDataType::UInt8)
        })
        .unwrap();
    builder.band_data_writer().append_value(vec![0u8; 4]);
    builder.finish_band().unwrap();
    builder.finish_raster().unwrap();
    let raster = builder.finish().unwrap();

    let schema = Arc::new(Schema::new(vec![SedonaType::Raster
        .to_storage_field("rast", false)
        .unwrap()]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(raster)]).unwrap();
    ctx.ctx.register_batch("r", batch).unwrap();

    let batches = ctx
        .sql(
            "SELECT
                 RS_ZonalStats(rast, ST_GeomFromText('POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))'), 1, 'sum') AS s,
                 RS_ZonalStatsAll(rast, ST_GeomFromText('POLYGON((0 0, 2 0, 2 2, 0 2, 0 0))'), 1) AS a
             FROM r",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = batches.iter().find(|b| b.num_rows() > 0).unwrap();
    let sum_val = batch
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .value(0);
    assert_eq!(sum_val, 10.0);
    let all_stats = batch
        .column(1)
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    assert_eq!(
        all_stats
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        4
    );
    assert_eq!(
        all_stats
            .column(1)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0),
        10.0
    );
}
