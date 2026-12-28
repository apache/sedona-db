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

use std::sync::Arc;

use arrow_array::StructArray;
use arrow_array::builder::{
    Float64Builder, Int32Builder, Int64Builder, UInt32Builder, UInt64Builder,
};
use arrow_buffer::NullBufferBuilder;
use arrow_schema::{DataType, Field, Fields};
use datafusion_common::config::ConfigOptions;
use datafusion_common::error::Result;
use datafusion_expr::{ColumnarValue, Volatility};
use sedona_expr::scalar_udf::{SedonaScalarKernel, SedonaScalarUDF};
use sedona_raster::error::RasterResultExt;
use sedona_raster::traits::RasterRef;
use sedona_schema::crs::deserialize_crs;
use sedona_schema::{datatypes::SedonaType, matchers::ArgMatcher};

use crate::gdal_common::{gdal_band_source, with_gdal};
use crate::gdal_dataset_provider::{configure_thread_local_options, thread_local_provider};

pub fn rs_metadata_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "rs_metadata",
        vec![Arc::new(RsMetaData {})],
        Volatility::Immutable,
    )
}

fn metadata_struct_fields() -> Fields {
    Fields::from(vec![
        Field::new("upperLeftX", DataType::Float64, true),
        Field::new("upperLeftY", DataType::Float64, true),
        Field::new("gridWidth", DataType::Int64, true),
        Field::new("gridHeight", DataType::Int64, true),
        Field::new("scaleX", DataType::Float64, true),
        Field::new("scaleY", DataType::Float64, true),
        Field::new("skewX", DataType::Float64, true),
        Field::new("skewY", DataType::Float64, true),
        Field::new("srid", DataType::Int32, true),
        Field::new("numSampleDimensions", DataType::UInt32, true),
        Field::new("tileWidth", DataType::UInt64, true),
        Field::new("tileHeight", DataType::UInt64, true),
    ])
}

#[derive(Debug)]
struct RsMetaData {}

impl SedonaScalarKernel for RsMetaData {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        let matcher = ArgMatcher::new(
            vec![ArgMatcher::is_raster()],
            SedonaType::Arrow(DataType::Struct(metadata_struct_fields())),
        );

        matcher.match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        self.invoke_batch_from_args(arg_types, args, &SedonaType::Arrow(DataType::Null), 0, None)
    }

    fn invoke_batch_from_args(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
        _return_type: &SedonaType,
        _num_rows: usize,
        config_options: Option<&ConfigOptions>,
    ) -> Result<ColumnarValue> {
        let executor = sedona_raster_functions::RasterExecutor::new(arg_types, args);
        let capacity = executor.num_iterations();

        let mut upper_left_x_builder = Float64Builder::with_capacity(capacity);
        let mut upper_left_y_builder = Float64Builder::with_capacity(capacity);
        let mut grid_width_builder = Int64Builder::with_capacity(capacity);
        let mut grid_height_builder = Int64Builder::with_capacity(capacity);
        let mut scale_x_builder = Float64Builder::with_capacity(capacity);
        let mut scale_y_builder = Float64Builder::with_capacity(capacity);
        let mut skew_x_builder = Float64Builder::with_capacity(capacity);
        let mut skew_y_builder = Float64Builder::with_capacity(capacity);
        let mut srid_builder = Int32Builder::with_capacity(capacity);
        let mut num_bands_builder = UInt32Builder::with_capacity(capacity);
        let mut tile_width_builder = UInt64Builder::with_capacity(capacity);
        let mut tile_height_builder = UInt64Builder::with_capacity(capacity);
        let mut struct_validity = NullBufferBuilder::new(capacity);

        with_gdal(|gdal| {
            configure_thread_local_options(gdal, config_options)?;
            let provider = thread_local_provider(gdal).context("Failed to init GDAL provider")?;

            executor.execute_raster_void(|_i, raster_opt| {
                match raster_opt {
                    None => {
                        struct_validity.append(false);
                        upper_left_x_builder.append_null();
                        upper_left_y_builder.append_null();
                        grid_width_builder.append_null();
                        grid_height_builder.append_null();
                        scale_x_builder.append_null();
                        scale_y_builder.append_null();
                        skew_x_builder.append_null();
                        skew_y_builder.append_null();
                        srid_builder.append_null();
                        num_bands_builder.append_null();
                        tile_width_builder.append_null();
                        tile_height_builder.append_null();
                    }
                    Some(raster) => {
                        struct_validity.append(true);
                        let transform = raster.transform();
                        let num_bands = raster.num_bands() as u32;

                        upper_left_x_builder.append_value(transform[0]);
                        upper_left_y_builder.append_value(transform[3]);
                        grid_width_builder.append_value(raster.width()?);
                        grid_height_builder.append_value(raster.height()?);
                        scale_x_builder.append_value(transform[1]);
                        scale_y_builder.append_value(transform[5]);
                        skew_x_builder.append_value(transform[2]);
                        skew_y_builder.append_value(transform[4]);

                        let srid = match raster.crs() {
                            None => 0i32,
                            Some(crs_str) => match deserialize_crs(crs_str) {
                                Ok(Some(crs_ref)) => crs_ref
                                    .srid()
                                    .ok()
                                    .flatten()
                                    .and_then(|s| i32::try_from(s).ok())
                                    .unwrap_or(0),
                                _ => 0i32,
                            },
                        };
                        srid_builder.append_value(srid);

                        num_bands_builder.append_value(num_bands);

                        if num_bands == 0 {
                            tile_width_builder.append_value(0);
                            tile_height_builder.append_value(0);
                        } else if has_band_gdal_cannot_open(raster)? {
                            // Such a band is one stored tile or chunk.
                            tile_width_builder.append_value(raster.width()? as u64);
                            tile_height_builder.append_value(raster.height()? as u64);
                        } else {
                            let dataset = provider
                                .raster_ref_to_gdal(raster)
                                .context("Failed to create GDAL dataset")?;
                            let band1 = dataset
                                .as_dataset()
                                .rasterband(1)
                                .context("Failed to get band 1")?;
                            let (block_x, block_y) = band1.block_size();
                            tile_width_builder.append_value(block_x as u64);
                            tile_height_builder.append_value(block_y as u64);
                        }
                    }
                }
                Ok(())
            })
        })?;

        let struct_array = StructArray::new(
            metadata_struct_fields(),
            vec![
                Arc::new(upper_left_x_builder.finish()),
                Arc::new(upper_left_y_builder.finish()),
                Arc::new(grid_width_builder.finish()),
                Arc::new(grid_height_builder.finish()),
                Arc::new(scale_x_builder.finish()),
                Arc::new(scale_y_builder.finish()),
                Arc::new(skew_x_builder.finish()),
                Arc::new(skew_y_builder.finish()),
                Arc::new(srid_builder.finish()),
                Arc::new(num_bands_builder.finish()),
                Arc::new(tile_width_builder.finish()),
                Arc::new(tile_height_builder.finish()),
            ],
            struct_validity.finish(),
        );

        executor.finish(Arc::new(struct_array))
    }
}

/// Whether an out-db band of `raster` is decoded by codecs from its chunk,
/// rather than read by GDAL from a file.
fn has_band_gdal_cannot_open(raster: &dyn RasterRef) -> Result<bool> {
    for band_idx in 0..raster.num_bands() {
        let band = raster.band(band_idx)?;
        if !band.is_indb() && gdal_band_source(band.as_ref()).is_err() {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{
        Array, cast::AsArray, types::Float64Type, types::Int32Type, types::Int64Type,
        types::UInt32Type, types::UInt64Type,
    };
    use datafusion_common::ScalarValue;
    use datafusion_expr::ScalarUDF;
    use sedona_raster::array::RasterStructArray;
    use sedona_raster::builder::RasterBuilder;
    use sedona_schema::datatypes::RASTER;
    use sedona_schema::raster::BandDataType;
    use sedona_testing::{
        rasters::{InDbTestBand, build_in_db_raster, generate_multi_band_raster},
        testers::ScalarUdfTester,
    };
    use tempfile::TempDir;

    const UPPER_LEFT_X: usize = 0;
    const UPPER_LEFT_Y: usize = 1;
    const GRID_WIDTH: usize = 2;
    const GRID_HEIGHT: usize = 3;
    const SCALE_X: usize = 4;
    const SCALE_Y: usize = 5;
    const SKEW_X: usize = 6;
    const SKEW_Y: usize = 7;
    const SRID: usize = 8;
    const NUM_SAMPLE_DIMENSIONS: usize = 9;
    const TILE_WIDTH: usize = 10;
    const TILE_HEIGHT: usize = 11;

    fn write_test_geotiff() -> (StructArray, usize, usize) {
        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("rs_metadata_test.tif");
        let path_str = path.to_str().unwrap().to_string();

        with_gdal(|gdal| {
            let driver = gdal.get_driver_by_name("GTiff").unwrap();
            let dataset = driver
                .create_with_band_type::<u8>(&path_str, 10, 7, 1)
                .unwrap();
            dataset
                .set_geo_transform(&[100.0, 2.0, 0.0, 200.0, 0.0, -2.0])
                .unwrap();
            dataset.set_projection("EPSG:4326").unwrap();

            let band = dataset.rasterband(1).unwrap();
            band.set_no_data_value(Some(255.0)).unwrap();

            let raster_array = crate::utils::dataset_to_indb_raster(&dataset)?;
            let raster_struct = RasterStructArray::try_new(&raster_array)?;
            let raster = raster_struct.get(0).unwrap();
            let provider = thread_local_provider(gdal).unwrap();
            let provider_dataset = provider.raster_ref_to_gdal(&raster).unwrap();
            let provider_band = provider_dataset.as_dataset().rasterband(1).unwrap();
            let (block_x, block_y) = provider_band.block_size();

            Ok::<_, datafusion_common::DataFusionError>((raster_array, block_x, block_y))
        })
        .unwrap()
    }

    fn build_zero_band_raster() -> StructArray {
        let mut builder = RasterBuilder::new(1);
        builder
            .start_raster_2d(4, 3, 11.0, 22.0, 0.5, -0.5, 0.0, 0.0, Some("EPSG:4326"))
            .unwrap();
        builder.finish_raster().unwrap();
        builder.finish().unwrap()
    }

    fn build_no_crs_raster() -> StructArray {
        build_in_db_raster(
            4,
            3,
            [7.0, 1.0, 0.0, 8.0, 0.0, -1.0],
            None,
            &[InDbTestBand {
                datatype: BandDataType::UInt8,
                nodata_value: None,
                data: (1u8..=12).collect(),
            }],
        )
    }

    fn metadata_udf_tester() -> ScalarUdfTester {
        let udf: ScalarUDF = rs_metadata_udf().into();
        ScalarUdfTester::new(udf, vec![RASTER])
    }

    fn invoke_array_result(raster_array: StructArray) -> StructArray {
        metadata_udf_tester()
            .invoke_array(Arc::new(raster_array))
            .unwrap()
            .as_struct()
            .clone()
    }

    fn assert_scalar_result(result: ScalarValue) -> Arc<StructArray> {
        match result {
            ScalarValue::Struct(struct_array) => struct_array,
            other => panic!("Expected struct scalar result, got {other:?}"),
        }
    }

    fn uint64_value(struct_array: &StructArray, column: usize, row: usize) -> u64 {
        struct_array
            .column(column)
            .as_primitive::<UInt64Type>()
            .value(row)
    }

    fn int64_value(struct_array: &StructArray, column: usize, row: usize) -> i64 {
        struct_array
            .column(column)
            .as_primitive::<Int64Type>()
            .value(row)
    }

    fn uint32_value(struct_array: &StructArray, column: usize, row: usize) -> u32 {
        struct_array
            .column(column)
            .as_primitive::<UInt32Type>()
            .value(row)
    }

    fn int32_value(struct_array: &StructArray, column: usize, row: usize) -> i32 {
        struct_array
            .column(column)
            .as_primitive::<Int32Type>()
            .value(row)
    }

    fn float64_value(struct_array: &StructArray, column: usize, row: usize) -> f64 {
        struct_array
            .column(column)
            .as_primitive::<Float64Type>()
            .value(row)
    }

    #[test]
    fn rs_metadata_udf_docs() {
        let udf: ScalarUDF = rs_metadata_udf().into();
        assert_eq!(udf.name(), "rs_metadata");
        tester_assert_return_type_is_struct_with_uint32_num_bands(udf);
    }

    fn tester_assert_return_type_is_struct_with_uint32_num_bands(udf: ScalarUDF) {
        let tester = ScalarUdfTester::new(udf, vec![RASTER]);
        tester.assert_return_type(DataType::Struct(metadata_struct_fields()));
    }

    #[test]
    fn rs_metadata_returns_expected_fields_for_single_band_raster() {
        let (raster_array, block_x, block_y) = write_test_geotiff();

        let struct_array = invoke_array_result(raster_array);

        assert_eq!(float64_value(&struct_array, UPPER_LEFT_X, 0), 100.0);
        assert_eq!(float64_value(&struct_array, UPPER_LEFT_Y, 0), 200.0);
        assert_eq!(int64_value(&struct_array, GRID_WIDTH, 0), 10);
        assert_eq!(int64_value(&struct_array, GRID_HEIGHT, 0), 7);
        assert_eq!(float64_value(&struct_array, SCALE_X, 0), 2.0);
        assert_eq!(float64_value(&struct_array, SCALE_Y, 0), -2.0);
        assert_eq!(float64_value(&struct_array, SKEW_X, 0), 0.0);
        assert_eq!(float64_value(&struct_array, SKEW_Y, 0), 0.0);
        assert_eq!(int32_value(&struct_array, SRID, 0), 4326);
        assert_eq!(uint32_value(&struct_array, NUM_SAMPLE_DIMENSIONS, 0), 1);
        assert_eq!(uint64_value(&struct_array, TILE_WIDTH, 0), block_x as u64);
        assert_eq!(uint64_value(&struct_array, TILE_HEIGHT, 0), block_y as u64);
    }

    #[test]
    fn rs_metadata_reports_band_count_for_multi_band_raster() {
        let struct_array = invoke_array_result(generate_multi_band_raster());

        assert_eq!(uint32_value(&struct_array, NUM_SAMPLE_DIMENSIONS, 0), 3);
    }

    #[test]
    fn rs_metadata_returns_zero_srid_without_crs() {
        let struct_array = invoke_array_result(build_no_crs_raster());

        assert_eq!(int32_value(&struct_array, SRID, 0), 0);
    }

    #[test]
    fn rs_metadata_zero_band_raster_returns_zero_tile_dimensions() {
        let struct_array = invoke_array_result(build_zero_band_raster());

        assert_eq!(uint32_value(&struct_array, NUM_SAMPLE_DIMENSIONS, 0), 0);
        assert_eq!(uint64_value(&struct_array, TILE_WIDTH, 0), 0);
        assert_eq!(uint64_value(&struct_array, TILE_HEIGHT, 0), 0);
    }

    #[test]
    fn rs_metadata_scalar_ignores_num_rows_for_shape() {
        let (raster_array, block_x, block_y) = write_test_geotiff();
        let scalar_raster = ScalarValue::Struct(Arc::new(raster_array.clone()));

        let result = RsMetaData {}
            .invoke_batch_from_args(
                &[RASTER],
                &[ColumnarValue::Scalar(scalar_raster)],
                &SedonaType::Arrow(DataType::Null),
                32,
                None,
            )
            .expect("Should invoke successfully for scalar raster with larger num_rows");

        let scalar_struct = match result {
            ColumnarValue::Scalar(scalar) => assert_scalar_result(scalar),
            other => panic!("Expected scalar result, got {other:?}"),
        };

        assert_eq!(scalar_struct.len(), 1);
        assert_eq!(uint32_value(&scalar_struct, NUM_SAMPLE_DIMENSIONS, 0), 1);
        assert_eq!(uint64_value(&scalar_struct, TILE_WIDTH, 0), block_x as u64);
        assert_eq!(uint64_value(&scalar_struct, TILE_HEIGHT, 0), block_y as u64);
    }

    #[test]
    fn rs_metadata_null_input_propagates_nulls() {
        let mut builder = RasterBuilder::new(1);
        builder.append_null().unwrap();
        let raster_array = builder.finish().unwrap();

        let struct_array = invoke_array_result(raster_array);

        assert!(struct_array.is_null(0));

        for column in struct_array.columns() {
            assert!(column.is_null(0));
        }
    }
}
