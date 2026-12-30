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

use datafusion_datasource::file_format::FileFormatFactory;
use sedona_expr::function_set::FunctionSet;

use crate::GdalRasterFileFormatFactory;

/// Export the GDAL-backed file formats registered by default.
pub fn default_file_format_factories() -> Vec<Arc<dyn FileFormatFactory>> {
    vec![
        Arc::new(GdalRasterFileFormatFactory::new("tif")),
        Arc::new(GdalRasterFileFormatFactory::new("tiff")),
        Arc::new(GdalRasterFileFormatFactory::new("mrf")),
    ]
}

/// Export the set of GDAL-backed functions defined in this crate.
pub fn default_function_set() -> FunctionSet {
    let mut function_set = FunctionSet::new();
    function_set.insert_scalar_udf(crate::rs_as_geotiff::rs_as_geotiff_udf());
    function_set.insert_scalar_udf(crate::rs_as_raster::rs_as_raster_udf());
    function_set.insert_scalar_udf(crate::rs_clip::rs_clip_udf());
    function_set.insert_scalar_udf(crate::rs_from_gdal_raster::rs_from_gdal_raster_udf());
    function_set.insert_scalar_udf(crate::rs_frompath::rs_frompath_udf());
    function_set.insert_scalar_udf(crate::rs_metadata::rs_metadata_udf());
    function_set.insert_scalar_udf(crate::rs_polygonize::rs_polygonize_udf());
    function_set.insert_scalar_udf(crate::rs_reproject_match::rs_reproject_match_udf());
    function_set.insert_scalar_udf(crate::rs_resample::rs_resample_udf());
    function_set.insert_scalar_udf(crate::rs_tile::rs_tile_udf());
    function_set.insert_scalar_udf(crate::rs_tile::rs_lazy_tile_udf());
    function_set.insert_scalar_udf(crate::rs_zonal_stats::rs_zonal_stats_udf());
    function_set.insert_scalar_udf(crate::rs_zonal_stats::rs_zonal_stats_all_udf());
    function_set
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_file_formats_include_tiff_and_mrf_extensions() {
        let extensions: Vec<_> = default_file_format_factories()
            .into_iter()
            .map(|factory| factory.get_ext())
            .collect();
        assert_eq!(extensions, ["tif", "tiff", "mrf"]);
    }
}
