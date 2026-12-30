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

pub mod crs_utils;
mod executor;
pub use executor::RasterExecutor;
pub mod footprint;
mod pixel_scan;
pub mod pixel_type;
pub mod register;
pub mod rs_as_struct;
pub mod rs_band_accessors;
pub mod rs_bandisnodata;
pub mod rs_bandpath;
pub mod rs_convexhull;
pub mod rs_dim_band;
pub mod rs_dimensions;
pub mod rs_ensure_loaded;
pub mod rs_envelope;
pub mod rs_example;
pub mod rs_from_struct;
pub mod rs_georeference;
pub mod rs_geotransform;
pub mod rs_isempty;
pub mod rs_make_empty_raster;
pub mod rs_minconvexhull;
pub mod rs_numbands;
pub mod rs_pixel_functions;
pub mod rs_rastercoordinate;
pub mod rs_replace_band_nodata;
pub mod rs_set_band_nodata;
pub mod rs_set_georeference;
pub mod rs_setsrid;
pub mod rs_setvalue;
pub mod rs_size;
pub mod rs_slice;
pub mod rs_spatial_predicates;
pub mod rs_srid;
pub mod rs_stack;
pub mod rs_stack_aggr;
pub mod rs_summarystats;
pub mod rs_value;
pub mod rs_values;
pub mod rs_worldcoordinate;
mod sampling;
