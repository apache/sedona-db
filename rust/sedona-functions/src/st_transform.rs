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

use arrow_array::ArrayRef;
use arrow_array::builder::{BinaryBuilder, StringViewBuilder};
use arrow_schema::DataType;
use datafusion_common::cast::{as_string_view_array, as_struct_array};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{DataFusionError, Result, ScalarValue, exec_err};
use datafusion_expr::ColumnarValue;
use sedona_common::option::with_crs_engine;
use sedona_common::sedona_internal_err;
use sedona_expr::item_crs::{make_item_crs, parse_item_crs_arg_type};
use sedona_expr::scalar_udf::{ScalarKernelRef, SedonaScalarKernel, SedonaScalarUDF};
use sedona_geometry::transform::{CrsTransform, transform};
use sedona_geometry::types::Edges;
use sedona_geometry::wkb_factory::WKB_MIN_PROBABLE_BYTES;
use sedona_schema::crs::{Crs, deserialize_crs};
use sedona_schema::datatypes::SedonaType;
use sedona_schema::matchers::ArgMatcher;
use std::io::Write;
use std::iter::zip;
use std::sync::Arc;
use wkb::reader::Wkb;

use crate::executor::WkbExecutor;
use crate::st_setsrid::{validate_crs_array_for_type, validate_crs_for_type};

/// ST_Transform() scalar UDF (reprojects geometries/geographies via the
/// session's [`CrsEngine`](sedona_geometry::transform::CrsEngine))
pub fn st_transform_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::from_impl("st_transform", st_transform_impl())
}

/// ST_Transform() kernel implementation
pub fn st_transform_impl() -> ScalarKernelRef {
    Arc::new(STTransform {})
}

#[derive(Debug)]
struct STTransform {}

impl SedonaScalarKernel for STTransform {
    fn return_type_from_args_and_scalars(
        &self,
        arg_types: &[SedonaType],
        scalar_args: &[Option<&ScalarValue>],
    ) -> Result<Option<SedonaType>> {
        let inputs = zip(arg_types, scalar_args)
            .map(|(arg_type, arg_scalar)| ArgInput::from_return_type_arg(arg_type, *arg_scalar))
            .collect::<Vec<_>>();

        if inputs.len() == 2 {
            match (inputs[0], inputs[1]) {
                // Null output CRS is usually a sentinel for a parameter that hasn't been bound yet
                // For the purposes of computing an output type, we pretend it is a scalar string.
                (ArgInput::Geo(edges, _), ArgInput::Null) => {
                    Ok(Some(output_type_from_scalar_crs_value(
                        edges,
                        &ScalarValue::Utf8(Some("0".to_string())),
                    )?))
                }
                // ScalarCrs output always returns a Wkb output type with concrete Crs
                (ArgInput::Geo(edges, _), ArgInput::ScalarCrs(scalar_value))
                | (ArgInput::ItemCrs(edges), ArgInput::ScalarCrs(scalar_value)) => Ok(Some(
                    output_type_from_scalar_crs_value(edges, scalar_value)?,
                )),

                // Geo or ItemCrs with ArrayCrs output always return ItemCrs output
                (ArgInput::Geo(edges, _), ArgInput::ArrayCrs)
                | (ArgInput::ItemCrs(edges), ArgInput::ArrayCrs) => Ok(Some(
                    SedonaType::new_item_crs(&SedonaType::Wkb(edges, None))?,
                )),
                _ => Ok(None),
            }
        } else if inputs.len() == 3 {
            match (inputs[0], inputs[1], inputs[2]) {
                // Null output CRS is usually a sentinel for a parameter that hasn't been bound yet
                // For the purposes of computing an output type, we pretend it is a scalar string.
                (ArgInput::Geo(edges, _), _, ArgInput::Null) => {
                    Ok(Some(output_type_from_scalar_crs_value(
                        edges,
                        &ScalarValue::Utf8(Some("0".to_string())),
                    )?))
                }
                // ScalarCrs output always returns a Wkb output type with concrete Crs
                (
                    ArgInput::Geo(edges, _),
                    ArgInput::ScalarCrs(_),
                    ArgInput::ScalarCrs(scalar_value),
                )
                | (
                    ArgInput::Geo(edges, _),
                    ArgInput::ArrayCrs,
                    ArgInput::ScalarCrs(scalar_value),
                )
                | (
                    ArgInput::ItemCrs(edges),
                    ArgInput::ScalarCrs(_),
                    ArgInput::ScalarCrs(scalar_value),
                )
                | (
                    ArgInput::ItemCrs(edges),
                    ArgInput::ArrayCrs,
                    ArgInput::ScalarCrs(scalar_value),
                ) => Ok(Some(output_type_from_scalar_crs_value(
                    edges,
                    scalar_value,
                )?)),

                // Geo or ItemCrs with ArrayCrs output always return ItemCrs output
                (ArgInput::Geo(edges, _), ArgInput::ScalarCrs(_), ArgInput::ArrayCrs)
                | (ArgInput::Geo(edges, _), ArgInput::ArrayCrs, ArgInput::ArrayCrs)
                | (ArgInput::ItemCrs(edges), ArgInput::ScalarCrs(_), ArgInput::ArrayCrs)
                | (ArgInput::ItemCrs(edges), ArgInput::ArrayCrs, ArgInput::ArrayCrs) => Ok(Some(
                    SedonaType::new_item_crs(&SedonaType::Wkb(edges, None))?,
                )),
                _ => Ok(None),
            }
        } else {
            Ok(None)
        }
    }

    fn invoke_batch_from_args(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
        return_type: &SedonaType,
        _num_rows: usize,
        config_options: Option<&ConfigOptions>,
    ) -> Result<ColumnarValue> {
        let inputs = zip(arg_types, args)
            .map(|(arg_type, arg)| ArgInput::from_arg(arg_type, arg))
            .collect::<Vec<_>>();

        let executor = WkbExecutor::new(arg_types, args);
        let mut builder = BinaryBuilder::with_capacity(
            executor.num_iterations(),
            WKB_MIN_PROBABLE_BYTES * executor.num_iterations(),
        );

        let (return_item_type, _) = parse_item_crs_arg_type(return_type)?;

        // Optimize the easy case, where we have exactly one transformation and there are no
        // null or missing CRSes to contend with.
        let from_index = inputs.len() - 2;
        let to_index = inputs.len() - 1;
        let (from, to) = (inputs[from_index], inputs[to_index]);
        if let (Some(from_constant), Some(to_constant)) = (from.crs_constant()?, to.crs_constant()?)
        {
            let maybe_from_crs = deserialize_crs(&from_constant)?;
            let maybe_to_crs = deserialize_crs(&to_constant)?;
            if let (Some(from_crs), Some(to_crs)) = (maybe_from_crs, maybe_to_crs) {
                // Validate the target CRS is valid for the output type (e.g., geography
                // requires a geographic CRS)
                let to_crs_opt: Crs = Some(to_crs.clone());
                validate_crs_for_type(&to_crs_opt, &return_item_type)?;

                with_crs_engine(config_options, |engine| {
                    let crs_transform = engine
                        .get_transform_crs_to_crs(
                            &from_crs.to_crs_string(),
                            &to_crs.to_crs_string(),
                            None,
                            "",
                        )
                        .map_err(|e| DataFusionError::Execution(format!("{e}")))?;
                    executor.execute_wkb_void(|maybe_wkb| {
                        match maybe_wkb {
                            Some(wkb) => {
                                invoke_scalar(wkb, crs_transform.as_ref(), &mut builder)?;
                                builder.append_value([]);
                            }
                            None => builder.append_null(),
                        }
                        Ok(())
                    })?;
                    Ok(())
                })?;
                return executor.finish(Arc::new(builder.finish()));
            }
        }

        // Get the CRS input arrays
        let from_crs_array = from.crs_array(&args[from_index], executor.num_iterations())?;
        let to_crs_array = to.crs_array(&args[to_index], executor.num_iterations())?;

        // Validate the to_crs_array if needed to ensure the output CRS is valid
        // for geography types
        validate_crs_array_for_type(&to_crs_array, &return_item_type)?;

        // Iterate over pairs of CRS strings
        let from_crs_string_view_array = as_string_view_array(&from_crs_array)?;
        let to_crs_string_view_array = as_string_view_array(&to_crs_array)?;
        let mut crs_to_crs_iter = zip(from_crs_string_view_array, to_crs_string_view_array);

        // We might need to build an output array of sanitized CRS strings
        let mut maybe_crs_output = if matches!(to, ArgInput::ArrayCrs) {
            Some(StringViewBuilder::with_capacity(executor.num_iterations()))
        } else {
            None
        };

        with_crs_engine(config_options, |engine| {
            executor.execute_wkb_void(|maybe_wkb| {
                match (maybe_wkb, crs_to_crs_iter.next().unwrap()) {
                    (Some(wkb), (Some(from_crs_str), Some(to_crs_str))) => {
                        let maybe_from_crs = deserialize_crs(from_crs_str)?;
                        let maybe_to_crs = deserialize_crs(to_crs_str)?;

                        if let Some(crs_output) = &mut maybe_crs_output {
                            if let Some(to_crs) = &maybe_to_crs {
                                crs_output.append_value(to_crs.to_authority_code()?.unwrap_or_else(|| to_crs.to_crs_string()));
                            } else {
                                crs_output.append_null();
                            }
                        }

                        if maybe_from_crs == maybe_to_crs {
                            invoke_noop(wkb, &mut builder)?;
                            builder.append_value([]);
                            return Ok(());
                        }

                        let crs_transform = match (maybe_from_crs, maybe_to_crs) {
                            (Some(from_crs), Some(to_crs)) => {
                                engine
                                .get_transform_crs_to_crs(&from_crs.to_crs_string(), &to_crs.to_crs_string(), None, "")
                                .map_err(|e| DataFusionError::Execution(format!("{e}")))?
                            },
                            _ => return exec_err!(
                                "Can't transform to or from an unset CRS. Do you need to call ST_SetSRID on the input?"
                            )
                        };

                        invoke_scalar(wkb, crs_transform.as_ref(), &mut builder)?;
                        builder.append_value([]);
                    }
                    _ => {
                        if let Some(crs_output) = &mut maybe_crs_output {
                            crs_output.append_null();
                        }

                        builder.append_null()
                    },
                }
                Ok(())
            })?;
            Ok(())
        })?;

        let output_geometry = executor.finish(Arc::new(builder.finish()))?;
        if let Some(mut crs_output) = maybe_crs_output {
            let output_crs = executor.finish(Arc::new(crs_output.finish()))?;
            make_item_crs(&return_item_type, output_geometry, &output_crs, None)
        } else {
            Ok(output_geometry)
        }
    }

    fn return_type(&self, _args: &[SedonaType]) -> Result<Option<SedonaType>, DataFusionError> {
        sedona_internal_err!("Return type should only be called with args")
    }

    fn invoke_batch(
        &self,
        _arg_types: &[SedonaType],
        _args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        sedona_internal_err!("invoke_batch should only be called with args")
    }
}

fn output_type_from_scalar_crs_value(
    input_edges: Edges,
    scalar_arg: &ScalarValue,
) -> Result<SedonaType> {
    if let Some(crs_str) = parse_crs_from_scalar_crs_value(scalar_arg)? {
        Ok(SedonaType::Wkb(input_edges, deserialize_crs(&crs_str)?))
    } else {
        Ok(SedonaType::Wkb(input_edges, None))
    }
}

fn parse_crs_from_scalar_crs_value(scalar_arg: &ScalarValue) -> Result<Option<String>> {
    if let ScalarValue::Utf8(maybe_to_crs_str) = scalar_arg.cast_to(&DataType::Utf8)? {
        if let Some(to_crs_str) = maybe_to_crs_str {
            Ok(Some(
                deserialize_crs(&to_crs_str)?
                    .map(|crs| crs.to_crs_string())
                    .unwrap_or("0".to_string()),
            ))
        } else {
            Ok(None)
        }
    } else {
        sedona_internal_err!("Expected scalar cast to utf8 to be a ScalarValue::Utf8")
    }
}

fn invoke_noop(wkb: &Wkb, builder: &mut impl Write) -> Result<()> {
    builder
        .write_all(wkb.buf())
        .map_err(DataFusionError::IoError)
}

fn invoke_scalar(wkb: &Wkb, trans: &dyn CrsTransform, builder: &mut impl Write) -> Result<()> {
    transform(wkb, trans, builder)
        .map_err(|err| DataFusionError::Execution(format!("Transform error: {err}")))?;
    Ok(())
}

/// Helper to label arguments because we have a lot argument types that are valid
#[derive(Debug, Clone, Copy)]
enum ArgInput<'a> {
    /// Geometry or geography input. Must be
    /// the first argument (and not supported for other arguments).
    Geo(Edges, &'a Crs),
    /// Item-level CRS input. Must be the first argument if present (not supported
    /// for other arguments).
    ItemCrs(Edges),
    /// Scalar CRS input. Supported for second and third arguments. When present
    /// as the last argument (to), this forces type-level CRS output.
    ScalarCrs(&'a ScalarValue),
    /// Array CRS input. Supported for second and third arguments. When present
    /// as the last (to) argument, this forces Item CRS output.
    ArrayCrs,
    /// A literal null
    Null,
    /// Sentinel for anything else
    Unsupported,
}

impl<'a> ArgInput<'a> {
    fn from_return_type_arg(arg_type: &'a SedonaType, scalar_arg: Option<&'a ScalarValue>) -> Self {
        if ArgMatcher::is_null().match_type(arg_type) {
            return Self::Null;
        }

        if let Ok((
            SedonaType::Wkb(edges, _)
            | SedonaType::WkbLarge(edges, _)
            | SedonaType::WkbView(edges, _),
            maybe_crs_type,
        )) = parse_item_crs_arg_type(arg_type)
            && maybe_crs_type.is_some()
        {
            return Self::ItemCrs(edges);
        }

        if ArgMatcher::is_numeric().match_type(arg_type)
            || ArgMatcher::is_string().match_type(arg_type)
        {
            if let Some(scalar_crs) = scalar_arg {
                Self::ScalarCrs(scalar_crs)
            } else {
                Self::ArrayCrs
            }
        } else {
            match arg_type {
                SedonaType::Wkb(edges, crs)
                | SedonaType::WkbLarge(edges, crs)
                | SedonaType::WkbView(edges, crs) => Self::Geo(*edges, crs),
                _ => Self::Unsupported,
            }
        }
    }

    fn from_arg(arg_type: &'a SedonaType, arg: &'a ColumnarValue) -> Self {
        if let Ok((
            SedonaType::Wkb(edges, _)
            | SedonaType::WkbLarge(edges, _)
            | SedonaType::WkbView(edges, _),
            maybe_crs_type,
        )) = parse_item_crs_arg_type(arg_type)
            && maybe_crs_type.is_some()
        {
            return Self::ItemCrs(edges);
        }

        if ArgMatcher::is_numeric().match_type(arg_type)
            || ArgMatcher::is_string().match_type(arg_type)
        {
            match arg {
                ColumnarValue::Array(_) => Self::ArrayCrs,
                ColumnarValue::Scalar(scalar_value) => Self::ScalarCrs(scalar_value),
            }
        } else {
            match arg_type {
                SedonaType::Wkb(edges, crs)
                | SedonaType::WkbLarge(edges, crs)
                | SedonaType::WkbView(edges, crs) => Self::Geo(*edges, crs),
                _ => Self::Unsupported,
            }
        }
    }

    fn crs_constant(&self) -> Result<Option<String>> {
        match self {
            ArgInput::Geo(_, crs) => {
                let crs_str = if let Some(crs) = crs {
                    crs.to_crs_string()
                } else {
                    "0".to_string()
                };

                Ok(Some(crs_str))
            }
            ArgInput::ScalarCrs(scalar_value) => parse_crs_from_scalar_crs_value(scalar_value),
            _ => Ok(None),
        }
    }

    fn crs_array(&self, arg: &ColumnarValue, iterations: usize) -> Result<ArrayRef> {
        if let Some(crs_constant) = self.crs_constant()? {
            ScalarValue::Utf8View(Some(crs_constant)).to_array_of_size(iterations)
        } else if matches!(self, Self::ItemCrs(_)) {
            match arg {
                ColumnarValue::Array(array) => {
                    let struct_array = as_struct_array(array)?;
                    Ok(struct_array.column(1).clone())
                }
                ColumnarValue::Scalar(ScalarValue::Struct(struct_array)) => {
                    Ok(struct_array.column(1).clone())
                }
                _ => sedona_internal_err!("Unexpected item_crs type"),
            }
        } else {
            arg.cast_to(&DataType::Utf8View, None)?
                .into_array(iterations)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::ArrayRef;
    use arrow_array::create_array;
    use arrow_schema::DataType;
    use rstest::rstest;
    use sedona_expr::scalar_udf::SedonaScalarUDF;
    use sedona_schema::crs::Crs;
    use sedona_schema::crs::lnglat;
    use sedona_schema::datatypes::{
        WKB_GEOGRAPHY, WKB_GEOGRAPHY_ITEM_CRS, WKB_GEOMETRY, WKB_GEOMETRY_ITEM_CRS,
    };
    use sedona_testing::compare::assert_array_equal;
    use sedona_testing::create::create_array;
    use sedona_testing::create::create_array_item_crs;
    use sedona_testing::create::create_scalar;
    use sedona_testing::testers::ScalarUdfTester;
    use std::sync::Arc;

    use sedona_proj::transform::LazyProjEngine;

    const NAD83ZONE6PROJ: &str = "EPSG:2230";
    const NAD83_GEOGRAPHIC: &str = "EPSG:4269";
    const WGS84: &str = "EPSG:4326";
    // EPSG:3857 as WKT1 (AUTHORITY[...]) and WKT2 (ID[...]), for exercising
    // both WKT flavors through `deserialize_crs` (the to-CRS argument is
    // deserialized before being handed to PROJ).
    const WEB_MERCATOR_WKT1: &str = r#"PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],AUTHORITY["EPSG","4326"]],PROJECTION["Mercator_1SP"],AUTHORITY["EPSG","3857"]]"#;
    const WEB_MERCATOR_WKT2: &str = r#"PROJCRS["WGS 84 / Pseudo-Mercator",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],ID["EPSG",4326]],CONVERSION["Popular Visualisation Pseudo-Mercator",METHOD["Popular Visualisation Pseudo Mercator",ID["EPSG",1024]],PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["Longitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],PARAMETER["False easting",0,LENGTHUNIT["metre",1]],PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["easting (X)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["northing (Y)",north,ORDER[2],LENGTHUNIT["metre",1]],ID["EPSG",3857]]"#;

    /// A WKT-defined target CRS (both WKT1 and WKT2) must transform identically
    /// to its authority code — the consumer-side proof that `deserialize_crs`
    /// now accepts WKT and feeds the verbatim definition to PROJ. Compares
    /// output WKB, which is independent of how the result's CRS metadata is
    /// represented.
    #[rstest]
    #[case::wkt1(WEB_MERCATOR_WKT1)]
    #[case::wkt2(WEB_MERCATOR_WKT2)]
    fn transform_to_wkt_crs_matches_authority_code(#[case] wkt: &str) {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let geometry_input = SedonaType::Wkb(Edges::Planar, lnglat());
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![geometry_input.clone(), SedonaType::Arrow(DataType::Utf8)],
        )
        .with_crs_engine(Arc::new(LazyProjEngine));

        let wkb = create_array(&[None, Some("POINT (79.3871 43.6426)")], &geometry_input);
        let via_wkt = tester.invoke_array_scalar(wkb.clone(), wkt).unwrap();
        let via_code = tester.invoke_array_scalar(wkb, "EPSG:3857").unwrap();
        assert_array_equal(&via_wkt, &via_code, &WKB_GEOMETRY);
    }

    #[test]
    fn test_invoke_with_string() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let geometry_input = SedonaType::Wkb(Edges::Planar, lnglat());
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![geometry_input.clone(), SedonaType::Arrow(DataType::Utf8)],
        )
        .with_crs_engine(Arc::new(LazyProjEngine));

        // Return type with scalar to argument (returns type-level CRS)
        let expected_return_type = SedonaType::Wkb(Edges::Planar, get_crs(NAD83ZONE6PROJ));
        let return_type = tester
            .return_type_with_scalar_scalar(Option::<&str>::None, Some(NAD83ZONE6PROJ))
            .unwrap();
        assert_eq!(return_type, expected_return_type);

        // Return type with array to argument (returns item CRS)
        let return_type = tester.return_type().unwrap();
        assert_eq!(return_type, WKB_GEOMETRY_ITEM_CRS.clone());

        // Invoke with scalar to argument (returns type-level CRS)
        let expected_array = create_array(
            &[None, Some("POINT (-21508577.363421552 34067918.06097863)")],
            &expected_return_type,
        );
        let wkb = create_array(&[None, Some("POINT (79.3871 43.6426)")], &geometry_input);
        let result = tester.invoke_array_scalar(wkb, NAD83ZONE6PROJ).unwrap();
        assert_array_equal(&result, &expected_array, &expected_return_type);

        // Invoke with array to argument (returns item CRS)
        let expected_array = create_array_item_crs(
            &[None, Some("POINT (-21508577.363421552 34067918.06097863)")],
            [None, Some(NAD83ZONE6PROJ)],
            &WKB_GEOMETRY,
        );
        let wkb = create_array(&[None, Some("POINT (79.3871 43.6426)")], &geometry_input);
        let crs = create_array!(Utf8, [None, Some(NAD83ZONE6PROJ)]) as ArrayRef;
        let result = tester.invoke_array_array(wkb, crs).unwrap();
        assert_array_equal(&result, &expected_array, &return_type);
    }

    #[test]
    fn test_invoke_with_string_geography() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let geography_input = SedonaType::Wkb(Edges::Spherical, lnglat());
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![geography_input.clone(), SedonaType::Arrow(DataType::Utf8)],
        )
        .with_crs_engine(Arc::new(LazyProjEngine));

        // Transform to geographic CRS should succeed
        let expected_return_type = SedonaType::Wkb(Edges::Spherical, get_crs(NAD83_GEOGRAPHIC));
        let return_type = tester
            .return_type_with_scalar_scalar(Option::<&str>::None, Some(NAD83_GEOGRAPHIC))
            .unwrap();
        assert_eq!(return_type, expected_return_type);

        // Return type with array to argument (returns item CRS)
        let return_type = tester.return_type().unwrap();
        assert_eq!(return_type, WKB_GEOGRAPHY_ITEM_CRS.clone());

        // Invoke with geographic CRS should succeed
        let wkb = create_array(&[None, Some("POINT (79.3871 43.6426)")], &geography_input);
        let result = tester
            .invoke_array_scalar(wkb.clone(), NAD83_GEOGRAPHIC)
            .unwrap();
        assert_eq!(result.len(), 2);

        // Transform to projected CRS should fail for geography
        let err = tester.invoke_array_scalar(wkb, NAD83ZONE6PROJ).unwrap_err();
        assert!(
            err.message().contains("Can't assign non-geographic CRS"),
            "Expected error about non-geographic CRS, got: {}",
            err.message()
        );
    }

    #[test]
    fn test_invoke_with_srid() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let geometry_input = SedonaType::Wkb(Edges::Planar, lnglat());
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![geometry_input.clone(), SedonaType::Arrow(DataType::UInt32)],
        )
        .with_crs_engine(Arc::new(LazyProjEngine));

        // Return type with scalar to argument (returns type-level CRS)
        let expected_return_type = SedonaType::Wkb(Edges::Planar, get_crs(NAD83ZONE6PROJ));
        let return_type = tester
            .return_type_with_scalar_scalar(Option::<&str>::None, Some(2230))
            .unwrap();
        assert_eq!(return_type, expected_return_type);

        // Return type with array to argument (returns item CRS)
        let return_type = tester.return_type().unwrap();
        assert_eq!(return_type, WKB_GEOMETRY_ITEM_CRS.clone());

        // Invoke with scalar to argument (returns type-level CRS)
        let expected_array = create_array(
            &[None, Some("POINT (-21508577.363421552 34067918.06097863)")],
            &expected_return_type,
        );
        let wkb = create_array(&[None, Some("POINT (79.3871 43.6426)")], &geometry_input);
        let result = tester.invoke_array_scalar(wkb, 2230).unwrap();
        assert_array_equal(&result, &expected_array, &expected_return_type);

        // Invoke with array to argument (returns item CRS)
        let expected_array = create_array_item_crs(
            &[None, Some("POINT (-21508577.363421552 34067918.06097863)")],
            [None, Some(NAD83ZONE6PROJ)],
            &WKB_GEOMETRY,
        );
        let wkb = create_array(&[None, Some("POINT (79.3871 43.6426)")], &geometry_input);
        let crs = create_array!(Int32, [None, Some(2230)]) as ArrayRef;
        let result = tester.invoke_array_array(wkb, crs).unwrap();
        assert_array_equal(&result, &expected_array, &return_type);
    }

    #[test]
    fn test_invoke_with_srid_geography() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let geography_input = SedonaType::Wkb(Edges::Spherical, lnglat());
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![geography_input.clone(), SedonaType::Arrow(DataType::UInt32)],
        )
        .with_crs_engine(Arc::new(LazyProjEngine));

        // Transform to geographic CRS (4269 = NAD83) should succeed
        let expected_return_type = SedonaType::Wkb(Edges::Spherical, get_crs(NAD83_GEOGRAPHIC));
        let return_type = tester
            .return_type_with_scalar_scalar(Option::<&str>::None, Some(4269))
            .unwrap();
        assert_eq!(return_type, expected_return_type);

        // Invoke with geographic SRID should succeed
        let wkb = create_array(&[None, Some("POINT (79.3871 43.6426)")], &geography_input);
        let result = tester.invoke_array_scalar(wkb.clone(), 4269).unwrap();
        assert_eq!(result.len(), 2);

        // Transform to projected SRID (2230) should fail for geography
        let err = tester.invoke_array_scalar(wkb, 2230).unwrap_err();
        assert!(
            err.message().contains("Can't assign non-geographic CRS"),
            "Expected error about non-geographic CRS, got: {}",
            err.message()
        );
    }

    #[test]
    fn test_invoke_with_item_crs() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let geometry_input = WKB_GEOMETRY_ITEM_CRS.clone();
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![geometry_input.clone(), SedonaType::Arrow(DataType::Utf8)],
        )
        .with_crs_engine(Arc::new(LazyProjEngine));

        // Return type with scalar to argument (returns type-level CRS)
        // This is the same as for normal input
        let expected_return_type = SedonaType::Wkb(Edges::Planar, get_crs(NAD83ZONE6PROJ));
        let return_type = tester
            .return_type_with_scalar_scalar(Option::<&str>::None, Some(NAD83ZONE6PROJ))
            .unwrap();
        assert_eq!(return_type, expected_return_type);

        // Return type with array to argument (returns item CRS)
        // This is the same as for normal input
        let return_type = tester.return_type().unwrap();
        assert_eq!(return_type, WKB_GEOMETRY_ITEM_CRS.clone());

        // Invoke with scalar to argument (returns type-level CRS)
        let expected_array = create_array(
            &[None, Some("POINT (-21508577.363421552 34067918.06097863)")],
            &expected_return_type,
        );
        let array_in = create_array_item_crs(
            &[None, Some("POINT (79.3871 43.6426)")],
            [None, Some("EPSG:4326")],
            &WKB_GEOMETRY,
        );
        let result = tester
            .invoke_array_scalar(array_in, NAD83ZONE6PROJ)
            .unwrap();
        assert_array_equal(&result, &expected_array, &expected_return_type);

        // Invoke with array to argument (returns item CRS)
        let expected_array = create_array_item_crs(
            &[None, Some("POINT (-21508577.363421552 34067918.06097863)")],
            [None, Some(NAD83ZONE6PROJ)],
            &WKB_GEOMETRY,
        );
        let array_in = create_array_item_crs(
            &[None, Some("POINT (79.3871 43.6426)")],
            [None, Some("EPSG:4326")],
            &WKB_GEOMETRY,
        );
        let crs = create_array!(Utf8, [None, Some(NAD83ZONE6PROJ)]) as ArrayRef;
        let result = tester.invoke_array_array(array_in, crs).unwrap();
        assert_array_equal(&result, &expected_array, &return_type);
    }

    #[test]
    fn test_invoke_with_item_crs_geography() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let geography_input = WKB_GEOGRAPHY_ITEM_CRS.clone();
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![geography_input.clone(), SedonaType::Arrow(DataType::Utf8)],
        )
        .with_crs_engine(Arc::new(LazyProjEngine));

        // Transform to geographic CRS should succeed
        let expected_return_type = SedonaType::Wkb(Edges::Spherical, get_crs(NAD83_GEOGRAPHIC));
        let return_type = tester
            .return_type_with_scalar_scalar(Option::<&str>::None, Some(NAD83_GEOGRAPHIC))
            .unwrap();
        assert_eq!(return_type, expected_return_type);

        // Return type with array to argument (returns item CRS)
        let return_type = tester.return_type().unwrap();
        assert_eq!(return_type, WKB_GEOGRAPHY_ITEM_CRS.clone());

        // Invoke with geographic CRS should succeed
        let array_in = create_array_item_crs(
            &[None, Some("POINT (79.3871 43.6426)")],
            [None, Some("EPSG:4326")],
            &WKB_GEOGRAPHY,
        );
        let result = tester
            .invoke_array_scalar(array_in.clone(), NAD83_GEOGRAPHIC)
            .unwrap();
        assert_eq!(result.len(), 2);

        // Transform to projected CRS should fail for geography
        let err = tester
            .invoke_array_scalar(array_in, NAD83ZONE6PROJ)
            .unwrap_err();
        assert!(
            err.message().contains("Can't assign non-geographic CRS"),
            "Expected error about non-geographic CRS, got: {}",
            err.message()
        );
    }

    #[rstest]
    fn test_invoke_source_arg() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let geometry_input = WKB_GEOMETRY;
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![
                geometry_input.clone(),
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::Utf8),
            ],
        )
        .with_crs_engine(Arc::new(LazyProjEngine));

        // Return type with scalar to argument (returns type-level CRS)
        // This is the same as for normal input
        let expected_return_type = SedonaType::Wkb(Edges::Planar, get_crs(NAD83ZONE6PROJ));
        let return_type = tester
            .return_type_with_scalar_scalar_scalar(
                Option::<&str>::None,
                Option::<&str>::None,
                Some(NAD83ZONE6PROJ),
            )
            .unwrap();
        assert_eq!(return_type, expected_return_type);

        // Return type with array to argument (returns item CRS)
        // This is the same as for normal input
        let return_type = tester.return_type().unwrap();
        assert_eq!(return_type, WKB_GEOMETRY_ITEM_CRS.clone());

        // Invoke with scalar to argument (returns type-level CRS)
        let expected_array = create_array(
            &[None, Some("POINT (-21508577.363421552 34067918.06097863)")],
            &expected_return_type,
        );
        let array_in = create_array(&[None, Some("POINT (79.3871 43.6426)")], &geometry_input);
        let crs_from = create_array!(Utf8, [None, Some(WGS84)]) as ArrayRef;
        let result = tester
            .invoke_array_array_scalar(array_in, crs_from, NAD83ZONE6PROJ)
            .unwrap();
        assert_array_equal(&result, &expected_array, &expected_return_type);

        // Invoke with array to argument (returns item CRS)
        let expected_array = create_array_item_crs(
            &[None, Some("POINT (-21508577.363421552 34067918.06097863)")],
            [None, Some(NAD83ZONE6PROJ)],
            &WKB_GEOMETRY,
        );
        let array_in = create_array(&[None, Some("POINT (79.3871 43.6426)")], &WKB_GEOMETRY);
        let crs_from = create_array!(Utf8, [None, Some(WGS84)]) as ArrayRef;
        let crs_to = create_array!(Utf8, [None, Some(NAD83ZONE6PROJ)]) as ArrayRef;
        let result = tester
            .invoke_arrays(vec![array_in, crs_from, crs_to])
            .unwrap();
        assert_array_equal(&result, &expected_array, &return_type);
    }

    #[rstest]
    fn test_invoke_source_arg_geography() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let geography_input = WKB_GEOGRAPHY;
        let tester = ScalarUdfTester::new(
            udf.into(),
            vec![
                geography_input.clone(),
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::Utf8),
            ],
        )
        .with_crs_engine(Arc::new(LazyProjEngine));

        // Transform to geographic CRS should succeed
        let expected_return_type = SedonaType::Wkb(Edges::Spherical, get_crs(NAD83_GEOGRAPHIC));
        let return_type = tester
            .return_type_with_scalar_scalar_scalar(
                Option::<&str>::None,
                Option::<&str>::None,
                Some(NAD83_GEOGRAPHIC),
            )
            .unwrap();
        assert_eq!(return_type, expected_return_type);

        // Return type with array to argument (returns item CRS)
        let return_type = tester.return_type().unwrap();
        assert_eq!(return_type, WKB_GEOGRAPHY_ITEM_CRS.clone());

        // Invoke with geographic CRS should succeed
        let array_in = create_array(&[None, Some("POINT (79.3871 43.6426)")], &geography_input);
        let crs_from = create_array!(Utf8, [None, Some(WGS84)]) as ArrayRef;
        let result = tester
            .invoke_array_array_scalar(array_in.clone(), crs_from.clone(), NAD83_GEOGRAPHIC)
            .unwrap();
        assert_eq!(result.len(), 2);

        // Transform to projected CRS should fail for geography
        let err = tester
            .invoke_array_array_scalar(array_in, crs_from, NAD83ZONE6PROJ)
            .unwrap_err();
        assert!(
            err.message().contains("Can't assign non-geographic CRS"),
            "Expected error about non-geographic CRS, got: {}",
            err.message()
        );
    }

    #[test]
    fn test_invoke_null_utf8_crs_to() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let tester = ScalarUdfTester::new(
            udf.clone().into(),
            vec![WKB_GEOMETRY, SedonaType::Arrow(DataType::Utf8)],
        );

        // A null scalar CRS should generate WKB_GEOMETRY output with a type
        // level CRS that is unset; however, all the output will be null.
        let result = tester
            .invoke_scalar_scalar("POINT (0 1)", ScalarValue::Null)
            .unwrap();
        assert_eq!(result, create_scalar(None, &WKB_GEOMETRY));

        let expected_array = create_array(&[None, None, None], &WKB_GEOMETRY);
        let array_in = create_array(
            &[
                Some("POINT (0 1)"),
                Some("POINT (1 2)"),
                Some("POINT (2 3)"),
            ],
            &WKB_GEOMETRY,
        );
        let result = tester
            .invoke_array_scalar(array_in, ScalarValue::Null)
            .unwrap();
        assert_array_equal(&result, &expected_array, &WKB_GEOMETRY);

        // This currently has a side effect of working even though there is not
        // valid transform from lnglat() to an unset CRS (because no transformations
        // will ever take place).
        let geometry_input = SedonaType::Wkb(Edges::Planar, lnglat());
        let tester = ScalarUdfTester::new(
            udf.clone().into(),
            vec![geometry_input, SedonaType::Arrow(DataType::Utf8)],
        );
        let result = tester
            .invoke_scalar_scalar("POINT (0 1)", ScalarValue::Null)
            .unwrap();
        assert_eq!(result, create_scalar(None, &WKB_GEOMETRY));
    }

    #[test]
    fn test_invoke_null_crs_to() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let tester = ScalarUdfTester::new(
            udf.clone().into(),
            vec![WKB_GEOMETRY, SedonaType::Arrow(DataType::Null)],
        );

        // A null scalar CRS should generate WKB_GEOMETRY output with a type
        // level CRS that is unset; however, all the output will be null.
        let result = tester
            .invoke_scalar_scalar("POINT (0 1)", ScalarValue::Null)
            .unwrap();
        assert_eq!(result, create_scalar(None, &WKB_GEOMETRY));

        // This should also work for the three arg variant
        let tester = ScalarUdfTester::new(
            udf.clone().into(),
            vec![
                WKB_GEOMETRY,
                SedonaType::Arrow(DataType::Null),
                SedonaType::Arrow(DataType::Null),
            ],
        );
        let result = tester
            .invoke_scalar_scalar_scalar("POINT (0 1)", ScalarValue::Null, ScalarValue::Null)
            .unwrap();
        assert_eq!(result, create_scalar(None, &WKB_GEOMETRY));
    }

    #[test]
    fn test_invoke_unset_crs_to() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());
        let tester = ScalarUdfTester::new(
            udf.clone().into(),
            vec![WKB_GEOMETRY, SedonaType::Arrow(DataType::Int32)],
        );

        // A unset scalar CRS should generate WKB_GEOMETRY output with a type
        // level CRS that is unset. This transformation is only valid if the input
        // also has unset CRSes (and the result is a noop).
        let result = tester.invoke_scalar_scalar("POINT (0 1)", 0).unwrap();
        assert_eq!(result, create_scalar(Some("POINT (0 1)"), &WKB_GEOMETRY));

        let array_in = create_array(
            &[
                Some("POINT (0 1)"),
                Some("POINT (1 2)"),
                Some("POINT (2 3)"),
            ],
            &WKB_GEOMETRY,
        );
        let result = tester.invoke_array_scalar(array_in.clone(), 0).unwrap();
        assert_array_equal(&result, &array_in, &WKB_GEOMETRY);

        // This should fail, because there is no valid transform between lnglat()
        // and an unset CRS.
        let geometry_input = SedonaType::Wkb(Edges::Planar, lnglat());
        let tester = ScalarUdfTester::new(
            udf.clone().into(),
            vec![geometry_input, SedonaType::Arrow(DataType::Int32)],
        );
        let err = tester.invoke_scalar_scalar("POINT (0 1)", 0).unwrap_err();
        assert_eq!(
            err.message(),
            "Can't transform to or from an unset CRS. Do you need to call ST_SetSRID on the input?"
        );
    }

    #[test]
    fn invalid_arg_types() {
        let udf = SedonaScalarUDF::from_impl("st_transform", st_transform_impl());

        // No args
        let tester = ScalarUdfTester::new(udf.clone().into(), vec![]);
        let err = tester.return_type().unwrap_err();
        assert_eq!(
            err.message(),
            "st_transform(): No kernel matching arguments"
        );

        // Too many args
        let tester = ScalarUdfTester::new(
            udf.clone().into(),
            vec![
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::Utf8),
            ],
        );
        let err = tester.return_type().unwrap_err();
        assert_eq!(
            err.message(),
            "st_transform(utf8, utf8, utf8, utf8): No kernel matching arguments"
        );

        // First arg not geometry
        let tester = ScalarUdfTester::new(
            udf.clone().into(),
            vec![
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::Utf8),
            ],
        );
        let err = tester.return_type().unwrap_err();
        assert_eq!(
            err.message(),
            "st_transform(utf8, utf8): No kernel matching arguments"
        );

        // Second arg not string or numeric
        let tester = ScalarUdfTester::new(
            udf.clone().into(),
            vec![WKB_GEOMETRY, SedonaType::Arrow(DataType::Boolean)],
        );
        let err = tester.return_type().unwrap_err();
        assert_eq!(
            err.message(),
            "st_transform(geometry, boolean): No kernel matching arguments"
        );

        // third arg not string or numeric
        let tester = ScalarUdfTester::new(
            udf.clone().into(),
            vec![
                WKB_GEOMETRY,
                SedonaType::Arrow(DataType::Utf8),
                SedonaType::Arrow(DataType::Boolean),
            ],
        );
        let err = tester.return_type().unwrap_err();
        assert_eq!(
            err.message(),
            "st_transform(geometry, utf8, boolean): No kernel matching arguments"
        );
    }

    fn get_crs(auth_code: &str) -> Crs {
        deserialize_crs(auth_code).unwrap()
    }
}
