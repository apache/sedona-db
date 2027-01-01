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

use crate::executor::{WkbBytesExecutor, WkbExecutor, bounder_for_arg_type};
use arrow_array::builder::Float64Builder;
use arrow_schema::DataType;
use datafusion_common::config::ConfigOptions;
use datafusion_common::error::Result;
use datafusion_expr::{ColumnarValue, Volatility};
use geo_traits::GeometryTrait;
use sedona_common::{sedona_internal_datafusion_err, sedona_internal_err};
use sedona_expr::{
    item_crs::ItemCrsKernel,
    scalar_udf::{SedonaScalarKernel, SedonaScalarUDF},
};
use sedona_geometry::{
    bounds::{WkbBounder2D, geo_traits_bounds_m, geo_traits_bounds_xy, geo_traits_bounds_z},
    interval::{Interval, IntervalTrait},
};
use sedona_schema::{datatypes::SedonaType, matchers::ArgMatcher};

pub fn st_xmin_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_xmin",
        ItemCrsKernel::wrap_impl(vec![Arc::new(STXyzmMinMax {
            dim: "x",
            is_max: false,
        })]),
        Volatility::Immutable,
    )
}

pub fn st_xmax_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_xmax",
        ItemCrsKernel::wrap_impl(vec![Arc::new(STXyzmMinMax {
            dim: "x",
            is_max: true,
        })]),
        Volatility::Immutable,
    )
}

pub fn st_ymin_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_ymin",
        ItemCrsKernel::wrap_impl(vec![Arc::new(STXyzmMinMax {
            dim: "y",
            is_max: false,
        })]),
        Volatility::Immutable,
    )
}

pub fn st_ymax_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_ymax",
        ItemCrsKernel::wrap_impl(vec![Arc::new(STXyzmMinMax {
            dim: "y",
            is_max: true,
        })]),
        Volatility::Immutable,
    )
}

pub fn st_zmin_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_zmin",
        ItemCrsKernel::wrap_impl(vec![Arc::new(STXyzmMinMax {
            dim: "z",
            is_max: false,
        })]),
        Volatility::Immutable,
    )
}

pub fn st_zmax_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_zmax",
        ItemCrsKernel::wrap_impl(vec![Arc::new(STXyzmMinMax {
            dim: "z",
            is_max: true,
        })]),
        Volatility::Immutable,
    )
}

pub fn st_mmin_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_mmin",
        ItemCrsKernel::wrap_impl(vec![Arc::new(STXyzmMinMax {
            dim: "m",
            is_max: false,
        })]),
        Volatility::Immutable,
    )
}

pub fn st_mmax_udf() -> SedonaScalarUDF {
    SedonaScalarUDF::new(
        "st_mmax",
        ItemCrsKernel::wrap_impl(vec![Arc::new(STXyzmMinMax {
            dim: "m",
            is_max: true,
        })]),
        Volatility::Immutable,
    )
}

#[derive(Debug)]
struct STXyzmMinMax {
    dim: &'static str,
    is_max: bool,
}

impl SedonaScalarKernel for STXyzmMinMax {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        let arg0 = match self.dim {
            "x" | "y" => ArgMatcher::is_geometry_or_geography(),
            _ => ArgMatcher::is_geometry_or_geography(),
        };
        let matcher = ArgMatcher::new(vec![arg0], SedonaType::Arrow(DataType::Float64));

        matcher.match_args(args)
    }

    fn invoke_batch(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        self.invoke_batch_from_args(
            arg_types,
            args,
            &SedonaType::Arrow(DataType::Float64),
            0,
            None,
        )
    }

    fn invoke_batch_from_args(
        &self,
        arg_types: &[SedonaType],
        args: &[ColumnarValue],
        _return_type: &SedonaType,
        _num_rows: usize,
        config_options: Option<&ConfigOptions>,
    ) -> Result<ColumnarValue> {
        if matches!(self.dim, "x" | "y") {
            let executor = WkbBytesExecutor::new(arg_types, args);
            let mut builder = Float64Builder::with_capacity(executor.num_iterations());
            let mut bounder = bounder_for_arg_type(&arg_types[0], config_options, self.name())?;
            executor.execute_wkb_void(|maybe_wkb| {
                match maybe_wkb {
                    Some(wkb) => builder.append_option(invoke_xy_scalar(
                        wkb,
                        bounder.as_mut(),
                        self.dim,
                        self.is_max,
                    )?),
                    None => builder.append_null(),
                }
                Ok(())
            })?;
            return executor.finish(Arc::new(builder.finish()));
        }

        let executor = WkbExecutor::new(arg_types, args);
        let mut builder = Float64Builder::with_capacity(executor.num_iterations());

        executor.execute_wkb_void(|maybe_item| {
            match maybe_item {
                Some(item) => {
                    builder.append_option(invoke_scalar(item, self.dim, self.is_max)?);
                }
                None => builder.append_null(),
            }
            Ok(())
        })?;

        executor.finish(Arc::new(builder.finish()))
    }
}

impl STXyzmMinMax {
    fn name(&self) -> &'static str {
        match (self.dim, self.is_max) {
            ("x", false) => "ST_XMin",
            ("x", true) => "ST_XMax",
            ("y", false) => "ST_YMin",
            ("y", true) => "ST_YMax",
            ("z", false) => "ST_ZMin",
            ("z", true) => "ST_ZMax",
            ("m", false) => "ST_MMin",
            ("m", true) => "ST_MMax",
            _ => "ST_MinMax",
        }
    }
}

fn invoke_xy_scalar(
    wkb: &[u8],
    bounder: &mut (impl WkbBounder2D + ?Sized),
    dim: &'static str,
    is_max: bool,
) -> Result<Option<f64>> {
    bounder.clear();
    bounder
        .update_wkb_bytes(wkb)
        .map_err(|e| sedona_internal_datafusion_err!("Error updating bounds: {e}"))?;
    let (x, y) = bounder.finish();
    match dim {
        "x" => interval_minmax(&x, is_max),
        "y" => interval_minmax(&y, is_max),
        _ => sedona_internal_err!("unexpected dim: {dim}"),
    }
}

fn interval_minmax(interval: &impl IntervalTrait, is_max: bool) -> Result<Option<f64>> {
    if interval.is_empty() {
        Ok(None)
    } else if is_max {
        Ok(Some(interval.hi()))
    } else {
        Ok(Some(interval.lo()))
    }
}

fn invoke_scalar(
    item: impl GeometryTrait<T = f64>,
    dim: &'static str,
    is_max: bool,
) -> Result<Option<f64>> {
    let interval: Interval = match dim {
        "x" => {
            let xy_bounds = geo_traits_bounds_xy(item)
                .map_err(|e| sedona_internal_datafusion_err!("Error updating bounds: {e}"))?;
            Interval::try_from(*xy_bounds.x())
                .map_err(|e| sedona_internal_datafusion_err!("Error converting to interval: {e}"))?
        }
        "y" => {
            let xy_bounds = geo_traits_bounds_xy(item)
                .map_err(|e| sedona_internal_datafusion_err!("Error updating bounds: {e}"))?;
            *xy_bounds.y()
        }
        "z" => geo_traits_bounds_z(item)
            .map_err(|e| sedona_internal_datafusion_err!("Error updating bounds: {e}"))?,
        "m" => geo_traits_bounds_m(item)
            .map_err(|e| sedona_internal_datafusion_err!("Error updating bounds: {e}"))?,
        _ => sedona_internal_err!("unexpected dim index")?,
    };

    if interval.is_empty() {
        return Ok(None);
    }
    Ok(Some(if is_max { interval.hi() } else { interval.lo() }))
}

#[cfg(test)]
mod tests {
    use arrow_array::{ArrayRef, create_array as arrow_array};
    use datafusion_common::ScalarValue;
    use datafusion_expr::ScalarUDF;
    use rstest::rstest;
    use sedona_geometry::{bounds::WkbGeometryBounder, types::Edges};
    use sedona_schema::datatypes::{
        WKB_GEOGRAPHY, WKB_GEOMETRY, WKB_GEOMETRY_ITEM_CRS, WKB_VIEW_GEOMETRY,
    };
    use sedona_testing::compare::assert_array_equal;
    use sedona_testing::testers::ScalarUdfTester;

    use super::*;

    #[test]
    fn udf_metadata() {
        let udf: ScalarUDF = st_xmin_udf().into();
        assert_eq!(udf.name(), "st_xmin");

        let udf: ScalarUDF = st_xmax_udf().into();
        assert_eq!(udf.name(), "st_xmax");

        let udf: ScalarUDF = st_ymin_udf().into();
        assert_eq!(udf.name(), "st_ymin");

        let udf: ScalarUDF = st_ymax_udf().into();
        assert_eq!(udf.name(), "st_ymax");

        let udf: ScalarUDF = st_zmin_udf().into();
        assert_eq!(udf.name(), "st_zmin");

        let udf: ScalarUDF = st_zmax_udf().into();
        assert_eq!(udf.name(), "st_zmax");

        let udf: ScalarUDF = st_mmin_udf().into();
        assert_eq!(udf.name(), "st_mmin");

        let udf: ScalarUDF = st_mmax_udf().into();
        assert_eq!(udf.name(), "st_mmax");
    }

    #[test]
    fn xy_geography_uses_session_bounder() {
        let mut tester = ScalarUdfTester::new(st_xmin_udf().into(), vec![WKB_GEOGRAPHY]);
        let options = tester.sedona_options_mut();
        options.runtime = options
            .runtime
            .with_bounder(Edges::Spherical, Arc::new(WkbGeometryBounder::default()))
            .unwrap();
        tester
            .assert_scalar_result_equals(tester.invoke_scalar("LINESTRING (1 2, 5 6)").unwrap(), 1);
    }

    #[rstest]
    fn udf(
        #[values(WKB_GEOMETRY, WKB_VIEW_GEOMETRY, WKB_GEOMETRY_ITEM_CRS.clone())]
        sedona_type: SedonaType,
    ) {
        let xmin_tester = ScalarUdfTester::new(st_xmin_udf().into(), vec![sedona_type.clone()]);
        let ymin_tester = ScalarUdfTester::new(st_ymin_udf().into(), vec![sedona_type.clone()]);
        let xmax_tester = ScalarUdfTester::new(st_xmax_udf().into(), vec![sedona_type.clone()]);
        let ymax_tester = ScalarUdfTester::new(st_ymax_udf().into(), vec![sedona_type.clone()]);

        let zmin_tester = ScalarUdfTester::new(st_zmin_udf().into(), vec![sedona_type.clone()]);
        let zmax_tester = ScalarUdfTester::new(st_zmax_udf().into(), vec![sedona_type.clone()]);
        let mmin_tester = ScalarUdfTester::new(st_mmin_udf().into(), vec![sedona_type.clone()]);
        let mmax_tester = ScalarUdfTester::new(st_mmax_udf().into(), vec![sedona_type.clone()]);

        xmin_tester.assert_return_type(DataType::Float64);
        ymin_tester.assert_return_type(DataType::Float64);
        xmax_tester.assert_return_type(DataType::Float64);
        ymax_tester.assert_return_type(DataType::Float64);

        zmin_tester.assert_return_type(DataType::Float64);
        zmax_tester.assert_return_type(DataType::Float64);
        mmin_tester.assert_return_type(DataType::Float64);
        mmax_tester.assert_return_type(DataType::Float64);

        let input_wkt = "POLYGON ((-1 0, 0 -2, 3 1, 0 4))";
        xmin_tester.assert_scalar_result_equals(xmin_tester.invoke_scalar(input_wkt).unwrap(), -1);
        ymin_tester.assert_scalar_result_equals(ymin_tester.invoke_scalar(input_wkt).unwrap(), -2);
        xmax_tester.assert_scalar_result_equals(xmax_tester.invoke_scalar(input_wkt).unwrap(), 3);
        ymax_tester.assert_scalar_result_equals(ymax_tester.invoke_scalar(input_wkt).unwrap(), 4);

        zmin_tester.assert_scalar_result_equals(
            zmin_tester.invoke_scalar(input_wkt).unwrap(),
            ScalarValue::Null,
        );
        zmax_tester.assert_scalar_result_equals(
            zmax_tester.invoke_scalar(input_wkt).unwrap(),
            ScalarValue::Null,
        );
        mmin_tester.assert_scalar_result_equals(
            mmin_tester.invoke_scalar(input_wkt).unwrap(),
            ScalarValue::Null,
        );
        mmax_tester.assert_scalar_result_equals(
            mmax_tester.invoke_scalar(input_wkt).unwrap(),
            ScalarValue::Null,
        );

        // Test example with zm and coordinates
        let input_wkt = "LINESTRING ZM (1 2 3 4, 5 6 7 8)";
        xmin_tester.assert_scalar_result_equals(xmin_tester.invoke_scalar(input_wkt).unwrap(), 1);
        xmax_tester.assert_scalar_result_equals(xmax_tester.invoke_scalar(input_wkt).unwrap(), 5);
        ymin_tester.assert_scalar_result_equals(ymin_tester.invoke_scalar(input_wkt).unwrap(), 2);
        ymax_tester.assert_scalar_result_equals(ymax_tester.invoke_scalar(input_wkt).unwrap(), 6);

        zmin_tester.assert_scalar_result_equals(zmin_tester.invoke_scalar(input_wkt).unwrap(), 3);
        zmax_tester.assert_scalar_result_equals(zmax_tester.invoke_scalar(input_wkt).unwrap(), 7);
        mmin_tester.assert_scalar_result_equals(mmin_tester.invoke_scalar(input_wkt).unwrap(), 4);
        mmax_tester.assert_scalar_result_equals(mmax_tester.invoke_scalar(input_wkt).unwrap(), 8);

        // Collection without the ZM keyword whose children have different dimensions
        let input_wkt = "GEOMETRYCOLLECTION (POINT (0 1), POINT ZM (1 2 3 4), POINT ZM (5 6 7 8))";
        zmin_tester.assert_scalar_result_equals(zmin_tester.invoke_scalar(input_wkt).unwrap(), 3);
        zmax_tester.assert_scalar_result_equals(zmax_tester.invoke_scalar(input_wkt).unwrap(), 7);
        mmin_tester.assert_scalar_result_equals(mmin_tester.invoke_scalar(input_wkt).unwrap(), 4);
        mmax_tester.assert_scalar_result_equals(mmax_tester.invoke_scalar(input_wkt).unwrap(), 8);

        // Test array input
        let input_wkt = vec![None, Some("POINT EMPTY"), Some("GEOMETRYCOLLECTION EMPTY")];

        let expected: ArrayRef = arrow_array!(Float64, [None, None, None]);
        assert_array_equal(
            &xmin_tester.invoke_wkb_array(input_wkt.clone()).unwrap(),
            &expected,
            &xmin_tester.return_type().unwrap(),
        );
        assert_array_equal(
            &ymin_tester.invoke_wkb_array(input_wkt.clone()).unwrap(),
            &expected,
            &ymin_tester.return_type().unwrap(),
        );
        assert_array_equal(
            &xmax_tester.invoke_wkb_array(input_wkt.clone()).unwrap(),
            &expected,
            &xmax_tester.return_type().unwrap(),
        );
        assert_array_equal(
            &ymax_tester.invoke_wkb_array(input_wkt.clone()).unwrap(),
            &expected,
            &ymax_tester.return_type().unwrap(),
        );

        assert_array_equal(
            &zmin_tester.invoke_wkb_array(input_wkt.clone()).unwrap(),
            &expected,
            &zmin_tester.return_type().unwrap(),
        );
        assert_array_equal(
            &zmax_tester.invoke_wkb_array(input_wkt.clone()).unwrap(),
            &expected,
            &zmax_tester.return_type().unwrap(),
        );
        assert_array_equal(
            &mmin_tester.invoke_wkb_array(input_wkt.clone()).unwrap(),
            &expected,
            &mmin_tester.return_type().unwrap(),
        );
        assert_array_equal(
            &mmax_tester.invoke_wkb_array(input_wkt.clone()).unwrap(),
            &expected,
            &mmax_tester.return_type().unwrap(),
        );
    }
}
