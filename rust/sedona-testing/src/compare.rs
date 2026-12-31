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
use std::iter::zip;

use arrow_array::{Array, ArrayRef, StructArray};
use arrow_schema::DataType;
use datafusion_common::{
    cast::{as_binary_array, as_binary_view_array, as_large_binary_array, as_struct_array},
    ScalarValue,
};
use datafusion_expr::ColumnarValue;
use sedona_geometry::{bounds::wkb_bounds_xy, interval::IntervalTrait};
use sedona_raster::array::RasterStructArray;
use sedona_schema::datatypes::{SedonaType, RASTER, WKB_GEOMETRY};

use crate::create::create_scalar;
use crate::rasters::assert_raster_arrays_equal;

/// Assert two [`ColumnarValue`]s have the same shape and Arrow values.
///
/// Binary storage alone cannot distinguish WKB from arbitrary bytes. For
/// geometry values, use [`assert_array_equal`] or [`assert_scalar_equal`] with
/// the expected [`SedonaType`] to display differences as WKT.
pub fn assert_value_equal(actual: &ColumnarValue, expected: &ColumnarValue) {
    match (actual, expected) {
        (ColumnarValue::Array(actual_array), ColumnarValue::Array(expected_array)) => {
            assert_array_equal(
                actual_array,
                expected_array,
                &SedonaType::Arrow(expected_array.data_type().clone()),
            );
        }
        (ColumnarValue::Scalar(actual_scalar), ColumnarValue::Scalar(expected_scalar)) => {
            assert_scalar_equal(
                actual_scalar,
                expected_scalar,
                &SedonaType::Arrow(expected_scalar.data_type()),
            );
        }
        (ColumnarValue::Array(_), ColumnarValue::Scalar(_)) => {
            panic!("ColumnarValues not equal: actual is Array, expected Scalar");
        }
        (ColumnarValue::Scalar(_), ColumnarValue::Array(_)) => {
            panic!("ColumnarValues not equal: actual is Scalar, expected Array");
        }
    }
}

/// Assert two arrays have the storage type of `sedona_type` and equal values.
///
/// Arrow binary storage alone cannot distinguish geometry from arbitrary bytes.
/// For WKB and item-level CRS arrays, report the first differing row and
/// both geometries as WKT. Compare WKB bytes exactly, including the encoding.
pub fn assert_array_equal(actual: &ArrayRef, expected: &ArrayRef, sedona_type: &SedonaType) {
    assert_array_equal_impl(actual, expected, sedona_type, false);
}

/// Compare geometry values topologically while checking storage, nulls, and item CRS.
#[cfg(feature = "geo")]
pub fn assert_array_equal_topologically(
    actual: &ArrayRef,
    expected: &ArrayRef,
    sedona_type: &SedonaType,
) {
    assert_array_equal_impl(actual, expected, sedona_type, true);
}

fn assert_array_equal_impl(
    actual: &ArrayRef,
    expected: &ArrayRef,
    sedona_type: &SedonaType,
    compare_topologically: bool,
) {
    for (label, array) in [("actual", actual), ("expected", expected)] {
        assert_eq!(
            array.data_type(),
            sedona_type.storage_type(),
            "{label} Array has incorrect storage type for {sedona_type}"
        );
    }

    if actual.len() != expected.len() {
        panic!(
            "Lengths not equal: actual Array has length {}, expected Array has length {}",
            actual.len(),
            expected.len()
        )
    }

    match sedona_type {
        SedonaType::Wkb(_, _) => assert_wkb_sequences_equal(
            as_binary_array(actual).expect("actual Array must use Binary storage"),
            as_binary_array(expected).expect("expected Array must use Binary storage"),
            compare_topologically,
        ),
        SedonaType::WkbLarge(_, _) => assert_wkb_sequences_equal(
            as_large_binary_array(actual).expect("actual Array must use LargeBinary storage"),
            as_large_binary_array(expected).expect("expected Array must use LargeBinary storage"),
            compare_topologically,
        ),
        SedonaType::WkbView(_, _) => assert_wkb_sequences_equal(
            as_binary_view_array(actual).expect("actual Array must use BinaryView storage"),
            as_binary_view_array(expected).expect("expected Array must use BinaryView storage"),
            compare_topologically,
        ),
        SedonaType::Arrow(DataType::Struct(fields)) if sedona_type.is_item_crs() => {
            let item_type = SedonaType::from_storage_field(&fields[0]).expect("invalid item type");
            let actual = as_struct_array(actual).expect("actual item CRS array must be a struct");
            let expected =
                as_struct_array(expected).expect("expected item CRS array must be a struct");
            // A null struct masks both children, even if they contain values.
            for i in 0..actual.len() {
                assert_eq!(
                    actual.is_null(i),
                    expected.is_null(i),
                    "item CRS validity at row {i}"
                );
            }
            let (_, actual) = actual.flatten();
            let (_, expected) = expected.flatten();
            assert_array_equal_impl(&actual[0], &expected[0], &item_type, compare_topologically);
            assert_eq!(&actual[1], &expected[1], "CRS values differ");
        }
        _ if actual.data_type() == RASTER.storage_type() => {
            // Casting from Null and calling append_null on a builder can produce
            // physically different raster rows that are logically equal.
            assert_raster_structs_equal(
                as_struct_array(actual).expect("actual raster Array must use Struct storage"),
                as_struct_array(expected).expect("expected raster Array must use Struct storage"),
            );
        }
        _ => assert_eq!(actual, expected),
    }
}

/// Helper to assert the bounds of some [ScalarValue] are approximately equal
///
/// This is useful for testing Geography, where there is frequently rounding and expansion.
/// Supports both plain WKB scalars and ITEM_CRS struct scalars.
pub fn assert_scalar_wkb_bounds_approx_equal(
    actual: &ScalarValue,
    expected_xmin: f64,
    expected_ymin: f64,
    expected_xmax: f64,
    expected_ymax: f64,
    epsilon: f64,
) {
    let wkb_bytes = match actual {
        ScalarValue::Binary(Some(bytes))
        | ScalarValue::LargeBinary(Some(bytes))
        | ScalarValue::BinaryView(Some(bytes)) => bytes.clone(),
        ScalarValue::Struct(struct_array) => {
            // Handle ITEM_CRS struct: extract the "item" field
            let item_col = struct_array
                .column_by_name("item")
                .expect("Expected 'item' field in struct");
            match ScalarValue::try_from_array(item_col, 0)
                .expect("Failed to extract scalar from struct")
            {
                ScalarValue::Binary(Some(bytes))
                | ScalarValue::LargeBinary(Some(bytes))
                | ScalarValue::BinaryView(Some(bytes)) => bytes,
                other => panic!("Expected binary in struct 'item' field, got {other:?}"),
            }
        }
        _ => panic!("Expected binary or struct, got {actual:?}"),
    };

    let actual_bounds = wkb_bounds_xy(&wkb_bytes).expect("Failed to get bounds");

    let actual_xmin = actual_bounds.x().lo();
    let actual_ymin = actual_bounds.y().lo();
    let actual_xmax = actual_bounds.x().hi();
    let actual_ymax = actual_bounds.y().hi();

    assert!(
        (actual_xmin - expected_xmin).abs() < epsilon,
        "xmin: expected {expected_xmin}, got {actual_xmin}"
    );
    assert!(
        (actual_ymin - expected_ymin).abs() < epsilon,
        "ymin: expected {expected_ymin}, got {actual_ymin}"
    );
    assert!(
        (actual_xmax - expected_xmax).abs() < epsilon,
        "xmax: expected {expected_xmax}, got {actual_xmax}"
    );
    assert!(
        (actual_ymax - expected_ymax).abs() < epsilon,
        "ymax: expected {expected_ymax}, got {actual_ymax}"
    );
}

/// Assert a [`ScalarValue`] is a WKB_GEOMETRY scalar corresponding to the given WKT
///
/// Panics if the values' are not equal, generating reasonable failure messages for geometry
/// arrays where the default failure message would otherwise be uninformative.
pub fn assert_scalar_equal_wkb_geometry(actual: &ScalarValue, expected_wkt: Option<&str>) {
    let expected = create_scalar(expected_wkt, &WKB_GEOMETRY);
    assert_eq!(actual.data_type(), DataType::Binary);
    assert_wkb_scalar_equal(actual, &expected, false);
}

/// Assert a [`ScalarValue`] is a WKB_GEOMETRY scalar corresponding to the given WKT. This function
/// compares the geometries topologically, so two geometries that are not byte-wise equal but are
/// topologically equal will be considered equal.
///
/// Panics if the values' are not topologically equal, generating reasonable failure messages for geometry
/// arrays where the default failure message would otherwise be uninformative.
#[cfg(feature = "geo")]
pub fn assert_scalar_equal_wkb_geometry_topologically(
    actual: &ScalarValue,
    expected_wkt: Option<&str>,
) {
    let expected = create_scalar(expected_wkt, &WKB_GEOMETRY);
    assert_eq!(actual.data_type(), DataType::Binary);
    assert_wkb_scalar_equal(actual, &expected, true);
}

/// Assert two scalars have the storage type of `sedona_type` and equal values.
///
/// Arrow binary storage alone cannot distinguish geometry from arbitrary bytes.
/// For WKB and item-level CRS scalars, report both geometries as WKT. Compare
/// WKB bytes exactly, including the encoding.
pub fn assert_scalar_equal(actual: &ScalarValue, expected: &ScalarValue, sedona_type: &SedonaType) {
    for (label, value) in [("actual", actual), ("expected", expected)] {
        assert_eq!(
            &value.data_type(),
            sedona_type.storage_type(),
            "{label} ScalarValue has incorrect storage type for {sedona_type}"
        );
    }

    match sedona_type {
        SedonaType::Wkb(_, _) | SedonaType::WkbLarge(_, _) | SedonaType::WkbView(_, _) => {
            assert_wkb_scalar_equal(actual, expected, false);
        }
        _ if sedona_type.is_item_crs() || sedona_type.storage_type() == RASTER.storage_type() => {
            assert_array_equal(
                &actual.to_array().unwrap(),
                &expected.to_array().unwrap(),
                sedona_type,
            );
        }
        _ => assert_arrow_scalar_equal(actual, expected),
    }
}

fn assert_raster_structs_equal(actual: &StructArray, expected: &StructArray) {
    assert_raster_arrays_equal(
        &RasterStructArray::try_new(actual).unwrap(),
        &RasterStructArray::try_new(expected).unwrap(),
    );
}

fn assert_arrow_scalar_equal(actual: &ScalarValue, expected: &ScalarValue) {
    if actual != expected {
        panic!("Arrow ScalarValues not equal:\nactual is {actual:?}, expected {expected:?}")
    }
}

fn assert_wkb_sequences_equal<'a, 'b, TActual, TExpected>(
    actual: TActual,
    expected: TExpected,
    compare_topologically: bool,
) where
    TActual: IntoIterator<Item = Option<&'a [u8]>>,
    TExpected: IntoIterator<Item = Option<&'b [u8]>>,
{
    for (i, (actual_item, expected_item)) in zip(actual, expected).enumerate() {
        let actual_label = format!("actual Array element #{i}");
        let expected_label = format!("expected Array element #{i}");
        assert_wkb_value_equal(
            actual_item,
            expected_item,
            &actual_label,
            &expected_label,
            compare_topologically,
        );
    }
}

fn assert_wkb_scalar_equal(
    actual: &ScalarValue,
    expected: &ScalarValue,
    compare_topologically: bool,
) {
    match (actual, expected) {
        (ScalarValue::Binary(maybe_actual_wkb), ScalarValue::Binary(maybe_expected_wkb))
        | (
            ScalarValue::LargeBinary(maybe_actual_wkb),
            ScalarValue::LargeBinary(maybe_expected_wkb),
        )
        | (
            ScalarValue::BinaryView(maybe_actual_wkb),
            ScalarValue::BinaryView(maybe_expected_wkb),
        ) => {
            assert_wkb_value_equal(
                maybe_actual_wkb.as_deref(),
                maybe_expected_wkb.as_deref(),
                "actual WKB scalar",
                "expected WKB scalar",
                compare_topologically,
            );
        }
        (_, _) => {
            unreachable!()
        }
    }
}

fn assert_wkb_value_equal(
    actual: Option<&[u8]>,
    expected: Option<&[u8]>,
    actual_label: &str,
    expected_label: &str,
    compare_topologically: bool,
) {
    match (actual, expected) {
        (None, None) => {}
        (None, Some(expected_wkb)) => {
            panic!(
                "{actual_label} != {expected_label}:\n{actual_label} is null, {expected_label} is {}",
                format_wkb(expected_wkb)
            )
        }
        (Some(actual_wkb), None) => {
            panic!(
                "{actual_label} != {expected_label}:\n{actual_label} is {}, {expected_label} is null",
                format_wkb(actual_wkb)
            )
        }
        (Some(actual_wkb), Some(expected_wkb)) => {
            // Quick test: if the binary of the WKB is the same, they are equal
            if actual_wkb != expected_wkb {
                let is_equals = if compare_topologically {
                    compare_wkb_topologically(expected_wkb, actual_wkb)
                } else {
                    false
                };

                if !is_equals {
                    let (actual_wkt, expected_wkt) =
                        (format_wkb(actual_wkb), format_wkb(expected_wkb));
                    if actual_wkt == expected_wkt {
                        panic!(
                            "{actual_label} != {expected_label}: same WKT, different WKB for {actual_wkt}\n\
                             {actual_label}: {actual_wkb:?}\n{expected_label}: {expected_wkb:?}"
                        );
                    }
                    panic!("{actual_label} != {expected_label}\n{actual_label}:\n  {actual_wkt}\n{expected_label}:\n  {expected_wkt}")
                }
            }
        }
    }
}

fn compare_wkb_topologically(
    #[allow(unused)] expected_wkb: &[u8],
    #[allow(unused)] actual_wkb: &[u8],
) -> bool {
    #[cfg(feature = "geo")]
    {
        use geo::Relate;
        use geo_traits::to_geo::ToGeoGeometry;
        use geo_traits::Dimensions;
        use geo_traits::GeometryTrait;

        let expected = wkb::reader::read_wkb(expected_wkb);
        let actual = wkb::reader::read_wkb(actual_wkb);
        match (expected, actual) {
            // geo crate does not support 3D/4D geometry operations, so we fall back to using the result
            // of byte-wise comparison
            (Ok(expected_geom), Ok(actual_geom))
                if expected_geom.dim() == Dimensions::Xy && actual_geom.dim() == Dimensions::Xy =>
            {
                let expected_geom = expected_geom.to_geometry();
                let actual_geom = actual_geom.to_geometry();
                expected_geom.relate(&actual_geom).is_equal_topo()
            }
            _ => false,
        }
    }
    #[cfg(not(feature = "geo"))]
    {
        panic!("Topological comparison requires the 'geo' feature to be enabled");
    }
}

fn format_wkb(value: &[u8]) -> String {
    if let Ok(geom) = wkb::reader::read_wkb(value) {
        let mut wkt = String::new();
        wkt::to_wkt::write_geometry(&mut wkt, &geom).unwrap();
        wkt
    } else {
        format!("Invalid WKB: {value:?}")
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::create_array;
    use sedona_schema::datatypes::{WKB_GEOMETRY, WKB_LARGE_GEOMETRY, WKB_VIEW_GEOMETRY};

    use crate::create::{
        create_array, create_array_item_crs, create_array_value, create_scalar,
        create_scalar_item_crs, create_scalar_value,
    };

    use super::*;

    // For lower-level tests
    const POINT: [u8; 21] = [
        0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0x3f, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x40,
    ];

    #[test]
    fn values_equal() {
        assert_value_equal(
            &create_scalar_value(Some("POINT (0 1)"), &WKB_GEOMETRY),
            &create_scalar_value(Some("POINT (0 1)"), &WKB_GEOMETRY),
        );
        assert_value_equal(
            &create_array_value(&[Some("POINT (0 1)")], &WKB_GEOMETRY),
            &create_array_value(&[Some("POINT (0 1)")], &WKB_GEOMETRY),
        );
    }

    #[test]
    #[should_panic(expected = "ColumnarValues not equal: actual is Scalar, expected Array")]
    fn values_expected_scalar() {
        assert_value_equal(
            &create_scalar_value(None, &WKB_GEOMETRY),
            &create_array_value(&[], &WKB_GEOMETRY),
        );
    }

    #[test]
    #[should_panic(expected = "ColumnarValues not equal: actual is Array, expected Scalar")]
    fn values_expected_array() {
        assert_value_equal(
            &create_array_value(&[], &WKB_GEOMETRY),
            &create_scalar_value(None, &WKB_GEOMETRY),
        );
    }

    #[test]
    fn arrays_report_geometry_at_first_difference() {
        let panic = std::panic::catch_unwind(|| {
            let actual = create_array(&[None, Some("POINT (1 2)")], &WKB_GEOMETRY);
            let expected = create_array(&[None, Some("POINT (3 4)")], &WKB_GEOMETRY);
            assert_array_equal(&actual, &expected, &WKB_GEOMETRY);
        })
        .expect_err("different points should fail the comparison");
        let message = panic
            .downcast_ref::<String>()
            .expect("expected a panic message");
        for fragment in ["Array element #1", "POINT(1 2)", "POINT(3 4)"] {
            assert!(
                message.contains(fragment),
                "missing {fragment} in {message}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "same WKT, different WKB")]
    fn arrays_report_encoding_differences() {
        // POINT (1 2) with big-endian coordinates and type code.
        let big_endian = [
            0, 0, 0, 0, 1, 0x3f, 0xf0, 0, 0, 0, 0, 0, 0, 0x40, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert_wkb_sequences_equal(
            [Some(POINT.as_slice())],
            [Some(big_endian.as_slice())],
            false,
        );
    }

    #[test]
    #[should_panic(expected = "POINT(3 4)")]
    fn item_crs_reports_geometry() {
        let item_type = WKB_VIEW_GEOMETRY;
        let actual = create_array_item_crs(&[Some("POINT (1 2)")], [None], &item_type);
        let expected = create_array_item_crs(&[Some("POINT (3 4)")], [None], &item_type);
        assert_array_equal(
            &actual,
            &expected,
            &SedonaType::new_item_crs(&item_type).unwrap(),
        );
    }

    #[test]
    fn item_crs_ignores_values_under_null_structs() {
        let item_crs = SedonaType::new_item_crs(&WKB_LARGE_GEOMETRY).unwrap();
        let actual = create_array_item_crs(&[None], [Some("EPSG:4326")], &WKB_LARGE_GEOMETRY);
        let expected = arrow_array::new_null_array(item_crs.storage_type(), 1);
        assert_array_equal(&actual, &expected, &item_crs);
    }

    #[test]
    #[should_panic(expected = "CRS values")]
    fn item_crs_checks_crs() {
        let points = [Some("POINT (1 2)")];
        let actual = create_array_item_crs(&points, [Some("EPSG:4326")], &WKB_GEOMETRY);
        let expected = create_array_item_crs(&points, [None], &WKB_GEOMETRY);
        assert_array_equal(
            &actual,
            &expected,
            &SedonaType::new_item_crs(&WKB_GEOMETRY).unwrap(),
        );
    }

    #[test]
    #[should_panic(expected = "actual Array has incorrect storage type")]
    fn arrays_check_actual_storage_type() {
        let actual = create_array(&[None], &WKB_VIEW_GEOMETRY);
        let expected = create_array(&[None], &WKB_GEOMETRY);
        assert_array_equal(&actual, &expected, &WKB_GEOMETRY);
    }

    #[test]
    #[should_panic(expected = "expected Array has incorrect storage type")]
    fn arrays_check_expected_storage_type() {
        let actual = create_array(&[None], &WKB_GEOMETRY);
        let expected = create_array(&[None], &WKB_VIEW_GEOMETRY);
        assert_array_equal(&actual, &expected, &WKB_GEOMETRY);
    }

    #[test]
    fn arrays_equal() {
        let arrow: ArrayRef = create_array!(Utf8, [Some("foofy"), None, Some("foofy2")]);
        let wkbs = [Some("POINT (0 1)"), None, Some("POINT (1 2)")];
        assert_array_equal(&arrow, &arrow, &SedonaType::Arrow(DataType::Utf8));

        for sedona_type in [WKB_GEOMETRY, WKB_LARGE_GEOMETRY, WKB_VIEW_GEOMETRY] {
            assert_array_equal(
                &create_array(&wkbs, &sedona_type),
                &create_array(&wkbs, &sedona_type),
                &sedona_type,
            );
        }
    }

    #[test]
    #[should_panic(
        expected = "Lengths not equal: actual Array has length 1, expected Array has length 0"
    )]
    fn arrays_different_length() {
        assert_array_equal(
            &create_array(&[None], &WKB_GEOMETRY),
            &create_array(&[], &WKB_GEOMETRY),
            &WKB_GEOMETRY,
        );
    }

    #[test]
    #[should_panic(expected = "assertion `left == right` failed
  left: StringArray
[
  \"foofy\",
  null,
]
 right: StringArray
[
  null,
  \"foofy\",
]")]
    fn arrays_arrow_not_equal() {
        let lhs: ArrayRef = create_array!(Utf8, [Some("foofy"), None]);
        let rhs: ArrayRef = create_array!(Utf8, [None, Some("foofy")]);
        assert_array_equal(&lhs, &rhs, &SedonaType::Arrow(DataType::Utf8));
    }

    #[test]
    fn scalars_equal() {
        assert_scalar_equal(
            &ScalarValue::Utf8(Some("foofy".to_string())),
            &ScalarValue::Utf8(Some("foofy".to_string())),
            &SedonaType::Arrow(DataType::Utf8),
        );
        assert_scalar_equal(
            &create_scalar(Some("POINT (0 1)"), &WKB_GEOMETRY),
            &create_scalar(Some("POINT (0 1)"), &WKB_GEOMETRY),
            &WKB_GEOMETRY,
        );
        assert_scalar_equal(
            &create_scalar(Some("POINT (0 1)"), &WKB_VIEW_GEOMETRY),
            &create_scalar(Some("POINT (0 1)"), &WKB_VIEW_GEOMETRY),
            &WKB_VIEW_GEOMETRY,
        );
    }

    #[test]
    #[should_panic(expected = "Arrow ScalarValues not equal:
actual is Utf8(\"foofy\"), expected Utf8(\"not foofy\")")]
    fn scalars_unequal_arrow() {
        assert_scalar_equal(
            &ScalarValue::Utf8(Some("foofy".to_string())),
            &ScalarValue::Utf8(Some("not foofy".to_string())),
            &SedonaType::Arrow(DataType::Utf8),
        );
    }

    #[test]
    #[should_panic(expected = "POINT(3 4)")]
    fn scalars_report_geometry() {
        assert_scalar_equal(
            &create_scalar(Some("POINT (1 2)"), &WKB_LARGE_GEOMETRY),
            &create_scalar(Some("POINT (3 4)"), &WKB_LARGE_GEOMETRY),
            &WKB_LARGE_GEOMETRY,
        );
    }

    #[test]
    #[should_panic(expected = "expected ScalarValue has incorrect storage type")]
    fn scalars_check_storage_type() {
        assert_scalar_equal(
            &create_scalar(None, &WKB_GEOMETRY),
            &create_scalar(None, &WKB_VIEW_GEOMETRY),
            &WKB_GEOMETRY,
        );
    }

    #[test]
    #[should_panic(expected = "POINT(3 4)")]
    fn item_crs_scalars_report_geometry() {
        assert_scalar_equal(
            &create_scalar_item_crs(Some("POINT (1 2)"), None, &WKB_GEOMETRY),
            &create_scalar_item_crs(Some("POINT (3 4)"), None, &WKB_GEOMETRY),
            &SedonaType::new_item_crs(&WKB_GEOMETRY).unwrap(),
        );
    }

    #[test]
    fn sequences_equal() {
        let sequence: Vec<Option<&[u8]>> = vec![Some(&POINT), None, Some(&[])];
        assert_wkb_sequences_equal(sequence.clone(), sequence, false);
    }

    #[test]
    #[should_panic(expected = "actual Array element #0 != expected Array element #0:
actual Array element #0 is POINT(1 2), expected Array element #0 is null")]
    fn sequences_with_difference() {
        let lhs: Vec<Option<&[u8]>> = vec![Some(&POINT), None, Some(&[])];
        let rhs: Vec<Option<&[u8]>> = vec![None, Some(&POINT), Some(&[])];
        assert_wkb_sequences_equal(lhs, rhs, false);
    }

    #[test]
    fn wkb_value_equal() {
        assert_wkb_value_equal(None, None, "lhs", "rhs", false);
        assert_wkb_value_equal(Some(&[]), Some(&[]), "lhs", "rhs", false);
    }

    #[test]
    #[should_panic(expected = "lhs != rhs:\nlhs is POINT(1 2), rhs is null")]
    fn wkb_value_expected_null() {
        assert_wkb_value_equal(Some(&POINT), None, "lhs", "rhs", false);
    }

    #[test]
    #[should_panic(expected = "lhs != rhs:\nlhs is null, rhs is POINT(1 2)")]
    fn wkb_value_actual_null() {
        assert_wkb_value_equal(None, Some(&POINT), "lhs", "rhs", false);
    }

    #[test]
    #[should_panic(expected = "lhs != rhs
lhs:
  Invalid WKB: []
rhs:
  POINT(1 2)")]
    fn wkb_value_values_not_equal() {
        assert_wkb_value_equal(Some(&[]), Some(&POINT), "lhs", "rhs", false);
    }

    #[cfg(feature = "geo")]
    #[test]
    fn wkb_value_equal_topologically() {
        use crate::create::make_wkb;
        assert_wkb_value_equal(Some(&POINT), Some(&POINT), "lhs", "rhs", true);
        let lhs = make_wkb("POLYGON ((0 0, 1 0, 0 1, 0 0))");
        let rhs = make_wkb("POLYGON ((0 0, 0 1, 1 0, 0 0))");
        assert_wkb_value_equal(Some(&lhs), Some(&rhs), "lhs", "rhs", true);
    }

    #[cfg(feature = "geo")]
    #[test]
    #[should_panic(expected = "lhs != rhs
lhs:
  POLYGON((0 0,1 0,0 1,0 0))
rhs:
  POLYGON((0 0,1 0,0 0))")]
    fn wkb_value_not_equal_topologically() {
        use crate::create::make_wkb;
        let lhs = make_wkb("POLYGON ((0 0, 1 0, 0 1, 0 0))");
        let rhs = make_wkb("POLYGON ((0 0, 1 0, 0 0))");
        assert_wkb_value_equal(Some(&lhs), Some(&rhs), "lhs", "rhs", true);
    }

    #[test]
    fn wkb_formatter() {
        assert_eq!(format_wkb(&POINT), "POINT(1 2)");
        assert_eq!(format_wkb(&[]), "Invalid WKB: []");
    }
}
