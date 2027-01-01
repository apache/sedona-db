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

//! Raster ↔ world coordinate helpers built on [`GeoTransformEx`].
//!
//! These convenience wrappers read a raster's [`GeoTransform`] once (via
//! [`RasterRef::transform`]) and apply/invert it. The affine math itself lives
//! in [`crate::geo_transform`]; there is exactly one `apply`/`invert`
//! implementation.
//!
//! [`GeoTransform`]: crate::geo_transform::GeoTransform

use crate::error::RasterError;
use crate::geo_transform::GeoTransformEx;
use crate::traits::RasterRef;

/// Computes the rotation angle (in radians) of the raster based on its geotransform metadata.
#[inline]
pub fn rotation(raster: &dyn RasterRef) -> f64 {
    raster.transform().rotation()
}

/// Performs an affine transformation on the provided x and y coordinates based on the geotransform
/// data in the raster.
///
/// # Arguments
/// * `raster` - Reference to the raster containing metadata
/// * `x` - X coordinate in pixel space (column)
/// * `y` - Y coordinate in pixel space (row)
#[inline]
pub fn to_world_coordinate(raster: &dyn RasterRef, x: i64, y: i64) -> (f64, f64) {
    raster.transform().apply(x as f64, y as f64)
}

/// Performs the inverse affine transformation to convert world coordinates back to raster pixel coordinates.
///
/// Returns the 0-based column and row of the pixel containing the coordinate, which can
/// be negative if the coordinate is outside the raster.
///
/// # Arguments
/// * `raster` - Reference to the raster containing metadata
/// * `world_x` - X coordinate in world space
/// * `world_y` - Y coordinate in world space
#[inline]
pub fn to_raster_coordinate(
    raster: &dyn RasterRef,
    world_x: f64,
    world_y: f64,
) -> Result<(i64, i64), RasterError> {
    let inverse = raster.transform().invert().map_err(|_| {
        RasterError::Invalid("Cannot compute coordinate: determinant is zero.".to_string())
    })?;
    let (rx, ry) = inverse.apply(world_x, world_y);
    Ok((pixel_index(rx), pixel_index(ry)))
}

/// The index of the pixel containing a fractional pixel coordinate
///
/// This is the floor, except that a coordinate within `f32::EPSILON` of a pixel edge is
/// on that edge. Otherwise the rounding error of the inverse transform puts some pixel
/// corners in the previous pixel. PostGIS uses the same tolerance.
fn pixel_index(coord: f64) -> i64 {
    let nearest = coord.round();
    if (coord - nearest).abs() <= f64::from(f32::EPSILON) {
        nearest as i64
    } else {
        coord.floor() as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::BandRef;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    /// Minimal `RasterRef` stub carrying only a geotransform and a spatial
    /// shape — enough for the affine helpers, which read `transform()` and
    /// (via `width()`/`height()`) `spatial_shape()`.
    struct TestRaster {
        transform: [f64; 6],
        spatial_shape: [i64; 2],
    }

    impl RasterRef for TestRaster {
        fn num_bands(&self) -> usize {
            0
        }
        fn band(&self, index: usize) -> Result<Box<dyn BandRef + '_>, RasterError> {
            Err(RasterError::Invalid(format!(
                "Band index {index} is out of range: this raster has 0 bands"
            )))
        }
        fn band_name(&self, _index: usize) -> Option<&str> {
            None
        }
        fn crs(&self) -> Option<&str> {
            None
        }
        fn transform(&self) -> &[f64] {
            &self.transform
        }
        fn spatial_dims(&self) -> Vec<&str> {
            vec!["x", "y"]
        }
        fn spatial_shape(&self) -> &[i64] {
            &self.spatial_shape
        }
    }

    #[test]
    fn test_rotation() {
        // Axis-aligned -> exactly +0.0. acos yields the positive zero Sedona
        // Spark reports; the previous atan2 spelling returned -0.0.
        let raster = rotation_raster(1.0, -1.0, 0.0, 0.0);
        let rot = rotation(&raster);
        assert_eq!(rot, 0.0);
        assert!(rot.is_sign_positive());

        // A rigid rotation by theta of a north-up grid with pixel (px, py) has
        // (scale_x, skew_x, skew_y, scale_y) = (px*cos, py*sin, px*sin,
        // -py*cos), and reads back as -theta.
        let (sin, cos) = (PI / 6.0).sin_cos();
        let raster = rotation_raster(cos, -cos, sin, sin);
        assert_relative_eq!(rotation(&raster), -PI / 6.0, epsilon = 1e-12);
        let raster = rotation_raster(cos, -cos, -sin, -sin);
        assert_relative_eq!(rotation(&raster), PI / 6.0, epsilon = 1e-12);

        // Non-square 2x3 pixels: still exactly -theta — the rigid case the old
        // atan2(-skew_x, scale_x) misreported (as -0.7137 here).
        let raster = rotation_raster(2.0 * cos, -3.0 * cos, 3.0 * sin, 2.0 * sin);
        assert_relative_eq!(rotation(&raster), -PI / 6.0, epsilon = 1e-12);

        // Under shear the angle follows the column-axis direction
        // (scale_x, skew_y) — Sedona Spark's convention.
        let raster = rotation_raster(0.2, -0.3, 0.06, 0.08);
        assert_relative_eq!(
            rotation(&raster),
            -(0.2f64 / 0.2f64.hypot(0.08)).acos(),
            epsilon = 1e-15
        );

        // A mirrored grid (scale_x < 0) reports +pi.
        let raster = rotation_raster(-1.0, -1.0, 0.0, 0.0);
        assert_relative_eq!(rotation(&raster), PI, epsilon = 1e-12);
    }

    #[test]
    fn test_to_world_coordinate() {
        // Test case with rotation/skew
        let raster = TestRaster {
            transform: [100.0, 1.0, 0.25, 200.0, 0.5, -2.0],
            spatial_shape: [10, 20],
        };

        let (wx, wy) = to_world_coordinate(&raster, 0, 0);
        assert_eq!((wx, wy), (100.0, 200.0));

        let (wx, wy) = to_world_coordinate(&raster, 5, 10);
        assert_eq!((wx, wy), (107.5, 182.5));

        let (wx, wy) = to_world_coordinate(&raster, 9, 19);
        assert_eq!((wx, wy), (113.75, 166.5));

        let (wx, wy) = to_world_coordinate(&raster, 1, 0);
        assert_eq!((wx, wy), (101.0, 200.5));

        let (wx, wy) = to_world_coordinate(&raster, 0, 1);
        assert_eq!((wx, wy), (100.25, 198.0));
    }

    #[test]
    fn test_to_raster_coordinate() {
        // Test case with rotation/skew
        let raster = TestRaster {
            transform: [100.0, 1.0, 0.25, 200.0, 0.5, -2.0],
            spatial_shape: [10, 20],
        };

        // Reverse of the to_world_coordinate tests
        let (wx, wy) = to_raster_coordinate(&raster, 100.0, 200.0).unwrap();
        assert_eq!((wx, wy), (0, 0));

        let (wx, wy) = to_raster_coordinate(&raster, 107.5, 182.5).unwrap();
        assert_eq!((wx, wy), (5, 10));

        let (wx, wy) = to_raster_coordinate(&raster, 113.75, 166.5).unwrap();
        assert_eq!((wx, wy), (9, 19));

        let (wx, wy) = to_raster_coordinate(&raster, 101.0, 200.5).unwrap();
        assert_eq!((wx, wy), (1, 0));

        let (wx, wy) = to_raster_coordinate(&raster, 100.25, 198.0).unwrap();
        assert_eq!((wx, wy), (0, 1));

        // Less than one pixel and more than one pixel outside the top/left edge
        let raster = TestRaster {
            transform: [100.0, 2.0, 0.0, 200.0, 0.0, -2.0],
            spatial_shape: [10, 20],
        };
        let (wx, wy) = to_raster_coordinate(&raster, 99.0, 201.0).unwrap();
        assert_eq!((wx, wy), (-1, -1));

        let (wx, wy) = to_raster_coordinate(&raster, 97.0, 203.0).unwrap();
        assert_eq!((wx, wy), (-2, -2));

        // The corner of every pixel maps back to that pixel, also where the inverse
        // transform isn't exact
        for transform in [
            [43.08, 2.0, 1.0, 79.07, 1.0, 2.0],
            [43.08, 2.0, 0.0, 79.07, 0.0, -2.0],
        ] {
            let raster = TestRaster {
                transform,
                spatial_shape: [64, 32],
            };
            for x in 0..64 {
                for y in 0..32 {
                    let (wx, wy) = to_world_coordinate(&raster, x, y);
                    assert_eq!(to_raster_coordinate(&raster, wx, wy).unwrap(), (x, y));
                }
            }
        }

        // Check error handling for zero determinant
        let bad_raster = TestRaster {
            transform: [100.0, 1.0, 0.0, 200.0, 0.0, 0.0],
            spatial_shape: [10, 20],
        };
        let result = to_raster_coordinate(&bad_raster, 100.0, 200.0);
        assert!(result.is_err());
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("determinant is zero.")
        );
    }

    fn rotation_raster(scale_x: f64, scale_y: f64, skew_x: f64, skew_y: f64) -> TestRaster {
        TestRaster {
            transform: [0.0, scale_x, skew_x, 0.0, skew_y, scale_y],
            spatial_shape: [10, 20],
        }
    }
}
