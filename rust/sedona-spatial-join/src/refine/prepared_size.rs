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
use geo_traits::{GeometryTrait, GeometryType};
use sedona_expr::statistics::GeoStatistics;
use sedona_geometry::types::GeometryTypeId;
use wkb::reader::Wkb;

/// The memory of one prepared geometry of a class: a fixed number of bytes plus a multiple
/// of the geometry's WKB size, given in percent (250 for 2.5 times the WKB size).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreparedSize {
    pub bytes_per_geometry: usize,
    pub wkb_percent: usize,
}

impl PreparedSize {
    /// `wkb_percent` percent of `wkb_bytes`, rounded up. Saturates only when the result does
    /// not fit.
    fn of_wkb(&self, wkb_bytes: usize) -> usize {
        let hundreds = (wkb_bytes / 100).saturating_mul(self.wkb_percent);
        let rest = (wkb_bytes % 100)
            .saturating_mul(self.wkb_percent)
            .div_ceil(100);
        hundreds.saturating_add(rest)
    }
}

/// Estimates the memory of prepared geometries from their class (puntal, lineal or
/// polygonal) and their WKB size. Geometry collections count as polygonal.
///
/// The coefficients of each refiner come from measurements of prepared geometries in
/// <https://github.com/apache/sedona-db/issues/281>.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreparedSizeModel {
    pub puntal: PreparedSize,
    pub lineal: PreparedSize,
    pub polygonal: PreparedSize,
}

impl PreparedSizeModel {
    /// Estimates the memory of preparing all the geometries described by `stats`.
    ///
    /// `stats` counts geometries per class but gives their WKB size only in total, so the
    /// WKB size is multiplied by the largest multiple among the classes present. When that
    /// is the puntal multiple and `stats` shows only single points, whose WKB size is known,
    /// it applies to their bytes only. Geometries that `stats` does not assign to a class,
    /// and WKB bytes without any counts, get the largest coefficients.
    pub(crate) fn estimate(&self, stats: &GeoStatistics) -> usize {
        let count =
            |count: Option<i64>| usize::try_from(count.unwrap_or(0).max(0)).unwrap_or(usize::MAX);
        let puntal = count(stats.puntal_count());
        let lineal = count(stats.lineal_count());
        let polygonal =
            count(stats.polygonal_count()).saturating_add(count(stats.collection_count()));
        let classified = puntal.saturating_add(lineal).saturating_add(polygonal);
        let unclassified = count(stats.total_geometries()).saturating_sub(classified);

        let others = [
            (lineal, self.lineal),
            (polygonal, self.polygonal),
            (unclassified, self.largest()),
        ];
        let fixed_bytes = others.iter().fold(
            puntal.saturating_mul(self.puntal.bytes_per_geometry),
            |sum, (count, size)| sum.saturating_add(count.saturating_mul(size.bytes_per_geometry)),
        );
        let others = others
            .iter()
            .filter(|(count, _)| *count > 0)
            .map(|(_, size)| *size)
            .max_by_key(|size| size.wkb_percent);
        let wkb_bytes = count(stats.total_size_bytes());
        fixed_bytes.saturating_add(self.estimate_of_wkb(stats, puntal, others, wkb_bytes))
    }

    /// The part of the estimate proportional to the WKB size, given the number of puntal
    /// geometries and the largest coefficients of the other classes present.
    fn estimate_of_wkb(
        &self,
        stats: &GeoStatistics,
        puntal: usize,
        others: Option<PreparedSize>,
        wkb_bytes: usize,
    ) -> usize {
        let Some(others) = others else {
            let size = if puntal > 0 {
                self.puntal
            } else {
                self.largest()
            };
            return size.of_wkb(wkb_bytes);
        };
        if puntal == 0 || others.wkb_percent >= self.puntal.wkb_percent {
            return others.of_wkb(wkb_bytes);
        }
        match single_point_wkb_bytes(stats, puntal) {
            Some(point_bytes) => {
                let point_bytes = point_bytes.min(wkb_bytes);
                self.puntal
                    .of_wkb(point_bytes)
                    .saturating_add(others.of_wkb(wkb_bytes - point_bytes))
            }
            None => self.puntal.of_wkb(wkb_bytes),
        }
    }

    /// Estimates the memory of one prepared geometry.
    pub(crate) fn geometry_size(&self, wkb: &Wkb<'_>) -> usize {
        let size = match wkb.as_type() {
            GeometryType::Point(_) | GeometryType::MultiPoint(_) => self.puntal,
            GeometryType::LineString(_)
            | GeometryType::MultiLineString(_)
            | GeometryType::Line(_) => self.lineal,
            _ => self.polygonal,
        };
        size.bytes_per_geometry + size.of_wkb(wkb.buf().len())
    }

    /// The largest coefficients of all classes.
    fn largest(&self) -> PreparedSize {
        let sizes = [self.puntal, self.lineal, self.polygonal];
        PreparedSize {
            bytes_per_geometry: sizes
                .iter()
                .map(|size| size.bytes_per_geometry)
                .max()
                .unwrap_or(0),
            wkb_percent: sizes.iter().map(|size| size.wkb_percent).max().unwrap_or(0),
        }
    }
}

/// The WKB size of `count` puntal geometries if `stats` shows that all of them are single
/// points: 5 bytes for the byte order and the type, and 8 bytes per coordinate. `None` if
/// `stats` has no geometry types or has multipoints.
fn single_point_wkb_bytes(stats: &GeoStatistics, count: usize) -> Option<usize> {
    let mut point_bytes = None;
    for type_and_dimensions in stats.geometry_types()?.iter() {
        match type_and_dimensions.geometry_type() {
            GeometryTypeId::Point => {
                let bytes = 5 + 8 * type_and_dimensions.dimensions().size();
                point_bytes = point_bytes.max(Some(bytes));
            }
            GeometryTypeId::MultiPoint | GeometryTypeId::Geometry => return None,
            _ => {}
        }
    }
    Some(count.saturating_mul(point_bytes?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use geo_traits::Dimensions;
    use sedona_geometry::types::{GeometryTypeAndDimensions, GeometryTypeAndDimensionsSet};

    const MODEL: PreparedSizeModel = PreparedSizeModel {
        puntal: PreparedSize {
            bytes_per_geometry: 100,
            wkb_percent: 200,
        },
        lineal: PreparedSize {
            bytes_per_geometry: 200,
            wkb_percent: 300,
        },
        polygonal: PreparedSize {
            bytes_per_geometry: 300,
            wkb_percent: 150,
        },
    };

    fn stats(puntal: i64, lineal: i64, polygonal: i64, collection: i64, wkb: i64) -> GeoStatistics {
        GeoStatistics::empty()
            .with_total_geometries(puntal + lineal + polygonal + collection)
            .with_puntal_count(puntal)
            .with_lineal_count(lineal)
            .with_polygonal_count(polygonal)
            .with_collection_count(collection)
            .with_total_size_bytes(wkb)
    }

    fn with_types(stats: GeoStatistics, types: &[(GeometryTypeId, Dimensions)]) -> GeoStatistics {
        let mut set = GeometryTypeAndDimensionsSet::new();
        for (geometry_type, dimensions) in types {
            set.insert_or_ignore(&GeometryTypeAndDimensions::new(*geometry_type, *dimensions));
        }
        stats.with_geometry_types(Some(set))
    }

    #[test]
    fn estimate_of_one_class_uses_its_coefficients() {
        assert_eq!(MODEL.estimate(&stats(10, 0, 0, 0, 1_000)), 10 * 100 + 2_000);
        assert_eq!(MODEL.estimate(&stats(0, 10, 0, 0, 1_000)), 10 * 200 + 3_000);
        assert_eq!(MODEL.estimate(&stats(0, 0, 10, 0, 1_000)), 10 * 300 + 1_500);
    }

    #[test]
    fn estimate_counts_collections_as_polygonal() {
        assert_eq!(MODEL.estimate(&stats(0, 0, 0, 10, 1_000)), 10 * 300 + 1_500);
        assert_eq!(MODEL.estimate(&stats(0, 0, 4, 6, 1_000)), 10 * 300 + 1_500);
    }

    #[test]
    fn estimate_of_mixed_classes_takes_the_largest_wkb_multiple() {
        // Lineal has the largest multiple among the classes present
        assert_eq!(
            MODEL.estimate(&stats(10, 5, 2, 0, 1_000)),
            10 * 100 + 5 * 200 + 2 * 300 + 3_000
        );
        // Without lineal geometries, puntal has the largest multiple
        assert_eq!(
            MODEL.estimate(&stats(10, 0, 2, 0, 1_000)),
            10 * 100 + 2 * 300 + 2_000
        );
    }

    #[test]
    fn estimate_of_unclassified_geometries_takes_the_largest_coefficients() {
        // No counts per class at all
        let unclassified = GeoStatistics::unspecified()
            .with_total_geometries(10)
            .with_total_size_bytes(1_000);
        assert_eq!(MODEL.estimate(&unclassified), 10 * 300 + 3_000);

        // Counts per class that cover only part of the geometries
        let partly = stats(4, 0, 0, 0, 1_000).with_total_geometries(10);
        assert_eq!(MODEL.estimate(&partly), 4 * 100 + 6 * 300 + 3_000);
    }

    #[test]
    fn estimate_of_nothing_is_zero() {
        assert_eq!(MODEL.estimate(&GeoStatistics::empty()), 0);
        assert_eq!(MODEL.estimate(&GeoStatistics::unspecified()), 0);
    }

    #[test]
    fn estimate_rounds_up() {
        assert_eq!(MODEL.estimate(&stats(0, 0, 1, 0, 3)), 300 + 5);
    }

    // Points take the largest multiple in MODEL, but the WKB of a single point has a known
    // size, so only that many bytes count with it.
    #[rstest::rstest]
    #[case(Dimensions::Xy, 21)]
    #[case(Dimensions::Xyz, 29)]
    #[case(Dimensions::Xym, 29)]
    #[case(Dimensions::Xyzm, 37)]
    fn estimate_takes_the_points_multiple_only_for_the_bytes_of_single_points(
        #[case] dimensions: Dimensions,
        #[case] point_bytes: usize,
    ) {
        // 5 points and 10 polygons of 1,000 WKB bytes
        let wkb = 10_000 + 5 * point_bytes;
        let stats = with_types(
            stats(5, 0, 10, 0, wkb as i64),
            &[
                (GeometryTypeId::Point, dimensions),
                (GeometryTypeId::Polygon, Dimensions::Xy),
            ],
        );
        assert_eq!(
            MODEL.estimate(&stats),
            5 * 100 + 10 * 300 + 5 * point_bytes * 2 + 15_000
        );
    }

    #[test]
    fn estimate_counts_points_of_several_dimensions_with_the_largest_point_size() {
        // 2 XY points (21 bytes), 3 XYZ points (29 bytes) and 10 polygons of 1,000 bytes:
        // 5 * 29 bytes count with the points' multiple, the other 9,984 with the polygons'
        let stats = with_types(
            stats(5, 0, 10, 0, 10_000 + 2 * 21 + 3 * 29),
            &[
                (GeometryTypeId::Point, Dimensions::Xy),
                (GeometryTypeId::Point, Dimensions::Xyz),
                (GeometryTypeId::Polygon, Dimensions::Xy),
            ],
        );
        assert_eq!(
            MODEL.estimate(&stats),
            5 * 100 + 10 * 300 + 5 * 29 * 2 + 9_984 * 3 / 2
        );
    }

    #[test]
    fn estimate_takes_the_points_multiple_for_all_bytes_unless_they_are_single_points() {
        let all_bytes = 5 * 100 + 10 * 300 + 10_105 * 2;
        // Multipoints have no fixed size
        let multipoints = with_types(
            stats(5, 0, 10, 0, 10_105),
            &[
                (GeometryTypeId::Point, Dimensions::Xy),
                (GeometryTypeId::MultiPoint, Dimensions::Xy),
                (GeometryTypeId::Polygon, Dimensions::Xy),
            ],
        );
        assert_eq!(MODEL.estimate(&multipoints), all_bytes);
        // Unknown geometry types
        let unknown = stats(5, 0, 10, 0, 10_105).with_geometry_types(None);
        assert_eq!(MODEL.estimate(&unknown), all_bytes);
    }

    #[test]
    fn estimate_takes_the_largest_multiple_for_point_bytes_when_points_have_a_smaller_one() {
        // Lines take a larger multiple than points in MODEL
        let stats = with_types(
            stats(5, 10, 0, 0, 10_105),
            &[
                (GeometryTypeId::Point, Dimensions::Xy),
                (GeometryTypeId::LineString, Dimensions::Xy),
            ],
        );
        assert_eq!(MODEL.estimate(&stats), 5 * 100 + 10 * 200 + 10_105 * 3);
    }

    // The index of a spatial partition estimates the memory of its build partitions again
    // from their combined statistics.
    #[test]
    fn estimates_of_points_and_polygons_cover_their_combined_estimate() {
        let points = with_types(
            stats(5, 0, 0, 0, 5 * 21),
            &[(GeometryTypeId::Point, Dimensions::Xy)],
        );
        let polygons = with_types(
            stats(0, 0, 10, 0, 10_000),
            &[(GeometryTypeId::Polygon, Dimensions::Xy)],
        );
        let mut combined = points.clone();
        combined.merge(&polygons);
        assert!(MODEL.estimate(&points) + MODEL.estimate(&polygons) >= MODEL.estimate(&combined));
    }

    #[test]
    fn estimate_of_bytes_without_counts_takes_the_largest_multiple() {
        let bytes_only = GeoStatistics::unspecified().with_total_size_bytes(1_000);
        assert_eq!(MODEL.estimate(&bytes_only), 3_000);
    }

    #[test]
    fn of_wkb_is_exact_when_only_the_intermediate_product_overflows() {
        let size = PreparedSize {
            bytes_per_geometry: 0,
            wkb_percent: 1_300,
        };
        let wkb_bytes = usize::MAX / 1_000;
        let expected = (wkb_bytes as u128 * 1_300).div_ceil(100) as usize;
        assert_eq!(size.of_wkb(wkb_bytes), expected);
        assert_eq!(size.of_wkb(usize::MAX), usize::MAX);
    }

    #[test]
    fn estimate_saturates_instead_of_overflowing() {
        assert_eq!(
            MODEL.estimate(&stats(0, 0, i64::MAX, 0, i64::MAX)),
            usize::MAX
        );
    }

    #[rstest::rstest]
    #[case("POINT (1 2)", 100, 200)]
    #[case("POINT Z (1 2 3)", 100, 200)]
    #[case("MULTIPOINT ((1 2), (3 4))", 100, 200)]
    #[case("LINESTRING (0 0, 1 1, 2 0)", 200, 300)]
    #[case("MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))", 200, 300)]
    #[case("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))", 300, 150)]
    #[case(
        "MULTIPOLYGON (((0 0, 0 1, 1 1, 0 0)), ((5 5, 5 6, 6 6, 5 5)))",
        300,
        150
    )]
    #[case("GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (0 0, 1 1))", 300, 150)]
    fn geometry_size_follows_the_class_of_the_wkb(
        #[case] wkt: &str,
        #[case] bytes_per_geometry: usize,
        #[case] wkb_percent: usize,
    ) {
        let buf = sedona_testing::create::make_wkb(wkt);
        let wkb = wkb::reader::read_wkb(&buf).unwrap();
        let expected = bytes_per_geometry + (wkb_percent * buf.len()).div_ceil(100);
        assert_eq!(MODEL.geometry_size(&wkb), expected);
    }
}
