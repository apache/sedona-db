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
/// polygonal) and their WKB size. Geometry collections count as polygonal. Single points and
/// multipoints have coefficients of their own: the points of a multipoint take less memory per
/// WKB byte than single points, but each multipoint takes more bytes of its own.
///
/// The coefficients of each refiner come from measurements of prepared geometries in
/// <https://github.com/apache/sedona-db/issues/281>.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PreparedSizeModel {
    pub point: PreparedSize,
    pub multipoint: PreparedSize,
    pub lineal: PreparedSize,
    pub polygonal: PreparedSize,
}

impl PreparedSizeModel {
    /// Estimates the memory of preparing all the geometries described by `stats`.
    ///
    /// If `stats` gives the number of empty geometries of each class and the WKB size of the
    /// others, and the number and WKB size of the multipoints among them, as the statistics of
    /// the build side do, each class takes its own coefficients for its geometries that are not
    /// empty, the only ones that a spatial index returns for a refiner to prepare: the bytes per
    /// geometry for each, and the multiple of their WKB size. Single points and multipoints
    /// each take their own.
    ///
    /// Otherwise `stats` counts geometries per class but gives their WKB size only in total,
    /// so the WKB size is multiplied by the largest multiple among the classes present. When
    /// that is the puntal multiple and `stats` shows only single points, whose WKB size is
    /// known, it applies to their bytes only. Geometries that `stats` does not assign to a
    /// class, and WKB bytes without any counts, get the largest coefficients.
    pub(crate) fn estimate(&self, stats: &GeoStatistics) -> usize {
        if let Some(estimate) = self.estimate_by_class(stats) {
            return estimate;
        }
        let puntal = to_usize(stats.puntal_count());
        let lineal = to_usize(stats.lineal_count());
        let polygonal =
            to_usize(stats.polygonal_count()).saturating_add(to_usize(stats.collection_count()));
        let classified = puntal.saturating_add(lineal).saturating_add(polygonal);
        let unclassified = to_usize(stats.total_geometries()).saturating_sub(classified);

        let others = [
            (lineal, self.lineal),
            (polygonal, self.polygonal),
            (unclassified, self.largest()),
        ];
        let puntal_size = self.puntal(stats);
        let fixed_bytes = others.iter().fold(
            puntal.saturating_mul(puntal_size.bytes_per_geometry),
            |sum, (count, size)| sum.saturating_add(count.saturating_mul(size.bytes_per_geometry)),
        );
        let others = others
            .iter()
            .filter(|(count, _)| *count > 0)
            .map(|(_, size)| *size)
            .max_by_key(|size| size.wkb_percent);
        let wkb_bytes = to_usize(stats.total_size_bytes());
        fixed_bytes.saturating_add(self.estimate_of_wkb(
            stats,
            puntal,
            puntal_size,
            others,
            wkb_bytes,
        ))
    }

    /// The estimate from the number of geometries of each class, the number of empty ones and
    /// the WKB size of the others, with single points and multipoints apart. `None` if `stats`
    /// lacks them or they do not describe all the geometries, as in statistics built without
    /// them: if a geometry has no class, if a class has geometries that are not empty but no WKB
    /// size or the reverse, if the multipoints are more, or larger, than the puntal geometries
    /// that are not empty, or if the WKB sizes exceed the total.
    fn estimate_by_class(&self, stats: &GeoStatistics) -> Option<usize> {
        let puntal_count = stats.puntal_count()?;
        let multipoint_count = stats.non_empty_multipoint_count()?;
        let puntal_bytes = stats.non_empty_puntal_size_bytes()?;
        let multipoint_bytes = stats.non_empty_multipoint_size_bytes()?;
        let classes = [
            (
                puntal_count.checked_sub(multipoint_count)?,
                stats.empty_puntal_count()?,
                puntal_bytes.checked_sub(multipoint_bytes)?,
                self.point,
            ),
            (multipoint_count, 0, multipoint_bytes, self.multipoint),
            (
                stats.lineal_count()?,
                stats.empty_lineal_count()?,
                stats.non_empty_lineal_size_bytes()?,
                self.lineal,
            ),
            (
                stats.polygonal_count()?,
                stats.empty_polygonal_count()?,
                stats.non_empty_polygonal_size_bytes()?,
                self.polygonal,
            ),
            (
                stats.collection_count()?,
                stats.empty_collection_count()?,
                stats.non_empty_collection_size_bytes()?,
                self.polygonal,
            ),
        ];
        let mut count = 0i64;
        let mut wkb_bytes = 0i64;
        let mut estimate = 0usize;
        for (class_count, empty, class_bytes, size) in classes {
            if empty < 0 || empty > class_count || class_bytes < 0 {
                return None;
            }
            let non_empty = class_count - empty;
            if (non_empty > 0) != (class_bytes > 0) {
                return None;
            }
            count = count.checked_add(class_count)?;
            wkb_bytes = wkb_bytes.checked_add(class_bytes)?;
            estimate = estimate
                .saturating_add(to_usize(Some(non_empty)).saturating_mul(size.bytes_per_geometry))
                .saturating_add(size.of_wkb(to_usize(Some(class_bytes))));
        }
        if Some(count) != stats.total_geometries() || Some(wkb_bytes) > stats.total_size_bytes() {
            return None;
        }
        Some(estimate)
    }

    /// The part of the estimate proportional to the WKB size, given the number of puntal
    /// geometries, their coefficients and the largest coefficients of the other classes
    /// present.
    fn estimate_of_wkb(
        &self,
        stats: &GeoStatistics,
        puntal: usize,
        puntal_size: PreparedSize,
        others: Option<PreparedSize>,
        wkb_bytes: usize,
    ) -> usize {
        let Some(others) = others else {
            let size = if puntal > 0 {
                puntal_size
            } else {
                self.largest()
            };
            return size.of_wkb(wkb_bytes);
        };
        if puntal == 0 || others.wkb_percent >= puntal_size.wkb_percent {
            return others.of_wkb(wkb_bytes);
        }
        match single_point_wkb_bytes(stats, puntal) {
            Some(point_bytes) => {
                let point_bytes = point_bytes.min(wkb_bytes);
                puntal_size
                    .of_wkb(point_bytes)
                    .saturating_add(others.of_wkb(wkb_bytes - point_bytes))
            }
            None => puntal_size.of_wkb(wkb_bytes),
        }
    }

    /// Estimates the memory of one prepared geometry.
    pub(crate) fn geometry_size(&self, wkb: &Wkb<'_>) -> usize {
        let size = match wkb.as_type() {
            GeometryType::Point(_) => self.point,
            GeometryType::MultiPoint(_) => self.multipoint,
            GeometryType::LineString(_)
            | GeometryType::MultiLineString(_)
            | GeometryType::Line(_) => self.lineal,
            _ => self.polygonal,
        };
        size.bytes_per_geometry
            .saturating_add(size.of_wkb(wkb.buf().len()))
    }

    /// The coefficients of the puntal geometries of `stats`: those of points if `stats` shows
    /// that all of them are single points, those of multipoints if it shows multipoints, and
    /// the larger of each otherwise.
    fn puntal(&self, stats: &GeoStatistics) -> PreparedSize {
        match only_single_points(stats) {
            Some(true) => self.point,
            Some(false) => self.multipoint,
            None => larger(self.point, self.multipoint),
        }
    }

    /// The largest coefficients of all classes.
    fn largest(&self) -> PreparedSize {
        [self.multipoint, self.lineal, self.polygonal]
            .into_iter()
            .fold(self.point, larger)
    }
}

/// The larger of the coefficients of `a` and `b`, each.
fn larger(a: PreparedSize, b: PreparedSize) -> PreparedSize {
    PreparedSize {
        bytes_per_geometry: a.bytes_per_geometry.max(b.bytes_per_geometry),
        wkb_percent: a.wkb_percent.max(b.wkb_percent),
    }
}

/// A count or size from statistics as `usize`: 0 if unknown or negative, `usize::MAX` if
/// larger.
fn to_usize(value: Option<i64>) -> usize {
    usize::try_from(value.unwrap_or(0).max(0)).unwrap_or(usize::MAX)
}

/// Whether `stats` shows that its puntal geometries are all single points (`Some(true)`) or
/// that some are multipoints (`Some(false)`). `None` if `stats` has no geometry types, none
/// puntal, or geometries of an unknown type.
fn only_single_points(stats: &GeoStatistics) -> Option<bool> {
    let mut points = false;
    let mut multipoints = false;
    for type_and_dimensions in stats.geometry_types()?.iter() {
        match type_and_dimensions.geometry_type() {
            GeometryTypeId::Point => points = true,
            GeometryTypeId::MultiPoint => multipoints = true,
            GeometryTypeId::Geometry => return None,
            _ => {}
        }
    }
    match (points, multipoints) {
        (_, true) => Some(false),
        (true, false) => Some(true),
        (false, false) => None,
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
        point: PreparedSize {
            bytes_per_geometry: 100,
            wkb_percent: 200,
        },
        multipoint: PreparedSize {
            bytes_per_geometry: 50,
            wkb_percent: 250,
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

    /// Statistics with the number of empty geometries and the WKB size of the others of each
    /// class, given as `(count, empty count, WKB size)` for puntal, lineal and polygonal
    /// geometries and collections, of which no multipoints. Each empty geometry takes 9 WKB
    /// bytes.
    fn class_stats(classes: [(i64, i64, i64); 4]) -> GeoStatistics {
        let [puntal, lineal, polygonal, collection] = classes;
        let empty_bytes = 9 * (puntal.1 + lineal.1 + polygonal.1 + collection.1);
        stats(
            puntal.0,
            lineal.0,
            polygonal.0,
            collection.0,
            puntal.2 + lineal.2 + polygonal.2 + collection.2 + empty_bytes,
        )
        .with_non_empty_puntal_size_bytes(puntal.2)
        .with_non_empty_lineal_size_bytes(lineal.2)
        .with_non_empty_polygonal_size_bytes(polygonal.2)
        .with_non_empty_collection_size_bytes(collection.2)
        .with_empty_puntal_count(puntal.1)
        .with_empty_lineal_count(lineal.1)
        .with_empty_polygonal_count(polygonal.1)
        .with_empty_collection_count(collection.1)
        .with_non_empty_multipoint_count(0)
        .with_non_empty_multipoint_size_bytes(0)
    }

    /// `stats` of which `count` multipoints that are not empty, of `bytes` WKB bytes, are among
    /// the puntal geometries.
    fn with_multipoints(stats: GeoStatistics, count: i64, bytes: i64) -> GeoStatistics {
        stats
            .with_non_empty_multipoint_count(count)
            .with_non_empty_multipoint_size_bytes(bytes)
    }

    // With the WKB size of each class, the multiple of each class applies to its own bytes:
    // a few multipoints among polygons do not raise the multiple of the polygons to theirs,
    // the largest in MODEL after the lineal one.
    #[test]
    fn estimate_applies_the_coefficients_of_each_class_to_its_own_bytes() {
        let multipoints = |stats| with_multipoints(stats, 2, 100);
        let stats = with_types(
            multipoints(class_stats([
                (2, 0, 100),
                (0, 0, 0),
                (10, 0, 1_000),
                (0, 0, 0),
            ])),
            &[
                (GeometryTypeId::MultiPoint, Dimensions::Xy),
                (GeometryTypeId::Polygon, Dimensions::Xy),
            ],
        );
        assert_eq!(MODEL.estimate(&stats), 2 * 50 + 250 + 10 * 300 + 1_500);
        let stats = with_types(
            multipoints(class_stats([
                (2, 0, 100),
                (5, 0, 500),
                (10, 0, 1_000),
                (4, 0, 400),
            ])),
            &[
                (GeometryTypeId::MultiPoint, Dimensions::Xy),
                (GeometryTypeId::LineString, Dimensions::Xy),
                (GeometryTypeId::Polygon, Dimensions::Xy),
                (GeometryTypeId::GeometryCollection, Dimensions::Xy),
            ],
        );
        assert_eq!(
            MODEL.estimate(&stats),
            2 * 50 + 250 + 5 * 200 + 1_500 + 14 * 300 + 2_100
        );
    }

    // Single points and multipoints that are not empty take their own coefficients, so a
    // multipoint among points, or an empty one, does not change the estimate of the points.
    #[test]
    fn estimate_takes_the_coefficients_of_points_and_multipoints_for_their_own() {
        let types = [
            (GeometryTypeId::Point, Dimensions::Xy),
            (GeometryTypeId::MultiPoint, Dimensions::Xy),
        ];
        // 10 points of 210 WKB bytes and 3 multipoints of 300
        let mixed = with_types(
            with_multipoints(
                class_stats([(13, 0, 510), (0, 0, 0), (0, 0, 0), (0, 0, 0)]),
                3,
                300,
            ),
            &types,
        );
        assert_eq!(MODEL.estimate(&mixed), 10 * 100 + 420 + 3 * 50 + 750);
        // 10 points and an empty multipoint
        let empty_multipoint = with_types(
            class_stats([(11, 1, 210), (0, 0, 0), (0, 0, 0), (0, 0, 0)]),
            &types,
        );
        assert_eq!(MODEL.estimate(&empty_multipoint), 10 * 100 + 420);
    }

    // The estimate of build partitions together is the sum of theirs.
    #[test]
    fn estimate_of_merged_statistics_is_the_sum_of_theirs() {
        let points = with_types(
            class_stats([(10, 0, 200), (0, 0, 0), (0, 0, 0), (0, 0, 0)]),
            &[(GeometryTypeId::Point, Dimensions::Xy)],
        );
        let multipoints = with_types(
            with_multipoints(
                class_stats([(4, 1, 400), (0, 0, 0), (2, 0, 600), (0, 0, 0)]),
                3,
                400,
            ),
            &[
                (GeometryTypeId::MultiPoint, Dimensions::Xy),
                (GeometryTypeId::Polygon, Dimensions::Xy),
            ],
        );
        let mut merged = points.clone();
        merged.merge(&multipoints);
        assert_eq!(
            MODEL.estimate(&merged),
            MODEL.estimate(&points) + MODEL.estimate(&multipoints)
        );
        assert_eq!(
            MODEL.estimate(&merged),
            10 * 100 + 400 + 3 * 50 + 1_000 + 2 * 300 + 900
        );
    }

    // Without per-class figures, puntal geometries take the coefficients of points if their
    // types show only single points, those of multipoints if they show multipoints, and the
    // larger of each if their types are unknown.
    #[test]
    fn estimate_takes_the_coefficients_of_points_only_for_single_points() {
        let puntal = stats(10, 0, 0, 0, 210);
        let points = with_types(puntal.clone(), &[(GeometryTypeId::Point, Dimensions::Xy)]);
        assert_eq!(MODEL.estimate(&points), 10 * 100 + 420);
        let multipoints = with_types(
            puntal.clone(),
            &[
                (GeometryTypeId::Point, Dimensions::Xy),
                (GeometryTypeId::MultiPoint, Dimensions::Xy),
            ],
        );
        assert_eq!(MODEL.estimate(&multipoints), 10 * 50 + 525);
        assert_eq!(MODEL.estimate(&puntal), 10 * 100 + 525);
        let unknown = with_types(
            puntal,
            &[
                (GeometryTypeId::Point, Dimensions::Xy),
                (GeometryTypeId::Geometry, Dimensions::Xy),
            ],
        );
        assert_eq!(MODEL.estimate(&unknown), 10 * 100 + 525);
    }

    // Empty geometries, which a spatial index never returns for a refiner to prepare, take
    // nothing, as NULLs do not.
    #[test]
    fn estimate_takes_nothing_for_empty_geometries() {
        let stats = class_stats([(0, 0, 0), (0, 0, 0), (10, 6, 1_000), (0, 0, 0)]);
        assert_eq!(MODEL.estimate(&stats), 4 * 300 + 1_500);
        let stats = class_stats([(3, 3, 0), (2, 2, 0), (10, 10, 0), (1, 1, 0)]);
        assert_eq!(MODEL.estimate(&stats), 0);
    }

    // Counts and sizes per class that do not describe all the geometries, as in statistics
    // built without them, are not used.
    #[test]
    fn estimate_ignores_classes_that_do_not_describe_all_the_geometries() {
        let polygons = class_stats([(0, 0, 0), (0, 0, 0), (10, 6, 1_000), (0, 0, 0)]);
        // Geometries without a class
        let more_geometries = polygons.clone().with_total_geometries(20);
        assert_eq!(MODEL.estimate(&more_geometries), 20 * 300 + 1_054 * 3);
        // More WKB bytes in the classes than in total
        let fewer_bytes = polygons.with_total_size_bytes(500);
        assert_eq!(MODEL.estimate(&fewer_bytes), 10 * 300 + 750);
        // Geometries that are not empty without WKB bytes, and the reverse
        assert_eq!(MODEL.estimate(&stats(0, 0, 10, 0, 1_000)), 10 * 300 + 1_500);
        let bytes_of_empty = class_stats([(0, 0, 0), (0, 0, 0), (10, 10, 1_000), (0, 0, 0)]);
        assert_eq!(MODEL.estimate(&bytes_of_empty), 10 * 300 + 1_635);
        // Negative counts
        let negative = class_stats([(-5, 0, 0), (0, 0, 0), (15, 0, 1_000), (0, 0, 0)]);
        assert_eq!(MODEL.estimate(&negative), 15 * 300 + 1_500);
        // Multipoints that are not among the puntal geometries that are not empty, or without
        // their size, and statistics without them
        let puntal = class_stats([(12, 2, 400), (0, 0, 0), (0, 0, 0), (0, 0, 0)]);
        let fallback = 12 * 100 + 1_045;
        for (count, bytes) in [(11, 400), (5, 401), (5, 0), (0, 100), (-1, 0), (1, -1)] {
            let multipoints = with_multipoints(puntal.clone(), count, bytes);
            assert_eq!(MODEL.estimate(&multipoints), fallback, "{count} {bytes}");
        }
        let without_multipoints = GeoStatistics::unspecified()
            .with_total_geometries(12)
            .with_puntal_count(12)
            .with_lineal_count(0)
            .with_polygonal_count(0)
            .with_collection_count(0)
            .with_total_size_bytes(418)
            .with_non_empty_puntal_size_bytes(400)
            .with_non_empty_lineal_size_bytes(0)
            .with_non_empty_polygonal_size_bytes(0)
            .with_non_empty_collection_size_bytes(0)
            .with_empty_puntal_count(2)
            .with_empty_lineal_count(0)
            .with_empty_polygonal_count(0)
            .with_empty_collection_count(0);
        assert_eq!(MODEL.estimate(&without_multipoints), fallback);
        // Statistics without some of them
        let unspecified = GeoStatistics::unspecified()
            .with_total_geometries(10)
            .with_polygonal_count(10)
            .with_total_size_bytes(1_000)
            .with_non_empty_polygonal_size_bytes(1_000);
        assert_eq!(MODEL.estimate(&unspecified), 10 * 300 + 1_500);
    }

    #[test]
    fn estimate_of_one_class_uses_its_coefficients() {
        let points = with_types(
            stats(10, 0, 0, 0, 1_000),
            &[(GeometryTypeId::Point, Dimensions::Xy)],
        );
        assert_eq!(MODEL.estimate(&points), 10 * 100 + 2_000);
        let multipoints = with_types(
            stats(10, 0, 0, 0, 2_000),
            &[(GeometryTypeId::MultiPoint, Dimensions::Xy)],
        );
        assert_eq!(MODEL.estimate(&multipoints), 10 * 50 + 5_000);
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
        // Without lineal geometries, puntal geometries of unknown types have the largest
        // multiple, the larger of points and multipoints
        assert_eq!(
            MODEL.estimate(&stats(10, 0, 2, 0, 1_000)),
            10 * 100 + 2 * 300 + 2_500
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

    // Multipoints have no fixed size, so the puntal multiple applies to all the WKB bytes when
    // it is the largest: that of multipoints, or the larger of points and multipoints for
    // geometries of unknown types.
    #[test]
    fn estimate_takes_the_puntal_multiple_for_all_bytes_unless_they_are_single_points() {
        let multipoints = with_types(
            stats(5, 0, 10, 0, 10_105),
            &[
                (GeometryTypeId::Point, Dimensions::Xy),
                (GeometryTypeId::MultiPoint, Dimensions::Xy),
                (GeometryTypeId::Polygon, Dimensions::Xy),
            ],
        );
        assert_eq!(MODEL.estimate(&multipoints), 5 * 50 + 10 * 300 + 25_263);
        let unknown = stats(5, 0, 10, 0, 10_105).with_geometry_types(None);
        assert_eq!(MODEL.estimate(&unknown), 5 * 100 + 10 * 300 + 25_263);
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
    #[case("MULTIPOINT ((1 2), (3 4))", 50, 250)]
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
