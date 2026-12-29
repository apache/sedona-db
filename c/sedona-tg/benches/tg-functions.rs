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

use arrow_array::{ArrayRef, builder::BinaryBuilder};
use criterion::{Criterion, criterion_group, criterion_main};
use datafusion_common::{
    ScalarValue,
    cast::{as_binary_array, as_boolean_array},
};
use geo::{Centroid, Densify, Euclidean, wkt};
use geo_traits::to_geo::ToGeoGeometry;
use sedona_expr::function_set::FunctionSet;
use sedona_geometry::wkb_factory::write_wkb_point;
use sedona_schema::datatypes::WKB_GEOMETRY;
use sedona_testing::benchmark_util::{
    BenchmarkArgSpec::*, BenchmarkArgs::*, NUM_BATCHES_SMALL, ROWS_PER_BATCH, benchmark,
};
use sedona_testing::testers::ScalarUdfTester;

fn criterion_benchmark(c: &mut Criterion) {
    let mut f = FunctionSet::new();
    for (name, kernel) in sedona_tg::register::scalar_kernels() {
        f.add_scalar_udf_impl(name, kernel).unwrap();
    }

    benchmark::scalar(
        c,
        &f,
        "tg",
        "st_intersects",
        ArrayScalar(Point, Polygon(10)),
    );
    benchmark::scalar(
        c,
        &f,
        "tg",
        "st_intersects",
        ArrayScalar(Point, Polygon(500)),
    );

    for vertices in [10, 48, 100] {
        benchmark::scalar(
            c,
            &f,
            "tg",
            "st_intersects",
            ArrayArray(Polygon(vertices), Point),
        );
    }
    for args in [
        ArrayArray(LineString(96), Point),
        ArrayScalar(LineString(96), Point),
        ArrayArray(LineString(48), LineString(10)),
        ArrayArray(LineString(48), Polygon(48)),
        ArrayArray(Polygon(48), LineString(48)),
        ArrayArray(Polygon(48), Polygon(48)),
    ] {
        benchmark::scalar(c, &f, "tg", "st_intersects", args);
    }
    benchmark::scalar(c, &f, "tg", "st_touches", ArrayArray(Polygon(96), Point));
    benchmark::scalar(
        c,
        &f,
        "tg",
        "st_contains",
        ArrayArray(Polygon(48), Polygon(48)),
    );

    // The random points span [-10, 10] on each axis. This L-shaped polygon
    // covers three quadrants, so both hits and misses pass its envelope check.
    let polygon = wkt!(POLYGON((-10.0 -10.0, 10.0 -10.0, 10.0 0.0, 0.0 0.0,
                                0.0 10.0, -10.0 10.0, -10.0 -10.0)));
    let polygon = Euclidean.densify(&polygon, 1.0);
    let mut wkb = Vec::new();
    wkb::writer::write_geometry(&mut wkb, &polygon, &Default::default()).unwrap();
    let polygons = ScalarValue::Binary(Some(wkb))
        .to_array_of_size(ROWS_PER_BATCH)
        .unwrap();
    let points = Point
        .build_arrays(1, NUM_BATCHES_SMALL, ROWS_PER_BATCH)
        .unwrap();
    let intersects = ScalarUdfTester::new(
        f.scalar_udf("st_intersects").unwrap().clone().into(),
        vec![WKB_GEOMETRY, WKB_GEOMETRY],
    );
    c.bench_function("tg-st_intersects-concave-polygon-points-in-envelope", |b| {
        b.iter(|| {
            for batch in &points {
                intersects
                    .invoke_array_array(polygons.clone(), batch.clone())
                    .unwrap();
            }
        })
    });
    for vertices in [96, 127] {
        bench_line_points_in_envelope(c, &intersects, vertices);
    }
}

fn bench_line_points_in_envelope(c: &mut Criterion, intersects: &ScalarUdfTester, vertices: usize) {
    let lines = LineString(vertices)
        .build_arrays(0, NUM_BATCHES_SMALL, ROWS_PER_BATCH)
        .unwrap();
    let mut centroids: Vec<ArrayRef> = Vec::new();
    let mut penultimate: Vec<ArrayRef> = Vec::new();
    for batch in &lines {
        let mut misses = BinaryBuilder::new();
        let mut hits = BinaryBuilder::new();
        for bytes in as_binary_array(batch).unwrap().iter() {
            let wkb = wkb::reader::read_wkb(bytes.unwrap()).unwrap();
            let geo::Geometry::LineString(line) = wkb.to_geometry() else {
                unreachable!("expected generated LineString");
            };
            // These lines follow a circle. The centroid is inside its envelope
            // and off the line; the penultimate vertex forces a late hit.
            write_wkb_point(&mut misses, line.centroid().unwrap().x_y()).unwrap();
            misses.append_value([]);
            write_wkb_point(&mut hits, line.0[vertices - 2].into()).unwrap();
            hits.append_value([]);
        }
        centroids.push(Arc::new(misses.finish()));
        penultimate.push(Arc::new(hits.finish()));
    }
    for (label, points, expected_hits) in [
        ("centroid", centroids, 0),
        ("penultimate-vertex", penultimate, ROWS_PER_BATCH),
    ] {
        let result = intersects
            .invoke_array_array(lines[0].clone(), points[0].clone())
            .unwrap();
        assert_eq!(
            as_boolean_array(&result).unwrap().true_count(),
            expected_hits
        );
        c.bench_function(
            &format!("tg-st_intersects-LineString({vertices})-{label}"),
            |b| {
                b.iter(|| {
                    for (line, point) in lines.iter().zip(&points) {
                        intersects
                            .invoke_array_array(line.clone(), point.clone())
                            .unwrap();
                    }
                });
            },
        );
    }
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
