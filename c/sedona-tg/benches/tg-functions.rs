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
use criterion::{Criterion, criterion_group, criterion_main};
use datafusion_common::ScalarValue;
use geo::{Densify, Euclidean, wkt};
use sedona_expr::function_set::FunctionSet;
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
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
