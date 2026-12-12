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

use arrow_array::{ArrayRef, BooleanArray, Int32Array, StringArray};
use arrow_schema::DataType;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use sedona_schema::datatypes::{RASTER, SedonaType};
use sedona_testing::raster_spec::{RasterSpec, raster_array};
use sedona_testing::testers::ScalarUdfTester;

fn summary_stats_count(c: &mut Criterion) {
    let functions = sedona_raster_functions::register::default_function_set();
    let udf = functions
        .scalar_udf("rs_summarystats")
        .unwrap()
        .clone()
        .into();
    let tester = ScalarUdfTester::new(
        udf,
        vec![
            RASTER,
            SedonaType::Arrow(DataType::Utf8),
            SedonaType::Arrow(DataType::Int32),
            SedonaType::Arrow(DataType::Boolean),
        ],
    );
    let mut group = c.benchmark_group("summary_stats_count");
    for size in [64usize, 1024] {
        for exclude_nodata in [false, true] {
            let spec = RasterSpec::d2(size as i64, size as i64)
                .band_values(&vec![1u8; size * size])
                .nodata(0u8);
            let args: Vec<ArrayRef> = vec![
                Arc::new(raster_array([Some(spec)])),
                Arc::new(StringArray::from(vec!["count"])),
                Arc::new(Int32Array::from(vec![1])),
                Arc::new(BooleanArray::from(vec![exclude_nodata])),
            ];
            group.bench_with_input(
                BenchmarkId::new(format!("exclude_nodata_{exclude_nodata}"), size),
                &args,
                |b, args| b.iter(|| tester.invoke_arrays(args.clone()).unwrap()),
            );
        }
    }
    group.finish();
}

criterion_group!(benches, summary_stats_count);
criterion_main!(benches);
