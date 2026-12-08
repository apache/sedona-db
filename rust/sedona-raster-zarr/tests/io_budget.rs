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

//! Measure HTTP requests, not the loader's own permit counters: a codec may
//! fan one subset read out into several concurrent storage operations.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::Request;
use axum::http::{Method, header};
use axum::middleware::{Next, from_fn};
use axum::response::Response;
use sedona_raster::raster_loader::{AsyncRasterLoader, RasterLoadRequest};
use sedona_raster::view_entries::{ViewEntries, ViewEntry};
use sedona_raster_zarr::ZarrLoader;
use sedona_schema::raster::BandDataType;
use tempfile::TempDir;
use tower_http::services::ServeDir;
use zarrs::array::{ArrayBuilder, data_type};
use zarrs_filesystem::FilesystemStore;

#[derive(Default)]
struct Reads {
    active: AtomicUsize,
    peak: AtomicUsize,
    crop_gets: Mutex<Option<Vec<ShardGet>>>,
}

struct ShardGet {
    path: String,
    range: Option<String>,
}

struct ActiveRead(Arc<Reads>);

impl Drop for ActiveRead {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

async fn assert_subset_io_budget(sharded: bool) {
    let tmp = TempDir::new().unwrap();
    let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
    let chunk_shape = if sharded { vec![4, 6] } else { vec![2, 3] };
    let mut builder = ArrayBuilder::new(vec![4, 24], chunk_shape, data_type::uint8(), 0u8);
    if sharded {
        builder.subchunk_shape(vec![2, 3]);
    }
    let array = builder.build(store, "/pixels").unwrap();
    array.store_metadata().unwrap();
    let pixels: Vec<u8> = (0..96).collect();
    array
        .store_array_subset(&array.subset_all(), &pixels)
        .unwrap();

    let reads = Arc::new(Reads::default());
    let tracked = reads.clone();
    let router = Router::new()
        .fallback_service(ServeDir::new(tmp.path()))
        .layer(from_fn(move |req: Request, next: Next| {
            let reads = tracked.clone();
            async move {
                if req.method() == Method::GET
                    && req.uri().path().contains("/c/")
                    && let Some(gets) = reads.crop_gets.lock().unwrap().as_mut()
                {
                    let range = req
                        .headers()
                        .get(header::RANGE)
                        .map(|value| value.to_str().unwrap().to_owned());
                    gets.push(ShardGet {
                        path: req.uri().path().to_owned(),
                        range,
                    });
                }
                let active = reads.active.fetch_add(1, Ordering::SeqCst) + 1;
                reads.peak.fetch_max(active, Ordering::SeqCst);
                let _active = ActiveRead(reads);
                // Ensure overlapping requests are observable, and keep them
                // counted until their response bodies have been read.
                tokio::time::sleep(Duration::from_millis(2)).await;
                let (parts, body) = next.run(req).await.into_parts();
                let bytes = to_bytes(body, usize::MAX).await.unwrap();
                Response::from_parts(parts, Body::from(bytes))
            }
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let uri = format!("http://{}#array=pixels", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    // Also stop the server if an assertion panics.
    let _abort = ServerAbort(server.abort_handle());

    let full = ViewEntries::identity_for_shape(&[4, 24]);
    let crop = ViewEntries::new(vec![
        ViewEntry {
            source_axis: 0,
            start: 0,
            step: 1,
            steps: 2,
        },
        ViewEntry {
            source_axis: 1,
            start: 3,
            step: 1,
            steps: 6,
        },
    ]);
    let reqs: Vec<_> = [&full, &crop]
        .into_iter()
        .map(|view| RasterLoadRequest {
            uri: &uri,
            dim_names: &["y", "x"],
            source_shape: &[4, 24],
            view,
            data_type: BandDataType::UInt8,
        })
        .collect();
    let req_refs: Vec<_> = reqs.iter().collect();
    let cropped: Vec<u8> = pixels[3..9]
        .iter()
        .chain(&pixels[27..33])
        .copied()
        .collect();

    if sharded {
        // Isolate a cold crop so the full read cannot mask an extra shard fetch.
        *reads.crop_gets.lock().unwrap() = Some(Vec::new());
        let result = ZarrLoader::new().load(&[&reqs[1]]).await.unwrap();
        assert_eq!(result[0].bytes.as_slice(), cropped);
        let gets = reads.crop_gets.lock().unwrap().take().unwrap();
        assert_crop_ranges(tmp.path(), gets);
    }

    // Small budgets catch zarrs' default minimum of four. Five and seven
    // also catch rounding when it divides work between shards and codecs.
    for concurrency in [1, 2, 3, 5, 7] {
        reads.peak.store(0, Ordering::SeqCst);
        let loader = ZarrLoader::new().with_concurrency(concurrency);
        for _ in 0..2 {
            // Separate calls on clones share a budget, including when the
            // shard indexes are already cached from the previous iteration.
            let clones = [loader.clone(), loader.clone()];
            let results =
                futures::future::join_all(clones.iter().map(|loader| loader.load(&req_refs))).await;
            for results in results {
                let results = results.unwrap();
                assert_eq!(results[0].bytes.as_slice(), pixels);
                assert_eq!(results[1].bytes.as_slice(), cropped);
            }
        }
        assert_eq!(reads.active.load(Ordering::SeqCst), 0);
        let peak = reads.peak.load(Ordering::SeqCst);
        assert!(
            peak > 0 && peak <= concurrency,
            "sharded={sharded}, budget={concurrency}, actual HTTP peak={peak}"
        );
        if concurrency > 1 {
            assert!(peak > 1, "subset reads should still run concurrently");
        }
    }
}

fn assert_crop_ranges(root: &Path, gets: Vec<ShardGet>) {
    let mut expected = BTreeSet::new();
    // Rows 0..2, columns 3..9 cover the top-right inner chunk of shard 0
    // and the top-left of shard 1. Each shard has 24 raw u8 payload bytes
    // followed by its index. Locate the chunks by their unique first pixel
    // because the encoder can write them in any order.
    for (shard, first_pixel) in [(0, 3), (1, 6)] {
        let path = format!("/pixels/c/0/{shard}");
        let bytes = std::fs::read(root.join(path.trim_start_matches('/'))).unwrap();
        let start = bytes[..24].iter().position(|&v| v == first_pixel).unwrap();
        for offset in (start..start + 6).chain(24..bytes.len()) {
            expected.insert((path.clone(), offset));
        }
    }

    // Compare byte coverage so request order, splitting and coalescing are immaterial.
    let mut actual = BTreeSet::new();
    for ShardGet { path, range } in gets {
        let range = range.unwrap_or_else(|| panic!("whole-shard GET for {path}"));
        let (start, end) = range
            .strip_prefix("bytes=")
            .unwrap()
            .split_once('-')
            .unwrap();
        for offset in start.parse::<usize>().unwrap()..=end.parse::<usize>().unwrap() {
            actual.insert((path.clone(), offset));
        }
    }
    assert_eq!(actual, expected);
}

struct ServerAbort(tokio::task::AbortHandle);

impl Drop for ServerAbort {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[tokio::test]
async fn full_array_and_crop_reads_respect_io_budget() {
    assert_subset_io_budget(false).await;
}

#[tokio::test]
async fn sharded_full_array_and_crop_reads_respect_io_budget() {
    assert_subset_io_budget(true).await;
}

#[tokio::test]
async fn cold_opens_of_different_arrays_share_io_budget() {
    let tmp = TempDir::new().unwrap();
    let store = Arc::new(FilesystemStore::new(tmp.path()).unwrap());
    for name in ["a", "b"] {
        let array = ArrayBuilder::new([1, 1], [1, 1], data_type::uint8(), 0u8)
            .build(store.clone(), &format!("/{name}"))
            .unwrap();
        array.store_metadata().unwrap();
        array.store_chunk(&[0, 0], vec![1u8]).unwrap();
    }

    let reads = Arc::new(Reads::default());
    let tracked = reads.clone();
    let router = Router::new()
        .fallback_service(ServeDir::new(tmp.path()))
        .layer(from_fn(move |req: Request, next: Next| {
            let reads = tracked.clone();
            async move {
                let active = reads.active.fetch_add(1, Ordering::SeqCst) + 1;
                reads.peak.fetch_max(active, Ordering::SeqCst);
                let _active = ActiveRead(reads);
                tokio::time::sleep(Duration::from_millis(20)).await;
                let (parts, body) = next.run(req).await.into_parts();
                let bytes = to_bytes(body, usize::MAX).await.unwrap();
                Response::from_parts(parts, Body::from(bytes))
            }
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_uri = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let _abort = ServerAbort(server.abort_handle());

    let loader = ZarrLoader::new().with_concurrency(1);
    let loads = ["a", "b"].map(|name| {
        let loader = loader.clone();
        let uri = format!("{base_uri}#array={name}");
        async move {
            let view = ViewEntries::identity_for_shape(&[1, 1]);
            let req = RasterLoadRequest {
                uri: &uri,
                dim_names: &["y", "x"],
                source_shape: &[1, 1],
                view: &view,
                data_type: BandDataType::UInt8,
            };
            assert_eq!(
                loader.load(&[&req]).await.unwrap()[0].bytes.as_slice(),
                &[1]
            );
        }
    });
    futures::future::join_all(loads).await;
    assert_eq!(reads.peak.load(Ordering::SeqCst), 1);
    assert_eq!(reads.active.load(Ordering::SeqCst), 0);
}
