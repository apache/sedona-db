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

//! GDAL backend implementing [`sedona_raster::raster_loader::AsyncRasterLoader`].
//!
//! Reads OutDb raster bands identified by a `#band=N` URI fragment via
//! GDAL's blocking API. The blocking work runs on the runtime's blocking
//! pool, as `SpawnedTask`s, so the caller's async runtime is not stalled. Each read opens its file, reads the requested bands, and closes
//! it again; the loader keeps no datasets open between calls. Repeat loads
//! are served before they reach the loader, by `RS_EnsureLoaded`'s session
//! chunk cache, and GDAL's own `/vsicurl` cache makes reopening a remote
//! file cheap. A per-thread dataset cache here hit rarely (reads land on
//! whichever blocking thread is free), held open file descriptors on every
//! blocking thread the budget brings, and kept about a gigabyte more
//! resident on a 640-COG load, for no measurable gain in wall time.
//!
//! `load` treats its request slice as a batch: requests are grouped by
//! file, and each file is read by its own blocking task, so a batch of
//! COGs on object storage waits on many round trips at once rather than
//! one after another. A file named by several requests (one per band) is
//! opened once and its bands are read in turn by the same task, since a
//! GDAL dataset handle must not cross threads. Files read at once are
//! bounded by the loader's [`RasterIoBudget`], which every concurrent `load`
//! call on the loader and its clones shares: DataFusion runs one call per
//! partition at once, and the budget is what the storage sees in total, not
//! per partition. A session gives its loader the session's budget, which
//! `RS_FromPath`'s file opens draw on as well, so the cap is on pixel reads
//! and header opens together (`sedona.raster.io_concurrency`).
//!
//! Each blocking task waits for its permit on its own thread; the call never
//! waits for the budget as a future (the budget has no async acquire; see
//! `sedona_raster::io_budget`). The call spawns a file's task only once the
//! previous one has its permit, so it keeps at most one blocking thread
//! waiting for the budget. Results are placed by request index as the files
//! finish, and taken in file order, so a failing call reports its first
//! failing file.
//!
//! ## Cancellation
//!
//! Reads run as a loop of block-height-aligned strips
//! (`band.block_size().1` rows per iteration), with a cooperative
//! cancellation check between strips. When the outer async future is
//! dropped (e.g. a query is cancelled), a [`CancelOnDrop`] guard flips
//! an [`AtomicBool`] shared by every task of the call; the next iteration
//! of each task's loop observes the flag and returns a cancellation error
//! rather than running to completion. Files not yet spawned are never
//! started, a spawned task that has not begun is aborted with the call's
//! `SpawnedTask`s, and one still waiting for its permit returns as soon as
//! it gets one, without opening its file. The same guard fires when one file fails:
//! the call returns that error and the files still being read stop at
//! their next check. A task holds its share of the budget until its
//! blocking work has actually returned, so abandoned reads still count
//! against the budget while they wind down.
//!
//! Cancellation granularity is the source's natural block height:
//!
//! * Strip GeoTIFF: typically 1–64 rows per check (fine-grained).
//! * Tile GeoTIFF (COG): typically 256 rows per check (fine-grained).
//! * PNG/JPEG and similar whole-image-block formats: the first read
//!   forces full decompression in one call; subsequent in-call rows
//!   hit GDAL's block cache. Effectively whole-image cancellation
//!   granularity for these formats — the byte-cap below is the
//!   primary safety net for them.
//!
//! ## Byte cap
//!
//! Requests are pre-validated against [`MAX_OUTDB_LOAD_BYTES`] (4 GiB)
//! before the blocking task is spawned. This catches runaway requests
//! (corrupt metadata, accidentally-huge bands) at the boundary so they
//! can't tie up a blocking-pool thread.
//!
//! Registered against the per-session
//! [`RasterLoaderRegistry`](sedona_raster::raster_loader::RasterLoaderRegistry)
//! under the format key `"gdal"`. The `sedona` crate constructs a
//! [`GdalLoader`] during `SedonaContext` construction and registers
//! it during session bootstrap.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow_buffer::Buffer;
use arrow_schema::ArrowError;
use async_trait::async_trait;
use datafusion_common::{DataFusionError, Result as DFResult};
use datafusion_common_runtime::SpawnedTask;
use futures::StreamExt;
use futures::stream::FuturesOrdered;
use sedona_gdal::raster::rasterband::RasterBand;
use sedona_raster::io_budget::RasterIoBudget;
use sedona_raster::raster_loader::{AsyncRasterLoader, RasterLoadRequest, RasterLoadResult};
use sedona_raster::traits::{is_spatial_dim_pair, split_outdb_band_fragment};
use sedona_raster::view_entries::ViewEntries;
use sedona_schema::raster::BandDataType;
use tokio::sync::oneshot;

use crate::gdal_common::{convert_gdal_err, gdal_to_band_data_type, open_gdal_dataset, with_gdal};

/// Diagnostic name for the GDAL raster loader (reported via
/// [`AsyncRasterLoader::name`]). GDAL is a catch-all loader — it doesn't key
/// off a specific `outdb_format` — so this is an identity label, not a
/// dispatch key.
pub const GDAL_FORMAT: &str = "gdal";

/// Maximum bytes a single OutDb load request will produce.
///
/// For a loader-resolved, unit-stride 2-D view, the request produces just its
/// window; otherwise it produces the full source. Requests whose produced
/// bytes exceed this value are rejected before spawning the blocking read task.
/// 4 GiB is intentionally conservative: typical satellite imagery bands
/// (Landsat, Sentinel-2, MODIS) are under 1 GiB; anything larger usually
/// indicates corrupt metadata or an accidentally-huge band claim. If we
/// ever want a tunable here, [`SedonaOptions`] is the natural home for
/// the override.
pub const MAX_OUTDB_LOAD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// GDAL-backed `AsyncRasterLoader`.
///
/// The only state is the I/O budget, which clones share. Datasets are opened
/// per read and closed when the read returns (see the module docs).
#[derive(Debug, Clone)]
pub struct GdalLoader {
    /// The I/O budget: one permit per file read in flight, shared by every
    /// concurrent `load` call on this loader and its clones, and by whatever
    /// else the budget was handed to.
    budget: RasterIoBudget,
    io: Arc<IoCounters>,
}

/// In-flight file reads, for tests and benchmarks.
#[derive(Debug, Default)]
struct IoCounters {
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
}

impl IoCounters {
    /// Count one read as in flight until the returned guard drops, including
    /// when the read panics.
    fn enter(&self) -> InFlightRead<'_> {
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_in_flight.fetch_max(now, Ordering::SeqCst);
        InFlightRead(self)
    }
}

struct InFlightRead<'a>(&'a IoCounters);

impl Drop for InFlightRead<'_> {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Default for GdalLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl GdalLoader {
    /// A loader with a budget of its own, of
    /// [`DEFAULT_RASTER_IO_CONCURRENCY`](sedona_raster::io_budget::DEFAULT_RASTER_IO_CONCURRENCY).
    /// A session uses [`Self::with_budget`] instead.
    pub fn new() -> Self {
        Self {
            budget: RasterIoBudget::default(),
            io: Arc::new(IoCounters::default()),
        }
    }

    /// Draw on `budget`, typically the session's, shared with the session's
    /// other blocking raster I/O.
    pub fn with_budget(mut self, budget: RasterIoBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Draw on a fresh budget of `concurrency` files at once (clamped to at
    /// least 1). For tests and benchmarks.
    pub fn with_concurrency(self, concurrency: usize) -> Self {
        self.with_budget(RasterIoBudget::new(concurrency))
    }

    /// The budget this loader draws on.
    pub fn budget(&self) -> &RasterIoBudget {
        &self.budget
    }

    /// The budget's current limit: the most files read at once across all
    /// of the budget's users.
    pub fn concurrency(&self) -> usize {
        self.budget.limit()
    }

    /// The most file reads this loader has had in flight at once, over its
    /// lifetime. For tests and benchmarks.
    pub fn peak_in_flight(&self) -> usize {
        self.io.peak_in_flight.load(Ordering::SeqCst)
    }
}

/// Drop guard that flips an `AtomicBool` when the outer async future
/// is dropped. Paired with the `spawn_blocking` tasks that poll the same
/// flag between unit-of-work iterations: dropping the outer future
/// signals every blocking task of the call to exit at its next
/// checkpoint.
pub(crate) struct CancelOnDrop(pub(crate) Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[async_trait]
impl AsyncRasterLoader for GdalLoader {
    fn name(&self) -> &str {
        GDAL_FORMAT
    }

    /// GDAL is the catch-all byte loader: it attempts any band format,
    /// including the `None` that `RS_FromPath` emits — it opens the file
    /// with GDAL regardless of the declared format. Registered first so
    /// format-specific loaders (e.g. Zarr) registered later win for the
    /// formats they claim.
    fn supports_format(&self, _format: Option<&str>) -> bool {
        true
    }

    async fn load(&self, reqs: &[&RasterLoadRequest]) -> Result<Vec<RasterLoadResult>, ArrowError> {
        let load_requests = reqs
            .iter()
            .map(|req| self.validate_one(req))
            .collect::<Result<Vec<_>, ArrowError>>()?;

        self.load_all(load_requests).await
    }
}

/// A rectangular source window which GDAL can load directly. This is only
/// used for a standard, unit-stride Y/X view; views involving a permutation,
/// stride, broadcast, or reversal retain the full-source fallback.
#[derive(Debug, Clone, Copy)]
struct GdalWindow {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

pub(crate) struct OwnedGdalLoadRequest {
    uri: String,
    /// `uri` without its `#band=N` fragment: the file to open.
    path: String,
    /// The fragment's band, 1 if it has none.
    band: usize,
    window: GdalWindow,
    expected_bytes: usize,
    byte_size: usize,
    expected_dtype: BandDataType,
    result_source_shape: Vec<i64>,
    result_view: ViewEntries,
}

/// One file's reads for [`GdalLoader::load_files`]: the requests (tagged
/// with their index in the call's results) that read the file, all with
/// the same `path`, and an optional `prepare` step.
pub(crate) struct FileJob {
    pub(crate) reqs: Vec<(usize, OwnedGdalLoadRequest)>,
    /// Runs on the file's blocking thread before it waits for the I/O
    /// budget, for work the file needs before it can be opened (such as
    /// creating it in `/vsimem/`). What it returns is dropped once the
    /// file's read has returned, however it ends.
    pub(crate) prepare: Option<FilePrepare>,
}

pub(crate) type FilePrepare = Box<dyn FnOnce() -> DFResult<Box<dyn std::any::Any + Send>> + Send>;

/// The layout half of a read: the band's dims, shape, view and pixel type.
pub(crate) struct ReadShape<'a> {
    pub(crate) dim_names: &'a [&'a str],
    pub(crate) source_shape: &'a [i64],
    pub(crate) view: &'a ViewEntries,
    pub(crate) data_type: BandDataType,
}

impl<'a> ReadShape<'a> {
    fn of(req: &'a RasterLoadRequest<'a>) -> Self {
        Self {
            dim_names: req.dim_names,
            source_shape: req.source_shape,
            view: req.view,
            data_type: req.data_type,
        }
    }
}

impl GdalLoader {
    /// Validate one request and return the information we'll queue onto the worker
    fn validate_one(&self, req: &RasterLoadRequest) -> Result<OwnedGdalLoadRequest, ArrowError> {
        let (path, band) = split_outdb_band_fragment(req.uri)
            .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
        Self::validate_read(req.uri, path, band as usize, &ReadShape::of(req))
    }

    /// Check one read of `band` (1-based) of the file GDAL opens at `path`
    /// and work out the window to read. `uri` names the band in errors.
    pub(crate) fn validate_read(
        uri: &str,
        path: String,
        band: usize,
        req: &ReadShape<'_>,
    ) -> Result<OwnedGdalLoadRequest, ArrowError> {
        // Validate request shape synchronously, before spawning a blocking
        // task — these are programming errors, no point queueing them
        // onto a worker.
        if req.source_shape.len() != 2 {
            return Err(ArrowError::NotYetImplemented(format!(
                "GDAL raster loader only supports 2-D bands; got source_shape with {} dims",
                req.source_shape.len()
            )));
        }

        if req.dim_names.len() != 2 || !is_spatial_dim_pair(req.dim_names[0], req.dim_names[1]) {
            return Err(ArrowError::InvalidArgumentError(format!(
                "GDAL raster loader requires a 2-D spatial dim pair \
                 ([\"y\", \"x\"], [\"lat\", \"lon\"], or [\"latitude\", \"longitude\"]); got {:?}",
                req.dim_names
            )));
        }

        req.view.validate(req.source_shape).map_err(|e| {
            ArrowError::InvalidArgumentError(format!(
                "GDAL OutDb request has an invalid view for source_shape {:?}: {e}",
                req.source_shape
            ))
        })?;

        let source_height = usize::try_from(req.source_shape[0]).map_err(|_| {
            ArrowError::InvalidArgumentError(format!(
                "GDAL OutDb source_shape[0]={} exceeds usize::MAX",
                req.source_shape[0]
            ))
        })?;

        let source_width = usize::try_from(req.source_shape[1]).map_err(|_| {
            ArrowError::InvalidArgumentError(format!(
                "GDAL OutDb source_shape[1]={} exceeds usize::MAX",
                req.source_shape[1]
            ))
        })?;

        let (window, result_source_shape, result_view) = (!req.view.is_identity(req.source_shape))
            .then(|| native_window(req.view))
            .flatten()
            .map_or_else(
                || {
                    (
                        GdalWindow {
                            x: 0,
                            y: 0,
                            width: source_width,
                            height: source_height,
                        },
                        req.source_shape.to_vec(),
                        req.view.clone(),
                    )
                },
                |window| {
                    let shape = vec![window.height as i64, window.width as i64];
                    let view = ViewEntries::identity_for_shape(&shape);
                    (window, shape, view)
                },
            );

        let byte_size = req.data_type.byte_size();

        // Byte-cap validation: compute the bytes actually read (the direct
        // window for a native tile, otherwise the full source) in u64 with
        // checked arithmetic so a hostile request can't wrap to a small
        // accept-value. Reject before allocating.
        let expected_bytes_u64 = (window.height as u64)
            .checked_mul(window.width as u64)
            .and_then(|elems| elems.checked_mul(byte_size as u64))
            .ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "GDAL OutDb request byte count overflows u64 for window {}x{} × byte_size {}",
                    window.width, window.height, byte_size
                ))
            })?;
        if expected_bytes_u64 > MAX_OUTDB_LOAD_BYTES {
            return Err(ArrowError::InvalidArgumentError(format!(
                "GDAL OutDb request exceeds MAX_OUTDB_LOAD_BYTES ({} > {}); \
                 increase the cap or split the band into smaller reads",
                expected_bytes_u64, MAX_OUTDB_LOAD_BYTES
            )));
        }

        Ok(OwnedGdalLoadRequest {
            uri: uri.to_string(),
            path,
            band,
            window,
            expected_bytes: expected_bytes_u64 as usize,
            byte_size,
            expected_dtype: req.data_type,
            result_source_shape,
            result_view,
        })
    }

    pub(crate) async fn load_all(
        &self,
        reqs: Vec<OwnedGdalLoadRequest>,
    ) -> Result<Vec<RasterLoadResult>, ArrowError> {
        // Group requests by file, keeping first-appearance order, so that a
        // file named once per band is opened once, by one thread.
        let num_reqs = reqs.len();
        let mut files: Vec<Vec<(usize, OwnedGdalLoadRequest)>> = Vec::new();
        let mut file_index: HashMap<String, usize> = HashMap::new();
        for (req_idx, req) in reqs.into_iter().enumerate() {
            let idx = *file_index.entry(req.path.clone()).or_insert_with(|| {
                files.push(Vec::new());
                files.len() - 1
            });
            files[idx].push((req_idx, req));
        }
        let jobs = files.into_iter().map(|reqs| {
            Ok(FileJob {
                reqs,
                prepare: None,
            })
        });
        self.load_files(futures::stream::iter(jobs), num_reqs).await
    }

    /// Read files as `files` yields them, one blocking task per file, into
    /// `num_reqs` results placed by each request's index. A file arriving
    /// late delays only its own read. `files` is polled whenever this call
    /// is, so work it does to produce a file (a fetch) keeps going while
    /// earlier files are read; an error from it fails the call.
    pub(crate) async fn load_files<S>(
        &self,
        files: S,
        num_reqs: usize,
    ) -> Result<Vec<RasterLoadResult>, ArrowError>
    where
        S: futures::Stream<Item = Result<FileJob, ArrowError>>,
    {
        // Cancellation plumbing: the guard lives in this async fn's
        // frame. On normal completion `_guard` drops after every task has
        // returned, flipping the flag on finished work (no-op). When the
        // outer future is dropped mid-await, or when a file fails and the
        // call returns early, the guard drops and flips the flag; each
        // blocking task still running observes it at its next strip
        // boundary, and each still waiting for budget when it gets a permit,
        // and returns a cancellation error.
        let cancel: Arc<AtomicBool> = Arc::new(AtomicBool::new(false));
        let _guard = CancelOnDrop(Arc::clone(&cancel));

        // Each file is read by its own blocking task, which waits for its
        // permit of the shared I/O budget on its own thread and holds it
        // until the read has returned. Nothing here waits for the budget as
        // a future: the budget has no async acquire (see
        // `sedona_raster::io_budget`), so a task that polls a pending load
        // and then blocks its thread in `RS_FromPath` cannot be in line for
        // a slot it would never take. A task is spawned only once the
        // previous one has its permit, so a call keeps at most one thread
        // waiting for the budget, and as many reading as the budget lets it.
        // Files that arrive meanwhile wait in `ready`.
        //
        // Each file's buffers go into their requests' slots as the file
        // finishes. Results are taken in spawn order, so a failing call
        // reports the failure of its first failing file, whatever order the
        // reads end in. Returning early drops the rest: a task that has not
        // started is aborted with its `SpawnedTask`, reads in flight stop at
        // their next strip, and a task still waiting returns as soon as it
        // gets a permit, without opening anything.
        let mut files = std::pin::pin!(files);
        let mut files_done = false;
        let mut ready: std::collections::VecDeque<FileJob> = Default::default();
        let mut reads = FuturesOrdered::new();
        let mut waiting: Option<oneshot::Receiver<()>> = None;
        let mut results: Vec<Option<RasterLoadResult>> = vec![None; num_reqs];
        loop {
            if waiting.is_none()
                && let Some(FileJob { reqs, prepare }) = ready.pop_front()
            {
                let (got_permit, permit_signal) = oneshot::channel();
                let budget = self.budget.clone();
                let io = Arc::clone(&self.io);
                let cancel = Arc::clone(&cancel);
                reads.push_back(SpawnedTask::spawn_blocking(move || {
                    // A call dropped before this task began needs no copy.
                    if cancel.load(Ordering::Acquire) {
                        let _ = got_permit.send(());
                        return Err(cancelled_err(0, 0));
                    }
                    // Dropped when this returns, after the read.
                    let _prepared = match prepare {
                        Some(prepare) => match prepare() {
                            Ok(prepared) => Some(prepared),
                            Err(e) => {
                                // The next file may go: this one waits for
                                // nothing more.
                                let _ = got_permit.send(());
                                return Err(e);
                            }
                        },
                        None => None,
                    };
                    let _permit = budget.acquire_blocking();
                    // The call may be gone; it no longer listens.
                    let _ = got_permit.send(());
                    if cancel.load(Ordering::Acquire) {
                        return Err(cancelled_err(0, 0));
                    }
                    let _in_flight = io.enter();
                    read_file(reqs, &cancel)
                }));
                waiting = Some(permit_signal);
            }
            if files_done && ready.is_empty() && reads.is_empty() && waiting.is_none() {
                break;
            }
            tokio::select! {
                file = files.next(), if !files_done => match file {
                    Some(file) => ready.push_back(file?),
                    None => files_done = true,
                },
                read = reads.next(), if !reads.is_empty() => {
                    let read = read
                        .expect("guarded: reads is not empty")
                        .map_err(|e| {
                            ArrowError::ExternalError(Box::new(
                                sedona_common::sedona_internal_datafusion_err!(
                                    "GDAL raster loader task panicked: {e}"
                                ),
                            ))
                        })?;
                    for (req_idx, result) in
                        read.map_err(|e| ArrowError::ExternalError(Box::new(e)))?
                    {
                        results[req_idx] = Some(result);
                    }
                }
                // Resolves when the waiting task gets its permit, or ends
                // without one (an error, or a panic).
                _ = async { waiting.as_mut().expect("guarded by the precondition").await },
                    if waiting.is_some() => waiting = None,
            }
        }

        // Every request belongs to exactly one file, and a file's read
        // returns a buffer for each of its requests.
        results
            .into_iter()
            .enumerate()
            .map(|(req_idx, result)| {
                result.ok_or_else(|| {
                    ArrowError::ExternalError(Box::new(
                        sedona_common::sedona_internal_datafusion_err!(
                            "GDAL loader: request {req_idx} of {num_reqs} was never read"
                        ),
                    ))
                })
            })
            .collect()
    }
}

/// Return the GDAL-readable source window for a non-identity, ordinary 2-D
/// `[y, x]` slice. Other valid views need post-read layout operations, so
/// loading their full source remains the compatible fallback.
fn native_window(view: &ViewEntries) -> Option<GdalWindow> {
    let [y_entry, x_entry] = view.as_slice() else {
        return None;
    };
    if y_entry.source_axis != 0
        || x_entry.source_axis != 1
        || y_entry.step != 1
        || x_entry.step != 1
        || y_entry.start < 0
        || x_entry.start < 0
        || y_entry.steps < 0
        || x_entry.steps < 0
    {
        return None;
    }

    let y = usize::try_from(y_entry.start).ok()?;
    let x = usize::try_from(x_entry.start).ok()?;
    let height = usize::try_from(y_entry.steps).ok()?;
    let width = usize::try_from(x_entry.steps).ok()?;
    Some(GdalWindow {
        x,
        y,
        width,
        height,
    })
}

/// Read every requested band of one file, in request order, on the calling
/// (blocking) thread. Returns each band's bytes tagged with its request
/// index.
fn read_file(
    reqs: Vec<(usize, OwnedGdalLoadRequest)>,
    cancel: &AtomicBool,
) -> DFResult<Vec<(usize, RasterLoadResult)>> {
    let Some((_, first)) = reqs.first() else {
        return Ok(Vec::new());
    };
    with_gdal(|gdal| {
        // The file's bands share one open dataset, closed when this returns.
        let dataset = open_gdal_dataset(gdal, &first.path, None)?;
        let mut buffers = Vec::with_capacity(reqs.len());
        for (req_idx, req) in &reqs {
            if cancel.load(Ordering::Acquire) {
                return Err(cancelled_err(0, req.window.height));
            }
            let band = dataset.rasterband(req.band).map_err(convert_gdal_err)?;

            // Verify the file's pixel type matches the band metadata's
            // claim BEFORE reading. The bytes-out path doesn't convert;
            // a mismatch would produce a 2x-or-N/2 byte count and the
            // size check in `RS_EnsureLoaded` would mis-blame the
            // loader for size rather than naming the dtype mismatch.
            // Catch it cleanly here.
            let file_dtype = gdal_to_band_data_type(band.band_type())?;
            if file_dtype != req.expected_dtype {
                return sedona_common::sedona_internal_err!(
                    "GDAL OutDb band metadata claims {:?} but file {} band {} is {:?}",
                    req.expected_dtype,
                    req.uri,
                    req.band,
                    file_dtype
                );
            }

            // Pre-allocate the output buffer once; each strip read
            // writes into a contiguous slice.
            let mut output = vec![0u8; req.expected_bytes];
            read_band_window_blockwise(&band, &mut output, req.window, req.byte_size, cancel)?;
            buffers.push((
                *req_idx,
                RasterLoadResult {
                    bytes: Buffer::from_vec(output),
                    source_shape: req.result_source_shape.clone(),
                    view: req.result_view.clone(),
                },
            ));
        }
        Ok(buffers)
    })
}

/// Read a band's source `window` into `output` in row-major order, looping
/// over block-height-aligned horizontal strips.
///
/// The cancellation flag is checked between strips. Each iteration
/// reads at most `block_h` rows via [`RasterBand::read_into_bytes`]
/// directly into the appropriate slice of `output`. For strip-layout
/// files, each iteration covers exactly one strip; for tile-layout
/// files, each iteration covers one row of tiles. GDAL's internal
/// block cache amortises decompression cost so the per-iteration
/// overhead is small.
///
/// `output` must have length `window.width * window.height * byte_size`;
/// assumed by the caller.
fn read_band_window_blockwise(
    band: &RasterBand<'_>,
    output: &mut [u8],
    window: GdalWindow,
    byte_size: usize,
    cancel: &AtomicBool,
) -> DFResult<()> {
    let row_bytes = window.width.saturating_mul(byte_size);
    // `block_size().1` is the band's natural strip / tile height. Edge
    // bands sometimes report `0` for degenerate inputs; clamp to >=1
    // so the loop always makes progress.
    let (_block_w, block_h) = band.block_size();
    let block_h = block_h.max(1);

    let mut y_start: usize = 0;
    while y_start < window.height {
        // Also stop at process exit, which waits for in-flight GDAL calls.
        if cancel.load(Ordering::Acquire) || sedona_gdal::global::is_gdal_exiting() {
            return Err(cancelled_err(y_start, window.height));
        }
        let chunk_h = (window.height - y_start).min(block_h);
        let byte_off = y_start.saturating_mul(row_bytes);
        let byte_end = byte_off.saturating_add(chunk_h.saturating_mul(row_bytes));
        // Sanity: should always hold given the caller's pre-allocated
        // output slice; defensive in case of arithmetic surprises.
        if byte_end > output.len() {
            return sedona_common::sedona_internal_err!(
                "GDAL OutDb read range [{}..{}) exceeds output buffer length {}",
                byte_off,
                byte_end,
                output.len()
            );
        }
        band.read_into_bytes(
            (window.x as isize, (window.y + y_start) as isize),
            (window.width, chunk_h),
            (window.width, chunk_h),
            &mut output[byte_off..byte_end],
            None,
        )
        .map_err(convert_gdal_err)?;
        y_start += chunk_h;
    }
    Ok(())
}

fn cancelled_err(y_start: usize, height: usize) -> DataFusionError {
    sedona_common::sedona_internal_datafusion_err!(
        "GDAL OutDb load cancelled at row {y_start} of {height}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gdal_common::with_gdal;
    use sedona_gdal::raster::types::Buffer as GdalBuffer;
    use sedona_raster::io_budget::DEFAULT_RASTER_IO_CONCURRENCY;
    use sedona_raster::view_entries::{ViewEntries, ViewEntry};
    use sedona_schema::raster::BandDataType;
    use tempfile::TempDir;

    /// Write a 2-row × 3-col UInt8 GeoTIFF and return its path. Pixels
    /// `0..6` in row-major C-order.
    fn write_uint8_geotiff(dir: &TempDir, name: &str) -> String {
        let path = dir.path().join(name);
        let path_str = path.to_string_lossy().to_string();
        with_gdal(|gdal| {
            let driver = gdal.get_driver_by_name("GTiff").unwrap();
            let dataset = driver
                .create_with_band_type::<u8>(&path_str, 3, 2, 1)
                .unwrap();
            dataset
                .set_geo_transform(&[0.0, 1.0, 0.0, 2.0, 0.0, -1.0])
                .unwrap();
            let band = dataset.rasterband(1).unwrap();
            let mut buffer = GdalBuffer::new((3, 2), (0..6u8).collect::<Vec<_>>());
            band.write((0, 0), (3, 2), &mut buffer).unwrap();
            Ok(())
        })
        .unwrap();
        path_str
    }

    /// Write a `width × height` UInt8 GeoTIFF where pixel `(x, y)` = `(y * width + x) as u8`.
    /// Used to verify block-aligned strip reads assemble identical bytes
    /// to a single bulk read.
    fn write_pattern_geotiff(dir: &TempDir, name: &str, width: usize, height: usize) -> String {
        let path = dir.path().join(name);
        let path_str = path.to_string_lossy().to_string();
        with_gdal(|gdal| {
            let driver = gdal.get_driver_by_name("GTiff").unwrap();
            let dataset = driver
                .create_with_band_type::<u8>(&path_str, width, height, 1)
                .unwrap();
            dataset
                .set_geo_transform(&[0.0, 1.0, 0.0, height as f64, 0.0, -1.0])
                .unwrap();
            let band = dataset.rasterband(1).unwrap();
            let pixels: Vec<u8> = (0..width * height).map(|i| (i % 251) as u8).collect();
            let mut buffer = GdalBuffer::new((width, height), pixels);
            band.write((0, 0), (width, height), &mut buffer).unwrap();
            Ok(())
        })
        .unwrap();
        path_str
    }

    #[tokio::test]
    async fn gdal_loader_reads_2d_uint8_geotiff() {
        let tmp = TempDir::new().unwrap();
        let path = write_uint8_geotiff(&tmp, "fixture.tif");
        let uri = format!("{path}#band=1");

        let loader = GdalLoader::new();
        let req = RasterLoadRequest {
            uri: &uri,
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]),
            data_type: BandDataType::UInt8,
        };

        let result = loader.load(&[&req]).await.unwrap();
        assert_eq!(result[0].bytes.len(), 6);
        assert_eq!(result[0].bytes.as_slice(), &[0u8, 1, 2, 3, 4, 5]);
    }

    #[tokio::test]
    async fn gdal_loader_reads_only_a_native_tile_window() {
        let tmp = TempDir::new().unwrap();
        let path = write_pattern_geotiff(&tmp, "tile-window.tif", 8, 8);
        let uri = format!("{path}#band=1");
        let view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 2,
                step: 1,
                steps: 3,
            },
            ViewEntry {
                source_axis: 1,
                start: 4,
                step: 1,
                steps: 2,
            },
        ]);
        let req = RasterLoadRequest {
            uri: &uri,
            dim_names: &["y", "x"],
            source_shape: &[8, 8],
            view: &view,
            data_type: BandDataType::UInt8,
        };

        let result = GdalLoader::new().load(&[&req]).await.unwrap();
        let tile = &result[0];
        assert_eq!(
            tile.bytes.len(),
            3 * 2,
            "must allocate only the tile window"
        );
        assert_eq!(tile.bytes.as_slice(), &[20, 21, 28, 29, 36, 37]);
        assert_eq!(tile.source_shape, vec![3, 2]);
        assert!(tile.view.is_identity(&[3, 2]));
    }

    #[test]
    fn gdal_loader_applies_byte_cap_to_native_tile_window() {
        // A full 65_536² Float32 source is 16 GiB, but its 1 × 1 tile is
        // four bytes. Validation must admit the tile before opening the file.
        let view = ViewEntries::new(vec![
            ViewEntry {
                source_axis: 0,
                start: 65_535,
                step: 1,
                steps: 1,
            },
            ViewEntry {
                source_axis: 1,
                start: 65_535,
                step: 1,
                steps: 1,
            },
        ]);
        let req = RasterLoadRequest {
            uri: "ignored",
            dim_names: &["y", "x"],
            source_shape: &[1 << 16, 1 << 16],
            view: &view,
            data_type: BandDataType::Float32,
        };

        let planned = GdalLoader::new().validate_one(&req).unwrap();
        assert_eq!(planned.expected_bytes, 4);
        assert_eq!(planned.result_source_shape, vec![1, 1]);
    }

    #[tokio::test]
    async fn gdal_loader_defaults_to_band_1_when_fragment_missing() {
        let tmp = TempDir::new().unwrap();
        let path = write_uint8_geotiff(&tmp, "no_fragment.tif");
        let uri = path;

        let loader = GdalLoader::new();
        let req = RasterLoadRequest {
            uri: &uri,
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]),
            data_type: BandDataType::UInt8,
        };
        let result = loader.load(&[&req]).await.unwrap();
        assert_eq!(result[0].bytes.len(), 6);
    }

    #[tokio::test]
    async fn load_files_prepares_and_reads_files_out_of_order() {
        // Each file exists only once its `prepare` has copied it into place,
        // and is removed when the guard `prepare` returned is dropped.
        struct RemoveOnDrop(std::path::PathBuf);
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                // The failing call below may outlive the directory.
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let tmp = TempDir::new().unwrap();
        // Two sources of different sizes, so a swapped result shows.
        let small = write_uint8_geotiff(&tmp, "small.tif"); // 3 x 2
        let large = write_pattern_geotiff(&tmp, "large.tif", 4, 2);
        let loader = GdalLoader::new();
        let job = |name: &str, req_idx: usize| {
            let (source, shape) = if req_idx == 0 {
                (small.clone(), [2, 3])
            } else {
                (large.clone(), [2, 4])
            };
            let target = tmp.path().join(name);
            let req = loader
                .validate_one(&RasterLoadRequest {
                    uri: target.to_str().unwrap(),
                    dim_names: &["y", "x"],
                    source_shape: &shape,
                    view: &ViewEntries::identity_for_shape(&shape),
                    data_type: BandDataType::UInt8,
                })
                .unwrap();
            let prepare: FilePrepare = Box::new(move || {
                // The failing call below may outlive the directory.
                let _ = std::fs::copy(&source, &target);
                Ok(Box::new(RemoveOnDrop(target)))
            });
            FileJob {
                reqs: vec![(req_idx, req)],
                prepare: Some(prepare),
            }
        };

        // The second request's file arrives first; results go by index.
        let files = futures::stream::iter([Ok(job("b.tif", 1)), Ok(job("a.tif", 0))]);
        let results = loader.load_files(files, 2).await.unwrap();
        assert_eq!(results[0].bytes.as_slice(), (0..6u8).collect::<Vec<_>>());
        assert_eq!(results[1].bytes.as_slice(), (0..8u8).collect::<Vec<_>>());
        assert!(!tmp.path().join("a.tif").exists());
        assert!(!tmp.path().join("b.tif").exists());

        // An error from the stream fails the call.
        let files = futures::stream::iter([
            Ok(job("c.tif", 0)),
            Err(ArrowError::ComputeError("fetch failed".to_string())),
        ]);
        let err = loader.load_files(files, 2).await.unwrap_err();
        assert!(err.to_string().contains("fetch failed"), "{err}");

        // So does a failing `prepare`.
        let failing = FileJob {
            prepare: Some(Box::new(|| {
                sedona_common::sedona_internal_err!("prepare failed")
            })),
            ..job("d.tif", 0)
        };
        let files = futures::stream::iter([Ok(failing)]);
        let err = loader.load_files(files, 1).await.unwrap_err();
        assert!(err.to_string().contains("prepare failed"), "{err}");
    }

    #[tokio::test]
    async fn gdal_loader_rejects_non_2d_source_shape() {
        let loader = GdalLoader::new();
        let req = RasterLoadRequest {
            uri: "ignored",
            dim_names: &["t", "y", "x"],
            source_shape: &[2, 3, 4],
            view: &ViewEntries::identity_for_shape(&[2, 3, 4]),
            data_type: BandDataType::UInt8,
        };
        let err = loader.load(&[&req]).await.unwrap_err();
        assert!(
            err.to_string().contains("2-D"),
            "expected 2-D rejection diagnostic, got: {err}"
        );
    }

    #[tokio::test]
    async fn gdal_loader_rejects_unrecognized_dim_names() {
        let loader = GdalLoader::new();
        let req = RasterLoadRequest {
            uri: "ignored",
            dim_names: &["x", "y"], // transposed — not a recognized (y, x) pair
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]),
            data_type: BandDataType::UInt8,
        };
        let err = loader.load(&[&req]).await.unwrap_err();
        assert!(
            err.to_string().contains("spatial dim pair"),
            "expected spatial-dim-pair rejection diagnostic, got: {err}"
        );
    }

    #[tokio::test]
    async fn gdal_loader_accepts_latlon_dim_names() {
        let tmp = TempDir::new().unwrap();
        let path = write_uint8_geotiff(&tmp, "latlon.tif");
        let uri = format!("{path}#band=1");

        let loader = GdalLoader::new();
        let req = RasterLoadRequest {
            uri: &uri,
            dim_names: &["lat", "lon"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]),
            data_type: BandDataType::UInt8,
        };
        // lat/lon is a recognized spatial pair, so the request is accepted and
        // the GeoTIFF is read just like a ["y", "x"] band.
        let result = loader.load(&[&req]).await.unwrap();
        assert_eq!(result[0].bytes.len(), 6);
    }

    #[tokio::test]
    async fn gdal_loader_errors_when_dtype_disagrees_with_file() {
        let tmp = TempDir::new().unwrap();
        let path = write_uint8_geotiff(&tmp, "dtype_mismatch.tif");
        let uri = format!("{path}#band=1");

        let loader = GdalLoader::new();
        let req = RasterLoadRequest {
            uri: &uri,
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]), // File is UInt8 but we claim Int16 — should fail with a
            // clear dtype-mismatch message, not garbled bytes.
            data_type: BandDataType::Int16,
        };
        let err = loader.load(&[&req]).await.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("metadata claims") && (msg.contains("UInt8") || msg.contains("Int16")),
            "expected dtype-mismatch diagnostic, got: {msg}"
        );
    }

    #[tokio::test]
    async fn gdal_loader_errors_on_missing_file() {
        let loader = GdalLoader::new();
        let req = RasterLoadRequest {
            uri: "/nonexistent/path/to/file.tif#band=1",
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]),
            data_type: BandDataType::UInt8,
        };
        let err = loader.load(&[&req]).await.unwrap_err();
        // GDAL's "no such file" error message wraps through our convert.
        assert!(err.to_string().to_lowercase().contains("nonexistent"));
    }

    #[tokio::test]
    async fn gdal_loader_errors_on_band_index_out_of_range() {
        let tmp = TempDir::new().unwrap();
        let path = write_uint8_geotiff(&tmp, "oob_band.tif");
        // File has 1 band; ask for band 5.
        let uri = format!("{path}#band=5");

        let loader = GdalLoader::new();
        let req = RasterLoadRequest {
            uri: &uri,
            dim_names: &["y", "x"],
            source_shape: &[2, 3],
            view: &ViewEntries::identity_for_shape(&[2, 3]),
            data_type: BandDataType::UInt8,
        };
        let err = loader.load(&[&req]).await.unwrap_err();
        let msg = err.to_string();
        // GDAL surfaces this as a band-index error; just verify the
        // dispatch went through and the error was propagated, not the
        // exact GDAL phrasing.
        assert!(
            !msg.contains("dim_names") && !msg.contains("2-D"),
            "expected a GDAL-layer error, not request-validation; got: {msg}"
        );
    }

    #[tokio::test]
    async fn gdal_loader_rejects_request_over_byte_cap() {
        let loader = GdalLoader::new();
        // 2^31 elements × 4 bytes = 8 GiB, well over the 4 GiB cap.
        // (Source shape values are u64, so this fits the request
        // struct; only the cap should reject it.)
        let req = RasterLoadRequest {
            uri: "ignored",
            dim_names: &["y", "x"],
            source_shape: &[1 << 16, 1 << 16],
            view: &ViewEntries::identity_for_shape(&[1 << 16, 1 << 16]),
            data_type: BandDataType::Float32,
        };
        let err = loader.load(&[&req]).await.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("MAX_OUTDB_LOAD_BYTES"),
            "expected byte-cap diagnostic, got: {msg}"
        );
    }

    #[tokio::test]
    async fn gdal_loader_multi_strip_read_matches_single_call() {
        // 64-row image: at default GTiff strip layout, this produces
        // multiple strips, exercising the block-iter loop.
        let tmp = TempDir::new().unwrap();
        let path = write_pattern_geotiff(&tmp, "multistrip.tif", 16, 64);
        let uri = format!("{path}#band=1");

        let loader = GdalLoader::new();
        let req = RasterLoadRequest {
            uri: &uri,
            dim_names: &["y", "x"],
            source_shape: &[64, 16],
            view: &ViewEntries::identity_for_shape(&[64, 16]),
            data_type: BandDataType::UInt8,
        };
        let result = loader.load(&[&req]).await.unwrap();
        let expected: Vec<u8> = (0..16 * 64).map(|i| (i % 251) as u8).collect();
        assert_eq!(result[0].bytes.as_slice(), expected.as_slice());
    }

    /// Pre-arm the cancellation flag, then drive `read_band_window_blockwise`
    /// directly against a real band. The loop should bail before
    /// reading anything.
    #[test]
    fn read_band_window_blockwise_honours_pre_cancelled_flag() {
        let tmp = TempDir::new().unwrap();
        let path = write_pattern_geotiff(&tmp, "cancel.tif", 16, 64);
        with_gdal(|gdal| {
            let dataset = open_gdal_dataset(gdal, &path, None)?;
            let band = dataset.rasterband(1).map_err(convert_gdal_err)?;
            let cancel = AtomicBool::new(true);
            let mut out = vec![0u8; 16 * 64];
            let err = read_band_window_blockwise(
                &band,
                &mut out,
                GdalWindow {
                    x: 0,
                    y: 0,
                    width: 16,
                    height: 64,
                },
                1,
                &cancel,
            )
            .expect_err("pre-armed cancel flag should short-circuit the loop");
            let msg = err.to_string();
            assert!(
                msg.contains("cancelled"),
                "expected a cancellation diagnostic, got: {msg}"
            );
            // Output buffer was never written into.
            assert!(out.iter().all(|&b| b == 0));
            Ok(())
        })
        .unwrap();
    }

    /// Write a 2 × 3 UInt8 GeoTIFF with two bands, band `b` holding pixels
    /// `10 * b + (0..6)`.
    fn write_two_band_geotiff(dir: &TempDir, name: &str) -> String {
        let path = dir.path().join(name);
        let path_str = path.to_string_lossy().to_string();
        with_gdal(|gdal| {
            let driver = gdal.get_driver_by_name("GTiff").unwrap();
            let dataset = driver
                .create_with_band_type::<u8>(&path_str, 3, 2, 2)
                .unwrap();
            dataset
                .set_geo_transform(&[0.0, 1.0, 0.0, 2.0, 0.0, -1.0])
                .unwrap();
            for b in 1..=2u8 {
                let band = dataset.rasterband(b as usize).unwrap();
                let pixels = (0..6u8).map(|i| 10 * b + i).collect::<Vec<_>>();
                let mut buffer = GdalBuffer::new((3, 2), pixels);
                band.write((0, 0), (3, 2), &mut buffer).unwrap();
            }
            Ok(())
        })
        .unwrap();
        path_str
    }

    /// `n` distinct 2 × 3 UInt8 GeoTIFFs, returned as `#band=1` URIs.
    fn write_many_geotiffs(dir: &TempDir, n: usize) -> Vec<String> {
        (0..n)
            .map(|i| format!("{}#band=1", write_uint8_geotiff(dir, &format!("f{i}.tif"))))
            .collect()
    }

    /// Load every URI as a 2 × 3 UInt8 band in one call.
    async fn load_uris(
        loader: &GdalLoader,
        uris: &[String],
    ) -> Result<Vec<RasterLoadResult>, ArrowError> {
        let view = ViewEntries::identity_for_shape(&[2, 3]);
        let reqs: Vec<RasterLoadRequest> = uris
            .iter()
            .map(|uri| RasterLoadRequest {
                uri,
                dim_names: &["y", "x"],
                source_shape: &[2, 3],
                view: &view,
                data_type: BandDataType::UInt8,
            })
            .collect();
        let refs: Vec<&RasterLoadRequest> = reqs.iter().collect();
        loader.load(&refs).await
    }

    #[test]
    fn with_concurrency_clamps_to_at_least_one() {
        assert_eq!(
            GdalLoader::new().concurrency(),
            DEFAULT_RASTER_IO_CONCURRENCY
        );
        assert_eq!(GdalLoader::new().with_concurrency(0).concurrency(), 1);
        assert_eq!(GdalLoader::new().with_concurrency(3).concurrency(), 3);
        assert_eq!(
            GdalLoader::new().with_concurrency(3).budget().available(),
            3
        );
    }

    #[tokio::test]
    async fn gdal_loader_serves_a_batch_of_requests_in_request_order() {
        // RS_EnsureLoaded issues every OutDb band of a batch in one call:
        // results must come back one per request, in request order, and a
        // file that appears twice is read twice without disturbing the
        // others. Distinct shapes make any reordering observable.
        let tmp = TempDir::new().unwrap();
        let a = write_uint8_geotiff(&tmp, "a.tif"); // 2 × 3, pixels 0..6
        let b = write_pattern_geotiff(&tmp, "b.tif", 4, 2); // 2 × 4, pixels 0..8
        let c = write_two_band_geotiff(&tmp, "c.tif"); // 2 × 3, bands 10.. and 20..
        let a_uri = format!("{a}#band=1");
        let b_uri = format!("{b}#band=1");
        let c1_uri = format!("{c}#band=1");
        let c2_uri = format!("{c}#band=2");
        let view_a = ViewEntries::identity_for_shape(&[2, 3]);
        let view_b = ViewEntries::identity_for_shape(&[2, 4]);
        let req = |uri, shape, view| RasterLoadRequest {
            uri,
            dim_names: &["y", "x"],
            source_shape: shape,
            view,
            data_type: BandDataType::UInt8,
        };
        let req_a = req(&a_uri, &[2, 3], &view_a);
        let req_b = req(&b_uri, &[2, 4], &view_b);
        let req_c1 = req(&c1_uri, &[2, 3], &view_a);
        let req_c2 = req(&c2_uri, &[2, 3], &view_a);

        // Serial and fanned-out must agree, and both must preserve request
        // order, including two bands of one file split around other files.
        for concurrency in [1, DEFAULT_RASTER_IO_CONCURRENCY] {
            let loader = GdalLoader::new().with_concurrency(concurrency);
            let results = loader
                .load(&[&req_c2, &req_a, &req_b, &req_c1, &req_a])
                .await
                .unwrap();
            assert_eq!(results.len(), 5);
            assert_eq!(results[0].bytes.as_slice(), &[20u8, 21, 22, 23, 24, 25]);
            assert_eq!(results[1].bytes.as_slice(), &[0u8, 1, 2, 3, 4, 5]);
            assert_eq!(results[2].bytes.as_slice(), &[0u8, 1, 2, 3, 4, 5, 6, 7]);
            assert_eq!(results[3].bytes.as_slice(), &[10u8, 11, 12, 13, 14, 15]);
            assert_eq!(results[4].bytes.as_slice(), &[0u8, 1, 2, 3, 4, 5]);
            assert_eq!(results[2].source_shape, vec![2, 4]);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn gdal_loader_fan_out_preserves_order_across_many_files() {
        let tmp = TempDir::new().unwrap();
        // Distinct contents per file so a misplaced result is observable.
        let uris: Vec<String> = (0..48)
            .map(|i| {
                let path = write_pattern_geotiff(&tmp, &format!("p{i}.tif"), 3, 2 + i);
                format!("{path}#band=1")
            })
            .collect();
        let views: Vec<ViewEntries> = (0..48)
            .map(|i| ViewEntries::identity_for_shape(&[2 + i as i64, 3]))
            .collect();
        let shapes: Vec<[i64; 2]> = (0..48).map(|i| [2 + i as i64, 3]).collect();
        let reqs: Vec<RasterLoadRequest> = (0..48)
            .map(|i| RasterLoadRequest {
                uri: &uris[i],
                dim_names: &["y", "x"],
                source_shape: &shapes[i],
                view: &views[i],
                data_type: BandDataType::UInt8,
            })
            .collect();
        let refs: Vec<&RasterLoadRequest> = reqs.iter().collect();

        let loader = GdalLoader::new().with_concurrency(8);
        let results = loader.load(&refs).await.unwrap();
        for (i, result) in results.iter().enumerate() {
            let expected: Vec<u8> = (0..3 * (2 + i)).map(|p| (p % 251) as u8).collect();
            assert_eq!(result.bytes.as_slice(), expected.as_slice(), "request {i}");
        }
    }

    /// Eight concurrent calls on clones of one loader with a budget of two
    /// never have more than two files being read between them.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_loads_share_one_io_budget() {
        let tmp = TempDir::new().unwrap();
        let uris = Arc::new(write_many_geotiffs(&tmp, 16));
        let loader = GdalLoader::new().with_concurrency(2);

        let mut tasks = Vec::new();
        for _ in 0..8 {
            let loader = loader.clone();
            let uris = Arc::clone(&uris);
            tasks.push(tokio::spawn(async move {
                load_uris(&loader, &uris).await.unwrap().len()
            }));
        }
        for task in tasks {
            assert_eq!(task.await.unwrap(), 16);
        }

        let peak = loader.peak_in_flight();
        assert!((1..=2).contains(&peak), "peak in flight {peak}");
        assert_eq!(loader.budget().available(), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn gdal_loader_batch_fails_when_any_file_fails() {
        // One unreadable file among good ones fails the whole call with that
        // file's error, at any budget, and leaves the budget intact.
        let tmp = TempDir::new().unwrap();
        let mut uris = write_many_geotiffs(&tmp, 12);
        uris.insert(5, "/nonexistent/path/to/file.tif#band=1".to_string());
        for concurrency in [1, 4, DEFAULT_RASTER_IO_CONCURRENCY] {
            let loader = GdalLoader::new().with_concurrency(concurrency);
            let err = load_uris(&loader, &uris).await.unwrap_err();
            assert!(
                err.to_string().to_lowercase().contains("nonexistent"),
                "concurrency {concurrency}: {err}"
            );
            // Tasks still running when the call returned wind down and hand
            // their permits back.
            for _ in 0..200 {
                if loader.budget().available() == concurrency {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            assert_eq!(loader.budget().available(), concurrency);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropping_the_load_future_abandons_files_not_yet_started() {
        // With the whole budget taken, a call's files wait for a permit.
        // Dropping the call (a cancelled query) must not start any of them,
        // and must not leak or consume budget: the one task still waiting
        // takes the permit when it frees, sees the call is gone, and gives
        // it back without opening anything.
        let tmp = TempDir::new().unwrap();
        let uris = write_many_geotiffs(&tmp, 4);
        let loader = GdalLoader::new().with_concurrency(1);
        let held = loader.budget().try_acquire().unwrap();

        let timed_out = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            load_uris(&loader, &uris),
        )
        .await;
        assert!(timed_out.is_err(), "load should wait on the held budget");
        assert_eq!(loader.peak_in_flight(), 0, "no file should have started");

        drop(held);
        for _ in 0..200 {
            if loader.budget().available() == 1 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(loader.budget().available(), 1);
        assert_eq!(loader.budget().in_use(), 0);
        assert_eq!(loader.peak_in_flight(), 0, "no file should have started");
        // The loader is still usable after the abandoned call.
        assert_eq!(load_uris(&loader, &uris).await.unwrap().len(), 4);
    }

    /// Pixel reads and `RS_FromPath` opens drawing on one session budget
    /// never have more files in flight between them than the budget allows.
    /// At a budget of 1 this also shows that neither waits for a permit while
    /// it holds one, which would deadlock the two against each other.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn loader_reads_and_frompath_opens_share_one_budget() {
        use crate::rs_frompath::RsFromPath;
        use arrow_array::StringArray;
        use arrow_schema::DataType;
        use datafusion_common::config::ConfigOptions;
        use datafusion_expr::ColumnarValue;
        use sedona_common::option::SedonaOptions;
        use sedona_expr::scalar_udf::SedonaScalarKernel;
        use sedona_raster::raster_loader::{RasterLoaderConfig, RasterLoaderRegistry};
        use sedona_schema::datatypes::SedonaType;
        use std::sync::RwLock;

        let tmp = TempDir::new().unwrap();
        let uris = Arc::new(write_many_geotiffs(&tmp, 24));
        let paths: Vec<String> = uris
            .iter()
            .map(|uri| uri.trim_end_matches("#band=1").to_string())
            .collect();

        for limit in [1, 3] {
            // A session's wiring: one budget, handed to the loader and to
            // the config extension `RS_FromPath` reads it from.
            let budget = RasterIoBudget::default();
            let loader = GdalLoader::new().with_budget(budget.clone());
            let mut config = ConfigOptions::new();
            config.extensions.insert(SedonaOptions::default());
            RasterLoaderConfig::from_handle(Arc::new(RwLock::new(RasterLoaderRegistry::new())))
                .with_io_budget(budget.clone())
                .install(&mut config.extensions);
            config
                .set("sedona.raster.io_concurrency", &limit.to_string())
                .unwrap();
            let config = Arc::new(config);
            let kernel = Arc::new(RsFromPath::default());

            let mut tasks = Vec::new();
            for _ in 0..4 {
                let loader = loader.clone();
                let uris = Arc::clone(&uris);
                tasks.push(tokio::spawn(async move {
                    load_uris(&loader, &uris).await.unwrap().len()
                }));

                let kernel = Arc::clone(&kernel);
                let config = Arc::clone(&config);
                let input = ColumnarValue::Array(Arc::new(StringArray::from(paths.clone())));
                tasks.push(tokio::spawn(async move {
                    match kernel
                        .invoke_batch_from_args(
                            &[],
                            &[input],
                            &SedonaType::Arrow(DataType::Null),
                            0,
                            Some(&config),
                        )
                        .unwrap()
                    {
                        ColumnarValue::Array(rasters) => rasters.len(),
                        other => panic!("expected an array, got {other:?}"),
                    }
                }));
            }
            let done = tokio::time::timeout(
                std::time::Duration::from_secs(60),
                futures::future::join_all(tasks),
            )
            .await
            .expect("pixel reads and header opens deadlocked on one budget");
            for rows in done {
                assert_eq!(rows.unwrap(), 24);
            }

            assert_eq!(budget.limit(), limit);
            let peak = budget.peak_in_use();
            assert!((1..=limit).contains(&peak), "budget {limit}: peak {peak}");
            assert!(loader.peak_in_flight() <= limit);
            assert_eq!(budget.in_use(), 0);
            assert_eq!(budget.available(), limit);
        }
    }

    /// One task polls a load that is waiting for the budget, then evaluates
    /// `RS_FromPath`, which blocks that task's thread until it gets a permit
    /// (as when `SortPreservingMergeExec` polls several partitions, or
    /// `EnsureLoadedExec` evaluates hoisted `RS_FromPath` arguments). If the
    /// load waited as a future, the semaphore would hand the released permit
    /// to that future, parked inside the blocked task, and neither could
    /// ever run again.
    #[test]
    fn a_task_with_a_pending_load_can_evaluate_rs_frompath() {
        use crate::rs_frompath::RsFromPath;
        use arrow_array::StringArray;
        use arrow_schema::DataType;
        use datafusion_common::config::ConfigOptions;
        use datafusion_expr::ColumnarValue;
        use sedona_common::option::SedonaOptions;
        use sedona_expr::scalar_udf::SedonaScalarKernel;
        use sedona_raster::raster_loader::{RasterLoaderConfig, RasterLoaderRegistry};
        use sedona_schema::datatypes::SedonaType;
        use std::sync::RwLock;
        use std::time::Duration;

        let tmp = TempDir::new().unwrap();
        let uris = write_many_geotiffs(&tmp, 4);
        let paths: Vec<String> = uris
            .iter()
            .map(|uri| uri.trim_end_matches("#band=1").to_string())
            .collect();
        let budget = RasterIoBudget::default();
        let loader = GdalLoader::new().with_budget(budget.clone());
        let mut config = ConfigOptions::new();
        config.extensions.insert(SedonaOptions::default());
        RasterLoaderConfig::from_handle(Arc::new(RwLock::new(RasterLoaderRegistry::new())))
            .with_io_budget(budget.clone())
            .install(&mut config.extensions);
        config.set("sedona.raster.io_concurrency", "1").unwrap();
        assert_eq!(budget.limit(), 1);
        // Held elsewhere, so both the load and `RS_FromPath` have to wait.
        let held = budget.try_acquire().unwrap();

        // A timeout inside the runtime cannot fire while the task's thread
        // is blocked, so the test thread watches the clock, and a deadlocked
        // runtime is left behind on its own thread rather than dropped.
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .build()
                .unwrap();
            let rows = runtime.block_on(async move {
                tokio::spawn(async move {
                    let release = std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(50));
                        drop(held);
                    });
                    let input = ColumnarValue::Array(Arc::new(StringArray::from(paths)));
                    let (loaded, opened) = tokio::join!(load_uris(&loader, &uris), async {
                        RsFromPath::default().invoke_batch_from_args(
                            &[],
                            &[input],
                            &SedonaType::Arrow(DataType::Null),
                            0,
                            Some(&config),
                        )
                    });
                    release.join().unwrap();
                    let ColumnarValue::Array(opened) = opened.unwrap() else {
                        panic!("expected an array");
                    };
                    (loaded.unwrap().len(), opened.len())
                })
                .await
                .unwrap()
            });
            done_tx.send(rows).unwrap();
        });
        let rows = done_rx
            .recv_timeout(Duration::from_secs(60))
            .expect("a pending load and RS_FromPath in one task deadlocked");
        assert_eq!(rows, (4, 4));
        assert_eq!(budget.in_use(), 0);
        assert_eq!(budget.available(), 1);
    }
}
