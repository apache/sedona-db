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

//! PyO3 shim around `sedona-raster-zarr`. Exposes:
//! - `PyZarrChunkReader`: a single-use `__arrow_c_stream__` wrapper consumed by
//!   the Python-side `ZarrFormatSpec`.
//!
//! Bands read from Zarr decode through `sedonadb`'s built-in `sedona.zarr`
//! codec, so this package registers no loader of its own.

use std::sync::{Mutex, OnceLock};

use arrow_array::ffi::FFI_ArrowSchema;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use sedona_raster_zarr::{object_store_for_uri, open_storage_from_uri, ZarrChunkReader};
use tokio::runtime::{Builder, Runtime};

/// Process-wide tokio runtime backing the sync Python FFI bridge.
///
/// `ZarrChunkReader::try_new` is async, but the Python entry points are
/// sync by contract, so we `block_on` here. One shared runtime serves every
/// open in the package; `next()` on a reader is pure CPU and never touches
/// it. Multi-thread so that the workers, not the blocked caller, drive I/O.
///
/// Like any tokio runtime held in a Python process, the workers do not
/// survive `fork()`: a forked child that inherits an initialized runtime
/// must not use this module. Spawn-start multiprocessing is unaffected.
fn shared_runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("sedonadb-zarr-io")
            .enable_all()
            .build()
            .expect("build sedonadb-zarr tokio runtime")
    })
}

/// Single-use `__arrow_c_stream__` wrapper around `ZarrChunkReader`.
#[pyclass]
pub struct PyZarrChunkReader {
    inner: Mutex<Option<ZarrChunkReader>>,
}

#[pymethods]
impl PyZarrChunkReader {
    #[new]
    #[pyo3(signature = (uri, arrays=None, batch_size=8192, tile=false))]
    fn new(
        uri: &str,
        arrays: Option<Vec<String>>,
        batch_size: usize,
        tile: bool,
    ) -> PyResult<Self> {
        let store = object_store_for_uri(uri).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let storage =
            open_storage_from_uri(uri, store).map_err(|e| PyValueError::new_err(e.to_string()))?;
        // The crate's async-native loader exposes `try_new` as an
        // `async fn`; the Python FFI is a sync constructor by contract,
        // so we bridge by blocking on the shared package runtime.
        // `next()` on the returned reader is pure CPU and stays synchronous.
        let arrays_ref = arrays.as_deref();
        let reader = shared_runtime()
            .block_on(ZarrChunkReader::try_new(
                storage, uri, arrays_ref, batch_size, tile,
            ))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Mutex::new(Some(reader)),
        })
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        #[allow(unused_variables)] requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let reader = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("PyZarrChunkReader mutex poisoned"))?
            .take()
            .ok_or_else(|| {
                PyRuntimeError::new_err(
                    "PyZarrChunkReader has already been consumed; \
                     a RecordBatchReader can only be exported once.",
                )
            })?;
        let ffi_stream = FFI_ArrowArrayStream::new(Box::new(reader));
        PyCapsule::new_with_value(py, ffi_stream, c"arrow_array_stream")
    }
}

/// The schema every Zarr reader produces, as an Arrow schema capsule,
/// so planning a scan does not open the group.
#[pyfunction]
fn zarr_schema(py: Python<'_>) -> PyResult<Bound<'_, PyCapsule>> {
    let schema =
        ZarrChunkReader::output_schema().map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let ffi = FFI_ArrowSchema::try_from(schema.as_ref())
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    PyCapsule::new_with_value(py, ffi, c"arrow_schema")
}

#[pymodule(gil_used = false)]
fn _lib(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyZarrChunkReader>()?;
    m.add_function(wrap_pyfunction!(zarr_schema, m)?)?;
    Ok(())
}
