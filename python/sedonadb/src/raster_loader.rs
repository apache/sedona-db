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

use arrow_buffer::Buffer;
use arrow_schema::ArrowError;
use async_trait::async_trait;
use bytes::Bytes;
use pyo3::{
    pyclass, pyfunction, pymethods,
    types::{PyAnyMethods, PyBytes, PyBytesMethods, PyDict, PyList, PyListMethods},
    Py, PyAny, Python,
};
use sedona_raster::{
    chunk::parse_codecs,
    chunk_codec::{ChunkCodec, ChunkLoadRequest, FetchedChunk},
    raster_loader::RasterLoadResult,
    view_entries::{ViewEntries, ViewEntry},
};
use sedona_schema::raster::BandDataType;

/// A chunk codec implemented in Python.
///
/// Wraps the callables of a Python `RasterLoader`:
/// - `name() -> str`: the codec name it decodes; bands whose `codecs` start
///   with that name decode through it
/// - `decode(request: PyRasterLoadRequest, data: bytes) -> PyRasterLoadResult`:
///   called once per band with the band's chunk bytes, already fetched
///   through the session's object stores
#[derive(Debug)]
pub struct PyRasterLoader {
    /// The codec name, read once at construction.
    name: String,
    /// Python callable that decodes one band's chunk. Shared, so an async
    /// worker can hand it to the blocking pool without taking the GIL.
    py_decode: Arc<Py<PyAny>>,
}

impl PyRasterLoader {
    pub fn new(name: String, py_decode: Py<PyAny>) -> Self {
        Self {
            name,
            py_decode: Arc::new(py_decode),
        }
    }
}

#[async_trait]
impl ChunkCodec for PyRasterLoader {
    fn name(&self) -> &str {
        &self.name
    }

    /// Calls the Python `decode` on the blocking pool. The chunk, and the
    /// share of the session's buffer budget it holds, is released once
    /// Python returns.
    async fn decode(
        &self,
        req: &ChunkLoadRequest<'_>,
        chunk: FetchedChunk,
    ) -> Result<RasterLoadResult, ArrowError> {
        let codec_name = parse_codecs(req.codecs)?
            .into_iter()
            .next()
            .map(|codec| codec.name)
            .unwrap_or_default();
        let request = PyRasterLoadRequest {
            uri: req.chunk.uri.map(str::to_string),
            offset: req.chunk.offset,
            size: req.chunk.size,
            inline: req.chunk.inline.map(<[u8]>::to_vec),
            codecs: req.codecs.to_string(),
            codec_name,
            dim_names: req.dim_names.iter().map(|s| s.to_string()).collect(),
            source_shape: req.source_shape.to_vec(),
            view: req
                .view
                .as_slice()
                .iter()
                .map(|v| PyViewEntry::from(*v))
                .collect(),
            data_type: PyBandDataType(req.data_type),
        };

        let py_decode = Arc::clone(&self.py_decode);

        // Spawn a blocking task to hold the GIL and call Python
        let result = tokio::task::spawn_blocking(move || {
            Python::attach(|py| -> Result<PyRasterLoadResultData, ArrowError> {
                fn py_err(e: impl std::fmt::Display) -> ArrowError {
                    ArrowError::InvalidArgumentError(format!("Python raster loader error: {e}"))
                }

                let data = PyBytes::new(py, chunk.bytes());
                let result = py_decode.call1(py, (request, data)).map_err(py_err)?;
                drop(chunk);
                let item = result.bind(py);

                // The buffer protocol did not join Python's Limited API
                // until 3.11. Convert through the built-in bytes type so
                // this extension can use abi3 while retaining Python 3.10
                // support. `Bytes` takes ownership of the resulting Vec,
                // so this performs one copy at the Python/Rust boundary.
                let bytes_obj = item.getattr("bytes").map_err(py_err)?;
                let py_bytes = py
                    .get_type::<PyBytes>()
                    .call1((bytes_obj,))
                    .map_err(py_err)?;
                let bytes = Bytes::from(
                    py_bytes
                        .cast::<PyBytes>()
                        .map_err(py_err)?
                        .as_bytes()
                        .to_vec(),
                );

                let source_shape: Vec<i64> = item
                    .getattr("source_shape")
                    .map_err(py_err)?
                    .extract()
                    .map_err(py_err)?;
                let view_attr = item.getattr("view").map_err(py_err)?;
                let view_list: &pyo3::Bound<'_, PyList> = view_attr.cast().map_err(py_err)?;

                let mut view = Vec::new();
                for v in view_list.iter() {
                    let field = |name: &str| -> Result<i64, ArrowError> {
                        v.getattr(name).map_err(py_err)?.extract().map_err(py_err)
                    };
                    view.push(ViewEntry {
                        source_axis: field("source_axis")?,
                        start: field("start")?,
                        step: field("step")?,
                        steps: field("steps")?,
                    });
                }

                Ok(PyRasterLoadResultData {
                    bytes,
                    source_shape,
                    view,
                })
            })
        })
        .await
        .map_err(|e| ArrowError::ExternalError(Box::new(e)))??;

        Ok(RasterLoadResult {
            bytes: Buffer::from(result.bytes),
            source_shape: result.source_shape,
            view: ViewEntries::new(result.view),
        })
    }
}

/// Intermediate result data extracted from Python.
struct PyRasterLoadResultData {
    bytes: Bytes,
    source_shape: Vec<i64>,
    view: Vec<ViewEntry>,
}

/// Python-visible raster load request
#[pyclass]
pub struct PyRasterLoadRequest {
    /// The band's `chunk.uri`: the object to read, or `None` when the
    /// chunk's bytes are inline.
    #[pyo3(get)]
    pub uri: Option<String>,
    /// Start of the chunk's byte range in `uri`, or `None` for the whole
    /// object.
    #[pyo3(get)]
    pub offset: Option<i64>,
    /// Length of the chunk's byte range in `uri`.
    #[pyo3(get)]
    pub size: Option<i64>,
    /// The chunk's encoded bytes when the band holds them inline.
    #[pyo3(get)]
    pub inline: Option<Vec<u8>>,
    /// The band's codecs as stored: a JSON list, the first of which is this
    /// loader's.
    #[pyo3(get)]
    pub codecs: String,
    /// The name of the band's first codec: the one the loader registered.
    #[pyo3(get)]
    pub codec_name: String,
    #[pyo3(get)]
    pub dim_names: Vec<String>,
    #[pyo3(get)]
    pub source_shape: Vec<i64>,
    #[pyo3(get)]
    pub view: Vec<PyViewEntry>,
    #[pyo3(get)]
    pub data_type: PyBandDataType,
}

#[pymethods]
impl PyRasterLoadRequest {
    /// The first codec's configuration, as a `dict`: empty when the codec is
    /// a bare name or has none.
    #[getter]
    fn codec_configuration<'py>(&self, py: Python<'py>) -> pyo3::PyResult<pyo3::Bound<'py, PyAny>> {
        let codecs = py.import("json")?.call_method1("loads", (&self.codecs,))?;
        let codec = codecs.get_item(0)?;
        if codec.is_instance_of::<PyDict>() {
            let configuration = codec.call_method1("get", ("configuration",))?;
            if !configuration.is_none() {
                return Ok(configuration);
            }
        }
        Ok(PyDict::new(py).into_any())
    }

    fn __repr__(&self) -> String {
        format!(
            "PyRasterLoadRequest(uri={:?}, codecs={:?}, source_shape={:?})",
            self.uri, self.codecs, self.source_shape
        )
    }
}

/// Python-visible view entry
// Clone only: from_py_object clones the entry, which clippy flags as
// clone_on_copy if the type is also Copy.
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct PyViewEntry {
    #[pyo3(get)]
    pub source_axis: i64,
    #[pyo3(get)]
    pub start: i64,
    #[pyo3(get)]
    pub step: i64,
    #[pyo3(get)]
    pub steps: i64,
}

#[pymethods]
impl PyViewEntry {
    #[new]
    fn new(source_axis: i64, start: i64, step: i64, steps: i64) -> Self {
        Self {
            source_axis,
            start,
            step,
            steps,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "PyViewEntry(source_axis={}, start={}, step={}, steps={})",
            self.source_axis, self.start, self.step, self.steps
        )
    }
}

impl From<ViewEntry> for PyViewEntry {
    fn from(v: ViewEntry) -> Self {
        Self {
            source_axis: v.source_axis,
            start: v.start,
            step: v.step,
            steps: v.steps,
        }
    }
}

impl From<PyViewEntry> for ViewEntry {
    fn from(v: PyViewEntry) -> Self {
        Self {
            source_axis: v.source_axis,
            start: v.start,
            step: v.step,
            steps: v.steps,
        }
    }
}

/// Python-visible band data type wrapper
#[pyclass]
#[derive(Clone, Copy)]
pub struct PyBandDataType(pub BandDataType);

#[pymethods]
impl PyBandDataType {
    #[getter]
    fn name(&self) -> &str {
        match self.0 {
            BandDataType::Int8 => "int8",
            BandDataType::UInt8 => "uint8",
            BandDataType::Int16 => "int16",
            BandDataType::UInt16 => "uint16",
            BandDataType::Int32 => "int32",
            BandDataType::UInt32 => "uint32",
            BandDataType::Int64 => "int64",
            BandDataType::UInt64 => "uint64",
            BandDataType::Float32 => "float32",
            BandDataType::Float64 => "float64",
        }
    }

    #[getter]
    fn byte_size(&self) -> usize {
        self.0.byte_size()
    }

    fn __repr__(&self) -> String {
        format!("PyBandDataType({})", self.name())
    }
}

/// Python-visible raster load result
#[pyclass]
pub struct PyRasterLoadResult {
    #[pyo3(get, set)]
    pub bytes: Vec<u8>,
    #[pyo3(get, set)]
    pub source_shape: Vec<i64>,
    #[pyo3(get, set)]
    pub view: Vec<PyViewEntry>,
}

#[pymethods]
impl PyRasterLoadResult {
    #[new]
    fn new(bytes: Vec<u8>, source_shape: Vec<i64>, view: Vec<PyViewEntry>) -> Self {
        Self {
            bytes,
            source_shape,
            view,
        }
    }

    /// Create an unresolved result (full source, view left as-is)
    #[staticmethod]
    fn unresolved(bytes: Vec<u8>, request: &PyRasterLoadRequest) -> Self {
        Self {
            bytes,
            source_shape: request.source_shape.clone(),
            view: request.view.clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "PyRasterLoadResult(bytes_len={}, source_shape={:?})",
            self.bytes.len(),
            self.source_shape
        )
    }
}

/// Create a chunk codec from a Python loader: `name` is the codec name it
/// decodes and `py_decode` decodes one band's fetched chunk.
#[pyfunction]
pub fn py_raster_loader(name: String, py_decode: Py<PyAny>) -> PyRasterLoaderWrapper {
    PyRasterLoaderWrapper {
        inner: Arc::new(PyRasterLoader::new(name, py_decode)),
    }
}

/// Wrapper to expose PyRasterLoader to Python for registration
#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct PyRasterLoaderWrapper {
    pub inner: Arc<PyRasterLoader>,
}

#[pymethods]
impl PyRasterLoaderWrapper {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn __repr__(&self) -> String {
        format!("PyRasterLoaderWrapper(name={})", self.inner.name())
    }
}
