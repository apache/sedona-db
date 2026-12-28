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
use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
};

use arrow_schema::DataType;
use datafusion::{dataframe::DataFrame, datasource::provider_as_source};
use datafusion_expr::LogicalPlanBuilder;
use datafusion_expr::ScalarUDFImpl;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use sedona::context::{SedonaContext, SedonaDataFrame};
use sedona::context_builder::SedonaContextBuilder;
use sedona::raster_table::with_raster_columns;
use sedona_common::{FfiOptions, SedonaOptions};
use sedona_datasource::format::ExternalFormatFactory;
use sedona_extension::runtime::RuntimeHandle;

use crate::{
    dataframe::{import_param_values, InternalDataFrame},
    datasource::PyExternalFormat,
    error::PySedonaError,
    import_from::{import_sedona_ffi_catalog_list, import_table_provider_from_any},
    raster_loader::PyRasterLoaderWrapper,
    runtime::wait_for_future,
    udf::{PyAggregateUdf, PyScalarUdf, PySedonaAggregateUdf, PySedonaScalarUdf},
};

#[pyclass]
pub struct InternalContext {
    pub inner: SedonaContext,
    pub runtime: Arc<RuntimeHandle>,
}

/// Convert a Python options dict to a string map for the reader/object-store
/// layer, dropping `None` values (so callers can pass `None` to mean "unset").
fn stringify_options(
    py: Python<'_>,
    options: HashMap<String, Py<PyAny>>,
) -> HashMap<String, String> {
    options
        .into_iter()
        .filter_map(|(k, v)| {
            if v.is_none(py) {
                None
            } else if let Ok(value) = v.extract::<bool>(py) {
                Some((k, value.to_string()))
            } else {
                v.bind(py)
                    .str()
                    .and_then(|s| s.extract())
                    .map(|s: String| (k, s))
                    .ok()
            }
        })
        .collect()
}

/// The process-wide Tokio runtime shared by every [`InternalContext`].
///
/// One multi-threaded runtime backs all contexts so the worker and
/// blocking-thread pools are bounded per process rather than per session.
/// Building a runtime per `connect()` meant opening N sessions spawned N
/// runtimes' worth of threads; under a free-threaded interpreter (no GIL to
/// serialize the Python-touching workers) those piled up across short-lived
/// sessions and exhausted the OS per-process thread limit. A single shared
/// runtime keeps full `num_cpus` parallelism for queries while making a new
/// session cost no additional threads. It lives for the process, so it is
/// never torn down on an interpreter thread.
fn shared_runtime() -> Result<Arc<RuntimeHandle>, PySedonaError> {
    static SHARED: OnceLock<Arc<RuntimeHandle>> = OnceLock::new();
    if let Some(runtime) = SHARED.get() {
        return Ok(runtime.clone());
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| PySedonaError::SedonaPython(format!("Failed to build shared runtime: {e}")))?;
    // On the rare initialization race, the losing thread's freshly built handle
    // is dropped here (draining on a janitor thread, never the caller's), and
    // the winner's runtime is returned.
    let handle = Arc::new(RuntimeHandle::new(runtime));
    Ok(SHARED.get_or_init(|| handle).clone())
}

#[pymethods]
impl InternalContext {
    #[new]
    #[pyo3(signature = (options=HashMap::new()))]
    fn new(py: Python, options: HashMap<String, String>) -> Result<Self, PySedonaError> {
        let runtime = shared_runtime()?;

        let builder = SedonaContextBuilder::from_options(&options)
            .map_err(|e| PySedonaError::SedonaPython(e.to_string()))?;

        let inner = wait_for_future(py, &runtime, builder.build())??;

        Ok(Self { inner, runtime })
    }

    pub fn view<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> Result<InternalDataFrame, PySedonaError> {
        let df = wait_for_future(py, &self.runtime, self.inner.ctx.table(name))??;
        Ok(InternalDataFrame::new(df, self.runtime.clone()))
    }

    pub fn create_data_frame<'py>(
        &self,
        py: Python<'py>,
        obj: &Bound<PyAny>,
        requested_schema: Option<&Bound<PyAny>>,
    ) -> Result<InternalDataFrame, PySedonaError> {
        let use_async_execution = self
            .inner
            .ctx
            .state()
            .config_options()
            .extensions
            .get::<SedonaOptions>()
            .map(|options| options.ffi.use_async)
            .unwrap_or_else(|| FfiOptions::default().use_async);
        let (provider, table_reference) = import_table_provider_from_any(
            py,
            obj,
            requested_schema,
            use_async_execution,
            self.runtime.clone(),
        )?;
        let provider = with_raster_columns(provider)?;
        let df = if let Some(table_reference) = table_reference {
            let plan =
                LogicalPlanBuilder::scan(table_reference, provider_as_source(provider), None)?
                    .build()?;
            DataFrame::new(self.inner.ctx.state(), plan)
        } else {
            self.inner.ctx.read_table(provider)?
        };
        Ok(InternalDataFrame::new(df, self.runtime.clone()))
    }

    pub fn read_parquet<'py>(
        &self,
        py: Python<'py>,
        table_paths: Vec<String>,
        options: HashMap<String, Py<PyAny>>,
        geometry_columns: Option<String>,
        validate: bool,
        partitioning: Option<Vec<String>>,
    ) -> Result<InternalDataFrame, PySedonaError> {
        // Convert Python options to strings, filtering out None values
        let rust_options = stringify_options(py, options);

        let mut geo_options =
            sedona_geoparquet::provider::GeoParquetReadOptions::from_table_options(rust_options)
                .map_err(|e| PySedonaError::SedonaPython(format!("Invalid table options: {e}")))?;
        if let Some(geometry_columns) = geometry_columns {
            geo_options = geo_options
                .with_geometry_columns_json(&geometry_columns)
                .map_err(|e| {
                    PySedonaError::SedonaPython(format!("Invalid geometry_columns JSON: {e}"))
                })?;
        }
        geo_options = geo_options.with_validate(validate);
        if let Some(partitioning) = partitioning {
            geo_options = geo_options.with_table_partition_cols(
                partitioning
                    .iter()
                    .map(|name| (name.clone(), DataType::Utf8View))
                    .collect(),
            );
        }

        let df = wait_for_future(
            py,
            &self.runtime,
            self.inner.read_parquet(table_paths, geo_options),
        )??;
        Ok(InternalDataFrame::new(df, self.runtime.clone()))
    }

    pub fn read_external_format<'py>(
        &self,
        py: Python<'py>,
        format_spec: Bound<PyAny>,
        table_paths: Vec<String>,
        check_extension: bool,
        partitioning: Option<Vec<String>>,
    ) -> Result<InternalDataFrame, PySedonaError> {
        let spec = format_spec
            .call_method0("__sedonadb_external_format__")?
            .extract::<PyExternalFormat>()?;
        let df = wait_for_future(
            py,
            &self.runtime,
            self.inner.read_external_format(
                Arc::new(spec),
                table_paths,
                None,
                check_extension,
                partitioning.map(|cols| {
                    cols.iter()
                        .map(|name| (name.clone(), DataType::Utf8View))
                        .collect()
                }),
            ),
        )??;

        Ok(InternalDataFrame::new(df, self.runtime.clone()))
    }

    pub fn read<'py>(
        &self,
        py: Python<'py>,
        table_paths: Vec<String>,
        options: HashMap<String, Py<PyAny>>,
        format: Option<&str>,
        check_extension: bool,
        partitioning: Option<Vec<String>>,
    ) -> Result<InternalDataFrame, PySedonaError> {
        let rust_options = stringify_options(py, options);
        let format = format
            .map(|format| format.trim_start_matches('.').to_lowercase())
            .map(|format| {
                self.inner
                    .ctx
                    .state()
                    .get_file_format_factory(&format)
                    .ok_or_else(|| {
                        PySedonaError::SedonaPython(format!(
                            "No format registered for extension '{format}'"
                        ))
                    })
            })
            .transpose()?;
        let df = wait_for_future(
            py,
            &self.runtime,
            self.inner.read_with_partitioning(
                table_paths,
                &rust_options,
                format,
                check_extension,
                partitioning.map(|cols| {
                    cols.into_iter()
                        .map(|name| (name, DataType::Utf8View))
                        .collect()
                }),
            ),
        )??;
        Ok(InternalDataFrame::new(df, self.runtime.clone()))
    }

    pub fn read_csv<'py>(
        &self,
        py: Python<'py>,
        table_paths: Vec<String>,
        options: HashMap<String, Py<PyAny>>,
        has_header: bool,
        delimiter: &str,
    ) -> Result<InternalDataFrame, PySedonaError> {
        let rust_options = stringify_options(py, options);
        let df = wait_for_future(
            py,
            &self.runtime,
            self.inner
                .read_csv(table_paths, &rust_options, has_header, delimiter),
        )??;
        Ok(InternalDataFrame::new(df, self.runtime.clone()))
    }

    pub fn read_json<'py>(
        &self,
        py: Python<'py>,
        table_paths: Vec<String>,
        options: HashMap<String, Py<PyAny>>,
    ) -> Result<InternalDataFrame, PySedonaError> {
        let rust_options = stringify_options(py, options);
        let df = wait_for_future(
            py,
            &self.runtime,
            self.inner.read_json(table_paths, &rust_options),
        )??;
        Ok(InternalDataFrame::new(df, self.runtime.clone()))
    }

    #[pyo3(signature = (query, params_positional_py=None, params_named_py=None))]
    pub fn sql<'py>(
        &self,
        py: Python<'py>,
        query: &str,
        params_positional_py: Option<Bound<'py, PyList>>,
        params_named_py: Option<Bound<'py, PyDict>>,
    ) -> Result<InternalDataFrame, PySedonaError> {
        let param_values = match (params_positional_py, params_named_py) {
            (Some(positional), Some(named)) => Some(import_param_values(positional, named)?),
            (Some(positional), None) => Some(import_param_values(positional, PyDict::new(py))?),
            (None, Some(named)) => Some(import_param_values(PyList::empty(py), named)?),
            (None, None) => None,
        };

        let df = wait_for_future(py, &self.runtime, async {
            let df = self.inner.sql(query).await?;
            match param_values {
                Some(param_values) => df.with_sedona_param_values(param_values).await,
                None => Ok(df),
            }
        })??;
        Ok(InternalDataFrame::new(df, self.runtime.clone()))
    }

    pub fn drop_view(&self, table_ref: &str) -> Result<(), PySedonaError> {
        self.inner.ctx.deregister_table(table_ref)?;
        Ok(())
    }

    pub fn scalar_udf<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> Result<Bound<'py, PyAny>, PySedonaError> {
        let name_lower = name.to_lowercase();
        let inner = if let Some(sedona_scalar_udf) = self.inner.scalar_udf(&name_lower)? {
            Some(ScalarUdfLookup::Sedona(sedona_scalar_udf))
        } else {
            self.inner
                .ctx
                .state()
                .scalar_functions()
                .get(&name_lower)
                .cloned()
                .map(ScalarUdfLookup::DataFusion)
        };

        if let Some(ScalarUdfLookup::Sedona(sedona_scalar_udf)) = inner {
            let config_options = self.inner.ctx.state().config_options().clone();
            Ok(Bound::new(
                py,
                PySedonaScalarUdf {
                    inner: sedona_scalar_udf,
                    config_options,
                },
            )?
            .into_any())
        } else if let Some(ScalarUdfLookup::DataFusion(scalar_udf)) = inner {
            Ok(Bound::new(py, PyScalarUdf { inner: scalar_udf })?.into_any())
        } else {
            Err(PySedonaError::SedonaPython(format!(
                "Scalar UDF with name {name} was not found"
            )))
        }
    }

    pub fn aggregate_udf<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> Result<Bound<'py, PyAny>, PySedonaError> {
        let name_lower = name.to_lowercase();
        let aggregate_udf = self
            .inner
            .ctx
            .state()
            .aggregate_functions()
            .get(&name_lower)
            .cloned();

        if let Some(aggregate_udf) = aggregate_udf {
            Ok(Bound::new(
                py,
                PyAggregateUdf {
                    inner: aggregate_udf,
                },
            )?
            .into_any())
        } else {
            Err(PySedonaError::SedonaPython(format!(
                "Aggregate UDF with name {name} was not found"
            )))
        }
    }

    pub fn list_scalar_udfs(&self) -> Result<Vec<String>, PySedonaError> {
        Ok(self.inner.scalar_udf_names()?)
    }

    pub fn list_aggregate_udfs(&self) -> Result<Vec<String>, PySedonaError> {
        Ok(self
            .inner
            .ctx
            .state()
            .aggregate_functions()
            .keys()
            .cloned()
            .collect())
    }

    pub fn register_component(&self, component: Bound<PyAny>) -> Result<(), PySedonaError> {
        if component.hasattr("__sedonadb_internal_udf__")? {
            let py_scalar_udf = component
                .getattr("__sedonadb_internal_udf__")?
                .call0()?
                .extract::<PySedonaScalarUdf>()?;
            self.inner
                .register_sedona_scalar_udf(py_scalar_udf.inner.clone())?;
            return Ok(());
        } else if component.hasattr("__sedonadb_internal_aggregate_udf__")? {
            let py_agg_udf = component
                .getattr("__sedonadb_internal_aggregate_udf__")?
                .call0()?
                .extract::<PySedonaAggregateUdf>()?;
            self.inner
                .register_sedona_aggregate_udf(py_agg_udf.inner.clone())?;
            return Ok(());
        } else if component.hasattr("__sedonadb_external_format__")? {
            let spec = component
                .call_method0("__sedonadb_external_format__")?
                .extract::<PyExternalFormat>()?;
            let state_ref = self.inner.ctx.state_ref();
            let mut writable = state_ref.write();
            writable
                .register_file_format(Arc::new(ExternalFormatFactory::new(Arc::new(spec))), true)?;
            return Ok(());
        } else if component.hasattr("__sedonadb_raster_loader__")? {
            let wrapper = component
                .call_method0("__sedonadb_raster_loader__")?
                .extract::<PyRasterLoaderWrapper>()?;
            self.inner.register_chunk_codec(wrapper.inner);
            return Ok(());
        } else if component.hasattr("__sedonadb_catalog_list__")? {
            let foreign = Arc::new(import_sedona_ffi_catalog_list(
                &component,
                self.runtime.clone(),
            )?);
            self.inner.register_catalog_list(foreign);
            return Ok(());
        } else if component.hasattr("__sedonadb_scalar_udf_v2__")?
            || component.hasattr("__sedonadb_scalar_udf__")?
        {
            // One function's overload kernels, each a natively-compiled kernel
            // capsule (see import_sedona_ffi_scalar_kernel) all sharing this
            // function's SQL name. `sedona_native_scalar_udf` imports each
            // capsule, checks the declared names agree, and groups them into
            // one overloaded UDF. Its kernels are then appended as overloads to
            // any existing UDF of that name (or a new UDF is created when none
            // exists yet). Because kernels resolve newest-first, an appended
            // kernel whose signature matches an existing overload wins for that
            // signature — a per-signature ("kernel-level") override — while the
            // function's other overloads stay reachable. This lets a plugin add
            // an overload to an existing function (e.g. an st_intersects
            // overload for a new type) without discarding its other signatures.
            // V2 declarations are preserved and validated when appending kernels.
            let protocol = if component.hasattr("__sedonadb_scalar_udf_v2__")? {
                "__sedonadb_scalar_udf_v2__"
            } else {
                "__sedonadb_scalar_udf__"
            };
            let capsules = component
                .call_method0(protocol)?
                .extract::<Vec<Bound<PyAny>>>()?;
            let py_udf = crate::udf::sedona_native_scalar_udf(capsules, None, None)?;
            if protocol == "__sedonadb_scalar_udf_v2__" {
                self.inner.append_sedona_scalar_udf(py_udf.inner)?;
            } else {
                self.inner.append_sedona_scalar_kernels(
                    py_udf.inner.name(),
                    py_udf.inner.kernels().to_vec(),
                )?;
            }
            return Ok(());
        } else if let Ok(py_raster_loader) = component.extract::<PyRasterLoaderWrapper>() {
            self.inner.register_chunk_codec(py_raster_loader.inner);
            return Ok(());
        }

        // A better error is raised in Python before this point
        Err(PySedonaError::SedonaPython(
            "Unsupported object".to_string(),
        ))
    }
}

enum ScalarUdfLookup {
    Sedona(sedona_expr::scalar_udf::SedonaScalarUDF),
    DataFusion(Arc<datafusion_expr::ScalarUDF>),
}
