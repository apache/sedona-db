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
    collections::HashSet,
    ffi::{c_int, c_void, CString},
    fmt::Debug,
    ptr::null_mut,
    sync::{Arc, OnceLock},
    time::Duration,
};

use arrow_array::{
    ffi::{from_ffi, FFI_ArrowArray},
    make_array, Array,
};
use arrow_schema::{ffi::FFI_ArrowSchema, DataType, Field, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion_catalog::{Session, TableProvider};
use datafusion_common::{
    exec_err, metadata::FieldMetadata, plan_err, Result, ScalarValue, Statistics, TableReference,
};
use datafusion_execution::FunctionRegistry;
use datafusion_expr::{Expr, HigherOrderUDF, ScalarUDF, TableProviderFilterPushDown, TableType};
use datafusion_physical_plan::ExecutionPlan;
use sedona_common::{sedona_internal_datafusion_err, sedona_internal_err};
use serde::{Deserialize, Serialize};

use crate::expr::{ExportedExprView, ImportedExprView, PlaceholderRegistry};
use crate::extension::{
    SedonaCError, SedonaCExecutionPlan, SedonaCExecutionPlanArgs, SedonaCExprView,
    SedonaCTableProvider,
};
use crate::runtime::RuntimeHandle;
use crate::set_ffi_error;
use crate::utils::{
    cstr_from_ptr_or_empty, get_table_provider_string_property, PropertyValue, ERRNO_OK,
};
use crate::{
    execution_plan::{ExportedExecutionPlan, ImportedSedonaCExec},
    utils::parse_ffi_array_to_bytes,
};

/// A TableProvider wrapper that can be exported across FFI.
///
/// This wraps an inner TableProvider and exposes it via the SedonaCTableProvider
/// FFI interface.
pub struct ExportedTableProvider {
    inner: Arc<dyn TableProvider>,
    session: Arc<dyn Session>,
    table_reference: Option<TableReference>,
    /// We hold Arc<RuntimeHandle> instead of just Handle to keep the runtime
    /// alive as long as this provider exists.
    runtime: Arc<RuntimeHandle>,
}

impl Debug for ExportedTableProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportedTableProvider")
            .field("inner", &self.inner)
            .finish()
    }
}

impl ExportedTableProvider {
    /// Create a new ExportedTableProvider from a TableProvider.
    ///
    /// The session is used during scan operations and must support physical planning
    /// if the inner TableProvider requires it (e.g., for Views).
    ///
    /// Takes an `Arc<RuntimeHandle>` to ensure the runtime stays alive for the
    /// lifetime of the provider, preventing "Worker thread terminated" errors.
    pub fn new(
        inner: Arc<dyn TableProvider>,
        session: Arc<dyn Session>,
        runtime: Arc<RuntimeHandle>,
    ) -> Self {
        Self {
            inner,
            session,
            table_reference: None,
            runtime,
        }
    }

    /// Set the table reference to use for logical scans of this provider.
    ///
    /// The reference is propagated across the extension boundary and can be
    /// used by consumers instead of DataFusion's default `?table?` name.
    pub fn with_table_reference(mut self, table_reference: impl Into<TableReference>) -> Self {
        self.table_reference = Some(table_reference.into());
        self
    }

    fn scan(
        &self,
        projection: Option<Vec<usize>>,
        filters: Vec<Expr>,
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let inner = self.inner.clone();
        let session = self.session.clone();
        let runtime = self.runtime.clone();

        std::thread::spawn(move || {
            let projection_ref = projection.as_ref();
            runtime
                .handle()
                .block_on(inner.scan(session.as_ref(), projection_ref, &filters, limit))
        })
        .join()
        .map_err(|e| sedona_internal_datafusion_err!("Scan thread panicked {e:?}"))?
    }

    fn get_property(&self, property: &str) -> Result<String> {
        match property {
            "table_type" => {
                let table_type = self.inner.table_type();
                let type_str = match table_type {
                    TableType::Base => "Base",
                    TableType::View => "View",
                    TableType::Temporary => "Temporary",
                };
                Ok(type_str.to_string())
            }
            "table_reference" => match &self.table_reference {
                Some(table_reference) => serialize_table_reference(table_reference),
                None => Ok(String::new()),
            },
            _ => exec_err!("Unknown property: {}", property),
        }
    }

    /// Describe only the requested literal, without materializing its value.
    fn column_default(&self, column: &str) -> Result<(Field, Option<&ScalarValue>)> {
        match self.inner.get_column_default(column) {
            Some(Expr::Literal(value, metadata)) => {
                let mut field = Field::new(column, value.data_type(), true);
                if let Some(metadata) = metadata {
                    field.set_metadata(metadata.to_hashmap());
                }
                Ok((field, Some(value)))
            }
            Some(_) => datafusion_common::not_impl_err!(
                "FFI column default for '{column}' must be a literal"
            ),
            None => Ok((Field::new(column, DataType::Null, true), None)),
        }
    }

    fn supports_filters_pushdown(&self, filters: &[Expr]) -> Result<String> {
        let filter_refs: Vec<&Expr> = filters.iter().collect();
        let pushdown_results = self.inner.supports_filters_pushdown(&filter_refs)?;
        let result_strs: Vec<&str> = pushdown_results
            .iter()
            .map(|p| match p {
                TableProviderFilterPushDown::Unsupported => "Unsupported",
                TableProviderFilterPushDown::Inexact => "Inexact",
                TableProviderFilterPushDown::Exact => "Exact",
            })
            .collect();
        serde_json::to_string(&result_strs).map_err(|e| {
            sedona_internal_datafusion_err!("Failed to serialize pushdown results: {}", e)
        })
    }
}

impl From<ExportedTableProvider> for SedonaCTableProvider {
    fn from(value: ExportedTableProvider) -> Self {
        let boxed = Box::new(value);
        Self {
            get_schema: Some(c_table_provider_get_schema),
            get_property_schema: Some(c_table_provider_get_property_schema),
            get_property: Some(c_table_provider_get_property),
            scan: Some(c_table_provider_scan),
            insert: None,
            update: None,
            delete_rows: None,
            reserved: null_mut(),
            release: Some(c_table_provider_release),
            private_data: Box::into_raw(boxed) as *mut c_void,
        }
    }
}

unsafe extern "C" fn c_table_provider_get_schema(
    self_: *const SedonaCTableProvider,
    out: *mut FFI_ArrowSchema,
    err: *mut SedonaCError,
) -> c_int {
    debug_assert!(!self_.is_null(), "self pointer is null");
    debug_assert!(!out.is_null(), "out pointer is null");
    let self_ref = &*self_;
    debug_assert!(!self_ref.private_data.is_null(), "private_data is null");
    let provider = &*(self_ref.private_data as *const ExportedTableProvider);

    let schema = provider.inner.schema();
    match FFI_ArrowSchema::try_from(schema.as_ref()) {
        Ok(ffi_schema) => {
            std::ptr::write(out, ffi_schema);
            ERRNO_OK
        }
        Err(e) => {
            set_ffi_error!(err, "Failed to convert schema to FFI: {}", e);
            libc::EINVAL
        }
    }
}

unsafe extern "C" fn c_table_provider_get_property_schema(
    self_: *const SedonaCTableProvider,
    property: *const std::ffi::c_char,
    out: *mut FFI_ArrowSchema,
    err: *mut SedonaCError,
) -> c_int {
    let property_name = cstr_from_ptr_or_empty(property);
    if let Some(column) = property_name.strip_prefix("get_column_default:") {
        let provider = &*((*self_).private_data as *const ExportedTableProvider);
        let result = provider
            .column_default(column)
            .and_then(|(field, _)| Ok(FFI_ArrowSchema::try_from(&field)?));
        return match result {
            Ok(schema) => {
                std::ptr::write(out, schema);
                ERRNO_OK
            }
            Err(error) => {
                set_ffi_error!(err, "{}", error);
                libc::EINVAL
            }
        };
    }
    if !matches!(
        property_name.as_ref(),
        "table_type" | "table_reference" | "supports_filters_pushdown"
    ) {
        set_ffi_error!(err, "Unknown property: {}", property_name);
        return libc::ENOTSUP;
    }
    debug_assert!(!out.is_null(), "out pointer is null");
    // All properties are returned as Utf8 strings
    use arrow_schema::{DataType, Field};
    let field = Field::new("value", DataType::Utf8, false);
    match FFI_ArrowSchema::try_from(&field) {
        Ok(ffi_schema) => {
            std::ptr::write(out, ffi_schema);
            ERRNO_OK
        }
        Err(e) => {
            set_ffi_error!(err, "Failed to convert field to FFI schema: {}", e);
            libc::EINVAL
        }
    }
}

unsafe extern "C" fn c_table_provider_get_property(
    self_: *const SedonaCTableProvider,
    property: *const std::ffi::c_char,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut FFI_ArrowArray,
    err: *mut SedonaCError,
) -> c_int {
    let property_name = cstr_from_ptr_or_empty(property);
    if let Some(column) = property_name.strip_prefix("get_column_default:") {
        let provider = &*((*self_).private_data as *const ExportedTableProvider);
        let result = provider
            .column_default(column)
            .and_then(|(_, value)| match value {
                Some(value) => value.to_array(),
                None => Ok(arrow_array::new_empty_array(&DataType::Null)),
            });
        return match result {
            Ok(default) => {
                std::ptr::write(out, FFI_ArrowArray::new(&default.to_data()));
                ERRNO_OK
            }
            Err(error) => {
                set_ffi_error!(err, "{}", error);
                libc::EINVAL
            }
        };
    }
    if !matches!(
        property_name.as_ref(),
        "table_type" | "table_reference" | "supports_filters_pushdown"
    ) {
        set_ffi_error!(err, "Unknown property: {}", property_name);
        return libc::ENOTSUP;
    }
    debug_assert!(!self_.is_null(), "self pointer is null");
    debug_assert!(!out.is_null(), "out pointer is null");
    let self_ref = &*self_;
    debug_assert!(!self_ref.private_data.is_null(), "private_data is null");
    let provider = &*(self_ref.private_data as *const ExportedTableProvider);
    let property_str = cstr_from_ptr_or_empty(property);

    // Handle property requests that require expression arguments
    let result = if property_str == "supports_filters_pushdown" {
        // Extract filters from expression views, tracking which ones can be deserialized
        if args.is_null() {
            provider.supports_filters_pushdown(&[])
        } else {
            let args_ref = &*args;
            if args_ref.exprs.is_null() || args_ref.num_exprs == 0 {
                provider.supports_filters_pushdown(&[])
            } else {
                let expr_ptrs = std::slice::from_raw_parts(args_ref.exprs, args_ref.num_exprs);
                let registry = SessionRefRegistry::new(provider.session.as_ref());

                // Try to deserialize each filter; track successes, failures, and whether
                // any function remains unresolved in the producer session.
                let mut deserialized: Vec<Option<(Expr, bool)>> =
                    Vec::with_capacity(args_ref.num_exprs);
                for &expr_ptr in expr_ptrs {
                    if expr_ptr.is_null() {
                        deserialized.push(None);
                        continue;
                    }
                    let expr_view = match ImportedExprView::try_new(&*expr_ptr) {
                        Ok(v) => v,
                        Err(_) => {
                            // Can't even create the view - mark as unsupported
                            deserialized.push(None);
                            continue;
                        }
                    };

                    match expr_view.to_expr(Some(&registry)) {
                        Ok(expr) => {
                            let unresolved =
                                PlaceholderRegistry::expr_contains_any_placeholder(&expr)
                                    .unwrap_or(true);
                            deserialized.push(Some((expr, unresolved)));
                        }
                        Err(_) => deserialized.push(None),
                    }
                }

                // Collect only the successfully deserialized filters
                let valid_filters: Vec<&Expr> = deserialized
                    .iter()
                    .filter_map(|opt| opt.as_ref().map(|(expr, _)| expr))
                    .collect();

                // Get pushdown results for valid filters from the inner provider
                let inner_results = provider
                    .inner
                    .supports_filters_pushdown(&valid_filters)
                    .unwrap_or_else(|_| {
                        vec![TableProviderFilterPushDown::Unsupported; valid_filters.len()]
                    });

                // Merge results: use inner results for valid filters, Unsupported for failed ones
                let mut inner_iter = inner_results.into_iter();
                let final_results: Vec<&str> = deserialized
                    .iter()
                    .map(|opt| match opt {
                        Some((_, unresolved)) => match inner_iter.next() {
                            // An unresolved function cannot be executed by the producer.
                            // Preserve Inexact so implementations may still use the
                            // expression for pruning, but do not allow Exact to remove the
                            // consumer-side filter.
                            Some(TableProviderFilterPushDown::Exact) if *unresolved => {
                                "Unsupported"
                            }
                            Some(TableProviderFilterPushDown::Exact) => "Exact",
                            Some(TableProviderFilterPushDown::Inexact) => "Inexact",
                            _ => "Unsupported",
                        },
                        None => "Unsupported",
                    })
                    .collect();

                serde_json::to_string(&final_results).map_err(|e| {
                    sedona_internal_datafusion_err!("Failed to serialize pushdown results: {}", e)
                })
            }
        }
    } else {
        provider.get_property(&property_str)
    };

    match result {
        Ok(value) => {
            let ffi_array = PropertyValue::String(value).into_ffi_array();
            std::ptr::write(out, ffi_array);
            ERRNO_OK
        }
        Err(e) => {
            set_ffi_error!(err, "{}", e);
            libc::EINVAL
        }
    }
}

unsafe extern "C" fn c_table_provider_scan(
    self_: *const SedonaCTableProvider,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut SedonaCExecutionPlan,
    err: *mut SedonaCError,
) -> c_int {
    debug_assert!(!self_.is_null(), "self pointer is null");
    debug_assert!(!args.is_null(), "args pointer is null");
    debug_assert!(!out.is_null(), "out pointer is null");
    let self_ref = &*self_;
    let args_ref = &*args;
    debug_assert!(!self_ref.private_data.is_null(), "private_data is null");
    let provider = &*(self_ref.private_data as *const ExportedTableProvider);

    // Parse scan args
    let args_slice = if args_ref.args.is_null() || args_ref.args_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(args_ref.args, args_ref.args_len)
    };

    let scan_args: ScanArgs = if args_slice.is_empty() {
        ScanArgs {
            projection: None,
            limit: None,
        }
    } else {
        match serde_json::from_slice(args_slice) {
            Ok(a) => a,
            Err(e) => {
                set_ffi_error!(err, "Failed to parse scan args: {}", e);
                return libc::EINVAL;
            }
        }
    };

    // Extract filters from expression views
    let registry = SessionRefRegistry::new(provider.session.as_ref());
    let filters: Vec<Expr> = if args_ref.exprs.is_null() || args_ref.num_exprs == 0 {
        Vec::new()
    } else {
        let expr_ptrs = std::slice::from_raw_parts(args_ref.exprs, args_ref.num_exprs);
        let mut filters = Vec::with_capacity(args_ref.num_exprs);
        for &expr_ptr in expr_ptrs {
            if expr_ptr.is_null() {
                continue;
            }
            let expr_view = match ImportedExprView::try_new(&*expr_ptr) {
                Ok(v) => v,
                Err(e) => {
                    set_ffi_error!(err, "Failed to import expression view: {}", e);
                    return libc::EINVAL;
                }
            };

            match expr_view.to_expr(Some(&registry)) {
                Ok(expr) => filters.push(expr),
                Err(e) => {
                    set_ffi_error!(err, "Failed to deserialize filter expression: {}", e);
                    return libc::EINVAL;
                }
            }
        }
        filters
    };

    match provider.scan(scan_args.projection, filters, scan_args.limit) {
        Ok(plan) => {
            let task_ctx = provider.session.task_ctx();
            let exported = ExportedExecutionPlan::new(plan, task_ctx, provider.runtime.clone());
            let ffi_plan: SedonaCExecutionPlan = exported.into();
            std::ptr::write(out, ffi_plan);
            ERRNO_OK
        }
        Err(e) => {
            set_ffi_error!(err, "{}", e);
            libc::EINVAL
        }
    }
}

unsafe extern "C" fn c_table_provider_release(self_: *mut SedonaCTableProvider) {
    debug_assert!(!self_.is_null(), "self pointer is null");
    let self_ref = &mut *self_;
    if !self_ref.private_data.is_null() {
        let _ = Box::from_raw(self_ref.private_data as *mut ExportedTableProvider);
        self_ref.private_data = null_mut();
    }
    self_ref.release = None;
}

/// A TableProvider that wraps an imported SedonaCTableProvider.
///
/// This allows table providers from across an FFI boundary to be used
/// within DataFusion.
pub struct ImportedTableProvider {
    inner: SedonaCTableProvider,
    schema: SchemaRef,
    // Each slot is initialized on first lookup. DataFusion requires a borrowed
    // Expr, so fetched defaults must live as long as the imported provider.
    column_defaults: Vec<OnceLock<Option<Expr>>>,
    table_type: TableType,
    table_reference: Option<TableReference>,
    /// Stored as Arc so it can be cloned for each scan execution.
    cancel_checker: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    /// Interval for periodic cancellation checking during stream consumption.
    check_interval: Option<Duration>,
    use_async_execution: bool,
}

impl Debug for ImportedTableProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImportedTableProvider").finish()
    }
}

impl ImportedTableProvider {
    /// Create a new ImportedTableProvider from a SedonaCTableProvider.
    pub fn try_new(inner: SedonaCTableProvider) -> Result<Self> {
        // Refuse to import a structure without a valid release callback
        if inner.release.is_none() {
            return sedona_internal_err!("SedonaCTableProvider does not have a release callback");
        }

        // Get schema via Arrow C Data Interface
        let Some(get_schema) = inner.get_schema else {
            return sedona_internal_err!("SedonaCTableProvider does not have get_schema");
        };

        let mut ffi_schema = FFI_ArrowSchema::empty();
        let mut err = SedonaCError::default();
        let code = unsafe { get_schema(&inner, &mut ffi_schema, &mut err) };
        if code != ERRNO_OK {
            return sedona_internal_err!("Failed to get schema: {}", err);
        }
        let schema = Arc::new(Schema::try_from(&ffi_schema)?);

        // Get table type via get_property
        let table_type = Self::get_table_type(&inner)?;
        let table_reference = Self::get_table_reference(&inner)?;
        let column_defaults = schema.fields().iter().map(|_| OnceLock::new()).collect();

        Ok(Self {
            inner,
            schema,
            column_defaults,
            table_type,
            table_reference,
            cancel_checker: None,
            check_interval: None,
            use_async_execution: false,
        })
    }

    /// Return the table reference supplied by the exporting provider, if any.
    pub fn table_reference(&self) -> Option<&TableReference> {
        self.table_reference.as_ref()
    }

    /// Set a cancellation checker for this table provider.
    ///
    /// The checker is called periodically (controlled by `with_check_interval`)
    /// before batches are read when scanning.
    /// If it returns `true`, the stream yields a cancellation error.
    pub fn with_cancel_checker<F>(mut self, cancel_checker: F) -> Self
    where
        F: Fn() -> bool + Send + Sync + 'static,
    {
        self.cancel_checker = Some(Arc::new(cancel_checker));
        self
    }

    /// Set the interval for periodic cancellation checking.
    ///
    /// When set, the cancel checker will only be called when this interval
    /// has elapsed since the last check, reducing overhead for fast streams.
    /// If not set, the checker is called before every batch.
    pub fn with_check_interval(mut self, interval: Duration) -> Self {
        self.check_interval = Some(interval);
        self
    }

    /// Select async-device-stream execution for plans returned by this provider.
    ///
    /// The synchronous Arrow C stream path remains the default.
    pub fn with_async_execution(mut self, use_async: bool) -> Self {
        self.use_async_execution = use_async;
        self
    }

    fn get_table_type(provider: &SedonaCTableProvider) -> Result<TableType> {
        let type_str = match get_table_provider_string_property(provider, "table_type") {
            Ok(s) => s,
            Err(_) => return Ok(TableType::Base), // Default to Base if property fetch fails
        };

        match type_str.as_str() {
            "Base" => Ok(TableType::Base),
            "View" => Ok(TableType::View),
            "Temporary" => Ok(TableType::Temporary),
            _ => Ok(TableType::Base), // Default to Base for unknown types
        }
    }

    fn fetch_column_default(provider: &SedonaCTableProvider, column: &str) -> Result<Option<Expr>> {
        let (Some(get_schema), Some(get_property)) =
            (provider.get_property_schema, provider.get_property)
        else {
            return Ok(None);
        };
        // Include the column in the property name so both callbacks can resolve
        // its literal type and metadata without inspecting any other defaults.
        let property = CString::new(format!("get_column_default:{column}"))
            .map_err(|e| sedona_internal_datafusion_err!("Invalid column name: {e}"))?;
        let mut schema = FFI_ArrowSchema::empty();
        let mut error = SedonaCError::default();
        let code = unsafe { get_schema(provider, property.as_ptr(), &mut schema, &mut error) };
        // Older producers do not expose defaults.
        if code == libc::ENOTSUP {
            return Ok(None);
        }
        if code != ERRNO_OK {
            return exec_err!("Failed to get column default schema for '{column}': {error}");
        }
        let field = Field::try_from(&schema)?;
        let mut array = FFI_ArrowArray::empty();
        let mut args = SedonaCExecutionPlanArgs::default();
        let code = unsafe {
            get_property(
                provider,
                property.as_ptr(),
                &mut args,
                &mut array,
                &mut error,
            )
        };
        if code != ERRNO_OK {
            return exec_err!("Failed to get column default for '{column}': {error}");
        }
        let value = make_array(unsafe { from_ffi(array, &schema)? });
        match value.len() {
            0 => Ok(None),
            1 => {
                let metadata = (!field.metadata().is_empty()).then(|| FieldMetadata::from(&field));
                Ok(Some(Expr::Literal(
                    ScalarValue::try_from_array(&value, 0)?,
                    metadata,
                )))
            }
            _ => exec_err!("Expected get_column_default to return zero or one value"),
        }
    }

    fn get_table_reference(provider: &SedonaCTableProvider) -> Result<Option<TableReference>> {
        let serialized = get_table_provider_string_property(provider, "table_reference")?;
        if serialized.is_empty() {
            Ok(None)
        } else {
            deserialize_table_reference(&serialized).map(Some)
        }
    }
}

fn serialize_table_reference(table_reference: &TableReference) -> Result<String> {
    let parts: Vec<&str> = match table_reference {
        TableReference::Bare { table } => vec![table],
        TableReference::Partial { schema, table } => vec![schema, table],
        TableReference::Full {
            catalog,
            schema,
            table,
        } => vec![catalog, schema, table],
    };

    serde_json::to_string(&parts)
        .map_err(|e| datafusion_common::DataFusionError::External(Box::new(e)))
}

fn deserialize_table_reference(serialized: &str) -> Result<TableReference> {
    let parts: Vec<String> = serde_json::from_str(serialized)
        .map_err(|e| datafusion_common::DataFusionError::External(Box::new(e)))?;

    match parts.as_slice() {
        [table] => Ok(TableReference::bare(table.clone())),
        [schema, table] => Ok(TableReference::partial(schema.clone(), table.clone())),
        [catalog, schema, table] => Ok(TableReference::full(
            catalog.clone(),
            schema.clone(),
            table.clone(),
        )),
        _ => plan_err!("Invalid serialized table reference: expected 1 to 3 parts"),
    }
}

#[async_trait]
impl TableProvider for ImportedTableProvider {
    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        let index = self.schema.index_of(column).ok()?;
        self.column_defaults[index]
            .get_or_init(|| {
                // TableProvider cannot report lookup errors. Unsupported or
                // unavailable defaults are exposed as absent, as with older
                // producers that do not implement this property.
                Self::fetch_column_default(&self.inner, column)
                    .ok()
                    .flatten()
            })
            .as_ref()
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        self.table_type
    }

    fn statistics(&self) -> Option<Statistics> {
        None
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        let Some(get_property) = self.inner.get_property else {
            // Default to Unsupported if get_property is not available
            return Ok(vec![
                TableProviderFilterPushDown::Unsupported;
                filters.len()
            ]);
        };

        // Create FFI expression views for filters
        let filter_views: Vec<ExportedExprView> =
            filters.iter().map(|&e| ExportedExprView::new(e)).collect();
        let ffi_filter_views: Vec<SedonaCExprView> =
            filter_views.iter().map(|v| v.as_ffi_view()).collect();
        let ffi_filter_ptrs: Vec<*const SedonaCExprView> =
            ffi_filter_views.iter().map(|v| v as *const _).collect();

        let mut ffi_args = SedonaCExecutionPlanArgs {
            args: std::ptr::null(),
            args_len: 0,
            exec_plans: std::ptr::null(),
            num_exec_plans: 0,
            exprs: if ffi_filter_ptrs.is_empty() {
                std::ptr::null()
            } else {
                ffi_filter_ptrs.as_ptr()
            },
            num_exprs: ffi_filter_ptrs.len(),
            reserved: null_mut(),
        };

        let property_cstr = std::ffi::CString::new("supports_filters_pushdown")
            .map_err(|e| sedona_internal_datafusion_err!("Invalid property name: {}", e))?;

        let mut ffi_array = FFI_ArrowArray::empty();
        let mut err = SedonaCError::default();

        let code = unsafe {
            get_property(
                &self.inner,
                property_cstr.as_ptr(),
                &mut ffi_args,
                &mut ffi_array,
                &mut err,
            )
        };

        if code != ERRNO_OK {
            // If get_property fails, default to Unsupported
            return Ok(vec![
                TableProviderFilterPushDown::Unsupported;
                filters.len()
            ]);
        }

        // Parse the result as a JSON array of strings
        let bytes = parse_ffi_array_to_bytes(ffi_array, &DataType::Utf8)?;
        let value = String::from_utf8(bytes).map_err(|e| {
            sedona_internal_datafusion_err!("Invalid UTF-8 in property value: {}", e)
        })?;
        let pushdown_strs: Vec<String> = serde_json::from_str(&value).map_err(|e| {
            sedona_internal_datafusion_err!("Failed to parse pushdown results: {}", e)
        })?;

        // Check the number of results
        if pushdown_strs.len() != filters.len() {
            return sedona_internal_err!(
                "Expected {} results for supports_filters_pushdown property but got {}",
                filters.len(),
                pushdown_strs.len()
            );
        }

        let results = pushdown_strs
            .iter()
            .map(|s| match s.as_str() {
                "Exact" => TableProviderFilterPushDown::Exact,
                "Inexact" => TableProviderFilterPushDown::Inexact,
                _ => TableProviderFilterPushDown::Unsupported,
            })
            .collect();

        Ok(results)
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let Some(scan) = self.inner.scan else {
            return sedona_internal_err!("SedonaCTableProvider does not have scan");
        };

        let args = ScanArgs {
            projection: projection.cloned(),
            limit,
        };
        let args_bytes = serde_json::to_vec(&args)
            .map_err(|e| sedona_internal_datafusion_err!("Failed to serialize scan args: {}", e))?;

        // Create FFI expression views for filters
        let filter_views: Vec<ExportedExprView> =
            filters.iter().map(ExportedExprView::new).collect();
        let ffi_filter_views: Vec<SedonaCExprView> =
            filter_views.iter().map(|v| v.as_ffi_view()).collect();
        let ffi_filter_ptrs: Vec<*const SedonaCExprView> =
            ffi_filter_views.iter().map(|v| v as *const _).collect();

        let mut ffi_args = SedonaCExecutionPlanArgs {
            args: args_bytes.as_ptr(),
            args_len: args_bytes.len(),
            exec_plans: std::ptr::null(),
            num_exec_plans: 0,
            exprs: if ffi_filter_ptrs.is_empty() {
                std::ptr::null()
            } else {
                ffi_filter_ptrs.as_ptr()
            },
            num_exprs: ffi_filter_ptrs.len(),
            reserved: null_mut(),
        };

        let mut ffi_plan = SedonaCExecutionPlan::default();
        let mut err = SedonaCError::default();

        let code = unsafe { scan(&self.inner, &mut ffi_args, &mut ffi_plan, &mut err) };

        if code != ERRNO_OK {
            return exec_err!("Failed to scan table: {}", err);
        }

        let mut exec = ImportedSedonaCExec::try_new(ffi_plan)?;

        exec = exec.with_async_execution(self.use_async_execution);

        // Pipe through the cancel checker and interval if configured
        if let Some(ref checker) = self.cancel_checker {
            let checker = checker.clone();
            exec = exec.with_cancel_checker(move || checker());
        }
        if let Some(interval) = self.check_interval {
            exec = exec.with_check_interval(interval);
        }

        Ok(Arc::new(exec))
    }
}

/// Arguments for a scan operation, serialized as JSON across FFI.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ScanArgs {
    /// Column indices to project, or None for all columns.
    pub projection: Option<Vec<usize>>,
    /// Maximum number of rows to return, or None for unlimited.
    pub limit: Option<usize>,
}

/// [FunctionRegistry] implemented on a dyn [Session]
///
/// Many functions pass a reference to the dyn [Session]. This implementation allows
/// those functions to deserialize a protobuf expression across the FFI boundary.
struct SessionRefRegistry<'a> {
    session: &'a dyn Session,
}

impl<'a> SessionRefRegistry<'a> {
    pub fn new(session: &'a dyn Session) -> Self {
        SessionRefRegistry { session }
    }
}

impl<'a> FunctionRegistry for SessionRefRegistry<'a> {
    fn udfs(&self) -> HashSet<String> {
        self.session.scalar_functions().keys().cloned().collect()
    }

    fn higher_order_function_names(&self) -> HashSet<String> {
        self.session
            .higher_order_functions()
            .keys()
            .cloned()
            .collect()
    }

    fn udafs(&self) -> HashSet<String> {
        self.session.aggregate_functions().keys().cloned().collect()
    }

    fn udwfs(&self) -> HashSet<String> {
        self.session.window_functions().keys().cloned().collect()
    }

    fn udf(&self, name: &str) -> Result<Arc<ScalarUDF>> {
        if let Some(func) = self.session.scalar_functions().get(name) {
            Ok(Arc::clone(func))
        } else {
            plan_err!("Can't find scalar function '{name}' in session")
        }
    }

    fn higher_order_function(&self, name: &str) -> Result<Arc<HigherOrderUDF>> {
        if let Some(func) = self.session.higher_order_functions().get(name) {
            Ok(Arc::clone(func))
        } else {
            plan_err!("Can't find higher-order function '{name}' in session")
        }
    }

    fn udaf(&self, name: &str) -> Result<Arc<datafusion_expr::AggregateUDF>> {
        if let Some(func) = self.session.aggregate_functions().get(name) {
            Ok(Arc::clone(func))
        } else {
            plan_err!("Can't find aggregate function '{name}' in session")
        }
    }

    fn udwf(&self, name: &str) -> Result<Arc<datafusion_expr::WindowUDF>> {
        if let Some(func) = self.session.window_functions().get(name) {
            Ok(Arc::clone(func))
        } else {
            plan_err!("Can't find window function '{name}' in session")
        }
    }

    fn expr_planners(&self) -> Vec<Arc<dyn datafusion_expr::planner::ExprPlanner>> {
        vec![]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use arrow_array::{Float64Array, Int32Array, Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::prelude::SessionContext;
    use datafusion_catalog::Session;
    use datafusion_common::assert_batches_eq;
    use datafusion_expr::Expr;
    use datafusion_physical_plan::ExecutionPlan;

    /// Create a SessionContext with a test table containing 5 numeric columns and multiple batches.
    async fn create_test_context() -> Result<SessionContext> {
        let ctx = SessionContext::new();

        // Create schema with 5 numeric columns
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value_a", DataType::Int64, false),
            Field::new("value_b", DataType::Float64, false),
            Field::new("value_c", DataType::Int32, false),
            Field::new("value_d", DataType::Int64, false),
        ]));

        // Create 5 batches with different data
        let mut batches = Vec::new();
        for batch_num in 0..5 {
            let offset = batch_num * 10;
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![
                        offset + 1,
                        offset + 2,
                        offset + 3,
                        offset + 4,
                        offset + 5,
                    ])),
                    Arc::new(Int64Array::from(vec![
                        (offset + 1) as i64 * 100,
                        (offset + 2) as i64 * 100,
                        (offset + 3) as i64 * 100,
                        (offset + 4) as i64 * 100,
                        (offset + 5) as i64 * 100,
                    ])),
                    Arc::new(Float64Array::from(vec![
                        (offset + 1) as f64 * 1.5,
                        (offset + 2) as f64 * 1.5,
                        (offset + 3) as f64 * 1.5,
                        (offset + 4) as f64 * 1.5,
                        (offset + 5) as f64 * 1.5,
                    ])),
                    Arc::new(Int32Array::from(vec![
                        (offset + 1) * 2,
                        (offset + 2) * 2,
                        (offset + 3) * 2,
                        (offset + 4) * 2,
                        (offset + 5) * 2,
                    ])),
                    Arc::new(Int64Array::from(vec![
                        (offset + 1) as i64 * 1000,
                        (offset + 2) as i64 * 1000,
                        (offset + 3) as i64 * 1000,
                        (offset + 4) as i64 * 1000,
                        (offset + 5) as i64 * 1000,
                    ])),
                ],
            )?;
            batches.push(batch);
        }

        // Use a MemTable with all batches
        let provider = datafusion::datasource::MemTable::try_new(schema, vec![batches])?;
        ctx.register_table("test_data", Arc::new(provider))?;

        Ok(ctx)
    }

    /// Helper to test FFI table provider roundtrip with a SQL query.
    ///
    /// This handles the common pattern of:
    /// 1. Creating a test context with test_data table
    /// 2. Exporting the table provider through FFI
    /// 3. Importing it and registering in a new context
    /// 4. Running the SQL query and asserting results
    fn test_roundtrip_query(sql: &str, expected: &[&str]) -> Result<()> {
        test_roundtrip_query_with_mode(sql, expected, false)
    }

    fn test_roundtrip_query_with_mode(
        sql: &str,
        expected: &[&str],
        use_async_execution: bool,
    ) -> Result<()> {
        let runtime = test_runtime();
        runtime.block_on(async {
            let ctx = create_test_context().await?;

            // Get the table provider from the context
            let table = ctx.table_provider("test_data").await?;

            // Export the table provider
            let session = Arc::new(ctx.state());
            let exported = ExportedTableProvider::new(table, session, runtime.clone());
            let ffi_provider: SedonaCTableProvider = exported.into();

            // Import the table provider
            let imported = ImportedTableProvider::try_new(ffi_provider)?
                .with_async_execution(use_async_execution);

            // Create a new context and register the imported table
            let ctx2 = SessionContext::new();
            ctx2.register_table("imported_data", Arc::new(imported))?;

            // Query and verify
            let result = ctx2.sql(sql).await?.collect().await?;
            assert_batches_eq!(expected, &result);
            Ok(())
        })
    }

    #[test]
    fn test_roundtrip_simple_select() {
        test_roundtrip_query(
            "SELECT id, value_a FROM imported_data ORDER BY id LIMIT 5",
            &[
                "+----+---------+",
                "| id | value_a |",
                "+----+---------+",
                "| 1  | 100     |",
                "| 2  | 200     |",
                "| 3  | 300     |",
                "| 4  | 400     |",
                "| 5  | 500     |",
                "+----+---------+",
            ],
        )
        .unwrap();
    }

    #[test]
    fn test_roundtrip_simple_select_async() {
        test_roundtrip_query_with_mode(
            "SELECT id, value_a FROM imported_data ORDER BY id LIMIT 5",
            &[
                "+----+---------+",
                "| id | value_a |",
                "+----+---------+",
                "| 1  | 100     |",
                "| 2  | 200     |",
                "| 3  | 300     |",
                "| 4  | 400     |",
                "| 5  | 500     |",
                "+----+---------+",
            ],
            true,
        )
        .unwrap();
    }

    #[test]
    fn test_literal_column_defaults_roundtrip() {
        let runtime = test_runtime();
        let ctx = SessionContext::new();
        let values = [
            ("integer", ScalarValue::Int64(Some(7))),
            ("text", ScalarValue::Utf8(Some("a'b\n雪".into()))),
            ("boolean", ScalarValue::Boolean(Some(true))),
            ("decimal", ScalarValue::Decimal128(Some(1234), 10, 2)),
            ("date", ScalarValue::Date32(Some(123))),
            ("binary", ScalarValue::Binary(Some(vec![0, 255]))),
            ("null", ScalarValue::Int64(None)),
            ("untyped_null", ScalarValue::Null),
            ("quoted: column '雪'", ScalarValue::Int64(Some(42))),
        ];
        let mut defaults: HashMap<_, _> = values
            .iter()
            .map(|(name, value)| (name.to_string(), Expr::Literal(value.clone(), None)))
            .collect();
        if let Expr::Literal(_, metadata) = defaults.get_mut("binary").unwrap() {
            *metadata = Some(FieldMetadata::from(HashMap::from([(
                "ARROW:extension:name".into(),
                "example.binary".into(),
            )])));
        }
        let mut fields: Vec<_> = values
            .iter()
            .map(|(name, value)| Field::new(*name, value.data_type(), true))
            .collect();
        fields.push(Field::new("no_default", DataType::Int64, true));
        let table =
            datafusion::datasource::MemTable::try_new(Arc::new(Schema::new(fields)), vec![vec![]])
                .unwrap()
                .with_column_defaults(defaults.clone());
        let exported =
            ExportedTableProvider::new(Arc::new(table), Arc::new(ctx.state()), runtime.clone());
        let imported = ImportedTableProvider::try_new(exported.into()).unwrap();
        for (name, expected) in defaults {
            assert_eq!(imported.get_column_default(&name), Some(&expected));
        }
        assert_eq!(imported.get_column_default("no_default"), None);
        assert_eq!(imported.get_column_default("unknown"), None);
    }

    #[test]
    fn test_literal_column_defaults_are_lazy_and_single_column() {
        static CALLS: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

        unsafe extern "C" fn counting_schema(
            provider: *const SedonaCTableProvider,
            property: *const std::ffi::c_char,
            out: *mut FFI_ArrowSchema,
            err: *mut SedonaCError,
        ) -> c_int {
            let name = cstr_from_ptr_or_empty(property);
            if name.starts_with("get_column_default") {
                CALLS.lock().unwrap().push(format!("schema:{name}"));
            }
            c_table_provider_get_property_schema(provider, property, out, err)
        }

        unsafe extern "C" fn counting_property(
            provider: *const SedonaCTableProvider,
            property: *const std::ffi::c_char,
            args: *mut SedonaCExecutionPlanArgs,
            out: *mut FFI_ArrowArray,
            err: *mut SedonaCError,
        ) -> c_int {
            let name = cstr_from_ptr_or_empty(property);
            if name.starts_with("get_column_default") {
                CALLS.lock().unwrap().push(format!("value:{name}"));
            }
            c_table_provider_get_property(provider, property, args, out, err)
        }

        let runtime = test_runtime();
        let ctx = SessionContext::new();
        let schema = Arc::new(Schema::new(vec![
            Field::new("first", DataType::Int64, true),
            Field::new("second", DataType::Int64, true),
            Field::new("missing", DataType::Int64, true),
        ]));
        let table = datafusion::datasource::MemTable::try_new(schema, vec![vec![]])
            .unwrap()
            .with_column_defaults(HashMap::from([
                ("first".into(), datafusion_expr::lit(7_i64)),
                ("second".into(), datafusion_expr::lit(8_i64)),
            ]));
        let exported = ExportedTableProvider::new(Arc::new(table), Arc::new(ctx.state()), runtime);
        let mut raw: SedonaCTableProvider = exported.into();
        raw.get_property_schema = Some(counting_schema);
        raw.get_property = Some(counting_property);
        let imported = ImportedTableProvider::try_new(raw).unwrap();
        assert!(CALLS.lock().unwrap().is_empty());
        assert_eq!(imported.get_column_default("unknown"), None);
        assert!(CALLS.lock().unwrap().is_empty());

        // Concurrent first lookups fetch only one column and initialize it once.
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    assert_eq!(
                        imported.get_column_default("second"),
                        Some(&datafusion_expr::lit(8_i64))
                    );
                });
            }
        });
        assert_eq!(
            *CALLS.lock().unwrap(),
            [
                "schema:get_column_default:second",
                "value:get_column_default:second",
            ]
        );
        let second = imported.get_column_default("second").unwrap();
        assert_eq!(
            imported.get_column_default("first"),
            Some(&datafusion_expr::lit(7_i64))
        );
        assert!(std::ptr::eq(
            second,
            imported.get_column_default("second").unwrap()
        ));
        for _ in 0..2 {
            assert_eq!(imported.get_column_default("missing"), None);
        }
        assert_eq!(
            *CALLS.lock().unwrap(),
            [
                "schema:get_column_default:second",
                "value:get_column_default:second",
                "schema:get_column_default:first",
                "value:get_column_default:first",
                "schema:get_column_default:missing",
                "value:get_column_default:missing",
            ]
        );
    }

    #[test]
    fn test_literal_column_defaults_insert_planning() {
        let runtime = test_runtime();
        runtime
            .block_on(async {
                let producer = SessionContext::new();
                producer
                    .sql(
                        "CREATE TABLE target (id BIGINT, attempt BIGINT DEFAULT 7, \
                 label VARCHAR DEFAULT 'a''b', n BIGINT DEFAULT NULL, missing BIGINT)",
                    )
                    .await?
                    .collect()
                    .await?;
                let target = producer.table_provider("target").await?;
                let exported =
                    ExportedTableProvider::new(target, Arc::new(producer.state()), runtime.clone());
                let imported = ImportedTableProvider::try_new(exported.into())?;
                let consumer = SessionContext::new();
                consumer.register_table("target", Arc::new(imported))?;
                // Inspect the input projection before insert_into is called. The
                // imported provider must match native planning even without an
                // FFI insert implementation.
                for ctx in [&producer, &consumer] {
                    let mut result = Vec::new();
                    for sql in [
                        "INSERT INTO target(id) SELECT 1",
                        "INSERT INTO target(id) SELECT 2",
                        "INSERT INTO target(id, attempt) SELECT 3, NULL",
                    ] {
                        let df = ctx.sql(sql).await?;
                        let datafusion_expr::LogicalPlan::Dml(dml) = df.logical_plan() else {
                            panic!("Expected an insert plan");
                        };
                        result.extend(
                            ctx.execute_logical_plan(dml.input.as_ref().clone())
                                .await?
                                .collect()
                                .await?,
                        );
                    }
                    assert_batches_eq!(
                        &[
                            "+----+---------+-------+---+---------+",
                            "| id | attempt | label | n | missing |",
                            "+----+---------+-------+---+---------+",
                            "| 1  | 7       | a'b   |   |         |",
                            "| 2  | 7       | a'b   |   |         |",
                            "| 3  |         | a'b   |   |         |",
                            "+----+---------+-------+---+---------+",
                        ],
                        &result
                    );
                }
                Ok::<(), datafusion_common::DataFusionError>(())
            })
            .unwrap();
    }

    #[test]
    fn test_literal_column_defaults_reject_expression() {
        let runtime = test_runtime();
        let ctx = SessionContext::new();
        let schema = Arc::new(Schema::new(vec![
            Field::new("attempt", DataType::Int64, true),
            Field::new("literal", DataType::Int64, true),
        ]));
        let table = datafusion::datasource::MemTable::try_new(schema, vec![vec![]])
            .unwrap()
            .with_column_defaults(HashMap::from([
                (
                    "attempt".into(),
                    datafusion_expr::lit(1_i64) + datafusion_expr::lit(2_i64),
                ),
                ("literal".into(), datafusion_expr::lit(7_i64)),
            ]));
        let exported =
            ExportedTableProvider::new(Arc::new(table), Arc::new(ctx.state()), runtime.clone());
        // Unsupported defaults do not prevent importing or looking up another
        // column. The fallible FFI lookup still reports the unsupported value.
        let imported = ImportedTableProvider::try_new(exported.into()).unwrap();
        assert_eq!(
            imported.get_column_default("literal"),
            Some(&datafusion_expr::lit(7_i64))
        );
        let error =
            ImportedTableProvider::fetch_column_default(&imported.inner, "attempt").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("column default for 'attempt' must be a literal"),
            "{error}"
        );
        assert_eq!(imported.get_column_default("attempt"), None);
    }

    #[test]
    fn test_literal_column_defaults_legacy_provider() {
        unsafe extern "C" fn legacy_schema(
            provider: *const SedonaCTableProvider,
            property: *const std::ffi::c_char,
            out: *mut FFI_ArrowSchema,
            err: *mut SedonaCError,
        ) -> c_int {
            if cstr_from_ptr_or_empty(property).starts_with("get_column_default:") {
                libc::ENOTSUP
            } else {
                c_table_provider_get_property_schema(provider, property, out, err)
            }
        }
        let runtime = test_runtime();
        let ctx = SessionContext::new();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let table = datafusion::datasource::MemTable::try_new(schema, vec![vec![]])
            .unwrap()
            .with_column_defaults(HashMap::from([("id".into(), datafusion_expr::lit(7_i64))]));
        let exported =
            ExportedTableProvider::new(Arc::new(table), Arc::new(ctx.state()), runtime.clone());
        let mut raw: SedonaCTableProvider = exported.into();
        raw.get_property_schema = Some(legacy_schema);
        let imported = ImportedTableProvider::try_new(raw).unwrap();
        assert_eq!(imported.get_column_default("id"), None);
    }

    #[test]
    fn test_roundtrip_projection() {
        test_roundtrip_query(
            "SELECT value_b, value_d FROM imported_data ORDER BY value_b LIMIT 3",
            &[
                "+---------+---------+",
                "| value_b | value_d |",
                "+---------+---------+",
                "| 1.5     | 1000    |",
                "| 3.0     | 2000    |",
                "| 4.5     | 3000    |",
                "+---------+---------+",
            ],
        )
        .unwrap();
    }

    #[test]
    fn test_roundtrip_filter() {
        test_roundtrip_query(
            "SELECT id, value_a FROM imported_data WHERE id > 20 ORDER BY id LIMIT 5",
            &[
                "+----+---------+",
                "| id | value_a |",
                "+----+---------+",
                "| 21 | 2100    |",
                "| 22 | 2200    |",
                "| 23 | 2300    |",
                "| 24 | 2400    |",
                "| 25 | 2500    |",
                "+----+---------+",
            ],
        )
        .unwrap();
    }

    #[test]
    fn test_filter_pushdown_in_explain() {
        let runtime = test_runtime();
        runtime
            .block_on(async {
                let ctx = create_test_context().await?;

                // Get the table provider from the context. Use into_view()
                // to use the DataFrame implementation of a table, which does
                // support filter pushdown
                let table = ctx.table("test_data").await?.into_view();


                // Export the table provider
                let session = Arc::new(ctx.state());
                let exported = ExportedTableProvider::new(table, session, runtime.clone());
                let ffi_provider: SedonaCTableProvider = exported.into();

                // Import the table provider
                let imported = ImportedTableProvider::try_new(ffi_provider)?;

                // Create a new context and register the imported table
                let ctx2 = SessionContext::new();
                ctx2.register_table("imported_data", Arc::new(imported))?;

                // Get the explain plan
                let explain_result = ctx2
                    .sql("EXPLAIN SELECT id FROM imported_data WHERE id > 20")
                    .await?
                    .collect()
                    .await?;

                assert_batches_eq!(
                    &[
                        "+---------------+---------------------------------------------------------------------------------------+",
                        "| plan_type     | plan                                                                                  |",
                        "+---------------+---------------------------------------------------------------------------------------+",
                        "| logical_plan  | TableScan: imported_data projection=[id], full_filters=[imported_data.id > Int32(20)] |",
                        "| physical_plan | CooperativeExec                                                                       |",
                        "|               |   ImportedSedonaCExec: FilterExec: id@0 > 20                                          |",
                        "|               |   DataSourceExec: partitions=1, partition_sizes=[5]                                   |",
                        "|               |                                                                                       |",
                        "|               |                                                                                       |",
                        "+---------------+---------------------------------------------------------------------------------------+",
                    ],
                    &explain_result
                );

                Ok::<(), datafusion_common::DataFusionError>(())
            })
            .unwrap();
    }

    #[test]
    fn test_unknown_udf_filter_pushdown_is_unsupported() {
        let runtime = test_runtime();
        runtime
            .block_on(async {
                let ctx = create_test_context().await?;
                let table = ctx.table("test_data").await?.into_view();
                let session = Arc::new(ctx.state());
                let exported = ExportedTableProvider::new(table, session, runtime.clone());
                let ffi_provider: SedonaCTableProvider = exported.into();
                let imported = ImportedTableProvider::try_new(ffi_provider)?;

                // This represents a UDF that exists only in the importing/consumer
                // session. It is decoded as a placeholder in the producer session.
                let udf =
                    ScalarUDF::new_from_impl(crate::expr::PlaceholderUDF::new("consumer_only_udf"));
                let filter = udf.call(vec![datafusion_expr::col("id")]);
                let result = imported.supports_filters_pushdown(&[&filter])?;

                assert_eq!(result, vec![TableProviderFilterPushDown::Unsupported]);
                Ok::<(), datafusion_common::DataFusionError>(())
            })
            .unwrap();
    }

    #[derive(Debug)]
    struct InexactPlaceholderProvider {
        schema: SchemaRef,
    }

    #[async_trait]
    impl TableProvider for InexactPlaceholderProvider {
        fn schema(&self) -> SchemaRef {
            self.schema.clone()
        }

        fn table_type(&self) -> TableType {
            TableType::Base
        }

        fn supports_filters_pushdown(
            &self,
            filters: &[&Expr],
        ) -> Result<Vec<TableProviderFilterPushDown>> {
            Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
        }

        async fn scan(
            &self,
            _state: &dyn Session,
            _projection: Option<&Vec<usize>>,
            _filters: &[Expr],
            _limit: Option<usize>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            exec_err!("scan is not used by this test")
        }
    }

    #[test]
    fn test_unknown_udf_filter_preserves_inexact_pushdown() {
        let runtime = test_runtime();
        let ctx = SessionContext::new();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let provider = Arc::new(InexactPlaceholderProvider { schema });
        let session = Arc::new(ctx.state());
        let exported = ExportedTableProvider::new(provider, session, runtime.clone());
        let ffi_provider: SedonaCTableProvider = exported.into();
        let imported = ImportedTableProvider::try_new(ffi_provider).unwrap();

        let udf = ScalarUDF::new_from_impl(crate::expr::PlaceholderUDF::new("consumer_only_udf"));
        let filter = udf.call(vec![datafusion_expr::col("id")]);
        let result = imported.supports_filters_pushdown(&[&filter]).unwrap();

        assert_eq!(result, vec![TableProviderFilterPushDown::Inexact]);
    }

    #[test]
    fn test_roundtrip_sort() {
        test_roundtrip_query(
            "SELECT id, value_c FROM imported_data ORDER BY id DESC LIMIT 5",
            &[
                "+----+---------+",
                "| id | value_c |",
                "+----+---------+",
                "| 45 | 90      |",
                "| 44 | 88      |",
                "| 43 | 86      |",
                "| 42 | 84      |",
                "| 41 | 82      |",
                "+----+---------+",
            ],
        )
        .unwrap();
    }

    #[test]
    #[rustfmt::skip]
    fn test_roundtrip_limit() {
        test_roundtrip_query(
            "SELECT id FROM imported_data ORDER BY id LIMIT 3",
            &[
                "+----+",
                "| id |",
                "+----+",
                "| 1  |",
                "| 2  |",
                "| 3  |",
                "+----+",
            ],
        )
        .unwrap();
    }

    #[test]
    fn test_roundtrip_all_columns() {
        test_roundtrip_query(
            "SELECT * FROM imported_data ORDER BY id LIMIT 2",
            &[
                "+----+---------+---------+---------+---------+",
                "| id | value_a | value_b | value_c | value_d |",
                "+----+---------+---------+---------+---------+",
                "| 1  | 100     | 1.5     | 2       | 1000    |",
                "| 2  | 200     | 3.0     | 4       | 2000    |",
                "+----+---------+---------+---------+---------+",
            ],
        )
        .unwrap();
    }

    /// A dummy TableProvider with configurable table_type for testing FFI roundtrip.
    #[derive(Debug)]
    struct DummyTableProvider {
        schema: SchemaRef,
        table_type: TableType,
    }

    impl DummyTableProvider {
        fn with_table_type(table_type: TableType) -> Self {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("value", DataType::Int32, false),
            ]));
            Self { schema, table_type }
        }
    }

    #[async_trait]
    impl TableProvider for DummyTableProvider {
        fn schema(&self) -> SchemaRef {
            self.schema.clone()
        }

        fn table_type(&self) -> TableType {
            self.table_type
        }

        async fn scan(
            &self,
            _state: &dyn Session,
            _projection: Option<&Vec<usize>>,
            _filters: &[Expr],
            _limit: Option<usize>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            exec_err!("DummyTableProvider does not support scan")
        }
    }

    /// Create a test runtime wrapped in a background-shutdown handle.
    fn test_runtime() -> Arc<RuntimeHandle> {
        Arc::new(RuntimeHandle::new(
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap(),
        ))
    }

    /// Helper to set up an imported table provider from a DummyTableProvider through FFI roundtrip.
    /// Returns the runtime to keep it alive for the duration of the test.
    fn setup_imported_provider_with(
        table_type: TableType,
    ) -> (ImportedTableProvider, Arc<RuntimeHandle>) {
        let dummy = Arc::new(DummyTableProvider::with_table_type(table_type));
        let ctx = SessionContext::new();
        let runtime = test_runtime();
        let session = Arc::new(ctx.state());
        let exported = ExportedTableProvider::new(dummy, session, runtime.clone());
        let ffi_provider: SedonaCTableProvider = exported.into();
        let imported =
            ImportedTableProvider::try_new(ffi_provider).expect("Failed to import table provider");
        (imported, runtime)
    }

    #[test]
    fn unknown_properties_return_enotsup() {
        let (imported, _runtime) = setup_imported_provider_with(TableType::Base);
        let raw = &imported.inner;
        let mut schema = FFI_ArrowSchema::empty();
        let mut array = arrow_array::ffi::FFI_ArrowArray::empty();
        let mut err = SedonaCError::default();
        unsafe {
            assert_eq!(
                raw.get_property_schema.unwrap()(raw, c"unknown".as_ptr(), &mut schema, &mut err),
                libc::ENOTSUP
            );
            assert_eq!(
                raw.get_property.unwrap()(
                    raw,
                    c"unknown".as_ptr(),
                    std::ptr::null_mut(),
                    &mut array,
                    &mut err
                ),
                libc::ENOTSUP
            );
        }
    }

    #[test]
    fn test_table_provider_roundtrip_schema() {
        let (imported, _runtime) = setup_imported_provider_with(TableType::Base);

        // Check schema roundtrip
        let schema = imported.schema();
        assert_eq!(schema.fields().len(), 2);
        assert_eq!(schema.field(0).name(), "id");
        assert_eq!(schema.field(0).data_type(), &DataType::Int32);
        assert_eq!(schema.field(1).name(), "value");
        assert_eq!(schema.field(1).data_type(), &DataType::Int32);
    }

    #[test]
    fn test_table_provider_roundtrip_table_type() {
        for table_type in [TableType::Base, TableType::View, TableType::Temporary] {
            let (imported, _runtime) = setup_imported_provider_with(table_type);
            assert_eq!(imported.table_type(), table_type);
        }
    }

    #[test]
    fn test_table_provider_roundtrip_table_reference() {
        for table_reference in [
            TableReference::bare("table.with.dots"),
            TableReference::partial("schema", "table"),
            TableReference::full("catalog", "schema", "table"),
        ] {
            let dummy = Arc::new(DummyTableProvider::with_table_type(TableType::Base));
            let ctx = SessionContext::new();
            let runtime = test_runtime();
            let session = Arc::new(ctx.state());
            let exported = ExportedTableProvider::new(dummy, session, runtime.clone())
                .with_table_reference(table_reference.clone());
            let ffi_provider: SedonaCTableProvider = exported.into();
            let imported = ImportedTableProvider::try_new(ffi_provider)
                .expect("Failed to import table provider");

            assert_eq!(imported.table_reference(), Some(&table_reference));
        }
    }

    #[test]
    fn test_table_provider_roundtrip_without_table_reference() {
        let (imported, _runtime) = setup_imported_provider_with(TableType::Base);
        assert_eq!(imported.table_reference(), None);
    }

    #[test]
    fn test_table_reference_property_error_is_propagated() {
        unsafe extern "C" fn get_failing_property(
            _self_: *const SedonaCTableProvider,
            _property: *const std::ffi::c_char,
            _args: *mut SedonaCExecutionPlanArgs,
            _out: *mut FFI_ArrowArray,
            _err: *mut SedonaCError,
        ) -> c_int {
            libc::EINVAL
        }

        let provider = SedonaCTableProvider {
            get_property: Some(get_failing_property),
            ..Default::default()
        };

        assert!(ImportedTableProvider::get_table_reference(&provider).is_err());
    }
}
