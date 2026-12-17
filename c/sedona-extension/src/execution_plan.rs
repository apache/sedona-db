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
    ffi::{c_int, c_void},
    fmt::Debug,
    ptr::null_mut,
    sync::Arc,
    time::Duration,
};

use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_schema::{ffi::FFI_ArrowSchema, Schema, SchemaRef};
use datafusion_common::{
    config::ConfigOptions, exec_err, tree_node::TreeNodeRecursion, Result, Statistics,
};
use datafusion_execution::TaskContext;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_plan::{
    displayable,
    execution_plan::{Boundedness, CardinalityEffect, EmissionType},
    limit::LocalLimitExec,
    metrics::MetricsSet,
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream, StatisticsArgs,
};
use sedona_common::{
    sedona_internal_datafusion_err, sedona_internal_err, FfiOptions, SedonaOptions,
};
use serde::{Deserialize, Serialize};

use crate::export_sendable_record_batch_stream::drive_stream_to_handler;
use crate::extension::FFI_ArrowAsyncDeviceStreamHandler;
use crate::extension::{SedonaCError, SedonaCExecutionPlan, SedonaCExecutionPlanArgs};
use crate::import_sendable_record_batch_stream::ImportedAsyncDeviceStream;
use crate::metrics::SerializableExecutionPlanMetricsSet;
use crate::runtime::RuntimeHandle;
use crate::set_ffi_error;
use crate::streaming::{
    ffi_stream_to_sendable, wrap_stream_with_cancel_checker, CancelChecker,
    StreamingRecordBatchReader,
};
use crate::utils::{
    cstr_from_ptr_or_empty, get_plan_property, get_plan_string_property, PropertyValue, ERRNO_OK,
};

pub(crate) fn use_async_execution(config: &ConfigOptions) -> bool {
    config
        .extensions
        .get::<SedonaOptions>()
        .map(|options| options.ffi.use_async)
        .unwrap_or_else(|| FfiOptions::default().use_async)
}

/// Wrapper around an [ExecutionPlan] that can be exported across FFI.
///
/// Holds an `Arc<RuntimeHandle>` to ensure the runtime stays alive for the
/// lifetime of the exported plan.
#[derive(Clone)]
pub struct ExportedExecutionPlan {
    plan: Arc<dyn ExecutionPlan>,
    task_context: Arc<TaskContext>,
    runtime: Arc<RuntimeHandle>,
    use_async: bool,
}

impl Debug for ExportedExecutionPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportedExecutionPlan")
            .field("plan", &self.plan)
            .finish()
    }
}

impl ExportedExecutionPlan {
    /// Create a new ExportedExecutionPlan from an ExecutionPlan.
    ///
    /// Takes an `Arc<RuntimeHandle>` to ensure the runtime stays alive for the
    /// lifetime of the exported plan, preventing "Worker thread terminated" errors.
    pub fn new(
        plan: Arc<dyn ExecutionPlan>,
        task_context: Arc<TaskContext>,
        runtime: Arc<RuntimeHandle>,
    ) -> Self {
        Self {
            plan,
            task_context,
            runtime,
            use_async: true,
        }
    }

    /// Select whether to expose the Arrow async-device stream callback on the
    /// exported FFI execution plan (and any plans cloned from it).
    ///
    /// Async execution is enabled by default. Pass `false` to omit
    /// `execute_async` so consumers fall back to synchronous `execute`.
    pub fn with_async_execution(mut self, use_async: bool) -> Self {
        self.use_async = use_async;
        self
    }

    fn schema(&self) -> SchemaRef {
        self.plan.schema()
    }

    fn get_property(&self, property: &str) -> Result<String> {
        match property {
            "plan_properties" => {
                let props = PlanPropertiesArgs::from_plan(self.plan.as_ref());
                serde_json::to_string(&props).map_err(|e| {
                    sedona_internal_datafusion_err!("Failed to serialize plan properties: {}", e)
                })
            }
            "debug_string" => Ok(format!("{:?}", self.plan)),
            "display_default" => Ok(displayable(self.plan.as_ref()).indent(false).to_string()),
            "display_verbose" => Ok(displayable(self.plan.as_ref()).indent(true).to_string()),
            "display_tree_render" => Ok(displayable(self.plan.as_ref()).tree_render().to_string()),
            "name" => Ok(self.plan.name().to_string()),
            "cardinality_effect" => {
                let effect = match self.plan.cardinality_effect() {
                    CardinalityEffect::Unknown => "Unknown",
                    CardinalityEffect::Equal => "Equal",
                    CardinalityEffect::LowerEqual => "LowerEqual",
                    CardinalityEffect::GreaterEqual => "GreaterEqual",
                };
                Ok(effect.to_string())
            }
            "maintains_input_order" => {
                let order = self.plan.maintains_input_order();
                serde_json::to_string(&order).map_err(|e| {
                    sedona_internal_datafusion_err!(
                        "Failed to serialize maintains_input_order: {}",
                        e
                    )
                })
            }
            "metrics" => {
                // Serialize a structured snapshot of every metric.
                if let Some(metrics) = self.plan.metrics() {
                    let serialized =
                        SerializableExecutionPlanMetricsSet::from_metrics_set(&metrics);
                    serde_json::to_string(&serialized).map_err(|e| {
                        sedona_internal_datafusion_err!("Failed to serialize metrics: {}", e)
                    })
                } else {
                    Ok("null".to_string())
                }
            }
            "fetch" => {
                let fetch = self
                    .plan
                    .fetch()
                    .map(|limit| {
                        u64::try_from(limit).map_err(|_| {
                            sedona_internal_datafusion_err!(
                                "Fetch limit {} exceeds u64::MAX",
                                limit
                            )
                        })
                    })
                    .transpose()?;
                serde_json::to_string(&fetch).map_err(|e| {
                    sedona_internal_datafusion_err!("Failed to serialize fetch: {}", e)
                })
            }
            _ => exec_err!("Unknown property: {}", property),
        }
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Self> {
        let plan = self.plan.with_fetch(limit)?;
        Some(Self {
            plan,
            task_context: self.task_context.clone(),
            runtime: self.runtime.clone(),
            use_async: self.use_async,
        })
    }

    fn execute(&self, partition: usize) -> Result<SendableRecordBatchStream> {
        // Enter the runtime context so that plan.execute() can spawn tasks
        let _guard = self.runtime.enter();
        self.plan.execute(partition, self.task_context.clone())
    }
}

impl From<ExportedExecutionPlan> for SedonaCExecutionPlan {
    fn from(value: ExportedExecutionPlan) -> Self {
        let execute_async = value
            .use_async
            .then_some(c_exec_plan_execute_async as unsafe extern "C" fn(_, _, _, _) -> _);
        let boxed = Box::new(value);
        Self {
            get_schema: Some(c_exec_plan_get_schema),
            get_property_schema: Some(c_exec_plan_get_property_schema),
            get_property: Some(c_exec_plan_get_property),
            with_property: Some(c_exec_plan_with_property),
            execute: Some(c_exec_plan_execute),
            execute_async,
            reserved: null_mut(),
            release: Some(c_exec_plan_release),
            private_data: Box::into_raw(boxed) as *mut c_void,
        }
    }
}

fn is_known_plan_property(property: &str) -> bool {
    matches!(
        property,
        "plan_properties"
            | "debug_string"
            | "display_default"
            | "display_verbose"
            | "display_tree_render"
            | "name"
            | "cardinality_effect"
            | "maintains_input_order"
            | "metrics"
            | "fetch"
    )
}

unsafe extern "C" fn c_exec_plan_with_property(
    self_: *const SedonaCExecutionPlan,
    property: *const std::ffi::c_char,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut SedonaCExecutionPlan,
    err: *mut SedonaCError,
) -> c_int {
    let property_name = cstr_from_ptr_or_empty(property);
    if !matches!(property_name.as_ref(), "clone" | "fetch") {
        set_ffi_error!(err, "Unknown property: {}", property_name);
        return libc::ENOTSUP;
    }

    debug_assert!(!self_.is_null(), "self pointer is null");
    debug_assert!(!out.is_null(), "out pointer is null");
    let self_ref = &*self_;
    debug_assert!(!self_ref.private_data.is_null(), "private_data is null");
    let plan = &*(self_ref.private_data as *const ExportedExecutionPlan);

    match property_name.as_ref() {
        "clone" => {
            std::ptr::write(out, plan.clone().into());
            ERRNO_OK
        }
        "fetch" => {
            if args.is_null() {
                set_ffi_error!(err, "fetch property requires JSON arguments");
                return libc::EINVAL;
            }
            let args_ref = &*args;
            if args_ref.args.is_null() || args_ref.args_len == 0 {
                set_ffi_error!(err, "fetch property requires non-empty JSON arguments");
                return libc::EINVAL;
            }
            let args_slice = std::slice::from_raw_parts(args_ref.args, args_ref.args_len);
            let fetch_args: FetchArgs = match serde_json::from_slice(args_slice) {
                Ok(parsed) => parsed,
                Err(e) => {
                    set_ffi_error!(err, "Failed to parse fetch args: {}", e);
                    return libc::EINVAL;
                }
            };
            let limit = match fetch_args.fetch {
                Some(value) => match usize::try_from(value) {
                    Ok(limit) => Some(limit),
                    Err(_) => {
                        set_ffi_error!(err, "Fetch limit {} exceeds usize::MAX", value);
                        return libc::EINVAL;
                    }
                },
                None => None,
            };
            match plan.with_fetch(limit) {
                Some(updated) => {
                    std::ptr::write(out, updated.into());
                    ERRNO_OK
                }
                None => {
                    set_ffi_error!(err, "ExecutionPlan does not support fetch");
                    libc::ENOTSUP
                }
            }
        }
        _ => unreachable!(),
    }
}

unsafe extern "C" fn c_exec_plan_get_schema(
    self_: *const SedonaCExecutionPlan,
    out: *mut FFI_ArrowSchema,
    err: *mut SedonaCError,
) -> c_int {
    debug_assert!(!self_.is_null(), "self pointer is null");
    debug_assert!(!out.is_null(), "out pointer is null");
    let self_ref = &*self_;
    debug_assert!(!self_ref.private_data.is_null(), "private_data is null");
    let plan = &*(self_ref.private_data as *const ExportedExecutionPlan);

    let schema = plan.schema();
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

unsafe extern "C" fn c_exec_plan_get_property_schema(
    _self_: *const SedonaCExecutionPlan,
    property: *const std::ffi::c_char,
    out: *mut FFI_ArrowSchema,
    err: *mut SedonaCError,
) -> c_int {
    let property_name = cstr_from_ptr_or_empty(property);
    if !is_known_plan_property(property_name.as_ref()) {
        set_ffi_error!(err, "Unknown property: {}", property_name);
        return libc::ENOTSUP;
    }
    debug_assert!(!out.is_null(), "out pointer is null");
    // All properties are returned as Utf8 strings (including JSON)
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

unsafe extern "C" fn c_exec_plan_get_property(
    self_: *const SedonaCExecutionPlan,
    property: *const std::ffi::c_char,
    _args: *mut SedonaCExecutionPlanArgs,
    out: *mut arrow_array::ffi::FFI_ArrowArray,
    err: *mut SedonaCError,
) -> c_int {
    let property_name = cstr_from_ptr_or_empty(property);
    if !is_known_plan_property(property_name.as_ref()) {
        set_ffi_error!(err, "Unknown property: {}", property_name);
        return libc::ENOTSUP;
    }
    debug_assert!(!self_.is_null(), "self pointer is null");
    debug_assert!(!out.is_null(), "out pointer is null");
    let self_ref = &*self_;
    debug_assert!(!self_ref.private_data.is_null(), "private_data is null");
    let plan = &*(self_ref.private_data as *const ExportedExecutionPlan);
    let property_str = cstr_from_ptr_or_empty(property);

    match plan.get_property(&property_str) {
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

unsafe extern "C" fn c_exec_plan_execute(
    self_: *const SedonaCExecutionPlan,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut FFI_ArrowArrayStream,
    err: *mut SedonaCError,
) -> c_int {
    debug_assert!(!self_.is_null(), "self pointer is null");
    debug_assert!(!args.is_null(), "args pointer is null");
    debug_assert!(!out.is_null(), "out pointer is null");
    let self_ref = &*self_;
    let args_ref = &*args;
    debug_assert!(!self_ref.private_data.is_null(), "private_data is null");
    let plan = &*(self_ref.private_data as *const ExportedExecutionPlan);

    let args_slice = if args_ref.args.is_null() || args_ref.args_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(args_ref.args, args_ref.args_len)
    };

    let execute_args: ExecuteArgs = match serde_json::from_slice(args_slice) {
        Ok(a) => a,
        Err(e) => {
            set_ffi_error!(err, "Failed to parse execute args: {}", e);
            return libc::EINVAL;
        }
    };

    match plan.execute(execute_args.partition) {
        Ok(stream) => {
            // Create a streaming reader that polls the stream lazily
            let reader = StreamingRecordBatchReader::new(stream, plan.runtime.clone());
            let ffi_stream = FFI_ArrowArrayStream::new(Box::new(reader));
            std::ptr::write(out, ffi_stream);
            ERRNO_OK
        }
        Err(e) => {
            set_ffi_error!(err, "{}", e);
            libc::EINVAL
        }
    }
}

unsafe extern "C" fn c_exec_plan_execute_async(
    self_: *const SedonaCExecutionPlan,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut c_void,
    err: *mut SedonaCError,
) -> c_int {
    debug_assert!(!self_.is_null(), "self pointer is null");
    debug_assert!(!args.is_null(), "args pointer is null");
    debug_assert!(!out.is_null(), "out pointer is null");
    let self_ref = &*self_;
    let args_ref = &*args;
    debug_assert!(!self_ref.private_data.is_null(), "private_data is null");
    let plan = &*(self_ref.private_data as *const ExportedExecutionPlan);

    let args_slice = if args_ref.args.is_null() || args_ref.args_len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(args_ref.args, args_ref.args_len)
    };
    let execute_args: ExecuteArgs = match serde_json::from_slice(args_slice) {
        Ok(args) => args,
        Err(e) => {
            set_ffi_error!(err, "Failed to parse execute args: {}", e);
            return libc::EINVAL;
        }
    };

    match plan.execute(execute_args.partition) {
        Ok(stream) => {
            // The driver owns sendable guards for the handler and producer, so
            // slow streams remain ordinary async tasks instead of occupying a
            // blocking-pool thread for their entire lifetime.
            let driver =
                drive_stream_to_handler(stream, out as *mut FFI_ArrowAsyncDeviceStreamHandler);
            // A returned stream may outlive the exported plan and context.
            // Keep their runtime alive until the driver has released the handler.
            let runtime = plan.runtime.clone();
            let needs_driver_thread =
                runtime.handle().runtime_flavor() == tokio::runtime::RuntimeFlavor::CurrentThread;
            if needs_driver_thread {
                // A current-thread producer runtime has no background worker
                // threads of its own. Spawn the driver so multiple partitions can make
                // progress concurrently, then drive it to completion on an OS thread.
                let task = runtime.spawn(driver);
                std::thread::spawn(move || {
                    let _ = runtime.block_on(task);
                });
            } else {
                plan.runtime.spawn(async move {
                    let _runtime = runtime;
                    driver.await;
                });
            }
            ERRNO_OK
        }
        Err(e) => {
            set_ffi_error!(err, "{}", e);
            libc::EINVAL
        }
    }
}

unsafe extern "C" fn c_exec_plan_release(self_: *mut SedonaCExecutionPlan) {
    debug_assert!(!self_.is_null(), "self pointer is null");
    let self_ref = &mut *self_;
    if !self_ref.private_data.is_null() {
        let _ = Box::from_raw(self_ref.private_data as *mut ExportedExecutionPlan);
        self_ref.private_data = null_mut();
    }
    self_ref.release = None;
}

/// An [ExecutionPlan] that wraps an imported [SedonaCExecutionPlan].
///
/// This allows plans to be imported from across an FFI boundary and executed
/// within DataFusion.
pub struct ImportedSedonaCExec {
    inner: Arc<SedonaCExecutionPlan>,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
    name: String,
    /// `None` if the foreign plan does not expose the `"fetch"` property;
    /// otherwise `Some(current_fetch)`.
    fetch_state: Option<Option<usize>>,
    /// Stored as Arc so it can be cloned for each partition execution.
    cancel_checker: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    /// Interval for periodic cancellation checking during stream consumption.
    check_interval: Option<Duration>,
    use_async: bool,
}

impl Debug for ImportedSedonaCExec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Try to get debug string from the FFI plan
        if let Ok(debug_str) = self.get_debug_string() {
            f.debug_struct("ImportedSedonaCExec")
                .field("inner", &debug_str)
                .finish()
        } else {
            f.debug_struct("ImportedSedonaCExec").finish()
        }
    }
}

impl ImportedSedonaCExec {
    /// Create a new ImportedSedonaCExec from a SedonaCExecutionPlan.
    ///
    /// This will query the plan for its schema and properties.
    pub fn try_new(inner: SedonaCExecutionPlan) -> Result<Self> {
        // Refuse to import a structure without a valid release callback
        if inner.release.is_none() {
            return sedona_internal_err!("SedonaCExecutionPlan does not have a release callback");
        }

        // Get schema
        let Some(get_schema) = inner.get_schema else {
            return sedona_internal_err!("SedonaCExecutionPlan does not have get_schema");
        };

        let mut ffi_schema = FFI_ArrowSchema::empty();
        let mut err = SedonaCError::default();
        let code = unsafe { get_schema(&inner, &mut ffi_schema, &mut err) };
        if code != ERRNO_OK {
            return sedona_internal_err!("Failed to get schema: {}", err);
        }
        let schema = Arc::new(Schema::try_from(&ffi_schema)?);

        // Get plan properties
        let props_args = PlanPropertiesArgs::from_ffi_plan(&inner)?;
        let properties = props_args.into_plan_properties(schema.clone());

        // Get the inner plan's name
        let inner_name = get_plan_string_property(&inner, "name").unwrap_or_default();
        let name = format!("ImportedSedonaCExec<{}>", inner_name);

        // Probe the optional "fetch" property; older providers without it return
        // ENOTSUP (or EINVAL) and fall back safely to None.
        let fetch_state = get_plan_property::<Option<u64>, ()>(&inner, "fetch", None)
            .ok()
            .and_then(|opt| opt.map(usize::try_from).transpose().ok());

        Ok(Self {
            inner: Arc::new(inner),
            schema,
            properties: Arc::new(properties),
            name,
            fetch_state,
            cancel_checker: None,
            check_interval: None,
            use_async: true,
        })
    }

    fn clone_local(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            schema: Arc::clone(&self.schema),
            properties: Arc::clone(&self.properties),
            name: self.name.clone(),
            fetch_state: self.fetch_state,
            cancel_checker: self.cancel_checker.clone(),
            check_interval: self.check_interval,
            use_async: self.use_async,
        }
    }

    fn try_foreign_with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        // Only perform foreign fetch pushdown when the provider supports both
        // reading the fetch property and creating a fetching plan.
        self.fetch_state?;
        let with_property = self.inner.with_property?;

        let fetch = match limit {
            Some(n) => Some(u64::try_from(n).ok()?),
            None => None,
        };
        let args = FetchArgs { fetch };
        let args_bytes = serde_json::to_vec(&args).ok()?;

        let mut ffi_args = SedonaCExecutionPlanArgs {
            args: args_bytes.as_ptr(),
            args_len: args_bytes.len(),
            exec_plans: std::ptr::null(),
            num_exec_plans: 0,
            exprs: std::ptr::null(),
            num_exprs: 0,
            reserved: null_mut(),
        };

        let mut updated = SedonaCExecutionPlan::default();
        let mut err = SedonaCError::default();
        let code = unsafe {
            with_property(
                self.inner.as_ref(),
                c"fetch".as_ptr(),
                &mut ffi_args,
                &mut updated,
                &mut err,
            )
        };
        if code != ERRNO_OK {
            return None;
        }

        let mut imported = Self::try_new(updated).ok()?;
        // Require the returned plan's fetch and partition count to match:
        // accepting a smaller fetch would silently discard rows, and accepting a
        // different partition count violates DataFusion's LimitPushdown
        // assumptions (for example, dropping a GlobalLimitExec over a
        // single-partition plan whose replacement fans out across multiple
        // partitions).
        if imported.fetch_state != Some(limit)
            || imported.properties.output_partitioning().partition_count()
                != self.properties.output_partitioning().partition_count()
        {
            return None;
        }

        imported.cancel_checker = self.cancel_checker.clone();
        imported.check_interval = self.check_interval;
        imported.use_async = self.use_async;
        Some(Arc::new(imported))
    }

    /// Clone a borrowed FFI execution plan into an independently owned wrapper.
    pub fn try_clone_from(inner: &SedonaCExecutionPlan) -> Result<Self> {
        let Some(with_property) = inner.with_property else {
            return sedona_internal_err!(
                "SedonaCExecutionPlan does not support with_property(\"clone\")"
            );
        };

        let mut args = SedonaCExecutionPlanArgs::default();
        let mut cloned = SedonaCExecutionPlan::default();
        let mut err = SedonaCError::default();
        let code =
            unsafe { with_property(inner, c"clone".as_ptr(), &mut args, &mut cloned, &mut err) };
        if code != ERRNO_OK {
            return sedona_internal_err!("Failed to clone SedonaCExecutionPlan: {}", err);
        }

        Self::try_new(cloned)
    }

    /// Set a cancellation checker for this execution plan.
    ///
    /// The checker is called periodically (controlled by `with_check_interval`)
    /// before batches are read from the FFI stream.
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

    /// Select whether to prefer the Arrow async-device stream callback for execution.
    ///
    /// Async execution is enabled by default and falls back to synchronous
    /// `execute` if `execute_async` is unavailable (`None` or returns `ENOTSUP`).
    /// Pass `false` to force synchronous execution.
    pub fn with_async_execution(mut self, use_async: bool) -> Self {
        self.use_async = use_async;
        self
    }

    fn get_debug_string(&self) -> Result<String> {
        get_plan_string_property(&self.inner, "debug_string")
    }
}

impl DisplayAs for ImportedSedonaCExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let (property, sep) = match t {
            DisplayFormatType::Default => ("display_default", ": "),
            DisplayFormatType::Verbose => ("display_verbose", ": "),
            DisplayFormatType::TreeRender => ("display_tree_render", "\n"),
        };

        // Always show the wrapper name, with the inner plan's display info
        if let Ok(display_str) = get_plan_string_property(&self.inner, property) {
            write!(f, "ImportedSedonaCExec{sep}{display_str}")
        } else {
            write!(f, "ImportedSedonaCExec (error computing display)")
        }
    }
}

impl ExecutionPlan for ImportedSedonaCExec {
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn statistics_from_inputs(
        &self,
        _input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        Ok(Arc::new(Statistics::new_unknown(&self.schema)))
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        // The foreign plan is an opaque leaf: its cardinality effect describes
        // children that are not exposed to the importing optimizer.
        CardinalityEffect::Unknown
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        // ImportedSedonaCExec has no children (it's a leaf node), so we return
        // an empty Vec. The inner plan's maintains_input_order doesn't apply
        // since we don't expose the inner plan's children.
        vec![]
    }

    fn metrics(&self) -> Option<MetricsSet> {
        get_plan_property::<Option<SerializableExecutionPlanMetricsSet>, ()>(
            &self.inner,
            "metrics",
            None,
        )
        .ok()
        .flatten()
        .map(|set| set.into_metrics_set())
    }

    fn supports_limit_pushdown(&self) -> bool {
        // ImportedSedonaCExec is an opaque leaf with zero visible children.
        // Returning `true` would cause DataFusion's LimitPushdown to remove an
        // enclosing LimitExec and push into zero children instead of calling
        // `with_fetch`. Leaf limit pushdown is handled via `with_fetch`/`fetch`.
        false
    }

    fn fetch(&self) -> Option<usize> {
        self.fetch_state.flatten()
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        if limit.is_some() && self.fetch() == limit {
            return Some(Arc::new(self.clone_local()));
        }
        if let Some(updated) = self.try_foreign_with_fetch(limit) {
            return Some(updated);
        }

        // DataFusion's LimitPushdown marks an outer limit satisfied whenever
        // `fetch().is_some()` (with skip == 0) and drops the outer LimitExec
        // if `with_fetch` returns `None`. When tightening a foreign plan that
        // already advertises a fetch limit, enforce the tighter limit locally
        // rather than letting the outer limit disappear.
        match (self.fetch(), limit) {
            (Some(current), Some(requested)) if requested < current => Some(Arc::new(
                LocalLimitExec::new(Arc::new(self.clone_local()), requested),
            )),
            _ => None,
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let args = ExecuteArgs { partition };
        let args_bytes = serde_json::to_vec(&args).map_err(|e| {
            sedona_internal_datafusion_err!("Failed to serialize execute args: {}", e)
        })?;

        let mut ffi_args = SedonaCExecutionPlanArgs {
            args: args_bytes.as_ptr(),
            args_len: args_bytes.len(),
            exec_plans: std::ptr::null(),
            num_exec_plans: 0,
            exprs: std::ptr::null(),
            num_exprs: 0,
            reserved: null_mut(),
        };

        let cancel_checker: Option<CancelChecker> = self.cancel_checker.as_ref().map(|c| {
            let c = c.clone();
            Box::new(move || c()) as CancelChecker
        });

        // Catalogs and R can import plans without a session. Honor the executing
        // session as well as any explicit sync override on the plan.
        if self.use_async && use_async_execution(context.session_config().options()) {
            if let Some(execute_async) = self.inner.execute_async {
                let (stream, handler) =
                    ImportedAsyncDeviceStream::new_with_schema(2, self.schema.clone());
                let mut err = SedonaCError::default();
                let code = unsafe {
                    execute_async(
                        self.inner.as_ref(),
                        &mut ffi_args,
                        handler.as_ptr().cast(),
                        &mut err,
                    )
                };
                if code == ERRNO_OK {
                    // From this point the producer owns the handler and releases it
                    // after end-of-stream, error, or cancellation.
                    let _ = handler.into_raw();
                    return Ok(wrap_stream_with_cancel_checker(
                        stream.into_sendable(),
                        cancel_checker,
                        self.check_interval,
                    ));
                }
                if code != libc::ENOTSUP {
                    return exec_err!("Failed to execute plan asynchronously: {}", err);
                }
            }
        }

        let Some(execute) = self.inner.execute else {
            return sedona_internal_err!("SedonaCExecutionPlan does not have execute");
        };
        let mut ffi_stream = FFI_ArrowArrayStream::empty();
        let mut err = SedonaCError::default();

        let code = unsafe {
            execute(
                self.inner.as_ref(),
                &mut ffi_args,
                &mut ffi_stream,
                &mut err,
            )
        };

        if code != ERRNO_OK {
            return exec_err!("Failed to execute plan: {}", err);
        }

        // Convert FFI stream to SendableRecordBatchStream
        unsafe { ffi_stream_to_sendable(&mut ffi_stream, cancel_checker, self.check_interval) }
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return exec_err!("ImportedSedonaCExec does not support children");
        }
        Ok(self)
    }
}

/// Arguments for executing a partition of an execution plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecuteArgs {
    pub partition: usize,
}

fn deserialize_required_option_u64<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<u64>::deserialize(deserializer)
}

/// Arguments for setting or clearing a plan's fetch limit via `with_property("fetch")`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FetchArgs {
    #[serde(deserialize_with = "deserialize_required_option_u64")]
    pub fetch: Option<u64>,
}

/// Properties of an execution plan serialized across FFI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanPropertiesArgs {
    pub num_partitions: usize,
    pub supports_limit_pushdown: bool,
    pub emission_type: String,
    pub boundedness: String,
}

impl PlanPropertiesArgs {
    /// Create from an ExecutionPlan.
    pub fn from_plan(plan: &dyn ExecutionPlan) -> Self {
        let plan_props = plan.properties();
        let emission_type = match plan_props.emission_type {
            EmissionType::Incremental => "Incremental",
            EmissionType::Final => "Final",
            EmissionType::Both => "Both",
        };
        let boundedness = match plan_props.boundedness {
            Boundedness::Bounded => "Bounded",
            Boundedness::Unbounded {
                requires_infinite_memory: false,
            } => "Unbounded",
            Boundedness::Unbounded {
                requires_infinite_memory: true,
            } => "UnboundedInfiniteMemory",
        };
        Self {
            num_partitions: plan_props.output_partitioning().partition_count(),
            supports_limit_pushdown: plan.supports_limit_pushdown(),
            emission_type: emission_type.to_string(),
            boundedness: boundedness.to_string(),
        }
    }

    /// Extract plan properties from a SedonaCExecutionPlan via FFI.
    pub fn from_ffi_plan(plan: &SedonaCExecutionPlan) -> Result<Self> {
        get_plan_property::<Self, ()>(plan, "plan_properties", None)
    }

    /// Convert to DataFusion PlanProperties.
    pub fn into_plan_properties(self, schema: SchemaRef) -> PlanProperties {
        let emission_type = match self.emission_type.as_str() {
            "Final" => EmissionType::Final,
            "Both" => EmissionType::Both,
            _ => EmissionType::Incremental,
        };
        let boundedness = match self.boundedness.as_str() {
            "Unbounded" => Boundedness::Unbounded {
                requires_infinite_memory: false,
            },
            "UnboundedInfiniteMemory" => Boundedness::Unbounded {
                requires_infinite_memory: true,
            },
            _ => Boundedness::Bounded,
        };
        PlanProperties::new(
            datafusion_physical_expr::EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(self.num_partitions),
            emission_type,
            boundedness,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table_provider::{ExportedTableProvider, ImportedTableProvider};
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field};
    use async_trait::async_trait;
    use datafusion::datasource::{memory::MemorySourceConfig, source::DataSourceExec};
    use datafusion::physical_optimizer::{
        ensure_requirements::EnsureRequirements, limit_pushdown::LimitPushdown,
        PhysicalOptimizerRule,
    };
    use datafusion::prelude::SessionContext;
    use datafusion_catalog::{Session, TableProvider};
    use datafusion_common::assert_batches_eq;
    use datafusion_expr::{Expr, TableType};
    use datafusion_physical_plan::{
        coalesce_partitions::CoalescePartitionsExec,
        limit::{GlobalLimitExec, LocalLimitExec},
        metrics::{ExecutionPlanMetricsSet, MetricBuilder},
        stream::RecordBatchStreamAdapter,
    };
    use futures::{future, pin_mut, stream, StreamExt};
    use std::ffi::c_char;
    use std::fmt::Formatter;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A dummy ExecutionPlan with fixed, predictable values for testing FFI roundtrip.
    #[derive(Debug)]
    struct DummyExec {
        schema: SchemaRef,
        properties: Arc<PlanProperties>,
        limit_pushdown: bool,
        metrics: ExecutionPlanMetricsSet,
    }

    impl DummyExec {
        fn new() -> Self {
            Self::with_properties(EmissionType::Incremental, Boundedness::Bounded, true)
        }

        fn with_properties(
            emission_type: EmissionType,
            boundedness: Boundedness,
            supports_limit_pushdown: bool,
        ) -> Self {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("value", DataType::Int32, false),
            ]));
            let properties = PlanProperties::new(
                datafusion_physical_expr::EquivalenceProperties::new(schema.clone()),
                Partitioning::UnknownPartitioning(3),
                emission_type,
                boundedness,
            );
            let metrics = ExecutionPlanMetricsSet::new();
            MetricBuilder::new(&metrics)
                .global_counter("test_metric")
                .add(42);
            Self {
                schema,
                properties: Arc::new(properties),
                limit_pushdown: supports_limit_pushdown,
                metrics,
            }
        }
    }

    impl DisplayAs for DummyExec {
        fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
            match t {
                DisplayFormatType::Default => write!(f, "DummyExec: default format"),
                DisplayFormatType::Verbose => write!(f, "DummyExec: verbose format with schema"),
                DisplayFormatType::TreeRender => write!(f, "DummyExec: tree render format"),
            }
        }
    }

    impl ExecutionPlan for DummyExec {
        fn name(&self) -> &str {
            "DummyExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            if !children.is_empty() {
                return exec_err!("DummyExec does not support children");
            }
            Ok(self)
        }

        fn supports_limit_pushdown(&self) -> bool {
            self.limit_pushdown
        }

        fn cardinality_effect(&self) -> CardinalityEffect {
            CardinalityEffect::Equal
        }

        fn metrics(&self) -> Option<MetricsSet> {
            Some(self.metrics.clone_inner())
        }

        fn execute(
            &self,
            partition: usize,
            _context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            // Return a batch with partition-specific data
            let ids = Int32Array::from(vec![
                partition as i32 * 10 + 1,
                partition as i32 * 10 + 2,
                partition as i32 * 10 + 3,
            ]);
            let values = Int32Array::from(vec![100, 200, 300]);
            let batch =
                RecordBatch::try_new(self.schema.clone(), vec![Arc::new(ids), Arc::new(values)])?;

            Ok(Box::pin(RecordBatchStreamAdapter::new(
                self.schema.clone(),
                stream::iter(vec![Ok(batch)]),
            )))
        }

        fn apply_expressions(
            &self,
            _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
        ) -> Result<TreeNodeRecursion> {
            Ok(TreeNodeRecursion::Continue)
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

    /// Helper to set up an imported plan from a DummyExec through FFI roundtrip.
    /// Returns the runtime to keep it alive for the duration of the test.
    fn setup_imported_plan() -> (ImportedSedonaCExec, Arc<TaskContext>, Arc<RuntimeHandle>) {
        let dummy = Arc::new(DummyExec::new());
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());

        let exported = ExportedExecutionPlan::new(dummy, task_ctx.clone(), runtime.clone());
        let ffi_plan: SedonaCExecutionPlan = exported.into();
        let imported = ImportedSedonaCExec::try_new(ffi_plan).unwrap();

        (imported, task_ctx, runtime)
    }

    fn setup_imported_plan_with(
        emission_type: EmissionType,
        boundedness: Boundedness,
        supports_limit_pushdown: bool,
    ) -> (ImportedSedonaCExec, Arc<TaskContext>, Arc<RuntimeHandle>) {
        let dummy = Arc::new(DummyExec::with_properties(
            emission_type,
            boundedness,
            supports_limit_pushdown,
        ));
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());

        let exported = ExportedExecutionPlan::new(dummy, task_ctx.clone(), runtime.clone());
        let ffi_plan: SedonaCExecutionPlan = exported.into();
        let imported = ImportedSedonaCExec::try_new(ffi_plan).unwrap();

        (imported, task_ctx, runtime)
    }

    #[test]
    fn unknown_properties_return_enotsup() {
        let (imported, _, _runtime) = setup_imported_plan();
        let raw = imported.inner.as_ref();
        let mut schema = FFI_ArrowSchema::empty();
        let mut array = arrow_array::ffi::FFI_ArrowArray::empty();
        let mut plan = SedonaCExecutionPlan::default();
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
            assert_eq!(
                raw.with_property.unwrap()(
                    raw,
                    c"unknown".as_ptr(),
                    std::ptr::null_mut(),
                    &mut plan,
                    &mut err
                ),
                libc::ENOTSUP
            );
        }
    }

    #[test]
    fn clone_property_returns_independently_owned_plan() {
        let dummy = Arc::new(DummyExec::new());
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let original: SedonaCExecutionPlan =
            ExportedExecutionPlan::new(dummy, task_ctx.clone(), runtime.clone()).into();

        let cloned = ImportedSedonaCExec::try_clone_from(&original).unwrap();
        drop(original);

        let batches = runtime
            .block_on(datafusion_physical_plan::collect(
                Arc::new(cloned),
                task_ctx,
            ))
            .unwrap();
        let mut ids = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect::<Vec<_>>();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2, 3, 11, 12, 13, 21, 22, 23]);
    }

    #[test]
    fn test_execution_plan_roundtrip_schema() {
        let (imported, _, _runtime) = setup_imported_plan();

        // Verify schema matches
        assert_eq!(imported.schema().fields().len(), 2);
        assert_eq!(imported.schema().field(0).name(), "id");
        assert_eq!(imported.schema().field(1).name(), "value");
    }

    #[test]
    fn test_execution_plan_roundtrip_name() {
        let (imported, _, _runtime) = setup_imported_plan();
        assert_eq!(imported.name(), "ImportedSedonaCExec<DummyExec>");
    }

    #[test]
    fn test_execution_plan_roundtrip_metrics_survive_aggregation() {
        let (imported, _, _runtime) = setup_imported_plan();
        let metrics = imported.metrics().expect("Expected imported metrics");

        assert!(metrics.to_string().contains("test_metric=42"));
        let metric = metrics.iter().next().expect("Expected one metric");
        assert!(matches!(
            metric.value(),
            datafusion_physical_plan::metrics::MetricValue::Count { name, count }
                if name == "test_metric" && count.value() == 42
        ));
        assert!(
            metrics
                .aggregate_by_name()
                .to_string()
                .contains("test_metric=42"),
            "Imported metrics should survive DataFusion's EXPLAIN ANALYZE aggregation"
        );
    }

    #[test]
    fn test_execution_plan_roundtrip_properties() {
        // Test all EmissionType variants
        for (emission_type, expected_str) in [
            (EmissionType::Incremental, "Incremental"),
            (EmissionType::Final, "Final"),
            (EmissionType::Both, "Both"),
        ] {
            let (imported, _, _runtime) =
                setup_imported_plan_with(emission_type, Boundedness::Bounded, true);
            let props = PlanPropertiesArgs::from_plan(&imported);
            assert_eq!(
                props.emission_type, expected_str,
                "emission_type mismatch for {:?}",
                emission_type
            );
        }

        // Test all Boundedness variants
        for (boundedness, expected_str) in [
            (Boundedness::Bounded, "Bounded"),
            (
                Boundedness::Unbounded {
                    requires_infinite_memory: false,
                },
                "Unbounded",
            ),
            (
                Boundedness::Unbounded {
                    requires_infinite_memory: true,
                },
                "UnboundedInfiniteMemory",
            ),
        ] {
            let (imported, _, _runtime) =
                setup_imported_plan_with(EmissionType::Incremental, boundedness, true);
            let props = PlanPropertiesArgs::from_plan(&imported);
            assert_eq!(
                props.boundedness, expected_str,
                "boundedness mismatch for {:?}",
                boundedness
            );
        }

        // Child-oriented properties of the hidden root must not be exposed by
        // the opaque imported leaf.
        let (imported_with, _, _runtime) =
            setup_imported_plan_with(EmissionType::Incremental, Boundedness::Bounded, true);
        assert!(!imported_with.supports_limit_pushdown());
        assert!(matches!(
            imported_with.cardinality_effect(),
            CardinalityEffect::Unknown
        ));

        let (imported_without, _, _runtime) =
            setup_imported_plan_with(EmissionType::Incremental, Boundedness::Bounded, false);
        assert!(!imported_without.supports_limit_pushdown());

        // Test partition count
        let (imported, _, _runtime) = setup_imported_plan();
        assert_eq!(
            imported
                .properties()
                .output_partitioning()
                .partition_count(),
            3
        );
    }

    #[test]
    fn imported_plan_does_not_lose_limit_at_opaque_leaf() {
        let (imported, _, _runtime) =
            setup_imported_plan_with(EmissionType::Incremental, Boundedness::Bounded, true);
        let limited: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(Arc::new(imported), 0, Some(1)));

        let optimized = LimitPushdown::new()
            .optimize(limited, &ConfigOptions::new())
            .unwrap();
        assert!(
            displayable(optimized.as_ref())
                .indent(false)
                .to_string()
                .contains("LimitExec"),
            "limit must remain above an opaque FFI plan"
        );
    }

    #[test]
    fn test_execution_plan_roundtrip_display_as() {
        let (imported, _, _runtime) = setup_imported_plan();

        // Helper struct to format DisplayAs with a specific format type
        struct DisplayAsFormat<'a, T: DisplayAs>(&'a T, DisplayFormatType);
        impl<T: DisplayAs> std::fmt::Display for DisplayAsFormat<'_, T> {
            fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
                self.0.fmt_as(self.1, f)
            }
        }

        // ImportedSedonaCExec shows itself with the inner plan's display
        assert_eq!(
            format!("{}", DisplayAsFormat(&imported, DisplayFormatType::Default)),
            "ImportedSedonaCExec: DummyExec: default format\n"
        );
        assert_eq!(
            format!("{}", DisplayAsFormat(&imported, DisplayFormatType::Verbose)),
            "ImportedSedonaCExec: DummyExec: verbose format with schema\n"
        );
        assert_eq!(
            format!(
                "{}",
                DisplayAsFormat(&imported, DisplayFormatType::TreeRender)
            ),
            "\
ImportedSedonaCExec
┌───────────────────────────┐
│         DummyExec         │
│    --------------------   │
│   DummyExec: tree render  │
│           format          │
└───────────────────────────┘
"
        );
    }

    #[test]
    fn test_execution_plan_roundtrip_debug_string() {
        let (imported, _, _runtime) = setup_imported_plan();

        let debug_str = imported.get_debug_string().unwrap();
        assert!(
            debug_str.contains("DummyExec"),
            "debug_string should contain 'DummyExec', got: {}",
            debug_str
        );
    }

    #[test]
    fn test_execution_plan_roundtrip_execute_sync() {
        let (imported, task_ctx, runtime) = setup_imported_plan();
        let imported = imported.with_async_execution(false);

        runtime.block_on(async {
            // Execute partition 0
            let stream = imported.execute(0, task_ctx.clone()).unwrap();
            let batches: Vec<RecordBatch> = stream
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();

            let expected = [
                "+----+-------+",
                "| id | value |",
                "+----+-------+",
                "| 1  | 100   |",
                "| 2  | 200   |",
                "| 3  | 300   |",
                "+----+-------+",
            ];
            assert_batches_eq!(expected, &batches);

            // Execute partition 1
            let stream2 = imported.execute(1, task_ctx).unwrap();
            let batches2: Vec<RecordBatch> = stream2
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();

            let expected2 = [
                "+----+-------+",
                "| id | value |",
                "+----+-------+",
                "| 11 | 100   |",
                "| 12 | 200   |",
                "| 13 | 300   |",
                "+----+-------+",
            ];
            assert_batches_eq!(expected2, &batches2);
        });
    }

    #[test]
    fn test_execution_plan_default_uses_async() {
        let dummy = Arc::new(DummyExec::new());
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let exported = ExportedExecutionPlan::new(dummy, task_ctx.clone(), runtime.clone());
        let mut ffi_plan: SedonaCExecutionPlan = exported.into();
        // Disable the synchronous callback to prove default execution uses execute_async.
        ffi_plan.execute = None;

        let imported = ImportedSedonaCExec::try_new(ffi_plan).unwrap();
        assert!(imported.use_async);

        runtime.block_on(async {
            let stream = imported.execute(2, task_ctx).unwrap();
            let batches = stream
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();

            assert_batches_eq!(
                [
                    "+----+-------+",
                    "| id | value |",
                    "+----+-------+",
                    "| 21 | 100   |",
                    "| 22 | 200   |",
                    "| 23 | 300   |",
                    "+----+-------+",
                ],
                &batches
            );
        });
    }

    #[test]
    fn test_execution_plan_falls_back_to_sync_when_execute_async_is_none() {
        let dummy = Arc::new(DummyExec::new());
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let exported = ExportedExecutionPlan::new(dummy, task_ctx.clone(), runtime.clone());
        let mut ffi_plan: SedonaCExecutionPlan = exported.into();
        ffi_plan.execute_async = None;

        let imported = ImportedSedonaCExec::try_new(ffi_plan).unwrap();
        assert!(imported.use_async);

        runtime.block_on(async {
            let stream = imported.execute(0, task_ctx).unwrap();
            let batches = stream
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();

            assert_batches_eq!(
                [
                    "+----+-------+",
                    "| id | value |",
                    "+----+-------+",
                    "| 1  | 100   |",
                    "| 2  | 200   |",
                    "| 3  | 300   |",
                    "+----+-------+",
                ],
                &batches
            );
        });
    }

    #[test]
    fn test_execution_plan_falls_back_to_sync_when_execute_async_returns_enotsup() {
        unsafe extern "C" fn execute_async_enotsup(
            _self_: *const SedonaCExecutionPlan,
            _args: *mut SedonaCExecutionPlanArgs,
            _out: *mut c_void,
            err: *mut SedonaCError,
        ) -> c_int {
            set_ffi_error!(err, "async execution not supported");
            libc::ENOTSUP
        }

        let dummy = Arc::new(DummyExec::new());
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let exported = ExportedExecutionPlan::new(dummy, task_ctx.clone(), runtime.clone());
        let mut ffi_plan: SedonaCExecutionPlan = exported.into();
        ffi_plan.execute_async = Some(execute_async_enotsup);

        let imported = ImportedSedonaCExec::try_new(ffi_plan).unwrap();
        assert!(imported.use_async);

        runtime.block_on(async {
            let stream = imported.execute(1, task_ctx).unwrap();
            let batches = stream
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();

            assert_batches_eq!(
                [
                    "+----+-------+",
                    "| id | value |",
                    "+----+-------+",
                    "| 11 | 100   |",
                    "| 12 | 200   |",
                    "| 13 | 300   |",
                    "+----+-------+",
                ],
                &batches
            );
        });
    }

    #[test]
    fn test_execution_plan_propagates_non_enotsup_execute_async_error() {
        unsafe extern "C" fn execute_async_einval(
            _self_: *const SedonaCExecutionPlan,
            _args: *mut SedonaCExecutionPlanArgs,
            _out: *mut c_void,
            err: *mut SedonaCError,
        ) -> c_int {
            set_ffi_error!(err, "async boom");
            libc::EINVAL
        }

        let dummy = Arc::new(DummyExec::new());
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let exported = ExportedExecutionPlan::new(dummy, task_ctx.clone(), runtime.clone());
        let mut ffi_plan: SedonaCExecutionPlan = exported.into();
        ffi_plan.execute_async = Some(execute_async_einval);

        let imported = ImportedSedonaCExec::try_new(ffi_plan).unwrap();
        let err = imported
            .execute(0, task_ctx)
            .err()
            .expect("non-ENOTSUP async error should not fall back to sync");
        assert!(
            err.to_string().contains("async boom"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_async_execution_does_not_use_the_blocking_pool() {
        let runtime = Arc::new(RuntimeHandle::new(
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .max_blocking_threads(1)
                .build()
                .unwrap(),
        ));
        let task_ctx = Arc::new(TaskContext::default());
        let exported = ExportedExecutionPlan::new(
            Arc::new(DummyExec::new()),
            task_ctx.clone(),
            runtime.clone(),
        );
        let imported = ImportedSedonaCExec::try_new(exported.into()).unwrap();

        // Occupy the runtime's only blocking worker. The async FFI driver must
        // still start and complete on the current-thread scheduler.
        let (blocker_started_tx, blocker_started_rx) = std::sync::mpsc::channel();
        let (release_blocker_tx, release_blocker_rx) = std::sync::mpsc::channel();
        let blocker = runtime.spawn_blocking(move || {
            blocker_started_tx.send(()).unwrap();
            release_blocker_rx.recv().unwrap();
        });
        blocker_started_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("blocking worker did not start");

        let (timeout_tx, timeout_rx) = futures::channel::oneshot::channel();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(2));
            let _ = timeout_tx.send(());
        });

        let completed = runtime.block_on(async {
            let collection = async {
                let stream = imported.execute(0, task_ctx).unwrap();
                stream
                    .collect::<Vec<_>>()
                    .await
                    .into_iter()
                    .collect::<Result<Vec<_>>>()
                    .unwrap()
            };
            pin_mut!(collection);
            pin_mut!(timeout_rx);
            match future::select(collection, timeout_rx).await {
                future::Either::Left((batches, _)) => {
                    assert_eq!(batches.len(), 1);
                    true
                }
                future::Either::Right(_) => false,
            }
        });

        release_blocker_tx.send(()).unwrap();
        runtime.block_on(blocker).unwrap();
        assert!(
            completed,
            "async FFI execution waited for the blocking pool"
        );
    }

    #[test]
    fn test_async_execution_drives_separate_current_thread_producer() {
        let producer_runtime = test_runtime();
        let consumer_runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let exported = ExportedExecutionPlan::new(
            Arc::new(DummyExec::new()),
            task_ctx.clone(),
            producer_runtime,
        );
        let imported = Arc::new(ImportedSedonaCExec::try_new(exported.into()).unwrap());

        let batches = consumer_runtime.block_on(async {
            tokio::time::timeout(
                Duration::from_secs(5),
                datafusion_physical_plan::collect(imported, task_ctx),
            )
            .await
            .expect("separate current-thread producer timed out")
            .unwrap()
        });

        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2, 3, 11, 12, 13, 21, 22, 23]);
    }

    #[test]
    fn test_async_execution_drives_current_thread_producer_from_plain_thread() {
        let producer_runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let dummy = Arc::new(DummyExec::new());
        let schema = dummy.schema();
        let exported = ExportedExecutionPlan::new(dummy, task_ctx, producer_runtime);
        let ffi_plan: SedonaCExecutionPlan = exported.into();

        let (tx, rx) = std::sync::mpsc::channel();
        let caller = std::thread::spawn(move || {
            assert!(
                tokio::runtime::Handle::try_current().is_err(),
                "plain C-like caller must not have a current Tokio handle"
            );

            let args = ExecuteArgs { partition: 0 };
            let args_bytes = serde_json::to_vec(&args).unwrap();
            let mut ffi_args = SedonaCExecutionPlanArgs {
                args: args_bytes.as_ptr(),
                args_len: args_bytes.len(),
                exec_plans: std::ptr::null(),
                num_exec_plans: 0,
                exprs: std::ptr::null(),
                num_exprs: 0,
                reserved: null_mut(),
            };
            let (stream, handler) = ImportedAsyncDeviceStream::new_with_schema(2, schema);
            let mut err = SedonaCError::default();
            let execute_async = ffi_plan.execute_async.unwrap();
            let code = unsafe {
                execute_async(&ffi_plan, &mut ffi_args, handler.as_ptr().cast(), &mut err)
            };
            assert_eq!(code, ERRNO_OK, "execute_async failed: {err}");
            let _ = handler.into_raw();

            let batches = futures::executor::block_on(async move {
                stream
                    .collect::<Vec<_>>()
                    .await
                    .into_iter()
                    .collect::<Result<Vec<_>>>()
            });
            let _ = tx.send(batches);
        });

        let batches = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("plain-thread caller timed out waiting for current-thread producer")
            .unwrap();
        caller.join().unwrap();

        assert_batches_eq!(
            [
                "+----+-------+",
                "| id | value |",
                "+----+-------+",
                "| 1  | 100   |",
                "| 2  | 200   |",
                "| 3  | 300   |",
                "+----+-------+",
            ],
            &batches
        );
    }

    #[test]
    fn test_async_execution_honors_cancel_checker() {
        let dummy = Arc::new(DummyExec::new());
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let exported = ExportedExecutionPlan::new(dummy, task_ctx.clone(), runtime.clone());
        let mut ffi_plan: SedonaCExecutionPlan = exported.into();
        // Disable sync callback so this test strictly exercises the default async path.
        ffi_plan.execute = None;

        let imported = ImportedSedonaCExec::try_new(ffi_plan)
            .unwrap()
            .with_cancel_checker(|| true);
        assert!(imported.use_async);

        runtime.block_on(async {
            let stream = imported.execute(0, task_ctx).unwrap();
            let results: Vec<Result<RecordBatch>> = stream.collect().await;
            assert_eq!(results.len(), 1, "expected a single cancellation error");
            let err = results[0]
                .as_ref()
                .expect_err("always-cancel checker must cancel default async stream");
            assert!(
                err.to_string().contains("cancelled"),
                "expected cancellation error, got: {err}"
            );
        });
    }

    #[test]
    fn test_async_execution_honors_check_interval() {
        let dummy = Arc::new(DummyExec::new());
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());

        // Long interval: fast stream finishes before the interval elapses, so
        // the cancel checker is not invoked.
        let exported_fast =
            ExportedExecutionPlan::new(dummy.clone(), task_ctx.clone(), runtime.clone());
        let mut ffi_fast: SedonaCExecutionPlan = exported_fast.into();
        ffi_fast.execute = None;
        let imported_fast = ImportedSedonaCExec::try_new(ffi_fast)
            .unwrap()
            .with_cancel_checker(|| true)
            .with_check_interval(Duration::from_secs(60));

        runtime.block_on(async {
            let stream = imported_fast.execute(0, task_ctx.clone()).unwrap();
            let batches = stream
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].num_rows(), 3);
        });

        // Short interval: once the interval elapses, the cancel checker fires
        // and cancels the async stream.
        let exported_elapsed = ExportedExecutionPlan::new(dummy, task_ctx.clone(), runtime.clone());
        let mut ffi_elapsed: SedonaCExecutionPlan = exported_elapsed.into();
        ffi_elapsed.execute = None;
        let imported_elapsed = ImportedSedonaCExec::try_new(ffi_elapsed)
            .unwrap()
            .with_cancel_checker(|| true)
            .with_check_interval(Duration::from_millis(10));

        runtime.block_on(async {
            let stream = imported_elapsed.execute(0, task_ctx).unwrap();
            std::thread::sleep(Duration::from_millis(25));
            let results: Vec<Result<RecordBatch>> = stream.collect().await;
            assert_eq!(results.len(), 1, "expected a single cancellation error");
            let err = results[0]
                .as_ref()
                .expect_err("checker should cancel async stream after check_interval elapses");
            assert!(
                err.to_string().contains("cancelled"),
                "expected cancellation error, got: {err}"
            );
        });
    }

    fn make_memory_exec(partitions: Vec<Vec<i32>>, fetch: Option<usize>) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let partition_batches: Vec<Vec<RecordBatch>> = partitions
            .into_iter()
            .map(|ids| {
                let batch =
                    RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(ids))])
                        .unwrap();
                vec![batch]
            })
            .collect();
        let source = MemorySourceConfig::try_new(&partition_batches, schema, None)
            .unwrap()
            .with_limit(fetch);
        DataSourceExec::from_data_source(source)
    }

    fn collect_sorted_ids(
        plan: Arc<dyn ExecutionPlan>,
        task_ctx: Arc<TaskContext>,
        runtime: &RuntimeHandle,
    ) -> Vec<i32> {
        let batches = runtime
            .block_on(datafusion_physical_plan::collect(plan, task_ctx))
            .unwrap();
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        ids.sort_unstable();
        ids
    }

    #[test]
    fn test_fetch_property_roundtrip() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5]], Some(2));
        let exported = ExportedExecutionPlan::new(exec, task_ctx, runtime);
        let imported = ImportedSedonaCExec::try_new(exported.into()).unwrap();

        assert_eq!(imported.fetch(), Some(2));
    }

    #[test]
    fn test_with_fetch_creates_separately_owned_plan_without_mutating_original() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5]], None);
        let exported = ExportedExecutionPlan::new(exec, task_ctx.clone(), runtime.clone());
        let original = ImportedSedonaCExec::try_new(exported.into()).unwrap();

        assert_eq!(original.fetch(), None);
        let limited = original
            .with_fetch(Some(2))
            .expect("foreign DataSourceExec should support with_fetch");
        assert_eq!(limited.fetch(), Some(2));
        assert_eq!(original.fetch(), None);

        // Original remains unmodified and produces all rows.
        assert_eq!(
            collect_sorted_ids(Arc::new(original), task_ctx.clone(), &runtime),
            vec![1, 2, 3, 4, 5]
        );
        // Separately owned limited plan remains valid after original is dropped.
        assert_eq!(
            collect_sorted_ids(limited.clone(), task_ctx.clone(), &runtime),
            vec![1, 2]
        );

        // Clearing fetch via with_fetch(None) restores all rows.
        let cleared = limited
            .with_fetch(None)
            .expect("foreign DataSourceExec should support clearing fetch");
        assert_eq!(cleared.fetch(), None);
        assert_eq!(
            collect_sorted_ids(cleared, task_ctx, &runtime),
            vec![1, 2, 3, 4, 5]
        );
    }

    #[test]
    fn test_limit_pushdown_across_abi_single_and_multi_partition() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());

        // Single-partition plan: GlobalLimitExec is absorbed into ImportedSedonaCExec.
        let single_exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5]], None);
        let single_imported = Arc::new(
            ImportedSedonaCExec::try_new(
                ExportedExecutionPlan::new(single_exec, task_ctx.clone(), runtime.clone()).into(),
            )
            .unwrap(),
        );
        let single_limited: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(single_imported, 0, Some(2)));
        let single_opt = LimitPushdown::new()
            .optimize(single_limited, &ConfigOptions::new())
            .unwrap();
        assert_eq!(single_opt.fetch(), Some(2));
        assert!(
            !displayable(single_opt.as_ref())
                .indent(false)
                .to_string()
                .contains("LimitExec"),
            "single-partition limit should be absorbed into imported leaf"
        );
        assert_eq!(
            collect_sorted_ids(single_opt, task_ctx.clone(), &runtime),
            vec![1, 2]
        );

        // Multi-partition plan: EnsureRequirements + LimitPushdown pushes fetch
        // into both CoalescePartitionsExec and ImportedSedonaCExec.
        let multi_exec = make_memory_exec(
            vec![vec![1, 2, 3, 4], vec![11, 12, 13, 14], vec![21, 22, 23, 24]],
            None,
        );
        let multi_imported = Arc::new(
            ImportedSedonaCExec::try_new(
                ExportedExecutionPlan::new(multi_exec, task_ctx.clone(), runtime.clone()).into(),
            )
            .unwrap(),
        );
        let multi_limited: Arc<dyn ExecutionPlan> = Arc::new(GlobalLimitExec::new(
            Arc::new(CoalescePartitionsExec::new(multi_imported)),
            0,
            Some(2),
        ));
        let multi_opt = LimitPushdown::new()
            .optimize(multi_limited, &ConfigOptions::new())
            .unwrap();
        assert_eq!(multi_opt.fetch(), Some(2));
        assert_eq!(multi_opt.children().len(), 1);
        assert_eq!(multi_opt.children()[0].fetch(), Some(2));
        let rows = collect_sorted_ids(multi_opt, task_ctx, &runtime);
        assert_eq!(rows.len(), 2);
    }

    #[test]
    fn test_limit_pushdown_offset_zero_and_local_limit_multi_partition() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let config = ConfigOptions::new();

        // Single-partition OFFSET + LIMIT: fetch pushed as skip + fetch, GlobalLimitExec retained.
        let single_exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5, 6]], None);
        let single_imported = Arc::new(
            ImportedSedonaCExec::try_new(
                ExportedExecutionPlan::new(single_exec, task_ctx.clone(), runtime.clone()).into(),
            )
            .unwrap(),
        );
        let single_offset: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(single_imported, 2, Some(3)));
        let single_opt = LimitPushdown::new()
            .optimize(single_offset, &config)
            .unwrap();
        assert_eq!(single_opt.children().len(), 1);
        assert_eq!(single_opt.children()[0].fetch(), Some(5));
        assert_eq!(
            collect_sorted_ids(single_opt, task_ctx.clone(), &runtime),
            vec![3, 4, 5]
        );

        // Single-partition LIMIT 0.
        let zero_exec = make_memory_exec(vec![vec![1, 2, 3]], None);
        let zero_imported = Arc::new(
            ImportedSedonaCExec::try_new(
                ExportedExecutionPlan::new(zero_exec, task_ctx.clone(), runtime.clone()).into(),
            )
            .unwrap(),
        );
        let zero_limited: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(zero_imported, 0, Some(0)));
        let zero_opt = LimitPushdown::new()
            .optimize(zero_limited, &config)
            .unwrap();
        assert_eq!(zero_opt.fetch(), Some(0));
        assert!(collect_sorted_ids(zero_opt, task_ctx.clone(), &runtime).is_empty());

        // Multi-partition EnsureRequirements + LimitPushdown with OFFSET + LIMIT.
        let multi_exec = make_memory_exec(
            vec![vec![1, 2, 3, 4], vec![11, 12, 13, 14], vec![21, 22, 23, 24]],
            None,
        );
        let multi_imported = Arc::new(
            ImportedSedonaCExec::try_new(
                ExportedExecutionPlan::new(multi_exec, task_ctx.clone(), runtime.clone()).into(),
            )
            .unwrap(),
        );
        let multi_offset: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(multi_imported, 2, Some(3)));
        let multi_enforced = EnsureRequirements::new()
            .optimize(multi_offset, &config)
            .unwrap();
        let multi_opt = LimitPushdown::new()
            .optimize(multi_enforced, &config)
            .unwrap();
        // GlobalLimitExec(skip=2, fetch=3) -> CoalescePartitionsExec(fetch=5) -> ImportedSedonaCExec(fetch=5)
        let coalesce = &multi_opt.children()[0];
        assert_eq!(coalesce.fetch(), Some(5));
        assert_eq!(coalesce.children()[0].fetch(), Some(5));
        assert_eq!(
            collect_sorted_ids(multi_opt, task_ctx.clone(), &runtime).len(),
            3
        );

        // Multi-partition LocalLimitExec is absorbed directly into ImportedSedonaCExec.
        let local_exec = make_memory_exec(
            vec![vec![1, 2, 3, 4], vec![11, 12, 13, 14], vec![21, 22, 23, 24]],
            None,
        );
        let local_imported = Arc::new(
            ImportedSedonaCExec::try_new(
                ExportedExecutionPlan::new(local_exec, task_ctx.clone(), runtime.clone()).into(),
            )
            .unwrap(),
        );
        let local_limited: Arc<dyn ExecutionPlan> =
            Arc::new(LocalLimitExec::new(local_imported, 2));
        let local_opt = LimitPushdown::new()
            .optimize(local_limited, &config)
            .unwrap();
        assert_eq!(local_opt.fetch(), Some(2));
        assert!(
            !displayable(local_opt.as_ref())
                .indent(false)
                .to_string()
                .contains("LimitExec"),
            "LocalLimitExec should be absorbed into multi-partition imported leaf"
        );
        assert_eq!(
            collect_sorted_ids(local_opt, task_ctx, &runtime),
            vec![1, 2, 11, 12, 21, 22]
        );
    }

    #[test]
    fn test_with_fetch_preserves_wrapper_options_and_double_roundtrips() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5]], None);
        let exported = ExportedExecutionPlan::new(exec, task_ctx.clone(), runtime.clone())
            .with_async_execution(false);
        let imported = ImportedSedonaCExec::try_new(exported.into())
            .unwrap()
            .with_async_execution(false)
            .with_cancel_checker(|| true)
            .with_check_interval(Duration::from_secs(60));

        let limited = imported
            .with_fetch(Some(2))
            .expect("with_fetch should succeed");
        let limited_imported = limited
            .downcast_ref::<ImportedSedonaCExec>()
            .expect("with_fetch should return ImportedSedonaCExec");
        assert!(!limited_imported.use_async);
        assert!(limited_imported.cancel_checker.is_some());
        assert_eq!(
            limited_imported.check_interval,
            Some(Duration::from_secs(60))
        );
        assert_eq!(limited_imported.fetch(), Some(2));

        // Double FFI roundtrip preserves fetch and with_fetch.
        let re_exported =
            ExportedExecutionPlan::new(limited.clone(), task_ctx.clone(), runtime.clone());
        let re_imported = ImportedSedonaCExec::try_new(re_exported.into()).unwrap();
        assert_eq!(re_imported.fetch(), Some(2));
        assert!(!re_imported.supports_limit_pushdown());
        let tightened = re_imported
            .with_fetch(Some(1))
            .expect("double-roundtripped plan should support with_fetch");
        assert_eq!(tightened.fetch(), Some(1));
        assert_eq!(collect_sorted_ids(tightened, task_ctx, &runtime), vec![1]);
    }

    #[test]
    fn test_with_property_fetch_validation_and_unsupported_plan() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());

        // Unsupported underlying plan (DummyExec) returns ENOTSUP and leaves out untouched.
        let dummy = Arc::new(DummyExec::new());
        let dummy_ffi: SedonaCExecutionPlan =
            ExportedExecutionPlan::new(dummy, task_ctx.clone(), runtime.clone()).into();
        let valid_args = br#"{"fetch":2}"#;
        let mut ffi_args = SedonaCExecutionPlanArgs {
            args: valid_args.as_ptr(),
            args_len: valid_args.len(),
            exec_plans: std::ptr::null(),
            num_exec_plans: 0,
            exprs: std::ptr::null(),
            num_exprs: 0,
            reserved: null_mut(),
        };
        let mut out = SedonaCExecutionPlan::default();
        let mut err = SedonaCError::default();
        let code = unsafe {
            dummy_ffi.with_property.unwrap()(
                &dummy_ffi,
                c"fetch".as_ptr(),
                &mut ffi_args,
                &mut out,
                &mut err,
            )
        };
        assert_eq!(code, libc::ENOTSUP);
        assert!(out.release.is_none());

        // Supported plan rejects null/empty/malformed args with EINVAL and leaves out untouched.
        let mem = make_memory_exec(vec![vec![1, 2, 3]], None);
        let mem_ffi: SedonaCExecutionPlan =
            ExportedExecutionPlan::new(mem, task_ctx, runtime).into();

        // NULL args pointer
        let mut out = SedonaCExecutionPlan::default();
        let mut err = SedonaCError::default();
        let code = unsafe {
            mem_ffi.with_property.unwrap()(
                &mem_ffi,
                c"fetch".as_ptr(),
                std::ptr::null_mut(),
                &mut out,
                &mut err,
            )
        };
        assert_eq!(code, libc::EINVAL);
        assert!(out.release.is_none());

        // Empty / invalid JSON payloads
        for bad_payload in [
            b"".as_slice(),
            b"{}",
            b"not json",
            b"{\"fetch\":-1}",
            b"{\"fetch\":\"2\"}",
            b"{\"fetch\":1.5}",
            b"2",
        ] {
            let mut bad_args = SedonaCExecutionPlanArgs {
                args: if bad_payload.is_empty() {
                    std::ptr::null()
                } else {
                    bad_payload.as_ptr()
                },
                args_len: bad_payload.len(),
                exec_plans: std::ptr::null(),
                num_exec_plans: 0,
                exprs: std::ptr::null(),
                num_exprs: 0,
                reserved: null_mut(),
            };
            let mut out = SedonaCExecutionPlan::default();
            let mut err = SedonaCError::default();
            let code = unsafe {
                mem_ffi.with_property.unwrap()(
                    &mem_ffi,
                    c"fetch".as_ptr(),
                    &mut bad_args,
                    &mut out,
                    &mut err,
                )
            };
            assert_eq!(
                code,
                libc::EINVAL,
                "expected EINVAL for payload {:?}",
                std::str::from_utf8(bad_payload)
            );
            assert!(out.release.is_none());
        }
    }

    #[derive(Clone, Copy)]
    enum ForeignFetchMode {
        LegacyEnotsup,
        LegacyPre1511EinvalNoWithProperty,
        WithPropertyOnlyNoGetter,
        GetterOnlyNoWithProperty,
        WithPropertyReturnsNullRelease,
        WithPropertyIgnoresLimit,
        /// Accepts only the specified fetch value and returns ENOTSUP for any other request.
        AcceptsOnlyLimit(u64),
        /// Applies a forced fetch value regardless of the requested limit.
        ForcesFetch(u64),
        /// Forwards all callbacks unchanged while counting releases on drop.
        TrackReleases,
    }

    struct CustomFetchForeignPlan {
        inner: SedonaCExecutionPlan,
        mode: ForeignFetchMode,
        releases: Arc<AtomicUsize>,
    }

    impl CustomFetchForeignPlan {
        fn into_ffi(self) -> SedonaCExecutionPlan {
            let with_property = match self.mode {
                ForeignFetchMode::LegacyPre1511EinvalNoWithProperty => None,
                _ => Some(custom_fetch_with_property as unsafe extern "C" fn(_, _, _, _, _) -> _),
            };
            let boxed = Box::new(self);
            SedonaCExecutionPlan {
                get_schema: Some(custom_fetch_get_schema),
                get_property_schema: Some(custom_fetch_get_property_schema),
                get_property: Some(custom_fetch_get_property),
                with_property,
                execute: Some(custom_fetch_execute),
                execute_async: None,
                reserved: null_mut(),
                release: Some(custom_fetch_release),
                private_data: Box::into_raw(boxed) as *mut c_void,
            }
        }
    }

    unsafe extern "C" fn custom_fetch_get_schema(
        self_: *const SedonaCExecutionPlan,
        out: *mut FFI_ArrowSchema,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const CustomFetchForeignPlan);
        (state.inner.get_schema.unwrap())(&state.inner, out, err)
    }

    unsafe extern "C" fn custom_fetch_get_property_schema(
        self_: *const SedonaCExecutionPlan,
        property: *const c_char,
        out: *mut FFI_ArrowSchema,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const CustomFetchForeignPlan);
        let prop = cstr_from_ptr_or_empty(property);
        if prop.as_ref() == "fetch" {
            match state.mode {
                ForeignFetchMode::LegacyEnotsup | ForeignFetchMode::WithPropertyOnlyNoGetter => {
                    set_ffi_error!(err, "Unknown property: fetch");
                    return libc::ENOTSUP;
                }
                ForeignFetchMode::LegacyPre1511EinvalNoWithProperty => {
                    // Pre-#1511 returned Utf8 for unknown properties in get_property_schema.
                    return crate::utils::write_utf8_property_schema(out, err);
                }
                _ => {}
            }
        }
        (state.inner.get_property_schema.unwrap())(&state.inner, property, out, err)
    }

    unsafe extern "C" fn custom_fetch_get_property(
        self_: *const SedonaCExecutionPlan,
        property: *const c_char,
        args: *mut SedonaCExecutionPlanArgs,
        out: *mut arrow_array::ffi::FFI_ArrowArray,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const CustomFetchForeignPlan);
        let prop = cstr_from_ptr_or_empty(property);
        if prop.as_ref() == "fetch" {
            match state.mode {
                ForeignFetchMode::LegacyEnotsup | ForeignFetchMode::WithPropertyOnlyNoGetter => {
                    set_ffi_error!(err, "Unknown property: fetch");
                    return libc::ENOTSUP;
                }
                ForeignFetchMode::LegacyPre1511EinvalNoWithProperty => {
                    set_ffi_error!(err, "Unknown property: fetch");
                    return libc::EINVAL;
                }
                _ => {}
            }
        }
        (state.inner.get_property.unwrap())(&state.inner, property, args, out, err)
    }

    unsafe extern "C" fn custom_fetch_with_property(
        self_: *const SedonaCExecutionPlan,
        property: *const c_char,
        args: *mut SedonaCExecutionPlanArgs,
        out: *mut SedonaCExecutionPlan,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const CustomFetchForeignPlan);
        let prop = cstr_from_ptr_or_empty(property);
        if prop.as_ref() == "fetch" {
            match state.mode {
                ForeignFetchMode::LegacyEnotsup | ForeignFetchMode::GetterOnlyNoWithProperty => {
                    set_ffi_error!(err, "Unknown property: fetch");
                    return libc::ENOTSUP;
                }
                ForeignFetchMode::WithPropertyReturnsNullRelease => {
                    std::ptr::write(out, SedonaCExecutionPlan::default());
                    return ERRNO_OK;
                }
                ForeignFetchMode::WithPropertyIgnoresLimit => {
                    // Clone without applying the requested fetch limit.
                    let mut cloned = SedonaCExecutionPlan::default();
                    let mut empty_args = SedonaCExecutionPlanArgs::default();
                    let code = (state.inner.with_property.unwrap())(
                        &state.inner,
                        c"clone".as_ptr(),
                        &mut empty_args,
                        &mut cloned,
                        err,
                    );
                    if code == ERRNO_OK {
                        let wrapped = CustomFetchForeignPlan {
                            inner: cloned,
                            mode: state.mode,
                            releases: state.releases.clone(),
                        }
                        .into_ffi();
                        std::ptr::write(out, wrapped);
                    }
                    return code;
                }
                ForeignFetchMode::AcceptsOnlyLimit(allowed) => {
                    let args_ref = &*args;
                    let args_slice = std::slice::from_raw_parts(args_ref.args, args_ref.args_len);
                    let parsed: FetchArgs = serde_json::from_slice(args_slice).unwrap();
                    if parsed.fetch != Some(allowed) {
                        set_ffi_error!(err, "Unsupported fetch limit");
                        return libc::ENOTSUP;
                    }
                }
                ForeignFetchMode::ForcesFetch(forced) => {
                    let forced_bytes = serde_json::to_vec(&FetchArgs {
                        fetch: Some(forced),
                    })
                    .unwrap();
                    let mut forced_args = SedonaCExecutionPlanArgs {
                        args: forced_bytes.as_ptr(),
                        args_len: forced_bytes.len(),
                        exec_plans: std::ptr::null(),
                        num_exec_plans: 0,
                        exprs: std::ptr::null(),
                        num_exprs: 0,
                        reserved: null_mut(),
                    };
                    let mut updated = SedonaCExecutionPlan::default();
                    let code = (state.inner.with_property.unwrap())(
                        &state.inner,
                        c"fetch".as_ptr(),
                        &mut forced_args,
                        &mut updated,
                        err,
                    );
                    if code == ERRNO_OK && updated.release.is_some() {
                        let wrapped = CustomFetchForeignPlan {
                            inner: updated,
                            mode: state.mode,
                            releases: state.releases.clone(),
                        }
                        .into_ffi();
                        std::ptr::write(out, wrapped);
                    }
                    return code;
                }
                _ => {}
            }
        }
        (state.inner.with_property.unwrap())(&state.inner, property, args, out, err)
    }

    unsafe extern "C" fn custom_fetch_execute(
        self_: *const SedonaCExecutionPlan,
        args: *mut SedonaCExecutionPlanArgs,
        out: *mut FFI_ArrowArrayStream,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const CustomFetchForeignPlan);
        (state.inner.execute.unwrap())(&state.inner, args, out, err)
    }

    unsafe extern "C" fn custom_fetch_release(self_: *mut SedonaCExecutionPlan) {
        if !(*self_).private_data.is_null() {
            let state = Box::from_raw((*self_).private_data as *mut CustomFetchForeignPlan);
            state.releases.fetch_add(1, Ordering::SeqCst);
            (*self_).private_data = null_mut();
        }
        (*self_).release = None;
    }

    #[test]
    fn test_legacy_and_partial_foreign_providers_fall_back_safely() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let config = ConfigOptions::new();

        for (mode, initial_fetch, expected_fetch, expects_local_limit) in [
            (ForeignFetchMode::LegacyEnotsup, Some(3), None, false),
            (
                ForeignFetchMode::LegacyPre1511EinvalNoWithProperty,
                Some(3),
                None,
                false,
            ),
            (
                ForeignFetchMode::WithPropertyOnlyNoGetter,
                Some(3),
                None,
                false,
            ),
            (
                ForeignFetchMode::GetterOnlyNoWithProperty,
                Some(3),
                Some(3),
                true,
            ),
            (
                ForeignFetchMode::WithPropertyReturnsNullRelease,
                None,
                None,
                false,
            ),
            (
                ForeignFetchMode::WithPropertyIgnoresLimit,
                None,
                None,
                false,
            ),
            (
                ForeignFetchMode::WithPropertyIgnoresLimit,
                Some(3),
                Some(3),
                true,
            ),
        ] {
            let releases = Arc::new(AtomicUsize::new(0));
            let exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5]], initial_fetch);
            let inner: SedonaCExecutionPlan =
                ExportedExecutionPlan::new(exec, task_ctx.clone(), runtime.clone()).into();
            let foreign = CustomFetchForeignPlan {
                inner,
                mode,
                releases: releases.clone(),
            }
            .into_ffi();

            let imported = ImportedSedonaCExec::try_new(foreign).unwrap();
            assert_eq!(imported.fetch(), expected_fetch);
            assert!(!imported.supports_limit_pushdown());
            assert!(matches!(
                imported.cardinality_effect(),
                CardinalityEffect::Unknown
            ));

            if expects_local_limit {
                let tightened = imported
                    .with_fetch(Some(2))
                    .expect("tightening an advertised fetch must fall back to a local limit");
                assert!(
                    tightened.is::<LocalLimitExec>(),
                    "fallback limit must wrap with LocalLimitExec"
                );
                assert_eq!(tightened.fetch(), Some(2));
                assert!(
                    imported.with_fetch(Some(5)).is_none(),
                    "cannot loosen an advertised foreign fetch locally"
                );
                assert!(
                    imported.with_fetch(None).is_none(),
                    "cannot clear an advertised foreign fetch locally"
                );
            } else {
                assert!(
                    imported.with_fetch(Some(2)).is_none(),
                    "incomplete foreign provider without advertised fetch must return None"
                );
            }

            // When a misbehaving provider returned a handle that ignored the limit,
            // rejecting it must release the returned handle immediately without leaking.
            if matches!(mode, ForeignFetchMode::WithPropertyIgnoresLimit) {
                let expected_releases = if expects_local_limit { 3 } else { 1 };
                assert_eq!(releases.load(Ordering::SeqCst), expected_releases);
            }

            let limited: Arc<dyn ExecutionPlan> =
                Arc::new(GlobalLimitExec::new(Arc::new(imported), 0, Some(2)));
            let optimized = LimitPushdown::new().optimize(limited, &config).unwrap();
            assert!(
                displayable(optimized.as_ref())
                    .indent(false)
                    .to_string()
                    .contains("LimitExec"),
                "limit must stay above an incomplete/legacy foreign plan"
            );
            assert_eq!(
                collect_sorted_ids(optimized, task_ctx.clone(), &runtime),
                vec![1, 2]
            );
        }

        // Also verify rejecting a misbehaving provider that ignores clearing fetch (`None`).
        {
            let releases = Arc::new(AtomicUsize::new(0));
            let exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5]], Some(5));
            let inner: SedonaCExecutionPlan =
                ExportedExecutionPlan::new(exec, task_ctx.clone(), runtime.clone()).into();
            let foreign = CustomFetchForeignPlan {
                inner,
                mode: ForeignFetchMode::WithPropertyIgnoresLimit,
                releases: releases.clone(),
            }
            .into_ffi();
            let imported = ImportedSedonaCExec::try_new(foreign).unwrap();
            assert_eq!(imported.fetch(), Some(5));
            assert_eq!(releases.load(Ordering::SeqCst), 0);
            assert!(imported.with_fetch(None).is_none());
            assert_eq!(releases.load(Ordering::SeqCst), 1);
        }
    }

    #[derive(Debug)]
    struct MultiPartitionNoScanLimitProvider {
        schema: SchemaRef,
        partitions: Vec<Vec<RecordBatch>>,
    }

    #[async_trait]
    impl TableProvider for MultiPartitionNoScanLimitProvider {
        fn schema(&self) -> SchemaRef {
            self.schema.clone()
        }

        fn table_type(&self) -> TableType {
            TableType::Base
        }

        async fn scan(
            &self,
            _state: &dyn Session,
            projection: Option<&Vec<usize>>,
            _filters: &[Expr],
            _limit: Option<usize>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            // Intentionally ignore `limit` during logical scan planning so that
            // physical LimitPushdown must push fetch via ImportedSedonaCExec::with_fetch.
            let source = MemorySourceConfig::try_new(
                &self.partitions,
                self.schema.clone(),
                projection.cloned(),
            )?;
            Ok(DataSourceExec::from_data_source(source))
        }
    }

    #[test]
    fn test_sql_limit_pushdown_across_ffi_table_provider_multi_partition() {
        let runtime = test_runtime();
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let partitions: Vec<Vec<RecordBatch>> = [
            vec![1, 2, 3, 4, 5],
            vec![11, 12, 13, 14, 15],
            vec![21, 22, 23, 24, 25],
        ]
        .into_iter()
        .map(|ids| {
            vec![
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(ids))])
                    .unwrap(),
            ]
        })
        .collect();

        let provider = Arc::new(MultiPartitionNoScanLimitProvider { schema, partitions });
        let producer_ctx = SessionContext::new();
        let exported =
            ExportedTableProvider::new(provider, Arc::new(producer_ctx.state()), runtime.clone());
        let imported = ImportedTableProvider::try_new(exported.into(), runtime.clone()).unwrap();

        let consumer_ctx = SessionContext::new();
        consumer_ctx
            .register_table("t", Arc::new(imported))
            .unwrap();

        runtime.block_on(async {
            for (sql, expected_rows, expected_leaf_fetch) in [
                ("SELECT id FROM t LIMIT 2", 2usize, Some(Some(2usize))),
                (
                    "SELECT id FROM t LIMIT 3 OFFSET 2",
                    3usize,
                    Some(Some(5usize)),
                ),
                // DataFusion folds LIMIT 0 into EmptyExec during logical optimization.
                ("SELECT id FROM t LIMIT 0", 0usize, None),
                (
                    "SELECT id FROM (SELECT id FROM t LIMIT 5) LIMIT 2",
                    2usize,
                    Some(Some(2usize)),
                ),
            ] {
                let df = consumer_ctx.sql(sql).await.unwrap();
                let plan = df.create_physical_plan().await.unwrap();

                // Locate the ImportedSedonaCExec leaf and verify LimitPushdown pushed fetch into it.
                let mut stack = vec![plan.clone()];
                let mut found_fetch = None;
                while let Some(node) = stack.pop() {
                    if node.is::<ImportedSedonaCExec>() {
                        found_fetch = Some(node.fetch());
                    }
                    for child in node.children() {
                        stack.push(child.clone());
                    }
                }
                assert_eq!(
                    found_fetch,
                    expected_leaf_fetch,
                    "unexpected pushed fetch for SQL `{sql}` in plan:\n{}",
                    displayable(plan.as_ref()).indent(true)
                );

                let batches = datafusion_physical_plan::collect(plan, consumer_ctx.task_ctx())
                    .await
                    .unwrap();
                let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
                assert_eq!(
                    total_rows, expected_rows,
                    "unexpected row count for `{sql}`"
                );
            }
        });
    }

    struct CountingFetchForeignPlan {
        inner: SedonaCExecutionPlan,
        with_fetch_calls: Arc<AtomicUsize>,
    }

    impl CountingFetchForeignPlan {
        fn into_ffi(self) -> SedonaCExecutionPlan {
            let boxed = Box::new(self);
            SedonaCExecutionPlan {
                get_schema: Some(counting_fetch_get_schema),
                get_property_schema: Some(counting_fetch_get_property_schema),
                get_property: Some(counting_fetch_get_property),
                with_property: Some(counting_fetch_with_property),
                execute: Some(counting_fetch_execute),
                execute_async: None,
                reserved: null_mut(),
                release: Some(counting_fetch_release),
                private_data: Box::into_raw(boxed) as *mut c_void,
            }
        }
    }

    unsafe extern "C" fn counting_fetch_get_schema(
        self_: *const SedonaCExecutionPlan,
        out: *mut FFI_ArrowSchema,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const CountingFetchForeignPlan);
        (state.inner.get_schema.unwrap())(&state.inner, out, err)
    }

    unsafe extern "C" fn counting_fetch_get_property_schema(
        self_: *const SedonaCExecutionPlan,
        property: *const c_char,
        out: *mut FFI_ArrowSchema,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const CountingFetchForeignPlan);
        (state.inner.get_property_schema.unwrap())(&state.inner, property, out, err)
    }

    unsafe extern "C" fn counting_fetch_get_property(
        self_: *const SedonaCExecutionPlan,
        property: *const c_char,
        args: *mut SedonaCExecutionPlanArgs,
        out: *mut arrow_array::ffi::FFI_ArrowArray,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const CountingFetchForeignPlan);
        (state.inner.get_property.unwrap())(&state.inner, property, args, out, err)
    }

    unsafe extern "C" fn counting_fetch_with_property(
        self_: *const SedonaCExecutionPlan,
        property: *const c_char,
        args: *mut SedonaCExecutionPlanArgs,
        out: *mut SedonaCExecutionPlan,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const CountingFetchForeignPlan);
        if cstr_from_ptr_or_empty(property).as_ref() == "fetch" {
            state.with_fetch_calls.fetch_add(1, Ordering::SeqCst);
        }
        let mut updated = SedonaCExecutionPlan::default();
        let code =
            (state.inner.with_property.unwrap())(&state.inner, property, args, &mut updated, err);
        if code == ERRNO_OK && updated.release.is_some() {
            let wrapped = CountingFetchForeignPlan {
                inner: updated,
                with_fetch_calls: state.with_fetch_calls.clone(),
            }
            .into_ffi();
            std::ptr::write(out, wrapped);
        }
        code
    }

    unsafe extern "C" fn counting_fetch_execute(
        self_: *const SedonaCExecutionPlan,
        args: *mut SedonaCExecutionPlanArgs,
        out: *mut FFI_ArrowArrayStream,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const CountingFetchForeignPlan);
        (state.inner.execute.unwrap())(&state.inner, args, out, err)
    }

    unsafe extern "C" fn counting_fetch_release(self_: *mut SedonaCExecutionPlan) {
        if !(*self_).private_data.is_null() {
            let _ = Box::from_raw((*self_).private_data as *mut CountingFetchForeignPlan);
            (*self_).private_data = null_mut();
        }
        (*self_).release = None;
    }

    #[test]
    fn test_with_fetch_invokes_foreign_callback_once_and_preserves_sync_mode() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let with_fetch_calls = Arc::new(AtomicUsize::new(0));

        let exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5]], None);
        let inner: SedonaCExecutionPlan =
            ExportedExecutionPlan::new(exec.clone(), task_ctx.clone(), runtime.clone()).into();
        let foreign = CountingFetchForeignPlan {
            inner,
            with_fetch_calls: with_fetch_calls.clone(),
        }
        .into_ffi();

        let imported = ImportedSedonaCExec::try_new(foreign).unwrap();
        assert_eq!(with_fetch_calls.load(Ordering::SeqCst), 0);

        let limited = imported
            .with_fetch(Some(2))
            .expect("with_fetch(Some(2)) should succeed");
        assert_eq!(limited.fetch(), Some(2));
        assert_eq!(
            with_fetch_calls.load(Ordering::SeqCst),
            1,
            "with_fetch must invoke the foreign with_property(\"fetch\") callback exactly once"
        );

        let tightened = limited
            .with_fetch(Some(1))
            .expect("with_fetch(Some(1)) should succeed");
        assert_eq!(tightened.fetch(), Some(1));
        assert_eq!(
            with_fetch_calls.load(Ordering::SeqCst),
            2,
            "tightening fetch must invoke the foreign callback once without redundant probing"
        );

        // Verify ExportedExecutionPlan::with_async_execution(false) keeps execute_async = None
        // on the plan returned by with_property("fetch").
        let sync_only_ffi: SedonaCExecutionPlan =
            ExportedExecutionPlan::new(exec, task_ctx, runtime)
                .with_async_execution(false)
                .into();
        assert!(sync_only_ffi.execute_async.is_none());
        let payload = br#"{"fetch":2}"#;
        let mut ffi_args = SedonaCExecutionPlanArgs {
            args: payload.as_ptr(),
            args_len: payload.len(),
            exec_plans: std::ptr::null(),
            num_exec_plans: 0,
            exprs: std::ptr::null(),
            num_exprs: 0,
            reserved: null_mut(),
        };
        let mut updated = SedonaCExecutionPlan::default();
        let mut err = SedonaCError::default();
        let code = unsafe {
            sync_only_ffi.with_property.unwrap()(
                &sync_only_ffi,
                c"fetch".as_ptr(),
                &mut ffi_args,
                &mut updated,
                &mut err,
            )
        };
        assert_eq!(code, ERRNO_OK);
        assert!(updated.release.is_some());
        assert!(
            updated.execute_async.is_none(),
            "with_property(\"fetch\") must preserve with_async_execution(false)"
        );
    }

    #[test]
    fn test_exported_global_limit_exec_preserves_tighter_outer_limit() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let config = ConfigOptions::new();

        // DataFusion's GlobalLimitExec exposes fetch() == Some(5) while returning
        // None from with_fetch(). Exporting it directly must not allow an outer
        // tighter GlobalLimitExec(2) to be dropped by LimitPushdown.
        let mem = make_memory_exec(vec![vec![1, 2, 3, 4, 5, 6, 7]], None);
        let foreign_limit: Arc<dyn ExecutionPlan> = Arc::new(GlobalLimitExec::new(mem, 0, Some(5)));
        assert_eq!(foreign_limit.fetch(), Some(5));
        assert!(foreign_limit.with_fetch(Some(2)).is_none());

        let exported = ExportedExecutionPlan::new(foreign_limit, task_ctx.clone(), runtime.clone());
        let imported = ImportedSedonaCExec::try_new(exported.into()).unwrap();
        assert_eq!(imported.fetch(), Some(5));
        assert!(imported.with_fetch(Some(10)).is_none());
        assert!(imported.with_fetch(None).is_none());
        let tightened = imported
            .with_fetch(Some(2))
            .expect("tightening an exported GlobalLimitExec must fall back to a local limit");
        assert!(tightened.is::<LocalLimitExec>());
        assert_eq!(tightened.fetch(), Some(2));

        let outer_limited: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(Arc::new(imported), 0, Some(2)));
        let optimized = LimitPushdown::new()
            .optimize(outer_limited, &config)
            .unwrap();
        assert!(
            displayable(optimized.as_ref())
                .indent(false)
                .to_string()
                .contains("LimitExec"),
            "tighter outer LimitExec must be preserved above exported GlobalLimitExec"
        );
        assert_eq!(
            collect_sorted_ids(optimized, task_ctx, &runtime),
            vec![1, 2]
        );
    }

    #[test]
    fn test_selective_fetch_enotsup_preserves_tighter_outer_limit() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let config = ConfigOptions::new();

        // Single-partition foreign plan with fetch 5 that accepts fetch 4
        // (defeating a single `current_fetch - 1` probe) and returns ENOTSUP for fetch 2.
        let exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5]], Some(5));
        let inner: SedonaCExecutionPlan =
            ExportedExecutionPlan::new(exec, task_ctx.clone(), runtime.clone()).into();
        let foreign = CustomFetchForeignPlan {
            inner,
            mode: ForeignFetchMode::AcceptsOnlyLimit(4),
            releases: Arc::new(AtomicUsize::new(0)),
        }
        .into_ffi();

        let imported = ImportedSedonaCExec::try_new(foreign).unwrap();
        assert_eq!(imported.fetch(), Some(5));

        let outer_limited: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(Arc::new(imported), 0, Some(2)));
        let optimized = LimitPushdown::new()
            .optimize(outer_limited, &config)
            .unwrap();
        assert_eq!(
            collect_sorted_ids(optimized, task_ctx.clone(), &runtime),
            vec![1, 2],
            "outer LIMIT 2 must be preserved when foreign with_fetch(Some(2)) fails"
        );

        // Multi-partition variant: per-partition LocalLimitExec(2) must still be enforced.
        let multi_exec =
            make_memory_exec(vec![vec![1, 2, 3, 4, 5], vec![11, 12, 13, 14, 15]], Some(5));
        let multi_inner: SedonaCExecutionPlan =
            ExportedExecutionPlan::new(multi_exec, task_ctx.clone(), runtime.clone()).into();
        let multi_foreign = CustomFetchForeignPlan {
            inner: multi_inner,
            mode: ForeignFetchMode::AcceptsOnlyLimit(4),
            releases: Arc::new(AtomicUsize::new(0)),
        }
        .into_ffi();
        let multi_imported = ImportedSedonaCExec::try_new(multi_foreign).unwrap();
        let local_limited: Arc<dyn ExecutionPlan> =
            Arc::new(LocalLimitExec::new(Arc::new(multi_imported), 2));
        let multi_opt = LimitPushdown::new()
            .optimize(local_limited, &config)
            .unwrap();
        assert_eq!(
            collect_sorted_ids(multi_opt, task_ctx, &runtime),
            vec![1, 2, 11, 12],
            "per-partition LocalLimitExec(2) must be preserved when foreign with_fetch(Some(2)) fails"
        );
    }

    #[test]
    fn test_smaller_returned_fetch_is_rejected() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let config = ConfigOptions::new();
        let releases = Arc::new(AtomicUsize::new(0));

        // Unbounded five-row scan whose provider erroneously returns fetch 1 when asked for 2.
        let exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5]], None);
        let inner: SedonaCExecutionPlan =
            ExportedExecutionPlan::new(exec, task_ctx.clone(), runtime.clone()).into();
        let foreign = CustomFetchForeignPlan {
            inner,
            mode: ForeignFetchMode::ForcesFetch(1),
            releases: releases.clone(),
        }
        .into_ffi();

        let imported = ImportedSedonaCExec::try_new(foreign).unwrap();
        assert_eq!(imported.fetch(), None);
        assert!(
            imported.with_fetch(Some(2)).is_none(),
            "rewrite returning fetch 1 for requested fetch 2 must be rejected"
        );
        assert_eq!(
            releases.load(Ordering::SeqCst),
            1,
            "rejected foreign plan handle must be released immediately"
        );

        let outer_limited: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(Arc::new(imported), 0, Some(2)));
        let optimized = LimitPushdown::new()
            .optimize(outer_limited, &config)
            .unwrap();
        assert_eq!(
            collect_sorted_ids(optimized, task_ctx.clone(), &runtime),
            vec![1, 2],
            "outer LIMIT 2 must return 2 rows when foreign rewrite returns fetch 1"
        );

        // Also test a foreign plan with fetch 5 whose rewrite returns fetch 1 for request 2:
        // rejecting the smaller fetch must fall back to a local limit of 2 (not 1 and not 5).
        let fetched_releases = Arc::new(AtomicUsize::new(0));
        let fetched_exec = make_memory_exec(vec![vec![1, 2, 3, 4, 5]], Some(5));
        let fetched_inner: SedonaCExecutionPlan =
            ExportedExecutionPlan::new(fetched_exec, task_ctx.clone(), runtime.clone()).into();
        let fetched_foreign = CustomFetchForeignPlan {
            inner: fetched_inner,
            mode: ForeignFetchMode::ForcesFetch(1),
            releases: fetched_releases.clone(),
        }
        .into_ffi();
        let fetched_imported = ImportedSedonaCExec::try_new(fetched_foreign).unwrap();
        assert_eq!(fetched_imported.fetch(), Some(5));

        let fetched_outer: Arc<dyn ExecutionPlan> =
            Arc::new(GlobalLimitExec::new(Arc::new(fetched_imported), 0, Some(2)));
        let fetched_opt = LimitPushdown::new()
            .optimize(fetched_outer, &config)
            .unwrap();
        assert_eq!(
            fetched_releases.load(Ordering::SeqCst),
            1,
            "rejected foreign plan handle must be released immediately"
        );
        assert_eq!(
            collect_sorted_ids(fetched_opt, task_ctx, &runtime),
            vec![1, 2],
            "outer LIMIT 2 on fetch-5 foreign plan must fall back to local limit 2 when rewrite returns 1"
        );
    }

    struct RepartitioningFetchForeignPlan {
        inner: SedonaCExecutionPlan,
        replacement: SedonaCExecutionPlan,
        replacement_releases: Arc<AtomicUsize>,
    }

    impl RepartitioningFetchForeignPlan {
        fn into_ffi(self) -> SedonaCExecutionPlan {
            let boxed = Box::new(self);
            SedonaCExecutionPlan {
                get_schema: Some(repart_fetch_get_schema),
                get_property_schema: Some(repart_fetch_get_property_schema),
                get_property: Some(repart_fetch_get_property),
                with_property: Some(repart_fetch_with_property),
                execute: Some(repart_fetch_execute),
                execute_async: None,
                reserved: null_mut(),
                release: Some(repart_fetch_release),
                private_data: Box::into_raw(boxed) as *mut c_void,
            }
        }
    }

    unsafe extern "C" fn repart_fetch_get_schema(
        self_: *const SedonaCExecutionPlan,
        out: *mut FFI_ArrowSchema,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const RepartitioningFetchForeignPlan);
        (state.inner.get_schema.unwrap())(&state.inner, out, err)
    }

    unsafe extern "C" fn repart_fetch_get_property_schema(
        self_: *const SedonaCExecutionPlan,
        property: *const c_char,
        out: *mut FFI_ArrowSchema,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const RepartitioningFetchForeignPlan);
        (state.inner.get_property_schema.unwrap())(&state.inner, property, out, err)
    }

    unsafe extern "C" fn repart_fetch_get_property(
        self_: *const SedonaCExecutionPlan,
        property: *const c_char,
        args: *mut SedonaCExecutionPlanArgs,
        out: *mut arrow_array::ffi::FFI_ArrowArray,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const RepartitioningFetchForeignPlan);
        (state.inner.get_property.unwrap())(&state.inner, property, args, out, err)
    }

    unsafe extern "C" fn repart_fetch_with_property(
        self_: *const SedonaCExecutionPlan,
        property: *const c_char,
        args: *mut SedonaCExecutionPlanArgs,
        out: *mut SedonaCExecutionPlan,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const RepartitioningFetchForeignPlan);
        if cstr_from_ptr_or_empty(property).as_ref() == "fetch" {
            let mut updated = SedonaCExecutionPlan::default();
            let code = (state.replacement.with_property.unwrap())(
                &state.replacement,
                property,
                args,
                &mut updated,
                err,
            );
            if code == ERRNO_OK && updated.release.is_some() {
                let wrapped = CustomFetchForeignPlan {
                    inner: updated,
                    mode: ForeignFetchMode::TrackReleases,
                    releases: state.replacement_releases.clone(),
                }
                .into_ffi();
                std::ptr::write(out, wrapped);
            }
            return code;
        }
        (state.inner.with_property.unwrap())(&state.inner, property, args, out, err)
    }

    unsafe extern "C" fn repart_fetch_execute(
        self_: *const SedonaCExecutionPlan,
        args: *mut SedonaCExecutionPlanArgs,
        out: *mut FFI_ArrowArrayStream,
        err: *mut SedonaCError,
    ) -> c_int {
        let state = &*((*self_).private_data as *const RepartitioningFetchForeignPlan);
        (state.inner.execute.unwrap())(&state.inner, args, out, err)
    }

    unsafe extern "C" fn repart_fetch_release(self_: *mut SedonaCExecutionPlan) {
        if !(*self_).private_data.is_null() {
            let _ = Box::from_raw((*self_).private_data as *mut RepartitioningFetchForeignPlan);
            (*self_).private_data = null_mut();
        }
        (*self_).release = None;
    }

    #[test]
    fn test_fetch_rewrite_changing_partition_count_is_rejected() {
        let runtime = test_runtime();
        let task_ctx = Arc::new(TaskContext::default());
        let config = ConfigOptions::new();

        // 1. Unbounded 1-partition scan whose fetch rewrite splits the 4 rows across
        // 2 partitions (each capped at 2). Accepting it would let LimitPushdown drop
        // GlobalLimitExec(2) and return [1, 2, 3, 4] instead of [1, 2].
        {
            let releases = Arc::new(AtomicUsize::new(0));
            let one_part = make_memory_exec(vec![vec![1, 2, 3, 4]], None);
            let two_part = make_memory_exec(vec![vec![1, 2], vec![3, 4]], None);
            let foreign = RepartitioningFetchForeignPlan {
                inner: ExportedExecutionPlan::new(one_part, task_ctx.clone(), runtime.clone())
                    .into(),
                replacement: ExportedExecutionPlan::new(
                    two_part,
                    task_ctx.clone(),
                    runtime.clone(),
                )
                .into(),
                replacement_releases: releases.clone(),
            }
            .into_ffi();

            let imported = ImportedSedonaCExec::try_new(foreign).unwrap();
            assert_eq!(
                imported
                    .properties()
                    .output_partitioning()
                    .partition_count(),
                1
            );
            assert!(
                imported.with_fetch(Some(2)).is_none(),
                "rewrite changing partition count from 1 to 2 must be rejected"
            );
            assert_eq!(
                releases.load(Ordering::SeqCst),
                1,
                "rejected foreign plan handle must be released immediately"
            );

            let outer_limited: Arc<dyn ExecutionPlan> =
                Arc::new(GlobalLimitExec::new(Arc::new(imported), 0, Some(2)));
            let optimized = LimitPushdown::new()
                .optimize(outer_limited, &config)
                .unwrap();
            assert_eq!(
                optimized
                    .properties()
                    .output_partitioning()
                    .partition_count(),
                1
            );
            assert_eq!(
                releases.load(Ordering::SeqCst),
                2,
                "LimitPushdown must also release its rejected foreign plan handle immediately"
            );
            assert_eq!(
                collect_sorted_ids(optimized, task_ctx.clone(), &runtime),
                vec![1, 2],
                "outer LIMIT 2 must return [1, 2] when foreign fetch rewrite changes partition count"
            );
        }

        // 2. Pre-fetched 1-partition scan (fetch=4) whose fetch rewrite splits into
        // 2 partitions (each capped at 2): rejecting the rewrite must fall back to
        // LocalLimitExec(2) over the original 1-partition plan.
        {
            let releases = Arc::new(AtomicUsize::new(0));
            let one_part = make_memory_exec(vec![vec![1, 2, 3, 4]], Some(4));
            let two_part = make_memory_exec(vec![vec![1, 2], vec![3, 4]], None);
            let foreign = RepartitioningFetchForeignPlan {
                inner: ExportedExecutionPlan::new(one_part, task_ctx.clone(), runtime.clone())
                    .into(),
                replacement: ExportedExecutionPlan::new(
                    two_part,
                    task_ctx.clone(),
                    runtime.clone(),
                )
                .into(),
                replacement_releases: releases.clone(),
            }
            .into_ffi();

            let imported = ImportedSedonaCExec::try_new(foreign).unwrap();
            assert_eq!(imported.fetch(), Some(4));
            let tightened = imported
                .with_fetch(Some(2))
                .expect("tightening pre-fetched plan must fall back to LocalLimitExec");
            assert!(tightened.is::<LocalLimitExec>());
            assert_eq!(
                tightened
                    .properties()
                    .output_partitioning()
                    .partition_count(),
                1
            );
            assert_eq!(tightened.fetch(), Some(2));
            assert_eq!(
                releases.load(Ordering::SeqCst),
                1,
                "rejected foreign plan handle must be released immediately"
            );

            let outer_limited: Arc<dyn ExecutionPlan> =
                Arc::new(GlobalLimitExec::new(Arc::new(imported), 0, Some(2)));
            let optimized = LimitPushdown::new()
                .optimize(outer_limited, &config)
                .unwrap();
            assert_eq!(
                optimized
                    .properties()
                    .output_partitioning()
                    .partition_count(),
                1
            );
            assert_eq!(
                releases.load(Ordering::SeqCst),
                2,
                "LimitPushdown must also release its rejected foreign plan handle immediately"
            );
            assert_eq!(
                collect_sorted_ids(optimized, task_ctx.clone(), &runtime),
                vec![1, 2],
                "outer LIMIT 2 on fetch-4 plan must fall back to local limit 2 when rewrite changes partition count"
            );
        }

        // 3. Multi-partition scan whose fetch rewrite shrinks partition count (2 -> 1)
        // must also be rejected and release its handle immediately.
        {
            let releases = Arc::new(AtomicUsize::new(0));
            let two_part = make_memory_exec(vec![vec![1, 2, 3], vec![11, 12, 13]], None);
            let one_part = make_memory_exec(vec![vec![1, 2, 3]], None);
            let foreign = RepartitioningFetchForeignPlan {
                inner: ExportedExecutionPlan::new(two_part, task_ctx.clone(), runtime.clone())
                    .into(),
                replacement: ExportedExecutionPlan::new(
                    one_part,
                    task_ctx.clone(),
                    runtime.clone(),
                )
                .into(),
                replacement_releases: releases.clone(),
            }
            .into_ffi();

            let imported = ImportedSedonaCExec::try_new(foreign).unwrap();
            assert_eq!(
                imported
                    .properties()
                    .output_partitioning()
                    .partition_count(),
                2
            );
            assert!(
                imported.with_fetch(Some(2)).is_none(),
                "rewrite changing partition count from 2 to 1 must be rejected"
            );
            assert_eq!(
                releases.load(Ordering::SeqCst),
                1,
                "rejected foreign plan handle must be released immediately"
            );
        }
    }
}
