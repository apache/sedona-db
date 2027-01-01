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
    ffi::c_int,
    os::raw::{c_char, c_void},
    ptr::null_mut,
};

use arrow_array::{
    ffi::{FFI_ArrowArray, FFI_ArrowSchema},
    ffi_stream::FFI_ArrowArrayStream,
};
use arrow_schema::ArrowError;

/// CPU device identifier from the Arrow C Device Data Interface.
pub const ARROW_DEVICE_CPU: i32 = 1;

/// Rust representation of `ArrowDeviceArray` used by the experimental Arrow
/// asynchronous device stream interface.
#[repr(C)]
pub struct FFI_ArrowDeviceArray {
    pub array: FFI_ArrowArray,
    pub device_id: i64,
    pub device_type: i32,
    pub sync_event: *mut c_void,
    pub reserved: [i64; 3],
}

impl TryFrom<FFI_ArrowDeviceArray> for FFI_ArrowArray {
    type Error = ArrowError;

    fn try_from(value: FFI_ArrowDeviceArray) -> Result<Self, Self::Error> {
        if value.device_type != ARROW_DEVICE_CPU {
            return Err(ArrowError::CDataInterface(format!(
                "Unsupported Arrow device type: {}",
                value.device_type
            )));
        }
        if !value.sync_event.is_null() {
            return Err(ArrowError::CDataInterface(
                "CPU ArrowDeviceArray has a non-null sync event".to_string(),
            ));
        }
        Ok(value.array)
    }
}

impl From<FFI_ArrowArray> for FFI_ArrowDeviceArray {
    fn from(array: FFI_ArrowArray) -> Self {
        Self {
            array,
            device_id: -1,
            device_type: ARROW_DEVICE_CPU,
            sync_event: null_mut(),
            reserved: [0; 3],
        }
    }
}

/// Rust representation of `ArrowAsyncProducer`.
#[repr(C)]
pub struct FFI_ArrowAsyncProducer {
    pub device_type: i32,
    pub request: Option<unsafe extern "C" fn(*mut FFI_ArrowAsyncProducer, i64)>,
    pub cancel: Option<unsafe extern "C" fn(*mut FFI_ArrowAsyncProducer)>,
    pub additional_metadata: *const c_char,
    pub private_data: *mut c_void,
}

/// Rust representation of `ArrowAsyncDeviceStreamHandler`.
#[repr(C)]
pub struct FFI_ArrowAsyncDeviceStreamHandler {
    pub on_schema: Option<
        unsafe extern "C" fn(*mut FFI_ArrowAsyncDeviceStreamHandler, *mut FFI_ArrowSchema) -> c_int,
    >,
    pub on_next_task: Option<
        unsafe extern "C" fn(
            *mut FFI_ArrowAsyncDeviceStreamHandler,
            *mut FFI_ArrowAsyncTask,
            *const c_char,
        ) -> c_int,
    >,
    pub on_error: Option<
        unsafe extern "C" fn(
            *mut FFI_ArrowAsyncDeviceStreamHandler,
            c_int,
            *const c_char,
            *const c_char,
        ),
    >,
    pub release: Option<unsafe extern "C" fn(*mut FFI_ArrowAsyncDeviceStreamHandler)>,
    pub producer: *mut FFI_ArrowAsyncProducer,
    pub private_data: *mut c_void,
}

impl Drop for FFI_ArrowAsyncDeviceStreamHandler {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            unsafe { release(self) };
        }
    }
}

/// Rust representation of `ArrowAsyncTask`.
#[repr(C)]
pub struct FFI_ArrowAsyncTask {
    pub extract_data:
        Option<unsafe extern "C" fn(*mut FFI_ArrowAsyncTask, *mut FFI_ArrowDeviceArray) -> c_int>,
    pub private_data: *mut c_void,
}

/// Raw FFI representation of the SedonaCScalarKernel
///
/// See the ImportedScalarKernel and ExportedScalarKernel for high-level
/// APIs to import and export implementations using this struct.
#[derive(Default)]
#[repr(C)]
pub struct SedonaCScalarKernel {
    pub function_name:
        Option<unsafe extern "C" fn(self_: *const SedonaCScalarKernel) -> *const c_char>,
    pub new_impl: Option<
        unsafe extern "C" fn(self_: *const SedonaCScalarKernel, out: *mut SedonaCScalarKernelImpl),
    >,

    pub release: Option<unsafe extern "C" fn(self_: *mut SedonaCScalarKernel)>,
    pub private_data: *mut c_void,
}

unsafe impl Send for SedonaCScalarKernel {}
unsafe impl Sync for SedonaCScalarKernel {}

impl Drop for SedonaCScalarKernel {
    fn drop(&mut self) {
        if let Some(releaser) = self.release {
            unsafe { releaser(self) }
            self.release = None;
            self.private_data = null_mut();
        }
    }
}

/// Raw FFI representation of the SedonaCScalarKernelImpl
#[derive(Default)]
#[repr(C)]
pub struct SedonaCScalarKernelImpl {
    pub init: Option<
        unsafe extern "C" fn(
            self_: *mut SedonaCScalarKernelImpl,
            arg_types: *const *const FFI_ArrowSchema,
            scalar_args: *const *mut FFI_ArrowArray,
            n_args: i64,
            out: *mut FFI_ArrowSchema,
        ) -> c_int,
    >,

    pub execute: Option<
        unsafe extern "C" fn(
            self_: *mut SedonaCScalarKernelImpl,
            args: *const *mut FFI_ArrowArray,
            n_args: i64,
            n_rows: i64,
            out: *mut FFI_ArrowArray,
        ) -> c_int,
    >,

    pub get_last_error:
        Option<unsafe extern "C" fn(self_: *mut SedonaCScalarKernelImpl) -> *const c_char>,

    pub release: Option<unsafe extern "C" fn(self_: *mut SedonaCScalarKernelImpl)>,

    pub private_data: *mut c_void,
}

impl Drop for SedonaCScalarKernelImpl {
    fn drop(&mut self) {
        if let Some(releaser) = self.release {
            unsafe { releaser(self) }
            self.release = None;
            self.private_data = null_mut();
        }
    }
}

/// Check if a schema is valid
///
/// The [FFI_ArrowSchema] doesn't have the ability to check for a NULL release callback,
/// so we provide a mechanism to do so here.
pub fn ffi_arrow_schema_is_valid(schema: *const FFI_ArrowSchema) -> bool {
    let schema_internal = schema as *const c_void as *const ArrowSchemaInternal;
    if let Some(schema_ref) = unsafe { schema_internal.as_ref() } {
        schema_ref.release.is_some()
    } else {
        false
    }
}

#[repr(C)]
struct ArrowSchemaInternal {
    format: *const c_char,
    name: *const c_char,
    metadata: *const c_char,
    flags: i64,
    n_children: i64,
    children: *mut *mut ArrowSchemaInternal,
    dictionary: *mut ArrowSchemaInternal,
    release: Option<unsafe extern "C" fn(*mut ArrowSchemaInternal)>,
    private_data: *mut c_void,
}

/// Raw FFI representation of the SedonaCError
#[derive(Default)]
#[repr(C)]
pub struct SedonaCError {
    pub err: *const c_char,
    pub err_len: u32,
    pub reserved: u32,
    pub release: Option<unsafe extern "C" fn(self_: *mut SedonaCError)>,
}

impl SedonaCError {
    pub fn new(message: &str) -> Self {
        use std::ffi::CString;

        match CString::new(message) {
            Ok(c_string) => {
                let len = message.len() as u32;
                let ptr = c_string.into_raw();

                extern "C" fn release_error(self_: *mut SedonaCError) {
                    unsafe {
                        if !(*self_).err.is_null() {
                            let _ = std::ffi::CString::from_raw((*self_).err as *mut c_char);
                        }
                        (*self_).release = None;
                    }
                }

                SedonaCError {
                    err: ptr,
                    err_len: len,
                    reserved: 0,
                    release: Some(release_error),
                }
            }
            Err(_) => UNKNOWN_SEDONA_C_ERROR,
        }
    }
}

impl std::fmt::Display for SedonaCError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.err.is_null() || self.err_len == 0 {
            return write!(f, "");
        }
        unsafe {
            let bytes = std::slice::from_raw_parts(self.err as *const u8, self.err_len as usize);
            write!(f, "{}", String::from_utf8_lossy(bytes))
        }
    }
}

impl Drop for SedonaCError {
    fn drop(&mut self) {
        if let Some(releaser) = self.release {
            unsafe { releaser(self) }
            self.release = None;
        }
    }
}

extern "C" fn sedona_c_noop_release(self_: *mut SedonaCError) {
    // Must set release to NULL per Arrow C Data Interface contract
    unsafe {
        (*self_).release = None;
    }
}

pub const UNKNOWN_SEDONA_C_ERROR: SedonaCError = SedonaCError {
    err: c"Unknown error".as_ptr(),
    err_len: "Unknown error".len() as u32,
    reserved: 0,
    release: Some(sedona_c_noop_release),
};

/// Write an error to an FFI error pointer safely.
///
/// This uses `ptr::write` instead of assignment to avoid running Drop on
/// potentially uninitialized memory. C consumers may pass uninitialized
/// SedonaCError structs, so we cannot assume the previous value is valid.
///
/// # Safety
///
/// The caller must ensure `err` points to valid memory for a SedonaCError,
/// but the memory does not need to be initialized.
#[inline]
pub unsafe fn write_ffi_error(err: *mut SedonaCError, message: &str) {
    if !err.is_null() {
        std::ptr::write(err, SedonaCError::new(message));
    }
}

/// Macro to write an error to an FFI error pointer with formatting.
///
/// This is a convenience wrapper around `write_ffi_error` that supports
/// format strings like `format!()`.
#[macro_export]
macro_rules! set_ffi_error {
    ($err:expr, $msg:expr) => {
        $crate::extension::write_ffi_error($err, $msg)
    };
    ($err:expr, $fmt:expr, $($arg:tt)*) => {
        $crate::extension::write_ffi_error($err, &format!($fmt, $($arg)*))
    };
}

/// Raw FFI representation of a non-owning expression view
///
/// This structure provides a read-only view into an expression without taking
/// ownership. The lifetime of this view is tied to the underlying expression
/// it references.
///
/// Lifetime semantics:
/// - Exporter: The exporter must ensure the underlying expression remains valid
///   for the entire lifetime of this view. The exporter is responsible for
///   managing the lifetime of the underlying expression.
/// - Importer: The importer must not use this view after the underlying
///   expression has been released. The importer should not store this view
///   beyond the scope in which it was provided.
///
/// Before using this structure, private_data MUST be checked.
/// Instances with a NULL private_data are not valid and must not be used.
#[derive(Default)]
#[repr(C)]
pub struct SedonaCExprView {
    pub get_property_schema: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCExprView,
            property: *const c_char,
            out: *mut FFI_ArrowSchema,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    pub get_property: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCExprView,
            property: *const c_char,
            args: *const u8,
            args_len: usize,
            out: *mut FFI_ArrowArray,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    pub reserved: *mut c_void,

    pub private_data: *const c_void,
}

unsafe impl Send for SedonaCExprView {}
unsafe impl Sync for SedonaCExprView {}

/// Raw FFI representation of the SedonaCExecutionPlanArgs
///
/// This structure is passed to methods that need JSON-serialized arguments,
/// optional execution plans, and/or expressions.
#[derive(Default)]
#[repr(C)]
pub struct SedonaCExecutionPlanArgs {
    /// JSON-serialized arguments
    pub args: *const u8,
    pub args_len: usize,
    /// Optional array of borrowed execution plans.
    ///
    /// These plans are valid only for the duration of the callback invocation.
    /// Call `with_property("clone")` to retain a plan beyond the callback.
    pub exec_plans: *const *const SedonaCExecutionPlan,
    pub num_exec_plans: usize,
    /// Optional array of expression views
    ///
    /// These views are valid only for the duration of the callback invocation.
    pub exprs: *const *const SedonaCExprView,
    pub num_exprs: usize,
    pub reserved: *mut c_void,
}

/// Raw FFI representation of the SedonaCExecutionPlan
#[derive(Default)]
#[repr(C)]
pub struct SedonaCExecutionPlan {
    pub get_schema: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCExecutionPlan,
            out: *mut FFI_ArrowSchema,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    pub get_property_schema: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCExecutionPlan,
            property: *const c_char,
            out: *mut FFI_ArrowSchema,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    /// Get a property value as an Arrow array.
    ///
    /// `"fetch"` takes no arguments and returns one non-null Utf8 Arrow value
    /// containing JSON `null` or a non-negative integer (the current
    /// per-partition fetch limit).
    pub get_property: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCExecutionPlan,
            property: *const c_char,
            args: *mut SedonaCExecutionPlanArgs,
            out: *mut FFI_ArrowArray,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    /// Clone or transform this plan based on a property.
    ///
    /// `"clone"` returns a separately owned execution plan handle sharing the
    /// underlying immutable plan. `"fetch"` accepts JSON arguments
    /// `{"fetch": null | <u64>}` and returns a separately owned plan with the
    /// requested per-partition fetch limit, returning `ENOTSUP` if unsupported
    /// and `EINVAL` for invalid arguments.
    pub with_property: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCExecutionPlan,
            property: *const c_char,
            args: *mut SedonaCExecutionPlanArgs,
            out: *mut SedonaCExecutionPlan,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    pub execute: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCExecutionPlan,
            args: *mut SedonaCExecutionPlanArgs,
            out: *mut FFI_ArrowArrayStream,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    pub execute_async: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCExecutionPlan,
            args: *mut SedonaCExecutionPlanArgs,
            out: *mut c_void,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    pub reserved: *mut c_void,

    pub release: Option<unsafe extern "C" fn(self_: *mut SedonaCExecutionPlan)>,

    pub private_data: *mut c_void,
}

unsafe impl Send for SedonaCExecutionPlan {}
unsafe impl Sync for SedonaCExecutionPlan {}

impl Drop for SedonaCExecutionPlan {
    fn drop(&mut self) {
        if let Some(releaser) = self.release {
            unsafe { releaser(self) }
            self.release = None;
            self.private_data = null_mut();
        }
    }
}

/// Raw FFI representation of [`sedona_catalog::SedonaCatalogList`].
///
/// Callbacks may block; Rust imports run them on a blocking worker. Property names
/// are UTF-8; identifiers and arguments are UTF-8 JSON. Strings are borrowed for
/// the duration of the call. Implementations must support concurrent calls.
/// Outputs transfer ownership to the caller.
#[derive(Default)]
#[repr(C)]
pub struct SedonaCCatalogProviderList {
    /// Get the schema of a property. `name` and `list_identifiers` are non-null Utf8.
    pub get_property_schema: Option<
        unsafe extern "C" fn(
            self_: *const Self,
            property: *const c_char,
            out: *mut FFI_ArrowSchema,
            err: *mut SedonaCError,
        ) -> c_int,
    >,
    /// Get a JSON-encoded property. `name` returns the implementation name as a
    /// JSON string and takes no arguments. It must be available without catalog
    /// I/O and is cached on import. `list_identifiers` accepts
    /// {"prefix": [...], "depth": null|integer} in `args`.
    /// Its output is one non-null Utf8 Arrow value containing a CatalogObject array.
    pub get_property: Option<
        unsafe extern "C" fn(
            self_: *const Self,
            property: *const c_char,
            args: *const c_char,
            out: *mut FFI_ArrowArray,
            err: *mut SedonaCError,
        ) -> c_int,
    >,
    /// `identifier`: JSON array of literal components. A missing table has NULL release.
    pub table: Option<
        unsafe extern "C" fn(
            self_: *const Self,
            identifier: *const c_char,
            out: *mut SedonaCTableProvider,
            err: *mut SedonaCError,
        ) -> c_int,
    >,
    /// `args`: {"identifier": [...], "options": CreateObjectOptions}.
    /// A NULL input means no plan. Otherwise the callback takes ownership by
    /// moving the plan and clearing its release callback. The output is required
    /// on success and performs the mutation only when executed.
    /// For a managed table with a query input, the input and returned writer
    /// must be ready to execute at their respective handoffs.
    pub create_object: Option<
        unsafe extern "C" fn(
            self_: *const Self,
            args: *const c_char,
            input: *mut SedonaCExecutionPlan,
            out: *mut SedonaCExecutionPlan,
            err: *mut SedonaCError,
        ) -> c_int,
    >,
    /// `args`: {"identifier": [...], "options": DropObjectOptions}.
    /// Output is required on success, including for DROP IF EXISTS.
    pub drop_object: Option<
        unsafe extern "C" fn(
            self_: *const Self,
            args: *const c_char,
            out: *mut SedonaCExecutionPlan,
            err: *mut SedonaCError,
        ) -> c_int,
    >,
    pub reserved: *mut c_void,
    pub release: Option<unsafe extern "C" fn(self_: *mut Self)>,
    pub private_data: *mut c_void,
}

unsafe impl Send for SedonaCCatalogProviderList {}
unsafe impl Sync for SedonaCCatalogProviderList {}

impl Drop for SedonaCCatalogProviderList {
    fn drop(&mut self) {
        if let Some(releaser) = self.release {
            unsafe { releaser(self) }
            self.release = None;
            self.private_data = null_mut();
        }
    }
}

/// Raw FFI representation of a TableProvider.
///
/// This provides a minimal interface for importing a TableProvider
/// across an FFI boundary in a version-agnostic manner.
#[derive(Default)]
#[repr(C)]
pub struct SedonaCTableProvider {
    /// Get the schema of this table provider
    pub get_schema: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCTableProvider,
            out: *mut FFI_ArrowSchema,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    /// Get the schema of a property
    pub get_property_schema: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCTableProvider,
            property: *const c_char,
            out: *mut FFI_ArrowSchema,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    /// Get a property value as an Arrow array.
    ///
    /// `get_column_default:<index>` requests the default for a zero-based decimal
    /// column index. It takes no arguments and returns one non-null Struct. An
    /// empty struct means no default. Otherwise the sole field has the column
    /// name and the literal's type, metadata and value (possibly null).
    /// Nonliteral defaults return EINVAL. Older providers report ENOTSUP or a
    /// Utf8 schema for unknown properties.
    pub get_property: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCTableProvider,
            property: *const c_char,
            args: *mut SedonaCExecutionPlanArgs,
            out: *mut FFI_ArrowArray,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    /// Perform a scan operation and return an execution plan
    ///
    /// The args parameter contains JSON-serialized scan arguments.
    /// Returns an execution plan that can be used to read the data.
    pub scan: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCTableProvider,
            args: *mut SedonaCExecutionPlanArgs,
            out: *mut SedonaCExecutionPlan,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    /// Perform an insert operation
    ///
    /// The args parameter contains `{"insert_op":"Append"}` (or `Overwrite` /
    /// `Replace`). The exec_plans field must contain exactly one plan providing
    /// rows to insert. The plan must be ready to execute when the callback is
    /// invoked, with any required physical optimization already applied.
    /// The input plan is borrowed for the duration of the callback.
    /// Implementations that retain it must use `with_property("clone")` and own
    /// the returned execution plan handle.
    /// Returns a plan ready to execute the insert.
    pub insert: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCTableProvider,
            args: *mut SedonaCExecutionPlanArgs,
            out: *mut SedonaCExecutionPlan,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    /// Perform an update operation
    ///
    /// The args parameter contains `{"assignment_columns":["col1", ...]}`.
    /// The exprs field must contain `assignment_columns.len()` borrowed assignment
    /// expressions in matching order, followed by zero or more borrowed filter
    /// expressions (empty filters update all rows).
    /// Returns a plan ready to execute the update (producing a single UInt64
    /// "count" column), or ENOTSUP if the table does not support updates.
    /// On error, out is untouched.
    pub update: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCTableProvider,
            args: *mut SedonaCExecutionPlanArgs,
            out: *mut SedonaCExecutionPlan,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    /// Perform a delete operation
    ///
    /// The args parameter may be empty (NULL/0) or an empty JSON object `{}`.
    /// The exprs field contains zero or more borrowed filter expressions
    /// (empty filters delete all rows).
    /// Returns a plan ready to execute the delete (producing a single UInt64
    /// "count" column), or ENOTSUP if the table does not support deletes.
    /// On error, out is untouched.
    pub delete_rows: Option<
        unsafe extern "C" fn(
            self_: *const SedonaCTableProvider,
            args: *mut SedonaCExecutionPlanArgs,
            out: *mut SedonaCExecutionPlan,
            err: *mut SedonaCError,
        ) -> c_int,
    >,

    pub reserved: *mut c_void,

    pub release: Option<unsafe extern "C" fn(self_: *mut SedonaCTableProvider)>,

    pub private_data: *mut c_void,
}

unsafe impl Send for SedonaCTableProvider {}
unsafe impl Sync for SedonaCTableProvider {}

impl Drop for SedonaCTableProvider {
    fn drop(&mut self) {
        if let Some(releaser) = self.release {
            unsafe { releaser(self) }
            self.release = None;
            self.private_data = null_mut();
        }
    }
}

/// Version two scalar kernel factory. See sedona_extension.h for the ABI contract.
#[derive(Default)]
#[repr(C)]
pub struct SedonaCScalarKernelV2 {
    pub get_property_schema: Option<
        unsafe extern "C" fn(
            *const Self,
            *const c_char,
            *mut FFI_ArrowSchema,
            *mut SedonaCError,
        ) -> c_int,
    >,
    pub get_property: Option<
        unsafe extern "C" fn(
            *const Self,
            *const c_char,
            *const c_char,
            *mut FFI_ArrowArray,
            *mut SedonaCError,
        ) -> c_int,
    >,
    pub new_impl: Option<
        unsafe extern "C" fn(
            *const Self,
            *const SedonaCConfigOptionsView,
            *mut SedonaCScalarKernelImpl,
            *mut SedonaCError,
        ) -> c_int,
    >,
    pub reserved: *mut c_void,
    pub release: Option<unsafe extern "C" fn(*mut Self)>,
    pub private_data: *mut c_void,
}
unsafe impl Send for SedonaCScalarKernelV2 {}
unsafe impl Sync for SedonaCScalarKernelV2 {}
impl Drop for SedonaCScalarKernelV2 {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            unsafe { release(self) };
        }
    }
}

/// Borrowed configuration, valid for the lifetime of the implementation using it.
#[derive(Default)]
#[repr(C)]
pub struct SedonaCConfigOptionsView {
    pub get_option: Option<
        unsafe extern "C" fn(
            *const Self,
            *const c_char,
            *mut FFI_ArrowSchema,
            *mut FFI_ArrowArray,
            *mut SedonaCError,
        ) -> c_int,
    >,
    pub get_option_object: Option<
        unsafe extern "C" fn(
            *const Self,
            *const c_char,
            c_int,
            *mut c_void,
            usize,
            *mut SedonaCError,
        ) -> c_int,
    >,
    pub reserved: *mut c_void,
    pub private_data: *const c_void,
}
