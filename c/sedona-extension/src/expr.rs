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
    ffi::c_int,
    fmt::{Debug, Display},
    os::raw::{c_char, c_void},
    ptr::null_mut,
    sync::Arc,
};

use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow_schema::{DataType, Field, Schema};
use datafusion_common::Result;
use datafusion_execution::{
    config::SessionConfig, runtime_env::RuntimeEnv, FunctionRegistry, TaskContext,
};
use datafusion_expr::{AggregateUDF, Expr, HigherOrderUDF, ScalarUDF, WindowUDF};
use datafusion_physical_expr::PhysicalExpr;
#[cfg(feature = "protobuf")]
use sedona_common::DATAFUSION_PROTO_MAJOR_VERSION;
use sedona_common::{sedona_internal_datafusion_err, sedona_internal_err};

pub use sedona_expr::placeholder_udf::{
    PlaceholderRegistry, PlaceholderUDAF, PlaceholderUDF, PlaceholderUDWF,
};

use crate::{
    extension::{SedonaCError, SedonaCExprView},
    set_ffi_error,
    utils::{
        call_get_property_impl, call_get_property_schema_impl, cstr_from_ptr_or_empty,
        PropertyValue, ERRNO_OK,
    },
};

#[cfg(feature = "protobuf")]
mod protobuf_export;

/// Wrapper around a [datafusion_expr::Expr] that can be exported across FFI.
pub struct ExportedExprView<'a> {
    expr: &'a Expr,
}

impl<'a> Debug for ExportedExprView<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportedExprView")
            .field("expr", &self.expr)
            .finish()
    }
}

impl<'a> ExportedExprView<'a> {
    /// Create a new ExportedExprView from a reference to a datafusion Expr.
    ///
    /// The returned view is valid only as long as the referenced Expr remains alive.
    pub fn new(expr: &'a Expr) -> Self {
        Self { expr }
    }

    /// Get the inner expression reference.
    pub fn expr(&self) -> &Expr {
        self.expr
    }

    /// Get a FFI-compatible view of this expression.
    ///
    /// The returned [SedonaCExprView] is valid only as long as this ExportedExprView
    /// remains alive. The caller must ensure they do not use the FFI view after
    /// this object is dropped.
    pub fn as_ffi_view(&self) -> SedonaCExprView {
        SedonaCExprView {
            get_property_schema: Some(c_expr_get_property_schema),
            get_property: Some(c_expr_get_property),
            reserved: null_mut(),
            private_data: self as *const ExportedExprView as *const c_void,
        }
    }

    fn get_property(
        &self,
        property: &str,
        literals: LiteralEncoding,
    ) -> Result<PropertyValue, String> {
        #[cfg(not(feature = "protobuf"))]
        let _ = literals;
        match property {
            "debug_string" => Ok(PropertyValue::String(format!("{:?}", self.expr))),
            "display_string" => Ok(PropertyValue::String(format!("{}", self.expr))),
            #[cfg(feature = "protobuf")]
            "datafusion_expr_protobuf" => protobuf_export::logical_bytes(self.expr, literals)
                .map(PropertyValue::Binary)
                .map_err(|e| format!("Failed to serialize expression to protobuf: {}", e)),
            _ => Err(format!("Unknown property: {}", property)),
        }
    }

    /// Returns the data type for a given property name.
    fn get_property_data_type(property: &str) -> DataType {
        match property {
            "debug_string" | "display_string" => DataType::Utf8,
            "datafusion_expr_protobuf" => DataType::Binary,
            _ => DataType::Utf8, // Default to Utf8 for unknown properties
        }
    }
}

impl<'a> From<&'a Expr> for ExportedExprView<'a> {
    fn from(expr: &'a Expr) -> Self {
        Self::new(expr)
    }
}

/// Wrapper around a physical DataFusion expression that can be exported across FFI.
pub struct ExportedPhysicalExprView<'a> {
    expr: &'a Arc<dyn PhysicalExpr>,
}

impl<'a> ExportedPhysicalExprView<'a> {
    /// Create a view over a physical expression.
    pub fn new(expr: &'a Arc<dyn PhysicalExpr>) -> Self {
        Self { expr }
    }

    /// Get the inner physical expression.
    pub fn expr(&self) -> &Arc<dyn PhysicalExpr> {
        self.expr
    }

    /// Get an FFI-compatible view of this physical expression.
    pub fn as_ffi_view(&self) -> SedonaCExprView {
        SedonaCExprView {
            get_property_schema: Some(c_physical_expr_get_property_schema),
            get_property: Some(c_physical_expr_get_property),
            reserved: null_mut(),
            private_data: self as *const ExportedPhysicalExprView as *const c_void,
        }
    }

    fn get_property(
        &self,
        property: &str,
        literals: LiteralEncoding,
    ) -> Result<PropertyValue, String> {
        #[cfg(not(feature = "protobuf"))]
        let _ = literals;
        match property {
            "debug_string" => Ok(PropertyValue::String(format!("{:?}", self.expr))),
            "display_string" => Ok(PropertyValue::String(format!("{}", self.expr))),
            #[cfg(feature = "protobuf")]
            "datafusion_physical_expr_protobuf" => {
                protobuf_export::physical_bytes(self.expr, literals)
                    .map(PropertyValue::Binary)
                    .map_err(|e| format!("Failed to serialize physical expression: {e}"))
            }
            _ => Err(format!("Unknown property: {property}")),
        }
    }

    fn get_property_data_type(property: &str) -> DataType {
        match property {
            "debug_string" | "display_string" => DataType::Utf8,
            "datafusion_physical_expr_protobuf" => DataType::Binary,
            _ => DataType::Utf8,
        }
    }
}

impl<'a> From<&'a Arc<dyn PhysicalExpr>> for ExportedPhysicalExprView<'a> {
    fn from(expr: &'a Arc<dyn PhysicalExpr>) -> Self {
        Self::new(expr)
    }
}

#[cfg(feature = "protobuf")]
#[derive(serde::Deserialize)]
struct ProtobufArgs {
    version: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LiteralEncoding {
    Plain,
    #[cfg(feature = "protobuf")]
    Native,
}

#[cfg(feature = "protobuf")]
impl LiteralEncoding {
    fn for_reader(property: &str, major: &str) -> Self {
        // DataFusion 56 introduced physical literal_with_metadata. No released
        // major supports the proposed logical variant (DataFusion PR #27971).
        if property == "datafusion_physical_expr_protobuf"
            && major.parse::<u64>().is_ok_and(|major| major >= 56)
        {
            Self::Native
        } else {
            Self::Plain
        }
    }
}

unsafe fn check_expr_property_args(
    property: &str,
    args: *const u8,
    args_len: usize,
    err: *mut SedonaCError,
) -> Result<LiteralEncoding, c_int> {
    if args_len == 0 {
        return Ok(LiteralEncoding::Plain);
    }

    #[cfg(feature = "protobuf")]
    if matches!(
        property,
        "datafusion_expr_protobuf" | "datafusion_physical_expr_protobuf"
    ) {
        if args.is_null() {
            set_ffi_error!(err, "Missing protobuf arguments");
            return Err(libc::EINVAL);
        }
        let bytes = std::slice::from_raw_parts(args, args_len);
        return match serde_json::from_slice::<ProtobufArgs>(bytes) {
            Ok(args) if args.version == DATAFUSION_PROTO_MAJOR_VERSION => {
                Ok(LiteralEncoding::for_reader(property, &args.version))
            }
            Ok(_) => {
                set_ffi_error!(
                    err,
                    "Protobuf expression requires DataFusion major version {}",
                    DATAFUSION_PROTO_MAJOR_VERSION
                );
                Err(libc::EPROTONOSUPPORT)
            }
            Err(e) => {
                set_ffi_error!(err, "Invalid protobuf arguments: {}", e);
                Err(libc::EINVAL)
            }
        };
    }

    #[cfg(not(feature = "protobuf"))]
    let _ = args;
    set_ffi_error!(err, "{} does not accept arguments", property);
    Err(libc::EINVAL)
}

unsafe extern "C" fn c_physical_expr_get_property_schema(
    _self_: *const SedonaCExprView,
    property: *const c_char,
    out: *mut FFI_ArrowSchema,
    err: *mut SedonaCError,
) -> c_int {
    let property_name = cstr_from_ptr_or_empty(property);
    if !matches!(property_name.as_ref(), "debug_string" | "display_string")
        && !(cfg!(feature = "protobuf") && property_name == "datafusion_physical_expr_protobuf")
    {
        set_ffi_error!(err, "Unknown property: {}", property_name);
        return libc::ENOTSUP;
    }
    debug_assert!(!out.is_null(), "out pointer is null");
    let property_str = cstr_from_ptr_or_empty(property);
    let field = Field::new(
        "value",
        ExportedPhysicalExprView::get_property_data_type(&property_str),
        false,
    );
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

unsafe extern "C" fn c_physical_expr_get_property(
    self_: *const SedonaCExprView,
    property: *const c_char,
    args: *const u8,
    args_len: usize,
    out: *mut FFI_ArrowArray,
    err: *mut SedonaCError,
) -> c_int {
    let property_name = cstr_from_ptr_or_empty(property);
    if !matches!(property_name.as_ref(), "debug_string" | "display_string")
        && !(cfg!(feature = "protobuf") && property_name == "datafusion_physical_expr_protobuf")
    {
        set_ffi_error!(err, "Unknown property: {}", property_name);
        return libc::ENOTSUP;
    }
    debug_assert!(!self_.is_null(), "self pointer is null");
    debug_assert!(!out.is_null(), "out pointer is null");
    let literals = match check_expr_property_args(&property_name, args, args_len, err) {
        Ok(literals) => literals,
        Err(code) => return code,
    };

    let self_ref = &*self_;
    debug_assert!(!self_ref.private_data.is_null(), "private_data is null");
    let exported = &*(self_ref.private_data as *const ExportedPhysicalExprView);
    match exported.get_property(&property_name, literals) {
        Ok(value) => {
            std::ptr::write(out, value.into_ffi_array());
            ERRNO_OK
        }
        Err(e) => {
            set_ffi_error!(err, "{}", e);
            libc::EINVAL
        }
    }
}

unsafe extern "C" fn c_expr_get_property_schema(
    _self_: *const SedonaCExprView,
    property: *const c_char,
    out: *mut FFI_ArrowSchema,
    err: *mut SedonaCError,
) -> c_int {
    let property_name = cstr_from_ptr_or_empty(property);
    if !matches!(property_name.as_ref(), "debug_string" | "display_string")
        && !(cfg!(feature = "protobuf") && property_name == "datafusion_expr_protobuf")
    {
        set_ffi_error!(err, "Unknown property: {}", property_name);
        return libc::ENOTSUP;
    }
    debug_assert!(!out.is_null(), "out pointer is null");
    let property_str = cstr_from_ptr_or_empty(property);
    let data_type = ExportedExprView::get_property_data_type(&property_str);
    let field = Field::new("value", data_type, false);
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

unsafe extern "C" fn c_expr_get_property(
    self_: *const SedonaCExprView,
    property: *const c_char,
    args: *const u8,
    args_len: usize,
    out: *mut FFI_ArrowArray,
    err: *mut SedonaCError,
) -> c_int {
    let property_name = cstr_from_ptr_or_empty(property);
    if !matches!(property_name.as_ref(), "debug_string" | "display_string")
        && !(cfg!(feature = "protobuf") && property_name == "datafusion_expr_protobuf")
    {
        set_ffi_error!(err, "Unknown property: {}", property_name);
        return libc::ENOTSUP;
    }
    debug_assert!(!self_.is_null(), "self pointer is null");
    debug_assert!(!out.is_null(), "out pointer is null");

    let literals = match check_expr_property_args(&property_name, args, args_len, err) {
        Ok(literals) => literals,
        Err(code) => return code,
    };

    let self_ref = &*self_;
    debug_assert!(!self_ref.private_data.is_null(), "private_data is null");
    let exported = &*(self_ref.private_data as *const ExportedExprView);

    match exported.get_property(&property_name, literals) {
        Ok(value) => {
            let ffi_array = value.into_ffi_array();
            std::ptr::write(out, ffi_array);
            ERRNO_OK
        }
        Err(e) => {
            set_ffi_error!(err, "{}", e);
            libc::EINVAL
        }
    }
}

/// A borrowed expression view that can be used across an FFI boundary.
///
/// This wraps a reference to a [SedonaCExprView] and provides `Debug` and `Display`
/// implementations by querying properties from the FFI interface.
///
/// The lifetime `'a` represents the lifetime of the underlying expression that
/// this view references. The view must not be used after the underlying expression
/// is dropped.
pub struct ImportedExprView<'a> {
    inner: &'a SedonaCExprView,
}

impl<'a> Debug for ImportedExprView<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Ok(debug_str) = get_expr_view_string_property(self.inner, "debug_string") {
            f.debug_struct("ImportedExprView")
                .field("inner", &debug_str)
                .finish()
        } else {
            f.debug_struct("ImportedExprView").finish()
        }
    }
}

impl<'a> Display for ImportedExprView<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Ok(display_str) = get_expr_view_string_property(self.inner, "display_string") {
            write!(f, "{}", display_str)
        } else {
            write!(f, "ImportedExprView")
        }
    }
}

impl<'a> ImportedExprView<'a> {
    /// Create a new ImportedExprView from a SedonaCExprView reference.
    ///
    /// Returns an error if the SedonaCExprView does not have a valid private_data pointer.
    pub fn try_new(inner: &'a SedonaCExprView) -> Result<Self> {
        if inner.private_data.is_null() {
            return sedona_internal_err!("SedonaCExprView has null private_data (invalid view)");
        }
        Ok(Self { inner })
    }

    /// Import this expression as a logical [Expr]
    ///
    /// This recreates a [Expr] object, using a registry to recreate function implementations.
    /// If a registry is not provided, functions are replaced with [PlaceholderUDF] that may be
    /// replaced (e.g., using an optimizer rule or locally implemented replacement), inspected
    /// by parsing functions (e.g., to calculate pruning), or ignored (e.g., for table providers
    /// that do not support any filters).
    pub fn to_expr(&self, registry: Option<&dyn FunctionRegistry>) -> Result<Expr> {
        #[cfg(feature = "protobuf")]
        {
            use datafusion_proto::{logical_plan::from_proto::parse_expr, protobuf};
            use prost::Message;

            let bytes = self.get_bytes_property("datafusion_expr_protobuf")?;
            let context = match registry {
                Some(registry) => task_context_from_registry(registry)?,
                None => TaskContext::default(),
            };
            let protobuf = protobuf::LogicalExprNode::decode(bytes.as_slice()).map_err(|e| {
                sedona_internal_datafusion_err!("Error decoding expr as protobuf: {e}")
            })?;
            parse_expr(&protobuf, &context, &PlaceholderLogicalExtensionCodec).map_err(|e| {
                sedona_internal_datafusion_err!("Error parsing protobuf into Expr: {e}")
            })
        }

        #[cfg(not(feature = "protobuf"))]
        {
            sedona_internal_err!("sedona-expression not built with protobuf enabled")
        }
    }

    /// Import this expression as a physical [`PhysicalExpr`].
    ///
    /// `input_schema` is used by DataFusion to restore expression types and coercions. When no
    /// registry is provided, unresolved scalar functions become [`PlaceholderUDF`] instances.
    pub fn to_physical_expr(
        &self,
        input_schema: &Schema,
        registry: Option<&dyn FunctionRegistry>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        #[cfg(feature = "protobuf")]
        {
            use datafusion_proto::{physical_plan::from_proto::parse_physical_expr, protobuf};
            use prost::Message;

            let bytes = self.get_bytes_property("datafusion_physical_expr_protobuf")?;
            let context = match registry {
                Some(registry) => task_context_from_registry(registry)?,
                None => TaskContext::default(),
            };
            let protobuf = protobuf::PhysicalExprNode::decode(bytes.as_slice()).map_err(|e| {
                sedona_internal_datafusion_err!("Error decoding physical expr as protobuf: {e}")
            })?;
            parse_physical_expr(
                &protobuf,
                &context,
                input_schema,
                &PlaceholderPhysicalExtensionCodec,
            )
            .map_err(|e| {
                sedona_internal_datafusion_err!("Error parsing protobuf into PhysicalExpr: {e}")
            })
        }

        #[cfg(not(feature = "protobuf"))]
        {
            let _ = (input_schema, registry);
            sedona_internal_err!("sedona-expression not built with protobuf enabled")
        }
    }

    /// Get a string property from this expression view.
    pub fn get_string_property(&self, property: &str) -> Result<String> {
        get_expr_view_string_property(self.inner, property)
    }

    /// Get a binary property from this expression view.
    pub fn get_bytes_property(&self, property: &str) -> Result<Vec<u8>> {
        get_expr_view_bytes_property(self.inner, property)
    }
}

/// Protobuf codec that preserves unresolved functions as non-executable placeholders.
#[cfg(feature = "protobuf")]
#[derive(Debug)]
struct PlaceholderLogicalExtensionCodec;

#[cfg(feature = "protobuf")]
#[derive(Debug)]
struct PlaceholderPhysicalExtensionCodec;

#[cfg(feature = "protobuf")]
impl datafusion_proto::physical_plan::PhysicalExtensionCodec for PlaceholderPhysicalExtensionCodec {
    fn try_decode(
        &self,
        _buf: &[u8],
        _inputs: &[Arc<dyn datafusion_physical_plan::ExecutionPlan>],
        _ctx: &TaskContext,
        _proto_converter: &dyn datafusion_proto::physical_plan::PhysicalProtoConverterExtension,
    ) -> Result<Arc<dyn datafusion_physical_plan::ExecutionPlan>> {
        sedona_internal_err!(
            "Physical plan extensions are not supported when importing expressions"
        )
    }

    fn try_encode(
        &self,
        _node: Arc<dyn datafusion_physical_plan::ExecutionPlan>,
        _buf: &mut Vec<u8>,
        _proto_converter: &dyn datafusion_proto::physical_plan::PhysicalProtoConverterExtension,
    ) -> Result<()> {
        sedona_internal_err!(
            "Physical plan extensions are not supported when exporting expressions"
        )
    }

    fn try_decode_udf(&self, name: &str, _buf: &[u8]) -> Result<Arc<ScalarUDF>> {
        PlaceholderRegistry.udf(name)
    }

    fn try_decode_udaf(&self, name: &str, _buf: &[u8]) -> Result<Arc<AggregateUDF>> {
        PlaceholderRegistry.udaf(name)
    }

    fn try_decode_udwf(&self, name: &str, _buf: &[u8]) -> Result<Arc<WindowUDF>> {
        PlaceholderRegistry.udwf(name)
    }
}

#[cfg(feature = "protobuf")]
impl datafusion_proto::logical_plan::LogicalExtensionCodec for PlaceholderLogicalExtensionCodec {
    fn try_decode(
        &self,
        _buf: &[u8],
        _inputs: &[datafusion_expr::LogicalPlan],
        _ctx: &TaskContext,
    ) -> Result<datafusion_expr::logical_plan::Extension> {
        sedona_internal_err!("Logical plan extensions are not supported when importing expressions")
    }

    fn try_encode(
        &self,
        _node: &datafusion_expr::logical_plan::Extension,
        _buf: &mut Vec<u8>,
    ) -> Result<()> {
        sedona_internal_err!("Logical plan extensions are not supported when importing expressions")
    }

    fn try_decode_table_provider(
        &self,
        _buf: &[u8],
        _table_ref: &datafusion_common::TableReference,
        _schema: arrow_schema::SchemaRef,
        _ctx: &TaskContext,
    ) -> Result<Arc<dyn datafusion_catalog::TableProvider>> {
        sedona_internal_err!("Table providers are not supported when importing expressions")
    }

    fn try_encode_table_provider(
        &self,
        _table_ref: &datafusion_common::TableReference,
        _node: Arc<dyn datafusion_catalog::TableProvider>,
        _buf: &mut Vec<u8>,
    ) -> Result<()> {
        sedona_internal_err!("Table providers are not supported when importing expressions")
    }

    fn try_decode_udf(&self, name: &str, _buf: &[u8]) -> Result<Arc<ScalarUDF>> {
        PlaceholderRegistry.udf(name)
    }

    fn try_decode_udaf(&self, name: &str, _buf: &[u8]) -> Result<Arc<AggregateUDF>> {
        PlaceholderRegistry.udaf(name)
    }

    fn try_decode_udwf(&self, name: &str, _buf: &[u8]) -> Result<Arc<WindowUDF>> {
        PlaceholderRegistry.udwf(name)
    }
}

#[cfg(feature = "protobuf")]
fn task_context_from_registry(registry: &dyn FunctionRegistry) -> Result<TaskContext> {
    let scalar_functions: HashMap<String, Arc<ScalarUDF>> = registry
        .udfs()
        .into_iter()
        .map(|name| registry.udf(&name).map(|function| (name, function)))
        .collect::<Result<_>>()?;
    let higher_order_functions: HashMap<String, Arc<HigherOrderUDF>> = registry
        .higher_order_function_names()
        .into_iter()
        .map(|name| {
            registry
                .higher_order_function(&name)
                .map(|function| (name, function))
        })
        .collect::<Result<_>>()?;
    let aggregate_functions: HashMap<String, Arc<AggregateUDF>> = registry
        .udafs()
        .into_iter()
        .map(|name| registry.udaf(&name).map(|function| (name, function)))
        .collect::<Result<_>>()?;
    let window_functions: HashMap<String, Arc<WindowUDF>> = registry
        .udwfs()
        .into_iter()
        .map(|name| registry.udwf(&name).map(|function| (name, function)))
        .collect::<Result<_>>()?;

    Ok(TaskContext::new(
        None,
        "sedona-extension-expression-import".to_string(),
        SessionConfig::new(),
        scalar_functions,
        higher_order_functions,
        aggregate_functions,
        window_functions,
        Arc::new(RuntimeEnv::default()),
    ))
}

/// Get a string property from a [SedonaCExprView].
pub fn get_expr_view_string_property(expr: &SedonaCExprView, property: &str) -> Result<String> {
    let bytes = get_expr_view_bytes_property(expr, property)?;
    String::from_utf8(bytes)
        .map_err(|e| sedona_internal_datafusion_err!("Invalid UTF-8 in '{}': {}", property, e))
}

/// Get a binary property from a [SedonaCExprView].
pub fn get_expr_view_bytes_property(expr: &SedonaCExprView, property: &str) -> Result<Vec<u8>> {
    let Some(get_property) = expr.get_property else {
        return sedona_internal_err!("SedonaCExprView does not have get_property");
    };

    call_get_property_impl(
        property,
        "SedonaCExprView",
        |name, out, err| unsafe {
            #[cfg(feature = "protobuf")]
            if matches!(
                property,
                "datafusion_expr_protobuf" | "datafusion_physical_expr_protobuf"
            ) {
                static ARGS: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
                    serde_json::json!({ "version": DATAFUSION_PROTO_MAJOR_VERSION }).to_string()
                });
                let mut versioned_out = FFI_ArrowArray::empty();
                let mut versioned_err = SedonaCError::default();
                let code = get_property(
                    expr,
                    name,
                    ARGS.as_ptr(),
                    ARGS.len(),
                    &mut versioned_out,
                    &mut versioned_err,
                );
                if code == ERRNO_OK {
                    *out = versioned_out;
                    return ERRNO_OK;
                }
                // Retry without a version to allow legacy protobuf exchange.
            }
            get_property(expr, name, std::ptr::null(), 0, out, err)
        },
        || get_expr_view_property_data_type(expr, property),
    )
}

/// Get the data type for a property from a [SedonaCExprView].
fn get_expr_view_property_data_type(expr: &SedonaCExprView, property: &str) -> Result<DataType> {
    let Some(get_property_schema) = expr.get_property_schema else {
        return Ok(DataType::Utf8);
    };

    call_get_property_schema_impl(property, |prop, schema, err| unsafe {
        get_property_schema(expr, prop, schema, err)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_expr::col;

    #[test]
    fn unknown_properties_return_enotsup() {
        let logical = col("x");
        let physical = Arc::new(datafusion_physical_expr::expressions::Column::new("x", 0))
            as Arc<dyn PhysicalExpr>;
        let logical_export = ExportedExprView::new(&logical);
        let physical_export = ExportedPhysicalExprView::new(&physical);
        for raw in [logical_export.as_ffi_view(), physical_export.as_ffi_view()] {
            let mut schema = FFI_ArrowSchema::empty();
            let mut array = FFI_ArrowArray::empty();
            let mut err = SedonaCError::default();
            unsafe {
                assert_eq!(
                    raw.get_property_schema.unwrap()(
                        &raw,
                        c"unknown".as_ptr(),
                        &mut schema,
                        &mut err
                    ),
                    libc::ENOTSUP
                );
                assert_eq!(
                    raw.get_property.unwrap()(
                        &raw,
                        c"unknown".as_ptr(),
                        std::ptr::null(),
                        0,
                        &mut array,
                        &mut err
                    ),
                    libc::ENOTSUP
                );
            }
        }
    }

    #[test]
    fn test_expr_view_debug_string() {
        let expr = col("test_column");
        let exported = ExportedExprView::new(&expr);
        let view = exported.as_ffi_view();
        let imported = ImportedExprView::try_new(&view).unwrap();

        let debug_str = imported.get_string_property("debug_string").unwrap();
        assert_eq!(debug_str, format!("{:?}", expr));
    }

    #[test]
    fn test_expr_view_display_string() {
        let expr = col("test_column");
        let exported = ExportedExprView::new(&expr);
        let view = exported.as_ffi_view();
        let imported = ImportedExprView::try_new(&view).unwrap();

        let display_str = imported.get_string_property("display_string").unwrap();
        assert_eq!(display_str, format!("{}", expr));
    }

    #[test]
    fn test_expr_view_debug_impl() {
        let expr = col("my_col");
        let exported = ExportedExprView::new(&expr);
        let view = exported.as_ffi_view();
        let imported = ImportedExprView::try_new(&view).unwrap();

        let debug_output = format!("{:?}", imported);
        assert!(debug_output.contains("ImportedExprView"));
        assert!(debug_output.contains("my_col"));
    }

    #[test]
    fn test_expr_view_display_impl() {
        let expr = col("my_col");
        let exported = ExportedExprView::new(&expr);
        let view = exported.as_ffi_view();
        let imported = ImportedExprView::try_new(&view).unwrap();

        let display_output = format!("{}", imported);
        assert_eq!(display_output, "my_col");
    }

    #[test]
    fn test_expr_view_unknown_property_error() {
        let expr = col("test");
        let exported = ExportedExprView::new(&expr);
        let view = exported.as_ffi_view();
        let imported = ImportedExprView::try_new(&view).unwrap();

        let result = imported.get_string_property("nonexistent_property");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Unknown property"));
    }

    #[test]
    fn test_physical_expr_view_properties_and_formatting() {
        use datafusion_physical_expr::expressions::Column;

        let expr = Arc::new(Column::new("physical_col", 0)) as Arc<dyn PhysicalExpr>;
        let exported = ExportedPhysicalExprView::new(&expr);
        let view = exported.as_ffi_view();
        let imported = ImportedExprView::try_new(&view).unwrap();

        assert_eq!(
            imported.get_string_property("debug_string").unwrap(),
            format!("{expr:?}")
        );
        assert_eq!(
            imported.get_string_property("display_string").unwrap(),
            format!("{expr}")
        );

        let debug_output = format!("{imported:?}");
        assert!(debug_output.contains("ImportedExprView"));
        assert!(debug_output.contains("physical_col"));
        assert_eq!(format!("{imported}"), format!("{expr}"));

        let error = imported
            .get_string_property("nonexistent_property")
            .unwrap_err();
        assert!(error.to_string().contains("Unknown property"));
    }

    #[test]
    fn test_expr_view_with_null_private_data_fails() {
        let invalid_view = SedonaCExprView::default();
        let result = ImportedExprView::try_new(&invalid_view);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("null private_data"));
    }

    #[cfg(feature = "protobuf")]
    fn request_bytes(
        view: &SedonaCExprView,
        property: &std::ffi::CStr,
        args: Option<&[u8]>,
    ) -> Result<Vec<u8>, (c_int, String)> {
        let mut array = FFI_ArrowArray::empty();
        let mut err = SedonaCError::default();
        let code = unsafe {
            view.get_property.unwrap()(
                view,
                property.as_ptr(),
                args.map_or(std::ptr::null(), |a| a.as_ptr()),
                args.map_or(0, |a| a.len()),
                &mut array,
                &mut err,
            )
        };
        if code == ERRNO_OK {
            Ok(crate::utils::parse_ffi_array_to_bytes(array, &DataType::Binary).unwrap())
        } else {
            Err((code, err.to_string()))
        }
    }

    #[cfg(feature = "protobuf")]
    #[test]
    fn protobuf_producers_require_a_matching_major_when_supplied() {
        use datafusion_physical_expr::expressions::Column;

        let logical = col("x");
        let physical = Arc::new(Column::new("x", 0)) as Arc<dyn PhysicalExpr>;
        let logical_view = ExportedExprView::new(&logical);
        let physical_view = ExportedPhysicalExprView::new(&physical);
        for (view, property) in [
            (logical_view.as_ffi_view(), c"datafusion_expr_protobuf"),
            (
                physical_view.as_ffi_view(),
                c"datafusion_physical_expr_protobuf",
            ),
        ] {
            let request = |args: Option<&[u8]>| request_bytes(&view, property, args);

            let major = DATAFUSION_PROTO_MAJOR_VERSION;
            let exact = serde_json::json!({ "version": major }).to_string();
            assert_eq!(
                request(Some(exact.as_bytes())).unwrap(),
                request(None).unwrap()
            );
            let next_major = (major.parse::<u64>().unwrap() + 1).to_string();
            for unsupported in [next_major.as_str(), datafusion::DATAFUSION_VERSION] {
                let mismatch = serde_json::json!({ "version": unsupported }).to_string();
                let (code, message) = request(Some(mismatch.as_bytes())).unwrap_err();
                assert_eq!(code, libc::EPROTONOSUPPORT);
                assert!(message.contains(major));
            }
            assert_eq!(
                request(Some(br#"{"version":42}"#)).unwrap_err().0,
                libc::EINVAL
            );
        }
    }

    #[cfg(feature = "protobuf")]
    #[test]
    fn protobuf_exports_nested_literals_for_the_reader() {
        use datafusion_common::{metadata::FieldMetadata, ScalarValue};
        use datafusion_physical_expr::expressions::{IsNullExpr, Literal};
        use datafusion_proto::physical_plan::to_proto::serialize_physical_expr;
        use prost::Message;

        let metadata = FieldMetadata::from(HashMap::from([("key".into(), "value".into())]));
        let scalar = ScalarValue::Int32(Some(7));
        let logical = Expr::Literal(scalar.clone(), Some(metadata.clone())).is_null();
        let literal = Literal::new_with_metadata(scalar, Some(metadata));
        let annotated = Arc::new(IsNullExpr::new(Arc::new(literal))) as Arc<dyn PhysicalExpr>;

        // protoc with DataFusion 54.1's schema: is_null_expr { expr { literal { int32_value: 7 } } }
        let plain_logical = [0x32, 0x06, 0x0a, 0x04, 0x1a, 0x02, 0x30, 0x07];
        let plain_physical = [0x2a, 0x06, 0x0a, 0x04, 0x12, 0x02, 0x30, 0x07];
        let logical_view = ExportedExprView::new(&logical);
        let physical_view = ExportedPhysicalExprView::new(&annotated);
        let major = DATAFUSION_PROTO_MAJOR_VERSION;
        let versioned = serde_json::json!({"version": major}).to_string();
        for args in [None, Some(versioned.as_bytes())] {
            let logical_bytes = request_bytes(
                &logical_view.as_ffi_view(),
                c"datafusion_expr_protobuf",
                args,
            )
            .unwrap();
            assert_eq!(logical_bytes, plain_logical);

            let bytes = request_bytes(
                &physical_view.as_ffi_view(),
                c"datafusion_physical_expr_protobuf",
                args,
            )
            .unwrap();
            if args.is_some() && major.parse::<u64>().unwrap() >= 56 {
                let native =
                    serialize_physical_expr(&annotated, &PlaceholderPhysicalExtensionCodec)
                        .unwrap();
                assert_eq!(bytes, native.encode_to_vec());
                assert_ne!(bytes, plain_physical);
            } else {
                assert_eq!(bytes, plain_physical);
            }
        }
        assert_eq!(
            LiteralEncoding::for_reader("datafusion_physical_expr_protobuf", "56"),
            LiteralEncoding::Native
        );
        assert_eq!(
            LiteralEncoding::for_reader("datafusion_expr_protobuf", "56"),
            LiteralEncoding::Plain
        );
    }

    #[cfg(feature = "protobuf")]
    #[test]
    fn protobuf_requester_retries_failed_requests_without_a_version() {
        use datafusion_physical_expr::expressions::Column;

        struct Producer {
            view: SedonaCExprView,
            versioned_status: c_int,
            requests: std::cell::RefCell<Vec<Option<Vec<u8>>>>,
        }

        unsafe extern "C" fn get_property(
            view: *const SedonaCExprView,
            property: *const c_char,
            args: *const u8,
            args_len: usize,
            out: *mut FFI_ArrowArray,
            err: *mut SedonaCError,
        ) -> c_int {
            let producer = &*((*view).private_data as *const Producer);
            let request =
                (!args.is_null()).then(|| std::slice::from_raw_parts(args, args_len).to_vec());
            producer.requests.borrow_mut().push(request);
            if args_len != 0 && producer.versioned_status != ERRNO_OK {
                return producer.versioned_status;
            }
            producer.view.get_property.unwrap()(&producer.view, property, args, args_len, out, err)
        }

        let logical = col("x");
        let physical = Arc::new(Column::new("x", 0)) as Arc<dyn PhysicalExpr>;
        let logical_view = ExportedExprView::new(&logical);
        let physical_view = ExportedPhysicalExprView::new(&physical);
        for is_physical in [false, true] {
            for status in [ERRNO_OK, libc::EINVAL, libc::EPROTONOSUPPORT] {
                let producer = Producer {
                    view: if is_physical {
                        physical_view.as_ffi_view()
                    } else {
                        logical_view.as_ffi_view()
                    },
                    versioned_status: status,
                    requests: Default::default(),
                };
                let view = SedonaCExprView {
                    get_property: Some(get_property),
                    get_property_schema: producer.view.get_property_schema,
                    private_data: std::ptr::from_ref(&producer).cast(),
                    ..Default::default()
                };
                let imported = ImportedExprView::try_new(&view).unwrap();
                let result = if is_physical {
                    let schema = Schema::new(vec![Field::new("x", DataType::Int32, false)]);
                    imported
                        .to_physical_expr(&schema, None)
                        .map(|expr| expr.to_string())
                } else {
                    imported.to_expr(None).map(|expr| expr.to_string())
                };
                let requests = producer.requests.into_inner();
                let args: serde_json::Value =
                    serde_json::from_slice(requests[0].as_ref().unwrap()).unwrap();
                let (major, _) = datafusion::DATAFUSION_VERSION.split_once('.').unwrap();
                assert_eq!(args, serde_json::json!({ "version": major }));
                if status == ERRNO_OK {
                    assert_eq!(requests.len(), 1);
                } else {
                    assert_eq!(&requests[1..], &[None]);
                }
                assert_eq!(
                    result.unwrap(),
                    if is_physical {
                        physical.to_string()
                    } else {
                        logical.to_string()
                    }
                );
            }
        }
    }

    #[cfg(feature = "protobuf")]
    #[test]
    fn test_expr_view_protobuf_roundtrip() {
        use datafusion_expr::lit;

        // Create a simple expression: col("x") > 5
        let expr = col("x").gt(lit(5i32));
        let exported = ExportedExprView::new(&expr);
        let view = exported.as_ffi_view();
        let imported = ImportedExprView::try_new(&view).unwrap();

        // Verify we can deserialize it back to an equivalent expression
        let decoded = imported.to_expr(None).unwrap();
        assert_eq!(format!("{}", expr), format!("{}", decoded));
    }

    #[cfg(feature = "protobuf")]
    #[test]
    fn test_expr_view_function_becomes_placeholder_udf() {
        use datafusion_expr::{lit, ScalarUDF};

        // Create a function that won't exist in PlaceholderRegistry
        let test_udf = ScalarUDF::new_from_impl(PlaceholderUDF::new("my_custom_func"));
        let expr = test_udf.call(vec![col("x"), lit(42i32)]);

        let exported = ExportedExprView::new(&expr);
        let view = exported.as_ffi_view();
        let imported = ImportedExprView::try_new(&view).unwrap();

        // Deserialize - the function should come back as a PlaceholderUDF
        let decoded = imported.to_expr(None).unwrap();

        // Verify it's a scalar function with the right name
        match &decoded {
            Expr::ScalarFunction(func) => {
                assert_eq!(func.name(), "my_custom_func");
                // Verify it's actually a PlaceholderUDF
                let udf_impl = func.func.inner();
                assert!(
                    udf_impl.downcast_ref::<PlaceholderUDF>().is_some(),
                    "Expected PlaceholderUDF, got {:?}",
                    udf_impl
                );
            }
            other => panic!("Expected ScalarFunction, got {:?}", other),
        }
    }

    #[cfg(feature = "protobuf")]
    #[test]
    fn test_physical_expr_view_protobuf_roundtrip() {
        use datafusion_common::ScalarValue;
        use datafusion_expr::Operator;
        use datafusion_physical_expr::expressions::{BinaryExpr, Column, Literal};

        let schema = Schema::new(vec![Field::new("x", DataType::Int32, false)]);
        let column = Arc::new(Column::new("x", 0)) as Arc<dyn PhysicalExpr>;
        let literal = Arc::new(Literal::new(ScalarValue::Int32(Some(5)))) as Arc<dyn PhysicalExpr>;
        let expr =
            Arc::new(BinaryExpr::new(column, Operator::Gt, literal)) as Arc<dyn PhysicalExpr>;
        let exported = ExportedPhysicalExprView::new(&expr);
        let view = exported.as_ffi_view();
        let imported = ImportedExprView::try_new(&view).unwrap();

        let decoded = imported.to_physical_expr(&schema, None).unwrap();
        assert_eq!(format!("{expr}"), format!("{decoded}"));
        assert_eq!(
            imported.get_string_property("display_string").unwrap(),
            format!("{expr}")
        );
    }

    #[cfg(feature = "protobuf")]
    #[test]
    fn serialized_covers_uses_intersection_pruning() {
        use datafusion_common::config::ConfigOptions;
        use datafusion_physical_expr::expressions::{Column, Literal};
        use datafusion_physical_expr::ScalarFunctionExpr;
        use sedona_expr::spatial_filter::{SpatialFilter, SpatialFilterFactory};
        use sedona_schema::datatypes::WKB_GEOGRAPHY;
        use sedona_testing::create::create_scalar;

        let field = WKB_GEOGRAPHY.to_storage_field("g", true).unwrap();
        let metadata = Some(field.metadata().into());
        let schema = Schema::new(vec![field]);
        let value = create_scalar(Some("LINESTRING (179 0, 180 0)"), &WKB_GEOGRAPHY);
        let udf = Arc::new(ScalarUDF::new_from_impl(PlaceholderUDF::new("st_covers")));
        let logical = udf.call(vec![
            col("g"),
            Expr::Literal(value.clone(), metadata.clone()),
        ]);
        let physical: Arc<dyn PhysicalExpr> = Arc::new(ScalarFunctionExpr::new(
            "st_covers",
            udf,
            vec![
                Arc::new(Column::new("g", 0)),
                Arc::new(Literal::new_with_metadata(value, metadata)),
            ],
            Arc::new(Field::new("", DataType::Boolean, true)),
            Arc::new(ConfigOptions::default()),
        ));

        let logical_export = ExportedExprView::new(&logical);
        let logical_view = logical_export.as_ffi_view();
        let logical = ImportedExprView::try_new(&logical_view)
            .unwrap()
            .to_expr(None)
            .unwrap();
        let physical_export = ExportedPhysicalExprView::new(&physical);
        let physical_view = physical_export.as_ffi_view();
        let physical = ImportedExprView::try_new(&physical_view)
            .unwrap()
            .to_physical_expr(&schema, None)
            .unwrap();

        let factory = SpatialFilterFactory::default();
        for filter in [
            factory.try_from_logical_expr(&logical).unwrap(),
            factory.try_from_expr(&physical, &schema).unwrap(),
        ] {
            assert!(matches!(filter, SpatialFilter::Intersects(_, _)));
        }
    }

    #[cfg(feature = "protobuf")]
    #[test]
    fn test_physical_expr_view_function_becomes_placeholder_udf() {
        use datafusion_common::{config::ConfigOptions, ScalarValue};
        use datafusion_physical_expr::expressions::{Column, Literal};
        use datafusion_physical_expr::ScalarFunctionExpr;

        let schema = Schema::new(vec![Field::new("x", DataType::Int32, false)]);
        let test_udf = Arc::new(ScalarUDF::new_from_impl(PlaceholderUDF::new(
            "my_physical_func",
        )));
        let args = vec![
            Arc::new(Column::new("x", 0)) as Arc<dyn PhysicalExpr>,
            Arc::new(Literal::new(ScalarValue::Int32(Some(42)))) as Arc<dyn PhysicalExpr>,
        ];
        let expr = Arc::new(ScalarFunctionExpr::new(
            "my_physical_func",
            test_udf,
            args,
            Arc::new(Field::new("", DataType::Null, true)),
            Arc::new(ConfigOptions::default()),
        )) as Arc<dyn PhysicalExpr>;
        let exported = ExportedPhysicalExprView::new(&expr);
        let view = exported.as_ffi_view();
        let imported = ImportedExprView::try_new(&view).unwrap();

        let decoded = imported.to_physical_expr(&schema, None).unwrap();
        let function = decoded
            .downcast_ref::<ScalarFunctionExpr>()
            .expect("expected ScalarFunctionExpr");
        assert_eq!(function.name(), "my_physical_func");
        assert!(
            function
                .fun()
                .inner()
                .downcast_ref::<PlaceholderUDF>()
                .is_some(),
            "expected PlaceholderUDF"
        );
    }
}
