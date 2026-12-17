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

#ifndef SEDONA_EXTENSION_H
#define SEDONA_EXTENSION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Extra guard for versions of Arrow without the canonical guard
#ifndef ARROW_FLAG_DICTIONARY_ORDERED

#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
  // Array type description
  const char* format;
  const char* name;
  const char* metadata;
  int64_t flags;
  int64_t n_children;
  struct ArrowSchema** children;
  struct ArrowSchema* dictionary;

  // Release callback
  void (*release)(struct ArrowSchema*);
  // Opaque producer-specific data
  void* private_data;
};

struct ArrowArray {
  // Array data description
  int64_t length;
  int64_t null_count;
  int64_t offset;
  int64_t n_buffers;
  int64_t n_children;
  const void** buffers;
  struct ArrowArray** children;
  struct ArrowArray* dictionary;

  // Release callback
  void (*release)(struct ArrowArray*);
  // Opaque producer-specific data
  void* private_data;
};

#endif  // ARROW_C_DATA_INTERFACE

#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE

struct ArrowArrayStream {
  // Callback to get the stream type
  // (will be the same for all arrays in the stream).
  //
  // Return value: 0 if successful, an `errno`-compatible error code otherwise.
  //
  // If successful, the ArrowSchema must be released independently from the stream.
  int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema* out);

  // Callback to get the next array
  // (if no error and the array is released, the stream has ended)
  //
  // Return value: 0 if successful, an `errno`-compatible error code otherwise.
  //
  // If successful, the ArrowArray must be released independently from the stream.
  int (*get_next)(struct ArrowArrayStream*, struct ArrowArray* out);

  // Callback to get optional detailed error information.
  // This must only be called if the last stream operation failed
  // with a non-0 return code.
  //
  // Return value: pointer to a null-terminated character array describing
  // the last error, or NULL if no description is available.
  //
  // The returned pointer is only valid until the next operation on this stream
  // (including release).
  const char* (*get_last_error)(struct ArrowArrayStream*);

  // Release callback: release the stream's own resources.
  // Note that arrays returned by `get_next` must be individually released.
  void (*release)(struct ArrowArrayStream*);

  // Opaque producer-specific data
  void* private_data;
};

#endif  // ARROW_C_STREAM_INTERFACE
#endif  // ARROW_FLAG_DICTIONARY_ORDERED

#ifndef ARROW_C_DEVICE_DATA_INTERFACE
#define ARROW_C_DEVICE_DATA_INTERFACE

typedef int32_t ArrowDeviceType;
#define ARROW_DEVICE_CPU 1
#define ARROW_DEVICE_CUDA 2
#define ARROW_DEVICE_CUDA_HOST 3
#define ARROW_DEVICE_OPENCL 4
#define ARROW_DEVICE_VULKAN 7
#define ARROW_DEVICE_METAL 8
#define ARROW_DEVICE_VPI 9
#define ARROW_DEVICE_ROCM 10
#define ARROW_DEVICE_ROCM_HOST 11
#define ARROW_DEVICE_EXT_DEV 12
#define ARROW_DEVICE_CUDA_MANAGED 13
#define ARROW_DEVICE_ONEAPI 14
#define ARROW_DEVICE_WEBGPU 15
#define ARROW_DEVICE_HEXAGON 16

struct ArrowDeviceArray {
  struct ArrowArray array;
  int64_t device_id;
  ArrowDeviceType device_type;
  void* sync_event;
  int64_t reserved[3];
};

#endif  // ARROW_C_DEVICE_DATA_INTERFACE

#ifndef ARROW_C_ASYNC_STREAM_INTERFACE
#define ARROW_C_ASYNC_STREAM_INTERFACE

/// Experimental Arrow C async-device stream interface.
struct ArrowAsyncTask {
  int (*extract_data)(struct ArrowAsyncTask* self, struct ArrowDeviceArray* out);
  void* private_data;
};

struct ArrowAsyncProducer {
  ArrowDeviceType device_type;
  void (*request)(struct ArrowAsyncProducer* self, int64_t n);
  void (*cancel)(struct ArrowAsyncProducer* self);
  const char* additional_metadata;
  void* private_data;
};

struct ArrowAsyncDeviceStreamHandler {
  int (*on_schema)(struct ArrowAsyncDeviceStreamHandler* self,
                   struct ArrowSchema* stream_schema);
  int (*on_next_task)(struct ArrowAsyncDeviceStreamHandler* self,
                      struct ArrowAsyncTask* task, const char* metadata);
  void (*on_error)(struct ArrowAsyncDeviceStreamHandler* self, int code,
                   const char* message, const char* metadata);
  void (*release)(struct ArrowAsyncDeviceStreamHandler* self);
  struct ArrowAsyncProducer* producer;
  void* private_data;
};

#endif  // ARROW_C_ASYNC_STREAM_INTERFACE

/// \brief Simple ABI-stable scalar function implementation
///
/// This object is not thread safe: callers must take care to serialize
/// access to methods if an instance is shared across threads. In general,
/// constructing and initializing this structure should be sufficiently
/// cheap that it shouldn't need to be shared in this way.
///
/// Briefly, the SedonaCScalarKernelImpl is typically the stack-allocated
/// structure that is not thread safe and the SedonaCScalarKernel is the
/// value that lives in a registry (whose job it is to initialize implementations
/// on each stack that needs one).
struct SedonaCScalarKernelImpl {
  /// \brief Initialize the state of this instance and calculate a return type
  ///
  /// The init callback either computes a return ArrowSchema or initializes the
  /// return ArrowSchema to an explicitly released value to indicate that this
  /// implementation does not apply to the arguments passed. An implementation
  /// that does not apply to the arguments passed is not necessarily an error
  /// (there may be another implementation prepared to handle such a case).
  ///
  /// \param arg_types Argument types
  /// \param scalar_args An optional array of scalar arguments. The entire
  /// array may be null to indicate that none of the arguments are scalars, or
  /// individual items in the array may be NULL to indicate that a particular
  /// argument is not a scalar. Any non-NULL arrays must be of length 1.
  /// Implementations MAY take ownership over the elements of scalar_args but
  /// are not required to do so (i.e., caller must check if these elements were
  /// released, and must release them if needed).
  /// \param n_args Number of elements in the arg_types and/or scalar_args arrays.
  /// \param out Will be populated with the return type on success, or initialized
  /// to a released value if this implementation does not apply to the arguments
  /// passed.
  ///
  /// \return An errno-compatible error code, or zero on success.
  int (*init)(struct SedonaCScalarKernelImpl* self,
              const struct ArrowSchema* const* arg_types,
              struct ArrowArray* const* scalar_args, int64_t n_args,
              struct ArrowSchema* out);

  /// \brief Execute a single batch
  ///
  /// \param args Input arguments. Input must be length one (e.g., a scalar)
  /// or the size of the batch. Implementations must handle scalar or array
  /// inputs.
  /// \param n_args The number of pointers in args
  /// \param out Will be populated with the result on success.
  int (*execute)(struct SedonaCScalarKernelImpl* self, struct ArrowArray* const* args,
                 int64_t n_args, int64_t n_rows, struct ArrowArray* out);

  /// \brief Get the last error message
  ///
  /// The result is valid until the next call to a UDF method.
  const char* (*get_last_error)(struct SedonaCScalarKernelImpl* self);

  /// \brief Release this instance
  ///
  /// Implementations of this callback must set self->release to NULL.
  void (*release)(struct SedonaCScalarKernelImpl* self);

  /// \brief Opaque implementation-specific data
  void* private_data;
};

/// \brief Scalar function/kernel initializer
///
/// Usually a SedonaCScalarKernelImpl will be used to execute a single batch
/// (although it may be reused if a caller can serialize callback use). This
/// structure is a factory object that initializes such objects. The
/// SedonaCScalarKernel is designed to be thread-safe and live in a registry.
struct SedonaCScalarKernel {
  /// \brief Function name
  ///
  /// Optional function name. This is used to register the kernel with the
  /// appropriate function when passing this kernel across a boundary.
  const char* (*function_name)(const struct SedonaCScalarKernel* self);

  /// \brief Initialize a new implementation struct
  ///
  /// This callback is thread safe and may be called concurrently from any
  /// thread at any time (as long as this object is valid).
  void (*new_impl)(const struct SedonaCScalarKernel* self,
                   struct SedonaCScalarKernelImpl* out);

  /// \brief Release this instance
  ///
  /// Implementations of this callback must set self->release to NULL.
  void (*release)(struct SedonaCScalarKernel* self);

  /// \brief Opaque implementation-specific data
  void* private_data;
};

/// \brief Error information returned by FFI callbacks
///
/// This structure is written to by FFI callbacks on error. Callers may pass
/// uninitialized memory; the implementation uses ptr::write to avoid reading
/// the previous contents. However, for best practice, callers should
/// zero-initialize: `struct SedonaCError err = {0};`
struct SedonaCError {
  /// \brief A UTF-8 encoded error message
  ///
  /// May be NULL if err_len is 0. This string is not necessarily null
  /// terminated.
  const char* err;

  /// \brief The number of bytes pointed to be err.
  uint32_t err_len;

  /// \brief Reserved for future use. Must be 0.
  uint32_t reserved;

  /// \brief Release this instance
  ///
  /// Implementations of this callback must set self->release to NULL.
  void (*release)(struct SedonaCError* self);
};

/// \brief Borrowed configuration view
///
/// Provides read-only access to configuration options and extensions. All callbacks
/// are thread safe. The view and its private data remain valid until the receiving
/// kernel implementation is released.
struct SedonaCConfigOptionsView {
  /// \brief Get a configuration option
  ///
  /// key must be non-NULL, null-terminated UTF-8. Returns a nullable, length-one
  /// Arrow value for key together with its schema. ConfigOptions currently exposes
  /// values as Utf8 strings. A missing or unset key is returned as a null value.
  /// Successful outputs belong to the caller. Malformed arguments return EINVAL.
  /// On error, both outputs are untouched.
  int (*get_option)(const struct SedonaCConfigOptionsView* self, const char* key,
                    struct ArrowSchema* out_schema, struct ArrowArray* out,
                    struct SedonaCError* err);

  /// \brief Get a configuration option object
  ///
  /// key must be non-NULL, null-terminated UTF-8 and identifies the object (for
  /// example, "sedona.crs_engine"). object_type identifies an independently agreed
  /// output layout. No object type constants are currently defined. Object resources
  /// require their own documented lifetime and release rules; native Rust objects
  /// must never be passed directly through this interface.
  ///
  /// out_size_bytes is the size of the caller-provided output buffer. Unknown keys
  /// or unsupported types return ENOTSUP; malformed arguments return EINVAL. On
  /// error, out is untouched.
  int (*get_option_object)(const struct SedonaCConfigOptionsView* self, const char* key,
                           int object_type, void* out, size_t out_size_bytes,
                           struct SedonaCError* err);

  /// \brief Reserved for future use. Must be NULL.
  void* reserved;

  /// \brief Opaque implementation-specific data
  ///
  /// Borrowed for the lifetime of the receiving kernel implementation.
  const void* private_data;
};

/// \brief Extensible scalar kernel factory
///
/// Provides function-level properties and initializes scalar kernel implementations.
/// V1 remains ABI-compatible and independent. Callbacks accepting const self are
/// thread safe. A NULL release callback indicates an invalid instance.
struct SedonaCScalarKernelV2 {
  /// \brief Get the data type of a property
  ///
  /// The properties documented by get_property have a non-null Utf8 schema.
  /// Successful outputs belong to the caller. Unknown properties return ENOTSUP
  /// and leave out untouched.
  int (*get_property_schema)(const struct SedonaCScalarKernelV2* self,
                             const char* property, struct ArrowSchema* out,
                             struct SedonaCError* err);

  /// \brief Get a function-level property
  ///
  /// Arguments are borrowed, null-terminated UTF-8 JSON (NULL when unused).
  /// Each property returns one non-null Utf8 Arrow value containing JSON:
  /// - "function_name": string or null.
  /// - "volatility": "immutable", "stable", or "volatile".
  /// - "metadata_keys": array of unique strings (including an empty array).
  /// - "metadata": args is a JSON string key; result is a string.
  ///
  /// These declarations are stable for the factory lifetime and cached on import.
  /// All V2 overloads of a function must agree on volatility and the entire
  /// metadata map. Metadata is attached to the registered UDF for use by the planner.
  ///
  /// Successful outputs belong to the caller. Unknown properties or missing
  /// metadata keys return ENOTSUP; invalid arguments return EINVAL. On error,
  /// out is untouched.
  int (*get_property)(const struct SedonaCScalarKernelV2* self, const char* property,
                      const char* args, struct ArrowArray* out, struct SedonaCError* err);

  /// \brief Initialize a new implementation
  ///
  /// config may be NULL. Otherwise the caller keeps it valid through release of
  /// out, including all init/execute calls.
  /// On success out must be a valid independently owned implementation.
  /// The implementation uses the existing V1 init/execute protocol. The factory
  /// must copy any state needed after its own release into the implementation.
  ///
  /// Returns zero on success or an errno-compatible error code on failure.
  /// On error, out is untouched.
  int (*new_impl)(const struct SedonaCScalarKernelV2* self,
                  const struct SedonaCConfigOptionsView* config,
                  struct SedonaCScalarKernelImpl* out, struct SedonaCError* err);

  /// \brief Reserved for future use. Must be NULL.
  void* reserved;

  /// \brief Release this factory
  ///
  /// Implementations of this callback must set self->release to NULL.
  void (*release)(struct SedonaCScalarKernelV2* self);

  /// \brief Opaque implementation-specific data
  void* private_data;
};

/// \brief Non-owning view of an expression
///
/// This structure provides a read-only view into an expression without taking
/// ownership. The lifetime of this view is tied to the underlying expression
/// it references. The SedonaCExprView may be logical or physical...it is not
/// typically executed but inspected for the purposes of pruning. The primary
/// mechanism of recreating an expression is DataFusion Protobuf via the
/// "datafusion_expr_protobuf" (logical) and "datafusion_physical_expr_protobuf"
/// (physical) properties.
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
struct SedonaCExprView {
  /// \brief Get the data type of a property
  ///
  /// Unknown properties return ENOTSUP from both property callbacks.
  int (*get_property_schema)(const struct SedonaCExprView* self, const char* property,
                             struct ArrowSchema* out, struct SedonaCError* err);

  /// \brief Extract a serializable property from this expression
  ///
  /// This is used to implement PlanProperties and other values that can be
  /// easily retrieved and serialized. The data type associated with the out
  /// array may be retrieved with the get_property_schema callback.
  ///
  /// For either DataFusion protobuf property, args may contain a UTF-8 JSON
  /// object with the DataFusion major version as a decimal string (e.g.,
  /// {"version":"55"}). A producer returns EPROTONOSUPPORT unless the string
  /// matches its major version.
  /// With args_len == 0, the producer writes plain literal values. Versioned
  /// exports also omit literal field metadata unless the reader's major version
  /// supports it for that expression type.
  /// Requesters send their major version first. If get_property fails for
  /// any reason, they retry once with NULL, 0 for backwards compatibility.
  int (*get_property)(const struct SedonaCExprView* self, const char* property,
                      const uint8_t* args, size_t args_len, struct ArrowArray* out,
                      struct SedonaCError* err);

  /// \brief Reserved for future use. Must be NULL.
  void* reserved;

  /// \brief Opaque implementation-specific data
  ///
  /// A NULL value indicates this view is invalid and must not be used.
  void* private_data;
};

/// Forward declaration of the execution plan
struct SedonaCExecutionPlan;

/// \brief Arguments for execution plan and table provider operations
///
/// This structure is passed to methods that need JSON-serialized arguments,
/// optional execution plans, and/or expressions.
struct SedonaCExecutionPlanArgs {
  /// \brief JSON-serialized arguments
  const uint8_t* args;
  size_t args_len;

  /// \brief Optional array of borrowed execution plans
  ///
  /// These plans are valid only for the duration of the callback invocation.
  /// Call with_property(plan, "clone", ...) to retain a plan beyond the callback.
  const struct SedonaCExecutionPlan** exec_plans;
  size_t num_exec_plans;

  /// \brief Optional array of expression views
  ///
  /// These views are valid only for the duration of the callback invocation.
  const struct SedonaCExprView** exprs;
  size_t num_exprs;

  /// \brief Reserved for future use. Must be NULL.
  void* reserved;
};

/// \brief FFI interface for a physical execution operator
///
/// Before using this structure, the release callback MUST be checked.
/// Instances with a NULL release callback are not valid and must not be used.
///
/// Members that accept const* self must be thread safe.
struct SedonaCExecutionPlan {
  /// \brief Get the schema associated with the output of this plan
  ///
  /// Returns 0 on success, or an errno value on failure.
  int (*get_schema)(const struct SedonaCExecutionPlan* self, struct ArrowSchema* out,
                    struct SedonaCError* err);

  /// \brief Get the data type of a property
  ///
  /// Unknown properties return ENOTSUP from both property callbacks.
  int (*get_property_schema)(const struct SedonaCExecutionPlan* self,
                             const char* property, struct ArrowSchema* out,
                             struct SedonaCError* err);

  /// \brief Extract a serializable property from this plan
  ///
  /// This is used to implement PlanProperties and other values that can be
  /// easily retrieved and serialized. The data type associated with the out
  /// array may be retrieved with the get_property_schema callback.
  ///
  /// The "fetch" property takes no arguments and returns one non-null Utf8
  /// Arrow value containing JSON null (no fetch limit) or a non-negative
  /// integer (the current per-partition fetch limit). Older providers return
  /// ENOTSUP (or EINVAL) for unknown properties.
  int (*get_property)(const struct SedonaCExecutionPlan* self, const char* property,
                      struct SedonaCExecutionPlanArgs* args, struct ArrowArray* out,
                      struct SedonaCError* err);

  /// \brief Clone this plan based on information about a property
  ///
  /// The "clone" property returns a separately owned execution plan handle that
  /// shares the underlying immutable plan.
  ///
  /// The "fetch" property accepts JSON arguments {"fetch": null} or
  /// {"fetch": <non-negative integer>} in args and returns a separately owned
  /// execution plan handle with the requested per-partition fetch limit
  /// applied, leaving self unmodified. Returns ENOTSUP if the plan does not
  /// support fetch limits (or if the property is unknown) and EINVAL for
  /// invalid arguments. On error, out is untouched.
  int (*with_property)(const struct SedonaCExecutionPlan* self, const char* property,
                       struct SedonaCExecutionPlanArgs* args,
                       struct SedonaCExecutionPlan* out, struct SedonaCError* err);

  /// \brief Resolve a synchronous stream for one partition from this plan
  int (*execute)(const struct SedonaCExecutionPlan* self,
                 struct SedonaCExecutionPlanArgs* args, struct ArrowArrayStream* out,
                 struct SedonaCError* err);

  /// \brief Resolve an asynchronous stream for one partition from this plan
  ///
  /// `out` must point to a caller-supplied ArrowAsyncDeviceStreamHandler.
  /// Implementations may leave this callback NULL when async execution is not
  /// supported; callers must check it before use.
  int (*execute_async)(const struct SedonaCExecutionPlan* self,
                       struct SedonaCExecutionPlanArgs* args, void* out,
                       struct SedonaCError* err);

  /// \brief Reserved for future use (must be NULL).
  void* reserved;

  /// \brief Release this instance
  ///
  /// Implementations of this callback must set self->release to NULL.
  void (*release)(struct SedonaCExecutionPlan* self);

  /// \brief Opaque implementation-specific data
  void* private_data;
};

/// \brief ABI-stable table provider interface
///
/// This provides a minimal interface for importing a table provider
/// across an FFI boundary in a version-agnostic manner.
///
/// Before using this structure, the release callback MUST be checked.
/// Instances with a NULL release callback are not valid and must not be used.
///
/// Members that accept const* self must be thread safe.
struct SedonaCTableProvider {
  /// \brief Get the schema of this table provider
  ///
  /// Returns 0 on success, or an errno value on failure.
  int (*get_schema)(const struct SedonaCTableProvider* self, struct ArrowSchema* out,
                    struct SedonaCError* err);

  /// \brief Get the data type of a property
  ///
  /// Unknown properties return ENOTSUP from both property callbacks.
  int (*get_property_schema)(const struct SedonaCTableProvider* self,
                             const char* property, struct ArrowSchema* out,
                             struct SedonaCError* err);

  /// \brief Extract a serializable property from this table provider
  ///
  /// This is used to implement PlanProperties and other values that can be
  /// easily retrieved and serialized. The data type associated with the out
  /// array may be retrieved with the get_property_schema callback.
  ///
  /// get_column_default:<index> requests the default for a zero-based decimal
  /// column index. It takes no arguments and returns one non-null Struct. An
  /// empty struct means no default. Otherwise the sole field has the column
  /// name and the literal's type, metadata and value (possibly null).
  /// Nonliteral defaults return EINVAL. Older providers report ENOTSUP or a
  /// Utf8 schema for unknown properties.
  int (*get_property)(const struct SedonaCTableProvider* self, const char* property,
                      struct SedonaCExecutionPlanArgs* args, struct ArrowArray* out,
                      struct SedonaCError* err);

  /// \brief Perform a scan operation and return an execution plan
  ///
  /// The args parameter contains JSON-serialized scan arguments.
  /// Returns an execution plan that can be used to read the data.
  int (*scan)(const struct SedonaCTableProvider* self,
              struct SedonaCExecutionPlanArgs* args, struct SedonaCExecutionPlan* out,
              struct SedonaCError* err);

  /// \brief Perform an insert operation
  ///
  /// The args parameter contains {"insert_op":"Append"} (or "Overwrite" /
  /// "Replace"). The exec_plans field must contain exactly one plan providing
  /// rows to insert. The plan must be ready to execute when the callback is
  /// invoked, with any required physical optimization already applied.
  /// The input plan is borrowed for the duration of the callback.
  /// Implementations that retain it must use with_property(input, "clone", ...)
  /// and own the returned execution plan handle.
  /// Returns a plan ready to execute the insert.
  int (*insert)(const struct SedonaCTableProvider* self,
                struct SedonaCExecutionPlanArgs* args, struct SedonaCExecutionPlan* out,
                struct SedonaCError* err);

  /// \brief Perform an update operation
  ///
  /// The args parameter contains {"assignment_columns":["col1", ...]}.
  /// The exprs field must contain assignment_columns.len() borrowed assignment
  /// expressions in matching order, followed by zero or more borrowed filter
  /// expressions (empty filters update all rows).
  /// Returns a plan ready to execute the update (producing a single UInt64
  /// "count" column), or ENOTSUP if the table does not support updates.
  /// On error, out is untouched.
  int (*update)(const struct SedonaCTableProvider* self,
                struct SedonaCExecutionPlanArgs* args, struct SedonaCExecutionPlan* out,
                struct SedonaCError* err);

  /// \brief Perform a delete operation
  ///
  /// The args parameter may be empty (NULL/0) or an empty JSON object {}.
  /// The exprs field contains zero or more borrowed filter expressions
  /// (empty filters delete all rows).
  /// Returns a plan ready to execute the delete (producing a single UInt64
  /// "count" column), or ENOTSUP if the table does not support deletes.
  /// On error, out is untouched.
  int (*delete_rows)(const struct SedonaCTableProvider* self,
                     struct SedonaCExecutionPlanArgs* args,
                     struct SedonaCExecutionPlan* out, struct SedonaCError* err);

  /// \brief Reserved for future use. Must be NULL.
  void* reserved;

  /// \brief Release this instance
  ///
  /// Implementations of this callback must set self->release to NULL.
  void (*release)(struct SedonaCTableProvider* self);

  /// \brief Opaque implementation-specific data
  void* private_data;
};

/// \brief Catalog operations over full identifier paths.
///
/// Callbacks may block and must support concurrent calls. Property names are
/// UTF-8; identifiers and arguments are UTF-8 JSON. Strings are borrowed for the
/// duration of the call. All successful outputs transfer ownership to the caller.
struct SedonaCCatalogProviderList {
  /// Get a property's schema. name and list_identifiers are non-null Utf8.
  /// Unknown properties return ENOTSUP from both property callbacks.
  int (*get_property_schema)(const struct SedonaCCatalogProviderList* self,
                             const char* property, struct ArrowSchema* out,
                             struct SedonaCError* err);
  /// Get a JSON-encoded property. name returns the stable implementation name
  /// (e.g., "iceberg") as a JSON string and takes no arguments. It must be
  /// available without catalog I/O and is cached on import.
  /// list_identifiers accepts
  /// args: {"prefix": [...], "depth": null|integer}.
  /// Prefix matches exact components. Depth counts components after
  /// prefix, including the prefix itself at depth zero; null is unlimited.
  /// out: one non-null Utf8 Arrow value containing a JSON array of
  /// {"identifier": [...], "object_type": "catalog"|"schema"|"table"|"view"|"index"}.
  int (*get_property)(const struct SedonaCCatalogProviderList* self, const char* property,
                      const char* args, struct ArrowArray* out, struct SedonaCError* err);
  /// identifier: JSON array of literal components. Missing table: NULL release.
  int (*table)(const struct SedonaCCatalogProviderList* self, const char* identifier,
               struct SedonaCTableProvider* out, struct SedonaCError* err);
  /// args: {"identifier": [...], "options": {"object_type": ..., "mode":
  /// "create"|"create_or_ignore"|"replace", "temporary": bool, "external": bool,
  /// "definition": null|string}}. Missing options fields use their Rust defaults.
  /// A NULL input means no plan; otherwise move it and clear its release callback
  /// when taking ownership. out is required on success and defers the mutation
  /// (including existence/conflict checks) until execution. Return ENOTSUP if this
  /// catalog list cannot create the object: for a new top-level catalog (CREATE
  /// DATABASE), SedonaDB then offers it to the next registered catalog list.
  /// For a managed table with a query input, the input and returned writer
  /// must be ready to execute at their respective handoffs.
  int (*create_object)(const struct SedonaCCatalogProviderList* self, const char* args,
                       struct SedonaCExecutionPlan* input,
                       struct SedonaCExecutionPlan* out, struct SedonaCError* err);
  /// args: {"identifier": [...], "options": {"object_type": ..., "if_exists": bool,
  /// "cascade": bool, "purge": bool}}. Missing fields use their Rust defaults.
  /// out is required on success, including for DROP IF EXISTS.
  int (*drop_object)(const struct SedonaCCatalogProviderList* self, const char* args,
                     struct SedonaCExecutionPlan* out, struct SedonaCError* err);
  /// Reserved; must be NULL.
  void* reserved;
  /// Release the instance and set release to NULL.
  void (*release)(struct SedonaCCatalogProviderList* self);
  void* private_data;
};

#ifdef __cplusplus
}
#endif

#endif
