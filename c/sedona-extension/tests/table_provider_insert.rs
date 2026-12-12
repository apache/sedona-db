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

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arrow_array::ffi::FFI_ArrowArray;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{Int64Array, RecordBatch, UInt64Array};
use arrow_schema::ffi::FFI_ArrowSchema;
use arrow_schema::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_common::Result;
use sedona_common::SedonaOptions;
use sedona_extension::extension::{
    SedonaCError, SedonaCExecutionPlan, SedonaCExecutionPlanArgs, SedonaCTableProvider,
};
use sedona_extension::runtime::RuntimeHandle;
use sedona_extension::table_provider::{ExportedTableProvider, ImportedTableProvider};

struct OwnedCountingExec {
    inner: SedonaCExecutionPlan,
    sync_calls: Arc<AtomicUsize>,
    async_calls: Arc<AtomicUsize>,
}

impl OwnedCountingExec {
    fn into_ffi(self) -> SedonaCExecutionPlan {
        let has_execute = self.inner.execute.is_some();
        let has_execute_async = self.inner.execute_async.is_some();
        let boxed = Box::new(self);
        SedonaCExecutionPlan {
            get_schema: Some(owned_counting_get_schema),
            get_property_schema: Some(owned_counting_get_property_schema),
            get_property: Some(owned_counting_get_property),
            with_property: Some(owned_counting_with_property),
            execute: has_execute.then_some(owned_counting_execute),
            execute_async: has_execute_async.then_some(owned_counting_execute_async),
            reserved: null_mut(),
            release: Some(owned_counting_release),
            private_data: Box::into_raw(boxed) as *mut c_void,
        }
    }
}

unsafe extern "C" fn owned_counting_get_schema(
    self_: *const SedonaCExecutionPlan,
    out: *mut FFI_ArrowSchema,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const OwnedCountingExec);
    (state.inner.get_schema.unwrap())(&state.inner, out, err)
}

unsafe extern "C" fn owned_counting_get_property_schema(
    self_: *const SedonaCExecutionPlan,
    property: *const c_char,
    out: *mut FFI_ArrowSchema,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const OwnedCountingExec);
    (state.inner.get_property_schema.unwrap())(&state.inner, property, out, err)
}

unsafe extern "C" fn owned_counting_get_property(
    self_: *const SedonaCExecutionPlan,
    property: *const c_char,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut FFI_ArrowArray,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const OwnedCountingExec);
    (state.inner.get_property.unwrap())(&state.inner, property, args, out, err)
}

unsafe extern "C" fn owned_counting_with_property(
    self_: *const SedonaCExecutionPlan,
    property: *const c_char,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut SedonaCExecutionPlan,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const OwnedCountingExec);
    let mut cloned = SedonaCExecutionPlan::default();
    let code = (state.inner.with_property.unwrap())(&state.inner, property, args, &mut cloned, err);
    if code == 0 && !property.is_null() && CStr::from_ptr(property).to_str() == Ok("clone") {
        let wrapped = OwnedCountingExec {
            inner: cloned,
            sync_calls: state.sync_calls.clone(),
            async_calls: state.async_calls.clone(),
        }
        .into_ffi();
        std::ptr::write(out, wrapped);
    } else if code == 0 {
        std::ptr::write(out, cloned);
    }
    code
}

unsafe extern "C" fn owned_counting_execute(
    self_: *const SedonaCExecutionPlan,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut FFI_ArrowArrayStream,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const OwnedCountingExec);
    state.sync_calls.fetch_add(1, Ordering::SeqCst);
    (state.inner.execute.unwrap())(&state.inner, args, out, err)
}

unsafe extern "C" fn owned_counting_execute_async(
    self_: *const SedonaCExecutionPlan,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut c_void,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const OwnedCountingExec);
    state.async_calls.fetch_add(1, Ordering::SeqCst);
    (state.inner.execute_async.unwrap())(&state.inner, args, out, err)
}

unsafe extern "C" fn owned_counting_release(self_: *mut SedonaCExecutionPlan) {
    if !(*self_).private_data.is_null() {
        let _ = Box::from_raw((*self_).private_data as *mut OwnedCountingExec);
        (*self_).private_data = null_mut();
    }
    (*self_).release = None;
}

struct BorrowedCountingExec {
    inner: *const SedonaCExecutionPlan,
    sync_calls: Arc<AtomicUsize>,
    async_calls: Arc<AtomicUsize>,
}

unsafe extern "C" fn borrowed_counting_with_property(
    self_: *const SedonaCExecutionPlan,
    property: *const c_char,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut SedonaCExecutionPlan,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const BorrowedCountingExec);
    let inner = &*state.inner;
    let mut cloned = SedonaCExecutionPlan::default();
    let code = (inner.with_property.unwrap())(inner, property, args, &mut cloned, err);
    if code == 0 && !property.is_null() && CStr::from_ptr(property).to_str() == Ok("clone") {
        let wrapped = OwnedCountingExec {
            inner: cloned,
            sync_calls: state.sync_calls.clone(),
            async_calls: state.async_calls.clone(),
        }
        .into_ffi();
        std::ptr::write(out, wrapped);
    } else if code == 0 {
        std::ptr::write(out, cloned);
    }
    code
}

unsafe extern "C" fn borrowed_noop_release(self_: *mut SedonaCExecutionPlan) {
    (*self_).release = None;
}

struct CountingInsertTableProvider {
    inner: SedonaCTableProvider,
    sync_calls: Arc<AtomicUsize>,
    async_calls: Arc<AtomicUsize>,
}

fn wrap_insert_input_counter(
    inner: SedonaCTableProvider,
) -> (SedonaCTableProvider, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let sync_calls = Arc::new(AtomicUsize::new(0));
    let async_calls = Arc::new(AtomicUsize::new(0));
    let state = Box::new(CountingInsertTableProvider {
        inner,
        sync_calls: sync_calls.clone(),
        async_calls: async_calls.clone(),
    });
    let wrapped = SedonaCTableProvider {
        get_schema: Some(counting_provider_get_schema),
        get_property_schema: Some(counting_provider_get_property_schema),
        get_property: Some(counting_provider_get_property),
        scan: Some(counting_provider_scan),
        insert: Some(counting_provider_insert),
        update: None,
        delete_rows: None,
        reserved: null_mut(),
        release: Some(counting_provider_release),
        private_data: Box::into_raw(state) as *mut c_void,
    };
    (wrapped, sync_calls, async_calls)
}

unsafe extern "C" fn counting_provider_get_schema(
    self_: *const SedonaCTableProvider,
    out: *mut FFI_ArrowSchema,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const CountingInsertTableProvider);
    (state.inner.get_schema.unwrap())(&state.inner, out, err)
}

unsafe extern "C" fn counting_provider_get_property_schema(
    self_: *const SedonaCTableProvider,
    property: *const c_char,
    out: *mut FFI_ArrowSchema,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const CountingInsertTableProvider);
    (state.inner.get_property_schema.unwrap())(&state.inner, property, out, err)
}

unsafe extern "C" fn counting_provider_get_property(
    self_: *const SedonaCTableProvider,
    property: *const c_char,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut FFI_ArrowArray,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const CountingInsertTableProvider);
    (state.inner.get_property.unwrap())(&state.inner, property, args, out, err)
}

unsafe extern "C" fn counting_provider_scan(
    self_: *const SedonaCTableProvider,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut SedonaCExecutionPlan,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const CountingInsertTableProvider);
    let mut inner = SedonaCExecutionPlan::default();
    let code = (state.inner.scan.unwrap())(&state.inner, args, &mut inner, err);
    if code == 0 {
        let plan = OwnedCountingExec {
            inner,
            sync_calls: state.sync_calls.clone(),
            async_calls: state.async_calls.clone(),
        };
        std::ptr::write(out, plan.into_ffi());
    }
    code
}

unsafe extern "C" fn counting_provider_insert(
    self_: *const SedonaCTableProvider,
    args: *mut SedonaCExecutionPlanArgs,
    out: *mut SedonaCExecutionPlan,
    err: *mut SedonaCError,
) -> c_int {
    let state = &*((*self_).private_data as *const CountingInsertTableProvider);
    let args_ref = &*args;
    let orig_input = *args_ref.exec_plans;
    let mut borrowed_state = BorrowedCountingExec {
        inner: orig_input,
        sync_calls: state.sync_calls.clone(),
        async_calls: state.async_calls.clone(),
    };
    let spy_input = SedonaCExecutionPlan {
        get_schema: None,
        get_property_schema: None,
        get_property: None,
        with_property: Some(borrowed_counting_with_property),
        execute: None,
        execute_async: None,
        reserved: null_mut(),
        release: Some(borrowed_noop_release),
        private_data: (&mut borrowed_state as *mut BorrowedCountingExec).cast(),
    };
    let spy_ptrs = [&spy_input as *const SedonaCExecutionPlan];
    let mut spy_args = SedonaCExecutionPlanArgs {
        args: args_ref.args,
        args_len: args_ref.args_len,
        exec_plans: spy_ptrs.as_ptr(),
        num_exec_plans: spy_ptrs.len(),
        exprs: args_ref.exprs,
        num_exprs: args_ref.num_exprs,
        reserved: args_ref.reserved,
    };
    (state.inner.insert.unwrap())(&state.inner, &mut spy_args, out, err)
}

unsafe extern "C" fn counting_provider_release(self_: *mut SedonaCTableProvider) {
    if !(*self_).private_data.is_null() {
        let _ = Box::from_raw((*self_).private_data as *mut CountingInsertTableProvider);
        (*self_).private_data = null_mut();
    }
    (*self_).release = None;
}

fn runtime() -> Arc<RuntimeHandle> {
    Arc::new(RuntimeHandle::new(
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap(),
    ))
}

#[test]
fn imported_table_honors_session_mode_for_scan_and_insert() -> Result<()> {
    let runtime = runtime();
    runtime.block_on(async {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let table = Arc::new(MemTable::try_new(schema, vec![vec![]])?);
        let exported = ExportedTableProvider::new(
            table,
            Arc::new(SessionContext::new().state()),
            runtime.clone(),
        );
        let (provider, sync_calls, async_calls) = wrap_insert_input_counter(exported.into());
        // R and foreign catalogs import providers without an explicit mode.
        let imported = ImportedTableProvider::try_new(provider, runtime.clone())?;
        let config = SessionConfig::new().with_option_extension(SedonaOptions::default());
        let consumer = SessionContext::new_with_config(config);
        consumer.register_table("target", Arc::new(imported))?;

        for use_async in [false, true] {
            consumer
                .sql(&format!("SET sedona.ffi.use_async TO {use_async}"))
                .await?
                .collect()
                .await?;
            for query in ["SELECT id FROM target", "INSERT INTO target SELECT 1"] {
                consumer.sql(query).await?.collect().await?;
                let sync = sync_calls.swap(0, Ordering::SeqCst);
                let asynchronous = async_calls.swap(0, Ordering::SeqCst);
                assert_eq!(
                    (sync > 0, asynchronous > 0),
                    (!use_async, use_async),
                    "{query}"
                );
            }
        }
        Ok(())
    })
}

fn check_insert(select: &str, expected: &[i64], use_async: Option<bool>) -> Result<()> {
    let consumer_runtime = runtime();
    let producer_runtime = consumer_runtime.clone();
    consumer_runtime.block_on(async {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let target = Arc::new(MemTable::try_new(schema.clone(), vec![vec![]])?);
        let producer = SessionContext::new();
        producer.register_table("target", target.clone())?;
        let exported = ExportedTableProvider::new(
            target,
            Arc::new(producer.state()),
            producer_runtime.clone(),
        );
        let (ffi_provider, input_sync_calls, input_async_calls) =
            wrap_insert_input_counter(exported.into());
        let mut imported = ImportedTableProvider::try_new(ffi_provider, consumer_runtime.clone())?;
        if let Some(use_async) = use_async {
            imported = imported.with_async_execution(use_async);
        }
        let consumer =
            SessionContext::new_with_config(SessionConfig::new().with_target_partitions(2));
        consumer.register_table("target", Arc::new(imported))?;
        let partitions = [vec![1, 2, 3], vec![4, 5, 6]]
            .into_iter()
            .map(|values| {
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(values))])
                    .map(|batch| vec![batch])
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        consumer.register_table("source", Arc::new(MemTable::try_new(schema, partitions)?))?;

        let insert = consumer
            .sql(&format!("INSERT INTO target {select}"))
            .await?
            .create_physical_plan()
            .await?;
        // Planning must not modify the destination.
        let before = producer
            .sql("SELECT * FROM target")
            .await?
            .collect()
            .await?;
        assert_eq!(before.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);

        let counts = datafusion_physical_plan::collect(insert, consumer.task_ctx()).await?;
        assert_eq!(counts.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        let count = counts[0]
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(count.value(0), expected.len() as u64);
        let result = producer
            .sql("SELECT id FROM target ORDER BY id")
            .await?
            .collect()
            .await?;
        let actual: Vec<i64> = result
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(actual, expected, "{select}, async={use_async:?}");
        let sync_calls = input_sync_calls.load(Ordering::SeqCst);
        let async_calls = input_async_calls.load(Ordering::SeqCst);
        if use_async == Some(false) {
            assert!(
                sync_calls > 0 && async_calls == 0,
                "sync INSERT should read input via sync execute only (sync={sync_calls}, async={async_calls}) for {select}"
            );
        } else {
            assert!(
                async_calls > 0 && sync_calls == 0,
                "async/default INSERT should read input via execute_async only (sync={sync_calls}, async={async_calls}) for {select}"
            );
        }
        Ok(())
    })
}

#[test]
fn insert_into_select_all_partitions() -> Result<()> {
    for use_async in [None, Some(false), Some(true)] {
        check_insert("SELECT id FROM source", &[1, 2, 3, 4, 5, 6], use_async)?;
    }
    Ok(())
}

#[test]
fn insert_into_select_aggregate() -> Result<()> {
    for use_async in [None, Some(false), Some(true)] {
        check_insert("SELECT SUM(id) AS id FROM source", &[21], use_async)?;
    }
    Ok(())
}

#[test]
fn insert_into_select_zero_rows() -> Result<()> {
    for use_async in [None, Some(false), Some(true)] {
        check_insert("SELECT id FROM source WHERE id < 0", &[], use_async)?;
    }
    Ok(())
}

#[test]
fn insert_into_select_ordered_limit() -> Result<()> {
    for use_async in [None, Some(false), Some(true)] {
        check_insert(
            "SELECT id FROM source ORDER BY id DESC LIMIT 2",
            &[5, 6],
            use_async,
        )?;
    }
    Ok(())
}

#[test]
fn insert_into_large_multi_batch_input_small_and_zero_output_default_async() -> Result<()> {
    let consumer_runtime = runtime();
    let producer_runtime = consumer_runtime.clone();
    consumer_runtime.block_on(async {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)]));
        let mut partition_a = Vec::new();
        let mut partition_b = Vec::new();
        for batch_idx in 0..20i64 {
            let base = batch_idx * 100 + 1;
            let vals_a: Vec<i64> = (base..base + 50).collect();
            let vals_b: Vec<i64> = (base + 50..base + 100).collect();
            partition_a.push(RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int64Array::from(vals_a))],
            )?);
            partition_b.push(RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int64Array::from(vals_b))],
            )?);
        }

        // 1..=2000 -> sum = 2000 * 2001 / 2 = 2_001_000
        let cases: &[(&str, &[i64])] = &[
            ("SELECT SUM(id) AS id FROM source", &[2_001_000]),
            ("SELECT id FROM source WHERE id < 0", &[]),
        ];

        for &(select, expected) in cases {
            let target = Arc::new(MemTable::try_new(schema.clone(), vec![vec![]])?);
            let producer = SessionContext::new();
            producer.register_table("target", target.clone())?;
            let exported = ExportedTableProvider::new(
                target,
                Arc::new(producer.state()),
                producer_runtime.clone(),
            );
            // Default settings (async enabled without calling with_async_execution).
            let imported =
                ImportedTableProvider::try_new(exported.into(), consumer_runtime.clone())?;

            let consumer =
                SessionContext::new_with_config(SessionConfig::new().with_target_partitions(2));
            consumer.register_table("target", Arc::new(imported))?;
            consumer.register_table(
                "source",
                Arc::new(MemTable::try_new(
                    schema.clone(),
                    vec![partition_a.clone(), partition_b.clone()],
                )?),
            )?;

            let insert = consumer
                .sql(&format!("INSERT INTO target {select}"))
                .await?
                .create_physical_plan()
                .await?;
            let counts = datafusion_physical_plan::collect(insert, consumer.task_ctx()).await?;
            let count = counts[0]
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            assert_eq!(count.value(0), expected.len() as u64);

            let result = producer
                .sql("SELECT id FROM target ORDER BY id")
                .await?
                .collect()
                .await?;
            let actual: Vec<i64> = result
                .iter()
                .flat_map(|batch| {
                    batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            assert_eq!(actual, expected, "{select}");
        }
        Ok(())
    })
}

/// A provider whose insert planning needs another task on its producer runtime.
#[derive(Debug)]
struct SpawningInsertProvider {
    inner: MemTable,
    started: std::sync::Barrier,
    watchdog: tokio::sync::watch::Receiver<bool>,
}

#[async_trait::async_trait]
impl datafusion_catalog::TableProvider for SpawningInsertProvider {
    fn schema(&self) -> arrow_schema::SchemaRef {
        self.inner.schema()
    }

    fn table_type(&self) -> datafusion_expr::TableType {
        self.inner.table_type()
    }

    async fn scan(
        &self,
        state: &dyn datafusion_catalog::Session,
        projection: Option<&Vec<usize>>,
        filters: &[datafusion_expr::Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn datafusion_physical_plan::ExecutionPlan>> {
        self.inner.scan(state, projection, filters, limit).await
    }

    async fn insert_into(
        &self,
        state: &dyn datafusion_catalog::Session,
        input: Arc<dyn datafusion_physical_plan::ExecutionPlan>,
        insert_op: datafusion_expr::dml::InsertOp,
    ) -> Result<Arc<dyn datafusion_physical_plan::ExecutionPlan>> {
        // Both callbacks must be active before either starts waiting for a task.
        self.started.wait();
        let mut task = tokio::spawn(async {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        });
        let mut watchdog = self.watchdog.clone();
        tokio::select! {
            result = &mut task => result.unwrap(),
            _ = watchdog.changed() => {
                task.abort();
                return datafusion_common::exec_err!("Insert planning stalled until watchdog fired");
            }
        }
        self.inner.insert_into(state, input, insert_op).await
    }
}

fn check_insert_runtime(
    consumer_runtime: Arc<RuntimeHandle>,
    producer_runtime: Arc<RuntimeHandle>,
    concurrent_inserts: usize,
) -> Result<()> {
    use datafusion_catalog::TableProvider;
    use datafusion_expr::dml::InsertOp;
    use std::sync::mpsc;
    use std::time::Duration;

    // A Tokio timeout cannot rescue a runtime whose workers are all blocked.
    // Wake the provider from an OS thread so regressions fail instead of hanging.
    let (watchdog_tx, watchdog_rx) = tokio::sync::watch::channel(false);
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let watchdog = std::thread::spawn(move || {
        if matches!(
            done_rx.recv_timeout(Duration::from_secs(10)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ) {
            let _ = watchdog_tx.send(true);
        }
    });

    let result = consumer_runtime.block_on(async {
        let consumer = SessionContext::new();
        let input = consumer
            .sql("SELECT 1 AS id")
            .await?
            .create_physical_plan()
            .await?;
        let target = Arc::new(SpawningInsertProvider {
            inner: MemTable::try_new(input.schema(), vec![vec![]])?,
            started: std::sync::Barrier::new(concurrent_inserts),
            watchdog: watchdog_rx,
        });
        let producer = SessionContext::new();
        let exported =
            ExportedTableProvider::new(target, Arc::new(producer.state()), producer_runtime);
        let imported = Arc::new(ImportedTableProvider::try_new(
            exported.into(),
            consumer_runtime.clone(),
        )?);
        let mut inserts = Vec::new();
        for _ in 0..concurrent_inserts {
            let imported = imported.clone();
            let state = consumer.state();
            let input = input.clone();
            // Run planning on the workers, not on Runtime::block_on's caller.
            inserts.push(tokio::spawn(async move {
                imported.insert_into(&state, input, InsertOp::Append).await
            }));
        }
        // Join every insert even on failure so the watchdog can release both.
        let plans = futures::future::join_all(inserts).await;
        for plan in plans {
            let plan = plan.unwrap()?;
            let counts = datafusion_physical_plan::collect(plan, consumer.task_ctx()).await?;
            let count = counts[0]
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            assert_eq!(count.value(0), 1);
        }
        Ok(())
    });
    drop(done_tx);
    watchdog.join().unwrap();
    result
}

#[test]
fn insert_planning_keeps_tokio_workers_available() -> Result<()> {
    let runtime = Arc::new(RuntimeHandle::new(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap(),
    ));
    check_insert_runtime(runtime.clone(), runtime, 2)
}

#[test]
fn insert_planning_drives_current_thread_producer() -> Result<()> {
    check_insert_runtime(runtime(), runtime(), 1)
}
