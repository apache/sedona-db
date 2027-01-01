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

use std::collections::HashMap;
use std::fmt;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow_array::{Array, BooleanArray, Int64Array, RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::arrow::compute;
use datafusion::datasource::MemTable;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_catalog::{Session, TableProvider};
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::{exec_err, DFSchema, DataFusionError, Result};
use datafusion_execution::{SendableRecordBatchStream, TaskContext};
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_expr::{
    ColumnarValue, Expr, ScalarUDF, ScalarUDFImpl, Signature, TableType, Volatility,
};
use datafusion_physical_expr::{create_physical_expr, EquivalenceProperties, PhysicalExpr};
use datafusion_physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
};
use sedona_common::SedonaOptions;
use sedona_extension::expr::ExportedExprView;
use sedona_extension::extension::{
    SedonaCError, SedonaCExecutionPlan, SedonaCExecutionPlanArgs, SedonaCExprView,
    SedonaCTableProvider,
};
use sedona_extension::runtime::RuntimeHandle;
use sedona_extension::table_provider::{ExportedTableProvider, ImportedTableProvider};

fn runtime() -> Arc<RuntimeHandle> {
    Arc::new(RuntimeHandle::new(
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap(),
    ))
}

fn count_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new(
        "count",
        DataType::UInt64,
        false,
    )]))
}

fn sample_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
        Field::new("label", DataType::Utf8, false),
    ]))
}

fn sample_batch(rows: &[(i64, i64, &str)]) -> Result<RecordBatch> {
    let ids: Vec<i64> = rows.iter().map(|r| r.0).collect();
    let vals: Vec<i64> = rows.iter().map(|r| r.1).collect();
    let labels: Vec<&str> = rows.iter().map(|r| r.2).collect();
    Ok(RecordBatch::try_new(
        sample_schema(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Int64Array::from(vals)),
            Arc::new(StringArray::from(labels)),
        ],
    )?)
}

fn read_rows(batches: &[RecordBatch]) -> Vec<(i64, i64, String)> {
    let mut rows = Vec::new();
    for batch in batches {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let vals = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let labels = batch
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            rows.push((ids.value(i), vals.value(i), labels.value(i).to_string()));
        }
    }
    rows.sort_by_key(|r| r.0);
    rows
}

fn eval_filter_mask(
    batch: &RecordBatch,
    filters: &[Expr],
    execution_props: &datafusion_expr::execution_props::ExecutionProps,
) -> Result<Vec<bool>> {
    let df_schema = DFSchema::try_from(batch.schema())?;
    let planning_ctx = PhysicalPlanningContext::default();
    let mut mask = vec![true; batch.num_rows()];
    for filter in filters {
        let phys = create_physical_expr(filter, &df_schema, execution_props, &planning_ctx)?;
        let array = phys.evaluate(batch)?.into_array(batch.num_rows())?;
        let bools = array
            .as_any()
            .downcast_ref::<BooleanArray>()
            .ok_or_else(|| {
                DataFusionError::Execution("Filter did not evaluate to boolean".into())
            })?;
        for (i, slot) in mask.iter_mut().enumerate() {
            *slot = *slot && !bools.is_null(i) && bools.value(i);
        }
    }
    Ok(mask)
}

#[derive(Debug)]
struct MutableTableProvider {
    schema: SchemaRef,
    batches: Arc<Mutex<Vec<RecordBatch>>>,
}

impl MutableTableProvider {
    fn new(initial: RecordBatch) -> Self {
        Self {
            schema: initial.schema(),
            batches: Arc::new(Mutex::new(vec![initial])),
        }
    }

    fn snapshot(&self) -> Vec<(i64, i64, String)> {
        let guard = self.batches.lock().unwrap();
        read_rows(&guard)
    }
}

#[async_trait]
impl TableProvider for MutableTableProvider {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let batches = self.batches.lock().unwrap().clone();
        let mem = MemTable::try_new(self.schema.clone(), vec![batches])?;
        mem.scan(state, projection, filters, limit).await
    }

    async fn update(
        &self,
        state: &dyn Session,
        assignments: Vec<(String, Expr)>,
        filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(MutableMutationExec::new(
            self.schema.clone(),
            self.batches.clone(),
            MutationKind::Update {
                assignments,
                filters,
            },
            state.execution_props().clone(),
        )))
    }

    async fn delete_from(
        &self,
        state: &dyn Session,
        filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(MutableMutationExec::new(
            self.schema.clone(),
            self.batches.clone(),
            MutationKind::Delete { filters },
            state.execution_props().clone(),
        )))
    }
}

#[derive(Debug, Clone)]
enum MutationKind {
    Update {
        assignments: Vec<(String, Expr)>,
        filters: Vec<Expr>,
    },
    Delete {
        filters: Vec<Expr>,
    },
}

#[derive(Debug)]
struct MutableMutationExec {
    table_schema: SchemaRef,
    batches: Arc<Mutex<Vec<RecordBatch>>>,
    kind: MutationKind,
    execution_props: datafusion_expr::execution_props::ExecutionProps,
    properties: Arc<PlanProperties>,
}

impl MutableMutationExec {
    fn new(
        table_schema: SchemaRef,
        batches: Arc<Mutex<Vec<RecordBatch>>>,
        kind: MutationKind,
        execution_props: datafusion_expr::execution_props::ExecutionProps,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(count_schema()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            table_schema,
            batches,
            kind,
            execution_props,
            properties,
        }
    }
}

impl DisplayAs for MutableMutationExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MutableMutationExec")
    }
}

impl ExecutionPlan for MutableMutationExec {
    fn name(&self) -> &str {
        "MutableMutationExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return exec_err!("MutableMutationExec expects no children");
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return exec_err!("Invalid partition {partition}");
        }
        let table_schema = self.table_schema.clone();
        let batches = self.batches.clone();
        let kind = self.kind.clone();
        let execution_props = self.execution_props.clone();

        let stream = futures::stream::once(async move {
            let mut guard = batches.lock().unwrap();
            let mut affected: u64 = 0;
            let mut updated_batches = Vec::with_capacity(guard.len());

            match kind {
                MutationKind::Delete { filters } => {
                    for batch in guard.iter() {
                        let mask = eval_filter_mask(batch, &filters, &execution_props)?;
                        let keep: BooleanArray = mask.iter().map(|m| Some(!*m)).collect();
                        affected += mask.iter().filter(|&&m| m).count() as u64;
                        let filtered = compute::filter_record_batch(batch, &keep)?;
                        if filtered.num_rows() > 0 {
                            updated_batches.push(filtered);
                        }
                    }
                }
                MutationKind::Update {
                    assignments,
                    filters,
                } => {
                    let assign_map: HashMap<String, Expr> = assignments.into_iter().collect();
                    let df_schema = DFSchema::try_from(table_schema.clone())?;
                    let planning_ctx = PhysicalPlanningContext::default();
                    for batch in guard.iter() {
                        let mask = eval_filter_mask(batch, &filters, &execution_props)?;
                        affected += mask.iter().filter(|&&m| m).count() as u64;
                        let mask_arr: BooleanArray = mask.iter().map(|&m| Some(m)).collect();
                        let mut new_cols = Vec::with_capacity(table_schema.fields().len());
                        for (idx, field) in table_schema.fields().iter().enumerate() {
                            let orig = batch.column(idx);
                            if let Some(expr) = assign_map.get(field.name()) {
                                let phys = create_physical_expr(
                                    expr,
                                    &df_schema,
                                    &execution_props,
                                    &planning_ctx,
                                )?;
                                let evaluated =
                                    phys.evaluate(batch)?.into_array(batch.num_rows())?;
                                let merged =
                                    compute::kernels::zip::zip(&mask_arr, &evaluated, orig)?;
                                new_cols.push(merged);
                            } else {
                                new_cols.push(orig.clone());
                            }
                        }
                        updated_batches.push(RecordBatch::try_new(table_schema.clone(), new_cols)?);
                    }
                }
            }

            *guard = updated_batches;
            let count_batch = RecordBatch::try_new(
                count_schema(),
                vec![Arc::new(UInt64Array::from(vec![affected]))],
            )?;
            Ok(count_batch)
        });

        Ok(Box::pin(RecordBatchStreamAdapter::new(
            count_schema(),
            stream,
        )))
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct ConsumerOnlyUdf {
    signature: Signature,
}

impl ConsumerOnlyUdf {
    fn new() -> Self {
        Self {
            signature: Signature::exact(vec![DataType::Int64], Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for ConsumerOnlyUdf {
    fn name(&self) -> &str {
        "consumer_only_fn"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn invoke_with_args(&self, args: datafusion_expr::ScalarFunctionArgs) -> Result<ColumnarValue> {
        Ok(args.args[0].clone())
    }
}

#[test]
fn update_and_delete_roundtrip_sync_and_async() -> Result<()> {
    for use_async in [false, true] {
        let rt = runtime();
        rt.block_on(async {
            let initial = sample_batch(&[(1, 10, "a"), (2, 20, "b"), (3, 30, "c")])?;
            let provider = Arc::new(MutableTableProvider::new(initial));
            let producer = SessionContext::new();
            let exported = ExportedTableProvider::new(
                provider.clone(),
                Arc::new(producer.state()),
                rt.clone(),
            );
            let imported = ImportedTableProvider::try_new(exported.into(), rt.clone())?
                .with_async_execution(use_async);

            let config = SessionConfig::new().with_option_extension(SedonaOptions::default());
            let consumer = SessionContext::new_with_config(config);
            consumer.register_table("target", Arc::new(imported))?;
            consumer
                .sql(&format!("SET sedona.ffi.use_async TO {use_async}"))
                .await?
                .collect()
                .await?;

            // Planning UPDATE must not mutate the table before execution.
            // Use multiple WHERE predicates to exercise splitting assignments from multiple filters.
            let update_plan = consumer
                .sql("UPDATE target SET val = val + 5, label = 'hi' WHERE id >= 2 AND val < 100")
                .await?
                .create_physical_plan()
                .await?;
            assert_eq!(
                provider.snapshot(),
                vec![
                    (1, 10, "a".to_string()),
                    (2, 20, "b".to_string()),
                    (3, 30, "c".to_string()),
                ]
            );

            let counts =
                datafusion_physical_plan::collect(update_plan, consumer.task_ctx()).await?;
            let updated_count = counts[0]
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .value(0);
            assert_eq!(updated_count, 2, "use_async={use_async}");
            assert_eq!(
                provider.snapshot(),
                vec![
                    (1, 10, "a".to_string()),
                    (2, 25, "hi".to_string()),
                    (3, 35, "hi".to_string()),
                ]
            );

            // UPDATE with no WHERE clause updates all rows.
            let counts = consumer
                .sql("UPDATE target SET val = 0")
                .await?
                .collect()
                .await?;
            assert_eq!(
                counts[0]
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .value(0),
                3
            );
            assert_eq!(
                provider.snapshot(),
                vec![
                    (1, 0, "a".to_string()),
                    (2, 0, "hi".to_string()),
                    (3, 0, "hi".to_string()),
                ]
            );

            // Planning DELETE must not mutate the table before execution.
            let delete_plan = consumer
                .sql("DELETE FROM target WHERE id = 2")
                .await?
                .create_physical_plan()
                .await?;
            assert_eq!(provider.snapshot().len(), 3);

            let counts =
                datafusion_physical_plan::collect(delete_plan, consumer.task_ctx()).await?;
            assert_eq!(
                counts[0]
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .value(0),
                1
            );
            assert_eq!(
                provider.snapshot(),
                vec![(1, 0, "a".to_string()), (3, 0, "hi".to_string())]
            );

            // DELETE with no WHERE clause deletes all remaining rows.
            let counts = consumer.sql("DELETE FROM target").await?.collect().await?;
            assert_eq!(
                counts[0]
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .value(0),
                2
            );
            assert!(provider.snapshot().is_empty());
            Ok::<_, DataFusionError>(())
        })?;
    }
    Ok(())
}

#[test]
fn update_and_delete_reject_unresolved_consumer_udf() -> Result<()> {
    let rt = runtime();
    rt.block_on(async {
        let initial = sample_batch(&[(1, 10, "a"), (2, 20, "b")])?;
        let provider = Arc::new(MutableTableProvider::new(initial));
        let producer = SessionContext::new();
        let exported =
            ExportedTableProvider::new(provider.clone(), Arc::new(producer.state()), rt.clone());
        let imported = ImportedTableProvider::try_new(exported.into(), rt.clone())?;

        let consumer = SessionContext::new();
        consumer.register_udf(ScalarUDF::from(ConsumerOnlyUdf::new()));
        consumer.register_table("target", Arc::new(imported))?;

        for sql in [
            "UPDATE target SET val = consumer_only_fn(val) WHERE id = 1",
            "UPDATE target SET val = 99 WHERE consumer_only_fn(id) = 1",
            "DELETE FROM target WHERE consumer_only_fn(id) = 1",
        ] {
            let err = consumer
                .sql(sql)
                .await?
                .create_physical_plan()
                .await
                .expect_err(sql);
            assert!(
                matches!(err.find_root(), DataFusionError::NotImplemented(_)),
                "expected NotImplemented for '{sql}', got: {err:?}"
            );
        }

        // Table rows must remain untouched.
        assert_eq!(
            provider.snapshot(),
            vec![(1, 10, "a".to_string()), (2, 20, "b".to_string())]
        );
        Ok(())
    })
}

#[derive(Debug)]
struct ReadOnlyTableProvider {
    inner: MemTable,
}

#[async_trait]
impl TableProvider for ReadOnlyTableProvider {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    fn table_type(&self) -> TableType {
        self.inner.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.inner.scan(state, projection, filters, limit).await
    }
}

#[test]
fn memtable_update_and_delete_roundtrip() -> Result<()> {
    let rt = runtime();
    rt.block_on(async {
        let mem = Arc::new(MemTable::try_new(
            sample_schema(),
            vec![vec![sample_batch(&[(1, 10, "a"), (2, 20, "b")])?]],
        )?);
        let producer = SessionContext::new();
        producer.register_table("target", mem.clone())?;
        let exported = ExportedTableProvider::new(mem, Arc::new(producer.state()), rt.clone());
        let imported = ImportedTableProvider::try_new(exported.into(), rt.clone())?;

        let consumer = SessionContext::new();
        consumer.register_table("target", Arc::new(imported))?;

        let counts = consumer
            .sql("UPDATE target SET val = val + 100 WHERE id = 1")
            .await?
            .collect()
            .await?;
        assert_eq!(
            counts[0]
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .value(0),
            1
        );

        let counts = consumer
            .sql("DELETE FROM target WHERE id = 2")
            .await?
            .collect()
            .await?;
        assert_eq!(
            counts[0]
                .column(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .value(0),
            1
        );

        let remaining = producer
            .sql("SELECT id, val, label FROM target ORDER BY id")
            .await?
            .collect()
            .await?;
        assert_eq!(read_rows(&remaining), vec![(1, 110, "a".to_string())]);
        Ok(())
    })
}

#[test]
fn update_and_delete_propagate_not_implemented_and_missing_callbacks() -> Result<()> {
    let rt = runtime();
    rt.block_on(async {
        // 1. Read-only provider (default TableProvider::update/delete_from) -> ENOTSUP -> NotImplemented.
        let readonly = Arc::new(ReadOnlyTableProvider {
            inner: MemTable::try_new(sample_schema(), vec![vec![sample_batch(&[(1, 10, "a")])?]])?,
        });
        let producer = SessionContext::new();
        let exported =
            ExportedTableProvider::new(readonly.clone(), Arc::new(producer.state()), rt.clone());
        let imported = ImportedTableProvider::try_new(exported.into(), rt.clone())?;
        let consumer = SessionContext::new();
        consumer.register_table("readonly_target", Arc::new(imported))?;

        for sql in [
            "UPDATE readonly_target SET val = 2 WHERE id = 1",
            "DELETE FROM readonly_target WHERE id = 1",
        ] {
            let err = consumer
                .sql(sql)
                .await?
                .create_physical_plan()
                .await
                .expect_err(sql);
            assert!(
                matches!(err.find_root(), DataFusionError::NotImplemented(_)),
                "expected NotImplemented for '{sql}', got: {err:?}"
            );
        }

        // 2. Legacy provider with update: None and delete_rows: None -> NotImplemented.
        let mut legacy_ffi: SedonaCTableProvider =
            ExportedTableProvider::new(readonly, Arc::new(producer.state()), rt.clone()).into();
        legacy_ffi.update = None;
        legacy_ffi.delete_rows = None;
        let legacy_imported = ImportedTableProvider::try_new(legacy_ffi, rt.clone())?;
        consumer.register_table("legacy_target", Arc::new(legacy_imported))?;

        for sql in [
            "UPDATE legacy_target SET val = 2 WHERE id = 1",
            "DELETE FROM legacy_target WHERE id = 1",
        ] {
            let err = consumer
                .sql(sql)
                .await?
                .create_physical_plan()
                .await
                .expect_err(sql);
            assert!(
                matches!(err.find_root(), DataFusionError::NotImplemented(_)),
                "expected NotImplemented for legacy '{sql}', got: {err:?}"
            );
        }
        Ok(())
    })
}

#[test]
fn ffi_mutation_callbacks_reject_malformed_args_without_dropping_filters() -> Result<()> {
    let rt = runtime();
    let initial = sample_batch(&[(1, 10, "a"), (2, 20, "b")])?;
    let provider = Arc::new(MutableTableProvider::new(initial));
    let producer = SessionContext::new();
    let ffi: SedonaCTableProvider =
        ExportedTableProvider::new(provider.clone(), Arc::new(producer.state()), rt.clone()).into();
    let update_fn = ffi.update.expect("update callback must be set");
    let delete_fn = ffi.delete_rows.expect("delete_rows callback must be set");

    let valid_update_json = br#"{"assignment_columns":["val"]}"#;
    let dummy_expr = datafusion_expr::lit(42_i64);
    let expr_view = ExportedExprView::new(&dummy_expr);
    let ffi_expr = expr_view.as_ffi_view();

    let assert_einval = |label: &str,
                         callback: unsafe extern "C" fn(
        *const SedonaCTableProvider,
        *mut SedonaCExecutionPlanArgs,
        *mut SedonaCExecutionPlan,
        *mut SedonaCError,
    ) -> libc::c_int,
                         args_ptr: *mut SedonaCExecutionPlanArgs| {
        let mut out = SedonaCExecutionPlan::default();
        let mut err = SedonaCError::default();
        let code = unsafe { callback(&ffi, args_ptr, &mut out, &mut err) };
        assert_eq!(code, libc::EINVAL, "{label}");
        assert!(out.release.is_none(), "{label}: out should be untouched");
        assert!(
            !err.to_string().is_empty(),
            "{label}: err message should be populated"
        );
    };

    // Update: null args pointer
    assert_einval("update null args", update_fn, null_mut());

    // Update: null args buffer with non-zero args_len
    let mut args = SedonaCExecutionPlanArgs {
        args: null(),
        args_len: 1,
        ..Default::default()
    };
    assert_einval("update null args buffer", update_fn, &mut args);

    // Update: invalid JSON
    let bad_json = b"{not-json";
    let mut args = SedonaCExecutionPlanArgs {
        args: bad_json.as_ptr(),
        args_len: bad_json.len(),
        ..Default::default()
    };
    assert_einval("update invalid json", update_fn, &mut args);

    // Update: fewer expressions than assignment_columns
    let mut args = SedonaCExecutionPlanArgs {
        args: valid_update_json.as_ptr(),
        args_len: valid_update_json.len(),
        exprs: null(),
        num_exprs: 0,
        ..Default::default()
    };
    assert_einval("update missing assignment expr", update_fn, &mut args);

    // Update: null exprs array with non-zero num_exprs
    let mut args = SedonaCExecutionPlanArgs {
        args: valid_update_json.as_ptr(),
        args_len: valid_update_json.len(),
        exprs: null(),
        num_exprs: 1,
        ..Default::default()
    };
    assert_einval("update null exprs array", update_fn, &mut args);

    // Update: null element inside exprs array (must not silently drop filter)
    let expr_ptrs = [&ffi_expr as *const SedonaCExprView, null()];
    let mut args = SedonaCExecutionPlanArgs {
        args: valid_update_json.as_ptr(),
        args_len: valid_update_json.len(),
        exprs: expr_ptrs.as_ptr(),
        num_exprs: expr_ptrs.len(),
        ..Default::default()
    };
    assert_einval("update null filter expr", update_fn, &mut args);

    // Delete: null args buffer with non-zero args_len
    let mut args = SedonaCExecutionPlanArgs {
        args: null(),
        args_len: 1,
        ..Default::default()
    };
    assert_einval("delete null args buffer", delete_fn, &mut args);

    // Delete: invalid JSON
    let mut args = SedonaCExecutionPlanArgs {
        args: bad_json.as_ptr(),
        args_len: bad_json.len(),
        ..Default::default()
    };
    assert_einval("delete invalid json", delete_fn, &mut args);

    // Delete: null exprs array with non-zero num_exprs
    let mut args = SedonaCExecutionPlanArgs {
        exprs: null(),
        num_exprs: 1,
        ..Default::default()
    };
    assert_einval("delete null exprs array", delete_fn, &mut args);

    // Delete: null element inside exprs array (must not silently drop filter)
    let delete_ptrs = [null::<SedonaCExprView>()];
    let mut args = SedonaCExecutionPlanArgs {
        exprs: delete_ptrs.as_ptr(),
        num_exprs: delete_ptrs.len(),
        ..Default::default()
    };
    assert_einval("delete null filter expr", delete_fn, &mut args);

    // Delete: null args pointer is accepted as delete-all (0 filters)
    let mut delete_plan = SedonaCExecutionPlan::default();
    let mut err = SedonaCError::default();
    let code = unsafe { delete_fn(&ffi, null_mut(), &mut delete_plan, &mut err) };
    assert_eq!(code, 0, "null args delete_rows failed: {err}");
    assert!(delete_plan.release.is_some());

    // Nothing executed yet, so rows must still be intact.
    assert_eq!(
        provider.snapshot(),
        vec![(1, 10, "a".to_string()), (2, 20, "b".to_string())]
    );
    Ok(())
}

#[test]
fn update_and_delete_propagate_cancel_checker() -> Result<()> {
    let rt = runtime();
    rt.block_on(async {
        let initial = sample_batch(&[(1, 10, "a")])?;
        let provider = Arc::new(MutableTableProvider::new(initial));
        let producer = SessionContext::new();
        let exported =
            ExportedTableProvider::new(provider.clone(), Arc::new(producer.state()), rt.clone());
        let imported = ImportedTableProvider::try_new(exported.into(), rt.clone())?
            .with_cancel_checker(|| true);
        let consumer = SessionContext::new();
        consumer.register_table("target", Arc::new(imported))?;

        for sql in ["UPDATE target SET val = 99", "DELETE FROM target"] {
            let err = consumer.sql(sql).await?.collect().await.expect_err(sql);
            assert!(
                err.to_string().to_lowercase().contains("cancel"),
                "expected cancellation error for '{sql}', got: {err}"
            );
        }
        Ok(())
    })
}

#[derive(Debug)]
struct SpawningMutationProvider {
    inner: MutableTableProvider,
    started: std::sync::Barrier,
    watchdog: tokio::sync::watch::Receiver<bool>,
}

#[async_trait]
impl TableProvider for SpawningMutationProvider {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    fn table_type(&self) -> TableType {
        self.inner.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.inner.scan(state, projection, filters, limit).await
    }

    async fn update(
        &self,
        state: &dyn Session,
        assignments: Vec<(String, Expr)>,
        filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.started.wait();
        let mut task = tokio::spawn(async {
            tokio::time::sleep(Duration::from_millis(1)).await;
        });
        let mut watchdog = self.watchdog.clone();
        tokio::select! {
            result = &mut task => result.unwrap(),
            _ = watchdog.changed() => {
                task.abort();
                return exec_err!("Update planning stalled until watchdog fired");
            }
        }
        self.inner.update(state, assignments, filters).await
    }

    async fn delete_from(
        &self,
        state: &dyn Session,
        filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.started.wait();
        let mut task = tokio::spawn(async {
            tokio::time::sleep(Duration::from_millis(1)).await;
        });
        let mut watchdog = self.watchdog.clone();
        tokio::select! {
            result = &mut task => result.unwrap(),
            _ = watchdog.changed() => {
                task.abort();
                return exec_err!("Delete planning stalled until watchdog fired");
            }
        }
        self.inner.delete_from(state, filters).await
    }
}

fn check_mutation_runtime(
    consumer_runtime: Arc<RuntimeHandle>,
    producer_runtime: Arc<RuntimeHandle>,
    concurrent_ops: usize,
) -> Result<()> {
    use std::sync::mpsc;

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
        let target = Arc::new(SpawningMutationProvider {
            inner: MutableTableProvider::new(sample_batch(&[(1, 10, "a")])?),
            started: std::sync::Barrier::new(concurrent_ops),
            watchdog: watchdog_rx,
        });
        let producer = SessionContext::new();
        let exported =
            ExportedTableProvider::new(target, Arc::new(producer.state()), producer_runtime);
        let imported = Arc::new(ImportedTableProvider::try_new(
            exported.into(),
            consumer_runtime.clone(),
        )?);

        // Concurrent updates
        let mut updates = Vec::new();
        for _ in 0..concurrent_ops {
            let imported = imported.clone();
            let state = consumer.state();
            updates.push(tokio::spawn(async move {
                imported
                    .update(
                        &state,
                        vec![("val".to_string(), datafusion_expr::lit(20_i64))],
                        vec![],
                    )
                    .await
            }));
        }
        for plan in futures::future::join_all(updates).await {
            let plan = plan.unwrap()?;
            let counts = datafusion_physical_plan::collect(plan, consumer.task_ctx()).await?;
            assert_eq!(counts[0].num_rows(), 1);
        }

        // Concurrent deletes
        let mut deletes = Vec::new();
        for _ in 0..concurrent_ops {
            let imported = imported.clone();
            let state = consumer.state();
            deletes.push(tokio::spawn(async move {
                imported.delete_from(&state, vec![]).await
            }));
        }
        for plan in futures::future::join_all(deletes).await {
            let plan = plan.unwrap()?;
            let counts = datafusion_physical_plan::collect(plan, consumer.task_ctx()).await?;
            assert_eq!(counts[0].num_rows(), 1);
        }

        Ok(())
    });

    drop(done_tx);
    watchdog.join().unwrap();
    result
}

#[test]
fn mutation_planning_keeps_tokio_workers_available() -> Result<()> {
    let runtime = Arc::new(RuntimeHandle::new(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap(),
    ));
    check_mutation_runtime(runtime.clone(), runtime, 2)
}

#[test]
fn mutation_planning_drives_current_thread_producer() -> Result<()> {
    check_mutation_runtime(runtime(), runtime(), 1)
}
