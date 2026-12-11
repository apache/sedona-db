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

use arrow_array::{Int64Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_common::Result;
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
        let mut imported =
            ImportedTableProvider::try_new(exported.into(), consumer_runtime.clone())?;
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
