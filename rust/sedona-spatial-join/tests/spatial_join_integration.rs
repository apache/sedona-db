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

use std::collections::HashSet;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use arrow_array::{Array, Float64Array, Int32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::{
    catalog::{MemTable, Session, TableProvider},
    datasource::{TableType, empty::EmptyTable},
    execution::SessionStateBuilder,
    prelude::{SessionConfig, SessionContext},
};
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{JoinSide, Result, Statistics, cast::as_int64_array, stats::Precision};
use datafusion_execution::TaskContext;
use datafusion_expr::{ColumnarValue, Expr, JoinType, Volatility, create_udf};
use datafusion_physical_plan::filter::FilterExec;
use datafusion_physical_plan::joins::NestedLoopJoinExec;
use datafusion_physical_plan::{
    ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    PlanProperties, SendableRecordBatchStream, StatisticsArgs,
};
use geo::{Distance, Euclidean};
use geo_types::{Coord, Rect};
use rstest::rstest;
use sedona_common::SedonaOptions;
use sedona_expr::scalar_udf::{SedonaScalarUDF, SimpleSedonaScalarKernel};
use sedona_geo::to_geo::GeoTypesExecutor;
use sedona_geometry::types::GeometryTypeId;
use sedona_query_planner::{
    optimizer::register_spatial_join_logical_optimizer, query_planner::SedonaQueryPlanner,
};
use sedona_schema::{
    datatypes::{SedonaType, WKB_GEOGRAPHY, WKB_GEOMETRY},
    matchers::ArgMatcher,
};
use sedona_spatial_join::{
    DefaultSpatialJoinPhysicalPlanner, ProbeShuffleExec, SpatialJoinExec, SpatialPredicate,
    spatial_predicate::RelationPredicate,
};
use sedona_testing::datagen::RandomPartitionedDataBuilder;
use tokio::sync::OnceCell;

use sedona_common::{
    NumSpatialPartitionsConfig, SpatialJoinDebugOptions, SpatialLibrary,
    option::{ExecutionMode, SpatialJoinOptions},
};

type TestPartitions = (SchemaRef, Vec<Vec<RecordBatch>>);

/// Creates standard test data with left (Polygon) and right (Point) partitions
fn create_default_test_data() -> Result<(TestPartitions, TestPartitions)> {
    create_test_data_with_size_range((1.0, 10.0), WKB_GEOMETRY)
}

/// Creates test data with custom size range
fn create_test_data_with_size_range(
    size_range: (f64, f64),
    sedona_type: SedonaType,
) -> Result<(TestPartitions, TestPartitions)> {
    let bounds = Rect::new(Coord { x: 0.0, y: 0.0 }, Coord { x: 100.0, y: 100.0 });

    let left_data = RandomPartitionedDataBuilder::new()
        .seed(11584)
        .num_partitions(2)
        .batches_per_partition(2)
        .rows_per_batch(30)
        .geometry_type(GeometryTypeId::Polygon)
        .sedona_type(sedona_type.clone())
        .bounds(bounds)
        .size_range(size_range)
        .null_rate(0.1)
        .build()?;

    let right_data = RandomPartitionedDataBuilder::new()
        .seed(54843)
        .num_partitions(4)
        .batches_per_partition(4)
        .rows_per_batch(30)
        .geometry_type(GeometryTypeId::Point)
        .sedona_type(sedona_type)
        .bounds(bounds)
        .size_range(size_range)
        .null_rate(0.1)
        .build()?;

    Ok((left_data, right_data))
}

/// Creates test data with empty partitions inserted at beginning and end
fn create_test_data_with_empty_partitions() -> Result<(TestPartitions, TestPartitions)> {
    let (mut left_data, mut right_data) = create_default_test_data()?;

    // Add empty partitions
    left_data.1.insert(0, vec![]);
    left_data.1.push(vec![]);
    right_data.1.insert(0, vec![]);
    right_data.1.push(vec![]);

    Ok((left_data, right_data))
}

/// Creates test data for KNN join (Point-Point)
fn create_knn_test_data(
    size_range: (f64, f64),
    sedona_type: SedonaType,
) -> Result<(TestPartitions, TestPartitions)> {
    let bounds = Rect::new(Coord { x: 0.0, y: 0.0 }, Coord { x: 100.0, y: 100.0 });

    let left_data = RandomPartitionedDataBuilder::new()
        .seed(1)
        .num_partitions(2)
        .batches_per_partition(2)
        .rows_per_batch(30)
        .geometry_type(GeometryTypeId::Point)
        .sedona_type(sedona_type.clone())
        .bounds(bounds)
        .size_range(size_range)
        .null_rate(0.1)
        .build()?;

    let right_data = RandomPartitionedDataBuilder::new()
        .seed(2)
        .num_partitions(4)
        .batches_per_partition(4)
        .rows_per_batch(30)
        .geometry_type(GeometryTypeId::Point)
        .sedona_type(sedona_type)
        .bounds(bounds)
        .size_range(size_range)
        .null_rate(0.1)
        .build()?;

    Ok((left_data, right_data))
}

fn setup_context(options: Option<SpatialJoinOptions>, batch_size: usize) -> Result<SessionContext> {
    setup_context_with_features(options, batch_size, false)
}

fn setup_context_with_features(
    options: Option<SpatialJoinOptions>,
    batch_size: usize,
    default_features: bool,
) -> Result<SessionContext> {
    let mut session_config = SessionConfig::from_env()?
        .with_information_schema(true)
        .with_batch_size(batch_size);
    // Work around https://github.com/apache/datafusion/issues/24933:
    // physical scalar subqueries discard Arrow field metadata.
    session_config
        .options_mut()
        .optimizer
        .enable_physical_uncorrelated_scalar_subquery = false;
    session_config = session_config.with_option_extension(SedonaOptions::default());
    let mut state_builder = if default_features {
        SessionStateBuilder::new_with_default_features()
    } else {
        SessionStateBuilder::new()
    };
    if let Some(options) = options {
        state_builder = register_spatial_join_logical_optimizer(state_builder)?;
        state_builder = state_builder.with_query_planner(Arc::new(
            SedonaQueryPlanner::new().with_spatial_join_physical_planner(Arc::new(
                DefaultSpatialJoinPhysicalPlanner::new(),
            )),
        ));
        let opts = session_config
            .options_mut()
            .extensions
            .get_mut::<SedonaOptions>()
            .unwrap();
        opts.spatial_join = options;
    }
    let state = state_builder.with_config(session_config).build();
    let ctx = SessionContext::new_with_state(state);

    let mut function_set = sedona_functions::register::default_function_set();
    let scalar_kernels = sedona_geos::register::scalar_kernels();

    function_set.scalar_udfs().for_each(|udf| {
        ctx.register_udf(udf.clone().into());
    });

    for (name, kernel) in scalar_kernels.into_iter() {
        let udf = function_set.add_scalar_udf_impl(name, kernel)?;
        ctx.register_udf(udf.clone().into());
    }

    Ok(ctx)
}

#[derive(Debug)]
struct StatsOverrideTableProvider {
    inner: Arc<dyn TableProvider>,
    stats: Arc<Statistics>,
}

impl StatsOverrideTableProvider {
    fn new(inner: Arc<dyn TableProvider>, stats: Statistics) -> Self {
        Self {
            inner,
            stats: Arc::new(stats),
        }
    }
}

#[async_trait]
impl TableProvider for StatsOverrideTableProvider {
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
        let inner = self.inner.scan(state, projection, filters, limit).await?;
        Ok(Arc::new(StatsOverrideExec::new(inner, self.stats.clone())))
    }
}

#[derive(Debug)]
struct StatsOverrideExec {
    inner: Arc<dyn ExecutionPlan>,
    stats: Arc<Statistics>,
    properties: Arc<PlanProperties>,
}

impl StatsOverrideExec {
    fn new(inner: Arc<dyn ExecutionPlan>, stats: Arc<Statistics>) -> Self {
        let properties = PlanProperties::new(
            inner.equivalence_properties().clone(),
            inner.output_partitioning().clone(),
            inner.pipeline_behavior(),
            inner.boundedness(),
        );
        Self {
            inner,
            stats,
            properties: Arc::new(properties),
        }
    }
}

#[derive(Clone, Copy)]
enum OriginalInputSide {
    Left,
    Right,
}

impl DisplayAs for StatsOverrideExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "StatsOverrideExec")
    }
}

fn stats_with(
    schema: &Schema,
    num_rows: Option<usize>,
    total_byte_size: Option<usize>,
) -> Statistics {
    let mut stats = Statistics::new_unknown(schema);
    if let Some(num_rows) = num_rows {
        stats = stats.with_num_rows(Precision::Exact(num_rows));
    }
    if let Some(total_byte_size) = total_byte_size {
        stats = stats.with_total_byte_size(Precision::Exact(total_byte_size));
    }
    stats
}

fn single_row_table(schema: SchemaRef, id: i32, marker: &str) -> Result<Arc<dyn TableProvider>> {
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![id])),
            Arc::new(Float64Array::from(vec![0.0])),
            Arc::new(StringArray::from(vec![marker])),
        ],
    )?;
    Ok(Arc::new(MemTable::try_new(schema, vec![vec![batch]])?))
}

// Keep the data fixed and vary only the advertised stats so the planner swap
// decision is explained entirely by the heuristic under test.
async fn assert_build_side_from_stats(
    options: SpatialJoinOptions,
    left_num_rows: Option<usize>,
    right_num_rows: Option<usize>,
    left_total_byte_size: Option<usize>,
    right_total_byte_size: Option<usize>,
    expected_build_side: OriginalInputSide,
) -> Result<()> {
    let left_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("x", DataType::Float64, false),
        Field::new("l_marker", DataType::Utf8, false),
    ]));
    let right_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("x", DataType::Float64, false),
        Field::new("r_marker", DataType::Utf8, false),
    ]));

    let left_provider: Arc<dyn TableProvider> = Arc::new(StatsOverrideTableProvider::new(
        single_row_table(left_schema.clone(), 1, "left")?,
        stats_with(left_schema.as_ref(), left_num_rows, left_total_byte_size),
    ));
    let right_provider: Arc<dyn TableProvider> = Arc::new(StatsOverrideTableProvider::new(
        single_row_table(right_schema.clone(), 10, "right")?,
        stats_with(right_schema.as_ref(), right_num_rows, right_total_byte_size),
    ));

    let ctx = setup_context(Some(options), 10)?;
    ctx.register_table("L", left_provider)?;
    ctx.register_table("R", right_provider)?;

    let df = ctx
        .sql("SELECT * FROM L JOIN R ON ST_Intersects(ST_Point(L.x, 0), ST_Point(R.x, 0))")
        .await?;
    let plan = df.clone().create_physical_plan().await?;
    let spatial_join_execs = collect_spatial_join_exec(&plan)?;
    assert_eq!(
        spatial_join_execs.len(),
        1,
        "expected exactly one SpatialJoinExec"
    );

    let spatial_join = spatial_join_execs[0];
    let expected_marker = match expected_build_side {
        OriginalInputSide::Left => "l_marker",
        OriginalInputSide::Right => "r_marker",
    };
    let expected_probe_marker = match expected_build_side {
        OriginalInputSide::Left => "r_marker",
        OriginalInputSide::Right => "l_marker",
    };
    assert!(spatial_join.left.schema().index_of(expected_marker).is_ok());
    assert!(
        spatial_join
            .right
            .schema()
            .index_of(expected_probe_marker)
            .is_ok()
    );

    let result_batches = df.collect().await?;
    assert_eq!(
        result_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        1
    );

    Ok(())
}

impl ExecutionPlan for StatsOverrideExec {
    fn name(&self) -> &str {
        "StatsOverrideExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.inner]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(
            &Arc<dyn datafusion_physical_expr::PhysicalExpr>,
        ) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        match children.as_slice() {
            [child] => Ok(Arc::new(Self::new(Arc::clone(child), self.stats.clone()))),
            _ => datafusion_common::internal_err!(
                "StatsOverrideExec expects exactly one child, got {}",
                children.len()
            ),
        }
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        self.inner.execute(partition, context)
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        match partition {
            None => vec![ChildStats::Skip],
            Some(partition) => vec![ChildStats::At(Some(partition))],
        }
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        match args.partition() {
            None => Ok(Arc::clone(&self.stats)),
            Some(_) => Ok(Arc::clone(&input_stats[0])),
        }
    }
}

#[tokio::test]
async fn test_empty_data() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("dist", DataType::Float64, false),
        WKB_GEOMETRY.to_storage_field("geometry", true).unwrap(),
    ]));

    let test_data_vec = vec![vec![vec![]], vec![vec![], vec![]]];

    let options = SpatialJoinOptions::default();
    let ctx = setup_context(Some(options.clone()), 10)?;
    for test_data in test_data_vec {
        let left_partitions = test_data.clone();
        let right_partitions = test_data;

        let mem_table_left: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(
            Arc::clone(&schema),
            left_partitions.clone(),
        )?);
        let mem_table_right: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(
            Arc::clone(&schema),
            right_partitions.clone(),
        )?);

        ctx.deregister_table("L")?;
        ctx.deregister_table("R")?;
        ctx.register_table("L", Arc::clone(&mem_table_left))?;
        ctx.register_table("R", Arc::clone(&mem_table_right))?;

        let sql = "SELECT L.id l_id, R.id r_id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY l_id, r_id";
        let df = ctx.sql(sql).await?;
        let result_batches = df.collect().await?;
        for result_batch in result_batches {
            assert_eq!(result_batch.num_rows(), 0);
        }
    }

    Ok(())
}

// Shared test data and expected results - computed only once across all parameterized test cases
// Using tokio::sync::OnceCell for async lazy initialization to avoid recomputing expensive
// test data generation and nested loop join results for each test parameter combination
static TEST_DATA: OnceCell<(TestPartitions, TestPartitions)> = OnceCell::const_new();
static RANGE_JOIN_EXPECTED_RESULTS: OnceCell<Vec<RecordBatch>> = OnceCell::const_new();
static DIST_JOIN_EXPECTED_RESULTS: OnceCell<Vec<RecordBatch>> = OnceCell::const_new();

const RANGE_JOIN_SQL1: &str = "SELECT L.id l_id, R.id r_id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY l_id, r_id";
const RANGE_JOIN_SQL2: &str =
    "SELECT * FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY L.id, R.id";
const RANGE_JOIN_SQLS: &[&str] = &[RANGE_JOIN_SQL1, RANGE_JOIN_SQL2];

const DIST_JOIN_SQL1: &str = "SELECT L.id l_id, R.id r_id FROM L JOIN R ON ST_Distance(L.geometry, R.geometry) < 1.0 ORDER BY l_id, r_id";
const DIST_JOIN_SQL2: &str = "SELECT L.id l_id, R.id r_id FROM L JOIN R ON ST_Distance(L.geometry, R.geometry) < L.dist / 10.0 ORDER BY l_id, r_id";
const DIST_JOIN_SQL3: &str = "SELECT L.id l_id, R.id r_id FROM L JOIN R ON ST_Distance(L.geometry, R.geometry) < R.dist / 10.0 ORDER BY l_id, r_id";
const DIST_JOIN_SQL4: &str = "SELECT L.id l_id, R.id r_id FROM L JOIN R ON ST_DWithin(L.geometry, R.geometry, 1.0) ORDER BY l_id, r_id";
const DIST_JOIN_SQLS: &[&str] = &[
    DIST_JOIN_SQL1,
    DIST_JOIN_SQL2,
    DIST_JOIN_SQL3,
    DIST_JOIN_SQL4,
];

/// Get test data, computing it only once
async fn get_default_test_data() -> &'static (TestPartitions, TestPartitions) {
    TEST_DATA
        .get_or_init(|| async { create_default_test_data().expect("Failed to create test data") })
        .await
}

/// Get expected results, computing them only once
async fn get_expected_range_join_results() -> &'static Vec<RecordBatch> {
    get_or_init_expected_join_results(&RANGE_JOIN_EXPECTED_RESULTS, RANGE_JOIN_SQLS).await
}

async fn get_expected_distance_join_results() -> &'static Vec<RecordBatch> {
    get_or_init_expected_join_results(&DIST_JOIN_EXPECTED_RESULTS, DIST_JOIN_SQLS).await
}

async fn get_or_init_expected_join_results<'a>(
    lazy_init_results: &'a OnceCell<Vec<RecordBatch>>,
    sql_queries: &[&str],
) -> &'a Vec<RecordBatch> {
    lazy_init_results
        .get_or_init(|| async {
            let test_data = get_default_test_data().await;
            let ((left_schema, left_partitions), (right_schema, right_partitions)) = test_data;

            let batch_size = 10;

            // Run nested loop join to get expected results
            let mut expected_results = Vec::with_capacity(sql_queries.len());

            for (i, sql) in sql_queries.iter().enumerate() {
                let result = run_spatial_join_query(
                    left_schema,
                    right_schema,
                    left_partitions.clone(),
                    right_partitions.clone(),
                    None,
                    batch_size,
                    sql,
                )
                .await
                .unwrap_or_else(|e| panic!("Failed to generate expected result {}: {}", i + 1, e));
                expected_results.push(result);
            }

            expected_results
        })
        .await
}

#[rstest]
#[tokio::test]
async fn test_range_join_with_conf(
    #[values(10, 30, 1000)] max_batch_size: usize,
    #[values(
        ExecutionMode::PrepareNone,
        ExecutionMode::PrepareBuild,
        ExecutionMode::PrepareProbe,
        ExecutionMode::Speculative(20)
    )]
    execution_mode: ExecutionMode,
    #[values(SpatialLibrary::Geo, SpatialLibrary::Geos, SpatialLibrary::Tg)]
    spatial_library: SpatialLibrary,
    #[values(None, Some(0))] yield_interval_ms: Option<u64>,
) -> Result<()> {
    let test_data = get_default_test_data().await;
    let expected_results = get_expected_range_join_results().await;
    let ((left_schema, left_partitions), (right_schema, right_partitions)) = test_data;

    let options = SpatialJoinOptions {
        spatial_library,
        execution_mode,
        debug: SpatialJoinDebugOptions {
            yield_interval_ms,
            ..Default::default()
        },
        ..Default::default()
    };
    for (idx, sql) in RANGE_JOIN_SQLS.iter().enumerate() {
        let actual_result = run_spatial_join_query(
            left_schema,
            right_schema,
            left_partitions.clone(),
            right_partitions.clone(),
            Some(options.clone()),
            max_batch_size,
            sql,
        )
        .await?;
        assert_eq!(&actual_result, &expected_results[idx]);
    }

    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_distance_join_with_conf(
    #[values(30, 1000)] max_batch_size: usize,
    #[values(SpatialLibrary::Geo, SpatialLibrary::Geos, SpatialLibrary::Tg)]
    spatial_library: SpatialLibrary,
) -> Result<()> {
    let test_data = get_default_test_data().await;
    let expected_results = get_expected_distance_join_results().await;
    let ((left_schema, left_partitions), (right_schema, right_partitions)) = test_data;

    let options = SpatialJoinOptions {
        spatial_library,
        ..Default::default()
    };
    for (idx, sql) in DIST_JOIN_SQLS.iter().enumerate() {
        let actual_result = run_spatial_join_query(
            left_schema,
            right_schema,
            left_partitions.clone(),
            right_partitions.clone(),
            Some(options.clone()),
            max_batch_size,
            sql,
        )
        .await?;
        assert_eq!(&actual_result, &expected_results[idx]);
    }

    Ok(())
}

/// A strict comparison leaves out the pairs that are exactly at the distance
#[rstest]
#[tokio::test]
async fn test_distance_join_at_the_distance(
    #[values(
        ("ST_Distance(l.geom, r.geom) < 1.0", "1:10"),
        ("1.0 > ST_Distance(l.geom, r.geom)", "1:10"),
        ("ST_Distance(l.geom, r.geom) < l.d", "1:10"),
        ("ST_Distance(l.geom, r.geom) < 1.0 AND l.id < r.id", "1:10"),
        ("ST_Distance(l.geom, r.geom) <= 1.0", "1:10 1:11 2:12"),
        ("1.0 >= ST_Distance(l.geom, r.geom)", "1:10 1:11 2:12"),
        ("ST_DWithin(l.geom, r.geom, 1.0)", "1:10 1:11 2:12")
    )]
    (on, expected): (&str, &str),
) -> Result<()> {
    let ctx = setup_context(Some(SpatialJoinOptions::default()), 8192)?;
    let sql = format!(
        "WITH l AS (SELECT * FROM (VALUES (1, 1.0, ST_Point(0.0, 0.0)), (2, 1.0, ST_Point(100.0, 0.0))) AS t(id, d, geom)), \
         r AS (SELECT * FROM (VALUES (10, ST_Point(0.5, 0.0)), (11, ST_Point(0.0, 1.0)), (12, ST_Point(101.0, 0.0))) AS t(id, geom)) \
         SELECT l.id l_id, r.id r_id FROM l JOIN r ON {on}"
    );

    let df = ctx.sql(&sql).await?;
    let plan = df.clone().create_physical_plan().await?;
    let spatial_joins = collect_spatial_join_exec(&plan)?;
    assert_eq!(spatial_joins.len(), 1);
    // The join computes the distance, so its filter must not compute it again
    let filter = format!("{:?}", spatial_joins[0].filter);
    assert!(!filter.to_lowercase().contains("st_distance"), "{filter}");

    let mut pairs = Vec::new();
    for batch in df.collect().await? {
        let l_ids = as_int64_array(batch.column(0))?;
        let r_ids = as_int64_array(batch.column(1))?;
        for (l_id, r_id) in l_ids.values().iter().zip(r_ids.values()) {
            pairs.push(format!("{l_id}:{r_id}"));
        }
    }
    pairs.sort();
    assert_eq!(pairs.join(" "), expected);
    Ok(())
}

/// A volatile distance is evaluated only once, even if the comparison is strict
#[rstest]
#[tokio::test]
async fn test_distance_join_with_volatile_distance(#[values("<", "<=")] op: &str) -> Result<()> {
    let ctx = setup_context(Some(SpatialJoinOptions::default()), 8192)?;

    // Returns 2 on the first call and 0.5 after that
    let num_calls = Arc::new(AtomicUsize::new(0));
    let calls = Arc::clone(&num_calls);
    ctx.register_udf(create_udf(
        "volatile_distance",
        vec![DataType::Float64],
        DataType::Float64,
        Volatility::Volatile,
        Arc::new(move |args| {
            let distance = match calls.fetch_add(1, Ordering::SeqCst) {
                0 => 2.0,
                _ => 0.5,
            };
            let num_rows = ColumnarValue::values_to_arrays(args)?[0].len();
            Ok(ColumnarValue::Array(Arc::new(Float64Array::from(vec![
                distance;
                num_rows
            ]))))
        }),
    ));

    let sql = format!(
        "WITH l AS (SELECT * FROM (VALUES (1.0, ST_Point(0.0, 0.0))) AS t(d, geom)), \
         r AS (SELECT * FROM (VALUES (ST_Point(1.0, 0.0))) AS t(geom)) \
         SELECT l.d FROM l JOIN r ON ST_Distance(l.geom, r.geom) {op} volatile_distance(l.d)"
    );
    let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
    let batches = datafusion_physical_plan::collect(Arc::clone(&plan), ctx.task_ctx()).await?;
    let num_rows: usize = batches.iter().map(|batch| batch.num_rows()).sum();
    assert_eq!(num_rows, 1);
    assert_eq!(num_calls.load(Ordering::SeqCst), 1);
    assert_eq!(collect_spatial_join_exec(&plan)?.len(), 1);
    Ok(())
}

#[tokio::test]
async fn test_spatial_join_with_filter() -> Result<()> {
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_test_data_with_size_range((0.1, 10.0), WKB_GEOMETRY)?;

    for (max_batch_size, yield_interval_ms) in [10, 30, 100]
        .into_iter()
        .flat_map(|size| [(size, None), (size, Some(0))])
    {
        let options = SpatialJoinOptions {
            debug: SpatialJoinDebugOptions {
                yield_interval_ms,
                ..Default::default()
            },
            ..Default::default()
        };
        test_spatial_join_query(&left_schema, &right_schema, left_partitions.clone(), right_partitions.clone(), &options, max_batch_size,
            "SELECT * FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) AND L.dist < R.dist ORDER BY L.id, R.id").await?;
        test_spatial_join_query(&left_schema, &right_schema, left_partitions.clone(), right_partitions.clone(), &options, max_batch_size,
            "SELECT L.id l_id, R.id r_id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) AND L.dist < R.dist ORDER BY l_id, r_id").await?;
        test_spatial_join_query(&left_schema, &right_schema, left_partitions.clone(), right_partitions.clone(), &options, max_batch_size,
            "SELECT L.id l_id, R.id r_id, L.dist l_dist, R.dist r_dist FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) AND L.dist < R.dist ORDER BY l_id, r_id").await?;
    }

    Ok(())
}

/// The spatial join should never emit empty batches. Scalar UDFs backed by C
/// implementations reject zero-length array inputs, and some consumers of our
/// Arrow output (e.g. lonboard) reject empty batches, so a selective join used
/// to break any query applying a scalar function on top of its output.
/// See https://github.com/apache/sedona-db/issues/1084
#[tokio::test]
async fn test_no_empty_batches_in_join_output() -> Result<()> {
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_test_data_with_size_range((0.1, 10.0), WKB_GEOMETRY)?;

    let ctx = setup_context(Some(SpatialJoinOptions::default()), 10)?;
    let mem_table_left: Arc<dyn TableProvider> =
        Arc::new(MemTable::try_new(left_schema, left_partitions)?);
    let mem_table_right: Arc<dyn TableProvider> =
        Arc::new(MemTable::try_new(right_schema, right_partitions)?);
    ctx.register_table("L", mem_table_left)?;
    ctx.register_table("R", mem_table_right)?;

    // A join producing matches for some probe batches, and a very selective join
    // producing no matches at all; neither should emit empty batches
    for sql in [
        "SELECT L.id, R.id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry)",
        "SELECT L.id, R.id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) AND L.dist > R.dist + 1e9",
    ] {
        let df = ctx.sql(sql).await?;
        let plan = df.create_physical_plan().await?;
        let spatial_join =
            find_spatial_join_exec_arc(&plan)?.expect("plan should contain SpatialJoinExec");

        for partition in 0..spatial_join.output_partitioning().partition_count() {
            let stream = spatial_join.execute(partition, ctx.task_ctx())?;
            let batches = datafusion_physical_plan::common::collect(stream).await?;
            assert!(
                batches.iter().all(|batch| batch.num_rows() > 0),
                "Spatial join emitted an empty batch for partition {partition} of query {sql}"
            );
        }
    }

    Ok(())
}

fn find_spatial_join_exec_arc(
    plan: &Arc<dyn ExecutionPlan>,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let mut found = None;
    plan.apply(|node| {
        if node.downcast_ref::<SpatialJoinExec>().is_some() {
            found = Some(Arc::clone(node));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(found)
}

#[rstest]
#[tokio::test]
async fn test_spatial_join_swap_inputs_produces_same_plan(
    #[values(
        ("INNER", "INNER", "L.id, R.id"),
        ("LEFT", "RIGHT", "L.id, R.id"),
        ("RIGHT", "LEFT", "L.id, R.id"),
        ("FULL", "FULL", "L.id, R.id"),
        ("LEFT SEMI", "RIGHT SEMI", "L.id"),
        ("RIGHT SEMI", "LEFT SEMI", "R.id"),
        ("LEFT ANTI", "RIGHT ANTI", "L.id"),
        ("RIGHT ANTI", "LEFT ANTI", "R.id"),
    )]
    join_types: (&str, &str, &str),
) -> Result<()> {
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_test_data_with_size_range((0.1, 10.0), WKB_GEOMETRY)?;
    let options = SpatialJoinOptions::default();
    let batch_size = 100;

    let mem_table_left: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(
        left_schema.clone(),
        left_partitions.clone(),
    )?);
    let mem_table_right: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(
        right_schema.clone(),
        right_partitions.clone(),
    )?);

    let ctx = setup_context(Some(options.clone()), batch_size)?;
    ctx.register_table("L", mem_table_left.clone())?;
    ctx.register_table("R", mem_table_right.clone())?;

    // We use a Left Join as a template to create the plan, then modify it to Mark Join
    let sqls = [
        format!(
            "SELECT {} FROM L {} JOIN R ON ST_Contains(L.geometry, R.geometry) AND L.dist < R.dist ORDER BY {}",
            join_types.2, join_types.0, join_types.2
        ),
        format!(
            "SELECT {} FROM R {} JOIN L ON ST_Within(R.geometry, L.geometry) AND L.dist < R.dist ORDER BY {}",
            join_types.2, join_types.1, join_types.2
        ),
    ];
    let mut spatial_exec_plans = Vec::with_capacity(sqls.len());
    let mut results = Vec::with_capacity(sqls.len());
    for sql in sqls {
        let df = ctx.sql(&sql).await?;
        let plan = df.clone().create_physical_plan().await?;
        let spatial_join_execs = collect_spatial_join_exec(&plan)?;
        assert_eq!(spatial_join_execs.len(), 1);
        let original_exec = spatial_join_execs[0];
        spatial_exec_plans.push((sql, (*original_exec.join_type(), original_exec.on.clone())));
        let result_batches = df.collect().await?;
        results.push(result_batches);
    }

    // Verify that join types and predicates are the same, the smaller input is always swapped to the left (build) side
    let (join_type_0, predicate_0) = &spatial_exec_plans[0].1;
    let (join_type_1, predicate_1) = &spatial_exec_plans[1].1;
    assert_eq!(join_type_0, join_type_1);
    match (predicate_0, predicate_1) {
        (
            SpatialPredicate::Relation(RelationPredicate {
                relation_type: rel_0,
                ..
            }),
            SpatialPredicate::Relation(RelationPredicate {
                relation_type: rel_1,
                ..
            }),
        ) => {
            assert_eq!(rel_0, rel_1);
        }
        _ => panic!("Expected RelationPredicate"),
    }

    // Verify that results are the same
    assert_eq!(results[0], results[1]);

    Ok(())
}

#[tokio::test]
// When both row count and size are present, the planner swaps to put the
// smaller-row input on the build side even if it is larger by byte size.
async fn test_spatial_join_reordering_uses_row_count() -> Result<()> {
    assert_build_side_from_stats(
        SpatialJoinOptions::default(),
        Some(100),
        Some(10),
        Some(100),
        Some(10_000),
        OriginalInputSide::Right,
    )
    .await
}

#[tokio::test]
// When row count is absent on both sides, the planner swaps to put the
// smaller-bytes input on the build side.
async fn test_spatial_join_reordering_uses_size_fallback() -> Result<()> {
    assert_build_side_from_stats(
        SpatialJoinOptions::default(),
        None,
        None,
        Some(10_000),
        Some(100),
        OriginalInputSide::Right,
    )
    .await
}

#[tokio::test]
// When both row count and size are absent, the planner preserves the original
// join order.
async fn test_spatial_join_reordering_preserves_order_without_stats() -> Result<()> {
    assert_build_side_from_stats(
        SpatialJoinOptions::default(),
        None,
        None,
        None,
        None,
        OriginalInputSide::Left,
    )
    .await
}

#[tokio::test]
// When join reordering is disabled, the planner preserves the original join
// order even if statistics would normally trigger a swap.
async fn test_spatial_join_reordering_can_be_disabled() -> Result<()> {
    assert_build_side_from_stats(
        SpatialJoinOptions {
            spatial_join_reordering: false,
            ..Default::default()
        },
        Some(100),
        Some(10),
        Some(100),
        Some(10_000),
        OriginalInputSide::Left,
    )
    .await
}

#[tokio::test]
async fn test_range_join_with_empty_partitions() -> Result<()> {
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_test_data_with_empty_partitions()?;

    for max_batch_size in [10, 30, 1000] {
        let options = SpatialJoinOptions::default();
        test_spatial_join_query(&left_schema, &right_schema, left_partitions.clone(), right_partitions.clone(), &options, max_batch_size,
            "SELECT L.id l_id, R.id r_id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY l_id, r_id").await?;
        test_spatial_join_query(
            &left_schema,
            &right_schema,
            left_partitions.clone(),
            right_partitions.clone(),
            &options,
            max_batch_size,
            "SELECT * FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY L.id, R.id",
        )
        .await?;
    }

    Ok(())
}

#[tokio::test]
async fn test_left_join_with_empty_left_side() -> Result<()> {
    let ((left_schema, _), (right_schema, right_partitions)) = create_default_test_data()?;
    let left_partitions = vec![vec![]];
    let sql =
        "SELECT L.id l_id, R.id r_id FROM L LEFT JOIN R ON ST_Intersects(L.geometry, R.geometry)";

    // Keep the empty left relation on the indexed build side so this exercises the
    // empty-index outer-join finalization path.
    let options = SpatialJoinOptions {
        spatial_join_reordering: false,
        ..Default::default()
    };
    let actual = run_spatial_join_query(
        &left_schema,
        &right_schema,
        left_partitions.clone(),
        right_partitions.clone(),
        Some(options),
        30,
        sql,
    )
    .await?;
    let expected = run_spatial_join_query(
        &left_schema,
        &right_schema,
        left_partitions,
        right_partitions,
        None,
        30,
        sql,
    )
    .await?;

    assert_eq!(actual.num_rows(), 0);
    assert_eq!(actual, expected);
    Ok(())
}

#[tokio::test]
async fn test_inner_join() -> Result<()> {
    let options = SpatialJoinOptions::default();
    test_with_join_types(JoinType::Inner, options, 30).await?;
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_left_joins(
    #[values(JoinType::Left, JoinType::LeftSemi, JoinType::LeftAnti)] join_type: JoinType,
) -> Result<()> {
    let options = SpatialJoinOptions::default();
    test_with_join_types(join_type, options, 30).await?;
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_right_joins(
    #[values(JoinType::Right, JoinType::RightSemi, JoinType::RightAnti)] join_type: JoinType,
) -> Result<()> {
    let options = SpatialJoinOptions::default();
    test_with_join_types(join_type, options, 30).await?;
    Ok(())
}

#[tokio::test]
async fn test_full_outer_join() -> Result<()> {
    let options = SpatialJoinOptions::default();
    test_with_join_types(JoinType::Full, options, 30).await?;
    Ok(())
}

#[tokio::test]
async fn test_geography_join_is_not_optimized() -> Result<()> {
    let options = SpatialJoinOptions::default();
    let ctx = setup_context(Some(options), 10)?;

    let stub_impl = SimpleSedonaScalarKernel::new_ref(
        ArgMatcher::new(
            vec![ArgMatcher::is_geography(), ArgMatcher::is_geography()],
            SedonaType::Arrow(DataType::Boolean),
        ),
        Arc::new(|_arg_types, _args| unreachable!("Should not be executed")),
    );
    let st_intersects_udf = SedonaScalarUDF::from_impl("st_intersects", stub_impl);
    ctx.register_udf(st_intersects_udf.into());

    // Prepare geography tables
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_test_data_with_size_range((0.1, 10.0), WKB_GEOGRAPHY)?;
    let mem_table_left: Arc<dyn TableProvider> =
        Arc::new(MemTable::try_new(left_schema, left_partitions)?);
    let mem_table_right: Arc<dyn TableProvider> =
        Arc::new(MemTable::try_new(right_schema, right_partitions)?);
    ctx.register_table("L", mem_table_left)?;
    ctx.register_table("R", mem_table_right)?;

    // Execute geography join query
    let df = ctx
        .sql("SELECT * FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry)")
        .await?;
    let plan = df.create_physical_plan().await?;

    // Verify that no SpatialJoinExec is present (geography join should not be optimized)
    let spatial_joins = collect_spatial_join_exec(&plan)?;
    assert!(
        spatial_joins.is_empty(),
        "Geography joins should not be optimized to SpatialJoinExec"
    );

    Ok(())
}

#[tokio::test]
async fn test_query_window_in_subquery() -> Result<()> {
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_test_data_with_size_range((50.0, 60.0), WKB_GEOMETRY)?;
    let options = SpatialJoinOptions::default();
    test_spatial_join_query(&left_schema, &right_schema, left_partitions.clone(), right_partitions.clone(), &options, 10,
            "SELECT id FROM L WHERE ST_Intersects(L.geometry, (SELECT R.geometry FROM R WHERE R.id = 1))").await?;
    Ok(())
}

#[tokio::test]
async fn test_parallel_refinement_for_large_candidate_set() -> Result<()> {
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_test_data_with_size_range((1.0, 50.0), WKB_GEOMETRY)?;

    for max_batch_size in [10, 30, 100] {
        let options = SpatialJoinOptions {
            parallel_refinement_chunk_size: 10,
            ..Default::default()
        };
        test_spatial_join_query(&left_schema, &right_schema, left_partitions.clone(), right_partitions.clone(), &options, max_batch_size,
            "SELECT * FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) AND L.dist < R.dist ORDER BY L.id, R.id").await?;
    }

    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_spatial_partitioned_range_join(
    #[values(10, 30, 1000)] max_batch_size: usize,
    #[values(
        ExecutionMode::PrepareNone,
        ExecutionMode::PrepareBuild,
        ExecutionMode::PrepareProbe,
        ExecutionMode::Speculative(20)
    )]
    execution_mode: ExecutionMode,
    #[values(SpatialLibrary::Geo, SpatialLibrary::Geos, SpatialLibrary::Tg)]
    spatial_library: SpatialLibrary,
) -> Result<()> {
    let test_data = get_default_test_data().await;
    let expected_results = get_expected_range_join_results().await;
    let ((left_schema, left_partitions), (right_schema, right_partitions)) = test_data;

    let debug = SpatialJoinDebugOptions {
        num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(4),
        force_spill: true,
        memory_for_intermittent_usage: None,
        ..Default::default()
    };
    let options = SpatialJoinOptions {
        spatial_library,
        execution_mode,
        debug,
        ..Default::default()
    };

    for (idx, sql) in RANGE_JOIN_SQLS.iter().enumerate() {
        let actual_result = run_spatial_join_query(
            left_schema,
            right_schema,
            left_partitions.clone(),
            right_partitions.clone(),
            Some(options.clone()),
            max_batch_size,
            sql,
        )
        .await?;
        assert_eq!(&actual_result, &expected_results[idx]);
    }

    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_spatial_partitioned_outer_join(
    #[values(10, 30, 1000)] batch_size: usize,
    #[values(
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
        JoinType::LeftSemi,
        JoinType::LeftAnti,
        JoinType::RightSemi,
        JoinType::RightAnti
    )]
    join_type: JoinType,
    #[values(None, Some(0))] yield_interval_ms: Option<u64>,
) -> Result<()> {
    let debug = SpatialJoinDebugOptions {
        num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(4),
        force_spill: true,
        memory_for_intermittent_usage: None,
        yield_interval_ms,
        ..Default::default()
    };
    let options = SpatialJoinOptions {
        debug,
        ..Default::default()
    };

    test_with_join_types(join_type, options, batch_size).await?;
    Ok(())
}

#[tokio::test]
async fn test_count_star_with_spatial_exists_semi_anti_joins() -> Result<()> {
    let ctx = setup_context_with_features(Some(SpatialJoinOptions::default()), 10, true)?;

    let sql = |predicate: &str| {
        format!(
            r#"
            WITH a AS (
                SELECT * FROM (VALUES
                    (0, ST_Point(0.0, 0.0)),
                    (1, ST_Point(1.0, 0.0)),
                    (2, ST_Point(2.0, 0.0)),
                    (3, ST_Point(3.0, 0.0)),
                    (4, ST_Point(4.0, 0.0)),
                    (5, ST_Point(5.0, 0.0)),
                    (6, ST_Point(6.0, 0.0)),
                    (7, ST_Point(7.0, 0.0)),
                    (8, ST_Point(8.0, 0.0)),
                    (9, ST_Point(9.0, 0.0))
                ) AS t(id, geom)
            ),
            b AS (
                SELECT * FROM (VALUES
                    (0, ST_Point(0.0, 0.0)),
                    (1, ST_Point(0.1, 0.0)),
                    (2, ST_Point(0.2, 0.0)),
                    (3, ST_Point(0.3, 0.0)),
                    (4, ST_Point(0.4, 0.0))
                ) AS t(id, geom)
            )
            SELECT count(*) AS n
            FROM a
            WHERE {predicate}EXISTS (
                SELECT 1 FROM b WHERE ST_DWithin(a.geom, b.geom, 0.5)
            )
            "#
        )
    };

    for (predicate, expected) in [("", 1_i64), ("NOT ", 9_i64)] {
        let df = ctx.sql(&sql(predicate)).await?;
        let plan = df.clone().create_physical_plan().await?;
        assert_eq!(collect_spatial_join_exec(&plan)?.len(), 1);

        let batches = df.collect().await?;
        let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
        let count = batch
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::Int64Array>()
            .expect("count(*) should be Int64")
            .value(0);
        assert_eq!(count, expected);
    }

    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_mark_joins(
    #[values(JoinType::LeftMark, JoinType::RightMark)] join_type: JoinType,
) -> Result<()> {
    let options = SpatialJoinOptions::default();
    test_mark_join(join_type, options, 10).await?;
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_spatial_partitioned_mark_joins(
    #[values(JoinType::LeftMark, JoinType::RightMark)] join_type: JoinType,
    #[values(None, Some(0))] yield_interval_ms: Option<u64>,
) -> Result<()> {
    let debug = SpatialJoinDebugOptions {
        num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(4),
        force_spill: true,
        memory_for_intermittent_usage: None,
        yield_interval_ms,
        ..Default::default()
    };
    let options = SpatialJoinOptions {
        debug,
        ..Default::default()
    };
    test_mark_join(join_type, options, 10).await?;
    Ok(())
}

async fn test_with_join_types(
    join_type: JoinType,
    options: SpatialJoinOptions,
    batch_size: usize,
) -> Result<RecordBatch> {
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_test_data_with_empty_partitions()?;

    let inner_sql = "SELECT L.id l_id, R.id r_id FROM L INNER JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY l_id, r_id";
    let sql = match join_type {
        JoinType::Inner => inner_sql,
        JoinType::Left => {
            "SELECT L.id l_id, R.id r_id FROM L LEFT JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY l_id, r_id"
        }
        JoinType::Right => {
            "SELECT L.id l_id, R.id r_id FROM L RIGHT JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY l_id, r_id"
        }
        JoinType::Full => {
            "SELECT L.id l_id, R.id r_id FROM L FULL OUTER JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY l_id, r_id"
        }
        JoinType::LeftSemi => {
            "SELECT L.id l_id FROM L LEFT SEMI JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY l_id"
        }
        JoinType::RightSemi => {
            "SELECT R.id r_id FROM L RIGHT SEMI JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY r_id"
        }
        JoinType::LeftAnti => {
            "SELECT L.id l_id FROM L LEFT ANTI JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY l_id"
        }
        JoinType::RightAnti => {
            "SELECT R.id r_id FROM L RIGHT ANTI JOIN R ON ST_Intersects(L.geometry, R.geometry) ORDER BY r_id"
        }
        JoinType::LeftMark => {
            unreachable!(
                "LeftMark is not directly supported in SQL, will be tested in other tests"
            );
        }
        JoinType::RightMark => {
            unreachable!(
                "RightMark is not directly supported in SQL, will be tested in other tests"
            );
        }
    };

    let batches = test_spatial_join_query(
        &left_schema,
        &right_schema,
        left_partitions.clone(),
        right_partitions.clone(),
        &options,
        batch_size,
        sql,
    )
    .await?;

    if matches!(join_type, JoinType::Left | JoinType::Right | JoinType::Full) {
        // Make sure that we are effectively testing outer joins. If outer joins produces the same result as inner join,
        // it means that the test data is not suitable for testing outer joins.
        let inner_batches = run_spatial_join_query(
            &left_schema,
            &right_schema,
            left_partitions,
            right_partitions,
            Some(options),
            batch_size,
            inner_sql,
        )
        .await?;
        assert!(inner_batches.num_rows() < batches.num_rows());
    }

    Ok(batches)
}

async fn test_spatial_join_query(
    left_schema: &SchemaRef,
    right_schema: &SchemaRef,
    left_partitions: Vec<Vec<RecordBatch>>,
    right_partitions: Vec<Vec<RecordBatch>>,
    options: &SpatialJoinOptions,
    batch_size: usize,
    sql: &str,
) -> Result<RecordBatch> {
    // Run spatial join using SpatialJoinExec
    let actual = run_spatial_join_query(
        left_schema,
        right_schema,
        left_partitions.clone(),
        right_partitions.clone(),
        Some(options.clone()),
        batch_size,
        sql,
    )
    .await?;

    // Run spatial join using NestedLoopJoinExec
    let expected = run_spatial_join_query(
        left_schema,
        right_schema,
        left_partitions.clone(),
        right_partitions.clone(),
        None,
        batch_size,
        sql,
    )
    .await?;

    // Should produce the same result
    assert!(expected.num_rows() > 0);
    assert_eq!(expected, actual);

    Ok(actual)
}

async fn run_spatial_join_query(
    left_schema: &SchemaRef,
    right_schema: &SchemaRef,
    left_partitions: Vec<Vec<RecordBatch>>,
    right_partitions: Vec<Vec<RecordBatch>>,
    options: Option<SpatialJoinOptions>,
    batch_size: usize,
    sql: &str,
) -> Result<RecordBatch> {
    let mem_table_left: Arc<dyn TableProvider> =
        Arc::new(MemTable::try_new(left_schema.to_owned(), left_partitions)?);
    let mem_table_right: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(
        right_schema.to_owned(),
        right_partitions,
    )?);

    let is_optimized_spatial_join = options.is_some();
    let repartition_probe_side = options.as_ref().is_some_and(|o| o.repartition_probe_side);
    let ctx = setup_context(options, batch_size)?;
    ctx.register_table("L", Arc::clone(&mem_table_left))?;
    ctx.register_table("R", Arc::clone(&mem_table_right))?;
    let df = ctx.sql(sql).await?;
    let actual_schema = df.schema().as_arrow().clone();
    let plan = df.clone().create_physical_plan().await?;
    let spatial_join_execs = collect_spatial_join_exec(&plan)?;
    if is_optimized_spatial_join {
        assert_eq!(spatial_join_execs.len(), 1);
        if repartition_probe_side {
            probe_side_of_spatial_join_exec_should_be_shuffled(spatial_join_execs[0]);
        }
    } else {
        assert!(spatial_join_execs.is_empty());
    }
    let result_batches = df.collect().await?;
    let result_batch = arrow::compute::concat_batches(&Arc::new(actual_schema), &result_batches)?;
    Ok(result_batch)
}

fn collect_spatial_join_exec(plan: &Arc<dyn ExecutionPlan>) -> Result<Vec<&SpatialJoinExec>> {
    let mut spatial_join_execs = Vec::new();
    plan.apply(|node| {
        if let Some(spatial_join_exec) = node.downcast_ref::<SpatialJoinExec>() {
            spatial_join_execs.push(spatial_join_exec);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(spatial_join_execs)
}

fn probe_side_of_spatial_join_exec_should_be_shuffled(sj: &SpatialJoinExec) {
    let probe_child = match &sj.on {
        SpatialPredicate::KNearestNeighbors(knn) => match knn.probe_side {
            JoinSide::Left => &sj.left,
            _ => &sj.right,
        },
        _ => &sj.right, // non-KNN: probe is always right after swap
    };
    assert!(
        subtree_contains_probe_shuffle_exec(probe_child),
        "ProbeShuffleExec should be present on the probe side of SpatialJoinExec"
    );
}

async fn test_mark_join(
    join_type: JoinType,
    options: SpatialJoinOptions,
    batch_size: usize,
) -> Result<()> {
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_test_data_with_size_range((0.1, 10.0), WKB_GEOMETRY)?;
    let mem_table_left: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(
        left_schema.clone(),
        left_partitions.clone(),
    )?);
    let mem_table_right: Arc<dyn TableProvider> = Arc::new(MemTable::try_new(
        right_schema.clone(),
        right_partitions.clone(),
    )?);

    // We use a Left Join as a template to create the plan, then modify it to Mark Join
    let sql = "SELECT * FROM L LEFT JOIN R ON ST_Intersects(L.geometry, R.geometry)";

    // Create SpatialJoinExec plan
    let ctx = setup_context(Some(options.clone()), batch_size)?;
    ctx.register_table("L", mem_table_left.clone())?;
    ctx.register_table("R", mem_table_right.clone())?;
    let df = ctx.sql(sql).await?;
    let plan = df.create_physical_plan().await?;
    let spatial_join_execs = collect_spatial_join_exec(&plan)?;
    assert_eq!(spatial_join_execs.len(), 1);
    let original_exec = spatial_join_execs[0];
    let mark_exec = SpatialJoinExec::try_new(
        original_exec.left.clone(),
        original_exec.right.clone(),
        original_exec.on.clone(),
        original_exec.filter.clone(),
        &join_type,
        None,
        &options,
    )?;

    // Create NestedLoopJoinExec plan for comparison
    let ctx_no_opt = setup_context(None, batch_size)?;
    ctx_no_opt.register_table("L", mem_table_left)?;
    ctx_no_opt.register_table("R", mem_table_right)?;
    let df_no_opt = ctx_no_opt.sql(sql).await?;
    let plan_no_opt = df_no_opt.create_physical_plan().await?;
    fn collect_nlj_exec(plan: &Arc<dyn ExecutionPlan>) -> Result<Vec<&NestedLoopJoinExec>> {
        let mut execs = Vec::new();
        plan.apply(|node| {
            if let Some(exec) = node.downcast_ref::<NestedLoopJoinExec>() {
                execs.push(exec);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(execs)
    }
    let nlj_execs = collect_nlj_exec(&plan_no_opt)?;
    assert_eq!(nlj_execs.len(), 1);
    let original_nlj = nlj_execs[0];
    let mark_nlj = NestedLoopJoinExec::try_new(
        original_nlj.children()[0].clone(),
        original_nlj.children()[1].clone(),
        original_nlj.filter().cloned(),
        &join_type,
        None,
    )?;

    async fn run_and_sort(
        plan: Arc<dyn ExecutionPlan>,
        ctx: &SessionContext,
    ) -> Result<RecordBatch> {
        let results = datafusion_physical_plan::collect(plan, ctx.task_ctx()).await?;
        let batch = arrow::compute::concat_batches(&results[0].schema(), &results)?;
        let sort_col = batch.column(0);
        let indices = arrow::compute::sort_to_indices(sort_col, None, None)?;
        let sorted_batch = arrow::compute::take_record_batch(&batch, &indices)?;
        Ok(sorted_batch)
    }

    // Run both Mark Join plans and compare results
    let mark_batch = run_and_sort(Arc::new(mark_exec), &ctx).await?;
    let mark_nlj_batch = run_and_sort(Arc::new(mark_nlj), &ctx_no_opt).await?;
    assert_eq!(mark_batch, mark_nlj_batch);

    Ok(())
}

fn extract_geoms_and_ids(partitions: &[Vec<RecordBatch>]) -> Vec<(i32, geo::Geometry<f64>)> {
    let mut result = Vec::new();
    for partition in partitions {
        for batch in partition {
            let id_idx = batch.schema().index_of("id").expect("Id column not found");
            let ids = batch
                .column(id_idx)
                .as_any()
                .downcast_ref::<arrow_array::Int32Array>()
                .expect("Column 'id' should be Int32");

            let geom_idx = batch
                .schema()
                .index_of("geometry")
                .expect("Geometry column not found");

            let geoms_col = batch.column(geom_idx);
            let geom_type = SedonaType::from_storage_field(batch.schema().field(geom_idx))
                .expect("Failed to get SedonaType from geometry field");
            let arg_types = [geom_type];
            let arg_values = [ColumnarValue::Array(Arc::clone(geoms_col))];

            let executor = GeoTypesExecutor::new(&arg_types, &arg_values);
            let mut id_iter = ids.iter();
            executor
                .execute_wkb_void(|maybe_geom| {
                    if let Some(id_opt) = id_iter.next()
                        && let (Some(id), Some(geom)) = (id_opt, maybe_geom)
                    {
                        result.push((id, geom.clone()))
                    }
                    Ok(())
                })
                .expect("Failed to extract geoms and ids from RecordBatch");
        }
    }
    result
}

fn compute_knn_ground_truth_with_pair_filter<F>(
    left_partitions: &[Vec<RecordBatch>],
    right_partitions: &[Vec<RecordBatch>],
    k: usize,
    keep_pair: F,
) -> Vec<(i32, i32, f64)>
where
    F: Fn(i32, i32) -> bool,
{
    // NOTE: This helper mirrors our KNN semantics used in execution:
    // - select top-K unfiltered candidates by distance (stable by r_id)
    // - then apply a cross-side predicate to decide which pairs to keep
    //   (can yield < K results per probe row)
    //
    // The predicate is intentionally *post* top-K selection.
    // (See `test_knn_join_with_filter_correctness`.)
    let left_data = extract_geoms_and_ids(left_partitions);
    let right_data = extract_geoms_and_ids(right_partitions);

    let mut results = Vec::new();

    for (l_id, l_geom) in left_data {
        let mut distances: Vec<(i32, f64)> = right_data
            .iter()
            .map(|(r_id, r_geom)| (*r_id, Euclidean.distance(&l_geom, r_geom)))
            .collect();

        // Sort by distance, then by ID for stability
        distances.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

        // KNN semantics: pick top-K unfiltered, then optionally post-filter.
        for (r_id, dist) in distances.iter().take(k.min(distances.len())) {
            if keep_pair(l_id, *r_id) {
                results.push((l_id, *r_id, *dist));
            }
        }
    }

    // Sort results by L.id, R.id
    results.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    results
}

#[rstest]
#[tokio::test]
async fn test_knn_join_correctness(
    #[values(true, false)] point_only: bool,
    #[values(1, 2, 3, 4)] num_partitions: usize,
    #[values(10, 30, 1000)] max_batch_size: usize,
) -> Result<()> {
    // Generate slightly larger data
    let ((left_schema, left_partitions), (right_schema, right_partitions)) = if point_only {
        create_knn_test_data((0.1, 10.0), WKB_GEOMETRY)?
    } else {
        create_default_test_data()?
    };

    // Use single partition to verify algorithm correctness first, avoiding partitioning issues
    let options = SpatialJoinOptions {
        debug: SpatialJoinDebugOptions {
            num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(num_partitions),
            ..Default::default()
        },
        ..Default::default()
    };
    let k = 6;

    let sql1 = format!(
        "SELECT L.id, R.id, ST_Distance(L.geometry, R.geometry) FROM L JOIN R ON ST_KNN(L.geometry, R.geometry, {}, false) ORDER BY L.id, R.id",
        k
    );
    let expected1 = compute_knn_ground_truth_with_pair_filter(
        &left_partitions,
        &right_partitions,
        k,
        |_l_id, _r_id| true,
    )
    .into_iter()
    .map(|(l, r, _)| (l, r))
    .collect::<Vec<_>>();
    let sql2 = format!(
        "SELECT R.id, L.id, ST_Distance(L.geometry, R.geometry) FROM L JOIN R ON ST_KNN(R.geometry, L.geometry, {}, false) ORDER BY R.id, L.id",
        k
    );
    let expected2 = compute_knn_ground_truth_with_pair_filter(
        &right_partitions,
        &left_partitions,
        k,
        |_l_id, _r_id| true,
    )
    .into_iter()
    .map(|(l, r, _)| (l, r))
    .collect::<Vec<_>>();

    let sqls = [(&sql1, &expected1), (&sql2, &expected2)];

    for (sql, expected_results) in sqls {
        let batches = run_spatial_join_query(
            &left_schema,
            &right_schema,
            left_partitions.clone(),
            right_partitions.clone(),
            Some(options.clone()),
            max_batch_size,
            sql,
        )
        .await?;

        // Collect actual results
        let mut actual_results = Vec::new();
        let combined_batch = arrow::compute::concat_batches(&batches.schema(), &[batches])?;
        let l_ids = combined_batch
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::Int32Array>()
            .unwrap();
        let r_ids = combined_batch
            .column(1)
            .as_any()
            .downcast_ref::<arrow_array::Int32Array>()
            .unwrap();

        for i in 0..combined_batch.num_rows() {
            actual_results.push((l_ids.value(i), r_ids.value(i)));
        }
        actual_results.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        assert_eq!(actual_results, *expected_results);
    }

    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_knn_join_with_filter_correctness(
    #[values(1, 2, 3, 4)] num_partitions: usize,
    #[values(10, 30, 1000)] max_batch_size: usize,
    #[values(None, Some(0))] yield_interval_ms: Option<u64>,
) -> Result<()> {
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_knn_test_data((0.1, 10.0), WKB_GEOMETRY)?;

    let options = SpatialJoinOptions {
        debug: SpatialJoinDebugOptions {
            num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(num_partitions),
            yield_interval_ms,
            ..Default::default()
        },
        ..Default::default()
    };

    let k = 3;
    let sqls = [
        format!(
            "SELECT L.id AS l_id, R.id AS r_id FROM L JOIN R ON ST_KNN(L.geometry, R.geometry, {}, false) AND (L.id % 7) = (R.id % 7)",
            k
        ),
        format!(
            "SELECT L.id AS l_id, R.id AS r_id FROM L JOIN R ON ST_KNN(L.geometry, R.geometry, {}, false) AND L.id % 7 = 0",
            k
        ),
        format!(
            "SELECT L.id AS l_id, R.id AS r_id FROM L JOIN R ON ST_KNN(L.geometry, R.geometry, {}, false) AND R.id % 7 = 0",
            k
        ),
        format!(
            "SELECT L.id AS l_id, R.id AS r_id FROM L JOIN R ON ST_KNN(L.geometry, R.geometry, {}, false) AND L.id % 7 = 0 AND R.id % 7 = 0",
            k
        ),
    ];

    for (idx, sql) in sqls.iter().enumerate() {
        let batches = run_spatial_join_query(
            &left_schema,
            &right_schema,
            left_partitions.clone(),
            right_partitions.clone(),
            Some(options.clone()),
            max_batch_size,
            sql,
        )
        .await?;

        let mut actual_results = Vec::new();
        let combined_batch = arrow::compute::concat_batches(&batches.schema(), &[batches])?;
        let l_ids = combined_batch
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::Int32Array>()
            .unwrap();
        let r_ids = combined_batch
            .column(1)
            .as_any()
            .downcast_ref::<arrow_array::Int32Array>()
            .unwrap();

        for i in 0..combined_batch.num_rows() {
            actual_results.push((l_ids.value(i), r_ids.value(i)));
        }
        actual_results.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // Prove the test actually exercises the "< K rows after filtering" case.
        // Build a list of all probe-side IDs and count how many results each has.
        let all_left_ids: Vec<i32> = extract_geoms_and_ids(&left_partitions)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        let mut per_left_counts: std::collections::HashMap<i32, usize> =
            std::collections::HashMap::new();
        for (l_id, _) in &actual_results {
            *per_left_counts.entry(*l_id).or_default() += 1;
        }
        let min_count = all_left_ids
            .iter()
            .map(|l_id| *per_left_counts.get(l_id).unwrap_or(&0))
            .min()
            .unwrap_or(0);
        assert!(
            min_count < k,
            "expected at least one probe row to produce < K rows after filtering; min_count={min_count}, k={k}"
        );

        let filter_closure = match idx {
            0 => |l_id: i32, r_id: i32| (l_id.rem_euclid(7)) == (r_id.rem_euclid(7)),
            1 => |l_id: i32, _r_id: i32| l_id.rem_euclid(7) == 0,
            2 => |_l_id: i32, r_id: i32| r_id.rem_euclid(7) == 0,
            3 => |l_id: i32, r_id: i32| l_id.rem_euclid(7) == 0 && r_id.rem_euclid(7) == 0,
            _ => unreachable!(),
        };
        let expected_results = compute_knn_ground_truth_with_pair_filter(
            &left_partitions,
            &right_partitions,
            k,
            filter_closure,
        )
        .into_iter()
        .map(|(l, r, _)| (l, r))
        .collect::<Vec<_>>();

        assert_eq!(actual_results, expected_results);
    }

    Ok(())
}

/// The ids of every row, those with a missing geometry (which match nothing) too.
fn ids_of(partitions: &[Vec<RecordBatch>]) -> Vec<i32> {
    partitions
        .iter()
        .flatten()
        .flat_map(|batch| {
            let ids = batch.column(batch.schema().index_of("id").unwrap());
            let ids = ids.as_any().downcast_ref::<Int32Array>().unwrap();
            ids.values().to_vec()
        })
        .collect()
}

/// A KNN join condition of `L` and `R`, with `L` or `R` as the query side, and an extra
/// condition that leaves rows of both sides without a match; and the pairs of `L.id` and `R.id`
/// it matches.
fn knn_join_with_unmatched_rows(
    left_partitions: &[Vec<RecordBatch>],
    right_partitions: &[Vec<RecordBatch>],
    query_is_left: bool,
) -> (String, Vec<(i32, i32)>) {
    let k = 3;
    let keep_pair = |l_id: i32, r_id: i32| l_id.rem_euclid(7) == r_id.rem_euclid(7);
    let (knn, matches) = if query_is_left {
        let matches = compute_knn_ground_truth_with_pair_filter(
            left_partitions,
            right_partitions,
            k,
            keep_pair,
        );
        let matches: Vec<_> = matches.into_iter().map(|(l, r, _)| (l, r)).collect();
        (
            format!("ST_KNN(L.geometry, R.geometry, {k}, false)"),
            matches,
        )
    } else {
        let matches = compute_knn_ground_truth_with_pair_filter(
            right_partitions,
            left_partitions,
            k,
            |r_id, l_id| keep_pair(l_id, r_id),
        );
        let matches: Vec<_> = matches.into_iter().map(|(r, l, _)| (l, r)).collect();
        (
            format!("ST_KNN(R.geometry, L.geometry, {k}, false)"),
            matches,
        )
    };
    let left_ids: HashSet<i32> = matches.iter().map(|(l, _)| *l).collect();
    let right_ids: HashSet<i32> = matches.iter().map(|(_, r)| *r).collect();
    assert!(
        ids_of(left_partitions)
            .iter()
            .any(|l| !left_ids.contains(l))
    );
    assert!(
        ids_of(right_partitions)
            .iter()
            .any(|r| !right_ids.contains(r))
    );
    (format!("{knn} AND (L.id % 7) = (R.id % 7)"), matches)
}

/// The rows a join of `L` and `R` of `join_type` gives for the KNN `matches` (pairs of `L.id`
/// and `R.id`): `(L.id, R.id)` with `None` for the side an unmatched row has nothing of, or the
/// one id a semi or anti join gives (as the first of the pair).
fn knn_join_rows_of_join_type(
    matches: &[(i32, i32)],
    left_ids: &[i32],
    right_ids: &[i32],
    join_type: JoinType,
) -> Vec<(Option<i32>, Option<i32>)> {
    let matched_left: HashSet<i32> = matches.iter().map(|(l, _)| *l).collect();
    let matched_right: HashSet<i32> = matches.iter().map(|(_, r)| *r).collect();
    let pairs = matches.iter().map(|(l, r)| (Some(*l), Some(*r)));
    let unmatched_left = left_ids
        .iter()
        .filter(|l| !matched_left.contains(l))
        .map(|l| (Some(*l), None));
    let unmatched_right = right_ids
        .iter()
        .filter(|r| !matched_right.contains(r))
        .map(|r| (None, Some(*r)));
    let one_side = |ids: &[i32], keep: &dyn Fn(&i32) -> bool| {
        ids.iter()
            .filter(|id| keep(id))
            .map(|id| (Some(*id), None))
            .collect::<Vec<_>>()
    };
    let mut rows: Vec<_> = match join_type {
        JoinType::Left => pairs.chain(unmatched_left).collect(),
        JoinType::Right => pairs.chain(unmatched_right).collect(),
        JoinType::Full => pairs.chain(unmatched_left).chain(unmatched_right).collect(),
        JoinType::LeftSemi => one_side(left_ids, &|l| matched_left.contains(l)),
        JoinType::LeftAnti => one_side(left_ids, &|l| !matched_left.contains(l)),
        JoinType::RightSemi => one_side(right_ids, &|r| matched_right.contains(r)),
        JoinType::RightAnti => one_side(right_ids, &|r| !matched_right.contains(r)),
        _ => unreachable!("not tested with {join_type}"),
    };
    rows.sort();
    rows
}

#[rstest]
#[tokio::test]
async fn test_knn_join_with_join_types_correctness(
    #[values(
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
        JoinType::LeftSemi,
        JoinType::LeftAnti,
        JoinType::RightSemi,
        JoinType::RightAnti
    )]
    join_type: JoinType,
    #[values(true, false)] query_is_left: bool,
    #[values(1, 2, 3)] num_partitions: usize,
    #[values(10, 1000)] max_batch_size: usize,
) -> Result<()> {
    // An outer, semi or anti join keeps or drops the rows without a match by the side they are
    // on, whichever side the query side is.
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_knn_test_data((0.1, 10.0), WKB_GEOMETRY)?;
    let options = SpatialJoinOptions {
        debug: SpatialJoinDebugOptions {
            num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(num_partitions),
            ..Default::default()
        },
        ..Default::default()
    };
    let (on, matches) =
        knn_join_with_unmatched_rows(&left_partitions, &right_partitions, query_is_left);
    let sql = match join_type {
        JoinType::Left => format!("SELECT L.id, R.id FROM L LEFT JOIN R ON {on}"),
        JoinType::Right => format!("SELECT L.id, R.id FROM L RIGHT JOIN R ON {on}"),
        JoinType::Full => format!("SELECT L.id, R.id FROM L FULL OUTER JOIN R ON {on}"),
        JoinType::LeftSemi => format!("SELECT L.id FROM L LEFT SEMI JOIN R ON {on}"),
        JoinType::LeftAnti => format!("SELECT L.id FROM L LEFT ANTI JOIN R ON {on}"),
        JoinType::RightSemi => format!("SELECT R.id FROM L RIGHT SEMI JOIN R ON {on}"),
        JoinType::RightAnti => format!("SELECT R.id FROM L RIGHT ANTI JOIN R ON {on}"),
        _ => unreachable!(),
    };
    let expected = knn_join_rows_of_join_type(
        &matches,
        &ids_of(&left_partitions),
        &ids_of(&right_partitions),
        join_type,
    );

    let result = run_spatial_join_query(
        &left_schema,
        &right_schema,
        left_partitions,
        right_partitions,
        Some(options),
        max_batch_size,
        &sql,
    )
    .await;
    // Over several spatial partitions only the joins that keep or filter the query side
    // (outer, semi, and anti) are supported; joins that keep or filter the object side
    // and FULL joins return an error, not wrong rows or a panic.
    let supported_partitioned = matches!(
        (join_type, query_is_left),
        (
            JoinType::Left | JoinType::LeftSemi | JoinType::LeftAnti,
            true
        ) | (
            JoinType::Right | JoinType::RightSemi | JoinType::RightAnti,
            false
        )
    );
    if num_partitions > 1 && !supported_partitioned {
        let err = result.expect_err("expected an error over several spatial partitions");
        assert!(err.to_string().contains("apache/sedona-db#1541"), "{err}");
        return Ok(());
    }
    let batch = result?;
    let ids = |i: usize| {
        let ids = batch
            .column(i)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        ids.iter().collect::<Vec<_>>()
    };
    let mut actual: Vec<_> = if batch.num_columns() == 2 {
        ids(0).into_iter().zip(ids(1)).collect()
    } else {
        ids(0).into_iter().map(|id| (id, None)).collect()
    };
    actual.sort();

    assert_eq!(actual, expected);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_knn_mark_joins(
    #[values(JoinType::LeftMark, JoinType::RightMark)] join_type: JoinType,
    #[values(true, false)] query_is_left: bool,
) -> Result<()> {
    // SQL has no mark join: the KNN join is planned as a LEFT JOIN, then made a mark join, which
    // marks each row of its side by whether it has a match, whichever side the query side is.
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_knn_test_data((0.1, 10.0), WKB_GEOMETRY)?;
    let (on, matches) =
        knn_join_with_unmatched_rows(&left_partitions, &right_partitions, query_is_left);
    let (ids, matched): (Vec<i32>, HashSet<i32>) = match join_type {
        JoinType::LeftMark => (
            ids_of(&left_partitions),
            matches.iter().map(|(l, _)| *l).collect(),
        ),
        _ => (
            ids_of(&right_partitions),
            matches.iter().map(|(_, r)| *r).collect(),
        ),
    };
    let mut expected: Vec<_> = ids.iter().map(|id| (*id, matched.contains(id))).collect();
    expected.sort();

    let options = SpatialJoinOptions::default();
    let ctx = setup_context(Some(options.clone()), 10)?;
    ctx.register_table(
        "L",
        Arc::new(MemTable::try_new(left_schema, left_partitions)?),
    )?;
    ctx.register_table(
        "R",
        Arc::new(MemTable::try_new(right_schema, right_partitions)?),
    )?;
    let df = ctx
        .sql(&format!("SELECT * FROM L LEFT JOIN R ON {on}"))
        .await?;
    let plan = df.create_physical_plan().await?;
    let spatial_join_execs = collect_spatial_join_exec(&plan)?;
    assert_eq!(spatial_join_execs.len(), 1);
    let exec = spatial_join_execs[0];
    let mark_exec = SpatialJoinExec::try_new(
        exec.left.clone(),
        exec.right.clone(),
        exec.on.clone(),
        exec.filter.clone(),
        &join_type,
        None,
        &options,
    )?;

    let batches = datafusion_physical_plan::collect(Arc::new(mark_exec), ctx.task_ctx()).await?;
    let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    let id_column = batch.schema().index_of("id")?;
    let ids = batch
        .column(id_column)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let marks = batch.column(batch.num_columns() - 1);
    let marks = marks
        .as_any()
        .downcast_ref::<arrow_array::BooleanArray>()
        .unwrap();
    let mut actual: Vec<_> = ids
        .values()
        .iter()
        .copied()
        .zip(marks.values().iter())
        .collect();
    actual.sort();

    assert_eq!(actual, expected);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_knn_mark_joins_partitioned_not_implemented(
    #[values(JoinType::LeftMark, JoinType::RightMark)] join_type: JoinType,
    #[values(true, false)] query_is_left: bool,
) -> Result<()> {
    let ((left_schema, left_partitions), (right_schema, right_partitions)) =
        create_knn_test_data((0.1, 10.0), WKB_GEOMETRY)?;
    let (on, _) = knn_join_with_unmatched_rows(&left_partitions, &right_partitions, query_is_left);
    let options = SpatialJoinOptions {
        debug: SpatialJoinDebugOptions {
            num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(2),
            ..Default::default()
        },
        ..Default::default()
    };
    let ctx = setup_context(Some(options.clone()), 10)?;
    ctx.register_table(
        "L",
        Arc::new(MemTable::try_new(left_schema, left_partitions)?),
    )?;
    ctx.register_table(
        "R",
        Arc::new(MemTable::try_new(right_schema, right_partitions)?),
    )?;
    let df = ctx
        .sql(&format!("SELECT * FROM L LEFT JOIN R ON {on}"))
        .await?;
    let plan = df.create_physical_plan().await?;
    let spatial_join_execs = collect_spatial_join_exec(&plan)?;
    assert_eq!(spatial_join_execs.len(), 1);
    let exec = spatial_join_execs[0];
    let mark_exec = SpatialJoinExec::try_new(
        exec.left.clone(),
        exec.right.clone(),
        exec.on.clone(),
        exec.filter.clone(),
        &join_type,
        None,
        &options,
    )?;

    let err = datafusion_physical_plan::collect(Arc::new(mark_exec), ctx.task_ctx())
        .await
        .expect_err("expected partitioned KNN mark join to return not_impl_err");
    assert!(err.to_string().contains("apache/sedona-db#1541"), "{err}");
    Ok(())
}

/// The queries of apache/sedona-db#1515: a LEFT JOIN on ST_KNN keeps a query row none of whose
/// nearest neighbours passes the other conditions, with nulls for the candidates' columns,
/// whatever their types.
#[tokio::test]
async fn test_knn_left_join_keeps_unmatched_query_rows() -> Result<()> {
    let ctx = setup_context(Some(SpatialJoinOptions::default()), 8192)?;
    let query = |rids: [&str; 2], on: &str| {
        format!(
            "WITH l AS (SELECT * FROM (VALUES (1, ST_Point(0.0, 0.0)), (2, ST_Point(100.0, 0.0))) AS t(id, geom)), \
             r AS (SELECT * FROM (VALUES ({}, ST_Point(1.0, 0.0)), ({}, ST_Point(5.0, 0.0))) AS t(rid, geom)) \
             SELECT l.id, r.rid FROM l LEFT JOIN r ON {on} ORDER BY l.id",
            rids[0], rids[1]
        )
    };
    let rows = async |sql: String| -> Result<String> {
        let batches = ctx.sql(&sql).await?.collect().await?;
        Ok(datafusion::arrow::util::pretty::pretty_format_batches(&batches)?.to_string())
    };

    let unmatched = rows(query(
        ["10", "30"],
        "ST_KNN(l.geom, r.geom, 1) AND ST_Distance(l.geom, r.geom) <= 10",
    ))
    .await?;
    assert_eq!(
        unmatched,
        "+----+-----+\n\
         | id | rid |\n\
         +----+-----+\n\
         | 1  | 10  |\n\
         | 2  |     |\n\
         +----+-----+"
    );

    let other_types = rows(query(["'a'", "'c'"], "ST_KNN(l.geom, r.geom, 1)")).await?;
    assert_eq!(
        other_types,
        "+----+-----+\n\
         | id | rid |\n\
         +----+-----+\n\
         | 1  | a   |\n\
         | 2  | c   |\n\
         +----+-----+"
    );
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_knn_join_include_tie_breakers(
    #[values(1, 2, 3, 4)] num_partitions: usize,
    #[values(10, 100)] max_batch_size: usize,
) -> Result<()> {
    // Construct a larger dataset with *guaranteed* exact ties at the kth distance.
    //
    // For each probe point at (10*i, 0), we create two candidate points at (10*i-1, 0)
    // and (10*i+1, 0). Those two candidates are tied (distance = 1).
    // A third candidate at (10*i+2, 0) ensures there are also non-tied options.
    // Spacing by 10 keeps other probes' candidates far enough away that they never interfere.
    //
    // With k=1:
    // - no tie-breakers should return exactly 1 match per probe row.
    // - tie-breakers should return 2 matches per probe row (both ties).
    // ST_KNN's fifth argument asks for tie-breakers or not; without it, the
    // knn_include_tie_breakers option does.
    //
    // The exact choice of which tied row is returned when tie-breakers are disabled is not
    // asserted (it is allowed to be either tied candidate).

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("wkt", DataType::Utf8, false),
    ]));

    let num_probe_rows: i32 = 120;
    let k = 1;

    let input_batches_left = 6;
    let input_batches_right = 6;

    fn make_batches(
        schema: SchemaRef,
        ids: Vec<i32>,
        wkts: Vec<String>,
        num_batches: usize,
    ) -> Result<Vec<RecordBatch>> {
        assert_eq!(ids.len(), wkts.len());
        let total = ids.len();
        let chunk = total.div_ceil(num_batches);

        let mut batches = Vec::new();
        for b in 0..num_batches {
            let start = b * chunk;
            if start >= total {
                break;
            }
            let end = ((b + 1) * chunk).min(total);
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(arrow_array::Int32Array::from(ids[start..end].to_vec())),
                    Arc::new(arrow_array::StringArray::from(
                        wkts[start..end]
                            .iter()
                            .map(|s| s.as_str())
                            .collect::<Vec<_>>(),
                    )),
                ],
            )?;
            batches.push(batch);
        }
        Ok(batches)
    }

    let mut left_ids = Vec::with_capacity(num_probe_rows as usize);
    let mut left_wkts = Vec::with_capacity(num_probe_rows as usize);

    let mut right_ids = Vec::with_capacity((num_probe_rows as usize) * 3);
    let mut right_wkts = Vec::with_capacity((num_probe_rows as usize) * 3);

    for i in 0..num_probe_rows {
        let cx = (i as i64) * 10;
        left_ids.push(i);
        left_wkts.push(format!("POINT ({cx} 0)"));

        // Two tied candidates at distance 1.
        let base = i * 10;
        right_ids.push(base + 1);
        right_wkts.push(format!("POINT ({x} 0)", x = cx - 1));

        right_ids.push(base + 2);
        right_wkts.push(format!("POINT ({x} 0)", x = cx + 1));

        // One non-tied candidate.
        right_ids.push(base + 3);
        right_wkts.push(format!("POINT ({x} 0)", x = cx + 2));
    }

    let left_batches = make_batches(schema.clone(), left_ids, left_wkts, input_batches_left)?;
    let right_batches = make_batches(schema.clone(), right_ids, right_wkts, input_batches_right)?;

    // Put each side into a single MemTable partition, but with multiple batches.
    // This ensures the build/probe collectors see 4–8 batches and the round-robin batch
    // partitioner has something to distribute.
    let left_partitions = vec![left_batches];
    let right_partitions = vec![right_batches];

    let base_options = SpatialJoinOptions {
        debug: SpatialJoinDebugOptions {
            num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(num_partitions),
            ..Default::default()
        },
        ..Default::default()
    };

    // ST_KNN's fifth argument decides over the session's option; without it, the option does.
    for option in [false, true] {
        for argument in [None, Some(false), Some(true)] {
            let tie_argument = argument.map(|a| format!(", {a}")).unwrap_or_default();
            let sql = format!(
                "SELECT L.id AS l_id, R.id AS r_id \
                    FROM L JOIN R \
                    ON ST_KNN(ST_GeomFromWKT(L.wkt), ST_GeomFromWKT(R.wkt), {k}, false{tie_argument})"
            );
            let out = run_spatial_join_query(
                &schema,
                &schema,
                left_partitions.clone(),
                right_partitions.clone(),
                Some(SpatialJoinOptions {
                    knn_include_tie_breakers: option,
                    ..base_options.clone()
                }),
                max_batch_size,
                &sql,
            )
            .await?;
            let combined = arrow::compute::concat_batches(&out.schema(), &[out])?;
            let l_ids = combined
                .column(0)
                .as_any()
                .downcast_ref::<arrow_array::Int32Array>()
                .unwrap();
            let r_ids = combined
                .column(1)
                .as_any()
                .downcast_ref::<arrow_array::Int32Array>()
                .unwrap();

            let mut per_left: std::collections::HashMap<i32, Vec<i32>> =
                std::collections::HashMap::new();
            for i in 0..combined.num_rows() {
                per_left
                    .entry(l_ids.value(i))
                    .or_default()
                    .push(r_ids.value(i));
            }
            assert_eq!(per_left.len() as i32, num_probe_rows);

            let include_tie_breakers = argument.unwrap_or(option);
            for l_id in 0..num_probe_rows {
                let mut r_list = per_left.get(&l_id).unwrap().clone();
                r_list.sort();
                let base = l_id * 10;
                if include_tie_breakers {
                    // Exactly 2 matches per probe row (both tied candidates).
                    assert_eq!(
                        r_list,
                        vec![base + 1, base + 2],
                        "expected both tied nearest neighbors for l_id={l_id} \
                         (option={option}, argument={argument:?})"
                    );
                } else {
                    // Exactly 1 match per probe row.
                    assert_eq!(
                        r_list.len(),
                        1,
                        "expected exactly 1 match for l_id={l_id} \
                         (option={option}, argument={argument:?})"
                    );
                    let r_id = r_list[0];
                    assert!(
                        r_id == base + 1 || r_id == base + 2,
                        "expected a tied nearest neighbor for l_id={l_id}, got r_id={r_id}"
                    );
                }
            }
        }
    }

    Ok(())
}

/// Verify that a filter on the *object* (build / right) side of a KNN join is NOT pushed down
/// into the build side subtree.
///
/// If `PushDownFilter` incorrectly pushes `R.id > 5` below the spatial join, the set of objects
/// considered for the KNN search changes, yielding wrong nearest-neighbor results.
#[tokio::test]
async fn test_knn_join_object_side_filter_not_pushed_down() -> Result<()> {
    let sql = "SELECT L.id, R.id \
               FROM L JOIN R ON ST_KNN(ST_Point(L.x, 0), ST_Point(R.x, 1), 3, false) \
               WHERE R.id > 5";
    let plan = plan_for_filter_pushdown_test(sql).await?;

    let spatial_joins = collect_spatial_join_exec(&plan)?;
    assert_eq!(
        spatial_joins.len(),
        1,
        "expected exactly one SpatialJoinExec"
    );
    let sj = spatial_joins[0];

    // The build (right / object) side must NOT have a FilterExec pushed into it.
    assert!(
        !subtree_contains_filter_exec(&sj.right),
        "FilterExec should NOT be pushed into the object (right/build) side of a KNN join"
    );

    Ok(())
}

/// Verify that for a *non-KNN* spatial join, a filter on the build side IS pushed down
/// (the normal, desirable behaviour).
#[tokio::test]
async fn test_non_knn_join_object_side_filter_is_pushed_down() -> Result<()> {
    let sql = "SELECT L.id, R.id \
               FROM L JOIN R ON ST_Intersects(ST_Buffer(ST_Point(L.x, 0), 1.5), ST_Point(R.x, 1)) \
               WHERE R.id > 5";
    let plan = plan_for_filter_pushdown_test(sql).await?;

    let spatial_joins = collect_spatial_join_exec(&plan)?;
    assert_eq!(
        spatial_joins.len(),
        1,
        "expected exactly one SpatialJoinExec"
    );
    let sj = spatial_joins[0];

    // For non-KNN joins, the filter SHOULD be pushed down to the build side.
    assert!(
        subtree_contains_filter_exec(&sj.right),
        "FilterExec should be pushed into the object (right/build) side of a non-KNN spatial join"
    );

    Ok(())
}

/// Verify that a filter on the *query* (probe / left) side of a KNN join IS automatically pushed
/// down into the query-side subtree.
#[tokio::test]
async fn test_knn_join_query_side_filter_is_pushed_down() -> Result<()> {
    let sql = "SELECT L.id, R.id \
               FROM L JOIN R ON ST_KNN(ST_Point(L.x, 0), ST_Point(R.x, 1), 3, false) \
               WHERE L.id > 5";
    let plan = plan_for_filter_pushdown_test(sql).await?;

    let spatial_joins = collect_spatial_join_exec(&plan)?;
    assert_eq!(
        spatial_joins.len(),
        1,
        "expected exactly one SpatialJoinExec"
    );
    let sj = spatial_joins[0];

    // The query (left / probe) side MUST have a FilterExec pushed into it.
    assert!(
        subtree_contains_filter_exec(&sj.left),
        "FilterExec should be pushed into the query (left/probe) side of a KNN join"
    );

    // The build (right / object) side must NOT have a FilterExec.
    assert!(
        !subtree_contains_filter_exec(&sj.right),
        "FilterExec should NOT be pushed into the object (right/build) side of a KNN join"
    );

    Ok(())
}

/// Verify that when the query side is the *right* child of the join, query-side filters are
/// still correctly pushed down to that side.
#[tokio::test]
async fn test_knn_join_query_side_filter_pushed_down_when_query_is_right() -> Result<()> {
    let sql = "SELECT L.id, R.id \
               FROM L JOIN R ON ST_KNN(ST_Point(R.x, 0), ST_Point(L.x, 1), 3, false) \
               WHERE R.id > 5";
    let plan = plan_for_filter_pushdown_test(sql).await?;

    let spatial_joins = collect_spatial_join_exec(&plan)?;
    assert_eq!(
        spatial_joins.len(),
        1,
        "expected exactly one SpatialJoinExec"
    );
    let sj = spatial_joins[0];

    // In this case, the query (probe) side is the right child. R.id > 5 should be in the right child.
    assert!(
        subtree_contains_filter_exec(&sj.right),
        "FilterExec should be pushed into the query (right/probe) side of a KNN join"
    );

    // The left (object/build) side must NOT have a FilterExec.
    assert!(
        !subtree_contains_filter_exec(&sj.left),
        "FilterExec should NOT be pushed into the object (left/build) side of a KNN join"
    );

    Ok(())
}

/// Verify that when a WHERE clause has both query-side and object-side filters, only the
/// query-side filter is pushed down. The object-side filter must remain above the spatial join.
#[tokio::test]
async fn test_knn_join_mixed_filter_only_query_side_pushed_down() -> Result<()> {
    let sql = "SELECT L.id, R.id \
               FROM L JOIN R ON ST_KNN(ST_Point(L.x, 0), ST_Point(R.x, 1), 3, false) \
               WHERE L.id > 5 AND R.id > 5";
    let plan = plan_for_filter_pushdown_test(sql).await?;

    let spatial_joins = collect_spatial_join_exec(&plan)?;
    assert_eq!(
        spatial_joins.len(),
        1,
        "expected exactly one SpatialJoinExec"
    );
    let sj = spatial_joins[0];

    // Query side (left) should have the L.id > 5 filter pushed in.
    assert!(
        subtree_contains_filter_exec(&sj.left),
        "FilterExec should be pushed into the query (left/probe) side for L.id > 5"
    );

    // Object side (right) must NOT have R.id > 5 pushed in.
    assert!(
        !subtree_contains_filter_exec(&sj.right),
        "FilterExec should NOT be pushed into the object (right/build) side of a KNN join"
    );

    // The R.id > 5 filter should remain above the SpatialJoinExec as a FilterExec.
    // We verify this by checking that the root plan contains a FilterExec above SpatialJoinExec.
    assert!(
        has_filter_exec_above_spatial_join(&plan),
        "R.id > 5 should remain as a FilterExec above SpatialJoinExec"
    );

    Ok(())
}

/// Check if there is a `FilterExec` node that is an ancestor of a `SpatialJoinExec`.
fn has_filter_exec_above_spatial_join(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if plan.downcast_ref::<FilterExec>().is_some() {
        // Check if any descendant of this FilterExec is a SpatialJoinExec
        for child in plan.children() {
            if contains_spatial_join_exec(child) {
                return true;
            }
        }
    }
    // Recurse into children
    for child in plan.children() {
        if has_filter_exec_above_spatial_join(child) {
            return true;
        }
    }
    false
}

/// Check if the plan tree contains a `SpatialJoinExec`.
fn contains_spatial_join_exec(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let mut found = false;
    plan.apply(|node| {
        if node.downcast_ref::<SpatialJoinExec>().is_some() {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .expect("failed to walk plan");
    found
}

/// Recursively check whether any node in the physical plan tree is a `FilterExec`.
fn subtree_contains_filter_exec(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let mut found = false;
    plan.apply(|node| {
        if node.downcast_ref::<FilterExec>().is_some() {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .expect("failed to walk plan");
    found
}

/// Recursively check whether any node in the physical plan tree is a `ProbeShuffleExec`.
fn subtree_contains_probe_shuffle_exec(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let mut found = false;
    plan.apply(|node| {
        if node.downcast_ref::<ProbeShuffleExec>().is_some() {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .expect("failed to walk plan");
    found
}

/// Create a session context with two small tables for filter-pushdown tests.
///
/// L(id INT, x DOUBLE) and R(id INT, x DOUBLE) are all empty, this is just for exercising the
/// plan optimizer and physical planner.
/// Geometry is constructed in SQL via ST_Point so no geometry column exists on the table itself.
async fn plan_for_filter_pushdown_test(sql: &str) -> Result<Arc<dyn ExecutionPlan>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("x", DataType::Float64, false),
    ]));

    let options = SpatialJoinOptions::default();
    let ctx = setup_context(Some(options), 100)?;
    let empty_l: Arc<dyn TableProvider> = Arc::new(EmptyTable::new(schema.clone()));
    let empty_r: Arc<dyn TableProvider> = Arc::new(EmptyTable::new(schema.clone()));
    ctx.register_table("L", empty_l)?;
    ctx.register_table("R", empty_r)?;

    let df = ctx.sql(sql).await?;
    df.create_physical_plan().await
}

/// Regression for apache/sedona-db#1515: LEFT JOIN on ST_KNN must keep unmatched
/// probe (SQL-left) rows with NULL right columns, and must not emit unmatched
/// build (SQL-right) candidates into the left schema.
#[tokio::test]
async fn test_knn_left_join_unmatched_probe_keeps_left_columns() -> Result<()> {
    let options = SpatialJoinOptions {
        spatial_join_reordering: false,
        ..Default::default()
    };
    let ctx = setup_context(Some(options), 30)?;

    // Silent-wrong case from #1515: distance filter drops the only KNN hit for
    // left id=2, so that probe row must appear with NULL rid — not a leftover
    // candidate id shifted into the left column.
    let sql = r#"
        WITH l AS (
            SELECT * FROM (VALUES
                (1, ST_Point(0.0, 0.0)),
                (2, ST_Point(100.0, 0.0))
            ) AS t(id, geom)
        ),
        r AS (
            SELECT * FROM (VALUES
                (10, ST_Point(1.0, 0.0)),
                (30, ST_Point(5.0, 0.0))
            ) AS t(rid, geom)
        )
        SELECT l.id, r.rid
        FROM l LEFT JOIN r
          ON ST_KNN(l.geom, r.geom, 1) AND ST_Distance(l.geom, r.geom) <= 10
        ORDER BY l.id
    "#;

    let batches = ctx.sql(sql).await?.collect().await?;
    let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    assert_eq!(
        batch.num_rows(),
        2,
        "expected one result row per left probe"
    );

    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("l.id should be Int64");
    let rids = batch
        .column(1)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("r.rid should be Int64");

    assert_eq!(ids.value(0), 1);
    assert_eq!(rids.value(0), 10);
    assert_eq!(ids.value(1), 2, "unmatched left id must stay on the left");
    assert!(
        rids.is_null(1),
        "unmatched left row must have NULL right columns"
    );

    Ok(())
}

/// Regression for apache/sedona-db#1515: when left/right key types differ, wrongly
/// emitting unmatched build rows into left columns fails with a schema error.
#[tokio::test]
async fn test_knn_left_join_unmatched_with_mismatched_key_types() -> Result<()> {
    let options = SpatialJoinOptions {
        spatial_join_reordering: false,
        ..Default::default()
    };
    let ctx = setup_context(Some(options), 30)?;

    let sql = r#"
        WITH l AS (
            SELECT * FROM (VALUES
                (1, ST_Point(0.0, 0.0)),
                (2, ST_Point(100.0, 0.0))
            ) AS t(id, geom)
        ),
        r AS (
            SELECT * FROM (VALUES
                ('a', ST_Point(1.0, 0.0)),
                -- Far candidate that is never the 1-NN of either left row, so it
                -- remains an unmatched build row (Utf8). Before the fix this was
                -- emitted into the Int64 left column and failed schema checks.
                ('c', ST_Point(1000.0, 0.0))
            ) AS t(rid, geom)
        )
        SELECT l.id, r.rid
        FROM l LEFT JOIN r ON ST_KNN(l.geom, r.geom, 1)
        ORDER BY l.id
    "#;

    let batches = ctx.sql(sql).await?.collect().await?;
    let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    assert_eq!(batch.num_rows(), 2);

    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("l.id should be Int64");
    let rids = batch
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("r.rid should be Utf8");

    assert_eq!(ids.value(0), 1);
    assert_eq!(rids.value(0), "a");
    assert_eq!(ids.value(1), 2);
    // Both left points are closer to 'a' than to far 'c'.
    assert_eq!(rids.value(1), "a");

    Ok(())
}

/// Partitioned+spill regression for #1519: query-side ON filter under Fixed(4).
///
/// Maintainer @zhangfengcdt observed a panic with `ST_KNN(...) AND l.id % 2 = 0`
/// when `num_spatial_partitions = Fixed(4)`. Unmatched probe emission must not
/// feed null-padded rows into KNNResultsMerger::ingest; emit them after merge.
#[tokio::test]
async fn test_knn_left_join_partitioned_query_filter_keeps_unmatched() -> Result<()> {
    let debug = SpatialJoinDebugOptions {
        num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(4),
        force_spill: true,
        memory_for_intermittent_usage: None,
        ..Default::default()
    };
    let options = SpatialJoinOptions {
        spatial_join_reordering: false,
        debug,
        ..Default::default()
    };
    let ctx = setup_context(Some(options), 30)?;

    // Place the unmatched (odd) row in the middle of the probe batch.
    let left_vals = (0..20)
        .map(|i| format!("({i}, ST_Point({i}.0, 0.0))"))
        .collect::<Vec<_>>()
        .join(",\n                ");
    let right_vals = (0..20)
        .map(|i| format!("({i}, ST_Point({i}.0, 0.1))"))
        .collect::<Vec<_>>()
        .join(",\n                ");

    let sql = format!(
        r#"
        WITH l AS (
            SELECT * FROM (VALUES
                {left_vals}
            ) AS t(id, geom)
        ),
        r AS (
            SELECT * FROM (VALUES
                {right_vals}
            ) AS t(rid, geom)
        )
        SELECT l.id, r.rid
        FROM l LEFT JOIN r
          ON ST_KNN(l.geom, r.geom, 1) AND l.id % 2 = 0
        ORDER BY l.id
        "#
    );
    let batches = ctx.sql(&sql).await?.collect().await?;
    let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    assert_eq!(
        batch.num_rows(),
        20,
        "expected one result row per left probe under Fixed(4)+spill"
    );

    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("l.id should be Int64");
    let rids = batch
        .column(1)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("r.rid should be Int64");

    for i in 0..20 {
        assert_eq!(ids.value(i), i as i64);
        if i % 2 == 0 {
            assert!(!rids.is_null(i), "even left id={i} should match its 1-NN");
            assert_eq!(rids.value(i), i as i64);
        } else {
            assert!(
                rids.is_null(i),
                "odd left id={i} must stay unmatched with NULL rid"
            );
        }
    }

    Ok(())
}

/// Partitioned+spill regression for #1519: object-side ON filter under Fixed(4).
///
/// Maintainer observed dropped left rows with `ST_KNN(...) AND r.rid % 3 = 0`.
/// After merge, probes whose filtered neighbors were all eliminated must still
/// appear as unmatched LEFT rows.
#[tokio::test]
async fn test_knn_left_join_partitioned_object_filter_keeps_unmatched() -> Result<()> {
    let debug = SpatialJoinDebugOptions {
        num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(4),
        force_spill: true,
        memory_for_intermittent_usage: None,
        ..Default::default()
    };
    let options = SpatialJoinOptions {
        spatial_join_reordering: false,
        debug,
        ..Default::default()
    };
    let ctx = setup_context(Some(options), 30)?;

    let left_vals = (0..20)
        .map(|i| format!("({i}, ST_Point({i}.0, 0.0))"))
        .collect::<Vec<_>>()
        .join(",\n                ");
    let right_vals = (0..20)
        .map(|i| format!("({i}, ST_Point({i}.0, 0.1))"))
        .collect::<Vec<_>>()
        .join(",\n                ");

    let sql = format!(
        r#"
        WITH l AS (
            SELECT * FROM (VALUES
                {left_vals}
            ) AS t(id, geom)
        ),
        r AS (
            SELECT * FROM (VALUES
                {right_vals}
            ) AS t(rid, geom)
        )
        SELECT l.id, r.rid
        FROM l LEFT JOIN r
          ON ST_KNN(l.geom, r.geom, 1) AND r.rid % 3 = 0
        ORDER BY l.id
        "#
    );
    let batches = ctx.sql(&sql).await?.collect().await?;
    let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    assert_eq!(
        batch.num_rows(),
        20,
        "expected one result row per left probe under Fixed(4)+spill"
    );

    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("l.id should be Int64");
    let rids = batch
        .column(1)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("r.rid should be Int64");

    for i in 0..20 {
        assert_eq!(ids.value(i), i as i64);
        if i % 3 == 0 {
            assert!(
                !rids.is_null(i),
                "left id={i} whose 1-NN rid%3==0 should match"
            );
            assert_eq!(rids.value(i), i as i64);
        } else {
            assert!(
                rids.is_null(i),
                "left id={i} must stay unmatched when its 1-NN fails the object filter"
            );
        }
    }

    Ok(())
}

/// Same distance-filter unmatched case as the single-partition #1515 regression,
/// but with Fixed(4)+spill so the unmatched row sits mid-batch through the merger.
#[tokio::test]
async fn test_knn_left_join_partitioned_distance_filter_unmatched_mid_batch() -> Result<()> {
    let debug = SpatialJoinDebugOptions {
        num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(4),
        force_spill: true,
        memory_for_intermittent_usage: None,
        ..Default::default()
    };
    let options = SpatialJoinOptions {
        spatial_join_reordering: false,
        debug,
        ..Default::default()
    };
    let ctx = setup_context(Some(options), 30)?;

    // Unmatched probe id=2 is deliberately in the middle of the probe batch.
    let sql = r#"
        WITH l AS (
            SELECT * FROM (VALUES
                (1, ST_Point(0.0, 0.0)),
                (2, ST_Point(100.0, 0.0)),
                (3, ST_Point(2.0, 0.0))
            ) AS t(id, geom)
        ),
        r AS (
            SELECT * FROM (VALUES
                (10, ST_Point(1.0, 0.0)),
                (30, ST_Point(5.0, 0.0))
            ) AS t(rid, geom)
        )
        SELECT l.id, r.rid
        FROM l LEFT JOIN r
          ON ST_KNN(l.geom, r.geom, 1) AND ST_Distance(l.geom, r.geom) <= 10
        ORDER BY l.id
    "#;
    let batches = ctx.sql(sql).await?.collect().await?;
    let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    assert_eq!(batch.num_rows(), 3);

    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("l.id should be Int64");
    let rids = batch
        .column(1)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("r.rid should be Int64");

    assert_eq!(ids.value(0), 1);
    assert_eq!(rids.value(0), 10);
    assert_eq!(ids.value(1), 2, "unmatched mid-batch left id must stay");
    assert!(
        rids.is_null(1),
        "unmatched mid-batch row must have NULL rid"
    );
    assert_eq!(ids.value(2), 3);
    assert_eq!(rids.value(2), 10);

    Ok(())
}

/// Partitioned+spill regression for #1519: all-NULL candidate geometries.
///
/// Maintainer @jiayuasu observed that under Fixed(4)+force_spill, probes with
/// zero raw KNN candidates never reach KNNResultsMerger, so the unmatched-index
/// path cannot emit outer rows. Base returns three NULL-padded rows; head
/// returned none.
#[tokio::test]
async fn test_knn_left_join_partitioned_all_null_candidates_keeps_unmatched() -> Result<()> {
    let debug = SpatialJoinDebugOptions {
        num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(4),
        force_spill: true,
        memory_for_intermittent_usage: None,
        ..Default::default()
    };
    let options = SpatialJoinOptions {
        spatial_join_reordering: false,
        debug,
        ..Default::default()
    };
    let ctx = setup_context(Some(options), 3)?;

    let sql = r#"
        WITH l AS (
          SELECT id, ST_Point(x, 0.0) AS geom
          FROM (VALUES (1, 0.0), (2, 10.0), (3, 20.0)) AS t(id, x)
        ), r AS (
          SELECT rid, ST_GeomFromText(wkt) AS geom
          FROM (VALUES
            (100, CAST(NULL AS VARCHAR)),
            (101, CAST(NULL AS VARCHAR)),
            (102, CAST(NULL AS VARCHAR))
          ) AS t(rid, wkt)
        )
        SELECT l.id, r.rid
        FROM r RIGHT JOIN l ON ST_KNN(l.geom, r.geom, 1)
        ORDER BY l.id
    "#;
    let batches = ctx.sql(sql).await?.collect().await?;
    let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    assert_eq!(
        batch.num_rows(),
        3,
        "all-NULL candidates under Fixed(4)+spill must keep left rows"
    );

    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("l.id should be Int64");
    let rids = batch
        .column(1)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("r.rid should be Int64");

    assert_eq!(ids.value(0), 1);
    assert!(rids.is_null(0));
    assert_eq!(ids.value(1), 2);
    assert!(rids.is_null(1));
    assert_eq!(ids.value(2), 3);
    assert!(rids.is_null(2));

    Ok(())
}

/// Same all-NULL candidates case with k=0 (always zero raw neighbors).
#[tokio::test]
async fn test_knn_left_join_partitioned_k0_all_null_candidates_keeps_unmatched() -> Result<()> {
    let debug = SpatialJoinDebugOptions {
        num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(4),
        force_spill: true,
        memory_for_intermittent_usage: None,
        ..Default::default()
    };
    let options = SpatialJoinOptions {
        spatial_join_reordering: false,
        debug,
        ..Default::default()
    };
    let ctx = setup_context(Some(options), 3)?;

    let sql = r#"
        WITH l AS (
          SELECT id, ST_Point(x, 0.0) AS geom
          FROM (VALUES (1, 0.0), (2, 10.0), (3, 20.0)) AS t(id, x)
        ), r AS (
          SELECT rid, ST_GeomFromText(wkt) AS geom
          FROM (VALUES
            (100, CAST(NULL AS VARCHAR)),
            (101, CAST(NULL AS VARCHAR)),
            (102, CAST(NULL AS VARCHAR))
          ) AS t(rid, wkt)
        )
        SELECT l.id, r.rid
        FROM r RIGHT JOIN l ON ST_KNN(l.geom, r.geom, 0)
        ORDER BY l.id
    "#;
    let batches = ctx.sql(sql).await?.collect().await?;
    let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
    assert_eq!(
        batch.num_rows(),
        3,
        "k=0 under Fixed(4)+spill must keep left rows"
    );

    let ids = batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("l.id should be Int64");
    let rids = batch
        .column(1)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("r.rid should be Int64");

    for i in 0..3 {
        assert_eq!(ids.value(i), (i as i64) + 1);
        assert!(rids.is_null(i));
    }

    Ok(())
}

/// Helper to run a query-keeping KNN semi/anti SQL query with the given partition count,
/// returning sorted query IDs (and checking schema width == 1).
#[allow(clippy::too_many_arguments)]
async fn run_query_keeping_knn_semi_anti_ids(
    join_type: JoinType,
    num_partitions: usize,
    batch_size: usize,
    force_spill: bool,
    include_tie_breakers: bool,
    queries_sql: &str,
    objects_sql: &str,
    k: usize,
    extra_filter: &str,
) -> Result<Vec<i64>> {
    let options = SpatialJoinOptions {
        spatial_join_reordering: false,
        knn_include_tie_breakers: include_tie_breakers,
        debug: SpatialJoinDebugOptions {
            num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(num_partitions),
            force_spill,
            memory_for_intermittent_usage: None,
            ..Default::default()
        },
        ..Default::default()
    };
    let ctx = setup_context(Some(options), batch_size)?;
    let filter_clause = if extra_filter.is_empty() {
        String::new()
    } else {
        format!(" AND {extra_filter}")
    };
    let sql = match join_type {
        JoinType::LeftSemi => format!(
            "WITH q AS ({queries_sql}), c AS ({objects_sql}) \
             SELECT q.id FROM q LEFT SEMI JOIN c ON ST_KNN(q.geom, c.geom, {k}){filter_clause}"
        ),
        JoinType::LeftAnti => format!(
            "WITH q AS ({queries_sql}), c AS ({objects_sql}) \
             SELECT q.id FROM q LEFT ANTI JOIN c ON ST_KNN(q.geom, c.geom, {k}){filter_clause}"
        ),
        JoinType::RightSemi => format!(
            "WITH q AS ({queries_sql}), c AS ({objects_sql}) \
             SELECT q.id FROM c RIGHT SEMI JOIN q ON ST_KNN(q.geom, c.geom, {k}){filter_clause}"
        ),
        JoinType::RightAnti => format!(
            "WITH q AS ({queries_sql}), c AS ({objects_sql}) \
             SELECT q.id FROM c RIGHT ANTI JOIN q ON ST_KNN(q.geom, c.geom, {k}){filter_clause}"
        ),
        other => unreachable!("unexpected join type: {other:?}"),
    };
    let batches = ctx.sql(&sql).await?.collect().await?;
    let mut ids = Vec::new();
    for batch in batches {
        assert_eq!(
            batch.num_columns(),
            1,
            "semi/anti output must contain only the query-side column"
        );
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<arrow_array::Int64Array>()
            .expect("q.id should be Int64");
        for i in 0..col.len() {
            ids.push(col.value(i));
        }
    }
    ids.sort();
    Ok(ids)
}

#[rstest]
#[tokio::test]
async fn test_knn_semi_anti_partitioned_top_k_before_filter(
    #[values(
        JoinType::LeftSemi,
        JoinType::LeftAnti,
        JoinType::RightSemi,
        JoinType::RightAnti
    )]
    join_type: JoinType,
    #[values(2, 3)] num_partitions: usize,
    #[values(2, 100)] batch_size: usize,
) -> Result<()> {
    // Query 1: closest neighbor (10) fails filter, farther neighbor (11) passes -> dropped after top-1 merge.
    // Query 2: reversed coordinates so the closer failing neighbor is on the opposite side of the partition split.
    // Query 3: matches multiple neighbors across partitions -> semi emits once, anti excludes.
    // Query 4: NULL query geometry -> semi excludes, anti includes.
    // Query 5: disjoint filter tag -> semi excludes, anti includes.
    let queries_sql = r#"
        SELECT id, tag, ST_GeomFromText(wkt) AS geom
        FROM (VALUES
            (1, 1, 'POINT (0 0)'),
            (2, 2, 'POINT (100 0)'),
            (3, 3, 'POINT (50 0)'),
            (4, 3, CAST(NULL AS VARCHAR)),
            (5, 99, 'POINT (50 0)')
        ) AS t(id, tag, wkt)
    "#;
    let objects_sql = r#"
        SELECT cid, tag, ST_Point(x, 0.0) AS geom
        FROM (VALUES
            (10, 0, 1.0),
            (11, 1, 80.0),
            (20, 0, 99.0),
            (21, 2, 20.0),
            (30, 3, 45.0),
            (31, 3, 55.0),
            (32, 3, 10.0),
            (33, 3, 90.0)
        ) AS t(cid, tag, x)
    "#;
    let expected = match join_type {
        JoinType::LeftSemi | JoinType::RightSemi => vec![3],
        JoinType::LeftAnti | JoinType::RightAnti => vec![1, 2, 4, 5],
        _ => unreachable!(),
    };

    let baseline = run_query_keeping_knn_semi_anti_ids(
        join_type,
        1,
        batch_size,
        false,
        false,
        queries_sql,
        objects_sql,
        1,
        "q.tag = c.tag",
    )
    .await?;
    assert_eq!(baseline, expected);

    let actual = run_query_keeping_knn_semi_anti_ids(
        join_type,
        num_partitions,
        batch_size,
        true,
        false,
        queries_sql,
        objects_sql,
        1,
        "q.tag = c.tag",
    )
    .await?;
    assert_eq!(actual, baseline);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_knn_semi_anti_partitioned_duplicate_suppression(
    #[values(
        JoinType::LeftSemi,
        JoinType::LeftAnti,
        JoinType::RightSemi,
        JoinType::RightAnti
    )]
    join_type: JoinType,
    #[values(2, 3)] num_partitions: usize,
    #[values(1, 2, 100)] batch_size: usize,
) -> Result<()> {
    // k = 3 spans multiple partitions and splits a single probe row across batch_size = 1/2 slices.
    let queries_sql = r#"
        SELECT id, tag, ST_Point(x, 0.0) AS geom
        FROM (VALUES
            (1, 1, 50.0),
            (2, 1, 10.0),
            (3, 9, 90.0)
        ) AS t(id, tag, x)
    "#;
    let objects_sql = r#"
        SELECT cid, tag, ST_Point(x, 0.0) AS geom
        FROM (VALUES
            (10, 1, 49.0),
            (11, 1, 51.0),
            (12, 1, 52.0),
            (13, 1, 9.0),
            (14, 1, 11.0),
            (15, 1, 12.0),
            (16, 0, 89.0),
            (17, 0, 91.0),
            (18, 0, 92.0)
        ) AS t(cid, tag, x)
    "#;
    let expected = match join_type {
        JoinType::LeftSemi | JoinType::RightSemi => vec![1, 2],
        JoinType::LeftAnti | JoinType::RightAnti => vec![3],
        _ => unreachable!(),
    };

    let baseline = run_query_keeping_knn_semi_anti_ids(
        join_type,
        1,
        batch_size,
        false,
        false,
        queries_sql,
        objects_sql,
        3,
        "q.tag = c.tag",
    )
    .await?;
    assert_eq!(baseline, expected);

    let actual = run_query_keeping_knn_semi_anti_ids(
        join_type,
        num_partitions,
        batch_size,
        true,
        false,
        queries_sql,
        objects_sql,
        3,
        "q.tag = c.tag",
    )
    .await?;
    assert_eq!(actual, baseline);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_knn_semi_anti_partitioned_k0_and_all_null_candidates(
    #[values(
        JoinType::LeftSemi,
        JoinType::LeftAnti,
        JoinType::RightSemi,
        JoinType::RightAnti
    )]
    join_type: JoinType,
    #[values(2, 3)] num_partitions: usize,
    #[values(false, true)] all_null_candidates: bool,
) -> Result<()> {
    let queries_sql = r#"
        SELECT id, ST_GeomFromText(wkt) AS geom
        FROM (VALUES
            (1, 'POINT (0 0)'),
            (2, 'POINT (10 0)'),
            (3, CAST(NULL AS VARCHAR))
        ) AS t(id, wkt)
    "#;
    let objects_sql = if all_null_candidates {
        r#"
            SELECT cid, ST_GeomFromText(wkt) AS geom
            FROM (VALUES
                (100, CAST(NULL AS VARCHAR)),
                (101, CAST(NULL AS VARCHAR)),
                (102, CAST(NULL AS VARCHAR))
            ) AS t(cid, wkt)
        "#
    } else {
        r#"
            SELECT cid, ST_Point(x, 0.0) AS geom
            FROM (VALUES
                (100, 0.0),
                (101, 10.0),
                (102, 20.0)
            ) AS t(cid, x)
        "#
    };
    let k = if all_null_candidates { 1 } else { 0 };
    let expected = match join_type {
        JoinType::LeftSemi | JoinType::RightSemi => vec![],
        JoinType::LeftAnti | JoinType::RightAnti => vec![1, 2, 3],
        _ => unreachable!(),
    };

    let baseline = run_query_keeping_knn_semi_anti_ids(
        join_type,
        1,
        2,
        false,
        false,
        queries_sql,
        objects_sql,
        k,
        "",
    )
    .await?;
    assert_eq!(baseline, expected);

    let actual = run_query_keeping_knn_semi_anti_ids(
        join_type,
        num_partitions,
        2,
        true,
        false,
        queries_sql,
        objects_sql,
        k,
        "",
    )
    .await?;
    assert_eq!(actual, baseline);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_knn_semi_anti_partitioned_tie_breakers(
    #[values(
        JoinType::LeftSemi,
        JoinType::LeftAnti,
        JoinType::RightSemi,
        JoinType::RightAnti
    )]
    join_type: JoinType,
    #[values(false, true)] include_tie_breakers: bool,
    #[values(2, 3)] num_partitions: usize,
) -> Result<()> {
    // Equidistant candidates across partitions:
    // Query 1 has two equidistant candidates (d = 10), both passing when include_tie_breakers = true;
    // when include_tie_breakers = false, only one slot is kept so both passing ensures deterministic parity.
    // Query 2 has two equidistant candidates (d = 10), neither passing the filter.
    let queries_sql = r#"
        SELECT id, tag, ST_Point(x, 0.0) AS geom
        FROM (VALUES
            (1, 1, 50.0),
            (2, 9, 150.0)
        ) AS t(id, tag, x)
    "#;
    let objects_sql = r#"
        SELECT cid, tag, ST_Point(x, 0.0) AS geom
        FROM (VALUES
            (10, 1, 40.0),
            (11, 1, 60.0),
            (12, 0, 140.0),
            (13, 0, 160.0)
        ) AS t(cid, tag, x)
    "#;
    let expected = match join_type {
        JoinType::LeftSemi | JoinType::RightSemi => vec![1],
        JoinType::LeftAnti | JoinType::RightAnti => vec![2],
        _ => unreachable!(),
    };
    let baseline = run_query_keeping_knn_semi_anti_ids(
        join_type,
        1,
        2,
        false,
        include_tie_breakers,
        queries_sql,
        objects_sql,
        1,
        "q.tag = c.tag",
    )
    .await?;
    assert_eq!(baseline, expected);
    let actual = run_query_keeping_knn_semi_anti_ids(
        join_type,
        num_partitions,
        2,
        true,
        include_tie_breakers,
        queries_sql,
        objects_sql,
        1,
        "q.tag = c.tag",
    )
    .await?;
    assert_eq!(actual, baseline);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_knn_semi_anti_partitioned_empty_schema_projection(
    #[values(
        JoinType::LeftSemi,
        JoinType::LeftAnti,
        JoinType::RightSemi,
        JoinType::RightAnti
    )]
    join_type: JoinType,
) -> Result<()> {
    let run = |num_partitions: usize, force_spill: bool, proj: Option<Vec<usize>>| async move {
        let options = SpatialJoinOptions {
            spatial_join_reordering: false,
            debug: SpatialJoinDebugOptions {
                num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(num_partitions),
                force_spill,
                memory_for_intermittent_usage: None,
                ..Default::default()
            },
            ..Default::default()
        };
        let ctx = setup_context(Some(options), 2)?;
        let join_clause = match join_type {
            JoinType::LeftSemi => "q LEFT SEMI JOIN c",
            JoinType::LeftAnti => "q LEFT ANTI JOIN c",
            JoinType::RightSemi => "c RIGHT SEMI JOIN q",
            JoinType::RightAnti => "c RIGHT ANTI JOIN q",
            _ => unreachable!(),
        };
        let sql = format!(
            "WITH q AS ( \
               SELECT id, tag, ST_GeomFromText(wkt) AS geom FROM (VALUES \
                 (1, 1, 'POINT (0 0)'), \
                 (2, 2, 'POINT (50 0)'), \
                 (3, 2, CAST(NULL AS VARCHAR)) \
               ) AS t(id, tag, wkt) \
             ), c AS ( \
               SELECT cid, tag, ST_Point(x, 0.0) AS geom FROM (VALUES \
                 (10, 0, 1.0), \
                 (11, 1, 80.0), \
                 (12, 2, 49.0), \
                 (13, 2, 51.0) \
               ) AS t(cid, tag, x) \
             ) \
             SELECT q.id FROM {join_clause} ON ST_KNN(q.geom, c.geom, 1) AND q.tag = c.tag"
        );
        let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
        let spatial_join_execs = collect_spatial_join_exec(&plan)?;
        assert_eq!(spatial_join_execs.len(), 1);
        let proj_exec = spatial_join_execs[0].with_projection(proj.clone())?;
        if let Some(ref p) = proj {
            assert_eq!(proj_exec.schema().fields().len(), p.len());
        }
        let batches =
            datafusion_physical_plan::collect(Arc::new(proj_exec), ctx.task_ctx()).await?;
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        Ok::<usize, datafusion_common::DataFusionError>(total_rows)
    };

    let expected = match join_type {
        JoinType::LeftSemi | JoinType::RightSemi => 1,
        JoinType::LeftAnti | JoinType::RightAnti => 2,
        _ => unreachable!(),
    };
    assert_eq!(run(1, false, Some(vec![])).await?, expected);
    assert_eq!(run(3, true, None).await?, expected);
    assert_eq!(run(3, true, Some(vec![])).await?, expected);
    Ok(())
}

#[rstest]
#[tokio::test]
async fn test_knn_left_anti_partitioned_wide_payload_matches_baseline(
    #[values(2, 100)] batch_size: usize,
) -> Result<()> {
    let payload_a = "a".repeat(1024);
    let payload_b = "b".repeat(1024);
    let payload_c = "c".repeat(1024);
    let payload_d = "d".repeat(1024);
    let run = |num_partitions: usize, force_spill: bool| {
        let sql = format!(
            r#"
            WITH q AS (
                SELECT id, tag, payload, ST_GeomFromText(wkt) AS geom
                FROM (VALUES
                    (1, 1, '{payload_a}', 'POINT (0 0)'),
                    (2, 1, '{payload_b}', 'POINT (10 0)'),
                    (3, 2, '{payload_c}', 'POINT (20 0)'),
                    (4, 2, '{payload_d}', CAST(NULL AS VARCHAR))
                ) AS t(id, tag, payload, wkt)
            ), c AS (
                SELECT cid, tag, ST_Point(x, 0.0) AS geom
                FROM (VALUES
                    (10, 0, 1.0),
                    (11, 1, 2.0),
                    (20, 0, 11.0),
                    (21, 0, 12.0),
                    (30, 2, 20.5)
                ) AS t(cid, tag, x)
            )
            SELECT q.id, q.payload
            FROM q LEFT ANTI JOIN c
            ON ST_KNN(q.geom, c.geom, 2) AND q.tag = c.tag
            ORDER BY q.id
        "#
        );
        async move {
            let options = SpatialJoinOptions {
                spatial_join_reordering: false,
                debug: SpatialJoinDebugOptions {
                    num_spatial_partitions: NumSpatialPartitionsConfig::Fixed(num_partitions),
                    force_spill,
                    memory_for_intermittent_usage: None,
                    ..Default::default()
                },
                ..Default::default()
            };
            let ctx = setup_context(Some(options), batch_size)?;
            let batches = ctx.sql(&sql).await?.collect().await?;
            let batch = arrow::compute::concat_batches(&batches[0].schema(), &batches)?;
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
                .expect("q.id should be Int64");
            let payloads = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("q.payload should be Utf8");
            Ok::<Vec<(i64, String)>, datafusion_common::DataFusionError>(
                (0..batch.num_rows())
                    .map(|i| (ids.value(i), payloads.value(i).to_string()))
                    .collect(),
            )
        }
    };

    let expected = vec![(2, payload_b.clone()), (4, payload_d.clone())];
    let baseline = run(1, false).await?;
    assert_eq!(baseline, expected);
    let actual = run(3, true).await?;
    assert_eq!(actual, baseline);
    Ok(())
}

// A spatial join must return `Poll::Pending` now and then while it works, even when it has
// no output yet. A query is cancelled by dropping its stream, which only takes effect at
// such a point (#1554).

fn circle_wkt(cx: f64, cy: f64, r: f64, n: usize) -> String {
    let mut coords: Vec<String> = (0..n)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * (i as f64) / (n as f64);
            format!("{} {}", cx + r * a.cos(), cy + r * a.sin())
        })
        .collect();
    coords.push(coords[0].clone());
    format!("POLYGON (({}))", coords.join(", "))
}

/// `n` grid points, 101 per row and 0.4 apart, all inside
/// `circle_wkt(50.0, 50.0, 45.0, 64)` for `n` up to 15,000.
fn grid_points(n: usize) -> Vec<String> {
    (0..n)
        .map(|i| {
            let x = 30.0 + (i % 101) as f64 * 0.4;
            let y = 30.0 + (i / 101) as f64 * 0.4;
            format!("POINT ({x} {y})")
        })
        .collect()
}

/// A one-batch table with an `id` column and a `geometry` column from WKT.
fn wkt_table(ids: Vec<i32>, wkts: &[String]) -> Result<Arc<dyn TableProvider>> {
    wkt_table_in_batches(ids, wkts, wkts.len())
}

/// Like [`wkt_table`], in batches of `rows_per_batch` rows.
fn wkt_table_in_batches(
    ids: Vec<i32>,
    wkts: &[String],
    rows_per_batch: usize,
) -> Result<Arc<dyn TableProvider>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        WKB_GEOMETRY.to_storage_field("geometry", true)?,
    ]));
    let wkts: Vec<Option<&str>> = wkts.iter().map(|wkt| Some(wkt.as_str())).collect();
    let batches = ids
        .chunks(rows_per_batch)
        .zip(wkts.chunks(rows_per_batch))
        .map(|(ids, wkts)| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(ids.to_vec())),
                    sedona_testing::create::create_array_storage(wkts, &WKB_GEOMETRY),
                ],
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(Arc::new(MemTable::try_new(schema, vec![batches])?))
}

/// Options that make the join yield at every check instead of after 10 ms of work, so
/// that tests can count the yields.
fn yield_at_every_check() -> SpatialJoinOptions {
    SpatialJoinOptions {
        debug: SpatialJoinDebugOptions {
            yield_interval_ms: Some(0),
            ..Default::default()
        },
        ..Default::default()
    }
}

#[derive(Debug, Default)]
struct PollCounts {
    rows: usize,
    pending: usize,
    pending_after_first_batch: usize,
    /// `Pending`s for which the task was woken during the poll itself, instead of by
    /// Tokio after its timers and IO have run.
    woken_during_poll: usize,
}

impl PollCounts {
    /// Checks that the join's yields leave waking the task to Tokio. Waiting for the
    /// build side (a `futures` `Shared` future) may wake the task once during a poll.
    fn assert_yields_are_deferred(&self) {
        assert!(self.woken_during_poll <= 1, "{self:?}");
    }
}

/// A waker that counts its wakes and passes them on.
struct CountingWaker {
    inner: std::task::Waker,
    wakes: std::sync::atomic::AtomicUsize,
}

impl std::task::Wake for CountingWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.wakes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.inner.wake_by_ref();
    }
}

/// Polls `stream` to completion in a spawned Tokio task and counts how often it returns
/// `Poll::Pending`. The task is polled again only when the stream has it woken, so each
/// count is a real return to the scheduler, with a fresh task budget after it.
async fn count_pending_polls(stream: SendableRecordBatchStream) -> Result<PollCounts> {
    tokio::spawn(async move {
        let mut stream = stream;
        let mut counts = PollCounts::default();
        loop {
            let next = futures::future::poll_fn(|cx| {
                let waker = Arc::new(CountingWaker {
                    inner: cx.waker().clone(),
                    wakes: std::sync::atomic::AtomicUsize::new(0),
                });
                let poll = futures::StreamExt::poll_next_unpin(
                    &mut stream,
                    &mut std::task::Context::from_waker(&Arc::clone(&waker).into()),
                );
                if poll.is_pending() {
                    counts.pending += 1;
                    if counts.rows > 0 {
                        counts.pending_after_first_batch += 1;
                    }
                    if waker.wakes.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                        counts.woken_during_poll += 1;
                    }
                }
                poll
            })
            .await;
            match next {
                None => return Ok(counts),
                Some(batch) => counts.rows += batch?.num_rows(),
            }
        }
    })
    .await
    .expect("polling task panicked")
}

/// Plans `sql` on one partition, so that the whole join runs in one stream.
async fn single_partition_plan(ctx: &SessionContext, sql: &str) -> Result<Arc<dyn ExecutionPlan>> {
    ctx.sql("SET datafusion.execution.target_partitions = 1")
        .await?
        .collect()
        .await?;
    let plan = ctx.sql(sql).await?.create_physical_plan().await?;
    assert_eq!(collect_spatial_join_exec(&plan)?.len(), 1);
    Ok(plan)
}

/// Executes the [`single_partition_plan`] of `sql`.
async fn single_partition_stream(
    ctx: &SessionContext,
    sql: &str,
) -> Result<SendableRecordBatchStream> {
    let plan = single_partition_plan(ctx, sql).await?;
    datafusion_physical_plan::execute_stream(plan, ctx.task_ctx())
}

/// A selective range join (every probe row has a candidate, none matches) must yield
/// while it refines.
#[tokio::test]
async fn test_range_join_yields_while_refining() -> Result<()> {
    let ctx = setup_context(Some(yield_at_every_check()), 8192)?;
    ctx.register_table(
        "L",
        wkt_table(vec![1], &[circle_wkt(50.0, 50.0, 45.0, 64)])?,
    )?;
    ctx.register_table("R", wkt_table((0..8192).collect(), &grid_points(8192))?)?;
    let stream = single_partition_stream(
        &ctx,
        "SELECT L.id, R.id FROM L JOIN R ON ST_Touches(L.geometry, R.geometry)",
    )
    .await?;
    let counts = count_pending_polls(stream).await?;
    counts.assert_yields_are_deferred();
    assert_eq!(counts.rows, 0);
    // With the interval at 0, the join yields at every probe row.
    assert!(counts.pending >= 8192, "{counts:?}");
    Ok(())
}

/// One probe row with many candidates, none of them matching, must yield while its
/// candidates are refined, not only before and after the row.
#[tokio::test]
async fn test_range_join_yields_within_a_probe_row() -> Result<()> {
    let options = SpatialJoinOptions {
        repartition_probe_side: false,
        spatial_join_reordering: false,
        ..yield_at_every_check()
    };
    let ctx = setup_context(Some(options), 8192)?;
    // L stays the build side, so the one point of R is one probe row with 4,096
    // candidates, fewer than the 16,384 that are refined in parallel. It touches none.
    let circle = circle_wkt(50.0, 50.0, 45.0, 64);
    ctx.register_table("L", wkt_table((0..4096).collect(), &vec![circle; 4096])?)?;
    ctx.register_table("R", wkt_table(vec![1], &grid_points(1))?)?;
    let stream = single_partition_stream(
        &ctx,
        "SELECT L.id, R.id FROM L JOIN R ON ST_Touches(L.geometry, R.geometry)",
    )
    .await?;
    let counts = count_pending_polls(stream).await?;
    counts.assert_yields_are_deferred();
    assert_eq!(counts.rows, 0);
    // With the interval at 0, the join yields before every piece of 64 candidates.
    assert!(counts.pending >= 4096 / 64, "{counts:?}");
    Ok(())
}

/// Probe rows with many candidates are refined in pieces, and, with the interval at 0,
/// pause between them. Every library and execution mode must still find all the matches.
#[rstest]
#[tokio::test]
async fn test_range_join_with_many_candidates_per_row(
    #[values(SpatialLibrary::Geo, SpatialLibrary::Geos, SpatialLibrary::Tg)]
    spatial_library: SpatialLibrary,
    #[values(
        ExecutionMode::PrepareNone,
        ExecutionMode::PrepareBuild,
        ExecutionMode::PrepareProbe,
        ExecutionMode::Speculative(20)
    )]
    execution_mode: ExecutionMode,
    #[values(None, Some(0))] yield_interval_ms: Option<u64>,
) -> Result<()> {
    let options = SpatialJoinOptions {
        spatial_library,
        execution_mode,
        spatial_join_reordering: false,
        debug: SpatialJoinDebugOptions {
            yield_interval_ms,
            ..Default::default()
        },
        ..Default::default()
    };
    let ctx = setup_context(Some(options), 64)?;
    // 400 squares of side 10 whose lower-left corners are 0.5 apart, and 256 points 1
    // apart: most points are in more than 64 squares.
    let squares: Vec<(f64, f64)> = (0..400)
        .map(|i| ((i % 20) as f64 * 0.5, (i / 20) as f64 * 0.5))
        .collect();
    let points: Vec<(f64, f64)> = (0..256)
        .map(|i| (0.25 + (i % 16) as f64, 0.25 + (i / 16) as f64))
        .collect();
    let square_wkts: Vec<String> = squares
        .iter()
        .map(|(x, y)| {
            let (x2, y2) = (x + 10.0, y + 10.0);
            format!("POLYGON (({x} {y}, {x} {y2}, {x2} {y2}, {x2} {y}, {x} {y}))")
        })
        .collect();
    let point_wkts: Vec<String> = points
        .iter()
        .map(|(x, y)| format!("POINT ({x} {y})"))
        .collect();
    ctx.register_table("L", wkt_table((0..400).collect(), &square_wkts)?)?;
    ctx.register_table(
        "R",
        wkt_table_in_batches((0..256).collect(), &point_wkts, 64)?,
    )?;

    let batches = ctx
        .sql("SELECT L.id, R.id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry)")
        .await?
        .collect()
        .await?;
    let mut actual = Vec::new();
    for batch in &batches {
        let left = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        let right = batch
            .column(1)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        actual.extend(
            left.values()
                .iter()
                .copied()
                .zip(right.values().iter().copied()),
        );
    }
    actual.sort();

    let mut expected = Vec::new();
    for (l, (x, y)) in squares.iter().enumerate() {
        for (r, (px, py)) in points.iter().enumerate() {
            if x <= px && *px <= x + 10.0 && y <= py && *py <= y + 10.0 {
                expected.push((l as i32, r as i32));
            }
        }
    }
    assert_eq!(expected.len(), 33_856);
    assert_eq!(actual, expected);
    Ok(())
}

/// A KNN join whose join filter rejects every neighbor produces no output; it must still
/// yield while it probes.
#[tokio::test]
async fn test_knn_join_yields_while_probing() -> Result<()> {
    let ctx = setup_context(Some(yield_at_every_check()), 8192)?;
    ctx.register_table("L", wkt_table((0..16).collect(), &grid_points(16))?)?;
    ctx.register_table("R", wkt_table((0..8192).collect(), &grid_points(8192))?)?;
    let stream = single_partition_stream(
        &ctx,
        "SELECT L.id, R.id FROM L JOIN R ON ST_KNN(R.geometry, L.geometry, 1, false) AND L.id > R.id + 100000",
    )
    .await?;
    let counts = count_pending_polls(stream).await?;
    counts.assert_yields_are_deferred();
    assert_eq!(counts.rows, 0);
    // With the interval at 0, the join yields after every probe row.
    assert!(counts.pending >= 8192, "{counts:?}");
    Ok(())
}

/// A range join over many small probe batches whose rows hit nothing in the index does
/// little work per batch and has no output; it must still yield between batches.
#[tokio::test]
async fn test_range_join_yields_between_probe_batches() -> Result<()> {
    // Batches of 8 rows, so that the probe side reaches the join as 64 batches, and no
    // probe-side shuffle, whose channel would return `Pending` between batches by itself.
    let options = SpatialJoinOptions {
        repartition_probe_side: false,
        ..yield_at_every_check()
    };
    let ctx = setup_context(Some(options), 8)?;
    ctx.register_table(
        "L",
        wkt_table(vec![1], &[circle_wkt(50.0, 50.0, 45.0, 64)])?,
    )?;
    // 512 points far from the circle: no probe row has a candidate, so no row is refined.
    let far_points: Vec<String> = (0..512)
        .map(|i| format!("POINT ({} 1000)", 1000 + i))
        .collect();
    ctx.register_table(
        "R",
        wkt_table_in_batches((0..512).collect(), &far_points, 8)?,
    )?;
    let stream = single_partition_stream(
        &ctx,
        "SELECT L.id, R.id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry)",
    )
    .await?;
    let counts = count_pending_polls(stream).await?;
    counts.assert_yields_are_deferred();
    assert_eq!(counts.rows, 0);
    assert!(counts.pending >= 64, "{counts:?}");
    Ok(())
}

/// The check made once per index query also covers probe batches whose rows are never
/// searched, such as empty geometries, and is the only check for indexes without a
/// per-row loop: many such batches must still yield between batches.
#[tokio::test]
async fn test_range_join_yields_between_probe_batches_of_unsearched_rows() -> Result<()> {
    let options = SpatialJoinOptions {
        repartition_probe_side: false,
        ..yield_at_every_check()
    };
    let ctx = setup_context(Some(options), 8)?;
    ctx.register_table(
        "L",
        wkt_table(vec![1], &[circle_wkt(50.0, 50.0, 45.0, 64)])?,
    )?;
    // 512 empty points in batches of 8: an empty probe box is not searched.
    let empty_points = vec!["POINT EMPTY".to_string(); 512];
    ctx.register_table(
        "R",
        wkt_table_in_batches((0..512).collect(), &empty_points, 8)?,
    )?;
    let stream = single_partition_stream(
        &ctx,
        "SELECT L.id, R.id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry)",
    )
    .await?;
    let counts = count_pending_polls(stream).await?;
    counts.assert_yields_are_deferred();
    assert_eq!(counts.rows, 0);
    assert!(counts.pending >= 64, "{counts:?}");
    Ok(())
}

/// Searching the index can take long even when it finds nothing: a probe box that
/// crosses many index nodes without containing an entry. One probe batch of such rows
/// must still yield while it is probed.
#[tokio::test]
async fn test_range_join_yields_while_searching_without_candidates() -> Result<()> {
    let options = SpatialJoinOptions {
        repartition_probe_side: false,
        ..yield_at_every_check()
    };
    let ctx = setup_context(Some(options), 8192)?;
    // A 64 x 64 grid of points, and lines that run between its rows: each line's box
    // crosses the grid but contains no point.
    let grid: Vec<String> = (0..4096)
        .map(|i| format!("POINT ({} {})", i % 64, i / 64))
        .collect();
    ctx.register_table("L", wkt_table((0..4096).collect(), &grid)?)?;
    let lines: Vec<String> = (0..1024)
        .map(|i| format!("LINESTRING (0 {y}, 63 {y})", y = (i % 63) as f64 + 0.5))
        .collect();
    ctx.register_table("R", wkt_table((0..1024).collect(), &lines)?)?;
    let stream = single_partition_stream(
        &ctx,
        "SELECT L.id, R.id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry)",
    )
    .await?;
    let counts = count_pending_polls(stream).await?;
    counts.assert_yields_are_deferred();
    assert_eq!(counts.rows, 0);
    // With the interval at 0, the join yields at every probe row, even though no search
    // finds a candidate.
    assert!(counts.pending >= 1024, "{counts:?}");
    Ok(())
}

/// Emitting the unmatched rows of a large build side consumes no input, so the join must
/// yield on its own between output batches.
#[tokio::test]
async fn test_unmatched_build_rows_yield() -> Result<()> {
    let options = SpatialJoinOptions {
        spatial_join_reordering: false,
        ..Default::default()
    };
    // With a batch size of 8, the build side is collected in batches of 8 rows, and the
    // unmatched build rows pass emits one batch per build batch: 1,024 batches.
    let ctx = setup_context(Some(options), 8)?;
    ctx.register_table("L", wkt_table((0..8192).collect(), &grid_points(8192))?)?;
    ctx.register_table("R", wkt_table(vec![1], &["POINT (1000 1000)".to_string()])?)?;
    let plan = single_partition_plan(
        &ctx,
        "SELECT L.id, R.id FROM L LEFT JOIN R ON ST_Intersects(L.geometry, R.geometry)",
    )
    .await?;

    // L stays on the left, which is the build side, so its rows come from the unmatched
    // build rows pass (a swapped plan would be a RIGHT join).
    assert_eq!(
        *collect_spatial_join_exec(&plan)?[0].join_type(),
        JoinType::Left
    );

    let stream = datafusion_physical_plan::execute_stream(plan, ctx.task_ctx())?;
    let counts = count_pending_polls(stream).await?;
    counts.assert_yields_are_deferred();
    assert_eq!(counts.rows, 8192);
    assert!(
        counts.pending_after_first_batch >= 1024 / 128 - 1,
        "{counts:?}"
    );
    Ok(())
}

/// When every probe batch has output, such as an outer join that emits its unmatched probe
/// rows, the join returns a batch after each probe batch, and the next one starts a new
/// interval. A probe row that takes longer than the interval must be followed by a yield
/// even when it is the last row of its batch.
#[tokio::test]
async fn test_outer_join_yields_after_the_last_probe_row_of_a_batch() -> Result<()> {
    let options = SpatialJoinOptions {
        repartition_probe_side: false,
        spatial_join_reordering: false,
        debug: SpatialJoinDebugOptions {
            yield_interval_ms: Some(1),
            ..Default::default()
        },
        ..Default::default()
    };
    let ctx = setup_context(Some(options), 1)?;
    // 16 points, one per probe batch, inside 4,096 identical circles: each point has 4,096
    // candidates and touches none of them, which takes about 40 ms in a debug build and
    // 4 ms in a release build, well over the interval of 1 ms.
    let circle = circle_wkt(50.0, 50.0, 45.0, 256);
    ctx.register_table("L", wkt_table((0..4096).collect(), &vec![circle; 4096])?)?;
    ctx.register_table(
        "R",
        wkt_table_in_batches((0..16).collect(), &grid_points(16), 1)?,
    )?;
    let plan = single_partition_plan(
        &ctx,
        "SELECT L.id, R.id FROM L RIGHT JOIN R ON ST_Touches(L.geometry, R.geometry)",
    )
    .await?;

    // R stays on the right, which is the probe side, so each of its rows is emitted
    // unmatched at the end of its probe batch.
    assert_eq!(
        *collect_spatial_join_exec(&plan)?[0].join_type(),
        JoinType::Right
    );

    let stream = datafusion_physical_plan::execute_stream(plan, ctx.task_ctx())?;
    let counts = count_pending_polls(stream).await?;
    counts.assert_yields_are_deferred();
    assert_eq!(counts.rows, 16);
    assert!(counts.pending >= 16, "{counts:?}");
    Ok(())
}

/// A range join whose join filter rejects most matches can go through a whole probe batch
/// in many short index queries without output; it must yield between them.
#[tokio::test]
async fn test_range_join_with_selective_filter_yields_within_batches() -> Result<()> {
    // Batches of 64 rows: each index query stops after 64 matches, before the filter.
    let ctx = setup_context(Some(yield_at_every_check()), 64)?;
    // 16 identical circles: every point matches all of them.
    let circle = circle_wkt(50.0, 50.0, 45.0, 64);
    ctx.register_table("L", wkt_table((0..16).collect(), &vec![circle; 16])?)?;
    ctx.register_table("R", wkt_table((0..8192).collect(), &grid_points(8192))?)?;
    let stream = single_partition_stream(
        &ctx,
        "SELECT L.id, R.id FROM L JOIN R ON ST_Intersects(L.geometry, R.geometry) AND L.id > R.id + 100000",
    )
    .await?;
    let counts = count_pending_polls(stream).await?;
    counts.assert_yields_are_deferred();
    assert_eq!(counts.rows, 0);
    // 131,072 matches in index queries of 64: 2,048 queries in 128 probe batches.
    assert!(counts.pending >= 1024, "{counts:?}");
    Ok(())
}
