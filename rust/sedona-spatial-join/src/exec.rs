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
use std::{fmt::Formatter, sync::Arc};

use arrow_schema::SchemaRef;
use datafusion_common::{
    JoinSide, Result, Statistics, project_schema, stats::Precision, tree_node::TreeNodeRecursion,
};
use datafusion_execution::{SendableRecordBatchStream, TaskContext};
use datafusion_expr::JoinType;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::equivalence::{ProjectionMapping, join_equivalence_properties};
use datafusion_physical_plan::{
    ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties,
    PlanProperties, StatisticsArgs,
    common::can_project,
    joins::utils::{ColumnIndex, JoinFilter, build_join_schema, check_join_is_valid},
    joins::utils::{reorder_output_after_swap, swap_join_projection},
    metrics::{ExecutionPlanMetricsSet, MetricsSet},
    projection::{EmbeddedProjection, ProjectionExec, try_embed_projection},
};
use parking_lot::Mutex;
use sedona_common::{SpatialJoinOptions, sedona_internal_err};

use crate::{
    join_provider::{DefaultSpatialJoinProvider, SpatialJoinProvider},
    prepare::{SpatialJoinComponents, SpatialJoinComponentsBuilder},
    spatial_predicate::{KNNPredicate, SpatialPredicate, SpatialPredicateTrait},
    stream::SpatialJoinStream,
    utils::{
        join_utils::{
            JoinPushdownData, asymmetric_join_output_partitioning, boundedness_from_children,
            compute_join_emission_type, try_pushdown_through_join,
        },
        once_fut::OnceAsync,
    },
};

/// Type alias for build and probe execution plans
type BuildProbePlans<'a> = (&'a Arc<dyn ExecutionPlan>, &'a Arc<dyn ExecutionPlan>);

/// Determine the correct build/probe execution plan assignment for KNN joins.
///
/// For KNN joins, we need to determine which execution plan should be used as the build side
/// (indexed candidates) and which should be the probe side (queries that search the index).
///
/// The key insight is that the KNNPredicate expressions have already been correctly reprojected
/// by the optimizer, so we can use the join schema structure to determine the mapping:
/// - KNNPredicate.left should always be the probe side (queries)
/// - KNNPredicate.right should always be the build side (candidates)
///
/// We determine which execution plan corresponds to probe/build by analyzing the column indices
/// in the context of the overall join schema structure.
fn determine_knn_build_probe_plans<'a>(
    knn_pred: &KNNPredicate,
    left_plan: &'a Arc<dyn ExecutionPlan>,
    right_plan: &'a Arc<dyn ExecutionPlan>,
) -> Result<BuildProbePlans<'a>> {
    // Use the probe_side information from the optimizer to determine build/probe assignment
    match knn_pred.probe_side {
        JoinSide::Left => Ok((right_plan, left_plan)),
        JoinSide::Right => Ok((left_plan, right_plan)),
        JoinSide::None => sedona_internal_err!("KNN join requires explicit probe_side designation"),
    }
}

/// Physical execution plan for performing spatial joins between two tables. It uses a spatial
/// index to speed up the join operation.
///
/// ## Algorithm Overview
///
/// The spatial join execution follows a hash-join-like pattern:
/// 1. **Build Phase**: The left (smaller) table geometries are indexed using a spatial index
/// 2. **Probe Phase**: Each geometry from the right table is used to query the spatial index
/// 3. **Refinement**: Candidate pairs from the index are refined using exact spatial predicates
/// 4. **Output**: Matching pairs are combined according to the specified join type
#[derive(Debug)]
pub struct SpatialJoinExec {
    /// left (build) side which gets hashed
    pub left: Arc<dyn ExecutionPlan>,
    /// right (probe) side which are filtered by the hash table
    pub right: Arc<dyn ExecutionPlan>,
    /// Primary spatial join condition (the expression in the ON clause of the join)
    pub on: SpatialPredicate,
    /// Additional filters which are applied while finding matching rows. It could contain part of
    /// the ON clause, or expressions in the WHERE clause.
    pub filter: Option<JoinFilter>,
    /// How the join is performed (`OUTER`, `INNER`, etc)
    pub join_type: JoinType,
    /// The schema after join. Please be careful when using this schema,
    /// if there is a projection, the schema isn't the same as the output schema.
    join_schema: SchemaRef,
    /// Metrics for tracking execution statistics (public for wrapper implementations)
    pub metrics: ExecutionPlanMetricsSet,
    /// The projection indices of the columns in the output schema of join
    projection: Option<Vec<usize>>,
    /// Information of index and left / right placement of columns
    column_indices: Vec<ColumnIndex>,
    /// Cache holding plan properties like equivalences, output partitioning etc.
    cache: Arc<PlanProperties>,
    /// Once future for creating the partitioned index provider shared by all probe partitions.
    /// This future runs only once before probing starts, and can be disposed by the last finished
    /// stream so the provider does not outlive the execution plan unnecessarily.
    once_async_spatial_join_components: Arc<Mutex<Option<OnceAsync<SpatialJoinComponents>>>>,
    /// A random seed for making random procedures in spatial join deterministic
    seed: u64,
    /// Factories to create the index builder and evaluated batches
    join_provider: Arc<dyn SpatialJoinProvider>,
}

impl SpatialJoinExec {
    /// Try to create a new [`SpatialJoinExec`]
    pub fn try_new(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: SpatialPredicate,
        filter: Option<JoinFilter>,
        join_type: &JoinType,
        projection: Option<Vec<usize>>,
        options: &SpatialJoinOptions,
    ) -> Result<Self> {
        let seed = options
            .debug
            .random_seed
            .unwrap_or(fastrand::u64(0..0xFFFF));
        Self::try_new_internal(left, right, on, filter, join_type, projection, seed)
    }

    /// Create a new SpatialJoinExec with additional options
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_internal(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        on: SpatialPredicate,
        filter: Option<JoinFilter>,
        join_type: &JoinType,
        projection: Option<Vec<usize>>,
        seed: u64,
    ) -> Result<Self> {
        let left_schema = left.schema();
        let right_schema = right.schema();
        check_join_is_valid(&left_schema, &right_schema, &[])?;
        let (join_schema, column_indices) =
            build_join_schema(&left_schema, &right_schema, join_type);
        let join_schema = Arc::new(join_schema);
        let cache = Self::compute_properties(
            &left,
            &right,
            &on,
            Arc::clone(&join_schema),
            *join_type,
            projection.as_ref(),
        )?;

        Ok(SpatialJoinExec {
            left,
            right,
            on,
            filter,
            join_type: *join_type,
            join_schema,
            column_indices,
            projection,
            metrics: Default::default(),
            cache: Arc::new(cache),
            once_async_spatial_join_components: Arc::new(Mutex::new(None)),
            seed,
            join_provider: Arc::new(DefaultSpatialJoinProvider),
        })
    }

    /// Create a new [`SpatialJoinExec`] with customized [`SpatialJoinProvider`]
    pub fn with_spatial_join_provider(
        mut self,
        join_provider: Arc<dyn SpatialJoinProvider>,
    ) -> Self {
        self.join_provider = join_provider;
        self
    }
    /// How the join is performed
    pub fn join_type(&self) -> &JoinType {
        &self.join_type
    }

    /// Does this join has a projection on the joined columns
    pub fn contains_projection(&self) -> bool {
        self.projection.is_some()
    }

    /// Returns a new `ExecutionPlan` that runs NestedLoopsJoins with the left
    /// and right inputs swapped.
    ///
    /// # Notes:
    ///
    /// This function should be called BEFORE inserting any repartitioning
    /// operators on the join's children. Check [`super::HashJoinExec::swap_inputs`]
    /// for more details.
    pub fn swap_inputs(&self) -> Result<Arc<dyn ExecutionPlan>> {
        let left_schema = self.left.schema();
        let right_schema = self.right.schema();

        let swapped_on = self.on.swap_for_swapped_children();

        let swapped_projection = swap_join_projection(
            left_schema.fields().len(),
            right_schema.fields().len(),
            self.projection.as_deref(),
            &self.join_type,
        );

        let swapped_join = SpatialJoinExec::try_new_internal(
            Arc::clone(&self.right),
            Arc::clone(&self.left),
            swapped_on,
            self.filter.as_ref().map(|f| f.swap()),
            &self.join_type.swap(),
            swapped_projection,
            self.seed,
        )?
        .with_spatial_join_provider(Arc::clone(&self.join_provider));

        let swapped_join: Arc<dyn ExecutionPlan> = Arc::new(swapped_join);

        match self.join_type {
            JoinType::LeftAnti
            | JoinType::LeftSemi
            | JoinType::RightAnti
            | JoinType::RightSemi
            | JoinType::LeftMark
            | JoinType::RightMark => Ok(swapped_join),
            _ if self.contains_projection() => Ok(swapped_join),
            _ => {
                reorder_output_after_swap(swapped_join, left_schema.as_ref(), right_schema.as_ref())
            }
        }
    }

    pub fn with_projection(&self, projection: Option<Vec<usize>>) -> Result<Self> {
        // check if the projection is valid
        can_project(&self.schema(), projection.as_deref())?;
        let projection = match projection {
            Some(projection) => match &self.projection {
                Some(p) => Some(projection.iter().map(|i| p[*i]).collect()),
                None => Some(projection),
            },
            None => None,
        };
        Ok(SpatialJoinExec::try_new_internal(
            Arc::clone(&self.left),
            Arc::clone(&self.right),
            self.on.clone(),
            self.filter.clone(),
            &self.join_type,
            projection,
            self.seed,
        )?
        .with_spatial_join_provider(Arc::clone(&self.join_provider)))
    }

    /// This function creates the cache object that stores the plan properties such as schema,
    /// equivalence properties, ordering, partitioning, etc.
    fn compute_properties(
        left: &Arc<dyn ExecutionPlan>,
        right: &Arc<dyn ExecutionPlan>,
        on: &SpatialPredicate,
        schema: SchemaRef,
        join_type: JoinType,
        projection: Option<&Vec<usize>>,
    ) -> Result<PlanProperties> {
        let mut eq_properties = join_equivalence_properties(
            left.equivalence_properties().clone(),
            right.equivalence_properties().clone(),
            &join_type,
            Arc::clone(&schema),
            &[false, false],
            None,
            // Pass extracted equality conditions to preserve equivalences
            &[],
        )?;

        let probe_side = if let SpatialPredicate::KNearestNeighbors(knn) = on {
            knn.probe_side
        } else {
            JoinSide::Right
        };
        let mut output_partitioning =
            asymmetric_join_output_partitioning(left, right, &join_type, probe_side)?;

        if let Some(projection) = projection {
            // construct a map from the input expressions to the output expression of the Projection
            let projection_mapping = ProjectionMapping::from_indices(projection, &schema)?;
            let out_schema = project_schema(&schema, Some(projection))?;
            output_partitioning = output_partitioning.project(&projection_mapping, &eq_properties);
            eq_properties = eq_properties.project(&projection_mapping, out_schema);
        }

        let emission_type = compute_join_emission_type(left, right, join_type, probe_side);

        Ok(PlanProperties::new(
            eq_properties,
            output_partitioning,
            emission_type,
            boundedness_from_children([left, right]),
        ))
    }
}

impl DisplayAs for SpatialJoinExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                let display_on = format!(", on={}", self.on);
                let display_filter = self.filter.as_ref().map_or_else(
                    || "".to_string(),
                    |f| format!(", filter={}", f.expression()),
                );
                let display_projections = if self.contains_projection() {
                    format!(
                        ", projection=[{}]",
                        self.projection
                            .as_ref()
                            .unwrap()
                            .iter()
                            .map(|index| format!(
                                "{}@{}",
                                self.join_schema.fields().get(*index).unwrap().name(),
                                index
                            ))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                } else {
                    "".to_string()
                };
                write!(
                    f,
                    "SpatialJoinExec: join_type={:?}{}{}{}",
                    self.join_type, display_on, display_filter, display_projections
                )
            }
            DisplayFormatType::TreeRender => {
                if *self.join_type() != JoinType::Inner {
                    writeln!(f, "join_type={:?}", self.join_type)
                } else {
                    Ok(())
                }
            }
        }
    }
}

impl ExecutionPlan for SpatialJoinExec {
    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        let (left, right, distance) = match &self.on {
            SpatialPredicate::Distance(predicate) => {
                (&predicate.left, &predicate.right, Some(&predicate.distance))
            }
            SpatialPredicate::Relation(predicate) => (&predicate.left, &predicate.right, None),
            SpatialPredicate::KNearestNeighbors(predicate) => {
                (&predicate.left, &predicate.right, None)
            }
        };
        for expr in [
            Some(left),
            Some(right),
            distance,
            self.filter.as_ref().map(JoinFilter::expression),
        ]
        .into_iter()
        .flatten()
        {
            if f(expr)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn name(&self) -> &str {
        "SpatialJoinExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![false, false]
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.left, &self.right]
    }

    /// Tries to push `projection` down through `SpatialJoinExec`. If possible, performs the
    /// pushdown and returns a new [`SpatialJoinExec`] as the top plan which has projections
    /// as its children. Otherwise, returns `None`.
    fn try_swapping_with_projection(
        &self,
        projection: &ProjectionExec,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        // TODO: currently if there is projection in SpatialJoinExec, we can't push down projection to
        // left or right input. Maybe we can pushdown the mixed projection later.
        // This restriction is inherited from NestedLoopJoinExec and HashJoinExec in DataFusion.
        if self.contains_projection() {
            return Ok(None);
        }

        if let Some(JoinPushdownData {
            projected_left_child,
            projected_right_child,
            join_filter,
            join_on,
        }) = try_pushdown_through_join(
            projection,
            &self.left,
            &self.right,
            &self.join_schema,
            self.join_type,
            self.filter.as_ref(),
            &self.on,
        )? {
            let new_exec = SpatialJoinExec::try_new_internal(
                Arc::new(projected_left_child),
                Arc::new(projected_right_child),
                join_on,
                join_filter,
                &self.join_type,
                None,
                self.seed,
            )?
            .with_spatial_join_provider(Arc::clone(&self.join_provider));
            Ok(Some(Arc::new(new_exec)))
        } else {
            try_embed_projection(projection, self)
        }
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let new_exec = SpatialJoinExec::try_new_internal(
            Arc::clone(&children[0]),
            Arc::clone(&children[1]),
            self.on.clone(),
            self.filter.clone(),
            &self.join_type,
            self.projection.clone(),
            self.seed,
        )?
        .with_spatial_join_provider(Arc::clone(&self.join_provider));
        Ok(Arc::new(new_exec))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        match &self.on {
            SpatialPredicate::KNearestNeighbors(knn_pred)
                if knn_pred.probe_side == JoinSide::Left =>
            {
                // Right side is broadcast (build), left side is partitioned (probe).
                vec![ChildStats::At(partition), ChildStats::At(None)]
            }
            _ => {
                // Left side is broadcast (build), right side is partitioned (probe).
                vec![ChildStats::At(None), ChildStats::At(partition)]
            }
        }
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> Result<Arc<Statistics>> {
        let left_stats = &input_stats[0];
        let right_stats = &input_stats[1];

        let estimate_max = |l: Precision<usize>, r: Precision<usize>| -> Precision<usize> {
            match (l.get_value(), r.get_value()) {
                (Some(&lv), Some(&rv)) => Precision::Inexact(lv.max(rv)),
                (Some(&lv), None) => Precision::Inexact(lv),
                (None, Some(&rv)) => Precision::Inexact(rv),
                (None, None) => Precision::Absent,
            }
        };

        let left_rows = left_stats.num_rows;
        let right_rows = right_stats.num_rows;

        let num_rows = match &self.on {
            SpatialPredicate::KNearestNeighbors(knn) => {
                let (build_rows, probe_rows) = match knn.probe_side {
                    JoinSide::Left => (right_rows, left_rows),
                    _ => (left_rows, right_rows),
                };
                match self.join_type {
                    JoinType::Inner => {
                        if build_rows == Precision::Exact(0) || probe_rows == Precision::Exact(0) {
                            Precision::Exact(0)
                        } else {
                            probe_rows.get_value().map_or(Precision::Absent, |&p| {
                                Precision::Inexact(p.saturating_mul(knn.k as usize))
                            })
                        }
                    }
                    JoinType::Left | JoinType::Right | JoinType::Full => {
                        probe_rows.get_value().map_or_else(
                            || estimate_max(left_rows, right_rows),
                            |&p| Precision::Inexact(p.saturating_mul(knn.k as usize).max(p)),
                        )
                    }
                    JoinType::LeftSemi | JoinType::LeftAnti => left_rows.to_inexact(),
                    JoinType::LeftMark => left_rows,
                    JoinType::RightSemi | JoinType::RightAnti => right_rows.to_inexact(),
                    JoinType::RightMark => right_rows,
                }
            }
            SpatialPredicate::Relation(_) | SpatialPredicate::Distance(_) => match self.join_type {
                JoinType::Inner => {
                    if left_rows == Precision::Exact(0) || right_rows == Precision::Exact(0) {
                        Precision::Exact(0)
                    } else {
                        estimate_max(left_rows, right_rows)
                    }
                }
                JoinType::Left => {
                    if right_rows == Precision::Exact(0) {
                        left_rows
                    } else {
                        estimate_max(left_rows, right_rows)
                    }
                }
                JoinType::Right => {
                    if left_rows == Precision::Exact(0) {
                        right_rows
                    } else {
                        estimate_max(left_rows, right_rows)
                    }
                }
                JoinType::Full => estimate_max(left_rows, right_rows),
                JoinType::LeftSemi | JoinType::LeftAnti => left_rows.to_inexact(),
                JoinType::LeftMark => left_rows,
                JoinType::RightSemi | JoinType::RightAnti => right_rows.to_inexact(),
                JoinType::RightMark => right_rows,
            },
        };

        let left_bytes = left_stats.total_byte_size;
        let right_bytes = right_stats.total_byte_size;
        let total_byte_size = if num_rows == Precision::Exact(0) {
            Precision::Exact(0)
        } else {
            match self.join_type {
                JoinType::LeftSemi | JoinType::LeftAnti | JoinType::LeftMark => {
                    left_bytes.to_inexact()
                }
                JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => {
                    right_bytes.to_inexact()
                }
                JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
                    estimate_max(left_bytes, right_bytes)
                }
            }
        };

        let mut stats = Statistics::new_unknown(&self.schema());
        stats.num_rows = num_rows;
        stats.total_byte_size = total_byte_size;
        Ok(Arc::new(stats))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let session_config = context.session_config();

        // Determine build/probe plans based on predicate type.
        // For KNN joins, the probe/build assignment is dynamic based on the KNN predicate's
        // probe_side. For regular spatial joins, left is always build and right is always probe.
        let (build_plan, probe_plan, probe_side) = match &self.on {
            SpatialPredicate::KNearestNeighbors(knn_pred) => {
                let (build_plan, probe_plan) =
                    determine_knn_build_probe_plans(knn_pred, &self.left, &self.right)?;
                (build_plan, probe_plan, knn_pred.probe_side)
            }
            _ => (&self.left, &self.right, JoinSide::Right),
        };

        // Determine which input index corresponds to the probe side for ordering checks
        let probe_input_index = if probe_side == JoinSide::Left { 0 } else { 1 };

        // A OnceFut for preparing the spatial join components once.
        let once_fut_spatial_join_components = {
            let mut once_async = self.once_async_spatial_join_components.lock();
            once_async
                .get_or_insert(OnceAsync::default())
                .try_once(|| {
                    let num_partitions = build_plan.output_partitioning().partition_count();
                    let mut build_streams = Vec::with_capacity(num_partitions);
                    for k in 0..num_partitions {
                        let stream = build_plan.execute(k, Arc::clone(&context))?;
                        build_streams.push(stream);
                    }

                    let probe_thread_count = probe_plan.output_partitioning().partition_count();
                    let spatial_join_components_builder = SpatialJoinComponentsBuilder::new(
                        Arc::clone(&context),
                        build_plan.schema(),
                        self.on.clone(),
                        self.join_type,
                        probe_thread_count,
                        self.metrics.clone(),
                        self.join_provider.clone(),
                        self.seed,
                    );
                    Ok(spatial_join_components_builder.build(build_streams))
                })?
        };

        let column_indices_after_projection = match &self.projection {
            Some(projection) => projection
                .iter()
                .map(|i| self.column_indices[*i].clone())
                .collect(),
            None => self.column_indices.clone(),
        };

        let probe_stream = probe_plan.execute(partition, Arc::clone(&context))?;

        let probe_side_ordered = self.maintains_input_order()[probe_input_index]
            && probe_plan.output_ordering().is_some();

        Ok(Box::pin(SpatialJoinStream::new(
            partition,
            self.schema(),
            &self.on,
            self.filter.clone(),
            self.join_type,
            probe_stream,
            column_indices_after_projection,
            probe_side_ordered,
            session_config,
            context.runtime_env(),
            &self.metrics,
            self.join_provider.clone(),
            once_fut_spatial_join_components,
            Arc::clone(&self.once_async_spatial_join_components),
        )))
    }
}

impl EmbeddedProjection for SpatialJoinExec {
    fn with_projection(&self, projection: Option<Vec<usize>>) -> Result<Self> {
        self.with_projection(projection)
    }
}

#[cfg(test)]
mod exec_transform_tests {
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion_expr::JoinType;
    use datafusion_physical_expr::expressions::Column;
    use datafusion_physical_plan::ExecutionPlan;
    use datafusion_physical_plan::empty::EmptyExec;
    use datafusion_physical_plan::projection::{ProjectionExec, ProjectionExpr};

    use sedona_common::{SpatialJoinOptions, sedona_internal_err};

    use super::*;
    use crate::spatial_predicate::{RelationPredicate, SpatialRelationType};

    fn make_schema(fields: &[(&str, DataType)]) -> SchemaRef {
        Arc::new(Schema::new(
            fields
                .iter()
                .map(|(name, dt)| Field::new(*name, dt.clone(), true))
                .collect::<Vec<_>>(),
        ))
    }

    fn proj_expr(
        schema: &SchemaRef,
        index: usize,
    ) -> (Arc<dyn datafusion_physical_expr::PhysicalExpr>, String) {
        let name = schema.field(index).name().to_string();
        (Arc::new(Column::new(&name, index)), name)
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

    #[test]
    fn test_mark_join_projection_pushdown_should_not_panic() -> Result<()> {
        let left_schema = make_schema(&[("l", DataType::Int32)]);
        let right_schema = make_schema(&[("r", DataType::Int32)]);
        let left: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&left_schema)));
        let right: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&right_schema)));

        let on = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("l", 0)),
            Arc::new(Column::new("r", 0)),
            SpatialRelationType::Intersects,
        ));

        let join = SpatialJoinExec::try_new(
            left,
            right,
            on,
            None,
            &JoinType::LeftMark,
            None,
            &SpatialJoinOptions::default(),
        )?;

        let projection = ProjectionExec::try_new(
            vec![ProjectionExpr {
                expr: Arc::new(Column::new("mark", 1)),
                alias: "mark".to_string(),
            }],
            Arc::new(join),
        )?;

        let swapped = projection
            .input()
            .try_swapping_with_projection(&projection)?;
        assert!(swapped.is_some());

        Ok(())
    }

    #[test]
    fn test_try_swapping_with_projection_pushes_down_and_rewrites_relation_predicate() -> Result<()>
    {
        // left: [l0, l1, l2], right: [r0, r1]
        let left_schema = make_schema(&[
            ("l0", DataType::Int32),
            ("l1", DataType::Int32),
            ("l2", DataType::Int32),
        ]);
        let right_schema = make_schema(&[("r0", DataType::Int32), ("r1", DataType::Int32)]);
        let left_len = left_schema.fields().len();

        let left: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&left_schema)));
        let right: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&right_schema)));

        // on: ST_Intersects(l2, r1) (types don't matter for rewrite-only test)
        let on = SpatialPredicate::Relation(RelationPredicate {
            left: Arc::new(Column::new("l2", 2)),
            right: Arc::new(Column::new("r1", 1)),
            relation_type: SpatialRelationType::Intersects,
        });

        let exec = Arc::new(SpatialJoinExec::try_new_internal(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            None,
            0,
        )?);

        // Project only columns used by the predicate: l2 then r1.
        let join_schema = exec.schema();
        let exprs = vec![
            proj_expr(&join_schema, 2),
            proj_expr(&join_schema, left_len + 1),
        ];
        let proj = ProjectionExec::try_new(exprs, Arc::clone(&exec) as Arc<dyn ExecutionPlan>)?;

        let Some(new_plan) = exec.try_swapping_with_projection(&proj)? else {
            return sedona_internal_err!("expected try_swapping_with_projection to succeed");
        };

        let new_exec = new_plan
            .downcast_ref::<SpatialJoinExec>()
            .expect("expected SpatialJoinExec");

        // Projection is pushed down into children; join has no embedded projection.
        assert!(!new_exec.contains_projection());
        assert!(
            new_exec
                .children()
                .iter()
                .all(|c| c.downcast_ref::<ProjectionExec>().is_some())
        );

        // Predicate columns should be remapped to match the projected children (both become 0).
        let SpatialPredicate::Relation(new_on) = &new_exec.on else {
            return sedona_internal_err!("expected Relation predicate");
        };
        let new_left = new_on
            .left
            .downcast_ref::<Column>()
            .expect("expected Column expr");
        let new_right = new_on
            .right
            .downcast_ref::<Column>()
            .expect("expected Column expr");
        assert_eq!(new_left.index(), 0);
        assert_eq!(new_right.index(), 0);

        Ok(())
    }

    #[test]
    fn test_try_swapping_with_projection_pushes_down_and_rewrites_knn_predicate_by_probe_side()
    -> Result<()> {
        // left: [l0, lgeom], right: [r0, rgeom]
        let left_schema = make_schema(&[("l0", DataType::Int32), ("lgeom", DataType::Binary)]);
        let right_schema = make_schema(&[("r0", DataType::Int32), ("rgeom", DataType::Binary)]);
        let left_len = left_schema.fields().len();

        let left: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&left_schema)));
        let right: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&right_schema)));

        // KNN where queries are on the RIGHT plan (probe_side=Right): ST_KNN(rgeom, lgeom, ...)
        let on = SpatialPredicate::KNearestNeighbors(KNNPredicate {
            left: Arc::new(Column::new("rgeom", 1)),
            right: Arc::new(Column::new("lgeom", 1)),
            k: 3,
            use_spheroid: false,
            probe_side: JoinSide::Right,
            include_tie_breakers: None,
        });

        let exec = Arc::new(SpatialJoinExec::try_new_internal(
            left,
            right,
            on,
            None,
            &JoinType::Inner,
            None,
            0,
        )?);

        // Project only geometry columns (left then right) so pushdown is allowed.
        let join_schema = exec.schema();
        let exprs = vec![
            proj_expr(&join_schema, 1),
            proj_expr(&join_schema, left_len + 1),
        ];
        let proj = ProjectionExec::try_new(exprs, Arc::clone(&exec) as Arc<dyn ExecutionPlan>)?;

        let Some(new_plan) = exec.try_swapping_with_projection(&proj)? else {
            return sedona_internal_err!("expected try_swapping_with_projection to succeed");
        };
        let new_exec = new_plan
            .downcast_ref::<SpatialJoinExec>()
            .expect("expected SpatialJoinExec");

        let SpatialPredicate::KNearestNeighbors(new_on) = &new_exec.on else {
            return sedona_internal_err!("expected KNN predicate");
        };

        // Both sides should be remapped to 0 in their respective projected children.
        let new_probe = new_on
            .left
            .downcast_ref::<Column>()
            .expect("expected Column expr");
        let new_build = new_on
            .right
            .downcast_ref::<Column>()
            .expect("expected Column expr");
        assert_eq!(new_probe.index(), 0);
        assert_eq!(new_build.index(), 0);
        assert_eq!(new_on.probe_side, JoinSide::Right);

        Ok(())
    }

    #[test]
    fn test_swap_inputs_invert_spatial_predicate() -> Result<()> {
        let left_schema = make_schema(&[
            ("l0", DataType::Int32),
            ("l1", DataType::Int32),
            ("lgeom", DataType::Binary),
        ]);
        let right_schema = make_schema(&[("r0", DataType::Int32), ("rgeom", DataType::Binary)]);

        let left: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&left_schema)));
        let right: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&right_schema)));

        let on = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("lgeom", 2)),
            Arc::new(Column::new("rgeom", 1)),
            SpatialRelationType::Contains,
        ));
        let exec =
            SpatialJoinExec::try_new_internal(left, right, on, None, &JoinType::Left, None, 0)?;

        let swapped = exec.swap_inputs()?;
        let spatial_execs = collect_spatial_join_exec(&swapped)?;
        assert_eq!(spatial_execs.len(), 1);

        let swapped_exec = spatial_execs[0];
        let SpatialPredicate::Relation(rel) = &swapped_exec.on else {
            return sedona_internal_err!("expected Relation predicate");
        };

        // Children swapped, so predicate operator and join type are inverted.
        assert_eq!(rel.relation_type, SpatialRelationType::Within);
        assert_eq!(swapped_exec.join_type, JoinType::Right);
        let new_left = rel
            .left
            .downcast_ref::<Column>()
            .expect("expected Column expr");
        let new_right = rel
            .right
            .downcast_ref::<Column>()
            .expect("expected Column expr");
        assert_eq!(new_left.name(), "rgeom");
        assert_eq!(new_left.index(), 1);
        assert_eq!(new_right.name(), "lgeom");
        assert_eq!(new_right.index(), 2);

        Ok(())
    }

    #[test]
    fn test_swap_inputs_flips_knn_probe_side_without_swapping_exprs() -> Result<()> {
        let left_schema = make_schema(&[
            ("l0", DataType::Int32),
            ("l1", DataType::Int32),
            ("lgeom", DataType::Binary),
        ]);
        let right_schema = make_schema(&[("r0", DataType::Int32), ("rgeom", DataType::Binary)]);

        let left: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&left_schema)));
        let right: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&right_schema)));

        let on = SpatialPredicate::KNearestNeighbors(KNNPredicate {
            left: Arc::new(Column::new("rgeom", 1)),
            right: Arc::new(Column::new("lgeom", 2)),
            k: 3,
            use_spheroid: false,
            probe_side: JoinSide::Right,
            include_tie_breakers: None,
        });
        let exec =
            SpatialJoinExec::try_new_internal(left, right, on, None, &JoinType::Inner, None, 0)?;

        let swapped = exec.swap_inputs()?;
        let spatial_execs = collect_spatial_join_exec(&swapped)?;
        assert_eq!(spatial_execs.len(), 1);

        let swapped_exec = spatial_execs[0];
        let SpatialPredicate::KNearestNeighbors(knn) = &swapped_exec.on else {
            return sedona_internal_err!("expected KNN predicate");
        };

        // Children swapped, so probe_side flips.
        assert_eq!(knn.probe_side, JoinSide::Left);

        // Expressions are not swapped (remain pointing at original table schemas).
        let probe_expr = knn
            .left
            .downcast_ref::<Column>()
            .expect("expected Column expr");
        let build_expr = knn
            .right
            .downcast_ref::<Column>()
            .expect("expected Column expr");
        assert_eq!(probe_expr.name(), "rgeom");
        assert_eq!(probe_expr.index(), 1);
        assert_eq!(build_expr.name(), "lgeom");
        assert_eq!(build_expr.index(), 2);

        Ok(())
    }

    #[test]
    fn test_spatial_join_statistics_and_chained_swap() -> Result<()> {
        use crate::physical_planner::should_swap_join_order;
        use datafusion_physical_plan::{StatisticsArgs, StatisticsContext};

        #[derive(Debug)]
        struct MockStatsExec {
            inner: EmptyExec,
            num_rows: Precision<usize>,
            total_byte_size: Precision<usize>,
        }

        impl MockStatsExec {
            fn new(schema: SchemaRef, num_rows: Precision<usize>) -> Self {
                Self {
                    inner: EmptyExec::new(schema),
                    num_rows,
                    total_byte_size: Precision::Absent,
                }
            }
        }

        impl DisplayAs for MockStatsExec {
            fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
                write!(f, "MockStatsExec")
            }
        }

        impl ExecutionPlan for MockStatsExec {
            fn name(&self) -> &str {
                "MockStatsExec"
            }

            fn apply_expressions(
                &self,
                _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
            ) -> Result<TreeNodeRecursion> {
                Ok(TreeNodeRecursion::Continue)
            }

            fn properties(&self) -> &Arc<PlanProperties> {
                self.inner.properties()
            }

            fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
                vec![]
            }

            fn with_new_children(
                self: Arc<Self>,
                _children: Vec<Arc<dyn ExecutionPlan>>,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                Ok(self)
            }

            fn execute(
                &self,
                partition: usize,
                context: Arc<TaskContext>,
            ) -> Result<SendableRecordBatchStream> {
                self.inner.execute(partition, context)
            }

            fn statistics_from_inputs(
                &self,
                _input_stats: &[Arc<Statistics>],
                _args: &StatisticsArgs,
            ) -> Result<Arc<Statistics>> {
                let mut stats = Statistics::new_unknown(&self.schema());
                stats.num_rows = self.num_rows;
                stats.total_byte_size = self.total_byte_size;
                Ok(Arc::new(stats))
            }
        }

        let zone_schema = make_schema(&[("z_id", DataType::Int32), ("z_geom", DataType::Binary)]);
        let trip_schema = make_schema(&[("t_id", DataType::Int32), ("t_geom", DataType::Binary)]);

        // Mock plans with known row counts: zone = 100 rows, trip = 10_000 rows.
        let pickup_zone: Arc<dyn ExecutionPlan> = Arc::new(MockStatsExec::new(
            Arc::clone(&zone_schema),
            Precision::Exact(100),
        ));
        let trip: Arc<dyn ExecutionPlan> = Arc::new(MockStatsExec::new(
            Arc::clone(&trip_schema),
            Precision::Exact(10_000),
        ));
        let dropoff_zone: Arc<dyn ExecutionPlan> = Arc::new(MockStatsExec::new(
            Arc::clone(&zone_schema),
            Precision::Exact(100),
        ));

        let inner_on = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("z_geom", 1)),
            Arc::new(Column::new("t_geom", 1)),
            SpatialRelationType::Contains,
        ));
        let inner_join: Arc<dyn ExecutionPlan> = Arc::new(SpatialJoinExec::try_new_internal(
            pickup_zone,
            trip,
            inner_on,
            None,
            &JoinType::Inner,
            None,
            0,
        )?);

        // Inner join (100 JOIN 10_000) should propagate Inexact(10_000) row statistics.
        let stats_ctx = StatisticsContext::new();
        let inner_stats = stats_ctx.compute(inner_join.as_ref(), &StatisticsArgs::new())?;
        assert_eq!(inner_stats.num_rows, Precision::Inexact(10_000));

        // Outer join: inner_join (Inexact 10_000) JOIN dropoff_zone (Exact 100)
        // must swap so dropoff_zone becomes the build side.
        let should_swap = should_swap_join_order(
            &SpatialJoinOptions::default(),
            inner_join.as_ref(),
            dropoff_zone.as_ref(),
        )?;
        assert!(should_swap);

        // When an input is empty (Exact(0)), Inner join propagates Exact(0).
        let empty_left: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::clone(&zone_schema)));
        let empty_on = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("z_geom", 1)),
            Arc::new(Column::new("z_geom", 1)),
            SpatialRelationType::Intersects,
        ));
        let empty_join = SpatialJoinExec::try_new_internal(
            empty_left,
            dropoff_zone,
            empty_on,
            None,
            &JoinType::Inner,
            None,
            0,
        )?;
        let empty_stats = stats_ctx.compute(&empty_join, &StatisticsArgs::new())?;
        assert_eq!(empty_stats.num_rows, Precision::Exact(0));

        Ok(())
    }
}
