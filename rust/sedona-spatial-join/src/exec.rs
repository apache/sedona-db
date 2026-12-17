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
    JoinSide, Result, config::ConfigOptions, plan_err, project_schema, tree_node::TreeNodeRecursion,
};
use datafusion_execution::{SendableRecordBatchStream, TaskContext};
use datafusion_expr::JoinType;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::equivalence::{ProjectionMapping, join_equivalence_properties};
use datafusion_physical_expr::expressions::{DynamicFilterPhysicalExpr, lit};
use datafusion_physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    common::can_project,
    filter_pushdown::{
        ChildFilterDescription, ChildPushdownResult, FilterDescription, FilterPushdownPhase,
        FilterPushdownPropagation,
    },
    joins::utils::{ColumnIndex, JoinFilter, build_join_schema, check_join_is_valid},
    joins::utils::{reorder_output_after_swap, swap_join_projection},
    metrics::{ExecutionPlanMetricsSet, MetricsSet},
    projection::{EmbeddedProjection, ProjectionExec, try_embed_projection},
};
use parking_lot::Mutex;
use sedona_common::{SpatialJoinOptions, sedona_internal_err};

use crate::{
    dynamic_filter::{DynamicFilterTarget, SpatialJoinDynamicFilter, st_intersects_udf},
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
    /// Dynamic filter on the probe side that is updated with the bounds of the
    /// build side once it has been collected
    dynamic_filter: Option<Arc<DynamicFilterPhysicalExpr>>,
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
            dynamic_filter: None,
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

    /// Create a dynamic filter for the probe side of this join
    ///
    /// Returns `None` if this join can't filter its probe side: dropping probe
    /// rows that meet no build-side geometry must not change the output (e.g., not
    /// a right or full outer join), the predicate must be a relation such as
    /// `ST_Intersects()` or a distance predicate with a literal distance between
    /// planar geometries (not a KNN predicate), and the probe operand must be a
    /// column of the probe input.
    ///
    /// The filter passes everything until it is attached to this join with
    /// [`Self::with_dynamic_filter_expr`] and the join executes: once the build side
    /// has been collected, the join updates the filter to
    /// `ST_Intersects(<probe column>, <envelope>) OR ...` over a few envelopes that
    /// cover the build side and marks it complete. Engines that don't run
    /// DataFusion's filter pushdown optimizer can push the filter into the probe
    /// side scan themselves.
    pub fn create_dynamic_filter(&self) -> Result<Option<Arc<DynamicFilterPhysicalExpr>>> {
        Ok(self
            .dynamic_filter_target()?
            .map(|target| target.create_dynamic_filter()))
    }

    /// Attach a probe-side dynamic filter created by [`Self::create_dynamic_filter`]
    ///
    /// Errors if this join can't filter its probe side or if `filter` applies to
    /// a different column.
    pub fn with_dynamic_filter_expr(
        mut self,
        filter: Arc<DynamicFilterPhysicalExpr>,
    ) -> Result<Self> {
        match self.dynamic_filter_target()? {
            Some(target) if target.matches(&filter) => {
                self.dynamic_filter = Some(filter);
                Ok(self)
            }
            Some(_) => plan_err!(
                "Dynamic filter {filter} does not apply to the probe side of this spatial join"
            ),
            None => plan_err!("This spatial join can't filter its probe side"),
        }
    }

    fn dynamic_filter_target(&self) -> Result<Option<DynamicFilterTarget>> {
        DynamicFilterTarget::try_new(
            &self.on,
            self.join_type,
            &self.left.schema(),
            &self.right.schema(),
        )
    }

    /// Create a copy of this join with new children that keeps the dynamic filter
    fn with_new_children_internal(
        &self,
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
        projection: Option<Vec<usize>>,
    ) -> Result<Self> {
        let mut new_exec = SpatialJoinExec::try_new_internal(
            left,
            right,
            self.on.clone(),
            self.filter.clone(),
            &self.join_type,
            projection,
            self.seed,
        )?
        .with_spatial_join_provider(Arc::clone(&self.join_provider));
        new_exec.dynamic_filter = self.dynamic_filter.clone();
        Ok(new_exec)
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
        self.with_new_children_internal(Arc::clone(&self.left), Arc::clone(&self.right), projection)
    }

    /// The dynamic filter to publish the build side to during execution, if any
    fn spatial_join_dynamic_filter(
        &self,
        context: &TaskContext,
    ) -> Result<Option<SpatialJoinDynamicFilter>> {
        let Some(filter) = &self.dynamic_filter else {
            return Ok(None);
        };
        // An earlier execution of this plan (e.g., the previous iteration of a recursive
        // query) may have left the bounds of another build side in the filter
        filter.update(lit(true))?;

        let config = context.session_config().options();
        let target = match self.dynamic_filter_target()? {
            Some(target)
                if target.matches(filter)
                    && config.optimizer.enable_join_dynamic_filter_pushdown =>
            {
                target
            }
            _ => {
                // Leave the filter passing everything
                filter.mark_complete();
                return Ok(None);
            }
        };
        Ok(Some(SpatialJoinDynamicFilter::new(
            Arc::clone(filter),
            target,
            st_intersects_udf(context.scalar_functions().get("st_intersects")),
            self.right.schema(),
            Arc::clone(config),
        )))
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
        let dynamic_filter = self
            .dynamic_filter
            .as_ref()
            .map(|filter| Arc::clone(filter) as Arc<dyn PhysicalExpr>);
        for expr in [
            Some(left),
            Some(right),
            distance,
            self.filter.as_ref().map(JoinFilter::expression),
            dynamic_filter.as_ref(),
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

    fn dynamic_expressions_produced(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        self.dynamic_filter
            .iter()
            .map(|filter| Arc::clone(filter) as Arc<dyn PhysicalExpr>)
            .collect()
    }

    fn gather_filters_for_pushdown(
        &self,
        phase: FilterPushdownPhase,
        parent_filters: Vec<Arc<dyn PhysicalExpr>>,
        config: &ConfigOptions,
    ) -> Result<FilterDescription> {
        let left_child = ChildFilterDescription::all_unsupported(&parent_filters);
        let mut right_child = ChildFilterDescription::all_unsupported(&parent_filters);

        // Like HashJoinExec, offer a dynamic filter to the probe side after the
        // physical plan has been optimized, unless a previous pass already did.
        if phase == FilterPushdownPhase::Post
            && self.dynamic_filter.is_none()
            && config.optimizer.enable_join_dynamic_filter_pushdown
            && let Some(dynamic_filter) = self.create_dynamic_filter()?
        {
            right_child = right_child.with_self_filter(dynamic_filter);
        }

        Ok(FilterDescription::new()
            .with_child(left_child)
            .with_child(right_child))
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        // The probe side may only use the filter for statistics (and report that it
        // wasn't pushed down), so keep it whatever the probe side reports.
        let probe_filter = child_pushdown_result
            .self_filters
            .get(1)
            .and_then(|filters| filters.first())
            .map(|filter| Arc::clone(&filter.predicate));
        let mut result = FilterPushdownPropagation::all_unsupported(child_pushdown_result);
        if let Some(predicate) = probe_filter
            && let Ok(dynamic_filter) = Arc::downcast::<DynamicFilterPhysicalExpr>(predicate)
        {
            let mut new_node = self.with_new_children_internal(
                Arc::clone(&self.left),
                Arc::clone(&self.right),
                self.projection.clone(),
            )?;
            new_node.dynamic_filter = Some(dynamic_filter);
            result = result.with_updated_node(Arc::new(new_node) as Arc<dyn ExecutionPlan>);
        }
        Ok(result)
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
        let new_exec = self.with_new_children_internal(
            Arc::clone(&children[0]),
            Arc::clone(&children[1]),
            self.projection.clone(),
        )?;
        Ok(Arc::new(new_exec))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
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
                    )
                    .with_dynamic_filter(self.spatial_join_dynamic_filter(&context)?);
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
}

#[cfg(test)]
mod dynamic_filter_tests {
    use arrow_array::{Array, Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_optimizer::{PhysicalOptimizerRule, filter_pushdown::FilterPushdown};
    use datafusion_common::{
        cast::{as_boolean_array, as_int32_array},
        config::ConfigOptions,
    };
    use datafusion_execution::config::SessionConfig;
    use datafusion_physical_expr::expressions::Column;
    use datafusion_physical_plan::collect;
    use rstest::rstest;
    use sedona_common::option::{NumSpatialPartitionsConfig, SedonaOptions};
    use sedona_expr::spatial_filter::{SpatialFilter, SpatialFilterFactory};
    use sedona_geometry::{bounding_box::BoundingBox, interval::IntervalTrait};
    use sedona_schema::datatypes::WKB_GEOMETRY;
    use sedona_testing::create::create_array;

    use super::*;
    use crate::spatial_predicate::{DistancePredicate, RelationPredicate, SpatialRelationType};

    #[tokio::test]
    async fn test_dynamic_filter_is_published() -> Result<()> {
        let build_schema = Arc::new(Schema::new(vec![
            WKB_GEOMETRY.to_storage_field("geom", true)?,
        ]));
        let probe_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            WKB_GEOMETRY.to_storage_field("geom", true)?,
        ]));
        let build_batch = RecordBatch::try_new(
            Arc::clone(&build_schema),
            vec![create_array(
                &[Some("POINT (0 0)"), Some("POINT (10 10)")],
                &WKB_GEOMETRY,
            )],
        )?;
        let probe_batch = RecordBatch::try_new(
            Arc::clone(&probe_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                create_array(
                    &[
                        Some("POINT (0 0)"),
                        Some("POINT (5 5)"),
                        Some("POINT (10 10)"),
                    ],
                    &WKB_GEOMETRY,
                ),
            ],
        )?;
        let on = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            SpatialRelationType::Intersects,
        ));

        // A right join keeps unmatched probe rows, so it can't filter them
        let right_join = SpatialJoinExec::try_new(
            MemorySourceConfig::try_new_exec(
                &[vec![build_batch.clone()]],
                Arc::clone(&build_schema),
                None,
            )?,
            MemorySourceConfig::try_new_exec(
                &[vec![probe_batch.clone()]],
                Arc::clone(&probe_schema),
                None,
            )?,
            on.clone(),
            None,
            &JoinType::Right,
            None,
            &SpatialJoinOptions::default(),
        )?;
        assert!(right_join.create_dynamic_filter()?.is_none());

        // A filter for another column is rejected by a join that can filter its probe side
        let wrong_filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("id", 0))],
            lit(true),
        ));
        let err = SpatialJoinExec::try_new(
            MemorySourceConfig::try_new_exec(
                &[vec![build_batch.clone()]],
                Arc::clone(&build_schema),
                None,
            )?,
            MemorySourceConfig::try_new_exec(
                &[vec![probe_batch.clone()]],
                Arc::clone(&probe_schema),
                None,
            )?,
            on.clone(),
            None,
            &JoinType::Inner,
            None,
            &SpatialJoinOptions::default(),
        )?
        .with_dynamic_filter_expr(wrong_filter)
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("does not apply to the probe side of this spatial join")
        );

        let join = SpatialJoinExec::try_new(
            MemorySourceConfig::try_new_exec(&[vec![build_batch]], build_schema, None)?,
            MemorySourceConfig::try_new_exec(&[vec![probe_batch]], probe_schema, None)?,
            on,
            None,
            &JoinType::Inner,
            None,
            &SpatialJoinOptions::default(),
        )?;

        let filter = join.create_dynamic_filter()?.unwrap();
        let join = Arc::new(join.with_dynamic_filter_expr(Arc::clone(&filter))?);
        assert_eq!(join.dynamic_expressions_produced().len(), 1);

        // A value left by an earlier execution must not filter the probe side of this one
        filter.update(lit(false))?;
        let stream = Arc::clone(&join) as Arc<dyn ExecutionPlan>;
        let stream = stream.execute(0, Arc::new(TaskContext::default()))?;
        assert_eq!(filter.current()?.to_string(), "true");

        let batches = datafusion_physical_plan::common::collect(stream).await?;
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);

        // Once the join has run, the filter holds one envelope per build geometry
        filter.wait_complete().await;
        let SpatialFilter::Or(lhs, rhs) =
            SpatialFilterFactory::default().try_from_expr(&filter.current()?)?
        else {
            return sedona_internal_err!("expected an OR of two envelopes");
        };
        let mut bounds = Vec::new();
        for spatial_filter in [*lhs, *rhs] {
            let SpatialFilter::Intersects(column, bbox) = spatial_filter else {
                return sedona_internal_err!("expected ST_Intersects()");
            };
            assert_eq!(column, Column::new("geom", 1));
            bounds.push(bbox);
        }
        bounds.sort_by(|a, b| a.y().lo().total_cmp(&b.y().lo()));
        assert_eq!(
            bounds,
            vec![
                BoundingBox::xy((0.0, 0.0), (0.0, 0.0)),
                BoundingBox::xy((10.0, 10.0), (10.0, 10.0)),
            ]
        );

        Ok(())
    }

    /// Every probe row that is in the output of the join must pass the filter
    #[rstest]
    #[tokio::test]
    async fn test_dynamic_filter_keeps_matches(
        #[values(1, 4)] num_spatial_partitions: usize,
        #[values(
            Some(SpatialRelationType::Intersects),
            Some(SpatialRelationType::Contains),
            Some(SpatialRelationType::Within),
            Some(SpatialRelationType::Covers),
            Some(SpatialRelationType::CoveredBy),
            Some(SpatialRelationType::Touches),
            Some(SpatialRelationType::Crosses),
            Some(SpatialRelationType::Overlaps),
            Some(SpatialRelationType::Equals),
            // A distance join
            None
        )]
        relation_type: Option<SpatialRelationType>,
    ) -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            WKB_GEOMETRY.to_storage_field("geom", true)?,
        ]));

        // Geometries on a coarse grid, so that many pairs meet only at their boundaries. The build
        // side is on the diagonal, which leaves most of the probe side without a match.
        let mut rng = fastrand::Rng::with_seed(42);
        let mut batches = Vec::new();
        for (num_rows, diagonal) in [(100, true), (1000, false)] {
            let wkts = (0..num_rows)
                .map(|i| {
                    let x = rng.i32(0..40);
                    let y = if diagonal { x } else { rng.i32(0..40) };
                    let (w, h) = (rng.i32(1..3), rng.i32(1..3));
                    match i % 5 {
                        0 => None,
                        1 => Some("POINT EMPTY".to_string()),
                        2 => Some(format!("POINT ({x} {y})")),
                        3 => Some(format!("LINESTRING ({x} {y}, {} {})", x + w, y + h)),
                        _ => Some(format!(
                            "POLYGON (({x} {y}, {x1} {y}, {x1} {y1}, {x} {y1}, {x} {y}))",
                            x1 = x + w,
                            y1 = y + h
                        )),
                    }
                })
                .collect::<Vec<_>>();
            batches.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from_iter_values(0..num_rows)),
                    create_array(
                        &wkts.iter().map(|wkt| wkt.as_deref()).collect::<Vec<_>>(),
                        &WKB_GEOMETRY,
                    ),
                ],
            )?);
        }
        let probe_batch = batches.pop().unwrap();
        let build_batch = batches.pop().unwrap();

        let build_geom = Arc::new(Column::new("geom", 1));
        let probe_geom = Arc::new(Column::new("geom", 1));
        let on = match relation_type {
            Some(relation_type) => SpatialPredicate::Relation(RelationPredicate::new(
                build_geom,
                probe_geom,
                relation_type,
            )),
            None => SpatialPredicate::Distance(DistancePredicate::new(
                build_geom,
                probe_geom,
                lit(1.0),
                JoinSide::None,
            )),
        };
        let mut options = SedonaOptions::default();
        options.spatial_join.debug.num_spatial_partitions =
            NumSpatialPartitionsConfig::Fixed(num_spatial_partitions);
        let join = SpatialJoinExec::try_new(
            MemorySourceConfig::try_new_exec(&[vec![build_batch]], Arc::clone(&schema), None)?,
            MemorySourceConfig::try_new_exec(
                &[vec![probe_batch.clone()]],
                Arc::clone(&schema),
                None,
            )?,
            on,
            None,
            &JoinType::RightSemi,
            Some(vec![0]),
            &options.spatial_join,
        )?;
        let filter = join.create_dynamic_filter()?.unwrap();
        let join = Arc::new(join.with_dynamic_filter_expr(Arc::clone(&filter))?);
        let context = TaskContext::default()
            .with_session_config(SessionConfig::new().with_option_extension(options));
        let output = collect(join, Arc::new(context)).await?;

        let passes = filter
            .current()?
            .evaluate(&probe_batch)?
            .into_array(probe_batch.num_rows())?;
        let passes = as_boolean_array(&passes)?;
        let num_passes = passes.true_count();
        assert!(num_passes > 0 && num_passes < probe_batch.num_rows() / 2);

        let matches = output
            .iter()
            .flat_map(|batch| as_int32_array(batch.column(0)).unwrap().values().to_vec())
            .collect::<Vec<_>>();
        assert!(!matches.is_empty());
        for id in matches {
            assert!(passes.is_valid(id as usize) && passes.value(id as usize));
        }

        Ok(())
    }

    #[test]
    fn test_filter_pushdown_attaches_dynamic_filter() -> Result<()> {
        let build_schema = Arc::new(Schema::new(vec![
            WKB_GEOMETRY.to_storage_field("geom", true)?,
        ]));
        let probe_schema = Arc::new(Schema::new(vec![
            WKB_GEOMETRY.to_storage_field("geom", true)?,
        ]));
        let join: Arc<dyn ExecutionPlan> = Arc::new(SpatialJoinExec::try_new(
            MemorySourceConfig::try_new_exec(&[vec![]], build_schema, None)?,
            MemorySourceConfig::try_new_exec(&[vec![]], probe_schema, None)?,
            SpatialPredicate::Relation(RelationPredicate::new(
                Arc::new(Column::new("geom", 0)),
                Arc::new(Column::new("geom", 0)),
                SpatialRelationType::Intersects,
            )),
            None,
            &JoinType::Inner,
            None,
            &SpatialJoinOptions::default(),
        )?);

        let mut config = ConfigOptions::default();
        let optimized =
            FilterPushdown::new_post_optimization().optimize(Arc::clone(&join), &config)?;
        assert_eq!(optimized.dynamic_expressions_produced().len(), 1);

        // Running the rule again does not create another filter
        let optimized = FilterPushdown::new_post_optimization().optimize(optimized, &config)?;
        assert_eq!(optimized.dynamic_expressions_produced().len(), 1);

        config.optimizer.enable_join_dynamic_filter_pushdown = false;
        let optimized = FilterPushdown::new_post_optimization().optimize(join, &config)?;
        assert!(optimized.dynamic_expressions_produced().is_empty());

        Ok(())
    }
}
