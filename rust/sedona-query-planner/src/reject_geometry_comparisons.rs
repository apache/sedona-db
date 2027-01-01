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

//! Require explicit semantics for geometry comparisons and equality keys.

use std::borrow::Cow;

use arrow_schema::{DataType, Field};
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{DFSchema, Result, plan_err};
use datafusion_expr::{Distinct, Expr, ExprSchemable, JoinType, LogicalPlan, Operator};
use datafusion_optimizer::AnalyzerRule;
use sedona_schema::datatypes::SedonaType;

#[derive(Debug, Default)]
pub struct RejectGeometryComparisons;

impl AnalyzerRule for RejectGeometryComparisons {
    fn name(&self) -> &str {
        "sedona.reject_geometry_comparisons"
    }

    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.apply_with_subqueries(|node| {
            validate_node(node)?;
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(plan)
    }
}

fn validate_node(plan: &LogicalPlan) -> Result<()> {
    // Expressions refer to input fields, including both sides of semi/anti
    // joins even though only one side appears in their output schema.
    let schema = match plan.inputs().as_slice() {
        [] => match plan {
            LogicalPlan::TableScan(scan) if scan.filters.is_empty() => return Ok(()),
            LogicalPlan::TableScan(scan) => Cow::Owned(DFSchema::try_from_qualified_schema(
                scan.table_name.clone(),
                scan.source.schema().as_ref(),
            )?),
            _ => Cow::Borrowed(plan.schema().as_ref()),
        },
        [input] => Cow::Borrowed(input.schema().as_ref()),
        inputs => {
            let mut schema = DFSchema::empty();
            for input in inputs {
                schema.merge(input.schema());
            }
            Cow::Owned(schema)
        }
    };

    let inputs = plan.inputs();
    match plan {
        LogicalPlan::Distinct(Distinct::All(input)) => {
            for idx in 0..input.schema().fields().len() {
                if plan_field_contains_geometry(input, idx)? {
                    return reject_error("DISTINCT", false);
                }
            }
        }
        LogicalPlan::Distinct(Distinct::On(distinct)) => {
            for expr in &distinct.on_expr {
                reject_key(expr, &schema, &inputs, "DISTINCT ON", false)?;
            }
        }
        LogicalPlan::Aggregate(aggregate) => {
            for expr in &aggregate.group_expr {
                reject_key(expr, &schema, &inputs, "GROUP BY", false)?;
            }
        }
        LogicalPlan::Join(join) => {
            let left_inputs = [join.left.as_ref()];
            let right_inputs = [join.right.as_ref()];
            for (left, right) in &join.on {
                reject_key(
                    left,
                    join.left.schema(),
                    &left_inputs,
                    "JOIN equality",
                    false,
                )?;
                reject_key(
                    right,
                    join.right.schema(),
                    &right_inputs,
                    "JOIN equality",
                    false,
                )?;
            }
        }
        _ => {}
    }

    plan.apply_expressions(|expr| {
        expr.apply(|expr| {
            validate_expr(expr, &schema, &inputs)?;
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    Ok(())
}

fn validate_expr(expr: &Expr, schema: &DFSchema, inputs: &[&LogicalPlan]) -> Result<()> {
    match expr {
        Expr::BinaryExpr(binary)
            if matches!(
                binary.op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
                    | Operator::IsDistinctFrom
                    | Operator::IsNotDistinctFrom
            ) =>
        {
            let ordered = matches!(
                binary.op,
                Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            );
            let operation = format!("Operator {}", binary.op);
            reject_key(&binary.left, schema, inputs, &operation, ordered)?;
            reject_key(&binary.right, schema, inputs, &operation, ordered)?;
        }
        Expr::Between(between) => {
            for expr in [&between.expr, &between.low, &between.high] {
                reject_key(expr, schema, inputs, "BETWEEN", true)?;
            }
        }
        Expr::InList(list) => {
            reject_key(&list.expr, schema, inputs, "IN", false)?;
            for expr in &list.list {
                reject_key(expr, schema, inputs, "IN", false)?;
            }
        }
        Expr::InSubquery(query) => {
            reject_key(&query.expr, schema, inputs, "IN", false)?;
            if plan_field_contains_geometry(&query.subquery.subquery, 0)? {
                return reject_error("IN", false);
            }
        }
        Expr::SetComparison(query) => {
            let ordered = matches!(
                query.op,
                Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            );
            let operation = format!("{} {}", query.op, query.quantifier);
            reject_key(&query.expr, schema, inputs, &operation, ordered)?;
            if plan_field_contains_geometry(&query.subquery.subquery, 0)? {
                return reject_error(&operation, ordered);
            }
        }
        Expr::Case(case) => {
            // Simple CASE compares its operand to each WHEN value. Searched
            // CASE only evaluates predicates, which are visited separately.
            if let Some(operand) = &case.expr {
                reject_key(operand, schema, inputs, "CASE equality", false)?;
                for (when, _) in &case.when_then_expr {
                    reject_key(when, schema, inputs, "CASE equality", false)?;
                }
            }
        }
        Expr::AggregateFunction(function) => {
            if function.params.distinct {
                for arg in &function.params.args {
                    reject_key(arg, schema, inputs, "DISTINCT aggregate", false)?;
                }
            }
            if matches!(function.func.name(), "min" | "max") {
                for arg in &function.params.args {
                    reject_key(arg, schema, inputs, function.func.name(), true)?;
                }
            }
        }
        Expr::WindowFunction(function) => {
            for key in &function.params.partition_by {
                reject_key(key, schema, inputs, "PARTITION BY", false)?;
            }
            if function.params.distinct {
                for arg in &function.params.args {
                    reject_key(arg, schema, inputs, "DISTINCT window aggregate", false)?;
                }
            }
            if matches!(function.fun.name(), "min" | "max") {
                for arg in &function.params.args {
                    reject_key(arg, schema, inputs, function.fun.name(), true)?;
                }
            }
        }
        Expr::ScalarFunction(function)
            if matches!(function.func.name(), "nullif" | "greatest" | "least") =>
        {
            // These SQL functions perform implicit comparisons too.
            let ordered = function.func.name() != "nullif";
            for arg in &function.args {
                reject_key(arg, schema, inputs, function.func.name(), ordered)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn reject_key(
    expr: &Expr,
    schema: &DFSchema,
    inputs: &[&LogicalPlan],
    operation: &str,
    ordered: bool,
) -> Result<()> {
    if let Expr::GroupingSet(grouping) = expr {
        for expr in grouping.distinct_expr() {
            reject_key(expr, schema, inputs, operation, ordered)?;
        }
        return Ok(());
    }
    if expr_contains_geometry(expr, schema, inputs)? {
        return reject_error(operation, ordered);
    }
    Ok(())
}

fn reject_error(operation: &str, ordered: bool) -> Result<()> {
    if ordered {
        plan_err!(
            "{operation} is not supported for geometry/geography values. \
             Use ST_AsBinary(geom) to compare WKB bytes directly, or SD_Order(geom) \
             to compare spatial ordering keys."
        )
    } else {
        plan_err!(
            "{operation} is not supported for geometry/geography values. \
             Use ST_AsBinary(geom) to compare or group WKB bytes directly. \
             For spatial equality predicates, use ST_Equals(a, b)."
        )
    }
}

fn is_container_or_passthrough_udf(name: &str) -> bool {
    matches!(
        name,
        "struct"
            | "named_struct"
            | "make_array"
            | "map"
            | "coalesce"
            | "nvl"
            | "ifnull"
            | "nullif"
            | "array_append"
            | "array_prepend"
            | "array_concat"
    )
}

// DataFusion's container constructors (e.g. `struct()` / `(a, b)`) can drop
// extension metadata from their output fields. Inspect both the resolved field
// and container/pass-through expressions so nested geometry values are still
// caught.
fn expr_contains_geometry(expr: &Expr, schema: &DFSchema, inputs: &[&LogicalPlan]) -> Result<bool> {
    let (_, field) = expr.to_field(schema)?;
    if contains_geometry(&field)? {
        return Ok(true);
    }
    match expr {
        Expr::Alias(alias) => expr_contains_geometry(&alias.expr, schema, inputs),
        Expr::Column(col) => {
            for input in inputs {
                if let Ok(idx) = input.schema().index_of_column(col)
                    && plan_field_contains_geometry(input, idx)?
                {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::ScalarFunction(func) if is_container_or_passthrough_udf(func.func.name()) => {
            for arg in &func.args {
                if expr_contains_geometry(arg, schema, inputs)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Expr::Case(case) => {
            for (_, then_expr) in &case.when_then_expr {
                if expr_contains_geometry(then_expr, schema, inputs)? {
                    return Ok(true);
                }
            }
            if let Some(else_expr) = &case.else_expr
                && expr_contains_geometry(else_expr, schema, inputs)?
            {
                return Ok(true);
            }
            Ok(false)
        }
        Expr::ScalarSubquery(subquery) => plan_field_contains_geometry(&subquery.subquery, 0),
        _ => Ok(false),
    }
}

fn plan_field_contains_geometry(plan: &LogicalPlan, col_index: usize) -> Result<bool> {
    let Some(field) = plan.schema().fields().get(col_index) else {
        return Ok(false);
    };
    if contains_geometry(field)? {
        return Ok(true);
    }
    match plan {
        LogicalPlan::Projection(proj) => {
            let Some(expr) = proj.expr.get(col_index) else {
                return Ok(false);
            };
            expr_contains_geometry(expr, proj.input.schema(), &[proj.input.as_ref()])
        }
        LogicalPlan::SubqueryAlias(alias) => plan_field_contains_geometry(&alias.input, col_index),
        LogicalPlan::Filter(filter) => plan_field_contains_geometry(&filter.input, col_index),
        LogicalPlan::Sort(sort) => plan_field_contains_geometry(&sort.input, col_index),
        LogicalPlan::Limit(limit) => plan_field_contains_geometry(&limit.input, col_index),
        LogicalPlan::Distinct(Distinct::All(input)) => {
            plan_field_contains_geometry(input, col_index)
        }
        LogicalPlan::Distinct(Distinct::On(distinct)) => {
            let Some(expr) = distinct.select_expr.get(col_index) else {
                return Ok(false);
            };
            expr_contains_geometry(expr, distinct.input.schema(), &[distinct.input.as_ref()])
        }
        LogicalPlan::Repartition(repartition) => {
            plan_field_contains_geometry(&repartition.input, col_index)
        }
        LogicalPlan::Window(window) => {
            let input_len = window.input.schema().fields().len();
            if col_index < input_len {
                plan_field_contains_geometry(&window.input, col_index)
            } else {
                let Some(expr) = window.window_expr.get(col_index - input_len) else {
                    return Ok(false);
                };
                expr_contains_geometry(expr, window.input.schema(), &[window.input.as_ref()])
            }
        }
        LogicalPlan::Join(join) => match join.join_type {
            JoinType::LeftSemi | JoinType::LeftAnti | JoinType::LeftMark => {
                if col_index < join.left.schema().fields().len() {
                    plan_field_contains_geometry(&join.left, col_index)
                } else {
                    Ok(false)
                }
            }
            JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => {
                if col_index < join.right.schema().fields().len() {
                    plan_field_contains_geometry(&join.right, col_index)
                } else {
                    Ok(false)
                }
            }
            JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
                let left_len = join.left.schema().fields().len();
                if col_index < left_len {
                    plan_field_contains_geometry(&join.left, col_index)
                } else {
                    plan_field_contains_geometry(&join.right, col_index - left_len)
                }
            }
        },
        LogicalPlan::Union(union) => {
            for input in &union.inputs {
                if plan_field_contains_geometry(input, col_index)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

// Comparing a struct or list also compares its members. Preserve the same
// policy when geometry extension fields are nested inside these containers.
fn contains_geometry(field: &Field) -> Result<bool> {
    if matches!(
        SedonaType::from_storage_field(field)?,
        SedonaType::Wkb(_, _) | SedonaType::WkbLarge(_, _) | SedonaType::WkbView(_, _)
    ) {
        return Ok(true);
    }
    match field.data_type() {
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => contains_geometry(field),
        DataType::Struct(fields) => {
            for field in fields {
                if contains_geometry(field)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}
