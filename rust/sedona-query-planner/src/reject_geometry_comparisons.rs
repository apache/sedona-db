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
use datafusion_expr::{Distinct, Expr, ExprSchemable, LogicalPlan, Operator};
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

    match plan {
        LogicalPlan::Distinct(Distinct::All(input)) => {
            for field in input.schema().fields() {
                reject_field(field, "DISTINCT", false)?;
            }
        }
        LogicalPlan::Distinct(Distinct::On(distinct)) => {
            for expr in &distinct.on_expr {
                reject_key(expr, &schema, "DISTINCT ON", false)?;
            }
        }
        LogicalPlan::Aggregate(aggregate) => {
            for expr in &aggregate.group_expr {
                reject_key(expr, &schema, "GROUP BY", false)?;
            }
        }
        LogicalPlan::Join(join) => {
            for (left, right) in &join.on {
                reject_key(left, join.left.schema(), "JOIN equality", false)?;
                reject_key(right, join.right.schema(), "JOIN equality", false)?;
            }
        }
        _ => {}
    }

    plan.apply_expressions(|expr| {
        expr.apply(|expr| {
            validate_expr(expr, &schema)?;
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    Ok(())
}

fn validate_expr(expr: &Expr, schema: &DFSchema) -> Result<()> {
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
            reject_key(&binary.left, schema, &operation, ordered)?;
            reject_key(&binary.right, schema, &operation, ordered)?;
        }
        Expr::Between(between) => {
            for expr in [&between.expr, &between.low, &between.high] {
                reject_key(expr, schema, "BETWEEN", true)?;
            }
        }
        Expr::InList(list) => {
            reject_key(&list.expr, schema, "IN", false)?;
            for expr in &list.list {
                reject_key(expr, schema, "IN", false)?;
            }
        }
        Expr::InSubquery(query) => {
            reject_key(&query.expr, schema, "IN", false)?;
            reject_field(query.subquery.subquery.schema().field(0), "IN", false)?;
        }
        Expr::SetComparison(query) => {
            let ordered = matches!(
                query.op,
                Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            );
            let operation = format!("{} {}", query.op, query.quantifier);
            reject_key(&query.expr, schema, &operation, ordered)?;
            reject_field(
                query.subquery.subquery.schema().field(0),
                &operation,
                ordered,
            )?;
        }
        Expr::Case(case) => {
            // Simple CASE compares its operand to each WHEN value. Searched
            // CASE only evaluates predicates, which are visited separately.
            if let Some(operand) = &case.expr {
                reject_key(operand, schema, "CASE equality", false)?;
                for (when, _) in &case.when_then_expr {
                    reject_key(when, schema, "CASE equality", false)?;
                }
            }
        }
        Expr::AggregateFunction(function) => {
            if function.params.distinct {
                for arg in &function.params.args {
                    reject_key(arg, schema, "DISTINCT aggregate", false)?;
                }
            }
            if matches!(function.func.name(), "min" | "max") {
                for arg in &function.params.args {
                    reject_key(arg, schema, function.func.name(), true)?;
                }
            }
        }
        Expr::WindowFunction(function) => {
            for key in &function.params.partition_by {
                reject_key(key, schema, "PARTITION BY", false)?;
            }
            if function.params.distinct {
                for arg in &function.params.args {
                    reject_key(arg, schema, "DISTINCT window aggregate", false)?;
                }
            }
            if matches!(function.fun.name(), "min" | "max") {
                for arg in &function.params.args {
                    reject_key(arg, schema, function.fun.name(), true)?;
                }
            }
        }
        Expr::ScalarFunction(function)
            if matches!(function.func.name(), "nullif" | "greatest" | "least") =>
        {
            // These SQL functions perform implicit comparisons too.
            let ordered = function.func.name() != "nullif";
            for arg in &function.args {
                reject_key(arg, schema, function.func.name(), ordered)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn reject_key(expr: &Expr, schema: &DFSchema, operation: &str, ordered: bool) -> Result<()> {
    if let Expr::GroupingSet(grouping) = expr {
        for expr in grouping.distinct_expr() {
            reject_key(expr, schema, operation, ordered)?;
        }
        return Ok(());
    }
    let (_, field) = expr.to_field(schema)?;
    reject_field(&field, operation, ordered)
}

fn reject_field(field: &Field, operation: &str, ordered: bool) -> Result<()> {
    if !contains_geometry(field)? {
        return Ok(());
    }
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
