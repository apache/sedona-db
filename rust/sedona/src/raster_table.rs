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

//! Raster columns in tables that store them as a plain struct.
//!
//! No table format has a raster type, so a table holds a raster as the struct
//! `RS_AsStruct` returns. [`with_raster_columns`] wraps a table so that a
//! column with that shape is a raster column. Every way a session gets a table
//! goes through it, so it does not matter which reader or catalog the table
//! came from.

use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::{
    catalog::{ScanArgs, ScanResult, Session, TableProvider},
    common::{not_impl_err, Constraints, Result, Statistics},
    logical_expr::{dml::InsertOp, Expr, ScalarUDF, TableProviderFilterPushDown, TableType},
    physical_expr::{
        expressions::{CastExpr, Column},
        PhysicalExpr, ScalarFunctionExpr,
    },
    physical_plan::{projection::ProjectionExec, ExecutionPlan},
};
use sedona_expr::metadata_preserving_column::MetadataPreservingColumn;
use sedona_raster_functions::{rs_as_struct::rs_as_struct_udf, rs_from_struct::rs_from_struct_udf};
use sedona_schema::{datatypes::RASTER, extension_type::ExtensionType, raster::RasterSchema};

/// Returns `table` with each stored raster struct as a raster column.
///
/// A column is a stored raster when it is a plain struct that passes
/// [`RasterSchema::is_stored_column`], which looks only at field names, types
/// and nesting. A raster nested in another struct or a list stays a struct. A
/// table with no such column is returned as it is, and so is a view with a
/// logical plan: the tables it reads are already converted, so a struct it
/// returns is one its query asked for.
pub fn with_raster_columns(table: Arc<dyn TableProvider>) -> Result<Arc<dyn TableProvider>> {
    let stored_schema = table.schema();
    if !stored_schema.fields().iter().any(is_stored_raster) || table.get_logical_plan().is_some() {
        return Ok(table);
    }
    let fields = stored_schema
        .fields()
        .iter()
        .map(|field| {
            if is_stored_raster(field) {
                Ok(Arc::new(
                    RASTER.to_storage_field(field.name(), field.is_nullable())?,
                ))
            } else {
                Ok(field.clone())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        stored_schema.metadata().clone(),
    ));
    Ok(Arc::new(RasterTable {
        inner: table,
        stored_schema,
        schema,
    }))
}

fn is_stored_raster(field: &FieldRef) -> bool {
    matches!(field.data_type(), DataType::Struct(_))
        && ExtensionType::from_field(field).is_none()
        && RasterSchema::is_stored_column(field.data_type())
}

#[derive(Debug)]
struct RasterTable {
    inner: Arc<dyn TableProvider>,
    stored_schema: SchemaRef,
    schema: SchemaRef,
}

impl RasterTable {
    /// Whether an expression reads a column `inner` stores as a struct, so
    /// `inner` cannot evaluate it.
    fn reads_raster(&self, expr: &Expr) -> bool {
        expr.column_refs()
            .iter()
            .any(|column| self.is_raster_column(&column.name))
    }

    fn is_raster_column(&self, name: &str) -> bool {
        self.stored_schema
            .field_with_name(name)
            .is_ok_and(|field| is_stored_raster(&Arc::new(field.clone())))
    }
}

#[async_trait]
impl TableProvider for RasterTable {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn constraints(&self) -> Option<&Constraints> {
        self.inner.constraints()
    }

    fn table_type(&self) -> TableType {
        self.inner.table_type()
    }

    fn get_table_definition(&self) -> Option<&str> {
        self.inner.get_table_definition()
    }

    fn get_column_default(&self, column: &str) -> Option<&Expr> {
        self.inner.get_column_default(column)
    }

    fn statistics(&self) -> Option<Statistics> {
        self.inner.statistics()
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        let (raster, other): (Vec<&Expr>, Vec<&Expr>) =
            filters.iter().partition(|filter| self.reads_raster(filter));
        if raster.is_empty() {
            return self.inner.supports_filters_pushdown(filters);
        }
        let mut supported = self.inner.supports_filters_pushdown(&other)?.into_iter();
        Ok(filters
            .iter()
            .map(|filter| {
                if self.reads_raster(filter) {
                    TableProviderFilterPushDown::Unsupported
                } else {
                    supported
                        .next()
                        .unwrap_or(TableProviderFilterPushDown::Unsupported)
                }
            })
            .collect())
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let args = ScanArgs::default()
            .with_projection(projection.map(|projection| projection.as_slice()))
            .with_filters(Some(filters))
            .with_limit(limit);
        Ok(self.scan_with_args(state, args).await?.into_inner())
    }

    async fn scan_with_args<'a>(
        &self,
        state: &dyn Session,
        args: ScanArgs<'a>,
    ) -> Result<ScanResult> {
        let schema = match args.projection() {
            Some(projection) => Arc::new(self.schema.project(projection)?),
            None => self.schema.clone(),
        };
        let scan = self.inner.scan_with_args(state, args).await?.into_inner();
        let stored_schema = scan.schema();
        if !stored_schema.fields().iter().any(is_stored_raster) {
            return Ok(scan.into());
        }

        let from_struct: Arc<ScalarUDF> = Arc::new(rs_from_struct_udf().into());
        let exprs = stored_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(i, field)| {
                let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(field.name(), i));
                let expr = if is_stored_raster(field) {
                    let raster = ScalarFunctionExpr::new(
                        from_struct.name(),
                        from_struct.clone(),
                        vec![column],
                        schema.fields()[i].clone(),
                        state.config().options().clone(),
                    );
                    // For a file without the column, a Parquet scan folds the call
                    // to a NULL literal, which has to stay a raster.
                    Arc::new(MetadataPreservingColumn::from_expr(
                        Arc::new(raster),
                        schema.fields()[i].clone(),
                    ))
                } else {
                    column
                };
                (expr, field.name().clone())
            })
            .collect::<Vec<_>>();
        let plan: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(exprs, scan)?);
        Ok(plan.into())
    }

    async fn insert_into(
        &self,
        state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let as_struct: Arc<ScalarUDF> = Arc::new(rs_as_struct_udf().into());
        let stored_type = RasterSchema::stored_type();
        let exprs = self
            .stored_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(i, field)| {
                let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(field.name(), i));
                if !is_stored_raster(field) {
                    return (column, field.name().clone());
                }
                // A NULL literal arrives as raster storage without the raster
                // extension type.
                let raster = Arc::new(CastExpr::new_with_target_field(
                    column,
                    self.schema.fields()[i].clone(),
                    None,
                ));
                let stored = Arc::new(ScalarFunctionExpr::new(
                    as_struct.name(),
                    as_struct.clone(),
                    vec![raster],
                    Arc::new(Field::new(
                        field.name(),
                        stored_type.clone(),
                        field.is_nullable(),
                    )),
                    state.config().options().clone(),
                ));
                // The table's own struct may differ in field order and in the
                // Arrow types of its strings, binaries and lists.
                let expr: Arc<dyn PhysicalExpr> = if field.data_type() == &stored_type {
                    stored
                } else {
                    Arc::new(CastExpr::new_with_target_field(stored, field.clone(), None))
                };
                (expr, field.name().clone())
            })
            .collect::<Vec<_>>();
        let input = Arc::new(ProjectionExec::try_new(exprs, input)?);
        self.inner.insert_into(state, input, insert_op).await
    }

    async fn delete_from(
        &self,
        state: &dyn Session,
        filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if filters.iter().any(|filter| self.reads_raster(filter)) {
            return not_impl_err!("DELETE with a condition on a raster column");
        }
        self.inner.delete_from(state, filters).await
    }

    async fn update(
        &self,
        state: &dyn Session,
        assignments: Vec<(String, Expr)>,
        filters: Vec<Expr>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if filters.iter().any(|filter| self.reads_raster(filter))
            || assignments
                .iter()
                .any(|(name, value)| self.is_raster_column(name) || self.reads_raster(value))
        {
            return not_impl_err!("UPDATE that reads or sets a raster column");
        }
        self.inner.update(state, assignments, filters).await
    }

    async fn truncate(&self, state: &dyn Session) -> Result<Arc<dyn ExecutionPlan>> {
        self.inner.truncate(state).await
    }
}
