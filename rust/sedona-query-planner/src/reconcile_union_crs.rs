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

//! Reconcile equivalent geometry CRS metadata dropped by Union.
//!
//! DataFusion builds Union schemas with [`intersect_metadata_for_union`], which
//! keeps a metadata key only when every input has the exact same string value.
//! GeoArrow CRS metadata for the same CRS can differ in spelling (for example
//! `"OGC:CRS84"` versus its PROJJSON), so the intersection drops
//! `ARROW:extension:metadata` and the result reads as a geometry without a CRS.
//!
//! This analyzer restores a reconciled CRS when every Union input agrees via
//! [`crs_equals`] (keeping the first representation, consistent with argument
//! CRS matching in sedona-schema). See <https://github.com/apache/sedona-db/issues/1480>.
//!
//! When the inputs have different CRSs, the Union has no CRS. Type coercion and the physical Union,
//! however, take the metadata of the last input, which would label the rows of the other inputs
//! with its CRS. The analyzer therefore removes the CRS from the inputs, too, and has to run
//! before type coercion.

use std::sync::Arc;

use arrow_schema::Field;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::{Transformed, TransformedResult};
use datafusion_common::{Column, DFSchema, Result};
use datafusion_expr::{ColumnarValue, Expr, LogicalPlan, Projection, ScalarUDF, Union, Volatility};
use datafusion_optimizer::AnalyzerRule;
use sedona_expr::scalar_udf::{SedonaScalarKernel, SedonaScalarUDF};
use sedona_schema::crs::{Crs, first_if_all_equal};
use sedona_schema::datatypes::SedonaType;

/// Analyzer rule that restores equivalent CRS metadata on Union geometry fields.
#[derive(Debug, Default)]
pub struct ReconcileUnionCrs;

impl AnalyzerRule for ReconcileUnionCrs {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.transform_up_with_subqueries(reconcile_union_node)
            .data()
    }

    fn name(&self) -> &str {
        "sedona.reconcile_union_crs"
    }
}

fn reconcile_union_node(plan: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    let LogicalPlan::Union(union) = &plan else {
        return Ok(Transformed::no(plan));
    };

    let new_schema = reconcile_union_schema(union)?;
    let new_inputs = remove_differing_crs(union)?;
    if new_schema.is_none() && new_inputs.is_none() {
        return Ok(Transformed::no(plan));
    }

    Ok(Transformed::yes(LogicalPlan::Union(Union {
        inputs: new_inputs.unwrap_or_else(|| union.inputs.clone()),
        schema: new_schema.map_or_else(|| Arc::clone(&union.schema), Arc::new),
    })))
}

/// Returns new inputs without the CRS of the geometry fields whose CRSs differ between the inputs;
/// `None` when there are no such fields.
fn remove_differing_crs(union: &Union) -> Result<Option<Vec<Arc<LogicalPlan>>>> {
    let mut differing = Vec::new();
    for i in 0..union.schema.fields().len() {
        let input_types = typed_input_fields(union, i)
            .map(SedonaType::from_storage_field)
            .collect::<Result<Vec<_>>>()?;
        if !input_types.is_empty()
            && input_types.iter().all(is_wkb)
            && first_if_all_equal(input_types.iter().map(|ty| ty.crs())).is_none()
        {
            differing.push(i);
        }
    }

    if differing.is_empty() {
        return Ok(None);
    }

    let remove_crs = ScalarUDF::from(SedonaScalarUDF::new(
        "sd_removecrs",
        vec![Arc::new(RemoveCrs)],
        Volatility::Immutable,
    ));
    let inputs = union.inputs.iter().map(|input| {
        let exprs = input
            .schema()
            .iter()
            .enumerate()
            .map(|(i, (qualifier, field))| {
                let column = Expr::Column(Column::from((qualifier, field)));
                if differing.contains(&i) && !field.data_type().is_null() {
                    remove_crs
                        .call(vec![column])
                        .alias_qualified(qualifier.cloned(), field.name())
                } else {
                    column
                }
            })
            .collect();
        Projection::try_new(exprs, Arc::clone(input))
            .map(|projection| Arc::new(LogicalPlan::Projection(projection)))
    });
    inputs.collect::<Result<Vec<_>>>().map(Some)
}

/// The input fields of a Union field, except untyped nulls, which have no CRS and get the type of
/// the other inputs in type coercion.
fn typed_input_fields(union: &Union, index: usize) -> impl Iterator<Item = &Field> {
    union
        .inputs
        .iter()
        .map(move |input| input.schema().field(index).as_ref())
        .filter(|field| !field.data_type().is_null())
}

/// Returns its argument, without the CRS if it is a geometry.
///
/// Optimizer rules can push this into an input where type coercion has turned an untyped null into
/// plain binary, so it accepts every type.
#[derive(Debug)]
struct RemoveCrs;

impl SedonaScalarKernel for RemoveCrs {
    fn return_type(&self, args: &[SedonaType]) -> Result<Option<SedonaType>> {
        match args {
            [ty] if is_wkb(ty) => ty.with_crs(Crs::None).map(Some),
            [ty] => Ok(Some(ty.clone())),
            _ => Ok(None),
        }
    }

    fn invoke_batch(
        &self,
        _arg_types: &[SedonaType],
        args: &[ColumnarValue],
    ) -> Result<ColumnarValue> {
        Ok(args[0].clone())
    }
}

fn is_wkb(ty: &SedonaType) -> bool {
    matches!(
        ty,
        SedonaType::Wkb(_, _) | SedonaType::WkbLarge(_, _) | SedonaType::WkbView(_, _)
    )
}

/// Returns a new schema when at least one geometry field's CRS metadata was
/// restored; `None` when the Union schema already matches the reconciled types.
fn reconcile_union_schema(union: &Union) -> Result<Option<DFSchema>> {
    let field_count = union.schema.fields().len();
    let mut changed = false;
    let mut qualified_fields = Vec::with_capacity(field_count);

    for i in 0..field_count {
        let (qualifier, field) = union.schema.qualified_field(i);
        let input_fields: Vec<_> = typed_input_fields(union, i).cloned().collect();

        let reconciled = match reconcile_geometry_field(field.as_ref(), &input_fields)? {
            Some(f) => {
                changed = true;
                Arc::new(f)
            }
            None => Arc::clone(field),
        };
        qualified_fields.push((qualifier.cloned(), reconciled));
    }

    if !changed {
        return Ok(None);
    }

    Ok(Some(DFSchema::new_with_metadata(
        qualified_fields,
        union.schema.metadata().clone(),
    )?))
}

fn reconcile_geometry_field(union_field: &Field, input_fields: &[Field]) -> Result<Option<Field>> {
    let mut input_types = Vec::with_capacity(input_fields.len());
    for field in input_fields {
        match SedonaType::from_storage_field(field)? {
            ty @ (SedonaType::Wkb(_, _)
            | SedonaType::WkbLarge(_, _)
            | SedonaType::WkbView(_, _)) => input_types.push(ty),
            // Non-geometry columns are left alone (DataFusion's intersection is fine).
            _ => return Ok(None),
        }
    }

    let Some(first) = input_types.first() else {
        return Ok(None);
    };

    // All inputs must share the same storage variant and edge type.
    if !input_types.iter().all(|ty| ty.match_signature(first)) {
        return Ok(None);
    }

    let crses: Vec<&Crs> = input_types.iter().map(|ty| ty.crs()).collect();
    let Some(reconciled_crs) = reconcile_equivalent_crs(&crses) else {
        return Ok(None);
    };

    let reconciled_ty = first.with_crs(reconciled_crs)?;

    let template = reconciled_ty.to_storage_field(union_field.name(), union_field.is_nullable())?;
    // Storage DataType is already unified by Union; only metadata needs restoring.
    if template.metadata() == union_field.metadata() {
        return Ok(None);
    }

    Ok(Some(
        Field::new(
            union_field.name(),
            union_field.data_type().clone(),
            union_field.is_nullable(),
        )
        .with_metadata(template.metadata().clone()),
    ))
}

/// When every CRS is equivalent under `crs_equals`, return the first one.
/// Returns `None` if any pair disagrees (including mixing a missing CRS with a
/// present one), or when every input already lacks a CRS (nothing to restore).
fn reconcile_equivalent_crs(crses: &[&Crs]) -> Option<Crs> {
    // Nothing to restore when every input already lacks a CRS.
    first_if_all_equal(crses.iter().copied()).filter(Option::is_some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_common::DFSchema;
    use datafusion_expr::EmptyRelation;
    use sedona_schema::crs::{OGC_CRS84_PROJJSON, deserialize_crs, lnglat};
    use sedona_schema::datatypes::{Edges, SedonaType};

    fn empty_with_field(field: Field) -> Arc<LogicalPlan> {
        let schema = Arc::new(
            DFSchema::from_unqualified_fields(vec![Arc::new(field)].into(), Default::default())
                .unwrap(),
        );
        Arc::new(LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema,
        }))
    }

    fn geom_field(name: &str, crs: Crs) -> Field {
        SedonaType::WkbView(Edges::Planar, crs)
            .to_storage_field(name, true)
            .unwrap()
    }

    #[test]
    fn restores_crs_when_authority_and_projjson_spellings_differ() {
        let auth = geom_field("g", deserialize_crs("OGC:CRS84").unwrap());
        let proj = geom_field("g", deserialize_crs(OGC_CRS84_PROJJSON).unwrap());
        assert_ne!(
            auth.metadata().get("ARROW:extension:metadata"),
            proj.metadata().get("ARROW:extension:metadata"),
            "precondition: metadata strings must differ"
        );

        let union = Union::try_new(vec![empty_with_field(auth), empty_with_field(proj)]).unwrap();
        let before = SedonaType::from_storage_field(union.schema.field(0)).unwrap();
        assert_eq!(
            before.crs(),
            &Crs::None,
            "DataFusion intersection drops differing CRS metadata"
        );

        let rule = ReconcileUnionCrs;
        let out = rule
            .analyze(LogicalPlan::Union(union), &ConfigOptions::default())
            .unwrap();
        let LogicalPlan::Union(out_union) = out else {
            panic!("expected Union");
        };
        let after = SedonaType::from_storage_field(out_union.schema.field(0)).unwrap();
        assert_eq!(after.crs(), &lnglat());
        assert!(matches!(after, SedonaType::WkbView(Edges::Planar, _)));
    }

    #[test]
    fn leaves_matching_metadata_alone() {
        let a = geom_field("g", deserialize_crs("OGC:CRS84").unwrap());
        let b = geom_field("g", deserialize_crs("OGC:CRS84").unwrap());
        let union = Union::try_new(vec![empty_with_field(a), empty_with_field(b)]).unwrap();
        let before_meta = union.schema.field(0).metadata().clone();

        let rule = ReconcileUnionCrs;
        let out = rule
            .analyze(LogicalPlan::Union(union), &ConfigOptions::default())
            .unwrap();
        let LogicalPlan::Union(out_union) = out else {
            panic!("expected Union");
        };
        assert_eq!(out_union.schema.field(0).metadata(), &before_meta);
    }

    #[test]
    fn does_not_invent_crs_when_inputs_disagree() {
        let a = geom_field("g", deserialize_crs("OGC:CRS84").unwrap());
        let b = geom_field("g", deserialize_crs("EPSG:3857").unwrap());
        let union = Union::try_new(vec![empty_with_field(a), empty_with_field(b)]).unwrap();
        let before = SedonaType::from_storage_field(union.schema.field(0)).unwrap();
        assert_eq!(before.crs(), &Crs::None);

        let rule = ReconcileUnionCrs;
        let out = rule
            .analyze(LogicalPlan::Union(union), &ConfigOptions::default())
            .unwrap();
        let LogicalPlan::Union(out_union) = out else {
            panic!("expected Union");
        };
        let after = SedonaType::from_storage_field(out_union.schema.field(0)).unwrap();
        assert_eq!(after.crs(), &Crs::None);

        // Type coercion and the physical Union take the metadata of the last input
        for input in &out_union.inputs {
            let input_type = SedonaType::from_storage_field(input.schema().field(0)).unwrap();
            assert_eq!(input_type.crs(), &Crs::None);
        }
    }

    #[test]
    fn returns_first_when_equivalent() {
        let crses = [
            deserialize_crs(OGC_CRS84_PROJJSON).unwrap(),
            deserialize_crs("OGC:CRS84").unwrap(),
        ];
        let refs: Vec<&Crs> = crses.iter().collect();
        let out = reconcile_equivalent_crs(&refs).unwrap();
        // Keep the first representation (PROJJSON here); do not normalize to
        // authority:code. Values still compare equal under crs_equals.
        assert_eq!(
            out.as_ref().unwrap().to_json(),
            crses[0].as_ref().unwrap().to_json()
        );
        assert_ne!(
            out.as_ref().unwrap().to_json(),
            crses[1].as_ref().unwrap().to_json()
        );
        assert_eq!(out, crses[1]);
    }
}
