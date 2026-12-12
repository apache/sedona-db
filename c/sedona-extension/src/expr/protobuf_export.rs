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

use arrow_schema::Schema;
use datafusion_common::{
    tree_node::{Transformed, TreeNode, TreeNodeContainer},
    Result,
};
use datafusion_expr::Expr;
use datafusion_physical_expr::{expressions::Literal, PhysicalExpr};
use datafusion_physical_plan::ExecutionPlan;
use datafusion_proto::{
    bytes::Serializeable,
    physical_plan::{
        to_proto::{serialize_physical_expr, serialize_physical_expr_with_converter},
        PhysicalExtensionCodec, PhysicalPlanDecodeContext, PhysicalPlanNodeExt,
        PhysicalProtoConverterExtension,
    },
    protobuf::{physical_expr_node::ExprType, PhysicalExprNode, PhysicalPlanNode},
};
use prost::Message;

use super::{LiteralEncoding, PlaceholderPhysicalExtensionCodec};

pub(super) fn logical_bytes(expr: &Expr, literals: LiteralEncoding) -> Result<Vec<u8>> {
    let bytes = match literals {
        LiteralEncoding::Native => expr.to_bytes()?,
        LiteralEncoding::Plain => strip_literal_metadata(expr.clone())?.data.to_bytes()?,
    };
    Ok(bytes.to_vec())
}

fn strip_literal_metadata(expr: Expr) -> Result<Transformed<Expr>> {
    expr.transform_up(|expr| match expr {
        Expr::Literal(value, Some(_)) => Ok(Transformed::yes(Expr::Literal(value, None))),
        // A scalar subquery's plan is separate from its enclosing expression tree.
        Expr::ScalarSubquery(mut subquery) => {
            let plan = Arc::unwrap_or_clone(subquery.subquery)
                .transform_up(|plan| plan.map_expressions(strip_literal_metadata))?;
            let outer = subquery
                .outer_ref_columns
                .map_elements(strip_literal_metadata)?;
            subquery.subquery = Arc::new(plan.data);
            subquery.outer_ref_columns = outer.data;
            Ok(Transformed::new(
                Expr::ScalarSubquery(subquery),
                plan.transformed || outer.transformed,
                plan.tnr,
            ))
        }
        expr => Ok(Transformed::no(expr)),
    })
}

pub(super) fn physical_bytes(
    expr: &Arc<dyn PhysicalExpr>,
    literals: LiteralEncoding,
) -> Result<Vec<u8>> {
    let codec = &PlaceholderPhysicalExtensionCodec;
    let proto = match literals {
        LiteralEncoding::Native => serialize_physical_expr(expr, codec)?,
        LiteralEncoding::Plain => PlainPhysicalLiterals.physical_expr_to_proto(expr, codec)?,
    };
    Ok(proto.encode_to_vec())
}

// Intercept literals during serialization so this also covers private expressions
// serialized by a parent, such as the current predicate of a dynamic filter.
struct PlainPhysicalLiterals;

impl PhysicalProtoConverterExtension for PlainPhysicalLiterals {
    fn physical_expr_to_proto(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<PhysicalExprNode> {
        if let Some(literal) = expr.downcast_ref::<Literal>() {
            return Ok(PhysicalExprNode {
                expr_id: expr.expression_id(),
                expr_type: Some(ExprType::Literal(literal.value().try_into()?)),
            });
        }
        serialize_physical_expr_with_converter(expr, codec, self)
    }

    fn execution_plan_to_proto(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        codec: &dyn PhysicalExtensionCodec,
    ) -> Result<PhysicalPlanNode> {
        PhysicalPlanNode::try_from_physical_plan_with_converter(Arc::clone(plan), codec, self)
    }

    fn proto_to_execution_plan(
        &self,
        proto: &PhysicalPlanNode,
        ctx: &PhysicalPlanDecodeContext<'_>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.default_proto_to_execution_plan(proto, ctx)
    }

    fn proto_to_physical_expr(
        &self,
        proto: &PhysicalExprNode,
        schema: &Schema,
        ctx: &PhysicalPlanDecodeContext<'_>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        self.default_proto_to_physical_expr(proto, schema, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_common::{metadata::FieldMetadata, ScalarValue};
    use datafusion_expr::{expr_fn::scalar_subquery, LogicalPlanBuilder};
    use std::collections::HashMap;

    #[test]
    fn strip_literal_metadata_preserves_alias_metadata_inside_subquery() -> Result<()> {
        let metadata = FieldMetadata::from(HashMap::from([("key".into(), "value".into())]));
        let projected = |literal_metadata| {
            Expr::Literal(ScalarValue::Int32(Some(7)), literal_metadata)
                .alias_with_metadata("x", Some(metadata.clone()))
        };
        let plan = LogicalPlanBuilder::empty(true)
            .project([projected(Some(metadata.clone()))])?
            .build()?;
        let stripped = strip_literal_metadata(scalar_subquery(Arc::new(plan)))?;
        assert!(stripped.transformed);
        let Expr::ScalarSubquery(subquery) = stripped.data else {
            panic!("expected a scalar subquery");
        };
        assert_eq!(subquery.subquery.expressions(), [projected(None)]);
        Ok(())
    }
}
