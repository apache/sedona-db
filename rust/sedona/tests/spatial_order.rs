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

use arrow_array::{Int32Array, ListArray, RecordBatch, StructArray, UInt64Array};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Schema};
use datafusion_common::Result;
use datafusion_expr::{col, ColumnarValue};
use rstest::rstest;
use sedona::context::{SedonaContext, SedonaDataFrame, SedonaWriteOptions};
use sedona_expr::scalar_udf::SimpleSedonaScalarKernel;
use sedona_functions::sd_order_lnglat::OrderLngLat;
use sedona_schema::datatypes::{
    SedonaType, WKB_GEOGRAPHY, WKB_GEOMETRY, WKB_LARGE_GEOGRAPHY, WKB_LARGE_GEOMETRY,
    WKB_VIEW_GEOGRAPHY, WKB_VIEW_GEOMETRY,
};
use sedona_schema::{extension_type::ExtensionType, matchers::ArgMatcher};
use sedona_testing::create::create_array;

async fn context(data_type: SedonaType, interactive: bool) -> Result<SedonaContext> {
    let mut ctx = if interactive {
        SedonaContext::new_local_interactive().await?
    } else {
        SedonaContext::new()
    };
    // An easily verified spatial order that differs from WKB byte ordering,
    // without requiring the optional S2 native library.
    ctx.register_scalar_kernels(
        [(
            "sd_order",
            OrderLngLat::new(|(x, _)| if x.is_nan() { u64::MAX } else { x as u64 }),
        )]
        .into_iter(),
    )?;
    let geom = create_array(
        &[
            Some("POINT (3 0)"),
            Some("POINT (1 0)"),
            None,
            Some("POINT (2 0)"),
            Some("POINT (1 0)"),
            Some("POINT EMPTY"),
        ],
        &data_type,
    );
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        data_type.to_storage_field("geom", true)?,
        // Same bytes, deliberately without extension metadata.
        Field::new("bytes", geom.data_type().clone(), true),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3, 4, 5])),
            geom.clone(),
            geom,
        ],
    )?;
    ctx.ctx.register_batch("points", batch)?;
    Ok(ctx)
}

#[rstest]
#[tokio::test]
async fn reject_implicit_geometry_comparisons(
    #[values(
        WKB_GEOMETRY,
        WKB_LARGE_GEOMETRY,
        WKB_VIEW_GEOMETRY,
        WKB_GEOGRAPHY,
        WKB_LARGE_GEOGRAPHY,
        WKB_VIEW_GEOGRAPHY
    )]
    data_type: SedonaType,
) -> Result<()> {
    let ctx = context(data_type, false).await?;
    let queries = [
        "SELECT ST_Point(1, 0) = ST_Point(1, 0)",
        "SELECT geom = geom FROM points",
        "SELECT geom <> geom FROM points",
        "SELECT geom < geom FROM points",
        "SELECT geom <= geom FROM points",
        "SELECT geom > geom FROM points",
        "SELECT geom >= geom FROM points",
        "SELECT geom IS DISTINCT FROM geom FROM points",
        "SELECT geom IS NOT DISTINCT FROM geom FROM points",
        "SELECT bytes = geom FROM points",
        "SELECT geom = bytes FROM points",
        "SELECT geom BETWEEN geom AND geom FROM points",
        "SELECT geom NOT BETWEEN geom AND geom FROM points",
        "SELECT bytes BETWEEN bytes AND geom FROM points",
        "SELECT geom IN (geom) FROM points",
        "SELECT geom NOT IN (geom) FROM points",
        "SELECT bytes IN (geom) FROM points",
        "SELECT geom IN (SELECT geom FROM points) FROM points",
        "SELECT bytes IN (SELECT geom FROM points) FROM points",
        "SELECT geom NOT IN (SELECT bytes FROM points) FROM points",
        "SELECT geom = ANY (SELECT geom FROM points) FROM points",
        "SELECT bytes > ALL (SELECT geom FROM points) FROM points",
        "SELECT p.id FROM points p JOIN points q ON p.geom = q.geom",
        "SELECT p.id FROM points p JOIN points q USING (geom)",
        "SELECT p.id FROM points p LEFT JOIN points q ON p.geom < q.geom",
        "SELECT p.id FROM points p LEFT SEMI JOIN points q ON p.geom = q.geom",
        "SELECT p.id FROM points p WHERE EXISTS (SELECT 1 FROM points q WHERE p.geom = q.geom)",
        "SELECT CASE geom WHEN geom THEN 1 ELSE 0 END FROM points",
        "SELECT CASE bytes WHEN geom THEN 1 ELSE 0 END FROM points",
        "SELECT DISTINCT geom FROM points",
        "SELECT DISTINCT * FROM points",
        "SELECT DISTINCT ON (geom) id FROM points ORDER BY geom, id LIMIT 1",
        "SELECT COUNT(DISTINCT geom) FROM points",
        "SELECT ARRAY_AGG(DISTINCT geom ORDER BY geom) FROM points",
        "SELECT COUNT(*) FROM points GROUP BY geom",
        "SELECT COUNT(*) FROM points GROUP BY GROUPING SETS ((geom), ())",
        "SELECT COUNT(*) FROM points GROUP BY ROLLUP(geom)",
        "SELECT COUNT(*) FROM points GROUP BY CUBE(geom)",
        "SELECT COUNT(*) OVER (PARTITION BY geom) FROM points",
        "SELECT COUNT(DISTINCT geom) OVER () FROM points",
        "SELECT MIN(geom) FROM points",
        "SELECT MAX(geom) FROM points",
        "SELECT MIN(geom) OVER () FROM points",
        "SELECT NULLIF(geom, geom) FROM points",
        "SELECT GREATEST(geom, geom) FROM points",
        "SELECT LEAST(geom, geom) FROM points",
        "SELECT geom FROM points UNION SELECT geom FROM points",
        "SELECT geom FROM points INTERSECT SELECT geom FROM points",
        "SELECT geom FROM points EXCEPT SELECT geom FROM points",
        "SELECT geom FROM points INTERSECT ALL SELECT geom FROM points",
        "SELECT geom FROM points EXCEPT ALL SELECT geom FROM points",
        "SELECT 1 WHERE (SELECT geom FROM points LIMIT 1) = (SELECT geom FROM points LIMIT 1)",
        "SELECT id FROM points WHERE FALSE AND geom = geom",
        "SELECT id FROM points WHERE TRUE OR geom = geom",
    ];
    for sql in queries {
        let result = async { ctx.ctx.sql(sql).await?.collect().await }.await;
        let err = result.expect_err(sql).to_string();
        assert!(err.contains("ST_AsBinary(geom)"), "{sql}: {err}");
        assert!(err.contains("geometry/geography"), "{sql}: {err}");
    }
    Ok(())
}

#[tokio::test]
async fn reject_tuple_geometry_comparisons() -> Result<()> {
    let ctx = context(WKB_GEOMETRY, false).await?;
    let queries = [
        "SELECT (geom, id) > (geom, id) FROM points",
        "SELECT id FROM points WHERE struct(geom, id) > struct(ST_Point(1, 0), 1)",
        "SELECT (geom, id) = (geom, id) FROM points",
        "SELECT (geom, id) <> (geom, id) FROM points",
        "SELECT (geom, id) IS DISTINCT FROM (geom, id) FROM points",
        "SELECT (geom, id) BETWEEN (geom, id) AND (geom, id) FROM points",
        "SELECT (geom, id) IN ((geom, id)) FROM points",
        "SELECT (geom, id) IN (SELECT (geom, id) FROM points) FROM points",
        "SELECT DISTINCT (geom, id) FROM points",
        "SELECT COUNT(*) FROM points GROUP BY (geom, id)",
        "SELECT COUNT(*) OVER (PARTITION BY (geom, id)) FROM points",
        "SELECT (geom, id) FROM points UNION SELECT (geom, id) FROM points",
        "SELECT named_struct('g', geom, 'i', id) = named_struct('g', geom, 'i', id) FROM points",
        "SELECT [geom] = [geom] FROM points",
        "SELECT MIN((geom, id)) FROM points",
        "SELECT NULLIF((geom, id), (geom, id)) FROM points",
        "SELECT GREATEST((geom, id), (geom, id)) FROM points",
        "SELECT CASE (geom, id) WHEN (geom, id) THEN 1 ELSE 0 END FROM points",
        "SELECT p.id FROM points p JOIN points q ON (p.geom, p.id) = (q.geom, q.id)",
        "WITH t AS (SELECT (geom, id) AS tup FROM points) SELECT * FROM t WHERE tup = tup",
        "WITH t AS (SELECT (geom, id) AS tup, id FROM points) SELECT t1.id FROM t t1 JOIN t t2 ON t1.id = t2.id WHERE t1.tup > t2.tup",
        "WITH t AS (SELECT (geom, id) AS tup, id FROM points) SELECT DISTINCT t1.tup FROM t t1 JOIN t t2 ON t1.id = t2.id",
        "WITH t AS (SELECT (geom, id) AS tup, COUNT(*) OVER () AS c FROM points) SELECT * FROM t WHERE tup = tup",
        "SELECT struct(struct(geom, id), 1) = struct(struct(geom, id), 1) FROM points",
        "SELECT 1 WHERE (SELECT (geom, id) FROM points LIMIT 1) = (SELECT (geom, id) FROM points LIMIT 1)",
        "SELECT COALESCE(geom, bytes) = COALESCE(geom, bytes) FROM points",
        "SELECT (CASE WHEN id > 0 THEN geom ELSE bytes END) = bytes FROM points",
    ];
    for sql in queries {
        let result = async { ctx.ctx.sql(sql).await?.collect().await }.await;
        let err = result.expect_err(sql).to_string();
        assert!(err.contains("ST_AsBinary(geom)"), "{sql}: {err}");
        assert!(err.contains("geometry/geography"), "{sql}: {err}");
    }
    Ok(())
}

#[tokio::test]
async fn geometry_comparison_escape_hatches() -> Result<()> {
    let ctx = context(WKB_GEOMETRY, false).await?;
    // Explicit binary keys retain both ordering and equality behavior.
    for template in [
        "SELECT id FROM points WHERE {key} > ST_AsBinary(ST_Point(1, 0)) ORDER BY {key}, id",
        "SELECT id FROM points WHERE {key} = ST_AsBinary(ST_Point(1, 0)) ORDER BY id",
        "SELECT ARRAY_AGG(DISTINCT {key} ORDER BY {key}) FROM points",
        "SELECT DISTINCT {key} AS key FROM points ORDER BY key",
        "SELECT DISTINCT ON ({key}) id FROM points ORDER BY {key}, id",
        "SELECT COUNT(*) FROM points GROUP BY {key} ORDER BY {key}",
        "SELECT id, COUNT(*) OVER (PARTITION BY {key}) n FROM points ORDER BY id",
        "SELECT {key} FROM points UNION SELECT {key} FROM points ORDER BY 1",
        "SELECT {key} FROM points INTERSECT SELECT {key} FROM points ORDER BY 1",
        "SELECT {key} FROM points EXCEPT SELECT {key} FROM points ORDER BY 1",
        "SELECT MIN({key}), MAX({key}) FROM points",
        "SELECT NULLIF({key}, {key}) FROM points",
        "SELECT GREATEST({key}, {key}), LEAST({key}, {key}) FROM points",
    ] {
        let explicit = ctx
            .ctx
            .sql(&template.replace("{key}", "ST_AsBinary(geom)"))
            .await?
            .collect()
            .await?;
        let bytes = ctx
            .ctx
            .sql(&template.replace("{key}", "bytes"))
            .await?
            .collect()
            .await?;
        // Expressions have different names but identical data and storage types.
        assert_eq!(explicit.len(), bytes.len(), "{template}");
        for (actual, expected) in explicit.iter().zip(&bytes) {
            assert_eq!(actual.columns(), expected.columns(), "{template}");
        }
    }

    for sql in [
        "SELECT COALESCE(1, 2.0) = 1",
        "SELECT GREATEST(1, 2.0) > 1, NULLIF(1, 2.0)",
        "SELECT CASE 1 WHEN 1.0 THEN 1 ELSE 0 END",
        "SELECT DISTINCT COALESCE(1, 2.0)",
        "SELECT geom IS NULL, geom IS NOT NULL FROM points",
        "SELECT ST_X(geom) > 0 FROM points",
        "SELECT id FROM points WHERE sd_order(geom) > sd_order(ST_Point(1, 0)) ORDER BY sd_order(geom), id",
        "SELECT DISTINCT ST_X(geom) FROM points",
        "SELECT COUNT(*) FROM points GROUP BY ST_X(geom)",
        "SELECT DISTINCT ON (id) geom FROM points ORDER BY id, geom",
        "SELECT ARRAY_AGG(geom ORDER BY geom) FROM points",
        "SELECT geom, COUNT(*) OVER (PARTITION BY id) FROM points",
        "SELECT CASE WHEN geom IS NULL THEN ST_Point(0, 0) ELSE geom END FROM points",
        "SELECT geom FROM points UNION ALL SELECT geom FROM points",
        "SELECT struct(ST_AsBinary(geom), id) = struct(ST_AsBinary(geom), id) FROM points",
        "SELECT id FROM points WHERE struct(sd_order(geom), id) > struct(sd_order(ST_Point(1, 0)), 1) ORDER BY sd_order(geom), id",
        "WITH t AS (SELECT struct(ST_AsBinary(geom), id) AS tup FROM points) SELECT * FROM t WHERE tup = tup",
    ] {
        let result = async { ctx.ctx.sql(sql).await?.collect().await }.await;
        result.unwrap_or_else(|err| panic!("{sql}: {err}"));
    }
    #[cfg(any(feature = "geo", feature = "geos"))]
    for sql in [
        "SELECT ST_Equals(geom, geom) = TRUE FROM points",
        "SELECT p.id FROM points p JOIN points q ON ST_Equals(p.geom, q.geom)",
    ] {
        ctx.ctx.sql(sql).await?.collect().await?;
    }
    Ok(())
}

#[tokio::test]
async fn geometry_comparisons_validate_before_coercion() -> Result<()> {
    let ctx = SedonaContext::new();
    let values = [Some("POINT (1 0)")];
    let geom = create_array(&values, &WKB_GEOMETRY);
    let bytes = create_array(&values, &WKB_VIEW_GEOMETRY);
    let field = Arc::new(WKB_GEOMETRY.to_storage_field("geom", true)?);
    let nested = Arc::new(StructArray::new(
        vec![field.clone()].into(),
        vec![geom.clone()],
        None,
    ));
    let list = Arc::new(ListArray::new(
        field.clone(),
        OffsetBuffer::from_lengths([1]),
        geom.clone(),
        None,
    ));
    let schema = Arc::new(Schema::new(vec![
        field.as_ref().clone(),
        Field::new("bytes", DataType::BinaryView, true),
        Field::new("nested", DataType::Struct(vec![field.clone()].into()), true),
        Field::new("list", DataType::List(field), true),
    ]));
    ctx.ctx.register_batch(
        "mixed",
        RecordBatch::try_new(schema, vec![geom, bytes, nested, list])?,
    )?;
    for sql in [
        // Coercing Binary to BinaryView strips the geometry extension metadata.
        "SELECT geom = bytes FROM mixed",
        "SELECT bytes < geom FROM mixed",
        "SELECT DISTINCT nested FROM mixed",
        "SELECT nested = nested FROM mixed",
        "SELECT DISTINCT list FROM mixed",
        "SELECT list = list FROM mixed",
    ] {
        let result = async { ctx.ctx.sql(sql).await?.collect().await }.await;
        assert!(
            result
                .expect_err(sql)
                .to_string()
                .contains("ST_AsBinary(geom)"),
            "{sql}"
        );
    }
    ctx.ctx
        .sql("SELECT ST_AsBinary(geom) = bytes FROM mixed")
        .await?
        .collect()
        .await?;

    // DataFrame plans must use the same validation, without going through SQL.
    let df = ctx
        .ctx
        .table("mixed")
        .await?
        .filter(col("geom").eq(col("bytes")))?;
    assert!(df
        .collect()
        .await
        .unwrap_err()
        .to_string()
        .contains("ST_AsBinary(geom)"));
    Ok(())
}

async fn ids(ctx: &SedonaContext, sql: &str) -> Result<Vec<i32>> {
    Ok(ctx
        .ctx
        .sql(sql)
        .await?
        .collect()
        .await?
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect())
}

#[rstest]
#[tokio::test]
async fn spatial_sort_types_and_options(
    #[values(
        WKB_GEOMETRY,
        WKB_LARGE_GEOMETRY,
        WKB_VIEW_GEOMETRY,
        WKB_GEOGRAPHY,
        WKB_LARGE_GEOGRAPHY,
        WKB_VIEW_GEOGRAPHY
    )]
    data_type: SedonaType,
    #[values(false, true)] interactive: bool,
) -> Result<()> {
    let ctx = context(data_type, interactive).await?;
    for (options, expected) in [
        ("ASC NULLS LAST", vec![1, 4, 3, 0, 5, 2]),
        ("ASC NULLS FIRST", vec![2, 1, 4, 3, 0, 5]),
        ("DESC NULLS LAST", vec![5, 0, 3, 1, 4, 2]),
        ("DESC NULLS FIRST", vec![2, 5, 0, 3, 1, 4]),
    ] {
        assert_eq!(
            ids(
                &ctx,
                &format!("SELECT id FROM points ORDER BY geom {options}, id")
            )
            .await?,
            expected
        );
        assert_eq!(
            ids(
                &ctx,
                &format!("SELECT id FROM points ORDER BY geom {options}, id LIMIT 3")
            )
            .await?,
            expected[..3]
        );
    }

    let df = ctx.ctx.table("points").await?.sort(vec![
        col("geom").sort(true, false),
        col("id").sort(true, false),
    ])?;
    let plan = df.clone().into_optimized_plan()?;
    assert!(plan
        .display_indent()
        .to_string()
        .contains("sd_order(points.geom)"));
    assert_eq!(plan.schema().as_ref(), df.schema());
    assert_eq!(ctx.ctx.state().optimize(&plan)?, plan);
    // A binary column is not a geometry, even if its values happen to be WKB.
    let binary = ctx
        .ctx
        .sql("SELECT id FROM points ORDER BY bytes")
        .await?
        .into_optimized_plan()?;
    assert!(!binary.display_indent().to_string().contains("sd_order"));
    Ok(())
}

#[rstest]
#[case("SELECT id FROM points ORDER BY {key}, id", "geom")]
#[case(
    "SELECT id FROM points ORDER BY {key} DESC NULLS FIRST, id DESC LIMIT 4",
    "geom"
)]
#[case("SELECT id FROM points ORDER BY {key}, id LIMIT 3 OFFSET 1", "geom")]
#[case(
    "SELECT id FROM (SELECT id, geom AS g FROM points) p ORDER BY {key}, id",
    "g"
)]
#[case("SELECT id FROM points ORDER BY {key}, id", "ST_Point(ST_X(geom), 0)")]
#[case("SELECT ARRAY_AGG(id ORDER BY {key}, id) AS ids FROM points", "geom")]
#[case(
    "SELECT id, ROW_NUMBER() OVER (ORDER BY {key}, id ROWS UNBOUNDED PRECEDING) AS n FROM points ORDER BY id",
    "geom"
)]
#[case(
    "SELECT id, RANK() OVER (ORDER BY {key} ROWS UNBOUNDED PRECEDING) AS n FROM points ORDER BY id",
    "geom"
)]
#[case("SELECT id, ARRAY_AGG(id) OVER (ORDER BY {key}, id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS ids FROM points ORDER BY id", "geom")]
#[case(
    "SELECT DISTINCT ON (ST_AsBinary(geom)) id FROM points ORDER BY ST_AsBinary(geom), {key} DESC, id DESC",
    "ST_Point(ST_X(geom), 0)"
)]
#[case("SELECT id FROM points WHERE id IN (SELECT id FROM points ORDER BY {key}, id LIMIT 3) ORDER BY id", "geom")]
#[case(
    "SELECT id FROM (SELECT * FROM points UNION ALL SELECT * FROM points) p ORDER BY {key}, id",
    "geom"
)]
#[tokio::test]
async fn spatial_sort_sql(#[case] template: &str, #[case] key: &str) -> Result<()> {
    let ctx = context(WKB_GEOMETRY, false).await?;
    let implicit = template.replace("{key}", key);
    let explicit = template.replace("{key}", &format!("sd_order({key})"));
    let actual = ctx.ctx.sql(&implicit).await?;
    let actual = actual.collect().await?;
    let expected = ctx.ctx.sql(&explicit).await?.collect().await?;
    assert_eq!(actual, expected, "{implicit}");
    Ok(())
}

#[tokio::test]
async fn spatial_sort_preserves_expression_names() -> Result<()> {
    let ctx = context(WKB_GEOMETRY, false).await?;
    for sql in [
        "SELECT ARRAY_AGG(id ORDER BY geom) FROM points",
        "SELECT ROW_NUMBER() OVER (ORDER BY geom ROWS UNBOUNDED PRECEDING) FROM points",
    ] {
        let df = ctx.ctx.sql(sql).await?;
        let schema = df.schema().clone();
        let optimized = df.into_optimized_plan()?;
        assert_eq!(optimized.schema().as_arrow(), schema.as_arrow());
        assert!(optimized
            .display_indent()
            .to_string()
            .contains("sd_order(points.geom)"));
        ctx.ctx
            .execute_logical_plan(optimized)
            .await?
            .collect()
            .await?;
    }
    Ok(())
}

#[tokio::test]
async fn spatial_sort_writer() -> Result<()> {
    let ctx = context(WKB_GEOMETRY, true).await?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("sorted.parquet");
    let path = path.to_str().unwrap();
    ctx.ctx
        .table("points")
        .await?
        .write_geoparquet(
            &ctx,
            path,
            SedonaWriteOptions::new()
                .with_single_file_output(true)
                .with_sort_by(vec![
                    col("geom").sort(true, false),
                    col("id").sort(false, false),
                ]),
            None,
        )
        .await?;
    assert_eq!(
        ids(&ctx, &format!("SELECT id FROM '{path}'")).await?,
        vec![4, 1, 3, 0, 5, 2]
    );
    Ok(())
}

#[tokio::test]
async fn spatial_sort_without_matching_kernel() -> Result<()> {
    let ctx = context(WKB_GEOMETRY, false).await?;
    ctx.ctx
        .register_udf(sedona_functions::sd_order::sd_order_udf().into());
    let df = ctx
        .ctx
        .sql("SELECT id FROM points ORDER BY geom, id")
        .await?;
    let plan = df.clone().into_optimized_plan()?;
    assert!(!plan.display_indent().to_string().contains("sd_order"));
    assert_eq!(ctx.ctx.state().optimize(&plan)?, plan);
    assert_eq!(
        df.collect().await?,
        ctx.ctx
            .sql("SELECT id FROM points ORDER BY bytes, id")
            .await?
            .collect()
            .await?
    );
    Ok(())
}

#[tokio::test]
async fn sort_custom_type_with_registered_overloads() -> Result<()> {
    let mut ctx = SedonaContext::new();
    let custom_type = SedonaType::UnrecognizedExtension(ExtensionType::new(
        "test.custom_order",
        DataType::Int32,
        None,
    ));
    let values = Arc::new(Int32Array::from(vec![3, 1, 2]));
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            custom_type.to_storage_field("custom", false)?,
            Field::new("raw", DataType::Int32, false),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            values.clone(),
            values,
        ],
    )?;
    ctx.ctx.register_batch("custom_values", batch)?;
    let sql = "SELECT id, custom FROM custom_values ORDER BY custom";
    assert_eq!(ids(&ctx, sql).await?, vec![1, 2, 0]);

    // Registration alone enables custom ordering. A later overload takes
    // precedence, and each rewrite uses the current session's implementation.
    for (reverse, expected) in [(true, vec![0, 2, 1]), (false, vec![1, 2, 0])] {
        let kernel = SimpleSedonaScalarKernel::new_ref(
            ArgMatcher::new(
                vec![ArgMatcher::is_exact(custom_type.clone())],
                SedonaType::Arrow(DataType::UInt64),
            ),
            Arc::new(move |_, args| {
                let array = args[0].to_array(1)?;
                let values = array.as_any().downcast_ref::<Int32Array>().unwrap();
                let keys = UInt64Array::from_iter(
                    values
                        .iter()
                        .map(|v| v.map(|v| if reverse { (10 - v) as u64 } else { v as u64 })),
                );
                Ok(ColumnarValue::Array(Arc::new(keys)))
            }),
        );
        ctx.register_scalar_kernels([("sd_order", kernel)].into_iter())?;
        let df = ctx.ctx.sql(sql).await?;
        let schema = df.schema().clone();
        let plan = df.into_optimized_plan()?;
        assert!(plan
            .display_indent()
            .to_string()
            .contains("sd_order(custom_values.custom)"));
        assert_eq!(plan.schema().as_arrow(), schema.as_arrow());
        assert_eq!(ctx.ctx.state().optimize(&plan)?, plan);
        assert_eq!(ids(&ctx, sql).await?, expected);
        assert_eq!(
            ids(&ctx, "SELECT id FROM custom_values ORDER BY raw").await?,
            vec![1, 2, 0]
        );
    }
    Ok(())
}
