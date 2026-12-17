# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

test_that("the global context is never replaced", {
  # Check a few times to make sure this is true
  ctx <- sd_connect(global = TRUE)
  expect_true(rlang::is_reference(ctx, global_ctx$ctx))

  ctx <- sd_connect(global = TRUE)
  expect_true(rlang::is_reference(ctx, global_ctx$ctx))

  expect_snapshot_warning(
    expect_true(
      rlang::is_reference(
        sd_connect(global = TRUE, memory_limit = "5g"),
        global_ctx$ctx
      )
    )
  )
})

test_that("scoped connections can be created", {
  ctx <- sd_connect(
    memory_limit = "1g",
    temp_dir = tempfile(),
    memory_pool_type = "fair",
    unspillable_reserve_ratio = 0.5
  )

  df <- data.frame(x = 1:10)
  sd_to_view(df, "some_name", ctx = ctx, overwrite = TRUE)

  df2 <- data.frame(y = 11:20)
  sd_to_view(df2, "some_name", overwrite = TRUE)

  expect_identical(
    ctx |> sd_ctx_view("some_name") |> sd_collect(),
    df
  )

  expect_identical(
    sd_view("some_name") |> sd_collect(),
    df2
  )
})

test_that("unrecognized options result in a warning", {
  expect_snapshot_warning(sd_connect(not_an_option = "foofy"))
})

test_that("sd_read_parquet() works", {
  path <- system.file("files/natural-earth_cities_geo.parquet", package = "sedonadb")
  path_copy <- file.path(withr::local_tempdir(), "cities-copy.parquet")
  expect_true(file.copy(path, path_copy))
  expect_identical(sd_count(sd_read_parquet(path)), 243)

  expect_identical(sd_count(sd_read_parquet(c(path, path_copy))), 243 * 2)
})

test_that("sd_read() resolves registered formats and options", {
  parquet <- system.file("files/natural-earth_cities_geo.parquet", package = "sedonadb")
  parquet_copy <- file.path(withr::local_tempdir(), "cities-copy.parquet")
  expect_true(file.copy(parquet, parquet_copy))
  expect_identical(sd_count(sd_read(parquet)), 243)
  expect_identical(
    sd_count(sd_read(c(parquet, parquet_copy), format = "parquet")),
    486
  )

  csv <- tempfile(fileext = ".csv")
  writeLines(c("x;y", "1;a", "2;b"), csv)
  expect_equal(
    sd_read(csv, options = list(delimiter = ";")) |> sd_collect(),
    data.frame(x = c(1, 2), y = c("a", "b"))
  )

  expect_error(sd_read(csv, options = list()), NA)
  expect_error(sd_read(csv, options = c(delimiter = ";")), "named list")
  expect_error(sd_read(csv, options = list(";")), "named list")
  expect_error(sd_read(csv, check_extension = NA), "TRUE or FALSE")

  mixed <- tempfile()
  dir.create(mixed)
  writeLines(c("x", "1"), file.path(mixed, "included.csv"))
  writeLines(c("x", "2"), file.path(mixed, "ignored.txt"))
  expect_identical(sd_count(sd_read(mixed, format = "csv")), 1)
  expect_identical(
    sd_count(sd_read(mixed, format = "csv", check_extension = TRUE)),
    1
  )

  partitioned <- tempfile()
  dir.create(file.path(partitioned, "group=a"), recursive = TRUE)
  writeLines(c("x", "1"), file.path(partitioned, "group=a", "part.csv"))
  partitioned_out <- sd_read(
    partitioned,
    format = "csv",
    partitioning = "group"
  ) |>
    sd_collect()
  expect_identical(partitioned_out$group, "a")

  unpartitioned_out <- sd_read(
    partitioned,
    format = "csv",
    partitioning = character()
  ) |>
    sd_collect()
  expect_false("group" %in% names(unpartitioned_out))
})

test_that("sd_read() reads GeoTIFF metadata and native tiles", {
  path <- testthat::test_path(
    "../../../../submodules/sedona-testing/data/raster/landsat8.tif"
  )
  skip_if_not(file.exists(path), "sedona-testing raster fixtures are unavailable")

  tryCatch(
    {
      raster <- sd_read(path)
      expect_identical(colnames(raster), "raster")
      expect_identical(sd_count(raster), 1)

      tiled <- sd_read(path, format = "tif", options = list(tile = TRUE))
      expect_identical(colnames(tiled), "raster")
      expect_identical(sd_count(tiled), 4)
    },
    error = function(cnd) {
      format_unregistered <- grepl(
        "No format registered for extension 'tif'",
        conditionMessage(cnd),
        fixed = TRUE
      )
      if (format_unregistered) {
        skip("sedonadb was built without GDAL support")
      }

      gdal_unavailable <- grepl(
        "GDAL is not configured|Failed to load GDAL library",
        conditionMessage(cnd)
      )
      if (gdal_unavailable) {
        skip("GDAL is not available in this test environment")
      }

      stop(cnd)
    }
  )
})

test_that("sd_read_parquet() forwards reader options", {
  path <- system.file("files/natural-earth_cities_geo.parquet", package = "sedonadb")

  expect_identical(
    sd_count(sd_read_parquet(
      path,
      geometry_columns = '{"geometry":{"encoding":"WKB"}}',
      validate = TRUE
    )),
    243
  )

  expect_error(
    sd_read_parquet(path, options = list("aws.unknown_option" = "value")),
    "Unknown AWS option"
  )
  expect_error(
    sd_read_parquet(path, geometry_columns = "not JSON"),
    "Invalid geometry_columns JSON"
  )
})

test_that("sd_read_parquet() configures hive partitioning", {
  path <- system.file("files/natural-earth_cities_geo.parquet", package = "sedonadb")
  partition_root <- withr::local_tempdir()
  partition_dir <- file.path(partition_root, "group=a")
  dir.create(partition_dir)
  file.copy(path, file.path(partition_dir, "data.parquet"))

  expect_true("group" %in% colnames(sd_read_parquet(partition_root)))
  expect_true(
    "group" %in% colnames(sd_read_parquet(partition_root, partitioning = "group"))
  )
  expect_false(
    "group" %in% colnames(sd_read_parquet(partition_root, partitioning = character()))
  )
})

test_that("views can be created and dropped", {
  df <- sd_sql("SELECT 1 as one")
  expect_true(rlang::is_reference(sd_to_view(df, "foofy"), df))
  expect_identical(
    sd_sql("SELECT * FROM foofy") |> sd_collect(),
    data.frame(one = 1)
  )

  expect_identical(
    sd_view("foofy") |> sd_collect(),
    data.frame(one = 1)
  )

  sd_drop_view("foofy")
  expect_error(sd_sql("SELECT * FROM foofy"), "table '(.*?)' not found")
  expect_error(sd_view("foofy"), "No table named 'foofy'")
})

test_that("scalar udfs can be registered", {
  udf <- ctx()$scalar_udf_xptr("st_envelope")
  expect_s3_class(udf, "datafusion_scalar_udf")

  sd_register_udf(udf)
  df <- sd_sql("SELECT ST_Envelope(ST_Point(0, 1)) as geom") |> sd_collect()
  expect_identical(
    wk::as_wkt(df$geom),
    wk::wkt("POINT (0 1)")
  )
})

test_that("configure_proj() errors for invalid inputs", {
  expect_error(
    sd_configure_proj("not a preset"),
    "Unknown preset"
  )

  expect_error(
    sd_configure_proj(database_path = "file that does not exist"),
    "Invalid database path"
  )

  expect_error(
    sd_configure_proj(search_path = "dir that does not exist"),
    "Invalid search path"
  )
})

test_that("configure_gdal() errors for invalid inputs", {
  expect_error(
    sd_configure_gdal("not a preset"),
    "Unknown preset"
  )

  expect_error(
    sd_configure_gdal(shared_library = "file that does not exist"),
    "Failed to load GDAL"
  )
})

test_that(".fns can have its contents listed", {
  expect_contains(names(.fns), "st_intersects")
  expect_contains(.DollarNames(.fns, "st_int"), "st_intersects")
})

test_that("sd_sql() applies params to query", {
  df <- sd_sql(
    "SELECT ST_AsText(ST_Translate($1, $2, $3)) AS geom",
    params = list(wk::as_wkb("POINT (0 0)"), 2, 3)
  )

  expect_identical(
    df |> sd_collect(),
    data.frame(geom = "POINT (2 3)")
  )
})

test_that("sd_ctx_sql() validates arguments before executing eager DML", {
  ctx <- sd_connect()
  sd_ctx_sql(ctx, "CREATE TABLE dml_test (id INT)")

  withr::with_options(list(warn = 2), {
    expect_error(
      sd_ctx_sql(ctx, "INSERT INTO dml_test VALUES (1)", param = list(1L)),
      "Unsupported arguments in sd_sql"
    )
  })
  expect_identical(sd_count(sd_ctx_sql(ctx, "SELECT * FROM dml_test")), 0)

  expect_error(
    sd_ctx_sql(ctx, "INSERT INTO dml_test VALUES (1)", params = list(1:2)),
    "non-scalar"
  )
  expect_identical(sd_count(sd_ctx_sql(ctx, "SELECT * FROM dml_test")), 0)

  expect_error(
    sd_ctx_sql(ctx, "INSERT INTO dml_test VALUES (1)", params = list(x = 1L, 2L)),
    "all named or all unnamed"
  )
  expect_identical(sd_count(sd_ctx_sql(ctx, "SELECT * FROM dml_test")), 0)

  expect_error(
    sd_ctx_sql(
      ctx,
      "INSERT INTO dml_test VALUES (1)",
      params = list(sd_expr_column("x", factory = sd_expr_factory(ctx)))
    ),
    "Expected literal expression"
  )
  expect_identical(sd_count(sd_ctx_sql(ctx, "SELECT * FROM dml_test")), 0)
})

test_that("parameterized DML executes once on bind in R", {
  ctx <- sd_connect()
  sd_ctx_sql(ctx, "CREATE TABLE dml_param_test (id INT)")

  df <- sd_ctx_sql(ctx, "INSERT INTO dml_param_test VALUES ($1)")
  expect_identical(sd_count(sd_ctx_sql(ctx, "SELECT * FROM dml_param_test")), 0)

  bound <- df |> sd_with_params(99L)
  expect_identical(
    sd_ctx_sql(ctx, "SELECT id FROM dml_param_test ORDER BY id") |> sd_collect(),
    data.frame(id = 99L)
  )
  expect_identical(sd_collect(bound), data.frame(count = 1))
  expect_identical(sd_collect(bound), data.frame(count = 1))
  expect_identical(
    sd_ctx_sql(ctx, "SELECT id FROM dml_param_test ORDER BY id") |> sd_collect(),
    data.frame(id = 99L)
  )

  df |> sd_with_params(100L)
  bound_sql <- sd_ctx_sql(
    ctx,
    "INSERT INTO dml_param_test VALUES ($1)",
    params = list(101L)
  )
  expect_identical(
    sd_ctx_sql(ctx, "SELECT id FROM dml_param_test ORDER BY id") |> sd_collect(),
    data.frame(id = c(99L, 100L, 101L))
  )
  expect_identical(sd_collect(bound_sql), data.frame(count = 1))
  expect_identical(sd_collect(bound_sql), data.frame(count = 1))
  expect_identical(
    sd_ctx_sql(ctx, "SELECT id FROM dml_param_test ORDER BY id") |> sd_collect(),
    data.frame(id = c(99L, 100L, 101L))
  )

  bound_named <- sd_ctx_sql(
    ctx,
    "INSERT INTO dml_param_test SELECT $id",
    params = list(id = 102L)
  )
  expect_identical(sd_collect(bound_named), data.frame(count = 1))
  expect_identical(sd_collect(bound_named), data.frame(count = 1))
  expect_identical(
    sd_ctx_sql(ctx, "SELECT id FROM dml_param_test ORDER BY id") |> sd_collect(),
    data.frame(id = c(99L, 100L, 101L, 102L))
  )
})
