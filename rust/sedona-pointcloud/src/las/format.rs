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

use std::{collections::HashMap, fmt, sync::Arc};

use arrow_schema::{Schema, SchemaRef};
use datafusion_catalog::{Session, memory::DataSourceExec};
use datafusion_common::{
    GetExt, Statistics, config::ExtensionOptions, error::DataFusionError,
    parsers::CompressionTypeVariant,
};
use datafusion_datasource::{
    TableSchema,
    file::FileSource,
    file_compression_type::FileCompressionType,
    file_format::{FileFormat, FileFormatFactory},
    file_scan_config::{FileScanConfig, FileScanConfigBuilder},
};
use datafusion_physical_plan::ExecutionPlan;
use futures::{StreamExt, TryStreamExt};
use object_store::{ObjectMeta, ObjectStore};

use crate::las::{
    metadata::LasMetadataReader, options::LasOptions, reader::LasFileReaderFactory,
    source::LasSource,
};

#[derive(Debug, Clone, Copy)]
pub enum Extension {
    Las,
    Laz,
}

impl Extension {
    pub fn as_str(&self) -> &str {
        match self {
            Extension::Las => "las",
            Extension::Laz => "laz",
        }
    }
}

/// Factory struct used to create [LasFormat]
pub struct LasFormatFactory {
    // inner options for LAS/LAZ
    pub options: Option<LasOptions>,
    extension: Extension,
}

impl LasFormatFactory {
    /// Creates an instance of [LasFormatFactory]
    pub fn new(extension: Extension) -> Self {
        Self {
            options: None,
            extension,
        }
    }

    /// Creates an instance of [LasFormatFactory] with customized default options
    pub fn new_with(options: LasOptions, extension: Extension) -> Self {
        Self {
            options: Some(options),
            extension,
        }
    }
}

impl FileFormatFactory for LasFormatFactory {
    fn create(
        &self,
        state: &dyn Session,
        format_options: &HashMap<String, String>,
    ) -> Result<Arc<dyn FileFormat>, DataFusionError> {
        let mut options = state
            .config_options()
            .extensions
            .get::<LasOptions>()
            .or_else(|| state.table_options().extensions.get::<LasOptions>())
            .cloned()
            .or(self.options.clone())
            .unwrap_or_default();

        for (k, v) in format_options {
            options.set(k, v)?;
        }

        Ok(Arc::new(
            LasFormat::new(self.extension).with_options(options),
        ))
    }

    fn default(&self) -> Arc<dyn FileFormat> {
        Arc::new(LasFormat::new(self.extension))
    }
}

impl GetExt for LasFormatFactory {
    fn get_ext(&self) -> String {
        self.extension.as_str().to_string()
    }
}

impl fmt::Debug for LasFormatFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LasFormatFactory")
            .field("options", &self.options)
            .field("extension", &self.extension)
            .finish()
    }
}

/// The LAS/LAZ `FileFormat` implementation
#[derive(Debug)]
pub struct LasFormat {
    pub options: LasOptions,
    extension: Extension,
}

impl LasFormat {
    pub fn new(extension: Extension) -> Self {
        Self {
            options: Default::default(),
            extension,
        }
    }

    pub fn with_options(mut self, options: LasOptions) -> Self {
        self.options = options;
        self
    }
}

#[async_trait::async_trait]
impl FileFormat for LasFormat {
    fn get_ext(&self) -> String {
        LasFormatFactory::new(self.extension).get_ext()
    }

    fn get_ext_with_compression(
        &self,
        file_compression_type: &FileCompressionType,
    ) -> Result<String, DataFusionError> {
        let ext = self.get_ext();
        match file_compression_type.get_variant() {
            CompressionTypeVariant::UNCOMPRESSED => Ok(ext),
            _ => Err(DataFusionError::External(
                "Laz FileFormat does not support compression.".into(),
            )),
        }
    }

    fn compression_type(&self) -> Option<FileCompressionType> {
        Some(FileCompressionType::UNCOMPRESSED)
    }

    async fn infer_schema(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        objects: &[ObjectMeta],
    ) -> Result<SchemaRef, DataFusionError> {
        let file_metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();

        let mut schemas: Vec<_> = futures::stream::iter(objects)
            .map(|object_meta| async {
                let loc_path = object_meta.location.clone();

                let schema = LasMetadataReader::new(store, object_meta)
                    .with_file_metadata_cache(Some(Arc::clone(&file_metadata_cache)))
                    .with_options(self.options.clone())
                    .fetch_schema()
                    .await?;

                Ok::<_, DataFusionError>((loc_path, schema))
            })
            .boxed() // Workaround https://github.com/rust-lang/rust/issues/64552
            // fetch schemas concurrently, if requested (note that this is not parallel)
            .buffered(
                state
                    .config_options()
                    .execution
                    .meta_fetch_concurrency
                    .get(),
            )
            .try_collect()
            .await?;

        schemas.sort_by(|(location1, _), (location2, _)| location1.cmp(location2));

        let schemas = schemas
            .into_iter()
            .map(|(_, schema)| schema)
            .collect::<Vec<_>>();

        let schema = Schema::try_merge(schemas)?;

        Ok(Arc::new(schema))
    }

    async fn infer_stats(
        &self,
        state: &dyn Session,
        store: &Arc<dyn ObjectStore>,
        table_schema: SchemaRef,
        object: &ObjectMeta,
    ) -> Result<Statistics, DataFusionError> {
        let file_metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        LasMetadataReader::new(store, object)
            .with_options(self.options.clone())
            .with_file_metadata_cache(Some(Arc::clone(&file_metadata_cache)))
            .fetch_statistics(&table_schema)
            .await
    }

    async fn create_physical_plan(
        &self,
        state: &dyn Session,
        conf: FileScanConfig,
    ) -> Result<Arc<dyn ExecutionPlan>, DataFusionError> {
        let mut source = conf
            .file_source()
            .downcast_ref::<LasSource>()
            .cloned()
            .ok_or_else(|| DataFusionError::External("Expected LasSource".into()))?;
        source = source.with_options(self.options.clone());

        let metadata_cache = state.runtime_env().cache_manager.get_file_metadata_cache();
        let store = state
            .runtime_env()
            .object_store(conf.object_store_url.clone())?;
        let reader_factory = Arc::new(LasFileReaderFactory::new(store, Some(metadata_cache)));
        let source = source.with_reader_factory(reader_factory);

        let conf = FileScanConfigBuilder::from(conf)
            .with_source(Arc::new(source))
            .build();

        Ok(DataSourceExec::from_data_source(conf))
    }

    fn file_source(&self, table_schema: TableSchema) -> Arc<dyn FileSource> {
        Arc::new(LasSource::new(self.extension, table_schema).with_options(self.options.clone()))
    }
}

#[cfg(test)]
mod test {
    use std::{collections::HashMap, fs::File, sync::Arc};

    use arrow_array::{
        RecordBatch,
        cast::AsArray,
        types::{Float64Type, UInt8Type, UInt16Type},
    };
    use arrow_schema::DataType;
    use datafusion::{execution::SessionStateBuilder, prelude::SessionContext};
    use datafusion_common::arrow::compute::concat_batches;
    use datafusion_datasource::file_format::FileFormatFactory;
    use las::{
        Builder, Point, Transform, Vector, Writer,
        point::{Classification, Format},
    };

    use crate::las::format::{Extension, LasFormat, LasFormatFactory};

    fn setup_context() -> SessionContext {
        let mut state = SessionStateBuilder::new().build();

        let file_format = Arc::new(LasFormatFactory::new(Extension::Las));
        state.register_file_format(file_format, true).unwrap();

        let file_format = Arc::new(LasFormatFactory::new(Extension::Laz));
        state.register_file_format(file_format, true).unwrap();

        SessionContext::new_with_state(state).enable_url_table()
    }

    async fn collect_batch(ctx: &SessionContext, sql: &str) -> RecordBatch {
        let df = ctx.sql(sql).await.unwrap();
        let schema = Arc::clone(df.schema().inner());
        let batches = df.collect().await.unwrap();
        concat_batches(&schema, &batches).unwrap()
    }

    #[tokio::test]
    async fn format_factory() {
        let ctx = SessionContext::new();
        let format_factory = Arc::new(LasFormatFactory::new(Extension::Las));
        let dyn_format = format_factory
            .create(&ctx.state(), &HashMap::new())
            .unwrap();
        assert!(dyn_format.downcast_ref::<LasFormat>().is_some());

        let ctx = SessionContext::new();
        let format_factory = Arc::new(LasFormatFactory::new(Extension::Laz));
        let dyn_format = format_factory
            .create(&ctx.state(), &HashMap::new())
            .unwrap();
        assert!(dyn_format.downcast_ref::<LasFormat>().is_some());
    }

    #[tokio::test]
    async fn projection() {
        let ctx = setup_context();

        // Expected values come from `tests/data/generate.py`, which writes a single
        // format-6 point with x = y = z = 0.5 and zero-initialized standard attributes
        // (including classification = 0 and gps_time = 0.0).
        for path in ["tests/data/extra.las", "tests/data/extra.laz"] {
            let batch = collect_batch(
                &ctx,
                &format!("SELECT classification, x, y, z FROM '{path}'"),
            )
            .await;

            assert_eq!(batch.num_rows(), 1);
            assert_eq!(batch.num_columns(), 4);
            assert_eq!(batch.schema().field(0).name(), "classification");
            assert_eq!(batch.schema().field(0).data_type(), &DataType::UInt8);
            assert_eq!(batch.column(0).as_primitive::<UInt8Type>().value(0), 0);
            assert_eq!(batch.column(1).as_primitive::<Float64Type>().value(0), 0.5);
            assert_eq!(batch.column(2).as_primitive::<Float64Type>().value(0), 0.5);
            assert_eq!(batch.column(3).as_primitive::<Float64Type>().value(0), 0.5);

            // Regression check for issue 824: `gps_time` (file index 17) shares the
            // Float64 type with `x` (file index 0) but differs in value (0.0 vs 0.5),
            // so skipping file-level projection returns the right schema with x's value.
            let batch = collect_batch(&ctx, &format!("SELECT gps_time FROM '{path}'")).await;

            assert_eq!(batch.num_rows(), 1);
            assert_eq!(batch.num_columns(), 1);
            assert_eq!(batch.schema().field(0).name(), "gps_time");
            assert_eq!(batch.schema().field(0).data_type(), &DataType::Float64);
            assert_eq!(batch.column(0).as_primitive::<Float64Type>().value(0), 0.0);
        }
    }

    #[tokio::test]
    async fn projection_distinct_column_values() {
        // Regression test for issue 824: write a single point with distinct values
        // across columns of the same Arrow type (UInt8, UInt16, Float64) in both
        // `.las` and `.laz` so returning the right schema from the wrong file column
        // (e.g., `return_number` instead of `classification`) fails value assertions.
        let tmpdir = tempfile::tempdir().unwrap();
        let point = Point {
            x: 1.5,
            y: 2.5,
            z: 3.5,
            intensity: 100,
            return_number: 1,
            number_of_returns: 2,
            scanner_channel: 3,
            classification: Classification::HighVegetation, // 5
            user_data: 7,
            point_source_id: 200,
            gps_time: Some(42.5),
            ..Default::default()
        };

        let ctx = setup_context();

        for (ext, is_compressed) in [("las", false), ("laz", true)] {
            let tmp_path = tmpdir.path().join(format!("distinct.{ext}"));
            let tmp_file = File::create(&tmp_path).unwrap();

            let mut builder = Builder::from((1, 4));
            builder.point_format = Format::new(6).unwrap();
            builder.point_format.is_compressed = is_compressed;
            builder.transforms = Vector {
                x: Transform {
                    scale: 0.5,
                    offset: 0.0,
                },
                y: Transform {
                    scale: 0.5,
                    offset: 0.0,
                },
                z: Transform {
                    scale: 0.5,
                    offset: 0.0,
                },
            };
            let header = builder.into_header().unwrap();
            let mut writer = Writer::new(tmp_file, header).unwrap();
            writer.write_point(point.clone()).unwrap();
            writer.close().unwrap();

            let path = tmp_path.to_str().unwrap();

            // `classification` (file index 13) lands at projected index 4, where the
            // unprojected schema has `return_number` (also UInt8, value 1 vs 5).
            let batch = collect_batch(
                &ctx,
                &format!("SELECT x, y, z, intensity, classification FROM '{path}'"),
            )
            .await;

            assert_eq!(batch.num_rows(), 1);
            assert_eq!(batch.num_columns(), 5);
            assert_eq!(batch.column(0).as_primitive::<Float64Type>().value(0), 1.5);
            assert_eq!(batch.column(1).as_primitive::<Float64Type>().value(0), 2.5);
            assert_eq!(batch.column(2).as_primitive::<Float64Type>().value(0), 3.5);
            assert_eq!(batch.column(3).as_primitive::<UInt16Type>().value(0), 100);
            assert_eq!(batch.column(4).as_primitive::<UInt8Type>().value(0), 5);

            // Reordered non-contiguous projection across UInt8, UInt16, and Float64 columns.
            let batch = collect_batch(
                &ctx,
                &format!(
                    "SELECT user_data, classification, point_source_id, gps_time, z, x FROM '{path}'"
                ),
            )
            .await;

            assert_eq!(batch.num_rows(), 1);
            assert_eq!(batch.num_columns(), 6);
            assert_eq!(batch.column(0).as_primitive::<UInt8Type>().value(0), 7);
            assert_eq!(batch.column(1).as_primitive::<UInt8Type>().value(0), 5);
            assert_eq!(batch.column(2).as_primitive::<UInt16Type>().value(0), 200);
            assert_eq!(batch.column(3).as_primitive::<Float64Type>().value(0), 42.5);
            assert_eq!(batch.column(4).as_primitive::<Float64Type>().value(0), 3.5);
            assert_eq!(batch.column(5).as_primitive::<Float64Type>().value(0), 1.5);
        }
    }

    #[tokio::test]
    async fn multiple_files() {
        let tmpdir = tempfile::tempdir().unwrap();

        for i in 0..4 {
            let tmp_path = tmpdir.path().join(format!("tmp{i}.laz"));
            let tmp_file = File::create(&tmp_path).unwrap();

            // create laz file with one point
            let mut builder = Builder::from((1, 4));
            builder.point_format = Format::new(0).unwrap();
            builder.point_format.is_compressed = true;
            let header = builder.into_header().unwrap();
            let mut writer = Writer::new(tmp_file, header).unwrap();
            writer.write_point(Default::default()).unwrap();
            writer.close().unwrap();
        }

        let ctx = setup_context();
        let table = tmpdir.path().to_str().unwrap();
        let df = ctx.sql(&format!("SELECT * FROM '{table}'",)).await.unwrap();

        assert_eq!(df.count().await.unwrap(), 4);
    }

    #[tokio::test]
    async fn file_that_does_not_exist() {
        let ctx = setup_context();
        let err = ctx
            .sql("SELECT * FROM 'nonexisting.laz'")
            .await
            .unwrap_err();
        assert_eq!(
            err.message(),
            "Error during planning: table 'datafusion.public.nonexisting.laz' not found"
        );
    }
}
