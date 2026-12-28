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
use std::sync::{Arc, Weak};

use crate::{object_storage::ensure_object_store_registered, raster_table::with_raster_columns};

use datafusion::catalog::{CatalogProvider, CatalogProviderList, SchemaProvider};

use async_trait::async_trait;
use datafusion::common::{plan_datafusion_err, TableReference};
use datafusion::datasource::TableProvider;
use datafusion::error::Result;
use datafusion::execution::context::SessionState;
use parking_lot::RwLock;
use sedona_catalog::{CatalogObjectType, SedonaCatalogList};

/// Owns the catalog composition for a Sedona session.
///
/// Foreign Sedona catalogs are searched newest-first and take precedence over
/// DataFusion's built-in catalogs during Sedona SQL planning. Foreign catalogs
/// are never exposed through the synchronous DataFusion API. Registration continues
/// to target the built-in list. When enabled, built-in schemas are wrapped to
/// register object stores dynamically for file locations.
#[derive(Debug)]
pub struct SedonaCatalogRegistry {
    /// Registered foreign catalog lists, oldest first. Registration replaces the
    /// slice so readers can take a snapshot without copying it.
    foreign: RwLock<Arc<[Arc<dyn SedonaCatalogList>]>>,
    fallback: Arc<dyn CatalogProviderList>,
    state: Weak<RwLock<SessionState>>,
    dynamic_object_store: bool,
}

impl SedonaCatalogRegistry {
    /// Create a registry that layers foreign catalogs over `fallback`.
    pub fn new(
        fallback: Arc<dyn CatalogProviderList>,
        state: Weak<RwLock<SessionState>>,
        dynamic_object_store: bool,
    ) -> Self {
        Self {
            foreign: RwLock::new(Vec::new().into()),
            fallback,
            state,
            dynamic_object_store,
        }
    }

    /// Add a foreign catalog list. Later registrations take precedence.
    pub fn register_foreign(&self, catalogs: Arc<dyn SedonaCatalogList>) {
        let mut foreign = self.foreign.write();
        *foreign = foreign.iter().cloned().chain([catalogs]).collect();
    }

    /// Look up a table using the same catalog precedence as Sedona SQL.
    ///
    /// Bare and partially qualified references are resolved against the
    /// session's default catalog and schema. Foreign catalogs are searched
    /// newest-first before falling back to DataFusion's built-in catalogs.
    pub async fn table(
        &self,
        table_ref: impl Into<TableReference>,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        let state = self
            .state
            .upgrade()
            .ok_or_else(|| plan_datafusion_err!("session state is no longer available"))?
            .read()
            .clone();
        let defaults = &state.config_options().catalog;
        let resolved = table_ref
            .into()
            .resolve(&defaults.default_catalog, &defaults.default_schema);
        if let Some(catalog) = self.foreign_catalog(&resolved.catalog).await? {
            return catalog
                .table(&[&resolved.catalog, &resolved.schema, &resolved.table])
                .await?
                .map(with_raster_columns)
                .transpose();
        }

        if let Ok(schema) = state.schema_for_ref(resolved.clone()) {
            schema.table(&resolved.table).await
        } else {
            Ok(None)
        }
    }

    /// Resolve catalog ownership asynchronously, newest registration first.
    pub async fn foreign_catalog(&self, name: &str) -> Result<Option<Arc<dyn SedonaCatalogList>>> {
        let foreign = self.foreign_lists();
        for catalogs in foreign.iter().rev() {
            if catalogs
                .list_identifiers(&[name], Some(0))
                .await?
                .iter()
                .any(|object| {
                    object.identifier == [name] && object.object_type == CatalogObjectType::Catalog
                })
            {
                return Ok(Some(catalogs.clone()));
            }
        }
        Ok(None)
    }

    /// The most recently registered foreign catalog list.
    pub fn latest_foreign(&self) -> Option<Arc<dyn SedonaCatalogList>> {
        self.foreign.read().last().cloned()
    }

    /// The registered foreign catalog lists in registration order, oldest
    /// first. Later registrations take precedence, so callers that pick an
    /// owner iterate this slice in reverse.
    pub fn foreign_lists(&self) -> Arc<[Arc<dyn SedonaCatalogList>]> {
        self.foreign.read().clone()
    }
}

impl CatalogProviderList for SedonaCatalogRegistry {
    fn register_catalog(
        &self,
        name: String,
        catalog: Arc<dyn CatalogProvider>,
    ) -> Option<Arc<dyn CatalogProvider>> {
        self.fallback.register_catalog(name, catalog)
    }

    fn catalog_names(&self) -> Vec<String> {
        self.fallback.catalog_names()
    }

    fn catalog(&self, name: &str) -> Option<Arc<dyn CatalogProvider>> {
        let catalog = self.fallback.catalog(name)?;
        // The session state is what object stores are registered with.
        let state = self.dynamic_object_store.then(|| self.state.clone());
        Some(Arc::new(SedonaCatalogProvider::new(catalog, state)))
    }
}

/// Wraps another catalog provider
#[derive(Debug)]
struct SedonaCatalogProvider {
    inner: Arc<dyn CatalogProvider>,
    state: Option<Weak<RwLock<SessionState>>>,
}

impl SedonaCatalogProvider {
    pub fn new(inner: Arc<dyn CatalogProvider>, state: Option<Weak<RwLock<SessionState>>>) -> Self {
        Self { inner, state }
    }
}

impl CatalogProvider for SedonaCatalogProvider {
    fn schema_names(&self) -> Vec<String> {
        self.inner.schema_names()
    }

    fn schema(&self, name: &str) -> Option<Arc<dyn SchemaProvider>> {
        let state = self.state.clone();
        self.inner
            .schema(name)
            .map(|schema| Arc::new(SedonaSchemaProvider::new(schema, state)) as _)
    }

    fn register_schema(
        &self,
        name: &str,
        schema: Arc<dyn SchemaProvider>,
    ) -> Result<Option<Arc<dyn SchemaProvider>>> {
        self.inner.register_schema(name, schema)
    }

    fn deregister_schema(
        &self,
        name: &str,
        cascade: bool,
    ) -> Result<Option<Arc<dyn SchemaProvider>>> {
        self.inner.deregister_schema(name, cascade)
    }
}

/// Wraps another schema provider. [SedonaSchemaProvider] is responsible for registering the required
/// object stores for the file locations, when it has a session state to register them with, and for
/// turning stored raster structs into raster columns.
#[derive(Debug)]
struct SedonaSchemaProvider {
    inner: Arc<dyn SchemaProvider>,
    state: Option<Weak<RwLock<SessionState>>>,
}

impl SedonaSchemaProvider {
    pub fn new(inner: Arc<dyn SchemaProvider>, state: Option<Weak<RwLock<SessionState>>>) -> Self {
        Self { inner, state }
    }
}

#[async_trait]
impl SchemaProvider for SedonaSchemaProvider {
    fn table_names(&self) -> Vec<String> {
        self.inner.table_names()
    }

    fn register_table(
        &self,
        name: String,
        table: Arc<dyn TableProvider>,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        self.inner.register_table(name, table)
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let inner_table = self.inner.table(name).await;
        let Some(state) = &self.state else {
            return inner_table?.map(with_raster_columns).transpose();
        };
        if let Ok(Some(inner_table)) = inner_table {
            return with_raster_columns(inner_table).map(Some);
        }

        // if the inner schema provider didn't have a table by
        // that name, try to treat it as a listing table
        let mut state = state
            .upgrade()
            .ok_or_else(|| plan_datafusion_err!("locking error"))?
            .read()
            .clone();

        ensure_object_store_registered(&mut state, name).await?;
        self.inner
            .table(name)
            .await?
            .map(with_raster_columns)
            .transpose()
    }

    fn deregister_table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        self.inner.deregister_table(name)
    }

    fn table_exist(&self, name: &str) -> bool {
        self.inner.table_exist(name)
    }
}

#[cfg(test)]
mod tests {

    use crate::context::SedonaContext;

    use super::*;

    use datafusion::{catalog::SchemaProvider, datasource::listing::ListingTableUrl};
    fn setup_context() -> (SedonaContext, Arc<dyn SchemaProvider>) {
        let ctx = SedonaContext::new();
        ctx.ctx
            .register_catalog_list(Arc::new(SedonaCatalogRegistry::new(
                ctx.ctx.state().catalog_list().clone(),
                ctx.ctx.state_weak_ref(),
                true,
            )));

        let provider = &SedonaCatalogRegistry::new(
            ctx.ctx.state().catalog_list().clone(),
            ctx.ctx.state_weak_ref(),
            true,
        ) as &dyn CatalogProviderList;
        let catalog = provider
            .catalog(provider.catalog_names().first().unwrap())
            .unwrap();
        let schema = catalog
            .schema(catalog.schema_names().first().unwrap())
            .unwrap();
        (ctx, schema)
    }

    #[tokio::test]
    async fn query_http_location_test() -> Result<()> {
        // This is a unit test so not expecting a connection or a file to be
        // available
        let domain = "example.com";
        let location = format!("http://{domain}/file.parquet");

        let (ctx, schema) = setup_context();

        // That's a non registered table so expecting None here
        let table = schema.table(&location).await?;
        assert!(table.is_none());

        // It should still create an object store for the location in the SessionState
        let store = ctx
            .ctx
            .runtime_env()
            .object_store(ListingTableUrl::parse(location)?)?;

        assert_eq!(format!("{store}"), "HttpStore");

        // The store must be configured for this domain
        let expected_domain = format!("Domain(\"{domain}\")");
        assert!(format!("{store:?}").contains(&expected_domain));

        Ok(())
    }

    #[tokio::test]
    async fn query_s3_location_test() -> Result<()> {
        let bucket = "examples3bucket";
        let location = format!("s3://{bucket}/file.parquet");

        let (ctx, schema) = setup_context();

        let table = schema.table(&location).await?;
        assert!(table.is_none());

        let store = ctx
            .ctx
            .runtime_env()
            .object_store(ListingTableUrl::parse(location)?)?;
        assert_eq!(format!("{store}"), format!("AmazonS3({bucket})"));

        // The store must be configured for this domain
        let expected_bucket = format!("bucket: \"{bucket}\"");
        assert!(format!("{store:?}").contains(&expected_bucket));

        Ok(())
    }

    #[tokio::test]
    async fn query_gs_location_test() -> Result<()> {
        let bucket = "examplegsbucket";
        let location = format!("gs://{bucket}/file.parquet");

        let (ctx, schema) = setup_context();

        let table = schema.table(&location).await?;
        assert!(table.is_none());

        let store = ctx
            .ctx
            .runtime_env()
            .object_store(ListingTableUrl::parse(location)?)?;
        assert_eq!(format!("{store}"), format!("GoogleCloudStorage({bucket})"));

        // The store must be configured for this domain
        let expected_bucket = format!("bucket_name_encoded: \"{bucket}\"");
        assert!(format!("{store:?}").contains(&expected_bucket));

        Ok(())
    }

    #[tokio::test]
    async fn query_invalid_location_test() {
        let location = "ts://file.parquet";
        let (_ctx, schema) = setup_context();

        assert!(schema.table(location).await.is_err());
    }
}
