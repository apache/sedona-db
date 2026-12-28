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

//! Object stores made the first time something reads from them.
//!
//! Reading a table by URL registers the URL's object store in the session.
//! The chunks of a raster are different: their URLs are values in a column,
//! known only once the query runs, and may be on hosts no table is on.

use std::collections::HashMap;
use std::fmt::{self, Display};
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::common::{config::TableOptions, exec_err};
use datafusion::error::{DataFusionError, Result};
use datafusion_execution::object_store::ObjectStoreRegistry;
use futures::stream::{self, BoxStream, StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use parking_lot::Mutex;
use tokio::sync::OnceCell;
use url::{Position, Url};

use crate::object_storage::{build_object_store, is_remote_scheme, object_store_table_options};

/// The object stores of `inner`, plus one for any other bucket or host that
/// is asked for, configured from the environment as if a table there were
/// read without options.
///
/// Those are kept here, not registered in `inner`: a store registered later,
/// for example by reading a table with explicit credentials, takes their
/// place.
#[derive(Debug)]
pub(crate) struct LazyObjectStoreRegistry {
    inner: Arc<dyn ObjectStoreRegistry>,
    /// By the part of the URL that names the bucket or host.
    lazy: Mutex<HashMap<String, Arc<LazyObjectStore>>>,
}

impl LazyObjectStoreRegistry {
    pub(crate) fn new(inner: Arc<dyn ObjectStoreRegistry>) -> Self {
        Self {
            inner,
            lazy: Mutex::default(),
        }
    }
}

impl ObjectStoreRegistry for LazyObjectStoreRegistry {
    fn register_store(
        &self,
        url: &Url,
        store: Arc<dyn ObjectStore>,
    ) -> Option<Arc<dyn ObjectStore>> {
        self.inner.register_store(url, store)
    }

    fn deregister_store(&self, url: &Url) -> Result<Arc<dyn ObjectStore>> {
        self.inner.deregister_store(url)
    }

    fn get_store(&self, url: &Url) -> Result<Arc<dyn ObjectStore>> {
        let registered = self.inner.get_store(url);
        if registered.is_ok() || !is_remote_scheme(url.scheme()) {
            return registered;
        }
        // Not the user name or password: no store is configured from them, and
        // a store's name may be printed.
        let root = format!(
            "{}://{}",
            url.scheme(),
            &url[Position::BeforeHost..Position::AfterPort]
        );
        let mut lazy = self.lazy.lock();
        if let Some(store) = lazy.get(&root) {
            return Ok(Arc::clone(store) as _);
        }
        let store = Arc::new(LazyObjectStore {
            url: Url::parse(&root).map_err(|e| DataFusionError::External(Box::new(e)))?,
            store: Arc::default(),
        });
        lazy.insert(root, Arc::clone(&store));
        Ok(store)
    }
}

/// The object store of a bucket or host, made by its first request because
/// finding credentials is async and [`ObjectStoreRegistry::get_store`] is
/// not. When making it fails, the next request tries again.
#[derive(Debug, Clone)]
struct LazyObjectStore {
    url: Url,
    store: Arc<OnceCell<Arc<dyn ObjectStore>>>,
}

impl LazyObjectStore {
    async fn store(&self) -> object_store::Result<&Arc<dyn ObjectStore>> {
        self.store
            .get_or_try_init(|| async {
                let scheme = self.url.scheme();
                let options = object_store_table_options(TableOptions::default(), scheme, None)?;
                match build_object_store(scheme, &self.url, &options).await? {
                    Some(store) => Ok(store),
                    None => exec_err!("Unsupported object store scheme: {scheme}"),
                }
            })
            .await
            .map_err(|e| object_store::Error::Generic {
                store: "LazyObjectStore",
                source: Box::new(e),
            })
    }

    /// The stream that `start` makes of the store.
    fn stream<T: Send + 'static>(
        &self,
        start: impl FnOnce(&dyn ObjectStore) -> BoxStream<'static, object_store::Result<T>>
            + Send
            + 'static,
    ) -> BoxStream<'static, object_store::Result<T>> {
        let this = self.clone();
        stream::once(async move { this.store().await.map(|store| start(store.as_ref())) })
            .try_flatten()
            .boxed()
    }
}

impl Display for LazyObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LazyObjectStore({})", &self.url[..Position::BeforePath])
    }
}

#[async_trait]
impl ObjectStore for LazyObjectStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.store().await?.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.store().await?.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.store().await?.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.stream(move |store| store.delete_stream(locations))
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let prefix = prefix.cloned();
        self.stream(move |store| store.list(prefix.as_ref()))
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.store().await?.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.store().await?.copy_opts(from, to, options).await
    }
}

#[cfg(all(test, feature = "http"))]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use datafusion_execution::object_store::DefaultObjectStoreRegistry;
    use object_store::memory::InMemory;
    use object_store::ObjectStoreExt;
    use sedona_raster::chunk::BandChunk;
    use sedona_raster::raster_loader::RasterLoaderConfig;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;
    use crate::context::SedonaContext;

    /// A web server on which every object is "chunk". Returns the URL of one
    /// and the number of requests answered.
    async fn serve() -> (String, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/dir/tile", listener.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&requests);
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let mut request = Vec::new();
                while !request.ends_with(b"\r\n\r\n") {
                    request.push(stream.read_u8().await.unwrap());
                }
                counter.fetch_add(1, Ordering::SeqCst);
                stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\
                          Last-Modified: Thu, 01 Jan 2026 00:00:00 GMT\r\n\
                          Connection: close\r\n\r\nchunk",
                    )
                    .await
                    .unwrap();
            }
        });
        (url, requests)
    }

    /// Fetch a chunk as loading a raster does.
    async fn fetch(ctx: &SedonaContext, uri: &str) -> std::result::Result<Vec<u8>, String> {
        let state = ctx.ctx.state();
        let extensions = &state.config().options().extensions;
        let io = extensions.get::<RasterLoaderConfig>().unwrap().chunk_io();
        io.unwrap()
            .fetch(&BandChunk::whole_object(uri))
            .await
            .map(|chunk| chunk.to_vec())
            .map_err(|e| e.to_string())
    }

    #[tokio::test]
    async fn chunks_on_a_new_host_are_fetched() {
        let (url, requests) = serve().await;
        let ctx = SedonaContext::new_local_interactive().await.unwrap();
        assert_eq!(fetch(&ctx, &url).await.unwrap(), b"chunk");
        assert_eq!(requests.load(Ordering::SeqCst), 1);

        // A context that does not find stores for tables does not for chunks.
        let err = fetch(&SedonaContext::new(), &url).await.unwrap_err();
        assert!(err.contains("No suitable object store found"), "{err}");
        assert_eq!(requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_registered_store_is_used_even_when_registered_later() {
        let (url, requests) = serve().await;
        let ctx = SedonaContext::new_local_interactive().await.unwrap();
        assert_eq!(fetch(&ctx, &url).await.unwrap(), b"chunk");

        let store = InMemory::new();
        store
            .put(&Path::from("dir/tile"), "registered".into())
            .await
            .unwrap();
        ctx.ctx
            .register_object_store(&Url::parse(&url).unwrap(), Arc::new(store));
        assert_eq!(fetch(&ctx, &url).await.unwrap(), b"registered");
        assert_eq!(requests.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn one_store_per_host() {
        let registry = LazyObjectStoreRegistry::new(Arc::new(DefaultObjectStoreRegistry::new()));
        let get = |url: &str| registry.get_store(&Url::parse(url).unwrap());
        let first = get("https://example.com/a").unwrap();
        assert!(Arc::ptr_eq(
            &first,
            &get("https://example.com/b/c").unwrap()
        ));
        for other in ["https://example.com:8443/a", "https://example.org/a"] {
            assert!(!Arc::ptr_eq(&first, &get(other).unwrap()), "{other}");
        }
        let secret = get("https://user:secret@example.net/a").unwrap();
        assert!(!format!("{secret} {secret:?}").contains("secret"));
        assert!(get("file:///a").is_ok());
        let err = get("unknown://a/b").unwrap_err().to_string();
        assert!(err.contains("No suitable object store found"), "{err}");
    }
}
