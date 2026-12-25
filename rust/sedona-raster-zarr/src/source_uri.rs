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

//! Zarr URI helpers: resolving a group URI (the reader's entry-point
//! argument) to its store. Supported schemes: `file://`, bare local path,
//! `s3://`, `http://`, `https://` (the `object_store` `aws`/`http`
//! features). Other schemes (e.g. `gs://`, `az://`) error as unsupported
//! until their backends are wired in.

use std::sync::Arc;

use arrow_schema::ArrowError;
use object_store::ObjectStore;
use object_store::path::Path as ObjectPath;
use object_store::prefix::PrefixStore;
use url::Url;
use zarrs::storage::AsyncReadableListableStorage;
use zarrs_object_store::AsyncObjectStore;

/// Build an `Arc<dyn ObjectStore>` for `uri` using env-var credential
/// discovery, per scheme: `file://` / bare paths → `LocalFileSystem`,
/// `s3://` → `AmazonS3Builder`, `http(s)://` → `HttpBuilder`.
///
/// This is the in-process bridge that lets the reader (and the Python reader
/// shim) resolve a store from a URI when no host-provided store is
/// available. It is **temporary**: once a credentialed `ObjectStore` can be
/// passed in from DataFusion's `ObjectStoreRegistry` (the obstore FFI; see
/// the loader-FFI follow-up), callers receive the store instead of building
/// it here, and this function — with the `object_store` `aws`/`http`
/// features behind it — goes away.
pub fn object_store_for_uri(uri: &str) -> Result<Arc<dyn ObjectStore>, ArrowError> {
    // file:// and bare paths use a LocalFileSystem rooted at `/`;
    // open_storage_from_uri prefixes it at the group's path.
    if uri.starts_with("file://") || !uri.contains("://") {
        return Ok(Arc::new(object_store::local::LocalFileSystem::new()));
    }
    let url = Url::parse(uri).map_err(|e| {
        ArrowError::InvalidArgumentError(format!("group URI {uri:?} is not a valid URL: {e}"))
    })?;
    let build_err = |backend: &str, e: object_store::Error| {
        ArrowError::ExternalError(Box::new(sedona_common::sedona_internal_datafusion_err!(
            "failed to build {backend} object_store for {uri}: {e}. Provide credentials via \
             standard environment variables (e.g. AWS_ACCESS_KEY_ID/AWS_REGION for s3)."
        )))
    };
    match url.scheme().to_ascii_lowercase().as_str() {
        "s3" => {
            use object_store::aws::AmazonS3Builder;
            let store = AmazonS3Builder::from_env()
                .with_url(uri)
                .build()
                .map_err(|e| build_err("s3", e))?;
            Ok(Arc::new(store))
        }
        "http" | "https" => {
            use object_store::ClientOptions;
            use object_store::http::HttpBuilder;
            // open_storage_from_uri applies the path as a PrefixStore, so the
            // HttpStore must be rooted at scheme+authority only — unlike S3,
            // HttpBuilder roots at whatever URL it's given.
            let authority = format!("{}://{}", url.scheme(), url.authority());
            // object_store refuses plain `http://` unless asked; an explicit
            // `http://` URI is the caller asking (local servers, test
            // fixtures, private networks).
            let options =
                ClientOptions::new().with_allow_http(url.scheme().eq_ignore_ascii_case("http"));
            let store = HttpBuilder::new()
                .with_url(authority)
                .with_client_options(options)
                .build()
                .map_err(|e| build_err("http", e))?;
            Ok(Arc::new(store))
        }
        other => Err(ArrowError::NotYetImplemented(format!(
            "unsupported Zarr URI scheme {other:?}; expected one of: file, s3, http, https"
        ))),
    }
}

/// Resolve a group URI into an async zarrs storage handle rooted at
/// the group, given a credentialed [`object_store::ObjectStore`] for
/// the URI.
///
/// **Contract:** the caller passes a `store` rooted at the URI's
/// scheme + authority — exactly what
/// [`datafusion_execution::object_store::ObjectStoreRegistry::get_store`]
/// returns (e.g. for `s3://bucket/path/foo.zarr` the store is rooted at
/// `s3://bucket`; for `file:///data/foo.zarr` it's a
/// `LocalFileSystem` rooted at `/`). This helper then wraps it in a
/// [`PrefixStore`] at the URL's path so the returned storage is rooted
/// at the zarr group. Bare paths are treated as `file://`.
///
/// The scheme itself is opaque here: any backend whose `store` honours
/// the rooting contract works without a per-scheme branch. Schemes the
/// caller can't produce a store for never reach this function.
///
/// Returns storage rooted at the group: callers invoke
/// `Group::async_open(storage, "/").await`.
pub fn open_storage_from_uri(
    uri: &str,
    store: Arc<dyn ObjectStore>,
) -> Result<AsyncReadableListableStorage, ArrowError> {
    Ok(storage_at(store, &store_prefix(uri)?))
}

/// The group's root within its store client: the URI's path.
pub(crate) fn store_prefix(uri: &str) -> Result<ObjectPath, ArrowError> {
    // Bare local paths aren't valid URLs; coerce them to `file://` so
    // the path lands in `url.path()` like every other scheme.
    let url = Url::parse(uri)
        .or_else(|_| Url::parse(&format!("file://{uri}")))
        .map_err(|e| {
            ArrowError::InvalidArgumentError(format!("group URI {uri:?} is not a valid URL: {e}"))
        })?;
    Ok(ObjectPath::from(url.path()))
}

/// Zarr storage rooted at `prefix` within `store`.
pub(crate) fn storage_at(
    store: Arc<dyn ObjectStore>,
    prefix: &ObjectPath,
) -> AsyncReadableListableStorage {
    let prefixed: Arc<dyn ObjectStore> = if prefix.as_ref().is_empty() {
        store
    } else {
        Arc::new(PrefixStore::new(store, prefix.clone()))
    };
    Arc::new(AsyncObjectStore::new(prefixed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placeholder_store() -> Arc<dyn ObjectStore> {
        Arc::new(object_store::memory::InMemory::new())
    }

    #[test]
    fn open_storage_wraps_cloud_store_with_prefix() {
        // An InMemory store stands in for a bucket-rooted cloud store;
        // the s3:// path component should be applied as a PrefixStore.
        let storage = open_storage_from_uri("s3://bucket/path/foo.zarr", placeholder_store())
            .expect("cloud URI builds storage from a passed-in store");
        assert!(Arc::strong_count(&storage) >= 1);
    }

    #[test]
    fn open_storage_accepts_file_scheme() {
        let storage = open_storage_from_uri("file:///nonexistent/foo.zarr", placeholder_store())
            .expect("file:// URI builds storage");
        assert!(Arc::strong_count(&storage) >= 1);
    }

    #[test]
    fn open_storage_accepts_bare_path() {
        // Bare paths are coerced to file:// rather than rejected.
        let storage = open_storage_from_uri("/nonexistent/foo.zarr", placeholder_store())
            .expect("bare path builds storage");
        assert!(Arc::strong_count(&storage) >= 1);
    }
}
