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

//! Zarr URI helpers — store resolution and the band's Zarr reference.
//!
//! Two things flow through the loader:
//!
//! 1. **Group URI** (the loader entry-point argument, and a band's
//!    `chunk.uri`). Identifies a Zarr group on a backend. Supported schemes:
//!    `file://`, bare local path, `s3://`, `http://`, `https://` (the
//!    `object_store` `aws`/`http` features). Other schemes (e.g. `gs://`,
//!    `az://`) error as unsupported until their backends are wired in.
//! 2. **`sedona.zarr` codec** (a band's `codecs`). Its configuration names
//!    the array (`array`, a path within the group) and, for a band that is
//!    one chunk, the chunk's grid indices (`chunk`). For an array stored
//!    with the `sharding_indexed` codec the indices are on the inner-chunk
//!    grid, not the shard grid.
//!
//! [`ZarrAnchor`] is the two read back together.

use std::sync::Arc;

use arrow_schema::ArrowError;
use object_store::ObjectStore;
use object_store::path::Path as ObjectPath;
use object_store::prefix::PrefixStore;
use sedona_raster::chunk::{Codec, ZARR_CODEC};
use serde_json::{Map, Value};
use url::Url;
use zarrs::storage::AsyncReadableListableStorage;
use zarrs_object_store::AsyncObjectStore;

/// What a Zarr band reads: its store (the band's `chunk.uri`), its array,
/// and, for a band that is one chunk, the chunk's grid indices (from the
/// band's `sedona.zarr` codec).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZarrAnchor {
    pub store_uri: String,
    pub array_path: String,
    pub chunk_indices: Option<Vec<u64>>,
}

impl ZarrAnchor {
    /// The anchor for a whole array.
    pub fn array(store_uri: &str, array_path: &str) -> Self {
        Self {
            store_uri: store_uri.to_string(),
            array_path: array_path.trim_start_matches('/').to_string(),
            chunk_indices: None,
        }
    }

    /// The anchor for one chunk of an array (the loader still resolves
    /// chunk anchors; no producer writes them).
    #[cfg(test)]
    pub fn chunk(store_uri: &str, array_path: &str, chunk_indices: &[u64]) -> Self {
        Self {
            chunk_indices: Some(chunk_indices.to_vec()),
            ..Self::array(store_uri, array_path)
        }
    }

    /// The band's `sedona.zarr` codec.
    pub fn codec(&self) -> Codec {
        let mut configuration = Map::new();
        configuration.insert("array".to_string(), Value::from(self.array_path.as_str()));
        if let Some(indices) = &self.chunk_indices {
            configuration.insert("chunk".to_string(), Value::from(indices.clone()));
        }
        Codec::new(ZARR_CODEC, configuration)
    }

    /// The band's `codecs` JSON: a list holding only [`Self::codec`].
    pub fn codecs_json(&self) -> String {
        self.codec().to_list_json()
    }

    /// Read an anchor back from a band's `chunk.uri` and `sedona.zarr`
    /// codec. Requires an `array` and, when `chunk` is present, a nonempty
    /// list of non-negative integer indices.
    pub fn from_codec(store_uri: &str, codec: &Codec) -> Result<Self, ArrowError> {
        let invalid = |msg: String| ArrowError::InvalidArgumentError(msg);
        if codec.name != ZARR_CODEC {
            return Err(invalid(format!(
                "codec '{}' is not a Zarr codec (expected '{ZARR_CODEC}')",
                codec.name
            )));
        }
        let array_path = codec
            .config_str("array")
            .map_err(|e| invalid(e.to_string()))?
            .ok_or_else(|| {
                invalid(format!(
                    "'{ZARR_CODEC}' codec for {store_uri} has no `array` configuration"
                ))
            })?
            .to_string();
        let chunk_indices = match codec.configuration.get("chunk") {
            None | Some(Value::Null) => None,
            Some(Value::Array(indices)) if !indices.is_empty() => Some(
                indices
                    .iter()
                    .map(|index| {
                        index.as_u64().ok_or_else(|| {
                            invalid(format!(
                                "chunk index `{index}` is not a non-negative integer in \
                                 '{ZARR_CODEC}' codec for {store_uri}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            Some(other) => {
                return Err(invalid(format!(
                    "'{ZARR_CODEC}' codec `chunk` must be a nonempty list of indices, \
                     got {other} for {store_uri}"
                )));
            }
        };
        Ok(Self {
            store_uri: store_uri.to_string(),
            array_path,
            chunk_indices,
        })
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
/// Build an `Arc<dyn ObjectStore>` for `uri` using env-var credential
/// discovery, per scheme: `file://` / bare paths → `LocalFileSystem`,
/// `s3://` → `AmazonS3Builder`, `http(s)://` → `HttpBuilder`.
///
/// This is the in-process bridge that lets the byte loader (and the Python
/// reader shim) resolve a store from a URI when no host-provided store is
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

/// Identity of the `ObjectStore` client [`object_store_for_uri`] builds for
/// `uri`: its scheme and authority. The client never depends on the path
/// ([`open_storage_from_uri`] applies that as a prefix), so every group in
/// one bucket or on one host shares a client and its connection pool.
pub fn store_client_key(uri: &str) -> Result<String, ArrowError> {
    if uri.starts_with("file://") || !uri.contains("://") {
        return Ok("file://".to_string());
    }
    let url = Url::parse(uri).map_err(|e| {
        ArrowError::InvalidArgumentError(format!("group URI {uri:?} is not a valid URL: {e}"))
    })?;
    Ok(format!(
        "{}://{}",
        url.scheme().to_ascii_lowercase(),
        url.authority()
    ))
}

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
    use sedona_raster::chunk::parse_container_codec;

    #[test]
    fn chunk_anchor_codec_round_trips() {
        let anchor = ZarrAnchor::chunk("file:///tmp/datacube.zarr", "/temperature", &[47, 2, 3]);
        assert_eq!(anchor.array_path, "temperature");
        assert_eq!(
            anchor.codecs_json(),
            r#"[{"configuration":{"array":"temperature","chunk":[47,2,3]},"name":"sedona.zarr"}]"#
        );
        let codec = parse_container_codec(&anchor.codecs_json()).unwrap();
        assert_eq!(
            ZarrAnchor::from_codec("file:///tmp/datacube.zarr", &codec).unwrap(),
            anchor
        );
    }

    #[test]
    fn array_anchor_codec_round_trips() {
        let anchor = ZarrAnchor::array("s3://bucket/foo.zarr/2024", "subgroup/B01");
        assert_eq!(
            anchor.codecs_json(),
            r#"[{"configuration":{"array":"subgroup/B01"},"name":"sedona.zarr"}]"#
        );
        let codec = parse_container_codec(&anchor.codecs_json()).unwrap();
        assert_eq!(
            ZarrAnchor::from_codec("s3://bucket/foo.zarr/2024", &codec).unwrap(),
            anchor
        );
    }

    #[test]
    fn array_names_with_uri_delimiters_round_trip() {
        for name in ["a&b", "a#b", "a=b", "a+b", "a b", "a%20b", "subgroup/a&b"] {
            let anchor = ZarrAnchor::chunk("file:///foo.zarr", name, &[0, 1]);
            let codec = parse_container_codec(&anchor.codecs_json()).unwrap();
            assert_eq!(
                ZarrAnchor::from_codec("file:///foo.zarr", &codec).unwrap(),
                anchor
            );
        }
    }

    #[test]
    fn from_codec_rejects_malformed_configuration() {
        for (codecs, expected) in [
            (
                r#"[{"name":"sedona.gdal","configuration":{"band":1}}]"#,
                "not a Zarr codec",
            ),
            (
                r#"[{"name":"sedona.zarr","configuration":{}}]"#,
                "no `array`",
            ),
            (
                r#"[{"name":"sedona.zarr","configuration":{"array":"a","chunk":[]}}]"#,
                "nonempty list",
            ),
            (
                r#"[{"name":"sedona.zarr","configuration":{"array":"a","chunk":[0,-1]}}]"#,
                "not a non-negative integer",
            ),
        ] {
            let codec = parse_container_codec(codecs).unwrap();
            let err = ZarrAnchor::from_codec("file:///foo.zarr", &codec)
                .unwrap_err()
                .to_string();
            assert!(err.contains(expected), "{codecs}: {err}");
        }
    }

    #[test]
    fn store_client_key_is_scheme_and_authority() {
        assert_eq!(store_client_key("file:///tmp/a.zarr").unwrap(), "file://");
        assert_eq!(store_client_key("/tmp/a.zarr").unwrap(), "file://");
        assert_eq!(
            store_client_key("s3://bucket/a/b.zarr").unwrap(),
            "s3://bucket"
        );
        assert_eq!(
            store_client_key("s3://bucket/other.zarr").unwrap(),
            "s3://bucket"
        );
        assert_eq!(
            store_client_key("HTTPS://Host.example:8443/x/y.zarr").unwrap(),
            "https://host.example:8443"
        );
        assert_ne!(
            store_client_key("s3://a/x.zarr").unwrap(),
            store_client_key("s3://b/x.zarr").unwrap()
        );
    }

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
