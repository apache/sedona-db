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

//! A band's out-db pointer: its [`BandChunk`] (where the encoded bytes are)
//! and its [`Codec`] list (how to turn them into the band's buffer).
//!
//! The `codecs` column holds a Zarr v3 codec list as JSON. Each entry is
//! `{"name": ..., "configuration": {...}}` (or a bare name string, which the
//! Zarr v3 spec allows for codecs without configuration). A chunk's bytes
//! must be what its codecs decode: a byte range of one tile of a TIFF, for
//! example, holds no header and decodes with the TIFF's compression codec.
//!
//! [`decode_chunk`] decodes the standard Zarr v3 codecs. It does no I/O:
//! the caller fetches the chunk's bytes first.

use std::fmt;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::{Arc, LazyLock, Mutex};

use arrow_buffer::Buffer;
use lru::LruCache;
use sedona_schema::raster::BandDataType;
use serde_json::{Map, Value};

use zarrs::array::{
    ArrayToBytesCodecTraits, CodecChain, CodecOptions, DataType, FillValue, data_type,
};
use zarrs::metadata::v3::MetadataV3;

use crate::error::RasterError;

/// Codec name for bands read through GDAL. `chunk.uri` is the file; the
/// configuration carries `band` (1-based, default 1).
pub const GDAL_CODEC: &str = "sedona.gdal";

/// The `codecs` JSON of a band read through GDAL: band `band` (1-based) of
/// its chunk's file. The one spelling every producer writes, so equal bands
/// get equal cache keys.
pub fn gdal_codecs(band: i64) -> String {
    let mut configuration = Map::new();
    configuration.insert("band".to_string(), Value::from(band));
    Codec::new(GDAL_CODEC, configuration).to_list_json()
}

/// Codec name for a band that is a whole Zarr v3 array: `chunk.uri` is
/// the array's `zarr.json`, and decoding it reads the array's chunks under
/// the band's view. A band holding one Zarr chunk carries the chunk's byte
/// range and the array's own codecs instead.
pub const ZARR_CODEC: &str = "sedona.zarr";

/// The `codecs` JSON of a band that is a whole Zarr v3 array. The one
/// spelling every producer writes, so equal bands get equal cache keys.
pub fn zarr_codecs() -> String {
    Codec::new(ZARR_CODEC, Map::new()).to_list_json()
}

/// Prefix of a [`BandChunk::checksum`] that holds the object's etag.
pub const ETAG_CHECKSUM_PREFIX: &str = "ETAG:";

/// A band's one chunk reference: the fields of Iceberg V4's `file` type,
/// borrowed from the band row. `content_type` is not exposed: it is always
/// null, since the band's `codecs` alone decide decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BandChunk<'a> {
    /// Object to read.
    pub uri: Option<&'a str>,
    /// Byte range start within `uri`; requires `size`. `None` reads the whole
    /// object.
    pub offset: Option<i64>,
    /// Byte range length.
    pub size: Option<i64>,
    /// `ETAG:<etag>` when the producer already has one. Fetches send the
    /// etag as `If-Match`, and stores compare it as an exact string, so
    /// write it exactly as the store's GET or HEAD returns it, quotes
    /// included (a listing's etag may differ in form). A local file's etag
    /// is derived from its inode, modification time and size, so a copy of
    /// the file no longer matches it.
    pub checksum: Option<&'a str>,
    /// The chunk's encoded bytes, used instead of fetching `uri`.
    pub inline: Option<&'a [u8]>,
}

impl<'a> BandChunk<'a> {
    /// A chunk that is the whole object at `uri`.
    pub fn whole_object(uri: &'a str) -> Self {
        Self {
            uri: Some(uri),
            ..Default::default()
        }
    }

    /// Check the field rules: the chunk names a nonempty `uri` or holds
    /// `inline` bytes, a byte range only applies to a `uri`, `offset`
    /// comes with `size`, neither is negative, and `size` is not zero.
    pub fn validate(&self) -> Result<(), RasterError> {
        if self.uri.is_none() && self.inline.is_none() {
            return Err(RasterError::Invalid(
                "band chunk has neither a uri nor inline bytes".to_string(),
            ));
        }
        if self.uri == Some("") {
            return Err(RasterError::Invalid("band chunk uri is empty".to_string()));
        }
        if self.inline.is_some() && (self.offset.is_some() || self.size.is_some()) {
            return Err(RasterError::Invalid(
                "band chunk has inline bytes and a byte range".to_string(),
            ));
        }
        if self.offset.is_some() && self.size.is_none() {
            return Err(RasterError::Invalid(
                "band chunk has an offset but no size".to_string(),
            ));
        }
        for (name, value) in [("offset", self.offset), ("size", self.size)] {
            if let Some(v) = value
                && v < 0
            {
                return Err(RasterError::Invalid(format!(
                    "band chunk {name} must be >= 0, got {v}"
                )));
            }
        }
        if self.size == Some(0) {
            return Err(RasterError::Invalid(
                "band chunk size must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// One entry of a band's `codecs` list, with the fields a Zarr v3 codec
/// entry has.
#[derive(Debug, Clone, PartialEq)]
pub struct Codec {
    pub name: String,
    pub configuration: Map<String, Value>,
    /// Whether a reader that does not know `name` must fail rather than
    /// skip the codec. `true` unless the entry says otherwise.
    pub must_understand: bool,
}

impl Codec {
    /// A codec with the given name and configuration.
    pub fn new(name: &str, configuration: Map<String, Value>) -> Self {
        Self {
            name: name.to_string(),
            configuration,
            must_understand: true,
        }
    }

    /// The JSON text of a codec list holding only this codec, as stored in
    /// the band's `codecs` column.
    ///
    /// Writer-only options (such as compression `level`) and values equal to
    /// the codec's default are omitted, codecs with no remaining configuration
    /// and `must_understand == true` are written as bare name strings, and
    /// object keys are sorted at every level so one codec has one canonical
    /// spelling whether or not serde_json's `preserve_order` feature is on in
    /// the build.
    pub fn to_list_json(&self) -> String {
        codecs_json(std::slice::from_ref(self))
    }

    /// Write the compact canonical JSON of a single-element codec list
    /// holding this codec directly into `out`.
    pub fn write_list_json(&self, out: &mut impl fmt::Write) -> fmt::Result {
        write_codecs_json(std::slice::from_ref(self), out)
    }

    fn to_compact_entry(&self) -> Value {
        let configuration = compact_configuration(&self.name, &self.configuration);
        if self.must_understand && configuration.is_empty() {
            return Value::String(self.name.clone());
        }
        let mut entry = Map::new();
        entry.insert("name".to_string(), Value::String(self.name.clone()));
        if !configuration.is_empty() {
            entry.insert("configuration".to_string(), Value::Object(configuration));
        }
        if !self.must_understand {
            entry.insert("must_understand".to_string(), Value::Bool(false));
        }
        Value::Object(entry)
    }

    /// The optional integer configuration value `key`. Errors when it is
    /// present but not an integer.
    pub fn config_i64(&self, key: &str) -> Result<Option<i64>, RasterError> {
        match self.configuration.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_i64().map(Some).ok_or_else(|| {
                RasterError::Invalid(format!(
                    "codec '{}' configuration '{key}' must be an integer, got {v}",
                    self.name
                ))
            }),
        }
    }

    /// The optional string configuration value `key`. Errors when it is
    /// present but not a string.
    pub fn config_str(&self, key: &str) -> Result<Option<&str>, RasterError> {
        match self.configuration.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_str().map(Some).ok_or_else(|| {
                RasterError::Invalid(format!(
                    "codec '{}' configuration '{key}' must be a string, got {v}",
                    self.name
                ))
            }),
        }
    }
}

/// The compact canonical JSON text of a codec list, as stored in the band's
/// `codecs` column.
///
/// For persisting codec metadata to external formats read directly by `zarrs`
/// or `zarr-python` (which require explicit settings such as `bytes` `endian`
/// for multi-byte data types), use [`explicit_codecs_json`] or
/// [`write_explicit_codecs_json`].
pub fn codecs_json(codecs: &[Codec]) -> String {
    let mut out = String::new();
    // Writing to a String is infallible.
    let _ = write_codecs_json(codecs, &mut out);
    out
}

/// Write the compact canonical JSON of a codec list directly into `out`
/// (for example, straight into an Arrow string builder).
pub fn write_codecs_json(codecs: &[Codec], out: &mut impl fmt::Write) -> fmt::Result {
    out.write_char('[')?;
    for (i, codec) in codecs.iter().enumerate() {
        if i > 0 {
            out.write_char(',')?;
        }
        write_canonical(&codec.to_compact_entry(), out)?;
    }
    out.write_char(']')
}

/// Expand a band's `codecs` JSON into explicit canonical Zarr v3 codec
/// metadata suitable for persisting to external formats (such as Parquet or
/// Iceberg) read directly by `zarrs`, `zarr-python`, or other Zarr v3 clients.
///
/// Compact bare codec names and empty configurations are expanded to explicit
/// objects with reader-neutral defaults (for example, `"bytes"` becomes
/// `{"configuration":{"endian":"little"},"name":"bytes"}` and `"zstd"` becomes
/// `{"configuration":{"checksum":false,"level":0},"name":"zstd"}`), while
/// non-empty explicit configurations are preserved verbatim.
pub fn explicit_codecs_json(codecs: &str) -> Result<String, RasterError> {
    let mut out = String::new();
    write_explicit_codecs_json(codecs, &mut out)?;
    Ok(out)
}

/// Write explicit canonical Zarr v3 codec metadata for `codecs` directly into
/// `out` (for example, straight into an Arrow string builder when persisting
/// raster columns).
pub fn write_explicit_codecs_json(
    codecs: &str,
    out: &mut impl fmt::Write,
) -> Result<(), RasterError> {
    let metadata = parse_and_hydrate_metadata(codecs, true)?;
    let write_err =
        |e: fmt::Error| RasterError::Invalid(format!("failed to write codecs JSON: {e}"));
    out.write_char('[').map_err(write_err)?;
    for (i, entry) in metadata.iter().enumerate() {
        if i > 0 {
            out.write_char(',').map_err(write_err)?;
        }
        write_canonical(&metadata_to_explicit_value(entry), out).map_err(write_err)?;
    }
    out.write_char(']').map_err(write_err)
}

fn is_valid_zstd_config(configuration: &Map<String, Value>) -> bool {
    let valid_level = configuration
        .get("level")
        .and_then(Value::as_i64)
        .is_some_and(|level| (-131_072..=22).contains(&level));
    let valid_checksum = configuration.get("checksum").is_some_and(Value::is_boolean);
    valid_level && valid_checksum
}

fn is_valid_blosc_config(configuration: &Map<String, Value>) -> bool {
    let valid_cname = configuration
        .get("cname")
        .and_then(Value::as_str)
        .is_some_and(|cname| {
            matches!(
                cname,
                "blosclz" | "lz4" | "lz4hc" | "snappy" | "zlib" | "zstd"
            )
        });
    let valid_clevel = configuration
        .get("clevel")
        .and_then(Value::as_u64)
        .is_some_and(|level| level <= 9);
    let valid_blocksize = configuration
        .get("blocksize")
        .and_then(Value::as_u64)
        .is_some();
    let valid_shuffle_and_typesize = match configuration.get("shuffle") {
        None => {
            matches!(configuration.get("typesize"), None | Some(Value::Null))
                || configuration
                    .get("typesize")
                    .and_then(Value::as_u64)
                    .is_some()
        }
        Some(Value::String(s)) if s == "noshuffle" => {
            matches!(configuration.get("typesize"), None | Some(Value::Null))
                || configuration
                    .get("typesize")
                    .and_then(Value::as_u64)
                    .is_some()
        }
        Some(Value::String(s)) if matches!(s.as_str(), "shuffle" | "bitshuffle") => configuration
            .get("typesize")
            .and_then(Value::as_u64)
            .is_some_and(|ts| ts >= 1),
        _ => false,
    };
    valid_cname && valid_clevel && valid_blocksize && valid_shuffle_and_typesize
}

fn compact_configuration(name: &str, configuration: &Map<String, Value>) -> Map<String, Value> {
    let drop_zstd_writer_keys = name == "zstd" && is_valid_zstd_config(configuration);
    let drop_blosc_writer_keys = name == "blosc" && is_valid_blosc_config(configuration);

    let mut out = Map::new();
    for (key, value) in configuration {
        let drop = match (name, key.as_str()) {
            // Band buffers are little-endian; omit the default endianness.
            ("bytes", "endian") => value.as_str() == Some("little"),
            // Compression level (0..=9) is write-only; decoders ignore it.
            ("gzip" | "numcodecs.zlib", "level") => value.as_u64().is_some_and(|level| level <= 9),
            // Both level and checksum are write-only when valid as a pair;
            // zstd verifies frame checksums automatically when present.
            ("zstd", "level" | "checksum") => drop_zstd_writer_keys,
            // Blosc reads compressor, shuffle, typesize, and blocksize from
            // the chunk header when decoding; drop only valid configurations.
            ("blosc", "cname" | "clevel" | "shuffle" | "typesize" | "blocksize") => {
                drop_blosc_writer_keys
            }
            // Zarr v3 sharding_indexed defaults index_location to "end".
            ("sharding_indexed", "index_location") => value.as_str() == Some("end"),
            // sedona.gdal defaults to 1-based band 1 (and config_i64 treats null as None).
            ("sedona.gdal", "band") => matches!(value, Value::Null) || value.as_i64() == Some(1),
            _ => false,
        };
        if drop {
            continue;
        }
        if name == "sharding_indexed"
            && matches!(key.as_str(), "codecs" | "index_codecs")
            && let Value::Array(items) = value
        {
            let compacted = items
                .iter()
                .map(|item| match parse_codec_entry(item.clone()) {
                    Ok(nested) => nested.to_compact_entry(),
                    Err(_) => item.clone(),
                })
                .collect();
            out.insert(key.clone(), Value::Array(compacted));
            continue;
        }
        out.insert(key.clone(), value.clone());
    }
    out
}

/// Parse a band's `codecs` JSON into its codec list.
pub fn parse_codecs(json: &str) -> Result<Vec<Codec>, RasterError> {
    let value: Value = serde_json::from_str(json)
        .map_err(|e| RasterError::Invalid(format!("invalid codecs JSON '{json}': {e}")))?;
    let Value::Array(entries) = value else {
        return Err(RasterError::Invalid(format!(
            "codecs must be a JSON list, got '{json}'"
        )));
    };
    entries.into_iter().map(parse_codec_entry).collect()
}

/// Parse the `codecs` list of a band held in a container (a whole file or
/// store read by a container codec such as `sedona.gdal`): the container
/// codec must be the list's only codec. Standard codec pipelines are
/// parsed with [`parse_codecs`] and decoded with [`decode_chunk`].
pub fn parse_container_codec(json: &str) -> Result<Codec, RasterError> {
    let mut codecs = parse_codecs(json)?;
    if codecs.len() != 1 {
        return Err(RasterError::Invalid(format!(
            "a container codec must be the only codec of a band, got {} codecs in '{json}'",
            codecs.len()
        )));
    }
    Ok(codecs.remove(0))
}

fn parse_codec_entry(entry: Value) -> Result<Codec, RasterError> {
    match entry {
        Value::String(name) => Ok(Codec::new(&name, Map::new())),
        Value::Object(mut fields) => {
            let name = match fields.remove("name") {
                Some(Value::String(name)) => name,
                other => {
                    return Err(RasterError::Invalid(format!(
                        "codec entry needs a string 'name', got {other:?}"
                    )));
                }
            };
            let configuration = match fields.remove("configuration") {
                None | Some(Value::Null) => Map::new(),
                Some(Value::Object(configuration)) => configuration,
                Some(other) => {
                    return Err(RasterError::Invalid(format!(
                        "codec '{name}' configuration must be an object, got {other}"
                    )));
                }
            };
            let must_understand = match fields.remove("must_understand") {
                None => true,
                Some(Value::Bool(must_understand)) => must_understand,
                Some(other) => {
                    return Err(RasterError::Invalid(format!(
                        "codec '{name}' must_understand must be a boolean, got {other}"
                    )));
                }
            };
            // The Zarr v3 codec entry has no other fields; a reader that
            // dropped one would treat two different entries as equal.
            if let Some(field) = fields.keys().next() {
                return Err(RasterError::Invalid(format!(
                    "codec '{name}' has unknown field '{field}'"
                )));
            }
            Ok(Codec {
                name,
                configuration,
                must_understand,
            })
        }
        other => Err(RasterError::Invalid(format!(
            "codec entry must be an object or a name, got {other}"
        ))),
    }
}

/// Write `value` as compact JSON with object keys sorted at every level.
fn write_canonical(value: &Value, out: &mut impl fmt::Write) -> fmt::Result {
    match value {
        Value::Null => out.write_str("null"),
        Value::Bool(b) => out.write_str(if *b { "true" } else { "false" }),
        Value::Number(n) => write!(out, "{n}"),
        Value::String(s) => write_json_str(s, out),
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.write_char('{')?;
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.write_char(',')?;
                }
                write_json_str(key, out)?;
                out.write_char(':')?;
                write_canonical(&map[key], out)?;
            }
            out.write_char('}')
        }
        Value::Array(items) => {
            out.write_char('[')?;
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.write_char(',')?;
                }
                write_canonical(item, out)?;
            }
            out.write_char(']')
        }
    }
}

fn write_json_str(s: &str, out: &mut impl fmt::Write) -> fmt::Result {
    out.write_char('"')?;
    for ch in s.chars() {
        match ch {
            '"' => out.write_str("\\\"")?,
            '\\' => out.write_str("\\\\")?,
            '\u{08}' => out.write_str("\\b")?,
            '\u{0C}' => out.write_str("\\f")?,
            '\n' => out.write_str("\\n")?,
            '\r' => out.write_str("\\r")?,
            '\t' => out.write_str("\\t")?,
            c if (c as u32) < 0x20 => write!(out, "\\u{:04x}", c as u32)?,
            c => out.write_char(c)?,
        }
    }
    out.write_char('"')
}

fn parse_and_hydrate_metadata(
    codecs: &str,
    explicit: bool,
) -> Result<Vec<MetadataV3>, RasterError> {
    // Deserialize directly into `Vec<MetadataV3>` (rather than `serde_json::Value`)
    // so serde rejects duplicate entry fields such as two `configuration` keys.
    let mut metadata: Vec<MetadataV3> = serde_json::from_str(codecs)
        .map_err(|e| RasterError::Invalid(format!("invalid codecs JSON '{codecs}': {e}")))?;
    for entry in &mut metadata {
        hydrate_zarrs_metadata(entry, explicit);
    }
    Ok(metadata)
}

fn metadata_to_explicit_value(entry: &MetadataV3) -> Value {
    let mut obj = Map::new();
    obj.insert("name".to_string(), Value::String(entry.name().to_string()));
    if let Some(cfg) = entry.configuration()
        && !cfg.is_empty()
    {
        let map: Map<String, Value> = cfg.clone().into();
        obj.insert("configuration".to_string(), Value::Object(map));
    }
    if !entry.must_understand() {
        obj.insert("must_understand".to_string(), Value::Bool(false));
    }
    Value::Object(obj)
}

fn default_zarrs_configuration(name: &str) -> Option<Map<String, Value>> {
    let mut cfg = Map::new();
    match name {
        "bytes" => {
            cfg.insert("endian".to_string(), Value::String("little".to_string()));
        }
        "gzip" | "numcodecs.zlib" => {
            cfg.insert("level".to_string(), Value::from(0));
        }
        "zstd" => {
            cfg.insert("level".to_string(), Value::from(0));
            cfg.insert("checksum".to_string(), Value::Bool(false));
        }
        "blosc" => {
            cfg.insert("cname".to_string(), Value::String("lz4".to_string()));
            cfg.insert("clevel".to_string(), Value::from(0));
            cfg.insert(
                "shuffle".to_string(),
                Value::String("noshuffle".to_string()),
            );
            cfg.insert("typesize".to_string(), Value::from(1));
            cfg.insert("blocksize".to_string(), Value::from(0));
        }
        _ => return None,
    }
    Some(cfg)
}

/// Fill in reader-neutral defaults for compact codec entries whose
/// `configuration` is absent, `null`, or empty `{}` (such as bare `"bytes"`,
/// `"zstd"`, `"gzip"`, `"numcodecs.zlib"`, `"blosc"`, or
/// `{"name": "zstd", "must_understand": false}`), so `zarrs::array::CodecChain`
/// and external Zarr v3 readers can deserialize them. Any non-empty explicit
/// `configuration` is left untouched so partial or invalid configurations still
/// fail validation.
fn hydrate_zarrs_metadata(entry: &mut MetadataV3, explicit: bool) {
    if entry.name() == "sharding_indexed" {
        if let Some(cfg) = entry.configuration() {
            let mut cfg_map: Map<String, Value> = cfg.clone().into();
            let mut changed = false;
            for key in ["codecs", "index_codecs"] {
                if let Some(Value::Array(nested)) = cfg_map.get_mut(key) {
                    for item in nested {
                        hydrate_zarrs_codec_value(item, explicit);
                        changed = true;
                    }
                }
            }
            if explicit && !cfg_map.contains_key("index_location") {
                cfg_map.insert(
                    "index_location".to_string(),
                    Value::String("end".to_string()),
                );
                changed = true;
            }
            if changed {
                let must_understand = entry.must_understand();
                *entry = MetadataV3::new_with_configuration(entry.name(), cfg_map)
                    .with_must_understand(must_understand);
            }
        }
        return;
    }

    if !entry.configuration_is_none_or_empty() {
        return;
    }
    if let Some(cfg) = default_zarrs_configuration(entry.name()) {
        let must_understand = entry.must_understand();
        *entry = MetadataV3::new_with_configuration(entry.name(), cfg)
            .with_must_understand(must_understand);
    }
}

fn hydrate_zarrs_codec_value(entry: &mut Value, explicit: bool) {
    if let Value::String(name) = entry {
        if let Some(cfg) = default_zarrs_configuration(name) {
            let name = std::mem::take(name);
            let mut obj = Map::new();
            obj.insert("name".to_string(), Value::String(name));
            obj.insert("configuration".to_string(), Value::Object(cfg));
            *entry = Value::Object(obj);
            return;
        }
        if explicit {
            let name = std::mem::take(name);
            let mut obj = Map::new();
            obj.insert("name".to_string(), Value::String(name));
            *entry = Value::Object(obj);
        }
        return;
    }

    let Value::Object(map) = entry else {
        return;
    };
    if explicit && matches!(map.get("must_understand"), Some(Value::Bool(true))) {
        map.remove("must_understand");
    }
    let Some(name) = map.get("name").and_then(Value::as_str).map(str::to_owned) else {
        return;
    };

    if name == "sharding_indexed" {
        if let Some(Value::Object(cfg)) = map.get_mut("configuration") {
            for key in ["codecs", "index_codecs"] {
                if let Some(Value::Array(nested)) = cfg.get_mut(key) {
                    for item in nested {
                        hydrate_zarrs_codec_value(item, explicit);
                    }
                }
            }
            if explicit && !cfg.contains_key("index_location") {
                cfg.insert(
                    "index_location".to_string(),
                    Value::String("end".to_string()),
                );
            }
        }
        return;
    }

    let Some(default_cfg) = default_zarrs_configuration(&name) else {
        if explicit
            && (matches!(map.get("configuration"), Some(Value::Null))
                || matches!(map.get("configuration"), Some(Value::Object(cfg)) if cfg.is_empty()))
        {
            map.remove("configuration");
        }
        return;
    };

    // Only hydrate when `configuration` is absent, null, or an empty object.
    // Non-empty explicit configurations pass through untouched so zarrs
    // rejects partial or invalid explicit fields.
    match map.get("configuration") {
        None | Some(Value::Null) => {
            map.insert("configuration".to_string(), Value::Object(default_cfg));
        }
        Some(Value::Object(cfg)) if cfg.is_empty() => {
            map.insert("configuration".to_string(), Value::Object(default_cfg));
        }
        Some(_) => {}
    }
}

/// Decode a chunk's encoded `bytes` with Zarr v3 `codecs` into the band's
/// buffer: `shape` elements of `data_type` in C order, little-endian like
/// every band buffer.
///
/// The codecs are [those of `zarrs`](https://docs.rs/zarrs/latest/zarrs/#codecs).
/// One that needs a Cargo feature of `zarrs` works only if this crate's
/// `Cargo.toml` enables that feature.
///
/// `fill_value` is the little-endian value of one element, zero when
/// `None`; codecs that leave elements unwritten (`sharding_indexed` with a
/// missing inner chunk) fill them with it. A codec this function does not
/// know, a chain without exactly one array-to-bytes codec, or bytes the
/// chain cannot decode to `shape` is an error.
pub fn decode_chunk(
    codecs: &str,
    bytes: &[u8],
    shape: &[i64],
    data_type: BandDataType,
    fill_value: Option<&[u8]>,
) -> Result<Buffer, RasterError> {
    let invalid = |msg: String| RasterError::Invalid(msg);
    let chain = get_or_parse_codec_chain(codecs)?;
    let shape = shape
        .iter()
        .map(|&d| {
            u64::try_from(d)
                .ok()
                .and_then(NonZeroU64::new)
                .ok_or_else(|| invalid(format!("chunk shape {shape:?} must be positive")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let element_size = data_type.byte_size();
    // zarrs multiplies the shape without checking for overflow; only a
    // corrupt or malicious shape gets that large.
    shape
        .iter()
        .try_fold(element_size as u64, |bytes, d| bytes.checked_mul(d.get()))
        .filter(|&bytes| bytes <= isize::MAX as u64)
        .ok_or_else(|| invalid(format!("chunk shape {shape:?} is too large to decode")))?;
    let fill_value = match fill_value {
        None => vec![0u8; element_size],
        Some(fill) if fill.len() == element_size => fill.to_vec(),
        Some(fill) => {
            return Err(invalid(format!(
                "fill value is {} bytes, but one {data_type:?} element is {element_size}",
                fill.len()
            )));
        }
    };
    // Zarr decodes to native order; every band buffer is little-endian.
    if cfg!(target_endian = "big") {
        return Err(invalid(
            "decoding chunks needs a little-endian host".to_string(),
        ));
    }
    // One thread per decode: callers already decode many chunks at once
    // (one per partition), and zarrs' default fans a sharded decode out
    // across every CPU, oversubscribing them.
    let options = CodecOptions::default().with_concurrent_target(1);
    // zarrs panics on some corrupt input (a shard index entry whose offset
    // plus size overflows) instead of returning an error:
    // https://github.com/zarrs/zarrs/issues/559
    let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        chain.decode(
            bytes.into(),
            &shape,
            &zarr_data_type(data_type),
            &FillValue::new(fill_value),
            &options,
        )
    }))
    .map_err(|_| {
        invalid(format!(
            "decoding a chunk with codecs '{codecs}' panicked; the chunk may be corrupt"
        ))
    })?
    .map_err(|e| invalid(format!("cannot decode chunk with codecs '{codecs}': {e}")))?
    .into_fixed()
    .map_err(|e| {
        invalid(format!(
            "codecs '{codecs}' decoded variable-length data: {e}"
        ))
    })?;
    Ok(Buffer::from_vec(decoded.into_owned()))
}

const CODEC_CHAIN_CACHE_CAPACITY: NonZeroUsize = NonZeroUsize::new(256).unwrap();
const MAX_CACHED_CODECS_LEN: usize = 4096;

static CODEC_CHAIN_CACHE: LazyLock<Mutex<LruCache<String, Arc<CodecChain>>>> =
    LazyLock::new(|| Mutex::new(LruCache::new(CODEC_CHAIN_CACHE_CAPACITY)));

fn get_or_parse_codec_chain(codecs: &str) -> Result<Arc<CodecChain>, RasterError> {
    if codecs.len() <= MAX_CACHED_CODECS_LEN
        && let Some(chain) = CODEC_CHAIN_CACHE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(codecs)
            .cloned()
    {
        return Ok(chain);
    }

    let chain = Arc::new(parse_codec_chain(codecs)?);
    if codecs.len() <= MAX_CACHED_CODECS_LEN {
        let mut cache = CODEC_CHAIN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = cache.get(codecs).cloned() {
            return Ok(existing);
        }
        cache.put(codecs.to_string(), Arc::clone(&chain));
    }
    Ok(chain)
}

fn parse_codec_chain(codecs: &str) -> Result<CodecChain, RasterError> {
    let metadata = parse_and_hydrate_metadata(codecs, false)?;
    CodecChain::from_metadata(&metadata)
        .map_err(|e| RasterError::Invalid(format!("cannot decode codecs '{codecs}': {e}")))
}

fn zarr_data_type(data_type: BandDataType) -> DataType {
    match data_type {
        BandDataType::UInt8 => data_type::uint8(),
        BandDataType::UInt16 => data_type::uint16(),
        BandDataType::UInt32 => data_type::uint32(),
        BandDataType::UInt64 => data_type::uint64(),
        BandDataType::Int8 => data_type::int8(),
        BandDataType::Int16 => data_type::int16(),
        BandDataType::Int32 => data_type::int32(),
        BandDataType::Int64 => data_type::int64(),
        BandDataType::Float32 => data_type::float32(),
        BandDataType::Float64 => data_type::float64(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_codecs_reads_objects_and_bare_names() {
        let codecs =
            parse_codecs(r#"[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"]"#)
                .unwrap();
        assert_eq!(codecs.len(), 2);
        assert_eq!(codecs[0].name, "bytes");
        assert_eq!(codecs[0].config_str("endian").unwrap(), Some("little"));
        assert_eq!(codecs[1].name, "crc32c");
        assert!(codecs[1].configuration.is_empty());
    }

    #[test]
    fn parse_codecs_rejects_malformed_input() {
        for bad in [
            "not json",
            r#"{"name":"bytes"}"#,
            r#"[{"configuration":{}}]"#,
            r#"[{"name":1}]"#,
            r#"[{"name":"bytes","configuration":[1]}]"#,
            r#"[{"name":"bytes","extra":1}]"#,
            r#"[{"name":"bytes","must_understand":"no"}]"#,
            "[1]",
        ] {
            assert!(parse_codecs(bad).is_err(), "{bad} should not parse");
        }
    }

    #[test]
    fn must_understand_is_part_of_a_codec() {
        let optional = parse_container_codec(r#"[{"name":"x","must_understand":false}]"#).unwrap();
        let required = parse_container_codec(r#"[{"name":"x"}]"#).unwrap();
        assert!(!optional.must_understand);
        assert!(required.must_understand);
        assert_ne!(optional, required);
        assert_eq!(
            optional.to_list_json(),
            r#"[{"must_understand":false,"name":"x"}]"#
        );
        assert_eq!(required.to_list_json(), r#"["x"]"#);
        assert_eq!(
            parse_container_codec(&optional.to_list_json()).unwrap(),
            optional
        );
        assert_eq!(
            parse_container_codec(&required.to_list_json()).unwrap(),
            required
        );
    }

    #[test]
    fn to_list_json_sorts_keys_at_every_level() {
        let mut nested = Map::new();
        nested.insert("z".to_string(), json!(1));
        nested.insert("a".to_string(), json!(2));
        let mut configuration = Map::new();
        configuration.insert("zeta".to_string(), Value::Object(nested));
        configuration.insert("alpha".to_string(), json!([3, {"y": 1, "b": 2}]));
        assert_eq!(
            Codec::new("x", configuration).to_list_json(),
            r#"[{"configuration":{"alpha":[3,{"b":2,"y":1}],"zeta":{"a":2,"z":1}},"name":"x"}]"#
        );
    }

    #[test]
    fn to_list_json_round_trips() {
        let Value::Object(configuration) = json!({"band": 2}) else {
            unreachable!()
        };
        let codec = Codec::new("sedona.gdal", configuration);
        assert_eq!(
            codec.to_list_json(),
            r#"[{"configuration":{"band":2},"name":"sedona.gdal"}]"#
        );
        assert_eq!(parse_container_codec(&codec.to_list_json()).unwrap(), codec);
        assert_eq!(codec.config_i64("band").unwrap(), Some(2));
        assert_eq!(codec.config_i64("missing").unwrap(), None);
        assert!(codec.config_str("band").is_err());
    }

    #[test]
    fn gdal_codecs_is_the_one_spelling() {
        assert_eq!(
            gdal_codecs(2),
            r#"[{"configuration":{"band":2},"name":"sedona.gdal"}]"#
        );
    }

    #[test]
    fn zarr_codecs_is_the_one_spelling() {
        assert_eq!(zarr_codecs(), r#"["sedona.zarr"]"#);
    }

    #[test]
    fn parse_container_codec_rejects_pipelines() {
        assert!(parse_container_codec(r#"["bytes","zstd"]"#).is_err());
        assert!(parse_container_codec("[]").is_err());
    }

    #[test]
    fn band_chunk_validate() {
        assert!(BandChunk::whole_object("s3://b/a.tif").validate().is_ok());
        let inline = BandChunk {
            inline: Some(&[1, 2]),
            ..Default::default()
        };
        assert!(inline.validate().is_ok());
        let ranged = BandChunk {
            offset: Some(10),
            size: Some(4),
            ..BandChunk::whole_object("s3://b/a.zarr/c/0/0")
        };
        assert!(ranged.validate().is_ok());

        assert!(BandChunk::default().validate().is_err());
        let offset_only = BandChunk {
            offset: Some(10),
            ..BandChunk::whole_object("u")
        };
        assert!(offset_only.validate().is_err());
        let negative = BandChunk {
            offset: Some(-1),
            size: Some(4),
            ..BandChunk::whole_object("u")
        };
        assert!(negative.validate().is_err());
        let empty_uri = BandChunk::whole_object("");
        assert!(empty_uri.validate().is_err());
        let empty_range = BandChunk {
            size: Some(0),
            ..BandChunk::whole_object("u")
        };
        assert!(empty_range.validate().is_err());
        let inline_range = BandChunk {
            size: Some(2),
            ..inline
        };
        assert!(inline_range.validate().is_err());
    }

    /// `values` encoded with `codecs` by zarrs' own encoder.
    fn encode(codecs: &str, values: &[u8], shape: &[u64], data_type: BandDataType) -> Vec<u8> {
        let metadata: Vec<MetadataV3> = serde_json::from_str(codecs).unwrap();
        let shape: Vec<NonZeroU64> = shape.iter().map(|&d| NonZeroU64::new(d).unwrap()).collect();
        CodecChain::from_metadata(&metadata)
            .unwrap()
            .encode(
                values.to_vec().into(),
                &shape,
                &zarr_data_type(data_type),
                &FillValue::new(vec![0u8; data_type.byte_size()]),
                &CodecOptions::default(),
            )
            .unwrap()
            .into_owned()
    }

    fn u16_le(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn decode_chunk_round_trips_standard_codecs() {
        let values = u16_le(&(0..12).collect::<Vec<_>>());
        for codecs in [
            r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#,
            r#"[{"name":"bytes","configuration":{"endian":"big"}}]"#,
            r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":3,"checksum":false}}]"#,
            r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"gzip","configuration":{"level":5}}]"#,
            r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"numcodecs.zlib","configuration":{"level":5}}]"#,
            r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"numcodecs.shuffle","configuration":{"elementsize":2}},{"name":"numcodecs.zlib","configuration":{"level":5}}]"#,
            r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"blosc","configuration":{"cname":"lz4","clevel":5,"shuffle":"shuffle","typesize":2,"blocksize":0}}]"#,
            r#"[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"]"#,
            r#"[{"name":"transpose","configuration":{"order":[1,0]}},{"name":"bytes","configuration":{"endian":"little"}},{"name":"numcodecs.zlib","configuration":{"level":1}}]"#,
        ] {
            let encoded = encode(codecs, &values, &[3, 4], BandDataType::UInt16);
            let decoded =
                decode_chunk(codecs, &encoded, &[3, 4], BandDataType::UInt16, None).unwrap();
            assert_eq!(decoded.as_slice(), values.as_slice(), "{codecs}");
        }
    }

    #[test]
    fn decode_chunk_fills_missing_inner_chunks_with_the_fill_value() {
        // An all-fill shard stores no inner chunks, so decoding it is all
        // fill: whatever fill value the caller passes.
        let codecs = r#"[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2],"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"],"index_location":"end"}}]"#;
        let encoded = encode(codecs, &[0u8; 16], &[4, 4], BandDataType::UInt8);
        let decoded =
            decode_chunk(codecs, &encoded, &[4, 4], BandDataType::UInt8, Some(&[9])).unwrap();
        assert_eq!(decoded.as_slice(), &[9u8; 16]);
    }

    #[test]
    fn decode_chunk_errors_on_a_corrupt_shard_index() {
        // Two one-element inner chunks; the index (at the end, no checksum)
        // says the first starts at u64::MAX - 1 and is 5 bytes long, so its
        // end overflows. zarrs panics on this; decode_chunk must not.
        let codecs = r#"[{"name":"sharding_indexed","configuration":{"chunk_shape":[1],"codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}}],"index_location":"end"}}]"#;
        let mut shard = Vec::new();
        for value in [u64::MAX - 1, 5, u64::MAX, u64::MAX] {
            shard.extend_from_slice(&value.to_le_bytes());
        }
        let err = decode_chunk(codecs, &shard, &[2], BandDataType::UInt8, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("corrupt"), "{err}");
    }

    #[test]
    fn decode_chunk_rejects_shapes_too_large_to_decode() {
        let bytes_codec = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;
        for shape in [[1i64 << 32, 1 << 32], [i64::MAX, 2]] {
            let err = decode_chunk(bytes_codec, &[], &shape, BandDataType::UInt8, None)
                .unwrap_err()
                .to_string();
            assert!(err.contains("too large"), "{shape:?}: {err}");
        }
    }

    #[test]
    fn decode_chunk_rejects_what_it_cannot_decode() {
        let bytes_codec = r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#;
        let values = u16_le(&[1, 2, 3, 4]);
        let ok = |codecs: &str, bytes: &[u8], shape: &[i64], fill: Option<&[u8]>| {
            decode_chunk(codecs, bytes, shape, BandDataType::UInt16, fill)
        };
        assert!(ok(bytes_codec, &values, &[2, 2], None).is_ok());
        // Not a standard codec, and no array-to-bytes codec at all.
        assert!(
            ok(
                r#"[{"name":"sedona.gdal","configuration":{"band":1}}]"#,
                &values,
                &[2, 2],
                None
            )
            .is_err()
        );
        assert!(
            ok(
                r#"[{"name":"zstd","configuration":{"level":3,"checksum":false}}]"#,
                &values,
                &[2, 2],
                None
            )
            .is_err()
        );
        assert!(ok("not json", &values, &[2, 2], None).is_err());
        // Wrong byte count, a non-positive shape, a fill of the wrong size.
        assert!(ok(bytes_codec, &values[..6], &[2, 2], None).is_err());
        assert!(ok(bytes_codec, &values, &[4, 0], None).is_err());
        assert!(ok(bytes_codec, &values, &[2, 2], Some(&[0])).is_err());
        // A corrupted checksum.
        let checked = r#"[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"]"#;
        let mut encoded = encode(checked, &values, &[2, 2], BandDataType::UInt16);
        encoded[0] ^= 1;
        assert!(ok(checked, &encoded, &[2, 2], None).is_err());
    }

    #[test]
    fn to_list_json_drops_writer_and_default_config_and_uses_bare_names() {
        let little_bytes = Codec::new(
            "bytes",
            json!({"endian": "little"}).as_object().unwrap().clone(),
        );
        assert_eq!(little_bytes.to_list_json(), r#"["bytes"]"#);
        assert!(little_bytes.to_list_json().len() <= 12);

        let big_bytes = Codec::new(
            "bytes",
            json!({"endian": "big"}).as_object().unwrap().clone(),
        );
        assert_eq!(
            big_bytes.to_list_json(),
            r#"[{"configuration":{"endian":"big"},"name":"bytes"}]"#
        );

        let zstd = Codec::new(
            "zstd",
            json!({"level": 3, "checksum": true})
                .as_object()
                .unwrap()
                .clone(),
        );
        assert_eq!(zstd.to_list_json(), r#"["zstd"]"#);
        assert!(zstd.to_list_json().len() <= 12);

        let gzip = Codec::new("gzip", json!({"level": 5}).as_object().unwrap().clone());
        assert_eq!(gzip.to_list_json(), r#"["gzip"]"#);
        assert!(gzip.to_list_json().len() <= 12);

        let zlib = Codec::new(
            "numcodecs.zlib",
            json!({"level": 6}).as_object().unwrap().clone(),
        );
        assert_eq!(zlib.to_list_json(), r#"["numcodecs.zlib"]"#);

        let blosc = Codec::new(
            "blosc",
            json!({"cname": "lz4", "clevel": 5, "shuffle": "shuffle", "typesize": 2, "blocksize": 0})
                .as_object()
                .unwrap()
                .clone(),
        );
        assert_eq!(blosc.to_list_json(), r#"["blosc"]"#);
        assert!(blosc.to_list_json().len() <= 12);

        let crc = Codec::new("crc32c", Map::new());
        assert_eq!(crc.to_list_json(), r#"["crc32c"]"#);
        assert!(crc.to_list_json().len() <= 12);

        let gdal_default = Codec::new(
            "sedona.gdal",
            json!({"band": 1}).as_object().unwrap().clone(),
        );
        assert_eq!(gdal_default.to_list_json(), r#"["sedona.gdal"]"#);

        let sharding = parse_codecs(
            r#"[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2],"codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":3,"checksum":false}}],"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"],"index_location":"end"}}]"#,
        )
        .unwrap();
        assert_eq!(
            codecs_json(&sharding),
            r#"[{"configuration":{"chunk_shape":[2,2],"codecs":["bytes","zstd"],"index_codecs":["bytes","crc32c"]},"name":"sharding_indexed"}]"#
        );

        let sharding_start = parse_codecs(
            r#"[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2],"codecs":["bytes"],"index_codecs":["bytes"],"index_location":"start"}}]"#,
        )
        .unwrap();
        assert_eq!(
            codecs_json(&sharding_start),
            r#"[{"configuration":{"chunk_shape":[2,2],"codecs":["bytes"],"index_codecs":["bytes"],"index_location":"start"},"name":"sharding_indexed"}]"#
        );
    }

    #[test]
    fn write_canonical_writes_to_generic_fmt_write_and_escapes_strings() {
        struct CountingWriter {
            buf: String,
            fail_after: Option<usize>,
        }
        impl fmt::Write for CountingWriter {
            fn write_str(&mut self, s: &str) -> fmt::Result {
                if let Some(limit) = self.fail_after
                    && self.buf.len() + s.len() > limit
                {
                    return Err(fmt::Error);
                }
                self.buf.push_str(s);
                Ok(())
            }
        }

        let codecs = parse_codecs(
            r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":3,"checksum":false}}]"#,
        )
        .unwrap();
        let mut writer = CountingWriter {
            buf: String::new(),
            fail_after: None,
        };
        write_codecs_json(&codecs, &mut writer).unwrap();
        assert_eq!(writer.buf, r#"["bytes","zstd"]"#);

        let mut failing = CountingWriter {
            buf: String::new(),
            fail_after: Some(4),
        };
        assert!(write_codecs_json(&codecs, &mut failing).is_err());

        // Verify write_json_str matches serde_json::to_string across all
        // ASCII characters (including control chars) and multi-byte UTF-8.
        let mut all_chars = String::new();
        for code in 0u8..=0x7F {
            all_chars.push(code as char);
        }
        all_chars.push_str("héllo 🌍 \"quoted\" \\path\\");
        let mut escaped = String::new();
        write_canonical(&Value::String(all_chars.clone()), &mut escaped).unwrap();
        assert_eq!(escaped, serde_json::to_string(&all_chars).unwrap());
    }

    #[test]
    fn decode_chunk_accepts_compact_bare_codec_names() {
        let values = u16_le(&(0..12).collect::<Vec<_>>());
        for (encode_codecs, compact_codecs) in [
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#,
                r#"["bytes"]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":3,"checksum":true}}]"#,
                r#"["bytes","zstd"]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"gzip","configuration":{"level":5}}]"#,
                r#"["bytes","gzip"]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"numcodecs.zlib","configuration":{"level":5}}]"#,
                r#"["bytes","numcodecs.zlib"]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"blosc","configuration":{"cname":"lz4","clevel":5,"shuffle":"shuffle","typesize":2,"blocksize":0}}]"#,
                r#"["bytes","blosc"]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"blosc","configuration":{"cname":"zstd","clevel":3,"shuffle":"bitshuffle","typesize":2,"blocksize":0}}]"#,
                r#"["bytes","blosc"]"#,
            ),
            (
                r#"[{"name":"transpose","configuration":{"order":[1,0]}},{"name":"bytes","configuration":{"endian":"little"}},{"name":"numcodecs.zlib","configuration":{"level":1}}]"#,
                r#"[{"configuration":{"order":[1,0]},"name":"transpose"},"bytes","numcodecs.zlib"]"#,
            ),
        ] {
            let encoded = encode(encode_codecs, &values, &[3, 4], BandDataType::UInt16);
            let decoded = decode_chunk(
                compact_codecs,
                &encoded,
                &[3, 4],
                BandDataType::UInt16,
                None,
            )
            .unwrap();
            assert_eq!(decoded.as_slice(), values.as_slice(), "{compact_codecs}");
        }

        // Compact sharding_indexed round-trip (omits index_location="end" and
        // uses bare inner codecs).
        let verbose_shard = r#"[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2],"codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":1,"checksum":false}}],"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"],"index_location":"end"}}]"#;
        let compact_shard = codecs_json(&parse_codecs(verbose_shard).unwrap());
        let encoded_shard = encode(verbose_shard, &[7u8; 16], &[4, 4], BandDataType::UInt8);
        let decoded_shard = decode_chunk(
            &compact_shard,
            &encoded_shard,
            &[4, 4],
            BandDataType::UInt8,
            None,
        )
        .unwrap();
        assert_eq!(decoded_shard.as_slice(), &[7u8; 16]);

        // Bare ["bytes"] decodes every BandDataType as little-endian.
        for data_type in [
            BandDataType::UInt8,
            BandDataType::UInt16,
            BandDataType::UInt32,
            BandDataType::UInt64,
            BandDataType::Int8,
            BandDataType::Int16,
            BandDataType::Int32,
            BandDataType::Int64,
            BandDataType::Float32,
            BandDataType::Float64,
        ] {
            let raw: Vec<u8> = (0u8..(data_type.byte_size() * 2) as u8).collect();
            let decoded = decode_chunk(r#"["bytes"]"#, &raw, &[2], data_type, None).unwrap();
            assert_eq!(decoded.as_slice(), raw.as_slice(), "{data_type:?}");
        }
    }

    #[test]
    fn decode_chunk_still_rejects_malformed_explicit_configs() {
        let values = u16_le(&[1, 2, 3, 4]);
        for bad in [
            r#"[{"name":"bytes","configuration":{"endian":"middle"}}]"#,
            r#"[{"name":"bytes","configuration":{"endian":null}}]"#,
            r#"[{"name":"bytes","configuration":[1]}]"#,
            r#"["bytes",{"name":"gzip","configuration":{"level":"bad"}}]"#,
            r#"["bytes",{"name":"gzip","configuration":{"level":99}}]"#,
            r#"["bytes",{"name":"zstd","configuration":{"level":3}}]"#,
            r#"["bytes",{"name":"zstd","configuration":{"checksum":true}}]"#,
            r#"["bytes",{"name":"zstd","configuration":{"checksum":"yes"}}]"#,
            r#"["bytes",{"name":"blosc","configuration":{"cname":"lz4"}}]"#,
            r#"["bytes",{"name":"blosc","configuration":{"typesize":2}}]"#,
            r#"["bytes",{"name":"blosc","configuration":{"shuffle":"shuffle"}}]"#,
        ] {
            assert!(
                decode_chunk(bad, &values, &[2, 2], BandDataType::UInt16, None).is_err(),
                "{bad} should be rejected"
            );
        }
    }

    #[test]
    fn decode_chunk_rejects_duplicate_codec_entry_fields() {
        for bad in [
            r#"[{"name":"bytes","configuration":{"endian":"big"},"configuration":{"endian":"little"}}]"#,
            r#"[{"name":"bytes","name":"bytes"}]"#,
            r#"[{"name":"bytes","must_understand":true,"must_understand":false}]"#,
        ] {
            assert!(
                decode_chunk(bad, &[0x01, 0x02], &[1], BandDataType::UInt16, None).is_err(),
                "{bad} should be rejected"
            );
        }
    }

    #[test]
    fn compaction_preserves_invalid_out_of_range_and_partial_configs() {
        let values = u16_le(&[1, 2, 3, 4]);
        for bad in [
            r#"[{"name":"bytes","configuration":{"endian":null}}]"#,
            r#"["bytes",{"name":"gzip","configuration":{"level":99}}]"#,
            r#"["bytes",{"name":"gzip","configuration":{"level":-1}}]"#,
            r#"["bytes",{"name":"gzip","configuration":{"level":null}}]"#,
            r#"["bytes",{"name":"numcodecs.zlib","configuration":{"level":10}}]"#,
            r#"["bytes",{"name":"zstd","configuration":{"level":23,"checksum":false}}]"#,
            r#"["bytes",{"name":"zstd","configuration":{"level":3}}]"#,
            r#"["bytes",{"name":"zstd","configuration":{"level":3,"checksum":null}}]"#,
            r#"["bytes",{"name":"blosc","configuration":{"cname":"bogus","clevel":5,"shuffle":"noshuffle","blocksize":0}}]"#,
            r#"["bytes",{"name":"blosc","configuration":{"cname":"lz4","clevel":10,"shuffle":"noshuffle","blocksize":0}}]"#,
            r#"["bytes",{"name":"blosc","configuration":{"cname":"lz4","clevel":4,"shuffle":"bitshuffle","typesize":0,"blocksize":0}}]"#,
            r#"["bytes",{"name":"blosc","configuration":{"cname":"lz4"}}]"#,
            r#"[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2],"codecs":["bytes"],"index_codecs":["bytes"],"index_location":null}}]"#,
        ] {
            let compacted = codecs_json(&parse_codecs(bad).unwrap());
            assert!(
                decode_chunk(bad, &values, &[2, 2], BandDataType::UInt16, None).is_err(),
                "original {bad} should be rejected"
            );
            assert!(
                decode_chunk(&compacted, &values, &[2, 2], BandDataType::UInt16, None).is_err(),
                "compacted {compacted} (from {bad}) should still be rejected"
            );
        }
    }

    #[test]
    fn compact_must_understand_false_decodes_cleanly() {
        let mut optional_bytes = Codec::new(
            "bytes",
            json!({"endian": "little"}).as_object().unwrap().clone(),
        );
        optional_bytes.must_understand = false;
        assert_eq!(
            optional_bytes.to_list_json(),
            r#"[{"must_understand":false,"name":"bytes"}]"#
        );

        let mut optional_zstd = Codec::new(
            "zstd",
            json!({"level": 3, "checksum": false})
                .as_object()
                .unwrap()
                .clone(),
        );
        optional_zstd.must_understand = false;
        assert_eq!(
            optional_zstd.to_list_json(),
            r#"[{"must_understand":false,"name":"zstd"}]"#
        );

        let values = u16_le(&(0..8).collect::<Vec<_>>());
        let encoded = encode(
            r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":3,"checksum":false}}]"#,
            &values,
            &[2, 4],
            BandDataType::UInt16,
        );
        let compact = codecs_json(&[optional_bytes, optional_zstd]);
        let decoded =
            decode_chunk(&compact, &encoded, &[2, 4], BandDataType::UInt16, None).unwrap();
        assert_eq!(decoded.as_slice(), values.as_slice());
    }

    #[test]
    fn explicit_codecs_json_expands_compact_chains_for_zarrs_u16_decoding() {
        let values = u16_le(&(0..12).collect::<Vec<_>>());
        let shape = [NonZeroU64::new(3).unwrap(), NonZeroU64::new(4).unwrap()];

        for (encode_codecs, expected_explicit) in [
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#,
                r#"[{"configuration":{"endian":"little"},"name":"bytes"}]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"big"}}]"#,
                r#"[{"configuration":{"endian":"big"},"name":"bytes"}]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":3,"checksum":true}}]"#,
                r#"[{"configuration":{"endian":"little"},"name":"bytes"},{"configuration":{"checksum":false,"level":0},"name":"zstd"}]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"gzip","configuration":{"level":5}}]"#,
                r#"[{"configuration":{"endian":"little"},"name":"bytes"},{"configuration":{"level":0},"name":"gzip"}]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"numcodecs.zlib","configuration":{"level":5}}]"#,
                r#"[{"configuration":{"endian":"little"},"name":"bytes"},{"configuration":{"level":0},"name":"numcodecs.zlib"}]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"blosc","configuration":{"cname":"lz4","clevel":5,"shuffle":"shuffle","typesize":2,"blocksize":0}}]"#,
                r#"[{"configuration":{"endian":"little"},"name":"bytes"},{"configuration":{"blocksize":0,"clevel":0,"cname":"lz4","shuffle":"noshuffle","typesize":1},"name":"blosc"}]"#,
            ),
            (
                r#"[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"]"#,
                r#"[{"configuration":{"endian":"little"},"name":"bytes"},{"name":"crc32c"}]"#,
            ),
            (
                r#"[{"name":"transpose","configuration":{"order":[1,0]}},{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":1,"checksum":false}}]"#,
                r#"[{"configuration":{"order":[1,0]},"name":"transpose"},{"configuration":{"endian":"little"},"name":"bytes"},{"configuration":{"checksum":false,"level":0},"name":"zstd"}]"#,
            ),
        ] {
            let compact = codecs_json(&parse_codecs(encode_codecs).unwrap());
            let explicit = explicit_codecs_json(&compact).unwrap();
            assert_eq!(explicit, expected_explicit, "{compact}");
            // Compacting the explicit form returns the same canonical compact string.
            assert_eq!(codecs_json(&parse_codecs(&explicit).unwrap()), compact);

            // Raw zarrs (without SedonaDB hydration) accepts the explicit JSON
            // directly and decodes UInt16 tiles identically.
            let encoded = encode(encode_codecs, &values, &[3, 4], BandDataType::UInt16);
            let metadata: Vec<MetadataV3> = serde_json::from_str(&explicit).unwrap();
            let decoded = CodecChain::from_metadata(&metadata)
                .unwrap()
                .decode(
                    encoded.into(),
                    &shape,
                    &zarr_data_type(BandDataType::UInt16),
                    &FillValue::new(vec![0u8; 2]),
                    &CodecOptions::default(),
                )
                .unwrap()
                .into_fixed()
                .unwrap();
            assert_eq!(decoded.as_ref(), values.as_slice(), "{explicit}");
        }

        // Compact sharding_indexed expands nested codecs, index_codecs, and index_location.
        let verbose_shard = r#"[{"name":"sharding_indexed","configuration":{"chunk_shape":[2,2],"codecs":[{"name":"bytes","configuration":{"endian":"little"}},{"name":"zstd","configuration":{"level":1,"checksum":false}}],"index_codecs":[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"],"index_location":"end"}}]"#;
        let compact_shard = codecs_json(&parse_codecs(verbose_shard).unwrap());
        let explicit_shard = explicit_codecs_json(&compact_shard).unwrap();
        assert_eq!(
            explicit_shard,
            r#"[{"configuration":{"chunk_shape":[2,2],"codecs":[{"configuration":{"endian":"little"},"name":"bytes"},{"configuration":{"checksum":false,"level":0},"name":"zstd"}],"index_codecs":[{"configuration":{"endian":"little"},"name":"bytes"},{"name":"crc32c"}],"index_location":"end"},"name":"sharding_indexed"}]"#
        );
        let shard_values = u16_le(&(0..16).collect::<Vec<_>>());
        let encoded_shard = encode(verbose_shard, &shard_values, &[4, 4], BandDataType::UInt16);
        let shard_metadata: Vec<MetadataV3> = serde_json::from_str(&explicit_shard).unwrap();
        let shard_shape = [NonZeroU64::new(4).unwrap(), NonZeroU64::new(4).unwrap()];
        let decoded_shard = CodecChain::from_metadata(&shard_metadata)
            .unwrap()
            .decode(
                encoded_shard.into(),
                &shard_shape,
                &zarr_data_type(BandDataType::UInt16),
                &FillValue::new(vec![0u8; 2]),
                &CodecOptions::default(),
            )
            .unwrap()
            .into_fixed()
            .unwrap();
        assert_eq!(decoded_shard.as_ref(), shard_values.as_slice());

        // Preserves container codecs and must_understand: false, and propagates writer and parse errors.
        assert_eq!(
            explicit_codecs_json(r#"["sedona.gdal"]"#).unwrap(),
            r#"[{"name":"sedona.gdal"}]"#
        );
        assert_eq!(
            explicit_codecs_json(r#"[{"configuration":{"band":2},"name":"sedona.gdal"}]"#).unwrap(),
            r#"[{"configuration":{"band":2},"name":"sedona.gdal"}]"#
        );
        assert_eq!(
            explicit_codecs_json(r#"[{"must_understand":false,"name":"bytes"}]"#).unwrap(),
            r#"[{"configuration":{"endian":"little"},"must_understand":false,"name":"bytes"}]"#
        );
        struct FailingWriter;
        impl fmt::Write for FailingWriter {
            fn write_str(&mut self, _: &str) -> fmt::Result {
                Err(fmt::Error)
            }
        }
        assert!(write_explicit_codecs_json(r#"["bytes"]"#, &mut FailingWriter).is_err());
        for bad in [
            "not json",
            r#"{"name":"bytes"}"#,
            r#"[{"name":"bytes","extra":1}]"#,
            r#"[{"name":"bytes","configuration":{"endian":"big"},"configuration":{"endian":"little"}}]"#,
        ] {
            assert!(explicit_codecs_json(bad).is_err(), "{bad} should fail");
        }
    }

    #[test]
    fn codec_chain_cache_reuses_arc_across_threads_and_skips_errors_and_oversized_keys() {
        let key = r#"[{"name":"bytes","configuration":{"endian":"little"}},"crc32c"]"#;
        let first = get_or_parse_codec_chain(key).unwrap();
        let second = get_or_parse_codec_chain(key).unwrap();
        assert!(Arc::ptr_eq(&first, &second));

        // Concurrent lookups on a fresh key share one Arc<CodecChain>.
        let concurrent_key = r#"[{"name":"bytes","configuration":{"endian":"little"}},{"name":"gzip","configuration":{"level":5}}]"#;
        let handles: Vec<_> = (0..8)
            .map(|_| std::thread::spawn(move || get_or_parse_codec_chain(concurrent_key).unwrap()))
            .collect();
        let chains: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for chain in &chains[1..] {
            assert!(Arc::ptr_eq(&chains[0], chain));
        }

        // Errors are not cached.
        assert!(get_or_parse_codec_chain("not json").is_err());

        // Oversized valid codec JSON still parses and decodes, bypassing cache.
        let padded = format!(
            "{}[{{\"name\":\"bytes\",\"configuration\":{{\"endian\":\"little\"}}}}]",
            " ".repeat(MAX_CACHED_CODECS_LEN + 1)
        );
        let a = get_or_parse_codec_chain(&padded).unwrap();
        let b = get_or_parse_codec_chain(&padded).unwrap();
        assert!(!Arc::ptr_eq(&a, &b));
    }
}
