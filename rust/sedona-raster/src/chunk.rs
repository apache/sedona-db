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
    /// Object keys are written sorted at every level, so one codec has one
    /// spelling whether or not serde_json's `preserve_order` feature is on
    /// in the build.
    pub fn to_list_json(&self) -> String {
        codecs_json(std::slice::from_ref(self))
    }

    fn to_entry(&self) -> Value {
        let mut entry = Map::new();
        entry.insert("name".to_string(), Value::String(self.name.clone()));
        entry.insert(
            "configuration".to_string(),
            Value::Object(self.configuration.clone()),
        );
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

/// The JSON text of a codec list, as stored in the band's `codecs` column:
/// object keys sorted at every level, so equal lists have one spelling.
pub fn codecs_json(codecs: &[Codec]) -> String {
    let mut out = String::new();
    write_canonical(
        &Value::Array(codecs.iter().map(Codec::to_entry).collect()),
        &mut out,
    );
    out
}

/// The decoded buffer of a chunk that holds no data: `shape` elements of
/// `data_type`, each `fill_value` (little-endian; zero when `None`).
pub fn fill_buffer(
    shape: &[i64],
    data_type: BandDataType,
    fill_value: Option<&[u8]>,
) -> Result<Buffer, RasterError> {
    let element_size = data_type.byte_size();
    let fill = match fill_value {
        None => vec![0u8; element_size],
        Some(fill) if fill.len() == element_size => fill.to_vec(),
        Some(fill) => {
            return Err(RasterError::Invalid(format!(
                "fill value is {} bytes, but one {data_type:?} element is {element_size}",
                fill.len()
            )));
        }
    };
    let elements = shape
        .iter()
        .try_fold(1usize, |n, &d| {
            usize::try_from(d).ok().and_then(|d| n.checked_mul(d))
        })
        .filter(|&n| {
            n.checked_mul(element_size)
                .is_some_and(|b| b <= isize::MAX as usize)
        })
        .ok_or_else(|| RasterError::Invalid(format!("chunk shape {shape:?} is invalid")))?;
    Ok(Buffer::from_vec(fill.repeat(elements)))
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
fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(key.clone()).to_string());
                out.push(':');
                write_canonical(&map[key], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        scalar => out.push_str(&scalar.to_string()),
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
    let metadata: Vec<MetadataV3> = serde_json::from_str(codecs)
        .map_err(|e| RasterError::Invalid(format!("invalid codecs JSON '{codecs}': {e}")))?;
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
    #[test]
    fn codecs_json_is_canonical_and_round_trips() {
        let json = r#"[{"name":"bytes","configuration":{"endian":"little"}},"gzip"]"#;
        let codecs = super::parse_codecs(json).unwrap();
        let canonical = super::codecs_json(&codecs);
        assert_eq!(
            canonical,
            r#"[{"configuration":{"endian":"little"},"name":"bytes"},{"configuration":{},"name":"gzip"}]"#
        );
        assert_eq!(super::parse_codecs(&canonical).unwrap(), codecs);
    }

    #[test]
    fn fill_buffer_repeats_the_fill_value() {
        use sedona_schema::raster::BandDataType;
        let buf = super::fill_buffer(&[2, 3], BandDataType::UInt16, Some(&[1, 2])).unwrap();
        assert_eq!(buf.as_slice(), [1, 2].repeat(6).as_slice());
        let zeros = super::fill_buffer(&[4], BandDataType::Float32, None).unwrap();
        assert_eq!(zeros.as_slice(), [0u8; 16].as_slice());
        assert!(super::fill_buffer(&[4], BandDataType::Float32, Some(&[1])).is_err());
        assert!(super::fill_buffer(&[-1], BandDataType::UInt8, None).is_err());
    }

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
            r#"[{"configuration":{},"must_understand":false,"name":"x"}]"#
        );
        assert_eq!(
            required.to_list_json(),
            r#"[{"configuration":{},"name":"x"}]"#
        );
        assert_eq!(
            parse_container_codec(&optional.to_list_json()).unwrap(),
            optional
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
        let Value::Object(configuration) = json!({"level": 2}) else {
            unreachable!()
        };
        let codec = Codec::new("zstd", configuration);
        assert_eq!(
            codec.to_list_json(),
            r#"[{"configuration":{"level":2},"name":"zstd"}]"#
        );
        assert_eq!(parse_container_codec(&codec.to_list_json()).unwrap(), codec);
        assert_eq!(codec.config_i64("level").unwrap(), Some(2));
        assert_eq!(codec.config_i64("missing").unwrap(), None);
        assert!(codec.config_str("level").is_err());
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
        assert_eq!(
            zarr_codecs(),
            r#"[{"configuration":{},"name":"sedona.zarr"}]"#
        );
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
