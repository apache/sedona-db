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
//! Zarr v3 spec allows for codecs without configuration).

use serde_json::{Map, Value};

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

/// Codec name for bands read through the Zarr reader. `chunk.uri` is the
/// store root; the configuration carries `array` (the array path) and, for a
/// single chunk, `chunk` (its grid indices).
pub const ZARR_CODEC: &str = "sedona.zarr";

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
    /// `ETAG:<etag>` when the producer already has one.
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

    /// Check the field rules: the chunk names a `uri` or holds `inline`
    /// bytes, `offset` comes with `size`, and neither is negative.
    pub fn validate(&self) -> Result<(), RasterError> {
        if self.uri.is_none() && self.inline.is_none() {
            return Err(RasterError::Invalid(
                "band chunk has neither a uri nor inline bytes".to_string(),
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
        Ok(())
    }
}

/// One entry of a band's `codecs` list.
#[derive(Debug, Clone, PartialEq)]
pub struct Codec {
    pub name: String,
    pub configuration: Map<String, Value>,
}

impl Codec {
    /// A codec with the given name and configuration.
    pub fn new(name: &str, configuration: Map<String, Value>) -> Self {
        Self {
            name: name.to_string(),
            configuration,
        }
    }

    /// The JSON text of a codec list holding only this codec, as stored in
    /// the band's `codecs` column.
    ///
    /// Object keys are written sorted at every level, so one codec has one
    /// spelling whether or not serde_json's `preserve_order` feature is on
    /// in the build.
    pub fn to_list_json(&self) -> String {
        let mut entry = Map::new();
        entry.insert("name".to_string(), Value::String(self.name.clone()));
        entry.insert(
            "configuration".to_string(),
            Value::Object(self.configuration.clone()),
        );
        let mut out = String::new();
        write_canonical(&Value::Array(vec![Value::Object(entry)]), &mut out);
        out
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

/// Parse a `codecs` list that must hold exactly one codec, the only form a
/// band can be loaded from until standard codec pipelines are decoded in the
/// core (<https://github.com/apache/sedona-db/issues/1598>).
pub fn parse_single_codec(json: &str) -> Result<Codec, RasterError> {
    let mut codecs = parse_codecs(json)?;
    if codecs.len() != 1 {
        return Err(RasterError::Invalid(format!(
            "expected exactly one codec, got {} in '{json}'; codec pipelines are \
             not yet supported (https://github.com/apache/sedona-db/issues/1598)",
            codecs.len()
        )));
    }
    Ok(codecs.remove(0))
}

fn parse_codec_entry(entry: Value) -> Result<Codec, RasterError> {
    match entry {
        Value::String(name) => Ok(Codec {
            name,
            configuration: Map::new(),
        }),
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
            Ok(Codec {
                name,
                configuration,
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
            "[1]",
        ] {
            assert!(parse_codecs(bad).is_err(), "{bad} should not parse");
        }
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
        let codec = Codec::new(GDAL_CODEC, configuration);
        assert_eq!(
            codec.to_list_json(),
            r#"[{"configuration":{"band":2},"name":"sedona.gdal"}]"#
        );
        assert_eq!(parse_single_codec(&codec.to_list_json()).unwrap(), codec);
        assert_eq!(codec.config_i64("band").unwrap(), Some(2));
        assert_eq!(codec.config_i64("missing").unwrap(), None);
        assert!(codec.config_str("band").is_err());
        assert_eq!(gdal_codecs(2), codec.to_list_json());
    }

    #[test]
    fn parse_single_codec_rejects_pipelines() {
        assert!(parse_single_codec(r#"["bytes","zstd"]"#).is_err());
        assert!(parse_single_codec("[]").is_err());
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
    }
}
