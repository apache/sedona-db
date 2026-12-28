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

//! The stored tiles or strips of a TIFF: each one's byte range, and the Zarr
//! v3 codecs that decode it.
//!
//! GDAL does not report everything decoding a tile takes (a big-endian file
//! looks like a little-endian one), so this reads the file's first image
//! directory, the image GDAL opens, through the object store. It is an error
//! when no codec list describes the image's tiles exactly.
//!
//! What Zarr v3 has no codec for is named and configured as imagecodecs does
//! (<https://github.com/cgohlke/imagecodecs>). A codec list says what a tile
//! is, not that this build can decode it: loading a tile fails when a codec
//! it names is not registered.

use std::collections::HashMap;

use base64::{Engine, engine::general_purpose::STANDARD};
use bytes::Bytes;
use datafusion_common::{Result, exec_datafusion_err};
use object_store::{GetOptions, ObjectMeta, ObjectStore};
use sedona_raster::band_builder::MAX_BAND_DATA_LEN;
use sedona_raster::chunk::{BandChunk, ETAG_CHECKSUM_PREFIX};

/// The least that one request reads. A COG's directories follow its header,
/// so for most files the first request holds everything but large tile
/// indexes.
const READ_BYTES: u64 = 16 * 1024;

/// More fields than any directory of an image has.
const MAX_FIELDS: u64 = 4096;

/// More values than extra samples, JPEG tables or LERC parameters have.
const MAX_DETAILS: u64 = 64 * 1024;

const IMAGE_WIDTH: u64 = 256;
const IMAGE_LENGTH: u64 = 257;
const BITS_PER_SAMPLE: u64 = 258;
const COMPRESSION: u64 = 259;
const PHOTOMETRIC: u64 = 262;
const FILL_ORDER: u64 = 266;
const STRIP_OFFSETS: u64 = 273;
const SAMPLES_PER_PIXEL: u64 = 277;
const ROWS_PER_STRIP: u64 = 278;
const STRIP_BYTE_COUNTS: u64 = 279;
const PLANAR_CONFIGURATION: u64 = 284;
const T4_OPTIONS: u64 = 292;
const T6_OPTIONS: u64 = 293;
const PREDICTOR: u64 = 317;
const TILE_WIDTH: u64 = 322;
const TILE_LENGTH: u64 = 323;
const TILE_OFFSETS: u64 = 324;
const TILE_BYTE_COUNTS: u64 = 325;
const EXTRA_SAMPLES: u64 = 338;
const JPEG_TABLES: u64 = 347;
const LERC_PARAMETERS: u64 = 50674;

// Values of `COMPRESSION`.
const UNCOMPRESSED: u64 = 1;
const CCITT_RLE: u64 = 2;
const CCITT_GROUP_3: u64 = 3;
const CCITT_GROUP_4: u64 = 4;
const LZW: u64 = 5;
const JPEG: u64 = 7;
const DEFLATE: u64 = 8;
const PACKBITS: u64 = 32773;
/// Deflate, before it was standardized.
const OLD_DEFLATE: u64 = 32946;
const LERC: u64 = 34887;
const LZMA: u64 = 34925;
const ZSTD: u64 = 50000;
const WEBP: u64 = 50001;
const JPEG_XL: u64 = 50002;
/// JPEG XL, as DNG 1.7 numbers it.
const DNG_JPEG_XL: u64 = 52546;

/// The value of `PHOTOMETRIC` for luma and chroma.
const YCBCR: u64 = 6;

/// The tiles of a TIFF's first image, each a chunk of the file. A strip is a
/// tile as wide as the image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TiffTiles {
    /// The file as a URL, percent-encoded.
    pub(crate) uri: String,
    /// The `checksum` of a chunk of the file, when the store gave an etag.
    pub(crate) checksum: Option<String>,
    /// Width and height of the image.
    pub(crate) image_size: (usize, usize),
    /// Width and height of each tile.
    pub(crate) tile_size: (usize, usize),
    /// Whether tiles that cross the image's edge are stored whole, padded,
    /// as all but strips are.
    pub(crate) padded: bool,
    pub(crate) bands: usize,
    pub(crate) bits_per_sample: u64,
    /// Whether a tile holds a pixel of every band, rather than of one.
    pub(crate) interleaved: bool,
    /// The codecs of every tile. An interleaved tile decodes to
    /// `[band, y, x]`, any other to `[y, x]`.
    pub(crate) codecs: String,
    /// Offset and size of each tile, `None` for one the writer left out:
    /// row-major, and unless interleaved all of the first band's first.
    ranges: Vec<Option<(i64, i64)>>,
}

impl TiffTiles {
    /// Read the tile index of `file`, whose URL is `uri`. An error when the
    /// file is not a TIFF, no codec list describes its tiles, or one is more
    /// than a band can hold.
    pub(crate) async fn read(
        store: &dyn ObjectStore,
        file: &ObjectMeta,
        uri: String,
    ) -> Result<Self> {
        let unsupported = |reason: &str| {
            exec_datafusion_err!(
                "Cannot read '{uri}' by tile: {reason}. Read it without the 'tile' option instead"
            )
        };
        // GDAL cannot read these files either.
        let damaged = |reason: &str| exec_datafusion_err!("Cannot read '{uri}' by tile: {reason}");
        let mut reader = Reader {
            store,
            file,
            uri: &uri,
            etag: None,
            little_endian: true,
            big_tiff: false,
            parts: Vec::new(),
        };
        let fields = reader
            .first_directory()
            .await?
            .ok_or_else(|| damaged("it is not a TIFF, or is damaged"))?;
        let malformed = || unsupported("its image directory is malformed");

        let size = |tag| {
            fields
                .get(&tag)
                .and_then(|field| reader.inline_value(field))
                .and_then(|value| usize::try_from(value).ok())
                .filter(|value| (1..=i32::MAX as usize).contains(value))
        };
        let (Some(width), Some(height)) = (size(IMAGE_WIDTH), size(IMAGE_LENGTH)) else {
            return Err(malformed());
        };
        // A field with a default, which is `None` only when it is malformed.
        let value = |tag, default| match fields.get(&tag) {
            Some(field) => reader.inline_value(field),
            None => Some(default),
        };
        let padded = fields.contains_key(&TILE_WIDTH);
        let (tile_size, index_tags) = if padded {
            let tile_size = size(TILE_WIDTH).zip(size(TILE_LENGTH));
            (tile_size, [TILE_OFFSETS, TILE_BYTE_COUNTS])
        } else {
            // By default the image is one strip.
            let rows = value(ROWS_PER_STRIP, u64::MAX)
                .filter(|rows| *rows > 0)
                .map(|rows| rows.min(height as u64) as usize);
            (
                rows.map(|rows| (width, rows)),
                [STRIP_OFFSETS, STRIP_BYTE_COUNTS],
            )
        };
        let (tile_width, tile_height) = tile_size.ok_or_else(malformed)?;
        let (
            Some(bands @ 1..=0xffff),
            Some(planar @ 1..=2),
            Some(compression),
            Some(photometric),
            Some(predictor),
            Some(fill_order @ 1..=2),
            Some(t4_options),
            Some(t6_options),
        ) = (
            value(SAMPLES_PER_PIXEL, 1),
            value(PLANAR_CONFIGURATION, 1),
            value(COMPRESSION, UNCOMPRESSED),
            value(PHOTOMETRIC, 1),
            value(PREDICTOR, 1),
            value(FILL_ORDER, 1),
            value(T4_OPTIONS, 0),
            value(T6_OPTIONS, 0),
        )
        else {
            return Err(malformed());
        };
        let interleaved = planar == 1 && bands > 1;
        let bits_per_sample = match fields.get(&BITS_PER_SAMPLE) {
            Some(field) if field.count == bands => reader.values(field).await?,
            Some(_) => None,
            None => Some(vec![1]),
        };
        let Some(&[bits, ref others @ ..]) = bits_per_sample.as_deref() else {
            return Err(malformed());
        };
        if others.iter().any(|other| *other != bits) {
            return Err(unsupported("its bands have samples of different types"));
        }
        // The fields only some encodings have, empty when absent.
        let mut details = Vec::with_capacity(3);
        for (tag, needed) in [
            (EXTRA_SAMPLES, compression == LERC),
            (JPEG_TABLES, compression == JPEG),
            (LERC_PARAMETERS, compression == LERC),
        ] {
            details.push(match fields.get(&tag) {
                Some(field) if needed && field.count <= MAX_DETAILS => {
                    reader.values(field).await?.ok_or_else(malformed)?
                }
                Some(_) if needed => return Err(malformed()),
                _ => Vec::new(),
            });
        }
        let encoding = Encoding {
            compression,
            predictor,
            photometric,
            bands,
            interleaved,
            bits_per_sample: bits,
            tile_width: tile_width as u64,
            little_endian: reader.little_endian,
            reversed_bits: fill_order == 2,
            t4_options,
            t6_options,
            // 2 is unassociated alpha.
            alpha: details[0].contains(&2),
            jpeg_tables: details[1].iter().map(|byte| *byte as u8).collect(),
            lerc_compression: details[2].get(1).copied().unwrap_or(0),
        };
        let codecs = encoding.codecs().map_err(|reason| unsupported(&reason))?;

        let bands = bands as usize;
        let planes = if interleaved { 1 } else { bands };
        let tiles_across = width.div_ceil(tile_width);
        let tiles = tiles_across
            .checked_mul(height.div_ceil(tile_height))
            .and_then(|tiles| tiles.checked_mul(planes));
        let mut index = Vec::with_capacity(2);
        for tag in index_tags {
            let values = match fields.get(&tag) {
                Some(field) if Some(field.count) == tiles.map(|tiles| tiles as u64) => {
                    reader.values(field).await?
                }
                _ => None,
            };
            index.push(values.ok_or_else(|| unsupported("its tile index is malformed"))?);
        }
        let row_samples = tile_width as u128 * if interleaved { bands as u128 } else { 1 };
        let decoded_size = row_samples * tile_height as u128 * u128::from(sample_bits(bits) / 8);
        if decoded_size > MAX_BAND_DATA_LEN as u128 {
            return Err(unsupported("its tiles are over 2 GiB each"));
        }
        // Without compression, a tile of any other size is not one the codecs
        // take. Rows are padded to whole bytes.
        let is_stored_size = |tile: usize, size: u64| {
            let y = tile % (index[0].len() / planes) / tiles_across * tile_height;
            let rows = if padded {
                tile_height
            } else {
                tile_height.min(height - y)
            };
            let row_len = (row_samples * u128::from(bits)).div_ceil(8);
            compression != UNCOMPRESSED || row_len * rows as u128 == u128::from(size)
        };
        let ranges = index[0]
            .iter()
            .zip(&index[1])
            .enumerate()
            .map(|(tile, (&offset, &size))| {
                // The writer left this tile out.
                if (offset, size) == (0, 0) {
                    return Ok(None);
                }
                let in_file = offset
                    .checked_add(size)
                    .is_some_and(|end| end <= file.size.min(i64::MAX as u64));
                if !in_file {
                    return Err(damaged(&format!(
                        "its tile {tile}, {size} bytes at offset {offset}, is past the end of \
                         the file, which has {} bytes",
                        file.size
                    )));
                }
                if offset == 0 || size == 0 || !is_stored_size(tile, size) {
                    return Err(unsupported(&format!(
                        "its tile {tile} cannot be {size} bytes at offset {offset}"
                    )));
                }
                Ok(Some((offset as i64, size as i64)))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            checksum: reader
                .etag
                .map(|etag| format!("{ETAG_CHECKSUM_PREFIX}{etag}")),
            image_size: (width, height),
            tile_size: (tile_width, tile_height),
            padded,
            bands,
            bits_per_sample: bits,
            interleaved,
            codecs,
            ranges,
            uri,
        })
    }

    /// The number of tiles, counting those of every band as one.
    pub(crate) fn count(&self) -> usize {
        let planes = if self.interleaved { 1 } else { self.bands };
        self.ranges.len() / planes
    }

    /// Tile `tile` (row-major) as one chunk per band, or one for all bands
    /// when interleaved. `None` for a chunk the writer left out.
    pub(crate) fn chunks(&self, tile: usize) -> impl Iterator<Item = Option<BandChunk<'_>>> {
        self.ranges
            .iter()
            .skip(tile)
            .step_by(self.count())
            .map(|range| {
                range.map(|(offset, size)| BandChunk {
                    offset: Some(offset),
                    size: Some(size),
                    checksum: self.checksum.as_deref(),
                    ..BandChunk::whole_object(&self.uri)
                })
            })
    }
}

/// Bits of the smallest data type that holds samples of `bits` bits.
pub(crate) fn sample_bits(bits: u64) -> u64 {
    bits.next_power_of_two().max(8)
}

/// How the samples of a tile are stored.
#[derive(Debug, Clone)]
struct Encoding {
    compression: u64,
    predictor: u64,
    photometric: u64,
    bands: u64,
    interleaved: bool,
    bits_per_sample: u64,
    tile_width: u64,
    little_endian: bool,
    /// Whether the first bit of a byte is its lowest.
    reversed_bits: bool,
    t4_options: u64,
    t6_options: u64,
    /// Whether a band is unassociated alpha.
    alpha: bool,
    /// Tables shared by every JPEG tile, empty when each has its own.
    jpeg_tables: Vec<u8>,
    /// What compresses a LERC blob further: 0 nothing, 1 deflate, 2 zstd.
    lerc_compression: u64,
}

impl Encoding {
    /// The codecs of a tile, spelled as
    /// [`codecs_json`](sedona_raster::chunk::codecs_json) spells them, or why
    /// none describe it.
    fn codecs(&self) -> std::result::Result<String, String> {
        let bits = self.bits_per_sample;
        // GDAL returns the stored samples of gray, RGB and palette images.
        // Of the others it converts some, and only JPEG's YCbCr has a codec.
        match self.photometric {
            0..=3 => {}
            YCBCR if self.compression == JPEG && self.interleaved => {}
            5 => return Err("it is a CMYK image".into()),
            YCBCR => return Err("it is a YCbCr image other than interleaved JPEG".into()),
            8..=10 => return Err("it is a CIELab image".into()),
            other => return Err(format!("its photometric interpretation is {other}")),
        }
        if !matches!(bits, 1..=32 | 64) {
            return Err(format!("its samples have {bits} bits"));
        }
        let packed = sample_bits(bits) != bits;
        // Libtiff swaps the bytes of these, though packed samples have no
        // byte order.
        if bits == 24 && !self.little_endian {
            return Err("its samples are big-endian and have 24 bits".into());
        }
        // The codec for this takes the samples, not compressed or packed bytes.
        if self.reversed_bits && (packed || self.compression != UNCOMPRESSED) {
            return Err("its bits are reversed, in tiles that are compressed or packed".into());
        }

        let mut codecs: Vec<String> = Vec::with_capacity(4);
        if self.interleaved {
            // Stored `[y, x, band]`, which is what the codecs after this see.
            codecs.push(r#"{"configuration":{"order":[1,2,0]},"name":"transpose"}"#.into());
        }
        // Whether libtiff applies the predictor, which it otherwise ignores.
        let (compression, predicted) = match self.compression {
            UNCOMPRESSED => (None, false),
            PACKBITS => (
                Some(r#"{"configuration":{},"name":"imagecodecs_packbits"}"#),
                false,
            ),
            LZW => (
                Some(r#"{"configuration":{},"name":"imagecodecs_lzw"}"#),
                true,
            ),
            LZMA => (
                Some(r#"{"configuration":{},"name":"imagecodecs_lzma"}"#),
                true,
            ),
            DEFLATE | OLD_DEFLATE => (
                Some(r#"{"configuration":{"level":6},"name":"numcodecs.zlib"}"#),
                true,
            ),
            ZSTD => (
                Some(r#"{"configuration":{"checksum":false,"level":3},"name":"zstd"}"#),
                true,
            ),
            _ => {
                codecs.push(self.image_codec()?);
                return Ok(format!("[{}]", codecs.join(",")));
            }
        };
        // Samples are predicted from the pixel to their left.
        let (axis, row_samples) = if self.interleaved {
            (-2, self.tile_width * self.bands)
        } else {
            (-1, self.tile_width)
        };
        let endian = if self.little_endian || bits == 8 {
            "little"
        } else {
            "big"
        };
        let bytes = format!(r#"{{"configuration":{{"endian":"{endian}"}},"name":"bytes"}}"#);
        match if predicted { self.predictor } else { 1 } {
            1 if packed => codecs.push(format!(
                r#"{{"configuration":{{"bitspersample":{bits},"runlen":{row_samples}}},"name":"imagecodecs_packints"}}"#
            )),
            1 => {
                if self.reversed_bits {
                    codecs.push(r#"{"configuration":{},"name":"imagecodecs_bitorder"}"#.into());
                }
                codecs.push(bytes);
            }
            2 if !packed => {
                codecs.push(format!(
                    r#"{{"configuration":{{"axis":{axis},"dist":1}},"name":"imagecodecs_delta"}}"#
                ));
                codecs.push(bytes);
            }
            // This one is stored the same in either byte order.
            3 if !packed => codecs.push(format!(
                r#"{{"configuration":{{"axis":{axis},"dist":1}},"name":"imagecodecs_floatpred"}}"#
            )),
            other => return Err(format!("it has predictor {other} on {bits}-bit samples")),
        }
        codecs.extend(compression.map(String::from));
        Ok(format!("[{}]", codecs.join(",")))
    }

    /// The codec of a compression that encodes samples rather than bytes.
    fn image_codec(&self) -> std::result::Result<String, String> {
        let bits = self.bits_per_sample;
        let (name, configuration) = match self.compression {
            CCITT_RLE | CCITT_GROUP_3 | CCITT_GROUP_4 if bits != 1 || self.interleaved => {
                return Err("it has CCITT tiles of more than one bit per pixel".into());
            }
            CCITT_RLE => ("ccittrle", String::new()),
            // 1 is two-dimensional coding and 4 is padded line ends.
            CCITT_GROUP_3 if self.t4_options & !5 == 0 => {
                ("ccittfax3", format!(r#""t4options":{}"#, self.t4_options))
            }
            CCITT_GROUP_4 if self.t6_options == 0 => ("ccittfax4", String::new()),
            CCITT_GROUP_3 | CCITT_GROUP_4 => {
                return Err("its CCITT tiles have uncompressed parts".into());
            }
            6 => return Err("it has old-style JPEG tiles".into()),
            JPEG => ("jpeg", self.jpeg_configuration()?),
            LERC if self.interleaved && self.alpha => {
                return Err("its LERC tiles have alpha, which they keep as a mask".into());
            }
            // Its samples are swapped before LERC encodes them as numbers.
            LERC if !self.little_endian && bits > 8 => {
                return Err("its LERC tiles have big-endian samples".into());
            }
            LERC if matches!(bits, 8 | 16 | 32 | 64) => match self.lerc_compression {
                0 => ("lerc", String::new()),
                1 => ("lerc", r#""compression":"deflate""#.into()),
                2 => ("lerc", r#""compression":"zstd""#.into()),
                other => return Err(format!("its LERC tiles have compression {other}")),
            },
            WEBP if self.interleaved && bits == 8 && matches!(self.bands, 3 | 4) => {
                ("webp", format!(r#""hasalpha":{}"#, self.bands == 4))
            }
            JPEG_XL | DNG_JPEG_XL if matches!(bits, 8 | 16 | 32) => ("jpegxl", String::new()),
            other => {
                return Err(format!(
                    "it has {bits}-bit samples with compression {other}"
                ));
            }
        };
        Ok(format!(
            r#"{{"configuration":{{{configuration}}},"name":"imagecodecs_{name}"}}"#
        ))
    }

    /// The configuration of a JPEG tile's codec. Its Huffman and quantization
    /// tables may be in the directory rather than in the tile.
    fn jpeg_configuration(&self) -> std::result::Result<String, String> {
        if self.bits_per_sample != 8 {
            return Err(format!("it has {}-bit JPEG tiles", self.bits_per_sample));
        }
        let colorspace = match (self.interleaved, self.bands, self.photometric) {
            // GDAL returns YCbCr pixels as RGB.
            (true, 3, YCBCR) => r#""colorspace_data":"RGB","colorspace_jpeg":"YCbCr""#,
            (true, 3, _) => r#""colorspace_jpeg":"RGB""#,
            (true, 2 | 4, 0..=3) => r#""colorspace_data":"UNKNOWN","colorspace_jpeg":"UNKNOWN""#,
            (false, _, _) => r#""colorspace_jpeg":"GRAYSCALE""#,
            _ => return Err(format!("it has JPEG tiles of {} bands", self.bands)),
        };
        Ok(if self.jpeg_tables.is_empty() {
            colorspace.into()
        } else {
            format!(
                r#"{colorspace},"tables":"{}""#,
                STANDARD.encode(&self.jpeg_tables)
            )
        })
    }
}

/// One field of a directory.
struct Field {
    kind: u64,
    count: u64,
    /// The field's values when they fit, else the offset they are at.
    value: Bytes,
}

/// Reads parts of a TIFF, all of one version of it.
struct Reader<'a> {
    store: &'a dyn ObjectStore,
    file: &'a ObjectMeta,
    uri: &'a str,
    etag: Option<String>,
    little_endian: bool,
    big_tiff: bool,
    /// What has been read, with the offset each part starts at.
    parts: Vec<(u64, Bytes)>,
}

impl Reader<'_> {
    /// `len` bytes at `offset`, which it is an error for the file not to have.
    async fn bytes(&mut self, offset: u64, len: u64) -> Result<Bytes> {
        let truncated = || {
            exec_datafusion_err!(
                "Cannot read '{}' by tile: it refers to {len} bytes at offset {offset}, past the \
                 end of the file, which has {} bytes",
                self.uri,
                self.file.size
            )
        };
        let end = offset
            .checked_add(len)
            .filter(|end| *end <= self.file.size)
            .ok_or_else(truncated)?;
        for (start, part) in &self.parts {
            if *start <= offset && end <= start + part.len() as u64 {
                let at = (offset - start) as usize;
                return Ok(part.slice(at..at + len as usize));
            }
        }
        let options = GetOptions::default()
            .with_if_match(self.etag.clone())
            .with_range(Some(
                offset..end.max(offset.saturating_add(READ_BYTES).min(self.file.size)),
            ));
        let result = self.store.get_opts(&self.file.location, options).await?;
        if self.etag.is_none() {
            // A weak etag never satisfies `If-Match`.
            self.etag = result
                .meta
                .e_tag
                .clone()
                .filter(|etag| !etag.starts_with("W/"));
        }
        let part = result.bytes().await?;
        if (part.len() as u64) < len {
            return Err(truncated());
        }
        let wanted = part.slice(..len as usize);
        self.parts.push((offset, part));
        Ok(wanted)
    }

    fn uint(&self, bytes: &[u8]) -> u64 {
        let fold = |value: u64, byte: &u8| (value << 8) | u64::from(*byte);
        if self.little_endian {
            bytes.iter().rev().fold(0, fold)
        } else {
            bytes.iter().fold(0, fold)
        }
    }

    /// The fields of the file's first directory by tag, or `None` when the
    /// file is not a TIFF.
    async fn first_directory(&mut self) -> Result<Option<HashMap<u64, Field>>> {
        if self.file.size < 8 {
            return Ok(None);
        }
        let header = self.bytes(0, 8).await?;
        self.little_endian = match &header[..2] {
            b"II" => true,
            b"MM" => false,
            _ => return Ok(None),
        };
        self.big_tiff = match self.uint(&header[2..4]) {
            42 => false,
            43 => true,
            _ => return Ok(None),
        };
        let (offset, count_len, field_len) = if self.big_tiff {
            (self.bytes(8, 8).await?, 8, 20)
        } else {
            (header.slice(4..), 2, 12)
        };
        let offset = self.uint(&offset);
        let count = self.bytes(offset, count_len).await?;
        let count = self.uint(&count);
        if !(1..=MAX_FIELDS).contains(&count) {
            return Ok(None);
        }
        let fields = self.bytes(offset + count_len, count * field_len).await?;
        let field_len = field_len as usize;
        // A field is its tag (2 bytes), its type (2), its number of values,
        // and its values or their offset.
        let value_at = if self.big_tiff { 12 } else { 8 };
        // Of a repeated tag, libtiff takes the first field.
        Ok(Some(
            (0..fields.len())
                .step_by(field_len)
                .rev()
                .map(|at| fields.slice(at..at + field_len))
                .map(|field| {
                    (
                        self.uint(&field[..2]),
                        Field {
                            kind: self.uint(&field[2..4]),
                            count: self.uint(&field[4..value_at]),
                            value: field.slice(value_at..),
                        },
                    )
                })
                .collect(),
        ))
    }

    /// The one value of `field`, or `None` when it is not one integer.
    fn inline_value(&self, field: &Field) -> Option<u64> {
        let value = field.value.get(..value_len(field.kind)?)?;
        (field.count == 1).then(|| self.uint(value))
    }

    /// Every value of `field`, or `None` when they are not integers.
    async fn values(&mut self, field: &Field) -> Result<Option<Vec<u64>>> {
        let Some(value_len) = value_len(field.kind) else {
            return Ok(None);
        };
        let Some(len) = field.count.checked_mul(value_len as u64) else {
            return Ok(None);
        };
        let bytes = if len <= field.value.len() as u64 {
            field.value.slice(..len as usize)
        } else {
            self.bytes(self.uint(&field.value), len).await?
        };
        Ok(Some(
            bytes
                .chunks_exact(value_len)
                .map(|value| self.uint(value))
                .collect(),
        ))
    }
}

/// Bytes of one value of a field type: UNDEFINED, SHORT, LONG or LONG8.
fn value_len(kind: u64) -> Option<usize> {
    match kind {
        7 => Some(1),
        3 => Some(2),
        4 => Some(4),
        16 => Some(8),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use object_store::{ObjectStoreExt, memory::InMemory, path::Path};
    use sedona_gdal::raster::types::Buffer as GdalBuffer;
    use sedona_raster::chunk::{codecs_json, parse_codecs};

    use crate::gdal_common::with_gdal;

    /// The bytes of a 32x32 image of two bands in 16x16 tiles, uncompressed.
    fn tiled_tiff(options: &[&str]) -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.tif");
        with_gdal(|gdal| {
            let options: Vec<_> = ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=16"]
                .iter()
                .chain(options)
                .copied()
                .collect();
            let dataset = gdal
                .get_driver_by_name("MEM")
                .unwrap()
                .create_with_band_type::<u16>("", 32, 32, 2)
                .unwrap();
            for band in [1, 2] {
                let pixels = (0..1024u16).map(|i| i * band as u16).collect::<Vec<_>>();
                dataset
                    .rasterband(band)
                    .unwrap()
                    .write((0, 0), (32, 32), &mut GdalBuffer::new((32, 32), pixels))
                    .unwrap();
            }
            let driver = gdal.get_driver_by_name("GTiff").unwrap();
            dataset
                .create_copy(&driver, path.to_str().unwrap(), &options)
                .unwrap();
            Ok(())
        })
        .unwrap();
        std::fs::read(path).unwrap()
    }

    async fn read_tiles(bytes: Vec<u8>) -> Result<TiffTiles> {
        let store = InMemory::new();
        let path = Path::from("t.tif");
        store.put(&path, bytes.into()).await.unwrap();
        let file = store.head(&path).await.unwrap();
        TiffTiles::read(&store, &file, "memory:///t.tif".to_string()).await
    }

    #[tokio::test]
    async fn indexes_tiles_in_either_byte_order_and_tiff_version() {
        for (endianness, endian) in [("ENDIANNESS=LITTLE", "little"), ("ENDIANNESS=BIG", "big")] {
            for version in ["BIGTIFF=NO", "BIGTIFF=YES"] {
                let bytes = tiled_tiff(&[endianness, version, "INTERLEAVE=BAND"]);
                let tiles = read_tiles(bytes.clone()).await.unwrap();
                assert_eq!(tiles.image_size, (32, 32));
                assert_eq!(tiles.tile_size, (16, 16));
                assert_eq!((tiles.bands, tiles.bits_per_sample), (2, 16));
                assert_eq!(
                    tiles.codecs,
                    format!(r#"[{{"configuration":{{"endian":"{endian}"}},"name":"bytes"}}]"#)
                );
                assert!(tiles.checksum.as_deref().unwrap().starts_with("ETAG:"));

                // Tile 3 starts at pixel (16, 16): 528, and 1056 in band 2.
                let chunks: Vec<_> = tiles.chunks(3).map(Option::unwrap).collect();
                assert_eq!(chunks.len(), 2);
                for (chunk, expected) in chunks.iter().zip([528u16, 1056]) {
                    assert_eq!(chunk.size, Some(512));
                    let at = chunk.offset.unwrap() as usize;
                    let expected = if endian == "big" {
                        expected.to_be_bytes()
                    } else {
                        expected.to_le_bytes()
                    };
                    assert_eq!(bytes[at..at + 2], expected);
                }
            }
        }
    }

    #[tokio::test]
    async fn an_interleaved_tile_is_one_chunk() {
        let bytes = tiled_tiff(&["INTERLEAVE=PIXEL"]);
        let tiles = read_tiles(bytes).await.unwrap();
        assert!(tiles.interleaved);
        let chunks: Vec<_> = tiles.chunks(0).map(Option::unwrap).collect();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].size, Some(1024));
        assert_eq!(chunks[0].uri, Some("memory:///t.tif"));
    }

    #[tokio::test]
    async fn damaged_files_are_errors() {
        for bytes in [&b""[..], b"\x89PNG\r\n\x1a\n"] {
            let error = read_tiles(bytes.to_vec()).await.unwrap_err().to_string();
            assert!(error.contains("it is not a TIFF"), "{error}");
            assert!(!error.contains("without the 'tile' option"), "{error}");
        }
        for version in ["BIGTIFF=NO", "BIGTIFF=YES"] {
            let bytes = tiled_tiff(&[version]);
            for len in 0..400 {
                let result = read_tiles(bytes[..len].to_vec()).await;
                let error = result.unwrap_err().to_string();
                assert!(!error.contains("without the 'tile' option"), "{error}");
            }
            let result = read_tiles(bytes[..bytes.len() - 1].to_vec()).await;
            let error = result.unwrap_err().to_string();
            assert!(error.contains("past the end of the file"), "{error}");
            assert!(!error.contains("without the 'tile' option"), "{error}");
            // Whatever these read as, they do not panic.
            for at in 0..400 {
                for value in [0, 0x7f, 0xff] {
                    let mut damaged = bytes.clone();
                    damaged[at] = value;
                    let _ = read_tiles(damaged).await;
                }
            }
        }
    }

    /// Where the value of the little-endian field `tag` is in `bytes`.
    fn value_of(bytes: &[u8], tag: u16) -> usize {
        let directory = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        (directory + 2..)
            .step_by(12)
            .find(|at| bytes[*at..at + 2] == tag.to_le_bytes())
            .unwrap()
            + 8
    }

    #[tokio::test]
    async fn only_a_tile_without_offset_and_size_is_left_out() {
        let bytes = tiled_tiff(&["INTERLEAVE=PIXEL"]);
        let index = |tag| {
            let at = value_of(&bytes, tag);
            u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
        };
        // Offsets have 4 bytes, sizes 2.
        let (offset, size) = (index(324), index(325));

        let mut left_out = bytes.clone();
        left_out[offset..offset + 4].fill(0);
        left_out[size..size + 2].fill(0);
        let tiles = read_tiles(left_out).await.unwrap();
        assert!(tiles.chunks(0).all(|chunk| chunk.is_none()));
        assert!(tiles.chunks(1).all(|chunk| chunk.is_some()));

        for zeroed in [offset..offset + 4, size..size + 2] {
            let mut malformed = bytes.clone();
            malformed[zeroed].fill(0);
            let error = read_tiles(malformed).await.unwrap_err().to_string();
            assert!(error.contains("its tile 0 cannot be"), "{error}");
            assert!(error.contains("without the 'tile' option"), "{error}");
        }
    }

    #[tokio::test]
    async fn the_first_of_repeated_fields_counts() {
        let mut bytes = tiled_tiff(&["INTERLEAVE=PIXEL"]);
        // Make the field after ImageLength, BitsPerSample, a second one.
        let length = value_of(&bytes, 257) - 8;
        let mut repeated = bytes[length..length + 12].to_vec();
        repeated[8] = 16;
        let bits = bytes[length + 12..length + 24].to_vec();
        assert_eq!(bits[..2], 258u16.to_le_bytes());
        // PlanarConfiguration has its default here, so its field can go.
        let planar = value_of(&bytes, 284) - 8;
        bytes.copy_within(length + 12..planar, length + 24);
        bytes[length + 12..length + 24].copy_from_slice(&repeated);
        assert_eq!(read_tiles(bytes).await.unwrap().image_size, (32, 32));
    }

    #[test]
    fn codecs_describe_the_encoding_in_the_canonical_spelling() {
        let interleaved = Encoding {
            compression: DEFLATE,
            predictor: 2,
            photometric: 2,
            bands: 3,
            interleaved: true,
            bits_per_sample: 16,
            tile_width: 64,
            little_endian: false,
            reversed_bits: false,
            t4_options: 0,
            t6_options: 0,
            alpha: false,
            jpeg_tables: Vec::new(),
            lerc_compression: 0,
        };
        let jpeg = Encoding {
            compression: JPEG,
            photometric: YCBCR,
            bits_per_sample: 8,
            jpeg_tables: vec![0xff, 0xd8, 0xff, 0xd9],
            ..interleaved.clone()
        };
        for (encoding, expected) in [
            (
                interleaved.clone(),
                r#"[{"configuration":{"order":[1,2,0]},"name":"transpose"},{"configuration":{"axis":-2,"dist":1},"name":"imagecodecs_delta"},{"configuration":{"endian":"big"},"name":"bytes"},{"configuration":{"level":6},"name":"numcodecs.zlib"}]"#,
            ),
            (
                Encoding {
                    compression: ZSTD,
                    predictor: 3,
                    interleaved: false,
                    ..interleaved.clone()
                },
                r#"[{"configuration":{"axis":-1,"dist":1},"name":"imagecodecs_floatpred"},{"configuration":{"checksum":false,"level":3},"name":"zstd"}]"#,
            ),
            (
                Encoding {
                    compression: LZW,
                    predictor: 1,
                    interleaved: false,
                    bits_per_sample: 8,
                    ..interleaved.clone()
                },
                r#"[{"configuration":{"endian":"little"},"name":"bytes"},{"configuration":{},"name":"imagecodecs_lzw"}]"#,
            ),
            (
                jpeg.clone(),
                r#"[{"configuration":{"order":[1,2,0]},"name":"transpose"},{"configuration":{"colorspace_data":"RGB","colorspace_jpeg":"YCbCr","tables":"/9j/2Q=="},"name":"imagecodecs_jpeg"}]"#,
            ),
            (
                Encoding {
                    compression: LERC,
                    interleaved: false,
                    little_endian: true,
                    lerc_compression: 2,
                    ..interleaved.clone()
                },
                r#"[{"configuration":{"compression":"zstd"},"name":"imagecodecs_lerc"}]"#,
            ),
            (
                Encoding {
                    bands: 4,
                    photometric: 2,
                    jpeg_tables: Vec::new(),
                    ..jpeg.clone()
                },
                r#"[{"configuration":{"order":[1,2,0]},"name":"transpose"},{"configuration":{"colorspace_data":"UNKNOWN","colorspace_jpeg":"UNKNOWN"},"name":"imagecodecs_jpeg"}]"#,
            ),
            // Libtiff ignores the predictor here.
            (
                Encoding {
                    compression: PACKBITS,
                    interleaved: false,
                    ..interleaved.clone()
                },
                r#"[{"configuration":{"endian":"big"},"name":"bytes"},{"configuration":{},"name":"imagecodecs_packbits"}]"#,
            ),
            (
                Encoding {
                    compression: LZMA,
                    predictor: 1,
                    bits_per_sample: 12,
                    ..interleaved.clone()
                },
                r#"[{"configuration":{"order":[1,2,0]},"name":"transpose"},{"configuration":{"bitspersample":12,"runlen":192},"name":"imagecodecs_packints"},{"configuration":{},"name":"imagecodecs_lzma"}]"#,
            ),
            (
                Encoding {
                    compression: UNCOMPRESSED,
                    interleaved: false,
                    reversed_bits: true,
                    ..interleaved.clone()
                },
                r#"[{"configuration":{},"name":"imagecodecs_bitorder"},{"configuration":{"endian":"big"},"name":"bytes"}]"#,
            ),
            (
                Encoding {
                    compression: CCITT_GROUP_3,
                    bands: 1,
                    interleaved: false,
                    bits_per_sample: 1,
                    t4_options: 5,
                    ..interleaved.clone()
                },
                r#"[{"configuration":{"t4options":5},"name":"imagecodecs_ccittfax3"}]"#,
            ),
            (
                Encoding {
                    compression: WEBP,
                    bands: 4,
                    bits_per_sample: 8,
                    ..interleaved.clone()
                },
                r#"[{"configuration":{"order":[1,2,0]},"name":"transpose"},{"configuration":{"hasalpha":true},"name":"imagecodecs_webp"}]"#,
            ),
            (
                Encoding {
                    compression: JPEG_XL,
                    interleaved: false,
                    ..interleaved.clone()
                },
                r#"[{"configuration":{},"name":"imagecodecs_jpegxl"}]"#,
            ),
        ] {
            let codecs = encoding.codecs().unwrap();
            assert_eq!(codecs, expected);
            assert_eq!(codecs, codecs_json(&parse_codecs(&codecs).unwrap()));
        }

        for (undescribed, reason) in [
            (
                Encoding {
                    photometric: 5,
                    ..interleaved.clone()
                },
                "CMYK",
            ),
            (
                Encoding {
                    photometric: YCBCR,
                    ..interleaved.clone()
                },
                "YCbCr",
            ),
            (
                Encoding {
                    photometric: 8,
                    ..interleaved.clone()
                },
                "CIELab",
            ),
            (
                Encoding {
                    compression: 6,
                    ..interleaved.clone()
                },
                "old-style JPEG",
            ),
            (
                Encoding {
                    compression: 34892,
                    ..interleaved.clone()
                },
                "compression 34892",
            ),
            (
                Encoding {
                    compression: LERC,
                    little_endian: true,
                    alpha: true,
                    ..interleaved.clone()
                },
                "LERC tiles have alpha",
            ),
            (
                Encoding {
                    compression: LERC,
                    ..interleaved.clone()
                },
                "LERC tiles have big-endian samples",
            ),
            (
                Encoding {
                    bits_per_sample: 12,
                    ..interleaved.clone()
                },
                "predictor 2 on 12-bit samples",
            ),
            (
                Encoding {
                    bits_per_sample: 24,
                    ..interleaved.clone()
                },
                "24 bits",
            ),
            (
                Encoding {
                    reversed_bits: true,
                    ..interleaved
                },
                "bits are reversed",
            ),
        ] {
            let error = undescribed.codecs().unwrap_err();
            assert!(error.contains(reason), "{error}");
        }
    }
}
