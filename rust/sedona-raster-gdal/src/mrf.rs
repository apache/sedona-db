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

//! The tiles of an MRF (GDAL's [Meta Raster Format]) as chunk references.
//!
//! An MRF is an XML header, an index holding each tile's byte range, and a
//! data file of the encoded tiles. [`MrfTiles`] reads the header and the
//! full-resolution part of the index, once per file, and builds one raster
//! per tile whose chunks are byte ranges of the data file, with the Zarr v3
//! codecs that decode them. The header is parsed here rather than by GDAL,
//! which does not report the file names and is often built without the driver.
//!
//! [Meta Raster Format]: https://gdal.org/en/stable/drivers/raster/marfa.html

use std::collections::HashMap;
use std::ops::Range;

use arrow_array::StructArray;
use datafusion_common::{DataFusionError, Result, exec_datafusion_err, exec_err};
use datafusion_common_runtime::SpawnedTask;
use object_store::{ObjectStore, ObjectStoreExt, path::Path};
use quick_xml::escape::{escape, unescape};
use quick_xml::events::Event;
use sedona_raster::builder::{RasterBuilder, StartBandArgs};
use sedona_raster::chunk::{BandChunk, Codec, codecs_json};
use sedona_raster::geo_transform::{GeoTransform, GeoTransformEx};
use sedona_raster::traits::nodata_f64_to_bytes;
use sedona_raster::view_entries::{ViewEntries, ViewEntry};
use sedona_schema::raster::BandDataType;
use serde_json::{Map, Value, json};

use crate::gdal_common::{convert_gdal_err, object_url, with_gdal};
use crate::utils::Grid;

/// Bytes of one index record: a big-endian offset and size.
const INDEX_RECORD_BYTES: usize = 16;

/// Bytes a header may have. They are normally a few thousand.
const MAX_HEADER_BYTES: u64 = 1 << 20;

/// Bands GDAL opens a file with, unless configured otherwise.
const MAX_BANDS: usize = 65536;

/// Bytes a decoded page may have, as in GDAL.
const MAX_PAGE_BYTES: usize = i32::MAX as usize;

/// The header values that are used, by dotted path.
const HEADER_PATHS: [&str; 22] = [
    "mrf_meta",
    "mrf_meta.cachedsource.source",
    "mrf_meta.raster.size.x",
    "mrf_meta.raster.size.y",
    "mrf_meta.raster.size.z",
    "mrf_meta.raster.size.c",
    "mrf_meta.raster.pagesize.x",
    "mrf_meta.raster.pagesize.y",
    "mrf_meta.raster.pagesize.c",
    "mrf_meta.raster.compression",
    "mrf_meta.raster.datatype",
    "mrf_meta.raster.datavalues.nodata",
    "mrf_meta.raster.netbyteorder",
    "mrf_meta.raster.datafile",
    "mrf_meta.raster.indexfile",
    "mrf_meta.raster.indexfile.offset",
    "mrf_meta.geotags.boundingbox.minx",
    "mrf_meta.geotags.boundingbox.miny",
    "mrf_meta.geotags.boundingbox.maxx",
    "mrf_meta.geotags.boundingbox.maxy",
    "mrf_meta.geotags.projection",
    "mrf_meta.options",
];

/// The values of an MRF header at [`HEADER_PATHS`]. As in GDAL, an attribute
/// and a child element are the same thing, names ignore case, and the first
/// of several wins.
struct HeaderValues(HashMap<&'static str, String>);

impl HeaderValues {
    fn parse(xml: &str) -> Result<Self> {
        let invalid = |e: String| exec_datafusion_err!("its header is not valid: {e}");
        let known = |path: &str| HEADER_PATHS.into_iter().find(|known| *known == path);
        let mut values = HashMap::new();
        // Each open element's path and its text so far, still escaped. The
        // path is `None` for an element that holds nothing used.
        let mut open: Vec<(Option<String>, String)> = Vec::new();
        let mut reader = quick_xml::Reader::from_str(xml);
        loop {
            let event = reader.read_event().map_err(|e| invalid(e.to_string()))?;
            let empty = matches!(event, Event::Empty(_));
            let text = match event {
                Event::Start(element) | Event::Empty(element) => {
                    let name = String::from_utf8_lossy(element.name().as_ref()).to_lowercase();
                    let path = match open.last() {
                        Some((parent, _)) => parent.as_ref().map(|p| format!("{p}.{name}")),
                        None => Some(name),
                    };
                    let path = path.filter(|path| {
                        HEADER_PATHS.iter().any(|known| {
                            known
                                .strip_prefix(path.as_str())
                                .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
                        })
                    });
                    for attribute in element.attributes() {
                        let attribute = attribute.map_err(|e| invalid(e.to_string()))?;
                        let Some(path) = &path else { continue };
                        let key = String::from_utf8_lossy(attribute.key.as_ref()).to_lowercase();
                        if let Some(path) = known(&format!("{path}.{key}")) {
                            let value = String::from_utf8_lossy(&attribute.value);
                            let value = unescape(&value).map_err(|e| invalid(e.to_string()))?;
                            values.entry(path).or_insert(value.into_owned());
                        }
                    }
                    if !empty {
                        open.push((path, String::new()));
                    }
                    continue;
                }
                Event::End(_) => {
                    let closed = open.pop();
                    if let Some((Some(path), content)) = closed
                        && let Some(path) = known(&path)
                    {
                        let content = unescape(&content).map_err(|e| invalid(e.to_string()))?;
                        values.entry(path).or_insert(content.trim().to_string());
                    }
                    continue;
                }
                Event::Text(text) => String::from_utf8_lossy(&text).into_owned(),
                Event::CData(text) => escape(String::from_utf8_lossy(&text)).into_owned(),
                Event::GeneralRef(name) => format!("&{};", String::from_utf8_lossy(&name)),
                Event::Eof => break,
                _ => continue,
            };
            if let Some((Some(_), content)) = open.last_mut() {
                content.push_str(&text);
            }
        }
        if !open.is_empty() || !values.contains_key("mrf_meta") {
            return Err(invalid("it is not an MRF_META element".to_string()));
        }
        Ok(Self(values))
    }

    /// The value at `path` within `MRF_META`, `None` when missing or empty.
    fn get(&self, path: &str) -> Option<&str> {
        let path = format!("mrf_meta.{path}");
        debug_assert!(HEADER_PATHS.contains(&path.as_str()), "{path}");
        self.0
            .get(path.as_str())
            .map(String::as_str)
            .filter(|value| !value.is_empty())
    }

    fn get_number<T: std::str::FromStr>(&self, path: &str) -> Result<Option<T>> {
        self.get(path)
            .map(|value| {
                value.trim().parse().map_err(|_| {
                    exec_datafusion_err!("its header is not valid: {path} is '{value}'")
                })
            })
            .transpose()
    }
}

/// An MRF's full-resolution image, and how its tiles are encoded.
#[derive(Debug)]
struct MrfHeader {
    width: usize,
    height: usize,
    bands: usize,
    page_width: usize,
    page_height: usize,
    /// Whether a tile holds every band, `[y, x, band]`, or just one.
    interleaved: bool,
    data_type: BandDataType,
    /// Each band's nodata value.
    nodata: Vec<Option<Vec<u8>>>,
    transform: GeoTransform,
    /// The CRS as written: WKT or an EPSG code.
    projection: Option<String>,
    codecs: String,
    data_file: Path,
    index_file: Path,
    index_offset: u64,
}

impl MrfHeader {
    /// Parse the header at `location`, which its file names are relative to.
    fn parse(xml: &str, location: &Path) -> Result<Self> {
        let header = HeaderValues::parse(xml)?;
        if header.get("cachedsource.source").is_some() {
            return exec_err!(
                "it is a cache of another raster (CachedSource), whose tiles may not be stored yet"
            );
        }
        if header.get_number("raster.size.z")?.unwrap_or(1) != 1 {
            return exec_err!("it has a third dimension (Size z), which is not supported");
        }
        // Everything is an i32 in GDAL, which keeps the products below small.
        let size = |path: &str, default: Option<usize>| {
            header
                .get_number(path)?
                .or(default)
                .filter(|size| (1..=i32::MAX as usize).contains(size))
                .ok_or_else(|| exec_datafusion_err!("its header has no positive {path}"))
        };
        let width = size("raster.size.x", None)?;
        let height = size("raster.size.y", None)?;
        let bands = size("raster.size.c", Some(1))?;
        if bands > MAX_BANDS {
            return exec_err!("it has {bands} bands; at most {MAX_BANDS} are supported");
        }
        let page_width = size("raster.pagesize.x", Some(width.min(512)))?;
        let page_height = size("raster.pagesize.y", Some(height.min(512)))?;
        let page_bands = size("raster.pagesize.c", Some(bands))?;
        if page_bands != 1 && page_bands != bands {
            return exec_err!("its tiles hold {page_bands} of its {bands} bands");
        }
        let interleaved = page_bands > 1;

        let data_type = header.get("raster.datatype").unwrap_or("Byte");
        let data_type = match data_type.to_lowercase().as_str() {
            "byte" | "uint8" => BandDataType::UInt8,
            "int8" => BandDataType::Int8,
            "uint16" => BandDataType::UInt16,
            "int16" => BandDataType::Int16,
            "uint32" => BandDataType::UInt32,
            "int32" => BandDataType::Int32,
            "uint64" => BandDataType::UInt64,
            "int64" => BandDataType::Int64,
            "float32" => BandDataType::Float32,
            "float64" => BandDataType::Float64,
            _ => return exec_err!("its data type '{data_type}' is not supported"),
        };
        // The product of three i32 and a type's size fits in 128 bits.
        let page_bytes = [page_width, page_height, page_bands, data_type.byte_size()]
            .map(|n| n as u128)
            .iter()
            .product::<u128>();
        if page_bytes > MAX_PAGE_BYTES as u128 {
            return exec_err!("its tiles of {page_bytes} bytes are too large");
        }
        // One value for all the bands, or a list whose first value stands in
        // for any it lacks.
        let nodata = header
            .get("raster.datavalues.nodata")
            .unwrap_or_default()
            .split_whitespace()
            .map(|value| {
                let value: f64 = value
                    .parse()
                    .map_err(|_| exec_datafusion_err!("its nodata '{value}' is not a number"))?;
                // As for other GDAL formats, a value no pixel can hold is none.
                Ok(nodata_f64_to_bytes(value, &data_type).ok())
            })
            .collect::<Result<Vec<_>>>()?;
        let nodata: Vec<_> = (0..bands)
            .map(|band| nodata.get(band).or(nodata.first()).cloned().flatten())
            .collect();
        if interleaved && nodata.iter().any(|band| *band != nodata[0]) {
            return exec_err!("its bands share tiles but have different nodata values");
        }

        let bound = |edge: &str| {
            header
                .get_number::<f64>(&format!("geotags.boundingbox.{edge}"))?
                .ok_or_else(|| exec_datafusion_err!("its header has no BoundingBox {edge}"))
        };
        let (min_x, min_y) = (bound("minx")?, bound("miny")?);
        let (max_x, max_y) = (bound("maxx")?, bound("maxy")?);
        let transform = [
            min_x,
            (max_x - min_x) / width as f64,
            0.0,
            max_y,
            0.0,
            (min_y - max_y) / height as f64,
        ];
        if transform.iter().any(|value| !value.is_finite())
            || transform[1] == 0.0
            || transform[5] == 0.0
        {
            return exec_err!("its BoundingBox is not finite or has no area");
        }

        let compression = header
            .get("raster.compression")
            .unwrap_or("PNG")
            .to_uppercase();
        let (codecs, extension) = page_codecs(&header, &compression, data_type, interleaved)?;
        Ok(Self {
            width,
            height,
            bands,
            page_width,
            page_height,
            interleaved,
            data_type,
            nodata,
            transform,
            projection: header.get("geotags.projection").map(str::to_string),
            codecs,
            data_file: sibling(location, header.get("raster.datafile"), extension)?,
            index_file: sibling(location, header.get("raster.indexfile"), "idx")?,
            index_offset: header.get_number("raster.indexfile.offset")?.unwrap_or(0),
        })
    }

    /// Chunks at one tile position: one, or one for each band.
    fn chunks_per_tile(&self) -> usize {
        if self.interleaved { 1 } else { self.bands }
    }

    fn tile_count(&self) -> usize {
        self.width.div_ceil(self.page_width) * self.height.div_ceil(self.page_height)
    }
}

/// The codecs of a tile, and the default extension of the data file.
fn page_codecs(
    header: &HeaderValues,
    compression: &str,
    data_type: BandDataType,
    interleaved: bool,
) -> Result<(String, &'static str)> {
    let extension = match compression {
        "NONE" => "til",
        "DEFLATE" => "pzp",
        "LERC" => "lrc",
        other => {
            return exec_err!(
                "no codec is known for its {other} compression; the tiles of \
                 uncompressed (NONE), DEFLATE and LERC MRFs can be read"
            );
        }
    };
    // `NAME:VALUE` or `NAME=VALUE`, separated by spaces. A switch without a
    // value is on.
    let options = header.get("options").unwrap_or_default();
    let is_on = |name: &str| {
        options.split_whitespace().any(|option| {
            let (key, value) = option.split_once([':', '=']).unwrap_or((option, "ON"));
            key.eq_ignore_ascii_case(name)
                && !["NO", "FALSE", "OFF", "0"]
                    .iter()
                    .any(|off| value.eq_ignore_ascii_case(off))
        })
    };
    let codec = |name: &str, configuration: Value| match configuration {
        Value::Object(configuration) => Codec::new(name, configuration),
        _ => Codec::new(name, Map::new()),
    };

    let mut codecs = Vec::new();
    if interleaved {
        // Stored `[y, x, band]`, decoded `[band, y, x]`.
        codecs.push(codec("transpose", json!({"order": [1, 2, 0]})));
    }
    codecs.push(if compression == "LERC" {
        // LERC 1 stores every type as floats, and one band after another.
        if is_on("V1") {
            return exec_err!("no codec is known for its LERC compression with V1:ON");
        }
        codec("imagecodecs_lerc", Value::Null)
    } else {
        let big = header
            .get("raster.netbyteorder")
            .is_some_and(|value| ["ON", "TRUE", "YES"].contains(&value.to_uppercase().as_str()));
        let endian = if big && data_type.byte_size() > 1 {
            "big"
        } else {
            "little"
        };
        codec("bytes", json!({"endian": endian}))
    });
    if is_on("ZSTD") {
        // GDAL reorders the bytes of uncompressed tiles before zstd.
        if compression != "LERC" {
            return exec_err!("no codec is known for its {compression} compression with ZSTD:ON");
        }
        codecs.push(codec("zstd", json!({"level": 3, "checksum": false})));
    } else if compression == "DEFLATE" || is_on("DEFLATE") {
        codecs.push(if is_on("GZ") {
            codec("gzip", json!({"level": 6}))
        } else if is_on("RAWZ") {
            return exec_err!("no codec is known for its {compression} compression with RAWZ:ON");
        } else {
            codec("numcodecs.zlib", json!({"level": 6}))
        });
    }
    Ok((codecs_json(&codecs), extension))
}

/// The object the header at `header` calls `name`, or the header's own name
/// with `extension` when it does not name one. Only a name in the header's
/// directory or below it is allowed, so that a file cannot refer to objects
/// its author could not place beside it.
fn sibling(header: &Path, name: Option<&str>, extension: &str) -> Result<Path> {
    let mut segments: Vec<&str> = header.as_ref().split('/').collect();
    let file = segments.pop().unwrap_or_default();
    let directory = segments.len();
    let stem = file.rsplit_once('.').map_or(file, |(stem, _)| stem);
    let default_name = format!("{stem}.{extension}");
    let name = name.unwrap_or(&default_name);
    let outside =
        || exec_datafusion_err!("it names the file '{name}', which is not in its own directory");
    // A name in parentheses stands for no file at all.
    if name.starts_with(['/', '(']) || name.contains("://") || name.contains('\\') {
        return Err(outside());
    }
    for segment in name.split('/') {
        match segment {
            "" | "." => {}
            ".." if segments.len() > directory => {
                segments.pop();
            }
            ".." => return Err(outside()),
            segment => segments.push(segment),
        }
    }
    Path::parse(segments.join("/")).map_err(|e| DataFusionError::External(Box::new(e)))
}

/// The full-resolution tiles of an MRF, in row order. The data file is not
/// read.
pub(crate) struct MrfTiles {
    header: MrfHeader,
    crs: Option<String>,
    data_uri: String,
    /// A record for each chunk of each tile in turn.
    index: Vec<u8>,
}

impl MrfTiles {
    /// Read the header at `location` in `store`, and the index it names.
    pub(crate) async fn open(
        store: &dyn ObjectStore,
        base_url: &str,
        location: &Path,
    ) -> Result<Self> {
        Self::read(store, base_url, location)
            .await
            .map_err(|e| e.context(format!("Failed to read the tiles of MRF '{location}'")))
    }

    async fn read(store: &dyn ObjectStore, base_url: &str, location: &Path) -> Result<Self> {
        let object = store.get(location).await?;
        if object.meta.size > MAX_HEADER_BYTES {
            return exec_err!("its header of {} bytes is too large", object.meta.size);
        }
        let xml = object.bytes().await?;
        let header = MrfHeader::parse(&String::from_utf8_lossy(&xml), location)?;
        let data_uri = object_url(base_url, &header.data_file)?;

        // The full resolution comes first in the index, before the overviews.
        let index_file = &header.index_file;
        let range = header
            .tile_count()
            .checked_mul(header.chunks_per_tile() * INDEX_RECORD_BYTES)
            .and_then(|size| header.index_offset.checked_add(size as u64))
            .map(|end| header.index_offset..end)
            .ok_or_else(|| exec_datafusion_err!("its tile count overflows"))?;
        let index = store.get_range(index_file, range.clone()).await;
        let index = index.map_err(|e| {
            DataFusionError::from(e).context(format!("cannot read its index '{index_file}'"))
        })?;
        if index.len() as u64 != range.end - range.start {
            return exec_err!("its index '{index_file}' ends before its last full-resolution tile");
        }

        let projection = header.projection.clone();
        let crs =
            SpawnedTask::spawn_blocking(move || projection.as_deref().map(projjson).transpose())
                .await
                .map_err(|e| exec_datafusion_err!("MRF projection task failed: {e}"))??;
        Ok(Self {
            header,
            crs,
            data_uri,
            index: index.into(),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.header.tile_count()
    }

    /// A raster for each of `tiles`. A pixel-interleaved tile is one
    /// `[band, y, x]` band, and a tile position of a band-separate MRF has a
    /// `[y, x]` band for each of its bands.
    pub(crate) fn rasters(&self, tiles: Range<usize>) -> Result<StructArray> {
        let header = &self.header;
        let zero = vec![0u8; header.data_type.byte_size()];
        // A tile of one band has no band axis.
        let first_dim = usize::from(!header.interleaved);
        let dim_names = &["band", "y", "x"][first_dim..];
        let page_shape = [header.bands, header.page_height, header.page_width].map(|n| n as i64);
        let columns = header.width.div_ceil(header.page_width);
        let tile_record_bytes = header.chunks_per_tile() * INDEX_RECORD_BYTES;

        let mut builder = RasterBuilder::new(tiles.len());
        for tile in tiles {
            let x = tile % columns * header.page_width;
            let y = tile / columns * header.page_height;
            let width = header.page_width.min(header.width - x);
            let height = header.page_height.min(header.height - y);
            let mut transform = header.transform;
            (transform[0], transform[3]) = header.transform.apply(x as f64, y as f64);
            Grid::from_gdal(transform, width, height)
                .start_raster_into(&mut builder, self.crs.as_deref())?;

            // Tiles are stored whole. At the image's edges the view leaves
            // out the padding.
            let visible = [header.bands, height, width].map(|n| n as i64);
            let view = (visible != page_shape).then(|| {
                ViewEntries::new(
                    visible[first_dim..]
                        .iter()
                        .zip(0..)
                        .map(|(&steps, source_axis)| ViewEntry {
                            source_axis,
                            start: 0,
                            step: 1,
                            steps,
                        })
                        .collect(),
                )
            });
            let records = &self.index[tile * tile_record_bytes..][..tile_record_bytes];
            for (nodata, record) in header
                .nodata
                .iter()
                .zip(records.as_chunks::<INDEX_RECORD_BYTES>().0)
            {
                let (offset, size) = record.split_at(8);
                let field = |bytes: &[u8]| {
                    let value = u64::from_be_bytes(bytes.try_into().expect("8 bytes"));
                    i64::try_from(value).map_err(|_| {
                        exec_datafusion_err!(
                            "Index '{}' of an MRF has an invalid record for pixel ({x}, {y})",
                            header.index_file
                        )
                    })
                };
                let (offset, size) = (field(offset)?, field(size)?);
                builder.start_band(StartBandArgs {
                    nodata: nodata.as_deref(),
                    view: view.as_ref(),
                    codecs: Some(&header.codecs),
                    // The writer left out a tile without a size. GDAL reads
                    // it as nodata, or zero when there is none.
                    chunk: (size > 0).then(|| BandChunk {
                        offset: Some(offset),
                        size: Some(size),
                        ..BandChunk::whole_object(&self.data_uri)
                    }),
                    fill_value: Some(nodata.as_deref().unwrap_or(&zero)),
                    ..StartBandArgs::new(dim_names, &page_shape[first_dim..], header.data_type)
                })?;
                builder.band_data_writer().append_value([]);
                builder.finish_band()?;
            }
            builder.finish_raster()?;
        }
        Ok(builder.finish()?)
    }
}

/// The PROJJSON of a header's `Projection`: WKT, or an EPSG code. GDAL takes
/// other forms too, some of which name a file or URL to read.
fn projjson(projection: &str) -> Result<String> {
    with_gdal(|gdal| {
        let srs = if projection
            .get(..5)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("EPSG:"))
        {
            gdal.spatial_ref_from_definition(projection)
        } else {
            gdal.spatial_ref_from_wkt(projection)
        };
        srs.and_then(|srs| srs.to_projjson())
            .map_err(convert_gdal_err)
    })
    .map_err(|e| e.context("its Projection is not valid"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use sedona_raster::array::RasterStructArray;
    use sedona_raster::traits::RasterRef;

    #[tokio::test]
    async fn tiles_come_from_the_header_and_index_alone() {
        // A 5x3 image of 4x2 pages: two by two tiles, the third left out.
        // Names ignore case and may be attributes or elements. There is no
        // data file, so reading it would fail.
        let xml = r#"<MRF_META>
          <raster><Size x="5" y="3" c="3"/><PageSize><x>4</x><y>2</y><c>3</c></PageSize>
            <Compression>lerc</Compression><DataType>UInt16</DataType>
            <DataValues NoData="7"/>
            <DataFile>./a&amp;b #1%20.lrc</DataFile><IndexFile offset="16">d/../i.idx</IndexFile>
          </raster>
          <Rsets model="uniform" scale="2"/>
          <GeoTags><BoundingBox minx="100" miny="194" maxx="110" maxy="200"/></GeoTags>
          <Options>V1=OFF DEFLATE:ON</Options>
        </MRF_META>"#;
        let mut index = vec![0xff; 16];
        for (offset, size) in [(0u64, 10u64), (10, 20), (0, 0), (30, 40), (70, 5)] {
            index.extend(offset.to_be_bytes());
            index.extend(size.to_be_bytes());
        }
        let store = InMemory::new();
        let location = Path::parse("dir/sub/scene.mrf").unwrap();
        store.put(&location, xml.into()).await.unwrap();
        let index_path = Path::parse("dir/sub/i.idx").unwrap();
        store.put(&index_path, index.into()).await.unwrap();

        let mrf = MrfTiles::open(&store, "s3://bucket", &location)
            .await
            .unwrap();
        assert_eq!(mrf.len(), 4);
        let tiles = mrf.rasters(0..4).unwrap();
        // Batches start anywhere.
        assert_eq!(mrf.rasters(1..3).unwrap(), tiles.slice(1, 2));
        let tiles = RasterStructArray::try_new(&tiles).unwrap();
        assert_eq!(tiles.len(), 4);
        let expected = [
            ([100.0, 200.0], [3, 2, 4], Some((0, 10))),
            ([108.0, 200.0], [3, 2, 1], Some((10, 20))),
            ([100.0, 196.0], [3, 1, 4], None),
            ([108.0, 196.0], [3, 1, 1], Some((30, 40))),
        ];
        for (row, (origin, shape, range)) in expected.into_iter().enumerate() {
            let raster = tiles.get(row).unwrap();
            assert_eq!([raster.transform()[0], raster.transform()[3]], origin);
            assert_eq!(raster.num_bands(), 1);
            let band = raster.band(0).unwrap();
            assert_eq!(band.dim_names(), ["band", "y", "x"]);
            assert_eq!(band.raw_source_shape(), [3, 2, 4]);
            assert_eq!(band.shape(), shape);
            assert_eq!(band.nodata(), Some(7u16.to_le_bytes().as_slice()));
            assert_eq!(band.fill_value(), Some(7u16.to_le_bytes().as_slice()));
            assert_eq!(
                band.codecs().unwrap(),
                concat!(
                    r#"[{"configuration":{"order":[1,2,0]},"name":"transpose"},"#,
                    r#"{"configuration":{},"name":"imagecodecs_lerc"},"#,
                    r#"{"configuration":{"level":6},"name":"numcodecs.zlib"}]"#
                )
            );
            let chunk = band.chunk().map(|chunk| {
                assert_eq!(chunk.uri, Some("s3://bucket/dir/sub/a&b%20%231%2520.lrc"));
                (chunk.offset.unwrap(), chunk.size.unwrap())
            });
            assert_eq!(chunk, range);
        }
    }

    #[test]
    fn codecs_follow_the_compression_and_options() {
        let names = |raster: &str, options: &str| -> Result<Vec<String>> {
            let xml = format!(
                r#"<MRF_META><Raster><Size x="4" y="4" c="2"/>{raster}</Raster>
                <GeoTags><BoundingBox minx="0" miny="0" maxx="4" maxy="4"/></GeoTags>
                <Options>{options}</Options></MRF_META>"#
            );
            let header = MrfHeader::parse(&xml, &Path::from("a.mrf"))?;
            let codecs = sedona_raster::chunk::parse_codecs(&header.codecs).unwrap();
            Ok(codecs
                .into_iter()
                .map(|codec| match codec.config_str("endian").unwrap() {
                    Some(endian) => format!("{}:{endian}", codec.name),
                    None => codec.name,
                })
                .collect())
        };
        let none = "<Compression>NONE</Compression>";
        let deflate = "<Compression>DEFLATE</Compression>";
        let lerc = "<Compression>LERC</Compression>";
        let big = "<DataType>Int16</DataType><NetByteOrder>TRUE</NetByteOrder>";
        let separate = r#"<PageSize x="4" y="4" c="1"/>"#;
        for (raster, options, expected) in [
            (none.to_string(), "", vec!["transpose", "bytes:little"]),
            (format!("{none}{separate}{big}"), "", vec!["bytes:big"]),
            (
                format!("{none}{separate}"),
                "DEFLATE",
                vec!["bytes:little", "numcodecs.zlib"],
            ),
            (
                format!("{deflate}{separate}"),
                "",
                vec!["bytes:little", "numcodecs.zlib"],
            ),
            (
                format!("{deflate}{separate}"),
                "GZ:ON",
                vec!["bytes:little", "gzip"],
            ),
            (lerc.to_string(), "", vec!["transpose", "imagecodecs_lerc"]),
            (
                format!("{lerc}{separate}"),
                "ZSTD:ON DEFLATE:ON",
                vec!["imagecodecs_lerc", "zstd"],
            ),
        ] {
            assert_eq!(
                names(&raster, options).unwrap(),
                expected,
                "{raster} {options}"
            );
        }
        for (raster, options, expected) in [
            ("", "", "no codec is known for its PNG compression"),
            (
                "<Compression>JPEG</Compression>",
                "",
                "its JPEG compression",
            ),
            (deflate, "RAWZ:ON", "DEFLATE compression with RAWZ:ON"),
            (none, "ZSTD:ON", "NONE compression with ZSTD:ON"),
            (lerc, "V1:ON", "LERC compression with V1:ON"),
            (
                r#"<DataValues NoData="1 2"/>"#,
                "",
                "different nodata values",
            ),
        ] {
            let err = names(raster, options).unwrap_err().to_string();
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn implausible_headers_are_refused() {
        let parse = |size: &str, page: &str, bounds: &str| {
            let xml = format!(
                r#"<MRF_META><Raster><Size {size}/><PageSize {page}/>
                <Compression>NONE</Compression></Raster>
                <GeoTags><BoundingBox {bounds}/></GeoTags></MRF_META>"#
            );
            MrfHeader::parse(&xml, &Path::from("a.mrf")).map(|_| ())
        };
        let (size, page) = (r#"x="4" y="4""#, r#"x="4" y="4""#);
        let bounds = r#"minx="0" miny="0" maxx="4" maxy="4""#;
        parse(size, page, bounds).unwrap();
        for (size, page, bounds, expected) in [
            (r#"x="4" y="4" c="65537""#, page, bounds, "65537 bands"),
            (size, r#"x="65536" y="32768""#, bounds, "2147483648 bytes"),
            (
                size,
                page,
                r#"minx="0" miny="0" maxx="nan" maxy="4""#,
                "BoundingBox",
            ),
            (
                size,
                page,
                r#"minx="0" miny="0" maxx="inf" maxy="4""#,
                "BoundingBox",
            ),
            (
                size,
                page,
                r#"minx="0" miny="4" maxx="4" maxy="4""#,
                "BoundingBox",
            ),
        ] {
            let err = parse(size, page, bounds).unwrap_err().to_string();
            assert!(err.contains(expected), "{err}");
        }
    }

    #[test]
    fn file_names_stay_in_the_headers_directory() {
        let header = Path::from("dir/scene.v2.mrf");
        let named = |name: &str| sibling(&header, Some(name), "idx").map(|path| path.to_string());
        assert_eq!(
            sibling(&header, None, "idx").unwrap().as_ref(),
            "dir/scene.v2.idx"
        );
        assert_eq!(named("sub/x.idx").unwrap(), "dir/sub/x.idx");
        assert_eq!(named("sub/../x.idx").unwrap(), "dir/x.idx");
        for name in [
            "../x",
            "../dir/x",
            "sub/../../x",
            "../../x",
            "/etc/x",
            "s3://other/x",
            "C:\\x",
            "(null)",
        ] {
            let err = named(name).unwrap_err().to_string();
            assert!(err.contains("not in its own directory"), "{name}: {err}");
        }
    }
}
