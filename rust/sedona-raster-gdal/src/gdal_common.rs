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

use sedona_gdal::dataset::Dataset;
use sedona_gdal::errors::GdalError;
use sedona_gdal::gdal::Gdal;
use sedona_gdal::gdal_dyn_bindgen::{GDAL_OF_RASTER, GDAL_OF_READONLY, GDAL_OF_VERBOSE_ERROR};
use sedona_gdal::mem::MemDatasetBuilder;
use sedona_gdal::raster::rasterband::RasterBand;
use sedona_gdal::raster::types::DatasetOptions;
use sedona_gdal::raster::types::GdalDataType;
use sedona_raster::geo_transform::GeoTransform;

use object_store::path::Path as ObjectStorePath;
use sedona_raster::chunk::{Codec, GDAL_CODEC, parse_container_codec};
use sedona_raster::error::RasterError;
use sedona_raster::traits::{
    BandRef, NdBuffer, RasterRef, is_spatial_dim_pair, nodata_f64_to_bytes,
};
use sedona_schema::raster::BandDataType;
use url::Url;

use datafusion_common::{DataFusionError, Result, exec_datafusion_err, exec_err};

/// Execute a closure with a reference to the global [`Gdal`] handle,
/// converting initialization errors to [`DataFusionError`].
pub(crate) fn with_gdal<F, R>(f: F) -> Result<R>
where
    F: FnOnce(&Gdal) -> Result<R>,
{
    match sedona_gdal::global::with_global_gdal(f) {
        Ok(inner_result) => inner_result,
        Err(init_err) => Err(DataFusionError::External(Box::new(init_err))),
    }
}

/// A raster's stored six-coefficient GDAL geo-transform as a fixed array,
/// erroring when the transform is not exactly six elements.
///
/// GDAL geo-transforms are
/// `[origin_x, pixel_width, rotation_x, origin_y, rotation_y, pixel_height]`.
pub fn raster_geo_transform<R: RasterRef + ?Sized>(raster: &R) -> Result<GeoTransform> {
    <[f64; 6]>::try_from(raster.transform())
        .map_err(|_| exec_datafusion_err!("expected a 6-element geotransform"))
}

/// Converts a BandDataType to the corresponding GDAL data type.
pub fn band_data_type_to_gdal(band_type: &BandDataType) -> GdalDataType {
    match band_type {
        BandDataType::UInt8 => GdalDataType::UInt8,
        BandDataType::Int8 => GdalDataType::Int8,
        BandDataType::UInt16 => GdalDataType::UInt16,
        BandDataType::Int16 => GdalDataType::Int16,
        BandDataType::UInt32 => GdalDataType::UInt32,
        BandDataType::Int32 => GdalDataType::Int32,
        BandDataType::UInt64 => GdalDataType::UInt64,
        BandDataType::Int64 => GdalDataType::Int64,
        BandDataType::Float32 => GdalDataType::Float32,
        BandDataType::Float64 => GdalDataType::Float64,
    }
}

/// Converts a GDAL data type to the corresponding BandDataType.
pub fn gdal_to_band_data_type(gdal_type: GdalDataType) -> Result<BandDataType> {
    match gdal_type {
        GdalDataType::UInt8 => Ok(BandDataType::UInt8),
        GdalDataType::Int8 => Ok(BandDataType::Int8),
        GdalDataType::UInt16 => Ok(BandDataType::UInt16),
        GdalDataType::Int16 => Ok(BandDataType::Int16),
        GdalDataType::UInt32 => Ok(BandDataType::UInt32),
        GdalDataType::Int32 => Ok(BandDataType::Int32),
        GdalDataType::UInt64 => Ok(BandDataType::UInt64),
        GdalDataType::Int64 => Ok(BandDataType::Int64),
        GdalDataType::Float32 => Ok(BandDataType::Float32),
        GdalDataType::Float64 => Ok(BandDataType::Float64),
        _ => Err(DataFusionError::NotImplemented(format!(
            "GDAL data type {:?} is not supported",
            gdal_type
        ))),
    }
}

/// Returns the byte size of a GDAL data type.
pub fn gdal_type_byte_size(gdal_type: GdalDataType) -> usize {
    gdal_type.byte_size()
}

/// Interprets bytes according to the band data type and returns the value as `f64`.
///
/// Returns an error if `bytes` does not have the expected length for `band_type`.
pub fn bytes_to_f64(bytes: &[u8], band_type: &BandDataType) -> Result<f64> {
    macro_rules! read_le_f64 {
        ($t:ty, $n:expr) => {{
            let arr: [u8; $n] = bytes.try_into().map_err(|_| {
                exec_datafusion_err!(
                    "Invalid byte slice length for type {}, expected: {}, actual: {}",
                    stringify!($t),
                    $n,
                    bytes.len()
                )
            })?;
            Ok(<$t>::from_le_bytes(arr) as f64)
        }};
    }

    match band_type {
        BandDataType::UInt8 => {
            if bytes.len() != 1 {
                return exec_err!(
                    "Invalid byte length for UInt8: expected 1, got {}",
                    bytes.len()
                );
            }
            Ok(bytes[0] as f64)
        }
        BandDataType::Int8 => {
            if bytes.len() != 1 {
                return exec_err!(
                    "Invalid byte length for Int8: expected 1, got {}",
                    bytes.len()
                );
            }
            Ok(bytes[0] as i8 as f64)
        }
        BandDataType::UInt16 => read_le_f64!(u16, 2),
        BandDataType::Int16 => read_le_f64!(i16, 2),
        BandDataType::UInt32 => read_le_f64!(u32, 4),
        BandDataType::Int32 => read_le_f64!(i32, 4),
        BandDataType::UInt64 => exec_err!(
            "Cannot convert UInt64 nodata value to f64 without potential precision loss; please handle UInt64 specially"
        ),
        BandDataType::Int64 => exec_err!(
            "Cannot convert Int64 nodata value to f64 without potential precision loss; please handle Int64 specially"
        ),
        BandDataType::Float32 => read_le_f64!(f32, 4),
        BandDataType::Float64 => read_le_f64!(f64, 8),
    }
}

/// Convert [GdalError] to [DataFusionError]
pub(crate) fn convert_gdal_err(e: GdalError) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}

/// This function creates a GDAL dataset backed by the MEM driver that directly
/// references the band data stored in the [RasterRef]. No data copying occurs -
/// the GDAL bands point to the same memory as the data buffer held by [RasterRef].
///
/// # Arguments
/// * `raster` - The RasterRef value
/// * `band_indices` - The indices of the bands to include in the GDAL dataset (1-based)
///
/// # Returns
/// A [`Dataset`] that provides access to the GDAL dataset.
///
/// # Errors
/// Returns an error if:
/// - Any band uses OutDb storage
/// - GDAL driver operations fail
/// - Accessing RasterRef fails
/// - A spatial axis broadcasts more than one pixel (GDAL treats zero strides
///   as packed layout)
///
/// # Safety
/// The raster's buffers must remain alive and aligned for their data types
/// for the dataset's lifetime. GDAL must not write to the borrowed buffers.
pub unsafe fn raster_ref_to_gdal_mem<R: RasterRef + ?Sized>(
    gdal: &Gdal,
    raster: &R,
    band_indices: &[usize],
) -> Result<Dataset> {
    let width = raster.width()? as usize;
    let height = raster.height()? as usize;

    // The N-D → flat-GDAL plane layout (band-major, plane-major). Deriving it
    // performs the trailing-(y, x)-pair check and records each band's plane
    // count / dtype / nodata, so the add and nodata loops below share one source
    // of truth for band order and plane counts.
    let layout = GdalBandLayout::from_raster(raster, band_indices)?;

    // Attach each visible plane using its actual byte strides. A cached tile
    // can share a larger source buffer, so rows and planes need not be packed.
    let mut mem_ds_builder = MemDatasetBuilder::new(width, height);
    for (&src_band_index, plan) in band_indices.iter().zip(&layout.bands) {
        // `band_indices` are 1-based; the `band` accessor is 0-based.
        let band = raster.band(src_band_index - 1)?;

        // The plane's 2-D extent must equal the MEM dataset's (and the raster's
        // spatial grid); otherwise the per-plane byte slicing would disagree
        // with the GDAL band size and silently mis-stack the planes.
        // `finish_raster` already enforces this for builder-made rasters, but
        // re-check so the public bridge stays sound for any `RasterRef`.
        let dims = band.dim_names();
        let ndim = dims.len();
        let shape = band.shape();
        if shape[ndim - 2] as usize != height || shape[ndim - 1] as usize != width {
            return exec_err!(
                "band spatial extent {}x{} does not match the raster grid \
                 {width}x{height} (dim_names={dims:?})",
                shape[ndim - 1],
                shape[ndim - 2]
            );
        }

        if !band.is_indb() {
            return Err(DataFusionError::NotImplemented(
                "OutDb bands are not supported by raster_ref_to_gdal_mem".to_string(),
            ));
        }

        let buffer = band.nd_buffer()?;
        if buffer.shape != shape || buffer.data_type != plan.data_type {
            return exec_err!("band buffer layout does not match band metadata");
        }
        // SAFETY: the helper checks every address GDAL can read, and the caller
        // keeps the raster's buffers alive for the returned dataset's lifetime.
        mem_ds_builder = unsafe { add_strided_datapointer_bands(mem_ds_builder, &buffer)? };
    }

    let dataset = unsafe {
        mem_ds_builder
            .build(gdal)
            .map_err(|e| DataFusionError::External(Box::new(e)))?
    };

    let geotransform = raster_geo_transform(raster)?;

    dataset
        .set_geo_transform(&geotransform)
        .map_err(convert_gdal_err)?;

    // Set projection/CRS if available
    if let Some(crs) = raster.crs() {
        dataset.set_projection(crs).map_err(convert_gdal_err)?;
    }

    // Nodata is per source band, shared across all its planes. Walk the dst
    // bands in the same band-major / plane order as the add loop above.
    let mut dst_band_index = 0usize;
    for plan in &layout.bands {
        for _ in 0..plan.plane_count {
            dst_band_index += 1;
            if let Some(nodata_bytes) = plan.nodata.as_deref() {
                let raster_band = dataset
                    .rasterband(dst_band_index)
                    .map_err(convert_gdal_err)?;
                set_band_nodata_from_bytes(&raster_band, Some(nodata_bytes))?;
            }
        }
    }

    Ok(dataset)
}

/// Attach a band's visible N-D planes in C-order without packing its pixels.
///
/// # Safety
/// The buffer must remain alive and aligned for its data type for the built
/// dataset's lifetime. GDAL must not write through these borrowed pointers.
/// The builder's width and height must match the buffer's last two dimensions.
unsafe fn add_strided_datapointer_bands(
    mut builder: MemDatasetBuilder,
    buffer: &NdBuffer<'_>,
) -> Result<MemDatasetBuilder> {
    let ndim = buffer.shape.len();
    if ndim < 2 || buffer.strides.len() != ndim || buffer.shape.iter().any(|&n| n < 0) {
        return exec_err!("GDAL MEM requires a valid band with matching shape and strides");
    }
    if buffer.shape[ndim - 2..].contains(&0) {
        return exec_err!("GDAL MEM requires nonempty spatial dimensions");
    }
    if buffer.shape[..ndim - 2].contains(&0) {
        return Ok(builder);
    }

    // Validate the full reachable byte range before passing raw pointers to
    // GDAL. Signed strides can put the first visible pixel anywhere in it.
    let byte_size = buffer.data_type.byte_size() as i128;
    let mut first = i128::from(buffer.offset);
    let mut last = first;
    for (&size, &stride) in buffer.shape.iter().zip(&buffer.strides) {
        let span = i128::from(size - 1) * i128::from(stride);
        first = first
            .checked_add(span.min(0))
            .ok_or_else(|| exec_datafusion_err!("band byte range overflows"))?;
        last = last
            .checked_add(span.max(0))
            .ok_or_else(|| exec_datafusion_err!("band byte range overflows"))?;
    }
    if first < 0
        || last >= buffer.buffer.len() as i128
        || byte_size > buffer.buffer.len() as i128 - last
    {
        return exec_err!("band view addresses bytes outside its buffer");
    }

    let spatial_stride = |axis: usize| -> Result<i64> {
        let stride = buffer.strides[axis];
        if stride != 0 {
            Ok(stride)
        } else if buffer.shape[axis] == 1 {
            Ok(byte_size as i64)
        } else {
            // GDAL interprets a zero offset as packed layout, not broadcast.
            exec_err!("GDAL MEM does not support broadcast spatial axes")
        }
    };
    let pixel_stride = spatial_stride(ndim - 1)?;
    let line_stride = spatial_stride(ndim - 2)?;
    let plane_count = buffer.shape[..ndim - 2]
        .iter()
        .try_fold(1usize, |count, &n| {
            count
                .checked_mul(n as usize)
                .ok_or_else(|| exec_datafusion_err!("band plane count overflows"))
        })?;
    for plane in 0..plane_count {
        let mut remaining = plane;
        let mut offset = i128::from(buffer.offset);
        for axis in (0..ndim - 2).rev() {
            let size = buffer.shape[axis] as usize;
            offset += (remaining % size) as i128 * i128::from(buffer.strides[axis]);
            remaining /= size;
        }
        // SAFETY: the range check covers each plane and every pixel reached
        // through its signed row/column offsets. The caller owns the buffer.
        let ptr = unsafe { buffer.buffer.as_ptr().add(offset as usize) } as *mut u8;
        builder = unsafe {
            builder.add_band_with_options(
                band_data_type_to_gdal(&buffer.data_type),
                ptr,
                Some(pixel_stride),
                Some(line_stride),
                None,
            )
        };
    }
    Ok(builder)
}

pub fn raster_ref_to_gdal_empty<R: RasterRef + ?Sized>(gdal: &Gdal, raster: &R) -> Result<Dataset> {
    unsafe {
        // SAFETY: raster_ref_to_gdal_mem is safe to call with an empty band list. The
        // returned dataset will have zero bands and references no external memory.
        raster_ref_to_gdal_mem(gdal, raster, &[])
    }
}

/// The N-D structure that [`raster_ref_to_gdal_mem`] flattens away when it
/// stacks each band's non-spatial planes into a flat GDAL band list.
///
/// GDAL is 2-D-planar and oblivious to the extra dimensions, so this layout is
/// the out-of-band record needed to regroup a GDAL dataset's bands back into
/// N-D raster bands (see `gdal_dataset_to_nd_raster`). It is derived from the
/// *input* raster and is invariant under spatial-only GDAL ops (warp /
/// reproject / resample), which preserve band count and order and touch only
/// the x/y extent — the spatial extent is read from the output dataset, not
/// from here.
#[derive(Debug, Clone)]
pub struct GdalBandLayout {
    /// One entry per source band, in the order passed to
    /// [`raster_ref_to_gdal_mem`]. GDAL bands are laid out band-major then
    /// plane-major.
    pub bands: Vec<GdalBandPlan>,
}

/// One source band's non-spatial structure within a [`GdalBandLayout`].
#[derive(Debug, Clone)]
pub struct GdalBandPlan {
    pub name: Option<String>,
    /// Full dim-name list, e.g. `["time", "y", "x"]`.
    pub dim_names: Vec<String>,
    /// Sizes of the non-spatial (leading) axes; empty for a plain 2-D band.
    pub nonspatial_shape: Vec<i64>,
    /// Number of 2-D planes (`Π nonspatial_shape`, `1` for a 2-D band) — the
    /// count of consecutive GDAL bands this source band owns.
    pub plane_count: usize,
    pub data_type: BandDataType,
    pub nodata: Option<Vec<u8>>,
}

impl GdalBandLayout {
    /// Derive the layout from `raster`'s selected bands. Order and plane counts
    /// match exactly what [`raster_ref_to_gdal_mem`] emits for the same
    /// `band_indices`.
    pub fn from_raster<R: RasterRef + ?Sized>(raster: &R, band_indices: &[usize]) -> Result<Self> {
        let mut plans = Vec::with_capacity(band_indices.len());
        for &i in band_indices {
            // `band_indices` are 1-based; the `band` accessor is 0-based.
            let band = raster.band(i - 1)?;
            let dim_names: Vec<String> = band.dim_names().iter().map(|s| s.to_string()).collect();
            let ndim = dim_names.len();
            if ndim < 2 || !is_spatial_dim_pair(&dim_names[ndim - 2], &dim_names[ndim - 1]) {
                return exec_err!(
                    "GDAL backend requires a band whose trailing two dims are a \
                     spatial (y, x) pair; got dim_names={dim_names:?}"
                );
            }
            let nonspatial_shape: Vec<i64> = band.shape()[..ndim - 2].to_vec();
            let plane_count = nonspatial_shape.iter().try_fold(1usize, |count, &n| {
                usize::try_from(n)
                    .ok()
                    .and_then(|n| count.checked_mul(n))
                    .ok_or_else(|| exec_datafusion_err!("invalid or overflowing band plane count"))
            })?;
            plans.push(GdalBandPlan {
                // `band_indices` are 1-based (matching `raster_ref_to_gdal_mem`),
                // but `band_name` is 0-based.
                name: raster.band_name(i - 1).map(|s| s.to_string()),
                dim_names,
                nonspatial_shape,
                plane_count,
                data_type: band.data_type(),
                nodata: band.nodata().map(|b| b.to_vec()),
            });
        }
        Ok(Self { bands: plans })
    }
}

/// Attach the DATAPOINTER bands for an N-D raster's flattened plane list to
/// `builder`: one GDAL band per 2-D plane, band-major then plane-major (the
/// order [`GdalBandLayout`] records and `append_nd_from_dataset` regroups).
/// `GDALAddBand` appends, so the destination band indices run
/// `1..=Σ plane_count` even when the source band indices are sparse.
///
/// `base_ptrs[i]` is the start of band `i`'s contiguous bytes — its
/// `plane_count` planes laid out plane-major — so plane `p` of that band lives
/// at `base_ptrs[i] + p * plane_pixel_count * data_type.byte_size()`. The helper
/// only adds bands; the caller owns the pointed-to buffers and their lifetime.
///
/// # Safety
/// `base_ptrs.len()` must equal `layout.bands.len()`, and for each band `i`
/// `base_ptrs[i]` must point to at least
/// `plan.plane_count * plane_pixel_count * plan.data_type.byte_size()` bytes that
/// are valid, aligned for the band's data type, and outlive the built
/// [`Dataset`] — GDAL reads them, and for a writable destination writes them,
/// through the DATAPOINTER.
pub(crate) unsafe fn add_layout_datapointer_bands(
    mut builder: MemDatasetBuilder,
    layout: &GdalBandLayout,
    base_ptrs: &[*mut u8],
    plane_pixel_count: usize,
) -> MemDatasetBuilder {
    // The # Safety contract requires one base pointer per source band; `zip`
    // would silently truncate on drift, so pin the 1:1 pairing here.
    debug_assert_eq!(
        base_ptrs.len(),
        layout.bands.len(),
        "base_ptrs must be 1:1 with layout.bands (# Safety contract)"
    );
    for (plan, &base) in layout.bands.iter().zip(base_ptrs) {
        let gdal_type = band_data_type_to_gdal(&plan.data_type);
        let plane_byte_size = plane_pixel_count * plan.data_type.byte_size();
        for plane in 0..plan.plane_count {
            // SAFETY: per the # Safety contract, base + plane*plane_byte_size stays within band i's buffer.
            let plane_ptr = unsafe { base.add(plane * plane_byte_size) };
            builder = unsafe { builder.add_band(gdal_type, plane_ptr) };
        }
    }
    builder
}

/// Interpret optional nodata bytes according to the band data type and return an Option<f64>.
/// Returns `None` if `nodata_bytes` is `None` or cannot be parsed for the given type.
pub fn nodata_bytes_to_f64(nodata_bytes: Option<&[u8]>, band_type: &BandDataType) -> Option<f64> {
    let bytes = nodata_bytes?;
    bytes_to_f64(bytes, band_type).ok()
}

/// Read a GDAL band's nodata value into a byte vector using the band's native type.
///
/// GDAL reports nodata as an `f64` (for GeoTIFF, the ASCII `TIFFTAG_GDAL_NODATA`
/// tag), so a file can declare a value its band type cannot hold: -9999 or NaN on
/// a UInt8 band, or 0.5 on an Int32 band. No pixel can equal such a value, so the
/// band reads as having no nodata. Packing it into the band type instead would
/// saturate -9999 to 0 and turn every real 0 pixel into nodata. Sedona Spark
/// matches no pixel either, and GDAL's own mask band ignores an out-of-range
/// nodata the same way (though it truncates an in-range fraction such as 0.5).
pub fn band_nodata_to_bytes(band: &RasterBand<'_>) -> Result<Option<Vec<u8>>> {
    let band_type = gdal_to_band_data_type(band.band_type())?;

    Ok(match band_type {
        BandDataType::UInt64 => band
            .no_data_value_u64()
            .map(|nodata| nodata.to_le_bytes().to_vec()),
        BandDataType::Int64 => band
            .no_data_value_i64()
            .map(|nodata| nodata.to_le_bytes().to_vec()),
        _ => band
            .no_data_value()
            .and_then(|nodata| nodata_f64_to_bytes(nodata, &band_type).ok()),
    })
}

/// Set a GDAL band's nodata value from stored bytes using the band's native type.
pub fn set_band_nodata_from_bytes(
    band: &RasterBand<'_>,
    nodata_bytes: Option<&[u8]>,
) -> Result<()> {
    let band_type = gdal_to_band_data_type(band.band_type())?;

    match (nodata_bytes, band_type) {
        (Some(bytes), BandDataType::UInt64) => {
            let bytes: [u8; 8] = bytes
                .try_into()
                .map_err(|_| exec_datafusion_err!("Invalid nodata byte length for UInt64"))?;
            band.set_no_data_value_u64(Some(u64::from_le_bytes(bytes)))
                .map_err(convert_gdal_err)
        }
        (Some(bytes), BandDataType::Int64) => {
            let bytes: [u8; 8] = bytes
                .try_into()
                .map_err(|_| exec_datafusion_err!("Invalid nodata byte length for Int64"))?;
            band.set_no_data_value_i64(Some(i64::from_le_bytes(bytes)))
                .map_err(convert_gdal_err)
        }
        (Some(bytes), band_type) => band
            .set_no_data_value(Some(bytes_to_f64(bytes, &band_type)?))
            .map_err(convert_gdal_err),
        (None, BandDataType::UInt64) => band.set_no_data_value_u64(None).map_err(convert_gdal_err),
        (None, BandDataType::Int64) => band.set_no_data_value_i64(None).map_err(convert_gdal_err),
        (None, _) => band.set_no_data_value(None).map_err(convert_gdal_err),
    }
}

/// Open an out-db raster source as a GDAL dataset, normalizing the URL to a GDAL VSI path if needed.
pub fn open_gdal_dataset(gdal: &Gdal, url: &str, open_options: Option<&[&str]>) -> Result<Dataset> {
    let normalized_url = normalize_outdb_source_path(url);
    gdal.open_ex_with_options(
        &normalized_url,
        DatasetOptions {
            open_flags: GDAL_OF_RASTER | GDAL_OF_READONLY | GDAL_OF_VERBOSE_ERROR,
            open_options,
            ..Default::default()
        },
    )
    .map_err(convert_gdal_err)
}

/// Reconstruct a GDAL source from an object store URL and its decoded object path.
///
/// The spelling GDAL needs depends on the backing store:
///
/// * HTTP(S) paths are URLs, so encode every decoded object-path segment.
/// * Cloud VSI drivers take a literal bucket/container key, not a URL-encoded key.
/// * Local files keep their filesystem spelling for the existing `file://` normalizer.
///
/// Every GDAL-backed file source that starts with [`object_store::ObjectMeta::location`]
/// should use this function rather than concatenating strings.
pub(crate) fn gdal_path_from_object_store_location(
    base_url: &str,
    location: &ObjectStorePath,
) -> Result<String> {
    let url = Url::parse(base_url).map_err(|error| {
        exec_datafusion_err!("Invalid object store URL '{base_url}' for GDAL raster: {error}")
    })?;

    if url.scheme().eq_ignore_ascii_case("file") {
        let separator = if base_url.ends_with('/') { "" } else { "/" };
        return Ok(format!("{base_url}{separator}{}", location.as_ref()));
    }

    if matches!(
        url.scheme().to_ascii_lowercase().as_str(),
        "s3" | "s3a" | "gs" | "gcs" | "az" | "wasb" | "wasbs" | "abfs" | "abfss"
    ) {
        let base_url = base_url.trim_end_matches('/');
        return Ok(format!("{base_url}/{}", location.as_ref()));
    }

    object_url(base_url, location)
}

/// The URL of an object: `location` in the object store at `base_url`, each
/// segment percent-encoded, so that it parses back to `location`.
pub(crate) fn object_url(base_url: &str, location: &ObjectStorePath) -> Result<String> {
    let mut url = Url::parse(base_url)
        .map_err(|error| exec_datafusion_err!("Invalid object store URL '{base_url}': {error}"))?;
    let mut segments = url.path_segments_mut().map_err(|_| {
        exec_datafusion_err!("Object store URL '{base_url}' is not a hierarchical URL")
    })?;
    segments.pop_if_empty();
    for part in location.parts() {
        segments.push(part.as_ref());
    }
    drop(segments);
    Ok(url.into())
}

/// The 1-based band a `sedona.gdal` codec selects: its `band`
/// configuration, defaulting to 1.
pub(crate) fn gdal_codec_band(codec: &Codec) -> std::result::Result<u32, RasterError> {
    if codec.name != GDAL_CODEC {
        return Err(RasterError::Invalid(format!(
            "codec '{}' is not readable by GDAL (expected '{GDAL_CODEC}')",
            codec.name
        )));
    }
    match codec.config_i64("band")? {
        None => Ok(1),
        Some(band) => u32::try_from(band)
            .ok()
            .filter(|&band| band >= 1)
            .ok_or_else(|| {
                RasterError::Invalid(format!(
                    "'{GDAL_CODEC}' band must be in 1..={}, got {band}",
                    u32::MAX
                ))
            }),
    }
}

/// The file and 1-based band GDAL reads an out-db band from: its
/// `chunk.uri` and its `sedona.gdal` codec's band. Errors for a band whose
/// chunk GDAL cannot open directly (a byte range, inline bytes, or another
/// codec).
pub(crate) fn gdal_band_source(
    band: &dyn BandRef,
) -> std::result::Result<(&str, u32), RasterError> {
    let chunk = band.chunk().ok_or_else(|| {
        RasterError::Invalid(
            "out-db band has no chunk to read; load the raster with RS_EnsureLoaded first"
                .to_string(),
        )
    })?;
    let uri = match chunk {
        sedona_raster::chunk::BandChunk {
            uri: Some(uri),
            offset: None,
            size: None,
            inline: None,
            ..
        } => uri,
        _ => {
            return Err(RasterError::Invalid(
                "GDAL reads whole files only; this band's chunk is a byte range or inline, \
                 so load the raster with RS_EnsureLoaded first"
                    .to_string(),
            ));
        }
    };
    let codecs = band
        .codecs()
        .ok_or_else(|| RasterError::Invalid(format!("out-db band ({uri}) has no codecs")))?;
    Ok((uri, gdal_codec_band(&parse_container_codec(codecs)?)?))
}

/// Normalize out-db raster URLs to GDAL VSI paths.
///
/// Supported translations:
/// - `file://...` -> `/...` (or local Windows path)
/// - `file:/...` -> `/...` (or local Windows path), the spelling Hadoop's `Path` gives a
///   local file, as Spark's `input_file_name()` returns it
/// - `s3://bucket/key` -> `/vsis3/bucket/key`
/// - `s3a://bucket/key` -> `/vsis3/bucket/key`
/// - `gs://bucket/key` -> `/vsigs/bucket/key`
/// - `gcs://bucket/key` -> `/vsigs/bucket/key`
/// - `az://container/key` -> `/vsiaz/container/key`
/// - `wasb://container/key` -> `/vsiaz/container/key`
/// - `wasbs://container/key` -> `/vsiaz/container/key`
/// - `abfs://filesystem/path` -> `/vsiadls/filesystem/path`
/// - `abfss://filesystem/path` -> `/vsiadls/filesystem/path`
/// - `http://...` -> `/vsicurl/http://...`
/// - `https://...` -> `/vsicurl/https://...`
///
/// Existing GDAL VSI paths (starting with `/vsi`) and non-matching paths are
/// returned unchanged.
pub(crate) fn normalize_outdb_source_path(path: &str) -> String {
    if path
        .get(..4)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("/vsi"))
    {
        return path.to_string();
    }

    // `file://[localhost]/path`, or `file:/path` with no authority at all.
    let local_path = match strip_scheme_prefix(path, "file://") {
        Some(rest) => Some(rest.strip_prefix("localhost").unwrap_or(rest)),
        None => strip_scheme_prefix(path, "file:").filter(|rest| rest.starts_with('/')),
    };
    if let Some(rest) = local_path {
        return local_file_path(rest, cfg!(windows));
    }

    if let Some(rest) = strip_scheme_prefix(path, "s3://") {
        return format!("/vsis3/{rest}");
    }

    if let Some(rest) = strip_scheme_prefix(path, "s3a://") {
        return format!("/vsis3/{rest}");
    }

    if let Some(rest) = strip_scheme_prefix(path, "gs://") {
        return format!("/vsigs/{rest}");
    }

    if let Some(rest) = strip_scheme_prefix(path, "gcs://") {
        return format!("/vsigs/{rest}");
    }

    if let Some(rest) = strip_scheme_prefix(path, "az://") {
        return format!("/vsiaz/{rest}");
    }

    if let Some(rest) = strip_scheme_prefix(path, "wasb://") {
        return format!("/vsiaz/{rest}");
    }

    if let Some(rest) = strip_scheme_prefix(path, "wasbs://") {
        return format!("/vsiaz/{rest}");
    }

    if let Some(rest) = strip_scheme_prefix(path, "abfs://") {
        return format!("/vsiadls/{rest}");
    }

    if let Some(rest) = strip_scheme_prefix(path, "abfss://") {
        return format!("/vsiadls/{rest}");
    }

    if strip_scheme_prefix(path, "http://").is_some()
        || strip_scheme_prefix(path, "https://").is_some()
    {
        return format!("/vsicurl/{path}");
    }

    path.to_string()
}

/// The local path named by what follows `file:` or `file://[localhost]`.
///
/// On Windows a path that starts with a drive letter (`/C:/x.tif`) drops the
/// slashes in front of it. Any other path keeps its root, so `/rasters/x.tif`
/// stays on the root of the current drive rather than under the working
/// directory.
fn local_file_path(rest: &str, windows: bool) -> String {
    let unrooted = rest.trim_start_matches('/');
    if windows && starts_with_drive_letter(unrooted) {
        unrooted.to_string()
    } else if rest.starts_with('/') {
        rest.to_string()
    } else {
        format!("/{rest}")
    }
}

fn starts_with_drive_letter(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn strip_scheme_prefix<'a>(value: &'a str, scheme_prefix: &str) -> Option<&'a str> {
    if value
        .get(..scheme_prefix.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(scheme_prefix))
    {
        Some(&value[scheme_prefix.len()..])
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sedona_raster::chunk::{BandChunk, gdal_codecs};

    use crate::utils::Grid;
    use sedona_raster::array::RasterStructArray;
    use sedona_raster::builder::{RasterBuilder, StartBandArgs};
    use sedona_testing::rasters::{InDbTestBand, build_in_db_raster};

    fn single_raster<'a>(
        raster_array: &'a arrow_array::StructArray,
    ) -> impl sedona_raster::traits::RasterRef + 'a {
        RasterStructArray::try_new(raster_array)
            .unwrap()
            .get(0)
            .unwrap()
    }

    fn read_band_u64(dataset: &Dataset, band_index: usize, size: (usize, usize)) -> Vec<u64> {
        let band = dataset.rasterband(band_index).unwrap();
        let buffer = band.read_as::<u64>((0, 0), size, size, None).unwrap();
        buffer.data().to_vec()
    }

    fn read_band_i64(dataset: &Dataset, band_index: usize, size: (usize, usize)) -> Vec<i64> {
        let band = dataset.rasterband(band_index).unwrap();
        let buffer = band.read_as::<i64>((0, 0), size, size, None).unwrap();
        buffer.data().to_vec()
    }

    fn assert_wgs84_projection(dataset: &Dataset) {
        assert!(
            dataset
                .projection()
                .contains("AUTHORITY[\"EPSG\",\"4326\"]")
        );
    }

    #[test]
    fn test_raster_geo_transform() {
        // A built raster's stored transform round-trips through the accessor.
        let raster_array = build_in_db_raster(3, 2, [10.0, 0.5, 0.1, 20.0, -0.2, -0.5], None, &[]);
        let raster = single_raster(&raster_array);
        assert_eq!(
            raster_geo_transform(&raster).unwrap(),
            [10.0, 0.5, 0.1, 20.0, -0.2, -0.5]
        );
    }

    #[test]
    fn test_grid_from_gdal() {
        let geotransform: GeoTransform = [12.5, 0.25, 0.75, -8.0, -0.5, -2.0];
        let grid = Grid::from_gdal(geotransform, 4, 3);

        assert_eq!(grid.width, 4);
        assert_eq!(grid.height, 3);
        assert_eq!(grid.transform, [12.5, 0.25, 0.75, -8.0, -0.5, -2.0]);
    }

    #[test]
    fn test_band_data_type_to_gdal() {
        assert_eq!(
            band_data_type_to_gdal(&BandDataType::UInt8),
            GdalDataType::UInt8
        );
        assert_eq!(
            band_data_type_to_gdal(&BandDataType::Int8),
            GdalDataType::Int8
        );
        assert_eq!(
            band_data_type_to_gdal(&BandDataType::UInt16),
            GdalDataType::UInt16
        );
        assert_eq!(
            band_data_type_to_gdal(&BandDataType::Int16),
            GdalDataType::Int16
        );
        assert_eq!(
            band_data_type_to_gdal(&BandDataType::UInt32),
            GdalDataType::UInt32
        );
        assert_eq!(
            band_data_type_to_gdal(&BandDataType::Int32),
            GdalDataType::Int32
        );
        assert_eq!(
            band_data_type_to_gdal(&BandDataType::UInt64),
            GdalDataType::UInt64
        );
        assert_eq!(
            band_data_type_to_gdal(&BandDataType::Int64),
            GdalDataType::Int64
        );
        assert_eq!(
            band_data_type_to_gdal(&BandDataType::Float32),
            GdalDataType::Float32
        );
        assert_eq!(
            band_data_type_to_gdal(&BandDataType::Float64),
            GdalDataType::Float64
        );
    }

    #[test]
    fn test_bytes_to_f64() {
        // UInt8
        assert_eq!(bytes_to_f64(&[255u8], &BandDataType::UInt8).unwrap(), 255.0);
        assert_eq!(bytes_to_f64(&[0u8], &BandDataType::UInt8).unwrap(), 0.0);

        // Int16
        let val: i16 = -32768;
        assert_eq!(
            bytes_to_f64(&val.to_le_bytes(), &BandDataType::Int16).unwrap(),
            -32768.0
        );

        // Int8
        let val: i8 = -7;
        assert_eq!(
            bytes_to_f64(&val.to_le_bytes(), &BandDataType::Int8).unwrap(),
            -7.0
        );

        // UInt64 should fail explicitly because conversion to f64 is lossy.
        let val: u64 = 42;
        let err = bytes_to_f64(&val.to_le_bytes(), &BandDataType::UInt64)
            .err()
            .unwrap();
        assert!(err.to_string().contains(
            "Cannot convert UInt64 nodata value to f64 without potential precision loss"
        ));

        // Int64 should fail explicitly because conversion to f64 is lossy.
        let val: i64 = -42;
        let err = bytes_to_f64(&val.to_le_bytes(), &BandDataType::Int64)
            .err()
            .unwrap();
        assert!(
            err.to_string().contains(
                "Cannot convert Int64 nodata value to f64 without potential precision loss"
            )
        );

        // Float32
        let val: f32 = -9999.0;
        assert_eq!(
            bytes_to_f64(&val.to_le_bytes(), &BandDataType::Float32).unwrap(),
            -9999.0
        );

        // Float64
        let val: f64 = f64::NAN;
        let result = bytes_to_f64(&val.to_le_bytes(), &BandDataType::Float64);
        assert!(result.unwrap().is_nan());

        // Wrong length
        assert!(bytes_to_f64(&[1, 2, 3], &BandDataType::UInt8).is_err());
    }

    #[test]
    fn test_band_nodata_to_bytes_drops_unrepresentable_nodata() {
        // GDAL reports the nodata as an f64; one the band type can't hold
        // exactly reads back as no nodata instead of saturating into a real
        // pixel value (-9999 on UInt8 used to become 0).
        with_gdal(|gdal| {
            let driver = gdal.get_driver_by_name("MEM").unwrap();
            let uint8 = driver.create_with_band_type::<u8>("", 1, 1, 1).unwrap();
            let int16 = driver.create_with_band_type::<i16>("", 1, 1, 1).unwrap();
            let float32 = driver.create_with_band_type::<f32>("", 1, 1, 1).unwrap();
            for (dataset, nodata, expected) in [
                (&uint8, -9999.0, None),
                (&uint8, 256.0, None),
                (&uint8, f64::NAN, None),
                (&uint8, 0.5, None),
                (&uint8, 0.0, Some(vec![0u8])),
                (&uint8, 255.0, Some(vec![255u8])),
                (&int16, -32769.0, None),
                (&int16, -32768.0, Some(i16::MIN.to_le_bytes().to_vec())),
                // A Float32 band rounds to the nearest f32, as GDAL does.
                (&float32, 0.1, Some(0.1f32.to_le_bytes().to_vec())),
            ] {
                let band = dataset.rasterband(1).unwrap();
                band.set_no_data_value(Some(nodata)).unwrap();
                // GDAL keeps whatever was declared; the conversion decides.
                assert!(band.no_data_value().is_some());
                assert_eq!(
                    band_nodata_to_bytes(&band)?,
                    expected,
                    "{:?} nodata {nodata}",
                    band.band_type()
                );
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn test_normalize_outdb_source_path_local_and_vsi_paths() {
        assert_eq!(
            normalize_outdb_source_path("/tmp/test.tif"),
            "/tmp/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("file:///tmp/test.tif"),
            "/tmp/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("file://localhost/tmp/test.tif"),
            "/tmp/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("file:/tmp/test.tif"),
            "/tmp/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("FILE:/tmp/test.tif"),
            "/tmp/test.tif"
        );
        // Without a leading slash, `file:` does not name a local path.
        assert_eq!(
            normalize_outdb_source_path("file:test.tif"),
            "file:test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("relative/path/test.tif"),
            "relative/path/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("/vsis3/my-bucket/test.tif"),
            "/vsis3/my-bucket/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("/vsicurl/https://example.com/a.tif"),
            "/vsicurl/https://example.com/a.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("/vsigs/my-bucket/test.tif"),
            "/vsigs/my-bucket/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("/vsiaz/my-container/test.tif"),
            "/vsiaz/my-container/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("/vsiadls/my-filesystem/test.tif"),
            "/vsiadls/my-filesystem/test.tif"
        );
    }

    #[test]
    fn test_local_file_path_keeps_the_root_without_a_drive_letter() {
        for windows in [false, true] {
            assert_eq!(
                local_file_path("/rasters/tile.tif", windows),
                "/rasters/tile.tif"
            );
            assert_eq!(
                local_file_path("rasters/tile.tif", windows),
                "/rasters/tile.tif"
            );
        }
        assert_eq!(
            local_file_path("/C:/rasters/tile.tif", true),
            "C:/rasters/tile.tif"
        );
        assert_eq!(
            local_file_path("///c:/rasters/tile.tif", true),
            "c:/rasters/tile.tif"
        );
        assert_eq!(
            local_file_path("/C:/rasters/tile.tif", false),
            "/C:/rasters/tile.tif"
        );
    }

    #[test]
    fn test_normalize_outdb_source_path_s3_and_s3a() {
        assert_eq!(
            normalize_outdb_source_path("s3://bucket/path/to/test.tif"),
            "/vsis3/bucket/path/to/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("s3a://bucket/path/to/test.tif"),
            "/vsis3/bucket/path/to/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("S3A://bucket/path/to/test.tif"),
            "/vsis3/bucket/path/to/test.tif"
        );
    }

    #[test]
    fn test_normalize_outdb_source_path_gcs_schemes() {
        assert_eq!(
            normalize_outdb_source_path("gs://bucket/path/to/test.tif"),
            "/vsigs/bucket/path/to/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("gcs://bucket/path/to/test.tif"),
            "/vsigs/bucket/path/to/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("GCS://bucket/path/to/test.tif"),
            "/vsigs/bucket/path/to/test.tif"
        );
    }

    #[test]
    fn test_normalize_outdb_source_path_azure_schemes() {
        assert_eq!(
            normalize_outdb_source_path("az://container/path/to/test.tif"),
            "/vsiaz/container/path/to/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("wasb://container/path/to/test.tif"),
            "/vsiaz/container/path/to/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("wasbs://container/path/to/test.tif"),
            "/vsiaz/container/path/to/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("abfs://filesystem/path/to/test.tif"),
            "/vsiadls/filesystem/path/to/test.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("abfss://filesystem/path/to/test.tif"),
            "/vsiadls/filesystem/path/to/test.tif"
        );
    }

    #[test]
    fn test_normalize_outdb_source_path_http_and_https() {
        assert_eq!(
            normalize_outdb_source_path("http://example.com/raster.tif"),
            "/vsicurl/http://example.com/raster.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("https://example.com/raster.tif?token=abc#fragment"),
            "/vsicurl/https://example.com/raster.tif?token=abc#fragment"
        );
        assert_eq!(
            normalize_outdb_source_path("HTTPS://example.com/raster.tif"),
            "/vsicurl/HTTPS://example.com/raster.tif"
        );
        assert_eq!(
            normalize_outdb_source_path("http://example.com/a%23b.tif"),
            "/vsicurl/http://example.com/a%23b.tif"
        );
    }

    #[test]
    fn test_raster_ref_to_gdal_empty_preserves_metadata_and_crs() {
        let raster_array = build_in_db_raster(
            3,
            2,
            [10.0, 0.5, 0.1, 20.0, -0.2, -0.5],
            Some("EPSG:4326"),
            &[],
        );
        let raster = single_raster(&raster_array);

        with_gdal(|gdal| {
            let dataset = raster_ref_to_gdal_empty(gdal, &raster)?;
            assert_eq!(dataset.raster_size(), (3, 2));
            assert_eq!(dataset.raster_count(), 0);
            assert_eq!(
                dataset.geo_transform().unwrap(),
                [10.0, 0.5, 0.1, 20.0, -0.2, -0.5]
            );
            assert_wgs84_projection(&dataset);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn test_raster_ref_to_gdal_mem_preserves_band_order_data_and_nodata() {
        let uint64_pixels = [1u64, 2, 3, 4]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>();
        let uint8_pixels = vec![9u8, 8u8, 7u8, 6u8];
        let int64_pixels = [-4i64, -3, -2, -1]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect::<Vec<_>>();
        let uint64_nodata = 9_007_199_254_740_992u64;
        let int64_nodata = -9_007_199_254_740_992i64;
        let raster_array = build_in_db_raster(
            2,
            2,
            [5.0, 2.0, 0.0, 8.0, 0.0, -2.0],
            Some("EPSG:4326"),
            &[
                InDbTestBand {
                    datatype: BandDataType::UInt64,
                    nodata_value: Some(uint64_nodata.to_le_bytes().to_vec()),
                    data: uint64_pixels,
                },
                InDbTestBand {
                    datatype: BandDataType::UInt8,
                    nodata_value: Some(vec![255u8]),
                    data: uint8_pixels,
                },
                InDbTestBand {
                    datatype: BandDataType::Int64,
                    nodata_value: Some(int64_nodata.to_le_bytes().to_vec()),
                    data: int64_pixels,
                },
            ],
        );
        let raster = single_raster(&raster_array);

        with_gdal(|gdal| {
            let dataset = unsafe { raster_ref_to_gdal_mem(gdal, &raster, &[3, 1])? };
            assert_eq!(dataset.raster_size(), (2, 2));
            assert_eq!(dataset.raster_count(), 2);
            assert_eq!(
                dataset.geo_transform().unwrap(),
                [5.0, 2.0, 0.0, 8.0, 0.0, -2.0]
            );
            assert_wgs84_projection(&dataset);

            let first_band = dataset.rasterband(1).unwrap();
            assert_eq!(first_band.no_data_value(), Some(int64_nodata as f64));
            assert_eq!(read_band_i64(&dataset, 1, (2, 2)), vec![-4, -3, -2, -1]);

            let second_band = dataset.rasterband(2).unwrap();
            assert_eq!(second_band.no_data_value(), Some(uint64_nodata as f64));
            assert_eq!(read_band_u64(&dataset, 2, (2, 2)), vec![1, 2, 3, 4]);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn test_raster_ref_to_gdal_mem_rejects_outdb_bands() {
        let mut builder = RasterBuilder::new(1);
        builder
            .start_raster_2d(1, 1, 0.0, 1.0, 1.0, -1.0, 0.0, 0.0, None)
            .unwrap();
        builder
            .start_band(StartBandArgs {
                nodata: Some(&[0u8]),
                chunk: Some(BandChunk::whole_object("/tmp/test.tif")),
                codecs: Some(&gdal_codecs(1)),
                ..StartBandArgs::new(&["y", "x"], &[1, 1], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value([]);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();
        let raster_array = builder.finish().unwrap();
        let raster = single_raster(&raster_array);

        let err = with_gdal(|gdal| unsafe { raster_ref_to_gdal_mem(gdal, &raster, &[1]) })
            .err()
            .unwrap();
        assert!(err.to_string().contains("OutDb bands are not supported"));
    }

    #[test]
    fn test_raster_ref_to_gdal_mem_strided_nd_view() {
        use sedona_raster::view_entries::ViewEntries;

        // Multibyte pixels, skipped columns, cropped rows and levels, and
        // reversed time planes all retain the full source allocation.
        let shape = [3, 3, 4, 5];
        let mut entries = ViewEntries::identity_for_shape(&shape).as_slice().to_vec();
        entries[0].start = 2;
        entries[0].step = -1;
        entries[0].steps = 2;
        entries[1].start = 1;
        entries[1].steps = 2;
        entries[2].start = 1;
        entries[2].steps = 2;
        entries[3].start = 1;
        entries[3].step = 2;
        entries[3].steps = 2;
        let view = ViewEntries::new(entries);
        let data: Vec<u8> = (0..180u16).flat_map(u16::to_le_bytes).collect();
        let nodata = u16::MAX.to_le_bytes();
        let mut builder = RasterBuilder::new(1);
        builder
            .start_raster_2d(2, 2, 10., 20., 2., -1., 0., 0., None)
            .unwrap();
        builder
            .start_band(StartBandArgs {
                view: Some(&view),
                nodata: Some(&nodata),
                ..StartBandArgs::new(&["time", "level", "y", "x"], &shape, BandDataType::UInt16)
            })
            .unwrap();
        builder.band_data_writer().append_value(&data);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();
        let array = builder.finish().unwrap();
        let raster = single_raster(&array);
        assert!(!raster.band(0).unwrap().nd_buffer().unwrap().is_contiguous());
        with_gdal(|gdal| {
            let dataset = unsafe { raster_ref_to_gdal_mem(gdal, &raster, &[1])? };
            assert_eq!(dataset.raster_count(), 4);
            assert_eq!(
                dataset.geo_transform().unwrap(),
                [10., 2., 0., 20., 0., -1.]
            );
            for (index, expected) in [
                [146, 148, 151, 153],
                [166, 168, 171, 173],
                [86, 88, 91, 93],
                [106, 108, 111, 113],
            ]
            .iter()
            .enumerate()
            {
                let band = dataset.rasterband(index + 1).unwrap();
                assert_eq!(band.no_data_value(), Some(u16::MAX as f64));
                let pixels = band.read_as::<u16>((0, 0), (2, 2), (2, 2), None).unwrap();
                assert_eq!(pixels.data(), expected);
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn test_strided_gdal_bands_reverse_and_transpose() {
        with_gdal(|gdal| {
            for (strides, offset, expected) in [
                (vec![-3, -1], 4, vec![4, 3, 1, 0]),
                (vec![1, 3], 0, vec![0, 3, 1, 4]),
            ] {
                let buffer = NdBuffer {
                    buffer: &[0, 1, 2, 3, 4, 5],
                    shape: vec![2, 2],
                    strides,
                    offset,
                    data_type: BandDataType::UInt8,
                };
                let dataset = unsafe {
                    add_strided_datapointer_bands(MemDatasetBuilder::new(2, 2), &buffer)?
                        .build(gdal)
                        .unwrap()
                };
                let pixels = dataset
                    .rasterband(1)
                    .unwrap()
                    .read_as::<u8>((0, 0), (2, 2), (2, 2), None)
                    .unwrap();
                assert_eq!(pixels.data(), expected);
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn test_strided_gdal_bands_reject_invalid_ranges_and_spatial_broadcast() {
        for (strides, offset, message) in [
            (vec![3, 1], 2, "outside its buffer"),
            (vec![-3, 1], 0, "outside its buffer"),
            (vec![3, 1], u64::MAX, "outside its buffer"),
            (vec![0, 1], 0, "broadcast spatial axes"),
            (vec![3, 0], 0, "broadcast spatial axes"),
        ] {
            let buffer = NdBuffer {
                buffer: &[0; 6],
                shape: vec![2, 2],
                strides,
                offset,
                data_type: BandDataType::UInt8,
            };
            let err =
                unsafe { add_strided_datapointer_bands(MemDatasetBuilder::new(2, 2), &buffer) }
                    .err()
                    .unwrap();
            assert!(err.to_string().contains(message), "{err}");
        }
    }

    #[test]
    fn test_raster_ref_to_gdal_mem_nd_band_stacks_and_round_trips() {
        // 3-D band ["time","y","x"] shape [3,2,2] over a 2x2 raster; its three
        // time planes flatten into three GDAL bands, then regroup back to the
        // same N-D band via the layout — a byte-exact round trip.
        let data: Vec<u8> = (0u8..12).collect();
        let mut builder = RasterBuilder::new(1);
        builder
            .start_raster_2d(2, 2, 0.0, 2.0, 1.0, -1.0, 0.0, 0.0, None)
            .unwrap();
        builder
            .start_band(StartBandArgs {
                name: Some("cube"),
                ..StartBandArgs::new(&["time", "y", "x"], &[3, 2, 2], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value(&data);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();
        let raster_array = builder.finish().unwrap();
        let raster = single_raster(&raster_array);

        let (band_count, reconstructed) = with_gdal(|gdal| {
            let dataset = unsafe { raster_ref_to_gdal_mem(gdal, &raster, &[1]) }?;
            let band_count = dataset.raster_count();
            let layout = GdalBandLayout::from_raster(&raster, &[1])?;
            let reconstructed = crate::utils::gdal_dataset_to_nd_raster(&dataset, &layout)?;
            Ok((band_count, reconstructed))
        })
        .unwrap();

        // 3 time planes -> 3 GDAL bands.
        assert_eq!(band_count, 3);

        // Round-trip identity: name, dims, shape, bytes.
        let rt = single_raster(&reconstructed);
        assert_eq!(rt.band_name(0), Some("cube"));
        let band = rt.band(0).unwrap();
        assert_eq!(band.dim_names(), vec!["time", "y", "x"]);
        assert_eq!(band.shape(), &[3, 2, 2]);
        let ndb = band.nd_buffer().unwrap();
        assert_eq!(ndb.as_contiguous().unwrap(), &data[..]);
    }

    #[test]
    fn test_raster_ref_to_gdal_mem_mixed_2d_and_nd_round_trips() {
        // One 2-D band (1 plane) + one 3-D band with nodata (3 planes) in the
        // same raster. Exercises heterogeneous plane counts (the regroup
        // run-length split), the 2-D degenerate path, and per-plane nodata
        // expansion across an N-D band's GDAL bands.
        let band0: Vec<u8> = (0u8..4).collect(); // [y,x] = [2,2]
        let band1: Vec<u8> = (10u8..22).collect(); // [time,y,x] = [3,2,2]
        let mut builder = RasterBuilder::new(1);
        builder
            .start_raster_2d(2, 2, 0.0, 2.0, 1.0, -1.0, 0.0, 0.0, None)
            .unwrap();
        builder
            .start_band(StartBandArgs {
                name: Some("flat"),
                ..StartBandArgs::new(&["y", "x"], &[2, 2], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value(&band0);
        builder.finish_band().unwrap();
        builder
            .start_band(StartBandArgs {
                name: Some("cube"),
                nodata: Some(&[7u8]),
                ..StartBandArgs::new(&["time", "y", "x"], &[3, 2, 2], BandDataType::UInt8)
            })
            .unwrap();
        builder.band_data_writer().append_value(&band1);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();
        let raster_array = builder.finish().unwrap();
        let raster = single_raster(&raster_array);

        let (band_count, plane_nodata, reconstructed) = with_gdal(|gdal| {
            let dataset = unsafe { raster_ref_to_gdal_mem(gdal, &raster, &[1, 2]) }?;
            let band_count = dataset.raster_count();
            // GDAL bands: 1 = flat (no nodata), 2..=4 = cube planes (nodata 7).
            let mut plane_nodata = Vec::new();
            for g in 1..=band_count {
                let band = dataset.rasterband(g).map_err(convert_gdal_err)?;
                plane_nodata.push(band_nodata_to_bytes(&band)?);
            }
            let layout = GdalBandLayout::from_raster(&raster, &[1, 2])?;
            let reconstructed = crate::utils::gdal_dataset_to_nd_raster(&dataset, &layout)?;
            Ok((band_count, plane_nodata, reconstructed))
        })
        .unwrap();

        // 1 plane + 3 planes -> 4 GDAL bands.
        assert_eq!(band_count, 4);
        // Per-plane nodata: the 2-D band carries none; each cube plane carries 7.
        assert_eq!(
            plane_nodata,
            vec![None, Some(vec![7]), Some(vec![7]), Some(vec![7])]
        );

        let rt = single_raster(&reconstructed);
        assert_eq!(rt.num_bands(), 2);

        // Band 0 regroups to the 2-D band.
        assert_eq!(rt.band_name(0), Some("flat"));
        let b0 = rt.band(0).unwrap();
        assert_eq!(b0.dim_names(), vec!["y", "x"]);
        assert_eq!(b0.shape(), &[2, 2]);
        assert_eq!(b0.nodata(), None);
        assert_eq!(b0.nd_buffer().unwrap().as_contiguous().unwrap(), &band0[..]);

        // Band 1 regroups its 3 planes back into the 3-D band, nodata intact.
        assert_eq!(rt.band_name(1), Some("cube"));
        let b1 = rt.band(1).unwrap();
        assert_eq!(b1.dim_names(), vec!["time", "y", "x"]);
        assert_eq!(b1.shape(), &[3, 2, 2]);
        assert_eq!(b1.nodata(), Some(&[7u8][..]));
        assert_eq!(b1.nd_buffer().unwrap().as_contiguous().unwrap(), &band1[..]);
    }

    #[test]
    fn test_raster_ref_to_gdal_mem_multi_nonspatial_dims_round_trip() {
        // Two non-spatial axes ["time","level","y","x"] = [2,2,2,2] -> 4 planes,
        // flattened C-order (time outer, level inner) and regrouped back.
        let data: Vec<u8> = (0u8..16).collect();
        let mut builder = RasterBuilder::new(1);
        builder
            .start_raster_2d(2, 2, 0.0, 2.0, 1.0, -1.0, 0.0, 0.0, None)
            .unwrap();
        builder
            .start_band(StartBandArgs {
                name: Some("hypercube"),
                ..StartBandArgs::new(
                    &["time", "level", "y", "x"],
                    &[2, 2, 2, 2],
                    BandDataType::UInt8,
                )
            })
            .unwrap();
        builder.band_data_writer().append_value(&data);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();
        let raster_array = builder.finish().unwrap();
        let raster = single_raster(&raster_array);

        let (band_count, reconstructed) = with_gdal(|gdal| {
            let dataset = unsafe { raster_ref_to_gdal_mem(gdal, &raster, &[1]) }?;
            let band_count = dataset.raster_count();
            let layout = GdalBandLayout::from_raster(&raster, &[1])?;
            let reconstructed = crate::utils::gdal_dataset_to_nd_raster(&dataset, &layout)?;
            Ok((band_count, reconstructed))
        })
        .unwrap();

        assert_eq!(band_count, 4); // 2 * 2 planes
        let rt = single_raster(&reconstructed);
        let band = rt.band(0).unwrap();
        assert_eq!(band.dim_names(), vec!["time", "level", "y", "x"]);
        assert_eq!(band.shape(), &[2, 2, 2, 2]);
        assert_eq!(
            band.nd_buffer().unwrap().as_contiguous().unwrap(),
            &data[..]
        );
    }

    #[test]
    fn test_raster_ref_to_gdal_mem_rejects_non_trailing_spatial_pair() {
        // Spatial axes not innermost: ["y","x","time"]. The raster's spatial
        // grid is still satisfied (y, x present at the right sizes), so the
        // builder accepts it, but the GDAL bridge requires the spatial pair to
        // be the trailing two dims.
        let mut builder = RasterBuilder::new(1);
        builder
            .start_raster_2d(2, 2, 0.0, 2.0, 1.0, -1.0, 0.0, 0.0, None)
            .unwrap();
        builder
            .start_band(StartBandArgs::new(
                &["y", "x", "time"],
                &[2, 2, 3],
                BandDataType::UInt8,
            ))
            .unwrap();
        builder
            .band_data_writer()
            .append_value(vec![0u8; 2 * 2 * 3]);
        builder.finish_band().unwrap();
        builder.finish_raster().unwrap();
        let raster_array = builder.finish().unwrap();
        let raster = single_raster(&raster_array);

        let err = with_gdal(|gdal| unsafe { raster_ref_to_gdal_mem(gdal, &raster, &[1]) })
            .err()
            .unwrap();
        assert!(
            err.to_string().contains("trailing two dims are a"),
            "got: {err}"
        );
    }
}
