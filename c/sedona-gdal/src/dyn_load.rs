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

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;

use crate::errors::GdalInitLibraryError;
use crate::gdal_dyn_bindgen::SedonaGdalApi;

/// Load a single symbol from the library and write it into the given field.
///
/// We load as a raw `*const ()` pointer and transmute to the target function pointer
/// type. This is the standard pattern for dynamic symbol loading where the loaded
/// symbol's signature is known but cannot be expressed as a generic parameter to
/// `Library::get` (because each field has a different signature).
///
/// On failure returns a `GdalInitLibraryError` with the symbol name and the
/// underlying OS error message.
macro_rules! load_fn {
    ($lib:expr, $api:expr, $name:ident) => {
        // The target types here are too verbose to annotate for each call site
        #[allow(clippy::missing_transmute_annotations)]
        {
            $api.$name = Some(unsafe {
                let sym = $lib
                    .get::<*const ()>(concat!(stringify!($name), "\0").as_bytes())
                    .map_err(|e| {
                        GdalInitLibraryError::LibraryError(format!(
                            "Failed to load symbol {}: {}",
                            stringify!($name),
                            e
                        ))
                    })?;
                std::mem::transmute(sym.into_raw().into_raw())
            });
        }
    };
}

/// Try to load a symbol under one of several names (e.g. for C++ mangled
/// symbols) and return whether a match was found, writing the first successful
/// match into `$api.$field`. Unlike [`load_fn!`], it does not error when none
/// resolve — used when a symbol has acceptable alternatives whose presence
/// varies by GDAL version (e.g. the public `MEMCreate` C API vs. the mangled
/// `MEMDataset::Create`), so the caller decides what counts as a fatal miss.
macro_rules! try_load_fn_any {
    ($lib:expr, $api:expr, $field:ident, [$($name:expr),+ $(,)?]) => {{
        let mut found = false;
        $(
            if !found {
                if let Ok(sym) = unsafe { $lib.get::<*const ()>($name) } {
                    // The target types here are too verbose to annotate for each call site
                    #[allow(clippy::missing_transmute_annotations)]
                    {
                        $api.$field = Some(unsafe { std::mem::transmute(sym.into_raw().into_raw()) });
                    }
                    found = true;
                }
            }
        )+
        found
    }};
}

/// Populate all function-pointer fields of [`SedonaGdalApi`] from the given
/// [`Library`] handle.
fn load_all_symbols(lib: &Library, api: &mut SedonaGdalApi) -> Result<(), GdalInitLibraryError> {
    // --- Dataset ---
    load_fn!(lib, api, GDALOpenEx);
    load_fn!(lib, api, GDALClose);
    load_fn!(lib, api, GDALGetRasterXSize);
    load_fn!(lib, api, GDALGetRasterYSize);
    load_fn!(lib, api, GDALGetRasterCount);
    load_fn!(lib, api, GDALGetRasterBand);
    load_fn!(lib, api, GDALGetGeoTransform);
    load_fn!(lib, api, GDALSetGeoTransform);
    load_fn!(lib, api, GDALGetProjectionRef);
    load_fn!(lib, api, GDALSetProjection);
    load_fn!(lib, api, GDALGetSpatialRef);
    load_fn!(lib, api, GDALSetSpatialRef);
    load_fn!(lib, api, GDALCreateCopy);
    load_fn!(lib, api, GDALDatasetCreateLayer);

    // --- Driver ---
    load_fn!(lib, api, GDALAllRegister);
    load_fn!(lib, api, GDALGetDriverByName);
    load_fn!(lib, api, GDALCreate);

    // --- Band ---
    load_fn!(lib, api, GDALAddBand);
    load_fn!(lib, api, GDALRasterIO);
    load_fn!(lib, api, GDALRasterIOEx);
    load_fn!(lib, api, GDALGetRasterDataType);
    load_fn!(lib, api, GDALGetRasterBandXSize);
    load_fn!(lib, api, GDALGetRasterBandYSize);
    load_fn!(lib, api, GDALGetBlockSize);
    load_fn!(lib, api, GDALGetRasterNoDataValue);
    load_fn!(lib, api, GDALGetRasterNoDataValueAsUInt64);
    load_fn!(lib, api, GDALGetRasterNoDataValueAsInt64);
    load_fn!(lib, api, GDALSetRasterNoDataValue);
    load_fn!(lib, api, GDALDeleteRasterNoDataValue);
    load_fn!(lib, api, GDALSetRasterNoDataValueAsUInt64);
    load_fn!(lib, api, GDALSetRasterNoDataValueAsInt64);

    // --- SpatialRef ---
    load_fn!(lib, api, OSRNewSpatialReference);
    load_fn!(lib, api, OSRSetFromUserInput);
    load_fn!(lib, api, OSREPSGTreatsAsLatLong);
    load_fn!(lib, api, OSRGetDataAxisToSRSAxisMapping);
    load_fn!(lib, api, OSRGetAxisMappingStrategy);
    load_fn!(lib, api, OSRSetAxisMappingStrategy);
    load_fn!(lib, api, OSRDestroySpatialReference);
    load_fn!(lib, api, OSRExportToPROJJSON);
    load_fn!(lib, api, OSRExportToWkt);
    load_fn!(lib, api, OSRClone);
    load_fn!(lib, api, OSRRelease);

    // --- Geometry ---
    load_fn!(lib, api, OGR_G_CreateFromWkb);
    load_fn!(lib, api, OGR_G_CreateFromWkt);
    load_fn!(lib, api, OGR_G_ExportToIsoWkb);
    load_fn!(lib, api, OGR_G_WkbSize);
    load_fn!(lib, api, OGR_G_GetEnvelope);
    load_fn!(lib, api, OGR_G_DestroyGeometry);

    // --- Vector / Layer ---
    load_fn!(lib, api, OGR_L_ResetReading);
    load_fn!(lib, api, OGR_L_GetNextFeature);
    load_fn!(lib, api, OGR_L_CreateField);
    load_fn!(lib, api, OGR_L_GetFeatureCount);
    load_fn!(lib, api, OGR_F_GetGeometryRef);
    load_fn!(lib, api, OGR_F_GetFieldIndex);
    load_fn!(lib, api, OGR_F_GetFieldAsDouble);
    load_fn!(lib, api, OGR_F_GetFieldAsInteger);
    load_fn!(lib, api, OGR_F_IsFieldSetAndNotNull);
    load_fn!(lib, api, OGR_F_Destroy);
    load_fn!(lib, api, OGR_Fld_Create);
    load_fn!(lib, api, OGR_Fld_Destroy);

    // --- VSI ---
    load_fn!(lib, api, VSIFileFromMemBuffer);
    load_fn!(lib, api, VSIFCloseL);
    load_fn!(lib, api, VSIUnlink);
    load_fn!(lib, api, VSIGetMemFileBuffer);
    load_fn!(lib, api, VSIFree);
    load_fn!(lib, api, VSIMalloc);

    // --- VRT ---
    load_fn!(lib, api, VRTCreate);
    load_fn!(lib, api, VRTAddSimpleSource);

    // --- Warp / Reproject ---
    load_fn!(lib, api, GDALCreateWarpOptions);
    load_fn!(lib, api, GDALDestroyWarpOptions);
    load_fn!(lib, api, CSLSetNameValue);
    load_fn!(lib, api, GDALReprojectImage);
    load_fn!(lib, api, GDALCreateGenImgProjTransformer);
    load_fn!(lib, api, GDALDestroyGenImgProjTransformer);
    load_fn!(lib, api, GDALSuggestedWarpOutput);
    load_fn!(lib, api, GDALGenImgProjTransform);

    // --- Rasterize / Polygonize ---
    load_fn!(lib, api, GDALRasterizeGeometries);
    load_fn!(lib, api, GDALFPolygonize);
    load_fn!(lib, api, GDALPolygonize);

    // --- Version ---
    load_fn!(lib, api, GDALVersionInfo);

    // --- Config ---
    load_fn!(lib, api, CPLSetThreadLocalConfigOption);

    // --- Error ---
    load_fn!(lib, api, CPLGetLastErrorNo);
    load_fn!(lib, api, CPLGetLastErrorMsg);
    load_fn!(lib, api, CPLErrorReset);

    // --- Data Type ---
    load_fn!(lib, api, GDALGetDataTypeSizeBytes);

    // --- MEM dataset Create ---
    // Prefer the stable public C API `MEMCreate`, which GDAL added upstream for
    // exactly this purpose. It has no `pszFilename` parameter, so it uses its own
    // signature and call path (see `create_mem_dataset`). Fall back to the C++
    // `MEMDataset::Create` mangled symbol for GDAL builds that predate the
    // `MEMCreate` export — that mangled name varies by platform *and* by the
    // `char**` vs `char const* const*` parameter, so relying on it alone
    // re-breaks whenever the mangling changes (as it did in GDAL 3.13).
    // At least one of the two must resolve.
    let have_mem_create = try_load_fn_any!(lib, api, MEMCreate, [b"MEMCreate\0"]);
    let have_mem_dataset_create = try_load_fn_any!(
        lib,
        api,
        MEMDatasetCreate,
        [
            // Linux/macOS, GDAL <= 3.12 (last param `char**`).
            b"_ZN10MEMDataset6CreateEPKciii12GDALDataTypePPc\0",
            // Linux/macOS, GDAL >= 3.13 (last param `char const* const*`).
            b"_ZN10MEMDataset6CreateEPKciii12GDALDataTypePKS1_\0",
            // MSVC.
            b"?Create@MEMDataset@@SAPEAV1@PEBDHHHW4GDALDataType@@PEAPEAD@Z\0",
        ]
    );
    if !have_mem_create && !have_mem_dataset_create {
        return Err(GdalInitLibraryError::LibraryError(
            "Failed to resolve a MEM dataset Create entry point (tried the \
             MEMCreate C API and the MEMDataset::Create mangled names)"
                .to_string(),
        ));
    }

    Ok(())
}

// Keep loaded libraries alive for the process lifetime, including when symbol
// validation fails. PROJ/GDAL dependencies can register pthread_atfork callbacks
// that survive dlclose() on macOS. Unloading a configuration probe then leaves
// fork() calling unmapped code (for example when RStudio starts a subprocess).
// Cache by path so repeated probes and thread-local contexts reuse the handle.
static LIBRARIES: OnceLock<Mutex<HashMap<PathBuf, Arc<Library>>>> = OnceLock::new();

/// Load a GDAL shared library from `path` and populate a [`SedonaGdalApi`] struct.
/// The library remains loaded even after the returned handle is dropped.
pub(crate) fn load_gdal_from_path(
    path: &Path,
) -> Result<(Arc<Library>, SedonaGdalApi), GdalInitLibraryError> {
    let mut libraries = LIBRARIES
        .get_or_init(Default::default)
        .lock()
        .map_err(|e| {
            GdalInitLibraryError::LibraryError(format!("Failed to lock GDAL library cache: {e}"))
        })?;
    let lib = if let Some(lib) = libraries.get(path) {
        lib.clone()
    } else {
        let lib = Arc::new(unsafe { Library::new(path.as_os_str()) }.map_err(|e| {
            GdalInitLibraryError::LibraryError(format!(
                "Failed to load GDAL library from {}: {}",
                path.display(),
                e
            ))
        })?);
        libraries.insert(path.to_path_buf(), lib.clone());
        lib
    };
    drop(libraries);

    let mut api = SedonaGdalApi::default();
    load_all_symbols(&lib, &mut api)?;
    Ok((lib, api))
}

/// Load GDAL symbols from the current process image (equivalent to `dlopen(NULL)`).
///
/// Returns the `(Library, SedonaGdalApi)` pair. The caller is responsible for
/// keeping the `Library` alive for the lifetime of the function pointers.
pub(crate) fn load_gdal_from_current_process(
) -> Result<(Library, SedonaGdalApi), GdalInitLibraryError> {
    let lib = current_process_library()?;
    let mut api = SedonaGdalApi::default();
    load_all_symbols(&lib, &mut api)?;
    Ok((lib, api))
}

/// Open a handle to the current process image.
#[cfg(unix)]
fn current_process_library() -> Result<Library, GdalInitLibraryError> {
    Ok(libloading::os::unix::Library::this().into())
}

#[cfg(windows)]
fn current_process_library() -> Result<Library, GdalInitLibraryError> {
    Ok(libloading::os::windows::Library::this()
        .map_err(|e| {
            GdalInitLibraryError::LibraryError(format!(
                "Failed to open current process handle: {}",
                e
            ))
        })?
        .into())
}

#[cfg(not(any(unix, windows)))]
fn current_process_library() -> Result<Library, GdalInitLibraryError> {
    Err(GdalInitLibraryError::Invalid(
        "current_process_library() is not implemented for this platform. \
    Only Unix and Windows are supported.",
    ))
}

#[cfg(test)]
mod test {
    use super::*;

    /// Loading from an invalid path should return a `LibraryError`.
    #[test]
    fn test_shared_library_error() {
        let err = load_gdal_from_path(Path::new("/not/a/valid/gdal/library.so")).unwrap_err();
        assert!(
            matches!(err, GdalInitLibraryError::LibraryError(_)),
            "Expected LibraryError, got: {err:?}"
        );
        assert!(
            !err.to_string().is_empty(),
            "Error message should not be empty"
        );
    }

    /// Verify that loading from the current process succeeds when GDAL symbols
    /// are linked in (i.e. the `gdal-sys` feature is enabled).
    #[cfg(feature = "gdal-sys")]
    #[test]
    fn test_load_from_current_process() {
        let (_lib, api) = load_gdal_from_current_process()
            .expect("load_gdal_from_current_process should succeed when gdal-sys is linked");

        // Spot-check that key function pointers were resolved.
        assert!(
            api.GDALAllRegister.is_some(),
            "GDALAllRegister should be loaded"
        );
        assert!(api.GDALOpenEx.is_some(), "GDALOpenEx should be loaded");
        assert!(api.GDALClose.is_some(), "GDALClose should be loaded");
    }

    /// Test loading from an explicit shared library path, gated behind an
    /// environment variable. Skips gracefully when the variable is unset.
    #[test]
    fn test_load_from_shared_library() {
        if let Ok(gdal_library) = std::env::var("SEDONA_GDAL_TEST_SHARED_LIBRARY") {
            if !gdal_library.is_empty() {
                let (_lib, api) = load_gdal_from_path(Path::new(&gdal_library))
                    .expect("Should load GDAL from SEDONA_GDAL_TEST_SHARED_LIBRARY");

                assert!(
                    api.GDALAllRegister.is_some(),
                    "GDALAllRegister should be loaded"
                );
                assert!(api.GDALOpenEx.is_some(), "GDALOpenEx should be loaded");
                return;
            }
        }

        println!(
            "Skipping test_load_from_shared_library - \
             SEDONA_GDAL_TEST_SHARED_LIBRARY environment variable not set"
        );
    }
}
