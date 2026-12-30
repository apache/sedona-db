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
use arrow_schema::{DataType, Field};
use datafusion_common::{error::Result, plan_err};
use sedona_common::{sedona_internal_datafusion_err, sedona_internal_err};
use serde_json::Value;
use std::fmt::{Debug, Display};
use std::sync::LazyLock;

/// Re-export for external crates that depended on this enum in this crate
pub use sedona_geometry::types::Edges;

use crate::crs::{Crs, deserialize_crs, deserialize_crs_from_obj, lnglat};
use crate::extension_type::ExtensionType;
use crate::raster::RasterSchema;

/// Data types supported by Sedona that resolve to a concrete Arrow DataType
#[derive(Debug, PartialEq, Clone)]
pub enum SedonaType {
    Arrow(DataType),
    Wkb(Edges, Crs),
    WkbLarge(Edges, Crs),
    WkbView(Edges, Crs),
    Raster,
    /// A column tagged with an Arrow `ARROW:extension:name` this crate
    /// doesn't have built-in support for (e.g. a third-party UDT, or one not
    /// yet implemented here). Carries the raw `(name, storage_type,
    /// metadata)` triple verbatim -- no trait, no registry, nothing to look
    /// up -- so reading this data back never has to choose between
    /// guessing at semantics and refusing to read the column at all. See
    /// `from_extension_type`'s fallback arm for where this is constructed,
    /// and the module-level docs for how an out-of-tree crate uses this to
    /// give its own UDT real identity (type discrimination + a real name in
    /// `DESCRIBE`), without sedona-schema knowing anything about it.
    UnrecognizedExtension(ExtensionType),
}

impl From<DataType> for SedonaType {
    fn from(value: DataType) -> Self {
        Self::Arrow(value)
    }
}

/// Sentinel for [`SedonaType::Wkb`] with planar edges
///
/// This constant is useful when defining type signatures as these ignore the Crs when
/// matching (and `SedonaType::Wkb(...)` is verbose)
pub const WKB_GEOMETRY: SedonaType = SedonaType::Wkb(Edges::Planar, Crs::None);

/// Sentinel for [`SedonaType::WkbLarge`] with planar edges
///
/// See [`WKB_GEOMETRY`]
pub const WKB_LARGE_GEOMETRY: SedonaType = SedonaType::WkbLarge(Edges::Planar, Crs::None);

/// Sentinel for [`SedonaType::WkbView`] with planar edges
///
/// See [`WKB_GEOMETRY`]
pub const WKB_VIEW_GEOMETRY: SedonaType = SedonaType::WkbView(Edges::Planar, Crs::None);

/// Sentinel for [`SedonaType::Wkb`] with spherical edges
///
/// This constant is useful when defining type signatures as these ignore the Crs when
/// matching (and `SedonaType::Wkb(...)` is verbose). Note that [WKB_GEOGRAPHY_WGS84]
/// is likely more appropriate in many cases.
pub const WKB_GEOGRAPHY: SedonaType = SedonaType::Wkb(Edges::Spherical, Crs::None);

/// Sentinel for [`SedonaType::WkbLarge`] with spherical edges
///
/// See [`WKB_GEOGRAPHY`]
pub const WKB_LARGE_GEOGRAPHY: SedonaType = SedonaType::WkbLarge(Edges::Spherical, Crs::None);

/// Sentinel for [`SedonaType::WkbView`] with spherical edges
///
/// See [`WKB_GEOGRAPHY`]
pub const WKB_VIEW_GEOGRAPHY: SedonaType = SedonaType::WkbView(Edges::Spherical, Crs::None);

/// Sentinel for [`SedonaType::Wkb`] with spherical edges and longitude, latitude CRS
///
/// This constant is useful when defining type signatures as these ignore the Crs when
/// matching (and `SedonaType::Wkb(...)` is verbose)
pub static WKB_GEOGRAPHY_WGS84: LazyLock<SedonaType> =
    LazyLock::new(|| SedonaType::Wkb(Edges::Spherical, lnglat()));

/// Sentinel for [`SedonaType::WkbLarge`] with spherical edges and longitude, latitude CRS
///
/// See [`WKB_GEOGRAPHY_WGS84`]
pub static WKB_LARGE_GEOGRAPHY_WGS84: LazyLock<SedonaType> =
    LazyLock::new(|| SedonaType::WkbLarge(Edges::Spherical, lnglat()));

/// Sentinel for [`SedonaType::WkbView`] with spherical edges and longitude, latitude CRS
///
/// This constant is useful when defining type signatures as these ignore the Crs when
/// matching (and `SedonaType::WkbView(...)` is verbose)
pub static WKB_VIEW_GEOGRAPHY_WGS84: LazyLock<SedonaType> =
    LazyLock::new(|| SedonaType::WkbView(Edges::Spherical, lnglat()));

/// Sentinel for [`SedonaType::Raster`]
pub const RASTER: SedonaType = SedonaType::Raster;

/// Sentinel for [SedonaType::new_item_crs] containing [WKB_GEOMETRY]
pub static WKB_GEOMETRY_ITEM_CRS: LazyLock<SedonaType> =
    LazyLock::new(|| SedonaType::new_item_crs(&WKB_GEOMETRY).unwrap());

/// Sentinel for [SedonaType::new_item_crs] containing [WKB_LARGE_GEOMETRY]
pub static WKB_LARGE_GEOMETRY_ITEM_CRS: LazyLock<SedonaType> =
    LazyLock::new(|| SedonaType::new_item_crs(&WKB_LARGE_GEOMETRY).unwrap());

/// Sentinel for [SedonaType::new_item_crs] containing [WKB_VIEW_GEOMETRY]
pub static WKB_VIEW_GEOMETRY_ITEM_CRS: LazyLock<SedonaType> =
    LazyLock::new(|| SedonaType::new_item_crs(&WKB_VIEW_GEOMETRY).unwrap());

/// Sentinel for [SedonaType::new_item_crs] containing [WKB_GEOGRAPHY]
pub static WKB_GEOGRAPHY_ITEM_CRS: LazyLock<SedonaType> =
    LazyLock::new(|| SedonaType::new_item_crs(&WKB_GEOGRAPHY).unwrap());

/// Sentinel for [SedonaType::new_item_crs] containing [WKB_LARGE_GEOGRAPHY]
pub static WKB_LARGE_GEOGRAPHY_ITEM_CRS: LazyLock<SedonaType> =
    LazyLock::new(|| SedonaType::new_item_crs(&WKB_LARGE_GEOGRAPHY).unwrap());

/// Sentinel for [SedonaType::new_item_crs] containing [WKB_VIEW_GEOGRAPHY]
pub static WKB_VIEW_GEOGRAPHY_ITEM_CRS: LazyLock<SedonaType> =
    LazyLock::new(|| SedonaType::new_item_crs(&WKB_VIEW_GEOGRAPHY).unwrap());

/// Create a static value for the [`SedonaType::Raster`] that's initialized exactly once,
/// on first access
static RASTER_DATATYPE: LazyLock<DataType> =
    LazyLock::new(|| DataType::Struct(RasterSchema::fields()));

impl AsRef<SedonaType> for LazyLock<SedonaType> {
    fn as_ref(&self) -> &SedonaType {
        self
    }
}

// Implementation details

impl SedonaType {
    /// Create a new item-level CRS type
    ///
    /// An item level CRS type in SedonaDB is a struct(item: <arbitrary type>, crs: <string view>).
    /// This design was used to minimize the friction of automatically wrapping existing functions
    /// that accept <arbitrary type>. The crs representation is typically an authority:code string;
    /// however, any string that works with [deserialize_crs] is valid. A "missing" CRS (i.e.,
    /// `Crs::None` at the type level) is represented by a null value in the crs array.
    ///
    /// Note that this function strips CRSes from item if they are present. This is to prevent the
    /// item-level CRS type from carrying a CRS itself.
    pub fn new_item_crs(item: &SedonaType) -> Result<SedonaType> {
        let item_sedona_type = match item {
            SedonaType::Wkb(edges, _) => SedonaType::Wkb(*edges, None),
            SedonaType::WkbLarge(edges, _) => SedonaType::WkbLarge(*edges, None),
            SedonaType::WkbView(edges, _) => SedonaType::WkbView(*edges, None),
            _ => {
                return sedona_internal_err!("Can't create item_crs from non-geo type");
            }
        };

        let arrow_type = DataType::Struct(
            vec![
                item_sedona_type.to_storage_field("item", true)?,
                Field::new("crs", DataType::Utf8View, true),
            ]
            .into(),
        );

        Ok(SedonaType::Arrow(arrow_type))
    }

    /// Given a field as it would appear in an external Schema return the appropriate SedonaType
    pub fn from_storage_field(field: &Field) -> Result<SedonaType> {
        match ExtensionType::from_field(field) {
            Some(ext) => Self::from_extension_type(ext),
            None => Ok(Self::Arrow(field.data_type().clone())),
        }
    }

    /// Given an [`ExtensionType`], construct a SedonaType
    pub fn from_extension_type(extension: ExtensionType) -> Result<SedonaType> {
        if extension.extension_name == "geoarrow.wkb" {
            // Only the one extension type whose metadata we actually parse
            // gets that parsing attempted -- an unrecognized extension's
            // metadata is never touched, so a third-party UDT with its own,
            // non-JSON metadata format still degrades gracefully below
            // rather than failing here first.
            let (edges, crs) = deserialize_edges_and_crs(&extension.extension_metadata)?;
            sedona_type_wkb(edges, crs, extension.storage_type)
        } else if extension.extension_name == "sedona.raster" {
            if extension.storage_type == *RASTER_DATATYPE {
                Ok(RASTER)
            } else {
                plan_err!(
                    "This raster column does not have the raster layout this version of SedonaDB \
                     reads. It was probably written by another version: read it with that version, \
                     or create it again from its source. Its storage type is {}",
                    extension.storage_type
                )
            }
        } else {
            // Anything else -- a third-party UDT, or a real Arrow extension
            // type (e.g. geoarrow.point) this crate has no built-in support
            // for -- degrades to a plain, inert holder rather than erroring.
            // Nothing here needs to know what the name means; the raw
            // triple just rides along so the caller can still read the
            // column as its physical type.
            Ok(SedonaType::UnrecognizedExtension(extension))
        }
    }

    /// Construct a [`Field`] as it would appear in an external `RecordBatch`
    pub fn to_storage_field(&self, name: &str, nullable: bool) -> Result<Field> {
        self.extension_type().map_or(
            Ok(Field::new(name, self.storage_type().clone(), nullable)),
            |extension| Ok(extension.to_field(name, nullable)),
        )
    }

    /// Compute the storage [`DataType`] as it would appear in an external `RecordBatch`
    pub fn storage_type(&self) -> &DataType {
        match self {
            SedonaType::Arrow(data_type) => data_type,
            SedonaType::Wkb(_, _) => &DataType::Binary,
            SedonaType::WkbLarge(_, _) => &DataType::LargeBinary,
            SedonaType::WkbView(_, _) => &DataType::BinaryView,
            SedonaType::Raster => &RASTER_DATATYPE,
            SedonaType::UnrecognizedExtension(ext) => &ext.storage_type,
        }
    }

    /// Compute the extension name if this is an Arrow extension type or `None` otherwise.
    ///
    /// Not `&'static str`: an `UnrecognizedExtension`'s name is whatever
    /// arbitrary string a `Field`'s metadata carried, not a compile-time
    /// constant like the built-in variants use.
    pub fn extension_name(&self) -> Option<&str> {
        match self {
            SedonaType::Arrow(_) => None,
            SedonaType::Wkb(_, _) | SedonaType::WkbLarge(_, _) | SedonaType::WkbView(_, _) => {
                Some("geoarrow.wkb")
            }
            SedonaType::Raster => Some("sedona.raster"),
            SedonaType::UnrecognizedExtension(ext) => Some(&ext.extension_name),
        }
    }

    /// Construct the [`ExtensionType`] that represents this type, if any
    pub fn extension_type(&self) -> Option<ExtensionType> {
        match self {
            SedonaType::Wkb(edges, crs)
            | SedonaType::WkbLarge(edges, crs)
            | SedonaType::WkbView(edges, crs) => Some(ExtensionType::new(
                self.extension_name().unwrap(),
                self.storage_type().clone(),
                Some(serialize_edges_and_crs(edges, crs)),
            )),
            SedonaType::Raster => Some(ExtensionType::new(
                self.extension_name().unwrap(),
                self.storage_type().clone(),
                None,
            )),
            // Already exactly the ExtensionType this variant was built from
            // -- no reconstruction needed, just hand the same data back.
            SedonaType::UnrecognizedExtension(ext) => Some(ext.clone()),
            _ => None,
        }
    }

    /// The logical type name for this type
    ///
    /// The logical type name is used in tabular display and schema printing. Notably,
    /// it renders Wkb and WkbView as "geometry" or "geography" depending on the edge
    /// type. For Arrow types, this similarly strips the storage details (e.g.,
    /// both Utf8 and Utf8View types render as "utf8").
    pub fn logical_type_name(&self) -> String {
        match self {
            SedonaType::Wkb(Edges::Planar, _)
            | SedonaType::WkbLarge(Edges::Planar, _)
            | SedonaType::WkbView(Edges::Planar, _) => "geometry".to_string(),
            SedonaType::Wkb(_, _) | SedonaType::WkbLarge(_, _) | SedonaType::WkbView(_, _) => {
                "geography".to_string()
            }
            SedonaType::Raster => "raster".to_string(),
            SedonaType::UnrecognizedExtension(ext) => ext.extension_name.clone(),
            SedonaType::Arrow(data_type) => match data_type {
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => "utf8".to_string(),
                DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
                | DataType::FixedSizeBinary(_) => "binary".to_string(),
                DataType::List(_)
                | DataType::LargeList(_)
                | DataType::ListView(_)
                | DataType::LargeListView(_)
                | DataType::FixedSizeList(_, _) => "list".to_string(),
                DataType::Dictionary(_, value_type) => {
                    SedonaType::Arrow(value_type.as_ref().clone()).logical_type_name()
                }
                DataType::RunEndEncoded(_, value_field) => {
                    match SedonaType::from_storage_field(value_field) {
                        Ok(value_sedona_type) => value_sedona_type.logical_type_name(),
                        Err(_) => format!("{value_field:?}"),
                    }
                }
                _ => {
                    let data_type_str = data_type.to_string();
                    if let Some(params_start) = data_type_str.find('(') {
                        data_type_str[0..params_start].to_string().to_lowercase()
                    } else {
                        data_type_str.to_lowercase()
                    }
                }
            },
        }
    }

    /// Returns True if another physical type matches this one for the purposes of dispatch
    ///
    /// For Arrow types this matches on type equality; for other type it matches on edges
    /// but not crs.
    pub fn match_signature(&self, other: &SedonaType) -> bool {
        match (self, other) {
            (SedonaType::Arrow(data_type), SedonaType::Arrow(other_data_type)) => {
                data_type == other_data_type
            }
            (SedonaType::Wkb(edges, _), SedonaType::Wkb(other_edges, _)) => edges == other_edges,
            (SedonaType::WkbLarge(edges, _), SedonaType::WkbLarge(other_edges, _)) => {
                edges == other_edges
            }
            (SedonaType::WkbView(edges, _), SedonaType::WkbView(other_edges, _)) => {
                edges == other_edges
            }
            (SedonaType::Raster, SedonaType::Raster) => true,
            (SedonaType::UnrecognizedExtension(a), SedonaType::UnrecognizedExtension(b)) => a == b,
            _ => false,
        }
    }

    /// Return the CRS associated with a geometry/geography type.
    pub fn crs(&self) -> &Crs {
        match self {
            SedonaType::Wkb(_, crs)
            | SedonaType::WkbLarge(_, crs)
            | SedonaType::WkbView(_, crs) => crs,
            _ => &Crs::None,
        }
    }

    /// Return this type with its CRS replaced by `crs`
    ///
    /// A geometry or geography keeps its storage and edges. Errors for a type
    /// that carries no CRS.
    pub fn with_crs(&self, crs: Crs) -> Result<SedonaType> {
        match self {
            SedonaType::Wkb(edges, _) => Ok(SedonaType::Wkb(*edges, crs)),
            SedonaType::WkbLarge(edges, _) => Ok(SedonaType::WkbLarge(*edges, crs)),
            SedonaType::WkbView(edges, _) => Ok(SedonaType::WkbView(*edges, crs)),
            _ => sedona_internal_err!("Can't set the CRS of non-geo type {self}"),
        }
    }

    /// Return true if this is an item-level CRS wrapper type.
    ///
    /// The `crs` field must be [`DataType::Utf8View`], which is what
    /// [`SedonaType::new_item_crs`] builds and what every kernel that reads the
    /// field downcasts to. Matching on the field *names* alone would let a
    /// struct carrying, say, a `Utf8` or `Int64` `crs` reach those kernels and
    /// fail there with an internal downcast error instead of being reported as
    /// an ordinary signature mismatch while the query is planned.
    pub fn is_item_crs(&self) -> bool {
        matches!(
            self,
            SedonaType::Arrow(DataType::Struct(fields))
                if fields.len() == 2
                    && fields[0].name() == "item"
                    && fields[1].name() == "crs"
                    && fields[1].data_type() == &DataType::Utf8View
        )
    }
}

// Implementation details for type serialization and display

impl Display for SedonaType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SedonaType::Arrow(data_type) => Display::fmt(data_type, f),
            SedonaType::Wkb(edges, crs) => display_geometry("Wkb", edges, crs, f),
            SedonaType::WkbLarge(edges, crs) => display_geometry("WkbLarge", edges, crs, f),
            SedonaType::WkbView(edges, crs) => display_geometry("WkbView", edges, crs, f),
            SedonaType::Raster => Display::fmt("Raster", f),
            SedonaType::UnrecognizedExtension(ext) => Display::fmt(&ext.extension_name, f),
        }
    }
}

fn display_geometry(
    name: &str,
    edges: &Edges,
    crs: &Crs,
    f: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    let mut params = Vec::new();

    if let Some(crs) = crs {
        params.push(crs.to_string());
    }

    match edges {
        Edges::Planar => {}
        other => {
            params.push(format!("{other:?}"));
        }
    }

    match params.len() {
        0 => write!(f, "{name}")?,
        1 => write!(f, "{name}({})", params[0])?,
        _ => write!(f, "{name}({})", params.join(", "))?,
    }

    Ok(())
}

// Implementation details for importing/exporting types from/to Arrow + metadata

/// Check a storage type for SedonaType::Wkb
fn sedona_type_wkb(edges: Edges, crs: Crs, storage_type: DataType) -> Result<SedonaType> {
    match storage_type {
        DataType::Binary => Ok(SedonaType::Wkb(edges, crs)),
        DataType::LargeBinary => Ok(SedonaType::WkbLarge(edges, crs)),
        DataType::BinaryView => Ok(SedonaType::WkbView(edges, crs)),
        _ => sedona_internal_err!(
            "Expected Wkb type with Binary, LargeBinary, or BinaryView storage but got {}",
            storage_type
        ),
    }
}

/// Parse a GeoArrow metadata string
///
/// Deserializes the extension metadata from a GeoArrow extension type. See
/// https://geoarrow.org/extension-types.html for a full definition of the metadata
/// format.
fn deserialize_edges_and_crs(value: &Option<String>) -> Result<(Edges, Crs)> {
    match value {
        Some(val) => {
            if val.is_empty() || val == "{}" {
                return Ok((Edges::Planar, Crs::None));
            }

            let json_value: Value = serde_json::from_str(val).map_err(|err| {
                sedona_internal_datafusion_err!("Error deserializing GeoArrow metadata: {err}")
            })?;
            if !json_value.is_object() {
                return sedona_internal_err!(
                    "Expected GeoArrow metadata as JSON object but got {}",
                    val
                );
            }

            let edges = match json_value.get("edges") {
                Some(edges_value) => deserialize_edges(edges_value)?,
                None => Edges::Planar,
            };

            let crs = match json_value.get("crs") {
                Some(crs_value) => match &crs_value {
                    Value::Object(_obj) => deserialize_crs_from_obj(crs_value)?,
                    Value::String(s) => deserialize_crs(s)?,
                    Value::Number(s) => deserialize_crs(&s.to_string())?,
                    _ => None,
                },
                None => None,
            };

            Ok((edges, crs))
        }
        None => Ok((Edges::Planar, Crs::None)),
    }
}

/// Create a GeoArrow metadata string
///
/// Deserializes the extension metadata from a GeoArrow extension type. See
/// https://geoarrow.org/extension-types.html for a full definition of the metadata
/// format.
fn serialize_edges_and_crs(edges: &Edges, crs: &Crs) -> String {
    let crs_component = crs
        .as_ref()
        .map(|crs| format!(r#""crs":{}"#, crs.to_json()));

    let edges_component = match edges {
        Edges::Planar => None,
        other => Some(format!(r#""edges":"{other}""#)),
    };

    match (crs_component, edges_component) {
        (None, None) => "{}".to_string(),
        (None, Some(edges)) => format!("{{{edges}}}"),
        (Some(crs), None) => format!("{{{crs}}}"),
        (Some(crs), Some(edges)) => format!("{{{edges},{crs}}}"),
    }
}

/// Deserialize a specific GeoArrow "edges" value
///
/// This must accept all strings produced by `Edges::Display` in `sedona-geometry`.
/// Any new variant added to `Edges` must be handled here, or SedonaDB will reject
/// files it wrote.
fn deserialize_edges(edges: &Value) -> Result<Edges> {
    match edges.as_str() {
        Some(edges_str) => {
            if edges_str == "planar" {
                Ok(Edges::Planar)
            } else if edges_str == "spherical" {
                Ok(Edges::Spherical)
            } else {
                sedona_internal_err!("Unsupported edges value {}", edges_str)
            }
        }
        None => {
            sedona_internal_err!("Unsupported edges JSON type in metadata {}", edges)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::crs::lnglat;

    use super::*;

    #[test]
    fn sedona_type_arrow() {
        let sedona_type = SedonaType::Arrow(DataType::Int32);
        assert_eq!(sedona_type.storage_type(), &DataType::Int32);
        assert_eq!(sedona_type, SedonaType::Arrow(DataType::Int32));
        assert!(sedona_type.match_signature(&SedonaType::Arrow(DataType::Int32)));
        assert!(!sedona_type.match_signature(&SedonaType::Arrow(DataType::Utf8)));
    }

    #[test]
    fn sedona_type_wkb() {
        assert_eq!(WKB_GEOMETRY, WKB_GEOMETRY);
        assert_eq!(
            SedonaType::from_storage_field(&WKB_GEOMETRY.to_storage_field("", true).unwrap())
                .unwrap(),
            WKB_GEOMETRY
        );

        assert!(WKB_GEOMETRY.match_signature(&WKB_GEOMETRY));
    }

    #[test]
    fn sedona_type_wkb_view() {
        assert_eq!(WKB_VIEW_GEOMETRY.storage_type(), &DataType::BinaryView);
        assert_eq!(WKB_VIEW_GEOGRAPHY.storage_type(), &DataType::BinaryView);

        assert_eq!(WKB_VIEW_GEOMETRY, WKB_VIEW_GEOMETRY);
        assert_eq!(WKB_VIEW_GEOGRAPHY, WKB_VIEW_GEOGRAPHY);

        let storage_field = WKB_VIEW_GEOMETRY.to_storage_field("", true).unwrap();
        assert_eq!(
            SedonaType::from_storage_field(&storage_field).unwrap(),
            WKB_VIEW_GEOMETRY
        );
    }

    #[test]
    fn sedona_type_wkb_large() {
        assert_eq!(WKB_LARGE_GEOMETRY.storage_type(), &DataType::LargeBinary);
        assert_eq!(WKB_LARGE_GEOGRAPHY.storage_type(), &DataType::LargeBinary);

        let geometry_field = ExtensionType::new(
            "geoarrow.wkb",
            DataType::LargeBinary,
            Some(r#"{"crs":"EPSG:3857"}"#.to_string()),
        )
        .to_field("geometry", true);
        let geometry = SedonaType::from_storage_field(&geometry_field).unwrap();
        assert_eq!(
            geometry,
            SedonaType::WkbLarge(Edges::Planar, deserialize_crs("EPSG:3857").unwrap())
        );
        assert_eq!(
            geometry.to_storage_field("geometry", true).unwrap(),
            geometry_field
        );

        let geography_field = ExtensionType::new(
            "geoarrow.wkb",
            DataType::LargeBinary,
            Some(r#"{"edges":"spherical","crs":"OGC:CRS84"}"#.to_string()),
        )
        .to_field("geography", true);
        assert_eq!(
            SedonaType::from_storage_field(&geography_field).unwrap(),
            SedonaType::WkbLarge(Edges::Spherical, lnglat())
        );
    }

    #[test]
    fn sedona_type_wkb_geography() {
        assert_eq!(WKB_GEOGRAPHY, WKB_GEOGRAPHY);
        assert_eq!(
            SedonaType::from_storage_field(&WKB_GEOGRAPHY.to_storage_field("", true).unwrap())
                .unwrap(),
            WKB_GEOGRAPHY
        );

        assert!(WKB_GEOGRAPHY.match_signature(&WKB_GEOGRAPHY));
        assert!(!WKB_GEOGRAPHY.match_signature(&WKB_GEOMETRY));
    }

    #[test]
    fn sedona_type_to_string() {
        assert_eq!(SedonaType::Arrow(DataType::Int32).to_string(), "Int32");
        assert_eq!(WKB_GEOMETRY.to_string(), "Wkb");
        assert_eq!(WKB_GEOGRAPHY.to_string(), "Wkb(Spherical)");
        assert_eq!(WKB_LARGE_GEOMETRY.to_string(), "WkbLarge");
        assert_eq!(WKB_LARGE_GEOGRAPHY.to_string(), "WkbLarge(Spherical)");
        assert_eq!(WKB_VIEW_GEOMETRY.to_string(), "WkbView");
        assert_eq!(WKB_VIEW_GEOGRAPHY.to_string(), "WkbView(Spherical)");
        assert_eq!(
            SedonaType::Wkb(Edges::Planar, lnglat()).to_string(),
            "Wkb(ogc:crs84)"
        );

        let projjson_crs = deserialize_crs("{}").unwrap();
        assert_eq!(
            SedonaType::Wkb(Edges::Planar, projjson_crs).to_string(),
            "Wkb({...})"
        );
        assert_eq!(RASTER.to_string(), "Raster");
    }

    #[test]
    fn sedona_logical_type_name() {
        assert_eq!(WKB_GEOMETRY.logical_type_name(), "geometry");
        assert_eq!(WKB_GEOGRAPHY.logical_type_name(), "geography");

        assert_eq!(
            SedonaType::Arrow(DataType::Int32).logical_type_name(),
            "int32"
        );

        assert_eq!(
            SedonaType::Arrow(DataType::Utf8).logical_type_name(),
            "utf8"
        );
        assert_eq!(
            SedonaType::Arrow(DataType::Utf8View).logical_type_name(),
            "utf8"
        );

        assert_eq!(
            SedonaType::Arrow(DataType::Binary).logical_type_name(),
            "binary"
        );
        assert_eq!(
            SedonaType::Arrow(DataType::BinaryView).logical_type_name(),
            "binary"
        );

        assert_eq!(
            SedonaType::Arrow(DataType::Duration(arrow_schema::TimeUnit::Microsecond))
                .logical_type_name(),
            "duration"
        );

        assert_eq!(
            SedonaType::Arrow(DataType::List(
                Field::new("item", DataType::Int32, true).into()
            ))
            .logical_type_name(),
            "list"
        );
        assert_eq!(
            SedonaType::Arrow(DataType::ListView(
                Field::new("item", DataType::Int32, true).into()
            ))
            .logical_type_name(),
            "list"
        );

        assert_eq!(
            SedonaType::Arrow(DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::Binary)
            ))
            .logical_type_name(),
            "binary"
        );

        assert_eq!(
            SedonaType::Arrow(DataType::RunEndEncoded(
                Field::new("ends", DataType::Int32, true).into(),
                Field::new("values", DataType::Binary, true).into()
            ))
            .logical_type_name(),
            "binary"
        );
    }

    #[test]
    fn sedona_type_crs_and_item_crs_helpers() {
        let geometry = SedonaType::Wkb(Edges::Planar, lnglat());
        assert_eq!(geometry.crs(), &lnglat());

        let non_geo = SedonaType::Arrow(DataType::Int32);
        assert_eq!(non_geo.crs(), &Crs::None);

        let utm = deserialize_crs("EPSG:32721").unwrap();
        assert_eq!(
            geometry.with_crs(utm.clone()).unwrap(),
            SedonaType::Wkb(Edges::Planar, utm.clone())
        );
        assert_eq!(
            SedonaType::WkbLarge(Edges::Spherical, Crs::None)
                .with_crs(utm.clone())
                .unwrap(),
            SedonaType::WkbLarge(Edges::Spherical, utm.clone())
        );
        assert_eq!(
            SedonaType::WkbView(Edges::Planar, utm.clone())
                .with_crs(Crs::None)
                .unwrap(),
            SedonaType::WkbView(Edges::Planar, Crs::None)
        );
        assert!(
            non_geo
                .with_crs(utm.clone())
                .unwrap_err()
                .message()
                .contains("Can't set the CRS of non-geo type")
        );
        assert!(
            SedonaType::Raster
                .with_crs(utm)
                .unwrap_err()
                .message()
                .contains("Can't set the CRS of non-geo type")
        );

        let item_crs = SedonaType::new_item_crs(&WKB_GEOMETRY).unwrap();
        assert!(item_crs.is_item_crs());
        assert!(!geometry.is_item_crs());
        assert!(!non_geo.is_item_crs());
    }

    #[test]
    fn item_crs_requires_a_utf8_view_crs_field() {
        let item_field = WKB_GEOMETRY.to_storage_field("item", true).unwrap();
        let with_crs_type = |crs_type: DataType| {
            SedonaType::Arrow(DataType::Struct(
                vec![item_field.clone(), Field::new("crs", crs_type, true)].into(),
            ))
        };

        // What new_item_crs() builds, and what the kernels downcast to.
        assert!(with_crs_type(DataType::Utf8View).is_item_crs());

        // Everything else is a struct that merely has the right field names.
        // Accepting these let them reach a kernel that downcasts the field,
        // which failed there as an internal error rather than being reported
        // as a signature mismatch while the query was planned.
        for crs_type in [DataType::Utf8, DataType::LargeUtf8, DataType::Int64] {
            assert!(
                !with_crs_type(crs_type.clone()).is_item_crs(),
                "a {crs_type:?} crs field should not be an item_crs type"
            );
        }
    }

    #[test]
    fn geoarrow_serialize() {
        assert_eq!(serialize_edges_and_crs(&Edges::Planar, &Crs::None), "{}");
        assert_eq!(
            serialize_edges_and_crs(&Edges::Planar, &lnglat()),
            r#"{"crs":"OGC:CRS84"}"#
        );
        assert_eq!(
            serialize_edges_and_crs(&Edges::Spherical, &Crs::None),
            r#"{"edges":"spherical"}"#
        );
        assert_eq!(
            serialize_edges_and_crs(&Edges::Spherical, &lnglat()),
            r#"{"edges":"spherical","crs":"OGC:CRS84"}"#
        );
        // An EPSG:4326 type-CRS is canonicalized to OGC:CRS84 in metadata (so
        // GeoArrow/GeoParquet stay axis-order-explicit), even though
        // deserialize_crs now preserves the "EPSG:4326" string for round-trips.
        assert_eq!(
            serialize_edges_and_crs(&Edges::Planar, &deserialize_crs("EPSG:4326").unwrap()),
            r#"{"crs":"OGC:CRS84"}"#
        );
        // A non-lnglat authority code is serialized verbatim.
        assert_eq!(
            serialize_edges_and_crs(&Edges::Planar, &deserialize_crs("EPSG:3857").unwrap()),
            r#"{"crs":"EPSG:3857"}"#
        );
    }

    #[test]
    fn geoarrow_serialize_roundtrip() -> Result<()> {
        // Check configuration resulting in empty metadata
        assert_eq!(
            deserialize_edges_and_crs(&Some(serialize_edges_and_crs(&Edges::Planar, &Crs::None)))?,
            (Edges::Planar, Crs::None)
        );

        // Check configuration with non-empty metadata for both edges and crs
        assert_eq!(
            deserialize_edges_and_crs(&Some(serialize_edges_and_crs(
                &Edges::Spherical,
                &lnglat()
            )))?,
            (Edges::Spherical, lnglat())
        );

        Ok(())
    }

    #[test]
    fn geoarrow_deserialize_invalid() {
        let bad_json =
            ExtensionType::new("geoarrow.wkb", DataType::Binary, Some(r#"{"#.to_string()));
        assert!(
            SedonaType::from_extension_type(bad_json)
                .unwrap_err()
                .message()
                .contains("Error deserializing GeoArrow metadata")
        );

        let bad_type =
            ExtensionType::new("geoarrow.wkb", DataType::Binary, Some(r#"[]"#.to_string()));
        assert!(
            SedonaType::from_extension_type(bad_type)
                .unwrap_err()
                .message()
                .contains("Expected GeoArrow metadata as JSON object")
        );

        let bad_edges_type = ExtensionType::new(
            "geoarrow.wkb",
            DataType::Binary,
            Some(r#"{"edges": []}"#.to_string()),
        );
        assert!(
            SedonaType::from_extension_type(bad_edges_type)
                .unwrap_err()
                .message()
                .contains("Unsupported edges JSON type")
        );

        let bad_edges_value = ExtensionType::new(
            "geoarrow.wkb",
            DataType::Binary,
            Some(r#"{"edges": "gazornenplat"}"#.to_string()),
        );
        assert!(
            SedonaType::from_extension_type(bad_edges_value)
                .unwrap_err()
                .message()
                .contains("Unsupported edges value")
        );
    }

    #[test]
    fn raster_of_another_layout_asks_for_it_to_be_created_again() {
        let other = ExtensionType::new("sedona.raster", DataType::Binary, None);
        let err = SedonaType::from_extension_type(other).unwrap_err();
        assert!(!err.to_string().contains("internal error"), "{err}");
        assert!(err.message().contains("create it again"), "{err}");
    }

    /// An extension name this crate has no built-in support for -- a
    /// third-party UDT, or a real Arrow extension type like `geoarrow.point`
    /// -- degrades to `UnrecognizedExtension` rather than erroring.
    #[test]
    fn unrecognized_extension_type_degrades_gracefully_instead_of_erroring() {
        let ext = ExtensionType::new("geoarrow.point", DataType::Binary, None);
        let sedona_type = SedonaType::from_extension_type(ext.clone()).unwrap();
        assert_eq!(sedona_type, SedonaType::UnrecognizedExtension(ext));
    }

    /// The metadata parsing this crate only knows how to do for
    /// `geoarrow.wkb` must never run against an unrecognized extension's
    /// metadata -- a third party's own (non-JSON, or JSON-shaped
    /// differently) metadata format must not be mistaken for ours and fail
    /// to parse before ever reaching the graceful-degradation fallback.
    #[test]
    fn unrecognized_extension_with_non_json_metadata_still_degrades_gracefully() {
        let ext = ExtensionType::new(
            "some.other.format",
            DataType::Utf8,
            Some("not json at all, and that's fine".to_string()),
        );
        let sedona_type = SedonaType::from_extension_type(ext.clone()).unwrap();
        assert_eq!(sedona_type, SedonaType::UnrecognizedExtension(ext));
    }

    /// Full round trip through the same `to_storage_field`/`from_storage_field`
    /// path a real `RecordBatch` schema goes through -- not just the direct
    /// `from_extension_type` constructor.
    #[test]
    fn unrecognized_extension_type_roundtrips_through_a_storage_field() {
        let original = SedonaType::UnrecognizedExtension(ExtensionType::new(
            "myorg.custom_type",
            DataType::Struct(vec![Field::new("x", DataType::Int64, false)].into()),
            None,
        ));
        let field = original.to_storage_field("col", true).unwrap();
        assert_eq!(
            field.metadata().get("ARROW:extension:name"),
            Some(&"myorg.custom_type".to_string())
        );

        let roundtripped = SedonaType::from_storage_field(&field).unwrap();
        assert_eq!(roundtripped, original);
    }

    /// The pretty-printing half of implementing a UDT this way: once a
    /// value carries its real extension name (instead of collapsing to a
    /// bare `Arrow(Struct(...))`), `DESCRIBE`/error messages show that name
    /// instead of a raw struct dump.
    #[test]
    fn unrecognized_extension_type_has_a_real_name_not_a_raw_struct_dump() {
        let sedona_type = SedonaType::UnrecognizedExtension(ExtensionType::new(
            "myorg.custom_type",
            DataType::Struct(vec![Field::new("x", DataType::Int64, false)].into()),
            None,
        ));
        assert_eq!(sedona_type.to_string(), "myorg.custom_type");
        assert_eq!(sedona_type.logical_type_name(), "myorg.custom_type");
        assert_eq!(sedona_type.extension_name(), Some("myorg.custom_type"));
    }

    /// Two different unrecognized extension names -- or the same name with
    /// a different physical storage type -- are different types. This is
    /// the type-discrimination half: a UDT is identified by its declared
    /// name, not by structural shape alone.
    #[test]
    fn unrecognized_extension_types_are_distinguished_by_name_and_storage_type() {
        let tensor = SedonaType::UnrecognizedExtension(ExtensionType::new(
            "myorg.tensor",
            DataType::Struct(vec![Field::new("x", DataType::Int64, false)].into()),
            None,
        ));
        let other_name = SedonaType::UnrecognizedExtension(ExtensionType::new(
            "myorg.other",
            DataType::Struct(vec![Field::new("x", DataType::Int64, false)].into()),
            None,
        ));
        let other_shape = SedonaType::UnrecognizedExtension(ExtensionType::new(
            "myorg.tensor",
            DataType::Struct(vec![Field::new("y", DataType::Int64, false)].into()),
            None,
        ));
        assert!(!tensor.match_signature(&other_name));
        assert!(!tensor.match_signature(&other_shape));
        assert_ne!(tensor, other_name);
        assert_ne!(tensor, other_shape);
    }
}
