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
use datafusion_common::Result;
use sedona_functions::executor::{GenericExecutor, GeometryFactory};

use sedona_geometry::wkb_header::WkbPointLayout;

use crate::tg;

/// A [GenericExecutor] that iterates over [tg::Geom]etries
pub type TgGeomExecutor<'a, 'b> = GenericExecutor<'a, 'b, TgGeomFactory, TgGeomFactory>;

/// [GeometryFactory] implementation for iterating over [tg::Geom]etries
#[derive(Default)]
pub struct TgGeomFactory {
    min_index_bytes: usize,
}

// Below 32 XY pairs, even the smallest WKB encoding cannot contain an indexable series.
const MIN_INDEXABLE_COORD_BYTES: usize = 32 * 2 * size_of::<f64>();

// A short array geometry is cheaper to scan for a single point. Comparisons
// between two lines or rings can benefit from indexes even below this size.
const MIN_ARRAY_INDEX_WKB_BYTES: usize = 2048;

impl GeometryFactory for TgGeomFactory {
    type Geom<'a> = tg::Geom;

    fn try_from_wkb<'a>(&self, bytes: &'a [u8]) -> Result<Self::Geom<'a>> {
        let index = if bytes.len() < self.min_index_bytes {
            tg::IndexType::Unindexed
        } else {
            tg::IndexType::Natural
        };
        Ok(tg::Geom::parse_wkb(bytes, index)?)
    }

    fn for_wkb_peer(peer: Option<&[u8]>) -> Self {
        let min_index_bytes = match peer {
            None => usize::MAX,
            Some(wkb) if matches!(WkbPointLayout::try_from_wkb(wkb), Ok(Some(_))) => {
                MIN_ARRAY_INDEX_WKB_BYTES
            }
            Some(_) => 0,
        };
        Self { min_index_bytes }
    }

    fn try_from_array_wkb<'a>(
        &self,
        bytes: Option<&'a [u8]>,
        peer: Option<&[u8]>,
    ) -> Result<Option<Self::Geom<'a>>> {
        let Some(bytes) = bytes else {
            return Ok(None);
        };
        let factory = if peer.is_none()
            || (MIN_INDEXABLE_COORD_BYTES..MIN_ARRAY_INDEX_WKB_BYTES).contains(&bytes.len())
        {
            Self::for_wkb_peer(peer)
        } else {
            Self::default()
        };
        Ok(Some(factory.try_from_wkb(bytes)?))
    }
}

#[cfg(test)]
mod test {
    use datafusion_expr::ColumnarValue;
    use sedona_schema::datatypes::WKB_GEOMETRY;
    use sedona_testing::create::{create_array_storage, create_array_value, create_scalar_value};

    use super::*;

    #[rstest::rstest]
    #[case(32, false)] // First indexable XY line
    #[case(127, false)] // 2,041 bytes of 2D LineString WKB
    #[case(128, true)] // 2,057 bytes
    fn index_depends_on_peer_and_reuse(#[case] vertices: usize, #[case] index_against_point: bool) {
        let coords = (0..vertices).map(|x| format!("{x} 0")).collect::<Vec<_>>();
        let line = format!("LINESTRING ({})", coords.join(", "));
        let point = "POINT (0 0)";
        let mixed = create_array_value(&[Some(point), Some(&line), None], &WKB_GEOMETRY);
        let lines = create_array_value(&[Some(line.as_str()); 3], &WKB_GEOMETRY);
        let scalar_null = create_scalar_value(None, &WKB_GEOMETRY);
        let scalar_line = create_scalar_value(Some(&line), &WKB_GEOMETRY);
        let scalar_point = create_scalar_value(Some(point), &WKB_GEOMETRY);

        let plain = tg::Geom::parse_wkt(&line, tg::IndexType::Unindexed)
            .unwrap()
            .memsize();
        let indexed = tg::Geom::parse_wkt(&line, tg::IndexType::Natural)
            .unwrap()
            .memsize();
        assert!(indexed > plain);
        let against_point = if index_against_point { indexed } else { plain };

        for (line_arg, peer, expected) in [
            (&lines, &mixed, vec![against_point, indexed, plain]),
            (&lines, &scalar_point, vec![against_point; 3]),
            (&lines, &scalar_null, vec![plain; 3]),
            (&lines, &scalar_line, vec![indexed; 3]),
            (&scalar_line, &mixed, vec![indexed; 3]),
            (&scalar_line, &scalar_point, vec![indexed]),
        ] {
            for swap in [false, true] {
                let mut args = [line_arg.clone(), peer.clone()];
                if swap {
                    args.swap(0, 1);
                }
                let executor = TgGeomExecutor::new(&[WKB_GEOMETRY, WKB_GEOMETRY], &args);
                let mut sizes = Vec::new();
                executor
                    .execute_wkb_wkb_void(|a, b| {
                        sizes.push(if swap { b } else { a }.unwrap().memsize());
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(sizes, expected);
            }
        }
    }

    #[test]
    fn test_executor() {
        let items = vec![
            Some("POINT(0 1)"),
            Some("LINESTRING(1 2,3 4)"),
            Some("POLYGON((0 0,1 0,0 1,0 0))"),
            Some("MULTIPOINT(1 2,3 4)"),
            Some("MULTILINESTRING((1 2,3 4))"),
            Some("MULTIPOLYGON(((0 0,1 0,0 1,0 0)))"),
            Some("GEOMETRYCOLLECTION(POINT(1 2))"),
            None,
        ];
        let args = vec![ColumnarValue::Array(create_array_storage(
            &items,
            &WKB_GEOMETRY,
        ))];

        let expected_items = items
            .iter()
            .map(|item| item.map(|item| item.to_string()))
            .collect::<Vec<_>>();

        // Check the TgGeomFactory
        let mut actual_items = Vec::new();
        let executor = TgGeomExecutor::new(&[WKB_GEOMETRY], &args);
        executor
            .execute_wkb_void(|geo| {
                actual_items.push(geo.map(|geo| geo.to_wkt()));
                Ok(())
            })
            .unwrap();
        assert_eq!(actual_items, expected_items);
    }
}
