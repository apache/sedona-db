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

use crate::tg;

/// A [GenericExecutor] that iterates over [tg::Geom]etries
pub type TgGeomExecutor<'a, 'b> = GenericExecutor<'a, 'b, TgGeomFactory, TgGeomFactory>;

/// [GeometryFactory] implementation for iterating over [tg::Geom]etries
#[derive(Default)]
pub struct TgGeomFactory {}

// For a one-off comparison, building an index can cost more than scanning a
// short ring. Keep indexing larger array geometries, where comparing two
// unindexed lines can require a quadratic number of segment checks.
const MIN_ARRAY_INDEX_WKB_BYTES: usize = 1024;

impl GeometryFactory for TgGeomFactory {
    type Geom<'a> = tg::Geom;

    fn try_from_wkb<'a>(&self, wkb_bytes: &'a [u8]) -> Result<Self::Geom<'a>> {
        let index = if wkb_bytes.len() >= MIN_ARRAY_INDEX_WKB_BYTES {
            tg::IndexType::Natural
        } else {
            tg::IndexType::Unindexed
        };
        Ok(tg::Geom::parse_wkb(wkb_bytes, index)?)
    }

    fn try_from_scalar_wkb<'a>(
        &self,
        wkb_bytes: Option<&'a [u8]>,
    ) -> Result<Option<Self::Geom<'a>>> {
        // The scalar's index can be reused for every row in a batch.
        Ok(wkb_bytes
            .map(|bytes| tg::Geom::parse_wkb(bytes, tg::IndexType::Natural))
            .transpose()?)
    }
}

#[cfg(test)]
mod test {
    use datafusion_expr::ColumnarValue;
    use sedona_schema::datatypes::WKB_GEOMETRY;
    use sedona_testing::create::{create_array_storage, create_array_value, create_scalar_value};

    use super::*;

    #[rstest::rstest]
    #[case(63, false)] // 1,017 bytes of 2D LineString WKB
    #[case(64, true)] // 1,033 bytes
    fn indexes_scalars_and_large_array_elements(
        #[case] vertices: usize,
        #[case] index_array: bool,
    ) {
        let coords = (0..vertices).map(|x| format!("{x} 0")).collect::<Vec<_>>();
        let line = format!("LINESTRING ({})", coords.join(", "));
        let array = create_array_value(&[Some(&line), Some(&line)], &WKB_GEOMETRY);
        let scalar = create_scalar_value(Some(&line), &WKB_GEOMETRY);

        let plain = tg::Geom::parse_wkt(&line, tg::IndexType::Unindexed)
            .unwrap()
            .memsize();
        let indexed = tg::Geom::parse_wkt(&line, tg::IndexType::Natural)
            .unwrap()
            .memsize();
        assert!(indexed > plain);
        let array_size = if index_array { indexed } else { plain };

        for (lhs, rhs, expected) in [
            (&array, &array, (array_size, array_size)),
            (&array, &scalar, (array_size, indexed)),
            (&scalar, &array, (indexed, array_size)),
            (&scalar, &scalar, (indexed, indexed)),
        ] {
            let args = [lhs.clone(), rhs.clone()];
            let executor = TgGeomExecutor::new(&[WKB_GEOMETRY, WKB_GEOMETRY], &args);
            executor
                .execute_wkb_wkb_void(|a, b| {
                    assert_eq!((a.unwrap().memsize(), b.unwrap().memsize()), expected);
                    Ok(())
                })
                .unwrap();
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
