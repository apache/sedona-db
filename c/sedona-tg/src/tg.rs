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
use std::fmt::Display;
use std::sync::OnceLock;

use crate::{error::TgError, tg_bindgen::*};

/// Index types available from tg
///
/// These index types are used to inform the internal index used in geometries
/// to accelerate repeated operations.
#[derive(Debug, Clone, Copy, Default)]
pub enum IndexType {
    /// Do not build an index
    Unindexed,
    /// Use the statically set default
    #[default]
    Default,
    /// Use natural indexing
    Natural,
    /// Use y-stripes indexing
    YStripes,
}

impl IndexType {
    fn to_tg(self) -> tg_index {
        match self {
            IndexType::Unindexed => tg_index_TG_NONE,
            IndexType::Default => tg_index_TG_DEFAULT,
            IndexType::Natural => tg_index_TG_NATURAL,
            IndexType::YStripes => tg_index_TG_YSTRIPES,
        }
    }
}

/// tg Geometry Class
///
/// The Geom is a generic geometry variant like a GeometryTrait, GEOSGeometry,
/// or Wkb. This class wraps a pinned, heap-allocated tg_geom.
pub struct Geom {
    inner: *mut tg_geom,
}

/// Safety: tg is thread-safe, so we mark it as Send + Sync.
unsafe impl Send for Geom {}
unsafe impl Sync for Geom {}

impl Drop for Geom {
    fn drop(&mut self) {
        if self.inner.is_null() {
            return;
        }

        unsafe { tg_geom_free(self.inner) };
    }
}

impl Geom {
    /// Create a [Geom] from well-known text
    pub fn parse_wkt(wkt: &str, index: IndexType) -> Result<Self, TgError> {
        unsafe {
            let inner = tg_parse_wktn_ix(wkt.as_ptr() as _, wkt.len(), index.to_tg());
            Self::try_new(inner)
        }
    }

    /// Create a [Geom] from well-known binary
    pub fn parse_wkb(wkb: &[u8], index: IndexType) -> Result<Self, TgError> {
        unsafe {
            let inner = tg_parse_wkb_ix(wkb.as_ptr(), wkb.len(), index.to_tg());
            Self::try_new(inner)
        }
    }

    unsafe fn try_new(inner: *mut tg_geom) -> Result<Self, TgError> {
        if inner.is_null() {
            return Err(TgError::Memory);
        }

        let geom = Self { inner };
        let err = unsafe { tg_geom_error(geom.inner) };
        if err.is_null() {
            return Ok(geom);
        }

        let c_str = unsafe { std::ffi::CStr::from_ptr(err) };
        Err(TgError::Invalid(c_str.to_string_lossy().into_owned()))
    }

    /// Write this [Geom] as well-known binary into out
    ///
    /// Callers must check the return size to ensure that all bytes were written.
    /// Use [Self::to_wkb] for a slower but more convenient way to obtain the result.
    pub fn write_wkb(&self, out: &mut [u8]) -> usize {
        unsafe { tg_geom_wkb(self.inner, out.as_mut_ptr(), out.len()) }
    }

    /// Write this [Geom] as well-known text into out
    ///
    /// Callers must check the return size to ensure that all bytes were written.
    /// Use [Self::to_wkt] for a slower but more convenient way to obtain the result.
    pub fn write_wkt(&self, out: &mut [u8]) -> usize {
        unsafe { tg_geom_wkt(self.inner, out.as_mut_ptr() as _, out.len()) }
    }

    /// Write this [Geom] to well-known binary as a [Vec]
    #[allow(clippy::uninit_vec)]
    pub fn to_wkb(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let size_required = self.write_wkb(&mut []);
        out.reserve(size_required);
        unsafe {
            out.set_len(size_required);
            self.write_wkb(&mut out);
        }
        out
    }

    /// Write this [Geom] to well-known binary as a [String]
    pub fn to_wkt(&self) -> String {
        let mut out = String::new();
        let size_required = self.write_wkt(&mut []);
        out.reserve(size_required + 1);
        unsafe {
            out.as_mut_vec().set_len(size_required + 1);
            self.write_wkt(out.as_mut_vec());
            out.as_mut_vec().set_len(size_required);
        }
        out
    }

    pub fn memsize(&self) -> usize {
        unsafe { tg_geom_memsize(self.inner) }
    }

    /// Check whether containment predicates can be evaluated correctly for
    /// this geometry and `other` without combining collection components.
    pub fn containment_predicates_supported(&self, other: &Self) -> bool {
        unsafe { tg_geom_containment_predicates_supported(self.inner, other.inner) }
    }
}

impl Display for Geom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_wkt())
    }
}

/// Trait to make operations generic over binary predicates
pub trait BinaryPredicate: std::fmt::Debug + Default {
    fn evaluate(lhs: &Geom, rhs: &Geom) -> Result<bool, TgError>;
}

fn containment_predicate_result(lhs: &Geom, rhs: &Geom, result: bool) -> Result<bool, TgError> {
    if result || lhs.containment_predicates_supported(rhs) {
        Ok(result)
    } else {
        Err(TgError::UnsupportedContainmentPredicate)
    }
}

/// Check for topologicall equal geometries
#[derive(Debug, Default)]
pub struct Equals {}
impl BinaryPredicate for Equals {
    fn evaluate(lhs: &Geom, rhs: &Geom) -> Result<bool, TgError> {
        Ok(unsafe { tg_geom_equals(lhs.inner, rhs.inner) })
    }
}

/// Check if two geometries intersect
#[derive(Debug, Default)]
pub struct Intersects {}
impl BinaryPredicate for Intersects {
    fn evaluate(lhs: &Geom, rhs: &Geom) -> Result<bool, TgError> {
        Ok(unsafe { tg_geom_intersects(lhs.inner, rhs.inner) })
    }
}

/// Check if two geometries do not intersect
#[derive(Debug, Default)]
pub struct Disjoint {}
impl BinaryPredicate for Disjoint {
    fn evaluate(lhs: &Geom, rhs: &Geom) -> Result<bool, TgError> {
        Ok(unsafe { tg_geom_disjoint(lhs.inner, rhs.inner) })
    }
}

/// Check if the left geometry contains the right
#[derive(Debug, Default)]
pub struct Contains {}
impl BinaryPredicate for Contains {
    fn evaluate(lhs: &Geom, rhs: &Geom) -> Result<bool, TgError> {
        let result = unsafe { tg_geom_contains(lhs.inner, rhs.inner) };
        containment_predicate_result(lhs, rhs, result)
    }
}

/// Check if the right geometry contains the left
#[derive(Debug, Default)]
pub struct Within {}
impl BinaryPredicate for Within {
    fn evaluate(lhs: &Geom, rhs: &Geom) -> Result<bool, TgError> {
        let result = unsafe { tg_geom_within(lhs.inner, rhs.inner) };
        containment_predicate_result(lhs, rhs, result)
    }
}

/// Check if the left geometry covers the right geometry
#[derive(Debug, Default)]
pub struct Covers {}
impl BinaryPredicate for Covers {
    fn evaluate(lhs: &Geom, rhs: &Geom) -> Result<bool, TgError> {
        let result = unsafe { tg_geom_covers(lhs.inner, rhs.inner) };
        containment_predicate_result(lhs, rhs, result)
    }
}

/// Check if the right geometry covers the left geometry
#[derive(Debug, Default)]
pub struct CoveredBy {}
impl BinaryPredicate for CoveredBy {
    fn evaluate(lhs: &Geom, rhs: &Geom) -> Result<bool, TgError> {
        let result = unsafe { tg_geom_coveredby(lhs.inner, rhs.inner) };
        containment_predicate_result(lhs, rhs, result)
    }
}

/// Check if the geometries touch but do not otherwise intersect
#[derive(Debug, Default)]
pub struct Touches {}
impl BinaryPredicate for Touches {
    fn evaluate(lhs: &Geom, rhs: &Geom) -> Result<bool, TgError> {
        if !unsafe { tg_geom_touches_supported(lhs.inner, rhs.inner) } {
            return Err(TgError::UnsupportedTouchesPredicate);
        }
        Ok(unsafe { tg_geom_touches(lhs.inner, rhs.inner) })
    }
}

/// Allocator functions for tg
pub type TgMallocFn = unsafe extern "C" fn(usize) -> *mut std::os::raw::c_void;
pub type TgReallocFn =
    unsafe extern "C" fn(*mut std::os::raw::c_void, usize) -> *mut std::os::raw::c_void;
pub type TgFreeFn = unsafe extern "C" fn(*mut std::os::raw::c_void);

/// Set the allocator for tg. This can only be called once.
///
/// # Safety
/// This function must be called prior to calling any other tg functions.
///
/// # Arguments
/// * `malloc` - The malloc function to use
/// * `realloc` - The realloc function to use
/// * `free` - The free function to use
///
/// # Returns
/// * `Ok(())` if the allocator was set successfully
/// * `Err(TgError)` if an allocator has already been set
pub unsafe fn set_allocator(
    malloc: TgMallocFn,
    realloc: TgReallocFn,
    free: TgFreeFn,
) -> Result<(), TgError> {
    static ALLOCATOR_SET: OnceLock<()> = OnceLock::new();

    if ALLOCATOR_SET.set(()).is_ok() {
        unsafe { tg_env_set_allocator(Some(malloc), Some(realloc), Some(free)) };
        Ok(())
    } else {
        Err(TgError::Invalid("Allocator already set".to_string()))
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn deep_copy(geom: &Geom) -> Geom {
        unsafe extern "C" {
            fn tg_geom_copy(geom: *const tg_geom) -> *mut tg_geom;
        }
        // tg_geom_copy returns an independently owned geometry.
        unsafe { Geom::try_new(tg_geom_copy(geom.inner)) }.unwrap()
    }

    #[test]
    fn geom() {
        let geom = Geom::parse_wkt("POINT (0 1)", Default::default()).unwrap();
        assert_eq!(geom.to_wkt(), "POINT(0 1)");
        assert_eq!(deep_copy(&geom).to_wkt(), "POINT(0 1)");

        let wkb = geom.to_wkb();
        assert!(!wkb.is_empty());
        let geom2 = Geom::parse_wkb(&wkb, Default::default()).unwrap();
        assert_eq!(geom2.to_wkt(), "POINT(0 1)");

        assert!(geom.memsize() > 0);
    }

    #[test]
    fn contains_with_shared_polygon() {
        const READERS: usize = 8;
        let inner = Geom::parse_wkt("POLYGON ((1 4,5 4,5 5,1 5,1 4))", IndexType::Natural).unwrap();
        for (wkt, expected) in [
            ("POLYGON ((0 0,6 0,6 6,0 6,0 0))", true),
            // All inner vertices lie in the two arms, but the edges cross the notch.
            ("POLYGON ((0 0,6 0,6 6,4 6,4 2,2 2,2 6,0 6,0 0))", false),
            (
                "POLYGON ((0 0,6 0,6 6,0 6,0 0),(2 4,4 4,4 5,2 5,2 4))",
                false,
            ),
        ] {
            let outer = Geom::parse_wkt(wkt, IndexType::Natural).unwrap();
            let start = std::sync::Barrier::new(READERS);
            let read = |worker: usize| {
                start.wait();
                for round in 0..16 {
                    let copy;
                    let polygon = if (worker + round).is_multiple_of(2) {
                        &outer
                    } else {
                        copy = deep_copy(&outer);
                        &copy
                    };
                    assert_eq!(Contains::evaluate(polygon, &inner).unwrap(), expected);
                }
            };
            std::thread::scope(|scope| {
                for worker in 0..READERS {
                    let read = &read;
                    scope.spawn(move || read(worker));
                }
            });
        }
    }

    #[test]
    fn contains_with_indexed_polygon_copy() {
        // Subdivide one edge of the triangle to exceed the indexing threshold.
        let mut ring: Vec<_> = (0..=32).map(|x| (f64::from(x), 0.0)).collect();
        ring.extend([(0.0, 32.0), (0.0, 0.0)]);
        let wkb = wkb_polygon(&ring);
        let inside = Geom::parse_wkt("POINT (8 8)", IndexType::Default).unwrap();
        let outside = Geom::parse_wkt("POINT (24 24)", IndexType::Default).unwrap();

        let mut previous_size = Geom::parse_wkb(&wkb, IndexType::Unindexed)
            .unwrap()
            .memsize();
        for index in [IndexType::Natural, IndexType::YStripes] {
            let source = Geom::parse_wkb(&wkb, index).unwrap();
            // Natural adds a segment index, and YStripes adds stripes as well.
            assert!(source.memsize() > previous_size, "{index:?}");
            previous_size = source.memsize();
            let copy = deep_copy(&source);
            drop(source);
            assert_eq!(copy.memsize(), previous_size);
            assert!(Contains::evaluate(&copy, &inside).unwrap());
            assert!(!Contains::evaluate(&copy, &outside).unwrap());
        }
    }

    fn test_predicate<Op: BinaryPredicate>(lhs: &str, rhs: &str, expected: bool) {
        let lhs_geom = Geom::parse_wkt(lhs, Default::default()).unwrap();
        let rhs_geom = Geom::parse_wkt(rhs, Default::default()).unwrap();
        if Op::evaluate(&lhs_geom, &rhs_geom).unwrap() != expected {
            panic!(
                "Expected {lhs_geom} {:?} {rhs_geom} == {expected}",
                Op::default()
            )
        }
    }

    #[test]
    fn predicates() {
        test_predicate::<Equals>("POINT (0 1)", "POINT (0 1)", true);
        test_predicate::<Equals>("POINT (0 1)", "POINT (0 0)", false);

        test_predicate::<Intersects>("POINT (0 1)", "POINT (0 1)", true);
        test_predicate::<Intersects>("POINT (0 1)", "POINT (0 0)", false);

        test_predicate::<Disjoint>("POINT (0 1)", "POINT (0 1)", false);
        test_predicate::<Disjoint>("POINT (0 1)", "POINT (0 0)", true);

        test_predicate::<Contains>("POLYGON ((0 0, 5 0, 0 5, 0 0))", "POINT (1 1)", true);
        test_predicate::<Contains>("POLYGON ((0 0, 5 0, 0 5, 0 0))", "POINT (-1 -1)", false);
        test_predicate::<Contains>(
            "POLYGON ((0 0, 3 0, 3 3, 0 3, 0 0), (1 1, 1 2, 2 1, 1 1))",
            "POLYGON ((1 1, 1 2, 2 1, 1 1))",
            false,
        );
        test_predicate::<Contains>("GEOMETRYCOLLECTION (POINT (0 0))", "POINT (0 0)", true);
        test_predicate::<Contains>(
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 0 1))",
            "POINT (0 0)",
            false,
        );
        test_predicate::<Contains>(
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 0 1))",
            "POINT (0 0.5)",
            true,
        );
        test_predicate::<Contains>(
            "GEOMETRYCOLLECTION (POINT (-1 -1), LINESTRING (0 0, 0 1))",
            "POINT (-1 -1)",
            true,
        );
        test_predicate::<Contains>(
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 0 1, 1 0, 0 0)))",
            "POINT (0 0)",
            false,
        );
        test_predicate::<Contains>(
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((0 0, 0 1, 1 0, 0 0)))",
            "POINT (0.25 0.25)",
            true,
        );
        test_predicate::<Contains>(
            "MULTILINESTRING ((0 0, 0 1), (0 0, 1 0))",
            "POINT (0 0)",
            true,
        );
        test_predicate::<Contains>(
            "GEOMETRYCOLLECTION (LINESTRING (0 0, 0 1), POLYGON ((0 0, 0 1, 1 0, 0 0)))",
            "LINESTRING (0 0, 0.25 0.25)",
            true,
        );

        test_predicate::<Within>("POINT (1 1)", "POLYGON ((0 0, 5 0, 0 5, 0 0))", true);
        test_predicate::<Within>("POINT (-1 -1)", "POLYGON ((0 0, 5 0, 0 5, 0 0))", false);
        test_predicate::<Within>(
            "POINT (0 0)",
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 0 1))",
            false,
        );

        test_predicate::<Covers>("POLYGON ((0 0, 5 0, 0 5, 0 0))", "POINT (1 1)", true);
        test_predicate::<Covers>("POLYGON ((0 0, 5 0, 0 5, 0 0))", "POINT (-1 -1)", false);
        test_predicate::<Covers>(
            "POLYGON ((0 0, 3 0, 3 3, 0 3, 0 0), (1 1, 1 2, 2 1, 1 1))",
            "POLYGON ((1 1, 1 2, 2 1, 1 1))",
            false,
        );
        test_predicate::<Covers>(
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 0 1))",
            "POINT (0 0)",
            true,
        );

        test_predicate::<CoveredBy>("POINT (1 1)", "POLYGON ((0 0, 5 0, 0 5, 0 0))", true);
        test_predicate::<CoveredBy>("POINT (-1 -1)", "POLYGON ((0 0, 5 0, 0 5, 0 0))", false);
        test_predicate::<CoveredBy>(
            "POINT (0 0)",
            "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 0 1))",
            true,
        );

        test_predicate::<Touches>("POLYGON ((0 0, 5 0, 0 5, 0 0))", "POINT (0 0)", true);
        test_predicate::<Touches>("POLYGON ((0 0, 5 0, 0 5, 0 0))", "POINT (1 1)", false);
    }

    /// Evaluates the predicate on another thread so that a predicate that never
    /// returns fails the test instead of hanging the test run.
    fn test_predicate_finishes<Op: BinaryPredicate + 'static>(
        lhs: &'static str,
        rhs: &'static str,
        expected: bool,
    ) {
        const PREDICATE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let lhs_geom = Geom::parse_wkt(lhs, Default::default()).unwrap();
            let rhs_geom = Geom::parse_wkt(rhs, Default::default()).unwrap();
            sender
                .send(Op::evaluate(&lhs_geom, &rhs_geom).unwrap())
                .unwrap();
        });
        let result = receiver
            .recv_timeout(PREDICATE_TIMEOUT)
            .unwrap_or_else(|_| panic!("{lhs} {:?} {rhs} did not finish", Op::default()));
        assert_eq!(result, expected, "{lhs} {:?} {rhs}", Op::default());
    }

    #[test]
    fn line_covers_line() {
        // b follows a for one segment, then turns back inside a's bounds
        test_predicate_finishes::<Covers>(
            "LINESTRING (0 0, 1 0, 1 1)",
            "LINESTRING (0 0, 1 0, 0.5 0.5)",
            false,
        );
        test_predicate_finishes::<Equals>(
            "LINESTRING (0 0, 1 0, 0.5 0.5)",
            "LINESTRING (0 0, 1 0, 1 1)",
            false,
        );
        test_predicate_finishes::<Covers>(
            "LINESTRING (0 0, 2 0, 2 2, 0 0)",
            "LINESTRING (0 0, 2 0, 1 1)",
            false,
        );

        // b continues past the end of a
        test_predicate::<Covers>(
            "LINESTRING (0 0, 1 0, 1 1)",
            "LINESTRING (0 0, 1 0, 1 1, 0 1, 0 0)",
            false,
        );
        test_predicate::<Equals>(
            "LINESTRING (0 0, 1 0, 1 1)",
            "LINESTRING (0 0, 1 0, 1 1, 0 1, 0 0)",
            false,
        );
        test_predicate::<Covers>(
            "LINESTRING (0 0, 2 0, 2 2, 0 0)",
            "LINESTRING (0 0, 1 0, 1 1)",
            false,
        );

        // a bends at a vertex that is off b by less than double precision
        let bent = "LINESTRING (0 0, 100000000 99999999, 200000001 199999999)";
        let straight = "LINESTRING (0 0, 200000001 199999999)";
        test_predicate::<Covers>(bent, straight, false);
        test_predicate::<Equals>(bent, straight, false);

        // b ends just off a segment of a, after a vertex of a that is on b
        let a = "LINESTRING (-200000001 -199999999, 100000000 99999999, 200000000 199999999)";
        test_predicate::<Covers>(
            a,
            "LINESTRING (200000000 199999999, 99999999 99999998)",
            false,
        );
        test_predicate::<Covers>(
            a,
            "LINESTRING (99999999 99999998, 200000000 199999999)",
            false,
        );

        // a and b are single segments that are nearly, but not exactly, collinear
        for (lhs, rhs) in [
            (
                "LINESTRING (0 0, 300000004 300000002)",
                "LINESTRING (0 0, 300000001 299999999)",
            ),
            (
                "LINESTRING (0 0, 0 0, 300000004 300000002)",
                "LINESTRING (0 0, 0 0, 300000001 299999999)",
            ),
        ] {
            test_predicate::<Covers>(lhs, rhs, false);
            test_predicate::<Covers>(rhs, lhs, false);
        }

        // b's vertices fall inside segments of a, forward and reversed, and
        // b leaves a by a little at one end; a with and without every vertex
        // repeated
        for a in [
            "LINESTRING (0 0, 1 0, 2 0, 3 0, 4 0, 5 0, 6 0, 7 0, 8 0)",
            "LINESTRING (0 0, 0 0, 1 0, 1 0, 2 0, 2 0, 3 0, 3 0, 4 0, 4 0, 5 0, 5 0, 6 0, 6 0, 7 0, 7 0, 8 0, 8 0)",
        ] {
            for (b, expected) in [
                ("LINESTRING (0.5 0, 2.5 0, 4.5 0, 6.5 0)", true),
                ("LINESTRING (6.5 0, 4.5 0, 2.5 0, 0.5 0)", true),
                ("LINESTRING (0.5 0, 2.5 0, 4.5 0, 6.5 0.000001)", false),
                ("LINESTRING (6.5 0.000001, 4.5 0, 2.5 0, 0.5 0)", false),
            ] {
                test_predicate::<Covers>(a, b, expected);
            }
        }

        // b retraces a, is a reversed a, spans several segments of a, starts
        // a closed a at another vertex, or follows a self-crossing a
        test_predicate::<Covers>(
            "LINESTRING (0 0, 1 0)",
            "LINESTRING (0 0, 1 0, 0.5 0)",
            true,
        );
        test_predicate::<Equals>(
            "LINESTRING (0 0, 1 0, 1 1)",
            "LINESTRING (1 1, 1 0, 0 0)",
            true,
        );
        test_predicate::<Covers>("LINESTRING (0 0, 1 0, 2 0)", "LINESTRING (0 0, 2 0)", true);
        test_predicate::<Equals>(
            "LINESTRING (0 0, 1 0, 1 1, 0 1, 0 0)",
            "LINESTRING (1 0, 1 1, 0 1, 0 0, 1 0)",
            true,
        );
        test_predicate::<Covers>(
            "LINESTRING (0 0, 2 0, 1 -1, 1 1)",
            "LINESTRING (0 0, 1 0, 1 1)",
            true,
        );
    }

    #[test]
    fn intersects() {
        let wkt1 = "POLYGON(\
            (-118.2936175 34.026516,-118.2935834 34.026516,-118.2935834 34.0264634,\
            -118.2935834 34.0263308,-118.2935834 34.0262071,-118.2935834 34.0260835,\
            -118.2935834 34.0259598,-118.2935835 34.02592,-118.2934886 34.02592,\
            -118.2934886 34.0259073,-118.2934259 34.0259073,-118.2934259 34.02592,\
            -118.2933447 34.0259205,-118.2933443 34.0260829,-118.2933442 34.0262066,\
            -118.2933442 34.0263303,-118.2933442 34.0264637,-118.2933442 34.0264907,\
            -118.2933259 34.0264907,-118.2933259 34.0265669,-118.2933035 34.0265669,\
            -118.2931745 34.0265669,-118.2931745 34.0265216,-118.2931693 34.0265191,\
            -118.2931876 34.0263539,-118.2931384 34.0263608,-118.2929819 34.0263827,\
            -118.2929795 34.0264157,-118.292977 34.0266764,-118.2929762 34.026758,\
            -118.2929659 34.026758,-118.2929658 34.0267856,-118.2931085 34.0267856,\
            -118.2931085 34.0267629,-118.2931722 34.0267629,-118.2931722 34.0267683,\
            -118.293303 34.0267683,-118.2934675 34.0267684,-118.2934675 34.0267859,\
            -118.2934684 34.0267859,-118.2935959 34.0267859,-118.2935959 34.0267078,\
            -118.2936175 34.0267078,-118.2936175 34.0265897,-118.2936175 34.026516))";
        let wkt2 = "POINT(-118.2934684 34.0267859)";
        let geom1 = Geom::parse_wkt(wkt1, IndexType::Default).unwrap();
        let geom2 = Geom::parse_wkt(wkt2, IndexType::Default).unwrap();
        let intersects = Intersects::evaluate(&geom1, &geom2).unwrap();
        assert!(intersects);

        let geom1 = Geom::parse_wkt(wkt1, IndexType::YStripes).unwrap();
        let geom2 = Geom::parse_wkt(wkt2, IndexType::Default).unwrap();
        let intersects = Intersects::evaluate(&geom1, &geom2).unwrap();
        assert!(intersects);
    }

    #[test]
    fn intersects_touch_top_edge() {
        let mut pts = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        for i in (0..100).rev() {
            let y = i as f64 / 100.0;
            pts.push((0.0, y));
        }

        let wkt = format!(
            "POLYGON(({}))",
            pts.iter()
                .map(|(x, y)| format!("{x} {y}"))
                .collect::<Vec<_>>()
                .join(",")
        );

        let geom = Geom::parse_wkt(&wkt, IndexType::Default).unwrap();
        let geom2 = Geom::parse_wkt("POINT (0.5 1)", IndexType::Default).unwrap();
        let intersects = Intersects::evaluate(&geom, &geom2).unwrap();
        assert!(intersects);

        // This used to be problematic: https://github.com/tidwall/tg/issues/16
        let geom = Geom::parse_wkt(&wkt, IndexType::YStripes).unwrap();
        let geom2 = Geom::parse_wkt("POINT (0.5 1)", IndexType::Default).unwrap();
        let intersects = Intersects::evaluate(&geom, &geom2).unwrap();
        assert!(intersects);
    }

    #[test]
    fn unsupported_containment_predicates() {
        let collection_with_interacting_components = Geom::parse_wkt(
            "GEOMETRYCOLLECTION (LINESTRING (0 0, 0 1), \
             POLYGON ((0 0, 0 1, 1 0, 0 0)))",
            IndexType::Default,
        )
        .unwrap();
        let component = Geom::parse_wkt("LINESTRING (0 0, 0 1)", IndexType::Default).unwrap();

        assert!(matches!(
            Contains::evaluate(&collection_with_interacting_components, &component),
            Err(TgError::UnsupportedContainmentPredicate)
        ));

        let collection = Geom::parse_wkt(
            "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 1, 0 0)), \
             ((1 0, 2 0, 2 1, 1 1, 1 0)))",
            IndexType::Default,
        )
        .unwrap();
        let line = Geom::parse_wkt("LINESTRING (0.5 0.5, 1.5 0.5)", IndexType::Default).unwrap();

        assert!(!collection.containment_predicates_supported(&line));
        assert!(matches!(
            Contains::evaluate(&collection, &line),
            Err(TgError::UnsupportedContainmentPredicate)
        ));
        assert!(matches!(
            Covers::evaluate(&collection, &line),
            Err(TgError::UnsupportedContainmentPredicate)
        ));
        assert!(matches!(
            Within::evaluate(&line, &collection),
            Err(TgError::UnsupportedContainmentPredicate)
        ));
        assert!(matches!(
            CoveredBy::evaluate(&line, &collection),
            Err(TgError::UnsupportedContainmentPredicate)
        ));
    }

    #[test]
    fn touches_at_shared_collection_endpoint() {
        let lines = Geom::parse_wkt(
            "GEOMETRYCOLLECTION (LINESTRING (0 0, 1 0), LINESTRING (1 0, 2 0))",
            IndexType::Natural,
        )
        .unwrap();
        let shared = Geom::parse_wkt("POINT (1 0)", IndexType::Natural).unwrap();
        for (lhs, rhs) in [(&lines, &shared), (&shared, &lines)] {
            assert!(matches!(
                Touches::evaluate(lhs, rhs),
                Err(TgError::UnsupportedTouchesPredicate)
            ));
        }
    }

    #[test]
    fn touches_mixed_dimension_collection() {
        let gc = "GEOMETRYCOLLECTION (POINT (1 1), LINESTRING (0 0, 1 0))";
        let nested_gc =
            "GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (POINT (1 1)), LINESTRING (0 0, 1 0))";
        let line_crossing_point = "LINESTRING (0 0, 2 2)";
        let poly_containing_point = "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))";
        let poly_touching_point = "POLYGON ((1 1, 3 1, 3 3, 1 3, 1 1))";

        // Issue #1383 cases in both argument orders, including nested collection
        for collection in [gc, nested_gc] {
            for (other, expected) in [
                (line_crossing_point, false),
                (poly_containing_point, false),
                (poly_touching_point, true),
            ] {
                test_predicate::<Touches>(collection, other, expected);
                test_predicate::<Touches>(other, collection, expected);
            }
        }

        // Mixed-dimension GeometryCollection vs GeometryCollection in both orders
        let gc_point_and_far_poly =
            "GEOMETRYCOLLECTION (POINT (1 1), POLYGON ((5 5, 6 5, 6 6, 5 6, 5 5)))";
        let gc_far_point_and_touching_poly =
            "GEOMETRYCOLLECTION (POINT (5 5), POLYGON ((1 1, 3 1, 3 3, 1 3, 1 1)))";
        let gc_line_and_far_point = "GEOMETRYCOLLECTION (LINESTRING (0 0, 1 0), POINT (5 5))";
        let gc_endpoint_and_far_poly =
            "GEOMETRYCOLLECTION (POINT (0 0), POLYGON ((10 10, 11 10, 11 11, 10 11, 10 10)))";
        for (lhs, rhs, expected) in [
            (gc, gc_point_and_far_poly, false),
            (gc, gc_far_point_and_touching_poly, true),
            (gc_line_and_far_point, gc_endpoint_and_far_poly, true),
        ] {
            test_predicate::<Touches>(lhs, rhs, expected);
            test_predicate::<Touches>(rhs, lhs, expected);
        }

        // MultiPoint + LineString where MultiPoint touches polygon and LineString is disjoint
        let mp_and_line = "GEOMETRYCOLLECTION (MULTIPOINT ((0 0), (1 1)), LINESTRING (0 0, 1 0))";
        test_predicate::<Touches>(mp_and_line, poly_touching_point, true);
        test_predicate::<Touches>(poly_touching_point, mp_and_line, true);

        // Polygon + LineString where the line extends past the polygon and only the line meets other
        let poly_and_protruding_line =
            "GEOMETRYCOLLECTION (POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0)), LINESTRING (1 1, 4 1))";
        for (other, expected) in [
            ("POLYGON ((4 0, 6 0, 6 2, 4 2, 4 0))", true),
            ("POLYGON ((2.5 0, 5 0, 5 2, 2.5 2, 2.5 0))", false),
            ("POINT (4 1)", true),
            ("POINT (3 1)", false),
        ] {
            test_predicate::<Touches>(poly_and_protruding_line, other, expected);
            test_predicate::<Touches>(other, poly_and_protruding_line, expected);
        }

        // Collection with an empty higher-dimension member
        let point_and_empty_line = "GEOMETRYCOLLECTION (POINT (1 1), LINESTRING EMPTY)";
        test_predicate::<Touches>(point_and_empty_line, poly_touching_point, true);
        test_predicate::<Touches>(poly_touching_point, point_and_empty_line, true);

        // Interacting components remain guarded as unsupported
        for (lhs_wkt, rhs_wkt) in [
            (
                "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 0))",
                "POINT (0 0)",
            ),
            (
                "GEOMETRYCOLLECTION (POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0)), LINESTRING (0 0, 2 0))",
                "POINT (1 0)",
            ),
        ] {
            let lhs = Geom::parse_wkt(lhs_wkt, IndexType::Natural).unwrap();
            let rhs = Geom::parse_wkt(rhs_wkt, IndexType::Natural).unwrap();
            for (a, b) in [(&lhs, &rhs), (&rhs, &lhs)] {
                assert!(matches!(
                    Touches::evaluate(a, b),
                    Err(TgError::UnsupportedTouchesPredicate)
                ));
            }
        }
    }

    #[test]
    fn overlapping_lines_do_not_touch() {
        test_predicate::<Touches>("LINESTRING (0 0, 1 0)", "LINESTRING (0 0, 2 0)", false);
        test_predicate::<Touches>("LINESTRING (0 0, 2 0)", "LINESTRING (0 0, 1 0)", false);
        test_predicate::<Touches>("LINESTRING (0 0, 1 0)", "LINESTRING (2 0, 0 0)", false);
        test_predicate::<Touches>("LINESTRING (0 0, 1 1)", "LINESTRING (1 1, 0.5 0.5)", false);
        test_predicate::<Touches>("LINESTRING (0 0, 2 0)", "LINESTRING (0 0, 1 0, 2 0)", false);
        test_predicate::<Touches>(
            "MULTILINESTRING ((0 0, 1 0))",
            "LINESTRING (0 0, 2 0)",
            false,
        );
        test_predicate::<Touches>("LINESTRING (0 0, 1 0)", "LINESTRING (0 0, 0 0, 2 0)", false);
        test_predicate::<Touches>(
            "LINESTRING (1 0, 2 0)",
            "LINESTRING (0 0, 2 0, 2 2, 0 0)",
            false,
        );

        // Both endpoints are integer multiples of (969693, 759176).
        let shorter = "LINESTRING (0 0, 623512599 488150168)";
        let longer = "LINESTRING (0 0, 888238788 695405216)";
        test_predicate::<Touches>(shorter, longer, false);
        test_predicate::<Touches>(longer, shorter, false);

        // Lines that only share an endpoint
        test_predicate::<Touches>("LINESTRING (0 0, 1 0)", "LINESTRING (1 0, 2 0)", true);
        test_predicate::<Touches>("LINESTRING (0 0, 0 1)", "LINESTRING (0 0, 0 0, 1 1)", true);

        // Lines that are nearly collinear but only share an endpoint
        let longer = "LINESTRING (0 0, 200000001 199999999)";
        test_predicate::<Touches>("LINESTRING (0 0, 100000000 99999999)", longer, true);
        test_predicate::<Touches>("LINESTRING (100000000 99999999, 0 0)", longer, true);
        test_predicate::<Touches>("MULTILINESTRING ((0 0, 100000000 99999999))", longer, true);
        // Endpoint is nearly on `longer` (cross product -1) so the lines cross in their interiors
        test_predicate::<Touches>(
            "LINESTRING (100000000 99999999, 150000000 149999999)",
            longer,
            false,
        );
        test_predicate::<Touches>(
            "MULTILINESTRING ((100000000 99999999, 150000000 149999999))",
            longer,
            false,
        );
        // Decimal endpoint (1, 0.1) lies slightly above (0, 0)-(5, 0.5) in binary64, so
        // the lines only meet at (0, 0).
        let decimal_a = "LINESTRING (0 0, 5 0.5)";
        let decimal_b = "LINESTRING (0 0, 1 1, 1 0.1)";
        test_predicate::<Touches>(decimal_a, decimal_b, true);
        test_predicate::<Touches>(decimal_b, decimal_a, true);
        test_predicate::<Touches>("MULTILINESTRING ((0 0, 5 0.5))", decimal_b, true);
        test_predicate::<Touches>(decimal_b, "MULTILINESTRING ((0 0, 5 0.5))", true);

        // Shared junction in a MultiLineString cancels by Mod-2 rule (not a boundary)
        let joined_multi = "MULTILINESTRING ((0 0, 1 0), (1 0, 2 0))";
        test_predicate::<Touches>(joined_multi, "LINESTRING (1 -1, 1 1)", false);
        test_predicate::<Touches>("LINESTRING (1 -1, 1 1)", joined_multi, false);
        test_predicate::<Touches>(joined_multi, "LINESTRING (1 0, 1 1)", true);
        test_predicate::<Touches>("LINESTRING (1 0, 1 1)", joined_multi, true);
    }

    // WKB builders for multi geometries with empty members, which WKT can't
    // express for every type (e.g. an empty point inside a MULTIPOINT)
    fn wkb_header(type_id: u32) -> Vec<u8> {
        let mut out = vec![1u8];
        out.extend(type_id.to_le_bytes());
        out
    }

    fn wkb_point(x: f64, y: f64) -> Vec<u8> {
        let mut out = wkb_header(1);
        out.extend(x.to_le_bytes());
        out.extend(y.to_le_bytes());
        out
    }

    fn wkb_line(type_id: u32, coords: &[(f64, f64)]) -> Vec<u8> {
        let mut out = wkb_header(type_id);
        out.extend((coords.len() as u32).to_le_bytes());
        for (x, y) in coords {
            out.extend(x.to_le_bytes());
            out.extend(y.to_le_bytes());
        }
        out
    }

    fn wkb_polygon(ring: &[(f64, f64)]) -> Vec<u8> {
        let mut out = wkb_header(3);
        if ring.is_empty() {
            out.extend(0u32.to_le_bytes());
            return out;
        }
        out.extend(1u32.to_le_bytes());
        out.extend(wkb_line(2, ring)[5..].iter());
        out
    }

    fn wkb_collection(type_id: u32, children: &[Vec<u8>]) -> Vec<u8> {
        let mut out = wkb_header(type_id);
        out.extend((children.len() as u32).to_le_bytes());
        for child in children {
            out.extend(child);
        }
        out
    }

    fn test_predicate_wkb<Op: BinaryPredicate>(lhs: &[u8], rhs: &[u8], expected: bool) {
        let lhs_geom = Geom::parse_wkb(lhs, Default::default()).unwrap();
        let rhs_geom = Geom::parse_wkb(rhs, Default::default()).unwrap();
        assert_eq!(
            Op::evaluate(&lhs_geom, &rhs_geom).unwrap(),
            expected,
            "{lhs_geom} {:?} {rhs_geom}",
            Op::default()
        );
    }

    #[test]
    fn empty_collection_members() {
        let square = [
            (-1.0, -1.0),
            (2.0, -1.0),
            (2.0, 2.0),
            (-1.0, 2.0),
            (-1.0, -1.0),
        ];
        let polygon = wkb_polygon(&square);
        let segment = [(0.0, 0.0), (1.0, 0.0)];
        let line = wkb_line(2, &segment);
        let empty_point = wkb_point(f64::NAN, f64::NAN);
        let empty_line = wkb_line(2, &[]);
        let empty_polygon = wkb_polygon(&[]);

        // An empty LineString or Polygon member used to crash the containment predicates
        let lines = wkb_collection(5, &[line.clone(), empty_line.clone()]);
        test_predicate_wkb::<Contains>(&polygon, &lines, true);
        test_predicate_wkb::<Covers>(&polygon, &lines, true);
        test_predicate_wkb::<Within>(&lines, &polygon, true);
        test_predicate_wkb::<CoveredBy>(&lines, &polygon, true);
        test_predicate_wkb::<Equals>(&line, &lines, true);

        let triangle = wkb_polygon(&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)]);
        let polygons = wkb_collection(6, &[triangle, empty_polygon.clone()]);
        test_predicate_wkb::<Contains>(&polygon, &polygons, true);
        test_predicate_wkb::<Within>(&polygons, &polygon, true);

        let only_empty = wkb_collection(5, std::slice::from_ref(&empty_line));
        test_predicate_wkb::<Contains>(&polygon, &only_empty, false);
        test_predicate_wkb::<Intersects>(&polygon, &only_empty, false);

        // An empty point member used to be read as POINT (0 0)
        let points = wkb_collection(4, &[wkb_point(0.5, 0.5), empty_point.clone()]);
        test_predicate_wkb::<Intersects>(&line, &points, false);
        test_predicate_wkb::<Disjoint>(&line, &points, true);
        test_predicate_wkb::<Touches>(&line, &points, false);
        test_predicate_wkb::<Contains>(&wkb_point(0.5, 0.5), &points, true);
        let only_empty_points = wkb_collection(4, std::slice::from_ref(&empty_point));
        test_predicate_wkb::<Intersects>(&line, &only_empty_points, false);
        test_predicate_wkb::<Contains>(&polygon, &only_empty_points, false);

        // An empty member of a GeometryCollection
        let collection = wkb_collection(7, &[wkb_point(0.5, 0.5), empty_line]);
        test_predicate_wkb::<Contains>(&wkb_point(0.5, 0.5), &collection, true);
        test_predicate_wkb::<Equals>(&wkb_point(0.5, 0.5), &collection, true);
        let collection = wkb_collection(7, &[line.clone(), empty_polygon]);
        test_predicate_wkb::<Contains>(&line, &collection, true);
    }

    #[test]
    fn line_along_polygon_boundary() {
        let check = |poly: &str, line: &str, contains: bool, covers: bool| {
            test_predicate::<Contains>(poly, line, contains);
            test_predicate::<Within>(line, poly, contains);
            test_predicate::<Covers>(poly, line, covers);
            test_predicate::<CoveredBy>(line, poly, covers);
        };

        let square = "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))";
        for (line, contains, covers) in [
            ("LINESTRING (0 0, 1 0, 1 1)", true, true),
            ("LINESTRING (0 1, 0 0, 2 0, 1.5 0.5)", true, true),
            ("LINESTRING (0 0, 1 0, 1 2)", true, true),
            ("LINESTRING (0 0, 2 0, 1 1, 0 0)", true, true),
            ("LINESTRING (0 0, 0 0, 1 1)", true, true),
            ("LINESTRING (1 1, 1 1)", true, true),
            ("LINESTRING (0 0, 2 0)", false, true),
            ("LINESTRING (0 0, 2 0, 2 2, 0 2, 0 0)", false, true),
            ("LINESTRING (0 0, 0 0)", false, true),
            ("LINESTRING (0 0, 1 0, 1 1, 1 3)", false, false),
        ] {
            check(square, line, contains, covers);
        }

        let split_edge_square = "POLYGON ((1 0, 2 0, 2 2, 0 2, 0 0, 1 0))";
        check(split_edge_square, "LINESTRING (0 0, 2 0)", false, true);
        check(split_edge_square, "LINESTRING (0 0, 2 0, 1 1)", true, true);

        for l_shape in [
            "POLYGON ((0 0, 2 0, 2 2, 1 2, 1 1, 0 1, 0 0))",
            "POLYGON ((1 2, 2 2, 2 0, 0 0, 0 1, 1 1, 1 2))",
            "POLYGON ((1 1, 0 1, 0 0, 2 0, 2 2, 1 2, 1 1))",
        ] {
            for (line, contains, covers) in [
                ("LINESTRING (0 1, 1 1, 1.5 1.5)", true, true),
                ("LINESTRING (1 0, 1 2)", true, true),
                ("LINESTRING (1 2, 1 0)", true, true),
                ("LINESTRING (0 0, 1 0, 1 2)", true, true),
                ("LINESTRING (0.5 0.5, 1 0, 1 2)", true, true),
                ("LINESTRING (0 1, 2 1)", true, true),
                ("LINESTRING (0 1, 1 1, 1 2)", false, true),
                ("LINESTRING (0 1, 1 2)", false, false),
                ("LINESTRING (0 0, 0 1, 1 2)", false, false),
            ] {
                check(l_shape, line, contains, covers);
            }
            test_predicate::<Touches>(l_shape, "LINESTRING (1 0, 1 2)", false);
            test_predicate::<Touches>(l_shape, "LINESTRING (1 2, 1 0)", false);
        }

        for c_shape in [
            "POLYGON ((0 0, 3 0, 3 1, 1 1, 1 2, 3 2, 3 3, 0 3, 0 0))",
            "POLYGON ((0 0, 4 0, 3 1, 1 1, 1 2, 3 2, 4 3, 0 3, 0 0))",
        ] {
            check(c_shape, "LINESTRING (3 1, 3 2)", false, false);
        }

        for (poly, line, contains, covers) in [
            (
                "POLYGON ((0 0, 4 0, 4 4, 2 2, 0 4, 0 0))",
                "LINESTRING (0 2, 4 2)",
                true,
                true,
            ),
            (
                "POLYGON ((0 0, 4 0, 4 4, 3 4, 3.5 2, 2 2, 1 4, 0 4, 0 0))",
                "LINESTRING (1 0, 3 4)",
                false,
                false,
            ),
            (
                "POLYGON ((0 0, 5 0, 5 4, 2 4, 2 2, 1 2, 1 4, 0 4, 0 0))",
                "LINESTRING (0.5 3, 4.5 3)",
                false,
                false,
            ),
        ] {
            check(poly, line, contains, covers);
        }

        let with_hole = "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 3 1, 3 3, 1 3, 1 1))";
        check(with_hole, "LINESTRING (0 0, 2 0, 2 0.5)", true, true);
        check(with_hole, "LINESTRING (1 1, 3 1, 3.5 1)", true, true);
        check(with_hole, "LINESTRING (1 1, 4 1)", true, true);
        check(with_hole, "LINESTRING (3 3, 0 3)", true, true);
        check(with_hole, "LINESTRING (0 1, 3 1)", true, true);
        check(with_hole, "LINESTRING (1 1, 3 1, 3 3)", false, true);

        check(
            "POLYGON ((0 0, 5 0, 5 5, 0 5, 0 0), (1 1, 2 1, 2 2, 1 2, 1 1))",
            "LINESTRING (0.5 1.5, 4.5 1.5)",
            false,
            false,
        );
        check(
            "POLYGON ((0 0, 4 0, 4 4, 2 4, 2 2, 0 2, 0 0), \
             (2.5 0.5, 3.5 0.5, 3.5 1.5, 2.5 1.5, 2.5 0.5))",
            "LINESTRING (0 2, 4 2)",
            true,
            true,
        );

        let with_concave_hole =
            "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (1 1, 3 1, 3 3, 2 3, 2 2, 1 2, 1 1))";
        for (line, contains, covers) in [
            ("LINESTRING (2 1, 2 2)", false, false),
            ("LINESTRING (2 1, 2 3)", false, false),
            ("LINESTRING (2 2, 3 2)", false, false),
            ("LINESTRING (0 0, 2 0, 2 1, 2 2)", false, false),
            ("LINESTRING (1 2, 2 3)", true, true),
        ] {
            check(with_concave_hole, line, contains, covers);
        }

        let touching_concave_holes = "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), \
            (1 1, 3 1, 3 3, 2 3, 2 2, 1 2, 1 1), \
            (0.5 2, 1 2, 1 2.5, 0.5 2.5, 0.5 2))";
        check(
            touching_concave_holes,
            "LINESTRING (0.5 2, 1 2, 2 3)",
            true,
            true,
        );
        let concave_hole_touches_ext = "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), \
            (0 2, 1 1, 3 1, 3 3, 2 3, 2 2, 0 2))";
        check(
            concave_hole_touches_ext,
            "LINESTRING (0 0, 0 2, 2 3)",
            true,
            true,
        );

        for (poly, line, contains, covers, touches) in [
            (
                "POLYGON ((0 0, 1 5, 0 7, 0 0))",
                "LINESTRING (0 0, 0.2 1, 1 5)",
                false,
                false,
                true,
            ),
            (
                "POLYGON ((0 0, 1 5, 0 7, 0 0))",
                "LINESTRING (0 0, 0.2 1, 0.6 3, 1 5)",
                false,
                false,
                false,
            ),
            (
                "POLYGON ((1 5, 0 7, 0 0, 1 5))",
                "LINESTRING (0 0, 0.2 1, 0.6 3, 1 5)",
                false,
                false,
                false,
            ),
            (
                "POLYGON ((0 0, 1 5, 0 7, 0 0))",
                "LINESTRING (0.2 1, 0.6 3)",
                false,
                false,
                false,
            ),
            (
                "POLYGON ((0 0, 1 5, 5 5, 5 0, 0 0))",
                "LINESTRING (0.2 1, 0.4 2)",
                true,
                true,
                false,
            ),
            (
                "POLYGON ((0 0, 1 5, 5 5, 5 0, 0 0), (2 2, 3 2, 3 3, 2 3, 2 2))",
                "LINESTRING (0.2 1, 0.4 2)",
                true,
                true,
                false,
            ),
            (
                "POLYGON ((0 0, 3 1, 3 4, 0 4, 0 0))",
                "LINESTRING (0 0, 1 0.3333333333333333, 3 1)",
                false,
                false,
                true,
            ),
            (
                "POLYGON ((0 0, 3 1, 3 4, 2 4, 2 3, 1 3, 1 4, 0 4, 0 0))",
                "LINESTRING (0 0, 1 0.3333333333333333, 3 1)",
                false,
                false,
                true,
            ),
            (
                "POLYGON ((0 0, 1 5, 0 7, 0 0))",
                "LINESTRING (0 0, 0.25 1.25, 0.5 2.5, 1 5)",
                false,
                true,
                true,
            ),
            (
                "POLYGON ((0 0, 1 5, 0 7, 0 0))",
                "LINESTRING (0.25 1.25, 0.75 3.75)",
                false,
                true,
                true,
            ),
            (
                "POLYGON ((0 0, 1 5, 0 7, 0 0))",
                "LINESTRING (0 0, 0.25 1.25, 0.25 3)",
                true,
                true,
                false,
            ),
            (
                "POLYGON ((0 0, 888238788 695405216, 0 695405216, 0 0))",
                "LINESTRING (0 0, 623512599 488150168, 888238788 695405216)",
                false,
                true,
                true,
            ),
            (
                "POLYGON ((0 0, 888238788 695405216, 0 695405216, 0 0))",
                "LINESTRING (0 0, 623512599 488150168, 400000000 500000000)",
                true,
                true,
                false,
            ),
        ] {
            check(poly, line, contains, covers);
            test_predicate::<Touches>(poly, line, touches);
        }

        let hole_touches_ext = "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0), (0 2, 2 1, 2 3, 0 2))";
        check(hole_touches_ext, "LINESTRING (0 0, 0 2, 2 1)", false, true);
        check(
            hole_touches_ext,
            "LINESTRING (0 0, 0 2, 2 1, 2 0.5)",
            true,
            true,
        );

        let two_touching_holes = "POLYGON ((0 0, 6 0, 6 6, 0 6, 0 0), \
            (1 1, 3 1, 3 3, 1 3, 1 1), (3 3, 5 3, 5 5, 3 5, 3 3))";
        check(
            two_touching_holes,
            "LINESTRING (1 3, 3 3, 5 3)",
            false,
            true,
        );
        check(two_touching_holes, "LINESTRING (1 3, 5 3)", false, true);
        check(two_touching_holes, "LINESTRING (1 3, 5.5 3)", true, true);

        let notch_midpoint = "POLYGON ((0 0, 2 0, 2 4, 1 4, 0.7 2, 0 4, 0 0))";
        for line in ["LINESTRING (0.4 0, 1 4)", "LINESTRING (1 4, 0.4 0)"] {
            check(notch_midpoint, line, true, true);
            test_predicate::<Touches>(notch_midpoint, line, false);
        }
        let ulp_slit = "POLYGON ((0 0, 3 0, 3 2, 1.0000000000000002 2, \
            1.0000000000000002 1, 1 1, 1 2, 0 2, 0 0))";
        check(ulp_slit, "LINESTRING (0 2, 3 2)", false, false);
        test_predicate::<Touches>(ulp_slit, "LINESTRING (0 2, 3 2)", true);

        let concave_hole_outer = "POLYGON ((-1 -1, 5 -1, 5 5, -1 5, -1 -1), \
            (0 0, 4 0, 4 4, 2 2, 0 4, 0 0))";
        for (inner, expected) in [
            ("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))", false),
            ("POLYGON ((0 0, 4 0, 4 4, 2 2, 0 4, 0 0))", false),
            ("POLYGON ((0 4, 2 2, 4 4, 0 4))", true),
            (
                "POLYGON ((-0.5 -0.5, 4.5 -0.5, 4.5 4.5, -0.5 4.5, -0.5 -0.5), \
                 (0 0, 4 0, 4 4, 0 4, 0 0))",
                true,
            ),
            (
                "POLYGON ((-0.5 -0.5, 4.5 -0.5, 4.5 4.5, -0.5 4.5, -0.5 -0.5), \
                 (1 0.5, 3 0.5, 3 1.5, 1 1.5, 1 0.5))",
                false,
            ),
        ] {
            check(concave_hole_outer, inner, expected, expected);
        }

        let multi_poly = "MULTIPOLYGON (((0 0, 2 0, 2 2, 0 2, 0 0)), \
            ((10 0, 12 0, 12 2, 10 2, 10 0)))";
        check(multi_poly, "LINESTRING (0 0, 1 0, 1 1)", true, true);
        check(
            multi_poly,
            "MULTILINESTRING ((0 0, 1 0), (10 0, 11 0, 11 1))",
            true,
            true,
        );
        check(
            multi_poly,
            "MULTILINESTRING ((0 0, 1 0), (10 0, 11 0))",
            false,
            true,
        );

        let mut pts = Vec::new();
        for i in 0..16 {
            pts.push(format!("{} 0", 2.0 * i as f64 / 16.0));
        }
        for i in 0..16 {
            pts.push(format!("2 {}", 2.0 * i as f64 / 16.0));
        }
        for i in 0..16 {
            pts.push(format!("{} 2", 2.0 - 2.0 * i as f64 / 16.0));
        }
        for i in 0..16 {
            pts.push(format!("0 {}", 2.0 - 2.0 * i as f64 / 16.0));
        }
        pts.push("0 0".to_string());
        let indexed_square = format!("POLYGON (({}))", pts.join(", "));
        let mut comb_pts = vec!["0 0".to_string(), "42 0".to_string(), "42 4".to_string()];
        for k in (1..=20).rev() {
            let x = k * 2;
            comb_pts.push(format!("{x} 4"));
            comb_pts.push(format!("{x} 2"));
            comb_pts.push(format!("{} 2", x - 1));
            comb_pts.push(format!("{} 4", x - 1));
        }
        comb_pts.push("0 4".to_string());
        comb_pts.push("0 0".to_string());
        let comb = format!("POLYGON (({}))", comb_pts.join(", "));
        for index_type in [
            IndexType::Unindexed,
            IndexType::Natural,
            IndexType::YStripes,
        ] {
            let poly = Geom::parse_wkt(&indexed_square, index_type).unwrap();
            let inside = Geom::parse_wkt("LINESTRING (0 0, 1 0, 1 1)", index_type).unwrap();
            let on_edge = Geom::parse_wkt("LINESTRING (0 0, 2 0)", index_type).unwrap();
            assert!(Contains::evaluate(&poly, &inside).unwrap());
            assert!(Within::evaluate(&inside, &poly).unwrap());
            assert!(!Contains::evaluate(&poly, &on_edge).unwrap());
            assert!(!Within::evaluate(&on_edge, &poly).unwrap());
            assert!(Covers::evaluate(&poly, &on_edge).unwrap());

            let comb_geom = Geom::parse_wkt(&comb, index_type).unwrap();
            let comb_in = Geom::parse_wkt("LINESTRING (0 2, 42 2)", index_type).unwrap();
            let comb_gaps = Geom::parse_wkt("LINESTRING (0 4, 42 4)", index_type).unwrap();
            assert!(Contains::evaluate(&comb_geom, &comb_in).unwrap());
            assert!(Within::evaluate(&comb_in, &comb_geom).unwrap());
            assert!(Covers::evaluate(&comb_geom, &comb_in).unwrap());
            assert!(!Touches::evaluate(&comb_geom, &comb_in).unwrap());
            assert!(!Contains::evaluate(&comb_geom, &comb_gaps).unwrap());
            assert!(!Covers::evaluate(&comb_geom, &comb_gaps).unwrap());
            assert!(Touches::evaluate(&comb_geom, &comb_gaps).unwrap());

            let hole_outer = Geom::parse_wkt(concave_hole_outer, index_type).unwrap();
            let hole_env =
                Geom::parse_wkt("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))", index_type).unwrap();
            assert!(!Contains::evaluate(&hole_outer, &hole_env).unwrap());
            assert!(!Covers::evaluate(&hole_outer, &hole_env).unwrap());
        }
    }

    #[test]
    fn polygons_touch_along_every_segment() {
        let triangle = "POLYGON ((0 0, 2 0, 2 2, 0 0))";
        let donut = "POLYGON ((0 0, 8 0, 8 8, 0 8, 0 0), (2 2, 4 3, 6 2, 6 6, 2 6, 2 2))";
        for (lhs, rhs, touches) in [
            // Every segment of both polygons touches the other polygon
            (triangle, "POLYGON ((0 0, 2 2, 0 2, 0 0))", true),
            (triangle, "POLYGON ((0 0, 2 2, 0 3, 0 0))", true),
            (triangle, "POLYGON ((2 0, 4 0, 2 2, 2 0))", true),
            (
                "POLYGON ((0 0, 4 0, 4 4, 2 1, 0 0))",
                "POLYGON ((0 0, 2 1, 4 4, 0 0))",
                true,
            ),
            // ...but these are the same polygon
            (triangle, triangle, false),
            (triangle, "POLYGON ((2 2, 0 0, 2 0, 2 2))", false),
            (triangle, "POLYGON ((0 0, 1 1, 2 2, 2 0, 0 0))", false),
            // Inside a hole: only a point of the hole touches a segment of the polygon
            (donut, "POLYGON ((3 3, 5 3, 4 5, 3 3))", true),
            (donut, "POLYGON ((3 4, 5 4, 4 5, 3 4))", false),
            (donut, "POLYGON ((2 2, 4 3, 6 2, 6 6, 2 6, 2 2))", true),
        ] {
            for index_type in [
                IndexType::Unindexed,
                IndexType::Natural,
                IndexType::YStripes,
            ] {
                let a = Geom::parse_wkt(lhs, index_type).unwrap();
                let b = Geom::parse_wkt(rhs, index_type).unwrap();
                assert_eq!(Touches::evaluate(&a, &b).unwrap(), touches, "{lhs} {rhs}");
                assert_eq!(Touches::evaluate(&b, &a).unwrap(), touches, "{rhs} {lhs}");
            }
        }
    }

    #[test]
    fn robust_orientation_underflow_and_overflow() {
        // Underflow in determinant products: different slopes meeting only at (0, 0)
        let l1 = wkb_line(2, &[(0.0, 0.0), (2e-200, 2e-200)]);
        let l2 = wkb_line(2, &[(0.0, 0.0), (1e-200, 5e-201)]);
        test_predicate_wkb::<Touches>(&l1, &l2, true);
        test_predicate_wkb::<Touches>(&l2, &l1, true);
        test_predicate_wkb::<Covers>(&l1, &l2, false);
        test_predicate_wkb::<Covers>(&l2, &l1, false);
        test_predicate_wkb::<Intersects>(&l1, &l2, true);

        // Subnormal coordinates (2^-1074 scale)
        let eps = f64::from_bits(1); // 2^-1074
        let sub_a = wkb_line(2, &[(0.0, 0.0), (2.0 * eps, eps)]);
        let sub_b = wkb_line(2, &[(0.0, 0.0), (eps, 2.0 * eps)]);
        test_predicate_wkb::<Touches>(&sub_a, &sub_b, true);
        test_predicate_wkb::<Covers>(&sub_a, &sub_b, false);

        let sub_long = wkb_line(2, &[(eps, eps), (3.0 * eps, 3.0 * eps)]);
        let sub_short = wkb_line(2, &[(eps, eps), (2.0 * eps, 2.0 * eps)]);
        test_predicate_wkb::<Touches>(&sub_long, &sub_short, false);
        test_predicate_wkb::<Covers>(&sub_long, &sub_short, true);
        test_predicate_wkb::<Covers>(&sub_short, &sub_long, false);

        // Overflow in absolute-coordinate products while differences stay finite:
        // u = 2^520, h = 2^468; (u, u), (u+h, u+h), (u+2h, u+2h) are exactly collinear
        let u = 2.0_f64.powi(520);
        let h = 2.0_f64.powi(468);
        let big_long = wkb_line(2, &[(u, u), (u + 2.0 * h, u + 2.0 * h)]);
        let big_short = wkb_line(2, &[(u, u), (u + h, u + h)]);
        test_predicate_wkb::<Touches>(&big_long, &big_short, false);
        test_predicate_wkb::<Touches>(&big_short, &big_long, false);
        test_predicate_wkb::<Covers>(&big_long, &big_short, true);
        test_predicate_wkb::<Covers>(&big_short, &big_long, false);

        // Large-magnitude overflow in determinant products (~1e200, ~1e300, f64::MAX)
        let huge_a = wkb_line(2, &[(0.0, 0.0), (1e200, 1e200)]);
        let huge_b = wkb_line(2, &[(0.0, 0.0), (2e200, 1e200)]);
        test_predicate_wkb::<Touches>(&huge_a, &huge_b, true);
        test_predicate_wkb::<Covers>(&huge_a, &huge_b, false);

        let max_line = wkb_line(2, &[(-f64::MAX, -f64::MAX), (f64::MAX, f64::MAX)]);
        let half_line = wkb_line(2, &[(0.0, 0.0), (f64::MAX, f64::MAX)]);
        test_predicate_wkb::<Touches>(&max_line, &half_line, false);
        test_predicate_wkb::<Covers>(&max_line, &half_line, true);

        // Extreme mixed scale (1e300 combined with 1e-300 and a 1-ULP perturbation)
        let mix_a = wkb_line(2, &[(0.0, 0.0), (1e300, 1e300)]);
        let mix_col = wkb_line(2, &[(0.0, 0.0), (1e-300, 1e-300)]);
        let mix_off = wkb_line(2, &[(0.0, 0.0), (1e-300, (1e-300_f64).next_up())]);
        test_predicate_wkb::<Touches>(&mix_a, &mix_col, false);
        test_predicate_wkb::<Covers>(&mix_a, &mix_col, true);
        test_predicate_wkb::<Touches>(&mix_a, &mix_off, true);
        test_predicate_wkb::<Covers>(&mix_a, &mix_off, false);
    }

    #[test]
    fn robust_orientation_unified_predicates() {
        // Exact collinearity with integer multiples (previously failed in collinear())
        let seg_line = "LINESTRING (0 0, 888238788 695405216)";
        let mid_pt = "POINT (623512599 488150168)";
        test_predicate::<Covers>(seg_line, mid_pt, true);
        test_predicate::<Intersects>(seg_line, mid_pt, true);

        // Nearly collinear point strictly off the segment (det = -1 / +1)
        let diag = "LINESTRING (0 0, 200000001 199999999)";
        let off_right = "POINT (100000000 99999999)";
        let off_left = "POINT (100000001 100000000)";
        test_predicate::<Covers>(diag, off_right, false);
        test_predicate::<Intersects>(diag, off_right, false);
        test_predicate::<Covers>(diag, off_left, false);
        test_predicate::<Intersects>(diag, off_left, false);

        // Raycast / point-in-polygon near a diagonal edge:
        // off_right is strictly outside the triangle, off_left is strictly inside
        let tri = "POLYGON ((0 0, 200000001 199999999, 0 200000000, 0 0))";
        test_predicate::<Contains>(tri, off_right, false);
        test_predicate::<Covers>(tri, off_right, false);
        test_predicate::<Intersects>(tri, off_right, false);
        test_predicate::<Contains>(tri, off_left, true);
        test_predicate::<Covers>(tri, off_left, true);
        test_predicate::<Intersects>(tri, off_left, true);

        // Clockwise polygon starting with collinear vertices stays valid/convex
        let cw_collinear = "POLYGON ((0 0, 0 1, 0 2, 2 2, 2 0, 0 0))";
        test_predicate::<Contains>(cw_collinear, "POINT (1 1)", true);
        test_predicate::<Contains>(cw_collinear, "POINT (-1 1)", false);
        test_predicate::<Covers>(cw_collinear, "POINT (0 1.5)", true);

        // Concave polygon whose only inward turn is at vertex 0 before a collinear run
        let notched = "POLYGON ((1 1, 2 1, 3 1, 3 0, 0 0, 0 3, 1 3, 1 1))";
        let across_notch = "LINESTRING (0.5 2.5, 2.5 0.5)";
        test_predicate::<Contains>(notched, across_notch, false);
        test_predicate::<Covers>(notched, across_notch, false);

        // Degenerate collinear ring must not be treated as convex
        let col_ring = "POLYGON ((0 0, 1 0, 2 0, 0 0))";
        test_predicate::<Contains>(col_ring, "POINT (1 0)", false);
        test_predicate::<Covers>(col_ring, "POINT (1 0)", true);

        // Point 1 ULP inside a triangle sharing y with a vertex must not be bumped outside
        let tri_ulp = "POLYGON ((1 1, 0.49999999999999994 2, 0 0, 1 1))";
        let pt_ulp_in = "POINT (0.9999999999999999 1)";
        let pt_ulp_out = "POINT (1.0000000000000002 1)";
        test_predicate::<Contains>(tri_ulp, pt_ulp_in, true);
        test_predicate::<Covers>(tri_ulp, pt_ulp_in, true);
        test_predicate::<Intersects>(tri_ulp, pt_ulp_in, true);
        test_predicate::<Contains>(tri_ulp, pt_ulp_out, false);
        test_predicate::<Covers>(tri_ulp, pt_ulp_out, false);
        test_predicate::<Intersects>(tri_ulp, pt_ulp_out, false);
        test_predicate::<Contains>(tri_ulp, "POINT (1 1)", false);
        test_predicate::<Covers>(tri_ulp, "POINT (1 1)", true);

        // Collinear multi-segment LineString parsing skips convexity and intersects accurately
        let diag_coords: Vec<(f64, f64)> = (0..=128)
            .map(|i| (8192.0 * (i as f64) / 128.0, 6144.0 * (i as f64) / 128.0))
            .collect();
        let diag_wkb = wkb_line(2, &diag_coords);
        test_predicate_wkb::<Intersects>(&diag_wkb, &wkb_point(0.0, 0.0), true);
        test_predicate_wkb::<Intersects>(&diag_wkb, &wkb_point(4096.0, 3072.0), true);
        test_predicate_wkb::<Intersects>(&diag_wkb, &wkb_point(4096.0, 3073.0), false);

        // Segment intersection at underflow (1e-200) and overflow (1e200) scales
        for scale in [1e-200_f64, 1e200_f64] {
            let s1 = wkb_line(2, &[(0.0, 0.0), (scale, scale)]);
            let s2 = wkb_line(2, &[(0.0, scale), (scale, 0.0)]);
            test_predicate_wkb::<Intersects>(&s1, &s2, true);
            test_predicate_wkb::<Touches>(&s1, &s2, false);

            // T-junction touching at midpoint
            let stem = wkb_line(2, &[(0.5 * scale, 0.5 * scale), (scale, 0.0)]);
            test_predicate_wkb::<Intersects>(&s1, &stem, true);
            test_predicate_wkb::<Touches>(&s1, &stem, true);
        }

        // Direct segment C API checks for antisymmetry and 1-ULP sensitivity
        #[repr(C)]
        #[derive(Copy, Clone)]
        struct TgPoint {
            x: f64,
            y: f64,
        }
        #[repr(C)]
        #[derive(Copy, Clone)]
        struct TgSegment {
            a: TgPoint,
            b: TgPoint,
        }
        unsafe extern "C" {
            fn tg_segment_covers_point(seg: TgSegment, p: TgPoint) -> bool;
            fn tg_segment_intersects_segment(a: TgSegment, b: TgSegment) -> bool;
        }

        // Exact collinear vs 1-ULP perturbation across scales
        for exp in [-1050, -500, 0, 50, 520, 900] {
            let s = 2.0_f64.powi(exp);
            let a = TgPoint { x: 0.0, y: 0.0 };
            let b = TgPoint {
                x: 2.0 * s,
                y: 2.0 * s,
            };
            let mid = TgPoint { x: s, y: s };
            let mid_up = TgPoint {
                x: s,
                y: s.next_up(),
            };
            let mid_down = TgPoint {
                x: s,
                y: s.next_down(),
            };
            let seg_ab = TgSegment { a, b };
            let seg_ba = TgSegment { a: b, b: a };
            unsafe {
                assert!(tg_segment_covers_point(seg_ab, mid));
                assert!(tg_segment_covers_point(seg_ba, mid));
                assert!(!tg_segment_covers_point(seg_ab, mid_up));
                assert!(!tg_segment_covers_point(seg_ba, mid_up));
                assert!(!tg_segment_covers_point(seg_ab, mid_down));
                assert!(!tg_segment_covers_point(seg_ba, mid_down));

                let cross = TgSegment {
                    a: TgPoint { x: 0.0, y: 2.0 * s },
                    b: TgPoint { x: 2.0 * s, y: 0.0 },
                };
                assert!(tg_segment_intersects_segment(seg_ab, cross));
                assert!(tg_segment_intersects_segment(cross, seg_ab));
                assert!(tg_segment_intersects_segment(seg_ba, cross));
            }
        }
    }

    #[test]
    fn line_contains_collection_with_boundary_point() {
        let line = "LINESTRING (0 0, 2 0)";
        for (other, expected) in [
            // One point in the interior is enough, the others may be on the boundary
            ("MULTIPOINT ((0 0), (1 0))", true),
            ("MULTIPOINT ((1 0), (0 0), (2 0))", true),
            (
                "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 0))",
                true,
            ),
            ("MULTIPOINT ((0 0), (2 0))", false),
            ("MULTIPOINT ((0 0), (1 0), (3 0))", false),
            ("MULTIPOINT ((3 0), (1 0))", false),
        ] {
            test_predicate::<Contains>(line, other, expected);
            test_predicate::<Within>(other, line, expected);
        }
    }

    #[test]
    fn line_predicates_with_empty_collection_members() {
        let line = "LINESTRING (0 0, 2 0)";
        for (members, contains, covers) in [
            ("POINT EMPTY, POINT (1 0)", true, true),
            ("POINT (0 0), POINT EMPTY", false, true),
            ("POINT (1 0), POINT EMPTY, POINT (3 0)", false, false),
            ("POINT EMPTY, LINESTRING EMPTY", false, false),
            ("GEOMETRYCOLLECTION (POINT EMPTY), POINT (1 0)", true, true),
        ] {
            let flat = format!("GEOMETRYCOLLECTION ({members})");
            let nested = format!("GEOMETRYCOLLECTION ({flat})");
            for collection in [&flat, &nested] {
                test_predicate::<Contains>(line, collection, contains);
                test_predicate::<Within>(collection, line, contains);
                test_predicate::<Covers>(line, collection, covers);
                test_predicate::<CoveredBy>(collection, line, covers);
            }
        }
    }

    #[test]
    fn line_predicates_with_null_collection_member() {
        unsafe extern "C" {
            fn tg_geom_new_geometrycollection(
                geoms: *const *const tg_geom,
                ngeoms: std::ffi::c_int,
            ) -> *mut tg_geom;
        }

        let line = Geom::parse_wkt("LINESTRING (0 0, 2 0)", Default::default()).unwrap();
        let point = Geom::parse_wkt("POINT (1 0)", Default::default()).unwrap();
        let children = [std::ptr::null(), point.inner.cast_const()];
        // The C constructor accepts null entries and retains the non-null children.
        let collection = unsafe {
            Geom::try_new(tg_geom_new_geometrycollection(
                children.as_ptr(),
                children.len() as _,
            ))
        }
        .unwrap();
        assert!(Contains::evaluate(&line, &collection).unwrap());
        assert!(Covers::evaluate(&line, &collection).unwrap());
    }

    #[test]
    fn closed_linestring_has_no_boundary() {
        let closed_square = "LINESTRING (0 0, 1 0, 1 1, 0 1, 0 0)";

        // Point on the closing vertex is in the interior, not on a boundary
        for pt in ["POINT (0 0)", "POINT (1 0)", "POINT (0.5 0)"] {
            test_predicate::<Touches>(pt, closed_square, false);
            test_predicate::<Touches>(closed_square, pt, false);
            test_predicate::<Within>(pt, closed_square, true);
            test_predicate::<Contains>(closed_square, pt, true);
            test_predicate::<CoveredBy>(pt, closed_square, true);
            test_predicate::<Covers>(closed_square, pt, true);
            test_predicate::<Intersects>(pt, closed_square, true);
            test_predicate::<Disjoint>(pt, closed_square, false);
        }

        // Open line crossing or meeting the closing vertex in its interior does not touch
        for line in [
            "LINESTRING (-1 1, 1 -1)",
            "LINESTRING (-1 0, 0 0, 0 -1)",
            "LINESTRING (-1 1, 1 -1, 1 0)",
            "LINESTRING (0 0, 1 0)",
        ] {
            test_predicate::<Touches>(line, closed_square, false);
            test_predicate::<Touches>(closed_square, line, false);
            test_predicate::<Intersects>(line, closed_square, true);
        }

        // Open line whose own boundary meets the closed line DOES touch
        for line in [
            "LINESTRING (-1 0, 0 0)",
            "LINESTRING (0 0, -1 -1)",
            "LINESTRING (1 0, 2 0)",
            "LINESTRING (0.5 0, 0.5 -1)",
            "LINESTRING (0 0, -1 0, -1 1, 0 1)",
            "LINESTRING (0 0, 0 0, -1 0)",
            "LINESTRING (-1 0, 0 0, 0 0)",
            "LINESTRING (0 0, -1 0, -1 1, 0 0, 0 -1)",
        ] {
            test_predicate::<Touches>(line, closed_square, true);
            test_predicate::<Touches>(closed_square, line, true);
        }

        // Open line whose interior segment passes through its own boundary endpoint
        test_predicate::<Touches>(
            "LINESTRING (0 0, 0 1, -1 -1, 1 1)",
            "LINESTRING (0 0, 1 0, 1 -1, 0 -1, 0 0)",
            true,
        );
        test_predicate::<Touches>(
            "LINESTRING (0 0, 1 0, 1 -1, 0 -1, 0 0)",
            "LINESTRING (0 0, 0 1, -1 -1, 1 1)",
            true,
        );
        test_predicate::<Touches>(
            "LINESTRING (0 0, 1 0, 0.5 0)",
            "LINESTRING (0.5 -1, 0.5 1)",
            true,
        );
        test_predicate::<Touches>(
            "LINESTRING (0.5 -1, 0.5 1)",
            "LINESTRING (0 0, 1 0, 0.5 0)",
            true,
        );

        // Closed line with repeated closing vertex still touched by open line
        let repeated_closed = "LINESTRING (0 0, 0 0, 1 0, 1 1, 0 1, 0 0)";
        test_predicate::<Touches>("LINESTRING (-1 0, 0 0)", repeated_closed, true);
        test_predicate::<Touches>(repeated_closed, "LINESTRING (-1 0, 0 0)", true);

        // Two closed lines can never touch (neither has a boundary)
        for other_closed in [
            "LINESTRING (0 0, -1 0, -1 -1, 0 -1, 0 0)",
            "LINESTRING (1 0, 2 0, 2 1, 1 1, 1 0)",
        ] {
            test_predicate::<Touches>(closed_square, other_closed, false);
            test_predicate::<Touches>(other_closed, closed_square, false);
            test_predicate::<Intersects>(closed_square, other_closed, true);
        }

        // Degenerate 3-point out-and-back closed line
        let out_and_back = "LINESTRING (0 0, 1 0, 0 0)";
        for pt in ["POINT (0 0)", "POINT (1 0)"] {
            test_predicate::<Touches>(pt, out_and_back, false);
            test_predicate::<Touches>(out_and_back, pt, false);
            test_predicate::<Within>(pt, out_and_back, true);
            test_predicate::<Contains>(out_and_back, pt, true);
        }
        test_predicate::<Touches>("LINESTRING (-1 0, 0 0)", out_and_back, true);
        test_predicate::<Touches>(out_and_back, "LINESTRING (-1 0, 0 0)", true);
        test_predicate::<Touches>("LINESTRING (0 -1, 0 1)", out_and_back, false);
        test_predicate::<Touches>("LINESTRING (1 -1, 1 1)", out_and_back, false);

        // Degenerate 2-point and 3-point zero-length closed lines
        let zero_len_2 = "LINESTRING (0 0, 0 0)";
        let zero_len_3 = "LINESTRING (0 0, 0 0, 0 0)";
        for zero_len in [zero_len_2, zero_len_3] {
            test_predicate::<Touches>("POINT (0 0)", zero_len, false);
            test_predicate::<Touches>(zero_len, "POINT (0 0)", false);
            test_predicate::<Within>("POINT (0 0)", zero_len, true);
            test_predicate::<Contains>(zero_len, "POINT (0 0)", true);
            test_predicate::<Equals>("POINT (0 0)", zero_len, true);
            test_predicate::<Equals>(zero_len, "POINT (0 0)", true);
        }
        test_predicate::<Touches>("LINESTRING (0 0, 1 0)", zero_len_2, true);
        test_predicate::<Touches>(zero_len_2, "LINESTRING (0 0, 1 0)", true);
        test_predicate::<Contains>("LINESTRING (0 0, 1 0)", zero_len_2, false);
        test_predicate::<Within>(zero_len_2, "LINESTRING (0 0, 1 0)", false);
        test_predicate::<Contains>("LINESTRING (-1 0, 1 0)", zero_len_2, true);
        test_predicate::<Contains>(closed_square, zero_len_2, true);
        test_predicate::<Within>(zero_len_2, closed_square, true);
        test_predicate::<Touches>("LINESTRING (-1 0, 1 0)", zero_len_2, false);
        test_predicate::<Touches>(zero_len_2, "LINESTRING (-1 0, 1 0)", false);
        test_predicate::<Touches>(closed_square, zero_len_2, false);
        test_predicate::<Touches>(zero_len_2, closed_square, false);
        test_predicate::<Touches>(zero_len_2, zero_len_2, false);

        // Open lines still have boundary at their endpoints
        for open_line in [
            "LINESTRING (0 0, 1 0)",
            "LINESTRING (0 0, 0 0, 1 0)",
            "LINESTRING (0 0, 1 0, 1 1, 0 0, -1 0)",
        ] {
            test_predicate::<Touches>("POINT (0 0)", open_line, true);
            test_predicate::<Touches>(open_line, "POINT (0 0)", true);
            test_predicate::<Within>("POINT (0 0)", open_line, false);
            test_predicate::<Contains>(open_line, "POINT (0 0)", false);
            test_predicate::<CoveredBy>("POINT (0 0)", open_line, true);
            test_predicate::<Covers>(open_line, "POINT (0 0)", true);
        }
        test_predicate::<Touches>("LINESTRING (-1 1, 1 -1)", "LINESTRING (0 0, 1 0)", true);

        // MultiPoint, MultiLineString, and GeometryCollection with closed lines
        test_predicate::<Touches>("MULTIPOINT ((0 0))", closed_square, false);
        test_predicate::<Touches>(closed_square, "MULTIPOINT ((0 0))", false);
        test_predicate::<Within>("MULTIPOINT ((0 0))", closed_square, true);
        test_predicate::<Contains>(closed_square, "MULTIPOINT ((0 0))", true);
        test_predicate::<Within>("MULTIPOINT ((0 0), (0.5 0))", closed_square, true);
        test_predicate::<Contains>(closed_square, "MULTIPOINT ((0 0), (0.5 0))", true);

        let multi_closed = "MULTILINESTRING ((0 0, 1 0, 1 1, 0 1, 0 0))";
        test_predicate::<Touches>("POINT (0 0)", multi_closed, false);
        test_predicate::<Within>("POINT (0 0)", multi_closed, true);
        test_predicate::<Contains>(multi_closed, "POINT (0 0)", true);
        test_predicate::<Touches>("LINESTRING (-1 1, 1 -1)", multi_closed, false);

        // Non-interacting MultiLineString & GeometryCollection with a closed component
        let multi_closed_disjoint = "MULTILINESTRING ((0 0, 1 0, 1 1, 0 1, 0 0), (5 5, 6 5))";
        test_predicate::<Touches>("POINT (0 0)", multi_closed_disjoint, false);
        test_predicate::<Within>("POINT (0 0)", multi_closed_disjoint, true);
        test_predicate::<Contains>(multi_closed_disjoint, "POINT (0 0)", true);

        let gc_closed_disjoint =
            "GEOMETRYCOLLECTION (POINT (5 5), LINESTRING (0 0, 1 0, 1 1, 0 1, 0 0))";
        test_predicate::<Touches>("POINT (0 0)", gc_closed_disjoint, false);
        test_predicate::<Within>("POINT (0 0)", gc_closed_disjoint, true);
        test_predicate::<Contains>(gc_closed_disjoint, "POINT (0 0)", true);

        // Closed + open component meeting at (0 0): Mod-2 multiplicity is 1 (boundary)
        let multi_closed_plus_open = "MULTILINESTRING ((0 0, 1 0, 1 1, 0 1, 0 0), (0 0, -1 0))";
        test_predicate::<Within>("POINT (0 0)", multi_closed_plus_open, false);
        test_predicate::<Contains>(multi_closed_plus_open, "POINT (0 0)", false);

        let gc_closed = "GEOMETRYCOLLECTION (POINT (0 0), LINESTRING (0 0, 1 0, 1 1, 0 1, 0 0))";
        test_predicate::<Within>("POINT (0 0)", gc_closed, true);
        test_predicate::<Contains>(gc_closed, "POINT (0 0)", true);

        // Indexed closed line (>= 32 vertices triggers TG_NATURAL index)
        let mut pts = Vec::with_capacity(41);
        for i in 0..10 {
            pts.push(format!("{i} 0"));
        }
        for i in 0..10 {
            pts.push(format!("10 {i}"));
        }
        for i in (1..=10).rev() {
            pts.push(format!("{i} 10"));
        }
        for i in (0..=10).rev() {
            pts.push(format!("0 {i}"));
        }
        let indexed_closed = format!("LINESTRING ({})", pts.join(", "));
        test_predicate::<Touches>("POINT (0 0)", &indexed_closed, false);
        test_predicate::<Within>("POINT (0 0)", &indexed_closed, true);
        test_predicate::<Contains>(&indexed_closed, "POINT (0 0)", true);
        test_predicate::<Touches>("LINESTRING (-1 1, 1 -1)", &indexed_closed, false);
        test_predicate::<Touches>("LINESTRING (-1 0, 0 0)", &indexed_closed, true);
    }
}
