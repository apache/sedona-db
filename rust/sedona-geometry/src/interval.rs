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
use serde::{Deserialize, Serialize};
use serde_with::serde_as;

use crate::error::SedonaGeometryError;

/// Generic 1D intervals with wraparound support
///
/// This trait specifies common behaviour implemented by the [Interval] and
/// [WraparoundInterval]. In general, one should use [Interval] unless
/// specifically working with wraparound, as the contingency of wraparound
/// incurs overhead (particularly in a loop). This trait is mostly used to
/// simplify testing and unify documentation for the two concrete
/// implementations.
pub trait IntervalTrait: std::fmt::Debug + PartialEq + Sized {
    /// Create an interval from lo and hi values
    fn new(lo: f64, hi: f64) -> Self;

    /// Create an empty interval that intersects nothing (except the full interval)
    fn empty() -> Self;

    /// Create the full interval (that intersects everything, including the empty interval)
    fn full() -> Self;

    /// Lower bound
    ///
    /// If `is_wraparound()` returns false, this is also the minimum value. When empty,
    /// this value is Infinity; when full, this value is -Infinity.
    fn lo(&self) -> f64;

    /// Upper bound
    ///
    /// If `is_wraparound()` returns false, this is also the maximum value. When empty,
    /// this value is -Infinity; when full, this value is Infinity.
    fn hi(&self) -> f64;

    /// Check for wraparound
    ///
    /// If `is_wraparound()` returns false, this interval represents the values that are
    /// between lo and hi. If `is_wraparound()` returns true, this interval represents
    /// the values that are *not* between lo and hi.
    ///
    /// It is recommended to work directly with an [Interval] where this is guaranteed to
    /// return false unless wraparound support is specifically required.
    fn is_wraparound(&self) -> bool;

    /// Check for potential intersection with a value
    ///
    /// Note that intervals always contain their endpoints (for both the wraparound and
    /// non-wraparound case).
    fn intersects_value(&self, value: f64) -> bool;

    /// Check for potential intersection with an interval
    ///
    /// Note that intervals always contain their endpoints (for both the wraparound and
    /// non-wraparound case).
    ///
    /// This method accepts Self for performance reasons to prevent unnecessary checking of
    /// `is_wraparound()` when not required for an implementation.
    fn intersects_interval(&self, other: &Self) -> bool;

    /// Check for potential containment of an interval
    ///
    /// Note that intervals always contain their endpoints (for both the wraparound and
    /// non-wraparound case).
    ///
    /// This method accepts Self for performance reasons to prevent unnecessary checking of
    /// `is_wraparound()` when not required for an implementation.
    fn contains_interval(&self, other: &Self) -> bool;

    /// The width of the interval
    ///
    /// For the non-wraparound case, this is the distance between lo and hi. For the wraparound
    /// case, this is infinity.
    fn width(&self) -> f64;

    /// The midpoint of the interval
    ///
    /// For the non-wraparound case, this is the point exactly between lo and hi. For the wraparound
    /// case, this is arbitrarily chosen as infinity (to preserve the property that intervals intersect
    /// their midpoint).
    fn mid(&self) -> f64;

    /// True if this interval is empty (i.e. intersects no values)
    fn is_empty(&self) -> bool;

    /// True if this interval is full (i.e. intersects all values)
    fn is_full(&self) -> bool;

    /// Compute a new interval that is the union of both
    ///
    /// When accumulating intervals in a loop, use [Interval::update_interval].
    fn merge_interval(&self, other: &Self) -> Self;

    /// Compute a new interval that is the union of both
    ///
    /// When accumulating intervals in a loop, use [Interval::update_value].
    fn merge_value(&self, other: f64) -> Self;

    /// Expand this interval by a given distance
    ///
    /// Returns a new interval where both endpoints are moved outward by the given distance.
    /// For regular intervals, this expands both lo and hi by the distance.
    /// For wraparound intervals, this may result in the full interval if expansion is large enough.
    ///
    /// The result contains every value whose computed distance to this interval is at most
    /// `distance`. An endpoint is rounded outward where it would otherwise exclude one.
    fn expand_by(&self, distance: f64) -> Self;

    /// Compute the interval contained by both self and other
    fn intersection(&self, other: &Self) -> Result<Self, SedonaGeometryError>;
}

/// 1D Interval that never wraps around
///
/// Represents a minimum and maximum value without wraparound logic (see [WraparoundInterval]
/// for a wraparound implementation).
#[serde_as]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Interval {
    /// Lower bound
    ///
    /// This is serialized and deserialized using its string representation to
    /// preserve NaN and Infinity values when using serde_json.
    #[serde_as(as = "serde_with::DisplayFromStr")]
    lo: f64,

    /// Upper bound
    ///
    /// This is serialized and deserialized using its string representation to
    /// preserve NaN and Infinity values when using serde_json.
    #[serde_as(as = "serde_with::DisplayFromStr")]
    hi: f64,
}

impl Default for Interval {
    fn default() -> Self {
        Self::empty()
    }
}

impl Interval {
    /// Expand this interval to the union of self and other in place
    ///
    /// Note that NaN values are ignored when updating bounds.
    pub fn update_interval(&mut self, other: &Self) {
        self.lo = self.lo.min(other.lo);
        self.hi = self.hi.max(other.hi);
    }

    /// Expand this interval to the union of self and other in place
    ///
    /// Note that NaN values are ignored when updating bounds.
    pub fn update_value(&mut self, other: f64) {
        self.lo = self.lo.min(other);
        self.hi = self.hi.max(other);
    }
}

impl From<(f64, f64)> for Interval {
    fn from(value: (f64, f64)) -> Self {
        Interval::new(value.0, value.1)
    }
}

impl From<(i32, i32)> for Interval {
    fn from(value: (i32, i32)) -> Self {
        Interval::new(value.0 as f64, value.1 as f64)
    }
}

impl TryFrom<WraparoundInterval> for Interval {
    type Error = SedonaGeometryError;

    fn try_from(value: WraparoundInterval) -> Result<Self, Self::Error> {
        if value.is_wraparound() {
            Err(SedonaGeometryError::Invalid(format!(
                "Can't convert wraparound interval {value:?} to Interval"
            )))
        } else {
            Ok(Interval::new(value.lo(), value.hi()))
        }
    }
}

impl IntervalTrait for Interval {
    fn new(lo: f64, hi: f64) -> Self {
        Self { lo, hi }
    }

    fn empty() -> Self {
        Self {
            lo: f64::INFINITY,
            hi: -f64::INFINITY,
        }
    }

    fn full() -> Self {
        Self {
            lo: -f64::INFINITY,
            hi: f64::INFINITY,
        }
    }

    fn lo(&self) -> f64 {
        self.lo
    }

    fn hi(&self) -> f64 {
        self.hi
    }

    fn is_wraparound(&self) -> bool {
        false
    }

    fn intersects_value(&self, value: f64) -> bool {
        value >= self.lo && value <= self.hi
    }

    fn intersects_interval(&self, other: &Self) -> bool {
        self.lo <= other.hi && other.lo <= self.hi
    }

    fn contains_interval(&self, other: &Self) -> bool {
        self.lo <= other.lo && self.hi >= other.hi
    }

    fn width(&self) -> f64 {
        self.hi - self.lo
    }

    fn mid(&self) -> f64 {
        self.lo + self.width() / 2.0
    }

    fn is_empty(&self) -> bool {
        self.width() == -f64::INFINITY
    }

    fn is_full(&self) -> bool {
        self == &Self::full()
    }

    fn merge_interval(&self, other: &Self) -> Self {
        let mut out = *self;
        out.update_interval(other);
        out
    }

    fn merge_value(&self, other: f64) -> Self {
        let mut out = *self;
        out.update_value(other);
        out
    }

    fn expand_by(&self, distance: f64) -> Self {
        if self.is_empty() || distance.is_nan() || distance < 0.0 {
            return *self;
        }

        Self::new(expand_lo(self.lo, distance), expand_hi(self.hi, distance))
    }

    fn intersection(&self, other: &Self) -> Result<Self, SedonaGeometryError> {
        let new_lo = self.lo.max(other.lo);
        let new_hi = self.hi.min(other.hi);
        if new_lo > new_hi {
            Ok(Self::empty())
        } else {
            Ok(Self::new(new_lo, new_hi))
        }
    }
}

/// Compute `lo - distance` such that no `value` below it satisfies `lo - value <= distance`
///
/// The two subtractions round differently: `1.0 - 0.3` is `0.7`, but `1.0 - 0.7` is
/// `0.30000000000000004`. If the next value outward still satisfies the comparison, subtracting the
/// next larger distance gives a result that is not above any value that does.
fn expand_lo(lo: f64, distance: f64) -> f64 {
    let expanded = lo - distance;
    if lo - expanded.next_down() <= distance {
        lo - distance.next_up()
    } else {
        expanded
    }
}

/// Compute `hi + distance` such that no `value` above it satisfies `value - hi <= distance`
fn expand_hi(hi: f64, distance: f64) -> f64 {
    -expand_lo(-hi, distance)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WraparoundInterval {
    inner: Interval,
}

impl Default for WraparoundInterval {
    fn default() -> Self {
        Self::empty()
    }
}

impl WraparoundInterval {
    /// Split this interval into two non-wraparound intervals
    ///
    /// Either left or right may be empty; either left or right may have infinite
    /// bounds.
    pub fn split(&self) -> (Interval, Interval) {
        if self.is_wraparound() {
            (
                Interval {
                    lo: -f64::INFINITY,
                    hi: self.inner.hi,
                },
                Interval {
                    lo: self.inner.lo,
                    hi: f64::INFINITY,
                },
            )
        } else {
            (self.inner, Interval::empty())
        }
    }

    /// Compute the smallest interval that is the union of self and value within finite bounds
    ///
    /// This is like [IntervalTrait::merge_value], except that `bounds` (e.g., `(-180, 180)`)
    /// says where the values wrap around, so the result can be the narrowest interval
    /// containing both, whether or not it wraps around. For example, merging `179` into
    /// `(-179, -179)` gives the wraparound interval `(179, -179)` rather than `(-179, 179)`.
    /// See [WraparoundInterval::merge_interval_within] for details.
    pub fn merge_value_within(&self, value: f64, bounds: &Interval) -> Self {
        // Common when merging many coordinates, and skips the search below
        if self.intersects_value(value) {
            return *self;
        }

        let other = Self::new(value, value);
        if !self.is_within(bounds) || !other.is_within(bounds) {
            return self.merge_value(value);
        }

        self.merge_interval_within(&other, bounds)
    }

    /// Whether bounds has a finite, positive width and both endpoints of self are within it
    fn is_within(&self, bounds: &Interval) -> bool {
        let domain = bounds.width();
        domain.is_finite()
            && domain > 0.0
            && bounds.intersects_value(self.inner.lo)
            && bounds.intersects_value(self.inner.hi)
    }

    /// Compute the smallest interval that is the union of self and other within finite bounds
    ///
    /// This is like [IntervalTrait::merge_interval], except that `bounds` (e.g., `(-180, 180)`)
    /// says where the values wrap around. Within the bounds, the width of every interval is
    /// known (`hi - lo` for a non-wraparound interval and `bounds.width() - (lo - hi)` for a
    /// wraparound interval), so the result is the narrowest interval that contains both,
    /// whether or not it wraps around. The result always contains both intervals, as
    /// [IntervalTrait::intersects_value] sees them. When two results are equally narrow, the
    /// one that leaves the larger gap is chosen, and then the non-wraparound one. If self and
    /// other together cover all of the bounds, the result is `bounds`, or the full interval if
    /// either of them wraps around, because a wraparound interval also contains every value
    /// outside the bounds.
    ///
    /// Widths are compared as computed, so with non-integer bounds, rounding may decide
    /// between two results whose widths are mathematically equal.
    ///
    /// If `bounds` doesn't have a finite, positive width, or either interval is full or has
    /// an endpoint outside `bounds` (including NaN), this returns the same result as
    /// [IntervalTrait::merge_interval].
    pub fn merge_interval_within(&self, other: &Self, bounds: &Interval) -> Self {
        if self.is_empty() {
            return *other;
        }

        if other.is_empty() {
            return *self;
        }

        if !self.is_within(bounds) || !other.is_within(bounds) {
            return self.merge_interval(other);
        }

        let domain = bounds.width();

        // The width of the interval from lo to hi, going up from lo and wrapping around
        // from bounds.hi() to bounds.lo() if hi < lo.
        let width = |lo: f64, hi: f64| {
            if lo <= hi {
                hi - lo
            } else {
                domain - (lo - hi)
            }
        };

        // The part of the bounds that the interval from lo to hi leaves out. On a tie in
        // width, this can still tell a tiny gap from none (e.g., `360.0 - 1e-15` rounds to
        // `360.0`).
        let gap = |lo: f64, hi: f64| {
            if lo <= hi {
                (lo - bounds.lo) + (bounds.hi - hi)
            } else {
                lo - hi
            }
        };

        // Whether the interval from lo to hi contains every value of interval that
        // intersects_value() reports, within the bounds. This only compares endpoints, so
        // rounding can't reject the interval that contains both.
        let contains = |lo: f64, hi: f64, interval: &Self| {
            let (inner_lo, inner_hi) = (interval.inner.lo, interval.inner.hi);
            match (lo <= hi, inner_lo <= inner_hi) {
                (true, true) => lo <= inner_lo && inner_hi <= hi,
                // A wraparound interval also contains the values outside the bounds
                (true, false) => false,
                // A non-wraparound interval has to fit in one of the two pieces
                (false, true) => lo <= inner_lo || inner_hi <= hi,
                (false, false) => lo <= inner_lo && inner_hi <= hi,
            }
        };

        // The smallest interval containing both is one of these, or all of the bounds if
        // neither contains both.
        let candidates = [
            (self.inner.lo, self.inner.hi),
            (other.inner.lo, other.inner.hi),
            (self.inner.lo, other.inner.hi),
            (other.inner.lo, self.inner.hi),
        ];

        let mut best: Option<(f64, f64)> = None;
        for (lo, hi) in candidates {
            if !contains(lo, hi, self) || !contains(lo, hi, other) {
                continue;
            }

            best = match best {
                None => Some((lo, hi)),
                Some((best_lo, best_hi)) => {
                    let (candidate_width, best_width) = (width(lo, hi), width(best_lo, best_hi));
                    let (candidate_gap, best_gap) = (gap(lo, hi), gap(best_lo, best_hi));
                    // On a tie, prefer the larger gap, then the non-wraparound interval
                    if candidate_width < best_width
                        || (candidate_width == best_width
                            && (candidate_gap > best_gap
                                || (candidate_gap == best_gap && lo <= hi && best_lo > best_hi)))
                    {
                        Some((lo, hi))
                    } else {
                        Some((best_lo, best_hi))
                    }
                }
            };
        }

        // If no candidate contains both, one of them wraps around (two intervals that don't
        // are both contained by the one from the lower lo to the higher hi), so together
        // they also cover every value outside the bounds
        match best {
            Some((lo, hi)) => Self::new(lo, hi),
            None => Self::full(),
        }
    }
}

impl From<(f64, f64)> for WraparoundInterval {
    fn from(value: (f64, f64)) -> Self {
        WraparoundInterval::new(value.0, value.1)
    }
}

impl From<(i32, i32)> for WraparoundInterval {
    fn from(value: (i32, i32)) -> Self {
        WraparoundInterval::new(value.0 as f64, value.1 as f64)
    }
}

impl From<Interval> for WraparoundInterval {
    fn from(value: Interval) -> Self {
        WraparoundInterval::new(value.lo(), value.hi())
    }
}

impl IntervalTrait for WraparoundInterval {
    fn new(lo: f64, hi: f64) -> Self {
        Self {
            inner: Interval::new(lo, hi),
        }
    }

    fn empty() -> Self {
        Self {
            inner: Interval::empty(),
        }
    }

    fn full() -> Self {
        Self {
            inner: Interval::full(),
        }
    }

    fn lo(&self) -> f64 {
        self.inner.lo
    }

    fn hi(&self) -> f64 {
        self.inner.hi
    }

    fn is_wraparound(&self) -> bool {
        !self.is_empty() && self.inner.width() < 0.0
    }

    fn intersects_value(&self, value: f64) -> bool {
        let (left, right) = self.split();
        left.intersects_value(value) || right.intersects_value(value)
    }

    fn intersects_interval(&self, other: &Self) -> bool {
        let (left, right) = self.split();
        let (other_left, other_right) = other.split();
        left.intersects_interval(&other_left)
            || left.intersects_interval(&other_right)
            || right.intersects_interval(&other_left)
            || right.intersects_interval(&other_right)
    }

    fn contains_interval(&self, other: &Self) -> bool {
        let (left, right) = self.split();
        let (other_left, other_right) = other.split();
        match (self.is_wraparound(), other.is_wraparound()) {
            (false, false) => left.contains_interval(&other_left),
            (false, true) => {
                left.contains_interval(&other_left) && left.contains_interval(&other_right)
            }
            (true, false) => {
                left.contains_interval(&other_left) || right.contains_interval(&other_left)
            }
            (true, true) => {
                left.contains_interval(&other_left) && right.contains_interval(&other_right)
            }
        }
    }

    fn width(&self) -> f64 {
        if self.is_wraparound() {
            f64::INFINITY
        } else {
            self.inner.width()
        }
    }

    fn mid(&self) -> f64 {
        if self.is_wraparound() {
            f64::INFINITY
        } else {
            self.inner.mid()
        }
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn is_full(&self) -> bool {
        self == &Self::full()
    }

    fn merge_interval(&self, other: &Self) -> Self {
        if self.is_empty() {
            return *other;
        }

        if other.is_empty() {
            return *self;
        }

        let (wraparound, not_wraparound) = match (self.is_wraparound(), other.is_wraparound()) {
            // Handle wraparound/not wraparound below
            (true, false) => (self, other),
            (false, true) => (other, self),
            // Both are wraparound: Merge the two left intervals, then merge the two right intervals
            // and check if we need the full interval
            (true, true) => {
                let (left, right) = self.split();
                let (other_left, other_right) = other.split();

                let new_left = left.merge_interval(&other_left);
                let new_right = right.merge_interval(&other_right);

                // If the left and right intervals intersect each other, we need the full interval
                if new_left.intersects_interval(&new_right) {
                    return WraparoundInterval::full();
                } else {
                    return WraparoundInterval::new(new_right.lo(), new_left.hi());
                }
            }
            // Neither are wraparound: just merge the inner intervals
            (false, false) => {
                return Self {
                    inner: self.inner.merge_interval(&other.inner),
                };
            }
        };

        let (left, right) = wraparound.split();
        let distance_not_wraparound_left = (not_wraparound.mid() - left.hi()).abs();
        let distance_not_wraparound_right = (not_wraparound.mid() - right.lo()).abs();
        let (new_left, new_right) = if distance_not_wraparound_left < distance_not_wraparound_right
        {
            (left.merge_interval(&not_wraparound.inner), right)
        } else {
            (left, right.merge_interval(&not_wraparound.inner))
        };

        // If the left and right intervals intersect each other, we need the full interval
        if new_left.intersects_interval(&new_right) {
            WraparoundInterval::full()
        } else {
            WraparoundInterval::new(new_right.lo(), new_left.hi())
        }
    }

    fn merge_value(&self, value: f64) -> Self {
        if self.intersects_value(value) || value.is_nan() {
            return *self;
        }

        if !self.is_wraparound() {
            return Self {
                inner: self.inner.merge_value(value),
            };
        }

        // Move only one of the endpoints
        let distance_left = value - self.inner.hi;
        let distance_right = self.inner.lo - value;
        debug_assert!(distance_left > 0.0);
        debug_assert!(distance_right > 0.0);
        if distance_left < distance_right {
            Self {
                inner: Interval {
                    lo: self.inner.lo,
                    hi: value,
                },
            }
        } else {
            Self {
                inner: Interval {
                    lo: value,
                    hi: self.inner.hi,
                },
            }
        }
    }

    fn expand_by(&self, distance: f64) -> Self {
        if self.is_empty() || distance.is_nan() || distance < 0.0 {
            return *self;
        }

        if !self.is_wraparound() {
            // For non-wraparound, just expand the inner interval
            return Self {
                inner: self.inner.expand_by(distance),
            };
        }

        // For wraparound intervals, expanding means including more values
        // Wraparound interval (a, b) where a > b excludes the region (b, a)
        // To expand by distance d, we shrink the excluded region from (b, a) to (b+d, a-d)
        // This means the new wraparound interval becomes (a-d, b+d)
        let excluded_lo = expand_hi(self.inner.hi, distance); // b + d
        let excluded_hi = expand_lo(self.inner.lo, distance); // a - d

        // If the excluded region disappears (excluded_lo >= excluded_hi), we get the full interval
        if excluded_lo >= excluded_hi {
            return Self::full();
        }

        // The new wraparound interval excludes (excluded_lo, excluded_hi)
        // So the interval itself is (excluded_hi, excluded_lo)
        Self::new(excluded_hi, excluded_lo)
    }

    fn intersection(&self, other: &Self) -> Result<Self, SedonaGeometryError> {
        match (self.is_wraparound(), other.is_wraparound()) {
            // Neither is wraparound
            (false, false) => Ok(self.inner.intersection(&other.inner)?.into()),
            // One is wraparound
            (true, false) => other.intersection(self),
            (false, true) => {
                let inner = self.inner;
                let (left, right) = other.split();
                match (
                    inner.intersects_interval(&left),
                    inner.intersects_interval(&right),
                ) {
                    // Intersects both the left and right intervals
                    (true, true) => Err(SedonaGeometryError::Invalid(format!(
                        "Can't represent the intersection of {self:?} and {other:?} as a single WraparoundInterval"
                    ))),
                    // Intersects only the left interval
                    (true, false) => Ok(inner.intersection(&left)?.into()),
                    // Intersects only the right interval
                    (false, true) => Ok(inner.intersection(&right)?.into()),
                    (false, false) => Ok(WraparoundInterval::empty()),
                }
            }
            // Both are wraparound
            (true, true) => {
                // Both wraparound intervals represent complements of excluded regions
                // Intersection of complements = complement of union of excluded regions
                // self excludes (hi, lo), other excludes (other.hi, other.lo)
                // We need to find the union of these excluded regions
                let excluded_self = Interval::new(self.inner.hi, self.inner.lo);
                let excluded_other = Interval::new(other.inner.hi, other.inner.lo);

                // We can't use the excluded union if the excluded region of self and other
                // are disjoint
                if excluded_self.intersects_interval(&excluded_other) {
                    let excluded_union = excluded_self.merge_interval(&excluded_other);

                    // The intersection is the complement of the union of excluded regions
                    Ok(WraparoundInterval::new(
                        excluded_union.hi(),
                        excluded_union.lo(),
                    ))
                } else {
                    Err(SedonaGeometryError::Invalid(format!(
                        "Can't represent the intersection of {self:?} and {other:?} as a single WraparoundInterval"
                    )))
                }
            }
        }
    }
}

#[cfg(test)]
mod test {

    use super::*;

    fn test_empty<T: IntervalTrait>(empty: T) {
        assert!(empty.is_empty());

        // Equals itself
        #[allow(clippy::eq_op)]
        {
            assert_eq!(empty, empty);
        }

        // Empty intersects no values
        assert!(!empty.intersects_value(0.0));
        assert!(!empty.intersects_value(f64::INFINITY));
        assert!(!empty.intersects_value(-f64::INFINITY));
        assert!(!empty.intersects_value(f64::NAN));

        // Empty intersects no intervals
        assert!(!empty.intersects_interval(&T::new(-10.0, 10.0)));
        assert!(!empty.intersects_interval(&T::empty()));

        // ...except the full interval
        assert!(empty.intersects_interval(&T::full()));

        // Empty contains no intervals
        assert!(!empty.contains_interval(&T::new(-10.0, 10.0)));
        assert!(!empty.contains_interval(&T::full()));

        // ...except empty itself (empty set is subset of itself)
        assert!(empty.contains_interval(&T::empty()));

        // Merging NaN is still empty
        assert_eq!(empty.merge_value(f64::NAN), empty);

        // Merging an empty interval results in an empty interval
        assert_eq!(empty.merge_interval(&empty), empty);

        // Merging a value results in a interval with equal lo/hi
        assert_eq!(empty.merge_value(12.0), T::new(12.0, 12.0));

        // Merging a non-empty interval results in the other interval
        assert_eq!(
            empty.merge_interval(&T::new(10.0, 20.0)),
            T::new(10.0, 20.0)
        );

        // Intersecting an empty interval results in an empty interval
        assert_eq!(empty.intersection(&empty).unwrap(), empty);

        // Intersecting a full interval results in an empty interval
        assert_eq!(empty.intersection(&T::full()).unwrap(), empty);

        // Expanding empty interval keeps it empty
        assert_eq!(empty.expand_by(5.0), empty);
        assert_eq!(empty.expand_by(0.0), empty);
        assert_eq!(empty.expand_by(-1.0), empty);
        assert_eq!(empty.expand_by(f64::NAN), empty);
    }

    #[test]
    fn interval_empty() {
        let empty = Interval::empty();
        test_empty(empty);
    }

    #[test]
    fn wraparound_interval_empty() {
        let empty = WraparoundInterval::empty();

        // Should pass all the regular interval tests
        test_empty(empty);

        // Empty shouldn't be treated as wraparound
        assert!(!empty.is_wraparound());

        // When merging an interval where the other one is a
        // wraparound, we should get the other interval
        assert_eq!(
            empty.merge_interval(&WraparoundInterval::new(20.0, 10.0)),
            WraparoundInterval::new(20.0, 10.0)
        );
    }

    fn test_full<T: IntervalTrait>(full: T) {
        assert!(full.is_full());
        assert_eq!(full.intersection(&full).unwrap(), full);
    }

    #[test]
    fn interval_full() {
        test_full(Interval::full());
    }

    #[test]
    fn wraparound_interval_full() {
        test_full(WraparoundInterval::full());
    }

    fn test_finite<T: IntervalTrait>(finite: T) {
        // Check accessors
        assert_eq!(finite.lo(), 10.0);
        assert_eq!(finite.hi(), 20.0);
        assert_eq!(finite.mid(), 15.0);
        assert_eq!(finite.width(), 10.0);
        assert!(!finite.is_wraparound());
        assert!(!finite.is_empty());

        // Intersects endpoints and midpoint
        assert!(finite.intersects_value(10.0));
        assert!(finite.intersects_value(15.0));
        assert!(finite.intersects_value(20.0));

        // Doesn't intersect infinite values, NaN, or finite values outside
        // the range
        assert!(!finite.intersects_value(0.0));
        assert!(!finite.intersects_value(f64::INFINITY));
        assert!(!finite.intersects_value(-f64::INFINITY));
        assert!(!finite.intersects_value(f64::NAN));

        // Intervals that intersect
        assert!(finite.intersects_interval(&T::new(14.0, 16.0)));
        assert!(finite.intersects_interval(&T::new(5.0, 15.0)));
        assert!(finite.intersects_interval(&T::new(15.0, 25.0)));
        assert!(finite.intersects_interval(&T::new(5.0, 25.0)));
        assert!(finite.intersects_interval(&T::full()));

        // Barely touching ones count
        assert!(finite.intersects_interval(&T::new(5.0, 10.0)));
        assert!(finite.intersects_interval(&T::new(20.0, 25.0)));

        // Intervals that don't intersect
        assert!(!finite.intersects_interval(&T::new(0.0, 5.0)));
        assert!(!finite.intersects_interval(&T::new(25.0, 30.0)));
        assert!(!finite.intersects_interval(&T::empty()));

        // Intervals that are contained
        assert!(finite.contains_interval(&T::new(14.0, 16.0)));
        assert!(finite.contains_interval(&T::new(10.0, 15.0)));
        assert!(finite.contains_interval(&T::new(15.0, 20.0)));
        assert!(finite.contains_interval(&T::new(10.0, 20.0))); // itself
        assert!(finite.contains_interval(&T::empty()));

        // Intervals that are not contained
        assert!(!finite.contains_interval(&T::new(5.0, 15.0))); // extends below
        assert!(!finite.contains_interval(&T::new(15.0, 25.0))); // extends above
        assert!(!finite.contains_interval(&T::new(5.0, 25.0))); // extends both ways
        assert!(!finite.contains_interval(&T::new(0.0, 5.0))); // completely below
        assert!(!finite.contains_interval(&T::new(25.0, 30.0))); // completely above
        assert!(!finite.contains_interval(&T::full())); // full interval is larger

        // Merging NaN
        assert_eq!(finite.merge_value(f64::NAN), finite);

        // Merging Infinities
        assert_eq!(
            finite.merge_value(f64::INFINITY),
            T::new(finite.lo(), f64::INFINITY)
        );
        assert_eq!(
            finite.merge_value(-f64::INFINITY),
            T::new(-f64::INFINITY, finite.hi())
        );

        // Merging a value within the interval
        assert_eq!(finite.merge_value(15.0), finite);

        // Merging a value above
        assert_eq!(finite.merge_value(25.0), T::new(10.0, 25.0));

        // Merging a value below
        assert_eq!(finite.merge_value(5.0), T::new(5.0, 20.0));

        // Merging an empty interval
        assert_eq!(finite.merge_interval(&T::empty()), finite);

        // Merging an interval with itself
        assert_eq!(finite.merge_interval(&finite), finite);

        // Merging an interval with the full interval
        assert_eq!(finite.merge_interval(&T::full()), T::full());

        // Merging an interval within the interval
        assert_eq!(finite.merge_interval(&T::new(14.0, 16.0)), finite);

        // Merging a partially overlapping interval below
        assert_eq!(finite.merge_interval(&T::new(5.0, 15.0)), T::new(5.0, 20.0));

        // Merging a partially overlapping interval above
        assert_eq!(
            finite.merge_interval(&T::new(15.0, 25.0)),
            T::new(10.0, 25.0)
        );

        // Merging a disjoint interval below
        assert_eq!(finite.merge_interval(&T::new(0.0, 5.0)), T::new(0.0, 20.0));

        // Merging a disjoint interval above
        assert_eq!(
            finite.merge_interval(&T::new(25.0, 30.0)),
            T::new(10.0, 30.0)
        );

        // Intersecting an interval with the empty interval
        assert_eq!(finite.intersection(&T::empty()).unwrap(), T::empty());

        // Intersecting an interval with the full interval
        assert_eq!(finite.intersection(&T::full()).unwrap(), finite);

        // Intersecting finite intervals with a non-empty result
        assert_eq!(
            finite
                .intersection(&T::new(finite.mid(), finite.hi() + 1.0))
                .unwrap(),
            T::new(finite.mid(), finite.hi())
        );

        // Intersecting finite intervals with an empty result
        assert_eq!(
            finite
                .intersection(&T::new(finite.hi() + 1.0, finite.hi() + 2.0))
                .unwrap(),
            T::empty()
        );

        // Expanding by positive distance
        assert_eq!(finite.expand_by(2.0), T::new(8.0, 22.0));
        assert_eq!(finite.expand_by(5.0), T::new(5.0, 25.0));

        // Values whose computed distance is exactly the expansion are included:
        // 1.0 - 0.3 is 0.7, but 1.0 - 0.7 is 0.30000000000000004
        assert!(T::new(1.0, 1.0).expand_by(0.7).intersects_value(0.3));
        assert!(T::new(-1.0, -1.0).expand_by(0.7).intersects_value(-0.3));

        // 1.0 - -tiny is 1.0, but 1.0 - 1.0 is 0.0
        let tiny = 2f64.powi(-54);
        assert!(T::new(1.0, 1.0).expand_by(1.0).intersects_value(-tiny));
        assert!(T::new(-1.0, -1.0).expand_by(1.0).intersects_value(tiny));

        // Only the endpoint that would exclude such a value is rounded outward:
        // 1.0 - (-1.0).next_down() is 2.0, but 5.0.next_up() - 3.0 is more than 2.0
        let expanded = T::new(1.0, 3.0).expand_by(2.0);
        assert!(expanded.intersects_value((-1f64).next_down()));
        assert_eq!(expanded.hi(), 5.0);

        // Expanding by zero does nothing
        assert_eq!(finite.expand_by(0.0), finite);

        // Expanding by negative distance does nothing
        assert_eq!(finite.expand_by(-1.0), finite);

        // Expanding by NaN does nothing
        assert_eq!(finite.expand_by(f64::NAN), finite);
    }

    #[test]
    fn interval_finite() {
        let finite = Interval::new(10.0, 20.0);
        test_finite(finite);
    }

    #[test]
    fn wraparound_interval_finite() {
        let finite = WraparoundInterval::new(10.0, 20.0);
        test_finite(finite);

        // Convert to an Interval
        let interval: Interval = finite.try_into().unwrap();
        assert_eq!(interval, Interval::new(10.0, 20.0));
    }

    #[test]
    fn wraparound_interval_actually_wraparound_accessors() {
        // Everything *except* the interval (10, 20)
        let wraparound = WraparoundInterval::new(20.0, 10.0);
        assert!(wraparound.is_wraparound());
        assert!(!wraparound.is_empty());
        assert_eq!(wraparound.mid(), f64::INFINITY);
    }

    #[test]
    fn wraparound_interval_actually_wraparound_intersects_value() {
        // Everything *except* the interval (10, 20)
        let wraparound = WraparoundInterval::new(20.0, 10.0);

        // Intersects endpoints but not a point between them
        assert!(wraparound.intersects_value(10.0));
        assert!(wraparound.intersects_value(20.0));
        assert!(!wraparound.intersects_value(15.0));

        // Intersects positive and negative infinity
        assert!(wraparound.intersects_value(f64::INFINITY));
        assert!(wraparound.intersects_value(-f64::INFINITY));

        // ...but not NaN
        assert!(!wraparound.intersects_value(f64::NAN));
    }

    #[test]
    fn wraparound_interval_actually_wraparound_intersects_interval() {
        // Everything *except* the interval (10, 20)
        let wraparound = WraparoundInterval::new(20.0, 10.0);

        // Intersects itself
        assert!(wraparound.intersects_interval(&wraparound));

        // Intersects the full interval
        assert!(wraparound.intersects_interval(&WraparoundInterval::full()));

        // Interval completely between endpoints doesn't intersect
        assert!(!wraparound.intersects_interval(&WraparoundInterval::new(14.0, 16.0)));
        // ...unless it's also wraparound
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(16.0, 14.0)));

        // Intervals overlapping endpoints intersect whether the are or aren't wraparound
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(5.0, 15.0)));
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(15.0, 5.0)));
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(15.0, 25.0)));
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(25.0, 15.0)));

        // Barely touching ones still intersect whether the are or aren't wraparound
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(5.0, 10.0)));
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(10.0, 5.0)));
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(20.0, 25.0)));
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(25.0, 20.0)));

        // Intervals completely above and below endpoints do intersect whether they
        // are or aren't wraparound
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(0.0, 5.0)));
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(5.0, 0.0)));
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(25.0, 30.0)));
        assert!(wraparound.intersects_interval(&WraparoundInterval::new(30.0, 25.0)));
    }

    #[test]
    fn wraparound_interval_actually_wraparound_contains_interval() {
        // Everything *except* the interval (10, 20)
        let wraparound = WraparoundInterval::new(20.0, 10.0);

        // Contains itself
        assert!(wraparound.contains_interval(&wraparound));

        // Empty is contained by everything
        assert!(wraparound.contains_interval(&WraparoundInterval::empty()));

        // Does not contain the full interval
        assert!(!wraparound.contains_interval(&WraparoundInterval::full()));

        // Regular interval completely between endpoints is not contained
        assert!(!wraparound.contains_interval(&WraparoundInterval::new(14.0, 16.0)));

        // Wraparound intervals that exclude more (narrower included regions) are contained
        assert!(wraparound.contains_interval(&WraparoundInterval::new(22.0, 8.0))); // excludes (8,22) which is larger than (10,20)
        assert!(!wraparound.contains_interval(&WraparoundInterval::new(18.0, 12.0))); // excludes (12,18) which is smaller than (10,20)

        // Regular intervals can fit in either included part.
        assert!(wraparound.contains_interval(&WraparoundInterval::new(0.0, 5.0)));
        assert!(wraparound.contains_interval(&WraparoundInterval::new(-5.0, 10.0)));
        assert!(wraparound.contains_interval(&WraparoundInterval::new(25.0, 30.0)));
        assert!(wraparound.contains_interval(&WraparoundInterval::new(20.0, 25.0)));
        assert!(WraparoundInterval::full().contains_interval(&wraparound));

        // Regular intervals that overlap the excluded zone are not contained
        assert!(!wraparound.contains_interval(&WraparoundInterval::new(5.0, 15.0))); // overlaps excluded zone
        assert!(!wraparound.contains_interval(&WraparoundInterval::new(15.0, 25.0))); // overlaps excluded zone

        // Wraparound intervals that exclude less (wider included regions) are not contained
        assert!(!wraparound.contains_interval(&WraparoundInterval::new(15.0, 5.0))); // excludes (5,15) which is smaller
        assert!(!wraparound.contains_interval(&WraparoundInterval::new(25.0, 15.0)));
        // excludes (15,25) which is smaller
    }

    #[test]
    fn wraparound_interval_actually_wraparound_merge_value() {
        // Everything *except* the interval (10, 20)
        let wraparound = WraparoundInterval::new(20.0, 10.0);

        // Merging NaN
        assert_eq!(wraparound.merge_value(f64::NAN), wraparound);

        // Merging a value closer to the left endpoint should move
        // that endpoint
        assert_eq!(
            wraparound.merge_value(12.0),
            WraparoundInterval::new(20.0, 12.0)
        );

        // Merging a value closer to the right endpoint should move
        // that endpoint
        assert_eq!(
            wraparound.merge_value(18.0),
            WraparoundInterval::new(18.0, 10.0)
        );

        // Merging a value that is already intersecting shouldn't change the interval
        assert_eq!(wraparound.merge_value(5.0), wraparound);
        assert_eq!(wraparound.merge_value(10.0), wraparound);
        assert_eq!(wraparound.merge_value(20.0), wraparound);
        assert_eq!(wraparound.merge_value(25.0), wraparound);
    }

    #[test]
    fn wraparound_interval_actually_wraparound_merge_interval() {
        // Everything *except* the interval (10, 20)
        let wraparound = WraparoundInterval::new(20.0, 10.0);

        // Merging an empty interval
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::empty()),
            wraparound
        );

        // Merging an interval with itself
        assert_eq!(wraparound.merge_interval(&wraparound), wraparound);

        // Merging a wraparound interval with a "larger" wraparound interval
        //           10         20
        // <==========|          |============>
        // <==============|  |================>
        //               14  16
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(16.0, 14.0)),
            WraparoundInterval::new(16.0, 14.0)
        );

        // Merging a wraparound interval with a "smaller" wraparound interval
        //           10         20
        // <==========|          |============>
        // <=====|                    |=======>
        //       5                    25
        // <==========|          |============>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(25.0, 5.0)),
            wraparound
        );

        // Merge with partially intersecting wraparounds
        //           10         20
        // <==========|          |============>
        // <=====|          |=================>
        //       5          15
        // <==========|     |=================>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(15.0, 5.0)),
            WraparoundInterval::new(15.0, 10.0)
        );

        //           10         20
        // <==========|          |============>
        // <================|          |======>
        //                  15         25
        // <================|    |============>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(25.0, 15.0)),
            WraparoundInterval::new(20.0, 15.0)
        );

        // Merge wraparound with wraparound whose union is the full interval
        //           10         20
        // <==========|          |=========================>
        // <=============================|          |======>
        //                               25         30
        // <===============================================>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(30.0, 25.0)),
            WraparoundInterval::full()
        );

        //                    10         20
        // <===================|          |================>
        // <==|          |=================================>
        //    0          5
        // <===============================================>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(5.0, 0.0)),
            WraparoundInterval::full()
        );

        // Merge wraparound with a regular interval completely contained by the original
        //                  10         20
        // <=================|          |==================>
        //                                   |=========|
        //                                  25         30
        // <=================|          |==================>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(25.0, 30.0)),
            wraparound
        );

        //                  10         20
        // <=================|          |==================>
        //  |=========|
        //  0         5
        // <=================|          |==================>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(0.0, 5.0)),
            wraparound
        );

        // Merge wraparound with a partially intersecting regular interval that
        // should extend the left side
        //                  10         20
        // <=================|          |==================>
        //              |=========|
        //              5         15
        // <======================|     |==================>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(5.0, 15.0)),
            WraparoundInterval::new(20.0, 15.0)
        );

        // Merge wraparound with a partially intersecting regular interval that
        // should extend the right side
        //                  10         20
        // <=================|          |==================>
        //                         |=========|
        //                         15        25
        // <=================|     |==================>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(15.0, 25.0)),
            WraparoundInterval::new(15.0, 10.0)
        );

        // Merge wraparound with a disjoint regular interval that should extend the left side
        //                  10         20
        // <=================|          |==================>
        //                     |==|
        //                    12  15
        // <======================|     |==================>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(12.0, 15.0)),
            WraparoundInterval::new(20.0, 15.0)
        );

        // Merge wraparound with a disjoint regular interval that should extend the right side
        //                  10         20
        // <=================|          |==================>
        //                         |==|
        //                        15  18
        // <=================|     |==================>
        assert_eq!(
            wraparound.merge_interval(&WraparoundInterval::new(15.0, 18.0)),
            WraparoundInterval::new(15.0, 10.0)
        );
    }

    #[test]
    fn wraparound_interval_actually_wraparound_intersection() {
        // Everything *except* the interval (10, 20)
        let wraparound = WraparoundInterval::new(20.0, 10.0);

        // Intersecting an empty interval
        assert_eq!(
            wraparound
                .intersection(&WraparoundInterval::empty())
                .unwrap(),
            WraparoundInterval::empty()
        );

        // Intersecting an interval with itself
        assert_eq!(wraparound.intersection(&wraparound).unwrap(), wraparound);

        // Intersecting a wraparound interval with a "larger" wraparound interval
        //           10         20
        // <==========|          |============>
        // <==============|  |================>
        //               14  16
        assert_eq!(
            wraparound
                .intersection(&WraparoundInterval::new(16.0, 14.0))
                .unwrap(),
            wraparound
        );

        // Intersecting a wraparound interval with a "smaller" wraparound interval
        //           10         20
        // <==========|          |============>
        // <=====|                    |=======>
        //       5                    25
        // <=====|                    |=======>
        assert_eq!(
            wraparound
                .intersection(&WraparoundInterval::new(25.0, 5.0))
                .unwrap(),
            WraparoundInterval::new(25.0, 5.0)
        );

        // Intersecting with partially intersecting wraparounds
        //           10         20
        // <==========|          |============>
        // <=====|          |=================>
        //       5          15
        // <=====|               |============>
        assert_eq!(
            wraparound
                .intersection(&WraparoundInterval::new(15.0, 5.0))
                .unwrap(),
            WraparoundInterval::new(20.0, 5.0)
        );

        //           10         20
        // <==========|          |============>
        // <================|          |======>
        //                  15         25
        // <==========|                |======>
        assert_eq!(
            wraparound
                .intersection(&WraparoundInterval::new(25.0, 15.0))
                .unwrap(),
            WraparoundInterval::new(25.0, 10.0)
        );

        // Intersecting wraparound with that would require >1 interval to represent
        //           10         20
        // <==========|          |=========================>
        // <=============================|          |======>
        //                               25         30
        // <==========|          |=======|          |======>
        wraparound
            .intersection(&WraparoundInterval::new(30.0, 25.0))
            .unwrap_err();

        //                    10         20
        // <===================|          |================>
        // <==|          |=================================>
        //    0          5
        // <==|          |=====|          |================>
        wraparound
            .intersection(&WraparoundInterval::new(5.0, 0.0))
            .unwrap_err();

        // Intersecting wraparound with a regular interval completely contained by the original
        //                  10         20
        // <=================|          |==================>
        //                                   |=========|
        //                                  25         30
        //                                   |=========|
        assert_eq!(
            wraparound
                .intersection(&WraparoundInterval::new(25.0, 30.0))
                .unwrap(),
            WraparoundInterval::new(25.0, 30.0)
        );

        //                  10         20
        // <=================|          |==================>
        //  |=========|
        //  0         5
        //  |=========|
        assert_eq!(
            wraparound
                .intersection(&WraparoundInterval::new(0.0, 5.0))
                .unwrap(),
            WraparoundInterval::new(0.0, 5.0)
        );

        // Intersecting wraparound with a partially intersecting regular interval that
        // intersects the left side
        //                  10         20
        // <=================|          |==================>
        //              |=========|
        //              5         15
        //              |====|
        assert_eq!(
            wraparound
                .intersection(&WraparoundInterval::new(5.0, 15.0))
                .unwrap(),
            WraparoundInterval::new(5.0, 10.0)
        );

        // Intersecting wraparound with a partially intersecting regular interval that
        // intersects the right side
        //                  10         20
        // <=================|          |==================>
        //                         |=========|
        //                         15        25
        //                              |====|
        assert_eq!(
            wraparound
                .intersection(&WraparoundInterval::new(15.0, 25.0))
                .unwrap(),
            WraparoundInterval::new(20.0, 25.0)
        );

        // Intersecting wraparound with a disjoint regular interval
        //                  10         20
        // <=================|          |==================>
        //                     |==|
        //                    12  15
        //
        assert_eq!(
            wraparound
                .intersection(&WraparoundInterval::new(12.0, 15.0))
                .unwrap(),
            WraparoundInterval::empty()
        );
    }

    #[test]
    fn wraparound_interval_actually_wraparound_expand_by() {
        // Everything *except* the interval (10, 20)
        let wraparound = WraparoundInterval::new(20.0, 10.0);

        // Expanding by a small amount shrinks the excluded region
        // Original excludes (10, 20), expanding by 2 should exclude (12, 18)
        // So the new interval should be (18, 12) = everything except (12, 18)
        assert_eq!(
            wraparound.expand_by(2.0),
            WraparoundInterval::new(18.0, 12.0)
        ); // now excludes (12, 18)

        // Expanding by 4 should exclude (14, 16)
        assert_eq!(
            wraparound.expand_by(4.0),
            WraparoundInterval::new(16.0, 14.0)
        ); // now excludes (14, 16)

        // Expanding by 5.0 should exactly eliminate the excluded region
        // excluded region (10, 20) shrinks to (15, 15) which is empty
        assert_eq!(wraparound.expand_by(5.0), WraparoundInterval::full()); // excluded region disappears

        // Any expansion greater than 5.0 should also give full interval
        assert_eq!(wraparound.expand_by(6.0), WraparoundInterval::full());

        assert_eq!(wraparound.expand_by(100.0), WraparoundInterval::full());

        // Expanding by zero does nothing
        assert_eq!(wraparound.expand_by(0.0), wraparound);

        // Expanding by negative distance does nothing
        assert_eq!(wraparound.expand_by(-1.0), wraparound);

        // Expanding by NaN does nothing
        assert_eq!(wraparound.expand_by(f64::NAN), wraparound);

        // Test a finite (non-wraparound) wraparound interval
        let non_wraparound = WraparoundInterval::new(10.0, 20.0);
        assert!(!non_wraparound.is_wraparound());
        assert_eq!(
            non_wraparound.expand_by(2.0),
            WraparoundInterval::new(8.0, 22.0)
        );

        // Test another wraparound case - excludes (5, 15) with width 10
        let wraparound2 = WraparoundInterval::new(15.0, 5.0);
        // Expanding by 3 should shrink excluded region from (5, 15) to (8, 12)
        assert_eq!(
            wraparound2.expand_by(3.0),
            WraparoundInterval::new(12.0, 8.0)
        );

        // Expanding by 5 should make excluded region disappear: (5+5, 15-5) = (10, 10)
        assert_eq!(wraparound2.expand_by(5.0), WraparoundInterval::full());
    }

    #[test]
    fn wraparound_interval_merge_value_within() {
        let bounds = Interval::new(-180.0, 180.0);

        // Merging successive values across the antimeridian should wrap around
        let merged = WraparoundInterval::empty()
            .merge_value_within(-179.0, &bounds)
            .merge_value_within(179.0, &bounds);
        assert_eq!(merged, WraparoundInterval::new(179.0, -179.0));
        // ...where merge_value() doesn't
        assert_eq!(
            WraparoundInterval::empty()
                .merge_value(-179.0)
                .merge_value(179.0),
            WraparoundInterval::new(-179.0, 179.0)
        );

        // Further values move the nearer endpoint
        assert_eq!(
            merged.merge_value_within(170.0, &bounds),
            WraparoundInterval::new(170.0, -179.0)
        );
        assert_eq!(
            merged.merge_value_within(-170.0, &bounds),
            WraparoundInterval::new(179.0, -170.0)
        );

        // A value inside the interval doesn't change it
        assert_eq!(merged.merge_value_within(180.0, &bounds), merged);
        assert_eq!(merged.merge_value_within(-180.0, &bounds), merged);

        // Values that don't need to wrap around give the same result as merge_value()
        let finite = WraparoundInterval::new(10.0, 20.0);
        assert_eq!(
            finite.merge_value_within(30.0, &bounds),
            WraparoundInterval::new(10.0, 30.0)
        );
        assert_eq!(
            finite.merge_value_within(0.0, &bounds),
            WraparoundInterval::new(0.0, 20.0)
        );

        // A value closer to the other side wraps around
        assert_eq!(
            finite.merge_value_within(-170.0, &bounds),
            WraparoundInterval::new(10.0, -170.0)
        );

        // Ties prefer the non-wraparound interval
        assert_eq!(
            WraparoundInterval::new(0.0, 0.0).merge_value_within(180.0, &bounds),
            WraparoundInterval::new(0.0, 180.0)
        );
        assert_eq!(
            WraparoundInterval::new(0.0, 0.0).merge_value_within(-180.0, &bounds),
            WraparoundInterval::new(-180.0, 0.0)
        );

        // NaN is ignored
        assert_eq!(merged.merge_value_within(f64::NAN, &bounds), merged);
        assert_eq!(
            WraparoundInterval::empty().merge_value_within(f64::NAN, &bounds),
            WraparoundInterval::empty()
        );
    }

    #[test]
    fn wraparound_interval_merge_interval_within() {
        let bounds = Interval::new(-180.0, 180.0);
        let east = WraparoundInterval::new(170.0, 175.0);
        let west = WraparoundInterval::new(-175.0, -170.0);

        // Empty intervals
        assert_eq!(
            WraparoundInterval::empty().merge_interval_within(&east, &bounds),
            east
        );
        assert_eq!(
            east.merge_interval_within(&WraparoundInterval::empty(), &bounds),
            east
        );

        // Two intervals on either side of the antimeridian
        assert_eq!(
            east.merge_interval_within(&west, &bounds),
            WraparoundInterval::new(170.0, -170.0)
        );
        assert_eq!(
            west.merge_interval_within(&east, &bounds),
            WraparoundInterval::new(170.0, -170.0)
        );
        // ...where merge_interval() doesn't wrap around
        assert_eq!(
            east.merge_interval(&west),
            WraparoundInterval::new(-175.0, 175.0)
        );

        // Non-integer coordinates
        assert_eq!(
            WraparoundInterval::new(170.1, 175.3)
                .merge_interval_within(&WraparoundInterval::new(-175.7, -170.2), &bounds),
            WraparoundInterval::new(170.1, -170.2)
        );
        assert_eq!(
            WraparoundInterval::new(-0.3, 0.7)
                .merge_interval_within(&WraparoundInterval::new(179.9, -179.9), &bounds),
            WraparoundInterval::new(-0.3, -179.9)
        );

        // Two intervals that are closer without wrapping around
        let a = WraparoundInterval::new(-10.0, 0.0);
        let b = WraparoundInterval::new(10.0, 20.0);
        assert_eq!(
            a.merge_interval_within(&b, &bounds),
            WraparoundInterval::new(-10.0, 20.0)
        );

        // An interval that contains the other
        let wraparound = WraparoundInterval::new(160.0, -160.0);
        assert_eq!(wraparound.merge_interval_within(&east, &bounds), wraparound);
        assert_eq!(east.merge_interval_within(&wraparound, &bounds), wraparound);

        // A value at one end of the bounds isn't treated as the other end, so the result
        // still contains it
        let merged = WraparoundInterval::new(-180.0, 10.0)
            .merge_interval_within(&WraparoundInterval::new(180.0, 180.0), &bounds);
        assert_eq!(merged, WraparoundInterval::new(180.0, 10.0));
        assert!(merged.intersects_value(180.0));
        assert!(merged.intersects_value(-180.0));
        assert_eq!(
            WraparoundInterval::new(-10.0, 180.0).merge_value_within(-180.0, &bounds),
            WraparoundInterval::new(-10.0, -180.0)
        );

        // A wraparound interval and an interval that extends it
        assert_eq!(
            wraparound.merge_interval_within(&WraparoundInterval::new(-165.0, -150.0), &bounds),
            WraparoundInterval::new(160.0, -150.0)
        );
        assert_eq!(
            wraparound.merge_interval_within(&WraparoundInterval::new(150.0, 165.0), &bounds),
            WraparoundInterval::new(150.0, -160.0)
        );

        // Two wraparound intervals
        assert_eq!(
            wraparound.merge_interval_within(&WraparoundInterval::new(170.0, -150.0), &bounds),
            WraparoundInterval::new(160.0, -150.0)
        );

        // Intervals that together cover the bounds
        assert_eq!(
            WraparoundInterval::new(-180.0, 0.0)
                .merge_interval_within(&WraparoundInterval::new(0.0, 180.0), &bounds),
            WraparoundInterval::new(-180.0, 180.0)
        );
        // ...where one wraps around, so it also covers the values outside the bounds
        assert_eq!(
            WraparoundInterval::new(0.0, 10.0)
                .merge_interval_within(&WraparoundInterval::new(10.0, 0.0), &bounds),
            WraparoundInterval::full()
        );
        assert_eq!(
            WraparoundInterval::new(-180.0, 180.0).merge_interval_within(&wraparound, &bounds),
            WraparoundInterval::full()
        );

        // A value outside the bounds that a wraparound interval already contains is kept
        // through later merges
        let merged = WraparoundInterval::empty()
            .merge_value_within(170.0, &bounds)
            .merge_value_within(-170.0, &bounds)
            .merge_value_within(181.0, &bounds);
        assert_eq!(merged, WraparoundInterval::new(170.0, -170.0));
        let merged = merged.merge_interval_within(&WraparoundInterval::new(-170.0, 170.0), &bounds);
        assert!(merged.intersects_value(181.0), "{merged:?}");

        // A gap that rounding hides from the widths is kept
        assert_eq!(
            WraparoundInterval::new(-180.0, 0.0)
                .merge_interval_within(&WraparoundInterval::new(1e-15, 180.0), &bounds),
            WraparoundInterval::new(1e-15, 0.0)
        );

        // Ties prefer the non-wraparound interval
        assert_eq!(
            WraparoundInterval::new(-90.0, -90.0)
                .merge_interval_within(&WraparoundInterval::new(90.0, 90.0), &bounds),
            WraparoundInterval::new(-90.0, 90.0)
        );
    }

    #[test]
    fn wraparound_interval_merge_within_falls_back() {
        let bounds = Interval::new(-180.0, 180.0);
        let east = WraparoundInterval::new(170.0, 175.0);
        let west = WraparoundInterval::new(-175.0, -170.0);

        // Full intervals and intervals outside the bounds merge as merge_interval() does
        for other in [
            WraparoundInterval::full(),
            WraparoundInterval::new(170.0, 190.0),
            WraparoundInterval::new(-190.0, -170.0),
        ] {
            assert_eq!(
                east.merge_interval_within(&other, &bounds),
                east.merge_interval(&other)
            );
            assert_eq!(
                other.merge_interval_within(&east, &bounds),
                other.merge_interval(&east)
            );
        }
        assert_eq!(
            east.merge_value_within(190.0, &bounds),
            east.merge_value(190.0)
        );

        // A value outside the bounds merges as merge_value() does, so a wraparound interval
        // that already contains it doesn't change
        let narrow_gap = WraparoundInterval::new(1e-15, -1e-15);
        assert_eq!(narrow_gap.merge_value_within(-181.0, &bounds), narrow_gap);
        assert_eq!(narrow_gap.merge_value(-181.0), narrow_gap);

        // ...which still contains both and stays finite
        let wraparound = WraparoundInterval::new(160.0, -160.0);
        for (a, b) in [
            (east, WraparoundInterval::new(185.0, 190.0)),
            (west, WraparoundInterval::new(-190.0, -185.0)),
            (wraparound, WraparoundInterval::new(185.0, 190.0)),
            (wraparound, WraparoundInterval::new(-190.0, -185.0)),
            (wraparound, WraparoundInterval::new(-10.0, 200.0)),
        ] {
            let merged = a.merge_interval_within(&b, &bounds);
            for value in [a.lo(), a.hi(), b.lo(), b.hi()] {
                assert!(
                    merged.intersects_value(value),
                    "{a:?} merged with {b:?} gave {merged:?}, which doesn't contain {value}"
                );
            }
            assert!(!merged.is_full(), "{a:?} merged with {b:?} gave {merged:?}");
        }

        // Bounds that aren't finite with lo < hi merge as merge_interval() does
        for bad_bounds in [
            Interval::empty(),
            Interval::full(),
            Interval::new(0.0, 0.0),
            Interval::new(180.0, -180.0),
            Interval::new(f64::NAN, 180.0),
            Interval::new(-f64::MAX, f64::MAX),
        ] {
            assert_eq!(
                east.merge_interval_within(&west, &bad_bounds),
                east.merge_interval(&west)
            );
        }
    }

    /// Check merge_interval_within() against a brute force search over every interval with
    /// endpoints in grid, which must include -180 and 180. The smallest interval containing
    /// two intervals has its endpoints on the grid if theirs are, so the search finds it.
    fn check_merge_within_is_smallest_cover(grid: &[f64]) {
        let bounds = Interval::new(-180.0, 180.0);
        let width = |interval: &WraparoundInterval| {
            if interval.is_wraparound() {
                360.0 - (interval.lo() - interval.hi())
            } else {
                interval.hi() - interval.lo()
            }
        };

        // Which of these values (the grid points, the midpoints between them and values
        // outside the bounds) an interval contains, as a bit mask
        let mut samples = grid.to_vec();
        samples.extend(grid.windows(2).map(|pair| (pair[0] + pair[1]) / 2.0));
        samples.extend([-190.0, 190.0]);
        assert!(samples.len() <= 64);
        let covered = |interval: &WraparoundInterval| -> u64 {
            samples
                .iter()
                .enumerate()
                .filter(|(_, value)| interval.intersects_value(**value))
                .fold(0, |mask, (i, _)| mask | (1 << i))
        };

        let mut intervals = Vec::new();
        for lo in grid {
            for hi in grid {
                let interval = WraparoundInterval::new(*lo, *hi);
                intervals.push((interval, covered(&interval), width(&interval)));
            }
        }
        let inputs = intervals.clone();
        let full = WraparoundInterval::full();
        intervals.push((full, covered(&full), f64::INFINITY));

        for (a, a_covered, _) in &inputs {
            for (b, b_covered, _) in &inputs {
                let needed = a_covered | b_covered;
                let merged = a.merge_interval_within(b, &bounds);
                assert_eq!(
                    covered(&merged) & needed,
                    needed,
                    "{a:?} merged with {b:?} gave {merged:?}, which doesn't contain both"
                );

                let smallest = intervals
                    .iter()
                    .filter(|(_, candidate_covered, _)| candidate_covered & needed == needed)
                    .map(|(_, _, candidate_width)| *candidate_width)
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    width(&merged) == smallest || (width(&merged) - smallest).abs() < 1e-9,
                    "{a:?} merged with {b:?} gave {merged:?}, but the smallest width is {smallest}"
                );
            }

            // merge_value_within() returns early for a value that a already intersects, which
            // must agree with the search
            for value in &samples {
                if a.intersects_value(*value) {
                    let single = WraparoundInterval::new(*value, *value);
                    assert_eq!(
                        a.merge_interval_within(&single, &bounds),
                        *a,
                        "{a:?} with {value}"
                    );
                    assert_eq!(
                        a.merge_value_within(*value, &bounds),
                        *a,
                        "{a:?} with {value}"
                    );
                }
            }
        }
    }

    #[test]
    fn wraparound_interval_merge_within_is_smallest_cover() {
        let grid: Vec<f64> = (-6..=6).map(|i| i as f64 * 30.0).collect();
        check_merge_within_is_smallest_cover(&grid);

        // Non-integer coordinates, where widths and offsets are rounded
        check_merge_within_is_smallest_cover(&[
            -180.0, -179.9, -170.2, -100.7, -45.25, -0.3, 0.1, 33.3, 89.9, 120.7, 170.1, 179.9,
            180.0,
        ]);
    }

    #[test]
    fn wraparound_interval_actually_wraparound_convert() {
        // Everything *except* the interval (10, 20)
        let wraparound = WraparoundInterval::new(20.0, 10.0);

        // Can't convert a wraparound interval that actually wraps around to an Interval
        let err = Interval::try_from(wraparound).unwrap_err();
        assert!(
            err.to_string()
                .contains("Can't convert wraparound interval")
        );
    }
}
