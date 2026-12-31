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

use std::{
    cell::RefCell,
    cmp::Ordering as CmpOrdering,
    collections::BinaryHeap,
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion_common::{DataFusionError, Result};
use datafusion_common_runtime::JoinSet;
use float_next_after::NextAfter;
use geo::{BoundingRect, Centroid, Distance, Euclidean, Geometry, Rect, coord};
use geo_index::rtree::{
    NeighborsOptions, RTree, RTreeBuilder, RTreeIndex, sort::HilbertSort, util::f64_box_to_f32,
};
use parking_lot::Mutex;
use sedona_expr::statistics::GeoStatistics;
use sedona_geo::to_geo::item_to_geometry;
use sedona_geometry::interval::Interval;
use wkb::reader::Wkb;

use crate::index::SpatialIndex;
use crate::index::spatial_index::DISTANCE_TOLERANCE;
use crate::{
    evaluated_batch::EvaluatedBatch,
    index::{
        IndexQueryResult, QueryResultMetrics,
        knn_adapter::{
            KnnComponents, SedonaKnnAdapter, euclidean_point_to_box_distance,
            haversine_point_to_box_lower_bound,
        },
    },
    operand_evaluator::distance_value_at,
    refine::IndexQueryResultRefiner,
    spatial_predicate::SpatialPredicate,
    utils::yield_timer::{YieldTimer, yield_interval},
};
use arrow::array::BooleanBufferBuilder;
use async_trait::async_trait;
use sedona_common::{ExecutionMode, option::SpatialJoinOptions, sedona_internal_err};

/// A probe row with more candidates than this is refined in pieces of this many
/// candidates, with a chance to yield before each piece.
const REFINE_PIECE_SIZE: usize = 64;

struct DefaultSpatialIndexInner {
    pub(crate) schema: SchemaRef,
    pub(crate) options: SpatialJoinOptions,

    /// The refiner for refining the index query results.
    pub(crate) refiner: Arc<dyn IndexQueryResultRefiner>,

    /// R-tree index for the geometry batches. It takes MBRs as query windows and returns
    /// data indexes. These data indexes should be translated using `data_id_to_batch_pos` to get
    /// the original geometry batch index and row index, or translated using `prepared_geom_idx_vec`
    /// to get the prepared geometries array index.
    pub(crate) rtree: RTree<f32>,

    /// Absolute bounds of the coordinate system
    ///
    /// This value should be `None` if each input feature has exactly one item in the tree and
    /// each probe input is guaranteed to have non-wraparound bounds. This is the case when using
    /// non-wraparound bounds like those computed by the default evaluated geometry array
    /// constructor. If this is Some, it must contain the bounds of any rectangle in the tree. This
    /// is needed to split probe rectangles into finite queries when querying the tree.
    pub(crate) wraparound: Option<Interval>,

    /// Indexed batches containing evaluated geometry arrays. It contains the original record
    /// batches and geometry arrays obtained by evaluating the geometry expression on the build side.
    pub(crate) indexed_batches: Vec<EvaluatedBatch>,
    /// An array for translating rtree data index to geometry batch index and row index
    pub(crate) data_id_to_batch_pos: Vec<(i32, i32)>,

    /// An array for translating rtree data index to consecutive index. Each geometry may be indexed by
    /// multiple boxes, so there could be multiple data indexes for the same geometry. A mapping for
    /// squashing the index makes it easier for persisting per-geometry auxiliary data for evaluating
    /// the spatial predicate. This is extensively used by the spatial predicate evaluators for storing
    /// prepared geometries.
    pub(crate) geom_idx_vec: Vec<usize>,

    /// Shared bitmap builders for visited build side indices, one per batch
    pub(crate) visited_build_side: Option<Mutex<Vec<BooleanBufferBuilder>>>,

    /// Counter of running probe-threads, potentially able to update `bitmap`.
    /// Each time a probe thread finished probing the index, it will decrement the counter.
    /// The last finished probe thread will produce the extra output batches for unmatched
    /// build side when running left-outer joins. See also [`report_probe_completed`].
    pub(crate) probe_threads_counter: AtomicUsize,

    /// Shared KNN components (distance metrics and geometry cache) for efficient KNN queries
    pub(crate) knn_components: Option<KnnComponents>,
}

#[derive(Clone)]
pub(crate) struct DefaultSpatialIndex {
    inner: Arc<DefaultSpatialIndexInner>,
}

impl DefaultSpatialIndex {
    pub(crate) fn empty(
        spatial_predicate: SpatialPredicate,
        schema: SchemaRef,
        options: SpatialJoinOptions,
        refiner: Arc<dyn IndexQueryResultRefiner>,
        visited_build_side: Option<Mutex<Vec<BooleanBufferBuilder>>>,
        probe_threads_counter: AtomicUsize,
    ) -> Self {
        let rtree = RTreeBuilder::<f32>::new(0).finish::<HilbertSort>();
        let knn_components = matches!(spatial_predicate, SpatialPredicate::KNearestNeighbors(_))
            .then(|| KnnComponents::new(0, &[]).unwrap());
        Self {
            inner: Arc::new(DefaultSpatialIndexInner {
                schema,
                options,
                refiner,
                rtree,
                wraparound: None,
                data_id_to_batch_pos: Vec::new(),
                indexed_batches: Vec::new(),
                geom_idx_vec: Vec::new(),
                visited_build_side,
                probe_threads_counter,
                knn_components,
            }),
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        schema: SchemaRef,
        options: SpatialJoinOptions,
        refiner: Arc<dyn IndexQueryResultRefiner>,
        rtree: RTree<f32>,
        wraparound: Option<Interval>,
        indexed_batches: Vec<EvaluatedBatch>,
        data_id_to_batch_pos: Vec<(i32, i32)>,
        geom_idx_vec: Vec<usize>,
        visited_build_side: Option<Mutex<Vec<BooleanBufferBuilder>>>,
        probe_threads_counter: AtomicUsize,
        knn_components: Option<KnnComponents>,
    ) -> Self {
        Self {
            inner: Arc::new(DefaultSpatialIndexInner {
                schema,
                options,
                refiner,
                rtree,
                wraparound,
                data_id_to_batch_pos,
                indexed_batches,
                geom_idx_vec,
                visited_build_side,
                probe_threads_counter,
                knn_components,
            }),
        }
    }
    /// Create a KNN geometry accessor for accessing geometries with caching
    fn create_knn_accessor(&self) -> Result<SedonaKnnAdapter<'_>> {
        let Some(knn_components) = self.inner.knn_components.as_ref() else {
            return sedona_internal_err!("knn_components is not initialized when running KNN join");
        };
        Ok(SedonaKnnAdapter::new(
            &self.inner.indexed_batches,
            &self.inner.data_id_to_batch_pos,
            knn_components,
        ))
    }

    async fn refine_concurrently(
        &self,
        evaluated_batch: &Arc<EvaluatedBatch>,
        row_idx: usize,
        candidates: &[u32],
        distance: Option<f64>,
        refine_chunk_size: usize,
    ) -> Result<(QueryResultMetrics, Vec<(i32, i32)>)> {
        let mut join_set = JoinSet::new();
        for (i, chunk) in candidates.chunks(refine_chunk_size).enumerate() {
            let cloned_evaluated_batch = Arc::clone(evaluated_batch);
            let chunk = chunk.to_vec();
            let index_owned = self.clone();
            join_set.spawn(async move {
                let Some(probe_wkb) = cloned_evaluated_batch.geom_array.wkb(row_idx) else {
                    return (
                        i,
                        sedona_internal_err!(
                            "Failed to get WKB for row {} in evaluated batch",
                            row_idx
                        ),
                    );
                };
                let mut local_positions: Vec<(i32, i32)> = Vec::with_capacity(chunk.len());
                let res = index_owned.refine(probe_wkb, &chunk, &distance, &mut local_positions);
                (i, res.map(|r| (r, local_positions)))
            });
        }

        // Collect the results in order
        let mut refine_results = Vec::with_capacity(join_set.len());
        refine_results.resize_with(join_set.len(), || None);
        while let Some(res) = join_set.join_next().await {
            let (chunk_idx, refine_res) =
                res.map_err(|e| DataFusionError::External(Box::new(e)))?;
            let (metrics, positions) = refine_res?;
            refine_results[chunk_idx] = Some((metrics, positions));
        }

        let mut total_metrics = QueryResultMetrics {
            count: 0,
            candidate_count: 0,
        };
        let mut all_positions = Vec::with_capacity(candidates.len());
        for res in refine_results {
            let (metrics, positions) = res.expect("All chunks should be processed");
            total_metrics.count += metrics.count;
            total_metrics.candidate_count += metrics.candidate_count;
            all_positions.extend(positions);
        }

        Ok((total_metrics, all_positions))
    }

    fn refine(
        &self,
        probe_wkb: &Wkb,
        candidates: &[u32],
        distance: &Option<f64>,
        build_batch_positions: &mut Vec<(i32, i32)>,
    ) -> Result<QueryResultMetrics> {
        let index_query_results = self.index_query_results(candidates, distance)?;
        self.refine_in_one_call(
            probe_wkb,
            &index_query_results,
            candidates.len(),
            build_batch_positions,
        )
    }

    /// Like [`Self::refine`], for a probe row with many candidates: they are refined in
    /// pieces of [`REFINE_PIECE_SIZE`], yielding between them once the join has worked for
    /// the yield interval. One row can have thousands of candidates, each of which can be
    /// slow to evaluate, and a cancelled query only stops when the join yields. The
    /// refiner prepares the probe once for all the pieces, because preparing a probe can
    /// cost as much as refining its candidates. Refiners that cannot refine in pieces
    /// refine the row in one call.
    async fn refine_in_pieces(
        &self,
        probe_wkb: &Wkb<'_>,
        candidates: &[u32],
        distance: &Option<f64>,
        build_batch_positions: &mut Vec<(i32, i32)>,
        yield_timer: &mut YieldTimer,
    ) -> Result<QueryResultMetrics> {
        let candidate_count = candidates.len();
        let index_query_results = self.index_query_results(candidates, distance)?;
        let prepared_probe = if index_query_results.len() > REFINE_PIECE_SIZE {
            self.inner
                .refiner
                .prepare_probe(probe_wkb, index_query_results.len())?
        } else {
            None
        };
        let Some(mut prepared_probe) = prepared_probe else {
            return self.refine_in_one_call(
                probe_wkb,
                &index_query_results,
                candidate_count,
                build_batch_positions,
            );
        };

        // The row's matches are added to the output only once all its pieces are refined,
        // so that the output stays consistent if an error or a cancellation stops it.
        let mut matches = Vec::new();
        for piece in index_query_results.chunks(REFINE_PIECE_SIZE) {
            // Read the clock before every piece: after cheap pieces, `step()` would read it
            // only every few pieces, and the next pieces may be much slower.
            if yield_timer.due() {
                yield_timer.yield_now().await;
            }
            prepared_probe.refine(piece, &mut matches)?;
        }
        let count = matches.len();
        build_batch_positions.extend(matches);
        Ok(QueryResultMetrics {
            count,
            candidate_count,
        })
    }

    /// Refines `index_query_results`, the non-null build geometries of `candidate_count`
    /// candidates, in one call to the refiner.
    // Inlined, like `index_query_results`, so that `refine` costs no more than it did as a
    // single function: probe rows with a few candidates go through it for every row.
    #[inline(always)]
    fn refine_in_one_call(
        &self,
        probe_wkb: &Wkb,
        index_query_results: &[IndexQueryResult],
        candidate_count: usize,
        build_batch_positions: &mut Vec<(i32, i32)>,
    ) -> Result<QueryResultMetrics> {
        if index_query_results.is_empty() {
            return Ok(QueryResultMetrics {
                count: 0,
                candidate_count,
            });
        }

        let results = self.inner.refiner.refine(probe_wkb, index_query_results)?;
        let num_results = results.len();
        build_batch_positions.extend(results);

        Ok(QueryResultMetrics {
            count: num_results,
            candidate_count,
        })
    }

    /// The build geometries of `candidates` to refine a probe against, without the null
    /// ones.
    #[inline(always)]
    fn index_query_results(
        &self,
        candidates: &[u32],
        distance: &Option<f64>,
    ) -> Result<Vec<IndexQueryResult<'_, '_>>> {
        let mut index_query_results = Vec::with_capacity(candidates.len());
        for data_idx in candidates {
            let pos = self.inner.data_id_to_batch_pos[*data_idx as usize];
            let (batch_idx, row_idx) = pos;
            let indexed_batch = &self.inner.indexed_batches[batch_idx as usize];
            let build_wkb = indexed_batch.geom_array.wkb(row_idx as usize);
            let Some(build_wkb) = build_wkb else {
                continue;
            };
            let build_distance = indexed_batch.geom_array.distance_at(row_idx as usize)?;
            debug_assert!(
                build_distance.is_none() || distance.is_none(),
                "Distance should not be present on both build and probe sides"
            );
            let distance = build_distance.map(Some).unwrap_or(*distance);
            let geom_idx = self.inner.geom_idx_vec[*data_idx as usize];
            index_query_results.push(IndexQueryResult {
                wkb: build_wkb,
                distance,
                geom_idx,
                position: pos,
            });
        }
        Ok(index_query_results)
    }
}

#[async_trait]
impl SpatialIndex for DefaultSpatialIndex {
    fn schema(&self) -> SchemaRef {
        self.inner.schema.clone()
    }

    fn num_indexed_batches(&self) -> usize {
        self.inner.indexed_batches.len()
    }

    fn get_indexed_batch(&self, batch_idx: usize) -> &RecordBatch {
        &self.inner.indexed_batches[batch_idx].batch
    }

    /// This method implements [`SpatialIndex::query_knn`] by:
    /// 1. R-tree's built-in neighbors() method for efficient KNN search
    /// 2. Distance refinement using actual geometry calculations
    /// 3. Tie-breaker handling when enabled
    fn query_knn(
        &self,
        probe_wkb: &Wkb,
        k: u32,
        use_spheroid: bool,
        include_tie_breakers: bool,
        build_batch_positions: &mut Vec<(i32, i32)>,
        mut distances: Option<&mut Vec<f64>>,
    ) -> Result<QueryResultMetrics> {
        if k == 0 {
            return Ok(QueryResultMetrics {
                count: 0,
                candidate_count: 0,
            });
        }

        // Check if index is empty
        if self.inner.indexed_batches.is_empty() || self.inner.data_id_to_batch_pos.is_empty() {
            return Ok(QueryResultMetrics {
                count: 0,
                candidate_count: 0,
            });
        }

        // Convert probe WKB to geo::Geometry
        let probe_geom = match item_to_geometry(probe_wkb) {
            Ok(geom) => geom,
            Err(_) => {
                // Empty or unsupported geometries (e.g., POINT EMPTY) return empty results
                return Ok(QueryResultMetrics {
                    count: 0,
                    candidate_count: 0,
                });
            }
        };

        // Create geometry accessor for on-demand WKB decoding and caching
        let geometry_accessor = self.create_knn_accessor()?;

        // Spherical item distances are measured between centroids, and an item's centroid lies
        // within its bounding box, so the probe centroid's distance to a node box is a valid
        // lower bound for every item under that node.
        let probe_centroid = if use_spheroid {
            probe_geom.centroid()
        } else {
            None
        };

        // Perform best-first KNN search. When the index has no antimeridian wraparound
        // and contains non-point geometries, each R-tree leaf box encloses the full item
        // and every leaf slot has a distinct item_index, so we can defer exact item
        // distance computation until a leaf box reaches the top of the min-heap and prune
        // pushes against the running k-th exact distance. Point-only indexes keep
        // `neighbors_with_callbacks` because evaluating a leaf bound can cost as much as
        // the point distance itself.
        let initial_results: Vec<(u32, f64)> = if self.inner.wraparound.is_none()
            && !geometry_accessor.is_point_only()
        {
            if !use_spheroid && let Geometry::Point(p) = &probe_geom {
                let p = *p;
                knn_search_rtree(
                    &self.inner.rtree,
                    k as usize,
                    |bbox| {
                        safe_lower_bound(euclidean_point_to_box_distance(p, bbox.map(f64::from)), 1)
                    },
                    |item_index, item_bbox| {
                        geometry_accessor.distance_to_indexed_item(
                            &probe_geom,
                            item_index as usize,
                            item_bbox,
                            false,
                        )
                    },
                )
            } else {
                knn_search_rtree(
                    &self.inner.rtree,
                    k as usize,
                    |bbox| {
                        let bbox_f64 = bbox.map(f64::from);
                        let dist = if use_spheroid {
                            probe_centroid
                                .map(|c| haversine_point_to_box_lower_bound(c, bbox_f64))
                                .unwrap_or(0.0)
                        } else {
                            let rect = Geometry::Rect(Rect::new(
                                coord! { x: bbox_f64[0], y: bbox_f64[1] },
                                coord! { x: bbox_f64[2], y: bbox_f64[3] },
                            ));
                            Euclidean.distance(&probe_geom, &rect)
                        };
                        safe_lower_bound(dist, 64)
                    },
                    |item_index, item_bbox| {
                        geometry_accessor.distance_to_indexed_item(
                            &probe_geom,
                            item_index as usize,
                            item_bbox,
                            use_spheroid,
                        )
                    },
                )
            }
        } else {
            self.inner.rtree.neighbors_with_callbacks(
                NeighborsOptions {
                    k: Some(k as usize),
                    max_distance: None,
                    include_tie_breakers: false,
                },
                |[min_x, min_y, max_x, max_y]| {
                    let bbox = [min_x as f64, min_y as f64, max_x as f64, max_y as f64];
                    if use_spheroid {
                        probe_centroid
                            .map(|c| haversine_point_to_box_lower_bound(c, bbox))
                            .unwrap_or(0.0)
                    } else if let Geometry::Point(p) = &probe_geom {
                        euclidean_point_to_box_distance(*p, bbox)
                    } else {
                        let rect = Geometry::Rect(Rect::new(
                            coord! { x: bbox[0], y: bbox[1] },
                            coord! { x: bbox[2], y: bbox[3] },
                        ));
                        Euclidean.distance(&probe_geom, &rect)
                    }
                },
                |item_index, _item_bbox| {
                    geometry_accessor.distance(&probe_geom, item_index as usize, use_spheroid)
                },
            )
        };

        if initial_results.is_empty() {
            return Ok(QueryResultMetrics {
                count: 0,
                candidate_count: 0,
            });
        }

        let mut final_results: Vec<(u32, f64)> = initial_results;
        let mut candidate_count = final_results.len();

        // Handle tie-breakers if enabled
        if include_tie_breakers && !final_results.is_empty() && k > 0 {
            // Ensure initial results are sorted by distance (wraparound fallback may not be).
            final_results.sort_by(|a, b| a.1.total_cmp(&b.1));

            // Find the k-th distance from the sorted initial results (if we have at least k)
            if final_results.len() >= k as usize {
                let k_idx = (k as usize).min(final_results.len()).saturating_sub(1);
                let max_distance = final_results[k_idx].1;

                // For tie-breakers, create spatial envelope around probe centroid and use rtree.search()

                // Create envelope bounds by expanding the probe bounding box by max_distance
                let Some(rect) = probe_geom.bounding_rect() else {
                    // If bounding rectangle cannot be computed, return empty results
                    return Ok(QueryResultMetrics {
                        count: 0,
                        candidate_count: 0,
                    });
                };

                let min = rect.min();
                let max = rect.max();
                let (min_x, min_y, max_x, max_y) = f64_box_to_f32(min.x, min.y, max.x, max.y);
                let mut distance_f32 = max_distance as f32;
                if (distance_f32 as f64) < max_distance {
                    distance_f32 = distance_f32.next_after(f32::INFINITY);
                }
                let (min_x, min_y, max_x, max_y) = (
                    min_x - distance_f32,
                    min_y - distance_f32,
                    max_x + distance_f32,
                    max_y + distance_f32,
                );

                // Use rtree.search() with envelope bounds
                let expanded_results = self.inner.rtree.search(min_x, min_y, max_x, max_y);

                candidate_count = expanded_results.len();

                // Calculate distances for all results and find ties
                let mut all_distances_with_indices: Vec<(f64, u32)> = Vec::new();

                for &result_idx in &expanded_results {
                    if (result_idx as usize) < self.inner.data_id_to_batch_pos.len()
                        && let Some(distance_f64) = geometry_accessor.distance(
                            &probe_geom,
                            result_idx as usize,
                            use_spheroid,
                        )
                    {
                        all_distances_with_indices.push((distance_f64, result_idx));
                    }
                }

                // Sort by distance
                all_distances_with_indices
                    .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

                // Include all results up to and including those with the same distance as the k-th result.
                // Compare against the k-th distance from this pass rather than the pass-1 cutoff so
                // small distance rounding differences cannot drop ties at large distances.
                let tie_distance = all_distances_with_indices
                    .get(k_idx)
                    .map_or(max_distance, |&(d, _)| d);
                let mut tie_breaker_results: Vec<(u32, f64)> = Vec::new();

                for (i, &(distance, result_idx)) in all_distances_with_indices.iter().enumerate() {
                    if i < k as usize {
                        // Include the first k results
                        tie_breaker_results.push((result_idx, distance));
                    } else if (distance - tie_distance).abs() <= DISTANCE_TOLERANCE {
                        // Include tie-breakers (same distance as k-th result)
                        tie_breaker_results.push((result_idx, distance));
                    } else {
                        // No more ties, stop
                        break;
                    }
                }

                final_results = tie_breaker_results;
            }
        } else {
            // When tie-breakers are disabled, limit results to exactly k
            if final_results.len() > k as usize {
                final_results.truncate(k as usize);
            }
        }

        // Convert results to build_batch_positions using existing data_id_to_batch_pos mapping
        for &(result_idx, _) in &final_results {
            if (result_idx as usize) < self.inner.data_id_to_batch_pos.len() {
                build_batch_positions.push(self.inner.data_id_to_batch_pos[result_idx as usize]);

                if let Some(dists) = distances.as_mut() {
                    // Recompute with the same formula as the tie-breaker pass so the merger's
                    // exact tie comparisons see one distance definition on every path.
                    let dist = geometry_accessor
                        .distance(&probe_geom, result_idx as usize, use_spheroid)
                        .unwrap_or(f64::NAN);
                    dists.push(dist);
                }
            }
        }

        Ok(QueryResultMetrics {
            count: final_results.len(),
            candidate_count,
        })
    }

    /// This method implements [`SpatialIndex::query_batch`] by iterating over the probe geometries in the given range of the evaluated batch.
    /// For each probe geometry, it performs the two-phase spatial join query:
    /// 1. **Filter phase**: Uses the R-tree index with the probe geometry's bounding rectangle
    ///    to quickly identify candidate geometries.
    /// 2. **Refinement phase**: Evaluates the exact spatial predicate on candidates to determine
    ///    actual matches.
    ///
    async fn query_batch(
        &self,
        evaluated_batch: &Arc<EvaluatedBatch>,
        range: Range<usize>,
        max_result_size: usize,
        build_batch_positions: &mut Vec<(i32, i32)>,
        probe_indices: &mut Vec<u32>,
    ) -> Result<(QueryResultMetrics, usize)> {
        if range.is_empty() {
            return Ok((
                QueryResultMetrics {
                    count: 0,
                    candidate_count: 0,
                },
                range.start,
            ));
        }

        let rects = evaluated_batch.geom_array.rects();
        let dist = evaluated_batch.geom_array.distance();
        let mut total_candidates_count = 0;
        let mut total_count = 0;
        let mut current_row_idx = range.start;
        let mut yield_timer = YieldTimer::new(yield_interval(&self.inner.options));
        for row_idx in range {
            current_row_idx = row_idx;
            let probe_rect = &rects[row_idx];
            if probe_rect.is_empty() {
                continue;
            }

            // Probing can take a long time with no output to pause at: a slow predicate
            // that rarely matches, or index searches that cross many nodes and find
            // nothing. Yield regularly so that a cancelled query stops.
            if yield_timer.step() {
                yield_timer.yield_now().await;
            }

            let mut candidates = if let Some(wraparound) = &self.inner.wraparound {
                let (left, right) = probe_rect.split(wraparound);
                if left.is_empty() {
                    return sedona_internal_err!("Probe rectangle split produced empty left split");
                }

                let (x, y) = left.into_inner();
                let mut candidates = self.inner.rtree.search(x.0, y.0, x.1, y.1);
                if !right.is_empty() {
                    let (x, y) = right.into_inner();
                    candidates.extend(self.inner.rtree.search(x.0, y.0, x.1, y.1));
                }

                candidates
            } else {
                let (x, y) = probe_rect.clone().into_inner();
                self.inner.rtree.search(x.0, y.0, x.1, y.1)
            };

            if candidates.is_empty() {
                continue;
            }

            // Deduplicate the data_idx themselves. This can happen if the same build rectangle
            // intersects both the left and right probe rectangles.
            if probe_rect.is_wraparound() {
                candidates.sort_unstable();
                candidates.dedup();
            }

            // Deduplicate candidates arising from distinct data_idx in candidates that resolve
            // to the same build batch positions due to multiple rectangles for the same item
            // in the tree.
            if self.inner.wraparound.is_some() {
                let mut indexed_candidates: Vec<_> = candidates
                    .iter()
                    .map(|&data_idx| (self.inner.data_id_to_batch_pos[data_idx as usize], data_idx))
                    .collect();
                indexed_candidates.sort_unstable_by_key(|(pos, _)| *pos);
                indexed_candidates.dedup_by_key(|(pos, _)| *pos);
                candidates = indexed_candidates
                    .into_iter()
                    .map(|(_, data_idx)| data_idx)
                    .collect();
            }

            let Some(probe_wkb) = evaluated_batch.geom_array.wkb(row_idx) else {
                return sedona_internal_err!(
                    "Failed to get WKB for row {} in evaluated batch",
                    row_idx
                );
            };

            let distance = match dist {
                Some(dist_array) => distance_value_at(dist_array, row_idx)?,
                None => None,
            };

            // Refine the candidates retrieved from the r-tree index by evaluating the actual spatial predicate
            let refine_chunk_size = self.inner.options.parallel_refinement_chunk_size;
            if refine_chunk_size == 0 || candidates.len() < refine_chunk_size * 2 {
                // For small candidate sets, refine on this task, in pieces if there are many
                let metrics = if candidates.len() > REFINE_PIECE_SIZE {
                    self.refine_in_pieces(
                        probe_wkb,
                        &candidates,
                        &distance,
                        build_batch_positions,
                        &mut yield_timer,
                    )
                    .await?
                } else {
                    self.refine(probe_wkb, &candidates, &distance, build_batch_positions)?
                };
                probe_indices.extend(std::iter::repeat_n(row_idx as u32, metrics.count));
                total_count += metrics.count;
                total_candidates_count += metrics.candidate_count;
            } else {
                // For large candidate sets, spawn several tasks to parallelize refinement
                let (metrics, positions) = self
                    .refine_concurrently(
                        evaluated_batch,
                        row_idx,
                        &candidates,
                        distance,
                        refine_chunk_size,
                    )
                    .await?;
                build_batch_positions.extend(positions);
                probe_indices.extend(std::iter::repeat_n(row_idx as u32, metrics.count));
                total_count += metrics.count;
                total_candidates_count += metrics.candidate_count;
            }

            if total_count >= max_result_size {
                break;
            }
        }

        let end_idx = current_row_idx + 1;
        Ok((
            QueryResultMetrics {
                count: total_count,
                candidate_count: total_candidates_count,
            },
            end_idx,
        ))
    }

    fn need_more_probe_stats(&self) -> bool {
        self.inner.refiner.need_more_probe_stats()
    }

    fn merge_probe_stats(&self, stats: GeoStatistics) {
        self.inner.refiner.merge_probe_stats(stats);
    }

    fn visited_build_side(&self) -> Option<&Mutex<Vec<BooleanBufferBuilder>>> {
        self.inner.visited_build_side.as_ref()
    }

    fn report_probe_completed(&self) -> bool {
        self.inner
            .probe_threads_counter
            .fetch_sub(1, Ordering::Relaxed)
            == 1
    }

    fn get_refiner_mem_usage(&self) -> usize {
        self.inner.refiner.mem_usage()
    }

    fn get_actual_execution_mode(&self) -> ExecutionMode {
        self.inner.refiner.actual_execution_mode()
    }
}

const KNN_KIND_NODE: u64 = 0;
const KNN_KIND_LEAF_BBOX: u64 = 1;
const KNN_KIND_EXACT_ITEM: u64 = 2;

#[derive(Clone, Copy)]
struct KnnHeapEntry {
    dist: f64,
    tagged_id: u64,
}

impl KnnHeapEntry {
    #[inline(always)]
    fn node(node_pos: usize, dist: f64) -> Self {
        Self {
            dist,
            tagged_id: ((node_pos as u64) << 2) | KNN_KIND_NODE,
        }
    }

    #[inline(always)]
    fn leaf_bbox(slot: usize, dist: f64) -> Self {
        Self {
            dist,
            tagged_id: ((slot as u64) << 2) | KNN_KIND_LEAF_BBOX,
        }
    }

    #[inline(always)]
    fn exact_item(item_index: u32, dist: f64) -> Self {
        Self {
            dist,
            tagged_id: ((item_index as u64) << 2) | KNN_KIND_EXACT_ITEM,
        }
    }

    #[inline(always)]
    fn kind(self) -> u64 {
        self.tagged_id & 3
    }

    #[inline(always)]
    fn payload(self) -> usize {
        (self.tagged_id >> 2) as usize
    }
}

impl PartialEq for KnnHeapEntry {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.tagged_id == other.tagged_id
    }
}

impl Eq for KnnHeapEntry {}

impl PartialOrd for KnnHeapEntry {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for KnnHeapEntry {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Min-heap by distance; on equal distance pop exact items before leaf boxes before nodes.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| self.kind().cmp(&other.kind()))
            .then_with(|| other.payload().cmp(&self.payload()))
    }
}

#[derive(Clone, Copy)]
struct MaxF64(f64);

impl PartialEq for MaxF64 {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for MaxF64 {}

impl PartialOrd for MaxF64 {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for MaxF64 {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.0.total_cmp(&other.0)
    }
}

struct KnnScratch {
    queue: BinaryHeap<KnnHeapEntry>,
    top_k: BinaryHeap<MaxF64>,
}

impl KnnScratch {
    fn new() -> Self {
        Self {
            queue: BinaryHeap::with_capacity(64),
            top_k: BinaryHeap::with_capacity(16),
        }
    }
}

thread_local! {
    static KNN_SCRATCH: RefCell<KnnScratch> = RefCell::new(KnnScratch::new());
}

/// Nudge a positive finite lower-bound distance down by `ulps` so floating-point
/// rounding (such as `sqrt` vs `hypot` or Haversine trigonometry) cannot push a
/// bounding-box lower bound strictly above an item's true distance.
#[inline(always)]
fn safe_lower_bound(d: f64, ulps: u64) -> f64 {
    if d > 0.0 && d.is_finite() {
        let bits = d.to_bits();
        if bits <= ulps {
            0.0
        } else {
            f64::from_bits(bits - ulps)
        }
    } else if d.is_nan() {
        0.0
    } else {
        d
    }
}

#[inline(always)]
fn upper_bound(value: usize, arr: &[usize]) -> usize {
    let mut i = 0;
    let mut j = arr.len() - 1;
    while i < j {
        let m = (i + j) >> 1;
        if arr[m] > value {
            j = m;
        } else {
            i = m + 1;
        }
    }
    arr[i]
}

/// Best-first KNN search over `rtree` with lazy leaf-item refinement and running
/// k-th exact-distance pruning.
///
/// Requires `bbox_distance(bbox)` to be a valid lower bound on `item_distance(item, bbox)`
/// for every item enclosed by `bbox`, and each leaf slot in `rtree` to refer to a distinct
/// item (which holds when `wraparound` is `None`).
fn knn_search_rtree<B, I>(
    rtree: &RTree<f32>,
    k: usize,
    mut bbox_distance: B,
    mut item_distance: I,
) -> Vec<(u32, f64)>
where
    B: FnMut([f32; 4]) -> f64,
    I: FnMut(u32, [f32; 4]) -> Option<f64>,
{
    let boxes = rtree.boxes();
    let level_bounds = rtree.level_bounds();
    if boxes.is_empty() || level_bounds.is_empty() || k == 0 {
        return Vec::new();
    }
    let Some(root_index) = boxes.len().checked_sub(4) else {
        return Vec::new();
    };

    let indices = rtree.indices();
    let node_size_boxes = rtree.node_size() as usize * 4;
    let num_items_boxes = rtree.num_items() as usize * 4;

    KNN_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let KnnScratch { queue, top_k } = &mut *scratch;
        queue.clear();
        top_k.clear();

        // k can be much larger than the tree; cap the reservation to the item count.
        let mut results: Vec<(u32, f64)> = Vec::with_capacity(k.min(rtree.num_items() as usize));
        let mut cutoff = f64::INFINITY;

        queue.push(KnnHeapEntry::node(root_index, 0.0));

        while let Some(entry) = queue.pop() {
            if entry.dist > cutoff {
                break;
            }

            match entry.kind() {
                KNN_KIND_EXACT_ITEM => {
                    results.push((entry.payload() as u32, entry.dist));
                    if results.len() == k {
                        break;
                    }
                }
                KNN_KIND_LEAF_BBOX => {
                    let slot = entry.payload();
                    let pos = slot << 2;
                    let item_index = indices.get(slot) as u32;
                    let bbox = [boxes[pos], boxes[pos + 1], boxes[pos + 2], boxes[pos + 3]];
                    let Some(exact_dist) = item_distance(item_index, bbox) else {
                        continue;
                    };
                    if exact_dist.is_nan() || exact_dist > cutoff {
                        continue;
                    }
                    queue.push(KnnHeapEntry::exact_item(item_index, exact_dist));
                    if top_k.len() < k {
                        top_k.push(MaxF64(exact_dist));
                        if top_k.len() == k
                            && let Some(top) = top_k.peek()
                        {
                            cutoff = top.0;
                        }
                    } else if exact_dist < cutoff {
                        top_k.pop();
                        top_k.push(MaxF64(exact_dist));
                        if let Some(top) = top_k.peek() {
                            cutoff = top.0;
                        }
                    }
                }
                _ => {
                    let node_index = entry.payload();
                    let end =
                        (node_index + node_size_boxes).min(upper_bound(node_index, level_bounds));
                    if node_index >= num_items_boxes {
                        for pos in (node_index..end).step_by(4) {
                            let bbox = [boxes[pos], boxes[pos + 1], boxes[pos + 2], boxes[pos + 3]];
                            let dist = bbox_distance(bbox);
                            if dist <= cutoff {
                                queue.push(KnnHeapEntry::node(indices.get(pos >> 2), dist));
                            }
                        }
                    } else {
                        for pos in (node_index..end).step_by(4) {
                            let bbox = [boxes[pos], boxes[pos + 1], boxes[pos + 2], boxes[pos + 3]];
                            let dist = bbox_distance(bbox);
                            if dist <= cutoff {
                                queue.push(KnnHeapEntry::leaf_bbox(pos >> 2, dist));
                            }
                        }
                    }
                }
            }
        }

        // Prevent a single unusually large query from pinning large buffers in TLS.
        if queue.capacity() > 4096 {
            queue.clear();
            queue.shrink_to(256);
        }
        if top_k.capacity() > 1024 {
            top_k.clear();
            top_k.shrink_to(64);
        }

        results
    })
}

#[cfg(test)]
mod tests {
    use crate::{
        operand_evaluator::EvaluatedGeometryArray,
        refine::{
            DefaultIndexQueryResultRefinerFactory, IndexQueryResultRefinerFactory, PreparedProbe,
        },
        spatial_predicate::{KNNPredicate, RelationPredicate, SpatialRelationType},
    };
    use std::pin::Pin;
    use std::task::{Context, Poll};

    use super::*;
    use crate::evaluated_batch::evaluated_batch_stream::{
        EvaluatedBatchStream, SendableEvaluatedBatchStream,
    };
    use crate::index::DefaultSpatialIndexBuilder;
    use crate::index::spatial_index::SpatialIndexRef;
    use crate::index::spatial_index_builder::{SpatialIndexBuilder, SpatialJoinBuildMetrics};
    use arrow_array::RecordBatch;
    use arrow_schema::{DataType, Field};
    use datafusion_common::JoinSide;
    use datafusion_expr::JoinType;
    use datafusion_physical_expr::expressions::Column;
    use futures::Stream;
    use geo::Haversine;
    use geo_traits::Dimensions;
    use rstest::rstest;
    use sedona_common::option::{
        ExecutionMode, SpatialJoinDebugOptions, SpatialJoinOptions, SpatialLibrary,
    };
    use sedona_geometry::wkb_factory::write_wkb_empty_point;
    use sedona_schema::datatypes::WKB_GEOMETRY;
    use sedona_testing::create::create_array;

    pub struct SingleBatchStream {
        // We use an Option so we can `take()` it on the first poll,
        // leaving `None` for subsequent polls to signal the end of the stream.
        batch: Option<EvaluatedBatch>,
        schema: SchemaRef,
    }

    impl SingleBatchStream {
        pub fn new(batch: EvaluatedBatch, schema: SchemaRef) -> Self {
            Self {
                batch: Some(batch),
                schema,
            }
        }
    }

    impl Stream for SingleBatchStream {
        type Item = Result<EvaluatedBatch>; // Or Result<EvaluatedBatch, DataFusionError>

        fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            // `take()` removes the value from the Option, leaving `None` in its place.
            // If there is a batch, it maps it to `Some(Ok(batch))`.
            // If it's already empty, it returns `None`.
            Poll::Ready(self.batch.take().map(Ok))
        }
    }

    impl EvaluatedBatchStream for SingleBatchStream {
        fn is_external(&self) -> bool {
            false
        }

        fn schema(&self) -> SchemaRef {
            self.schema.clone()
        }
    }

    async fn build_index(
        mut builder: DefaultSpatialIndexBuilder,
        indexed_batch: EvaluatedBatch,
        schema: SchemaRef,
    ) -> SpatialIndexRef {
        let single_batch_stream = SingleBatchStream::new(indexed_batch, schema);
        let sendable_stream: SendableEvaluatedBatchStream = Box::pin(single_batch_stream);
        let stats = GeoStatistics::empty();
        builder.add_stream(sendable_stream, stats).await.unwrap();
        builder.finish().unwrap()
    }

    #[test]
    fn test_spatial_index_builder_empty() {
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();
        let schema = Arc::new(arrow_schema::Schema::empty());
        let spatial_predicate = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            SpatialRelationType::Intersects,
        ));

        for (join_type, needs_visited_build_side) in
            [(JoinType::Inner, false), (JoinType::Left, true)]
        {
            let mut builder = DefaultSpatialIndexBuilder::new(
                schema.clone(),
                spatial_predicate.clone(),
                options.clone(),
                join_type,
                4,
                metrics.clone(),
            )
            .unwrap();

            // Test finishing with empty data
            let index = builder.finish().unwrap();
            assert_eq!(index.schema(), schema);
            assert_eq!(index.num_indexed_batches(), 0);
            assert_eq!(
                index.visited_build_side().is_some(),
                needs_visited_build_side
            );
            if let Some(visited_build_side) = index.visited_build_side() {
                assert!(visited_build_side.lock().is_empty());
            }
        }
    }

    #[tokio::test]
    async fn test_spatial_index_builder_add_batch() {
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();

        let spatial_predicate = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            SpatialRelationType::Intersects,
        ));

        // Create a simple test geometry batch
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            4,
            metrics,
        )
        .unwrap();

        let batch = RecordBatch::new_empty(schema.clone());
        let geom_batch = create_array(
            &[
                Some("POINT (0.25 0.25)"),
                Some("POINT (10 10)"),
                None,
                Some("POINT (0.25 0.25)"),
            ],
            &WKB_GEOMETRY,
        );

        let indexed_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        assert_eq!(index.schema(), schema);
        assert_eq!(index.num_indexed_batches(), 1);
    }

    #[tokio::test]
    async fn test_knn_query_execution_with_sample_data() {
        // Create a spatial index with sample geometry data
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();

        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            false,
            JoinSide::Left,
        ));

        // Create sample geometry data - points at known locations
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            4,
            metrics,
        )
        .unwrap();

        let batch = RecordBatch::new_empty(schema.clone());

        // Create geometries at different distances from the query point (0, 0)
        let geom_batch = create_array(
            &[
                Some("POINT (1 0)"), // Distance: 1.0
                Some("POINT (0 2)"), // Distance: 2.0
                Some("POINT (3 0)"), // Distance: 3.0
                Some("POINT (0 4)"), // Distance: 4.0
                Some("POINT (5 0)"), // Distance: 5.0
                Some("POINT (2 2)"), // Distance: ~2.83
                Some("POINT (1 1)"), // Distance: ~1.41
            ],
            &WKB_GEOMETRY,
        );

        let indexed_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        // Create a query geometry at origin (0, 0)
        let query_geom = create_array(&[Some("POINT (0 0)")], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = &query_array.wkbs()[0].as_ref().unwrap();

        // Test KNN query with k=3
        let mut build_positions = Vec::new();
        let mut distances = Vec::new();
        let result = index
            .query_knn(
                query_wkb,
                3,     // k=3
                false, // use_spheroid=false
                false, // include_tie_breakers=false
                &mut build_positions,
                Some(&mut distances),
            )
            .unwrap();

        // Verify we got 3 results
        assert_eq!(build_positions.len(), 3);
        assert_eq!(result.count, 3);
        assert!(result.candidate_count >= 3);
        assert_eq!(distances.len(), build_positions.len());
        assert!(distances.iter().all(|dist| dist.is_finite()));

        // Create a mapping of positions to verify correct ordering
        // We expect the 3 closest points: (1,0), (1,1), (0,2)
        let expected_closest_indices = vec![0, 6, 1]; // Based on our sample data ordering
        let mut found_indices = Vec::new();

        for (_batch_idx, row_idx) in &build_positions {
            found_indices.push(*row_idx as usize);
        }

        // Sort to compare sets (order might vary due to implementation)
        found_indices.sort();
        let mut expected_sorted = expected_closest_indices;
        expected_sorted.sort();

        assert_eq!(found_indices, expected_sorted);
    }

    #[tokio::test]
    async fn test_knn_query_execution_with_different_k_values() {
        // Create spatial index with more data points
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();

        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            false,
            JoinSide::Left,
        ));

        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            4,
            metrics,
        )
        .unwrap();

        let batch = RecordBatch::new_empty(schema.clone());

        // Create 10 points at regular intervals
        let geom_batch = create_array(
            &[
                Some("POINT (1 0)"),  // 0: Distance 1
                Some("POINT (2 0)"),  // 1: Distance 2
                Some("POINT (3 0)"),  // 2: Distance 3
                Some("POINT (4 0)"),  // 3: Distance 4
                Some("POINT (5 0)"),  // 4: Distance 5
                Some("POINT (6 0)"),  // 5: Distance 6
                Some("POINT (7 0)"),  // 6: Distance 7
                Some("POINT (8 0)"),  // 7: Distance 8
                Some("POINT (9 0)"),  // 8: Distance 9
                Some("POINT (10 0)"), // 9: Distance 10
            ],
            &WKB_GEOMETRY,
        );

        let indexed_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        // Query point at origin
        let query_geom = create_array(&[Some("POINT (0 0)")], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = &query_array.wkbs()[0].as_ref().unwrap();

        // Test different k values
        for k in [1, 3, 5, 7, 10] {
            let mut build_positions = Vec::new();
            let mut distances = Vec::new();
            let result = index
                .query_knn(
                    query_wkb,
                    k,
                    false,
                    false,
                    &mut build_positions,
                    Some(&mut distances),
                )
                .unwrap();

            // Verify we got exactly k results (or all available if k > total)
            let expected_results = std::cmp::min(k as usize, 10);
            assert_eq!(build_positions.len(), expected_results);
            assert_eq!(result.count, expected_results);
            assert_eq!(distances.len(), expected_results);
            assert!(distances.iter().all(|dist| dist.is_finite()));

            // Verify the results are the k closest points
            let mut row_indices: Vec<usize> = build_positions
                .iter()
                .map(|(_, row_idx)| *row_idx as usize)
                .collect();
            row_indices.sort();

            let expected_indices: Vec<usize> = (0..expected_results).collect();
            assert_eq!(row_indices, expected_indices);
        }
    }

    #[tokio::test]
    async fn test_knn_query_execution_with_spheroid_distance() {
        // Create spatial index
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();

        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            true,
            JoinSide::Left,
        ));

        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            4,
            metrics,
        )
        .unwrap();

        let batch = RecordBatch::new_empty(schema.clone());

        // Create points with geographic coordinates (longitude, latitude)
        let geom_batch = create_array(
            &[
                Some("POINT (-74.0 40.7)"), // NYC area
                Some("POINT (-73.9 40.7)"), // Slightly east
                Some("POINT (-74.1 40.7)"), // Slightly west
                Some("POINT (-74.0 40.8)"), // Slightly north
                Some("POINT (-74.0 40.6)"), // Slightly south
            ],
            &WKB_GEOMETRY,
        );

        let indexed_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        // Query point at NYC
        let query_geom = create_array(&[Some("POINT (-74.0 40.7)")], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = &query_array.wkbs()[0].as_ref().unwrap();

        // Test with planar distance (spheroid distance is not supported)
        let mut build_positions = Vec::new();
        let result = index
            .query_knn(
                query_wkb,
                3,     // k=3
                false, // use_spheroid=false (only supported option)
                false,
                &mut build_positions,
                None,
            )
            .unwrap();

        // Should find results with planar distance calculation
        assert!(!build_positions.is_empty()); // At least the exact match
        assert!(result.count >= 1);
        assert!(result.candidate_count >= 1);

        // Test that spheroid distance now works with Haversine metric
        let mut build_positions_spheroid = Vec::new();
        let mut spheroid_distances = Vec::new();
        let result_spheroid = index.query_knn(
            query_wkb,
            3,    // k=3
            true, // use_spheroid=true (now supported with Haversine)
            false,
            &mut build_positions_spheroid,
            Some(&mut spheroid_distances),
        );

        // Should succeed and return results
        assert!(result_spheroid.is_ok());
        let result_spheroid = result_spheroid.unwrap();
        assert!(!build_positions_spheroid.is_empty());
        assert!(result_spheroid.count >= 1);
        assert!(result_spheroid.candidate_count >= 1);
        assert_eq!(spheroid_distances.len(), build_positions_spheroid.len());
        assert!(spheroid_distances.iter().all(|dist| dist.is_finite()));
    }

    /// Point probes inside a polygon, inside its box but outside it (in a notch or a
    /// hole), and outside every box get the nearest polygons by their true distances
    #[tokio::test]
    async fn test_knn_query_point_probes_around_polygons() {
        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            2,
            false,
            JoinSide::Left,
        ));
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));
        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            SpatialJoinOptions::default(),
            JoinType::Inner,
            4,
            SpatialJoinBuildMetrics::default(),
        )
        .unwrap();

        let build_wkts = [
            // A U whose notch is inside its box
            "POLYGON ((0 0, 3 0, 3 3, 2 3, 2 1, 1 1, 1 3, 0 3, 0 0))",
            // A square with a hole
            "POLYGON ((10 0, 14 0, 14 4, 10 4, 10 0), (11 1, 13 1, 13 3, 11 3, 11 1))",
            "MULTIPOLYGON (((4 1, 4.5 1, 4.5 1.5, 4 1.5, 4 1)), ((6 6, 7 6, 7 7, 6 7, 6 6)))",
            "POINT (20 20)",
            // A point nearer to (150 150) than the boundary of the square around both
            "POLYGON ((100 100, 200 100, 200 200, 100 200, 100 100))",
            "POINT (150 160)",
        ];
        let build_refs: Vec<Option<&str>> = build_wkts.iter().map(|s| Some(*s)).collect();
        let build_geoms: Vec<Geometry<f64>> = build_wkts
            .iter()
            .map(|s| wkt::TryFromWkt::try_from_wkt_str(s).unwrap())
            .collect();
        let indexed_batch = EvaluatedBatch {
            batch: RecordBatch::new_empty(schema.clone()),
            geom_array: EvaluatedGeometryArray::try_new(
                create_array(&build_refs, &WKB_GEOMETRY),
                &WKB_GEOMETRY,
            )
            .unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        let probe_wkts = [
            "POINT (0.5 0.5)",
            "POINT (1.5 2.5)",
            "POINT (12 2)",
            "POINT (12 0.5)",
            "POINT (5 1.5)",
            "POINT (-3 -4)",
            "POINT (150 150)",
        ];
        for (probe_wkt, k) in probe_wkts.iter().flat_map(|wkt| [(*wkt, 1), (*wkt, 2)]) {
            let probe_geom: Geometry<f64> = wkt::TryFromWkt::try_from_wkt_str(probe_wkt).unwrap();
            let mut expected: Vec<(f64, i32)> = build_geoms
                .iter()
                .enumerate()
                .map(|(i, g)| (Euclidean.distance(&probe_geom, g), i as i32))
                .collect();
            expected.sort_by(|a, b| a.0.total_cmp(&b.0));
            expected.truncate(k);

            let probe_array = EvaluatedGeometryArray::try_new(
                create_array(&[Some(probe_wkt)], &WKB_GEOMETRY),
                &WKB_GEOMETRY,
            )
            .unwrap();
            let probe_wkb = probe_array.wkbs()[0].as_ref().unwrap();
            let mut build_positions = Vec::new();
            let mut distances = Vec::new();
            index
                .query_knn(
                    probe_wkb,
                    k as u32,
                    false,
                    false,
                    &mut build_positions,
                    Some(&mut distances),
                )
                .unwrap();
            let mut actual: Vec<(f64, i32)> = distances
                .into_iter()
                .zip(build_positions.iter().map(|(_, row)| *row))
                .collect();
            actual.sort_by(|a, b| a.0.total_cmp(&b.0));
            assert_eq!(actual, expected, "probe {probe_wkt}, k {k}");
        }
    }

    fn make_star_polygon(
        rng: &mut fastrand::Rng,
        cx: f64,
        cy: f64,
        n: usize,
        r: f64,
    ) -> Geometry<f64> {
        let mut coords: Vec<geo::Coord<f64>> = (0..n)
            .map(|i| {
                let angle = std::f64::consts::TAU * (i as f64 + rng.f64() * 0.4) / n as f64;
                let rad = r * (0.5 + 0.5 * rng.f64());
                coord! { x: cx + rad * angle.cos(), y: cy + rad * angle.sin() }
            })
            .collect();
        coords.push(coords[0]);
        Geometry::Polygon(geo::Polygon::new(geo::LineString::new(coords), vec![]))
    }

    #[test]
    fn test_knn_search_rtree_lazy_refinement_and_parity() {
        use crate::index::knn_adapter::{euclidean_distance_outside_bbox, is_outside_box};

        let mut rng = fastrand::Rng::with_seed(42);
        let n_items = 1_000usize;
        let geoms: Vec<Geometry<f64>> = (0..n_items)
            .map(|_| {
                let cx = rng.f64() * 1000.0;
                let cy = rng.f64() * 1000.0;
                let n = rng.usize(6..25);
                let r = 1.0 + rng.f64() * 4.0;
                make_star_polygon(&mut rng, cx, cy, n, r)
            })
            .collect();

        let mut builder = RTreeBuilder::<f32>::new(n_items as u32);
        for g in &geoms {
            let rect = g.bounding_rect().unwrap();
            let (min_x, min_y, max_x, max_y) =
                f64_box_to_f32(rect.min().x, rect.min().y, rect.max().x, rect.max().y);
            builder.add(min_x, min_y, max_x, max_y);
        }
        let rtree = builder.finish::<HilbertSort>();

        let mut eager_item_evals = 0usize;
        let mut lazy_item_evals = 0usize;

        for k in [1usize, 5, 12] {
            for _ in 0..100 {
                let p = geo::Point::new(rng.f64() * 1000.0, rng.f64() * 1000.0);
                let p_geom = Geometry::Point(p);

                let expected = rtree.neighbors_with_callbacks(
                    NeighborsOptions {
                        k: Some(k),
                        max_distance: None,
                        include_tie_breakers: false,
                    },
                    |bbox| euclidean_point_to_box_distance(p, bbox.map(f64::from)),
                    |idx, _bbox| {
                        eager_item_evals += 1;
                        Some(Euclidean.distance(&p_geom, &geoms[idx as usize]))
                    },
                );

                let actual = knn_search_rtree(
                    &rtree,
                    k,
                    |bbox| {
                        safe_lower_bound(euclidean_point_to_box_distance(p, bbox.map(f64::from)), 1)
                    },
                    |idx, bbox| {
                        lazy_item_evals += 1;
                        let item = &geoms[idx as usize];
                        if is_outside_box(p, bbox) {
                            Some(euclidean_distance_outside_bbox(p, item))
                        } else {
                            Some(Euclidean.distance(&p_geom, item))
                        }
                    },
                );

                assert_eq!(actual, expected, "mismatch for probe {p:?}, k={k}");
            }
        }

        // Lazy leaf refinement + running cutoff must evaluate far fewer exact items than eager leaf scans.
        assert!(
            lazy_item_evals * 2 < eager_item_evals,
            "expected >2x fewer exact item evaluations (lazy={lazy_item_evals}, eager={eager_item_evals})"
        );
    }

    #[test]
    fn test_knn_search_rtree_spheroid_and_edge_cases() {
        // 1. Empty R-tree
        let empty = RTreeBuilder::<f32>::new(0).finish::<HilbertSort>();
        assert!(knn_search_rtree(&empty, 5, |_| 0.0, |_, _| Some(0.0)).is_empty());

        // 2. Single-item R-tree, k=0, k > num_items, and None/NaN item distances
        let mut single_builder = RTreeBuilder::<f32>::new(1);
        single_builder.add(0.0, 0.0, 1.0, 1.0);
        let single = single_builder.finish::<HilbertSort>();
        assert!(knn_search_rtree(&single, 0, |_| 0.0, |_, _| Some(1.0)).is_empty());
        assert_eq!(
            knn_search_rtree(&single, 5, |_| 0.0, |idx, _| Some(idx as f64 + 1.5)),
            vec![(0, 1.5)]
        );
        assert_eq!(
            knn_search_rtree(
                &single,
                usize::MAX,
                |_| 0.0,
                |idx, _| { Some(idx as f64 + 1.5) }
            ),
            vec![(0, 1.5)]
        );
        assert!(knn_search_rtree(&single, 1, |_| 0.0, |_, _| None).is_empty());
        assert!(knn_search_rtree(&single, 1, |_| 0.0, |_, _| Some(f64::NAN)).is_empty());

        // 3. Haversine parity including exact f32 coordinates on box boundaries
        let mut rng = fastrand::Rng::with_seed(99);
        let n_items = 200usize;
        let points: Vec<geo::Point<f64>> = (0..n_items)
            .map(|_| {
                let lon = (rng.f64() * 340.0 - 170.0) as f32 as f64;
                let lat = (rng.f64() * 160.0 - 80.0) as f32 as f64;
                geo::Point::new(lon, lat)
            })
            .collect();
        let mut builder = RTreeBuilder::<f32>::new(n_items as u32);
        for pt in &points {
            let (min_x, min_y, max_x, max_y) = f64_box_to_f32(pt.x(), pt.y(), pt.x(), pt.y());
            builder.add(min_x, min_y, max_x, max_y);
        }
        let rtree = builder.finish::<HilbertSort>();

        for _ in 0..50 {
            let probe = geo::Point::new(rng.f64() * 340.0 - 170.0, rng.f64() * 160.0 - 80.0);
            let expected = rtree.neighbors_with_callbacks(
                NeighborsOptions {
                    k: Some(5),
                    max_distance: None,
                    include_tie_breakers: false,
                },
                |bbox| haversine_point_to_box_lower_bound(probe, bbox.map(f64::from)),
                |idx, _| Some(Haversine.distance(probe, points[idx as usize])),
            );
            let actual = knn_search_rtree(
                &rtree,
                5,
                |bbox| {
                    safe_lower_bound(
                        haversine_point_to_box_lower_bound(probe, bbox.map(f64::from)),
                        64,
                    )
                },
                |idx, _| Some(Haversine.distance(probe, points[idx as usize])),
            );
            assert_eq!(actual, expected, "spheroid mismatch for probe {probe:?}");
        }
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn test_knn_query_matches_brute_force(#[values(false, true)] use_spheroid: bool) {
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            use_spheroid,
            JoinSide::Left,
        ));
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));
        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            4,
            SpatialJoinBuildMetrics::default(),
        )
        .unwrap();

        // Global points plus clusters next to the antimeridian and the poles, and some
        // small polygons so that non-point items are covered as well
        let mut rng = fastrand::Rng::with_seed(42);
        let mut build_wkts: Vec<String> = (0..2000)
            .map(|_| {
                format!(
                    "POINT ({} {})",
                    rng.f64() * 360.0 - 180.0,
                    rng.f64() * 180.0 - 90.0
                )
            })
            .collect();
        for _ in 0..100 {
            build_wkts.push(format!(
                "POINT ({} {})",
                -180.0 + rng.f64() * 2.0,
                rng.f64() * 20.0 - 10.0
            ));
            build_wkts.push(format!(
                "POINT ({} {})",
                rng.f64() * 360.0 - 180.0,
                88.0 + rng.f64() * 2.0
            ));
        }
        for _ in 0..200 {
            let (x, y) = (rng.f64() * 350.0 - 175.0, rng.f64() * 170.0 - 85.0);
            build_wkts.push(format!(
                "POLYGON (({x} {y}, {} {y}, {} {}, {x} {}, {x} {y}))",
                x + 1.0,
                x + 1.0,
                y + 1.0,
                y + 1.0
            ));
        }
        let build_refs: Vec<Option<&str>> = build_wkts.iter().map(|s| Some(s.as_str())).collect();
        let build_geoms: Vec<Geometry<f64>> = build_wkts
            .iter()
            .map(|s| wkt::TryFromWkt::try_from_wkt_str(s).unwrap())
            .collect();

        let indexed_batch = EvaluatedBatch {
            batch: RecordBatch::new_empty(schema.clone()),
            geom_array: EvaluatedGeometryArray::try_new(
                create_array(&build_refs, &WKB_GEOMETRY),
                &WKB_GEOMETRY,
            )
            .unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        let probe_wkts = [
            "POINT (0 0)",
            "POINT (179.9 0)",
            "POINT (-179.95 5)",
            "POINT (45 89.9)",
            "POINT (-120 -89.5)",
            "POINT (100 60)",
            "LINESTRING (179 1, 179.5 2)",
            "POLYGON ((10 10, 12 10, 12 12, 10 12, 10 10))",
        ];
        let k = 7;
        for probe_wkt in probe_wkts {
            let probe_geom: Geometry<f64> = wkt::TryFromWkt::try_from_wkt_str(probe_wkt).unwrap();
            let mut expected: Vec<f64> = build_geoms
                .iter()
                .map(|g| {
                    if use_spheroid {
                        Haversine.distance(probe_geom.centroid().unwrap(), g.centroid().unwrap())
                    } else {
                        Euclidean.distance(&probe_geom, g)
                    }
                })
                .collect();
            expected.sort_by(f64::total_cmp);
            expected.truncate(k);

            let probe_array = EvaluatedGeometryArray::try_new(
                create_array(&[Some(probe_wkt)], &WKB_GEOMETRY),
                &WKB_GEOMETRY,
            )
            .unwrap();
            let probe_wkb = probe_array.wkbs()[0].as_ref().unwrap();
            let mut build_positions = Vec::new();
            let mut distances = Vec::new();
            index
                .query_knn(
                    probe_wkb,
                    k as u32,
                    use_spheroid,
                    false,
                    &mut build_positions,
                    Some(&mut distances),
                )
                .unwrap();
            distances.sort_by(f64::total_cmp);

            assert_eq!(distances.len(), k, "probe {probe_wkt}");
            for (actual, expected) in distances.iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() <= 1e-6 * expected.max(1.0),
                    "probe {probe_wkt}: got {distances:?}, expected {expected:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_knn_query_execution_edge_cases() {
        // Create spatial index
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();

        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            false,
            JoinSide::Left,
        ));

        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            4,
            metrics,
        )
        .unwrap();

        let batch = RecordBatch::new_empty(schema.clone());

        // Create sample data with some edge cases
        let geom_batch = create_array(
            &[
                Some("POINT (1 1)"),
                Some("POINT (2 2)"),
                None, // NULL geometry
                Some("POINT (3 3)"),
            ],
            &WKB_GEOMETRY,
        );

        let indexed_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        let query_geom = create_array(&[Some("POINT (0 0)")], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = &query_array.wkbs()[0].as_ref().unwrap();

        // Test k=0 (should return no results)
        let mut build_positions = Vec::new();
        let result = index
            .query_knn(
                query_wkb,
                0, // k=0
                false,
                false,
                &mut build_positions,
                None,
            )
            .unwrap();

        assert_eq!(build_positions.len(), 0);
        assert_eq!(result.count, 0);
        assert_eq!(result.candidate_count, 0);

        // Test k > available geometries
        let mut build_positions = Vec::new();
        let mut distances = Vec::new();
        let result = index
            .query_knn(
                query_wkb,
                10, // k=10, but only 3 valid geometries available
                false,
                false,
                &mut build_positions,
                Some(&mut distances),
            )
            .unwrap();

        // Should return all available valid geometries (excluding NULL)
        assert_eq!(build_positions.len(), 3);
        assert_eq!(result.count, 3);
        assert_eq!(distances.len(), build_positions.len());
        assert!(distances.iter().all(|dist| dist.is_finite()));
    }

    #[test]
    fn test_knn_query_execution_empty_index() {
        // Create empty spatial index
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();
        let schema = Arc::new(arrow_schema::Schema::empty());

        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            false,
            JoinSide::Left,
        ));

        let mut builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            4,
            metrics,
        )
        .unwrap();

        let index = builder.finish().unwrap();

        // Try to query empty index
        let query_geom = create_array(&[Some("POINT (0 0)")], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = &query_array.wkbs()[0].as_ref().unwrap();

        let mut build_positions = Vec::new();
        let mut distances = Vec::new();
        let result = index
            .query_knn(
                query_wkb,
                5,
                false,
                false,
                &mut build_positions,
                Some(&mut distances),
            )
            .unwrap();

        // Should return no results for empty index
        assert_eq!(build_positions.len(), 0);
        assert_eq!(result.count, 0);
        assert_eq!(result.candidate_count, 0);
        assert_eq!(distances.len(), 0);
    }

    #[tokio::test]
    async fn test_knn_query_execution_with_tie_breakers() {
        // Create a spatial index with sample geometry data
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();

        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            false,
            JoinSide::Left,
        ));

        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            1, // probe_threads_count
            metrics,
        )
        .unwrap();

        let batch = RecordBatch::new_empty(schema.clone());

        // Create points where we have more ties at the k-th distance
        // Query point is at (0.0, 0.0)
        // We'll create a scenario with k=2 where there are 3 points at the same distance
        // This ensures the tie-breaker logic has work to do
        let geom_batch = create_array(
            &[
                Some("POINT (1.0 0.0)"),  // Squared distance 1.0
                Some("POINT (0.0 1.0)"),  // Squared distance 1.0 (tie!)
                Some("POINT (-1.0 0.0)"), // Squared distance 1.0 (tie!)
                Some("POINT (0.0 -1.0)"), // Squared distance 1.0 (tie!)
                Some("POINT (2.0 0.0)"),  // Squared distance 4.0
                Some("POINT (0.0 2.0)"),  // Squared distance 4.0
            ],
            &WKB_GEOMETRY,
        );

        let indexed_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        // Query point at the origin (0.0, 0.0)
        let query_geom = create_array(&[Some("POINT (0.0 0.0)")], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = &query_array.wkbs()[0].as_ref().unwrap();

        // Test without tie-breakers: should return exactly k=2 results
        let mut build_positions = Vec::new();
        let result = index
            .query_knn(
                query_wkb,
                2,     // k=2
                false, // use_spheroid
                false, // include_tie_breakers
                &mut build_positions,
                None,
            )
            .unwrap();

        // Should return exactly 2 results (the closest point + 1 of the tied points)
        assert_eq!(result.count, 2);
        assert_eq!(build_positions.len(), 2);

        // Test with tie-breakers: should return k=2 plus all ties
        let mut build_positions_with_ties = Vec::new();
        let mut tie_distances = Vec::new();
        let result_with_ties = index
            .query_knn(
                query_wkb,
                2,     // k=2
                false, // use_spheroid
                true,  // include_tie_breakers
                &mut build_positions_with_ties,
                Some(&mut tie_distances),
            )
            .unwrap();

        // Should return more than 2 results because of ties
        // We have 4 points at squared distance 1.0 (all tied for closest)
        // With k=2 and tie-breakers:
        // - Initial neighbors query returns 2 of the 4 tied points
        // - Tie-breaker logic should find the other 2 tied points
        // - Total should be 4 results (all points at distance 1.0)

        // With 4 points all at the same distance and k=2:
        // - Without tie-breakers: should return exactly 2
        // - With tie-breakers: should return all 4 tied points
        assert_eq!(
            result.count, 2,
            "Without tie-breakers should return exactly k=2"
        );
        assert_eq!(
            result_with_ties.count, 4,
            "With tie-breakers should return all 4 tied points"
        );
        assert_eq!(build_positions_with_ties.len(), 4);
        assert_eq!(tie_distances.len(), build_positions_with_ties.len());
        assert!(tie_distances.iter().all(|dist| dist.is_finite()));
    }

    #[tokio::test]
    async fn test_knn_tie_breakers_large_equidistant_linestring() {
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            1,
            false,
            JoinSide::Left,
        ));
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));
        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            1,
            SpatialJoinBuildMetrics::default(),
        )
        .unwrap();

        let line = "LINESTRING (9999900 10000100,20000000 0,10000000 -10000000)";
        let geom_batch = create_array(&[Some(line), Some(line)], &WKB_GEOMETRY);
        let indexed_batch = EvaluatedBatch {
            batch: RecordBatch::new_empty(schema.clone()),
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema).await;

        let query_geom = create_array(&[Some("POINT (0 0)")], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = query_array.wkbs()[0].as_ref().unwrap();

        let mut positions = Vec::new();
        let mut distances = Vec::new();
        let result = index
            .query_knn(
                query_wkb,
                1,
                false,
                true,
                &mut positions,
                Some(&mut distances),
            )
            .unwrap();

        assert_eq!(result.count, 2);
        assert_eq!(positions.len(), 2);
        assert_eq!(distances.len(), 2);
        assert_eq!(distances[0], distances[1]);
    }

    #[tokio::test]
    async fn test_knn_query_reports_geometry_distance_and_caps_large_k() {
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            2,
            false,
            JoinSide::Left,
        ));
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));
        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            1,
            SpatialJoinBuildMetrics::default(),
        )
        .unwrap();

        let wkt_items = [
            "POLYGON ((10000000 10000000, 10000010 10000000, 10000010 10000010, 10000000 10000010, 10000000 10000000))",
            "LINESTRING (20000000 10000000, 20000000 20000000)",
        ];
        let geom_batch = create_array(&[Some(wkt_items[0]), Some(wkt_items[1])], &WKB_GEOMETRY);
        let indexed_batch = EvaluatedBatch {
            batch: RecordBatch::new_empty(schema.clone()),
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema).await;

        let query_wkt = "POINT (0 0)";
        let query_geom = create_array(&[Some(query_wkt)], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = query_array.wkbs()[0].as_ref().unwrap();

        let mut positions = Vec::new();
        let mut distances = Vec::new();
        let result = index
            .query_knn(
                query_wkb,
                2,
                false,
                false,
                &mut positions,
                Some(&mut distances),
            )
            .unwrap();

        assert_eq!(result.count, 2);
        assert_eq!(positions.len(), 2);
        assert_eq!(distances.len(), 2);

        let probe: Geometry<f64> = wkt::TryFromWkt::try_from_wkt_str(query_wkt).unwrap();
        for (&(_, row_idx), &dist) in positions.iter().zip(&distances) {
            let item: Geometry<f64> =
                wkt::TryFromWkt::try_from_wkt_str(wkt_items[row_idx as usize]).unwrap();
            assert_eq!(dist, Euclidean.distance(&probe, &item));
        }

        let mut huge_positions = Vec::new();
        let huge_result = index
            .query_knn(query_wkb, u32::MAX, false, false, &mut huge_positions, None)
            .unwrap();
        assert_eq!(huge_result.count, 2);
        assert_eq!(huge_positions.len(), 2);
    }

    #[tokio::test]
    async fn test_query_knn_with_geometry_distance() {
        // Create a spatial index with sample geometry data
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();

        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            false,
            JoinSide::Left,
        ));

        // Create sample geometry data - points at known locations
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            4,
            metrics,
        )
        .unwrap();

        let batch = RecordBatch::new_empty(schema.clone());

        // Create geometries at different distances from the query point (0, 0)
        let geom_batch = create_array(
            &[
                Some("POINT (1 0)"), // Distance: 1.0
                Some("POINT (0 2)"), // Distance: 2.0
                Some("POINT (3 0)"), // Distance: 3.0
                Some("POINT (0 4)"), // Distance: 4.0
                Some("POINT (5 0)"), // Distance: 5.0
                Some("POINT (2 2)"), // Distance: ~2.83
                Some("POINT (1 1)"), // Distance: ~1.41
            ],
            &WKB_GEOMETRY,
        );

        let indexed_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        // Create a query geometry at origin (0, 0)
        let query_geom = create_array(&[Some("POINT (0 0)")], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = &query_array.wkbs()[0].as_ref().unwrap();

        // Test the geometry-based query_knn method with k=3
        let mut build_positions = Vec::new();
        let mut distances = Vec::new();
        let result = index
            .query_knn(
                query_wkb,
                3,     // k=3
                false, // use_spheroid=false
                false, // include_tie_breakers=false
                &mut build_positions,
                Some(&mut distances),
            )
            .unwrap();

        // Verify we got results (should be 3 or less)
        assert!(!build_positions.is_empty());
        assert!(build_positions.len() <= 3);
        assert!(result.count > 0);
        assert!(result.count <= 3);
        assert_eq!(distances.len(), build_positions.len());
        assert!(distances.iter().all(|dist| dist.is_finite()));
    }

    #[tokio::test]
    async fn test_query_knn_with_mixed_geometries() {
        // Create a spatial index with complex geometries where geometry-based
        // distance should differ from centroid-based distance
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();

        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            false,
            JoinSide::Left,
        ));

        // Create different geometry types
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            4,
            metrics,
        )
        .unwrap();

        let batch = RecordBatch::new_empty(schema.clone());

        // Mix of points and linestrings
        let geom_batch = create_array(
            &[
                Some("POINT (1 1)"),               // Simple point
                Some("LINESTRING (2 0, 2 4)"),     // Vertical line - closest point should be (2, 1)
                Some("LINESTRING (10 10, 10 20)"), // Far away line
                Some("POINT (5 5)"),               // Far point
            ],
            &WKB_GEOMETRY,
        );

        let indexed_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        // Query point close to the linestring
        let query_geom = create_array(&[Some("POINT (2.1 1.0)")], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = &query_array.wkbs()[0].as_ref().unwrap();

        // Test the geometry-based KNN method with mixed geometry types
        let mut build_positions = Vec::new();

        let result = index
            .query_knn(
                query_wkb,
                2,     // k=2
                false, // use_spheroid=false
                false, // include_tie_breakers=false
                &mut build_positions,
                None,
            )
            .unwrap();

        // Should return results
        assert!(!build_positions.is_empty());

        // Should work with mixed geometry types
        assert!(result.count > 0);
    }

    #[tokio::test]
    async fn test_query_knn_with_tie_breakers_geometry_distance() {
        // Create a spatial index with geometries that have identical distances for tie-breaker testing
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();

        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            false,
            JoinSide::Left,
        ));

        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            4,
            metrics,
        )
        .unwrap();

        let batch = RecordBatch::new_empty(schema.clone());

        // Create points where we have multiple points at the same distance from the query point
        // Query point will be at (0, 0), and we'll have 4 points all at distance sqrt(2) ≈ 1.414
        let geom_batch = create_array(
            &[
                Some("POINT (1.0 1.0)"),   // Distance: sqrt(2)
                Some("POINT (1.0 -1.0)"),  // Distance: sqrt(2) - tied with above
                Some("POINT (-1.0 1.0)"),  // Distance: sqrt(2) - tied with above
                Some("POINT (-1.0 -1.0)"), // Distance: sqrt(2) - tied with above
                Some("POINT (2.0 0.0)"),   // Distance: 2.0 - farther away
                Some("POINT (0.0 2.0)"),   // Distance: 2.0 - farther away
            ],
            &WKB_GEOMETRY,
        );

        let indexed_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        // Query point at the origin (0.0, 0.0)
        let query_geom = create_array(&[Some("POINT (0.0 0.0)")], &WKB_GEOMETRY);
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = &query_array.wkbs()[0].as_ref().unwrap();

        // Test without tie-breakers: should return exactly k=2 results
        let mut build_positions = Vec::new();
        let result = index
            .query_knn(
                query_wkb,
                2,     // k=2
                false, // use_spheroid
                false, // include_tie_breakers=false
                &mut build_positions,
                None,
            )
            .unwrap();

        // Should return exactly 2 results
        assert_eq!(result.count, 2);
        assert_eq!(build_positions.len(), 2);

        // Test with tie-breakers: should return all tied points
        let mut build_positions_with_ties = Vec::new();
        let mut tie_distances = Vec::new();
        let result_with_ties = index
            .query_knn(
                query_wkb,
                2,     // k=2
                false, // use_spheroid
                true,  // include_tie_breakers=true
                &mut build_positions_with_ties,
                Some(&mut tie_distances),
            )
            .unwrap();

        // Should return 4 results because of ties (all 4 points at distance sqrt(2))
        assert!(result_with_ties.count == 4);
        assert_eq!(tie_distances.len(), build_positions_with_ties.len());
        assert!(tie_distances.iter().all(|dist| dist.is_finite()));

        // Query using a box centered at the origin
        let query_geom = create_array(
            &[Some(
                "POLYGON ((-0.5 -0.5, -0.5 0.5, 0.5 0.5, 0.5 -0.5, -0.5 -0.5))",
            )],
            &WKB_GEOMETRY,
        );
        let query_array = EvaluatedGeometryArray::try_new(query_geom, &WKB_GEOMETRY).unwrap();
        let query_wkb = &query_array.wkbs()[0].as_ref().unwrap();

        // This query should return 4 points
        let mut build_positions_with_ties = Vec::new();
        let result_with_ties = index
            .query_knn(
                query_wkb,
                2,     // k=2
                false, // use_spheroid
                true,  // include_tie_breakers=true
                &mut build_positions_with_ties,
                None,
            )
            .unwrap();

        // Should return 4 results because of ties (all 4 points at distance sqrt(2))
        assert!(result_with_ties.count == 4);
    }

    #[tokio::test]
    async fn test_knn_query_with_empty_geometry() {
        // Create a spatial index with sample geometry data like other tests
        let options = SpatialJoinOptions {
            execution_mode: ExecutionMode::PrepareBuild,
            ..Default::default()
        };
        let metrics = SpatialJoinBuildMetrics::default();

        let spatial_predicate = SpatialPredicate::KNearestNeighbors(KNNPredicate::new(
            Arc::new(Column::new("geom", 0)),
            Arc::new(Column::new("geom", 1)),
            5,
            false,
            JoinSide::Left,
        ));

        // Create geometry batch using the same pattern as other tests
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            1, // probe_threads_count
            metrics,
        )
        .unwrap();

        let batch = RecordBatch::new_empty(schema.clone());

        let geom_batch = create_array(
            &[
                Some("POINT (0 0)"),
                Some("POINT (1 1)"),
                Some("POINT (2 2)"),
            ],
            &WKB_GEOMETRY,
        );
        let indexed_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_batch, &WKB_GEOMETRY).unwrap(),
        };
        let index = build_index(builder, indexed_batch, schema.clone()).await;

        // Create an empty point WKB
        let mut empty_point_wkb = Vec::new();
        write_wkb_empty_point(&mut empty_point_wkb, Dimensions::Xy).unwrap();

        // Query with the empty point
        let mut build_positions = Vec::new();
        let mut distances = Vec::new();
        let result = index
            .query_knn(
                &wkb::reader::read_wkb(&empty_point_wkb).unwrap(),
                2,     // k=2
                false, // use_spheroid
                false, // include_tie_breakers
                &mut build_positions,
                Some(&mut distances),
            )
            .unwrap();

        // Should return empty results for empty geometry
        assert_eq!(result.count, 0);
        assert_eq!(result.candidate_count, 0);
        assert!(build_positions.is_empty());
        assert!(distances.is_empty());
    }

    async fn setup_index_for_batch_test(
        build_geoms: &[Option<&str>],
        options: SpatialJoinOptions,
    ) -> SpatialIndexRef {
        setup_index_with_refiner_factory(
            build_geoms,
            options,
            Arc::new(DefaultIndexQueryResultRefinerFactory),
        )
        .await
    }

    async fn setup_index_with_refiner_factory(
        build_geoms: &[Option<&str>],
        options: SpatialJoinOptions,
        refiner_factory: Arc<dyn IndexQueryResultRefinerFactory>,
    ) -> SpatialIndexRef {
        let metrics = SpatialJoinBuildMetrics::default();
        let spatial_predicate = SpatialPredicate::Relation(RelationPredicate::new(
            Arc::new(Column::new("left", 0)),
            Arc::new(Column::new("right", 0)),
            SpatialRelationType::Intersects,
        ));
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "geom",
            DataType::Binary,
            true,
        )]));

        let builder = DefaultSpatialIndexBuilder::new(
            schema.clone(),
            spatial_predicate,
            options,
            JoinType::Inner,
            1,
            metrics,
        )
        .unwrap()
        .with_refiner_factory(refiner_factory);

        let geom_array = create_array(build_geoms, &WKB_GEOMETRY);
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![Field::new(
                "geom",
                DataType::Binary,
                true,
            )])),
            vec![Arc::new(geom_array.clone())],
        )
        .unwrap();
        let evaluated_batch = EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_array, &WKB_GEOMETRY).unwrap(),
        };

        build_index(builder, evaluated_batch, schema).await
    }

    fn create_probe_batch(probe_geoms: &[Option<&str>]) -> Arc<EvaluatedBatch> {
        let geom_array = create_array(probe_geoms, &WKB_GEOMETRY);
        let batch = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(vec![Field::new(
                "geom",
                DataType::Binary,
                true,
            )])),
            vec![Arc::new(geom_array.clone())],
        )
        .unwrap();
        Arc::new(EvaluatedBatch {
            batch,
            geom_array: EvaluatedGeometryArray::try_new(geom_array, &WKB_GEOMETRY).unwrap(),
        })
    }

    #[tokio::test]
    async fn test_query_batch_empty_results() {
        let build_geoms = &[Some("POINT (0 0)"), Some("POINT (1 1)")];
        let index = setup_index_for_batch_test(build_geoms, SpatialJoinOptions::default()).await;

        // Probe with geometries that don't intersect
        let probe_geoms = &[Some("POINT (10 10)"), Some("POINT (20 20)")];
        let probe_batch = create_probe_batch(probe_geoms);

        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();
        let (metrics, next_idx) = index
            .query_batch(
                &probe_batch,
                0..2,
                usize::MAX,
                &mut build_batch_positions,
                &mut probe_indices,
            )
            .await
            .unwrap();

        assert_eq!(metrics.count, 0);
        assert_eq!(build_batch_positions.len(), 0);
        assert_eq!(probe_indices.len(), 0);
        assert_eq!(next_idx, 2);
    }

    #[tokio::test]
    async fn test_query_batch_max_result_size() {
        let build_geoms = &[
            Some("POINT (0 0)"),
            Some("POINT (0 0)"),
            Some("POINT (0 0)"),
        ];
        let index = setup_index_for_batch_test(build_geoms, SpatialJoinOptions::default()).await;

        // Probe with geometry that intersects all 3
        let probe_geoms = &[Some("POINT (0 0)"), Some("POINT (0 0)")];
        let probe_batch = create_probe_batch(probe_geoms);

        // Case 1: Max result size is large enough
        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();
        let (metrics, next_idx) = index
            .query_batch(
                &probe_batch,
                0..2,
                10,
                &mut build_batch_positions,
                &mut probe_indices,
            )
            .await
            .unwrap();
        assert_eq!(metrics.count, 6); // 2 probes * 3 matches
        assert_eq!(next_idx, 2);
        assert_eq!(probe_indices, vec![0, 0, 0, 1, 1, 1]);

        // Case 2: Max result size is small (stops after first probe)
        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();
        let (metrics, next_idx) = index
            .query_batch(
                &probe_batch,
                0..2,
                2, // Stop after 2 results
                &mut build_batch_positions,
                &mut probe_indices,
            )
            .await
            .unwrap();

        // It should process the first probe, find 3 matches.
        // Since 3 >= 2, it should stop.
        assert_eq!(metrics.count, 3);
        assert_eq!(next_idx, 1); // Only processed 1 probe
        assert_eq!(probe_indices, vec![0, 0, 0]);
    }

    /// Polls `future` to completion, and counts how often it returns `Pending`.
    async fn poll_counting_pending<F: std::future::Future>(future: F) -> (usize, F::Output) {
        let mut future = std::pin::pin!(future);
        let mut pending = 0;
        let output = std::future::poll_fn(|cx| {
            let poll = future.as_mut().poll(cx);
            if poll.is_pending() {
                pending += 1;
            }
            poll
        })
        .await;
        (pending, output)
    }

    fn yield_at_every_check(execution_mode: ExecutionMode) -> SpatialJoinOptions {
        SpatialJoinOptions {
            execution_mode,
            debug: SpatialJoinDebugOptions {
                yield_interval_ms: Some(0),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// A probe row with more than `REFINE_PIECE_SIZE` candidates is refined in pieces, with
    /// a chance to yield before each one, but still as one row: it is not split between
    /// calls, and its matches are those of one call to the refiner, in the same order.
    #[rstest]
    #[tokio::test]
    async fn test_query_batch_refines_a_row_in_pieces(
        #[values(
            ExecutionMode::PrepareNone,
            ExecutionMode::PrepareBuild,
            ExecutionMode::PrepareProbe,
            ExecutionMode::Speculative(20)
        )]
        execution_mode: ExecutionMode,
    ) {
        // 129 candidates per probe row, all matching: pieces of 64, 64 and 1.
        let build_geoms = vec![Some("POINT (0 0)"); 129];
        let probe_geoms = &[Some("POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))"); 2];
        let probe_batch = create_probe_batch(probe_geoms);

        // The matches of one call to the refiner: geo refines a probe in one call in
        // `PrepareProbe` mode, and the candidates come in the same order from the index.
        let one_call_options = SpatialJoinOptions {
            spatial_library: SpatialLibrary::Geo,
            execution_mode: ExecutionMode::PrepareProbe,
            ..Default::default()
        };
        let one_call = setup_index_for_batch_test(&build_geoms, one_call_options).await;
        let mut expected = Vec::new();
        one_call
            .query_batch(
                &probe_batch,
                0..1,
                usize::MAX,
                &mut expected,
                &mut Vec::new(),
            )
            .await
            .unwrap();
        assert_eq!(expected.len(), 129);

        let index =
            setup_index_for_batch_test(&build_geoms, yield_at_every_check(execution_mode)).await;
        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();
        let (pending, result) = poll_counting_pending(index.query_batch(
            &probe_batch,
            0..2,
            64,
            &mut build_batch_positions,
            &mut probe_indices,
        ))
        .await;
        let (metrics, next_idx) = result.unwrap();
        // With the interval at 0, the join yields before each of the 3 pieces.
        assert!(pending >= 3, "{pending}");
        // The first row has more matches than `max_result_size`, but is not split.
        assert_eq!(next_idx, 1);
        assert_eq!(metrics.count, 129);
        assert_eq!(build_batch_positions, expected);
        assert_eq!(probe_indices, vec![0; 129]);

        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();
        let (metrics, next_idx) = index
            .query_batch(
                &probe_batch,
                1..2,
                64,
                &mut build_batch_positions,
                &mut probe_indices,
            )
            .await
            .unwrap();
        assert_eq!(next_idx, 2);
        assert_eq!(metrics.count, 129);
        assert_eq!(build_batch_positions, expected);
        assert_eq!(probe_indices, vec![1; 129]);
    }

    /// A cancelled query drops `query_batch` while it yields, possibly between two pieces
    /// of a row. The output must then hold no matches of that row without their probe
    /// indices.
    #[tokio::test]
    async fn test_query_batch_dropped_mid_row_leaves_outputs_consistent() {
        let build_geoms = vec![Some("POINT (0 0)"); 129];
        let probe_batch = create_probe_batch(&[Some("POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))")]);
        let index = setup_index_for_batch_test(
            &build_geoms,
            yield_at_every_check(ExecutionMode::PrepareBuild),
        )
        .await;

        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();
        {
            let mut future = std::pin::pin!(index.query_batch(
                &probe_batch,
                0..1,
                usize::MAX,
                &mut build_batch_positions,
                &mut probe_indices,
            ));
            let mut cx = Context::from_waker(std::task::Waker::noop());
            // It yields at the start of the row and before the first piece, and once more
            // before the second piece, after refining the first one.
            for _ in 0..3 {
                assert!(future.as_mut().poll(&mut cx).is_pending());
            }
        }
        assert_eq!(build_batch_positions.len(), probe_indices.len());
        assert!(build_batch_positions.is_empty());
    }

    /// How a refiner was asked to refine probe rows.
    #[derive(Debug, Default)]
    struct RefineCalls {
        /// Calls to `prepare_probe`
        prepared: usize,
        /// Candidates refined by each call to `PreparedProbe::refine`
        pieces: Vec<usize>,
        /// Candidates refined by each call to `IndexQueryResultRefiner::refine`
        one_calls: Vec<usize>,
    }

    /// A refiner that matches every candidate and records how it is called. Refining the
    /// piece numbered `failing_piece` (from 0, counting all rows) fails.
    #[derive(Debug, Clone)]
    struct RecordingRefiner {
        calls: Arc<Mutex<RefineCalls>>,
        failing_piece: Option<usize>,
    }

    struct RecordingPreparedProbe<'a> {
        refiner: &'a RecordingRefiner,
    }

    impl PreparedProbe for RecordingPreparedProbe<'_> {
        fn refine(
            &mut self,
            index_query_results: &[IndexQueryResult],
            matches: &mut Vec<(i32, i32)>,
        ) -> Result<()> {
            let mut calls = self.refiner.calls.lock();
            if Some(calls.pieces.len()) == self.refiner.failing_piece {
                return sedona_internal_err!("failing piece");
            }
            calls.pieces.push(index_query_results.len());
            matches.extend(index_query_results.iter().map(|result| result.position));
            Ok(())
        }
    }

    impl IndexQueryResultRefiner for RecordingRefiner {
        fn refine(
            &self,
            _probe: &Wkb<'_>,
            index_query_results: &[IndexQueryResult],
        ) -> Result<Vec<(i32, i32)>> {
            let mut calls = self.calls.lock();
            calls.one_calls.push(index_query_results.len());
            Ok(index_query_results
                .iter()
                .map(|result| result.position)
                .collect())
        }

        fn prepare_probe<'a>(
            &'a self,
            _probe: &'a Wkb<'_>,
            _num_candidates: usize,
        ) -> Result<Option<Box<dyn PreparedProbe + 'a>>> {
            self.calls.lock().prepared += 1;
            Ok(Some(Box::new(RecordingPreparedProbe { refiner: self })))
        }

        fn estimate_max_memory_usage(&self, _build_stats: &GeoStatistics) -> usize {
            0
        }

        fn mem_usage(&self) -> usize {
            0
        }

        fn actual_execution_mode(&self) -> ExecutionMode {
            ExecutionMode::PrepareNone
        }

        fn need_more_probe_stats(&self) -> bool {
            false
        }

        fn merge_probe_stats(&self, _stats: GeoStatistics) {}
    }

    impl IndexQueryResultRefinerFactory for RecordingRefiner {
        fn create_refiner(
            &self,
            _predicate: &SpatialPredicate,
            _options: SpatialJoinOptions,
            _num_build_geoms: usize,
            _build_stats: GeoStatistics,
        ) -> Result<Arc<dyn IndexQueryResultRefiner>> {
            Ok(Arc::new(self.clone()))
        }
    }

    /// An index over 129 build points, all candidates of the probe rows of
    /// `create_probe_batch(&[...; n])`, whose refiner is `refiner`.
    async fn setup_index_with_recording_refiner(refiner: &RecordingRefiner) -> SpatialIndexRef {
        setup_index_with_refiner_factory(
            &vec![Some("POINT (0 0)"); 129],
            yield_at_every_check(ExecutionMode::PrepareNone),
            Arc::new(refiner.clone()),
        )
        .await
    }

    /// A probe row with many candidates is prepared once, and refined in pieces of
    /// `REFINE_PIECE_SIZE`, with a yield at the start of the row and before each piece.
    #[tokio::test]
    async fn test_query_batch_prepares_a_row_once_and_refines_it_in_pieces() {
        let refiner = RecordingRefiner {
            calls: Default::default(),
            failing_piece: None,
        };
        let index = setup_index_with_recording_refiner(&refiner).await;
        let probe_batch =
            create_probe_batch(&[Some("POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))"); 2]);

        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();
        let (pending, result) = poll_counting_pending(index.query_batch(
            &probe_batch,
            0..2,
            usize::MAX,
            &mut build_batch_positions,
            &mut probe_indices,
        ))
        .await;
        let (metrics, next_idx) = result.unwrap();
        assert_eq!(next_idx, 2);
        assert_eq!(metrics.count, 258);
        assert_eq!(metrics.candidate_count, 258);
        assert_eq!(probe_indices.len(), 258);

        let calls = refiner.calls.lock();
        assert_eq!(calls.prepared, 2);
        assert_eq!(calls.pieces, vec![64, 64, 1, 64, 64, 1]);
        assert!(calls.one_calls.is_empty(), "{:?}", calls.one_calls);
        // With the interval at 0, each of the 2 rows yields at its start and before each
        // of its 3 pieces.
        assert_eq!(pending, 8);
    }

    /// When refining a piece of a row fails, none of the row's matches are added to the
    /// output, which keeps the matches of the rows before it.
    #[tokio::test]
    async fn test_query_batch_error_mid_row_adds_none_of_the_row() {
        // The second piece of the second row fails.
        let refiner = RecordingRefiner {
            calls: Default::default(),
            failing_piece: Some(4),
        };
        let index = setup_index_with_recording_refiner(&refiner).await;
        let probe_batch =
            create_probe_batch(&[Some("POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))"); 2]);

        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();
        let result = index
            .query_batch(
                &probe_batch,
                0..2,
                usize::MAX,
                &mut build_batch_positions,
                &mut probe_indices,
            )
            .await;
        assert!(result.is_err());
        assert_eq!(refiner.calls.lock().pieces, vec![64, 64, 1, 64]);
        assert_eq!(build_batch_positions.len(), 129);
        assert_eq!(probe_indices, vec![0; 129]);
    }

    #[tokio::test]
    async fn test_query_batch_parallel_refinement() {
        // Create enough build geometries to trigger parallel refinement
        // We need candidates.len() >= chunk_size * 2
        // Let's set chunk_size = 2, so we need >= 4 candidates.
        let build_geoms = vec![Some("POINT (0 0)"); 10];
        let options = SpatialJoinOptions {
            parallel_refinement_chunk_size: 2,
            ..Default::default()
        };

        let index = setup_index_for_batch_test(&build_geoms, options).await;

        // Probe with a geometry that intersects all build geometries
        let probe_geoms = &[Some("POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))")];
        let probe_batch = create_probe_batch(probe_geoms);

        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();
        let (metrics, next_idx) = index
            .query_batch(
                &probe_batch,
                0..1,
                usize::MAX,
                &mut build_batch_positions,
                &mut probe_indices,
            )
            .await
            .unwrap();

        assert_eq!(metrics.count, 10);
        assert_eq!(build_batch_positions.len(), 10);
        assert_eq!(probe_indices, vec![0; 10]);
        assert_eq!(next_idx, 1);
    }

    #[tokio::test]
    async fn test_query_batch_empty_range() {
        let build_geoms = &[Some("POINT (0 0)")];
        let index = setup_index_for_batch_test(build_geoms, SpatialJoinOptions::default()).await;
        let probe_geoms = &[Some("POINT (0 0)"), Some("POINT (0 0)")];
        let probe_batch = create_probe_batch(probe_geoms);

        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();

        // Query with empty range
        for empty_ranges in [0..0, 1..1, 2..2] {
            let (metrics, next_idx) = index
                .query_batch(
                    &probe_batch,
                    empty_ranges.clone(),
                    usize::MAX,
                    &mut build_batch_positions,
                    &mut probe_indices,
                )
                .await
                .unwrap();

            assert_eq!(metrics.count, 0);
            assert_eq!(next_idx, empty_ranges.end);
        }
    }

    #[tokio::test]
    async fn test_query_batch_range_offset() {
        let build_geoms = &[Some("POINT (0 0)"), Some("POINT (1 1)")];
        let index = setup_index_for_batch_test(build_geoms, SpatialJoinOptions::default()).await;

        // Probe with 3 geometries:
        // 0: POINT (0 0) - matches build[0] (should be skipped)
        // 1: POINT (0 0) - matches build[0]
        // 2: POINT (1 1) - matches build[1]
        let probe_geoms = &[
            Some("POINT (0 0)"),
            Some("POINT (0 0)"),
            Some("POINT (1 1)"),
        ];
        let probe_batch = create_probe_batch(probe_geoms);

        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();

        // Query with range 1..3 (skipping the first probe)
        let (metrics, next_idx) = index
            .query_batch(
                &probe_batch,
                1..3,
                usize::MAX,
                &mut build_batch_positions,
                &mut probe_indices,
            )
            .await
            .unwrap();

        assert_eq!(metrics.count, 2);
        assert_eq!(next_idx, 3);

        // probe_indices should contain indices relative to the batch start (1 and 2)
        assert_eq!(probe_indices, vec![1, 2]);

        // build_batch_positions should contain matches for probe 1 and probe 2
        // probe 1 matches build 0 (0, 0)
        // probe 2 matches build 1 (0, 1)
        // Note: build_batch_positions contains (batch_idx, row_idx)
        // Since we have 1 batch, batch_idx is 0.
        assert_eq!(build_batch_positions, vec![(0, 0), (0, 1)]);
    }

    #[tokio::test]
    async fn test_query_batch_zero_parallel_refinement_chunk_size() {
        let build_geoms = &[
            Some("POINT (0 0)"),
            Some("POINT (0 0)"),
            Some("POINT (0 0)"),
        ];
        let options = SpatialJoinOptions {
            // force synchronous refinement
            parallel_refinement_chunk_size: 0,
            ..Default::default()
        };

        let index = setup_index_for_batch_test(build_geoms, options).await;
        let probe_geoms = &[Some("POINT (0 0)")];
        let probe_batch = create_probe_batch(probe_geoms);

        let mut build_batch_positions = Vec::new();
        let mut probe_indices = Vec::new();

        let result = index
            .query_batch(
                &probe_batch,
                0..1,
                10,
                &mut build_batch_positions,
                &mut probe_indices,
            )
            .await;

        assert!(result.is_ok());
        let (metrics, _) = result.unwrap();
        assert_eq!(metrics.count, 3);
    }
}
