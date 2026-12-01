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

//! Geography-specific refiner for spatial join predicate evaluation using s2geography.
//!
//! This module provides a refiner that evaluates spatial predicates on the sphere
//! using s2geography, rather than the default Cartesian predicates.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use datafusion_common::{Result, exec_datafusion_err};
use sedona_common::{ExecutionMode, SpatialJoinOptions, sedona_internal_err};
use sedona_expr::statistics::GeoStatistics;
use sedona_s2geography::{
    geography::{Geography, GeographyFactory},
    operator::{Op, OpType},
};
use sedona_spatial_join::{
    IndexQueryResult, IndexQueryResultRefiner, PreparedProbe, SpatialPredicate,
    refine::IndexQueryResultRefinerFactory,
    spatial_predicate::{RelationPredicate, SpatialRelationType},
    utils::init_once_array::InitOnceArray,
};
use wkb::reader::Wkb;

#[derive(Debug)]
pub(crate) struct GeographyRefiner {
    op_type: OpType,
    prepared_geoms: InitOnceArray<Option<Geography<'static>>>,
    mem_used: AtomicUsize,
}

impl GeographyRefiner {
    pub fn new(
        predicate: SpatialPredicate,
        options: &SpatialJoinOptions,
        num_build_geoms: usize,
    ) -> Result<Self> {
        let op_type = match predicate {
            SpatialPredicate::Relation(RelationPredicate {
                left: _,
                right: _,
                relation_type,
            }) => match relation_type {
                SpatialRelationType::Intersects => OpType::Intersects,
                SpatialRelationType::Contains => OpType::Contains,
                SpatialRelationType::Within => OpType::Within,
                SpatialRelationType::Equals => OpType::Equals,
                _ => {
                    return sedona_internal_err!(
                        "GeographyRefiner created with unsupported relation type {relation_type}"
                    );
                }
            },
            SpatialPredicate::Distance(_) => OpType::DWithin,
            _ => {
                return sedona_internal_err!(
                    "GeographyRefiner created with unsupported predicate {predicate}"
                );
            }
        };

        // Allow join options to turn off preparedness
        let prepared_geoms = if !matches!(
            options.execution_mode,
            ExecutionMode::PrepareNone | ExecutionMode::PrepareProbe
        ) {
            InitOnceArray::new(num_build_geoms)
        } else {
            InitOnceArray::new(0)
        };

        let mem_used = AtomicUsize::new(prepared_geoms.allocated_size());

        Ok(Self {
            op_type,
            prepared_geoms,
            mem_used,
        })
    }
}

/// Whether to index the probe before refining `num_candidates` candidates against it. This
/// is a crude heuristic used by the S2Loop (build an index after 20 unindexed contains
/// queries even for small loops). `num_candidates` is the whole row's, also when the row
/// is refined in pieces.
fn should_prepare_probe(probe_wkb_len: usize, num_candidates: usize) -> bool {
    probe_wkb_len > (32 * 2 * size_of::<f64>()) || num_candidates > 20
}

/// A probe read (and maybe indexed) by a [`GeographyRefiner`], for refining its candidates
/// in several calls.
///
/// Its loops are those of `refine`, which keeps its own copy, for the reason given on the
/// tg and GEOS prepared probes.
struct GeographyPreparedProbe<'a> {
    refiner: &'a GeographyRefiner,
    op: Op,
    // We may want thread local factories/build_geog/probe_geog here
    factory: GeographyFactory,
    probe_geog: Geography<'a>,
}

impl<'a> GeographyPreparedProbe<'a> {
    fn try_new(
        refiner: &'a GeographyRefiner,
        probe: &'a Wkb<'_>,
        num_candidates: usize,
    ) -> Result<Self> {
        let op = Op::new(refiner.op_type);
        let mut factory = GeographyFactory::new();
        let mut probe_geog = factory
            .from_wkb(probe.buf())
            .map_err(|e| exec_datafusion_err!("{e}"))?;
        if should_prepare_probe(probe.buf().len(), num_candidates) {
            probe_geog
                .prepare()
                .map_err(|e| exec_datafusion_err!("{e}"))?;
        }
        Ok(Self {
            refiner,
            op,
            factory,
            probe_geog,
        })
    }
}

impl PreparedProbe for GeographyPreparedProbe<'_> {
    fn refine(
        &mut self,
        index_query_results: &[IndexQueryResult],
        results: &mut Vec<(i32, i32)>,
    ) -> Result<()> {
        let Self {
            refiner,
            op,
            factory,
            probe_geog,
        } = self;
        let probe_geog: &Geography = probe_geog;
        // For build geometries that are not prepared. It refers to the WKB of a candidate,
        // which is only borrowed for this call.
        let mut build_geog = Geography::new();

        if !refiner.prepared_geoms.is_empty() {
            // We're in prepared build mode
            for result in index_query_results {
                let (prepared_build_geom, is_newly_inserted) =
                    refiner.prepared_geoms.get_or_create(result.geom_idx, || {
                        // Basically, prepare anything except points on the build side
                        if result.wkb.buf().len() > 32 {
                            let mut geog = factory
                                .from_wkb(result.wkb.buf())
                                .map_err(|e| exec_datafusion_err!("{e}"))?;
                            geog.prepare().map_err(|e| exec_datafusion_err!("{e}"))?;
                            Ok(Some(unsafe {
                                // Safety: the evaluated batches keep the required WKB alive. The
                                // refiner always outlives the evaluated batches.
                                std::mem::transmute::<Geography<'_>, Geography<'static>>(geog)
                            }))
                        } else {
                            Ok(None)
                        }
                    })?;

                let build_geog_ref = if let Some(prepared_geog) = prepared_build_geom {
                    if is_newly_inserted {
                        refiner
                            .mem_used
                            .fetch_add(prepared_geog.mem_used(), Ordering::Relaxed);
                    }

                    prepared_geog
                } else {
                    factory
                        .init_from_wkb(result.wkb.buf(), &mut build_geog)
                        .map_err(|e| exec_datafusion_err!("{e}"))?;
                    &build_geog
                };

                let eval = if matches!(refiner.op_type, OpType::DWithin) {
                    if let Some(distance) = result.distance {
                        op.eval_binary_distance_predicate(build_geog_ref, probe_geog, distance)
                    } else {
                        Ok(false)
                    }
                } else {
                    op.eval_binary_predicate(build_geog_ref, probe_geog)
                };

                if eval.map_err(|e| exec_datafusion_err!("{e}"))? {
                    results.push(result.position);
                }
            }
        } else {
            // We are not in prepared build mode
            for result in index_query_results {
                factory
                    .init_from_wkb(result.wkb.buf(), &mut build_geog)
                    .map_err(|e| exec_datafusion_err!("{e}"))?;

                let eval = if matches!(refiner.op_type, OpType::DWithin) {
                    if let Some(distance) = result.distance {
                        op.eval_binary_distance_predicate(&build_geog, probe_geog, distance)
                    } else {
                        Ok(false)
                    }
                } else {
                    op.eval_binary_predicate(&build_geog, probe_geog)
                };

                if eval.map_err(|e| exec_datafusion_err!("{e}"))? {
                    results.push(result.position);
                }
            }
        }

        Ok(())
    }
}

impl IndexQueryResultRefiner for GeographyRefiner {
    fn refine(
        &self,
        probe: &Wkb<'_>,
        index_query_results: &[IndexQueryResult],
    ) -> Result<Vec<(i32, i32)>> {
        let mut results = Vec::with_capacity(index_query_results.len());
        let mut op = Op::new(self.op_type);

        // We may want thread local factories/build_geog/probe_geog here
        let mut factory = GeographyFactory::new();
        let mut probe_geog = factory
            .from_wkb(probe.buf())
            .map_err(|e| exec_datafusion_err!("{e}"))?;

        let mut build_geog = Geography::new();

        if should_prepare_probe(probe.buf().len(), index_query_results.len()) {
            probe_geog
                .prepare()
                .map_err(|e| exec_datafusion_err!("{e}"))?;
        }

        if !self.prepared_geoms.is_empty() {
            // We're in prepared build mode
            for result in index_query_results {
                let (prepared_build_geom, is_newly_inserted) =
                    self.prepared_geoms.get_or_create(result.geom_idx, || {
                        // Basically, prepare anything except points on the build side
                        if result.wkb.buf().len() > 32 {
                            let mut geog = factory
                                .from_wkb(result.wkb.buf())
                                .map_err(|e| exec_datafusion_err!("{e}"))?;
                            geog.prepare().map_err(|e| exec_datafusion_err!("{e}"))?;
                            Ok(Some(unsafe {
                                // Safety: the evaluated batches keep the required WKB alive. The
                                // refiner always outlives the evaluated batches.
                                std::mem::transmute::<Geography<'_>, Geography<'static>>(geog)
                            }))
                        } else {
                            Ok(None)
                        }
                    })?;

                let build_geog_ref = if let Some(prepared_geog) = prepared_build_geom {
                    if is_newly_inserted {
                        self.mem_used
                            .fetch_add(prepared_geog.mem_used(), Ordering::Relaxed);
                    }

                    prepared_geog
                } else {
                    factory
                        .init_from_wkb(result.wkb.buf(), &mut build_geog)
                        .map_err(|e| exec_datafusion_err!("{e}"))?;
                    &build_geog
                };

                let eval = if matches!(self.op_type, OpType::DWithin) {
                    if let Some(distance) = result.distance {
                        op.eval_binary_distance_predicate(build_geog_ref, &probe_geog, distance)
                    } else {
                        Ok(false)
                    }
                } else {
                    op.eval_binary_predicate(build_geog_ref, &probe_geog)
                };

                if eval.map_err(|e| exec_datafusion_err!("{e}"))? {
                    results.push(result.position);
                }
            }
        } else {
            // We are not in prepared build mode
            for result in index_query_results {
                factory
                    .init_from_wkb(result.wkb.buf(), &mut build_geog)
                    .map_err(|e| exec_datafusion_err!("{e}"))?;

                let eval = if matches!(self.op_type, OpType::DWithin) {
                    if let Some(distance) = result.distance {
                        op.eval_binary_distance_predicate(&build_geog, &probe_geog, distance)
                    } else {
                        Ok(false)
                    }
                } else {
                    op.eval_binary_predicate(&build_geog, &probe_geog)
                };

                if eval.map_err(|e| exec_datafusion_err!("{e}"))? {
                    results.push(result.position);
                }
            }
        }

        Ok(results)
    }

    fn prepare_probe<'a>(
        &'a self,
        probe: &'a Wkb<'_>,
        num_candidates: usize,
    ) -> Result<Option<Box<dyn PreparedProbe + 'a>>> {
        Ok(Some(Box::new(GeographyPreparedProbe::try_new(
            self,
            probe,
            num_candidates,
        )?)))
    }

    fn estimate_max_memory_usage(&self, build_stats: &GeoStatistics) -> usize {
        // This estimate could be improved but is a crude heuristic based on:
        //
        // - In prepared build mode, we allocate the prepared geometry array
        // - Points are never prepared and don't occupy any extra memory
        // - The size of a prepared geometry once indexed is usually >500 bytes
        //   but is usually larger based on the number of coordinates. This could
        //   use a better estimate based on the mean byte size.
        //
        // Note this is called after the object has already been created but before
        // the index has ever been probed. It should be an error to have build_stats
        // where some components are None.

        // If we never prepare anything, our memory usage is negligible
        if self.prepared_geoms.is_empty() {
            return 0;
        }

        let num_polygons = build_stats.polygonal_count().unwrap_or(0);
        let num_lines = build_stats.lineal_count().unwrap_or(0);
        (num_polygons + num_lines).try_into().unwrap_or(usize::MAX) * 500
            + self.prepared_geoms.allocated_size()
    }

    fn mem_usage(&self) -> usize {
        self.mem_used.load(Ordering::Relaxed)
    }

    fn actual_execution_mode(&self) -> ExecutionMode {
        if self.prepared_geoms.is_empty() {
            ExecutionMode::PrepareNone
        } else {
            ExecutionMode::PrepareBuild
        }
    }

    fn need_more_probe_stats(&self) -> bool {
        false
    }

    fn merge_probe_stats(&self, _stats: GeoStatistics) {
        // Statistics are not currently used to optimize preparedness
    }
}

#[derive(Debug)]
pub struct GeographyRefinerFactory;

impl IndexQueryResultRefinerFactory for GeographyRefinerFactory {
    fn create_refiner(
        &self,
        predicate: &SpatialPredicate,
        options: SpatialJoinOptions,
        num_build_geoms: usize,
        _build_stats: GeoStatistics,
    ) -> Result<Arc<dyn IndexQueryResultRefiner>> {
        Ok(Arc::new(GeographyRefiner::new(
            predicate.clone(),
            &options,
            num_build_geoms,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use datafusion_common::{JoinSide, ScalarValue};
    use datafusion_physical_expr::{
        PhysicalExpr,
        expressions::{Column, Literal},
    };
    use rstest::rstest;
    use sedona_spatial_join::spatial_predicate::DistancePredicate;
    use sedona_testing::create::make_wkb;

    use super::*;

    fn create_predicate(op: &str) -> SpatialPredicate {
        let left: Arc<dyn PhysicalExpr> = Arc::new(Column::new("left", 0));
        let right: Arc<dyn PhysicalExpr> = Arc::new(Column::new("right", 1));
        match op {
            "intersects" => SpatialPredicate::Relation(RelationPredicate::new(
                left,
                right,
                SpatialRelationType::Intersects,
            )),
            _ => SpatialPredicate::Distance(DistancePredicate::new(
                left,
                right,
                Arc::new(Literal::new(ScalarValue::Float64(Some(0.0)))),
                JoinSide::None,
            )),
        }
    }

    #[test]
    fn test_should_prepare_probe() {
        // More than 512 bytes of WKB, or more than 20 candidates in the whole row
        assert!(!should_prepare_probe(21, 20));
        assert!(should_prepare_probe(21, 21));
        assert!(should_prepare_probe(513, 1));
        assert!(!should_prepare_probe(512, 20));
    }

    #[rstest]
    fn test_geography_refine_in_pieces_matches_one_call(
        #[values(ExecutionMode::PrepareNone, ExecutionMode::PrepareBuild)]
        execution_mode: ExecutionMode,
        #[values("intersects", "dwithin")] op: &str,
    ) {
        // 64 build geometries on a grid of 1-degree cells around a probe of 4 x 4 degrees,
        // in turn a square filling its cell and a point at its centre. In `PrepareBuild`
        // mode the squares are cached and the points are not. The 129 candidates refer to
        // each build geometry two or three times, in different pieces. For the distance
        // predicate, the candidates' distances (in metres) cycle through 200 km, 1 m and
        // none.
        let bufs: Vec<Vec<u8>> = (0..64)
            .map(|k| {
                let x = -2.0 + (k % 8) as f64;
                let y = -2.0 + (k / 8) as f64;
                let (x2, y2) = (x + 1.0, y + 1.0);
                if k % 2 == 0 {
                    make_wkb(&format!(
                        "POLYGON (({x} {y}, {x2} {y}, {x2} {y2}, {x} {y2}, {x} {y}))"
                    ))
                } else {
                    make_wkb(&format!("POINT ({} {})", x + 0.5, y + 0.5))
                }
            })
            .collect();
        let wkbs: Vec<_> = bufs
            .iter()
            .map(|buf| wkb::reader::read_wkb(buf).unwrap())
            .collect();
        let distances = [Some(200_000.0), Some(1.0), None];
        let candidates: Vec<IndexQueryResult> = (0..129)
            .map(|i| IndexQueryResult {
                wkb: &wkbs[i % 64],
                distance: if op == "dwithin" {
                    distances[i % 3]
                } else {
                    None
                },
                geom_idx: i % 64,
                position: (0, i as i32),
            })
            .collect();
        let probe_buf = make_wkb("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))");
        let probe = wkb::reader::read_wkb(&probe_buf).unwrap();
        let options = SpatialJoinOptions {
            execution_mode,
            ..Default::default()
        };
        let make_refiner = || GeographyRefiner::new(create_predicate(op), &options, 64).unwrap();

        let one_call_refiner = make_refiner();
        let expected = one_call_refiner.refine(&probe, &candidates).unwrap();
        assert!(!expected.is_empty());
        assert!(expected.len() < candidates.len());
        // Some of the matches are points, which are evaluated without the cache.
        assert!(expected.iter().any(|&(_, i)| i % 2 == 1));
        for piece_size in [1, 7, 64] {
            let refiner = make_refiner();
            let mut prepared_probe = refiner
                .prepare_probe(&probe, candidates.len())
                .unwrap()
                .expect("the refiner should refine in pieces");
            let mut matches = Vec::new();
            for piece in candidates.chunks(piece_size) {
                prepared_probe.refine(piece, &mut matches).unwrap();
            }
            drop(prepared_probe);
            assert_eq!(matches, expected, "pieces of {piece_size}");
            assert_eq!(refiner.mem_usage(), one_call_refiner.mem_usage());
        }
    }
}
