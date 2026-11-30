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

pub mod ensure_loaded;
mod logical_plan_node;
pub mod optimizer;
pub mod probe_shuffle_exec;
mod reconcile_union_crs;
mod reject_geometry_comparisons;
// DataFusion #22620 compatibility workaround; removal tracked at
// https://github.com/apache/sedona-db/issues/1232.
pub mod push_down_leaf_projections;
pub mod query_planner;
pub mod raster_materialization;
pub mod raster_source_spread;
mod spatial_expr_utils;
pub mod spatial_join_physical_planner;
mod spatial_order;
pub mod spatial_predicate;
