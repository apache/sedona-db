# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
from scalar import benchmark_scalar, scalar_cases


class TestBenchPredicates:
    @scalar_cases(
        ["polygons_simple", "polygons_complex"],
        geopolars_tables=["polygons_simple", "polygons_complex"],
    )
    def test_st_difference(self, benchmark, eng, table):
        benchmark_scalar(
            benchmark,
            eng,
            table,
            "ST_Difference(geom1, geom2)",
            lambda geo: geo.to_wkb(geo.difference("geom1", "geom2")),
        )
