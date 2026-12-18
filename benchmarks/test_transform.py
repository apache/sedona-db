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
from sedonadb.testing import DuckDBSingleThread, SedonaDBSingleThread


class TestBenchTransform:
    @scalar_cases(
        ["points_simple", "collections_complex"],
        engines=(SedonaDBSingleThread, DuckDBSingleThread),
        geopolars_tables=["points_simple"],
    )
    def test_st_translate(self, benchmark, eng, table):
        benchmark_scalar(
            benchmark,
            eng,
            table,
            "ST_Translate(geom1, 1.0, 2.0)",
            lambda geo: geo.to_wkb(geo.translate("geom1", (1.0, 2.0))),
        )
