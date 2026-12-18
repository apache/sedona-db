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
from sedonadb.testing import (
    DuckDB,
    DuckDBSingleThread,
    PostGIS,
    PostGISSingleThread,
    SedonaDB,
    SedonaDBSingleThread,
)


class TestBenchBase:
    def _get_eng(self, eng):
        if eng == SedonaDB:
            return self.sedonadb
        elif eng == PostGIS:
            return self.postgis
        elif eng == DuckDB:
            return self.duckdb
        elif eng == SedonaDBSingleThread:
            return self.sedonadb_single
        elif eng == PostGISSingleThread:
            return self.postgis_single
        elif eng == DuckDBSingleThread:
            return self.duckdb_single
        else:
            raise ValueError(f"Unsupported engine: {eng}")
