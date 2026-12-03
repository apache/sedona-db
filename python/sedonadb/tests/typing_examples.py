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

from typing_extensions import assert_type

import sedonadb
from sedonadb.context import SedonaContext
from sedonadb.dataframe import DataFrame

context = sedonadb.connect()
assert_type(context, SedonaContext)
assert_type(context.sql("SELECT 1"), DataFrame)
assert_type(context.sql("SELECT 1").count(), int)
assert_type(context.sql("SELECT $1 + 2 AS c").with_params(100), DataFrame)
assert_type(context.sql("SELECT $param + 2 AS c").with_params(param=100), DataFrame)

context.sql(123)  # type: ignore[arg-type]
count: str = context.sql("SELECT 1").count()  # type: ignore[assignment]
