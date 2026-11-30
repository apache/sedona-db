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

import importlib.util
from pathlib import Path

from mypy import api
import pytest


def test_installed_package_has_typing_marker():
    spec = importlib.util.find_spec("sedonadb")
    assert spec is not None and spec.origin is not None
    assert Path(spec.origin).with_name("py.typed").is_file()


@pytest.mark.parametrize(
    "statement, error_code",
    [
        (
            'assert_type(context.sql("SELECT 1"), DataFrame)\n'
            'assert_type(context.sql("SELECT 1").count(), int)',
            None,
        ),
        ("context.sql(123)", "arg-type"),
        ('count: str = context.sql("SELECT 1").count()', "assignment"),
    ],
)
def test_installed_package_type_information(tmp_path, statement, error_code):
    client = tmp_path / "client.py"
    client.write_text(
        "from typing_extensions import assert_type\n"
        "import sedonadb\n"
        "from sedonadb.context import SedonaContext\n"
        "from sedonadb.dataframe import DataFrame\n"
        "context = sedonadb.connect()\n"
        "assert_type(context, SedonaContext)\n"
        f"{statement}\n"
    )
    config = tmp_path / "mypy.ini"
    config.write_text("[mypy]\n")
    stdout, stderr, status = api.run(
        [
            "--strict",
            "--no-incremental",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--config-file",
            str(config),
            str(client),
        ]
    )
    if error_code is None:
        assert status == 0, stdout + stderr
    else:
        assert status == 1, stdout + stderr
        assert f"[{error_code}]" in stdout
