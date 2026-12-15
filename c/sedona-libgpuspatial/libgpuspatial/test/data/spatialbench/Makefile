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

PYTHON ?= python3
REPO_ID ?= apache-sedona/spatialbench
VERSION ?= v0.1.0
SCALE_FACTOR ?= 1

define DOWNLOAD_SCRIPT
from huggingface_hub import snapshot_download
import os
import shutil
import sys

sf = "sf$(SCALE_FACTOR)"
repo_id = "$(REPO_ID)"
version = "$(VERSION)"
temp_dir = "hf-data"

print(f"Downloading building and zone datasets ({sf}) from {repo_id}...")
snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    local_dir=temp_dir,
    allow_patterns=[f"{version}/{sf}/building/**", f"{version}/{sf}/zone/**"],
)

src_base = os.path.join(temp_dir, version, sf)
for item in ["building", "zone"]:
    src = os.path.join(src_base, item)
    if os.path.exists(src):
        if os.path.exists(item):
            shutil.rmtree(item)
        shutil.copytree(src, item, symlinks=False)

shutil.rmtree(temp_dir, ignore_errors=True)
print("Done. Downloaded datasets to building/ and zone/.")
endef
export DOWNLOAD_SCRIPT

.PHONY: all download clean

all: download

download: building zone

building zone:
	@echo "=== Downloading SpatialBench SF$(SCALE_FACTOR) datasets (building, zone) ==="
	@$(PYTHON) -c "import huggingface_hub" 2>/dev/null || $(PYTHON) -m pip install -q huggingface-hub
	@$(PYTHON) -c "$$DOWNLOAD_SCRIPT"
	@ls -ld building zone

clean:
	rm -rf building zone hf-data
