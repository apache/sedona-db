-- Licensed to the Apache Software Foundation (ASF) under one
-- or more contributor license agreements.  See the NOTICE file
-- distributed with this work for additional information
-- regarding copyright ownership.  The ASF licenses this file
-- to you under the Apache License, Version 2.0 (the
-- "License"); you may not use this file except in compliance
-- with the License.  You may obtain a copy of the License at
--
--   http://www.apache.org/licenses/LICENSE-2.0
--
-- Unless required by applicable law or agreed to in writing,
-- software distributed under the License is distributed on an
-- "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
-- KIND, either express or implied.  See the License for the
-- specific language governing permissions and limitations
-- under the License.

return {
  ["function-listing"] = function(args, kwargs, meta)
    -- Get the file pattern from arguments (default to "st_*.qmd")
    local file_pattern = args[1] or "st_*.qmd"

    local result = pandoc.pipe("python3", {"_render_listing.py", tostring(file_pattern)}, "")
    if result ~= "" then
      return pandoc.read(result, "markdown").blocks
    end

    return pandoc.Para{pandoc.Str("No functions found matching pattern: " .. file_pattern)}
  end
}
