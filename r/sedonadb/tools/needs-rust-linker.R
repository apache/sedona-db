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

# Check if the package needs to be linked with the linker bundled with Rust
# instead of the one of Rtools. The exit status is 0 if it does, and 10 if it
# doesn't. Any other status means the check itself failed (R exits with 1 on an
# error, and with 2 if it cannot read this file).
#
# Usage (called from configure.win):
#
#   Rscript tools/needs-rust-linker.R <Rust target> <C compiler>
#
# Rust >= 1.101 uses native thread-local storage on x86_64-pc-windows-gnu, and
# GNU ld < 2.44 (e.g. the one of Rtools45) links it wrongly. The result is a
# DLL that crashes R with an access violation.
#
# cf. https://github.com/yutannihilation/savvy/issues/510

args <- commandArgs(trailingOnly = TRUE)
target <- args[1]
cc <- args[2]

# Run a command and return the lines of its output. Return character(0) if the
# command is not available or fails.
run <- function(command) {
  tryCatch(
    suppressWarnings(system(command, intern = TRUE, ignore.stderr = TRUE)),
    error = function(e) character(0)
  )
}

# Extract the first version number (e.g. "1.101.0") from a string. Return NULL
# if there's none.
extract_version <- function(x) {
  version <- regmatches(x, regexpr("[0-9]+(\\.[0-9]+)+", x))
  if (length(version) == 0L) {
    return(NULL)
  }
  numeric_version(version)
}

# Run rustc in src/, where cargo is invoked from, because rustup can choose a
# different toolchain depending on the directory.
#
# e.g. "rustc 1.101.0 (0123456789 2026-12-20)"
rustc_version <- local({
  old_wd <- setwd("src")
  on.exit(setwd(old_wd))
  extract_version(paste(run("rustc --version"), collapse = " "))
})

# e.g. "GNU ld (GNU Binutils) 2.43.1"; other linkers are not affected
ld_banner <- run(paste(cc, "-Wl,--version"))[1]
ld_version <- if (isTRUE(startsWith(ld_banner, "GNU ld"))) {
  extract_version(sub("^GNU ld( \\(.*\\))?", "", ld_banner))
}

needs_rust_linker <- identical(target, "x86_64-pc-windows-gnu") &&
  !is.null(rustc_version) &&
  rustc_version >= "1.101" &&
  !is.null(ld_version) &&
  ld_version < "2.44"

quit(status = if (needs_rust_linker) 0 else 10)
