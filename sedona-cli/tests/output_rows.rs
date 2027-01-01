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

use std::process::Command;

/// What the CLI prints for the numbers 1 to 10000, which it receives in several batches
fn print_numbers(args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_sedona-cli"))
        .arg("--quiet")
        .args(args)
        .args(["-c", "SELECT value FROM generate_series(1, 10000)"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

fn numbers() -> Vec<String> {
    (1..=10000).map(|i| i.to_string()).collect()
}

#[test]
fn formats_other_than_table_print_every_row() {
    for format in ["csv", "tsv"] {
        let output = print_numbers(&["--format", format]);
        let lines: Vec<_> = output.lines().collect();
        assert_eq!(lines[0], "value", "{format}");
        assert_eq!(lines[1..], numbers(), "{format}");
    }

    let output = print_numbers(&["--format", "nd-json"]);
    let expected = numbers()
        .iter()
        .map(|i| format!("{{\"value\":{i}}}\n"))
        .collect::<String>();
    assert_eq!(output, expected);

    let output = print_numbers(&["--format", "json", "--maxrows", "5"]);
    let rows: Vec<serde_json::Value> = serde_json::from_str(&output).unwrap();
    assert_eq!(rows.len(), 10000);
    assert_eq!(rows[9999]["value"], 10000);
}

#[test]
fn unlimited_table_prints_every_row() {
    let output = print_numbers(&["--maxrows", "inf"]);
    let rows = output
        .lines()
        .filter(|line| line.contains(" │") && !line.contains("value"));
    // The line with the types of the columns is not a row
    assert_eq!(rows.count() - 1, 10000);
}
