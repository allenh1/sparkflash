// Copyright (c) 2026 Hunter L. Allen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! The retired Inkling device group's flags, refused through the real [ServeOptions].
//!
//! This lives outside `src` because the CLI's source-line ratchet counts every file under it
//! (`sparkflash-ops/tests/one_stack.rs`); the module is still a child of `serve`, so it sees the
//! private parser.

use super::*;

/// Every flag that formed the Inkling device group is refused by name, with the group that
/// replaced it named, whatever else the command line says: accepting one and serving without
/// the group would be a silent change of what was asked.
#[test]
fn every_retired_group_flag_is_refused_by_name() {
    for (flag, value) in [
        ("--rank", "0"),
        ("--world", "4"),
        ("--peer", "127.0.0.1:29600,127.0.0.1:29601"),
        ("--control-port", "29700"),
        ("--converted", "/nonexistent"),
    ] {
        let error =
            ServeOptions::parse(["--synthetic", flag, value].into_iter().map(str::to_owned))
                .expect_err("a retired group flag is refused");
        assert!(
            error.starts_with(&format!("{flag} is retired")),
            "{flag}: {error}"
        );
        assert!(error.contains("--tp4-rank"), "{flag}: {error}");
    }
}
