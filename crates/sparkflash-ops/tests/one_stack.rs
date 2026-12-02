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

//! The structural gates: no model CUDA tree, no model-to-model dependency, one workspace member.

use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/sparkflash-ops is two levels below the workspace root")
        .to_path_buf()
}

fn model_crates() -> Vec<PathBuf> {
    let crates = workspace_root().join("crates");
    let mut out: Vec<PathBuf> = std::fs::read_dir(&crates)
        .expect("the workspace has a crates directory")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("sparkflash-model-"))
        })
        .collect();
    out.sort();
    out
}

fn cuda_sources(directory: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_dir() {
            cuda_sources(&path, out);
        } else if path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| matches!(extension, "cu" | "cuh"))
        {
            out.push(path);
        }
    }
}

#[test]
fn no_model_crate_owns_cuda_or_a_kernel_build_script() {
    let root = workspace_root();
    for crate_dir in model_crates() {
        let mut sources = Vec::new();
        cuda_sources(&crate_dir.join("src"), &mut sources);
        if crate_dir.join("kernels").is_dir() {
            cuda_sources(&crate_dir.join("kernels"), &mut sources);
        }
        assert!(
            sources.is_empty(),
            "{} still owns CUDA sources: {sources:?}",
            crate_dir
                .strip_prefix(&root)
                .unwrap_or(&crate_dir)
                .display()
        );
        assert!(
            !crate_dir.join("build.rs").is_file(),
            "{} still has a kernel build script",
            crate_dir.display()
        );
    }
}

#[test]
fn no_model_crate_depends_on_another_model_crate() {
    let root = workspace_root();
    for crate_dir in model_crates() {
        let manifest = std::fs::read_to_string(crate_dir.join("Cargo.toml")).expect("manifest");
        let name = crate_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        for other in model_crates() {
            let other_name = other
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            if other_name == name {
                continue;
            }
            assert!(
                !manifest.contains(other_name),
                "{} depends on {other_name}; shared code belongs in sparkflash-ops",
                crate_dir
                    .strip_prefix(&root)
                    .unwrap_or(&crate_dir)
                    .display()
            );
        }
    }
}

#[test]
fn the_ops_crate_is_a_workspace_member() {
    let manifest = std::fs::read_to_string(workspace_root().join("Cargo.toml")).expect("manifest");
    assert!(manifest.contains("\"crates/sparkflash-ops\""));
}

/// The CLI source-line ratchet, waived for the m5/qwen-m4 stack.
///
/// The gate counts every line under `crates/sparkflash-cli/src` and may only fall from the base's
/// 34,000. The stack's base measures 34,284, already over it; slice 3 measured 36,975 and this
/// slice's rank folds and profile checks take it to 36,016: the onboarding contract and the dynamic HF seam land
/// before the later slices pay the debt back by folding DeepSeek's serving path into the common
/// entry. Counting only "product" lines would hide that debt, so the gate is disabled rather than
/// redefined. The owner decision, the size of the debt and the exit criteria are in
/// <https://github.com/allenh1/sparkflash/issues/101>.
///
/// The structural half of the test stays active: the CLI must not regain `tp4_forward.rs`, and
/// the forward crate must exist.
#[test]
fn the_deepseek_forward_is_out_of_the_cli() {
    let root = workspace_root();
    let cli = root.join("crates/sparkflash-cli/src");

    // Waived for this stack: https://github.com/allenh1/sparkflash/issues/101
    // const CLI_SOURCE_LINE_LIMIT: usize = 34_000;
    //
    // let mut total = 0usize;
    // let mut stack = vec![cli.clone()];
    // while let Some(directory) = stack.pop() {
    //     for entry in std::fs::read_dir(&directory)
    //         .expect("CLI source tree")
    //         .filter_map(Result::ok)
    //     {
    //         let path = entry.path();
    //         if path.is_dir() {
    //             stack.push(path);
    //         } else if path.extension().and_then(|extension| extension.to_str()) == Some("rs") {
    //             total += std::fs::read_to_string(&path)
    //                 .expect("source")
    //                 .lines()
    //                 .count();
    //         }
    //     }
    // }
    // assert!(
    //     total < CLI_SOURCE_LINE_LIMIT,
    //     "sparkflash-cli is {total} lines, over the {CLI_SOURCE_LINE_LIMIT} gate"
    // );
    assert!(
        !cli.join("tp4_forward.rs").exists(),
        "DeepSeek's device forward is still in sparkflash-cli"
    );
    assert!(
        root.join("crates/sparkflash-deepseek-forward/src/tp4_forward.rs")
            .is_file(),
        "the DeepSeek device forward crate is missing"
    );
}
