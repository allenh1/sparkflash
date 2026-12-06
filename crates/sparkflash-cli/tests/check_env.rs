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

//! `sparkflash check-env`, the group launcher's pre-launch check (doc 11 S3c, D229): it refuses,
//! by name and exit status, an environment no serve would boot with, and passes one a serve
//! would.

use std::process::{Command, Output};

/// Runs `sparkflash check-env` with only `vars` in its environment.
fn check_env(vars: &[(&str, &str)]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sparkflash"))
        .arg("check-env")
        .env_clear()
        .envs(vars.iter().copied())
        .output()
        .expect("sparkflash runs")
}

#[test]
fn check_env_refuses_a_refused_name() {
    let refused = check_env(&[("SPARKFLASH_QWEN4_MTP_FOLD", "0.5")]);
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(!refused.status.success(), "{stderr}");
    assert!(stderr.contains("SPARKFLASH_QWEN4_MTP_FOLD"), "{stderr}");
    assert!(
        stderr.contains("SPARKFLASH_MTP_FOLD"),
        "names the shared name: {stderr}"
    );

    // A name under a deleted crate's prefix that no switch ever read is refused too.
    let unread = check_env(&[("SPARKFLASH_GLM_SOMETHING_NEW", "1")]);
    assert!(!unread.status.success());
    assert!(String::from_utf8_lossy(&unread.stderr).contains("SPARKFLASH_GLM_SOMETHING_NEW"));

    // The packed-weights form's old name, and a value the form does not take.
    let old_form = check_env(&[("SPARKFLASH_DENSE_WEIGHTS", "checkpoint")]);
    assert!(String::from_utf8_lossy(&old_form.stderr).contains("SPARKFLASH_WEIGHT_FORM"));
    assert!(!old_form.status.success());
    assert!(
        !check_env(&[("SPARKFLASH_WEIGHT_FORM", "bf16")])
            .status
            .success()
    );
}

#[test]
fn check_env_passes_the_shared_names() {
    let passed = check_env(&[
        ("SPARKFLASH_MTP_FOLD", "0.5"),
        ("SPARKFLASH_PREFILL_MMA", "1"),
        ("SPARKFLASH_WEIGHT_FORM", "checkpoint"),
    ]);
    assert!(
        passed.status.success(),
        "{}",
        String::from_utf8_lossy(&passed.stderr)
    );
}
