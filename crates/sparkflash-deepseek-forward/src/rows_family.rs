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

//! The rows family's cubin for this epoch (see `sparkflash_kernels::rows_family`).
//!
//! The rule lives in the kernels crate because the shared driver resolves cubins there too;
//! this module is the forward's one name for it, and the forward installs the epoch's width
//! before any kernel is loaded.

use std::path::{Path, PathBuf};

pub(crate) use sparkflash_kernels::rows_family::{install, RELEASED_WIDTH};

/// The width the twin set is built at (the released GLM-5.3-Flash checkpoint's).
pub(crate) const TWIN_WIDTH: usize = 4096;

/// The stems whose bodies are built per width (the rows family's eight cubins).
pub(crate) const STEMS: [&str; 8] = [
    "opt_rows_sm121",
    "opt_misc_sm121",
    "opt_mma_sm121",
    "opt_gemv_sm121",
    "b12x_mxfp8_dense_sm121",
    "b12x_mxfp8_dense_m1_sm121",
    "b12x_mxfp8_gemv_m1_sm121",
    "b12x_hostw_gemv_m1_sm121",
];

/// `stem` for this epoch's plan.
#[must_use]
pub(crate) fn stem(stem: &str) -> String {
    sparkflash_kernels::rows_family::stem(stem)
}

/// The cubin `dir` holds for `stem` at this epoch's width.
#[must_use]
pub(crate) fn path(dir: &Path, stem: &str) -> PathBuf {
    sparkflash_kernels::rows_family::path(dir, stem)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_twin_width_is_the_checkpoint_s() {
        assert_eq!(TWIN_WIDTH, 4096);
        assert_ne!(TWIN_WIDTH, RELEASED_WIDTH);
    }
}
