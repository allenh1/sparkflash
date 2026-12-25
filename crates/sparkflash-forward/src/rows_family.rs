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
//!
//! The width-dependent names are the device path's: a host build only asks [is_built], which is
//! how a stack whose width has no build (Inkling's 4,608) embeds its tower on every rank.

pub(crate) use sparkflash_kernels::rows_family::is_built;

#[cfg(feature = "cuda")]
pub(crate) use sparkflash_kernels::rows_family::{GEMV, MISC, MMA, ROWS, STEMS, try_install};

/// Whether a stack's head is the width-free head rather than the rows family's fused head: a
/// width the family has no build at, or a head stated to return BF16 logits (N3), which the
/// fused head does not round to. The stated walk opens the width-free head on this, and the tail
/// keeps the fused head's screen off it.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[must_use]
pub(crate) fn head_is_width_free(hidden: usize, bf16_logits: bool) -> bool {
    !is_built(hidden) || bf16_logits
}

/// `stem` for this epoch's plan.
#[cfg(feature = "cuda")]
#[must_use]
pub(crate) fn stem(stem: &str) -> String {
    sparkflash_kernels::rows_family::stem(stem)
}

/// The cubin `dir` holds for `stem` at this epoch's width.
#[cfg(feature = "cuda")]
#[must_use]
pub(crate) fn path(dir: &std::path::Path, stem: &str) -> std::path::PathBuf {
    sparkflash_kernels::rows_family::path(dir, stem)
}
