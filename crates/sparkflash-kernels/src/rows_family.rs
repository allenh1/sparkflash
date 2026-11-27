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

//! Which build of the width-bound families this process loads.
//!
//! The rows bodies index a row with a compiled-in stride, and the certified head's bodies index a
//! row with a compiled-in width too, so each family is built once per width: the released stems at
//! the DeepSeek arm's 5,120, and a twin set at another model's width (`*_h4096_sm121`, from
//! `kernels/instances.toml`'s 4,096-wide rows). The epoch names its width once, at boot, and every
//! loader
//! in the process — this crate's shared driver and the forward's own cubin lookups — resolves
//! through [path], so no loader can pick a build of another width.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The width the released cubins are built at.
pub const RELEASED_WIDTH: usize = crate::moe_routed_device::HIDDEN;

/// The width the twin set is built at (the released GLM-5.3-Flash checkpoint's).
pub const TWIN_WIDTH: usize = 4096;

/// What a twin's stem carries in place of the released one's shape: its width, never a model.
const TWIN_SUFFIX: &str = "_h4096";

static WIDTH: OnceLock<usize> = OnceLock::new();

/// Names this process's width. The first call wins: the cubins are loaded once, at the boot that
/// also installs the plan.
///
/// # Panics
/// A width no build exists for. The forward refuses such a plan by name before it gets here.
pub fn install(width: usize) {
    assert!(
        width == RELEASED_WIDTH || width == TWIN_WIDTH,
        "the width-bound families have no build at hidden {width}"
    );
    if std::env::var_os("SPARKFLASH_SETUP_TRACE").is_some() {
        eprintln!(
            "rows family: installed width {width} (twin suffix {suffix:?})",
            suffix = if width == RELEASED_WIDTH {
                ""
            } else {
                TWIN_SUFFIX
            }
        );
    }
    let _ = WIDTH.set(width);
}

/// This process's installed width; the released one when nothing was installed.
#[must_use]
pub fn installed_width() -> usize {
    WIDTH.get().copied().unwrap_or(RELEASED_WIDTH)
}

/// The suffix this process's build carries, empty for the released width.
#[must_use]
pub fn suffix() -> &'static str {
    if installed_width() == RELEASED_WIDTH {
        ""
    } else {
        TWIN_SUFFIX
    }
}

/// `stem` at `width`.
///
/// The twin keeps the released stem's `_sm121` ending last, because the cubin files are named
/// that way: `opt_rows_sm121` at the twin width is `opt_rows_h4096_sm121`, not
/// `opt_rows_sm121_h4096`. The suffix is the width itself, so a stem never names a model.
#[must_use]
pub fn stem_for(width: usize, stem: &str) -> String {
    if width == RELEASED_WIDTH {
        return stem.to_owned();
    }
    match stem.strip_suffix("_sm121") {
        Some(base) => format!("{base}_h{width}_sm121"),
        None => format!("{stem}_h{width}"),
    }
}

/// `stem` at this process's installed width.
#[must_use]
pub fn stem(stem: &str) -> String {
    stem_for(installed_width(), stem)
}

/// The cubin `dir` holds for `stem` at this process's installed width.
#[must_use]
pub fn path(dir: &Path, stem: &str) -> PathBuf {
    dir.join(format!("{}.cubin", self::stem(stem)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_released_width_keeps_its_own_stems() {
        assert_eq!(stem_for(RELEASED_WIDTH, "opt_rows_sm121"), "opt_rows_sm121");
        assert_eq!(
            stem_for(RELEASED_WIDTH, "cert_lm_head_sm121"),
            "cert_lm_head_sm121"
        );
    }

    #[test]
    fn the_twin_keeps_sm121_last() {
        assert_eq!(
            stem_for(TWIN_WIDTH, "opt_rows_sm121"),
            "opt_rows_h4096_sm121"
        );
        assert_eq!(stem_for(TWIN_WIDTH, "opt_mma_sm121"), "opt_mma_h4096_sm121");
        assert_eq!(
            stem_for(TWIN_WIDTH, "cert_lm_head_sm121"),
            "cert_lm_head_h4096_sm121"
        );
        assert_eq!(
            stem_for(TWIN_WIDTH, "lm_head_reduce_sm121"),
            "lm_head_reduce_h4096_sm121"
        );
        assert_eq!(stem_for(TWIN_WIDTH, "no_ending"), "no_ending_h4096");
        assert_eq!(TWIN_SUFFIX, format!("_h{TWIN_WIDTH}"));
    }

    #[test]
    fn nothing_installed_means_the_released_width() {
        assert_eq!(installed_width(), RELEASED_WIDTH);
        assert_eq!(suffix(), "");
        assert_eq!(stem("opt_rows_sm121"), "opt_rows_sm121");
    }
}
