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
//! the released arm's width, and a twin set at each width `kernels/instances.toml` builds
//! (`*_h<width>_sm121`, generated into [TWIN_WIDTHS]). The epoch names its width once, at boot,
//! and every loader in the process — this crate's shared driver and the forward's own cubin
//! lookups — resolves through [path], so no loader can pick a build of another width.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

include!(concat!(env!("OUT_DIR"), "/rows_family_widths.rs"));

/// The width the released cubins are built at.
pub const RELEASED_WIDTH: usize = crate::moe_routed_device::HIDDEN;

/// The rows family's stems: the cubins whose bodies are built once per width.
pub const STEMS: [&str; 8] = [
    "opt_rows_sm121",
    "opt_misc_sm121",
    "opt_mma_sm121",
    "opt_gemv_sm121",
    "b12x_mxfp8_dense_sm121",
    "b12x_mxfp8_dense_m1_sm121",
    "b12x_mxfp8_gemv_m1_sm121",
    "b12x_hostw_gemv_m1_sm121",
];

/// The family's rows stem (the rows path's projections, seams and tails).
pub const ROWS: &str = STEMS[0];
/// The family's miscellany stem (norms, adds, the exchange's copies), loaded by name.
pub const MISC: &str = STEMS[1];
/// The family's MMA stem (the bulk path's tensor-core projections).
pub const MMA: &str = STEMS[2];
/// The family's GEMV stem (the token path's projections).
pub const GEMV: &str = STEMS[3];

static WIDTH: OnceLock<usize> = OnceLock::new();

/// Whether the families have a build at `width`.
#[must_use]
pub fn is_built(width: usize) -> bool {
    width == RELEASED_WIDTH || TWIN_WIDTHS.contains(&width)
}

/// Names this process's width, refusing by name a width no build exists for: a plan of another
/// width would launch bodies that index its rows at a stride they were not built for. The first
/// call wins: the cubins are loaded once, at the boot that also installs the plan.
///
/// # Errors
/// A width with no build (the message names every built width), or a width that is not the one
/// already installed: a second plan at another width would load the first width's stems.
pub fn try_install(width: usize) -> Result<(), String> {
    if !is_built(width) {
        return Err(format!(
            "the rows engine is built at hidden {RELEASED_WIDTH} and {TWIN_WIDTHS:?} only, and \
             this plan is {width}: its bodies index a row at the built width, so a plan of \
             another width needs its own instance set (kernels/instances.toml)"
        ));
    }
    if let Some(installed) = WIDTH.get().copied()
        && installed != width
    {
        return Err(format!(
            "the rows engine is already installed at hidden {installed}, and this plan is \
             {width}: its bodies index a row at the width they were built for, so one process \
             cannot serve both"
        ));
    }
    install(width);
    Ok(())
}

/// Names this process's width ([try_install] without the refusal).
///
/// # Panics
/// A width no build exists for. The forward refuses such a plan by name before it gets here.
pub fn install(width: usize) {
    assert!(
        is_built(width),
        "the width-bound families have no build at hidden {width}"
    );
    if std::env::var_os("SPARKFLASH_SETUP_TRACE").is_some() {
        eprintln!(
            "rows family: installed width {width} (stem suffix {suffix:?})",
            suffix = suffix_for(width)
        );
    }
    let _ = WIDTH.set(width);
}

/// This process's installed width; the released one when nothing was installed.
#[must_use]
pub fn installed_width() -> usize {
    WIDTH.get().copied().unwrap_or(RELEASED_WIDTH)
}

/// What a twin's stem carries in place of the released one's shape: its width, never a model.
fn suffix_for(width: usize) -> String {
    if width == RELEASED_WIDTH {
        String::new()
    } else {
        format!("_h{width}")
    }
}

/// The suffix this process's build carries, empty for the released width.
#[must_use]
pub fn suffix() -> String {
    suffix_for(installed_width())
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
        let width = TWIN_WIDTHS[0];
        assert_eq!(
            stem_for(width, "opt_rows_sm121"),
            format!("opt_rows_h{width}_sm121")
        );
        assert_eq!(
            stem_for(width, "opt_mma_sm121"),
            format!("opt_mma_h{width}_sm121")
        );
        assert_eq!(stem_for(width, "no_ending"), format!("no_ending_h{width}"));
    }

    #[test]
    fn the_twin_widths_are_the_instance_lists() {
        // Generated from kernels/instances.toml's `opt_rows_h<width>_sm121` cubins: one twin set
        // today, at a width other than the released one.
        assert!(!TWIN_WIDTHS.is_empty());
        assert!(!TWIN_WIDTHS.contains(&RELEASED_WIDTH));
        assert!(TWIN_WIDTHS.iter().all(|&width| is_built(width)));
        assert!(!is_built(RELEASED_WIDTH + 1));
        assert!(
            try_install(RELEASED_WIDTH + 1)
                .unwrap_err()
                .contains("instances.toml")
        );
    }

    #[test]
    fn nothing_installed_means_the_released_width() {
        assert_eq!(installed_width(), RELEASED_WIDTH);
        assert_eq!(suffix(), "");
        assert_eq!(stem("opt_rows_sm121"), "opt_rows_sm121");
    }
}
