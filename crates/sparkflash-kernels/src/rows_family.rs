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

//! Which build of the rows family this process loads.
//!
//! The rows bodies index a row with a compiled-in stride, so the family is built once per width:
//! the released stems at the DeepSeek arm's 5,120, and a twin set at another model's width
//! (`*_glm_sm121`, from `kernels/instances.toml`'s GLM rows). The epoch names its width once, at
//! boot, and every loader in the process — this crate's shared driver and the forward's own
//! cubin lookups — resolves through [path], so no loader can pick a build of another width.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The width the released rows cubins are built at.
pub const RELEASED_WIDTH: usize = crate::moe_routed_device::HIDDEN;

/// The suffix a build of another width carries.
const TWIN_SUFFIX: &str = "_glm";

static SUFFIX: OnceLock<&'static str> = OnceLock::new();

/// Names the rows family's width for this process. The first call wins; a later one is ignored
/// because the cubins are loaded once, at the same boot.
///
/// # Panics
/// A width that is neither the released one nor a width this crate was built with.
pub fn install(width: usize) {
    let suffix = match width {
        RELEASED_WIDTH => "",
        4096 => TWIN_SUFFIX,
        other => panic!("the rows family has no build at hidden {other}"),
    };
    let _ = SUFFIX.set(suffix);
}

/// The suffix this process installed, empty for the released width.
#[must_use]
pub fn suffix() -> &'static str {
    SUFFIX.get().copied().unwrap_or("")
}

/// `stem` at this process's installed width.
#[must_use]
pub fn stem(stem: &str) -> String {
    format!("{stem}{}", suffix())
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
    fn an_uninstalled_process_loads_the_released_stems() {
        assert_eq!(suffix(), "");
        assert_eq!(stem("opt_rows_sm121"), "opt_rows_sm121");
    }
}
