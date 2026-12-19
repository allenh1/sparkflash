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

//! Which DeepSeek encoder a checkpoint ships, and how its prompts differ.
//!
//! Each DeepSeek-V4.1 release carries its own `encoding/encoding.py`, and the
//! releases do not agree: the 1017 release maps low/high/max to 50/75/100 (no
//! xhigh) where the first release mapped low/high/xhigh/max to 25/50/75/100,
//! qualifies tool names with a namespace, and does not count a user message
//! that holds only tool results as a new turn. A prompt follows the encoder its
//! checkpoint ships (owner ruling 2026-12-04, docs/DECISIONS.md), recognised by
//! the file's sha256; an encoder this port has not followed is refused rather
//! than rendered as a different one.

use std::path::Path;

use sha2::{Digest, Sha256};

/// sha256 of the first V4.1 release's `encoding/encoding.py` (reference/encoding/encoding.py).
pub const V41_ENCODER_SHA256: &str =
    "f64a67e5680a5621b9320585a9684967cd5c75a9b82e19d914cbc02845d72cab";

/// sha256 of the 1017 release's `encoding/encoding.py` (reference/encoding-1017/encoding.py).
pub const V41_1017_ENCODER_SHA256: &str =
    "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2";

/// sha256 of the 1214-compatible upstream `encoding/encoding.py` (`_Prompt` span-tracking wrapper,
/// identical prompt text to 1017).
pub const V41_1214_ENCODER_SHA256: &str =
    "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f";

/// A DeepSeek-V4.1 encoder release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Release {
    /// The first V4.1 release (reference/encoding/encoding.py), and the encoder used where a
    /// checkpoint ships none.
    #[default]
    V41,
    /// DeepSeek-V4.1-Flash-1017's encoder (reference/encoding-1017/encoding.py).
    V41_1017,
}

impl Release {
    /// The release whose `encoding/encoding.py` has this sha256, if this port follows it.
    #[must_use]
    pub fn from_sha256(digest: &str) -> Option<Self> {
        match digest {
            V41_ENCODER_SHA256 => Some(Self::V41),
            V41_1017_ENCODER_SHA256 | V41_1214_ENCODER_SHA256 => Some(Self::V41_1017),
            _ => None,
        }
    }

    /// The encoder a checkpoint directory ships in `encoding/encoding.py`, with a line saying
    /// where it came from; the first release when the directory ships none.
    ///
    /// # Errors
    ///
    /// The file cannot be read, or its sha256 is not an encoder this port follows.
    pub fn of_checkpoint(directory: &Path) -> Result<(Self, String), String> {
        let path = directory.join("encoding").join("encoding.py");
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok((
                    Self::V41,
                    format!(
                        "DeepSeek encoder: {} (no encoding/encoding.py in {})",
                        Self::V41.label(),
                        directory.display()
                    ),
                ));
            }
            Err(error) => return Err(format!("{}: {error}", path.display())),
        };
        let digest = format!("{:x}", Sha256::digest(&bytes));
        match Self::from_sha256(&digest) {
            Some(release) => Ok((
                release,
                format!(
                    "DeepSeek encoder: {} ({} sha256 {})",
                    release.label(),
                    path.display(),
                    &digest[..12]
                ),
            )),
            None => Err(format!(
                "{} (sha256 {digest}) is not a DeepSeek encoder this server follows (known: {} \
                 for {}, {} for {}); its prompts would differ from the ones it describes, so \
                 the checkpoint is refused",
                path.display(),
                &V41_ENCODER_SHA256[..12],
                Self::V41.label(),
                &V41_1017_ENCODER_SHA256[..12],
                Self::V41_1017.label(),
            )),
        }
    }

    /// The encoder shipped beside a `tokenizer.json`: [Release::of_checkpoint] of its directory.
    ///
    /// # Errors
    ///
    /// As [Release::of_checkpoint].
    pub fn beside(tokenizer: &Path) -> Result<(Self, String), String> {
        let directory = tokenizer.parent().unwrap_or_else(|| Path::new("."));
        Self::of_checkpoint(directory)
    }

    /// A short name for boot lines and errors.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::V41 => "V4.1",
            Self::V41_1017 => "V4.1-1017",
        }
    }

    /// The effort names this release's encoder accepts, with their budgets.
    #[must_use]
    pub fn effort_names(self) -> &'static [(&'static str, u8)] {
        match self {
            Self::V41 => &[("low", 25), ("high", 50), ("xhigh", 75), ("max", 100)],
            Self::V41_1017 => &[("low", 50), ("high", 75), ("max", 100)],
        }
    }

    /// The budget of an effort name, if this release's encoder has it.
    #[must_use]
    pub fn effort_score(self, name: &str) -> Option<u8> {
        self.effort_names()
            .iter()
            .find(|(known, _)| *known == name)
            .map(|(_, score)| *score)
    }

    /// The budget rendered when a request names no effort ("high" in every release).
    #[must_use]
    pub fn default_effort(self) -> u8 {
        self.effort_score("high").expect("every release names high")
    }

    /// The names an effort may take, for error text: "low, high, xhigh, max".
    #[must_use]
    pub fn effort_list(self) -> String {
        self.effort_names()
            .iter()
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Whether a user message holding only tool results starts a new turn (the first release),
    /// or the turn goes on through the tool calls (1017).
    #[must_use]
    pub(crate) fn tool_results_start_a_turn(self) -> bool {
        self == Self::V41
    }

    /// Whether tool names carry a namespace (`namespace::name`, 1017).
    #[must_use]
    pub(crate) fn namespaced_tools(self) -> bool {
        self == Self::V41_1017
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reference_encoders_hash_to_their_releases() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference");
        for (directory, release) in [
            ("encoding", Release::V41),
            ("encoding-1017", Release::V41_1017),
        ] {
            let bytes = std::fs::read(root.join(directory).join("encoding.py")).expect("encoder");
            let digest = format!("{:x}", Sha256::digest(&bytes));
            assert_eq!(Release::from_sha256(&digest), Some(release), "{directory}");
        }
    }

    #[test]
    fn the_effort_tables_are_each_releases_own() {
        assert_eq!(Release::V41.default_effort(), 50);
        assert_eq!(Release::V41_1017.default_effort(), 75);
        assert_eq!(Release::V41.effort_score("xhigh"), Some(75));
        assert_eq!(Release::V41_1017.effort_score("xhigh"), None);
        assert_eq!(Release::V41_1017.effort_score("low"), Some(50));
    }

    #[test]
    fn a_checkpoint_without_an_encoder_takes_the_first_release_and_an_unknown_one_is_refused() {
        let directory = std::env::temp_dir().join(format!("dsv41-release-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(directory.join("encoding")).expect("mkdir");
        assert_eq!(
            Release::of_checkpoint(&directory.join("none")).map(|(r, _)| r),
            Ok(Release::V41)
        );
        std::fs::write(directory.join("encoding/encoding.py"), b"# edited\n").expect("write");
        let refused = Release::of_checkpoint(&directory).expect_err("unknown encoder");
        assert!(refused.contains("not a DeepSeek encoder"), "{refused}");
        let _ = std::fs::remove_dir_all(&directory);
    }
}
