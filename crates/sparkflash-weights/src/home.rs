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

//! The one place on a node where SparkFlash keeps what every checkout shares.
//!
//! Each checkout keeps its own build, logs and telemetry. The control plane's configuration, the
//! converted rank files and the launch scripts' site file live under one cache directory, so a
//! second checkout of the repository runs against the same environment and the same converted
//! weights, with nothing copied:
//!
//! ```text
//! ~/.cache/sparkflash/sparkflash.toml           the control plane's configuration
//! ~/.cache/sparkflash/site.env                  the launch scripts' site settings
//! ~/.cache/sparkflash/converted/<scope>/        one checkpoint's rank-R-of-W.bin files
//! ```
//!
//! The path is spelled with `~` so the configuration names the same place on every node, and each
//! node expands it against its own home ([expand_home]).

use std::path::{Path, PathBuf};

/// The shared directory, as the configuration spells it for every node.
pub const CACHE_DIR: &str = "~/.cache/sparkflash";

/// The control plane's configuration under [CACHE_DIR].
pub const CONFIG_FILE: &str = "~/.cache/sparkflash/sparkflash.toml";

/// The root of the converted rank files under [CACHE_DIR]; each checkpoint gets its own child
/// ([converted_scope]).
pub const CONVERTED_DIR: &str = "~/.cache/sparkflash/converted";

/// `path` with a leading `~` or `~/` replaced by `$HOME`; anything else unchanged.
#[must_use]
pub fn expand_home(path: &str) -> PathBuf {
    let home = || std::env::var_os("HOME").map(PathBuf::from);
    if path == "~" {
        return home().unwrap_or_else(|| PathBuf::from(path));
    }
    match (path.strip_prefix("~/"), home()) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(path),
    }
}

/// The converted directory for one checkpoint: `name`, then `--` and a hash of the resolved
/// checkpoint path, unless `name` already ends in that marker.
///
/// `name` is the hub folder (`models--org--repo`) for a hub model, otherwise a sanitized name for
/// the checkpoint. Hashing the resolved path gives a re-download, another revision or a
/// same-named explicit checkpoint its own directory, so one checkpoint never silently reads
/// another's rank files.
#[must_use]
pub fn converted_scope(name: &str, checkpoint: &Path) -> String {
    let mut scope = sanitize_scope(name);
    if scope.is_empty() {
        scope.push_str("model");
    }
    let marker = short_hash(&checkpoint.to_string_lossy());
    let suffix = format!("--{marker}");
    if !scope
        .to_ascii_lowercase()
        .ends_with(&suffix.to_ascii_lowercase())
    {
        scope.push_str(&suffix);
    }
    scope
}

/// This node's converted directory for `checkpoint` (named `name`, as [converted_scope] takes it):
/// [CONVERTED_DIR] expanded, then the scope of the checkpoint's absolute path. `sparkflash
/// convert` writes here when no `--output-dir` names another, where the console looks for it.
#[must_use]
pub fn converted_dir(name: &str, checkpoint: &Path) -> PathBuf {
    let checkpoint = std::path::absolute(checkpoint).unwrap_or_else(|_| checkpoint.to_path_buf());
    expand_home(CONVERTED_DIR).join(converted_scope(name, &checkpoint))
}

/// The converted directory a checkpoint gets when nothing names another: [converted_dir] of the
/// hub folder (`models--org--repo`) for a hub snapshot, else of the checkpoint directory's own
/// name. `sparkflash convert` writes here when no `--output-dir` names another, and a serve that
/// names no converted directory looks here ([ConvertedHome::resolve]), so the two meet without
/// a setting. A hub cache is never written into: the home is under [CONVERTED_DIR].
#[must_use]
pub fn default_converted_dir(checkpoint: &Path) -> PathBuf {
    let own_name = checkpoint.file_name().map_or_else(
        || "checkpoint".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let parent = checkpoint.parent();
    let name = match parent
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
    {
        // A hub snapshot: name the home after models--org--repo, not the revision hash.
        Some("snapshots") => parent
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .map_or(own_name, |name| name.to_string_lossy().into_owned()),
        _ => own_name,
    };
    converted_dir(&name, checkpoint)
}

/// Where a served checkpoint's converted rank files are looked for (doc 11 W6c): the one answer
/// the rank load and the paged tables both take, from `runtime.converted_dir`
/// (`SPARKFLASH_CONVERTED_DIR`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConvertedHome {
    /// A directory the profile names (`~` expanded). Its rank file must be there: a named home
    /// without one is refused, never quietly streamed past.
    Named(PathBuf),
    /// Nothing named one: the checkpoint's [default_converted_dir], used when it holds the file.
    Default(PathBuf),
    /// Named as the empty string: serve from the checkpoint, reading no rank file and no local
    /// table copy.
    Checkpoint,
}

impl ConvertedHome {
    /// The home `named` (the profile's `runtime.converted_dir`) gives `checkpoint`: `Some("")`
    /// serves from the checkpoint, `Some(dir)` names `dir`, and `None` is the default home.
    #[must_use]
    pub fn resolve(named: Option<&str>, checkpoint: &Path) -> Self {
        match named {
            Some("") => Self::Checkpoint,
            Some(dir) => Self::Named(expand_home(dir)),
            None => Self::Default(default_converted_dir(checkpoint)),
        }
    }

    /// The directory looked in, unless the checkpoint is served as it is.
    #[must_use]
    pub fn dir(&self) -> Option<&Path> {
        match self {
            Self::Named(dir) | Self::Default(dir) => Some(dir),
            Self::Checkpoint => None,
        }
    }
}

/// `value` kept to `[A-Za-z0-9._-]`, every other run of characters one `-`, with no leading or
/// trailing `-` or `.`.
#[must_use]
pub fn sanitize_scope(value: &str) -> String {
    let mut result = String::with_capacity(value.len());
    let mut last_was_dash = false;
    for character in value.trim().chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-') {
            result.push(character);
            last_was_dash = false;
        } else if !last_was_dash {
            result.push('-');
            last_was_dash = true;
        }
    }
    result.trim_matches(['-', '.']).to_owned()
}

/// The 16-hex-digit marker of a checkpoint path. The directories already on the nodes carry this
/// exact spelling, so the hash must not change: SipHash-1-3 with keys (0, 0) over the path's bytes
/// then 0xff, the stream std's `DefaultHasher` hashed a `str` with when those directories were
/// named. It is spelled out here, pinned by the tests, so a toolchain that changes
/// `DefaultHasher` cannot move it. A description's fingerprint is the same hash over its text
/// (doc 11 S4, `sparkflash_model::layout::Layout::description_fingerprint`).
#[must_use]
pub fn short_hash(value: &str) -> String {
    let mut bytes = value.as_bytes().to_vec();
    bytes.push(0xff);
    format!("{:016x}", sip13_zero_keys(&bytes))
}

/// SipHash-1-3 (one compression round, three finalization rounds) with both keys zero, after
/// Aumasson and Bernstein, "SipHash: a fast short-input PRF" (2012).
fn sip13_zero_keys(bytes: &[u8]) -> u64 {
    fn round(v: &mut [u64; 4]) {
        v[0] = v[0].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(13) ^ v[0];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(17) ^ v[2];
        v[2] = v[2].rotate_left(32);
    }
    let mut v = [
        0x736f_6d65_7073_6575_u64,
        0x646f_7261_6e64_6f6d,
        0x6c79_6765_6e65_7261,
        0x7465_6462_7974_6573,
    ];
    let chunks = bytes.chunks_exact(8);
    let tail = chunks.remainder();
    for chunk in chunks {
        let word = u64::from_le_bytes(chunk.try_into().expect("an 8-byte chunk"));
        v[3] ^= word;
        round(&mut v);
        v[0] ^= word;
    }
    let mut last = (bytes.len() as u64) << 56;
    for (index, &byte) in tail.iter().enumerate() {
        last |= u64::from(byte) << (8 * index);
    }
    v[3] ^= last;
    round(&mut v);
    v[0] ^= last;
    v[2] ^= 0xff;
    for _ in 0..3 {
        round(&mut v);
    }
    v[0] ^ v[1] ^ v[2] ^ v[3]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scope_keeps_the_marker_the_nodes_already_hold() {
        // A placeholder home; the marker of this spelling is pinned so the hash cannot drift.
        let checkpoint =
            Path::new("/home/user/.cache/huggingface/hub/models--org--repo/snapshots/abc");
        let scope = converted_scope("models--org--repo", checkpoint);
        assert_eq!(scope, "models--org--repo--a3f6a048c45671bf");
        assert_eq!(short_hash(""), "30406ea523c53def");
        assert_eq!(short_hash("a"), "719b50b9a4f0e9f3");
        assert_eq!(
            converted_scope(&scope, checkpoint),
            scope,
            "a marked name is not marked again"
        );
        assert_eq!(
            converted_scope("", checkpoint).split("--").next(),
            Some("model")
        );
        assert_eq!(sanitize_scope(" a/b c "), "a-b-c");
    }

    /// The marker is SipHash-1-3 over the bytes then 0xff; checked against literals, never against
    /// `DefaultHasher`, so only a change here can fail it.
    #[test]
    fn the_marker_is_sip13_zero_keys_over_the_bytes_then_0xff() {
        for (value, marker) in [
            ("", "30406ea523c53def"),
            ("a", "719b50b9a4f0e9f3"),
            (
                "/home/user/.cache/huggingface/hub/models--org--repo/snapshots/abc",
                "a3f6a048c45671bf",
            ),
        ] {
            assert_eq!(short_hash(value), marker, "{value:?}");
        }
        // Every tail length (0 to 17 bytes), as DefaultHasher hashed each prefix on rustc 1.99.
        let markers = [
            "30406ea523c53def",
            "fc6647014fb554e5",
            "feb1fdde74b8c8ec",
            "9ec937f6301349ea",
            "a2ac2dbeb0cf80e4",
            "d8c42706cb713c73",
            "6e484d505bd4e675",
            "73aba660808c83e2",
            "5afa6202e1213f4d",
            "4ac3a8f2cb7e217a",
            "3a4f0b804ace0c65",
            "fffb5854410a89b3",
            "362e9502c75547df",
            "67757398ce42914d",
            "1b54e376823f8f17",
            "8283e94c24e84630",
            "3cdd3ee8e7c8d0cb",
            "f05ad6944b328100",
        ];
        for (length, marker) in markers.into_iter().enumerate() {
            assert_eq!(
                short_hash(&"0123456789abcdefg"[..length]),
                marker,
                "{length}"
            );
        }
    }

    #[test]
    fn the_converted_home_resolves_named_default_and_opt_out() {
        let snapshot =
            Path::new("/home/user/.cache/huggingface/hub/models--org--repo/snapshots/abc");
        assert_eq!(
            ConvertedHome::resolve(Some(""), snapshot),
            ConvertedHome::Checkpoint
        );
        assert_eq!(ConvertedHome::Checkpoint.dir(), None);
        let home = expand_home("~");
        assert_eq!(
            ConvertedHome::resolve(Some("~/x"), snapshot),
            ConvertedHome::Named(home.join("x"))
        );
        assert_eq!(
            ConvertedHome::resolve(Some("/data/conv"), snapshot),
            ConvertedHome::Named(PathBuf::from("/data/conv"))
        );
        let default = default_converted_dir(snapshot);
        assert_eq!(default, converted_dir("models--org--repo", snapshot));
        assert_eq!(
            default.file_name().and_then(|name| name.to_str()),
            Some("models--org--repo--a3f6a048c45671bf")
        );
        assert_eq!(
            ConvertedHome::resolve(None, snapshot),
            ConvertedHome::Default(default)
        );
        // A checkpoint outside a hub cache is named after its own directory.
        let local = Path::new("/data/My Model");
        assert_eq!(
            default_converted_dir(local),
            converted_dir("My Model", local)
        );
        assert!(
            default_converted_dir(local)
                .to_string_lossy()
                .contains("/My-Model--")
        );
    }

    #[test]
    fn the_shared_paths_sit_under_one_directory() {
        for path in [CONFIG_FILE, CONVERTED_DIR] {
            assert!(path.starts_with(CACHE_DIR), "{path}");
        }
        assert!(expand_home(CACHE_DIR).is_absolute() || std::env::var_os("HOME").is_none());
    }
}
