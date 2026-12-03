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

//! `kvpd.toml`: where the pool listens, where it keeps its pages and how much disk it may use.
//!
//! ```toml
//! listen = "127.0.0.1:7424"      # optional; this is the default
//! root = "/var/lib/kvpd"         # sections, slabs and manifests live under here
//! disk_bytes = "400GiB"          # what the slab files may occupy, across all models
//! slab_bytes = "1GiB"            # optional; size of one slab file
//! ```
//!
//! Sizes are a byte count, or a count with a binary suffix (`KiB`, `MiB`, `GiB`, `TiB`). A key
//! the daemon does not know is refused, not ignored.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::store::DEFAULT_SLAB_BYTES;

/// Where the pool listens when the configuration does not say: loopback only.
pub const DEFAULT_LISTEN: &str = "127.0.0.1:7424";

/// Why a configuration was refused.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The file could not be read.
    #[error("{path}: {source}")]
    Read {
        /// The file.
        path: PathBuf,
        /// What the read reported.
        source: std::io::Error,
    },
    /// The text is not a kvpd configuration.
    #[error("kvpd configuration: {0}")]
    Parse(String),
    /// A value is one the pool cannot run with.
    #[error("kvpd configuration: {0}")]
    Invalid(String),
}

/// Parses a size: a byte count, or a count with a binary suffix.
///
/// # Errors
/// Returns a message naming the accepted forms when the text is neither.
pub fn parse_bytes(text: &str) -> Result<u64, String> {
    let trimmed = text.trim();
    let digits = trimmed.trim_end_matches(|c: char| !c.is_ascii_digit());
    let suffix = trimmed[digits.len()..].trim();
    let shift = match suffix {
        "" | "B" => 0,
        "KiB" => 10,
        "MiB" => 20,
        "GiB" => 30,
        "TiB" => 40,
        _ => {
            return Err(format!(
                "{text:?} is not a size: give a byte count, or a count with KiB, MiB, GiB or TiB"
            ));
        }
    };
    digits
        .trim()
        .parse::<u64>()
        .ok()
        .and_then(|count| count.checked_mul(1u64 << shift))
        .ok_or_else(|| {
            format!(
                "{text:?} is not a size: give a byte count, or a count with KiB, MiB, GiB or TiB"
            )
        })
}

fn size<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Size {
        Count(u64),
        Text(String),
    }
    match Size::deserialize(deserializer)? {
        Size::Count(count) => Ok(count),
        Size::Text(text) => parse_bytes(&text).map_err(serde::de::Error::custom),
    }
}

fn default_listen() -> String {
    DEFAULT_LISTEN.to_owned()
}

const fn default_slab_bytes() -> u64 {
    DEFAULT_SLAB_BYTES
}

/// The daemon's configuration.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvpdConfig {
    /// Address the pool listens on.
    #[serde(default = "default_listen")]
    pub listen: String,
    /// Directory the pool keeps its sections under.
    pub root: PathBuf,
    /// Bytes the slab files may occupy, across every model.
    #[serde(deserialize_with = "size")]
    pub disk_bytes: u64,
    /// Bytes in one slab file. A section fixes its slab size when it is created.
    #[serde(default = "default_slab_bytes", deserialize_with = "size")]
    pub slab_bytes: u64,
}

impl KvpdConfig {
    /// A configuration with the defaults for everything but the root and the budget.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>, disk_bytes: u64) -> Self {
        Self {
            listen: default_listen(),
            root: root.into(),
            disk_bytes,
            slab_bytes: DEFAULT_SLAB_BYTES,
        }
    }

    /// Parses `kvpd.toml` text.
    ///
    /// # Errors
    /// Returns [ConfigError::Parse] for text that is not a configuration (an unknown key
    /// included) and [ConfigError::Invalid] for values the pool cannot run with.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        let config: Self =
            toml::from_str(text).map_err(|error| ConfigError::Parse(error.to_string()))?;
        config.validate()?;
        Ok(config)
    }

    /// Reads and parses a configuration file.
    ///
    /// # Errors
    /// As [KvpdConfig::from_toml], and [ConfigError::Read] when the file cannot be read.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml(&text)
    }

    /// Checks the values.
    ///
    /// # Errors
    /// Returns [ConfigError::Invalid] for an empty root or listen address, or a zero size.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.listen.trim().is_empty() {
            return Err(ConfigError::Invalid("listen is empty".to_owned()));
        }
        if self.root.as_os_str().is_empty() {
            return Err(ConfigError::Invalid("root is empty".to_owned()));
        }
        if self.disk_bytes == 0 {
            return Err(ConfigError::Invalid(
                "disk_bytes is zero: a pool with no disk holds nothing".to_owned(),
            ));
        }
        if self.slab_bytes == 0 {
            return Err(ConfigError::Invalid("slab_bytes is zero".to_owned()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_take_a_count_or_a_binary_suffix_and_nothing_else() {
        assert_eq!(parse_bytes("4096"), Ok(4096));
        assert_eq!(parse_bytes("64MiB"), Ok(64 << 20));
        assert_eq!(parse_bytes(" 400 GiB "), Ok(400 << 30));
        assert_eq!(parse_bytes("2TiB"), Ok(2 << 40));
        assert!(parse_bytes("400GB").is_err(), "decimal units are refused");
        assert!(parse_bytes("GiB").is_err());
        assert!(parse_bytes("-1").is_err());
        assert!(
            parse_bytes("99999999999TiB").is_err(),
            "overflow is refused"
        );
    }

    #[test]
    fn a_configuration_parses_with_defaults_and_refuses_what_it_does_not_know() {
        let config = KvpdConfig::from_toml("root = \"/var/lib/kvpd\"\ndisk_bytes = \"8GiB\"\n")
            .expect("minimal configuration");
        assert_eq!(config.listen, DEFAULT_LISTEN);
        assert_eq!(config.disk_bytes, 8 << 30);
        assert_eq!(config.slab_bytes, DEFAULT_SLAB_BYTES);
        let config = KvpdConfig::from_toml(
            "listen = \"0.0.0.0:9000\"\nroot = \"/p\"\ndisk_bytes = 1048576\nslab_bytes = \"1MiB\"\n",
        )
        .expect("full configuration");
        assert_eq!(config.listen, "0.0.0.0:9000");
        assert_eq!(config.disk_bytes, 1 << 20);
        assert_eq!(config.slab_bytes, 1 << 20);

        let unknown = KvpdConfig::from_toml("root = \"/p\"\ndisk_bytes = 1\nram_bytes = 2\n");
        assert!(matches!(unknown, Err(ConfigError::Parse(_))), "{unknown:?}");
        let zero = KvpdConfig::from_toml("root = \"/p\"\ndisk_bytes = 0\n");
        assert!(matches!(zero, Err(ConfigError::Invalid(_))), "{zero:?}");
        let missing = KvpdConfig::from_toml("disk_bytes = 1\n");
        assert!(matches!(missing, Err(ConfigError::Parse(_))), "{missing:?}");
    }
}
