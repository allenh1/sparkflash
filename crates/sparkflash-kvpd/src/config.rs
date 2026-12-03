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

//! `kvpd.toml`: where the pool listens, who may use it, where it keeps its pages and how much
//! disk and memory it may use.
//!
//! ```toml
//! listen = "127.0.0.1:7424"        # optional; this is the default
//! root = "/var/lib/kvpd"           # sections, slabs and manifests live under here
//! disk_bytes = "400GiB"            # what the disk tier's pages may take, across all models
//! ram_bytes = "32GiB"              # optional; the RAM tier's budget. Absent or 0: no RAM tier
//! slab_bytes = "1GiB"              # optional; size of one slab file
//! durability = "background"        # optional; or "strict": sync before every acknowledgement
//! sync_interval_ms = 1000          # optional; how often the background sync runs
//! secret_file = "/etc/kvpd.secret" # the shared secret consumers must prove (owner-only file)
//! allow = ["192.0.2.10", "192.0.2.0/28"]  # optional; the only addresses that may connect
//! allow_unauthenticated = false    # optional; true lets a non-loopback pool run with no secret
//! ```
//!
//! Sizes are a byte count, or a count with a binary suffix (`KiB`, `MiB`, `GiB`, `TiB`). A key
//! the daemon does not know is refused, not ignored. A pool that listens beyond loopback with
//! no secret is refused too, unless `allow_unauthenticated` says that is meant.

use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::Deserialize;

use crate::store::{DEFAULT_SLAB_BYTES, Durability, StoreOptions};

/// How often the background sync runs unless told otherwise.
pub const DEFAULT_SYNC_INTERVAL_MS: u64 = 1000;

/// One entry of the allow-list: an address, or a network in prefix notation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllowEntry {
    network: IpAddr,
    prefix: u8,
}

impl AllowEntry {
    /// Whether an address is inside this entry.
    #[must_use]
    pub fn contains(&self, addr: IpAddr) -> bool {
        // An IPv4 peer on a dual-stack socket arrives as an IPv4-mapped IPv6 address.
        let addr = match addr {
            IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(addr, IpAddr::V4),
            IpAddr::V4(_) => addr,
        };
        match (self.network, addr) {
            (IpAddr::V4(network), IpAddr::V4(addr)) => {
                let mask = u32::MAX
                    .checked_shl(32 - u32::from(self.prefix))
                    .unwrap_or(0);
                u32::from(network) & mask == u32::from(addr) & mask
            }
            (IpAddr::V6(network), IpAddr::V6(addr)) => {
                let mask = u128::MAX
                    .checked_shl(128 - u32::from(self.prefix))
                    .unwrap_or(0);
                u128::from(network) & mask == u128::from(addr) & mask
            }
            _ => false,
        }
    }
}

impl FromStr for AllowEntry {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let refuse = || format!("{text:?} is not an address or a network like 192.0.2.0/24");
        let (address, prefix) = match text.trim().split_once('/') {
            Some((address, prefix)) => (address, Some(prefix)),
            None => (text.trim(), None),
        };
        let network: IpAddr = address.parse().map_err(|_| refuse())?;
        let width = if network.is_ipv4() { 32 } else { 128 };
        let prefix = match prefix {
            Some(prefix) => prefix
                .parse::<u8>()
                .ok()
                .filter(|bits| *bits <= width)
                .ok_or_else(refuse)?,
            None => width,
        };
        Ok(Self { network, prefix })
    }
}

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

const fn default_sync_interval_ms() -> u64 {
    DEFAULT_SYNC_INTERVAL_MS
}

fn optional_size<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
    size(deserializer)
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
    /// Bytes the disk tier's pages may take, across every model.
    #[serde(deserialize_with = "size")]
    pub disk_bytes: u64,
    /// Bytes the RAM tier's pages may take, across every model. Zero is no RAM tier.
    #[serde(default, deserialize_with = "optional_size")]
    pub ram_bytes: u64,
    /// Bytes in one slab file. A section fixes its slab size when it is created.
    #[serde(default = "default_slab_bytes", deserialize_with = "size")]
    pub slab_bytes: u64,
    /// When acknowledged pages become durable.
    #[serde(default)]
    pub durability: Durability,
    /// Milliseconds between background syncs.
    #[serde(default = "default_sync_interval_ms")]
    pub sync_interval_ms: u64,
    /// File holding the secret a consumer must prove. Readable by its owner only.
    #[serde(default)]
    pub secret_file: Option<PathBuf>,
    /// Addresses and networks that may connect. Empty lets any address try.
    #[serde(default)]
    pub allow: Vec<String>,
    /// Lets a pool listen beyond loopback with no secret. Anything that can reach the port
    /// can then read, delete and plant pages.
    #[serde(default)]
    pub allow_unauthenticated: bool,
}

impl KvpdConfig {
    /// A configuration with the defaults for everything but the root and the budget.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>, disk_bytes: u64) -> Self {
        Self {
            listen: default_listen(),
            root: root.into(),
            disk_bytes,
            ram_bytes: 0,
            slab_bytes: DEFAULT_SLAB_BYTES,
            durability: Durability::default(),
            sync_interval_ms: DEFAULT_SYNC_INTERVAL_MS,
            secret_file: None,
            allow: Vec::new(),
            allow_unauthenticated: false,
        }
    }

    /// What the storage is opened with.
    #[must_use]
    pub const fn store_options(&self) -> StoreOptions {
        StoreOptions {
            disk_bytes: self.disk_bytes,
            ram_bytes: self.ram_bytes,
            slab_bytes: self.slab_bytes,
            durability: self.durability,
        }
    }

    /// The allow-list, parsed.
    ///
    /// # Errors
    /// Returns [ConfigError::Invalid] naming the entry that is not an address or a network.
    pub fn allow_list(&self) -> Result<Vec<AllowEntry>, ConfigError> {
        self.allow
            .iter()
            .map(|entry| {
                entry
                    .parse()
                    .map_err(|message| ConfigError::Invalid(format!("allow: {message}")))
            })
            .collect()
    }

    /// Whether the pool listens on this machine alone.
    #[must_use]
    pub fn listens_on_loopback(&self) -> bool {
        let listen = self.listen.trim();
        if let Ok(addr) = listen.parse::<SocketAddr>() {
            return addr.ip().is_loopback();
        }
        listen
            .rsplit_once(':')
            .is_some_and(|(host, _)| host == "localhost")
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
    /// Returns [ConfigError::Invalid] for an empty root or listen address, a zero size, an
    /// allow-list entry that is not an address or a network, or a pool that would listen
    /// beyond loopback with no secret and without `allow_unauthenticated`.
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
        if self.sync_interval_ms == 0 {
            return Err(ConfigError::Invalid("sync_interval_ms is zero".to_owned()));
        }
        self.allow_list()?;
        if self.secret_file.is_none() && !self.allow_unauthenticated && !self.listens_on_loopback()
        {
            return Err(ConfigError::Invalid(format!(
                "listen = {:?} is beyond this machine and there is no secret_file: anything \
                 that reaches the port could read, delete and plant pages. Set secret_file, or \
                 allow_unauthenticated = true if that is meant",
                self.listen
            )));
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
        assert_eq!(config.ram_bytes, 0);
        assert_eq!(config.durability, Durability::Background);
        let config = KvpdConfig::from_toml(
            "listen = \"0.0.0.0:9000\"\nroot = \"/p\"\ndisk_bytes = 1048576\nslab_bytes = \"1MiB\"\n\
             ram_bytes = \"20GiB\"\ndurability = \"strict\"\nsecret_file = \"/s\"\n\
             allow = [\"192.0.2.10\", \"198.51.100.0/24\"]\n",
        )
        .expect("full configuration");
        assert_eq!(config.listen, "0.0.0.0:9000");
        assert_eq!(config.disk_bytes, 1 << 20);
        assert_eq!(config.slab_bytes, 1 << 20);
        assert_eq!(config.ram_bytes, 20 << 30);
        assert_eq!(config.durability, Durability::Strict);
        assert_eq!(config.allow_list().unwrap().len(), 2);

        let unknown = KvpdConfig::from_toml("root = \"/p\"\ndisk_bytes = 1\nram_pages = 2\n");
        assert!(matches!(unknown, Err(ConfigError::Parse(_))), "{unknown:?}");
        let zero = KvpdConfig::from_toml("root = \"/p\"\ndisk_bytes = 0\n");
        assert!(matches!(zero, Err(ConfigError::Invalid(_))), "{zero:?}");
        let missing = KvpdConfig::from_toml("disk_bytes = 1\n");
        assert!(matches!(missing, Err(ConfigError::Parse(_))), "{missing:?}");
    }

    #[test]
    fn a_pool_beyond_loopback_needs_a_secret_or_says_it_wants_none() {
        let open = "listen = \"0.0.0.0:7424\"\nroot = \"/p\"\ndisk_bytes = 1\n";
        let refused = KvpdConfig::from_toml(open);
        assert!(
            matches!(refused, Err(ConfigError::Invalid(_))),
            "{refused:?}"
        );
        KvpdConfig::from_toml(&format!("{open}allow_unauthenticated = true\n")).unwrap();
        KvpdConfig::from_toml(&format!("{open}secret_file = \"/s\"\n")).unwrap();
        for local in ["127.0.0.1:1", "[::1]:1", "localhost:1"] {
            let text = format!("listen = \"{local}\"\nroot = \"/p\"\ndisk_bytes = 1\n");
            KvpdConfig::from_toml(&text).unwrap();
        }
    }

    #[test]
    fn the_allow_list_takes_addresses_and_networks() {
        let one: AllowEntry = "192.0.2.10".parse().unwrap();
        assert!(one.contains("192.0.2.10".parse().unwrap()));
        assert!(!one.contains("192.0.2.11".parse().unwrap()));
        assert!(one.contains("::ffff:192.0.2.10".parse().unwrap()));
        let net: AllowEntry = "198.51.100.0/24".parse().unwrap();
        assert!(net.contains("198.51.100.77".parse().unwrap()));
        assert!(!net.contains("198.51.101.1".parse().unwrap()));
        let all: AllowEntry = "0.0.0.0/0".parse().unwrap();
        assert!(all.contains("203.0.113.9".parse().unwrap()));
        assert!(!all.contains("2001:db8::1".parse().unwrap()));
        let v6: AllowEntry = "2001:db8::/32".parse().unwrap();
        assert!(v6.contains("2001:db8:1::5".parse().unwrap()));
        assert!("192.0.2.0/33".parse::<AllowEntry>().is_err());
        assert!("pool.example".parse::<AllowEntry>().is_err());
        let bad = KvpdConfig::from_toml("root = \"/p\"\ndisk_bytes = 1\nallow = [\"nope\"]\n");
        assert!(matches!(bad, Err(ConfigError::Invalid(_))), "{bad:?}");
    }
}
