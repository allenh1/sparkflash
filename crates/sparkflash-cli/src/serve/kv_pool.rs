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

//! The remote KV pool on the serve path (docs/architecture/09-kv-pool.md).
//!
//! `--kv-pool HOST:PORT` (or `SPARKFLASH_POOL`) gives the process a state store
//! ([sparkflash_kv::pool::PoolStateStore]): the tick engine records each conversation's state
//! to the pool when its request ends, spills a lane's state there before another conversation
//! takes the lane, and a prompt that goes on from a state this process no longer holds takes
//! it back instead of forwarding its beginning again.
//!
//! The pool is the engine's, so it serves the arms whose lanes the tick engine owns and whose
//! sequences hand their state out: at TP=1, the Qwen arm with `--fuse-batch`, the shared dense
//! arm and the single-process Dory arm. A serve that was given a pool and opens no such engine
//! is refused (`check_bound`) rather than served without it.
//!
//! A model's states are kept apart by its section ([section]): the arm, the checkpoint's
//! configuration and tokenizer, its weight files' names and sizes, and the operator's
//! `--kv-pool-namespace`. The arm's own layout (what a position's rows are) joins it when the
//! engine binds the store. A build that changes what a model's rows hold changes the layout
//! number in its arm's signature; an operator who wants a clean start changes the namespace.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use sparkflash_kv::pool::{
    ModelFingerprint, POOL_ENV, PoolConfig, PoolStateConfig, PoolStateStore,
};
use sparkflash_model::state::StateUses;

use super::ServeOptions;

/// The pool flags as the operator gave them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPoolOptions {
    /// The pool's address, `host:port`.
    pub addr: String,
    /// The file holding the pool's secret, when it asks for one.
    pub secret_file: Option<String>,
    /// The pages this process may keep in the pool's disk tier, when capped.
    pub pages: Option<String>,
    /// What the pool is used for.
    pub uses: StateUses,
    /// Whether the operator named the uses (`--kv-pool-uses`); else every use the serve has.
    pub uses_named: bool,
    /// Bytes of pages and tails that may wait for the network.
    pub queue_bytes: usize,
    /// The operator's own name for this deployment's states, part of the section.
    pub namespace: String,
    /// Take a state whenever the pool has one, even when fetching it is estimated slower than
    /// forwarding its positions (`--kv-pool-resume always`).
    pub always: bool,
}

/// The largest write queue a flag may ask for: what waits is host memory.
const MAX_QUEUE_MIB: usize = 64 * 1024;

impl KvPoolOptions {
    /// The options the flags name, or `None` with no pool. A pool flag without a pool, an
    /// address that is not `host:port`, a page cap that is not a count, a secret file that
    /// cannot be used or a use that is not one is refused here, before anything loads.
    ///
    /// # Errors
    /// The refusal, naming the flag.
    pub fn from_flags(
        addr: Option<String>,
        secret_file: Option<String>,
        pages: Option<String>,
        uses: Option<&str>,
        queue_mib: Option<usize>,
        namespace: Option<String>,
        resume: Option<&str>,
    ) -> Result<Option<Self>, String> {
        let Some(addr) = addr.filter(|addr| !addr.trim().is_empty()) else {
            let stray: Vec<&str> = [
                (uses.is_some(), "--kv-pool-uses"),
                (queue_mib.is_some(), "--kv-pool-queue-mib"),
                (namespace.is_some(), "--kv-pool-namespace"),
                (resume.is_some(), "--kv-pool-resume"),
            ]
            .into_iter()
            .filter_map(|(given, flag)| given.then_some(flag))
            .collect();
            if !stray.is_empty() {
                return Err(format!(
                    "{} needs --kv-pool HOST:PORT (or {POOL_ENV}): there is no pool to apply it to",
                    stray.join(", ")
                ));
            }
            // A page cap or a secret file with no pool is the client's own refusal.
            PoolConfig::from_values(
                ModelFingerprint([0; 16]),
                None,
                pages.as_deref(),
                secret_file.as_deref(),
            )
            .map_err(|error| error.to_string())?;
            return Ok(None);
        };
        let uses_flag = uses.is_some();
        let uses = StateUses::parse(uses).map_err(|error| format!("--kv-pool-uses: {error}"))?;
        if !(uses.resume || uses.record || uses.spill || uses.fork) {
            return Err("--kv-pool-uses names no use of the pool".to_owned());
        }
        let queue_mib = queue_mib.unwrap_or(sparkflash_kv::pool::state::DEFAULT_QUEUE_BYTES >> 20);
        if queue_mib == 0 || queue_mib > MAX_QUEUE_MIB {
            return Err(format!(
                "--kv-pool-queue-mib {queue_mib} is outside 1..={MAX_QUEUE_MIB}"
            ));
        }
        let always = match resume.map(str::trim) {
            None | Some("faster") => false,
            Some("always") => true,
            Some(other) => {
                return Err(format!(
                    "--kv-pool-resume {other:?} is neither faster (take a state when fetching \
                     it beats forwarding its positions; the default) nor always"
                ));
            }
        };
        let options = Self {
            addr,
            secret_file,
            pages,
            uses,
            uses_named: uses_flag,
            queue_bytes: queue_mib << 20,
            namespace: namespace.unwrap_or_default(),
            always,
        };
        options.config(ModelFingerprint([0; 16]))?;
        Ok(Some(options))
    }

    fn config(&self, section: ModelFingerprint) -> Result<PoolConfig, String> {
        PoolConfig::from_values(
            section,
            Some(&self.addr),
            self.pages.as_deref(),
            self.secret_file.as_deref(),
        )
        .map_err(|error| format!("--kv-pool: {error}"))?
        .ok_or_else(|| "--kv-pool names no pool".to_owned())
    }
}

/// The store this process installed, kept to ask whether an engine bound it.
static STORE: OnceLock<Arc<PoolStateStore>> = OnceLock::new();

/// What names a model's weights besides its configuration: each weight file's name and size,
/// in name order.
fn weights_listing(directory: &Path) -> Result<String, String> {
    let entries = std::fs::read_dir(directory)
        .map_err(|error| format!("{}: {error}", directory.display()))?;
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| format!("{}: {error}", directory.display()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".safetensors") {
            // A snapshot's files are links into the blob store: the size is the blob's.
            let size = std::fs::metadata(entry.path())
                .map_err(|error| format!("{}: {error}", entry.path().display()))?
                .len();
            files.push(format!("{name} {size}"));
        }
    }
    if files.is_empty() {
        return Err(format!(
            "{} holds no safetensors file to name the model's weights by",
            directory.display()
        ));
    }
    files.sort();
    Ok(files.join("\n"))
}

/// The pool section of `arm` serving the checkpoint in `directory` under `namespace`.
///
/// # Errors
/// A checkpoint with no `config.json` or no weight file.
pub fn section(arm: &str, directory: &Path, namespace: &str) -> Result<ModelFingerprint, String> {
    let config = std::fs::read(directory.join("config.json"))
        .map_err(|error| format!("{}: {error}", directory.join("config.json").display()))?;
    // A checkpoint with no tokenizer of its own is named by the rest.
    let tokenizer = std::fs::read(directory.join("tokenizer.json")).unwrap_or_default();
    let detail = format!("{namespace}\n{}", weights_listing(directory)?);
    Ok(ModelFingerprint::of(arm, &config, &tokenizer).derive("serve state", detail.as_bytes()))
}

/// Gives the process its state store when the operator named a pool: call it once the
/// checkpoint is resolved and before the arm starts its engine, which binds the store.
///
/// # Errors
/// A checkpoint that cannot be named, or a second install.
pub(super) fn install(options: &ServeOptions, arm: &str, directory: &Path) -> Result<(), String> {
    let Some(pool) = options.kv_pool.as_ref() else {
        return Ok(());
    };
    let section = section(arm, directory, &pool.namespace)?;
    let mut config = PoolStateConfig::new(pool.config(section)?);
    config.uses = pool.uses;
    config.queue_bytes = pool.queue_bytes;
    config.always = pool.always;
    let store = Arc::new(PoolStateStore::new(config));
    sparkflash_model::state::install(Arc::clone(&store) as Arc<_>)
        .map_err(|error| format!("--kv-pool: {error}"))?;
    eprintln!(
        "sparkflash serve: kv pool {} for {arm}, section {}, {}",
        pool.addr,
        section.to_hex(),
        if pool.secret_file.is_some() {
            "proving a secret"
        } else {
            "no secret"
        }
    );
    let _ = STORE.set(store);
    Ok(())
}

/// [install] for rank 0 of a device group of `world` ranks, whose scheduler keeps every rank's
/// share of its lanes through rank 0. It does not stop a prompt at a fork: a pool given no
/// `--kv-pool-uses` is used for everything else, and one that names fork is refused.
///
/// # Errors
/// A named fork, or [install]'s refusal.
pub(super) fn install_group(
    options: &ServeOptions,
    world: usize,
    directory: &Path,
) -> Result<(), String> {
    let Some(pool) = options.kv_pool.as_ref() else {
        return Ok(());
    };
    if pool.uses.fork {
        if pool.uses_named {
            return Err(
                "--kv-pool-uses names fork, and a device group does not stop a prompt at a fork: \
                 name resume, record and spill only"
                    .to_owned(),
            );
        }
        eprintln!(
            "sparkflash serve: kv pool uses resume, record and spill: a device group does not \
             stop a prompt at a fork"
        );
    }
    let mut options = options.clone();
    if let Some(pool) = options.kv_pool.as_mut() {
        pool.uses.fork = false;
    }
    install(
        &options,
        &format!("base device group of {world}"),
        directory,
    )
}

/// Refuses a serve that was given a pool and started no engine that uses it.
///
/// # Errors
/// The refusal, saying which serves use the pool.
pub(super) fn check_bound(options: &ServeOptions) -> Result<(), String> {
    if options.kv_pool.is_none() || STORE.get().is_some_and(|store| store.is_bound()) {
        return Ok(());
    }
    Err(unused_refusal())
}

/// Why a serve path that never reaches an engine with a state store refuses `--kv-pool`.
pub(super) fn unused_refusal() -> String {
    format!(
        "--kv-pool (or {POOL_ENV}) was given and this serve would not use it. The pool keeps \
         the tick engine's sequence states at TP=1 (the Qwen arm with --fuse-batch and \
         --concurrency of at least 2, the shared dense arm and the single-process Dory arm) and \
         a base device group's (--tp4-rank with --tp4-device). Serve one of those, or drop the \
         pool"
    )
}

#[cfg(test)]
mod tests {
    use sparkflash_kv::pool::POOL_SECRET_FILE_ENV;

    use super::*;

    fn flags(
        addr: Option<&str>,
        uses: Option<&str>,
        queue: Option<usize>,
    ) -> Result<Option<KvPoolOptions>, String> {
        KvPoolOptions::from_flags(addr.map(str::to_owned), None, None, uses, queue, None, None)
    }

    #[test]
    fn a_pool_flag_without_a_pool_is_refused() {
        assert_eq!(flags(None, None, None), Ok(None));
        let error = flags(None, Some("resume"), None).expect_err("no pool");
        assert!(error.contains("--kv-pool-uses needs --kv-pool"), "{error}");
        let error = flags(None, None, Some(64)).expect_err("no pool");
        assert!(error.contains("--kv-pool-queue-mib"), "{error}");
        let error = KvPoolOptions::from_flags(
            None,
            Some("/nowhere".to_owned()),
            None,
            None,
            None,
            None,
            None,
        )
        .expect_err("no pool");
        assert!(error.contains(POOL_SECRET_FILE_ENV), "{error}");
    }

    #[test]
    fn the_flags_name_the_pool_its_uses_and_its_queue() {
        let pool = flags(Some("node1:7424"), Some("resume,spill"), Some(256))
            .expect("the flags")
            .expect("a pool");
        assert_eq!(pool.addr, "node1:7424");
        assert!(pool.uses.resume && pool.uses.spill && !pool.uses.record && !pool.uses.fork);
        assert_eq!(pool.queue_bytes, 256 << 20);
        let all = flags(Some("node1:7424"), None, None)
            .expect("the flags")
            .expect("a pool");
        assert_eq!(all.uses, StateUses::ALL);
        assert_eq!(
            all.queue_bytes,
            sparkflash_kv::pool::state::DEFAULT_QUEUE_BYTES
        );

        assert!(flags(Some("node1"), None, None).is_err());
        assert!(flags(Some("node1:7424"), Some("everything"), None).is_err());
        assert!(flags(Some("node1:7424"), None, Some(0)).is_err());

        let resume = |how| {
            KvPoolOptions::from_flags(
                Some("node1:7424".to_owned()),
                None,
                None,
                None,
                None,
                None,
                how,
            )
        };
        assert!(!resume(None).expect("the flags").expect("a pool").always);
        assert!(
            resume(Some("always"))
                .expect("the flags")
                .expect("a pool")
                .always
        );
        assert!(resume(Some("sometimes")).is_err());
    }

    #[test]
    fn a_section_is_the_arm_the_checkpoint_and_the_namespace() {
        let directory = tempfile::tempdir().expect("a directory");
        let path = directory.path();
        assert!(section("dense", path, "").is_err());
        std::fs::write(path.join("config.json"), b"{\"model_type\":\"toy\"}").expect("config");
        // No weight file names nothing.
        assert!(section("dense", path, "").is_err());
        std::fs::write(path.join("model.safetensors"), [0u8; 64]).expect("weights");
        let base = section("dense", path, "").expect("a section");
        assert_eq!(section("dense", path, "").expect("a section"), base);
        assert_ne!(section("dory", path, "").expect("a section"), base);
        assert_ne!(section("dense", path, "trial").expect("a section"), base);
        std::fs::write(path.join("model.safetensors"), [0u8; 65]).expect("weights");
        assert_ne!(section("dense", path, "").expect("a section"), base);
        std::fs::write(path.join("model.safetensors"), [0u8; 64]).expect("weights");
        std::fs::write(path.join("tokenizer.json"), b"{}").expect("tokenizer");
        assert_ne!(section("dense", path, "").expect("a section"), base);
    }
}
