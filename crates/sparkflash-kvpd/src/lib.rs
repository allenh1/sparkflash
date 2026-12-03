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

//! kvpd: the remote KV cache pool daemon.
//!
//! An always-on machine runs `kvpd` and contributes memory and disk to SparkFlash's KV cache.
//! A consumer (through [PoolClient](sparkflash_kv::pool::PoolClient)) spills cached attention
//! state to it when its own tiers fill, records whole prefixes in it, and reads them back
//! after a restart or a change of model.
//!
//! * [store] is the storage: per-model sections with a RAM tier and a disk tier of fixed-size
//!   slots admitted through a manifest, one budget for each tier across every model.
//! * [server] speaks the wire protocol of [sparkflash_kv::pool::wire] over TCP, one thread a
//!   connection, and runs the background sync.
//! * [config] is `kvpd.toml`.
//!
//! The pool never sees a token id. Pages are named by a hash chain over the prompt
//! ([PageUid](sparkflash_kv::pool::PageUid)) under a model fingerprint, and every payload
//! travels with a digest that is checked on both sides in both directions.
//!
//! The digests catch accidents (a torn write, a failing disk, a slot reused under a reader),
//! not an adversary: the pool cannot tell whether a page's bytes belong to its uid. So a pool
//! that listens beyond its own machine asks every consumer to prove a shared secret
//! ([sparkflash_kv::pool::auth]) and can be told which addresses may connect at all. The link
//! itself is not encrypted, as the node-to-node links of a serving group are not.

pub mod config;
pub mod server;
pub mod store;

pub use config::{
    AllowEntry, ConfigError, DEFAULT_LISTEN, DEFAULT_SYNC_INTERVAL_MS, KvpdConfig, parse_bytes,
};
pub use server::{Server, ServerHandle};
pub use store::{
    DEFAULT_SLAB_BYTES, Durability, MAX_PAGE_BYTES, OpenError, PageBytes, PoolStore, PutPage,
    SECTION_FILE, SLOT_ALIGN, StoreOptions, WAL_FILE, WAL_RECORD_BYTES, WalKind, encode_wal_record,
    section_dir, slab_path,
};
