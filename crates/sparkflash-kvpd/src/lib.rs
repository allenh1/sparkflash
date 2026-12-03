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
//! An always-on machine runs `kvpd` and contributes disk to SparkFlash's KV cache. A consumer
//! (a serving node's [KvCache](sparkflash_kv::KvCache), through
//! [PoolClient](sparkflash_kv::pool::PoolClient)) spills global-KV pages to it when its own
//! tiers fill, records whole prefixes in it, and reads them back after a restart.
//!
//! * [store] is the disk tier: per-model sections of fixed-size slots, admitted through a
//!   manifest WAL, so an acknowledged page survives a crash and nothing else is ever served.
//! * [server] speaks the wire protocol of [sparkflash_kv::pool::wire] over TCP, one thread a
//!   connection.
//! * [config] is `kvpd.toml`.
//!
//! The pool never sees a token id. Pages are named by a hash chain over the prompt
//! ([PageUid](sparkflash_kv::pool::PageUid)) under a model fingerprint, and every payload
//! travels with a digest that is checked on both sides in both directions.
//!
//! The listener is unauthenticated and unencrypted, as the node-to-node links of a serving
//! group are. It binds to loopback unless told otherwise; bind it to a trusted network only.
//! The digests catch accidents (a torn write, a failing disk, a slot reused under a reader),
//! not an adversary: a pool that wanted to could send any bytes with a digest to match. A
//! consumer trusts the pool it is pointed at exactly as far as it trusts its own disk.

pub mod config;
pub mod server;
pub mod store;

pub use config::{ConfigError, DEFAULT_LISTEN, KvpdConfig, parse_bytes};
pub use server::{Server, ServerHandle};
pub use store::{
    DEFAULT_SLAB_BYTES, MAX_PAGE_BYTES, OpenError, PoolStore, PutPage, SECTION_FILE, WAL_FILE,
    WAL_RECORD_BYTES, WalKind, encode_wal_record, section_dir, slab_path,
};
