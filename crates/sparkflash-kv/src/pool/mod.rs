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

//! The consumer side of the remote KV pool.
//!
//! A KV pool is spare disk (and, later, spare RAM) on a machine that stays on, offered to the
//! cache as one more tier below NVMe. The daemon that serves it is `kvpd`, in the
//! `sparkflash-kvpd` crate; this module is everything a consumer needs to talk to it:
//!
//! * [uid] names models, pages and payloads;
//! * [wire] is the frame layout both ends speak;
//! * [client] is the connection and the [TierBackend](crate::tier::TierBackend) built on it.
//!
//! The standing property is that the pool can only lose cache hits. It is addressed by hashes
//! of token ids, never by the ids; every payload is checked against a digest on the way out of
//! the pool and again on the way into the consumer; and nothing a decode step does waits on it.
//! The design record is docs/architecture/09-kv-pool.md.

pub mod auth;
pub mod client;
pub mod state;
pub mod uid;
pub mod wire;

pub use auth::AuthKey;
pub use client::{
    DEFAULT_POOL_DISK_PAGES, POOL_ENV, POOL_PAGES_ENV, POOL_SECRET_FILE_ENV, PageUidBook,
    PoolClient, PoolConfig, PoolDiskBackend, PoolSnapshot, PoolTelemetry,
};
pub use state::{PoolStateConfig, PoolStateStore, PoolStateTelemetry, state_sections};
pub use uid::{
    KV_LAYOUT_VERSION, ModelFingerprint, POOL_ID_BYTES, PageDigest, PageUid, UidChain, chain_uids,
};
pub use wire::{PoolStat, PoolTier, PutStatus, batch_pages};
