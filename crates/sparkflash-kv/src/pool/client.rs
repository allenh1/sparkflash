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

//! The consumer's end of the pool: one blocking connection, and the tier built on it.
//!
//! [PoolClient] owns the connection. It connects when first used, exchanges nonces and says
//! [Op::Hello] on every connection (proving the pool's secret when it has one, and checking
//! the pool's proof in return), and treats any failure as the pool being away: the stream is dropped, the tier
//! is marked degraded, and calls fail fast until [PoolConfig::retry_interval] has passed, so a
//! pool that is down costs one connect attempt an interval rather than one per page. A request
//! that fails on a connection that was already open is retried once on a fresh one, which is
//! safe because every operation is idempotent per uid.
//!
//! The one failure that is not "away" is a refusal: a pool that holds the section under another
//! page size or layout version answers [Status::GeometryMismatch], and the client refuses to
//! use it ([KvError::PoolRefused]). The client checks the pool's reply the same way, so a
//! disagreement is refused on both sides.
//!
//! [PoolDiskBackend] is the pool's disk tier as a [TierBackend]. The store names pages by
//! [PageId] and the pool by [PageUid], so the backend reads the uid from the [PageUidBook] its
//! cache fills in as it writes pages.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, Read};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use super::auth::{AUTH_BYTES, AuthKey, nonce, proofs_match};
use super::uid::{KV_LAYOUT_VERSION, ModelFingerprint, POOL_ID_BYTES, PageDigest, PageUid};
use super::wire::{
    FrameHeader, HEADER_BYTES, Hello, HelloReply, MAX_PROBE_UIDS, Op, PROTOCOL_VERSION, PoolStat,
    PoolTier, PutStatus, Status, batch_pages, read_frame, write_frame,
};
use crate::error::KvError;
use crate::layout::PageId;
use crate::tier::{ReplayGuard, Tier, TierBackend};

/// Environment variable that names the pool, as `host:port`.
pub const POOL_ENV: &str = "SPARKFLASH_POOL";

/// Environment variable that caps the pages this consumer keeps in the pool's disk tier.
pub const POOL_PAGES_ENV: &str = "SPARKFLASH_POOL_PAGES";

/// Environment variable that names the file holding the pool's secret.
pub const POOL_SECRET_FILE_ENV: &str = "SPARKFLASH_POOL_SECRET_FILE";

/// Pages a consumer may keep in the pool's disk tier unless told otherwise: 512 GiB of
/// 56,960-byte pages, the worked example the tier was sized against.
pub const DEFAULT_POOL_DISK_PAGES: u64 = (512u64 << 30) / 56_960;

/// Where the pool is and how patiently to talk to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolConfig {
    /// The pool's address, `host:port`.
    pub addr: String,
    /// The model whose section this consumer uses.
    pub fingerprint: ModelFingerprint,
    /// Pages this consumer may keep in the pool's disk tier.
    pub disk_pages: u64,
    /// The key derived from the pool's secret. A consumer that has one talks only to a pool
    /// that proves the same secret.
    pub secret: Option<AuthKey>,
    /// The pool tier a spill is sent to. A pool with no RAM tier stores it on disk.
    pub spill_tier: PoolTier,
    /// Longest wait for a connection.
    pub connect_timeout: Duration,
    /// Longest wait for one read or write on the connection.
    pub io_timeout: Duration,
    /// How long calls fail fast after the pool was found away.
    pub retry_interval: Duration,
}

impl PoolConfig {
    /// A configuration with the default patience.
    #[must_use]
    pub fn new(addr: impl Into<String>, fingerprint: ModelFingerprint) -> Self {
        Self {
            addr: addr.into(),
            fingerprint,
            disk_pages: DEFAULT_POOL_DISK_PAGES,
            secret: None,
            spill_tier: PoolTier::Ram,
            connect_timeout: Duration::from_secs(2),
            io_timeout: Duration::from_secs(30),
            retry_interval: Duration::from_secs(5),
        }
    }

    /// Reads the pool from the environment: [POOL_ENV] names it, [POOL_PAGES_ENV] caps it and
    /// [POOL_SECRET_FILE_ENV] names the file with its secret.
    ///
    /// Returns `None` when [POOL_ENV] is unset or empty, which is a cache with no pool.
    ///
    /// # Errors
    /// Returns [KvError::PoolRefused] when a variable is set to something unusable. A pool
    /// that was asked for and cannot be configured is refused, not silently left out.
    pub fn from_env(fingerprint: ModelFingerprint) -> Result<Option<Self>, KvError> {
        let addr = std::env::var(POOL_ENV).ok();
        let pages = std::env::var(POOL_PAGES_ENV).ok();
        let secret_file = std::env::var(POOL_SECRET_FILE_ENV).ok();
        Self::from_values(
            fingerprint,
            addr.as_deref(),
            pages.as_deref(),
            secret_file.as_deref(),
        )
    }

    /// [PoolConfig::from_env] over values already read, so the parsing can be tested without
    /// touching the process environment.
    ///
    /// # Errors
    /// As [PoolConfig::from_env].
    pub fn from_values(
        fingerprint: ModelFingerprint,
        addr: Option<&str>,
        pages: Option<&str>,
        secret_file: Option<&str>,
    ) -> Result<Option<Self>, KvError> {
        let addr = addr.map(str::trim).filter(|value| !value.is_empty());
        let pages = pages.map(str::trim).filter(|value| !value.is_empty());
        let secret_file = secret_file.map(str::trim).filter(|value| !value.is_empty());
        let Some(addr) = addr else {
            if pages.is_some() {
                return Err(KvError::PoolRefused(format!(
                    "{POOL_PAGES_ENV} is set but {POOL_ENV} is not: there is no pool to cap"
                )));
            }
            if secret_file.is_some() {
                return Err(KvError::PoolRefused(format!(
                    "{POOL_SECRET_FILE_ENV} is set but {POOL_ENV} is not: there is no pool \
                     to prove it to"
                )));
            }
            return Ok(None);
        };
        let port_ok = addr
            .rsplit_once(':')
            .is_some_and(|(host, port)| !host.is_empty() && port.parse::<u16>().is_ok());
        if !port_ok {
            return Err(KvError::PoolRefused(format!(
                "{POOL_ENV}={addr:?} is not host:port"
            )));
        }
        let mut config = Self::new(addr, fingerprint);
        if let Some(pages) = pages {
            config.disk_pages = pages
                .parse::<u64>()
                .ok()
                .filter(|count| *count > 0)
                .ok_or_else(|| {
                    KvError::PoolRefused(format!(
                        "{POOL_PAGES_ENV}={pages:?} is not a positive page count"
                    ))
                })?;
        }
        if let Some(path) = secret_file {
            config.secret = Some(AuthKey::from_file(std::path::Path::new(path)).map_err(
                |error| KvError::PoolRefused(format!("{POOL_SECRET_FILE_ENV}: {error}")),
            )?);
        }
        Ok(Some(config))
    }
}

/// Counters for one consumer's use of the pool.
#[derive(Debug, Default)]
pub struct PoolTelemetry {
    /// Pages sent to the pool and stored there.
    pub puts: AtomicU64,
    /// Pages sent that the pool already held.
    pub put_dedups: AtomicU64,
    /// Pages the pool would not take (full, or a digest it did not accept).
    pub put_refusals: AtomicU64,
    /// Pages asked for.
    pub gets: AtomicU64,
    /// Pages received whole.
    pub get_hits: AtomicU64,
    /// Pages the pool did not have.
    pub get_misses: AtomicU64,
    /// Pages received whose bytes did not match their digest. Each is treated as a miss and the
    /// pool is told to drop it.
    pub digest_mismatches: AtomicU64,
    /// Uids probed.
    pub probes: AtomicU64,
    /// Requests that failed because the pool was away or the connection broke.
    pub failures: AtomicU64,
    /// Connections opened.
    pub connects: AtomicU64,
    /// Payload bytes sent.
    pub bytes_sent: AtomicU64,
    /// Payload bytes received.
    pub bytes_received: AtomicU64,
    /// Whether the last request found the pool away.
    pub degraded: AtomicBool,
    /// Bytes the pool's RAM tier may use, as it said at the last hello.
    pub ram_capacity_bytes: AtomicU64,
}

/// Point-in-time copy of [PoolTelemetry].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolSnapshot {
    /// See [PoolTelemetry::puts].
    pub puts: u64,
    /// See [PoolTelemetry::put_dedups].
    pub put_dedups: u64,
    /// See [PoolTelemetry::put_refusals].
    pub put_refusals: u64,
    /// See [PoolTelemetry::gets].
    pub gets: u64,
    /// See [PoolTelemetry::get_hits].
    pub get_hits: u64,
    /// See [PoolTelemetry::get_misses].
    pub get_misses: u64,
    /// See [PoolTelemetry::digest_mismatches].
    pub digest_mismatches: u64,
    /// See [PoolTelemetry::probes].
    pub probes: u64,
    /// See [PoolTelemetry::failures].
    pub failures: u64,
    /// See [PoolTelemetry::connects].
    pub connects: u64,
    /// See [PoolTelemetry::bytes_sent].
    pub bytes_sent: u64,
    /// See [PoolTelemetry::bytes_received].
    pub bytes_received: u64,
    /// See [PoolTelemetry::degraded].
    pub degraded: bool,
}

impl PoolTelemetry {
    /// Reads every counter once.
    #[must_use]
    pub fn snapshot(&self) -> PoolSnapshot {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        PoolSnapshot {
            puts: load(&self.puts),
            put_dedups: load(&self.put_dedups),
            put_refusals: load(&self.put_refusals),
            gets: load(&self.gets),
            get_hits: load(&self.get_hits),
            get_misses: load(&self.get_misses),
            digest_mismatches: load(&self.digest_mismatches),
            probes: load(&self.probes),
            failures: load(&self.failures),
            connects: load(&self.connects),
            bytes_sent: load(&self.bytes_sent),
            bytes_received: load(&self.bytes_received),
            degraded: self.degraded.load(Ordering::Relaxed),
        }
    }
}

struct Connection {
    stream: Option<TcpStream>,
    next_request: u32,
    /// Calls fail fast until this moment after the pool was found away.
    retry_at: Option<Instant>,
}

/// A consumer's connection to the pool.
pub struct PoolClient {
    config: PoolConfig,
    page_bytes: usize,
    connection: Mutex<Connection>,
    telemetry: Arc<PoolTelemetry>,
}

impl std::fmt::Debug for PoolClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolClient")
            .field("addr", &self.config.addr)
            .field("fingerprint", &self.config.fingerprint.to_hex())
            .field("page_bytes", &self.page_bytes)
            .finish_non_exhaustive()
    }
}

fn add(counter: &AtomicU64, amount: u64) {
    counter.fetch_add(amount, Ordering::Relaxed);
}

/// The next request id off a connection's counter, which skips 0.
fn next_request(counter: &mut u32) -> u32 {
    let id = *counter;
    *counter = counter.wrapping_add(1).max(1);
    id
}

/// Get requests one connection keeps in flight, so the pool reads the next while this side
/// takes in the last.
pub const GET_PIPELINE: usize = 2;

/// The most bytes one pipelined get asks for.
pub const GET_FRAME_BYTES: usize = 16 << 20;

/// Pages a pipelined get asks for at once.
fn get_batch(page_bytes: usize) -> usize {
    (GET_FRAME_BYTES / (1 + POOL_ID_BYTES + page_bytes)).clamp(1, batch_pages(page_bytes))
}

impl PoolClient {
    /// Builds a client. Nothing is sent until the first request.
    #[must_use]
    pub fn new(config: PoolConfig, page_bytes: usize) -> Self {
        Self {
            config,
            page_bytes,
            connection: Mutex::new(Connection {
                stream: None,
                next_request: 1,
                retry_at: None,
            }),
            telemetry: Arc::new(PoolTelemetry::default()),
        }
    }

    /// The configuration this client was built with.
    #[must_use]
    pub const fn config(&self) -> &PoolConfig {
        &self.config
    }

    /// Bytes in one page of this client's section.
    #[must_use]
    pub const fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// This client's counters.
    #[must_use]
    pub fn telemetry(&self) -> &Arc<PoolTelemetry> {
        &self.telemetry
    }

    /// Whether the last request found the pool away.
    #[must_use]
    pub fn is_degraded(&self) -> bool {
        self.telemetry.degraded.load(Ordering::Relaxed)
    }

    fn away(&self, reason: impl std::fmt::Display) -> KvError {
        KvError::PoolUnavailable {
            addr: self.config.addr.clone(),
            reason: reason.to_string(),
        }
    }

    /// Opens a connection and agrees the section's geometry on it.
    fn connect(&self) -> Result<TcpStream, KvError> {
        let mut last = io::Error::new(io::ErrorKind::NotFound, "the address resolved to nothing");
        let mut stream = None;
        for addr in self
            .config
            .addr
            .to_socket_addrs()
            .map_err(|error| self.away(error))?
        {
            match TcpStream::connect_timeout(&addr, self.config.connect_timeout) {
                Ok(open) => {
                    stream = Some(open);
                    break;
                }
                Err(error) => last = error,
            }
        }
        let mut stream = stream.ok_or_else(|| self.away(last))?;
        stream
            .set_nodelay(true)
            .and_then(|()| stream.set_read_timeout(Some(self.config.io_timeout)))
            .and_then(|()| stream.set_write_timeout(Some(self.config.io_timeout)))
            .map_err(|error| self.away(error))?;
        add(&self.telemetry.connects, 1);

        let page_bytes = u32::try_from(self.page_bytes).map_err(|_| {
            KvError::PoolRefused(format!(
                "a {}-byte page does not fit the pool's protocol",
                self.page_bytes
            ))
        })?;
        let hello = Hello {
            protocol_version: PROTOCOL_VERSION,
            layout_version: KV_LAYOUT_VERSION,
            page_bytes,
        }
        .encode();
        let fingerprint = self.config.fingerprint;

        // Nonces first. The pool says whether it asks for a secret; a consumer that was given
        // one talks only to a pool that asks, since only that pool can prove it back.
        let ours = nonce().map_err(|error| self.away(error))?;
        write_frame(
            &mut stream,
            Op::Challenge,
            Status::Ok,
            0,
            fingerprint,
            &[&ours],
        )
        .map_err(|error| self.away(error))?;
        let (header, body) = read_frame(&mut stream).map_err(|error| self.away(error))?;
        if header.status != Status::Ok || body.len() != AUTH_BYTES + 1 {
            return Err(KvError::PoolRefused(format!(
                "the pool at {} did not answer the challenge ({:?}): {}",
                self.config.addr,
                header.status,
                String::from_utf8_lossy(&body)
            )));
        }
        let theirs: [u8; AUTH_BYTES] = body[..AUTH_BYTES].try_into().expect("length checked");
        let asked = body[AUTH_BYTES] == 1;
        if self.config.secret.is_some() && !asked {
            return Err(KvError::PoolRefused(format!(
                "this consumer was given a pool secret and the pool at {} asks for none: it is \
                 not the pool the secret belongs to",
                self.config.addr
            )));
        }
        let proof = self
            .config
            .secret
            .as_ref()
            .map_or([0u8; AUTH_BYTES], |key| {
                key.client_proof(&ours, &theirs, fingerprint, &hello)
            });
        write_frame(
            &mut stream,
            Op::Hello,
            Status::Ok,
            0,
            fingerprint,
            &[&hello, &proof],
        )
        .map_err(|error| self.away(error))?;
        let (header, body) = read_frame(&mut stream).map_err(|error| self.away(error))?;
        match header.status {
            Status::Ok => {}
            Status::GeometryMismatch => {
                let held = Hello::decode(&body).map_err(|error| self.away(error))?;
                return Err(KvError::PoolRefused(format!(
                    "the pool at {} holds section {} with {}-byte pages at layout version {}, \
                     and this consumer declares {}-byte pages at layout version {}",
                    self.config.addr,
                    self.config.fingerprint.to_hex(),
                    held.page_bytes,
                    held.layout_version,
                    self.page_bytes,
                    KV_LAYOUT_VERSION
                )));
            }
            Status::Unauthorized => {
                return Err(KvError::PoolRefused(format!(
                    "the pool at {} asks for a secret this consumer did not prove; set \
                     {POOL_SECRET_FILE_ENV} (or --kv-pool-secret-file) to the pool's secret file",
                    self.config.addr
                )));
            }
            other => {
                return Err(KvError::PoolRefused(format!(
                    "the pool at {} refused the hello ({other:?}): {}",
                    self.config.addr,
                    String::from_utf8_lossy(&body)
                )));
            }
        }
        if body.len() != HelloReply::BYTES + AUTH_BYTES {
            return Err(self.malformed("hello"));
        }
        let (body, answer) = body.split_at(HelloReply::BYTES);
        if let Some(key) = &self.config.secret {
            let answer: [u8; AUTH_BYTES] = answer.try_into().expect("length checked");
            let expected = key.server_proof(&ours, &theirs, fingerprint, &hello);
            if !proofs_match(&answer, &expected) {
                return Err(KvError::PoolRefused(format!(
                    "the pool at {} did not prove the secret this consumer was given",
                    self.config.addr
                )));
            }
        }
        let reply = HelloReply::decode(body).map_err(|error| self.away(error))?;
        // The consumer's own check: a pool that answers Ok for another geometry is refused here.
        if reply.page_bytes != page_bytes || reply.protocol_version != PROTOCOL_VERSION {
            return Err(KvError::PoolRefused(format!(
                "the pool at {} answered with {}-byte pages at protocol version {}, and this \
                 consumer uses {}-byte pages at protocol version {PROTOCOL_VERSION}",
                self.config.addr, reply.page_bytes, reply.protocol_version, self.page_bytes
            )));
        }
        self.telemetry
            .ram_capacity_bytes
            .store(reply.ram_capacity_bytes, Ordering::Relaxed);
        Ok(stream)
    }

    /// One request and its response on an open stream.
    fn round_trip(
        &self,
        stream: &mut TcpStream,
        request_id: u32,
        op: Op,
        body: &[&[u8]],
    ) -> io::Result<(Status, Vec<u8>)> {
        write_frame(
            stream,
            op,
            Status::Ok,
            request_id,
            self.config.fingerprint,
            body,
        )?;
        let (header, reply) = read_frame(stream)?;
        if header.op != op || header.request_id != request_id {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the pool answered a different request",
            ));
        }
        Ok((header.status, reply))
    }

    /// Runs `talk` on the connection, connecting first when needed. `talk` is handed the open
    /// stream and the connection's request counter. An I/O error from it is the pool being away:
    /// a stream left from an earlier request may have gone stale, so a failure on one earns one
    /// fresh connection, and a failure on a fresh connection is the pool being away. A
    /// [KvError] it returns is what the pool answered; the stream is dropped after one, since
    /// a refusal partway through pipelined requests leaves their replies unread on it.
    fn converse<T>(
        &self,
        mut talk: impl FnMut(&mut TcpStream, &mut u32) -> io::Result<Result<T, KvError>>,
    ) -> Result<T, KvError> {
        let mut connection = self.connection.lock();
        if let Some(retry_at) = connection.retry_at {
            if Instant::now() < retry_at {
                add(&self.telemetry.failures, 1);
                return Err(self.away("the pool was away moments ago; not retrying yet"));
            }
            connection.retry_at = None;
        }
        let mut attempts = if connection.stream.is_some() { 2 } else { 1 };
        loop {
            attempts -= 1;
            let outcome = (|| -> Result<io::Result<Result<T, KvError>>, KvError> {
                if connection.stream.is_none() {
                    connection.stream = Some(self.connect()?);
                }
                let Connection {
                    stream,
                    next_request,
                    ..
                } = &mut *connection;
                let stream = stream.as_mut().expect("just connected");
                Ok(talk(stream, next_request))
            })();
            let error = match outcome {
                Ok(Ok(Ok(value))) => {
                    self.telemetry.degraded.store(false, Ordering::Relaxed);
                    return Ok(value);
                }
                Ok(Ok(Err(answer))) => {
                    // The pool answered, so it is there; what it said is a refusal.
                    self.telemetry.degraded.store(false, Ordering::Relaxed);
                    connection.stream = None;
                    return Err(answer);
                }
                Ok(Err(io_error)) => self.away(io_error),
                Err(error) => error,
            };
            connection.stream = None;
            if attempts > 0 && matches!(error, KvError::PoolUnavailable { .. }) {
                continue;
            }
            add(&self.telemetry.failures, 1);
            self.telemetry.degraded.store(true, Ordering::Relaxed);
            connection.retry_at = Some(Instant::now() + self.config.retry_interval);
            return Err(error);
        }
    }

    /// What the pool said when it refused `op`.
    fn refused(&self, op: Op, status: Status, reply: &[u8]) -> KvError {
        KvError::PoolRefused(format!(
            "the pool at {} refused {op:?} ({status:?}): {}",
            self.config.addr,
            String::from_utf8_lossy(reply)
        ))
    }

    /// Sends one request, connecting first when needed, and returns the body of an Ok reply.
    fn exchange(&self, op: Op, body: &[&[u8]]) -> Result<Vec<u8>, KvError> {
        self.converse(|stream, counter| {
            let (status, reply) = self.round_trip(stream, next_request(counter), op, body)?;
            Ok(if matches!(status, Status::Ok) {
                Ok(reply)
            } else {
                Err(self.refused(op, status, &reply))
            })
        })
    }

    fn uid_bytes(uids: &[PageUid]) -> Vec<u8> {
        uids.iter().flat_map(|uid| uid.0).collect()
    }

    fn malformed(&self, what: &str) -> KvError {
        KvError::PoolRefused(format!(
            "the pool at {} sent a malformed {what} reply",
            self.config.addr
        ))
    }

    /// Opens the connection now, so a refusal or an absence is known before the first page.
    ///
    /// # Errors
    /// Returns [KvError::PoolUnavailable] when the pool is away and [KvError::PoolRefused] when
    /// it holds the section under another geometry.
    pub fn check(&self) -> Result<PoolStat, KvError> {
        self.stat()
    }

    /// Asks which pages the pool holds.
    ///
    /// # Errors
    /// Returns [KvError::PoolUnavailable] or [KvError::PoolRefused].
    pub fn probe(&self, uids: &[PageUid]) -> Result<Vec<bool>, KvError> {
        Ok(self
            .probe_tiers(uids)?
            .into_iter()
            .map(|tier| tier.is_some())
            .collect())
    }

    /// Asks which tier of the pool holds each of a list of pages; `None` is a page it does
    /// not hold.
    ///
    /// # Errors
    /// Returns [KvError::PoolUnavailable] or [KvError::PoolRefused].
    pub fn probe_tiers(&self, uids: &[PageUid]) -> Result<Vec<Option<PoolTier>>, KvError> {
        let mut held = Vec::with_capacity(uids.len());
        for batch in uids.chunks(MAX_PROBE_UIDS) {
            let reply = self.exchange(Op::Probe, &[&Self::uid_bytes(batch)])?;
            if reply.len() != batch.len() {
                return Err(self.malformed("probe"));
            }
            held.extend(reply.iter().map(|byte| PoolTier::from_wire(*byte)));
            add(&self.telemetry.probes, batch.len() as u64);
        }
        Ok(held)
    }

    /// Reads pages. A page the pool does not hold, or whose bytes do not match the digest that
    /// came with them, is `None`.
    ///
    /// # Errors
    /// As [PoolClient::get_into].
    pub fn get(&self, uids: &[PageUid]) -> Result<Vec<Option<Vec<u8>>>, KvError> {
        let mut pages = vec![0u8; uids.len() * self.page_bytes];
        let held = self.get_into(uids, &mut pages)?;
        Ok(held
            .into_iter()
            .zip(pages.chunks_exact(self.page_bytes))
            .map(|(held, page)| held.then(|| page.to_vec()))
            .collect())
    }

    /// Reads pages into `out`, one page after another, and says which the pool held. A page it
    /// does not hold, or whose bytes do not match the digest that came with them, is false, and
    /// its place in `out` holds nothing to read.
    ///
    /// Up to [GET_PIPELINE] requests of at most [GET_FRAME_BYTES] are in flight at once, so the
    /// pool reads the next while this side takes in the last, and each page goes from the
    /// socket straight to its place.
    ///
    /// # Errors
    /// Returns [KvError::InvalidLength] when `out` is not one page for each uid, and
    /// [KvError::PoolUnavailable] or [KvError::PoolRefused].
    pub fn get_into(&self, uids: &[PageUid], out: &mut [u8]) -> Result<Vec<bool>, KvError> {
        let page = self.page_bytes;
        if out.len() != uids.len() * page {
            return Err(KvError::InvalidLength {
                context: "pool get",
                expected: uids.len() * page,
                actual: out.len(),
            });
        }
        let batch = get_batch(page);
        let requests: Vec<Vec<u8>> = uids.chunks(batch).map(Self::uid_bytes).collect();
        let mut held = vec![false; uids.len()];
        let mut corrupt = Vec::new();
        self.converse(|stream, counter| {
            held.fill(false);
            corrupt.clear();
            let mut ids = VecDeque::with_capacity(GET_PIPELINE);
            let mut sent = 0usize;
            for (index, (uids, out)) in uids
                .chunks(batch)
                .zip(out.chunks_mut(batch * page))
                .enumerate()
            {
                while sent < requests.len() && sent < index + GET_PIPELINE {
                    let id = next_request(counter);
                    write_frame(
                        stream,
                        Op::Get,
                        Status::Ok,
                        id,
                        self.config.fingerprint,
                        &[&requests[sent]],
                    )?;
                    ids.push_back(id);
                    sent += 1;
                }
                let id = ids.pop_front().expect("every frame read was asked for");
                let mut raw = [0u8; HEADER_BYTES];
                stream.read_exact(&mut raw)?;
                let header = FrameHeader::decode(&raw)?;
                if header.op != Op::Get || header.request_id != id {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "the pool answered a different request",
                    ));
                }
                let mut left = header.body_len as usize;
                if !matches!(header.status, Status::Ok) {
                    let mut reply = vec![0u8; left];
                    stream.read_exact(&mut reply)?;
                    return Ok(Err(self.refused(Op::Get, header.status, &reply)));
                }
                add(&self.telemetry.gets, uids.len() as u64);
                let first = index * batch;
                for (at, (uid, slot)) in uids.iter().zip(out.chunks_exact_mut(page)).enumerate() {
                    let mut lead = [0u8; 1 + POOL_ID_BYTES];
                    if left == 0 {
                        return Ok(Err(self.malformed("get")));
                    }
                    stream.read_exact(&mut lead[..1])?;
                    left -= 1;
                    if lead[0] == 0 {
                        add(&self.telemetry.get_misses, 1);
                        continue;
                    }
                    if left < POOL_ID_BYTES + page {
                        return Ok(Err(self.malformed("get")));
                    }
                    stream.read_exact(&mut lead[1..])?;
                    stream.read_exact(slot)?;
                    left -= POOL_ID_BYTES + page;
                    add(&self.telemetry.bytes_received, page as u64);
                    if PageDigest::of(slot).0[..] == lead[1..] {
                        add(&self.telemetry.get_hits, 1);
                        held[first + at] = true;
                    } else {
                        add(&self.telemetry.digest_mismatches, 1);
                        corrupt.push(*uid);
                    }
                }
                if left != 0 {
                    return Ok(Err(self.malformed("get")));
                }
            }
            Ok(Ok(()))
        })?;
        if !corrupt.is_empty() {
            // Best effort: the page is already a miss here, and the pool checks its own reads.
            let _ = self.delete(&corrupt);
        }
        Ok(held)
    }

    /// Stores pages in the pool's disk tier, which is where a recording goes. Each is sent
    /// with its digest and answered on its own.
    ///
    /// # Errors
    /// As [PoolClient::put_to].
    pub fn put(&self, pages: &[(PageUid, &[u8])]) -> Result<Vec<PutStatus>, KvError> {
        self.put_to(PoolTier::Disk, pages)
    }

    /// Stores pages in the tier asked for. A pool with no RAM tier stores them on disk.
    ///
    /// # Errors
    /// Returns [KvError::InvalidLength] for a payload that is not one page long, and
    /// [KvError::PoolUnavailable] or [KvError::PoolRefused].
    pub fn put_to(
        &self,
        tier: PoolTier,
        pages: &[(PageUid, &[u8])],
    ) -> Result<Vec<PutStatus>, KvError> {
        for (_, payload) in pages {
            if payload.len() != self.page_bytes {
                return Err(KvError::InvalidLength {
                    context: "pool page",
                    expected: self.page_bytes,
                    actual: payload.len(),
                });
            }
        }
        let mut statuses = Vec::with_capacity(pages.len());
        for batch in pages.chunks(batch_pages(self.page_bytes)) {
            let digests: Vec<PageDigest> = batch
                .iter()
                .map(|(_, payload)| PageDigest::of(payload))
                .collect();
            let tier_byte = [tier as u8];
            let mut pieces: Vec<&[u8]> = Vec::with_capacity(batch.len() * 3 + 1);
            pieces.push(&tier_byte);
            for ((uid, payload), digest) in batch.iter().zip(&digests) {
                pieces.push(&uid.0);
                pieces.push(&digest.0);
                pieces.push(payload);
            }
            let reply = self.exchange(Op::Put, &pieces)?;
            if reply.len() != batch.len() {
                return Err(self.malformed("put"));
            }
            for byte in reply {
                let status = PutStatus::from_wire(byte).ok_or_else(|| self.malformed("put"))?;
                match status {
                    PutStatus::Stored => {
                        add(&self.telemetry.puts, 1);
                        add(&self.telemetry.bytes_sent, self.page_bytes as u64);
                    }
                    PutStatus::Exists => add(&self.telemetry.put_dedups, 1),
                    PutStatus::Full | PutStatus::DigestMismatch => {
                        add(&self.telemetry.put_refusals, 1);
                    }
                }
                statuses.push(status);
            }
        }
        Ok(statuses)
    }

    /// Removes pages from the pool, returning how many it held.
    ///
    /// # Errors
    /// Returns [KvError::PoolUnavailable] or [KvError::PoolRefused].
    pub fn delete(&self, uids: &[PageUid]) -> Result<u64, KvError> {
        let mut removed = 0u64;
        for batch in uids.chunks(MAX_PROBE_UIDS) {
            let reply = self.exchange(Op::Delete, &[&Self::uid_bytes(batch)])?;
            let count: [u8; 4] = reply
                .as_slice()
                .try_into()
                .map_err(|_| self.malformed("delete"))?;
            removed += u64::from(u32::from_le_bytes(count));
        }
        Ok(removed)
    }

    /// Reads the pool's counters.
    ///
    /// # Errors
    /// Returns [KvError::PoolUnavailable] or [KvError::PoolRefused].
    pub fn stat(&self) -> Result<PoolStat, KvError> {
        let reply = self.exchange(Op::Stat, &[])?;
        PoolStat::decode(&reply).map_err(|_| self.malformed("stat"))
    }

    /// Asks the pool to have `bytes` of this section in its RAM tier, moving the section's
    /// most recently used disk pages up. Returns the pages that moved.
    ///
    /// # Errors
    /// Returns [KvError::PoolUnavailable] or [KvError::PoolRefused].
    pub fn prepare(&self, bytes: u64) -> Result<u64, KvError> {
        let reply = self.exchange(Op::Prepare, &[&bytes.to_le_bytes()])?;
        let count: [u8; 8] = reply
            .as_slice()
            .try_into()
            .map_err(|_| self.malformed("prepare"))?;
        Ok(u64::from_le_bytes(count))
    }

    /// Bytes the pool said its RAM tier may use, as of the last connection; zero before the
    /// first one and for a pool with none.
    #[must_use]
    pub fn ram_capacity_bytes(&self) -> u64 {
        self.telemetry.ram_capacity_bytes.load(Ordering::Relaxed)
    }

    /// Returns once everything the pool has acknowledged is on stable storage.
    ///
    /// # Errors
    /// Returns [KvError::PoolUnavailable] or [KvError::PoolRefused].
    pub fn sync(&self) -> Result<(), KvError> {
        self.exchange(Op::Sync, &[]).map(|_| ())
    }
}

/// The uid of every page a cache has written, shared with the pool tier that needs them.
#[derive(Debug, Clone, Default)]
pub struct PageUidBook(Arc<Mutex<HashMap<PageId, PageUid>>>);

impl PageUidBook {
    /// An empty book.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a page's uid.
    pub fn bind(&self, page: PageId, uid: PageUid) {
        self.0.lock().insert(page, uid);
    }

    /// Forgets a page.
    pub fn unbind(&self, page: PageId) {
        self.0.lock().remove(&page);
    }

    /// The uid of a page, when the book has it.
    #[must_use]
    pub fn uid_of(&self, page: PageId) -> Option<PageUid> {
        self.0.lock().get(&page).copied()
    }

    /// Pages in the book.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.lock().len()
    }

    /// True when the book is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.lock().is_empty()
    }
}

/// The pool, seen from a consumer's tier store.
///
/// The store knows one remote tier below NVMe. Which of the pool's own two tiers holds a page
/// is the pool's business: a spill is sent to [PoolConfig::spill_tier] (its RAM tier unless
/// told otherwise), and the pool moves it down to disk when its memory fills. A page written
/// here was accepted by the pool before the write returned. A page read here was checked against its digest. Removing a page forgets it here
/// and leaves the pool's copy alone: pages are named by content, another session or a later
/// boot may want the same one, and the pool reclaims space by its own policy.
pub struct PoolDiskBackend {
    client: Arc<PoolClient>,
    book: PageUidBook,
    /// Pages this consumer has placed in the tier and not taken back.
    resident: Mutex<HashSet<PageId>>,
    guard: OnceLock<ReplayGuard>,
}

impl std::fmt::Debug for PoolDiskBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolDiskBackend")
            .field("client", &self.client)
            .field("resident", &self.resident.lock().len())
            .finish_non_exhaustive()
    }
}

impl PoolDiskBackend {
    /// Builds the tier over a client and the book its cache fills in.
    #[must_use]
    pub fn new(client: Arc<PoolClient>, book: PageUidBook) -> Self {
        Self {
            client,
            book,
            resident: Mutex::new(HashSet::new()),
            guard: OnceLock::new(),
        }
    }

    /// The client this tier talks through.
    #[must_use]
    pub fn client(&self) -> &Arc<PoolClient> {
        &self.client
    }

    fn uid_of(&self, page: PageId) -> Result<PageUid, KvError> {
        self.book.uid_of(page).ok_or_else(|| {
            KvError::Corrupt(format!(
                "page {} has no pool uid: the cache must bind a page before the pool tier sees it",
                page.0
            ))
        })
    }
}

impl TierBackend for PoolDiskBackend {
    fn tier(&self) -> Tier {
        Tier::PoolDisk
    }

    fn name(&self) -> &'static str {
        "pool-disk"
    }

    fn page_bytes(&self) -> usize {
        self.client.page_bytes()
    }

    fn capacity_pages(&self) -> u64 {
        self.client.config().disk_pages
    }

    fn resident_pages(&self) -> u64 {
        self.resident.lock().len() as u64
    }

    fn alignment(&self) -> u64 {
        1
    }

    fn contains(&self, page: PageId) -> bool {
        self.resident.lock().contains(&page)
    }

    fn write_page(&self, page: PageId, data: &[u8]) -> Result<(), KvError> {
        if data.len() != self.page_bytes() {
            return Err(KvError::InvalidLength {
                context: "pool page",
                expected: self.page_bytes(),
                actual: data.len(),
            });
        }
        // Refused before anything leaves the machine: a replay must not publish global KV, and
        // the pool is a publish path like any other tier.
        if let Some(guard) = self.guard.get() {
            guard.refuse(page)?;
        }
        let uid = self.uid_of(page)?;
        let tier = self.client.config().spill_tier;
        match self.client.put_to(tier, &[(uid, data)])?.first() {
            Some(PutStatus::Stored | PutStatus::Exists) => {
                self.resident.lock().insert(page);
                Ok(())
            }
            Some(PutStatus::Full) => Err(KvError::CapacityExceeded {
                requested: 1,
                available: 0,
            }),
            Some(PutStatus::DigestMismatch) => Err(KvError::PoolUnavailable {
                addr: self.client.config().addr.clone(),
                reason: format!("page {} reached the pool with other bytes", uid.to_hex()),
            }),
            None => Err(KvError::PoolRefused(
                "the pool answered a put with no status".to_owned(),
            )),
        }
    }

    fn read_page(&self, page: PageId, out: &mut [u8]) -> Result<(), KvError> {
        if out.len() != self.page_bytes() {
            return Err(KvError::InvalidLength {
                context: "pool page",
                expected: self.page_bytes(),
                actual: out.len(),
            });
        }
        if !self.contains(page) {
            return Err(KvError::PageNotResident(page));
        }
        let uid = self.uid_of(page)?;
        match self.client.get(&[uid])?.pop().flatten() {
            Some(payload) => {
                out.copy_from_slice(&payload);
                Ok(())
            }
            None => {
                // The pool no longer has it (evicted, lost with a contributor, or failed its
                // digest). That is a lost cache hit: the page is gone from this tier.
                self.resident.lock().remove(&page);
                Err(KvError::PageNotResident(page))
            }
        }
    }

    fn remove_page(&self, page: PageId) -> Result<(), KvError> {
        self.resident.lock().remove(&page);
        Ok(())
    }

    fn flush(&self) -> Result<(), KvError> {
        // The pool makes what it acknowledged durable on its own clock, and a spill is a cache
        // entry, not a record. There is nothing of this consumer's to flush.
        Ok(())
    }

    fn set_replay_guard(&self, guard: ReplayGuard) {
        let _ = self.guard.set(guard);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fingerprint() -> ModelFingerprint {
        ModelFingerprint::of("test", b"{}", b"")
    }

    #[test]
    fn the_environment_names_a_pool_or_is_refused() {
        let fp = fingerprint();
        assert_eq!(PoolConfig::from_values(fp, None, None, None).unwrap(), None);
        assert_eq!(
            PoolConfig::from_values(fp, Some("  "), None, None).unwrap(),
            None
        );
        let config = PoolConfig::from_values(fp, Some("pool.test:7411"), Some("1000"), None)
            .unwrap()
            .unwrap();
        assert_eq!(config.addr, "pool.test:7411");
        assert_eq!(config.disk_pages, 1000);
        assert_eq!(
            PoolConfig::from_values(fp, Some("pool.test:7411"), None, None)
                .unwrap()
                .unwrap()
                .disk_pages,
            DEFAULT_POOL_DISK_PAGES
        );
        for bad in ["pool.test", ":7411", "pool.test:port", "pool.test:70000"] {
            assert!(
                matches!(
                    PoolConfig::from_values(fp, Some(bad), None, None),
                    Err(KvError::PoolRefused(_))
                ),
                "{bad} was accepted"
            );
        }
        for bad in ["0", "many", "-4"] {
            assert!(matches!(
                PoolConfig::from_values(fp, Some("pool.test:7411"), Some(bad), None),
                Err(KvError::PoolRefused(_))
            ));
        }
        // A secret file that is not there is refused, and so is one with no pool to prove it to.
        assert!(matches!(
            PoolConfig::from_values(
                fp,
                Some("pool.test:7411"),
                None,
                Some("/nonexistent/secret")
            ),
            Err(KvError::PoolRefused(_))
        ));
        assert!(matches!(
            PoolConfig::from_values(fp, None, None, Some("/nonexistent/secret")),
            Err(KvError::PoolRefused(_))
        ));
        // A cap with no pool is a mistake, not a no-op.
        assert!(matches!(
            PoolConfig::from_values(fp, None, Some("10"), None),
            Err(KvError::PoolRefused(_))
        ));
    }

    #[test]
    fn an_absent_pool_fails_fast_and_marks_the_tier_degraded() {
        // A listener that is bound and then dropped leaves a port nothing answers on.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut config = PoolConfig::new(format!("127.0.0.1:{port}"), fingerprint());
        config.connect_timeout = Duration::from_millis(200);
        config.retry_interval = Duration::from_secs(60);
        let client = PoolClient::new(config, 64);
        assert!(!client.is_degraded());
        assert!(matches!(
            client.probe(&[PageUid::ROOT]),
            Err(KvError::PoolUnavailable { .. })
        ));
        assert!(client.is_degraded());
        let connects = client.telemetry().snapshot().connects;
        // Inside the retry interval the next call does not even try to connect.
        assert!(matches!(
            client.get(&[PageUid::ROOT]),
            Err(KvError::PoolUnavailable { .. })
        ));
        let after = client.telemetry().snapshot();
        assert_eq!(after.connects, connects);
        assert_eq!(after.failures, 2);
    }

    #[test]
    fn an_unbound_page_never_reaches_the_pool() {
        let client = Arc::new(PoolClient::new(
            PoolConfig::new("127.0.0.1:1", fingerprint()),
            8,
        ));
        let backend = PoolDiskBackend::new(Arc::clone(&client), PageUidBook::new());
        assert!(matches!(
            backend.write_page(PageId(3), &[0u8; 8]),
            Err(KvError::Corrupt(_))
        ));
        assert!(matches!(
            backend.write_page(PageId(3), &[0u8; 7]),
            Err(KvError::InvalidLength { .. })
        ));
        assert_eq!(client.telemetry().snapshot().connects, 0);
        assert_eq!(backend.resident_pages(), 0);
    }
}
