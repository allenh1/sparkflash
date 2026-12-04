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

//! The pool's listener: one thread a connection, one frame in, one frame out.
//!
//! A peer the allow-list does not name is dropped before a byte is read. A connection opens
//! with a challenge (an exchange of nonces) and a hello that names a section and its geometry
//! and, when the pool has a secret, proves it; from then on it serves that section only. A
//! frame for another section, or any operation before the hello, is answered
//! [Status::BadRequest]. A frame that is not of this protocol at all closes the connection.
//!
//! A second thread makes what was acknowledged durable, about once a second
//! ([Durability::Background](crate::store::Durability)). A pool that is stopped on purpose
//! moves its RAM tier down to disk and syncs before it goes.

use std::collections::HashMap;
use std::io::{self, BufReader, BufWriter};
use std::net::{Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use parking_lot::Mutex;
use sparkflash_kv::pool::auth::{AUTH_BYTES, AuthKey, nonce, proofs_match};
use sparkflash_kv::pool::wire::{
    FrameHeader, Hello, MAX_PROBE_UIDS, Op, PROTOCOL_VERSION, PoolTier, Status, batch_pages,
    read_frame, write_frame,
};
use sparkflash_kv::pool::{ModelFingerprint, POOL_ID_BYTES, PageDigest, PageUid};

use crate::config::{AllowEntry, KvpdConfig};
use crate::store::{OpenError, PoolStore, PutPage};

/// What a connection has done so far.
#[derive(Debug, Default)]
struct Session {
    /// The consumer's nonce and the pool's, once exchanged.
    nonces: Option<([u8; AUTH_BYTES], [u8; AUTH_BYTES])>,
    /// The section the connection serves, once its hello was accepted.
    bound: Option<Bound>,
}

/// The section a connection serves, fixed by its hello.
#[derive(Debug, Clone, Copy)]
struct Bound {
    fingerprint: ModelFingerprint,
    page_bytes: usize,
}

type Reply = (Status, Vec<u8>);

fn bad(message: impl Into<String>) -> Reply {
    (Status::BadRequest, message.into().into_bytes())
}

fn failed(error: &io::Error) -> Reply {
    let status = if error.kind() == io::ErrorKind::InvalidInput {
        Status::BadRequest
    } else {
        Status::Internal
    };
    (status, error.to_string().into_bytes())
}

fn id_at(bytes: &[u8]) -> [u8; POOL_ID_BYTES] {
    let mut id = [0u8; POOL_ID_BYTES];
    id.copy_from_slice(&bytes[..POOL_ID_BYTES]);
    id
}

/// Reads a body that is nothing but uids, at most `limit` of them.
fn uids(body: &[u8], limit: usize) -> Result<Vec<PageUid>, Reply> {
    if !body.len().is_multiple_of(POOL_ID_BYTES) {
        return Err(bad("the body is not a whole number of uids"));
    }
    let count = body.len() / POOL_ID_BYTES;
    if count > limit {
        return Err(bad(format!(
            "{count} uids in one frame, over the limit of {limit}"
        )));
    }
    Ok(body
        .as_chunks::<POOL_ID_BYTES>()
        .0
        .iter()
        .map(|chunk| PageUid(*chunk))
        .collect())
}

fn challenge(session: &mut Session, body: &[u8], secret: bool) -> Reply {
    let Ok(theirs) = <[u8; AUTH_BYTES]>::try_from(body) else {
        return bad(format!("a challenge is one {AUTH_BYTES}-byte nonce"));
    };
    let ours = match nonce() {
        Ok(ours) => ours,
        Err(error) => return failed(&error),
    };
    session.nonces = Some((theirs, ours));
    let mut reply = ours.to_vec();
    reply.push(u8::from(secret));
    (Status::Ok, reply)
}

fn hello(
    store: &PoolStore,
    auth: Option<&AuthKey>,
    session: &mut Session,
    header: &FrameHeader,
    body: &[u8],
) -> Reply {
    if body.len() != Hello::BYTES + AUTH_BYTES {
        return bad("a hello is the section's geometry and a proof");
    }
    let (geometry, proof) = body.split_at(Hello::BYTES);
    let hello = match Hello::decode(geometry) {
        Ok(hello) => hello,
        Err(error) => return bad(error.to_string()),
    };
    if hello.protocol_version != PROTOCOL_VERSION {
        return (
            Status::Unsupported,
            format!(
                "this pool speaks protocol version {PROTOCOL_VERSION}, not {}",
                hello.protocol_version
            )
            .into_bytes(),
        );
    }
    let Some((theirs, ours)) = session.nonces else {
        return bad("a hello follows a challenge");
    };
    let mut answer = [0u8; AUTH_BYTES];
    if let Some(key) = auth {
        let proof: [u8; AUTH_BYTES] = proof.try_into().expect("length checked above");
        let expected = key.client_proof(&theirs, &ours, header.fingerprint, geometry);
        if !proofs_match(&proof, &expected) {
            // A fresh challenge is needed for another try.
            session.nonces = None;
            return (
                Status::Unauthorized,
                b"the hello does not prove this pool's secret".to_vec(),
            );
        }
        answer = key.server_proof(&theirs, &ours, header.fingerprint, geometry);
    }
    if let Some(held) = session.bound
        && held.fingerprint != header.fingerprint
    {
        return bad("a connection serves one section; open another for another model");
    }
    match store.open_section(header.fingerprint, hello) {
        Ok(reply) => {
            session.bound = Some(Bound {
                fingerprint: header.fingerprint,
                page_bytes: hello.page_bytes as usize,
            });
            let mut body = reply.encode().to_vec();
            body.extend_from_slice(&answer);
            (Status::Ok, body)
        }
        Err(OpenError::GeometryMismatch(held)) => {
            (Status::GeometryMismatch, held.encode().to_vec())
        }
        Err(OpenError::BadGeometry(message)) => bad(message),
        Err(OpenError::Io(error)) => failed(&error),
    }
}

/// Threads one get reads its pages with.
const GET_READERS: usize = 4;

/// A get's reply: for each uid its tier byte (0 for a page the pool does not hold), and for a
/// held page its digest and bytes. The pages go straight into their places in the reply, read
/// [GET_READERS] at a time, and the places of pages not held are closed up after.
fn get_reply(
    store: &PoolStore,
    fingerprint: ModelFingerprint,
    uids: &[PageUid],
    page_bytes: usize,
) -> io::Result<Vec<u8>> {
    let record = 1 + POOL_ID_BYTES + page_bytes;
    let mut reply = vec![0u8; uids.len() * record];
    let fill = |uids: &[PageUid], out: &mut [u8]| -> io::Result<Vec<bool>> {
        uids.iter()
            .zip(out.chunks_exact_mut(record))
            .map(|(uid, record)| {
                let (lead, payload) = record.split_at_mut(1 + POOL_ID_BYTES);
                Ok(match store.get_into(fingerprint, *uid, payload)? {
                    Some((digest, tier)) => {
                        lead[0] = tier as u8;
                        lead[1..].copy_from_slice(&digest.0);
                        true
                    }
                    None => false,
                })
            })
            .collect()
    };
    let readers = uids.len().clamp(1, GET_READERS);
    let held: Vec<bool> = if readers == 1 {
        fill(uids, &mut reply)?
    } else {
        let share = uids.len().div_ceil(readers);
        thread::scope(|scope| {
            let workers: Vec<_> = uids
                .chunks(share)
                .zip(reply.chunks_mut(share * record))
                .map(|(uids, out)| scope.spawn(move || fill(uids, out)))
                .collect();
            let mut held = Vec::with_capacity(uids.len());
            for worker in workers {
                held.extend(
                    worker
                        .join()
                        .map_err(|_| io::Error::other("a page reader panicked"))??,
                );
            }
            Ok::<_, io::Error>(held)
        })?
    };
    let mut at = 0usize;
    for (index, held) in held.into_iter().enumerate() {
        let from = index * record;
        if held {
            reply.copy_within(from..from + record, at);
            at += record;
        } else {
            reply[at] = 0;
            at += 1;
        }
    }
    reply.truncate(at);
    Ok(reply)
}

/// Carries out one request and builds its reply.
fn handle(
    store: &PoolStore,
    auth: Option<&AuthKey>,
    session: &mut Session,
    header: &FrameHeader,
    body: &[u8],
) -> Reply {
    match header.op {
        Op::Challenge => return challenge(session, body, auth.is_some()),
        Op::Hello => return hello(store, auth, session, header, body),
        _ => {}
    }
    let Some(section) = session.bound else {
        return bad("the connection has not said hello");
    };
    if header.fingerprint != section.fingerprint {
        return bad("the frame names another section than the connection's hello");
    }
    let fingerprint = section.fingerprint;
    let batch = batch_pages(section.page_bytes);
    match header.op {
        Op::Challenge | Op::Hello => unreachable!("answered above"),
        Op::Probe => {
            let uids = match uids(body, MAX_PROBE_UIDS) {
                Ok(uids) => uids,
                Err(reply) => return reply,
            };
            match store.probe(fingerprint, &uids) {
                Ok(held) => (
                    Status::Ok,
                    held.into_iter()
                        .map(|tier| tier.map_or(0, |tier| tier as u8))
                        .collect(),
                ),
                Err(error) => failed(&error),
            }
        }
        Op::Get => {
            let uids = match uids(body, batch) {
                Ok(uids) => uids,
                Err(reply) => return reply,
            };
            match get_reply(store, fingerprint, &uids, section.page_bytes) {
                Ok(reply) => (Status::Ok, reply),
                Err(error) => failed(&error),
            }
        }
        Op::Put => {
            let Some((tier, body)) = body.split_first() else {
                return bad("a put names its tier first");
            };
            let Some(tier) = PoolTier::from_wire(*tier) else {
                return bad(format!("{tier} is not a pool tier"));
            };
            let each = 2 * POOL_ID_BYTES + section.page_bytes;
            if !body.len().is_multiple_of(each) {
                return bad(format!(
                    "the body is not a whole number of {}-byte pages with their uid and digest",
                    section.page_bytes
                ));
            }
            if body.len() / each > batch {
                return bad(format!(
                    "{} pages in one frame, over the limit of {batch}",
                    body.len() / each
                ));
            }
            let pages: Vec<PutPage<'_>> = body
                .chunks_exact(each)
                .map(|chunk| PutPage {
                    uid: PageUid(id_at(chunk)),
                    digest: PageDigest(id_at(&chunk[POOL_ID_BYTES..])),
                    payload: &chunk[2 * POOL_ID_BYTES..],
                })
                .collect();
            match store.put(fingerprint, tier, &pages) {
                Ok(statuses) => (
                    Status::Ok,
                    statuses.into_iter().map(|status| status as u8).collect(),
                ),
                Err(error) => failed(&error),
            }
        }
        Op::Delete => {
            let uids = match uids(body, MAX_PROBE_UIDS) {
                Ok(uids) => uids,
                Err(reply) => return reply,
            };
            match store.delete(fingerprint, &uids) {
                Ok(removed) => (Status::Ok, removed.to_le_bytes().to_vec()),
                Err(error) => failed(&error),
            }
        }
        Op::Stat => {
            if !body.is_empty() {
                return bad("a stat request has no body");
            }
            (Status::Ok, store.stat(Some(fingerprint)).encode())
        }
        Op::Sync => {
            if !body.is_empty() {
                return bad("a sync request has no body");
            }
            match store.sync() {
                Ok(()) => (Status::Ok, Vec::new()),
                Err(error) => failed(&error),
            }
        }
        Op::Prepare => {
            let Ok(bytes) = <[u8; 8]>::try_from(body) else {
                return bad("a prepare request is one u64, the bytes to warm");
            };
            match store.prepare(fingerprint, u64::from_le_bytes(bytes)) {
                Ok(warmed) => (Status::Ok, warmed.to_le_bytes().to_vec()),
                Err(error) => failed(&error),
            }
        }
    }
}

/// Serves one connection until the peer closes it.
fn serve_connection(
    store: &PoolStore,
    auth: Option<&AuthKey>,
    stream: TcpStream,
) -> io::Result<()> {
    stream.set_nodelay(true)?;
    let mut reader = BufReader::with_capacity(1 << 20, stream.try_clone()?);
    let mut writer = BufWriter::with_capacity(1 << 20, stream);
    let mut session = Session::default();
    loop {
        let (header, body) = match read_frame(&mut reader) {
            Ok(frame) => frame,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(error) => return Err(error),
        };
        let (status, reply) = handle(store, auth, &mut session, &header, &body);
        write_frame(
            &mut writer,
            header.op,
            status,
            header.request_id,
            header.fingerprint,
            &[&reply],
        )?;
    }
}

/// Connections being served, so a shutdown can close them.
type Live = Arc<Mutex<HashMap<u64, TcpStream>>>;

/// Who may connect and what they must prove.
#[derive(Debug, Default)]
struct Gate {
    auth: Option<AuthKey>,
    allow: Vec<AllowEntry>,
}

fn accept_loop(
    listener: &TcpListener,
    store: &Arc<PoolStore>,
    gate: &Arc<Gate>,
    stop: &AtomicBool,
    live: &Live,
) {
    let mut workers: Vec<JoinHandle<()>> = Vec::new();
    let mut next_id = 0u64;
    loop {
        let (stream, peer) = match listener.accept() {
            Ok(accepted) => accepted,
            Err(error) => {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                // Out of descriptors, or a connection reset before it was accepted: neither
                // is a reason to stop serving the consumers already connected.
                tracing::warn!(%error, "kvpd could not accept a connection");
                thread::sleep(Duration::from_millis(50));
                continue;
            }
        };
        workers.retain(|worker| !worker.is_finished());
        if !gate.allow.is_empty() && !gate.allow.iter().any(|entry| entry.contains(peer.ip())) {
            if !stop.load(Ordering::Acquire) {
                tracing::warn!(%peer, "kvpd dropped a connection from outside the allow-list");
            }
            drop(stream);
            if stop.load(Ordering::Acquire) {
                break;
            }
            continue;
        }
        let id = next_id;
        next_id += 1;
        {
            // Registered and checked under one lock, so a shutdown either sees this
            // connection in the table or this thread sees the shutdown.
            let mut table = live.lock();
            if stop.load(Ordering::Acquire) {
                break;
            }
            match stream.try_clone() {
                Ok(clone) => {
                    table.insert(id, clone);
                }
                Err(error) => {
                    tracing::warn!(%error, %peer, "kvpd could not keep a connection");
                    continue;
                }
            }
        }
        let store = Arc::clone(store);
        let gate = Arc::clone(gate);
        let table = Arc::clone(live);
        let spawned = thread::Builder::new()
            .name(format!("kvpd-conn-{id}"))
            .spawn(move || {
                tracing::debug!(%peer, "kvpd connection opened");
                if let Err(error) = serve_connection(&store, gate.auth.as_ref(), stream) {
                    tracing::warn!(%error, %peer, "kvpd connection ended on an error");
                }
                table.lock().remove(&id);
            });
        match spawned {
            Ok(worker) => workers.push(worker),
            Err(error) => {
                tracing::warn!(%error, %peer, "kvpd could not start a connection thread");
                if let Some(stream) = live.lock().remove(&id) {
                    let _ = stream.shutdown(Shutdown::Both);
                }
            }
        }
    }
    for worker in workers {
        let _ = worker.join();
    }
}

/// Makes what was acknowledged durable every `interval`, until told to stop.
fn sync_loop(store: &PoolStore, interval: Duration, stop: &AtomicBool) {
    let step = Duration::from_millis(20).min(interval);
    let mut waited = Duration::ZERO;
    while !stop.load(Ordering::Acquire) {
        thread::sleep(step);
        waited += step;
        if waited < interval {
            continue;
        }
        waited = Duration::ZERO;
        if let Err(error) = store.sync() {
            tracing::error!(%error, "kvpd could not sync; the section takes no more writes");
        }
    }
}

/// A bound pool, not yet serving.
#[derive(Debug)]
pub struct Server {
    listener: TcpListener,
    store: Arc<PoolStore>,
    gate: Arc<Gate>,
    sync_interval: Duration,
}

impl Server {
    /// Opens the pool's storage (replaying every section's manifest), reads its secret and
    /// binds its listener.
    ///
    /// # Errors
    /// Returns an error when the configuration is refused, the secret cannot be read, the
    /// storage cannot be opened or the address cannot be bound.
    pub fn bind(config: &KvpdConfig) -> io::Result<Self> {
        let invalid = |error: crate::ConfigError| {
            io::Error::new(io::ErrorKind::InvalidInput, error.to_string())
        };
        config.validate().map_err(invalid)?;
        let gate = Gate {
            auth: config
                .secret_file
                .as_deref()
                .map(AuthKey::from_file)
                .transpose()?,
            allow: config.allow_list().map_err(invalid)?,
        };
        let store = PoolStore::open(&config.root, config.store_options())?;
        let listener = TcpListener::bind(&config.listen)?;
        Ok(Self {
            listener,
            store: Arc::new(store),
            gate: Arc::new(gate),
            sync_interval: Duration::from_millis(config.sync_interval_ms),
        })
    }

    /// The address the pool is bound to, with the port the system chose when asked for port 0.
    ///
    /// # Errors
    /// Returns the socket's error.
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// The pool's storage.
    #[must_use]
    pub fn store(&self) -> &Arc<PoolStore> {
        &self.store
    }

    /// Whether consumers must prove a secret.
    #[must_use]
    pub fn asks_for_a_secret(&self) -> bool {
        self.gate.auth.is_some()
    }

    /// Serves on threads of its own and returns a handle that stops it.
    ///
    /// # Errors
    /// Returns an error when the address cannot be read back or a thread cannot be started.
    pub fn spawn(self) -> io::Result<ServerHandle> {
        let addr = self.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let live = Live::default();
        let store = Arc::clone(&self.store);
        let syncer = {
            let stop = Arc::clone(&stop);
            let store = Arc::clone(&self.store);
            let interval = self.sync_interval;
            thread::Builder::new()
                .name("kvpd-sync".to_owned())
                .spawn(move || sync_loop(&store, interval, &stop))?
        };
        let thread = {
            let stop = Arc::clone(&stop);
            let live = Arc::clone(&live);
            thread::Builder::new()
                .name("kvpd-accept".to_owned())
                .spawn(move || accept_loop(&self.listener, &self.store, &self.gate, &stop, &live))?
        };
        Ok(ServerHandle {
            addr,
            store,
            stop,
            live,
            threads: vec![thread, syncer],
        })
    }
}

/// A pool serving on its own threads. Dropping the handle stops it.
#[derive(Debug)]
pub struct ServerHandle {
    addr: SocketAddr,
    store: Arc<PoolStore>,
    stop: Arc<AtomicBool>,
    live: Live,
    threads: Vec<JoinHandle<()>>,
}

impl ServerHandle {
    /// The address the pool is serving on.
    #[must_use]
    pub const fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// The pool's storage.
    #[must_use]
    pub fn store(&self) -> &Arc<PoolStore> {
        &self.store
    }

    /// Stops accepting, closes every connection, waits for their threads, moves the RAM tier
    /// down to disk and makes everything durable.
    pub fn shutdown(mut self) {
        self.stop_now();
    }

    fn stop_now(&mut self) {
        if self.threads.is_empty() {
            return;
        }
        self.stop.store(true, Ordering::Release);
        for stream in self.live.lock().values() {
            let _ = stream.shutdown(Shutdown::Both);
        }
        // The accept call only returns for a connection, so make one.
        let mut wake = self.addr;
        if wake.ip().is_unspecified() {
            wake.set_ip(match wake {
                SocketAddr::V4(_) => Ipv4Addr::LOCALHOST.into(),
                SocketAddr::V6(_) => Ipv6Addr::LOCALHOST.into(),
            });
        }
        let _ = TcpStream::connect_timeout(&wake, Duration::from_secs(2));
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        if let Err(error) = self.store.settle() {
            tracing::error!(%error, "kvpd could not make its pages durable on the way out");
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop_now();
    }
}
