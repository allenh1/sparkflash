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
//! A connection opens with a hello that names a section and its geometry, and from then on
//! serves that section only. A frame for another section, or any operation before the hello,
//! is answered [Status::BadRequest]. A frame that is not of this protocol at all closes the
//! connection.

use std::collections::HashMap;
use std::io::{self, BufReader, BufWriter};
use std::net::{Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use parking_lot::Mutex;
use sparkflash_kv::pool::wire::{
    FrameHeader, Hello, MAX_PROBE_UIDS, Op, PROTOCOL_VERSION, Status, batch_pages, read_frame,
    write_frame,
};
use sparkflash_kv::pool::{ModelFingerprint, POOL_ID_BYTES, PageDigest, PageUid};

use crate::config::KvpdConfig;
use crate::store::{OpenError, PoolStore, PutPage};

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

fn hello(store: &PoolStore, bound: &mut Option<Bound>, header: &FrameHeader, body: &[u8]) -> Reply {
    let hello = match Hello::decode(body) {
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
    if let Some(held) = bound
        && held.fingerprint != header.fingerprint
    {
        return bad("a connection serves one section; open another for another model");
    }
    match store.open_section(header.fingerprint, hello) {
        Ok(reply) => {
            *bound = Some(Bound {
                fingerprint: header.fingerprint,
                page_bytes: hello.page_bytes as usize,
            });
            (Status::Ok, reply.encode().to_vec())
        }
        Err(OpenError::GeometryMismatch(held)) => {
            (Status::GeometryMismatch, held.encode().to_vec())
        }
        Err(OpenError::BadGeometry(message)) => bad(message),
        Err(OpenError::Io(error)) => failed(&error),
    }
}

/// Carries out one request and builds its reply.
fn handle(
    store: &PoolStore,
    bound: &mut Option<Bound>,
    header: &FrameHeader,
    body: &[u8],
) -> Reply {
    if header.op == Op::Hello {
        return hello(store, bound, header, body);
    }
    let Some(section) = *bound else {
        return bad("the connection has not said hello");
    };
    if header.fingerprint != section.fingerprint {
        return bad("the frame names another section than the connection's hello");
    }
    let fingerprint = section.fingerprint;
    let batch = batch_pages(section.page_bytes);
    match header.op {
        Op::Hello => unreachable!("answered above"),
        Op::Probe => {
            let uids = match uids(body, MAX_PROBE_UIDS) {
                Ok(uids) => uids,
                Err(reply) => return reply,
            };
            match store.probe(fingerprint, &uids) {
                Ok(held) => (Status::Ok, held.into_iter().map(u8::from).collect()),
                Err(error) => failed(&error),
            }
        }
        Op::Get => {
            let uids = match uids(body, batch) {
                Ok(uids) => uids,
                Err(reply) => return reply,
            };
            let mut reply =
                Vec::with_capacity(uids.len() * (1 + POOL_ID_BYTES + section.page_bytes));
            for uid in uids {
                match store.get(fingerprint, uid) {
                    Ok(Some((digest, payload))) => {
                        reply.push(1);
                        reply.extend_from_slice(&digest.0);
                        reply.extend_from_slice(&payload);
                    }
                    Ok(None) => reply.push(0),
                    Err(error) => return failed(&error),
                }
            }
            (Status::Ok, reply)
        }
        Op::Put => {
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
            match store.put(fingerprint, &pages) {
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
    }
}

/// Serves one connection until the peer closes it.
fn serve_connection(store: &PoolStore, stream: TcpStream) -> io::Result<()> {
    stream.set_nodelay(true)?;
    let mut reader = BufReader::with_capacity(1 << 16, stream.try_clone()?);
    let mut writer = BufWriter::with_capacity(1 << 16, stream);
    let mut bound = None;
    loop {
        let (header, body) = match read_frame(&mut reader) {
            Ok(frame) => frame,
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(error) => return Err(error),
        };
        let (status, reply) = handle(store, &mut bound, &header, &body);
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

fn accept_loop(listener: &TcpListener, store: &Arc<PoolStore>, stop: &AtomicBool, live: &Live) {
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
        let table = Arc::clone(live);
        let spawned = thread::Builder::new()
            .name(format!("kvpd-conn-{id}"))
            .spawn(move || {
                tracing::debug!(%peer, "kvpd connection opened");
                if let Err(error) = serve_connection(&store, stream) {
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

/// A bound pool, not yet serving.
#[derive(Debug)]
pub struct Server {
    listener: TcpListener,
    store: Arc<PoolStore>,
}

impl Server {
    /// Opens the pool's storage (replaying every section's manifest) and binds its listener.
    ///
    /// # Errors
    /// Returns an error when the configuration is refused, the storage cannot be opened or
    /// the address cannot be bound.
    pub fn bind(config: &KvpdConfig) -> io::Result<Self> {
        config
            .validate()
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))?;
        let store = PoolStore::open(&config.root, config.disk_bytes, config.slab_bytes)?;
        let listener = TcpListener::bind(&config.listen)?;
        Ok(Self {
            listener,
            store: Arc::new(store),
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

    /// Serves until the process ends.
    pub fn run(self) {
        let stop = AtomicBool::new(false);
        let live = Live::default();
        accept_loop(&self.listener, &self.store, &stop, &live);
    }

    /// Serves on a thread of its own and returns a handle that stops it.
    ///
    /// # Errors
    /// Returns an error when the address cannot be read back or the thread cannot be started.
    pub fn spawn(self) -> io::Result<ServerHandle> {
        let addr = self.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let live = Live::default();
        let store = Arc::clone(&self.store);
        let thread = {
            let stop = Arc::clone(&stop);
            let live = Arc::clone(&live);
            thread::Builder::new()
                .name("kvpd-accept".to_owned())
                .spawn(move || accept_loop(&self.listener, &self.store, &stop, &live))?
        };
        Ok(ServerHandle {
            addr,
            store,
            stop,
            live,
            thread: Some(thread),
        })
    }
}

/// A pool serving on its own thread. Dropping the handle stops it.
#[derive(Debug)]
pub struct ServerHandle {
    addr: SocketAddr,
    store: Arc<PoolStore>,
    stop: Arc<AtomicBool>,
    live: Live,
    thread: Option<JoinHandle<()>>,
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

    /// Stops accepting, closes every connection and waits for their threads.
    ///
    /// Nothing is flushed here because nothing needs to be: a page the pool acknowledged was
    /// durable before the acknowledgement.
    pub fn shutdown(mut self) {
        self.stop_now();
    }

    fn stop_now(&mut self) {
        let Some(thread) = self.thread.take() else {
            return;
        };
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
        let _ = thread.join();
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop_now();
    }
}
