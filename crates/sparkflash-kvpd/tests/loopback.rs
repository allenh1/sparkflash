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

//! The pool end to end over loopback: a real `kvpd` on a real socket, driven by the consumer
//! side of `sparkflash-kv`.
//!
//! These are the gating tests of the pool's first milestone:
//!
//! * a page comes back byte for byte, across the wire and across a restart of the pool;
//! * a crash admits nothing the manifest did not make durable;
//! * a section refuses another page size, on the pool's side and on the consumer's;
//! * the replay guard holds through the pool tier;
//!
//! and, on top of them, the cache-level behaviour the milestone exists for: a prefix recorded
//! by one process is resumed by the next, and a pool that is away or has lost a page costs
//! cache hits and nothing else.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use sparkflash_kv::layout::{GLOBAL_PAGE_BYTES, MemoryBudget, PageId};
use sparkflash_kv::pool::auth::AUTH_BYTES;
use sparkflash_kv::pool::client::GET_FRAME_BYTES;
use sparkflash_kv::pool::wire::{
    FrameHeader, Hello, HelloReply, Op, PROTOCOL_VERSION, Status, read_frame, write_frame,
};
use sparkflash_kv::pool::{
    AuthKey, KV_LAYOUT_VERSION, ModelFingerprint, PageDigest, PageUid, PageUidBook, PoolClient,
    PoolConfig, PoolDiskBackend, PoolTier, PutStatus, chain_uids,
};
use sparkflash_kv::telemetry::KvStoreTelemetry;
use sparkflash_kv::tier::{InMemoryTier, Tier, TieredPageStore};
use sparkflash_kv::{KvCache, KvCacheConfig, KvError};
use sparkflash_kvpd::{
    Durability, KvpdConfig, SLOT_ALIGN, Server, ServerHandle, WAL_FILE, WAL_RECORD_BYTES, WalKind,
    encode_wal_record, section_dir, slab_path,
};

const SMALL_PAGE: usize = 4096;

fn fingerprint(name: &str) -> ModelFingerprint {
    ModelFingerprint::of(name, b"{\"layers\": 40}", b"tokenizer")
}

/// Starts a pool on a port of the system's choosing.
fn serve(root: &Path, disk_bytes: u64, slab_bytes: u64) -> ServerHandle {
    serve_at("127.0.0.1:0", root, disk_bytes, slab_bytes)
}

fn serve_at(listen: &str, root: &Path, disk_bytes: u64, slab_bytes: u64) -> ServerHandle {
    serve_with(&strict(listen, root, disk_bytes, slab_bytes))
}

/// A disk-only pool that makes every page durable before it acknowledges it, which is what
/// the first milestone's tests were written against.
fn strict(listen: &str, root: &Path, disk_bytes: u64, slab_bytes: u64) -> KvpdConfig {
    let mut config = KvpdConfig::new(root, disk_bytes);
    listen.clone_into(&mut config.listen);
    config.slab_bytes = slab_bytes;
    config.durability = Durability::Strict;
    config
}

fn serve_with(config: &KvpdConfig) -> ServerHandle {
    Server::bind(config)
        .expect("bind the pool")
        .spawn()
        .expect("serve the pool")
}

/// Opens a connection by hand and exchanges nonces, as every connection does before its hello.
fn raw_connect(addr: SocketAddr, model: ModelFingerprint) -> TcpStream {
    let mut stream = TcpStream::connect(addr).expect("connect");
    write_frame(
        &mut stream,
        Op::Challenge,
        Status::Ok,
        0,
        model,
        &[&[7u8; AUTH_BYTES]],
    )
    .expect("challenge");
    let (header, body) = read_frame(&mut stream).expect("the pool's nonce");
    assert_eq!(header.status, Status::Ok);
    assert_eq!(body.len(), AUTH_BYTES + 1);
    stream
}

/// Says hello by hand with no proof, which is what a pool with no secret expects.
fn raw_hello(
    stream: &mut TcpStream,
    request_id: u32,
    model: ModelFingerprint,
    hello: Hello,
) -> (FrameHeader, Vec<u8>) {
    write_frame(
        stream,
        Op::Hello,
        Status::Ok,
        request_id,
        model,
        &[&hello.encode(), &[0u8; AUTH_BYTES]],
    )
    .expect("hello");
    read_frame(stream).expect("reply")
}

fn pool_config(addr: SocketAddr, fingerprint: ModelFingerprint) -> PoolConfig {
    let mut config = PoolConfig::new(addr.to_string(), fingerprint);
    // The tests stop and start pools, and must not wait out a production retry interval.
    config.retry_interval = Duration::ZERO;
    config.io_timeout = Duration::from_secs(20);
    config
}

fn client(addr: SocketAddr, fingerprint: ModelFingerprint, page_bytes: usize) -> PoolClient {
    PoolClient::new(pool_config(addr, fingerprint), page_bytes)
}

fn payload(seed: u64, page_bytes: usize) -> Vec<u8> {
    (0..page_bytes)
        .map(|index| ((seed as usize * 131 + index * 7 + index / 251) % 253) as u8)
        .collect()
}

fn uid(seed: u64) -> PageUid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_le_bytes());
    bytes[8..].copy_from_slice(&(!seed).to_le_bytes());
    PageUid(bytes)
}

fn put_all(pool: &PoolClient, pages: &[(PageUid, Vec<u8>)]) -> Vec<PutStatus> {
    let request: Vec<(PageUid, &[u8])> = pages
        .iter()
        .map(|(uid, payload)| (*uid, payload.as_slice()))
        .collect();
    pool.put(&request).expect("put")
}

#[test]
fn a_page_comes_back_byte_for_byte_across_the_wire_and_a_restart() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("roundtrip");
    // Four pages a slab, so ten pages cross slab files.
    let slab_bytes = (GLOBAL_PAGE_BYTES * 4) as u64;
    let pages: Vec<(PageUid, Vec<u8>)> = (0..10u64)
        .map(|seed| (uid(seed), payload(seed, GLOBAL_PAGE_BYTES)))
        .collect();
    let uids: Vec<PageUid> = pages.iter().map(|(uid, _)| *uid).collect();

    let server = serve(root.path(), 1 << 30, slab_bytes);
    let pool = client(server.addr(), model, GLOBAL_PAGE_BYTES);
    assert_eq!(put_all(&pool, &pages), vec![PutStatus::Stored; 10]);
    assert_eq!(
        put_all(&pool, &pages),
        vec![PutStatus::Exists; 10],
        "a page the pool holds is not written twice"
    );
    let mut asked = uids.clone();
    asked.push(uid(999));
    let mut expected = vec![true; 10];
    expected.push(false);
    assert_eq!(pool.probe(&asked).expect("probe"), expected);
    let fetched = pool.get(&asked).expect("get");
    for ((_, sent), got) in pages.iter().zip(&fetched) {
        assert_eq!(got.as_deref(), Some(sent.as_slice()));
    }
    assert_eq!(fetched[10], None, "a page the pool never saw is a miss");
    let stat = pool.stat().expect("stat");
    assert_eq!(stat.section_pages, 10);
    assert_eq!(stat.puts, 10);
    assert_eq!(stat.put_dedups, 10);
    // A page holds a whole number of filesystem blocks, so that it can be given back.
    let slot_bytes = GLOBAL_PAGE_BYTES.div_ceil(SLOT_ALIGN as usize) * SLOT_ALIGN as usize;
    assert_eq!(stat.used_bytes, (slot_bytes * 10) as u64);
    assert_eq!(stat.digest_mismatches, 0);
    for slab in 0..3 {
        assert!(slab_path(&section_dir(root.path(), model), slab).exists());
    }
    server.shutdown();

    // The pool restarts from its manifest alone, and the bytes are the bytes.
    let server = serve(root.path(), 1 << 30, slab_bytes);
    let pool = client(server.addr(), model, GLOBAL_PAGE_BYTES);
    assert_eq!(pool.probe(&uids).expect("probe"), vec![true; 10]);
    for ((_, sent), got) in pages.iter().zip(pool.get(&uids).expect("get")) {
        assert_eq!(got.as_deref(), Some(sent.as_slice()));
    }
    // Another model's section does not see them.
    let other = client(
        server.addr(),
        fingerprint("another model"),
        GLOBAL_PAGE_BYTES,
    );
    assert_eq!(other.probe(&uids).expect("probe"), vec![false; 10]);

    assert_eq!(pool.delete(&uids[..3]).expect("delete"), 3);
    pool.sync().expect("sync");
    server.shutdown();
    let server = serve(root.path(), 1 << 30, slab_bytes);
    let pool = client(server.addr(), model, GLOBAL_PAGE_BYTES);
    let mut expected = vec![false; 3];
    expected.extend([true; 7]);
    assert_eq!(pool.probe(&uids).expect("probe"), expected);
    // A freed slot is reused, and what was in it before is not what comes back.
    let again = vec![(uid(100), payload(100, GLOBAL_PAGE_BYTES))];
    assert_eq!(put_all(&pool, &again), vec![PutStatus::Stored]);
    assert_eq!(
        pool.get(&[uid(100)]).expect("get")[0].as_deref(),
        Some(again[0].1.as_slice())
    );
    assert_eq!(
        pool.stat().expect("stat").used_bytes,
        (slot_bytes * 8) as u64,
        "a deleted page's room is given back, and the budget counts only pages held"
    );
}

#[test]
fn a_long_get_comes_back_in_place_over_pipelined_frames_with_its_misses_marked() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("pipelined");
    let page_bytes = 1 << 20;
    // More pages than three pipelined frames carry, so requests overlap, and every third page
    // was never stored, so the pool closes up misses inside each frame.
    let asked = 3 * GET_FRAME_BYTES / page_bytes + 5;
    let pages: Vec<(PageUid, Vec<u8>)> = (0..asked as u64)
        .filter(|seed| seed % 3 != 1)
        .map(|seed| (uid(seed), payload(seed, page_bytes)))
        .collect();
    let server = serve(root.path(), 1 << 30, 1 << 26);
    let pool = client(server.addr(), model, page_bytes);
    assert!(
        put_all(&pool, &pages)
            .iter()
            .all(|status| *status == PutStatus::Stored)
    );
    let uids: Vec<PageUid> = (0..asked as u64).map(uid).collect();
    let mut out = vec![0u8; asked * page_bytes];
    let held = pool.get_into(&uids, &mut out).expect("get");
    for (seed, (held, got)) in held.iter().zip(out.chunks_exact(page_bytes)).enumerate() {
        if seed % 3 == 1 {
            assert!(!held, "page {seed} was never stored");
        } else {
            assert!(held, "page {seed} is held");
            assert!(
                got == payload(seed as u64, page_bytes),
                "page {seed}'s bytes"
            );
        }
    }
    assert!(matches!(
        pool.get_into(&uids, &mut out[page_bytes..]),
        Err(KvError::InvalidLength { .. })
    ));
    // The connection is still in step: the same get on it answers the same.
    out.fill(0);
    assert_eq!(pool.get_into(&uids, &mut out).expect("again"), held);
    assert!(out[..page_bytes] == payload(0, page_bytes));
}

/// A pool that held two acknowledged pages when it stopped: slots 0 and 1 of slab 0.
fn seeded(root: &Path, model: ModelFingerprint) -> Vec<(PageUid, Vec<u8>)> {
    let pages: Vec<(PageUid, Vec<u8>)> = (0..2u64)
        .map(|seed| (uid(seed), payload(seed, SMALL_PAGE)))
        .collect();
    let server = serve(root, 1 << 24, 1 << 20);
    let pool = client(server.addr(), model, SMALL_PAGE);
    assert_eq!(put_all(&pool, &pages), vec![PutStatus::Stored; 2]);
    server.shutdown();
    pages
}

fn write_slot(root: &Path, model: ModelFingerprint, slot: u64, bytes: &[u8]) {
    let slab = OpenOptions::new()
        .write(true)
        .open(slab_path(&section_dir(root, model), 0))
        .expect("open slab");
    slab.write_all_at(bytes, slot * SMALL_PAGE as u64)
        .expect("write slot");
    slab.sync_all().expect("sync slab");
}

fn append_manifest(root: &Path, model: ModelFingerprint, bytes: &[u8]) {
    let mut manifest = OpenOptions::new()
        .append(true)
        .open(section_dir(root, model).join(WAL_FILE))
        .expect("open manifest");
    manifest.write_all(bytes).expect("append manifest");
    manifest.sync_all().expect("sync manifest");
}

fn manifest_len(root: &Path, model: ModelFingerprint) -> u64 {
    fs::metadata(section_dir(root, model).join(WAL_FILE))
        .expect("manifest")
        .len()
}

#[test]
fn a_crash_admits_nothing_the_manifest_did_not_make_durable() {
    let model = fingerprint("crash");
    let record = WAL_RECORD_BYTES as u64;

    // The crash came after the payload reached its slot and before its record was written.
    {
        let root = tempfile::tempdir().expect("root");
        let held = seeded(root.path(), model);
        let lost = payload(7, SMALL_PAGE);
        write_slot(root.path(), model, 2, &lost);
        let server = serve(root.path(), 1 << 24, 1 << 20);
        let pool = client(server.addr(), model, SMALL_PAGE);
        assert_eq!(
            pool.probe(&[uid(0), uid(1), uid(7)]).expect("probe"),
            vec![true, true, false],
            "a payload with no record is not a page"
        );
        assert_eq!(pool.get(&[uid(7)]).expect("get"), vec![None]);
        for (uid, sent) in &held {
            assert_eq!(
                pool.get(&[*uid]).expect("get")[0].as_deref(),
                Some(sent.as_slice())
            );
        }
        // Its slot is free again: the next page takes it and no new slot is allocated.
        let next = vec![(uid(8), payload(8, SMALL_PAGE))];
        assert_eq!(put_all(&pool, &next), vec![PutStatus::Stored]);
        assert_eq!(pool.stat().expect("stat").used_bytes, 3 * SMALL_PAGE as u64);
        assert_eq!(
            pool.get(&[uid(8)]).expect("get")[0].as_deref(),
            Some(next[0].1.as_slice())
        );
    }

    // The crash tore the record itself: the payload is whole, the record is not.
    {
        let root = tempfile::tempdir().expect("root");
        seeded(root.path(), model);
        let lost = payload(7, SMALL_PAGE);
        write_slot(root.path(), model, 2, &lost);
        let whole = encode_wal_record(WalKind::Admit, 2, uid(7), PageDigest::of(&lost));
        append_manifest(root.path(), model, &whole[..40]);
        assert_eq!(manifest_len(root.path(), model), 2 * record + 40);

        let server = serve(root.path(), 1 << 24, 1 << 20);
        let pool = client(server.addr(), model, SMALL_PAGE);
        assert_eq!(
            pool.probe(&[uid(0), uid(1), uid(7)]).expect("probe"),
            vec![true, true, false],
            "a torn record admits nothing"
        );
        assert_eq!(
            manifest_len(root.path(), model),
            2 * record,
            "the torn tail was cut off"
        );
        // A page admitted after the tear is found again by the next replay: the tear did not
        // leave later records off the record boundary.
        let next = vec![(uid(9), payload(9, SMALL_PAGE))];
        assert_eq!(put_all(&pool, &next), vec![PutStatus::Stored]);
        server.shutdown();
        let server = serve(root.path(), 1 << 24, 1 << 20);
        let pool = client(server.addr(), model, SMALL_PAGE);
        assert_eq!(
            pool.get(&[uid(9)]).expect("get")[0].as_deref(),
            Some(next[0].1.as_slice())
        );
        assert_eq!(pool.probe(&[uid(7)]).expect("probe"), vec![false]);
    }

    // A damaged record ends the replay: nothing after it is admitted, whole or not.
    {
        let root = tempfile::tempdir().expect("root");
        seeded(root.path(), model);
        let first = payload(7, SMALL_PAGE);
        let second = payload(8, SMALL_PAGE);
        write_slot(root.path(), model, 2, &first);
        write_slot(root.path(), model, 3, &second);
        let mut damaged = encode_wal_record(WalKind::Admit, 2, uid(7), PageDigest::of(&first));
        damaged[20] ^= 0x40;
        append_manifest(root.path(), model, &damaged);
        append_manifest(
            root.path(),
            model,
            &encode_wal_record(WalKind::Admit, 3, uid(8), PageDigest::of(&second)),
        );
        let server = serve(root.path(), 1 << 24, 1 << 20);
        let pool = client(server.addr(), model, SMALL_PAGE);
        assert_eq!(
            pool.probe(&[uid(0), uid(1), uid(7), uid(8)])
                .expect("probe"),
            vec![true, true, false, false]
        );
        assert_eq!(manifest_len(root.path(), model), 2 * record);
    }

    // A whole record naming a slot the slab file never reached: no payload can be there.
    {
        let root = tempfile::tempdir().expect("root");
        seeded(root.path(), model);
        let never = payload(7, SMALL_PAGE);
        append_manifest(
            root.path(),
            model,
            &encode_wal_record(WalKind::Admit, 40, uid(7), PageDigest::of(&never)),
        );
        let server = serve(root.path(), 1 << 24, 1 << 20);
        let pool = client(server.addr(), model, SMALL_PAGE);
        assert_eq!(
            pool.probe(&[uid(0), uid(1), uid(7)]).expect("probe"),
            vec![true, true, false]
        );
    }
}

#[test]
fn stored_bytes_that_no_longer_match_their_digest_are_never_served() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("bit rot");
    let held = seeded(root.path(), model);
    // The disk gave back other bytes for slot 1.
    let mut rotten = held[1].1.clone();
    rotten[SMALL_PAGE / 2] ^= 1;
    write_slot(root.path(), model, 1, &rotten);

    let server = serve(root.path(), 1 << 24, 1 << 20);
    let pool = client(server.addr(), model, SMALL_PAGE);
    assert_eq!(
        pool.probe(&[uid(0), uid(1)]).expect("probe"),
        vec![true, true],
        "replay does not read payloads, so the manifest still names the page"
    );
    let fetched = pool.get(&[uid(0), uid(1)]).expect("get");
    assert_eq!(fetched[0].as_deref(), Some(held[0].1.as_slice()));
    assert_eq!(fetched[1], None, "the pool checks before it sends");
    assert_eq!(pool.probe(&[uid(1)]).expect("probe"), vec![false]);
    let stat = pool.stat().expect("stat");
    assert_eq!(stat.digest_mismatches, 1);
    assert_eq!(stat.section_pages, 1);

    // The same check on the way in: a payload that is not what its digest says is refused.
    let mut stream = raw_connect(server.addr(), model);
    let hello = Hello {
        protocol_version: PROTOCOL_VERSION,
        layout_version: KV_LAYOUT_VERSION,
        page_bytes: SMALL_PAGE as u32,
    };
    assert_eq!(raw_hello(&mut stream, 1, model, hello).0.status, Status::Ok);
    let body = payload(5, SMALL_PAGE);
    let wrong = PageDigest::of(&payload(6, SMALL_PAGE));
    write_frame(
        &mut stream,
        Op::Put,
        Status::Ok,
        2,
        model,
        &[&[PoolTier::Disk as u8], &uid(5).0, &wrong.0, &body],
    )
    .expect("put");
    let (header, reply) = read_frame(&mut stream).expect("reply");
    assert_eq!(header.status, Status::Ok);
    assert_eq!(reply, vec![PutStatus::DigestMismatch as u8]);
    assert_eq!(pool.probe(&[uid(5)]).expect("probe"), vec![false]);
}

#[test]
fn a_section_refuses_another_page_size_on_both_sides() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("geometry");
    let server = serve(root.path(), 1 << 24, 1 << 20);
    let first = client(server.addr(), model, SMALL_PAGE);
    first
        .check()
        .expect("the first consumer fixes the section's geometry");
    assert_eq!(
        put_all(&first, &[(uid(1), payload(1, SMALL_PAGE))]),
        vec![PutStatus::Stored]
    );

    // The pool's side: the same model under another page size is refused at the hello, and
    // the refusal says what the section holds.
    let second = client(server.addr(), model, SMALL_PAGE * 2);
    let refused = second.check().expect_err("another page size");
    let KvError::PoolRefused(message) = &refused else {
        panic!("expected a refusal, got {refused}");
    };
    assert!(message.contains("4096-byte pages"), "{message}");
    assert!(message.contains("8192-byte pages"), "{message}");
    assert!(
        matches!(second.probe(&[uid(1)]), Err(KvError::PoolRefused(_))),
        "a refused consumer reads nothing"
    );
    let mut stream = raw_connect(server.addr(), model);
    let hello = Hello {
        protocol_version: PROTOCOL_VERSION,
        layout_version: KV_LAYOUT_VERSION,
        page_bytes: (SMALL_PAGE * 2) as u32,
    };
    let (header, body) = raw_hello(&mut stream, 1, model, hello);
    assert_eq!(header.status, Status::GeometryMismatch);
    let held = Hello::decode(&body).expect("the section's geometry");
    assert_eq!(held.page_bytes, SMALL_PAGE as u32);
    assert_eq!(held.layout_version, KV_LAYOUT_VERSION);
    // The refused connection is bound to nothing: a request on it is out of order.
    write_frame(&mut stream, Op::Probe, Status::Ok, 2, model, &[&uid(1).0]).expect("probe");
    assert_eq!(
        read_frame(&mut stream).expect("reply").0.status,
        Status::BadRequest
    );
    // So is another layout version at the same page size.
    let mut stream = raw_connect(server.addr(), model);
    let hello = Hello {
        protocol_version: PROTOCOL_VERSION,
        layout_version: KV_LAYOUT_VERSION + 1,
        page_bytes: SMALL_PAGE as u32,
    };
    assert_eq!(
        raw_hello(&mut stream, 1, model, hello).0.status,
        Status::GeometryMismatch
    );
    // And a put whose payload is not one page of the agreed size, on a good connection.
    let mut stream = raw_connect(server.addr(), model);
    let hello = Hello {
        protocol_version: PROTOCOL_VERSION,
        layout_version: KV_LAYOUT_VERSION,
        page_bytes: SMALL_PAGE as u32,
    };
    assert_eq!(raw_hello(&mut stream, 1, model, hello).0.status, Status::Ok);
    let long = payload(2, SMALL_PAGE * 2);
    write_frame(
        &mut stream,
        Op::Put,
        Status::Ok,
        2,
        model,
        &[
            &[PoolTier::Disk as u8],
            &uid(2).0,
            &PageDigest::of(&long).0,
            &long,
        ],
    )
    .expect("put");
    assert_eq!(
        read_frame(&mut stream).expect("reply").0.status,
        Status::BadRequest
    );
    // The section still holds exactly what the first consumer put there.
    assert_eq!(first.stat().expect("stat").section_pages, 1);
    // The section's geometry outlives the pool process.
    server.shutdown();
    let server = serve(root.path(), 1 << 24, 1 << 20);
    let second = client(server.addr(), model, SMALL_PAGE * 2);
    assert!(matches!(second.check(), Err(KvError::PoolRefused(_))));
    server.shutdown();

    // The consumer's side: a pool that answers the hello Ok for another page size is not
    // believed.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let liar = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let (header, _) = read_frame(&mut stream).expect("challenge");
        write_frame(
            &mut stream,
            Op::Challenge,
            Status::Ok,
            header.request_id,
            header.fingerprint,
            &[&[9u8; AUTH_BYTES], &[0u8]],
        )
        .expect("nonce");
        let (header, _) = read_frame(&mut stream).expect("hello");
        let reply = HelloReply {
            protocol_version: PROTOCOL_VERSION,
            page_bytes: (SMALL_PAGE * 2) as u32,
            section_pages: 0,
            pool_pages: 0,
            capacity_bytes: 1 << 30,
            ram_capacity_bytes: 0,
        };
        write_frame(
            &mut stream,
            Op::Hello,
            Status::Ok,
            header.request_id,
            header.fingerprint,
            &[&reply.encode(), &[0u8; AUTH_BYTES]],
        )
        .expect("reply");
    });
    let consumer = client(addr, model, SMALL_PAGE);
    let refused = consumer.check().expect_err("a pool with another page size");
    assert!(matches!(refused, KvError::PoolRefused(_)), "{refused}");
    liar.join().expect("the lying pool");
}

#[test]
fn a_request_before_the_hello_or_for_another_section_is_refused() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("order");
    let server = serve(root.path(), 1 << 24, 1 << 20);
    let mut stream = TcpStream::connect(server.addr()).expect("connect");
    write_frame(&mut stream, Op::Stat, Status::Ok, 1, model, &[]).expect("stat");
    assert_eq!(
        read_frame(&mut stream).expect("reply").0.status,
        Status::BadRequest
    );
    let hello = Hello {
        protocol_version: PROTOCOL_VERSION,
        layout_version: KV_LAYOUT_VERSION,
        page_bytes: SMALL_PAGE as u32,
    };
    // A hello with no exchange of nonces before it is out of order too.
    assert_eq!(
        raw_hello(&mut stream, 2, model, hello).0.status,
        Status::BadRequest
    );
    drop(stream);
    let mut stream = raw_connect(server.addr(), model);
    let newer = Hello {
        protocol_version: PROTOCOL_VERSION + 1,
        ..hello
    };
    assert_eq!(
        raw_hello(&mut stream, 2, model, newer).0.status,
        Status::Unsupported
    );
    assert_eq!(raw_hello(&mut stream, 3, model, hello).0.status, Status::Ok);
    let other = fingerprint("another model");
    write_frame(&mut stream, Op::Probe, Status::Ok, 4, other, &[&uid(1).0]).expect("probe");
    assert_eq!(
        read_frame(&mut stream).expect("reply").0.status,
        Status::BadRequest
    );
    write_frame(
        &mut stream,
        Op::Probe,
        Status::Ok,
        5,
        model,
        &[&uid(1).0[..7]],
    )
    .expect("probe");
    assert_eq!(
        read_frame(&mut stream).expect("reply").0.status,
        Status::BadRequest
    );
    // The connection is still good after every refusal.
    write_frame(&mut stream, Op::Probe, Status::Ok, 6, model, &[&uid(1).0]).expect("probe");
    let (header, body) = read_frame(&mut stream).expect("reply");
    assert_eq!(
        (header.status, header.request_id, body),
        (Status::Ok, 6, vec![0u8])
    );
}

#[test]
fn a_full_pool_evicts_its_least_recently_used_page_and_says_so() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("full");
    // Room for exactly three pages.
    let server = serve(root.path(), (SMALL_PAGE * 3) as u64, 1 << 20);
    let pool = client(server.addr(), model, SMALL_PAGE);
    let pages: Vec<(PageUid, Vec<u8>)> = (0..3u64)
        .map(|seed| (uid(seed), payload(seed, SMALL_PAGE)))
        .collect();
    assert_eq!(put_all(&pool, &pages), vec![PutStatus::Stored; 3]);
    // Page 0 is read, so page 1 is now the one used longest ago.
    assert!(pool.get(&[uid(0)]).expect("get")[0].is_some());
    let fourth = vec![(uid(3), payload(3, SMALL_PAGE))];
    assert_eq!(put_all(&pool, &fourth), vec![PutStatus::Stored]);
    assert_eq!(
        pool.probe(&[uid(0), uid(1), uid(2), uid(3)])
            .expect("probe"),
        vec![true, false, true, true]
    );
    let stat = pool.stat().expect("stat");
    assert_eq!(stat.evictions, 1);
    assert_eq!(stat.used_bytes, (SMALL_PAGE * 3) as u64, "the budget held");
    assert_eq!(
        pool.get(&[uid(3)]).expect("get")[0].as_deref(),
        Some(fourth[0].1.as_slice())
    );
    // The eviction is in the manifest: a restart does not bring page 1 back over page 3's bytes.
    server.shutdown();
    let server = serve(root.path(), (SMALL_PAGE * 3) as u64, 1 << 20);
    let pool = client(server.addr(), model, SMALL_PAGE);
    assert_eq!(
        pool.probe(&[uid(0), uid(1), uid(2), uid(3)])
            .expect("probe"),
        vec![true, false, true, true]
    );
    server.shutdown();
}

#[test]
fn a_full_pool_makes_room_from_whichever_model_was_used_longest_ago() {
    let root = tempfile::tempdir().expect("root");
    let (old, new) = (fingerprint("old model"), fingerprint("new model"));
    // Room for four pages across every model.
    let server = serve(root.path(), (SMALL_PAGE * 4) as u64, 1 << 20);
    let first = client(server.addr(), old, SMALL_PAGE);
    let second = client(server.addr(), new, SMALL_PAGE);
    let pages = |base: u64| -> Vec<(PageUid, Vec<u8>)> {
        (base..base + 3)
            .map(|seed| (uid(seed), payload(seed, SMALL_PAGE)))
            .collect()
    };
    assert_eq!(put_all(&first, &pages(0)), vec![PutStatus::Stored; 3]);
    assert_eq!(put_all(&second, &pages(100)), vec![PutStatus::Stored; 3]);
    // The new model's three pages took the one free slot and the old model's two oldest pages; the old model's newest page and all of the new model's stay.
    assert_eq!(
        first.probe(&[uid(0), uid(1), uid(2)]).expect("probe"),
        vec![false, false, true]
    );
    assert_eq!(
        second
            .probe(&[uid(100), uid(101), uid(102)])
            .expect("probe"),
        vec![true; 3]
    );
    // Using the old model's page keeps it: the next put takes the new model's oldest instead.
    assert!(first.get(&[uid(2)]).expect("get")[0].is_some());
    assert_eq!(
        put_all(&first, &[(uid(3), payload(3, SMALL_PAGE))]),
        vec![PutStatus::Stored]
    );
    assert_eq!(
        first.probe(&[uid(2), uid(3)]).expect("probe"),
        vec![true, true]
    );
    assert_eq!(
        second
            .probe(&[uid(100), uid(101), uid(102)])
            .expect("probe"),
        vec![false, true, true]
    );
    let stat = first.stat().expect("stat");
    assert_eq!(stat.evictions, 3);
    assert_eq!(stat.pool_pages, 4);
    assert!(
        stat.used_bytes <= (SMALL_PAGE * 4) as u64,
        "the budget held"
    );
    // Every page that stayed is still its own bytes, in both sections, across a restart.
    server.shutdown();
    let server = serve(root.path(), (SMALL_PAGE * 4) as u64, 1 << 20);
    let first = client(server.addr(), old, SMALL_PAGE);
    let second = client(server.addr(), new, SMALL_PAGE);
    for (pool, seeds) in [(&first, [2u64, 3]), (&second, [101, 102])] {
        for seed in seeds {
            assert_eq!(
                pool.get(&[uid(seed)]).expect("get")[0].as_deref(),
                Some(payload(seed, SMALL_PAGE).as_slice()),
                "page {seed}"
            );
        }
    }
    assert_eq!(first.stat().expect("stat").pool_pages, 4);
    server.shutdown();
}

fn store_with_pool(
    addr: SocketAddr,
    model: ModelFingerprint,
) -> (
    TieredPageStore,
    Arc<KvStoreTelemetry>,
    PageUidBook,
    Arc<PoolClient>,
) {
    let telemetry = Arc::new(KvStoreTelemetry::default());
    let pool = Arc::new(client(addr, model, GLOBAL_PAGE_BYTES));
    let book = PageUidBook::new();
    let store = TieredPageStore::with_pool(
        Box::new(InMemoryTier::new(Tier::Uma, GLOBAL_PAGE_BYTES, 1)),
        Box::new(InMemoryTier::new(Tier::Dram, GLOBAL_PAGE_BYTES, 1)),
        Box::new(InMemoryTier::new(Tier::Nvme, GLOBAL_PAGE_BYTES, 1)),
        Some(Box::new(PoolDiskBackend::new(
            Arc::clone(&pool),
            book.clone(),
        ))),
        Arc::clone(&telemetry),
    )
    .expect("store");
    (store, telemetry, book, pool)
}

#[test]
fn the_replay_guard_holds_through_the_pool_backend() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("replay");
    let server = serve(root.path(), 1 << 30, 1 << 26);
    let (mut store, telemetry, book, pool) = store_with_pool(server.addr(), model);
    let protected = HashSet::new();
    for page in 0..6u64 {
        book.bind(PageId(page), uid(page));
    }
    // Three local slots and four pages: the oldest spills to the pool.
    for page in 0..4u64 {
        store
            .insert(PageId(page), &payload(page, GLOBAL_PAGE_BYTES), &protected)
            .expect("insert");
    }
    assert_eq!(store.resident(Tier::PoolDisk), 1);
    assert_eq!(telemetry.snapshot().pool_spills, 1);
    assert_eq!(pool.stat().expect("stat").puts, 1);
    store.check_invariants().expect("invariants");

    let scope = store.begin_replay();
    // Through the store: a publish that would have spilled a page to the pool.
    let refused = store
        .insert(PageId(4), &payload(4, GLOBAL_PAGE_BYTES), &protected)
        .expect_err("a replay must not publish global KV");
    assert!(
        matches!(refused, KvError::ReplayWroteGlobalKv(PageId(4))),
        "{refused}"
    );
    // Through an import, which is the resume path's publish.
    let refused = store
        .import(PageId(4), &payload(4, GLOBAL_PAGE_BYTES), &protected)
        .expect_err("a replay must not import global KV");
    assert!(
        matches!(refused, KvError::ReplayWroteGlobalKv(PageId(4))),
        "{refused}"
    );
    // And straight at the pool tier, past the store's own check.
    let refused = store
        .backend(Tier::PoolDisk)
        .write_page(PageId(5), &payload(5, GLOBAL_PAGE_BYTES))
        .expect_err("a replay must not reach the pool");
    assert!(
        matches!(refused, KvError::ReplayWroteGlobalKv(PageId(5))),
        "{refused}"
    );
    assert_eq!(telemetry.snapshot().replay_global_kv_writes, 3);
    // Nothing left the machine: the pool saw no put of any kind while the scope was open.
    let stat = pool.stat().expect("stat");
    assert_eq!((stat.puts, stat.put_dedups, stat.put_refusals), (1, 0, 0));
    assert_eq!(
        pool.probe(&[uid(4), uid(5)]).expect("probe"),
        vec![false, false]
    );
    assert_eq!(store.resident(Tier::PoolDisk), 1);
    store.check_invariants().expect("invariants");
    drop(scope);

    // Outside the scope the same write goes through, and the guard counted nothing more.
    store
        .insert(PageId(4), &payload(4, GLOBAL_PAGE_BYTES), &protected)
        .expect("insert after the replay");
    assert_eq!(store.resident(Tier::PoolDisk), 2);
    assert_eq!(pool.stat().expect("stat").puts, 2);
    assert_eq!(telemetry.snapshot().replay_global_kv_writes, 3);
    // A read inside a replay is not a publish and is not refused.
    let scope = store.begin_replay();
    let mut out = vec![0u8; GLOBAL_PAGE_BYTES];
    store
        .backend(Tier::PoolDisk)
        .read_page(PageId(0), &mut out)
        .expect("read inside a replay");
    assert_eq!(out, payload(0, GLOBAL_PAGE_BYTES));
    drop(scope);
}

fn cache_config(uma: u64, dram: u64, nvme: u64, pool: Option<PoolConfig>) -> KvCacheConfig {
    KvCacheConfig {
        budget: MemoryBudget::new(1 << 40, 1 << 20).expect("budget"),
        uma_pages: uma,
        dram_pages: dram,
        nvme_pages: nvme,
        swa_tail_slots: 2,
        nvme_path: None,
        pool,
    }
}

fn block_bytes(block: usize) -> Vec<u8> {
    (0..GLOBAL_PAGE_BYTES)
        .map(|index| ((block * 29 + index * 11 + index / 127) % 249) as u8)
        .collect()
}

fn fill(block: usize, out: &mut [u8]) -> Result<(), KvError> {
    out.copy_from_slice(&block_bytes(block));
    Ok(())
}

fn prompt(seed: u32, len: usize) -> Vec<u32> {
    (0..len)
        .map(|index| seed.wrapping_add((index as u32).wrapping_mul(40_503)))
        .collect()
}

#[test]
fn a_recorded_prefix_is_resumed_by_a_fresh_cache() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("resume");
    let server = serve(root.path(), 1 << 30, 1 << 26);
    let tokens = prompt(11, 64 * 5 + 7);

    // The first process: prefill, then record.
    {
        let cache = KvCache::new(cache_config(
            8,
            8,
            8,
            Some(pool_config(server.addr(), model)),
        ))
        .expect("cache");
        assert_eq!(
            cache
                .cache_prefix(&tokens, fill)
                .expect("prefill")
                .pages_added,
            5
        );
        let recorded = cache.archive_prefix(&tokens).expect("record");
        assert_eq!(recorded.pages_in_prefix, 5);
        assert_eq!(recorded.pages_stored, 5);
        assert!(
            recorded.is_complete() && !recorded.pool_away,
            "{recorded:?}"
        );
        // Recording is a copy: the pages are where they were, and a second record writes nothing.
        assert_eq!(cache.resident_pages(Tier::Uma), 5);
        assert_eq!(cache.resident_pages(Tier::PoolDisk), 0);
        let again = cache.archive_prefix(&tokens).expect("record again");
        assert_eq!((again.pages_stored, again.pages_already_held), (0, 5));
    }
    // The pool restarts too: a planned reboot of everything.
    server.shutdown();
    let server = serve(root.path(), 1 << 30, 1 << 26);

    // The next process starts cold and resumes.
    let cache = KvCache::new(cache_config(
        8,
        8,
        8,
        Some(pool_config(server.addr(), model)),
    ))
    .expect("cache");
    let cold = cache.begin_sequence(&tokens).expect("plan");
    assert_eq!(cold.plan.global_kv_cached_tokens, 0);
    drop(cold);
    let resumed = cache.resume_prefix(&tokens).expect("resume");
    assert_eq!(resumed.pages_local, 0);
    assert_eq!(resumed.pages_probed, 5);
    assert_eq!(resumed.pages_held, 5);
    assert_eq!(resumed.pages_imported, 5);
    assert_eq!(resumed.cached_tokens, 320);
    assert!(!resumed.pool_away);
    assert_eq!(cache.resident_pages(Tier::Nvme), 5, "imports land in NVMe");
    // Byte for byte what the first process wrote, read before anything is promoted.
    let mut out = vec![0u8; GLOBAL_PAGE_BYTES];
    for block in 0..5 {
        assert_eq!(
            cache
                .read_page(PageId(block as u64), &mut out)
                .expect("read"),
            Tier::Nvme
        );
        assert_eq!(out, block_bytes(block), "block {block}");
    }
    let warm = cache.begin_sequence(&tokens).expect("plan");
    assert_eq!(warm.plan.global_kv_cached_tokens, 320);
    assert_eq!(warm.plan.nvme_restored_tokens, 320);
    assert_eq!(warm.plan.uncached_suffix_tokens, 7);
    drop(warm);
    cache.check_invariants().expect("invariants");
    // Resuming what is already local asks the pool nothing.
    let nothing = cache.resume_prefix(&tokens).expect("resume again");
    assert_eq!(
        (
            nothing.pages_local,
            nothing.pages_probed,
            nothing.pages_imported
        ),
        (5, 0, 0)
    );

    // Another prompt that shares the first two pages resumes exactly those.
    let mut forked = tokens.clone();
    forked[64 * 2 + 3] ^= 1;
    let other = KvCache::new(cache_config(
        8,
        8,
        8,
        Some(pool_config(server.addr(), model)),
    ))
    .expect("cache");
    let partial = other.resume_prefix(&forked).expect("resume a fork");
    assert_eq!(partial.pages_probed, 5);
    assert_eq!(partial.pages_held, 2);
    assert_eq!(partial.pages_imported, 2);
    assert_eq!(partial.cached_tokens, 128);

    // Another model sees none of it, whatever the tokens.
    let stranger = KvCache::new(cache_config(
        8,
        8,
        8,
        Some(pool_config(server.addr(), fingerprint("another model"))),
    ))
    .expect("cache");
    let none = stranger
        .resume_prefix(&tokens)
        .expect("resume as another model");
    assert_eq!((none.pages_held, none.pages_imported), (0, 0));

    // A cache with no pool says so instead of pretending.
    let alone = KvCache::new(cache_config(8, 8, 8, None)).expect("cache");
    assert!(matches!(
        alone.resume_prefix(&tokens),
        Err(KvError::Unsupported(_))
    ));
    assert!(matches!(
        alone.archive_prefix(&tokens),
        Err(KvError::Unsupported(_))
    ));
}

#[test]
fn a_hole_in_the_recorded_prefix_ends_the_resume_at_the_hole() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("hole");
    let server = serve(root.path(), 1 << 30, 1 << 26);
    let tokens = prompt(23, 64 * 4 + 1);
    {
        let cache = KvCache::new(cache_config(
            8,
            8,
            8,
            Some(pool_config(server.addr(), model)),
        ))
        .expect("cache");
        cache.cache_prefix(&tokens, fill).expect("prefill");
        assert!(cache.archive_prefix(&tokens).expect("record").is_complete());
    }
    // The pool loses the third page.
    let uids = chain_uids(model, &tokens);
    assert_eq!(uids.len(), 4);
    let direct = client(server.addr(), model, GLOBAL_PAGE_BYTES);
    assert_eq!(direct.delete(&uids[2..3]).expect("delete"), 1);

    let cache = KvCache::new(cache_config(
        8,
        8,
        8,
        Some(pool_config(server.addr(), model)),
    ))
    .expect("cache");
    let resumed = cache.resume_prefix(&tokens).expect("resume");
    assert_eq!(
        resumed.pages_held, 2,
        "a prefix is usable up to its first gap"
    );
    assert_eq!(resumed.pages_imported, 2);
    assert_eq!(resumed.cached_tokens, 128);
    let plan = cache.begin_sequence(&tokens).expect("plan");
    assert_eq!(plan.plan.global_kv_cached_tokens, 128);
    assert_eq!(plan.plan.uncached_suffix_tokens, 64 * 2 + 1);
}

#[test]
fn a_pool_that_is_away_costs_cache_hits_and_nothing_else() {
    let model = fingerprint("away");
    // An address nothing listens on.
    let vacant = {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.local_addr().expect("addr")
    };
    let cache = KvCache::new(cache_config(1, 1, 1, Some(pool_config(vacant, model))))
        .expect("a cache is built whether or not its pool is there");
    assert!(cache.snapshot().pool.expect("pool telemetry").degraded);

    // Four one-page prompts into three local slots: the fourth wants to spill, the pool is
    // away, and the cache evicts as it would with no pool at all.
    let prompts: Vec<Vec<u32>> = (0..4).map(|seed| prompt(seed * 7_919 + 1, 65)).collect();
    let mut evicted = 0;
    for tokens in &prompts {
        evicted += cache
            .cache_prefix(tokens, fill)
            .expect("prefill")
            .pages_evicted;
    }
    assert_eq!(evicted, 1);
    assert_eq!(cache.page_count(), 3);
    assert_eq!(cache.resident_pages(Tier::PoolDisk), 0);
    let snapshot = cache.snapshot();
    assert!(snapshot.store.pool_refusals >= 1);
    assert_eq!(snapshot.store.pool_spills, 0);
    cache.check_invariants().expect("invariants");

    let recorded = cache
        .archive_prefix(&prompts[3])
        .expect("record with the pool away");
    assert!(recorded.pool_away);
    assert_eq!(recorded.pages_stored, 0);
    let resumed = cache
        .resume_prefix(&prompts[0])
        .expect("resume with the pool away");
    assert!(resumed.pool_away);
    assert_eq!(resumed.pages_imported, 0);
    // The newest prompt is still served from local tiers.
    let plan = cache.begin_sequence(&prompts[3]).expect("plan");
    assert_eq!(plan.plan.global_kv_cached_tokens, 64);
    drop(plan);

    // The pool comes up where the cache was told it would be, and the cache uses it.
    let root = tempfile::tempdir().expect("root");
    let server = serve_at(&vacant.to_string(), root.path(), 1 << 30, 1 << 26);
    let recorded = cache.archive_prefix(&prompts[3]).expect("record");
    assert!(!recorded.pool_away, "{recorded:?}");
    assert_eq!(recorded.pages_stored, 1);
    assert!(!cache.snapshot().pool.expect("pool telemetry").degraded);
    // And goes away again mid-life.
    server.shutdown();
    let recorded = cache
        .archive_prefix(&prompts[2])
        .expect("record with the pool gone");
    assert!(recorded.pool_away);
    assert!(cache.snapshot().pool.expect("pool telemetry").degraded);
}

#[test]
fn a_spilled_page_is_promoted_back_whole_and_a_lost_one_is_prefilled_again() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("spill");
    let server = serve(root.path(), 1 << 30, 1 << 26);
    let cache = KvCache::new(cache_config(
        1,
        1,
        1,
        Some(pool_config(server.addr(), model)),
    ))
    .expect("cache");
    let tokens = prompt(31, 64 * 4 + 9);

    // Four pages into three local slots: the first spills to the pool instead of being evicted.
    let outcome = cache.cache_prefix(&tokens, fill).expect("prefill");
    assert_eq!((outcome.pages_added, outcome.pages_evicted), (4, 0));
    assert_eq!(cache.page_count(), 4);
    assert_eq!(cache.resident_pages(Tier::PoolDisk), 1);
    assert_eq!(cache.snapshot().store.pool_spills, 1);
    let mut out = vec![0u8; GLOBAL_PAGE_BYTES];
    let remote = cache
        .read_page(PageId(0), &mut out)
        .expect_err("a pooled page");
    assert!(
        matches!(remote, KvError::PageRemote(PageId(0))),
        "the read path never goes to the network: {remote}"
    );
    cache.check_invariants().expect("invariants");

    // Admission brings the prefix back, each page through UMA in turn.
    let sequence = cache.begin_sequence(&tokens).expect("plan");
    assert_eq!(sequence.plan.global_kv_cached_tokens, 256);
    drop(sequence);
    assert!(cache.snapshot().store.pool_reads >= 1);
    assert_eq!(cache.page_count(), 4);
    cache.check_invariants().expect("invariants");
    // Every page that is local now is byte for byte what was written, whichever way it went.
    let mut local = 0;
    for block in 0..4 {
        match cache.read_page(PageId(block as u64), &mut out) {
            Ok(_) => {
                assert_eq!(out, block_bytes(block), "block {block}");
                local += 1;
            }
            Err(KvError::PageRemote(_)) => {}
            Err(other) => panic!("block {block}: {other}"),
        }
    }
    assert_eq!(local, 3);

    // The pool loses everything this cache spilled. The next admission finds the first gap,
    // drops the prefix from there, and the prompt is simply prefilled again.
    let direct = client(server.addr(), model, GLOBAL_PAGE_BYTES);
    let uids = chain_uids(model, &tokens);
    assert!(direct.delete(&uids).expect("delete") >= 1);
    let sequence = cache.begin_sequence(&tokens).expect("plan after the loss");
    let cached = sequence.plan.global_kv_cached_tokens;
    drop(sequence);
    assert!(cached < 256, "the lost page ended the usable prefix");
    assert!(
        cache.page_count() < 4,
        "the lost page and what hung off it left the index"
    );
    cache.check_invariants().expect("invariants");
    let outcome = cache.cache_prefix(&tokens, fill).expect("prefill again");
    assert_eq!(outcome.pages_added + outcome.pages_reused, 4);
    assert_eq!(cache.page_count(), 4);
    let sequence = cache.begin_sequence(&tokens).expect("plan");
    assert_eq!(sequence.plan.global_kv_cached_tokens, 256);
    drop(sequence);
    cache.check_invariants().expect("invariants");

    // The pool goes away with pages of this cache in it: admission serves what it can reach
    // and keeps the rest indexed for when the pool is back.
    server.shutdown();
    let before = cache.page_count();
    let sequence = cache
        .begin_sequence(&tokens)
        .expect("plan with the pool away");
    assert!(sequence.plan.global_kv_cached_tokens <= 256);
    drop(sequence);
    assert_eq!(cache.page_count(), before, "an absence is not a loss");
    cache.check_invariants().expect("invariants");
}

/// The `kvpd` binary, running. Killed (not asked to stop) when dropped.
struct Daemon(std::process::Child);

impl Daemon {
    /// Starts the daemon and waits until it answers.
    fn start(addr: SocketAddr, root: &Path, extra: &[&str]) -> Self {
        let daemon = Self(
            std::process::Command::new(env!("CARGO_BIN_EXE_kvpd"))
                .arg("--listen")
                .arg(addr.to_string())
                .arg("--root")
                .arg(root)
                .args(["--disk-bytes", "64MiB", "--slab-bytes", "1MiB"])
                .args(extra)
                .stderr(std::process::Stdio::null())
                .spawn()
                .expect("start kvpd"),
        );
        for _ in 0..200 {
            if TcpStream::connect_timeout(&addr, Duration::from_millis(100)).is_ok() {
                return daemon;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        panic!("kvpd did not start listening on {addr}");
    }

    /// SIGTERM, and a wait for the daemon to settle and leave.
    fn stop(&mut self) {
        let pid = libc::pid_t::try_from(self.0.id()).expect("pid");
        // SAFETY: the pid is this test's own child, which has not been waited for.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGTERM) }, 0);
        let status = self.0.wait().expect("wait for kvpd");
        assert!(status.success(), "kvpd left with {status}");
    }

    /// SIGKILL: the daemon gets no chance to flush or say goodbye.
    fn kill(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        self.kill();
    }
}

#[test]
fn killing_the_daemon_loses_no_acknowledged_page() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("kill");
    let addr = {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.local_addr().expect("addr")
    };
    let pages: Vec<(PageUid, Vec<u8>)> = (0..40u64)
        .map(|seed| (uid(seed), payload(seed, GLOBAL_PAGE_BYTES)))
        .collect();
    let uids: Vec<PageUid> = pages.iter().map(|(uid, _)| *uid).collect();

    let mut daemon = Daemon::start(addr, root.path(), &["--durability", "strict"]);
    let pool = client(addr, model, GLOBAL_PAGE_BYTES);
    // Several puts, so the manifest is appended to more than once.
    for batch in pages.chunks(7) {
        assert_eq!(put_all(&pool, batch), vec![PutStatus::Stored; batch.len()]);
    }
    // No shutdown step, no sync request: the acknowledgements are all there is.
    daemon.kill();
    assert!(pool.probe(&uids).is_err(), "the pool is gone");

    let _daemon = Daemon::start(addr, root.path(), &["--durability", "strict"]);
    assert_eq!(pool.probe(&uids).expect("probe"), vec![true; 40]);
    for (chunk, sent) in uids.chunks(8).zip(pages.chunks(8)) {
        for (got, (_, sent)) in pool.get(chunk).expect("get").iter().zip(sent) {
            assert_eq!(got.as_deref(), Some(sent.as_slice()));
        }
    }
}

/// Writes a pool secret the way a pool's owner would: a file only its owner reads.
fn secret_file(dir: &Path, name: &str, secret: &[u8]) -> std::path::PathBuf {
    use std::os::unix::fs::OpenOptionsExt;
    let path = dir.join(name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .expect("create the secret file");
    file.write_all(secret).expect("write the secret");
    path
}

#[test]
fn a_pool_with_a_secret_serves_only_a_consumer_that_proves_it() {
    let root = tempfile::tempdir().expect("root");
    let keys = tempfile::tempdir().expect("keys");
    let model = fingerprint("secret");
    let right = secret_file(
        keys.path(),
        "right",
        b"a secret of the pool's own, 0123456789\n",
    );
    let wrong = secret_file(
        keys.path(),
        "wrong",
        b"some other secret entirely, 9876543210\n",
    );
    let mut config = strict("127.0.0.1:0", root.path(), 1 << 24, 1 << 20);
    config.secret_file = Some(right.clone());
    let server = serve_with(&config);

    // No secret: refused, and told which setting is missing.
    let bare = client(server.addr(), model, SMALL_PAGE);
    let refused = bare.check().expect_err("no secret");
    let KvError::PoolRefused(message) = &refused else {
        panic!("expected a refusal, got {refused}");
    };
    assert!(message.contains("SPARKFLASH_POOL_SECRET_FILE"), "{message}");
    assert!(matches!(
        bare.probe(&[uid(1)]),
        Err(KvError::PoolRefused(_))
    ));
    // Another secret: refused the same way.
    let mut other = pool_config(server.addr(), model);
    other.secret = Some(AuthKey::from_file(&wrong).expect("key"));
    assert!(matches!(
        PoolClient::new(other, SMALL_PAGE).check(),
        Err(KvError::PoolRefused(_))
    ));
    // By hand: a hello with no proof is unauthorized, and binds the connection to nothing.
    let mut stream = raw_connect(server.addr(), model);
    let hello = Hello {
        protocol_version: PROTOCOL_VERSION,
        layout_version: KV_LAYOUT_VERSION,
        page_bytes: SMALL_PAGE as u32,
    };
    assert_eq!(
        raw_hello(&mut stream, 1, model, hello).0.status,
        Status::Unauthorized
    );
    write_frame(&mut stream, Op::Stat, Status::Ok, 2, model, &[]).expect("stat");
    assert_eq!(
        read_frame(&mut stream).expect("reply").0.status,
        Status::BadRequest
    );
    // Nothing a refused consumer did opened a section.
    assert!(server.store().sections().is_empty());

    // The pool's own secret: served.
    let mut good = pool_config(server.addr(), model);
    good.secret = Some(AuthKey::from_file(&right).expect("key"));
    let pool = PoolClient::new(good.clone(), SMALL_PAGE);
    assert_eq!(
        put_all(&pool, &[(uid(1), payload(1, SMALL_PAGE))]),
        vec![PutStatus::Stored]
    );
    assert_eq!(
        pool.get(&[uid(1)]).expect("get")[0].as_deref(),
        Some(payload(1, SMALL_PAGE).as_slice())
    );
    server.shutdown();

    // A consumer that was given a secret does not talk to a pool that cannot prove it: one
    // that asks for none, or one that says Ok without the proof.
    let open = serve(root.path(), 1 << 24, 1 << 20);
    good.addr = open.addr().to_string();
    let refused = PoolClient::new(good, SMALL_PAGE)
        .check()
        .expect_err("a pool with no secret");
    assert!(matches!(refused, KvError::PoolRefused(_)), "{refused}");
    open.shutdown();
}

#[test]
fn a_pool_drops_an_address_that_is_not_on_its_allow_list() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("allow");
    let mut config = strict("127.0.0.1:0", root.path(), 1 << 24, 1 << 20);
    // A documentation address: nothing on this machine connects from it.
    config.allow = vec!["192.0.2.7".to_owned()];
    let server = serve_with(&config);
    let outsider = client(server.addr(), model, SMALL_PAGE);
    assert!(
        matches!(outsider.check(), Err(KvError::PoolUnavailable { .. })),
        "an address off the list gets no answer"
    );
    assert!(server.store().sections().is_empty());
    server.shutdown();

    config.allow = vec!["192.0.2.7".to_owned(), "127.0.0.0/8".to_owned()];
    let server = serve_with(&config);
    client(server.addr(), model, SMALL_PAGE)
        .check()
        .expect("an address on the list is served");
    server.shutdown();
}

#[test]
fn the_ram_tier_holds_pages_until_it_fills_and_then_moves_the_oldest_to_disk() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("ram");
    let mut config = KvpdConfig::new(root.path(), 1 << 24);
    "127.0.0.1:0".clone_into(&mut config.listen);
    config.slab_bytes = 1 << 20;
    config.ram_bytes = (SMALL_PAGE * 4) as u64;
    let server = serve_with(&config);
    let pool = client(server.addr(), model, SMALL_PAGE);
    assert_eq!(pool.ram_capacity_bytes(), 0, "not known before the hello");
    pool.check().expect("hello");
    assert_eq!(pool.ram_capacity_bytes(), (SMALL_PAGE * 4) as u64);

    let pages: Vec<(PageUid, Vec<u8>)> = (0..9u64)
        .map(|seed| (uid(seed), payload(seed, SMALL_PAGE)))
        .collect();
    let uids: Vec<PageUid> = pages.iter().map(|(uid, _)| *uid).collect();
    let put_ram = |pages: &[(PageUid, Vec<u8>)]| {
        let request: Vec<(PageUid, &[u8])> = pages
            .iter()
            .map(|(uid, payload)| (*uid, payload.as_slice()))
            .collect();
        pool.put_to(PoolTier::Ram, &request).expect("put")
    };
    // Three pages fit in memory, and nothing is written for them.
    assert_eq!(put_ram(&pages[..3]), vec![PutStatus::Stored; 3]);
    assert_eq!(
        pool.probe_tiers(&uids[..4]).expect("probe"),
        vec![
            Some(PoolTier::Ram),
            Some(PoolTier::Ram),
            Some(PoolTier::Ram),
            None
        ]
    );
    let stat = pool.stat().expect("stat");
    assert_eq!(stat.ram_used_bytes, (SMALL_PAGE * 3) as u64);
    assert_eq!((stat.used_bytes, stat.demotions), (0, 0));
    assert_eq!(stat.section_pages, 3);
    assert_eq!(put_ram(&pages[..3]), vec![PutStatus::Exists; 3]);
    // Page 0 is read, so pages 1 and 2 are the ones used longest ago.
    assert_eq!(
        pool.get(&[uid(0)]).expect("get")[0].as_deref(),
        Some(pages[0].1.as_slice())
    );
    // Six more do not fit: the oldest go down to disk, the pool stays inside its budget, and
    // every page is still held.
    assert_eq!(put_ram(&pages[3..]), vec![PutStatus::Stored; 6]);
    let tiers = pool.probe_tiers(&uids).expect("probe");
    assert!(tiers.iter().all(Option::is_some), "{tiers:?}");
    let in_ram = tiers
        .iter()
        .filter(|tier| **tier == Some(PoolTier::Ram))
        .count();
    assert!((1..=4).contains(&in_ram), "{tiers:?}");
    assert_eq!(tiers[1], Some(PoolTier::Disk), "the oldest went down first");
    assert_eq!(tiers[8], Some(PoolTier::Ram), "the newest stayed up");
    let stat = pool.stat().expect("stat");
    assert!(stat.ram_used_bytes <= (SMALL_PAGE * 4) as u64);
    assert_eq!(stat.demotions, (9 - in_ram) as u64);
    assert_eq!(stat.section_pages, 9);
    // The newest first: a page read from disk comes up, and the oldest in memory gives way.
    for (uid, sent) in pages.iter().rev() {
        assert_eq!(
            pool.get(&[*uid]).expect("get")[0].as_deref(),
            Some(sent.as_slice())
        );
    }
    assert!(pool.stat().expect("stat").ram_hits >= in_ram as u64);

    // A pool that stops on purpose moves the RAM tier down first: a restart has every page.
    server.shutdown();
    let server = serve_with(&config);
    let pool = client(server.addr(), model, SMALL_PAGE);
    assert_eq!(
        pool.probe_tiers(&uids).expect("probe"),
        vec![Some(PoolTier::Disk); 9]
    );
    // Warming brings the most recently used pages back up, and no more than was asked for.
    assert_eq!(pool.prepare((SMALL_PAGE * 2) as u64).expect("prepare"), 2);
    assert_eq!(pool.prepare((SMALL_PAGE * 2) as u64).expect("prepare"), 0);
    let tiers = pool.probe_tiers(&uids).expect("probe");
    assert_eq!(
        tiers
            .iter()
            .filter(|tier| **tier == Some(PoolTier::Ram))
            .count(),
        2
    );
    for (uid, sent) in &pages {
        assert_eq!(
            pool.get(&[*uid]).expect("get")[0].as_deref(),
            Some(sent.as_slice())
        );
    }
    // What was read last has a copy in memory, and so has a page stored on disk; dropping the
    // copies to make room writes nothing.
    let before = pool.stat().expect("stat");
    assert_eq!(
        pool.probe_tiers(&[uid(8)]).expect("probe"),
        vec![Some(PoolTier::Ram)]
    );
    let stored = payload(50, SMALL_PAGE);
    assert_eq!(
        pool.put_to(PoolTier::Disk, &[(uid(50), stored.as_slice())])
            .expect("put"),
        vec![PutStatus::Stored]
    );
    assert_eq!(
        pool.probe_tiers(&[uid(50)]).expect("probe"),
        vec![Some(PoolTier::Ram)]
    );
    let stat = pool.stat().expect("stat");
    assert!(stat.ram_used_bytes <= (SMALL_PAGE * 4) as u64);
    assert_eq!(stat.demotions, 0);
    assert_eq!(stat.section_pages, before.section_pages + 1);
    server.shutdown();

    // A pool with no RAM tier stores a page sent to it on disk rather than refusing it.
    config.ram_bytes = 0;
    let server = serve_with(&config);
    let pool = client(server.addr(), model, SMALL_PAGE);
    let extra = payload(77, SMALL_PAGE);
    assert_eq!(
        pool.put_to(PoolTier::Ram, &[(uid(77), extra.as_slice())])
            .expect("put"),
        vec![PutStatus::Stored]
    );
    assert_eq!(
        pool.probe_tiers(&[uid(77)]).expect("probe"),
        vec![Some(PoolTier::Disk)]
    );
    assert_eq!(pool.prepare(1 << 20).expect("prepare"), 0);
    server.shutdown();
}

#[test]
fn asking_the_daemon_to_stop_keeps_every_page_and_killing_it_serves_no_wrong_one() {
    let root = tempfile::tempdir().expect("root");
    let model = fingerprint("stop");
    let addr = {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.local_addr().expect("addr")
    };
    let pages: Vec<(PageUid, Vec<u8>)> = (0..40u64)
        .map(|seed| (uid(seed), payload(seed, GLOBAL_PAGE_BYTES)))
        .collect();
    let uids: Vec<PageUid> = pages.iter().map(|(uid, _)| *uid).collect();
    // The defaults: pages are acknowledged once written and synced a moment later. Half go to
    // the RAM tier, which is never written until it fills or the pool stops.
    let flags = ["--ram-bytes", "16MiB", "--sync-interval-ms", "3600000"];

    let mut daemon = Daemon::start(addr, root.path(), &flags);
    let pool = client(addr, model, GLOBAL_PAGE_BYTES);
    for (index, batch) in pages.chunks(5).enumerate() {
        let request: Vec<(PageUid, &[u8])> = batch
            .iter()
            .map(|(uid, payload)| (*uid, payload.as_slice()))
            .collect();
        let tier = if index % 2 == 0 {
            PoolTier::Ram
        } else {
            PoolTier::Disk
        };
        assert_eq!(
            pool.put_to(tier, &request).expect("put"),
            vec![PutStatus::Stored; batch.len()]
        );
    }
    // SIGTERM: the pool settles before it leaves, so nothing it acknowledged is lost.
    daemon.stop();
    let mut daemon = Daemon::start(addr, root.path(), &flags);
    assert_eq!(pool.probe(&uids).expect("probe"), vec![true; 40]);
    for (chunk, sent) in uids.chunks(8).zip(pages.chunks(8)) {
        for (got, (_, sent)) in pool.get(chunk).expect("get").iter().zip(sent) {
            assert_eq!(got.as_deref(), Some(sent.as_slice()));
        }
    }

    // SIGKILL with unsynced pages behind it: what was acknowledged may be gone, and whatever
    // is still there is exactly what was sent.
    let late: Vec<(PageUid, Vec<u8>)> = (100..120u64)
        .map(|seed| (uid(seed), payload(seed, GLOBAL_PAGE_BYTES)))
        .collect();
    assert_eq!(put_all(&pool, &late), vec![PutStatus::Stored; 20]);
    daemon.kill();
    let _daemon = Daemon::start(addr, root.path(), &flags);
    assert_eq!(pool.probe(&uids).expect("probe"), vec![true; 40]);
    for (uid, sent) in &late {
        if let Some(got) = pool.get(&[*uid]).expect("get").pop().flatten() {
            assert_eq!(&got, sent);
        }
    }
}
