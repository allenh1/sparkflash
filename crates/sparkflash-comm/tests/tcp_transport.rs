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

//! Real-socket transport tests: framing on a byte stream, partial reads, peer death and
//! deadlines. These run entirely on 127.0.0.1, so they need neither RDMA hardware nor the live
//! four-node cluster, but they exercise the same protocol the RoCEnante kernel would.

mod support;

use std::io::Write;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Barrier};
use std::time::Duration;

use support::{assert_bits_eq, finite_pattern, port_block, reference_all_reduce, run_ranks};

use sparkflash_comm::{
    CollectiveLayout, CommError, FabricSchedule, FrameHeader, FrameKind, TcpConfig, TcpTransport,
    Transport, decode_bf16, encode_bf16, read_frame,
};

fn config(rank: usize, base_port: u16) -> TcpConfig {
    TcpConfig::loopback4(rank, base_port)
}

#[test]
fn four_ranks_all_reduce_over_real_sockets_matches_the_reference() {
    let world = 4;
    let elements = 257;
    let payloads: Vec<Vec<u16>> = (0..world)
        .map(|rank| finite_pattern(rank, elements, 0x7c9e))
        .collect();
    let expected = reference_all_reduce(&payloads);
    for schedule in [
        FabricSchedule::OneShotAllToAll,
        FabricSchedule::HairpinRingReduceScatterAllGather,
    ] {
        let base_port = port_block();
        let layout = CollectiveLayout::new(world, elements, schedule)
            .unwrap_or_else(|error| panic!("layout: {error}"));
        let results = run_ranks(world, |rank| {
            let transport = TcpTransport::connect(config(rank, base_port))
                .unwrap_or_else(|error| panic!("rank {rank} connect: {error}"));
            let mut buf = payloads[rank].clone();
            transport
                .all_reduce_bf16(&mut buf, 1, &layout)
                .unwrap_or_else(|error| panic!("rank {rank}: {error}"));
            buf
        });
        for (rank, buf) in results.iter().enumerate() {
            assert_bits_eq(buf, &expected, &format!("tcp rank {rank} {schedule:?}"));
        }
    }
}

#[test]
fn all_gather_over_real_sockets_reassembles_every_segment() {
    let world = 4;
    let elements = 1003;
    let base_port = port_block();
    let locals: Vec<Vec<u16>> = (0..world)
        .map(|rank| finite_pattern(rank, elements, 0x9a11))
        .collect();
    let expected = support::reference_all_gather(&locals);
    let results = run_ranks(world, |rank| {
        let transport = TcpTransport::connect(config(rank, base_port))
            .unwrap_or_else(|error| panic!("rank {rank} connect: {error}"));
        let mut out = vec![0u16; world * elements];
        transport
            .all_gather_bf16(&locals[rank], &mut out, 1)
            .unwrap_or_else(|error| panic!("rank {rank}: {error}"));
        out
    });
    for (rank, out) in results.iter().enumerate() {
        assert_bits_eq(out, &expected, &format!("tcp all-gather rank {rank}"));
    }
}

#[test]
fn scatter_over_real_sockets_hands_each_rank_its_own_segment() {
    let world = 4;
    let base_port = port_block();
    // A segment under the sequential-read size and one over it, from two roots; the words are
    // any 16 bits (negative zero, NaN payloads), which a scatter moves untouched.
    let rounds = [(0usize, 1003usize), (2, 300_001)];
    let parts: Vec<Vec<u16>> = rounds
        .iter()
        .map(|&(root, segment)| {
            (0..world * segment)
                .map(|at| {
                    (at as u32)
                        .wrapping_mul(0x9e37_79b1)
                        .wrapping_add(root as u32) as u16
                })
                .collect()
        })
        .collect();
    let results = run_ranks(world, |rank| {
        let transport = TcpTransport::connect(config(rank, base_port))
            .unwrap_or_else(|error| panic!("rank {rank} connect: {error}"));
        rounds
            .iter()
            .zip(&parts)
            .enumerate()
            .map(|(seq, (&(root, segment), parts))| {
                let mine = if rank == root { &parts[..] } else { &[][..] };
                let mut out = vec![0u16; segment];
                transport
                    .scatter_bf16(root, mine, &mut out, seq as u64 + 1)
                    .unwrap_or_else(|error| panic!("rank {rank} scatter: {error}"));
                out
            })
            .collect::<Vec<_>>()
    });
    for (rank, outs) in results.iter().enumerate() {
        for ((&(_, segment), parts), out) in rounds.iter().zip(&parts).zip(outs) {
            assert_bits_eq(
                out,
                &parts[rank * segment..(rank + 1) * segment],
                &format!("tcp scatter rank {rank}"),
            );
        }
    }
}

#[test]
fn a_peer_that_dies_is_reported_as_peer_closed() {
    let world = 4;
    let base_port = port_block();
    let barrier = Arc::new(Barrier::new(world));
    let outcomes = run_ranks(world, |rank| {
        let transport = TcpTransport::connect(config(rank, base_port))
            .unwrap_or_else(|error| panic!("rank {rank} connect: {error}"));
        barrier.wait();
        if rank == 3 {
            // Model a rank that crashes: close both directions of every socket.
            transport.shutdown();
            barrier.wait();
            return None;
        }
        let layout = CollectiveLayout::new(world, 8, FabricSchedule::OneShotAllToAll)
            .unwrap_or_else(|error| panic!("layout: {error}"));
        let mut buf = vec![0u16; 8];
        let outcome = transport.all_reduce_bf16(&mut buf, 1, &layout);
        barrier.wait();
        Some(
            outcome
                .err()
                .unwrap_or_else(|| panic!("rank {rank} completed a collective with a dead peer")),
        )
    });
    for (rank, outcome) in outcomes.into_iter().enumerate() {
        if rank == 3 {
            assert!(outcome.is_none());
            continue;
        }
        match outcome {
            Some(CommError::PeerClosed { peer }) => assert!(peer < world),
            Some(CommError::Timeout { .. }) => {
                panic!("rank {rank} should have seen the closed socket, not a timeout")
            }
            other => panic!("rank {rank} expected PeerClosed, got {other:?}"),
        }
    }
}

#[test]
fn a_peer_that_goes_silent_hits_the_deadline() {
    let world = 4;
    let base_port = port_block();
    let timeout = Duration::from_millis(200);
    let barrier = Arc::new(Barrier::new(world));
    let outcomes = run_ranks(world, |rank| {
        let transport = TcpTransport::connect(config(rank, base_port).with_timeout(timeout))
            .unwrap_or_else(|error| panic!("rank {rank} connect: {error}"));
        barrier.wait();
        if rank == 3 {
            // Keep the sockets open but never participate.
            barrier.wait();
            return None;
        }
        let layout = CollectiveLayout::new(world, 8, FabricSchedule::OneShotAllToAll)
            .unwrap_or_else(|error| panic!("layout: {error}"));
        let mut buf = vec![0u16; 8];
        let outcome = transport.all_reduce_bf16(&mut buf, 1, &layout);
        barrier.wait();
        Some(
            outcome
                .err()
                .unwrap_or_else(|| panic!("rank {rank} completed a collective with a silent peer")),
        )
    });
    for (rank, outcome) in outcomes.into_iter().enumerate() {
        if rank == 3 {
            assert!(outcome.is_none());
            continue;
        }
        match outcome {
            Some(CommError::Timeout { timeout_ms, .. }) => assert_eq!(timeout_ms, 200),
            other => panic!("rank {rank} expected Timeout, got {other:?}"),
        }
    }
}

#[test]
fn frames_survive_a_sender_that_dribbles_bytes() {
    let listener =
        TcpListener::bind(("127.0.0.1", 0)).unwrap_or_else(|error| panic!("bind: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("addr: {error}"));
    let server = std::thread::spawn(move || {
        let (mut stream, _peer) = listener
            .accept()
            .unwrap_or_else(|error| panic!("accept: {error}"));
        let first =
            read_frame(&mut stream, 4096).unwrap_or_else(|error| panic!("frame 1: {error}"));
        let second =
            read_frame(&mut stream, 4096).unwrap_or_else(|error| panic!("frame 2: {error}"));
        (first, second)
    });

    let values: Vec<u16> = (0..64u16)
        .map(|index| 0x3f80u16.wrapping_add(index))
        .collect();
    let first = FrameHeader {
        kind: FrameKind::ReducePayload,
        phase: 0,
        seq: 11,
        rank: 2,
        payload_bytes: (values.len() * 2) as u32,
    };
    let second = FrameHeader {
        kind: FrameKind::GatherPayload,
        phase: 1,
        seq: 12,
        rank: 2,
        payload_bytes: 0,
    };
    let mut bytes = first.encode().to_vec();
    bytes.extend_from_slice(&encode_bf16(&values));
    bytes.extend_from_slice(&second.encode());

    let mut client = TcpStream::connect(address).unwrap_or_else(|error| panic!("connect: {error}"));
    for (index, byte) in bytes.iter().enumerate() {
        client
            .write_all(&[*byte])
            .unwrap_or_else(|error| panic!("write: {error}"));
        client
            .flush()
            .unwrap_or_else(|error| panic!("flush: {error}"));
        if index % 8 == 0 {
            // Force the reader to observe a frame split across many small TCP segments.
            std::thread::sleep(Duration::from_micros(200));
        }
    }
    drop(client);

    let (first_frame, second_frame) = server
        .join()
        .unwrap_or_else(|_panic| panic!("server panicked"));
    assert_eq!(first_frame.0, first);
    assert_eq!(
        decode_bf16(&first_frame.1).unwrap_or_else(|error| panic!("decode: {error}")),
        values
    );
    assert_eq!(second_frame.0, second);
    assert!(second_frame.1.is_empty());
}

#[test]
fn a_corrupt_magic_is_rejected_instead_of_parsed_as_a_payload() {
    let listener =
        TcpListener::bind(("127.0.0.1", 0)).unwrap_or_else(|error| panic!("bind: {error}"));
    let address = listener
        .local_addr()
        .unwrap_or_else(|error| panic!("addr: {error}"));
    let server = std::thread::spawn(move || {
        let (mut stream, _peer) = listener
            .accept()
            .unwrap_or_else(|error| panic!("accept: {error}"));
        read_frame(&mut stream, 4096).err()
    });
    let mut client = TcpStream::connect(address).unwrap_or_else(|error| panic!("connect: {error}"));
    let header = FrameHeader {
        kind: FrameKind::ReducePayload,
        phase: 0,
        seq: 1,
        rank: 0,
        payload_bytes: 0,
    };
    let mut bytes = header.encode().to_vec();
    bytes[0] ^= 0xff;
    client
        .write_all(&bytes)
        .unwrap_or_else(|error| panic!("write: {error}"));
    client
        .flush()
        .unwrap_or_else(|error| panic!("flush: {error}"));
    let outcome = server
        .join()
        .unwrap_or_else(|_panic| panic!("server panicked"));
    assert!(
        matches!(outcome, Some(CommError::Protocol(_))),
        "a corrupt magic must be a protocol error, got {outcome:?}"
    );
}

#[test]
fn connect_rejects_a_rank_outside_the_collective() {
    let config = TcpConfig {
        rank: 5,
        world_size: 4,
        ..TcpConfig::loopback4(0, 42190)
    };
    assert!(matches!(
        TcpTransport::connect(config),
        Err(CommError::RankOutOfRange { .. })
    ));
}

// ---------------------------------------------------------------------------------
// Cluster mode: an explicit per-rank address table (the four-node transport path)
// ---------------------------------------------------------------------------------

#[test]
fn cluster_address_table_two_ranks_all_reduce_and_gather() {
    let world = 2;
    let base = port_block();
    let addresses: Vec<SocketAddr> = (0..world)
        .map(|rank| SocketAddr::from(([127, 0, 0, 1], base + rank as u16)))
        .collect();
    let elements = 257;
    let payloads: Vec<Vec<u16>> = (0..world)
        .map(|rank| finite_pattern(rank, elements, 0x5a17))
        .collect();
    let expected = reference_all_reduce(&payloads);
    let gather_elements = 1003;
    let locals: Vec<Vec<u16>> = (0..world)
        .map(|rank| finite_pattern(rank, gather_elements, 0x77c1))
        .collect();
    let layout = CollectiveLayout::new(world, elements, FabricSchedule::OneShotAllToAll)
        .unwrap_or_else(|error| panic!("layout: {error}"));
    let results = run_ranks(world, |rank| {
        let config = TcpConfig::with_addresses(rank, addresses.clone()).expect("cluster config");
        let transport =
            TcpTransport::connect(config).unwrap_or_else(|error| panic!("rank {rank}: {error}"));
        let mut buf = payloads[rank].clone();
        transport
            .all_reduce_bf16(&mut buf, 3, &layout)
            .unwrap_or_else(|error| panic!("rank {rank} reduce: {error}"));
        let mut gathered = vec![0u16; world * gather_elements];
        transport
            .all_gather_bf16(&locals[rank], &mut gathered, 4)
            .unwrap_or_else(|error| panic!("rank {rank} gather: {error}"));
        (buf, gathered)
    });
    let mut assembled = Vec::with_capacity(world * gather_elements);
    for segment in &locals {
        assembled.extend_from_slice(segment);
    }
    for (rank, (reduced, gathered)) in results.iter().enumerate() {
        assert_bits_eq(
            reduced,
            &expected,
            &format!("cluster rank {rank} all_reduce"),
        );
        assert_bits_eq(
            gathered,
            &assembled,
            &format!("cluster rank {rank} all_gather"),
        );
    }
}

#[test]
fn cluster_mode_binds_a_wildcard_address_and_peers_dial_loopback() {
    let world = 2;
    let base = port_block();
    let addresses: Vec<SocketAddr> = (0..world)
        .map(|rank| SocketAddr::from(([127, 0, 0, 1], base + rank as u16)))
        .collect();
    let elements = 129;
    let payloads: Vec<Vec<u16>> = (0..world)
        .map(|rank| finite_pattern(rank, elements, 0x1234))
        .collect();
    let expected = reference_all_reduce(&payloads);
    let layout = CollectiveLayout::new(world, elements, FabricSchedule::OneShotAllToAll)
        .unwrap_or_else(|error| panic!("layout: {error}"));
    let results = run_ranks(world, |rank| {
        let mut config =
            TcpConfig::with_addresses(rank, addresses.clone()).expect("cluster config");
        config.bind_addr = Some(SocketAddr::from(([0, 0, 0, 0], base + rank as u16)));
        let transport =
            TcpTransport::connect(config).unwrap_or_else(|error| panic!("rank {rank}: {error}"));
        let mut buf = payloads[rank].clone();
        transport
            .all_reduce_bf16(&mut buf, 1, &layout)
            .unwrap_or_else(|error| panic!("rank {rank}: {error}"));
        buf
    });
    for (rank, buf) in results.iter().enumerate() {
        assert_bits_eq(buf, &expected, &format!("wildcard-bind rank {rank}"));
    }
}

#[test]
fn cluster_address_table_must_be_complete() {
    let one = vec![SocketAddr::from(([127, 0, 0, 1], 42001))];
    assert!(TcpConfig::with_addresses(0, one.clone()).is_ok());
    assert!(matches!(
        TcpConfig::with_addresses(1, one.clone()),
        Err(CommError::RankOutOfRange { .. })
    ));
    assert!(matches!(
        TcpConfig::with_addresses(0, Vec::new()),
        Err(CommError::InvalidLayout(_))
    ));
    let base = port_block();
    let config = TcpConfig {
        world_size: 3,
        peer_addrs: Some(vec![SocketAddr::from(([127, 0, 0, 1], base))]),
        ..TcpConfig::loopback4(0, base)
    };
    match TcpTransport::connect(config) {
        Ok(_) => panic!("a partial address table was accepted"),
        Err(error) => assert!(
            matches!(error, CommError::InvalidLayout(_)),
            "a partial address table must be refused as a layout error, got {error:?}"
        ),
    }
}
