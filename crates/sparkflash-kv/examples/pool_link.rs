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

//! What a pool gives over the link it is reached by.
//!
//! Writes pages of one size to the pool's disk tier, reads them back and removes them, over as
//! many connections as asked for, and prints the rate of each direction. The pages hold noise,
//! so nothing on the way can shrink them. Set beside a plain TCP transfer between the same two
//! hosts, the rates say whether the link or the pool's protocol is the limit.
//!
//! Usage: `pool_link <host:port> <secret file, or - for none> [page KiB] [MiB] [connections]`
//!
//! The defaults are 2560 KiB pages (64 positions at 40 KiB a position), 256 MiB and four
//! connections, which is how a state is fetched.

use std::path::Path;
use std::time::Instant;

use sparkflash_kv::pool::{
    AuthKey, ModelFingerprint, PageDigest, PageUid, PoolClient, PoolConfig, PutStatus,
};

type Failure = Box<dyn std::error::Error + Send + Sync>;

/// One page of noise, different for every seed.
fn noise(seed: u64, bytes: usize) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut page = Vec::with_capacity(bytes + 8);
    while page.len() < bytes {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        page.extend_from_slice(&state.to_le_bytes());
    }
    page.truncate(bytes);
    page
}

fn argument(args: &[String], at: usize, default: usize) -> Result<usize, Failure> {
    match args.get(at) {
        None => Ok(default),
        Some(text) => text
            .parse::<usize>()
            .ok()
            .filter(|value| *value > 0)
            .ok_or_else(|| format!("{text:?} is not a positive count").into()),
    }
}

fn report(what: &str, bytes: usize, connections: usize, seconds: f64) {
    let mib = bytes as f64 / f64::from(1u32 << 20);
    println!(
        "{what} {mib:.1} MiB over {connections} connection(s): {seconds:.2} s, {:.1} MiB/s",
        mib / seconds
    );
}

fn main() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(addr), Some(secret)) = (args.first(), args.get(1)) else {
        return Err(
            "usage: pool_link <host:port> <secret file, or -> [page KiB] [MiB] \
                    [connections]"
                .into(),
        );
    };
    let page_bytes = argument(&args, 2, 2560)? << 10;
    let total = argument(&args, 3, 256)? << 20;
    let connections = argument(&args, 4, 4)?;
    let count = (total / page_bytes).max(connections);

    // A section of its own for each page size, and names no earlier run used.
    let fingerprint = ModelFingerprint::of("pool-link", &page_bytes.to_le_bytes(), b"");
    let run = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let mut config = PoolConfig::new(addr.as_str(), fingerprint);
    if secret != "-" {
        config.secret = Some(AuthKey::from_file(Path::new(secret))?);
    }

    let pages: Vec<(PageUid, Vec<u8>)> = (0..count as u64)
        .map(|index| {
            let mut name = run.to_le_bytes().to_vec();
            name.extend_from_slice(&index.to_le_bytes());
            // The low bits of the clock keep one run's noise apart from another's.
            let seed = index ^ (run as u64);
            (PageUid(PageDigest::of(&name).0), noise(seed, page_bytes))
        })
        .collect();
    let clients: Vec<PoolClient> = (0..connections)
        .map(|_| PoolClient::new(config.clone(), page_bytes))
        .collect();
    for client in &clients {
        // The connection and its proof are made here, outside what is timed.
        client.check()?;
    }
    let share = count.div_ceil(connections);

    let started = Instant::now();
    std::thread::scope(|scope| -> Result<(), Failure> {
        let workers: Vec<_> = clients
            .iter()
            .zip(pages.chunks(share))
            .map(|(client, pages)| {
                scope.spawn(move || -> Result<(), Failure> {
                    let batch: Vec<(PageUid, &[u8])> =
                        pages.iter().map(|(uid, page)| (*uid, &page[..])).collect();
                    let statuses = client.put(&batch)?;
                    if statuses.iter().any(|status| *status != PutStatus::Stored) {
                        return Err("the pool did not store every page".into());
                    }
                    Ok(())
                })
            })
            .collect();
        for worker in workers {
            worker.join().map_err(|_| "a writer panicked")??;
        }
        Ok(())
    })?;
    report(
        "wrote",
        count * page_bytes,
        connections,
        started.elapsed().as_secs_f64(),
    );

    let started = Instant::now();
    std::thread::scope(|scope| -> Result<(), Failure> {
        let workers: Vec<_> = clients
            .iter()
            .zip(pages.chunks(share))
            .map(|(client, pages)| {
                scope.spawn(move || -> Result<(), Failure> {
                    let uids: Vec<PageUid> = pages.iter().map(|(uid, _)| *uid).collect();
                    let read = client.get(&uids)?;
                    let equal = read
                        .iter()
                        .zip(pages)
                        .all(|(read, (_, page))| read.as_deref() == Some(&page[..]));
                    if !equal {
                        return Err("the pool did not return every page as written".into());
                    }
                    Ok(())
                })
            })
            .collect();
        for worker in workers {
            worker.join().map_err(|_| "a reader panicked")??;
        }
        Ok(())
    })?;
    report(
        "read ",
        count * page_bytes,
        connections,
        started.elapsed().as_secs_f64(),
    );

    let uids: Vec<PageUid> = pages.iter().map(|(uid, _)| *uid).collect();
    let removed = clients[0].delete(&uids)?;
    if removed != count as u64 {
        return Err(format!("removed {removed} of {count} pages").into());
    }
    Ok(())
}
