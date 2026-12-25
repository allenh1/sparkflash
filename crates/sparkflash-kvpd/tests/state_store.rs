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

//! A serving engine's sequence states through the pool: `PoolStateStore` against a real `kvpd`
//! on loopback.
//!
//! A recorded position is resumed whole and byte for byte; conversations that share a
//! beginning share its pages; a position whose pages are not all in the pool is never
//! resumed; and a pool that is away, or a queue that is full, costs the recording and nothing
//! else.

use std::net::{SocketAddr, TcpListener};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use sparkflash_kv::pool::{
    ModelFingerprint, PoolClient, PoolConfig, PoolStateConfig, PoolStateStore, chain_uids,
    state_sections,
};
use sparkflash_kvpd::{KvpdConfig, Server, ServerHandle};
use sparkflash_model::state::{
    STATE_PAGE_TOKENS, StateImage, StateShape, StateStore, StateTier, StateUses,
};

const ROW_BYTES: usize = 100;

fn shape() -> StateShape {
    StateShape {
        row_bytes: ROW_BYTES,
        signature: "toy arm, one region of 100 bytes a position".to_owned(),
        rows_alone: false,
    }
}

fn model(name: &str) -> ModelFingerprint {
    ModelFingerprint::of(name, b"{\"layers\": 2}", b"tokenizer")
}

fn serve(root: &Path) -> ServerHandle {
    let mut config = KvpdConfig::new(root, 256 << 20);
    "127.0.0.1:0".clone_into(&mut config.listen);
    config.slab_bytes = 16 << 20;
    config.ram_bytes = 32 << 20;
    Server::bind(&config)
        .expect("bind the pool")
        .spawn()
        .expect("serve the pool")
}

fn pool_config(addr: SocketAddr, fingerprint: ModelFingerprint) -> PoolConfig {
    let mut config = PoolConfig::new(addr.to_string(), fingerprint);
    config.retry_interval = Duration::ZERO;
    config
}

fn store(addr: SocketAddr, fingerprint: ModelFingerprint) -> PoolStateStore {
    let mut config = PoolStateConfig::new(pool_config(addr, fingerprint));
    config.min_gain = 1;
    let store = PoolStateStore::new(config);
    store.bind(&shape()).expect("bind the shape");
    store
}

fn prompt(seed: u32, len: usize) -> Arc<[u32]> {
    (0..len as u32)
        .map(|index| seed.wrapping_mul(2_654_435_761).wrapping_add(index * 97) % 50_000)
        .collect()
}

/// The rows a toy model would hold for positions `[first, first + count)` of `tokens`: each
/// row depends on every id up to its own, as a real row does.
fn rows(tokens: &[u32], first: usize, count: usize) -> Vec<u8> {
    let mut sum = tokens[..first]
        .iter()
        .fold(0u32, |sum, token| sum.wrapping_mul(31).wrapping_add(*token));
    let mut out = Vec::with_capacity(count * ROW_BYTES);
    for token in &tokens[first..first + count] {
        sum = sum.wrapping_mul(31).wrapping_add(*token);
        out.extend((0..ROW_BYTES).map(|byte| (sum as usize + byte * 13) as u8));
    }
    out
}

fn point(tokens: &[u32], bytes: usize) -> Vec<u8> {
    let sum: u32 = tokens.iter().sum();
    (0..bytes)
        .map(|byte| (sum as usize + byte * 7) as u8)
        .collect()
}

/// Records the whole of `tokens` as an engine would: its pages from `first_page`, then the
/// tail that makes the position resumable.
fn record(store: &PoolStateStore, tokens: &Arc<[u32]>, first_page: usize, point_bytes: usize) {
    let whole = tokens.len() / STATE_PAGE_TOKENS;
    if whole > first_page {
        let pages = rows(
            tokens,
            first_page * STATE_PAGE_TOKENS,
            (whole - first_page) * STATE_PAGE_TOKENS,
        );
        assert!(store.put_pages(tokens, first_page, pages, StateTier::Durable));
    }
    let partial = rows(
        tokens,
        whole * STATE_PAGE_TOKENS,
        tokens.len() - whole * STATE_PAGE_TOKENS,
    );
    assert!(store.put_tail(
        tokens,
        partial,
        point(tokens, point_bytes),
        StateTier::Durable
    ));
    store.flush();
}

fn expect_image(image: &StateImage, tokens: &[u32], point_bytes: usize) {
    assert_eq!(image.position, tokens.len());
    let whole = tokens.len() / STATE_PAGE_TOKENS * STATE_PAGE_TOKENS;
    assert_eq!(image.pages, rows(tokens, 0, whole));
    assert_eq!(image.partial, rows(tokens, whole, tokens.len() - whole));
    assert_eq!(image.point, point(tokens, point_bytes));
}

fn count(counter: &std::sync::atomic::AtomicU64) -> u64 {
    counter.load(Ordering::Relaxed)
}

#[test]
fn a_recorded_position_is_resumed_whole_by_another_process_and_shares_its_beginning() {
    let root = tempfile::tempdir().expect("root");
    let server = serve(root.path());
    let fingerprint = model("resume");
    let first = prompt(1, 5 * STATE_PAGE_TOKENS + 17);

    // A turn ends at position 337 and is recorded; the point is longer than one tail part.
    let recorder = store(server.addr(), fingerprint);
    record(&recorder, &first, 0, (1 << 20) + 4000);
    assert_eq!(count(&recorder.telemetry().pages_stored), 5);
    assert_eq!(count(&recorder.telemetry().tails_stored), 1);

    // The next turn of the conversation, in a process that has never seen it.
    let mut next: Vec<u32> = first.to_vec();
    next.extend(prompt(2, 100).iter());
    let fresh = store(server.addr(), fingerprint);
    let image = fresh.resume(&next, 0).state.expect("the recorded turn");
    expect_image(&image, &first, (1 << 20) + 4000);
    assert_eq!(count(&fresh.telemetry().resumes), 1);

    // Nothing is fetched for an engine that already holds as much, or for a prompt that is
    // the recorded ids and nothing after them: its last id is still to be forwarded.
    assert!(fresh.resume(&next, first.len()).state.is_none());
    assert!(fresh.resume(&first, 0).state.is_none());

    // That turn is recorded in its own right from the page the first did not have, and the
    // pool takes one new page, not six.
    let next: Arc<[u32]> = next.into();
    record(&fresh, &next, 5, 300);
    assert_eq!(count(&fresh.telemetry().pages_stored), 1);
    let mut third = next.to_vec();
    third.push(9);
    expect_image(
        &fresh.resume(&third, 0).state.expect("the second turn"),
        &next,
        300,
    );

    // An engine that says it recorded pages it did not send again loses nothing: the pool
    // has them, and says so.
    record(&fresh, &next, 0, 300);
    assert_eq!(count(&fresh.telemetry().pages_stored), 1);
    assert_eq!(count(&fresh.telemetry().pages_already_held), 6);

    // A prompt that leaves the conversation between the two turns resumes the earlier one.
    let mut branch = next[..first.len() + 40].to_vec();
    branch.extend([4, 5, 6]);
    expect_image(
        &fresh.resume(&branch, 0).state.expect("the first turn"),
        &first,
        (1 << 20) + 4000,
    );

    // Another model, and another shape of this one, see none of it.
    let other = store(server.addr(), model("another model"));
    assert!(other.resume(&third, 0).state.is_none());
    let reshaped = PoolStateStore::new(PoolStateConfig::new(pool_config(
        server.addr(),
        fingerprint,
    )));
    reshaped
        .bind(&StateShape {
            row_bytes: ROW_BYTES,
            signature: "toy arm, another layout".to_owned(),
            rows_alone: false,
        })
        .expect("bind");
    assert!(reshaped.resume(&third, 0).state.is_none());
    server.shutdown();
}

#[test]
fn a_state_whose_last_id_the_next_prompt_merges_is_found_and_named() {
    let root = tempfile::tempdir().expect("root");
    let server = serve(root.path());
    let fingerprint = model("spelling");

    // Two turns are recorded, each in the ids the turn before left: one ends inside a page,
    // one at a page's end. The next prompt writes each turn's last id as another.
    let first = prompt(3, 4 * STATE_PAGE_TOKENS + 9);
    let mut second: Vec<u32> = first.to_vec();
    second.extend(prompt(4, 2 * STATE_PAGE_TOKENS - 9).iter());
    let second: Arc<[u32]> = second.into();
    assert_eq!(second.len() % STATE_PAGE_TOKENS, 0);
    let recorder = store(server.addr(), fingerprint);
    record(&recorder, &first, 0, 500);
    record(&recorder, &second, 4, 500);
    assert_eq!(count(&recorder.telemetry().tails_stored), 2);

    let merged = |ids: &[u32], ends: &[usize]| -> Vec<u32> {
        let mut ids = ids.to_vec();
        for end in ends {
            ids[end - 1] = 4_000_000_000;
        }
        ids
    };
    let mut asked = merged(&second, &[first.len(), second.len()]);
    asked.extend(prompt(5, 30).iter());

    // As the template wrote it, the prompt has no state: its ids part from the first one.
    let fresh = store(server.addr(), fingerprint);
    assert!(fresh.resume(&asked, 0).state.is_none());
    // The store names the first turn's ids; spelled with them the prompt reaches the second
    // turn's, and spelled with those it is a recorded conversation's next prompt.
    assert_eq!(fresh.spelling(&asked, 0).as_deref(), Some(&first[..]));
    let mut once = merged(&second, &[second.len()]);
    once.extend(prompt(5, 30).iter());
    assert_eq!(fresh.spelling(&once, 0).as_deref(), Some(&second[..]));
    let mut twice = second.to_vec();
    twice.extend(prompt(5, 30).iter());
    assert!(fresh.spelling(&twice, 0).is_none());
    expect_image(
        &fresh.resume(&once, 0).state.expect("the first turn"),
        &first,
        500,
    );
    expect_image(
        &fresh.resume(&twice, 0).state.expect("the second turn"),
        &second,
        500,
    );

    // A prompt that ends on the merged id is named the state too: spelled again it goes on.
    let ends = merged(&second, &[second.len()]);
    assert_eq!(fresh.spelling(&ends, 0).as_deref(), Some(&second[..]));
    // An engine that holds as much itself is told nothing.
    assert!(fresh.spelling(&once, second.len()).is_none());
    server.shutdown();
}

#[test]
fn states_that_end_on_other_ids_hide_neither_a_shorter_state_nor_the_fork() {
    let root = tempfile::tempdir().expect("root");
    let server = serve(root.path());
    let fingerprint = model("other ends");
    const SHARED: usize = 2 * STATE_PAGE_TOKENS + 10;

    // One turn is recorded. Six prompts go on from it in the asked prompt's ids, each a little
    // further, and each ends on an id of its own: their tails carry names the asked prompt
    // looks for and are no state of it, and the pages under them are its own.
    let first = prompt(3, SHARED);
    let recorder = store(server.addr(), fingerprint);
    record(&recorder, &first, 0, 500);
    let mut asked = first.to_vec();
    asked.extend(prompt(4, 200).iter());
    let ends: Vec<usize> = (1..=6).map(|turn| SHARED + 30 * turn).collect();
    for &end in &ends {
        let mut other = asked[..end].to_vec();
        other[end - 1] = 4_000_000_000;
        record(&recorder, &other.into(), 0, 500);
    }
    assert_eq!(count(&recorder.telemetry().tails_stored), 7);
    let fork = ends[5] / STATE_PAGE_TOKENS * STATE_PAGE_TOKENS;

    // The one turn is found below them, and the prompt is told where to leave its own.
    let fresh = store(server.addr(), fingerprint);
    let answer = fresh.resume(&asked, 0);
    expect_image(&answer.state.expect("the recorded turn"), &first, 500);
    assert_eq!(answer.fork, Some(fork));
    // So is one that asks for forks alone, and it fetches no state.
    let mut config = PoolStateConfig::new(pool_config(server.addr(), fingerprint));
    config.min_gain = 1;
    config.uses.resume = false;
    let forks = PoolStateStore::new(config);
    forks.bind(&shape()).expect("bind the shape");
    let answer = forks.resume(&asked, 0);
    assert_eq!((answer.state, answer.fork), (None, Some(fork)));

    // Once it has left its own past them, that is the highest and there is no fork to leave.
    let own: Arc<[u32]> = asked[..ends[5] + 5].into();
    record(&recorder, &own, 0, 500);
    let answer = fresh.resume(&asked, 0);
    expect_image(&answer.state.expect("its own state"), &own, 500);
    assert_eq!(answer.fork, None);
    assert_eq!(forks.resume(&asked, 0), Default::default());
    server.shutdown();
}

#[test]
fn a_position_with_a_page_missing_is_not_resumed_and_is_not_made_resumable() {
    let root = tempfile::tempdir().expect("root");
    let server = serve(root.path());
    let fingerprint = model("holes");
    let state = store(server.addr(), fingerprint);
    let first = prompt(3, 3 * STATE_PAGE_TOKENS + 5);
    let second: Arc<[u32]> = first
        .iter()
        .copied()
        .chain(prompt(4, 150).iter().copied())
        .collect();
    record(&state, &first, 0, 64);
    record(&state, &second, 3, 64);
    let mut ask = second.to_vec();
    ask.push(1);
    assert_eq!(
        state.resume(&ask, 0).state.expect("whole").position,
        second.len()
    );

    // The pool gives up the last whole page of the second turn: the first is still whole.
    let (rows_section, _) = state_sections(fingerprint, &shape());
    let pool = PoolClient::new(
        pool_config(server.addr(), rows_section),
        shape().page_bytes(),
    );
    let uids = chain_uids(rows_section, &second);
    assert_eq!(pool.delete(&uids[4..5]).expect("delete"), 1);
    assert_eq!(
        state
            .resume(&ask, 0)
            .state
            .expect("the first turn")
            .position,
        first.len()
    );

    // And a page both turns stand on: neither is resumed.
    assert_eq!(pool.delete(&uids[1..2]).expect("delete"), 1);
    assert!(state.resume(&ask, 0).state.is_none());
    assert_eq!(count(&state.telemetry().resume_misses), 1);

    // A tail handed over for a position whose pages are not there is withheld, and the engine
    // is told once that what it believed recorded is not.
    assert!(!state.lost());
    let partial = rows(
        &second,
        5 * STATE_PAGE_TOKENS,
        second.len() - 5 * STATE_PAGE_TOKENS,
    );
    assert!(state.put_tail(&second, partial, point(&second, 64), StateTier::Durable));
    state.flush();
    assert_eq!(count(&state.telemetry().tails_withheld), 1);
    assert!(state.lost());
    assert!(!state.lost());

    // Recorded again from its first page, it is whole again.
    record(&state, &second, 0, 64);
    expect_image(
        &state.resume(&ask, 0).state.expect("whole again"),
        &second,
        64,
    );
    server.shutdown();
}

#[test]
fn a_spilled_state_goes_to_the_ram_tier_and_comes_back() {
    let root = tempfile::tempdir().expect("root");
    let server = serve(root.path());
    let fingerprint = model("spill");
    let state = store(server.addr(), fingerprint);
    let tokens = prompt(5, 2 * STATE_PAGE_TOKENS + 9);
    assert!(state.put_pages(
        &tokens,
        0,
        rows(&tokens, 0, 2 * STATE_PAGE_TOKENS),
        StateTier::Fast
    ));
    assert!(state.put_tail(
        &tokens,
        rows(&tokens, 2 * STATE_PAGE_TOKENS, 9),
        point(&tokens, 32),
        StateTier::Fast
    ));
    state.flush();
    let (rows_section, _) = state_sections(fingerprint, &shape());
    let pool = PoolClient::new(
        pool_config(server.addr(), rows_section),
        shape().page_bytes(),
    );
    let stat = pool.stat().expect("stat");
    assert!(stat.ram_used_bytes > 0, "{stat:?}");
    let mut ask = tokens.to_vec();
    ask.push(3);
    expect_image(
        &state.resume(&ask, 0).state.expect("the spilled state"),
        &tokens,
        32,
    );
    server.shutdown();
}

#[test]
fn a_state_slower_to_fetch_than_to_forward_is_left_in_the_pool() {
    let root = tempfile::tempdir().expect("root");
    let server = serve(root.path());
    let fingerprint = model("weighed");
    let tokens = prompt(11, 3 * STATE_PAGE_TOKENS + 5);
    let mut ask = tokens.to_vec();
    ask.push(3);

    // An engine that forwards a prompt faster than any link carries its state says so, and
    // the tail it records says so to whoever finds it.
    let fast = store(server.addr(), fingerprint);
    fast.note_forward_rate(1e15);
    record(&fast, &tokens, 0, 32);
    assert!(fast.resume(&ask, 0).state.is_none());
    assert_eq!(count(&fast.telemetry().resume_skips), 1);
    assert_eq!(count(&fast.telemetry().resume_misses), 0);

    // Another process has measured nothing: the recorded rate stands in for its own.
    let fresh = store(server.addr(), fingerprint);
    assert!(fresh.resume(&ask, 0).state.is_none());
    assert_eq!(count(&fresh.telemetry().resume_skips), 1);

    // Its own measurement outweighs the recorded one.
    let slow = store(server.addr(), fingerprint);
    slow.note_forward_rate(1e-6);
    expect_image(&slow.resume(&ask, 0).state.expect("the state"), &tokens, 32);

    // And an operator may say the pool is always to be used.
    let mut config = PoolStateConfig::new(pool_config(server.addr(), fingerprint));
    config.min_gain = 1;
    config.always = true;
    let always = PoolStateStore::new(config);
    always.bind(&shape()).expect("bind the shape");
    always.note_forward_rate(1e15);
    expect_image(
        &always.resume(&ask, 0).state.expect("the state"),
        &tokens,
        32,
    );

    // A process that resumes its prompts forwards too little to measure a rate of its own. It
    // hands on the one its state was recorded at, in the tails it records, so the process
    // after it still weighs them.
    let mut config = PoolStateConfig::new(pool_config(server.addr(), fingerprint));
    config.min_gain = 1;
    config.always = true;
    let relay = PoolStateStore::new(config);
    relay.bind(&shape()).expect("bind the shape");
    expect_image(
        &relay.resume(&ask, 0).state.expect("the state"),
        &tokens,
        32,
    );
    let mut longer = tokens.to_vec();
    longer.extend(prompt(12, 40).iter());
    let longer: Arc<[u32]> = longer.into();
    record(&relay, &longer, 3, 32);
    let mut next = longer.to_vec();
    next.push(3);
    let after = store(server.addr(), fingerprint);
    assert!(after.resume(&next, 0).state.is_none());
    assert_eq!(count(&after.telemetry().resume_skips), 1);
    assert_eq!(count(&after.telemetry().resume_misses), 0);
    server.shutdown();
}

/// A prompt that shares its first `shared` ids with every other made here, then goes its
/// own way for `own` more.
fn parted(shared: usize, seed: u32, own: usize) -> Arc<[u32]> {
    let mut tokens = prompt(77, shared).to_vec();
    tokens.extend(prompt(seed, own).iter());
    tokens.into()
}

#[test]
fn a_prompt_that_parts_from_a_recorded_one_is_answered_its_fork_and_the_tail_left_there() {
    let root = tempfile::tempdir().expect("root");
    let server = serve(root.path());
    let fingerprint = model("fork");
    const SHARED: usize = 4 * STATE_PAGE_TOKENS + 30;
    const FORK: usize = 4 * STATE_PAGE_TOKENS;

    // One conversation is recorded: six whole pages and a tail at its end.
    let first = parted(SHARED, 1, 100);
    let recorder = store(server.addr(), fingerprint);
    record(&recorder, &first, 0, 500);

    // Another question after the same beginning. None of the first's states is its own, and
    // the pool holds its first four pages under its own names: that is where it forks.
    let second = parted(SHARED, 2, 120);
    let fresh = store(server.addr(), fingerprint);
    let answer = fresh.resume(&second, 0);
    assert_eq!(answer.state, None);
    assert_eq!(answer.fork, Some(FORK));
    assert_eq!(count(&fresh.telemetry().forks), 1);
    assert_eq!(count(&fresh.telemetry().resume_misses), 1);
    // An engine that holds the prompt that far has nothing to leave there, and one that
    // holds a little less does.
    assert_eq!(fresh.resume(&second, FORK).fork, None);
    assert_eq!(fresh.resume(&second, FORK - 1).fork, Some(FORK));
    // The first conversation's own next turn has its state, and no fork past it.
    let mut next = first.to_vec();
    next.extend(prompt(5, 90).iter());
    let answer = fresh.resume(&next, 0);
    expect_image(&answer.state.expect("the recorded turn"), &first, 500);
    assert_eq!(answer.fork, None);
    // A store not used for forks names none.
    let mut config = PoolStateConfig::new(pool_config(server.addr(), fingerprint));
    config.min_gain = 1;
    config.uses.fork = false;
    let quiet = PoolStateStore::new(config);
    quiet.bind(&shape()).expect("bind the shape");
    assert_eq!(quiet.resume(&second, 0), Default::default());

    // The engine leaves its state at the fork as the prompt passes: a tail and no page.
    let at_fork: Arc<[u32]> = second[..FORK].into();
    assert!(fresh.put_tail(
        &at_fork,
        Vec::new(),
        point(&at_fork, 3000),
        StateTier::Durable
    ));
    fresh.flush();
    assert_eq!(count(&fresh.telemetry().tails_stored), 1);
    assert_eq!(count(&fresh.telemetry().pages_stored), 0);

    // A third question, in a third process, resumes there, and so does the second again.
    let third = parted(SHARED, 3, 50);
    let last = store(server.addr(), fingerprint);
    for asked in [&third, &second] {
        let answer = last.resume(asked, 0);
        let image = answer.state.expect("the state at the fork");
        assert_eq!(image.position, FORK);
        assert_eq!(image.pages, rows(asked, 0, FORK));
        assert!(image.partial.is_empty());
        assert_eq!(image.point, point(&asked[..FORK], 3000));
        assert_eq!(answer.fork, None);
    }
    assert_eq!(count(&last.telemetry().forks), 0);

    // A fork whose state would take longer to fetch than its positions to forward is not
    // worth leaving: the link is measured now, and this engine says it is far faster.
    last.note_forward_rate(1e15);
    let other = parted(2 * STATE_PAGE_TOKENS + 9, 8, 200);
    record(&recorder, &other, 0, 64);
    let mut parts = other[..2 * STATE_PAGE_TOKENS + 9].to_vec();
    parts.extend(prompt(9, 70).iter());
    assert_eq!(last.resume(&parts, 0), Default::default());
    assert_eq!(fresh.resume(&parts, 0).fork, Some(2 * STATE_PAGE_TOKENS));
    server.shutdown();
}

#[test]
fn an_arm_whose_rows_are_its_whole_state_resumes_at_the_fork_from_pages_alone() {
    let root = tempfile::tempdir().expect("root");
    let server = serve(root.path());
    let fingerprint = model("rows alone");
    let rows_alone = || {
        let mut config = PoolStateConfig::new(pool_config(server.addr(), fingerprint));
        config.min_gain = 1;
        let store = PoolStateStore::new(config);
        store
            .bind(&StateShape {
                row_bytes: ROW_BYTES,
                signature: "toy arm with no recurrent state".to_owned(),
                rows_alone: true,
            })
            .expect("bind the shape");
        store
    };
    const SHARED: usize = 4 * STATE_PAGE_TOKENS + 30;

    let first = parted(SHARED, 1, 100);
    let recorder = rows_alone();
    record(&recorder, &first, 0, 0);

    // Another question after the same beginning is resumed from the four pages they share,
    // with nothing asked of the engine.
    let second = parted(SHARED, 2, 120);
    let fresh = rows_alone();
    let answer = fresh.resume(&second, 0);
    let image = answer.state.expect("the shared pages");
    assert_eq!(image.position, 4 * STATE_PAGE_TOKENS);
    assert_eq!(image.pages, rows(&second, 0, 4 * STATE_PAGE_TOKENS));
    assert!(image.partial.is_empty() && image.point.is_empty());
    assert_eq!(answer.fork, None);
    assert_eq!(count(&fresh.telemetry().resumes), 1);
    assert_eq!(count(&fresh.telemetry().forks), 0);
    // Not for an engine that already holds them.
    assert!(fresh.resume(&second, 4 * STATE_PAGE_TOKENS).state.is_none());

    // The conversation's own next turn takes its tail, which is further than its pages.
    let mut next = first.to_vec();
    next.extend(prompt(5, 90).iter());
    expect_image(&fresh.resume(&next, 0).state.expect("the tail"), &first, 0);

    // Pages whose tail never arrived are still a state for this arm: every whole page.
    let lone = parted(9, 6, 3 * STATE_PAGE_TOKENS + 20);
    let whole = rows(&lone, 0, 3 * STATE_PAGE_TOKENS);
    assert!(recorder.put_pages(&lone, 0, whole.clone(), StateTier::Durable));
    recorder.flush();
    let image = fresh.resume(&lone, 0).state.expect("the pages");
    assert_eq!(
        (image.position, image.pages),
        (3 * STATE_PAGE_TOKENS, whole)
    );
    server.shutdown();
}

#[test]
fn a_pool_that_is_away_or_a_full_queue_costs_the_recording_and_nothing_else() {
    // Nothing listens here: the recording is dropped and counted, and nothing is resumed.
    let port = TcpListener::bind("127.0.0.1:0").expect("a port");
    let addr = port.local_addr().expect("addr");
    drop(port);
    let away = store(addr, model("away"));
    let tokens = prompt(6, 2 * STATE_PAGE_TOKENS + 3);
    record(&away, &tokens, 0, 16);
    assert_eq!(count(&away.telemetry().dropped), 2);
    assert_eq!(count(&away.telemetry().tails_stored), 0);
    let mut ask = tokens.to_vec();
    ask.push(1);
    assert!(away.resume(&ask, 0).state.is_none());

    // A peer that accepts and never answers holds the writer, and the queue fills behind it:
    // what does not fit is refused at once, and the engine's thread never waits.
    let silent = TcpListener::bind("127.0.0.1:0").expect("a port");
    let mut pool = pool_config(silent.local_addr().expect("addr"), model("silent"));
    pool.io_timeout = Duration::from_millis(1500);
    let mut config = PoolStateConfig::new(pool);
    config.queue_bytes = 3 * shape().page_bytes();
    let slow = PoolStateStore::new(config);
    slow.bind(&shape())
        .expect("a pool that is away is not a refusal");
    let started = std::time::Instant::now();
    let taken = (0..8)
        .filter(|_| {
            slow.put_pages(
                &tokens,
                0,
                rows(&tokens, 0, 2 * STATE_PAGE_TOKENS),
                StateTier::Durable,
            )
        })
        .count();
    assert!(started.elapsed() < Duration::from_millis(500));
    assert!(
        (1..=2).contains(&taken),
        "{taken} of 8 fitted a queue of 3 pages"
    );
    assert_eq!(slow.room(), slow.room().min(3 * shape().page_bytes()));
    slow.flush();
    assert_eq!(count(&slow.telemetry().dropped), 8);
    assert_eq!(count(&slow.telemetry().pages_stored), 0);
}

#[test]
fn a_store_refuses_a_shape_it_cannot_page_and_a_second_shape() {
    let unreachable = "127.0.0.1:9";
    let config = PoolStateConfig::new(PoolConfig::new(unreachable, model("refusals")));
    let state = PoolStateStore::new(config.clone());
    let error = state
        .bind(&StateShape {
            row_bytes: 2 << 20,
            signature: "an arm of 2 MiB a position".to_owned(),
            rows_alone: false,
        })
        .expect_err("a page larger than a frame");
    assert!(error.contains("more than one frame"), "{error}");
    let error = state
        .bind(&StateShape {
            row_bytes: 0,
            signature: "an arm with no rows".to_owned(),
            rows_alone: false,
        })
        .expect_err("no rows");
    assert!(error.contains("no rows"), "{error}");

    // Nothing is taken before a shape is bound, and only one shape ever is.
    let tokens = prompt(7, 70);
    assert!(!state.put_pages(&tokens, 0, rows(&tokens, 0, 64), StateTier::Durable));
    state.bind(&shape()).expect("bind");
    state.bind(&shape()).expect("the same shape again");
    assert!(
        state
            .bind(&StateShape {
                row_bytes: 8,
                signature: "other".to_owned(),
                rows_alone: false,
            })
            .is_err()
    );
    assert_eq!(state.uses(), StateUses::ALL);
    assert!(state.describe().contains(unreachable));
}
