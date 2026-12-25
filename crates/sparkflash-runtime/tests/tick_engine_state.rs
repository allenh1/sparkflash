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

//! The tick engine with a state store: a request's end records its sequence's state, a lane
//! given to another conversation spills it, and a prompt that goes on from a state the engine
//! no longer holds takes it up and forwards only what follows.
//!
//! The walk is the shape walk with a state ([ShapeWalk::with_state]), which refuses any state
//! that is not its ids' own, and the store is in memory. What this cannot see is a device: an
//! arm's own rows and recurrent regions through the same calls are the arm's tests.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sparkflash_model::backend::{BackendError, ModelSession, Sampling, StepOutput};
use sparkflash_model::state::{
    STATE_PAGE_TOKENS, StateImage, StateStore, StateTier, StateUses, state_ids,
};
use sparkflash_model::vision::{ImageGrid, ImageSpan, VisionImage};
use sparkflash_runtime::testing::{
    MemoryStateStore, SHAPE_ROW_BYTES, ShapeSeq, ShapeWalk, StorePut, decode, pick, prompt,
};
use sparkflash_runtime::{
    Absent, HeadRow, Hidden, LaneState, Limits, Pass, Region, RequestId, Segment, StateLayout,
    TickEngine, TickEvent, TickServe, Vision, Walk, WalkCapabilities,
};

fn walk() -> ShapeWalk {
    walk_of(64)
}

/// The walk with passes of `rows` rows.
fn walk_of(rows: usize) -> ShapeWalk {
    ShapeWalk::new(
        StateLayout::new(vec![
            Region::Positional {
                name: "rows",
                bytes_per_row: SHAPE_ROW_BYTES,
            },
            Region::Recurrent {
                name: "sum",
                bytes: 8,
            },
        ]),
        Limits::new(rows, 4_096).with_members(4),
        1,
    )
    .with_state()
}

/// A one-lane engine whose parts are 100 rows, so none ends on a page by itself; with `bulk`
/// its prompts take the bulk chunks, and the exact steps otherwise.
fn wide_engine(store: &Arc<MemoryStateStore>, bulk: bool) -> TickEngine<ShapeWalk> {
    let engine = TickEngine::new(walk_of(100), 1).expect("the engine");
    let mut config = *engine.config();
    config.exchange = bulk;
    if bulk {
        config.bulk_cap = Some(100);
        config.exact_tick_rows = 100;
        config.busy_chunk = 100;
    }
    engine
        .with_config(config)
        .expect("the configuration")
        .with_store(Arc::clone(store) as Arc<dyn StateStore>)
        .expect("the store")
}

fn engine(store: &Arc<MemoryStateStore>, lanes: usize) -> TickEngine<ShapeWalk> {
    TickEngine::new(walk(), lanes)
        .expect("the engine")
        .with_store(Arc::clone(store) as Arc<dyn StateStore>)
        .expect("the store")
}

fn ids(seed: u32, count: usize) -> Vec<u32> {
    (0..count as u32).map(|index| seed + index * 3).collect()
}

/// Ticks until `id`'s prompt answers.
fn first_step(engine: &mut TickEngine<ShapeWalk>, id: RequestId) -> StepOutput {
    loop {
        for event in engine.tick().expect("the tick") {
            match event {
                TickEvent::Prompt { id: got, step } if got == id => return step,
                TickEvent::Failed { error, .. } => panic!("the prompt failed: {error}"),
                _ => {}
            }
        }
    }
}

/// Serves `tokens` and one token of its reply, ends the request and returns the token.
fn turn(engine: &mut TickEngine<ShapeWalk>, tokens: &[u32]) -> u32 {
    let (id, step) = prompt(engine, tokens);
    let reply = step.next_token.expect("a token");
    assert_eq!(reply, pick(*tokens.last().expect("a prompt")));
    decode(engine, id, reply);
    engine.finish(id);
    reply
}

fn drain(engine: &mut TickEngine<ShapeWalk>) {
    while engine.keeping().is_some() {
        engine.pump();
    }
}

const PAGE_BYTES: usize = STATE_PAGE_TOKENS * SHAPE_ROW_BYTES;

#[test]
fn a_finished_request_is_recorded_and_another_engine_goes_on_from_it() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let mut first = engine(&store, 1);
    let opening = ids(1_000, 200);
    let reply = turn(&mut first, &opening);

    // The recording waits for the loop's turns, a page at a time while that is all the store
    // has room for, and the position is in the store only once its tail is.
    store.set_room(PAGE_BYTES);
    assert_eq!(first.keeping(), Some(true));
    first.pump();
    first.pump();
    assert!(store.positions().is_empty());
    drain(&mut first);
    assert_eq!(store.positions(), [200]);
    let page = |first| StorePut::Pages {
        ids: 200,
        first,
        count: 1,
        tier: StateTier::Durable,
    };
    assert_eq!(
        store.puts(),
        [
            page(0),
            page(1),
            page(2),
            StorePut::Tail {
                ids: 200,
                tier: StateTier::Durable
            }
        ]
    );
    assert_eq!(first.kept_counts().recorded, 1);
    store.set_room(usize::MAX);

    // The next turn of the conversation reaches an engine that never saw it.
    let mut next = opening.clone();
    next.push(reply);
    next.extend(ids(7, 150));
    let mut fresh = engine(&store, 1);
    let held = fresh.held(&next, &[], None);
    assert_eq!(held, 0);
    let state = store.resume(&next, held).state.expect("the recorded turn");
    assert_eq!(state.position, 200);
    let id = fresh
        .admit(&next, &[], Sampling::default())
        .expect("admitted");
    fresh.offer(id, state);
    let step = first_step(&mut fresh, id);
    assert_eq!(step.next_token, Some(pick(*next.last().expect("ids"))));
    assert_eq!(fresh.cached(id), Some(200));
    assert_eq!(fresh.history(id).expect("a lane"), next.as_slice());
    // Only the ids past the state were forwarded.
    assert_eq!(
        fresh.walk().chunks().iter().sum::<usize>(),
        next.len() - 200
    );
    assert_eq!(fresh.kept_counts().resumed, 1);

    // Its own end is recorded from the page the store does not have yet.
    fresh.finish(id);
    drain(&mut fresh);
    assert_eq!(store.positions(), [200, next.len()]);
    assert_eq!(
        store.puts()[4..],
        [
            StorePut::Pages {
                ids: next.len(),
                first: 3,
                count: next.len() / STATE_PAGE_TOKENS - 3,
                tier: StateTier::Durable
            },
            StorePut::Tail {
                ids: next.len(),
                tier: StateTier::Durable
            }
        ]
    );

    // The same position is not recorded twice: a prompt that changes nothing below the point
    // and ends the same way hands nothing over.
    let puts = store.puts().len();
    let again = fresh
        .admit(&next, &[], Sampling::default())
        .expect("admitted");
    first_step(&mut fresh, again);
    fresh.finish(again);
    drain(&mut fresh);
    assert_eq!(store.puts().len(), puts);
}

#[test]
fn a_conversation_that_stays_on_its_lane_hands_over_only_its_new_pages() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let mut engine = engine(&store, 1);
    let opening = ids(50, 130);
    let reply = turn(&mut engine, &opening);
    // The next prompt arrives before a page of the first is out: the lane keeps every row
    // below the point, so the recording goes on under the new request.
    let mut next = opening.clone();
    next.push(reply);
    next.extend(ids(9, 200));
    let reply = turn(&mut engine, &next);
    drain(&mut engine);
    assert_eq!(store.positions(), [next.len()]);
    assert_eq!(
        store.puts(),
        [
            StorePut::Pages {
                ids: next.len(),
                first: 0,
                count: next.len() / STATE_PAGE_TOKENS,
                tier: StateTier::Durable
            },
            StorePut::Tail {
                ids: next.len(),
                tier: StateTier::Durable
            }
        ]
    );
    // A third turn, after the second is whole in the store.
    let mut third = next.clone();
    third.push(reply);
    third.extend(ids(3, 100));
    turn(&mut engine, &third);
    drain(&mut engine);
    assert_eq!(
        store.puts()[2],
        StorePut::Pages {
            ids: third.len(),
            first: next.len() / STATE_PAGE_TOKENS,
            count: third.len() / STATE_PAGE_TOKENS - next.len() / STATE_PAGE_TOKENS,
            tier: StateTier::Durable
        }
    );
    assert_eq!(engine.kept_counts().recorded, 2);
}

#[test]
fn a_lane_given_to_another_conversation_spills_its_state_first() {
    let spill_only = StateUses {
        resume: true,
        record: false,
        spill: true,
        fork: false,
    };
    let store = MemoryStateStore::new(spill_only, usize::MAX);
    let mut engine = engine(&store, 1);
    let opening = ids(400, 200);
    let reply = turn(&mut engine, &opening);
    // Nothing is recorded at the request's end.
    assert_eq!(engine.keeping(), None);
    assert!(store.puts().is_empty());

    // Another conversation takes the only lane: the first one's state goes to the store's
    // fast tier, whole, before its rows are overwritten.
    turn(&mut engine, &ids(90_000, 100));
    assert_eq!(
        store.puts(),
        [
            StorePut::Pages {
                ids: 200,
                first: 0,
                count: 3,
                tier: StateTier::Fast
            },
            StorePut::Tail {
                ids: 200,
                tier: StateTier::Fast
            }
        ]
    );
    assert_eq!(engine.kept_counts().spilled, 1);

    // And the first conversation comes back to it.
    let mut next = opening.clone();
    next.push(reply);
    next.extend(ids(5, 40));
    let held = engine.held(&next, &[], None);
    assert_eq!(held, 0);
    let state = store.resume(&next, held).state.expect("the spilled state");
    let id = engine
        .admit(&next, &[], Sampling::default())
        .expect("admitted");
    engine.offer(id, state);
    let opened = engine.walk().opened();
    first_step(&mut engine, id);
    assert_eq!(engine.cached(id), Some(200));
    // The state is written into the lane's own sequence, cleared in place: a second
    // sequence beside it would hold a second set of the arm's buffers.
    assert_eq!(engine.walk().opened(), opened);
    // The lane it displaced (the second conversation's) was spilled in its turn.
    assert_eq!(engine.kept_counts().spilled, 2);
    assert_eq!(store.positions(), [100, 200]);
    engine.finish(id);

    // A store with no room for what is left of a state (here its rows past the pages the
    // store already has, and its point) gets none of it.
    store.set_room(64);
    let puts = store.puts().len();
    turn(&mut engine, &ids(70_000, 300));
    assert_eq!(store.puts().len(), puts);
    assert_eq!(engine.kept_counts().dropped, 1);
}

#[test]
fn a_lane_given_up_for_room_gives_its_sequence_up_before_another_is_opened() {
    // Two lanes share one chunk of memory. The first conversation holds it on its lane; the
    // second is placed on the empty lane, which has room only once the first lane is given up.
    let mut engine = TickEngine::new(walk().with_chunks(1), 2).expect("the engine");
    turn(&mut engine, &ids(400, 200));
    assert_eq!((engine.walk().opened(), engine.walk().most_alive()), (2, 2));
    turn(&mut engine, &ids(90_000, 100));
    // The lane was given a fresh sequence, and at no moment was there one beside the lanes': a
    // real arm's sequence holds gigabytes of device buffers, and an arm that keeps a dropped
    // one's for the next would have kept that third set for good.
    assert_eq!(engine.walk().opened(), 3, "the idle lane was given up");
    assert_eq!(engine.walk().most_alive(), 2);
    // The lane that was given up serves again.
    turn(&mut engine, &ids(7, 300));
    assert_eq!(engine.walk().most_alive(), 2);
}

#[test]
fn a_state_the_lane_cannot_take_costs_the_hit_and_nothing_else() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let mut engine = engine(&store, 1);
    let tokens = ids(10, 300);
    // A state of the right shape whose bytes are not these ids'.
    let bad = StateImage {
        position: 128,
        pages: vec![0u8; 2 * PAGE_BYTES],
        partial: Vec::new(),
        point: vec![0u8; 8],
    };
    let id = engine
        .admit(&tokens, &[], Sampling::default())
        .expect("admitted");
    engine.offer(id, bad);
    let step = first_step(&mut engine, id);
    assert_eq!(step.next_token, Some(pick(*tokens.last().expect("ids"))));
    assert_eq!(engine.cached(id), Some(0));
    assert_eq!(engine.history(id).expect("a lane"), tokens.as_slice());
    assert_eq!(engine.kept_counts().refused, 1);
    // The lane that could not take the state is given a fresh sequence in the old one's place.
    assert_eq!((engine.walk().opened(), engine.walk().most_alive()), (2, 1));

    // A state that is behind what the lane holds, or that leaves no row to head, is not taken.
    engine.finish(id);
    drain(&mut engine);
    let mut next = tokens.clone();
    next.extend(ids(2, 10));
    let behind = store.resume(&next, 0).state.expect("the recorded state");
    assert_eq!(behind.position, 300);
    let id = engine
        .admit(&next, &[], Sampling::default())
        .expect("admitted");
    engine.offer(id, behind);
    first_step(&mut engine, id);
    assert_eq!(engine.cached(id), Some(300));
    assert_eq!(engine.kept_counts().resumed, 0);
}

/// A prompt of the ids every conversation here begins with, then `count` ids of its own.
fn forked(seed: u32, count: usize) -> Vec<u32> {
    let mut tokens = ids(50_000, 300);
    tokens.extend(ids(seed, count));
    tokens
}

/// The positions the engine's parts ended at, from the chunks its walk ran.
fn part_ends(engine: &TickEngine<ShapeWalk>) -> Vec<usize> {
    engine
        .walk()
        .chunks()
        .iter()
        .scan(0usize, |end, rows| {
            *end += rows;
            Some(*end)
        })
        .collect()
}

#[test]
fn a_prompt_that_parts_from_a_recorded_one_leaves_its_state_at_the_fork() {
    leaves_its_state_at_the_fork(false);
}

#[test]
fn a_bulk_prompt_that_parts_from_a_recorded_one_leaves_its_state_at_the_fork() {
    leaves_its_state_at_the_fork(true);
}

fn leaves_its_state_at_the_fork(bulk: bool) {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let first = forked(1, 50);
    {
        let mut engine = wide_engine(&store, bulk);
        turn(&mut engine, &first);
        drain(&mut engine);
        // Left to itself no part ends on the fourth page.
        assert_eq!(part_ends(&engine)[..3], [100, 200, 300]);
    }
    assert_eq!(store.positions(), [first.len()]);
    let recorded = store.puts().len();

    // Another question after the same 300 ids: no state of the first conversation is one of
    // this prompt's, and the four whole pages they share are in the store.
    let second = forked(2, 60);
    let answer = store.resume(&second, 0);
    assert_eq!(answer.state, None);
    assert_eq!(answer.fork, Some(4 * STATE_PAGE_TOKENS));
    let mut engine = wide_engine(&store, bulk);
    let id = engine
        .admit(&second, &[], Sampling::default())
        .expect("admitted");
    engine.fork_at(id, 4 * STATE_PAGE_TOKENS);
    let step = first_step(&mut engine, id);
    assert_eq!(step.next_token, Some(pick(*second.last().expect("ids"))));
    // A part ended at the fork, and the tail went out there with no page: the store has them.
    assert_eq!(part_ends(&engine), [100, 200, 256, 356, 360]);
    assert_eq!(
        store.puts()[recorded..],
        [StorePut::Tail {
            ids: 4 * STATE_PAGE_TOKENS,
            tier: StateTier::Durable
        }]
    );
    assert_eq!(engine.kept_counts().forked, 1);
    // Its own end is recorded from the fork's pages on.
    engine.finish(id);
    drain(&mut engine);
    assert_eq!(
        store.puts()[recorded + 1..],
        [
            StorePut::Pages {
                ids: second.len(),
                first: 4,
                count: 1,
                tier: StateTier::Durable
            },
            StorePut::Tail {
                ids: second.len(),
                tier: StateTier::Durable
            }
        ]
    );
    assert_eq!(
        store.positions(),
        [4 * STATE_PAGE_TOKENS, first.len(), second.len()]
    );

    // A third question resumes at the fork: the state left there is its ids' own, which the
    // walk checks byte for byte, and there is nothing further to leave.
    let third = forked(3, 40);
    let answer = store.resume(&third, 0);
    assert_eq!(answer.fork, None);
    let state = answer.state.expect("the state at the fork");
    assert_eq!(state.position, 4 * STATE_PAGE_TOKENS);
    let mut fresh = wide_engine(&store, bulk);
    let id = fresh
        .admit(&third, &[], Sampling::default())
        .expect("admitted");
    fresh.offer(id, state);
    let step = first_step(&mut fresh, id);
    assert_eq!(step.next_token, Some(pick(*third.last().expect("ids"))));
    assert_eq!(fresh.cached(id), Some(4 * STATE_PAGE_TOKENS));
    assert_eq!(
        fresh.walk().chunks().iter().sum::<usize>(),
        third.len() - 4 * STATE_PAGE_TOKENS
    );
    assert_eq!(fresh.kept_counts().resumed, 1);
    assert_eq!(fresh.kept_counts().forked, 0);
}

#[test]
fn a_fork_is_left_only_where_the_prompt_passes_and_only_when_asked_for() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let first = forked(1, 50);
    let mut engine = engine(&store, 1);
    let reply = turn(&mut engine, &first);
    drain(&mut engine);
    let recorded = store.puts().len();

    // The conversation's own next turn goes on from the lane, which is past the fork the
    // caller names: no part ends there and nothing is left.
    let mut next = first.clone();
    next.push(reply);
    next.extend(ids(9, 80));
    let id = engine
        .admit(&next, &[], Sampling::default())
        .expect("admitted");
    engine.fork_at(id, 4 * STATE_PAGE_TOKENS);
    first_step(&mut engine, id);
    assert_eq!(engine.kept_counts().forked, 0);
    assert_eq!(store.puts().len(), recorded);
    // Nor at a position the prompt does not reach.
    engine.finish(id);
    drain(&mut engine);
    let recorded = store.puts().len();
    let other = forked(4, 20);
    let id = engine
        .admit(&other, &[], Sampling::default())
        .expect("admitted");
    engine.fork_at(id, other.len());
    first_step(&mut engine, id);
    assert_eq!(engine.kept_counts().forked, 0);
    assert_eq!(store.puts().len(), recorded);

    // A store not used for forks names none, and an engine on it leaves none when told to.
    let quiet = StateUses {
        fork: false,
        ..StateUses::ALL
    };
    let store = MemoryStateStore::new(quiet, usize::MAX);
    let mut engine = self::engine(&store, 1);
    turn(&mut engine, &first);
    drain(&mut engine);
    let second = forked(2, 60);
    assert_eq!(store.resume(&second, 0).fork, None);
    let mut fresh = wide_engine(&store, false);
    let id = fresh
        .admit(&second, &[], Sampling::default())
        .expect("admitted");
    fresh.fork_at(id, 4 * STATE_PAGE_TOKENS);
    first_step(&mut fresh, id);
    assert_eq!(fresh.kept_counts().forked, 0);
    assert_eq!(store.positions(), [first.len()]);
    assert_eq!(part_ends(&fresh), [100, 200, 300, 360]);
}

#[test]
fn served_sessions_fork_where_their_prompts_part() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let first = forked(1, 50);
    {
        let serve = TickServe::start_ready(engine(&store, 1), 1).expect("serve");
        let mut session = serve.open().expect("a session");
        session.prefill(&first).expect("the prompt");
        session.park();
        wait_for("the recording", || store.positions() == [first.len()]);
    }
    // The next process is asked another question after the same beginning: it forwards the
    // whole prompt, and leaves the fork's state on its way.
    let second = forked(2, 60);
    {
        let serve = TickServe::start_ready(engine(&store, 1), 1).expect("serve");
        let mut session = serve.open().expect("a session");
        let step = session.prefill(&second).expect("the prompt");
        assert_eq!(step.next_token, Some(pick(*second.last().expect("ids"))));
        assert_eq!(session.cached_tokens(), 0);
        assert_eq!(
            session.stored_tokens(),
            Some(0),
            "the store was asked and gave nothing"
        );
        assert_eq!(store.positions(), [4 * STATE_PAGE_TOKENS, first.len()]);
        session.park();
        wait_for("the recording", || store.positions().len() == 3);
    }
    // And the one after that resumes there.
    let third = forked(3, 40);
    let serve = TickServe::start_ready(engine(&store, 1), 1).expect("serve");
    let mut session = serve.open().expect("a session");
    let step = session.prefill(&third).expect("the prompt");
    assert_eq!(step.next_token, Some(pick(*third.last().expect("ids"))));
    assert_eq!(session.cached_tokens(), 4 * STATE_PAGE_TOKENS);
    assert_eq!(session.stored_tokens(), Some(4 * STATE_PAGE_TOKENS));
    assert_eq!(store.positions().len(), 3);
}

#[test]
fn an_engine_that_cannot_use_a_store_refuses_it() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    // An arm whose state stays in its sequence.
    let plain = ShapeWalk::new(
        StateLayout::new(vec![Region::Positional {
            name: "rows",
            bytes_per_row: 4,
        }]),
        Limits::new(64, 4_096),
        1,
    );
    let error = TickEngine::new(plain, 1)
        .expect("the engine")
        .with_store(Arc::clone(&store) as Arc<dyn StateStore>)
        .err()
        .expect("refused");
    assert!(
        error
            .to_string()
            .contains("does not hand its sequence state out"),
        "{error}"
    );
    assert!(error.to_string().contains("memory state store"), "{error}");

    // A prompt path that skips layers below the prompt's last rows.
    let skipping = TickEngine::new(walk(), 1).expect("the engine");
    let mut config = *skipping.config();
    config.decoder_skip = true;
    let error = skipping
        .with_config(config)
        .expect("the configuration")
        .with_store(store as Arc<dyn StateStore>)
        .err()
        .expect("refused");
    assert!(
        error.to_string().contains("skip the decoder layers"),
        "{error}"
    );
}

fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn a_served_session_records_at_its_park_and_the_next_process_resumes() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let opening = ids(3_000, 500);
    let reply = {
        let serve = TickServe::start_ready(engine(&store, 2), 2).expect("serve");
        let mut session = serve.open().expect("a session");
        let step = session.prefill(&opening).expect("the prompt");
        let reply = step.next_token.expect("a token");
        session.decode(reply).expect("a step");
        session.park();
        // The recording is the serving thread's own work, with no request to wake it.
        wait_for("the recording", || store.positions() == [500]);
        reply
    };

    let serve = TickServe::start_ready(engine(&store, 2), 2).expect("serve");
    let mut session = serve.open().expect("a session");
    let mut next = opening.clone();
    next.push(reply);
    next.extend(ids(8, 64));
    let step = session.prefill(&next).expect("the prompt");
    assert_eq!(step.next_token, Some(pick(*next.last().expect("ids"))));
    assert_eq!(session.cached_tokens(), 500);
    assert_eq!(
        session.stored_tokens(),
        Some(500),
        "the whole hit came from the store"
    );

    // A second session of the same conversation finds the first one's lane busy and takes
    // the state from the store as well; a session with nothing in the store starts cold.
    let mut other = serve.open().expect("a session");
    other.prefill(&next).expect("the prompt");
    assert_eq!(other.cached_tokens(), 500);
    assert_eq!(other.stored_tokens(), Some(500));
    drop(other);
    let mut cold = serve.open().expect("a session");
    cold.prefill(&ids(11, 300)).expect("the prompt");
    assert_eq!(cold.cached_tokens(), 0);
    assert_eq!(cold.stored_tokens(), Some(0));

    // The first session asked again holds the conversation itself: the hit is the lane's own
    // memory, and none of it is the store's.
    let mut longer = next.clone();
    longer.extend(ids(9, 32));
    session.prefill(&longer).expect("the prompt");
    assert!(
        session.cached_tokens() >= 500,
        "{}",
        session.cached_tokens()
    );
    assert_eq!(session.stored_tokens(), Some(0));
}

#[test]
fn a_prompt_asks_the_store_when_the_lane_it_is_placed_on_cannot_resume_it() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let serve = TickServe::start_ready(engine(&store, 2), 2).expect("serve");
    let opening = ids(4_000, 300);
    let mut longer = opening.clone();
    longer.extend(ids(9_000, 60));
    // A lane holds the opening, and the other the opening and 60 ids more.
    let sessions = [&opening, &longer].map(|tokens| {
        let mut session = serve.open().expect("a session");
        session.prefill(tokens).expect("the prompt");
        session
    });
    drop(sessions);
    wait_for("the recordings", || store.positions() == [300, 360]);
    // Thirty of those 60 ids on, the prompt parts from the second lane's: it shares the most
    // with that one, which has no way back to where they part. The first lane's 300 are not
    // the prompt's there, and the store's are.
    let mut parted = longer[..330].to_vec();
    parted.extend(ids(70_000, 40));
    let mut session = serve.open().expect("a session");
    session.prefill(&parted).expect("the prompt");
    assert_eq!(session.cached_tokens(), 300);
    assert_eq!(session.stored_tokens(), Some(300));
}

/// A two-lane engine that keeps no states; with `bulk` its prompts take the bulk chunks.
fn two_lanes<W: Walk>(walk: W, bulk: bool) -> TickEngine<W> {
    let engine = TickEngine::new(walk, 2).expect("the engine");
    let mut config = *engine.config();
    config.exchange = bulk;
    config.bulk_cap = bulk.then_some(64);
    engine.with_config(config).expect("the configuration")
}

#[test]
fn a_conversation_goes_back_to_its_lane() {
    // Each chunk path keeps count of what its lane holds.
    for bulk in [false, true] {
        let mut engine = two_lanes(walk(), bulk);
        let openings = [ids(1_000, 300), ids(5_000, 300)];
        for opening in &openings {
            let (id, _) = prompt(&mut engine, opening);
            engine.finish(id);
        }
        // The one that spoke last goes on first: the lane given up longest ago is the other's.
        for opening in openings.iter().rev() {
            let mut next = opening.clone();
            next.extend(ids(9, 40));
            assert_eq!(engine.held(&next, &[], None), 300, "bulk {bulk}");
            let (id, _) = prompt(&mut engine, &next);
            assert_eq!(engine.cached(id), Some(300), "bulk {bulk}");
            engine.finish(id);
        }
    }
}

#[test]
fn conversations_that_began_alike_go_back_to_their_own_lanes() {
    for bulk in [false, true] {
        // The picture walk drafts nothing, so a lane is resumed at its reply's end.
        let mut engine = two_lanes(picture_walk(), bulk);
        // The same prompt twice, on two lanes, and a token of the reply to each.
        let mut opening = ids(1_000, 300);
        let first = [(); 2].map(|()| prompt(&mut engine, &opening));
        for (id, step) in first {
            let reply = step.next_token.expect("a token");
            decode(&mut engine, id, reply);
            engine.finish(id);
        }
        opening.push(pick(opening[299]));
        // They part in their second turns, which resume past the prompts the lanes served.
        let mut talks = [20_000, 30_000].map(|seed| {
            let mut talk = opening.clone();
            talk.extend(ids(seed, 40));
            talk
        });
        let second = [0, 1].map(|talk| prompt(&mut engine, &talks[talk]).0);
        for id in second {
            assert_eq!(engine.cached(id), Some(301), "bulk {bulk}");
            engine.finish(id);
        }
        for talk in talks.iter_mut().rev() {
            talk.extend(ids(9, 40));
            assert_eq!(engine.held(talk, &[], None), 341, "bulk {bulk}");
            let (id, _) = prompt(&mut engine, talk);
            assert_eq!(engine.cached(id), Some(341), "bulk {bulk}");
            engine.finish(id);
        }
    }
}

/// The shape walk with a picture path: a picture's rows are its placeholders', and the walk
/// records how many pictures each prompt had it encode.
struct PictureWalk {
    shape: ShapeWalk,
    encoded: Arc<Mutex<Vec<usize>>>,
}

struct PictureVision;

impl Vision<PictureWalk> for PictureVision {
    const PRESENT: bool = true;

    fn encode(
        walk: &PictureWalk,
        seq: &mut ShapeSeq,
        _tokens: &[u32],
        images: &[VisionImage],
    ) -> Result<(), BackendError> {
        let start = seq.position();
        let fresh = images.iter().filter(|image| image.span.start >= start);
        let mut encoded = walk.encoded.lock().expect("the encode record");
        encoded.push(fresh.count());
        Ok(())
    }

    fn clear(_walk: &PictureWalk, _seq: &mut ShapeSeq) {}
}

impl Walk for PictureWalk {
    type Seq = ShapeSeq;
    type Hidden = Hidden;
    type Drafter = Absent;
    type Vision = PictureVision;

    const CAPABILITIES: WalkCapabilities = ShapeWalk::CAPABILITIES;

    fn layout(&self) -> &StateLayout {
        self.shape.layout()
    }

    fn open(&self) -> Result<ShapeSeq, BackendError> {
        self.shape.open()
    }

    fn limits(&self) -> Limits {
        self.shape.limits()
    }

    fn drafter(&self) -> &Absent {
        &Absent("the picture walk drafts nothing")
    }

    fn set_sampling(&self, seq: &mut ShapeSeq, sampling: Sampling) {
        self.shape.set_sampling(seq, sampling);
    }

    fn walk(
        &self,
        segments: &mut [Segment<'_, ShapeSeq>],
        pass: Pass<'_>,
    ) -> Result<Hidden, BackendError> {
        self.shape.walk(segments, pass)
    }

    fn head(
        &self,
        hidden: &mut Hidden,
        rows: &mut [HeadRow<'_, ShapeSeq>],
    ) -> Result<Vec<StepOutput>, BackendError> {
        self.shape.head(hidden, rows)
    }
}

fn picture_walk() -> PictureWalk {
    PictureWalk {
        shape: walk(),
        encoded: Arc::default(),
    }
}

fn picture_engine(store: &Arc<MemoryStateStore>, lanes: usize) -> TickEngine<PictureWalk> {
    TickEngine::new(picture_walk(), lanes)
        .expect("the engine")
        .with_store(Arc::clone(store) as Arc<dyn StateStore>)
        .expect("the store")
}

/// Where [about]'s picture stands: 42 positions, from inside the second page into the third.
const PICTURE: std::ops::Range<usize> = 100..142;

/// The picture of content `key` at [PICTURE].
fn picture(key: u8) -> VisionImage {
    let span = ImageSpan {
        start: PICTURE.start,
        grid: ImageGrid {
            n_llm_h: 5,
            n_llm_w: 7,
            best_height: 5,
            best_width: 7,
            line_stride: 8,
        },
        key: [key; 32],
    };
    assert_eq!(span.end(), PICTURE.end);
    VisionImage {
        span,
        pixels: Arc::from(&[][..]),
    }
}

/// A question about a picture: the ids every one here begins with, the picture's placeholders
/// (one id, whatever it shows), `shared` more ids every one has, and `count` of its own.
fn about(shared: usize, seed: u32, count: usize) -> Vec<u32> {
    let mut tokens = ids(50_000, PICTURE.start);
    tokens.extend(PICTURE.map(|_| 7));
    tokens.extend(ids(60_000, shared));
    tokens.extend(ids(seed, count));
    tokens
}

/// Asks a process of its own about the picture `key`, waits for its state and returns the
/// positions its prompt was resumed at, the store's share of them, and the pictures it encoded.
fn asked(store: &Arc<MemoryStateStore>, tokens: &[u32], key: u8) -> (usize, Option<usize>, usize) {
    let engine = picture_engine(store, 1);
    let encoded = Arc::clone(&engine.walk().encoded);
    let serve = TickServe::start_ready(engine, 1).expect("serve");
    let mut session = serve.open().expect("a session");
    let step = session
        .prefill_images(tokens, &[picture(key)])
        .expect("the prompt");
    assert_eq!(step.next_token, Some(pick(*tokens.last().expect("ids"))));
    let (cached, stored) = (session.cached_tokens(), session.stored_tokens());
    session.park();
    let named = state_ids(tokens, [picture(key).span]).into_owned();
    let mut longer = named.clone();
    longer.push(0);
    wait_for("the recording", || {
        store
            .resume(&longer, 0)
            .state
            .is_some_and(|state| state.position == named.len())
    });
    let encoded = encoded.lock().expect("the encode record");
    (cached, stored, encoded.iter().sum())
}

#[test]
fn a_conversation_about_a_picture_is_taken_up_with_that_picture_and_no_other() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let opening = about(0, 1, 158);
    assert_eq!(asked(&store, &opening, 1), (0, Some(0), 1));
    // The next turn, in a process that never saw the picture: it is not encoded again.
    let mut next = opening.clone();
    next.extend(ids(2, 60));
    assert_eq!(asked(&store, &next, 1), (300, Some(300), 0));
    // The same ids about another picture are another conversation.
    assert_eq!(asked(&store, &next, 2), (0, Some(0), 1));
    next.extend(ids(3, 60));
    assert_eq!(asked(&store, &next, 2), (360, Some(360), 0));
}

#[test]
fn questions_about_a_picture_fork_past_it_and_never_inside_it() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    // Two whole pages are the same, and the second ends inside the picture: a prompt encodes a
    // picture whole, so no state is left there.
    assert_eq!(asked(&store, &about(10, 1, 100), 1), (0, Some(0), 1));
    assert_eq!(asked(&store, &about(10, 2, 120), 1), (0, Some(0), 1));
    assert_eq!(store.positions(), [252, 272]);
    let inside = state_ids(&about(10, 3, 90), [picture(1).span]).into_owned();
    assert_eq!(store.resume(&inside, 0).fork, Some(128));

    // With more of the beginning alike, the state is left past the picture and named by it.
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    assert_eq!(asked(&store, &about(80, 1, 100), 1), (0, Some(0), 1));
    assert_eq!(asked(&store, &about(80, 2, 120), 1), (0, Some(0), 1));
    assert_eq!(store.positions(), [192, 322, 342]);
    assert_eq!(asked(&store, &about(80, 3, 90), 1), (192, Some(192), 0));
    // Another picture's question shares the page before it, and leaves its state there.
    assert_eq!(asked(&store, &about(80, 4, 95), 2), (0, Some(0), 1));
    assert_eq!(store.positions(), [64, 192, 312, 317, 322, 342]);
}

#[test]
fn a_state_that_ends_inside_a_picture_costs_the_hit_and_nothing_else() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let tokens = about(0, 1, 158);
    // The shape walk's own state of the first two pages, which end inside the picture.
    let mut plain = engine(&store, 1);
    turn(&mut plain, &tokens[..128]);
    drain(&mut plain);
    let inside = store.resume(&tokens, 0).state.expect("the recorded state");
    assert_eq!(inside.position, 128);

    let mut engine = picture_engine(&store, 1);
    let id = engine
        .admit(&tokens, &[picture(1)], Sampling::default())
        .expect("admitted");
    engine.offer(id, inside);
    while engine
        .history(id)
        .is_none_or(|held| held.len() < tokens.len())
    {
        for event in engine.tick().expect("the tick") {
            if let TickEvent::Failed { error, .. } = event {
                panic!("the prompt failed: {error}");
            }
        }
    }
    assert_eq!(engine.cached(id), Some(0));
    let counts = engine.kept_counts();
    assert_eq!((counts.resumed, counts.refused), (0, 1));
    assert_eq!(*engine.walk().encoded.lock().expect("the record"), [1]);
}

#[test]
fn a_prompt_goes_to_the_lane_that_holds_its_picture() {
    let store = MemoryStateStore::new(StateUses::ALL, usize::MAX);
    let serve = TickServe::start_ready(picture_engine(&store, 2), 2).expect("serve");
    let opening = about(0, 1, 158);
    let mut next = opening.clone();
    next.extend(ids(2, 60));
    // Two conversations of the same ids about two pictures, a lane each.
    let mut sessions = [1u8, 2].map(|key| {
        let mut session = serve.open().expect("a session");
        session
            .prefill_images(&opening, &[picture(key)])
            .expect("the prompt");
        (key, session)
    });
    for (_, session) in &mut sessions {
        session.park();
    }
    // The second goes on first: the lane given up longest ago holds the same ids and the other
    // picture.
    for (key, session) in sessions.iter_mut().rev() {
        session
            .prefill_images(&next, &[picture(*key)])
            .expect("the prompt");
        assert_eq!(session.cached_tokens(), 300, "picture {key}");
        assert_eq!(session.stored_tokens(), Some(0), "picture {key}");
    }
}
