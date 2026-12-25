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

//! A serving engine's sequence states, kept in the pool.
//!
//! [PoolStateStore] is the pool as a [StateStore]: the tick engine hands it the pages of a
//! sequence's rows and the tail that completes a position, and a request's thread asks it for
//! the state of the longest beginning of its prompt.
//!
//! A model keeps two sections in the pool. The rows section holds whole pages of
//! [STATE_PAGE_TOKENS] positions, each named by the chained uid of the ids up to its end
//! ([chain_uids]), so every conversation that shares a beginning shares those pages. The tails
//! section holds, for each recorded position, the rows past its last whole page and the
//! recurrent state there, cut into [TAIL_PART_BYTES] parts named by the position's ids before
//! its last. The last id is written in the tail instead: a chat template may end a prompt on an
//! id its next turn merges into another, and [StateStore::spelling] then names the ids the
//! state was recorded under so the serving host can spell the next prompt with them.
//! Both fingerprints are derived from the model's and from the arm's [StateShape], so two
//! arms, or two layouts of one arm, never read each other's bytes.
//!
//! Writing is behind the engine: [StateStore::put_pages] and [StateStore::put_tail] push onto
//! a queue bounded in bytes and return, and one thread drains it. A page the pool already
//! holds is not sent again. A tail is written only once the pool holds every page under it, so
//! a position is either whole in the pool or not there. Reading is the request's own thread:
//! [StateStore::resume] finds the highest recorded position of the prompt, checks its pages
//! are all still there, and fetches them over several connections. The writer sends nothing
//! while a resume reads, and looks every few megabytes: a request waits on its resume, and
//! nothing waits on a recording.
//!
//! A state is weighed before it is fetched. Carrying it over the link can take longer than
//! forwarding its positions again (a long sliding-window tail over a slow link does), so a
//! resume compares the two: the bytes to fetch at the link's measured rate against the
//! positions it would save at the engine's measured prompt rate
//! ([StateStore::note_forward_rate]). A process that has measured neither uses the rate the
//! tail was recorded with and the time its first part took. A state that loses is left in the
//! pool and the prompt is forwarded; [PoolStateConfig::always] takes it regardless.
//!
//! The pool is also the index of what prompts share. A page's name is chained over every id
//! before it, so the leading pages of a prompt that the pool holds are the ones some recorded
//! sequence shares with it, whoever recorded them, and one probe finds where they end: the
//! prompt's fork. No tree of ids is kept here or in the daemon, which never sees an id. An
//! arm whose rows are its whole state ([StateShape::rows_alone]) is resumed at the fork from
//! the pages. For any other the fork is answered to the engine ([Resumed::fork]), which hands
//! a tail out there as its prompt passes, and the next prompt that parts at the same place
//! finds that tail as it finds any other.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

use parking_lot::{Condvar, Mutex};
use sparkflash_model::state::{
    Resumed, STATE_PAGE_TOKENS, StateImage, StateShape, StateStore, StateTier, StateUses,
};

use super::client::{PoolClient, PoolConfig};
use super::uid::{ModelFingerprint, POOL_ID_BYTES, PageUid, chain_uids};
use super::wire::{MAX_BODY_BYTES, MAX_PROBE_UIDS, PoolTier, PutStatus};

/// Bytes in one part of a tail.
pub const TAIL_PART_BYTES: usize = 1 << 20;

/// Bytes of queued pages and tails a store holds by default before it drops what comes next.
pub const DEFAULT_QUEUE_BYTES: usize = 1 << 30;

/// Connections a resume fetches pages over by default.
pub const DEFAULT_CONNECTIONS: usize = 8;

/// Positions a pooled state must be ahead of what the engine already holds to be fetched.
pub const DEFAULT_MIN_GAIN: usize = 256;

/// Positions a prompt is left to forward from which a lookup says what the pool held of it.
const REPORT_LEFT: usize = 16_384;

/// Recorded positions of one prompt a resume tries, highest first, before it gives up.
const RESUME_TRIES: usize = 4;

/// Tails of other sequences ([Untaken::Other]) a resume passes over on its way to one of the
/// prompt's own. Each costs one part, so they do not count against [RESUME_TRIES].
const OTHER_TAILS: usize = 32;

// The version moves with the tail's format ([TAIL_MAGIC]): a uid names one encoding, and the
// pool keeps the first bytes it is given under a uid.
const TAIL_UID_CONTEXT: &str = "sparkflash kv pool 2026-12 state tail uid v3";
const TAIL_MAGIC: [u8; 8] = *b"SFTAIL03";
/// Magic, position, partial bytes, point bytes, the digest of what follows the header, then
/// the positions a second the recording engine forwarded a prompt at (zero: not measured).
const TAIL_HEADER_BYTES: usize = 8 + 8 + 8 + 8 + POOL_ID_BYTES + 8 + 8;

/// How a [PoolStateStore] reaches the pool and what it is used for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolStateConfig {
    /// The pool, and the model's fingerprint. The sections are derived from it.
    pub pool: PoolConfig,
    /// What the pool is used for.
    pub uses: StateUses,
    /// The operator asked for `uses.fork` by name: an engine that leaves no state at a fork is
    /// refused instead of served without it.
    pub fork_named: bool,
    /// Bytes of pages and tails that may wait to be written.
    pub queue_bytes: usize,
    /// Connections a resume fetches pages over.
    pub connections: usize,
    /// Positions a pooled state must be ahead of the engine's own to be fetched.
    pub min_gain: usize,
    /// Take a state whenever the pool holds one. Off, the default, a state is left in the
    /// pool when fetching it is estimated to take longer than forwarding its positions: the
    /// link's measured rate against the engine's measured prompt rate.
    pub always: bool,
}

impl PoolStateConfig {
    /// A store on `pool` used for everything, with the default queue and connections.
    #[must_use]
    pub const fn new(pool: PoolConfig) -> Self {
        Self {
            pool,
            uses: StateUses::ALL,
            fork_named: false,
            queue_bytes: DEFAULT_QUEUE_BYTES,
            connections: DEFAULT_CONNECTIONS,
            min_gain: DEFAULT_MIN_GAIN,
            always: false,
        }
    }
}

/// Counters of a [PoolStateStore], for the boot log and the tests.
#[derive(Debug, Default)]
pub struct PoolStateTelemetry {
    /// Pages handed to the store.
    pub pages_queued: AtomicU64,
    /// Pages the pool took.
    pub pages_stored: AtomicU64,
    /// Pages the pool already held.
    pub pages_already_held: AtomicU64,
    /// Pages and tails dropped: the queue was full, the pool was away or it refused them.
    pub dropped: AtomicU64,
    /// Tails written: positions made resumable.
    pub tails_stored: AtomicU64,
    /// Tails not written because a page under them was missing.
    pub tails_withheld: AtomicU64,
    /// Prompts that took a state up from the pool.
    pub resumes: AtomicU64,
    /// Positions those prompts did not forward.
    pub resumed_tokens: AtomicU64,
    /// Prompts the pool had no state for.
    pub resume_misses: AtomicU64,
    /// Prompts whose state was left in the pool: forwarding was estimated the faster.
    pub resume_skips: AtomicU64,
    /// Bytes fetched by resumes.
    pub resumed_bytes: AtomicU64,
    /// Prompts answered with a fork: a position to leave a state at as they pass.
    pub forks: AtomicU64,
}

/// Most bytes the writer sends between two looks at whether a resume has begun, so a
/// recording in flight leaves the link to it within a moment.
const WRITE_STEP_BYTES: usize = 8 << 20;

/// One queued write.
enum Item {
    Pages {
        tokens: Arc<[u32]>,
        first_page: usize,
        pages: Vec<u8>,
        tier: StateTier,
    },
    Tail {
        tokens: Arc<[u32]>,
        partial: Vec<u8>,
        point: Vec<u8>,
        tier: StateTier,
        /// The engine's prompt rate when the tail was handed over, zero when not measured.
        rate: f64,
    },
}

impl Item {
    fn bytes(&self) -> usize {
        match self {
            Self::Pages { pages, .. } => pages.len(),
            Self::Tail { partial, point, .. } => partial.len() + point.len(),
        }
    }
}

#[derive(Default)]
struct QueueState {
    items: VecDeque<Item>,
    bytes: usize,
    /// Whether the writer is in the middle of an item it took off the queue.
    writing: bool,
    stop: bool,
}

struct Queue {
    state: Mutex<QueueState>,
    wake: Condvar,
    idle: Condvar,
    limit: usize,
}

/// Lets a resume have the link. A request waits on its resume and nothing waits on a
/// recording, and on a link whose two directions share the air (measured over Wi-Fi) an upload
/// beside a fetch takes a third of its rate, so the writer sends nothing while a resume reads.
#[derive(Default)]
struct Gate {
    /// Resumes reading from the pool right now.
    reading: Mutex<usize>,
    clear: Condvar,
}

/// A resume in flight.
struct Reading<'a>(&'a Gate);

impl Gate {
    /// Marks a resume as reading from the pool until the mark is dropped.
    fn read(&self) -> Reading<'_> {
        *self.reading.lock() += 1;
        Reading(self)
    }

    /// Waits while a resume reads from the pool.
    fn stand_aside(&self) {
        let mut reading = self.reading.lock();
        while *reading > 0 {
            self.clear.wait(&mut reading);
        }
    }
}

impl Drop for Reading<'_> {
    fn drop(&mut self) {
        let mut reading = self.0.reading.lock();
        *reading -= 1;
        if *reading == 0 {
            self.0.clear.notify_all();
        }
    }
}

/// What a resume is weighed with: the engine's prompt rate and the link's, as measured.
#[derive(Default)]
struct Rates {
    /// Positions a second the engine forwards a prompt at, as `f64` bits; zero: not measured.
    forward: AtomicU64,
    /// The rate the last tail read from the pool was recorded at, as `f64` bits; zero: none
    /// read, or none that said. It stands for the engine's rate in a process that has
    /// measured none: one that resumes its prompts forwards too few positions to measure, and
    /// would otherwise weigh nothing and say nothing in the tails it records.
    stamped: AtomicU64,
    /// Bytes a second a resume fetches at, as `f64` bits; zero: not measured.
    link: AtomicU64,
    /// The bytes of the last tail this process handed over or fetched (its partial rows and
    /// its point); zero: none yet. What a tail not yet made is expected to weigh.
    tail: AtomicU64,
}

impl Rates {
    fn known(cell: &AtomicU64) -> Option<f64> {
        Some(f64::from_bits(cell.load(Ordering::Relaxed))).filter(|rate| *rate > 0.0)
    }

    /// The engine's prompt rate: its own when it measured one, else the rate the last tail it
    /// read was recorded at.
    fn forward(&self) -> Option<f64> {
        Self::known(&self.forward).or_else(|| Self::known(&self.stamped))
    }

    fn link(&self) -> Option<f64> {
        Self::known(&self.link)
    }

    /// The engine's rate leans to its fastest prompts: a prompt that waited on another
    /// lane's ticks says less of the engine than one that did not.
    fn note_forward(&self, rate: f64) {
        let kept = Self::known(&self.forward).map_or(rate, |old| rate.max(old * 0.95));
        self.forward.store(kept.to_bits(), Ordering::Relaxed);
    }

    /// The rate a tail read from the pool was recorded at.
    fn note_stamped(&self, rate: f64) {
        if rate.is_finite() && rate > 0.0 {
            self.stamped.store(rate.to_bits(), Ordering::Relaxed);
        }
    }

    fn note_link(&self, rate: f64) {
        let kept = self.link().map_or(rate, |old| (old + rate) / 2.0);
        self.link.store(kept.to_bits(), Ordering::Relaxed);
    }

    /// Whether fetching `bytes` is estimated to take less time than forwarding `positions`.
    /// True while either rate is not measured: the first state says what the link gives.
    fn pays(&self, bytes: usize, positions: usize) -> bool {
        match (self.forward(), self.link()) {
            (Some(forward), Some(link)) => bytes as f64 / link < positions as f64 / forward,
            _ => true,
        }
    }
}

/// What the tails of a prompt came to ([PoolStateStore::tails]).
#[derive(Default)]
struct Tails {
    /// The state taken, the highest that could be.
    state: Option<StateImage>,
    /// The highest position the pool holds a state of the prompt at, taken or left where it is.
    highest: Option<usize>,
    /// A state was left where it is: forwarding was estimated the faster.
    slower: bool,
}

/// Why a position the pool has a tail for was not taken.
enum Untaken {
    /// The state ends on another id than the prompt has there, which the tail's name leaves
    /// out: it is another sequence's.
    Other,
    /// A page or a part is gone, or does not match.
    Missing,
    /// Fetching the state was estimated to take longer than forwarding its positions.
    Slower,
}

/// The two sections of one model and arm, and how to reach them.
struct Bound {
    shape: StateShape,
    rows: ModelFingerprint,
    tails: ModelFingerprint,
    /// The connections a resume fetches pages over.
    row_clients: Vec<PoolClient>,
    /// The writer's own connection to the rows, so a resume never waits behind a recording.
    row_writer: PoolClient,
    tail_client: PoolClient,
    tail_writer: PoolClient,
    /// What keeps the writer's connections quiet while a resume reads.
    gate: Gate,
}

/// The pool as a serving engine's [StateStore].
pub struct PoolStateStore {
    config: PoolStateConfig,
    bound: OnceLock<Arc<Bound>>,
    queue: Arc<Queue>,
    writer: Mutex<Option<JoinHandle<()>>>,
    telemetry: Arc<PoolStateTelemetry>,
    lost: Arc<AtomicBool>,
    /// The engine leaves no state at a fork ([StateStore::refuse_forks]).
    forks_refused: AtomicBool,
    rates: Rates,
}

impl std::fmt::Debug for PoolStateStore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PoolStateStore")
            .field("addr", &self.config.pool.addr)
            .field("uses", &self.config.uses)
            .finish_non_exhaustive()
    }
}

fn tier_of(tier: StateTier) -> PoolTier {
    match tier {
        StateTier::Durable => PoolTier::Disk,
        StateTier::Fast => PoolTier::Ram,
    }
}

/// The uid of part `part` of the tail at position `position`: the chained uid of the last whole
/// page before the state's last id, the ids from that page up to the last id, the position and
/// the part.
///
/// The last id is left out of the name and written in the tail ([TailHeader::last]). A chat
/// template may end a prompt on an id its next turn merges into another (`<think>` and `\n`,
/// then `<think>` and `\n\n`), so the next turn's ids part from a recorded state at that one id.
/// Named this way the state is still found, and [StateStore::spelling] says which id it holds.
fn tail_uid(
    tails: ModelFingerprint,
    uids: &[PageUid],
    ids: &[u32],
    position: usize,
    part: usize,
) -> PageUid {
    let before = position.saturating_sub(1);
    let whole = before / STATE_PAGE_TOKENS;
    let mut hasher = blake3::Hasher::new_derive_key(TAIL_UID_CONTEXT);
    hasher.update(&tails.0);
    hasher.update(&page_before(uids, before).0);
    for token in &ids[whole * STATE_PAGE_TOKENS..before] {
        hasher.update(&token.to_le_bytes());
    }
    hasher.update(&(position as u64).to_le_bytes());
    hasher.update(&(part as u64).to_le_bytes());
    let mut out = [0u8; POOL_ID_BYTES];
    out.copy_from_slice(&hasher.finalize().as_bytes()[..POOL_ID_BYTES]);
    PageUid(out)
}

/// The uid of the last whole page at or before `position`, from the prompt's page uids.
fn page_before(uids: &[PageUid], position: usize) -> PageUid {
    match position / STATE_PAGE_TOKENS {
        0 => PageUid::ROOT,
        pages => uids[pages - 1],
    }
}

/// A tail as the parts the pool stores: a header, the partial rows, the recurrent state, and
/// zeroes to the end of the last part. `last` is the id at the state's last position.
fn encode_tail(position: usize, last: u32, partial: &[u8], point: &[u8], rate: f64) -> Vec<u8> {
    let body = partial.len() + point.len();
    let parts = (TAIL_HEADER_BYTES + body).div_ceil(TAIL_PART_BYTES);
    let mut out = Vec::with_capacity(parts * TAIL_PART_BYTES);
    out.extend_from_slice(&TAIL_MAGIC);
    out.extend_from_slice(&(position as u64).to_le_bytes());
    out.extend_from_slice(&(partial.len() as u64).to_le_bytes());
    out.extend_from_slice(&(point.len() as u64).to_le_bytes());
    let mut hasher = blake3::Hasher::new();
    hasher.update(partial);
    hasher.update(point);
    out.extend_from_slice(&hasher.finalize().as_bytes()[..POOL_ID_BYTES]);
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&u64::from(last).to_le_bytes());
    out.extend_from_slice(partial);
    out.extend_from_slice(point);
    out.resize(parts * TAIL_PART_BYTES, 0);
    out
}

/// What a tail's first part says of the whole: its parts, and the lengths of its two pieces.
struct TailHeader {
    partial: usize,
    point: usize,
    digest: [u8; POOL_ID_BYTES],
    /// Positions a second the recording engine forwarded a prompt at; zero when not measured.
    rate: f64,
    /// The id at the state's last position, which the tail's name leaves out.
    last: u32,
}

impl TailHeader {
    fn decode(first: &[u8], position: usize) -> Option<Self> {
        let header = first.get(..TAIL_HEADER_BYTES)?;
        if header[..8] != TAIL_MAGIC {
            return None;
        }
        let word = |at: usize| -> usize {
            u64::from_le_bytes(header[at..at + 8].try_into().expect("eight bytes")) as usize
        };
        if word(8) != position {
            return None;
        }
        let mut digest = [0u8; POOL_ID_BYTES];
        digest.copy_from_slice(&header[32..32 + POOL_ID_BYTES]);
        let rate = f64::from_le_bytes(
            header[32 + POOL_ID_BYTES..40 + POOL_ID_BYTES]
                .try_into()
                .expect("eight bytes"),
        );
        let last = u32::try_from(word(40 + POOL_ID_BYTES)).ok()?;
        Some(Self {
            partial: word(16),
            point: word(24),
            digest,
            rate: if rate.is_finite() && rate > 0.0 {
                rate
            } else {
                0.0
            },
            last,
        })
    }

    fn parts(&self) -> usize {
        (TAIL_HEADER_BYTES + self.partial + self.point).div_ceil(TAIL_PART_BYTES)
    }
}

/// The two sections a model's states are kept in for one arm's shape: its rows and its tails.
#[must_use]
pub fn state_sections(
    model: ModelFingerprint,
    shape: &StateShape,
) -> (ModelFingerprint, ModelFingerprint) {
    let detail = format!("{}\n{}", shape.signature, shape.row_bytes);
    (
        model.derive("state rows", detail.as_bytes()),
        model.derive("state tails", detail.as_bytes()),
    )
}

impl PoolStateStore {
    /// A store on the pool `config` names. Nothing is sent until the engine binds its shape.
    #[must_use]
    pub fn new(config: PoolStateConfig) -> Self {
        let queue = Arc::new(Queue {
            state: Mutex::new(QueueState::default()),
            wake: Condvar::new(),
            idle: Condvar::new(),
            limit: config.queue_bytes,
        });
        Self {
            config,
            bound: OnceLock::new(),
            queue,
            writer: Mutex::new(None),
            telemetry: Arc::new(PoolStateTelemetry::default()),
            lost: Arc::new(AtomicBool::new(false)),
            forks_refused: AtomicBool::new(false),
            rates: Rates::default(),
        }
    }

    /// Whether an engine has bound the store to its sequences' shape: before that nothing is
    /// recorded, spilled or resumed.
    #[must_use]
    pub fn is_bound(&self) -> bool {
        self.bound.get().is_some()
    }

    /// The store's counters.
    #[must_use]
    pub fn telemetry(&self) -> &Arc<PoolStateTelemetry> {
        &self.telemetry
    }

    /// Waits until everything queued so far has been written or dropped.
    pub fn flush(&self) {
        let mut state = self.queue.state.lock();
        while !state.items.is_empty() || state.writing {
            self.queue.idle.wait(&mut state);
        }
    }

    fn push(&self, item: Item) -> bool {
        // Nothing drains the queue before the engine has bound its shape.
        let Some(bound) = self.bound.get() else {
            self.telemetry.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let pages = match &item {
            Item::Pages { pages, .. } => (pages.len() / bound.shape.page_bytes()) as u64,
            Item::Tail { .. } => 0,
        };
        let bytes = item.bytes();
        let mut state = self.queue.state.lock();
        // One item larger than the whole queue is taken while the queue is empty: a tail of a
        // long partial page must not be undeliverable.
        if state.stop || (state.bytes > 0 && state.bytes + bytes > self.queue.limit) {
            drop(state);
            self.telemetry.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        state.bytes += bytes;
        state.items.push_back(item);
        drop(state);
        self.telemetry
            .pages_queued
            .fetch_add(pages, Ordering::Relaxed);
        self.queue.wake.notify_one();
        true
    }
}

/// The writer thread's view of the sequence it wrote last: its ids and their page uids, so a
/// sequence written a batch at a time is hashed once.
struct Chained {
    tokens: Arc<[u32]>,
    uids: Vec<PageUid>,
}

fn chained<'a>(
    cache: &'a mut Option<Chained>,
    bound: &Bound,
    tokens: &Arc<[u32]>,
) -> &'a [PageUid] {
    let stale = cache
        .as_ref()
        .is_none_or(|held| !Arc::ptr_eq(&held.tokens, tokens));
    if stale {
        *cache = Some(Chained {
            tokens: Arc::clone(tokens),
            uids: chain_uids(bound.rows, tokens),
        });
    }
    &cache.as_ref().expect("just filled").uids
}

/// Writes the pages the pool does not hold yet. False when any page is not in the pool after.
fn write_pages(
    bound: &Bound,
    telemetry: &PoolStateTelemetry,
    uids: &[PageUid],
    pages: &[u8],
    tier: StateTier,
) -> bool {
    let page_bytes = bound.shape.page_bytes();
    let client = &bound.row_writer;
    let Ok(held) = client.probe(uids) else {
        return false;
    };
    let missing: Vec<(PageUid, &[u8])> = uids
        .iter()
        .zip(pages.chunks_exact(page_bytes))
        .zip(&held)
        .filter(|(_, held)| !**held)
        .map(|((uid, page), _)| (*uid, page))
        .collect();
    let already = (uids.len() - missing.len()) as u64;
    telemetry
        .pages_already_held
        .fetch_add(already, Ordering::Relaxed);
    if missing.is_empty() {
        return true;
    }
    let mut whole = true;
    for step in missing.chunks((WRITE_STEP_BYTES / page_bytes).max(1)) {
        bound.gate.stand_aside();
        let Ok(statuses) = client.put_to(tier_of(tier), step) else {
            return false;
        };
        for status in statuses {
            match status {
                PutStatus::Stored => {
                    telemetry.pages_stored.fetch_add(1, Ordering::Relaxed);
                }
                PutStatus::Exists => {
                    telemetry.pages_already_held.fetch_add(1, Ordering::Relaxed);
                }
                _ => whole = false,
            }
        }
    }
    whole
}

/// Writes a tail, once every page under its position is in the pool.
fn write_tail(
    bound: &Bound,
    uids: &[PageUid],
    tokens: &[u32],
    partial: &[u8],
    point: &[u8],
    tier: StateTier,
    rate: f64,
) -> Result<bool, ()> {
    let position = tokens.len();
    let whole = position / STATE_PAGE_TOKENS;
    for batch in uids[..whole].chunks(MAX_PROBE_UIDS) {
        let held = bound.row_writer.probe(batch).map_err(|_| ())?;
        if held.iter().any(|held| !held) {
            return Ok(false);
        }
    }
    let Some(&last) = tokens.last() else {
        return Ok(false);
    };
    // A tail's first part is written last, so the pool holding it holds the tail: a position
    // recorded before (by this process or another) is not sent again. (Nor is one that parts
    // from a recorded one at its last id alone: the name leaves that id out, the pool keeps
    // the first, and the second costs its own hits.)
    let first = tail_uid(bound.tails, uids, tokens, position, 0);
    if bound.tail_writer.probe(&[first]).map_err(|_| ())? == [true] {
        return Ok(true);
    }
    let encoded = encode_tail(position, last, partial, point, rate);
    let parts: Vec<(PageUid, &[u8])> = encoded
        .as_chunks::<TAIL_PART_BYTES>()
        .0
        .iter()
        .enumerate()
        .map(|(part, bytes)| {
            (
                tail_uid(bound.tails, uids, tokens, position, part),
                bytes.as_slice(),
            )
        })
        .collect();
    // The first part is what a resume looks for, so it goes last: a tail whose later parts
    // did not arrive is never found.
    let (first, later) = parts.split_first().expect("a tail has a header");
    let stored = |statuses: Vec<PutStatus>| {
        statuses
            .iter()
            .all(|status| matches!(status, PutStatus::Stored | PutStatus::Exists))
    };
    let tier = tier_of(tier);
    for step in later.chunks(WRITE_STEP_BYTES / TAIL_PART_BYTES) {
        bound.gate.stand_aside();
        if !stored(bound.tail_writer.put_to(tier, step).map_err(|_| ())?) {
            return Err(());
        }
    }
    if !stored(bound.tail_writer.put_to(tier, &[*first]).map_err(|_| ())?) {
        return Err(());
    }
    Ok(true)
}

fn write_loop(bound: &Bound, queue: &Queue, telemetry: &PoolStateTelemetry, lost: &AtomicBool) {
    let mut cache: Option<Chained> = None;
    // What the writer sent since the queue was last empty, for one line when it is empty again.
    let mut busy: Option<(Instant, usize)> = None;
    loop {
        let item = {
            let mut state = queue.state.lock();
            state.writing = false;
            loop {
                if let Some(item) = state.items.pop_front() {
                    state.bytes -= item.bytes();
                    state.writing = true;
                    busy.get_or_insert_with(|| (Instant::now(), 0)).1 += item.bytes();
                    break item;
                }
                if let Some((since, bytes)) = busy.take() {
                    eprintln!(
                        "sparkflash pool: the write queue is empty: {:.1} MiB handled in {:.2} s \
                         ({} pages stored, {} already held, {} positions resumable, {} dropped \
                         so far)",
                        bytes as f64 / f64::from(1u32 << 20),
                        since.elapsed().as_secs_f64(),
                        telemetry.pages_stored.load(Ordering::Relaxed),
                        telemetry.pages_already_held.load(Ordering::Relaxed),
                        telemetry.tails_stored.load(Ordering::Relaxed),
                        telemetry.dropped.load(Ordering::Relaxed),
                    );
                }
                queue.idle.notify_all();
                if state.stop {
                    return;
                }
                queue.wake.wait(&mut state);
            }
        };
        match item {
            Item::Pages {
                tokens,
                first_page,
                pages,
                tier,
            } => {
                let count = pages.len() / bound.shape.page_bytes();
                let uids = chained(&mut cache, bound, &tokens);
                let ok = uids
                    .get(first_page..first_page + count)
                    .is_some_and(|uids| write_pages(bound, telemetry, uids, &pages, tier));
                if !ok {
                    telemetry.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
            Item::Tail {
                tokens,
                partial,
                point,
                tier,
                rate,
            } => {
                let uids = chained(&mut cache, bound, &tokens);
                match write_tail(bound, uids, &tokens, &partial, &point, tier, rate) {
                    Ok(true) => {
                        telemetry.tails_stored.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(false) => {
                        // A page the engine believes it recorded is not in the pool: evicted,
                        // or dropped on its way. The engine is told, and records it again.
                        telemetry.tails_withheld.fetch_add(1, Ordering::Relaxed);
                        lost.store(true, Ordering::Relaxed);
                    }
                    Err(()) => {
                        telemetry.dropped.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }
}

impl Bound {
    /// The state at `position` of `prompt`, whose page uids are `uids`, when the pool holds
    /// its tail and every page under it. With `weigh` (the positions the engine holds
    /// itself), a state that would take longer to fetch than its positions take to forward, by
    /// the `rates` measured so far, is left where it is.
    fn fetch(
        &self,
        prompt: &[u32],
        uids: &[PageUid],
        position: usize,
        rates: &Rates,
        weigh: Option<usize>,
    ) -> Result<StateImage, Untaken> {
        let asked = Instant::now();
        let (header, first) = self.own_start(prompt, uids, position)?;
        let first = (first, asked.elapsed().as_secs_f64());
        self.fetch_weighed(prompt, uids, (position, header), first, rates, weigh)
            .unwrap_or(Err(Untaken::Missing))
    }

    /// The first part of the tail at `position` that `uid` names, and its header.
    fn tail_start(&self, uid: PageUid, position: usize) -> Option<(TailHeader, Vec<u8>)> {
        let first = self.tail_client.get(&[uid]).ok()?.pop()??;
        Some((TailHeader::decode(&first, position)?, first))
    }

    /// [Self::tail_start] of `prompt`'s own state at `position`. The name covers every id but
    /// the last: a state that ends on another id is another sequence's ([StateStore::spelling]
    /// is how a caller learns of it).
    fn own_start(
        &self,
        prompt: &[u32],
        uids: &[PageUid],
        position: usize,
    ) -> Result<(TailHeader, Vec<u8>), Untaken> {
        let (header, first) = self
            .tail_start(tail_uid(self.tails, uids, prompt, position, 0), position)
            .ok_or(Untaken::Missing)?;
        let last = position.checked_sub(1).and_then(|at| prompt.get(at));
        if last == Some(&header.last) {
            Ok((header, first))
        } else {
            Err(Untaken::Other)
        }
    }

    /// The rest of [Self::fetch] once the tail's first part is here (its header, its bytes and
    /// the seconds they took), with `None` for anything missing.
    fn fetch_weighed(
        &self,
        prompt: &[u32],
        uids: &[PageUid],
        (position, header): (usize, TailHeader),
        (first, first_seconds): (Vec<u8>, f64),
        rates: &Rates,
        weigh: Option<usize>,
    ) -> Option<Result<StateImage, Untaken>> {
        let whole = position / STATE_PAGE_TOKENS;
        let rest = position - whole * STATE_PAGE_TOKENS;
        let part = |index: usize| tail_uid(self.tails, uids, prompt, position, index);
        if header.partial != rest * self.shape.row_bytes {
            return None;
        }
        // The engine's own rate when it has measured one, else the rate this state was recorded
        // at, which is kept for the next state too, and for the tails this process records.
        rates.note_stamped(header.rate);
        if let Some(above) = weigh {
            // The link's own rate when a resume has measured it, else this first part's.
            let forward = rates.forward();
            let link = rates
                .link()
                .or((first_seconds > 0.0).then(|| first.len() as f64 / first_seconds));
            let left =
                (whole * self.shape.page_bytes() + (header.parts() - 1) * TAIL_PART_BYTES) as f64;
            if let (Some(forward), Some(link)) = (forward, link) {
                let (fetch, walk) = (left / link, (position - above) as f64 / forward);
                if fetch >= walk {
                    eprintln!(
                        "sparkflash pool: left a state of {position} positions in the pool: \
                         fetching {:.1} MiB at {:.1} MiB/s would take {fetch:.2} s, forwarding \
                         {} positions at {forward:.0} a second {walk:.2} s",
                        left / f64::from(1u32 << 20),
                        link / f64::from(1u32 << 20),
                        position - above,
                    );
                    return Some(Err(Untaken::Slower));
                }
            }
        }
        let mut tail = first;
        if header.parts() > 1 {
            let later: Vec<PageUid> = (1..header.parts()).map(part).collect();
            for bytes in self.tail_client.get(&later).ok()? {
                tail.extend_from_slice(&bytes?);
            }
        }
        let body =
            tail.get(TAIL_HEADER_BYTES..TAIL_HEADER_BYTES + header.partial + header.point)?;
        let (partial, point) = body.split_at(header.partial);
        let mut hasher = blake3::Hasher::new();
        hasher.update(partial);
        hasher.update(point);
        if hasher.finalize().as_bytes()[..POOL_ID_BYTES] != header.digest {
            return None;
        }

        let wanted = &uids[..whole];
        if self.held_run(wanted) != whole {
            return None;
        }
        let pages = self.fetch_pages(wanted)?;
        Some(Ok(StateImage {
            position,
            pages,
            partial: partial.to_vec(),
            point: point.to_vec(),
        }))
    }

    /// How many leading pages of `uids` the pool holds. A prompt's page uids are chained over
    /// its ids, so this is how far some sequence the pool has pages of shares the prompt.
    fn held_run(&self, uids: &[PageUid]) -> usize {
        let mut run = 0usize;
        for batch in uids.chunks(MAX_PROBE_UIDS) {
            let Ok(held) = self.row_clients[0].probe(batch) else {
                break;
            };
            let here = held.iter().take_while(|held| **held).count();
            run += here;
            if here < batch.len() {
                break;
            }
        }
        run
    }

    /// The pages `wanted` names, one after another, over every connection; `None` when one is
    /// missing.
    fn fetch_pages(&self, wanted: &[PageUid]) -> Option<Vec<u8>> {
        let whole = wanted.len();
        let page_bytes = self.shape.page_bytes();
        let mut pages = vec![0u8; whole * page_bytes];
        let share = whole.div_ceil(self.row_clients.len()).max(1);
        let fetched = std::thread::scope(|scope| {
            let workers: Vec<_> = wanted
                .chunks(share)
                .zip(pages.chunks_mut(share * page_bytes))
                .zip(&self.row_clients)
                .map(|((uids, out), client)| {
                    // Straight from the socket into the state's pages.
                    scope.spawn(move || {
                        let held = client.get_into(uids, out).ok()?;
                        held.iter().all(|held| *held).then_some(())
                    })
                })
                .collect();
            workers
                .into_iter()
                .all(|worker| worker.join().ok().flatten().is_some())
        });
        fetched.then_some(pages)
    }
}

impl PoolStateStore {
    /// The states the pool holds of `prompt` at positions `lowest..=limit`, highest first: the
    /// first that can be taken is, when the store resumes at all. `uids` are the page uids of
    /// the prompt below `limit`, and `above` the positions the engine holds itself. A tail that
    /// is another sequence's, or whose pages are gone, is no state of the prompt: a shorter one
    /// is looked for below it, and it does not count as the highest.
    fn tails(
        &self,
        bound: &Bound,
        prompt: &[u32],
        uids: &[PageUid],
        above: usize,
        lowest: usize,
        limit: usize,
    ) -> Tails {
        let mut found = Tails::default();
        // Every position from the highest down, a batch of uids at a time: the last prompt of
        // the conversation ended a turn or two back, so the first batch nearly always has it.
        let (mut tried, mut others) = (0usize, 0usize);
        let mut high = limit;
        while high >= lowest {
            let low = high.saturating_sub(MAX_PROBE_UIDS - 1).max(lowest);
            let positions: Vec<usize> = (low..=high).rev().collect();
            let firsts: Vec<PageUid> = positions
                .iter()
                .map(|&position| tail_uid(bound.tails, uids, prompt, position, 0))
                .collect();
            let Ok(held) = bound.tail_client.probe(&firsts) else {
                break;
            };
            for (position, _) in positions.iter().zip(held).filter(|(_, held)| *held) {
                let weigh = (!self.config.always).then_some(above);
                let fetching = Instant::now();
                // Only where the highest state is may be asked: then no more is fetched of it.
                let fetched = if self.config.uses.resume {
                    bound
                        .fetch(prompt, uids, *position, &self.rates, weigh)
                        .map(Some)
                } else {
                    bound.own_start(prompt, uids, *position).map(|_| None)
                };
                match fetched {
                    Ok(None) => {
                        found.highest = Some(*position);
                        return found;
                    }
                    Ok(Some(image)) => {
                        let bytes = image.pages.len() + image.partial.len() + image.point.len();
                        let seconds = fetching.elapsed().as_secs_f64();
                        if seconds > 0.0 {
                            self.rates.note_link(bytes as f64 / seconds);
                        }
                        let tail = (image.partial.len() + image.point.len()) as u64;
                        self.rates.tail.store(tail, Ordering::Relaxed);
                        found.highest = Some(*position);
                        found.state = Some(image);
                        return found;
                    }
                    Err(Untaken::Slower) => {
                        found.highest = Some(*position);
                        found.slower = true;
                        return found;
                    }
                    Err(Untaken::Missing) => tried += 1,
                    Err(Untaken::Other) => others += 1,
                }
                if tried == RESUME_TRIES || others == OTHER_TAILS {
                    return found;
                }
            }
            if low == lowest {
                break;
            }
            high = low - 1;
        }
        found
    }
}

impl StateStore for PoolStateStore {
    fn bind(&self, shape: &StateShape) -> Result<(), String> {
        if let Some(bound) = self.bound.get() {
            return if bound.shape == *shape {
                Ok(())
            } else {
                Err(format!(
                    "the pool is bound to {:?} and was handed {:?}",
                    bound.shape.signature, shape.signature
                ))
            };
        }
        let page_bytes = shape.page_bytes();
        if shape.row_bytes == 0 {
            return Err(format!(
                "{} keeps no rows a position, so there is nothing to page into the pool",
                shape.signature
            ));
        }
        if page_bytes + 2 * POOL_ID_BYTES + 1 > MAX_BODY_BYTES || u32::try_from(page_bytes).is_err()
        {
            return Err(format!(
                "{} takes {} bytes a position: a page of {STATE_PAGE_TOKENS} is {page_bytes} \
                 bytes, more than one frame to the pool carries ({MAX_BODY_BYTES})",
                shape.signature, shape.row_bytes
            ));
        }
        let (rows, tails) = state_sections(self.config.pool.fingerprint, shape);
        let client = |fingerprint: ModelFingerprint, page_bytes: usize| {
            let mut config = self.config.pool.clone();
            config.fingerprint = fingerprint;
            PoolClient::new(config, page_bytes)
        };
        let bound = Arc::new(Bound {
            shape: shape.clone(),
            rows,
            tails,
            row_clients: (0..self.config.connections.max(1))
                .map(|_| client(rows, page_bytes))
                .collect(),
            row_writer: client(rows, page_bytes),
            tail_client: client(tails, TAIL_PART_BYTES),
            tail_writer: client(tails, TAIL_PART_BYTES),
            gate: Gate::default(),
        });
        // A pool that is there and refuses this consumer (another geometry, a secret it did
        // not prove) is a configuration error, and is said now. A pool that is away is not: it
        // costs hits until it is back.
        for client in [&bound.row_writer, &bound.tail_writer] {
            if let Err(error @ crate::KvError::PoolRefused(_)) = client.check() {
                return Err(error.to_string());
            }
        }
        let writer = {
            let (bound, queue) = (Arc::clone(&bound), Arc::clone(&self.queue));
            let (telemetry, lost) = (Arc::clone(&self.telemetry), Arc::clone(&self.lost));
            std::thread::Builder::new()
                .name("sparkflash-pool-writer".to_owned())
                .spawn(move || write_loop(&bound, &queue, &telemetry, &lost))
                .map_err(|error| format!("the pool's writer thread could not start: {error}"))?
        };
        *self.writer.lock() = Some(writer);
        self.bound
            .set(bound)
            .map_err(|_| "the pool was bound twice at once".to_owned())
    }

    fn uses(&self) -> StateUses {
        let mut uses = self.config.uses;
        uses.fork &= !self.forks_refused.load(Ordering::Relaxed);
        uses
    }

    fn refuse_forks(&self, why: &str) -> Result<(), String> {
        if !self.uses().fork {
            return Ok(());
        }
        if self.config.fork_named {
            return Err(format!("{why}: name the pool's uses without fork"));
        }
        self.forks_refused.store(true, Ordering::Relaxed);
        eprintln!("sparkflash pool: used without fork: {why}");
        Ok(())
    }

    fn room(&self) -> usize {
        self.queue
            .limit
            .saturating_sub(self.queue.state.lock().bytes)
    }

    fn put_pages(
        &self,
        tokens: &Arc<[u32]>,
        first_page: usize,
        pages: Vec<u8>,
        tier: StateTier,
    ) -> bool {
        self.push(Item::Pages {
            tokens: Arc::clone(tokens),
            first_page,
            pages,
            tier,
        })
    }

    fn put_tail(
        &self,
        tokens: &Arc<[u32]>,
        partial: Vec<u8>,
        point: Vec<u8>,
        tier: StateTier,
    ) -> bool {
        self.rates
            .tail
            .store((partial.len() + point.len()) as u64, Ordering::Relaxed);
        self.push(Item::Tail {
            tokens: Arc::clone(tokens),
            partial,
            point,
            tier,
            rate: self.rates.forward().unwrap_or(0.0),
        })
    }

    fn note_forward_rate(&self, positions_per_second: f64) {
        if positions_per_second.is_finite() && positions_per_second > 0.0 {
            self.rates.note_forward(positions_per_second);
        }
    }

    fn lost(&self) -> bool {
        self.lost.swap(false, Ordering::Relaxed)
    }

    fn resume(&self, prompt: &[u32], above: usize) -> Resumed {
        let uses = self.uses();
        let (Some(bound), Some(limit)) = (self.bound.get(), prompt.len().checked_sub(1)) else {
            return Resumed::NOTHING;
        };
        // A resumed prompt still forwards its last id, whose row the first token is read from.
        let gain = self.config.min_gain.max(1);
        let floor = above.saturating_add(gain);
        if !(uses.resume || uses.fork) || limit < floor {
            return Resumed::NOTHING;
        }
        let started = Instant::now();
        // The recording in flight, if any, leaves the link to this until it returns.
        let _reading = bound.gate.read();
        let uids = chain_uids(bound.rows, &prompt[..limit]);
        let rows_alone = bound.shape.rows_alone;
        // Where the prompt parts from every sequence the pool has pages of.
        let shared = if rows_alone || uses.fork {
            bound.held_run(&uids) * STATE_PAGE_TOKENS
        } else {
            0
        };
        // An arm whose rows are its whole state has one at the shared pages' end, so only a
        // tail past it is the better.
        let lowest = if rows_alone {
            floor.max(shared + 1)
        } else {
            floor
        };
        let Tails {
            mut state,
            highest,
            slower,
        } = self.tails(bound, prompt, &uids, above, lowest, limit);
        if slower {
            // A shorter state of the same prompt costs as much a position, and one left at
            // the fork would cost more than this one did.
            self.telemetry.resume_skips.fetch_add(1, Ordering::Relaxed);
            if limit - above >= REPORT_LEFT {
                eprintln!(
                    "sparkflash pool: left a state at {} of {} positions ({above} held by the \
                     engine): forwarding was estimated the faster",
                    highest.unwrap_or(0),
                    prompt.len()
                );
            }
            return Resumed::NOTHING;
        }
        let page_bytes = bound.shape.page_bytes();
        let shared_bytes = shared / STATE_PAGE_TOKENS * page_bytes;
        let pays = |bytes: usize| self.config.always || self.rates.pays(bytes, shared - above);
        if state.is_none() && rows_alone && uses.resume && shared >= floor {
            if pays(shared_bytes) {
                let fetching = Instant::now();
                let whole = shared / STATE_PAGE_TOKENS;
                state = bound.fetch_pages(&uids[..whole]).map(|pages| StateImage {
                    position: shared,
                    pages,
                    partial: Vec::new(),
                    point: Vec::new(),
                });
                let seconds = fetching.elapsed().as_secs_f64();
                if state.is_some() && seconds > 0.0 {
                    self.rates.note_link(shared_bytes as f64 / seconds);
                }
            } else {
                self.telemetry.resume_skips.fetch_add(1, Ordering::Relaxed);
                return Resumed::NOTHING;
            }
        }
        // A fork is worth a state when it is well past every state the pool has of the prompt
        // and past what the engine holds, and when a state there would be worth fetching: its
        // pages, and a tail the size of the last one seen.
        let reached = state
            .as_ref()
            .map_or(0, |image| image.position)
            .max(highest.unwrap_or(0))
            .max(above);
        let tail = self.rates.tail.load(Ordering::Relaxed) as usize;
        let fork = (uses.fork
            && !rows_alone
            && shared >= reached.saturating_add(gain)
            && pays(shared_bytes + tail))
        .then_some(shared);
        match &state {
            Some(image) => {
                let bytes = image.pages.len() + image.partial.len() + image.point.len();
                self.telemetry.resumes.fetch_add(1, Ordering::Relaxed);
                self.telemetry
                    .resumed_tokens
                    .fetch_add(image.position as u64, Ordering::Relaxed);
                self.telemetry
                    .resumed_bytes
                    .fetch_add(bytes as u64, Ordering::Relaxed);
                eprintln!(
                    "sparkflash pool: resumed {} of {} positions from {} ({:.1} MiB in {:.2} s)",
                    image.position,
                    prompt.len(),
                    self.config.pool.addr,
                    bytes as f64 / f64::from(1u32 << 20),
                    started.elapsed().as_secs_f64()
                );
            }
            None if uses.resume => {
                self.telemetry.resume_misses.fetch_add(1, Ordering::Relaxed);
            }
            None => {}
        }
        if let Some(fork) = fork {
            self.telemetry.forks.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "sparkflash pool: {} holds the pages of {fork} of {} positions and no state \
                 past {reached}: the prompt leaves one by {fork} as it passes",
                self.config.pool.addr,
                prompt.len(),
            );
        } else if (uses.fork || rows_alone) && limit - reached >= REPORT_LEFT {
            // What a long prompt forwards, and how much of it the pool has pages of: pages
            // without a state say that prompts part there, and none that the text is new to
            // the pool or given up by it.
            eprintln!(
                "sparkflash pool: {} of {} positions to forward: the engine holds {above}, the \
                 pool a state at {} and pages to {shared}",
                limit - reached,
                prompt.len(),
                state.as_ref().map_or(0, |image| image.position),
            );
        }
        Resumed { state, fork }
    }

    fn spelling(&self, prompt: &[u32], above: usize) -> Option<Vec<u32>> {
        let bound = self.bound.get()?;
        let floor = above.saturating_add(self.config.min_gain.max(1));
        if !self.config.uses.resume || prompt.len() < floor {
            return None;
        }
        // A state's name covers the ids before its last, so every position up to the prompt's
        // length may hold one that ends on another id than the prompt's.
        let uids = chain_uids(bound.rows, &prompt[..prompt.len() - 1]);
        let mut tried = 0usize;
        let mut high = prompt.len();
        while high >= floor {
            let low = high.saturating_sub(MAX_PROBE_UIDS - 1).max(floor);
            let positions: Vec<usize> = (low..=high).rev().collect();
            let firsts: Vec<PageUid> = positions
                .iter()
                .map(|&position| tail_uid(bound.tails, &uids, prompt, position, 0))
                .collect();
            let held = bound.tail_client.probe(&firsts).ok()?;
            for ((position, first), _) in positions
                .iter()
                .zip(&firsts)
                .zip(held)
                .filter(|(_, held)| *held)
            {
                if let Some((header, _)) = bound.tail_start(*first, *position) {
                    // The longest state is the prompt's own spelling: nothing to say.
                    if header.last == prompt[position - 1] {
                        return None;
                    }
                    let mut ids = prompt[..position - 1].to_vec();
                    ids.push(header.last);
                    return Some(ids);
                }
                tried += 1;
                if tried == RESUME_TRIES {
                    return None;
                }
            }
            if low == floor {
                break;
            }
            high = low - 1;
        }
        None
    }

    fn describe(&self) -> String {
        let uses = self.config.uses;
        let names: Vec<&str> = [
            (uses.resume, "resume"),
            (uses.record, "record"),
            (uses.spill, "spill"),
            (uses.fork, "fork"),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect();
        format!(
            "kv pool at {} ({}; {}; a {} MiB write queue)",
            self.config.pool.addr,
            names.join(", "),
            if self.config.pool.secret.is_some() {
                "secret proven at the hello"
            } else {
                "no secret"
            },
            self.config.queue_bytes >> 20
        )
    }
}

impl Drop for PoolStateStore {
    fn drop(&mut self) {
        // What is queued is written before the thread leaves.
        self.queue.state.lock().stop = true;
        self.queue.wake.notify_all();
        if let Some(writer) = self.writer.lock().take() {
            let _ = writer.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_writer_stands_aside_until_no_resume_reads() {
        let gate = Arc::new(Gate::default());
        let passed = Arc::new(AtomicBool::new(false));
        let (first, second) = (gate.read(), gate.read());
        let writer = {
            let (gate, passed) = (Arc::clone(&gate), Arc::clone(&passed));
            std::thread::spawn(move || {
                gate.stand_aside();
                passed.store(true, Ordering::SeqCst);
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!passed.load(Ordering::SeqCst), "sent beside two resumes");
        drop(first);
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!passed.load(Ordering::SeqCst), "sent beside a resume");
        drop(second);
        writer.join().expect("the writer");
        assert!(passed.load(Ordering::SeqCst));
        // With nothing reading there is nothing to wait for.
        gate.stand_aside();
    }

    #[test]
    fn a_tail_round_trips_through_its_parts() {
        let partial = vec![7u8; 1000];
        let point: Vec<u8> = (0..(TAIL_PART_BYTES + 300))
            .map(|i| (i % 251) as u8)
            .collect();
        let encoded = encode_tail(1234, 77, &partial, &point, 2500.0);
        assert_eq!(encoded.len() % TAIL_PART_BYTES, 0);
        let header = TailHeader::decode(&encoded[..TAIL_PART_BYTES], 1234).expect("header");
        assert_eq!((header.partial, header.point), (1000, point.len()));
        assert_eq!(header.rate.to_bits(), 2500.0f64.to_bits());
        assert_eq!(header.last, 77);
        assert_eq!(header.parts(), encoded.len() / TAIL_PART_BYTES);
        assert!(TailHeader::decode(&encoded[..TAIL_PART_BYTES], 1235).is_none());
        let body = &encoded[TAIL_HEADER_BYTES..TAIL_HEADER_BYTES + 1000 + point.len()];
        assert_eq!(&body[..1000], partial.as_slice());
        assert_eq!(&body[1000..], point.as_slice());
    }

    #[test]
    fn a_tail_is_named_by_the_ids_before_its_last_its_position_and_its_part() {
        let tails = ModelFingerprint::of("toy", b"{}", b"").derive("state tails", b"x");
        let base = tail_uid(tails, &[], &[1, 2, 3], 3, 0);
        assert_ne!(base, tail_uid(tails, &[], &[1, 4, 3], 3, 0));
        assert_ne!(base, tail_uid(tails, &[], &[1, 2, 3], 3, 1));
        assert_ne!(base, tail_uid(tails, &[], &[1, 2, 3, 4], 4, 0));
        // The last id is the tail's to say, so a prompt that parts there still finds it.
        assert_eq!(base, tail_uid(tails, &[], &[1, 2, 9], 3, 0));
        let other = ModelFingerprint::of("toy", b"{}", b"").derive("state tails", b"y");
        assert_ne!(base, tail_uid(other, &[], &[1, 2, 3], 3, 0));

        // A state that ends a page is named by the page before and that page's other ids.
        let ids: Vec<u32> = (0..2 * STATE_PAGE_TOKENS as u32).collect();
        let uids = chain_uids(tails, &ids);
        let ends = tail_uid(tails, &uids, &ids, 2 * STATE_PAGE_TOKENS, 0);
        let mut parted = ids.clone();
        *parted.last_mut().expect("ids") = 9_999;
        assert_eq!(
            ends,
            tail_uid(tails, &uids[..1], &parted, 2 * STATE_PAGE_TOKENS, 0)
        );
        parted[STATE_PAGE_TOKENS - 1] = 9_999;
        let moved = chain_uids(tails, &parted);
        assert_ne!(
            ends,
            tail_uid(tails, &moved, &parted, 2 * STATE_PAGE_TOKENS, 0)
        );
    }
}
