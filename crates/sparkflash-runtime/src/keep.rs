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

//! An engine's sequence states in a state store ([sparkflash_model::state]): what the engine
//! records when a request ends, spills when a lane is given to another conversation, and takes
//! up when a prompt goes on from a state it no longer holds; and what it leaves at a fork,
//! where a prompt parts from the sequences the store has pages of. Every engine keeps its
//! states through this one [Keep]: the tick engine's lanes and the base scheduler's alike read
//! as a [KeptSource].
//!
//! A sequence's state is handed out at its rewind point, the end of its last prompt: the rows
//! below it are positional and never rewritten, and the arm kept the recurrent state there.
//! The rows go a page of [STATE_PAGE_TOKENS] positions at a time, and the tail (the rows past
//! the last whole page, and the recurrent state) goes last, so the store holds a position
//! whole or not at all.
//!
//! Nothing here waits on the store. A recording is taken a few pages a turn of the engine's
//! loop ([Keep::pump]), as many as the store has room for; a spill is taken at once, and
//! dropped when the store has no room for all of it. The copies out of the lane are the
//! engine thread's, so a turn's budget is small while requests decode and large while the
//! engine has nothing else to do.

use std::sync::Arc;

use sparkflash_model::backend::BackendError;
#[cfg(doc)]
use sparkflash_model::state::{Resumed, state_ids};
use sparkflash_model::state::{
    STATE_PAGE_TOKENS, StateImage, StateShape, StateStore, StateTier, StateUses,
};

use crate::runtime::{Runtime, RuntimeSlot};
use crate::walk::Walk;

/// Bytes of pages one turn of the engine's loop copies out while a request waits on a tick.
pub const BUSY_BUDGET: usize = 4 << 20;
/// Bytes of pages one turn copies out while the engine has nothing else to do.
pub const IDLE_BUDGET: usize = 64 << 20;

/// One lane as [Keep] reads it: the names of its positions and the state it hands out at its
/// rewind point. The rows below the point are positional and stay as they are while the lane
/// goes on past it, so [Keep] may copy them a few pages a turn.
pub trait KeptSource {
    /// What the store names the lane's first `at` positions by: the ids whose state the lane
    /// holds, an image's by its content ([state_ids]).
    fn named(&self, at: usize) -> Arc<[u32]>;

    /// The position the lane's state can be handed out at: its rewind point, while the lane
    /// can still reach it.
    fn state_point(&self) -> Option<usize>;

    /// The position the lane's prompt stands at with its rewind point kept there, its prompt
    /// still in parts (a fork the store named).
    fn waypoint(&self) -> Option<usize>;

    /// The recurrent state the lane keeps for its rewind point `at`.
    ///
    /// # Errors
    /// A point the lane does not hold, or a device failure.
    fn export_point(&mut self, at: usize) -> Result<Vec<u8>, BackendError>;

    /// Positions `[first, first + count)` of the lane's rows, into `out`.
    ///
    /// # Errors
    /// Positions the lane does not hold, or a device failure.
    fn export_rows(
        &mut self,
        first: usize,
        count: usize,
        out: &mut [u8],
    ) -> Result<(), BackendError>;
}

/// A tick engine's lane: its runtime and its slot.
pub(crate) struct SlotSource<'a, W: Walk> {
    pub(crate) runtime: &'a Runtime<W>,
    pub(crate) slot: &'a mut RuntimeSlot<W>,
}

impl<W: Walk> KeptSource for SlotSource<'_, W> {
    fn named(&self, at: usize) -> Arc<[u32]> {
        self.slot.named(at)
    }

    fn state_point(&self) -> Option<usize> {
        self.runtime.state_point(self.slot)
    }

    fn waypoint(&self) -> Option<usize> {
        self.runtime.waypoint(self.slot)
    }

    fn export_point(&mut self, at: usize) -> Result<Vec<u8>, BackendError> {
        self.runtime.export_point_slot(self.slot, at)
    }

    fn export_rows(
        &mut self,
        first: usize,
        count: usize,
        out: &mut [u8],
    ) -> Result<(), BackendError> {
        self.runtime.export_rows_slot(self.slot, first, count, out)
    }
}

/// A recording or a spill in progress: the pages still to hand over, then the tail.
struct Job {
    /// The names of the positions below the one the state is handed out at
    /// ([KeptSource::named]).
    tokens: Arc<[u32]>,
    next_page: usize,
    tier: StateTier,
    /// The rows past the last whole page and the recurrent state, taken when the job began:
    /// the lane may forward past them before its pages are all out.
    partial: Vec<u8>,
    point: Vec<u8>,
}

impl Job {
    fn pages(&self) -> usize {
        self.tokens.len() / STATE_PAGE_TOKENS
    }
}

/// What the engine knows of one lane's state in the store.
#[derive(Default)]
struct KeptLane {
    /// The names whose leading whole pages this lane has handed the store, and how many of
    /// them: a later state that begins with the same ones hands over only what follows.
    sent: Option<(Arc<[u32]>, usize)>,
    /// The position whose tail was handed over last, for `sent`'s ids.
    whole: Option<usize>,
    job: Option<Job>,
}

/// What the engine has kept in its state store, for its log line.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct KeepCounts {
    /// States whose every page and tail were handed to the store at a request's end.
    pub recorded: u64,
    /// States handed over when their lane was given to another conversation.
    pub spilled: u64,
    /// States given up: the store had no room, the lane moved on first, or a copy failed.
    pub dropped: u64,
    /// Prompts that took a state up from the store.
    pub resumed: u64,
    /// States the store answered that the lane could not take.
    pub refused: u64,
    /// States handed over at a fork, as a prompt passed it.
    pub forked: u64,
}

/// One engine's use of a state store.
pub struct Keep {
    store: Arc<dyn StateStore>,
    uses: StateUses,
    shape: StateShape,
    lanes: Vec<KeptLane>,
    counts: KeepCounts,
}

/// How many leading whole pages two id sequences share.
fn shared_pages(held: &[u32], pages: usize, tokens: &[u32]) -> usize {
    held.as_chunks::<STATE_PAGE_TOKENS>()
        .0
        .iter()
        .zip(tokens.as_chunks::<STATE_PAGE_TOKENS>().0)
        .take(pages)
        .take_while(|(held, tokens)| held == tokens)
        .count()
}

impl Keep {
    /// Binds `store` to `shape` for an engine of `lanes` lanes.
    ///
    /// # Errors
    /// A store that refuses the shape.
    pub fn new(
        store: Arc<dyn StateStore>,
        shape: StateShape,
        lanes: usize,
    ) -> Result<Self, BackendError> {
        store
            .bind(&shape)
            .map_err(|why| BackendError::new("state", why))?;
        Ok(Self {
            uses: store.uses(),
            store,
            shape,
            lanes: (0..lanes).map(|_| KeptLane::default()).collect(),
            counts: KeepCounts::default(),
        })
    }

    /// The store this keeper writes through.
    pub fn store(&self) -> &Arc<dyn StateStore> {
        &self.store
    }

    /// What the keeper has stored, resumed and refused so far.
    pub fn counts(&self) -> KeepCounts {
        self.counts
    }

    /// Whether a prompt is stopped at a fork the store names, to leave a state there.
    pub fn forks(&self) -> bool {
        self.uses.fork
    }

    /// Counts a resume the store allowed (`taken`) or refused, for the run's ledger.
    pub fn resumed(&mut self, taken: bool) {
        if taken {
            self.counts.resumed += 1;
        } else {
            self.counts.refused += 1;
        }
    }

    /// Whether a job waits for [Self::pump], and whether the store has room for its next page.
    pub fn pending(&self) -> Option<bool> {
        self.lanes
            .iter()
            .any(|lane| lane.job.is_some())
            .then(|| self.store.room() >= self.shape.page_bytes())
    }

    /// Begins handing out what `source` holds at its rewind point, unless the store already has
    /// that position from this lane. The tail is copied now; the pages follow in
    /// [Self::pump].
    fn begin(&mut self, lane: usize, source: &mut impl KeptSource, tier: StateTier) {
        let Some(at) = source.state_point() else {
            return;
        };
        // A state shorter than a page saves a prompt nothing worth a round trip.
        if at < STATE_PAGE_TOKENS {
            return;
        }
        if self.store.lost() {
            // A page this engine handed over is not in the store: nothing any lane sent is
            // taken for granted, and each records from its first page again.
            for kept in &mut self.lanes {
                kept.sent = None;
                kept.whole = None;
            }
        }
        let kept = &mut self.lanes[lane];
        let tokens = source.named(at);
        if let Some(job) = kept.job.take() {
            if job.tokens == tokens {
                kept.job = Some(job);
                return;
            }
            // The lane went on from a state whose pages were not all out: what was handed
            // over still counts, and the longer state takes over from there.
            kept.sent = Some((job.tokens, job.next_page));
            kept.whole = None;
        }
        let known = kept
            .sent
            .as_ref()
            .map_or(0, |(held, pages)| shared_pages(held, *pages, &tokens));
        if kept.whole == Some(at)
            && kept
                .sent
                .as_ref()
                .is_some_and(|(held, _)| held.len() >= at && held[..at] == tokens[..])
        {
            return;
        }
        match self.tail(source, at) {
            Ok((partial, point)) => {
                self.lanes[lane].job = Some(Job {
                    tokens,
                    next_page: known,
                    tier,
                    partial,
                    point,
                });
            }
            Err(error) => {
                self.counts.dropped += 1;
                eprintln!("sparkflash state: lane {lane} kept its state to itself: {error}");
            }
        }
    }

    /// The tail of `source`'s state at `at`: its rows past the last whole page, and its point.
    fn tail(
        &self,
        source: &mut impl KeptSource,
        at: usize,
    ) -> Result<(Vec<u8>, Vec<u8>), BackendError> {
        let whole = at / STATE_PAGE_TOKENS * STATE_PAGE_TOKENS;
        let mut partial = vec![0u8; (at - whole) * self.shape.row_bytes];
        let point = source.export_point(at)?;
        if at > whole {
            source.export_rows(whole, at - whole, &mut partial)?;
        }
        Ok((partial, point))
    }

    /// A request on `lane` ended: its state is recorded, a few pages a turn.
    pub fn parked(&mut self, lane: usize, source: &mut impl KeptSource) {
        if self.uses.record {
            self.begin(lane, source, StateTier::Durable);
        }
    }

    /// `source`'s prompt has reached `at`, the fork the store named ([Resumed::fork]) or a
    /// position before it, and stands there with its rewind point kept
    /// ([KeptSource::waypoint]): the rows past the last whole page and the recurrent state are
    /// handed over as that position's tail, and the prompt goes on. The pages are not sent.
    /// The store answered that it holds every one below the fork, and it withholds a tail
    /// whose pages have gone since ([StateStore::lost]).
    pub fn fork(&mut self, lane: usize, source: &mut impl KeptSource, at: usize) {
        if !self.uses.fork || at < STATE_PAGE_TOKENS || source.waypoint() != Some(at) {
            return;
        }
        let tokens = source.named(at);
        let kept = &self.lanes[lane];
        if kept.whole == Some(at)
            && kept
                .sent
                .as_ref()
                .is_some_and(|(held, _)| held.len() >= at && held[..at] == tokens[..])
        {
            // The state the prompt took up, or the lane's last: the store has it.
            return;
        }
        let began = std::time::Instant::now();
        let handed = self.tail(source, at).map(|(partial, point)| {
            let bytes = partial.len() + point.len();
            let handed = bytes <= self.store.room()
                && self
                    .store
                    .put_tail(&tokens, partial, point, StateTier::Durable);
            (handed, tokens, bytes)
        });
        match handed {
            Ok((true, tokens, bytes)) => {
                self.counts.forked += 1;
                // What the prompt itself pays for the fork, so it is said. The time takes in
                // the wait for the device to reach the fork, which the prompt has either way.
                eprintln!(
                    "sparkflash state: lane {lane} left its state at the fork at {at}: {:.1} MiB \
                     out in {:.2} s, the device's own work up to there counted",
                    bytes as f64 / f64::from(1u32 << 20),
                    began.elapsed().as_secs_f64(),
                );
                // A job in flight is an earlier state of the same lane, and what it has sent
                // is counted when it ends.
                let kept = &mut self.lanes[lane];
                if kept.job.is_none() {
                    kept.sent = Some((tokens, at / STATE_PAGE_TOKENS));
                    kept.whole = Some(at);
                }
            }
            Ok((false, ..)) => self.counts.dropped += 1,
            Err(error) => {
                self.counts.dropped += 1;
                eprintln!(
                    "sparkflash state: lane {lane} left no state at the fork at {at}: {error}"
                );
            }
        }
    }

    /// `lane` is about to lose every position past `keep` (zero when it is given up whole).
    /// A state that ends at or below `keep` is untouched and its job goes on; any other is
    /// spilled now, whole, or dropped when the store has no room for it.
    pub fn overwriting(&mut self, lane: usize, source: &mut impl KeptSource, keep: usize) {
        if self.lanes[lane]
            .job
            .as_ref()
            .is_some_and(|job| job.tokens.len() <= keep)
        {
            return;
        }
        if self.uses.spill {
            // A recording in flight is finished as it began; a lane with none (recording is
            // off, or its state was already whole in the store) is asked afresh.
            if self.lanes[lane].job.is_none() && source.state_point().is_some_and(|at| at > keep) {
                self.begin(lane, source, StateTier::Fast);
            }
            if let Some(job) = self.lanes[lane].job.as_ref() {
                let left = (job.pages() - job.next_page) * self.shape.page_bytes()
                    + job.partial.len()
                    + job.point.len();
                if left <= self.store.room() {
                    let spill = job.tier == StateTier::Fast;
                    while self.lanes[lane].job.is_some() {
                        if !self.advance(lane, source, usize::MAX) {
                            break;
                        }
                    }
                    if spill && self.lanes[lane].job.is_none() {
                        // `advance` counted a finished job as recorded.
                        self.counts.recorded -= 1;
                        self.counts.spilled += 1;
                    }
                    return;
                }
            }
        }
        if self.lanes[lane].job.take().is_some() {
            self.counts.dropped += 1;
        }
    }

    /// `lane`'s state is gone with nothing to hand out (a failed prompt).
    pub fn lost_lane(&mut self, lane: usize) {
        if self.lanes[lane].job.take().is_some() {
            self.counts.dropped += 1;
        }
    }

    /// `lane` took `tokens`' state up from the store, which therefore holds all of it.
    pub fn took(&mut self, lane: usize, tokens: &[u32]) {
        let kept = &mut self.lanes[lane];
        kept.job = None;
        kept.sent = Some((Arc::from(tokens), tokens.len() / STATE_PAGE_TOKENS));
        kept.whole = Some(tokens.len());
    }

    /// Hands the store up to `budget` bytes of `lane`'s job, and its tail once the pages are
    /// out. False when the job is over (done, or dropped) or cannot move.
    fn advance(&mut self, lane: usize, source: &mut impl KeptSource, budget: usize) -> bool {
        let page_bytes = self.shape.page_bytes();
        let Some(job) = self.lanes[lane].job.as_mut() else {
            return false;
        };
        let left = job.pages() - job.next_page;
        if left > 0 {
            let count = left
                .min((budget / page_bytes).max(1))
                .min(self.store.room() / page_bytes);
            if count == 0 {
                return false;
            }
            let mut pages = vec![0u8; count * page_bytes];
            let copied =
                pages
                    .chunks_exact_mut(page_bytes)
                    .enumerate()
                    .try_for_each(|(index, page)| {
                        source.export_rows(
                            (job.next_page + index) * STATE_PAGE_TOKENS,
                            STATE_PAGE_TOKENS,
                            page,
                        )
                    });
            let handed = copied.is_ok()
                && self
                    .store
                    .put_pages(&job.tokens, job.next_page, pages, job.tier);
            if !handed {
                if let Err(error) = copied {
                    eprintln!("sparkflash state: lane {lane} could not copy its rows out: {error}");
                }
                self.lanes[lane].job = None;
                self.counts.dropped += 1;
                return false;
            }
            job.next_page += count;
            return true;
        }
        let job = self.lanes[lane].job.take().expect("checked above");
        let at = job.tokens.len();
        let pages = job.pages();
        if self
            .store
            .put_tail(&job.tokens, job.partial, job.point, job.tier)
        {
            self.lanes[lane].sent = Some((job.tokens, pages));
            self.lanes[lane].whole = Some(at);
            self.counts.recorded += 1;
        } else {
            self.lanes[lane].sent = Some((job.tokens, pages));
            self.counts.dropped += 1;
        }
        false
    }

    /// The lane whose job the next turn moves, when one waits ([Self::pump]).
    #[must_use]
    pub fn pumped(&self) -> Option<usize> {
        self.lanes.iter().position(|lane| lane.job.is_some())
    }

    /// One turn of the engine's loop: up to `budget` bytes of [Self::pumped]'s job, read from
    /// `source`, that lane (none when the lane holds nothing any more).
    pub fn pump(&mut self, lane: usize, source: Option<&mut impl KeptSource>, budget: usize) {
        if self.lanes.get(lane).is_none_or(|kept| kept.job.is_none()) {
            return;
        }
        match source {
            Some(source) => {
                self.advance(lane, source, budget);
            }
            None => self.lost_lane(lane),
        }
    }
}

/// Whether `image` is the state of a beginning of `prompt` that leaves a row to head and is
/// ahead of the `held` positions the lane would resume from by itself.
pub fn worth_taking(image: &StateImage, prompt_rows: usize, held: usize) -> bool {
    image.position > held && image.position < prompt_rows
}
