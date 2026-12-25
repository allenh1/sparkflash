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

//! DeepSeek's tick, and the decisions it makes, moved here.
//!
//! [crate::share] already took the row share; this module takes the rest of the scheduler's
//! *decisions* out of SparkFlash-DeepSeek-V4.1-Flash's `tp4_forward`:
//!
//! * the queue and lane order ([pick_lane], [reusable_shared], [common_prefix]) and where a
//!   prompt resumes on its lane ([LaneResume]);
//! * the prompt order ([prefill_order]) and the decode share ([DecodeShare],
//!   [hold_prefill]);
//! * the chunk boundaries ([bulk_rows], [tick_rows], [bulk_budget], [bulk_from],
//!   [whole_chunk_fits]) and the decoder-layer skip ([runs_decoder], [skip_end_after],
//!   [decoder_resume]);
//! * the step's shape ([decode_plan]) and the band model it shares rows over ([StepModel],
//!   [band], [batch_step_ms]);
//! * the tick trace ([TickTrace], [InjectedClock], [replay]) that pins all of the above.
//!
//! The scheduler itself - `Batch::place`, `Batch::prefill`, `Batch::decode`,
//! `Batch::spec_step` and `Batch::plain_step` - still lives in the forward crate, because it
//! drives the device (`DeviceLayer`, `RowsState`, `DraftState`, Engram and the head). What is
//! here is every branch that can be decided without the device, unchanged: the callers pass the
//! values they used to read from their own fields, so the decisions and their order are the same.
//!
//! [replay] is the gate: a fixed workload, an injected clock and a committed trace. The
//! scheduler's time-based decisions are compared as decisions, never as wall time.

// The trace and scheduler bookkeeping types below are internal to the runtime; their fields are
// described by the module and are not part of a public API contract.
#![allow(missing_docs)]

use std::sync::Arc;

use sparkflash_model::vision::{ImageSpan, VisionImage};

/// Steps of the decoding members between two parts of a prompt (`--prefill-decode-interval 2`,
/// spec 5.6.2). DeepSeek's scheduler reads it from here.
pub const PREFILL_DECODE_INTERVAL: usize = 2;

/// A prompt of at most this many tokens runs whole as it arrives, between two parts of a longer
/// one (`DSV41_PREFILL_BYPASS = 256`, spec 5.6.2). DeepSeek's scheduler reads it from here.
pub const PREFILL_BYPASS_MAX_TOKENS: usize = 256;

/// Sequences that may wait for a lane, past the lanes themselves.
pub const QUEUE: usize = 64;
/// The fewest positions a sequence takes from another lane ([crate::tick::common_prefix]'s
/// caller, `Batch::adopt`).
pub const ADOPT_MIN: usize = 64;
/// A prefill with at most this many rows left never waits for the decoders.
pub const SHARE_MIN_ROWS: usize = 16384;
/// The fewest shared rows a match on a lane holding a long prefix must have to be reused
/// (SPARKFLASH_PREFIX_REUSE_MIN_ROWS).
pub const PREFIX_REUSE_MIN_ROWS: usize = 256;

/// Whether a prompt reuses what a lane holds, and the fewest shared rows a match on a lane
/// holding a long prefix must have ([reusable_shared]), as the active profile states them
/// (`diagnostics.prefix_cache`, SPARKFLASH_PREFIX_REUSE_MIN_ROWS); DeepSeek's defaults when it
/// states neither. Every scheduler reads these here, so a switch is never honoured by one and
/// ignored by another.
#[must_use]
pub fn prefix_reuse() -> (bool, usize) {
    let profile = sparkflash_model::active_profile();
    (
        profile.diagnostics.prefix_cache.unwrap_or(true),
        profile
            .diagnostics
            .prefix_reuse_min_rows
            .unwrap_or(PREFIX_REUSE_MIN_ROWS),
    )
}

/// The rows the shared step's cost model bends at: a step of up to this many rows is the
/// narrow body, past it the wide one (the bucket split the model is fit over).
pub const BAND_ROWS: usize = 16;
/// What a shared step costs for each sequence past the first, besides its anchor row (ms).
pub const SEQ_MS: f64 = 2.3;

/// A shared step's cost model: a0 + a1 * rows up to [BAND_ROWS] rows, b0 + b1 * rows above,
/// and seq_ms for each sequence past the first (ms).
pub type StepModel = (f64, f64, f64, f64, f64);

/// The modelled wall of a shared step over the given number of verified rows (ms), for the tests
/// that pin the model.
#[must_use]
pub fn batch_step_ms(model: StepModel, rows: usize) -> f64 {
    band(model).rows_ms(rows)
}

/// The step model as the shared row share's wall ([crate::share::BandWall]).
#[must_use]
pub fn band(model: StepModel) -> crate::share::BandWall {
    let (a0, a1, b0, b1, seq_ms) = model;
    crate::share::BandWall {
        a0,
        a1,
        b0,
        b1,
        seq_ms,
        band_rows: BAND_ROWS,
    }
}

/// The decoders' share of the device's time while long prompts prefill.
#[derive(Clone, Copy, Debug)]
pub struct DecodeShare {
    /// The decoders' share of a step's time, as a fraction.
    pub most: f64,
    /// How long a prompt may wait before the share applies (ms).
    pub deadline_ms: f64,
}

impl DecodeShare {
    /// The share named by `most` and `deadline_ms`, clamped as the profile's value was.
    #[must_use]
    pub fn new(most: f64, deadline_ms: f64) -> Self {
        Self {
            most: most.clamp(0.0, 0.9),
            deadline_ms,
        }
    }

    /// The share of time the decoders may take: `prefills` are the prompts still prefilling in
    /// the order they run, each as (rows left, ms since admission), at `row_ms` a row.
    #[must_use]
    pub fn allowed(&self, prefills: &[(usize, f64)], row_ms: f64) -> f64 {
        let mut need = 0.0;
        let mut share = self.most;
        for &(left, age_ms) in prefills {
            need += left as f64 * row_ms;
            let budget = self.deadline_ms - age_ms;
            if budget <= need {
                return 0.0;
            }
            share = share.min(1.0 - need / budget);
        }
        share
    }
}

/// Whether the decoders have had less than their share when `since_ms` passed since the last
/// long chunk. `order` is [prefill_order]'s result and `age_ms` reads a sequence index's
/// admission age.
#[must_use]
pub fn hold_prefill(
    share: &DecodeShare,
    order: &[(usize, usize)],
    age_ms: impl Fn(usize) -> f64,
    decoding: bool,
    row_ms: f64,
    chunk_ms: f64,
    since_ms: f64,
) -> bool {
    if row_ms == 0.0
        || order
            .first()
            .is_none_or(|&(left, _)| left <= SHARE_MIN_ROWS)
        || !decoding
    {
        return false;
    }
    let prefills: Vec<(usize, f64)> = order
        .iter()
        .map(|&(left, index)| (left, age_ms(index)))
        .collect();
    let share = share.allowed(&prefills, row_ms);
    share > 0.0 && since_ms < chunk_ms * share / (1.0 - share)
}

/// Whether a tick ends after its prompt half, with no decode step: nothing decoded when the tick
/// began (`decoding_before`) and its prompt half ended a prompt (`decoding_after`). The prompt's
/// first token was sampled by its last row; a decode step in the same tick would hold that token
/// back for the step's whole time with no other sequence to serve, so the tick ends and the next
/// one decodes.
///
/// ```
/// use sparkflash_runtime::tick::first_token_tick;
/// assert!(first_token_tick(false, true));
/// assert!(!first_token_tick(true, true));
/// assert!(!first_token_tick(false, false));
/// ```
#[must_use]
pub fn first_token_tick(decoding_before: bool, decoding_after: bool) -> bool {
    !decoding_before && decoding_after
}

/// The rows that restart the decoders' share clock, when a tick's prefill of a prompt with
/// `left` rows to go ran `ran` of them: a long prompt's chunk only. A short rest (a turn that
/// reuses a cached prefix, a prompt that ends in one chunk) leaves the last long chunk's cost
/// and the time since it standing, so it neither resets what the decoders are owed nor passes
/// for a long chunk's cost a row.
#[must_use]
pub fn long_chunk(left: usize, ran: usize) -> Option<usize> {
    (left > SHARE_MIN_ROWS && ran > 0).then_some(ran)
}

/// The prefilling sequences in the order their chunks run, each as (rows left, index): the
/// fewest rows left first (ties to the oldest), so a turn that reuses a cached prefix does not
/// wait behind a long cold prompt.
#[must_use]
pub fn prefill_order(prefills: impl IntoIterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut order: Vec<(usize, usize)> = prefills.into_iter().collect();
    order.sort_unstable();
    order
}

/// A lane [pick_lane] may place a sequence on: the rows it shares with the sequence and when it
/// was last given up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneCandidate {
    /// The lane's index in the group.
    pub lane: usize,
    /// How many rows the sequence shares with this lane.
    pub shared: usize,
    /// The tick at which the lane was last given up.
    pub used: u64,
}

/// The free lane a sequence takes: the longest shared prefix, else the least recently used
/// (ties to the lowest lane).
#[must_use]
pub fn pick_lane(candidates: impl IntoIterator<Item = LaneCandidate>) -> Option<LaneCandidate> {
    candidates.into_iter().max_by(|a, b| {
        a.shared
            .cmp(&b.shared)
            .then_with(|| b.used.cmp(&a.used))
            .then_with(|| b.lane.cmp(&a.lane))
    })
}

/// The shared rows a placement credits a lane with: a match below `min_rows` against a lane
/// holding at least that many rows is worth more kept for a longer turn, so it counts as no
/// match. `0` credits every match.
#[must_use]
pub fn reusable_shared(raw_shared: usize, resident_len: usize, min_rows: usize) -> usize {
    if raw_shared < min_rows && resident_len >= min_rows {
        0
    } else {
        raw_shared
    }
}

/// How many leading positions of `wanted` a lane holding `held` (its image spans `spans`)
/// holds alike: the common prefix, cut at the first of the prompt's `images` the lane does not
/// hold alike (equal span tokens are not equal images).
#[must_use]
pub fn common_prefix(
    held: &[u32],
    spans: &[ImageSpan],
    wanted: &[u32],
    images: &[VisionImage],
) -> usize {
    let shared = held
        .iter()
        .zip(wanted)
        .take_while(|(held, want)| held == want)
        .count();
    images
        .iter()
        .map(|image| image.span)
        .find(|span| span.start < shared && !spans.contains(span))
        .map_or(shared, |span| span.start)
}

/// Where a prompt that shares a lane's beginning resumes on it: what a scheduler's placement
/// asks of the lane beside the positions they share. The scheduler places by it, and a request's
/// lookup in a state store asks it what the lanes are worth to the request ([LaneTable]), so the
/// two cannot disagree on a lane that holds a prompt it cannot go on from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneResume {
    /// The rows' resume granularity: a prompt resumes at a multiple of it.
    pub step: usize,
    /// On a stack whose prefill skips its decoder layers for a prompt's early rows, the lane's
    /// skip end and the rows that warm those layers ([decoder_resume]).
    pub decoder: Option<(usize, usize)>,
    /// On a recurrent stack, the points of the state the lane saved and of its live one
    /// ([recurrent_start]).
    pub recurrent: Option<(Option<usize>, Option<usize>)>,
    /// Where the lane's window rings start.
    pub floor: usize,
    /// The rows behind its start a resume reads of them.
    pub window: usize,
}

impl LaneResume {
    /// The last position at or below `next` the rows can resume at.
    #[must_use]
    pub fn boundary(&self, next: usize) -> usize {
        next - next % self.step.max(1)
    }

    /// Where a prompt to `target` that shares the lane's first `shared` positions resumes, its
    /// rows from `cap` on running whatever the lane holds. The window rings are asked apart
    /// ([Self::slid]): a lane they slid past the start on is started over.
    #[must_use]
    pub fn start(&self, shared: usize, cap: usize, target: usize) -> usize {
        let mut start = self.boundary(shared.min(cap));
        if let Some((skip_end, warm)) = self.decoder {
            start = self.boundary(decoder_resume(skip_end, start, target, warm));
        }
        if let Some((saved, live)) = self.recurrent {
            start = recurrent_start(start, saved, live);
        }
        start
    }

    /// Whether the lane's window rings slid past a resume at `start`.
    #[must_use]
    pub fn slid(&self, start: usize) -> bool {
        slid_past(self.floor, start, self.window)
    }

    /// The rule for a copy of the lane's positions onto a lane whose window rings start at
    /// `floor`: the live recurrent state stays with the lane that ran it, and both lanes' rings
    /// must reach behind the start.
    #[must_use]
    pub fn copied(self, floor: usize) -> Self {
        Self {
            recurrent: self.recurrent.map(|(saved, _)| (saved, None)),
            floor: self.floor.max(floor),
            ..self
        }
    }
}

/// Whether a lane whose window rings start at `floor` has slid past a resume at `start`: the rows
/// a resume starts read both windows (`need` rows) behind it, the layers' and the drafter's.
#[must_use]
pub fn slid_past(floor: usize, start: usize, need: usize) -> bool {
    floor > 0 && start < floor + need
}

/// One lane of a [LaneTable].
#[derive(Clone, Debug, Default)]
pub struct HeldLane {
    /// The names of the positions the lane holds
    /// ([state_ids](sparkflash_model::state::state_ids)), of a prompt under way all of them.
    pub ids: Arc<[u32]>,
    /// How many of them the lane holds by now.
    pub rows: usize,
    /// Whether no sequence runs on it.
    pub free: bool,
    /// When it was last given up ([LaneCandidate::used]).
    pub used: u64,
    /// Where a prompt that shares its beginning resumes.
    pub resume: LaneResume,
}

/// What a scheduler shows of its lanes to the requests that ask a state store before they are
/// queued.
#[derive(Clone, Debug, Default)]
pub struct LaneTable {
    /// The lanes, in order.
    pub lanes: Vec<HeldLane>,
    /// The scheduler's floor for a match ([reusable_shared]).
    pub min_rows: usize,
    /// Whether a prompt takes up another lane's positions by a copy.
    pub copies: bool,
}

impl LaneTable {
    /// How many leading positions of `prompt` (named as [HeldLane::ids] are) the lanes spare it:
    /// where it resumes on the free lane it would be placed on, or past that where a copy from
    /// the other lane that shares most of it would let it go on, a running one included.
    ///
    /// An answer too high has the caller leave a state in the store that the prompt then runs
    /// again from its start, so a lane that shares the prompt and cannot resume it counts for
    /// nothing. One too low only fetches what a copy would have given.
    #[must_use]
    pub fn held(&self, prompt: &[u32]) -> usize {
        let target = prompt.len();
        let Some(cap) = target.checked_sub(1) else {
            return 0;
        };
        let shared: Vec<usize> = self
            .lanes
            .iter()
            .map(|lane| {
                let held = &lane.ids[..lane.rows.min(lane.ids.len())];
                common_prefix(held, &[], prompt, &[])
            })
            .collect();
        let picked = pick_lane(
            self.lanes
                .iter()
                .enumerate()
                .filter(|(_, lane)| lane.free)
                .map(|(index, lane)| LaneCandidate {
                    lane: index,
                    shared: reusable_shared(shared[index], lane.rows, self.min_rows),
                    used: lane.used,
                }),
        );
        // A lane whose rings slid past the start is forgotten, its rings starting at 0 again.
        let (placed, floor) = picked.map_or((0, 0), |picked| {
            let resume = &self.lanes[picked.lane].resume;
            let start = resume.start(picked.shared, cap, target);
            if resume.slid(start) {
                (0, 0)
            } else {
                (start, resume.floor)
            }
        });
        if !self.copies {
            return placed;
        }
        let own = picked.map(|picked| picked.lane);
        let source = (0..self.lanes.len())
            .filter(|&lane| Some(lane) != own)
            .rev()
            .max_by_key(|&lane| shared[lane]);
        let copied = source.map_or(0, |lane| {
            let resume = self.lanes[lane].resume.copied(floor);
            let start = resume.start(shared[lane], cap, target);
            if resume.slid(start) || start < placed + ADOPT_MIN {
                0
            } else {
                start
            }
        });
        placed.max(copied)
    }
}

/// The rows of the next bulk chunk with `left` rows of the prompt to go: `budget`, or all of
/// them when they fit `most`, so no short tail takes a chunk of its own. With `split` (the
/// decoder's `warm` rows, when the tick runs another chunk after this one), the rows before the
/// prompt's last `split` take this chunk once they fit it. `rows_max` is R_MAX.
#[must_use]
pub fn bulk_rows(
    left: usize,
    budget: usize,
    most: usize,
    split: Option<usize>,
    rows_max: usize,
) -> usize {
    let early = split.map_or(0, |warm| left.saturating_sub(warm));
    if early > rows_max && early <= budget {
        early
    } else if left <= most {
        left
    } else {
        budget
    }
}

/// The chunks one tick runs of a prompt at row `p` of `target`, each as (first row, rows): one,
/// or with `ways` rows states several consecutive ones while another chunk of more than
/// `rows_max` rows follows, each split as [bulk_rows] splits a chunk another follows. `pending`
/// answers the rows a slot's chunk at a row already has in flight (reads submitted under the
/// tick before), which keep their size; a scheduler with nothing in flight answers `None`.
///
/// The chunks interleave on the device and compute what they would one after the other, so a
/// host may run them either way; the decision is how many rows the tick takes and where each
/// chunk ends.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn tick_chunks(
    p: usize,
    target: usize,
    budget: usize,
    most: usize,
    split: Option<usize>,
    ways: usize,
    rows_max: usize,
    pending: impl Fn(usize, usize) -> Option<usize>,
) -> Vec<(usize, usize)> {
    let rows = |at: usize, slot: usize| {
        bulk_rows(
            target - at,
            budget,
            most,
            split.filter(|_| slot + 1 < ways),
            rows_max,
        )
    };
    let n = pending(0, p).unwrap_or_else(|| rows(p, 0));
    let mut chunks = vec![(p, n)];
    let several = ways > 1 && n > rows_max && p + n < target && rows(p + n, 1) > rows_max;
    if !several {
        return chunks;
    }
    let mut end = p + n;
    for slot in 1..ways {
        if end >= target || rows(end, slot) <= rows_max {
            break;
        }
        let n = pending(slot, end).unwrap_or_else(|| rows(end, slot));
        chunks.push((end, n));
        end += n;
    }
    chunks
}

/// The scheduler state [together] reads and the two things it asks of it. Sequences are named
/// by the index [prefill_order] carries.
pub trait TogetherHost {
    /// The host's failure: a copy or a lane that could not be backed is the tick's failure.
    type Error;

    /// The prefilling sequences, as [prefill_order] orders them.
    fn order(&self) -> Vec<(usize, usize)>;

    /// Copies the rows another lane already holds of sequence `index`'s prompt, when the host
    /// adopts; its position afterwards is what [Self::whole] and [Self::pos] read.
    ///
    /// # Errors
    /// The copy failed.
    fn adopt(&mut self, index: usize) -> Result<(), Self::Error>;

    /// Sequence `index`'s rows left, when its prompt's rest is one whole chunk within `budget`
    /// ([whole_chunk_fits]) that may share a tick: a bulk prefill on a lane, without images.
    fn whole(&self, index: usize, budget: usize) -> Option<usize>;

    /// How many leading tokens sequence `other` shares with picked sequence `lead`.
    fn shared(&self, lead: usize, other: usize) -> usize;

    /// The position sequence `index`'s prefill stands at.
    fn pos(&self, index: usize) -> usize;

    /// Backs sequence `index`'s lane for its prompt and the decode after it without preempting
    /// anything; false when it cannot.
    ///
    /// # Errors
    /// The lane memory failed.
    fn back(&mut self, index: usize) -> Result<bool, Self::Error>;
}

/// The most rows the prompts that end together in one tick hold in all: a busy chunk's beside
/// decoders, a chunk a rows state otherwise.
#[must_use]
pub fn together_most(budget: usize, ways: usize, decoding: bool) -> usize {
    if decoding { budget } else { budget * ways }
}

/// Whether a sequence at `pos` with `left` rows to go waits for a picked one it shares `shared`
/// leading tokens with: once that one has run, it copies half its rest or more (and at least
/// [ADOPT_MIN] rows) instead of computing them.
#[must_use]
pub fn waits_for_lead(shared: usize, pos: usize, left: usize) -> bool {
    shared >= pos + ADOPT_MIN.max(left / 2)
}

/// The sequences whose prompts end together in this tick, sequence `index` (the first in
/// [prefill_order]) first: while one of the `ways` rows states is left, the next sequences in
/// prefill order whose rest is one whole chunk, as many rows in all as [together_most], each
/// one's lane backed without preempting anything. One that would copy from a picked one once
/// that has run ([waits_for_lead]) waits for it instead. Just `index` when nothing joins it.
///
/// The host passes `ways` 1 when its tick cannot run prompts together at all (one rows state, a
/// group not attached, reads already staged for a bulk tick).
///
/// # Errors
/// The host's [TogetherHost::adopt] or [TogetherHost::back] failed.
pub fn together<H: TogetherHost + ?Sized>(
    host: &mut H,
    index: usize,
    ways: usize,
    budget: usize,
    decoding: bool,
) -> Result<Vec<usize>, H::Error> {
    let mut picked = vec![index];
    if ways <= 1 {
        return Ok(picked);
    }
    let most = together_most(budget, ways, decoding);
    let mut rows = match host.whole(index, budget) {
        Some(left) if host.back(index)? => left,
        _ => return Ok(picked),
    };
    for (_, other) in host.order() {
        if picked.len() == ways {
            break;
        }
        if other == index {
            continue;
        }
        host.adopt(other)?;
        let Some(left) = host.whole(other, budget) else {
            continue;
        };
        if rows + left > most {
            break;
        }
        let pos = host.pos(other);
        let waits = picked
            .iter()
            .any(|&lead| waits_for_lead(host.shared(lead, other), pos, left));
        if !waits && host.back(other)? {
            rows += left;
            picked.push(other);
        }
    }
    Ok(picked)
}

/// A scheduler's clock for the decoders' share ([DecodeShare]): the last long prefill chunk's
/// tick (ms, and ms a row) and the ticks' time since it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShareClock {
    /// The tick that ran the last long chunk, in ms.
    pub chunk_ms: f64,
    /// That tick's ms a row.
    pub row_ms: f64,
    /// The ticks' time since it, in ms.
    pub since_chunk_ms: f64,
}

impl ShareClock {
    /// [hold_prefill] on this clock.
    #[must_use]
    pub fn hold(
        &self,
        share: &DecodeShare,
        order: &[(usize, usize)],
        age_ms: impl Fn(usize) -> f64,
        decoding: bool,
    ) -> bool {
        self.hold_since(share, order, age_ms, decoding, self.since_chunk_ms)
    }

    /// [Self::hold] as it will stand once `since_ms` has passed since the last long chunk: the
    /// answer a scheduler sends ahead under a tick's device work.
    #[must_use]
    pub fn hold_since(
        &self,
        share: &DecodeShare,
        order: &[(usize, usize)],
        age_ms: impl Fn(usize) -> f64,
        decoding: bool,
        since_ms: f64,
    ) -> bool {
        hold_prefill(
            share,
            order,
            age_ms,
            decoding,
            self.row_ms,
            self.chunk_ms,
            since_ms,
        )
    }

    /// Ends a tick of `tick_ms` that ran [tick_prefill]'s `long_chunk`: a long chunk restarts
    /// the clock with the tick's cost, anything else adds the tick to the time since.
    pub fn settle(&mut self, long_chunk: Option<usize>, tick_ms: f64) {
        match long_chunk {
            Some(ran) => {
                self.chunk_ms = tick_ms;
                self.row_ms = tick_ms / ran as f64;
                self.since_chunk_ms = 0.0;
            }
            None => self.since_chunk_ms += tick_ms,
        }
    }
}

/// What [tick_prefill] asks of the scheduler that hosts it, on top of [TogetherHost]: its state,
/// and the two ways a tick's prompt rows run. The rule that chooses between them is not the
/// host's.
pub trait TickHost: TogetherHost {
    /// Whether any sequence is decoding.
    fn decoding(&self) -> bool;

    /// The rows left of sequence `index`'s prefill; 0 when it is not prefilling.
    fn left(&self, index: usize) -> usize;

    /// The bulk chunk a tick runs ([bulk_budget]'s first).
    fn budget(&self, decoding: bool) -> usize;

    /// The rows states prompts may end together on this tick: 1 when it cannot run them
    /// together at all ([together]).
    fn ways(&self) -> usize;

    /// Runs the whole rests of the `picked` sequences as one tick. Returns the rows run.
    ///
    /// # Errors
    /// The pass failed.
    fn prefill_together(&mut self, picked: &[usize]) -> Result<usize, Self::Error>;

    /// Runs this tick's prefill of sequence `index` alone: its exact rows steps, one bulk
    /// chunk, or several ([tick_chunks]). Returns the rows run.
    ///
    /// # Errors
    /// A step failed.
    fn prefill_one(&mut self, index: usize, decoding: bool) -> Result<usize, Self::Error>;
}

/// The prompt half of one tick, after the placements and with the tick's `hold`
/// ([ShareClock::hold], rank 0's in a group): the first sequence in [prefill_order] copies what
/// another lane holds, then, unless the hold keeps a long prompt back for the decoders, either
/// ends together with the prompts [together] picks or runs its own prefill. Returns the long
/// chunk's rows ([long_chunk]) for [ShareClock::settle].
///
/// Every scheduler runs this one function: DeepSeek's `Batch`, the tick engine and the replay.
///
/// # Errors
/// The host's.
pub fn tick_prefill<H: TickHost + ?Sized>(
    host: &mut H,
    hold: bool,
) -> Result<Option<usize>, H::Error> {
    let decoding = host.decoding();
    let Some(&(_, index)) = host.order().first() else {
        return Ok(None);
    };
    // The rows another lane holds are copied, not run: the share clock counts only the rows a
    // chunk computes.
    host.adopt(index)?;
    let left = host.left(index);
    if hold && decoding && left > SHARE_MIN_ROWS {
        return Ok(None);
    }
    let budget = host.budget(decoding);
    let ways = host.ways();
    let picked = together(host, index, ways, budget, decoding)?;
    if picked.len() > 1 {
        // Short rests only: no long chunk for the decoders' share.
        host.prefill_together(&picked)?;
        Ok(None)
    } else {
        let ran = host.prefill_one(index, decoding)?;
        Ok(long_chunk(left, ran))
    }
}

/// Whether prompt rows p..p+n of a prefill to `target` run the decoder layers: the chunks that
/// reach into its last `warm` rows.
#[must_use]
pub fn runs_decoder(p: usize, n: usize, target: usize, warm: usize) -> bool {
    p + n + warm > target
}

/// A lane's skip end once rows p..p+n ran the decoder layers (`decoder`) or skipped them. A
/// decoder row below the old end starts a run of its own.
#[must_use]
pub fn skip_end_after(skip_end: usize, p: usize, n: usize, decoder: bool) -> usize {
    if decoder { skip_end.min(p) } else { p + n }
}

/// Where a prefill to `target` resumes a lane whose prefix it shares up to `start`, given the
/// lane's skip end and the decoder `warm` rows.
#[must_use]
pub fn decoder_resume(skip_end: usize, start: usize, target: usize, warm: usize) -> usize {
    if skip_end == 0 || start >= skip_end + warm || target - start >= warm {
        start
    } else {
        target.saturating_sub(warm)
    }
}

/// Where a prefill to `target` saves a recurrent stack's state, the state its cache rows do not
/// hold: the last multiple of `step` (the rows' resume granularity) at or below the prompt's last
/// row, so a later prompt that shares the prompt resumes there. `None` when that is row 0 (a
/// prompt that resumes at 0 starts over anyway), when `step` is 0, or when the whole prompt is at
/// most `single` rows, the rows one forward runs: cutting such a prompt at its save point would
/// spend a second forward to save what one forward from row 0 gives back.
///
/// The point is the base's "save at the prompt's end" at its resume granularity: a prefill is cut
/// there ([save_cut]), the state copied out, and the rest of the prompt runs on.
///
/// ```
/// use sparkflash_runtime::tick::save_point;
/// assert_eq!(save_point(300, 2, 64), Some(298));
/// assert_eq!(save_point(301, 2, 64), Some(300));
/// assert_eq!(save_point(2, 2, 0), None);
/// assert_eq!(save_point(300, 0, 64), None);
/// assert_eq!(save_point(64, 1, 64), None);
/// assert_eq!(save_point(65, 1, 64), Some(64));
/// ```
#[must_use]
pub fn save_point(target: usize, step: usize, single: usize) -> Option<usize> {
    if target <= single {
        return None;
    }
    let last = target.saturating_sub(1);
    let point = last.checked_div(step)? * step;
    (point > 0).then_some(point)
}

/// The most ids at a prompt's end that its conversation's next prompt need not repeat: the
/// opening of the reply (a role's marker, the reasoning's), which history may render another
/// way, and the end of the user's turn, which reads otherwise once the next message joins it.
/// The state kept for a later prompt ([prompt_point]) stands before them.
///
/// DeepSeek's prompts end in three such ids and a ChatML prompt in seven; a prompt that shares
/// them all runs these few rows again.
pub const REPLY_OPENING_ROWS: usize = 8;

/// Where the state of a prompt to `target` is kept for a state store on a stack whose cache rows
/// are its whole state: the last multiple of `step` before the prompt's last
/// [REPLY_OPENING_ROWS] ids. A state kept past the ids the next prompt repeats is one no prompt
/// but this same one can take up.
///
/// A recurrent stack keeps the one state its prefill saved ([save_point]), wherever that is:
/// moving it would cut the prefill elsewhere.
///
/// ```
/// use sparkflash_runtime::tick::prompt_point;
/// assert_eq!(prompt_point(300, 2), Some(290));
/// assert_eq!(prompt_point(301, 2), Some(292));
/// assert_eq!(prompt_point(10, 2), None);
/// assert_eq!(prompt_point(5, 1), None);
/// ```
#[must_use]
pub fn prompt_point(target: usize, step: usize) -> Option<usize> {
    save_point(target.saturating_sub(REPLY_OPENING_ROWS), step, 0)
}

/// The most rows a resumed prompt may add and still keep its lane's saved point at the row it
/// resumed from ([saves_at_start]): what a prompt that shares it again (a regenerated or edited
/// last message) runs anew.
pub const SAVE_AT_START_ROWS: usize = 1024;

/// Whether a prompt to `target` that resumes a recurrent stack at `start` saves the lane's state
/// there, at the row it resumed from, instead of at its own save point ([save_point]): it does
/// when it resumes past row 0 and adds at most `near` rows. Its prefill is then not cut one row
/// before the prompt's end (one forward fewer a continued turn), and a prompt that shares the lane
/// up to the same row, the last message asked again or edited, resumes there instead of starting
/// over. A prompt from row 0, or one that adds more rows than `near`, saves at its own point.
///
/// ```
/// use sparkflash_runtime::tick::saves_at_start;
/// assert!(saves_at_start(5_000, 5_040, 1024));
/// assert!(saves_at_start(5_000, 5_000, 1024));
/// assert!(!saves_at_start(0, 40, 1024));
/// assert!(!saves_at_start(5_000, 9_000, 1024));
/// ```
#[must_use]
pub fn saves_at_start(start: usize, target: usize, near: usize) -> bool {
    start > 0 && target.saturating_sub(start) <= near
}

/// Where a prefill chunk from row `p` of a prefill to `target` must end at the latest: the save
/// point while the chunk starts below it, else the prompt's end.
///
/// ```
/// use sparkflash_runtime::tick::save_cut;
/// assert_eq!(save_cut(0, 300, Some(298)), 298);
/// assert_eq!(save_cut(298, 300, Some(298)), 300);
/// assert_eq!(save_cut(10, 300, None), 300);
/// ```
#[must_use]
pub fn save_cut(p: usize, target: usize, save: Option<usize>) -> usize {
    save.filter(|&point| p < point).unwrap_or(target)
}

/// Where a prompt sharing a lane's prefix up to `start` resumes a recurrent stack whose lane
/// saved its state at `point` and whose live state stands at `live` (the position its last
/// sequence ended on, when the state was left there): the later of the two that is at or below
/// `start` (the saved state is put back, the live one is used as it stands), else row 0 (the
/// state starts over). A recurrent state resumes only where it was saved or left.
///
/// ```
/// use sparkflash_runtime::tick::recurrent_start;
/// assert_eq!(recurrent_start(500, Some(298), None), 298);
/// assert_eq!(recurrent_start(298, Some(298), None), 298);
/// assert_eq!(recurrent_start(200, Some(298), None), 0);
/// assert_eq!(recurrent_start(200, None, None), 0);
/// assert_eq!(recurrent_start(500, Some(298), Some(450)), 450);
/// assert_eq!(recurrent_start(400, Some(298), Some(450)), 298);
/// assert_eq!(recurrent_start(450, None, Some(450)), 450);
/// ```
#[must_use]
pub fn recurrent_start(start: usize, point: Option<usize>, live: Option<usize>) -> usize {
    [point, live]
        .into_iter()
        .flatten()
        .filter(|&at| at <= start)
        .max()
        .unwrap_or(0)
}

/// Whether a prefill from `start` to `target` takes the bulk chunks.
#[must_use]
pub fn bulk_from(
    target: usize,
    start: usize,
    has_bulk: bool,
    has_exchange: bool,
    exact: bool,
    chunk_min: usize,
) -> bool {
    has_bulk && has_exchange && !exact && target - start >= chunk_min
}

/// The scheduler's row caps, which [tick_rows] and [bulk_budget] read.
#[derive(Clone, Copy, Debug)]
pub struct TickRows {
    /// The chunk a busy lane runs.
    pub busy_chunk: usize,
    /// How many exact steps a busy lane runs.
    pub busy_exact_steps: usize,
    /// The rows an exact step runs.
    pub exact_tick_rows: usize,
    /// The most rows one step may hold.
    pub rows_max: usize,
    /// The fewest rows a bulk chunk takes.
    pub chunk_min: usize,
}

/// The most rows one tick's prefill of a sequence runs (a bulk chunk, or exact rows steps).
#[must_use]
pub fn tick_rows(cfg: &TickRows, bulk_cap: Option<usize>, bulk: bool, decoding: bool) -> usize {
    match bulk_cap {
        Some(cap) if bulk && decoding => (cfg.busy_chunk + cfg.chunk_min).min(cap),
        Some(cap) if bulk => cap,
        _ if decoding => cfg.busy_exact_steps * cfg.rows_max,
        _ => cfg.exact_tick_rows,
    }
}

/// The bulk chunk a tick runs and the most it may stretch to ([bulk_rows]).
#[must_use]
pub fn bulk_budget(cfg: &TickRows, bulk_cap: Option<usize>, decoding: bool) -> (usize, usize) {
    let most = tick_rows(cfg, bulk_cap, true, decoding);
    match bulk_cap {
        Some(cap) if decoding => (cfg.busy_chunk.min(cap), most),
        _ => (most, most),
    }
}

/// Whether a prompt's rest fits one bulk chunk however its tick runs it: more than `rows_max`
/// rows, at most the budget, and too few to split off the decoder's.
#[must_use]
pub fn whole_chunk_fits(
    left: usize,
    budget: usize,
    decoder_skip: bool,
    decoder_warm: usize,
    rows_max: usize,
) -> bool {
    let most = if decoder_skip {
        budget.min(decoder_warm + rows_max)
    } else {
        budget
    };
    left > rows_max && left <= most
}

/// The shape of one decode step, from the sequences that are decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodePlan {
    /// Nothing decodes.
    None,
    /// One sequence takes the speculative step.
    Spec,
    /// The group shares one speculative step ([crate::share_rows]).
    Shared,
    /// Plain rows steps, one row a sequence, in this many groups of at most `rows_max`.
    Plain {
        /// The number of groups the plain rows steps run in.
        groups: usize,
    },
}

/// Which decode step runs, from the number of decoding sequences and the switches that choose
/// it. Same order and same conditions as the scheduler always had.
#[must_use]
pub fn decode_plan(
    decoding: usize,
    constrained: bool,
    batch_spec: Option<f64>,
    exchange: bool,
    rows_max: usize,
) -> DecodePlan {
    match decoding {
        0 => DecodePlan::None,
        1 => DecodePlan::Spec,
        many if constrained => DecodePlan::Plain {
            groups: many.div_ceil(rows_max),
        },
        many if batch_spec.is_some() && exchange && 2 * many <= rows_max => DecodePlan::Shared,
        many => DecodePlan::Plain {
            groups: many.div_ceil(rows_max),
        },
    }
}

/// A monotonic millisecond clock. The tick trace takes one instead of reading wall time, so a
/// replay's boundary decisions are the same on every host. It is `Send` because the tick engine
/// that reads it runs on a serving thread.
pub trait Clock: Send {
    /// The current monotonic time in milliseconds.
    fn now_ms(&self) -> u64;
}

/// A clock the replay advances by a scripted amount.
#[derive(Debug)]
pub struct InjectedClock {
    now: std::cell::Cell<u64>,
}

impl InjectedClock {
    /// A clock starting at `start_ms`.
    #[must_use]
    pub fn new(start_ms: u64) -> Self {
        Self {
            now: std::cell::Cell::new(start_ms),
        }
    }

    /// Advance the clock by `ms`.
    pub fn advance(&self, ms: u64) {
        self.now.set(self.now.get() + ms);
    }
}

impl Clock for InjectedClock {
    fn now_ms(&self) -> u64 {
        self.now.get()
    }
}

/// A monotonic wall clock since it was constructed: the live path's clock when a trace is asked
/// for. The trace stores what this returns, never `Instant::elapsed` itself, so a replay can
/// supply [InjectedClock] in its place and the decisions compare as decisions.
#[derive(Debug)]
pub struct WallClock {
    origin: std::time::Instant,
}

impl WallClock {
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: std::time::Instant::now(),
        }
    }
}

impl Default for WallClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for WallClock {
    fn now_ms(&self) -> u64 {
        self.origin.elapsed().as_millis() as u64
    }
}

/// One scheduler decision, as the trace records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// A waiting sequence took a lane at `start` (its target and shared prefix included).
    Place {
        /// The sequence that took the lane.
        seq: u64,
        /// The lane it took.
        lane: usize,
        /// The rows it shares with the lane.
        shared: usize,
        /// The first position the prompt runs.
        start: usize,
        /// The position the prompt ends at.
        target: usize,
        /// Whether the run is a bulk chunk.
        bulk: bool,
    },
    /// A prefill chunk ran.
    Prefill {
        /// The sequence the chunk belongs to.
        seq: u64,
        /// The first position the chunk runs.
        from: usize,
        /// The rows the chunk holds.
        rows: usize,
        /// The position the prompt ends at.
        target: usize,
        /// Whether the run is a bulk chunk.
        bulk: bool,
    },
    /// The tick's decode step.
    Decode {
        /// The sequences in the step.
        seqs: usize,
        /// The rows the step holds.
        rows: usize,
        /// The plan the step chose, by name.
        plan: &'static str,
    },
    /// Whether a long chunk was held back for the decoders.
    Hold {
        /// Whether the chunk was held back.
        hold: bool,
    },
}

impl Decision {
    fn render(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        match *self {
            Self::Place {
                seq,
                lane,
                shared,
                start,
                target,
                bulk,
            } => {
                let _ = write!(
                    out,
                    "place seq={seq} lane={lane} shared={shared} start={start} target={target} path={}",
                    if bulk { "bulk" } else { "exact" }
                );
            }
            Self::Prefill {
                seq,
                from,
                rows,
                target,
                bulk,
            } => {
                let _ = write!(
                    out,
                    "prefill seq={seq} from={from} rows={rows} to={} target={target} path={}",
                    from + rows,
                    if bulk { "bulk" } else { "exact" }
                );
            }
            Self::Decode { seqs, rows, plan } => {
                let _ = write!(out, "decode seqs={seqs} rows={rows} plan={plan}");
            }
            Self::Hold { hold } => {
                let _ = write!(out, "hold {}", u8::from(hold));
            }
        }
        out
    }
}

/// One tick's decisions at one clock reading.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// The tick number.
    pub tick: u64,
    /// The injected clock's reading at this tick (ms).
    pub clock_ms: u64,
    /// The decision the tick took.
    pub decision: Decision,
}

/// The scheduler's decisions on one workload, in order, with the clock that produced them.
#[derive(Clone, Debug, Default)]
pub struct TickTrace {
    entries: Vec<Entry>,
}

impl TickTrace {
    /// An empty trace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record `decision` at `tick` and `clock_ms`.
    pub fn record(&mut self, tick: u64, clock_ms: u64, decision: Decision) {
        self.entries.push(Entry {
            tick,
            clock_ms,
            decision,
        });
    }

    /// The trace's entries, in order.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The trace as committed text: one decision a line, tick and injected clock first.
    #[must_use]
    pub fn render(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        for entry in &self.entries {
            let _ = writeln!(
                out,
                "t={} clock={} {}",
                entry.tick,
                entry.clock_ms,
                entry.decision.render()
            );
        }
        out
    }
}

/// A live trace: the scheduler's decisions, the `Clock` that timed them, and the file they are
/// written to. The live path holds one only when `SPARKFLASH_TICK_TRACE` names a path; when it is
/// absent there is no allocation, no clock read and one `Option` branch a decision.
pub struct TraceSink {
    trace: TickTrace,
    clock: Box<dyn Clock>,
    path: Option<std::path::PathBuf>,
    failed: bool,
}

impl TraceSink {
    #[must_use]
    pub fn new(path: impl Into<std::path::PathBuf>, clock: Box<dyn Clock>) -> Self {
        Self {
            trace: TickTrace::new(),
            clock,
            path: Some(path.into()),
            failed: false,
        }
    }

    /// A sink with no file: an engine that keeps its decisions in memory, as the CPU gate's
    /// engine does. [Self::flush] writes nothing.
    #[must_use]
    pub fn in_memory() -> Self {
        Self {
            trace: TickTrace::new(),
            clock: Box::new(InjectedClock::new(0)),
            path: None,
            failed: false,
        }
    }

    /// A sink that writes to `path` and takes every reading from the caller ([Self::record_at]),
    /// for an engine that already holds the clock its decisions are timed by.
    #[must_use]
    pub fn file(path: impl Into<std::path::PathBuf>) -> Self {
        Self {
            trace: TickTrace::new(),
            clock: Box::new(InjectedClock::new(0)),
            path: Some(path.into()),
            failed: false,
        }
    }

    /// Records a decision at the clock's reading. The tick number is the caller's (the scheduler's
    /// own tick counter), not the trace's entry index.
    pub fn record(&mut self, tick: u64, decision: Decision) {
        let clock_ms = self.clock.now_ms();
        self.trace.record(tick, clock_ms, decision);
    }

    /// Records a decision at `clock_ms`, the reading the caller's own clock gave. The tick engine
    /// uses this so the reading that timed the cost and the reading in the trace are one.
    pub fn record_at(&mut self, tick: u64, clock_ms: u64, decision: Decision) {
        self.trace.record(tick, clock_ms, decision);
    }

    #[must_use]
    pub fn trace(&self) -> &TickTrace {
        &self.trace
    }

    /// Writes the trace as it stands, once a tick: a serving epoch that is still up has a file
    /// that matches the decisions it has already made, and a crash loses at most the tick in
    /// flight. A write failure is reported once, not once a tick.
    pub fn flush(&mut self) {
        let Some(path) = self.path.clone() else {
            return;
        };
        if let Err(error) = std::fs::write(&path, self.trace.render())
            && !self.failed
        {
            self.failed = true;
            eprintln!("sparkflash: tick trace {}: {error}", path.display());
        }
    }
}

/// A deterministic scheduler replay: the decisions [crate::tick] holds, over a scripted
/// workload and an injected clock. It models token state and lane residency, not the device, so
/// it runs in the CPU gate; the device scheduler (`Batch`) still calls the same functions.
pub mod replay {
    use std::collections::VecDeque;

    use sparkflash_model::speculation::{DepthPolicy, StepCost};
    use sparkflash_model::vision::ImageSpan;

    use super::{
        Clock, Decision, DecodePlan, DecodeShare, InjectedClock, LaneCandidate, SAVE_AT_START_ROWS,
        ShareClock, StepModel, TickHost, TickRows, TickTrace, TogetherHost, band, bulk_budget,
        bulk_from, common_prefix, decode_plan, decoder_resume, first_token_tick, pick_lane,
        prefill_order, recurrent_start, reusable_shared, runs_decoder, save_cut, save_point,
        saves_at_start, skip_end_after, tick_chunks, tick_prefill, tick_rows, whole_chunk_fits,
    };
    use crate::share_rows;

    /// The constants and switches a replay models. The test fixes them; a serving run reads the
    /// same values from its profile and the device.
    #[derive(Clone, Copy, Debug)]
    pub struct Config {
        /// The number of lanes the replay models.
        pub lanes: usize,
        /// The most rows one step may hold.
        pub rows_max: usize,
        /// The rows a decoder warms up with.
        pub decoder_warm: usize,
        /// The rows an exact step runs.
        pub exact_tick_rows: usize,
        /// The fewest rows a bulk chunk takes.
        pub chunk_min: usize,
        /// The chunk a busy lane runs.
        pub busy_chunk: usize,
        /// How many exact steps a busy lane runs.
        pub busy_exact_steps: usize,
        /// The decoders' share of a step.
        pub share: DecodeShare,
        /// The fewest shared rows a prefix match must have.
        pub prefix_reuse_min_rows: usize,
        /// The bulk row cap, when the profile states one.
        pub bulk_cap: Option<usize>,
        /// The bulk rows states: how many chunks one tick may run at once, as several
        /// consecutive chunks of one prompt ([tick_chunks]) or as several prompts' whole rests
        /// ([together]). 1 runs one chunk a tick.
        pub ways: usize,
        /// Whether a lane's prefix may be reused.
        pub reuse: bool,
        /// Whether the group exchanges rows.
        pub exchange: bool,
        /// Whether the decoder layer skip runs.
        pub decoder_skip: bool,
        /// The batch speculative step cost, when enabled.
        pub batch_spec: Option<f64>,
        /// The floor on the decoders' share.
        pub share_floor: f64,
        /// The step cost model.
        pub model: StepModel,
        /// The draft depth.
        pub k: usize,
        /// A stack with a recurrent state: the resume granularity its prefills save the state
        /// at ([save_point]); a prompt resumes a lane only at its saved point
        /// ([recurrent_start]). `None`: no recurrent state.
        pub save_step: Option<usize>,
    }

    impl Config {
        /// DeepSeek's serving defaults at eight lanes, as the profile and the device read them.
        #[must_use]
        pub fn deepseek(lanes: usize) -> Self {
            Self {
                lanes,
                rows_max: 64,
                decoder_warm: 2541,
                exact_tick_rows: 4096,
                chunk_min: 96,
                busy_chunk: 2048,
                busy_exact_steps: 1,
                share: DecodeShare::new(0.5, 200_000.0),
                prefix_reuse_min_rows: 256,
                bulk_cap: Some(4096),
                ways: 3,
                reuse: true,
                exchange: true,
                decoder_skip: true,
                batch_spec: Some(0.2),
                share_floor: 0.2,
                model: (23.0, 4.0, 23.0, 4.0, 2.3),
                k: 5,
                save_step: None,
            }
        }

        fn tick_rows(&self) -> TickRows {
            TickRows {
                busy_chunk: self.busy_chunk,
                busy_exact_steps: self.busy_exact_steps,
                exact_tick_rows: self.exact_tick_rows,
                rows_max: self.rows_max,
                chunk_min: self.chunk_min,
            }
        }

        /// The rows states a bulk tick may use: [Self::ways] with the exchange and a bulk path,
        /// else one.
        #[must_use]
        pub fn bulk_ways(&self) -> usize {
            if self.exchange && self.bulk_cap.is_some() {
                self.ways.max(1)
            } else {
                1
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Phase {
        Waiting,
        Prefill { target: usize, bulk: bool },
        Decode,
    }

    struct Seq {
        id: u64,
        tokens: Vec<u32>,
        prompt_len: usize,
        lane: Option<usize>,
        pos: usize,
        phase: Phase,
        admitted_ms: u64,
        done: bool,
        /// The lane's point was saved at the row this prompt resumed from ([saves_at_start]).
        saved: bool,
    }

    impl Seq {
        fn emitted(&self) -> usize {
            self.tokens.len() - self.prompt_len
        }

        fn target(&self) -> usize {
            if self.emitted() == 0 {
                self.prompt_len
            } else {
                self.tokens.len() - 1
            }
        }
    }

    #[derive(Default)]
    struct Lane {
        resident: Vec<u32>,
        spans: Vec<ImageSpan>,
        seq: Option<u64>,
        used: u64,
        skip_end: usize,
        /// The position the lane's recurrent state was saved at ([Config::save_step]).
        point: Option<usize>,
        /// The position the lane's live recurrent state was left at by the sequence that ended
        /// on it, when that is a resume boundary.
        live: Option<usize>,
    }

    /// A replayable scheduler state.
    pub struct Replay {
        cfg: Config,
        clock: InjectedClock,
        trace: TickTrace,
        tick: u64,
        lanes: Vec<Lane>,
        seqs: Vec<Seq>,
        /// Sequences to admit before a tick, oldest first.
        pending: VecDeque<(u64, u64, Vec<u32>)>,
        share_clock: ShareClock,
    }

    /// The replay models no lane memory and no adoption: a lane is always backed and nothing is
    /// copied, so [together] decides from the prompts alone.
    impl TogetherHost for Replay {
        type Error = std::convert::Infallible;

        fn order(&self) -> Vec<(usize, usize)> {
            self.prefill_order()
        }

        fn adopt(&mut self, _index: usize) -> Result<(), Self::Error> {
            Ok(())
        }

        fn whole(&self, index: usize, budget: usize) -> Option<usize> {
            let seq = &self.seqs[index];
            let (Phase::Prefill { target, bulk: true }, Some(_)) = (seq.phase, seq.lane) else {
                return None;
            };
            let left = target - seq.pos;
            (!seq.done
                && whole_chunk_fits(
                    left,
                    budget,
                    self.cfg.decoder_skip,
                    self.cfg.decoder_warm,
                    self.cfg.rows_max,
                ))
            .then_some(left)
        }

        fn shared(&self, lead: usize, other: usize) -> usize {
            common_prefix(&self.seqs[lead].tokens, &[], &self.seqs[other].tokens, &[])
        }

        fn pos(&self, index: usize) -> usize {
            self.seqs[index].pos
        }

        fn back(&mut self, _index: usize) -> Result<bool, Self::Error> {
            Ok(true)
        }
    }

    impl TickHost for Replay {
        fn decoding(&self) -> bool {
            Replay::decoding(self)
        }

        fn left(&self, index: usize) -> usize {
            match self.seqs[index].phase {
                Phase::Prefill { target, .. } => target.saturating_sub(self.seqs[index].pos),
                Phase::Waiting | Phase::Decode => 0,
            }
        }

        fn budget(&self, decoding: bool) -> usize {
            bulk_budget(&self.cfg.tick_rows(), self.cfg.bulk_cap, decoding).0
        }

        fn ways(&self) -> usize {
            self.cfg.bulk_ways()
        }

        fn prefill_together(&mut self, picked: &[usize]) -> Result<usize, Self::Error> {
            Ok(Replay::prefill_together(self, picked))
        }

        fn prefill_one(&mut self, index: usize, _decoding: bool) -> Result<usize, Self::Error> {
            Ok(self.prefill(index).unwrap_or(0))
        }
    }

    impl Replay {
        /// A replay over `cfg`.
        #[must_use]
        pub fn new(cfg: Config) -> Self {
            Self {
                lanes: (0..cfg.lanes).map(|_| Lane::default()).collect(),
                cfg,
                clock: InjectedClock::new(0),
                trace: TickTrace::new(),
                tick: 0,
                seqs: Vec::new(),
                pending: VecDeque::new(),
                share_clock: ShareClock::default(),
            }
        }

        /// Admits `tokens` as sequence `id` before the next tick; `prompt_len` is how many of
        /// them are the prompt.
        pub fn admit(&mut self, id: u64, tokens: Vec<u32>, prompt_len: usize) {
            self.pending.push_back((id, prompt_len as u64, tokens));
        }

        /// Ends sequence `id` before the next tick.
        pub fn finish(&mut self, id: u64) {
            if let Some(index) = self.seqs.iter().position(|seq| seq.id == id) {
                self.seqs[index].done = true;
                let decoding = self.seqs[index].phase == Phase::Decode;
                if let Some(lane) = self.seqs[index].lane.take() {
                    self.lanes[lane].seq = None;
                    self.lanes[lane].used = self.tick;
                    let held = self.lanes[lane].resident.len();
                    self.lanes[lane].live = self
                        .cfg
                        .save_step
                        .filter(|&step| decoding && step > 0 && held.is_multiple_of(step))
                        .map(|_| held);
                }
            }
        }

        /// The decisions recorded so far.
        #[must_use]
        pub fn trace(&self) -> &TickTrace {
            &self.trace
        }

        fn decoding(&self) -> bool {
            self.seqs
                .iter()
                .any(|seq| !seq.done && seq.phase == Phase::Decode)
        }

        fn prefill_order(&self) -> Vec<(usize, usize)> {
            prefill_order(
                self.seqs
                    .iter()
                    .enumerate()
                    .filter_map(|(index, seq)| match seq.phase {
                        Phase::Prefill { target, .. } if !seq.done => {
                            Some((target.saturating_sub(seq.pos), index))
                        }
                        _ => None,
                    }),
            )
        }

        /// Runs one tick whose whole cost is `cost_ms` (the injected clock advances by it).
        pub fn tick(&mut self, cost_ms: u64) {
            self.tick += 1;
            self.clock.advance(cost_ms);
            while let Some((id, prompt_len, tokens)) = self.pending.pop_front() {
                self.seqs.push(Seq {
                    id,
                    prompt_len: prompt_len as usize,
                    tokens,
                    lane: None,
                    pos: 0,
                    phase: Phase::Waiting,
                    admitted_ms: self.clock.now_ms(),
                    done: false,
                    saved: false,
                });
            }
            self.place();
            let decoding = self.decoding();
            let order = self.prefill_order();
            let now = self.clock.now_ms();
            let hold = self.share_clock.hold(
                &self.cfg.share,
                &order,
                |index| (now - self.seqs[index].admitted_ms) as f64,
                decoding,
            );
            self.trace
                .record(self.tick, self.clock.now_ms(), Decision::Hold { hold });
            let decoding_before = self.decoding();
            let long_chunk = match tick_prefill(self, hold) {
                Ok(long_chunk) => long_chunk,
                Err(never) => match never {},
            };
            if !first_token_tick(decoding_before, self.decoding()) {
                self.decode();
            }
            self.share_clock.settle(long_chunk, cost_ms as f64);
            self.seqs.retain(|seq| !seq.done);
        }

        fn place(&mut self) {
            loop {
                let Some(index) = self
                    .seqs
                    .iter()
                    .position(|seq| !seq.done && seq.phase == Phase::Waiting)
                else {
                    return;
                };
                let target = self.seqs[index].target();
                let wanted_len = target;
                let free = (0..self.lanes.len()).filter(|&lane| self.lanes[lane].seq.is_none());
                let chosen = pick_lane(free.map(|lane| {
                    let held = &self.lanes[lane];
                    let raw_shared = if self.cfg.reuse {
                        let wanted = &self.seqs[index].tokens[..wanted_len];
                        common_prefix(&held.resident, &held.spans, wanted, &[])
                    } else {
                        0
                    };
                    LaneCandidate {
                        lane,
                        shared: reusable_shared(
                            raw_shared,
                            held.resident.len(),
                            self.cfg.prefix_reuse_min_rows,
                        ),
                        used: held.used,
                    }
                }));
                let Some(candidate) = chosen else {
                    return;
                };
                let (lane, shared) = (candidate.lane, candidate.shared);
                let cap = if self.seqs[index].emitted() == 0 {
                    target - 1
                } else {
                    target
                };
                let mut start = shared.min(cap);
                if self.cfg.decoder_skip {
                    start = decoder_resume(
                        self.lanes[lane].skip_end,
                        start,
                        target,
                        self.cfg.decoder_warm,
                    );
                }
                if self.cfg.save_step.is_some() {
                    start = recurrent_start(start, self.lanes[lane].point, self.lanes[lane].live);
                    if start == 0 {
                        self.lanes[lane].point = None;
                    }
                }
                self.lanes[lane].live = None;
                let saved = self.cfg.save_step.is_some()
                    && saves_at_start(start, target, SAVE_AT_START_ROWS);
                if saved {
                    self.lanes[lane].point = Some(start);
                }
                self.seqs[index].saved = saved;
                let bulk = bulk_from(
                    target,
                    start,
                    self.cfg.bulk_cap.is_some(),
                    self.cfg.exchange,
                    false,
                    self.cfg.chunk_min,
                );
                let seq = &mut self.seqs[index];
                let id = seq.id;
                seq.lane = Some(lane);
                seq.pos = start;
                seq.phase = if start == target {
                    Phase::Decode
                } else {
                    Phase::Prefill { target, bulk }
                };
                let used = self.tick;
                let lane_state = &mut self.lanes[lane];
                lane_state.seq = Some(id);
                lane_state.used = used;
                lane_state.resident.truncate(start);
                lane_state.spans.retain(|span| span.start < start);
                self.trace.record(
                    self.tick,
                    self.clock.now_ms(),
                    Decision::Place {
                        seq: id,
                        lane,
                        shared,
                        start,
                        target,
                        bulk,
                    },
                );
            }
        }

        fn prefill(&mut self, index: usize) -> Option<usize> {
            let Phase::Prefill { target, bulk } = self.seqs[index].phase else {
                return None;
            };
            let from = self.seqs[index].pos;
            let lane = self.seqs[index].lane?;
            let id = self.seqs[index].id;
            let save = self
                .cfg
                .save_step
                .filter(|_| !self.seqs[index].saved)
                .and_then(|step| save_point(target, step, self.cfg.rows_max));
            let mut ran = 0;
            if bulk {
                let cap = self.cfg.bulk_cap;
                let decoding = self.decoding();
                let (budget, most) = bulk_budget(&self.cfg.tick_rows(), cap, decoding);
                // Several chunks at once only with nothing decoding: a tick with decoders runs
                // one short chunk.
                let ways = if decoding { 1 } else { self.cfg.bulk_ways() };
                let split = self.cfg.decoder_skip.then_some(self.cfg.decoder_warm);
                let chunks = tick_chunks(
                    from,
                    target,
                    budget,
                    most,
                    split,
                    ways,
                    self.cfg.rows_max,
                    |_, _| None,
                );
                for (p, rows) in chunks {
                    // A recurrent stack's chunk ends at its save point (one way: no chunk follows).
                    let rows = rows.min(save_cut(p, target, save) - p);
                    self.trace.record(
                        self.tick,
                        self.clock.now_ms(),
                        Decision::Prefill {
                            seq: id,
                            from: p,
                            rows,
                            target,
                            bulk: true,
                        },
                    );
                    self.lanes[lane].skip_end = skip_end_after(
                        self.lanes[lane].skip_end,
                        p,
                        rows,
                        !self.cfg.decoder_skip
                            || runs_decoder(p, rows, target, self.cfg.decoder_warm),
                    );
                    ran += rows;
                    if Some(p + rows) == save {
                        self.lanes[lane].point = save;
                    }
                }
            } else {
                let steps = tick_rows(
                    &self.cfg.tick_rows(),
                    self.cfg.bulk_cap,
                    false,
                    self.decoding(),
                )
                .div_ceil(self.cfg.rows_max);
                let mut p = from;
                for _ in 0..steps {
                    if p == target {
                        break;
                    }
                    let n = self.cfg.rows_max.min(save_cut(p, target, save) - p);
                    self.trace.record(
                        self.tick,
                        self.clock.now_ms(),
                        Decision::Prefill {
                            seq: id,
                            from: p,
                            rows: n,
                            target,
                            bulk: false,
                        },
                    );
                    self.lanes[lane].skip_end = skip_end_after(
                        self.lanes[lane].skip_end,
                        p,
                        n,
                        !self.cfg.decoder_skip || runs_decoder(p, n, target, self.cfg.decoder_warm),
                    );
                    p += n;
                    ran += n;
                    if Some(p) == save {
                        self.lanes[lane].point = save;
                    }
                }
                self.seqs[index].pos = p;
            }
            if bulk {
                let end = from + ran;
                self.seqs[index].pos = end;
                self.lanes[lane]
                    .resident
                    .extend_from_slice(&self.seqs[index].tokens[from..end]);
            }
            if self.seqs[index].pos >= target {
                self.seqs[index].phase = Phase::Decode;
            }
            Some(ran)
        }

        /// The rests of the `picked` sequences ([together]) as one tick: each one's rest a
        /// whole chunk on its own lane.
        fn prefill_together(&mut self, picked: &[usize]) -> usize {
            let mut ran = 0;
            for &index in picked {
                let Phase::Prefill { target, .. } = self.seqs[index].phase else {
                    continue;
                };
                let Some(lane) = self.seqs[index].lane else {
                    continue;
                };
                let from = self.seqs[index].pos;
                let rows = target - from;
                let id = self.seqs[index].id;
                self.trace.record(
                    self.tick,
                    self.clock.now_ms(),
                    Decision::Prefill {
                        seq: id,
                        from,
                        rows,
                        target,
                        bulk: true,
                    },
                );
                self.lanes[lane].skip_end = skip_end_after(
                    self.lanes[lane].skip_end,
                    from,
                    rows,
                    !self.cfg.decoder_skip
                        || runs_decoder(from, rows, target, self.cfg.decoder_warm),
                );
                self.seqs[index].pos = target;
                self.lanes[lane]
                    .resident
                    .extend_from_slice(&self.seqs[index].tokens[from..target]);
                self.seqs[index].phase = Phase::Decode;
                ran += rows;
            }
            ran
        }

        fn decode(&mut self) -> usize {
            let indices: Vec<usize> = self
                .seqs
                .iter()
                .enumerate()
                .filter(|(_, seq)| !seq.done && seq.phase == Phase::Decode)
                .map(|(index, _)| index)
                .collect();
            let plan = decode_plan(
                indices.len(),
                false,
                self.cfg.batch_spec,
                self.cfg.exchange,
                self.cfg.rows_max,
            );
            match plan {
                DecodePlan::None => 0,
                DecodePlan::Spec => {
                    let policy = DepthPolicy::adaptive(
                        self.cfg.k,
                        StepCost {
                            step_ms: 27.0,
                            row_ms: 4.0,
                            prior_tokens_per_ms: 0.06,
                        },
                    );
                    let probs: Vec<f32> = (0..self.cfg.k)
                        .map(|i| [0.9f32, 0.7, 0.5, 0.3, 0.1].get(i).copied().unwrap_or(0.1))
                        .collect();
                    let depth = policy.depth(&probs);
                    self.trace.record(
                        self.tick,
                        self.clock.now_ms(),
                        Decision::Decode {
                            seqs: 1,
                            rows: 1 + depth,
                            plan: "spec",
                        },
                    );
                    1 + depth
                }
                DecodePlan::Plain { groups } => {
                    self.trace.record(
                        self.tick,
                        self.clock.now_ms(),
                        Decision::Decode {
                            seqs: indices.len(),
                            rows: indices.len(),
                            plan: "plain",
                        },
                    );
                    let _ = groups;
                    indices.len()
                }
                DecodePlan::Shared => {
                    let policy = DepthPolicy::adaptive(
                        self.cfg.k,
                        StepCost {
                            step_ms: 27.0,
                            row_ms: 4.0,
                            prior_tokens_per_ms: 0.06,
                        },
                    );
                    let chains: Vec<Vec<f64>> = indices
                        .iter()
                        .enumerate()
                        .map(|(at, _)| {
                            let probs: Vec<f32> = (0..self.cfg.k)
                                .map(|i| {
                                    [0.95f32, 0.8, 0.6, 0.4, 0.2]
                                        .get((i + at) % 5)
                                        .copied()
                                        .unwrap_or(0.2)
                                })
                                .collect();
                            policy.chain(&probs)
                        })
                        .collect();
                    let budget = self.cfg.rows_max - indices.len();
                    let depths =
                        share_rows(&chains, budget, self.cfg.share_floor, &band(self.cfg.model));
                    let rows = indices.len() + depths.iter().sum::<usize>();
                    self.trace.record(
                        self.tick,
                        self.clock.now_ms(),
                        Decision::Decode {
                            seqs: indices.len(),
                            rows,
                            plan: "shared",
                        },
                    );
                    rows
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_long_prompt_s_chunk_restarts_the_decoders_share() {
        assert_eq!(long_chunk(30_000, 2_048), Some(2_048));
        // A short rest is not a long chunk, and neither is a tick that ran nothing.
        assert_eq!(long_chunk(SHARE_MIN_ROWS, 2_048), None);
        assert_eq!(long_chunk(2_000, 2_000), None);
        assert_eq!(long_chunk(30_000, 0), None);
    }

    #[test]
    fn one_rows_state_runs_bulk_rows_chunk() {
        for (p, target) in [(0, 30_000), (28_000, 30_000), (0, 100), (4_096, 8_192)] {
            let chunks = tick_chunks(p, target, 4_096, 4_096, Some(2_541), 1, 64, |_, _| None);
            assert_eq!(
                chunks,
                vec![(p, bulk_rows(target - p, 4_096, 4_096, None, 64))]
            );
        }
    }

    #[test]
    fn a_tick_runs_a_chunk_a_rows_state_and_splits_the_decoder_s_rows_off() {
        // A long way from the end: three whole chunks, one a state.
        assert_eq!(
            tick_chunks(0, 30_000, 4_096, 4_096, Some(2_541), 3, 64, |_, _| None),
            vec![(0, 4_096), (4_096, 4_096), (8_192, 4_096)]
        );
        // Near the end the rows before the decoder's take one chunk and the decoder's the next.
        assert_eq!(
            tick_chunks(18_432, 25_000, 4_096, 4_096, Some(2_541), 3, 64, |_, _| {
                None
            }),
            vec![(18_432, 4_027), (22_459, 2_541)]
        );
        // A rest of one chunk is one chunk, and a tail of at most R_MAX rows gets none of its own.
        assert_eq!(
            tick_chunks(0, 2_000, 4_096, 4_096, Some(2_541), 3, 64, |_, _| None),
            vec![(0, 2_000)]
        );
        assert_eq!(
            tick_chunks(0, 4_096 + 64, 4_096, 4_096, None, 3, 64, |_, _| None),
            vec![(0, 4_096)]
        );
        // A chunk whose reads are in flight keeps the rows they were submitted for.
        assert_eq!(
            tick_chunks(0, 30_000, 4_096, 4_096, Some(2_541), 3, 64, |slot, at| {
                (slot == 0 && at == 0).then_some(2_048)
            }),
            vec![(0, 2_048), (2_048, 4_096), (6_144, 4_096)]
        );
    }

    /// A [TogetherHost] over a list of prompts: (position, target, tokens), every lane backed
    /// unless named in `unbacked`.
    struct Prompts {
        seqs: Vec<(usize, usize, Vec<u32>)>,
        unbacked: Vec<usize>,
        adopted: Vec<usize>,
    }

    impl TogetherHost for Prompts {
        type Error = std::convert::Infallible;

        fn order(&self) -> Vec<(usize, usize)> {
            prefill_order(
                self.seqs
                    .iter()
                    .enumerate()
                    .map(|(index, (pos, target, _))| (target - pos, index)),
            )
        }

        fn adopt(&mut self, index: usize) -> Result<(), Self::Error> {
            self.adopted.push(index);
            Ok(())
        }

        fn whole(&self, index: usize, budget: usize) -> Option<usize> {
            let (pos, target, _) = &self.seqs[index];
            let left = target - pos;
            whole_chunk_fits(left, budget, true, 2_541, 64).then_some(left)
        }

        fn shared(&self, lead: usize, other: usize) -> usize {
            common_prefix(&self.seqs[lead].2, &[], &self.seqs[other].2, &[])
        }

        fn pos(&self, index: usize) -> usize {
            self.seqs[index].0
        }

        fn back(&mut self, index: usize) -> Result<bool, Self::Error> {
            Ok(!self.unbacked.contains(&index))
        }
    }

    fn prompt(seed: u32, len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| seed * 100_000 + i).collect()
    }

    fn picked(host: &mut Prompts, index: usize, ways: usize, decoding: bool) -> Vec<usize> {
        let budget = if decoding { 2_048 } else { 4_096 };
        match together(host, index, ways, budget, decoding) {
            Ok(picked) => picked,
            Err(never) => match never {},
        }
    }

    #[test]
    fn short_rests_end_together_a_rows_state_each() {
        let mut host = Prompts {
            seqs: vec![
                (0, 1_500, prompt(1, 1_500)),
                (0, 900, prompt(2, 900)),
                (0, 1_800, prompt(3, 1_800)),
                (0, 2_000, prompt(4, 2_000)),
            ],
            unbacked: Vec::new(),
            adopted: Vec::new(),
        };
        // The fewest rows left leads; the next two in prefill order join; a fourth has no state.
        assert_eq!(picked(&mut host, 1, 3, false), vec![1, 0, 2]);
        // Every sequence looked at had its copy first, in prefill order.
        assert_eq!(host.adopted, vec![0, 2]);
        // One rows state runs one prompt, and so does a host that passes one way.
        assert_eq!(picked(&mut host, 1, 1, false), vec![1]);
        // Beside decoders the rows in all are one busy chunk's: 900 + 1,500 is over 2,048.
        assert_eq!(picked(&mut host, 1, 3, true), vec![1]);
        host.seqs[0] = (0, 1_000, prompt(1, 1_000));
        assert_eq!(picked(&mut host, 1, 3, true), vec![1, 0]);
    }

    #[test]
    fn a_rest_that_is_not_one_chunk_does_not_join_and_does_not_lead() {
        let mut host = Prompts {
            seqs: vec![
                (0, 900, prompt(1, 900)),
                (0, 30_000, prompt(2, 30_000)),
                (0, 40, prompt(3, 40)),
                (0, 1_200, prompt(4, 1_200)),
            ],
            unbacked: Vec::new(),
            adopted: Vec::new(),
        };
        // A rest of at most R_MAX rows takes the exact rows, alone.
        assert_eq!(picked(&mut host, 2, 3, false), vec![2]);
        assert!(host.adopted.is_empty());
        // The long prompt is skipped, not a stop: the one after it still joins.
        assert_eq!(picked(&mut host, 0, 3, false), vec![0, 2 + 1]);
        // A lead whose lane cannot be backed runs alone, and so the tick is its own.
        host.unbacked = vec![0];
        assert_eq!(picked(&mut host, 0, 3, false), vec![0]);
        // One that cannot be backed is passed over for the next.
        host.unbacked = vec![3];
        host.seqs.push((0, 1_300, prompt(5, 1_300)));
        assert_eq!(picked(&mut host, 0, 3, false), vec![0, 4]);
    }

    #[test]
    fn a_prompt_that_would_copy_from_a_picked_one_waits_for_it() {
        let lead = prompt(1, 1_000);
        let mut follower = lead.clone();
        follower.extend(prompt(2, 400));
        let mut host = Prompts {
            seqs: vec![(0, 1_000, lead), (0, 1_400, follower)],
            unbacked: Vec::new(),
            adopted: Vec::new(),
        };
        // 1,000 shared rows are over half of its 1,400: it waits, and copies them next tick.
        assert_eq!(picked(&mut host, 0, 3, false), vec![0]);
        assert!(waits_for_lead(1_000, 0, 1_400));
        // Sharing less than half its rest (or under ADOPT_MIN), it runs beside the lead.
        assert!(!waits_for_lead(600, 0, 1_400));
        assert!(!waits_for_lead(ADOPT_MIN - 1, 0, 100));
        host.seqs[1].2[600] = 7;
        assert_eq!(picked(&mut host, 0, 3, false), vec![0, 1]);
    }

    #[test]
    fn the_queue_takes_the_longest_prefix_then_the_least_recent_lane() {
        let lanes = [
            LaneCandidate {
                lane: 0,
                shared: 10,
                used: 2,
            },
            LaneCandidate {
                lane: 1,
                shared: 20,
                used: 9,
            },
            LaneCandidate {
                lane: 2,
                shared: 20,
                used: 4,
            },
        ];
        assert_eq!(pick_lane(lanes).map(|lane| lane.lane), Some(2));
        let empty: [LaneCandidate; 0] = [];
        assert_eq!(pick_lane(empty), None);
    }

    #[test]
    fn a_short_match_does_not_spend_a_long_prefix() {
        assert_eq!(reusable_shared(255, 1200, PREFIX_REUSE_MIN_ROWS), 0);
        assert_eq!(reusable_shared(256, 1200, PREFIX_REUSE_MIN_ROWS), 256);
        assert_eq!(reusable_shared(255, 255, PREFIX_REUSE_MIN_ROWS), 255);
    }

    /// A free lane that holds ids `0..rows` and resumes anywhere.
    fn held_lane(rows: u32) -> HeldLane {
        HeldLane {
            ids: (0..rows).collect(),
            rows: rows as usize,
            free: true,
            ..HeldLane::default()
        }
    }

    /// A prompt that shares ids `0..shared` with [held_lane]'s and goes on to `target`.
    fn sharing(shared: u32, target: u32) -> Vec<u32> {
        (0..shared)
            .chain(10_000 + shared..10_000 + target)
            .collect()
    }

    fn spared(lanes: &[HeldLane], copies: bool, prompt: &[u32]) -> usize {
        LaneTable {
            lanes: lanes.to_vec(),
            min_rows: 0,
            copies,
        }
        .held(prompt)
    }

    #[test]
    fn a_lane_spares_a_prompt_what_the_prompt_resumes_past() {
        let mut lane = held_lane(1_000);
        let one =
            |lane: &HeldLane, prompt: &[u32]| spared(std::slice::from_ref(lane), true, prompt);
        assert_eq!(one(&lane, &sharing(1_000, 1_400)), 1_000);
        assert_eq!(one(&lane, &sharing(0, 400)), 0);
        assert_eq!(one(&lane, &[]), 0);
        // The last row runs whatever the lane holds, and a prompt resumes at a multiple of the step.
        assert_eq!(one(&lane, &sharing(1_000, 1_000)), 999);
        lane.resume.step = 2;
        assert_eq!(one(&lane, &sharing(1_000, 1_000)), 998);
        assert_eq!(one(&lane, &sharing(777, 1_400)), 776);

        // Rows the prompt before skipped the decoder layers for: this one's last rows need them.
        lane.resume.decoder = Some((900, 200));
        assert_eq!(one(&lane, &sharing(1_000, 1_400)), 1_000);
        assert_eq!(one(&lane, &sharing(1_000, 1_100)), 900);

        // Window rings that slid past the start: the lane is started over, whatever it shares.
        lane.resume = LaneResume {
            step: 2,
            floor: 800,
            window: 300,
            ..LaneResume::default()
        };
        assert_eq!(one(&lane, &sharing(1_000, 1_400)), 0);
        lane.resume.floor = 700;
        assert_eq!(one(&lane, &sharing(1_000, 1_400)), 1_000);
        assert_eq!(one(&lane, &sharing(900, 1_400)), 0);

        // A recurrent state goes on from the points it was kept at and from no other.
        lane.resume = LaneResume {
            recurrent: Some((Some(600), Some(1_000))),
            ..LaneResume::default()
        };
        assert_eq!(one(&lane, &sharing(1_000, 1_400)), 1_000);
        assert_eq!(one(&lane, &sharing(990, 1_400)), 600);
        assert_eq!(one(&lane, &sharing(500, 1_400)), 0);
    }

    #[test]
    fn a_prompt_counts_the_lane_it_is_placed_on_and_what_a_copy_gives() {
        let prompt = sharing(1_000, 1_400);
        // A running lane counts for the rows it has by now, and only where lanes are copied.
        let mut running = held_lane(1_000);
        running.free = false;
        running.rows = 500;
        assert_eq!(spared(&[running.clone()], true, &prompt), 500);
        assert_eq!(spared(&[running.clone()], false, &prompt), 0);
        let own = held_lane(300);
        assert_eq!(spared(&[own.clone(), running.clone()], false, &prompt), 300);
        assert_eq!(spared(&[own.clone(), running.clone()], true, &prompt), 500);
        // A copy is made for [ADOPT_MIN] rows and no fewer.
        running.rows = 300 + ADOPT_MIN - 1;
        assert_eq!(spared(&[own.clone(), running.clone()], true, &prompt), 300);
        running.rows += 1;
        assert_eq!(
            spared(&[own.clone(), running.clone()], true, &prompt),
            300 + ADOPT_MIN
        );

        // Nothing is copied from a lane whose rings slid past the start. The lane it is placed
        // on may have slid: that one is started over, and the copy goes onto it.
        running.rows = 1_000;
        running.resume.floor = 900;
        running.resume.window = 300;
        assert_eq!(spared(&[own.clone(), running.clone()], true, &prompt), 300);
        running.resume.floor = 0;
        let mut slid = own.clone();
        slid.resume.floor = 200;
        slid.resume.window = 300;
        assert_eq!(spared(&[slid.clone()], true, &prompt), 0);
        assert_eq!(spared(&[slid, running.clone()], true, &prompt), 1_000);
        // The live recurrent state stays with the lane that ran it.
        running.resume = LaneResume {
            recurrent: Some((Some(700), Some(1_000))),
            ..LaneResume::default()
        };
        assert_eq!(spared(&[own, running], true, &prompt), 700);
    }

    #[test]
    fn a_match_too_short_to_spend_a_lane_on_spares_a_prompt_nothing() {
        let table = LaneTable {
            lanes: vec![held_lane(1_200)],
            min_rows: PREFIX_REUSE_MIN_ROWS,
            copies: false,
        };
        assert_eq!(table.held(&sharing(255, 1_400)), 0);
        assert_eq!(table.held(&sharing(256, 1_400)), 256);
        assert_eq!(LaneTable::default().held(&sharing(256, 1_400)), 0);
    }

    #[test]
    fn the_decode_plan_keeps_the_schedulers_order() {
        assert_eq!(decode_plan(0, false, Some(0.2), true, 64), DecodePlan::None);
        assert_eq!(decode_plan(1, false, Some(0.2), true, 64), DecodePlan::Spec);
        assert_eq!(
            decode_plan(2, false, Some(0.2), true, 64),
            DecodePlan::Shared
        );
        assert_eq!(
            decode_plan(33, false, Some(0.2), true, 64),
            DecodePlan::Plain { groups: 1 }
        );
        assert_eq!(
            decode_plan(2, true, Some(0.2), true, 64),
            DecodePlan::Plain { groups: 1 }
        );
        assert_eq!(
            decode_plan(2, false, None, true, 64),
            DecodePlan::Plain { groups: 1 }
        );
        assert_eq!(
            decode_plan(2, false, Some(0.2), false, 64),
            DecodePlan::Plain { groups: 1 }
        );
    }

    #[test]
    fn a_trace_sink_takes_the_clock_it_is_given_and_writes_what_it_recorded() {
        let path = std::env::temp_dir().join(format!(
            "sparkflash-tick-trace-{}-{}.txt",
            std::process::id(),
            0
        ));
        let mut sink = TraceSink::new(&path, Box::new(InjectedClock::new(100)));
        sink.record(7, Decision::Hold { hold: true });
        sink.record(
            8,
            Decision::Place {
                seq: 1,
                lane: 2,
                shared: 3,
                start: 4,
                target: 5,
                bulk: true,
            },
        );
        let entries = sink.trace().entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].tick, 7);
        // The clock is the injected one, not the host's wall time.
        assert_eq!(entries[0].clock_ms, 100);
        assert_eq!(entries[1].clock_ms, 100);
        sink.flush();
        let written = std::fs::read_to_string(&path).expect("the sink wrote its file");
        assert_eq!(written, sink.trace().render());
        assert!(written.contains("t=7 clock=100 hold 1"));
        assert!(
            written
                .contains("t=8 clock=100 place seq=1 lane=2 shared=3 start=4 target=5 path=bulk")
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_share_holds_the_chunk_until_the_decoders_have_had_their_time() {
        let share = DecodeShare::new(0.5, 200_000.0);
        let order = [(20_000, 0), (4_000, 1)];
        let ages = |_| 0.0;
        // The first chunk sets the per-row cost; until half a chunk's time has gone to the
        // decoders, a long prompt waits.
        assert!(hold_prefill(
            &share, &order, ages, true, 0.1, 2_000.0, 1_900.0
        ));
        assert!(!hold_prefill(
            &share, &order, ages, true, 0.1, 2_000.0, 2_100.0
        ));
        // A prompt that fits the share floor never waits, and neither does a tick with no
        // decoder.
        assert!(!hold_prefill(
            &share,
            &[(SHARE_MIN_ROWS, 0)],
            ages,
            true,
            0.1,
            2_000.0,
            0.0
        ));
        assert!(!hold_prefill(
            &share, &order, ages, false, 0.1, 2_000.0, 0.0
        ));
    }
}
