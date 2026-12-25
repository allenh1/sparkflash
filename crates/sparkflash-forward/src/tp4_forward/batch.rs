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

//! Several sequences on the device at once: the scheduler behind [`super::spec::serve`] and
//! [`super::spec::generate`].
//!
//! A running sequence holds a lane (super::lanes: its own position-addressed history; without lanes
//! the run has one, the single sequence's allocation). The scheduler works in ticks, and every rank
//! runs the same ticks on the same decisions (the link's admissions and cancellations), so every
//! rank launches the same collectives. A tick:
//!
//! 1. gives free lanes to waiting sequences, oldest first; a sequence resumes from the longest
//!    prefix of its tokens a free lane still holds (an agent's turns resend the conversation);
//! 2. runs one prefill chunk of the sequence with the fewest rows left to prefill (an agent's
//!    cached turn does not wait behind a cold prompt): a whole bulk chunk when no sequence decodes,
//!    else SPARKFLASH_PREFILL_CHUNK_BUSY rows (or SPARKFLASH_PREFILL_EXACT_BUSY exact steps), so a
//!    new request does not stall the running ones for its whole prompt. Before its chunk it copies
//!    the state of the positions another lane holds more of than its own, so sequences admitted
//!    together with one system prompt prefill it once. A long prompt's chunks leave the decoders
//!    some ticks of their own in between ([`DecodeShare`]). Chunks that end before the prompt's
//!    last [`decoder_warm`] rows run only the encoder layers: the decoder layers keep nothing of
//!    their own but a window, which rebuilds over those last rows, so the logits, the drafter's
//!    seeds and the windows decode reads are the full run's. A lane holding such skipped rows
//!    resumes past them only where its windows are whole, else backs up into the new prompt's
//!    last [`decoder_warm`] rows (SPARKFLASH_PREFILL_DECODER_SKIP=0 runs every layer);
//! 3. runs one decode step over every decoding sequence. A lone sequence takes the speculative
//!    step (draft, verify, accept); up to thirty-two (R_MAX / 2) take one speculative step together
//!    (each drafts, in passes of up to sixteen, and the step's R_MAX rows go to the anchors and then
//!    to the drafts most likely accepted); more take one plain rows step together, one row each
//!    (R_MAX rows per step). Every
//!    row is under its own sampler at its own position. Every rows-step row is computed as if
//!    alone (bit-identical to M = 1 on the exact path) and the sampler's noise is a function of
//!    (seed, position, id), so a sequence emits the same tokens whatever it shares the device
//!    with.
//!
//! Lanes are backed as they grow. When the budget cannot back a step, free lanes give their memory
//! back (least recently used first), then the newest running sequence is preempted: it gives up its
//! lane and waits again, and recomputes its tokens when it gets one.
//!
//! A prompt's image spans (super::vision) are held as [`HASH_SENTINEL`] tokens, the reference's
//! Engram mask: no n-gram reads through them. Their embedding uploads carry the placeholder id,
//! and a lane's prefix is shared only up to the first image span the two prompts do not hold alike
//! (the same place, grid and canvas key).

use super::draft::{self, AnchorRow, DraftBlock, DraftState};
use super::lanes::{NO_LANE, SLIDE_STEP, Seg};
use super::rows::{R_MAX, RowsState};
use super::sample::Sampler;
use super::spec::{
    ENGRAM_AHEAD_THREADS, EngramGather, GatherTask, Keepalive, Reads, SpecInputs, SpecOutcome,
    Staging, bulk_min, cut_step, depth_policy, gather_rows,
};
use super::*;
use crate::device_link::{DeviceFinish, DeviceJob};
use sparkflash_api::VisionImage;
use sparkflash_engine::forward::engram::HASH_SENTINEL;
use sparkflash_kernels::cuda_driver::HostMapped;
use sparkflash_model::copies::{
    COPY_COST, COPY_MOST, COPY_SHARE_GROWTH, Copies, Copy, CopyOdds, CopyParts, Pace, Plan, beside,
    settled,
};
use sparkflash_model::speculation::{
    DepthPolicy, ECHO_DRAFT_MS, ECHO_FIRST, ECHO_MOST, ECHO_SHARE_GROWTH, Echo, Echoes,
    GlobalEchoes, Openings, StepCost,
};
use sparkflash_model::state::state_ids;
use sparkflash_model::vision::ImageSpan;
use sparkflash_runtime::tick::{
    ADOPT_MIN, Decision, DecodePlan, DecodeShare, HeldLane, LaneCandidate, LaneResume, LaneTable,
    QUEUE, SAVE_AT_START_ROWS, ShareClock, TickHost, TickRows, TogetherHost, TraceSink, WallClock,
    bulk_budget, bulk_from, bulk_rows, common_prefix, decode_plan, decoder_resume,
    first_token_tick, pick_lane, prefill_order, prompt_point, recurrent_start, reusable_shared,
    runs_decoder, save_cut, save_point, saves_at_start, skip_end_after, slid_past, tick_prefill,
    tick_rows, whole_chunk_fits,
};
use std::sync::Arc;
use std::time::Instant;

/// A drafted block: its draft ids and the drafter's probability of each.
type Drafted = (Vec<u32>, Vec<f32>);

/// A verify step's rows, its segments and each row's pick with its probability.
type Verified = (usize, Vec<Seg>, Vec<(u32, f32)>);

mod keep;
mod walk;

use keep::{GroupKeep, KeepCall, LaneView};

/// What a tick sends through rank 0's link before its own device work has ended.
pub(super) trait Under {
    /// The next tick's room and hold, once the decode step's device work is queued
    /// ([`crate::device_link::DeviceLink::ahead`]).
    ///
    /// # Errors
    /// The link's.
    fn ahead(&mut self, room: usize, hold: bool) -> Result<(), String>;

    /// Sequence `seq`'s first token (and its scored row, if it is scored), sampled by its
    /// prompt's last row, before the tick's decode step for the other sequences: the step would
    /// hold it back for its whole time. False when the link does not take it; the tick then
    /// returns it with its other emissions.
    fn first(&mut self, seq: u64, tokens: &[u32], scores: &[Vec<f32>]) -> bool;
}

/// A tick's link to rank 0 ([Under]).
pub(super) type Ahead<'a> = &'a mut dyn Under;

/// No link: a scheduler run by itself (the warm-up, one request alone) sends nothing ahead and
/// reads every token from its ticks' emissions.
pub(super) struct NoLink;

impl Under for NoLink {
    fn ahead(&mut self, _room: usize, _hold: bool) -> Result<(), String> {
        Ok(())
    }

    fn first(&mut self, _seq: u64, _tokens: &[u32], _scores: &[Vec<f32>]) -> bool {
        false
    }
}

/// The emissions from `placed` on that are a prompt's first token and nothing else (tokens, not
/// an end), taken out of `out` in order: what a tick sends before its decode step
/// ([`Under::first`]). An emission that ends its sequence stays, so its outcome follows its
/// tokens.
fn first_tokens(out: &mut Vec<Emission>, placed: usize) -> Vec<Emission> {
    let (first, rest): (Vec<_>, Vec<_>) = out
        .drain(placed..)
        .partition(|emission| emission.done.is_none() && !emission.tokens.is_empty());
    out.extend(rest);
    first
}

/// A bulk prefill chunk's rows while another sequence decodes (SPARKFLASH_PREFILL_CHUNK_BUSY).
/// Every chunk reads every expert's weights (about a quarter second), so a smaller one stalls the
/// decoders more often for less prefill: 2048 rows stall them about a second at a time.
fn busy_chunk() -> usize {
    sparkflash_model::active_profile()
        .prefill
        .chunk_busy
        .unwrap_or(2048usize)
        .max(1)
}

/// Exact prefill steps (R_MAX rows each) per tick while another sequence decodes
/// (SPARKFLASH_PREFILL_EXACT_BUSY): one, R_MAX rows.
fn busy_exact_steps() -> usize {
    sparkflash_model::active_profile()
        .prefill
        .exact_busy
        .unwrap_or(1usize)
        .max(1)
}

/// The layers that run every prompt row (the plan's encoder half). They write every cache a row
/// reads past its window and the HSI pool the later layers select from, so every prompt row runs
/// them. The rest keep only their window.
pub(super) fn encoder_layers() -> usize {
    crate::plan::encoder_layers()
}

/// The prompt rows at the end that run the decoder layers (SPARKFLASH_PREFILL_DECODER_SKIP=0: every
/// row), so that the state the prompt leaves is the full run's. A decoder row whose window reaches
/// back past the first decoder row is off, and each decoder layer carries that W - 1 rows further:
/// the last layer's rows are the full run's from the decoder extent on. The drafter's window needs
/// W more of them, and a resume reads both windows behind it.
pub(super) fn decoder_warm() -> usize {
    let window = sparkflash_kernels::flash_mla_csa2_seq_launch::SWA_WINDOW;
    let decoder_layers = crate::plan::n_layers().saturating_sub(encoder_layers());
    (window - 1) * decoder_layers + window
}

/// Whether a split bulk chunk's decoder layers skip the rows the prompt's state no longer needs
/// from them ([DeviceLayer::stair_rows]): the profile's `prefill.decoder_stair` (on by default)
/// where the decoder skip is on. The rows past each layer's skip keep their values.
///
/// # Errors
/// A profile that asks for the staircase without the decoder skip, or without split seams:
/// refused by name, not ignored.
fn prefill_decoder_stair(decoder_skip: bool) -> Result<bool, String> {
    let profile = sparkflash_model::active_profile();
    let asked = profile.prefill.decoder_stair;
    if asked == Some(true) && !decoder_skip {
        return Err(
            "prefill.decoder_stair: the staircase narrows the decoder layers' rows past the \
             decoder skip, which is off (unset prefill.decoder_stair or enable the skip)"
                .to_owned(),
        );
    }
    if asked == Some(true) && profile.diagnostics.prefill_sp == Some(false) {
        return Err(
            "prefill.decoder_stair: only a split chunk's decoder layers narrow, and \
             diagnostics.prefill_sp is off (unset prefill.decoder_stair or the split)"
                .to_owned(),
        );
    }
    Ok(decoder_skip && asked.unwrap_or(true))
}

/// The rows a bulk rows state carves ahead of its staircase buffers ([DeviceLayer::stair_rows]):
/// the most any decoder layer skips, none when the staircase is off.
pub(super) fn stair_room() -> usize {
    let profile = sparkflash_model::active_profile();
    if profile.prefill.decoder_stair == Some(false)
        || profile.diagnostics.prefill_decoder_skip == Some(false)
    {
        return 0;
    }
    let window = sparkflash_kernels::flash_mla_csa2_seq_launch::SWA_WINDOW;
    let decoder_layers = crate::plan::n_layers().saturating_sub(encoder_layers());
    (window - 1) * decoder_layers.saturating_sub(1) / super::rows::STAIR_ALIGN
        * super::rows::STAIR_ALIGN
}

/// The rows from the front of a chunk of `n` rows at `p0` that decoder layer `k` skips
/// ([DeviceLayer::stair_rows]), before the split's own bound: those below the position `needed +
/// k(W - 1)` (`needed`: the prompt's end less [decoder_warm]), a whole number of
/// [super::rows::STAIR_ALIGN] steps, at most `room` and leaving more than a rows step.
pub(super) fn stair_skip(p0: usize, needed: isize, k: usize, room: usize, n: usize) -> usize {
    let align = super::rows::STAIR_ALIGN;
    let window = sparkflash_kernels::flash_mla_csa2_seq_launch::SWA_WINDOW;
    let first = needed + (k * (window - 1)) as isize - p0 as isize;
    let most = room.min(n.saturating_sub(R_MAX + 1));
    usize::try_from(first).unwrap_or(0).min(most) / align * align
}

/// The stack's first recurrent block among the decoder layers ([encoder_layers] on), if any: its
/// state is the fold of every row before it, so a prompt row that stopped after the encoder would
/// leave it wrong.
pub(super) fn recurrent_decoder_block() -> Option<usize> {
    let encoder = encoder_layers();
    super::rows::recurrent_layers()
        .iter()
        .copied()
        .find(|&layer| layer >= encoder)
}

/// Whether prompt rows before the last [decoder_warm] stop after the encoder layers: the
/// profile's `prefill_decoder_skip` (on by default) on a stack that has an encoder half, else off
/// ([decoder_skip_rule]).
///
/// # Errors
/// A profile that asks for the skip over a stack it would corrupt: refused by name, not ignored.
fn prefill_decoder_skip() -> Result<bool, String> {
    let asked = sparkflash_model::active_profile()
        .diagnostics
        .prefill_decoder_skip;
    let sources = !crate::plan::description()
        .values()
        .kv_source_layers
        .is_empty();
    decoder_skip_rule(asked, sources, recurrent_decoder_block())
}

/// The decoder skip's rule. The skip holds only for a stack split as DeepSeek's is: the layers up
/// to the last one that owns compressed keys (`sources`) write every cache a later row reads past
/// its window, and the layers after them read only their own short window beside those caches.
/// A stack with no such layer has no encoder half: every layer reads its own keys over the whole
/// prompt, so a prompt row that stopped halfway would leave the upper layers' caches unwritten
/// and every later row would attend to whatever an earlier sequence left in that memory. A
/// recurrent block among the decoder layers folds every prompt row into its state, so it rules
/// the skip out too. Off for either; asked for over either, refused by name.
fn decoder_skip_rule(
    asked: Option<bool>,
    sources: bool,
    recurrent: Option<usize>,
) -> Result<bool, String> {
    if !sources {
        return if asked == Some(true) {
            Err(
                "prefill_decoder_skip: no layer owns compressed keys, so the stack has no encoder \
                 half and every layer reads its own keys over the whole prompt: a prompt row that \
                 stopped halfway would leave the upper layers' caches unwritten (leave \
                 prefill_decoder_skip unset or false)"
                    .to_owned(),
            )
        } else {
            Ok(false)
        };
    }
    match recurrent {
        None => Ok(asked.unwrap_or(true)),
        Some(layer) if asked == Some(true) => Err(format!(
            "prefill_decoder_skip: block {layer} is a recurrent block among the decoder layers, \
             whose state folds every prompt row, so prompt rows cannot stop after the encoder \
             (leave prefill_decoder_skip unset or false)"
        )),
        Some(_) => Ok(false),
    }
}

/// The least calibrated chain probability a draft needs for a verify row of a shared speculative
/// step (SPARKFLASH_BATCH_SPEC_FLOOR); SPARKFLASH_BATCH_SPEC=0 gives several sequences the plain
/// step instead.
fn batch_spec_floor() -> Option<f64> {
    let profile = sparkflash_model::active_profile();
    if profile.speculation.batch_spec == Some(false) {
        return None;
    }
    Some(profile.speculation.batch_spec_floor.unwrap_or(0.2))
}

/// The decoders' share of the device's time while long prompts prefill
/// ([sparkflash_runtime::tick::DecodeShare]).
fn decode_share_from_env() -> DecodeShare {
    let profile = sparkflash_model::active_profile();
    DecodeShare::new(
        profile.prefill.decode_share.unwrap_or(0.5),
        profile.prefill.deadline_ms.unwrap_or(200_000.0),
    )
}

/// The trace file the live path was asked for (`SPARKFLASH_TICK_TRACE`), on rank 0 only: every
/// rank makes the same decisions, so one file is the group's. The path is created/overwritten at
/// each tick's end; an empty value or a non-rank-0 process asks for nothing.
fn trace_sink(rank: usize) -> Option<TraceSink> {
    if rank != 0 {
        return None;
    }
    let path = std::env::var_os("SPARKFLASH_TICK_TRACE")?;
    if path.is_empty() {
        return None;
    }
    Some(TraceSink::new(path, Box::new(WallClock::new())))
}

/// The modelled wall of a shared speculative step over several sequences that verify drafted rows
/// (ms): the step's rows over the measured two-band model, plus that model's per-sequence term
/// ([super::spec::SEQ_MS] unless the profile names its own). Only the ratios matter to
/// [share_rows], so a measured band moves the depth the share picks, never the step itself. The
/// share itself reads [super::spec::band]; this stays for the tests that pin the model.
#[cfg(test)]
fn multi_step_ms(seqs: usize, drafts: usize, model: super::spec::StepModel) -> f64 {
    // The step's rows are every sequence's anchor plus the drafts verified with it: the count the
    // trace's `decode R rows` records and the fit used. The per-sequence term is charged past the
    // first (the model's own intercept covers it), which is what the fit's `seqs - 1` feature is.
    use sparkflash_runtime::StepWall as _;
    super::spec::band(model).ms(seqs, seqs + drafts)
}

/// Shares up to `budget` verify rows among the sequences' drafts: the workspace's one row share
/// ([sparkflash_runtime::share_rows]) over this arm's two-band model.
fn share_rows(
    chains: &[Vec<f64>],
    budget: usize,
    floor: f64,
    model: super::spec::StepModel,
) -> Vec<usize> {
    sparkflash_runtime::share_rows(chains, budget, floor, &super::spec::band(model))
}

/// Whether the profile turns echoes on (`speculation.echoes`, unset: off).
fn echoes_on(draft: Option<&DraftState>) -> Result<bool, String> {
    let on = sparkflash_model::active_profile()
        .speculation
        .echoes
        .unwrap_or(false);
    if on {
        takes_undrafted_steps(draft, "speculation.echoes")?;
    }
    Ok(on)
}

/// The parts of the copies the profile turns on (`speculation.copies`, unset: none).
fn copies_on(draft: Option<&DraftState>) -> Result<Option<CopyParts>, String> {
    let profile = sparkflash_model::active_profile();
    let parts = CopyParts::parse(profile.speculation.copies.as_deref().unwrap_or("off"))?;
    if parts.is_some() {
        takes_undrafted_steps(draft, "speculation.copies")?;
        if profile.speculation.echoes.unwrap_or(false) {
            return Err(
                "speculation.copies takes the place of speculation.echoes: turn one off".to_owned(),
            );
        }
    }
    Ok(parts)
}

/// Refuses `switch` for a drafter that keeps state of its own across steps: a step that verifies
/// a copy alone runs no draft, and only the DSpark chain, whose rings the verify rows seed, comes
/// out of such a step as it went in.
fn takes_undrafted_steps(draft: Option<&DraftState>, switch: &str) -> Result<(), String> {
    match draft {
        Some(DraftState::DSpark(dspark)) if dspark.dfly2.is_none() => Ok(()),
        Some(_) => Err(format!(
            "{switch}: this drafter keeps state that a step without its draft would skip; only \
             the DSpark chain takes such steps"
        )),
        None => Err(format!(
            "{switch}: a release without a drafter decodes on the plain step"
        )),
    }
}

/// Exact prefill rows per tick while no sequence decodes: a long prompt runs over many ticks, so
/// its lane grows as it goes and the window rows behind it slide back to the pool.
const EXACT_TICK_ROWS: usize = SLIDE_STEP;

/// Where a sequence stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Waiting for a lane: new, or preempted (its tokens are recomputed).
    Waiting,
    /// Positions `pos..target` remain to prefill, in bulk chunks or exact rows steps.
    Prefill { target: usize, bulk: bool },
    /// Positions below `pos` are on the device, and the last token (`tokens[pos]`) is the anchor.
    Decode,
}

/// One sequence on the scheduler.
struct Seq {
    id: u64,
    /// The prompt, then every token emitted; an image span's positions hold [`HASH_SENTINEL`].
    tokens: Vec<u32>,
    /// The prompt's images, in prompt order (the canvases on the tower rank only).
    images: Vec<VisionImage>,
    prompt_len: usize,
    max_new: usize,
    sampler: Sampler,
    /// The structured-output constraint, when the request asked for one: the document's automaton
    /// and the ids it admits at each step. Decoding alone, a constrained sequence runs the
    /// speculative step with each verify row masked by a clone advanced over the drafts before it;
    /// decoding with others, the group shares the plain step.
    constraint: Option<sparkflash_api::constrained::TokenConstraint>,
    /// Why the constraint could not go on (see [`Seq::constrain`]): the step ends the sequence
    /// with this error instead of emitting the token.
    refused: Option<String>,
    /// Teacher forcing: the tokens fed instead of the head's picks, one per emitted token
    /// ([`DeviceJob::forced_tokens`]). Empty for an ordinary request.
    forced: Vec<u32>,
    /// Whether each emitted token's row is scored: its whole vocabulary of raw logits is gathered
    /// ([`DeviceJob::scored`]). A scored sequence decodes on the plain step.
    scored: bool,
    stop_ids: Vec<u32>,
    exact: bool,
    lane: Option<usize>,
    pos: usize,
    phase: Phase,
    policy: DepthPolicy,
    /// The history's earlier occurrences, for steps that verify a copy of what followed one
    /// (`speculation.echoes`); None: every step drafts.
    echoes: Option<Echoes>,
    /// The copies its steps may verify (`speculation.copies`); None: off, or constrained.
    copies: Option<Copies>,
    /// The steps that verified an echo or a copy, and the copied tokens they kept.
    echoed: (usize, usize),
    /// Ended this tick: dropped at its end.
    done: bool,
    admitted: Instant,
    prefill_ms: f64,
    decode_started: Option<Instant>,
    steps: usize,
    accepted: usize,
    verified: usize,
    /// Per draft position: the steps that verified it with every draft before it taken, and
    /// the steps that took it (the trace's acceptance by depth).
    reached: [(u32, u32); 16],
    draft_ms: f64,
    verify_ms: f64,
    phase_ms: [f64; 4],
    reused: Option<usize>,
    /// The positions a state store gave this sequence's lane past what the lane held itself.
    stored: usize,
    /// The lane's recurrent point was saved at the row this prompt resumed from
    /// ([saves_at_start]): its prefill saves nothing and is not cut before the prompt's end.
    saved: bool,
    /// The position at which this sequence outgrew the lane memory while it ran alone: no other
    /// sequence's memory could come back, so placing it again would recompute it to the same
    /// wall. Its next placement refuses it instead.
    outgrew: Option<usize>,
    /// The end of the walk's last bulk chunk of this sequence, while nothing else has run on it
    /// since ([Batch::walk_mode]): a chunk that starts there appends to the packed-key store.
    walk_bulk_end: Option<usize>,
    /// The position of the state rank 0 found in the store for this prompt
    /// ([DeviceJob::state_at]), until the sequence is placed.
    state_at: Option<usize>,
    /// That state, on rank 0.
    state: Option<Arc<sparkflash_model::state::StateImage>>,
    /// Where the prompt parts from the sequences the store has pages of ([DeviceJob::fork]),
    /// until it has left its state before it.
    fork: Option<usize>,
}

/// What became of a state the store handed a waiting sequence ([Batch::take_state]).
enum Taken {
    /// The lane holds it.
    Held,
    /// The lane could not take it and holds nothing.
    Refused,
    /// There is no room for the sequence yet: it waits, its state with it.
    NoRoom,
}

impl Seq {
    /// The drafter's probabilities as the acceptances seen so far calibrate them.
    fn sure(&self, probs: &[f32]) -> Vec<f64> {
        probs
            .iter()
            .map(|&p| self.policy.calibrated_prob(p))
            .collect()
    }

    /// Learns from a step whose tokens were `kept`: of the drafter's `drafts` (none when it did
    /// not run), of the copy at the history's `end` and of the one inside the `plan` it verified.
    fn learn_copies(
        &mut self,
        (drafts, probs): (&[u32], &[f32]),
        end: Option<&Copy>,
        plan: &Plan,
        kept: &[u32],
    ) {
        let (seen, agreed) = settled(drafts, kept);
        self.policy.observe(probs, seen, agreed);
        if let Some(copies) = self.copies.as_mut() {
            copies.observe(end, plan, kept);
        }
        if plan.copied() > 0 {
            self.echoed.0 += 1;
            self.echoed.1 += settled(&plan.tokens, kept).1.saturating_sub(plan.drafted);
        }
    }

    /// Counts a step that verified `depth` drafts and took the first `taken`.
    fn reach(&mut self, depth: usize, taken: usize) {
        for (at, (reached, took)) in self.reached.iter_mut().enumerate().take(depth) {
            if at > taken {
                break;
            }
            *reached += 1;
            *took += u32::from(at < taken);
        }
    }

    /// A sequence waiting for a lane, with nothing run yet.
    #[allow(clippy::too_many_arguments)]
    fn waiting(
        id: u64,
        tokens: Vec<u32>,
        images: &[VisionImage],
        prompt_len: usize,
        max_new: usize,
        sampler: Sampler,
        constraint: Option<sparkflash_api::constrained::TokenConstraint>,
        stop_ids: &[u32],
        exact: bool,
        policy: DepthPolicy,
    ) -> Self {
        Self {
            id,
            tokens,
            images: images.to_vec(),
            prompt_len,
            max_new,
            sampler,
            constraint,
            refused: None,
            forced: Vec::new(),
            scored: false,
            stop_ids: stop_ids.to_vec(),
            exact,
            lane: None,
            pos: 0,
            phase: Phase::Waiting,
            policy,
            echoes: None,
            copies: None,
            echoed: (0, 0),
            done: false,
            admitted: Instant::now(),
            prefill_ms: 0.0,
            decode_started: None,
            steps: 0,
            accepted: 0,
            verified: 0,
            reached: [(0, 0); 16],
            draft_ms: 0.0,
            verify_ms: 0.0,
            phase_ms: [0.0; 4],
            reused: None,
            stored: 0,
            saved: false,
            outgrew: None,
            walk_bulk_end: None,
            state_at: None,
            state: None,
            fork: None,
        }
    }

    fn emitted(&self) -> usize {
        self.tokens.len() - self.prompt_len
    }

    /// The token this sequence emits next for the head's `pick`: the forced one when the request
    /// is teacher-forced, else the pick.
    fn next_token(&self, pick: u32) -> u32 {
        self.forced.get(self.emitted()).copied().unwrap_or(pick)
    }

    /// The spans of the prompt's images that start before position `at`.
    fn spans_below(&self, at: usize) -> Vec<ImageSpan> {
        self.images
            .iter()
            .map(|image| image.span)
            .filter(|span| span.start < at)
            .collect()
    }

    /// The positions a placement prefills to: the prompt (its last row samples the first token),
    /// or for a preempted sequence every token before its anchor.
    fn target(&self) -> usize {
        if self.emitted() == 0 {
            self.prompt_len
        } else {
            self.tokens.len() - 1
        }
    }

    /// Advances the document's automaton by the head's pick for this sequence, recording why it
    /// cannot go on when [`constraint_refusal`] says so, for the step to end it with
    /// ([`Batch::refuse`]).
    fn constrain(&mut self, pick: (u32, f32)) {
        if self.refused.is_none()
            && let Some(constraint) = self.constraint.as_mut()
        {
            self.refused = constraint_refusal(constraint, pick);
        }
    }
}

/// Advances `constraint` by a pick of the masked head, or says why the sequence cannot go on. A
/// -infinity value means no rank admitted an id, and a pick the automaton refuses would put the
/// text the client reads outside the schema. Either is that sequence's error alone: every rank
/// reaches it from the same picks, so the group stays in step and the other sequences go on.
fn constraint_refusal(
    constraint: &mut sparkflash_api::constrained::TokenConstraint,
    (id, value): (u32, f32),
) -> Option<String> {
    if !value.is_finite() {
        return Some(
            "structured output: the schema admits no vocabulary token at this point".to_owned(),
        );
    }
    constraint
        .advance(id)
        .err()
        .map(|error| format!("structured output: token {id} leaves the schema: {error}"))
}

/// Refuses an id past the vocabulary: the device embedding reads row `id` of the table
/// unchecked, and an id past it would fault the context.
fn in_vocabulary(ids: &[u32]) -> Result<(), String> {
    match ids.iter().find(|&&id| id as usize >= crate::plan::vocab()) {
        Some(&id) => Err(format!(
            "token {id} is outside the {}-token vocabulary",
            crate::plan::vocab()
        )),
        None => Ok(()),
    }
}

/// The ledger line's name and declared rows for a serve of `family`: the base scheduler's rows
/// (DeepSeek's declaration), with the kernel rows (tensor-core prompt and decode, stored
/// arithmetic) taken from the ledger `family`'s layouts name, since a stated stack runs that
/// release's bodies. A family no shipped layout names a ledger for keeps the base's rows under its
/// own name.
fn declared_rows(
    family: &str,
) -> (
    &str,
    Vec<(sparkflash_model::Strategy, sparkflash_model::State)>,
) {
    use sparkflash_model::Strategy;
    let base = sparkflash_model::ledger::named("deepseek").expect("the DeepSeek ledger is carried");
    let arm = sparkflash_model::ledger::for_family(family);
    let kernels = [
        Strategy::TensorCorePrompt,
        Strategy::TensorCoreDecode,
        Strategy::StoredArithmetic,
    ];
    let rows = base
        .rows
        .iter()
        .map(|&(strategy, state)| {
            let own = arm
                .filter(|_| kernels.contains(&strategy))
                .and_then(|declared| declared.rows.iter().find(|(s, _)| *s == strategy));
            own.copied().unwrap_or((strategy, state))
        })
        .collect();
    (arm.map_or(family, |declared| declared.arm), rows)
}

/// Where lane `lane`'s state can be handed to a store ([sparkflash_runtime::KeptSource]): a
/// recurrent stack's saved point within the positions the lane holds. Any other stack's is its
/// last prompt's point ([prompt_point]): a prompt that repeats or continues that one (a later
/// turn, whose history need not hold the reply's ids as they ran, nor the prompt's last ones)
/// resumes there. Past rows a decoder skip left, that point needs decoder windows whole again (as
/// a resume on the lane itself, [decoder_resume]); without them the point is the last resume
/// boundary at the lane's skip end, where the prompt's decoder rows started: every row before it
/// ran the encoder layers alone, so a resume there runs the rows the prompt itself ran past it,
/// its decoder rows from the same row (the state's word, [GroupKeep::import]). Past the positions
/// the lane holds, or once its window rings slid past it, it is the last resume boundary of them.
/// None for a recurrent stack past skipped rows. The point may stand inside an image: a prefill
/// from there encodes the image and runs what is left of its rows.
fn kept_point(device: &DeviceLayer<'_>, held: &Lane, lane: usize) -> Option<usize> {
    if device.has_recurrent() {
        return device
            .recurrent_point(lane)
            .filter(|&at| held.skip_end == 0 && at <= held.resident.len());
    }
    let end = device.resume_boundary(held.resident.len());
    let whole = |at: &usize| held.skip_end == 0 || *at >= held.skip_end + decoder_warm();
    let held_at = |at: &usize| {
        *at > 0
            && *at <= end
            && device.resume_boundary(*at) == *at
            && !slid_past(device.lane_floor(lane), *at, device.lane_window_need())
    };
    let skipped = Some(held.skip_end)
        .filter(|at| !whole(at))
        .map(|at| device.resume_boundary(at));
    held.prompt_point
        .filter(|at| held_at(at) && whole(at))
        .or_else(|| skipped.filter(held_at))
        .or_else(|| Some(end).filter(whole))
}

/// Marks the last use of a lane a waiting sequence goes on from ([Batch::wanted_lanes]): no
/// tick count reaches it.
const WANTED: u64 = 1 << 63;

/// A lane as the scheduler sees it.
#[derive(Default)]
struct Lane {
    /// The tokens whose state the lane holds, position by position: a finished sequence's stay
    /// for a later request that shares their prefix.
    resident: Vec<u32>,
    /// The image spans that start in `resident`.
    spans: Vec<ImageSpan>,
    /// On the rank that holds a state store, the names of `resident`'s positions
    /// ([state_ids]), or of the whole prompt under way on the lane: what a request's lookup
    /// compares its own with ([Batch::show_lanes]).
    named: Arc<[u32]>,
    /// The sequence on the lane.
    seq: Option<u64>,
    /// The tick the lane was last given up (least recently used goes first).
    used: u64,
    /// The end of the last rows whose decoder layers a prefill skipped, 0 when none: the lane's
    /// decoder windows are the full run's from [`decoder_warm`] rows past it.
    skip_end: usize,
    /// The position the lane's live recurrent state stands at, when the sequence that ended on
    /// the lane left it on a resume boundary: a prompt that shares the lane's positions that far
    /// resumes there with the state as it stands ([recurrent_start]), so a continued turn does
    /// not run the reply's rows again from the prompt's saved point.
    live: Option<usize>,
    /// A stack with no recurrent block: the save point of the last prompt placed on the lane
    /// ([kept_point]).
    prompt_point: Option<usize>,
}

/// What one sequence did in a tick.
pub(super) struct Emission {
    pub(super) seq: u64,
    /// The tokens it emitted (none when it ended without a step).
    pub(super) tokens: Vec<u32>,
    /// Set when it ended: its outcome, or why it could not run (the group carries on).
    pub(super) done: Option<Result<SpecOutcome, String>>,
}

/// The Engram readers a scheduler's steps use, kept for its whole life (scoped threads).
pub(super) struct Pools<'r> {
    /// A decode step's reads (io_uring, or reader threads).
    decode: Option<Reads<'r>>,
    /// A bulk prefill chunk's reads (reader threads).
    prefill: Option<Reads<'r>>,
    /// Keeps the Engram drive awake while any sequence is on the scheduler.
    keepalive: Option<Keepalive>,
}

impl<'r> Pools<'r> {
    pub(super) fn start<'scope>(
        scope: &'scope std::thread::Scope<'scope, '_>,
        inputs: &SpecInputs<'r>,
    ) -> Self
    where
        'r: 'scope,
    {
        let bulk_staging = inputs
            .bulk
            .and_then(|state| state.bulk.as_ref())
            .is_some_and(|state| state.engram_staging.is_some());
        Self {
            decode: inputs.engram.map(|_| Reads::decode(scope)),
            // A PLE stack's bulk chunks read their table rows on these too, under the chunk before.
            prefill: inputs
                .engram
                .is_some_and(|reader| bulk_staging || !reader.ple.is_empty())
                .then(|| Reads::prefill(scope)),
            keepalive: inputs
                .engram
                .and_then(|reader| Keepalive::start(scope, reader)),
        }
    }
}

/// A bulk chunk's reads, submitted under the chunk before it.
struct PrefillReads<'r> {
    seq: u64,
    p: usize,
    n: usize,
    task: Arc<GatherTask<'r>>,
    buffer: usize,
}

/// The scheduler.
pub(super) struct Batch<'b, 'a, 'r> {
    device: &'b mut DeviceLayer<'a>,
    rows: &'b RowsState,
    /// The drafter, or none for a release without one: every decode step is then plain.
    draft: Option<&'b DraftState>,
    inputs: &'b SpecInputs<'r>,
    pools: &'b Pools<'r>,
    k: usize,
    /// The decode steps' pinned Engram staging (R_MAX rows per slot).
    staging: Option<HostMapped>,
    lanes: Vec<Lane>,
    /// Whether the run has lanes attached (else its one lane is the single sequence allocation).
    attached: bool,
    /// Admission order: the oldest first.
    seqs: Vec<Seq>,
    /// The scored rows of this tick's emitted tokens, by sequence, in emission order: the loop
    /// takes them with [`Self::take_scores`] before it streams the tokens.
    scores: Vec<(u64, Vec<f32>)>,
    /// The anchor row's Engram reads for a sequence's next speculative step: (sequence, anchor
    /// position, reads), started at the end of its last step to run under the draft.
    ahead: Option<(u64, usize, Arc<GatherTask<'r>>)>,
    prefill_next: Option<PrefillReads<'r>>,
    /// The next bulk chunk's PLE table rows, read under the chunk before it into one of the
    /// device's two ahead buffers ([DeviceLayer::ple_submit]).
    ple_next: Option<PrefillReads<'r>>,
    /// The later chunks' reads of the next bulk tick that runs several (each staged in its own
    /// rows state, SpecInputs::bulk_more).
    prefill_more: Vec<Option<PrefillReads<'r>>>,
    ticks: u64,
    exchange: Option<(usize, usize)>,
    counter: Cell<u64>,
    /// The longest prompt a sequence may bring: one verify block of room after it.
    room: usize,
    reuse: bool,
    /// The shared-row floor below which a long-prefix lane is kept for another turn
    /// ([`sparkflash_runtime::tick::PREFIX_REUSE_MIN_ROWS`] unless
    /// SPARKFLASH_PREFIX_REUSE_MIN_ROWS says otherwise).
    prefix_reuse_min_rows: usize,
    early: bool,
    exact_prefill: bool,
    /// The prompt rows before the last [`decoder_warm`] stop after the encoder layers.
    decoder_skip: bool,
    /// The decoder layers of a split bulk chunk skip the rows the prompt no longer needs
    /// ([`prefill_decoder_stair`]).
    decoder_stair: bool,
    busy_chunk: usize,
    busy_exact_steps: usize,
    /// The shared speculative step's draft floor ([`batch_spec_floor`]); None: the plain step.
    spec_floor: Option<f64>,
    /// What followed each reply's first token last time, for a reply's first speculative step
    /// (`speculation.opening_memo`); None: every first draft is the drafter's.
    openings: Option<Openings>,
    /// Whether decoding sequences may verify a copied continuation in the drafter's place
    /// (`speculation.echoes`).
    echoes: bool,
    /// The parts of `speculation.copies` that are on; None: the switch is off.
    copies: Option<CopyParts>,
    /// What the sequence that ended last learnt of the drafter and of its copies, for the next
    /// one to start from (`warm`).
    learnt: Option<(DepthPolicy, CopyOdds)>,
    /// The token rate of the shared steps, all their sequences' tokens together.
    pace: Pace,
    /// Cross-request deterministic n-gram memory shared identically across all ranks
    /// (`SPARKFLASH_GLOBAL_ECHOES=0` disables).
    global_echoes: Option<GlobalEchoes>,
    share: DecodeShare,
    /// This rank's clock for [`DecodeShare`].
    share_clock: ShareClock,
    /// The running tick's start and whether it ran a long chunk, for [`Self::hold_after`].
    tick_started: Instant,
    tick_chunk: bool,
    print: bool,
    trace: bool,
    /// The decisions this scheduler made, when `SPARKFLASH_TICK_TRACE` asked for them: an
    /// injected clock and the file they are written to. None (the default) costs a branch.
    tick_trace: Option<TraceSink>,
    /// The ms the running tick's prefill waited for Engram reads, for the trace.
    read_wait_ms: f64,
    preemptions: usize,
    /// The process's state store, when rank 0 has one ([Self::open_keep]).
    keep: Option<GroupKeep>,
}

/// D19: CPU prompt/history suffix matcher extending DSpark's linear draft chain when the tail
/// (`[history, drafts]`) matches an earlier exact n-gram in the prompt or generated history
/// (`SPARKFLASH_SUFFIX_SPEC=0` disables). Purely extends speculative proposals — verification
/// remains 100% bit-exact under deterministic Gumbel-max matching.
fn suffix_spec_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var_os("SPARKFLASH_SUFFIX_SPEC").is_some_and(|v| v == "0" || v == "off")
    })
}

fn suffix_spec_min_match() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("SPARKFLASH_SUFFIX_MIN_MATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map_or(6, |v| v.clamp(2, 16))
    })
}

fn suffix_spec_max_depth() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("SPARKFLASH_SUFFIX_MAX_DEPTH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map_or(7, |v| v.clamp(1, 14))
    })
}

fn global_echoes_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var_os("SPARKFLASH_GLOBAL_ECHOES").is_some_and(|v| v == "0" || v == "off")
    })
}

/// Hybrid Echo-as-Tree-Branch (opt-in via `SPARKFLASH_TREE_ECHO_BRANCH=1`): when an exact n-gram
/// echo off `history[..=pos]` disagrees with `drafts[0]`, graft up to `tree_echo_branch_len()`
/// tokens directly off node 0 (`anchor`) into the same m16 MMA verification tile.
fn tree_echo_branch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SPARKFLASH_TREE_ECHO_BRANCH")
            .is_some_and(|v| v == "1" || v == "on" || v == "true")
    })
}

fn tree_echo_branch_min_match() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("SPARKFLASH_TREE_ECHO_MIN_MATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map_or(8, |v| v.clamp(4, 32))
    })
}

fn tree_echo_branch_len() -> usize {
    static LEN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LEN.get_or_init(|| {
        std::env::var("SPARKFLASH_TREE_ECHO_LEN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map_or(4, |v| v.clamp(1, 6))
    })
}

/// Grafts an echo continuation off root node `0` (`anchor`) into `nodes` without creating
/// duplicate siblings, stopping at `max_nodes` or when `allow_depth(depth, next_len)` is false.
/// Returns the number of newly added nodes.
fn graft_echo_branch(
    nodes: &mut Vec<super::draft::TreeNode>,
    echo_cont: &[u32],
    max_nodes: usize,
    mut allow_depth: impl FnMut(usize, usize) -> bool,
) -> usize {
    let mut parent = 0usize;
    let mut depth = 1usize;
    let mut added = 0usize;
    for &tok in echo_cont {
        if let Some(existing) = nodes
            .iter()
            .position(|n| n.parent == Some(parent) && n.depth == depth && n.token == tok)
        {
            parent = existing;
            depth += 1;
            continue;
        }
        let next_len = nodes.len() + 1;
        if next_len > max_nodes || !allow_depth(depth, next_len) {
            break;
        }
        let idx = nodes.len();
        nodes.push(super::draft::TreeNode {
            token: tok,
            parent: Some(parent),
            depth,
            joint_prob: 0.25,
        });
        parent = idx;
        depth += 1;
        added += 1;
    }
    added
}

/// Searches `history` backwards (up to the most recent 16K tokens) for the longest exact match
/// (at least `min_match` tokens) of the suffix of `[history, drafts]` ending strictly before the
/// end of `history`, returning `(matched_len, continuation_tokens)`.
fn suffix_extend_matched(
    history: &[u32],
    drafts: &[u32],
    max_extra: usize,
    min_match: usize,
) -> (usize, Vec<u32>) {
    const TAIL_HIST: usize = 16;
    const SCAN_WINDOW: usize = 16_384;
    if max_extra == 0 || min_match < 2 || history.len() <= min_match {
        return (0, Vec::new());
    }
    let hist_take = history.len().min(TAIL_HIST);
    let draft_take = drafts.len().min(16);
    let tail_len = hist_take + draft_take;
    if tail_len < min_match {
        return (0, Vec::new());
    }
    let mut tail = [0u32; 32];
    tail[..hist_take].copy_from_slice(&history[history.len() - hist_take..]);
    tail[hist_take..tail_len].copy_from_slice(&drafts[..draft_take]);
    let last = tail[tail_len - 1];
    let prev = tail[tail_len - 2];
    let start = history.len().saturating_sub(SCAN_WINDOW).max(min_match - 1);
    let mut best_len = min_match - 1;
    let mut best_m = 0usize;
    let mut m = history.len() - 2;
    loop {
        if history[m] == last && history[m - 1] == prev {
            let max_l = tail_len.min(m + 1);
            let mut len = 2usize;
            while len < max_l && history[m - len] == tail[tail_len - 1 - len] {
                len += 1;
            }
            if len > best_len {
                best_len = len;
                best_m = m;
                if best_len == tail_len {
                    break;
                }
            }
        }
        if m == start {
            break;
        }
        m -= 1;
    }
    if best_len < min_match {
        return (0, Vec::new());
    }
    let cont = &history[best_m + 1..];
    (best_len, cont[..cont.len().min(max_extra)].to_vec())
}

impl<'b, 'a, 'r> Batch<'b, 'a, 'r> {
    /// A scheduler over `device`'s lanes (or its one sequence).
    ///
    /// # Errors
    /// The staging allocation failed.
    pub(super) fn new(
        device: &'b mut DeviceLayer<'a>,
        rows: &'b RowsState,
        draft: Option<&'b DraftState>,
        inputs: &'b SpecInputs<'r>,
        pools: &'b Pools<'r>,
        k: usize,
    ) -> Result<Self, String> {
        let exchange = device.device_exchange();
        let attached = device.lane_count() > 0;
        // A step over several lanes gathers its rows' embeddings on the device.
        let count = if exchange.is_some() {
            device.lane_count().max(1)
        } else {
            1
        };
        let staging = match inputs.engram {
            Some(_) => device.engram_staging(R_MAX)?,
            None => None,
        };
        let room = device
            .max_positions
            .saturating_sub(k + draft::draft_block() + 2);
        let decoder_skip = prefill_decoder_skip()?;
        let decoder_stair = prefill_decoder_stair(decoder_skip)?;
        Ok(Self {
            device,
            rows,
            draft,
            inputs,
            pools,
            k,
            staging,
            lanes: (0..count).map(|_| Lane::default()).collect(),
            attached,
            seqs: Vec::new(),
            scores: Vec::new(),
            ahead: None,
            prefill_next: None,
            ple_next: None,
            prefill_more: Vec::new(),
            ticks: 0,
            exchange,
            counter: Cell::new(0),
            room,
            reuse: sparkflash_runtime::tick::prefix_reuse().0,
            prefix_reuse_min_rows: sparkflash_runtime::tick::prefix_reuse().1,
            early: sparkflash_model::active_profile()
                .diagnostics
                .engram_ahead
                .unwrap_or(true),
            exact_prefill: sparkflash_model::active_profile()
                .prefill
                .exact
                .unwrap_or(false),
            decoder_skip,
            decoder_stair,
            busy_chunk: busy_chunk(),
            busy_exact_steps: busy_exact_steps(),
            spec_floor: batch_spec_floor(),
            openings: sparkflash_model::active_profile()
                .speculation
                .opening_memo
                .unwrap_or(true)
                .then(Openings::default),
            echoes: echoes_on(draft)?,
            copies: copies_on(draft)?,
            learnt: None,
            pace: Pace::default(),
            global_echoes: global_echoes_enabled().then(GlobalEchoes::default),
            share: decode_share_from_env(),
            share_clock: ShareClock::default(),
            tick_started: Instant::now(),
            tick_chunk: false,
            print: inputs.rank == 0
                && sparkflash_model::active_profile()
                    .diagnostics
                    .spec_trace
                    .unwrap_or(false),
            trace: inputs.rank == 0
                && sparkflash_model::active_profile()
                    .diagnostics
                    .batch_trace
                    .unwrap_or(false),
            tick_trace: trace_sink(inputs.rank),
            read_wait_ms: 0.0,
            preemptions: 0,
            keep: None,
        })
    }

    /// True when no sequence runs or waits.
    pub(super) fn idle(&self) -> bool {
        self.seqs.is_empty()
    }

    /// True when rank 0's keep has pages to hand the store and the store has room for them: an
    /// idle scheduler then ticks on, each tick handing over [sparkflash_runtime::IDLE_BUDGET]
    /// bytes, rather than wait for the next request.
    pub(super) fn keep_pending(&self) -> bool {
        self.keep
            .as_ref()
            .and_then(GroupKeep::keep)
            .and_then(sparkflash_runtime::Keep::pending)
            .unwrap_or(false)
    }

    /// Keeps the Engram drive awake exactly while a sequence is on the scheduler.
    fn keep_awake(&self) {
        if let Some(keepalive) = &self.pools.keepalive {
            keepalive.set(!self.seqs.is_empty());
        }
    }

    /// How many more sequences the scheduler takes.
    pub(super) fn room(&self) -> usize {
        (self.lanes.len() + QUEUE).saturating_sub(self.seqs.len())
    }

    /// The sequences on the scheduler.
    pub(super) fn ids(&self) -> Vec<u64> {
        self.seqs.iter().map(|seq| seq.id).collect()
    }

    /// The lanes, the longest prompt and the lane memory, for the boot log.
    pub(super) fn describe(&self) -> String {
        let (_, budget) = self.device.lane_memory();
        format!(
            "{} lanes, prompts up to {} tokens, {} MiB lane memory",
            self.lanes.len(),
            self.room,
            budget >> 20
        )
    }

    /// [DeviceLayer::size_lanes] on this scheduler's device, then the longest sequence the
    /// budget backs, for the boot log.
    pub(super) fn size_lanes(&mut self) -> Result<(), String> {
        let (rank, world) = (self.inputs.rank, self.inputs.world);
        self.device.size_lanes(rank, world, self.inputs.transport)?;
        if rank == 0
            && let Some((peak, held)) = self
                .device
                .lane_reach(self.lane_ahead(self.bulk_cap().is_some()))
        {
            eprintln!(
                "lanes: one sequence of {} positions holds up to {} MiB on its way; the budget \
                 backs one of up to {held} positions",
                self.device.max_positions(),
                peak >> 20,
            );
        }
        Ok(())
    }

    /// The rows a lone prompt's tick backs past its position: a tick's (a bulk one's paired
    /// chunks included) and the draft and verify rows behind the last.
    fn lane_ahead(&self, bulk: bool) -> usize {
        let paired = if bulk && self.states_pair() {
            1 + self.inputs.bulk_more.len()
        } else {
            1
        };
        self.tick_rows(bulk, false) * paired + draft::draft_block() + self.k + 2
    }

    /// What this scheduler does with each run-time strategy, as every arm states it at boot
    /// ([sparkflash_runtime::Ledger]). DeepSeek keeps its own scheduler and kernels; the line
    /// reads the values the scheduler runs with and changes none of them.
    ///
    /// The scheduler's rows are the base's declaration, then what it runs; the kernel rows are the
    /// served arm's ([declared_rows]). The line is named for the weights it serves: the arm whose
    /// family is the installed description's, or the description's own family when no arm
    /// declares it. A GLM serve used to print "ledger DeepSeek", then DeepSeek's kernel rows.
    pub(super) fn ledger(&self) -> sparkflash_runtime::Ledger {
        use sparkflash_runtime::{Ledger, Mode, Strategy};
        let (_, budget) = self.device.lane_memory();
        let family = crate::plan::description().identity();
        let (name, rows) = declared_rows(family);
        let mut ledger = Ledger::new(name);
        for (strategy, state) in rows {
            ledger.set(strategy, state.into());
        }
        ledger.set(
            Strategy::Lanes,
            if self.exchange.is_some() {
                Mode::native(format!(
                    "{} lanes, {} MiB lane memory, a queue of {QUEUE}",
                    self.lanes.len(),
                    budget >> 20
                ))
            } else {
                Mode::off(
                    "one sequence at a time: the group gathers no rows on the device \
                     (SPARKFLASH_DEVICE_GATHER=0, or more than eight ranks)",
                )
            },
        );
        let mut parts = if self.exact_prefill {
            format!(
                "exact steps, {} of {R_MAX} rows a tick while other lanes decode",
                self.busy_exact_steps
            )
        } else {
            format!(
                "bulk chunks, {} rows a tick while other lanes decode, the decoders' share up \
                 to {:.2}",
                self.busy_chunk, self.share.most
            )
        };
        if let Some(layer) = recurrent_decoder_block() {
            parts.push_str(&format!(
                "; every prompt row runs the decoder layers ({} block {layer} sits among them, \
                 so the decoder skip is off)",
                super::rows::recurrent_kind()
            ));
        }
        if self.device.has_recurrent() {
            parts.push_str(
                "; a prompt's recurrent state is saved at the last resume boundary before its end",
            );
        }
        ledger.set(Strategy::PromptParts, Mode::native(parts));
        let depth = super::spec::depth_policy(self.k);
        let Some(draft) = self.draft else {
            ledger.drafting(None, false, false, false);
            return self.ledger_rest(ledger);
        };
        ledger.drafting(
            Some(format!(
                "{}, up to {} drafts, {} depth",
                draft.kind(),
                self.k,
                if depth.is_adaptive() {
                    "adaptive"
                } else {
                    "fixed"
                }
            )),
            true,
            true,
            true,
        );
        ledger.set(
            Strategy::JointRounds,
            match (self.exchange, self.spec_floor) {
                (Some(_), Some(floor)) => Mode::native(format!(
                    "up to {} lanes share one verify, draft floor {floor}",
                    R_MAX / 2
                )),
                (None, _) => Mode::off("one sequence at a time"),
                (Some(_), None) => Mode::off(
                    "SPARKFLASH_BATCH_SPEC=0: lanes decoding together take the plain step",
                ),
            },
        );
        self.ledger_rest(ledger)
    }

    /// The ledger's entries past the drafting ones: prefix reuse and the group.
    fn ledger_rest(&self, mut ledger: sparkflash_runtime::Ledger) -> sparkflash_runtime::Ledger {
        use sparkflash_runtime::{Mode, Strategy};
        ledger.set(
            Strategy::PrefixReuse,
            if self.reuse {
                Mode::native(format!(
                    "a lane keeps its sequence and a prompt resumes from the longest shared prefix \
                     (cut to the compress ratios{}); lanes holding more than {} rows keep them from \
                     shorter matches",
                    if self.device.has_recurrent() {
                        ", then to where the lane's recurrent state was left or saved"
                    } else {
                        ""
                    },
                    self.prefix_reuse_min_rows
                ))
            } else {
                Mode::off("SPARKFLASH_PREFIX_CACHE=0")
            },
        );
        ledger.set(
            Strategy::Group,
            Mode::native(format!(
                "a {}-rank tensor-parallel group: rank 0 decides each tick and broadcasts, the \
                 workers replay",
                self.inputs.world
            )),
        );
        ledger
    }

    /// Queues a request as sequence `id`. A request the device cannot serve is refused (the group
    /// carries on).
    ///
    /// # Errors
    /// The refusal.
    pub(super) fn admit(&mut self, id: u64, job: &DeviceJob) -> Result<(), String> {
        let sampler = Sampler {
            temperature: job.temperature,
            top_p: job.top_p,
            top_k: job.top_k,
            min_p: job.min_p,
            seed: job.seed,
        };
        if job.scored && self.exchange.is_none() {
            return Err(
                "logprobs need the device exchange (SPARKFLASH_DEVICE_GATHER=0 turns it off): a \
                 scored request decodes on the plain rows step, which runs on it"
                    .to_owned(),
            );
        }
        if !job.forced_tokens.is_empty() {
            if !job.scored {
                return Err(
                    "forced_tokens are scored: a teacher-forced request must ask for its rows"
                        .to_owned(),
                );
            }
            if !sampler.is_greedy() || job.constraint.is_some() {
                return Err(
                    "forced_tokens are greedy teacher forcing, with no sampler and no constraint"
                        .to_owned(),
                );
            }
            if job.forced_tokens.len() != job.max_tokens.max(1) {
                return Err(format!(
                    "{} forced tokens for a budget of {}: a forced request generates exactly its \
                     forced tokens",
                    job.forced_tokens.len(),
                    job.max_tokens
                ));
            }
            in_vocabulary(&job.forced_tokens)?;
        }
        self.admit_seq(
            id,
            &job.prompt,
            &job.images,
            job.max_tokens.max(1),
            sampler,
            &job.stop_ids,
            true,
            job.constraint.as_deref(),
        )?;
        let seq = self
            .seqs
            .last_mut()
            .ok_or("admit: the sequence was not queued")?;
        seq.forced.clone_from(&job.forced_tokens);
        seq.scored = job.scored;
        // A state is taken only by a scheduler that keeps states.
        if self.keep.is_some() {
            seq.state_at = job.state_at;
            seq.state.clone_from(&job.state);
            seq.fork = job.fork;
        }
        Ok(())
    }

    /// The first `count` scored rows sequence `seq` emitted this tick, in token order (none
    /// unless it is scored). One tick can emit a sequence twice - its prefill's first token, then
    /// its decode step's - so each emission takes the rows of its own tokens only.
    pub(super) fn take_scores(&mut self, seq: u64, count: usize) -> Vec<Vec<f32>> {
        let mut taken = Vec::new();
        self.scores.retain_mut(|(id, row)| {
            if *id == seq && taken.len() < count {
                taken.push(std::mem::take(row));
                false
            } else {
                true
            }
        });
        taken
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_seq(
        &mut self,
        id: u64,
        prompt: &[u32],
        images: &[VisionImage],
        max_new: usize,
        sampler: Sampler,
        stop_ids: &[u32],
        exact: bool,
        constraint: Option<&crate::device_link::ConstraintSpec>,
    ) -> Result<(), String> {
        if prompt.is_empty() || prompt.len() > self.room {
            return Err(format!(
                "a prompt of {} tokens does not fit the {}-token device context",
                prompt.len(),
                self.room
            ));
        }
        in_vocabulary(prompt)?;
        let mut tokens = prompt.to_vec();
        if !images.is_empty() {
            if !self.device.has_vision() || self.exchange.is_none() {
                return Err(
                    "images need the vision tower and the device exchange, and this epoch has not both"
                        .to_owned(),
                );
            }
            let mut next = 0;
            for image in images {
                let span = &image.span;
                if span.start < next || span.end() > tokens.len() {
                    return Err(format!(
                        "an image span at {}..{} is out of order or past the {}-token prompt",
                        span.start,
                        span.end(),
                        tokens.len()
                    ));
                }
                // The placeholder marks the positions the tower overwrites. A span whose stride
                // is its token width is packed - no newline position - and its two delimiters are
                // the language model's own vocabulary rows, so they keep their ids; a span with a
                // wider stride has rows for every position, delimiters included.
                let packed = span.grid.line_stride == span.grid.n_llm_w;
                let (first, last) = if packed {
                    (span.start + 1, span.end() - 1)
                } else {
                    (span.start, span.end())
                };
                tokens[first..last].fill(HASH_SENTINEL);
                next = span.end();
            }
        }
        self.servable(&sampler)?;
        if self.seqs.iter().any(|seq| seq.id == id) {
            return Err(format!("sequence {id} is already on the device"));
        }
        let policy = depth_policy(self.k);
        // A constrained sequence is sampled greedily over the admitted ids: the mask decides every
        // token, so there is no distribution left to sample from.
        let sampler = if constraint.is_some() {
            Sampler::GREEDY
        } else {
            sampler
        };
        // Every rank builds its own automaton from the same schema, so the emitted bytes and the
        // admitted sets are identical without exchanging them.
        let constraint = match constraint {
            Some(spec) => Some(
                sparkflash_api::constrained::TokenConstraint::new(
                    &spec.schema,
                    std::sync::Arc::clone(&spec.vocabulary),
                    Some(spec.end),
                )
                .map_err(|error| format!("structured output: {error}"))?,
            ),
            None => None,
        };
        if let Some(ge) = self.global_echoes.as_mut() {
            ge.learn(&tokens, HASH_SENTINEL);
        }
        self.seqs.push(Seq::waiting(
            id,
            tokens,
            images,
            prompt.len(),
            max_new,
            sampler,
            constraint,
            stop_ids,
            exact,
            policy,
        ));
        if self.echoes
            && let Some(seq) = self.seqs.last_mut()
        {
            seq.echoes = Some(Echoes::default());
        }
        if let Some(parts) = self.copies
            && let Some(seq) = self.seqs.last_mut()
            && seq.constraint.is_none()
        {
            seq.copies = Some(match self.learnt.as_ref().filter(|_| parts.warm) {
                Some((policy, odds)) => {
                    seq.policy = seq.policy.clone().warmed(policy);
                    Copies::warmed(odds.clone())
                }
                None => Copies::default(),
            });
        }
        self.keep_awake();
        Ok(())
    }

    /// Refuses a sampler this epoch cannot run: anything but greedy needs the device exchange.
    fn servable(&self, sampler: &Sampler) -> Result<(), String> {
        if !sampler.is_greedy() && self.exchange.is_none() {
            return Err(
                "sampling needs the device exchange (SPARKFLASH_DEVICE_GATHER=0 turns it off); only greedy requests are served"
                    .to_owned(),
            );
        }
        Ok(())
    }

    /// Ends sequence `id` before the tick (rank 0's stream ended); None when it is not here.
    ///
    /// # Errors
    /// A driver failure waiting for its reads.
    pub(super) fn cancel(&mut self, id: u64) -> Result<Option<SpecOutcome>, String> {
        let Some(index) = self.seqs.iter().position(|seq| seq.id == id) else {
            return Ok(None);
        };
        // Between ticks a sequence's state stands at its position, a prefilling one's too: a tick
        // moves the position past the chunks it ran, and what runs ahead of it are the next
        // chunk's reads, which [Self::end] drops. So a prompt asked again after its client gave
        // up resumes where the prefill stopped.
        let (valid, settled) = match self.seqs[index].phase {
            Phase::Waiting => (0, false),
            Phase::Prefill { .. } | Phase::Decode => (self.seqs[index].pos, true),
        };
        let outcome = self.end(index, DeviceFinish::Aborted, valid, settled)?;
        self.seqs.remove(index);
        self.keep_awake();
        Ok(Some(outcome))
    }

    /// Whether a sequence decodes.
    fn decoding(&self) -> bool {
        self.seqs
            .iter()
            .any(|seq| !seq.done && seq.phase == Phase::Decode)
    }

    /// The prefilling sequences in the order their chunks run, each as (rows left, index): the
    /// fewest rows left first (ties to the oldest), so a turn that reuses a cached prefix does not
    /// wait behind a long cold prompt.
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

    /// This rank's answer for the next tick's [`DeviceTick::hold_prefill`] (rank 0's is the one
    /// every rank runs): whether the decoders have not yet had their [`DecodeShare`] of the time
    /// since the last long chunk.
    ///
    /// [`DeviceTick::hold_prefill`]: crate::device_link::DeviceTick::hold_prefill
    pub(super) fn hold_prefill(&self) -> bool {
        self.hold_since(self.share_clock.since_chunk_ms)
    }

    /// [`Self::hold_prefill`] as it will stand when the running tick ends, `since_chunk_ms`
    /// projected to now: the answer rank 0 sends ahead under the tick's device work.
    fn hold_after(&self) -> bool {
        self.hold_since(if self.tick_chunk {
            0.0
        } else {
            self.share_clock.since_chunk_ms + self.tick_started.elapsed().as_secs_f64() * 1e3
        })
    }

    /// Records one decision in the live trace, when `SPARKFLASH_TICK_TRACE` asked for one. The
    /// tick is the scheduler's own counter and the clock is the sink's (injected); no wall-time
    /// reading reaches the trace from here.
    fn traced(&mut self, decision: Decision) {
        if let Some(trace) = self.tick_trace.as_mut() {
            trace.record(self.ticks, decision);
        }
    }

    /// Whether the decoders have had less than their share when `since_ms` passed since the
    /// last long chunk.
    fn hold_since(&self, since_ms: f64) -> bool {
        let order = self.prefill_order();
        self.share_clock.hold_since(
            &self.share,
            &order,
            |index| self.seqs[index].admitted.elapsed().as_secs_f64() * 1e3,
            self.decoding(),
            since_ms,
        )
    }

    /// Hands rank 0's link the next tick's room and hold under this step's device work, so the
    /// next tick's decisions reach the workers before they finish this one. The room counts the
    /// sequences that end in this tick: the next tick only has more.
    fn send_ahead(&self, ahead: Ahead<'_>) -> Result<(), String> {
        ahead.ahead(self.room(), self.hold_after())
    }

    /// Runs one tick: placements, one prefill chunk (unless `hold`, rank 0's
    /// [`Self::hold_prefill`], keeps a long one back), one decode step. The decode step calls
    /// `ahead` with the next tick's room and hold once its device work is queued.
    ///
    /// # Errors
    /// A step failed: the ranks may have desynchronised, so the group cannot continue.
    pub(super) fn tick(&mut self, hold: bool, ahead: Ahead<'_>) -> Result<Vec<Emission>, String> {
        self.ticks += 1;
        let started = Instant::now();
        self.tick_started = started;
        self.tick_chunk = false;
        self.read_wait_ms = 0.0;
        let mut out = Vec::new();
        self.place(&mut out)?;
        self.show_lanes();
        // Rank 0's hold for this tick (the value every rank runs): a decision, recorded with the
        // placement it followed, as the replay records it.
        self.traced(Decision::Hold { hold });
        // Every rank takes the same branches in the prompt half: the rows left and what decodes
        // are the scheduler's state, and `hold` is rank 0's.
        let (decoding_before, placed) = (self.decoding(), out.len());
        let mut ticking = Ticking {
            batch: self,
            out: &mut out,
            prefilled: None,
        };
        let long_chunk = tick_prefill(&mut ticking, hold)?;
        let prefilled = ticking.prefilled;
        self.tick_chunk = long_chunk.is_some();
        let prefill_ms = started.elapsed().as_secs_f64() * 1e3;
        // A prompt that ended with nothing else decoding sends its first token now
        // ([first_token_tick]); a sequence that ended its rows with no token to send decodes on.
        let first_token = out[placed..]
            .iter()
            .any(|emission| !emission.tokens.is_empty())
            && first_token_tick(decoding_before, self.decoding());
        let batch = if first_token {
            0
        } else {
            // Other sequences decode in this tick: a prompt that just ended sends its first
            // token before their step, not after it.
            for emission in first_tokens(&mut out, placed) {
                let scores = self.take_scores(emission.seq, emission.tokens.len());
                if !ahead.first(emission.seq, &emission.tokens, &scores) {
                    self.scores
                        .splice(0..0, scores.into_iter().map(|row| (emission.seq, row)));
                    out.push(emission);
                }
            }
            self.decode(&mut out, ahead)?
        };
        // The decode step reads its tokens back, so the tick's wall time covers its device work.
        let tick_ms = started.elapsed().as_secs_f64() * 1e3;
        self.share_clock.settle(long_chunk, tick_ms);
        if self.trace {
            let (held, budget) = self.device.lane_memory();
            println!(
                "batch: tick {} seqs {} prefill {prefilled:?} {prefill_ms:.1} ms (reads {:.1} ms) decode {batch} rows {:.1} ms lanes {} of {} MiB",
                self.ticks,
                self.seqs.len(),
                self.read_wait_ms,
                started.elapsed().as_secs_f64() * 1e3 - prefill_ms,
                held >> 20,
                budget >> 20,
            );
        }
        self.seqs.retain(|seq| !seq.done);
        // A turn's share of the pages rank 0's keep hands the store, more when nothing runs.
        let budget = if self.seqs.is_empty() {
            sparkflash_runtime::IDLE_BUDGET
        } else {
            sparkflash_runtime::BUSY_BUDGET
        };
        self.keep_call(KeepCall::Pump(budget))?;
        self.keep_awake();
        // The tick's decisions are complete now; write them before the next tick can fail.
        if let Some(trace) = self.tick_trace.as_mut() {
            trace.flush();
        }
        self.slide()?;
        self.show_lanes();
        Ok(out)
    }

    /// Gives back the window ring rows a long running sequence no longer reads
    /// ([DeviceLayer::lane_window_floor]).
    fn slide(&mut self) -> Result<(), String> {
        if !self.attached {
            return Ok(());
        }
        for seq in &self.seqs {
            let Some(lane) = seq.lane else {
                continue;
            };
            let floor = self.device.lane_window_floor(lane, seq.pos);
            if floor > self.device.lane_floor(lane) {
                self.device.slide_lane(lane, floor)?;
            }
        }
        Ok(())
    }

    /// Runs `request` alone to its end: `on_step(tokens, last)` gets each step's tokens, and a
    /// false answer on a step that is not the last ends it (Aborted) before the next.
    ///
    /// # Errors
    /// A step failed, or the device cannot serve the request.
    pub(super) fn run_one(
        &mut self,
        request: &super::spec::SpecRequest<'_>,
        on_step: &mut super::spec::OnStep<'_>,
    ) -> Result<SpecOutcome, String> {
        let id = u64::MAX;
        self.admit_seq(
            id,
            request.prompt,
            &[],
            request.max_new,
            request.sampler,
            request.stop_ids,
            request.exact,
            None,
        )?;
        loop {
            for emission in self.tick(false, &mut NoLink)? {
                let last = emission.done.is_some();
                let go = on_step(&emission.tokens, last)?;
                if let Some(done) = emission.done {
                    return done;
                }
                if !go {
                    return self
                        .cancel(id)?
                        .ok_or_else(|| "the request left the scheduler".to_owned());
                }
            }
        }
    }

    /// The boot warm-up: a bulk and an exact-path request together (so the plain batched step runs
    /// too), before the first client, so it does not pay the lazy module loads and first-use
    /// collective setup. Every rank runs the same ids; the lanes are given up after.
    ///
    /// # Errors
    /// A step failed.
    /// Builds the dense seven-bit copies of the planes noted since
    /// [sparkflash_kernels::mxfp8_gemv_launch::note_seven_bit_planes] on this rank's device.
    pub(super) fn build_seven_bit(
        &self,
    ) -> Result<sparkflash_kernels::mxfp8_gemv_launch::SevenBitImages, String> {
        sparkflash_kernels::mxfp8_gemv_launch::build_seven_bit_images(self.device.cuda)
    }

    pub(super) fn warm_up(&mut self) -> Result<(), String> {
        let greedy = Sampler::GREEDY;
        for (index, len) in [bulk_min().max(1024), 40].into_iter().enumerate() {
            let len = len.min(self.room);
            // Folded into the plan's vocabulary: a smaller one (the second shape's) would
            // otherwise read past its embedding table; the released ids are unchanged.
            let vocab = crate::plan::vocab() as u32;
            let ids: Vec<u32> = (0..len as u32)
                .map(|i| (1000 + i.wrapping_mul(7919) % 90_000) % vocab)
                .collect();
            self.admit_seq(
                u64::MAX - index as u64,
                &ids,
                &[],
                8,
                greedy,
                &[],
                true,
                None,
            )?;
        }
        while !self.idle() {
            for emission in self.tick(false, &mut NoLink)? {
                if let Some(Err(error)) = emission.done {
                    return Err(format!("warm-up: {error}"));
                }
            }
        }
        for lane in 0..self.lanes.len() {
            self.forget(lane)?;
        }
        Ok(())
    }

    /// Lane `lane` holds nothing any more (its memory goes back to the pool). A state store
    /// is handed what it holds first ([KeepCall::Overwriting]).
    fn forget(&mut self, lane: usize) -> Result<(), String> {
        self.keep_call(KeepCall::Overwriting(lane, 0))?;
        self.lanes[lane].resident.clear();
        self.lanes[lane].spans.clear();
        self.lanes[lane].named = Arc::default();
        self.lanes[lane].skip_end = 0;
        self.lanes[lane].live = None;
        self.lanes[lane].prompt_point = None;
        if self.attached {
            self.device.release_lane(lane)?;
        }
        Ok(())
    }

    /// Binds rank 0's state store to the scheduler's lanes, on every rank alike
    /// ([GroupKeep::open]); nothing when rank 0 has none. A scheduler that cannot hand its
    /// lanes to a store refuses the pool rather than serve without it.
    ///
    /// # Errors
    /// The refusal, or the transport failed.
    pub(super) fn open_keep(&mut self) -> Result<(), String> {
        let attached = self.attached;
        let recurrent = self.device.has_recurrent();
        let stated = self.draft.and_then(DeviceLayer::stated_draft);
        let keep = GroupKeep::open(
            self.inputs.transport,
            self.device,
            self.lanes.len(),
            self.decoder_skip,
            stated,
            |store| {
                let uses = store.uses();
                if !attached {
                    return Some(
                        "this run steps one sequence and keeps no lanes (SPARKFLASH_LANES)"
                            .to_owned(),
                    );
                }
                if uses.fork && (recurrent || stated.is_some()) {
                    // A recurrent state and a stated drafter's are kept at points of their own,
                    // not wherever a prompt's chunk ends.
                    return store
                        .refuse_forks("this scheduler leaves no state in the middle of a prompt")
                        .err();
                }
                None
            },
        )?;
        if keep.is_some()
            && let Some(stated) = stated
        {
            stated.keep_points(self.device.resume_step());
        }
        if let Some(store) = keep
            .as_ref()
            .and_then(GroupKeep::keep)
            .map(sparkflash_runtime::Keep::store)
        {
            let uses = store.uses();
            let named: Vec<&str> = [
                (uses.resume, "resume"),
                (uses.record, "record"),
                (uses.spill, "spill"),
                (uses.fork, "fork"),
            ]
            .into_iter()
            .filter_map(|(on, name)| on.then_some(name))
            .collect();
            println!(
                "sparkflash serve: sequence states in the {} ({}), every rank's share through rank 0",
                store.describe(),
                named.join(",")
            );
        }
        self.keep = keep;
        self.show_lanes();
        Ok(())
    }

    /// Whether this rank holds the group's state store.
    fn stores(&self) -> bool {
        self.keep.as_ref().is_some_and(|keep| keep.keep().is_some())
    }

    /// Where a prompt that shares lane `lane`'s beginning resumes on it.
    fn lane_resume(&self, lane: usize) -> LaneResume {
        let held = &self.lanes[lane];
        LaneResume {
            step: self.device.resume_step(),
            decoder: self.decoder_skip.then(|| (held.skip_end, decoder_warm())),
            recurrent: self
                .device
                .has_recurrent()
                .then(|| (self.device.recurrent_point(lane), held.live)),
            floor: self.device.lane_floor(lane),
            window: self.device.lane_window_need(),
        }
    }

    /// Shows the requests that ask the state store what the lanes hold now
    /// ([crate::device_link::lanes_hold]); nothing on a rank with no store.
    fn show_lanes(&self) {
        let Some(group) = self.keep.as_ref().filter(|group| group.keep().is_some()) else {
            return;
        };
        // A drafter's own rows may let a copy start below the point a recurrent state was saved
        // at, and such a copy is not taken ([Self::adopt]).
        let copies = self.attached && !(self.device.has_recurrent() && group.drafts_beside());
        let lanes = if self.reuse {
            self.lanes
                .iter()
                .enumerate()
                .map(|(index, lane)| HeldLane {
                    ids: Arc::clone(&lane.named),
                    rows: self
                        .seqs
                        .iter()
                        .find(|seq| !seq.done && seq.lane == Some(index))
                        .map_or(lane.resident.len(), |seq| seq.pos),
                    free: lane.seq.is_none(),
                    used: lane.used,
                    resume: self.lane_resume(index),
                })
                .collect()
        } else {
            Vec::new()
        };
        crate::device_link::show_lanes(LaneTable {
            lanes,
            min_rows: self.prefix_reuse_min_rows,
            copies,
        });
    }

    /// Runs `call` on the group's keep ([GroupKeep::call]); nothing without one.
    fn keep_call(&mut self, call: KeepCall) -> Result<(), String> {
        let Some(group) = self.keep.as_mut() else {
            return Ok(());
        };
        let device: &DeviceLayer<'_> = self.device;
        let stated = self.draft.and_then(DeviceLayer::stated_draft);
        let lanes = &self.lanes;
        group.call(self.inputs.transport, (device, stated), call, |lane| {
            let held = &lanes[lane];
            LaneView {
                resident: &held.resident,
                spans: &held.spans,
                point: kept_point(device, held, lane),
                word: held.skip_end,
            }
        })
    }

    /// Lane `lane` takes up the state of sequence `index`'s first `at` positions from the store
    /// ([GroupKeep::import]) for a prompt to `target`: what the lane held goes first, handed to
    /// the store. Under the decoder skip the state's word is the lane's skip end, and a state
    /// the lane would not resume at itself ([decoder_resume]: its decoder windows not whole, the
    /// prompt's rest too short to warm them) is not taken. Held when every rank took it; the
    /// lane then holds those positions and their recurrent point. The state is taken only once
    /// the sequence can be placed on it, idle lanes giving their memory back first: one taken
    /// before that stood on an idle lane, the first whose memory a running sequence took.
    fn take_state(
        &mut self,
        index: usize,
        lane: usize,
        at: usize,
        target: usize,
    ) -> Result<Taken, String> {
        let bulk = self.bulk_from(target, at);
        let end = target + draft::draft_block() + self.k + 2;
        if self.device.lane_fits(end, self.lane_ahead(bulk)) && !self.admits(end, bulk) {
            return Ok(Taken::NoRoom);
        }
        self.forget(lane)?;
        loop {
            let Some(group) = self.keep.as_ref() else {
                return Ok(Taken::Refused);
            };
            if group.back(self.device, lane, at)? {
                break;
            }
            if !self.reclaim(lane)? {
                self.device.release_lane(lane)?;
                let running = self.seqs.iter().any(|seq| !seq.done && seq.lane.is_some());
                return Ok(if running {
                    Taken::NoRoom
                } else {
                    Taken::Refused
                });
            }
        }
        let image = self.seqs[index].state.clone();
        let Some(group) = self.keep.as_mut() else {
            return Ok(Taken::Refused);
        };
        let decoder_skip = self.decoder_skip;
        let stated = self.draft.and_then(DeviceLayer::stated_draft);
        let word = group.import(
            self.inputs.transport,
            (&mut *self.device, stated),
            lane,
            at,
            image.as_deref(),
            |skip_end| {
                let start = if decoder_skip {
                    decoder_resume(skip_end, at, target, decoder_warm())
                } else {
                    at
                };
                if start == at {
                    Ok(())
                } else {
                    Err(format!(
                        "its decoder rows start at {skip_end}, and a prompt to {target} would run \
                         them again from {start}"
                    ))
                }
            },
        )?;
        let taken = word.is_some();
        let seq = &self.seqs[index];
        let ids = seq.tokens[..at].to_vec();
        let spans = seq.spans_below(at);
        if let Some(keep) = group.keep_mut() {
            if taken {
                self.lanes[lane].named = Arc::from(state_ids(&ids, spans.iter().copied()));
                keep.took(lane, &self.lanes[lane].named);
            }
            keep.resumed(taken);
        }
        if !taken {
            // A share some rank could not take leaves the lane's memory as it stands.
            self.forget(lane)?;
            return Ok(Taken::Refused);
        }
        self.lanes[lane].resident = ids;
        self.lanes[lane].spans = spans;
        self.lanes[lane].used = self.ticks;
        self.lanes[lane].skip_end = word.unwrap_or(0).min(at);
        if let Some(draft) = self.draft {
            self.device.draft_forget(draft, lane);
        }
        Ok(Taken::Held)
    }

    /// Sequence `index`, on `lane` and about to run up to `ahead` rows of its prompt, leaves its
    /// state in the store where it stands when those rows may run past its fork: the next prompt
    /// that parts from the store's sequences there resumes from it. The prompt is not cut at the
    /// fork, so its own rows run in the chunks they would have, and a prompt resumed here runs
    /// the rest in those same chunks.
    fn leave_fork(&mut self, index: usize, lane: usize, ahead: usize) -> Result<(), String> {
        let seq = &mut self.seqs[index];
        let at = seq.pos;
        if seq.fork.is_none_or(|fork| at + ahead <= fork) {
            return Ok(());
        }
        let past = seq.fork.take().is_some_and(|fork| at > fork);
        if past || at == 0 || self.device.resume_boundary(at) != at {
            return Ok(());
        }
        let Some(group) = self.keep.as_mut() else {
            return Ok(());
        };
        let device: &DeviceLayer<'_> = self.device;
        let stated = self.draft.and_then(DeviceLayer::stated_draft);
        let seq = &self.seqs[index];
        let spans = seq.spans_below(at);
        let word = self.lanes[lane].skip_end;
        group.call(
            self.inputs.transport,
            (device, stated),
            KeepCall::Forked(lane, at),
            |_| LaneView {
                resident: &seq.tokens[..at],
                spans: &spans,
                point: None,
                word,
            },
        )
    }

    /// Points the device at lane `lane` for a step of its own.
    fn enter(&mut self, lane: usize) -> Result<(), String> {
        self.device.clear_segments();
        if self.attached {
            self.device.select_lane(lane)?;
        }
        Ok(())
    }

    /// Ends sequence `index` (it stays in `seqs`, marked done) and gives its lane up with the
    /// state of positions `..valid`. `settled` says the lane's recurrent state stands at `valid`
    /// (a step's rows ended there and nothing ran past it): the lane then keeps it as its live
    /// point when `valid` is a resume boundary.
    fn end(
        &mut self,
        index: usize,
        finish: DeviceFinish,
        valid: usize,
        settled: bool,
    ) -> Result<SpecOutcome, String> {
        let live = (settled
            && self.device.has_recurrent()
            && valid > 0
            && self.device.resume_boundary(valid) == valid)
            .then_some(valid);
        let id = self.seqs[index].id;
        self.drop_reads(id)?;
        self.device.vision_release(id);
        let stores = self.stores();
        let seq = &mut self.seqs[index];
        seq.done = true;
        if self.print && seq.steps > 0 {
            let per = |total: f64| total / seq.steps as f64;
            let by_depth: Vec<String> = seq
                .reached
                .iter()
                .take_while(|(reached, _)| *reached > 0)
                .map(|&(reached, took)| {
                    format!("{:.0}", 100.0 * f64::from(took) / f64::from(reached))
                })
                .collect();
            println!(
                "spec request {id}: {} steps, {:.3} tokens a step, {:.2} drafts verified a step, \
                 draft {:.2} ms a step, verify {:.2} ms a step, taken by depth % {}, \
                 echoes {} steps kept {}",
                seq.steps,
                (seq.accepted + seq.steps) as f64 / seq.steps as f64,
                per(seq.verified as f64),
                per(seq.draft_ms),
                per(seq.verify_ms),
                by_depth.join("/"),
                seq.echoed.0,
                seq.echoed.1,
            );
        }
        if let Some(index_lane) = seq.lane.take() {
            let lane = &mut self.lanes[index_lane];
            lane.seq = None;
            lane.used = self.ticks;
            lane.resident.clear();
            lane.live = live.filter(|&at| at <= seq.tokens.len());
            let valid = valid.min(seq.tokens.len());
            lane.resident.extend_from_slice(&seq.tokens[..valid]);
            lane.spans = seq.spans_below(valid);
            if stores {
                lane.named = Arc::from(state_ids(&lane.resident, lane.spans.iter().copied()));
            }
            self.keep_call(KeepCall::Parked(index_lane))?;
        }
        let resumes = self
            .keep
            .as_ref()
            .and_then(GroupKeep::keep)
            .is_some_and(|keep| keep.store().uses().resume);
        let seq = &self.seqs[index];
        let reused = seq.reused.unwrap_or(0);
        Ok(SpecOutcome {
            emitted: seq.tokens[seq.prompt_len..].to_vec(),
            finish,
            prefill_ms: seq.prefill_ms,
            decode_ms: seq
                .decode_started
                .map_or(0.0, |started| started.elapsed().as_secs_f64() * 1e3),
            steps: seq.steps,
            accepted_total: seq.accepted,
            verified_total: seq.verified,
            draft_ms: seq.draft_ms,
            verify_ms: seq.verify_ms,
            phase: seq.phase_ms,
            adaptive: seq.policy.is_adaptive(),
            reused,
            stored: resumes.then_some(seq.stored.min(reused)),
        })
    }

    /// Waits for (and drops) any reads in flight for sequence `id`.
    fn drop_reads(&mut self, id: u64) -> Result<(), String> {
        if self.ahead.as_ref().is_some_and(|(seq, _, _)| *seq == id) {
            self.wait_ahead()?;
        }
        if self
            .prefill_next
            .iter()
            .chain(&self.ple_next)
            .chain(self.prefill_more.iter().flatten())
            .any(|next| next.seq == id)
        {
            self.wait_prefill_next()?;
        }
        Ok(())
    }

    /// Waits for the anchor reads in flight: they land in the decode staging.
    fn wait_ahead(&mut self) -> Result<(), String> {
        if let (Some((_, _, task)), Some(reads)) = (self.ahead.take(), self.pools.decode.as_ref()) {
            reads.wait_all(&task)?;
        }
        Ok(())
    }

    /// Waits for (and drops) the next bulk chunks' reads in flight.
    fn wait_prefill_next(&mut self) -> Result<(), String> {
        self.wait_prefill_more()?;
        if let Some(reads) = self.pools.prefill.as_ref() {
            for next in [self.prefill_next.take(), self.ple_next.take()]
                .into_iter()
                .flatten()
            {
                reads.wait_all(&next.task)?;
            }
        }
        Ok(())
    }

    fn wait_prefill_more(&mut self) -> Result<(), String> {
        for slot in 0..self.prefill_more.len() {
            self.wait_prefill_slot(slot)?;
        }
        Ok(())
    }

    fn wait_prefill_slot(&mut self, slot: usize) -> Result<(), String> {
        if let (Some(next), Some(reads)) = (
            self.prefill_more.get_mut(slot).and_then(Option::take),
            self.pools.prefill.as_ref(),
        ) {
            reads.wait_all(&next.task)?;
        }
        Ok(())
    }

    /// Whether sequence `index`'s bulk ticks run several chunks at once ([`Self::prefill_bulk`]):
    /// with more rows states, the collective stream and nothing decoding (a tick with decoders runs
    /// one short chunk), and without images (their tower rows are a single chunk's). Every rank
    /// answers alike.
    fn pairs(&self, index: usize, decoding: bool) -> bool {
        !decoding && self.states_pair() && self.seqs[index].images.is_empty()
    }

    /// Whether the bulk rows states can run chunks together at all
    /// ([`DeviceLayer::prefill_layers_paired`]): more than one, the collective stream open, and
    /// each with its bulk buffers (a stated stack's states open none, so its prompts run a chunk
    /// a tick). Every rank answers alike.
    fn states_pair(&self) -> bool {
        !self.inputs.bulk_more.is_empty()
            && self.device.bulk_comm_open()
            && self
                .inputs
                .bulk
                .into_iter()
                .chain(self.inputs.bulk_more)
                .all(|state| state.bulk.is_some())
    }

    /// Sequence `index` ends here with `finish` and the state of `..valid`: its emission.
    fn finish(
        &mut self,
        index: usize,
        finish: DeviceFinish,
        valid: usize,
        settled: bool,
        tokens: Vec<u32>,
        out: &mut Vec<Emission>,
    ) -> Result<(), String> {
        if let Some(ge) = self.global_echoes.as_mut() {
            ge.learn(&self.seqs[index].tokens, HASH_SENTINEL);
        }
        let seq = &self.seqs[index];
        if seq.steps > 0
            && let Some(copies) = seq.copies.as_ref()
        {
            self.learnt = Some((seq.policy.clone(), copies.odds.clone()));
        }
        let outcome = self.end(index, finish, valid, settled)?;
        out.push(Emission {
            seq: self.seqs[index].id,
            tokens,
            done: Some(Ok(outcome)),
        });
        Ok(())
    }

    /// Ends sequence `index` with the error its constraint recorded ([`Seq::constrain`]), keeping
    /// its first `valid` positions for reuse like any other end.
    fn refuse(
        &mut self,
        index: usize,
        valid: usize,
        out: &mut Vec<Emission>,
    ) -> Result<(), String> {
        let error = self.seqs[index].refused.take().unwrap_or_default();
        self.end(index, DeviceFinish::Aborted, valid, false)?;
        out.push(Emission {
            seq: self.seqs[index].id,
            tokens: Vec::new(),
            done: Some(Err(error)),
        });
        Ok(())
    }

    /// Gives free lanes to the waiting sequences, oldest first.
    fn place(&mut self, out: &mut Vec<Emission>) -> Result<(), String> {
        loop {
            let Some(index) = self
                .seqs
                .iter()
                .position(|seq| !seq.done && seq.phase == Phase::Waiting)
            else {
                return Ok(());
            };
            let target = self.seqs[index].target();
            let wanted = &self.seqs[index].tokens[..target];
            let images = &self.seqs[index].images;
            let free = (0..self.lanes.len()).filter(|&lane| self.lanes[lane].seq.is_none());
            let wanted_by_others = self.wanted_lanes(Some(index));
            // The longest shared prefix, else the least recently used lane. A short match against
            // a lane holding a long prefix keeps the prefix: that lane is passed over (the least
            // recently used empty lane takes the sequence) so the next turn that does share the
            // prefix still finds it. A match of `PREFIX_REUSE_MIN_ROWS` rows or more is always
            // used, and so is any match on a lane holding fewer.
            // SPARKFLASH_PREFIX_REUSE_MIN_ROWS moves the floor (`0` reuses every match).
            let Some(picked) = pick_lane(free.map(|lane| {
                let held = &self.lanes[lane];
                let raw_shared = if self.reuse {
                    common_prefix(&held.resident, &held.spans, wanted, images)
                } else {
                    0
                };
                LaneCandidate {
                    lane,
                    shared: reusable_shared(
                        raw_shared,
                        held.resident.len(),
                        self.prefix_reuse_min_rows,
                    ),
                    // One a later sequence waits for goes after every other.
                    used: if wanted_by_others[lane] {
                        held.used | WANTED
                    } else {
                        held.used
                    },
                }
            })) else {
                return Ok(());
            };
            let (lane, shared) = (picked.lane, picked.shared);
            // At least the prompt's last row runs, for the first token's logits.
            let cap = if self.seqs[index].emitted() == 0 {
                target - 1
            } else {
                target
            };
            let resume = self.lane_resume(lane);
            let mut start = resume.start(shared, cap, target);
            // A lane whose window rings slid past the resume point cannot resume there (the rows
            // start reads need both windows, the layers' and the drafter's, behind it).
            if resume.slid(start) {
                self.forget(lane)?;
                start = 0;
            }
            // A state from the store that is ahead of what the lane resumes from by itself is
            // taken up instead (the same decision on every rank), and the prompt's last row
            // still runs. The sequence keeps the state until it is placed.
            if let Some(at) = self.seqs[index].state_at
                && at > start
                && at < target
            {
                start = match self.take_state(index, lane, at, target)? {
                    Taken::Held => {
                        self.seqs[index].stored = at - start;
                        at
                    }
                    Taken::Refused => {
                        self.seqs[index].state_at = None;
                        self.seqs[index].state = None;
                        0
                    }
                    // It waits for a running sequence's memory.
                    Taken::NoRoom => return Ok(()),
                };
            }
            let bulk = self.bulk_from(target, start);
            // A long prompt's lane grows a tick's rows at a time as it prefills (its window rows
            // sliding back behind it), so placing it backs the first tick only; one that cannot
            // fit even alone is refused now, not at the end of its prefill.
            let end = target + draft::draft_block() + self.k + 2;
            let ahead = self.tick_rows(bulk, false);
            let outgrew = self.seqs[index].outgrew;
            let fits = outgrew.is_none() && self.device.lane_fits(end, self.lane_ahead(bulk));
            if fits && !self.admits(end, bulk) {
                // It waits for a running sequence's memory rather than take it mid-run.
                return Ok(());
            }
            if !fits
                || !self.grow(
                    lane,
                    end.min(start + ahead + draft::draft_block() + self.k + 2),
                )?
            {
                if fits && self.seqs.iter().any(|seq| !seq.done && seq.lane.is_some()) {
                    // It waits for a running sequence's memory.
                    return Ok(());
                }
                let id = self.seqs[index].id;
                self.seqs[index].done = true;
                let error = match outgrew {
                    Some(rows) => format!(
                        "a sequence of {target} tokens outgrew the device's lane memory at {rows} \
                         positions while it ran alone (runtime.lane_memory_mb, \
                         SPARKFLASH_LANE_MEMORY_MB)"
                    ),
                    None => format!(
                        "a sequence of {target} tokens does not fit the device's lane memory (SPARKFLASH_LANE_MEMORY_MB)"
                    ),
                };
                if self.inputs.rank == 0 {
                    eprintln!("batch: refused sequence {id}: {error}");
                }
                out.push(Emission {
                    seq: id,
                    tokens: Vec::new(),
                    done: Some(Err(error)),
                });
                continue;
            }
            // The lane is about to lose its positions past `start` and its saved point: a state
            // store is handed what it holds first.
            self.keep_call(KeepCall::Overwriting(lane, start))?;
            self.enter(lane)?;
            self.device.rewind_rows(start);
            // The live state already stands at a live point; a saved one is put back.
            if start == 0 || self.lanes[lane].live != Some(start) {
                self.device.recurrent_resume(lane, start)?;
            }
            // A prompt that adds few rows keeps the lane's point where it resumed: the state
            // standing there is saved now (a point put back is already the saved one), and the
            // prefill runs to the prompt's end uncut.
            let saved =
                self.device.has_recurrent() && saves_at_start(start, target, SAVE_AT_START_ROWS);
            if saved && self.device.recurrent_point(lane) != Some(start) {
                self.device.recurrent_save(lane, start)?;
            }
            self.seqs[index].saved = saved;
            let id = self.seqs[index].id;
            let named = self.stores().then(|| {
                let seq = &self.seqs[index];
                Arc::from(state_ids(&seq.tokens[..target], seq.spans_below(target)))
            });
            let prompt_point = self.prompt_point(target);
            // A state store keeps the lane at its prompt's point (a recurrent stack's at its
            // prefill's save): the drafter keeps what that point needs from the prefill.
            if self.keep.is_some()
                && let Some(stated) = self.draft.and_then(DeviceLayer::stated_draft)
            {
                let point = prompt_point.or_else(|| self.save_point(index, target));
                stated.pin_point(self.device, lane, start, point)?;
            }
            let lane_state = &mut self.lanes[lane];
            lane_state.live = None;
            lane_state.prompt_point = prompt_point;
            lane_state.seq = Some(id);
            lane_state.resident.truncate(start);
            lane_state.spans.retain(|span| span.start < start);
            lane_state.named = named.unwrap_or_default();
            // The lane's rows turn at the prompt's image positions (a stack with the multimodal
            // rotary) from here on.
            let spans: Vec<_> = self.seqs[index]
                .images
                .iter()
                .map(|image| image.span)
                .collect();
            self.device.set_lane_rotary(lane, &spans)?;
            let seq = &mut self.seqs[index];
            seq.state_at = None;
            seq.state = None;
            seq.lane = Some(lane);
            seq.pos = start;
            seq.reused.get_or_insert(start);
            seq.phase = if start == target {
                Phase::Decode
            } else {
                Phase::Prefill { target, bulk }
            };
            let id = seq.id;
            self.traced(Decision::Place {
                seq: id,
                lane,
                shared,
                start,
                target,
                bulk,
            });
        }
    }

    /// Whether the budget holds a sequence of `end` rows beside what every running sequence is
    /// counted for ([DeviceLayer::lane_promise]). A sequence placed without that room grew until
    /// the budget was spent and a running sequence was preempted, its prompt's rows recomputed
    /// from the start (and preempted again by the next one to grow). A sequence with nothing
    /// running beside it is always placed: the placement refuses one that cannot fit alone.
    fn admits(&self, end: usize, bulk: bool) -> bool {
        let Some((own, budget)) = self.device.lane_promise(end, self.lane_ahead(bulk)) else {
            return true;
        };
        let mut running = self
            .seqs
            .iter()
            .filter(|seq| !seq.done && seq.lane.is_some())
            .peekable();
        if running.peek().is_none() {
            return true;
        }
        let held: usize = running
            .map(|seq| {
                let bulk = matches!(seq.phase, Phase::Prefill { bulk: true, .. });
                let rows = seq.target().max(seq.tokens.len()) + draft::draft_block() + self.k + 2;
                self.device
                    .lane_promise(rows, self.lane_ahead(bulk))
                    .map_or(0, |(chunks, _)| chunks)
            })
            .sum();
        own + held <= budget
    }

    /// Where a prefill to `target` saves a recurrent stack's state: the last resume boundary
    /// ([DeviceLayer::resume_step]) before the prompt's end, the latest point a later prompt can
    /// resume from (`None` for a stack with no recurrent block, or a prompt too short to hold
    /// one). This is the base's "save at the prompt's end" at its resume granularity: the rows
    /// resume only on a boundary, so a save past the last one could never be resumed from, and
    /// the prompt's last row always runs for its first token's logits. A prompt one rows forward
    /// covers saves nothing: a prompt that shares it runs that forward again. Nor does a prompt
    /// whose lane kept its point at the row it resumed from ([saves_at_start]).
    fn save_point(&self, index: usize, target: usize) -> Option<usize> {
        if !self.device.has_recurrent() || self.seqs[index].saved {
            return None;
        }
        save_point(target, self.device.resume_step(), R_MAX)
    }

    /// Where a stack with no recurrent block keeps the state of a prompt to `target` for a state
    /// store ([kept_point], [prompt_point]).
    fn prompt_point(&self, target: usize) -> Option<usize> {
        if self.device.has_recurrent() {
            return None;
        }
        prompt_point(target, self.device.resume_step())
    }

    /// Whether a prefill from `start` to `target` takes the bulk chunks.
    fn bulk_from(&self, target: usize, start: usize) -> bool {
        bulk_from(
            target,
            start,
            self.inputs.bulk.is_some(),
            self.exchange.is_some(),
            self.exact_prefill,
            bulk_min(),
        )
    }

    /// The layers prompt rows p..p+n of a prefill to `target` on `lane` (entered) run: all of them,
    /// or the encoder's when the rows end before the last [`decoder_warm`]. Notes the choice on the
    /// lane; rows that skip the decoder layers still count as appended to their caches.
    fn prefill_layers(&mut self, lane: usize, p: usize, n: usize, target: usize) -> usize {
        let decoder = !self.decoder_skip || runs_decoder(p, n, target, decoder_warm());
        let skip_end = &mut self.lanes[lane].skip_end;
        *skip_end = skip_end_after(*skip_end, p, n, decoder);
        if decoder {
            self.inputs.staged.len()
        } else {
            let encoder_layers = encoder_layers();
            self.device.skip_rows(encoder_layers, p + n);
            encoder_layers
        }
    }

    /// Notes on `state`, whose bulk chunk p..p+n of a prefill to `target` has just begun, where
    /// its decoder layers' rows start to matter ([DeviceLayer::stair_rows]).
    fn stair(&self, state: &RowsState, p: usize, n: usize, target: usize) {
        let warm = decoder_warm();
        state.stair_from.set(
            (self.decoder_stair && runs_decoder(p, n, target, warm))
                .then(|| (p, target as isize - warm as isize)),
        );
    }

    /// Sequence `index`, about to prefill from its position, takes the state of the positions it
    /// shares with another lane when that lane holds more of them than its own (sequences that
    /// share a system prompt, admitted together, prefill it once): the rows are copied, not run
    /// again.
    fn adopt(&mut self, index: usize) -> Result<(), String> {
        let seq = &self.seqs[index];
        let (Phase::Prefill { target, .. }, Some(own)) = (seq.phase, seq.lane) else {
            return Ok(());
        };
        if !self.reuse || !self.attached {
            return Ok(());
        }
        let wanted = &seq.tokens[..target];
        let mut best: Option<(usize, usize)> = None;
        for (lane, held) in self.lanes.iter().enumerate() {
            if lane == own {
                continue;
            }
            let shared = match held.seq {
                // A running sequence's lane holds the positions below its own.
                Some(id) => {
                    let Some(other) = self.seqs.iter().find(|other| other.id == id) else {
                        continue;
                    };
                    let spans = other.spans_below(other.pos);
                    common_prefix(&other.tokens[..other.pos], &spans, wanted, &seq.images)
                }
                None => common_prefix(&held.resident, &held.spans, wanted, &seq.images),
            };
            if best.is_none_or(|(most, _)| shared > most) {
                best = Some((shared, lane));
            }
        }
        let Some((shared, src)) = best else {
            return Ok(());
        };
        // At least the prompt's last row runs, for the first token's logits.
        let cap = if seq.emitted() == 0 {
            target - 1
        } else {
            target
        };
        let resume = self.lane_resume(src).copied(self.device.lane_floor(own));
        let mut start = resume.start(shared, cap, target);
        let skip_end = self.lanes[src].skip_end;
        let recurrent = self.device.has_recurrent();
        // A drafter whose lane state lives beside the lane's memory resumes only where that state
        // can be carried; a recurrent state stays at the point `src` saved.
        if let Some(draft) = self.draft {
            let carried = self
                .device
                .resume_boundary(self.device.draft_adopt_start(draft, src, start, shared));
            if recurrent && carried != start {
                return Ok(());
            }
            start = carried;
        }
        if start < seq.pos + ADOPT_MIN || resume.slid(start) {
            return Ok(());
        }
        if !self.device.copy_lane_prefix(own, src, start)? {
            return Ok(());
        }
        if recurrent {
            self.device.recurrent_adopt(own, src, start)?;
        }
        if let Some(draft) = self.draft {
            self.device.draft_adopt(draft, own, src, start)?;
        }
        self.lanes[own].skip_end = skip_end;
        let bulk = self.bulk_from(target, start);
        let seq = &mut self.seqs[index];
        seq.pos = start;
        seq.phase = Phase::Prefill { target, bulk };
        seq.reused = Some(seq.reused.unwrap_or(0).max(start));
        Ok(())
    }

    /// The most rows one tick's prefill of a sequence runs (a bulk chunk, or exact rows steps):
    /// its lane is backed that far ahead. A busy chunk may take a tail too short for a chunk of
    /// its own ([`bulk_rows`]).
    fn tick_rows(&self, bulk: bool, decoding: bool) -> usize {
        tick_rows(&self.tick_rows_config(), self.bulk_cap(), bulk, decoding)
    }

    /// The row caps [tick_rows] and [bulk_budget] read.
    fn tick_rows_config(&self) -> TickRows {
        TickRows {
            busy_chunk: self.busy_chunk,
            busy_exact_steps: self.busy_exact_steps,
            exact_tick_rows: EXACT_TICK_ROWS,
            rows_max: R_MAX,
            chunk_min: bulk_min(),
        }
    }

    /// The bulk rows state's capacity, when the run has one.
    fn bulk_cap(&self) -> Option<usize> {
        self.inputs.bulk.map(|state| state.cap)
    }

    /// The bulk chunk a tick runs and the most it may stretch to ([`bulk_rows`]).
    fn bulk_budget(&self, decoding: bool) -> (usize, usize) {
        bulk_budget(&self.tick_rows_config(), self.bulk_cap(), decoding)
    }

    /// Backs lane `lane` for `rows` positions, taking memory back from free lanes (least recently
    /// used first) when the budget is spent. False when even that is not enough.
    fn grow(&mut self, lane: usize, rows: usize) -> Result<bool, String> {
        if !self.attached {
            return Ok(true);
        }
        loop {
            if self.device.ensure_lane(lane, rows)? {
                return Ok(true);
            }
            if !self.reclaim(lane)? {
                return Ok(false);
            }
        }
    }

    /// Takes the memory of one free lane besides `lane` back: the least recently used, and one a
    /// waiting sequence goes on from only after every other. False when no free lane holds any.
    fn reclaim(&mut self, lane: usize) -> Result<bool, String> {
        let wanted = self.wanted_lanes(None);
        let idle = (0..self.lanes.len())
            .filter(|&other| {
                other != lane
                    && self.lanes[other].seq.is_none()
                    && self.device.lane_backed(other) > 0
            })
            .min_by_key(|&other| (wanted[other], self.lanes[other].used, other));
        let Some(idle) = idle else {
            return Ok(false);
        };
        self.forget(idle)?;
        Ok(true)
    }

    /// The free lanes the waiting sequences (all but `except`) would go on from: for each, the
    /// one that shares most of it, when that is a match a placement credits.
    fn wanted_lanes(&self, except: Option<usize>) -> Vec<bool> {
        let mut wanted = vec![false; self.lanes.len()];
        if !self.reuse {
            return wanted;
        }
        for (index, seq) in self.seqs.iter().enumerate() {
            if seq.done || seq.phase != Phase::Waiting || Some(index) == except {
                continue;
            }
            let best = (0..self.lanes.len())
                .filter(|&lane| self.lanes[lane].seq.is_none())
                .map(|lane| {
                    let held = &self.lanes[lane];
                    let tokens = &seq.tokens[..seq.target()];
                    (
                        common_prefix(&held.resident, &held.spans, tokens, &seq.images),
                        lane,
                    )
                })
                .max();
            if let Some((shared, lane)) = best
                && shared > 0
                && shared >= self.prefix_reuse_min_rows
            {
                wanted[lane] = true;
            }
        }
        wanted
    }

    /// Backs sequence `index`'s lane for its next step, preempting the newest running sequences
    /// while the memory is short. False when sequence `index` itself was preempted.
    fn make_room(&mut self, index: usize, rows: usize) -> Result<bool, String> {
        let Some(lane) = self.seqs[index].lane else {
            return Ok(false);
        };
        loop {
            if self.grow(lane, rows)? {
                return Ok(true);
            }
            let Some(victim) = self
                .seqs
                .iter()
                .rposition(|seq| !seq.done && seq.lane.is_some())
            else {
                return Ok(false);
            };
            if victim == index
                && self
                    .seqs
                    .iter()
                    .filter(|seq| !seq.done && seq.lane.is_some())
                    .count()
                    == 1
            {
                self.seqs[index].outgrew = Some(rows);
            }
            self.preempt(victim)?;
            if victim == index {
                return Ok(false);
            }
        }
    }

    /// Sends sequence `index` back to wait: its lane and the lane's memory go, and its tokens are
    /// recomputed when it gets a lane again.
    fn preempt(&mut self, index: usize) -> Result<(), String> {
        let id = self.seqs[index].id;
        self.drop_reads(id)?;
        self.device.vision_release(id);
        let seq = &mut self.seqs[index];
        let Some(lane) = seq.lane.take() else {
            return Ok(());
        };
        seq.phase = Phase::Waiting;
        seq.pos = 0;
        // Its prefix was dropped with the lane, so the next placement is a fresh start: the
        // packed-key store must be forgotten at its first chunk, not appended to.
        seq.reused = None;
        seq.stored = 0;
        self.lanes[lane].seq = None;
        self.lanes[lane].used = self.ticks;
        self.forget(lane)?;
        self.preemptions += 1;
        if self.inputs.rank == 0 {
            eprintln!(
                "batch: preempted sequence {id} at {} tokens to free lane memory ({} preemptions)",
                self.seqs[index].tokens.len(),
                self.preemptions
            );
        }
        Ok(())
    }

    /// One prefill chunk (or up to the tick's exact steps) of sequence `index`.
    fn prefill(
        &mut self,
        index: usize,
        decoding: bool,
        out: &mut Vec<Emission>,
    ) -> Result<(), String> {
        self.adopt(index)?;
        let Phase::Prefill { target, bulk } = self.seqs[index].phase else {
            return Ok(());
        };
        let lane = self.seqs[index].lane.ok_or("prefill: no lane")?;
        let (id, p) = (self.seqs[index].id, self.seqs[index].pos);
        let mut ahead = self.tick_rows(bulk, decoding);
        if bulk && self.pairs(index, decoding) {
            ahead *= 1 + self.inputs.bulk_more.len();
        }
        // A chunk whose Engram reads went out under the tick before keeps that tick's size
        // ([`Self::prefill_bulk`]): a whole bulk chunk when nothing decoded then, which a tick with
        // a decoder now would back only a busy chunk's rows of.
        let pending = self
            .prefill_next
            .as_ref()
            .filter(|next| bulk && next.seq == id && next.p == p)
            .map_or(0, |next| next.n);
        let ahead = ahead.max(pending);
        if !self.make_room(
            index,
            target.min(p + ahead) + draft::draft_block() + self.k + 2,
        )? {
            // Preempted: it waits for a lane again.
            return Ok(());
        }
        self.leave_fork(index, lane, ahead)?;
        self.enter(lane)?;
        let first = if bulk {
            self.prefill_bulk(index, target, decoding)?
        } else {
            self.prefill_exact(index, target, decoding)?
        };
        self.prefilled(index, target, first, out)
    }

    /// Sequence `index` after its prefill ran to its position: once that is `target` it decodes,
    /// with `first` (None for a recomputed sequence, whose anchor is already known) emitted.
    fn prefilled(
        &mut self,
        index: usize,
        target: usize,
        first: Option<u32>,
        out: &mut Vec<Emission>,
    ) -> Result<(), String> {
        if self.seqs[index].pos < target {
            return Ok(());
        }
        self.device.cuda.synchronize()?;
        let seq = &mut self.seqs[index];
        seq.phase = Phase::Decode;
        let Some(first) = first else {
            // A recomputed sequence: its anchor is already known.
            return Ok(());
        };
        seq.prefill_ms = seq.admitted.elapsed().as_secs_f64() * 1e3;
        seq.decode_started = Some(Instant::now());
        if seq.refused.is_some() {
            return self.refuse(index, target, out);
        }
        let mut step = vec![first];
        let finish = cut_step(&mut step, 0, seq.max_new, &seq.stop_ids, seq.exact);
        seq.tokens.extend_from_slice(&step);
        // The automaton advanced on this token inside the prefill step; a document that closed
        // with it ends the request here, because anything after it would be outside the schema.
        let finish = if seq.constraint.as_ref().is_some_and(|c| c.is_complete()) {
            Some(DeviceFinish::Stop)
        } else {
            finish
        };
        match finish {
            Some(finish) => self.finish(index, finish, target, true, step, out),
            None => {
                out.push(Emission {
                    seq: seq.id,
                    tokens: step,
                    done: None,
                });
                Ok(())
            }
        }
    }

    /// Exact rows steps of R_MAX rows (bit-identical to M = 1); the last samples the first token.
    fn prefill_exact(
        &mut self,
        index: usize,
        target: usize,
        decoding: bool,
    ) -> Result<Option<u32>, String> {
        let (rows, inputs, draft) = (self.rows, self.inputs, self.draft);
        let lane = self.seqs[index].lane.ok_or("prefill: no lane")?;
        let steps = self.tick_rows(false, decoding).div_ceil(R_MAX);
        let save = self.save_point(index, target);
        let mut first = None;
        for _ in 0..steps {
            let p = self.seqs[index].pos;
            if p == target {
                break;
            }
            let n = R_MAX.min(save_cut(p, target, save) - p);
            self.traced(Decision::Prefill {
                seq: self.seqs[index].id,
                from: p,
                rows: n,
                target,
                bulk: false,
            });
            let layers = self.prefill_layers(lane, p, n, target);
            // The chunk's recorder opens before its first layer, named by the chunk's own ids: a
            // coverage dump then holds one input a chunk of the prompt, as the reference's does.
            self.device
                .begin_numerics(&self.seqs[index].tokens[p..p + n], p, n);
            let seq = &self.seqs[index];
            if let Some(reader) = inputs.engram {
                self.device
                    .engram_set_rows(inputs.config, reader, &seq.tokens, p, n)?;
                self.device
                    .ple_set_rows(rows, reader, &seq.tokens, (p, n), 0)?;
            }
            match self.exchange {
                Some(exchange) => {
                    let ids = upload_ids(&seq.tokens[p..p + n]);
                    self.device
                        .cuda
                        .copy_htod(&Deviceptr(rows.b.row_ids), &ids)?;
                    let seq = &self.seqs[index];
                    self.device.vision_begin(seq.id, &seq.images, p, n)?;
                    self.device.begin_rows_device(
                        rows,
                        p,
                        inputs.embed.0,
                        rows.b.row_ids,
                        n,
                        exchange,
                    )?;
                }
                None => {
                    let hidden = gather_rows(
                        self.device.cuda,
                        inputs,
                        &self.counter,
                        &seq.tokens[p..p + n],
                    )?;
                    self.device.begin_rows(rows, p, &hidden)?;
                }
            }
            self.device.prompt_rows = true;
            let walked = self
                .device
                .spec_layers(rows, &inputs.staged[..layers], p, n);
            self.device.prompt_rows = false;
            walked?;
            self.device.vision_end();
            // The drafter's taps are layers 37-39's.
            if layers == inputs.staged.len() {
                self.device.draft_seed(rows, draft, p, n)?;
            }
            let seq = &self.seqs[index];
            if p + n == target && seq.emitted() == 0 {
                // Row y (position p + y) samples the token at sequence index p + y + 1, so the row
                // that produces the first completion token is the chunk's last one; the rows before
                // it are prompt positions whose picks are discarded. Only that row is masked, so a
                // constrained prompt's first token already satisfies the schema (D64: structured output enforced on every rank).
                let last = n - 1;
                let mut constraints: Vec<Option<&sparkflash_api::constrained::TokenConstraint>> =
                    vec![None; n];
                if let Some(constraint) = seq.constraint.as_ref() {
                    constraints[last] = Some(constraint);
                }
                // A scored sequence scores that row only: the rows before it are prompt
                // positions.
                let mut scored = vec![false; n];
                scored[last] = seq.scored;
                let samplers: Vec<_> = (0..n).map(|row| (seq.sampler, p + 1 + row)).collect();
                let (picks, mut scores) = self.device.head_rows_scored(
                    rows,
                    inputs.tail,
                    inputs.transport,
                    &samplers,
                    &constraints,
                    &scored,
                )?;
                self.seqs[index].constrain(picks[last]);
                let seq = &self.seqs[index];
                first = Some(seq.next_token(picks[last].0));
                if let Some(row) = scores.pop() {
                    self.scores.push((seq.id, row));
                }
            }
            self.device.finish_numerics();
            self.seqs[index].pos = p + n;
            if save == Some(p + n) {
                self.device.recurrent_save(lane, p + n)?;
            }
        }
        Ok(first)
    }

    /// One bulk chunk (not bit-identical to M = 1; see super::bulk), or several (one per bulk rows
    /// state) when the sequence [pairs](Self::pairs) and has more chunks left of more than R_MAX
    /// rows each: their layers interleave so that each chunk's collectives run under the others'
    /// launches ([`DeviceLayer::prefill_layers_paired`]), with the same results as the chunks run
    /// one after the other. A chunk's Engram reads were submitted under the tick before it (or now, for a first
    /// chunk), and the next tick's go out under this one's device time. The last chunk's last row
    /// samples the first token.
    fn prefill_bulk(
        &mut self,
        index: usize,
        target: usize,
        decoding: bool,
    ) -> Result<Option<u32>, String> {
        let (inputs, draft) = (self.inputs, self.draft);
        let state = inputs.bulk.ok_or("prefill: no bulk rows state")?;
        let exchange = self
            .exchange
            .ok_or("prefill: the bulk chunks need the exchange")?;
        let staging = bulk_staging(state, inputs);
        let pools = self.pools;
        let reads = pools.prefill.as_ref().filter(|_| staging.is_some());
        // A bulk tick runs one to four chunks against paired row states and heads only the last
        // one's last row, so it is not one input a forward: it records no coverage. Say so once
        // rather than leave a dump that looks like it covered the prompt.
        self.device.note_unrecorded(
            "the bulk prefill path records no coverage (a tick runs several chunks against              paired row states); run with exact prefill for prompt coverage",
        );
        let id = self.seqs[index].id;
        let p = self.seqs[index].pos;
        // The packed-key store holds whichever sequence ran last, and a chunk state is shared by
        // every sequence of a serving epoch. Naming this one is what makes a later chunk of it
        // able to append at all; a chunk that starts the sequence (a cold prompt at zero, a resumed
        // prefix at a nonzero `p0`, or a lane re-placed after a preemption) also forgets the
        // positions, because the store may hold this same sequence's keys from before the reset.
        // Chunks of one sequence keep both and append.
        let starts = self.seqs[index].reused == Some(p);
        for bulk in std::iter::once(state.bulk.as_ref())
            .chain(inputs.bulk_more.iter().map(|more| more.bulk.as_ref()))
            .flatten()
        {
            if starts {
                bulk.reset_index();
            }
            bulk.set_index_seq(id);
        }
        let (budget, most) = self.bulk_budget(decoding);
        // The tick's `slot`th chunk from row p: one that another chunk of the tick follows splits
        // the decoder's rows off ([`bulk_rows`]).
        let ways = if self.pairs(index, decoding) {
            1 + inputs.bulk_more.len()
        } else {
            1
        };
        let split = self.decoder_skip.then_some(decoder_warm());
        let save = self.save_point(index, target);
        let chunk = move |p: usize, slot: usize| {
            bulk_rows(
                target - p,
                budget,
                most,
                split.filter(|_| slot + 1 < ways),
                R_MAX,
            )
            .min(save_cut(p, target, save) - p)
        };
        let pending = match self.prefill_next.take() {
            Some(next) if next.seq == id && next.p == p => Some(next),
            Some(next) => {
                self.prefill_next = Some(next);
                self.wait_prefill_next()?;
                None
            }
            None => None,
        };
        let submit = |device: &mut DeviceLayer<'_>,
                      tokens: &[u32],
                      p: usize,
                      n: usize,
                      staging: Option<&[HostMapped; 2]>,
                      buffer: usize| {
            submit_chunk_reads(
                device, inputs, reads, exchange, id, tokens, p, n, staging, buffer,
            )
        };
        let current = match pending {
            Some(next) => Some(next),
            None => submit(
                self.device,
                &self.seqs[index].tokens,
                p,
                chunk(p, 0),
                staging,
                0,
            )?,
        };
        let n = current.as_ref().map_or_else(|| chunk(p, 0), |next| next.n);
        let buffer = current.as_ref().map_or(0, |current| current.buffer);
        let several = ways > 1
            && n > R_MAX
            && p + n < target
            && save != Some(p + n)
            && chunk(p + n, 1) > R_MAX;
        let lane = self.seqs[index].lane.ok_or("prefill: no lane")?;
        if !several {
            self.traced(Decision::Prefill {
                seq: id,
                from: p,
                rows: n,
                target,
                bulk: true,
            });
        }
        if !several {
            let staged = &inputs.staged[..self.prefill_layers(lane, p, n, target)];
            // A later slot's reads are for a chunk this tick runs on the first rows state.
            self.wait_prefill_more()?;
            let tokens = &self.seqs[index].tokens;
            // A PLE stack's rows: read under the chunk before this one when it submitted them
            // (the walk below holds the launch thread to the device, so reading them here would
            // idle it), else here. The same reads either way.
            let ple_reads = pools.prefill.as_ref().filter(|_| reads.is_none());
            let mut ple_buffer = None;
            if let Some(reader) = inputs.engram {
                match (self.ple_next.take(), ple_reads) {
                    (Some(ahead), Some(pool))
                        if ahead.seq == id && ahead.p == p && ahead.n == n =>
                    {
                        self.device.ple_take_ahead(
                            state,
                            pool,
                            reader,
                            &ahead.task,
                            ahead.buffer,
                            n,
                        )?;
                        ple_buffer = Some(ahead.buffer);
                    }
                    // Nothing went out ahead (the prompt's first chunk): the pool's readers
                    // still take the reads, many more at once than the in-line read's.
                    (stale, Some(pool)) => {
                        let buffer = stale.as_ref().map_or(0, |stale| stale.buffer ^ 1);
                        if let Some(stale) = stale {
                            pool.wait_all(&stale.task)?;
                        }
                        if let Some(task) =
                            self.device
                                .ple_submit(state, pool, reader, tokens, (p, n), buffer)?
                        {
                            self.device
                                .ple_take_ahead(state, pool, reader, &task, buffer, n)?;
                            ple_buffer = Some(buffer);
                        }
                    }
                    (_, None) => self.device.ple_set_rows(state, reader, tokens, (p, n), 0)?,
                }
            }
            let ids = upload_ids(&tokens[p..p + n]);
            self.device
                .cuda
                .copy_htod(&Deviceptr(state.b.row_ids), &ids)?;
            let seq = &self.seqs[index];
            self.device.vision_begin(seq.id, &seq.images, p, n)?;
            let tokens = &self.seqs[index].tokens;
            self.device.begin_rows_device(
                state,
                p,
                inputs.embed.0,
                state.b.row_ids,
                n,
                exchange,
            )?;
            self.stair(state, p, n, target);
            let after = p + n;
            if let (Some(reader), Some(pool)) = (inputs.engram, ple_reads)
                && after < target
            {
                let (rows, buffer) = (chunk(after, 0), ple_buffer.map_or(0, |b| b ^ 1));
                self.ple_next = self
                    .device
                    .ple_submit(state, pool, reader, tokens, (after, rows), buffer)?
                    .map(|task| PrefillReads {
                        seq: id,
                        p: after,
                        n: rows,
                        task,
                        buffer,
                    });
            }
            let mut next = None;
            // The chunk's rows are one prompt's positions, for the walk and the drafter's seed: a
            // body with a chunk form takes it ([DeviceLayer::prompt_rows]).
            self.device.prompt_rows = true;
            let walked = match reads {
                Some(reads) => self
                    .device
                    .prefill_layers_gathered(
                        state,
                        staged,
                        &inputs.config.engram_layer_ids,
                        reads,
                        chunk_reads(current.as_ref(), staging),
                        p,
                        n,
                        |device| {
                            if after < target {
                                next = submit(
                                    device,
                                    tokens,
                                    after,
                                    chunk(after, 0),
                                    staging,
                                    buffer ^ 1,
                                )?;
                            }
                            Ok(())
                        },
                    )
                    .map(|waited| self.read_wait_ms += waited),
                None => self.device.spec_layers(state, staged, p, n),
            };
            let seeded = walked.and_then(|()| {
                self.device.vision_end();
                // The drafter's taps are layers 37-39's.
                if staged.len() == inputs.staged.len() {
                    self.device.draft_seed(state, draft, p, n)
                } else {
                    Ok(())
                }
            });
            self.device.prompt_rows = false;
            seeded?;
            self.prefill_next = next;
            self.seqs[index].pos = after;
            if save == Some(after) {
                self.device.recurrent_save(lane, after)?;
            }
            if after < target || self.seqs[index].emitted() > 0 {
                return Ok(None);
            }
            return self.bulk_first(index, state, n, target).map(Some);
        }
        // The chunks this tick runs together: the first, then one on each further rows state while
        // another chunk of more than R_MAX rows follows. A Gated DeltaNet stack keeps one prefill
        // way; a KDA stack interleaves chunks because its chunked scan resumes from the lane's
        // recurrent region after each earlier chunk at the same layer (K4).
        if !crate::plan::description().values().gdn_layers.is_empty() {
            return Err(
                "prefill: a Gated DeltaNet stack's prompt reached the interleaved bulk chunks"
                    .to_owned(),
            );
        }
        // A PLE stack stages its looked-up rows a pass at a time (doc 09 P2).
        if !super::rows::ple_layers().is_empty() {
            return Err(
                "prefill: a PLE stack's prompt reached the interleaved bulk chunks".to_owned(),
            );
        }
        let more = inputs.bulk_more;
        if self.prefill_more.len() < more.len() {
            self.prefill_more.resize_with(more.len(), || None);
        }
        let mut slots = vec![(state, p, n, current, staging, buffer)];
        let mut end = p + n;
        for (slot, state_i) in more.iter().enumerate() {
            if end >= target || save == Some(end) || chunk(end, slot + 1) <= R_MAX {
                break;
            }
            let staging_i = bulk_staging(state_i, inputs);
            let pending = match self.prefill_more[slot].take() {
                Some(next) if next.seq == id && next.p == end => Some(next),
                Some(next) => {
                    self.prefill_more[slot] = Some(next);
                    self.wait_prefill_slot(slot)?;
                    None
                }
                None => None,
            };
            let current_i = match pending {
                Some(next) => Some(next),
                None => submit(
                    self.device,
                    &self.seqs[index].tokens,
                    end,
                    chunk(end, slot + 1),
                    staging_i,
                    buffer,
                )?,
            };
            let n_i = current_i
                .as_ref()
                .map_or_else(|| chunk(end, slot + 1), |next| next.n);
            let buffer_i = current_i.as_ref().map_or(buffer, |current| current.buffer);
            slots.push((state_i, end, n_i, current_i, staging_i, buffer_i));
            end += n_i;
        }
        for &(_, p, n, ..) in &slots {
            self.traced(Decision::Prefill {
                seq: id,
                from: p,
                rows: n,
                target,
                bulk: true,
            });
        }
        for slot in slots.len() - 1..more.len() {
            self.wait_prefill_slot(slot)?;
        }
        for &(state, p, n, ..) in &slots {
            let ids = upload_ids(&self.seqs[index].tokens[p..p + n]);
            self.device
                .cuda
                .copy_htod(&Deviceptr(state.b.row_ids), &ids)?;
            self.device.begin_rows_device(
                state,
                p,
                inputs.embed.0,
                state.b.row_ids,
                n,
                exchange,
            )?;
            self.stair(state, p, n, target);
        }
        // The chunks before the last decoder_warm() rows stop after the encoder layers; the ones
        // after them run every layer.
        let mut encoder_only = 0;
        for &(_, p, n, ..) in &slots {
            if self.prefill_layers(lane, p, n, target) < inputs.staged.len() {
                encoder_only += 1;
            }
        }
        let tokens = &self.seqs[index].tokens;
        let after = end;
        let chunks: Vec<_> = slots
            .iter()
            .map(|(state, p, n, current, staging, _)| {
                (
                    *state,
                    NO_LANE,
                    *p,
                    *n,
                    chunk_reads(current.as_ref(), *staging),
                )
            })
            .collect();
        let mut next: Vec<Option<PrefillReads<'r>>> = slots.iter().map(|_| None).collect();
        let waited = self.device.prefill_layers_paired(
            &chunks,
            inputs.staged,
            encoder_only,
            &inputs.config.engram_layer_ids,
            reads,
            |device| {
                // The next tick's chunks, when it runs them as this one did.
                let mut at = after;
                for (slot, &(.., staging, buffer)) in slots.iter().enumerate() {
                    if at >= target {
                        break;
                    }
                    let n_next = chunk(at, slot);
                    if slot > 0 && n_next <= R_MAX {
                        break;
                    }
                    next[slot] = submit(device, tokens, at, n_next, staging, buffer ^ 1)?;
                    if n_next <= R_MAX {
                        break;
                    }
                    at += n_next;
                }
                Ok(())
            },
        )?;
        self.read_wait_ms += waited;
        drop(chunks);
        let mut next = next.into_iter();
        self.prefill_next = next.next().flatten();
        for (slot, reads) in next.enumerate() {
            self.prefill_more[slot] = reads;
        }
        // The drafter's taps are layers 37-39's.
        for &(state, p, n, ..) in &slots[encoder_only..] {
            self.device.draft_seed(state, draft, p, n)?;
        }
        self.seqs[index].pos = after;
        if save == Some(after) {
            self.device.recurrent_save(lane, after)?;
        }
        if after < target || self.seqs[index].emitted() > 0 {
            return Ok(None);
        }
        let &(last, _, n_last, ..) = slots.last().ok_or("prefill: no bulk chunk")?;
        self.bulk_first(index, last, n_last, target).map(Some)
    }

    /// The bulk rows states prompts may end together on in this tick
    /// ([`sparkflash_runtime::tick::together`]): one a state, and just one (so the next prompt
    /// runs alone) while the tick cannot run prompts together at all, or while reads for a bulk
    /// tick are staged. Every rank answers alike.
    fn together_ways(&self) -> usize {
        if !self.attached
            || !self.states_pair()
            || self.prefill_next.is_some()
            || self.prefill_more.iter().any(Option::is_some)
        {
            1
        } else {
            1 + self.inputs.bulk_more.len()
        }
    }

    /// Sequence `index`'s (rows left, lane, target) when its prompt's rest is one bulk chunk
    /// however its tick runs it: more than R_MAX rows, at most `budget`, and too few to split off
    /// the decoder's ([`bulk_rows`]); with a lane and no images.
    fn whole_chunk(&self, index: usize, budget: usize) -> Option<(usize, usize, usize)> {
        let seq = &self.seqs[index];
        let (Phase::Prefill { target, bulk: true }, Some(lane)) = (seq.phase, seq.lane) else {
            return None;
        };
        let left = target - seq.pos;
        (!seq.done
            && seq.images.is_empty()
            && whole_chunk_fits(left, budget, self.decoder_skip, decoder_warm(), R_MAX))
        .then_some((left, lane, target))
    }

    /// The rests of sequences `picked` ([`sparkflash_runtime::tick::together`]) as one bulk tick: each one's rest a
    /// chunk on a bulk rows state of its own, run on its lane, their layers interleaved
    /// ([`DeviceLayer::prefill_layers_paired`]) so each chunk's results are its tick alone's; each
    /// samples its first token from its chunk's last row. Returns the rows run.
    fn prefill_together(
        &mut self,
        picked: &[usize],
        out: &mut Vec<Emission>,
    ) -> Result<usize, String> {
        for &index in picked {
            if let Some(lane) = self.seqs[index].lane {
                self.leave_fork(
                    index,
                    lane,
                    self.seqs[index].target() - self.seqs[index].pos,
                )?;
            }
        }
        let (inputs, draft) = (self.inputs, self.draft);
        let exchange = self
            .exchange
            .ok_or("prefill: the bulk chunks need the exchange")?;
        let states = inputs.bulk.into_iter().chain(inputs.bulk_more);
        let pools = self.pools;
        let mut slots = Vec::with_capacity(picked.len());
        for (&index, state) in picked.iter().zip(states) {
            let seq = &self.seqs[index];
            let (Phase::Prefill { target, .. }, Some(lane)) = (seq.phase, seq.lane) else {
                return Err(format!("prefill: sequence {} is not prefilling", seq.id));
            };
            let (p, n) = (seq.pos, target - seq.pos);
            // Name the state's sequence before its first index layer, exactly as `prefill_bulk`
            // does: these states are shared by every sequence of a serving epoch too, and a chunk
            // of one sequence on a state another named would either lose the append or trust the
            // wrong keys.
            if let Some(bulk) = state.bulk.as_ref() {
                if seq.reused == Some(p) {
                    bulk.reset_index();
                }
                bulk.set_index_seq(seq.id);
            }
            let staging = bulk_staging(state, inputs);
            let reads = pools.prefill.as_ref().filter(|_| staging.is_some());
            let current = submit_chunk_reads(
                self.device,
                inputs,
                reads,
                exchange,
                seq.id,
                &seq.tokens,
                p,
                n,
                staging,
                0,
            )?;
            self.enter(lane)?;
            if self.prefill_layers(lane, p, n, target) < inputs.staged.len() {
                return Err(format!("prefill: {n} rows to {target} skip the decoder"));
            }
            let ids = upload_ids(&self.seqs[index].tokens[p..p + n]);
            self.device
                .cuda
                .copy_htod(&Deviceptr(state.b.row_ids), &ids)?;
            self.device.begin_rows_device(
                state,
                p,
                inputs.embed.0,
                state.b.row_ids,
                n,
                exchange,
            )?;
            self.stair(state, p, n, target);
            slots.push((index, state, lane, p, n, target, current, staging));
        }
        for &(index, _, _, p, n, target, ..) in &slots {
            let id = self.seqs[index].id;
            self.traced(Decision::Prefill {
                seq: id,
                from: p,
                rows: n,
                target,
                bulk: true,
            });
        }
        let chunks: Vec<_> = slots
            .iter()
            .map(|(_, state, lane, p, n, _, current, staging)| {
                (
                    *state,
                    *lane,
                    *p,
                    *n,
                    chunk_reads(current.as_ref(), *staging),
                )
            })
            .collect();
        let waited = self.device.prefill_layers_paired(
            &chunks,
            inputs.staged,
            0,
            &inputs.config.engram_layer_ids,
            pools.prefill.as_ref(),
            |_| Ok(()),
        )?;
        self.read_wait_ms += waited;
        drop(chunks);
        let mut ran = 0;
        for &(index, state, lane, p, n, target, ..) in &slots {
            self.enter(lane)?;
            // The drafter's taps are layers 37-39's.
            self.device.draft_seed(state, draft, p, n)?;
            self.seqs[index].pos = target;
            ran += n;
        }
        for &(index, state, lane, _, n, target, ..) in &slots {
            self.enter(lane)?;
            let first = if self.seqs[index].emitted() > 0 {
                None
            } else {
                Some(self.bulk_first(index, state, n, target)?)
            };
            self.prefilled(index, target, first, out)?;
        }
        Ok(ran)
    }

    /// The first token of sequence `index`, from the last row of the bulk chunk of `n` rows that
    /// ended its prompt on `state`: the head reads that row only, so its stream and pre mix (and
    /// a block-residual stack's summaries, which its head mixes) move to the decode rows.
    fn bulk_first(
        &mut self,
        index: usize,
        state: &RowsState,
        n: usize,
        target: usize,
    ) -> Result<u32, String> {
        let (rows, inputs) = (self.rows, self.inputs);
        let row = (n - 1) as u64;
        let hc = self.device.hc_mult;
        let stream_bytes = (hc * self.device.dim * 4) as u64;
        self.device.cuda.copy_dtod_async(
            &Deviceptr(rows.b.stream),
            &Deviceptr(state.b.stream + row * stream_bytes),
            stream_bytes as usize,
        )?;
        self.device.cuda.copy_dtod_async(
            &Deviceptr(rows.b.pre_mix),
            &Deviceptr(state.b.pre_mix + row * (hc * 4) as u64),
            hc * 4,
        )?;
        self.device.move_block_summaries(state, n - 1, rows)?;
        let sampler = self.seqs[index].sampler;
        let constraints = [self.seqs[index].constraint.as_ref()];
        let (picks, mut scores) = self.device.head_rows_scored(
            rows,
            inputs.tail,
            inputs.transport,
            &[(sampler, target)],
            &constraints,
            &[self.seqs[index].scored],
        )?;
        self.seqs[index].constrain(picks[0]);
        let seq = &self.seqs[index];
        if let Some(row) = scores.pop() {
            self.scores.push((seq.id, row));
        }
        Ok(seq.next_token(picks[0].0))
    }

    /// One decode step over every decoding sequence; returns the rows it ran.
    fn decode(&mut self, out: &mut Vec<Emission>, ahead: Ahead<'_>) -> Result<usize, String> {
        let limit = self.device.max_positions;
        let decoding = |seqs: &[Seq]| -> Vec<usize> {
            (0..seqs.len())
                .filter(|&index| !seqs[index].done && seqs[index].phase == Phase::Decode)
                .collect()
        };
        for index in decoding(&self.seqs) {
            let pos = self.seqs[index].pos;
            if pos + self.k + draft::draft_block() + 1 >= limit {
                self.finish(index, DeviceFinish::Length, pos, true, Vec::new(), out)?;
                continue;
            }
            // Older sequences get memory first: a step short of it preempts the newest.
            if !self.seqs[index].done {
                self.make_room(index, pos + self.k + draft::draft_block() + 34)?;
            }
        }
        let decoding = decoding(&self.seqs);
        // A lone constrained sequence advances cloned automaton states across its drafted tokens
        // in spec_step; when several sequences decode together and any is constrained, they share
        // the plain step so the group stays on one collective sequence.
        let constrained = decoding
            .iter()
            .any(|&index| self.seqs[index].constraint.is_some());
        // A scored sequence (logprobs, or teacher forcing) takes the plain step, and so does the
        // group it decodes with: its rows are the head's at each of its own positions, which a
        // verify that may reject them does not give one at a time.
        let scored = decoding.iter().any(|&index| self.seqs[index].scored);
        let seqs = decoding.len();
        let (rows, plan) = match decode_plan(
            seqs,
            constrained,
            self.spec_floor,
            self.exchange.is_some(),
            R_MAX,
        ) {
            DecodePlan::None => return Ok(0),
            // A release without a drafter decodes every sequence on the plain step.
            DecodePlan::Spec | DecodePlan::Shared if self.draft.is_none() || scored => {
                let mut rows = 0;
                for group in decoding.chunks(R_MAX) {
                    rows += self.plain_step(group, out, &mut *ahead)?;
                }
                (rows, "plain")
            }
            DecodePlan::Spec => (self.spec_step(decoding[0], out, ahead)?, "spec"),
            DecodePlan::Plain { .. } => {
                let mut rows = 0;
                for group in decoding.chunks(R_MAX) {
                    rows += self.plain_step(group, out, &mut *ahead)?;
                }
                (rows, "plain")
            }
            DecodePlan::Shared => (self.spec_multi_step(&decoding, out, ahead)?, "shared"),
        };
        self.traced(Decision::Decode { seqs, rows, plan });
        Ok(rows)
    }

    /// The most echo tokens a step of `seqs` sequences may verify after the anchor at `pos`:
    /// within the step's rows and the run.
    fn echo_room(&self, pos: usize, seqs: usize) -> usize {
        ECHO_MOST
            .min(self.rows.cap.min(R_MAX).saturating_sub(seqs))
            .min(self.device.max_positions.saturating_sub(pos + 2))
    }

    /// Sequence `index`'s echo, at most `most` tokens, cut to the depth at which it beats the
    /// drafter ([Echoes::depth]), with the probability each token goes on; None when its history's
    /// end did not occur before, it is constrained, or the drafter is the better source.
    fn echo(&mut self, index: usize, most: usize) -> Option<(Echo, f64)> {
        let seq = &mut self.seqs[index];
        if seq.constraint.is_some() {
            return None;
        }
        let echoes = seq.echoes.as_mut()?;
        let mut echo = echoes
            .find(&seq.tokens[..=seq.pos], most, HASH_SENTINEL)
            .or_else(|| {
                self.global_echoes.as_ref().and_then(|ge| {
                    ge.find(
                        &seq.tokens[..=seq.pos],
                        most,
                        sparkflash_model::speculation::ECHO_GRAM,
                        HASH_SENTINEL,
                    )
                })
            })?;
        let depth = echoes.depth(&echo, seq.policy.cost(), seq.policy.rate_tokens_per_ms());
        if depth == 0 {
            return None;
        }
        echo.tokens.truncate(depth);
        let p = echoes.continues(echo.matched);
        Some((echo, p))
    }

    /// The copy that follows sequence `index`'s end, for a step of `seqs` sequences; None when the
    /// switch is off for it or its end did not occur before.
    fn copy_at_end(&mut self, index: usize, seqs: usize) -> Option<Copy> {
        let most = self.echo_room(self.seqs[index].pos, seqs).min(COPY_MOST);
        let seq = &mut self.seqs[index];
        let copies = seq.copies.as_mut()?;
        copies.at_end(&seq.tokens[..=seq.pos], most, HASH_SENTINEL)
    }

    /// The step cost and token rate sequence `index`'s copies are weighed at: the group's when
    /// `shared`.
    fn copy_price(&self, index: usize, shared: bool) -> (f64, StepCost) {
        let seq = &self.seqs[index];
        if !self.copies.is_some_and(|parts| parts.cost) {
            return (seq.policy.rate_tokens_per_ms(), seq.policy.cost());
        }
        let pace = match &seq.copies {
            Some(copies) if !shared => copies.pace,
            _ => self.pace,
        };
        (pace.rate(COPY_COST.prior_tokens_per_ms), COPY_COST)
    }

    /// What sequence `index` verifies after its anchor: the most worthwhile of the drafter's
    /// tokens and the copies that follow them ([Copies::plan]).
    fn copy_plan(
        &self,
        index: usize,
        seqs: usize,
        (drafts, probs): (&[u32], &[f32]),
        end: Option<&Copy>,
        parts: CopyParts,
    ) -> Option<Plan> {
        let seq = &self.seqs[index];
        let copies = seq.copies.as_ref()?;
        let sure = seq.sure(probs);
        let mut plan = copies.plan(
            &seq.tokens[..=seq.pos],
            drafts,
            &sure,
            end,
            parts,
            self.copy_price(index, seqs > 1),
            self.echo_room(seq.pos, seqs).min(COPY_MOST),
            HASH_SENTINEL,
        );
        // A drafter never verified is never learnt ([DepthPolicy::depth]).
        if plan.tokens.is_empty() && seq.policy.needs_exploration() && !drafts.is_empty() {
            plan = Plan {
                tokens: drafts[..1].to_vec(),
                odds: sure[..1].to_vec(),
                drafted: 1,
                matched: 0,
            };
        }
        Some(plan)
    }

    /// Starts the Engram reads of sequence `index`'s anchor row, to run under its draft.
    fn read_ahead(&mut self, index: usize) -> Result<(), String> {
        let (Some(reader), Some(reads), Some(staging), true) = (
            self.inputs.engram,
            self.pools.decode.as_ref(),
            self.staging.as_ref(),
            self.early,
        ) else {
            return Ok(());
        };
        let seq = &self.seqs[index];
        let Some(gather) = self.device.engram_plan(
            self.inputs.config,
            reader,
            &seq.tokens,
            seq.pos,
            1,
            0,
            R_MAX,
            None,
        )?
        else {
            return Ok(());
        };
        let task = reads.submit(gather, Staging::of(staging), ENGRAM_AHEAD_THREADS)?;
        self.ahead = Some((seq.id, seq.pos, task));
        Ok(())
    }

    /// The speculative step of a lone sequence: draft from the anchor, verify [anchor, drafts]
    /// as one rows step, accept the drafts while each equals the verify pick before it, and emit
    /// the accepted drafts plus the pick after them.
    fn spec_step(
        &mut self,
        index: usize,
        out: &mut Vec<Emission>,
        ahead: Ahead<'_>,
    ) -> Result<usize, String> {
        let (rows, inputs, k) = (self.rows, self.inputs, self.k);
        let draft = self
            .draft
            .ok_or("decode: a speculative step needs the drafter")?;
        let lane = self.seqs[index].lane.ok_or("decode: no lane")?;
        // A drafter that reads the target's row before the anchor (DFly2) has none after a bulk
        // prefill chunk: one plain step captures it.
        if !draft.ready(lane, self.seqs[index].pos) {
            return self.plain_step(&[index], out, ahead);
        }
        self.enter(lane)?;
        let (id, pos) = (self.seqs[index].id, self.seqs[index].pos);
        if self
            .ahead
            .as_ref()
            .is_some_and(|(seq, at, _)| *seq != id || *at != pos)
        {
            self.wait_ahead()?;
        }
        if self.ahead.is_none() {
            self.read_ahead(index)?;
        }
        let reads = self.ahead.take().map(|(_, _, task)| task);
        let sampler = self.seqs[index].sampler;
        let anchor = self.seqs[index].tokens[pos];
        let anchor_row = match self.exchange {
            Some(_) => Vec::new(),
            None => gather_rows(self.device.cuda, inputs, &self.counter, &[anchor])?,
        };
        // A fixed depth without a constraint knows the verify's rows before the draft: their
        // embedding is queued behind the chain (skipped when D1 tree expansion is eligible so
        // alternative branches can share the same m16 tile).
        let tree_flag =
            !std::env::var_os("SPARKFLASH_SPEC_TREE").is_some_and(|v| v == "0" || v == "off");
        let has_constraint = self.seqs[index].constraint.is_some();
        // A copy of what followed the history's end where it occurred before, when it is expected
        // to beat the drafter (`speculation.echoes`): the step drafts nothing and verifies it.
        let copying = self.copies.filter(|_| self.seqs[index].copies.is_some());
        let copy_end = self.copy_at_end(index, 1);
        let lead = match (copying, &copy_end, &self.seqs[index].copies) {
            (Some(parts), Some(end), Some(copies)) if parts.lead => {
                let (rate, cost) = self.copy_price(index, false);
                copies.lead(end, rate, cost)
            }
            _ => None,
        };
        let echo = match &lead {
            Some(plan) => Some((
                Echo {
                    tokens: plan.tokens.clone(),
                    matched: plan.matched,
                },
                plan.odds[0],
            )),
            None => self.echo(index, self.echo_room(pos, 1)),
        };
        let allow_tree = echo.is_none()
            && tree_flag
            && self.exchange.is_some()
            && !has_constraint
            && k > 1
            && inputs.engram.is_none_or(|e| e.ple.is_empty())
            && self.device.tree_eligible(rows, pos, 1, 15);
        let queued = match (
            self.exchange,
            self.seqs[index].policy.is_adaptive() || has_constraint || allow_tree || echo.is_some(),
        ) {
            (Some(_), false) => k + 1,
            _ => 0,
        };
        if queued > 0 {
            self.device.check_begin(pos, queued, rows.cap)?;
        }
        let t0 = Instant::now();
        // An adaptive depth queues no verify rows, so a drafter that drafts a token a pass stops
        // once the drafts so far are all the depth rule would verify (the rule over the same
        // probabilities picks the depth below, so it never asks past the chain).
        let policy = &self.seqs[index].policy;
        let keep = |probs: &[f32]| policy.depth(probs) >= probs.len();
        let more: super::draft::KeepDrafting<'_> =
            (queued == 0 && policy.is_adaptive()).then_some(&keep as &dyn Fn(&[f32]) -> bool);
        let (mut drafted, probs) = match &echo {
            Some((echo, p)) => (echo.tokens.clone(), vec![*p as f32; echo.tokens.len()]),
            None => self.device.draft_block(
                rows,
                draft,
                inputs.tail,
                inputs.transport,
                pos,
                anchor,
                match self.exchange {
                    Some(exchange) => AnchorRow::Device {
                        embed: inputs.embed.0,
                        exchange,
                    },
                    None => AnchorRow::Host(&anchor_row),
                },
                k,
                queued,
                &sampler,
                more,
            )?,
        };
        // A reply's first step: the drafter's own first draft, and in its place the token that
        // followed the reply's first token last time when the drafter missed it then (verify
        // rows queued behind the chain already hold the drafter's).
        let opening = (pos == self.seqs[index].prompt_len
            && queued == 0
            && !has_constraint
            && echo.is_none())
        .then(|| drafted.first().copied())
        .flatten()
        .filter(|_| self.openings.is_some());
        if let Some(own) = opening
            && let Some(next) = self
                .openings
                .as_ref()
                .and_then(|seen| seen.offer(anchor, own))
            && self.device.replace_draft(draft, 0, next)?
        {
            drafted[0] = next;
        }
        let t1 = Instant::now();
        let plan = match (lead, copying) {
            (Some(lead), _) => Some(lead),
            (None, Some(parts)) if echo.is_none() && queued == 0 => {
                self.copy_plan(index, 1, (&drafted, &probs), copy_end.as_ref(), parts)
            }
            _ => None,
        };
        let mut depth = match (&echo, &plan) {
            (Some(_), _) => drafted.len(),
            (None, Some(plan)) => plan.drafted,
            (None, None) => self.seqs[index].policy.depth(&probs),
        };
        let mut row_constraints: Vec<sparkflash_api::constrained::TokenConstraint> = Vec::new();
        if let Some(base_constraint) = self.seqs[index].constraint.as_ref() {
            row_constraints.reserve(depth + 1);
            row_constraints.push(base_constraint.clone());
            for (d, &token) in drafted.iter().enumerate().take(depth) {
                let mut next = row_constraints
                    .last()
                    .expect("anchor constraint is present")
                    .clone();
                if next.advance(token).is_err() || next.is_complete() {
                    depth = d;
                    break;
                }
                row_constraints.push(next);
            }
        }
        if queued > 0 && depth + 1 != queued {
            return Err(format!(
                "decode: {queued} verify rows queued for depth {depth}"
            ));
        }
        let dspark_depth = depth;
        let mut drafts = drafted[..dspark_depth].to_vec();
        let suffix_extra = if let Some(plan) = plan.as_ref().filter(|_| echo.is_none()) {
            plan.tokens[plan.drafted..].to_vec()
        } else if echo.is_none()
            && suffix_spec_enabled()
            && queued == 0
            && !has_constraint
            && self.exchange.is_some()
        {
            let cap_total = rows
                .cap
                .saturating_sub(1)
                .min(self.device.max_positions.saturating_sub(pos + 1));
            // Allow up to 10 total drafts on long (>= 16 token) exact verbatim matches;
            // keep the tighter suffix_spec_max_depth() (default 7) for shorter matches so
            // short boilerplate phrases do not add rejected verify rows.
            let strong_max_total = suffix_spec_max_depth().max(10).min(cap_total);
            let max_extra = strong_max_total.saturating_sub(dspark_depth);
            if max_extra > 0 {
                let min_match = suffix_spec_min_match();
                let history = &self.seqs[index].tokens[..=pos];
                let (local_m, local_cont) =
                    suffix_extend_matched(history, &drafts, max_extra, min_match);
                let global_hit = self.global_echoes.as_ref().and_then(|ge| {
                    let h_take = history.len().min(64);
                    let mut tail = Vec::with_capacity(h_take + drafts.len());
                    tail.extend_from_slice(&history[history.len() - h_take..]);
                    tail.extend_from_slice(&drafts);
                    ge.find(&tail, max_extra, min_match, HASH_SENTINEL)
                });
                let (matched, mut cont) = match global_hit {
                    Some(g) if g.matched > local_m => (g.matched, g.tokens),
                    _ => (local_m, local_cont),
                };
                let allowed_total = if matched >= 16 {
                    strong_max_total
                } else {
                    suffix_spec_max_depth().min(cap_total)
                };
                cont.truncate(allowed_total.saturating_sub(dspark_depth));
                cont
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let mut token_tree = if let (true, super::draft::DraftState::DSpark(dspark)) = (
            allow_tree
                && dspark_depth >= 1
                && self.device.tree_eligible(rows, pos, dspark_depth, 15),
            draft,
        ) {
            let expanded = self.device.draft_tree_expand(
                rows,
                dspark,
                anchor,
                &drafts,
                &probs[..dspark_depth],
                &sampler,
                pos,
            )?;
            (expanded.nodes.len() > dspark_depth + 1).then_some(expanded)
        } else {
            None
        };
        let mut suffix_extended = false;
        if !suffix_extra.is_empty() {
            if let Some(ref mut tree) = token_tree {
                let mut parent = dspark_depth;
                let base_joint = tree.nodes[dspark_depth].joint_prob;
                for (step, &tok) in suffix_extra.iter().enumerate() {
                    let node_depth = dspark_depth + 1 + step;
                    let next_len = tree.nodes.len() + 1;
                    if next_len > 15 || !self.device.tree_eligible(rows, pos, node_depth, next_len)
                    {
                        break;
                    }
                    let idx = tree.nodes.len();
                    tree.nodes.push(super::draft::TreeNode {
                        token: tok,
                        parent: Some(parent),
                        depth: node_depth,
                        joint_prob: base_joint,
                    });
                    parent = idx;
                }
                *tree = super::draft::TokenTree::from_nodes(std::mem::take(&mut tree.nodes));
            } else {
                drafts.extend_from_slice(&suffix_extra);
                depth = drafts.len();
                suffix_extended = true;
            }
        }
        // Where the draft and the copy differ, the one the plan left out runs beside it when it
        // pays for its rows.
        if allow_tree
            && let Some(plan) = plan.as_ref()
            && copying.is_some_and(|parts| parts.branch)
            && let Some(end) = copy_end.as_ref()
        {
            let (rate, cost) = self.copy_price(index, false);
            let seq = &self.seqs[index];
            let odds = seq
                .copies
                .as_ref()
                .map_or_else(Vec::new, |c| c.odds.each(end.matched, end.tokens.len()));
            let mut path = beside(plan, &end.tokens, &odds, rate, cost);
            if path.is_empty() {
                path = beside(plan, &drafted, &seq.sure(&probs), rate, cost);
            }
            if !path.is_empty() {
                let grown = token_tree.is_some();
                let mut tree = token_tree.take().unwrap_or_else(|| {
                    super::draft::TokenTree::linear(anchor, &drafts, &probs[..dspark_depth])
                });
                let deepest = drafts.len();
                let added = graft_echo_branch(&mut tree.nodes, &path, 15, |depth, nodes| {
                    self.device
                        .tree_eligible(rows, pos, depth.max(deepest), nodes)
                });
                if grown || added > 0 {
                    token_tree = Some(super::draft::TokenTree::from_nodes(tree.nodes));
                    suffix_extended = false;
                }
            }
        }
        // Hybrid Echo-as-Tree-Branch: if an exact >= 8-token local or global echo off `anchor`
        // disagrees with `drafts[0]`, graft up to 4 echo tokens off node 0 into the same m16 tile.
        if allow_tree
            && dspark_depth >= 1
            && queued == 0
            && !has_constraint
            && tree_echo_branch_enabled()
        {
            let cap_total = rows
                .cap
                .saturating_sub(1)
                .min(self.device.max_positions.saturating_sub(pos + 1));
            let echo_len = tree_echo_branch_len().min(cap_total);
            let min_match = tree_echo_branch_min_match();
            if echo_len > 0 {
                let history = &self.seqs[index].tokens[..=pos];
                let (local_m, local_cont) =
                    suffix_extend_matched(history, &[], echo_len, min_match);
                let global_hit = self.global_echoes.as_ref().and_then(|ge| {
                    let h_take = history.len().min(64);
                    ge.find(
                        &history[history.len() - h_take..],
                        echo_len,
                        min_match,
                        HASH_SENTINEL,
                    )
                });
                let (matched, echo_cont) = match global_hit {
                    Some(g) if g.matched > local_m => (g.matched, g.tokens),
                    _ => (local_m, local_cont),
                };
                if matched >= min_match && !echo_cont.is_empty() && echo_cont[0] != drafts[0] {
                    if let Some(ref mut tree) = token_tree {
                        let added = graft_echo_branch(
                            &mut tree.nodes,
                            &echo_cont,
                            15,
                            |node_depth, next_len| {
                                node_depth <= cap_total
                                    && self.device.tree_eligible(rows, pos, node_depth, next_len)
                            },
                        );
                        if added > 0 {
                            *tree = super::draft::TokenTree::from_nodes(std::mem::take(
                                &mut tree.nodes,
                            ));
                        }
                    } else {
                        let trunk_depth = drafts.len();
                        let base_nodes = trunk_depth + 1;
                        if base_nodes < 15
                            && self.device.tree_eligible(
                                rows,
                                pos,
                                trunk_depth.max(1),
                                base_nodes + 1,
                            )
                        {
                            let mut tree = super::draft::TokenTree::linear(
                                anchor,
                                &drafts,
                                &probs[..dspark_depth],
                            );
                            let added = graft_echo_branch(
                                &mut tree.nodes,
                                &echo_cont,
                                15,
                                |node_depth, next_len| {
                                    node_depth <= cap_total
                                        && self.device.tree_eligible(
                                            rows,
                                            pos,
                                            node_depth.max(trunk_depth),
                                            next_len,
                                        )
                                },
                            );
                            if added > 0 {
                                token_tree = Some(super::draft::TokenTree::from_nodes(tree.nodes));
                                suffix_extended = false;
                            }
                        }
                    }
                }
            }
        }
        let tree_view = token_tree.as_ref().cloned().unwrap_or_else(|| {
            super::draft::TokenTree::linear(anchor, &drafts, &probs[..dspark_depth])
        });
        let verify_n = tree_view.nodes.len();
        {
            let seq = &mut self.seqs[index];
            seq.verified += verify_n - 1;
            seq.tokens.truncate(pos + 1);
            if token_tree.is_none() {
                seq.tokens.extend_from_slice(&drafts);
            }
        }
        let gather = if let Some(ref tree) = token_tree {
            match inputs.engram {
                Some(reader) => self.device.engram_plan_tree(
                    inputs.config,
                    reader,
                    &self.seqs[index].tokens,
                    pos,
                    &tree.nodes,
                    &tree.anc,
                    0,
                    R_MAX,
                    None,
                )?,
                None => None,
            }
        } else {
            match inputs.engram {
                Some(reader) if self.early => self.device.engram_plan(
                    inputs.config,
                    reader,
                    &self.seqs[index].tokens,
                    pos + 1,
                    depth,
                    1,
                    R_MAX,
                    None,
                )?,
                Some(reader) => self.device.engram_plan(
                    inputs.config,
                    reader,
                    &self.seqs[index].tokens,
                    pos,
                    depth + 1,
                    0,
                    R_MAX,
                    None,
                )?,
                None => None,
            }
        };
        if token_tree.is_none()
            && let Some(reader) = inputs.engram
        {
            self.device
                .ple_set_rows(rows, reader, &self.seqs[index].tokens, (pos, verify_n), 0)?;
        }
        let te = Instant::now();
        if let Some(ref tree) = token_tree {
            let exchange = self
                .exchange
                .ok_or("tree decode requires device exchange")?;
            let id_bytes: Vec<u8> = tree
                .nodes
                .iter()
                .flat_map(|node| node.token.to_le_bytes())
                .collect();
            self.device
                .cuda
                .copy_htod(&Deviceptr(rows.b.row_ids), &id_bytes)?;
            self.device.begin_rows_device(
                rows,
                pos,
                inputs.embed.0,
                rows.b.row_ids,
                verify_n,
                exchange,
            )?;
            self.device
                .arm_rows_tree(rows, pos, &tree.nodes, &tree.anc)?;
        } else {
            match self.exchange {
                Some(_) if queued > 0 => {
                    self.device.begin_rows_queued(rows, pos, verify_n)?;
                }
                Some(exchange) => {
                    // An echo's or suffix-extended draft's ids are the host's; a plain draft's
                    // are where its chain wrote them.
                    let ids = if echo.is_some() || suffix_extended {
                        let ids = upload_ids(&self.seqs[index].tokens[pos..pos + verify_n]);
                        self.device
                            .cuda
                            .copy_htod(&Deviceptr(rows.b.row_ids), &ids)?;
                        rows.b.row_ids
                    } else {
                        draft.ids()
                    };
                    self.device.begin_rows_device(
                        rows,
                        pos,
                        inputs.embed.0,
                        ids,
                        verify_n,
                        exchange,
                    )?;
                }
                None => {
                    let mut hidden = anchor_row.clone();
                    hidden.extend(gather_rows(
                        self.device.cuda,
                        inputs,
                        &self.counter,
                        &drafts,
                    )?);
                    self.device.begin_rows(rows, pos, &hidden)?;
                }
            }
        }
        let tl = Instant::now();
        self.device.keep_recurrent = true;
        let funnel_nodes = (verify_n >= 3 && row_constraints.is_empty())
            .then_some((inputs.tail, tree_view.nodes.as_slice()));
        let gathered = self.device.spec_layers_gathered_funnel(
            rows,
            inputs.staged,
            &inputs.config.engram_layer_ids,
            self.pools.decode.as_ref(),
            gather.zip(self.staging.as_ref().map(Staging::of)),
            self.staging.as_ref(),
            reads,
            pos,
            verify_n,
            funnel_nodes,
        );
        self.device.keep_recurrent = false;
        let (waited, kept_map, funnel_split) = gathered?;
        let n = verify_n;
        self.send_ahead(ahead)?;
        let constraint_refs: Vec<Option<&sparkflash_api::constrained::TokenConstraint>> =
            if row_constraints.is_empty() {
                vec![None; kept_map.len()]
            } else {
                row_constraints
                    .iter()
                    .take(kept_map.len())
                    .map(Some)
                    .collect()
            };
        let head_samplers: Vec<_> = kept_map
            .iter()
            .map(|&orig| (sampler, pos + 1 + tree_view.nodes[orig].depth))
            .collect();
        let picks = self.device.head_rows_multi_c(
            rows,
            inputs.tail,
            inputs.transport,
            &head_samplers,
            &constraint_refs,
        )?;
        let th = Instant::now();
        if let (Some(own), Some(seen)) = (opening, self.openings.as_mut()) {
            seen.learn(anchor, own, picks[0].0);
        }
        let seq = &mut self.seqs[index];
        seq.phase_ms[0] += (tl - te).as_secs_f64() * 1e3;
        seq.phase_ms[1] += (te - t1).as_secs_f64() * 1e3;
        seq.phase_ms[2] += (th - tl).as_secs_f64() * 1e3;
        seq.phase_ms[3] += waited;
        let (mut win_orig, mut win_compact, mut step_tokens, mut picked_chain) =
            (vec![0usize], vec![0usize], Vec::new(), Vec::new());
        let mut cur_orig = 0usize;
        let mut cur_compact = 0usize;
        loop {
            let pick = picks[cur_compact];
            picked_chain.push(pick);
            let child = kept_map.iter().enumerate().find(|&(_, &orig)| {
                orig != 0
                    && tree_view.nodes[orig].parent == Some(cur_orig)
                    && tree_view.nodes[orig].token == pick.0
            });
            if let Some((c_compact, &c_orig)) = child {
                step_tokens.push(pick.0);
                win_orig.push(c_orig);
                win_compact.push(c_compact);
                cur_orig = c_orig;
                cur_compact = c_compact;
            } else {
                step_tokens.push(pick.0);
                break;
            }
        }
        let m = step_tokens.len() - 1;
        match (&echo, seq.echoes.as_mut()) {
            _ if plan.is_some() => {
                let own: (&[u32], &[f32]) = match &echo {
                    Some(_) => (&[], &[]),
                    None => (&drafted, &probs),
                };
                let plan = plan.as_ref().expect("the guard's");
                seq.learn_copies(own, copy_end.as_ref(), plan, &step_tokens);
                if let Some(copies) = seq.copies.as_mut() {
                    let undrafted = if echo.is_some() { ECHO_DRAFT_MS } else { 0.0 };
                    let ms = COPY_COST.ms(verify_n - 1) - undrafted;
                    copies.pace.observe(step_tokens.len(), ms);
                }
            }
            (Some((echo, _)), Some(echoes)) => {
                echoes.observe(echo.matched, depth, m.min(depth));
                seq.echoed.0 += 1;
                seq.echoed.1 += m.min(depth);
            }
            _ => seq
                .policy
                .observe(&probs, dspark_depth, m.min(dspark_depth)),
        }
        seq.steps += 1;
        seq.accepted += m;
        seq.reach(dspark_depth, m.min(dspark_depth));
        let mut step = step_tokens;
        let emitted = seq.emitted()
            - if token_tree.is_none() {
                drafts.len()
            } else {
                0
            };
        let mut finish = cut_step(&mut step, emitted, seq.max_new, &seq.stop_ids, seq.exact);
        if seq.constraint.is_some() {
            // Every emitted token is its verify row's pick: the accepted drafts equal theirs, and
            // the bonus is the next row's.
            for (row, &pick) in picked_chain.iter().enumerate().take(step.len()) {
                seq.constrain(pick);
                if seq.refused.is_some() {
                    let _ = rows.active_tree.take();
                    return self.refuse(index, pos, out).map(|()| n);
                }
                if seq.constraint.as_ref().is_some_and(|c| c.is_complete()) {
                    step.truncate(row + 1);
                    finish = Some(DeviceFinish::Stop);
                    break;
                }
            }
        }
        if self.print {
            println!(
                "spec step {}: pos {pos} {} {drafted:?} probs {probs:.3?} depth {depth} verify {:?} (nodes {verify_n} kept {}) accepted {m} draft {:.2} ms",
                seq.steps,
                if echo.is_some() { "echo" } else { "drafts" },
                picks.iter().map(|pick| pick.0).collect::<Vec<_>>(),
                kept_map.len(),
                (t1 - t0).as_secs_f64() * 1e3,
            );
        }
        seq.draft_ms += (t1 - t0).as_secs_f64() * 1e3;
        seq.tokens.truncate(pos + 1);
        seq.tokens.extend_from_slice(&step);
        let dspark_ref = match draft {
            super::draft::DraftState::DSpark(d) => Some(d.as_ref()),
            super::draft::DraftState::Stated(_) => None,
        };
        if let Some(finish) = finish {
            seq.verify_ms += t1.elapsed().as_secs_f64() * 1e3;
            // A recurrent stack keeps the anchor's row, as a step that accepted no draft does:
            // its live state then stands one past the anchor for the next turn to resume from.
            let mut valid = pos;
            if self.device.has_recurrent() {
                if n > 1 {
                    self.device.commit_recurrent(rows, lane, 0)?;
                }
                self.device
                    .commit_tree(rows, dspark_ref, pos, &[0], &[0], funnel_split)?;
                self.device.draft_seed(rows, Some(draft), pos, 1)?;
                valid = pos + 1;
            } else {
                let _ = rows.active_tree.take();
            }
            self.finish(index, finish, valid, true, step, out)?;
            return Ok(n);
        }
        // The recurrent state ran every verify row; it keeps the last accepted row's.
        if m + 1 < n {
            self.device.commit_recurrent(rows, lane, m)?;
        }
        self.device
            .commit_tree(rows, dspark_ref, pos, &win_orig, &win_compact, funnel_split)?;
        self.device.draft_seed(rows, Some(draft), pos, m + 1)?;
        self.seqs[index].pos = pos + m + 1;
        self.read_ahead(index)?;
        let seq = &mut self.seqs[index];
        seq.verify_ms += t1.elapsed().as_secs_f64() * 1e3;
        out.push(Emission {
            seq: id,
            tokens: step,
            done: None,
        });
        Ok(n)
    }

    /// The device rows of one plain step over the sequences `group` (each its own lane): each
    /// sequence's anchor `tokens[pos]` is one row at its own position, headed under its own
    /// sampler and constraint. Answers the rows run and each row's pick; the positions and tokens
    /// are the caller's to advance.
    fn token_rows(
        &mut self,
        group: &[usize],
        ahead: Ahead<'_>,
    ) -> Result<(usize, super::rows::HeadScored), String> {
        let (rows, inputs, draft) = (self.rows, self.inputs, self.draft);
        let exchange = self
            .exchange
            .ok_or("decode: several sequences need the exchange")?;
        // The step's reads land in the decode staging.
        self.wait_ahead()?;
        let mut segs = Vec::with_capacity(group.len());
        let mut parts = Vec::new();
        for (row, &index) in group.iter().enumerate() {
            let seq = &self.seqs[index];
            let lane = seq.lane.ok_or("decode: no lane")?;
            segs.push(Seg {
                lane,
                p0: seq.pos,
                n: 1,
                row0: row,
            });
            if let Some(reader) = inputs.engram {
                self.device
                    .ple_set_rows(rows, reader, &seq.tokens, (seq.pos, 1), row)?;
            }
            if let Some(reader) = inputs.engram
                && let Some(part) = self.device.engram_plan(
                    inputs.config,
                    reader,
                    &seq.tokens,
                    seq.pos,
                    1,
                    row,
                    R_MAX,
                    None,
                )?
            {
                parts.push(part);
            }
        }
        let gather = EngramGather::merge(parts)?;
        // The step's rows are each sequence's anchor, so its tokens are those anchors in row
        // order: the same list the device is handed as row ids, and the name a numerics dump gives
        // this forward.
        let tokens: Vec<u32> = group
            .iter()
            .map(|&index| self.seqs[index].tokens[self.seqs[index].pos])
            .collect();
        let ids: Vec<u8> = tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        self.device
            .cuda
            .copy_htod(&Deviceptr(rows.b.row_ids), &ids)?;
        self.device
            .begin_numerics(&tokens, self.seqs[group[0]].pos, tokens.len());
        let n = self.device.begin_rows_segments(
            rows,
            &segs,
            inputs.embed.0,
            rows.b.row_ids,
            exchange,
        )?;
        let (room, hold) = (self.room(), self.hold_after());
        let result = (|| {
            self.device.spec_layers_gathered(
                rows,
                inputs.staged,
                &inputs.config.engram_layer_ids,
                self.pools.decode.as_ref(),
                gather.zip(self.staging.as_ref().map(Staging::of)),
                self.staging.as_ref(),
                None,
                0,
                n,
            )?;
            ahead.ahead(room, hold)?;
            let samplers: Vec<(Sampler, usize)> = group
                .iter()
                .map(|&index| (self.seqs[index].sampler, self.seqs[index].pos + 1))
                .collect();
            let constraints: Vec<Option<&sparkflash_api::constrained::TokenConstraint>> = group
                .iter()
                .map(|&index| self.seqs[index].constraint.as_ref())
                .collect();
            let scored: Vec<bool> = group.iter().map(|&index| self.seqs[index].scored).collect();
            let picked = self.device.head_rows_scored(
                rows,
                inputs.tail,
                inputs.transport,
                &samplers,
                &constraints,
                &scored,
            )?;
            // The step's dump is written once its logits are out and before the draft pass: the
            // draft is this step's speculation, not a second forward's layers.
            self.device.finish_numerics();
            self.device.draft_seed(rows, draft, 0, n)?;
            Ok::<_, String>(picked)
        })();
        self.device.clear_segments();
        let (picks, scores) = result?;
        Ok((n, (picks, scores)))
    }

    /// One plain rows step over the sequences `group` (up to R_MAX, each its own lane): each
    /// sequence's anchor is one row at its own position, sampled under its own sampler.
    fn plain_step(
        &mut self,
        group: &[usize],
        out: &mut Vec<Emission>,
        ahead: Ahead<'_>,
    ) -> Result<usize, String> {
        let (n, (picks, scores)) = self.token_rows(group, ahead)?;
        // The scored rows come back in row order, one for each scored sequence of the group.
        let mut scores = scores.into_iter();
        for (row, &index) in group.iter().enumerate() {
            let score = if self.seqs[index].scored {
                scores.next()
            } else {
                None
            };
            let seq = &mut self.seqs[index];
            let pos = seq.pos;
            seq.steps += 1;
            let mut step = vec![seq.next_token(picks[row].0)];
            let finish = cut_step(
                &mut step,
                seq.emitted(),
                seq.max_new,
                &seq.stop_ids,
                seq.exact,
            );
            // The document's automaton advances on the emitted token; a complete document ends
            // the request here, because anything after it would be outside the schema.
            seq.constrain(picks[row]);
            if seq.refused.is_some() {
                self.refuse(index, pos + 1, out)?;
                continue;
            }
            seq.tokens.extend_from_slice(&step);
            if let (Some(row), false) = (score, step.is_empty()) {
                self.scores.push((seq.id, row));
            }
            let complete = seq.constraint.as_ref().is_some_and(|c| c.is_complete());
            let finish = if complete {
                Some(DeviceFinish::Stop)
            } else {
                finish
            };
            match finish {
                Some(finish) => self.finish(index, finish, pos + 1, true, step, out)?,
                None => {
                    seq.pos = pos + 1;
                    out.push(Emission {
                        seq: seq.id,
                        tokens: step,
                        done: None,
                    });
                }
            }
        }
        Ok(n)
    }
    /// One speculative step over the sequences `group` (each its own lane, at most R_MAX / 2):
    /// draft passes of up to [DraftState::pass_seqs] blocks draft every sequence's block from its
    /// anchor ([DeviceLayer::draft_blocks]), the step's R_MAX rows go to the anchors and then to the
    /// drafts most likely accepted ([`share_rows`]), and one rows step verifies every sequence's
    /// [anchor, drafts] as its own segment. Each sequence then accepts as [Self::spec_step] does.
    fn spec_multi_step(
        &mut self,
        group: &[usize],
        out: &mut Vec<Emission>,
        ahead: Ahead<'_>,
    ) -> Result<usize, String> {
        let k = self.k;
        if self.exchange.is_none() {
            return Err("decode: several sequences need the exchange".to_owned());
        }
        // A sequence whose drafter has no row before its anchor (see [Self::spec_step]) takes the
        // group onto one plain step, which captures it.
        if let Some(draft) = self.draft
            && group.iter().any(|&index| {
                let seq = &self.seqs[index];
                seq.lane.is_some_and(|lane| !draft.ready(lane, seq.pos))
            })
        {
            return self.plain_step(group, out, ahead);
        }
        let floor = self.spec_floor.unwrap_or(0.0);
        // The step's reads land in the decode staging.
        self.wait_ahead()?;
        let t0 = Instant::now();
        // Each sequence's echo where it beats the drafter ([Self::spec_step]): the drafter drafts
        // the others, and runs not at all when every sequence copies.
        let mut echoes = Vec::with_capacity(group.len());
        let sharing = self.copies.filter(|parts| parts.shared);
        let mut ends = Vec::with_capacity(group.len());
        for &index in group {
            let end = match sharing {
                Some(_) => self.copy_at_end(index, group.len()),
                None => None,
            };
            let lead = match (sharing, &end, &self.seqs[index].copies) {
                (Some(parts), Some(end), Some(copies)) if parts.lead => {
                    let (rate, cost) = self.copy_price(index, true);
                    copies.lead(end, rate, cost)
                }
                _ => None,
            };
            ends.push(end);
            let most = self.echo_room(self.seqs[index].pos, group.len());
            echoes.push(match lead {
                Some(lead) => Some((
                    Echo {
                        tokens: lead.tokens,
                        matched: lead.matched,
                    },
                    lead.odds[0],
                )),
                None => self.echo(index, most),
            });
        }
        let drafting: Vec<usize> = group
            .iter()
            .zip(&echoes)
            .filter(|(_, echo)| echo.is_none())
            .map(|(&index, _)| index)
            .collect();
        // No sequence can take more draft rows than the anchors leave, so none drafts deeper.
        let mut fresh = if drafting.is_empty() {
            Vec::new()
        } else {
            self.draft_group(&drafting, k.min(R_MAX - group.len()))?
        }
        .into_iter();
        let mut drafted = Vec::with_capacity(group.len());
        for echo in &echoes {
            drafted.push(match echo {
                Some((echo, p)) => (echo.tokens.clone(), vec![*p as f32; echo.tokens.len()]),
                None => fresh
                    .next()
                    .ok_or("decode: the draft pass answered fewer blocks than it drafted")?,
            });
        }
        // A reply's first step: its first token and the drafter's own first draft, and in the
        // draft's place the token that followed last time when the drafter missed it then.
        let mut opened: Vec<Option<(u32, u32)>> = vec![None; group.len()];
        if let Some(seen) = self.openings.as_ref() {
            for (((&index, (drafts, _)), opened), echo) in
                group.iter().zip(&mut drafted).zip(&mut opened).zip(&echoes)
            {
                let seq = &self.seqs[index];
                if seq.pos != seq.prompt_len || seq.constraint.is_some() || echo.is_some() {
                    continue;
                }
                let Some(&own) = drafts.first() else {
                    continue;
                };
                let first = seq.tokens[seq.pos];
                *opened = Some((first, own));
                if let Some(next) = seen.offer(first, own) {
                    drafts[0] = next;
                }
            }
        }
        let t1 = Instant::now();
        // What each sequence offers the step: its lead copy as it stands, or the drafter's tokens
        // and the copy that follows them. The drafter's own block stays in `drafted`, to learn from.
        let mut plans: Vec<Option<Plan>> = vec![None; group.len()];
        let mut own = vec![None; group.len()];
        if let Some(parts) = sharing {
            for (at, &index) in group.iter().enumerate() {
                let Some(copies) = self.seqs[index].copies.as_ref() else {
                    continue;
                };
                let plan = match &echoes[at] {
                    Some((echo, _)) => Some(Plan {
                        odds: copies.odds.each(echo.matched, echo.tokens.len()),
                        tokens: echo.tokens.clone(),
                        drafted: 0,
                        matched: echo.matched,
                    }),
                    None => {
                        let (drafts, probs) = &drafted[at];
                        self.copy_plan(
                            index,
                            group.len(),
                            (drafts, probs),
                            ends[at].as_ref(),
                            parts,
                        )
                    }
                };
                if let Some(plan) = &plan {
                    let tokens = std::mem::replace(&mut drafted[at].0, plan.tokens.clone());
                    own[at] = echoes[at].is_none().then_some(tokens);
                }
                plans[at] = plan;
            }
        }
        let chains: Vec<Vec<f64>> = group
            .iter()
            .zip(&drafted)
            .zip(&echoes)
            .zip(&plans)
            .map(|(((&index, (_, probs)), echo), plan)| {
                let seq = &self.seqs[index];
                match (plan, echo, seq.echoes.as_ref()) {
                    (Some(plan), ..) => plan.chain(),
                    (None, Some((echo, _)), Some(echoes)) => echoes.chain(echo),
                    _ => seq.policy.chain(probs),
                }
            })
            .collect();
        let model = if sharing.is_some_and(|parts| parts.cost) {
            super::spec::copy_step_cost()
        } else {
            super::spec::batch_step_cost()
        };
        let mut depths = share_rows(&chains, R_MAX - group.len(), floor, model);
        // A copying sequence's rows past its first few lengthen every sequence's step: they may
        // slow the shared step by [ECHO_SHARE_GROWTH] at most.
        let copying: Vec<bool> = echoes
            .iter()
            .zip(&plans)
            .map(|(echo, plan)| echo.is_some() || plan.as_ref().is_some_and(|p| p.copied() > 0))
            .collect();
        let growth = match sharing {
            Some(_) => COPY_SHARE_GROWTH,
            None => ECHO_SHARE_GROWTH,
        };
        sparkflash_runtime::cap_rows(
            &mut depths,
            &copying,
            ECHO_FIRST,
            growth,
            &super::spec::band(model),
        );
        for (plan, &depth) in plans.iter_mut().zip(&depths) {
            if let Some(plan) = plan {
                plan.cut(depth);
            }
        }
        for ((&index, (drafts, _)), &depth) in group.iter().zip(&drafted).zip(&depths) {
            let seq = &mut self.seqs[index];
            let pos = seq.pos;
            seq.verified += depth;
            seq.tokens.truncate(pos + 1);
            seq.tokens.extend_from_slice(&drafts[..depth]);
        }
        let (n, segs, picks) = self.verify_segments(group, &depths, ahead)?;
        if let Some(seen) = self.openings.as_mut() {
            for (opened, seg) in opened.iter().zip(&segs) {
                if let Some((first, own)) = *opened {
                    seen.learn(first, own, picks[seg.row0].0);
                }
            }
        }
        let (draft_ms, verify_ms) = (
            (t1 - t0).as_secs_f64() * 1e3,
            t1.elapsed().as_secs_f64() * 1e3,
        );
        let mut told = 0;
        for (at, (((&index, (drafts, probs)), seg), echo)) in group
            .iter()
            .zip(&drafted)
            .zip(&segs)
            .zip(&echoes)
            .enumerate()
        {
            let depth = seg.n - 1;
            let seq = &mut self.seqs[index];
            let pos = seq.pos;
            let mut m = 0usize;
            while m < depth && drafts[m] == picks[seg.row0 + m].0 {
                m += 1;
            }
            let mut step = drafts[..m].to_vec();
            step.push(picks[seg.row0 + m].0);
            told += step.len();
            match (echo, seq.echoes.as_mut()) {
                _ if plans[at].is_some() => {
                    let own: (&[u32], &[f32]) = match &own[at] {
                        Some(drafts) => (drafts, probs),
                        None => (&[], &[]),
                    };
                    let plan = plans[at].as_ref().expect("the guard's");
                    seq.learn_copies(own, ends[at].as_ref(), plan, &step);
                }
                (Some((echo, _)), Some(echoes)) => {
                    echoes.observe(echo.matched, depth, m);
                    seq.echoed.0 += 1;
                    seq.echoed.1 += m;
                }
                _ => seq.policy.observe(probs, depth, m),
            }
            seq.steps += 1;
            seq.accepted += m;
            seq.reach(depth, m);
            seq.draft_ms += draft_ms;
            seq.verify_ms += verify_ms;
            let emitted = seq.emitted() - depth;
            let finish = cut_step(&mut step, emitted, seq.max_new, &seq.stop_ids, seq.exact);
            if self.print {
                println!(
                    "spec multi step {}: seq {} pos {pos} drafts {drafts:?} probs {probs:.3?} depth {depth} accepted {m}",
                    seq.steps, seq.id
                );
            }
            seq.tokens.truncate(pos + 1);
            seq.tokens.extend_from_slice(&step);
            if let Some(finish) = finish {
                // A recurrent stack keeps the anchor's row, as a step that accepted no draft
                // does: its live state then stands one past the anchor for the next turn.
                let mut valid = pos;
                if self.device.has_recurrent() {
                    self.keep_verified(index, seg, 0)?;
                    valid = pos + 1;
                }
                self.finish(index, finish, valid, true, step, out)?;
                continue;
            }
            let id = seq.id;
            self.keep_verified(index, seg, m)?;
            out.push(Emission {
                seq: id,
                tokens: step,
                done: None,
            });
        }
        if sharing.is_some() {
            use sparkflash_runtime::StepWall as _;
            let ms = super::spec::band(model).ms(group.len(), n);
            self.pace.observe(told, ms);
        }
        Ok(n)
    }

    /// Each sequence of `group`'s draft block from its anchor `tokens[pos]`, `depth` deep, in
    /// passes of up to [DraftState::pass_seqs] blocks ([DeviceLayer::draft_blocks]): the drafts
    /// and the drafter's probability of each.
    fn draft_group(&mut self, group: &[usize], depth: usize) -> Result<Vec<Drafted>, String> {
        let (rows, inputs) = (self.rows, self.inputs);
        let draft = self
            .draft
            .ok_or("decode: a shared step needs the drafter")?;
        let blocks = group
            .iter()
            .map(|&index| {
                let seq = &self.seqs[index];
                Ok(DraftBlock {
                    lane: seq.lane.ok_or("decode: no lane")?,
                    d: seq.pos,
                    anchor: seq.tokens[seq.pos],
                    sampler: seq.sampler,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut drafted = Vec::with_capacity(blocks.len());
        for pass in blocks.chunks(draft.pass_seqs()) {
            drafted.extend(self.device.draft_blocks(
                rows,
                draft,
                inputs.tail,
                inputs.transport,
                inputs.embed.0,
                pass,
                depth,
            )?);
        }
        Ok(drafted)
    }

    /// One rows step verifying each sequence of `group` as its own segment: its anchor and the
    /// `depths[j]` drafts after it, already in `tokens[pos..]`. Every row is headed under its
    /// sequence's sampler and seeds its lane's drafter rings. Answers the rows, the segments
    /// and each row's pick; the acceptance is the caller's.
    fn verify_segments(
        &mut self,
        group: &[usize],
        depths: &[usize],
        ahead: Ahead<'_>,
    ) -> Result<Verified, String> {
        let (rows, inputs, draft) = (self.rows, self.inputs, self.draft);
        let exchange = self
            .exchange
            .ok_or("decode: several sequences need the exchange")?;
        let mut segs = Vec::with_capacity(group.len());
        let mut ids = Vec::with_capacity(R_MAX * 4);
        let mut parts = Vec::new();
        let mut row0 = 0;
        for (&index, &depth) in group.iter().zip(depths) {
            let seq = &self.seqs[index];
            let (pos, n) = (seq.pos, depth + 1);
            segs.push(Seg {
                lane: seq.lane.ok_or("decode: no lane")?,
                p0: pos,
                n,
                row0,
            });
            ids.extend(
                seq.tokens[pos..pos + n]
                    .iter()
                    .flat_map(|id| id.to_le_bytes()),
            );
            if let Some(reader) = inputs.engram {
                self.device
                    .ple_set_rows(rows, reader, &seq.tokens, (pos, n), row0)?;
            }
            if let Some(reader) = inputs.engram
                && let Some(part) = self.device.engram_plan(
                    inputs.config,
                    reader,
                    &seq.tokens,
                    pos,
                    n,
                    row0,
                    R_MAX,
                    None,
                )?
            {
                parts.push(part);
            }
            row0 += n;
        }
        let gather = EngramGather::merge(parts)?;
        self.device
            .cuda
            .copy_htod(&Deviceptr(rows.b.row_ids), &ids)?;
        let n = self.device.begin_rows_segments(
            rows,
            &segs,
            inputs.embed.0,
            rows.b.row_ids,
            exchange,
        )?;
        let (room, hold) = (self.room(), self.hold_after());
        let result = (|| {
            self.device.keep_recurrent = true;
            let layers = self.device.spec_layers_gathered(
                rows,
                inputs.staged,
                &inputs.config.engram_layer_ids,
                self.pools.decode.as_ref(),
                gather.zip(self.staging.as_ref().map(Staging::of)),
                self.staging.as_ref(),
                None,
                0,
                n,
            );
            self.device.keep_recurrent = false;
            layers?;
            ahead.ahead(room, hold)?;
            let samplers: Vec<(Sampler, usize)> = group
                .iter()
                .zip(&segs)
                .flat_map(|(&index, seg)| {
                    let sampler = self.seqs[index].sampler;
                    (0..seg.n).map(move |row| (sampler, seg.p0 + 1 + row))
                })
                .collect();
            let picks =
                self.device
                    .head_rows_multi(rows, inputs.tail, inputs.transport, &samplers)?;
            // Every verify row seeds its lane's drafter rings: a rejected draft's row sits where
            // the next draft block writes its own rows, before anything reads it.
            self.device.draft_seed(rows, draft, 0, n)?;
            Ok::<_, String>(picks)
        })();
        self.device.clear_segments();
        Ok((n, segs, result?))
    }

    /// Keeps the anchor and the first `m` drafts of sequence `index`'s verify segment `seg`:
    /// its position moves past them, and its lane's state goes back to there.
    fn keep_verified(&mut self, index: usize, seg: &Seg, m: usize) -> Result<(), String> {
        let pos = self.seqs[index].pos;
        self.seqs[index].pos = pos + m + 1;
        // The recurrent state ran every verify row; it keeps the last accepted row's.
        if m + 1 < seg.n {
            self.device
                .commit_recurrent(self.rows, seg.lane, seg.row0 + m)?;
        }
        self.enter(seg.lane)?;
        self.device.rewind_rows(pos + m + 1);
        Ok(())
    }
}

/// A bulk chunk's reads in flight and the pinned buffer they land in.
fn chunk_reads<'c, 'r, 's>(
    current: Option<&'c PrefillReads<'r>>,
    staging: Option<&'s [HostMapped; 2]>,
) -> Option<(&'c GatherTask<'r>, &'s HostMapped)> {
    current
        .zip(staging)
        .map(|(current, staging)| (&*current.task, &staging[current.buffer]))
}

/// Plans sequence `id`'s Engram reads for its rows p..p+n (history `tokens`) and submits them to
/// `reads`, landing in `staging[buffer]`: None when the run reads no Engram or the rows read none.
#[allow(clippy::too_many_arguments)]
fn submit_chunk_reads<'r>(
    device: &mut DeviceLayer<'_>,
    inputs: &SpecInputs<'r>,
    reads: Option<&Reads<'r>>,
    exchange: (usize, usize),
    id: u64,
    tokens: &[u32],
    p: usize,
    n: usize,
    staging: Option<&[HostMapped; 2]>,
    buffer: usize,
) -> Result<Option<PrefillReads<'r>>, String> {
    let (Some(reader), Some(reads), Some(staging)) = (inputs.engram, reads, staging) else {
        return Ok(None);
    };
    let shard = reader.shard.then_some(exchange);
    let Some(mut gather) = device.engram_plan(inputs.config, reader, tokens, p, n, 0, n, shard)?
    else {
        return Ok(None);
    };
    gather.cached = false;
    let task = reads.submit(
        gather,
        Staging::of(&staging[buffer]),
        super::spec::prefill_read_threads(),
    )?;
    Ok(Some(PrefillReads {
        seq: id,
        p,
        n,
        task,
        buffer,
    }))
}

/// A bulk rows state's pinned Engram staging pair, when the run reads Engram.
fn bulk_staging<'s>(state: &'s RowsState, inputs: &SpecInputs<'_>) -> Option<&'s [HostMapped; 2]> {
    state
        .bulk
        .as_ref()
        .and_then(|bulk| bulk.engram_staging.as_ref())
        .filter(|_| inputs.engram.is_some())
}

/// A chunk's token ids as the embedding upload takes them: an image span's positions are the
/// placeholder's row (the tower rank overwrites them before the exchange).
fn upload_ids(tokens: &[u32]) -> Vec<u8> {
    let image_token = crate::device_link::image_token_id();
    tokens
        .iter()
        .map(|&id| match image_token {
            Some(image_token) if id == HASH_SENTINEL => image_token,
            _ => id,
        })
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// One tick of [`Batch`] as the shared [`tick_prefill`] runs it: the order, the copy from another
/// lane, the whole-chunk test, the shared rows, the lane memory and the two prefills are the
/// scheduler's own; the rule that chooses among them is the runtime's.
struct Ticking<'t, 'b, 'a, 'r> {
    batch: &'t mut Batch<'b, 'a, 'r>,
    out: &'t mut Vec<Emission>,
    /// The (sequence, first row, rows) the tick's prefill ran, for the trace line.
    prefilled: Option<(u64, usize, usize)>,
}

impl TogetherHost for Ticking<'_, '_, '_, '_> {
    type Error = String;

    fn order(&self) -> Vec<(usize, usize)> {
        self.batch.prefill_order()
    }

    fn adopt(&mut self, index: usize) -> Result<(), String> {
        self.batch.adopt(index)
    }

    fn whole(&self, index: usize, budget: usize) -> Option<usize> {
        self.batch.whole_chunk(index, budget).map(|(left, ..)| left)
    }

    fn shared(&self, lead: usize, other: usize) -> usize {
        let seq = &self.batch.seqs[other];
        common_prefix(&self.batch.seqs[lead].tokens, &[], &seq.tokens, &seq.images)
    }

    fn pos(&self, index: usize) -> usize {
        self.batch.seqs[index].pos
    }

    fn back(&mut self, index: usize) -> Result<bool, String> {
        let seq = &self.batch.seqs[index];
        let (Phase::Prefill { target, .. }, Some(lane)) = (seq.phase, seq.lane) else {
            return Ok(false);
        };
        let positions = target + draft::draft_block() + self.batch.k + 2;
        self.batch.grow(lane, positions)
    }
}

impl TickHost for Ticking<'_, '_, '_, '_> {
    fn decoding(&self) -> bool {
        self.batch.decoding()
    }

    fn left(&self, index: usize) -> usize {
        let seq = &self.batch.seqs[index];
        match seq.phase {
            Phase::Prefill { target, .. } => target.saturating_sub(seq.pos),
            Phase::Waiting | Phase::Decode => 0,
        }
    }

    fn budget(&self, decoding: bool) -> usize {
        self.batch.bulk_budget(decoding).0
    }

    fn ways(&self) -> usize {
        self.batch.together_ways()
    }

    fn prefill_together(&mut self, picked: &[usize]) -> Result<usize, String> {
        let seq = &self.batch.seqs[picked[0]];
        let (id, from) = (seq.id, seq.pos);
        let ran = self.batch.prefill_together(picked, self.out)?;
        self.prefilled = Some((id, from, ran));
        Ok(ran)
    }

    fn prefill_one(&mut self, index: usize, decoding: bool) -> Result<usize, String> {
        let seq = &self.batch.seqs[index];
        let (id, from) = (seq.id, seq.pos);
        self.batch.prefill(index, decoding, self.out)?;
        // A preempted sequence went back to position 0.
        let ran = self.batch.seqs[index].pos.saturating_sub(from);
        self.prefilled = Some((id, from, ran));
        Ok(ran)
    }
}

impl Drop for Batch<'_, '_, '_> {
    fn drop(&mut self) {
        // Reads still in flight land in the staging buffers: wait for them before they are freed.
        let _ = self.wait_ahead();
        let _ = self.wait_prefill_next();
        let _ = self.device.cuda.synchronize();
        self.device.clear_segments();
        if let Some(staging) = self.staging.take() {
            self.device.cuda.free_host_mapped(&staging);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DecodeShare, R_MAX, bulk_rows, common_prefix, constraint_refusal, decoder_resume,
        decoder_skip_rule, decoder_warm, encoder_layers, first_tokens, reusable_shared,
        runs_decoder, share_rows, skip_end_after, stair_room, stair_skip,
    };
    use sparkflash_api::constrained::TokenConstraint;
    use sparkflash_api::vocab::TokenBytes;
    use sparkflash_runtime::tick::PREFIX_REUSE_MIN_ROWS;

    #[test]
    fn a_tick_sends_first_tokens_ahead_and_keeps_the_ends() {
        let emission = |seq, tokens: &[u32], done: bool| super::Emission {
            seq,
            tokens: tokens.to_vec(),
            done: done.then(|| Err("ended".to_owned())),
        };
        // A placement's refusal, then the prompt half: a first token, a prompt that ended on its
        // first token, an end with no token.
        let mut out = vec![
            emission(1, &[], true),
            emission(2, &[7], false),
            emission(3, &[8], true),
            emission(4, &[], true),
        ];
        let first = first_tokens(&mut out, 1);
        assert_eq!(first.len(), 1);
        assert_eq!((first[0].seq, first[0].tokens.as_slice()), (2, &[7][..]));
        let left: Vec<u64> = out.iter().map(|emission| emission.seq).collect();
        assert_eq!(left, [1, 3, 4]);
        // Nothing from the prompt half: nothing moves.
        assert!(first_tokens(&mut out, 3).is_empty());
        assert_eq!(out.len(), 3);
    }

    /// The decoder skip runs only on a stack with an encoder half (DeepSeek's compressed-key
    /// owners) and no recurrent decoder block. A stack without one (Inkling, GLM, a derived dense one)
    /// never skips, and asking for it there is refused: the skipped rows would leave the upper
    /// layers' caches holding an earlier sequence's rows.
    #[test]
    fn the_decoder_skip_needs_an_encoder_half() {
        assert_eq!(decoder_skip_rule(None, true, None), Ok(true));
        assert_eq!(decoder_skip_rule(Some(false), true, None), Ok(false));
        assert_eq!(decoder_skip_rule(Some(true), true, None), Ok(true));
        assert_eq!(decoder_skip_rule(None, false, None), Ok(false));
        assert_eq!(decoder_skip_rule(Some(false), false, None), Ok(false));
        let refused = decoder_skip_rule(Some(true), false, None).expect_err("refused by name");
        assert!(refused.contains("no encoder half"), "{refused}");
        assert_eq!(decoder_skip_rule(None, true, Some(30)), Ok(false));
        assert!(decoder_skip_rule(Some(true), true, Some(30)).is_err());
    }

    /// A GLM serve's kernel rows are the GLM arm's (its row GEMV decode), not the base's
    /// tensor-core decode; DeepSeek keeps its own; an undeclared family keeps the base's rows.
    #[test]
    fn the_ledgers_kernel_rows_are_the_served_arms() {
        use sparkflash_model::ledger::named;
        use sparkflash_model::{State, Strategy};
        let row = |rows: &[(Strategy, State)], strategy| {
            rows.iter()
                .find(|(s, _)| *s == strategy)
                .map(|(_, state)| *state)
        };
        let glm = named("glm").expect("the GLM ledger is carried");
        let base = named("deepseek").expect("the DeepSeek ledger is carried");
        let (name, rows) = super::declared_rows("glm5_next");
        assert_eq!(name, "GLM");
        for strategy in [
            Strategy::TensorCorePrompt,
            Strategy::TensorCoreDecode,
            Strategy::StoredArithmetic,
        ] {
            assert_eq!(
                row(&rows, strategy),
                row(glm.rows, strategy),
                "{strategy:?}"
            );
        }
        assert!(matches!(
            row(&rows, Strategy::TensorCoreDecode),
            Some(State::Off(_))
        ));
        assert_eq!(row(&rows, Strategy::Group), row(base.rows, Strategy::Group));
        let (name, rows) = super::declared_rows("deepseek_v41");
        assert_eq!((name, rows.as_slice()), ("DeepSeek", base.rows));
        let (name, rows) = super::declared_rows("no_such_family");
        assert_eq!((name, rows.as_slice()), ("no_such_family", base.rows));
    }

    #[test]
    fn a_constrained_pick_the_schema_cannot_take_ends_only_its_sequence() {
        let vocab = TokenBytes::shared(
            ["{", "}", "x"]
                .iter()
                .enumerate()
                .map(|(id, text)| (id as u32, (*text).to_owned())),
        );
        let schema = serde_json::json!({"type": "object", "additionalProperties": false});
        let mut constraint = TokenConstraint::new(&schema, vocab, None).expect("schema compiles");
        assert_eq!(constraint_refusal(&mut constraint, (0, 1.5)), None);
        // No rank admitted an id: the head's value is -infinity whatever id it carries.
        let error = constraint_refusal(&mut constraint, (1, f32::NEG_INFINITY));
        assert!(error.is_some_and(|error| error.contains("admits no vocabulary token")));
        // An id the automaton refuses is the sequence's error, not the step's.
        let error = constraint_refusal(&mut constraint, (2, 0.0));
        assert!(error.is_some_and(|error| error.contains("token 2 leaves the schema")));
        assert_eq!(constraint_refusal(&mut constraint, (1, 0.0)), None);
        assert!(constraint.is_complete());
    }

    #[test]
    fn the_decoders_get_what_the_prefill_deadlines_leave() {
        let share = DecodeShare::new(0.5, 200_000.0);
        let allowed = |prefills: &[(usize, f64)], row_ms| share.allowed(prefills, row_ms);
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        // 100K rows at 0.75 ms need 75 s of the 200 s: capped at half.
        assert!(close(allowed(&[(100_000, 0.0)], 0.75), 0.5));
        // 200K rows need 150 s: a quarter of the time is spare.
        assert!(close(allowed(&[(200_000, 0.0)], 0.75), 0.25));
        // The prompt after it waits for both: 50 s of its 100 s are spare, or 10 s of its 60 s.
        assert!(close(
            allowed(&[(40_000, 0.0), (40_000, 100_000.0)], 0.625),
            0.5
        ));
        assert!(close(
            allowed(&[(40_000, 0.0), (40_000, 140_000.0)], 0.625),
            1.0 / 6.0
        ));
        // Late: every tick prefills.
        assert!(close(allowed(&[(200_000, 60_000.0)], 0.75), 0.0));
        assert!(close(allowed(&[], 0.75), 0.5));
    }

    #[test]
    fn a_short_tail_rides_with_the_chunk_before_it() {
        assert_eq!(bulk_rows(540, 512, 768, None, R_MAX), 540);
        assert_eq!(bulk_rows(769, 512, 768, None, R_MAX), 512);
        assert_eq!(bulk_rows(5000, 4096, 4096, None, R_MAX), 4096);
        assert_eq!(bulk_rows(100, 4096, 4096, None, R_MAX), 100);
    }

    #[test]
    fn the_rows_before_the_decoder_s_take_a_chunk_beside_them() {
        let warm = decoder_warm();
        let split = Some(warm);
        // A tick of three chunks, as the scheduler asks for them: the last of the tick gets no
        // split, so the split never adds a tick.
        let tick = |left: usize| {
            let mut chunks = Vec::new();
            let mut left = left;
            for slot in 0..3 {
                if left == 0 {
                    break;
                }
                let n = bulk_rows(left, 4096, 4096, split.filter(|_| slot < 2), R_MAX);
                chunks.push(n);
                left -= n;
            }
            chunks
        };
        // 4126 rows: the 30-row tail no longer takes a tick (and an expert pass) of its own, and
        // only the decoder's rows run its layers.
        assert_eq!(tick(4126), [4126 - warm, warm]);
        assert_eq!(tick(9000), [4096, 9000 - 4096 - warm, warm]);
        // Three full chunks still fill the tick.
        assert_eq!(tick(12000), [4096, 4096, 3808]);
        // A prompt within a window or so of the decoder's rows stays one chunk.
        assert_eq!(tick(warm + R_MAX), [warm + R_MAX]);
        assert_eq!(tick(2000), [2000]);
    }

    #[test]
    fn only_the_prompt_s_last_rows_run_the_decoder_layers() {
        let warm = decoder_warm();
        // The plan's encoder half is 21 layers of 40, leaving 19 decoder layers of a 128-row
        // window plus the drafter's window.
        assert_eq!(encoder_layers(), 21);
        assert_eq!(warm, 19 * 127 + 128);
        // A 32K prompt in 4096-row chunks: the last chunk runs them.
        let target = 8 * 4096;
        let decoder: Vec<bool> = (0..8)
            .map(|chunk| runs_decoder(chunk * 4096, 4096, target, warm))
            .collect();
        assert_eq!(
            decoder,
            [false, false, false, false, false, false, false, true]
        );
        // A short last chunk: the chunk before it reaches into the last rows too.
        let target = 8 * 4096 + 100;
        assert!(runs_decoder(7 * 4096, 4096, target, warm));
        assert!(!runs_decoder(6 * 4096, 4096, target, warm));
        // Rows that end the warm extent before the end skip them; one more row does not.
        assert!(!runs_decoder(0, 1000, 1000 + warm, warm));
        assert!(runs_decoder(0, 1001, 1000 + warm, warm));
        // A prompt shorter than that runs every layer.
        assert!(runs_decoder(0, 64, warm, warm));
    }

    #[test]
    fn each_decoder_layer_skips_only_rows_the_prompt_no_longer_needs() {
        let warm = decoder_warm();
        let room = stair_room();
        // 19 decoder layers: the last one starts 18 windows in, a whole number of row steps.
        assert_eq!(room, 18 * 127 / R_MAX * R_MAX);
        for (target, p0, n) in [
            // The decoder chunk a long prompt's tick splits off: exactly the warm rows.
            (40_000, 40_000 - warm, warm),
            // A chunk that reaches a little before them.
            (6_000, 2_000, 4_000),
            // A prompt shorter than the warm rows, in one chunk.
            (1_500, 0, 1_500),
        ] {
            let needed = target as isize - warm as isize;
            let mut last = 0;
            for k in 0..19 {
                let skip = stair_skip(p0, needed, k, room, n);
                // Every row the layer needs runs: none at or past needed + k(W - 1) is skipped.
                assert!((p0 + skip) as isize <= (needed + (k * 127) as isize).max(p0 as isize));
                assert_eq!(skip % R_MAX, 0);
                assert!(skip >= last && skip <= room && n - skip > R_MAX);
                // The last W rows, which decode's windows and the drafter read, always run.
                assert!(n - skip >= 128);
                last = skip;
            }
        }
        // The split-off chunk's layer 0 runs every row and its last layer skips the most.
        assert_eq!(
            stair_skip(40_000 - warm, 40_000 - warm as isize, 0, room, warm),
            0
        );
        assert_eq!(
            stair_skip(40_000 - warm, 40_000 - warm as isize, 18, room, warm),
            room
        );
        // A short prompt's early decoder layers have nothing to skip.
        assert_eq!(stair_skip(0, 1_500 - warm as isize, 8, room, 1_500), 0);
    }

    #[test]
    fn a_lane_remembers_where_its_decoder_rows_restart() {
        let mut end = 0;
        end = skip_end_after(end, 0, 4096, false);
        end = skip_end_after(end, 4096, 4096, false);
        assert_eq!(end, 8192);
        // The decoder rows after the skipped ones continue from there.
        end = skip_end_after(end, 8192, 4096, true);
        assert_eq!(end, 8192);
        assert_eq!(skip_end_after(end, 12_288, 64, true), 8192);
        // A resume below the end starts a run of its own.
        assert_eq!(skip_end_after(end, 5000, 4096, true), 5000);
        // A lane that never skipped stays so.
        assert_eq!(skip_end_after(0, 4096, 64, true), 0);
    }

    #[test]
    fn a_resume_reads_only_the_full_run_s_windows() {
        let warm = decoder_warm();
        // A lane that never skipped resumes anywhere.
        assert_eq!(decoder_resume(0, 100, 200, warm), 100);
        // An agent's next turn: its last prompt's last rows and the decoded tokens ran every
        // layer, so the lane resumes where it stopped.
        let skip_end = 30_000;
        let end = skip_end + warm + 500;
        assert_eq!(decoder_resume(skip_end, end, end + 300, warm), end);
        // A long new part runs decoder rows of its own from far enough back.
        assert_eq!(
            decoder_resume(skip_end, 10_000, 10_000 + warm, warm),
            10_000
        );
        // A short new part after skipped rows backs up the warm extent from the end, or to the
        // start.
        assert_eq!(
            decoder_resume(skip_end, 20_000, 20_500, warm),
            20_500 - warm
        );
        assert_eq!(decoder_resume(skip_end, 1000, 2000, warm), 0);
    }

    #[test]
    fn a_lane_shares_the_prompt_up_to_the_first_difference() {
        assert_eq!(common_prefix(&[1, 2, 3, 4], &[], &[1, 2, 3, 9, 9], &[]), 3);
        assert_eq!(common_prefix(&[1, 2], &[], &[1, 2, 3], &[]), 2);
        assert_eq!(common_prefix(&[], &[], &[1], &[]), 0);
    }

    #[test]
    fn a_short_match_does_not_spend_a_lane_s_long_prefix() {
        // The default floor: a 200-row match on a lane holding 1,200 rows is kept for a later
        // turn, and the same match on a lane holding 200 rows is used (that lane holds nothing
        // worth keeping).
        assert_eq!(reusable_shared(200, 1200, PREFIX_REUSE_MIN_ROWS), 0);
        assert_eq!(reusable_shared(200, 200, PREFIX_REUSE_MIN_ROWS), 200);
        assert_eq!(reusable_shared(256, 1200, PREFIX_REUSE_MIN_ROWS), 256);
        assert_eq!(reusable_shared(1200, 1200, PREFIX_REUSE_MIN_ROWS), 1200);
        // The knob's control arm: 0 credits every match, which is the pre-!197 behaviour the
        // reporter measured at 86% cache hits.
        assert_eq!(reusable_shared(200, 1200, 0), 200);
        assert_eq!(reusable_shared(0, 1200, 0), 0);
    }

    #[test]
    fn rows_go_to_the_likeliest_drafts_while_they_pay() {
        let flat = super::spec::batch_step_cost_from(None);
        let chains = [vec![0.9, 0.8, 0.3], vec![0.95, 0.5, 0.1], vec![0.15]];
        // 0.95 (b), 0.9 (a), 0.8 (a), 0.5 (b) raise the modelled rate (3.95 / 43.6 up to 6.15 /
        // 55.6 tokens a ms); 0.3 (a) lowers it; 0.15 and 0.1 are under the floor.
        assert_eq!(share_rows(&chains, 8, 0.2, flat), [2, 2, 0]);
        assert_eq!(share_rows(&chains, 3, 0.2, flat), [2, 1, 0]);
        assert_eq!(share_rows(&chains, 0, 0.2, flat), [0, 0, 0]);
        // A tie goes to the lower sequence.
        assert_eq!(share_rows(&[vec![0.9], vec![0.9]], 1, 0.0, flat), [1, 0]);
        // Drafts that are nearly sure take the whole budget.
        let sure = vec![vec![0.99; 5]; 8];
        assert_eq!(share_rows(&sure, 24, 0.2, flat).iter().sum::<usize>(), 24);
        // A lone unlikely draft is not worth a row.
        assert_eq!(share_rows(&[vec![0.1], vec![0.1]], 4, 0.0, flat), [0, 0]);
    }

    /// The unset knob is the model the share ran before the bend existed: 27 ms for a c=1 step's
    /// anchor plus 4 ms a verified row, and [super::spec::SEQ_MS] a sequence past the first. The
    /// flat band is stated over the step's actual rows, so it must be `(27 - 4) + 4 * rows` for
    /// the equality to hold; stating it as 27 + 4 * rows prices one row too many and moves the
    /// depth decision of every default shared step (this is what a review caught).
    #[test]
    fn the_unset_model_is_the_pre_branch_flat_model() {
        let flat = super::spec::batch_step_cost_from(None);
        for seqs in 1..=3 {
            for drafts in 0..=6 {
                let old = 27.0
                    + 4.0 * (seqs - 1 + drafts) as f64
                    + super::spec::SEQ_MS * (seqs - 1) as f64;
                let got = super::multi_step_ms(seqs, drafts, flat);
                assert!(
                    (got - old).abs() < 1e-9,
                    "{seqs} sequences, {drafts} drafts: {got} against {old}"
                );
            }
        }
        // At one sequence the flat model is the depth policy's own step cost, by depth.
        for depth in 0..=8 {
            assert_eq!(
                super::spec::batch_step_ms(flat, 1 + depth),
                super::spec::STEP_COST.ms(depth),
                "depth {depth}"
            );
        }
    }

    #[test]
    fn a_steep_wide_band_stops_the_share_at_the_bend() {
        // Sixteen rows are cheap and everything past them dear: the share stops at 16.
        let steep = (5.0, 1.0, 400.0, 1.0, 0.0);
        let seqs = 8;
        let chains = vec![vec![0.95; 5]; seqs];
        let kept: usize = share_rows(&chains, 40, 0.0, steep).iter().sum();
        // The model's row count is the step's rows (every anchor plus the drafts), so the widest
        // step the narrow band holds verifies BAND_ROWS - seqs drafts; one more crosses the
        // 16-row bend the step would then be priced in.
        assert_eq!(kept, super::spec::BAND_ROWS - seqs, "the bend, then stop");
        // A step whose rows cost a millisecond at every width takes the whole budget: the bend
        // alone must never trim a draft.
        let cheap = (5.0, 1.0, 5.0, 1.0, 0.0);
        assert_eq!(
            share_rows(&chains, 40, 0.0, cheap).iter().sum::<usize>(),
            40
        );
        let flat = super::spec::batch_step_cost_from(None);
        // A malformed value falls back to the flat model here; the profile refuses one at boot, so
        // this is the function's own contract, not what a serving process sees.
        assert_eq!(super::spec::batch_step_cost_from(Some("1,2,3")), flat);
        assert_eq!(super::spec::batch_step_cost_from(Some("1,2,3,4,-1")), flat);
        assert_eq!(
            super::spec::batch_step_cost_from(Some("1,2,3,4")),
            (1.0, 2.0, 3.0, 4.0, super::spec::SEQ_MS)
        );
        // A fifth number is the model's per-sequence term; the rows bands do not move.
        let band = super::spec::batch_step_cost_from(Some("25.6,2.67,36.3,2.06,1.5"));
        assert_eq!(band, (25.6, 2.67, 36.3, 2.06, 1.5));
        assert_eq!(super::spec::batch_step_ms(band, 8), 25.6 + 2.67 * 8.0);
        assert_eq!(super::spec::batch_step_ms(band, 32), 36.3 + 2.06 * 32.0);
        // That term reaches the shared step's wall through the same model.
        assert!(
            super::multi_step_ms(8, 8, band) < super::multi_step_ms(8, 8, flat),
            "the measured term is cheaper than the one the flat model carries"
        );
        assert_eq!(super::spec::batch_step_ms(flat, 10), flat.0 + 10.0 * flat.1);
        assert_eq!(super::spec::batch_step_ms(flat, 40), flat.0 + 40.0 * flat.1);
    }

    #[test]
    fn suffix_extend_picks_longest_and_most_recent_match() {
        let history = [
            1, 10, 20, 30, 40, 99, 98, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 3, 5, 10,
        ];
        let (m1, extra) = super::suffix_extend_matched(&history, &[20, 30, 40], 4, 4);
        assert_eq!(m1, 5);
        assert_eq!(extra, vec![50, 60, 70, 80]);

        let hist2 = [1, 2, 3, 4, 100, 101, 9, 1, 2, 3, 4, 200, 201, 8, 1];
        let (m2, extra2) = super::suffix_extend_matched(&hist2, &[2, 3, 4], 2, 4);
        assert_eq!(m2, 4);
        assert_eq!(extra2, vec![200, 201]);

        let (m3, extra3) = super::suffix_extend_matched(&hist2, &[2, 3, 999], 2, 4);
        assert_eq!(m3, 0);
        assert!(extra3.is_empty());
    }

    #[test]
    fn graft_echo_branch_adds_branch_and_dedups_existing_alt() {
        let mut tree = super::super::draft::TokenTree::linear(10, &[20, 30, 40], &[0.9, 0.8, 0.7]);
        let added =
            super::graft_echo_branch(&mut tree.nodes, &[50, 60, 70], 15, |d, n| d <= 4 && n <= 15);
        assert_eq!(added, 3);
        assert_eq!(tree.nodes.len(), 7);
        assert_eq!(tree.nodes[4].parent, Some(0));
        assert_eq!(tree.nodes[4].depth, 1);
        assert_eq!(tree.nodes[4].token, 50);
        assert_eq!(tree.nodes[6].parent, Some(5));
        assert_eq!(tree.nodes[6].depth, 3);
        assert_eq!(tree.nodes[6].token, 70);

        // Grafting overlapping [50, 60, 80, 90] reuses nodes 4 & 5 and only appends 80, 90.
        let added2 = super::graft_echo_branch(&mut tree.nodes, &[50, 60, 80, 90], 15, |d, n| {
            d <= 4 && n <= 15
        });
        assert_eq!(added2, 2);
        assert_eq!(tree.nodes.len(), 9);
        assert_eq!(tree.nodes[7].parent, Some(5));
        assert_eq!(tree.nodes[7].depth, 3);
        assert_eq!(tree.nodes[7].token, 80);
        assert_eq!(tree.nodes[8].parent, Some(7));
        assert_eq!(tree.nodes[8].depth, 4);
        assert_eq!(tree.nodes[8].token, 90);

        // Respects max_nodes cap.
        let added3 = super::graft_echo_branch(&mut tree.nodes, &[99, 100, 101], 10, |_, _| true);
        assert_eq!(added3, 1);
        assert_eq!(tree.nodes.len(), 10);
    }
}
