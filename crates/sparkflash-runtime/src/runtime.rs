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

//! The runtime's strategies over one [`Walk`].
//!
//! [`Runtime`] owns what no arm should write again: history, resume and the prefix match; the
//! prompt-part state machine, sized by [`ChunkPolicy`]; checkpoint and rewind, driven by
//! [`StateLayout`]; lane reservations from [`LanePool`]; give-back; and the ledger. A model
//! supplies only the walk and the head. The tick engine schedules the lanes over it
//! ([`crate::TickEngine`]); its group is [`crate::TickGroup`].

use std::sync::{Arc, Mutex};

use sparkflash_model::backend::{BackendError, ModelSession, Sampling, Speculation, StepOutput};
use sparkflash_model::state::{STATE_PAGE_TOKENS, StateImage, StateShape, state_ids};
use sparkflash_model::vision::{ImageSpan, VisionImage};

use crate::chunk::ChunkPolicy;
use crate::layout::{LaneState, Limits, StateKind, StateLayout};
use crate::ledger::{Ledger, Mode, Strategy};
use crate::pool::{LaneMemory, LanePool};
use crate::resume::{Restore, Resume, checkpoint_after, extends, resume, rewind_plan};
use crate::share::share_rows;
use crate::walk::{
    Draft, Drafter, HeadRow, Pass, PassKind, PassMask, Residual, Segment, Segments, Vision, Walk,
};

/// What one part of a prompt left: the prompt is consumed, or it has parts left.
#[derive(Debug, Clone)]
pub enum Part {
    /// The prompt is consumed: this is its first step.
    Done(StepOutput),
    /// The prompt has parts left; [Runtime::next_part_slot] runs the next.
    More,
}

/// A prompt the runtime is feeding a chunk at a time.
#[derive(Debug)]
struct PromptState {
    tokens: Vec<u32>,
    next: usize,
    /// The prompt's images, in prompt order: the spans the history holds when the prompt ends.
    images: Vec<VisionImage>,
    /// The images after the reused prefix, which the arm encoded once for the whole prompt.
    fresh: Vec<VisionImage>,
    /// A position inside the prompt the sequence's state is handed out at as the prompt
    /// passes ([Runtime::mark_waypoint]).
    waypoint: Option<usize>,
}

/// One request's state: the arm's sequence, the runtime's history, and the prompt in flight.
pub struct RuntimeSlot<W: Walk> {
    seq: W::Seq,
    lane: LaneMemory,
    /// The tokens the sequence holds, as the runtime tracks them; the arm's own history is its
    /// own business.
    history: Vec<u32>,
    /// The end of the last prompt, when rewind is on.
    point: Option<usize>,
    /// How many of the last prompt's tokens the sequence already held.
    cached: usize,
    prompt: Option<PromptState>,
    sampling: Sampling,
    /// The images the reusable history holds: the last prompt's spans, as they were fed.
    held_images: Vec<ImageSpan>,
}

/// Whether every image the state holds is fed again at the same span, grid and content key.
fn images_hold(held: &[ImageSpan], images: &[VisionImage]) -> bool {
    held.iter()
        .all(|span| images.iter().any(|image| image.span == *span))
}

/// Whether every image that starts before `until` is one the state already holds; an image after
/// it is the prompt's fresh work.
fn images_within(images: &[VisionImage], until: usize, held: &[ImageSpan]) -> bool {
    images
        .iter()
        .all(|image| image.span.start >= until || held.contains(&image.span))
}

impl<W: Walk> RuntimeSlot<W> {
    /// The arm's sequence.
    #[must_use]
    pub fn seq(&self) -> &W::Seq {
        &self.seq
    }

    /// The arm's sequence, mutably.
    #[must_use]
    pub fn seq_mut(&mut self) -> &mut W::Seq {
        &mut self.seq
    }

    /// The lane reservation the sequence holds.
    #[must_use]
    pub fn lane(&self) -> LaneMemory {
        self.lane
    }

    /// The runtime's history for this sequence.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Whether a prompt is still running a part at a time.
    #[must_use]
    pub fn prompt_pending(&self) -> bool {
        self.prompt.is_some()
    }

    /// The end of the last prompt, when the slot keeps one to go back to.
    #[must_use]
    pub fn rewind_point(&self) -> Option<usize> {
        self.point
    }

    /// How many of the last prompt's tokens the sequence already held.
    #[must_use]
    pub fn cached(&self) -> usize {
        self.cached
    }

    /// The image spans the reusable history holds.
    #[must_use]
    pub fn held_image_spans(&self) -> &[ImageSpan] {
        &self.held_images
    }

    /// The images of the slot's rows, and of the rows a prompt in parts has still to run.
    fn image_spans(&self) -> impl Iterator<Item = ImageSpan> {
        let running = self.prompt.iter().flat_map(|prompt| &prompt.images);
        let running = running.map(|image| image.span);
        self.held_images.iter().copied().chain(running)
    }

    /// What a state store names the slot's first `at` positions by ([state_ids]).
    pub(crate) fn named(&self, at: usize) -> Arc<[u32]> {
        Arc::from(state_ids(&self.history[..at], self.image_spans()))
    }
}

/// Whether none of `spans` has positions on both sides of `at`. A prompt takes an image up
/// whole or forwards it whole ([Runtime::start_prompt_slot]), so a slot hands its state out,
/// and takes one back, only at such a position.
fn between_images(mut spans: impl Iterator<Item = ImageSpan>, at: usize) -> bool {
    spans.all(|span| at <= span.start || span.end() <= at)
}

/// Which shape a step takes over its members ([Runtime::step_mode_slots]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepMode {
    /// One row a member: a plain token pass.
    Plain,
    /// The arm's round path: held answers cost no row, and the opened chains are verified with
    /// or without the joint row share.
    Round {
        /// Whether the members' chains verify in one pass ([crate::share_rows]) or one at a time.
        joint: bool,
    },
}

/// Every strategy over one [`Walk`].
pub struct Runtime<W: Walk> {
    walk: W,
    layout: StateLayout,
    limits: Limits,
    chunk: ChunkPolicy,
    lanes: Mutex<LanePool>,
    rewind: bool,
    /// Whether drafting members verify their rounds in one walk
    /// ([`crate::JOINT_ROUNDS_ENV`]); off, each lane's round walks alone.
    joint: bool,
}

impl<W: Walk> Runtime<W> {
    /// A runtime over `walk`, with `free_bytes` free for chunk sizing (zero: not measured).
    ///
    /// A walk whose drafter is present is driven through its round path; the refusal the first
    /// drafting phase carried is gone, because [`Drafter`] now requires every method the round
    /// needs.
    ///
    /// # Errors
    /// A [`crate::REWIND_ENV`] or [`crate::JOINT_ROUNDS_ENV`] that is not a switch, or a
    /// drafting walk that does not declare the verify pass its round runs.
    pub fn new(walk: W, free_bytes: u64) -> Result<Self, BackendError> {
        let joint =
            crate::rounds::joint_rounds().map_err(|error| BackendError::new("runtime", error))?;
        if W::Drafter::PRESENT && !W::CAPABILITIES.passes.contains(PassMask::VERIFY) {
            return Err(BackendError::new(
                "runtime",
                format!(
                    "{} declares a drafter ({}) and does not declare the verify pass its round                      runs; a drafting walk's rows must be true before it serves",
                    std::any::type_name::<W>(),
                    std::any::type_name::<W::Drafter>()
                ),
            ));
        }
        let layout = walk.layout().clone();
        let limits = walk.limits();
        let chunk = ChunkPolicy::new(limits, free_bytes, layout.bytes_per_row());
        let lane_bytes = layout.bytes_at(limits.context);
        let rewind =
            crate::resume::rewind().map_err(|error| BackendError::new("runtime", error))?;
        Ok(Self {
            walk,
            layout,
            limits,
            chunk,
            lanes: Mutex::new(LanePool::new(lane_bytes)),
            rewind,
            joint,
        })
    }

    /// Whether drafting members verify their rounds in one walk.
    #[must_use]
    pub const fn joint_rounds(&self) -> bool {
        self.joint
    }

    /// The same runtime with joint rounds set to `joint`.
    ///
    /// This is the switch [`crate::JOINT_ROUNDS_ENV`] writes, exposed by value so a check can
    /// run both policies without changing the process environment.
    #[must_use]
    pub fn with_joint_rounds(mut self, joint: bool) -> Self {
        self.joint = joint;
        self
    }

    /// The arm.
    #[must_use]
    pub fn walk(&self) -> &W {
        &self.walk
    }

    /// The layout the arm declared.
    #[must_use]
    pub fn layout(&self) -> &StateLayout {
        &self.layout
    }

    /// The runtime's chunk policy.
    #[must_use]
    pub fn chunk_policy(&self) -> ChunkPolicy {
        self.chunk
    }

    /// The limits the arm declared.
    #[must_use]
    pub fn limits(&self) -> Limits {
        self.limits
    }

    fn lanes(&self) -> Result<std::sync::MutexGuard<'_, LanePool>, BackendError> {
        self.lanes
            .lock()
            .map_err(|_| BackendError::new("runtime", "the lane pool is poisoned"))
    }

    fn release_lane(&self, lane: LaneMemory) {
        if let Ok(mut lanes) = self.lanes.lock() {
            lanes.release(lane);
        }
    }

    /// Runs the next chunk of `slot`'s prompt, then its head when the prompt ends.
    fn run_part(&self, slot: &mut RuntimeSlot<W>) -> Result<Part, BackendError> {
        self.run_part_rows(slot, self.chunk.rows())
    }

    /// Runs the next `rows` rows of `slot`'s prompt, then its head when the prompt ends.
    ///
    /// The tick engine decides a chunk's size itself ([crate::tick::bulk_rows],
    /// [crate::tick::tick_rows]) and calls this with that number, so the runtime keeps the
    /// execution and the engine keeps the decision. [Self::run_part] is this with the
    /// [ChunkPolicy]'s size.
    ///
    /// # Errors
    /// A backend failure, or a slot with no prompt in parts.
    pub fn run_part_rows(
        &self,
        slot: &mut RuntimeSlot<W>,
        rows: usize,
    ) -> Result<Part, BackendError> {
        self.run_part_rows_hooked(slot, rows, None)
    }

    /// [Self::run_part_rows] with `hook` between the last layer and the head
    /// ([crate::walk::WalkHook]). The tick engine computes the next tick's decode plan there,
    /// under the walk, which is where DeepSeek's tick-ahead decision lives.
    ///
    /// # Errors
    /// A backend failure, a slot with no prompt in parts, or the hook's own failure.
    pub fn run_part_rows_hooked(
        &self,
        slot: &mut RuntimeSlot<W>,
        rows: usize,
        hook: Option<&mut dyn crate::walk::WalkHook>,
    ) -> Result<Part, BackendError> {
        let prompt = slot
            .prompt
            .take()
            .ok_or_else(|| BackendError::new("runtime", "the sequence has no prompt in parts"))?;
        let end = (prompt.next + rows).min(prompt.tokens.len());
        // A part that would run past the waypoint gives it up: the state there is one no
        // part ended on.
        let waypoint = prompt
            .waypoint
            .filter(|at| prompt.next >= *at || end <= *at);
        let rows = &prompt.tokens[prompt.next..end];
        if !W::CAPABILITIES.accepts(PassKind::Bulk { rows: rows.len() }) {
            return Err(BackendError::new(
                "runtime",
                format!(
                    "{} does not accept a bulk prompt pass of {} rows",
                    std::any::type_name::<W>(),
                    rows.len()
                ),
            ));
        }
        let mut hidden = {
            let mut segments = [Segment::with_images(&mut slot.seq, rows, &prompt.fresh)];
            let mut pass = Pass::bulk(rows.len()).with_prompt_end(prompt.tokens.len() - end);
            if let Some(ahead) = waypoint.and_then(|at| at.checked_sub(end)) {
                pass = pass.with_waypoint(ahead);
            }
            if let Some(hook) = hook {
                pass = pass.with_hook(hook);
            }
            self.walk.walk(&mut segments, pass)?
        };
        slot.history.extend_from_slice(rows);
        if end < prompt.tokens.len() {
            if waypoint == Some(end) {
                self.keep_waypoint(slot, end);
            }
            slot.prompt = Some(PromptState {
                tokens: prompt.tokens,
                next: end,
                images: prompt.images,
                fresh: prompt.fresh,
                waypoint,
            });
            return Ok(Part::More);
        }
        let row = hidden.rows().checked_sub(1).ok_or_else(|| {
            BackendError::new("runtime", "a prompt walk left no residual row to head")
        })?;
        let mut head_rows = [HeadRow::prompt(&mut slot.seq, row, &prompt.tokens)];
        let mut steps = self.walk.head(&mut hidden, &mut head_rows)?;
        let step = steps
            .pop()
            .ok_or_else(|| BackendError::new("runtime", "the head answered no step"))?;
        self.settle_prompt(slot, &prompt)?;
        Ok(Part::Done(step))
    }

    /// Asks for `slot`'s state to be one that can be handed out at position `at` of the
    /// prompt it has in parts: the part that ends there keeps the rewind point there
    /// ([Self::waypoint]), and the prompt goes on. The caller runs a part that ends at `at`
    /// ([Self::run_part_rows]); one that runs past it gives the waypoint up.
    ///
    /// False when the slot hands no state out there: no rewind or no state at all, no prompt
    /// in parts, a position the prompt is already at or past or does not reach, or one inside
    /// an image.
    pub fn mark_waypoint(&self, slot: &mut RuntimeSlot<W>, at: usize) -> bool {
        let hands_out = self.state_shape(slot).is_some() && between_images(slot.image_spans(), at);
        match slot.prompt.as_mut() {
            Some(prompt) if hands_out && prompt.next < at && at < prompt.tokens.len() => {
                prompt.waypoint = Some(at);
                true
            }
            _ => false,
        }
    }

    /// The position `slot` stands at with its rewind point kept there for a state to be
    /// handed out, its prompt still in parts ([Self::mark_waypoint]): the rows below it and
    /// the recurrent state the arm kept ([Self::export_point_slot]) are that position's whole
    /// state, until the next part runs.
    #[must_use]
    pub fn waypoint(&self, slot: &RuntimeSlot<W>) -> Option<usize> {
        slot.prompt
            .as_ref()
            .and_then(|prompt| prompt.waypoint)
            .filter(|at| *at == slot.history.len() && slot.point == Some(*at))
    }

    /// Keeps the rewind point at `at`, where a part of the slot's prompt has just ended. A
    /// checkpoint the arm refuses costs the waypoint and nothing else: the arm then holds no
    /// point, and the prompt's end takes its own.
    fn keep_waypoint(&self, slot: &mut RuntimeSlot<W>, at: usize) {
        let kept = match checkpoint_after(&self.layout, at) {
            Some(at) => slot.seq.checkpoint(at),
            None => Ok(()),
        };
        slot.point = match kept {
            Ok(()) => Some(at),
            Err(error) => {
                eprintln!("sparkflash state: no rewind point at position {at}: {error}");
                None
            }
        };
    }

    /// What a slot keeps once its prompt has ended and its first token is headed: the rewind
    /// point, the images it holds and no staged vision rows.
    fn settle_prompt(
        &self,
        slot: &mut RuntimeSlot<W>,
        prompt: &PromptState,
    ) -> Result<(), BackendError> {
        if self.rewind {
            let end = prompt.tokens.len();
            let point = self.walk.rewind_point(end).min(end);
            if checkpoint_after(&self.layout, end).is_some() {
                if point != end {
                    return Err(BackendError::new(
                        "runtime",
                        format!(
                            "{} puts its rewind point at {point} of a {end}-id prompt, and its \
                             recurrent state is checkpointed only at the prompt's end",
                            std::any::type_name::<W>()
                        ),
                    ));
                }
                slot.seq.checkpoint(end)?;
            }
            slot.point = Some(point);
        } else {
            slot.point = None;
        }
        slot.held_images = prompt.images.iter().map(|image| image.span).collect();
        if W::Vision::PRESENT {
            W::Vision::clear(&self.walk, &mut slot.seq);
        }
        Ok(())
    }

    /// Ends the prompts of `slots` in one paired pass ([Pass::paired]): each slot's whole rest
    /// is one chunk, one segment a prompt, and each prompt's last row is headed. The steps come
    /// back in the slots' order.
    ///
    /// This is the execution of [crate::tick::together]'s decision. A prompt with fresh images
    /// does not pair (its tower rows are a single chunk's), and the arm must have declared the
    /// pass and as many chunks ([Limits::chunks]).
    ///
    /// # Errors
    /// A backend failure, a slot with no prompt in parts or with fresh images, an arm that does
    /// not take this many chunks, or the hook's own failure. The pass fails whole: no slot keeps
    /// a prompt in parts after it.
    pub fn run_parts_paired(
        &self,
        slots: &mut [&mut RuntimeSlot<W>],
        hook: Option<&mut dyn crate::walk::WalkHook>,
    ) -> Result<Vec<StepOutput>, BackendError> {
        if !W::CAPABILITIES.passes.contains(crate::PassMask::PAIRED)
            || slots.len() > self.limits.chunks
        {
            return Err(BackendError::new(
                "runtime",
                format!(
                    "{} does not take {} prompts' chunks in one pass (its paired pass holds {})",
                    std::any::type_name::<W>(),
                    slots.len(),
                    if W::CAPABILITIES.passes.contains(crate::PassMask::PAIRED) {
                        self.limits.chunks
                    } else {
                        0
                    }
                ),
            ));
        }
        let mut prompts = Vec::with_capacity(slots.len());
        for slot in slots.iter_mut() {
            let prompt = slot.prompt.take().ok_or_else(|| {
                BackendError::new("runtime", "the sequence has no prompt in parts")
            })?;
            if !prompt.fresh.is_empty() {
                return Err(BackendError::new(
                    "runtime",
                    "a prompt with images does not share a paired pass",
                ));
            }
            prompts.push(prompt);
        }
        let mut hidden = {
            let mut segments: Vec<Segment<'_, W::Seq>> = slots
                .iter_mut()
                .zip(&prompts)
                .map(|(slot, prompt)| Segment::new(&mut slot.seq, &prompt.tokens[prompt.next..]))
                .collect();
            let mut pass = Pass::paired(segments.len()).with_prompt_end(0);
            if let Some(hook) = hook {
                pass = pass.with_hook(hook);
            }
            self.walk.walk(&mut segments, pass)?
        };
        let rows: usize = prompts
            .iter()
            .map(|prompt| prompt.tokens.len() - prompt.next)
            .sum();
        if hidden.rows() != rows {
            return Err(BackendError::new(
                "runtime",
                format!(
                    "a paired walk of {rows} rows left {} residual rows",
                    hidden.rows()
                ),
            ));
        }
        let mut last = 0;
        let mut head_rows = Vec::with_capacity(slots.len());
        for (slot, prompt) in slots.iter_mut().zip(&prompts) {
            let rest = &prompt.tokens[prompt.next..];
            slot.history.extend_from_slice(rest);
            last += rest.len();
            head_rows.push(HeadRow::prompt(&mut slot.seq, last - 1, &prompt.tokens));
        }
        let steps = self.walk.head(&mut hidden, &mut head_rows)?;
        drop(head_rows);
        if steps.len() != slots.len() {
            return Err(BackendError::new(
                "runtime",
                format!(
                    "the head answered {} steps for {} prompts",
                    steps.len(),
                    slots.len()
                ),
            ));
        }
        for (slot, prompt) in slots.iter_mut().zip(&prompts) {
            self.settle_prompt(slot, prompt)?;
        }
        Ok(steps)
    }

    /// One real verify over the anchor and drafts of several members.
    ///
    /// One [`Pass::Verify`] walks every member's anchor and drafts, under the caller's output
    /// constraint. The members' rows are then headed in order: at each row the head answers the
    /// token the model chose, the runtime compares it with the draft after it, and the member's
    /// run stops at the first mismatch. Only the rows up to that stop (and within
    /// `constraint.max_rows`) reach the history, so a rejected draft is not appended. The
    /// answer is the anchor's step, one a member.
    ///
    /// A head past the first mismatch is never asked for: the check that a rejected draft costs
    /// no heading of the rows it invalidates is that the head's call count equals the kept rows.
    ///
    /// # Errors
    /// A backend failure, or a pass the walk does not accept.
    pub fn verify(
        &self,
        members: &mut [(RuntimeSlot<W>, u32, &[u32])],
        constraint: crate::OutputConstraint<'_>,
    ) -> Result<Vec<StepOutput>, BackendError> {
        let rows: usize = members.iter().map(|(_, _, drafts)| 1 + drafts.len()).sum();
        if !W::CAPABILITIES.accepts(PassKind::Verify { rows }) {
            return Err(BackendError::new(
                "runtime",
                format!(
                    "{} does not accept a verify pass of {rows} rows",
                    std::any::type_name::<W>()
                ),
            ));
        }
        if members.len() > 1 && W::CAPABILITIES.segments == Segments::One {
            return Err(BackendError::new(
                "runtime",
                format!(
                    "{} accepts one segment a pass, and this verify has {} members",
                    std::any::type_name::<W>(),
                    members.len()
                ),
            ));
        }
        let tokens: Vec<Vec<u32>> = members
            .iter()
            .map(|(_, anchor, drafts)| {
                let mut rows = Vec::with_capacity(1 + drafts.len());
                rows.push(*anchor);
                rows.extend_from_slice(drafts);
                rows
            })
            .collect();
        let mut hidden = {
            let mut segments: Vec<Segment<'_, W::Seq>> = members
                .iter_mut()
                .zip(tokens.iter())
                .map(|((slot, _, _), rows)| Segment::new(&mut slot.seq, rows))
                .collect();
            let rows = tokens.iter().map(Vec::len).sum();
            self.walk
                .walk(&mut segments, Pass::verify(rows, constraint))?
        };
        let mut offsets = Vec::with_capacity(tokens.len());
        let mut offset = 0;
        for rows in &tokens {
            offsets.push(offset);
            offset += rows.len();
        }
        let mut steps = Vec::with_capacity(members.len());
        for (index, ((slot, _, _), rows)) in members.iter_mut().zip(tokens.iter()).enumerate() {
            let base = offsets[index];
            let cap = constraint.max_rows.max(1).min(rows.len());
            let mut kept = 0;
            let mut anchor = None;
            for row in 0..rows.len() {
                if row >= cap {
                    break;
                }
                let mut head_rows = [HeadRow::verify(&mut slot.seq, base + row, rows, row)];
                let mut answered = self.walk.head(&mut hidden, &mut head_rows)?;
                let step = answered
                    .pop()
                    .ok_or_else(|| BackendError::new("runtime", "a verify row answered nothing"))?;
                if row == 0 {
                    anchor = Some(step.clone());
                }
                kept = row + 1;
                let matched = row + 1 == rows.len() || step.next_token == Some(rows[row + 1]);
                if !matched {
                    break;
                }
            }
            if kept == 0 {
                return Err(BackendError::new(
                    "runtime",
                    "a verify segment holds no rows",
                ));
            }
            slot.history.extend_from_slice(&rows[..kept]);
            steps.push(
                anchor.ok_or_else(|| {
                    BackendError::new("runtime", "a verify answered no anchor row")
                })?,
            );
        }
        Ok(steps)
    }

    /// One step with the arm's drafter: held answers are handed back with no device work; the
    /// opened chains are verified in one pass (a joint round) or one lane at a time (a lone
    /// member, or [`crate::JOINT_ROUNDS_ENV`] off), and settled. The second half of the answer is
    /// the rows the round walked, for the tick engine's trace.
    fn draft_step(
        &self,
        members: &mut [(RuntimeSlot<W>, u32)],
        joint_round: bool,
    ) -> Result<(Vec<StepOutput>, usize), BackendError> {
        struct Chain {
            confidence: Vec<f64>,
            drafts: Vec<u32>,
        }

        let drafter = self.walk.drafter();
        let mut answers: Vec<Option<StepOutput>> = (0..members.len()).map(|_| None).collect();
        let mut chains: Vec<Option<Chain>> = (0..members.len()).map(|_| None).collect();
        for (index, (slot, token)) in members.iter_mut().enumerate() {
            match drafter.open_round(&mut slot.seq, *token)? {
                Draft::Held(step) => answers[index] = Some(step),
                Draft::Chain { confidence, drafts } => {
                    chains[index] = Some(Chain { confidence, drafts });
                }
            }
        }
        let opened: Vec<usize> = chains
            .iter()
            .enumerate()
            .filter_map(|(index, chain)| chain.as_ref().map(|_| index))
            .collect();
        // A lone member keeps the drafter's own depth: there is no other chain to share with,
        // and trimming it through the row share would hand back a shorter run than the request
        // drafted for.
        let joint = joint_round && opened.len() > 1;
        let groups: Vec<Vec<usize>> = if joint {
            vec![opened]
        } else {
            opened.iter().map(|index| vec![*index]).collect()
        };
        // The rows the round actually walked: held answers cost none, and each opened chain's
        // anchor plus its share of the depth is one row. The tick engine's trace records this.
        let mut walked = 0usize;
        for group in groups {
            let depths: Vec<usize> = if joint {
                let probabilities: Vec<Vec<f64>> = group
                    .iter()
                    .map(|&index| {
                        chains[index]
                            .as_ref()
                            .map(|chain| chain.confidence.clone())
                            .unwrap_or_default()
                    })
                    .collect();
                share_rows(
                    &probabilities,
                    drafter.budget(group.len()),
                    drafter.floor(),
                    drafter.wall(),
                )
            } else {
                group
                    .iter()
                    .map(|&index| chains[index].as_ref().map_or(0, |chain| chain.drafts.len()))
                    .collect()
            };
            walked += depths.iter().map(|depth| depth + 1).sum::<usize>();
            let rows: Vec<Vec<u32>> = group
                .iter()
                .zip(&depths)
                .map(|(&index, &depth)| {
                    let chain = chains[index].as_ref().expect("the member opened a chain");
                    let mut rows = Vec::with_capacity(depth + 1);
                    rows.push(members[index].1);
                    rows.extend_from_slice(&chain.drafts[..depth]);
                    rows
                })
                .collect();
            let results = {
                let mut segments: Vec<Segment<'_, W::Seq>> = Vec::with_capacity(group.len());
                let mut next = 0;
                for (index, (slot, _)) in members.iter_mut().enumerate() {
                    if group.contains(&index) {
                        segments.push(Segment::new(&mut slot.seq, &rows[next]));
                        next += 1;
                    }
                }
                drafter.verify(&self.walk, &mut segments, &depths)?
            };
            if results.len() != group.len() {
                return Err(BackendError::new(
                    "runtime",
                    format!(
                        "a verify of {} member(s) answered {} row(s)",
                        group.len(),
                        results.len()
                    ),
                ));
            }
            for ((&index, rows), result) in group.iter().zip(rows.iter()).zip(results) {
                let step = drafter.settle(&mut members[index].0.seq, rows, result)?;
                answers[index] = Some(step);
            }
        }
        let mut steps = Vec::with_capacity(members.len());
        for (index, (slot, token)) in members.iter_mut().enumerate() {
            slot.history.push(*token);
            steps.push(answers[index].take().ok_or_else(|| {
                BackendError::new("runtime", "a round left a member without a step")
            })?);
        }
        Ok((steps, walked))
    }

    /// A fresh slot, with no `Send` bound: the engine opens its lanes through it, and so
    /// does a check's CPU walk.
    ///
    /// # Errors
    /// An exhausted lane pool, or a sequence the arm cannot open.
    pub fn open_slot(&self) -> Result<RuntimeSlot<W>, BackendError> {
        let lane = self.lanes()?.acquire();
        let seq = self.walk.open()?;
        Ok(RuntimeSlot {
            seq,
            lane,
            history: Vec::new(),
            point: None,
            cached: 0,
            prompt: None,
            sampling: Sampling::default(),
            held_images: Vec::new(),
        })
    }

    /// A prompt through the runtime, with no `Send` bound: the engine's own prompt entry
    /// delegates here, and so does a checks' CPU walk.
    ///
    /// # Errors
    /// A backend failure, an empty prompt, or an image the arm does not take.
    pub fn prefill_slot(
        &self,
        slot: &mut RuntimeSlot<W>,
        tokens: &[u32],
    ) -> Result<StepOutput, BackendError> {
        let mut part = self.begin_prompt_slot(slot, tokens, &[])?;
        loop {
            match part {
                Part::Done(step) => return Ok(step),
                Part::More => part = self.next_part_slot(slot)?,
            }
        }
    }

    /// The first part of a prompt ([Self::start_prompt_slot] plus one chunk, without the join
    /// bounds).
    ///
    /// # Errors
    /// An empty prompt, an image the arm does not take, or a backend failure.
    pub fn begin_prompt_slot(
        &self,
        slot: &mut RuntimeSlot<W>,
        tokens: &[u32],
        images: &[VisionImage],
    ) -> Result<Part, BackendError> {
        self.start_prompt_slot(slot, tokens, images)?;
        self.run_part(slot)
    }

    /// How `tokens` takes up what `slot` holds, when it can: the answer
    /// [Self::start_prompt_slot] acts on, with nothing moved.
    fn resume_of(
        &self,
        slot: &RuntimeSlot<W>,
        tokens: &[u32],
        images: &[VisionImage],
    ) -> Option<Resume> {
        // The history may lag the arm's position: a walk that verified drafts keeps their rows
        // in the sequence while the caller has only been given the anchor's token. A prompt may
        // extend the history only when the state ends exactly where the history does; otherwise
        // the rewind point is the resume, as an arm that owns the rule asks for.
        let current = slot.prompt.is_none() && slot.seq.position() == slot.history.len();
        // A sliding cache loses the rows a rewind reads once a long reply has written past the
        // prompt's end: the arm states how far it can still go back.
        let point = slot.point.filter(|point| {
            *point <= slot.history.len() && slot.history.len() - *point <= self.walk.rewind_slack()
        });
        let answer = resume(&slot.history, current, point, tokens);
        // A history is ids, and an image's placeholders are the same ids whatever the image, so
        // a resume is only one the state can honour with the images it already holds: every held
        // span must be fed again with the same grid and content key, and every image inside the
        // reused prefix must be one the state already holds. Otherwise the sequence starts over,
        // exactly as the arm's own prompt path did.
        match answer {
            Some(Resume::Extend(held))
                if images_hold(&slot.held_images, images)
                    && images_within(images, held, &slot.held_images) =>
            {
                Some(Resume::Extend(held))
            }
            Some(Resume::Rewind(point))
                if images_hold(&slot.held_images, images)
                    && images_within(images, point, &slot.held_images) =>
            {
                Some(Resume::Rewind(point))
            }
            Some(_) => None,
            None => None,
        }
    }

    /// The position a prompt of `tokens` would resume `slot` from ([Self::start_prompt_slot]),
    /// with nothing moved: what the slot already holds of it.
    #[must_use]
    pub fn held_of(&self, slot: &RuntimeSlot<W>, tokens: &[u32], images: &[VisionImage]) -> usize {
        match self.resume_of(slot, tokens, images) {
            Some(Resume::Extend(held) | Resume::Rewind(held)) => held,
            None => 0,
        }
    }

    /// The position `slot`'s state can be handed out at ([sparkflash_model::state]): its
    /// rewind point, while the sequence can still reach it and it is not inside an image. The
    /// rows below it and the recurrent state the arm kept there are that position's whole
    /// state.
    #[must_use]
    pub fn state_point(&self, slot: &RuntimeSlot<W>) -> Option<usize> {
        let point = slot.point.filter(|point| {
            *point <= slot.history.len() && slot.history.len() - *point <= self.walk.rewind_slack()
        })?;
        (self.rewind && slot.prompt.is_none() && between_images(slot.image_spans(), point))
            .then_some(point)
    }

    /// What one position of `slot`'s state takes outside it, when its arm hands states out.
    #[must_use]
    pub fn state_shape(&self, slot: &RuntimeSlot<W>) -> Option<StateShape> {
        self.rewind.then(|| slot.seq.state_shape()).flatten()
    }

    /// Positions `[first, first + count)` of `slot`'s rows ([LaneState::export_rows]).
    ///
    /// # Errors
    /// As [LaneState::export_rows].
    pub fn export_rows_slot(
        &self,
        slot: &mut RuntimeSlot<W>,
        first: usize,
        count: usize,
        out: &mut [u8],
    ) -> Result<(), BackendError> {
        slot.seq.export_rows(first, count, out)
    }

    /// The recurrent state `slot` keeps for its rewind point `at`
    /// ([LaneState::export_point]).
    ///
    /// # Errors
    /// As [LaneState::export_point].
    pub fn export_point_slot(
        &self,
        slot: &mut RuntimeSlot<W>,
        at: usize,
    ) -> Result<Vec<u8>, BackendError> {
        slot.seq.export_point(at)
    }

    /// Replaces what `slot` holds with `state`, the state of `tokens`: afterwards the slot is
    /// the one that forwarded `tokens` as a prompt and kept its rewind point at their end, so
    /// a prompt that goes on from them starts there ([Self::start_prompt_slot]). `images` are
    /// that prompt's, and the slot then holds the ones below the state's end.
    ///
    /// # Errors
    /// A state that is not `tokens`' or not this arm's shape, one that ends inside an image, or
    /// the arm's own failure. The slot then holds nothing a prompt may take up: the caller
    /// gives it up ([Self::release_slot]).
    pub fn import_slot(
        &self,
        slot: &mut RuntimeSlot<W>,
        tokens: &[u32],
        images: &[VisionImage],
        state: &StateImage,
    ) -> Result<(), BackendError> {
        let refuse = |why: String| BackendError::new("state", why);
        let shape = self
            .state_shape(slot)
            .ok_or_else(|| refuse("this arm takes no sequence state back".to_owned()))?;
        let at = state.position;
        let whole = at / STATE_PAGE_TOKENS;
        let rest = at - whole * STATE_PAGE_TOKENS;
        if tokens.len() != at
            || at == 0
            || state.pages.len() != whole * shape.page_bytes()
            || state.partial.len() != rest * shape.row_bytes
        {
            return Err(refuse(format!(
                "a state of {at} positions ({} page bytes, {} more) was handed for {} ids of {} \
                 bytes a position",
                state.pages.len(),
                state.partial.len(),
                tokens.len(),
                shape.row_bytes
            )));
        }
        let spans = images.iter().map(|image| image.span);
        if !between_images(spans.clone(), at) {
            return Err(refuse(format!(
                "a state of {at} positions ends inside an image of the prompt"
            )));
        }
        slot.seq.rewind(0)?;
        slot.history.clear();
        slot.point = None;
        slot.prompt = None;
        slot.cached = 0;
        slot.held_images.clear();
        if W::Vision::PRESENT {
            W::Vision::clear(&self.walk, &mut slot.seq);
        }
        for (page, rows) in state.pages.chunks_exact(shape.page_bytes()).enumerate() {
            slot.seq
                .import_rows(page * STATE_PAGE_TOKENS, STATE_PAGE_TOKENS, rows)?;
        }
        if rest > 0 {
            slot.seq
                .import_rows(whole * STATE_PAGE_TOKENS, rest, &state.partial)?;
        }
        slot.seq.import_point(tokens, &state.point)?;
        if slot.seq.position() != at {
            return Err(refuse(format!(
                "the arm took a state of {at} positions and stands at {}",
                slot.seq.position()
            )));
        }
        slot.history.extend_from_slice(tokens);
        slot.held_images
            .extend(spans.filter(|span| span.start < at));
        slot.point = Some(at);
        Ok(())
    }

    /// Starts a prompt on `slot` without running any of its rows: the resume or rewind, the
    /// history and image bookkeeping, and the prompt in parts. Returns the position the prompt
    /// resumes from, which the tick engine records as its placement.
    ///
    /// The tick engine calls this when it places a sequence on a lane and runs its chunks later,
    /// in [crate::tick::prefill_order]; [Self::begin_prompt_slot] is this plus the first chunk.
    ///
    /// # Errors
    /// An empty prompt, an image the arm does not take, or a backend failure.
    pub fn start_prompt_slot(
        &self,
        slot: &mut RuntimeSlot<W>,
        tokens: &[u32],
        images: &[VisionImage],
    ) -> Result<usize, BackendError> {
        if tokens.is_empty() {
            return Err(BackendError::new("runtime", "the prompt has no tokens"));
        }
        if !images.is_empty() && !W::Vision::PRESENT {
            return Err(BackendError::new("vision", "this arm has no vision path"));
        }
        let answer = self.resume_of(slot, tokens, images);
        let start = match answer {
            Some(Resume::Extend(held)) => held,
            Some(Resume::Rewind(point)) => {
                if !matches!(rewind_plan(&self.layout, point).restore, Restore::Nothing) {
                    slot.seq.rewind(point)?;
                }
                point
            }
            None => 0,
        };
        // A prompt from the start clears the arm's state even when the history was already
        // empty, as the arm's own prefill did: the lane may hold a rewound prefix.
        if start == 0 && !matches!(answer, Some(Resume::Rewind(_))) {
            slot.seq.rewind(0)?;
        }
        slot.history.truncate(start);
        slot.cached = start;
        slot.held_images.retain(|span| span.end() <= start);
        if start == 0 {
            slot.point = None;
        }
        if W::Vision::PRESENT {
            // Drop the last prompt's encoded rows before this prompt's: the reuse branches above
            // are the only ones that keep an image, and they carry no fresh span.
            W::Vision::clear(&self.walk, &mut slot.seq);
        }
        let fresh: Vec<VisionImage> = images
            .iter()
            .filter(|image| image.span.start >= start)
            .cloned()
            .collect();
        if W::Vision::PRESENT {
            // The whole list, so the arm can check every span against the prompt; it encodes
            // only the images after the reused prefix.
            W::Vision::encode(&self.walk, &mut slot.seq, tokens, images)?;
        }
        slot.prompt = Some(PromptState {
            tokens: tokens.to_vec(),
            next: start,
            images: images.to_vec(),
            fresh,
            waypoint: None,
        });
        Ok(start)
    }

    /// The next part of a prompt (one chunk, without the join bounds).
    ///
    /// # Errors
    /// A backend failure, or no prompt in parts.
    pub fn next_part_slot(&self, slot: &mut RuntimeSlot<W>) -> Result<Part, BackendError> {
        self.run_part(slot)
    }

    /// One step over the members (without the join bounds): the round path
    /// when the drafter is present, a plain token row otherwise.
    ///
    /// # Errors
    /// A step before a prompt in parts finished, or a backend failure.
    pub fn step_slots(
        &self,
        members: &mut [(RuntimeSlot<W>, u32)],
    ) -> Result<Vec<StepOutput>, BackendError> {
        let mode = if W::Drafter::PRESENT && self.walk.drafter().drafts() {
            StepMode::Round { joint: self.joint }
        } else {
            StepMode::Plain
        };
        self.step_mode_slots(members, mode).map(|(steps, _)| steps)
    }

    /// One step over the members in `mode`, answering the steps and the rows they walked.
    ///
    /// The tick engine decides the step's shape ([crate::tick::decode_plan]) and calls this with
    /// it, so the plan is the engine's and the round's execution is the runtime's.
    ///
    /// # Errors
    /// A step before a prompt in parts finished, or a backend failure.
    pub fn step_mode_slots(
        &self,
        members: &mut [(RuntimeSlot<W>, u32)],
        mode: StepMode,
    ) -> Result<(Vec<StepOutput>, usize), BackendError> {
        if members.iter().any(|(slot, _)| slot.prompt.is_some()) {
            return Err(BackendError::new(
                "runtime",
                "a prompt in parts was stepped before it finished",
            ));
        }
        match mode {
            StepMode::Round { joint } if W::Drafter::PRESENT && self.walk.drafter().drafts() => {
                self.draft_step(members, joint)
            }
            _ => {
                // No round drafts: one plain token pass over every member, the old fused
                // `Rows::Lanes` step. Taking this branch for a rank whose drafter is compiled in
                // but configured off is what keeps a held decode from becoming one per lane.
                let rows = members.len();
                self.plain_step(members).map(|steps| (steps, rows))
            }
        }
    }

    fn plain_step(
        &self,
        members: &mut [(RuntimeSlot<W>, u32)],
    ) -> Result<Vec<StepOutput>, BackendError> {
        if !W::CAPABILITIES.accepts(PassKind::TokenRows) {
            return Err(BackendError::new(
                "runtime",
                format!(
                    "{} does not accept a token-row pass",
                    std::any::type_name::<W>()
                ),
            ));
        }
        if members.len() > 1 && W::CAPABILITIES.segments == Segments::One {
            // One segment a pass: run the members one at a time, in order.  Each member's token
            // row is the row it would see alone, and the head runs after its own pass.
            let mut steps = Vec::with_capacity(members.len());
            for member in members.iter_mut() {
                steps.extend(self.plain_step(std::slice::from_mut(member))?);
            }
            return Ok(steps);
        }
        let tokens: Vec<u32> = members.iter().map(|(_, token)| *token).collect();
        let mut hidden = {
            let mut segments: Vec<Segment<'_, W::Seq>> = members
                .iter_mut()
                .zip(tokens.iter())
                .map(|((slot, _), token)| Segment::new(&mut slot.seq, std::slice::from_ref(token)))
                .collect();
            self.walk.walk(&mut segments, Pass::token_rows())?
        };
        if hidden.rows() != members.len() {
            return Err(BackendError::new(
                "runtime",
                format!(
                    "a token pass of {} rows left {} hidden rows",
                    members.len(),
                    hidden.rows()
                ),
            ));
        }
        let mut head_rows: Vec<HeadRow<'_, W::Seq>> = members
            .iter_mut()
            .zip(tokens.iter())
            .enumerate()
            .map(|(row, ((slot, _), token))| HeadRow::token(&mut slot.seq, row, *token))
            .collect();
        let steps = self.walk.head(&mut hidden, &mut head_rows)?;
        for (slot, token) in members.iter_mut() {
            slot.history.push(*token);
        }
        Ok(steps)
    }

    /// Clears the slot in `place` for another request, keeping the request's sampler: its
    /// sequence is given up and a fresh one opened in its place.
    ///
    /// The old sequence goes before the new one is opened. An arm's sequence holds device
    /// buffers of its own, and an arm may keep a dropped sequence's buffers for the next one
    /// it opens (the Qwen arm keeps one set): opened first, the new sequence was allocated
    /// beside the old one, and the process held a sequence more than its lanes from its first
    /// release on. A place a failed opening left empty is filled.
    ///
    /// # Errors
    /// A sequence the arm cannot open. The place is then empty.
    pub fn release_slot(&self, place: &mut Option<RuntimeSlot<W>>) -> Result<(), BackendError> {
        let sampling = place.take().map(|old| {
            let (lane, sampling) = (old.lane, old.sampling);
            drop(old);
            self.release_lane(lane);
            sampling
        });
        let mut fresh = self.open_slot()?;
        if let Some(sampling) = sampling {
            fresh.sampling = sampling;
            self.walk.set_sampling(&mut fresh.seq, sampling);
        }
        *place = Some(fresh);
        Ok(())
    }

    /// Whether `slot` can take a prompt (or, for `None`, its next step) with the memory the arm
    /// has spare now.
    #[must_use]
    pub fn room_slot(&self, slot: &RuntimeSlot<W>, prompt: Option<&[u32]>) -> bool {
        // A prompt's final position is its own length: it either extends the history or rewinds
        // to the point and forwards the rest. A step adds its anchor and, for a drafting walk,
        // the widest chain it may verify, so the reservation is the verify's rows and not one.
        let step_rows = if W::Drafter::PRESENT && self.walk.drafter().drafts() {
            1 + self.walk.drafter().budget(1)
        } else {
            1
        };
        let positions = match prompt {
            Some(prompt) => prompt.len(),
            None => slot.history.len().saturating_add(step_rows),
        };
        if positions > self.limits.context {
            return false;
        }
        // The arm answers the physical question: its lane memory may be narrower than the
        // context, and a prompt that starts over uses the chunks a fresh lane needs.
        match prompt {
            Some(prompt) => {
                let point = slot
                    .point
                    .filter(|point| *point <= slot.history.len())
                    .map(|point| &slot.history[..point]);
                let continues = extends(&slot.history, prompt)
                    || point.is_some_and(|point| extends(point, prompt));
                slot.seq.room(prompt.len(), !continues)
            }
            None => slot.seq.room(positions, false),
        }
    }

    /// Rolls back `count` answers the caller never used.
    ///
    /// # Errors
    /// A count past the history, or an arm that cannot give the rows back.
    pub fn give_back_slot(
        &self,
        slot: &mut RuntimeSlot<W>,
        count: usize,
    ) -> Result<(), BackendError> {
        if count == 0 {
            return Ok(());
        }
        let to = slot.history.len().checked_sub(count).ok_or_else(|| {
            BackendError::new(
                "runtime",
                format!(
                    "the slot holds {} tokens and was asked to give {count} back",
                    slot.history.len()
                ),
            )
        })?;
        self.walk.drafter().give_back(&mut slot.seq, to)?;
        slot.history.truncate(to);
        slot.point = slot.point.filter(|point| *point <= to);
        slot.cached = slot.cached.min(to);
        slot.held_images.retain(|span| span.end() <= to);
        Ok(())
    }

    /// Whether `slot` already holds the answer to a step fed `token`.
    #[must_use]
    pub fn ready_slot(&self, slot: &RuntimeSlot<W>, token: u32) -> bool {
        self.walk.drafter().ready(&slot.seq, token)
    }

    /// A slot's speculative counters for the request it serves.
    #[must_use]
    pub fn speculation_slot(&self, slot: &RuntimeSlot<W>) -> Speculation {
        self.walk.drafter().speculation(&slot.seq)
    }
}

/// One [`Walk`]'s single sequence as a [`ModelSession`].
///
/// A backend that serves on the runtime but whose callers speak [ModelSession] - a batch runner,
/// a device test, the serial edge of a group - opens one of these. The sequence is a lane of
/// [Runtime]: the prompt in [ChunkPolicy] chunks, the history, resume, rewind and the round path
/// are the runtime's, so a session and an engine lane answer the same bits.
pub struct RuntimeSession<W: Walk> {
    runtime: Runtime<W>,
    /// The one slot, taken for [`Runtime::step_slots`], which hands its member by value.
    slot: Option<RuntimeSlot<W>>,
}

impl<W: Walk> RuntimeSession<W> {
    /// Opens `runtime`'s first sequence.
    ///
    /// # Errors
    /// An exhausted lane pool, or a sequence the arm cannot open.
    pub fn open(runtime: Runtime<W>) -> Result<Self, BackendError> {
        let slot = runtime.open_slot()?;
        Ok(Self {
            runtime,
            slot: Some(slot),
        })
    }

    /// The runtime the sequence is a lane of.
    #[must_use]
    pub fn runtime(&self) -> &Runtime<W> {
        &self.runtime
    }
}

impl<W> ModelSession for RuntimeSession<W>
where
    W: Walk + Send + Sync,
    W::Seq: Send,
{
    fn set_sampling(&mut self, sampling: Sampling) {
        let slot = self.slot.as_mut().expect("the session has its slot");
        self.runtime.set_sampling(slot, sampling);
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<StepOutput, BackendError> {
        let Self { runtime, slot } = self;
        let slot = slot
            .as_mut()
            .ok_or_else(|| BackendError::new("runtime", "the session's slot is not here"))?;
        runtime.prefill_slot(slot, tokens)
    }

    fn prefill_images(
        &mut self,
        tokens: &[u32],
        images: &[VisionImage],
    ) -> Result<StepOutput, BackendError> {
        let mut part = {
            let Self { runtime, slot } = self;
            let slot = slot
                .as_mut()
                .ok_or_else(|| BackendError::new("runtime", "the session's slot is not here"))?;
            runtime.begin_prompt_slot(slot, tokens, images)?
        };
        loop {
            match part {
                Part::Done(step) => return Ok(step),
                Part::More => {
                    let Self { runtime, slot } = self;
                    let slot = slot.as_mut().ok_or_else(|| {
                        BackendError::new("runtime", "the session's slot is not here")
                    })?;
                    part = runtime.next_part_slot(slot)?;
                }
            }
        }
    }

    fn decode(&mut self, token: u32) -> Result<StepOutput, BackendError> {
        let slot = self
            .slot
            .take()
            .ok_or_else(|| BackendError::new("runtime", "the session's slot is not here"))?;
        let mut members = [(slot, token)];
        let answer = self.runtime.step_slots(&mut members);
        let [pair] = members;
        self.slot = Some(pair.0);
        let mut steps = answer?;
        steps
            .pop()
            .ok_or_else(|| BackendError::new("runtime", "a step answered no row"))
    }

    fn speculation(&self) -> Speculation {
        let slot = self.slot.as_ref().expect("the session has its slot");
        self.runtime.speculation_slot(slot)
    }

    fn reusable_prefix(&self) -> Option<&[u32]> {
        let slot = self.slot.as_ref()?;
        Some(&slot.history)
    }

    fn rewind_prefix(&self) -> Option<&[u32]> {
        let slot = self.slot.as_ref()?;
        self.runtime.rewind_prefix(slot)
    }

    fn held_images(&self) -> &[ImageSpan] {
        self.slot.as_ref().map_or(&[], |slot| &slot.held_images)
    }

    fn cached_tokens(&self) -> usize {
        self.slot.as_ref().map_or(0, |slot| slot.cached)
    }
}

/// The ledger one [`Walk`] type states, derived from its types and its declared capabilities
/// with no device and no instance.
#[must_use]
pub fn ledger_for<W: Walk>() -> Ledger {
    let joint = crate::rounds::joint_rounds().unwrap_or(true);
    runtime_ledger::<W>(None, None, joint, None)
}

fn runtime_ledger<W: Walk>(
    chunk: Option<usize>,
    rewind: Option<bool>,
    joint: bool,
    drafter: Option<&str>,
) -> Ledger {
    let mut ledger = Ledger::new(std::any::type_name::<W>());
    let caps = W::CAPABILITIES;
    ledger.set(
        Strategy::PromptParts,
        if caps.passes.contains(crate::walk::PassMask::BULK) {
            Mode::native(match chunk {
                Some(rows) => format!("{rows}-row chunks from ChunkPolicy"),
                None => "chunks from ChunkPolicy".to_owned(),
            })
        } else {
            Mode::off("the walk does not take a bulk chunk")
        },
    );
    ledger.set(
        Strategy::Lanes,
        match caps.segments {
            crate::walk::Segments::Many => Mode::native("several segments a walk"),
            crate::walk::Segments::One => Mode::looped("one segment a walk"),
        },
    );
    // The three drafting rows follow from the drafter type and the round path the runtime now
    // drives, never from a hand-written value: a present drafter has every required method, so
    // its accepted runs reach the request; joint rounds follow the switch; an absent drafter
    // turns all three off with its reason.
    if W::Drafter::PRESENT {
        let name = drafter
            .map(str::to_owned)
            .unwrap_or_else(|| std::any::type_name::<W::Drafter>().to_owned());
        ledger.drafting(Some(name), joint, true, true);
    } else {
        ledger.drafting(None, joint, false, false);
    }
    ledger.set(
        Strategy::PrefixReuse,
        match caps.state {
            StateKind::None => Mode::off("the arm keeps no state"),
            StateKind::Positional => Mode::native("positional state, truncated to the prefix"),
            StateKind::Recurrent => Mode::native("recurrent state, restored from a checkpoint"),
            StateKind::Both => {
                Mode::native("positional state truncated and recurrent state checkpointed")
            }
        },
    );
    ledger.set(
        Strategy::Group,
        Mode::native("mirrored for any tensor-parallel group"),
    );
    // The four rows the arm's own kernels decide. The runtime cannot see inside a walk, so the
    // arm declares them on `WalkCapabilities`; a row left out is refused at boot.
    ledger.set(Strategy::TensorCorePrompt, caps.compute.prompt.into());
    ledger.set(Strategy::TensorCoreDecode, caps.compute.token.into());
    ledger.set(Strategy::StoredArithmetic, caps.compute.stored.into());
    // Rewind is declared by the arm and decided by the runtime's switch: when the switch is off
    // the ledger says so, and the same constant the walk declares cannot print native.
    ledger.set(
        Strategy::Rewind,
        match (rewind, caps.compute.rewind) {
            (Some(false), _) => {
                Mode::off(format!("{}=off keeps no rewind point", crate::REWIND_ENV))
            }
            (_, state) => state.into(),
        },
    );
    ledger
}

impl<W> Runtime<W>
where
    W: Walk + Send + Sync,
    W::Seq: Send,
{
    /// Whether `slot` holds a request: a prompt in parts, or a history.
    #[must_use]
    pub fn holds_request(&self, slot: &RuntimeSlot<W>) -> bool {
        !slot.history.is_empty() || slot.prompt.is_some()
    }

    /// Clears `slot` for another request, keeping the request's sampler
    /// ([Self::release_slot]).
    ///
    /// # Errors
    /// A sequence the arm cannot open. The place is then empty.
    pub fn renew(&self, place: &mut Option<RuntimeSlot<W>>) -> Result<(), BackendError> {
        self.release_slot(place)
    }

    /// Sets the sampler `slot` serves with, on the arm's sequence as well as the slot.
    pub fn set_sampling(&self, slot: &mut RuntimeSlot<W>, sampling: Sampling) {
        slot.sampling = sampling;
        self.walk.set_sampling(&mut slot.seq, sampling);
    }

    /// The prefix a later prompt may take up as the sequence stands: its last prompt's end,
    /// when the arm keeps a rewind point there and the sequence can still reach it.
    #[must_use]
    pub fn rewind_prefix<'s>(&self, slot: &'s RuntimeSlot<W>) -> Option<&'s [u32]> {
        slot.point
            .filter(|point| {
                *point <= slot.history.len()
                    && slot.history.len() - *point <= self.walk.rewind_slack()
            })
            .map(|point| &slot.history[..point])
    }

    /// The most members one step of this runtime's walk takes: a drafting walk's verify width,
    /// or a non-drafting walk's segment cap within its prompt chunk.
    #[must_use]
    pub fn max_batch(&self) -> usize {
        if W::Drafter::PRESENT && self.walk.drafter().drafts() {
            // A verify refuses more rows than the rank's verify batch: a drafting walk's member
            // cap is the arm's verify width, not its prompt chunk.
            self.limits.members.max(1)
        } else {
            self.walk.max_segments().clamp(1, self.limits.rows)
        }
    }

    /// The ledger this runtime runs: what its walk states, with the runtime's own chunk, rewind
    /// and round decisions filled in.
    #[must_use]
    pub fn ledger(&self) -> Ledger {
        let drafter = W::Drafter::PRESENT.then(|| self.walk.drafter().describe());
        runtime_ledger::<W>(
            Some(self.chunk.rows()),
            Some(self.rewind),
            self.joint,
            drafter.as_deref(),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use sparkflash_model::backend::BackendError;

    use std::collections::VecDeque;
    use std::sync::Arc;

    use sparkflash_model::verdict;
    use sparkflash_model::vision::{ImageGrid, ImageSpan, VisionImage};

    use super::*;
    use crate::chunk::CHUNK_SIZES;
    use crate::layout::{LaneState, Region, StateKind};
    use crate::share::{BandWall, StepWall};
    use crate::walk::{
        Absent, Draft, HeadInput, Hidden, NoVision, OutputConstraint, Pass, PassKind, PassMask,
        Segment, WalkCapabilities,
    };

    /// The CPU reference walk: a sequence is the tokens it has forwarded, a walk appends rows,
    /// and a head picks the last token of the row it is asked about. It has no device, so it can
    /// prove the runtime's scheduling independently of any arm.
    #[derive(Debug, Default, PartialEq, Eq)]
    struct ToySeq {
        rows: Vec<u32>,
        checkpoint: Option<Vec<u32>>,
    }

    impl LaneState for ToySeq {
        fn position(&self) -> usize {
            self.rows.len()
        }

        fn checkpoint(&mut self, at: usize) -> Result<(), BackendError> {
            if at != self.rows.len() {
                return Err(BackendError::new(
                    "toy",
                    "a checkpoint must be at the position",
                ));
            }
            self.checkpoint = Some(self.rows.clone());
            Ok(())
        }

        fn rewind(&mut self, to: usize) -> Result<(), BackendError> {
            if to > self.rows.len() {
                return Err(BackendError::new("toy", "rewind past the position"));
            }
            match (to, self.checkpoint.take()) {
                (0, _) => self.rows.clear(),
                (_, Some(rows)) if rows.len() >= to => self.rows = rows[..to].to_vec(),
                _ => self.rows.truncate(to),
            }
            Ok(())
        }

        fn room(&self, _positions: usize, _reset: bool) -> bool {
            true
        }
    }

    struct ToyWalk {
        layout: StateLayout,
        limits: Limits,
        /// The most segments one walk takes, when narrower than the pass width.
        segments: usize,
        walks: Mutex<Vec<(PassKind, Vec<usize>)>>,
        sampling: Mutex<Option<Sampling>>,
        /// Rows the walk keeps past the ones the caller was given tokens for, as a verify keeps
        /// its drafts' rows. Zero is the plain walk.
        kept_past: usize,
        /// How many ids short of a prompt's end this walk puts its rewind point.
        rewind_short: usize,
        drafter: Absent<&'static str>,
    }

    impl ToyWalk {
        fn new(rows: usize, context: usize) -> Self {
            Self {
                layout: StateLayout::new(vec![Region::Positional {
                    name: "toy",
                    bytes_per_row: 4,
                }]),
                limits: Limits::new(rows, context),
                segments: rows,
                walks: Mutex::new(Vec::new()),
                sampling: Mutex::new(None),
                kept_past: 0,
                rewind_short: 0,
                drafter: Absent("the toy walk drafts nothing"),
            }
        }

        /// The same walk with its rewind point `short` ids before the prompt's end.
        fn rewind_short(mut self, short: usize) -> Self {
            self.rewind_short = short;
            self
        }

        /// The same walk, keeping `kept_past` rows past what the caller was given.
        fn keeping(mut self, kept_past: usize) -> Self {
            self.kept_past = kept_past;
            self
        }

        fn with_segments(mut self, segments: usize) -> Self {
            self.segments = segments;
            self
        }
    }

    impl Walk for ToyWalk {
        type Seq = ToySeq;
        type Hidden = Hidden;
        type Drafter = Absent<&'static str>;
        type Vision = NoVision;

        const CAPABILITIES: WalkCapabilities = WalkCapabilities::all(StateKind::Positional);

        fn layout(&self) -> &StateLayout {
            &self.layout
        }

        fn open(&self) -> Result<Self::Seq, BackendError> {
            Ok(ToySeq::default())
        }

        fn limits(&self) -> Limits {
            self.limits
        }

        fn drafter(&self) -> &Self::Drafter {
            &self.drafter
        }

        fn max_segments(&self) -> usize {
            self.segments
        }

        fn set_sampling(&self, _seq: &mut Self::Seq, sampling: Sampling) {
            *self.sampling.lock().expect("the toy sampler record") = Some(sampling);
        }

        fn rewind_point(&self, prompt: usize) -> usize {
            prompt.saturating_sub(self.rewind_short)
        }

        fn walk(
            &self,
            segments: &mut [Segment<'_, Self::Seq>],
            pass: Pass<'_>,
        ) -> Result<Hidden, BackendError> {
            let kind = pass.kind;
            let lengths = segments
                .iter()
                .map(|segment| segment.rows.len())
                .collect::<Vec<_>>();
            self.walks
                .lock()
                .expect("the toy walk record")
                .push((kind, lengths));
            let mut rows = 0;
            for segment in segments {
                segment.seq.rows.extend_from_slice(segment.rows);
                rows += segment.rows.len();
                // A verify's rows stay in the state past the tokens the caller is given.
                segment.seq.rows.extend(vec![u32::MAX; self.kept_past]);
            }
            Ok(Hidden::new(rows))
        }

        fn head(
            &self,
            hidden: &mut Hidden,
            rows: &mut [HeadRow<'_, Self::Seq>],
        ) -> Result<Vec<StepOutput>, BackendError> {
            rows.iter_mut()
                .map(|row| {
                    debug_assert!(row.row < hidden.rows);
                    let token = row
                        .seq
                        .rows
                        .last()
                        .copied()
                        .ok_or_else(|| BackendError::new("toy", "no row to head"))?;
                    Ok(StepOutput {
                        logits: vec![f32::from(token as u16)],
                        next_token: Some(token.wrapping_add(1)),
                        draft: Vec::new(),
                    })
                })
                .collect()
        }
    }

    /// A walk whose image path records what the runtime did with a prompt's images: the whole
    /// list and the fresh ones it was asked to encode, the passes that carried them, and the
    /// clears. Its state is the toy's.
    struct ImageWalk {
        layout: StateLayout,
        limits: Limits,
        encoded: Arc<Mutex<Vec<(usize, usize)>>>,
        cleared: Arc<Mutex<usize>>,
        carried: Arc<Mutex<Vec<usize>>>,
    }

    /// The image contract's recorder for [ImageWalk].
    struct ImageVision;

    impl ImageWalk {
        fn new() -> Self {
            Self {
                layout: StateLayout::new(vec![Region::Positional {
                    name: "toy",
                    bytes_per_row: 4,
                }]),
                limits: Limits::new(64, 4_096),
                encoded: Arc::new(Mutex::new(Vec::new())),
                cleared: Arc::new(Mutex::new(0)),
                carried: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl Walk for ImageWalk {
        type Seq = ToySeq;
        type Hidden = Hidden;
        type Drafter = Absent<&'static str>;
        type Vision = ImageVision;

        const CAPABILITIES: WalkCapabilities = WalkCapabilities::all(StateKind::Positional);

        fn layout(&self) -> &StateLayout {
            &self.layout
        }

        fn open(&self) -> Result<Self::Seq, BackendError> {
            Ok(ToySeq::default())
        }

        fn limits(&self) -> Limits {
            self.limits
        }

        fn drafter(&self) -> &Self::Drafter {
            static ABSENT: Absent<&'static str> = Absent("the image walk drafts nothing");
            &ABSENT
        }

        fn set_sampling(&self, _seq: &mut Self::Seq, _sampling: Sampling) {}

        fn walk(
            &self,
            segments: &mut [Segment<'_, Self::Seq>],
            pass: Pass<'_>,
        ) -> Result<Hidden, BackendError> {
            let _ = pass;
            self.carried.lock().expect("the carry record").push(
                segments
                    .iter()
                    .map(|segment| segment.images.len())
                    .max()
                    .unwrap_or(0),
            );
            let mut rows = 0;
            for segment in segments {
                segment.seq.rows.extend_from_slice(segment.rows);
                rows += segment.rows.len();
            }
            Ok(Hidden::new(rows))
        }

        fn head(
            &self,
            _hidden: &mut Hidden,
            rows: &mut [HeadRow<'_, Self::Seq>],
        ) -> Result<Vec<StepOutput>, BackendError> {
            rows.iter_mut()
                .map(|row| {
                    let token = row.seq.rows.last().copied().unwrap_or_default();
                    Ok(StepOutput {
                        logits: vec![f32::from(token as u16)],
                        next_token: Some(token.wrapping_add(1)),
                        draft: Vec::new(),
                    })
                })
                .collect()
        }
    }

    impl Vision<ImageWalk> for ImageVision {
        const PRESENT: bool = true;

        fn encode(
            walk: &ImageWalk,
            seq: &mut ToySeq,
            _tokens: &[u32],
            images: &[VisionImage],
        ) -> Result<(), BackendError> {
            let start = seq.position();
            let fresh = images
                .iter()
                .filter(|image| image.span.start >= start)
                .count();
            walk.encoded
                .lock()
                .expect("the encode record")
                .push((images.len(), fresh));
            Ok(())
        }

        fn clear(walk: &ImageWalk, _seq: &mut ToySeq) {
            *walk.cleared.lock().expect("the clear record") += 1;
        }
    }

    /// A drafter compiled in but configured off: the runtime must take the plain multi-lane
    /// token pass, not one held decode a lane.
    struct OffDrafter {
        opened: Arc<Mutex<usize>>,
    }

    struct OffWall;

    impl StepWall for OffWall {
        fn ms(&self, _seqs: usize, _rows: usize) -> f64 {
            0.0
        }
    }

    static OFF_WALL: OffWall = OffWall;

    /// The passes a walk was asked to run, and their segment widths.
    type WalkRecord = Arc<Mutex<Vec<(PassKind, Vec<usize>)>>>;

    struct OffWalk {
        layout: StateLayout,
        limits: Limits,
        walks: WalkRecord,
        drafter: OffDrafter,
    }

    impl OffWalk {
        fn new() -> Self {
            Self {
                layout: StateLayout::new(vec![Region::Positional {
                    name: "toy",
                    bytes_per_row: 4,
                }]),
                limits: Limits::new(16, 4_096).with_members(4),
                walks: Arc::new(Mutex::new(Vec::new())),
                drafter: OffDrafter {
                    opened: Arc::new(Mutex::new(0)),
                },
            }
        }
    }

    impl Walk for OffWalk {
        type Seq = ToySeq;
        type Hidden = Hidden;
        type Drafter = OffDrafter;
        type Vision = NoVision;

        const CAPABILITIES: WalkCapabilities = WalkCapabilities::all(StateKind::Positional);

        fn layout(&self) -> &StateLayout {
            &self.layout
        }

        fn open(&self) -> Result<Self::Seq, BackendError> {
            Ok(ToySeq::default())
        }

        fn limits(&self) -> Limits {
            self.limits
        }

        fn drafter(&self) -> &Self::Drafter {
            &self.drafter
        }

        fn set_sampling(&self, _seq: &mut Self::Seq, _sampling: Sampling) {}

        fn walk(
            &self,
            segments: &mut [Segment<'_, Self::Seq>],
            pass: Pass<'_>,
        ) -> Result<Hidden, BackendError> {
            self.walks.lock().expect("the walk record").push((
                pass.kind,
                segments.iter().map(|segment| segment.rows.len()).collect(),
            ));
            let mut rows = 0;
            for segment in segments {
                segment.seq.rows.extend_from_slice(segment.rows);
                rows += segment.rows.len();
            }
            Ok(Hidden::new(rows))
        }

        fn head(
            &self,
            _hidden: &mut Hidden,
            rows: &mut [HeadRow<'_, Self::Seq>],
        ) -> Result<Vec<StepOutput>, BackendError> {
            rows.iter_mut()
                .map(|row| {
                    let token = row.seq.rows.last().copied().unwrap_or_default();
                    Ok(StepOutput {
                        logits: vec![f32::from(token as u16)],
                        next_token: Some(token.wrapping_add(1)),
                        draft: Vec::new(),
                    })
                })
                .collect()
        }
    }

    impl Drafter<OffWalk> for OffDrafter {
        const PRESENT: bool = true;
        type Rows = ();

        fn drafts(&self) -> bool {
            false
        }

        fn wall(&self) -> &dyn StepWall {
            &OFF_WALL
        }

        fn open_round(&self, _seq: &mut ToySeq, token: u32) -> Result<Draft, BackendError> {
            *self.opened.lock().expect("the open record") += 1;
            Ok(Draft::Held(StepOutput {
                logits: vec![f32::from(token as u16)],
                next_token: Some(token.wrapping_add(1)),
                draft: Vec::new(),
            }))
        }

        fn verify(
            &self,
            _walk: &OffWalk,
            _segments: &mut [Segment<'_, ToySeq>],
            _depths: &[usize],
        ) -> Result<Vec<Self::Rows>, BackendError> {
            Err(BackendError::new("off", "no round drafts"))
        }

        fn settle(
            &self,
            _seq: &mut ToySeq,
            _chunk: &[u32],
            _rows: Self::Rows,
        ) -> Result<StepOutput, BackendError> {
            Err(BackendError::new("off", "no round drafts"))
        }

        fn budget(&self, _seqs: usize) -> usize {
            0
        }

        fn ready(&self, _seq: &ToySeq, _token: u32) -> bool {
            false
        }

        fn give_back(&self, seq: &mut ToySeq, to: usize) -> Result<(), BackendError> {
            seq.rewind(to)
        }

        fn speculation(&self, _seq: &ToySeq) -> Speculation {
            Speculation::default()
        }
    }

    /// A sequence that also keeps the answers a verify already produced, oldest first.
    #[derive(Debug, Default)]
    struct DraftSeq {
        rows: Vec<u32>,
        checkpoint: Option<Vec<u32>>,
        pending: VecDeque<(u32, StepOutput)>,
        /// The positions the runtime asked its lane to hold room for.
        rooms: Mutex<Vec<usize>>,
    }

    impl LaneState for DraftSeq {
        fn position(&self) -> usize {
            self.rows.len()
        }

        fn checkpoint(&mut self, at: usize) -> Result<(), BackendError> {
            if at != self.rows.len() {
                return Err(BackendError::new(
                    "toy",
                    "a checkpoint must be at the position",
                ));
            }
            self.checkpoint = Some(self.rows.clone());
            Ok(())
        }

        fn rewind(&mut self, to: usize) -> Result<(), BackendError> {
            if to > self.rows.len() {
                return Err(BackendError::new("toy", "rewind past the position"));
            }
            self.rows.truncate(to);
            self.pending.clear();
            Ok(())
        }

        fn room(&self, positions: usize, _reset: bool) -> bool {
            self.rooms.lock().expect("the room record").push(positions);
            true
        }
    }

    /// What the toy drafter and its walk share: the chain it proposes, the passes it ran, and
    /// the counters a request reports.
    struct DraftShared {
        depth: usize,
        reject_at: Option<usize>,
        walks: Mutex<Vec<(PassKind, Vec<usize>)>>,
        headed: Mutex<Vec<usize>>,
        counters: Mutex<Speculation>,
    }

    /// A toy drafting walk: the model's next token is the last row plus one, the drafter
    /// proposes the same chain (or a wrong token at `reject_at`), and the verify settles with
    /// the shared verdict.
    struct DraftWalk {
        layout: StateLayout,
        limits: Limits,
        shared: Arc<DraftShared>,
        drafter: ToyDraftDrafter,
    }

    struct ToyDraftDrafter {
        shared: Arc<DraftShared>,
    }

    impl DraftWalk {
        fn new(depth: usize, reject_at: Option<usize>) -> Self {
            let shared = Arc::new(DraftShared {
                depth,
                reject_at,
                walks: Mutex::new(Vec::new()),
                headed: Mutex::new(Vec::new()),
                counters: Mutex::new(Speculation::default()),
            });
            Self {
                layout: StateLayout::new(vec![Region::Positional {
                    name: "toy",
                    bytes_per_row: 4,
                }]),
                limits: Limits::new(8, 4_096).with_members(4),
                drafter: ToyDraftDrafter {
                    shared: Arc::clone(&shared),
                },
                shared,
            }
        }

        fn passing() -> Self {
            Self::new(3, None)
        }

        fn rejecting() -> Self {
            Self::new(3, Some(1))
        }
    }

    impl Walk for DraftWalk {
        type Seq = DraftSeq;
        type Hidden = Hidden;
        type Drafter = ToyDraftDrafter;
        type Vision = NoVision;

        const CAPABILITIES: WalkCapabilities = WalkCapabilities::all(StateKind::Positional);

        fn layout(&self) -> &StateLayout {
            &self.layout
        }

        fn open(&self) -> Result<Self::Seq, BackendError> {
            Ok(DraftSeq::default())
        }

        fn limits(&self) -> Limits {
            self.limits
        }

        fn drafter(&self) -> &Self::Drafter {
            &self.drafter
        }

        fn cpu() -> Option<Self> {
            Some(Self::rejecting())
        }

        fn set_sampling(&self, _seq: &mut Self::Seq, _sampling: Sampling) {}

        fn walk(
            &self,
            segments: &mut [Segment<'_, Self::Seq>],
            pass: Pass<'_>,
        ) -> Result<Hidden, BackendError> {
            let lengths = segments
                .iter()
                .map(|segment| segment.rows.len())
                .collect::<Vec<_>>();
            self.shared
                .walks
                .lock()
                .expect("the toy walk record")
                .push((pass.kind, lengths));
            let mut rows = 0;
            for segment in segments {
                segment.seq.rows.extend_from_slice(segment.rows);
                rows += segment.rows.len();
            }
            Ok(Hidden::new(rows))
        }

        fn head(
            &self,
            _hidden: &mut Hidden,
            rows: &mut [HeadRow<'_, Self::Seq>],
        ) -> Result<Vec<StepOutput>, BackendError> {
            rows.iter_mut()
                .map(|row| {
                    let token = match &row.input {
                        HeadInput::Verify { rows, row: index } => {
                            self.shared
                                .headed
                                .lock()
                                .expect("the head record")
                                .push(*index);
                            rows.get(*index).copied().unwrap_or_default() + 1
                        }
                        HeadInput::Prompt(_) | HeadInput::Token(_) => row
                            .seq
                            .rows
                            .last()
                            .copied()
                            .ok_or_else(|| BackendError::new("toy", "no row to head"))?
                            .wrapping_add(1),
                    };
                    Ok(StepOutput {
                        logits: vec![f32::from(token as u16)],
                        next_token: Some(token),
                        draft: Vec::new(),
                    })
                })
                .collect()
        }
    }

    impl Drafter<DraftWalk> for ToyDraftDrafter {
        const PRESENT: bool = true;
        type Rows = ();

        fn wall(&self) -> &dyn StepWall {
            /// A flat wall: a draft row costs what an anchor row does, so every draft that can
            /// be accepted is worth its row.
            static WALL: BandWall = BandWall {
                a0: 1.0,
                a1: 0.0,
                b0: 1.0,
                b1: 0.0,
                seq_ms: 0.0,
                band_rows: 64,
            };
            &WALL
        }

        fn open_round(&self, seq: &mut DraftSeq, token: u32) -> Result<Draft, BackendError> {
            if let Some((front, _)) = seq.pending.front()
                && *front == token
            {
                let (_, step) = seq.pending.pop_front().expect("the front was just read");
                return Ok(Draft::Held(step));
            }
            let depth = self.shared.depth;
            let mut drafts = Vec::with_capacity(depth);
            let mut confidence = Vec::with_capacity(depth);
            for index in 0..depth {
                let correct = token.wrapping_add(1 + index as u32);
                drafts.push(if self.shared.reject_at == Some(index) {
                    token.wrapping_add(101 + index as u32)
                } else {
                    correct
                });
                confidence.push(0.9 - 0.05 * index as f64);
            }
            Ok(Draft::Chain { confidence, drafts })
        }

        fn verify(
            &self,
            walk: &DraftWalk,
            segments: &mut [Segment<'_, DraftSeq>],
            _depths: &[usize],
        ) -> Result<Vec<Self::Rows>, BackendError> {
            let rows = segments.iter().map(|segment| segment.rows.len()).sum();
            if rows > walk.limits.rows {
                return Err(BackendError::new(
                    "toy",
                    format!("a verify of {rows} rows is wider than the walk's pass"),
                ));
            }
            let constraint = OutputConstraint::new(&[], rows);
            walk.walk(segments, Pass::verify(rows, constraint))?;
            Ok(vec![(); segments.len()])
        }

        fn settle(
            &self,
            seq: &mut DraftSeq,
            chunk: &[u32],
            _rows: Self::Rows,
        ) -> Result<StepOutput, BackendError> {
            let picks: Vec<u32> = chunk.iter().map(|token| token.wrapping_add(1)).collect();
            let kept = verdict(chunk, &picks);
            let base = seq.rows.len().saturating_sub(chunk.len());
            seq.rows.truncate(base + kept);
            for &token in chunk.iter().take(kept).skip(1) {
                seq.pending.push_back((
                    token,
                    StepOutput {
                        logits: Vec::new(),
                        next_token: Some(token.wrapping_add(1)),
                        draft: Vec::new(),
                    },
                ));
            }
            let mut counters = self.shared.counters.lock().expect("the counters");
            counters.verify_steps += 1;
            counters.drafts_proposed += chunk.len() - 1;
            counters.drafts_accepted += kept - 1;
            Ok(StepOutput {
                logits: Vec::new(),
                next_token: Some(chunk[0].wrapping_add(1)),
                draft: Vec::new(),
            })
        }

        fn budget(&self, seqs: usize) -> usize {
            // One row a member, so a joint round shares a budget narrower than the chains and a
            // lone member still keeps its own depth.
            seqs
        }

        fn ready(&self, seq: &DraftSeq, token: u32) -> bool {
            seq.pending
                .front()
                .is_some_and(|(front, _)| *front == token)
        }

        fn give_back(&self, seq: &mut DraftSeq, to: usize) -> Result<(), BackendError> {
            seq.rows.truncate(to.min(seq.rows.len()));
            seq.pending.clear();
            Ok(())
        }

        fn speculation(&self, _seq: &DraftSeq) -> Speculation {
            *self.shared.counters.lock().expect("the counters")
        }
    }

    fn runtime(rows: usize) -> Runtime<ToyWalk> {
        Runtime::new(ToyWalk::new(rows, 4_096), 0).expect("the runtime starts")
    }

    fn prompt_of(runtime: &Runtime<ToyWalk>, tokens: &[u32]) -> Vec<u32> {
        let mut slot = runtime.open_slot().expect("a slot");
        runtime
            .prefill_slot(&mut slot, tokens)
            .expect("the prefill");
        slot.history.clone()
    }

    #[test]
    fn a_prompt_is_the_same_whole_chunked_or_a_token_at_a_time() {
        let whole = runtime(256);
        let chunked = runtime(8);
        let tokens = [3u32, 1, 4, 1, 5, 9, 2, 6, 5, 3];
        assert_eq!(prompt_of(&whole, &tokens), tokens);
        assert_eq!(prompt_of(&chunked, &tokens), tokens);
        let whole_kinds = whole
            .walk()
            .walks
            .lock()
            .expect("the toy walk record")
            .clone();
        let chunked_kinds = chunked
            .walk()
            .walks
            .lock()
            .expect("the toy walk record")
            .clone();
        assert!(
            chunked_kinds.len() > whole_kinds.len(),
            "the prompt was chunked"
        );
        assert_eq!(chunked_kinds[0].0, PassKind::Bulk { rows: 8 });
    }

    #[test]
    fn a_continued_prompt_forwards_only_the_rest() {
        let runtime = runtime(256);
        let mut slot = runtime.open_slot().expect("a slot");
        runtime
            .prefill_slot(&mut slot, &[1, 2, 3])
            .expect("the first prompt");
        let before = slot.seq().rows.len();
        runtime
            .prefill_slot(&mut slot, &[1, 2, 3, 4])
            .expect("the continued prompt");
        assert_eq!(slot.seq().rows, vec![1, 2, 3, 4]);
        assert_eq!(
            slot.seq().rows.len() - before,
            1,
            "the shared prefix was not forwarded again"
        );
    }

    /// A state that ends past the history (a verify kept its drafts' rows) cannot extend the
    /// history: the next prompt goes back to the rewind point instead of forwarding at a position
    /// the caller's text does not reach.
    #[test]
    fn a_prompt_extends_the_history_only_where_the_state_ends() {
        let runtime =
            Runtime::new(ToyWalk::new(256, 4_096).keeping(2), 0).expect("the runtime starts");
        let mut slot = runtime.open_slot().expect("a slot");
        runtime
            .prefill_slot(&mut slot, &[1, 2, 3])
            .expect("the first prompt");
        // The walk kept two rows the caller was never given a token for.
        assert_eq!(slot.seq().rows, vec![1, 2, 3, u32::MAX, u32::MAX]);
        assert_eq!(slot.history(), &[1, 2, 3]);
        runtime
            .prefill_slot(&mut slot, &[1, 2, 3, 9])
            .expect("the continuation");
        assert_eq!(
            slot.seq().rows,
            vec![1, 2, 3, 9, u32::MAX, u32::MAX],
            "the prompt went back to the point instead of forwarding from the kept rows"
        );
        assert_eq!(slot.history(), &[1, 2, 3, 9]);
    }

    /// The drafter's counters reach the serving layer through the runtime: the runtime cannot
    /// see inside a walk, so a drafter's report would otherwise read as zero.
    #[test]
    fn the_drafter_reports_a_sequence_s_speculation() {
        let runtime = Runtime::new(DraftWalk::new(3, None), 0).expect("the runtime starts");
        let mut slot = runtime.open_slot().expect("a slot");
        runtime.prefill_slot(&mut slot, &[1]).expect("the prompt");
        assert_eq!(runtime.speculation_slot(&slot), Speculation::default());
        runtime
            .step_slots(&mut [(slot, 2)])
            .expect("the drafting step");
        let slot = runtime.open_slot().expect("a slot");
        assert_eq!(
            runtime.speculation_slot(&slot),
            Speculation {
                verify_steps: 1,
                drafts_proposed: 3,
                drafts_accepted: 3,
            }
        );
    }

    /// The runtime asks the drafter what a slot already holds and what a give-back does, so an
    /// arm whose caches cannot go back (they consumed the unused answers) keeps its own rule.
    #[test]
    fn the_drafter_answers_a_run_and_a_give_back() {
        let runtime = Runtime::new(DraftWalk::new(3, None), 0).expect("the runtime starts");
        let mut slot = runtime.open_slot().expect("a slot");
        runtime.prefill_slot(&mut slot, &[1]).expect("the prompt");
        let mut member = [(slot, 2u32)];
        let steps = runtime.step_slots(&mut member).expect("the drafting step");
        let next = steps[0].next_token.expect("a token");
        assert!(
            runtime.ready_slot(&member[0].0, next),
            "the verify holds the run"
        );
        assert!(!runtime.ready_slot(&member[0].0, next.wrapping_add(100)));
        runtime
            .give_back_slot(&mut member[0].0, 1)
            .expect("the drafter takes the give-back");
        assert_eq!(member[0].0.history(), &[1]);
        assert_eq!(member[0].0.seq().rows, vec![1]);
        assert!(!runtime.ready_slot(&member[0].0, next));
    }

    #[test]
    fn a_rewound_prompt_equals_a_cold_one() {
        let runtime = runtime(256);
        let mut warm = runtime.open_slot().expect("a slot");
        runtime
            .prefill_slot(&mut warm, &[1, 2, 3])
            .expect("the prompt");
        runtime
            .prefill_slot(&mut warm, &[1, 2, 3, 4, 5])
            .expect("the reply");
        runtime
            .prefill_slot(&mut warm, &[1, 2, 9, 9])
            .expect("the changed prompt");
        let mut cold = runtime.open_slot().expect("a slot");
        runtime
            .prefill_slot(&mut cold, &[1, 2, 9, 9])
            .expect("the cold prompt");
        assert_eq!(warm.seq().rows, cold.seq().rows);
        assert_eq!(warm.history(), cold.history());
    }

    /// A walk states where its rewind point sits. A positional layout takes a point before the
    /// prompt's end and resumes there; a recurrent region is checkpointed at the end, so a
    /// point anywhere else is refused rather than restored at the wrong row.
    #[test]
    fn a_walk_states_where_its_rewind_point_sits() {
        let prompt = [7u32, 9, 11, 13, 15, 17, 19];
        let changed = [7u32, 9, 11, 13, 15, 17, 23];
        let runtime =
            Runtime::new(ToyWalk::new(8, 64).rewind_short(1), 0).expect("the runtime starts");
        let mut slot = runtime.open_slot().expect("a slot");
        runtime
            .prefill_slot(&mut slot, &prompt)
            .expect("the prompt");
        assert_eq!(slot.rewind_point(), Some(prompt.len() - 1));
        runtime
            .prefill_slot(&mut slot, &changed)
            .expect("the changed turn parts from the point");
        assert_eq!(slot.history(), &changed);

        let recurrent = ToyWalk {
            layout: StateLayout::new(vec![Region::Recurrent {
                name: "state",
                bytes: 16,
            }]),
            ..ToyWalk::new(8, 64).rewind_short(1)
        };
        let runtime = Runtime::new(recurrent, 0).expect("the runtime starts");
        let mut slot = runtime.open_slot().expect("a slot");
        let refused = runtime
            .prefill_slot(&mut slot, &prompt)
            .expect_err("a moved point is refused");
        assert!(refused.message().contains("rewind point"), "{refused}");
    }

    #[test]
    fn the_request_sampler_reaches_the_walk_on_a_fresh_and_a_renewed_slot() {
        let runtime = runtime(256);
        let sampling = Sampling {
            temperature: 0.7,
            repetition_penalty: 1.1,
            seed: 9,
            ..Sampling::default()
        };
        let mut slot = Some(runtime.open_slot().expect("a slot"));
        runtime.set_sampling(slot.as_mut().expect("a slot"), sampling);
        assert_eq!(
            *runtime
                .walk()
                .sampling
                .lock()
                .expect("the toy sampler record"),
            Some(sampling)
        );
        *runtime
            .walk()
            .sampling
            .lock()
            .expect("the toy sampler record") = None;
        runtime.renew(&mut slot).expect("the renewal");
        assert_eq!(
            *runtime
                .walk()
                .sampling
                .lock()
                .expect("the toy sampler record"),
            Some(sampling),
            "a renewed slot keeps the request's sampler"
        );
    }

    #[test]
    fn the_batch_cap_is_the_walks_and_not_the_pass_width() {
        // A prompt chunk may be wider than a token batch: the runtime caps members at the walk's
        // own answer, not at the prompt pass limit.
        let capped =
            Runtime::new(ToyWalk::new(64, 4_096).with_segments(3), 0).expect("the runtime starts");
        assert_eq!(capped.max_batch(), 3);
        assert_eq!(capped.limits().rows, 64);
        assert_eq!(runtime(64).max_batch(), 64, "the default is the pass width");
    }

    #[test]
    fn four_slots_step_in_one_walk_and_keep_their_own_rows() {
        let runtime = runtime(256);
        let mut slots = [
            runtime.open_slot().expect("a slot"),
            runtime.open_slot().expect("a slot"),
            runtime.open_slot().expect("a slot"),
            runtime.open_slot().expect("a slot"),
        ];
        for slot in &mut slots {
            runtime.prefill_slot(slot, &[1]).expect("the prompt");
        }
        let mut members: Vec<(RuntimeSlot<ToyWalk>, u32)> = slots
            .into_iter()
            .map(|slot| {
                let token = slot.seq().rows[0] + 10;
                (slot, token)
            })
            .collect();
        let steps = runtime.step_slots(&mut members).expect("one walk");
        assert_eq!(steps.len(), 4);
        let walks = runtime.walk().walks.lock().expect("the toy walk record");
        let last = walks.last().expect("the step walked");
        assert_eq!(last.0, PassKind::TokenRows);
        assert_eq!(last.1, vec![1, 1, 1, 1]);
    }

    /// `Runtime::verify` heads the rows in order, stops at the first draft the model did not
    /// choose, and appends only what the caller keeps. A verify that appended every draft (the
    /// shape this check exists to rule out) would leave `[1, 11, 12, 200, 201]` here and would
    /// have headed five rows.
    #[test]
    fn a_real_verify_stops_at_the_first_mismatch_and_appends_only_the_kept_rows() {
        let runtime = Runtime::new(DraftWalk::passing(), 0).expect("the runtime starts");
        let mut slot = runtime.open_slot().expect("a slot");
        runtime.prefill_slot(&mut slot, &[1]).expect("the prompt");
        let mut members = [(slot, 11u32, &[12u32, 200, 201][..])];
        let constraint = OutputConstraint::new(&[], 8);
        let steps = runtime
            .verify(&mut members, constraint)
            .expect("the verify");
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].next_token, Some(12), "the anchor's own answer");
        assert_eq!(
            members[0].0.history(),
            &[1, 11, 12],
            "only the anchor and the accepted draft remain"
        );
        let walks = runtime
            .walk()
            .shared
            .walks
            .lock()
            .expect("the toy walk record");
        let last = walks.last().expect("the verify walked");
        assert_eq!(last.0, PassKind::Verify { rows: 4 });
        assert_eq!(last.1, vec![4]);
        let headed = runtime
            .walk()
            .shared
            .headed
            .lock()
            .expect("the head record");
        assert_eq!(&*headed, &[0, 1], "no row past the mismatch was headed");
    }

    /// The round path's first policy: one member verifies the drafter's own depth, with no row
    /// share even when the joint budget is narrower.
    #[test]
    fn one_member_verifies_the_drafters_own_depth() {
        let runtime = Runtime::new(DraftWalk::passing(), 0).expect("the runtime starts");
        assert_eq!(
            runtime.walk().drafter().budget(1),
            1,
            "the joint budget is narrow"
        );
        let mut slot = runtime.open_slot().expect("a slot");
        runtime.prefill_slot(&mut slot, &[10]).expect("the prompt");
        runtime.step_slots(&mut [(slot, 11)]).expect("the round");
        let walks = runtime
            .walk()
            .shared
            .walks
            .lock()
            .expect("the toy walk record");
        let verify = walks
            .iter()
            .find(|(kind, _)| matches!(kind, PassKind::Verify { .. }))
            .expect("the round verified");
        assert_eq!(verify.1, vec![4], "the anchor and all three own drafts");
    }

    /// The round path's joint policy: four members' chains share one verify pass and one row
    /// budget, instead of one pass each.
    #[test]
    fn four_members_share_one_verify_pass() {
        let runtime = Runtime::new(DraftWalk::passing(), 0).expect("the runtime starts");
        let mut slots = [
            runtime.open_slot().expect("a slot"),
            runtime.open_slot().expect("a slot"),
            runtime.open_slot().expect("a slot"),
            runtime.open_slot().expect("a slot"),
        ];
        for (index, slot) in slots.iter_mut().enumerate() {
            runtime
                .prefill_slot(slot, &[index as u32 + 1])
                .expect("the prompt");
        }
        let mut members: Vec<(RuntimeSlot<DraftWalk>, u32)> = slots
            .into_iter()
            .enumerate()
            .map(|(index, slot)| (slot, index as u32 + 11))
            .collect();
        runtime.step_slots(&mut members).expect("one joint round");
        let walks = runtime
            .walk()
            .shared
            .walks
            .lock()
            .expect("the toy walk record");
        let verifies: Vec<_> = walks
            .iter()
            .filter(|(kind, _)| matches!(kind, PassKind::Verify { .. }))
            .collect();
        assert_eq!(verifies.len(), 1, "one verify pass for the four members");
        assert_eq!(verifies[0].1, vec![2, 2, 2, 2], "one shared draft a member");
    }

    /// The round path's second policy: with joint rounds off, each lane's round runs alone.
    #[test]
    fn with_joint_off_each_lane_runs_alone() {
        let runtime = Runtime::new(DraftWalk::passing(), 0)
            .expect("the runtime starts")
            .with_joint_rounds(false);
        let mut slots = [
            runtime.open_slot().expect("a slot"),
            runtime.open_slot().expect("a slot"),
        ];
        for (index, slot) in slots.iter_mut().enumerate() {
            runtime
                .prefill_slot(slot, &[index as u32 + 1])
                .expect("the prompt");
        }
        let mut members: Vec<(RuntimeSlot<DraftWalk>, u32)> = slots
            .into_iter()
            .enumerate()
            .map(|(index, slot)| (slot, index as u32 + 11))
            .collect();
        runtime.step_slots(&mut members).expect("two lone rounds");
        let walks = runtime
            .walk()
            .shared
            .walks
            .lock()
            .expect("the toy walk record");
        let verifies: Vec<_> = walks
            .iter()
            .filter(|(kind, _)| matches!(kind, PassKind::Verify { .. }))
            .collect();
        assert_eq!(verifies.len(), 2, "each lane walked its own round");
        assert_eq!(verifies[0].1, vec![4]);
        assert_eq!(verifies[1].1, vec![4]);
    }

    /// A step reserves the verify's rows, not one: the lane is asked to hold the anchor and the
    /// widest chain the drafter may verify.
    #[test]
    fn a_step_reserves_the_verify_rows() {
        let runtime = Runtime::new(DraftWalk::passing(), 0).expect("the runtime starts");
        let slot = runtime.open_slot().expect("a slot");
        assert!(runtime.room_slot(&slot, None));
        assert_eq!(
            *slot
                .seq()
                .rooms
                .lock()
                .expect("the room record")
                .last()
                .unwrap(),
            1 + runtime.walk().drafter().budget(1),
            "the anchor and the drafter's chain, not one row"
        );
    }

    /// A rejected draft gives its rows back: the state keeps the anchor and the draft the model
    /// chose, and the rows past the mismatch do not reach the next step.
    #[test]
    fn a_rejected_draft_gives_back_correctly() {
        let runtime = Runtime::new(DraftWalk::rejecting(), 0).expect("the runtime starts");
        let mut slot = runtime.open_slot().expect("a slot");
        runtime.prefill_slot(&mut slot, &[1]).expect("the prompt");
        let mut member = [(slot, 2u32)];
        let steps = runtime.step_slots(&mut member).expect("the round");
        assert_eq!(steps[0].next_token, Some(3));
        assert_eq!(
            member[0].0.seq().rows,
            vec![1, 2, 3],
            "the rejected draft's rows were given back"
        );
        assert_eq!(member[0].0.history(), &[1, 2]);
        let walks = runtime
            .walk()
            .shared
            .walks
            .lock()
            .expect("the toy walk record");
        let verifies = walks
            .iter()
            .filter(|(kind, _)| matches!(kind, PassKind::Verify { .. }))
            .count();
        drop(walks);
        // The accepted draft's answer is held, so feeding it costs no verify.
        member[0].1 = 3;
        let steps = runtime.step_slots(&mut member).expect("the held step");
        assert_eq!(steps[0].next_token, Some(4));
        assert_eq!(member[0].0.history(), &[1, 2, 3]);
        let walks = runtime
            .walk()
            .shared
            .walks
            .lock()
            .expect("the toy walk record");
        assert_eq!(
            walks
                .iter()
                .filter(|(kind, _)| matches!(kind, PassKind::Verify { .. }))
                .count(),
            verifies,
            "a held answer costs no device rows"
        );
    }

    #[test]
    fn the_ledger_says_when_the_rewind_switch_is_off() {
        let ledger = runtime_ledger::<ToyWalk>(Some(256), Some(false), true, None);
        assert_eq!(
            ledger.mode(Strategy::Rewind),
            Mode::off(format!("{}=off keeps no rewind point", crate::REWIND_ENV))
        );
        // Without an instance (the preview path) the declaration is what the arm states.
        assert!(matches!(
            ledger_for::<ToyWalk>().mode(Strategy::Rewind),
            Mode::Native(_)
        ));
    }

    #[test]
    fn the_ledger_is_derived_from_the_types_and_capabilities() {
        let ledger = ledger_for::<ToyWalk>();
        assert!(matches!(
            ledger.mode(Strategy::PromptParts),
            Mode::Native(_)
        ));
        assert!(matches!(ledger.mode(Strategy::Lanes), Mode::Native(_)));
        assert_eq!(
            ledger.mode(Strategy::Drafting),
            Mode::off("no drafter configured")
        );
        assert!(matches!(
            ledger.mode(Strategy::PrefixReuse),
            Mode::Native(_)
        ));
        assert!(matches!(ledger.mode(Strategy::Group), Mode::Native(_)));
        assert!(!ledger.line().contains("the arm does not state it"));
    }

    #[test]
    fn the_capability_mask_names_every_pass_the_trait_defines() {
        for pass in [
            PassKind::TokenRows,
            PassKind::Bulk { rows: 1 },
            PassKind::Paired { chunks: 2 },
            PassKind::Verify { rows: 3 },
        ] {
            assert!(WalkCapabilities::all(StateKind::Positional).accepts(pass));
        }
        assert!(PassMask::ALL.contains(PassMask::TOKEN_ROWS.union(PassMask::VERIFY)));
    }

    #[test]
    fn chunk_policy_names_are_the_documented_ones() {
        assert!(CHUNK_SIZES.contains(&256));
        assert_eq!(CHUNK_SIZES.iter().copied().max(), Some(65_535));
    }

    /// A drafting walk is constructed and served: the round path exists, so the ledger states
    /// drafting and a run, and the joint row follows the switch rather than a constant.
    /// The seventh generated check runs on the toy: a run with drafts (and a rejected one)
    /// answers exactly the tokens the plain run does.
    #[test]
    fn the_toy_drafted_run_equals_a_plain_one() {
        crate::run_check::<DraftWalk>(crate::ConformanceCheck::DraftedEqualsPlain)
            .expect("drafted = plain on the toy");
    }

    #[test]
    fn a_drafting_walk_serves_and_its_ledger_rows_are_derived() {
        let runtime = Runtime::new(DraftWalk::passing(), 0)
            .expect("a drafting walk serves through the round path");
        assert!(matches!(
            runtime.ledger().mode(Strategy::Drafting),
            Mode::Native(_)
        ));
        assert!(matches!(
            runtime.ledger().mode(Strategy::Runs),
            Mode::Native(_)
        ));
        assert!(matches!(
            runtime.ledger().mode(Strategy::JointRounds),
            Mode::Native(_)
        ));
        let lone = runtime.with_joint_rounds(false);
        assert!(matches!(
            lone.ledger().mode(Strategy::JointRounds),
            Mode::Looped(_)
        ));
        let preview = ledger_for::<DraftWalk>();
        assert!(matches!(preview.mode(Strategy::Drafting), Mode::Native(_)));
        assert!(matches!(preview.mode(Strategy::Runs), Mode::Native(_)));
        assert!(!preview.line().contains("the arm does not state it"));
    }

    /// Drafted-equals-plain is claimed only by an arm that declares a drafter.
    #[test]
    fn the_seventh_check_requires_a_drafter() {
        use crate::ConformanceCheck;
        let drafted = ConformanceCheck::DraftedEqualsPlain;
        assert!(crate::checks_for::<DraftWalk>().contains(&drafted));
        assert!(!crate::checks_for::<ToyWalk>().contains(&drafted));
        assert!(crate::check_claims::<DraftWalk>(&[drafted]).is_ok());
        assert!(crate::check_claims::<ToyWalk>(&[drafted]).is_err());
        assert_eq!(ConformanceCheck::ALL.len(), 7);
    }

    /// The one-slot session adapter is the runtime: a prompt, a decode and the history a
    /// caller reads all come from the same scheduling an engine lane gets.
    #[test]
    fn a_session_adapter_drives_the_runtime() {
        let runtime = Runtime::new(ToyWalk::new(16, 64), 0).expect("the toy runtime");
        let mut session = RuntimeSession::open(runtime).expect("the session opens");
        let first = session.prefill(&[1, 2, 3]).expect("the prompt");
        let fed = first.next_token.expect("a next token");
        let second = session.decode(fed).expect("the decode");
        assert_eq!(second.next_token, Some(fed.wrapping_add(1)));
        assert_eq!(
            session.reusable_prefix(),
            Some([1, 2, 3, fed].as_slice()),
            "the caller's history"
        );
        assert_eq!(session.cached_tokens(), 0, "the prompt was forwarded whole");
        assert!(session.held_images().is_empty());
    }

    /// An image prompt reaches the walk with its images, is held and reported, and a changed
    /// image starts the sequence over while the same one rides the prefix.
    #[test]
    fn a_prompt_carries_its_images_to_the_walk_and_holds_them() {
        let walk = ImageWalk::new();
        let encoded = Arc::clone(&walk.encoded);
        let carried = Arc::clone(&walk.carried);
        let runtime = Runtime::new(walk, 0).expect("the image walk serves");
        let mut slot = runtime.open_slot().expect("a slot");
        let span = ImageSpan {
            start: 1,
            grid: ImageGrid {
                n_llm_h: 1,
                n_llm_w: 1,
                best_height: 40,
                best_width: 40,
                line_stride: 1,
            },
            key: [7; 32],
        };
        let image = VisionImage {
            span,
            pixels: Arc::from(Vec::<u8>::new()),
        };
        let prompt = [10u32, 200_054, 200_054, 200_054, 20, 30];
        let mut part = runtime
            .begin_prompt_slot(&mut slot, &prompt, std::slice::from_ref(&image))
            .expect("the image prompt");
        while matches!(part, Part::More) {
            part = runtime.next_part_slot(&mut slot).expect("the next part");
        }
        assert_eq!(slot.held_image_spans(), &[span]);
        assert_eq!(*encoded.lock().expect("the encode record"), vec![(1, 1)]);
        assert_eq!(*carried.lock().expect("the carry record"), vec![1]);
        assert_eq!(slot.cached(), 0);

        let mut longer = prompt.to_vec();
        longer.extend_from_slice(&[40, 41]);
        let mut part = runtime
            .begin_prompt_slot(&mut slot, &longer, std::slice::from_ref(&image))
            .expect("the continued prompt");
        while matches!(part, Part::More) {
            part = runtime.next_part_slot(&mut slot).expect("the next part");
        }
        assert_eq!(
            slot.cached(),
            prompt.len(),
            "the same image rides the prefix"
        );
        assert_eq!(
            *encoded.lock().expect("the encode record"),
            vec![(1, 1), (1, 0)],
            "the held image is not encoded again"
        );

        let changed = VisionImage {
            span: ImageSpan {
                key: [9; 32],
                ..span
            },
            pixels: Arc::from(Vec::<u8>::new()),
        };
        let mut third = longer.clone();
        third.push(50);
        let mut part = runtime
            .begin_prompt_slot(&mut slot, &third, std::slice::from_ref(&changed))
            .expect("the changed image");
        while matches!(part, Part::More) {
            part = runtime.next_part_slot(&mut slot).expect("the next part");
        }
        assert_eq!(slot.cached(), 0, "a changed image starts over");
        assert_eq!(
            *encoded.lock().expect("the encode record"),
            vec![(1, 1), (1, 0), (1, 1)]
        );
        assert_eq!(slot.held_image_spans(), &[changed.span]);
    }

    /// A drafter compiled in but configured off runs one plain token pass over every member,
    /// not a held decode a lane and not the round path.
    #[test]
    fn a_drafter_that_is_off_takes_the_plain_multi_lane_pass() {
        let walk = OffWalk::new();
        let opened = Arc::clone(&walk.drafter.opened);
        let walks = Arc::clone(&walk.walks);
        let runtime = Runtime::new(walk, 0).expect("the walk serves");
        let mut slots: Vec<_> = (0..3)
            .map(|_| runtime.open_slot().expect("a slot"))
            .collect();
        for slot in slots.iter_mut() {
            runtime
                .prefill_slot(slot, &[1, 2, 3])
                .expect("the lane's prompt");
        }
        walks.lock().expect("the walk record").clear();
        let mut members: Vec<_> = slots.into_iter().map(|slot| (slot, 7u32)).collect();
        let steps = runtime.step_slots(&mut members).expect("a step");
        assert_eq!(steps.len(), 3);
        assert_eq!(
            *opened.lock().expect("the open record"),
            0,
            "a held round opened a lane at a time"
        );
        assert_eq!(
            *walks.lock().expect("the walk record"),
            vec![(PassKind::TokenRows, vec![1, 1, 1])],
            "the three members share one token pass"
        );
    }

    /// The toy walk's fixture: the runtime's CPU walk, with no group on this host.
    impl crate::WalkFixture for ToyWalk {
        fn fixture(world: usize) -> Result<crate::Fixture<Self>, BackendError> {
            if world > 1 {
                return Err(BackendError::new(
                    "group",
                    "the toy walk has one rank; there is no TP group",
                ));
            }
            Ok(crate::Fixture::new(
                Self::new(8, 64),
                "the runtime's toy walk",
                4,
                4,
                Vec::new(),
                None,
            ))
        }
    }

    /// The drafting toy's fixture: the rejecting chain, so the check covers a rejected draft.
    impl crate::WalkFixture for DraftWalk {
        fn fixture(world: usize) -> Result<crate::Fixture<Self>, BackendError> {
            if world > 1 {
                return Err(BackendError::new(
                    "group",
                    "the drafting toy walk has one rank; there is no TP group",
                ));
            }
            Ok(crate::Fixture::new(
                Self::rejecting(),
                "the runtime's drafting toy walk (a rejected draft)",
                4,
                4,
                Vec::new(),
                None,
            ))
        }
    }

    /// Every generated check runs on the toy fixture; TP names its missing group rather than
    /// passing vacuously.
    #[test]
    fn the_generated_checks_run_on_the_toy_fixture() {
        use crate::{CheckOutcome, ConformanceCheck, run_check};
        for check in [
            ConformanceCheck::WholePromptEqualsChunked,
            ConformanceCheck::AloneEqualsFour,
            ConformanceCheck::ContinuedEqualsCold,
            ConformanceCheck::RewoundEqualsCold,
            ConformanceCheck::NoUnrecordedWidening,
        ] {
            let outcome = run_check::<ToyWalk>(check)
                .unwrap_or_else(|error| panic!("{}: {}", check.name(), error.message()));
            assert_eq!(outcome, CheckOutcome::Passed, "{}", check.name());
        }
        let tp = run_check::<ToyWalk>(ConformanceCheck::TpWithinExactness)
            .expect("the TP check skips, it does not fail");
        assert!(
            matches!(&tp, CheckOutcome::Skipped(reason) if reason.contains("no TP group")),
            "the TP check names its missing group: {tp:?}"
        );
        let drafted = run_check::<DraftWalk>(ConformanceCheck::DraftedEqualsPlain)
            .expect("the drafting toy fixture runs");
        assert_eq!(drafted, CheckOutcome::Passed);
    }

    crate::conformance!(ToyWalk);
}
