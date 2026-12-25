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

//! The scheduler's lanes in the process's state store, through the runtime's one [Keep].
//!
//! Every rank holds a share of each lane: its heads' rows and its part of the recurrent state.
//! Rank 0 alone holds the store and the [Keep], which decides what is recorded, spilled and
//! pumped. The workers follow it at the same scheduler points, where every rank runs the same
//! collectives: at each point rank 0 sends the operations its Keep asks of the lane (a run of
//! rows, a recurrent point) as headers, every rank answers with its share, and rank 0 ends the
//! point with a header of its own. A state's bytes are the ranks' shares one after another,
//! rank by rank, in each call the Keep makes: a whole page, a tail's rows, a point. When every
//! rank holds the same bytes ([LaneStateLayout::replicated]) the state is rank 0's share alone:
//! each copy checks every rank's digest against rank 0's, and a state taken up hands rank 0's
//! share to every rank.
//!
//! A prompt takes a state up at its placement, the same decision on every rank: rank 0 holds
//! the image ([crate::device_link::DeviceJob::state]) and hands each worker its share.
//!
//! On a stack whose prefill skips the decoder layers for its early rows, a point ends with the
//! lane's word ([LANE_WORD]): the row its decoder rows start from. A lane that takes the state up
//! holds it as its own, so it resumes where the lane that kept it would have.

use std::sync::Arc;
use std::time::Instant;

use sparkflash_comm::transport::Transport;
use sparkflash_model::backend::BackendError;
use sparkflash_model::state::{STATE_PAGE_TOKENS, StateImage, StateShape, StateStore, state_ids};
use sparkflash_model::vision::ImageSpan;
use sparkflash_runtime::{Keep, KeptSource};

use super::super::DeviceLayer;
use super::super::lanes::LaneStateLayout;
use super::super::stated_draft::StatedDraftState;

/// The transport sequence range the keep's gathers use.
const KEEP_SEQ: u64 = u64::MAX - 0xF_0000;

/// The most bytes one rank puts in one gather of a `world`-rank group: the gathered words of every
/// rank together fill at most one one-shot frame ([sparkflash_comm::ROCENANTE_MAX_BYTES]).
fn chunk_bytes(world: usize) -> usize {
    (sparkflash_comm::ROCENANTE_MAX_BYTES / world.max(1)) & !1
}

/// A header's words: the operation and its arguments.
const HEADER_WORDS: usize = 6;

const OP_DONE: u64 = 1;
const OP_ROWS: u64 = 2;
const OP_POINT: u64 = 3;
const OP_IMPORT: u64 = 4;
const OP_SETUP: u64 = 5;

/// The bytes of a lane's word at the end of each rank's point: the row its decoder rows start
/// from (the scheduler's skip end), rank 0's on every rank, little-endian.
const LANE_WORD: usize = 8;

/// One rank's end of the group's gathers.
struct Wire {
    rank: usize,
    world: usize,
    /// Every rank's (row bytes, point bytes).
    shares: Vec<(usize, usize)>,
    /// Every rank holds the same bytes: a state is rank 0's share alone.
    single: bool,
    /// Each rank's point ends with the lane's word ([LANE_WORD]).
    word: bool,
    calls: u64,
    /// The transport failed: the ranks may stand at different collectives, and the group stops.
    fatal: Option<String>,
}

/// `bytes` as little-endian words at the head of `out`, an odd last byte as the low half of a word
/// of its own; the words past them are left as they stand.
fn put_words(bytes: &[u8], out: &mut [u16]) {
    let (pairs, odd) = bytes.as_chunks::<2>();
    for (word, pair) in out.iter_mut().zip(pairs) {
        *word = u16::from_le_bytes(*pair);
    }
    if let [last] = odd {
        out[pairs.len()] = u16::from(*last);
    }
}

fn to_words(bytes: &[u8], words: usize) -> Vec<u16> {
    let mut out = vec![0u16; words];
    put_words(bytes, &mut out);
    out
}

/// Appends the first `take` bytes `words` carry, little-endian, to `out`.
fn append_bytes(words: &[u16], take: usize, out: &mut Vec<u8>) {
    let take = take.min(words.len() * 2);
    out.reserve(take);
    for word in &words[..take / 2] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    if take % 2 == 1 {
        out.push(words[take / 2].to_le_bytes()[0]);
    }
}

/// A 64-bit FNV-1a hash over `bytes` a little-endian word at a time, to compare the ranks'
/// copies of the same bytes in one word.
fn digest(bytes: &[u8]) -> u64 {
    let (words, tail) = bytes.as_chunks::<8>();
    let step = |hash: u64, word: u64| (hash ^ word).wrapping_mul(0x0100_0000_01b3);
    let hash = words.iter().fold(0xcbf2_9ce4_8422_2325, |hash, word| {
        step(hash, u64::from_le_bytes(*word))
    });
    let hash = tail
        .iter()
        .fold(hash, |hash, &byte| step(hash, u64::from(byte)));
    step(hash, bytes.len() as u64)
}

/// The `span` bytes of `bytes` from `offset`, or as many as it has there.
fn window(bytes: &[u8], offset: usize, span: usize) -> &[u8] {
    bytes
        .get(offset..)
        .map_or(&[][..], |rest| &rest[..rest.len().min(span)])
}

impl Wire {
    /// The (row bytes, point bytes) of each share a state keeps: rank 0's alone when every rank
    /// holds the same bytes, else every rank's in rank order.
    fn stored(&self) -> &[(usize, usize)] {
        if self.single {
            &self.shares[..self.shares.len().min(1)]
        } else {
            &self.shares
        }
    }

    /// The share of [Self::stored] rank `rank` takes.
    fn stored_of(&self, rank: usize) -> usize {
        if self.single { 0 } else { rank }
    }

    /// Gathers each rank's `local` (`lens[rank]` bytes) to every rank, in chunks: every rank's
    /// bytes, in rank order.
    fn exchange(
        &mut self,
        transport: &dyn Transport,
        local: &[u8],
        lens: &[usize],
    ) -> Result<Vec<Vec<u8>>, String> {
        if let Some(fatal) = &self.fatal {
            return Err(fatal.clone());
        }
        let most = lens.iter().copied().max().unwrap_or(0);
        let mut got: Vec<Vec<u8>> = lens.iter().map(|&len| Vec::with_capacity(len)).collect();
        let chunk = chunk_bytes(self.world);
        let mut offset = 0;
        while offset < most {
            let span = (most - offset).min(chunk);
            let words = span.div_ceil(2);
            let mine = to_words(window(local, offset, span), words);
            let mut out = vec![0u16; words * self.world];
            let seq = KEEP_SEQ.wrapping_sub(self.calls % 0x1_0000);
            self.calls = self.calls.wrapping_add(1);
            if let Err(error) = transport.all_gather_bf16(&mine, &mut out, seq) {
                let error = format!("state keep gather: {error}");
                self.fatal = Some(error.clone());
                return Err(error);
            }
            for (rank, bytes) in got.iter_mut().enumerate() {
                let take = lens[rank].saturating_sub(offset).min(span);
                append_bytes(&out[rank * words..(rank + 1) * words], take, bytes);
            }
            offset += span;
        }
        Ok(got)
    }

    /// Hands each rank its own of rank 0's `shares` (`lens[rank]` bytes each, every rank's in
    /// rank order; a worker passes none), in chunks: only rank 0 sends, and each worker receives
    /// its own share alone. This rank's share.
    fn scatter(
        &mut self,
        transport: &dyn Transport,
        shares: &[&[u8]],
        lens: &[usize],
    ) -> Result<Vec<u8>, String> {
        if let Some(fatal) = &self.fatal {
            return Err(fatal.clone());
        }
        let own = lens[self.rank];
        let most = lens.iter().copied().max().unwrap_or(0);
        let mut mine = Vec::with_capacity(own);
        // One rank's words fill at most one one-shot frame.
        let chunk = sparkflash_comm::ROCENANTE_MAX_BYTES;
        let mut offset = 0;
        while offset < most {
            let span = (most - offset).min(chunk);
            let words = span.div_ceil(2);
            let held = if self.rank == 0 { self.world } else { 0 };
            let mut parts = vec![0u16; words * held];
            for (part, share) in parts.chunks_exact_mut(words.max(1)).zip(shares) {
                put_words(window(share, offset, span), part);
            }
            let mut out = vec![0u16; words];
            let seq = KEEP_SEQ.wrapping_sub(self.calls % 0x1_0000);
            self.calls = self.calls.wrapping_add(1);
            if let Err(error) = transport.scatter_bf16(0, &parts, &mut out, seq) {
                let error = format!("state keep scatter: {error}");
                self.fatal = Some(error.clone());
                return Err(error);
            }
            append_bytes(&out, own.saturating_sub(offset).min(span), &mut mine);
            offset += span;
        }
        Ok(mine)
    }

    /// Every rank's header: rank 0's names the operation, a worker's answers with its own words.
    fn headers(
        &mut self,
        transport: &dyn Transport,
        header: [u64; HEADER_WORDS],
    ) -> Result<Vec<[u64; HEADER_WORDS]>, String> {
        let bytes: Vec<u8> = header.iter().flat_map(|word| word.to_le_bytes()).collect();
        let lens = vec![bytes.len(); self.world];
        let got = self.exchange(transport, &bytes, &lens)?;
        Ok(got
            .iter()
            .map(|bytes| {
                let mut header = [0u64; HEADER_WORDS];
                for (word, chunk) in header.iter_mut().zip(bytes.as_chunks::<8>().0) {
                    *word = u64::from_le_bytes(*chunk);
                }
                header
            })
            .collect())
    }

    /// Whether every rank did its part.
    fn statuses(&mut self, transport: &dyn Transport, ok: bool) -> Result<Vec<bool>, String> {
        let lens = vec![2; self.world];
        let got = self.exchange(transport, &[u8::from(ok), 0], &lens)?;
        Ok(got.iter().map(|bytes| bytes.first() == Some(&1)).collect())
    }

    /// Runs the export `header` names on this rank and gathers every rank's share: the shares,
    /// and the ranks whose export failed (with this rank's own error). When every rank holds
    /// the same bytes only their digests go round, and the shares are this rank's own alone: a
    /// rank whose digest is not this rank's fails the copy.
    fn export(
        &mut self,
        transport: &dyn Transport,
        (device, draft): (&DeviceLayer<'_>, Option<&StatedDraftState>),
        layout: &LaneStateLayout,
        header: [u64; HEADER_WORDS],
    ) -> Result<KeptLanes, String> {
        let [_, lane, a, b, ..] = header.map(|word| usize::try_from(word).unwrap_or(usize::MAX));
        let lens: Vec<usize> = self
            .shares
            .iter()
            .map(|&(row_bytes, point_bytes)| match header[0] {
                OP_ROWS => row_bytes * b,
                _ => point_bytes,
            })
            .collect();
        let own = lens[self.rank];
        let local = match header[0] {
            OP_ROWS => {
                let mut out = vec![0u8; own];
                device
                    .export_lane_rows(layout, lane, a, b, &mut out, draft)
                    .map(|()| out)
            }
            OP_POINT => device
                .export_lane_point(layout, lane, a, draft)
                .and_then(|mut point| {
                    if self.word {
                        point.extend_from_slice(&header[4].to_le_bytes());
                    }
                    if point.len() == own {
                        Ok(point)
                    } else {
                        Err(format!(
                            "lane {lane}'s point at {a} is {} bytes, not {own}",
                            point.len()
                        ))
                    }
                }),
            other => Err(format!("state keep: operation {other} is no export")),
        };
        let (bytes, mut error) = match local {
            Ok(bytes) => (bytes, None),
            Err(error) => (vec![0u8; own], Some(error)),
        };
        if self.single {
            let mine = digest(&bytes).to_le_bytes();
            let digests = self.exchange(transport, &mine, &vec![mine.len(); self.world])?;
            let oks = self.statuses(transport, error.is_none())?;
            if oks.iter().all(|ok| *ok)
                && let Some(rank) = digests.iter().position(|other| other[..] != mine[..])
            {
                error = Some(format!(
                    "rank {rank}'s copy of lane {lane} is not rank {}'s: the ranks do not hold \
                     the same lane state, so the group cannot keep one copy of it",
                    self.rank
                ));
            }
            return Ok((vec![bytes], oks, error));
        }
        let got = self.exchange(transport, &bytes, &lens)?;
        let oks = self.statuses(transport, error.is_none())?;
        Ok((got, oks, error))
    }
}

/// The group's [Keep]: rank 0's, and every rank's wire to it.
pub(super) struct GroupKeep {
    /// Rank 0's; none on a worker.
    keep: Option<Keep>,
    wire: Wire,
    layout: LaneStateLayout,
    page_rows: usize,
}

/// What a scheduler point asks of rank 0's [Keep].
#[derive(Clone, Copy, Debug)]
pub(super) enum KeepCall {
    /// A request ended on the lane ([Keep::parked]).
    Parked(usize),
    /// The lane is about to lose every position past the count ([Keep::overwriting]).
    Overwriting(usize, usize),
    /// A turn's share of the pending job ([Keep::pump]), up to the bytes.
    Pump(usize),
    /// The lane's prompt stands at the position, the last its chunks end at before its fork
    /// ([Keep::fork]).
    Forked(usize, usize),
}

/// A lane as the scheduler hands it to a point ([GroupKeep::call]).
pub(super) struct LaneView<'h> {
    /// The ids whose state the lane holds, position by position.
    pub(super) resident: &'h [u32],
    /// The image spans that start in them.
    pub(super) spans: &'h [ImageSpan],
    /// Where the lane's state can be handed out ([super::kept_point]).
    pub(super) point: Option<usize>,
    /// The lane's word ([LANE_WORD]).
    pub(super) word: usize,
}

/// What rank 0's [Keep] reads a lane through: each copy is the group's, every rank's share
/// gathered to rank 0.
struct GroupSource<'s, 'a> {
    wire: &'s mut Wire,
    transport: &'s dyn Transport,
    device: &'s DeviceLayer<'a>,
    draft: Option<&'s StatedDraftState>,
    layout: &'s LaneStateLayout,
    lane: usize,
    view: LaneView<'s>,
    /// Where the lane's prompt stands when it leaves a state there ([KeepCall::Forked]).
    waypoint: Option<usize>,
}

impl GroupSource<'_, '_> {
    fn copy(&mut self, op: u64, a: usize, b: usize) -> Result<Vec<u8>, BackendError> {
        let failed = |why: String| BackendError::new("state", why);
        let header = [
            op,
            self.lane as u64,
            a as u64,
            b as u64,
            self.view.word as u64,
            0,
        ];
        self.wire.headers(self.transport, header).map_err(failed)?;
        let (got, oks, error) = self
            .wire
            .export(
                self.transport,
                (self.device, self.draft),
                self.layout,
                header,
            )
            .map_err(failed)?;
        if let Some(error) = error {
            return Err(failed(error));
        }
        if let Some(rank) = oks.iter().position(|ok| !ok) {
            return Err(failed(format!(
                "rank {rank} could not copy lane {}'s share out (its log says why)",
                self.lane
            )));
        }
        Ok(got.concat())
    }
}

impl KeptSource for GroupSource<'_, '_> {
    fn named(&self, at: usize) -> Arc<[u32]> {
        Arc::from(state_ids(
            &self.view.resident[..at],
            self.view.spans.iter().copied(),
        ))
    }

    fn state_point(&self) -> Option<usize> {
        self.view.point
    }

    fn waypoint(&self) -> Option<usize> {
        self.waypoint
    }

    fn export_point(&mut self, at: usize) -> Result<Vec<u8>, BackendError> {
        self.copy(OP_POINT, at, 0)
    }

    fn export_rows(
        &mut self,
        first: usize,
        count: usize,
        out: &mut [u8],
    ) -> Result<(), BackendError> {
        let rows = self.copy(OP_ROWS, first, count)?;
        if rows.len() != out.len() {
            return Err(BackendError::new(
                "state",
                format!(
                    "lane {}'s {count} rows are {} bytes over the group, not {}",
                    self.lane,
                    rows.len(),
                    out.len()
                ),
            ));
        }
        out.copy_from_slice(&rows);
        Ok(())
    }
}

/// A 64-bit FNV-1a hash, to compare the ranks' layouts in one word.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

impl GroupKeep {
    /// The group's keep when rank 0 has a state store, the same answer on every rank. Every rank
    /// calls it at the same point; rank 0's `refusal` (what its scheduler cannot hand a store)
    /// and any rank's lane part a store cannot carry refuse the pool on every rank. `lane_word`
    /// ends each point with the lane's word ([LANE_WORD]); `draft`'s own lane state travels with
    /// the lane's ([LaneStateLayout::draft]).
    ///
    /// # Errors
    /// A refusal, or the transport failed.
    pub(super) fn open(
        transport: &dyn Transport,
        device: &DeviceLayer<'_>,
        lanes: usize,
        lane_word: bool,
        draft: Option<&StatedDraftState>,
        refusal: impl FnOnce(&dyn StateStore) -> Option<String>,
    ) -> Result<Option<Self>, String> {
        let (rank, world) = (transport.rank(), transport.world_size());
        let store = if rank == 0 {
            sparkflash_model::state::installed()
        } else {
            None
        };
        let layout = device.lane_state_layout(draft);
        let refused = store.as_deref().and_then(refusal);
        let own_error = match (&layout, &refused) {
            (Err(error), _) => Some(error.clone()),
            (Ok(_), Some(refusal)) => Some(refusal.clone()),
            _ => None,
        };
        let (row_bytes, point_bytes, signature) = layout.as_ref().map_or((0, 0, 0), |layout| {
            let word = if lane_word { LANE_WORD } else { 0 };
            (
                layout.row_bytes,
                layout.point_bytes + word,
                fnv(&layout.signature),
            )
        });
        // 0 refuses, 1 takes the pool, 2 takes it holding the same bytes as every other rank.
        let answer = match (&own_error, &layout) {
            (Some(_), _) => 0,
            (None, Ok(layout)) if layout.replicated => 2,
            (None, _) => 1,
        };
        let mut wire = Wire {
            rank,
            world,
            shares: Vec::new(),
            single: false,
            word: lane_word,
            calls: 0,
            fatal: None,
        };
        let headers = wire.headers(
            transport,
            [
                OP_SETUP,
                u64::from(store.is_some()),
                answer,
                row_bytes as u64,
                point_bytes as u64,
                signature,
            ],
        )?;
        if headers[0][1] == 0 {
            return Ok(None);
        }
        if let Some(bad) = headers.iter().position(|header| header[2] == 0) {
            return Err(match own_error {
                Some(error) => format!("the kv pool cannot keep this scheduler's lanes: {error}"),
                None => format!(
                    "the kv pool cannot keep this scheduler's lanes: rank {bad} refused (its log \
                     says why)"
                ),
            });
        }
        if headers.iter().any(|header| header[5] != headers[0][5]) {
            return Err(
                "the kv pool cannot keep this scheduler's lanes: the ranks lay their lanes out \
                 differently"
                    .to_owned(),
            );
        }
        wire.shares = headers
            .iter()
            .map(|header| (header[3] as usize, header[4] as usize))
            .collect();
        wire.single = headers.iter().all(|header| header[2] == 2)
            && wire.shares.iter().all(|&share| share == wire.shares[0]);
        let layout = layout?;
        let keep = match store {
            Some(store) => {
                let stored = wire.stored();
                let mut signature = format!(
                    "base group of {world}: {}; shares {stored:?}",
                    layout.signature
                );
                if wire.single {
                    signature.push_str("; one copy every rank holds");
                }
                if wire.word {
                    signature.push_str("; each point ends with the lane's decoder start");
                }
                let shape = StateShape {
                    row_bytes: stored.iter().map(|share| share.0).sum(),
                    signature,
                    rows_alone: stored.iter().all(|share| share.1 == 0),
                };
                Some(Keep::new(store, shape, lanes).map_err(|error| error.to_string()))
            }
            None => None,
        };
        let bound = keep.as_ref().is_none_or(Result::is_ok);
        let oks = wire.statuses(transport, bound)?;
        let keep = keep.transpose()?;
        if !oks.iter().all(|ok| *ok) {
            return Err(
                "the kv pool refused this scheduler's state shape (rank 0's log says why)"
                    .to_owned(),
            );
        }
        if rank == 0 {
            crate::device_link::state_word(
                lane_word.then(|| (wire.stored()[0].1, super::decoder_warm())),
            );
        }
        Ok(Some(Self {
            keep,
            wire,
            layout,
            page_rows: STATE_PAGE_TOKENS,
        }))
    }

    /// Backs lane `lane`, which holds nothing, for a state of `at` positions
    /// ([DeviceLayer::back_state]); false when the budget cannot.
    ///
    /// # Errors
    /// A driver failure.
    pub(super) fn back(
        &self,
        device: &mut DeviceLayer<'_>,
        lane: usize,
        at: usize,
    ) -> Result<bool, String> {
        device.back_state(&self.layout, lane, at)
    }

    /// Rank 0's keep.
    pub(super) fn keep(&self) -> Option<&Keep> {
        self.keep.as_ref()
    }

    pub(super) fn keep_mut(&mut self) -> Option<&mut Keep> {
        self.keep.as_mut()
    }

    /// Whether the drafter keeps rows of a lane beside it ([LaneStateLayout::draft]).
    pub(super) fn drafts_beside(&self) -> bool {
        self.layout.draft().is_some()
    }

    /// Runs `call` on rank 0's keep, every rank answering its copies: rank 0 reads the lane
    /// `lane_of` shows it ([KeptSource]), the one a [KeepCall::Pump] moves among them; a worker
    /// follows rank 0's headers until it ends the point.
    ///
    /// # Errors
    /// The transport failed: the group cannot go on.
    pub(super) fn call<'h>(
        &mut self,
        transport: &dyn Transport,
        (device, draft): (&DeviceLayer<'_>, Option<&StatedDraftState>),
        call: KeepCall,
        lane_of: impl Fn(usize) -> LaneView<'h>,
    ) -> Result<(), String> {
        let Self {
            keep, wire, layout, ..
        } = self;
        let Some(keep) = keep.as_mut() else {
            return Self::follow(wire, transport, (device, draft), layout);
        };
        let lane = match call {
            KeepCall::Parked(lane) | KeepCall::Overwriting(lane, _) | KeepCall::Forked(lane, _) => {
                Some(lane)
            }
            KeepCall::Pump(_) => keep.pumped(),
        };
        if let Some(lane) = lane {
            let mut source = GroupSource {
                wire: &mut *wire,
                transport,
                device,
                draft,
                layout,
                lane,
                view: lane_of(lane),
                waypoint: match call {
                    KeepCall::Forked(_, at) => Some(at),
                    _ => None,
                },
            };
            match call {
                KeepCall::Parked(_) => keep.parked(lane, &mut source),
                KeepCall::Overwriting(_, at) => keep.overwriting(lane, &mut source, at),
                KeepCall::Pump(budget) => keep.pump(lane, Some(&mut source), budget),
                KeepCall::Forked(_, at) => keep.fork(lane, &mut source, at),
            }
        }
        if let Some(fatal) = wire.fatal.take() {
            return Err(fatal);
        }
        wire.headers(transport, [OP_DONE, 0, 0, 0, 0, 0])?;
        Ok(())
    }

    /// A worker's side of a point: rank 0's copies, answered, until it ends the point.
    fn follow(
        wire: &mut Wire,
        transport: &dyn Transport,
        device: (&DeviceLayer<'_>, Option<&StatedDraftState>),
        layout: &LaneStateLayout,
    ) -> Result<(), String> {
        loop {
            let header = wire.headers(transport, [0; HEADER_WORDS])?[0];
            match header[0] {
                OP_DONE => return Ok(()),
                OP_ROWS | OP_POINT => {
                    let (_, _, error) = wire.export(transport, device, layout, header)?;
                    if let Some(error) = error {
                        eprintln!(
                            "sparkflash state: rank {} could not copy lane {}'s share out: {error}",
                            wire.rank, header[1]
                        );
                    }
                }
                other => {
                    return Err(format!(
                        "state keep: rank 0 sent operation {other} where a worker follows its \
                         keep: the ranks stand at different points"
                    ));
                }
            }
        }
    }

    /// Lane `lane` takes up the state of its prompt's first `at` positions, on every rank at
    /// the same placement: rank 0 holds the `image` and hands each worker its share. With lane
    /// words, rank 0 first asks `resumes` whether the scheduler resumes at `at` over the state's
    /// word, and a state it would not resume at is not taken. The state's word (0 without lane
    /// words) when every rank took it; otherwise None, and the lane holds nothing the scheduler
    /// may resume.
    ///
    /// # Errors
    /// The transport failed, or the ranks stand at different placements.
    pub(super) fn import(
        &mut self,
        transport: &dyn Transport,
        (device, draft): (&mut DeviceLayer<'_>, Option<&StatedDraftState>),
        lane: usize,
        at: usize,
        image: Option<&StateImage>,
        resumes: impl Fn(usize) -> Result<(), String>,
    ) -> Result<Option<usize>, String> {
        let wire = &mut self.wire;
        let page_rows = self.page_rows;
        let total: usize = wire.stored().iter().map(|share| share.0).sum();
        let points: usize = wire.stored().iter().map(|share| share.1).sum();
        let whole = at / page_rows * page_rows;
        let tail = at - whole;
        let valid = image.is_some_and(|image| {
            image.position == at
                && image.pages.len() == whole * total
                && image.partial.len() == tail * total
                && image.point.len() == points
        });
        if self.keep.is_some() && image.is_some() && !valid {
            eprintln!(
                "sparkflash state: lane {lane} refused a state of {at} positions whose bytes do \
                 not match this group's layout"
            );
        }
        // The word ends rank 0's share of the point, the first stored one.
        let word = image
            .filter(|_| valid && wire.word)
            .and_then(|image| image.point.get(..wire.stored()[0].1))
            .map_or(0, lane_word);
        let valid = valid
            && match resumes(word) {
                Ok(()) => true,
                Err(why) => {
                    if self.keep.is_some() {
                        eprintln!(
                            "sparkflash state: lane {lane} left a state of {at} positions: {why}"
                        );
                    }
                    false
                }
            };
        let header = [OP_IMPORT, lane as u64, at as u64, u64::from(valid), 0, 0];
        let headers = wire.headers(transport, header)?;
        let sent = headers[0];
        if sent[0] != OP_IMPORT || sent[1] != lane as u64 || sent[2] != at as u64 {
            return Err(format!(
                "state keep: rank 0 sent {sent:?} where lane {lane} takes {at} positions: the \
                 ranks stand at different placements"
            ));
        }
        if sent[3] == 0 {
            return Ok(None);
        }
        // Rank 0 cuts each stored share out of the image: every page, then the tail's rows, then
        // the point, each the stored shares one after another.
        let started = Instant::now();
        let shares: Vec<Vec<u8>> = match image.filter(|_| wire.rank == 0) {
            Some(image) => {
                let mut row_offset = 0;
                let mut point_offset = 0;
                wire.stored()
                    .iter()
                    .map(|&(row_bytes, point_bytes)| {
                        let mut share = Vec::with_capacity(at * row_bytes + point_bytes);
                        for page in image.pages.chunks_exact(page_rows * total) {
                            let from = page_rows * row_offset;
                            share.extend_from_slice(&page[from..from + page_rows * row_bytes]);
                        }
                        let from = tail * row_offset;
                        share.extend_from_slice(&image.partial[from..from + tail * row_bytes]);
                        share.extend_from_slice(
                            &image.point[point_offset..point_offset + point_bytes],
                        );
                        row_offset += row_bytes;
                        point_offset += point_bytes;
                        share
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        let cut = started.elapsed();
        let lens: Vec<usize> = (0..wire.world)
            .map(|rank| {
                let (row_bytes, point_bytes) = wire.stored()[wire.stored_of(rank)];
                at * row_bytes + point_bytes
            })
            .collect();
        let handing: Vec<&[u8]> = if shares.is_empty() {
            Vec::new()
        } else {
            (0..wire.world)
                .map(|rank| shares[wire.stored_of(rank)].as_slice())
                .collect()
        };
        let mine = wire.scatter(transport, &handing, &lens)?;
        drop(handing);
        drop(shares);
        let handed = started.elapsed();
        let (row_bytes, _) = wire.stored()[wire.stored_of(wire.rank)];
        let (pages, rest) = mine.split_at(whole * row_bytes);
        let (partial, point) = rest.split_at(tail * row_bytes);
        let (point, word) = if wire.word {
            let device_bytes = point.len().saturating_sub(LANE_WORD);
            (&point[..device_bytes], lane_word(point))
        } else {
            (point, 0)
        };
        let taken = match device.import_lane(
            &self.layout,
            lane,
            at,
            page_rows,
            pages,
            partial,
            point,
            draft,
        ) {
            Ok(taken) => taken,
            Err(error) => {
                eprintln!(
                    "sparkflash state: rank {} lane {lane} could not take {at} positions: {error}",
                    wire.rank
                );
                false
            }
        };
        let own = started.elapsed();
        let oks = wire.statuses(transport, taken)?;
        if wire.rank == 0 {
            let seconds = |at: std::time::Duration| at.as_secs_f64();
            eprintln!(
                "sparkflash state: lane {lane} took {at} positions ({:.1} MiB over {} ranks): cut \
                 in {:.2} s, handed out by {:.2} s, rank 0's taken by {:.2} s, every rank's by \
                 {:.2} s",
                lens.iter().sum::<usize>() as f64 / f64::from(1u32 << 20),
                wire.world,
                seconds(cut),
                seconds(handed),
                seconds(own),
                seconds(started.elapsed()),
            );
        }
        if wire.rank == 0
            && let Some(rank) = oks.iter().position(|ok| !ok)
        {
            eprintln!(
                "sparkflash state: rank {rank} could not take lane {lane}'s {at} positions: the \
                 prompt is forwarded from its start"
            );
        }
        Ok(oks.iter().all(|ok| *ok).then_some(word))
    }
}

/// The lane's word that ends `point` ([LANE_WORD]); 0 for a point too short to hold one.
fn lane_word(point: &[u8]) -> usize {
    point
        .len()
        .checked_sub(LANE_WORD)
        .and_then(|from| point[from..].try_into().ok())
        .map_or(0, |word: [u8; LANE_WORD]| {
            usize::try_from(u64::from_le_bytes(word)).unwrap_or(usize::MAX)
        })
}

/// A gathered export: each rank's share of the lane set, which ranks' exports failed, and this
/// rank's own error when its export was the one that failed.
type KeptLanes = (Vec<Vec<u8>>, Vec<bool>, Option<String>);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lane_word_ends_its_point() {
        let mut point = vec![7u8; 13];
        point.extend_from_slice(&4321u64.to_le_bytes());
        assert_eq!(lane_word(&point), 4321);
        assert_eq!(lane_word(&4321u64.to_le_bytes()), 4321);
        assert_eq!(lane_word(&point[..LANE_WORD - 1]), 0);
    }

    #[test]
    fn a_digest_tells_bytes_and_lengths_apart() {
        let bytes: Vec<u8> = (0..23u8).collect();
        assert_eq!(digest(&bytes), digest(&bytes.clone()));
        let mut other = bytes.clone();
        other[20] ^= 1;
        assert_ne!(digest(&bytes), digest(&other));
        assert_ne!(digest(&[0; 8]), digest(&[0; 16]));
        assert_ne!(digest(&[]), digest(&[0]));
    }

    #[test]
    fn bytes_go_through_words_and_back() {
        let bytes = [1u8, 2, 3, 4, 5];
        let words = to_words(&bytes, 4);
        assert_eq!(words, [0x0201, 0x0403, 0x0005, 0]);
        let mut back = Vec::new();
        append_bytes(&words, 5, &mut back);
        assert_eq!(back, bytes);
    }

    /// The rank's own bytes for [a_gather_hands_every_rank_every_share]: odd lengths, one past
    /// several chunks, one empty.
    fn share(rank: usize, len: usize) -> Vec<u8> {
        (0..len).map(|at| (at * 7 + rank * 31) as u8).collect()
    }

    #[test]
    fn a_gather_hands_every_rank_every_share() {
        use sparkflash_comm::transport::{LoopbackCluster, LoopbackConfig};
        let chunk = chunk_bytes(4);
        let lens = [2 * chunk + 3, 0, 5, chunk];
        let cluster = LoopbackCluster::new(LoopbackConfig {
            world_size: lens.len(),
            ..LoopbackConfig::default()
        })
        .expect("cluster");
        std::thread::scope(|scope| {
            for rank in 0..lens.len() {
                let transport = cluster.handle(rank).expect("handle");
                scope.spawn(move || {
                    let mut wire = Wire {
                        rank,
                        world: lens.len(),
                        shares: Vec::new(),
                        single: false,
                        word: false,
                        calls: 0,
                        fatal: None,
                    };
                    let got = wire
                        .exchange(&transport, &share(rank, lens[rank]), &lens)
                        .expect("exchange");
                    for (from, bytes) in got.iter().enumerate() {
                        assert_eq!(*bytes, share(from, lens[from]), "rank {rank} from {from}");
                    }
                    // Three chunks, then the status round: every rank counts the same calls.
                    assert_eq!(
                        wire.statuses(&transport, rank != 1).expect("statuses"),
                        [true, false, true, true]
                    );
                    assert_eq!(wire.calls, 4);
                });
            }
        });
    }

    #[test]
    fn a_scatter_hands_each_rank_its_own_share_alone() {
        use sparkflash_comm::transport::{LoopbackCluster, LoopbackConfig};
        let chunk = sparkflash_comm::ROCENANTE_MAX_BYTES;
        let lens = [chunk + 1, 2 * chunk + 3, 0, 5];
        let cluster = LoopbackCluster::new(LoopbackConfig {
            world_size: lens.len(),
            ..LoopbackConfig::default()
        })
        .expect("cluster");
        let shares: Vec<Vec<u8>> = (0..lens.len())
            .map(|rank| share(rank, lens[rank]))
            .collect();
        std::thread::scope(|scope| {
            for rank in 0..lens.len() {
                let transport = cluster.handle(rank).expect("handle");
                let all: Vec<&[u8]> = shares.iter().map(Vec::as_slice).collect();
                let held = if rank == 0 { all } else { Vec::new() };
                scope.spawn(move || {
                    let mut wire = Wire {
                        rank,
                        world: lens.len(),
                        shares: Vec::new(),
                        single: false,
                        word: false,
                        calls: 0,
                        fatal: None,
                    };
                    let mine = wire.scatter(&transport, &held, &lens).expect("scatter");
                    assert_eq!(mine, share(rank, lens[rank]), "rank {rank}");
                    // The longest share's three chunks, the same calls on every rank.
                    assert_eq!(wire.calls, 3);
                });
            }
        });
        // Rank 0 sent each worker its chunks' words and nothing came back: three rounds of three
        // frames of the chunk's words.
        let ledger = cluster.rail_ledger();
        let words = |span: usize| span.div_ceil(2) as u64 * 2;
        assert_eq!(ledger.total_bytes(), 3 * (2 * words(chunk) + words(3)));
    }
}
