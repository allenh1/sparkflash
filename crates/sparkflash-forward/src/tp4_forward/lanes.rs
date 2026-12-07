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

//! Per-sequence device state for serving several sequences at once: "lanes".
//!
//! A lane is one sequence's position-addressed history: every layer's window ring, the kv-source
//! owners' compressor rings, compressed stores and index keys, and the drafter stages' rings. The
//! lanes are `count` strides of one layout in one virtual reservation, each part laid out exactly
//! as the single sequence's allocation was, so a kernel addresses a lane's state as it addressed
//! the one sequence's: only the base pointers change ([`DeviceLayer::select_lane`]).
//!
//! Physical memory backs a lane lazily, in granularity chunks (2 MiB on GB10), over the prefix of
//! each part a sequence of that many positions touches ([`Lanes::ensure`]); a lane given up returns
//! its chunks to a pool ([`Lanes::release`]). Every stage reads a part only below the rows its
//! position reached (the window ring at or below the position, the store and index keys below the
//! compressed count, the drafter ring below its block), so the unbacked tail is never read.
//!
//! The window rings (every layer's and the drafter stages') are position-addressed but read only
//! the last window of rows, so a long sequence gives their old rows back as it grows
//! ([`Lanes::slide`]): a lane keeps [`SLIDE_KEEP`] rows behind its position, and a 1M-token
//! sequence holds its compressed stores and index keys plus a few chunks of each window ring.

use super::*;
use sparkflash_kernels::checkpoint::Checkpoint;
use sparkflash_kernels::lane_memory::{ChunkPool, LaneShape, LaneSpan, Layout};

use super::stated_draft::StatedDraftState;

/// The physical memory every lane's chunks may hold together until setup is done and
/// [DeviceLayer::size_lanes] sizes the budget to the node's memory (runtime.lane_memory_mb,
/// SPARKFLASH_LANE_MEMORY_MB, names a fixed one instead). The warm-up's sequences map well under
/// it.
const PROVISIONAL_BUDGET_BYTES: usize = 24 << 30;
/// The all-gather sequence number of [DeviceLayer::size_lanes]'s exchange.
const LANE_BUDGET_SEQ: u64 = u64::MAX - 0x21_0000;
/// [`Lanes::ensure`] backs rows in steps of this many, so a decode step rarely maps anything.
const ROW_QUANTUM: usize = 2048;
/// The window ring rows a lane keeps behind its position: the window (128 rows) and the verify
/// rewinds read far less, and a request resuming the lane's prefix may start this far back.
pub(super) const SLIDE_KEEP: usize = 16384;
/// The rows a lane's floor advances by at a time, so a slide (which waits for the device) is rare.
pub(super) const SLIDE_STEP: usize = 4096;

/// The rows a tight floor advances by at a time ([`Lanes::window_floor`]): a slide waits for the
/// device, once a thousand positions.
const TIGHT_STEP: usize = 1024;
/// The reply rows a sequence's promise counts past its prompt ([`Lanes::promised_chunks`]).
const PROMISED_REPLY_ROWS: usize = 4096;

/// The window floor of a lane at position `pos`: [`SLIDE_KEEP`] rows behind it, in [`SLIDE_STEP`]
/// steps.
pub(super) fn slide_floor(pos: usize) -> usize {
    pos.saturating_sub(SLIDE_KEEP) / SLIDE_STEP * SLIDE_STEP
}

/// The window floor of a lane at position `pos` that resumes only at `point` or at `pos`: `keep`
/// rows behind the earlier one, in [`TIGHT_STEP`] steps. A point more than [`SLIDE_KEEP`] rows
/// behind the position is no longer kept.
fn tight_floor(pos: usize, point: Option<usize>, keep: usize) -> usize {
    let anchor = point
        .filter(|&at| at <= pos && pos - at <= SLIDE_KEEP)
        .unwrap_or(pos);
    anchor.saturating_sub(keep) / TIGHT_STEP * TIGHT_STEP
}

/// Reserves one absorbed MLA block's lane regions in [ABSORBED_REGIONS]'s order:
/// `[latent, scales, index_keys, index_gates, pooled_keys]`.
pub(super) fn plan_absorbed_regions(
    layout: &mut Layout,
    max_positions: usize,
    plan: super::stated::AbsorbedRegionPlan,
) -> [Option<usize>; ABSORBED_REGIONS] {
    let latent = Some(layout.part(
        max_positions * plan.latent_row_bytes,
        plan.latent_row_bytes,
        0,
    ));
    let scales = plan
        .scale_row_bytes
        .map(|row| layout.part(max_positions * row, row, 0));
    let [keys, gates, pooled] = match plan.indexer {
        Some((key_row, pool)) => {
            let keys_off = layout.reserve(max_positions * key_row);
            layout.window(keys_off, max_positions * key_row, key_row);
            let gates_off = layout.reserve(max_positions * key_row);
            layout.window(gates_off, max_positions * key_row, key_row);
            let pooled_off = layout.part(
                max_positions.div_ceil(pool) * key_row,
                key_row.div_ceil(pool),
                0,
            );
            [Some(keys_off), Some(gates_off), Some(pooled_off)]
        }
        None => [None, None, None],
    };
    [latent, scales, keys, gates, pooled]
}

/// Where each part of a lane starts, relative to the lane's base.
#[derive(Clone, Debug)]
struct Offsets {
    kv_ring: usize,
    wkv: usize,
    wgate: usize,
    store_codes: usize,
    store_scales: usize,
    index_keys: usize,
    /// The index keys' bytes over every owner (each owner's region the same length).
    index_key_span: usize,
    /// Each drafter stage's (codes, scales) ring.
    draft: Vec<(usize, usize)>,
    /// Per layer, a grouped-query block's BF16 (keys, values) cache, position-addressed; `None`
    /// at every other block.
    grouped: Vec<Option<(usize, usize)>>,
    /// Per layer, a sparse grouped-query block's BF16 index-key cache, position-addressed; `None`
    /// at every other block.
    grouped_index: Vec<Option<usize>>,
    /// Per layer, a Gated DeltaNet block's (conv history, state), each touched whole; `None` at
    /// every other block.
    recurrent: Vec<Option<(usize, usize)>>,
    /// Per layer, a PLE layer's convolution history (doc 09 P), touched whole; `None` at every
    /// other layer. It rides the recurrent regions: the checkpoint, a verify's snapshots and a
    /// rewind keep it with the blocks' state.
    ple: Vec<Option<usize>>,
    /// Per layer, a stated absorbed MLA block's regions ([ABSORBED_REGIONS]), position-addressed;
    /// `None` at every other block, and `None` inside the array for regions a mode or shared
    /// indexer does not carry (E4M3 scales in f32 mode; indexer caches on shared-indexer layers).
    absorbed: Vec<Option<[Option<usize>; ABSORBED_REGIONS]>>,
    /// Per layer, a relative-attention block's regions ([RELATIVE_REGIONS]): its BF16 key and
    /// value caches, position-addressed, then its four convolution histories (the keys', the
    /// values' and the two sublayer outputs'), touched whole; `None` at every other block. The
    /// histories ride the recurrent regions after the PLE layers': the checkpoint and a rewind
    /// keep them.
    relative: Vec<Option<[usize; RELATIVE_REGIONS]>>,
    /// A DFlare drafter's regions ([DflareOffsets]), when the run drafts with one.
    dflare: Option<DflareOffsets>,
    /// What a state store carries of the absorbed and relative blocks ([KeptBlocks]).
    kept: KeptBlocks,
}

/// The absorbed MLA and relative-attention regions as a state store reads them
/// ([Lanes::state_layout]), from the plans that laid them out.
#[derive(Clone, Debug, Default)]
struct KeptBlocks {
    /// The absorbed blocks' latent caches and their block scales: a row a position, the same
    /// bytes on every rank (one latent a position, written from the same rows).
    absorbed_rows: Vec<usize>,
    /// The absorbed blocks' pooled keys: `(offset, bytes a pooled row, positions a pooled row)`.
    absorbed_pooled: Vec<(usize, usize, usize)>,
    /// The absorbed blocks' raw indexer keys and gates: read only while a pool is open, and a
    /// state goes and comes only where none is ([DeviceLayer::resume_step] counts the pool),
    /// so they stay behind.
    absorbed_open: Vec<usize>,
    /// The relative blocks' position-addressed parts: a full layer's key and value caches and
    /// every kv head's key tables, the rank's heads' rows.
    relative_rows: Vec<usize>,
    /// The window rings, a relative block's or a sliding grouped-query block's, the rank's heads'
    /// rows: a point carries the window's rows behind it.
    windows: Vec<usize>,
}

/// A DFlare drafter's lane regions (doc 09 Inkling D): each layer's (keys, values) ring and
/// whether it is a whole-context one (position-addressed, backed as the lane grows) or a window's
/// (touched whole, riding the checkpoint), then the feature rows (touched whole, riding it too).
#[derive(Clone, Debug)]
struct DflareOffsets {
    rings: Vec<(usize, usize, bool)>,
    features: usize,
}

/// A relative-attention block's lane regions: the key and value caches, then the key, value,
/// attention-output and FFN-output convolution histories, then a full layer's key gains and value
/// scales under the fast walks ([sparkflash_ops::relative_walk::KeyTables], each kv head's
/// positions a part of their own; the base offset on a layer that keeps none).
pub(super) const RELATIVE_REGIONS: usize = 8;

/// A stated absorbed MLA block's lane regions, in the bodies' order: the latent cache and its
/// block scales ([sparkflash_ops::roles::AbsorbedMla]), then the pooled indexer's keys, gates and
/// pooled keys ([sparkflash_ops::roles::PooledIndexer]).
pub(super) const ABSORBED_REGIONS: usize = 5;

/// One lane's device pointers, as the DeviceLayer fields hold them.
#[derive(Clone, Debug)]
pub(super) struct LanePointers {
    pub(super) kv_ring: u64,
    pub(super) wkv: u64,
    pub(super) wgate: u64,
    pub(super) store_codes: u64,
    pub(super) store_scales: u64,
    pub(super) index_keys: u64,
    pub(super) draft: Vec<(u64, u64)>,
    pub(super) grouped: Vec<Option<(u64, u64)>>,
    pub(super) grouped_index: Vec<Option<u64>>,
    pub(super) recurrent: Vec<Option<(u64, u64)>>,
    pub(super) ple: Vec<Option<u64>>,
    pub(super) absorbed: Vec<Option<[u64; ABSORBED_REGIONS]>>,
    pub(super) relative: Vec<Option<[u64; RELATIVE_REGIONS]>>,
    pub(super) dflare: Option<super::stated_dflare::DflareLanePointers>,
}

/// What a lane hands a state store on this rank ([Lanes::state_layout]): its positional parts,
/// each `(offset from the lane's base, bytes a row, positions a row)`, a position's rows being
/// each part's row in this order (a compressed store's index keys hold one row a group of
/// positions), then a point: the checkpoint's packed recurrent state and the window rings' rows
/// a resume reads behind it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LaneStateLayout {
    parts: Vec<(usize, usize, usize)>,
    /// The bytes one position's rows take, over every part.
    pub(super) row_bytes: usize,
    /// The bytes of the point: the checkpoint's and the window rows'.
    pub(super) point_bytes: usize,
    /// The bytes of the recurrent state at a point ([Checkpoint::read]); 0 for a stack with no
    /// recurrent block.
    checkpoint_bytes: usize,
    /// The sliding window rings' `(offset, bytes a position)`: the point carries each one's last
    /// `recent_rows` rows before it, rows below position 0 as zeros.
    recent: Vec<(usize, usize)>,
    recent_rows: usize,
    /// The positions a point and the rows' first position and count are a multiple of: what
    /// stays behind (the compressor rings, a group's open rows) is not read past one.
    step: usize,
    /// Whether every rank holds the same bytes: the parts are the packed window rings and the
    /// compressed stores, which every rank writes from the same rows (one latent a position),
    /// and nothing a rank's heads or recurrent state shard.
    pub(super) replicated: bool,
    /// The parts and the checkpoint's regions, spelled out.
    pub(super) signature: String,
    /// What the drafter keeps of a lane beside it ([DraftKept]): its rows follow the lane's in
    /// each run of positions, its point follows the lane's.
    draft: Option<DraftKept>,
}

/// A drafter's own state of a lane that travels with the lane's ([LaneStateLayout::draft]):
/// its parts, each `(bytes a row, positions a row)`, and the bytes of its point. Every rank
/// holds the same bytes of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DraftKept {
    pub(super) parts: Vec<(usize, usize)>,
    pub(super) point_bytes: usize,
    /// The drafter, for the layout's signature.
    pub(super) name: &'static str,
}

impl DraftKept {
    /// The bytes one position's rows take, over every part.
    pub(super) fn row_bytes(&self) -> usize {
        self.parts.iter().map(|&(row, per)| row / per).sum()
    }
}

impl LaneStateLayout {
    /// The window rows a point carries, over every ring.
    fn recent_bytes(&self) -> usize {
        self.recent_rows * self.recent.iter().map(|&(_, row)| row).sum::<usize>()
    }

    /// The bytes one position's rows take in the lane's own parts, before the drafter's.
    fn lane_row_bytes(&self) -> usize {
        self.row_bytes - self.draft.as_ref().map_or(0, DraftKept::row_bytes)
    }

    /// The drafter's share, when it keeps one.
    pub(super) fn draft(&self) -> Option<&DraftKept> {
        self.draft.as_ref()
    }

    /// Adds the drafter's share ([DraftKept]): its rows to every position's, its point to the
    /// point. Every rank holds the same bytes of it, so the layout's sharing stands.
    fn with_draft(mut self, kept: DraftKept) -> Self {
        self.row_bytes += kept.row_bytes();
        self.point_bytes += kept.point_bytes;
        self.signature.push_str(&format!(
            "; {} rows {:?} point {}",
            kept.name, kept.parts, kept.point_bytes
        ));
        self.draft = Some(kept);
        self
    }

    /// Why positions `[first, first + count)` cannot go a row at a time, if they cannot.
    fn misaligned(&self, first: usize, count: usize) -> Option<String> {
        let drafted = self.draft.iter().flat_map(|kept| &kept.parts);
        let per = self
            .parts
            .iter()
            .map(|&(_, _, per)| per)
            .chain(drafted.map(|&(_, per)| per))
            .fold(self.step, |step, per| step.max(per));
        (!first.is_multiple_of(per) || !count.is_multiple_of(per)).then(|| {
            format!(
                "lanes: positions {first}..{} do not start and end on a multiple of {per}",
                first + count
            )
        })
    }
}

/// What [Lanes::state_layout] reads of the lanes: the layout's regions and where its parts
/// start, the checkpoint's regions when the stack keeps one, and the window rows a resume reads.
struct KeptShape<'a> {
    regions: &'a [sparkflash_kernels::lane_memory::Region],
    offsets: &'a Offsets,
    checkpoint_sizes: Option<&'a [usize]>,
    window_need: usize,
}

/// [Lanes::state_layout] over `shape`.
fn kept_layout(
    shape: KeptShape<'_>,
    owner_ratios: &[usize],
    step: usize,
) -> Result<LaneStateLayout, String> {
    let o = shape.offsets;
    let mut carried: Vec<usize> = Vec::new();
    for (keys, values) in o.grouped.iter().flatten() {
        carried.extend([*keys, *values]);
    }
    carried.extend(o.grouped_index.iter().flatten());
    if let Some(dflare) = &o.dflare {
        for &(keys, values, whole) in &dflare.rings {
            if whole {
                carried.extend([keys, values]);
            }
        }
    }
    let drafted: Vec<usize> = o
        .draft
        .iter()
        .flat_map(|&(codes, scales)| [codes, scales])
        .collect();
    let named = |offset: usize| -> &'static str {
        if o.absorbed
            .iter()
            .flatten()
            .any(|regions| regions.contains(&Some(offset)))
        {
            "an absorbed MLA block's latent or indexer cache"
        } else if o
            .relative
            .iter()
            .flatten()
            .any(|regions| regions.contains(&offset))
        {
            "a relative-attention block's cache or key tables"
        } else if offset < o.wkv {
            "a layer's packed window ring"
        } else {
            "a part this layout does not name"
        }
    };
    let stores = o.store_codes..o.index_keys;
    let keys = o.index_keys..o.index_keys + o.index_key_span;
    let kept = &o.kept;
    let mut parts = Vec::new();
    let mut recent = Vec::new();
    let mut rings_left = false;
    let mut sharded = false;
    for region in shape.regions.iter().filter(|region| region.len > 0) {
        if region.state || drafted.contains(&region.offset) {
            continue;
        }
        if (region.row_bytes == 0 && (region.offset == o.wkv || region.offset == o.wgate))
            || kept.absorbed_open.contains(&region.offset)
        {
            rings_left = true;
            continue;
        }
        if region.slides
            && region.row_bytes > 0
            && (region.offset < o.wkv || kept.windows.contains(&region.offset))
        {
            sharded |= kept.windows.contains(&region.offset);
            recent.push((region.offset, region.row_bytes));
            continue;
        }
        if let Some(&(offset, row, pool)) = kept
            .absorbed_pooled
            .iter()
            .find(|&&(offset, ..)| offset == region.offset)
        {
            if pool == 0 || row % pool != 0 {
                return Err(format!(
                    "an absorbed block's pooled keys at offset {offset} keep {row} bytes a \
                     pool of {pool} positions, not a whole number of bytes a position"
                ));
            }
            parts.push((offset, row, pool));
            continue;
        }
        let per = if keys.contains(&region.offset) {
            let owner = (region.offset - o.index_keys) / region.len;
            match owner_ratios.get(owner) {
                Some(&ratio) if ratio > 0 && region.row_bytes % ratio == 0 => ratio,
                ratio => {
                    return Err(format!(
                        "index keys of owner {owner} of {} at offset {} keep {} bytes a row \
                         at compress ratio {ratio:?}",
                        owner_ratios.len(),
                        region.offset,
                        region.row_bytes
                    ));
                }
            }
        } else if stores.contains(&region.offset) || kept.absorbed_rows.contains(&region.offset) {
            1
        } else if carried.contains(&region.offset) || kept.relative_rows.contains(&region.offset) {
            sharded = true;
            1
        } else {
            return Err(format!(
                "a lane keeps {} at offset {}, which a state store cannot carry a position at \
                 a time",
                named(region.offset),
                region.offset
            ));
        };
        if region.row_bytes == 0 || region.slides {
            return Err(format!(
                "the lane part at offset {} is not addressed a position a row",
                region.offset
            ));
        }
        parts.push((region.offset, region.row_bytes, per));
    }
    let checkpoint_bytes: usize = shape.checkpoint_sizes.map_or(0, |sizes| sizes.iter().sum());
    let recent_rows = if recent.is_empty() {
        0
    } else {
        shape.window_need
    };
    let step = if rings_left { step.max(1) } else { 1 };
    let mut signature = format!(
        "parts {:?} checkpoint {:?}",
        parts.iter().map(|&(_, row, _)| row).collect::<Vec<_>>(),
        shape.checkpoint_sizes.unwrap_or(&[])
    );
    // A stack whose parts all go a row a position, with no window ring and no ring left
    // behind, keeps the signature it had before those could go.
    if step > 1 || !recent.is_empty() || parts.iter().any(|&(_, _, per)| per > 1) {
        signature.push_str(&format!(
            "; positions a row {:?}; window rows {recent_rows} of {:?}; step {step}",
            parts.iter().map(|&(_, _, per)| per).collect::<Vec<_>>(),
            recent.iter().map(|&(_, row)| row).collect::<Vec<_>>()
        ));
    }
    let mut layout = LaneStateLayout {
        row_bytes: parts.iter().map(|&(_, row, per)| row / per).sum(),
        point_bytes: 0,
        checkpoint_bytes,
        replicated: !sharded && checkpoint_bytes == 0 && (!parts.is_empty() || !recent.is_empty()),
        recent,
        recent_rows,
        step,
        signature,
        parts,
        draft: None,
    };
    layout.point_bytes = checkpoint_bytes + layout.recent_bytes();
    Ok(layout)
}

/// The host counters of a lane's device state, swapped in and out with its pointers.
#[derive(Clone, Debug, Default)]
pub(super) struct LaneHost {
    pub(super) positions_begun: usize,
    pub(super) appended_rows: Vec<usize>,
}

/// One sequence's rows in a rows step that serves several: step rows `row0..row0 + n` are
/// positions `p0..p0 + n` of lane `lane`. A step's segments are in row order and tile its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Seg {
    pub(super) lane: usize,
    pub(super) p0: usize,
    pub(super) n: usize,
    pub(super) row0: usize,
}

/// The lane of the implicit segment of a single-sequence step: no lane is selected for it.
pub(super) const NO_LANE: usize = usize::MAX;

/// The most images a lane's multimodal rotary table holds: the API's limit on a request's
/// images (`sparkflash_api::vision::MAX_IMAGES`).
pub(super) const ROTARY_IMAGES: usize = 600;

/// A lane's multimodal rotary table's bytes: [ROTARY_IMAGES] entries of
/// [sparkflash_ops::calls::MROPE_WORDS] `u32`.
const ROTARY_TABLE_BYTES: usize = ROTARY_IMAGES * sparkflash_ops::calls::MROPE_WORDS * 4;

/// The geometry [`DeviceLayer::attach_lanes`] lays a lane out from.
pub(super) struct LaneGeometry {
    pub(super) count: usize,
    /// The drafter stage rings' rows (DraftState's `ring_rows`), or 0 without a drafter.
    pub(super) draft_ring_rows: usize,
    /// The most rows one step uploads Engram entries for: the Engram arena is indexed by step row
    /// from here on, with this many rows per slot.
    pub(super) engram_rows: usize,
    /// A DFlare drafter's lane memory, when the run drafts with one.
    pub(super) dflare: Option<super::stated_dflare::DflareLaneNeeds>,
}

/// Every lane's state: the reservation, the layout and the chunk pool ([sparkflash_kernels::
/// lane_memory] holds the backing every lane arm shares).
pub(super) struct Lanes<'a> {
    cuda: &'a Cuda,
    base: u64,
    shape: LaneShape,
    offsets: Offsets,
    /// Per lane, its span of the reservation and the chunks behind it.
    spans: Vec<LaneSpan>,
    pool: ChunkPool,
    pub(super) host: Vec<LaneHost>,
    /// The lane whose pointers and counters the DeviceLayer holds.
    pub(super) selected: usize,
    /// Per lane, its recurrent regions' rewind point in the lane's checkpoint arena; empty when
    /// the stack has no recurrent block.
    checkpoints: Vec<Checkpoint>,
    /// The recurrent regions' bytes, in the checkpoint's order.
    recurrent_sizes: Vec<usize>,
    /// The checkpoint's regions' bytes: the recurrent regions', then a DFlare drafter's window
    /// rings and feature rows ([Self::checkpoint_live]).
    checkpoint_sizes: Vec<usize>,
    /// The window ring rows a lane keeps behind its resume point when the stack resumes only at
    /// a saved or live point and every window ring is a relative layer's ([Self::window_floor]);
    /// None keeps [`SLIDE_KEEP`] rows behind the position.
    tight: Option<usize>,
    /// The window rows a resume reads behind it: the relative blocks' attention window, or the
    /// sliding grouped-query blocks' from their first key tile, whichever is more (0 for a stack
    /// with neither) ([Self::window_need]).
    window_rows: usize,
    /// Every lane's multimodal rotary table, [ROTARY_TABLE_BYTES] a lane ([Self::rotary]).
    rotary: Deviceptr,
    /// Per lane, the table's words as the device holds them: empty for a prompt with no image.
    rotary_words: Vec<Vec<u32>>,
    /// Full-attention GQA layer indices whose K/V caches live in pinned `HostMapped` host RAM.
    host_grouped_layers: Vec<usize>,
    /// Per-position byte stride (`kv_width * 2`) for each host-mapped GQA K/V buffer.
    host_grouped_row_bytes: usize,
    /// Sparse GQA layer indices whose index keys live in pinned `HostMapped` host RAM.
    host_grouped_index_layers: Vec<usize>,
    /// Per-position byte stride (`index_head_dim * 2`) for each host-mapped GQA index-key buffer.
    host_grouped_index_row_bytes: usize,
    /// Maximum positions allowed in host-mapped GQA K/V buffers.
    host_grouped_max_rows: usize,
    /// Per lane: `layer -> (keys_host, values_host, capacity_rows)`.
    host_grouped: Vec<BTreeMap<usize, (sparkflash_kernels::cuda_driver::HostMapped, sparkflash_kernels::cuda_driver::HostMapped, usize)>>,
    /// Per lane: `layer -> (index_keys_host, capacity_rows)`.
    host_grouped_index: Vec<BTreeMap<usize, (sparkflash_kernels::cuda_driver::HostMapped, usize)>>,
}

impl Lanes<'_> {
    pub(super) fn count(&self) -> usize {
        self.spans.len()
    }

    /// Lane `lane`'s multimodal rotary table, when its sequence's prompt holds images and the
    /// stack turns them ([DeviceLayer::set_lane_rotary]).
    pub(super) fn rotary(&self, lane: usize) -> Option<sparkflash_ops::calls::MropeTable> {
        let words = self.rotary_words.get(lane)?;
        (!words.is_empty()).then(|| sparkflash_ops::calls::MropeTable {
            spans: self.rotary.0 + (lane * ROTARY_TABLE_BYTES) as u64,
            images: words.len() / sparkflash_ops::calls::MROPE_WORDS,
        })
    }

    /// Writes lane `lane`'s multimodal rotary table: nothing when the device already holds
    /// `words`, else after the device is idle (a launch still queued may read the old table).
    ///
    /// # Errors
    /// More images than a table holds, by name, or a driver failure.
    fn set_rotary(&mut self, lane: usize, words: Vec<u32>) -> Result<(), String> {
        let held = self
            .rotary_words
            .get(lane)
            .ok_or_else(|| format!("lanes: no lane {lane} for a rotary table"))?;
        if *held == words {
            return Ok(());
        }
        if words.len() * 4 > ROTARY_TABLE_BYTES {
            return Err(format!(
                "lanes: a prompt of {} images; a lane's rotary table holds {ROTARY_IMAGES}",
                words.len() / sparkflash_ops::calls::MROPE_WORDS
            ));
        }
        self.cuda.synchronize()?;
        if !words.is_empty() {
            let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            self.cuda.copy_htod(
                &Deviceptr(self.rotary.0 + (lane * ROTARY_TABLE_BYTES) as u64),
                &bytes,
            )?;
        }
        self.rotary_words[lane] = words;
        Ok(())
    }

    /// Lane `lane`'s pointers.
    pub(super) fn pointers(&self, lane: usize) -> LanePointers {
        let base = self.base + (lane * self.shape.stride) as u64;
        let at = |offset: usize| base + offset as u64;
        let o = &self.offsets;
        let mut grouped: Vec<Option<(u64, u64)>> = o
            .grouped
            .iter()
            .map(|part| part.map(|(keys, values)| (at(keys), at(values))))
            .collect();
        if let Some(host_layers) = self.host_grouped.get(lane) {
            for (&layer, (keys, values, _)) in host_layers {
                if layer >= grouped.len() {
                    grouped.resize(layer + 1, None);
                }
                grouped[layer] = Some((keys.device().0, values.device().0));
            }
        }
        let mut grouped_index: Vec<Option<u64>> =
            o.grouped_index.iter().map(|part| part.map(at)).collect();
        if let Some(host_index_layers) = self.host_grouped_index.get(lane) {
            for (&layer, (index_keys, _)) in host_index_layers {
                if layer >= grouped_index.len() {
                    grouped_index.resize(layer + 1, None);
                }
                grouped_index[layer] = Some(index_keys.device().0);
            }
        }
        LanePointers {
            kv_ring: at(o.kv_ring),
            wkv: at(o.wkv),
            wgate: at(o.wgate),
            store_codes: at(o.store_codes),
            store_scales: at(o.store_scales),
            index_keys: at(o.index_keys),
            draft: o
                .draft
                .iter()
                .map(|&(codes, scales)| (at(codes), at(scales)))
                .collect(),
            grouped,
            grouped_index,
            recurrent: o
                .recurrent
                .iter()
                .map(|part| part.map(|(history, state)| (at(history), at(state))))
                .collect(),
            ple: o.ple.iter().map(|part| part.map(at)).collect(),
            absorbed: o
                .absorbed
                .iter()
                .map(|part| part.map(|regions| regions.map(|offset| offset.map_or(0, at))))
                .collect(),
            relative: o
                .relative
                .iter()
                .map(|part| part.map(|regions| regions.map(at)))
                .collect(),
            dflare: o
                .dflare
                .as_ref()
                .map(|dflare| super::stated_dflare::DflareLanePointers {
                    rings: dflare
                        .rings
                        .iter()
                        .map(|&(keys, values, _)| (at(keys), at(values)))
                        .collect(),
                    features: at(dflare.features),
                }),
        }
    }

    /// Lane `lane`'s recurrent regions in the checkpoint's order: each recurrent block's conv
    /// history and state, in block order, then each PLE layer's convolution history
    /// ([super::rows::recurrent_sizes]), then each relative block's four convolution histories
    /// ([super::stated_block::relative_history_sizes]).
    fn recurrent_live(&self, lane: usize) -> Vec<Deviceptr> {
        let pointers = self.pointers(lane);
        pointers
            .recurrent
            .into_iter()
            .flatten()
            .flat_map(|(history, state)| [Deviceptr(history), Deviceptr(state)])
            .chain(pointers.ple.into_iter().flatten().map(Deviceptr))
            .chain(
                pointers
                    .relative
                    .into_iter()
                    .flatten()
                    // The four convolution histories; the key tables after them are stores a
                    // position addresses, like the caches.
                    .flat_map(|regions| regions[2..6].to_vec())
                    .map(Deviceptr),
            )
            .collect()
    }

    /// Lane `lane`'s checkpoint's regions: [Self::recurrent_live], then a DFlare drafter's window
    /// rings (each layer's keys and values, in layer order) and its feature rows. A verify's
    /// snapshots cover only the recurrent ones: the drafter goes back over a verify's rows past
    /// the kept one itself ([super::stated_dflare]).
    fn checkpoint_live(&self, lane: usize) -> Vec<Deviceptr> {
        let mut live = self.recurrent_live(lane);
        if let Some(dflare) = &self.offsets.dflare {
            let base = self.base + (lane * self.shape.stride) as u64;
            let at = |offset: usize| Deviceptr(base + offset as u64);
            for &(keys, values, whole) in &dflare.rings {
                if !whole {
                    live.extend([at(keys), at(values)]);
                }
            }
            live.push(at(dflare.features));
        }
        live
    }

    /// Lane `lane`'s checkpoint, when the stack has recurrent blocks.
    fn checkpoint(&self, lane: usize) -> Option<&Checkpoint> {
        self.checkpoints.get(lane)
    }

    /// The rows lane `lane` has backed.
    pub(super) fn backed(&self, lane: usize) -> usize {
        self.spans.get(lane).map_or(0, LaneSpan::backed)
    }

    /// The first row lane `lane`'s window rings still back.
    pub(super) fn floor(&self, lane: usize) -> usize {
        self.spans.get(lane).map_or(0, LaneSpan::floor)
    }

    /// Whether one sequence of `rows` positions fits the budget with every other lane empty, at
    /// [the most it holds on its way there](Self::peak_chunks).
    pub(super) fn fits(&self, rows: usize, ahead: usize) -> bool {
        self.peak_chunks(rows, ahead) <= self.pool.budget()
    }

    /// The most chunks one sequence of `rows` positions holds on its way there, a tick at position
    /// `p` backing up to `p + ahead` rows ([LaneShape::peak_chunks] at [slide_floor]'s steps). A
    /// 1M sequence held ~300 MiB more a few ticks before its end than its last row costs.
    pub(super) fn peak_chunks(&self, rows: usize, ahead: usize) -> usize {
        self.shape.peak_chunks(rows, ahead, SLIDE_KEEP, SLIDE_STEP)
    }

    /// Where a lane at position `pos` whose checkpoint holds `point` starts its window rings. A
    /// stack whose rows resume anywhere keeps [`SLIDE_KEEP`] rows behind the position
    /// ([slide_floor]). One that resumes only at its saved or live point reads no row further
    /// behind either than its window, so it keeps `tight` rows behind the earlier of the two,
    /// while the saved point is within [`SLIDE_KEEP`] rows of the position (past that the point
    /// goes, as it did).
    pub(super) fn window_floor(&self, pos: usize, point: Option<usize>) -> usize {
        match self.tight {
            None => slide_floor(pos),
            Some(keep) => tight_floor(pos, point, keep),
        }
    }

    /// The rows a resume at `start` reads behind it: the lane's floor must sit that far below.
    pub(super) fn window_need(&self) -> usize {
        let base = 2 * sparkflash_kernels::flash_mla_csa2_seq_launch::SWA_WINDOW;
        self.tight
            .map_or(base, |keep| base.max(keep / 2))
            .max(self.window_rows)
    }

    /// The rows a rewind may go back and still find its window behind it: what the rings keep
    /// past [Self::window_need].
    pub(super) fn window_slack(&self) -> usize {
        self.tight.unwrap_or(SLIDE_KEEP) - self.window_need()
    }

    /// The chunks a running sequence of `rows` positions is counted for while it runs: what it
    /// holds a reply's rows past them, its window rings as long as [Self::window_floor] lets them
    /// get (the rows kept, a reply's, a floor step and a tick's rows ahead).
    pub(super) fn promised_chunks(&self, rows: usize, ahead: usize) -> usize {
        let (keep, step) = match self.tight {
            None => (SLIDE_KEEP, SLIDE_STEP),
            Some(keep) => (keep + PROMISED_REPLY_ROWS, TIGHT_STEP),
        };
        let rows = rows + PROMISED_REPLY_ROWS;
        self.shape
            .chunks_for(rows, rows.saturating_sub(keep + step + ahead))
    }

    /// Backs lane `lane` for sequences of up to `rows` positions. Returns false, mapping nothing
    /// more, when the budget has too few chunks left (the caller frees a lane and retries).
    ///
    /// # Errors
    /// A driver failure creating, mapping or zeroing a chunk.
    pub(super) fn ensure(&mut self, lane: usize, rows: usize) -> Result<bool, String> {
        let count = self.count();
        let span = self
            .spans
            .get_mut(lane)
            .ok_or_else(|| format!("lanes: lane {lane} of {count}"))?;
        let backed = span
            .ensure(self.cuda, &self.shape, &mut self.pool, rows)
            .map_err(|error| format!("lanes: lane {lane}: {error}"))?;
        if !backed {
            return Ok(false);
        }
        self.ensure_host_grouped(lane, rows)?;
        Ok(true)
    }

    /// Allocates or grows host-mapped GQA K/V and index-key buffers for `lane` so they hold at
    /// least `rows`.
    fn ensure_host_grouped(&mut self, lane: usize, rows: usize) -> Result<(), String> {
        let has_kv = !self.host_grouped_layers.is_empty() && self.host_grouped_row_bytes > 0;
        let has_idx =
            !self.host_grouped_index_layers.is_empty() && self.host_grouped_index_row_bytes > 0;
        if !has_kv && !has_idx {
            return Ok(());
        }
        let needed = rows.clamp(1, self.host_grouped_max_rows.max(1));
        let step = 8_192usize.min(self.host_grouped_max_rows.max(1));
        let target = needed
            .next_multiple_of(step)
            .min(self.host_grouped_max_rows.max(needed));
        let needs_kv = has_kv
            && self.host_grouped_layers.iter().any(|layer| {
                self.host_grouped[lane]
                    .get(layer)
                    .is_none_or(|(_, _, cap)| *cap < needed)
            });
        let needs_idx = has_idx
            && self.host_grouped_index_layers.iter().any(|layer| {
                self.host_grouped_index[lane]
                    .get(layer)
                    .is_none_or(|(_, cap)| *cap < needed)
            });
        if !needs_kv && !needs_idx {
            return Ok(());
        }
        self.cuda.synchronize()?;
        if needs_kv {
            let row_bytes = self.host_grouped_row_bytes;
            let bytes = target
                .checked_mul(row_bytes)
                .ok_or_else(|| "lanes: host_grouped buffer size overflows".to_owned())?;
            for &layer in &self.host_grouped_layers {
                let cur_cap = self.host_grouped[lane]
                    .get(&layer)
                    .map_or(0, |(_, _, cap)| *cap);
                if cur_cap >= needed {
                    continue;
                }
                let new_k = self.cuda.alloc_host_mapped(bytes, &mut 0)?;
                let new_v = match self.cuda.alloc_host_mapped(bytes, &mut 0) {
                    Ok(v) => v,
                    Err(error) => {
                        self.cuda.free_host_mapped(&new_k);
                        return Err(error);
                    }
                };
                if let Some((old_k, old_v, old_cap)) = self.host_grouped[lane].remove(&layer) {
                    let copy_bytes = old_cap.min(target) * row_bytes;
                    if copy_bytes > 0 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                old_k.host_ptr() as *const u8,
                                new_k.host_ptr() as *mut u8,
                                copy_bytes,
                            );
                            std::ptr::copy_nonoverlapping(
                                old_v.host_ptr() as *const u8,
                                new_v.host_ptr() as *mut u8,
                                copy_bytes,
                            );
                        }
                    }
                    self.cuda.free_host_mapped(&old_k);
                    self.cuda.free_host_mapped(&old_v);
                }
                self.host_grouped[lane].insert(layer, (new_k, new_v, target));
            }
        }
        if needs_idx {
            let idx_row_bytes = self.host_grouped_index_row_bytes;
            let idx_bytes = target
                .checked_mul(idx_row_bytes)
                .ok_or_else(|| "lanes: host_grouped_index buffer size overflows".to_owned())?;
            for &layer in &self.host_grouped_index_layers {
                let cur_cap = self.host_grouped_index[lane]
                    .get(&layer)
                    .map_or(0, |(_, cap)| *cap);
                if cur_cap >= needed {
                    continue;
                }
                let new_idx = self.cuda.alloc_host_mapped(idx_bytes, &mut 0)?;
                if let Some((old_idx, old_cap)) = self.host_grouped_index[lane].remove(&layer) {
                    let copy_bytes = old_cap.min(target) * idx_row_bytes;
                    if copy_bytes > 0 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                old_idx.host_ptr() as *const u8,
                                new_idx.host_ptr() as *mut u8,
                                copy_bytes,
                            );
                        }
                    }
                    self.cuda.free_host_mapped(&old_idx);
                }
                self.host_grouped_index[lane].insert(layer, (new_idx, target));
            }
        }
        Ok(())
    }

    /// The chunks lane `lane` would give back if its window rings started at row `floor`: those
    /// it maps that no part reads from there on.
    pub(super) fn slid_chunks(&self, lane: usize, floor: usize) -> Vec<usize> {
        self.spans[lane].slid_chunks(&self.shape, floor)
    }

    /// Moves lane `lane`'s window floor to row `floor`, returning [Self::slid_chunks] to the
    /// pool. Nothing queued may still read rows below `floor`.
    ///
    /// # Errors
    /// A driver failure unmapping a chunk.
    pub(super) fn slide(&mut self, lane: usize, floor: usize) -> Result<usize, String> {
        self.spans[lane].slide(self.cuda, &self.shape, &mut self.pool, floor)
    }

    /// Copies every part lane `src` holds for positions `..rows` into lane `dst` (the window rings
    /// from row `floor`, at or above both lanes' floors), backing `dst` that far first. Returns
    /// false, copying nothing, when the budget cannot back it.
    ///
    /// # Errors
    /// A driver failure backing `dst` or queueing a copy.
    fn copy_prefix(
        &mut self,
        dst: usize,
        src: usize,
        rows: usize,
        floor: usize,
    ) -> Result<bool, String> {
        let (dst_span, src_span) = if dst < src {
            let (low, high) = self.spans.split_at_mut(src);
            (&mut low[dst], &high[0])
        } else {
            let (low, high) = self.spans.split_at_mut(dst);
            (&mut high[0], &low[src])
        };
        let copied = dst_span.copy_prefix(
            self.cuda,
            &self.shape,
            &mut self.pool,
            src_span,
            rows,
            floor,
        )?;
        if !copied {
            return Ok(false);
        }
        let has_host_kv = !self.host_grouped_layers.is_empty() && self.host_grouped_row_bytes > 0;
        let has_host_idx =
            !self.host_grouped_index_layers.is_empty() && self.host_grouped_index_row_bytes > 0;
        if (has_host_kv || has_host_idx) && rows > 0 {
            self.ensure_host_grouped(dst, rows)?;
            self.cuda.synchronize()?;
            if has_host_kv {
                let copy_bytes = rows * self.host_grouped_row_bytes;
                for &layer in &self.host_grouped_layers {
                    if let (Some((sk, sv, scap)), Some((dk, dv, dcap))) = (
                        self.host_grouped[src].get(&layer),
                        self.host_grouped[dst].get(&layer),
                    ) {
                        let bytes = copy_bytes
                            .min(*scap * self.host_grouped_row_bytes)
                            .min(*dcap * self.host_grouped_row_bytes);
                        if bytes > 0 {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    sk.host_ptr() as *const u8,
                                    dk.host_ptr() as *mut u8,
                                    bytes,
                                );
                                std::ptr::copy_nonoverlapping(
                                    sv.host_ptr() as *const u8,
                                    dv.host_ptr() as *mut u8,
                                    bytes,
                                );
                            }
                        }
                    }
                }
            }
            if has_host_idx {
                let copy_bytes = rows * self.host_grouped_index_row_bytes;
                for &layer in &self.host_grouped_index_layers {
                    if let (Some((sidx, scap)), Some((didx, dcap))) = (
                        self.host_grouped_index[src].get(&layer),
                        self.host_grouped_index[dst].get(&layer),
                    ) {
                        let bytes = copy_bytes
                            .min(*scap * self.host_grouped_index_row_bytes)
                            .min(*dcap * self.host_grouped_index_row_bytes);
                        if bytes > 0 {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    sidx.host_ptr() as *const u8,
                                    didx.host_ptr() as *mut u8,
                                    bytes,
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    /// Returns every chunk of lane `lane` to the pool. The device must be idle: nothing queued may
    /// still read the lane.
    ///
    /// # Errors
    /// A driver failure unmapping a chunk.
    pub(super) fn release(&mut self, lane: usize) -> Result<(), String> {
        self.spans[lane].release(self.cuda, &self.shape, &mut self.pool)?;
        if let Some(host_kv) = self.host_grouped.get_mut(lane) {
            for (_, (keys, values, _)) in std::mem::take(host_kv) {
                self.cuda.free_host_mapped(&keys);
                self.cuda.free_host_mapped(&values);
            }
        }
        if let Some(host_idx) = self.host_grouped_index.get_mut(lane) {
            for (_, (index_keys, _)) in std::mem::take(host_idx) {
                self.cuda.free_host_mapped(&index_keys);
            }
        }
        if let Some(checkpoint) = self.checkpoints.get_mut(lane) {
            checkpoint.forget();
        }
        if let Some(host) = self.host.get_mut(lane) {
            host.positions_begun = 0;
            host.appended_rows.iter_mut().for_each(|count| *count = 0);
        }
        // The device is idle: nothing reads the table, which no launch reads while it is empty.
        if let Some(words) = self.rotary_words.get_mut(lane) {
            words.clear();
        }
        Ok(())
    }

    /// What one lane hands a state store, or why it cannot: the positional parts a position's
    /// rows are read from, and the point: the checkpoint's packed bytes for its recurrent state
    /// and each window ring's rows a resume reads behind it. A part only the drafter reads (a
    /// draft stage's ring) stays behind: a lane that takes a state up drafts from what its
    /// prompt's rows seed, and every draft is verified. So do the compressor rings: they hold a
    /// group's open rows, and a state goes and comes only at a multiple of `step` (every
    /// compress ratio's), where no group is open. A compressed store keeps a row a position
    /// (group k's at row k times its ratio); its index keys one row a group, owner o's of
    /// `owner_ratios[o]` positions. An absorbed MLA block's latent cache and its scales go a row a
    /// position and its pooled keys a row a pool ([KeptBlocks]); its raw indexer keys and gates
    /// stay behind with the compressor rings, read only while a pool is open. A relative block's
    /// full-context caches and key tables go a row a position, its window rings' rows with the
    /// point. Any other part a position does not address on its own is refused by name.
    fn state_layout(&self, owner_ratios: &[usize], step: usize) -> Result<LaneStateLayout, String> {
        kept_layout(
            KeptShape {
                regions: &self.shape.regions,
                offsets: &self.offsets,
                checkpoint_sizes: (!self.checkpoints.is_empty())
                    .then_some(self.checkpoint_sizes.as_slice()),
                window_need: self.window_need(),
            },
            owner_ratios,
            step,
        )
    }

    /// Why positions `[first, first + count)` of lane `lane` cannot go as `bytes` row bytes, if
    /// they cannot: bytes that are not the layout's, positions off its step, or rows the lane does
    /// not back.
    fn rows_refused(
        &self,
        layout: &LaneStateLayout,
        lane: usize,
        first: usize,
        count: usize,
        bytes: usize,
    ) -> Option<String> {
        if bytes != count * layout.row_bytes {
            return Some(format!(
                "lanes: {bytes} bytes are not {count} rows of {}",
                layout.row_bytes
            ));
        }
        if let Some(why) = layout.misaligned(first, count) {
            return Some(why);
        }
        (first + count > self.backed(lane)).then(|| {
            format!(
                "lanes: lane {lane} backs {} rows, not {}",
                self.backed(lane),
                first + count
            )
        })
    }

    /// Positions `[first, first + count)` of lane `lane`'s positional parts into `out`, part by
    /// part ([LaneStateLayout]). The device must have finished every write to them.
    fn export_rows(
        &self,
        layout: &LaneStateLayout,
        lane: usize,
        first: usize,
        count: usize,
        out: &mut [u8],
    ) -> Result<(), String> {
        if let Some(why) = self.rows_refused(layout, lane, first, count, out.len()) {
            return Err(why);
        }
        let base = self.base + (lane * self.shape.stride) as u64;
        let mut at = 0;
        for &(offset, row, per) in &layout.parts {
            let bytes = count / per * row;
            self.cuda.copy_dtoh(
                &mut out[at..at + bytes],
                &Deviceptr(base + (offset + first / per * row) as u64),
            )?;
            at += bytes;
        }
        Ok(())
    }

    /// Writes `rows` ([Self::export_rows]'s bytes) as positions `[first, first + count)` of
    /// lane `lane`, which backs them already.
    fn import_rows(
        &self,
        layout: &LaneStateLayout,
        lane: usize,
        first: usize,
        count: usize,
        rows: &[u8],
    ) -> Result<(), String> {
        if let Some(why) = self.rows_refused(layout, lane, first, count, rows.len()) {
            return Err(why);
        }
        let base = self.base + (lane * self.shape.stride) as u64;
        let mut at = 0;
        for &(offset, row, per) in &layout.parts {
            let bytes = count / per * row;
            self.cuda.copy_htod(
                &Deviceptr(base + (offset + first / per * row) as u64),
                &rows[at..at + bytes],
            )?;
            at += bytes;
        }
        Ok(())
    }

    /// The window rows `[low, at)` a point at `at` carries ([LaneStateLayout::recent]), `low`
    /// being `recent_rows` before `at` or 0, or why lane `lane` does not hold them.
    fn recent_span(
        &self,
        layout: &LaneStateLayout,
        lane: usize,
        at: usize,
    ) -> Result<usize, String> {
        let low = at.saturating_sub(layout.recent_rows);
        if layout.recent.is_empty() {
            return Ok(low);
        }
        if self.floor(lane) > low || at > self.backed(lane) {
            return Err(format!(
                "lanes: lane {lane} backs window rows {}..{}, not the {} before {at}",
                self.floor(lane),
                self.backed(lane),
                layout.recent_rows
            ));
        }
        Ok(low)
    }

    /// Appends lane `lane`'s window rows before `at` ([LaneStateLayout::recent]) to `out`, ring
    /// by ring, rows below position 0 as zeros. The device must have finished every write to
    /// them.
    fn export_recent(
        &self,
        layout: &LaneStateLayout,
        lane: usize,
        at: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        let low = self.recent_span(layout, lane, at)?;
        let base = self.base + (lane * self.shape.stride) as u64;
        for &(offset, row) in &layout.recent {
            out.resize(out.len() + (layout.recent_rows - (at - low)) * row, 0);
            let from = out.len();
            out.resize(from + (at - low) * row, 0);
            self.cuda.copy_dtoh(
                &mut out[from..],
                &Deviceptr(base + (offset + low * row) as u64),
            )?;
        }
        Ok(())
    }

    /// Writes `recent` ([Self::export_recent]'s bytes for `at`) into lane `lane`'s window rings,
    /// which back the rows from `recent_rows` before `at` already.
    fn import_recent(
        &self,
        layout: &LaneStateLayout,
        lane: usize,
        at: usize,
        recent: &[u8],
    ) -> Result<(), String> {
        if recent.len() != layout.recent_bytes() {
            return Err(format!(
                "lanes: {} window bytes are not {}",
                recent.len(),
                layout.recent_bytes()
            ));
        }
        let low = self.recent_span(layout, lane, at)?;
        let base = self.base + (lane * self.shape.stride) as u64;
        let mut from = 0;
        for &(offset, row) in &layout.recent {
            from += (layout.recent_rows - (at - low)) * row;
            let bytes = (at - low) * row;
            self.cuda.copy_htod(
                &Deviceptr(base + (offset + low * row) as u64),
                &recent[from..from + bytes],
            )?;
            from += bytes;
        }
        Ok(())
    }

    /// The physical bytes the lanes hold and may hold.
    pub(super) fn memory(&self) -> (usize, usize) {
        let mapped: usize = self.spans.iter().map(LaneSpan::mapped).sum();
        let granularity = self.shape.granularity;
        (mapped * granularity, self.pool.budget() * granularity)
    }
}

impl Drop for Lanes<'_> {
    fn drop(&mut self) {
        let _ = self.cuda.synchronize();
        for lane in 0..self.spans.len() {
            let _ = self.release(lane);
        }
        self.pool.drain(self.cuda);
        self.cuda
            .vmm_free(Deviceptr(self.base), self.shape.stride * self.spans.len());
        self.cuda.free_buffers(&[&self.rotary]);
    }
}

impl<'a> DeviceLayer<'a> {
    /// Moves the run's sequence state into `geometry.count` lanes: frees the single sequence's
    /// window ring, its bf16 cache (the rows path never reads it; the M = 1 path refuses from here
    /// on), the compressor rings, stores and index keys, and lays every lane out in one
    /// reservation. Lane 0 is selected and backs nothing yet.
    ///
    /// # Errors
    /// No seam ring, no virtual memory management, or a driver failure.
    pub(super) fn attach_lanes(&mut self, geometry: &LaneGeometry) -> Result<(), String> {
        use sparkflash_kernels::compressed_cache_ref::{CODE_BYTES, SCALE_BYTES};
        use sparkflash_kernels::kv_path_ref::{WINDOW_CODE_BYTES, WINDOW_SCALE_BYTES};
        if self.lanes.is_some() {
            return Err("lanes: already attached".to_owned());
        }
        let count = geometry.count;
        if count == 0 {
            return Err("lanes: zero lanes".to_owned());
        }
        // A stack with no compressed layer has no compressor ring (attach_seam_ring), and its
        // lanes carry no ring, store or index keys.
        let ring = self.seam_ring;
        let compressed = ring.is_some();
        let cuda = self.cuda;
        let granularity = cuda
            .vmm_granularity()
            .ok_or("lanes: the device has no virtual memory management")?;
        let mut layout = Layout::default();
        // Where each group of regions ends, for the memory line below.
        let mut groups: Vec<(&'static str, usize)> = Vec::new();
        let layers = self.appended_rows.len();
        let window = self.kv_ring;
        // Every layer's ring at the single allocation's offsets: its codes, then its scales.
        let kv_ring = layout.reserve(window.total_bytes(layers)?);
        for layer in 0..layers {
            // A stated block's mixer keeps its own caches (the groups below) and never runs the
            // packed-window attention: its layer's ring keeps its place in the reservation and
            // nothing backs it.
            if matches!(
                crate::plan::description().block_steps(layer),
                Ok(crate::plan::BlockSteps::Stated(_))
            ) {
                continue;
            }
            let at = kv_ring + window.layer_offset(layer);
            layout.window(at, window.codes_bytes(), WINDOW_CODE_BYTES);
            layout.window(
                at + window.scales_offset(0)?,
                window.scales_bytes(),
                WINDOW_SCALE_BYTES,
            );
        }
        groups.push(("window rings", layout.regions()));
        let owners = self.kv_source_layers.len().max(1);
        let ring_span = ring.map_or(0, |ring| owners * ring.rows * ring.head_dim * 4);
        let wkv = layout.part(ring_span, 0, 0);
        let wgate = layout.part(ring_span, 0, 0);
        let (code_bytes, scale_bytes) = if compressed {
            seam_store_owner_bytes(self.max_positions)?
        } else {
            (0, 0)
        };
        let min_rows = sparkflash_kernels::attention_operands::EXPANDED_ROWS;
        // The owners of a store are contiguous (owner o at o * the owner's bytes).
        let mut owner_parts = |bytes: usize, row_bytes: usize, min_rows: usize| {
            let first = layout.reserve(owners * bytes);
            for owner in 0..owners {
                layout.region(first + owner * bytes, bytes, row_bytes, min_rows);
            }
            first
        };
        let store_codes = owner_parts(code_bytes, CODE_BYTES, min_rows);
        let store_scales = owner_parts(scale_bytes, SCALE_BYTES, min_rows);
        let key_bytes = if compressed {
            (self.max_positions * self.index_head_dim * 4).max(4)
        } else {
            0
        };
        let index_keys = owner_parts(key_bytes, self.index_head_dim * 4, 0);
        let index_key_span = owners * key_bytes;
        groups.push(("compressor rings and stores", layout.regions()));
        let mut draft = vec![(0usize, 0usize); crate::plan::n_mtp_layers()];
        let draft_rows = geometry.draft_ring_rows.max(1);
        let latent = self.head_width as usize;
        for stage in &mut draft {
            stage.0 = layout.reserve(draft_rows * latent);
            layout.window(stage.0, draft_rows * latent, latent);
            stage.1 = layout.reserve(draft_rows * latent / 32);
            layout.window(stage.1, draft_rows * latent / 32, latent / 32);
        }
        groups.push(("draft stage rings", layout.regions()));
        // A grouped-query block's BF16 keys and values, one row of the rank's key/value heads a
        // position, backed as far as the lane's positions reach.
        let profile = sparkflash_model::active_profile();
        let expert_offload = profile.runtime.expert_offload.unwrap_or(false);
        let draft_stage = if profile.speculation.enabled.unwrap_or(false) {
            super::stated_draft::grouped_draft_stage()
        } else {
            None
        };
        let mut grouped = vec![None; layers];
        let mut kept = KeptBlocks::default();
        // The rows a resume reads behind it for the sliding blocks: the window, from the first
        // row's first key tile (doc 12 L6).
        let mut grouped_window = 0;
        let mut host_grouped_layers = Vec::new();
        let mut host_grouped_row_bytes = 0usize;
        if let Some(shape) = self.grouped_shape()? {
            let row_bytes = shape.kv_width() * 2;
            let values = crate::plan::description().values();
            let window = values
                .gqa_windowed
                .and_then(|geometry| geometry.window)
                .filter(|&window| window > 0);
            let mut full_layers: Vec<usize> = values
                .grouped_layers()
                .iter()
                .copied()
                .filter(|layer| !(window.is_some() && values.gqa_windowed_layers.contains(layer)))
                .collect();
            if let Some((at, _)) = draft_stage {
                full_layers.push(at);
            }
            let host_kv_count = match profile.runtime.host_kv_layers {
                Some(n) => n.min(full_layers.len()),
                None if expert_offload
                    && self.max_positions >= 131_072
                    && self.cuda.mem_info().is_ok_and(|(_, t)| t <= (24 << 30)) =>
                {
                    full_layers.len().saturating_sub(3)
                }
                None => 0,
            };
            if host_kv_count > 0 {
                let split_at = full_layers.len() - host_kv_count;
                host_grouped_layers = full_layers[split_at..].to_vec();
                host_grouped_row_bytes = row_bytes;
            }
            for layer in values.grouped_layers() {
                let slot = grouped.get_mut(layer).ok_or_else(|| {
                    format!("lanes: grouped-query block {layer} of {layers} layers")
                })?;
                if host_grouped_layers.contains(&layer) {
                    continue;
                }
                let bytes = self.max_positions * row_bytes;
                // A sliding block's keys and values are window rings, as a relative block's
                // windowed layer's are: its attention reads no key before its window's first
                // tile, far above the floor. A full block keeps every position.
                *slot = Some(match window {
                    Some(window) if values.gqa_windowed_layers.contains(&layer) => {
                        grouped_window = window + sparkflash_ops::calls::GROUPED_MMA_KEYS;
                        let mut ring = || {
                            let first = layout.reserve(bytes);
                            layout.window(first, bytes, row_bytes);
                            kept.windows.push(first);
                            first
                        };
                        (ring(), ring())
                    }
                    _ => (
                        layout.part(bytes, row_bytes, 0),
                        layout.part(bytes, row_bytes, 0),
                    ),
                });
            }
        }
        // A sparse grouped-query block's raw index keys, BF16 one index head a position (doc 09
        // Q3): the pool reads every whole pool a pass's rows see from them.
        let mut grouped_index = vec![None; layers];
        let mut host_grouped_index_layers = Vec::new();
        let mut host_grouped_index_row_bytes = 0usize;
        if let Some(geometry) = super::rows::mean_pool_geometry()? {
            let row_bytes = geometry.head_dim * 2;
            for layer in super::rows::sparse_grouped_layers() {
                if layer >= layers {
                    return Err(format!(
                        "lanes: sparse grouped-query block {layer} of {layers} layers"
                    ));
                }
                if host_grouped_layers.contains(&layer) {
                    host_grouped_index_layers.push(layer);
                    host_grouped_index_row_bytes = row_bytes;
                } else {
                    grouped_index[layer] =
                        Some(layout.part(self.max_positions * row_bytes, row_bytes, 0));
                }
            }
            if let Some((at, block)) = draft_stage
                && matches!(block.mixer, crate::plan::StatedMixer::Gqa { indexed: true })
            {
                if host_grouped_layers.contains(&at) {
                    host_grouped_index_layers.push(at);
                    host_grouped_index_row_bytes = row_bytes;
                } else {
                    if grouped_index.len() <= at {
                        grouped_index.resize(at + 1, None);
                    }
                    grouped_index[at] =
                        Some(layout.part(self.max_positions * row_bytes, row_bytes, 0));
                }
            }
        }
        // A stated draft stage runs as a grouped-query block past the language blocks (doc 09
        // D1): its cache is the copied block's, at the stage's own index. Only allocate when
        // speculative drafting is enabled.
        if let Some((at, block)) = draft_stage {
            let shape = self.grouped_shape()?.ok_or_else(|| {
                "lanes: the draft stage copies a grouped-query block, and the stack has none"
                    .to_owned()
            })?;
            let row_bytes = shape.kv_width() * 2;
            let bytes = self.max_positions * row_bytes;
            if grouped.len() <= at {
                grouped.resize(at + 1, None);
            }
            if !host_grouped_layers.contains(&at) {
                grouped[at] = Some((
                    layout.part(bytes, row_bytes, 0),
                    layout.part(bytes, row_bytes, 0),
                ));
            }
            if matches!(block.mixer, crate::plan::StatedMixer::Gqa { indexed: true })
                && !host_grouped_index_layers.contains(&at)
                && grouped_index.get(at).copied().flatten().is_none()
            {
                return Err(format!(
                    "lanes: the draft stage {at} runs an indexer and the stack states no pool"
                ));
            }
        }
        // A stated absorbed MLA block's latent cache (E4M3 codes + f32 block scales by default, or
        // f32 latent when attention.latent_cache = "f32"), plus the pooled indexer's caches on
        // layers that own an indexer. The raw indexer keys and gates are only read while pooling
        // the incomplete tail of kpool tokens, so they slide behind SLIDE_KEEP; pooled keys hold
        // one row per kpool positions.
        groups.push(("grouped-query caches", layout.regions()));
        let mut absorbed = vec![None; layers];
        for plan in super::stated::absorbed_regions()? {
            let slot = absorbed.get_mut(plan.layer).ok_or_else(|| {
                format!("lanes: absorbed block {} of {layers} layers", plan.layer)
            })?;
            let indexer = plan.indexer;
            let regions = plan_absorbed_regions(&mut layout, self.max_positions, plan);
            let [latent, scales, keys, gates, pooled] = regions;
            kept.absorbed_rows.extend(latent.into_iter().chain(scales));
            kept.absorbed_open.extend(keys.into_iter().chain(gates));
            if let (Some(pooled), Some((key_row, pool))) = (pooled, indexer) {
                kept.absorbed_pooled.push((pooled, key_row, pool));
            }
            *slot = Some(regions);
        }
        // A Gated DeltaNet block's conv history and state, each a sequence's whole, then each
        // PLE layer's convolution history, then one checkpoint arena for them all: nothing at all
        // for a stack with no recurrent block (which runs no PLE, [super::rows::ple_geometry]).
        groups.push(("absorbed latent caches", layout.regions()));
        let mut recurrent = vec![None; layers];
        let mut ple = vec![None; layers];
        let mut checkpoint = None;
        let mut recurrent_sizes = Vec::new();
        if let Some(geometry) = super::rows::recurrent_geometry()? {
            recurrent_sizes = super::rows::recurrent_sizes(&geometry)?;
            let blocks = super::rows::recurrent_layers();
            for (block, &layer) in blocks.iter().enumerate() {
                let slot = recurrent
                    .get_mut(layer)
                    .ok_or_else(|| format!("lanes: recurrent block {layer} of {layers} layers"))?;
                *slot = Some((
                    layout.state(recurrent_sizes[2 * block]),
                    layout.state(recurrent_sizes[2 * block + 1]),
                ));
            }
            for (place, &layer) in super::rows::ple_layers().iter().enumerate() {
                let slot = ple
                    .get_mut(layer)
                    .ok_or_else(|| format!("lanes: PLE layer {layer} of {layers} layers"))?;
                *slot = Some(layout.state(recurrent_sizes[2 * blocks.len() + place]));
            }
        }
        // A relative-attention block's BF16 key and value caches, one row of the rank's key/value
        // heads a position: a full layer's backed as far as the lane's positions reach, a
        // windowed layer's a window ring that slides (its attend reads the last window, far
        // above the floor), then its convolution histories after the PLE layers' in the
        // checkpoint's order.
        groups.push(("recurrent states", layout.regions()));
        let mut relative = vec![None; layers];
        let mut relative_window = None;
        if let Some((rank, _)) = super::stated_block::relative_rank()? {
            relative_window = Some(rank.window);
            let row_bytes = rank.kv_width() * 2;
            let histories = super::stated_block::relative_history_sizes()?;
            let tables = super::stated_block::relative_table_layers()?;
            let full = super::stated_block::relative_full_layers()?;
            let table_heads = rank.body.kv_heads.max(1);
            let relative_layers = &crate::plan::description().values().relative_layers;
            for (place, &layer) in relative_layers.iter().enumerate() {
                let slot = relative
                    .get_mut(layer)
                    .ok_or_else(|| format!("lanes: relative block {layer} of {layers} layers"))?;
                let bytes = self.max_positions * row_bytes;
                let mut regions = [0usize; RELATIVE_REGIONS];
                for side in &mut regions[..2] {
                    *side = if full.contains(&layer) {
                        let first = layout.part(bytes, row_bytes, 0);
                        kept.relative_rows.push(first);
                        first
                    } else {
                        let first = layout.reserve(bytes);
                        layout.window(first, bytes, row_bytes);
                        kept.windows.push(first);
                        first
                    };
                }
                for (at, &size) in histories[4 * place..4 * place + 4].iter().enumerate() {
                    regions[2 + at] = layout.state(size);
                }
                if tables.contains(&layer) {
                    let head_bytes = self.max_positions * 4;
                    for side in &mut regions[6..8] {
                        let first = layout.reserve(table_heads * head_bytes);
                        for head in 0..table_heads {
                            layout.region(first + head * head_bytes, head_bytes, 4, 0);
                            kept.relative_rows.push(first + head * head_bytes);
                        }
                        *side = first;
                    }
                }
                *slot = Some(regions);
            }
            recurrent_sizes.extend(histories);
        }
        // A DFlare drafter's rings and feature rows: a full layer's rings position-addressed as
        // far as the lane's positions reach (a prefix copy carries them), a local layer's window
        // ring and the feature rows touched whole, after the stack's own regions in the
        // checkpoint (a prompt's boundary keeps them, an adopted prefix takes them).
        groups.push(("relative caches", layout.regions()));
        let mut checkpoint_sizes = recurrent_sizes.clone();
        let dflare = geometry.dflare.as_ref().map(|needs| {
            let row_bytes = needs.ring_row_bytes;
            let rings = needs
                .rings
                .iter()
                .map(|&(rows, whole)| {
                    let bytes = rows * row_bytes;
                    if whole {
                        (
                            layout.part(bytes, row_bytes, 0),
                            layout.part(bytes, row_bytes, 0),
                            true,
                        )
                    } else {
                        checkpoint_sizes.extend([bytes, bytes]);
                        (layout.state(bytes), layout.state(bytes), false)
                    }
                })
                .collect();
            let bytes = needs.feature_rows * needs.feature_bytes;
            checkpoint_sizes.push(bytes);
            DflareOffsets {
                rings,
                features: layout.state(bytes),
            }
        });
        groups.push(("drafter rings", layout.regions()));
        if !checkpoint_sizes.is_empty() {
            checkpoint = Some(layout.state(Checkpoint::arena_bytes(&checkpoint_sizes)));
        }
        groups.push(("checkpoint", layout.regions()));
        let shape = layout.finish(granularity, ROW_QUANTUM);
        // A stack that resumes only at a saved or live point (it has a checkpoint) and whose
        // window rings are all its relative layers' keeps two windows behind that point.
        let relative_from = groups
            .iter()
            .position(|&(name, _)| name == "recurrent states")
            .map_or(0, |at| groups[at].1);
        let relative_to = groups
            .iter()
            .position(|&(name, _)| name == "relative caches")
            .map_or(0, |at| groups[at].1);
        let slides_elsewhere = shape.regions.iter().enumerate().any(|(at, region)| {
            region.slides && region.len > 0 && !(relative_from..relative_to).contains(&at)
        });
        let tight = relative_window
            .filter(|&window| window > 0 && checkpoint.is_some() && !slides_elsewhere)
            .map(|window| 2 * window);
        let stride = shape.stride;
        let offsets = Offsets {
            kv_ring,
            wkv,
            wgate,
            store_codes,
            store_scales,
            index_keys,
            index_key_span,
            draft,
            grouped,
            grouped_index,
            recurrent,
            ple,
            absorbed,
            relative,
            dflare,
            kept,
        };

        // The single sequence's state goes before the lanes take memory.
        cuda.synchronize()?;
        let mut freed = vec![
            Deviceptr(self.kv_cache.device),
            Deviceptr(self.kv_ring_base),
        ];
        if let Some(ring) = ring {
            freed.extend([
                ring.wkv,
                ring.wgate,
                ring.store_codes,
                ring.store_scales,
                ring.index_keys,
            ]);
        }
        freed.retain(|ptr| ptr.0 != 0);
        cuda.free_buffers(&freed.iter().collect::<Vec<_>>());
        self.kv_cache_off = true;
        self.kv_ring_base = 0;
        if let Some(engram) = self.engram.as_mut() {
            let rows = geometry.engram_rows.max(1);
            let slots = engram.layer_ids.len();
            let bytes = slots * rows * engram.layout.stride();
            cuda.free_buffers(&[&engram.arena]);
            engram.arena = cuda.alloc(bytes.max(4), &mut 0)?;
            cuda.memset_d8_async(engram.arena, 0, bytes.max(4))?;
            engram.arena_bytes = bytes;
            engram.positions = rows;
            engram.skip = vec![true; slots * rows];
            engram.by_row = true;
        }
        let base = cuda.vmm_reserve(stride * count)?.0;
        let rotary = cuda.alloc(count * ROTARY_TABLE_BYTES, &mut 0)?;
        let budget_bytes = sparkflash_model::active_profile()
            .runtime
            .lane_memory_mb
            .map_or(PROVISIONAL_BUDGET_BYTES, |mb| mb << 20);
        let lanes = Lanes {
            cuda,
            base,
            spans: (0..count)
                .map(|lane| LaneSpan::new(base + (lane * stride) as u64, &shape))
                .collect(),
            shape,
            offsets,
            pool: ChunkPool::new(granularity, budget_bytes),
            host: vec![
                LaneHost {
                    positions_begun: 0,
                    appended_rows: vec![0; layers],
                };
                count
            ],
            selected: usize::MAX,
            checkpoints: checkpoint.map_or_else(Vec::new, |offset| {
                (0..count)
                    .map(|lane| {
                        Checkpoint::new(
                            Deviceptr(base + (lane * stride + offset) as u64),
                            checkpoint_sizes.clone(),
                        )
                    })
                    .collect()
            }),
            recurrent_sizes,
            checkpoint_sizes,
            tight,
            window_rows: relative_window.unwrap_or(0).max(grouped_window),
            rotary,
            rotary_words: vec![Vec::new(); count],
            host_grouped_layers,
            host_grouped_row_bytes,
            host_grouped_index_layers,
            host_grouped_index_row_bytes,
            host_grouped_max_rows: self.max_positions,
            host_grouped: (0..count).map(|_| BTreeMap::new()).collect(),
            host_grouped_index: (0..count).map(|_| BTreeMap::new()).collect(),
        };
        if !lanes.host_grouped_layers.is_empty() {
            let idx_msg = if lanes.host_grouped_index_layers.is_empty() {
                String::new()
            } else {
                format!(
                    " + {} index key layer(s) ({} B/pos)",
                    lanes.host_grouped_index_layers.len(),
                    lanes.host_grouped_index_row_bytes * lanes.host_grouped_index_layers.len()
                )
            };
            eprintln!(
                "lanes: {} grouped-query layer(s) ({:?}) backed in pinned HostMapped RAM ({} B/pos K/V{idx_msg} offloaded)",
                lanes.host_grouped_layers.len(),
                lanes.host_grouped_layers,
                lanes.host_grouped_row_bytes * 2 * lanes.host_grouped_layers.len(),
            );
        }
        eprintln!(
            "lanes: {count} lanes of {} MiB virtual each, {} MiB physical budget until setup is done, {} KiB chunks",
            stride >> 20,
            budget_bytes >> 20,
            granularity >> 10
        );
        // What a sequence costs, from the layout itself rather than an estimate: the bytes each
        // position adds past the window rings and what a 1K one holds (the scheduler logs the
        // longest sequence the budget backs, [Self::lane_reach], once it knows its tick rows).
        let growing: usize = lanes
            .shape
            .regions
            .iter()
            .filter(|region| !region.slides && !region.state)
            .map(|region| region.row_bytes)
            .sum();
        let short = 1024.min(self.max_positions);
        eprintln!(
            "lanes: a sequence adds {growing} bytes a position past its windows; one of 1K holds {} MiB",
            (lanes.shape.chunks_for(short, 0) * lanes.shape.granularity) >> 20,
        );
        // Where it goes, group by group: what a sequence holds whole, what a position adds, and
        // what a window ring's row costs while it is kept.
        let mut from = 0;
        let mut parts = Vec::new();
        for &(name, to) in &groups {
            let regions = &lanes.shape.regions[from..to];
            from = to;
            let whole: usize = regions
                .iter()
                .filter(|region| region.row_bytes == 0)
                .map(|region| region.len)
                .sum();
            let row = |slides: bool| -> usize {
                regions
                    .iter()
                    .filter(|region| region.slides == slides && region.len > 0)
                    .map(|region| region.row_bytes)
                    .sum()
            };
            if whole + row(false) + row(true) > 0 {
                parts.push(format!(
                    "{name} {} MiB whole + {} a position + {} a kept row",
                    whole >> 20,
                    row(false),
                    row(true)
                ));
            }
        }
        eprintln!("lanes: by group, bytes: {}", parts.join("; "));
        match lanes.tight {
            Some(keep) => eprintln!(
                "lanes: window rings keep {keep} rows behind a lane's resume point (a saved point up to {SLIDE_KEEP} rows back), sliding {TIGHT_STEP} rows at a time"
            ),
            None => eprintln!(
                "lanes: window rings keep {SLIDE_KEEP} rows behind a lane's position, sliding {SLIDE_STEP} rows at a time"
            ),
        }
        self.lanes = Some(Box::new(lanes));
        self.positions_begun = 0;
        self.appended_rows.iter_mut().for_each(|count| *count = 0);
        self.select_lane(0)
    }

    /// Sizes the lanes' budget once setup is done, the same on every rank of the group.
    ///
    /// With no runtime.lane_memory_mb, each rank works out what its lanes may hold so its node
    /// keeps at most runtime.memory_utilization of its memory in use ([utilization_budget]), the
    /// ranks exchange it, and every rank takes the tightest ([agreed_budget]): every rank runs
    /// the same scheduler, so every rank must refuse the same growth. A fixed budget is checked
    /// instead: against the memory utilization when the profile sets one, else against what the
    /// rank has available, since a budget past it is not a refusal later but a node out of
    /// memory (the device loop stalls under reclaim).
    ///
    /// # Errors
    /// The tightest rank's lanes could not begin one sequence, a fixed budget the rank cannot
    /// back, or the exchange failing.
    pub(super) fn size_lanes(
        &mut self,
        rank: usize,
        world: usize,
        transport: &dyn sparkflash_comm::transport::Transport,
    ) -> Result<(), String> {
        let runtime = &sparkflash_model::active_profile().runtime;
        let max_positions = self.max_positions;
        let Some(lanes) = self.lanes.as_mut() else {
            return Ok(());
        };
        let chunk = lanes.pool.granularity();
        let share = runtime.memory_utilization();
        let host_node = sparkflash_kernels::cuda_driver::mem_total_kb()
            .zip(sparkflash_kernels::cuda_driver::mem_available_kb())
            .map(|(total, available)| ((total as usize) << 10, (available as usize) << 10));
        let vram_node = self.cuda.mem_info().map(|(free, total)| (total, free)).ok();
        let expert_offload = runtime.expert_offload.unwrap_or(false);
        let discrete = expert_offload
            || vram_node.is_some_and(|(vt, _)| host_node.is_none_or(|(ht, _)| vt < ht * 9 / 10));
        let node = if discrete {
            vram_node.or(host_node)
        } else {
            host_node
        };
        let held = lanes.pool.created() * chunk;
        let first_step = lanes
            .shape
            .chunks_for(ROW_QUANTUM.min(max_positions.max(1)), 0);
        let mut own =
            node.map(|(total, available)| utilization_budget(total, available, held, chunk, share));
        let stage_vram = runtime.expert_offload.unwrap_or(false)
            && runtime.stage_vram.unwrap_or(true);
        if expert_offload && runtime.lane_memory_mb.is_none()
            && let (Some((_, available)), Some(rank_mem)) = (node, own.as_mut())
        {
            let reserve = runtime
                .expert_vram_reserve_mb
                .unwrap_or(if stage_vram { 128 } else { 512 })
                << 20;
            let cap_bytes = if let Some(cache_mb) = runtime.expert_cache_mb {
                available.saturating_sub((cache_mb << 20).saturating_add(reserve))
            } else {
                // Split usable remaining VRAM between KV/state lanes and hot-expert caching. When
                // host-mapped GQA layers reduce VRAM KV pressure, ensure lanes can back up to
                // `max_positions` (e.g. 256K) while leaving generous VRAM for `ExpertCache`.
                let usable = available.saturating_sub(reserve);
                let min_cache = 512usize << 20;
                let max_for_lanes = usable.saturating_sub(min_cache).max(first_step * chunk);
                let target_bytes = if !lanes.host_grouped_layers.is_empty() {
                    lanes.peak_chunks(max_positions, 0) * chunk
                } else {
                    0
                };
                let desired = if target_bytes > 0 {
                    if stage_vram {
                        target_bytes.max(128usize << 20).min(2950 << 20)
                    } else {
                        target_bytes
                            .max(target_bytes.saturating_mul(lanes.count().min(4)).min(usable / 2))
                            .max(512usize << 20)
                            .min(2950 << 20)
                    }
                } else {
                    (usable * 60 / 100).min(2560 << 20)
                };
                desired.min(max_for_lanes)
            };
            let cap_chunks = (held.saturating_add(cap_bytes) / chunk.max(1)).max(first_step);
            rank_mem.budget = rank_mem.budget.min(cap_chunks);
        }
        if let Some(mb) = runtime.lane_memory_mb {
            let Some((_, available)) = node else {
                return Ok(());
            };
            if let (Some(own), Some(_)) = (own, runtime.memory_utilization)
                && lanes.pool.budget() > own.budget
            {
                return Err(format!(
                    "lanes: rank {rank}'s {mb} MiB lane budget is past the {share} memory \
                     utilization (runtime.memory_utilization, SPARKFLASH_MEMORY_UTILIZATION): with \
                     {} MiB of its {} MiB held outside the lanes after setup, its lanes may hold \
                     {} MiB; set runtime.lane_memory_mb (SPARKFLASH_LANE_MEMORY_MB) to at most that \
                     or leave it unset to take it",
                    own.outside_mib,
                    own.total_mib,
                    (own.budget * chunk) >> 20
                ));
            }
            refuse_unbackable(&lanes.pool, rank, available)?;
            let creatable = lanes.pool.creatable() * chunk;
            self.finalize_expert_cache(creatable)?;
            return Ok(());
        }
        // The node's memory unknown (no /proc/meminfo) keeps the provisional budget.
        let own = own.unwrap_or(RankMemory {
            budget: lanes.pool.budget(),
            outside_mib: 0,
            total_mib: 0,
        });
        let words = super::stated_draft::all_gather_u32_words(
            transport,
            &own.words(),
            world,
            LANE_BUDGET_SEQ,
        )?;
        let ranks: Vec<RankMemory> = words.chunks(3).map(RankMemory::from_words).collect();
        let ceiling = (lanes.count() * lanes.shape.stride).div_ceil(chunk);
        let (budget, tightest) = agreed_budget(&ranks, first_step, ceiling, chunk, share)?;
        lanes.pool.set_budget(budget);
        if rank == 0 {
            let tight = ranks[tightest];
            eprintln!(
                "lanes: a {} MiB budget on every rank, the {share} memory utilization of the \
                 tightest node (rank {tightest}: {} MiB of {} MiB held outside the lanes after \
                 setup; runtime.memory_utilization, SPARKFLASH_MEMORY_UTILIZATION, sets the share)",
                (lanes.pool.budget() * chunk) >> 20,
                tight.outside_mib,
                tight.total_mib
            );
        }
        if let Some((_, available)) = node {
            refuse_unbackable(&lanes.pool, rank, available)?;
        }
        let creatable = lanes.pool.creatable() * chunk;
        self.finalize_expert_cache(creatable)
    }

    /// Physical lane budget remaining for future KV/state growth (`creatable` chunks * granularity).
    pub(super) fn lane_creatable_bytes(&self) -> usize {
        self.lanes
            .as_ref()
            .map_or(0, |lanes| lanes.pool.creatable() * lanes.pool.granularity())
    }

    /// Points the run's sequence state at lane `lane`: its window ring, compressor rings, stores,
    /// index keys and drafter rings, and swaps its position counters in.
    ///
    /// # Errors
    /// No lanes, or a lane outside them.
    pub(super) fn select_lane(&mut self, lane: usize) -> Result<(), String> {
        let lanes = self.lanes.as_mut().ok_or("lanes: none attached")?;
        if lane >= lanes.count() {
            return Err(format!("lanes: lane {lane} of {}", lanes.count()));
        }
        if lanes.selected == lane {
            return Ok(());
        }
        if let Some(host) = lanes.host.get_mut(lanes.selected) {
            host.positions_begun = self.positions_begun;
            std::mem::swap(&mut host.appended_rows, &mut self.appended_rows);
        }
        let host = &mut lanes.host[lane];
        self.positions_begun = host.positions_begun;
        std::mem::swap(&mut host.appended_rows, &mut self.appended_rows);
        lanes.selected = lane;
        let pointers = lanes.pointers(lane);
        self.kv_ring_base = pointers.kv_ring;
        if let Some(ring) = self.seam_ring.as_mut() {
            ring.wkv = Deviceptr(pointers.wkv);
            ring.wgate = Deviceptr(pointers.wgate);
            ring.store_codes = Deviceptr(pointers.store_codes);
            ring.store_scales = Deviceptr(pointers.store_scales);
            ring.index_keys = Deviceptr(pointers.index_keys);
        }
        self.draft_rings = Some(pointers.draft);
        self.attn_window = AttentionWindow::default();
        Ok(())
    }

    /// The segments the step installed (empty for a single-lane step).
    pub(super) fn segments(&self) -> &[Seg] {
        &self.segs
    }

    /// The step's segments: the ones [Self::set_segments] installed, or the single sequence's
    /// rows p0..p0 + n on the selected state.
    pub(super) fn step_segs(&self, p0: usize, n: usize) -> Vec<Seg> {
        if self.segs.is_empty() {
            vec![Seg {
                lane: NO_LANE,
                p0,
                n,
                row0: 0,
            }]
        } else {
            self.segs.clone()
        }
    }

    /// Refuses a step while the planned lanes are not attached: the single sequence's own state
    /// is then a token allocation that the stages' `max_positions` strides overrun.
    pub(super) fn check_state(&self) -> Result<(), String> {
        if self.lanes.is_none() && self.sequence_rows < self.max_positions {
            return Err(format!(
                "layer device: the single sequence's state holds {} rows of the {}-position run, \
                 for lanes to replace before the first step",
                self.sequence_rows, self.max_positions
            ));
        }
        Ok(())
    }

    /// Selects `seg`'s lane (a single-sequence step's implicit segment selects nothing).
    pub(super) fn enter_seg(&mut self, seg: &Seg) -> Result<(), String> {
        self.enter_lane(seg.lane)
    }

    /// Selects lane `lane`, or nothing for [`NO_LANE`] (the state already selected).
    pub(super) fn enter_lane(&mut self, lane: usize) -> Result<(), String> {
        if lane == NO_LANE {
            Ok(())
        } else {
            self.select_lane(lane)
        }
    }

    /// Installs the segments the next rows step runs (empty: the single sequence again). Checks
    /// that they tile rows 0.. in order and that each lane appears once.
    pub(super) fn set_segments(&mut self, segs: &[Seg]) -> Result<(), String> {
        let mut next = 0;
        for (index, seg) in segs.iter().enumerate() {
            if seg.row0 != next || seg.n == 0 || seg.lane == NO_LANE {
                return Err(format!(
                    "rows: segment {index} {seg:?} does not continue at row {next}"
                ));
            }
            if segs[..index].iter().any(|other| other.lane == seg.lane) {
                return Err(format!("rows: lane {} has two segments", seg.lane));
            }
            next += seg.n;
        }
        self.segs.clear();
        self.segs.extend_from_slice(segs);
        Ok(())
    }

    /// Clears the step's segments: the next steps are the selected lane's alone.
    pub(super) fn clear_segments(&mut self) {
        self.segs.clear();
    }

    /// [DeviceLayer::begin_rows_device] for one step over several lanes' rows: `segs` tile the
    /// step's rows (the token ids at `ids`, in step order), each segment its lane's next positions.
    /// The segments stay installed for the step's layers, head and drafter seed.
    ///
    /// # Errors
    /// Segments that do not tile 1..=R_MAX rows, or a segment that does not continue its lane.
    pub(super) fn begin_rows_segments(
        &mut self,
        rows: &rows::RowsState,
        segs: &[Seg],
        embed: u64,
        ids: u64,
        exchange: (usize, usize),
    ) -> Result<usize, String> {
        self.set_segments(segs)?;
        let n: usize = segs.iter().map(|seg| seg.n).sum();
        if n > rows::R_MAX {
            self.segs.clear();
            return Err(format!(
                "rows: {n} rows of several lanes are more than {}",
                rows::R_MAX
            ));
        }
        for seg in segs {
            self.enter_seg(seg)?;
            self.check_begin(seg.p0, seg.n, rows::R_MAX)?;
        }
        self.upload_row_table(rows, segs)?;
        self.embed_rows_on_device(rows, embed, ids, n, n, 0, exchange, false)?;
        for seg in segs {
            self.enter_seg(seg)?;
            self.positions_begun = seg.p0 + seg.n;
        }
        Ok(n)
    }

    /// Sets lane `lane`'s multimodal rotary table for a sequence whose prompt holds `images`
    /// (their spans, in prompt order): on a stack whose rotary interleaves image positions (Qwen's
    /// mRoPE), each span's placeholders between its start and end delimiters, raster order over
    /// its merged grid ([sparkflash_ops::calls::mrope_words]); empty with no image or on any other
    /// stack, whose rows turn at their slots.
    ///
    /// # Errors
    /// No lanes, a span with rows between its placeholders (a separator the multimodal rotary
    /// has no position for), or the table's refusal, by name.
    pub(super) fn set_lane_rotary(
        &mut self,
        lane: usize,
        images: &[sparkflash_model::vision::ImageSpan],
    ) -> Result<(), String> {
        let turns = crate::plan::description()
            .values()
            .gqa
            .is_some_and(|geometry| geometry.mrope_interleaved && geometry.mrope_section.is_some());
        let words = if turns && !images.is_empty() {
            let placed = images
                .iter()
                .map(|span| {
                    let (rows, columns) = (span.grid.n_llm_h, span.grid.n_llm_w);
                    if span.len() != rows * columns + 2 {
                        return Err(format!(
                            "lanes: an image span of {} positions over a {rows}x{columns} grid \
                             holds rows the multimodal rotary has no position for",
                            span.len()
                        ));
                    }
                    Ok(sparkflash_ops::calls::MropeImage {
                        first: span.start + 1,
                        rows,
                        columns,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            sparkflash_ops::calls::mrope_words(&placed)
                .map_err(|error| format!("lanes: {error}"))?
        } else {
            Vec::new()
        };
        self.lanes
            .as_mut()
            .ok_or("lanes: none attached")?
            .set_rotary(lane, words)
    }

    /// Gives up lane `lane`'s memory (its state is gone: the lane starts again at position 0).
    ///
    /// # Errors
    /// No lanes, or a driver failure.
    pub(super) fn release_lane(&mut self, lane: usize) -> Result<(), String> {
        self.cuda.synchronize()?;
        let lanes = self.lanes.as_mut().ok_or("lanes: none attached")?;
        lanes.release(lane)?;
        if lanes.selected == lane {
            self.positions_begun = 0;
            self.appended_rows.iter_mut().for_each(|count| *count = 0);
        }
        Ok(())
    }

    /// Backs lane `lane` for `rows` positions; false when the budget cannot.
    ///
    /// # Errors
    /// No lanes, or a driver failure.
    pub(super) fn ensure_lane(&mut self, lane: usize, rows: usize) -> Result<bool, String> {
        self.lanes
            .as_mut()
            .ok_or("lanes: none attached")?
            .ensure(lane, rows)
    }

    /// Whether one sequence of `rows` positions can be backed at all ([`Lanes::fits`]); true
    /// without lanes.
    pub(super) fn lane_fits(&self, rows: usize, ahead: usize) -> bool {
        self.lanes
            .as_ref()
            .is_none_or(|lanes| lanes.fits(rows, ahead))
    }

    /// What the longest context holds at its peak ([`Lanes::peak_chunks`], in bytes) and the
    /// longest sequence the budget backs alone, a tick backing `ahead` rows past its position;
    /// None without lanes.
    pub(super) fn lane_reach(&self, ahead: usize) -> Option<(usize, usize)> {
        let lanes = self.lanes.as_ref()?;
        let peak = lanes.peak_chunks(self.max_positions, ahead) * lanes.shape.granularity;
        let (mut held, mut over) = (0, self.max_positions + 1);
        while held + 1 < over {
            let mid = held + (over - held) / 2;
            if lanes.fits(mid, ahead) {
                held = mid;
            } else {
                over = mid;
            }
        }
        Some((peak, held))
    }

    /// One lane's bytes over its positions, rounded up (0 without lanes).
    pub(super) fn lane_row_bytes(&self) -> usize {
        self.lanes.as_ref().map_or(0, |lanes| {
            lanes.shape.stride.div_ceil(self.max_positions.max(1))
        })
    }

    /// The lanes attached, or 0.
    pub(super) fn lane_count(&self) -> usize {
        self.lanes.as_ref().map_or(0, |lanes| lanes.count())
    }

    /// GQA layers backed in pinned `HostMapped` host RAM rather than VRAM.
    pub(super) fn host_grouped_layers(&self) -> &[usize] {
        self.lanes
            .as_ref()
            .map_or(&[], |lanes| lanes.host_grouped_layers.as_slice())
    }

    /// The physical bytes the lanes hold and may hold.
    pub(super) fn lane_memory(&self) -> (usize, usize) {
        self.lanes.as_ref().map_or((0, 0), |lanes| lanes.memory())
    }

    /// The rows lane `lane` has backed (0 without lanes).
    pub(super) fn lane_backed(&self, lane: usize) -> usize {
        self.lanes.as_ref().map_or(0, |lanes| lanes.backed(lane))
    }

    /// The first row lane `lane`'s window rings still back (0 without lanes).
    pub(super) fn lane_floor(&self, lane: usize) -> usize {
        self.lanes.as_ref().map_or(0, |lanes| lanes.floor(lane))
    }

    /// Where lane `lane` at position `pos` starts its window rings ([`Lanes::window_floor`], with
    /// the point its checkpoint holds); 0 without lanes.
    pub(super) fn lane_window_floor(&self, lane: usize, pos: usize) -> usize {
        self.lanes.as_ref().map_or(0, |lanes| {
            lanes.window_floor(pos, lanes.checkpoint(lane).and_then(Checkpoint::point))
        })
    }

    /// The rows a resume reads behind its start ([`Lanes::window_need`]).
    pub(super) fn lane_window_need(&self) -> usize {
        self.lanes.as_ref().map_or(
            2 * sparkflash_kernels::flash_mla_csa2_seq_launch::SWA_WINDOW,
            |lanes| lanes.window_need(),
        )
    }

    /// The rows a rewind may go back over the lanes' window rings ([`Lanes::window_slack`]).
    pub(super) fn lane_window_slack(&self) -> usize {
        self.lanes.as_ref().map_or(
            SLIDE_KEEP - 2 * sparkflash_kernels::flash_mla_csa2_seq_launch::SWA_WINDOW,
            |lanes| lanes.window_slack(),
        )
    }

    /// The chunks a running sequence of `rows` positions is counted for
    /// ([`Lanes::promised_chunks`]) and the budget's chunks; None without lanes.
    pub(super) fn lane_promise(&self, rows: usize, ahead: usize) -> Option<(usize, usize)> {
        let lanes = self.lanes.as_ref()?;
        Some((lanes.promised_chunks(rows, ahead), lanes.pool.budget()))
    }

    /// Gives back lane `lane`'s window ring rows below `floor` (waiting for the device first when
    /// that unmaps anything). Returns the chunks given back.
    ///
    /// # Errors
    /// No lanes, or a driver failure.
    pub(super) fn slide_lane(&mut self, lane: usize, floor: usize) -> Result<usize, String> {
        let lanes = self.lanes.as_ref().ok_or("lanes: none attached")?;
        if lanes.slid_chunks(lane, floor).is_empty() {
            return Ok(0);
        }
        self.cuda.synchronize()?;
        self.lanes
            .as_mut()
            .ok_or("lanes: none attached")?
            .slide(lane, floor)
    }

    /// Gives lane `dst` lane `src`'s state of positions `..rows`, a resume boundary `src` has run
    /// past: its window rings start at the higher of the two floors, and its position counters
    /// are `src`'s cut at `rows`, so it resumes at `rows` as if it had run them. False, copying
    /// nothing, when the budget cannot back `dst` that far.
    ///
    /// # Errors
    /// No lanes, a lane outside them, or a driver failure.
    pub(super) fn copy_lane_prefix(
        &mut self,
        dst: usize,
        src: usize,
        rows: usize,
    ) -> Result<bool, String> {
        let lanes = self.lanes.as_ref().ok_or("lanes: none attached")?;
        if dst == src || dst.max(src) >= lanes.count() {
            return Err(format!(
                "lanes: lane {src} to lane {dst} of {}",
                lanes.count()
            ));
        }
        let floor = lanes.floor(dst).max(lanes.floor(src));
        self.slide_lane(dst, floor)?;
        let lanes = self.lanes.as_mut().ok_or("lanes: none attached")?;
        if !lanes.copy_prefix(dst, src, rows, floor)? {
            return Ok(false);
        }
        let counts: Vec<usize> = if lanes.selected == src {
            &self.appended_rows
        } else {
            &lanes.host[src].appended_rows
        }
        .iter()
        .map(|&count| count.min(rows))
        .collect();
        if lanes.selected == dst {
            self.positions_begun = rows;
            self.appended_rows = counts;
            self.attn_window = AttentionWindow::default();
        } else {
            let host = &mut lanes.host[dst];
            host.positions_begun = rows;
            host.appended_rows = counts;
        }
        Ok(true)
    }
    /// What a lane hands a state store on this rank, or why it cannot ([Lanes::state_layout]):
    /// each compressed store owner's ratio, and the resume step a state goes at; then what
    /// `draft` keeps of the lane beside it ([DraftKept]).
    ///
    /// # Errors
    /// No lanes, or a lane part a store cannot carry.
    pub(super) fn lane_state_layout(
        &self,
        draft: Option<&StatedDraftState>,
    ) -> Result<LaneStateLayout, String> {
        let owner_ratios: Vec<usize> = self
            .kv_source_layers
            .iter()
            .map(|&layer| self.compress_ratio.get(layer).copied().unwrap_or(0))
            .collect();
        let layout = self
            .lanes
            .as_ref()
            .ok_or("lanes: none attached")?
            .state_layout(&owner_ratios, self.resume_step())?;
        Ok(
            match draft.map(|draft| draft.kept(self)).transpose()?.flatten() {
                Some(kept) => layout.with_draft(kept),
                None => layout,
            },
        )
    }

    /// The drafter a layout keeps a share of, or why it is not the one at hand.
    fn kept_draft<'d>(
        layout: &LaneStateLayout,
        draft: Option<&'d StatedDraftState>,
    ) -> Result<Option<&'d StatedDraftState>, String> {
        match (layout.draft(), draft) {
            (None, _) => Ok(None),
            (Some(_), Some(draft)) => Ok(Some(draft)),
            (Some(kept), None) => Err(format!(
                "lanes: the state layout keeps the {} drafter's rows, and no drafter is at hand",
                kept.name
            )),
        }
    }

    /// Positions `[first, first + count)` of lane `lane`'s rows, part by part, after the device
    /// finished every write queued to them.
    ///
    /// # Errors
    /// No lanes, rows the lane does not back, or a driver failure.
    pub(super) fn export_lane_rows(
        &self,
        layout: &LaneStateLayout,
        lane: usize,
        first: usize,
        count: usize,
        out: &mut [u8],
        draft: Option<&StatedDraftState>,
    ) -> Result<(), String> {
        let draft = Self::kept_draft(layout, draft)?;
        self.cuda.synchronize()?;
        self.lanes
            .as_ref()
            .ok_or("lanes: none attached")?
            .export_rows(layout, lane, first, count, out)?;
        match draft {
            Some(draft) => draft.export_kept_rows(
                self,
                lane,
                first,
                count,
                &mut out[count * layout.lane_row_bytes()..],
            ),
            None => Ok(()),
        }
    }

    /// Lane `lane`'s point at `at` ([LaneStateLayout]): the recurrent state its checkpoint keeps
    /// for `at`, packed (nothing for a stack with no recurrent block), then its window rows
    /// before `at`.
    ///
    /// # Errors
    /// A point off the layout's step, a checkpoint that holds another point, window rows the lane
    /// no longer backs, or a driver failure.
    pub(super) fn export_lane_point(
        &self,
        layout: &LaneStateLayout,
        lane: usize,
        at: usize,
        draft: Option<&StatedDraftState>,
    ) -> Result<Vec<u8>, String> {
        let draft = Self::kept_draft(layout, draft)?;
        if let Some(why) = layout.misaligned(at, 0) {
            return Err(why);
        }
        let lanes = self.lanes.as_ref().ok_or("lanes: none attached")?;
        let mut point = match lanes.checkpoint(lane) {
            Some(checkpoint) => checkpoint
                .read(self.cuda, None, at)
                .map_err(|error| format!("lanes: lane {lane}: {error}"))?,
            None if lanes.checkpoints.is_empty() => Vec::new(),
            None => return Err(format!("lanes: no checkpoint for lane {lane}")),
        };
        if !layout.recent.is_empty() {
            self.cuda.synchronize()?;
            point.reserve(layout.recent_bytes());
            lanes.export_recent(layout, lane, at, &mut point)?;
        }
        if let Some(draft) = draft {
            point.extend(draft.export_kept_point(self, lane, at)?);
        }
        Ok(point)
    }

    /// Makes lane `lane` the one that ran `rows` positions whose state is `pages` (whole
    /// [Self::export_lane_rows] blocks of `page_rows` positions, one after another), `partial`
    /// (the rows past them) and `point` ([Self::export_lane_point]'s at `rows`): it backs them,
    /// takes the rows, keeps the recurrent state in its checkpoint, where a prompt resumes from
    /// it ([Self::recurrent_resume]), and puts the window rows back, its window rings starting
    /// at the first of them. The lane must hold nothing a running sequence reads. False,
    /// writing nothing, when the budget cannot back the rows.
    ///
    /// # Errors
    /// No lanes, bytes that are not this layout's, or a driver failure (the lane then holds
    /// nothing a prompt resumes from).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn import_lane(
        &mut self,
        layout: &LaneStateLayout,
        lane: usize,
        rows: usize,
        page_rows: usize,
        pages: &[u8],
        partial: &[u8],
        point: &[u8],
        draft: Option<&StatedDraftState>,
    ) -> Result<bool, String> {
        let draft = Self::kept_draft(layout, draft)?;
        let whole = rows / page_rows * page_rows;
        if pages.len() != whole * layout.row_bytes
            || partial.len() != (rows - whole) * layout.row_bytes
            || point.len() != layout.point_bytes
        {
            return Err(format!(
                "lanes: a state of {rows} positions brought {} + {} row bytes and {} point bytes, \
                 not {} + {} and {}",
                pages.len(),
                partial.len(),
                point.len(),
                whole * layout.row_bytes,
                (rows - whole) * layout.row_bytes,
                layout.point_bytes
            ));
        }
        if let Some(why) = layout.misaligned(rows, 0) {
            return Err(why);
        }
        let (recurrent, rest) = point.split_at(layout.checkpoint_bytes);
        let (recent, drafted) = rest.split_at(layout.recent_bytes());
        if !layout.recent.is_empty() {
            // The rows below the window rows are never read: nothing backs them.
            self.cuda.synchronize()?;
            self.lanes
                .as_mut()
                .ok_or("lanes: none attached")?
                .slide(lane, rows.saturating_sub(layout.recent_rows))?;
        }
        if !self.ensure_lane(lane, rows)? {
            return Ok(false);
        }
        self.cuda.synchronize()?;
        let cuda = self.cuda;
        let lanes = self.lanes.as_mut().ok_or("lanes: none attached")?;
        for (page, bytes) in pages.chunks_exact(page_rows * layout.row_bytes).enumerate() {
            lanes.import_rows(layout, lane, page * page_rows, page_rows, bytes)?;
        }
        if rows > whole {
            lanes.import_rows(layout, lane, whole, rows - whole, partial)?;
        }
        if !layout.recent.is_empty() {
            lanes.import_recent(layout, lane, rows, recent)?;
        }
        if let Some(checkpoint) = lanes.checkpoints.get_mut(lane) {
            checkpoint
                .write(cuda, None, rows, recurrent)
                .map_err(|error| format!("lanes: lane {lane}: {error}"))?;
        }
        if let Some(draft) = draft {
            // The drafter's rows follow the lane's in each run of positions.
            let lane_bytes = layout.lane_row_bytes();
            let runs = pages
                .chunks_exact(page_rows * layout.row_bytes)
                .enumerate()
                .map(|(page, bytes)| (page * page_rows, page_rows, bytes))
                .chain((rows > whole).then_some((whole, rows - whole, partial)));
            for (first, count, bytes) in runs {
                draft.import_kept_rows(self, lane, first, count, &bytes[count * lane_bytes..])?;
            }
            draft.import_kept_point(self, lane, rows, drafted)?;
        }
        let lanes = self.lanes.as_mut().ok_or("lanes: none attached")?;
        if lanes.selected == lane {
            self.attn_window = AttentionWindow::default();
            self.positions_begun = rows;
            self.appended_rows
                .iter_mut()
                .for_each(|count| *count = rows);
        } else {
            let host = &mut lanes.host[lane];
            host.positions_begun = rows;
            host.appended_rows
                .iter_mut()
                .for_each(|count| *count = rows);
        }
        Ok(true)
    }

    /// Whether the lanes hold recurrent state: the stack has a Gated DeltaNet block.
    pub(super) fn has_recurrent(&self) -> bool {
        self.lanes
            .as_ref()
            .is_some_and(|lanes| !lanes.checkpoints.is_empty())
    }

    /// The bytes one lane's live recurrent state holds (0 for a stack with no recurrent block).
    pub(super) fn recurrent_bytes(&self) -> usize {
        self.lanes
            .as_ref()
            .map_or(0, |lanes| lanes.recurrent_sizes.iter().sum())
    }

    /// The position lane `lane`'s recurrent checkpoint holds, when it holds one.
    pub(super) fn recurrent_point(&self, lane: usize) -> Option<usize> {
        self.lanes
            .as_ref()
            .and_then(|lanes| lanes.checkpoint(lane))
            .and_then(Checkpoint::point)
    }

    /// Puts lane `lane`'s recurrent state at `start`, the position its rows resume from
    /// ([sparkflash_runtime::tick::recurrent_start]): zero at 0 (the checkpoint forgets its
    /// point, a prompt from the start saves its own), else the checkpoint's copy, which must hold
    /// `start`. Nothing for a stack with no recurrent block. The lane must be backed.
    ///
    /// # Errors
    /// A start that is neither 0 nor the checkpoint's point, or a driver failure.
    pub(super) fn recurrent_resume(&mut self, lane: usize, start: usize) -> Result<(), String> {
        let cuda = self.cuda;
        let Some(lanes) = self
            .lanes
            .as_mut()
            .filter(|lanes| !lanes.checkpoints.is_empty())
        else {
            return Ok(());
        };
        let live = lanes.checkpoint_live(lane);
        let checkpoint = lanes
            .checkpoints
            .get_mut(lane)
            .ok_or_else(|| format!("lanes: no checkpoint for lane {lane}"))?;
        if start == 0 {
            checkpoint.forget();
            for (region, &bytes) in live.iter().zip(&lanes.checkpoint_sizes) {
                cuda.memset_d8_async(*region, 0, bytes)?;
            }
            return Ok(());
        }
        checkpoint
            .restore(cuda, None, &live, start)
            .map_err(|error| format!("lanes: lane {lane} resumes at {start}: {error}"))
    }

    /// Saves lane `lane`'s recurrent state as the state after `point` positions: the prefill's
    /// save at its resume boundary below the prompt's end. Nothing for a stack with no recurrent
    /// block.
    ///
    /// # Errors
    /// A driver failure.
    pub(super) fn recurrent_save(&mut self, lane: usize, point: usize) -> Result<(), String> {
        let cuda = self.cuda;
        let Some(lanes) = self
            .lanes
            .as_mut()
            .filter(|lanes| !lanes.checkpoints.is_empty())
        else {
            return Ok(());
        };
        let live = lanes.checkpoint_live(lane);
        lanes
            .checkpoints
            .get_mut(lane)
            .ok_or_else(|| format!("lanes: no checkpoint for lane {lane}"))?
            .save(cuda, None, &live, point)
            .map_err(|error| format!("lanes: lane {lane} saves at {point}: {error}"))
    }

    /// Gives lane `dst` lane `src`'s recurrent state at `point`, the point `src`'s checkpoint
    /// holds and the adopted prefix's length: `dst`'s live regions and its checkpoint, so it
    /// resumes there and may resume there again. Nothing for a stack with no recurrent block.
    ///
    /// # Errors
    /// A point `src` does not hold, or a driver failure.
    pub(super) fn recurrent_adopt(
        &mut self,
        dst: usize,
        src: usize,
        point: usize,
    ) -> Result<(), String> {
        let cuda = self.cuda;
        let Some(lanes) = self
            .lanes
            .as_mut()
            .filter(|lanes| !lanes.checkpoints.is_empty())
        else {
            return Ok(());
        };
        let live = lanes.checkpoint_live(dst);
        lanes
            .checkpoint(src)
            .ok_or_else(|| format!("lanes: no checkpoint for lane {src}"))?
            .restore(cuda, None, &live, point)
            .map_err(|error| format!("lanes: lane {dst} adopts lane {src} at {point}: {error}"))?;
        self.recurrent_save(dst, point)
    }

    /// Commits pass row `row`'s recurrent snapshots into lane `lane`'s live regions: the state
    /// after the last row a verify kept. Nothing for a stack with no recurrent block.
    ///
    /// # Errors
    /// A rows state without a snapshot slab, or a driver failure.
    pub(super) fn commit_recurrent(
        &self,
        rows: &super::rows::RowsState,
        lane: usize,
        row: usize,
    ) -> Result<(), String> {
        let Some(lanes) = self
            .lanes
            .as_ref()
            .filter(|lanes| !lanes.checkpoints.is_empty())
        else {
            return Ok(());
        };
        rows.recurrent
            .as_ref()
            .and_then(|recurrent| recurrent.snapshots.as_ref())
            .or_else(|| {
                rows.stated
                    .as_ref()
                    .and_then(|stated| stated.block.as_ref())
                    .and_then(|block| block.snapshots.as_ref())
            })
            .ok_or("lanes: a verify kept fewer rows than it ran over a rows state with no snapshot slab")?
            .commit(self.cuda, None, row, &lanes.recurrent_live(lane))
            .map_err(|error| format!("lanes: lane {lane} commits row {row}: {error}"))
    }
}

/// One rank's memory as [DeviceLayer::size_lanes] exchanges it: the chunks its lanes may hold
/// at the memory utilization, and what the node holds outside the lanes after setup, of its
/// total.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RankMemory {
    /// The chunks the rank's lanes may hold.
    pub(super) budget: usize,
    /// The MiB in use on the node outside the lanes' chunks.
    pub(super) outside_mib: usize,
    /// The node's MiB.
    pub(super) total_mib: usize,
}

impl RankMemory {
    fn words(self) -> [u32; 3] {
        let word = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        [
            word(self.budget),
            word(self.outside_mib),
            word(self.total_mib),
        ]
    }

    fn from_words(words: &[u32]) -> Self {
        Self {
            budget: words[0] as usize,
            outside_mib: words[1] as usize,
            total_mib: words[2] as usize,
        }
    }
}

/// What a rank's lanes may hold, in chunks of `chunk` bytes, so that its node of `total` bytes
/// keeps at most `share` of them in use: what is in use now (`total - available`), less the
/// `held` bytes the lanes' chunks hold already, is the rest of the serve and the system.
pub(super) fn utilization_budget(
    total: usize,
    available: usize,
    held: usize,
    chunk: usize,
    share: f64,
) -> RankMemory {
    let outside = total.saturating_sub(available).saturating_sub(held);
    let allowed = (share * total as f64) as usize;
    RankMemory {
        budget: allowed.saturating_sub(outside) / chunk.max(1),
        outside_mib: outside >> 20,
        total_mib: total >> 20,
    }
}

/// The budget every rank takes, in chunks, and the rank that sets it: the tightest rank's, at
/// most `ceiling` (every chunk the lanes could map).
///
/// # Errors
/// The tightest rank's lanes could not begin one sequence (`first_step` chunks), naming the
/// share that would let them.
pub(super) fn agreed_budget(
    ranks: &[RankMemory],
    first_step: usize,
    ceiling: usize,
    chunk: usize,
    share: f64,
) -> Result<(usize, usize), String> {
    let (tightest, tight) = ranks
        .iter()
        .enumerate()
        .min_by_key(|(_, rank)| rank.budget)
        .ok_or("lanes: no rank's memory to size the lanes by")?;
    if tight.budget < first_step {
        let need = ((tight.outside_mib << 20) + first_step * chunk) as f64
            / (tight.total_mib.max(1) << 20) as f64;
        let raise = if need <= 1.0 {
            format!(
                "raise runtime.memory_utilization (SPARKFLASH_MEMORY_UTILIZATION) to at least {:.2}",
                (need * 100.0).ceil() / 100.0
            )
        } else {
            "the node cannot hold one sequence beside this serve".to_owned()
        };
        return Err(format!(
            "lanes: rank {tightest}'s node holds {} MiB of its {} MiB outside the lanes after \
             setup, so at the {share} memory utilization its lanes may hold {} MiB, less than the \
             {} MiB one sequence begins with; {raise}",
            tight.outside_mib,
            tight.total_mib,
            (tight.budget * chunk) >> 20,
            (first_step * chunk) >> 20
        ));
    }
    Ok((tight.budget.min(ceiling), tightest))
}

/// Refuses a budget `pool` could not back on a rank with `available` bytes: the chunks it may
/// still create past them.
fn refuse_unbackable(pool: &ChunkPool, rank: usize, available: usize) -> Result<(), String> {
    let chunk = pool.granularity();
    let (budget, to_map) = (pool.budget() * chunk, pool.creatable() * chunk);
    if rank == 0 {
        eprintln!(
            "memory: lanes may still map {} MiB of their {} MiB budget; MemAvailable {} MiB after setup",
            to_map >> 20,
            budget >> 20,
            available >> 20
        );
    }
    if to_map > available {
        return Err(format!(
            "lanes: rank {rank}'s {} MiB lane budget leaves {} MiB to map as sequences grow and \
             the rank has {} MiB available after setup; set runtime.lane_memory_mb \
             (SPARKFLASH_LANE_MEMORY_MB) to at most {} MiB",
            budget >> 20,
            to_map >> 20,
            available >> 20,
            (budget - (to_map - available)) >> 20
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lanes_take_what_the_share_leaves_and_every_rank_the_tightest() {
        const MIB: usize = 1 << 20;
        let chunk = 2 * MIB;
        // 100 GiB node, 20 GiB available after setup, 1 GiB of it already lane chunks: the serve
        // and the system hold 79 GiB, and 95% leaves the lanes 16 GiB.
        let total = 100 << 30;
        let own = utilization_budget(total, 20 << 30, 1 << 30, chunk, 0.95);
        assert_eq!(own.outside_mib, 79 * 1024);
        assert_eq!(own.total_mib, 100 * 1024);
        assert_eq!(own.budget, (95 * total / 100 - (79 << 30)) / chunk);
        let words = own.words();
        assert_eq!(RankMemory::from_words(&words), own);
        let tight = utilization_budget(total, 12 << 30, 1 << 30, chunk, 0.95);
        let ranks = [own, tight, own, own];
        assert_eq!(
            agreed_budget(&ranks, 4, usize::MAX, chunk, 0.95),
            Ok((tight.budget, 1))
        );
        // Every chunk the lanes could map caps it.
        assert_eq!(agreed_budget(&ranks, 4, 100, chunk, 0.95), Ok((100, 1)));
        // A node already past the share cannot begin a sequence: refused, naming the share.
        let full = utilization_budget(total, 4 << 30, 0, chunk, 0.95);
        assert_eq!(full.budget, 0);
        let refusal = agreed_budget(&[own, full], 4, usize::MAX, chunk, 0.95).unwrap_err();
        assert!(
            refusal.contains("rank 1's node holds 98304 MiB"),
            "{refusal}"
        );
        assert!(refusal.contains("at least 0.97"), "{refusal}");
        let none = utilization_budget(total, 0, 0, chunk, 0.95);
        let refusal = agreed_budget(&[none], 4, usize::MAX, chunk, 0.95).unwrap_err();
        assert!(refusal.contains("cannot hold one sequence"), "{refusal}");
    }

    #[test]
    fn a_state_goes_a_row_at_a_time_only_on_its_step_and_its_index_key_groups() {
        let layout = LaneStateLayout {
            parts: vec![(0, 256, 1), (4096, 512, 2)],
            row_bytes: 512,
            point_bytes: 3 * 528,
            checkpoint_bytes: 0,
            recent: vec![(8192, 512), (16384, 16)],
            recent_rows: 3,
            step: 2,
            replicated: true,
            signature: String::new(),
            draft: None,
        };
        assert_eq!(layout.recent_bytes(), 3 * 528);
        assert!(layout.misaligned(64, 64).is_none());
        assert!(layout.misaligned(64, 0).is_none());
        assert!(layout.misaligned(63, 0).is_some());
        assert!(layout.misaligned(64, 3).is_some());
        let mut ungrouped = layout.clone();
        ungrouped.parts = vec![(0, 256, 1)];
        ungrouped.step = 1;
        assert!(ungrouped.misaligned(63, 1).is_none());
    }

    /// Offsets that name no lane part of the single-sequence layout: the tests below lay out
    /// only the blocks they name.
    fn bare_offsets(kept: KeptBlocks) -> Offsets {
        Offsets {
            kv_ring: 0,
            wkv: usize::MAX,
            wgate: usize::MAX,
            store_codes: 0,
            store_scales: 0,
            index_keys: 0,
            index_key_span: 0,
            draft: Vec::new(),
            grouped: Vec::new(),
            grouped_index: Vec::new(),
            recurrent: Vec::new(),
            ple: Vec::new(),
            absorbed: Vec::new(),
            relative: Vec::new(),
            dflare: None,
            kept,
        }
    }

    /// One absorbed block with E4M3 latents and a pooled indexer, as GLM-5.3-Flash lays it out.
    fn absorbed_lane(
        key_row: usize,
        pool: usize,
    ) -> (Vec<sparkflash_kernels::lane_memory::Region>, Offsets) {
        let mut layout = Layout::default();
        let plan = super::super::stated::AbsorbedRegionPlan {
            layer: 0,
            latent_row_bytes: 512,
            scale_row_bytes: Some(16),
            indexer: Some((key_row, pool)),
        };
        let [latent, scales, keys, gates, pooled] = plan_absorbed_regions(&mut layout, 4096, plan);
        let kept = KeptBlocks {
            absorbed_rows: latent.into_iter().chain(scales).collect(),
            absorbed_pooled: vec![(pooled.unwrap(), key_row, pool)],
            absorbed_open: keys.into_iter().chain(gates).collect(),
            ..KeptBlocks::default()
        };
        (layout.finish(1, 1).regions, bare_offsets(kept))
    }

    #[test]
    fn an_absorbed_block_keeps_its_latents_and_pooled_keys_and_leaves_the_open_pool() {
        let (regions, offsets) = absorbed_lane(512, 4);
        let shape = KeptShape {
            regions: &regions,
            offsets: &offsets,
            checkpoint_sizes: None,
            window_need: 128,
        };
        let layout = kept_layout(shape, &[], 4).expect("an absorbed block is carried");
        let rows: Vec<_> = layout
            .parts
            .iter()
            .map(|&(_, row, per)| (row, per))
            .collect();
        assert_eq!(rows, [(512, 1), (16, 1), (512, 4)]);
        assert_eq!(layout.row_bytes, 512 + 16 + 128);
        // The raw keys and gates stay behind, so a point is a whole number of pools.
        assert_eq!(layout.step, 4);
        assert!(layout.recent.is_empty());
        assert_eq!(layout.point_bytes, 0);
        // Every rank writes the same latent from the same rows.
        assert!(layout.replicated);
        assert!(layout.misaligned(8, 16).is_none());
        assert!(layout.misaligned(2, 4).is_some());

        let (regions, offsets) = absorbed_lane(510, 4);
        let shape = KeptShape {
            regions: &regions,
            offsets: &offsets,
            checkpoint_sizes: None,
            window_need: 128,
        };
        assert!(kept_layout(shape, &[], 4).is_err());
    }

    #[test]
    fn a_sliding_grouped_block_carries_its_window_in_the_point_and_a_full_one_its_rows() {
        let mut layout = Layout::default();
        let mut kept = KeptBlocks::default();
        // A full layer's keys and values, a row a position, then a sliding layer's rings (doc 12
        // L6).
        let full = (
            layout.part(4096 * 512, 512, 0),
            layout.part(4096 * 512, 512, 0),
        );
        let mut ring = || {
            let first = layout.reserve(4096 * 512);
            layout.window(first, 4096 * 512, 512);
            kept.windows.push(first);
            first
        };
        let sliding = (ring(), ring());
        let regions = layout.finish(1, 1).regions;
        let mut offsets = bare_offsets(kept);
        offsets.grouped = vec![Some(full), Some(sliding)];
        let shape = KeptShape {
            regions: &regions,
            offsets: &offsets,
            checkpoint_sizes: None,
            window_need: 544,
        };
        let layout = kept_layout(shape, &[], 1).expect("a sliding grouped block is carried");
        let rows: Vec<_> = layout
            .parts
            .iter()
            .map(|&(offset, row, per)| (offset, row, per))
            .collect();
        assert_eq!(rows, [(full.0, 512, 1), (full.1, 512, 1)]);
        assert_eq!(
            layout.recent,
            [(sliding.0, 512), (sliding.1, 512)],
            "the sliding layer's rows ride the point"
        );
        assert_eq!(layout.recent_rows, 544);
        assert_eq!(layout.point_bytes, 544 * 1024);
        assert!(!layout.replicated);
    }

    #[test]
    fn a_relative_block_keeps_its_caches_and_tables_and_carries_its_window_in_the_point() {
        let mut layout = Layout::default();
        let mut kept = KeptBlocks::default();
        // A full layer's key and value caches, then a sliding layer's rings, a history (touched
        // whole, riding the checkpoint) and two kv heads' key tables.
        for _ in 0..2 {
            kept.relative_rows.push(layout.part(4096 * 256, 256, 0));
        }
        for _ in 0..2 {
            let first = layout.reserve(4096 * 256);
            layout.window(first, 4096 * 256, 256);
            kept.windows.push(first);
        }
        layout.state(1000);
        let first = layout.reserve(2 * 4096 * 4);
        for head in 0..2 {
            layout.region(first + head * 4096 * 4, 4096 * 4, 4, 0);
            kept.relative_rows.push(first + head * 4096 * 4);
        }
        let regions = layout.finish(1, 1).regions;
        let offsets = bare_offsets(kept);
        let shape = KeptShape {
            regions: &regions,
            offsets: &offsets,
            checkpoint_sizes: Some(&[1000]),
            window_need: 1024,
        };
        let layout = kept_layout(shape, &[], 1).expect("a relative block is carried");
        let rows: Vec<_> = layout
            .parts
            .iter()
            .map(|&(_, row, per)| (row, per))
            .collect();
        assert_eq!(rows, [(256, 1), (256, 1), (4, 1), (4, 1)]);
        assert_eq!(
            layout
                .recent
                .iter()
                .map(|&(_, row)| row)
                .collect::<Vec<_>>(),
            [256, 256]
        );
        assert_eq!(layout.recent_rows, 1024);
        assert_eq!(layout.step, 1);
        assert_eq!(layout.point_bytes, 1000 + 1024 * 512);
        // A rank holds its own heads' rows.
        assert!(!layout.replicated);
    }

    #[test]
    fn a_part_no_block_names_is_refused() {
        let mut layout = Layout::default();
        layout.part(4096 * 64, 64, 0);
        let regions = layout.finish(1, 1).regions;
        let offsets = bare_offsets(KeptBlocks::default());
        let shape = KeptShape {
            regions: &regions,
            offsets: &offsets,
            checkpoint_sizes: None,
            window_need: 0,
        };
        let error = kept_layout(shape, &[], 1).expect_err("an unnamed part is refused");
        assert!(error.contains("cannot carry"), "{error}");
    }

    #[test]
    fn a_drafter_share_adds_its_rows_and_point_and_its_pools_align_the_runs() {
        let (regions, offsets) = absorbed_lane(512, 4);
        let shape = KeptShape {
            regions: &regions,
            offsets: &offsets,
            checkpoint_sizes: None,
            window_need: 128,
        };
        let lane = kept_layout(shape, &[], 1).unwrap();
        let mut unstepped = lane.clone();
        unstepped.step = 1;
        unstepped.parts.truncate(2);
        unstepped.row_bytes = 528;
        let drafted = unstepped.clone().with_draft(DraftKept {
            parts: vec![(512, 1), (16, 1), (512, 8)],
            point_bytes: 4 * 4096,
            name: "MTP",
        });
        assert_eq!(drafted.row_bytes, 528 + 528 + 64);
        assert_eq!(drafted.lane_row_bytes(), 528);
        assert_eq!(drafted.point_bytes, unstepped.point_bytes + 4 * 4096);
        assert!(drafted.signature.contains("MTP rows"));
        assert_ne!(drafted.signature, unstepped.signature);
        assert!(unstepped.misaligned(3, 5).is_none());
        assert!(drafted.misaligned(4, 8).is_some());
        assert!(drafted.misaligned(8, 16).is_none());
        assert!(drafted.replicated);
    }

    #[test]
    fn a_tight_floor_keeps_the_rows_behind_the_saved_point_until_it_is_too_far_back() {
        // No saved point: the rows behind the position.
        assert_eq!(tight_floor(100_000, None, 2048), 97_280);
        // A saved point a reply behind the position: the rows behind the point, whatever the
        // reply's length, so a resume at the point always finds its window.
        assert_eq!(tight_floor(100_000, Some(96_000), 2048), 93_184);
        assert_eq!(tight_floor(96_000 + SLIDE_KEEP, Some(96_000), 2048), 93_184);
        // Past SLIDE_KEEP rows the point is no longer kept.
        let pos = 96_000 + SLIDE_KEEP + 1;
        assert_eq!(
            tight_floor(pos, Some(96_000), 2048),
            (pos - 2048) / 1024 * 1024
        );
        // A point above the position (the lane resumed below it) holds nothing up, and a short
        // sequence keeps every row.
        assert_eq!(tight_floor(1000, Some(5000), 2048), 0);
        assert_eq!(tight_floor(3000, Some(2900), 2048), 0);
        // A floor is a whole number of steps and never past what a resume at the anchor reads.
        for pos in [2048usize, 5000, 77_777, 1_000_000] {
            for point in [None, Some(pos - 1), Some(pos.saturating_sub(9000))] {
                let floor = tight_floor(pos, point, 2048);
                assert_eq!(floor % TIGHT_STEP, 0);
                assert!(floor + 2048 <= point.unwrap_or(pos).min(pos).max(2048));
            }
        }
    }
}
