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
//
//! Stated-stack drafting on the base (docs/engine/08-glm-on-the-base.md D1–D3):
//!
//! - D1: GLM's MTP layer (`mtp.0.*`) run as a stated draft stack using the base's own
//!   `AbsorbedMla`, `PooledIndexer`, `Router`, and `stated_ffn` bodies.
//! - D2: DFlash 2 drafter (`sparkflash_ops::dflash::GpuDflash2`) attached when
//!   `active_profile().speculation.drafter` (`SPARKFLASH_DRAFTER`) names a drafter directory.
//! - D3: E4M3 copy of this rank's BF16 LM head slice (`GpuMatE4m3::quantize`) shared by DFlash 2
//!   and (when `drafter.head_fp8()` is on) GLM's MTP layer.

use super::draft::{DraftBlock, Drafts, KeepDrafting};
use super::rows::{LaneSegment, RowsCx, RowsState, TiledLinear, span};
use super::stated::{
    ACTIVATION_TILE, AbsorbedTensors, FfnTensors, IndexerTensors, LowRankMix, Mlp, StatedRoute,
    slice,
};
use super::*;
use sparkflash_kernels::cuda_driver::Kernel;
use sparkflash_kernels::images::Image;
use sparkflash_model::backend::BackendError;
use sparkflash_model::dflash2::DraftTarget;
use sparkflash_ops::calls;
use sparkflash_ops::dflash::{DraftDevice, DraftScratch, GpuDflash2};
use sparkflash_ops::gemv::{
    GemvDevice, GpuMat, GpuMatE4m3, TILED_GEMV_BLOCKS, TILED_GEMV_PARTIALS, gemv_e4m3,
};
use sparkflash_ops::plan::Precision;
use sparkflash_ops::roles::{
    AbsorbedGeometry, Bound, JoinedEntry, JoinedEntryRows, KernelTable, Launcher, LowRankGeometry,
    StreamEntry, StreamEntryRows, StreamEntryWeights, StreamFold,
};
use sparkflash_ops::tiled::TiledMatrix;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;

/// Quantises this rank's BF16 `lm_head.weight` slice in `arena` to a row-scaled E4M3 matrix (D3).
pub(super) fn quantize_lm_head_e4m3(
    cuda: &Cuda,
    arena: &sparkflash_device::arena::ResidentArena,
    quantize_kernel: Kernel,
    local_vocab: usize,
    dim: usize,
    allocations: &mut Vec<Deviceptr>,
) -> Result<GpuMatE4m3, String> {
    let lm_head = slice(arena, "head.weight")?;
    let expected = local_vocab * dim * 2;
    if lm_head.bytes != expected {
        return Err(format!(
            "stated draft head: head.weight holds {} bytes, not [{local_vocab}, {dim}] BF16",
            lm_head.bytes
        ));
    }
    let mat = GpuMat {
        pointer: lm_head.ptr,
        rows: local_vocab,
        columns: dim,
    };
    let mut bytes = 0usize;
    let head = GpuMatE4m3::quantize(cuda, quantize_kernel, &mat, &mut bytes)
        .map_err(|error| format!("stated draft head: {error}"))?;
    allocations.push(head.weight);
    allocations.push(head.scales);
    Ok(head)
}

/// The first `k` drafts of a block and their confidences from the selector's `2 * block_size`
/// words: q4d_select writes the block's `block_size - 1` drafts from word 0 and their
/// confidences from word `block_size`. The anchor is not among them.
fn selected_drafts(raw: &[u8], block_size: usize, k: usize) -> Drafts {
    let word =
        |i: usize| u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
    let ids = (0..k).map(word).collect();
    let probs = (0..k)
        .map(|i| f32::from_bits(word(block_size + i)))
        .collect();
    (ids, probs)
}

/// Resolves the full `[vocab, dim]` BF16 embedding table on device: either directly from the
/// arena when the layout replicates `embed.weight` (`split = "whole"`), or from
/// `device.embed_table` when replicated during open.
pub(super) fn resolve_embed_table(
    device: &DeviceLayer<'_>,
    arena: &sparkflash_device::arena::ResidentArena,
) -> Result<Deviceptr, String> {
    let values = crate::plan::description().values();
    let whole_bytes = values.vocab_size * values.dim * 2;
    if let Some(s) = arena.slice("embed.weight")
        && s.bytes == whole_bytes
    {
        return Ok(s.ptr);
    }
    device.embed_table.map(Deviceptr).ok_or_else(|| {
        "stated draft: full embed.weight table is not resident on device".to_string()
    })
}

/// All-gathers a `count`-element slice of 32-bit values across `world` ranks through `transport`.
pub(super) fn all_gather_u32_words(
    transport: &dyn sparkflash_comm::transport::Transport,
    local: &[u32],
    world: usize,
    seq: u64,
) -> Result<Vec<u32>, String> {
    if world <= 1 {
        return Ok(local.to_vec());
    }
    let mut local_u16 = Vec::with_capacity(local.len() * 2);
    for &w in local {
        local_u16.push((w & 0xFFFF) as u16);
        local_u16.push((w >> 16) as u16);
    }
    let mut out_u16 = vec![0u16; local_u16.len() * world];
    transport
        .all_gather_bf16(&local_u16, &mut out_u16, seq)
        .map_err(|error| format!("stated draft gather: {error}"))?;
    let mut out = Vec::with_capacity(local.len() * world);
    for pair in out_u16.as_chunks::<2>().0 {
        out.push(u32::from(pair[0]) | (u32::from(pair[1]) << 16));
    }
    Ok(out)
}

/// Lightweight `GemvDevice` / `DraftDevice` adapter over `DeviceLayer` + `RowsState`.
pub(super) struct StatedDraftDevice<'a, 'b> {
    pub(super) device: &'a DeviceLayer<'b>,
    pub(super) rows: &'a RowsState,
    pub(super) partials: Deviceptr,
    pub(super) counters: Deviceptr,
    pub(super) reduce_in: Deviceptr,
    pub(super) reduce_out: Deviceptr,
    pub(super) reduce_f32: Deviceptr,
    pub(super) embed_kernel: Option<Kernel>,
    pub(super) add_kernel: Option<Kernel>,
}

impl Launcher for StatedDraftDevice<'_, '_> {
    fn launch(
        &self,
        kernel: impl Into<Kernel>,
        (grid, block): ((u32, u32, u32), (u32, u32, u32)),
        args: &[u64],
    ) -> Result<(), BackendError> {
        self.device
            .cuda
            .launch(kernel.into(), grid, block, args)
            .map_err(|error| BackendError::new("stated_draft", error))
    }
}

impl GemvDevice for StatedDraftDevice<'_, '_> {
    fn gemv(
        &self,
        matrix: &GpuMat,
        input: Deviceptr,
        output: Deviceptr,
        rows: usize,
    ) -> Result<(), BackendError> {
        let stated = self
            .device
            .stated
            .as_ref()
            .ok_or_else(|| BackendError::new("stated_draft", "no stated device"))?;
        let state = self
            .rows
            .stated
            .as_ref()
            .ok_or_else(|| BackendError::new("stated_draft", "no stated rows"))?;
        let cx = RowsCx::<TiledLinear<'_>>::new(self.device.cuda, rows, None);
        let tiled_mat = TiledMatrix::whole(matrix.pointer, None, matrix.rows, matrix.columns);
        stated.tiled.project(
            &cx,
            &state.scratch,
            &tiled_mat,
            (input, output),
            rows,
            (true, false),
        )
    }

    fn tiled_scratch(&self) -> (Deviceptr, Deviceptr) {
        (self.partials, self.counters)
    }
}

impl DraftDevice for StatedDraftDevice<'_, '_> {
    fn reduce_add(
        &self,
        partial: Deviceptr,
        residual: Deviceptr,
        rows: usize,
        width: usize,
    ) -> Result<(), BackendError> {
        let stated = self
            .device
            .stated
            .as_ref()
            .ok_or_else(|| BackendError::new("stated_draft", "no stated device"))?;
        let count = rows * width;
        let cx = RowsCx::<TiledLinear<'_>>::new(self.device.cuda, rows, None);
        cx.call(
            stated.token[3],
            calls::narrow(self.reduce_in.0, partial.0, count),
        )?;
        self.device
            .reduce_layer_rows(
                self.rows,
                "dflash_reduce",
                span(self.reduce_in.0, count * 2),
                span(self.reduce_out.0, count * 2),
                rows,
            )
            .map_err(|error| BackendError::new("stated_draft", error))?;
        let embed_kernel = self
            .embed_kernel
            .ok_or_else(|| BackendError::new("stated_draft", "missing token_embed"))?;
        let add_kernel = self
            .add_kernel
            .ok_or_else(|| BackendError::new("stated_draft", "missing token_add"))?;
        // Convert reduced BF16 back to f32 and accumulate into residual.
        self.launch(
            embed_kernel,
            ((count.div_ceil(256) as u32, 1, 1), (256, 1, 1)),
            &[
                self.reduce_out.0,
                self.reduce_f32.0,
                0,
                count as u64,
                count as u64,
                0,
            ],
        )?;
        self.launch(
            add_kernel,
            ((count.div_ceil(256) as u32, 1, 1), (256, 1, 1)),
            &[residual.0, self.reduce_f32.0, count as u64],
        )
    }
}

/// D2: DFlash 2 drafter state on the base.
/// What a lane's DFlash 2 rings hold for the sequence it runs (D145): every position in
/// `[floor.max(end - ring), end)`, `ring` the rings' positions. A ring slot holds the last position
/// committed to it, and a lane that resumes a sequence (its own earlier one, or a prefix adopted
/// from another lane) may find slots holding positions of a different turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RingSpan {
    floor: usize,
    end: usize,
}

impl RingSpan {
    /// The span after committing `n` positions at `p0` to rings holding `span`. Positions before
    /// `p0` stay this sequence's (a resume shares them), but only those the rings still hold: from
    /// the old span's start, and none when the rings hold nothing up to `p0`. A commit from 0
    /// resets the rings.
    fn committed(span: Option<Self>, p0: usize, n: usize, ring: usize) -> Self {
        let floor = match span {
            _ if p0 == 0 => 0,
            Some(span) if span.end >= p0 => span.floor.max(span.end.saturating_sub(ring)).min(p0),
            _ => p0,
        };
        Self { floor, end: p0 + n }
    }
}

pub(super) struct DFlash2Draft {
    dflash: GpuDflash2,
    embed_table: Deviceptr,
    capture_kernel: Kernel,
    capture_features: Deviceptr,
    max_rows: usize,
    partials: Deviceptr,
    counters: Deviceptr,
    local_cand_v: Deviceptr,
    local_cand_i: Deviceptr,
    gathered_cand_v: Deviceptr,
    gathered_cand_i: Deviceptr,
    reduce_in: Deviceptr,
    reduce_out: Deviceptr,
    reduce_f32: Deviceptr,
    embed_kernel: Kernel,
    add_kernel: Kernel,
    scratches: RefCell<BTreeMap<usize, DraftScratch>>,
    /// Per lane, what its rings hold ([RingSpan]).
    spans: RefCell<BTreeMap<usize, RingSpan>>,
    scratch_allocs: RefCell<Vec<Deviceptr>>,
    gather_seq: Cell<u64>,
    allocations: Vec<Deviceptr>,
}

impl DFlash2Draft {
    fn open(
        device: &DeviceLayer<'_>,
        arena: &sparkflash_device::arena::ResidentArena,
        dir: &Path,
        max_rows: usize,
    ) -> Result<Self, String> {
        let cuda = device.cuda;
        let values = crate::plan::description().values();
        let world = device.routed_geometry.world;
        let rank = device.tp_rank;
        let local_vocab = crate::plan::vocab_per_rank();
        let dim = device.dim;
        let embed_table = resolve_embed_table(device, arena)?;
        let mut allocations = Vec::new();
        let [quantize_e4m3, embed_bound, add_bound] = KernelTable {
            image: Image::Token,
            symbols: [
                ("token_quantize_e4m3_rows", Precision::Bf16),
                ("token_embed", Precision::Bf16),
                ("token_add", Precision::F32),
            ],
        }
        .load(cuda)?;
        let head = quantize_lm_head_e4m3(
            cuda,
            arena,
            quantize_e4m3.kernel(),
            local_vocab,
            dim,
            &mut allocations,
        )?;
        let target = DraftTarget {
            hidden_size: values.dim,
            num_hidden_layers: values.n_layers,
            vocab_size: values.vocab_size,
        };
        let dflash = GpuDflash2::load(cuda, dir, target, &head, (rank, world))
            .map_err(|error| format!("stated DFlash: {error}"))?;
        let [capture_bound] = KernelTable {
            image: Image::Dflash2,
            symbols: [("q4d_capture", Precision::Bf16)],
        }
        .load(cuda)?;
        let capture_kernel = capture_bound.kernel();
        let embed_kernel = embed_bound.kernel();
        let add_kernel = add_bound.kernel();
        let mut alloc = |bytes: usize| -> Result<Deviceptr, String> {
            let ptr = cuda.alloc(bytes.max(4), &mut 0)?;
            allocations.push(ptr);
            Ok(ptr)
        };
        let block = dflash.config.block_size;
        let top_k = dflash.config.selector_top_k;
        let cand_elems = block * top_k;
        let capture_features = alloc(max_rows * dflash.config.feature_width() * 4)?;
        let partials = alloc(TILED_GEMV_PARTIALS * 4)?;
        let counters = alloc(TILED_GEMV_BLOCKS * 4)?;
        cuda.memset_d8_async(counters, 0, TILED_GEMV_BLOCKS * 4)?;
        let local_cand_v = alloc(cand_elems * 4)?;
        let local_cand_i = alloc(cand_elems * 4)?;
        let gathered_cand_v = alloc(world * cand_elems * 4)?;
        let gathered_cand_i = alloc(world * cand_elems * 4)?;
        let reduce_in = alloc(block * dim * 2)?;
        let reduce_out = alloc(block * dim * 2)?;
        let reduce_f32 = alloc(block * dim * 4)?;
        Ok(Self {
            dflash,
            embed_table,
            capture_kernel,
            capture_features,
            max_rows,
            partials,
            counters,
            local_cand_v,
            local_cand_i,
            gathered_cand_v,
            gathered_cand_i,
            reduce_in,
            reduce_out,
            reduce_f32,
            embed_kernel,
            add_kernel,
            scratches: RefCell::new(BTreeMap::new()),
            spans: RefCell::new(BTreeMap::new()),
            scratch_allocs: RefCell::new(Vec::new()),
            gather_seq: Cell::new(0x5000_0000),
            allocations,
        })
    }

    fn block_size(&self) -> usize {
        self.dflash.config.block_size.saturating_sub(1)
    }

    /// The drafter kind this block drafter serves as: DFlash 2, or Laguna's DFlash form.
    fn kind(&self) -> sparkflash_model::drafters::DraftKind {
        use sparkflash_model::dflash2::DraftForm;
        use sparkflash_model::drafters::DraftKind;
        match self.dflash.config.form {
            DraftForm::Dflash2 => DraftKind::Dflash2,
            DraftForm::Laguna => DraftKind::Dflash,
        }
    }

    fn tap_info(&self) -> (Kernel, Deviceptr, Vec<usize>, usize) {
        (
            self.capture_kernel,
            self.capture_features,
            self.dflash.config.target_layer_ids.clone(),
            self.dflash.config.feature_width(),
        )
    }

    fn ensure_scratch(
        &self,
        cuda: &Cuda,
        lane: usize,
        reset_rings: bool,
    ) -> Result<DraftScratch, String> {
        let mut scratches = self.scratches.borrow_mut();
        let scratch = match scratches.get(&lane) {
            Some(&scratch) => scratch,
            None => {
                let mut extra = self.scratch_allocs.borrow_mut();
                let scratch = DraftScratch::allocate(&self.dflash, self.max_rows, |floats| {
                    let ptr = cuda.alloc(floats * 4, &mut 0)?;
                    extra.push(ptr);
                    Ok(ptr)
                })?;
                let (rings, floats) = scratch.rings_region(&self.dflash.config);
                cuda.memset_d8_async(rings, 0, floats * 4)?;
                scratches.insert(lane, scratch);
                scratch
            }
        };
        if reset_rings {
            let (rings, floats) = scratch.rings_region(&self.dflash.config);
            cuda.memset_d8_async(rings, 0, floats * 4)?;
        }
        Ok(scratch)
    }

    fn seed(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let dev = StatedDraftDevice {
            device,
            rows,
            partials: self.partials,
            counters: self.counters,
            reduce_in: self.reduce_in,
            reduce_out: self.reduce_out,
            reduce_f32: self.reduce_f32,
            embed_kernel: Some(self.embed_kernel),
            add_kernel: Some(self.add_kernel),
        };
        for seg in device.step_segs(p0, n) {
            let lane = if seg.lane == super::lanes::NO_LANE {
                device.lanes.as_ref().map_or(0, |l| l.selected)
            } else {
                seg.lane
            };
            let scratch = self.ensure_scratch(device.cuda, lane, seg.p0 == 0)?;
            let bound = scratch.with_features(self.capture_features);
            self.dflash
                .commit(&dev, &bound, seg.row0, seg.n, seg.p0)
                .map_err(|error| format!("stated DFlash commit: {error}"))?;
            let ring = self.dflash.config.ring_positions();
            let mut spans = self.spans.borrow_mut();
            let span = spans.get(&lane).copied();
            spans.insert(lane, RingSpan::committed(span, seg.p0, seg.n, ring));
        }
        Ok(())
    }

    /// Carries `src`'s rings to `own`, which adopts `src`'s prefix (D145). The rings are this
    /// drafter's, beside the lane's memory, so the lane copy does not carry them; `own`'s next
    /// commit reads what they hold from the span ([RingSpan::committed]).
    fn adopt(&self, cuda: &Cuda, own: usize, src: usize) -> Result<(), String> {
        let Some(span) = self.spans.borrow().get(&src).copied() else {
            self.spans.borrow_mut().remove(&own);
            return Ok(());
        };
        let config = &self.dflash.config;
        let from = self.ensure_scratch(cuda, src, false)?;
        let to = self.ensure_scratch(cuda, own, false)?;
        let (source, floats) = from.rings_region(config);
        let (target, _) = to.rings_region(config);
        cuda.copy_dtod_async(&target, &source, floats * 4)?;
        self.spans.borrow_mut().insert(own, span);
        Ok(())
    }

    fn draft_blocks(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        transport: &dyn sparkflash_comm::transport::Transport,
        blocks: &[DraftBlock],
        k: usize,
    ) -> Result<Vec<Drafts>, String> {
        let embed = self.embed_table.0;
        let world = device.routed_geometry.world;
        let rank = device.tp_rank;
        let first_id = rank * crate::plan::vocab_per_rank();
        let block_size = self.dflash.config.block_size;
        let top_k = self.dflash.config.selector_top_k;
        let cand_elems = (block_size - 1) * top_k;
        let dev = StatedDraftDevice {
            device,
            rows,
            partials: self.partials,
            counters: self.counters,
            reduce_in: self.reduce_in,
            reduce_out: self.reduce_out,
            reduce_f32: self.reduce_f32,
            embed_kernel: Some(self.embed_kernel),
            add_kernel: Some(self.add_kernel),
        };
        let mut out = Vec::with_capacity(blocks.len());
        for block in blocks {
            let floor = self
                .spans
                .borrow()
                .get(&block.lane)
                .map_or(block.d, |span| span.floor);
            let scratch = self
                .ensure_scratch(device.cuda, block.lane, false)?
                .with_floor(floor);
            self.dflash
                .score(
                    &dev,
                    &scratch,
                    Deviceptr(embed),
                    block.anchor,
                    block.d,
                    first_id,
                    (self.local_cand_v, self.local_cand_i),
                )
                .map_err(|error| format!("stated DFlash score: {error}"))?;
            if world > 1 {
                device.cuda.synchronize()?;
                let mut lv_bytes = vec![0u8; cand_elems * 4];
                let mut li_bytes = vec![0u8; cand_elems * 4];
                device.cuda.copy_dtoh(&mut lv_bytes, &self.local_cand_v)?;
                device.cuda.copy_dtoh(&mut li_bytes, &self.local_cand_i)?;
                let lv: Vec<u32> = lv_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let li: Vec<u32> = li_bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let seq = self.gather_seq.get();
                self.gather_seq.set(seq.wrapping_add(2));
                let gv = all_gather_u32_words(transport, &lv, world, seq)?;
                let gi = all_gather_u32_words(transport, &li, world, seq.wrapping_add(1))?;
                let gv_bytes: Vec<u8> = gv.iter().flat_map(|w| w.to_le_bytes()).collect();
                let gi_bytes: Vec<u8> = gi.iter().flat_map(|w| w.to_le_bytes()).collect();
                device.cuda.copy_htod(&self.gathered_cand_v, &gv_bytes)?;
                device.cuda.copy_htod(&self.gathered_cand_i, &gi_bytes)?;
                self.dflash
                    .merge(
                        &dev,
                        &scratch,
                        (self.gathered_cand_v, self.gathered_cand_i),
                        world,
                        cand_elems,
                    )
                    .map_err(|error| format!("stated DFlash merge: {error}"))?;
            } else {
                self.dflash
                    .merge(
                        &dev,
                        &scratch,
                        (self.local_cand_v, self.local_cand_i),
                        1,
                        cand_elems,
                    )
                    .map_err(|error| format!("stated DFlash merge: {error}"))?;
            }
            self.dflash
                .select(&dev, &scratch, block.anchor)
                .map_err(|error| format!("stated DFlash select: {error}"))?;
            device.cuda.synchronize()?;
            let mut raw = vec![0u8; 2 * block_size * 4];
            device.cuda.copy_dtoh(&mut raw, &scratch.drafts())?;
            out.push(selected_drafts(&raw, block_size, k));
        }
        Ok(out)
    }

    fn release(self, cuda: &Cuda) {
        self.dflash.free(cuda);
        let extra = self.scratch_allocs.into_inner();
        let borrowed_extra: Vec<&Deviceptr> = extra.iter().collect();
        cuda.free_buffers(&borrowed_extra);
        let borrowed: Vec<&Deviceptr> = self.allocations.iter().collect();
        cuda.free_buffers(&borrowed);
    }
}

/// Per-lane caches for GLM's MTP layer (`mtp.0.*`).
#[derive(Clone, Copy)]
struct MtpLane {
    /// `[R_MAX][dim]` f32: backbone normed hidden states for positions `recent_p0..recent_p0+recent_n`.
    /// Holding the whole verify pass's hidden states lets MTP pick the exact accepted row
    /// `block.d - 1` even when a verify step rejects some drafts.
    recent_hiddens: Deviceptr,
    recent_p0: usize,
    recent_n: usize,
    last_hidden: Deviceptr,
    latent: Deviceptr,
    latent_scales: Deviceptr,
    idx_keys: Deviceptr,
    idx_gates: Deviceptr,
    idx_pooled: Deviceptr,
    /// The position an adoption carried this lane's latents to (D145): a seed starting there
    /// enters as at position 0, its first row's latent (the position before) already in place.
    adopted: Option<usize>,
    /// While a state store keeps the lanes ([MtpDraft::keep_points]): `[ring rows][dim]` f32,
    /// the backbone hidden of each of the last positions seeded, position `p` at row `p` modulo
    /// the ring's rows, valid for `ring_lo..ring_hi`; 0 until then.
    ring: Deviceptr,
    ring_lo: usize,
    ring_hi: usize,
    /// `[dim]` f32: the hidden at `pin`, the position before the point the scheduler keeps the
    /// lane's prompt at, once a seed wrote it (`pin_held`).
    pinned: Deviceptr,
    pin: Option<usize>,
    pin_held: bool,
}

/// The bytes a position takes in each of an [MtpLane]'s caches.
#[derive(Clone, Copy)]
struct MtpRows {
    latent: usize,
    scale: usize,
    key: usize,
    pool: usize,
}

/// D1 + D3: GLM's MTP layer (`mtp.0.*`) run as a stated draft stack on the base.
pub(super) struct MtpDraft {
    embed_table: Deviceptr,
    tail_norm: Deviceptr,
    enorm: Deviceptr,
    hnorm: Deviceptr,
    attn_norm: Deviceptr,
    ffn_norm: Deviceptr,
    head_norm: Deviceptr,
    eh_proj: TiledMatrix,
    absorbed: AbsorbedTensors,
    ffn: FfnTensors,
    /// D3: E4M3 copy of this rank's BF16 LM head slice (None when `drafter.head_fp8()` is off).
    head_e4m3: Option<GpuMatE4m3>,
    gemv_e4m3_kernel: Kernel,
    embed_kernel: Kernel,
    rmsnorm_kernel: Kernel,
    add_kernel: Kernel,
    argmax_prob_kernel: Kernel,
    embed_f32: Deviceptr,
    eh_in: Deviceptr,
    mtp_x: Deviceptr,
    cur_hidden: Deviceptr,
    branch_f32: Deviceptr,
    head_logits_local: Deviceptr,
    head_logits_gathered: Deviceptr,
    pick_tok: Deviceptr,
    pick_prob: Deviceptr,
    partials: Deviceptr,
    counters: Deviceptr,
    lanes: RefCell<BTreeMap<usize, MtpLane>>,
    /// Per lane, the end of its last seed: its latents hold every position before `end - 1`.
    ends: RefCell<BTreeMap<usize, usize>>,
    /// The rows of each lane's hidden ring ([MtpLane::ring]): 0 until a state store keeps the
    /// lanes ([Self::keep_points]).
    ring_rows: Cell<usize>,
    lane_allocs: RefCell<Vec<Deviceptr>>,
    gather_seq: Cell<u64>,
    allocations: Vec<Deviceptr>,
    /// `token_rmsnorm_rows`: the seed's norms over a pass's rows into strided halves.
    rows_norm: Bound,
    /// `token_embed`, bound: the seed's embeddings over a pass's rows.
    embed: Bound,
    /// The seed's rows, grown to the widest pass it has seeded (`> R_MAX`, in phase arena when active).
    seed_rows: RefCell<SeedRows>,
    /// Fixed `R_MAX` decode seed rows kept outside the transient phase arena.
    decode_seed_rows: RefCell<SeedRows>,
}

/// The MTP seed's per-pass rows, f32: each row's embedding, the hidden it follows, the two
/// normed halves eh_proj reads (`[rows][2 * dim]`) and its output.
#[derive(Clone, Copy)]
struct SeedRows {
    cap: usize,
    embed: Deviceptr,
    hidden: Deviceptr,
    eh_in: Deviceptr,
    mtp_x: Deviceptr,
    in_arena: bool,
}

impl Default for SeedRows {
    /// No rows yet: the first pass grows them.
    fn default() -> Self {
        let none = Deviceptr(0);
        Self {
            cap: 0,
            embed: none,
            hidden: none,
            eh_in: none,
            mtp_x: none,
            in_arena: false,
        }
    }
}

impl MtpDraft {
    fn open(
        device: &DeviceLayer<'_>,
        arena: &sparkflash_device::arena::ResidentArena,
    ) -> Result<Self, String> {
        let cuda = device.cuda;
        let values = crate::plan::description().values();
        let world = device.routed_geometry.world;
        let dim = device.dim;
        let split = |what: &str, count: usize| -> Result<usize, String> {
            if count.is_multiple_of(world) {
                Ok(count / world)
            } else {
                Err(format!(
                    "stated mtp: {count} {what} do not split over {world} ranks"
                ))
            }
        };
        let latent_cfg = values
            .absorbed_latent
            .ok_or("stated mtp: layout states no absorbed_latent geometry")?;
        let heads = split("query heads", values.n_heads)?;
        let nope = values.head_dim;
        let value = latent_cfg.v_head_dim;
        let latent = latent_cfg.kv_lora_rank;
        let q_lora = values.q_lora_rank;
        let geom = AbsorbedGeometry {
            heads,
            nope,
            value,
            latent,
            q_lora,
        };
        let mut allocations = Vec::new();
        let vec_bf16 = |name: &str, allocs: &mut Vec<Deviceptr>| {
            device.stated_vector(arena, name, (dim, false), allocs)
        };
        let embed_table = resolve_embed_table(device, arena)?;
        let tail_norm = vec_bf16("norm.weight", &mut allocations)?;
        let enorm = vec_bf16("mtp.0.enorm.weight", &mut allocations)?;
        let hnorm = vec_bf16("mtp.0.hnorm.weight", &mut allocations)?;
        let attn_norm = vec_bf16("mtp.0.attn_norm.weight", &mut allocations)?;
        let ffn_norm = vec_bf16("mtp.0.ffn_norm.weight", &mut allocations)?;
        let head_norm = vec_bf16("mtp.0.norm.weight", &mut allocations)?;
        let eh_proj = device.matrix(arena, "mtp.0.eh_proj.weight", (dim, 2 * dim))?;
        let (kv_b, kv_b_bf16) =
            device.stated_kv_b(arena, "mtp.0.attn.wkv_b.weight", geom, &mut allocations)?;
        let indexer = if arena.slice("mtp.0.attn.indexer.wk.weight").is_some() {
            let index_dim = values.index_head_dim;
            let index_heads = values.index_n_heads;
            let pool = values.stated().index_pool.max(1);
            Some(IndexerTensors {
                keys: device.matrix(arena, "mtp.0.attn.indexer.wk.weight", (index_dim, dim))?,
                gates: device.matrix(arena, "mtp.0.attn.indexer.kpool_gate", (index_dim, dim))?,
                head_weights: device.matrix(
                    arena,
                    "mtp.0.attn.indexer.weights_proj.weight",
                    (index_heads, dim),
                )?,
                queries: device.matrix(
                    arena,
                    "mtp.0.attn.indexer.wq_b.weight",
                    (index_heads * index_dim, q_lora),
                )?,
                key_norm: (
                    device.stated_vector(
                        arena,
                        "mtp.0.attn.indexer.k_norm.weight",
                        (index_dim, true),
                        &mut allocations,
                    )?,
                    device.stated_vector(
                        arena,
                        "mtp.0.attn.indexer.k_norm.bias",
                        (index_dim, true),
                        &mut allocations,
                    )?,
                ),
                ape: device.stated_vector(
                    arena,
                    "mtp.0.attn.indexer.kpool_ape",
                    (pool * index_dim, false),
                    &mut allocations,
                )?,
            })
        } else {
            None
        };
        let absorbed = AbsorbedTensors {
            q_a: device.matrix(arena, "mtp.0.attn.wq_a.weight", (q_lora, dim))?,
            kv_a: device.matrix(arena, "mtp.0.attn.wkv.weight", (latent, dim))?,
            q_b: device.matrix(arena, "mtp.0.attn.wq_b.weight", (heads * nope, q_lora))?,
            out: device.matrix(arena, "mtp.0.attn.wo.weight", (dim, heads * value))?,
            norms: (
                device.stated_vector(
                    arena,
                    "mtp.0.attn.q_norm.weight",
                    (q_lora, false),
                    &mut allocations,
                )?,
                device.stated_vector(
                    arena,
                    "mtp.0.attn.kv_norm.weight",
                    (latent, false),
                    &mut allocations,
                )?,
            ),
            kv_b,
            kv_b_bf16,
            indexer,
        };
        let experts = device.routed_geometry.experts;
        let shared_inter = split(
            "shared intermediate rows",
            values.moe_inter_dim * values.n_shared_experts,
        )?;
        let mut tables = [Deviceptr(0); 3];
        let stems = ["w1", "w3", "w2"];
        for (index, table) in tables.iter_mut().enumerate() {
            let mut words = Vec::with_capacity(experts * 16);
            for e in 0..experts {
                let wname = format!("mtp.0.ffn.experts.{e}.{}.weight", stems[index]);
                let sname = format!("mtp.0.ffn.experts.{e}.{}.scale", stems[index]);
                let w = slice(arena, &wname)?;
                let s = slice(arena, &sname)?;
                words.extend_from_slice(&w.ptr.0.to_le_bytes());
                words.extend_from_slice(&s.ptr.0.to_le_bytes());
            }
            *table = device.stated_upload(&words, &mut allocations)?;
        }
        let shared = if shared_inter == 0 {
            None
        } else {
            Some(Mlp {
                gate: device.matrix(
                    arena,
                    "mtp.0.ffn.shared_experts.w1.weight",
                    (shared_inter, dim),
                )?,
                up: device.matrix(
                    arena,
                    "mtp.0.ffn.shared_experts.w3.weight",
                    (shared_inter, dim),
                )?,
                down: device.matrix(
                    arena,
                    "mtp.0.ffn.shared_experts.w2.weight",
                    (dim, shared_inter),
                )?,
            })
        };
        let ffn = FfnTensors::Moe {
            router: device.matrix(arena, "mtp.0.ffn.gate.weight", (experts, dim))?,
            route: StatedRoute::Noaux {
                bias: device.stated_vector(
                    arena,
                    "mtp.0.ffn.gate.bias",
                    (experts, true),
                    &mut allocations,
                )?,
                tables,
                widths: None,
            },
            shared,
        };
        let [q_b, g_b, e_b, r_b, a_b, p_b] = KernelTable {
            image: Image::Token,
            symbols: [
                ("token_quantize_e4m3_rows", Precision::Bf16),
                ("token_gemv_tiled_e4m3", Precision::Fp8E4M3),
                ("token_embed", Precision::Bf16),
                ("token_rmsnorm", Precision::Bf16),
                ("token_add", Precision::F32),
                ("token_argmax_prob_slices", Precision::Fp8E4M3),
            ],
        }
        .load(cuda)?;
        let [rows_norm] = KernelTable {
            image: Image::Token,
            symbols: [("token_rmsnorm_rows", Precision::Bf16)],
        }
        .load(cuda)?;
        let quantize_e4m3 = q_b.kernel();
        let gemv_e4m3_kernel = g_b.kernel();
        let embed_kernel = e_b.kernel();
        let rmsnorm_kernel = r_b.kernel();
        let add_kernel = a_b.kernel();
        let argmax_prob_kernel = p_b.kernel();
        let local_vocab = crate::plan::vocab_per_rank();
        let head_e4m3 = if sparkflash_model::active_profile().drafter.head_fp8() {
            Some(quantize_lm_head_e4m3(
                cuda,
                arena,
                quantize_e4m3,
                local_vocab,
                dim,
                &mut allocations,
            )?)
        } else {
            None
        };
        let mut alloc = |bytes: usize| -> Result<Deviceptr, String> {
            let ptr = cuda.alloc(bytes.max(4), &mut 0)?;
            allocations.push(ptr);
            Ok(ptr)
        };
        let embed_f32 = alloc(dim * 4)?;
        let eh_in = alloc(2 * dim * 4)?;
        let mtp_x = alloc(dim * 4)?;
        let cur_hidden = alloc(dim * 4)?;
        let branch_f32 = alloc(dim * 4)?;
        let head_logits_local = alloc(local_vocab * 4)?;
        let head_logits_gathered = alloc(world * local_vocab * 4)?;
        let pick_tok = alloc(4)?;
        let pick_prob = alloc(4)?;
        let partials = alloc(TILED_GEMV_PARTIALS * 4)?;
        let counters = alloc(TILED_GEMV_BLOCKS * 4)?;
        cuda.memset_d8_async(counters, 0, TILED_GEMV_BLOCKS * 4)?;
        Ok(Self {
            embed_table,
            tail_norm,
            enorm,
            hnorm,
            attn_norm,
            ffn_norm,
            head_norm,
            eh_proj,
            absorbed,
            ffn,
            head_e4m3,
            gemv_e4m3_kernel,
            embed_kernel,
            rmsnorm_kernel,
            add_kernel,
            argmax_prob_kernel,
            embed_f32,
            eh_in,
            mtp_x,
            cur_hidden,
            branch_f32,
            head_logits_local,
            head_logits_gathered,
            pick_tok,
            pick_prob,
            partials,
            counters,
            lanes: RefCell::new(BTreeMap::new()),
            ends: RefCell::new(BTreeMap::new()),
            ring_rows: Cell::new(0),
            lane_allocs: RefCell::new(Vec::new()),
            gather_seq: Cell::new(0x6000_0000),
            allocations,
            rows_norm,
            embed: e_b,
            seed_rows: RefCell::new(SeedRows::default()),
            decode_seed_rows: RefCell::new(SeedRows::default()),
        })
    }

    fn clear_arena_scratch(&self) {
        let mut seed = self.seed_rows.borrow_mut();
        if seed.in_arena {
            *seed = SeedRows::default();
        }
    }

    /// The seed's rows for a pass of `rows` rows. Passes `<= R_MAX` reuse a fixed decode buffer;
    /// wide prefill passes allocate from `VramPhaseArena` when active (or replace prior buffers).
    fn seed_rows(&self, device: &DeviceLayer<'_>, rows: usize) -> Result<SeedRows, String> {
        if rows <= super::rows::R_MAX {
            let mut seed = self.decode_seed_rows.borrow_mut();
            if seed.cap >= rows {
                return Ok(*seed);
            }
            let cap = super::rows::R_MAX;
            let dim = device.dim;
            let mut extra = self.lane_allocs.borrow_mut();
            let mut alloc = |floats: usize| -> Result<Deviceptr, String> {
                let ptr = device.cuda.alloc(floats * 4, &mut 0)?;
                extra.push(ptr);
                Ok(ptr)
            };
            *seed = SeedRows {
                cap,
                embed: alloc(cap * dim)?,
                hidden: alloc(cap * dim)?,
                eh_in: alloc(cap * 2 * dim)?,
                mtp_x: alloc(cap * dim)?,
                in_arena: false,
            };
            return Ok(*seed);
        }
        let mut seed = self.seed_rows.borrow_mut();
        if seed.cap >= rows {
            return Ok(*seed);
        }
        if seed.cap > 0 && !seed.in_arena {
            device.cuda.synchronize()?;
            let stale = [seed.embed, seed.hidden, seed.eh_in, seed.mtp_x];
            let mut extra = self.lane_allocs.borrow_mut();
            extra.retain(|p| !stale.contains(p));
            device.cuda.free_buffers(&[&stale[0], &stale[1], &stale[2], &stale[3]]);
            *seed = SeedRows::default();
        }
        let dim = device.dim;
        let total_floats = rows * (dim * 5);
        let in_arena = device.alloc_top_in_phase_arena(total_floats * 4)?;
        if let Some(base) = in_arena {
            let b0 = 0usize;
            let b1 = b0 + rows * dim * 4;
            let b2 = b1 + rows * dim * 4;
            let b3 = b2 + rows * 2 * dim * 4;
            *seed = SeedRows {
                cap: rows,
                embed: base.offset(b0),
                hidden: base.offset(b1),
                eh_in: base.offset(b2),
                mtp_x: base.offset(b3),
                in_arena: true,
            };
            return Ok(*seed);
        }
        let mut extra = self.lane_allocs.borrow_mut();
        let mut alloc = |floats: usize| -> Result<Deviceptr, String> {
            let ptr = device.cuda.alloc(floats * 4, &mut 0)?;
            extra.push(ptr);
            Ok(ptr)
        };
        *seed = SeedRows {
            cap: rows,
            embed: alloc(rows * dim)?,
            hidden: alloc(rows * dim)?,
            eh_in: alloc(rows * 2 * dim)?,
            mtp_x: alloc(rows * dim)?,
            in_arena: false,
        };
        Ok(*seed)
    }

    /// The bytes a position takes in each of a lane's caches.
    fn lane_rows(&self, device: &DeviceLayer<'_>) -> Result<MtpRows, String> {
        let stated = device
            .stated
            .as_ref()
            .ok_or("stated mtp: no stated device")?;
        let values = crate::plan::description().values();
        let latent = values.absorbed_latent.map_or(512, |cfg| cfg.kv_lora_rank);
        Ok(MtpRows {
            latent: if stated.e4m3_latent {
                latent
            } else {
                latent * 4
            },
            scale: if stated.e4m3_latent {
                latent.div_ceil(ACTIVATION_TILE) * 4
            } else {
                0
            },
            key: if self.absorbed.indexer.is_some() {
                values.index_head_dim * 4
            } else {
                0
            },
            pool: values.stated().index_pool.max(1),
        })
    }

    fn ensure_lane(&self, device: &DeviceLayer<'_>, lane: usize) -> Result<MtpLane, String> {
        let mut lanes = self.lanes.borrow_mut();
        if let Some(&entry) = lanes.get(&lane) {
            return Ok(entry);
        }
        let sizes = self.lane_rows(device)?;
        let cap = device.max_positions;
        let mut extra = self.lane_allocs.borrow_mut();
        let mut alloc = |bytes: usize| -> Result<Deviceptr, String> {
            let ptr = device.cuda.alloc(bytes.max(4), &mut 0)?;
            extra.push(ptr);
            Ok(ptr)
        };
        let recent_hiddens = alloc(super::rows::R_MAX * device.dim * 4)?;
        device
            .cuda
            .memset_d8_async(recent_hiddens, 0, super::rows::R_MAX * device.dim * 4)?;
        let last_hidden = alloc(device.dim * 4)?;
        device
            .cuda
            .memset_d8_async(last_hidden, 0, device.dim * 4)?;
        let latent_buf = alloc(cap * sizes.latent)?;
        let latent_scales = if sizes.scale > 0 {
            alloc(cap * sizes.scale)?
        } else {
            Deviceptr(0)
        };
        let (idx_keys, idx_gates, idx_pooled) = if sizes.key > 0 {
            let pooled_rows = cap.div_ceil(sizes.pool);
            (
                alloc(cap * sizes.key)?,
                alloc(cap * sizes.key)?,
                alloc(pooled_rows * sizes.key)?,
            )
        } else {
            (Deviceptr(0), Deviceptr(0), Deviceptr(0))
        };
        let entry = MtpLane {
            recent_hiddens,
            recent_p0: 0,
            recent_n: 0,
            last_hidden,
            latent: latent_buf,
            latent_scales,
            idx_keys,
            idx_gates,
            idx_pooled,
            adopted: None,
            ring: Deviceptr(0),
            ring_lo: 0,
            ring_hi: 0,
            pinned: Deviceptr(0),
            pin: None,
            pin_held: false,
        };
        lanes.insert(lane, entry);
        Ok(entry)
    }

    /// The resume point a lane adopting `src`'s prefix (`shared` positions) at `start` can take
    /// (D145). The latents are this layer's, beside the lane's memory: `src` holds every position
    /// before its last seed's end less one, the adopted lane needs every position before `start`,
    /// and the latent before `start` reads the token at `start`, which must be a shared one.
    fn adopt_start(&self, src: usize, start: usize, shared: usize) -> usize {
        self.ends.borrow().get(&src).map_or(0, |&end| {
            start
                .min(end.saturating_sub(1))
                .min(shared.saturating_sub(1))
        })
    }

    /// Carries `src`'s latents and index rows before `start` to `own`, and has `own`'s next seed
    /// enter at `start` without rewriting the latent before it ([MtpLane::adopted]).
    fn adopt(
        &self,
        device: &DeviceLayer<'_>,
        own: usize,
        src: usize,
        start: usize,
    ) -> Result<(), String> {
        if start == 0 || !self.ends.borrow().contains_key(&src) {
            return Ok(());
        }
        let sizes = self.lane_rows(device)?;
        let from = self.ensure_lane(device, src)?;
        let to = self.ensure_lane(device, own)?;
        let cuda = device.cuda;
        let copy = |to: Deviceptr, from: Deviceptr, bytes: usize| -> Result<(), String> {
            if bytes == 0 || to.0 == 0 {
                return Ok(());
            }
            cuda.copy_dtod_async(&to, &from, bytes)
        };
        copy(to.latent, from.latent, start * sizes.latent)?;
        copy(to.latent_scales, from.latent_scales, start * sizes.scale)?;
        copy(to.idx_keys, from.idx_keys, start * sizes.key)?;
        copy(to.idx_gates, from.idx_gates, start * sizes.key)?;
        copy(
            to.idx_pooled,
            from.idx_pooled,
            start.div_ceil(sizes.pool) * sizes.key,
        )?;
        if let Some(entry) = self.lanes.borrow_mut().get_mut(&own) {
            entry.adopted = Some(start);
            // The hiddens before `start` are `src`'s: this lane's ring starts empty there.
            (entry.ring_lo, entry.ring_hi) = (start, start);
        }
        self.ends.borrow_mut().insert(own, start);
        Ok(())
    }

    /// A state store keeps the lanes from here on: each seed keeps the hiddens a point needs
    /// ([MtpLane::ring], [MtpLane::pinned]), over the positions a resume boundary rounds a lane
    /// down by (`resume_step`) and a pass's rows.
    fn keep_points(&self, resume_step: usize) {
        self.ring_rows.set(resume_step.max(1) + super::rows::R_MAX);
    }

    /// The point the scheduler keeps lane `lane`'s prompt at, when it keeps one: the seed that
    /// writes the position before it keeps that position's hidden.
    fn pin_point(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        point: Option<usize>,
    ) -> Result<(), String> {
        let mut entry = self.ensure_lane(device, lane)?;
        entry.pin = point.and_then(|at| at.checked_sub(1));
        entry.pin_held = false;
        self.lanes.borrow_mut().insert(lane, entry);
        Ok(())
    }

    /// Keeps the hiddens of a seed's rows `row0..row0 + n` (positions `p0..p0 + n` of `lane`) a
    /// point reads ([Self::keep_points]): the ring's last rows and the pinned position's.
    /// Nothing while no store keeps the lanes.
    fn keep_hiddens(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        head: Deviceptr,
        row0: usize,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        let rows = self.ring_rows.get();
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let cuda = device.cuda;
        let row = device.dim * 4;
        let mut entry = self.ensure_lane(device, lane)?;
        self.ensure_ring(device, &mut entry)?;
        let keep = n.min(rows);
        let mut pos = p0 + n - keep;
        while pos < p0 + n {
            let slot = pos % rows;
            let run = (p0 + n - pos).min(rows - slot);
            cuda.copy_dtod_async(
                &entry.ring.offset(slot * row),
                &head.offset((row0 + pos - p0) * row),
                run * row,
            )?;
            pos += run;
        }
        let lo = if (entry.ring_lo..=entry.ring_hi).contains(&p0) && entry.ring_hi > 0 {
            entry.ring_lo
        } else {
            p0
        };
        entry.ring_hi = p0 + n;
        entry.ring_lo = lo.max(entry.ring_hi.saturating_sub(rows));
        if let Some(pin) = entry.pin.filter(|pin| (p0..p0 + n).contains(pin)) {
            cuda.copy_dtod_async(&entry.pinned, &head.offset((row0 + pin - p0) * row), row)?;
            entry.pin_held = true;
        }
        self.lanes.borrow_mut().insert(lane, entry);
        Ok(())
    }

    /// The caches a state store carries a lane's rows of, each `(buffer, bytes a row, positions
    /// a row)`: the latents, their scales and the indexer's keys, gates and pooled keys, those a
    /// mode keeps (`buffers` in that order, the lane's or none).
    fn kept_buffers(buffers: [Deviceptr; 5], sizes: MtpRows) -> Vec<(Deviceptr, usize, usize)> {
        let shapes = [
            (sizes.latent, 1),
            (sizes.scale, 1),
            (sizes.key, 1),
            (sizes.key, 1),
            (sizes.key, sizes.pool),
        ];
        buffers
            .into_iter()
            .zip(shapes)
            .filter(|&(_, (row, _))| row > 0)
            .map(|(buffer, (row, per))| (buffer, row, per))
            .collect()
    }

    /// Lane `entry`'s buffers in [Self::kept_buffers]'s order.
    fn lane_buffers(entry: &MtpLane) -> [Deviceptr; 5] {
        [
            entry.latent,
            entry.latent_scales,
            entry.idx_keys,
            entry.idx_gates,
            entry.idx_pooled,
        ]
    }

    /// Gives `entry` its hidden ring and pinned row ([MtpLane::ring]) if it has none yet.
    fn ensure_ring(&self, device: &DeviceLayer<'_>, entry: &mut MtpLane) -> Result<(), String> {
        if entry.ring.0 != 0 {
            return Ok(());
        }
        let row = device.dim * 4;
        let mut extra = self.lane_allocs.borrow_mut();
        entry.ring = device.cuda.alloc(self.ring_rows.get() * row, &mut 0)?;
        extra.push(entry.ring);
        entry.pinned = device.cuda.alloc(row, &mut 0)?;
        extra.push(entry.pinned);
        (entry.ring_lo, entry.ring_hi) = (0, 0);
        Ok(())
    }

    /// What the layer keeps of a lane beside the lane's rows ([super::lanes::DraftKept]): its
    /// caches a row a position (the pooled keys a row a pool), and the hidden before the point,
    /// from which the next seed writes the latent the point's own row reads.
    ///
    /// # Errors
    /// Pooled keys that are not a whole number of bytes a position.
    fn kept(&self, device: &DeviceLayer<'_>) -> Result<super::lanes::DraftKept, String> {
        let sizes = self.lane_rows(device)?;
        if sizes.key > 0 && sizes.key % sizes.pool != 0 {
            return Err(format!(
                "stated mtp: the indexer's pooled keys keep {} bytes a pool of {} positions, not \
                 a whole number of bytes a position",
                sizes.key, sizes.pool
            ));
        }
        Ok(super::lanes::DraftKept {
            parts: Self::kept_buffers([Deviceptr(0); 5], sizes)
                .into_iter()
                .map(|(_, row, per)| (row, per))
                .collect(),
            point_bytes: device.dim * 4,
            name: "MTP",
        })
    }

    /// The lane's record, and the end of its last seed.
    fn kept_lane(&self, lane: usize) -> Result<(MtpLane, usize), String> {
        let entry = self.lanes.borrow().get(&lane).copied();
        let end = self.ends.borrow().get(&lane).copied();
        entry.zip(end).ok_or_else(|| {
            format!("stated mtp: lane {lane} holds no rows of the MTP layer's to keep")
        })
    }

    /// Positions `[first, first + count)` of lane `lane`'s caches into `out`, cache by cache
    /// ([Self::kept]). The latent before the point is written again by the seed that resumes
    /// there, so the rows a point covers are the ones the lane seeded.
    fn export_kept_rows(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        first: usize,
        count: usize,
        out: &mut [u8],
    ) -> Result<(), String> {
        let (entry, end) = self.kept_lane(lane)?;
        if first + count > end {
            return Err(format!(
                "stated mtp: lane {lane} seeded {end} positions, not {}",
                first + count
            ));
        }
        let sizes = self.lane_rows(device)?;
        device.cuda.synchronize()?;
        let mut at = 0;
        for (buffer, row, per) in Self::kept_buffers(Self::lane_buffers(&entry), sizes) {
            let bytes = count / per * row;
            device
                .cuda
                .copy_dtoh(&mut out[at..at + bytes], &buffer.offset(first / per * row))?;
            at += bytes;
        }
        Ok(())
    }

    /// The hidden at position `at - 1` of lane `lane` ([Self::kept]'s point).
    ///
    /// # Errors
    /// A lane that did not seed that far, or whose kept hiddens no longer hold that position.
    fn export_kept_point(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        at: usize,
    ) -> Result<Vec<u8>, String> {
        let (entry, end) = self.kept_lane(lane)?;
        let row = device.dim * 4;
        let pos = at
            .checked_sub(1)
            .filter(|_| end >= at)
            .ok_or_else(|| format!("stated mtp: lane {lane} seeded {end} positions, not {at}"))?;
        let rows = self.ring_rows.get();
        let source = if entry.pin == Some(pos) && entry.pin_held {
            entry.pinned
        } else if rows > 0 && entry.ring.0 != 0 && (entry.ring_lo..entry.ring_hi).contains(&pos) {
            entry.ring.offset(pos % rows * row)
        } else {
            return Err(format!(
                "stated mtp: lane {lane} no longer holds the hidden at position {pos} (it keeps \
                 positions {}..{} and its prompt's point)",
                entry.ring_lo, entry.ring_hi
            ));
        };
        device.cuda.synchronize()?;
        let mut out = vec![0u8; row];
        device.cuda.copy_dtoh(&mut out, &source)?;
        Ok(out)
    }

    /// Writes `bytes` ([Self::export_kept_rows]'s) as positions `[first, first + count)` of
    /// lane `lane`'s caches.
    fn import_kept_rows(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        first: usize,
        count: usize,
        bytes: &[u8],
    ) -> Result<(), String> {
        let entry = self.ensure_lane(device, lane)?;
        let sizes = self.lane_rows(device)?;
        let mut at = 0;
        for (buffer, row, per) in Self::kept_buffers(Self::lane_buffers(&entry), sizes) {
            let len = count / per * row;
            let span = bytes.get(at..at + len).ok_or_else(|| {
                format!(
                    "stated mtp: lane {lane}'s kept rows are {} bytes short",
                    at + len - bytes.len()
                )
            })?;
            device
                .cuda
                .copy_htod(&buffer.offset(first / per * row), span)?;
            at += len;
        }
        Ok(())
    }

    /// Makes lane `lane` the one that seeded `at` positions whose hidden before the point is
    /// `bytes` ([Self::export_kept_point]'s): its next seed enters at `at` and writes the latent
    /// before it from that hidden, as the lane that kept the state would have.
    fn import_kept_point(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        at: usize,
        bytes: &[u8],
    ) -> Result<(), String> {
        let row = device.dim * 4;
        if bytes.len() != row || at == 0 {
            return Err(format!(
                "stated mtp: a point of {} bytes at {at} is not a hidden of {row} bytes after a \
                 position",
                bytes.len()
            ));
        }
        let mut entry = self.ensure_lane(device, lane)?;
        device.cuda.copy_htod(&entry.last_hidden, bytes)?;
        entry.adopted = None;
        entry.recent_n = 0;
        entry.pin = None;
        entry.pin_held = false;
        (entry.ring_lo, entry.ring_hi) = (at, at);
        self.lanes.borrow_mut().insert(lane, entry);
        // The ring takes the hidden too, so the lane hands the same point on.
        self.keep_hiddens_from_host(device, lane, at - 1, bytes)?;
        self.ends.borrow_mut().insert(lane, at);
        Ok(())
    }

    /// Puts the hidden `bytes` of position `pos` in lane `lane`'s ring, when a store keeps the
    /// lanes, the ring then holding that position alone.
    fn keep_hiddens_from_host(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        pos: usize,
        bytes: &[u8],
    ) -> Result<(), String> {
        let rows = self.ring_rows.get();
        if rows == 0 {
            return Ok(());
        }
        let mut entry = self.ensure_lane(device, lane)?;
        let row = device.dim * 4;
        self.ensure_ring(device, &mut entry)?;
        device
            .cuda
            .copy_htod(&entry.ring.offset(pos % rows * row), bytes)?;
        (entry.ring_lo, entry.ring_hi) = (pos, pos + 1);
        self.lanes.borrow_mut().insert(lane, entry);
        Ok(())
    }

    fn rmsnorm(
        &self,
        cuda: &Cuda,
        x: Deviceptr,
        w: Deviceptr,
        out: Deviceptr,
        dim: usize,
        eps: f32,
    ) -> Result<(), String> {
        cuda.launch(
            self.rmsnorm_kernel,
            (1, 1, 1),
            (256, 1, 1),
            &[
                x.0,
                w.0,
                out.0,
                dim as u64,
                dim as u64,
                u64::from(eps.to_bits()),
                0,
                1,
            ],
        )
    }

    /// One MTP step's eh_proj and absorbed MLA over the draft row: the device, the rows, the
    /// lane, the step's token, its hidden row, the position it drafts at and whether it attends.
    #[allow(clippy::too_many_arguments)]
    fn run_eh_and_attn(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        lane: MtpLane,
        tok: u32,
        hidden: Deviceptr,
        mtp_pos: usize,
        attend: bool,
    ) -> Result<(), String> {
        let stated = device
            .stated
            .as_ref()
            .ok_or("stated mtp: no stated device")?;
        let state = rows.stated.as_ref().ok_or("stated mtp: no stated rows")?;
        let dim = device.dim;
        let eps = crate::plan::description().values().norm_eps as f32;
        let embed = self.embed_table.0;
        device.cuda.launch(
            self.embed_kernel,
            (dim.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            &[
                embed,
                self.embed_f32.0,
                u64::from(tok),
                dim as u64,
                dim as u64,
                0,
            ],
        )?;
        self.rmsnorm(
            device.cuda,
            self.embed_f32,
            self.enorm,
            self.eh_in,
            dim,
            eps,
        )?;
        self.rmsnorm(
            device.cuda,
            hidden,
            self.hnorm,
            self.eh_in.offset(dim * 4),
            dim,
            eps,
        )?;
        let cx = RowsCx::<TiledLinear<'_>>::new(device.cuda, 1, None);
        let eh_proj = device.dense.borrow().resolve(self.eh_proj);
        stated
            .tiled
            .project(
                &cx,
                &state.scratch,
                &eh_proj,
                (self.eh_in, self.mtp_x),
                1,
                (true, true),
            )
            .map_err(|error| format!("stated mtp eh_proj: {error}"))?;
        self.rmsnorm(
            device.cuda,
            self.mtp_x,
            self.attn_norm,
            Deviceptr(rows.b.normed),
            dim,
            eps,
        )?;
        let attn_seg = vec![LaneSegment {
            first: 0,
            rows: 1,
            position: mtp_pos,
            regions: vec![lane.latent, lane.latent_scales],
            snapshots: Vec::new(),
            rotary: None,
        }];
        let idx_seg = vec![LaneSegment {
            first: 0,
            rows: 1,
            position: mtp_pos,
            regions: vec![lane.idx_keys, lane.idx_gates, lane.idx_pooled],
            snapshots: Vec::new(),
            rotary: None,
        }];
        device.stated_absorbed_exec(
            (stated, state),
            &self.absorbed,
            (&attn_seg, &idx_seg),
            Deviceptr(rows.b.normed),
            1,
            "stated mtp",
            attend,
        )?;
        Ok(())
    }

    fn seed(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        let norm_weight = self.tail_norm;
        if n == 0 {
            return Ok(());
        }
        let stated = device
            .stated
            .as_ref()
            .ok_or("stated mtp: no stated device")?;
        let state = rows.stated.as_ref().ok_or("stated mtp: no stated rows")?;
        let dim = device.dim;
        let eps = crate::plan::description().values().norm_eps as f32;
        let cx = RowsCx::<TiledLinear<'_>>::new(device.cuda, n, None);
        stated
            .residual
            .manifold("stated mtp seed head")?
            .head(
                &cx,
                (Deviceptr(rows.b.stream), norm_weight, state.head),
                (eps, true),
            )
            .map_err(|error| format!("stated mtp seed head: {error}"))?;
        // Every position after the first caches its MTP latents: its token's embedding and the
        // hidden it follows, through eh_proj and the attention's caching half, the whole pass at
        // once (a prompt chunk on the chunk bodies, a step's rows on the row GEMV's bits).
        for seg in device.step_segs(p0, n) {
            let lane_id = if seg.lane == super::lanes::NO_LANE {
                device.lanes.as_ref().map_or(0, |l| l.selected)
            } else {
                seg.lane
            };
            let lane = self.ensure_lane(device, lane_id)?;
            // A seed entering where an adoption carried the latents writes none before it.
            let first = usize::from(seg.p0 == 0 || lane.adopted == Some(seg.p0));
            let rows_n = seg.n - first;
            if rows_n > 0 {
                let seed = self.seed_rows(device, rows_n)?;
                let cuda = device.cuda;
                // Row t follows the hidden at the position before its own: the lane's last one for
                // the segment's first row, else the pass's previous row.
                let mut placed = 0;
                if first == 0 {
                    cuda.copy_dtod_async(&seed.hidden, &lane.last_hidden, dim * 4)?;
                    placed = 1;
                }
                if rows_n > placed {
                    let from = seg.row0 + first + placed - 1;
                    cuda.copy_dtod_async(
                        &seed.hidden.offset(placed * dim * 4),
                        &state.head.offset(from * dim * 4),
                        (rows_n - placed) * dim * 4,
                    )?;
                }
                let cx = RowsCx::<TiledLinear<'_>>::new(cuda, rows_n, None);
                let tokens = rows.b.row_ids + ((seg.row0 + first) * 4) as u64;
                cx.call(
                    self.embed,
                    calls::embed_rows(self.embed_table.0, seed.embed.0, tokens, (dim, dim), rows_n),
                )
                .map_err(|error| format!("stated mtp seed embed: {error}"))?;
                let norm = |(x, w, out): (Deviceptr, Deviceptr, Deviceptr), stride: usize| {
                    cx.call(
                        self.rows_norm,
                        calls::RmsNorm::new(x.0, w.0, out.0, dim, eps)
                            .rows_call(rows_n, dim, stride),
                    )
                    .map_err(|error| format!("stated mtp seed norm: {error}"))
                };
                norm((seed.embed, self.enorm, seed.eh_in), 2 * dim)?;
                norm(
                    (seed.hidden, self.hnorm, seed.eh_in.offset(dim * 4)),
                    2 * dim,
                )?;
                let bulk = device.stated_bulk(state, rows_n);
                stated
                    .tiled
                    .project(
                        &cx,
                        &state.scratch,
                        &self.eh_proj,
                        (seed.eh_in, seed.mtp_x),
                        rows_n,
                        (!bulk, true),
                    )
                    .map_err(|error| format!("stated mtp seed eh_proj: {error}"))?;
                let normed = Deviceptr(rows.b.normed);
                norm((seed.mtp_x, self.attn_norm, normed), dim)?;
                let position = seg.p0 + first - 1;
                let attn_seg = vec![LaneSegment {
                    first: 0,
                    rows: rows_n,
                    position,
                    regions: vec![lane.latent, lane.latent_scales],
                    snapshots: Vec::new(),
                    rotary: None,
                }];
                let idx_seg = vec![LaneSegment {
                    first: 0,
                    rows: rows_n,
                    position,
                    regions: vec![lane.idx_keys, lane.idx_gates, lane.idx_pooled],
                    snapshots: Vec::new(),
                    rotary: None,
                }];
                device.stated_absorbed_exec(
                    (stated, state),
                    &self.absorbed,
                    (&attn_seg, &idx_seg),
                    normed,
                    rows_n,
                    "stated mtp seed",
                    false,
                )?;
            }
            let last_h = state.head.offset((seg.row0 + seg.n - 1) * dim * 4);
            device
                .cuda
                .copy_dtod_async(&lane.last_hidden, &last_h, dim * 4)?;
            let keep = seg.n.min(super::rows::R_MAX);
            let skip = seg.n - keep;
            let src = state.head.offset((seg.row0 + skip) * dim * 4);
            device
                .cuda
                .copy_dtod_async(&lane.recent_hiddens, &src, keep * dim * 4)?;
            if let Some(entry) = self.lanes.borrow_mut().get_mut(&lane_id) {
                entry.recent_p0 = seg.p0 + skip;
                entry.recent_n = keep;
                entry.adopted = None;
            }
            self.keep_hiddens(device, lane_id, state.head, seg.row0, seg.p0, seg.n)?;
            self.ends.borrow_mut().insert(lane_id, seg.p0 + seg.n);
        }
        Ok(())
    }

    /// Each block's chain of up to `k` drafts, one MTP pass a draft. After each draft short of
    /// `k`, `more` sees the chain's probabilities so far and the layer drafts another only while
    /// it asks for one (the crate's `draft_while`): each pass is the same whatever `more` answers,
    /// so a draft it lets run is the token the full chain would have drafted.
    #[allow(clippy::too_many_arguments)]
    fn draft_blocks(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        blocks: &[DraftBlock],
        k: usize,
        more: KeepDrafting<'_>,
    ) -> Result<Vec<Drafts>, String> {
        let stated = device
            .stated
            .as_ref()
            .ok_or("stated mtp: no stated device")?;
        let state = rows.stated.as_ref().ok_or("stated mtp: no stated rows")?;
        let dim = device.dim;
        let world = device.routed_geometry.world;
        let local_vocab = crate::plan::vocab_per_rank();
        let eps = crate::plan::description().values().norm_eps as f32;
        let share = device.stated_share()?;
        let cx1 = RowsCx::<TiledLinear<'_>>::new(device.cuda, 1, share);
        let mut out = Vec::with_capacity(blocks.len());
        for block in blocks {
            let lane = self.ensure_lane(device, block.lane)?;
            let target_pos = block.d.saturating_sub(1);
            let src_hidden = if lane.recent_n > 0
                && target_pos >= lane.recent_p0
                && target_pos < lane.recent_p0 + lane.recent_n
            {
                lane.recent_hiddens
                    .offset((target_pos - lane.recent_p0) * dim * 4)
            } else {
                lane.last_hidden
            };
            device
                .cuda
                .copy_dtod_async(&self.cur_hidden, &src_hidden, dim * 4)?;
            let mut cur_tok = block.anchor;
            let mut ids = Vec::with_capacity(k);
            let mut probs = Vec::with_capacity(k);
            // The step's position past the anchor is the counter the loop carries: step n drafts
            // at d - 1 + n, so the position is the loop variable and not a second one beside it.
            for mtp_pos in block.d.saturating_sub(1)..block.d.saturating_sub(1) + k {
                // 1. eh_proj + absorbed MLA attention
                self.run_eh_and_attn(device, rows, lane, cur_tok, self.cur_hidden, mtp_pos, true)?;
                if world > 1 {
                    cx1.call(
                        stated.token[3],
                        calls::narrow(rows.b.attn_out, state.branch.0, dim),
                    )
                    .map_err(|error| format!("stated mtp narrow attn: {error}"))?;
                    device.reduce_layer_rows(
                        rows,
                        "mtp_attn_ar",
                        span(rows.b.attn_out, dim * 2),
                        span(rows.b.reduced, dim * 2),
                        1,
                    )?;
                    // Widen reduced BF16 row into branch_f32 via token_embed(table=reduced, tok=0).
                    device.cuda.launch(
                        self.embed_kernel,
                        (dim.div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                        &[
                            rows.b.reduced,
                            self.branch_f32.0,
                            0,
                            dim as u64,
                            dim as u64,
                            0,
                        ],
                    )?;
                    device.cuda.launch(
                        self.add_kernel,
                        (dim.div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                        &[self.mtp_x.0, self.branch_f32.0, dim as u64],
                    )?;
                } else {
                    device.cuda.launch(
                        self.add_kernel,
                        (dim.div_ceil(256) as u32, 1, 1),
                        (256, 1, 1),
                        &[self.mtp_x.0, state.branch.0, dim as u64],
                    )?;
                }
                // 2. MoE FFN (reusing stated_ffn directly)
                self.rmsnorm(
                    device.cuda,
                    self.mtp_x,
                    self.ffn_norm,
                    Deviceptr(rows.b.normed),
                    dim,
                    eps,
                )?;
                // The MTP layer's draft pass routes experts too, but it is not a decoder layer:
                // the coverage dump counts decoder layers only, as the producer's does.
                device.stated_ffn((stated, state), &self.ffn, rows.b, 0, 1, share, true)?;
                device.reduce_layer_rows(
                    rows,
                    "mtp_ffn_ar",
                    span(rows.b.attn_out, dim * 2),
                    span(rows.b.reduced, dim * 2),
                    1,
                )?;
                device.cuda.launch(
                    self.embed_kernel,
                    (dim.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    &[
                        rows.b.reduced,
                        self.branch_f32.0,
                        0,
                        dim as u64,
                        dim as u64,
                        0,
                    ],
                )?;
                device.cuda.launch(
                    self.add_kernel,
                    (dim.div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    &[self.mtp_x.0, self.branch_f32.0, dim as u64],
                )?;
                // 3. Shared head norm -> next cur_hidden & head scoring
                self.rmsnorm(
                    device.cuda,
                    self.mtp_x,
                    self.head_norm,
                    self.cur_hidden,
                    dim,
                    eps,
                )?;
                let (tok, prob) = if let Some(head) = self.head_e4m3.as_ref() {
                    // D3: E4M3 draft head scoring
                    let dev = StatedDraftDevice {
                        device,
                        rows,
                        partials: self.partials,
                        counters: self.counters,
                        reduce_in: Deviceptr(0),
                        reduce_out: Deviceptr(0),
                        reduce_f32: Deviceptr(0),
                        embed_kernel: None,
                        add_kernel: None,
                    };
                    gemv_e4m3(
                        &dev,
                        self.gemv_e4m3_kernel,
                        head,
                        self.cur_hidden,
                        self.head_logits_local,
                        1,
                    )
                    .map_err(|error| format!("stated mtp head_e4m3: {error}"))?;
                    let logits_ptr = if world > 1 {
                        device.cuda.synchronize()?;
                        let mut lb = vec![0u8; local_vocab * 4];
                        device.cuda.copy_dtoh(&mut lb, &self.head_logits_local)?;
                        let lw: Vec<u32> = lb
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        let seq = self.gather_seq.get();
                        self.gather_seq.set(seq.wrapping_add(1));
                        let gw = all_gather_u32_words(transport, &lw, world, seq)?;
                        let gb: Vec<u8> = gw.iter().flat_map(|w| w.to_le_bytes()).collect();
                        device.cuda.copy_htod(&self.head_logits_gathered, &gb)?;
                        self.head_logits_gathered
                    } else {
                        self.head_logits_local
                    };
                    device.cuda.launch(
                        self.argmax_prob_kernel,
                        (1, 1, 1),
                        (256, 1, 1),
                        &[
                            logits_ptr.0,
                            self.pick_tok.0,
                            self.pick_prob.0,
                            world as u64,
                            1,
                            local_vocab as u64,
                        ],
                    )?;
                    device.cuda.synchronize()?;
                    let mut tb = [0u8; 4];
                    let mut pb = [0u8; 4];
                    device.cuda.copy_dtoh(&mut tb, &self.pick_tok)?;
                    device.cuda.copy_dtoh(&mut pb, &self.pick_prob)?;
                    (u32::from_le_bytes(tb), f32::from_le_bytes(pb))
                } else {
                    // BF16 head fallback (`SPARKFLASH_DSPARK_HEAD_FP8=0`)
                    cx1.call(
                        stated.token[3],
                        calls::narrow(rows.b.lm_normed, self.cur_hidden.0, dim),
                    )
                    .map_err(|error| format!("stated mtp narrow head: {error}"))?;
                    let picked = device.head_rows(rows, tail, transport, 1)?;
                    (picked[0].0, 1.0f32)
                };
                ids.push(tok);
                probs.push(prob);
                cur_tok = tok;
                if ids.len() < k && more.is_some_and(|more| !more(&probs)) {
                    break;
                }
            }
            out.push((ids, probs));
        }
        Ok(out)
    }

    fn release(self, cuda: &Cuda) {
        let extra = self.lane_allocs.into_inner();
        let borrowed_extra: Vec<&Deviceptr> = extra.iter().collect();
        cuda.free_buffers(&borrowed_extra);
        let borrowed: Vec<&Deviceptr> = self.allocations.iter().collect();
        cuda.free_buffers(&borrowed);
    }
}

/// A lane's ring for a draft stage (doc 09 D1): the widened streams of the trailing rows of the
/// lane's last seeded pass, f32 `[R_MAX][streams * dim]`, at positions `p0..p0 + n`. The stage's
/// row at position `q` reads the main row at `q - 1`, so a pass's first row reads the ring.
#[derive(Clone, Copy)]
struct StageRing {
    rows: Deviceptr,
    p0: usize,
    n: usize,
}

impl StageRing {
    /// The ring's row at `position`, if it holds one.
    fn row(&self, position: usize, width: usize) -> Option<Deviceptr> {
        (position >= self.p0 && position < self.p0 + self.n)
            .then(|| self.rows.offset((position - self.p0) * width * 4))
    }
}

/// A draft stage's pass rows, f32, grown to the widest pass it has run: the hidden rows it reads
/// and its own stream (`[cap][streams * dim]` each), the entry's normed hidden rows (the same
/// width, and at least `2 * dim`: a joined entry's side-by-side rows), its folded, embedded
/// and mixed rows, and a plain stack's main rows under its final norm (`[cap][dim]` each).
#[derive(Clone, Copy)]
struct StageRows {
    cap: usize,
    hidden: Deviceptr,
    stream: Deviceptr,
    normed: Deviceptr,
    folded: Deviceptr,
    embed: Deviceptr,
    mixed: Deviceptr,
    finals: Deviceptr,
    in_arena: bool,
}

/// How a draft stage enters its residual.
enum StageEntry {
    /// A widened residual's (Qwen3.8's, Qwen4's): the main row's streams normed and folded (or
    /// each projected), the next token's embedding normed, `e_proj` and `h_proj` summed and
    /// widened ([StreamEntry]).
    Streams {
        entry: StreamEntry,
        embedding: TiledMatrix,
        hidden: TiledMatrix,
    },
    /// A plain residual's (Qwen3.6's): the normed embedding and hidden row side by side through
    /// the joined `eh_proj` ([JoinedEntry]).
    Joined {
        entry: JoinedEntry,
        projection: TiledMatrix,
    },
}

/// D1 for a stack whose MTP is a copy of one of its grouped-query blocks (doc 09 D1, Qwen's): the
/// stage enters through its [StageEntry], runs as the block it copies at its own index past the
/// language blocks ([DeviceLayer::run_block_stated], split as a layer on every rank), and folds
/// through its own `hc_head` connection (on a plain residual, its own final norm) to the rows
/// the LM head reads.
/// A seed caches the stage's keys and values over the pass's rows (its attention sublayer
/// alone); a draft chains the stage over its own stream, one row a sequence a step.
pub(super) struct StageDraft {
    stage: (usize, crate::plan::StatedBlock),
    entry: StageEntry,
    /// The stack's residual is plain: the stage reads the main rows under the stack's final
    /// norm, and a chained step its own rows under its own (`Qwen3_5MoeMTP`'s input and output,
    /// the hidden states the producer's model returns), where a widened stage reads the streams.
    plain: bool,
    hidden_norm: Deviceptr,
    embed_norm: Deviceptr,
    exit: LowRankMix,
    /// This rank's head weight as block-scaled E4M3 codes ([Self::head_copy]): what a draft
    /// step's rows are scored against, half the bytes of the head a verify row reads.
    head: Option<TiledMatrix>,
    table: Deviceptr,
    width: usize,
    /// `[R_MAX]` u32: a draft step's tokens.
    tokens: Deviceptr,
    /// `None` until the first wide prefill pass grows them (`> R_MAX`, in phase arena when active).
    rows: RefCell<Option<StageRows>>,
    /// Fixed `R_MAX` decode scratch kept outside the transient phase arena.
    decode_rows: RefCell<Option<StageRows>>,
    rings: RefCell<BTreeMap<usize, StageRing>>,
    grown: RefCell<Vec<Deviceptr>>,
    allocations: Vec<Deviceptr>,
}

impl StageDraft {
    fn open(
        device: &DeviceLayer<'_>,
        arena: &sparkflash_device::arena::ResidentArena,
        stage: (usize, crate::plan::StatedBlock),
    ) -> Result<Self, String> {
        let values = crate::plan::description().values();
        let wiring = values.stated();
        let (at, _) = stage;
        let (hc, dim) = (values.hc_mult, device.dim);
        let width = hc * dim;
        let mut allocations = Vec::new();
        let tail = |leaf: &str| -> Result<&'static str, String> {
            crate::plan::layer_claim_if(at, &format!("{leaf}.weight")).ok_or_else(|| {
                format!("stated draft stage: block {at} claims no tensor ending .{leaf}.weight")
            })
        };
        let hidden_norm =
            device.stated_vector(arena, tail("hnorm")?, (width, false), &mut allocations)?;
        let embed_norm =
            device.stated_vector(arena, tail("enorm")?, (dim, false), &mut allocations)?;
        let exit =
            device.stated_low_rank(arena, (Some(at), "hc_head"), (hc, dim), &mut allocations)?;
        let entry = if wiring.plain_residual {
            if let Some(scale) = sparkflash_model::active_profile()
                .speculation
                .mtp_fold_scale
            {
                return Err(format!(
                    "speculation.mtp_fold_scale={scale}: this stack's residual is plain, so its \
                     draft stage folds no streams; unset it"
                ));
            }
            StageEntry::Joined {
                entry: JoinedEntry::open(
                    device.cuda,
                    dim,
                    values.norm_eps as f32,
                    wiring.zero_centred,
                )?,
                projection: device.matrix(arena, tail("eh_proj")?, (dim, 2 * dim))?,
            }
        } else {
            Self::stream_entry(device, arena, (tail("e_proj")?, tail("h_proj")?), &exit)?
        };
        let table = resolve_embed_table(device, arena)?;
        let tokens = device.cuda.alloc(super::rows::R_MAX * 4, &mut 0)?;
        allocations.push(tokens);
        let head = Self::head_copy(device, arena, &mut allocations)?;
        Ok(Self {
            stage,
            entry,
            plain: wiring.plain_residual,
            hidden_norm,
            embed_norm,
            exit,
            head,
            table,
            width,
            tokens,
            rows: RefCell::new(None),
            decode_rows: RefCell::new(None),
            rings: RefCell::new(BTreeMap::new()),
            grown: RefCell::new(Vec::new()),
            allocations,
        })
    }

    /// A widened residual's entry: `e_proj` and `h_proj` (the claims `projections` names), and
    /// the fold the stage's entry reads: the layout's (`draft_fold`: the mean unless it states
    /// the sum, or each stream on its own), or the profile's `speculation.mtp_fold_scale` over
    /// it, which folds whatever the layout states.
    fn stream_entry(
        device: &DeviceLayer<'_>,
        arena: &sparkflash_device::arena::ResidentArena,
        (embedding, hidden): (&str, &str),
        exit: &LowRankMix,
    ) -> Result<StageEntry, String> {
        let values = crate::plan::description().values();
        let wiring = values.stated();
        let (hc, dim) = (values.hc_mult, device.dim);
        let fold = match sparkflash_model::active_profile()
            .speculation
            .mtp_fold_scale
        {
            Some(scale) => StreamFold::Scaled(scale),
            None if wiring.draft_each => StreamFold::Each,
            None if wiring.draft_sum_fold => StreamFold::Scaled(1.0),
            None => StreamFold::Scaled(1.0 / hc as f32),
        };
        let entry = StreamEntry::open(
            device.cuda,
            LowRankGeometry {
                streams: hc,
                hidden: dim,
                lowrank: exit.lowrank(),
                norm_eps: values.norm_eps as f32,
            },
            fold,
        )?;
        Ok(StageEntry::Streams {
            entry,
            embedding: device.matrix(arena, embedding, (dim, dim))?,
            hidden: device.matrix(arena, hidden, (dim, dim))?,
        })
    }

    /// The E4M3 copy of this rank's head weight a draft step is scored against (D165), under
    /// `drafter.head_fp8` (on unless the profile turns it off): a draft is verified against the
    /// stack's own head before it is kept, so the copy changes which drafts are proposed and
    /// never a token. `None` where the copy would not pay or cannot be read: a profile with the
    /// tensor cores off (the FMA row GEMV reads BF16 as fast), or a head on the rows family's
    /// own bodies (they read the head weight as it is).
    fn head_copy(
        device: &DeviceLayer<'_>,
        arena: &sparkflash_device::arena::ResidentArena,
        allocations: &mut Vec<Deviceptr>,
    ) -> Result<Option<TiledMatrix>, String> {
        if !sparkflash_model::active_profile().drafter.head_fp8() {
            return Ok(None);
        }
        let Some(stated) = device.stated.as_ref() else {
            return Ok(None);
        };
        let tiled = stated.tiled.unquantised();
        if stated.width_free.is_none() || !tiled.fp8_rows_on_tensor_cores() {
            return Ok(None);
        }
        let (vocab, dim) = (crate::plan::vocab_per_rank(), device.dim);
        let weight = slice(arena, "head.weight")?;
        if weight.bytes != vocab * dim * 2 {
            return Err(format!(
                "stated draft stage: head.weight holds {} bytes, not [{vocab}, {dim}] BF16",
                weight.bytes
            ));
        }
        let cuda = device.cuda;
        let (code_bytes, scale_bytes) =
            sparkflash_ops::tiled::TiledProjection::weight_bytes(vocab, dim);
        let codes = cuda.alloc(code_bytes, &mut 0)?;
        allocations.push(codes);
        let scales = cuda.alloc(scale_bytes, &mut 0)?;
        allocations.push(scales);
        let cx = RowsCx::<TiledLinear<'_>>::new(cuda, 1, None);
        tiled
            .quantise_weight(&cx, weight.ptr, (codes, scales), vocab, dim)
            .map_err(|error| format!("stated draft stage: the head's copy: {error}"))?;
        cuda.synchronize()?;
        Ok(Some(TiledMatrix::whole(codes, Some(scales), vocab, dim)))
    }

    fn clear_arena_scratch(&self) {
        let mut rows = self.rows.borrow_mut();
        if rows.as_ref().is_some_and(|r| r.in_arena) {
            *rows = None;
        }
    }

    /// The stage's rows for a pass of `n` rows. Passes `<= R_MAX` reuse a fixed decode buffer;
    /// wide prefill passes allocate from `VramPhaseArena` when active (or replace prior buffers).
    fn pass_rows(&self, device: &DeviceLayer<'_>, n: usize) -> Result<StageRows, String> {
        let (dim, width) = (device.dim, self.width);
        let normed_w = width.max(2 * dim);
        if n <= super::rows::R_MAX {
            let mut rows = self.decode_rows.borrow_mut();
            if let Some(held) = *rows
                && held.cap >= n
            {
                return Ok(held);
            }
            let cap = super::rows::R_MAX;
            let mut grown = self.grown.borrow_mut();
            let mut alloc = |floats: usize| -> Result<Deviceptr, String> {
                let ptr = device.cuda.alloc(floats * 4, &mut 0)?;
                grown.push(ptr);
                Ok(ptr)
            };
            let grown_rows = StageRows {
                cap,
                hidden: alloc(cap * width)?,
                stream: alloc(cap * width)?,
                normed: alloc(cap * normed_w)?,
                folded: alloc(cap * dim)?,
                embed: alloc(cap * dim)?,
                mixed: alloc(cap * dim)?,
                finals: alloc(cap * dim)?,
                in_arena: false,
            };
            *rows = Some(grown_rows);
            return Ok(grown_rows);
        }
        let mut rows = self.rows.borrow_mut();
        if let Some(held) = *rows
            && held.cap >= n
        {
            return Ok(held);
        }
        if let Some(held) = rows.take()
            && !held.in_arena
        {
            device.cuda.synchronize()?;
            let stale = [
                held.hidden,
                held.stream,
                held.normed,
                held.folded,
                held.embed,
                held.mixed,
                held.finals,
            ];
            let mut grown = self.grown.borrow_mut();
            grown.retain(|p| !stale.contains(p));
            device.cuda.free_buffers(&[
                &stale[0],
                &stale[1],
                &stale[2],
                &stale[3],
                &stale[4],
                &stale[5],
                &stale[6],
            ]);
        }
        let total_floats = n * (2 * width + normed_w + 4 * dim);
        if let Some(base) = device.alloc_top_in_phase_arena(total_floats * 4)? {
            let o0 = 0usize;
            let o1 = o0 + n * width * 4;
            let o2 = o1 + n * width * 4;
            let o3 = o2 + n * normed_w * 4;
            let o4 = o3 + n * dim * 4;
            let o5 = o4 + n * dim * 4;
            let o6 = o5 + n * dim * 4;
            let arena_rows = StageRows {
                cap: n,
                hidden: base.offset(o0),
                stream: base.offset(o1),
                normed: base.offset(o2),
                folded: base.offset(o3),
                embed: base.offset(o4),
                mixed: base.offset(o5),
                finals: base.offset(o6),
                in_arena: true,
            };
            *rows = Some(arena_rows);
            return Ok(arena_rows);
        }
        let mut grown = self.grown.borrow_mut();
        let mut alloc = |floats: usize| -> Result<Deviceptr, String> {
            let ptr = device.cuda.alloc(floats * 4, &mut 0)?;
            grown.push(ptr);
            Ok(ptr)
        };
        let grown_rows = StageRows {
            cap: n,
            hidden: alloc(n * width)?,
            stream: alloc(n * width)?,
            normed: alloc(n * normed_w)?,
            folded: alloc(n * dim)?,
            embed: alloc(n * dim)?,
            mixed: alloc(n * dim)?,
            finals: alloc(n * dim)?,
            in_arena: false,
        };
        *rows = Some(grown_rows);
        Ok(grown_rows)
    }

    /// Lane `lane`'s ring, allocated on its first use.
    fn ring(&self, device: &DeviceLayer<'_>, lane: usize) -> Result<StageRing, String> {
        if let Some(&ring) = self.rings.borrow().get(&lane) {
            return Ok(ring);
        }
        let rows = device
            .cuda
            .alloc(super::rows::R_MAX * self.width * 4, &mut 0)?;
        self.grown.borrow_mut().push(rows);
        let ring = StageRing { rows, p0: 0, n: 0 };
        self.rings.borrow_mut().insert(lane, ring);
        Ok(ring)
    }

    /// The lane a segment's rows belong to: its own, or the selected one of a single sequence.
    fn lane_of(device: &DeviceLayer<'_>, lane: usize) -> usize {
        if lane == super::lanes::NO_LANE {
            device.lanes.as_ref().map_or(0, |lanes| lanes.selected)
        } else {
            lane
        }
    }

    /// Enters `n` rows of `pass.hidden` with the ids at `tokens` into `pass.stream`.
    fn enter(
        &self,
        device: &DeviceLayer<'_>,
        state: &super::stated::StatedRows,
        pass: StageRows,
        (hidden, tokens): (Deviceptr, Deviceptr),
        n: usize,
    ) -> Result<(), String> {
        let stated = device
            .stated
            .as_ref()
            .ok_or("stated draft stage: no stated device")?;
        // The entry is replicated: every rank projects the whole rows, on the bulk tiles in a
        // prompt chunk and the row GEMV's bits in a step, as the walk's projections are.
        let bulk = device.stated_bulk(state, n);
        let linear = |matrix: TiledMatrix| TiledLinear {
            body: &stated.tiled,
            scratch: &state.scratch,
            matrix: device.dense.borrow().resolve(matrix),
            exact: !bulk,
            held: true,
            stage: None,
        };
        let cx = RowsCx::<TiledLinear<'_>>::new(device.cuda, n, None);
        let weights = |embedding, hidden| StreamEntryWeights {
            hidden_norm: self.hidden_norm,
            embed_norm: self.embed_norm,
            embedding,
            hidden,
            table: self.table,
        };
        match &self.entry {
            StageEntry::Streams {
                entry,
                embedding,
                hidden: projection,
            } => {
                let (embedding, projected) = (linear(*embedding), linear(*projection));
                entry.enter(
                    &cx,
                    &weights(&embedding, &projected),
                    StreamEntryRows {
                        normed: pass.normed,
                        folded: pass.folded,
                        embed: pass.embed,
                        mixed: pass.mixed,
                    },
                    (hidden, tokens, pass.stream),
                )
            }
            StageEntry::Joined { entry, projection } => {
                let joined = linear(*projection);
                entry.enter(
                    &cx,
                    &weights(&joined, &joined),
                    JoinedEntryRows {
                        embed: pass.embed,
                        joined: pass.normed,
                    },
                    (hidden, tokens, pass.stream),
                )
            }
        }
        .map_err(|error| format!("stated draft stage entry: {error}"))
    }

    /// Caches the stage's keys and values over the pass's rows p0..p0+n: row `q` enters with the
    /// main row at `q - 1` (the lane's ring for a segment's first row, zero at position 0) and
    /// its own token, and runs the stage's attention sublayer. The lanes' rings then take the
    /// pass's trailing main rows.
    fn seed(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        if n == 0 {
            return Ok(());
        }
        let state = rows
            .stated
            .as_ref()
            .ok_or("stated draft stage: no stated rows")?;
        let cuda = device.cuda;
        let width = self.width;
        let row = width * 4;
        let pass = self.pass_rows(device, n)?;
        let segs = device.step_segs(p0, n);
        let main = if self.plain {
            device.stated_fold(rows, None, (rows.b.stream, pass.finals), n)?;
            pass.finals
        } else {
            Deviceptr(rows.b.stream)
        };
        for seg in &segs {
            let ring = self.ring(device, Self::lane_of(device, seg.lane))?;
            let first = pass.hidden.offset(seg.row0 * row);
            // A segment past position 0 whose previous row the ring no longer holds (a prefix
            // reused or rewound to) enters on zero, as at position 0: the stage's one cached row
            // there is a draft's guess, never the model's output.
            match seg.p0.checked_sub(1).and_then(|q| ring.row(q, width)) {
                Some(previous) => cuda.copy_dtod_async(&first, &previous, row)?,
                None => cuda.memset_d8_async(first, 0, row)?,
            }
            if seg.n > 1 {
                cuda.copy_dtod_async(
                    &first.offset(row),
                    &main.offset(seg.row0 * row),
                    (seg.n - 1) * row,
                )?;
            }
        }
        self.enter(
            device,
            state,
            pass,
            (pass.hidden, Deviceptr(rows.b.row_ids)),
            n,
        )?;
        device.run_block_stated(rows, self.stage, &segs, (pass.stream.0, true), (p0, n))?;
        for seg in &segs {
            let lane = Self::lane_of(device, seg.lane);
            let ring = self.ring(device, lane)?;
            let keep = seg.n.min(super::rows::R_MAX);
            let skip = seg.n - keep;
            cuda.copy_dtod_async(
                &ring.rows,
                &main.offset((seg.row0 + skip) * row),
                keep * row,
            )?;
            self.rings.borrow_mut().insert(
                lane,
                StageRing {
                    p0: seg.p0 + skip,
                    n: keep,
                    ..ring
                },
            );
        }
        Ok(())
    }

    /// `k` greedy drafts for each block: step `j` runs the stage over one row a block at position
    /// `d + j`, entering with the main row at `d - 1` and the anchor at `j = 0`, and with its own
    /// stream and its previous pick after; its exit fold feeds the LM head.
    fn draft_blocks(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        blocks: &[DraftBlock],
        k: usize,
    ) -> Result<Vec<Drafts>, String> {
        let count = blocks.len();
        if count == 0 || k == 0 {
            return Ok(vec![(Vec::new(), Vec::new()); count]);
        }
        if count > super::rows::R_MAX {
            return Err(format!(
                "stated draft stage: {count} blocks in one pass, past the {} rows a step holds",
                super::rows::R_MAX
            ));
        }
        let state = rows
            .stated
            .as_ref()
            .ok_or("stated draft stage: no stated rows")?;
        let cuda = device.cuda;
        let width = self.width;
        let row = width * 4;
        let eps = crate::plan::description().values().norm_eps as f32;
        let pass = self.pass_rows(device, count)?;
        for (i, block) in blocks.iter().enumerate() {
            let lane = Self::lane_of(device, block.lane);
            let ring = self.ring(device, lane)?;
            let previous = block
                .d
                .checked_sub(1)
                .and_then(|q| ring.row(q, width))
                .ok_or_else(|| {
                    format!(
                        "stated draft stage: lane {lane}'s ring holds positions {}..{}, and its \
                         block drafts after {}",
                        ring.p0,
                        ring.p0 + ring.n,
                        block.d
                    )
                })?;
            cuda.copy_dtod_async(&pass.hidden.offset(i * row), &previous, row)?;
        }
        let mut picks: Vec<u32> = blocks.iter().map(|block| block.anchor).collect();
        let mut out = vec![(Vec::with_capacity(k), Vec::with_capacity(k)); count];
        for step in 0..k {
            let words: Vec<u8> = picks.iter().flat_map(|id| id.to_le_bytes()).collect();
            cuda.copy_htod(&self.tokens, &words)?;
            // A chained step reads the stage's last output: its streams, or on a plain residual
            // its rows under its own final norm, which the last step's head left.
            let hidden = match step {
                0 => pass.hidden,
                _ if self.plain => state.head,
                _ => pass.stream,
            };
            self.enter(device, state, pass, (hidden, self.tokens), count)?;
            let segs: Vec<super::lanes::Seg> = blocks
                .iter()
                .enumerate()
                .map(|(i, block)| super::lanes::Seg {
                    lane: block.lane,
                    p0: block.d + step,
                    n: 1,
                    row0: i,
                })
                .collect();
            device.run_block_stated(
                rows,
                self.stage,
                &segs,
                (pass.stream.0, false),
                (blocks[0].d + step, count),
            )?;
            device.stated_head(rows, None, eps, count, Some((&self.exit, pass.stream.0)))?;
            let scored =
                device.head_rows_folded(rows, tail, transport, count, self.head.as_ref())?;
            for ((pick, (ids, probs)), (id, _)) in picks.iter_mut().zip(&mut out).zip(scored) {
                // The chain is greedy, as the crate's: a draft carries no confidence of its own.
                ids.push(id);
                probs.push(1.0);
                *pick = id;
            }
        }
        Ok(out)
    }

    fn release(self, cuda: &Cuda) {
        let grown = self.grown.into_inner();
        cuda.free_buffers(&grown.iter().collect::<Vec<_>>());
        cuda.free_buffers(&self.allocations.iter().collect::<Vec<_>>());
    }
}

/// The draft stage a stated stack runs as a copy of one of its grouped-query blocks (doc 09 D1,
/// Qwen's MTP): its block index past the language blocks and the block it runs as. `None` for a
/// released stack, a stack with no draft stage, and GLM's MTP, which keeps its own drafter.
pub(super) fn grouped_draft_stage() -> Option<(usize, crate::plan::StatedBlock)> {
    crate::plan::description().stage_block()
}

/// Active stated-stack drafter: the configured drafter directory's (GLM's DFly2 release,
/// docs/models/glm53-dfly2-b6.md, else DFlash 2, D2), else the checkpoint's DFlare drafter
/// (doc 09 Inkling D), the stack's draft stage (doc 09 D1) or GLM's MTP layer (D1).
pub(super) enum StatedDraftKind {
    Mtp(Box<MtpDraft>),
    Stage(Box<StageDraft>),
    DFlash2(Box<DFlash2Draft>),
    Dflare(Box<super::stated_dflare::DflareDraft>),
    Dfly2(Box<super::stated_dfly2::StatedDfly2>),
}

/// The MTP layer's chain, the most drafts a step proposes: the run's `speculation.dspark_k`
/// (`SPARKFLASH_DSPARK_K`), else `speculation.drafts` (`SPARKFLASH_DRAFT_DRAFTS`), else
/// `speculation.depth` (`SPARKFLASH_DRAFT_DEPTH`; GLM-5.3-Flash's carried profile says 3, the
/// chain its crate drafted), else one draft. The layer drafts one token a pass, so the chain is
/// that layer stepped over its own output.
///
/// # Errors
/// A chain of no drafts, or one past the drafts a pass verifies after its token.
pub(super) fn mtp_chain(
    spec: &sparkflash_model::profile::SpeculationProfile,
) -> Result<usize, String> {
    let (name, chain) = match (spec.dspark_k, spec.drafts, spec.depth) {
        (Some(chain), _, _) => ("speculation.dspark_k", chain),
        (None, Some(chain), _) => ("speculation.drafts", chain),
        (None, None, Some(chain)) => ("speculation.depth", chain),
        (None, None, None) => return Ok(1),
    };
    let most = super::rows::R_MAX - 1;
    if chain == 0 || chain > most {
        return Err(format!(
            "{name}={chain}: the MTP layer drafts 1..={most} a step (a pass holds {} rows)",
            super::rows::R_MAX
        ));
    }
    Ok(chain)
}

/// Stated-stack drafter state held inside `DraftState`.
pub(super) struct StatedDraftState {
    kind: StatedDraftKind,
    /// `[block_size + 1]` u32 on device for `DraftState::ids()` (used by single-sequence verify).
    ids: Deviceptr,
    block_size: usize,
}

impl StatedDraftState {
    /// The stack's drafter, as [sparkflash_model::drafters::pick] chose it: a side-loaded
    /// DFly2 drafter (its kernels from `kernel_dir`) or DFlash 2 block from its directory, the
    /// DFlare drafter the checkpoint holds (`dflare`, opened over `rows`), or the stack's own MTP
    /// stack: its draft stage when the plan has one, else its MTP layer.
    pub(super) fn open(
        device: &DeviceLayer<'_>,
        (arena, rows): (&sparkflash_device::arena::ResidentArena, &RowsState),
        pick: &sparkflash_model::drafters::Pick,
        dflare: Option<(&Path, &sparkflash_ops::dflare::DflareConfig)>,
        max_rows: usize,
        kernel_dir: &Path,
    ) -> Result<Self, String> {
        use sparkflash_model::drafters::DraftKind;
        let directory = || {
            pick.directory
                .as_deref()
                .ok_or_else(|| format!("{pick}: a side-loaded drafter names no directory"))
        };
        let (kind, block_size) = match pick.kind {
            DraftKind::Dfly2 => {
                let draft = super::stated_dfly2::StatedDfly2::open(
                    device,
                    arena,
                    kernel_dir,
                    directory()?,
                )?;
                let block = draft.drafts();
                (StatedDraftKind::Dfly2(Box::new(draft)), block)
            }
            DraftKind::Dflash2 | DraftKind::Dflash => {
                let dflash = DFlash2Draft::open(device, arena, directory()?, max_rows)?;
                let block = dflash.block_size().clamp(1, super::rows::R_MAX - 1);
                (StatedDraftKind::DFlash2(Box::new(dflash)), block)
            }
            DraftKind::Dflare => {
                let checkpoint = dflare
                    .ok_or_else(|| format!("{pick}: the checkpoint holds no DFlare drafter"))?;
                let draft = super::stated_dflare::DflareDraft::open(
                    device, rows, arena, checkpoint, max_rows,
                )?;
                let block = draft.block_size().clamp(1, super::rows::R_MAX - 1);
                (StatedDraftKind::Dflare(Box::new(draft)), block)
            }
            DraftKind::Mtp => {
                if let Some(stage) = grouped_draft_stage() {
                    let draft = StageDraft::open(device, arena, stage)?;
                    // The chain's depth: the profile's, else two (the crate's chain, one stage
                    // stepped twice over its own stream).
                    let block = sparkflash_model::active_profile()
                        .speculation
                        .depth
                        .unwrap_or(2)
                        .clamp(1, super::rows::R_MAX - 1);
                    (StatedDraftKind::Stage(Box::new(draft)), block)
                } else {
                    let mtp = MtpDraft::open(device, arena)?;
                    let block = mtp_chain(&sparkflash_model::active_profile().speculation)?;
                    (StatedDraftKind::Mtp(Box::new(mtp)), block)
                }
            }
            DraftKind::Dspark => {
                return Err(format!(
                    "{pick}: a DSpark block drafts on the released stack, not a stated one"
                ));
            }
        };
        crate::plan::set_stated_draft_block(block_size);
        let ids = device.cuda.alloc((block_size + 1) * 4, &mut 0)?;
        Ok(Self {
            kind,
            ids,
            block_size,
        })
    }

    pub(super) fn block_size(&self) -> usize {
        self.block_size
    }

    pub(super) fn ids(&self) -> u64 {
        self.ids.0
    }

    /// What drafts: the kind the ledger and the boot line name.
    pub(super) fn kind(&self) -> sparkflash_model::drafters::DraftKind {
        use sparkflash_model::drafters::DraftKind;
        match &self.kind {
            StatedDraftKind::Mtp(_) | StatedDraftKind::Stage(_) => DraftKind::Mtp,
            StatedDraftKind::DFlash2(d) => d.kind(),
            StatedDraftKind::Dflare(_) => DraftKind::Dflare,
            StatedDraftKind::Dfly2(_) => DraftKind::Dfly2,
        }
    }

    pub(super) fn dflash_tap(&self) -> Option<(Kernel, Deviceptr, Vec<usize>, usize)> {
        match &self.kind {
            StatedDraftKind::DFlash2(d) => Some(d.tap_info()),
            StatedDraftKind::Mtp(_)
            | StatedDraftKind::Stage(_)
            | StatedDraftKind::Dflare(_)
            | StatedDraftKind::Dfly2(_) => None,
        }
    }

    /// A DFly2 drafter's selection tap (the copy kernel, the buffer, the paired layers).
    pub(super) fn dfly2_sel_tap(&self) -> Option<(Kernel, u64, [usize; 3])> {
        match &self.kind {
            StatedDraftKind::Dfly2(d) => Some(d.sel_tap()),
            _ => None,
        }
    }

    /// Whether the drafter can draft the anchor at `pos` of `lane`: a DFly2 drafter reads the
    /// target's rows before the anchor, which a step it did not see leaves it without.
    pub(super) fn ready(&self, lane: usize, pos: usize) -> bool {
        match &self.kind {
            StatedDraftKind::Dfly2(d) => d.ready(lane, pos),
            _ => true,
        }
    }

    /// A DFlare drafter's tap sink, which the walks fill.
    pub(super) fn dflare_tap(&self) -> Option<sparkflash_ops::dflare::TapSink> {
        match &self.kind {
            StatedDraftKind::Dflare(d) => Some(d.sink()),
            _ => None,
        }
    }

    /// A DFlare drafter's lane memory.
    pub(super) fn dflare_lane(&self) -> Option<super::stated_dflare::DflareLaneNeeds> {
        match &self.kind {
            StatedDraftKind::Dflare(d) => Some(d.lane_needs()),
            _ => None,
        }
    }

    /// The resume point a lane adopting `src`'s prefix (`shared` positions) at `start` can take,
    /// for a drafter whose lane state lives beside the lane's memory (D145). The DFlare drafter's
    /// and the draft stage's lane state is the lane copy's, or enters on zero.
    pub(super) fn adopt_start(&self, src: usize, start: usize, shared: usize) -> usize {
        match &self.kind {
            StatedDraftKind::DFlash2(_) | StatedDraftKind::Dfly2(_) => start,
            StatedDraftKind::Mtp(m) => m.adopt_start(src, start, shared),
            StatedDraftKind::Dflare(_) | StatedDraftKind::Stage(_) => start,
        }
    }

    /// What the drafter keeps of a lane beside the lane's rows, for a state store
    /// ([super::lanes::DraftKept]). The MTP layer reads its own cached rows from a sequence's
    /// first position, so they travel with the target's; every other drafter seeds what it needs
    /// from the rows that follow a resume, or keeps its rings in the lane's memory.
    ///
    /// # Errors
    /// Rows the store cannot carry a position at a time.
    pub(super) fn kept(
        &self,
        device: &DeviceLayer<'_>,
    ) -> Result<Option<super::lanes::DraftKept>, String> {
        match &self.kind {
            StatedDraftKind::Mtp(m) => m.kept(device).map(Some),
            _ => Ok(None),
        }
    }

    /// A state store keeps the lanes from here on ([MtpDraft::keep_points]).
    pub(super) fn keep_points(&self, resume_step: usize) {
        if let StatedDraftKind::Mtp(m) = &self.kind {
            m.keep_points(resume_step);
        }
    }

    /// The point the scheduler keeps lane `lane`'s prompt at ([MtpDraft::pin_point]).
    ///
    /// # Errors
    /// A driver failure.
    pub(super) fn pin_point(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        point: Option<usize>,
    ) -> Result<(), String> {
        match &self.kind {
            StatedDraftKind::Mtp(m) => m.pin_point(device, lane, point),
            _ => Ok(()),
        }
    }

    /// Positions `[first, first + count)` of what the drafter keeps of lane `lane`
    /// ([Self::kept]).
    ///
    /// # Errors
    /// A drafter that keeps nothing, rows the lane did not seed, or a driver failure.
    pub(super) fn export_kept_rows(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        first: usize,
        count: usize,
        out: &mut [u8],
    ) -> Result<(), String> {
        match &self.kind {
            StatedDraftKind::Mtp(m) => m.export_kept_rows(device, lane, first, count, out),
            _ => Err("stated draft: this drafter keeps no rows of a lane".to_owned()),
        }
    }

    /// The drafter's point of lane `lane` at `at` ([Self::kept]).
    ///
    /// # Errors
    /// A drafter that keeps nothing, a point the lane no longer holds, or a driver failure.
    pub(super) fn export_kept_point(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        at: usize,
    ) -> Result<Vec<u8>, String> {
        match &self.kind {
            StatedDraftKind::Mtp(m) => m.export_kept_point(device, lane, at),
            _ => Err("stated draft: this drafter keeps no point of a lane".to_owned()),
        }
    }

    /// Writes [Self::export_kept_rows]'s bytes as positions `[first, first + count)` of lane
    /// `lane`.
    ///
    /// # Errors
    /// A drafter that keeps nothing, bytes short of the rows, or a driver failure.
    pub(super) fn import_kept_rows(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        first: usize,
        count: usize,
        bytes: &[u8],
    ) -> Result<(), String> {
        match &self.kind {
            StatedDraftKind::Mtp(m) => m.import_kept_rows(device, lane, first, count, bytes),
            _ => Err("stated draft: this drafter keeps no rows of a lane".to_owned()),
        }
    }

    /// Lane `lane` resumes at `at` from [Self::export_kept_point]'s bytes.
    ///
    /// # Errors
    /// A drafter that keeps nothing, bytes that are not a point, or a driver failure.
    pub(super) fn import_kept_point(
        &self,
        device: &DeviceLayer<'_>,
        lane: usize,
        at: usize,
        bytes: &[u8],
    ) -> Result<(), String> {
        match &self.kind {
            StatedDraftKind::Mtp(m) => m.import_kept_point(device, lane, at, bytes),
            _ => Err("stated draft: this drafter keeps no point of a lane".to_owned()),
        }
    }

    /// Lane `lane` took its positions from a state store: what the drafter kept for the lane
    /// before belongs to other tokens and is dropped. Its next commit starts a fresh span; the
    /// drafts are verified, so this changes acceptance only.
    pub(super) fn forget_lane(&self, lane: usize) {
        match &self.kind {
            StatedDraftKind::DFlash2(d) => {
                d.spans.borrow_mut().remove(&lane);
            }
            StatedDraftKind::Dfly2(d) => d.forget(lane),
            // The DFlare rings travel with the lane's rows; the draft stage's rings are seeded
            // again by the prompt's own rows.
            StatedDraftKind::Mtp(_) | StatedDraftKind::Dflare(_) | StatedDraftKind::Stage(_) => {}
        }
    }

    /// Carries `src`'s drafter lane state to `own` for an adoption at `start` (D145).
    pub(super) fn adopt(
        &self,
        device: &DeviceLayer<'_>,
        own: usize,
        src: usize,
        start: usize,
    ) -> Result<(), String> {
        match &self.kind {
            StatedDraftKind::DFlash2(d) => d.adopt(device.cuda, own, src),
            StatedDraftKind::Dfly2(d) => {
                // Its kept rows are the step's last ones; the adopting lane's next step seeds it.
                d.forget(own);
                Ok(())
            }
            StatedDraftKind::Mtp(m) => m.adopt(device, own, src, start),
            StatedDraftKind::Dflare(_) | StatedDraftKind::Stage(_) => Ok(()),
        }
    }

    pub(super) fn clear_arena_scratch(&self) {
        match &self.kind {
            StatedDraftKind::Mtp(m) => m.clear_arena_scratch(),
            StatedDraftKind::Stage(stage) => stage.clear_arena_scratch(),
            _ => {}
        }
    }

    pub(super) fn seed(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        match &self.kind {
            StatedDraftKind::DFlash2(d) => d.seed(device, rows, p0, n),
            StatedDraftKind::Dfly2(d) => d.seed(device, rows, p0, n),
            StatedDraftKind::Dflare(d) => d.seed(device, rows, p0, n),
            StatedDraftKind::Mtp(m) => m.seed(device, rows, p0, n),
            StatedDraftKind::Stage(stage) => stage.seed(device, rows, p0, n),
        }
    }

    /// Each block's drafts, up to `k`. The MTP layer drafts one token a pass, so it stops early
    /// once `more` (the verify's depth rule over the probabilities so far) asks for no further
    /// draft; a block drafter proposes its whole block in one pass and ignores it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_blocks(
        &self,
        device: &DeviceLayer<'_>,
        rows: &RowsState,
        tail: &crate::tp4_tail::TailStage,
        transport: &dyn sparkflash_comm::transport::Transport,
        blocks: &[DraftBlock],
        k: usize,
        more: KeepDrafting<'_>,
    ) -> Result<Vec<Drafts>, String> {
        match &self.kind {
            StatedDraftKind::DFlash2(d) => d.draft_blocks(device, rows, transport, blocks, k),
            StatedDraftKind::Dfly2(d) => d.draft_blocks(device, rows, blocks, k, more),
            StatedDraftKind::Dflare(d) => d.draft_blocks(device, rows, blocks, k),
            StatedDraftKind::Mtp(m) => {
                m.draft_blocks(device, rows, tail, transport, blocks, k, more)
            }
            StatedDraftKind::Stage(stage) => {
                stage.draft_blocks(device, rows, tail, transport, blocks, k)
            }
        }
    }

    pub(super) fn release(self, cuda: &Cuda) {
        cuda.free_buffers(&[&self.ids]);
        match self.kind {
            StatedDraftKind::DFlash2(d) => d.release(cuda),
            StatedDraftKind::Dfly2(d) => d.release(cuda),
            StatedDraftKind::Dflare(d) => d.release(cuda),
            StatedDraftKind::Mtp(m) => m.release(cuda),
            StatedDraftKind::Stage(stage) => stage.release(cuda),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{RingSpan, selected_drafts};

    /// A block of eight writes seven drafts from word 0 and their confidences from word 8: the
    /// first draft is word 0's, never the word after it.
    #[test]
    fn drafts_are_read_from_the_selectors_first_word() {
        let block_size = 8;
        let mut words = vec![0u32; 2 * block_size];
        for edge in 0..block_size - 1 {
            words[edge] = 100 + edge as u32;
            words[block_size + edge] = (0.5 + edge as f32 / 16.0).to_bits();
        }
        let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (ids, probs) = selected_drafts(&raw, block_size, 3);
        assert_eq!(ids, [100, 101, 102]);
        assert_eq!(probs, [0.5, 0.5625, 0.625]);
        let (ids, _) = selected_drafts(&raw, block_size, block_size - 1);
        assert_eq!(ids, (100..107).collect::<Vec<_>>());
    }

    #[test]
    fn the_mtp_chain_is_the_stated_depth_and_refuses_one_past_a_pass() {
        use super::mtp_chain;
        use sparkflash_model::profile::SpeculationProfile;
        let most = super::super::rows::R_MAX - 1;
        assert_eq!(mtp_chain(&SpeculationProfile::default()), Ok(1));
        let glm = SpeculationProfile {
            depth: Some(3),
            ..SpeculationProfile::default()
        };
        assert_eq!(
            mtp_chain(&glm),
            Ok(3),
            "the carried GLM profile chains three"
        );
        let drafts = SpeculationProfile {
            drafts: Some(2),
            ..glm.clone()
        };
        assert_eq!(
            mtp_chain(&drafts),
            Ok(2),
            "speculation.drafts wins over depth"
        );
        let run = SpeculationProfile {
            dspark_k: Some(1),
            ..drafts.clone()
        };
        assert_eq!(mtp_chain(&run), Ok(1), "the run's dspark_k wins");
        for chain in [0, most + 1] {
            let error = mtp_chain(&SpeculationProfile {
                depth: Some(chain),
                ..SpeculationProfile::default()
            })
            .expect_err("refused");
            assert!(
                error.starts_with(&format!("speculation.depth={chain}")),
                "{error}"
            );
        }
    }

    #[test]
    fn a_resumed_lane_reads_only_the_ring_positions_of_its_own_sequence() {
        // D145, at DFlash 2's ring (2047 + 1 + 8).
        let ring = 2056;
        let fresh = RingSpan::committed(None, 0, 100, ring);
        assert_eq!(fresh, RingSpan { floor: 0, end: 100 });
        // A step after a rejected verify resumes inside the span: nothing changes.
        let step = RingSpan::committed(Some(fresh), 96, 4, ring);
        assert_eq!(step, RingSpan { floor: 0, end: 100 });
        // A 22k-token turn wraps the ring; a later turn resuming its 36-token prefix finds those
        // slots holding the long turn's positions, so it reads from 36 on.
        let long = RingSpan::committed(Some(fresh), 0, 22_131, ring);
        let resumed = RingSpan::committed(Some(long), 36, 64, ring);
        assert_eq!(
            resumed,
            RingSpan {
                floor: 36,
                end: 100
            }
        );
        // A resume inside the window the ring still holds keeps it.
        let near = RingSpan::committed(Some(long), 22_000, 10, ring);
        assert_eq!(
            near,
            RingSpan {
                floor: 22_131 - ring,
                end: 22_010
            }
        );
        // A lane whose rings stop short of the resume point (or hold nothing) reads from it.
        assert_eq!(RingSpan::committed(Some(fresh), 500, 8, ring).floor, 500);
        assert_eq!(RingSpan::committed(None, 500, 8, ring).floor, 500);
        // A commit from 0 resets the rings.
        assert_eq!(RingSpan::committed(Some(resumed), 0, 8, ring).floor, 0);
    }
}
