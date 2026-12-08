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
// The drafter's arithmetic follows Tencent Hunyuan's AngelSpec (commit 9f11dd0, Apache License
// 2.0): angelspec/models/dflash.py, angelspec/models/draft/dflash.py, dsv41_mla.py and
// dsv41_attentive_correction.py, read for the DFly2 drafter's operations; no AngelSpec source is
// copied (NOTICE).

//! The DFly2 drafter (docs/models/ds41-dfly2-b6.md) on the DSpark drafter's core.
//!
//! Its three layers are DSpark stages in every part but attention ([DeviceLayer::draft_stages]
//! runs them): the mHC seams, the BF16 projections (on the decode-rows dense route), the
//! 128-expert top-3 MXFP4 MoE and the shared expert are the stage kernels as built. What is its
//! own:
//!
//! * **The read.** A layer keeps no ring. Its block of `block` rows (the anchor, then the mask
//!   token) attends the paired target layer's window ring and compressed store at the anchor's
//!   previous row, through that row's selection, plus the block's own keys in one softmax
//!   ([Dfly2Read::sel_tap] captures the selections the target computed; the seed keeps the last
//!   [SEED_ROWS] of a step's rows a lane).
//! * **The fusion.** The block's first row takes `gate * eh_proj([enorm(embed(anchor));
//!   hnorm(h)])`, h the target's final-normed hidden at the anchor's previous row.
//! * **The correction.** The final-normed block hiddens are corrected by a SwiGLU and a gated
//!   attention over `[hidden_norm(h); embed_norm(embed(prev))]`, prev the token before each slot:
//!   the anchor for the first two slots, the drafts after. The reference runs it as a chain, one
//!   slot after another; here it runs as a Jacobi iteration over the whole block, each pass
//!   correcting every slot from the drafts of the pass before, starting from the uncorrected
//!   head's. A slot's correction reads only the slots before it, so a pass that left the first i
//!   drafts unchanged has the first i + 1 exact: the chain's drafts in at most `drafts` passes,
//!   and in one when the uncorrected head already agrees.

use std::cell::{Cell, RefCell};
use std::path::Path;

use super::draft::{DSparkState, DraftBlock, Drafts, Stage, rows_lora, span};
use super::lanes::{NO_LANE, Seg};
use super::rows::{R_MAX, RowsState};
use super::*;
use sparkflash_kernels::cuda_driver::{HostMapped, Kernel, Module};
use sparkflash_kernels::dense_format::{DenseFormat, DenseGroups, DenseIo, RowForm};
use sparkflash_model::dfly2::{Dfly2Config, Dfly2Target};
use sparkflash_weights::safetensors::SafeTensorsSource;

/// The cubin of the drafter's own kernels.
pub(super) const CUBIN: &str = "dfly2_sm121.cubin";
/// The rows of a step a seed keeps a lane: the next anchor's previous row is one of the step's
/// last rows (a verify's accepted ones), whichever the acceptance turns out to be.
pub(super) const SEED_ROWS: usize = 8;
/// The chain's words: [0] and [1] the anchor (the previous token of the block's first two
/// slots), [2, 2 + drafts) the drafts, [USED, USED + drafts) the drafts the last pass read,
/// [PROBS, PROBS + drafts) the drafts' probabilities.
pub(super) const CHAIN_WORDS: usize = 24;
pub(super) const CHAIN_USED: usize = 9;
pub(super) const CHAIN_PROBS: usize = 17;
/// opt_draft_pick_seqs writes sequence g's pick at ids[g * stride + 1] and its probability at
/// ids[g * stride + offset + 1]: with ids = chain + 1 word and stride 1, the drafts land at
/// chain[2 + g] and the probabilities at chain[CHAIN_PROBS + g].
pub(super) const PICK_PROBS_OFFSET: u64 = (CHAIN_PROBS - 2) as u64;
/// dfly2_scan's chunk width here and opt_draft_fold_seqs's most chunks a row (a warp).
const SCAN_CHUNK: usize = 1024;
pub(super) const FOLD_MAX_CHUNKS: usize = 32;
/// The most rows a block takes: the decode-rows dense route's rows (dense_rows_sm121.cu).
const MAX_BLOCK: usize = 8;

struct Dfly2Kernels {
    _modules: Vec<Module>,
    attn: Kernel,
    scan: Kernel,
    cat_norm: Kernel,
    fuse: Kernel,
    add: Kernel,
    copy: Kernel,
}

/// The fusion's operands (mtp_fusion).
struct Fusion {
    enorm: u64,
    hnorm: u64,
    /// This rank's input columns of eh_proj, `[dim][2 dim / world]` BF16.
    eh: u64,
    gate: u64,
}

/// The correction's operands (hidden_correction), this rank's parts.
struct Correction {
    hidden_norm: u64,
    embed_norm: u64,
    /// gate_proj's rows then up_proj's, `[2][inter][2 dim]` BF16.
    gate_up: u64,
    /// down_proj's columns, `[dim][inter]` BF16.
    down: u64,
    inter: usize,
    /// The attention's inputs, whole on every rank: q_in `[q_lora][2 dim]`, kv_in
    /// `[latent][2 dim]`, block_gate `[heads][2 dim]`.
    q_in: u64,
    kv_in: u64,
    block_gate: u64,
    q_norm: u64,
    kv_norm: u64,
    /// This rank's heads: wq_b rows, the sink, the block sink, the rel-bias and gate-bias rows.
    wq_b: u64,
    sink: u64,
    block_sink: u64,
    rel_bias: u64,
    gate_bias: u64,
    /// wo_a / wo_b as a stage's ([DeviceLayer::draft_output] reads no other part of it).
    out: Stage,
}

/// The DFly2 drafter's read of the target and its own operands and scratch ([super::dfly2]).
pub(super) struct Dfly2Read {
    kernels: Dfly2Kernels,
    /// Rows a block: the anchor and its drafts.
    block: usize,
    /// The target layers the draft layers read, in layer order.
    layers: [usize; 3],
    fusion: Fusion,
    correction: Correction,
    /// The target's final norm (the hidden the fusion reads is final-normed) and its eps.
    target_norm: u64,
    target_eps: f32,
    chain: u64,
    /// The scan's `[inv_t bits, seed low, seed high, first index]`, written before a block.
    params: HostMapped,
    /// `[3][R_MAX][selected_stride]` u32: the step's rows' selections at the paired layers,
    /// written by the rows step's hook.
    sel_tap: u64,
    /// `[slots][3][SEED_ROWS][selected_stride]` u32 and `[slots][SEED_ROWS][dim]` BF16: each
    /// lane's kept rows (the last slot is the lane-less sequence's).
    lane_sel: u64,
    lane_hidden: u64,
    slots: usize,
    /// Each slot's kept rows: (the first's position, how many), or None when it holds none.
    ctx: RefCell<Vec<Option<(usize, usize)>>>,
    /// The block in flight: (context position, slot, kept row), for the draft layers' reads.
    current: Cell<(usize, usize, usize)>,
    block_keys: u64,
    corr_keys: u64,
    /// A one-row window ring the key kernel's round trip writes and nothing reads.
    scratch_ring: u64,
    fuse_cat: u64,
    f_part: u64,
    f_sum: u64,
    cat: u64,
    mlp: u64,
    mlp_act: u64,
    mlp_out: u64,
    q_lora: u64,
    q_normed: u64,
    kv_lat: u64,
    gate_lin: u64,
    delta: u64,
    delta_sum: u64,
    corrected: u64,
    collapse: u64,
    /// dfly2_scan's `[MAX_BLOCK][chunks]` greatest values, their indices and chunk masses.
    scan: [u64; 3],
    /// The blocks drafted so far, for the periodic report.
    passes: Cell<Tally>,
    allocations: Vec<Deviceptr>,
}

/// The blocks a [Dfly2Read] has drafted, for its periodic report.
#[derive(Clone, Copy, Default)]
struct Tally {
    blocks: u64,
    /// Correction passes.
    passes: u64,
    /// Drafts handed to the verify.
    drafts: u64,
    /// Blocks the depth rule ended before all k drafts were the chain's.
    stopped: u64,
    /// From the block's start to its first pass's read, and from there to its last pass's.
    first_ms: f64,
    later_ms: f64,
}

impl Dfly2Read {
    /// The selection tap for the rows state: the copy kernel, the buffer, and the layers whose
    /// seams it runs before (the layer after each paired one: the paired layer's selection is
    /// still the step's then).
    pub(super) fn sel_tap(&self) -> (Kernel, u64, [usize; 3]) {
        (
            self.kernels.copy,
            self.sel_tap,
            self.layers.map(|layer| layer + 1),
        )
    }

    /// Whether slot `slot`'s kept rows hold the row before `pos` (the anchor's).
    fn holds(&self, slot: usize, pos: usize) -> Option<usize> {
        let ctx = pos.checked_sub(1)?;
        let (first, kept) = self.ctx.borrow().get(slot).copied().flatten()?;
        (first..first + kept).contains(&ctx).then(|| ctx - first)
    }

    /// Whether the drafter can draft the anchor at `pos` of `lane` (its own lane, or [NO_LANE]
    /// for the lane-less sequence).
    pub(super) fn ready(&self, lane: usize, pos: usize) -> bool {
        let slot = if lane == NO_LANE {
            self.slots - 1
        } else {
            lane
        };
        slot < self.slots && self.holds(slot, pos).is_some()
    }

    /// Drops `lane`'s kept rows (its sequence changed under it).
    pub(super) fn forget(&self, lane: usize) {
        let slot = if lane == NO_LANE {
            self.slots - 1
        } else {
            lane
        };
        if let Some(entry) = self.ctx.borrow_mut().get_mut(slot) {
            *entry = None;
        }
    }

    /// `[block]` u32: the verify's ids, the anchor then the drafts.
    pub(super) fn verify_ids(&self) -> u64 {
        self.chain + 4
    }

    pub(super) fn release(self, cuda: &Cuda) {
        let borrowed: Vec<&Deviceptr> = self.allocations.iter().collect();
        cuda.free_buffers(&borrowed);
        cuda.free_host_mapped(&self.params);
    }
}

/// How a tensor is cut for this rank.
#[derive(Clone, Copy)]
pub(super) enum Cut {
    Whole,
    /// The rank's equal share of the first dimension.
    Rows,
    /// The rank's equal share of the last dimension.
    Cols,
}

/// A tensor's byte ranges in its file: (offset, length) pairs.
type Ranges = Vec<(u64, usize)>;

/// The release's tensors, cut and packed into one device allocation in the order taken.
pub(super) struct Pack<'s> {
    source: &'s SafeTensorsSource,
    world: usize,
    rank: usize,
    pieces: Vec<(String, Ranges, usize)>,
    bytes: usize,
}

impl<'s> Pack<'s> {
    /// An empty pack over `source` for `rank` of `world`.
    pub(super) const fn new(source: &'s SafeTensorsSource, world: usize, rank: usize) -> Self {
        Self {
            source,
            world,
            rank,
            pieces: Vec::new(),
            bytes: 0,
        }
    }

    /// Takes `name` (under `model.`), checking its stored dtype and shape, cut by `cut`: returns
    /// its offset in the pack.
    fn take(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        cut: Cut,
    ) -> Result<usize, String> {
        let (full, ranges, bytes) = self.ranges(name, dtype, shape, cut)?;
        let offset = self.bytes.next_multiple_of(256);
        self.bytes = offset + bytes;
        self.pieces.push((full, ranges, offset));
        Ok(offset)
    }

    /// This rank's bytes of `name` (under `model.`), checked and cut as [Self::take] takes it,
    /// read to the host rather than packed.
    pub(super) fn read(
        &self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        cut: Cut,
    ) -> Result<Vec<u8>, String> {
        let (full, ranges, _) = self.ranges(name, dtype, shape, cut)?;
        self.source
            .read_ranges(&full, &ranges)
            .map_err(|error| format!("dfly2 {full}: {error}"))
    }

    /// `name`'s full name, this rank's byte ranges of it and their total, its stored dtype and
    /// shape checked against `dtype` and `shape`.
    fn ranges(
        &self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        cut: Cut,
    ) -> Result<(String, Ranges, usize), String> {
        let full = format!("model.{name}");
        let header = self
            .source
            .header(&full)
            .map_err(|error| format!("dfly2 {full}: {error}"))?;
        let tensor = header
            .tensor(&full)
            .map_err(|error| format!("dfly2 {full}: {error}"))?;
        if tensor.dtype != dtype || tensor.shape != shape {
            return Err(format!(
                "dfly2 {full}: stored {} {:?}, this arm reads {dtype} {shape:?}",
                tensor.dtype, tensor.shape
            ));
        }
        let unit = match dtype {
            "F32" => 4,
            "BF16" => 2,
            _ => 1,
        };
        let total = shape.iter().product::<usize>() * unit;
        let lead = shape.first().copied().unwrap_or(1);
        let row = total / lead.max(1);
        let ranges = match cut {
            Cut::Whole => vec![(0, total)],
            Cut::Rows => {
                if lead % self.world != 0 {
                    return Err(format!(
                        "dfly2 {full}: {lead} rows do not split {} ways",
                        self.world
                    ));
                }
                let share = lead / self.world * row;
                vec![((self.rank * share) as u64, share)]
            }
            Cut::Cols => {
                let last = shape.last().copied().unwrap_or(1);
                if last % self.world != 0 || shape.len() != 2 {
                    return Err(format!(
                        "dfly2 {full}: {shape:?} does not split its columns {} ways",
                        self.world
                    ));
                }
                let share = row / self.world;
                (0..lead)
                    .map(|r| ((r * row + self.rank * share) as u64, share))
                    .collect()
            }
        };
        let bytes: usize = ranges.iter().map(|&(_, len)| len).sum();
        Ok((full, ranges, bytes))
    }

    /// Allocates the pack and reads every piece into it: returns its base.
    fn upload(self, cuda: &Cuda, allocations: &mut Vec<Deviceptr>) -> Result<u64, String> {
        let base = cuda.alloc(self.bytes.max(4), &mut 0)?;
        allocations.push(base);
        for (name, ranges, offset) in &self.pieces {
            let bytes = self
                .source
                .read_ranges(name, ranges)
                .map_err(|error| format!("dfly2 {name}: {error}"))?;
            cuda.copy_htod(&Deviceptr(base.0 + *offset as u64), &bytes)?;
        }
        Ok(base.0)
    }
}

/// Opens the DFly2 release in `dir` on this rank as a drafter core: its config checked against
/// the target (`target_config`, the target checkpoint's config.json, when the run has one), its
/// tensors cut for the rank, the stages, the fusion and the correction resident, and its own
/// kernels loaded. `target_norm` is the target's final norm (and eps) the seed applies to the
/// rows it keeps.
///
/// # Errors
/// A config this arm does not run or that does not pair with the target, a missing or misshapen
/// tensor, a missing kernel, or an allocation.
pub(super) fn open(
    device: &DeviceLayer<'_>,
    kernel_dir: &Path,
    dir: &Path,
    target_config: Option<&Path>,
    (target_norm, target_eps): (u64, f32),
) -> Result<DSparkState, String> {
    let cuda = device.cuda;
    let document = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|error| format!("dfly2 {}: {error}", dir.display()))?;
    let config = Dfly2Config::from_json(&document)
        .map_err(|error| format!("dfly2 {}: {error}", dir.display()))?;
    if let Some(path) = target_config {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("dfly2: target config {}: {error}", path.display()))?;
        let target = Dfly2Target::from_json(&text)
            .map_err(|error| format!("dfly2: target config {}: {error}", path.display()))?;
        config
            .check_target(&target)
            .map_err(|error| format!("dfly2 {}: {error}", dir.display()))?;
    }
    let world = crate::plan::world();
    let rank = device.tp_rank;
    let dim = device.dim;
    let heads = device.heads_per_rank as usize;
    let latent = device.head_width as usize;
    let lora = config.q_lora_rank;
    let block = config.block_size;
    let geometry = device.out_geometry;
    let inter = config.moe_intermediate_size / world;
    let corr_inter = config.hidden_correction / world;
    let experts = crate::plan::dspark_n_routed_experts();
    let vocab = crate::plan::vocab_per_rank();
    // Every fact a kernel or an instance compiles in, refused by name when the release differs.
    let layers: [usize; 3] = config
        .target_kv_layers
        .clone()
        .try_into()
        .map_err(|_| "dfly2: the arm runs three draft layers".to_owned())?;
    let checks = [
        (config.vocab_size == crate::plan::vocab(), "vocabulary"),
        (
            config.target_layers == crate::plan::n_layers(),
            "target depth",
        ),
        (
            layers
                .iter()
                .all(|&layer| layer + 1 < crate::plan::n_layers()),
            "paired layers' depth",
        ),
        (config.hidden_size == dim, "hidden width"),
        (config.num_attention_heads == heads * world, "heads"),
        (config.head_dim == latent && latent == 512, "latent width"),
        (config.hc_mult == device.hc_mult, "mHC copies"),
        (config.num_hidden_layers == 3, "draft layers"),
        ((2..=MAX_BLOCK).contains(&block), "block size"),
        (config.index_topk == device.index_topk, "selected keys"),
        (
            config.target_index_layers == config.target_kv_layers,
            "paired layers",
        ),
        (config.o_groups == geometry.groups * world, "output groups"),
        (config.o_lora_rank == geometry.o_lora_rank, "output rank"),
        (inter == super::draft::local_inter(), "expert width"),
        (config.moe_intermediate_size % world == 0, "expert split"),
        (config.hidden_correction % world == 0, "correction width"),
        (config.max_block_slots == 16, "block slots"),
        (
            vocab.div_ceil(SCAN_CHUNK) <= FOLD_MAX_CHUNKS,
            "vocabulary slice",
        ),
        (
            layers.iter().all(|&layer| {
                device
                    .compress_ratio
                    .get(layer)
                    .is_some_and(|&ratio| ratio > 0)
            }),
            "paired layers' compression",
        ),
        ((block - 1) <= CHAIN_USED - 2, "chain"),
    ];
    if let Some((_, what)) = checks.iter().find(|(ok, _)| !ok) {
        return Err(format!(
            "dfly2 {}: the release's {what} is not the one this arm runs (docs/models/ds41-dfly2-b6.md)",
            dir.display()
        ));
    }

    let source = sparkflash_weights::safetensors::open_checkpoint(dir)
        .map_err(|error| format!("dfly2 {}: {error}", dir.display()))?;
    let mut allocations = Vec::new();
    let mut pack = Pack::new(&source, world, rank);
    let d2 = 2 * dim;
    let q_rows = config.num_attention_heads * latent;
    let o_rows = config.o_groups * geometry.o_lora_rank;
    let o_inner = config.num_attention_heads * latent / config.o_groups;
    let full_inter = config.moe_intermediate_size;
    // The stages: offsets into the pack, resolved to pointers once it is uploaded.
    struct StageAt {
        seams: [[usize; 4]; 2],
        wq_a: usize,
        wkv: usize,
        q_norm: usize,
        wq_b: usize,
        kv_norm: usize,
        sink: usize,
        wo_a: usize,
        wo_b: usize,
        gate: usize,
        bias: usize,
        shared: [usize; 3],
        experts: Vec<[usize; 6]>,
    }
    let mut stage_at = Vec::with_capacity(3);
    for layer in 0..3 {
        let at = |leaf: &str| format!("layers.{layer}.{leaf}");
        let mut seam = |kind: &str, norm: &str| -> Result<[usize; 4], String> {
            Ok([
                pack.take(
                    &at(&format!("hc_{kind}_fn")),
                    "F32",
                    &[(2 + device.hc_mult) * device.hc_mult, device.hc_mult * dim],
                    Cut::Whole,
                )?,
                pack.take(
                    &at(&format!("hc_{kind}_base")),
                    "F32",
                    &[(2 + device.hc_mult) * device.hc_mult],
                    Cut::Whole,
                )?,
                pack.take(&at(&format!("hc_{kind}_scale")), "F32", &[3], Cut::Whole)?,
                pack.take(&at(norm), "BF16", &[dim], Cut::Whole)?,
            ])
        };
        let seams = [
            seam("attn", "attn_norm.weight")?,
            seam("ffn", "ffn_norm.weight")?,
        ];
        let wq_a = pack.take(&at("attn.wq_a.weight"), "BF16", &[lora, dim], Cut::Whole)?;
        let wkv = pack.take(&at("attn.wkv.weight"), "BF16", &[latent, dim], Cut::Whole)?;
        let q_norm = pack.take(&at("attn.q_norm.weight"), "BF16", &[lora], Cut::Whole)?;
        let wq_b = pack.take(&at("attn.wq_b.weight"), "BF16", &[q_rows, lora], Cut::Rows)?;
        let kv_norm = pack.take(&at("attn.kv_norm.weight"), "BF16", &[latent], Cut::Whole)?;
        let sink = pack.take(
            &at("attn.attn_sink"),
            "F32",
            &[config.num_attention_heads],
            Cut::Rows,
        )?;
        let wo_a = pack.take(
            &at("attn.wo_a.weight"),
            "BF16",
            &[o_rows, o_inner],
            Cut::Rows,
        )?;
        let wo_b = pack.take(&at("attn.wo_b.weight"), "BF16", &[dim, o_rows], Cut::Cols)?;
        let gate = pack.take(&at("ffn.gate.weight"), "BF16", &[experts, dim], Cut::Whole)?;
        let bias = pack.take(&at("ffn.gate.bias"), "F32", &[experts], Cut::Whole)?;
        let shared = [
            pack.take(
                &at("ffn.shared_experts.w1.weight"),
                "BF16",
                &[full_inter, dim],
                Cut::Rows,
            )?,
            pack.take(
                &at("ffn.shared_experts.w3.weight"),
                "BF16",
                &[full_inter, dim],
                Cut::Rows,
            )?,
            pack.take(
                &at("ffn.shared_experts.w2.weight"),
                "BF16",
                &[dim, full_inter],
                Cut::Cols,
            )?,
        ];
        let mut table = Vec::with_capacity(experts);
        for expert in 0..experts {
            let e = |leaf: &str| at(&format!("ffn.experts.{expert}.{leaf}"));
            // FP4 E2M1 packed two a byte, one ue8m0 scale per 32 inputs.
            let up_shapes = ([full_inter, dim / 2], [full_inter, dim / 32]);
            let down_shapes = ([dim, full_inter / 2], [dim, full_inter / 32]);
            table.push([
                pack.take(&e("w1.weight"), "I8", &up_shapes.0, Cut::Rows)?,
                pack.take(&e("w1.scale"), "F8_E8M0", &up_shapes.1, Cut::Rows)?,
                pack.take(&e("w3.weight"), "I8", &up_shapes.0, Cut::Rows)?,
                pack.take(&e("w3.scale"), "F8_E8M0", &up_shapes.1, Cut::Rows)?,
                pack.take(&e("w2.weight"), "I8", &down_shapes.0, Cut::Cols)?,
                pack.take(&e("w2.scale"), "F8_E8M0", &down_shapes.1, Cut::Cols)?,
            ]);
        }
        stage_at.push(StageAt {
            seams,
            wq_a,
            wkv,
            q_norm,
            wq_b,
            kv_norm,
            sink,
            wo_a,
            wo_b,
            gate,
            bias,
            shared,
            experts: table,
        });
    }
    let final_norm = pack.take("final_norm.weight", "BF16", &[dim], Cut::Whole)?;
    let fusion_at = [
        pack.take("mtp_fusion.enorm.weight", "BF16", &[dim], Cut::Whole)?,
        pack.take("mtp_fusion.hnorm.weight", "BF16", &[dim], Cut::Whole)?,
        pack.take("mtp_fusion.eh_proj.weight", "BF16", &[dim, d2], Cut::Cols)?,
        pack.take("mtp_fusion.gate", "BF16", &[dim], Cut::Whole)?,
    ];
    let hc = |leaf: &str| format!("hidden_correction.{leaf}");
    let ca = |leaf: &str| format!("hidden_correction.attention.{leaf}");
    let full_corr = config.hidden_correction;
    let n_heads = config.num_attention_heads;
    let slots16 = config.max_block_slots;
    let corr_at = [
        pack.take(&hc("hidden_norm.weight"), "BF16", &[dim], Cut::Whole)?,
        pack.take(&hc("embed_norm.weight"), "BF16", &[dim], Cut::Whole)?,
        // gate then up, adjacent: one two-group projection.
        pack.take(&hc("gate_proj.weight"), "BF16", &[full_corr, d2], Cut::Rows)?,
        pack.take(&hc("up_proj.weight"), "BF16", &[full_corr, d2], Cut::Rows)?,
        pack.take(
            &hc("down_proj.weight"),
            "BF16",
            &[dim, full_corr],
            Cut::Cols,
        )?,
        pack.take(&ca("q_in.weight"), "BF16", &[lora, d2], Cut::Whole)?,
        pack.take(&ca("kv_in.weight"), "BF16", &[latent, d2], Cut::Whole)?,
        pack.take(&ca("block_gate.weight"), "BF16", &[n_heads, d2], Cut::Whole)?,
        pack.take(&ca("q_norm.weight"), "BF16", &[lora], Cut::Whole)?,
        pack.take(&ca("kv_norm.weight"), "BF16", &[latent], Cut::Whole)?,
        pack.take(&ca("wq_b.weight"), "BF16", &[q_rows, lora], Cut::Rows)?,
        pack.take(&ca("attn_sink"), "F32", &[n_heads], Cut::Rows)?,
        pack.take(&ca("block_sink"), "F32", &[n_heads], Cut::Rows)?,
        pack.take(&ca("block_rel_bias"), "F32", &[n_heads, slots16], Cut::Rows)?,
        pack.take(
            &ca("block_gate_bias"),
            "F32",
            &[n_heads, slots16],
            Cut::Rows,
        )?,
        pack.take(&ca("wo_a.weight"), "BF16", &[o_rows, o_inner], Cut::Rows)?,
        pack.take(&ca("wo_b.weight"), "BF16", &[dim, o_rows], Cut::Cols)?,
    ];
    let packed = pack.bytes;
    let base = pack.upload(cuda, &mut allocations)?;
    let at = |offset: usize| base + offset as u64;
    // The gate/up pair must be one group stride apart.
    if corr_at[3] != corr_at[2] + corr_inter * d2 * 2 {
        return Err("dfly2: the correction's gate and up rows are not adjacent".to_owned());
    }
    let mut stages = Vec::with_capacity(3);
    for (index, s) in stage_at.iter().enumerate() {
        let words: Vec<u64> = (0..3)
            .flat_map(|leaf| {
                s.experts
                    .iter()
                    .flat_map(move |e| [at(e[2 * leaf]), at(e[2 * leaf + 1])])
            })
            .collect();
        let table_bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let table = cuda.alloc(table_bytes.len(), &mut 0)?;
        cuda.copy_htod(&table, &table_bytes)?;
        allocations.push(table);
        stages.push(Stage {
            attn_seam: s.seams[0].map(at),
            ffn_seam: s.seams[1].map(at),
            wq_a: (at(s.wq_a), 0),
            wkv: (at(s.wkv), 0),
            q_norm: at(s.q_norm),
            wq_b: (at(s.wq_b), 0),
            kv_norm: at(s.kv_norm),
            sink: at(s.sink),
            wo_a: (at(s.wo_a), 0),
            wo_b: (at(s.wo_b), 0),
            gate: at(s.gate),
            bias: at(s.bias),
            shared: s.shared.map(|offset| (at(offset), 0)),
            table: table.0,
            index,
            ring_codes: 0,
            ring_scales: 0,
        });
    }
    let correction = Correction {
        hidden_norm: at(corr_at[0]),
        embed_norm: at(corr_at[1]),
        gate_up: at(corr_at[2]),
        down: at(corr_at[4]),
        inter: corr_inter,
        q_in: at(corr_at[5]),
        kv_in: at(corr_at[6]),
        block_gate: at(corr_at[7]),
        q_norm: at(corr_at[8]),
        kv_norm: at(corr_at[9]),
        wq_b: at(corr_at[10]),
        sink: at(corr_at[11]),
        block_sink: at(corr_at[12]),
        rel_bias: at(corr_at[13]),
        gate_bias: at(corr_at[14]),
        out: Stage {
            attn_seam: [0; 4],
            ffn_seam: [0; 4],
            wq_a: (0, 0),
            wkv: (0, 0),
            q_norm: 0,
            wq_b: (0, 0),
            kv_norm: 0,
            sink: 0,
            wo_a: (at(corr_at[15]), 0),
            wo_b: (at(corr_at[16]), 0),
            gate: 0,
            bias: 0,
            shared: [(0, 0); 3],
            table: 0,
            index: 0,
            ring_codes: 0,
            ring_scales: 0,
        },
    };
    let fusion = Fusion {
        enorm: at(fusion_at[0]),
        hnorm: at(fusion_at[1]),
        eh: at(fusion_at[2]),
        gate: at(fusion_at[3]),
    };

    let kernels = {
        let (cubin, _sha) =
            cached_cubin(&kernel_dir.join(CUBIN)).map_err(|error| format!("dfly2: {error}"))?;
        let mut modules = Vec::new();
        let mut load = |name: &'static str| -> Result<Kernel, String> {
            let (module, kernel) = cuda.load_named(&cubin, name)?;
            modules.push(module);
            Ok(kernel)
        };
        let attn = load("dfly2_attn")?;
        let scan = load("dfly2_scan")?;
        let cat_norm = load("dfly2_cat_norm")?;
        let fuse = load("dfly2_fuse_slot0")?;
        let add = load("dfly2_add_bf16")?;
        let copy = load("dfly2_copy_u32")?;
        Dfly2Kernels {
            _modules: modules,
            attn,
            scan,
            cat_norm,
            fuse,
            add,
            copy,
        }
    };

    // The mask token's embedding row (the block's rows after the anchor), from the replicated
    // table.
    let table = device
        .embed_table
        .ok_or("dfly2: the drafter reads the replicated embedding table")?;
    let mut mask_row = vec![0u8; dim * 2];
    cuda.copy_dtoh(
        &mut mask_row,
        &Deviceptr(table + u64::from(config.mask_token_id) * (dim * 2) as u64),
    )?;
    let noise_row: Vec<f32> = mask_row
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16))
        .collect();

    let stride = crate::plan::selected_stride();
    let slots = sparkflash_model::active_profile()
        .runtime
        .concurrency
        .unwrap_or(32)
        .max(1)
        + 1;
    let mut scratch = 0usize;
    let mut alloc = |bytes: usize| -> Result<u64, String> {
        let pointer = cuda.alloc(bytes.max(4), &mut scratch)?;
        cuda.copy_htod(&pointer, &vec![0u8; bytes.max(4)])?;
        allocations.push(pointer);
        Ok(pointer.0)
    };
    let rows = MAX_BLOCK;
    let read = Dfly2Read {
        kernels,
        block,
        layers,
        fusion,
        target_norm,
        target_eps,
        chain: alloc(CHAIN_WORDS * 4)?,
        params: cuda.alloc_host_mapped(16, &mut 0)?,
        sel_tap: alloc(3 * R_MAX * stride * 4)?,
        lane_sel: alloc(slots * 3 * SEED_ROWS * stride * 4)?,
        lane_hidden: alloc(slots * SEED_ROWS * dim * 2)?,
        slots,
        ctx: RefCell::new(vec![None; slots]),
        current: Cell::new((0, 0, 0)),
        block_keys: alloc(rows * latent * 2)?,
        corr_keys: alloc(rows * latent * 2)?,
        scratch_ring: alloc(latent + latent / 32)?,
        fuse_cat: alloc(d2 * 2)?,
        f_part: alloc(dim * 2)?,
        f_sum: alloc(dim * 2)?,
        cat: alloc(rows * d2 * 2)?,
        mlp: alloc(2 * rows * correction.inter * 4)?,
        mlp_act: alloc(rows * correction.inter * 4)?,
        mlp_out: alloc(rows * dim * 2)?,
        q_lora: alloc(rows * lora * 2)?,
        q_normed: alloc(rows * lora * 2)?,
        kv_lat: alloc(rows * latent * 2)?,
        gate_lin: alloc(rows * n_heads * 4)?,
        delta: alloc(rows * dim * 2)?,
        delta_sum: alloc(rows * dim * 2)?,
        corrected: alloc(rows * dim * 2)?,
        collapse: alloc(SEED_ROWS * dim * 2)?,
        scan: {
            let entries = MAX_BLOCK * vocab.div_ceil(SCAN_CHUNK);
            [
                alloc(entries * 4)?,
                alloc(entries * 4)?,
                alloc(entries * 4)?,
            ]
        },
        correction,
        passes: Cell::new(Tally::default()),
        allocations,
    };
    eprintln!(
        "dfly2: {} on rank {rank}: {} MiB resident, {} MiB scratch, blocks of {block}, layers {:?}",
        dir.display(),
        packed >> 20,
        scratch >> 20,
        layers
    );
    DSparkState::open_dfly2(device, kernel_dir, stages, at(final_norm), noise_row, read)
}

impl DeviceLayer<'_> {
    /// The kept-rows slot of `lane` ([NO_LANE]: the selected lane, or the lane-less slot).
    fn dfly2_slot(&self, read: &Dfly2Read, lane: usize) -> Result<usize, String> {
        let slot = match (lane, self.lanes.as_ref()) {
            (NO_LANE, Some(lanes)) => lanes.selected,
            (NO_LANE, None) => read.slots - 1,
            (lane, _) => lane,
        };
        if slot >= read.slots - 1 && !(lane == NO_LANE && self.lanes.is_none()) {
            return Err(format!(
                "dfly2: lane {slot} is past the {} lanes the drafter keeps rows for",
                read.slots - 1
            ));
        }
        Ok(slot)
    }

    /// `layer`'s window ring (codes, scales) and its owner's compressed store (codes, scales) of
    /// `lane` ([NO_LANE]: the selected state).
    fn dfly2_cache(&self, lane: usize, layer: usize) -> Result<[u64; 4], String> {
        let (ring, codes, scales) = match self.lanes.as_ref() {
            Some(lanes) if lane != NO_LANE => {
                let pointers = lanes.pointers(lane);
                (
                    pointers.kv_ring,
                    pointers.store_codes,
                    pointers.store_scales,
                )
            }
            _ => {
                let seam = self.seam_ring.as_ref().ok_or("dfly2: no seam ring")?;
                (self.kv_ring_base, seam.store_codes.0, seam.store_scales.0)
            }
        };
        let ring_layer = ring + self.kv_ring.layer_offset(layer) as u64;
        let owner = self
            .owner_index_for(layer)
            .ok_or_else(|| format!("dfly2: layer {layer} has no kv-source owner"))?;
        let (code_bytes, scale_bytes) = super::seam_store_owner_bytes(self.max_positions)?;
        Ok([
            ring_layer + self.kv_ring.codes_offset(0)? as u64,
            ring_layer + self.kv_ring.scales_offset(0)? as u64,
            codes + (owner * code_bytes) as u64,
            scales + (owner * scale_bytes) as u64,
        ])
    }

    /// The selection list draft layer `index` reads for slot `slot`'s kept row `row`.
    fn dfly2_selected(read: &Dfly2Read, slot: usize, index: usize, row: usize) -> u64 {
        let stride = crate::plan::selected_stride();
        read.lane_sel + (((slot * 3 + index) * SEED_ROWS + row) * stride * 4) as u64
    }

    fn dfly2_copy(&self, read: &Dfly2Read, src: u64, dst: u64, words: usize) -> Result<(), String> {
        self.cuda.launch(
            read.kernels.copy,
            (words.div_ceil(256).min(1024) as u32, 1, 1),
            (256, 1, 1),
            &[src, dst, words as u64],
        )
    }

    /// Keeps the last [SEED_ROWS] rows of each of the step's sequences (rows p0..p0 + n): their
    /// selections at the paired layers (the tap) and their final-normed hiddens, which the next
    /// block of each reads at its anchor's previous row. A step the tap did not run on (a bulk or
    /// split chunk) leaves its sequences with no kept rows: their next step is a plain one.
    pub(super) fn dfly2_seed(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        p0: usize,
        n: usize,
    ) -> Result<(), String> {
        let read = draft.dfly2.as_deref().ok_or("dfly2: no read")?;
        let segs = self.step_segs(p0, n);
        // A step over R_MAX rows (a bulk or split prefill chunk) runs no tap.
        let tapped = rows.dfly2_sel.is_some() && n <= R_MAX && self.sp_rows(rows, n).is_none();
        if !tapped {
            for seg in &segs {
                let slot = self.dfly2_slot(read, seg.lane)?;
                read.ctx.borrow_mut()[slot] = None;
            }
            return Ok(());
        }
        let b = rows.b;
        let dim = self.dim;
        let hc = self.hc_mult;
        let stride = crate::plan::selected_stride();
        for seg in &segs {
            let slot = self.dfly2_slot(read, seg.lane)?;
            let kept = seg.n.min(SEED_ROWS);
            let first = seg.row0 + seg.n - kept;
            for index in 0..3 {
                self.dfly2_copy(
                    read,
                    read.sel_tap + ((index * R_MAX + first) * stride * 4) as u64,
                    Self::dfly2_selected(read, slot, index, 0),
                    kept * stride,
                )?;
            }
            // The head's own fold: the last layer's pre mix collapses the stream, then the
            // target's final norm.
            rows.hc_collapse(
                self.cuda,
                b.pre_mix + (first * hc * 4) as u64,
                b.stream + (first * hc * dim * 4) as u64,
                read.collapse,
                0,
                (1, kept, 0),
            )?;
            let norm = sparkflash_kernels::rmsnorm_launch::RmsNormLaunchParams {
                x: Deviceptr(read.collapse),
                weight: Deviceptr(read.target_norm),
                out: Deviceptr(read.lane_hidden + (slot * SEED_ROWS * dim * 2) as u64),
                rows: kept as u32,
                cols: dim as u32,
                eps: read.target_eps,
                trace_ring: 0,
                layer_id: 0,
                step_seq: 0,
            };
            sparkflash_kernels::rmsnorm_launch::launch(self.cuda, self.row_norm.1, &norm)?;
            read.ctx.borrow_mut()[slot] = Some((seg.p0 + seg.n - kept, kept));
        }
        Ok(())
    }

    /// Draft layer `index`'s attention over `seg`'s block (draft_stages' attention step): rope on
    /// the queries, the block's keys, the read of the paired layer's caches at the block's
    /// context row and of the block, and the inverse rope.
    pub(super) fn dfly2_stage_attn(
        &self,
        rows: &RowsState,
        read: &Dfly2Read,
        stage: &Stage,
        index: usize,
        seg: &Seg,
    ) -> Result<(), String> {
        let b = rows.b;
        let layer = read.layers[index];
        let (ctx_pos, slot, row) = read.current.get();
        let latent = self.head_width as usize;
        let q_cols = self.heads_per_rank as usize * latent;
        let rows_at = (seg.row0 * q_cols * 2) as u64;
        let (cos, sin) = self.rows_rope_tables(layer)?;
        let (_, rope) = self.opt_rope.ok_or("dfly2: the opt rope is not loaded")?;
        let pair_bytes = (self.rope_pairs as usize * 4 * seg.p0) as u64;
        self.cuda.launch(
            rope,
            (self.heads_per_rank, seg.n as u32, 1),
            (32, 1, 1),
            &[
                b.q + rows_at,
                cos + pair_bytes,
                sin + pair_bytes,
                u64::from(self.head_width),
                u64::from(self.rope_head_dim),
                u64::from(self.heads_per_rank),
                u64::from(self.rope_pairs),
                0,
            ],
        )?;
        self.dfly2_keys(
            rows,
            read,
            (b.kv_latent + (seg.row0 * latent * 2) as u64, stage.kv_norm),
            read.block_keys,
            (cos, sin),
            (seg.p0, seg.n),
        )?;
        let [ring_codes, ring_scales, store_codes, store_scales] =
            self.dfly2_cache(seg.lane, layer)?;
        self.cuda.launch(
            read.kernels.attn,
            (self.heads_per_rank, seg.n as u32, 1),
            (256, 1, 1),
            &[
                b.q + rows_at,
                store_codes,
                store_scales,
                ring_codes,
                ring_scales,
                Self::dfly2_selected(read, slot, index, row),
                stage.sink,
                read.block_keys,
                b.attn_body + rows_at,
                ctx_pos as u64,
                1,
                self.compress_ratio[layer] as u64,
                self.index_topk as u64,
                self.kv_ring.rows() as u64,
                seg.n as u64,
                0,
                0,
                0,
                0,
                0,
            ],
        )?;
        self.cuda.launch(
            rows.kernels.inv_rope,
            (self.heads_per_rank, seg.n as u32, 1),
            (32, 1, 1),
            &[
                b.attn_body + rows_at,
                cos,
                sin,
                u64::from(self.head_width),
                u64::from(self.rope_head_dim),
                seg.p0 as u64,
                0,
                // no o quantiser: DFly2's producer arithmetic is its own, unchecked (D254: DeepSeek's five released BF16/fp8 boundaries)
                0,
            ],
        )
    }

    /// kv_norm and rope of `n` latent rows at positions p0.. into `out` (BF16 keys), through the
    /// rows' KV kernel with a one-row scratch ring for its window round trip.
    fn dfly2_keys(
        &self,
        rows: &RowsState,
        read: &Dfly2Read,
        (latent_rows, norm): (u64, u64),
        out: u64,
        (cos, sin): (u64, u64),
        (p0, n): (usize, usize),
    ) -> Result<(), String> {
        let latent = self.head_width as u64;
        self.cuda.launch(
            rows.kernels.kv,
            (n as u32, 1, 1),
            (256, 1, 1),
            &[
                latent_rows,
                norm,
                u64::from(self.eps.to_bits()),
                cos,
                sin,
                out,
                read.scratch_ring,
                read.scratch_ring + latent,
                0,
                1,
                1,
                latent,
                u64::from(self.rope_head_dim),
                p0 as u64,
                0,
                // DFly2's producer arithmetic is its own, unchecked (D254: DeepSeek's five released BF16/fp8 boundaries): no BF16 kv_norm.
                0,
            ],
        )
    }

    /// One projection on the drafter's decode-rows route.
    #[allow(clippy::too_many_arguments)]
    fn dfly2_dense(
        &self,
        route: &DenseFormat,
        io: (RowForm, RowForm),
        weight: u64,
        a: (u64, usize),
        out: (u64, usize),
        shape: (usize, usize),
        n: usize,
        groups: DenseGroups,
    ) -> Result<(), String> {
        self.draft_dense(
            route,
            DenseIo::new(io.0, io.1),
            (weight, 0),
            a,
            out,
            shape,
            n,
            groups,
        )
    }

    /// The picks of `n` head rows at `logits` (the rank's slice, `vocab` apart) under `params`,
    /// gathered over the ranks into the chain's drafts and probabilities.
    fn dfly2_pick(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        read: &Dfly2Read,
        logits: u64,
        n: usize,
        (world, rank): (usize, usize),
    ) -> Result<(), String> {
        let vocab = crate::plan::vocab_per_rank();
        let chunks = vocab.div_ceil(SCAN_CHUNK);
        let slots = rows.b.argmax_gather;
        self.cuda.launch(
            read.kernels.scan,
            (chunks as u32, n as u32, 1),
            (512, 1, 1),
            &[
                logits,
                vocab as u64,
                vocab as u64,
                read.scan[0],
                read.scan[1],
                read.scan[2],
                read.params.device().0,
                (rank * vocab) as u64,
                SCAN_CHUNK as u64,
            ],
        )?;
        self.cuda.launch(
            draft.kernels.fold_seqs,
            (n as u32, 1, 1),
            (32, 1, 1),
            &[
                read.scan[0],
                read.scan[1],
                read.scan[2],
                chunks as u64,
                slots + (rank * n * 12) as u64,
            ],
        )?;
        self.exchange_slots(slots, 6 * n, rank, "dfly2 argmax gather")?;
        self.cuda.launch(
            draft.kernels.pick_seqs,
            (n as u32, 1, 1),
            (32, 1, 1),
            &[
                slots,
                world as u64,
                vocab as u64,
                n as u64,
                read.chain + 4,
                1,
                PICK_PROBS_OFFSET,
                0,
            ],
        )
    }

    /// One correction pass over the block's rows: [hidden_norm(dh); embed_norm(embed(prev))]
    /// (the hidden half on the first pass only), the SwiGLU and the gated attention, their sum
    /// over the ranks added to dh, the head over the corrected draft rows and the picks.
    #[allow(clippy::too_many_arguments)]
    fn dfly2_correct(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        read: &Dfly2Read,
        tail: &crate::tp4_tail::TailStage,
        (lane, d, ctx_pos, slot, row): (usize, usize, usize, usize, usize),
        first: bool,
        exchange: (usize, usize),
    ) -> Result<(), String> {
        let b = rows.b;
        let dim = self.dim;
        let d2 = 2 * dim;
        let n = read.block;
        let c = &read.correction;
        let route = draft.dense.as_ref().ok_or("dfly2: no dense route")?;
        let table = self.embed_table.ok_or("dfly2: no embedding table")?;
        let latent = self.head_width as usize;
        let lora = rows_lora(self);
        let heads = self.heads_per_rank as usize;
        let n_heads = heads * crate::plan::world();
        self.cuda.launch(
            read.kernels.cat_norm,
            (n as u32, 2, 1),
            (256, 1, 1),
            &[
                read.cat,
                d2 as u64,
                dim as u64,
                u64::from(self.eps.to_bits()),
                if first { 3 } else { 2 },
                b.lm_normed,
                dim as u64,
                0,
                c.hidden_norm,
                table,
                0,
                read.chain,
                c.embed_norm,
            ],
        )?;
        let (bf16, f32) = (RowForm::Bf16, RowForm::F32);
        // The SwiGLU: gate and up as one two-group projection.
        let inter = c.inter;
        self.dfly2_dense(
            route,
            (bf16, f32),
            c.gate_up,
            (read.cat, d2),
            (read.mlp, inter),
            (inter, d2),
            n,
            DenseGroups {
                count: 2,
                a: 0,
                out: (n * inter) as u64,
                weight: (inter * d2 * 2) as u64,
                scales: 0,
            },
        )?;
        rows.swiglu(
            self.cuda,
            read.mlp,
            read.mlp + (n * inter * 4) as u64,
            read.mlp_act,
            0.0,
            n * inter,
        )?;
        self.dfly2_dense(
            route,
            (f32, bf16),
            c.down,
            (read.mlp_act, inter),
            (read.mlp_out, dim),
            (dim, inter),
            n,
            DenseGroups::ONE,
        )?;
        // The attention's query, keys and gate.
        self.dfly2_dense(
            route,
            (bf16, bf16),
            c.q_in,
            (read.cat, d2),
            (read.q_lora, lora),
            (lora, d2),
            n,
            DenseGroups::ONE,
        )?;
        self.row_norm(
            span(read.q_lora, n * lora * 2),
            span(c.q_norm, lora * 2),
            span(read.q_normed, n * lora * 2),
            n as u32,
            lora as u32,
            0,
            d as u64,
        )?;
        let q_cols = heads * latent;
        self.dfly2_dense(
            route,
            (bf16, bf16),
            c.wq_b,
            (read.q_normed, lora),
            (b.q, q_cols),
            (q_cols, lora),
            n,
            DenseGroups::ONE,
        )?;
        self.dfly2_dense(
            route,
            (bf16, bf16),
            c.kv_in,
            (read.cat, d2),
            (read.kv_lat, latent),
            (latent, d2),
            n,
            DenseGroups::ONE,
        )?;
        self.dfly2_dense(
            route,
            (bf16, f32),
            c.block_gate,
            (read.cat, d2),
            (read.gate_lin, n_heads),
            (n_heads, d2),
            n,
            DenseGroups::ONE,
        )?;
        let layer = read.layers[2];
        let (cos, sin) = self.rows_rope_tables(layer)?;
        let (_, rope) = self.opt_rope.ok_or("dfly2: the opt rope is not loaded")?;
        let pair_bytes = (self.rope_pairs as usize * 4 * d) as u64;
        self.cuda.launch(
            rope,
            (self.heads_per_rank, n as u32, 1),
            (32, 1, 1),
            &[
                b.q,
                cos + pair_bytes,
                sin + pair_bytes,
                u64::from(self.head_width),
                u64::from(self.rope_head_dim),
                u64::from(self.heads_per_rank),
                u64::from(self.rope_pairs),
                0,
            ],
        )?;
        self.dfly2_keys(
            rows,
            read,
            (read.kv_lat, c.kv_norm),
            read.corr_keys,
            (cos, sin),
            (d, n),
        )?;
        let [ring_codes, ring_scales, store_codes, store_scales] = self.dfly2_cache(lane, layer)?;
        let rank = exchange.1;
        self.cuda.launch(
            read.kernels.attn,
            (self.heads_per_rank, n as u32, 1),
            (256, 1, 1),
            &[
                b.q,
                store_codes,
                store_scales,
                ring_codes,
                ring_scales,
                Self::dfly2_selected(read, slot, 2, row),
                c.sink,
                read.corr_keys,
                b.attn_body,
                ctx_pos as u64,
                1,
                self.compress_ratio[layer] as u64,
                self.index_topk as u64,
                self.kv_ring.rows() as u64,
                n as u64,
                c.rel_bias,
                c.block_sink,
                read.gate_lin + (rank * heads * 4) as u64,
                n_heads as u64,
                c.gate_bias,
            ],
        )?;
        self.cuda.launch(
            rows.kernels.inv_rope,
            (self.heads_per_rank, n as u32, 1),
            (32, 1, 1),
            &[
                b.attn_body,
                cos,
                sin,
                u64::from(self.head_width),
                u64::from(self.rope_head_dim),
                d as u64,
                0,
                // no o quantiser: DFly2's producer arithmetic is its own, unchecked (D254: DeepSeek's five released BF16/fp8 boundaries)
                0,
            ],
        )?;
        self.draft_output(rows, draft, &c.out, n)?;
        // delta = mlp + attention (this rank's parts), summed over the ranks, then dh + delta.
        let count = n * dim;
        let add = |a: u64, x: u64, out: u64| {
            self.cuda.launch(
                read.kernels.add,
                (count.div_ceil(256).min(1024) as u32, 1, 1),
                (256, 1, 1),
                &[a, x, out, count as u64],
            )
        };
        add(read.mlp_out, b.attn_out, read.delta)?;
        self.draft_reduce("all_reduce", read.delta, read.delta_sum, n)?;
        add(b.lm_normed, read.delta_sum, read.corrected)?;
        // The head over the draft rows (slots 1..), and their picks.
        let drafts = n - 1;
        self.draft_head_logits(rows, draft, tail, read.corrected + (dim * 2) as u64, drafts)?;
        self.dfly2_pick(rows, draft, read, draft.logits, drafts, exchange)
    }

    /// One DFly2 block for `block`'s lane from its anchor at `block.d`: the block's streams, the
    /// fusion, the three layers, the uncorrected head's drafts, then correction passes until the
    /// first `k` drafts are the chain's. With `verify` rows the verify's first rows are embedded
    /// after (see [DeviceLayer::draft_block]).
    ///
    /// Draft i is the chain's (the one a slot-by-slot correction would pick) once the drafts
    /// before it were a pass's inputs, and so is its probability. With `more`, the passes also
    /// stop once those exact drafts are more than the depth rule would verify: the rule's depth
    /// over a prefix it would not verify all of is its depth over the whole chain, so the block
    /// returns that exact prefix and the verify takes the same depth it would have over all k.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dfly2_block_lane(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        tail: &crate::tp4_tail::TailStage,
        block: &DraftBlock,
        (embed, exchange): (u64, (usize, usize)),
        k: usize,
        verify: usize,
        more: super::draft::KeepDrafting<'_>,
    ) -> Result<Drafts, String> {
        let started = std::time::Instant::now();
        let read = draft.dfly2.as_deref().ok_or("dfly2: no read")?;
        let b = rows.b;
        let dim = self.dim;
        let n = read.block;
        let drafts = n - 1;
        let d = block.d;
        if k == 0 || k > drafts || d + n > self.max_positions || verify > n {
            return Err(format!(
                "dfly2: a block at {d} with {k} drafts and {verify} verify rows is outside the run \
                 or the block's {drafts} drafts"
            ));
        }
        if more.is_some() && verify > 0 {
            return Err(format!(
                "dfly2: a block that may stop early queues no verify rows, not {verify}"
            ));
        }
        let slot = self.dfly2_slot(read, block.lane)?;
        let row = read.holds(slot, d).ok_or_else(|| {
            format!(
                "dfly2: lane {} keeps no row before position {d}; its step must be a plain one",
                block.lane
            )
        })?;
        let ctx_pos = d - 1;
        let (world, rank) = exchange;
        let (inv_t, seed) = block.sampler.draft_noise();
        let params: Vec<u8> = [
            inv_t as u32,
            seed as u32,
            (seed >> 32) as u32,
            (d + 1) as u32,
        ]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
        read.params.write_at(0, &params)?;
        for word in [0u64, 1] {
            self.cuda.launch(
                rows.kernels.store,
                (1, 1, 1),
                (32, 1, 1),
                &[read.chain + 4 * word, u64::from(block.anchor)],
            )?;
        }
        // [anchor, mask x drafts] over the hc copies, identity pre mix; then the fusion into the
        // first row.
        self.embed_rows_on_device(rows, embed, read.chain, 1, n, draft.noise, exchange, false)?;
        let route = draft.dense.as_ref().ok_or("dfly2: no dense route")?;
        let table = self.embed_table.ok_or("dfly2: no embedding table")?;
        let hidden = read.lane_hidden + ((slot * SEED_ROWS + row) * dim * 2) as u64;
        self.cuda.launch(
            read.kernels.cat_norm,
            (1, 2, 1),
            (256, 1, 1),
            &[
                read.fuse_cat,
                (2 * dim) as u64,
                dim as u64,
                u64::from(self.eps.to_bits()),
                3,
                table,
                0,
                read.chain,
                read.fusion.enorm,
                hidden,
                dim as u64,
                0,
                read.fusion.hnorm,
            ],
        )?;
        let share = 2 * dim / world;
        self.dfly2_dense(
            route,
            (RowForm::Bf16, RowForm::Bf16),
            read.fusion.eh,
            (read.fuse_cat + (rank * share * 2) as u64, 2 * dim),
            (read.f_part, dim),
            (dim, share),
            1,
            DenseGroups::ONE,
        )?;
        self.draft_reduce("all_reduce", read.f_part, read.f_sum, 1)?;
        self.cuda.launch(
            read.kernels.fuse,
            (dim.div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            &[
                b.stream,
                self.hc_mult as u64,
                dim as u64,
                read.fusion.gate,
                read.f_sum,
            ],
        )?;
        read.current.set((ctx_pos, slot, row));
        self.draft_stages(
            rows,
            draft,
            &[Seg {
                lane: block.lane,
                p0: d,
                n,
                row0: 0,
            }],
        )?;
        // dh (the final-normed hiddens, in lm_normed) and the uncorrected head's drafts.
        self.draft_logits(rows, draft, tail, (1, n, 0))?;
        let vocab = crate::plan::vocab_per_rank();
        self.dfly2_pick(
            rows,
            draft,
            read,
            draft.logits + (vocab * 4) as u64,
            drafts,
            exchange,
        )?;
        let mut words = [0u32; CHAIN_WORDS];
        let mut passes = 0u64;
        let mut first_read = None;
        // How many leading drafts the block hands out: k, or the exact prefix the rule stopped at.
        let mut handed = k;
        for pass in 0..drafts {
            self.dfly2_copy(
                read,
                read.chain + 8,
                read.chain + (CHAIN_USED * 4) as u64,
                drafts,
            )?;
            self.dfly2_correct(
                rows,
                draft,
                read,
                tail,
                (block.lane, d, ctx_pos, slot, row),
                pass == 0,
                exchange,
            )?;
            passes += 1;
            let mut bytes = [0u8; CHAIN_WORDS * 4];
            self.cuda.copy_dtoh(&mut bytes, &Deviceptr(read.chain))?;
            for (word, &chunk) in words.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *word = u32::from_le_bytes(chunk);
            }
            first_read.get_or_insert_with(std::time::Instant::now);
            // Draft i is exact once the drafts before it were the pass's inputs.
            let exact = 1
                + (0..drafts - 1)
                    .take_while(|&i| words[CHAIN_USED + i] == words[2 + i])
                    .count();
            if exact >= k {
                break;
            }
            if let Some(keep) = more {
                let probs: Vec<f32> = words[CHAIN_PROBS..CHAIN_PROBS + exact]
                    .iter()
                    .map(|&bits| f32::from_bits(bits))
                    .collect();
                if !keep(&probs) {
                    handed = exact;
                    break;
                }
            }
        }
        let ended = std::time::Instant::now();
        let first = first_read.unwrap_or(ended);
        let mut tally = read.passes.get();
        tally.blocks += 1;
        tally.passes += passes;
        tally.drafts += handed as u64;
        tally.stopped += u64::from(handed < k);
        tally.first_ms += (first - started).as_secs_f64() * 1e3;
        tally.later_ms += (ended - first).as_secs_f64() * 1e3;
        read.passes.set(tally);
        if tally.blocks % 256 == 0 && rank == 0 {
            let blocks = tally.blocks as f64;
            eprintln!(
                "dfly2: {} blocks, {:.2} correction passes and {:.2} drafts a block ({:.1}% ended \
                 by the depth rule), {:.2} ms to the first pass's read, {:.2} ms a later pass",
                tally.blocks,
                tally.passes as f64 / blocks,
                tally.drafts as f64 / blocks,
                100.0 * tally.stopped as f64 / blocks,
                tally.first_ms / blocks,
                tally.later_ms / (tally.passes - tally.blocks).max(1) as f64,
            );
        }
        if verify > 0 {
            self.embed_rows_on_device(
                rows,
                embed,
                read.verify_ids(),
                verify,
                verify,
                0,
                exchange,
                false,
            )?;
        }
        Ok((
            words[2..2 + handed].to_vec(),
            words[CHAIN_PROBS..CHAIN_PROBS + handed]
                .iter()
                .map(|&bits| f32::from_bits(bits))
                .collect(),
        ))
    }

    /// [Self::dfly2_block_lane] for the selected sequence (draft_block's single block).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dfly2_block(
        &self,
        rows: &RowsState,
        draft: &DSparkState,
        tail: &crate::tp4_tail::TailStage,
        (d, anchor): (usize, u32),
        device_row: (u64, (usize, usize)),
        k: usize,
        verify: usize,
        sampler: &super::sample::Sampler,
        more: super::draft::KeepDrafting<'_>,
    ) -> Result<Drafts, String> {
        self.dfly2_block_lane(
            rows,
            draft,
            tail,
            &DraftBlock {
                lane: NO_LANE,
                d,
                anchor,
                sampler: *sampler,
            },
            device_row,
            k,
            verify,
            more,
        )
    }
}
