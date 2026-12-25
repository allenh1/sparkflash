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

//! The relative attention's fast walks (`kernels/relative_attention_sm121.cu`), the walks the
//! stated stacks take by default ([RelativeWalk::Fast]).
//!
//! A prompt pass's rows run on the tensor cores: `relative_attn_prepare` computes each row's
//! query side as the exact walk does (the clips, tau), every visible key's clip gain and value
//! scale come from a full layer's [KeyTables] or from `relative_attn_key_scales` over a sliding
//! layer's range, and `relative_attn_mma` (the shared prefill attention body, with the clips,
//! the relative bias, the sink and the gate as its policy) attends. A decode or verify row splits
//! its keys into runs of [PART_KEYS] from its own first slot (`relative_attn_scored_part`, or
//! `relative_attn_scores` then `relative_attn_part`), merged in run order
//! (`relative_attn_merge`); a sliding layer's row is one `relative_attn_window` launch. Every
//! number of a row's split-key walk is the row's own, so a verify row is the bits its own decode
//! step gives it, whichever rows share the pass and however wide a pass is.
//!
//! Neither is the exact walk's bits: the MMA's scores and value sum are tensor-core products (q
//! and the softmax weights carried as a BF16 head and the BF16 of its remainder), and the
//! split-key walk adds a row's terms in run order. They are the walks the base serves by
//! default (Inkling's fast attention walks by default, D119: the exact walk was unusable at long context, the fast walks
//! within one BF16 step of it a layer); [RelativeWalk::Check] prints each layer's distance on a
//! real prompt. The geometry constants below are the kernels', which assert them.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};
use sparkflash_kernels::images::Image;
use sparkflash_model::backend::BackendError;

use crate::calls::RelativeGeometry;
use crate::plan::Precision;
use crate::roles::{Bound, KernelTable, Launcher, RelativeCache, RelativeLayer, RelativeRows};

const ROLE: &str = "relative attention";

/// The switch between the walks: `fast` (the default), `exact` or `check`.
pub const WALK_ENV: &str = "SPARKFLASH_RELATIVE_ATTENTION";

/// How relative attention is walked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelativeWalk {
    /// A prompt pass's rows on the tensor cores, a decode or verify row's keys split into runs.
    Fast,
    /// The exact serial body (`relative_attn_prefill`) everywhere.
    Exact,
    /// The exact walk's output, with the fast walks run beside it on every pass and each
    /// layer's largest difference printed.
    Check,
}

impl RelativeWalk {
    /// The walk [WALK_ENV] names for `geometry`.
    ///
    /// # Errors
    /// As [Self::choose].
    pub fn from_env(geometry: &RelativeGeometry) -> Result<Self, String> {
        Self::choose(std::env::var(WALK_ENV).ok().as_deref(), geometry)
    }

    /// [Self::from_env] given the variable's value. Unset or empty is `fast`, standing down to
    /// `exact` with one printed line on a shape the fast walks are not built for.
    ///
    /// # Errors
    /// An unknown value, or `fast` or `check` named on a shape the fast walks are not built for.
    pub fn choose(value: Option<&str>, geometry: &RelativeGeometry) -> Result<Self, String> {
        let named = match value {
            None | Some("") => None,
            Some("fast") => Some(Self::Fast),
            Some("exact") => Some(Self::Exact),
            Some("check") => Some(Self::Check),
            Some(other) => {
                return Err(format!(
                    "{WALK_ENV}={other} is not a relative attention walk: use fast (the default: \
                     prompt rows on the tensor cores, a decode row's keys split into runs), exact \
                     (the serial body) or check (exact, with each layer's difference from fast \
                     printed)"
                ));
            }
        };
        // The two-plane walk is the wider of the prompt walks: a shape it fits, both fit.
        match named {
            Some(Self::Exact) => Ok(Self::Exact),
            Some(walk) => match fits(geometry, PromptPlanes::Split) {
                Ok(_) => Ok(walk),
                Err(why) => Err(format!(
                    "{WALK_ENV}={}: {why}; set {WALK_ENV}=exact for the serial body",
                    walk.name()
                )),
            },
            None => match fits(geometry, PromptPlanes::Split) {
                Ok(_) => Ok(Self::Fast),
                Err(why) => {
                    eprintln!(
                        "relative attention takes the exact walk: {why} ({WALK_ENV}=exact selects \
                         it without this line)"
                    );
                    Ok(Self::Exact)
                }
            },
        }
    }

    /// The walk's name, as [WALK_ENV] spells it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Exact => "exact",
            Self::Check => "check",
        }
    }

    /// Whether the fast walks run, alone or beside the exact one.
    #[must_use]
    pub const fn fast(self) -> bool {
        matches!(self, Self::Fast | Self::Check)
    }
}

/// The tensor-core walk's query positions a block (`SHARED_ATTN_Q`), keys a tile
/// (`SHARED_ATTN_KEYS`), the head width it is built for, the relative state it takes
/// (`RELATIVE_MMA_D_REL`), the f32 a row of a warp's bias tile (`RELATIVE_MMA_REL_STRIDE`; the
/// tile holds half the block's rows at a time), the query heads a kv head its launch bounds
/// are built for (`RELATIVE_MMA_GROUPS`) and the opt-in ceiling on one block's dynamic shared
/// memory on sm_121. At [MMA_GROUPS] heads on one plane a block takes under half an SM's shared
/// memory and registers, so two run an SM: one left the SM idle while its key tile landed.
const MMA_Q: usize = 16;
const MMA_KEYS: usize = 32;
const MMA_HEAD_DIM: usize = 128;
const MMA_D_REL: usize = 16;
const MMA_REL_STRIDE: usize = 36;
const MMA_GROUPS: usize = 6;
const MMA_SHARED_LIMIT: usize = 101_376;
/// The key-scale and score launches' threads (32 * `RELATIVE_SCORE_WARPS`), the keys one block
/// covers, and the most blocks a row's score launch takes along its keys (it strides its warps
/// over the pass past that; the grid never moves a bit).
const SCORE_BLOCK: u32 = 128;
const SCORE_KEYS: usize = 16;
const SCORE_GRID: u32 = 96;
/// The split-key walk's keys a run and threads a block (`RELATIVE_PART_KEYS`,
/// `RELATIVE_PART_THREADS`).
pub const PART_KEYS: usize = 256;
const PART_THREADS: u32 = 128;
/// The scored partial's threads (32 * `RELATIVE_SCORED_WARPS`), its widest group
/// (`RELATIVE_SCORED_GROUPS`) and the runs a row needs before it takes the partials in one
/// launch (below that the scores spread over [SCORE_GRID] blocks are faster; the bits are the
/// same either way).
const SCORED_THREADS: u32 = 256;
const SCORED_GROUPS: usize = 6;
const SCORED_RUNS: usize = 128;
/// A sliding layer's one-launch walk: its cluster's blocks (`RELATIVE_WINDOW_RUNS`, so the
/// widest window it holds), threads (32 * `RELATIVE_WINDOW_WARPS`), widest group, head width and
/// dynamic shared bytes (`sizeof(RelativeWindowShared<6>)`).
const WINDOW_RUNS: usize = 4;
const WINDOW_THREADS: u32 = 512;
const WINDOW_GROUPS: usize = 6;
const WINDOW_HEAD_DIM: usize = 128;
const WINDOW_SHARED: u32 = 75_920;
/// The scores one split-key pass holds across a row's heads: a pass is at most this over the
/// heads in whole runs.
const SCORE_BUDGET: usize = 1 << 21;

/// How many BF16 planes the tensor-core prompt walk carries q and the softmax weights on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PromptPlanes {
    /// A BF16 head and the BF16 of its remainder, two MMAs a fragment (`relative_attn_mma`).
    #[default]
    Split,
    /// The BF16 head alone, the producer's bfloat16 attention compute (`relative_attn_mma_bf16`,
    /// one BF16 copy of the prompt inputs, D155): a declared bit change against [Self::Split].
    Bf16,
}

impl PromptPlanes {
    const fn count(self) -> usize {
        match self {
            Self::Split => 2,
            Self::Bf16 => 1,
        }
    }

    const fn symbol(self) -> &'static str {
        match self {
            Self::Split => "relative_attn_mma",
            Self::Bf16 => "relative_attn_mma_bf16",
        }
    }
}

/// `relative_attn_mma`'s dynamic shared memory for `groups` query heads a kv head: q's BF16
/// planes for the group's rows, a key and a value tile, the tile's key gains and value scales,
/// and a bias tile of half the rows a warp.
const fn mma_shared(groups: usize, planes: PromptPlanes) -> usize {
    (planes.count() * groups * MMA_Q + 2 * MMA_KEYS) * MMA_HEAD_DIM * 2
        + 2 * MMA_KEYS * 4
        + groups * (MMA_Q / 2) * MMA_REL_STRIDE * 4
}

/// The tensor-core walk's dynamic shared memory for `geometry`, or why the fast walks are not
/// built for it (the split-key walk's bounds are inside these).
///
/// # Errors
/// A head that is not [MMA_HEAD_DIM] wide, a relative state wider than [MMA_D_REL], or groups
/// past [MMA_GROUPS] or the shared-memory ceiling.
pub fn fits(geometry: &RelativeGeometry, planes: PromptPlanes) -> Result<u32, String> {
    let groups = geometry.heads / geometry.kv_heads.max(1);
    if geometry.head_dim != MMA_HEAD_DIM {
        return Err(format!(
            "the tensor-core walk is built for heads {MMA_HEAD_DIM} wide, and these are {}",
            geometry.head_dim
        ));
    }
    if geometry.d_rel > MMA_D_REL {
        return Err(format!(
            "the tensor-core walk takes a relative state of at most {MMA_D_REL}, and this one is \
             {}",
            geometry.d_rel
        ));
    }
    let shared = mma_shared(groups, planes);
    if groups == 0 || groups > MMA_GROUPS || shared > MMA_SHARED_LIMIT {
        return Err(format!(
            "the fast walks serve 1..={MMA_GROUPS} query heads a kv head within \
             {MMA_SHARED_LIMIT} bytes of shared memory, and this rank holds {groups} ({shared} \
             bytes)"
        ));
    }
    u32::try_from(shared).map_err(|_| format!("{shared} bytes of shared memory"))
}

/// A full layer's per-key tables: every stored key's clip gain and its value row's RMS scale,
/// `[kv_heads][stride]` f32 at the key's absolute slot. Both depend on the key and value rows
/// alone, so they are written once, when the rows are stored ([FastWalk::store_tables]), by the
/// launch the walks would otherwise run over every visible key each pass.
#[derive(Debug, Clone, Copy)]
pub struct KeyTables {
    /// The keys' clip gains.
    pub gains: Deviceptr,
    /// The values' RMS scales.
    pub scales: Deviceptr,
    /// The slots a head's table holds.
    pub stride: usize,
}

/// A prompt pass's tensor-core buffers: each row's query (`[rows][heads][head_dim]` f32) and
/// relative state (`[rows][heads][16]` f32) as the exact walk computes them, and a sliding
/// layer's visible keys' gains and value scales (`[kv_heads][stride]` f32, its window and a
/// pass's rows; a full layer reads its [KeyTables]).
#[derive(Debug, Clone, Copy)]
pub struct ChunkScratch {
    /// The prepared queries.
    pub q: Deviceptr,
    /// The prepared relative states.
    pub rel: Deviceptr,
    /// A sliding layer's key gains.
    pub gains: Deviceptr,
    /// A sliding layer's value scales.
    pub scales: Deviceptr,
    /// The slots a head's gains and scales hold.
    pub stride: usize,
}

impl ChunkScratch {
    /// The buffers for passes of up to `rows` rows over `geometry` and a `window` (0: none).
    ///
    /// # Errors
    /// An allocation failure.
    pub fn carve(
        rows: usize,
        geometry: &RelativeGeometry,
        window: usize,
        alloc: &mut impl FnMut(usize) -> Result<u64, String>,
    ) -> Result<Self, String> {
        let rows = rows.max(1);
        let stride = (window + rows).max(1);
        let mut f32s = |count: usize| alloc(count.max(1) * 4).map(Deviceptr);
        Ok(Self {
            q: f32s(rows * geometry.heads * geometry.head_dim)?,
            rel: f32s(rows * geometry.heads * MMA_D_REL)?,
            gains: f32s(geometry.kv_heads * stride)?,
            scales: f32s(geometry.kv_heads * stride)?,
            stride,
        })
    }
}

/// A decode or verify pass's split-key buffers: one span, cut per launch group into the rows'
/// run partials (`[rows][heads][runs][2 + head_dim]` f32), their scores where the partials take
/// them from a score launch, and a sliding layer's key scales where the window launch does not
/// hold its range. A pass whose rows need more than [Self::BYTES] walks them a group at a time.
#[derive(Debug, Clone, Copy)]
pub struct RowScratch {
    /// The span.
    pub base: Deviceptr,
    /// Its bytes.
    pub bytes: usize,
}

impl RowScratch {
    /// The span's bytes: five rows of a million keys a launch at Inkling's widths.
    pub const BYTES: usize = 128 << 20;

    /// The span.
    ///
    /// # Errors
    /// An allocation failure.
    pub fn carve(alloc: &mut impl FnMut(usize) -> Result<u64, String>) -> Result<Self, String> {
        Ok(Self {
            base: Deviceptr(alloc(Self::BYTES)?),
            bytes: Self::BYTES,
        })
    }
}

/// The fast walks' kernels over one rank's geometry.
#[derive(Debug, Clone, Copy)]
pub struct FastWalk {
    geometry: RelativeGeometry,
    /// prepare, key scales, scores, part, scored part, merge.
    kernels: [Bound; 6],
    mma: Bound,
    window: Bound,
}

fn bits(value: f32) -> u64 {
    u64::from(value.to_bits())
}

fn blocks(count: usize, per: usize) -> u32 {
    u32::try_from(count.div_ceil(per).max(1)).unwrap_or(u32::MAX)
}

fn grid(count: usize) -> u32 {
    u32::try_from(count.max(1)).unwrap_or(u32::MAX)
}

/// Advances a device pointer by `bytes`.
const fn at(pointer: Deviceptr, bytes: usize) -> Deviceptr {
    Deviceptr(pointer.0 + bytes as u64)
}

impl FastWalk {
    /// The bodies without a shared-memory reservation.
    pub const TABLE: KernelTable<6> = KernelTable {
        image: Image::RelativeStack,
        symbols: [
            ("relative_attn_prepare", Precision::Bf16),
            ("relative_attn_key_scales", Precision::Bf16),
            ("relative_attn_scores", Precision::Bf16),
            ("relative_attn_part", Precision::Bf16),
            ("relative_attn_scored_part", Precision::Bf16),
            ("relative_attn_merge", Precision::Bf16),
        ],
    };
    /// The window body, loaded with dynamic shared memory beside the prompt walk's
    /// ([PromptPlanes] names that one).
    pub const WINDOW: (&'static str, Precision) = ("relative_attn_window", Precision::Bf16);

    /// Opens the walks over `geometry`, the prompt walk on `planes`.
    ///
    /// # Errors
    /// A shape [fits] refuses, or as [KernelTable::load] and [Bound::shared].
    pub fn open(
        cuda: &Cuda,
        geometry: RelativeGeometry,
        planes: PromptPlanes,
    ) -> Result<Self, String> {
        let shared = fits(&geometry, planes)?;
        let kernels = Self::TABLE.load(cuda)?;
        let cubin = Image::RelativeStack.bytes();
        let (mma, mma_precision) = (planes.symbol(), Precision::Bf16);
        let (window, window_precision) = Self::WINDOW;
        Ok(Self {
            geometry,
            kernels,
            mma: Bound::shared(
                cuda,
                Image::RelativeStack,
                cubin,
                mma,
                mma_precision,
                shared,
            )?,
            window: Bound::shared(
                cuda,
                Image::RelativeStack,
                cubin,
                window,
                window_precision,
                WINDOW_SHARED,
            )?,
        })
    }

    fn groups(&self) -> usize {
        self.geometry.heads / self.geometry.kv_heads.max(1)
    }

    /// The `rows` keys just stored at `first_position` on into a full layer's [KeyTables].
    ///
    /// # Errors
    /// Keys past the tables, or the driver's refusal.
    pub fn store_tables<C: Launcher>(
        &self,
        cx: &C,
        tables: KeyTables,
        cache: RelativeCache,
        (rows, first_position): (usize, usize),
    ) -> Result<(), BackendError> {
        let g = self.geometry;
        if first_position + rows > tables.stride {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "keys {first_position}..{} fall past the {} slots a full layer's tables hold",
                    first_position + rows,
                    tables.stride
                ),
            ));
        }
        let offset = first_position * 4;
        cx.launch(
            self.kernels[1],
            (
                (blocks(rows, SCORE_KEYS), grid(g.kv_heads), 1),
                (SCORE_BLOCK, 1, 1),
            ),
            &[
                cache.keys.0,
                cache.values.0,
                0,
                at(tables.gains, offset).0,
                at(tables.scales, offset).0,
                g.kv_heads as u64,
                g.head_dim as u64,
                // A full layer's cache is addressed absolutely.
                0,
                bits(g.qk_clip),
                u64::from(g.value_norm),
                bits(g.eps),
                first_position as u64,
                rows as u64,
                tables.stride as u64,
            ],
        )
    }

    /// A prompt pass's attention on the tensor cores: row `r` at `first_position + r`, reading
    /// back `window` positions (0: every one), at `tau` or each row's `taus`, into `out`
    /// (`[rows][heads][head_dim]` BF16). A full layer passes its [KeyTables].
    ///
    /// # Errors
    /// A pass wider than the scratch, or the driver's refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn chunk<C: Launcher>(
        &self,
        cx: &C,
        (layer, cache, tables): (RelativeLayer, RelativeCache, Option<KeyTables>),
        pass: RelativeRows,
        scratch: ChunkScratch,
        out: Deviceptr,
        (rows, first_position, window): (usize, usize, usize),
        (tau, taus): (f32, Option<Deviceptr>),
    ) -> Result<(), BackendError> {
        let g = self.geometry;
        let taus = taus.map_or(0, |taus| taus.0);
        cx.launch(
            self.kernels[0],
            ((grid(g.heads), grid(rows), 1), (32, 1, 1)),
            &[
                pass.q.0,
                pass.rel.0,
                layer.q_scale.0,
                layer.rel_scale.0,
                scratch.q.0,
                scratch.rel.0,
                g.heads as u64,
                g.head_dim as u64,
                rows as u64,
                g.d_rel as u64,
                bits(g.qk_clip),
                bits(g.rel_clip),
                bits(tau),
                taus,
            ],
        )?;
        let last = first_position + rows - 1;
        let (gains, scales, scale_first, scale_stride) = if let Some(tables) = tables {
            (tables.gains, tables.scales, 0, tables.stride)
        } else {
            let scale_first = if window > 0 {
                (first_position + 1).saturating_sub(window)
            } else {
                0
            };
            let span = last + 1 - scale_first;
            if span > scratch.stride {
                return Err(BackendError::new(
                    ROLE,
                    format!(
                        "a pass at {first_position}..={last} sees {span} keys, past the {} the \
                         tensor-core walk's key scales hold",
                        scratch.stride
                    ),
                ));
            }
            cx.launch(
                self.kernels[1],
                (
                    (blocks(span, SCORE_KEYS), grid(g.kv_heads), 1),
                    (SCORE_BLOCK, 1, 1),
                ),
                &[
                    cache.keys.0,
                    cache.values.0,
                    0,
                    scratch.gains.0,
                    scratch.scales.0,
                    g.kv_heads as u64,
                    g.head_dim as u64,
                    cache.cache_rows as u64,
                    bits(g.qk_clip),
                    u64::from(g.value_norm),
                    bits(g.eps),
                    scale_first as u64,
                    span as u64,
                    scratch.stride as u64,
                ],
            )?;
            (scratch.gains, scratch.scales, scale_first, scratch.stride)
        };
        cx.launch(
            self.mma,
            (
                (blocks(rows, MMA_Q), grid(g.kv_heads), 1),
                (grid(self.groups() * 32), 1, 1),
            ),
            &[
                scratch.q.0,
                cache.keys.0,
                cache.values.0,
                scratch.rel.0,
                layer.bank.0,
                pass.sink.0,
                gains.0,
                scales.0,
                pass.gate.0,
                out.0,
                g.heads as u64,
                g.kv_heads as u64,
                rows as u64,
                first_position as u64,
                window as u64,
                cache.cache_rows as u64,
                layer.rel_extent as u64,
                g.d_rel as u64,
                scale_first as u64,
                scale_stride as u64,
            ],
        )
    }

    /// A decode or verify pass's attention, each row's keys split into runs: the arguments are
    /// [Self::chunk]'s, `scratch` the pass's span. A sliding layer whose window one cluster holds
    /// is one launch; any other walks its rows a group at a time, as many as the span holds,
    /// each group in passes of whole runs.
    ///
    /// # Errors
    /// A row wider than the span holds, or the driver's refusal.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn rows<C: Launcher>(
        &self,
        cx: &C,
        (layer, cache, tables): (RelativeLayer, RelativeCache, Option<KeyTables>),
        pass: RelativeRows,
        scratch: RowScratch,
        out: Deviceptr,
        (rows, first_position, window): (usize, usize, usize),
        (tau, taus): (f32, Option<Deviceptr>),
    ) -> Result<(), BackendError> {
        let g = self.geometry;
        let groups = self.groups();
        let (heads, kv_heads, head_dim, d_rel) = (g.heads, g.kv_heads, g.head_dim, g.d_rel);
        let (qk_clip, rel_clip, eps, norm) = (
            bits(g.qk_clip),
            bits(g.rel_clip),
            bits(g.eps),
            u64::from(g.value_norm),
        );
        let windowed = tables.is_none()
            && window > 0
            && window <= WINDOW_RUNS * PART_KEYS
            && groups <= WINDOW_GROUPS
            && head_dim == WINDOW_HEAD_DIM;
        if windowed {
            return cx.launch(
                self.window,
                (
                    (grid(kv_heads), grid(rows), WINDOW_RUNS as u32),
                    (WINDOW_THREADS, 1, 1),
                ),
                &[
                    pass.q.0,
                    cache.keys.0,
                    cache.values.0,
                    pass.rel.0,
                    layer.bank.0,
                    layer.q_scale.0,
                    0,
                    layer.rel_scale.0,
                    pass.gate.0,
                    pass.sink.0,
                    out.0,
                    heads as u64,
                    kv_heads as u64,
                    head_dim as u64,
                    groups as u64,
                    rows as u64,
                    first_position as u64,
                    window as u64,
                    cache.cache_rows as u64,
                    layer.rel_extent as u64,
                    d_rel as u64,
                    qk_clip,
                    rel_clip,
                    bits(tau),
                    taus.map_or(0, |taus| taus.0),
                    norm,
                    eps,
                ],
            );
        }
        let first_slot = |position: usize| {
            if window > 0 {
                (position + 1).saturating_sub(window)
            } else {
                0
            }
        };
        let last = first_position + rows - 1;
        // The last row sees the most keys: every row's runs fit its stride.
        let widest = last - first_slot(last) + 1;
        let runs = widest.div_ceil(PART_KEYS);
        let full_pass = (SCORE_BUDGET / heads.max(1) / PART_KEYS * PART_KEYS).max(PART_KEYS);
        // A long row's partials come from one scored launch a pass, a short one's from a score
        // launch and a part launch; the bits are the same, the pass width moves none either
        // (its runs are the row's own, from its first slot).
        let scored = groups <= SCORED_GROUPS && runs >= SCORED_RUNS;
        let pass_slots = if scored {
            full_pass
        } else {
            full_pass.min(widest.next_multiple_of(PART_KEYS))
        };
        let passes = widest.div_ceil(pass_slots);
        let float = 4usize;
        let part_row = heads * runs * (2 + head_dim) * float;
        let score_row = if scored {
            0
        } else {
            heads * pass_slots * float
        };
        // A layer with no tables computes each pass's key scales: its pass and a group's rows.
        let scale_fixed = if tables.is_none() {
            2 * kv_heads * pass_slots * float
        } else {
            0
        };
        let scale_row = if tables.is_none() {
            2 * kv_heads * float
        } else {
            0
        };
        let per_row = part_row + score_row + scale_row;
        let group = scratch.bytes.saturating_sub(scale_fixed + 1024) / per_row.max(1);
        if group == 0 {
            return Err(BackendError::new(
                ROLE,
                format!(
                    "a row at position {last} needs {} bytes of split-key scratch, and the pass \
                     holds {}",
                    per_row + scale_fixed,
                    scratch.bytes
                ),
            ));
        }
        let group = group.min(rows);
        let taus_at = |row: usize| taus.map_or(0, |taus| at(taus, row * float).0);
        let mut row0 = 0;
        while row0 < rows {
            let n = group.min(rows - row0);
            let position = first_position + row0;
            let q = at(pass.q, row0 * heads * head_dim * float);
            let gate = at(pass.gate, row0 * heads * head_dim * float);
            let rel = at(pass.rel, row0 * heads * d_rel * float);
            let sink = at(pass.sink, row0 * heads * float);
            let into = at(out, row0 * heads * head_dim * 2);
            let parts = scratch.base;
            let scores = at(parts, (n * part_row).next_multiple_of(256));
            let key_gains = at(scores, (n * score_row).next_multiple_of(256));
            let scale_stride_local = pass_slots + n;
            let value_scales = at(key_gains, kv_heads * scale_stride_local * float);
            let group_last = position + n - 1;
            for index in 0..passes {
                let pass_first = index * pass_slots;
                let span = (widest - pass_first).min(pass_slots);
                let (gains, scales, scale_first, scale_stride) = if let Some(tables) = tables {
                    (tables.gains, tables.scales, 0, tables.stride)
                } else {
                    let scale_first = first_slot(position) + pass_first;
                    let scale_end =
                        (first_slot(group_last) + pass_first + pass_slots).min(group_last + 1);
                    let scale_span = scale_end - scale_first;
                    cx.launch(
                        self.kernels[1],
                        (
                            (blocks(scale_span, SCORE_KEYS), grid(kv_heads), 1),
                            (SCORE_BLOCK, 1, 1),
                        ),
                        &[
                            cache.keys.0,
                            cache.values.0,
                            0,
                            key_gains.0,
                            value_scales.0,
                            kv_heads as u64,
                            head_dim as u64,
                            cache.cache_rows as u64,
                            qk_clip,
                            norm,
                            eps,
                            scale_first as u64,
                            scale_span as u64,
                            scale_stride_local as u64,
                        ],
                    )?;
                    (key_gains, value_scales, scale_first, scale_stride_local)
                };
                if scored {
                    cx.launch(
                        self.kernels[4],
                        (
                            (grid(kv_heads), grid(n), blocks(span, PART_KEYS)),
                            (SCORED_THREADS, 1, 1),
                        ),
                        &[
                            q.0,
                            cache.keys.0,
                            cache.values.0,
                            rel.0,
                            layer.bank.0,
                            layer.q_scale.0,
                            0,
                            layer.rel_scale.0,
                            gains.0,
                            scales.0,
                            parts.0,
                            heads as u64,
                            kv_heads as u64,
                            head_dim as u64,
                            groups as u64,
                            n as u64,
                            position as u64,
                            window as u64,
                            cache.cache_rows as u64,
                            layer.rel_extent as u64,
                            d_rel as u64,
                            qk_clip,
                            rel_clip,
                            bits(tau),
                            taus_at(row0),
                            norm,
                            pass_first as u64,
                            pass_slots as u64,
                            scale_first as u64,
                            scale_stride as u64,
                            runs as u64,
                        ],
                    )?;
                    continue;
                }
                let score_grid = SCORE_GRID.div_ceil(grid(n)).max(1);
                cx.launch(
                    self.kernels[2],
                    (
                        (
                            blocks(span, SCORE_KEYS).min(score_grid),
                            grid(kv_heads),
                            grid(n),
                        ),
                        (SCORE_BLOCK, 1, 1),
                    ),
                    &[
                        q.0,
                        cache.keys.0,
                        rel.0,
                        layer.bank.0,
                        layer.q_scale.0,
                        0,
                        layer.rel_scale.0,
                        gains.0,
                        scores.0,
                        heads as u64,
                        kv_heads as u64,
                        head_dim as u64,
                        groups as u64,
                        n as u64,
                        position as u64,
                        window as u64,
                        cache.cache_rows as u64,
                        layer.rel_extent as u64,
                        d_rel as u64,
                        qk_clip,
                        rel_clip,
                        bits(tau),
                        taus_at(row0),
                        pass_first as u64,
                        pass_slots as u64,
                        scale_first as u64,
                        scale_stride as u64,
                    ],
                )?;
                cx.launch(
                    self.kernels[3],
                    (
                        (grid(kv_heads), grid(n), blocks(span, PART_KEYS)),
                        (PART_THREADS, 1, 1),
                    ),
                    &[
                        cache.values.0,
                        scores.0,
                        scales.0,
                        parts.0,
                        heads as u64,
                        kv_heads as u64,
                        head_dim as u64,
                        groups as u64,
                        n as u64,
                        position as u64,
                        window as u64,
                        cache.cache_rows as u64,
                        norm,
                        pass_first as u64,
                        pass_slots as u64,
                        scale_first as u64,
                        scale_stride as u64,
                        runs as u64,
                    ],
                )?;
            }
            cx.launch(
                self.kernels[5],
                ((grid(heads), grid(n), 1), (grid(head_dim), 1, 1)),
                &[
                    gate.0,
                    sink.0,
                    parts.0,
                    into.0,
                    heads as u64,
                    head_dim as u64,
                    n as u64,
                    position as u64,
                    window as u64,
                    runs as u64,
                ],
            )?;
            row0 += n;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(heads: usize, kv_heads: usize, head_dim: usize, d_rel: usize) -> RelativeGeometry {
        RelativeGeometry {
            heads,
            kv_heads,
            head_dim,
            d_rel,
            qk_clip: 8.0,
            rel_clip: 8.0,
            value_norm: true,
            eps: 1e-6,
        }
    }

    #[test]
    fn the_walk_defaults_to_fast_and_refuses_what_it_does_not_know() {
        // Inkling-2-Small at TP 4: 12 query heads over 2 kv heads of 128, 16 relative dims.
        let inkling = geometry(12, 2, 128, 16);
        assert_eq!(
            fits(&inkling, PromptPlanes::Split),
            Ok(mma_shared(6, PromptPlanes::Split) as u32)
        );
        // One plane frees the q remainder's tile: 6 x 16 rows of 128 BF16.
        assert_eq!(
            mma_shared(6, PromptPlanes::Split) - mma_shared(6, PromptPlanes::Bf16),
            6 * 16 * 128 * 2
        );
        // On one plane two blocks share an SM's 100 KiB of shared memory.
        assert!(2 * mma_shared(MMA_GROUPS, PromptPlanes::Bf16) <= 102_400);
        assert!(fits(&geometry(14, 2, 128, 16), PromptPlanes::Bf16).is_err());
        assert_eq!(RelativeWalk::choose(None, &inkling), Ok(RelativeWalk::Fast));
        assert_eq!(
            RelativeWalk::choose(Some(""), &inkling),
            Ok(RelativeWalk::Fast)
        );
        assert_eq!(
            RelativeWalk::choose(Some("exact"), &inkling),
            Ok(RelativeWalk::Exact)
        );
        assert_eq!(
            RelativeWalk::choose(Some("check"), &inkling),
            Ok(RelativeWalk::Check)
        );
        assert!(RelativeWalk::choose(Some("split"), &inkling).is_err());
        // A head the tensor-core walk is not built for stands down unset and refuses named.
        let narrow = geometry(12, 2, 64, 16);
        assert_eq!(RelativeWalk::choose(None, &narrow), Ok(RelativeWalk::Exact));
        assert!(RelativeWalk::choose(Some("fast"), &narrow).is_err());
        assert!(RelativeWalk::choose(Some("check"), &geometry(12, 1, 128, 16)).is_err());
        assert_eq!(
            RelativeWalk::choose(Some("exact"), &narrow),
            Ok(RelativeWalk::Exact)
        );
    }

    #[test]
    fn the_split_key_span_holds_a_million_key_row() {
        // A row at a million keys: 12 heads of 4,096 runs of 130 floats.
        let part_row = 12 * (1usize << 20).div_ceil(PART_KEYS) * (2 + 128) * 4;
        assert!(part_row < RowScratch::BYTES / 4);
    }
}
