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

//! The tensor plan of an [Architecture] at one tensor-parallel rank.
//!
//! The arms all read the same released `config.json` through [Architecture]. This module turns
//! that walk into names, shapes and rank slices, so a released index's tensor count and byte
//! total are checked against the shared vocabulary rather than a second family parser. A
//! checkpoint with a layout takes its names from `sparkflash_model::layout`; the planners here
//! are the structural fallback and the test oracle for the worked layout.
//!
//! [ArchitectureTensorPlan::served] is what a rank uploads, [ArchitectureTensorPlan::checkpoint]
//! adds the unserved vision tower, and [ArchitectureTensorPlan::rank_spec_at] is the rank-local
//! shape the weight walk reads. The split rules are the ones the arms already execute: heads and
//! intermediate widths divide evenly, an FP8 expert is a run of whole `block_n`-wide tiles,
//! and an NVFP4 expert is padded to the 64-column MMA tile above TP1.

use std::collections::{BTreeMap, BTreeSet};

use sparkflash_model::architecture::{
    Architecture, AttentionKind, Ffn, OutputGate, ScaleDType, WeightFormat,
};
use sparkflash_model::layout::{LayoutDtype, LayoutTensor, TensorSplit};
use sparkflash_model::{TpAxis, TpPlan};
use sparkflash_weights::{DType, TensorPlan, TensorSpec};

use crate::engine_plan::PlanError;
use crate::naming::{AttentionNames, ExpertNames, FfnNames, NamingDialect, TensorNames};
use crate::scan_report::{TensorEntry, TensorIndex};

/// The prefix every language-model tensor carries in the released checkpoints.
pub const LM_PREFIX: &str = "model.language_model";

/// The prefix of the vision tower's tensors.
pub const VISION_PREFIX: &str = "model.visual";

/// What part of the model a tensor belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    /// The token embedding table.
    Embedding,
    /// The (untied) LM head.
    LmHead,
    /// A decoder or final norm.
    Norm,
    /// A hyper-connection mixer.
    Hyper,
    /// The routed-expert router and its selection bias.
    Router,
    /// The shared expert and its gate.
    SharedExpert,
    /// One routed expert's weights and scales.
    Experts,
    /// A KDA, GDN, GQA or MLA branch.
    Attention,
    /// A sparse indexer.
    Indexer,
    /// A dense SwiGLU MLP.
    DenseMlp,
    /// The PLE projections, norms and convolution.
    PleAux,
    /// The host-paged PLE table and its hash constants.
    PleTable,
    /// The MTP stage.
    Mtp,
    /// The vision tower.
    Vision,
}

/// The stored format of one expert class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpertFormat {
    /// A 4-bit E2M1 expert. NVFP4's per-16 group and MXFP4's per-32 block are different
    /// arithmetic ([Precision::NvFp4] and [Precision::MxFp4]); the loader needs only the width
    /// one scale covers, which the release declares and this carries for every scale shape.
    Fp4 {
        /// The values one scale covers: 16 for NVFP4's group, 32 for MXFP4's block.
        block: usize,
        /// Whether the release also stores a tensor-wide factor (NVFP4's two scales).
        tensor_wide: bool,
    },
    Fp8 {
        block: usize,
        scale: DType,
    },
    /// Row-scaled MXFP8: one ue8m0 scale a row, every `block` columns.
    Fp8Row {
        /// The values one scale covers along the contraction.
        block: usize,
    },
    Bf16,
}

impl ExpertFormat {
    fn of(format: WeightFormat) -> Self {
        match format {
            WeightFormat::NvFp4 { group_size, .. } => Self::Fp4 {
                block: group_size.max(1),
                tensor_wide: true,
            },
            // MXFP4 applies one power-of-two code a block and has no tensor-wide factor: the
            // released DeepSeek checkout stores only `.weight` and `.scale` per expert.
            WeightFormat::MxFp4 { block } => Self::Fp4 {
                block: block.max(1),
                tensor_wide: false,
            },
            WeightFormat::Fp8Tile {
                block_n,
                scale_dtype,
                ..
            } => Self::Fp8 {
                block: block_n.max(1),
                scale: scale_dtype_of(scale_dtype),
            },
            WeightFormat::MxFp8Row { block } => Self::Fp8Row { block },
            WeightFormat::MxFp8 { .. } | WeightFormat::Bf16 | WeightFormat::F32 => Self::Bf16,
        }
    }
}

fn scale_dtype_of(scale: ScaleDType) -> DType {
    match scale {
        ScaleDType::F32 => DType::F32,
        ScaleDType::Bf16 => DType::BF16,
        ScaleDType::E4M3 => DType::F8E4M3,
    }
}

/// One tensor's rank-local run along its sharded axis, in elements.
///
/// This is the whole-tile slice (an FP8 expert's share is a run of whole 128-wide scale tiles) a loader needs: `offset` is the first element of the
/// logical axis this rank holds, `count` is how many it holds, and `total` is the logical
/// axis. Concatenating every rank's `[offset, offset + count)` in rank order reconstructs
/// `[0, total)`; for an FP8 expert those are whole `block_n` tiles, never a fractional one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankRun {
    /// The first element of the logical axis this rank holds.
    pub offset: usize,
    /// The number of elements this rank holds.
    pub count: usize,
    /// The logical length of the axis.
    pub total: usize,
}

impl RankRun {
    /// The rank's run of `total` split evenly, as [TpPlan::split] computes it.
    fn even(split: sparkflash_model::Split) -> Self {
        Self {
            offset: split.offset,
            count: split.per_rank,
            total: split.total,
        }
    }

    /// The rank's run of whole `tile`-wide blocks, as [TpPlan::split_tiles] computes it.
    fn tiled(split: sparkflash_model::Split) -> Self {
        Self {
            offset: split.offset,
            count: split.per_rank,
            total: split.total,
        }
    }
}

/// How a routed expert's projection is cut over the ranks: on its output rows (gate and up) or
/// its input columns (down), and the tile its layout rounds a rank's share up to, when it
/// states one (doc 09 M5).
#[derive(Debug, Clone, Copy)]
struct ExpertCut {
    rows: bool,
    tile: Option<usize>,
}

/// An architecture's tensors, logically and at one rank.
#[derive(Debug, Clone)]
pub struct ArchitectureTensorPlan {
    plan: TensorPlan<Role>,
    rank: Vec<TensorSpec>,
    runs: Vec<Option<RankRun>>,
    tp: TpPlan,
}

impl ArchitectureTensorPlan {
    /// Plan the served set for rank `tp.rank()` of `tp.world()`.
    ///
    /// # Errors
    /// A family this plan does not name, or a world a sharded axis does not divide.
    pub fn served(architecture: &Architecture, tp: TpPlan) -> Result<Self, PlanError> {
        Self::build(architecture, tp, false, false, false)
    }

    /// Plan the served set plus the MTP stage, when the release has one the served set omits.
    ///
    /// # Errors
    /// As [Self::served].
    pub fn served_and_mtp(architecture: &Architecture, tp: TpPlan) -> Result<Self, PlanError> {
        Self::build(architecture, tp, true, false, false)
    }

    /// Plan the served set plus the MTP stage at every world: the base runs a release's stage
    /// on every rank of a group, split as the layout states, where a crate that serves only one
    /// rank's stage leaves a non-replicated one out ([Self::served_and_mtp]; D129).
    ///
    /// # Errors
    /// As [Self::served].
    pub fn served_and_stages(architecture: &Architecture, tp: TpPlan) -> Result<Self, PlanError> {
        Self::build(architecture, tp, true, false, true)
    }

    /// Plan the whole checkpoint, including the vision tower.
    ///
    /// # Errors
    /// As [Self::served].
    pub fn checkpoint(architecture: &Architecture, tp: TpPlan) -> Result<Self, PlanError> {
        Self::build(architecture, tp, true, true, true)
    }

    fn build(
        architecture: &Architecture,
        tp: TpPlan,
        mtp: bool,
        vision: bool,
        mtp_all_worlds: bool,
    ) -> Result<Self, PlanError> {
        let mut builder = Builder::new(tp, mtp, vision, mtp_all_worlds);
        let dense = architecture.quantization.dense_format;
        let experts = architecture.quantization.expert_format;
        builder.dense_format = dense;
        builder.expert_format = if matches!(experts, WeightFormat::Bf16)
            && matches!(dense, WeightFormat::Fp8Tile { .. })
        {
            // GLM names one `fp8` format for every weight; the dense class is the fallback.
            dense
        } else {
            experts
        };
        if builder.read_layout(architecture)? {
            return Ok(builder.finish());
        }
        // A family no pack transcribes is planned in the canonical spelling; a caller
        // holding the checkpoint plans its own spelling through [Self::named].
        let names = NamingDialect::canonical(architecture)
            .names(architecture)
            .map_err(PlanError::Invalid)?;
        builder.generic(architecture, &names)?;
        Ok(builder.finish())
    }

    /// Plan a family no pack transcribes, in the names `names` spells: what
    /// [crate::naming::resolve] read from a checkpoint, or [NamingDialect::canonical]'s for a
    /// document alone. The backbone only (embedding, decoder layers, final norm and head); a
    /// tied head is the embedding and is not planned twice. The order is the forward's, as
    /// [TensorNames::walk] lists it, with an FP8 weight's tile scale after it.
    ///
    /// # Errors
    /// A layer whose attention or FFN is not the one `names` spells for it, a family the
    /// convention does not name (see [NamingDialect::names]), or a world a sharded axis does not
    /// divide.
    pub fn named(
        architecture: &Architecture,
        tp: TpPlan,
        names: &TensorNames,
    ) -> Result<Self, PlanError> {
        let mut builder = Builder::new(tp, false, false, false);
        builder.dense_format = architecture.quantization.dense_format;
        builder.expert_format = architecture.quantization.expert_format;
        builder.generic(architecture, names)?;
        Ok(builder.finish())
    }

    /// The tensor-parallel plan this plan was built at.
    #[must_use]
    pub const fn tp(&self) -> TpPlan {
        self.tp
    }

    /// The logical spec at `index`.
    #[must_use]
    pub fn spec_at(&self, index: usize) -> &TensorSpec {
        &self.plan.specs()[index]
    }

    /// The rank-local spec at `index`.
    #[must_use]
    pub fn rank_spec_at(&self, index: usize) -> &TensorSpec {
        &self.rank[index]
    }

    /// The rank-local run at `index`, when the tensor is sharded along an axis.
    ///
    /// A replicated tensor returns `None`: every rank holds the whole axis, so there is no
    /// slice to drive. A sectioned one (the layout's `sections`) returns `None` too: a rank holds
    /// its share of each section, which no single run states (the device's shard plan reads it
    /// section by section). The run is in elements of the tensor's sharded axis, not bytes.
    #[must_use]
    pub fn rank_run_at(&self, index: usize) -> Option<RankRun> {
        self.runs[index]
    }

    /// The rank-local run of one tensor by its released name.
    #[must_use]
    pub fn rank_run(&self, name: &str) -> Option<RankRun> {
        self.plan
            .index_of(name)
            .and_then(|index| self.rank_run_at(index))
    }

    /// The rank-local spec of one tensor by its released name.
    #[must_use]
    pub fn rank_spec(&self, name: &str) -> Option<&TensorSpec> {
        self.plan
            .index_of(name)
            .map(|index| self.rank_spec_at(index))
    }

    /// The logical bytes of the plan, as the checkpoint stores them.
    #[must_use]
    pub fn storage_bytes(&self) -> u128 {
        self.plan.storage_bytes()
    }

    /// The bytes this rank holds.
    #[must_use]
    pub fn rank_bytes(&self) -> u128 {
        self.rank.iter().map(TensorSpec::storage_bytes).sum()
    }

    /// The logical bytes of one role.
    #[must_use]
    pub fn role_bytes(&self, role: Role) -> u128 {
        self.plan.role_bytes(role)
    }

    /// The rank-local bytes of one role.
    #[must_use]
    pub fn rank_role_bytes(&self, role: Role) -> u128 {
        self.rank
            .iter()
            .zip(self.roles())
            .filter(|(_, tagged)| *tagged == role)
            .map(|(spec, _)| spec.storage_bytes())
            .sum()
    }

    /// The role of every planned tensor, in order.
    pub fn roles(&self) -> impl Iterator<Item = Role> + '_ {
        (0..self.plan.len()).map(|index| self.plan.role(index))
    }

    /// The logical plan, so callers keep the shared name and byte bookkeeping.
    #[must_use]
    pub const fn plan(&self) -> &TensorPlan<Role> {
        &self.plan
    }

    /// The logical plan by value, for a caller that keeps only the names, shapes and roles.
    #[must_use]
    pub fn into_plan(self) -> TensorPlan<Role> {
        self.plan
    }
}

impl std::ops::Deref for ArchitectureTensorPlan {
    type Target = TensorPlan<Role>;

    fn deref(&self) -> &Self::Target {
        &self.plan
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinearSplit {
    Whole,
    Rows,
    /// Rows split by key/value head, which a world wider than the KV heads replicates.
    KvRows,
    Columns,
}

struct Builder {
    plan: TensorPlan<Role>,
    rank: Vec<TensorSpec>,
    runs: Vec<Option<RankRun>>,
    tp: TpPlan,
    mtp: bool,
    vision: bool,
    /// Whether MTP is planned at every world. The checkpoint converter needs it; the served set
    /// keeps the world gate (a non-replicated MTP stage is not loaded by a multi-rank serve).
    mtp_all_worlds: bool,
    dense_format: WeightFormat,
    expert_format: WeightFormat,
}

impl Builder {
    fn new(tp: TpPlan, mtp: bool, vision: bool, mtp_all_worlds: bool) -> Self {
        Self {
            plan: TensorPlan::default(),
            rank: Vec::new(),
            runs: Vec::new(),
            tp,
            mtp,
            vision,
            mtp_all_worlds,
            dense_format: WeightFormat::Bf16,
            expert_format: WeightFormat::Bf16,
        }
    }

    /// Whether this plan carries the MTP stage at this rank.
    fn serves_mtp(&self, architecture: &Architecture) -> bool {
        self.mtp
            && (self.mtp_all_worlds
                || self.tp.world() == 1
                || architecture.mtp.as_ref().is_some_and(|mtp| mtp.replicated))
    }

    fn finish(self) -> ArchitectureTensorPlan {
        ArchitectureTensorPlan {
            plan: self.plan,
            rank: self.rank,
            runs: self.runs,
            tp: self.tp,
        }
    }

    /// Build the checkpoint's tensors from its layout, when one describes it.
    ///
    /// Returns false when no layout matches, so a checkpoint with no file still runs the
    /// structural reader. A layout that matches but describes no tensor is a refusal: a file
    /// exists to say what the structural reader could not.
    fn read_layout(&mut self, arch: &Architecture) -> Result<bool, PlanError> {
        let set = sparkflash_model::layout::LayoutSet::load()
            .map_err(|error| PlanError::Invalid(error.to_string()))?;
        let layout = set
            .select(arch)
            .map_err(|error| PlanError::Invalid(error.to_string()))?;
        let Some(layout) = layout else {
            // A family with shipped layouts but no match is a release this tree does not
            // describe, not a model to hand to the canonical fallback.
            if set.describes_family(&arch.family) {
                return Err(PlanError::Invalid(format!(
                    "the tree carries layouts for family {:?}, but none matches this release's                      architectures or quantization",
                    arch.family
                )));
            }
            return Ok(false);
        };
        let tensors = layout
            .tensors(arch)
            .map_err(|error| PlanError::Invalid(error.to_string()))?;
        if tensors.is_empty() {
            return Err(PlanError::Invalid(format!(
                "layout {} describes no tensor for this checkpoint",
                layout.id
            )));
        }
        for tensor in tensors {
            if tensor.stack == sparkflash_model::StackKind::Vision && !self.vision {
                continue;
            }
            if tensor.stack == sparkflash_model::StackKind::Draft && !self.serves_mtp(arch) {
                continue;
            }
            if tensor.unloaded.is_some() {
                continue;
            }
            self.layout_tensor(&tensor)?;
        }
        Ok(true)
    }

    fn layout_tensor(&mut self, tensor: &LayoutTensor) -> Result<(), PlanError> {
        let role = tensor_role(&tensor.role).ok_or_else(|| {
            PlanError::Invalid(format!(
                "tensor {} names unknown role {:?}",
                tensor.name, tensor.role
            ))
        })?;
        match tensor.dtype {
            LayoutDtype::Dense if matches!(self.dense_format, WeightFormat::MxFp8 { .. }) => {
                // An MXFP8 dense class is E4M3 codes beside an E8M0 block scale the layout
                // names as a tensor of its own (DeepSeek's `.scale`), so the weight is the codes
                // alone, split as the layout states.
                self.layout_split(
                    &tensor.name,
                    DType::F8E4M3,
                    &tensor.shape,
                    tensor.split,
                    tensor.tile,
                    role,
                )?;
            }
            LayoutDtype::Dense => {
                let [rows, columns] = two(&tensor.name, &tensor.shape)?;
                let split = match tensor.split {
                    TensorSplit::Whole => LinearSplit::Whole,
                    TensorSplit::Rows => LinearSplit::Rows,
                    TensorSplit::Columns => LinearSplit::Columns,
                    TensorSplit::KvRows => LinearSplit::KvRows,
                    other => {
                        return Err(PlanError::Invalid(format!(
                            "tensor {} is a dense projection with split {other:?}",
                            tensor.name
                        )));
                    }
                };
                let prefix = tensor.name.strip_suffix(".weight").ok_or_else(|| {
                    PlanError::Invalid(format!(
                        "dense tensor {} does not end in .weight",
                        tensor.name
                    ))
                })?;
                self.dense_linear(prefix, rows, columns, self.dense_format, role, split)?;
            }
            LayoutDtype::Expert => {
                let format = ExpertFormat::of(self.expert_format);
                let (width, hidden, rows) = match tensor.split {
                    TensorSplit::ExpertRows => {
                        let [width, hidden] = two(&tensor.name, &tensor.shape)?;
                        (width, hidden, true)
                    }
                    TensorSplit::ExpertColumns => {
                        let [hidden, width] = two(&tensor.name, &tensor.shape)?;
                        (width, hidden, false)
                    }
                    other => {
                        return Err(PlanError::Invalid(format!(
                            "expert tensor {} has split {other:?}",
                            tensor.name
                        )));
                    }
                };
                let prefix = tensor.name.strip_suffix(".weight").ok_or_else(|| {
                    PlanError::Invalid(format!(
                        "expert tensor {} does not end in .weight",
                        tensor.name
                    ))
                })?;
                let cut = ExpertCut {
                    rows,
                    tile: tensor.tile,
                };
                self.expert(prefix, width, hidden, format, cut, role)?;
            }
            LayoutDtype::Bf16
            | LayoutDtype::F32
            | LayoutDtype::F8E4M3
            | LayoutDtype::F8E8M0
            | LayoutDtype::F4E2M1
            | LayoutDtype::U8
            | LayoutDtype::I64 => {
                let dtype = match tensor.dtype {
                    LayoutDtype::Bf16 => DType::BF16,
                    LayoutDtype::F32 => DType::F32,
                    LayoutDtype::F8E4M3 => DType::F8E4M3,
                    LayoutDtype::F8E8M0 => DType::F8E8M0,
                    LayoutDtype::F4E2M1 => DType::F4E2M1,
                    LayoutDtype::U8 => DType::U8,
                    LayoutDtype::I64 => DType::I64,
                    LayoutDtype::Dense | LayoutDtype::Expert => unreachable!(),
                };
                // A sectioned split takes its share of each run: every run must split evenly.
                let world = self.tp.world();
                if let Some(run) = tensor.sections.iter().find(|run| *run % world != 0) {
                    return Err(PlanError::Invalid(format!(
                        "tensor {} stacks a run of {run} rows that {world} ranks do not split \
                         evenly",
                        tensor.name
                    )));
                }
                self.layout_split(
                    &tensor.name,
                    dtype,
                    &tensor.shape,
                    tensor.split,
                    tensor.tile,
                    role,
                )?;
                // A rank holds one run of each section, which no single run states.
                if !tensor.sections.is_empty() {
                    self.sectioned(self.runs.len() - 1);
                }
            }
        }
        Ok(())
    }

    fn layout_split(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[usize],
        split: TensorSplit,
        tile: Option<usize>,
        role: Role,
    ) -> Result<(), PlanError> {
        match split {
            TensorSplit::Whole => {
                self.whole(name.to_owned(), dtype, shape.to_vec(), role);
                Ok(())
            }
            TensorSplit::Rows => {
                let [a, b] = two(name, shape)?;
                self.rows(name.to_owned(), dtype, [a, b], role)
            }
            TensorSplit::Columns => {
                let [a, b] = two(name, shape)?;
                self.columns(name.to_owned(), dtype, [a, b], role)
            }
            TensorSplit::KvRows => {
                let [a, b] = two(name, shape)?;
                self.kv_rows(name.to_owned(), dtype, [a, b], role)
            }
            TensorSplit::Vector => {
                let [a] = one(name, shape)?;
                self.row_vector(name.to_owned(), dtype, a, role)
            }
            TensorSplit::Conv => {
                let [width, _, taps] = three(name, shape)?;
                self.conv_rows(name.to_owned(), dtype, width, taps, role)
            }
            TensorSplit::Tiles => {
                let [rows, columns] = two(name, shape)?;
                let tile = tile.ok_or_else(|| {
                    PlanError::Invalid(format!("tensor {name} has a tiles split but no tile width"))
                })?;
                let split = self
                    .tp
                    .split_tiles(columns, tile, TpAxis::Intermediate)
                    .map_err(|error| PlanError::Invalid(error.to_string()))?;
                self.push(
                    name.to_owned(),
                    dtype,
                    vec![rows, columns],
                    vec![rows, split.padded],
                    Some(RankRun::tiled(split)),
                    role,
                );
                Ok(())
            }
            TensorSplit::TileRows => {
                let [rows, columns] = two(name, shape)?;
                let tile = tile.ok_or_else(|| {
                    PlanError::Invalid(format!(
                        "tensor {name} has a tile_rows split but no tile width"
                    ))
                })?;
                let split = self
                    .tp
                    .split_tiles(rows, tile, TpAxis::Heads)
                    .map_err(|error| PlanError::Invalid(error.to_string()))?;
                self.push(
                    name.to_owned(),
                    dtype,
                    vec![rows, columns],
                    vec![split.padded, columns],
                    Some(RankRun::tiled(split)),
                    role,
                );
                Ok(())
            }
            TensorSplit::ExpertAxis => {
                if shape.is_empty() {
                    return Err(PlanError::Invalid(format!(
                        "tensor {name} has an empty expert-axis shape"
                    )));
                }
                let split = self
                    .tp
                    .split(shape[0], TpAxis::Experts, 1)
                    .map_err(|error| PlanError::Invalid(error.to_string()))?;
                let mut rank = shape.to_vec();
                rank[0] = split.padded;
                self.push(
                    name.to_owned(),
                    dtype,
                    shape.to_vec(),
                    rank,
                    Some(RankRun::even(split)),
                    role,
                );
                Ok(())
            }
            TensorSplit::StackedRows | TensorSplit::StackedColumns => {
                // Every rank holds every expert's even run of the intermediate axis: axis 1
                // for the rows, the last axis for the columns (doc 09 V).
                let axis = if matches!(split, TensorSplit::StackedRows) {
                    1
                } else {
                    shape.len().saturating_sub(1)
                };
                if shape.len() < 2 || axis == 0 {
                    return Err(PlanError::Invalid(format!(
                        "tensor {name} has a stacked split but shape {shape:?}, not [experts, ..]"
                    )));
                }
                let split = self
                    .tp
                    .split(shape[axis], TpAxis::Intermediate, 1)
                    .map_err(|error| PlanError::Invalid(error.to_string()))?;
                if let Some(tile) = tile
                    && !split.per_rank.is_multiple_of(tile)
                {
                    return Err(PlanError::Invalid(format!(
                        "tensor {name}: a rank's {} of axis {axis} are not whole {tile}-wide \
                         blocks, so a block would sit on two ranks",
                        split.per_rank
                    )));
                }
                let mut rank = shape.to_vec();
                rank[axis] = split.padded;
                self.push(
                    name.to_owned(),
                    dtype,
                    shape.to_vec(),
                    rank,
                    Some(RankRun::even(split)),
                    role,
                );
                Ok(())
            }
            TensorSplit::ExpertRows | TensorSplit::ExpertColumns => Err(PlanError::Invalid(
                format!("tensor {name} has an expert split but no expert dtype"),
            )),
        }
    }

    fn push(
        &mut self,
        name: String,
        dtype: DType,
        shape: Vec<usize>,
        rank: Vec<usize>,
        run: Option<RankRun>,
        role: Role,
    ) {
        self.plan.push(&name, dtype, shape, role);
        self.rank.push(TensorSpec {
            name,
            dtype,
            shape: rank,
        });
        self.runs.push(run);
    }

    /// The tensors pushed from `from` on stack runs a rank takes its share of each of (a Gated
    /// DeltaNet's fused q/k/v and its conv, the layout's `sections`): no single run states them.
    fn sectioned(&mut self, from: usize) {
        for run in &mut self.runs[from..] {
            *run = None;
        }
    }

    fn whole(&mut self, name: String, dtype: DType, shape: Vec<usize>, role: Role) {
        self.push(name, dtype, shape.clone(), shape, None, role);
    }

    fn rows(
        &mut self,
        name: String,
        dtype: DType,
        shape: [usize; 2],
        role: Role,
    ) -> Result<(), PlanError> {
        let split = self.tp.split(shape[0], TpAxis::Heads, 1)?;
        self.push(
            name,
            dtype,
            vec![shape[0], shape[1]],
            vec![split.padded, shape[1]],
            Some(RankRun::even(split)),
            role,
        );
        Ok(())
    }

    fn columns(
        &mut self,
        name: String,
        dtype: DType,
        shape: [usize; 2],
        role: Role,
    ) -> Result<(), PlanError> {
        let split = self.tp.split(shape[1], TpAxis::Intermediate, 1)?;
        self.push(
            name,
            dtype,
            vec![shape[0], shape[1]],
            vec![shape[0], split.padded],
            Some(RankRun::even(split)),
            role,
        );
        Ok(())
    }

    fn kv_rows(
        &mut self,
        name: String,
        dtype: DType,
        shape: [usize; 2],
        role: Role,
    ) -> Result<(), PlanError> {
        let split = self.tp.split(shape[0], TpAxis::KvHeads, 1)?;
        self.push(
            name,
            dtype,
            vec![shape[0], shape[1]],
            vec![split.padded, shape[1]],
            Some(RankRun::even(split)),
            role,
        );
        Ok(())
    }

    /// A 1-D vector split by its rows.
    fn row_vector(
        &mut self,
        name: String,
        dtype: DType,
        total: usize,
        role: Role,
    ) -> Result<(), PlanError> {
        let split = self.tp.split(total, TpAxis::Heads, 1)?;
        self.push(
            name,
            dtype,
            vec![total],
            vec![split.padded],
            Some(RankRun::even(split)),
            role,
        );
        Ok(())
    }

    /// A 3-D convolution filter `[width, 1, taps]`, split on its rows.
    fn conv_rows(
        &mut self,
        name: String,
        dtype: DType,
        width: usize,
        taps: usize,
        role: Role,
    ) -> Result<(), PlanError> {
        let split = self.tp.split(width, TpAxis::Heads, 1)?;
        self.push(
            name,
            dtype,
            vec![width, 1, taps],
            vec![split.padded, 1, taps],
            Some(RankRun::even(split)),
            role,
        );
        Ok(())
    }

    /// An expert projection: `[width, hidden]` (`rows`) or `[hidden, width]` (`columns`).
    fn expert(
        &mut self,
        prefix: &str,
        width: usize,
        hidden: usize,
        format: ExpertFormat,
        cut: ExpertCut,
        role: Role,
    ) -> Result<(), PlanError> {
        let ExpertCut { rows, tile } = cut;
        let (local, run) = self.expert_width(width, format, tile)?;
        let shape = if rows {
            vec![width, hidden]
        } else {
            vec![hidden, width]
        };
        let rank_shape = if rows {
            vec![local, hidden]
        } else {
            vec![hidden, local]
        };
        self.push(
            format!("{prefix}.weight"),
            match format {
                ExpertFormat::Fp4 { .. } => DType::F4E2M1,
                ExpertFormat::Fp8 { .. } | ExpertFormat::Fp8Row { .. } => DType::F8E4M3,
                ExpertFormat::Bf16 => DType::BF16,
            },
            shape,
            rank_shape,
            run,
            role,
        );
        match format {
            ExpertFormat::Fp4 { block, tensor_wide } => {
                let scale_shape = if rows {
                    vec![width, hidden.div_ceil(block)]
                } else {
                    vec![hidden, width.div_ceil(block)]
                };
                let scale_rank = if rows {
                    vec![local, hidden.div_ceil(block)]
                } else {
                    vec![hidden, local.div_ceil(block)]
                };
                self.push(
                    format!("{prefix}.weight_scale"),
                    DType::F8E4M3,
                    scale_shape,
                    scale_rank,
                    None,
                    role,
                );
                if tensor_wide {
                    self.whole(
                        format!("{prefix}.weight_scale_2"),
                        DType::F32,
                        Vec::new(),
                        role,
                    );
                    self.whole(
                        format!("{prefix}.input_scale"),
                        DType::F32,
                        Vec::new(),
                        role,
                    );
                }
            }
            ExpertFormat::Fp8 { block, scale } => {
                let scale_shape = if rows {
                    vec![width.div_ceil(block), hidden.div_ceil(block)]
                } else {
                    vec![hidden.div_ceil(block), width.div_ceil(block)]
                };
                let scale_rank = if rows {
                    vec![local.div_ceil(block), hidden.div_ceil(block)]
                } else {
                    vec![hidden.div_ceil(block), local.div_ceil(block)]
                };
                // The inverse scale covers a whole tile, so its run is the weight's run in
                // tiles: the same offset and count, divided by the block width. A rank starts on
                // a tile edge; one rank holding the whole axis may end in a partial tile, which
                // still has its scale.
                let scale_run = run.map(|run| RankRun {
                    offset: run.offset / block,
                    count: run.count.div_ceil(block),
                    total: run.total.div_ceil(block),
                });
                self.push(
                    format!("{prefix}.weight_scale_inv"),
                    scale,
                    scale_shape,
                    scale_rank,
                    scale_run,
                    role,
                );
            }
            ExpertFormat::Fp8Row { block } => {
                let scale_shape = if rows {
                    vec![width, hidden.div_ceil(block)]
                } else {
                    vec![hidden, width.div_ceil(block)]
                };
                let scale_rank = if rows {
                    vec![local, hidden.div_ceil(block)]
                } else {
                    vec![hidden, local.div_ceil(block)]
                };
                let scale_run = run.map(|run| RankRun {
                    offset: run.offset / block,
                    count: run.count.div_ceil(block),
                    total: run.total.div_ceil(block),
                });
                self.push(
                    format!("{prefix}.weight_scale"),
                    DType::F8E8M0,
                    scale_shape,
                    scale_rank,
                    scale_run,
                    role,
                );
            }
            ExpertFormat::Bf16 => {}
        }
        Ok(())
    }

    /// The rank-local width of an expert with logical `total` intermediate columns, and the
    /// whole-tile run that width is when the split is one.
    ///
    /// An FP4 expert at TP>1 takes an even share rounded up to the layout's split `tile` (the
    /// FP4 expert body's MMA tile, zero filled; doc 09 M5), which is not a run of whole stored
    /// tiles, so it reports no run rather than a misleading one; a layout that states no tile is
    /// refused there, since the width is the layout's fact. FP8 experts split on their scale
    /// block and the rest evenly, both exact runs, and refuse a stated tile.
    fn expert_width(
        &self,
        total: usize,
        format: ExpertFormat,
        tile: Option<usize>,
    ) -> Result<(usize, Option<RankRun>), PlanError> {
        if let Some(tile) = tile
            && !matches!(format, ExpertFormat::Fp4 { .. })
        {
            return Err(PlanError::Invalid(format!(
                "an expert split states a {tile}-wide tile, but only an FP4 expert's share \
                 rounds up to one; this format splits on its own blocks ({format:?})"
            )));
        }
        Ok(match format {
            ExpertFormat::Fp4 { .. } => {
                if self.tp.world() == 1 {
                    (
                        total,
                        Some(RankRun::even(self.tp.split(
                            total,
                            TpAxis::Intermediate,
                            1,
                        )?)),
                    )
                } else {
                    let tile = tile.ok_or_else(|| {
                        PlanError::Invalid(format!(
                            "an FP4 expert {total} columns wide over {} ranks needs its layout's \
                             split tile, the width a rank's share rounds up to",
                            self.tp.world()
                        ))
                    })?;
                    (
                        self.tp.split(total, TpAxis::Intermediate, tile)?.padded,
                        None,
                    )
                }
            }
            ExpertFormat::Fp8 { block, .. } | ExpertFormat::Fp8Row { block } if block > 1 => {
                let split = self.tp.split_tiles(total, block, TpAxis::Intermediate)?;
                (split.padded, Some(RankRun::tiled(split)))
            }
            _ => {
                let split = self.tp.split(total, TpAxis::Intermediate, 16)?;
                (split.padded, Some(RankRun::even(split)))
            }
        })
    }

    /// A block-scaled dense linear (GLM's FP8 projections) or its BF16 form.
    fn dense_linear(
        &mut self,
        prefix: &str,
        rows: usize,
        columns: usize,
        format: WeightFormat,
        role: Role,
        split: LinearSplit,
    ) -> Result<(), PlanError> {
        match format {
            WeightFormat::Fp8Tile {
                block_n,
                scale_dtype,
                ..
            } if block_n > 0 => {
                let block = block_n.max(1);
                let scale = scale_dtype_of(scale_dtype);
                let axis = match split {
                    LinearSplit::Whole => None,
                    LinearSplit::Rows => Some((true, self.tp.split(rows, TpAxis::Heads, 1)?)),
                    LinearSplit::KvRows => Some((true, self.tp.split(rows, TpAxis::KvHeads, 1)?)),
                    LinearSplit::Columns => {
                        Some((false, self.tp.split(columns, TpAxis::Intermediate, 1)?))
                    }
                };
                let scale_shape = [rows.div_ceil(block), columns.div_ceil(block)];
                // The split's axis is the one the caller named, never inferred from the totals:
                // a square projection's row and column totals are equal.
                let (weight_rank, scale_rank) = match axis {
                    Some((true, split)) => (
                        vec![split.padded, columns],
                        vec![split.padded.div_ceil(block), scale_shape[1]],
                    ),
                    Some((false, split)) => (
                        vec![rows, split.padded],
                        vec![scale_shape[0], split.padded.div_ceil(block)],
                    ),
                    None => (vec![rows, columns], scale_shape.to_vec()),
                };
                let split = axis.map(|(_, split)| split);
                let run = split.map(RankRun::even);
                let scale_run = split.map(|split| RankRun {
                    offset: split.offset / block,
                    count: split.per_rank.div_ceil(block),
                    total: split.total.div_ceil(block),
                });
                self.push(
                    format!("{prefix}.weight"),
                    DType::F8E4M3,
                    vec![rows, columns],
                    weight_rank,
                    run,
                    role,
                );
                self.push(
                    format!("{prefix}.weight_scale_inv"),
                    scale,
                    scale_shape.to_vec(),
                    scale_rank,
                    scale_run,
                    role,
                );
            }
            _ => match split {
                LinearSplit::Whole => {
                    self.whole(
                        format!("{prefix}.weight"),
                        DType::BF16,
                        vec![rows, columns],
                        role,
                    );
                }
                LinearSplit::Rows => {
                    self.rows(
                        format!("{prefix}.weight"),
                        DType::BF16,
                        [rows, columns],
                        role,
                    )?;
                }
                LinearSplit::KvRows => {
                    self.kv_rows(
                        format!("{prefix}.weight"),
                        DType::BF16,
                        [rows, columns],
                        role,
                    )?;
                }
                LinearSplit::Columns => {
                    self.columns(
                        format!("{prefix}.weight"),
                        DType::BF16,
                        [rows, columns],
                        role,
                    )?;
                }
            },
        }
        Ok(())
    }

    /// A family no pack transcribes: the backbone in the names `names` spells, the dense
    /// projections in the dense format and the routed experts in the expert format, split as the
    /// released families split the same projections.
    fn generic(&mut self, arch: &Architecture, names: &TensorNames) -> Result<(), PlanError> {
        let hidden = arch.hidden_size;
        if names.layers.len() != arch.layers.len() {
            return Err(PlanError::Invalid(format!(
                "the names spell {} layers for an architecture of {}",
                names.layers.len(),
                arch.layers.len()
            )));
        }
        let dense = self.dense_format;
        let experts = ExpertFormat::of(self.expert_format);
        self.whole(
            names.embed.clone(),
            DType::BF16,
            vec![arch.vocab_size, hidden],
            Role::Embedding,
        );
        for (layer, named) in arch.layers.iter().zip(&names.layers) {
            self.whole(
                named.input_norm.clone(),
                DType::BF16,
                vec![hidden],
                Role::Norm,
            );
            match (&layer.attention.kind, &named.attention) {
                (
                    AttentionKind::Gqa {
                        kv_heads,
                        output_gate,
                    },
                    AttentionNames::Gqa {
                        q,
                        k,
                        v,
                        o,
                        q_norm,
                        k_norm,
                        g,
                    },
                ) => {
                    let head_dim = layer.attention.head_dim;
                    let width = layer.attention.heads * head_dim;
                    let kv_width = kv_heads * head_dim;
                    let query = if *output_gate == Some(OutputGate::QueryChannels) {
                        2 * width
                    } else {
                        width
                    };
                    // A gate of its own projects the hidden row to one value a head, or one a
                    // channel.
                    let gate_rows = match output_gate {
                        Some(OutputGate::OwnHeads) => Some(layer.attention.heads),
                        Some(OutputGate::OwnChannels) => Some(width),
                        Some(OutputGate::QueryChannels) | None => None,
                    };
                    let attention = Role::Attention;
                    if let (Some(rows), Some(g)) = (gate_rows, g) {
                        // Split by head, as the query rows it gates.
                        self.dense_linear(
                            stem(g)?,
                            rows,
                            hidden,
                            dense,
                            attention,
                            LinearSplit::Rows,
                        )?;
                    }
                    self.dense_linear(
                        stem(q)?,
                        query,
                        hidden,
                        dense,
                        attention,
                        LinearSplit::Rows,
                    )?;
                    for name in [k, v] {
                        self.dense_linear(
                            stem(name)?,
                            kv_width,
                            hidden,
                            dense,
                            attention,
                            LinearSplit::KvRows,
                        )?;
                    }
                    self.dense_linear(
                        stem(o)?,
                        hidden,
                        width,
                        dense,
                        attention,
                        LinearSplit::Columns,
                    )?;
                    for norm in [q_norm, k_norm].into_iter().flatten() {
                        self.whole(norm.clone(), DType::BF16, vec![head_dim], attention);
                    }
                }
                (AttentionKind::Gdn(gdn), AttentionNames::Gdn(named)) => {
                    let key_width = gdn.key_heads * gdn.key_dim;
                    let value_width = gdn.value_heads * gdn.value_dim;
                    let conv_width = 2 * key_width + value_width;
                    let attention = Role::Attention;
                    let fused = self.runs.len();
                    self.dense_linear(
                        stem(&named.qkv)?,
                        conv_width,
                        hidden,
                        dense,
                        attention,
                        LinearSplit::Rows,
                    )?;
                    self.sectioned(fused);
                    self.dense_linear(
                        stem(&named.z)?,
                        value_width,
                        hidden,
                        dense,
                        attention,
                        LinearSplit::Rows,
                    )?;
                    for name in [&named.b, &named.a] {
                        self.rows(
                            name.clone(),
                            DType::BF16,
                            [gdn.value_heads, hidden],
                            attention,
                        )?;
                    }
                    self.dense_linear(
                        stem(&named.out)?,
                        hidden,
                        value_width,
                        dense,
                        attention,
                        LinearSplit::Columns,
                    )?;
                    let fused = self.runs.len();
                    self.conv_rows(
                        named.conv.clone(),
                        DType::BF16,
                        conv_width,
                        gdn.conv_kernel,
                        attention,
                    )?;
                    self.sectioned(fused);
                    for name in [&named.a_log, &named.dt_bias] {
                        self.row_vector(name.clone(), DType::BF16, gdn.value_heads, attention)?;
                    }
                    self.whole(
                        named.norm.clone(),
                        DType::BF16,
                        vec![gdn.value_dim],
                        attention,
                    );
                }
                (kind, _) => {
                    return Err(PlanError::Invalid(format!(
                        "layer {} runs {kind:?}, which its names do not spell",
                        layer.index
                    )));
                }
            }
            self.whole(
                named.post_norm.clone(),
                DType::BF16,
                vec![hidden],
                Role::Norm,
            );
            match (&layer.ffn, &named.ffn) {
                (Ffn::Dense(mlp), FfnNames::Dense(names)) => {
                    self.swiglu(names, mlp.intermediate, hidden, dense, Role::DenseMlp)?;
                }
                (
                    Ffn::Moe(moe),
                    FfnNames::Moe {
                        router,
                        bias,
                        experts: bodies,
                        shared,
                        shared_gate,
                    },
                ) => {
                    if bodies.len() != moe.routed_experts {
                        return Err(PlanError::Invalid(format!(
                            "layer {} names {} experts of {}",
                            layer.index,
                            bodies.len(),
                            moe.routed_experts
                        )));
                    }
                    self.whole(
                        router.clone(),
                        DType::BF16,
                        vec![moe.routed_experts, hidden],
                        Role::Router,
                    );
                    if let Some(bias) = bias {
                        // The released documents store the correction bias in f32 (GLM's own
                        // plan says the same of its gate).
                        self.whole(
                            bias.clone(),
                            DType::F32,
                            vec![moe.routed_experts],
                            Role::Router,
                        );
                    }
                    for body in bodies {
                        for (name, rows) in
                            [(&body.gate, true), (&body.up, true), (&body.down, false)]
                        {
                            self.expert(
                                stem(name)?,
                                moe.intermediate,
                                hidden,
                                experts,
                                ExpertCut { rows, tile: None },
                                Role::Experts,
                            )?;
                        }
                    }
                    if let Some(shared) = shared {
                        self.swiglu(
                            shared,
                            moe.shared_intermediate,
                            hidden,
                            dense,
                            Role::SharedExpert,
                        )?;
                    }
                    if let Some(gate) = shared_gate {
                        self.whole(
                            gate.clone(),
                            DType::BF16,
                            vec![1, hidden],
                            Role::SharedExpert,
                        );
                    }
                }
                (ffn, _) => {
                    return Err(PlanError::Invalid(format!(
                        "layer {} runs {ffn:?}, which its names do not spell",
                        layer.index
                    )));
                }
            }
        }
        self.whole(names.norm.clone(), DType::BF16, vec![hidden], Role::Norm);
        if !names.head_tied() {
            self.whole(
                names.head.clone(),
                DType::BF16,
                vec![arch.vocab_size, hidden],
                Role::LmHead,
            );
        }
        Ok(())
    }

    /// A SwiGLU's gate and up rows and its down columns.
    fn swiglu(
        &mut self,
        names: &ExpertNames,
        intermediate: usize,
        hidden: usize,
        format: WeightFormat,
        role: Role,
    ) -> Result<(), PlanError> {
        for name in [&names.gate, &names.up] {
            self.dense_linear(
                stem(name)?,
                intermediate,
                hidden,
                format,
                role,
                LinearSplit::Rows,
            )?;
        }
        self.dense_linear(
            stem(&names.down)?,
            hidden,
            intermediate,
            format,
            role,
            LinearSplit::Columns,
        )
    }
}

// ---------------------------------------------------------------------------------
// Tensor coverage: the claim set and the checkpoint index
// ---------------------------------------------------------------------------------

/// The tensors a model description takes, as one comparable set.
///
/// This is the seam between the scan and the description. The set is
/// [ArchitectureTensorPlan::checkpoint]'s names, which a matching layout supplies when one
/// exists. The scan compares [TensorClaims] with an index and never learns how the claims were
/// built.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TensorClaims {
    specs: Vec<TensorSpec>,
}

impl TensorClaims {
    /// The claim set of the shared checkpoint plan.
    ///
    /// # Errors
    /// As [ArchitectureTensorPlan::checkpoint].
    pub fn from_checkpoint(architecture: &Architecture, tp: TpPlan) -> Result<Self, PlanError> {
        let plan = ArchitectureTensorPlan::checkpoint(architecture, tp)?;
        let mut specs = plan.specs().to_vec();
        // A stored-but-unloaded tensor is not a plan member, but the index still holds it: the
        // claim set must name it or the scan reports it unclaimed.
        if let Some(layout) = sparkflash_model::layout::matching(architecture)
            .map_err(|error| PlanError::Invalid(error.to_string()))?
        {
            for tensor in layout
                .tensors(architecture)
                .map_err(|error| PlanError::Invalid(error.to_string()))?
            {
                if tensor.unloaded.is_none() || specs.iter().any(|spec| spec.name == tensor.name) {
                    continue;
                }
                let dtype = match tensor.dtype {
                    LayoutDtype::Bf16 => DType::BF16,
                    LayoutDtype::F32 => DType::F32,
                    LayoutDtype::F8E4M3 => DType::F8E4M3,
                    LayoutDtype::F8E8M0 => DType::F8E8M0,
                    LayoutDtype::F4E2M1 => DType::F4E2M1,
                    LayoutDtype::U8 => DType::U8,
                    LayoutDtype::I64 => DType::I64,
                    LayoutDtype::Dense | LayoutDtype::Expert => {
                        return Err(PlanError::Invalid(format!(
                            "unloaded tensor {} names a checkpoint-derived dtype; the claim set                              needs an explicit one",
                            tensor.name
                        )));
                    }
                };
                specs.push(TensorSpec {
                    name: tensor.name,
                    dtype,
                    shape: tensor.shape,
                });
            }
        }
        Ok(Self::from_specs(specs))
    }

    /// A claim set over the given specs, in the given order.
    #[must_use]
    pub fn from_specs(specs: Vec<TensorSpec>) -> Self {
        Self { specs }
    }

    /// Every claimed tensor, in construction order.
    #[must_use]
    pub fn specs(&self) -> &[TensorSpec] {
        &self.specs
    }

    /// The number of claimed tensors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Whether the description claims no tensor at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// Whether the description claims `name`.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.specs.iter().any(|spec| spec.name == name)
    }
}

/// One planned tensor the index does not match: absent, or stored at another shape or dtype.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDisagreement {
    /// The planned tensor's name.
    pub tensor: String,
    /// The dtype the plan expects, as [DType::name].
    pub expected_dtype: String,
    /// The logical shape the plan expects.
    pub expected_shape: Vec<usize>,
    /// The dtype the checkpoint stores, when the name is present.
    pub found_dtype: Option<String>,
    /// The shape the checkpoint stores, when the name is present.
    pub found_shape: Option<Vec<usize>>,
    /// Why the two do not agree, in one sentence.
    pub reason: String,
}

/// A set of unclaimed tensors that shares a prefix: one row for a large group, one row a tensor
/// for a small one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorGroup {
    /// The exact common prefix, without a trailing dot.
    pub prefix: String,
    /// The names the group covers, in name order.
    pub names: Vec<String>,
}

/// Groups smaller than this are emitted tensor by tensor; a larger one is one row naming its
/// prefix and count.
const SMALL_UNCLAIMED_GROUP: usize = 8;

impl TensorGroup {
    /// How many tensors the group covers.
    #[must_use]
    pub fn count(&self) -> usize {
        self.names.len()
    }

    /// The label the report prints: the exact tensor name for a single row, or the exact prefix,
    /// a `*` and the count for a group.
    #[must_use]
    pub fn label(&self) -> String {
        if self.names.len() == 1 {
            self.prefix.clone()
        } else {
            format!("{}.* ({} tensors)", self.prefix, self.names.len())
        }
    }
}

/// The result of checking a description's claims against a checkpoint index, in both directions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TensorCoverage {
    /// How many planned tensors the index holds at the planned dtype and shape.
    pub matched: usize,
    /// Planned tensors the index does not match, in claim order.
    pub disagreements: Vec<TensorDisagreement>,
    /// Index tensors no planned part takes, grouped by common prefix.
    pub unclaimed: Vec<TensorGroup>,
}

impl TensorCoverage {
    /// Whether every planned tensor matched and every indexed tensor was claimed.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.disagreements.is_empty() && self.unclaimed.is_empty()
    }

    /// How many indexed tensors no part took.
    #[must_use]
    pub fn unclaimed_count(&self) -> usize {
        self.unclaimed.iter().map(TensorGroup::count).sum()
    }
}

/// Compare a description's claims with a checkpoint index, in both directions.
///
/// A planned tensor must be in the index at the planned dtype and shape; a container's reshape
/// (a stacked expert block, a convolution's unit axis) and NVFP4's `U8` packing are accepted by
/// [TensorSpec::is_stored_as], exactly as the loader accepts them. Every indexed tensor the claim
/// set does not name is unclaimed.
#[must_use]
pub fn compare_tensor_claims(claims: &TensorClaims, index: &TensorIndex) -> TensorCoverage {
    let mut by_name: BTreeMap<&str, &TensorEntry> = BTreeMap::new();
    for entry in &index.tensors {
        by_name.entry(entry.name.as_str()).or_insert(entry);
    }
    let mut coverage = TensorCoverage::default();
    for spec in claims.specs() {
        let Some(entry) = by_name.get(spec.name.as_str()) else {
            coverage.disagreements.push(TensorDisagreement {
                tensor: spec.name.clone(),
                expected_dtype: spec.dtype.name().to_owned(),
                expected_shape: spec.shape.clone(),
                found_dtype: None,
                found_shape: None,
                reason: "the index has no tensor with this name".to_owned(),
            });
            continue;
        };
        match entry.logical_spec() {
            Ok(found) if stored_as_plan(spec, &found) => coverage.matched += 1,
            Ok(found) => {
                let reason = if found.dtype != spec.dtype {
                    format!(
                        "the index stores {} where the plan expects {}",
                        found.dtype.name(),
                        spec.dtype.name()
                    )
                } else {
                    format!(
                        "the index stores shape {} where the plan expects {}",
                        shape_text(&found.shape),
                        shape_text(&spec.shape)
                    )
                };
                coverage.disagreements.push(TensorDisagreement {
                    tensor: spec.name.clone(),
                    expected_dtype: spec.dtype.name().to_owned(),
                    expected_shape: spec.shape.clone(),
                    found_dtype: Some(entry.dtype.clone()),
                    found_shape: Some(entry.shape.clone()),
                    reason,
                });
            }
            Err(error) => coverage.disagreements.push(TensorDisagreement {
                tensor: spec.name.clone(),
                expected_dtype: spec.dtype.name().to_owned(),
                expected_shape: spec.shape.clone(),
                found_dtype: Some(entry.dtype.clone()),
                found_shape: Some(entry.shape.clone()),
                reason: error.to_string(),
            }),
        }
    }
    let claimed: BTreeSet<&str> = claims
        .specs()
        .iter()
        .map(|spec| spec.name.as_str())
        .collect();
    let unclaimed: Vec<TensorEntry> = index
        .tensors
        .iter()
        .filter(|entry| !claimed.contains(entry.name.as_str()))
        .cloned()
        .collect();
    coverage.unclaimed = group_unclaimed(&unclaimed);
    coverage
}

/// Whether a checkpoint descriptor holds a planned tensor: [TensorSpec::is_stored_as], or a
/// stored collapse of the plan's last axis into a trailing run of dimensions.
///
/// A patch embedding is the case that needs the second rule: the plan keeps the arithmetic's
/// `[width, in * frames * patch * patch]` matrix, while a released shard stores the same values
/// as `[width, in, frames, patch, patch]`. The first axis and the total width must agree, so a
/// reshape that moves the row axis or changes the element count is still a different tensor.
fn stored_as_plan(spec: &TensorSpec, found: &TensorSpec) -> bool {
    if spec.is_stored_as(found) {
        return true;
    }
    if spec.dtype != found.dtype {
        return false;
    }
    let [rows, columns] = spec.shape.as_slice() else {
        return false;
    };
    let Some((first, rest)) = found.shape.split_first() else {
        return false;
    };
    found.shape.len() > 2
        && first == rows
        && rest.iter().map(|&dim| dim as u128).product::<u128>() == *columns as u128
}

/// Group unclaimed tensors by the prefix their names share.
///
/// The grouping key is the tower root for a tower (`vision`, `visual`, `audio`, `aligner`,
/// or `model.visual` / `model.audio`) and the first two dotted components otherwise. A group of
/// [SMALL_UNCLAIMED_GROUP] tensors or fewer is emitted one row per tensor, so a single stray
/// tensor is named exactly; a larger group is one row naming the exact common prefix and its
/// count. Nothing here knows a model or a family: the prefix comes from the names.
#[must_use]
pub fn group_unclaimed(entries: &[TensorEntry]) -> Vec<TensorGroup> {
    let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for entry in entries {
        grouped
            .entry(group_key(&entry.name))
            .or_default()
            .push(entry.name.clone());
    }
    let mut groups = Vec::new();
    for (key, mut names) in grouped {
        names.sort();
        names.dedup();
        if names.len() <= SMALL_UNCLAIMED_GROUP {
            for name in names {
                groups.push(TensorGroup {
                    prefix: name.clone(),
                    names: vec![name],
                });
            }
            continue;
        }
        let prefix = common_prefix(&names).unwrap_or(key);
        groups.push(TensorGroup { prefix, names });
    }
    groups.sort_by(|left, right| left.prefix.cmp(&right.prefix));
    groups
}

/// Whether a tensor belongs to a tower rather than the language backbone. The scan uses this
/// only to report a checkpoint whose shared plan could not be built: its tower tensors are
/// still unclaimed, while the tensors the missing plan would have claimed are the plan error's
/// subject, not tens of thousands of rows.
#[must_use]
pub fn is_tower_tensor(name: &str) -> bool {
    name.starts_with("aligner.")
        || name
            .split('.')
            .any(|part| matches!(part, "vision" | "visual" | "audio"))
}

/// The grouping key of one tensor name.
fn group_key(name: &str) -> String {
    let parts: Vec<&str> = name.split('.').collect();
    let tower = |part: &str| matches!(part, "vision" | "visual" | "audio" | "aligner");
    match parts.as_slice() {
        [] => name.to_owned(),
        [only] => (*only).to_owned(),
        [first, second, ..] if tower(first) => (*first).to_owned(),
        [first, second, ..] if first == &"model" && tower(second) => format!("{first}.{second}"),
        [first, second, ..] => format!("{first}.{second}"),
    }
}

/// The longest dotted-component prefix every name shares.
fn common_prefix(names: &[String]) -> Option<String> {
    let first: Vec<&str> = names.first()?.split('.').collect();
    let mut length = first.len();
    for name in &names[1..] {
        let parts: Vec<&str> = name.split('.').collect();
        let mut shared = 0;
        while shared < length && shared < parts.len() && first[shared] == parts[shared] {
            shared += 1;
        }
        length = shared;
        if length == 0 {
            return Some(String::new());
        }
    }
    Some(first[..length].join("."))
}

/// A shape in the report's `128x5120` spelling.
#[must_use]
pub fn shape_text(shape: &[usize]) -> String {
    if shape.is_empty() {
        "scalar".to_owned()
    } else {
        shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("x")
    }
}

/// A weight's name without its `.weight`, the prefix the linear helpers spell scales under.
fn stem(name: &str) -> Result<&str, PlanError> {
    name.strip_suffix(".weight")
        .ok_or_else(|| PlanError::Invalid(format!("{name} is not a weight the plan can scale")))
}
fn tensor_role(name: &str) -> Option<Role> {
    Some(match name {
        "embedding" => Role::Embedding,
        "lm_head" => Role::LmHead,
        "norm" => Role::Norm,
        "hyper" => Role::Hyper,
        "router" => Role::Router,
        "shared_expert" => Role::SharedExpert,
        "experts" => Role::Experts,
        "attention" => Role::Attention,
        "indexer" => Role::Indexer,
        "dense_mlp" => Role::DenseMlp,
        "ple_aux" => Role::PleAux,
        "ple_table" => Role::PleTable,
        "mtp" => Role::Mtp,
        "vision" => Role::Vision,
        _ => return None,
    })
}

fn one(name: &str, shape: &[usize]) -> Result<[usize; 1], PlanError> {
    shape
        .try_into()
        .map_err(|_| PlanError::Invalid(format!("tensor {name} is a vector with shape {shape:?}")))
}

fn two(name: &str, shape: &[usize]) -> Result<[usize; 2], PlanError> {
    shape
        .try_into()
        .map_err(|_| PlanError::Invalid(format!("tensor {name} is not a matrix: shape {shape:?}")))
}

fn three(name: &str, shape: &[usize]) -> Result<[usize; 3], PlanError> {
    shape.try_into().map_err(|_| {
        PlanError::Invalid(format!(
            "tensor {name} is not a 3-D convolution: shape {shape:?}"
        ))
    })
}
