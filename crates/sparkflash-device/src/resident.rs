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

//! The per-rank resident weight plan for the full chain: every checkpoint tensor the LLM loads,
//! with the TP=4 sharding rule the reference uses, so a 4-rank run reads the released checkpoint in
//! place and needs no repacked copy.
//!
//! [\`ShardPlan\`](crate::shard::ShardPlan) already verifies one tensor's slice and reads it as byte
//! ranges. This module is the layer above it: it classifies *every* released tensor name (attention,
//! routed and shared experts, router, norms, indexer/compressor, Engram, mHC, MTP/DSPark heads,
//! embedding and head) into a [\`ResidentGroup\`], records the rule and placement, sums the per-rank
//! bytes, and hands the resident subset to a \`ShardPlan\` for the actual read. The Engram tables are
//! the one group that is **not** resident: the released checkpoint keeps 188.83 GiB of them, so
//! they stay on NVMe and this plan only accounts for them.
//!
//! Classification is exhaustive on purpose: a tensor name the released checkpoint grows that this
//! module does not know is a refusal, not a silent skip, because a silently skipped tensor is a
//! missing weight at run time. The only names deliberately not planned are \`vision.*\` and
//! \`aligner.*\`, which the reference's LLM class does not load.
//!
//! The plan is header-only: [\`ResidentPlan::plan\`] needs a name, dtype and shape per tensor and
//! touches no data, so the full 40-layer plan is testable on a host that has only the tensor index.
//! [\`ResidentPlan::read_all\`] is the in-place read and is what a node runs; it delegates to
//! \`ShardPlan\`, so the range arithmetic has one implementation.
//!
//! The design's per-rank budget (docs/archive/build/tp4-design.md section 6.3) is 72.31 GiB. This plan
//! computes the same categories from the released headers; docs/archive/build/tp4-design.md records the
//! comparison instead of implying the estimate was re-measured here.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sparkflash_engine::safetensors::SafeTensorsSource;

use crate::shard::{ShardError, ShardPlan, ShardRule};

/// The linear-attention layers the released checkpoint stores (\`layers.0\` through \`layers.39\`).
pub const CHAIN_LAYERS: usize = 40;

/// The MTP / DSPark layers the released checkpoint stores as \`mtp.0\` through \`mtp.2\`.
pub const MTP_LAYERS: usize = 3;

/// The bytes per element for a safetensors dtype word, or \`None\` when this module has not seen it.
///
/// The packed FP4 expert weights are stored as \`I8\` (two FP4 values per byte, already packed in the
/// header shape), so one stored element is one byte there as everywhere their dtype says.
#[must_use]
pub fn dtype_bytes(dtype: &str) -> Option<usize> {
    match dtype {
        "F64" | "I64" | "U64" => Some(8),
        "F32" | "I32" | "U32" => Some(4),
        "F16" | "BF16" | "I16" | "U16" => Some(2),
        "F8_E4M3" | "F8_E5M2" | "F8_E8M0" | "I8" | "U8" | "BOOL" => Some(1),
        _ => None,
    }
}

/// Whether a planned tensor is read once into device memory or left on NVMe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Placement {
    /// Read once at start-up and kept in device memory.
    Resident,
    /// Never resident: read on demand from the Engram tables on NVMe.
    Disk,
}

impl Placement {
    /// A one-word name for evidence.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Disk => "disk",
        }
    }
}

/// The weight group a tensor belongs to, as the design's per-rank table groups them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ResidentGroup {
    /// Attention projections every rank holds whole (\`wq_a\`, \`wkv\`, q/kv norms).
    AttentionReplicated,
    /// Attention projections split on the output axis (\`wq_b\`, \`wo_a\`).
    AttentionColumn,
    /// The attention output projection split on the input axis (\`wo_b\`).
    AttentionRow,
    /// The per-head attention sink, split by head.
    AttentionSink,
    /// Indexer and compressor tensors, replicated because the reference does not shard them.
    AttentionAux,
    /// The per-layer norms.
    Norms,
    /// The mHC / hyper-connection tensors.
    Mhc,
    /// The router gate weights and biases.
    Router,
    /// Routed-expert \`w1\`/\`w3\` (packed FP4) split on the intermediate axis.
    ExpertsColumn,
    /// Routed-expert \`w2\` split on the input axis.
    ExpertsRow,
    /// Shared-expert \`w1\`/\`w3\` split on the intermediate axis.
    SharedColumn,
    /// Shared-expert \`w2\` split on the input axis.
    SharedRow,
    /// The vocabulary-parallel embedding and LM head.
    Embedding,
    /// The Engram hash tables, which stay on NVMe.
    EngramTable,
    /// The non-table Engram projections, replicated.
    EngramOther,
    /// The MTP/DSPark \`main_proj\`, markov/confidence heads and norms.
    MtpHeads,
    /// The image marker rows and the final norm, replicated.
    SpecialTokens,
}

impl ResidentGroup {
    /// Every group, in the order the rank file files them.
    pub const ALL: [Self; 17] = [
        Self::AttentionReplicated,
        Self::AttentionColumn,
        Self::AttentionRow,
        Self::AttentionSink,
        Self::AttentionAux,
        Self::Norms,
        Self::Mhc,
        Self::Router,
        Self::ExpertsColumn,
        Self::ExpertsRow,
        Self::SharedColumn,
        Self::SharedRow,
        Self::Embedding,
        Self::EngramTable,
        Self::EngramOther,
        Self::MtpHeads,
        Self::SpecialTokens,
    ];

    /// The group a layout's `resident` or `one_rank` key names ([Self::as_str]'s spelling).
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|group| group.as_str() == name)
    }

    /// A one-word name for evidence.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AttentionReplicated => "attention-replicated",
            Self::AttentionColumn => "attention-column",
            Self::AttentionRow => "attention-row",
            Self::AttentionSink => "attention-sink",
            Self::AttentionAux => "attention-aux",
            Self::Norms => "norms",
            Self::Mhc => "mhc",
            Self::Router => "router",
            Self::ExpertsColumn => "experts-column",
            Self::ExpertsRow => "experts-row",
            Self::SharedColumn => "shared-column",
            Self::SharedRow => "shared-row",
            Self::Embedding => "embedding",
            Self::EngramTable => "engram-table",
            Self::EngramOther => "engram-other",
            Self::MtpHeads => "mtp-heads",
            Self::SpecialTokens => "special-tokens",
        }
    }
}

/// What one tensor name means for the plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Classification {
    /// The design group.
    pub group: ResidentGroup,
    /// Where the tensor lives.
    pub placement: Placement,
    /// The sharding rule; \`None\` for a disk-only tensor whose on-demand read is the Engram packer's.
    pub rule: Option<ShardRule>,
    /// Whether the layout's split decides the rule ([HeaderEntry::split]): a recurrent block's
    /// tensors, whose split is the description's statement rather than one rule of their name.
    pub stated: bool,
}

impl Classification {
    const fn resident(group: ResidentGroup, rule: ShardRule) -> Self {
        Self {
            group,
            placement: Placement::Resident,
            rule: Some(rule),
            stated: false,
        }
    }

    /// A tensor whose rank split the layout states: `whole` is the rule a single rank holds it
    /// by, and a group of more than one rank takes the stated split ([ResidentPlan::plan_with_tp]).
    const fn stated(group: ResidentGroup) -> Self {
        Self {
            group,
            placement: Placement::Resident,
            rule: Some(ShardRule::Replicated),
            stated: true,
        }
    }

    const fn disk(group: ResidentGroup) -> Self {
        Self {
            group,
            placement: Placement::Disk,
            rule: None,
            stated: false,
        }
    }
}

/// One tensor's stored header: the only input the plan needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderEntry {
    /// The checkpoint name.
    pub name: String,
    /// The safetensors dtype word.
    pub dtype: String,
    /// The stored shape.
    pub shape: Vec<usize>,
    /// The stored format the plan resolved for this tensor, when it states one.
    ///
    /// The bind's authority: a tensor's operand layout is derived from its format, not from the
    /// dtype word, and a tensor with no stated format binds as stored bytes.
    pub format: Option<sparkflash_model::format::StoredFormat>,
    /// The rank split the layout states for this tensor, when the execution plan claims it.
    ///
    /// A recurrent block's tensors take it ([Classification::stated]); every other tensor keeps
    /// the rule of its name.
    pub split: Option<ShardRule>,
    /// The runs a column split's rows stack, when the layout states several
    /// ([crate::shard::ShardPlan::insert_sections]); empty for one run.
    pub sections: Vec<usize>,
    /// The tile a split share rounds up to past one rank, when the layout states one
    /// ([SplitTile]); `None` keeps the even share.
    pub tile: Option<SplitTile>,
    /// The stacked tensor and run this entry reads, when it is one run of a stored tensor's
    /// first axis (an expert of Inkling's `experts.w13_weight`): the plan places a stacked
    /// tensor's runs together in run order, so one expert's slice follows the last at a uniform
    /// stride (the scaled bodies read the experts that way), where name order would put expert
    /// 10 between experts 1 and 2. `None` keeps the name's place.
    pub stacked: Option<(String, usize)>,
    /// The class the layout's row states for this tensor ([layout_class]), when the entry was
    /// built from a described checkpoint; `None` for a name-only entry.
    pub class: Option<Classification>,
}

/// The tile a tensor's split share is stated in (an expert split's `tile`).
///
/// `extent` is the split axis's length in the units the tile is stated in (an FP4 expert's
/// intermediate columns, not its packed bytes or its block scales), so one rule serves the weight
/// and its scale plane. At one rank the share is the whole axis; past one, [ShareKind] says how
/// the tile shapes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitTile {
    /// The axis the layout splits (0 for rows, 1 for columns).
    pub axis: usize,
    /// The split axis's length in the tile's units.
    pub extent: usize,
    /// The tile's width.
    pub tile: usize,
    /// How the tile shapes a share.
    pub kind: ShareKind,
}

/// How a [SplitTile] shapes a rank's share past one rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShareKind {
    /// The even share of `extent / world` rounds up to a whole tile and the rest is zero filled
    /// ([ShareFill]): an NVFP4 expert's 160 columns held as 192.
    Padded,
    /// The axis's whole tiles split as runs, the first `tiles % world` ranks one tile more
    /// ([sparkflash_model::TpPlan::split_tiles]): an FP8 expert's five 128-row blocks as
    /// 2/1/1/1 over four ranks, nothing padded.
    Run,
    /// The axis's `extent / tile` key/value heads split as heads
    /// ([sparkflash_model::TpAxis::KvHeads]): the even share where the world divides them, else
    /// the one head this rank's query heads read, `world / heads` ranks holding it alike (two
    /// heads over four ranks).
    Heads,
    /// A key/value projection's block-scale plane: `extent` blocks of `tile` projection rows
    /// over `heads` heads of `head_rows` rows, which may share a block. A rank reads the blocks
    /// its heads' rows fall in (split as [ShareKind::Heads]); a share that starts inside a block
    /// and spans past it is refused, since the base reads a share's row `i` at block
    /// `i / tile` (doc 09 D142).
    HeadBlocks {
        /// The key/value heads.
        heads: usize,
        /// The rows one head holds.
        head_rows: usize,
    },
}

/// A rank's share padded to its tile: the rows and row bytes read from the checkpoint, and the
/// rows and row bytes the rank holds, the rest zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShareFill {
    /// The rows read.
    pub rows: usize,
    /// The bytes a read row holds.
    pub row_bytes: usize,
    /// The rows held.
    pub padded_rows: usize,
    /// The bytes a held row holds.
    pub padded_row_bytes: usize,
}

impl ShareFill {
    /// The bytes the rank holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.padded_rows * self.padded_row_bytes
    }

    /// The share as the rank holds it: each read row at the head of its held row, and the rows
    /// past the read ones, zero.
    ///
    /// # Errors
    /// `raw` is not the read rows' bytes.
    pub fn pad(&self, raw: &[u8]) -> Result<Vec<u8>, String> {
        if raw.len() != self.rows * self.row_bytes {
            return Err(format!(
                "a padded share reads {} rows of {} bytes, and {} bytes were read",
                self.rows,
                self.row_bytes,
                raw.len()
            ));
        }
        let mut held = vec![0u8; self.bytes()];
        for (row, bytes) in raw.chunks_exact(self.row_bytes.max(1)).enumerate() {
            let start = row * self.padded_row_bytes;
            held[start..start + self.row_bytes].copy_from_slice(bytes);
        }
        Ok(held)
    }
}

impl HeaderEntry {
    /// Builds one entry.
    #[must_use]
    pub fn new(name: impl Into<String>, dtype: impl Into<String>, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            dtype: dtype.into(),
            shape,
            format: None,
            split: None,
            sections: Vec::new(),
            tile: None,
            stacked: None,
            class: None,
        }
    }

    /// The same entry with the class its layout row states ([layout_class]).
    #[must_use]
    pub fn with_class(mut self, class: Option<Classification>) -> Self {
        self.class = class;
        self
    }

    /// The same entry as run `run` of the stacked tensor `stored` ([Self::stacked]).
    #[must_use]
    pub fn with_stacked(mut self, stacked: Option<(String, usize)>) -> Self {
        self.stacked = stacked;
        self
    }

    /// The same entry with the tile its split share rounds up to.
    #[must_use]
    pub fn with_tile(mut self, tile: Option<SplitTile>) -> Self {
        self.tile = tile;
        self
    }

    /// The same entry with the rank split the layout states for it.
    #[must_use]
    pub fn with_split(mut self, split: Option<ShardRule>) -> Self {
        self.split = split;
        self
    }

    /// The same entry with the runs its column split's rows stack.
    #[must_use]
    pub fn with_sections(mut self, sections: Vec<usize>) -> Self {
        self.sections = sections;
        self
    }

    /// The same entry with the format the execution plan resolved for it.
    #[must_use]
    pub fn with_format(mut self, format: Option<sparkflash_model::format::StoredFormat>) -> Self {
        self.format = format;
        self
    }

    /// The stored byte length implied by the dtype and shape.
    ///
    /// # Errors
    /// [\`ShardError::Plan\`] when the dtype is unknown or a dimension is zero.
    pub fn byte_len(&self) -> Result<u64, ShardError> {
        let width = dtype_bytes(&self.dtype).ok_or_else(|| {
            ShardError::Plan(format!(
                "{}: dtype {} has no element width in this plan",
                self.name, self.dtype
            ))
        })?;
        let mut elements = 1u64;
        for dimension in &self.shape {
            if *dimension == 0 {
                return Err(ShardError::Plan(format!(
                    "{}: a zero dimension in stored shape {:?}",
                    self.name, self.shape
                )));
            }
            elements = elements.saturating_mul(*dimension as u64);
        }
        Ok(elements * width as u64)
    }
}

/// Whether an expert leaf (`w1.<leaf>`) is one of an NVFP4 convention's tensor-wide factors.
fn is_wide_leaf(leaf: &str) -> bool {
    use sparkflash_model::format::NvFp4Wide;
    let Some((matrix, factor)) = leaf.split_once('.') else {
        return false;
    };
    matches!(matrix, "w1" | "w2" | "w3" | "w13")
        && [NvFp4Wide::Folded, NvFp4Wide::Outer]
            .into_iter()
            .filter_map(NvFp4Wide::leaves)
            .any(|leaves| leaves.contains(&factor))
}

/// The class a layout row states for its tensor: the group, placement and rule the rank-file
/// plan files it by, read from the row's role, split and part, and its `paged`, `resident` and
/// `one_rank` keys, never from its name.
///
/// * `paged`: the n-gram table on disk ([ResidentGroup::EngramTable], [Placement::Disk]).
/// * `one_rank`, or a recurrent scan's own tensor (`gdn_scan`, `kda_scan`, `short_conv`) with no
///   `resident`: one rank holds it whole in that group (attention-replicated for a scan's); past
///   one rank the plan files it as attention by its split ([Classification::stated]).
/// * Otherwise the rule is the split's cut ([ShardRule::cut]) and the group the row's `resident`,
///   else its role's: attention, experts and the shared or dense MLP by the cut's axis; norm,
///   hyper, indexer, router, the n-gram side's tensors and an MTP head by role alone. The
///   embedding and LM head are vocabulary-parallel on every rank count, whatever split the row
///   states for a planner that holds them whole.
///
/// `Ok(None)` for a tower tensor (role `vision`) and a tensor in a file of its own (a drafter's
/// `file`), which the rank-file plan does not hold.
///
/// # Errors
/// [ShardError::Plan], by the tensor's name, for a group name no group has, an `expert_axis`
/// split, and a role and split that place the tensor in no group without a `resident` key.
pub fn layout_class(
    tensor: &sparkflash_model::layout::LayoutTensor,
) -> Result<Option<Classification>, ShardError> {
    use ResidentGroup as Group;
    use sparkflash_model::Part;

    if tensor.role == "vision" || tensor.file.is_some() {
        return Ok(None);
    }
    let refuse = |why: String| ShardError::Plan(format!("{}: {why}", tensor.name));
    let named = |key: &str, name: &str| {
        Group::parse(name).ok_or_else(|| refuse(format!("{key} {name:?} names no resident group")))
    };
    if tensor.paged {
        return Ok(Some(Classification::disk(Group::EngramTable)));
    }
    let one_rank = match (&tensor.one_rank, &tensor.resident) {
        (Some(name), _) => Some(named("one_rank", name)?),
        (None, None) if matches!(tensor.part, Part::GdnScan | Part::KdaScan | Part::ShortConv) => {
            Some(Group::AttentionReplicated)
        }
        (None, _) => None,
    };
    if let Some(group) = one_rank {
        return Ok(Some(Classification::stated(group)));
    }
    let rule = ShardRule::cut(tensor.split).ok_or_else(|| {
        refuse(format!(
            "its {} split cuts no share of one tensor",
            tensor.split.name()
        ))
    })?;
    if tensor.resident.is_none() && matches!(tensor.role.as_str(), "embedding" | "lm_head") {
        return Ok(Some(Classification::resident(
            Group::Embedding,
            ShardRule::Column,
        )));
    }
    let group = match (&tensor.resident, tensor.role.as_str(), rule) {
        (Some(name), _, _) => named("resident", name)?,
        (None, "norm", _) => Group::Norms,
        (None, "hyper", _) => Group::Mhc,
        (None, "indexer", _) => Group::AttentionAux,
        (None, "router", _) => Group::Router,
        (None, "ple_aux" | "ple_table", _) => Group::EngramOther,
        (None, "mtp", _) => Group::MtpHeads,
        (None, "attention", ShardRule::Replicated) => Group::AttentionReplicated,
        (None, "attention", ShardRule::Column) => Group::AttentionColumn,
        (None, "attention", ShardRule::Row) => Group::AttentionRow,
        (None, "experts", ShardRule::Column) => Group::ExpertsColumn,
        (None, "experts", ShardRule::Row) => Group::ExpertsRow,
        (None, "shared_expert" | "dense_mlp", ShardRule::Column) => Group::SharedColumn,
        (None, "shared_expert" | "dense_mlp", ShardRule::Row) => Group::SharedRow,
        (None, role, _) => {
            return Err(refuse(format!(
                "role {role:?} split {} places it in no resident group; state the row's resident",
                tensor.split.name()
            )));
        }
    };
    Ok(Some(Classification::resident(group, rule)))
}

/// Classifies one checkpoint tensor name.
///
/// # Errors
/// [\`ShardError::Plan\`] when the name is structurally unknown: a \`layers.N\`/\`mtp.N\` tail this
/// module does not describe, or a top-level tensor it has never seen.
///
/// A \`vision.*\` or \`aligner.*\` name returns \`Ok(None)\`: the reference's LLM class does not load
/// them, so planning them would be the error.
pub fn classify(name: &str) -> Result<Option<Classification>, ShardError> {
    use ResidentGroup as Group;

    let unknown = || ShardError::Plan(format!("{name}: not a tensor name the resident plan knows"));
    let classified =
        |group: Group, rule: ShardRule| Ok(Some(Classification::resident(group, rule)));

    if sparkflash_model::layout::TOWER_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
    {
        return Ok(None);
    }
    match name {
        "embed.weight" | "head.weight" => return classified(Group::Embedding, ShardRule::Column),
        "norm.weight" | "image_start" | "image_end" | "image_newline" | "embed_norm.weight" => {
            return classified(Group::SpecialTokens, ShardRule::Replicated);
        }
        // A block residual's closing query over the stack (Inkling's `head_res_query`), whole.
        "head_res_query" => return classified(Group::Mhc, ShardRule::Replicated),
        // A low-rank hyper residual's closing mixer (`hc_head_*`), whole on every rank.
        "hc_head_norm.weight" | "hc_head_down.weight" | "hc_head_up.weight" => {
            return classified(Group::Mhc, ShardRule::Replicated);
        }
        _ => {}
    }

    let tail = match name.split_once('.') {
        Some(("layers", rest)) => rest.split_once('.').map(|(_, tail)| tail),
        Some(("mtp", rest)) => rest.split_once('.').map(|(_, tail)| tail),
        _ => None,
    };
    let Some(tail) = tail else {
        return Err(unknown());
    };

    // Attention body. The routed/shared/router/mHC/norm tails are shared with the MTP layers.
    if let Some(rest) = tail.strip_prefix("attn.") {
        return match rest {
            "wq_a.weight" | "wq_a.scale" | "wkv.weight" | "wkv.scale" | "q_norm.weight"
            | "kv_norm.weight" => classified(Group::AttentionReplicated, ShardRule::Replicated),
            "wq_b.weight" | "wq_b.scale" | "wo_a.weight" | "wo_a.scale" => {
                classified(Group::AttentionColumn, ShardRule::Column)
            }
            "wo_b.weight" | "wo_b.scale" => classified(Group::AttentionRow, ShardRule::Row),
            // An absorbed block's expansion (`absorbed_mla`): its nope-key and value rows per
            // head, so a rank's heads by their output rows like the query's.
            "wkv_b.weight" | "wkv_b.scale" => classified(Group::AttentionColumn, ShardRule::Column),
            // A grouped-query block (`gqa_attention`): the query, key and value projections by
            // their output rows (a rank's heads), the output projection by its inner axis.
            "wq.weight" | "wq.scale" | "wk.weight" | "wk.scale" | "wv.weight" | "wv.scale" => {
                classified(Group::AttentionColumn, ShardRule::Column)
            }
            "wo.weight" | "wo.scale" => classified(Group::AttentionRow, ShardRule::Row),
            // A grouped-query block's per-head query and key norm gains, one head's width.
            "q_head_norm.weight" | "k_head_norm.weight" => {
                classified(Group::AttentionReplicated, ShardRule::Replicated)
            }
            // A recurrent block's tensors split as its layout states: a Gated DeltaNet's
            // (`linear_attention`) whole on every rank, Kimi Delta Attention's (`kda_scan`) by
            // heads with its low-rank `f_a`/`g_a` and output norm whole.
            "in_proj_qkv.weight" | "in_proj_qkv.scale" | "in_proj_z.weight" | "in_proj_z.scale"
            | "in_proj_b.weight" | "in_proj_b.scale" | "in_proj_a.weight" | "in_proj_a.scale"
            | "out_proj.weight" | "out_proj.scale" | "conv1d.weight" | "A_log" | "dt_bias"
            | "norm.weight" | "q_proj.weight" | "q_proj.scale" | "k_proj.weight"
            | "k_proj.scale" | "v_proj.weight" | "v_proj.scale" | "q_conv1d.weight"
            | "k_conv1d.weight" | "v_conv1d.weight" | "f_a_proj.weight" | "f_b_proj.weight"
            | "g_a_proj.weight" | "g_b_proj.weight" | "b_proj.weight" | "o_norm.weight"
            | "o_proj.weight" | "o_proj.scale" => {
                Ok(Some(Classification::stated(Group::AttentionReplicated)))
            }
            "attn_sink" => classified(Group::AttentionSink, ShardRule::Column),
            // A relative-attention block's own tensors (Inkling's `relative_attention`): the
            // relative projection, the output gate, the sinks, the clip gains, the key and value
            // short convolutions and their dynamic taps by the splits its layout states, and the
            // shared relative bank whole.
            "wr.weight" | "gate.weight" | "sink.weight" | "q_clip_gain" | "rel_clip_gain"
            | "rel_bank" | "k_conv.weight" | "v_conv.weight" | "k_conv_taps" | "v_conv_taps"
            | "k_conv_proj.weight" | "v_conv_proj.weight" => {
                Ok(Some(Classification::stated(Group::AttentionReplicated)))
            }
            other if other.starts_with("indexer.") || other.starts_with("compressor.") => {
                classified(Group::AttentionAux, ShardRule::Replicated)
            }
            _ => Err(unknown()),
        };
    }
    if tail == "attn_norm.weight" || tail == "ffn_norm.weight" || tail == "norm.weight" {
        return classified(
            if tail == "norm.weight" {
                Group::MtpHeads
            } else {
                Group::Norms
            },
            ShardRule::Replicated,
        );
    }
    if tail.starts_with("hc_attn_") || tail.starts_with("hc_ffn_") || tail.starts_with("hc_head_") {
        return classified(Group::Mhc, ShardRule::Replicated);
    }
    // A block residual's per-branch queries, the branch outputs' short convolutions and the
    // key and value inputs' norms (Inkling's), by the splits the layout states.
    if matches!(
        tail,
        "attn_res_query"
            | "ffn_res_query"
            | "attn_out_conv.weight"
            | "ffn_out_conv.weight"
            | "attn_key_input_norm.weight"
            | "attn_value_input_norm.weight"
    ) {
        return Ok(Some(Classification::stated(Group::Mhc)));
    }
    if let Some(rest) = tail.strip_prefix("engram.") {
        return match rest {
            "embed.weight" | "embed.scale" => Ok(Some(Classification::disk(Group::EngramTable))),
            "q_weight" | "k_weight" | "wkv.weight" | "wkv.scale" => {
                classified(Group::EngramOther, ShardRule::Replicated)
            }
            _ => Err(unknown()),
        };
    }
    if let Some(rest) = tail.strip_prefix("ffn.experts.") {
        let Some((_, leaf)) = rest.split_once('.') else {
            return Err(unknown());
        };
        return match leaf {
            // The gate and up projections by their output rows, stored apart or as one
            // interleaved `w13` (a rank's even share keeps each gate row beside its up row).
            "w1.weight" | "w1.scale" | "w3.weight" | "w3.scale" | "w13.weight" | "w13.scale" => {
                classified(Group::ExpertsColumn, ShardRule::Column)
            }
            "w2.weight" | "w2.scale" => classified(Group::ExpertsRow, ShardRule::Row),
            // An NVFP4 convention's two tensor-wide factors beside a matrix: one f32 each, the
            // whole matrix's, so every rank holds them whole.
            other if is_wide_leaf(other) => classified(
                if other.starts_with("w2.") {
                    Group::ExpertsRow
                } else {
                    Group::ExpertsColumn
                },
                ShardRule::Replicated,
            ),
            _ => Err(unknown()),
        };
    }
    if let Some(rest) = tail.strip_prefix("ffn.shared_experts.") {
        return match rest {
            "w1.weight" | "w1.scale" | "w3.weight" | "w3.scale" => {
                classified(Group::SharedColumn, ShardRule::Column)
            }
            "w2.weight" | "w2.scale" => classified(Group::SharedRow, ShardRule::Row),
            _ => Err(unknown()),
        };
    }
    // A dense-FFN block's one gated MLP (first_k_dense_replace): the shared expert's split, the
    // gate and up projections by their output rows and the down projection by its inner axis.
    if let Some(rest) = tail.strip_prefix("ffn.") {
        match rest {
            "w1.weight" | "w1.scale" | "w3.weight" | "w3.scale" => {
                return classified(Group::SharedColumn, ShardRule::Column);
            }
            "w2.weight" | "w2.scale" => return classified(Group::SharedRow, ShardRule::Row),
            _ => {}
        }
    }
    // A per-layer n-gram embedding (PLE): its sharded table stays on NVMe and is paged like
    // the Engram table; its projections, norms, convolution, hash constants and scale are whole.
    if let Some(rest) = tail.strip_prefix("ple.") {
        if rest.starts_with("table.shard_") && rest.ends_with(".weight") {
            return Ok(Some(Classification::disk(Group::EngramTable)));
        }
        return match rest {
            "table.scale" | "key_proj.weight" | "value_proj.weight" | "conv1d.weight"
            | "norm_conv.weight" | "norm_key.weight" | "norm_query.weight" | "head_offsets"
            | "head_sizes" | "multipliers" => classified(Group::EngramOther, ShardRule::Replicated),
            _ => Err(unknown()),
        };
    }
    // The shared expert's sigmoid gate, one row.
    if tail == "ffn.shared_gate.weight" {
        return classified(Group::Router, ShardRule::Replicated);
    }
    if let Some(rest) = tail.strip_prefix("ffn.gate.") {
        return match rest {
            "weight" | "bias" | "bias_vl" => classified(Group::Router, ShardRule::Replicated),
            _ => Err(unknown()),
        };
    }
    match tail {
        "main_proj.weight"
        | "main_proj.scale"
        | "main_norm.weight"
        | "markov_head.embed.weight"
        | "markov_head.head.weight"
        | "confidence_head.proj.weight"
        // A next-token module's input pair (`eh_proj` over the two normed halves).
        | "eh_proj.weight"
        | "eh_proj.scale"
        // A next-token module whose input pair is two projections (`e_proj` over the normed
        // embedding, `h_proj` over the normed hidden) rather than one over the concatenation.
        | "e_proj.weight"
        | "h_proj.weight"
        | "enorm.weight"
        | "hnorm.weight" => classified(Group::MtpHeads, ShardRule::Replicated),
        _ => Err(unknown()),
    }
}

/// One planned tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidentShard {
    /// The checkpoint name.
    pub name: String,
    /// The design group.
    pub group: ResidentGroup,
    /// Where the tensor lives.
    pub placement: Placement,
    /// The sharding rule, or \`None\` for a disk-only tensor.
    pub rule: Option<ShardRule>,
    /// The safetensors dtype word.
    pub dtype: String,
    /// The stored format the plan resolved for this tensor, when it states one.
    pub format: Option<sparkflash_model::format::StoredFormat>,
    /// The stored shape.
    pub stored_shape: Vec<usize>,
    /// The stored byte length.
    pub stored_bytes: u64,
    /// The bytes this rank reads for a resident tensor, or 0 for disk.
    pub shard_bytes: u64,
    /// This rank's slice shape, or empty for disk.
    pub shard_shape: Vec<usize>,
    /// The number of byte ranges the read issues, or 0 for disk.
    pub ranges: usize,
    /// The runs a column split's rows stack, a rank reading its share of each; empty for one.
    pub sections: Vec<usize>,
    /// The zero fill a tiled share holds past the rows it reads ([SplitTile]); `None` when the
    /// rank holds what it reads. `shard_shape` is the held shape, `shard_bytes` the read bytes.
    pub fill: Option<ShareFill>,
    /// The run of whole tiles a [ShareKind::Run] share reads, as `(first, count)` rows (a column
    /// split) or columns (a row split); `None` for the even share.
    pub run: Option<(usize, usize)>,
}

/// The device operand layout a planned weight offers a computed kernel.
///
/// Derived from the plan record alone - dtype, group and shard shape - never from a pointer or an
/// arena byte count, so a census that reads it cannot disagree with the plan silently. It is the
/// same predicate the arena upload and the attention bind use (`crate::arena::b12x_layout`),
/// exposed as a named value so a forward loop can state which layout it expects per tensor and
/// refuse a bind that disagrees instead of guessing from pointer arithmetic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OperandLayout {
    /// FP8 E4M3 codes in B12x 32x32 micro-tiles plus the `[ceil(cols/32)][ceil(inner/32)]` ue8m0
    /// scale grid: two distinct buffers, the pair a B12x-weight GEMM binds.
    B12x {
        /// Output rows (the kernel's `cols`; the checkpoint's first stored dimension).
        cols: usize,
        /// Reduction width (the kernel's `inner`; the checkpoint's second stored dimension).
        inner: usize,
        /// The values one scale covers along each axis, from the stored format.
        block: usize,
        /// The tiled weight bytes, padding included (`mxfp8_ref::b12x_buffer_bytes`).
        weight_bytes: u64,
        /// The scale-grid bytes (`ceil(cols/32) * ceil(inner/32)`).
        scale_bytes: u64,
    },
    /// Bytes read as stored: no B12x tiling and no scale grid (a host seam, an FP4 expert matrix,
    /// or a stored-dtype weight that only a stored kernel may read).
    Stored {
        /// The safetensors dtype word the plan carries.
        dtype: String,
        /// The bytes this rank's slice holds.
        bytes: u64,
    },
}

impl ResidentShard {
    /// The device operand layout this planned tensor offers, from the plan record only.
    #[must_use]
    pub fn operand_layout(&self) -> OperandLayout {
        use crate::arena::b12x_layout;
        match b12x_layout(self) {
            Some((cols, inner, block)) => OperandLayout::B12x {
                cols,
                inner,
                block,
                weight_bytes: sparkflash_kernels::mxfp8_ref::b12x_buffer_bytes(cols, inner) as u64,
                scale_bytes: (cols.div_ceil(block) * inner.div_ceil(block)) as u64,
            },
            // A padded share is held with its fill.
            None => OperandLayout::Stored {
                dtype: self.dtype.clone(),
                bytes: self
                    .fill
                    .map_or(self.shard_bytes, |fill| fill.bytes() as u64),
            },
        }
    }
}

impl OperandLayout {
    /// Whether this is the B12x pair (`true`) or stored bytes (`false`).
    #[must_use]
    pub fn is_b12x(&self) -> bool {
        matches!(self, Self::B12x { .. })
    }

    /// The layout name, for evidence and log lines.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::B12x { .. } => "b12x",
            Self::Stored { .. } => "stored",
        }
    }
}

/// One group's totals, in evidence order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupTotals {
    /// The group.
    pub group: ResidentGroup,
    /// How many tensors the group holds.
    pub tensors: usize,
    /// The placement every tensor in the group shares.
    pub placement: Placement,
    /// The rule every tensor in the group shares, or \`None\` for disk.
    pub rule: Option<ShardRule>,
    /// This rank's resident bytes in the group (0 for disk).
    pub shard_bytes: u64,
    /// The stored bytes the group accounts for (the disk figure for the Engram tables).
    pub stored_bytes: u64,
    /// The byte ranges the group's read issues.
    pub ranges: usize,
}

/// Compares a planned operand layout with a bind's observed pointer pair and names the tensor
/// when they disagree, before anything launches.
///
/// This is the census half of the four-rank operand path: the arena bind reports the two device
/// pointers it bound per weight, and the forward refuses a tensor whose pair cannot be the planned
/// layout. B12x needs two live and distinct buffers (the tiled codes and the scale grid), and so
/// does a scaled stored class (its codes and its stored scale plane); an unscaled stored tensor
/// repeats its one pointer in the scale slot. A null pointer, a shared pointer for a B12x
/// operand, or a distinct pointer for a stored tensor is a reported refusal carrying the tensor
/// name, never a launch.
///
/// # Errors
/// The refusal string names the tensor, the planned layout and the observed pair.
pub fn check_operand_bind(
    shard: &ResidentShard,
    weight_pointer: u64,
    scale_pointer: u64,
) -> Result<OperandLayout, String> {
    let layout = shard.operand_layout();
    match &layout {
        OperandLayout::B12x { .. } => {
            if weight_pointer == 0 || scale_pointer == 0 {
                return Err(format!(
                    "{}: plan says {} but the bind left a null pointer (weight {weight_pointer:#x}, scale {scale_pointer:#x}); refusing to launch",
                    shard.name,
                    layout.as_str()
                ));
            }
            if weight_pointer == scale_pointer {
                return Err(format!(
                    "{}: plan says {} (two buffers) but weight and scale bound the same pointer {weight_pointer:#x}; refusing to launch",
                    shard.name,
                    layout.as_str()
                ));
            }
        }
        OperandLayout::Stored { .. } => {
            if weight_pointer == 0 {
                return Err(format!(
                    "{}: plan says {} but the bind left a null weight pointer; refusing to launch",
                    shard.name,
                    layout.as_str()
                ));
            }
            // A scaled stored class keeps its scale plane as stored, its own buffer beside the
            // codes; an unscaled tensor has none and repeats its one pointer.
            let scaled = shard.format.is_some_and(|format| !format.is_unscaled());
            if scaled && (scale_pointer == 0 || scale_pointer == weight_pointer) {
                return Err(format!(
                    "{}: plan says {} with a stored scale plane but the bind gave scale {scale_pointer:#x} (weight {weight_pointer:#x}); refusing to launch",
                    shard.name,
                    layout.as_str()
                ));
            }
            if !scaled && scale_pointer != 0 && scale_pointer != weight_pointer {
                return Err(format!(
                    "{}: plan says {} but the bind returned a distinct scale pointer {scale_pointer:#x} (weight {weight_pointer:#x}); refusing to launch",
                    shard.name,
                    layout.as_str()
                ));
            }
        }
    }
    Ok(layout)
}

/// The full per-rank resident plan.
#[derive(Debug, Clone)]
pub struct ResidentPlan {
    tp: sparkflash_model::TpPlan,
    shards: Vec<ResidentShard>,
}

impl ResidentPlan {
    /// Plans one rank from tensor headers.
    ///
    /// # Errors
    /// [\`ShardError::Plan\`] for an impossible rank/world, a duplicate name, an unknown name, an
    /// unknown dtype, or a shape that does not divide by the world size.
    pub fn plan(
        rank: usize,
        world: usize,
        entries: impl IntoIterator<Item = HeaderEntry>,
    ) -> Result<Self, ShardError> {
        let tp = sparkflash_model::TpPlan::new(world, rank)
            .map_err(|error| ShardError::Plan(error.to_string()))?;
        Self::plan_with_tp(tp, entries)
    }

    /// [Self::plan] from the shared tensor-parallel plan.
    ///
    /// The resident plan takes its rank and world from [sparkflash_model::TpPlan], the same object
    /// the execution plan and the boot resolver use, rather than a second pair of integers.
    ///
    /// # Errors
    /// As [Self::plan].
    pub fn plan_with_tp(
        tp: sparkflash_model::TpPlan,
        entries: impl IntoIterator<Item = HeaderEntry>,
    ) -> Result<Self, ShardError> {
        let entries: Vec<HeaderEntry> = entries.into_iter().collect();
        let names: std::collections::BTreeSet<&str> =
            entries.iter().map(|entry| entry.name.as_str()).collect();
        let mut packed_escapes = std::collections::BTreeSet::new();
        let mut logical = Vec::with_capacity(entries.len());
        for entry in &entries {
            let has_escape = crate::shard::PackedWeight::escape_name(&entry.name)
                .is_some_and(|escape| names.contains(escape.as_str()));
            let Some(packed) = crate::shard::PackedWeight::of(
                &entry.dtype,
                &entry.shape,
                &entry.name,
                has_escape,
            )?
            else {
                logical.push(entry.clone());
                continue;
            };
            // A packed weight is planned as the BF16 rows it stands for: the slice a rank holds
            // and the bytes it uploads are those rows', and its escape list is read with it.
            if let Some(format) = entry.format
                && format.layout() != sparkflash_model::format::FormatLayout::Packed
            {
                return Err(ShardError::Plan(format!(
                    "{}: the checkpoint stores it packed (its escape list {} beside it), but the plan reads it as {}",
                    entry.name,
                    packed.escape,
                    format.name()
                )));
            }
            packed_escapes.insert(packed.escape.clone());
            logical.push(HeaderEntry {
                dtype: "BF16".to_owned(),
                shape: packed.shape(),
                ..entry.clone()
            });
        }
        let mut shards = Vec::new();
        // Each shard's place: its name, or a stacked tensor's run beside its other runs.
        let mut places: Vec<(String, usize)> = Vec::new();
        for entry in logical {
            if packed_escapes.contains(&entry.name) {
                continue;
            }
            if entry.name.ends_with(".escape") {
                return Err(ShardError::Plan(format!(
                    "{}: an escape list with no packed weight beside it",
                    entry.name
                )));
            }
            let Some(mut classification) = classify(&entry.name)? else {
                continue;
            };
            if classification.stated && tp.world() > 1 {
                let rule = entry.split.ok_or_else(|| {
                    ShardError::Plan(format!(
                        "{}: a recurrent block's tensor splits as its layout states, and the plan states no split for it at TP{}",
                        entry.name,
                        tp.world()
                    ))
                })?;
                classification.rule = Some(rule);
                classification.group = match rule {
                    ShardRule::Replicated => ResidentGroup::AttentionReplicated,
                    ShardRule::Column => ResidentGroup::AttentionColumn,
                    ShardRule::Row => ResidentGroup::AttentionRow,
                };
            }
            // A slot the name classifies keeps the name's split: a layout's stated split there
            // is description, and the consumers bind the name rule's shares (DeepSeek's
            // attention sinks and scale planes state "whole" and are cut by heads). Qwen's MTP
            // stage splits as a language layer does (doc 09 D1), so its layout states the same.
            let stored_bytes = entry.byte_len()?;
            // Stated runs cut a column split one at a time; one rank holds every run whole.
            let sections = match classification.rule {
                Some(ShardRule::Column) if tp.world() > 1 => entry.sections.clone(),
                _ if entry.sections.is_empty() || tp.world() == 1 => Vec::new(),
                other => {
                    return Err(ShardError::Plan(format!(
                        "{}: the layout cuts its rows into runs {:?}, which only a column split \
                         takes, and the plan splits it {other:?}",
                        entry.name, entry.sections
                    )));
                }
            };
            // A tiled share past one rank: a run of whole tiles is its own geometry (the even
            // split would refuse five tiles over four ranks); a padded one widens the even share.
            let tiled = match (entry.tile, classification.rule) {
                (Some(tile), Some(rule @ (ShardRule::Column | ShardRule::Row)))
                    if tp.world() > 1 && classification.placement == Placement::Resident =>
                {
                    Some((tile, rule))
                }
                _ => None,
            };
            let run = match tiled {
                Some((tile, rule)) if tile.kind == ShareKind::Run => {
                    if !sections.is_empty() {
                        return Err(ShardError::Plan(format!(
                            "{}: the layout states both a tile run and row runs {sections:?}",
                            entry.name
                        )));
                    }
                    Some(tile_run(tp, &entry.name, (rule, tile), &entry.shape)?)
                }
                Some((tile, rule))
                    if matches!(tile.kind, ShareKind::Heads | ShareKind::HeadBlocks { .. }) =>
                {
                    if !sections.is_empty() {
                        return Err(ShardError::Plan(format!(
                            "{}: the layout states both key/value heads and row runs {sections:?}",
                            entry.name
                        )));
                    }
                    heads_run(tp, &entry.name, (rule, tile), &entry.shape)?
                }
                _ => None,
            };
            let (shard_bytes, mut shard_shape, ranges) = match (classification.rule, run) {
                (None, _) => (0, Vec::new(), 0),
                (Some(rule), Some(run)) => {
                    let mut plan = crate::shard::ShardPlan::from_tp_plan(tp)?;
                    plan.insert(entry.name.clone(), rule);
                    plan.insert_run(entry.name.clone(), Some(run));
                    let (bytes, ranges) =
                        plan.share_geometry(&entry.name, rule, &entry.shape, stored_bytes)?;
                    let mut shape = entry.shape.clone();
                    shape[usize::from(rule == ShardRule::Row)] = run.1;
                    (bytes, shape, ranges)
                }
                (Some(rule), None) => {
                    let (bytes, ranges, shape) = slice_geometry(
                        tp,
                        &entry.name,
                        (rule, &sections),
                        &entry.shape,
                        stored_bytes,
                    )?;
                    (bytes, shape, ranges)
                }
            };
            let fill = match tiled {
                Some((tile, rule)) if tile.kind == ShareKind::Padded => share_fill(
                    tp.world(),
                    &entry.name,
                    (rule, tile),
                    &entry.shape,
                    (shard_bytes, &mut shard_shape),
                )?,
                _ => None,
            };
            places.push(
                entry
                    .stacked
                    .clone()
                    .unwrap_or_else(|| (entry.name.clone(), 0)),
            );
            shards.push(ResidentShard {
                name: entry.name,
                group: classification.group,
                placement: classification.placement,
                rule: classification.rule,
                format: entry.format,
                dtype: entry.dtype,
                stored_shape: entry.shape,
                stored_bytes,
                shard_bytes,
                shard_shape,
                ranges,
                sections,
                fill,
                run,
            });
        }
        let mut placed: Vec<((String, usize), ResidentShard)> =
            places.into_iter().zip(shards).collect();
        placed.sort_by(|(left_place, left), (right_place, right)| {
            left_place
                .cmp(right_place)
                .then_with(|| left.name.cmp(&right.name))
        });
        let shards: Vec<ResidentShard> = placed.into_iter().map(|(_, shard)| shard).collect();
        let mut names: Vec<&str> = shards.iter().map(|shard| shard.name.as_str()).collect();
        names.sort_unstable();
        if let Some(pair) = names.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(ShardError::Plan(format!(
                "{} was planned twice; the checkpoint index names each tensor once",
                pair[0]
            )));
        }
        Ok(Self { tp, shards })
    }

    /// The shared tensor-parallel plan this resident plan follows.
    #[must_use]
    pub const fn tp(&self) -> sparkflash_model::TpPlan {
        self.tp
    }

    /// This plan's rank.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.tp.rank()
    }

    /// This plan's world size.
    #[must_use]
    pub fn world(&self) -> usize {
        self.tp.world()
    }

    /// The planned tensors, in name order.
    #[must_use]
    pub fn shards(&self) -> &[ResidentShard] {
        &self.shards
    }

    /// The device operand layout of one planned tensor, by name, from the plan record alone.
    ///
    /// `None` when the plan does not carry the name (a host seam or a tensor this rank does not
    /// serve); a caller must refuse that, not guess.
    #[must_use]
    pub fn operand_layout(&self, name: &str) -> Option<OperandLayout> {
        self.shards
            .iter()
            .find(|shard| shard.name == name)
            .map(ResidentShard::operand_layout)
    }

    /// The bytes this rank reads into device memory.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.shards
            .iter()
            .filter(|shard| shard.placement == Placement::Resident)
            .map(|shard| shard.shard_bytes)
            .sum()
    }

    /// The bytes the plan keeps on NVMe (the Engram tables).
    #[must_use]
    pub fn disk_bytes(&self) -> u64 {
        self.shards
            .iter()
            .filter(|shard| shard.placement == Placement::Disk)
            .map(|shard| shard.stored_bytes)
            .sum()
    }

    /// The number of resident tensors.
    #[must_use]
    pub fn resident_tensors(&self) -> usize {
        self.shards
            .iter()
            .filter(|shard| shard.placement == Placement::Resident)
            .count()
    }

    /// The number of disk tensors.
    #[must_use]
    pub fn disk_tensors(&self) -> usize {
        self.shards
            .iter()
            .filter(|shard| shard.placement == Placement::Disk)
            .count()
    }

    /// The byte ranges the resident read issues.
    #[must_use]
    pub fn ranges(&self) -> usize {
        self.shards.iter().map(|shard| shard.ranges).sum()
    }

    /// Per-group totals in group-name order.
    #[must_use]
    pub fn groups(&self) -> Vec<GroupTotals> {
        let mut totals: BTreeMap<&'static str, GroupTotals> = BTreeMap::new();
        for shard in &self.shards {
            let entry = totals
                .entry(shard.group.as_str())
                .or_insert_with(|| GroupTotals {
                    group: shard.group,
                    tensors: 0,
                    placement: shard.placement,
                    rule: shard.rule,
                    shard_bytes: 0,
                    stored_bytes: 0,
                    ranges: 0,
                });
            entry.tensors += 1;
            entry.shard_bytes += shard.shard_bytes;
            entry.stored_bytes += shard.stored_bytes;
            entry.ranges += shard.ranges;
        }
        totals.into_values().collect()
    }

    /// A stable hash of the plan's tensor names and rules, for cross-rank evidence comparison.
    ///
    /// Every rank must plan the same set of names with the same rules; only the slice offsets
    /// differ. Two ranks whose hashes differ have drifted apart before a byte was read.
    #[must_use]
    pub fn plan_hash(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for shard in &self.shards {
            for byte in shard.name.as_bytes() {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            hash ^= shard.rule.map_or(0u64, |rule| match rule {
                ShardRule::Replicated => 1,
                ShardRule::Column => 2,
                ShardRule::Row => 3,
            });
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            for run in &shard.sections {
                hash ^= *run as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            // A padded share holds other bytes than an even one; an unpadded plan hashes as
            // before.
            if let Some(fill) = shard.fill {
                for word in [fill.padded_rows, fill.padded_row_bytes] {
                    hash ^= word as u64;
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            // So does a tile run, by its presence: its `(first, count)` is this rank's slice of
            // the split (five tiles are 2/1/1/1 over four ranks), which the hash never covers.
            if shard.run.is_some() {
                hash ^= 0x52_55_4e;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    /// The verified read-in-place plan for the resident subset.
    ///
    /// # Errors
    /// [\`ShardError::Plan\`] if a resident tensor somehow has no rule.
    pub fn shard_plan(&self) -> Result<ShardPlan, ShardError> {
        let mut plan = ShardPlan::from_tp_plan(self.tp)?;
        for shard in &self.shards {
            if shard.placement != Placement::Resident {
                continue;
            }
            let rule = shard.rule.ok_or_else(|| {
                ShardError::Plan(format!("{}: resident tensor without a rule", shard.name))
            })?;
            plan.insert(shard.name.clone(), rule);
            plan.insert_sections(shard.name.clone(), shard.sections.clone());
            plan.insert_run(shard.name.clone(), shard.run);
        }
        Ok(plan)
    }

    /// Reads this rank's resident slices in place and hashes them.
    ///
    /// The read is [\`ShardPlan::read_all\`], so the range arithmetic and the per-tensor header
    /// verification are the ones already checked by the S5.1 stage.
    ///
    /// # Errors
    /// [\`ShardError\`] when the plan cannot be built, a header disagrees, or the checkpoint read
    /// fails.
    pub fn read_all(&self, source: &SafeTensorsSource) -> Result<ReadEvidence, ShardError> {
        let slices = self.shard_plan()?.read_all(source)?;
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut bytes = 0u64;
        for slice in &slices {
            bytes += slice.bytes.len() as u64;
            for byte in &slice.bytes {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        Ok(ReadEvidence {
            tensors: slices.len(),
            bytes,
            hash,
        })
    }
}

/// What an in-place read measured: the bytes and a content hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadEvidence {
    /// How many tensors were read.
    pub tensors: usize,
    /// How many bytes were read.
    pub bytes: u64,
    /// The FNV-1a 64 hash of the bytes, in name order.
    pub hash: u64,
}

/// The rows a stored shape holds: its first dimension, and one for a rank-0 tensor (a scalar is
/// one row of one element, as an NVFP4 convention's tensor-wide factors are stored).
pub(crate) fn scalar_rows(stored_shape: &[usize]) -> u64 {
    if stored_shape.is_empty() {
        1
    } else {
        stored_shape[0] as u64
    }
}

/// The run of whole tiles a [ShareKind::Run] share reads, as `(first, count)` in the tensor's own
/// units along its split axis: [sparkflash_model::TpPlan::split_tiles] over the stated extent,
/// scaled to the stored axis (a block scale's tile of one covers one of its own rows).
fn tile_run(
    tp: sparkflash_model::TpPlan,
    name: &str,
    (rule, tile): (ShardRule, SplitTile),
    stored_shape: &[usize],
) -> Result<(usize, usize), ShardError> {
    let axis = usize::from(rule == ShardRule::Row);
    let refuse = |why: String| ShardError::Plan(format!("{name}: {why}"));
    if axis != tile.axis {
        return Err(refuse(format!(
            "the layout runs its tiles along axis {} and the plan splits it {rule:?}",
            tile.axis
        )));
    }
    let Some(&length) = stored_shape.get(axis) else {
        return Err(refuse(format!(
            "a tile run splits axis {axis}, and the tensor is stored {stored_shape:?}"
        )));
    };
    if length == 0 || !tile.extent.is_multiple_of(length) {
        return Err(refuse(format!(
            "its {length}-long split axis does not stand for the {} the tile {} is stated over",
            tile.extent, tile.tile
        )));
    }
    let per = tile.extent / length;
    let split = tp
        .split_tiles(
            tile.extent,
            tile.tile,
            sparkflash_model::TpAxis::Intermediate,
        )
        .map_err(|error| refuse(format!("its tile run: {error}")))?;
    if !split.offset.is_multiple_of(per) || !split.per_rank.is_multiple_of(per) {
        return Err(refuse(format!(
            "a run of {} units from {} is not whole {per}-unit elements",
            split.per_rank, split.offset
        )));
    }
    Ok((split.offset / per, split.per_rank / per))
}

/// A key/value split's run: `extent / tile` whole heads split as
/// [sparkflash_model::TpAxis::KvHeads]. A head count the world divides is the even column split's
/// own share and states no run (its bytes and plan hash are the even split's); a count under the
/// world is the one head this rank's query heads read, as `(first, count)` rows.
fn heads_run(
    tp: sparkflash_model::TpPlan,
    name: &str,
    (rule, tile): (ShardRule, SplitTile),
    stored_shape: &[usize],
) -> Result<Option<(usize, usize)>, ShardError> {
    let refuse = |why: String| ShardError::Plan(format!("{name}: {why}"));
    if rule != ShardRule::Column || tile.axis != 0 {
        return Err(refuse(format!(
            "its rows split by key/value heads, and the plan splits it {rule:?} on axis {}",
            tile.axis
        )));
    }
    if let ShareKind::HeadBlocks { heads, head_rows } = tile.kind {
        return head_blocks_run(tp, name, tile, (heads, head_rows), stored_shape);
    }
    if stored_shape.first() != Some(&tile.extent)
        || tile.tile == 0
        || !tile.extent.is_multiple_of(tile.tile)
    {
        return Err(refuse(format!(
            "its {:?} rows are not whole {}-row key/value heads of {}",
            stored_shape.first(),
            tile.tile,
            tile.extent
        )));
    }
    let split = tp
        .split(
            tile.extent / tile.tile,
            sparkflash_model::TpAxis::KvHeads,
            1,
        )
        .map_err(|error| refuse(format!("its key/value heads: {error}")))?;
    Ok(split
        .is_shared()
        .then(|| (split.offset * tile.tile, split.per_rank * tile.tile)))
}

/// A key/value block-scale plane's run ([ShareKind::HeadBlocks]): the blocks this rank's heads'
/// rows fall in. The even column split's own share states no run, so its bytes and plan hash are
/// the even split's.
fn head_blocks_run(
    tp: sparkflash_model::TpPlan,
    name: &str,
    tile: SplitTile,
    (heads, head_rows): (usize, usize),
    stored_shape: &[usize],
) -> Result<Option<(usize, usize)>, ShardError> {
    let refuse = |why: String| ShardError::Plan(format!("{name}: {why}"));
    let block = tile.tile;
    if block == 0
        || heads == 0
        || head_rows == 0
        || (heads * head_rows).div_ceil(block) != tile.extent
        || stored_shape.first() != Some(&tile.extent)
    {
        return Err(refuse(format!(
            "its {:?} rows are not the {}-row blocks of {heads} key/value heads of {head_rows} \
             rows",
            stored_shape.first(),
            block
        )));
    }
    let split = tp
        .split(heads, sparkflash_model::TpAxis::KvHeads, 1)
        .map_err(|error| refuse(format!("its key/value heads: {error}")))?;
    let start = split.offset * head_rows;
    let end = start + split.per_rank * head_rows;
    let (first, last) = (start / block, (end - 1) / block);
    if !start.is_multiple_of(block) && first != last {
        return Err(refuse(format!(
            "rank {}'s key/value rows {start}..{end} start inside a {block}-row block and run \
             past it, so the share's own rows would not read their blocks in place",
            tp.rank()
        )));
    }
    let run = (first, last + 1 - first);
    let world = tp.world();
    let even = tile.extent.is_multiple_of(world)
        && run == (tp.rank() * tile.extent / world, tile.extent / world);
    Ok((!even).then_some(run))
}

/// The zero fill a tiled share holds: the even share of `extent / world` tile units rounds up to
/// a whole tile, and the split axis's held length is that many units in the tensor's own (a packed
/// byte holds two FP4 values, a block scale covers sixteen). `shard_shape` becomes the held
/// shape; `None` when the even share is already whole tiles.
fn share_fill(
    world: usize,
    name: &str,
    (rule, tile): (ShardRule, SplitTile),
    stored_shape: &[usize],
    (shard_bytes, shard_shape): (u64, &mut [usize]),
) -> Result<Option<ShareFill>, ShardError> {
    let axis = usize::from(rule == ShardRule::Row);
    let refuse = |why: String| ShardError::Plan(format!("{name}: {why}"));
    if axis != tile.axis {
        return Err(refuse(format!(
            "the layout tiles its axis {} and the plan splits it {rule:?}",
            tile.axis
        )));
    }
    let (Some(&length), Some(&share)) = (stored_shape.get(axis), shard_shape.get(axis)) else {
        return Err(refuse(format!(
            "a tiled share splits axis {axis}, and the tensor is stored {stored_shape:?}"
        )));
    };
    if tile.tile == 0 || length == 0 || !tile.extent.is_multiple_of(length) {
        return Err(refuse(format!(
            "its {length}-long split axis does not stand for the {} the tile {} is stated over",
            tile.extent, tile.tile
        )));
    }
    let per = tile.extent / length;
    if !tile.extent.is_multiple_of(world) || !(tile.extent / world).is_multiple_of(per) {
        return Err(refuse(format!(
            "{} tile units do not split evenly over {world} ranks in steps of {per}",
            tile.extent
        )));
    }
    let held_units = (tile.extent / world).next_multiple_of(tile.tile);
    if !held_units.is_multiple_of(per) {
        return Err(refuse(format!(
            "a {held_units}-unit share is not whole {per}-unit elements"
        )));
    }
    let held = held_units / per;
    if held == share {
        return Ok(None);
    }
    let rows = scalar_rows(stored_shape);
    let read_rows = if axis == 0 { share as u64 } else { rows };
    if read_rows == 0 || !shard_bytes.is_multiple_of(read_rows) {
        return Err(refuse(format!(
            "{shard_bytes} read bytes do not divide into {read_rows} rows"
        )));
    }
    let row_bytes = usize::try_from(shard_bytes / read_rows).unwrap_or(usize::MAX);
    let read_rows = usize::try_from(read_rows).unwrap_or(usize::MAX);
    let fill = if axis == 0 {
        ShareFill {
            rows: read_rows,
            row_bytes,
            padded_rows: held,
            padded_row_bytes: row_bytes,
        }
    } else {
        if !(row_bytes * held).is_multiple_of(share) {
            return Err(refuse(format!(
                "{row_bytes} bytes for {share} columns do not widen to {held}"
            )));
        }
        ShareFill {
            rows: read_rows,
            row_bytes,
            padded_rows: read_rows,
            padded_row_bytes: row_bytes * held / share,
        }
    };
    shard_shape[axis] = held;
    Ok(Some(fill))
}

/// Shape and byte arithmetic for one slice, mirroring [\`ShardPlan\`](crate::shard::ShardPlan).
///
/// Kept here because the header-only plan must compute the same numbers without a
/// [\`SafeTensorsSource\`](sparkflash_engine::safetensors::SafeTensorsSource); the cross-check test
/// compares this arithmetic against \`ShardPlan::verify\` on the same synthetic container so the two
/// cannot drift.
fn slice_geometry(
    tp: sparkflash_model::TpPlan,
    name: &str,
    (rule, sections): (ShardRule, &[usize]),
    stored_shape: &[usize],
    stored_bytes: u64,
) -> Result<(u64, usize, Vec<usize>), ShardError> {
    let world = tp.world();
    let rows = scalar_rows(stored_shape);
    if rows == 0 || !stored_bytes.is_multiple_of(rows) {
        return Err(ShardError::Plan(format!(
            "{name}: {stored_bytes} stored bytes do not divide into {rows} rows"
        )));
    }
    let row_bytes = stored_bytes / rows;
    let mut shard_shape = stored_shape.to_vec();
    match rule {
        ShardRule::Replicated => Ok((stored_bytes, 1, shard_shape)),
        ShardRule::Column => {
            let split = tp
                .split(
                    usize::try_from(rows).unwrap_or(usize::MAX),
                    sparkflash_model::TpAxis::Tensor,
                    1,
                )
                .map_err(|error| ShardError::Plan(format!("{name}: {error}")))?;
            if !sections.is_empty() {
                if sections.iter().sum::<usize>() as u64 != rows {
                    return Err(ShardError::Plan(format!(
                        "{name}: sections {sections:?} do not add up to {rows} stored rows"
                    )));
                }
                for run in sections {
                    tp.split(*run, sparkflash_model::TpAxis::Tensor, 1)
                        .map_err(|error| ShardError::Plan(format!("{name}: a section: {error}")))?;
                }
            }
            shard_shape[0] = split.per_rank;
            Ok((
                row_bytes * split.per_rank as u64,
                sections.len().max(1),
                shard_shape,
            ))
        }
        ShardRule::Row => {
            if stored_shape.len() != 2 {
                return Err(ShardError::Plan(format!(
                    "{name}: a row-parallel tensor must be stored two-dimensional, stored shape {stored_shape:?}"
                )));
            }
            let split = tp
                .split(stored_shape[1], sparkflash_model::TpAxis::Tensor, 1)
                .map_err(|error| ShardError::Plan(format!("{name}: {error}")))?;
            if !row_bytes.is_multiple_of(world as u64) {
                return Err(ShardError::Plan(format!(
                    "{name}: {row_bytes} bytes per row do not divide into {world} ranks"
                )));
            }
            shard_shape[1] = split.per_rank;
            Ok((
                row_bytes / world as u64 * rows,
                usize::try_from(rows).unwrap_or(usize::MAX),
                shard_shape,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    /// The released configurations the repository carries, one per shipped layout the rank-file
    /// plan serves (Dory's layout is its own crate's).
    fn released_architectures() -> Vec<(&'static str, sparkflash_model::Architecture)> {
        use sparkflash_model::Architecture;
        let parse = |text: &str| Architecture::from_json(text).expect("a released config");
        let mut inkling = parse(include_str!(
            "../../../models/configs/inkling2_small.hf.json"
        ));
        let quant: serde_json::Value = serde_json::from_str(include_str!(
            "../../../models/configs/inkling2_small.hf_quant.json"
        ))
        .expect("Inkling's quantization document");
        inkling
            .apply_quant_config(&quant)
            .expect("Inkling's per-layer formats");
        vec![
            (
                "deepseek-v41",
                parse(include_str!(
                    "../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json"
                )),
            ),
            (
                "glm5-next",
                parse(include_str!("../../../models/configs/glm53_flash.hf.json")),
            ),
            ("inkling2", inkling),
            (
                "qwen36",
                parse(include_str!(
                    "../../sparkflash-model/config/qwen36_flash_35b_a3b_fp8.hf.json"
                )),
            ),
            (
                "qwen38-fp8",
                parse(include_str!(
                    "../../../models/configs/qwen38_flash_next_fp8.hf.json"
                )),
            ),
            (
                "qwen38",
                parse(include_str!(
                    "../../../models/configs/qwen38_flash_next_nvfp4.hf.json"
                )),
            ),
            (
                "qwen4-moe-fp8",
                parse(include_str!(
                    "../../../models/configs/qwen4_35b_a3b_fp8.hf.json"
                )),
            ),
        ]
    }

    /// Doc 11 W2a: every tensor of every released layout states, by its row, the class its name
    /// classifies to today, so the plan can read the row in place of the name.
    #[test]
    fn the_layout_classes_equal_the_name_classes() {
        use sparkflash_model::layout::SlotExperts;
        let mut differences = Vec::new();
        let mut compared = 0usize;
        for (label, architecture) in released_architectures() {
            let tensors = sparkflash_model::layout::described_tensors(&architecture)
                .unwrap_or_else(|error| panic!("{label}: {error}"))
                .unwrap_or_else(|| panic!("{label}: no layout describes it"));
            for tensor in &tensors {
                let class = super::layout_class(tensor);
                let base = tensor.slot.as_deref().unwrap_or(&tensor.name);
                let names: Vec<String> = match tensor.slot_experts {
                    Some(SlotExperts::Stacked { experts } | SlotExperts::Shared { experts }) => (0
                        ..experts)
                        .map(|expert| base.replace("{expert}", &expert.to_string()))
                        .collect(),
                    None => vec![base.to_owned()],
                };
                for name in names {
                    // A drafter's own file is no rank file's: the row states no class.
                    if tensor.file.is_some() {
                        if !matches!(class, Ok(None)) {
                            differences
                                .push(format!("{label} {name}: a file of its own, {class:?}"));
                        }
                        continue;
                    }
                    match (super::classify(&name), &class) {
                        (Ok(by_name), Ok(by_row)) if by_name == *by_row => compared += 1,
                        (by_name, by_row) => differences.push(format!(
                            "{label} {name}: the name classifies {by_name:?}, the row {by_row:?}"
                        )),
                    }
                }
            }
        }
        assert!(
            differences.is_empty(),
            "{} of {} tensors differ:\n{}",
            differences.len(),
            differences.len() + compared,
            differences[..differences.len().min(40)].join("\n")
        );
        assert!(compared > 100_000, "compared only {compared} tensors");
    }

    #[test]
    fn the_layout_names_every_resident_group_as_the_plan_spells_it() {
        let spelled: Vec<&str> = ResidentGroup::ALL
            .iter()
            .map(|group| group.as_str())
            .collect();
        assert_eq!(spelled, sparkflash_model::layout::RESIDENT_GROUPS);
        let mut ordered = ResidentGroup::ALL.to_vec();
        ordered.sort();
        assert_eq!(
            ordered,
            ResidentGroup::ALL,
            "ALL is in the rank file's order"
        );
        for group in ResidentGroup::ALL {
            assert_eq!(ResidentGroup::parse(group.as_str()), Some(group));
        }
        assert_eq!(ResidentGroup::parse("attention"), None);
    }
    use super::*;

    fn entry(name: &str, dtype: &str, shape: &[usize]) -> HeaderEntry {
        HeaderEntry::new(name, dtype, shape.to_vec())
    }

    /// An FP4 expert's share past one rank rounds up to its stated tile, zero filled, in the
    /// weight and its block scale alike: 640 intermediate columns over four ranks are 160 read
    /// and 192 held (the crate's `expert_width`), over two 320 and over one the whole.
    #[test]
    fn a_tiled_expert_share_rounds_up_to_its_tile_zero_filled() {
        let padded = |axis: usize| {
            Some(SplitTile {
                axis,
                extent: 640,
                tile: 64,
                kind: ShareKind::Padded,
            })
        };
        let tile = padded(0);
        let entries = || {
            [
                ("layers.0.ffn.experts.0.w1.weight", "U8", vec![640, 1280], 0),
                (
                    "layers.0.ffn.experts.0.w1.scale",
                    "F8_E4M3",
                    vec![640, 160],
                    0,
                ),
                ("layers.0.ffn.experts.0.w2.weight", "U8", vec![2560, 320], 1),
                (
                    "layers.0.ffn.experts.0.w2.scale",
                    "F8_E4M3",
                    vec![2560, 40],
                    1,
                ),
            ]
            .into_iter()
            .map(|(name, dtype, shape, axis)| entry(name, dtype, &shape).with_tile(padded(axis)))
            .collect::<Vec<_>>()
        };
        let plan = |world: usize, rank: usize| {
            let tp = sparkflash_model::TpPlan::new(world, rank).expect("a rank");
            ResidentPlan::plan_with_tp(tp, entries()).expect("the tiled shares plan")
        };
        let four = plan(4, 3);
        let held = |plan: &ResidentPlan, name: &str| {
            let shard = shard_named(plan, name);
            (shard.shard_shape.clone(), shard.shard_bytes, shard.fill)
        };
        assert_eq!(
            held(&four, "layers.0.ffn.experts.0.w1.weight"),
            (
                vec![192, 1280],
                160 * 1280,
                Some(ShareFill {
                    rows: 160,
                    row_bytes: 1280,
                    padded_rows: 192,
                    padded_row_bytes: 1280
                })
            )
        );
        assert_eq!(
            held(&four, "layers.0.ffn.experts.0.w1.scale").0,
            vec![192, 160]
        );
        assert_eq!(
            held(&four, "layers.0.ffn.experts.0.w2.weight"),
            (
                vec![2560, 96],
                2560 * 80,
                Some(ShareFill {
                    rows: 2560,
                    row_bytes: 80,
                    padded_rows: 2560,
                    padded_row_bytes: 96
                })
            )
        );
        assert_eq!(
            held(&four, "layers.0.ffn.experts.0.w2.scale").2,
            Some(ShareFill {
                rows: 2560,
                row_bytes: 10,
                padded_rows: 2560,
                padded_row_bytes: 12
            })
        );
        // 320 columns are whole tiles, so two ranks and one hold what they read, and the plan
        // hash of an unpadded plan is the one an untiled plan has.
        for (world, rank) in [(2, 1), (1, 0)] {
            let plan = plan(world, rank);
            assert!(plan.shards().iter().all(|shard| shard.fill.is_none()));
            let tp = sparkflash_model::TpPlan::new(world, rank).expect("a rank");
            let untiled = ResidentPlan::plan_with_tp(
                tp,
                entries().into_iter().map(|entry| entry.with_tile(None)),
            )
            .expect("the untiled shares plan");
            assert_eq!(plan.plan_hash(), untiled.plan_hash());
        }
        assert_ne!(four.plan_hash(), {
            let tp = sparkflash_model::TpPlan::new(4, 3).expect("a rank");
            ResidentPlan::plan_with_tp(tp, entries().into_iter().map(|entry| entry.with_tile(None)))
                .expect("the untiled shares plan")
                .plan_hash()
        });
        // A tile the split axis does not stand for is refused by name.
        let tp = sparkflash_model::TpPlan::new(4, 0).expect("a rank");
        let error = ResidentPlan::plan_with_tp(
            tp,
            [entry("layers.0.ffn.experts.0.w1.weight", "U8", &[600, 1280]).with_tile(tile)],
        )
        .expect_err("600 rows do not stand for 640 columns");
        assert!(error.to_string().contains("does not stand for"), "{error}");
    }

    /// A key/value split reads whole heads: two 256-row heads over four ranks are one head
    /// each, ranks 0/1 reading head 0 and 2/3 head 1 (the crate's `kv_heads`, window m5qs3),
    /// while a world the heads divide takes the even column split with no run and the plan hash
    /// of an entry that states no heads.
    #[test]
    fn a_key_value_split_reads_whole_heads() {
        let heads = |kind| SplitTile {
            axis: 0,
            extent: 512,
            tile: 256,
            kind,
        };
        let entries = || {
            [entry("layers.3.attn.wk.weight", "BF16", &[512, 64])
                .with_tile(Some(heads(ShareKind::Heads)))]
        };
        for (rank, first) in [(0, 0), (1, 0), (2, 256), (3, 256)] {
            let tp = sparkflash_model::TpPlan::new(4, rank).expect("a rank");
            let plan = ResidentPlan::plan_with_tp(tp, entries()).expect("the shared plan");
            let shard = &plan.shards()[0];
            assert_eq!(shard.run, Some((first, 256)), "rank {rank}");
            assert_eq!(shard.shard_shape, vec![256, 64], "rank {rank}");
            assert_eq!(shard.shard_bytes, 256 * 64 * 2, "rank {rank}");
        }
        for (world, rank) in [(2, 1), (1, 0)] {
            let tp = sparkflash_model::TpPlan::new(world, rank).expect("a rank");
            let plan = ResidentPlan::plan_with_tp(tp, entries()).expect("the even plan");
            assert_eq!(plan.shards()[0].run, None, "TP{world}");
            let plain = ResidentPlan::plan_with_tp(
                tp,
                entries().into_iter().map(|entry| entry.with_tile(None)),
            )
            .expect("the plan with no heads");
            assert_eq!(plan.plan_hash(), plain.plan_hash(), "TP{world}");
        }
        // Rows that are not whole heads are refused by name.
        let tp = sparkflash_model::TpPlan::new(4, 0).expect("a rank");
        let error = ResidentPlan::plan_with_tp(
            tp,
            [entry("layers.3.attn.wk.weight", "BF16", &[500, 64])
                .with_tile(Some(heads(ShareKind::Heads)))],
        )
        .expect_err("500 rows are not two heads of 256");
        assert!(error.to_string().contains("key/value heads"), "{error}");
    }

    /// A key/value block-scale plane whose heads share a block (doc 09 D142): four 64-row heads
    /// are two 128-row blocks, so over four ranks heads 0/1 read block 0 and heads 2/3 block 1;
    /// over two the even split holds with no run and the plan hash of an entry with no heads;
    /// a share that starts inside a block and runs past it is refused by name.
    #[test]
    fn a_key_value_scale_plane_reads_the_blocks_its_heads_fall_in() {
        let blocks = |heads, head_rows, extent| SplitTile {
            axis: 0,
            extent,
            tile: 128,
            kind: ShareKind::HeadBlocks { heads, head_rows },
        };
        let entries =
            || [entry("layers.3.attn.wk.scale", "F32", &[2, 8]).with_tile(Some(blocks(4, 64, 2)))];
        for (rank, first) in [(0, 0), (1, 0), (2, 1), (3, 1)] {
            let tp = sparkflash_model::TpPlan::new(4, rank).expect("a rank");
            let plan = ResidentPlan::plan_with_tp(tp, entries()).expect("the shared plan");
            let shard = &plan.shards()[0];
            assert_eq!(shard.run, Some((first, 1)), "rank {rank}");
            assert_eq!(shard.shard_shape, vec![1, 8], "rank {rank}");
            assert_eq!(shard.shard_bytes, 8 * 4, "rank {rank}");
        }
        for (world, rank) in [(2, 1), (1, 0)] {
            let tp = sparkflash_model::TpPlan::new(world, rank).expect("a rank");
            let plan = ResidentPlan::plan_with_tp(tp, entries()).expect("the even plan");
            assert_eq!(plan.shards()[0].run, None, "TP{world}");
            let plain = ResidentPlan::plan_with_tp(
                tp,
                entries().into_iter().map(|entry| entry.with_tile(None)),
            )
            .expect("the plan with no heads");
            assert_eq!(plan.plan_hash(), plain.plan_hash(), "TP{world}");
        }
        // Six 64-row heads over two ranks: rank 1's rows 192..384 start inside block 1.
        let tp = sparkflash_model::TpPlan::new(2, 1).expect("a rank");
        let error = ResidentPlan::plan_with_tp(
            tp,
            [entry("layers.3.attn.wk.scale", "F32", &[3, 8]).with_tile(Some(blocks(6, 64, 3)))],
        )
        .expect_err("a share straddling a block");
        assert!(error.to_string().contains("start inside"), "{error}");
    }

    /// A stacked tensor's runs are placed in run order, so expert 2 follows expert 1 at the
    /// stride the scaled bodies read (window m5qs3: name order put experts 10-19 between them);
    /// tensors that are no run keep their name order.
    #[test]
    fn a_stacked_tensor_s_runs_are_placed_in_run_order() {
        let tp = sparkflash_model::TpPlan::new(1, 0).expect("a rank");
        let views = (0..12).map(|expert| {
            entry(
                &format!("layers.0.ffn.experts.{expert}.w13.weight"),
                "BF16",
                &[8, 4],
            )
            .with_stacked(Some(("model.llm.layers.0.experts.w13".to_owned(), expert)))
        });
        let plan = ResidentPlan::plan_with_tp(
            tp,
            views
                .chain([entry("layers.0.attn.wo.weight", "BF16", &[4, 4])])
                .collect::<Vec<_>>(),
        )
        .expect("the plan");
        let names: Vec<&str> = plan
            .shards()
            .iter()
            .map(|shard| shard.name.as_str())
            .collect();
        let expected: Vec<String> = std::iter::once("layers.0.attn.wo.weight".to_owned())
            .chain((0..12).map(|expert| format!("layers.0.ffn.experts.{expert}.w13.weight")))
            .collect();
        assert_eq!(names, expected);
    }

    /// An FP8 expert's share is a run of whole 128-wide tiles, the first `tiles % world` ranks a
    /// tile more (the crate's `expert_tiles`): 640 intermediate rows are five tiles, 2/1/1/1 over
    /// four ranks, in the weight and in its block scale (one row a tile), nothing padded. The
    /// header-only plan and the verified read agree on every rank, byte for byte.
    #[test]
    fn an_fp8_expert_share_is_a_run_of_whole_tiles() {
        let run = |axis: usize, extent: usize, tile: usize| {
            Some(SplitTile {
                axis,
                extent,
                tile,
                kind: ShareKind::Run,
            })
        };
        let entries = || {
            vec![
                entry("layers.0.ffn.experts.0.w1.weight", "F8_E4M3", &[640, 256])
                    .with_tile(run(0, 640, 128)),
                entry("layers.0.ffn.experts.0.w1.scale", "BF16", &[5, 2]).with_tile(run(0, 5, 1)),
                entry("layers.0.ffn.experts.0.w2.weight", "F8_E4M3", &[256, 640])
                    .with_tile(run(1, 640, 128)),
                entry("layers.0.ffn.experts.0.w2.scale", "BF16", &[2, 5]).with_tile(run(1, 5, 1)),
            ]
        };
        let (_dir, source) = patterned_source(&entries(), |tensor, at| {
            ((at * 31 + tensor * 7) % 251) as u8
        });
        let whole = |tensor: usize, len: usize| {
            (0..len)
                .map(|at| ((at * 31 + tensor * 7) % 251) as u8)
                .collect::<Vec<u8>>()
        };
        let mut hashes = Vec::new();
        for (rank, first, count) in [(0, 0, 2), (1, 2, 1), (2, 3, 1), (3, 4, 1)] {
            let tp = sparkflash_model::TpPlan::new(4, rank).expect("a rank");
            let plan = ResidentPlan::plan_with_tp(tp, entries()).expect("the runs plan");
            hashes.push(plan.plan_hash());
            let shard_plan = plan.shard_plan().expect("the read plan");
            // (name, tensor index, rows, columns, element bytes, tile, split axis)
            for (name, tensor, rows, columns, element, tile, axis) in [
                ("layers.0.ffn.experts.0.w1.weight", 0, 640, 256, 1, 128, 0),
                ("layers.0.ffn.experts.0.w1.scale", 1, 5, 2, 2, 1, 0),
                ("layers.0.ffn.experts.0.w2.weight", 2, 256, 640, 1, 128, 1),
                ("layers.0.ffn.experts.0.w2.scale", 3, 2, 5, 2, 1, 1),
            ] {
                let shard = shard_named(&plan, name);
                let (start, length) = (first * tile, count * tile);
                assert_eq!(shard.run, Some((start, length)), "{name} rank {rank}");
                assert_eq!(shard.fill, None, "{name}");
                let held = if axis == 0 {
                    vec![length, columns]
                } else {
                    vec![rows, length]
                };
                assert_eq!(shard.shard_shape, held, "{name} rank {rank}");
                let all = whole(tensor, rows * columns * element);
                let expected: Vec<u8> = if axis == 0 {
                    all[start * columns * element..(start + length) * columns * element].to_vec()
                } else {
                    (0..rows)
                        .flat_map(|row| {
                            let at = (row * columns + start) * element;
                            all[at..at + length * element].to_vec()
                        })
                        .collect()
                };
                assert_eq!(
                    shard.shard_bytes,
                    expected.len() as u64,
                    "{name} rank {rank}"
                );
                let read = shard_plan.read(&source, name).expect("the run reads");
                assert_eq!(read.shard_shape, held, "{name} rank {rank}");
                assert_eq!(read.bytes, expected, "{name} rank {rank}");
            }
        }
        // Every rank plans the same names and rules: the bootstrap's digest is one value, though
        // rank 0's run is two tiles and the others' one.
        assert!(hashes.iter().all(|hash| *hash == hashes[0]), "{hashes:x?}");
        // One rank holds the whole axis, with no run.
        let tp = sparkflash_model::TpPlan::new(1, 0).expect("a rank");
        let one = ResidentPlan::plan_with_tp(tp, entries()).expect("one rank plans");
        assert!(one.shards().iter().all(|shard| shard.run.is_none()));
        // A run along the axis the plan does not split is refused by name.
        let tp = sparkflash_model::TpPlan::new(4, 0).expect("a rank");
        let error = ResidentPlan::plan_with_tp(
            tp,
            [
                entry("layers.0.ffn.experts.0.w1.weight", "F8_E4M3", &[640, 256])
                    .with_tile(run(1, 256, 128)),
            ],
        )
        .expect_err("a column run on a row split");
        assert!(
            error.to_string().contains("runs its tiles along axis 1"),
            "{error}"
        );
    }

    /// A padded share holds each read row at the head of its held row, and zero past the rows read.
    #[test]
    fn a_share_fill_pads_rows_and_row_bytes_with_zero() {
        let fill = ShareFill {
            rows: 2,
            row_bytes: 2,
            padded_rows: 3,
            padded_row_bytes: 3,
        };
        assert_eq!(
            fill.pad(&[1, 2, 3, 4]).expect("pads"),
            vec![1, 2, 0, 3, 4, 0, 0, 0, 0]
        );
        assert!(fill.pad(&[1, 2, 3]).is_err());
    }

    /// Qwen3.8's base slots (doc 09 W1): a block's stated split governs its name's default (the
    /// MTP stage is whole at every world, D129), a scalar factor is one row, the PLE table pages
    /// from disk beside whole projections, and the embedding stays vocabulary-split.
    #[test]
    fn the_qwen_slots_plan_as_their_layout_states() {
        let whole = Some(ShardRule::Replicated);
        let plan = ResidentPlan::plan(
            1,
            4,
            [
                entry("mtp.0.attn.wq.weight", "BF16", &[64, 32])
                    .with_split(Some(ShardRule::Column)),
                entry("mtp.0.ffn.experts.0.w1.weight", "F8_E4M3", &[512, 32])
                    .with_split(Some(ShardRule::Column)),
                entry("layers.0.attn.attn_sink", "F32", &[64]).with_split(whole),
                entry("layers.0.attn.wq.weight", "BF16", &[64, 32])
                    .with_split(Some(ShardRule::Column)),
                entry("layers.0.attn.q_head_norm.weight", "BF16", &[16]).with_split(whole),
                entry("layers.0.ffn.experts.0.w1.input_scale", "F32", &[]),
                entry("layers.0.ffn.shared_gate.weight", "BF16", &[1, 32]).with_split(whole),
                entry("layers.1.ple.table.shard_0.weight", "F8_E4M3", &[8, 16]).with_split(whole),
                entry("layers.1.ple.multipliers", "I64", &[3]).with_split(whole),
                entry("hc_head_down.weight", "BF16", &[8, 32]).with_split(whole),
                entry("embed.weight", "BF16", &[64, 32]).with_split(whole),
            ],
        )
        .expect("the Qwen slots plan");
        let shard = |name: &str| {
            plan.shards()
                .iter()
                .find(|shard| shard.name == name)
                .unwrap_or_else(|| panic!("{name} planned"))
        };
        assert_eq!(shard("mtp.0.attn.wq.weight").shard_shape, vec![16, 32]);
        assert_eq!(
            shard("mtp.0.ffn.experts.0.w1.weight").shard_shape,
            vec![128, 32]
        );
        // A stated "whole" on a slot the name splits is description: the sinks are cut by heads.
        assert_eq!(shard("layers.0.attn.attn_sink").shard_shape, vec![16]);
        assert_eq!(shard("layers.0.attn.wq.weight").shard_shape, vec![16, 32]);
        assert_eq!(
            shard("layers.0.ffn.experts.0.w1.input_scale").shard_bytes,
            4
        );
        assert_eq!(
            shard("layers.1.ple.table.shard_0.weight").placement,
            Placement::Disk
        );
        assert_eq!(shard("layers.1.ple.multipliers").shard_bytes, 24);
        assert_eq!(shard("hc_head_down.weight").group, ResidentGroup::Mhc);
        assert_eq!(shard("embed.weight").shard_shape, vec![16, 32]);
        plan.shard_plan().expect("the shard plan agrees");
    }

    #[test]
    fn a_packed_weight_is_planned_as_its_bf16_rows_and_carries_its_escape_list() {
        let stride = sparkflash_model::packed_bf16::row_bytes(512);
        let plan = ResidentPlan::plan(
            0,
            2,
            [
                entry("layers.0.attn.wq_b.weight", "U8", &[64, stride]),
                entry("layers.0.attn.wq_b.escape", "U8", &[260]),
            ],
        )
        .expect("the packed weight plans");
        let shards = plan.shards();
        assert_eq!(shards.len(), 1, "the escape list is read with its weight");
        assert_eq!(shards[0].dtype, "BF16");
        assert_eq!(shards[0].stored_shape, vec![64, 512]);
        assert_eq!(shards[0].shard_shape, vec![32, 512]);
        assert_eq!(shards[0].shard_bytes, 32 * 512 * 2);
        let orphan = ResidentPlan::plan(0, 2, [entry("layers.0.attn.wq_b.escape", "U8", &[260])])
            .expect_err("an escape list alone is refused");
        assert!(orphan.to_string().contains("no packed weight"), "{orphan}");
    }

    #[test]
    fn a_dense_ffn_block_splits_like_the_shared_expert() {
        for (leaf, rule) in [
            ("w1.weight", ShardRule::Column),
            ("w3.scale", ShardRule::Column),
            ("w2.weight", ShardRule::Row),
        ] {
            let name = format!("layers.0.ffn.{leaf}");
            let classification = classify(&name).expect("known").expect("resident");
            assert_eq!(classification.rule, Some(rule), "{name}");
        }
        assert!(classify("layers.0.ffn.w4.weight").is_err());
    }

    #[test]
    fn a_gated_deltanet_block_is_whole_on_every_rank() {
        for leaf in [
            "in_proj_qkv.weight",
            "in_proj_z.scale",
            "in_proj_b.weight",
            "in_proj_a.weight",
            "out_proj.weight",
            "conv1d.weight",
            "A_log",
            "dt_bias",
            "norm.weight",
        ] {
            let name = format!("layers.7.attn.{leaf}");
            let classification = classify(&name).expect("known").expect("resident");
            assert_eq!(
                (classification.group, classification.rule),
                (
                    ResidentGroup::AttentionReplicated,
                    Some(ShardRule::Replicated)
                ),
                "{name}"
            );
        }
    }

    #[test]
    fn a_kimi_delta_attention_block_splits_as_its_layout_states() {
        // Eight heads of 64 over a 256-wide hidden: q by its rank's head rows, the conv by the
        // same channels, the decay vector by heads, f_a whole and o_proj by its inner axis.
        let entries = || {
            [
                (
                    "q_proj.weight",
                    "BF16",
                    vec![512, 256],
                    Some(ShardRule::Column),
                ),
                (
                    "q_conv1d.weight",
                    "BF16",
                    vec![512, 1, 4],
                    Some(ShardRule::Column),
                ),
                ("A_log", "F32", vec![8], Some(ShardRule::Column)),
                (
                    "f_a_proj.weight",
                    "BF16",
                    vec![64, 256],
                    Some(ShardRule::Replicated),
                ),
                (
                    "o_proj.weight",
                    "BF16",
                    vec![256, 512],
                    Some(ShardRule::Row),
                ),
            ]
            .into_iter()
            .map(|(leaf, dtype, shape, split)| {
                entry(&format!("layers.0.attn.{leaf}"), dtype, &shape).with_split(split)
            })
            .collect::<Vec<_>>()
        };
        let plan = ResidentPlan::plan(1, 4, entries()).expect("a stated split plans");
        let shape = |leaf: &str| {
            let name = format!("layers.0.attn.{leaf}");
            let shard = plan
                .shards()
                .iter()
                .find(|shard| shard.name == name)
                .expect("planned");
            (shard.group, shard.shard_shape.clone())
        };
        assert_eq!(
            shape("q_proj.weight"),
            (ResidentGroup::AttentionColumn, vec![128, 256])
        );
        assert_eq!(
            shape("q_conv1d.weight"),
            (ResidentGroup::AttentionColumn, vec![128, 1, 4])
        );
        assert_eq!(shape("A_log"), (ResidentGroup::AttentionColumn, vec![2]));
        assert_eq!(
            shape("f_a_proj.weight"),
            (ResidentGroup::AttentionReplicated, vec![64, 256])
        );
        assert_eq!(
            shape("o_proj.weight"),
            (ResidentGroup::AttentionRow, vec![256, 128])
        );

        // One rank holds every tensor whole whatever the layout states.
        let whole = ResidentPlan::plan(0, 1, entries()).expect("one rank");
        assert!(
            whole
                .shards()
                .iter()
                .all(|shard| shard.shard_shape == shard.stored_shape)
        );

        // A group with no stated split is refused by name, never held whole silently.
        let unstated = entries().into_iter().map(|entry| entry.with_split(None));
        let refusal = ResidentPlan::plan(0, 2, unstated)
            .expect_err("no stated split")
            .to_string();
        assert!(refusal.contains("layers.0.attn.q_proj.weight"), "{refusal}");
        assert!(refusal.contains("states no split"), "{refusal}");
    }

    #[test]
    fn a_grouped_query_block_splits_by_heads_then_the_inner_axis() {
        for (leaf, group, rule) in [
            (
                "wq.weight",
                ResidentGroup::AttentionColumn,
                ShardRule::Column,
            ),
            (
                "wk.weight",
                ResidentGroup::AttentionColumn,
                ShardRule::Column,
            ),
            (
                "wv.scale",
                ResidentGroup::AttentionColumn,
                ShardRule::Column,
            ),
            ("wo.weight", ResidentGroup::AttentionRow, ShardRule::Row),
        ] {
            let name = format!("layers.0.attn.{leaf}");
            let classification = classify(&name).expect("known").expect("resident");
            assert_eq!(
                (classification.group, classification.rule),
                (group, Some(rule)),
                "{name}"
            );
        }
        assert!(classify("layers.0.attn.wx.weight").is_err());
    }

    #[test]
    fn every_released_name_shape_is_classified_with_the_reference_rule() {
        let cases: &[(&str, ResidentGroup, Placement, Option<ShardRule>)] = &[
            (
                "layers.0.attn.wq_a.weight",
                ResidentGroup::AttentionReplicated,
                Placement::Resident,
                Some(ShardRule::Replicated),
            ),
            (
                "layers.0.attn.wq_b.scale",
                ResidentGroup::AttentionColumn,
                Placement::Resident,
                Some(ShardRule::Column),
            ),
            (
                "layers.0.attn.wo_b.weight",
                ResidentGroup::AttentionRow,
                Placement::Resident,
                Some(ShardRule::Row),
            ),
            (
                "layers.0.attn.attn_sink",
                ResidentGroup::AttentionSink,
                Placement::Resident,
                Some(ShardRule::Column),
            ),
            (
                "layers.2.attn.indexer.weights_proj.weight",
                ResidentGroup::AttentionAux,
                Placement::Resident,
                Some(ShardRule::Replicated),
            ),
            (
                "layers.2.attn.compressor.wkv.weight",
                ResidentGroup::AttentionAux,
                Placement::Resident,
                Some(ShardRule::Replicated),
            ),
            (
                "layers.0.ffn.experts.383.w1.scale",
                ResidentGroup::ExpertsColumn,
                Placement::Resident,
                Some(ShardRule::Column),
            ),
            (
                "layers.0.ffn.experts.383.w2.weight",
                ResidentGroup::ExpertsRow,
                Placement::Resident,
                Some(ShardRule::Row),
            ),
            (
                "layers.0.ffn.shared_experts.w3.weight",
                ResidentGroup::SharedColumn,
                Placement::Resident,
                Some(ShardRule::Column),
            ),
            (
                "layers.0.ffn.shared_experts.w2.scale",
                ResidentGroup::SharedRow,
                Placement::Resident,
                Some(ShardRule::Row),
            ),
            (
                "layers.0.ffn.gate.bias_vl",
                ResidentGroup::Router,
                Placement::Resident,
                Some(ShardRule::Replicated),
            ),
            (
                "layers.1.engram.embed.weight",
                ResidentGroup::EngramTable,
                Placement::Disk,
                None,
            ),
            (
                "layers.14.engram.embed.scale",
                ResidentGroup::EngramTable,
                Placement::Disk,
                None,
            ),
            (
                "layers.1.engram.wkv.weight",
                ResidentGroup::EngramOther,
                Placement::Resident,
                Some(ShardRule::Replicated),
            ),
            (
                "layers.0.hc_attn_scale",
                ResidentGroup::Mhc,
                Placement::Resident,
                Some(ShardRule::Replicated),
            ),
            (
                "embed.weight",
                ResidentGroup::Embedding,
                Placement::Resident,
                Some(ShardRule::Column),
            ),
            (
                "head.weight",
                ResidentGroup::Embedding,
                Placement::Resident,
                Some(ShardRule::Column),
            ),
            (
                "norm.weight",
                ResidentGroup::SpecialTokens,
                Placement::Resident,
                Some(ShardRule::Replicated),
            ),
            (
                "mtp.2.main_proj.weight",
                ResidentGroup::MtpHeads,
                Placement::Resident,
                Some(ShardRule::Replicated),
            ),
            (
                "mtp.2.markov_head.embed.weight",
                ResidentGroup::MtpHeads,
                Placement::Resident,
                Some(ShardRule::Replicated),
            ),
            (
                "mtp.0.attn.wo_a.weight",
                ResidentGroup::AttentionColumn,
                Placement::Resident,
                Some(ShardRule::Column),
            ),
        ];
        for (name, group, placement, rule) in cases {
            let classification = classify(name)
                .unwrap_or_else(|error| panic!("{name} must classify: {error}"))
                .expect("planned");
            assert_eq!(classification.group, *group, "{name}");
            assert_eq!(classification.placement, *placement, "{name}");
            assert_eq!(classification.rule, *rule, "{name}");
        }
    }

    #[test]
    fn the_vision_tower_is_deliberately_not_loaded_and_a_strange_name_is_refused() {
        assert!(
            classify("vision.blocks.0.attn.wqkv.weight")
                .expect("known prefix")
                .is_none()
        );
        assert!(
            classify("aligner.w1.weight")
                .expect("known prefix")
                .is_none()
        );
        assert!(matches!(
            classify("layers.0.attn.wq_z.weight"),
            Err(ShardError::Plan(_))
        ));
        assert!(matches!(
            classify("layers.0.ffn.experts.1.w4.weight"),
            Err(ShardError::Plan(_))
        ));
        assert!(matches!(classify("embed.bias"), Err(ShardError::Plan(_))));
    }

    #[test]
    fn the_plan_sums_one_quarter_of_the_stored_bytes_for_the_split_groups() {
        let entries = vec![
            entry("embed.weight", "BF16", &[8, 2]),
            entry("norm.weight", "BF16", &[8]),
            entry("layers.0.attn.wq_a.weight", "F8_E4M3", &[4, 2]),
            entry("layers.0.attn.wq_b.weight", "F8_E4M3", &[8, 4]),
            entry("layers.0.attn.wo_b.weight", "F8_E4M3", &[4, 8]),
            entry("layers.0.ffn.experts.0.w1.weight", "I8", &[8, 4]),
            entry("layers.0.ffn.experts.0.w2.weight", "I8", &[4, 8]),
            entry("layers.1.engram.embed.weight", "F8_E4M3", &[8, 4]),
        ];
        let plan = ResidentPlan::plan(1, 4, entries).expect("plan");
        // embed 8, norm 16, wq_a 8, wq_b 8, wo_b 8, expert w1 8, expert w2 8.
        assert_eq!(plan.resident_bytes(), 64);
        assert_eq!(plan.disk_bytes(), 32);
        assert_eq!(plan.resident_tensors(), 7);
        assert_eq!(plan.disk_tensors(), 1);
        let groups = plan.groups();
        let embedding = groups
            .iter()
            .find(|group| group.group == ResidentGroup::Embedding)
            .expect("embedding");
        assert_eq!(embedding.shard_bytes, 8);
        assert_eq!(embedding.placement, Placement::Resident);
        let table = groups
            .iter()
            .find(|group| group.group == ResidentGroup::EngramTable)
            .expect("engram table");
        assert_eq!(table.placement, Placement::Disk);
        assert_eq!(table.shard_bytes, 0);
        assert_eq!(table.stored_bytes, 32);
    }

    #[test]
    fn the_plan_hash_is_rank_independent_and_rule_sensitive() {
        let entries = || {
            vec![
                entry("embed.weight", "BF16", &[8, 2]),
                entry("layers.0.attn.wq_b.weight", "F8_E4M3", &[8, 4]),
            ]
        };
        let rank0 = ResidentPlan::plan(0, 4, entries()).expect("rank 0");
        let rank1 = ResidentPlan::plan(1, 4, entries()).expect("rank 1");
        assert_eq!(rank0.plan_hash(), rank1.plan_hash());
        let mut changed = entries();
        changed[0].name = "head.weight".to_owned();
        let other = ResidentPlan::plan(0, 4, changed).expect("other");
        assert_ne!(rank0.plan_hash(), other.plan_hash());
    }

    #[test]
    fn an_impossible_rank_world_duplicate_or_undividing_shape_is_refused() {
        assert!(ResidentPlan::plan(0, 0, Vec::new()).is_err());
        assert!(ResidentPlan::plan(4, 4, Vec::new()).is_err());
        assert!(matches!(
            ResidentPlan::plan(
                0,
                4,
                vec![
                    entry("embed.weight", "BF16", &[8, 2]),
                    entry("embed.weight", "BF16", &[8, 2]),
                ]
            ),
            Err(ShardError::Plan(_))
        ));
        assert!(matches!(
            ResidentPlan::plan(0, 4, vec![entry("embed.weight", "BF16", &[6, 2])]),
            Err(ShardError::Plan(_))
        ));
        assert!(matches!(
            ResidentPlan::plan(
                0,
                4,
                vec![entry("layers.0.attn.wo_b.weight", "F8_E4M3", &[4, 6])]
            ),
            Err(ShardError::Plan(_))
        ));
        assert!(matches!(
            ResidentPlan::plan(0, 4, vec![entry("embed.weight", "F9_FANTASY", &[8, 2])]),
            Err(ShardError::Plan(_))
        ));
    }

    /// Writes a one-shard safetensors container for the entries and opens it, so the header-only
    /// plan can be compared with the verified ShardPlan on identical inputs.
    fn synthetic_source(entries: &[HeaderEntry]) -> (tempfile::TempDir, SafeTensorsSource) {
        patterned_source(entries, |_, _| 0)
    }

    /// [synthetic_source] with each tensor's bytes from `pattern(tensor index, byte index)`, so a
    /// read's offsets show in its bytes.
    fn patterned_source(
        entries: &[HeaderEntry],
        pattern: fn(usize, usize) -> u8,
    ) -> (tempfile::TempDir, SafeTensorsSource) {
        let dir = tempfile::tempdir().expect("tempdir");
        let shard_name = "model-00001-of-00001.safetensors";
        let mut header = String::from("{");
        let mut offset = 0u64;
        let mut data = Vec::new();
        for (index, entry) in entries.iter().enumerate() {
            let bytes = (0..entry.byte_len().expect("byte length") as usize)
                .map(|at| pattern(index, at))
                .collect::<Vec<_>>();
            if index > 0 {
                header.push(',');
            }
            let begin = offset;
            offset += bytes.len() as u64;
            let shape = entry
                .shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                entry.name, entry.dtype, shape, begin, offset
            ));
            data.extend_from_slice(&bytes);
        }
        header.push('}');
        let mut header = header.into_bytes();
        while (8 + header.len()) % 8 != 0 {
            header.push(b' ');
        }
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(&header);
        file.extend_from_slice(&data);
        std::fs::write(dir.path().join(shard_name), file).expect("write the synthetic shard");
        let weight_map = entries
            .iter()
            .map(|entry| format!("\"{}\":\"{shard_name}\"", entry.name))
            .collect::<Vec<_>>()
            .join(",");
        let index_path = dir.path().join("model.safetensors.index.json");
        std::fs::write(
            &index_path,
            format!("{{\"metadata\":{{}},\"weight_map\":{{{weight_map}}}}}"),
        )
        .expect("write the synthetic index");
        let source = SafeTensorsSource::open(dir.path(), &index_path).expect("open the source");
        (dir, source)
    }

    #[test]
    fn the_header_only_geometry_matches_the_shard_plans_verified_geometry() {
        let entries = vec![
            entry("embed.weight", "BF16", &[16, 4]),
            entry("norm.weight", "BF16", &[8]),
            entry("layers.0.attn.wq_a.weight", "F8_E4M3", &[4, 2]),
            entry("layers.0.attn.wq_b.scale", "F8_E8M0", &[8, 1]),
            entry("layers.0.attn.wo_b.weight", "F8_E4M3", &[4, 8]),
            entry("layers.0.ffn.experts.0.w1.weight", "I8", &[8, 4]),
            entry("layers.0.ffn.experts.0.w2.scale", "F8_E8M0", &[4, 8]),
            entry("layers.0.ffn.shared_experts.w2.weight", "F8_E4M3", &[4, 8]),
            entry("layers.0.ffn.gate.weight", "BF16", &[4, 4]),
            entry("layers.1.engram.embed.weight", "F8_E4M3", &[8, 4]),
        ];
        let plan = ResidentPlan::plan(2, 4, entries.clone()).expect("plan");
        let (_dir, source) = synthetic_source(&entries);
        let verified = plan
            .shard_plan()
            .expect("shard plan")
            .verify(&source)
            .expect("verify");
        assert_eq!(verified.len(), plan.resident_tensors());
        for (shard, expected) in plan
            .shards()
            .iter()
            .filter(|shard| shard.placement == Placement::Resident)
            .zip(verified.iter())
        {
            assert_eq!(shard.name, expected.name);
            assert_eq!(Some(expected.rule), shard.rule, "{}", shard.name);
            assert_eq!(shard.shard_bytes, expected.shard_bytes, "{}", shard.name);
            assert_eq!(shard.shard_shape, expected.shard_shape, "{}", shard.name);
            assert_eq!(shard.ranges, expected.ranges, "{}", shard.name);
        }
    }

    #[test]
    fn reading_in_place_returns_the_planned_bytes_for_each_rank() {
        let entries = vec![
            entry("embed.weight", "BF16", &[16, 4]),
            entry("layers.0.attn.wo_b.weight", "F8_E4M3", &[4, 8]),
        ];
        let (_dir, source) = synthetic_source(&entries);
        for rank in 0..4 {
            let plan = ResidentPlan::plan(rank, 4, entries.clone()).expect("plan");
            let read = plan.read_all(&source).expect("read");
            assert_eq!(read.tensors, 2);
            assert_eq!(read.bytes, plan.resident_bytes());
        }
    }

    #[test]
    fn the_operand_layout_is_the_b12x_predicate_and_a_stored_tensor_names_its_dtype() {
        // The released layer-0 attention shapes, as the released headers carry them. wq_a/wkv are
        // Replicated and stay whole; wq_b/wo_a split cols and wo_b splits inner on four ranks.
        let entries = vec![
            entry("layers.0.attn.wq_a.weight", "F8_E4M3", &[1280, 5120]),
            entry("layers.0.attn.wq_a.scale", "F8_E8M0", &[40, 160]),
            entry("layers.0.attn.wkv.weight", "F8_E4M3", &[512, 5120]),
            entry("layers.0.attn.wkv.scale", "F8_E8M0", &[16, 160]),
            entry("layers.0.attn.wq_b.weight", "F8_E4M3", &[32768, 1280]),
            entry("layers.0.attn.wq_b.scale", "F8_E8M0", &[1024, 40]),
            entry("layers.0.attn.wo_a.weight", "F8_E4M3", &[8192, 4096]),
            entry("layers.0.attn.wo_a.scale", "F8_E8M0", &[256, 128]),
            entry("layers.0.attn.wo_b.weight", "F8_E4M3", &[5120, 8192]),
            entry("layers.0.attn.wo_b.scale", "F8_E8M0", &[160, 256]),
            entry("layers.0.attn.q_norm.weight", "BF16", &[1280]),
            entry("layers.0.ffn.experts.0.w2.weight", "I8", &[5120, 1152]),
            entry("layers.0.ffn.experts.0.w2.scale", "F8_E8M0", &[5120, 72]),
        ];
        let plan = ResidentPlan::plan(0, 4, entries).expect("released layer-0 plan");
        let wq_a = plan
            .operand_layout("layers.0.attn.wq_a.weight")
            .expect("wq_a is planned");
        assert_eq!(
            wq_a,
            OperandLayout::B12x {
                cols: 1280,
                inner: 5120,
                block: 32,
                weight_bytes: 1280 * 5120,
                scale_bytes: 40 * 160,
            },
            "wq_a is F8_E4M3 in the Replicated attention group: B12x, not stored"
        );
        let wkv = plan
            .operand_layout("layers.0.attn.wkv.weight")
            .expect("wkv is planned");
        assert_eq!(
            wkv,
            OperandLayout::B12x {
                cols: 512,
                inner: 5120,
                block: 32,
                weight_bytes: 512 * 5120,
                scale_bytes: 16 * 160,
            }
        );
        let wo_b = plan
            .operand_layout("layers.0.attn.wo_b.weight")
            .expect("wo_b is planned");
        assert_eq!(
            wo_b,
            OperandLayout::B12x {
                cols: 5120,
                inner: 2048,
                block: 32,
                weight_bytes: 5120 * 2048,
                scale_bytes: 160 * 64,
            },
            "the Row rule splits wo_b's inner axis, not its cols"
        );
        // A BF16 norm is not a weight a B12x kernel can read: stored bytes, named dtype.
        assert_eq!(
            plan.operand_layout("layers.0.attn.q_norm.weight"),
            Some(OperandLayout::Stored {
                dtype: "BF16".to_string(),
                bytes: 1280 * 2,
            })
        );
        // The FP4 expert matrix is I8 (packed two per byte): stored bytes despite being a weight.
        assert_eq!(
            plan.operand_layout("layers.0.ffn.experts.0.w2.weight"),
            Some(OperandLayout::Stored {
                dtype: "I8".to_string(),
                bytes: 5120 * 288,
            })
        );
        // A name the plan does not carry is None, not an invented layout.
        assert_eq!(plan.operand_layout("layers.0.attn.attn_sink"), None);
        assert!(wq_a.is_b12x());
        assert_eq!(wq_a.as_str(), "b12x");
    }

    #[test]
    fn every_released_attention_projection_is_b12x_on_all_four_ranks() {
        // 43 released attention layers (40 chain + 3 MTP), both weight and scale per projection,
        // with the stored shapes the released headers carry. Each rank's slice keeps B12x layout.
        let mut entries = Vec::new();
        for layer in 0..CHAIN_LAYERS {
            let prefix = format!("layers.{layer}.attn");
            for (name, weight, scale) in [
                ("wq_a", [1280usize, 5120], [40usize, 160]),
                ("wq_b", [32768, 1280], [1024, 40]),
                ("wkv", [512, 5120], [16, 160]),
                ("wo_a", [8192, 4096], [256, 128]),
                ("wo_b", [5120, 8192], [160, 256]),
            ] {
                entries.push(entry(
                    &format!("{prefix}.{name}.weight"),
                    "F8_E4M3",
                    &weight,
                ));
                entries.push(entry(&format!("{prefix}.{name}.scale"), "F8_E8M0", &scale));
            }
        }
        for layer in 0..MTP_LAYERS {
            let prefix = format!("mtp.{layer}.attn");
            for (name, weight, scale) in [
                ("wq_a", [1280usize, 5120], [40usize, 160]),
                ("wq_b", [32768, 1280], [1024, 40]),
                ("wkv", [512, 5120], [16, 160]),
                ("wo_a", [8192, 4096], [256, 128]),
                ("wo_b", [5120, 8192], [160, 256]),
            ] {
                entries.push(entry(
                    &format!("{prefix}.{name}.weight"),
                    "F8_E4M3",
                    &weight,
                ));
                entries.push(entry(&format!("{prefix}.{name}.scale"), "F8_E8M0", &scale));
            }
        }
        for rank in 0..4 {
            let plan = ResidentPlan::plan(rank, 4, entries.clone()).expect("plan");
            let mut tiled = 0usize;
            for layer in 0..CHAIN_LAYERS + MTP_LAYERS {
                let prefix = if layer < CHAIN_LAYERS {
                    format!("layers.{layer}.attn")
                } else {
                    format!("mtp.{}.attn", layer - CHAIN_LAYERS)
                };
                for name in ["wq_a", "wq_b", "wkv", "wo_a", "wo_b"] {
                    let layout = plan
                        .operand_layout(&format!("{prefix}.{name}.weight"))
                        .expect("every projection is planned");
                    assert!(
                        layout.is_b12x(),
                        "rank {rank} {prefix}.{name}.weight must be B12x, got {layout:?}"
                    );
                    tiled += 1;
                }
            }
            assert_eq!(tiled, (CHAIN_LAYERS + MTP_LAYERS) * 5);
        }
    }

    fn shard_named<'a>(plan: &'a ResidentPlan, name: &str) -> &'a ResidentShard {
        plan.shards()
            .iter()
            .find(|shard| shard.name == name)
            .expect("planned")
    }

    #[test]
    fn the_bind_census_accepts_the_planned_pair_and_names_an_inconsistent_one() {
        let entries = vec![
            entry("layers.0.attn.wq_a.weight", "F8_E4M3", &[1280, 5120]),
            entry("layers.0.attn.wq_a.scale", "F8_E8M0", &[40, 160]),
            entry("layers.0.attn.q_norm.weight", "BF16", &[1280]),
        ];
        let plan = ResidentPlan::plan(0, 4, entries).expect("plan");
        let wq_a = shard_named(&plan, "layers.0.attn.wq_a.weight");
        assert!(
            check_operand_bind(wq_a, 0x1000, 0x2000).is_ok(),
            "two distinct buffers are the B12x pair"
        );
        let same = check_operand_bind(wq_a, 0x1000, 0x1000)
            .expect_err("one buffer cannot be codes and scales");
        assert!(
            same.contains("layers.0.attn.wq_a.weight") && same.contains("refusing to launch"),
            "{same}"
        );
        let null =
            check_operand_bind(wq_a, 0x1000, 0).expect_err("a null scale pointer is refused");
        assert!(
            null.contains("null pointer") && null.contains("wq_a"),
            "{null}"
        );
        let norm = shard_named(&plan, "layers.0.attn.q_norm.weight");
        assert!(
            check_operand_bind(norm, 0x3000, 0x3000).is_ok(),
            "a stored tensor repeats its one pointer in the scale slot"
        );
        let distinct = check_operand_bind(norm, 0x3000, 0x4000)
            .expect_err("a stored tensor has no second buffer");
        assert!(
            distinct.contains("q_norm.weight") && distinct.contains("distinct scale pointer"),
            "{distinct}"
        );

        // A scaled class the B12x bodies do not read (128-wide FP8 tiles, read by the dense
        // format route) is stored with its scale plane beside it: two buffers, both required.
        let mut tiled = wq_a.clone();
        tiled.format = Some(sparkflash_model::format::StoredFormat::FP8_E4M3_TILE_128);
        assert!(
            !tiled.operand_layout().is_b12x(),
            "the 128-wide tile is stored, not B12x"
        );
        assert!(
            check_operand_bind(&tiled, 0x1000, 0x2000).is_ok(),
            "a scaled stored class binds its codes and its stored scale plane"
        );
        let codes_as_scales = check_operand_bind(&tiled, 0x1000, 0x1000)
            .expect_err("a scaled stored class cannot read its codes as its scales");
        assert!(
            codes_as_scales.contains("stored scale plane") && codes_as_scales.contains("wq_a"),
            "{codes_as_scales}"
        );
        check_operand_bind(&tiled, 0x1000, 0).expect_err("a missing scale plane is refused");
    }

    #[test]
    fn a_fixture_bind_that_disagrees_with_the_plan_is_named_not_launched() {
        // The deliberately inconsistent fixture: the plan carries wq_a as BF16 (a stored operand,
        // so no B12x kernel may read it) while the bind reports the two-pointer pair a B12x kernel
        // would need. The census must name the tensor and refuse, never launch.
        let entries = vec![
            entry("layers.0.attn.wq_a.weight", "BF16", &[1280, 5120]),
            entry("layers.0.attn.wq_a.scale", "F8_E8M0", &[40, 160]),
        ];
        let plan = ResidentPlan::plan(0, 4, entries).expect("plan");
        let wq_a = shard_named(&plan, "layers.0.attn.wq_a.weight");
        assert_eq!(
            wq_a.operand_layout(),
            OperandLayout::Stored {
                dtype: "BF16".to_string(),
                bytes: 1280 * 5120 * 2,
            }
        );
        let refusal = check_operand_bind(wq_a, 0x1000, 0x2000)
            .expect_err("a stored plan operand with two buffers is refused");
        assert!(refusal.contains("layers.0.attn.wq_a.weight"), "{refusal}");
        assert!(refusal.contains("stored"), "{refusal}");
        assert!(refusal.contains("distinct scale pointer"), "{refusal}");
        assert!(refusal.contains("refusing to launch"), "{refusal}");
    }
}
