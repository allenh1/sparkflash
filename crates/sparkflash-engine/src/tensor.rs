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

//! The tensor plan: the name, dtype and shape of every tensor a forward pass reads.
//!
//! The plan is derived from the architecture, not transcribed from the checkpoint, and then checked
//! against the checkpoint's index. That order matters: a plan transcribed from the index would be a
//! copy with no opinion, while a plan derived from the config can *disagree* with the index, and the
//! disagreement is the interesting event. The integration test `the_plan_names_are_the_released_index_names`
//! asserts the two name sets are equal over the language-model namespaces; the arithmetic below
//! reproduces the index's own counts exactly (93,415 under `layers.*`, 2,401 under `mtp.*`, and
//! 95,819 language-model tensors out of 96,085, the remaining 266 being the vision tower, the
//! aligner and the three image delimiters, which this crate does not plan yet).
//!
//! Three rules decide a tensor's format, all from docs/architecture/03-moe.md:
//!
//! 1. A dense Linear or the shared expert is FP8 E4M3 with a 2-D UE8M0 scale grid.
//! 2. A routed or MTP expert is FP4 E2M1 with a per-row scale grid.
//! 3. Anything the index stores without a `.scale` companion is not block-scaled. The index is the
//!    evidence: it has no `ffn.gate.scale`, no `compressor.*.scale`, no `indexer.weights_proj.scale`
//!    and no `wo_a`-style exception, so those tensors are BF16 here.
//!
//! The plan is not merely count-compatible with the checkpoint: it is byte-exact. The plan plus the
//! image path the language-model plan leaves out (970,536,960 bytes, derived from the vision and
//! aligner constructors) sums to the released `metadata.total_size` exactly, 510,286,023,000. That
//! identity is what caught the one dtype this plan had wrong - the Engram gate weights, see
//! `push_engram` - and it is why the plan asserts its byte total as an exact number rather than as a
//! tolerance.
//!
//! Three documents disagreed about the gate weight (docs/architecture/03-moe.md called it FP8); the
//! index has no `ffn.gate.scale` and model.py:811 runs the gate through the plain fp32 linear path,
//! so it is not block-quantised. That correction is in docs/architecture/00-overview.md and
//! 03-moe.md, and the byte identity confirms it.

use std::collections::BTreeMap;

use crate::config::{Mixer, ModelConfig};
use crate::dtype::DType;
use sparkflash_model::format::{FormatValues, ScaleKind, ScaleValues, StoredFormat};

pub use sparkflash_weights::TensorSpec;

/// The checkpoint's storage dtype for a tensor whose format cannot be recovered from f32.
///
/// The Engram `wkv` projection is fp8 codes plus a 32x32 E8M0 grid (`model.py:345`), and the
/// native seam reads that format as bytes (audit F4): a source that served it as f32 would not be
/// decodable back to the codes it came from. Sources that otherwise serve every tensor as f32 use
/// this to mirror the checkpoint for the one tensor pair that requires it. Every other name is
/// `None`: the plan's own dtype is then the source's choice, which is what a finite-FP32 test
/// source relies on.
#[must_use]
pub fn checkpoint_storage_dtype(name: &str) -> Option<DType> {
    if name.ends_with(".engram.wkv.weight") {
        Some(DType::F8E4M3)
    } else if name.ends_with(".engram.wkv.scale") {
        Some(DType::F8E8M0)
    } else {
        None
    }
}

/// The tensor plan for one configuration.
#[derive(Debug, Clone, Default)]
pub struct TensorPlan {
    specs: Vec<TensorSpec>,
    by_name: BTreeMap<String, usize>,
    /// The dense projections' stored format; the released 32 x 32 tiled MXFP8 when unset.
    dense_format: Option<StoredFormat>,
    /// The routed experts' stored format; the released row-scaled MXFP4 when unset.
    expert_format: Option<StoredFormat>,
    /// One expert format per backbone layer, when the declaration states block-part ranges.
    expert_formats: Vec<Option<StoredFormat>>,
    /// The dense and expert weights this plan stores in a format, by tensor name. The writer
    /// packs exactly these where the format's layout is the packed word form; a plain BF16 tensor
    /// (an embedding, a norm, a router) is not one of them, and the Engram table keeps its own
    /// grid rather than the dense class's.
    scaled_weights: BTreeMap<String, StoredFormat>,
}

/// A grouped-query block's projections, named below its `layers.N.` prefix: every one a matrix in
/// the dense class (its `.weight` and the scale grid beside it). The plan lists them, the resident
/// load shards them and the rows path binds them by these names alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GqaTensors {
    /// The query projection, `heads * head_dim` rows (twice that on a gated layer, each query
    /// head followed by its gate head).
    pub q: &'static str,
    /// The key projection, `kv_heads * head_dim` rows.
    pub k: &'static str,
    /// The value projection, `kv_heads * head_dim` rows.
    pub v: &'static str,
    /// The output projection, `dim` rows over the query width.
    pub o: &'static str,
    /// An own-projection output gate (doc 12 G2): one row a head (`own_heads`) or one a query
    /// channel (`own_channels`).
    pub g: &'static str,
    /// The query heads' RMSNorm gains, `head_dim` BF16, where the layout states the q/k norm.
    pub q_norm: &'static str,
    /// The key heads' RMSNorm gains, `head_dim` BF16, beside the query's.
    pub k_norm: &'static str,
    /// A mean-pooled indexer's projection, BF16: `index_n_heads` query heads then one raw key
    /// head, `index_head_dim` rows each.
    pub index_qk: &'static str,
    /// The indexer's query-head RMSNorm gains, `index_head_dim` BF16.
    pub index_q_norm: &'static str,
    /// The indexer's pooled-key RMSNorm gains, `index_head_dim` BF16.
    pub index_k_norm: &'static str,
}

/// The grouped-query block's tensor names.
pub const GQA_TENSORS: GqaTensors = GqaTensors {
    q: "attn.wq.weight",
    k: "attn.wk.weight",
    v: "attn.wv.weight",
    o: "attn.wo.weight",
    g: "attn.wg.weight",
    q_norm: "attn.q_head_norm.weight",
    k_norm: "attn.k_head_norm.weight",
    index_qk: "attn.indexer.wqk.weight",
    index_q_norm: "attn.indexer.q_norm.weight",
    index_k_norm: "attn.indexer.k_norm.weight",
};

/// A relative-attention layer's tensors (doc 09 A, C), named below its `layers.N.` prefix: the six
/// projections in the dense class (`wr` the relative state, `gate` the output gate, `sink` one
/// logit a head), the relative bank `[d_rel, rel_extent]`, the clips' per-head gains, the key and
/// value convolutions (a windowed layer's static taps `[width, 1, kernel]`, a full layer's static
/// table `[kernel, width]` and its tap projection), a full layer's key and value input norms, and
/// every layer's sublayer-output convolutions, all BF16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelativeTensors {
    /// The query projection, `heads * head_dim` rows.
    pub q: &'static str,
    /// The key projection, `kv_heads * head_dim` rows.
    pub k: &'static str,
    /// The value projection, `kv_heads * head_dim` rows.
    pub v: &'static str,
    /// The output projection, `dim` rows over the query width.
    pub o: &'static str,
    /// The relative-state projection, `heads * d_rel` rows.
    pub rel: &'static str,
    /// The output gate's projection, `heads * head_dim` rows.
    pub gate: &'static str,
    /// The sink logits' projection, `heads` rows.
    pub sink: &'static str,
    /// The learned relative bank, `[d_rel, rel_extent]`.
    pub rel_bank: &'static str,
    /// The query clip's gains, `[heads, head_dim]`.
    pub q_clip: &'static str,
    /// The relative clip's gains, `[heads, d_rel]`.
    pub rel_clip: &'static str,
    /// A windowed layer's static key and value taps.
    pub conv: [&'static str; 2],
    /// A full layer's static key and value tables.
    pub conv_taps: [&'static str; 2],
    /// A full layer's key and value tap projections, `kv_heads * kernel` rows.
    pub conv_proj: [&'static str; 2],
    /// A full layer's key and value input norms (its query input takes `attn_norm`).
    pub input_norms: [&'static str; 2],
    /// The attention and FFN outputs' static convolutions.
    pub out_conv: [&'static str; 2],
}

/// The relative-attention layer's tensor names.
pub const RELATIVE_TENSORS: RelativeTensors = RelativeTensors {
    q: "attn.wq.weight",
    k: "attn.wk.weight",
    v: "attn.wv.weight",
    o: "attn.wo.weight",
    rel: "attn.wr.weight",
    gate: "attn.gate.weight",
    sink: "attn.sink.weight",
    rel_bank: "attn.rel_bank",
    q_clip: "attn.q_clip_gain",
    rel_clip: "attn.rel_clip_gain",
    conv: ["attn.k_conv.weight", "attn.v_conv.weight"],
    conv_taps: ["attn.k_conv_taps", "attn.v_conv_taps"],
    conv_proj: ["attn.k_conv_proj.weight", "attn.v_conv_proj.weight"],
    input_norms: ["attn_key_input_norm.weight", "attn_value_input_norm.weight"],
    out_conv: ["attn_out_conv.weight", "ffn_out_conv.weight"],
};

/// A PLE layer's tensors, named below its `layers.N.` prefix: the branch's projections, norms and
/// convolution (BF16), the stored hash constants (I64), and the FP8 table with its per-tensor
/// scale, `shard_{s}` filling `{s}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleTensors {
    /// The keys' projection, `[streams * dim, embed]`.
    pub key_proj: &'static str,
    /// The shared value's projection, `[dim, embed]`.
    pub value_proj: &'static str,
    /// The keys' zero-centred gains, `[streams * dim]`.
    pub norm_key: &'static str,
    /// The rows' zero-centred gains, `[streams * dim]`.
    pub norm_query: &'static str,
    /// The convolution input's zero-centred gains, `[streams * dim]`.
    pub norm_conv: &'static str,
    /// The depthwise convolution, `[streams * dim, 1, taps]`.
    pub conv: &'static str,
    /// The stored multipliers, one a shift.
    pub multipliers: &'static str,
    /// The stored bucket offsets, one a head.
    pub head_offsets: &'static str,
    /// The stored bucket counts, one a head.
    pub head_sizes: &'static str,
    /// The table's per-tensor scale.
    pub table_scale: &'static str,
    /// One table shard; `{s}` is the shard.
    pub table_shard: &'static str,
}

/// The PLE tensors, as the Qwen3.8 layouts' slots name them.
pub const PLE_TENSORS: PleTensors = PleTensors {
    key_proj: "ple.key_proj.weight",
    value_proj: "ple.value_proj.weight",
    norm_key: "ple.norm_key.weight",
    norm_query: "ple.norm_query.weight",
    norm_conv: "ple.norm_conv.weight",
    conv: "ple.conv1d.weight",
    multipliers: "ple.multipliers",
    head_offsets: "ple.head_offsets",
    head_sizes: "ple.head_sizes",
    table_scale: "ple.table.scale",
    table_shard: "ple.table.shard_{s}.weight",
};

impl PleTensors {
    /// The name of table shard `shard`.
    #[must_use]
    pub fn shard(&self, shard: usize) -> String {
        self.table_shard.replace("{s}", &shard.to_string())
    }
}

/// A Gated DeltaNet block's tensors, named below its `layers.N.` prefix: five projections in the
/// dense class, then the conv, the two decay vectors and the gated norm, stored BF16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnTensors {
    /// The mixed query/key/value projection, `2 * key + value` rows.
    pub qkv: &'static str,
    /// The output gate's projection, the value width.
    pub z: &'static str,
    /// The write strength's projection, one row a value head.
    pub b: &'static str,
    /// The decay's projection, one row a value head.
    pub a: &'static str,
    /// The output projection, `dim` rows over the value width.
    pub out: &'static str,
    /// The causal conv over the mixed rows.
    pub conv: &'static str,
    /// The decay's log scale, one a value head.
    pub a_log: &'static str,
    /// The decay's step bias, one a value head.
    pub dt_bias: &'static str,
    /// The gated norm's weight, the value head width.
    pub norm: &'static str,
}

/// The Gated DeltaNet block's tensor names.
pub const GDN_TENSORS: GdnTensors = GdnTensors {
    qkv: "attn.in_proj_qkv.weight",
    z: "attn.in_proj_z.weight",
    b: "attn.in_proj_b.weight",
    a: "attn.in_proj_a.weight",
    out: "attn.out_proj.weight",
    conv: "attn.conv1d.weight",
    a_log: "attn.A_log",
    dt_bias: "attn.dt_bias",
    norm: "attn.norm.weight",
};

/// A Kimi Delta Attention block's tensors, named below its `layers.N.` prefix with the
/// GLM-5.3-Flash leaf names, stored as that release stores them: every projection and conv BF16,
/// `A_log` and `dt_bias` f32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaTensors {
    /// The query, key and value projections, `[width][dim]` each.
    pub qkv: [&'static str; 3],
    /// Their convs, `[width][1][taps]` each.
    pub conv: [&'static str; 3],
    /// The forget gate's low-rank pair: `[head_dim][dim]`, then `[width][head_dim]`.
    pub forget: [&'static str; 2],
    /// The output gate's low-rank pair, the same shapes.
    pub gate: [&'static str; 2],
    /// The write strength's projection, one row a head.
    pub b: &'static str,
    /// The decay's log scale, one a head.
    pub a_log: &'static str,
    /// The decay's step bias, one a channel.
    pub dt_bias: &'static str,
    /// The gated norm's weight, the head width.
    pub norm: &'static str,
    /// The output projection, `dim` rows over the width.
    pub out: &'static str,
}

/// The Kimi Delta Attention block's tensor names.
pub const KDA_TENSORS: KdaTensors = KdaTensors {
    qkv: [
        "attn.q_proj.weight",
        "attn.k_proj.weight",
        "attn.v_proj.weight",
    ],
    conv: [
        "attn.q_conv1d.weight",
        "attn.k_conv1d.weight",
        "attn.v_conv1d.weight",
    ],
    forget: ["attn.f_a_proj.weight", "attn.f_b_proj.weight"],
    gate: ["attn.g_a_proj.weight", "attn.g_b_proj.weight"],
    b: "attn.b_proj.weight",
    a_log: "attn.A_log",
    dt_bias: "attn.dt_bias",
    norm: "attn.o_norm.weight",
    out: "attn.o_proj.weight",
};

/// The stack's own tensors around its blocks (the embedding, its norm, the final norm and the
/// head) and the norms each block's attention and FFN read their input through, below its
/// `layers.N.` prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackTensors {
    /// The token embedding, `[vocab, dim]`.
    pub embed: &'static str,
    /// The output head, `[vocab, dim]`.
    pub head: &'static str,
    /// The final norm's gain, `[dim]`.
    pub norm: &'static str,
    /// The embedding row's RMSNorm gain, `[dim]`, when the stack states one.
    pub embed_norm: &'static str,
    /// A block's attention input norm, `[dim]`.
    pub attn_norm: &'static str,
    /// A block's FFN input norm, `[dim]`.
    pub ffn_norm: &'static str,
}

/// The stack's own tensor names.
pub const STACK_TENSORS: StackTensors = StackTensors {
    embed: "embed.weight",
    head: "head.weight",
    norm: "norm.weight",
    embed_norm: "embed_norm.weight",
    attn_norm: "attn_norm.weight",
    ffn_norm: "ffn_norm.weight",
};

/// The first next-token stage's entry norm: the tensor a stated stack's next-token layer is known
/// by (GLM-style MTP layers carry `enorm`, `hnorm` and `eh_proj`; the release's DSpark stage
/// carries none of them).
pub const MTP_ENTRY_NORM: &str = "mtp.0.enorm.weight";

/// A stated stack's absorbed MLA, named below its `layers.N.` prefix: the query's low-rank pair
/// and its norm, the key/value latent's projection and norm, `kv_b` and the output projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AbsorbedMlaTensors {
    /// The query's down projection, `q_lora_rank` rows.
    pub q_a: &'static str,
    /// The query latent's norm.
    pub q_norm: &'static str,
    /// The query's up projection, `heads * head_dim` rows.
    pub q_b: &'static str,
    /// The key/value latent's projection, `kv_lora_rank` rows.
    pub kv_a: &'static str,
    /// The key/value latent's norm.
    pub kv_norm: &'static str,
    /// The latent's expansion, `heads * (head_dim + v_head_dim)` rows.
    pub kv_b: &'static str,
    /// The output projection, `dim` rows over the heads' value width.
    pub out: &'static str,
}

/// The absorbed MLA's tensor names.
pub const ABSORBED_MLA_TENSORS: AbsorbedMlaTensors = AbsorbedMlaTensors {
    q_a: "attn.wq_a.weight",
    q_norm: "attn.q_norm.weight",
    q_b: "attn.wq_b.weight",
    kv_a: "attn.wkv.weight",
    kv_norm: "attn.kv_norm.weight",
    kv_b: "attn.wkv_b.weight",
    out: "attn.wo.weight",
};

/// A pooled sparse indexer's tensors, named below its `layers.N.` prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PooledIndexerTensors {
    /// The indexer query's up projection from the query latent.
    pub q_b: &'static str,
    /// The indexer key's projection.
    pub k: &'static str,
    /// The key norm's weight and bias.
    pub k_norm: [&'static str; 2],
    /// The per-head weights' projection.
    pub weights: &'static str,
    /// The pool's gate projection.
    pub pool_gate: &'static str,
    /// The pool's position embedding, one row a pooled position.
    pub pool_ape: &'static str,
}

/// The pooled indexer's tensor names.
pub const POOLED_INDEXER_TENSORS: PooledIndexerTensors = PooledIndexerTensors {
    q_b: "attn.indexer.wq_b.weight",
    k: "attn.indexer.wk.weight",
    k_norm: ["attn.indexer.k_norm.weight", "attn.indexer.k_norm.bias"],
    weights: "attn.indexer.weights_proj.weight",
    pool_gate: "attn.indexer.kpool_gate",
    pool_ape: "attn.indexer.kpool_ape",
};

/// A tensor's name suffix and its rank's `(rows, columns)`.
pub type NamedShape = (&'static str, (usize, usize));

/// One rank's shapes of a stated stack's absorbed MLA at `layer`, with its pooled indexer when the
/// layer is an index source: q_a, the kv_a latent and their norms whole, the query's and kv_b's
/// rows by the rank's `heads`, o_proj's inner axis (a partial the base sums), and the pooled
/// indexer whole on every rank.
///
/// # Errors
/// The description states no absorbed latent for the MLA.
pub fn absorbed_mla_rank_shapes(
    values: &ModelConfig,
    layer: usize,
    heads: usize,
) -> Result<Vec<NamedShape>, String> {
    let latent = values
        .absorbed_latent
        .ok_or_else(|| format!("layer {layer} is a stated MLA without the absorbed latent"))?;
    let (dim, q_rank, kv_rank) = (values.dim, values.q_lora_rank, latent.kv_lora_rank);
    let names = ABSORBED_MLA_TENSORS;
    let mut shapes = vec![
        (names.q_a, (q_rank, dim)),
        (names.q_norm, (q_rank, 1)),
        (names.q_b, (heads * values.head_dim, q_rank)),
        (names.kv_a, (kv_rank, dim)),
        (names.kv_norm, (kv_rank, 1)),
        (
            names.kv_b,
            (heads * (values.head_dim + latent.v_head_dim), kv_rank),
        ),
        (names.out, (dim, heads * latent.v_head_dim)),
    ];
    if values.index_source_layers.contains(&layer) {
        let (index_heads, index_dim) = (values.index_n_heads, values.index_head_dim);
        let names = POOLED_INDEXER_TENSORS;
        shapes.extend([
            (names.q_b, (index_heads * index_dim, q_rank)),
            (names.k, (index_dim, dim)),
            (names.k_norm[0], (index_dim, 1)),
            (names.k_norm[1], (index_dim, 1)),
            (names.weights, (index_heads, dim)),
            (names.pool_gate, (index_dim, dim)),
            (names.pool_ape, (values.stated().index_pool, index_dim)),
        ]);
    }
    Ok(shapes)
}

/// A routed expert's three matrices, by the leaf name the plan gives each under
/// `ffn.experts.N`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertLeaf {
    /// The gate projection, `w1`.
    Gate,
    /// The down projection, `w2`.
    Down,
    /// The up projection, `w3`.
    Up,
    /// The gate and up projections interleaved in one matrix, `w13` (`moe.gate_up =
    /// interleaved`): row `2c` is column `c`'s gate, `2c + 1` its up.
    GateUp,
}

impl ExpertLeaf {
    /// The leaf's name in the plan.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gate => "w1",
            Self::Down => "w2",
            Self::Up => "w3",
            Self::GateUp => "w13",
        }
    }
}

/// A routed expert's matrix in the block at `prefix` (`layers.N` or `mtp.N`), without its
/// `.weight`/`.scale` ending: the one spelling the plan writes and the forward looks up.
#[must_use]
pub fn routed_matrix(prefix: &str, expert: usize, leaf: ExpertLeaf) -> String {
    format!("{prefix}.ffn.experts.{expert}.{}", leaf.name())
}

/// A routed expert's weight, as [routed_weight] reads one from a plan name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutedWeight {
    /// The language-stack block it belongs to; `None` for a draft stage's (`mtp.N`) expert,
    /// which is no decoder block.
    pub block: Option<usize>,
}

/// The routed expert weight `name` spells, or `None` for any other tensor (its scale plane, the
/// shared expert, a dense projection): the inverse of [routed_matrix] with the weight ending.
#[must_use]
pub fn routed_weight(name: &str) -> Option<RoutedWeight> {
    let (stack, rest) = name.split_once('.')?;
    let (index, rest) = rest.split_once('.')?;
    let index = index.parse::<usize>().ok()?;
    let (expert, leaf) = rest.strip_prefix("ffn.experts.")?.split_once('.')?;
    expert.parse::<usize>().ok()?;
    let leaf = leaf.strip_suffix(".weight")?;
    [
        ExpertLeaf::Gate,
        ExpertLeaf::Down,
        ExpertLeaf::Up,
        ExpertLeaf::GateUp,
    ]
    .iter()
    .any(|candidate| candidate.name() == leaf)
    .then_some(())?;
    match stack {
        "layers" => Some(RoutedWeight { block: Some(index) }),
        "mtp" => Some(RoutedWeight { block: None }),
        _ => None,
    }
}

/// A matrix's name without its `.weight` ending (the name itself when it has none): the stem the
/// plan's scaled entries take and its scale plane and tensor-wide factors are named from.
#[must_use]
pub fn matrix(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}

/// The scale plane the plan names beside the weight `name`.
#[must_use]
pub fn scale_of(name: &str) -> String {
    format!("{}.scale", matrix(name))
}

impl TensorPlan {
    /// Plan every tensor the language-model forward reads, in a stable order.
    ///
    /// The two quantised classes take the formats the configuration declares: a release stored as
    /// 128 x 128 FP8 tiles writes f32 or bf16 inverse scales on that grid, and one stored the
    /// released way writes a power-of-two grid a 32-value block.
    pub fn language_model(config: &ModelConfig) -> Self {
        let mut plan = TensorPlan {
            dense_format: Some(config.dense_format()),
            expert_format: Some(config.expert_format()),
            expert_formats: (0..config.n_layers)
                .map(|layer| config.expert_format_at(layer))
                .collect(),
            ..TensorPlan::default()
        };
        plan.push_globals(config);
        for layer in 0..config.n_layers {
            plan.push_block(&format!("layers.{layer}"), config, false, layer);
            plan.push_compressor(&format!("layers.{layer}"), config, layer);
            plan.push_indexer(&format!("layers.{layer}"), config, layer);
            plan.push_engram(&format!("layers.{layer}"), config, layer);
            plan.push_ple(&format!("layers.{layer}"), config, layer);
        }
        for stage in 0..config.n_mtp_layers {
            plan.push_block(&format!("mtp.{stage}"), config, true, stage);
            plan.push_mtp_extras(&format!("mtp.{stage}"), config, stage);
        }
        plan
    }

    fn insert(&mut self, name: String, dtype: DType, shape: Vec<usize>) {
        assert!(
            !self.by_name.contains_key(&name),
            "duplicate tensor name {name}"
        );
        self.by_name.insert(name.clone(), self.specs.len());
        self.specs.push(TensorSpec { name, dtype, shape });
    }

    /// The dense projections' format, or the released one when the plan states none.
    fn dense_stored(&self) -> StoredFormat {
        self.dense_format.unwrap_or(StoredFormat::MXFP8_TILED_32)
    }

    /// The routed experts' format for one layer, or the class's when the plan states no list.
    ///
    /// An MTP stage takes the class's format: the ranges a checkpoint declares are its backbone
    /// layers' expert formats.
    fn expert_stored(&self, mtp: bool, layer: usize) -> StoredFormat {
        if mtp {
            return self.expert_format.unwrap_or(StoredFormat::MXFP4_ROW_32);
        }
        self.expert_formats
            .get(layer)
            .copied()
            .flatten()
            .or(self.expert_format)
            .unwrap_or(StoredFormat::MXFP4_ROW_32)
    }

    fn dense(&mut self, name: &str, out: usize, r#in: usize) {
        let format = self.dense_stored();
        self.scaled(name, format, out, r#in);
    }

    fn expert(&mut self, name: &str, out: usize, r#in: usize, mtp: bool, layer: usize) {
        let format = self.expert_stored(mtp, layer);
        self.scaled(name, format, out, r#in);
    }

    /// One quantised weight and its scale grid, in the format the plan resolved for its class.
    ///
    /// The values dtype, the scale dtype and the grid's shape all come from the format: a 128-tile
    /// release's scale is one f32 or bf16 a tile, and the released expert's is one byte a row per
    /// 32 values along the contraction.
    fn scaled(&mut self, name: &str, format: StoredFormat, out: usize, r#in: usize) {
        self.scaled_weights.insert(format!("{name}.weight"), format);
        let values = match format.values() {
            FormatValues::Fp8E4M3 => DType::F8E4M3,
            FormatValues::Fp4E2M1 => DType::F4E2M1,
            FormatValues::Bf16 => DType::BF16,
            FormatValues::F32 => DType::F32,
        };
        let scale = match format.scale_values() {
            ScaleValues::Ue8m0 => DType::F8E8M0,
            ScaleValues::E4M3 => DType::F8E4M3,
            ScaleValues::Bf16 => DType::BF16,
            ScaleValues::F32 => DType::F32,
        };
        let block = format.block().max(1);
        let shape = if format.has_scale(ScaleKind::Row) || format.has_scale(ScaleKind::Group) {
            vec![out, r#in.div_ceil(block)]
        } else {
            vec![out.div_ceil(block), r#in.div_ceil(block)]
        };
        self.insert(format!("{name}.weight"), values, vec![out, r#in]);
        // An unscaled format has no plane to write. The weight still travels through this method
        // so the plan states its format, not only its dtype.
        if !format.is_unscaled() {
            self.insert(format!("{name}.scale"), scale, shape);
            // A tensor-wide convention names its own companions. They are per tensor, not per
            // block: one f32 each, read once beside the matrix they scale.
            match format.tensor_wide() {
                sparkflash_model::format::NvFp4Wide::None => {}
                sparkflash_model::format::NvFp4Wide::Folded => {
                    self.plain(&format!("{name}.weight_scale_2"), DType::F32, vec![1]);
                    self.plain(&format!("{name}.input_scale"), DType::F32, vec![1]);
                }
                sparkflash_model::format::NvFp4Wide::Outer => {
                    self.plain(&format!("{name}.weight_amax"), DType::F32, vec![1]);
                    self.plain(
                        &format!("{name}.weight_outer_scale_denominator"),
                        DType::F32,
                        vec![1],
                    );
                }
            }
        }
    }

    /// The format this plan stores `weight_name` in, or `None` for a plain tensor.
    #[must_use]
    pub fn weight_format(&self, weight_name: &str) -> Option<StoredFormat> {
        self.scaled_weights.get(weight_name).copied()
    }

    fn plain(&mut self, name: &str, dtype: DType, shape: Vec<usize>) {
        self.insert(name.to_string(), dtype, shape);
    }

    fn push_globals(&mut self, config: &ModelConfig) {
        let names = STACK_TENSORS;
        self.plain(
            names.embed,
            DType::BF16,
            vec![config.vocab_size, config.dim],
        );
        self.plain(names.head, DType::BF16, vec![config.vocab_size, config.dim]);
        self.plain(names.norm, DType::BF16, vec![config.dim]);
        // The embedding row's RMSNorm gain (`embedding.norm = rms`).
        if config.stated().embedding_norm {
            self.plain(names.embed_norm, DType::BF16, vec![config.dim]);
        }
        // The block residual's head entry reads one query row before the final norm.
        if config.block_residual.is_some() {
            self.plain("head_res_query", DType::F32, vec![config.dim]);
        }
    }

    fn push_block(&mut self, prefix: &str, config: &ModelConfig, mtp: bool, layer: usize) {
        let dim = config.dim;
        let heads = config.n_heads * config.head_dim;
        let o_wide = config.o_groups * config.o_lora_rank;
        let (n_routed, n_activated) = if mtp {
            (
                config.dspark_n_routed_experts,
                config.dspark_n_activated_experts,
            )
        } else {
            (config.n_routed_experts, config.n_activated_experts)
        };
        let _ = n_activated;

        // A draft stage is MLA; a backbone block listed without its geometry is refused by the
        // parser and plans as MLA here, where the index check names what it lacks.
        let mixer = if mtp {
            Mixer::Mla
        } else {
            config.mixer(layer).unwrap_or(Mixer::Mla)
        };
        if let Mixer::Gqa(gqa) = mixer {
            // A grouped-query block: its four projections in the dense class (the query's
            // interleaving a gate head after each query head on a gated layer), the q/k norms'
            // gains BF16 where the layout states them, and none of MLA's low-rank query, latent,
            // grouped output, sink or norms.
            let query = gqa.heads * gqa.head_dim;
            let kv = gqa.kv_heads * gqa.head_dim;
            let names = GQA_TENSORS;
            for (name, out, r#in) in [
                (names.q, if gqa.gated { 2 * query } else { query }, dim),
                (names.k, kv, dim),
                (names.v, kv, dim),
                (names.o, dim, query),
            ] {
                self.dense(&format!("{prefix}.{}", matrix(name)), out, r#in);
            }
            if let Some(gate) = gqa.own_gate {
                let rows = match gate {
                    crate::config::OwnGate::Heads => gqa.heads,
                    crate::config::OwnGate::Channels => query,
                };
                self.dense(&format!("{prefix}.{}", matrix(names.g)), rows, dim);
            }
            if gqa.qk_norm == Some(true) {
                for norm in [names.q_norm, names.k_norm] {
                    self.plain(&format!("{prefix}.{norm}"), DType::BF16, vec![gqa.head_dim]);
                }
            }
        } else if let Mixer::Gdn(gdn) = mixer {
            // A Gated DeltaNet block: its five projections in the dense class, the conv, the
            // decay vectors and the gated norm BF16, and none of MLA's tensors.
            let key = gdn.key_heads * gdn.key_dim;
            let value = gdn.value_heads * gdn.value_dim;
            let mixed = 2 * key + value;
            let names = GDN_TENSORS;
            for (name, out, r#in) in [
                (names.qkv, mixed, dim),
                (names.z, value, dim),
                (names.b, gdn.value_heads, dim),
                (names.a, gdn.value_heads, dim),
                (names.out, dim, value),
            ] {
                self.dense(&format!("{prefix}.{}", matrix(name)), out, r#in);
            }
            self.plain(
                &format!("{prefix}.{}", names.conv),
                DType::BF16,
                vec![mixed, 1, gdn.conv],
            );
            for vector in [names.a_log, names.dt_bias] {
                self.plain(
                    &format!("{prefix}.{vector}"),
                    DType::BF16,
                    vec![gdn.value_heads],
                );
            }
            self.plain(
                &format!("{prefix}.{}", names.norm),
                DType::BF16,
                vec![gdn.value_dim],
            );
        } else if let Mixer::Kda(kda) = mixer {
            // A Kimi Delta Attention block, as GLM-5.3-Flash stores it, and none of MLA's
            // tensors.
            let width = kda.heads * kda.head_dim;
            let names = KDA_TENSORS;
            let bf16 = |plan: &mut Self, name: &str, shape: Vec<usize>| {
                plan.plain(&format!("{prefix}.{name}"), DType::BF16, shape);
            };
            for name in names.qkv {
                bf16(self, name, vec![width, dim]);
            }
            for name in names.conv {
                bf16(self, name, vec![width, 1, kda.conv]);
            }
            for [low, high] in [names.forget, names.gate] {
                bf16(self, low, vec![kda.head_dim, dim]);
                bf16(self, high, vec![width, kda.head_dim]);
            }
            bf16(self, names.b, vec![kda.heads, dim]);
            self.plain(
                &format!("{prefix}.{}", names.a_log),
                DType::F32,
                vec![kda.heads],
            );
            self.plain(
                &format!("{prefix}.{}", names.dt_bias),
                DType::F32,
                vec![width],
            );
            bf16(self, names.norm, vec![kda.head_dim]);
            bf16(self, names.out, vec![dim, width]);
        } else if let Mixer::Relative { geometry, windowed } = mixer {
            // A relative-attention block: its six projections in the dense class and the rest
            // BF16, and none of MLA's tensors.
            let names = RELATIVE_TENSORS;
            let query = geometry.heads * geometry.head_dim;
            let kv = geometry.kv_heads * geometry.head_dim;
            for (name, out, r#in) in [
                (names.q, query, dim),
                (names.k, kv, dim),
                (names.v, kv, dim),
                (names.o, dim, query),
                (names.rel, geometry.heads * geometry.d_rel, dim),
                (names.gate, query, dim),
                (names.sink, geometry.heads, dim),
            ] {
                self.dense(&format!("{prefix}.{}", matrix(name)), out, r#in);
            }
            let bf16 = |plan: &mut Self, name: &str, shape: Vec<usize>| {
                plan.plain(&format!("{prefix}.{name}"), DType::BF16, shape);
            };
            bf16(
                self,
                names.rel_bank,
                vec![geometry.d_rel, geometry.rel_extent],
            );
            bf16(self, names.q_clip, vec![geometry.heads, geometry.head_dim]);
            bf16(self, names.rel_clip, vec![geometry.heads, geometry.d_rel]);
            let kernel = config.short_conv.map_or(0, |conv| conv.kernel);
            if windowed {
                for name in names.conv {
                    bf16(self, name, vec![kv, 1, kernel]);
                }
            } else {
                for (taps, proj) in names.conv_taps.into_iter().zip(names.conv_proj) {
                    bf16(self, taps, vec![kernel, kv]);
                    bf16(self, proj, vec![geometry.kv_heads * kernel, dim]);
                }
                for norm in names.input_norms {
                    bf16(self, norm, vec![dim]);
                }
            }
        } else {
            self.dense(&format!("{prefix}.attn.wq_a"), config.q_lora_rank, dim);
            self.dense(&format!("{prefix}.attn.wq_b"), heads, config.q_lora_rank);
            self.dense(&format!("{prefix}.attn.wkv"), config.head_dim, dim);
            // wo_a is per group: each group projects its own slice of the head dimension, so the input
            // width is heads / o_groups (model.py:785-787). The scale grid is the 32x32 one;
            // convert.py:164 also accepts a 128x128 grid for this tensor, and only a real header says
            // which the release uses.
            self.dense(
                &format!("{prefix}.attn.wo_a"),
                o_wide,
                heads / config.o_groups,
            );
            self.dense(&format!("{prefix}.attn.wo_b"), dim, o_wide);
            self.plain(
                &format!("{prefix}.attn.attn_sink"),
                DType::F32,
                vec![config.n_heads],
            );
            self.plain(
                &format!("{prefix}.attn.q_norm.weight"),
                DType::BF16,
                vec![config.q_lora_rank],
            );
            self.plain(
                &format!("{prefix}.attn.kv_norm.weight"),
                DType::BF16,
                vec![config.head_dim],
            );
        }
        self.plain(
            &format!("{prefix}.attn_norm.weight"),
            DType::BF16,
            vec![dim],
        );
        self.plain(&format!("{prefix}.ffn_norm.weight"), DType::BF16, vec![dim]);
        if let (false, Some(conv)) = (mtp, config.short_conv) {
            for name in RELATIVE_TENSORS.out_conv {
                self.plain(
                    &format!("{prefix}.{name}"),
                    DType::BF16,
                    vec![dim, 1, conv.kernel],
                );
            }
        }

        // The block residual: the attention entry's bank (none at layer 0, whose entry is the
        // stream itself) and the FFN entry's query, in place of the hyper mixers.
        if let (false, Some(block)) = (mtp, config.block_residual.as_ref()) {
            let count = block.attention_queries.get(layer).copied().unwrap_or(0);
            if count > 0 {
                let shape = if count == 1 {
                    vec![dim]
                } else {
                    vec![count, dim]
                };
                self.plain(&format!("{prefix}.attn_res_query"), DType::F32, shape);
            }
            self.plain(&format!("{prefix}.ffn_res_query"), DType::F32, vec![dim]);
        } else {
            self.push_hyper(prefix, config);
        }
        self.push_ffn(prefix, config, mtp, layer, n_routed);
    }

    fn push_hyper(&mut self, prefix: &str, config: &ModelConfig) {
        let dim = config.dim;
        // mHC: mix_hc = (2 + n) * n coefficients, over a stream of n * d values, plus one bias
        // per coefficient and three scalars (pre, post, comb). docs/architecture/02-mhc.md.
        let n = config.hc_mult;
        let mix_hc = (2 + n) * n;
        let hc_dim = n * dim;
        for twin in ["attn", "ffn"] {
            self.plain(
                &format!("{prefix}.hc_{twin}_fn"),
                DType::F32,
                vec![mix_hc, hc_dim],
            );
            self.plain(
                &format!("{prefix}.hc_{twin}_base"),
                DType::F32,
                vec![mix_hc],
            );
            self.plain(&format!("{prefix}.hc_{twin}_scale"), DType::F32, vec![3]);
        }
    }

    fn push_ffn(
        &mut self,
        prefix: &str,
        config: &ModelConfig,
        mtp: bool,
        layer: usize,
        n_routed: usize,
    ) {
        let dim = config.dim;
        // A dense-FFN block carries one gated MLP in the dense class and no router or experts.
        if !mtp && config.dense_ffn_layers.contains(&layer) {
            let inter = config.dense_inter_dim;
            self.dense(&format!("{prefix}.ffn.w1"), inter, dim);
            self.dense(&format!("{prefix}.ffn.w2"), dim, inter);
            self.dense(&format!("{prefix}.ffn.w3"), inter, dim);
            return;
        }

        // The router weight carries no scale in the index, so it is not block-scaled (see the
        // module documentation): BF16 here, settled against a real header in a later slice.
        self.plain(
            &format!("{prefix}.ffn.gate.weight"),
            DType::BF16,
            vec![n_routed, dim],
        );
        // The selection bias exists where the architecture routes with one (noaux_tc); a router
        // that selects on its scores alone has none in the checkpoint.
        if !config.stated().unbiased_router {
            self.plain(
                &format!("{prefix}.ffn.gate.bias"),
                DType::F32,
                vec![n_routed],
            );
        }
        // The image-span routing bias exists only where there is a vision tower: model.py:807 creates
        // it inside the `vision_enabled` branch. A config without vision has no such tensor in the
        // checkpoint, so planning one unconditionally would make the plan demand a tensor that cannot
        // exist. The released configuration has vision; the test configuration deliberately does not,
        // which is what exercises this condition.
        if config.image_routing_bias() {
            self.plain(
                &format!("{prefix}.ffn.gate.bias_vl"),
                DType::F32,
                vec![n_routed],
            );
        }

        // The one shared expert is a dense FP8 Linear set, not an FP4 expert set; a stack
        // without one plans none.
        let inter = config.moe_inter_dim * config.n_shared_experts;
        if inter > 0 {
            self.dense(&format!("{prefix}.ffn.shared_experts.w1"), inter, dim);
            self.dense(&format!("{prefix}.ffn.shared_experts.w2"), dim, inter);
            self.dense(&format!("{prefix}.ffn.shared_experts.w3"), inter, dim);
        }
        // A gated shared expert's gate is one unquantised row (`moe.shared_gate = sigmoid`).
        if config.stated().shared_gate {
            self.plain(
                &format!("{prefix}.ffn.shared_gate.weight"),
                DType::BF16,
                vec![1, dim],
            );
        }

        for expert in 0..n_routed {
            if config.stated().interleaved_gate_up {
                self.expert(
                    &routed_matrix(prefix, expert, ExpertLeaf::GateUp),
                    2 * inter_for_expert(config),
                    dim,
                    mtp,
                    layer,
                );
                self.expert(
                    &routed_matrix(prefix, expert, ExpertLeaf::Down),
                    dim,
                    inter_for_expert(config),
                    mtp,
                    layer,
                );
                continue;
            }
            self.expert(
                &routed_matrix(prefix, expert, ExpertLeaf::Gate),
                inter_for_expert(config),
                dim,
                mtp,
                layer,
            );
            self.expert(
                &routed_matrix(prefix, expert, ExpertLeaf::Down),
                dim,
                inter_for_expert(config),
                mtp,
                layer,
            );
            self.expert(
                &routed_matrix(prefix, expert, ExpertLeaf::Up),
                inter_for_expert(config),
                dim,
                mtp,
                layer,
            );
        }
        let _ = layer;
    }

    fn push_compressor(&mut self, prefix: &str, config: &ModelConfig, layer: usize) {
        if !config.kv_source_layers.contains(&layer) {
            return;
        }
        // No `.scale` companion exists for any compressor tensor, so these are BF16.
        self.plain(
            &format!("{prefix}.attn.compressor.wkv.weight"),
            DType::BF16,
            vec![config.head_dim, config.dim],
        );
        self.plain(
            &format!("{prefix}.attn.compressor.norm.weight"),
            DType::BF16,
            vec![config.head_dim],
        );
        let ratio = config.compress_ratios.get(layer).copied().unwrap_or(0);
        if ratio > 1 {
            self.plain(
                &format!("{prefix}.attn.compressor.wgate.weight"),
                DType::BF16,
                vec![config.head_dim, config.dim],
            );
        }
    }

    fn push_indexer(&mut self, prefix: &str, config: &ModelConfig, layer: usize) {
        if !config.index_source_layers.contains(&layer) {
            return;
        }
        if config.gqa_layers.contains(&layer) {
            // A grouped-query layer's indexer is the mean-pooled one (doc 09 Q3); one whose
            // layout states no pool arithmetic plans nothing and its forward refuses it.
            if config.stated().index_mean_pool {
                let names = GQA_TENSORS;
                let width = config.index_head_dim;
                self.plain(
                    &format!("{prefix}.{}", names.index_qk),
                    DType::BF16,
                    vec![(config.index_n_heads + 1) * width, config.dim],
                );
                for norm in [names.index_q_norm, names.index_k_norm] {
                    self.plain(&format!("{prefix}.{norm}"), DType::BF16, vec![width]);
                }
            }
            return;
        }
        self.dense(
            &format!("{prefix}.attn.indexer.wq_b"),
            config.index_n_heads * config.index_head_dim,
            config.q_lora_rank,
        );
        self.plain(
            &format!("{prefix}.attn.indexer.weights_proj.weight"),
            DType::BF16,
            vec![config.index_n_heads, config.dim],
        );
        // Only a layer that owns the main KV projection publishes index keys.
        if config.kv_source_layers.contains(&layer) {
            self.plain(
                &format!("{prefix}.attn.indexer.wk.weight"),
                DType::BF16,
                vec![config.index_head_dim, config.head_dim],
            );
            self.plain(
                &format!("{prefix}.attn.indexer.k_norm.weight"),
                DType::BF16,
                vec![config.index_head_dim],
            );
        }
    }

    fn push_engram(&mut self, prefix: &str, config: &ModelConfig, layer: usize) {
        let Some(position) = config.engram_layer_ids.iter().position(|&l| l == layer) else {
            return;
        };
        let rows = config.engram_num_embeddings[position];
        let width = config.engram_head_dim;
        self.insert(
            format!("{prefix}.engram.embed.weight"),
            DType::F8E4M3,
            vec![rows, width],
        );
        self.insert(
            format!("{prefix}.engram.embed.scale"),
            DType::F8E8M0,
            vec![rows, width.div_ceil(crate::dtype::SCALE_BLOCK)],
        );
        // One hash column per n-gram order above the unigram: `n_hash_cols = (max_ngram_size - 1)`,
        // and each column contributes one head row of `engram_head_dim`, so the fetched width is
        // `(max_ngram_size - 1) * n_heads * head_dim` (model.py:344-345). Deriving it rather than
        // writing 3 matters: the released configuration has max_ngram_size 4 and so happens to give
        // 3, while the test configuration in this crate has 2 and gives 1, so a hardcoded 3 would be
        // wrong for it.
        let fetched = (config.engram_max_ngram_size - 1) * config.engram_n_heads * width;
        // The Engram table's own format is a model fact, not the dense class's: E4M3 codes with
        // one ue8m0 scale a 32-value block (model.py:345). A release that stores its linears as
        // FP8 tiles still stores this table the released way.
        self.scaled(
            &format!("{prefix}.engram.wkv"),
            StoredFormat::MXFP8_32,
            config.dim * (config.hc_mult + 1),
            fetched,
        );
        // BF16, not F32: the two gate weights are created with no dtype (model.py:347-348) and the
        // Engram is built at model.py:932, outside the `set_dtype(torch.float32)` block that opens at
        // model.py:940, so they take the ambient bf16 default. They are cast to fp32 where they are
        // multiplied (model.py:356), which is a use, not a storage format. The byte identity pins it:
        // as F32 they would be 163,840 B - four [4, 5120] tensors - too large by that much for the
        // plan plus the image path to sum to the released total_size.
        self.plain(
            &format!("{prefix}.engram.q_weight"),
            DType::BF16,
            vec![config.hc_mult, config.dim],
        );
        self.plain(
            &format!("{prefix}.engram.k_weight"),
            DType::BF16,
            vec![config.hc_mult, config.dim],
        );
    }

    fn push_ple(&mut self, prefix: &str, config: &ModelConfig, layer: usize) {
        let Some(ple) = config
            .ple
            .as_ref()
            .filter(|ple| ple.layers.contains(&layer))
        else {
            return;
        };
        let names = PLE_TENSORS;
        let width = config.hc_mult * config.dim;
        self.plain(
            &format!("{prefix}.{}", names.key_proj),
            DType::BF16,
            vec![width, ple.embed_dim],
        );
        self.plain(
            &format!("{prefix}.{}", names.value_proj),
            DType::BF16,
            vec![config.dim, ple.embed_dim],
        );
        for norm in [names.norm_key, names.norm_query, names.norm_conv] {
            self.plain(&format!("{prefix}.{norm}"), DType::BF16, vec![width]);
        }
        self.plain(
            &format!("{prefix}.{}", names.conv),
            DType::BF16,
            vec![width, 1, ple.conv_kernel],
        );
        self.plain(
            &format!("{prefix}.{}", names.multipliers),
            DType::I64,
            vec![ple.ngram_size],
        );
        for constants in [names.head_offsets, names.head_sizes] {
            self.plain(
                &format!("{prefix}.{constants}"),
                DType::I64,
                vec![ple.heads()],
            );
        }
        self.plain(
            &format!("{prefix}.{}", names.table_scale),
            DType::BF16,
            vec![1],
        );
        for shard in 0..ple.shards {
            self.plain(
                &format!("{prefix}.{}", names.shard(shard)),
                DType::F8E4M3,
                vec![ple.shard_rows(), ple.head_dim()],
            );
        }
    }

    fn push_mtp_extras(&mut self, prefix: &str, config: &ModelConfig, stage: usize) {
        let dim = config.dim;
        if stage == 0 {
            // One backbone target layer contributes one hidden state, so the projection input is
            // `len(dspark_target_layer_ids) * dim` (model.py:1113), not a hardcoded multiple. The
            // released configuration has three targets and the test configuration has one.
            self.dense(
                &format!("{prefix}.main_proj"),
                dim,
                config.dspark_target_layer_ids.len() * dim,
            );
            self.plain(
                &format!("{prefix}.main_norm.weight"),
                DType::BF16,
                vec![dim],
            );
        }
        if stage + 1 == config.n_mtp_layers {
            self.plain(&format!("{prefix}.norm.weight"), DType::BF16, vec![dim]);
            let rank = config.dspark_markov_rank;
            self.plain(
                &format!("{prefix}.markov_head.embed.weight"),
                DType::BF16,
                vec![config.vocab_size, rank],
            );
            self.plain(
                &format!("{prefix}.markov_head.head.weight"),
                DType::BF16,
                vec![config.vocab_size, rank],
            );
            self.plain(
                &format!("{prefix}.confidence_head.proj.weight"),
                DType::BF16,
                vec![1, dim + rank],
            );
        }
    }

    /// Every entry, in plan order.
    pub fn specs(&self) -> &[TensorSpec] {
        &self.specs
    }

    /// One entry by name.
    pub fn get(&self, name: &str) -> Option<&TensorSpec> {
        self.by_name.get(name).map(|&i| &self.specs[i])
    }

    /// Whether the plan holds a tensor with that name.
    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// How many tensors the plan holds.
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Whether the plan is empty. Never true for a real configuration; present because a plan is a
    /// collection and the lint asks for it.
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// Every name, in plan order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.specs.iter().map(|s| s.name.as_str())
    }

    /// The number of logical elements over every tensor in the plan.
    pub fn total_elements(&self) -> u128 {
        self.specs.iter().map(TensorSpec::elements).sum()
    }

    /// The number of bytes over every tensor in the plan, packing included.
    pub fn total_bytes(&self) -> u128 {
        self.specs.iter().map(TensorSpec::storage_bytes).sum()
    }

    /// The entries whose name starts with `prefix`.
    pub fn under(&self, prefix: &str) -> impl Iterator<Item = &TensorSpec> {
        self.specs
            .iter()
            .filter(move |s| s.name.starts_with(prefix))
    }
}

/// The intermediate width of one routed expert: `moe_inter_dim`, independent of the shared expert.
fn inter_for_expert(config: &ModelConfig) -> usize {
    config.moe_inter_dim
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use crate::dtype::DType;

    #[test]
    fn a_retired_expert_format_name_is_refused_by_name() {
        for declared in ["nvfp4-inkling", "nvfp4-inkling@0-3,mx-fp8-row@4-7"] {
            let mut config = ModelConfig::tiny();
            config.n_layers = 8;
            config.n_mtp_layers = 0;
            config.dspark_target_layer_ids.clear();
            config.compress_ratios = vec![0; 8];
            config.expert_dtype = declared.to_owned();
            let error = config.validate().expect_err("a retired name");
            assert!(
                error.to_string().contains("nvfp4-outer"),
                "{declared}: {error}"
            );
        }
    }

    #[test]
    fn a_joint_declaration_states_one_expert_format_a_block_range() {
        let mut config = ModelConfig::tiny();
        config.n_layers = 8;
        config.n_mtp_layers = 0;
        config.dspark_target_layer_ids.clear();
        config.compress_ratios = vec![0; 8];
        config.expert_dtype = "nvfp4-folded@0-3,mx-fp8-row@4-7".to_owned();
        config.validate().expect("the joint declaration validates");
        assert_eq!(
            config.expert_format_at(0),
            Some(sparkflash_model::format::StoredFormat::NVFP4_FOLDED_16)
        );
        assert_eq!(
            config.expert_format_at(4),
            Some(sparkflash_model::format::StoredFormat::MXFP8_ROW_32)
        );
        let plan = TensorPlan::language_model(&config);
        let dtype = |layer: usize| {
            plan.get(&format!("layers.{layer}.ffn.experts.0.w1.weight"))
                .expect("the layer's expert is planned")
                .dtype
        };
        assert_eq!(dtype(0), DType::F4E2M1);
        assert_eq!(dtype(3), DType::F4E2M1);
        assert_eq!(dtype(4), DType::F8E4M3);
        assert_eq!(dtype(7), DType::F8E4M3);
        assert!(
            plan.contains("layers.0.ffn.experts.0.w1.input_scale"),
            "the NVFP4 layers carry their convention companions"
        );
        assert!(
            !plan.contains("layers.4.ffn.experts.0.w1.input_scale"),
            "the row-scaled layers do not"
        );
    }
}

#[cfg(test)]
mod routed_name_tests {
    use super::*;

    #[test]
    fn a_routed_weight_reads_back_the_name_the_plan_spells() {
        let name = format!("{}.weight", routed_matrix("layers.7", 3, ExpertLeaf::Down));
        assert_eq!(routed_weight(&name), Some(RoutedWeight { block: Some(7) }));
        let draft = format!("{}.weight", routed_matrix("mtp.0", 0, ExpertLeaf::Gate));
        assert_eq!(routed_weight(&draft), Some(RoutedWeight { block: None }));
        let scale = format!("{}.scale", routed_matrix("layers.7", 3, ExpertLeaf::Up));
        assert_eq!(routed_weight(&scale), None);
        assert_eq!(routed_weight("layers.7.ffn.shared_experts.w2.weight"), None);
        assert_eq!(routed_weight("layers.7.attn.wq_a.weight"), None);
    }
}
