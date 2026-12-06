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

//! A described checkpoint's values: the model-wide value object filled from the facts its
//! description carries, so the device forward and the host reference open any checkpoint a layout
//! describes from one reading.

use std::collections::BTreeMap;

use sparkflash_model::format::StoredFormat;
use sparkflash_model::{Architecture, FactValue};

use crate::config::ModelConfig;

/// A fact the description does not carry, or one of the wrong type, named.
pub type ConfigError = String;

fn int(facts: &BTreeMap<String, FactValue>, name: &str) -> Result<usize, ConfigError> {
    facts
        .get(name)
        .and_then(FactValue::as_integer)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| format!("the plan carries no non-negative integer fact `{name}`"))
}

fn opt_int(facts: &BTreeMap<String, FactValue>, name: &str) -> Option<usize> {
    facts
        .get(name)
        .and_then(FactValue::as_integer)
        .and_then(|value| usize::try_from(value).ok())
}

fn float(facts: &BTreeMap<String, FactValue>, name: &str) -> Result<f64, ConfigError> {
    facts
        .get(name)
        .and_then(FactValue::as_float)
        .ok_or_else(|| format!("the plan carries no numeric fact `{name}`"))
}

fn opt_float(facts: &BTreeMap<String, FactValue>, name: &str) -> Option<f64> {
    facts.get(name).and_then(FactValue::as_float)
}

fn text(facts: &BTreeMap<String, FactValue>, name: &str) -> Result<String, ConfigError> {
    facts
        .get(name)
        .and_then(FactValue::as_text)
        .map(str::to_owned)
        .ok_or_else(|| format!("the plan carries no text fact `{name}`"))
}

fn integers(facts: &BTreeMap<String, FactValue>, name: &str) -> Result<Vec<usize>, ConfigError> {
    match facts.get(name) {
        Some(FactValue::Integers(values)) => values
            .iter()
            .map(|value| {
                usize::try_from(*value)
                    .map_err(|_| format!("the fact `{name}` carries a negative value"))
            })
            .collect(),
        _ => Err(format!("the plan carries no integer-list fact `{name}`")),
    }
}

fn boolean(facts: &BTreeMap<String, FactValue>, name: &str, default: bool) -> bool {
    match facts.get(name) {
        Some(FactValue::Bool(value)) => *value,
        _ => default,
    }
}

/// The wiring facts a layout states that are not part sizes: how a part computes (its form, the
/// type a value is held in, the fold at the head). An arm that runs none of a stated value must
/// refuse the description by that name, never run its own arithmetic in the model's place.
const WIRING_FLAGS: [&str; 2] = [
    "language.indexer.pool_compress",
    "language.draft.indexer_shared",
];

fn wiring_value(value: &FactValue) -> String {
    match value {
        FactValue::Text(text) => text.clone(),
        FactValue::Bool(flag) => flag.to_string(),
        other => format!("{other:?}"),
    }
}

/// The wiring the base runs today, on the host and on the device: the single-latent MLA, each
/// sublayer's collapse through the previous sublayer's mix and the head fold through the last
/// pre-mix, the shared f32 KDA body, f32 norm and router sums.
pub const BASE_RUNS: [(&str, &str); 9] = [
    ("language.mla_attention.form", "latent"),
    (
        "language.manifold_hyper_connection.collapse",
        "previous_mix",
    ),
    (
        "language.manifold_hyper_connection.head_fold",
        "last_pre_mix",
    ),
    ("language.kda_scan.decay", "f32"),
    ("language.kda_scan.recurrence", "f32"),
    ("language.kda_scan.state", "f32"),
    ("language.kda_scan.output_norm", "f32"),
    ("language.rms_norm.accumulate", "f32"),
    ("language.moe.router_dtype", "float32"),
];

/// The wiring the host's whole-model forward runs: the base's, and the described forms it has
/// built beside them ([crate::forward]'s `stated` and `absorbed` modules). Each sublayer's
/// own-mix collapse, the mean head fold, the BF16 stream (every module output, norm and stream
/// update in BF16, f32 where the producer casts), f32 mix inputs and coefficients, the absorbed
/// MLA with its f32 softmax and query-typed probabilities, and the pooled indexer with f32
/// scores and pool softmax. `draft.indexer_shared` is the draft's selection; the host drafts
/// only through DSpark target layers, and a stack without them drafts nothing here. The
/// grouped-query body's sigmoid output gate, per-head RMS q/k norm and f32 softmax (doc 09 Q1).
/// The low-rank gated residual at the shared host body's f32 (doc 09 H); its stream-typed
/// coefficients are the one bit change's (N3) and stay refused until then. A zero-centred norm
/// gain, multiplied in f32 on an f32 stream. The f32 softmax router (the value table's
/// `score_func`) and the shared expert's sigmoid gate on an f32 stream (doc 09 M1-M2). The
/// block-attention residual's gain-free entry norm, on the shared host body (doc 09 R). Relative
/// attention's log scaling on its full layers, and the short convolutions: static on every
/// sublayer's output and a windowed layer's keys and values, dynamic on a full layer's (doc 09
/// A, C). The sigmoid router with a learned selection-only bias and the selected scores' shares
/// (the value table's `score_func`, `norm_topk_prob` and `route_scale`, each checked against the
/// fact), interleaved gate and up rows, the softcapped SwiGLU's sigmoid over the uncapped gate,
/// and the embedding's RMSNorm (doc 09 M). A draft stage's mean stream fold at its entry (doc 09
/// D1) or its projection of each stream (D163): the host drafts nothing through a stage, and the device's stage drafter runs it. The
/// block-attention residual's BF16 layer boundary, with the producer's types inside the layer
/// (D128: f32 mixes and residual, BF16 module outputs, the norm's f32 product rounded once).
/// A plain norm gain, and on a BF16 stream the gain multiplying the input-typed normalised row
/// (the Hugging Face decoders' RMSNorm, D138).
pub const HOST_RUNS: [(&str, &str); 55] = [
    BASE_RUNS[0],
    BASE_RUNS[1],
    BASE_RUNS[2],
    BASE_RUNS[3],
    BASE_RUNS[4],
    BASE_RUNS[5],
    BASE_RUNS[6],
    BASE_RUNS[7],
    BASE_RUNS[8],
    ("language.mla_attention.form", "absorbed"),
    ("language.mla_attention.probabilities", "query"),
    ("language.mla_attention.softmax", "f32"),
    ("language.manifold_hyper_connection.collapse", "own_mix"),
    ("language.manifold_hyper_connection.head_fold", "mean"),
    ("language.manifold_hyper_connection.coefficients", "f32"),
    ("language.manifold_hyper_connection.mix_input", "f32"),
    (
        "language.manifold_hyper_connection.stream_update",
        "bfloat16",
    ),
    (
        "language.block_attention_residual.stream_update",
        "bfloat16",
    ),
    ("language.sparse_indexer.scores", "f32"),
    ("language.sparse_indexer.pool_softmax", "f32"),
    ("language.indexer.pool_compress", "true"),
    ("language.draft.indexer_shared", "true"),
    ("language.gqa_attention.gate_activation", "sigmoid"),
    ("language.gqa_attention.qk_norm", "rms"),
    ("language.gqa_attention.softmax", "f32"),
    ("language.hyper_connection.form", "low_rank"),
    ("language.hyper_connection.widen", "repeat"),
    ("language.hyper_connection.collapse", "own_mix"),
    ("language.hyper_connection.inject", "two_sigmoid"),
    ("language.hyper_connection.head_fold", "mixer"),
    ("language.hyper_connection.draft_fold", "mean"),
    ("language.hyper_connection.draft_fold", "each"),
    ("language.rms_norm.weight", "zero_centred"),
    ("language.rms_norm.weight", "plain"),
    ("language.rms_norm.weight_multiply", "f32"),
    ("language.rms_norm.weight_multiply", "input"),
    ("language.moe.router", "softmax"),
    ("language.moe.router_softmax", "f32"),
    ("language.moe.shared_gate", "sigmoid"),
    ("language.sparse_indexer.pool", "mean"),
    ("language.sparse_indexer.pool_accumulate", "f32"),
    ("language.sparse_indexer.pool_rotation", "block_start"),
    ("language.sparse_indexer.score", "relu_sum"),
    ("language.sparse_indexer.selection", "blocks_and_tail"),
    ("language.block_attention_residual.normalize", "true"),
    ("language.relative_attention.log_scaling_layers", "full"),
    ("language.short_conv.branch_outputs", "static"),
    ("language.short_conv.full_kv", "dynamic"),
    ("language.short_conv.sliding_kv", "static"),
    ("language.moe.router", "sigmoid"),
    ("language.moe.selection_bias", "learned"),
    ("language.moe.router_weights", "selected_share"),
    ("language.moe.gate_up", "interleaved"),
    (
        "language.softcapped_activation.sigmoid_input",
        "uncapped_gate",
    ),
    ("language.embedding.norm", "rms"),
];

/// The stated facts a stack's crate ran at its own arithmetic (doc 09 N3): the gated delta scan's
/// input-typed beta, f32 decay, recurrence and state, its output norm's plain gain multiplied in
/// the input type behind an f32 gate, its L2 q/k norm; the grouped-query body's query-typed
/// rotation and probabilities; the low-rank residual's BF16 coefficients and stream; the router's
/// logit weights; the head's BF16 logits; the static NVFP4 activations; and an FP8 tile
/// release's dynamic activations, each 128-wide input tile quantised at run time, which the
/// dense crate kept f32 (W8A16). The host runs them the producer's way
/// ([host_typed_runs]), and so does the device's stated walk; the named opt-out
/// `diagnostics.crate_arithmetic` (`SPARKFLASH_CRATE_ARITHMETIC=1`) runs them the crate's way on
/// both. Under the opt-out the description keeps the crate's f32 stream
/// and wide expert inputs on host and device alike ([crate_arithmetic]). A stack that states one
/// beside no stream type is refused by name ([refuse_unstreamed_types]): the dynamic tile is the
/// stated stream's (`StatedWiring::activation_tile`).
pub const CRATE_ARITHMETIC: [(&str, &str); 16] = [
    ("language.gdn_scan.beta", "input"),
    ("language.gdn_scan.decay", "f32"),
    ("language.gdn_scan.output_norm_gate", "f32"),
    ("language.gdn_scan.output_norm_weight", "plain"),
    ("language.gdn_scan.output_norm_weight_multiply", "input"),
    ("language.gdn_scan.qk_norm", "l2"),
    ("language.gdn_scan.recurrence", "f32"),
    ("language.gdn_scan.state", "f32"),
    ("language.gqa_attention.probabilities", "query"),
    ("language.gqa_attention.rotation", "query"),
    ("language.hyper_connection.coefficients", "bfloat16"),
    ("language.hyper_connection.stream_update", "bfloat16"),
    ("language.lm_head.logits", "bfloat16"),
    ("language.moe.router_weights", "logits"),
    ("language.quantize.activations", "nvfp4_static"),
    ("language.quantize.activations", "dynamic"),
];

/// What the host forward runs: [HOST_RUNS] and, in the producer's types, [CRATE_ARITHMETIC].
#[must_use]
pub fn host_typed_runs() -> Vec<(&'static str, &'static str)> {
    HOST_RUNS.iter().chain(&CRATE_ARITHMETIC).copied().collect()
}

/// Wiring the host forward runs ahead of the device (doc 12 L2): Laguna's own-projection
/// softplus gate in both forms, and its BF16 MoE steps (logits rounded before the score function,
/// a BF16 combine, the route scale on the routed sum). The device's stated walk reads
/// [host_typed_runs] alone, so it refuses these by name until its kernels run them (doc 12 L3).
pub const HOST_AHEAD: [(&str, &str); 6] = [
    ("language.gqa_attention.gate_activation", "softplus"),
    ("language.gqa_attention.gate_form", "own_heads"),
    ("language.gqa_attention.gate_form", "own_channels"),
    ("language.moe.router_logits", "bfloat16"),
    ("language.moe.combine", "bfloat16"),
    ("language.moe.route_scale", "routed_sum"),
];

/// What the host forward runs: [host_typed_runs] and [HOST_AHEAD].
#[must_use]
pub fn host_forward_runs() -> Vec<(&'static str, &'static str)> {
    let mut runs = host_typed_runs();
    runs.extend(HOST_AHEAD);
    runs
}

/// The host runs [CRATE_ARITHMETIC] in the producer's types, which are a BF16 stream's: a stack
/// that states them and no stream type (`config` has none) would have them accepted and run
/// wide, so it is refused by name, unless the opt-out `diagnostics.crate_arithmetic` asks for the
/// crate's arithmetic.
///
/// # Errors
/// The typed facts stated beside no stream type.
fn refuse_unstreamed_types(
    facts: &BTreeMap<String, FactValue>,
    config: &ModelConfig,
) -> Result<(), ConfigError> {
    if config.stated().bf16_stream || crate_arithmetic() {
        return Ok(());
    }
    let typed: Vec<String> = CRATE_ARITHMETIC
        .iter()
        .filter(|(name, value)| facts.get(*name).and_then(FactValue::as_text) == Some(*value))
        .map(|(name, value)| format!("{name} = {value}"))
        .collect();
    if typed.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "the host forward runs the producer's types ({}) on a BF16 stream, and the layout \
             states no stream type for them (language.hyper_connection.stream_update)",
            typed.join(", ")
        ))
    }
}

/// Whether the profile names the opt-out `diagnostics.crate_arithmetic`: the stated facts a
/// crate ran its own way run the crate's way ([CRATE_ARITHMETIC]).
#[must_use]
pub fn crate_arithmetic() -> bool {
    sparkflash_model::profile::peek()
        .diagnostics
        .crate_arithmetic
        .unwrap_or(false)
}

/// The static NVFP4 rule each backbone layer's routed experts take when the layout states it
/// (`quantize.activations = nvfp4_static`, doc 09 N3): the release's group must state
/// `dynamic = false`, `num_bits = 4` and `group_size = 16`, and the backbone's experts must be
/// stored NVFP4; the draft stage's experts are another group's and take none. Under the opt-out
/// `diagnostics.crate_arithmetic` the experts read wide inputs, as the crate's did.
///
/// # Errors
/// A stated static rule whose group or expert format is not the one the rule runs, by name.
fn stated_static_rules(
    facts: &BTreeMap<String, FactValue>,
    architecture: &Architecture,
) -> Result<Vec<Option<sparkflash_model::format::ActivationRule>>, ConfigError> {
    let stated = facts
        .get("language.quantize.activations")
        .and_then(FactValue::as_text);
    if stated != Some("nvfp4_static") || crate_arithmetic() {
        return Ok(Vec::new());
    }
    let dynamic = match facts.get("language.quantize.activation_dynamic") {
        Some(FactValue::Bool(dynamic)) => Some(*dynamic),
        _ => None,
    };
    let bits = opt_int(facts, "language.quantize.activation_bits");
    let group = opt_int(facts, "language.quantize.activation_group");
    if dynamic != Some(false) || bits != Some(4) || group != Some(16) {
        return Err(format!(
            "the layout states language.quantize.activations = nvfp4_static over a group of \
             dynamic {dynamic:?}, {bits:?} bits and blocks of {group:?}; the static rule is \
             calibrated (dynamic false), 4 bits in blocks of 16"
        ));
    }
    if !matches!(
        architecture.quantization.expert_format,
        sparkflash_model::architecture::WeightFormat::NvFp4 { .. }
    ) {
        return Err(format!(
            "the layout states language.quantize.activations = nvfp4_static and the experts are \
             stored {:?}; the static rule's scales are an NVFP4 expert's",
            architecture.quantization.expert_format
        ));
    }
    Ok(architecture
        .layers
        .iter()
        .map(|layer| {
            matches!(layer.ffn, sparkflash_model::architecture::Ffn::Moe(_))
                .then_some(sparkflash_model::format::ActivationRule::Nvfp4Static)
        })
        .collect())
}

/// Refuse every stated wiring fact whose value is not in `runs` (`(fact, value)` pairs): a
/// `language.<part>.<name>` fact, and the pooled indexer's and the shared draft selection's flags
/// when they are on. An arm passes what it computes; a fact it has not built is named, with the
/// value the model states.
///
/// # Errors
/// The facts the arm does not run, joined into one refusal.
pub fn refuse_unrun_wiring(
    facts: &BTreeMap<String, FactValue>,
    arm: &str,
    runs: &[(&str, &str)],
) -> Result<(), ConfigError> {
    let mut unrun = Vec::new();
    for (name, value) in facts {
        let wiring = WIRING_FLAGS.contains(&name.as_str())
            || name
                .strip_prefix("language.")
                .and_then(|rest| rest.split_once('.'))
                .is_some_and(|(part, _)| sparkflash_model::Part::parse(part).is_some());
        // A number is a part's parameter, read through the value table by the arm that runs
        // the part; only how a part computes is wiring.
        if !wiring
            || matches!(
                value,
                FactValue::Bool(false) | FactValue::Integer(_) | FactValue::Float(_)
            )
        {
            continue;
        }
        let value = wiring_value(value);
        if !runs
            .iter()
            .any(|(fact, ran)| *fact == name.as_str() && *ran == value)
        {
            unrun.push(format!("{name} = {value}"));
        }
    }
    if unrun.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{arm} does not run what the description states: {}",
            unrun.join(", ")
        ))
    }
}

/// A stack's grouped-query geometries: its full layers' and its windowed layers' (doc 12 G3),
/// which share the key/value heads, head width, gate and q/k norm and differ in their heads,
/// window and rotary.
struct GqaGeometries {
    full: Option<crate::config::GqaGeometry>,
    windowed: Option<crate::config::GqaGeometry>,
}

/// The YaRN scaling a grouped-query geometry states (`scaled`, doc 12 G4), from the stack-wide
/// YaRN facts. A stated scaling without its attention factor is refused by name: the factor
/// multiplies the cosine and sine, and the producer's default for it depends on fields the
/// description does not carry.
///
/// # Errors
/// A missing YaRN fact.
fn gqa_yarn(
    facts: &BTreeMap<String, FactValue>,
    scaled: &str,
) -> Result<Option<crate::config::GqaYarn>, ConfigError> {
    if !boolean(facts, scaled, false) {
        return Ok(None);
    }
    let attention_factor = opt_float(facts, "rope_attention_factor").ok_or_else(|| {
        format!(
            "the description states a YaRN-scaled grouped-query rotary (`{scaled}`) and no \
             attention factor (`rope_attention_factor`)"
        )
    })?;
    Ok(Some(crate::config::GqaYarn {
        factor: float(facts, "rope_factor")?,
        original: int(facts, "original_seq_len")?,
        beta_fast: float(facts, "beta_fast")?,
        beta_slow: float(facts, "beta_slow")?,
        attention_factor,
    }))
}

/// The grouped-query geometries from the facts: the full layers' (`gqa_*`) and, when the stack
/// slides some, the windowed layers' (`gqa_windowed_*`), each with its own heads, window, rotary
/// and scaling. The output gate is Qwen's query-carried sigmoid (`gated`) or a projection of its
/// own (`gqa_gate_form`), and a stated activation must be that form's.
///
/// # Errors
/// A missing fact, a q/k norm or gate the base does not know, or a gate whose stated activation
/// is not its form's.
fn gqa_geometries(
    facts: &BTreeMap<String, FactValue>,
    architecture: &Architecture,
) -> Result<GqaGeometries, ConfigError> {
    if facts.get("gqa_layers").is_none() {
        if facts.contains_key("gqa_windowed_layers") {
            return Err("the description states windowed grouped-query layers and no grouped-query geometry (`gqa_layers`)".to_owned());
        }
        return Ok(GqaGeometries {
            full: None,
            windowed: None,
        });
    }
    let gated = boolean(facts, "gqa_output_gate", false);
    let own_gate = match facts.get("gqa_gate_form").and_then(FactValue::as_text) {
        None => None,
        Some("own_heads") => Some(crate::config::OwnGate::Heads),
        Some("own_channels") => Some(crate::config::OwnGate::Channels),
        Some(other) => {
            return Err(format!(
                "the description states the grouped-query gate form `{other}`; the base knows \
                 the query-carried gate and `own_heads` and `own_channels`"
            ));
        }
    };
    if own_gate.is_some() && !gated {
        return Err("the description states a grouped-query gate form (`gqa_gate_form`) and no output gate (`gqa_output_gate`)".to_owned());
    }
    let activation = facts
        .get("language.gqa_attention.gate_activation")
        .and_then(FactValue::as_text);
    let wanted = if own_gate.is_some() { "softplus" } else { "sigmoid" };
    if gated
        && let Some(activation) = activation
        && activation != wanted
    {
        return Err(format!(
            "the layout states the grouped-query gate activation `{activation}`; the \
             description's {} gate takes `{wanted}`",
            if own_gate.is_some() {
                "own-projection"
            } else {
                "query-carried"
            }
        ));
    }
    let full = crate::config::GqaGeometry {
        heads: int(facts, "gqa_heads")?,
        kv_heads: int(facts, "gqa_kv_heads")?,
        head_dim: int(facts, "gqa_head_dim")?,
        rotary: int(facts, "gqa_rotary")?,
        theta: float(facts, "gqa_rope_theta")?,
        gated: gated && own_gate.is_none(),
        // The typed accessor holds the family rule for the checkpoints no layout matches
        // yet (doc 09 N1); a layout that states the fact agrees with it.
        zero_centred: architecture.zero_centered_norms()
            || facts
                .get("language.rms_norm.weight")
                .and_then(FactValue::as_text)
                == Some("zero_centred"),
        mrope_section: match facts.get("gqa_mrope_section") {
            Some(_) => {
                let section = integers(facts, "gqa_mrope_section")?;
                Some(<[usize; 3]>::try_from(section.as_slice()).map_err(|_| {
                    format!(
                        "the fact `gqa_mrope_section` carries {} sections; the multimodal rotary has three",
                        section.len()
                    )
                })?)
            }
            None => None,
        },
        mrope_interleaved: boolean(facts, "gqa_mrope_interleaved", false),
        qk_norm: match facts
            .get("language.gqa_attention.qk_norm")
            .and_then(FactValue::as_text)
        {
            Some("rms") => Some(true),
            Some("none") => Some(false),
            None => None,
            Some(other) => {
                return Err(format!(
                    "the layout states the grouped-query q/k norm `{other}`; the base knows `rms` (an RMSNorm over each head) and `none`"
                ));
            }
        },
        window: None,
        yarn: gqa_yarn(facts, "gqa_rope_scaled")?,
        own_gate,
    };
    let windowed = match facts.get("gqa_windowed_layers") {
        None => None,
        Some(_) => Some(crate::config::GqaGeometry {
            heads: int(facts, "gqa_windowed_heads")?,
            rotary: int(facts, "gqa_windowed_rotary")?,
            theta: float(facts, "gqa_windowed_rope_theta")?,
            window: Some(int(facts, "gqa_window")?),
            yarn: gqa_yarn(facts, "gqa_windowed_rope_scaled")?,
            ..full
        }),
    };
    // A stack whose grouped-query layers all slide states them as its one geometry too.
    let full = if windowed.is_some()
        && facts.get("gqa_layers") == facts.get("gqa_windowed_layers")
    {
        windowed
    } else {
        Some(full)
    };
    Ok(GqaGeometries { full, windowed })
}

/// Fill the model-wide value object from a description's facts
/// ([Architecture::model_facts]) and its dense class's stored format.
///
/// Every field is read from the facts; no literal model value survives here.
///
/// # Errors
/// A fact the plan does not carry, or one of the wrong type. The forward refuses to open rather
/// than inventing a value for a field the description left out.
pub fn from_facts(
    facts: &BTreeMap<String, FactValue>,
    architecture: &Architecture,
    dense: Option<StoredFormat>,
) -> Result<ModelConfig, ConfigError> {
    // A fact is required only when a part that reads it is planned: the query's low rank for an
    // MLA, the stream count for a hyper-connected residual and the Sinkhorn schedule for a
    // manifold one, the rotary base for a rotated attention and its YaRN bounds for a
    // YaRN-scaled one, the grouped output's widths for an MLA with groups,
    // the compressor's base for a compressed layer, the indexer's for an indexed one. A stack
    // without the part carries zero, as the open manifest records an absent width.
    let rotated = int(facts, "rope_head_dim")? > 0;
    let gqa = gqa_geometries(facts, architecture)?;
    let grouped = architecture.layers.iter().any(|layer| {
        matches!(
            layer.attention.kind,
            sparkflash_model::architecture::AttentionKind::Mla {
                groups: Some(_),
                ..
            }
        )
    });
    let latent = architecture.layers.iter().any(|layer| {
        matches!(
            layer.attention.kind,
            sparkflash_model::architecture::AttentionKind::Mla { .. }
        )
    });
    let hyper = |manifold_only: bool| {
        architecture.layers.iter().any(|layer| {
            matches!(&layer.residual, sparkflash_model::architecture::Residual::Hyper(hyper)
                if hyper.manifold || !manifold_only)
        })
    };
    let (widened, manifold) = (hyper(false), hyper(true));
    // YaRN's bounds are read only where a layer's rotation is scaled by it; a plain rotation
    // carries zero, which the base reads as no correction.
    let yarn = architecture.layers.iter().any(|layer| {
        layer
            .attention
            .rope
            .scaling
            .as_ref()
            .is_some_and(|scaling| scaling.kind == "yarn")
    });
    // The routed experts' facts are required only where a layer routes.
    let routed = architecture.first_moe().is_some();
    let indexed = !integers(facts, "index_source_layers")?.is_empty();
    let compress_ratios = integers(facts, "compress_ratios")?;
    let compressed = compress_ratios.iter().any(|ratio| *ratio > 0);
    let by_part_int = |planned: bool, name: &str| -> Result<usize, ConfigError> {
        if planned {
            int(facts, name)
        } else {
            Ok(opt_int(facts, name).unwrap_or(0))
        }
    };
    let by_part_float = |planned: bool, name: &str| -> Result<f64, ConfigError> {
        if planned {
            float(facts, name)
        } else {
            Ok(opt_float(facts, name).unwrap_or(0.0))
        }
    };
    // The SwiGLU clamp sits inside the reference's `if swiglu_limit > 0`: a description that
    // states no limit (a null) clamps nothing, which the base spells as zero. The clamp is the
    // routed experts' (`Moe::clamp`), so a stack without them carries zero; a routed stack's
    // missing fact is still refused.
    let swiglu_limit = match facts.get("swiglu_limit") {
        Some(FactValue::Null) => 0.0,
        None if architecture.first_moe().is_none() => 0.0,
        _ => float(facts, "swiglu_limit")?,
    };
    let absorbed_latent = match facts
        .get("language.mla_attention.form")
        .and_then(FactValue::as_text)
    {
        Some(form @ ("absorbed" | "expanded")) => Some(crate::config::AbsorbedLatent {
            kv_lora_rank: int(facts, "kv_lora_rank")?,
            v_head_dim: int(facts, "v_head_dim")?,
            // `expanded` is the producer's order, for the host reference's parity check (D125);
            // a rank serves the absorbed form.
            expanded: form == "expanded",
        }),
        Some("latent") | None => None,
        Some(other) => {
            return Err(format!(
                "the layout states the MLA form `{other}`; the base knows `latent` (one key/value latent every head reads), `absorbed` (the V3 form through kv_b) and `expanded` (the producer's own order, for the host reference's parity check)"
            ));
        }
    };
    let wiring = stated_wiring(facts, architecture)?;
    let n_layers = int(facts, "n_layers")?;
    let n_mtp_layers = opt_int(facts, "n_mtp_layers").unwrap_or(0);
    let block_residual = block_residual_stack(architecture)?;
    let one_row = block_residual.is_some();
    let (relative_layers, relative_windowed, relative) = relative_stack(architecture)?;
    let short_conv = match architecture.inkling.as_ref() {
        Some(inkling) if !relative_layers.is_empty() => {
            if inkling.short_conv < 2 {
                return Err(format!(
                    "the short convolutions read {} taps; the base's read the current row and at least one before it",
                    inkling.short_conv
                ));
            }
            Some(crate::config::ShortConvStack {
                kernel: inkling.short_conv,
            })
        }
        _ => None,
    };
    // The softcapped SwiGLU, the head's softcap and the unpadded cut (doc 09 M). The softcapped
    // form replaces the clamped one, so a stack stating both is refused, and the producer's-types
    // FFN has neither.
    let inkling = architecture.inkling.as_ref();
    let softcaps = inkling
        .map(|inkling| inkling.softcaps)
        .filter(|caps| caps.gate.is_finite() || caps.up.is_finite())
        .map(|caps| crate::config::ActivationSoftcaps {
            gate: caps.gate,
            up: caps.up,
        });
    if softcaps.is_some()
        && facts
            .get("swiglu_limit")
            .and_then(FactValue::as_float)
            .unwrap_or(0.0)
            > 0.0
    {
        return Err(
            "the stack states a softcapped SwiGLU and a clamped one; the base runs one activation"
                .to_owned(),
        );
    }
    if softcaps.is_some()
        && facts
            .get("language.softcapped_activation.sigmoid_input")
            .and_then(FactValue::as_text)
            != Some("uncapped_gate")
    {
        return Err(
            "the stack states softcaps without where the SiLU's sigmoid reads; the base reads the uncapped gate (softcapped_activation.sigmoid_input = uncapped_gate)"
                .to_owned(),
        );
    }
    // The experts' activation rules (doc 09 D127): the release's groups state one a layer and
    // the profile may run them wide. A stack whose release states its rules in groups that were
    // not read (a config-only parse) is refused, not run wide.
    let expert_activations = match inkling {
        Some(inkling) if inkling.layer_expert_activations.is_empty() => {
            if sparkflash_model::profile::peek().numerics.activations
                != Some(sparkflash_model::profile::ActivationsMode::Wide)
            {
                return Err(
                    "the release states its experts' activation rules in its parameter groups \
                     (hf_quant_config.json), which were not read; read them, or set \
                     numerics.activations = \"wide\" (SPARKFLASH_ACTIVATIONS=wide) to run the \
                     experts wide"
                        .to_owned(),
                );
            }
            Vec::new()
        }
        Some(inkling) => sparkflash_model::profile::ActivationsMode::resolve(
            sparkflash_model::profile::peek().numerics.activations,
            &inkling.layer_expert_activations,
        )?,
        // A release whose layout states the static rule (Qwen, N3) takes it on every backbone
        // layer's experts; one with no rules has nothing for `wide` to opt out of, and the
        // profile's `wide` is refused by name.
        None => sparkflash_model::profile::ActivationsMode::resolve(
            sparkflash_model::profile::peek().numerics.activations,
            &stated_static_rules(facts, architecture)?,
        )?,
    };
    let logit_softcap = inkling.and_then(|inkling| inkling.final_logit_softcap);
    let vocab = int(facts, "vocab_size")?;
    let unpadded_vocab = match inkling.map(|inkling| inkling.unpadded_vocab_size) {
        Some(unpadded) if unpadded == vocab => 0,
        Some(unpadded) if unpadded > 0 && unpadded < vocab => unpadded,
        Some(unpadded) => {
            return Err(format!(
                "the stack scores {unpadded} of a {vocab}-id vocabulary; the cut must keep some ids and drop no more than the head computes"
            ));
        }
        None => 0,
    };
    // The image-span routing bias is a tensor the layout declares (DeepSeek's), not a
    // consequence of a tower: a described stack whose layout declares none routes images on its
    // one bias.
    let no_image_routing_bias = match sparkflash_model::layout::described_tensors(architecture)
        .map_err(|error| error.to_string())?
    {
        Some(tensors) => !tensors.iter().any(|tensor| {
            tensor
                .slot
                .as_deref()
                .unwrap_or(&tensor.name)
                .ends_with("ffn.gate.bias_vl")
        }),
        None => false,
    };
    if block_residual.is_some() && (widened || n_mtp_layers > 0) {
        return Err(format!(
            "the stack states a block-attention residual beside {}; the base runs it on one row a position with no draft stage",
            if widened {
                "a widened (hyper) residual".to_owned()
            } else {
                format!(
                    "{n_mtp_layers} draft stages (a target-only caller describes the stack through target_from_config)"
                )
            }
        ));
    }
    if compress_ratios.len() != n_layers + n_mtp_layers {
        return Err(format!(
            "the plan's compress ratios have {} entries for {n_layers}+{n_mtp_layers} layers",
            compress_ratios.len()
        ));
    }
    Ok(ModelConfig {
        vocab_size: int(facts, "vocab_size")?,
        dim: int(facts, "dim")?,
        moe_inter_dim: by_part_int(routed, "moe_inter_dim")?,
        dense_ffn_layers: match facts.get("dense_ffn_layers") {
            Some(_) => integers(facts, "dense_ffn_layers")?,
            None => Vec::new(),
        },
        dense_inter_dim: opt_int(facts, "dense_inter_dim").unwrap_or(0),
        gqa_layers: match facts.get("gqa_layers") {
            Some(_) => integers(facts, "gqa_layers")?,
            None => Vec::new(),
        },
        gqa: gqa.full,
        gqa_windowed_layers: match facts.get("gqa_windowed_layers") {
            Some(_) => integers(facts, "gqa_windowed_layers")?,
            None => Vec::new(),
        },
        gqa_windowed: gqa.windowed,
        kda_layers: match facts.get("kda_layers") {
            Some(_) => integers(facts, "kda_layers")?,
            None => Vec::new(),
        },
        kda: match facts.get("kda_layers") {
            Some(_) => Some(crate::config::KdaGeometry {
                heads: int(facts, "kda_heads")?,
                head_dim: int(facts, "kda_head_dim")?,
                conv: int(facts, "kda_conv")?,
                lower_bound: float(facts, "kda_lower_bound")?,
            }),
            None => None,
        },
        ple: ple_stack(architecture)?,
        block_residual,
        relative_layers,
        relative_windowed,
        relative,
        short_conv,
        softcaps,
        expert_activations,
        logit_softcap,
        unpadded_vocab,
        no_image_routing_bias,
        absorbed_latent,
        index_key_norm_eps: opt_float(facts, "language.sparse_indexer.key_norm_eps").unwrap_or(0.0),
        wiring: (!wiring.is_release()).then_some(wiring),
        gdn_layers: match facts.get("gdn_layers") {
            Some(_) => integers(facts, "gdn_layers")?,
            None => Vec::new(),
        },
        gdn: match facts.get("gdn_layers") {
            Some(_) => Some(crate::config::GdnGeometry {
                key_heads: int(facts, "gdn_key_heads")?,
                value_heads: int(facts, "gdn_value_heads")?,
                key_dim: int(facts, "gdn_key_dim")?,
                value_dim: int(facts, "gdn_value_dim")?,
                conv: int(facts, "gdn_conv")?,
            }),
            None => None,
        },
        n_layers,
        n_mtp_layers,
        dspark_block_size: opt_int(facts, "dspark_block_size").unwrap_or(0),
        dspark_noise_token_id: u32::try_from(opt_int(facts, "dspark_noise_token_id").unwrap_or(0))
            .map_err(|_| "the plan's noise token does not fit u32".to_owned())?,
        dspark_target_layer_ids: integers(facts, "dspark_target_layer_ids").unwrap_or_default(),
        dspark_markov_rank: int(facts, "dspark_markov_rank")?,
        dspark_n_routed_experts: opt_int(facts, "dspark_n_routed_experts").unwrap_or_default(),
        dspark_n_activated_experts: opt_int(facts, "dspark_n_activated_experts")
            .unwrap_or_default(),
        n_heads: int(facts, "n_heads")?,
        n_routed_experts: by_part_int(routed, "n_routed_experts")?,
        n_shared_experts: by_part_int(routed, "n_shared_experts")?,
        n_activated_experts: by_part_int(routed, "n_activated_experts")?,
        // A stack without routed experts routes nothing; the router's facts are the experts'.
        score_func: if routed {
            text(facts, "score_func")?
        } else {
            facts
                .get("score_func")
                .and_then(FactValue::as_text)
                .unwrap_or_default()
                .to_owned()
        },
        route_scale: if routed {
            float(facts, "route_scale")?
        } else {
            opt_float(facts, "route_scale").unwrap_or(1.0)
        },
        swiglu_limit,
        q_lora_rank: by_part_int(latent, "q_lora_rank")?,
        head_dim: int(facts, "head_dim")?,
        rope_head_dim: int(facts, "rope_head_dim")?,
        norm_eps: float(facts, "norm_eps")?,
        o_groups: by_part_int(grouped, "o_groups")?,
        o_lora_rank: by_part_int(grouped, "o_lora_rank")?,
        window_size: opt_int(facts, "window_size").unwrap_or(0),
        kv_source_layers: integers(facts, "kv_source_layers")?,
        index_source_layers: integers(facts, "index_source_layers")?,
        original_seq_len: by_part_int(rotated && yarn, "original_seq_len")?,
        rope_theta: by_part_float(rotated, "rope_theta")?,
        rope_factor: by_part_float(rotated && yarn, "rope_factor")?,
        beta_fast: by_part_float(rotated && yarn, "beta_fast")?,
        beta_slow: by_part_float(rotated && yarn, "beta_slow")?,
        index_n_heads: by_part_int(indexed, "index_n_heads")?,
        index_head_dim: by_part_int(indexed, "index_head_dim")?,
        index_topk: by_part_int(indexed, "index_topk")?,
        candidate_source_layer: int(facts, "candidate_source_layer")?,
        candidate_topk_blocks: int(facts, "candidate_topk_blocks")?,
        candidate_block_size: int(facts, "candidate_block_size")?,
        // The block residual keeps one row a position: the stream is not widened.
        // So does a plain residual: one stream, the low-rank mixer's degenerate case.
        hc_mult: if one_row || wiring.plain_residual {
            1
        } else {
            by_part_int(widened, "hc_mult")?
        },
        hc_sinkhorn_iters: by_part_int(manifold, "hc_sinkhorn_iters")?,
        hc_eps: by_part_float(manifold, "hc_eps")?,
        engram_layer_ids: integers(facts, "engram_layer_ids")?,
        engram_vocab_size: opt_int(facts, "engram_vocab_size").unwrap_or(0),
        engram_num_embeddings: integers(facts, "engram_num_embeddings").unwrap_or_default(),
        engram_max_ngram_size: opt_int(facts, "engram_max_ngram_size").unwrap_or(0),
        engram_pad_id: u32::try_from(opt_int(facts, "engram_pad_id").unwrap_or(0))
            .map_err(|_| "the plan's Engram pad id does not fit u32".to_owned())?,
        engram_compressed_vocab_size: opt_int(facts, "engram_compressed_vocab_size").unwrap_or(0),
        engram_n_heads: opt_int(facts, "engram_n_heads").unwrap_or(0),
        engram_head_dim: opt_int(facts, "engram_head_dim").unwrap_or(0),
        // The producer's one method word names the experts' arithmetic too; a dense class the
        // release's groups store BF16 (Inkling's attention) is read as BF16, not as that word.
        dtype: if dense == Some(StoredFormat::BF16) {
            "bf16".to_owned()
        } else {
            text(facts, "dtype")?
        },
        expert_dtype: text(facts, "expert_dtype")?,
        // The block and the scale values are the plan's own statement of its linear format, not
        // facts the released manifest records: read them from the resolved format.
        weight_block: dense.map_or(32, |format| format.block()),
        weight_scale: dense.map_or_else(
            || "ue8m0".to_owned(),
            |format| format.scale_values().name().to_owned(),
        ),
        compress_rope_theta: by_part_float(compressed, "compress_rope_theta")?,
        compress_ratios,
        // A description that names no placeholder has none: no id stands for an image.
        image_token_id: opt_int(facts, "image_token_id")
            .map(u32::try_from)
            .transpose()
            .map_err(|_| "the plan's image token does not fit u32".to_owned())?,
        gate_temp: float(facts, "gate_temp")?,
        norm_topk_prob: boolean(facts, "norm_topk_prob", true),
        vision_n_layers: opt_int(facts, "vision_n_layers"),
        vision_dim: opt_int(facts, "vision_dim"),
        vision_n_heads: opt_int(facts, "vision_n_heads"),
        vision_inter_dim: opt_int(facts, "vision_inter_dim"),
        vision_patch_size: opt_int(facts, "vision_patch_size"),
        vision_downsample_ratio: opt_int(facts, "vision_downsample_ratio"),
        vision_max_n_token: opt_int(facts, "vision_max_n_token"),
        vision_min_pixels: opt_int(facts, "vision_min_pixels"),
        vision_max_wh_ratio: opt_float(facts, "vision_max_wh_ratio"),
        vision_rope_theta: opt_float(facts, "vision_rope_theta"),
    })
}

/// The wiring the facts state beside the release's ([crate::config::StatedWiring]): the mHC
/// schedule, the head fold, the stream's type map, the dynamic activation tile and the pooled
/// indexer. A value outside the ones the base knows is refused by name.
fn stated_wiring(
    facts: &BTreeMap<String, FactValue>,
    architecture: &Architecture,
) -> Result<crate::config::StatedWiring, ConfigError> {
    use sparkflash_model::architecture::WeightFormat;
    let fact = |name: &str| facts.get(name).and_then(FactValue::as_text);
    let choose = |name: &str, release: &str, other: &str| -> Result<bool, ConfigError> {
        match fact(name) {
            None => Ok(false),
            Some(value) if value == release => Ok(false),
            Some(value) if value == other => Ok(true),
            Some(value) => Err(format!(
                "the layout states {name} = {value}; the base knows {release} and {other}"
            )),
        }
    };
    let own_mix = choose(
        "language.manifold_hyper_connection.collapse",
        "previous_mix",
        "own_mix",
    )?;
    let mean_fold = choose(
        "language.manifold_hyper_connection.head_fold",
        "last_pre_mix",
        "mean",
    )?;
    // The stream's type is the residual's: the mHC stream update (GLM), the block-attention
    // residual's layer boundary (Inkling, D128) or the low-rank residual's stream (Qwen, N3),
    // whose one-stream case is the plain residual (a Hugging Face decoder's, D138). A stack
    // states it on one of them.
    let mut bf16_stream = false;
    for (name, residual) in [
        (
            "language.manifold_hyper_connection.stream_update",
            "the mHC stream update",
        ),
        (
            "language.block_attention_residual.stream_update",
            "the block-attention residual's stream",
        ),
        (
            "language.hyper_connection.stream_update",
            "the low-rank residual's stream",
        ),
    ] {
        match fact(name) {
            None => {}
            Some("bfloat16" | "bf16") if !bf16_stream => bf16_stream = true,
            Some("bfloat16" | "bf16") => {
                return Err(
                    "the layout states the stream's type on more than one residual".to_owned(),
                );
            }
            Some(other) => {
                return Err(format!(
                    "the layout states {residual} in {other}; the base runs a BF16 stream"
                ));
            }
        }
    }
    // Under the opt-out the low-rank stream is the crate's f32 one (N3); every other stream
    // fact is a released model's own and stands.
    if crate_arithmetic() && fact("language.hyper_connection.stream_update").is_some() {
        bf16_stream = false;
    }
    // The dynamic recipe is part of the producer's type map: a description that states its
    // stream type runs its FP8 linears on the quantised input. The release's f32 reference path,
    // and the synthetic variants on it, keep their own activation handling.
    let activation_tile = match architecture.quantization.dense_format {
        WeightFormat::Fp8Tile {
            block_n,
            dynamic_activations: true,
            ..
        } if bf16_stream => block_n,
        _ => 0,
    };
    let pooled = matches!(
        facts.get("language.indexer.pool_compress"),
        Some(FactValue::Bool(true))
    );
    let mut pools = architecture
        .layers
        .iter()
        .filter_map(|layer| layer.attention.indexer.as_ref())
        .map(|indexer| (indexer.pool, indexer.always_select_tail));
    let (index_pool, index_tail) = match (pooled, pools.next()) {
        (true, Some(first)) => {
            if let Some(other) = pools.find(|other| *other != first) {
                return Err(format!(
                    "the pooled indexers disagree: a pool of {} (tail {}) and one of {} (tail {})",
                    first.0, first.1, other.0, other.1
                ));
            }
            if first.0 < 2 {
                return Err(format!(
                    "the layout states pooled indexer keys and a pool of {}",
                    first.0
                ));
            }
            first
        }
        (true, None) => {
            return Err(
                "the layout states pooled indexer keys and no layer runs an indexer".to_owned(),
            );
        }
        (false, _) => (0, false),
    };
    // Qwen's QSA (doc 09 Q3): the grouped-query layers' indexer pools its raw keys by their f32
    // mean, turns each pool at its block start, scores relu sums and keeps the best pools and the
    // tail. Each fact of the recipe is the one the host runs, or the layout is refused by name.
    let index_mean_pool = match fact("language.sparse_indexer.pool") {
        None => false,
        Some("mean") => true,
        Some(other) => {
            return Err(format!(
                "the layout states language.sparse_indexer.pool = {other}; the base pools by the mean"
            ));
        }
    };
    let (index_pool, index_tail) = if index_mean_pool {
        for (name, value) in [
            ("pool_accumulate", "f32"),
            ("pool_rotation", "block_start"),
            ("score", "relu_sum"),
            ("scores", "f32"),
            ("selection", "blocks_and_tail"),
        ] {
            let key = format!("language.sparse_indexer.{name}");
            if fact(&key) != Some(value) {
                return Err(format!(
                    "the layout states language.sparse_indexer.pool = mean and {key} = {}; the base's mean pool runs {value}",
                    fact(&key).unwrap_or("nothing")
                ));
            }
        }
        if pooled {
            return Err(
                "the layout states a mean-pooled indexer beside the compressed pool".to_owned(),
            );
        }
        let mut indexers = architecture
            .layers
            .iter()
            .filter_map(|layer| layer.attention.indexer.as_ref());
        let first = indexers.next().ok_or_else(|| {
            "the layout states a mean-pooled indexer and no layer runs an indexer".to_owned()
        })?;
        // The tail is the stated selection's (`blocks_and_tail`), not GLM's
        // `index_kpool_always_select_tail`, which Qwen's config does not carry.
        let shape =
            |indexer: &sparkflash_model::architecture::Indexer| (indexer.pool, indexer.kv_heads);
        if let Some(other) = indexers.find(|other| shape(other) != shape(first)) {
            return Err(format!(
                "the mean-pooled indexers disagree: (pool, key heads) {:?} and {:?}",
                shape(first),
                shape(other)
            ));
        }
        if first.pool < 2 || first.kv_heads != 1 {
            return Err(format!(
                "the mean-pooled indexer pools {} keys over {} key heads; the base pools two or more keys of one head",
                first.pool, first.kv_heads
            ));
        }
        (first.pool, true)
    } else {
        (index_pool, index_tail)
    };
    // The low-rank gated residual (doc 09 H): each sublayer reads the streams through its own
    // connection, so it always collapses with its own mix.
    let low_rank = match fact("language.hyper_connection.form") {
        None => false,
        Some("low_rank") => true,
        Some(other) => {
            return Err(format!(
                "the layout states language.hyper_connection.form = {other}; the base knows low_rank"
            ));
        }
    };
    if low_rank && mean_fold {
        return Err(
            "the layout states a low-rank hyper residual beside the manifold one's fold".to_owned(),
        );
    }
    // A draft stage entering the low-rank residual folds the streams it reads by their mean or
    // their sum (doc 09 D1), or projects each one on its own (the release's entry, D163).
    let (draft_sum_fold, draft_each) = match fact("language.hyper_connection.draft_fold") {
        None | Some("mean") => (false, false),
        Some("sum") => (true, false),
        Some("each") => (false, true),
        Some(other) => {
            return Err(format!(
                "the layout states language.hyper_connection.draft_fold = {other}; the base knows mean, sum and each"
            ));
        }
    };
    if (draft_sum_fold || draft_each) && !low_rank {
        return Err(
            "the layout states a draft stage's stream fold on a stack with no low-rank residual"
                .to_owned(),
        );
    }
    let zero_centred = choose("language.rms_norm.weight", "plain", "zero_centred")?;
    // A stack of plain residuals is the low-rank mixer's one-stream case (doc 09 H2): each
    // sublayer reads the stream through its own norm, `1 + w` on zero-centred gains (Qwen3.6) and
    // `w` on plain ones (the Hugging Face decoders, D138).
    let plain_residual = !architecture.layers.is_empty()
        && architecture.layers.iter().all(|layer| {
            matches!(
                layer.residual,
                sparkflash_model::architecture::Residual::Plain
            )
        });
    if plain_residual && low_rank {
        return Err(
            "the layout states a low-rank hyper residual on a stack whose layers keep a plain one"
                .to_owned(),
        );
    }
    // On an f32 stream the gain is multiplied in f32 already; on a BF16 one the stated f32
    // product is rounded once (Inkling's RMSNorm, D128), where the input-typed multiply rounds
    // the normalised row before its BF16 multiply (`weight * hidden.to(input_dtype)`, the
    // Hugging Face decoders', D138). GLM's layout states nothing, which is the input-typed form.
    let wide_norm_product = match fact("language.rms_norm.weight_multiply") {
        None | Some("input") => false,
        Some("f32") => bf16_stream,
        Some(other) => {
            return Err(format!(
                "the layout states language.rms_norm.weight_multiply = {other}; the base multiplies a gain in f32 or the input's type"
            ));
        }
    };
    let shared_gate = match fact("language.moe.shared_gate") {
        None => false,
        Some("sigmoid") => true,
        Some(other) => {
            return Err(format!(
                "the layout states language.moe.shared_gate = {other}; the base gates the shared expert by a sigmoid"
            ));
        }
    };
    // The selection bias is the architecture's (noaux_tc routing states one, a plain top-k
    // none); a stack that biases some routers and not others is one the base has not built.
    let biases: Vec<bool> = architecture
        .layers
        .iter()
        .filter_map(|layer| match &layer.ffn {
            sparkflash_model::architecture::Ffn::Moe(moe) => Some(moe.selection_bias),
            _ => None,
        })
        .collect();
    if biases.iter().any(|biased| *biased) && biases.iter().any(|biased| !biased) {
        return Err(
            "the architecture biases some routers' selection and not others; the base routes a stack one way"
                .to_owned(),
        );
    }
    let unbiased_router = biases.first() == Some(&false);
    // The Gated DeltaNet's output gate is the architecture's: SiLU (the release form) or a
    // sigmoid; a stack whose recurrent blocks disagree, or that names another, is refused.
    use sparkflash_model::architecture::{Activation, AttentionKind};
    let gates: Vec<Activation> = architecture
        .layers
        .iter()
        .filter_map(|layer| match &layer.attention.kind {
            AttentionKind::Gdn(gdn) => Some(gdn.output_gate),
            _ => None,
        })
        .collect();
    if gates.windows(2).any(|pair| pair[0] != pair[1]) {
        return Err(
            "the architecture's Gated DeltaNet blocks gate their outputs differently; the base gates a stack one way"
                .to_owned(),
        );
    }
    let gdn_sigmoid_gate = match gates.first() {
        None | Some(Activation::Silu) => false,
        Some(Activation::Sigmoid) => true,
        Some(other) => {
            return Err(format!(
                "the architecture's Gated DeltaNet output gate is {other:?}; the base gates by silu or sigmoid"
            ));
        }
    };
    // The router's stated rule is the value table's: the score function the architecture
    // routes with, a learned bias only where it selects with one, and the selected scores'
    // shares only where it normalises them. A fact that disagrees is refused by name.
    let moe = architecture.first_moe();
    if let Some(router) = fact("language.moe.router") {
        let routes = moe.map(|moe| match moe.score {
            sparkflash_model::architecture::Score::Softmax => "softmax",
            sparkflash_model::architecture::Score::Sigmoid => "sigmoid",
            sparkflash_model::architecture::Score::SqrtSoftPlus => "sqrtsoftplus",
        });
        if routes != Some(router) {
            return Err(format!(
                "the layout states language.moe.router = {router}, but the architecture routes {}",
                routes.unwrap_or("no experts")
            ));
        }
    }
    // The other values of these facts are their own wiring, which HOST_RUNS answers.
    if fact("language.moe.selection_bias") == Some("learned")
        && !moe.is_some_and(|moe| moe.selection_bias)
    {
        return Err(
            "the layout states language.moe.selection_bias = learned, but the architecture's router states no selection bias"
                .to_owned(),
        );
    }
    if fact("language.moe.router_weights") == Some("selected_share")
        && !moe.is_some_and(|moe| moe.norm_topk)
    {
        return Err(
            "the layout states language.moe.router_weights = selected_share, but the architecture does not normalise the selected scores"
                .to_owned(),
        );
    }
    // On a BF16 stream a router whose weights take its logits' type runs its linear in BF16
    // (`moe.router_weights = logits`, N3); on the f32 reference the logits are f32 already.
    let typed_router = bf16_stream && fact("language.moe.router_weights") == Some("logits");
    // The producer's BF16 MoE steps past the router's typed linear (doc 12 L2): its logits
    // rounded to BF16 before the score function (`moe.router_logits = bfloat16`), each expert's
    // weighted output added into a BF16 row (`moe.combine = bfloat16`), and the route scale on
    // the routed sum rather than on each weight (`moe.route_scale = routed_sum`). Each is a BF16
    // stream's, so a stack that states one beside no stream type is refused by name.
    let mut typed_moe = Vec::new();
    let mut typed = |name: &'static str, off: &str, on: &str| -> Result<bool, ConfigError> {
        let stated = choose(name, off, on)?;
        if stated {
            typed_moe.push(format!("{name} = {on}"));
        }
        Ok(stated)
    };
    let bf16_router_logits = typed("language.moe.router_logits", "f32", "bfloat16")?;
    let bf16_combine = typed("language.moe.combine", "f32", "bfloat16")?;
    let scale_routed_sum = typed("language.moe.route_scale", "weights", "routed_sum")?;
    if !typed_moe.is_empty() && !bf16_stream && !crate::described::crate_arithmetic() {
        return Err(format!(
            "the host forward runs the producer's BF16 MoE steps ({}) on a BF16 stream, and the \
             layout states no stream type for them (language.hyper_connection.stream_update)",
            typed_moe.join(", ")
        ));
    }
    let bf16_logits = match fact("language.lm_head.logits") {
        None => false,
        Some("bfloat16" | "bf16") => bf16_stream,
        Some(other) => {
            return Err(format!(
                "the layout states language.lm_head.logits = {other}; the base's head returns f32 logits or BF16 ones"
            ));
        }
    };
    let interleaved_gate_up = choose("language.moe.gate_up", "split", "interleaved")?;
    let embedding_norm = choose("language.embedding.norm", "none", "rms")?;
    Ok(crate::config::StatedWiring {
        own_mix: own_mix || low_rank,
        mean_fold,
        bf16_stream,
        activation_tile,
        index_pool,
        index_tail,
        low_rank,
        plain_residual,
        zero_centred,
        shared_gate,
        typed_router,
        bf16_router_logits: bf16_router_logits && bf16_stream,
        bf16_combine: bf16_combine && bf16_stream,
        scale_routed_sum: scale_routed_sum && bf16_stream,
        bf16_logits,
        unbiased_router,
        gdn_sigmoid_gate,
        index_mean_pool,
        interleaved_gate_up,
        embedding_norm,
        draft_sum_fold,
        draft_each,
        wide_norm_product,
    })
}

/// The block-attention residual from the description (doc 09 R): every layer must carry it,
/// the FFN and head entries read one query each, and a layer's attention entry reads the full
/// count on a layer without a window and the sliding count on one with it; layer 0's entry is
/// the stream itself. An entry of more than one query feeds a mixer three inputs (query, key and
/// value), which only a relative layer without a window takes (doc 09 A); any other layer reading
/// more than one is refused by name.
fn block_residual_stack(
    architecture: &Architecture,
) -> Result<Option<crate::config::BlockResidualStack>, ConfigError> {
    use sparkflash_model::architecture::Residual;
    let carried = architecture
        .layers
        .iter()
        .filter(|layer| matches!(layer.residual, Residual::BlockAttention))
        .count();
    if carried == 0 {
        return Ok(None);
    }
    if carried != architecture.layers.len() {
        return Err(format!(
            "{carried} of {} layers state a block-attention residual; the base runs it on every layer or none",
            architecture.layers.len()
        ));
    }
    let schedule = architecture
        .inkling
        .as_ref()
        .and_then(|extras| extras.block_residual)
        .ok_or_else(|| {
            "the layers state a block-attention residual and the description no schedule (block_attention_residual.layers_per_block)".to_owned()
        })?;
    if schedule.layers_per_block == 0 {
        return Err("the block-attention residual spans zero layers a block".to_owned());
    }
    if schedule.mlp_queries != 1 {
        return Err(format!(
            "the block-attention residual's FFN and head entries read {} queries; the base reads one",
            schedule.mlp_queries
        ));
    }
    let mut attention_queries = Vec::with_capacity(architecture.layers.len());
    for layer in &architecture.layers {
        let count = if layer.index == 0 {
            0
        } else if layer.attention.window.is_some() {
            schedule.sliding_queries
        } else {
            schedule.full_queries
        };
        let relative_full = matches!(
            layer.attention.kind,
            sparkflash_model::architecture::AttentionKind::Inkling { .. }
        ) && layer.attention.window.is_none();
        if layer.index > 0 && count != 1 && !(relative_full && count == 3) {
            return Err(format!(
                "layer {} reads {count} block-residual queries; a relative layer without a window reads three (its query, key and value inputs) and every other mixer one",
                layer.index
            ));
        }
        attention_queries.push(count);
    }
    Ok(Some(crate::config::BlockResidualStack {
        layers_per_block: schedule.layers_per_block,
        normalize: schedule.normalize,
        attention_queries,
    }))
}

/// The relative-attention layers (doc 09 A), the windowed ones among them, and their one
/// geometry. Every relative layer states the same heads and widths, and every windowed one the
/// same window; a rotary on a relative layer, a stack without the relative facts, or a part the
/// shared body always runs (the bias, the sink, the gate) stated off is refused by name.
#[allow(clippy::type_complexity)]
fn relative_stack(
    architecture: &Architecture,
) -> Result<
    (
        Vec<usize>,
        Vec<usize>,
        Option<crate::config::RelativeGeometry>,
    ),
    ConfigError,
> {
    use sparkflash_model::architecture::AttentionKind;
    let mut layers = Vec::new();
    let mut windowed = Vec::new();
    let mut geometry: Option<crate::config::RelativeGeometry> = None;
    for layer in &architecture.layers {
        let AttentionKind::Inkling { kv_heads } = layer.attention.kind else {
            continue;
        };
        let index = layer.index;
        let inkling = architecture.inkling.as_ref().ok_or_else(|| {
            format!("layer {index} is relative attention and the description states no relative geometry (d_rel, rel_extent)")
        })?;
        if !(inkling.relative_bias && inkling.attention_sink && inkling.output_gate) {
            return Err(format!(
                "layer {index}'s relative attention states its bias {}, sink {} and gate {}; the base's body runs all three",
                inkling.relative_bias, inkling.attention_sink, inkling.output_gate
            ));
        }
        let attention = &layer.attention;
        if attention.rope.rotated_dims > 0 {
            return Err(format!(
                "layer {index} is relative attention and turns {} floats by a rotary; the base's relative body has none",
                attention.rope.rotated_dims
            ));
        }
        if kv_heads == 0
            || attention.heads == 0
            || !attention.heads.is_multiple_of(kv_heads)
            || attention.head_dim == 0
            || inkling.d_rel == 0
            || inkling.rel_extent == 0
        {
            return Err(format!(
                "layer {index}'s relative attention has {} heads over {kv_heads} key/value heads of {}, d_rel {} and rel_extent {}",
                attention.heads, attention.head_dim, inkling.d_rel, inkling.rel_extent
            ));
        }
        let window = attention.window.unwrap_or(0);
        let this = crate::config::RelativeGeometry {
            heads: attention.heads,
            kv_heads,
            head_dim: attention.head_dim,
            d_rel: inkling.d_rel,
            rel_extent: inkling.rel_extent,
            window,
            qk_clip: inkling.qk_l2_clip,
            rel_clip: inkling.rel_l2_clip,
            log_scaling: inkling
                .log_scaling
                .filter(|scaling| scaling.n_floor > 0)
                .map(|scaling| (scaling.n_floor, scaling.alpha)),
            value_norm: inkling.value_norm,
        };
        match geometry.as_mut() {
            None => geometry = Some(this),
            Some(first) => {
                let unwindowed =
                    |geometry: &crate::config::RelativeGeometry| crate::config::RelativeGeometry {
                        window: 0,
                        ..*geometry
                    };
                if unwindowed(first) != unwindowed(&this) {
                    return Err(format!(
                        "layer {index}'s relative geometry {this:?} is not the first relative layer's {first:?}; the base runs one geometry a stack"
                    ));
                }
                if window > 0 {
                    if first.window == 0 {
                        first.window = window;
                    } else if first.window != window {
                        return Err(format!(
                            "layer {index} reads a window of {window} and an earlier relative layer one of {}; the base runs one window a stack",
                            first.window
                        ));
                    }
                }
            }
        }
        layers.push(index);
        if window > 0 {
            windowed.push(index);
        }
    }
    Ok((layers, windowed, geometry))
}

/// The per-layer n-gram embedding from the layers that carry a `Side::Ple`: every one must state
/// the same geometry (one hash and one table layout a stack), the segment id is the first stated
/// end-of-sequence id, and a geometry the hash cannot run (no lookback, no heads, an embedding
/// the heads do not split) is refused by name.
fn ple_stack(architecture: &Architecture) -> Result<Option<crate::config::PleStack>, ConfigError> {
    use sparkflash_model::architecture::Side;
    let mut layers = Vec::new();
    let mut geometry = None;
    for layer in &architecture.layers {
        for side in &layer.sides {
            let Side::Ple(ple) = side else { continue };
            match geometry {
                None => geometry = Some(ple.clone()),
                Some(ref first) if first == ple => {}
                Some(_) => {
                    return Err(format!(
                        "layer {} states a PLE geometry unlike the first PLE layer's; the base runs one hash and one table layout a stack",
                        layer.index
                    ));
                }
            }
            layers.push(layer.index);
        }
    }
    let Some(ple) = geometry else {
        return Ok(None);
    };
    let heads = ple.ngram_size.saturating_sub(1) * ple.heads_per_ngram;
    if ple.ngram_size < 2
        || heads == 0
        || ple.embed_dim == 0
        || !ple.embed_dim.is_multiple_of(heads)
    {
        return Err(format!(
            "the PLE geometry (ngram_size {}, heads_per_ngram {}, ple_embed_dim {}) is not one the hash runs: it needs a lookback of at least one id, at least one head, and an embedding the {heads} heads split evenly",
            ple.ngram_size, ple.heads_per_ngram, ple.embed_dim
        ));
    }
    if ple.conv_kernel == 0 || ple.split_parts == 0 || ple.vocab_base == 0 {
        return Err(format!(
            "the PLE geometry states no convolution (ple_conv_kernel_size {}), no table shards (split_ngram_parts {}) or no bucket base (ngram_vocab_size_base {})",
            ple.conv_kernel, ple.split_parts, ple.vocab_base
        ));
    }
    let Some(eos) = architecture.tokens.end_of_sequence() else {
        return Err(
            "the stack carries a PLE but states no end-of-sequence id, which the hash's segment rule needs"
                .to_owned(),
        );
    };
    Ok(Some(crate::config::PleStack {
        layers,
        embed_dim: ple.embed_dim,
        conv_kernel: ple.conv_kernel,
        ngram_size: ple.ngram_size,
        heads_per_ngram: ple.heads_per_ngram,
        vocab_base: ple.vocab_base,
        vocab_multiple: ple.vocab_multiple,
        shards: ple.split_parts,
        seed: ple.seed,
        eos,
    }))
}

/// A described checkpoint's values from its `config.json` text alone: the architecture, its
/// facts, and the dense class it states. The host reference opens through this ([host_config]), and the device
/// forward reads the same facts through its plan (the plan's per-part formats agree with the
/// architecture's on every carried description; ops' engine_plan tests hold the two routes
/// equal).
///
/// # Errors
/// The config does not parse, or a fact the value table needs is missing.
pub fn from_config(text: &str) -> Result<ModelConfig, ConfigError> {
    let architecture = Architecture::from_json(text).map_err(|error| error.to_string())?;
    let facts = architecture.model_facts();
    from_facts(
        &facts,
        &architecture,
        architecture
            .stored_format(sparkflash_model::Part::DenseMlp)
            .map(sparkflash_model::architecture::WeightFormat::stored_format),
    )
}

/// The target stack of a described checkpoint without its draft stages: [from_config] over the
/// architecture with its MTP stage left out, for a caller that states it runs the target alone.
/// Inkling's drafter is a DFlare block in its own file, not stages the base walks: the base
/// attaches it beside the walk (doc 09 Inkling D), so [from_config] refuses the block residual
/// beside it by name, a checkpoint directory opens through [sparkflash_model::layout::walked],
/// and a target-only caller (the seam gate, a plain host walk) asks here instead.
///
/// # Errors
/// As [from_config].
pub fn target_from_config(text: &str) -> Result<ModelConfig, ConfigError> {
    target_from_architecture(Architecture::from_json(text).map_err(|error| error.to_string())?)
}

/// [target_from_config] over a parsed architecture, for a caller that has applied the release's
/// own quantization groups ([Architecture::from_checkpoint_dir]).
///
/// # Errors
/// As [from_config].
pub fn target_from_architecture(
    mut architecture: Architecture,
) -> Result<ModelConfig, ConfigError> {
    architecture.mtp = None;
    let facts = architecture.model_facts();
    from_facts(
        &facts,
        &architecture,
        architecture
            .stored_format(sparkflash_model::Part::DenseMlp)
            .map(sparkflash_model::architecture::WeightFormat::stored_format),
    )
}

/// A checkpoint's `config.json` text as the base reads it, and whether it was described: the
/// release's own spelling as it always parsed ([ModelConfig::from_json]), else another
/// architecture's spelling through its description ([host_config]).
///
/// # Errors
/// Neither reading opens the text; both refusals are named.
pub fn checkpoint_config(text: &str) -> Result<(ModelConfig, bool), ConfigError> {
    match ModelConfig::from_json(text) {
        Ok(config) => Ok((config, false)),
        Err(typed) => host_config(text)
            .map(|config| (config, true))
            .map_err(|described| {
                format!(
                    "as the release's spelling, {typed}; as a described architecture, {described}"
                )
            }),
    }
}

/// The host forward's open: [from_config], refused first for every wiring fact the host does not
/// run ([refuse_unrun_wiring] at [HOST_RUNS]).
///
/// # Errors
/// As [from_config], and the wiring the host has not built, by name.
pub fn host_config(text: &str) -> Result<ModelConfig, ConfigError> {
    let architecture = Architecture::from_json(text).map_err(|error| error.to_string())?;
    let facts = architecture.model_facts();
    refuse_unrun_wiring(&facts, "the host forward", &host_forward_runs())?;
    let config = from_config(text)?;
    refuse_unstreamed_types(&facts, &config)?;
    Ok(config)
}

/// [host_config] over a checkpoint directory: its `config.json` with the documents beside it
/// applied ([Architecture::from_checkpoint_dir]), so a release that writes its per-layer split
/// only in its quantization groups (Inkling's `hf_quant_config.json`) opens the classes it
/// stores, and the walked target alone when the layout keeps the drafter in a file of its own
/// ([sparkflash_model::layout::walked]). A directory holding `config.json` alone reads as
/// [host_config] does.
///
/// # Errors
/// As [host_config].
pub fn host_config_dir(dir: &std::path::Path) -> Result<ModelConfig, ConfigError> {
    let architecture = Architecture::from_checkpoint_dir(dir).map_err(|error| error.to_string())?;
    // A drafter in a file of its own is attached beside the walk, not walked as stages: the
    // target the host runs is the one the base's plan runs ([sparkflash_model::layout::walked]).
    let architecture =
        sparkflash_model::layout::walked(architecture).map_err(|error| error.to_string())?;
    let facts = architecture.model_facts();
    refuse_unrun_wiring(&facts, "the host forward", &host_forward_runs())?;
    let config = from_facts(
        &facts,
        &architecture,
        architecture
            .stored_format(sparkflash_model::Part::DenseMlp)
            .map(sparkflash_model::architecture::WeightFormat::stored_format),
    )?;
    refuse_unstreamed_types(&facts, &config)?;
    Ok(config)
}
