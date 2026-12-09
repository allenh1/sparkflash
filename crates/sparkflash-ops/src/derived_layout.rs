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

//! The layout of a checkpoint no shipped or cached layout describes (a layout derived from the shared naming, D137, with the Hugging Face decoder template's arithmetic, D138).
//!
//! The base reads every checkpoint through a layout ([sparkflash_model::layout]): `[[tensor]]`
//! rows map stored names to the base's slots and `[stacks.language.parts]` state the producer's
//! arithmetic. A grouped-query or Gated DeltaNet decoder in the shared Hugging Face spelling has
//! no file of its own, so [derive] writes one from the checkpoint itself: the rows from
//! [crate::naming] (every name the dialect spells, each stored class read from the headers, a
//! block-scaled FP8 projection's `_scale_inv` beside it), and the parts from one template,
//! [TEMPLATE], plus the facts the tensors and the configuration prove (per-head q/k norms, the
//! query's output gate, the router's score function, the stream's type). [register] hands the
//! text to [sparkflash_model::layout::register_derived], so every base reader in the process (the
//! description, the plan, the loader) reads it as it reads a shipped file.
//!
//! Nothing here chooses arithmetic: a family whose producer computes otherwise than the template
//! states needs a layout of its own, which `sparkflash onboard` starts from this text.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde_json::Value;
use sparkflash_model::Architecture;
use sparkflash_model::architecture::{AttentionKind, Ffn, OutputGate, Score, WeightFormat};
use sparkflash_weights::dtype::DType;
use sparkflash_weights::weights::WeightSource;

use crate::naming::{AttentionNames, ExpertNames, FfnNames, NamingDialect};

/// The Hugging Face decoder's arithmetic every derived layout states (D138).
pub const TEMPLATE: &str = include_str!("../../../models/templates/hf-decoder.toml");

/// Where [TEMPLATE] lives in the tree, for a refusal that names it.
pub const TEMPLATE_ORIGIN: &str = "models/templates/hf-decoder.toml";

/// The tile an FP8 projection's inverse scales cover, on both axes: the only block the base's
/// FP8 bodies read.
const FP8_BLOCK: usize = 128;

/// The rank share an NVFP4 expert's intermediate axis rounds to (the Qwen3.8 NVFP4 layout's).
const NVFP4_TILE: usize = 64;

/// How a row repeats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Repeat {
    Once,
    Layers,
    Experts,
}

/// One tensor's base reading: everything a row states but its name and stored class.
#[derive(Debug, Clone)]
struct Reading {
    /// The base's slot, with `{layer}` and `{expert}` where the row repeats.
    slot: String,
    part: &'static str,
    role: &'static str,
    shape: Vec<String>,
    split: &'static str,
    repeat: Repeat,
    /// The layer kind the row is selected by (`attention = "gqa"` and its kin).
    kind: Option<(&'static str, &'static str)>,
    /// The runs a fused projection's first axis stacks.
    sections: Vec<String>,
    /// The resident group a row its role and split place in none is held in (the shipped
    /// layouts' `resident` key).
    resident: Option<&'static str>,
}

impl Reading {
    fn new(slot: &str, part: &'static str, role: &'static str, shape: &[&str]) -> Self {
        Self {
            slot: slot.to_owned(),
            part,
            role,
            shape: shape.iter().map(|dim| (*dim).to_owned()).collect(),
            split: "whole",
            repeat: Repeat::Once,
            kind: None,
            sections: Vec::new(),
            resident: None,
        }
    }

    fn split(mut self, split: &'static str) -> Self {
        self.split = split;
        self
    }

    fn layers(mut self, kind: (&'static str, &'static str)) -> Self {
        self.repeat = Repeat::Layers;
        self.kind = Some(kind);
        self
    }

    fn every_layer(mut self) -> Self {
        self.repeat = Repeat::Layers;
        self
    }

    fn sections(mut self, sections: &[&str]) -> Self {
        self.sections = sections.iter().map(|run| (*run).to_owned()).collect();
        self
    }

    /// The inverse-scale grid's reading: one value a [FP8_BLOCK] tile, on the same split.
    fn scale(&self) -> Self {
        let tiles = |dim: &String| format!("({dim} + {}) / {FP8_BLOCK}", FP8_BLOCK - 1);
        Self {
            slot: self.slot.replace(".weight", ".scale"),
            shape: self.shape.iter().map(tiles).collect(),
            sections: self
                .sections
                .iter()
                .map(|run| format!("{run} / {FP8_BLOCK}"))
                .collect(),
            ..self.clone()
        }
    }
}

/// One emitted row: a templated name, its reading, and the stored class each layer holds it in.
struct Row {
    name: String,
    reading: Reading,
    tile: Option<usize>,
    /// Stored class to the layers that hold it in that class (empty for a row read once).
    classes: BTreeMap<&'static str, BTreeSet<usize>>,
}

/// The rows of one checkpoint, in forward order, keyed by templated name.
#[derive(Default)]
struct Rows {
    rows: Vec<Row>,
    at: BTreeMap<String, usize>,
}

/// What a derivation reads: the checkpoint's headers and the dialect's spelling.
struct Reader<'a, S: WeightSource + ?Sized> {
    source: &'a S,
    architecture: &'a Architecture,
    root: &'static str,
    rows: Rows,
    /// Every stored name a row reads, so the names beside the decoder are the rest.
    claimed: BTreeSet<String>,
}

impl<S: WeightSource + ?Sized> Reader<'_, S> {
    /// The checkpoint's name with this layer's and expert's indices replaced by placeholders.
    fn template(&self, name: &str, layer: Option<usize>, expert: Option<usize>) -> String {
        let mut name = name.to_owned();
        if let Some(layer) = layer {
            let concrete = format!("{}.{layer}.", self.root);
            if let Some(rest) = name.strip_prefix(&concrete) {
                name = format!("{}.{{layer}}.{rest}", self.root);
            }
        }
        if let Some(expert) = expert {
            name = name.replacen(&format!(".experts.{expert}."), ".experts.{expert}.", 1);
        }
        name
    }

    /// The stored class a row states for `name`.
    fn class(
        &self,
        name: &str,
        reading: &Reading,
    ) -> Result<(&'static str, Option<usize>), String> {
        let spec = self
            .source
            .spec(name)
            .map_err(|error| format!("the checkpoint's {name} cannot be read: {error}"))?;
        let nvfp4 = matches!(
            self.architecture.quantization.expert_format,
            WeightFormat::NvFp4 { .. }
        );
        Ok(match spec.dtype {
            DType::BF16 => ("bf16", None),
            DType::F32 => ("f32", None),
            DType::F8E4M3 => ("f8e4m3", None),
            DType::U8 | DType::F4E2M1 if nvfp4 && reading.role == "experts" => {
                ("expert", Some(NVFP4_TILE))
            }
            other => {
                return Err(format!(
                    "{name} is stored {other:?}, which a derived layout does not read (BF16, F32, \
                     block-scaled FP8 E4M3 and NVFP4 experts); this family needs a layout of its own"
                ));
            }
        })
    }

    /// Record `name` (layer `layer`, expert `expert`) under `reading`, and its inverse scales
    /// beside it when it is stored FP8.
    fn add(
        &mut self,
        name: &str,
        layer: Option<usize>,
        expert: Option<usize>,
        reading: Reading,
    ) -> Result<(), String> {
        let (class, tile) = self.class(name, &reading)?;
        let mut reading = reading;
        if tile.is_some() {
            reading.split = match reading.split {
                "rows" => "expert_rows",
                _ => "expert_columns",
            };
        }
        let scale = (class == "f8e4m3").then(|| reading.scale());
        self.record(name, layer, expert, reading, class, tile)?;
        if let Some(scale) = scale {
            let companion = format!("{name}_scale_inv");
            let (class, _) = self.class(&companion, &scale).map_err(|_| {
                format!(
                    "{name} is stored FP8 E4M3 and the checkpoint has no {companion}, the \
                     inverse scale a block-scaled projection keeps beside it"
                )
            })?;
            // A key/value split's plane states its block, since heads may share one.
            let tile = (scale.split == "kv_rows").then_some(FP8_BLOCK);
            self.record(&companion, layer, expert, scale, class, tile)?;
        }
        Ok(())
    }

    fn record(
        &mut self,
        name: &str,
        layer: Option<usize>,
        expert: Option<usize>,
        reading: Reading,
        class: &'static str,
        tile: Option<usize>,
    ) -> Result<(), String> {
        self.claimed.insert(name.to_owned());
        let template = self.template(name, layer, expert);
        let index = match self.rows.at.get(&template) {
            Some(index) => *index,
            None => {
                self.rows.rows.push(Row {
                    name: template.clone(),
                    reading,
                    tile,
                    classes: BTreeMap::new(),
                });
                self.rows
                    .at
                    .insert(template.clone(), self.rows.rows.len() - 1);
                self.rows.rows.len() - 1
            }
        };
        let row = &mut self.rows.rows[index];
        let layer = layer.unwrap_or(0);
        if let Some((held, _)) = row
            .classes
            .iter()
            .find(|(held, layers)| **held != class && layers.contains(&layer))
        {
            return Err(format!(
                "{template} is stored {held} and {class} within layer {layer}; a derived row \
                 states one class a layer"
            ));
        }
        row.classes.entry(class).or_default().insert(layer);
        Ok(())
    }

    fn expert(
        &mut self,
        names: &ExpertNames,
        layer: usize,
        expert: Option<usize>,
        slot: &str,
        widths: (&'static str, &'static str),
    ) -> Result<(), String> {
        let (part, role, width) = match widths {
            ("experts", width) => ("moe", "experts", width),
            ("shared_expert", width) => ("moe", "shared_expert", width),
            (_, width) => ("dense_mlp", "dense_mlp", width),
        };
        let kind = if part == "moe" {
            ("ffn", "moe")
        } else {
            ("ffn", "dense")
        };
        for (name, projection, shape, split) in [
            (&names.gate, "w1", [width, "hidden"], "rows"),
            (&names.up, "w3", [width, "hidden"], "rows"),
            (&names.down, "w2", ["hidden", width], "columns"),
        ] {
            let mut reading =
                Reading::new(&format!("{slot}.{projection}.weight"), part, role, &shape)
                    .layers(kind)
                    .split(split);
            if expert.is_some() {
                reading.repeat = Repeat::Experts;
            }
            self.add(name, Some(layer), expert, reading)?;
        }
        Ok(())
    }
}

/// The configuration key that states the checkpoint's dtype (`torch_dtype`, or the newer
/// `dtype`), at the root or under `text_config`.
fn dtype_key(config: &Value) -> Option<String> {
    let text = config.get("text_config");
    ["torch_dtype", "dtype"].iter().find_map(|key| {
        if config.get(*key).is_some_and(Value::is_string) {
            Some((*key).to_owned())
        } else if text
            .and_then(|text| text.get(*key))
            .is_some_and(Value::is_string)
        {
            Some(format!("text_config.{key}"))
        } else {
            None
        }
    })
}

/// One part's facts, in the order they are stated.
type Facts = Vec<(String, String)>;

fn set(parts: &mut Vec<(String, Facts)>, part: &str, name: &str, value: String) {
    let index = match parts.iter().position(|(held, _)| held == part) {
        Some(index) => index,
        None => {
            parts.push((part.to_owned(), Vec::new()));
            parts.len() - 1
        }
    };
    let facts = &mut parts[index].1;
    match facts.iter_mut().find(|(held, _)| held == name) {
        Some(fact) => fact.1 = value,
        None => facts.push((name.to_owned(), value)),
    }
}

fn text(value: &str) -> String {
    toml::Value::String(value.to_owned()).to_string()
}

fn key(path: &str) -> String {
    format!("{{ key = {} }}", text(path))
}

/// The template's parts, each fact's value as inline TOML.
fn template_parts() -> Result<Vec<(String, Facts)>, String> {
    let template: toml::Value = toml::from_str(TEMPLATE)
        .map_err(|error| format!("{TEMPLATE_ORIGIN} does not parse: {error}"))?;
    let parts = template
        .get("stacks")
        .and_then(|stacks| stacks.get("language"))
        .and_then(|language| language.get("parts"))
        .and_then(toml::Value::as_array)
        .ok_or_else(|| format!("{TEMPLATE_ORIGIN} states no [[stacks.language.parts]]"))?;
    let mut out = Vec::new();
    for part in parts {
        let name = part
            .get("part")
            .and_then(toml::Value::as_str)
            .ok_or_else(|| format!("{TEMPLATE_ORIGIN} has a part with no name"))?;
        let mut facts = Vec::new();
        for fact in part
            .get("facts")
            .and_then(toml::Value::as_array)
            .into_iter()
            .flatten()
        {
            let (Some(fact_name), Some(value)) = (
                fact.get("name").and_then(toml::Value::as_str),
                fact.get("value"),
            ) else {
                return Err(format!(
                    "{TEMPLATE_ORIGIN} has a {name} fact with no name or value"
                ));
            };
            facts.push((fact_name.to_owned(), value.to_string()));
        }
        out.push((name.to_owned(), facts));
    }
    Ok(out)
}

/// The layout `source` is read through, derived from its headers and `config` (the checkpoint's
/// `config.json`, which `architecture` was parsed from).
///
/// # Errors
/// The naming's refusal ([NamingDialect::probe], [NamingDialect::names]), a mixer the shared
/// spelling does not name tensor by tensor (MLA, KDA, Inkling's), attention biases, a stored
/// class no derived row reads, an FP8 projection without its inverse scale, a configuration that
/// states no dtype, or NVFP4 experts whose activation rule no configuration group states.
pub fn derive<S: WeightSource + ?Sized>(
    architecture: &Architecture,
    config: &Value,
    source: &S,
) -> Result<String, String> {
    if architecture.attention_bias {
        return Err(
            "the configuration sets attention_bias, and the shared spelling names no projection \
             bias; this family needs a layout of its own"
                .to_owned(),
        );
    }
    let dialect = NamingDialect::probe(architecture, source)?;
    let names = dialect.names(architecture)?;
    let stream = dtype_key(config).ok_or_else(|| {
        "the configuration states no torch_dtype or dtype, so a derived layout cannot state the \
         stream's type"
            .to_owned()
    })?;
    let mut reader = Reader {
        source,
        architecture,
        root: dialect.layer_root(),
        rows: Rows::default(),
        claimed: BTreeSet::new(),
    };
    reader.add(
        &names.embed,
        None,
        None,
        Reading::new(
            "embed.weight",
            "embedding",
            "embedding",
            &["vocab", "hidden"],
        ),
    )?;
    reader.add(
        &names.norm,
        None,
        None,
        Reading::new("norm.weight", "rms_norm", "norm", &["hidden"]),
    )?;
    let (mut gqa, mut gdn, mut dense, mut moe) = (false, false, false, false);
    let (mut qk_norm, mut gate) = (false, None);
    for (layer, spelled) in architecture.layers.iter().zip(&names.layers) {
        let index = layer.index;
        reader.add(
            &spelled.input_norm,
            Some(index),
            None,
            Reading::new(
                "layers.{layer}.attn_norm.weight",
                "rms_norm",
                "norm",
                &["hidden"],
            )
            .every_layer(),
        )?;
        reader.add(
            &spelled.post_norm,
            Some(index),
            None,
            Reading::new(
                "layers.{layer}.ffn_norm.weight",
                "rms_norm",
                "norm",
                &["hidden"],
            )
            .every_layer(),
        )?;
        match (&spelled.attention, &layer.attention.kind) {
            (
                AttentionNames::Gqa {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    g,
                },
                AttentionKind::Gqa { output_gate, .. },
            ) => {
                gqa = true;
                gate = gate.or(*output_gate);
                let query = if *output_gate == Some(OutputGate::QueryChannels) {
                    "2 * heads * head_dim"
                } else {
                    "heads * head_dim"
                };
                let kind = ("attention", "gqa");
                let at = |slot: &str, shape: &[&str], split| {
                    Reading::new(slot, "gqa_attention", "attention", shape)
                        .layers(kind)
                        .split(split)
                };
                for (name, reading) in [
                    (
                        q,
                        at("layers.{layer}.attn.wq.weight", &[query, "hidden"], "rows"),
                    ),
                    (
                        k,
                        at(
                            "layers.{layer}.attn.wk.weight",
                            &["kv_heads * head_dim", "hidden"],
                            "kv_rows",
                        ),
                    ),
                    (
                        v,
                        at(
                            "layers.{layer}.attn.wv.weight",
                            &["kv_heads * head_dim", "hidden"],
                            "kv_rows",
                        ),
                    ),
                    (
                        o,
                        at(
                            "layers.{layer}.attn.wo.weight",
                            &["hidden", "heads * head_dim"],
                            "columns",
                        ),
                    ),
                ] {
                    reader.add(name, Some(index), None, reading)?;
                }
                // A gate of its own: one value a head, or one a channel, cut by head.
                let gate_rows = match output_gate {
                    Some(OutputGate::OwnHeads) => Some("heads"),
                    Some(OutputGate::OwnChannels) => Some("heads * head_dim"),
                    Some(OutputGate::QueryChannels) | None => None,
                };
                if let (Some(rows), Some(g)) = (gate_rows, g) {
                    let reading = at("layers.{layer}.attn.wg.weight", &[rows, "hidden"], "rows");
                    reader.add(g, Some(index), None, reading)?;
                }
                for (name, slot) in [
                    (q_norm, "layers.{layer}.attn.q_head_norm.weight"),
                    (k_norm, "layers.{layer}.attn.k_head_norm.weight"),
                ] {
                    if let Some(name) = name {
                        qk_norm = true;
                        reader.add(name, Some(index), None, at(slot, &["head_dim"], "whole"))?;
                    }
                }
            }
            (AttentionNames::Gdn(spelled), AttentionKind::Gdn(_)) => {
                gdn = true;
                let kind = ("attention", "gdn");
                let at = |slot: &str, shape: &[&str], split| {
                    Reading::new(slot, "gdn_scan", "attention", shape)
                        .layers(kind)
                        .split(split)
                };
                let fused = ["gdn_key_width", "gdn_key_width", "gdn_value_width"];
                let width = "2 * gdn_key_width + gdn_value_width";
                for (name, reading) in [
                    (
                        &spelled.qkv,
                        at(
                            "layers.{layer}.attn.in_proj_qkv.weight",
                            &[width, "hidden"],
                            "rows",
                        )
                        .sections(&fused),
                    ),
                    (
                        &spelled.z,
                        at(
                            "layers.{layer}.attn.in_proj_z.weight",
                            &["gdn_value_width", "hidden"],
                            "rows",
                        ),
                    ),
                    (
                        &spelled.a,
                        at(
                            "layers.{layer}.attn.in_proj_a.weight",
                            &["gdn_value_heads", "hidden"],
                            "rows",
                        ),
                    ),
                    (
                        &spelled.b,
                        at(
                            "layers.{layer}.attn.in_proj_b.weight",
                            &["gdn_value_heads", "hidden"],
                            "rows",
                        ),
                    ),
                    (
                        &spelled.out,
                        at(
                            "layers.{layer}.attn.out_proj.weight",
                            &["hidden", "gdn_value_width"],
                            "columns",
                        ),
                    ),
                    (
                        &spelled.conv,
                        at(
                            "layers.{layer}.attn.conv1d.weight",
                            &[width, "1", "gdn_conv"],
                            "conv",
                        )
                        .sections(&fused),
                    ),
                    (
                        &spelled.a_log,
                        at("layers.{layer}.attn.A_log", &["gdn_value_heads"], "vector"),
                    ),
                    (
                        &spelled.dt_bias,
                        at(
                            "layers.{layer}.attn.dt_bias",
                            &["gdn_value_heads"],
                            "vector",
                        ),
                    ),
                    (
                        &spelled.norm,
                        at(
                            "layers.{layer}.attn.norm.weight",
                            &["gdn_value_dim"],
                            "whole",
                        ),
                    ),
                ] {
                    reader.add(name, Some(index), None, reading)?;
                }
            }
            _ => {
                return Err(format!(
                    "layer {index}'s attention is neither grouped-query attention nor a Gated \
                     DeltaNet, which a derived layout spells; this family needs a layout of its own"
                ));
            }
        }
        match (&spelled.ffn, &layer.ffn) {
            (FfnNames::Dense(spelled), Ffn::Dense(_)) => {
                dense = true;
                reader.expert(
                    spelled,
                    index,
                    None,
                    "layers.{layer}.ffn",
                    ("dense", "intermediate"),
                )?;
            }
            (
                FfnNames::Moe {
                    router,
                    bias,
                    experts,
                    shared,
                    shared_gate,
                },
                Ffn::Moe(_),
            ) => {
                moe = true;
                let kind = ("ffn", "moe");
                reader.add(
                    router,
                    Some(index),
                    None,
                    Reading::new(
                        "layers.{layer}.ffn.gate.weight",
                        "moe",
                        "router",
                        &["routed", "hidden"],
                    )
                    .layers(kind),
                )?;
                if let Some(bias) = bias {
                    reader.add(
                        bias,
                        Some(index),
                        None,
                        Reading::new("layers.{layer}.ffn.gate.bias", "moe", "router", &["routed"])
                            .layers(kind),
                    )?;
                }
                for (expert, spelled) in experts.iter().enumerate() {
                    reader.expert(
                        spelled,
                        index,
                        Some(expert),
                        "layers.{layer}.ffn.experts.{expert}",
                        ("experts", "moe_intermediate"),
                    )?;
                }
                if let Some(spelled) = shared {
                    reader.expert(
                        spelled,
                        index,
                        None,
                        "layers.{layer}.ffn.shared_experts",
                        ("shared_expert", "shared_width"),
                    )?;
                }
                if let Some(gate) = shared_gate {
                    let mut reading = Reading::new(
                        "layers.{layer}.ffn.shared_gate.weight",
                        "moe",
                        "shared_expert",
                        &["1", "hidden"],
                    )
                    .layers(kind);
                    reading.split = "whole";
                    // Held whole beside the router, as the shipped Qwen layouts state it.
                    reading.resident = Some("router");
                    reader.add(gate, Some(index), None, reading)?;
                }
            }
            _ => {
                return Err(format!(
                    "layer {index}'s feed-forward block is spelled otherwise than its kind"
                ));
            }
        }
    }
    // A tied head reads the embedding's table under the head's slot.
    reader.add(
        &names.head,
        None,
        None,
        Reading::new("head.weight", "lm_head", "lm_head", &["vocab", "hidden"]),
    )?;

    let mut order = vec!["embedding", "rms_norm"];
    if gdn {
        order.push("gdn_scan");
    }
    if gqa {
        order.push("gqa_attention");
    }
    if dense {
        order.push("dense_mlp");
    }
    if moe {
        order.push("moe");
    }
    order.push("lm_head");

    let mut parts: Vec<(String, Facts)> = template_parts()?
        .into_iter()
        .filter(|(part, _)| order.contains(&part.as_str()))
        .collect();
    if architecture.zero_centered_norms() {
        // The family's own norm (Qwen3.5's): the gain is stored around zero and multiplies in
        // f32, `(1 + weight.float())`, before the product returns to the input type.
        set(&mut parts, "rms_norm", "weight", text("zero_centred"));
        set(&mut parts, "rms_norm", "weight_multiply", text("f32"));
    }
    match gate.filter(|_| gqa) {
        Some(OutputGate::QueryChannels) => {
            set(
                &mut parts,
                "gqa_attention",
                "gate_activation",
                text("sigmoid"),
            );
        }
        // transformers' Laguna: `softplus(g_proj(x).float())`, cast back to the input type.
        Some(own @ (OutputGate::OwnHeads | OutputGate::OwnChannels)) => {
            set(
                &mut parts,
                "gqa_attention",
                "gate_activation",
                text("softplus"),
            );
            set(&mut parts, "gqa_attention", "gate_form", text(own.name()));
        }
        None => {}
    }
    if gqa && qk_norm {
        set(&mut parts, "gqa_attention", "qk_norm", text("rms"));
    }
    if let Some(Ffn::Moe(routed)) = architecture
        .layers
        .iter()
        .map(|layer| &layer.ffn)
        .find(|ffn| matches!(ffn, Ffn::Moe(_)))
    {
        match routed.score {
            Score::Softmax => {
                set(&mut parts, "moe", "router", text("softmax"));
                set(&mut parts, "moe", "router_softmax", text("f32"));
                set(&mut parts, "moe", "router_weights", text("logits"));
            }
            Score::Sigmoid => {
                set(&mut parts, "moe", "router", text("sigmoid"));
                if routed.selection_bias {
                    set(&mut parts, "moe", "selection_bias", text("learned"));
                }
                if routed.norm_topk {
                    set(&mut parts, "moe", "router_weights", text("selected_share"));
                }
            }
            Score::SqrtSoftPlus => {}
        }
        if routed.shared_experts > 0 && routed.shared_gated {
            set(&mut parts, "moe", "shared_gate", text("sigmoid"));
        }
    }
    set(
        &mut parts,
        "hyper_connection",
        "stream_update",
        key(&stream),
    );
    set(&mut parts, "lm_head", "logits", key(&stream));
    match architecture.quantization.dense_format {
        WeightFormat::Fp8Tile { .. } => {
            set(
                &mut parts,
                "quantize",
                "activations",
                key("quantization_config.activation_scheme"),
            );
            set(
                &mut parts,
                "quantize",
                "activation_group",
                FP8_BLOCK.to_string(),
            );
        }
        _ if matches!(
            architecture.quantization.expert_format,
            WeightFormat::NvFp4 { .. }
        ) =>
        {
            let group = "quantization_config.config_groups.group_0.input_activations";
            let stated = group
                .split('.')
                .try_fold(config, |value, step| value.get(step))
                .is_some();
            if !stated {
                return Err(format!(
                    "the experts are stored NVFP4 and the configuration states no {group}, so a \
                     derived layout cannot state their activation rule; this family needs a \
                     layout of its own"
                ));
            }
            set(&mut parts, "quantize", "activations", text("nvfp4_static"));
            for (fact, field) in [
                ("activation_dynamic", "dynamic"),
                ("activation_bits", "num_bits"),
                ("activation_group", "group_size"),
            ] {
                set(
                    &mut parts,
                    "quantize",
                    fact,
                    key(&format!("{group}.{field}")),
                );
            }
        }
        _ => {}
    }

    let beside = beside_the_decoder(&reader)?;

    let mut out = String::new();
    let quantization = architecture.quantization.method.as_deref();
    let id = match quantization {
        Some(method) => format!(
            "derived-{}-{}",
            architecture.family,
            method.to_ascii_lowercase()
        ),
        None => format!("derived-{}", architecture.family),
    };
    let list = |values: &[String]| {
        values
            .iter()
            .map(|value| text(value))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let _ = writeln!(
        out,
        "# Derived by sparkflash from the checkpoint's own headers (D137: a layout derived from the shared naming); the parts are\n\
         # {TEMPLATE_ORIGIN}'s (D138: the Hugging Face decoder template) and the facts its tensors and configuration prove.\n"
    );
    let _ = writeln!(out, "schema = 1\nid = {}\n", text(&id));
    let _ = writeln!(out, "[match]");
    let _ = writeln!(
        out,
        "architectures = [{}]",
        list(&architecture.architectures)
    );
    let _ = writeln!(
        out,
        "model_types = [{}]",
        list(std::slice::from_ref(&architecture.family))
    );
    if let Some(method) = quantization {
        let _ = writeln!(out, "quantization = [{}]", text(method));
    }
    let _ = writeln!(
        out,
        "\n[stacks.language]\norder = [{}]",
        order
            .iter()
            .map(|part| text(part))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for (part, facts) in &parts {
        let _ = writeln!(out, "\n[[stacks.language.parts]]\npart = {}", text(part));
        for (name, value) in facts {
            let _ = writeln!(
                out,
                "[[stacks.language.parts.facts]]\nname = {}\nvalue = {value}",
                text(name)
            );
        }
    }
    for row in &reader.rows.rows {
        let grouped = row.classes.len() > 1;
        for (class, layers) in &row.classes {
            let reading = &row.reading;
            let _ = writeln!(out, "\n[[tensor]]\nname = {}", text(&row.name));
            let _ = writeln!(out, "slot = {}", text(&reading.slot));
            let _ = writeln!(
                out,
                "part = {}\nrole = {}",
                text(reading.part),
                text(reading.role)
            );
            let _ = writeln!(out, "dtype = {}", text(class));
            let shape = reading
                .shape
                .iter()
                .map(|dim| match dim.parse::<usize>() {
                    Ok(literal) => literal.to_string(),
                    Err(_) => text(dim),
                })
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(out, "shape = [{shape}]\nsplit = {}", text(reading.split));
            if let Some(tile) = row.tile {
                let _ = writeln!(out, "tile = {tile}");
            }
            if !reading.sections.is_empty() {
                let _ = writeln!(out, "sections = [{}]", list(&reading.sections));
            }
            if let Some(group) = reading.resident {
                let _ = writeln!(out, "resident = {}", text(group));
            }
            match reading.repeat {
                Repeat::Once => {}
                Repeat::Layers => {
                    let _ = writeln!(out, "repeat = \"layers\"");
                }
                Repeat::Experts => {
                    let _ = writeln!(out, "repeat = \"experts\"");
                }
            }
            let mut when = Vec::new();
            if let Some((axis, kind)) = reading.kind {
                when.push(format!("{axis} = {}", text(kind)));
            }
            if grouped {
                let listed = layers
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                when.push(format!("layers = [{listed}]"));
            }
            if !when.is_empty() {
                let _ = writeln!(out, "when = {{ {} }}", when.join(", "));
            }
        }
    }
    for (name, part, class, shape) in &beside {
        let _ = writeln!(out, "\n[[tensor]]\nname = {}", text(name));
        let stack = if *part == "vision" { "vision" } else { "draft" };
        let _ = writeln!(
            out,
            "part = {}\nrole = {}\nstack = {}",
            text(part),
            text(part),
            text(stack)
        );
        let shape = shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            out,
            "dtype = {}\nshape = [{shape}]\nsplit = \"whole\"",
            text(class)
        );
        let _ = writeln!(
            out,
            "unloaded = {}",
            text(&format!(
                "the {} the derived decoder does not read; the plan places nothing for it",
                if *part == "vision" {
                    "vision tower"
                } else {
                    "draft stage"
                }
            ))
        );
    }
    Ok(out)
}

/// The stored names no decoder row reads, each with the stack it sits in
/// ([crate::naming::beside_the_decoder]), its stored class and its shape. A derived layout states
/// them stored but unloaded: its template reads the decoder alone, and a tower or draft stage
/// with no row would stop the plan at the first of their names.
///
/// # Errors
/// A stored name that is neither the decoder's nor beside it in the shared spelling, or one
/// stored in a class no layout row names.
///
/// One entry: the stored name, the class of the row that refused it, the spelling that was
/// tried, and the shapes those spellings would have needed.
type BesideTheDecoder = Vec<(String, &'static str, &'static str, Vec<usize>)>;

fn beside_the_decoder<S: WeightSource + ?Sized>(
    reader: &Reader<'_, S>,
) -> Result<BesideTheDecoder, String> {
    let mut beside = Vec::new();
    for name in reader.source.names() {
        if reader.claimed.contains(&name) {
            continue;
        }
        let part = crate::naming::beside_the_decoder(&name).ok_or_else(|| {
            format!(
                "the checkpoint stores {name}, which is neither a decoder tensor nor a vision \
                 tower's or draft stage's in the shared spelling; this family needs a layout of \
                 its own"
            )
        })?;
        let spec = reader
            .source
            .spec(&name)
            .map_err(|error| format!("the checkpoint's {name} cannot be read: {error}"))?;
        let class = match spec.dtype {
            DType::BF16 => "bf16",
            DType::F32 => "f32",
            DType::F8E4M3 => "f8e4m3",
            DType::F8E8M0 => "f8e8m0",
            DType::U8 => "u8",
            DType::I64 => "i64",
            other => {
                return Err(format!(
                    "{name} is stored {other:?}, which no layout row names; this family needs a \
                     layout of its own"
                ));
            }
        };
        beside.push((name, part, class, spec.shape.clone()));
    }
    beside.sort();
    Ok(beside)
}

/// Derive `source`'s layout ([derive]) and register it for this process
/// ([sparkflash_model::layout::register_derived]), unless a shipped or cached layout already
/// describes the checkpoint. Returns the derived layout's text, or `None` when a file describes
/// the checkpoint.
///
/// # Errors
/// As [derive], or the registry's refusal (a different layout already derived under the id).
pub fn register<S: WeightSource + ?Sized>(
    architecture: &Architecture,
    config: &Value,
    source: &S,
) -> Result<Option<String>, String> {
    if let Some(held) =
        sparkflash_model::layout::matching(architecture).map_err(|error| error.to_string())?
    {
        // The layout this process derived for the checkpoint earlier answers again with its
        // text (a derivation is deterministic); any other is a shipped or cached one.
        let again = derive(architecture, config, source).ok().filter(|text| {
            sparkflash_model::layout::Layout::parse("derived", text)
                .is_ok_and(|derived| derived.id == held.id)
        });
        return Ok(again);
    }
    let text = derive(architecture, config, source)?;
    sparkflash_model::layout::register_derived(
        &format!("derived from the {} checkpoint", architecture.family),
        &text,
    )
    .map_err(|error| error.to_string())?;
    Ok(Some(text))
}
