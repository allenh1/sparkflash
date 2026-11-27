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

//! The DFly2 drafter's weight map.
//!
//! A DFly2 drafter is a side-loaded artifact: like DFlash 2 it lives in its own directory beside
//! the target's checkpoint and is read when a draft is taken, so the target's plan, layout and
//! manifests do not change when one is named. This module is its address map - every tensor the
//! release stores, at the name, dtype and logical shape the arithmetic reads - and the audit that
//! says whether a directory holds exactly that.
//!
//! Logical shapes are the arithmetic's, not the container's: the routed experts are FP4 E2M1
//! packed two values a byte, which the container spells `I8` with the last dimension halved, so
//! the map states the unpacked width and [DType::F4E2M1], and the index's logical spec is what
//! the audit compares against (docs/models/ds41-dfly2-b6.md, section 2).
//!
//! For the released checkpoint the map is 2,392 tensors and 8.24 GiB: 22 outside the layers, and
//! 790 in each of the three (22 dense, 768 expert codes and scales).

use std::collections::BTreeMap;

use sparkflash_model::dfly2::Dfly2Config;
use sparkflash_weights::dtype::DType;

use crate::scan_report::TensorIndex;

/// The name every tensor in the release carries before its module path.
pub const PREFIX: &str = "model.";

/// The three mHC mix scales a layer stores (`hc_{attn,ffn}_scale`).
///
/// Three is the number of mix groups, not the stream multiplicity: the target's own layers
/// carry the same `[3]` (models/layouts/deepseek-v41.toml:299-303,
/// crates/sparkflash-model-deepseek-v41/src/forward/mhc.rs:91), so `hc_mult` 4 does not make it
/// 4.
pub const HC_SCALES: usize = 3;

/// The group a tensor belongs to, for the byte report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Dfly2Group {
    /// The three layers' MLA, their norms and the mHC mixes.
    Attention,
    /// The routed experts of the three layers: six sevenths of the release.
    Experts,
    /// The `shared_experts` SwiGLU a layer adds to its routed sum.
    Shared,
    /// `hidden_correction`, which turns a draft hidden into a token.
    Correction,
    /// `mtp_fusion`, which folds the target's last hidden into slot 0.
    Fusion,
    /// `final_norm`.
    Norm,
}

impl Dfly2Group {
    /// The group's name, for a report row.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Attention => "attention",
            Self::Experts => "experts",
            Self::Shared => "shared_experts",
            Self::Correction => "hidden_correction",
            Self::Fusion => "mtp_fusion",
            Self::Norm => "final_norm",
        }
    }
}

/// One tensor a DFly2 drafter stores, at the name and logical shape its body reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dfly2Spec {
    /// The tensor's name, without [PREFIX].
    pub name: String,
    /// The dtype the arithmetic reads it at.
    pub dtype: DType,
    /// The logical shape: packed FP4 is stated at its unpacked width.
    pub shape: Vec<usize>,
    /// The group the tensor's bytes are reported under.
    pub group: Dfly2Group,
}

impl Dfly2Spec {
    fn new(name: String, dtype: DType, shape: Vec<usize>, group: Dfly2Group) -> Self {
        Self {
            name,
            dtype,
            shape,
            group,
        }
    }

    /// The logical element count.
    #[must_use]
    pub fn elements(&self) -> u64 {
        self.shape.iter().map(|dim| *dim as u64).product()
    }

    /// The bytes this tensor occupies at its logical shape: a packed FP4 tensor is half.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.dtype.storage_bytes(self.elements() as usize) as u64
    }

    /// The tensor as the container stores it: FP4 is `I8` with the last dimension halved.
    #[must_use]
    pub fn stored(&self) -> (Vec<usize>, &'static str) {
        let mut shape = self.shape.clone();
        match self.dtype {
            DType::F4E2M1 => {
                if let Some(last) = shape.last_mut() {
                    *last /= 2;
                }
                (shape, "I8")
            }
            other => (shape, other.name()),
        }
    }
}

/// Every tensor a DFly2 drafter of `config` stores, at [PREFIX]-less names.
///
/// The order is the body's: the global blocks first, then each layer's dense tensors, then each
/// layer's experts. Three shapes are worth stating because they are not the target's, and cannot
/// be:
///
/// * `ffn.gate.weight` is `[routed_experts, hidden]` - the drafter's own 128, not the target's
///   384 - and it is the only tensor in the document from which that count can be read;
/// * the correction's `q_in`/`kv_in` read the concatenation of the two normalised vectors
///   (`hidden_size * 2` wide), so they are 10,240 columns and not 5,120;
/// * `hc_*_fn` is `[(2 + hc_mult) * hc_mult, hc_mult * hidden]`, the target's own mHC mix shape;
/// * the correction's `block_gate_bias` and `block_rel_bias` are `[heads, max_block_slots]`, the
///   slots the block attention was validated for (16), not the block's 6 rows: a release with a
///   wider block than its slots must be refused, not reshaped.
///
/// A config that does not state its routed count maps `ffn.gate.*` at width zero, which no
/// directory holds: [Dfly2Config::unsourced] is the refusal that has to come before this map.
#[must_use]
pub fn tensor_specs(config: &Dfly2Config) -> Vec<Dfly2Spec> {
    let hidden = config.hidden_size;
    let inter = config.moe_intermediate_size;
    let q_width = config.q_width();
    let o_width = config.o_width();
    let correction = config.correction_width();
    let heads = config.num_attention_heads;
    let hc_mult = config.hc_mult;
    let hc_width = hc_mult * hidden;
    let hc_mix = (2 + hc_mult) * hc_mult;
    let dense =
        |name: String, shape: Vec<usize>, group| Dfly2Spec::new(name, DType::BF16, shape, group);
    let float =
        |name: String, shape: Vec<usize>, group| Dfly2Spec::new(name, DType::F32, shape, group);
    let fusion = Dfly2Group::Fusion;
    let fixed = Dfly2Group::Correction;
    let mut specs = vec![
        dense(
            "final_norm.weight".to_owned(),
            vec![hidden],
            Dfly2Group::Norm,
        ),
        dense("mtp_fusion.enorm.weight".to_owned(), vec![hidden], fusion),
        dense("mtp_fusion.hnorm.weight".to_owned(), vec![hidden], fusion),
        dense(
            "mtp_fusion.eh_proj.weight".to_owned(),
            vec![hidden, correction],
            fusion,
        ),
        dense("mtp_fusion.gate".to_owned(), vec![hidden], fusion),
        dense(
            "hidden_correction.hidden_norm.weight".to_owned(),
            vec![hidden],
            fixed,
        ),
        dense(
            "hidden_correction.embed_norm.weight".to_owned(),
            vec![hidden],
            fixed,
        ),
        dense(
            "hidden_correction.gate_proj.weight".to_owned(),
            vec![config.hidden_correction, correction],
            fixed,
        ),
        dense(
            "hidden_correction.up_proj.weight".to_owned(),
            vec![config.hidden_correction, correction],
            fixed,
        ),
        dense(
            "hidden_correction.down_proj.weight".to_owned(),
            vec![hidden, config.hidden_correction],
            fixed,
        ),
        dense(
            "hidden_correction.attention.q_in.weight".to_owned(),
            vec![config.q_lora_rank, correction],
            fixed,
        ),
        dense(
            "hidden_correction.attention.q_norm.weight".to_owned(),
            vec![config.q_lora_rank],
            fixed,
        ),
        dense(
            "hidden_correction.attention.wq_b.weight".to_owned(),
            vec![q_width, config.q_lora_rank],
            fixed,
        ),
        dense(
            "hidden_correction.attention.kv_in.weight".to_owned(),
            vec![config.head_dim, correction],
            fixed,
        ),
        dense(
            "hidden_correction.attention.kv_norm.weight".to_owned(),
            vec![config.head_dim],
            fixed,
        ),
        dense(
            "hidden_correction.attention.wo_a.weight".to_owned(),
            vec![o_width, q_width / config.o_groups],
            fixed,
        ),
        dense(
            "hidden_correction.attention.wo_b.weight".to_owned(),
            vec![hidden, o_width],
            fixed,
        ),
        float(
            "hidden_correction.attention.attn_sink".to_owned(),
            vec![heads],
            fixed,
        ),
        dense(
            "hidden_correction.attention.block_gate.weight".to_owned(),
            vec![heads, correction],
            fixed,
        ),
        float(
            "hidden_correction.attention.block_gate_bias".to_owned(),
            vec![heads, config.max_block_slots],
            fixed,
        ),
        float(
            "hidden_correction.attention.block_rel_bias".to_owned(),
            vec![heads, config.max_block_slots],
            fixed,
        ),
        float(
            "hidden_correction.attention.block_sink".to_owned(),
            vec![heads],
            fixed,
        ),
    ];
    for layer in 0..config.num_hidden_layers {
        let at = |name: &str| format!("layers.{layer}.{name}");
        let attn = Dfly2Group::Attention;
        specs.push(dense(at("attn_norm.weight"), vec![hidden], attn));
        specs.push(dense(at("ffn_norm.weight"), vec![hidden], attn));
        for path in ["attn", "ffn"] {
            specs.push(float(
                at(&format!("hc_{path}_fn")),
                vec![hc_mix, hc_width],
                attn,
            ));
            specs.push(float(at(&format!("hc_{path}_base")), vec![hc_mix], attn));
            specs.push(float(
                at(&format!("hc_{path}_scale")),
                vec![HC_SCALES],
                attn,
            ));
        }
        specs.push(dense(
            at("attn.q_norm.weight"),
            vec![config.q_lora_rank],
            attn,
        ));
        specs.push(dense(
            at("attn.kv_norm.weight"),
            vec![config.head_dim],
            attn,
        ));
        specs.push(float(at("attn.attn_sink"), vec![heads], attn));
        specs.push(dense(
            at("attn.wq_a.weight"),
            vec![config.q_lora_rank, hidden],
            attn,
        ));
        specs.push(dense(
            at("attn.wq_b.weight"),
            vec![q_width, config.q_lora_rank],
            attn,
        ));
        specs.push(dense(
            at("attn.wkv.weight"),
            vec![config.head_dim, hidden],
            attn,
        ));
        specs.push(dense(
            at("attn.wo_a.weight"),
            vec![o_width, q_width / config.o_groups],
            attn,
        ));
        specs.push(dense(at("attn.wo_b.weight"), vec![hidden, o_width], attn));
        let routed = config.routed_experts.unwrap_or(0);
        specs.push(dense(at("ffn.gate.weight"), vec![routed, hidden], attn));
        specs.push(float(at("ffn.gate.bias"), vec![routed], attn));
        specs.push(float(at("ffn.gate.bias_vl"), vec![routed], attn));
        let shared = Dfly2Group::Shared;
        specs.push(dense(
            at("ffn.shared_experts.w1.weight"),
            vec![inter, hidden],
            shared,
        ));
        specs.push(dense(
            at("ffn.shared_experts.w2.weight"),
            vec![hidden, inter],
            shared,
        ));
        specs.push(dense(
            at("ffn.shared_experts.w3.weight"),
            vec![inter, hidden],
            shared,
        ));
        // One E8M0 scale per `expert_block` inputs, and the FP4 codes at their unpacked width.
        let blocks = |width: usize| width.div_ceil(config.expert_block);
        for expert in 0..routed {
            for (weight, shape, scale) in [
                ("w1", vec![inter, hidden], vec![inter, blocks(hidden)]),
                ("w2", vec![hidden, inter], vec![hidden, blocks(inter)]),
                ("w3", vec![inter, hidden], vec![inter, blocks(hidden)]),
            ] {
                specs.push(Dfly2Spec::new(
                    at(&format!("ffn.experts.{expert}.{weight}.weight")),
                    DType::F4E2M1,
                    shape,
                    Dfly2Group::Experts,
                ));
                specs.push(Dfly2Spec::new(
                    at(&format!("ffn.experts.{expert}.{weight}.scale")),
                    DType::F8E8M0,
                    scale,
                    Dfly2Group::Experts,
                ));
            }
        }
    }
    specs
}

/// What a directory holds against what the drafter needs.
#[derive(Debug, Default, Clone)]
pub struct Dfly2Audit {
    /// Tensors the map names and the directory does not store.
    pub missing: Vec<String>,
    /// Tensors stored at a dtype or shape the map does not read, as (name, stored, expected).
    pub mismatched: Vec<(String, String, String)>,
    /// Tensors stored that the map does not name.
    pub unexpected: Vec<String>,
    /// Bytes a group, at the map's logical shapes.
    pub bytes: BTreeMap<&'static str, u64>,
}

impl Dfly2Audit {
    /// Whether the directory holds exactly the map's tensors.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.missing.is_empty() && self.mismatched.is_empty() && self.unexpected.is_empty()
    }

    /// The total bytes the map reads.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.bytes.values().sum()
    }

    /// The first problem, for a refusal.
    #[must_use]
    pub fn first_problem(&self) -> Option<String> {
        if let Some(name) = self.missing.first() {
            return Some(format!("the drafter stores no {name}"));
        }
        if let Some((name, stored, expected)) = self.mismatched.first() {
            return Some(format!(
                "{name} is {stored}, the arithmetic reads {expected}"
            ));
        }
        self.unexpected
            .first()
            .map(|name| format!("the drafter stores {name}, which nothing reads"))
    }
}

/// Compare a directory's index against the map, and total the bytes a group.
#[must_use]
pub fn audit(config: &Dfly2Config, index: &TensorIndex) -> Dfly2Audit {
    let specs = tensor_specs(config);
    let mut stored: BTreeMap<&str, &crate::scan_report::TensorEntry> = BTreeMap::new();
    for tensor in &index.tensors {
        stored.insert(tensor.name.as_str(), tensor);
    }
    let mut report = Dfly2Audit::default();
    let mut claimed: Vec<&str> = Vec::with_capacity(specs.len());
    for spec in &specs {
        *report.bytes.entry(spec.group.name()).or_default() += spec.bytes();
        let full = format!("{PREFIX}{}", spec.name);
        let Some(entry) = stored.get(full.as_str()) else {
            report.missing.push(full);
            continue;
        };
        claimed.push(
            stored
                .get_key_value(full.as_str())
                .map_or("", |(name, _)| name),
        );
        let logical = match entry.logical_spec() {
            Ok(logical) => logical,
            Err(error) => {
                report
                    .mismatched
                    .push((full, error.to_string(), format!("{:?}", spec.dtype)));
                continue;
            }
        };
        if logical.dtype != spec.dtype || logical.shape != spec.shape {
            report.mismatched.push((
                full,
                format!("{} {:?}", entry.dtype, entry.shape),
                format!("{:?} {:?}", spec.dtype, spec.shape),
            ));
        }
    }
    for name in stored.keys() {
        if !claimed.contains(name) {
            report.unexpected.push((*name).to_owned());
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan_report::TensorEntry;

    const RELEASED: &str = include_str!("../../../models/configs/dfly2_dsv41_flash.hf.json");

    fn released() -> Dfly2Config {
        let mut config = Dfly2Config::from_json(RELEASED).expect("the released drafter parses");
        // The document does not state the drafter's own routed count; the training config does.
        config.routed_experts = Some(128);
        config
    }

    /// The release's own tensor count, which is the map's: 22 outside the layers and 790 a layer
    /// (22 dense, 768 expert codes and scales).
    #[test]
    fn the_map_is_the_releases_tensor_count() {
        let specs = tensor_specs(&released());
        assert_eq!(specs.len(), 2392);
        let per_layer = specs
            .iter()
            .filter(|spec| spec.name.starts_with("layers.0."))
            .count();
        assert_eq!(per_layer, 790);
        assert_eq!(specs.len() - 3 * per_layer, 22);
        assert_eq!(
            specs
                .iter()
                .filter(|spec| spec.name.contains(".experts."))
                .count(),
            3 * 128 * 6
        );
    }

    /// Every name in the map is distinct: a duplicate would silently drop a tensor from the audit.
    #[test]
    fn the_names_are_distinct() {
        let specs = tensor_specs(&released());
        let mut names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(names.len(), before);
    }

    /// The map's byte total is the release's own 8.24 GiB, and the experts are six sevenths of
    /// it - which is what decides whether this drafter fits beside the target at all.
    #[test]
    fn the_bytes_are_the_releases() {
        let specs = tensor_specs(&released());
        let mut bytes: BTreeMap<&str, u64> = BTreeMap::new();
        for spec in &specs {
            *bytes.entry(spec.group.name()).or_default() += spec.bytes();
        }
        let total: u64 = bytes.values().sum();
        let gib = total as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!((gib - 8.24).abs() < 0.01, "{gib} GiB");
        let experts = bytes.get("experts").copied().unwrap_or_default();
        // 6,480 MiB of FP4 codes and 405 MiB of E8M0 scales: six sevenths of the release.
        assert_eq!(experts, 6885 * 1024 * 1024, "{experts}");
        let attention = bytes.get("attention").copied().unwrap_or_default();
        assert!(
            (700..760).contains(&(attention / (1024 * 1024))),
            "{} MiB of attention",
            attention / (1024 * 1024)
        );
    }

    /// An index that holds the map exactly, spelled the way the container spells it, audits
    /// clean.
    #[test]
    fn a_complete_directory_audits_clean() {
        let specs = tensor_specs(&released());
        let index = TensorIndex::new(
            specs
                .iter()
                .map(|spec| {
                    let (shape, dtype) = spec.stored();
                    TensorEntry::new(format!("{PREFIX}{}", spec.name), shape, dtype)
                })
                .collect(),
        );
        let report = audit(&released(), &index);
        assert!(report.is_clean(), "{:?}", report.first_problem());
    }

    /// An FP4 expert read at the container's spelling is the map's logical shape, not its own:
    /// the audit catches a map that forgot the packing.
    #[test]
    fn a_packed_expert_is_half_its_logical_width() {
        let specs = tensor_specs(&released());
        let expert = specs
            .iter()
            .find(|spec| spec.name.ends_with("experts.7.w2.weight"))
            .expect("the map has an expert");
        assert_eq!(expert.shape, vec![5120, 2304]);
        assert_eq!(expert.stored(), (vec![5120, 1152], "I8"));
        assert_eq!(expert.bytes(), 5120 * 2304 / 2);
    }

    #[test]
    fn a_missing_or_mismatched_tensor_is_named() {
        let specs = tensor_specs(&released());
        let mut entries: Vec<TensorEntry> = specs
            .iter()
            .filter(|spec| !spec.name.ends_with("layers.1.attn.wq_a.weight"))
            .map(|spec| {
                let (shape, dtype) = spec.stored();
                TensorEntry::new(format!("{PREFIX}{}", spec.name), shape, dtype)
            })
            .collect();
        entries.push(TensorEntry::new(
            format!("{PREFIX}layers.2.ffn.gate.weight"),
            vec![384, 5120],
            "BF16",
        ));
        let report = audit(&released(), &TensorIndex::new(entries));
        assert!(!report.is_clean());
        assert_eq!(
            report.first_problem().as_deref(),
            Some("the drafter stores no model.layers.1.attn.wq_a.weight")
        );
        assert!(
            report.mismatched.iter().any(|(name, stored, _)| name
                .ends_with("layers.2.ffn.gate.weight")
                && stored.contains("384")),
            "{:?}",
            report.mismatched
        );
    }

    /// The real release, when one is on this machine: `SPARKFLASH_DFLY2_DIR=<snapshot> cargo test
    /// -p sparkflash-ops --lib dfly2 -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs the 8.24 GiB release on disk"]
    fn the_released_directory_audits_clean() {
        let Some(directory) = std::env::var("SPARKFLASH_DFLY2_DIR").ok() else {
            eprintln!("SPARKFLASH_DFLY2_DIR is unset");
            return;
        };
        let index = sparkflash_weights::tensor_index::read_local(std::path::Path::new(&directory))
            .expect("the release's headers read");
        let report = audit(&released(), &TensorIndex::from_reader(&index));
        for (group, bytes) in &report.bytes {
            println!("{group:>18}: {:>7} MiB", bytes / (1024 * 1024));
        }
        println!(
            "{:>18}: {:>7} MiB",
            "total",
            report.total_bytes() / (1024 * 1024)
        );
        for name in report.missing.iter().take(20) {
            println!("missing    {name}");
        }
        for (name, stored, expected) in report.mismatched.iter().take(20) {
            println!("mismatched {name}: is {stored}, reads {expected}");
        }
        for name in report.unexpected.iter().take(20) {
            println!("unexpected {name}");
        }
        assert!(report.is_clean(), "{:?}", report.first_problem());
    }
}
