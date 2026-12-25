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

//! Synthetic checkpoints of families no release names, shared by the derived-layout tests
//! (`src/serve/derived_checkpoints.rs`) and the base's parity gate (`tests/base_parity.rs`), each of
//! which includes this file by path.

#![allow(dead_code)]

use std::collections::BTreeMap;

use serde_json::{Value, json};
use sparkflash_weights::dtype::DType;
use sparkflash_weights::spec::TensorSpec;
use sparkflash_weights::weights::{WeightError, WeightSource};

pub struct Memory(pub BTreeMap<String, (TensorSpec, Vec<u8>)>);

/// `elements` deterministic words salted by `name`.
pub fn mixed(name: &str, elements: usize) -> impl Iterator<Item = u32> {
    let salt = name.bytes().fold(0x811c_9dc5u32, |hash, byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
    });
    (0..elements as u32).map(move |index| {
        (index ^ salt)
            .wrapping_mul(0x9e37_79b9)
            .rotate_left(13)
            .wrapping_mul(0x85eb_ca6b)
    })
}

impl Memory {
    pub fn insert(&mut self, name: &str, dtype: DType, shape: &[usize], bytes: Vec<u8>) {
        let spec = TensorSpec {
            name: name.to_owned(),
            dtype,
            shape: shape.to_vec(),
        };
        self.0.insert(name.to_owned(), (spec, bytes));
    }

    /// A BF16 tensor of deterministic values in `[-scale, scale]` around `centre`.
    pub fn push(&mut self, name: &str, shape: &[usize], centre: f32, scale: f32) {
        let elements: usize = shape.iter().product();
        let bytes = mixed(name, elements)
            .flat_map(|mixed| {
                let unit = (mixed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
                let value = centre + unit * scale;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        self.insert(name, DType::BF16, shape, bytes);
    }

    /// An F32 tensor of deterministic values in `[-scale, scale]` around `centre`.
    pub fn push_f32(&mut self, name: &str, shape: &[usize], centre: f32, scale: f32) {
        let elements: usize = shape.iter().product();
        let bytes = mixed(name, elements)
            .flat_map(|mixed| {
                let unit = (mixed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
                (centre + unit * scale).to_le_bytes()
            })
            .collect();
        self.insert(name, DType::F32, shape, bytes);
    }

    /// A block-scaled E4M3 `[rows, columns]` weight as the FP8 releases store one: codes of
    /// magnitude under two and a `weight_scale_inv` grid a 128 x 128 tile around `scale`, BF16 or
    /// (`wide`) F32 words that hold BF16 values.
    pub fn push_fp8(&mut self, name: &str, [rows, columns]: [usize; 2], scale: f32, wide: bool) {
        // Exponent fields 0..=7 keep every code finite and under 1.875 in magnitude.
        let codes = mixed(name, rows * columns)
            .map(|mixed| ((mixed >> 24) & 0x80 | (mixed >> 8) & 0x3f) as u8)
            .collect();
        self.insert(name, DType::F8E4M3, &[rows, columns], codes);
        let grid = [rows.div_ceil(128), columns.div_ceil(128)];
        let scale_name = name.replace(".weight", ".weight_scale_inv");
        let scales = mixed(&scale_name, grid[0] * grid[1]).map(|mixed| {
            let unit = (mixed >> 8) as f32 / (1u32 << 24) as f32;
            ((scale * (0.5 + unit)).to_bits() >> 16) as u16
        });
        if wide {
            let words = scales.flat_map(|bits| (u32::from(bits) << 16).to_le_bytes());
            self.insert(&scale_name, DType::F32, &grid, words.collect());
        } else {
            let words = scales.flat_map(u16::to_le_bytes);
            self.insert(&scale_name, DType::BF16, &grid, words.collect());
        }
    }
}

impl WeightSource for Memory {
    fn names(&self) -> Vec<String> {
        self.0.keys().cloned().collect()
    }

    fn spec(&self, name: &str) -> Result<TensorSpec, WeightError> {
        self.0
            .get(name)
            .map(|(spec, _)| spec.clone())
            .ok_or_else(|| WeightError::Missing {
                name: name.to_owned(),
            })
    }

    fn read(&self, name: &str) -> Result<Vec<u8>, WeightError> {
        self.0
            .get(name)
            .map(|(_, bytes)| bytes.clone())
            .ok_or_else(|| WeightError::Missing {
                name: name.to_owned(),
            })
    }
}

/// One synthetic checkpoint: its configuration and the shapes its tensors take.
pub struct Fixture {
    pub config: Value,
    pub gated: bool,
    pub tied: bool,
    /// Its projections and experts are block-scaled E4M3 (`weight_block_size` 128 x 128), each
    /// odd layer's scales F32; the embedding, head, norms and routers stay BF16.
    pub fp8: bool,
}

impl Fixture {
    pub fn value(&self, key: &str) -> usize {
        self.config[key].as_u64().expect("an integer key") as usize
    }

    pub fn source(&self) -> Memory {
        let hidden = self.value("hidden_size");
        let vocab = self.value("vocab_size");
        let heads = self.value("num_attention_heads");
        let kv_heads = self.value("num_key_value_heads");
        let head_dim = self.value("head_dim");
        let intermediate = self.value("intermediate_size");
        let weight = (hidden as f32).sqrt().recip();
        let mut source = Memory(BTreeMap::new());
        source.push("model.embed_tokens.weight", &[vocab, hidden], 0.0, 1.0);
        source.push("model.norm.weight", &[hidden], 1.0, 0.2);
        if !self.tied {
            source.push("lm_head.weight", &[vocab, hidden], 0.0, weight);
        }
        let query_rows = heads * head_dim * if self.gated { 2 } else { 1 };
        for layer in 0..self.value("num_hidden_layers") {
            let at = |name: &str| format!("model.layers.{layer}.{name}.weight");
            let form = Form {
                fp8: self.fp8,
                wide: layer % 2 == 1,
            };
            source.push(&at("input_layernorm"), &[hidden], 1.0, 0.2);
            source.push(&at("post_attention_layernorm"), &[hidden], 1.0, 0.2);
            if self.config["layer_types"][layer] == "linear_attention" {
                self.linear(&mut source, layer, form);
            } else {
                let kv = kv_heads * head_dim;
                for (name, shape) in [
                    ("self_attn.q_proj", [query_rows, hidden]),
                    ("self_attn.k_proj", [kv, hidden]),
                    ("self_attn.v_proj", [kv, hidden]),
                    ("self_attn.o_proj", [hidden, heads * head_dim]),
                ] {
                    form.push(&mut source, &at(name), shape);
                }
                if self.gated {
                    source.push(&at("self_attn.q_norm"), &[head_dim], 1.0, 0.2);
                    source.push(&at("self_attn.k_norm"), &[head_dim], 1.0, 0.2);
                }
            }
            let first_dense = self.config["first_k_dense_replace"].as_u64().unwrap_or(0) as usize;
            if self.config.get("num_experts").is_none() || layer < first_dense {
                form.mlp(
                    &mut source,
                    &format!("model.layers.{layer}.mlp"),
                    intermediate,
                    hidden,
                );
                continue;
            }
            let experts = self.value("num_experts");
            let width = self.value("moe_intermediate_size");
            source.push(&at("mlp.gate"), &[experts, hidden], 0.0, weight);
            // A noaux_tc release (DeepSeek's form) stores its correction bias in f32 beside the
            // router, of a spread that reorders close sigmoid scores, and spells its shared
            // expert `shared_experts`.
            let noaux = self.config["topk_method"] == "noaux_tc";
            if noaux {
                let name = format!("model.layers.{layer}.mlp.gate.e_score_correction_bias");
                source.push_f32(&name, &[experts], 0.0, 0.1);
            }
            for expert in 0..experts {
                let prefix = format!("model.layers.{layer}.mlp.experts.{expert}");
                form.mlp(&mut source, &prefix, width, hidden);
            }
            let counted = self.config.get("n_shared_experts").is_some();
            let shared = match self.config["shared_expert_intermediate_size"].as_u64() {
                Some(shared) => Some(shared as usize),
                None => counted.then_some(width),
            };
            if let Some(shared) = shared {
                let spelling = if noaux {
                    "shared_experts"
                } else {
                    "shared_expert"
                };
                let prefix = format!("model.layers.{layer}.mlp.{spelling}");
                form.mlp(&mut source, &prefix, shared, hidden);
                if !counted {
                    source.push(&at("mlp.shared_expert_gate"), &[1, hidden], 0.0, weight);
                }
            }
        }
        source
    }

    /// A Gated DeltaNet layer's tensors: the fused q/k/v, output gate and out projections in the
    /// layer's form, the beta and decay projections BF16, the conv as `[width][1][taps]`, decay
    /// rates that keep a head's state within a few steps' memory, and the gated norm.
    pub fn linear(&self, source: &mut Memory, layer: usize, form: Form) {
        let hidden = self.value("hidden_size");
        let (key_heads, heads) = (
            self.value("linear_num_key_heads"),
            self.value("linear_num_value_heads"),
        );
        let (key_dim, value_dim) = (
            self.value("linear_key_head_dim"),
            self.value("linear_value_head_dim"),
        );
        let taps = self.value("linear_conv_kernel_dim");
        let (key_width, value_width) = (key_heads * key_dim, heads * value_dim);
        let conv_width = 2 * key_width + value_width;
        let at = |name: &str| format!("model.layers.{layer}.linear_attn.{name}");
        for (name, shape) in [
            ("in_proj_qkv.weight", [conv_width, hidden]),
            ("in_proj_z.weight", [value_width, hidden]),
            ("out_proj.weight", [hidden, value_width]),
        ] {
            form.push(source, &at(name), shape);
        }
        let weight = (hidden as f32).sqrt().recip();
        source.push(&at("in_proj_b.weight"), &[heads, hidden], 0.0, weight);
        source.push(&at("in_proj_a.weight"), &[heads, hidden], 0.0, weight);
        source.push(&at("conv1d.weight"), &[conv_width, 1, taps], 0.0, 0.5);
        source.push(&at("A_log"), &[heads], -0.5, 0.5);
        source.push(&at("dt_bias"), &[heads], 0.0, 0.5);
        source.push(&at("norm.weight"), &[value_dim], 1.0, 0.2);
    }
}

/// How a layer stores its projections.
#[derive(Clone, Copy)]
pub struct Form {
    /// Block-scaled E4M3 rather than BF16.
    pub fp8: bool,
    /// F32 scale grids rather than BF16.
    pub wide: bool,
}

impl Form {
    /// A projection whose values stay within about `1 / sqrt(columns)`.
    pub fn push(self, source: &mut Memory, name: &str, [rows, columns]: [usize; 2]) {
        let weight = (columns as f32).sqrt().recip();
        if self.fp8 {
            // The codes' root mean square is about a uniform unit value's, and the tile scales
            // average one in `weight`.
            source.push_fp8(name, [rows, columns], weight, self.wide);
        } else {
            source.push(name, &[rows, columns], 0.0, weight);
        }
    }

    /// One SwiGLU MLP of `width` under `prefix`.
    pub fn mlp(self, source: &mut Memory, prefix: &str, width: usize, hidden: usize) {
        self.push(
            source,
            &format!("{prefix}.gate_proj.weight"),
            [width, hidden],
        );
        self.push(source, &format!("{prefix}.up_proj.weight"), [width, hidden]);
        self.push(
            source,
            &format!("{prefix}.down_proj.weight"),
            [hidden, width],
        );
    }
}

pub fn plain() -> Fixture {
    Fixture {
        config: json!({
            "model_type": "acme_dense",
            "architectures": ["AcmeDenseForCausalLM"],
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "torch_dtype": "bfloat16",
            "tie_word_embeddings": false
        }),
        gated: false,
        tied: false,
        fp8: false,
    }
}

pub fn gated() -> Fixture {
    Fixture {
        config: json!({
            "model_type": "acme_dense_gated",
            "architectures": ["AcmeDenseGatedForCausalLM"],
            "hidden_size": 256,
            "intermediate_size": 520,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.5,
            "hidden_act": "silu",
            "torch_dtype": "bfloat16",
            "attn_output_gate": true,
            "tie_word_embeddings": true
        }),
        gated: true,
        tied: true,
        fp8: false,
    }
}

/// Qwen's routed form on a family no pack names: a softmax over eight experts, two renormalised
/// picks, and a sigmoid-gated shared expert twice an expert's width.
pub fn routed() -> Fixture {
    Fixture {
        config: json!({
            "model_type": "acme_moe",
            "architectures": ["AcmeMoeForCausalLM"],
            "hidden_size": 256,
            "intermediate_size": 512,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 256,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "norm_topk_prob": true,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "torch_dtype": "bfloat16",
            "tie_word_embeddings": false
        }),
        gated: false,
        tied: false,
        fp8: false,
    }
}

/// The independent scores: a dense first layer, then a sigmoid over sixteen experts, four picks
/// kept as scored and scaled, an expert width the staging pads (136), and one ungated shared
/// expert of an expert's width; gated attention and a tied head.
pub fn sigmoid_routed() -> Fixture {
    Fixture {
        config: json!({
            "model_type": "acme_moe_sigmoid",
            "architectures": ["AcmeMoeSigmoidForCausalLM"],
            "hidden_size": 256,
            "intermediate_size": 384,
            "moe_intermediate_size": 136,
            "n_shared_experts": 1,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "first_k_dense_replace": 1,
            "scoring_func": "sigmoid",
            "norm_topk_prob": false,
            "routed_scaling_factor": 2.5,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.5,
            "hidden_act": "silu",
            "torch_dtype": "bfloat16",
            "attn_output_gate": true,
            "tie_word_embeddings": true
        }),
        gated: true,
        tied: true,
        fp8: false,
    }
}

/// GLM's router and SwiGLU on a family no pack names: a dense first layer, then a sigmoid over
/// sixteen experts whose top three are taken on score plus an f32 correction bias (`noaux_tc`,
/// one group of all of them) and renormalised, a routed scale, and one shared expert spelled
/// `shared_experts`; a `swiglu_limit` that clamps a share of every MLP's gate and up values.
pub fn noaux_routed() -> Fixture {
    Fixture {
        config: json!({
            "model_type": "acme_moe_noaux",
            "architectures": ["AcmeMoeNoauxForCausalLM"],
            "hidden_size": 256,
            "intermediate_size": 384,
            "moe_intermediate_size": 128,
            "n_shared_experts": 1,
            "num_experts": 16,
            // Four or five picks put a 300-row prompt's router at a near tie (a 2e-5 to 5e-5 gap
            // between the last pick and the next, under the first layer's tolerance), so that
            // row takes another expert there; three do not.
            "num_experts_per_tok": 3,
            "first_k_dense_replace": 1,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": true,
            "routed_scaling_factor": 1.8,
            "swiglu_limit": 0.75,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "torch_dtype": "bfloat16",
            "tie_word_embeddings": false
        }),
        gated: false,
        tied: false,
        fp8: false,
    }
}

/// [noaux_routed]'s checkpoint with every projection and expert block-scaled FP8: the clamped
/// FP8 expert pass and the clamped SwiGLU after FP8 projections.
pub fn noaux_fp8_routed() -> Fixture {
    let mut fixture = noaux_routed();
    fixture.config["model_type"] = json!("acme_moe_noaux_fp8");
    fixture.config["architectures"] = json!(["AcmeMoeNoauxFp8ForCausalLM"]);
    fixture.config["quantization_config"] = json!({
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128]
    });
    fixture.fp8 = true;
    fixture
}

/// A sqrt-softplus score over twelve experts, three renormalised picks, and no shared expert.
pub fn softplus_routed() -> Fixture {
    Fixture {
        config: json!({
            "model_type": "acme_moe_softplus",
            "architectures": ["AcmeMoeSoftplusForCausalLM"],
            "hidden_size": 256,
            "intermediate_size": 512,
            "moe_intermediate_size": 64,
            "num_experts": 12,
            "num_experts_per_tok": 3,
            "scoring_func": "sqrtsoftplus",
            "norm_topk_prob": true,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "torch_dtype": "bfloat16",
            "tie_word_embeddings": false
        }),
        gated: false,
        tied: false,
        fp8: false,
    }
}

/// The Qwen3 FP8 releases' form on a dense family: every projection E4M3 under a BF16 (odd
/// layers: F32) inverse scale a 128 x 128 tile, gated normed attention whose 64-row key and value
/// projections fill half a tile, and an MLP of three tiles.
pub fn fp8_dense() -> Fixture {
    Fixture {
        config: json!({
            "model_type": "acme_dense_fp8",
            "architectures": ["AcmeDenseFp8ForCausalLM"],
            "hidden_size": 256,
            "intermediate_size": 384,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "hidden_act": "silu",
            "torch_dtype": "bfloat16",
            "attn_output_gate": true,
            "tie_word_embeddings": false,
            "quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [128, 128]
            }
        }),
        gated: true,
        tied: false,
        fp8: true,
    }
}

/// [routed]'s checkpoint with block-scaled FP8 experts, shared expert and attention; the router
/// and the shared expert's gate stay BF16, as the releases keep them.
pub fn fp8_routed() -> Fixture {
    let mut fixture = routed();
    fixture.config["model_type"] = json!("acme_moe_fp8");
    fixture.config["architectures"] = json!(["AcmeMoeFp8ForCausalLM"]);
    fixture.config["quantization_config"] = json!({
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128]
    });
    fixture.fp8 = true;
    fixture
}

/// A hybrid family no pack names: Gated DeltaNet layers (two key heads, four value heads of 128,
/// a SiLU gate, four taps) between gated normed attention layers, the first two chunks apart.
pub fn hybrid() -> Fixture {
    Fixture {
        config: json!({
            "model_type": "acme_hybrid",
            "architectures": ["AcmeHybridForCausalLM"],
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "layer_types": [
                "linear_attention", "full_attention", "linear_attention", "full_attention"
            ],
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.5,
            "hidden_act": "silu",
            "torch_dtype": "bfloat16",
            "attn_output_gate": true,
            "tie_word_embeddings": false
        }),
        gated: true,
        tied: false,
        fp8: false,
    }
}

/// [hybrid]'s family at the other end of the scan's pairs: 64-wide heads (four key heads, eight
/// value heads), a sigmoid gate, three taps, three of eight routed experts with a gated shared
/// expert, and block-scaled FP8 projections.
pub fn hybrid_fp8_routed() -> Fixture {
    let mut fixture = hybrid();
    let config = &mut fixture.config;
    config["model_type"] = json!("acme_hybrid_moe_fp8");
    config["architectures"] = json!(["AcmeHybridMoeFp8ForCausalLM"]);
    for (key, value) in [
        ("linear_num_key_heads", 4),
        ("linear_num_value_heads", 8),
        ("linear_key_head_dim", 64),
        ("linear_value_head_dim", 64),
        ("linear_conv_kernel_dim", 3),
        ("moe_intermediate_size", 128),
        ("shared_expert_intermediate_size", 256),
        ("num_experts", 8),
        // Two picks put a prompt row's last-layer router at a near tie (the whole row takes
        // another expert there, every layer before it within the tolerance); three do not.
        ("num_experts_per_tok", 3),
    ] {
        config[key] = json!(value);
    }
    config["output_gate_type"] = json!("sigmoid");
    config["norm_topk_prob"] = json!(true);
    config["quantization_config"] = json!({
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128]
    });
    fixture.fp8 = true;
    fixture
}

/// Every fixture the derivation reads.
pub fn derived_fixtures() -> Vec<Fixture> {
    vec![
        plain(),
        gated(),
        routed(),
        sigmoid_routed(),
        noaux_routed(),
        noaux_fp8_routed(),
        softplus_routed(),
        fp8_dense(),
        fp8_routed(),
        hybrid(),
        hybrid_fp8_routed(),
    ]
}

/// `fixture` written as a checkpoint under `directory`: its config and one shard.
pub fn write_fixture(fixture: &Fixture, directory: &std::path::Path) -> String {
    let text = serde_json::to_string_pretty(&fixture.config).expect("the config renders");
    std::fs::create_dir_all(directory).expect("the fixture directory");
    std::fs::write(directory.join("config.json"), &text).expect("the config writes");
    let tensors: Vec<(TensorSpec, Vec<u8>)> = fixture.source().0.into_values().collect();
    sparkflash_weights::safetensors::write_checkpoint(directory, &tensors, 1)
        .expect("the checkpoint writes");
    text
}
