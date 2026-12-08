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

//! Laguna's description on the base (doc 12, L1 and L2).
//!
//! The reader takes Laguna's spellings into the generic stack (the model crate's tests hold
//! that). The host opens both grouped-query geometries, the full layers' YaRN-scaled rotary and
//! the sliding layers' window, each with its own-projection softplus gate, and the BF16 MoE
//! steps; the device refuses each by name until its kernels run them (doc 12 L3). The document is
//! a tiny Laguna in the release's own spellings: one full layer with YaRN, three sliding layers,
//! layer 0 dense.

use serde_json::Value;
use sparkflash_engine::described;

const LAGUNA: &str = r#"{
    "architectures": ["LagunaForCausalLM"],
    "model_type": "laguna",
    "torch_dtype": "bfloat16",
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_attention_heads_per_layer": [4, 6, 6, 6],
    "num_key_value_heads": 2,
    "head_dim": 8,
    "max_position_embeddings": 1024,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": false,
    "attention_bias": false,
    "attention_dropout": 0.0,
    "use_cache": true,
    "router_aux_loss_coef": 0.0,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 8,
    "shared_expert_intermediate_size": 8,
    "norm_topk_prob": true,
    "moe_routed_scaling_factor": 2.5,
    "moe_router_logit_softcapping": 0.0,
    "moe_apply_router_weight_on_input": false,
    "mlp_only_layers": [0],
    "decoder_sparse_step": 1,
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
    "gating": "per-head",
    "gating_types": ["per_head", "per_head", "per_head", "per_head"],
    "sliding_window": 16,
    "layer_types": [
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention"
    ],
    "rope_parameters": {
        "full_attention": {
            "rope_type": "yarn",
            "rope_theta": 500000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 256,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "attention_factor": 1.25,
            "partial_rotary_factor": 0.5
        },
        "sliding_attention": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0
        }
    }
}"#;

fn config() -> sparkflash_engine::config::ModelConfig {
    described::host_config(LAGUNA).unwrap_or_else(|error| panic!("the host opens Laguna: {error}"))
}

#[test]
fn the_host_opens_each_grouped_query_geometry() {
    use sparkflash_engine::config::{Mixer, OwnGate};
    let config = config();
    assert_eq!(config.gqa_layers, vec![0]);
    assert_eq!(config.gqa_windowed_layers, vec![1, 2, 3]);
    let Ok(Mixer::Gqa(full)) = config.mixer(0) else {
        panic!("layer 0 is a full grouped-query layer");
    };
    assert_eq!((full.heads, full.kv_heads, full.head_dim), (4, 2, 8));
    assert_eq!((full.rotary, full.theta, full.window), (4, 500_000.0, None));
    let yarn = full.yarn.expect("the full layers' rotary is YaRN-scaled");
    assert_eq!((yarn.factor, yarn.original), (4.0, 256));
    assert_eq!(
        (yarn.beta_fast, yarn.beta_slow, yarn.attention_factor),
        (32.0, 1.0, 1.25)
    );
    assert_eq!(full.own_gate, Some(OwnGate::Heads));
    assert!(
        !full.gated,
        "the own-projection gate is not the query-carried one"
    );
    for layer in 1..4 {
        let Ok(Mixer::Gqa(slide)) = config.mixer(layer) else {
            panic!("layer {layer} is a windowed grouped-query layer");
        };
        assert_eq!((slide.heads, slide.kv_heads, slide.head_dim), (6, 2, 8));
        assert_eq!(
            (slide.rotary, slide.theta, slide.window),
            (8, 10_000.0, Some(16))
        );
        assert_eq!((slide.yarn, slide.own_gate), (None, Some(OwnGate::Heads)));
    }
    let wiring = config.stated();
    assert!(wiring.bf16_stream && wiring.bf16_router_logits);
    assert!(wiring.bf16_combine && wiring.scale_routed_sum);
}

#[test]
fn a_stage_past_the_backbone_takes_the_full_layers_geometry() {
    // An MTP stage (Qwen4's layer 40, Qwen3.8's 48) is a full grouped-query block: the per-layer
    // lookup L3 brought in must give it the stack's geometry, never the sliding one or none.
    let config = config();
    let past = config.n_layers;
    assert!(config.is_mtp(past));
    assert_eq!(config.grouped_geometry(past), config.gqa);
    assert!(config.gqa.is_some());
    assert_eq!(config.grouped_geometry(1), config.gqa_windowed);
}

#[test]
fn the_device_runs_what_the_host_runs() {
    // The device's stated walk reads the host's typed runs (doc 12 L3): Laguna's gate, geometry
    // and MoE steps run on both.
    let document: Value = serde_json::from_str(LAGUNA).expect("the document is JSON");
    let (architecture, _) = sparkflash_model::Architecture::from_value_with_coverage(&document)
        .expect("the layout reads Laguna");
    described::refuse_unrun_wiring(
        &architecture.model_facts(),
        "the device",
        &described::host_typed_runs(),
    )
    .expect("the device runs every Laguna fact");
}

/// The tiny fixture: two full layers with YaRN and two sliding ones over a 16-position window,
/// layer 0 dense, the per-head softplus gate, eight experts choosing two.
const TINY: &str = include_str!("fixtures/laguna-tiny/config.json");

/// The producer's top eight log-probabilities a position: transformers' own
/// `LagunaForCausalLM` (its default SDPA attention, BF16, on a CPU) over the writer's checkpoint
/// at seed 7 in one shard, the fixture's 24 ids, past the window. Eager attention, which rounds
/// the scores to BF16, moves no position's gap past the band below either.
const PRODUCER: &str = include_str!("fixtures/laguna-tiny/producer-top8.json");

/// The served parity gate's near-tie band (D206): a position whose producer's second choice is this close to its first
/// may take either.
const NEAR_TIE: f32 = 0.05;

/// The widest gap between the host's and the producer's log-probability of any of the
/// producer's top eight. The host sits at 0.05 nats (a few BF16 steps of the head's logits,
/// the two sides' accumulation orders); the random head's wide rows decide every argmax, so
/// the gap is what sees the geometry: dropping the window moves it to 0.41, the YaRN scaling
/// to 0.33 and the softplus gate to 1.65.
const LOGPROB_BAND: f32 = 0.1;

struct Scratch(std::path::PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tiny_engine() -> (Scratch, sparkflash_engine::forward::InferenceEngine) {
    let directory = std::env::temp_dir().join(format!("laguna-tiny-{}", std::process::id()));
    let scratch = Scratch(directory.clone());
    std::fs::create_dir_all(&directory).expect("a scratch directory");
    std::fs::write(directory.join("config.json"), TINY).expect("the config writes");
    let architecture =
        sparkflash_model::Architecture::from_checkpoint_dir(&directory).expect("Laguna parses");
    sparkflash_engine::checkpoint::write_described_checkpoint(&directory, &architecture, 7, 1)
        .expect("the checkpoint writes");
    let config = described::host_config_dir(&directory).expect("the host opens the tiny");
    let source = sparkflash_model::layout::open_checkpoint(
        &directory,
        &directory.join("model.safetensors.index.json"),
    )
    .expect("the checkpoint opens");
    let engine = sparkflash_engine::forward::InferenceEngine::new(
        config,
        Box::new(source),
        sparkflash_weights::linalg::REFERENCE_TENSOR_LIMIT,
    )
    .expect("the engine opens");
    (scratch, engine)
}

fn log_softmax(row: &[f32]) -> Vec<f32> {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|value| f64::from(value - max).exp()).sum();
    let log_sum = sum.ln() as f32;
    row.iter().map(|value| value - max - log_sum).collect()
}

fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    rows.iter()
        .map(|row| row.iter().map(|value| value.to_bits()).collect())
        .collect()
}

#[test]
fn the_host_matches_the_producer_on_a_tiny_laguna() {
    let producer: Value = serde_json::from_str(PRODUCER).expect("the fixture is JSON");
    let tokens: Vec<u32> = producer["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|id| id.as_u64().expect("an id") as u32)
        .collect();
    let top: Vec<Vec<(usize, f32)>> = producer["top"]
        .as_array()
        .expect("top")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("a row")
                .iter()
                .map(|pair| {
                    (
                        pair[0].as_u64().expect("an id") as usize,
                        pair[1].as_f64().expect("a log-probability") as f32,
                    )
                })
                .collect()
        })
        .collect();
    let (_scratch, engine) = tiny_engine();
    let config = engine.config().clone();
    let positions: Vec<usize> = (0..tokens.len()).collect();
    let mut state = sparkflash_engine::forward::SequenceState::new(&config);
    let whole = engine
        .prefill_with_position_logits(&mut state, &tokens, &positions)
        .expect("the whole prompt runs")
        .rows;
    let mut worst = 0.0f32;
    for (position, (row, top)) in whole.iter().zip(&top).enumerate() {
        let host = log_softmax(row);
        let chosen = (0..host.len())
            .max_by(|a, b| host[*a].total_cmp(&host[*b]))
            .expect("a row");
        let (first, first_lp) = top[0];
        if chosen != first {
            let tied = top
                .iter()
                .any(|(id, lp)| *id == chosen && first_lp - lp <= NEAR_TIE);
            assert!(
                tied,
                "position {position}: the host chose {chosen}, the producer {first} ({top:?})"
            );
        }
        let mut here = 0.0f32;
        for (id, lp) in top {
            here = here.max((host[*id] - lp).abs());
        }
        worst = worst.max(here);
    }
    assert!(
        worst <= LOGPROB_BAND,
        "the host's log-probabilities part from the producer's by {worst} nats"
    );

    // Token by token and in chunks that cut inside the first window and past it.
    let mut by_token = sparkflash_engine::forward::SequenceState::new(&config);
    let rows: Vec<Vec<f32>> = tokens
        .iter()
        .map(|token| {
            engine
                .prefill(&mut by_token, &[*token])
                .expect("a token runs")
                .logits
        })
        .collect();
    assert_eq!(bits(&rows), bits(&whole), "token by token");
    let mut chunked = sparkflash_engine::forward::SequenceState::new(&config);
    let mut rows = Vec::new();
    for (start, end) in [(0, 5), (5, 19), (19, tokens.len())] {
        rows.extend(
            engine
                .prefill_with_position_logits(
                    &mut chunked,
                    &tokens[start..end],
                    &positions[..end - start],
                )
                .expect("a chunk runs")
                .rows,
        );
    }
    assert_eq!(bits(&rows), bits(&whole), "in chunks");
}
