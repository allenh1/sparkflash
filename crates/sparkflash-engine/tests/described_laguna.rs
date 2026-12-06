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

//! Laguna's description on the base before the base runs it (doc 12, L1).
//!
//! The reader takes Laguna's spellings into the generic stack (the model crate's tests hold
//! that). The base does not run the sliding grouped-query layers or YaRN's attention factor on a
//! grouped-query rotary yet (doc 12, G3 and G4), so the value table refuses each by name rather
//! than serving the stack's one unscaled, unwindowed geometry. The document is a tiny Laguna in
//! the release's own spellings: one full layer with YaRN, three sliding layers, layer 0 dense.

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

fn refusal(edit: impl FnOnce(&mut Value)) -> String {
    let mut document: Value = serde_json::from_str(LAGUNA).expect("the document is JSON");
    edit(&mut document);
    described::from_config(&document.to_string())
        .map(|_| String::from("opened"))
        .unwrap_or_else(|error| error)
}

#[test]
fn the_sliding_grouped_query_layers_are_refused_by_name() {
    let error = refusal(|_| {});
    assert!(error.contains("gqa_windowed_layers"), "{error}");
}

#[test]
fn a_yarn_scaled_grouped_query_rotary_is_refused_by_name() {
    // Every layer full: no window is left, so the scaled rotary is what the base refuses.
    let error = refusal(|document| {
        document["layer_types"] = serde_json::json!([
            "full_attention",
            "full_attention",
            "full_attention",
            "full_attention"
        ]);
        document["num_attention_heads_per_layer"] = serde_json::json!([4, 4, 4, 4]);
    });
    assert!(error.contains("gqa_rope_scaled"), "{error}");
}

#[test]
fn the_host_refuses_the_wiring_it_does_not_run_by_name() {
    // The host's open refuses wiring before geometry: the BF16 router logits and the per-head
    // softplus output gate are Laguna's, and the host builds them in L2.
    let error = described::host_config(LAGUNA)
        .map(|_| String::from("opened"))
        .unwrap_or_else(|error| error);
    assert!(error.contains("router_logits = bfloat16"), "{error}");
    assert!(error.contains("gate_activation = softplus"), "{error}");
}
