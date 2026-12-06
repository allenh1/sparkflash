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

//! The second shape opens from its own description at four ranks.
//!
//! The fixture is a DeepSeek-shaped configuration whose width, heads, experts, top-k, layer
//! count, compression ratios, Engram layers and drafter taps all differ from the released model.
//! This test opens every rank's plan through the forward's own install path, checks that each
//! bound tensor has the writer's stored shape and format with the rank slice's byte count, and
//! pins the device arm's refusal.

use std::collections::BTreeSet;
use std::path::PathBuf;

use sparkflash_model_deepseek_v41::config::ModelConfig;
use sparkflash_model_deepseek_v41::dtype::DType;
use sparkflash_model_deepseek_v41::tensor::TensorPlan;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/second-shape")
}

#[test]
fn every_tensor_the_second_shape_binds_matches_the_writers_stored_form() {
    let dir = fixture();
    let text = std::fs::read_to_string(dir.join("config.json")).expect("the fixture config");
    let config = ModelConfig::from_json(&text).expect("the fixture parses");
    let written = TensorPlan::language_model(&config);
    for rank in 0..4 {
        let plan = sparkflash_deepseek_forward::plan::plan_from_path(&dir, 4, rank)
            .unwrap_or_else(|error| panic!("rank {rank}: {error}"));
        let mut seen = BTreeSet::new();
        for tensor in plan.tensors() {
            assert!(
                seen.insert(tensor.name.clone()),
                "rank {rank} claims {} twice",
                tensor.name
            );
            let spec = written.get(&tensor.name).unwrap_or_else(|| {
                panic!(
                    "rank {rank} binds {} which the writer does not name",
                    tensor.name
                )
            });
            // The checkpoint stores an FP4 expert two codes per byte: the plan carries the I8
            // stored shape with its last axis halved, and the writer the logical E2M1 shape.
            let (format, shape) = match spec.dtype {
                DType::F4E2M1 => {
                    let mut stored = spec.shape.clone();
                    *stored.last_mut().expect("a stored axis") /= 2;
                    ("I8".to_owned(), stored)
                }
                dtype => (dtype.name().to_owned(), spec.shape.clone()),
            };
            assert_eq!(tensor.format, format, "rank {rank}: {}", tensor.name);
            assert_eq!(tensor.shape, shape, "rank {rank}: {}", tensor.name);
            assert_eq!(
                tensor.rank_shape.len(),
                tensor.shape.len(),
                "rank {rank}: {} has a rank slice of another rank",
                tensor.name
            );
            for (local, stored) in tensor.rank_shape.iter().zip(tensor.shape.iter()) {
                assert!(
                    local <= stored,
                    "rank {rank}: {}'s rank slice is wider than its stored shape",
                    tensor.name
                );
            }
            // An FP4 tensor's stored slice is half its logical elements; the plan's byte count
            // is the writer's dtype applied to the logical slice.
            let stored: usize = tensor.rank_shape.iter().product();
            let logical = if spec.dtype == DType::F4E2M1 {
                stored * 2
            } else {
                stored
            };
            assert_eq!(
                tensor.shard_bytes,
                spec.dtype.storage_bytes(logical),
                "rank {rank}: {}'s byte count is not its rank slice",
                tensor.name
            );
        }
        // The fixture is language-only, so the plan claims exactly the writer's tensor set: a
        // missing claim is a weight the run never reads, and an extra one is a name the writer
        // would have to invent on disk.
        assert_eq!(
            plan.tensors().len(),
            written.len(),
            "rank {rank}: the plan claims {} tensors, the writer names {}",
            plan.tensors().len(),
            written.len()
        );
        for spec in written.specs() {
            assert!(
                seen.contains(&spec.name),
                "rank {rank} leaves {} unclaimed",
                spec.name
            );
        }
    }
}

#[test]
fn one_ranks_shapes_come_from_the_plans_world() {
    let dir = fixture();
    let text = std::fs::read_to_string(dir.join("config.json")).expect("the fixture config");
    let config = ModelConfig::from_json(&text).expect("the fixture parses");
    // One process opens one plan; the test opens them in sequence, so each world's split is read
    // through the same accessors the forward uses.
    for world in [1usize, 2, 4] {
        let plan = sparkflash_deepseek_forward::plan::plan_from_path(&dir, world, 0)
            .unwrap_or_else(|error| panic!("world {world}: {error}"));
        sparkflash_deepseek_forward::plan::install(plan).expect("the plan installs");
        // The forward's shared-expert gather asks the installed plan for this format; every MoE
        // layer carries one shared expert, and the plan states the format of its own tensors.
        let shared = sparkflash_deepseek_forward::plan::shared_expert_format(0)
            .unwrap_or_else(|error| panic!("world {world}: {error}"));
        assert_eq!(
            shared.block(),
            32,
            "world {world}: shared-expert scale block"
        );
        assert_eq!(sparkflash_deepseek_forward::plan::world(), world);
        assert_eq!(
            sparkflash_deepseek_forward::plan::vocab_per_rank(),
            config.vocab_size / world,
            "vocabulary at world {world}"
        );
        assert_eq!(
            sparkflash_deepseek_forward::plan::heads_per_rank(),
            config.n_heads / world,
            "heads at world {world}"
        );
        assert_eq!(
            sparkflash_deepseek_forward::plan::moe_inter_dim()
                / sparkflash_deepseek_forward::plan::world(),
            config.moe_inter_dim / world,
            "expert width at world {world}"
        );
    }
}

#[test]
fn the_second_shape_values_reach_the_forward() {
    let dir = fixture();
    let text = std::fs::read_to_string(dir.join("config.json")).expect("the fixture config");
    let config = ModelConfig::from_json(&text).expect("the fixture parses");
    let plan = sparkflash_deepseek_forward::plan::plan_from_path(&dir, 4, 0).expect("the plan");
    let values = sparkflash_deepseek_forward::plan::values_from_plan(&plan).expect("the values");
    assert_eq!(values.dim, config.dim);
    assert_eq!(values.n_heads, config.n_heads);
    assert_eq!(values.n_layers, config.n_layers);
    assert_eq!(values.n_routed_experts, config.n_routed_experts);
    assert_eq!(values.n_activated_experts, config.n_activated_experts);
    // The plan gives the MTP stages no compressed cache of their own; the backbone pattern is
    // the checkpoint's.
    assert_eq!(
        values.compress_ratios[..config.n_layers],
        config.compress_ratios[..config.n_layers]
    );
    assert_eq!(values.engram_layer_ids, config.engram_layer_ids);
    assert_eq!(
        values.dspark_target_layer_ids,
        config.dspark_target_layer_ids
    );
    assert_ne!(values.dim, 5120, "the fixture is a second shape");
}

#[test]
fn the_draft_blocks_last_stage_is_the_plans() {
    // The released model has three DSpark stages and its Markov head is claimed on stage two; the
    // synthetic second shape has two. The window that found this read stage two's markov head out
    // of a two-stage plan and panicked at open. The stage is the plan's last, and the tensors the
    // draft block reads at the last stage are claimed there.
    let dir = fixture();
    for world in [1usize, 2, 4] {
        let plan = sparkflash_deepseek_forward::plan::plan_from_path(&dir, world, 0)
            .unwrap_or_else(|error| panic!("world {world}: {error}"));
        sparkflash_deepseek_forward::plan::install(plan).expect("the plan installs");
        let stages = sparkflash_deepseek_forward::plan::n_mtp_layers();
        assert!(
            stages >= 1,
            "world {world}: the plan states {stages} stages"
        );
        let last = sparkflash_deepseek_forward::plan::mtp_last_stage()
            .unwrap_or_else(|error| panic!("world {world}: {error}"));
        assert_eq!(last, stages - 1, "world {world}: the last stage");
        for tail in [
            "norm.weight",
            "markov_head.head.weight",
            "markov_head.embed.weight",
            "confidence_head.proj.weight",
        ] {
            assert!(
                sparkflash_deepseek_forward::plan::mtp_claim_result(last, tail).is_ok(),
                "world {world}: the last stage claims no {tail}"
            );
        }
        for tail in ["main_proj.weight", "main_proj.scale", "main_norm.weight"] {
            assert!(
                sparkflash_deepseek_forward::plan::mtp_claim_result(0, tail).is_ok(),
                "world {world}: the first stage claims no {tail}"
            );
        }
        assert!(
            sparkflash_deepseek_forward::plan::mtp_claim_result(2, "markov_head.head.weight")
                .is_err(),
            "world {world}: a {stages}-stage plan answered for the released stage two"
        );
    }
}
