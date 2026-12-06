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

#[test]
fn the_device_arm_refuses_the_second_shape() {
    let dir = fixture();
    let plan = sparkflash_deepseek_forward::plan::plan_from_path(&dir, 4, 0).expect("the plan");
    let reason = sparkflash_deepseek_forward::plan::device_arm_refusal(&plan)
        .expect("the device arm's stored combine is compiled for the released shape");
    assert_eq!(
        reason,
        "the device arm's stored combine still compiles the released (5120, 576, 384, 6) A8 row layout; the plan's routed shape is (hidden 4096, intermediate 128, experts 64, top-k 4). Run this checkpoint on the host arm (scripts/second-shape.py without --device)"
    );
    let released = sparkflash_ops::EnginePlan::from_json(
        include_str!("../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json"),
        sparkflash_model::Target::Sm121,
        4,
        0,
    )
    .expect("the released plan");
    assert!(
        sparkflash_deepseek_forward::plan::device_arm_refusal(&released).is_none(),
        "the released routed shape is the device arm's"
    );
}

/// Serialises the tests that install a plan: the forward's description is one process-wide
/// slot, so two installers racing would have one assert the other's world and handles.
static INSTALL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn the_second_shape_installs_and_resolves_every_handle() {
    let _install = INSTALL.lock().unwrap_or_else(|error| error.into_inner());
    let dir = fixture();
    for rank in 0..4 {
        let plan = sparkflash_deepseek_forward::plan::plan_from_path(&dir, 4, rank)
            .unwrap_or_else(|error| panic!("rank {rank}: {error}"));
        let description = sparkflash_deepseek_forward::plan::install(plan)
            .unwrap_or_else(|error| panic!("rank {rank} did not open: {error}"));
        let symbols: BTreeSet<&str> = description
            .plan()
            .symbols()
            .iter()
            .flat_map(|part| part.symbols.iter().copied())
            .collect();
        let handles = sparkflash_deepseek_forward::plan::handles();
        for handle in handles.all() {
            assert!(!handle.is_empty(), "rank {rank}: an empty handle");
        }
        // The handles this forward launches are the plan's catalogue symbols at this shape, not
        // the released spelling kept beside them.
        for handle in [
            handles.moe_router,
            handles.routed_gate_up,
            handles.weighted_swiglu,
            handles.stored_combine,
            handles.swiglu,
            handles.lm_head,
            handles.rmsnorm,
            handles.wo_a_native,
            handles.flash_mla_seq,
            handles.engram_embed,
            handles.engram_gate_write,
            handles.engram_wkv,
            handles.ref_select,
            handles.mtp_router,
            handles.mtp_gate_up,
            handles.mtp_down_combine,
            handles.mtp_combine,
            handles.mtp_plan,
            handles.router_opt,
            handles.gemv,
            handles.compressed_append,
        ] {
            assert!(
                symbols.contains(handle),
                "rank {rank}: {handle} is not a plan symbol"
            );
        }
    }
}

#[test]
fn a_drafter_shape_the_catalogue_does_not_carry_is_refused_at_open() {
    let _install = INSTALL.lock().unwrap_or_else(|error| error.into_inner());
    // The released drafter compiles three taps and a 256-wide Markov head. A checkpoint that
    // names another rank still plans (the value is a fact), but the open must refuse it: the
    // tap and Markov bodies size their writes from the compiled constant, so a plan-sized
    // buffer at another rank is not a body any cubin carries.
    let text = std::fs::read_to_string(fixture().join("config.json")).expect("the fixture config");
    let mut value: serde_json::Value = serde_json::from_str(&text).expect("the fixture parses");
    value["text_config"]["dspark_markov_rank"] = 128.into();
    let dir = tempfile::tempdir().expect("a temporary checkpoint directory");
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec(&value).expect("the doctored config serialises"),
    )
    .expect("the doctored config is written");
    let plan = sparkflash_deepseek_forward::plan::plan_from_path(dir.path(), 4, 0)
        .expect("the doctored plan is still a plan");
    let error = match sparkflash_deepseek_forward::plan::install(plan) {
        Ok(_) => panic!("a Markov rank no drafter body carries must not open"),
        Err(error) => error,
    };
    assert!(
        error.contains("drafter shape") && error.contains("128"),
        "the refusal names the drafter shape and the plan's rank: {error}"
    );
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
    let _install = INSTALL.lock().unwrap_or_else(|error| error.into_inner());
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

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/second-shape")
}

/// The symbols the released catalogue resolves, in `KernelHandles::all` order.
const RELEASED_HANDLES: [&str; 32] = [
    "moe_router_sm121",
    "routed_gate_up_sm121",
    "swiglu_mxfp8_quant_weighted_sm121",
    "b12x_mxfp4_moe_stored_sm121",
    "swiglu_mxfp8_quant_sm121",
    "cert_lm_head_sm121",
    "rmsnorm_sm121",
    "b12x_bf16a_mxfp8w_wo_a_sm121",
    "flash_mla_csa2_seq_sm121",
    "engram_embed_sm121",
    "engram_gate_write_sm121",
    "engram_wkv_sm121",
    "ref_select_sm121",
    "opt_router_e128k3_sm121",
    "opt_moe_gate_up_k3_sm121",
    "opt_moe_down_combine_k3_sm121",
    "opt_moe_gate_up_dedup_k3_sm121",
    "opt_moe_down_dedup_sm121",
    "opt_moe_combine_k3_sm121",
    "opt_moe_plan_sm121",
    "opt_router_sm121",
    "b12x_mxfp8_gemv_m1_sm121",
    "compressed_append_sm121",
    "b12x_mxfp8_dense_sm121",
    "b12x_mxfp8_wo_a_sm121",
    "flash_mla_csa2_sm121",
    "b12x_mxfp4_moe_sm121",
    "lm_head_reduce_sm121",
    "pool_group_sm121",
    "engram_stream_convert_sm121",
    "engram_write_sm121",
    "moe_routed_device_sm121",
];

#[test]
fn the_released_handles_are_the_catalogues_exact_symbols() {
    let _install = INSTALL.lock().unwrap_or_else(|error| error.into_inner());
    let released = sparkflash_ops::EnginePlan::from_json(
        include_str!("../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json"),
        sparkflash_model::Target::Sm121,
        4,
        0,
    )
    .expect("the released plan");
    sparkflash_deepseek_forward::plan::install(released).expect("the released plan installs");
    assert_eq!(
        sparkflash_deepseek_forward::plan::handles().all(),
        RELEASED_HANDLES,
        "a catalogue position resolved to a symbol the released plan does not name"
    );
}
