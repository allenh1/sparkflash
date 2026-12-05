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

//! The released configs must plan and resolve without a device.

use sparkflash_kernels::images::Image;
use sparkflash_model::{Architecture, Part, Target};
use sparkflash_ops::OpPlan;
use sparkflash_ops::engine_plan::{EnginePlan, PartRequirement, PrecisionPolicy};
use sparkflash_ops::gemm::GroupedMoeGemmPlan;
use sparkflash_ops::plan::{
    GroupedFp8Body, KernelId, KernelPhase, PartGeometry, Precision, StreamId,
};
use sparkflash_ops::resolver::{Availability, KernelResolver, PlanContext, ResolvedKernel};
use sparkflash_ops::tensor_plan::{ArchitectureTensorPlan, Role};

const DEEPSEEK: &str =
    include_str!("../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json");
const GLM: &str = include_str!("../../../models/configs/glm53_flash.hf.json");
const QWEN_NVFP4: &str = include_str!("../../../models/configs/qwen38_flash_next_nvfp4.hf.json");
const QWEN_FP8: &str = include_str!("../../../models/configs/qwen38_flash_next_fp8.hf.json");
const QWEN36_FP8: &str =
    include_str!("../../sparkflash-model/config/qwen36_flash_35b_a3b_fp8.hf.json");

/// The GLM release with its quantization block removed: the same architecture at BF16.
fn glm_bf16() -> String {
    let mut value: serde_json::Value = serde_json::from_str(GLM).expect("GLM json");
    value
        .as_object_mut()
        .expect("GLM object")
        .remove("quantization_config");
    value.to_string()
}

/// The Qwen NVFP4 release with its quantization block removed: the same architecture at BF16.
fn qwen_bf16() -> String {
    let mut value: serde_json::Value = serde_json::from_str(QWEN_NVFP4).expect("Qwen json");
    value
        .as_object_mut()
        .expect("Qwen object")
        .remove("quantization_config");
    value.to_string()
}

/// One released document, the worlds its arm's kernels serve, and the producer correction its
/// architecture bridge applies before the plan reads the typed formats.
struct Released {
    name: &'static str,
    text: String,
    /// Worlds whose kernels this document resolves. Empty means the document is an explicit
    /// boot-check refusal: GLM BF16 has no BF16 routed-expert body in either pass.
    worlds: &'static [usize],
    /// The arm's architecture correction. A no-op for every document but the Qwen FP8 ones:
    /// Qwen3.8's global `fp8` flag quantises only the routed experts, and the Qwen arm computes
    /// Qwen3.6's E4M3 tiles weight-only.
    correct: fn(&mut Architecture),
}

fn unchanged(_: &mut Architecture) {}

fn released() -> Vec<Released> {
    vec![
        Released {
            name: "DeepSeek",
            text: DEEPSEEK.to_owned(),
            worlds: &[4],
            correct: unchanged,
        },
        Released {
            name: "GLM FP8",
            text: GLM.to_owned(),
            worlds: &[1, 2, 4],
            correct: unchanged,
        },
        Released {
            name: "GLM BF16",
            text: glm_bf16(),
            worlds: &[],
            correct: unchanged,
        },
        Released {
            name: "Qwen BF16",
            text: qwen_bf16(),
            worlds: &[],
            correct: unchanged,
        },
        Released {
            name: "Qwen NVFP4",
            text: QWEN_NVFP4.to_owned(),
            worlds: &[1, 2, 4],
            correct: unchanged,
        },
        Released {
            name: "Qwen FP8",
            text: QWEN_FP8.to_owned(),
            worlds: &[1, 2, 4],
            // The Qwen FP8 arm's bridge calls this; ops cannot depend on a model crate, so the
            // shared operation is applied here too and the plan sees the release's real formats.
            correct: Architecture::experts_only_fp8,
        },
        Released {
            name: "Qwen3.6 FP8",
            text: QWEN36_FP8.to_owned(),
            // The device arm serves one rank; the family's TP group is not wired yet.
            worlds: &[1],
            correct: Architecture::weight_only_fp8,
        },
    ]
}

fn document(name: &str) -> Released {
    released()
        .into_iter()
        .find(|document| document.name == name)
        .unwrap_or_else(|| panic!("no released document named {name}"))
}

/// Plan a released document at `world`, applying the arm's producer correction first.
fn plan_for(document: &Released, world: usize) -> EnginePlan {
    plan_for_rank(document, world, 0)
}

/// Plan one rank of a released document, applying the arm's producer correction first.
fn plan_for_rank(document: &Released, world: usize, rank: usize) -> EnginePlan {
    let mut architecture = Architecture::from_json(&document.text)
        .unwrap_or_else(|error| panic!("{}: {error}", document.name));
    (document.correct)(&mut architecture);
    EnginePlan::for_architecture(architecture, Target::Sm121, world, rank)
        .unwrap_or_else(|error| panic!("{} TP{world}/{rank}: {error}", document.name))
}

fn skip_vision(name: &str) -> bool {
    name.starts_with("Qwen")
}

/// Rewrite every model_type in the document, including the nested text and vision configs.
fn unregister_model_type(text: &str) -> String {
    fn rewrite(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(fields) => {
                if fields.contains_key("model_type") {
                    fields.insert(
                        "model_type".to_owned(),
                        serde_json::Value::String("unregistered_model_type".to_owned()),
                    );
                }
                for child in fields.values_mut() {
                    rewrite(child);
                }
            }
            serde_json::Value::Array(items) => {
                for child in items {
                    rewrite(child);
                }
            }
            _ => {}
        }
    }
    let mut value: serde_json::Value = serde_json::from_str(text).expect("json");
    rewrite(&mut value);
    value.to_string()
}

fn is_vision(part: Part) -> bool {
    matches!(
        part,
        Part::Vision
            | Part::VisionPatchEmbed
            | Part::VisionPosition
            | Part::VisionNorm
            | Part::VisionAttention
            | Part::VisionMlp
            | Part::VisionDownsample
            | Part::VisionMerger
    )
}

fn resolve_for(document: &Released, world: usize, phase: KernelPhase) -> Vec<ResolvedKernel> {
    let plan = plan_for(document, world);
    let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
    plan.requirements()
        .filter(|requirement| !is_vision(requirement.part))
        .map(|requirement| {
            resolver
                .resolve_for(requirement, phase)
                .unwrap_or_else(|error| panic!("{} TP{world} {phase:?}: {error}", document.name))
        })
        .collect()
}

#[test]
fn every_released_config_plans_at_tp1_tp2_and_tp4() {
    for document in released() {
        for world in [1, 2, 4] {
            let plan = plan_for(&document, world);
            assert_eq!(
                plan.layers().len(),
                plan.architecture().layers.len(),
                "{} TP{world} layer count",
                document.name
            );
            assert!(plan.requirements().count() > plan.layers().len());
            assert!(plan.boot_summary().contains(&format!("TP0/{world}")));
        }
    }
}

#[test]
fn the_tp_split_is_rank_local() {
    let plan = EnginePlan::from_json(GLM, Target::Sm121, 4, 3).expect("GLM TP4 rank 3");
    let tp = plan.tp();
    assert_eq!(tp.world(), 4);
    assert_eq!(tp.rank(), 3);
    let mlp = plan
        .layers()
        .iter()
        .flat_map(|layer| &layer.requirements)
        .find(|requirement| requirement.part == Part::DenseMlp || requirement.part == Part::Moe)
        .expect("a feed-forward part");
    assert_eq!(mlp.geometry.world, 4);
    assert_eq!(mlp.geometry.rank, 3);
    assert!(mlp.geometry.intermediate > 0);

    let qwen = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 4, 3).expect("Qwen TP4 rank 3");
    let gqa = qwen
        .requirements()
        .find(|requirement| requirement.part == Part::GqaAttention)
        .expect("a Qwen GQA layer");
    assert_eq!(gqa.geometry.kv_heads, 1);
    assert_eq!(gqa.geometry.kv_head_offset, 1);
    assert_eq!(gqa.geometry.head_offset, 3 * gqa.geometry.heads);
}

#[test]
fn every_released_config_resolves_at_every_supported_world() {
    for document in released() {
        for &world in document.worlds {
            let plan = plan_for(&document, world);
            let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
            let mut resolved = Vec::new();
            for requirement in plan.requirements() {
                if is_vision(requirement.part) {
                    continue;
                }
                resolved.push(
                    resolver
                        .resolve_for(requirement, KernelPhase::Both)
                        .unwrap_or_else(|error| panic!("{} TP{world}: {error}", document.name)),
                );
            }
            assert!(!resolved.is_empty());
            assert!(resolved.iter().all(|kernel| kernel.target == Target::Sm121));
            assert!(resolved.iter().any(|kernel| kernel.part == Part::Moe));
        }
    }
}

#[test]
fn deepseek_moe_refuses_tp1_and_tp2_with_the_intermediate_width() {
    for world in [1, 2] {
        let plan = EnginePlan::from_json(DEEPSEEK, Target::Sm121, world, 0)
            .expect("the plan itself is well formed");
        let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
        let failures = resolver.failures(&plan);
        assert!(!failures.is_empty(), "TP{world} must refuse");
        for failure in failures.iter().filter(|failure| !is_vision(failure.part)) {
            assert_eq!(
                failure.part,
                Part::Moe,
                "TP{world} refused an unexpected part: {failure}"
            );
            let message = failure.to_string();
            assert!(
                message.contains(&format!("intermediate {} ", 2304 / world)),
                "{message}"
            );
            assert!(message.contains("576"), "{message}");
            assert!(message.contains("deepseek_ptx"), "{message}");
        }
        let moe = plan
            .requirements()
            .find(|requirement| requirement.part == Part::Moe)
            .expect("a MoE requirement");
        assert_eq!(moe.geometry.intermediate, 2304 / world);
    }
}

#[test]
fn the_qwen_moe_prefill_and_decode_bodies_differ() {
    let plan = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 4, 0).expect("Qwen TP4");
    let moe = plan
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a Qwen MoE requirement");
    let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
    assert_eq!(
        resolver
            .resolve_for(moe, KernelPhase::Prefill)
            .expect("prefill MoE")
            .image,
        Image::BulkPrefill
    );
    assert_eq!(
        resolver
            .resolve_for(moe, KernelPhase::Decode)
            .expect("decode MoE")
            .image,
        Image::TokenExperts
    );
}

/// The image a released arm's part must resolve to, or None when the arm has no such part.
fn expected_image(name: &str, part: Part) -> Option<Image> {
    match (name, part) {
        ("DeepSeek", Part::LmHead | Part::DenseMlp) => Some(Image::Deepseek),
        (_, Part::LmHead) => Some(Image::Token),
        // GLM's dense layers sit at the second shape's compiled widths, so the body compiled at
        // them answers ahead of the run-time GLM bodies: the plan names no release (D209).
        ("GLM FP8" | "GLM BF16", Part::DenseMlp) => Some(Image::Deepseek),
        _ => None,
    }
}

#[test]
fn the_shared_head_and_dense_mlp_resolve_their_arm_specific_images() {
    for document in released() {
        let plan = plan_for(&document, 1);
        let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
        for part in [Part::LmHead, Part::DenseMlp] {
            let Some(requirement) = plan
                .requirements()
                .find(|requirement| requirement.part == part)
            else {
                continue;
            };
            for phase in [KernelPhase::Prefill, KernelPhase::Decode] {
                let resolved = resolver
                    .resolve_for(requirement, phase)
                    .unwrap_or_else(|error| panic!("{} {part} {phase:?}: {error}", document.name));
                assert!(
                    resolved.phase().serves(phase),
                    "{} {part} {phase:?} selected {} which is {}",
                    document.name,
                    resolved.symbol_name(),
                    resolved.phase().name()
                );
                let expected = expected_image(document.name, part)
                    .unwrap_or_else(|| panic!("{} {part}: no pinned image", document.name));
                assert_eq!(
                    resolved.image,
                    expected,
                    "{} {part} {phase:?} selected {} on {}",
                    document.name,
                    resolved.symbol_name(),
                    resolved.image.name()
                );
            }
        }
    }
}

/// The Qwen dense-MLP body the arm launches at bulk prefill. Qwen has no dense decoder FFN, but
/// its prefill GEMM path is described by a DenseMlp requirement at the release geometry; the
/// catalogue used to answer BlockPrefill for it because the GLM entry accepted any 128-wide hidden.
#[test]
fn both_qwen_arms_resolve_their_own_dense_prefill_body() {
    for name in ["Qwen NVFP4", "Qwen FP8"] {
        let document = document(name);
        let plan = plan_for(&document, 1);
        let requirement = PartRequirement {
            part: Part::DenseMlp,
            geometry: PartGeometry {
                hidden: 2560,
                rows: 64,
                intermediate: 640,
                positions: plan.architecture().max_position_embeddings,
                world: 1,
                rank: 0,
                ..PartGeometry::new()
            },
            format: sparkflash_ops::engine_plan::format_of_precision(plan.precision().dense),
        };
        assert_eq!(requirement.precision(), Precision::Bf16, "{name}");
        let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
        let prefill = resolver
            .resolve_for(&requirement, KernelPhase::Prefill)
            .unwrap_or_else(|error| panic!("{name} dense prefill: {error}"));
        assert_eq!(prefill.image, Image::BulkPrefill, "{name}");
        assert_eq!(prefill.symbol_name(), "bulk_dense_mma", "{name}");
        assert_ne!(prefill.image, Image::BlockPrefill, "{name}");
        let decode = resolver
            .resolve_for(&requirement, KernelPhase::Decode)
            .unwrap_or_else(|error| panic!("{name} dense decode: {error}"));
        assert_eq!(decode.image, Image::Token, "{name}");
    }
}

#[test]
fn a_boot_check_proves_both_passes_for_the_deepseek_arm() {
    let plan = EnginePlan::from_json(DEEPSEEK, Target::Sm121, 4, 0).expect("DeepSeek TP4");
    let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
    let served = sparkflash_ops::parts::serving_language(Target::Sm121);
    let language = plan
        .requirements()
        .filter(|requirement| !is_vision(requirement.part))
        .count();
    let resolved = resolver
        .boot_check_serving(&plan, &served)
        .unwrap_or_else(|errors| panic!("boot check: {errors:?}"));
    assert!(!resolved.is_empty());
    assert_eq!(resolved.len(), 2 * language);
}

#[test]
fn the_glm_fp8_arm_boot_checks_both_passes() {
    let plan = EnginePlan::from_json(GLM, Target::Sm121, 4, 0).expect("GLM FP8 TP4");
    let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
    let served = sparkflash_ops::parts::serving_language(Target::Sm121);
    let language = plan
        .requirements()
        .filter(|requirement| !is_vision(requirement.part))
        .count();
    let resolved = resolver
        .boot_check_serving(&plan, &served)
        .unwrap_or_else(|errors| panic!("GLM boot check: {errors:?}"));
    assert_eq!(resolved.len(), 2 * language);
}

/// A Qwen FP8 serve boots both passes at every rank width the release serves, not only at TP1.
/// The released vision tower is a separate, explicit refusal (a 16-patch document against the
/// shared 14-patch body), so this checks the language parts: the FP8 grouped decode bodies and
/// the dense prefill body must be present at TP4, where the release actually runs.
#[test]
fn the_qwen_fp8_arm_boot_checks_both_passes_at_tp4() {
    let document = document("Qwen FP8");
    let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
    for world in [1, 4] {
        let plan = plan_for(&document, world);
        for phase in [KernelPhase::Prefill, KernelPhase::Decode] {
            for requirement in plan
                .requirements()
                .filter(|requirement| !is_vision(requirement.part))
            {
                let resolved = resolver
                    .resolve_for(requirement, phase)
                    .unwrap_or_else(|error| {
                        panic!("Qwen FP8 TP{world} {} {phase:?}: {error}", requirement.part)
                    });
                assert!(
                    resolved.phase().serves(phase),
                    "Qwen FP8 TP{world} {} {phase:?} selected {} which is {}",
                    requirement.part,
                    resolved.symbol_name(),
                    resolved.phase().name()
                );
            }
        }
        // The dense prefill body is Qwen's own bulk MMA, not one of the GLM prefill projections.
        let dense = PartRequirement {
            part: Part::DenseMlp,
            geometry: PartGeometry {
                hidden: 2560,
                rows: 64,
                intermediate: 640,
                positions: plan.architecture().max_position_embeddings,
                world,
                rank: 0,
                ..PartGeometry::new()
            },
            format: sparkflash_ops::engine_plan::format_of_precision(plan.precision().dense),
        };
        assert_eq!(dense.precision(), Precision::Bf16, "Qwen FP8 TP{world}");
        let prefill = resolver
            .resolve_for(&dense, KernelPhase::Prefill)
            .unwrap_or_else(|error| panic!("Qwen FP8 TP{world} dense prefill: {error}"));
        assert_eq!(prefill.image, Image::BulkPrefill, "Qwen FP8 TP{world}");
        assert_eq!(
            prefill.symbol_name(),
            "bulk_dense_mma",
            "Qwen FP8 TP{world}"
        );
    }
}

/// D1: a Qwen FP8 chunk resolves the genuine grouped FP8 prefill bodies, not the NVFP4 grouped
/// GEMM that `bulk_moe_gate_up`/`bulk_moe_down` implement, and a token step resolves the FP8 token
/// experts. The token FP8 bodies serve both passes because the device launches them over short
/// prefill batches as well as decode steps.
#[test]
fn the_qwen_fp8_arm_resolves_the_grouped_fp8_symbols_at_tp4() {
    let document = document("Qwen FP8");
    let plan = plan_for(&document, 4);
    let moe = plan
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a Qwen FP8 MoE requirement");
    assert_eq!(moe.precision(), Precision::Fp8E4M3, "Qwen FP8 experts");
    // Rank 0 of four holds two of the expert's five 128-wide scale tiles (256 columns), the
    // width `rank_config` uploads; the old 160-column even split is not a run of whole tiles.
    assert_eq!(moe.geometry.intermediate, 256, "Qwen FP8 TP4 rank 0");
    let requirement = PartRequirement {
        part: Part::GroupedMoeGemm,
        ..*moe
    };
    // Qwen's host takes the grouped tile from GEMM_MIN_BATCH (64 tokens); below that it runs
    // its token FP8 experts. The plan fills the threshold and body from the released formats,
    // so a caller deriving a grouped requirement does not hand-set them.
    assert_eq!(requirement.geometry.grouped_min_tokens, 64, "Qwen FP8 TP4");
    assert_eq!(
        requirement.geometry.grouped_fp8_body,
        Some(GroupedFp8Body::Tiled),
        "Qwen FP8 TP4"
    );
    let context = PlanContext::SM121_CATALOGUE;
    // A chunk (>= the device's GEMM_MIN_BATCH) is the grouped tensor-core tile; the NVFP4 body
    // is not eligible because its own mask no longer claims Fp8E4M3.
    let chunk = GroupedMoeGemmPlan::new(context, &requirement, 64, StreamId(0))
        .unwrap_or_else(|error| panic!("Qwen FP8 TP4 grouped prefill: {error}"));
    assert_eq!(
        chunk.kernel(),
        KernelId::new(Target::Sm121, Image::BulkPrefill, "bulk_moe_gate_up_fp8"),
        "Qwen FP8 TP4 grouped prefill"
    );
    // A token step falls through the prefill-only grouped bodies to the token FP8 experts.
    let token = GroupedMoeGemmPlan::new(context, &requirement, 1, StreamId(0))
        .unwrap_or_else(|error| panic!("Qwen FP8 TP4 token grouped experts: {error}"));
    assert_eq!(
        token.kernel(),
        KernelId::new(
            Target::Sm121,
            Image::TokenExperts,
            "token_expert_gate_up_fp8"
        ),
        "Qwen FP8 TP4 token grouped experts"
    );
    // Both passes of the plan's MoE requirement resolve an FP8 body, and the prefill pass is not
    // the NVFP4 grouped GEMM.
    for phase in [KernelPhase::Prefill, KernelPhase::Decode] {
        let resolved = context
            .resolve(
                &requirement,
                phase,
                &["bulk_moe_gate_up_fp8", "token_expert_gate_up_fp8"],
            )
            .unwrap_or_else(|error| panic!("Qwen FP8 TP4 {phase:?}: {error}"));
        assert_eq!(resolved.precision(), Precision::Fp8E4M3, "{phase:?}");
        assert_ne!(resolved.symbol_name(), "bulk_moe_gate_up", "{phase:?}");
    }
}

/// A GLM requirement derived from its [EnginePlan] carries the release's grouped policy, so a
/// caller never inherits Qwen's tile: the released dynamic-activation default names the q8 body
/// and the host's threshold of eight token rows becomes the plan's nine-token grouped start.
#[test]
fn the_glm_fp8_arm_inherits_its_grouped_policy_from_the_plan() {
    let document = document("GLM FP8");
    let plan = plan_for(&document, 4);
    let moe = plan
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a GLM FP8 MoE requirement");
    assert_eq!(moe.precision(), Precision::Fp8E4M3, "GLM FP8 experts");
    // The released-defaults case: no profile override is applied here, so the plan must carry
    // the dynamic q8 body and the host's nine-token grouped start (`MAX_ROWS` is 8).
    assert_eq!(
        moe.geometry.grouped_min_tokens, 9,
        "GLM groups from nine token rows"
    );
    assert_eq!(
        moe.geometry.grouped_fp8_body,
        Some(GroupedFp8Body::QuantizedActivation),
        "GLM FP8 TP4"
    );
    let requirement = PartRequirement {
        part: Part::GroupedMoeGemm,
        ..*moe
    };
    let context = PlanContext::SM121_CATALOGUE;
    for tokens in [1, 8] {
        let token = GroupedMoeGemmPlan::new(context, &requirement, tokens, StreamId(0))
            .unwrap_or_else(|error| panic!("GLM FP8 TP4 {tokens}-token step: {error}"));
        assert_eq!(
            token.kernel(),
            KernelId::new(Target::Sm121, Image::Decode, "token_expert_gemv_e4m3_block"),
            "{tokens} tokens is GLM's decode GEMV"
        );
    }
    let chunk = GroupedMoeGemmPlan::new(context, &requirement, 9, StreamId(0))
        .unwrap_or_else(|error| panic!("GLM FP8 TP4 grouped prefill: {error}"));
    assert_eq!(
        chunk.kernel(),
        KernelId::new(
            Target::Sm121,
            Image::BlockRoutedExperts,
            "block_experts_q8_mma"
        ),
        "nine tokens is GLM's grouped prefill"
    );
}

/// The released plan names the dynamic-activation default, but a serving profile can override
/// the prefill activation to `bf16` or `split`. [EnginePlan] does not read the profile, so the
/// caller constructing the grouped requirement replaces the body; the plan must then resolve
/// that profile's block MMA instead of the q8 body.
#[test]
fn the_glm_fp8_grouped_requirement_accepts_a_prefill_activation_override() {
    let document = document("GLM FP8");
    let plan = plan_for(&document, 4);
    let moe = plan
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a GLM FP8 MoE requirement");
    let mut requirement = PartRequirement {
        part: Part::GroupedMoeGemm,
        ..*moe
    };
    let context = PlanContext::SM121_CATALOGUE;
    for (body, symbol) in [
        (
            GroupedFp8Body::Bf16Activation,
            "block_experts_fp8b128_mma_bf16a",
        ),
        (GroupedFp8Body::SplitActivation, "block_experts_fp8b128_mma"),
    ] {
        requirement.geometry.grouped_fp8_body = Some(body);
        let chunk = GroupedMoeGemmPlan::new(context, &requirement, 9, StreamId(0))
            .unwrap_or_else(|error| panic!("{body:?} GLM grouped prefill: {error}"));
        assert_eq!(
            chunk.kernel(),
            KernelId::new(Target::Sm121, Image::BlockRoutedExperts, symbol),
            "{body:?} override"
        );
    }
}

/// Every released document is boot-checked here, so a document whose experts have no body in
/// one pass cannot hide behind a "Both"-pass resolution. GLM BF16 and Qwen BF16 are the
/// explicit refusals: their routed experts are only catalogued as quantized weight bodies
/// (the GLM block MMA and q8 prefill bodies, and the Qwen E2M1/E4M3 bodies), and
/// `block_experts_fp8b128_mma_bf16a` is one of those - its `_bf16a` suffix names BF16 activations,
/// not a BF16 weight class - so both passes refuse the MoE. The Qwen document's 16-patch tower
/// is still refused by the catalogue on the plan itself.
#[test]
fn every_released_document_boot_checks_or_is_an_explicit_refusal() {
    let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
    for document in released() {
        let world = document.worlds.first().copied().unwrap_or(4);
        let plan = plan_for(&document, world);
        let result = resolver.boot_check_serving(
            &plan,
            &sparkflash_ops::parts::serving_language(Target::Sm121),
        );
        if document.worlds.is_empty() {
            let errors = result.expect_err("a BF16 document has no routed-expert body");
            assert!(
                !errors.is_empty(),
                "{}: the refusal names no part",
                document.name
            );
            // The vision tower is a separate refusal: the Qwen document still names a 16-patch
            // tower that the catalogue refuses on the plan itself, and the weight-format
            // refusal below is the language model's.
            let mut phases = Vec::new();
            for error in errors.iter().filter(|error| error.part != Part::Vision) {
                assert_eq!(error.part, Part::Moe, "{}: {error}", document.name);
                assert_eq!(
                    sparkflash_ops::engine_plan::precision_of_stored(error.format),
                    Precision::Bf16,
                    "{}: {error}",
                    document.name
                );
                // The refusal is keyed on the stored format, so it names the format the
                // catalogue cannot decode as well as the precision no body accepts; the wording
                // is either "no symbol accepting bf16 in the <pass> pass" or "<image> exports no
                // symbol decoding BF16 (...)".
                let message = error.to_string();
                assert!(
                    message.contains(&format!(
                        "no symbol accepting bf16 in the {} pass",
                        error.phase.name()
                    )) || (message.contains("exports no symbol decoding BF16")
                        && message.contains(&format!("in the {} pass", error.phase.name()))),
                    "{}: {error}",
                    document.name
                );
                phases.push(error.phase);
            }
            for phase in [KernelPhase::Prefill, KernelPhase::Decode] {
                assert!(
                    phases.contains(&phase),
                    "{}: no {phase:?} refusal; an FP8 weight body must not serve BF16 ({} refusals)",
                    document.name,
                    errors.len()
                );
            }
        } else {
            result.unwrap_or_else(|errors| panic!("{}: {errors:?}", document.name));
        }
    }
}

/// The serving gate and the catalogue answer different questions. The catalogue judges the
/// whole checkpoint plan: Qwen's tower resolves to its own image (`centred_vision_sm121`), whose
/// merger is checked against the producer at Qwen4's 2,048-wide language model only, so these
/// released documents' wider mergers are still refused; a serve without the tower executes the
/// language parts only (D84), so the serving check must resolve them at every released width.
#[test]
fn the_serving_boot_check_skips_the_unloaded_vision_tower() {
    let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
    let served = sparkflash_ops::parts::serving_language(Target::Sm121);
    for document in released() {
        for &world in document.worlds {
            let plan = plan_for(&document, world);
            if skip_vision(document.name) {
                let merger = plan
                    .requirements()
                    .find(|requirement| requirement.part == Part::VisionMerger)
                    .map(|requirement| requirement.geometry.out_hidden);
                if merger == Some(2048) {
                    // Qwen4's merger width: the tower resolves on its own image.
                    resolver.boot_check(&plan).unwrap_or_else(|errors| {
                        panic!(
                            "{} TP{world}: the whole plan resolves: {errors:?}",
                            document.name
                        )
                    });
                } else {
                    let errors = resolver.boot_check(&plan).expect_err(
                        "the catalogue refuses a merger width the tower was not checked at",
                    );
                    assert!(
                        errors.iter().all(|error| error.part == Part::VisionMerger),
                        "{} TP{world}: every other part resolves: {errors:?}",
                        document.name
                    );
                    assert!(
                        errors.iter().all(|error| error
                            .to_string()
                            .contains("does not equal the kernel's 2048")),
                        "{} TP{world}: the refusal names the merger width: {errors:?}",
                        document.name
                    );
                }
            }
            let language = plan
                .requirements()
                .filter(|requirement| !is_vision(requirement.part))
                .count();
            let resolved = resolver
                .boot_check_serving(&plan, &served)
                .unwrap_or_else(|errors| panic!("{} TP{world}: {errors:?}", document.name));
            assert_eq!(resolved.len(), 2 * language, "{} TP{world}", document.name);
            assert!(resolved.iter().all(|kernel| kernel.target == Target::Sm121));
        }
    }
}

/// D1/P4: a Qwen FP8 expert width is the host's run of whole 128-column scale tiles, not an
/// even split padded to 16 columns. Five 128-wide tiles over four ranks are 2/1/1/1 columns,
/// the same widths `rank_config` uploads.
#[test]
fn the_qwen_fp8_expert_plan_splits_whole_128_tiles() {
    let document = document("Qwen FP8");
    for (rank, width) in [(0, 256), (1, 128), (2, 128), (3, 128)] {
        let plan = plan_for_rank(&document, 4, rank);
        let moe = plan
            .requirements()
            .find(|requirement| requirement.part == Part::Moe)
            .expect("a Qwen FP8 MoE requirement");
        assert_eq!(moe.precision(), Precision::Fp8E4M3, "rank {rank}");
        assert_eq!(moe.geometry.intermediate, width, "rank {rank}");
    }
    let plan = plan_for(&document, 1);
    let moe = plan
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a Qwen FP8 MoE requirement");
    assert_eq!(moe.geometry.intermediate, 640, "TP1 holds the whole expert");
}

/// Doc 09 M5: a Qwen NVFP4 expert's share past one rank is the layout's split tile, not a Rust
/// constant: `tile = 64` on the `expert` tensors rounds 640 columns over four ranks to 160 real
/// and 32 zero each, the crate's `Shard::expert_width`. The launch width and the rank's stored
/// width are that one fact; two ranks need no fill and one rank holds the whole expert.
#[test]
fn the_qwen_nvfp4_expert_share_rounds_to_the_layout_tile() {
    let document = document("Qwen NVFP4");
    let architecture = Architecture::from_json(QWEN_NVFP4).expect("Qwen NVFP4");
    assert_eq!(
        sparkflash_model::layout::expert_tile(&architecture).expect("layouts"),
        Some(64),
        "the layout states the tile"
    );
    for (world, width) in [(1, 640), (2, 320), (4, 192)] {
        for rank in 0..world {
            let plan = plan_for_rank(&document, world, rank);
            let moe = plan
                .requirements()
                .find(|requirement| requirement.part == Part::Moe)
                .expect("a Qwen NVFP4 MoE requirement");
            assert_eq!(moe.geometry.intermediate, width, "TP{world}/{rank} launch");
            let tensors = ArchitectureTensorPlan::served(plan.architecture(), plan.tp())
                .expect("the tensor plan");
            let prefix = "model.language_model.layers.0.mlp.experts.0";
            let gate = tensors
                .rank_spec(&format!("{prefix}.gate_proj.weight"))
                .expect("the gate weight");
            let down = tensors
                .rank_spec(&format!("{prefix}.down_proj.weight"))
                .expect("the down weight");
            assert_eq!(gate.shape, vec![width, 2560], "TP{world}/{rank} gate rows");
            assert_eq!(
                down.shape,
                vec![2560, width],
                "TP{world}/{rank} down columns"
            );
        }
    }
    // The FP8 release's experts split on their 128-wide scale tiles and state no pad.
    let fp8 = Architecture::from_json(QWEN_FP8).expect("Qwen FP8");
    assert_eq!(
        sparkflash_model::layout::expert_tile(&fp8).expect("layouts"),
        None
    );
}

/// Inkling's layout states the served intermediate expert split (doc 09 D131): every rank holds
/// every expert's even run of the 2,304 intermediate columns, w13 on its interleaved rows, w2 and
/// its block scales on their last axis, the amax vectors whole.
#[test]
fn the_inkling_layout_states_the_intermediate_expert_split() {
    let mut architecture = Architecture::from_json(include_str!(
        "../../../models/configs/inkling2_small.hf.json"
    ))
    .expect("Inkling");
    let quant: serde_json::Value = serde_json::from_str(include_str!(
        "../../../models/configs/inkling2_small.hf_quant.json"
    ))
    .expect("the quant document");
    architecture
        .apply_quant_config(&quant)
        .expect("the per-layer formats");
    let experts = "model.llm.layers.{layer}.mlp.experts";
    for world in [1usize, 2, 4] {
        for rank in 0..world {
            let tp = sparkflash_model::TpPlan::new(world, rank).expect("a TP plan");
            let plan = ArchitectureTensorPlan::checkpoint(&architecture, tp).expect("the plan");
            let at = |layer: usize, leaf: &str| {
                let name = format!("{}.{leaf}", experts.replace("{layer}", &layer.to_string()));
                let spec = plan.rank_spec(&name).unwrap_or_else(|| panic!("{name}"));
                (spec.shape.clone(), plan.rank_run(&name))
            };
            let columns = 2304 / world;
            // NVFP4 layer 0: packed bytes, a byte holds two columns, a scale per 16.
            let (shape, run) = at(0, "w13_weight");
            assert_eq!(shape, vec![384, 2 * columns, 2304], "TP{world}/{rank} w13");
            let run = run.expect("w13 runs");
            assert_eq!(
                (run.offset, run.count, run.total),
                (rank * 2 * columns, 2 * columns, 4608),
                "TP{world}/{rank} w13 run"
            );
            assert_eq!(at(0, "w13_weight_scale").0, vec![384, 2 * columns, 288]);
            assert_eq!(at(0, "w2_weight").0, vec![384, 4608, columns / 2]);
            assert_eq!(at(0, "w2_weight_scale").0, vec![384, 4608, columns / 16]);
            assert_eq!(at(0, "w13_weight_amax"), (vec![384], None), "amax whole");
            assert_eq!(at(0, "w2_weight_amax"), (vec![384], None), "amax whole");
            // MXFP8 layer 40: a byte a column, a scale per 32.
            assert_eq!(at(40, "w13_weight").0, vec![384, 2 * columns, 4608]);
            assert_eq!(at(40, "w2_weight").0, vec![384, 4608, columns]);
            assert_eq!(at(40, "w2_weight_scale").0, vec![384, 4608, columns / 32]);
        }
    }
    // A share that would cut a scale block or a gate/up pair is refused by the plan, but no
    // world the 48 heads divide over reaches it for the released widths.
}

#[test]
fn the_catalogue_picks_the_image_by_shape_precision_and_pass() {
    let qwen = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 4, 0).expect("Qwen");
    let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
    let moe = qwen
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a Qwen MoE requirement");
    assert_eq!(
        resolver.resolve(moe).expect("MoE").image,
        Image::TokenExperts
    );
    let head = qwen
        .requirements()
        .find(|requirement| requirement.part == Part::LmHead)
        .expect("a Qwen head requirement");
    assert_eq!(resolver.resolve(head).expect("head").image, Image::Token);
    let scan = qwen
        .requirements()
        .find(|requirement| requirement.part == Part::GdnScan)
        .expect("a Qwen GDN layer");
    assert_eq!(resolver.resolve(scan).expect("scan").image, Image::BulkScan);
    assert!(
        qwen.requirements()
            .filter(|requirement| !is_vision(requirement.part))
            .all(
                |requirement| resolver.resolve(requirement).expect("part").image != Image::Deepseek
            ),
        "a shared checkpoint resolves to the DeepSeek runtime image"
    );

    let glm = EnginePlan::from_json(GLM, Target::Sm121, 4, 0).expect("GLM");
    let moe = glm
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a GLM MoE requirement");
    assert_eq!(
        resolver.resolve(moe).expect("MoE").image,
        Image::BlockRoutedExperts
    );
    assert_eq!(
        resolver
            .resolve_for(moe, KernelPhase::Prefill)
            .expect("prefill MoE")
            .image,
        Image::BlockRoutedExperts
    );
    assert_eq!(
        resolver
            .resolve_for(moe, KernelPhase::Decode)
            .expect("decode MoE")
            .image,
        Image::Decode
    );
    let head = glm
        .requirements()
        .find(|requirement| requirement.part == Part::LmHead)
        .expect("a GLM head requirement");
    assert_eq!(
        resolver.resolve(head).expect("head").image,
        Image::Token,
        "GLM's token/head kernels are the shared token image"
    );

    // Qwen3.6-35B-A3B is the second published Qwen routed shape (2048, 256, 8): its E4M3 experts
    // resolve to the Qwen token and grouped bodies, while GLM's 4096-wide FP8 experts above stay
    // on the GLM images.
    let qwen36 = plan_for(&document("Qwen3.6 FP8"), 1);
    let moe = qwen36
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a Qwen3.6 MoE requirement");
    assert_eq!(
        (
            moe.geometry.hidden,
            moe.geometry.experts,
            moe.geometry.top_k
        ),
        (2048, 256, 8)
    );
    for phase in [KernelPhase::Prefill, KernelPhase::Decode] {
        assert_eq!(
            resolver.resolve_for(moe, phase).expect("Qwen3.6 MoE").image,
            Image::TokenExperts,
            "{phase:?}: the token FP8 experts serve both passes, as on Qwen3.8 FP8"
        );
    }
    let grouped = PartRequirement {
        part: Part::GroupedMoeGemm,
        ..*moe
    };
    // The arm computes the E4M3 tiles weight-only, so the grouped policy is Qwen's (the
    // BF16-activation tile from 64 tokens), not the q8 MMA GLM's identical formats select.
    assert_eq!(grouped.geometry.grouped_min_tokens, 64);
    assert_eq!(
        grouped.geometry.grouped_fp8_body,
        Some(GroupedFp8Body::Tiled)
    );
    let chunk = GroupedMoeGemmPlan::new(PlanContext::SM121_CATALOGUE, &grouped, 64, StreamId(0))
        .unwrap_or_else(|error| panic!("Qwen3.6 grouped prefill: {error}"));
    assert_eq!(
        chunk.kernel(),
        KernelId::new(Target::Sm121, Image::BulkPrefill, "bulk_moe_gate_up_fp8"),
        "a Qwen3.6 chunk is the grouped FP8 tile"
    );
    // A routed shape neither Qwen release publishes is not claimed by the Qwen images; by shape
    // alone (D209) it falls to the block-scaled E4M3 body that states no routed shape.
    let mut novel = *moe;
    novel.geometry.top_k = 6;
    let fallback = resolver
        .resolve_for(&novel, KernelPhase::Decode)
        .expect("a shape-free body serves an unpublished routed shape");
    assert_ne!(
        fallback.image,
        Image::TokenExperts,
        "the Qwen images publish their shapes"
    );
    assert_eq!(
        (fallback.image, fallback.symbol.name),
        (Image::Decode, "token_expert_gemv_e4m3_block")
    );

    let deepseek = EnginePlan::from_json(DEEPSEEK, Target::Sm121, 4, 0).expect("DeepSeek");
    let moe = deepseek
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a DeepSeek MoE requirement");
    assert_eq!(resolver.resolve(moe).expect("MoE").image, Image::Deepseek);
    assert_eq!(
        resolver.resolve(moe).expect("MoE").precision(),
        Precision::MxFp4
    );
}

#[test]
fn a_shared_checkpoint_is_not_replaced_by_a_loadable_cross_image() {
    if Image::TokenExperts.available() {
        return;
    }
    let plan = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 4, 0).expect("Qwen plan");
    let moe = plan
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a Qwen MoE requirement");
    let resolver = KernelResolver::new(Target::Sm121, Availability::runtime(false));
    let error = resolver
        .resolve(moe)
        .expect_err("the Qwen image is not embedded and DeepSeek must not stand in");
    assert!(
        error
            .reasons
            .iter()
            .any(|reason| reason.contains("token_experts")),
        "{error}"
    );
}

#[test]
fn an_embedded_resolver_refuses_a_build_without_the_images() {
    if Image::Token.available() {
        return;
    }
    let plan = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 1, 0).expect("Qwen plan");
    let resolver = KernelResolver::new(Target::Sm121, Availability::Embedded);
    let failures = resolver.failures(&plan);
    assert!(!failures.is_empty());
    assert!(failures.iter().all(|failure| !failure.reasons.is_empty()));
}

#[test]
fn a_world_that_does_not_divide_a_released_config_is_refused() {
    let error = EnginePlan::from_json(GLM, Target::Sm121, 3, 0).expect_err("GLM TP3");
    assert!(error.to_string().contains("layer"));
}

#[test]
fn the_quantization_block_selects_the_precision_class() {
    let deepseek = EnginePlan::from_json(DEEPSEEK, Target::Sm121, 4, 0).expect("DeepSeek");
    assert_eq!(deepseek.precision().dense, Precision::MxFp8);
    assert_eq!(
        deepseek.precision().experts,
        Precision::MxFp4,
        "\"fp4\" beside a ue8m0 scale is MXFP4: one power-of-two code a 32 values, its own \
         arithmetic rather than NVFP4's per-16 group and tensor-wide factor"
    );
    assert_eq!(
        deepseek.precision().mtp,
        Precision::MxFp4,
        "an unnamed MTP format uses the backbone experts'"
    );

    let glm = EnginePlan::from_json(GLM, Target::Sm121, 4, 0).expect("GLM");
    assert_eq!(glm.precision().dense, Precision::Fp8E4M3);
    assert_eq!(
        glm.precision().experts,
        Precision::Fp8E4M3,
        "GLM names no expert format, so the dense FP8 block governs"
    );
    assert_eq!(glm.precision().mtp, Precision::Fp8E4M3);

    let glm_bf16 = EnginePlan::from_json(&glm_bf16(), Target::Sm121, 4, 0).expect("GLM BF16");
    assert_eq!(glm_bf16.precision().dense, Precision::Bf16);
    assert_eq!(glm_bf16.precision().experts, Precision::Bf16);
    assert_eq!(glm_bf16.precision().mtp, Precision::Bf16);

    let qwen = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 1, 0).expect("Qwen");
    assert_eq!(qwen.precision().dense, Precision::Bf16);
    assert_eq!(qwen.precision().experts, Precision::NvFp4);
    assert_eq!(
        qwen.precision().mtp,
        Precision::Fp8E4M3,
        "the MTP stage keeps its own FP8_PB_WO format"
    );
    let mtp = qwen
        .globals()
        .iter()
        .find(|requirement| requirement.part == Part::Mtp)
        .expect("Qwen's boot plan carries an MTP part");
    assert_eq!(mtp.precision(), Precision::Fp8E4M3);

    // The Qwen FP8 pack stores only the routed experts as E4M3; the document's global
    // `quant_method: fp8` is the producer's ambiguous flag, and the arm's architecture bridge
    // corrects it. Dense, attention and MTP non-expert stay BF16.
    let qwen_fp8 = plan_for(&document("Qwen FP8"), 1);
    assert_eq!(qwen_fp8.precision().dense, Precision::Bf16);
    assert_eq!(qwen_fp8.precision().attention, Precision::Bf16);
    assert_eq!(qwen_fp8.precision().experts, Precision::Fp8E4M3);
    assert_eq!(qwen_fp8.precision().mtp, Precision::Fp8E4M3);
    let moe = qwen_fp8
        .requirements()
        .find(|requirement| requirement.part == Part::Moe)
        .expect("a Qwen MoE requirement");
    assert_eq!(
        moe.precision(),
        Precision::Fp8E4M3,
        "the routed experts are FP8"
    );
    let mtp = qwen_fp8
        .globals()
        .iter()
        .find(|requirement| requirement.part == Part::Mtp)
        .expect("Qwen's boot plan carries an MTP part");
    assert_eq!(
        mtp.precision(),
        Precision::Fp8E4M3,
        "the MTP experts are FP8"
    );
    let attention = qwen_fp8
        .requirements()
        .find(|requirement| requirement.part == Part::GqaAttention)
        .expect("a Qwen GQA requirement");
    assert_eq!(
        attention.precision(),
        Precision::Bf16,
        "the attention weights are BF16"
    );
}

#[test]
fn a_release_whose_format_the_shared_parser_does_not_know_falls_back_to_bf16() {
    let plan = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 1, 0).expect("Qwen");
    assert_eq!(plan.precision().dense, Precision::Bf16);
    assert_eq!(plan.precision().experts, Precision::NvFp4);
    assert_eq!(
        plan.precision(),
        PrecisionPolicy::from_architecture(plan.architecture())
    );
}

#[test]
fn mutating_model_type_does_not_change_the_resolved_kernels() {
    for document in released() {
        for &world in document.worlds {
            let before = resolve_for(&document, world, KernelPhase::Both);
            let mutated = Released {
                name: document.name,
                text: unregister_model_type(&document.text),
                worlds: document.worlds,
                correct: document.correct,
            };
            let after = resolve_for(&mutated, world, KernelPhase::Both);
            assert_eq!(
                before, after,
                "{} TP{world}: the model_type string changed the kernel list",
                document.name
            );
        }
    }
}

#[test]
fn an_unsupported_scan_head_is_refused_by_part_image_and_constraint() {
    let text = QWEN_NVFP4.replace(
        "\"linear_key_head_dim\": 128",
        "\"linear_key_head_dim\": 96",
    );
    let plan = EnginePlan::from_json(&text, Target::Sm121, 1, 0).expect("Qwen plan");
    let failures = KernelResolver::new(Target::Sm121, Availability::Catalogue).failures(&plan);
    let failure = failures
        .iter()
        .find(|failure| failure.part == Part::GdnScan)
        .unwrap_or_else(|| panic!("no GDN failure: {failures:?}"));
    let message = failure.to_string();
    assert!(message.contains("gdn_scan"), "{message}");
    assert!(message.contains("bulk_scan_sm121"), "{message}");
    assert!(message.contains("head pair"), "{message}");
}

#[test]
fn the_released_qwen_vision_patch_is_refused() {
    let plan = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 1, 0).expect("Qwen plan");
    let failures = KernelResolver::new(Target::Sm121, Availability::Catalogue).failures(&plan);
    let failure = failures
        .iter()
        .find(|failure| is_vision(failure.part))
        .unwrap_or_else(|| panic!("no vision failure: {failures:?}"));
    let message = failure.to_string();
    assert!(message.contains("vision"), "{message}");
    assert!(
        message.contains("hidden 1152 does not equal 1024"),
        "{message}"
    );
}

#[test]
fn an_mxfp4_block_is_carried_in_the_expert_scale_shape() {
    // MXFP4's released block is 32, not NVFP4's group 16. The plan must use the block it was
    // given: a 2560-wide expert's inverse scale has 80 columns, not the 160 a 16-group would.
    let mut architecture =
        Architecture::from_json(QWEN_NVFP4).expect("the Qwen NVFP4 release parses");
    architecture.quantization.expert_format =
        sparkflash_model::architecture::WeightFormat::MxFp4 { block: 32 };
    let tp = sparkflash_model::TpPlan::new(1, 0).expect("one rank");
    let plan = sparkflash_ops::tensor_plan::ArchitectureTensorPlan::served(&architecture, tp)
        .expect("the MXFP4 plan builds");
    let scale = plan
        .rank_spec("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale")
        .expect("the expert scale is planned");
    assert_eq!(scale.shape, vec![640, 2560usize.div_ceil(32)]);
    assert_ne!(scale.shape[1], 2560usize.div_ceil(16));
    EnginePlan::for_architecture(architecture, Target::Sm121, 1, 0)
        .expect("the execution plan carries the same format");
}

#[test]
fn an_admitted_context_is_capped_by_the_checkpoint_window() {
    let plan = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 1, 0).expect("Qwen plan");
    let window = plan.architecture().max_position_embeddings;
    assert_eq!(
        plan.admitted_context(window / 2).expect("a short context"),
        window / 2
    );
    assert_eq!(
        plan.admitted_context(window + 1)
            .expect("a request past the window"),
        window,
        "a request past the checkpoint window is capped, not allocated"
    );
    assert_eq!(
        plan.admitted_context(window).expect("the whole window"),
        window
    );
    assert!(
        plan.admitted_context(0).is_err(),
        "a zero context is refused"
    );
}

#[test]
fn a_non_replicated_qwen_mtp_is_not_a_tp4_global() {
    // Qwen4-Exp clears mtp.replicated: its TP>1 rank configuration drafts with DFlash and
    // sets the MTP layer count to zero, so served_and_mtp omits the stage at TP4. The boot
    // plan must name the same set; a global the served tensor plan does not carry would claim
    // a part with no weights.
    let qwen_tp4 = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 4, 0).expect("Qwen TP4");
    let mtp = qwen_tp4
        .architecture()
        .mtp
        .as_ref()
        .expect("the Qwen release declares an MTP stage");
    assert!(!mtp.replicated, "Qwen4-Exp is the non-replicated release");
    assert!(
        qwen_tp4
            .globals()
            .iter()
            .all(|requirement| requirement.part != Part::Mtp),
        "the TP4 boot plan must not name a stage the served set omits"
    );
    let tensors = ArchitectureTensorPlan::served_and_mtp(qwen_tp4.architecture(), qwen_tp4.tp())
        .expect("the Qwen TP4 served plan builds");
    assert_eq!(
        tensors.role_bytes(Role::Mtp),
        0,
        "the TP4 served set carries no MTP tensor"
    );
    assert!(tensors.roles().all(|role| role != Role::Mtp));

    // TP1 still carries the stage: the same release serves it when one rank owns the model.
    let qwen_tp1 = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 1, 0).expect("Qwen TP1");
    let mtp = qwen_tp1
        .globals()
        .iter()
        .find(|requirement| requirement.part == Part::Mtp)
        .expect("the TP1 boot plan carries the MTP stage");
    assert_eq!(mtp.geometry.world, 1);
    let tensors = ArchitectureTensorPlan::served_and_mtp(qwen_tp1.architecture(), qwen_tp1.tp())
        .expect("the Qwen TP1 served plan builds");
    assert!(
        tensors.roles().any(|role| role == Role::Mtp),
        "the TP1 served set carries the MTP tensor"
    );

    // A replicated stage (GLM's default) stays global at TP4, matching its served set.
    let glm_tp4 = EnginePlan::from_json(GLM, Target::Sm121, 4, 0).expect("GLM TP4");
    assert!(
        glm_tp4
            .architecture()
            .mtp
            .as_ref()
            .is_some_and(|mtp| mtp.replicated)
    );
    glm_tp4
        .globals()
        .iter()
        .find(|requirement| requirement.part == Part::Mtp)
        .expect("the GLM TP4 boot plan carries its replicated MTP stage");
}

/// A Gated DeltaNet block inside the DeepSeek stack runs whole on every rank: the layout states
/// every one of its tensors whole, so its scan is planned over every head at any world. A scan
/// planned over the stack's per-rank share would launch on only that share of the heads.
#[test]
fn a_gated_deltanet_block_in_an_mla_stack_scans_every_head_at_any_world() {
    let mut root: serde_json::Value = serde_json::from_str(DEEPSEEK).expect("DeepSeek config");
    let text = root["text_config"].as_object_mut().expect("text_config");
    let layers = text["num_hidden_layers"].as_u64().expect("layers") as usize;
    let mut types = vec![serde_json::Value::from("compressed_attention"); layers];
    types[0] = serde_json::Value::from(sparkflash_model::architecture::GDN_LAYER_TYPE);
    text.insert("layer_types".into(), serde_json::Value::from(types));
    for (key, value) in [
        ("linear_num_key_heads", 4),
        ("linear_num_value_heads", 8),
        ("linear_key_head_dim", 64),
        ("linear_value_head_dim", 32),
        ("linear_conv_kernel_dim", 4),
    ] {
        text.insert(key.into(), serde_json::Value::from(value));
    }
    text["compress_ratios"][0] = serde_json::Value::from(0);
    let architecture = Architecture::from_json(&root.to_string()).expect("one GDN block");
    for world in [1, 2, 4] {
        for rank in 0..world {
            let plan =
                EnginePlan::for_architecture(architecture.clone(), Target::Sm121, world, rank)
                    .unwrap_or_else(|error| panic!("TP{world}/{rank}: {error}"));
            let scan = plan
                .requirements()
                .find(|requirement| requirement.part == Part::GdnScan)
                .expect("the GDN block's scan");
            let geometry = scan.geometry;
            assert_eq!(
                (
                    geometry.heads,
                    geometry.head_offset,
                    geometry.kv_heads,
                    geometry.kv_head_offset
                ),
                (4, 0, 8, 0),
                "TP{world}/{rank}"
            );
        }
    }
}

/// A Kimi Delta Attention block inside the DeepSeek stack (GLM's `linear_attn_config`
/// spelling) splits by heads as the DeepSeek layout states it: each rank scans its share, and
/// the plan carries the block's GLM-named tensors and none of MLA's.
#[test]
fn a_kda_block_in_the_deepseek_stack_scans_its_ranks_share_of_the_heads() {
    let mut root: serde_json::Value = serde_json::from_str(DEEPSEEK).expect("DeepSeek config");
    let text = root["text_config"].as_object_mut().expect("text_config");
    let layers = text["num_hidden_layers"].as_u64().expect("layers") as usize;
    let mut types = vec![serde_json::Value::from("compressed_attention"); layers];
    types[0] = serde_json::Value::from(sparkflash_model::architecture::GDN_LAYER_TYPE);
    text.insert("layer_types".into(), serde_json::Value::from(types));
    text.insert(
        "linear_attn_config".into(),
        serde_json::json!({
            "num_heads": 16,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "kda_layers": [0],
        }),
    );
    text["compress_ratios"][0] = serde_json::Value::from(0);
    let architecture = Architecture::from_json(&root.to_string()).expect("one KDA block");
    for world in [1, 2, 4] {
        for rank in 0..world {
            let plan =
                EnginePlan::for_architecture(architecture.clone(), Target::Sm121, world, rank)
                    .unwrap_or_else(|error| panic!("TP{world}/{rank}: {error}"));
            let share = 16 / world;
            let scan = plan
                .requirements()
                .find(|requirement| requirement.part == Part::KdaScan)
                .expect("the KDA block's scan");
            assert_eq!(
                (scan.geometry.heads, scan.geometry.head_offset),
                (share, rank * share),
                "TP{world}/{rank}"
            );
            assert!(
                !plan
                    .requirements()
                    .any(|requirement| requirement.part == Part::GdnScan),
                "TP{world}/{rank}: a KDA block is not a Gated DeltaNet"
            );
        }
    }
}

/// GLM's KDA blocks sit in an MLA stack too, but the layout states their projections split by
/// rows, so each rank scans its share of the 64 heads. The split is the layout's statement, not
/// a rule about recurrent blocks in an MLA stack. The stack-wide attention facts are the sparse
/// MLA layers', and the KDA blocks carry their own.
#[test]
fn glm_kda_blocks_scan_their_ranks_share_of_the_heads() {
    for world in [1, 2, 4] {
        for rank in 0..world {
            let plan = EnginePlan::from_json(GLM, Target::Sm121, world, rank)
                .unwrap_or_else(|error| panic!("GLM TP{world}/{rank}: {error}"));
            let share = 64 / world;
            let scans: Vec<_> = plan
                .requirements()
                .filter(|requirement| requirement.part == Part::KdaScan)
                .collect();
            assert_eq!(scans.len(), 34, "TP{world}/{rank}: one scan a KDA block");
            for scan in scans {
                assert_eq!(
                    (scan.geometry.heads, scan.geometry.head_offset),
                    (share, rank * share),
                    "TP{world}/{rank}"
                );
            }
            let facts = plan.model_facts();
            let int = |name: &str| match facts.get(name) {
                Some(sparkflash_model::stack::FactValue::Integer(value)) => *value,
                other => panic!("TP{world}/{rank}: {name} is {other:?}"),
            };
            assert_eq!(int("kda_heads"), 64);
            assert_eq!(int("kda_head_dim"), 128);
            assert_eq!(int("kda_conv"), 4);
            assert_eq!(int("n_heads"), 64, "the sparse MLA layers' heads");
            assert_eq!(int("head_dim"), 256, "the sparse MLA layers' query width");
            match facts.get("kda_layers") {
                Some(sparkflash_model::stack::FactValue::Integers(layers)) => {
                    assert_eq!(layers.len(), 34);
                    assert!(!layers.contains(&3) && layers.contains(&0));
                }
                other => panic!("kda_layers is {other:?}"),
            }
        }
    }
}

/// The base forward reads a checkpoint by its own spelling: GLM's layout gives every tensor a
/// slot in DeepSeek's names, so the forward reads it with no GLM name in its code, and the plan
/// claims each by that slot. DeepSeek's names are the base's, so its layout gives none.
#[test]
fn the_glm_layout_names_every_tensor_by_a_base_slot() {
    let glm = Architecture::from_json(GLM).expect("GLM");
    let names = sparkflash_model::layout::checkpoint_names(&glm).expect("the GLM names");
    let layout = sparkflash_model::layout::matching(&glm)
        .expect("layouts")
        .expect("the GLM layout");
    let tensors = layout.tensors(&glm).expect("the GLM tensors");
    let missing: Vec<&str> = tensors
        .iter()
        .filter(|tensor| tensor.slot.is_none())
        .map(|tensor| tensor.name.as_str())
        .collect();
    assert!(
        missing.is_empty(),
        "GLM tensors without a slot: {missing:?}"
    );
    let dense = tensors
        .iter()
        .filter(|tensor| {
            matches!(
                tensor.dtype,
                sparkflash_model::layout::LayoutDtype::Dense
                    | sparkflash_model::layout::LayoutDtype::Expert
            )
        })
        .count();
    assert_eq!(
        names.len(),
        tensors.len() + dense * sparkflash_model::layout::SCALE_COMPANIONS.len()
    );
    assert_eq!(
        names.get("model.language_model.layers.3.self_attn.q_a_proj.weight_scale_inv"),
        Some(&"layers.3.attn.wq_a.scale".to_owned())
    );
    let mtp = glm.layers.len();
    for (stored, base) in [
        ("lm_head.weight".to_owned(), "head.weight".to_owned()),
        (
            "model.language_model.layers.3.self_attn.kv_b_proj.weight".to_owned(),
            "layers.3.attn.wkv_b.weight".to_owned(),
        ),
        (
            "model.language_model.layers.3.mlp.experts.7.down_proj.weight".to_owned(),
            "layers.3.ffn.experts.7.w2.weight".to_owned(),
        ),
        (
            format!("model.language_model.layers.{mtp}.self_attn.q_a_proj.weight"),
            "mtp.0.attn.wq_a.weight".to_owned(),
        ),
        (
            format!("model.language_model.layers.{mtp}.eh_proj.weight"),
            "mtp.0.eh_proj.weight".to_owned(),
        ),
    ] {
        assert_eq!(names.get(&stored), Some(&base), "{stored}");
    }

    let plan = EnginePlan::from_json(GLM, Target::Sm121, 4, 0).expect("GLM TP4 rank 0");
    {
        for stack in plan.stacks() {
            for block in &stack.blocks {
                for instance in &block.parts {
                    for claim in instance.claims.iter().filter(|claim| claim.slot.is_some()) {
                        assert_eq!(
                            Some(claim.base_name()),
                            names.get(&claim.name).map(String::as_str),
                            "{}",
                            claim.name
                        );
                    }
                }
            }
        }
    }

    let deepseek = Architecture::from_json(DEEPSEEK).expect("DeepSeek");
    assert!(
        sparkflash_model::layout::checkpoint_names(&deepseek)
            .expect("the DeepSeek names")
            .is_empty()
    );
}

/// The Qwen NVFP4 release stores each routed expert's block scale as `weight_scale` and its two
/// per-tensor f32s as `weight_scale_2` and `input_scale`; the base reads them beside the slot as
/// `.scale` and under the stored suffixes, the names its tensor plan gives an NVFP4 weight.
#[test]
fn the_qwen_nvfp4_scale_planes_take_the_base_names() {
    let qwen = Architecture::from_json(QWEN_NVFP4).expect("Qwen NVFP4");
    let names = sparkflash_model::layout::checkpoint_names(&qwen).expect("the Qwen names");
    let layer = qwen
        .layers
        .iter()
        .position(|layer| matches!(layer.ffn, sparkflash_model::architecture::Ffn::Moe(_)))
        .expect("a Qwen MoE layer");
    let stored = format!("model.language_model.layers.{layer}.mlp.experts.5.up_proj");
    let base = format!("layers.{layer}.ffn.experts.5.w3");
    for (suffix, read) in [
        ("weight", "weight"),
        ("weight_scale", "scale"),
        ("weight_scale_2", "weight_scale_2"),
        ("input_scale", "input_scale"),
    ] {
        assert_eq!(
            names.get(&format!("{stored}.{suffix}")),
            Some(&format!("{base}.{read}")),
            "{stored}.{suffix}"
        );
    }
}

/// Qwen3.8's per-layer n-gram embedding (doc 09 P1): the base plans each PLE tensor under the
/// slot the layouts give it, in the stored dtype and shape, and the value table carries the one
/// PLE layer with the release's geometry. Qwen3.6 has none.
#[test]
fn the_qwen_ple_tensors_are_planned_under_their_slots() {
    use sparkflash_model::layout::LayoutDtype;
    use sparkflash_model_deepseek_v41::described;
    use sparkflash_model_deepseek_v41::dtype::DType;
    use sparkflash_model_deepseek_v41::tensor::TensorPlan;
    for (name, text) in [("Qwen NVFP4", QWEN_NVFP4), ("Qwen FP8", QWEN_FP8)] {
        let config = described::from_config(text).expect(name);
        let ple = config.ple.clone().expect("the PLE stack");
        assert_eq!(
            ple.layers,
            vec![1],
            "{name}: ple_layer_ids [2], one-indexed"
        );
        assert_eq!(
            (ple.ngram_size, ple.heads(), ple.embed_dim % ple.heads()),
            (3, 16, 0),
            "{name}: bigram and trigram heads"
        );
        assert_eq!(ple.shards, 128, "{name}: the table's shards");
        // The MTP stage is a grouped-query block the base plans at D; the language stack is
        // what P reads.
        let language = sparkflash_model_deepseek_v41::config::ModelConfig {
            n_mtp_layers: 0,
            ..config.clone()
        };
        let plan = TensorPlan::language_model(&language);
        let architecture = Architecture::from_json(text).expect(name);
        let layout = sparkflash_model::layout::matching(&architecture)
            .expect("layouts")
            .expect("the Qwen layout");
        let tensors: Vec<_> = layout
            .tensors(&architecture)
            .expect("tensors")
            .into_iter()
            .filter(|tensor| tensor.part == sparkflash_model::Part::Ple)
            .collect();
        assert_eq!(tensors.len(), 10 + ple.shards, "{name}: the PLE tensors");
        for tensor in &tensors {
            let slot = tensor.slot.as_deref().unwrap_or_else(|| {
                panic!("{name}: {} names no slot", tensor.name);
            });
            let spec = plan
                .get(slot)
                .unwrap_or_else(|| panic!("{name}: the base plans no {slot}"));
            assert_eq!(spec.shape, tensor.shape, "{name}: {slot}");
            let dtype = match tensor.dtype {
                LayoutDtype::Bf16 => DType::BF16,
                LayoutDtype::I64 => DType::I64,
                LayoutDtype::F8E4M3 => DType::F8E4M3,
                other => panic!("{name}: {slot} is stored {other:?}"),
            };
            assert_eq!(spec.dtype, dtype, "{name}: {slot}");
        }
        let planned = plan.names().filter(|name| name.contains(".ple.")).count();
        assert_eq!(
            planned,
            tensors.len(),
            "{name}: nothing planned beyond the layout"
        );
    }
    assert!(
        described::from_config(QWEN36_FP8)
            .expect("Qwen3.6")
            .ple
            .is_none()
    );
    assert!(
        described::from_config(DEEPSEEK)
            .expect("DeepSeek")
            .ple
            .is_none()
    );
}

/// The host reference and the device forward fill one value table from one description: the
/// host from the config text (sparkflash_model_deepseek_v41::described::from_config), the device
/// from its plan's facts and resolved dense format. Both routes agree, and for the released
/// DeepSeek both are the table the DeepSeek config parser reads.
#[test]
fn the_host_and_the_plan_fill_one_value_table() {
    use sparkflash_model_deepseek_v41::config::ModelConfig;
    use sparkflash_model_deepseek_v41::described;
    let route = |text: &str| {
        let plan = EnginePlan::from_json(text, Target::Sm121, 4, 0).expect("plan");
        described::from_facts(
            plan.model_facts(),
            plan.architecture(),
            plan.stored_format(sparkflash_model::Part::DenseMlp, None),
        )
    };
    let released = ModelConfig::from_json(DEEPSEEK).expect("the DeepSeek parser");
    assert_eq!(described::from_config(DEEPSEEK).expect("host"), released);
    assert_eq!(route(DEEPSEEK).expect("plan"), released);
    let glm = glm_bf16();
    for text in [GLM, glm.as_str()] {
        assert_eq!(
            described::from_config(text).map_err(|error| error.to_string()),
            route(text).map_err(|error| error.to_string()),
        );
    }
}

/// Each arm refuses the wiring it has not built, by name: the host runs GLM's described wiring on
/// its whole-model path, the device's base walk names GLM's absorbed latent and pooled indexer,
/// the released DeepSeek opens on both, and the KDA facts the shared body runs are not named.
#[test]
fn an_arm_refuses_the_wiring_it_does_not_run_by_name() {
    use sparkflash_model_deepseek_v41::described;
    described::host_config(DEEPSEEK).expect("the released DeepSeek opens on the host");
    described::host_config(GLM).expect("GLM's described wiring opens on the host");
    let facts = |text: &str| {
        EnginePlan::from_json(text, Target::Sm121, 1, 0)
            .expect("plan")
            .model_facts()
            .clone()
    };
    described::refuse_unrun_wiring(&facts(DEEPSEEK), "the device", &described::BASE_RUNS)
        .expect("the released DeepSeek's wiring is the base's");
    let refusal = described::refuse_unrun_wiring(&facts(GLM), "the device", &described::BASE_RUNS)
        .expect_err("GLM's stated wiring on the base walk");
    for unrun in [
        "language.mla_attention.form = absorbed",
        "language.sparse_indexer.scores = f32",
        "language.indexer.pool_compress = true",
        "language.draft.indexer_shared = true",
        "language.manifold_hyper_connection.mix_input = f32",
    ] {
        assert!(refusal.contains(unrun), "{unrun}: {refusal}");
    }
    assert!(
        !refusal.contains("kda_scan") && !refusal.contains("router_dtype"),
        "{refusal}"
    );
}

/// Qwen's layouts state the producer's wiring (milestone 5 V1) and the plan carries it: the
/// zero-centred norm, the low-rank hyper form, the gated GQA, the QSA pool, the GDN types, the
/// softmax router with its shared gate, and each release's activation recipe (D127). The base
/// walk runs none of it yet, so it refuses each by name, and the family's zero-centred norm
/// agrees with the stated one.
#[test]
fn the_qwen_layouts_state_the_producers_wiring() {
    use sparkflash_model_deepseek_v41::described;
    for (name, activations, hyper) in [
        ("Qwen NVFP4", "nvfp4_static", true),
        ("Qwen FP8", "dynamic", true),
        ("Qwen3.6 FP8", "dynamic", false),
    ] {
        let document = document(name);
        let plan = plan_for(&document, 1);
        let facts = plan.model_facts();
        let text = |key: &str| facts.get(key).and_then(|value| value.as_text());
        assert_eq!(
            text("language.rms_norm.weight"),
            Some("zero_centred"),
            "{name}"
        );
        assert_eq!(
            text("language.rms_norm.weight_multiply"),
            Some("f32"),
            "{name}"
        );
        assert_eq!(
            text("language.gqa_attention.gate_activation"),
            Some("sigmoid"),
            "{name}"
        );
        assert_eq!(
            text("language.gqa_attention.softmax"),
            Some("f32"),
            "{name}"
        );
        assert_eq!(text("language.gdn_scan.state"), Some("f32"), "{name}");
        assert_eq!(
            text("language.gdn_scan.output_norm_gate"),
            Some("f32"),
            "{name}"
        );
        assert_eq!(text("language.moe.router"), Some("softmax"), "{name}");
        assert_eq!(text("language.moe.shared_gate"), Some("sigmoid"), "{name}");
        assert_eq!(
            text("language.quantize.activations"),
            Some(activations),
            "{name}"
        );
        assert_eq!(
            text("language.hyper_connection.form"),
            hyper.then_some("low_rank"),
            "{name}"
        );
        assert_eq!(
            text("language.sparse_indexer.pool"),
            hyper.then_some("mean"),
            "{name}"
        );
        let architecture = Architecture::from_json(&document.text).expect("the release parses");
        assert!(architecture.zero_centered_norms(), "{name}");
        let refusal = described::refuse_unrun_wiring(facts, "the device", &described::BASE_RUNS)
            .expect_err("Qwen's stated wiring on the base walk");
        for unrun in [
            "language.rms_norm.weight = zero_centred",
            "language.gqa_attention.gate_activation = sigmoid",
            "language.moe.shared_gate = sigmoid",
        ] {
            assert!(refusal.contains(unrun), "{name}: {unrun}: {refusal}");
        }
        assert!(
            refusal.contains(&format!("language.quantize.activations = {activations}")),
            "{name}: {refusal}"
        );
    }
    // The NVFP4 recipe's numbers are the release's: static, four bits, groups of 16.
    let plan = plan_for(&document("Qwen NVFP4"), 1);
    let facts = plan.model_facts();
    assert_eq!(
        facts.get("language.quantize.activation_group"),
        Some(&sparkflash_model::stack::FactValue::Integer(16))
    );
    assert_eq!(
        facts.get("language.quantize.activation_dynamic"),
        Some(&sparkflash_model::stack::FactValue::Bool(false))
    );
}

/// Milestone 5: Qwen's layouts open on the base's value table. A fact only a part Qwen does not
/// plan reads (the query's low rank, the Sinkhorn schedule, YaRN's bounds) carries zero, and its
/// stated null SwiGLU limit is the reference's unclamped zero.
#[test]
fn the_qwen_layouts_open_on_the_base_value_table() {
    use sparkflash_model_deepseek_v41::described;
    for (name, streams) in [
        ("Qwen BF16", 4),
        ("Qwen NVFP4", 4),
        ("Qwen FP8", 4),
        ("Qwen3.6 FP8", 1),
    ] {
        let document = document(name);
        let config = described::from_config(&document.text)
            .unwrap_or_else(|error| panic!("{name} opens on the value table: {error}"));
        assert_eq!(config.q_lora_rank, 0, "{name}: no MLA, no query rank");
        assert_eq!(config.hc_mult, streams, "{name}: the stated stream count");
        assert_eq!(
            (config.hc_sinkhorn_iters, config.hc_eps),
            (0, 0.0),
            "{name}"
        );
        assert_eq!(config.swiglu_limit, 0.0, "{name}: no clamp");
        assert_eq!(
            (config.original_seq_len, config.rope_factor),
            (0, 0.0),
            "{name}: a plain rotation"
        );
        assert!(config.rope_theta > 0.0, "{name}: the stated rotary base");
        // A grouped-query beside Gated DeltaNet stack with no MLA: each kind carries its own
        // geometry, and the two cover every language layer.
        let gqa = config
            .gqa
            .unwrap_or_else(|| panic!("{name}: the grouped-query geometry"));
        assert!(config.gdn.is_some(), "{name}: the Gated DeltaNet geometry");
        let mut layers: Vec<usize> = config
            .gqa_layers
            .iter()
            .chain(&config.gdn_layers)
            .copied()
            .collect();
        layers.sort_unstable();
        assert_eq!(
            layers,
            (0..config.n_layers).collect::<Vec<_>>(),
            "{name}: every layer once"
        );
        assert!(
            gqa.gated && gqa.zero_centred,
            "{name}: gated, zero-centred q/k norms"
        );
        assert!(
            gqa.rotary > 0 && gqa.rotary < gqa.head_dim,
            "{name}: a partial rotary"
        );
        // Qwen3.8's low-rank gated residual collapses each sublayer with its own mix; the BF16
        // checkpoint matches no layout and states no wiring.
        let wiring = config.stated();
        let stated = name != "Qwen BF16" && streams > 1;
        assert_eq!(wiring.low_rank, stated, "{name}: the low-rank residual");
        // Qwen3.6 keeps one plain stream with zero-centred gains: the low-rank mixer's
        // one-stream case (doc 09 H2).
        assert_eq!(
            wiring.plain_residual,
            name == "Qwen3.6 FP8",
            "{name}: the plain residual"
        );
        assert_eq!(wiring.low_rank_mixer(), name != "Qwen BF16", "{name}");
        assert_eq!(wiring.own_mix, stated, "{name}: its own mix");
        // Qwen3.8 states its stream's type on the low-rank residual, and its router and head in
        // the model dtype (doc 09 N3); Qwen3.6's plain residual states none yet.
        assert_eq!(wiring.bf16_stream, stated, "{name}: the BF16 stream");
        assert_eq!(wiring.typed_router, stated, "{name}: the BF16 router");
        assert_eq!(wiring.bf16_logits, stated, "{name}: the BF16 head");
        assert!(!wiring.mean_fold, "{name}");
        // Only the NVFP4 release states the static rule, on every backbone layer's experts.
        let rule = sparkflash_model::format::ActivationRule::Nvfp4Static;
        assert_eq!(
            (0..config.n_layers)
                .filter(|&layer| config.expert_activation_at(layer) == Some(rule))
                .count(),
            if name == "Qwen NVFP4" {
                config.n_layers
            } else {
                0
            },
            "{name}: the static NVFP4 rule"
        );
        assert_eq!(
            wiring.zero_centred,
            name != "Qwen BF16",
            "{name}: the stated zero-centred gains"
        );
        // Every Qwen router is a plain softmax top-k over no selection bias (the architecture's),
        // and the stated layouts gate the shared expert by a sigmoid.
        assert!(wiring.unbiased_router, "{name}: no selection bias");
        assert_eq!(
            wiring.shared_gate,
            name != "Qwen BF16",
            "{name}: the stated shared-expert gate"
        );
        // Qwen3.8's Gated DeltaNet gates its output norm by a sigmoid (`output_gate_type`);
        // Qwen3.6's takes the SiLU of the Qwen3-Next form.
        assert_eq!(
            wiring.gdn_sigmoid_gate,
            streams > 1,
            "{name}: the Gated DeltaNet's output gate"
        );
        // Qwen3.8's grouped-query layers run the QSA indexer over pools of four with the tail
        // (doc 09 Q3); Qwen3.6 attends every position, and the BF16 checkpoint states no pool.
        let pooled = name != "Qwen BF16" && streams > 1;
        assert_eq!(wiring.index_mean_pool, pooled, "{name}: the mean pool");
        if pooled {
            assert_eq!((wiring.index_pool, wiring.index_tail), (4, true), "{name}");
            assert_eq!(config.index_source_layers, config.gqa_layers, "{name}");
            assert_eq!(
                config.index_topk / wiring.index_pool,
                512,
                "{name}: the block budget"
            );
        }
    }
    let glm = described::from_config(GLM).expect("GLM opens");
    assert!(
        !glm.stated().index_mean_pool,
        "GLM's pool is the compressed one"
    );
    assert!(
        !glm.stated().unbiased_router,
        "GLM routes with its noaux bias"
    );
    assert!(!glm.stated().shared_gate, "GLM's shared expert is ungated");
    assert!(!glm.stated().gdn_sigmoid_gate, "GLM has no Gated DeltaNet");
    assert!(!glm.stated().low_rank, "GLM's residual is the manifold one");
    assert!(!glm.stated().plain_residual, "GLM's residual is widened");
    assert!(!glm.stated().zero_centred, "GLM's gains are plain");
}

/// Inkling's block residual takes the base's names (doc 09 R): bank `b` is layer `b + 1`'s
/// attention entry, three query rows on a layer without a window and one on a sliding layer;
/// every layer's FFN entry reads one query; the head reads one before the final norm. Layer 0
/// has no bank, since its entry is the stream itself.
/// Doc 09 A, C: every tensor the base reads at a relative layer is a slot the Inkling layout
/// gives, at the stored shape the base plans: the windowed layer 0's static key/value taps and
/// the full layer 5's tables, tap projections and key/value input norms (its query input takes
/// `attn_norm`), and both layers' output convolutions.
#[test]
fn the_inkling_relative_layers_take_the_base_slots() {
    let architecture = Architecture::from_json(include_str!(
        "../../../models/configs/inkling2_small.hf.json"
    ))
    .expect("Inkling");
    let layout = sparkflash_model::layout::matching(&architecture)
        .expect("layouts")
        .expect("the Inkling layout");
    let tensors = layout.tensors(&architecture).expect("tensors");
    let slot = |name: &str| {
        tensors
            .iter()
            .find(|tensor| tensor.slot.as_deref() == Some(name))
            .map(|tensor| tensor.shape.clone())
    };
    let names = sparkflash_model_deepseek_v41::tensor::RELATIVE_TENSORS;
    let (hidden, heads, kv, kernel, d_rel, extent) = (4608, 48 * 128, 8 * 128, 4, 16, 1024);
    let common = [
        (names.q, vec![heads, hidden]),
        (names.k, vec![kv, hidden]),
        (names.v, vec![kv, hidden]),
        (names.o, vec![hidden, heads]),
        (names.rel, vec![48 * d_rel, hidden]),
        (names.gate, vec![heads, hidden]),
        (names.sink, vec![48, hidden]),
        (names.rel_bank, vec![d_rel, extent]),
        (names.q_clip, vec![48, 128]),
        (names.rel_clip, vec![48, d_rel]),
        (names.out_conv[0], vec![hidden, 1, kernel]),
        (names.out_conv[1], vec![hidden, 1, kernel]),
        ("attn_norm.weight", vec![hidden]),
        ("ffn_norm.weight", vec![hidden]),
    ];
    for layer in [0usize, 5] {
        for (name, shape) in &common {
            assert_eq!(
                slot(&format!("layers.{layer}.{name}")).as_ref(),
                Some(shape),
                "layer {layer} {name}"
            );
        }
    }
    for name in names.conv {
        assert_eq!(slot(&format!("layers.0.{name}")), Some(vec![kv, 1, kernel]));
        assert_eq!(slot(&format!("layers.5.{name}")), None);
    }
    for (taps, proj) in names.conv_taps.into_iter().zip(names.conv_proj) {
        assert_eq!(slot(&format!("layers.5.{taps}")), Some(vec![kernel, kv]));
        assert_eq!(
            slot(&format!("layers.5.{proj}")),
            Some(vec![8 * kernel, hidden])
        );
        assert_eq!(slot(&format!("layers.0.{taps}")), None);
    }
    for norm in names.input_norms {
        assert_eq!(slot(&format!("layers.5.{norm}")), Some(vec![hidden]));
        assert_eq!(slot(&format!("layers.0.{norm}")), None);
    }
}

#[test]
fn the_inkling_block_residual_takes_the_base_slots() {
    let architecture = Architecture::from_json(include_str!(
        "../../../models/configs/inkling2_small.hf.json"
    ))
    .expect("Inkling");
    let layout = sparkflash_model::layout::matching(&architecture)
        .expect("layouts")
        .expect("the Inkling layout");
    let tensors: Vec<_> = layout
        .tensors(&architecture)
        .expect("tensors")
        .into_iter()
        .filter(|tensor| tensor.part == Part::BlockAttentionResidual)
        .collect();
    let layers = architecture.layers.len();
    assert_eq!(tensors.len(), 1 + (layers - 1) + layers);
    let slot = |name: &str| {
        tensors
            .iter()
            .find(|tensor| tensor.slot.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("no tensor takes the slot {name}"))
    };
    assert!(
        tensors
            .iter()
            .all(|tensor| tensor.slot.as_deref() != Some("layers.0.attn_res_query"))
    );
    // The released stream is 4608 wide (the NVFP4 experts' 2304 is packed bytes).
    let hidden = 4608;
    assert_eq!(slot("head_res_query").shape, vec![hidden]);
    for layer in &architecture.layers {
        let ffn = slot(&format!("layers.{}.ffn_res_query", layer.index));
        assert_eq!(ffn.shape, vec![hidden], "layer {}", layer.index);
        if layer.index == 0 {
            continue;
        }
        let bank = slot(&format!("layers.{}.attn_res_query", layer.index));
        assert_eq!(
            bank.name,
            format!("model.llm.attn_res.attn_queries.{}", layer.index - 1)
        );
        let expected = if layer.attention.window.is_some() {
            vec![hidden]
        } else {
            vec![3, hidden]
        };
        assert_eq!(bank.shape, expected, "layer {}", layer.index);
    }
}

/// Doc 09 M: Inkling's target stack opens on the base's value table through the target-only
/// description (its DFlare drafter is D's, refused by name beside the block residual otherwise),
/// with every wiring fact one the host runs: the sigmoid router's shares, no shared expert, the
/// softcaps, the head's cap and cut, the interleaved rows and the embedding norm. Every tensor the
/// base plans for it is a slot or an expert view the layout gives.
#[test]
fn the_inkling_target_opens_on_the_base_value_table() {
    use sparkflash_model_deepseek_v41::described;
    let text = include_str!("../../../models/configs/inkling2_small.hf.json");
    // A config-only parse is refused: the release states its experts' activation rules in its
    // parameter groups (D127), which such a parse does not read.
    let refusal = described::from_config(text).expect_err("the release's unread groups");
    assert!(refusal.contains("hf_quant_config.json"), "{refusal}");
    let mut architecture = Architecture::from_json(text).expect("Inkling");
    let quant: serde_json::Value = serde_json::from_str(include_str!(
        "../../../models/configs/inkling2_small.hf_quant.json"
    ))
    .expect("the quant document");
    architecture
        .apply_quant_config(&quant)
        .expect("the release's groups");
    described::refuse_unrun_wiring(
        &architecture.model_facts(),
        "the host forward",
        &described::HOST_RUNS,
    )
    .expect("the host runs every stated fact");
    // The config alone reads the producer's one method word for the dense class; the release's
    // groups put every dense weight in BF16.
    let config =
        described::target_from_architecture(architecture.clone()).expect("the target stack");
    assert_eq!(
        config.dense_format(),
        sparkflash_model::format::StoredFormat::BF16
    );
    assert_eq!(
        config
            .expert_format_at(39)
            .map(|format| format.tensor_wide()),
        Some(sparkflash_model::format::NvFp4Wide::Outer)
    );
    assert_eq!(
        config.expert_format_at(40),
        Some(sparkflash_model::format::StoredFormat::of(
            sparkflash_model::architecture::WeightFormat::MxFp8Row { block: 32 }
        ))
    );
    assert!(config.vision_enabled() && !config.image_routing_bias());
    assert_eq!(config.n_mtp_layers, 0);
    assert_eq!(config.n_shared_experts, 0);
    assert_eq!(config.score_func, "sigmoid");
    assert!(config.norm_topk_prob);
    assert_eq!(config.swiglu_limit, 0.0);
    assert_eq!(
        config.softcaps,
        Some(sparkflash_model_deepseek_v41::config::ActivationSoftcaps {
            gate: 4.0,
            up: 25.0
        })
    );
    assert_eq!(config.logit_softcap, Some(30.0));
    assert_eq!(
        (config.vocab_size, config.unpadded_vocab),
        (201_024, 200_058)
    );
    let wiring = config.stated();
    assert!(wiring.interleaved_gate_up && wiring.embedding_norm);
    // D128: the stream is BF16 and the norm rounds once (modeling_inkling2.py 105-110, 792).
    assert!(wiring.bf16_stream && wiring.wide_norm_product);
    assert_eq!(config.hc_mult, 1);
    assert!(config.block_residual.is_some() && config.relative.is_some());

    let names = sparkflash_model::layout::checkpoint_names(&architecture).expect("names");
    let views = sparkflash_model::layout::checkpoint_views(&architecture).expect("views");
    let slots: std::collections::BTreeSet<&str> = names
        .values()
        .map(String::as_str)
        .chain(views.keys().map(String::as_str))
        .collect();
    let plan = sparkflash_model_deepseek_v41::tensor::TensorPlan::language_model(&config);
    let missing: Vec<&str> = plan.names().filter(|name| !slots.contains(name)).collect();
    let pattern = |name: &str| {
        name.split('.')
            .map(|piece| {
                if piece.parse::<usize>().is_ok() {
                    "N"
                } else {
                    piece
                }
            })
            .collect::<Vec<_>>()
            .join(".")
    };
    let missing_kinds: std::collections::BTreeSet<String> =
        missing.iter().map(|name| pattern(name)).collect();
    let planned: std::collections::BTreeSet<&str> = plan.names().collect();
    // The tower's slots (`vision.*`) are the layout's too, and the language model's plan holds
    // none of them: the tower plans its own (sparkflash_ops::tower).
    let unplanned: std::collections::BTreeSet<String> = slots
        .iter()
        .filter(|slot| !slot.starts_with("vision.") && !planned.contains(*slot))
        .map(|slot| pattern(slot))
        .collect();
    assert!(
        missing.is_empty() && unplanned.is_empty(),
        "{} planned tensors without a slot: {:?}; slots not planned: {:?}",
        missing.len(),
        missing_kinds,
        unplanned
    );
}

/// Doc 09 Inkling D: the base walk's plan of a checkpoint whose layout keeps the drafter in a file
/// of its own (Inkling's DFlare block in `mtp.safetensors`) is the target stack's alone, so the
/// value table opens beside the block residual; a checkpoint whose drafter is draft stages (the
/// released DeepSeek's MTP) still plans them.
#[test]
fn the_walk_takes_the_patch_frames_from_the_stored_projection() {
    // Inkling's config states the processor's two frames, and its patch projection stores one:
    // [width, 3 x 20 x 20]. The walk reads the shard beside the document, as the scan does, so the
    // plan's patch kernel is the stored one-frame kernel; without a shard the document stands.
    let directory = tempfile::tempdir().expect("a scratch directory");
    let inkling = directory.path().join("config.json");
    std::fs::write(
        &inkling,
        include_str!("../../../models/configs/inkling2_small.hf.json"),
    )
    .expect("write the Inkling config");
    let frames = |plan: &EnginePlan| {
        plan.architecture()
            .vision
            .as_ref()
            .expect("Inkling states a tower")
            .patch_temporal
    };
    let unsharded = EnginePlan::walk_from_path(&inkling, Target::Sm121, 4, 0).expect("the walk");
    assert_eq!(
        frames(&unsharded),
        None,
        "no shard: the config's statement stands"
    );
    let bytes = 4 * 1200 * 2;
    let mut header = format!(
        r#"{{"model.visual.backbone.embeddings.patch_embedding.weight":{{"dtype":"BF16","shape":[4,1200],"data_offsets":[0,{bytes}]}}}}"#
    )
    .into_bytes();
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let mut shard = (header.len() as u64).to_le_bytes().to_vec();
    shard.extend_from_slice(&header);
    shard.resize(shard.len() + bytes, 0);
    std::fs::write(directory.path().join("model.safetensors"), shard).expect("write the shard");
    let stored = EnginePlan::walk_from_path(&inkling, Target::Sm121, 4, 0).expect("the walk");
    assert_eq!(
        frames(&stored),
        Some(1),
        "the stored projection embeds one frame"
    );
    // The serve's boot check (tower and language) judges the stored kernel: the document's two
    // frames name no tower body, the stored one frame names the axial tower's patchify.
    let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
    let served = sparkflash_ops::parts::serving(Target::Sm121);
    let refused = resolver
        .boot_check_serving(&unsharded, &served)
        .expect_err("two frames have no patch body");
    assert!(
        refused
            .iter()
            .all(|error| error.part == Part::VisionPatchEmbed),
        "{refused:?}"
    );
    resolver
        .boot_check_serving(&stored, &served)
        .unwrap_or_else(|errors| panic!("the stored tower boots: {errors:?}"));
}

#[test]
fn the_walk_plans_the_target_beside_a_drafter_in_its_own_file() {
    use sparkflash_model_deepseek_v41::described;
    let directory = tempfile::tempdir().expect("a scratch directory");
    let inkling = directory.path().join("inkling.json");
    std::fs::write(
        &inkling,
        include_str!("../../../models/configs/inkling2_small.hf.json"),
    )
    .expect("write the Inkling config");
    let architecture =
        Architecture::from_json(&std::fs::read_to_string(&inkling).unwrap()).expect("Inkling");
    assert!(architecture.mtp.is_some(), "the release states its drafter");
    assert!(sparkflash_model::layout::drafter_in_own_file(&architecture).expect("the layout"));
    // The release's parameter groups state the experts' activation rules (D127); the plan reads
    // them as a serving path does.
    let mut grouped = architecture.clone();
    let quant: serde_json::Value = serde_json::from_str(include_str!(
        "../../../models/configs/inkling2_small.hf_quant.json"
    ))
    .expect("the quant document");
    grouped
        .apply_quant_config(&quant)
        .expect("the release's groups");
    let grouped = sparkflash_model::layout::walked(grouped).expect("the walked layout");
    let plan = EnginePlan::for_architecture(grouped, Target::Sm121, 4, 0).expect("the walk plans");
    assert!(plan.architecture().mtp.is_none());
    let config = described::from_facts(
        plan.model_facts(),
        plan.architecture(),
        plan.stored_format(Part::DenseMlp, None),
    )
    .expect("the target opens beside the block residual");
    assert_eq!(config.n_mtp_layers, 0);
    let deepseek = directory.path().join("deepseek.json");
    std::fs::write(
        &deepseek,
        include_str!("../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json"),
    )
    .expect("write the DeepSeek config");
    let walk = EnginePlan::walk_from_path(&deepseek, Target::Sm121, 4, 0).expect("DeepSeek");
    let whole = EnginePlan::from_path(&deepseek, Target::Sm121, 4, 0).expect("DeepSeek");
    assert!(walk.architecture().mtp.is_some());
    assert_eq!(walk.architecture(), whole.architecture());
}

#[test]
fn an_unstated_scale_plane_carries_no_split() {
    // GLM's layout states its FP8 weights and not their 128-block scale planes. A plane no claim
    // names states no split, so the resident stage keeps its name's rule (cut with its weight);
    // "whole" here read as a stated split and planned GLM's expert scales whole at TP4.
    let glm = EnginePlan::from_json(GLM, Target::Sm121, 4, 1).expect("GLM TP4");
    let split = |name: &str| {
        glm.tensors()
            .iter()
            .find(|tensor| tensor.base_name() == name)
            .unwrap_or_else(|| panic!("the GLM plan holds {name}"))
            .split
            .clone()
    };
    for (weight, stated) in [
        ("layers.10.ffn.experts.0.w1", "expert_rows"),
        ("layers.10.ffn.experts.0.w2", "expert_columns"),
        ("layers.10.ffn.shared_experts.w1", "rows"),
        ("layers.10.ffn.shared_experts.w2", "columns"),
    ] {
        assert_eq!(split(&format!("{weight}.weight")), stated, "{weight}");
        assert_eq!(
            split(&format!("{weight}.scale")),
            "",
            "{weight}'s scale plane"
        );
    }
}

#[test]
fn the_base_plans_a_non_replicated_stage_on_every_rank() {
    // Qwen clears mtp.replicated (the crate drafts with DFlash at TP>1 and leaves the stage
    // out), but the base runs the stage on every rank (doc 09 D129): its tensor list carries the
    // stage at TP4, each tensor split as the language layer it mirrors, while the boot globals
    // keep the crate's gate until S1.
    let qwen = EnginePlan::from_json(QWEN_NVFP4, Target::Sm121, 4, 1).expect("Qwen TP4");
    assert!(
        qwen.architecture()
            .mtp
            .as_ref()
            .is_some_and(|mtp| !mtp.replicated)
    );
    let tensor = |name: &str| {
        qwen.tensors()
            .iter()
            .find(|tensor| tensor.base_name() == name)
            .unwrap_or_else(|| panic!("the Qwen TP4 plan holds {name}"))
    };
    for tail in [
        "attn.wq.weight",
        "attn.wk.weight",
        "attn.wv.weight",
        "attn.wo.weight",
    ] {
        let stage = tensor(&format!("mtp.0.{tail}"));
        let layer = tensor(&format!("layers.3.{tail}"));
        assert_eq!(stage.split, layer.split, "{tail}");
        assert_eq!(stage.rank_shape, layer.rank_shape, "{tail}");
    }
    for (name, split, rank_shape) in [
        ("mtp.0.ffn.shared_experts.w1.weight", "rows", [160, 2560]),
        ("mtp.0.ffn.shared_experts.w2.weight", "columns", [2560, 160]),
        // Five 128-wide tiles over four ranks: rank 1 holds one.
        ("mtp.0.ffn.experts.0.w1.weight", "tile_rows", [128, 2560]),
        ("mtp.0.ffn.experts.0.w1.scale", "tile_rows", [1, 20]),
        ("mtp.0.ffn.experts.0.w2.weight", "tiles", [2560, 128]),
        ("mtp.0.ffn.experts.0.w2.scale", "tiles", [20, 1]),
        ("mtp.0.h_proj.weight", "whole", [2560, 2560]),
    ] {
        let planned = tensor(name);
        assert_eq!(planned.split, split, "{name}");
        assert_eq!(planned.rank_shape, rank_shape, "{name}");
    }
    assert!(
        qwen.globals()
            .iter()
            .all(|requirement| requirement.part != Part::Mtp),
        "the boot globals keep the crate's gate"
    );
    let served = ArchitectureTensorPlan::served_and_mtp(qwen.architecture(), qwen.tp())
        .expect("the crate's served plan");
    assert_eq!(
        served.role_bytes(Role::Mtp),
        0,
        "the crate's set is unchanged"
    );
}
