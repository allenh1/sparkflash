// Copyright (c) 2026 Hunter L. Allen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The released Inkling-2-Small document parses into the shared architecture.

use sparkflash_model::architecture::{AttentionKind, Ffn, Residual, Score, WeightFormat};
use sparkflash_model::{Architecture, Part};

const CONFIG: &str = include_str!("data/inkling2_config.json");
const QUANT: &str = include_str!("data/inkling2_quant.json");

fn architecture() -> Architecture {
    let mut architecture = Architecture::from_json(CONFIG).expect("the released document parses");
    let quant: serde_json::Value = serde_json::from_str(QUANT).expect("the quant fixture parses");
    architecture
        .apply_quant_config(&quant)
        .expect("the quant document applies");
    architecture
}

#[test]
fn the_released_document_parses_its_hybrid_schedule_and_geometry() {
    let architecture = architecture();
    assert_eq!(architecture.family, "inkling2");
    assert_eq!(architecture.max_position_embeddings, 1_048_576);
    assert_eq!(architecture.hidden_size, 4608);
    assert_eq!(architecture.vocab_size, 201_024);
    assert_eq!(architecture.layers.len(), 48);
    let sliding: Vec<usize> = architecture
        .layers
        .iter()
        .filter(|layer| layer.attention.window == Some(1024))
        .map(|layer| layer.index)
        .collect();
    assert_eq!(sliding.len(), 40);
    assert!(!sliding.contains(&5));
    assert!(!sliding.contains(&47));
    for layer in &architecture.layers {
        assert!(matches!(
            layer.attention.kind,
            AttentionKind::Inkling { kv_heads: 8 }
        ));
        assert_eq!(layer.attention.rope.rotated_dims, 0);
        assert!(matches!(layer.residual, Residual::BlockAttention));
        let Ffn::Moe(moe) = &layer.ffn else {
            panic!("layer {} is not MoE", layer.index);
        };
        assert_eq!(moe.routed_experts, 384);
        assert_eq!(moe.active_experts, 8);
        assert_eq!(moe.intermediate, 2304);
        assert_eq!(moe.shared_experts, 0);
        assert_eq!(moe.score, Score::Sigmoid);
        assert_eq!(moe.routed_scaling, 8.0);
        assert!(moe.selection_bias);
    }
    let inkling = architecture.inkling.as_ref().expect("Inkling geometry");
    assert_eq!(inkling.d_rel, 16);
    assert_eq!(inkling.rel_extent, 1024);
    assert_eq!(inkling.short_conv, 4);
    assert_eq!(inkling.unpadded_vocab_size, 200_058);
    assert_eq!(inkling.final_logit_softcap, Some(30.0));
    assert_eq!(inkling.softcaps.gate, 4.0);
    assert_eq!(inkling.softcaps.up, 25.0);
    assert_eq!(
        inkling.layer_expert_formats[0],
        WeightFormat::NvFp4 {
            group_size: 16,
            wide: sparkflash_model::format::NvFp4Wide::Outer
        }
    );
    assert_eq!(
        inkling.layer_expert_formats[40],
        WeightFormat::MxFp8Row { block: 32 }
    );
    // The groups' activation rules are read as values (D127: activations follow the release's recipe), one a layer the groups name.
    use sparkflash_model::format::ActivationRule;
    assert_eq!(
        inkling.layer_expert_activations[0],
        Some(ActivationRule::Nvfp4FourOverSix)
    );
    assert_eq!(
        inkling.layer_expert_activations[40],
        Some(ActivationRule::Mxfp8)
    );
    assert_eq!(inkling.layer_expert_activations.len(), 48);
}

/// A group whose activation rule is not one the experts run is refused by its keys, not run wide.
#[test]
fn an_activation_rule_the_experts_do_not_run_is_refused() {
    let mut architecture = Architecture::from_json(CONFIG).expect("the released document parses");
    let mut quant: serde_json::Value =
        serde_json::from_str(QUANT).expect("the quant fixture parses");
    quant["model"]["parameter_groups"][1]["required_activation_quantization"]["scale_selection_rule"] =
        "amax".into();
    let refusal = architecture
        .apply_quant_config(&quant)
        .expect_err("an unknown rule is refused");
    assert!(
        refusal
            .to_string()
            .contains("no activation rule the experts run"),
        "{refusal}"
    );
}

#[test]
fn the_cache_plan_charges_sliding_layers_once_and_full_layers_per_token() {
    let architecture = architecture();
    let plan = architecture.kv_plan(4, false).expect("the cache plan");
    // 8 full layers x 2 KV heads per rank x 128 values x 2 (K and V) x 2 bytes.
    assert_eq!(plan.per_token(), 8 * 2 * 128 * 2 * 2);
    // 40 sliding layers x 1023 retained positions at the same per-position width.
    assert_eq!(plan.fixed(), 40 * 1023 * 2 * 128 * 2 * 2);
}

#[test]
fn the_part_set_names_every_new_inkling_mechanism() {
    let parts = architecture().parts();
    for part in [
        // Inkling's text attention is the relative form; GqaAttention is another arm's body.
        Part::RelativeAttention,
        Part::ShortConv,
        Part::BlockAttentionResidual,
        Part::SoftcappedActivation,
        Part::Moe,
        Part::VisionPatchEmbed,
        Part::VisionPosition,
        Part::VisionNorm,
        Part::VisionAttention,
        Part::VisionMlp,
        Part::VisionMerger,
        Part::Mtp,
    ] {
        assert!(parts.contains(part), "{part} is missing");
    }
}

/// The stacked experts answer to the base's per-expert names: each expert's slot reads its own
/// run of the stacked tensor, the one-value denominators answer whole to every expert, and the
/// NVFP4 and MXFP8 layers stack under the same slots (doc 09 M). The u8 tensors are read as the
/// class their bytes are (`reads_as`): the NVFP4 weights as packed E2M1 pairs, the MXFP8 row
/// scales as E8M0 exponents.
#[test]
fn the_stacked_experts_read_as_one_tensor_an_expert() {
    use sparkflash_weights::safetensors::StoredView;
    let architecture = architecture();
    let views = sparkflash_model::layout::checkpoint_views(&architecture).expect("the views");
    // 40 NVFP4 layers with four tensors a projection, 8 MXFP8 layers with two.
    assert_eq!(views.len(), 384 * (40 * 8 + 8 * 4));
    let slice = |stored: &str, index: usize| StoredView::Slice {
        stored: stored.to_owned(),
        index,
        count: 384,
    };
    let reads = |view: StoredView, dtype: &str| StoredView::Reads {
        view: Box::new(view),
        dtype: dtype.to_owned(),
    };
    assert_eq!(
        views["layers.0.ffn.experts.5.w13.weight"],
        reads(slice("model.llm.layers.0.mlp.experts.w13_weight", 5), "I8")
    );
    assert_eq!(
        views["layers.40.ffn.experts.5.w13.weight"],
        slice("model.llm.layers.40.mlp.experts.w13_weight", 5),
        "an MXFP8 weight is stored as its own class"
    );
    assert_eq!(
        views["layers.39.ffn.experts.383.w2.weight_amax"],
        slice("model.llm.layers.39.mlp.experts.w2_weight_amax", 383)
    );
    assert_eq!(
        views["layers.7.ffn.experts.2.w13.weight_outer_scale_denominator"],
        StoredView::Whole {
            stored: "model.llm.layers.7.mlp.experts.w13_weight_outer_scale_denominator".to_owned()
        }
    );
    assert_eq!(
        views["layers.45.ffn.experts.3.w2.scale"],
        reads(
            slice("model.llm.layers.45.mlp.experts.w2_weight_scale", 3),
            "F8_E8M0"
        )
    );
    assert_eq!(
        views["layers.39.ffn.experts.3.w2.scale"],
        slice("model.llm.layers.39.mlp.experts.w2_weight_scale", 3),
        "an NVFP4 block scale is stored as E4M3"
    );
    assert!(!views.contains_key("layers.45.ffn.experts.3.w2.weight_amax"));
    let names = sparkflash_model::layout::checkpoint_names(&architecture).expect("the names");
    for (stored, slot) in [
        ("model.llm.embed.weight", "embed.weight"),
        ("model.llm.embed_norm.weight", "embed_norm.weight"),
        ("model.llm.norm.weight", "norm.weight"),
        ("model.llm.unembed.weight", "head.weight"),
        (
            "model.llm.layers.3.mlp.gate.weight",
            "layers.3.ffn.gate.weight",
        ),
        ("model.llm.layers.3.mlp.gate.bias", "layers.3.ffn.gate.bias"),
    ] {
        assert_eq!(
            names.get(stored).map(String::as_str),
            Some(slot),
            "{stored}"
        );
    }
    assert!(
        names.keys().all(|stored| !stored.contains(".mlp.experts.")),
        "a stacked tensor is a view, never a one-to-one name"
    );
}
