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

//! Checks over synthetic checkpoints of families no release names: each reads through the layout
//! derived from its own headers and opens on the base's plan, and two diagnostics trace a
//! checkpoint on disk through the host reference. The base's served parity against the host
//! reference over the same fixtures is `tests/base_parity.rs` (doc 11 C3b, D206: the served parity gate's 0.05-nat near tie).

use std::sync::Arc;

use serde_json::Value;
use sparkflash_model::{Architecture, Capabilities, ModelDescriptor};
use sparkflash_weights::dtype::DType;
use sparkflash_weights::weights::WeightSource;

use super::dynamic_host::DynamicHostBackend;

// The same fixture file is a module of the crate's tests and of `onboard`'s; the lint counts the
// loads, and one file read as two modules is intended here.
#[allow(clippy::duplicate_mod)]
#[path = "../../tests/support/dense_fixtures.rs"]
mod fixtures;
use fixtures::*;

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as u32
}

/// Every fixture's checkpoint, read through the layout derived from its own headers (doc 09
/// a layout derived from the shared naming, D137): each row the layout plans is a stored tensor of the shape it states, and every stored
/// tensor is planned.
#[test]
fn every_fixture_reads_through_its_derived_layout() {
    for fixture in derived_fixtures() {
        let source = fixture.source();
        let architecture =
            Architecture::from_json(&fixture.config.to_string()).expect("the fixture parses");
        let family = architecture.family.clone();
        let text =
            sparkflash_ops::derived_layout::register(&architecture, &fixture.config, &source)
                .unwrap_or_else(|error| panic!("{family}: the derivation refuses: {error}"))
                .unwrap_or_else(|| panic!("{family}: a shipped layout matches a fixture"));
        let (described, _) = Architecture::from_value_with_coverage(&fixture.config)
            .unwrap_or_else(|error| {
                panic!("{family}: the derived layout does not apply: {error}\n{text}")
            });
        let tensors = sparkflash_model::layout::described_tensors(&described)
            .unwrap_or_else(|error| panic!("{family}: {error}\n{text}"))
            .unwrap_or_else(|| panic!("{family}: the derived layout does not match"));
        let mut planned = std::collections::BTreeSet::new();
        for tensor in &tensors {
            let spec = source.spec(&tensor.name).unwrap_or_else(|_| {
                panic!(
                    "{family}: the layout plans {} the checkpoint lacks",
                    tensor.name
                )
            });
            assert_eq!(
                spec.shape, tensor.shape,
                "{family}: {} shape\n{text}",
                tensor.name
            );
            planned.insert(tensor.name.clone());
        }
        for name in source.names() {
            assert!(
                planned.contains(&name),
                "{family}: {name} is stored and not planned\n{text}"
            );
        }
    }
}

/// Every derived stack states only wiring the device's stated walk runs: an FP8 tile release's
/// `quantize.activations = dynamic` is the stated stream's tile, which the base's
/// open refused before the run list named it.
#[test]
fn every_derived_stack_opens_on_the_stated_device_runs() {
    use sparkflash_engine::described;
    for fixture in derived_fixtures() {
        let source = fixture.source();
        let architecture =
            Architecture::from_json(&fixture.config.to_string()).expect("the fixture parses");
        let family = architecture.family.clone();
        sparkflash_ops::derived_layout::register(&architecture, &fixture.config, &source)
            .unwrap_or_else(|error| panic!("{family}: the derivation refuses: {error}"))
            .unwrap_or_else(|| panic!("{family}: a shipped layout matches a fixture"));
        let (described, _) = Architecture::from_value_with_coverage(&fixture.config)
            .unwrap_or_else(|error| panic!("{family}: the derived layout: {error}"));
        described::refuse_unrun_wiring(
            &described.model_facts(),
            "the device",
            &described::host_typed_runs(),
        )
        .unwrap_or_else(|error| panic!("{family}: {error}"));
    }
}

/// A derived FP8 release's shared expert reads its tile scales in the dtype their plane is
/// stored in: the base's shared-expert gather refuses a plane the plan states otherwise, which
/// the derived FP8 releases' BF16 planes met before the shared expert's format read them.
#[test]
fn a_derived_shared_expert_states_its_stored_scale_dtype() {
    use sparkflash_model::format::ScaleValues;
    let mut checked = 0;
    for fixture in derived_fixtures() {
        let source = fixture.source();
        let architecture =
            Architecture::from_json(&fixture.config.to_string()).expect("the fixture parses");
        let family = architecture.family.clone();
        sparkflash_ops::derived_layout::register(&architecture, &fixture.config, &source)
            .unwrap_or_else(|error| panic!("{family}: the derivation refuses: {error}"))
            .unwrap_or_else(|| panic!("{family}: a shipped layout matches a fixture"));
        let plan = sparkflash_ops::EnginePlan::for_architecture(
            architecture,
            sparkflash_model::Target::Sm121,
            1,
            0,
        )
        .unwrap_or_else(|error| panic!("{family}: the plan: {error}"));
        for (name, (spec, _)) in &source.0 {
            let Some(rest) = name.strip_prefix("model.layers.") else {
                continue;
            };
            if !name.ends_with("shared_experts.gate_proj.weight_scale_inv") {
                continue;
            }
            let layer: usize = rest
                .split('.')
                .next()
                .and_then(|index| index.parse().ok())
                .expect("a layer index");
            let stored = match spec.dtype {
                DType::BF16 => ScaleValues::Bf16,
                DType::F32 => ScaleValues::F32,
                other => panic!("{family}: {name} is stored as {other:?}"),
            };
            let format = plan
                .shared_expert_format(layer)
                .unwrap_or_else(|| panic!("{family}: layer {layer} states no shared expert"));
            assert_eq!(format.scale_values(), stored, "{family}: {name}");
            checked += 1;
        }
    }
    assert!(
        checked > 0,
        "a derived fixture carries an FP8 shared expert"
    );
}

/// A derived checkpoint that states no tower serves text only: the base opens no tower for it,
/// whatever cubins are staged, where it once bound the released tower and failed at its first
/// weight (`vision.patch_embed.proj.weight`, window m5qs34).
#[test]
fn a_derived_checkpoint_without_a_tower_serves_text_only() {
    let mut checked = 0;
    for fixture in derived_fixtures() {
        if fixture.config.get("vision_config").is_some() {
            continue;
        }
        let source = fixture.source();
        let architecture =
            Architecture::from_json(&fixture.config.to_string()).expect("the fixture parses");
        let family = architecture.family.clone();
        sparkflash_ops::derived_layout::register(&architecture, &fixture.config, &source)
            .unwrap_or_else(|error| panic!("{family}: the derivation refuses: {error}"))
            .unwrap_or_else(|| panic!("{family}: a shipped layout matches a fixture"));
        let plan = sparkflash_ops::EnginePlan::for_architecture(
            architecture,
            sparkflash_model::Target::Sm121,
            1,
            0,
        )
        .unwrap_or_else(|error| panic!("{family}: the plan: {error}"));
        let refusal = crate::device_link::tower_refusal(&plan)
            .unwrap_or_else(|| panic!("{family}: a towerless checkpoint opens a tower"));
        assert!(refusal.contains("no vision tower"), "{family}: {refusal}");
        checked += 1;
    }
    assert!(checked > 0, "a derived fixture states no tower");
}

/// A checkpoint that stores a vision tower and a draft stage beside the decoder (AEON's
/// Qwen3.6-27B, window c2g) derives a row for each, stored but unloaded, which the shard plan
/// leaves outside ([sparkflash_device::resident::layout_class]); a name in neither is refused by
/// name rather than met at the plan's first read.
#[test]
fn a_derived_layout_states_the_tensors_beside_the_decoder_unloaded() {
    let fixture = plain();
    let hidden = fixture.value("hidden_size");
    let mut source = fixture.source();
    source.push("model.visual.blocks.0.attn.proj.bias", &[8], 0.0, 1.0);
    source.push("mtp.fc.weight", &[hidden, 2 * hidden], 0.0, 1.0);
    let architecture =
        Architecture::from_json(&fixture.config.to_string()).expect("the fixture parses");
    let text = sparkflash_ops::derived_layout::derive(&architecture, &fixture.config, &source)
        .expect("the derivation");
    sparkflash_model::layout::Layout::parse("derived", &text).expect("it parses");
    for (name, stack) in [
        ("model.visual.blocks.0.attn.proj.bias", "vision"),
        ("mtp.fc.weight", "draft"),
    ] {
        let row = text
            .split("\n[[tensor]]\n")
            .find(|row| row.starts_with(&format!("name = \"{name}\"\n")))
            .unwrap_or_else(|| panic!("no row for {name}:\n{text}"));
        assert!(row.contains("\nunloaded = "), "{name} is loaded:\n{row}");
        assert!(row.contains(&format!("\nstack = \"{stack}\"")), "{row}");
    }
    source.push("model.unheard.weight", &[4], 0.0, 1.0);
    let refusal = sparkflash_ops::derived_layout::derive(&architecture, &fixture.config, &source)
        .expect_err("an unknown name is refused");
    assert!(refusal.contains("model.unheard.weight"), "{refusal}");
}

/// Two 64-row key/value heads share one 128-row FP8 scale block: the derived plane states its
/// block, and the layout carries the heads' rows, so a rank reads the block its heads fall in
///.
#[test]
fn a_derived_key_value_scale_plane_states_its_block() {
    let fixture = hybrid_fp8_routed();
    let source = fixture.source();
    let architecture =
        Architecture::from_json(&fixture.config.to_string()).expect("the fixture parses");
    sparkflash_ops::derived_layout::register(&architecture, &fixture.config, &source)
        .expect("the derivation")
        .expect("a derived layout");
    let (described, _) =
        Architecture::from_value_with_coverage(&fixture.config).expect("the derived layout");
    let tensors = sparkflash_model::layout::described_tensors(&described)
        .expect("the tensors")
        .expect("a match");
    let planes: Vec<_> = tensors
        .iter()
        .filter(|tensor| tensor.split == sparkflash_model::TensorSplit::KvRows)
        .filter(|tensor| tensor.name.ends_with("_scale_inv"))
        .collect();
    assert!(!planes.is_empty(), "no key/value scale plane");
    for plane in planes {
        assert_eq!(plane.shape[0], 1, "{}", plane.name);
        assert_eq!(plane.tile, Some(128), "{}", plane.name);
        assert_eq!(plane.kv_heads, Some(2), "{}", plane.name);
        assert_eq!(plane.kv_head_rows, Some(64), "{}", plane.name);
    }
}

#[test]
fn every_fixture_opens_on_the_base_at_worlds_one_and_two() {
    let root = tempfile::tempdir().expect("a temporary directory");
    let mut refused = Vec::new();
    for fixture in derived_fixtures() {
        let architecture =
            Architecture::from_json(&fixture.config.to_string()).expect("the fixture parses");
        let directory = root.path().join(&architecture.family);
        let text = write_fixture(&fixture, &directory);
        for world in [1, 2] {
            match super::dynamic::opens_on_base(&directory, &text, &architecture, world, 0) {
                Ok(()) => {}
                // A fixture whose heads do not tile over the world cannot be held at it: the
                // tensor plan names the split it cannot make. The crate replicated heads; the
                // base does not yet (doc 09 section 9), so such a fixture is held at world 1
                // only and the refusal is the named one, never a silently empty plan.
                Err(reason) if world > 1 && reason.contains("the tensor plan") => {}
                Err(reason) => {
                    refused.push(format!(
                        "{} at world {world}: {reason}",
                        architecture.family
                    ));
                }
            }
        }
    }
    assert!(
        refused.is_empty(),
        "the base refuses:\n{}",
        refused.join("\n")
    );
}

/// A diagnostic, not a gate: the host reference's residual after every layer for one prompt of a
/// checkpoint on disk, written as `<out>/L<layer>-stream.bin` (`[positions][hidden]` f32) and
/// `<out>/logits.bin` (the last position's), to hold a device's `SPARKFLASH_ROWS_DUMP` against.
/// `SPARKFLASH_HOST_TRACE=<checkpoint>:<out>:<id,id,...>`.
#[test]
#[ignore = "a diagnostic over a checkpoint on disk"]
fn host_trace_of_a_checkpoint_on_disk() {
    let spec = std::env::var("SPARKFLASH_HOST_TRACE").expect("SPARKFLASH_HOST_TRACE");
    let mut parts = spec.splitn(3, ':');
    let (directory, out, ids) = (
        std::path::PathBuf::from(parts.next().expect("a checkpoint")),
        std::path::PathBuf::from(parts.next().expect("an output directory")),
        parts.next().expect("prompt ids"),
    );
    let ids: Vec<u32> = ids
        .split(',')
        .map(|id| id.trim().parse().expect("an id"))
        .collect();
    let architecture = Architecture::from_checkpoint_dir(&directory).expect("the architecture");
    let context = architecture.max_position_embeddings;
    let descriptor = ModelDescriptor::from_architecture(
        architecture.family.clone(),
        &architecture,
        context,
        Capabilities::ALL,
    );
    let source =
        sparkflash_weights::safetensors::open_checkpoint(&directory).expect("the checkpoint");
    let host = DynamicHostBackend::open(
        descriptor,
        Arc::new(architecture),
        Arc::new(source),
        context,
    )
    .expect("the host reference opens");
    let mut host = host.host_session().expect("a host session");
    host.trace(true);
    let mut logits = Vec::new();
    for id in &ids {
        logits = host.forward(*id).expect("the host forward");
    }
    std::fs::create_dir_all(&out).expect("the output directory");
    let le = |values: &[f32]| {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    for (layer, rows) in host.take_trace().iter().enumerate() {
        std::fs::write(out.join(format!("L{layer:02}-stream.bin")), le(rows)).expect("a layer");
    }
    std::fs::write(out.join("logits.bin"), le(&logits)).expect("the logits");
    eprintln!("host trace: {} ids, argmax {}", ids.len(), argmax(&logits));
}

#[test]
#[ignore = "a diagnostic over a checkpoint on disk"]
fn plan_of_a_checkpoint_on_disk() {
    let directory = std::path::PathBuf::from(std::env::var("SPARKFLASH_PLAN_PROBE").expect("dir"));
    let architecture = Architecture::from_checkpoint_dir(&directory).expect("the architecture");
    let config: Value =
        serde_json::from_str(&std::fs::read_to_string(directory.join("config.json")).unwrap())
            .unwrap();
    let source = sparkflash_weights::safetensors::open_checkpoint(&directory).expect("checkpoint");
    sparkflash_ops::derived_layout::register(&architecture, &config, &source)
        .expect("the derivation")
        .expect("derived");
    for world in [1, 4] {
        let plan = sparkflash_ops::EnginePlan::for_architecture(
            architecture.clone(),
            sparkflash_model::Target::Sm121,
            world,
            0,
        )
        .expect("the plan");
        for execution in plan.layers().iter().take(2) {
            for requirement in &execution.requirements {
                if requirement.part == sparkflash_model::Part::Moe {
                    eprintln!(
                        "world {world} layer {}: {:?}",
                        execution.index, requirement.geometry
                    );
                }
            }
        }
    }
}
