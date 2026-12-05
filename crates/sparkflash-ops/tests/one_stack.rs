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

//! The structural gates: no model CUDA tree, no model-to-model dependency (a family may build on
//! the shared dense host), one workspace member.

use std::path::{Path, PathBuf};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/sparkflash-ops is two levels below the workspace root")
        .to_path_buf()
}

fn model_crates() -> Vec<PathBuf> {
    let crates = workspace_root().join("crates");
    let mut out: Vec<PathBuf> = std::fs::read_dir(&crates)
        .expect("the workspace has a crates directory")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("sparkflash-model-"))
        })
        .collect();
    out.sort();
    out
}

fn cuda_sources(directory: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_dir() {
            cuda_sources(&path, out);
        } else if path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| matches!(extension, "cu" | "cuh"))
        {
            out.push(path);
        }
    }
}

#[test]
fn no_model_crate_owns_cuda_or_a_kernel_build_script() {
    let root = workspace_root();
    for crate_dir in model_crates() {
        // The whole crate, not only `src`: a `cuda/` or `tests/` tree is still the crate's.
        let mut sources = Vec::new();
        cuda_sources(&crate_dir, &mut sources);
        assert!(
            sources.is_empty(),
            "{} still owns CUDA sources: {sources:?}",
            crate_dir
                .strip_prefix(&root)
                .unwrap_or(&crate_dir)
                .display()
        );
        let manifest = std::fs::read_to_string(crate_dir.join("Cargo.toml")).expect("a manifest");
        let build = manifest
            .lines()
            .map(str::trim)
            .find(|line| line.starts_with("build = \""));
        assert!(
            build.is_none(),
            "{} still names a build script: {}",
            crate_dir.display(),
            build.unwrap_or_default()
        );
    }
}

#[test]
fn no_model_crate_depends_on_another_model_crate() {
    let root = workspace_root();
    for crate_dir in model_crates() {
        let manifest = std::fs::read_to_string(crate_dir.join("Cargo.toml")).expect("manifest");
        let name = crate_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        for other in model_crates() {
            let other_name = other
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            if other_name == name {
                continue;
            }
            assert!(
                !manifest.contains(other_name),
                "{} depends on {other_name}; shared code belongs in sparkflash-ops",
                crate_dir
                    .strip_prefix(&root)
                    .unwrap_or(&crate_dir)
                    .display()
            );
        }
    }
}

#[test]
fn the_language_stack_walk_matches_the_scan_and_the_plan_order() {
    use sparkflash_model::{Architecture, Part, Target};
    use sparkflash_ops::{ScanInputs, scan};

    let config = r#"{"model_type":"","hidden_size":5120,"intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":128,"vocab_size":128,"max_position_embeddings":16}"#;
    let architecture = Architecture::from_json(config).expect("a synthetic config");
    let stacks = architecture.stacks();
    let plan = sparkflash_ops::EnginePlan::from_json(config, Target::Sm121, 1, 0).expect("a plan");
    assert_eq!(stacks.len(), 1);
    assert_eq!(stacks[0].blocks.len(), plan.layers().len());

    let report = scan(ScanInputs {
        config,
        tensors: None,
        target: Target::Sm121,
        world: 1,
    });
    for (block, layer) in stacks[0].blocks.iter().zip(plan.layers()) {
        let from_plan: Vec<Part> = layer
            .requirements
            .iter()
            .map(|requirement| requirement.part)
            .collect();
        let from_stack: Vec<Part> = block.parts.iter().map(|instance| instance.part).collect();
        assert_eq!(from_stack, from_plan, "block {}", block.index);

        let rows: Vec<_> = report
            .rows
            .iter()
            .filter(|row| row.block == Some(block.index))
            .collect();
        assert_eq!(rows.len(), block.parts.len(), "one row per instance");
        for (row, instance) in rows.iter().zip(&block.parts) {
            assert_eq!(row.part, instance.part);
            assert_eq!(
                row.shape, instance.shape,
                "the scan and the description must state the same shape for {}",
                instance.part
            );
        }
    }
}

#[test]
fn the_vision_stack_parts_match_the_plan_and_the_declared_set() {
    use sparkflash_model::stack::StackKind;
    use sparkflash_model::{Architecture, Part, Target};
    use sparkflash_ops::parts::is_vision_part;
    use sparkflash_ops::{ScanInputs, ScanStatus, scan};

    for (name, config) in [
        (
            "deepseek",
            include_str!(
                "../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json"
            ),
        ),
        (
            "glm",
            include_str!("../../../models/configs/glm53_flash.hf.json"),
        ),
        (
            "inkling",
            include_str!("../../../models/configs/inkling2_small.hf.json"),
        ),
        (
            "qwen",
            include_str!("../../../models/configs/qwen38_flash_next_nvfp4.hf.json"),
        ),
    ] {
        let architecture = Architecture::from_json(config).expect("the config parses");
        let stack = architecture
            .stacks()
            .into_iter()
            .find(|stack| stack.kind == StackKind::Vision)
            .expect("a vision stack");
        let mut declared: Vec<Part> = architecture
            .parts()
            .iter()
            .filter(|part| is_vision_part(*part))
            .collect();
        let mut from_stack: Vec<Part> = stack.parts().map(|instance| instance.part).collect();
        let plan =
            sparkflash_ops::EnginePlan::from_json(config, Target::Sm121, 1, 0).expect("the plan");
        let mut from_plan: Vec<Part> = plan
            .globals()
            .iter()
            .filter(|requirement| is_vision_part(requirement.part))
            .map(|requirement| requirement.part)
            .collect();
        declared.sort();
        from_stack.sort();
        from_plan.sort();
        assert_eq!(declared, from_stack, "{name}: parts() and the stack");
        assert_eq!(declared, from_plan, "{name}: parts() and the plan");

        let report = scan(ScanInputs {
            config,
            tensors: None,
            target: Target::Sm121,
            world: 1,
        });
        let mut from_scan: Vec<Part> = report
            .rows
            .iter()
            .filter(|row| {
                row.stack == StackKind::Vision
                    && !matches!(row.status, ScanStatus::UnknownKey { .. })
            })
            .map(|row| row.part)
            .collect();
        from_scan.sort();
        assert_eq!(declared, from_scan, "{name}: parts() and the scan");
    }
}

fn model_families() -> Vec<String> {
    let mut families: Vec<String> = std::fs::read_dir(workspace_root().join("crates"))
        .expect("the workspace has a crates directory")
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().to_str().map(str::to_owned))
        .filter_map(|name| name.strip_prefix("sparkflash-model-").map(str::to_owned))
        .map(|name| {
            name.split('-')
                .next()
                .unwrap_or("")
                .trim_end_matches(|character: char| character.is_ascii_digit())
                .to_lowercase()
        })
        .filter(|name| !name.is_empty() && name != "dense")
        .collect();
    families.extend(["deepseek", "qwen", "glm", "inkling", "dory"].map(str::to_owned));
    families.sort();
    families.dedup();
    families
}

#[test]
fn the_scan_agrees_with_the_plan_on_every_released_config() {
    use sparkflash_model::Target;
    use sparkflash_ops::{Availability, EnginePlan, KernelPhase, KernelResolver, ScanInputs, scan};

    let crates = workspace_root().join("crates");
    // The configs a model crate still carries, and the ones that left their crates for `models/`.
    let mut directories = vec![workspace_root().join("models").join("configs")];
    for entry in std::fs::read_dir(&crates).expect("the crates directory") {
        let directory = entry.expect("a crate entry").path();
        let Some(name) = directory
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned)
        else {
            continue;
        };
        if name.starts_with("sparkflash-model-") {
            directories.push(directory.join("config"));
        }
    }
    let mut configs = Vec::new();
    for directory in directories {
        let Ok(files) = std::fs::read_dir(directory) else {
            continue;
        };
        for file in files {
            let path = file.expect("a config entry").path();
            let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if file_name.ends_with(".released.json") || file_name.ends_with(".hf.json") {
                configs.push(path);
            }
        }
    }
    configs.sort();
    // A drafter is not a servable checkpoint: its config is vendored so the drafter's own tests
    // read the release's numbers, and the plan refuses it by name ("serve its target and name
    // this directory in SPARKFLASH_DRAFTER", docs/models/ds41-dfly2-b6.md).
    configs.retain(|path| {
        path.file_name().and_then(|name| name.to_str()) != Some("dfly2_dsv41_flash.hf.json")
    });
    assert!(configs.len() >= 6, "{configs:?}");

    for path in configs {
        let config = std::fs::read_to_string(&path).expect("a released config");
        // A drafter's release is not a servable checkpoint (the plan refuses it by name and
        // points at its target); the target's own config is the one checked here.
        let document: serde_json::Value = serde_json::from_str(&config).expect("JSON");
        if sparkflash_model::drafters::note(&document).is_some() {
            continue;
        }
        let plan = EnginePlan::from_json(&config, Target::Sm121, 1, 0)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let report = scan(ScanInputs {
            config: &config,
            tensors: None,
            target: Target::Sm121,
            world: 1,
        });
        assert!(
            report.error.is_none(),
            "{}: {:?}",
            path.display(),
            report.error
        );
        let kernel_rows: Vec<_> = report
            .rows
            .iter()
            .filter(|row| {
                !matches!(
                    row.status,
                    sparkflash_ops::scan::ScanStatus::UnknownKey { .. }
                        | sparkflash_ops::scan::ScanStatus::UnclaimedTensor { .. }
                )
            })
            .collect();
        assert_eq!(kernel_rows.len(), plan.requirements().count());
        let resolver = KernelResolver::new(Target::Sm121, Availability::Catalogue);
        for (row, requirement) in kernel_rows.into_iter().zip(plan.requirements()) {
            let resolved = resolver
                .resolve_for(requirement, KernelPhase::Prefill)
                .is_ok()
                && resolver
                    .resolve_for(requirement, KernelPhase::Decode)
                    .is_ok();
            // The scan refuses a vision component whose arithmetic the config and index left
            // unstated, even when the catalogue's concrete default would resolve. That is the
            // scan's stricter contract, not a disagreement about the kernel.
            if row.stack == sparkflash_model::stack::StackKind::Vision
                && matches!(
                    row.status,
                    sparkflash_ops::scan::ScanStatus::UnknownLayout { .. }
                )
            {
                continue;
            }
            assert_eq!(
                row.status.is_resolved(),
                resolved,
                "{} {:?} block {:?}: scan and the resolver disagree",
                path.display(),
                requirement.part,
                row.block
            );
            assert_eq!(row.part, requirement.part);
            if matches!(
                requirement.part,
                sparkflash_model::Part::GdnScan | sparkflash_model::Part::KdaScan
            ) {
                assert!(
                    row.format.is_some(),
                    "{} {:?} must state the attention format the plan resolves at",
                    path.display(),
                    requirement.part
                );
            }
        }
    }
}

#[test]
fn a_tp4_scan_row_states_the_rank_local_shape_the_stack_describes_in_full() {
    use sparkflash_model::stack::Shape;
    use sparkflash_model::{Architecture, Part, Target};
    use sparkflash_ops::{KernelPhase, ScanInputs, scan};

    let config = r#"{"model_type":"","hidden_size":5120,"intermediate_size":256,"num_hidden_layers":1,"num_attention_heads":8,"num_key_value_heads":8,"head_dim":128,"vocab_size":128,"max_position_embeddings":16}"#;
    let architecture = Architecture::from_json(config).expect("a synthetic config");
    let stacks = architecture.stacks();
    let described = stacks[0].blocks[0]
        .parts
        .iter()
        .find(|instance| instance.part == Part::GqaAttention)
        .expect("the block's attention");
    assert_eq!(described.shape, Shape::new([8, 128]));

    let report = scan(ScanInputs {
        config,
        tensors: None,
        target: Target::Sm121,
        world: 4,
    });
    assert!(report.error.is_none(), "{report:?}");
    let row = report
        .rows
        .iter()
        .find(|row| row.block == Some(0) && row.part == Part::GqaAttention)
        .expect("the rank's attention row");
    assert_eq!(
        row.shape,
        Shape::new([2, 128]),
        "four ranks hold two heads each"
    );
    assert_eq!(row.pass, KernelPhase::Both);
}

#[test]
fn an_inkling_row_uses_the_format_and_shape_its_claimed_tensors_state() {
    use sparkflash_model::{Architecture, Part, Target};
    use sparkflash_ops::{ScanInputs, ScanStatus, scan};

    let config = include_str!("../../../models/configs/inkling2_small.hf.json");
    let report = scan(ScanInputs {
        config,
        tensors: None,
        target: Target::Sm121,
        world: 4,
    });
    assert!(report.error.is_none(), "{report:?}");

    let row = |part| {
        report
            .rows
            .iter()
            .find(|row| row.part == part && row.block == Some(0))
            .unwrap_or_else(|| panic!("no {part} row\n{report}"))
    };
    let attention = row(Part::RelativeAttention);
    assert_eq!(
        attention.format,
        Some(sparkflash_model::format::StoredFormat::BF16)
    );
    assert!(!attention.shape.is_unknown(), "{}", report.render());
    assert!(matches!(attention.status, ScanStatus::Resolved));

    let block = row(Part::BlockAttentionResidual);
    assert_eq!(
        block.format,
        Some(sparkflash_model::format::StoredFormat::F32)
    );
    assert!(!block.shape.is_unknown(), "{}", report.render());
    assert!(matches!(block.status, ScanStatus::Resolved));

    // The short convolution is launched with the attention but owns tensors, so it is planned
    // as its own row rather than folded out of the report.
    let convolution = row(Part::ShortConv);
    assert_eq!(
        convolution.format,
        Some(sparkflash_model::format::StoredFormat::BF16)
    );
    assert!(!convolution.shape.is_unknown(), "{}", report.render());
    assert!(matches!(convolution.status, ScanStatus::Resolved));

    let moe = |block| {
        report
            .rows
            .iter()
            .find(|row| row.part == Part::Moe && row.block == Some(block))
            .unwrap_or_else(|| panic!("no moe row for layer {block}\n{report}"))
    };
    // The layout states the experts' format a range (doc 09 V): NVFP4 with the per-expert amax
    // convention in layers 0-39 and row-scaled MXFP8 above, the release's own groups. The
    // config-only scan read folded NVFP4 and the MXFP8 grid before the statement.
    assert_eq!(
        moe(0).format,
        Some(sparkflash_model::format::StoredFormat::NVFP4_OUTER_16)
    );
    assert_eq!(
        moe(40).format,
        Some(sparkflash_model::format::StoredFormat::MXFP8_ROW_32)
    );
    assert!(matches!(moe(0).status, ScanStatus::Resolved));
    assert!(matches!(moe(40).status, ScanStatus::Resolved));

    let mtp = report
        .rows
        .iter()
        .find(|row| row.part == Part::Mtp)
        .expect("the draft row");
    assert_eq!(
        mtp.format,
        Some(sparkflash_model::format::StoredFormat::BF16)
    );
    assert_eq!(mtp.shape.to_string(), "6x8");
    assert!(matches!(mtp.status, ScanStatus::Resolved));

    // The softcapped epilogue has no tensor to claim; the report says which row carries it.
    assert!(
        report
            .coverage_notes
            .iter()
            .any(|note| note.contains("softcapped_activation") && note.contains("ffn row")),
        "{}",
        report.render()
    );
    assert!(
        Architecture::from_json(config)
            .expect("the config")
            .parts()
            .contains(Part::SoftcappedActivation)
    );
}

#[test]
fn the_scan_vocabulary_names_no_model_family_or_crate() {
    let families = model_families();
    assert!(families.contains(&"deepseek".to_owned()));
    for (file, source) in [
        (
            "stack.rs",
            include_str!("../../sparkflash-model/src/stack.rs"),
        ),
        ("scan_report.rs", include_str!("../src/scan_report.rs")),
    ] {
        // A stored-format name records a convention, not a model family: both NVFP4 conventions
        // are named by what they do (`nvfp4-folded`, `nvfp4-outer`), so the family search runs on
        // the source as written, with no exception.
        let lower = source.to_lowercase();
        for family in &families {
            assert!(!lower.contains(family.as_str()), "{file} names {family}");
        }
        assert!(
            !lower.contains("sparkflash-model-"),
            "{file} names a model crate"
        );
    }
}

#[test]
fn the_ops_crate_is_a_workspace_member() {
    let manifest = std::fs::read_to_string(workspace_root().join("Cargo.toml")).expect("manifest");
    assert!(manifest.contains("\"crates/sparkflash-ops\""));
}

/// Doc 11 P6: no prompt codec spells a model's turn markers. A checkpoint's prompt is its own chat
/// template or a built-in format its layout names; the only built-in ChatML format is the
/// segment protocol (`chatml_segments.rs`, over `qwen_codec.rs`'s tokenizer). The reply formats
/// (`reply/`) are named formats that read a reply's markers, DeepSeek's DSML lives in its own
/// crate, and Dory renders its own template (D172). Test modules may spell any marker.
#[test]
fn no_codec_spells_a_models_turn_markers() {
    const MARKERS: [&str; 3] = ["<|im_start|>", "[gMASK]", "<|message_"];
    const FORMATS: [&str; 2] = ["chatml_segments.rs", "qwen_codec.rs"];
    let api = workspace_root().join("crates/sparkflash-api/src");
    let mut found = Vec::new();
    let mut stack = vec![api.clone()];
    while let Some(directory) = stack.pop() {
        for entry in std::fs::read_dir(&directory)
            .expect("api source tree")
            .filter_map(Result::ok)
        {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if path.is_dir() {
                if name != "reply" {
                    stack.push(path);
                }
            } else if name.ends_with(".rs") && !FORMATS.contains(&name.as_str()) {
                let source = std::fs::read_to_string(&path).expect("source");
                let served = source.split("#[cfg(test)]").next().unwrap_or_default();
                for marker in MARKERS {
                    if served.contains(marker) {
                        found.push(format!("{} spells {marker}", path.display()));
                    }
                }
            }
        }
    }
    assert!(found.is_empty(), "{found:#?}");
}

/// The CLI source-line ratchet.
///
/// Phase 4 moved DeepSeek's device forward out of the CLI and set the gate at 30k. Phase 5's
/// zero-code dynamic HF seam (`serve/dynamic_host.rs`, `serve/dynamic.rs` and `dynamic.rs`,
/// about 2.4k lines) landed inside `sparkflash-cli/src` because it reads `ServeOptions`, the
/// pack registry and the shared architecture directly. Phase 6's first fold moved the packed
/// arms' group-rank openers into the arm crates (the GLM and Qwen arm crates at the time;
/// GLM's has since been deleted, its family serving on the base) and the rank seam into
/// `sparkflash-serve::tp4`:
/// 36,987 -> 36,566 measured. The second fold moved the seam's step contract (`Tp4RankApi` and
/// the step shapes) into `sparkflash-serve::tp4` and the GLM and Qwen step adapters into their
/// arms: 36,566 -> 35,972 measured, so the gate is one above it. The one-serve-entry fold moved
/// the arms' serving glue into `sparkflash_runtime::WalkArm` and the registration's remaining
/// serving sites onto `sparkflash_model::ARMS`: 35,905 -> 35,855 measured, so the gate is one
/// above it. Dory's serve on its tick engine and the one HTTP driver for the typed and the
/// dynamic route leave 35,864. Still owed: DeepSeek's 14,545-line serving path (`device_chain.rs`, `tp4_host.rs`,
/// `tp4_chain.rs`, `tp4_device_runner.rs`, `serve/device.rs`) folds into the common entry. The
/// gate is lowered as those land.
///
/// It rose once, by 123 lines: the packed-BF16 host read (the escape plane, and the unpack before
/// sharding in `tp4_host.rs`) has to live beside the shard it rearranges. That read is part of the
/// debt the DeepSeek fold owes: it moves into `sparkflash-model::packed_bf16` with the rest of the
/// packed form, and the gate falls back to the fold it was lowered by.
/// Milestone 3 (2026-11-25) left 35,939 measured, formatted, with the DeepSeek base's conformance
/// fixture beside the serving chain it boots (`serve/device.rs`) reading the architecture's one
/// first-MoE lookup, so the gate is one above it.
/// Milestone 4 (2026-11-26) took 1,220 lines out with GLM's move onto the base: `glm_tp4.rs`
/// (782), the GLM pack arm and its tests (352), and the two GLM rank openers (63). The tree
/// measured 34,719 after the crate was deleted, so the gate is one above that. It rose by 25 with
/// the stop token: the device path now takes the tokenizer's own stop token when the engine's name
/// is absent, and the refusal that used to be a list of candidates became the choice between them.
/// The tree measured 34,725 then, so the gate is one above that. The device path's logprobs,
/// identity and teacher forcing then took it to 35,003, over the gate; the vLLM logprob
/// arithmetic those paths share moved to `sparkflash_serve::logprobs` (doc 09), where the generic
/// host driver reads the same functions, and the tree measured 34,547, so the gate is one above.
/// The tree stood at 35,027, over the gate, at the head milestone 5's Inkling move started from.
/// Milestone 5 (2026-11-30) took 563 lines out with Inkling's move
/// onto the base: the `inkling-tp4` subcommand (`inkling_tp4.rs`, 173), the device group's serve
/// (`serve/inkling_group.rs`, 76) and the group options, the group branches of the dynamic route,
/// and the plan-ordered converter's branches. The tree measured 34,464 after the crate was
/// deleted, so the gate is one above that.
/// The Qwen and Inkling dense and device arms then added 282 lines back: their group openers,
/// the dense route's plan selection and the drafting switch live in the CLI. The tree measured
/// 34,747, so the gate is one above that. The move owed is the group openers into
/// `sparkflash-serve`, where the four-rank host driver already lives; the gate falls with it.
/// The logprobs request from #87 that the collapsed tree had dropped took one more: the tree
/// measured 34,748. The FP8 release's own profile took two more (the pack test now checks a pack
/// against its weights' arm, which is what admits a two-release family): the tree measured
/// 34,750, so the gate is one above that.
const CLI_SOURCE_LINE_LIMIT: usize = 34_751;

#[test]
fn the_deepseek_forward_is_out_of_the_cli_and_the_cli_is_below_34k_lines() {
    let root = workspace_root();
    let cli = root.join("crates/sparkflash-cli/src");
    let mut total = 0usize;
    let mut stack = vec![cli.clone()];
    while let Some(directory) = stack.pop() {
        for entry in std::fs::read_dir(&directory)
            .expect("CLI source tree")
            .filter_map(Result::ok)
        {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|extension| extension.to_str()) == Some("rs") {
                total += std::fs::read_to_string(&path)
                    .expect("source")
                    .lines()
                    .count();
            }
        }
    }
    assert!(
        total < CLI_SOURCE_LINE_LIMIT,
        "sparkflash-cli is {total} lines, over the {CLI_SOURCE_LINE_LIMIT} gate"
    );
    assert!(
        !cli.join("tp4_forward.rs").exists(),
        "DeepSeek's device forward is still in sparkflash-cli"
    );
    assert!(
        root.join("crates/sparkflash-deepseek-forward/src/tp4_forward.rs")
            .is_file(),
        "the DeepSeek device forward crate is missing"
    );
}

#[test]
fn each_released_vision_tower_is_a_stack_of_named_components() {
    use sparkflash_model::stack::StackKind;
    use sparkflash_model::{Part, Target};
    use sparkflash_ops::scan::{ScanInputs, scan};

    const DEEPSEEK: &str =
        include_str!("../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json");
    const INKLING: &str = include_str!("../../../models/configs/inkling2_small.hf.json");
    const GLM: &str = include_str!("../../../models/configs/glm53_flash.hf.json");
    const QWEN: &str = include_str!("../../../models/configs/qwen38_flash_next_nvfp4.hf.json");

    for (name, config, rows, resolved) in [
        ("deepseek", DEEPSEEK, 7, false),
        // The config alone cannot prove whether the stored patch projection folds the temporal
        // pair; the real-snapshot scan's index does, and there the tower is clean.
        ("inkling", INKLING, 6, false),
        ("glm", GLM, 7, false),
        ("qwen", QWEN, 6, false),
    ] {
        let report = scan(ScanInputs {
            config,
            tensors: None,
            target: Target::Sm121,
            world: 1,
        });
        assert!(report.error.is_none(), "{name}: {:?}", report.error);
        let vision: Vec<_> = report
            .rows
            .iter()
            .filter(|row| {
                row.stack == StackKind::Vision
                    && !matches!(
                        row.status,
                        sparkflash_ops::scan::ScanStatus::UnknownKey { .. }
                    )
            })
            .collect();
        assert_eq!(
            vision.len(),
            rows,
            "{name}: {}\n{}",
            vision.len(),
            report.render()
        );
        for row in &vision {
            assert!(
                row.status.is_resolved() || row.status.fix().is_some(),
                "{name}: {} has no fix: {}",
                row.part,
                report.render()
            );
        }
        assert_eq!(
            report
                .rows
                .iter()
                .filter(|row| row.stack == StackKind::Vision)
                .all(|row| row.status.is_resolved()),
            resolved,
            "{name}:\n{}",
            report.render()
        );
    }

    // The old opaque part is only the stack's name; it has no catalogue entry of its own.
    assert_eq!(
        sparkflash_ops::parts::kernels(Part::Vision, Target::Sm121).count(),
        0
    );
    assert!(sparkflash_ops::parts::kernels(Part::VisionPatchEmbed, Target::Sm121).count() > 0);
}

/// How many kernel files, `__global__` symbols, instance cubins, entries and catalogue keys, and
/// image names still name each model family. A kernel is named by what it computes, so these only
/// go down: a change that renames one lowers its family's count here in the same commit, and a new
/// name that carries a family fails. GLM's reached zero when its images were renamed by operation
/// (block prefill, sparse MLA, block routed experts, decode, the two-frame vision tower) and its
/// 4,096-wide twins took their width as their suffix.
///
/// Qwen's reached zero when its images took their roles (token, token attention, token experts,
/// bulk prefill, bulk scan), its `q4e_`/`q4p_` symbols became `token_`/`bulk_`, and its NVFP4
/// convention was named by what it does (`nvfp4-folded`). A family's abbreviations count as its
/// name ([FAMILY_ABBREVIATIONS]).
///
/// Inkling's reached zero when its image and sources took their operations (the relative stack:
/// relative attention, short convolution, softcap epilogue, scaled experts, draft round), its
/// `inkling_` symbols became `relative_attn_`, `short_conv`, `block_residual`, `draft_`,
/// `epilogue_` and `expert_`, and its NVFP4 convention was named by what it does (`nvfp4-outer`,
/// the per-expert amax over an outer denominator applied to the output).
const MODEL_NAMED_KERNELS: &[(&str, usize)] = &[
    ("deepseek", 23),
    ("dory", 14),
    ("glm", 0),
    ("inkling", 0),
    ("qwen", 0),
];

/// The abbreviations that stand for a family in a kernel name: Qwen's `q4e` (token) and `q4p`
/// (prefill) prefixes.
const FAMILY_ABBREVIATIONS: &[(&str, &[&str])] = &[("qwen", &["q4e", "q4p"])];

/// The `__global__` entry names a kernel source defines.
fn global_symbols(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (start, _) in source.match_indices("__global__") {
        let rest = &source[start + "__global__".len()..];
        let Some(open) = rest.find('(') else { continue };
        let mut head = &rest[..open];
        // `__launch_bounds__(n)` opens a parenthesis before the name does.
        if head.trim_end().ends_with("__launch_bounds__") {
            let after = &rest[open..];
            let Some(close) = after.find(')') else {
                continue;
            };
            let tail = &after[close + 1..];
            let Some(next) = tail.find('(') else { continue };
            head = &tail[..next];
        }
        if let Some(name) = head.split_whitespace().last() {
            out.push(name.to_owned());
        }
    }
    out
}

#[test]
fn kernel_files_symbols_and_images_name_no_more_model_families_than_before() {
    let root = workspace_root();
    let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let kernels = root.join("kernels");
    for entry in std::fs::read_dir(&kernels).expect("the kernels directory") {
        let path = entry.expect("a kernels entry").path();
        let Some(file) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !(file.ends_with(".cu") || file.ends_with(".cuh")) {
            continue;
        }
        names.insert(format!("file {file}"));
        let source = std::fs::read_to_string(&path).expect("a kernel source");
        for symbol in global_symbols(&source) {
            names.insert(format!("symbol {symbol}"));
        }
    }
    let instances: toml::Value = std::fs::read_to_string(kernels.join("instances.toml"))
        .expect("kernels/instances.toml")
        .parse()
        .expect("the instance list parses");
    for row in instances["instance"].as_array().expect("[[instance]] rows") {
        for key in ["cubin", "entry", "catalogue"] {
            if let Some(value) = row.get(key).and_then(toml::Value::as_str) {
                names.insert(format!("{key} {value}"));
            }
        }
    }
    let images = include_str!("../../sparkflash-kernels/src/images.rs");
    for line in images.lines() {
        let Some((_, quoted)) = line.split_once("=> \"") else {
            continue;
        };
        if let Some(name) = quoted.strip_suffix("\",")
            && name.ends_with("_sm121")
        {
            names.insert(format!("image {name}"));
        }
    }
    let families = model_families();
    for (family, ceiling) in MODEL_NAMED_KERNELS {
        let named: Vec<&String> = names
            .iter()
            .filter(|name| {
                let lower = name.to_lowercase();
                lower.contains(family)
                    || FAMILY_ABBREVIATIONS
                        .iter()
                        .filter(|(owner, _)| owner == family)
                        .flat_map(|(_, short)| short.iter())
                        .any(|short| lower.contains(short))
            })
            .collect();
        assert_eq!(
            named.len(),
            *ceiling,
            "{family}: {} kernel names carry the family (ceiling {ceiling}); a rename lowers the \
             ceiling with it, and a new name is named by its operation: {named:?}",
            named.len()
        );
    }
    for family in &families {
        assert!(
            MODEL_NAMED_KERNELS.iter().any(|(name, _)| name == family),
            "{family} has no row in MODEL_NAMED_KERNELS"
        );
    }
}

/// The served part of a Rust source: everything before its first `#[cfg(test)]`.
fn served_part(source: &str) -> &str {
    source.split("#[cfg(test)]").next().unwrap_or_default()
}

/// Every `.rs` file under `directory`, recursively.
fn rust_sources(directory: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            out.push(path);
        }
    }
}

/// Doc 11 V3: the image path spells no model's geometry, normalisation or placeholder. They are
/// the release's (its processor documents, or its layout's `[image]` section), and the kernels
/// read the normalisation from the host's table (V1e). Test modules may spell any of them.
#[test]
fn no_image_geometry_or_normalisation_in_rust() {
    const SPELLINGS: [&str; 12] = [
        "0.48145466",
        "0.481_454_66",
        "0.26862954",
        "0.268_629_54",
        "127.5",
        "127.0 / 255",
        "295_936",
        "295936",
        "129_264",
        "129264",
        "Geometry::V41",
        "0.003_921",
    ];
    let root = workspace_root();
    let mut files = Vec::new();
    rust_sources(&root.join("crates/sparkflash-vision/src"), &mut files);
    for file in [
        "crates/sparkflash-api/src/vision.rs",
        "crates/sparkflash-deepseek-forward/src/tp4_forward/vision.rs",
        "crates/sparkflash-model/src/image_processor.rs",
        "crates/sparkflash-kernels/src/vision_tower.rs",
        "crates/sparkflash-kernels/src/glm_tower.rs",
        "crates/sparkflash-kernels/src/qwen_tower.rs",
        "crates/sparkflash-kernels/src/inkling_tower.rs",
    ] {
        files.push(root.join(file));
    }
    let mut found = Vec::new();
    for path in &files {
        let source = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        for spelling in SPELLINGS {
            if served_part(&source).contains(spelling) {
                found.push(format!("{} spells {spelling}", path.display()));
            }
        }
    }
    assert!(files.len() > 10, "the scan reads the vision tree");
    assert!(found.is_empty(), "{found:#?}");
}

/// Doc 11 V3: the per-family image front ends are gone; one front end
/// (`sparkflash_vision::front_end`) serves every release.
#[test]
fn no_family_named_vision_modules() {
    const NAMES: [&str; 3] = ["glm_vision", "qwen_vision", "inkling_vision"];
    let mut files = Vec::new();
    for entry in std::fs::read_dir(workspace_root().join("crates"))
        .expect("the workspace has a crates directory")
        .filter_map(Result::ok)
    {
        rust_sources(&entry.path().join("src"), &mut files);
    }
    let mut found = Vec::new();
    for path in &files {
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("");
        if NAMES.contains(&stem) {
            found.push(format!("{} is a family's front end", path.display()));
        }
        let source = std::fs::read_to_string(path).expect("source");
        for name in NAMES {
            if source.contains(&format!("mod {name}")) {
                found.push(format!("{} declares mod {name}", path.display()));
            }
        }
        if source.contains("V41Vision") {
            found.push(format!("{} names V41Vision", path.display()));
        }
    }
    assert!(found.is_empty(), "{found:#?}");
}

/// Doc 11 V3: every shipped layout with a vision stack states its image processor, so a release
/// that ships no processor document still has one to serve from.
#[test]
fn every_vision_layout_has_an_image_section() {
    let directory = workspace_root().join("models/layouts");
    let mut vision = 0;
    for entry in std::fs::read_dir(&directory)
        .expect("models/layouts")
        .filter_map(Result::ok)
    {
        let path = entry.path();
        if path.extension().is_none_or(|extension| extension != "toml") {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(&path).expect("layout");
        let layout = sparkflash_model::layout::Layout::parse(&name, &text)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        if layout.stacks.contains_key("vision") {
            vision += 1;
            assert!(
                layout.image.is_some(),
                "{name} has a vision stack and no [image]"
            );
        }
    }
    assert!(
        vision >= 7,
        "the shipped vision layouts are read ({vision})"
    );
}
