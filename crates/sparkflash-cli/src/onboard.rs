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

//! `sparkflash onboard <hf-id>`: what a checkpoint would need before any code is written.
//!
//! The preview reads the checkpoint's own `config.json` (the operator's `--config`, the local
//! Hugging Face cache, and only then the Hub) through [Architecture], then reads the registrations
//! this tree already has: `ARMS`, `MODELS`, `CATALOGUE`, `WAIVERS` and `DEFAULTS`. Nothing is
//! copied into a second table here.
//!
//! The output answers four questions in order:
//!
//! * which `CATALOGUE` parts the architecture already names, and which are absent;
//! * which named parts have no tensor-core body in a pass and no phase-3a `WAIVERS` line, so a
//!   `PartExec` (a body of their own) has to be written;
//! * the stored format of each weight class;
//! * the fit at TP 1, 2 and 4 and the stored-bytes-per-token floor from `sparkflash-ops`.
//!
//! It opens no device and needs no checkpoint: the configuration is enough.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use sparkflash_model::{
    ARMS, Architecture, DEFAULTS, MEMORY_FLOOR_BYTES, NODE_MEMORY_BUDGET_BYTES, Part, Target,
    canonical_model_type, find_model_by_type, gib,
};
use sparkflash_ops::parts::carried;
use sparkflash_ops::{EnginePlan, stored_bytes_floor};

/// The device target the catalogue is read at. The phase-8 preview is a build-time question, so it
/// asks the target this tree compiles kernels for.
const TARGET: Target = Target::Sm121;

/// The tensor-parallel worlds the preview judges.
const WORLDS: [usize; 3] = [1, 2, 4];

/// A checkpoint document and where it came from.
struct Input {
    /// The model id the operator named, when one was named.
    id: Option<String>,
    /// The local source for the operator.
    source: String,
    /// The parsed architecture.
    architecture: Architecture,
    /// Declarations [Architecture] reads through but does not model.
    unmodelled: Vec<String>,
    /// The document as read, which `--emit` copies into the crate.
    text: String,
}

/// Parse the arguments after `onboard`.
///
/// `sparkflash onboard ORG/REPO [--config FILE] [--emit DIR]`; with `--config` the id is optional
/// and names only the output's title. `--emit` writes the family's crate into the new directory
/// `DIR` ([sparkflash_model_dense::onboard]), or says no crate is needed.
///
/// `--own PART` names a part the family writes itself (`dense_mlp`, `gqa_attention`, ...);
/// repeat it for each. A family that replaces a part the catalogue also carries states it here,
/// because the checkpoint's shape cannot tell the two apart.
pub fn run(args: impl Iterator<Item = String>) -> ExitCode {
    const USAGE: &str =
        "usage: sparkflash onboard <hf-id> [--config FILE] [--emit DIR] [--own PART]";
    let mut id: Option<String> = None;
    let mut config: Option<String> = None;
    let mut emit: Option<String> = None;
    let mut own: Vec<sparkflash_model::Part> = Vec::new();
    let mut args = args.peekable();
    while let Some(argument) = args.next() {
        match argument.as_str() {
            flag @ ("--config" | "--emit") => match args.next() {
                Some(path) if flag == "--config" => config = Some(path),
                Some(path) => emit = Some(path),
                None => {
                    eprintln!("sparkflash onboard: {flag} needs a path; {USAGE}");
                    return ExitCode::FAILURE;
                }
            },
            "--own" => match args
                .next()
                .as_deref()
                .and_then(sparkflash_model_dense::onboard::part_named)
            {
                Some(part) => own.push(part),
                None => {
                    eprintln!(
                        "sparkflash onboard: --own takes a part name (the catalogue's spelling, \
                         such as dense_mlp); {USAGE}"
                    );
                    return ExitCode::FAILURE;
                }
            },
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                eprintln!("sparkflash onboard: unknown argument {other:?}; {USAGE}");
                return ExitCode::FAILURE;
            }
            other => {
                if id.is_some() {
                    eprintln!("sparkflash onboard: one model id, not two; {USAGE}");
                    return ExitCode::FAILURE;
                }
                id = Some(other.to_owned());
            }
        }
    }
    if id.is_none() && config.is_none() {
        eprintln!("sparkflash onboard: {USAGE}");
        return ExitCode::FAILURE;
    }
    let input = match load(id.as_deref(), config.as_deref().map(Path::new)) {
        Ok(input) => input,
        Err(error) => {
            eprintln!("sparkflash onboard: {error}");
            return ExitCode::FAILURE;
        }
    };
    // A part the shared walk opens as a layer's token mixer or feed-forward can be the family's;
    // anything else is a step the walk does not run (an indexer, a side lookup, a residual
    // mixer) or no step at all (the head), and `--emit` would write no stub for it.
    let survey = sparkflash_model_dense::onboard::survey_with(
        &input.architecture,
        input.unmodelled.clone(),
        &own,
    );
    for part in &own {
        if survey.own.contains(part) {
            continue;
        }
        let unhosted = survey
            .unhosted
            .iter()
            .find(|(_, unhosted)| unhosted == part)
            .map(|(role, _)| {
                format!("runs as the {role:?} step, which the shared walk does not run yet")
            });
        eprintln!(
            "sparkflash onboard: --own {} {}; the emitted crate writes no stub for the part",
            part.name(),
            unhosted.as_deref().unwrap_or(
                "is not a layer's token mixer or feed-forward, so the shared walk never opens it"
            )
        );
        return ExitCode::FAILURE;
    }
    print!("{}", render(&input, &own));
    let Some(dir) = emit else {
        return ExitCode::SUCCESS;
    };
    let architecture = &input.architecture;
    let title = input.id.as_deref().unwrap_or(architecture.family.as_str());
    match sparkflash_model_dense::onboard::emit(
        title,
        &input.text,
        architecture,
        &survey,
        dir.as_ref(),
    ) {
        Ok(report) => {
            print!("{report}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("sparkflash onboard: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Load a document from `--config`, the hub cache, or the Hub, in that order.
fn load(id: Option<&str>, config: Option<&Path>) -> Result<Input, String> {
    if let Some(path) = config {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        return from_text(id, &text, format!("--config {}", path.display()));
    }
    let Some(id) = id else {
        return Err("no model id and no --config".to_owned());
    };
    if !sparkflash_weights::hub::is_model_id(id) {
        return Err(format!("{id:?} is not a Hugging Face model id"));
    }
    if let Some(directory) = sparkflash_weights::hub::cached_model_dir(id) {
        let path = directory.join("config.json");
        // A snapshot the cache holds without its document (a partial download) is not the
        // cache's answer: fall through to the Hub, as the cache-then-Hub order says.
        if path.is_file() {
            let text = std::fs::read_to_string(&path)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            let architecture = Architecture::from_checkpoint_dir(&directory)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            let unmodelled = unmodelled(&text);
            return Ok(Input {
                id: Some(id.to_owned()),
                source: format!("hub cache {}", directory.display()),
                architecture,
                unmodelled,
                text,
            });
        }
    }
    let text = fetch(id)?;
    from_text(Some(id), &text, format!("the Hub ({id})"))
}

/// Parse a document that was read locally or fetched.
fn from_text(id: Option<&str>, text: &str, source: String) -> Result<Input, String> {
    let architecture =
        Architecture::from_json(text).map_err(|error| format!("{source}: {error}"))?;
    Ok(Input {
        id: id.map(str::to_owned),
        source,
        unmodelled: unmodelled(text),
        architecture,
        text: text.to_owned(),
    })
}

/// The declarations [Architecture] deliberately leaves unmodelled.
fn unmodelled(text: &str) -> Vec<String> {
    serde_json::from_str::<serde_json::Value>(text)
        .map(|root| Architecture::unmodelled_features(&root))
        .unwrap_or_default()
}

/// Fetch a released `config.json` from the Hub.
fn fetch(id: &str) -> Result<String, String> {
    let url = format!("https://huggingface.co/{id}/resolve/main/config.json");
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(30))
        .build();
    let mut request = agent
        .get(&url)
        .set("Accept", "application/json")
        .set("User-Agent", "sparkflash");
    for name in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(token) = std::env::var(name)
            && !token.is_empty()
        {
            request = request.set("Authorization", &format!("Bearer {token}"));
            break;
        }
    }
    match request.call() {
        Ok(response) => response
            .into_string()
            .map_err(|error| format!("reading {url}: {error}")),
        Err(ureq::Error::Status(status, _)) => Err(format!("{url} returned HTTP {status}")),
        Err(ureq::Error::Transport(error)) => Err(format!("{url}: {error}")),
    }
}

/// Render the preview for one parsed checkpoint, with the parts `--own` names the family's.
fn render(input: &Input, own: &[Part]) -> String {
    let architecture = &input.architecture;
    let mut out = String::new();
    let title = input.id.as_deref().unwrap_or(architecture.family.as_str());
    let _ = writeln!(out, "sparkflash onboard {title}");
    let _ = writeln!(out, "source: {}", input.source);
    let _ = writeln!(
        out,
        "architecture: {} ({}) - {} layers, hidden {}, vocab {}, context {}",
        architecture.family,
        if architecture.architectures.is_empty() {
            "no architectures list".to_owned()
        } else {
            architecture.architectures.join(", ")
        },
        architecture.layers.len(),
        architecture.hidden_size,
        architecture.vocab_size,
        architecture.max_position_embeddings
    );
    if !input.unmodelled.is_empty() {
        let _ = writeln!(out, "unmodelled: {}", input.unmodelled.join("; "));
    }

    let canonical = canonical_model_type(&architecture.family);
    let arm = ARMS.iter().find(|arm| arm.families().contains(&canonical));
    let model = find_model_by_type(&architecture.family);
    match arm {
        Some(arm) => {
            let conversion = arm.conversion();
            let _ = writeln!(
                out,
                "registered arm: {} (model {}, weights {}, context {}, tokenizer {}, template {}, \
                 conversion TP{} {}, ledger {})",
                arm.id(),
                arm.model_id(),
                if arm.weights().is_empty() {
                    "the checkpoint".to_owned()
                } else {
                    arm.weights().join(", ")
                },
                arm.default_context(),
                arm.tokenizer().tokenizer_id,
                arm.tokenizer().chat_template(),
                conversion.world_size,
                if conversion.released() {
                    "released"
                } else {
                    "dynamic"
                },
                arm.ledger().arm
            );
        }
        None => {
            let _ = writeln!(
                out,
                "registered arm: none (the catalogue can preview it; a new ARMS entry is part of \
                 what you supply)"
            );
        }
    }
    if let Some(model) = model {
        let _ = writeln!(
            out,
            "registered model: {} ({}, context {}, weights {})",
            model.id, model.label, model.context_tokens, model.weights_id
        );
    } else {
        let _ = writeln!(
            out,
            "registered model: none (MODELS has no descriptor for this family)"
        );
    }
    let defaults = DEFAULTS
        .iter()
        .map(|default| format!("{}={}", default.key, default.value))
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(out, "serving defaults (DEFAULTS): {defaults}");

    render_formats(&mut out, architecture, input, arm.is_some());
    render_parts(&mut out, architecture, own);
    render_fit(&mut out, architecture, arm.map(|arm| arm.default_context()));
    out
}

/// The stored formats and the per-part arithmetic precision.
fn render_formats(out: &mut String, architecture: &Architecture, input: &Input, registered: bool) {
    let quantization = &architecture.quantization;
    let _ = writeln!(
        out,
        "stored formats: dense {}, experts {}, MTP {} (method {}, block {}, scale {}, activation {})",
        quantization.dense_format.name(),
        quantization.expert_format.name(),
        quantization.mtp_expert_format.map_or_else(
            || "same as experts".to_owned(),
            |format| format.name().to_owned()
        ),
        quantization.method.as_deref().unwrap_or("none"),
        quantization
            .block
            .map_or_else(|| "none".to_owned(), |block| block.to_string()),
        quantization.scale.as_deref().unwrap_or("none"),
        quantization.activation.as_deref().unwrap_or("none")
    );
    let _ = writeln!(
        out,
        "checkpoint: id {}, register {}",
        input.id.as_deref().unwrap_or("not named"),
        if registered {
            "already in ARMS"
        } else {
            "new to ARMS"
        }
    );
    let plan = EnginePlan::for_architecture(architecture.clone(), TARGET, 1, 0);
    match plan {
        Ok(plan) => {
            let mut by_part: BTreeMap<Part, BTreeSet<&'static str>> = BTreeMap::new();
            for requirement in plan.requirements() {
                by_part
                    .entry(requirement.part)
                    .or_default()
                    .insert(requirement.precision.name());
            }
            let _ = writeln!(out, "per-part arithmetic formats (TP1):");
            for (part, precisions) in by_part {
                let _ = writeln!(
                    out,
                    "  {:<28} {}",
                    part.name(),
                    precisions.into_iter().collect::<Vec<_>>().join(", ")
                );
            }
        }
        Err(error) => {
            let policy = sparkflash_ops::PrecisionPolicy::from_architecture(architecture);
            let _ = writeln!(
                out,
                "per-part arithmetic formats: no TP1 plan ({error}); policy dense {}, experts {}, \
                 attention {}, MTP {}",
                policy.dense.name(),
                policy.experts.name(),
                policy.attention.name(),
                policy.mtp.name()
            );
        }
    }
}

/// Which named parts the catalogue carries, which it lacks, and which need a tensor-core body.
///
/// A part `--own` names is the family's own: it is listed apart, not as the catalogue's or as
/// one the catalogue lacks, because the checkpoint's shape cannot tell the two apart.
fn render_parts(out: &mut String, architecture: &Architecture, own: &[Part]) {
    let available = carried(TARGET);
    let needed = architecture.parts();
    let missing = architecture.missing(&available);
    if !own.is_empty() {
        let _ = writeln!(
            out,
            "parts the family writes itself (--own):\n  {}",
            own.iter()
                .map(|part| part.name())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let _ = writeln!(out, "parts CATALOGUE has ({}):", TARGET);
    let present: Vec<&str> = needed
        .iter()
        .filter(|part| available.contains(*part) && !own.contains(part))
        .map(Part::name)
        .collect();
    let _ = writeln!(
        out,
        "  {}",
        if present.is_empty() {
            "none".to_owned()
        } else {
            present.join(", ")
        }
    );
    let missing: Vec<Part> = missing
        .into_iter()
        .filter(|part| !own.contains(part))
        .collect();
    let _ = writeln!(out, "parts CATALOGUE lacks ({TARGET}):");
    let _ = writeln!(
        out,
        "  {}",
        if missing.is_empty() {
            "none".to_owned()
        } else {
            missing
                .iter()
                .map(|part| part.name())
                .collect::<Vec<_>>()
                .join(", ")
        }
    );

    let gaps = sparkflash_ops::parts::tensor_core_gaps(architecture, TARGET);
    let (waived, needing) = (gaps.waived, gaps.needing);
    let _ = writeln!(out, "parts with tensor-core gaps:");
    if waived.is_empty() {
        let _ = writeln!(out, "  none");
    } else {
        for line in &waived {
            let _ = writeln!(out, "  waived {line}");
        }
    }
    let _ = writeln!(out, "parts with no tensor-core body or waiver:");
    if needing.is_empty() {
        let _ = writeln!(out, "  none");
    } else {
        for line in &needing {
            let _ = writeln!(out, "  {line}");
        }
    }
}

/// The fit at each world and the stored-bytes-per-token floor.
fn render_fit(out: &mut String, architecture: &Architecture, arm_context: Option<usize>) {
    let declared = architecture.max_position_embeddings;
    let requested = arm_context
        .filter(|context| *context > 0)
        .unwrap_or(declared);
    let context = match (requested, declared) {
        (requested, 0) => requested,
        (requested, declared) => requested.min(declared),
    };
    let budget = NODE_MEMORY_BUDGET_BYTES.saturating_sub(MEMORY_FLOOR_BYTES);
    let _ = writeln!(
        out,
        "fit at {context} tokens (arm/default context, capped by the checkpoint), one DGX Spark \
         node, {} budget:",
        gib(budget)
    );
    for world in WORLDS {
        match EnginePlan::for_architecture(architecture.clone(), TARGET, world, 0) {
            Ok(plan) => {
                let floor = match stored_bytes_floor(&plan) {
                    Ok(floor) => floor,
                    Err(error) => {
                        let _ = writeln!(out, "  TP{world}: no stored-bytes floor ({error})");
                        continue;
                    }
                };
                let kv = match architecture.kv_plan(world, false) {
                    Ok(kv) => kv,
                    Err(error) => {
                        let _ = writeln!(
                            out,
                            "  TP{world}: weights {}, but no KV plan ({error}); bytes/token floor \
                             {}",
                            gib_u128(floor),
                            floor
                        );
                        continue;
                    }
                };
                let cache = u128::from(kv.sequence_bytes(context));
                let total = floor.saturating_add(cache);
                let _ = writeln!(
                    out,
                    "  TP{world}: weights {}, KV {} at {context} tokens, total {} of {} - {}; \
                     bytes/token floor {} (stored_bytes_floor; no ledger measurement in the preview)",
                    gib_u128(floor),
                    gib_u128(cache),
                    gib_u128(total),
                    gib(budget),
                    if total <= u128::from(budget) {
                        "fits"
                    } else {
                        "does not fit"
                    },
                    floor
                );
            }
            Err(error) => {
                let _ = writeln!(out, "  TP{world}: no execution plan ({error})");
            }
        }
    }
}

/// A u128 byte count as operator-facing gibibytes.
fn gib_u128(bytes: u128) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u128 << 30) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The committed Dory document, so the test opens no network and no checkpoint.
    const DORY: &str = include_str!(
        "../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
    );

    fn preview() -> String {
        let input = from_text(
            Some("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"),
            DORY,
            "test fixture".to_owned(),
        )
        .expect("the released Dory document parses");
        render(&input, &[])
    }

    /// A catalogue-shaped document, one layer: no part of its own, and no routed experts.
    const CRATE_TOY: &str = r#"{
        "model_type": "toy_family", "architectures": ["ToyForCausalLM"],
        "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 1,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
        "vocab_size": 512, "max_position_embeddings": 512,
        "torch_dtype": "bfloat16"
    }"#;

    /// A temporary directory holding [CRATE_TOY] as its `config.json`.
    fn crate_toy(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("a temp directory");
        std::fs::write(root.join("config.json"), CRATE_TOY).expect("the config writes");
        root
    }

    #[test]
    fn the_preview_names_the_parts_the_catalogue_has_and_lacks() {
        let text = preview();
        assert!(text.contains("parts CATALOGUE has (sm121):"));
        assert!(text.contains("parts CATALOGUE lacks (sm121):"));
        assert!(text.contains("embedding"), "no embedding in:\n{text}");
        assert!(
            text.contains("gqa_attention"),
            "no gqa_attention in:\n{text}"
        );
        assert!(text.contains("dense_mlp"), "no dense_mlp in:\n{text}");
        assert!(text.contains("lm_head"), "no lm_head in:\n{text}");
        assert!(text.contains("parts with no tensor-core body or waiver:"));
        assert!(text.contains("parts with tensor-core gaps:"));
        assert!(
            text.contains("waived lm_head bf16 decode"),
            "the head's waived gap is not named:\n{text}"
        );
    }

    #[test]
    fn the_preview_names_every_missing_part() {
        let input = from_text(None, DORY, "test fixture".to_owned())
            .expect("the released Dory document parses");
        let text = render(&input, &[]);
        let missing = input.architecture.missing(&carried(TARGET));
        if missing.is_empty() {
            assert!(
                text.contains("parts CATALOGUE lacks (sm121):\n  none"),
                "empty missing list is not printed as none:\n{text}"
            );
        } else {
            for part in missing {
                assert!(
                    text.contains(part.name()),
                    "missing part {} is not named:\n{text}",
                    part.name()
                );
            }
        }
    }

    /// The preview reads `--own` the way a family states it: a part the catalogue also carries
    /// is listed as the family's own, not under the catalogue's, because the checkpoint's shape
    /// cannot tell the two bodies apart.
    #[test]
    fn the_preview_lists_a_part_the_family_writes_apart_from_the_catalogues() {
        let input = from_text(None, DORY, "test fixture".to_owned())
            .expect("the released Dory document parses");
        let plain = render(&input, &[]);
        let own = render(&input, &[Part::DenseMlp]);
        assert!(!plain.contains("parts the family writes itself"));
        assert!(
            own.contains("parts the family writes itself (--own):\n  dense_mlp"),
            "the family's part is not listed apart:\n{own}"
        );
        let catalogued = |text: &str| -> String {
            let mut lines = text.lines();
            while let Some(line) = lines.next() {
                if line.starts_with("parts CATALOGUE has") {
                    return lines.next().unwrap_or_default().to_owned();
                }
            }
            String::new()
        };
        assert!(
            catalogued(&plain).contains("dense_mlp"),
            "the catalogue's own body is not named:\n{plain}"
        );
        assert!(
            !catalogued(&own).contains("dense_mlp"),
            "the family's part still reads as the catalogue's:\n{own}"
        );
    }

    #[test]
    fn the_preview_names_a_stored_format_and_a_bytes_per_token_floor() {
        let text = preview();
        assert!(text.contains("stored formats: dense BF16"));
        assert!(text.contains("bytes/token floor"), "no floor in:\n{text}");
        let floor_line = text
            .lines()
            .find(|line| line.contains("TP1:") && line.contains("bytes/token floor"))
            .expect("TP1 prints a bytes-per-token floor");
        assert!(
            floor_line
                .split("bytes/token floor ")
                .nth(1)
                .and_then(|rest| rest.split_whitespace().next())
                .is_some_and(|number| number.parse::<u128>().is_ok()),
            "the TP1 floor is not a number: {floor_line}"
        );
        assert!(text.contains("fit at 262144 tokens"));
        assert!(text.contains("TP2:"));
        assert!(text.contains("TP4:"));
    }

    /// A family that replaces a catalogue part tells `--own`, and `--emit` writes the crate
    /// that takes the executor over; without it the checkpoint reads as the catalogue's.
    #[test]
    fn the_own_flag_emits_the_crate_a_replaced_part_needs() {
        let root = crate_toy("sparkflash-onboard-own");
        let config = root.join("config.json");
        let args = |emit: &std::path::Path, own: bool| {
            let mut args = vec![
                "--config".to_owned(),
                config.display().to_string(),
                "--emit".to_owned(),
                emit.display().to_string(),
            ];
            if own {
                args.extend(["--own".to_owned(), "dense_mlp".to_owned()]);
            }
            args.into_iter()
        };
        // Without `--own` the checkpoint's shape is the catalogue's: no crate is written.
        let plain = root.join("plain");
        assert_eq!(run(args(&plain, false)), ExitCode::SUCCESS);
        assert!(!plain.exists(), "a catalogue checkpoint wrote a crate");
        // With it, the crate is written and takes the catalogue's executor over.
        let emitted = root.join("emitted");
        assert_eq!(run(args(&emitted, true)), ExitCode::SUCCESS);
        let lib = std::fs::read_to_string(emitted.join("src/lib.rs")).expect("the crate");
        assert!(
            lib.contains(".replace(Part::DenseMlp, DenseMlpPart::open)"),
            "the emitted crate does not take the part over:\n{lib}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// `--own` names a part the checkpoint runs: one it does not would be listed and never
    /// stubbed, so the flag is refused rather than silently doing nothing.
    #[test]
    fn the_own_flag_refuses_a_part_the_checkpoint_does_not_run() {
        let root = crate_toy("sparkflash-onboard-unrun");
        let dir = root.join("crate");
        let args = [
            "--config".to_owned(),
            root.join("config.json").display().to_string(),
            "--emit".to_owned(),
            dir.display().to_string(),
            "--own".to_owned(),
            "moe".to_owned(),
        ];
        assert_eq!(
            run(args.into_iter()),
            ExitCode::FAILURE,
            "a part the checkpoint does not run is accepted"
        );
        assert!(!dir.exists(), "a refused emit wrote a crate");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A part the layer walk never opens (the head) is refused too, with or without `--emit`:
    /// the preview would list it as the family's own and the crate would carry no stub.
    #[test]
    fn the_own_flag_refuses_a_part_the_layer_walk_never_opens() {
        let root = crate_toy("sparkflash-onboard-head");
        let dir = root.join("crate");
        let config = root.join("config.json").display().to_string();
        let emit = [
            "--config".to_owned(),
            config.clone(),
            "--emit".to_owned(),
            dir.display().to_string(),
            "--own".to_owned(),
            "lm_head".to_owned(),
        ];
        assert_eq!(run(emit.into_iter()), ExitCode::FAILURE);
        assert!(!dir.exists(), "a refused emit wrote a crate");
        let preview = [
            "--config".to_owned(),
            config,
            "--own".to_owned(),
            "lm_head".to_owned(),
        ];
        assert_eq!(run(preview.into_iter()), ExitCode::FAILURE);
        let _ = std::fs::remove_dir_all(&root);
    }
}
