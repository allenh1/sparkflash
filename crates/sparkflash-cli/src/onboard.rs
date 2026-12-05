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
//! this tree already has: `ARMS`, `MODELS`, `DEFAULTS` and the kernel catalogue behind the scan.
//! Nothing is copied into a second table here.
//!
//! The output answers three questions in order:
//!
//! * the one `ScanReport` per target and TP, including every unresolved part, unread config key
//!   and unclaimed tensor with its fix;
//! * the stored format of each weight class;
//! * the fit at TP 1, 2 and 4 and the stored-bytes-per-token floor from `sparkflash-ops`.
//!
//! It opens no device. When a local snapshot or the Hub can supply safetensors headers, those
//! headers are read without weights so the tensor check runs; otherwise the report says
//! `tensors not checked` and is not clean.
//!
//! `--emit` writes the layout the base derives from those headers (doc 09 D137) into the layout
//! cache, or into `--into DIR`: the file the operator reads, edits and keeps, which every later
//! convert and serve reads as a cached layout. A checkpoint the base cannot derive is refused
//! with its first missing part; one a shipped or cached layout already describes needs no file.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use sparkflash_model::{
    ARMS, Architecture, DEFAULTS, MEMORY_FLOOR_BYTES, NODE_MEMORY_BUDGET_BYTES, Part, Target,
    canonical_model_type, find_model_for, gib,
};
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
    /// The document as read.
    text: String,
    /// The checkpoint's tensor index, when local safetensors headers or the Hub supplied one: the
    /// scan's tensor check and `--emit`'s derivation both read it.
    tensors: Option<sparkflash_weights::tensor_index::TensorIndex>,
}

/// Parse the arguments after `onboard`.
///
/// `sparkflash onboard ORG/REPO [--config FILE] [--emit [--into DIR]]`; with `--config` the id is
/// optional and names only the output's title. `--emit` writes the derived layout ([emit]).
pub fn run(args: impl Iterator<Item = String>) -> ExitCode {
    const USAGE: &str = "usage: sparkflash onboard <hf-id> [--config FILE] [--emit [--into DIR]]";
    let mut id: Option<String> = None;
    let mut config: Option<String> = None;
    let mut emit = false;
    let mut into: Option<String> = None;
    let mut args = args.peekable();
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--emit" => emit = true,
            flag @ ("--config" | "--into") => match args.next() {
                Some(path) if flag == "--config" => config = Some(path),
                Some(path) => into = Some(path),
                None => {
                    eprintln!("sparkflash onboard: {flag} needs a path; {USAGE}");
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
    if into.is_some() && !emit {
        eprintln!("sparkflash onboard: --into names where --emit writes, and --emit is not given");
        return ExitCode::FAILURE;
    }
    let input = match load(id.as_deref(), config.as_deref().map(Path::new)) {
        Ok(input) => input,
        Err(error) => {
            eprintln!("sparkflash onboard: {error}");
            return ExitCode::FAILURE;
        }
    };
    print!("{}", render(&input));
    if !emit {
        return ExitCode::SUCCESS;
    }
    match self::emit(&input, into.as_deref().map(Path::new)) {
        Ok(report) => {
            print!("{report}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("sparkflash onboard: --emit: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Write the layout the base derives from `input`'s headers and configuration
/// ([sparkflash_ops::derived_layout::derive]) as `<id>.toml` under `into`, or the layout cache
/// ([sparkflash_model::layout::cache_dir]) when none is named. Returns what was written, or why
/// nothing needs to be: a shipped or cached layout already describes the checkpoint.
///
/// # Errors
/// No headers were read (a `--config` with no shards beside it, or a Hub checkpoint whose headers
/// did not answer), the derivation's first refusal, or a file already at the path: an emitted
/// layout is the operator's to edit, so it is never overwritten.
fn emit(input: &Input, into: Option<&Path>) -> Result<String, String> {
    let Some(tensors) = input.tensors.as_ref() else {
        return Err(
            "the layout is derived from the checkpoint's safetensors headers, and none were read \
             (name a --config beside its shards, a snapshot in the Hugging Face cache, or a Hub \
             checkpoint whose headers answer)"
                .to_owned(),
        );
    };
    if let Some(held) = sparkflash_model::layout::matching(&input.architecture)
        .map_err(|error| error.to_string())?
    {
        return Ok(format!(
            "emit: nothing written; layout {:?} already describes this checkpoint\n",
            held.id
        ));
    }
    let dir = into.map_or_else(sparkflash_model::layout::cache_dir, Path::to_path_buf);
    let (id, path) = write_derived(input, tensors, &dir)?;
    Ok(format!(
        "emit: wrote layout {id:?} to {} ({} tensors read from {}); convert and serve read it{}\n",
        path.display(),
        tensors.len(),
        tensors.source,
        if into.is_some() {
            format!(
                " once it is in {}",
                sparkflash_model::layout::cache_dir().display()
            )
        } else {
            String::new()
        }
    ))
}

/// Derive `input`'s layout from `tensors` and write it as `dir/<id>.toml`, returning the id and
/// the path. A file already there is refused, never overwritten.
fn write_derived(
    input: &Input,
    tensors: &sparkflash_weights::tensor_index::TensorIndex,
    dir: &Path,
) -> Result<(String, std::path::PathBuf), String> {
    let architecture = &input.architecture;
    let config: serde_json::Value =
        serde_json::from_str(&input.text).map_err(|error| format!("config.json: {error}"))?;
    let text = sparkflash_ops::derived_layout::derive(architecture, &config, tensors)
        .map_err(|reason| format!("the base cannot derive this checkpoint's layout: {reason}"))?;
    let layout = sparkflash_model::layout::Layout::parse("the derived layout", &text)
        .map_err(|error| error.to_string())?;
    let path = dir.join(format!("{}.toml", layout.id));
    if path.exists() {
        return Err(format!(
            "{} exists; it is never overwritten (remove it to derive again)",
            path.display()
        ));
    }
    std::fs::create_dir_all(dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    std::fs::write(&path, &text).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok((layout.id, path))
}

/// Load a document from `--config`, the hub cache, or the Hub, in that order.
fn load(id: Option<&str>, config: Option<&Path>) -> Result<Input, String> {
    if let Some(path) = config {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let mut input = from_text(id, &text, format!("--config {}", path.display()))?;
        input.tensors =
            path.parent().and_then(
                |directory| match sparkflash_weights::tensor_index::read_local(directory) {
                    Ok(index) => Some(index),
                    Err(error) => {
                        eprintln!("sparkflash onboard: tensor index: {error}");
                        None
                    }
                },
            );
        return Ok(input);
    }
    let Some(id) = id else {
        return Err("no model id and no --config".to_owned());
    };
    if !sparkflash_weights::hub::is_model_id(id) {
        return Err(format!("{id:?} is not a Hugging Face model id"));
    }
    if let Some(directory) = sparkflash_weights::hub::cached_model_dir(id) {
        let path = directory.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let architecture = Architecture::from_checkpoint_dir(&directory)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let unmodelled = unmodelled(&text);
        let tensors = match sparkflash_weights::tensor_index::read_local(&directory) {
            Ok(index) => Some(index),
            Err(error) => {
                eprintln!("sparkflash onboard: tensor index: {error}");
                None
            }
        };
        return Ok(Input {
            id: Some(id.to_owned()),
            source: format!("hub cache {}", directory.display()),
            architecture,
            unmodelled,
            text,
            tensors,
        });
    }
    let text = fetch(id)?;
    let mut input = from_text(Some(id), &text, format!("the Hub ({id})"))?;
    input.tensors = match sparkflash_weights::tensor_index::read_hub(id, "main") {
        Ok(index) => Some(index),
        Err(error) => {
            eprintln!("sparkflash onboard: tensor index: {error}");
            None
        }
    };
    Ok(input)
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
        tensors: None,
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

/// Render the preview for one parsed checkpoint.
fn render(input: &Input) -> String {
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
    // A family with two releases is told apart by the checkpoint's layout (D199).
    let model = find_model_for(&architecture).unwrap_or(None);
    let arm = model
        .and_then(|model| sparkflash_model::arm_for_weights(&model.weights_id))
        .or_else(|| {
            ARMS.iter()
                .find(|arm| arm.families().contains(&canonical))
                .copied()
        });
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
                if conversion.converts() {
                    "converted"
                } else {
                    "direct"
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
    render_tensor_core(&mut out, architecture);
    render_scan(&mut out, input);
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
                    .insert(requirement.precision().name());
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

/// The tensor-core section `onboard` has always printed; the shared op library formats it.
fn render_tensor_core(out: &mut String, architecture: &Architecture) {
    out.push_str(&sparkflash_ops::parts::tensor_core_gap_report(
        architecture,
        TARGET,
    ));
}

/// The one scan report, in the same plain text the console's plain view prints.
fn scan_section(input: &Input) -> String {
    sparkflash_web::fit::scan_plain(
        &input.text,
        input
            .tensors
            .as_ref()
            .map(sparkflash_ops::TensorIndex::from_reader)
            .as_ref(),
        sparkflash_web::fit::SCAN_TARGETS,
        &WORLDS,
    )
}

/// Write the shared scan report; there is no second formatter here.
fn render_scan(out: &mut String, input: &Input) {
    out.push_str(&scan_section(input));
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
#[path = "../tests/support/dense_fixtures.rs"]
mod fixtures;

#[cfg(test)]
mod tests {
    use super::*;

    /// `fixture` written as a checkpoint under `root` and read back as `--config` reads it.
    fn onboarded(fixture: &fixtures::Fixture, root: &Path) -> Input {
        let checkpoint = root.join("checkpoint");
        fixtures::write_fixture(fixture, &checkpoint);
        load(None, Some(&checkpoint.join("config.json"))).expect("the fixture loads")
    }

    #[test]
    fn emit_writes_the_layout_serve_derives_for_every_derived_fixture() {
        for fixture in fixtures::derived_fixtures() {
            let root = tempfile::tempdir().expect("tempdir");
            let input = onboarded(&fixture, root.path());
            let tensors = input.tensors.as_ref().expect("the shards' headers read");
            let out = root.path().join("layouts");
            let (id, path) = write_derived(&input, tensors, &out).expect("the layout writes");
            let written = std::fs::read_to_string(&path).expect("the layout reads");
            assert_eq!(path, out.join(format!("{id}.toml")));
            // The headers alone derive what serve derives from the opened shards.
            let source =
                sparkflash_weights::safetensors::open_checkpoint(&root.path().join("checkpoint"))
                    .expect("the checkpoint opens");
            let served = sparkflash_ops::derived_layout::derive(
                &input.architecture,
                &fixture.config,
                &source,
            )
            .expect("serve derives it");
            assert_eq!(written, served, "{id}");
            sparkflash_model::layout::register_derived("an emitted layout", &written)
                .expect("the base registers the emitted layout");
            let again = write_derived(&input, tensors, &out).expect_err("never overwritten");
            assert!(again.contains("never overwritten"), "{again}");
        }
    }

    #[test]
    fn emit_refuses_without_headers_and_names_the_first_missing_part() {
        let root = tempfile::tempdir().expect("tempdir");
        let config = root.path().join("config.json");
        std::fs::write(
            &config,
            serde_json::to_string(&fixtures::gated().config).expect("renders"),
        )
        .expect("the config writes");
        let bare = load(None, Some(&config)).expect("a lone config loads");
        let refused = emit(&bare, Some(root.path())).expect_err("no headers, no layout");
        assert!(refused.contains("safetensors headers"), "{refused}");

        let mut input = onboarded(&fixtures::gated(), root.path());
        let tensors = input.tensors.take().expect("the shards' headers read");
        let kept = sparkflash_weights::tensor_index::TensorIndex::new(
            tensors.source.clone(),
            tensors
                .tensors
                .into_iter()
                .filter(|tensor| !tensor.name.ends_with("norm.weight"))
                .collect(),
        );
        let refused =
            write_derived(&input, &kept, &root.path().join("out")).expect_err("a part missing");
        assert!(refused.contains("cannot derive"), "{refused}");
        assert!(
            !root.path().join("out").exists(),
            "nothing written on a refusal"
        );
    }

    /// The committed Dory document, so the test opens no network and no checkpoint.
    const DORY: &str = include_str!(
        "../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
    );

    fn dory() -> Input {
        from_text(
            Some("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"),
            DORY,
            "test fixture".to_owned(),
        )
        .expect("the released Dory document parses")
    }

    fn preview() -> String {
        render(&dory())
    }

    #[test]
    fn the_preview_prints_the_scan_report_for_every_target_and_width() {
        let text = preview();
        for target in ["sm100", "sm120", "sm121"] {
            for world in WORLDS {
                assert!(
                    text.contains(&format!("scan report: {target} TP{world},")),
                    "no {target} TP{world} report in:\n{text}"
                );
            }
        }
        assert!(
            text.contains("coverage: tensors"),
            "no coverage in:\n{text}"
        );
        assert!(
            text.contains("tensor-core coverage at sm121:"),
            "no tensor-core section in:\n{text}"
        );
        assert!(text.contains("clean: "), "no clean line in:\n{text}");
        assert!(
            !text.contains("parts CATALOGUE has"),
            "the old gap section is still printed:\n{text}"
        );
    }

    #[test]
    fn onboard_and_the_console_plain_view_render_identical_text() {
        let input = dory();
        let text = render(&input);
        let console = sparkflash_web::fit::scan_plain(
            &input.text,
            None,
            sparkflash_web::fit::SCAN_TARGETS,
            &WORLDS,
        );
        assert_eq!(scan_section(&input), console);
        assert!(
            text.contains(&console),
            "onboard does not print the console's plain view verbatim:\n{text}"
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
}
