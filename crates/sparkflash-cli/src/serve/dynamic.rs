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

//! The dynamic serving path: any Hugging Face cached checkpoint whose `config.json` plans and
//! resolves.
//!
//! This is the path the issue calls the zero-code one. A model id that is not in
//! [sparkflash_model::release_cards] is resolved through [sparkflash_weights::hub], parsed by the shared
//! [Architecture], planned by [EnginePlan] and checked against the [KernelResolver]. Its descriptor
//! and prompt dialect come from the checkpoint's own `config.json` and `tokenizer.json`; its
//! profile is the canonical preset when the family matches one, else the typed default with the
//! process environment applied.
//!
//! Dory is served by its own arm with the checkpoint's own identity. Any other family is a
//! novel one: the base serves it as a device group when its layout opens there ([novel_route],
//! doc 11 C3a), and the rest, and an operator who opts out with [DENSE_DEVICE_ENV]`=0`, are
//! served by [super::dynamic_host::DynamicHostBackend], the CPU reference path that runs
//! [Architecture]'s parts. The boot line names why the host reference answers;
//! docs/arm-reference.md section 6 states the limits. The host reference answers one request at
//! a time.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use sparkflash_api::engine::InferenceEngine as ApiInferenceEngine;
use sparkflash_api::reply::Reply;
use sparkflash_kernels::images::CUDA_ARCH;
use sparkflash_model::numerics::ConfigKey;
use sparkflash_model::prompt::PromptError;
use sparkflash_model::{
    Architecture, Capabilities, ModelBackend, ModelDescriptor, ModelProfile, PromptCodec,
    SamplingPolicy, Target,
};
use sparkflash_ops::engine_plan::EnginePlan;
use sparkflash_ops::plan::KernelPhase;
use sparkflash_ops::resolver::{Availability, KernelResolver};

use super::dynamic_host::DynamicHostBackend;
use super::{ServeOptions, serve_with_seam};

/// A checkpoint resolved from `--model` or `--checkpoint`, with its execution plan.
pub(crate) struct DynamicCheckpoint {
    /// The snapshot or directory the weights come from.
    pub directory: PathBuf,
    /// The id the run advertises.
    pub model_id: String,
    /// The checkpoint's shared architecture.
    pub architecture: Architecture,
    /// The plan at this target and world.
    pub plan: EnginePlan,
}

/// Resolves `options` into a checkpoint and its plan.
///
/// # Errors
/// A missing model id, a cache miss, an unreadable configuration, or a plan that does not parse.
pub(crate) fn resolve(options: &ServeOptions) -> Result<DynamicCheckpoint, String> {
    let (directory, model_id) = resolve_directory(options)?;
    let architecture = Architecture::from_checkpoint_dir(&directory).map_err(|error| {
        format!(
            "--model {model_id}: {} is not a usable architecture: {error}",
            directory.join("config.json").display()
        )
    })?;
    let world = serving_world(options)?;
    let plan = EnginePlan::for_architecture(architecture.clone(), Target::Sm121, world, 0)
        .map_err(|error| format!("--model {model_id}: the execution plan: {error}"))?;
    Ok(DynamicCheckpoint {
        directory,
        model_id,
        architecture,
        plan,
    })
}

/// The world a dynamic run plans at: one node for the host path, and the group's world only when
/// the checkpoint belongs to a preset arm that has a group.
fn serving_world(options: &ServeOptions) -> Result<usize, String> {
    #[cfg(feature = "tp4-serve")]
    if let Some(tp4) = options.tp4.as_ref() {
        return Ok(tp4.world_size);
    }
    let _ = options;
    Ok(1)
}

/// The checkpoint directory the scan settled and the id it is served as (doc 11 S4, D231).
///
/// The scan resolves `--model` through the one hub resolver and sets the checkpoint, so a
/// dynamic serve always has one.
///
/// # Errors
/// No checkpoint, which only a synthetic serve has and which never reaches the dynamic path.
pub(crate) fn resolve_directory(options: &ServeOptions) -> Result<(PathBuf, String), String> {
    let checkpoint = options
        .checkpoint
        .as_deref()
        .ok_or_else(|| "no --model or --checkpoint to resolve".to_owned())?;
    Ok((
        sparkflash_serve::tp4::checkpoint_directory(checkpoint),
        options.deployment.served_id.clone(),
    ))
}

/// The hub id `model` names: a release's weight selector or id maps to the release's id, and
/// anything else is taken as a hub id.
pub(crate) fn served_id_for(model: &str) -> String {
    sparkflash_model::find_model(model)
        .map_or_else(|| model.to_owned(), |descriptor| descriptor.id.clone())
}

/// The id a checkpoint directory names: the hub repository folder when it is a cache snapshot,
/// else the directory's own name.
pub(crate) fn directory_id(directory: &Path) -> String {
    for ancestor in directory.ancestors() {
        if let Some(name) = ancestor.file_name().and_then(std::ffi::OsStr::to_str)
            && let Some(id) = sparkflash_weights::hub::folder_id(name)
        {
            return id;
        }
    }
    directory.file_name().map_or_else(
        || directory.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Every unresolved requirement, each naming its part, rank-local geometry and precision.
///
/// The resolver's own [sparkflash_ops::resolver::ResolveError] carries no geometry, so this walks
/// the plan's requirements and asks each one in both passes. It is the boot gate and the
/// `EXIT_REFUSED` payload the issue asks for: never a silent fall-through to another model's
/// loader.
#[must_use]
pub(crate) fn failures(plan: &EnginePlan, availability: Availability) -> Vec<String> {
    let resolver = KernelResolver::new(Target::Sm121, availability);
    let mut failures = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for requirement in plan.requirements() {
        for phase in [KernelPhase::Prefill, KernelPhase::Decode] {
            if let Err(error) = resolver.resolve_for(requirement, phase) {
                let geometry = geometry_summary(&requirement.geometry);
                let reason = if error.reasons.is_empty() {
                    "no catalogue entry".to_owned()
                } else {
                    error.reasons.join("; ")
                };
                let line = format!(
                    "{} [{geometry}] at {} ({} pass): {reason}",
                    requirement.part,
                    requirement.precision().name(),
                    phase.name()
                );
                if seen.insert(line.clone()) {
                    failures.push(line);
                }
            }
        }
    }
    failures
}

fn geometry_summary(geometry: &sparkflash_ops::plan::PartGeometry) -> String {
    let mut fields = Vec::new();
    for (name, value) in [
        ("hidden", geometry.hidden),
        ("rows", geometry.rows),
        ("intermediate", geometry.intermediate),
        ("heads", geometry.heads),
        ("kv_heads", geometry.kv_heads),
        ("head_dim", geometry.head_dim),
        ("experts", geometry.experts),
        ("top_k", geometry.top_k),
        ("positions", geometry.positions),
        ("vocab", geometry.vocab),
        ("world", geometry.world),
        ("rank", geometry.rank),
    ] {
        if value != 0 {
            fields.push(format!("{name}={value}"));
        }
    }
    fields.join(", ")
}

/// The Qwen ChatML codec with Dory's own released template on top.
///
/// Dory shares ChatML's turn tokens and Qwen's tokenizer machinery, but not its prompt: the
/// released Dory template opens an empty system turn, never injects a reasoning-effort
/// instruction, and uses its own thinking markers on history. Delegating tokenization while
/// rendering Dory's template keeps both halves testable.
struct DoryCodec {
    inner: sparkflash_api::qwen_codec::QwenCodec,
}

impl PromptCodec for DoryCodec {
    fn encode_chat(&self, request: &serde_json::Value) -> Result<Vec<u32>, PromptError> {
        let text = sparkflash_model_dory::prompt::render_chat(request)?;
        self.inner.encode_text(&text, false)
    }

    fn encode_text(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, PromptError> {
        self.inner.encode_text(text, add_special_tokens)
    }

    fn decode(&self, ids: &[u32]) -> Option<String> {
        self.inner.decode(ids)
    }

    fn token_str(&self, id: u32) -> Option<String> {
        self.inner.token_str(id)
    }

    fn vision_codec(&self) -> Option<Arc<dyn sparkflash_model::vision::VisionCodec>> {
        self.inner.vision_codec()
    }
}

/// The tokenizer a run reads: an explicit --tokenizer wins over the one beside the weights; a
/// run without it reads the checkpoint's own tokenizer.json.
fn tokenizer_path(
    directory: &Path,
    architecture: &Architecture,
    configured: Option<&Path>,
) -> Result<PathBuf, String> {
    let tokenizer = configured.map_or_else(
        || directory.join("tokenizer.json"),
        std::path::Path::to_path_buf,
    );
    if !tokenizer.is_file() {
        return Err(match configured {
            Some(path) => format!(
                "--tokenizer {} does not exist (the checkpoint is {})",
                path.display(),
                directory.display()
            ),
            None => format!(
                "--model {} needs --tokenizer FILE, or a tokenizer.json beside the checkpoint at {}",
                architecture.family,
                tokenizer.display()
            ),
        });
    }
    Ok(tokenizer)
}

/// Dory's codec (D172: Dory stays as it is): its released template over ChatML's turns. Dory's ChatML tokenizer has
/// no Qwen <|endoftext|> or image delimiters, and its template is not Qwen's: it opens an empty
/// system turn and never injects a reasoning-effort instruction.
fn dory_codec(
    directory: &Path,
    architecture: &Architecture,
    configured: Option<&Path>,
) -> Result<Arc<dyn PromptCodec>, String> {
    let tokenizer = tokenizer_path(directory, architecture, configured)?;
    let inner = sparkflash_api::qwen_codec::QwenCodec::chatml_from_path_with_architecture(
        &tokenizer,
        architecture,
    )?;
    Ok(Arc::new(DoryCodec { inner }))
}

/// The prompt codec of a checkpoint (D173, doc 11 P6): its own chat template, or the format its
/// layout names, or a refusal ([sparkflash_api::prompt_source::open]). Dory never comes here
/// ([dory_codec]).
pub(super) fn codec(
    directory: &Path,
    architecture: &Architecture,
    configured: Option<&Path>,
) -> Result<Arc<dyn PromptCodec>, String> {
    if super::deployment::recurrent(architecture)? {
        return Err(format!(
            "{}: Dory builds its own codec (D172: Dory stays as it is); the shared prompt source does not serve it",
            directory.display()
        ));
    }
    let tokenizer = tokenizer_path(directory, architecture, configured)?;
    prompt_source(directory, &tokenizer, architecture)
}

/// `sparkflash prompt`'s codec: the prompt serve builds for the checkpoint (Dory's own, for
/// Dory).
pub(crate) fn prompt_codec(
    directory: &Path,
    configured: Option<&Path>,
) -> Result<Arc<dyn PromptCodec>, String> {
    let architecture = Architecture::from_checkpoint_dir(directory)
        .map_err(|error| format!("{}: {error}", directory.display()))?;
    if super::deployment::recurrent(&architecture)? {
        return dory_codec(directory, &architecture, configured);
    }
    codec(directory, &architecture, configured)
}

/// DeepSeek's encoder port, the `dsml` prompt format, following the encoder release the
/// checkpoint ships beside its tokenizer (the boot line names it).
fn open_dsml(path: &Path, _: &Architecture) -> Result<Arc<dyn PromptCodec>, String> {
    let (release, line) = sparkflash_engine::encoding::Release::beside(path)?;
    let tokenizer = sparkflash_engine::encoding::load_hf_tokenizer(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    eprintln!("sparkflash serve: {line}");
    Ok(Arc::new(
        sparkflash_engine::encoding::TokenizerSeam::new(tokenizer).with_release(release),
    ))
}

/// The built-in prompt formats a layout may name: the api's, and DeepSeek's from its crate.
const DSML: sparkflash_api::dialect::DialectEntry = sparkflash_api::dialect::DialectEntry {
    name: "dsml",
    variables: &[
        "thinking",
        "enable_thinking",
        "reasoning_effort",
        "drop_thinking",
    ],
    open: open_dsml,
};

/// A checkpoint's prompt by doc 11's precedence (D173: the checkpoint's own chat template builds the prompt), its source named on the boot line.
pub(super) fn prompt_source(
    directory: &Path,
    tokenizer: &Path,
    architecture: &Architecture,
) -> Result<Arc<dyn PromptCodec>, String> {
    let layout =
        sparkflash_model::layout::matching(architecture).map_err(|error| error.to_string())?;
    let mut dialects = sparkflash_api::dialect::API_DIALECTS.to_vec();
    dialects.push(DSML);
    let inputs = sparkflash_api::prompt_source::SourceInputs {
        directory,
        tokenizer,
        architecture,
        layout: layout.as_ref(),
        dialects: &dialects,
    };
    let source = sparkflash_api::prompt_source::open(&inputs)?;
    eprintln!("sparkflash serve: {}", source.origin.boot_line());
    Ok(source.codec)
}

/// Refuses a profile asking for a strategy `architecture`'s ledger states off (the ledger its
/// layout names, or the dense one): a ledger whose decode is the row GEMV refuses the
/// tensor-core switch ([sparkflash_model::ArmLedger::refuse_profile], doc 11 S2b).
fn check_ledger(architecture: &Architecture, profile: &ModelProfile) -> Result<(), String> {
    let layout =
        sparkflash_model::layout::matching(architecture).map_err(|error| error.to_string())?;
    sparkflash_model::ledger::of_layout(layout.as_ref())?.refuse_profile(profile)
}

/// Serves a dynamically resolved checkpoint.
///
/// Dory is served by its arm, with the checkpoint's own id, window and tokenizer. Any other
/// resolved family reaches here only when the base does not take it ([novel_route]), and is
/// served by the CPU reference host backend ([serve_host]).
///
/// # Errors
/// The resolution or plan failed, the plan has unresolved parts (the exact list is returned),
/// the tokenizer cannot be named, or the backend cannot open.
/// The format a checkpoint's replies are read in, probed from its own prompt codec (doc 11 T1),
/// announced on the boot line.
pub(crate) fn checkpoint_reply(
    seam: &dyn PromptCodec,
    architecture: &Architecture,
) -> Result<Reply, String> {
    let reply = Reply::for_checkpoint(seam, architecture)?;
    eprintln!("sparkflash serve: reply format {}", reply.name());
    Ok(waive_the_tools_refusal(reply))
}

/// `reply` with a plain reply's tools refusal waived when SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS=1:
/// a request that offers tools to a model that never writes a call is then served, with any call
/// text left in the content, and the boot line says so.
pub(crate) fn waive_the_tools_refusal(reply: Reply) -> Reply {
    let waived = std::env::var("SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS").as_deref() == Ok("1");
    if reply.format().is_none() && waived {
        eprintln!(
            "sparkflash serve: SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS=1: requests that offer tools \
             are served with any call text left as content"
        );
        return reply.waiving_the_tools_refusal();
    }
    reply
}

/// The served media policy (doc 11 V2): video and audio parts refused by name, or removed
/// under SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS=1, which the boot line then says.
pub(crate) fn media_policy() -> sparkflash_api::media::MediaPolicy {
    let policy = sparkflash_api::media::MediaPolicy::from_env();
    if policy.ignores() {
        eprintln!(
            "sparkflash serve: SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS=1: video and audio content \
             parts are removed and the rest of the request is served"
        );
    }
    policy
}

pub(crate) fn serve(options: &ServeOptions) -> Result<ExitCode, String> {
    // The route (the base or this host reference) was chosen as the arguments parsed, for a
    // --checkpoint and for a --model id the hub cache resolved alike.
    let checkpoint = resolve(options)?;
    // The layout's recurrence schedule hands the release to its own crate (D172: Dory stays as it is), which runs
    // on the device when this build carries its cubins and on its CPU host reference otherwise.
    let recurrent = options.deployment.walk == super::deployment::Walk::Recurrence;
    let on_device = recurrent && sparkflash_model_dory::DoryDeviceBackend::available();
    let unresolved = if on_device {
        // The catalogue resolver sorts canonical entries first, so a Dory plan can resolve
        // through a Qwen image. Check the Dory image's own symbol list before advertising it.
        sparkflash_ops::parts::dynamic_device_arm(&checkpoint.architecture)?;
        failures(&checkpoint.plan, Availability::Catalogue)
    } else {
        // The host reference is the executor for a novel family the base does not take. The
        // CUDA catalogue answers a different question (whether a kernel image carries the part)
        // and used to over-accept a catalogue-shaped MLA while refusing a host-runnable GQA at
        // another hidden width.
        let parts = crate::dynamic::unsupported_parts(&checkpoint.architecture);
        if parts.is_empty() {
            Vec::new()
        } else {
            vec![format!(
                "the host reference path does not execute: {}",
                parts
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )]
        }
    };
    if !unresolved.is_empty() {
        return Err(format!(
            "--model {} resolves to a plan this build cannot execute at TP{} on sm121: {}",
            checkpoint.model_id,
            serving_world(options)?,
            unresolved.join("; ")
        ));
    }
    let window = checkpoint.architecture.max_position_embeddings;
    let context = options
        .context
        .unwrap_or(if window == 0 { 4096 } else { window });
    if context == 0 || (window != 0 && context > window) {
        return Err(format!(
            "context limit {context} is outside 1..={window} for {}",
            checkpoint.model_id
        ));
    }
    // Dory builds its own codec in its own branch (D172: Dory stays as it is); every other family goes through the
    // shared codec choice.
    let (seam, reply) = if recurrent {
        let seam = dory_codec(
            &checkpoint.directory,
            &checkpoint.architecture,
            options.tokenizer.as_deref(),
        )?;
        // Dory's reply is named, not probed: its codec stays in its crate (D172).
        let reply = Reply::named("tool_call_function").map_err(|error| error.to_string())?;
        (seam, reply)
    } else {
        let seam = codec(
            &checkpoint.directory,
            &checkpoint.architecture,
            options.tokenizer.as_deref(),
        )?;
        let reply = checkpoint_reply(seam.as_ref(), &checkpoint.architecture)?;
        (seam, reply)
    };
    // A canonical family's served descriptor takes its capabilities from the registry, so the
    // dynamic route does not re-advertise a control the arm's template does not consume.
    let capabilities = sparkflash_model::find_model_for(&checkpoint.architecture)?
        .map_or(Capabilities::ALL, |model| model.capabilities);
    let descriptor = ModelDescriptor::from_architecture(
        checkpoint.model_id.clone(),
        &checkpoint.architecture,
        context,
        capabilities,
    );
    // The layout's whole profile (doc 11 S3b); a synthetic serve never reaches here.
    let profile = options.deployment.install_profile()?.unwrap_or_default();
    check_ledger(&checkpoint.architecture, &profile)?;
    eprintln!(
        "sparkflash serve: dynamic plan {}",
        checkpoint.plan.boot_summary()
    );
    // A --tp4-rank group on this path is the base's, chosen before it (doc 11 C3a); the host
    // reference and Dory's arm run as one process or Dory's --recurrence-rank group.
    #[cfg(feature = "tp4-serve")]
    if options.tp4.is_some() {
        return Err(format!(
            "--model {} is a {} checkpoint served by one process: drop the --tp4-rank flags{}",
            checkpoint.model_id,
            checkpoint.plan.family(),
            if recurrent {
                " (its group is --recurrence-rank)"
            } else {
                ""
            }
        ));
    }
    if !recurrent {
        return serve_host(checkpoint, descriptor, seam, reply, context, options);
    }
    match options.recurrence.as_ref() {
            #[cfg(feature = "cuda")]
            Some(group) => super::recurrence::serve(
                checkpoint, descriptor, seam, reply, context, options, group,
            ),
            #[cfg(not(feature = "cuda"))]
            Some(_) => Err(
                "--recurrence-rank runs the Dory device arm over NCCL, and this build has no cuda feature"
                    .to_owned(),
            ),
        None => serve_dory_host(checkpoint, descriptor, seam, reply, context, options),
    }
}

/// The variable that chooses where a checkpoint no registration names runs: unset serves it on
/// the base when the base takes it (refusing a run without the group's flags, which names them)
/// and states why the host reference answers otherwise, `1` requires the base (a checkpoint it
/// does not take is a boot refusal), and `0` keeps the host reference.
pub(crate) const DENSE_DEVICE_ENV: &str = "SPARKFLASH_DENSE_DEVICE";

/// What [DENSE_DEVICE_ENV] asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseDevice {
    /// The base when it takes the checkpoint, else the host reference with the reason.
    Prefer,
    /// The base, or a refusal.
    Require,
    /// The host reference.
    Off,
}

fn dense_device(value: Option<&str>) -> Result<DenseDevice, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(DenseDevice::Prefer),
        Some("1" | "on" | "true") => Ok(DenseDevice::Require),
        Some("0" | "off" | "false") => Ok(DenseDevice::Off),
        Some(other) => Err(format!(
            "{DENSE_DEVICE_ENV}={other:?} is neither 1 (require the base) nor 0 (serve on the host \
             reference); unset it to prefer the base"
        )),
    }
}

/// Where a checkpoint no registration names is served (doc 11 C3a).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NovelRoute {
    /// This process is a rank of the base's device group.
    Base,
    /// The CPU host reference, for the reason given.
    Host(String),
}

/// Routes a checkpoint no registration names, as a rank of `group` (world, rank) or as one
/// process: the base serves it when its layout (a shipped or cached file, else one derived from
/// its headers and registered for this process: a layout derived from the shared naming, D137) plans and its description opens to the
/// base's values; else the host reference, which is one process, serves it, naming why.
///
/// # Errors
/// [DENSE_DEVICE_ENV] set to neither value; a checkpoint the base takes asked for without the
/// group's flags (the refusal names them); a group the base does not take, or `=0` with a group
/// (the host reference runs on one rank); `=1` and a checkpoint the base does not take.
pub(crate) fn novel_route(
    directory: &Path,
    config: &str,
    architecture: &Architecture,
    group: Option<(usize, usize)>,
) -> Result<NovelRoute, String> {
    let wanted = dense_device(std::env::var(DENSE_DEVICE_ENV).ok().as_deref())?;
    route_as(wanted, directory, config, architecture, group)
}

/// [novel_route], with [DENSE_DEVICE_ENV] already read.
fn route_as(
    wanted: DenseDevice,
    directory: &Path,
    config: &str,
    architecture: &Architecture,
    group: Option<(usize, usize)>,
) -> Result<NovelRoute, String> {
    let shown = directory.display();
    if wanted == DenseDevice::Off {
        return match group {
            Some(_) => Err(format!(
                "--checkpoint {shown}: {DENSE_DEVICE_ENV}=0 keeps the host reference, which runs \
                 on one rank; drop the --tp4-rank flags or unset it"
            )),
            None => Ok(NovelRoute::Host(format!("{DENSE_DEVICE_ENV}=0"))),
        };
    }
    let (world, rank) = group.unwrap_or((1, 0));
    match (
        opens_on_base(directory, config, architecture, world, rank),
        group,
    ) {
        (Ok(()), Some(_)) => Ok(NovelRoute::Base),
        (Ok(()), None) => Err(format!(
            "--checkpoint {shown} serves on the base as a device group: pass --checkpoint \
             {shown} --tp4-rank 0 --tp4-world-size 1 for one Spark, or launch it with \
             scripts/serve-four-node.sh; {DENSE_DEVICE_ENV}=0 keeps the host reference"
        )),
        (Err(reason), _) if wanted == DenseDevice::Require => Err(format!(
            "--checkpoint {shown}: {DENSE_DEVICE_ENV}=1 requires the base: {reason}"
        )),
        (Err(reason), Some(_)) => Err(format!(
            "--checkpoint {shown}: the base does not take it ({reason}), and the host reference \
             runs on one rank; drop the --tp4-rank flags"
        )),
        (Err(reason), None) => Ok(NovelRoute::Host(reason)),
    }
}

/// Whether the base opens `directory` at `world` and `rank`: its layout registered (derived when
/// no file describes it), every row placed in a resident group (what its converter shards by),
/// planned, and its description read to the base's values.
pub(crate) fn opens_on_base(
    directory: &Path,
    config: &str,
    architecture: &Architecture,
    world: usize,
    rank: usize,
) -> Result<(), String> {
    let value: serde_json::Value =
        serde_json::from_str(config).map_err(|error| format!("config.json: {error}"))?;
    let source = sparkflash_weights::safetensors::open_checkpoint(directory)
        .map_err(|error| format!("{}: {error}", directory.display()))?;
    sparkflash_ops::derived_layout::register(architecture, &value, &source)?;
    sparkflash_device::converted::described_classes(architecture)?;
    let plan =
        EnginePlan::walk_from_path(&directory.join("config.json"), Target::Sm121, world, rank)
            .map_err(|error| error.to_string())?;
    sparkflash_forward::plan::values_from_plan(&plan)
        .map(|_| ())
        .map_err(|error| error.to_string())
}

/// States on the boot log that `subject` runs on the host reference, and why.
pub(crate) fn announce_host(subject: &str, reason: &str) {
    eprintln!("sparkflash serve: {subject} runs on the host reference, not the base: {reason}");
}

/// The lanes a device arm that fuses them steps (Dory's one-process arm): `--concurrency` when
/// given, else the profile's `runtime.concurrency` (`SPARKFLASH_LANES`), else the shared default
/// ([sparkflash_model::GROUP_LANES]). `--concurrency 1` keeps one lane, which still keeps its
/// conversation between requests.
///
/// # Errors
/// A flag and a profile that ask for different lanes.
fn fused_lanes(flag: Option<usize>, profile: Option<usize>) -> Result<usize, String> {
    match (flag, profile) {
        (Some(flag), Some(profile)) if flag != profile => Err(format!(
            "--concurrency {flag} and the profile's runtime.concurrency = {profile} ask the device \
             arm for different lanes; give one"
        )),
        (Some(lanes), _) | (None, Some(lanes)) => Ok(lanes),
        (None, None) => Ok(sparkflash_model::GROUP_LANES),
    }
}

fn serve_host(
    checkpoint: DynamicCheckpoint,
    descriptor: ModelDescriptor,
    seam: Arc<dyn PromptCodec>,
    reply: Reply,
    context: usize,
    options: &ServeOptions,
) -> Result<ExitCode, String> {
    let source = sparkflash_weights::safetensors::open_checkpoint(&checkpoint.directory)
        .map_err(|error| format!("{}: {error}", checkpoint.directory.display()))?;
    let backend = DynamicHostBackend::open(
        descriptor.clone(),
        Arc::new(checkpoint.architecture),
        Arc::new(source),
        context,
    )
    .map_err(|error| format!("--model {}: {error}", checkpoint.model_id))?;
    let banner = format!(
        "{} ({}) at TP=1 on {}, context {context}, dynamic host reference",
        descriptor.id,
        descriptor.weights_id,
        checkpoint.directory.display()
    );
    let sampling = super::sampling::served(
        Some(&checkpoint.directory),
        &sparkflash_model::active_profile().sampling,
    )?;
    serve_backend(
        Box::new(backend),
        descriptor,
        seam,
        reply,
        sampling,
        options,
        &banner,
    )
}

/// Serves `backend` behind HTTP through the generic host driver, read as `reply`, under the TP=1
/// numerics key; `banner` is the boot line's description of what answers.
pub(crate) fn serve_backend(
    backend: Box<dyn ModelBackend>,
    descriptor: ModelDescriptor,
    seam: Arc<dyn PromptCodec>,
    reply: Reply,
    sampling: Arc<SamplingPolicy>,
    options: &ServeOptions,
    banner: &str,
) -> Result<ExitCode, String> {
    serve_backend_world(
        backend, descriptor, seam, reply, sampling, options, banner, 1,
    )
}

/// Serves `backend` behind HTTP in a group of `world` ranks, under that group's numerics key.
///
/// The single-process path is [serve_backend] with `world = 1`; a four-rank device arm names its
/// own world so the boot line's numerics identity is the configuration that actually answered.
/// The driver is the generic host driver ([`sparkflash_serve::HostDriver`]): one session a
/// concurrent request, under the operator's own output cap and concurrency, read as `reply` (its
/// format's layer over the driver, or the router's DSML parser). Every path that serves a
/// [`ModelBackend`] serves it here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn serve_backend_world(
    backend: Box<dyn ModelBackend>,
    descriptor: ModelDescriptor,
    seam: Arc<dyn PromptCodec>,
    reply: Reply,
    sampling: Arc<SamplingPolicy>,
    options: &ServeOptions,
    banner: &str,
    world: usize,
) -> Result<ExitCode, String> {
    let ceiling = options.output_ceiling(descriptor.max_output_tokens);
    super::kv_pool::check_bound(options)?;
    let driver = sparkflash_serve::HostDriver::start(
        backend,
        Arc::clone(&seam),
        sparkflash_serve::HostOptions {
            max_tokens: ceiling,
            concurrency: options.concurrency,
            ..sparkflash_serve::HostOptions::default()
        }
        .with_env()?,
    )?;
    let metrics = driver.metrics();
    println!("sparkflash serve: {banner}");
    let driver: Arc<dyn ApiInferenceEngine> = Arc::new(driver);
    let numerics = ConfigKey::tp(descriptor.id.clone(), world, options.numerics, CUDA_ARCH)
        .describing(options.deployment.description.clone());
    Ok(serve_with_seam(
        driver, metrics, seam, None, options, descriptor, numerics, reply, sampling,
    ))
}

/// Serves a Dory checkpoint through its device arm, or the host reference when this build has
/// no cubin.
fn serve_dory_host(
    checkpoint: DynamicCheckpoint,
    descriptor: ModelDescriptor,
    seam: Arc<dyn PromptCodec>,
    reply: Reply,
    context: usize,
    options: &ServeOptions,
) -> Result<ExitCode, String> {
    let config = sparkflash_model_dory::DoryConfig::from_checkpoint_dir(&checkpoint.directory)
        .map_err(|error| {
            format!(
                "--model {}: {}: {error}",
                checkpoint.model_id,
                checkpoint.directory.join("config.json").display()
            )
        })?;
    let device = sparkflash_model_dory::DoryDeviceBackend::available();
    // The single-process device arm serves on the shared tick engine, so its seams are the
    // engine's: the lanes below are the device's, and the host's reference keeps its own.
    let mut options = options.clone();
    let backend: Box<dyn ModelBackend> = if device {
        let mut backend = sparkflash_model_dory::DoryDeviceBackend::open_with_descriptor(
            &checkpoint.directory,
            descriptor.clone(),
            context,
        )
        .map_err(|error| format!("--model {}: {error}", checkpoint.model_id))?;
        let lanes = fused_lanes(
            options.concurrency_set.then_some(options.concurrency),
            sparkflash_model::active_profile().runtime.concurrency,
        )?;
        super::kv_pool::install(&options, "dory device", &checkpoint.directory)?;
        backend
            .enable_fusion(lanes)
            .map_err(|error| format!("--model {}: {error}", checkpoint.model_id))?;
        options.concurrency = lanes;
        Box::new(backend)
    } else {
        let source = sparkflash_weights::safetensors::open_checkpoint(&checkpoint.directory)
            .map_err(|error| format!("{}: {error}", checkpoint.directory.display()))?;
        Box::new(
            sparkflash_model_dory::DoryHostBackend::open(
                descriptor.clone(),
                config,
                &source,
                context,
            )
            .map_err(|error| format!("--model {}: {error}", checkpoint.model_id))?,
        )
    };
    let reference = if device {
        format!("device arm on {} lanes", options.concurrency)
    } else {
        "host reference".to_owned()
    };
    let banner = format!(
        "{} ({}) at TP=1 on {}, context {context}, Dory {reference}",
        descriptor.id,
        descriptor.weights_id,
        checkpoint.directory.display(),
    );
    // Dory keeps today's sampling (D172: Dory stays as it is).
    serve_backend(
        backend,
        descriptor,
        seam,
        reply,
        super::sampling::todays()?,
        &options,
        &banner,
    )
}

#[cfg(test)]
mod tests {
    use super::{DenseDevice, NovelRoute, check_ledger, dense_device, fused_lanes, route_as};
    use sparkflash_model::Target;
    use sparkflash_ops::engine_plan::EnginePlan;

    #[test]
    fn inkling_takes_tensor_core_decode_either_way() {
        let architecture = sparkflash_model::Architecture::from_json(include_str!(
            "../../../../models/configs/inkling2_small.hf.json"
        ))
        .expect("the carried Inkling config parses");
        let carried = sparkflash_model::profiles::named("inkling2_small").expect("the profile");
        for value in ["on", "off"] {
            let mut profile = carried.clone();
            profile
                .apply_env(|name| match name {
                    "SPARKFLASH_DECODE_MMA" => Some(value.to_owned()),
                    _ => None,
                })
                .expect("the switch parses");
            check_ledger(&architecture, &profile)
                .unwrap_or_else(|error| panic!("SPARKFLASH_DECODE_MMA={value}: {error}"));
        }
        check_ledger(&architecture, &carried).expect("the carried Inkling profile boots");
    }

    /// Dory's ledger states its decode on the warp-dot row kernels, so the tensor-core switch is
    /// refused by the ledger's row; the carried profile boots.
    #[test]
    fn dorys_ledger_refuses_the_tensor_core_switch() {
        let architecture = sparkflash_model::Architecture::from_json(include_str!(
            "../../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
        ))
        .expect("the carried Dory config parses");
        let carried = sparkflash_model::profiles::named("dory1_0_4b_bf16").expect("the profile");
        check_ledger(&architecture, &carried).expect("the carried Dory profile boots");
        let mut on = carried;
        on.decode.tensor_cores = Some(true);
        let refused = check_ledger(&architecture, &on).expect_err("Dory decodes on row kernels");
        assert!(
            refused.contains("the Dory ledger states tensor-core decode off"),
            "{refused}"
        );
    }

    #[test]
    fn a_fused_arms_lanes_are_the_flag_the_profile_or_the_shared_default() {
        assert_eq!(fused_lanes(None, None), Ok(sparkflash_model::GROUP_LANES));
        assert_eq!(fused_lanes(Some(1), None), Ok(1));
        assert_eq!(fused_lanes(None, Some(8)), Ok(8));
        assert_eq!(fused_lanes(Some(8), Some(8)), Ok(8));
        assert!(fused_lanes(Some(2), Some(8)).is_err());
    }

    /// A novel checkpoint the base does not take (here: no weights to open) runs on the host
    /// reference alone, saying why; asked for as a group, or required on the base, it is
    /// refused, and `=0` keeps the host reference, which runs on one rank (doc 11 C3a).
    #[test]
    fn a_checkpoint_the_base_does_not_take_is_the_host_references_alone() {
        let config =
            include_str!("../../../sparkflash-model/config/qwen36_flash_35b_a3b_fp8.hf.json");
        let architecture =
            sparkflash_model::Architecture::from_json(config).expect("the config parses");
        let directory = tempfile::tempdir().expect("an empty checkpoint");
        let route =
            |wanted, group| route_as(wanted, directory.path(), config, &architecture, group);
        assert!(matches!(
            route(DenseDevice::Prefer, None),
            Ok(NovelRoute::Host(_))
        ));
        assert_eq!(
            route(DenseDevice::Off, None),
            Ok(NovelRoute::Host("SPARKFLASH_DENSE_DEVICE=0".to_owned()))
        );
        for (wanted, group, named) in [
            (
                DenseDevice::Prefer,
                Some((1, 0)),
                "drop the --tp4-rank flags",
            ),
            (
                DenseDevice::Require,
                None,
                "SPARKFLASH_DENSE_DEVICE=1 requires the base",
            ),
            (DenseDevice::Off, Some((4, 1)), "runs on one rank"),
        ] {
            let refused = route(wanted, group).expect_err("refused");
            assert!(refused.contains(named), "{wanted:?} {group:?}: {refused}");
        }
    }

    #[test]
    fn the_dense_device_switch_prefers_requires_or_refuses() {
        assert_eq!(dense_device(None), Ok(DenseDevice::Prefer));
        assert_eq!(dense_device(Some(" ")), Ok(DenseDevice::Prefer));
        assert_eq!(dense_device(Some("1")), Ok(DenseDevice::Require));
        assert_eq!(dense_device(Some("0")), Ok(DenseDevice::Off));
        assert_eq!(dense_device(Some("off")), Ok(DenseDevice::Off));
        // A value it does not know is refused, not read as either answer.
        let refused = dense_device(Some("maybe")).expect_err("an unknown value is refused");
        assert!(refused.contains("SPARKFLASH_DENSE_DEVICE"), "{refused}");
    }

    #[test]
    fn only_dorys_release_leaves_the_base_for_its_crate() {
        // Every other released family serves on the base (doc 11 C2b), whose boot check judges
        // its parts; a novel family is the base's, or the host reference's when the base refuses
        // it. The one hand-off is the layout's recurrence schedule (D172: Dory stays as it is), not a family name.
        for (name, config) in [
            (
                "glm",
                include_str!("../../../../models/configs/glm53_flash.hf.json"),
            ),
            (
                "inkling",
                include_str!("../../../../models/configs/inkling2_small.hf.json"),
            ),
            (
                "qwen3.8",
                include_str!("../../../../models/configs/qwen38_flash_next_nvfp4.hf.json"),
            ),
            (
                "qwen4",
                include_str!("../../../../models/configs/qwen4_35b_a3b_fp8.hf.json"),
            ),
            (
                "deepseek",
                include_str!("../../../sparkflash-engine/config/deepseek_v41_flash.released.json"),
            ),
        ] {
            let architecture = sparkflash_model::Architecture::from_json(config).expect(name);
            assert_eq!(
                super::super::deployment::recurrent(&architecture),
                Ok(false),
                "{name}"
            );
        }
        let dory = sparkflash_model::Architecture::from_json(include_str!(
            "../../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
        ))
        .expect("Dory's released config parses");
        assert_eq!(super::super::deployment::recurrent(&dory), Ok(true));
    }

    #[test]
    fn a_dory_checkpoint_never_reaches_the_shared_codec_selection() {
        // Dory stays as it is (D172): it builds its codec in its own branch (dory_codec); the shared choice refuses it
        // even when its tokenizer carries ChatML's markers.
        let config = include_str!(
            "../../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
        );
        let architecture =
            sparkflash_model::Architecture::from_json(config).expect("the Dory config parses");
        let directory = tempfile::tempdir().expect("a temporary checkpoint");
        let tokenizer = directory.path().join("tokenizer.json");
        let added: Vec<_> = [
            sparkflash_api::qwen_codec::IM_START,
            sparkflash_api::qwen_codec::IM_END,
        ]
        .iter()
        .enumerate()
        .map(|(id, content)| {
            serde_json::json!({"id": id, "content": content, "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false})
        })
        .collect();
        std::fs::write(
            &tokenizer,
            serde_json::json!({"added_tokens": added, "model": {"type": "WordLevel",
                "vocab": {"a": 9}, "unk_token": "a"}})
            .to_string(),
        )
        .expect("the tokenizer is written");
        let refused = super::codec(directory.path(), &architecture, Some(&tokenizer))
            .err()
            .expect("the shared choice refuses Dory");
        assert!(refused.contains("D172"), "{refused}");
    }

    #[test]
    fn dory_plans_at_tp1_and_names_the_host_path() {
        const CONFIG: &str = include_str!(
            "../../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
        );
        let plan =
            EnginePlan::from_json(CONFIG, Target::Sm121, 1, 0).expect("the Dory checkpoint plans");
        assert_eq!(plan.family(), "dory");
        assert_eq!(plan.architecture().layers.len(), 36);
        assert!(plan.architecture().looped.is_some());
        assert_eq!(
            sparkflash_model::layout::matching(plan.architecture())
                .expect("the layouts load")
                .and_then(|layout| layout.profile)
                .as_deref(),
            Some("dory1_0_4b_bf16")
        );
    }
}
