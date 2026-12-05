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
//! [sparkflash_model::MODELS] is resolved through [sparkflash_weights::hub], parsed by the shared
//! [Architecture], planned by [EnginePlan] and checked against the [KernelResolver]. Its descriptor
//! and prompt dialect come from the checkpoint's own `config.json` and `tokenizer.json`; its
//! profile is the canonical preset when the family matches one, else the typed default with the
//! process environment applied.
//!
//! A resolved preset family is served by its existing device arm with the checkpoint's own
//! identity. Any other family that is the dense grouped-query decoder the shared dense arm
//! executes ([sparkflash_ops::parts::dense_device_refusal]) is served on the device by
//! [sparkflash_model_dense::DenseDeviceBackend], with no code of its own; the rest, and an
//! operator who opts out with [DENSE_DEVICE_ENV]`=0`, are served by
//! [super::dynamic_host::DynamicHostBackend], the CPU reference path that runs [Architecture]'s
//! parts. The boot line names which one answers and, on the host, why the device arm did not;
//! docs/arm-reference.md section 6 states the limits. The dense arm serves on the shared
//! [sparkflash_runtime::TickEngine] with [dense_lanes] lanes; the host reference answers one
//! request at a time and refuses `--concurrency` and `--fuse-batch`.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use sparkflash_api::reply::Reply;
use sparkflash_model::prompt::PromptError;
use sparkflash_model::{
    Architecture, Arm as _, Capabilities, ModelBackend, ModelDescriptor, ModelProfile, PromptCodec,
    SamplingPolicy, Target,
};
use sparkflash_model_dense::{Dense, DenseFamily, DenseParts};
use sparkflash_ops::engine_plan::EnginePlan;
use sparkflash_ops::plan::KernelPhase;
use sparkflash_ops::resolver::{Availability, KernelResolver};

use super::dynamic_host::DynamicHostBackend;
use super::{ServeOptions, pack};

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

/// The prompt dialect a checkpoint serves in: its family's registration when that declares one,
/// else what the tokenizer's own markers say ([codec]).
pub(crate) use sparkflash_model::Dialect;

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

/// The directory and served id an operator asked for.
///
/// `--checkpoint` wins when both are given: it names the weights unambiguously, and `--model`
/// then only sets the advertised identity. With `--model` alone the id is resolved through the
/// one hub resolver, after mapping a canonical weight selector to its registry id.
///
/// # Errors
/// The id is not cached, or is neither a model id nor a readable checkpoint.
pub(crate) fn resolve_directory(options: &ServeOptions) -> Result<(PathBuf, String), String> {
    if let Some(checkpoint) = options.checkpoint.as_deref() {
        let directory = super::pack::checkpoint_directory(checkpoint);
        let model_id = options
            .model
            .as_deref()
            .map(served_id_for)
            .unwrap_or_else(|| directory_id(&directory));
        return Ok((directory, model_id));
    }
    let model = options
        .model
        .as_deref()
        .ok_or_else(|| "no --model or --checkpoint to resolve".to_owned())?;
    let id = served_id_for(model);
    let cache = sparkflash_weights::hub::default_cache_dir();
    let directory = sparkflash_weights::hub::cached_model_dir(&id).ok_or_else(|| {
        match cache {
            Some(cache) => format!(
                "{id} is not in the Hugging Face cache at {}; run hf download {id} or pass --checkpoint DIR",
                cache.display()
            ),
            None => format!(
                "{id} is not in the Hugging Face cache (HF_HUB_CACHE is unset); run hf download {id} or pass --checkpoint DIR"
            ),
        }
    })?;
    Ok((directory, model.to_owned()))
}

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

/// Dory's codec (D172): its released template over ChatML's turns. Dory's ChatML tokenizer has
/// no Qwen <|endoftext|> or image delimiters, and its template is not Qwen's: it opens an empty
/// system turn and never injects a reasoning-effort instruction.
fn dory_codec(
    directory: &Path,
    architecture: &Architecture,
    configured: Option<&Path>,
) -> Result<(Arc<dyn PromptCodec>, Dialect), String> {
    let tokenizer = tokenizer_path(directory, architecture, configured)?;
    let inner = sparkflash_api::qwen_codec::QwenCodec::chatml_from_path_with_architecture(
        &tokenizer,
        architecture,
    )?;
    Ok((Arc::new(DoryCodec { inner }), Dialect::Dory))
}

/// The prompt codec and dialect of a checkpoint.
///
/// The family's registration ([sparkflash_model::Arm::tokenizer]) declares the dialect of an arm
/// whose tokenizer carries no marker of its own (Inkling, DeepSeek); GLM's and ChatML's markers
/// name themselves, which is also how a family with no registration is read. Dory never comes
/// here ([dory_codec]).
pub(super) fn codec(
    directory: &Path,
    architecture: &Architecture,
    configured: Option<&Path>,
) -> Result<(Arc<dyn PromptCodec>, Dialect), String> {
    let tokenizer = tokenizer_path(directory, architecture, configured)?;
    let declared = sparkflash_model::arm_for_family(&architecture.family)
        .and_then(|arm| arm.tokenizer().dialect);
    prompt_source(directory, &tokenizer, architecture, || {
        sparkflash_api::prompt_source::legacy_codec(&tokenizer, architecture, declared, &|path| {
            open_dsml(path, architecture)
        })
    })
}

/// `sparkflash prompt`'s codec: the prompt serve builds for the checkpoint (Dory's own, for
/// Dory), or today's hand-written codec with `legacy` (until P6).
pub(crate) fn prompt_codec(
    directory: &Path,
    configured: Option<&Path>,
    legacy: bool,
) -> Result<Arc<dyn PromptCodec>, String> {
    let architecture = Architecture::from_checkpoint_dir(directory)
        .map_err(|error| format!("{}: {error}", directory.display()))?;
    if architecture.family == "dory" {
        return Ok(dory_codec(directory, &architecture, configured)?.0);
    }
    if !legacy {
        return Ok(codec(directory, &architecture, configured)?.0);
    }
    let tokenizer = tokenizer_path(directory, &architecture, configured)?;
    let declared = sparkflash_model::arm_for_family(&architecture.family)
        .and_then(|arm| arm.tokenizer().dialect);
    sparkflash_api::prompt_source::legacy_codec(&tokenizer, &architecture, declared, &|path| {
        open_dsml(path, &architecture)
    })
    .map(|(codec, _)| codec)
}

/// DeepSeek's encoder port, the `dsml` prompt format, following the encoder release the
/// checkpoint ships beside its tokenizer (the boot line names it).
fn open_dsml(path: &Path, _: &Architecture) -> Result<Arc<dyn PromptCodec>, String> {
    let (release, line) = sparkflash_model_deepseek_v41::encoding::Release::beside(path)?;
    let tokenizer = sparkflash_model_deepseek_v41::encoding::load_hf_tokenizer(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    eprintln!("sparkflash serve: {line}");
    Ok(Arc::new(
        sparkflash_model_deepseek_v41::encoding::TokenizerSeam::new(tokenizer)
            .with_release(release),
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

/// A checkpoint's prompt by doc 11's precedence (D173), its source named on the boot line.
/// `legacy` builds today's codec.
pub(super) fn prompt_source(
    directory: &Path,
    tokenizer: &Path,
    architecture: &Architecture,
    legacy: impl FnOnce() -> Result<(Arc<dyn PromptCodec>, Dialect), String>,
) -> Result<(Arc<dyn PromptCodec>, Dialect), String> {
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
    let source = sparkflash_api::prompt_source::open(&inputs, legacy)?;
    eprintln!("sparkflash serve: {}", source.origin.boot_line());
    Ok((source.codec, source.dialect))
}

/// The families the shared dense arm serves with parts of their own, by `config.json`'s
/// `model_type`: each one's crate registry (its `parts()`). A family crate adds its row here.
const DENSE_FAMILIES: &[DenseFamily] = &[];

/// The executors the dense arm opens `architecture` with: its family's registry, or the
/// catalogue's.
fn dense_parts(architecture: &Architecture) -> DenseParts {
    let family = sparkflash_model::canonical_model_type(&architecture.family);
    DENSE_FAMILIES
        .iter()
        .find(|(name, _)| *name == family)
        .map_or_else(Dense::catalogue, |(_, parts)| parts())
}

/// Whether a checkpoint family is served by a released device arm (rather than the host
/// reference), and therefore judged by the kernel catalogue: a typed pack that takes the
/// checkpoint ([pack::typed_for_checkpoint]; a Qwen3.5-MoE checkpoint is one when the device arm
/// has its formats), or Dory with its images.
fn device_family(family: &str, directory: &Path) -> bool {
    // A Dory checkpoint is judged by the kernel catalogue only when this build carries the
    // Dory/Qwen cubins; otherwise the CPU host reference is its executor.
    pack::typed_for_checkpoint(family, directory).is_some()
        || (family == "dory" && sparkflash_model_dory::DoryDeviceBackend::available())
}

/// The typed profile a family serves: its carried preset when one exists, else the default with
/// the process environment's declared overrides.
fn profile(architecture: &Architecture) -> Result<ModelProfile, String> {
    profile_with(architecture, |name| std::env::var(name).ok())
}

/// [profile], with the environment read through `lookup` so a test can set one switch.
fn profile_with(
    architecture: &Architecture,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<ModelProfile, String> {
    let arm = sparkflash_model::arm_for(architecture)?;
    let mut profile = match arm.and_then(|arm| arm.profile_toml()) {
        Some(toml) => ModelProfile::from_toml(toml)
            .map_err(|error| format!("the {} profile: {error}", architecture.family))?,
        None => ModelProfile::default(),
    };
    profile
        .apply_env(lookup)
        .map_err(|error| format!("the {} profile: {error}", architecture.family))?;
    // An arm whose decode is the row GEMV refuses the tensor-core switch where its profile is
    // read, in the one message every such arm gives.
    if let Some(arm) = arm {
        sparkflash_model::arms::check_profile(arm, &profile)?;
    }
    Ok(profile)
}

/// Serves a dynamically resolved checkpoint.
///
/// A preset family that this build has an arm for is served by that arm, with the checkpoint's
/// own id, window and tokenizer. Any other resolved family is served by the shared dense device
/// arm when it takes the checkpoint, else by the CPU reference host backend ([serve_novel]).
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

pub(crate) fn serve(options: &ServeOptions) -> Result<ExitCode, String> {
    let checkpoint = resolve(options)?;
    let on_device = device_family(&checkpoint.architecture.family, &checkpoint.directory);
    let unresolved = if on_device {
        // The catalogue resolver sorts canonical entries first, so a Dory plan can resolve
        // through a Qwen image. Check the Dory image's own symbol list before advertising it.
        if checkpoint.architecture.family == "dory" {
            sparkflash_ops::parts::dynamic_device_arm(&checkpoint.architecture)?;
        }
        failures(&checkpoint.plan, Availability::Catalogue)
    } else {
        // The host reference is the executor for a novel family. The CUDA catalogue answers a
        // different question (whether a kernel image carries the part) and used to over-accept a
        // catalogue-shaped MLA while refusing a host-runnable GQA at another hidden width.
        // A part the family registers runs on the dense arm, not the host reference.
        let own = Dense::own(&dense_parts(&checkpoint.architecture));
        let mut parts = crate::dynamic::unsupported_parts(&checkpoint.architecture);
        parts.retain(|part| !own.contains(part));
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
    if options.recurrence.is_some() && checkpoint.plan.family() != "dory" {
        return Err(format!(
            "--recurrence-rank runs Dory's shared recurrent block a rank; --model {} is a {} \
             checkpoint, which has no latent recurrence to split",
            checkpoint.model_id,
            checkpoint.plan.family()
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
    // Dory builds its own codec in its own branch (D172); every other family goes through the
    // shared codec choice.
    let (seam, reply) = if checkpoint.plan.family() == "dory" {
        let (seam, _) = dory_codec(
            &checkpoint.directory,
            &checkpoint.architecture,
            options.tokenizer.as_deref(),
        )?;
        // Dory's reply is named, not probed: its codec stays in its crate (D172).
        let reply = Reply::named("tool_call_function").map_err(|error| error.to_string())?;
        (seam, reply)
    } else {
        let (seam, _) = codec(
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
    let profile = profile(&checkpoint.architecture)?;
    sparkflash_model::install_active(profile.clone());
    eprintln!(
        "sparkflash serve: {} profile model={} family={} weights={}",
        checkpoint.model_id,
        profile.model.as_deref().unwrap_or("-"),
        profile.family.as_deref().unwrap_or("-"),
        profile.weights.as_deref().unwrap_or("-")
    );
    eprintln!(
        "sparkflash serve: dynamic plan {}",
        checkpoint.plan.boot_summary()
    );
    // Only a family the match below sends to serve_novel steps lanes on this path (the shared
    // dense device arm); every other family keeps one request at a time here, as before.
    let family = checkpoint.plan.family();
    let typed = pack::typed_for_checkpoint(family, &checkpoint.directory);
    let novel = typed.is_none() && family != "dory";
    #[cfg(feature = "tp4-serve")]
    if options.tp4.is_some() && !novel {
        return Err(format!(
            "--model {} is a {family} checkpoint: a dynamically resolved model serves a --tp4-rank \
             group only on the shared dense device arm. Name the released preset with --model to \
             use its own group, or drop the --tp4-rank flags",
            checkpoint.model_id
        ));
    }
    if !novel && (options.concurrency != 1 || options.fuse_batch) && options.recurrence.is_none() {
        return Err(format!(
            "--model {} is a {family} checkpoint, which this path serves one request at a time: \
             --concurrency and --fuse-batch step the shared dense device arm's lanes; name the \
             released preset for its own lanes",
            checkpoint.model_id
        ));
    }
    if let Some(typed) = typed {
        return (typed.serve_identity)(options, checkpoint.directory, descriptor, seam, context);
    }
    match checkpoint.plan.family() {
        "dory" => match options.recurrence.as_ref() {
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
        },
        _ => serve_novel(checkpoint, descriptor, seam, reply, context, options),
    }
}

/// The variable that chooses where a family no pack transcribes runs: unset prefers the shared
/// dense device arm and states why when the host reference answers instead, `1` requires the
/// arm (a checkpoint it cannot open is a boot refusal), and `0` keeps the host reference.
pub(crate) const DENSE_DEVICE_ENV: &str = "SPARKFLASH_DENSE_DEVICE";

/// What [DENSE_DEVICE_ENV] asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseDevice {
    /// The arm when it takes the checkpoint, else the host reference with the reason.
    Prefer,
    /// The arm, or a refusal.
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
            "{DENSE_DEVICE_ENV}={other:?} is neither 1 (require the shared dense device arm) nor \
             0 (serve on the host reference); unset it to prefer the arm"
        )),
    }
}

/// Whether a `--tp4-rank` group serves a checkpoint no pack detects on the base (doc 09 D139):
/// the checkpoint's layout (a shipped or cached file, else one derived from its headers and
/// registered for this process, D137) plans at `world` and its description opens to the base's
/// values. `Ok(None)` is the base; `Ok(Some(reason))` is why the base does not take it while
/// [DENSE_DEVICE_ENV] is unset (the caller states it and serves on the shared dense arm), or
/// [DENSE_DEVICE_ENV]`=0`; under `=1` that reason is a refusal.
///
/// # Errors
/// [DENSE_DEVICE_ENV] set to neither value, or the base's refusal under `=1`.
pub(crate) fn base_route(
    directory: &Path,
    config: &str,
    architecture: &Architecture,
    world: usize,
    rank: usize,
) -> Result<Option<String>, String> {
    let wanted = dense_device(std::env::var(DENSE_DEVICE_ENV).ok().as_deref())?;
    if wanted == DenseDevice::Off {
        return Ok(Some(format!("{DENSE_DEVICE_ENV}=0")));
    }
    let opened = (|| {
        let value: serde_json::Value =
            serde_json::from_str(config).map_err(|error| format!("config.json: {error}"))?;
        let source = sparkflash_weights::safetensors::open_checkpoint(directory)
            .map_err(|error| format!("{}: {error}", directory.display()))?;
        sparkflash_ops::derived_layout::register(architecture, &value, &source)?;
        let plan =
            EnginePlan::walk_from_path(&directory.join("config.json"), Target::Sm121, world, rank)
                .map_err(|error| error.to_string())?;
        sparkflash_deepseek_forward::plan::values_from_plan(&plan)
            .map(|_| ())
            .map_err(|error| error.to_string())
    })();
    match opened {
        Ok(()) => Ok(None),
        Err(reason) if wanted == DenseDevice::Require => Err(format!(
            "--checkpoint {}: {DENSE_DEVICE_ENV}=1 requires the base: {reason}",
            directory.display()
        )),
        Err(reason) => Ok(Some(reason)),
    }
}

/// Serves a family no pack transcribes: on the shared dense device arm when it takes the
/// checkpoint and [DENSE_DEVICE_ENV] allows it, else on the host reference, naming why.
fn serve_novel(
    checkpoint: DynamicCheckpoint,
    descriptor: ModelDescriptor,
    seam: Arc<dyn PromptCodec>,
    reply: Reply,
    context: usize,
    options: &ServeOptions,
) -> Result<ExitCode, String> {
    let wanted = dense_device(std::env::var(DENSE_DEVICE_ENV).ok().as_deref())?;
    #[cfg(feature = "tp4-serve")]
    if let Some(tp4) = options.tp4.as_ref() {
        return serve_dense_group(
            &checkpoint,
            descriptor,
            seam,
            reply,
            context,
            options,
            tp4,
            wanted,
        );
    }
    let reason = if wanted == DenseDevice::Off {
        format!("{DENSE_DEVICE_ENV}=0")
    } else {
        let parts = dense_parts(&checkpoint.architecture);
        let own = Dense::own(&parts);
        let opened =
            sparkflash_ops::parts::dynamic_device_arm_hosting(&checkpoint.architecture, &own)
                .and_then(|arm| {
                    if arm == sparkflash_ops::parts::DENSE_DEVICE_ARM {
                        Ok(())
                    } else {
                        Err(format!("{arm} is not this path's"))
                    }
                })
                .and_then(|()| {
                    let source =
                        sparkflash_weights::safetensors::open_checkpoint(&checkpoint.directory)
                            .map_err(|error| {
                                format!("{}: {error}", checkpoint.directory.display())
                            })?;
                    sparkflash_model_dense::DenseDeviceBackend::open_with(
                        descriptor.clone(),
                        &checkpoint.architecture,
                        &source,
                        context,
                        &parts,
                    )
                });
        match opened {
            Ok(mut backend) => {
                let lanes = dense_lanes(
                    options.concurrency_set.then_some(options.concurrency),
                    sparkflash_model::active_profile().runtime.concurrency,
                )?;
                super::kv_pool::install(
                    options,
                    sparkflash_ops::parts::DENSE_DEVICE_ARM,
                    &checkpoint.directory,
                )?;
                backend
                    .enable_fusion(lanes)
                    .map_err(|error| format!("--model {}: {error}", checkpoint.model_id))?;
                let banner = format!(
                    "{} ({}) at TP=1 on {}, context {context}, shared dense device arm ({:.2} GiB \
                     of BF16 weights, {lanes} lanes)",
                    descriptor.id,
                    descriptor.weights_id,
                    checkpoint.directory.display(),
                    backend.weight_bytes() as f64 / f64::from(1u32 << 30)
                );
                let mut options = options.clone();
                options.concurrency = lanes;
                return serve_backend(
                    Box::new(backend),
                    descriptor,
                    seam,
                    reply,
                    super::sampling::served(
                        Some(&checkpoint.directory),
                        &sparkflash_model::active_profile().sampling,
                    )?,
                    &options,
                    &banner,
                );
            }
            Err(reason) if wanted == DenseDevice::Require => {
                return Err(format!(
                    "--model {}: {DENSE_DEVICE_ENV}=1 requires the shared dense device arm: \
                     {reason}",
                    checkpoint.model_id
                ));
            }
            Err(reason) => reason,
        }
    };
    if options.concurrency != 1 || options.fuse_batch {
        return Err(format!(
            "--model {}: --concurrency and --fuse-batch step the shared dense device arm's lanes, \
             and the host reference, which serves one request at a time, answers instead: \
             {reason}",
            checkpoint.model_id
        ));
    }
    eprintln!(
        "sparkflash serve: {} runs on the host reference, not the shared dense device arm: \
         {reason}",
        checkpoint.model_id
    );
    serve_host(checkpoint, descriptor, seam, reply, context, options)
}

/// Serves one rank of a `--tp4-rank` group on the shared dense device arm: each rank opens its
/// share of the checkpoint over the pack collective ([super::open_pack_collective]: NCCL by
/// default, the host seam with `SPARK_COMM_REDUCE=tcp`, both summing in rank order), rank 0 fuses
/// the group's lanes behind HTTP and the workers mirror them until the group ends. The host
/// reference runs alone, so a checkpoint the arm does not take is refused here rather than served
/// at another world than the one asked for.
#[cfg(feature = "tp4-serve")]
#[allow(clippy::too_many_arguments)]
fn serve_dense_group(
    checkpoint: &DynamicCheckpoint,
    descriptor: ModelDescriptor,
    seam: Arc<dyn PromptCodec>,
    reply: Reply,
    context: usize,
    options: &ServeOptions,
    tp4: &super::Tp4ServeOptions,
    wanted: DenseDevice,
) -> Result<ExitCode, String> {
    let model = &checkpoint.model_id;
    if wanted == DenseDevice::Off {
        return Err(format!(
            "--model {model}: {DENSE_DEVICE_ENV}=0 keeps the host reference, which runs on one \
             rank; drop the --tp4-rank flags or unset it"
        ));
    }
    if tp4.device.is_some() {
        return Err(format!(
            "--model {model}: --tp4-device configures DeepSeek's device harness; the shared dense \
             device arm's group takes none of it"
        ));
    }
    let parts = dense_parts(&checkpoint.architecture);
    let own = Dense::own(&parts);
    let arm = sparkflash_ops::parts::dynamic_device_arm_hosting(&checkpoint.architecture, &own)
        .map_err(|reason| {
            format!(
                "--model {model}: a --tp4-rank group needs the shared dense device arm: {reason}"
            )
        })?;
    if arm != sparkflash_ops::parts::DENSE_DEVICE_ARM {
        return Err(format!(
            "--model {model}: a --tp4-rank group needs the shared dense device arm, not {arm}"
        ));
    }
    let lanes = dense_lanes(
        options.concurrency_set.then_some(options.concurrency),
        sparkflash_model::active_profile().runtime.concurrency,
    )?;
    let mut rank_options = options.clone();
    rank_options.checkpoint = Some(checkpoint.directory.clone());
    let mut config = super::tp4_rank_config(&rank_options, tp4, super::TP4_CONTROL_TIMEOUT)?;
    config.context = context;
    let started = std::time::Instant::now();
    let cuda =
        sparkflash_kernels::cuda_driver::Cuda::load().map_err(|error| format!("CUDA: {error}"))?;
    let (tp, _gather) = super::open_pack_collective(
        &config,
        &cuda,
        "shared dense",
        checkpoint.architecture.hidden_size,
        &format!(
            "dense-serve;{model};{};{context}",
            checkpoint.directory.display()
        ),
    )?;
    let label = tp.label();
    let source = sparkflash_weights::safetensors::open_checkpoint(&checkpoint.directory)
        .map_err(|error| format!("{}: {error}", checkpoint.directory.display()))?;
    let mut backend = sparkflash_model_dense::DenseDeviceBackend::open_rank_with(
        descriptor.clone(),
        &checkpoint.architecture,
        &source,
        context,
        tp,
        &parts,
    )
    .map_err(|error| format!("--model {model} rank {}: {error}", tp4.rank))?;
    eprintln!(
        "sparkflash serve: {model} rank {}/{} loaded in {:.1} s on the shared dense device arm \
         ({:.2} GiB of weights); {label} collective",
        tp4.rank,
        tp4.world_size,
        started.elapsed().as_secs_f64(),
        backend.weight_bytes() as f64 / f64::from(1u32 << 30)
    );
    if tp4.rank != 0 {
        let mut control = super::tp4_control_worker(&config)?;
        match backend
            .mirror_group(&mut control, lanes)
            .map_err(|error| format!("rank {}: {error}", tp4.rank))? {}
    }
    let hub = sparkflash_comm::control::Tp4ControlHub::start(
        config.control_address(),
        config.world_size,
        config.timeout,
    )
    .map_err(|error| format!("rank 0 control channel: {error}"))?;
    backend
        .enable_group_fusion(lanes, hub)
        .map_err(|error| format!("--model {model}: cannot fuse the group's lanes: {error}"))?;
    let banner = format!(
        "{} ({}) at TP={} rank 0 on {}, context {context}, shared dense device arm ({lanes} \
         lanes; workers never detokenize)",
        descriptor.id,
        descriptor.weights_id,
        tp4.world_size,
        checkpoint.directory.display(),
    );
    let mut options = options.clone();
    options.concurrency = lanes;
    serve_backend_world(
        Box::new(backend),
        descriptor,
        seam,
        reply,
        super::sampling::served(
            Some(&checkpoint.directory),
            &sparkflash_model::active_profile().sampling,
        )?,
        &options,
        &banner,
        tp4.world_size,
    )
}

/// The lanes the shared dense device arm steps: `--concurrency` when given, else the profile's
/// `runtime.concurrency` (`SPARKFLASH_LANES`), else the arm's own default
/// ([sparkflash_model::GroupDefaults::lanes]). `--concurrency 1` keeps one lane, which still
/// keeps its conversation between requests.
///
/// # Errors
/// A flag and a profile that ask for different lanes.
fn dense_lanes(flag: Option<usize>, profile: Option<usize>) -> Result<usize, String> {
    match (flag, profile) {
        (Some(flag), Some(profile)) if flag != profile => Err(format!(
            "--concurrency {flag} and the profile's runtime.concurrency = {profile} ask the shared \
             dense device arm for different lanes; give one"
        )),
        (Some(lanes), _) | (None, Some(lanes)) => Ok(lanes),
        (None, None) => Ok(sparkflash_model::Dense.group().lanes),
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
/// The driver is the typed route's ([pack::serve_backend]), with the operator's own output cap
/// and concurrency.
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
    pack::serve_backend(
        options,
        backend,
        descriptor,
        seam,
        ceiling,
        world,
        reply,
        sampling,
        &format!("sparkflash serve: {banner}"),
        options.concurrency,
    )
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
        let lanes = dense_lanes(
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
    // Dory keeps today's sampling (D172).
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

/// Whether a non-registry `--model` names a DeepSeek checkpoint, which the existing reference
/// path serves rather than the dynamic host.
#[must_use]
pub(crate) fn names_deepseek(options: &ServeOptions) -> bool {
    resolve_directory(options)
        .ok()
        .and_then(|(directory, _)| Architecture::from_checkpoint_dir(&directory).ok())
        .is_some_and(|architecture| architecture.family == "deepseek_v41")
}

#[cfg(test)]
mod tests {
    use super::{DenseDevice, dense_device, dense_lanes, device_family, profile_with};
    use sparkflash_model::Target;
    use sparkflash_ops::engine_plan::EnginePlan;

    #[test]
    fn inkling_takes_tensor_core_decode_either_way() {
        let architecture = sparkflash_model::Architecture::from_json(include_str!(
            "../../../../models/configs/inkling2_small.hf.json"
        ))
        .expect("the carried Inkling config parses");
        for value in ["on", "off"] {
            profile_with(&architecture, |name| match name {
                "SPARKFLASH_DECODE_MMA" => Some(value.to_owned()),
                _ => None,
            })
            .unwrap_or_else(|error| panic!("SPARKFLASH_DECODE_MMA={value}: {error}"));
        }
        profile_with(&architecture, |_| None).expect("the carried Inkling profile boots");
    }

    #[test]
    fn the_dense_arms_lanes_are_the_flag_the_profile_or_four() {
        assert_eq!(dense_lanes(None, None), Ok(sparkflash_model::GROUP_LANES));
        assert_eq!(dense_lanes(Some(1), None), Ok(1));
        assert_eq!(dense_lanes(None, Some(8)), Ok(8));
        assert_eq!(dense_lanes(Some(8), Some(8)), Ok(8));
        assert!(dense_lanes(Some(2), Some(8)).is_err());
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
    fn the_qwen_text_alias_dispatches_to_the_qwen_arm() {
        let nowhere = std::path::Path::new("/nonexistent/checkpoint");
        assert!(device_family("qwen4_exp", nowhere));
        assert!(device_family("qwen4_exp_text", nowhere));
        // GLM and Inkling are the base path's, not the dynamic device arm's: both are
        // Route::Base families.
        assert!(!device_family("glm5_next", nowhere));
        assert!(!device_family("inkling2", nowhere));
        assert!(!device_family("acme_custom_flash", nowhere));
        // A Qwen3.5-MoE checkpoint is the device arm's only when its formats are.
        assert!(!device_family("qwen3_5_moe", nowhere));
    }

    #[test]
    fn a_dory_checkpoint_never_reaches_the_shared_codec_selection() {
        // D172: Dory builds its codec in its own branch (dory_codec); the shared choice refuses it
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
            super::super::pack::profile_toml_for(plan.architecture())
                .expect("Dory is one release")
                .map(str::len),
            Some(include_str!("../../../sparkflash-model-dory/config/dory1_0_4b_bf16.toml").len())
        );
    }

    #[test]
    fn a_qwen35_checkpoint_goes_to_the_device_by_its_formats() {
        use sparkflash_model_qwen4_exp::config::{DenseQuant, Qwen4ExpConfig};
        for (format, on_device) in [(DenseQuant::Fp8Block, true), (DenseQuant::Bf16, false)] {
            let directory = tempfile::tempdir().expect("a temporary checkpoint");
            let config = Qwen4ExpConfig::tiny_qwen35_moe(format);
            std::fs::write(directory.path().join("config.json"), config.to_json())
                .expect("the configuration is written");
            assert_eq!(
                device_family("qwen3_5_moe", directory.path()),
                on_device,
                "{format:?}"
            );
        }
    }
}
