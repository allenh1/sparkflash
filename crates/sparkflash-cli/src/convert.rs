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

//! `sparkflash convert`: offline checkpoint converter into per-rank device-layout files.
//!
//! Converts the released safetensors checkpoint once, offline, into one contiguous file per rank
//! (`rank-{rank}-of-{world}.bin`) already in the exact device arena layout:
//! - Dense FP8 weights are B12x-tiled (`TensorLayout::B12x`).
//! - Routed MoE down-projection (`w2`) weights and scales are padded to the 640-wide K layout
//!   (`320` packed weight bytes and `20` E8M0 scale bytes per row, `TensorLayout::MoePadded640`).
//! - Scales are stored immediately next to their weights.
//! - A 4096-byte-aligned header block at the start of the file holds the tensor index
//!   (`name -> offset, length`), `header_hash`, and `file_digest`.
//!
//! A checkpoint whose `config.json` names Qwen4-Exp's model type is converted by its pack
//! instead ([sparkflash_model_qwen4_exp::convert]), or through the base's converter with `--base`
//! (W1, until its arms take the base); GLM-5.3's converts through the base's converter, the same
//! walk over the description's stated splits. Inkling-2 and a novel architecture convert
//! into the same container, one walk-ordered file a rank of the `--tp-world-size` world holding
//! that rank's share ([sparkflash_weights::rank_file::SlotIndex]); one path converts and inspects
//! both. `--inspect` tells the three apart by the model a file's index names.
//!
//! `--model ORG/REPO` resolves the snapshot through the hub cache. Dispatch is the checkpoint's
//! own `Architecture` and the converter its family's `sparkflash_model::ARMS` entry names
//! ([Converter]): a released family keeps its pack converter, DeepSeek keeps the B12x converter,
//! and any other resolved architecture goes to the generic dynamic writer
//! (raw tensors in `Architecture` walk order through the same rank-file container). That writer
//! is the phase-4 placeholder documented in `docs/arm-reference.md` section 6.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sparkflash_device::converted::{
    ConvertOptions, ConvertedPreamble, convert_checkpoint, inspect_converted_rank, read_index,
    verify_converted_file,
};
use sparkflash_engine::parallel_tp::TpLayout;
use sparkflash_engine::safetensors::SafeTensorsSource;
use sparkflash_model::{Architecture, Arm as _, Converter, Target};
use sparkflash_model_inkling2::config::Inkling2Config;
use sparkflash_model_inkling2::convert::{
    InklingRecords, convert_rank as inkling_convert_rank, verify_rank as inkling_verify_rank,
};
use sparkflash_model_qwen4_exp::Qwen4ExpConfig;
use sparkflash_model_qwen4_exp::convert::{Nvfp4Scalars, convert_rank as qwen_convert_rank};
use sparkflash_ops::engine_plan::EnginePlan;
use sparkflash_weights::rank_file::{
    SlotFileWriter, SlotIndex, SlotPlan, SlotRecords, WrittenRank,
};

/// Prints one job-progress line for the web control plane and flushes it so the reader sees it
/// while the conversion is still running.
fn emit_progress(done: u64, total: u64, detail: &str) {
    let line = serde_json::json!({"done": done, "total": total, "detail": detail});
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(stdout, "@progress {line}");
    let _ = stdout.flush();
}

/// Usage string for `sparkflash convert`.
pub const USAGE: &str = "sparkflash convert (--checkpoint DIR | --model ORG/REPO) [--output-dir DIR] [--tp-world-size W] [--tp-rank R | --ranks 0,1,2,3] [--no-pad-moe-640] [--expert-split experts|intermediate|rows] [--base] [--no-verify] | sparkflash convert --inspect FILE [--verify-weights]";

/// Entry point called by `main.rs`.
pub fn run(args: impl Iterator<Item = String>) -> ExitCode {
    let collected: Vec<String> = args.collect();
    let refs: Vec<&str> = collected.iter().map(String::as_str).collect();
    match run_lines(&refs) {
        Ok(lines) => {
            for line in lines {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("sparkflash convert: {error}");
            ExitCode::from(2)
        }
    }
}

/// Runs `sparkflash convert` and returns output lines.
pub fn run_lines(args: &[&str]) -> Result<Vec<String>, String> {
    let mut checkpoint: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut output_dir: Option<PathBuf> = None;
    // The V4.1 and GLM packs are four-rank; a Qwen4-Exp checkpoint is TP=1 unless the world is
    // asked for, so its command from before the sharded converter still writes one file.
    let mut world_size: Option<usize> = None;
    let mut ranks: Vec<usize> = Vec::new();
    let mut pad_moe_640 = true;
    // Inkling-2 only: how its rank files divide the routed experts (None is the default split).
    let mut expert_split: Option<sparkflash_model_inkling2::ExpertSplit> = None;
    let mut verify = true;
    // Qwen and Inkling, until their arms take the base (S): convert through the base's converter
    // (W) instead of the crate's pack. The crates still serve from their own conversions.
    let mut base = false;
    let mut inspect: Option<PathBuf> = None;
    let mut verify_weights = false;

    let mut index = 0usize;
    while index < args.len() {
        let flag = args[index];
        let mut take = |name: &str| -> Result<String, String> {
            index += 1;
            args.get(index)
                .map(|v| (*v).to_string())
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match flag {
            "--checkpoint" => checkpoint = Some(PathBuf::from(take("--checkpoint")?)),
            "--model" => model = Some(take("--model")?),
            "--output-dir" | "-o" => output_dir = Some(PathBuf::from(take(flag)?)),
            "--tp-world-size" | "--world-size" => {
                let raw = take(flag)?;
                world_size = Some(
                    raw.parse::<usize>()
                        .ok()
                        .filter(|&world| world > 0)
                        .ok_or_else(|| format!("{flag}: {raw} is not a positive integer"))?,
                );
            }
            "--tp-rank" => {
                let raw = take("--tp-rank")?;
                let rank = raw
                    .parse::<usize>()
                    .map_err(|_| format!("--tp-rank: {raw} is not a rank index"))?;
                ranks.push(rank);
            }
            "--ranks" => {
                let raw = take("--ranks")?;
                for item in raw.split(',') {
                    let trimmed = item.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let rank = trimmed
                        .parse::<usize>()
                        .map_err(|_| format!("--ranks: {trimmed} is not a rank index"))?;
                    ranks.push(rank);
                }
            }
            "--no-pad-moe-640" => pad_moe_640 = false,
            "--expert-split" => {
                let raw = take("--expert-split")?;
                expert_split = Some(
                    sparkflash_model_inkling2::ExpertSplit::parse(&raw)
                        .map_err(|error| format!("--expert-split: {error}"))?,
                );
            }
            "--no-verify" => verify = false,
            "--base" => base = true,
            "--verify-weights" | "--verify" => {
                verify = true;
                verify_weights = true;
            }
            "--inspect" => inspect = Some(PathBuf::from(take("--inspect")?)),
            "--help" | "-h" => return Ok(vec![USAGE.to_string()]),
            other => return Err(format!("{other}: unknown flag (usage: {USAGE})")),
        }
        index += 1;
    }

    if let Some(path) = inspect {
        if expert_split.is_some() {
            return Err(
                "--expert-split names a conversion's layout; --inspect reads it from the file"
                    .to_owned(),
            );
        }
        if base {
            return Err(
                "--base names a conversion's converter; --inspect reads the file's own".to_owned(),
            );
        }
        return inspect_file(&path, verify_weights);
    }
    // The world a Qwen checkpoint's base conversion writes (its registration's, or the flag's).
    let mut base_world: Option<usize> = None;
    let mut described = false;

    let checkpoint_dir = match (checkpoint, model.as_deref()) {
        (Some(path), _) => path,
        (None, Some(model)) => resolve_convert_model(model)?,
        (None, None) => {
            return Err(format!(
                "--checkpoint DIR or --model ORG/REPO is required (usage: {USAGE})"
            ));
        }
    };
    let out_dir = output_dir.unwrap_or_else(|| default_output_dir(&checkpoint_dir));
    if let Some(text) = checkpoint_config(&checkpoint_dir)? {
        described = true;
        let unparsed =
            |error: String| format!("{}: {error}", checkpoint_dir.join("config.json").display());
        // The plan is the dispatch: the checkpoint's own architecture names its family, and the
        // family's registration names the converter. A document that does not parse is a
        // refusal naming the file, never a silent fall-through to DeepSeek's loader.
        let architecture = Architecture::from_checkpoint_dir(&checkpoint_dir)
            .map_err(|error| unparsed(error.to_string()))?;
        // The registration states how the checkpoint converts: the world the release shards at,
        // the converter it goes through and what an error calls it. A family with no entry is a
        // novel one, converted through the shared architecture walk.
        let conversion = sparkflash_model::arm_for_family(&architecture.family)
            .map_or(sparkflash_model::Dense.conversion(), |arm| arm.conversion());
        let world = world_size.unwrap_or(conversion.world_size);
        if expert_split.is_some() && conversion.converter != Converter::Inkling {
            return Err(format!(
                "--expert-split is Inkling-2's rank-file layout, and this checkpoint is {:?}",
                architecture.family
            ));
        }
        if !conversion.released() && world != 1 {
            return Err(format!(
                "{} (model_type {:?}) is a dynamic host checkpoint, whose raw walk order is TP1; --tp-world-size {world} would write {world} whole copies, not a shard",
                checkpoint_dir.display(),
                architecture.family
            ));
        }
        let config_path = checkpoint_dir.join("config.json");
        let _plan = EnginePlan::from_path(&config_path, Target::Sm121, world, 0)
            .map_err(|error| unparsed(format!("the execution plan: {error}")))?;
        let slot_pack = SlotPack {
            name: conversion.name,
            world_size: world,
            ranks: &ranks,
            pad_moe_640,
            verify,
            allows_no_pad: conversion.takes_no_pad,
        };
        match conversion.converter {
            // DeepSeek and GLM convert through the base's converter, below, with or without
            // --base: the flag states what they already do.
            Converter::DeepSeek | Converter::Glm => {}
            // W1: Qwen's ranks in the base's converted format, planned from the layout's stated
            // splits; the PLE table shards stay on disk (the Engram table's placement).
            // W for Inkling likewise: its ranks in the base's converted format, the expert stacks
            // split by the layout's stated intermediate share, read in their stored order.
            Converter::Qwen | Converter::Inkling if base => base_world = Some(world),
            Converter::Qwen => {
                let config = Qwen4ExpConfig::from_json(&text)
                    .map_err(|error| unparsed(error.to_string()))?;
                return slot_pack.convert::<Nvfp4Scalars>(
                    &checkpoint_dir,
                    |source, layout, label| {
                        qwen_convert_rank(source, &config, layout, &checkpoint_dir, &out_dir, label)
                    },
                );
            }
            Converter::Walk if base => {
                return Err(format!(
                    "--base converts a Qwen or Inkling checkpoint through the base's converter; {:?} has no base conversion yet",
                    architecture.family
                ));
            }
            Converter::Inkling => {
                // Inkling-2's plan already names every rank's bytes, so its converter is a walk
                // over that plan through the shared rank-file container; the pack only selects
                // the ranks and prints. The closure verifies the file against the checkpoint,
                // slot digest included, so the pack's own payload re-read would be a third pass
                // over 97.5 GB per rank for a weaker check (the header against itself).
                let mut config = Inkling2Config::from_checkpoint_dir(&checkpoint_dir)
                    .map_err(|error| unparsed(error.to_string()))?;
                if let Some(split) = expert_split.take() {
                    config.expert_split = split;
                }
                let slot_pack = SlotPack {
                    verify: false,
                    ..slot_pack
                };
                return slot_pack.convert::<InklingRecords>(
                    &checkpoint_dir,
                    |source, layout, label| {
                        let converted =
                            inkling_convert_rank(source, &config, layout, &out_dir, label)?;
                        if verify {
                            inkling_verify_rank(&converted.path, source, &config, layout)?;
                        }
                        Ok(converted)
                    },
                );
            }
            Converter::Walk => {
                // A novel architecture composed of supported parts: convert it through the
                // shared architecture walk and the existing walk-ordered rank-file writer.
                // Phase 4's ArchitectureTensorPlan is merged, but its builder names the released
                // Qwen/GLM families; a novel family still needs this raw-tensor form: every
                // tensor the dynamic host path reads, in walk order, in the rank file container.
                // The limitation is stated in docs/arm-reference.md section 6.
                let unsupported = crate::dynamic::unsupported_parts(&architecture);
                if !unsupported.is_empty() {
                    let names: Vec<String> = unsupported.iter().map(ToString::to_string).collect();
                    return Err(format!(
                        "{} (model_type {:?}) names parts the dynamic converter does not support: {}",
                        checkpoint_dir.display(),
                        architecture.family,
                        names.join(", ")
                    ));
                }
                return slot_pack.convert::<DynamicRecords>(
                    &checkpoint_dir,
                    |source, layout, label| {
                        convert_dynamic_rank(
                            source,
                            &architecture,
                            layout,
                            &checkpoint_dir,
                            &out_dir,
                            label,
                        )
                    },
                );
            }
        }
    }
    if expert_split.is_some() {
        return Err(format!(
            "--expert-split is Inkling-2's rank-file layout, and {} has no config.json naming one",
            checkpoint_dir.display()
        ));
    }
    if base && !described {
        return Err(format!(
            "--base converts a Qwen or Inkling checkpoint through the base's converter, and {} has no config.json naming one",
            checkpoint_dir.display()
        ));
    }
    let world_size = base_world.or(world_size).unwrap_or(4);
    let options = ConvertOptions {
        checkpoint_dir,
        output_dir: out_dir.clone(),
        world_size,
        ranks,
        pad_moe_640,
        verify,
        progress: Some(emit_progress),
    };
    let manifest = convert_checkpoint(&options)?;
    let mut lines = Vec::new();
    for summary in &manifest.ranks {
        lines.push(format!(
            "sparkflash convert: rank {}/{}: wrote {} ({} bytes, {} tensors, {} B12x, {} 640-padded MoE, header_hash={}, file_digest={}, {} ms)",
            summary.rank,
            summary.world,
            out_dir.join(&summary.file_name).display(),
            summary.file_bytes,
            summary.tensors,
            summary.tiled_tensors,
            summary.padded_moe_tensors,
            summary.header_hash,
            summary.file_digest,
            summary.convert_ms,
        ));
    }
    lines.push(format!(
        "sparkflash convert: manifest: {}",
        out_dir
            .join(sparkflash_device::converted::CONVERTED_MANIFEST_NAME)
            .display()
    ));
    Ok(lines)
}

/// The output directory a conversion gets when the operator names none.
///
/// Writing beside the checkpoint used to put rank files inside the Hugging Face cache (and, for a
/// snapshot, inside the read-only revision directory). The default is the directory the console
/// names for the same checkpoint under the node's shared converted root
/// ([sparkflash_weights::home::converted_dir]), so a cache is never modified by a conversion.
fn default_output_dir(checkpoint: &Path) -> PathBuf {
    let checkpoint_name = checkpoint.file_name().map_or_else(
        || "checkpoint".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let scope = match checkpoint
        .parent()
        .and_then(Path::file_name)
        .and_then(std::ffi::OsStr::to_str)
    {
        // A hub snapshot: name the output after models--org--repo, not the revision hash.
        Some("snapshots") => checkpoint
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .map_or(checkpoint_name.clone(), |name| {
                name.to_string_lossy().into_owned()
            }),
        _ => checkpoint_name,
    };
    sparkflash_weights::home::converted_dir(&scope, checkpoint)
}

/// The checkpoint a `--model ORG/REPO` selects, through the one hub resolver.
fn resolve_convert_model(model: &str) -> Result<PathBuf, String> {
    let id = sparkflash_model::find_model(model)
        .map_or_else(|| model.to_owned(), |descriptor| descriptor.id.clone());
    sparkflash_weights::hub::cached_model_dir(&id).ok_or_else(|| match
        sparkflash_weights::hub::default_cache_dir()
    {
        Some(cache) => format!(
            "{id} is not in the Hugging Face cache at {}; run hf download {id} or pass --checkpoint DIR",
            cache.display()
        ),
        None => format!(
            "{id} is not in the Hugging Face cache (HF_HUB_CACHE is unset); run hf download {id} or pass --checkpoint DIR"
        ),
    })
}

/// What a dynamic rank file records beside its slots. It stores raw checkpoint tensors in the
/// shared tensor plan's order, so there are no pack-specific scalars to record yet.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct DynamicRecords {}

impl SlotRecords for DynamicRecords {
    const MODEL: &'static str = "dynamic";
}

impl ShownRecords for InklingRecords {
    fn shown(&self) -> String {
        // The plan names every slot from the configuration and this split.
        format!(", experts split by {}", self.experts.name())
    }
}

impl ShownRecords for DynamicRecords {
    fn shown(&self) -> String {
        String::new()
    }
}

/// Converts one rank of a novel architecture by writing every tensor the shared tensor plan names
/// for it, in the plan's (the forward's) order.
///
/// [crate::dynamic::resolve] reads the checkpoint's spelling and
/// [ArchitectureTensorPlan::named](sparkflash_ops::tensor_plan::ArchitectureTensorPlan::named)
/// plans it, so an FP8 weight's tile scale follows it and a tied head is the embedding, written
/// once. The file records raw checkpoint bytes through [SlotPlan]/[SlotFileWriter]; the dynamic
/// serving path is TP=1, the shape the zero-code acceptance test uses.
fn convert_dynamic_rank(
    source: &dyn sparkflash_weights::WeightSource,
    architecture: &Architecture,
    layout: TpLayout,
    _directory: &Path,
    output_dir: &Path,
    label: &str,
) -> Result<WrittenRank, String> {
    let names = crate::dynamic::resolve(architecture, source)?;
    let tp = sparkflash_model::TpPlan::new(1, 0).map_err(|error| error.to_string())?;
    let tensors =
        sparkflash_ops::tensor_plan::ArchitectureTensorPlan::named(architecture, tp, &names)
            .map_err(|error| error.to_string())?;
    let mut plan = SlotPlan::default();
    let mut payloads = Vec::with_capacity(tensors.len());
    for name in tensors.names() {
        let bytes = source.read(name).map_err(|error| error.to_string())?;
        plan.place(name, bytes.len());
        payloads.push((name.to_owned(), bytes));
    }
    let index = plan.into_index(layout, label, DynamicRecords {});
    let mut writer = SlotFileWriter::create(output_dir, index)?;
    for (name, bytes) in payloads {
        writer.put(&name, bytes.len(), &bytes)?;
    }
    writer.finish()
}

/// The checkpoint's `config.json`, or `None` when it has none. A checkpoint with no
/// `config.json` is DeepSeek's.
fn checkpoint_config(dir: &Path) -> Result<Option<String>, String> {
    let path = dir.join("config.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("{}: {error}", path.display())),
    };
    let _: Value =
        serde_json::from_str(&text).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(Some(text))
}

/// How a convert or inspect line shows what a pack's rank file records beside its slots.
trait ShownRecords: SlotRecords {
    /// The records, as the line shows them after the weight count.
    fn shown(&self) -> String;
}

impl ShownRecords for Nvfp4Scalars {
    fn shown(&self) -> String {
        format!(", {} NVFP4 scale pairs", self.nvfp4_scalars.len())
    }
}

/// A conversion by a pack that writes walk-ordered rank files (Qwen4-Exp and GLM-5.3).
struct SlotPack<'a> {
    /// The model, as an error names it.
    name: &'static str,
    world_size: usize,
    /// The ranks to write; every rank when empty, and each below `world_size`.
    ranks: &'a [usize],
    pad_moe_640: bool,
    verify: bool,
    /// Whether the pack has no 640-padded layout, so `--no-pad-moe-640` is meaningful rather
    /// than a DeepSeek layout this pack does not implement.
    allows_no_pad: bool,
}

impl SlotPack<'_> {
    /// Converts each rank of the checkpoint in `dir` with `convert` one at a time, so one rank's
    /// share is all the converter holds, and reads each file back: its index always, every
    /// digest when `verify` asks. A world or rank the model does not split over is the pack's to
    /// refuse.
    fn convert<X: ShownRecords>(
        &self,
        dir: &Path,
        convert: impl Fn(&SafeTensorsSource, TpLayout, &str) -> Result<WrittenRank, String>,
    ) -> Result<Vec<String>, String> {
        if !self.pad_moe_640 && !self.allows_no_pad {
            return Err(format!(
                "--no-pad-moe-640 is DeepSeek's routed-expert layout, and this checkpoint is {}",
                self.name
            ));
        }
        let world_size = self.world_size;
        let ranks = TpLayout::selected_ranks(world_size, self.ranks)
            .map_err(|error| format!("{}: {error}", self.name))?;
        let source = sparkflash_weights::safetensors::open_checkpoint(dir)
            .map_err(|error| format!("{}: {error}", dir.display()))?;
        let label = dir.file_name().map_or_else(
            || dir.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        let mut lines = Vec::new();
        for rank in ranks {
            let layout = TpLayout { rank, world_size };
            let failed = |error: String| format!("{} rank {rank}/{world_size}: {error}", self.name);
            let started = Instant::now();
            let converted = convert(&source, layout, &label).map_err(failed)?;
            let index = if self.verify {
                SlotIndex::<X>::verify(&converted.path, layout)
            } else {
                SlotIndex::<X>::read(&converted.path, layout).map(|(_, index)| index)
            }
            .map_err(failed)?;
            lines.push(format!(
                "sparkflash convert: {} rank {rank}/{world_size}: wrote {} ({} bytes, {} weights{}, header_hash={:#018x}, file_digest={:#018x}, verified={}, {} ms)",
                X::MODEL,
                converted.path.display(),
                converted.file_bytes,
                converted.slots,
                index.extra.shown(),
                converted.header_hash,
                converted.file_digest,
                self.verify,
                started.elapsed().as_millis(),
            ));
        }
        Ok(lines)
    }
}

/// One walk-ordered rank file's index, checked as the rank and world its preamble names, and
/// with `verify_weights` every slot's digest.
fn inspect_slot_file<X: ShownRecords>(
    path: &Path,
    preamble: ConvertedPreamble,
    verify_weights: bool,
) -> Result<Vec<String>, String> {
    let layout = TpLayout {
        rank: preamble.rank,
        world_size: preamble.world,
    };
    let index = if verify_weights {
        SlotIndex::<X>::verify(path, layout)?
    } else {
        SlotIndex::<X>::read(path, layout)?.1
    };
    Ok(vec![format!(
        "sparkflash convert inspect {}: {} rank {}/{}, {} weights{} from {}, data_offset={}, padded_data_bytes={}, header_hash={:#018x}, file_digest={:#018x}, weights_verified={verify_weights}",
        path.display(),
        index.model,
        index.rank,
        index.world,
        index.slots.len(),
        index.extra.shown(),
        index.source,
        preamble.data_offset,
        preamble.padded_data_bytes,
        preamble.header_hash,
        index.file_digest,
    )])
}

fn inspect_file(path: &Path, verify_weights: bool) -> Result<Vec<String>, String> {
    let (preamble, index): (_, Value) = read_index(path)?;
    let model = index.get("model").and_then(Value::as_str);
    // The crystal's walk format (`WalkSpecs`) has no writer in this build: GLM converts on the
    // base now, so a file from that format is refused by name rather than read with its
    // selftest type from a crate that is on its way out.
    if model == Some(Nvfp4Scalars::MODEL) {
        return inspect_slot_file::<Nvfp4Scalars>(path, preamble, verify_weights);
    }
    if model == Some(DynamicRecords::MODEL) {
        return inspect_slot_file::<DynamicRecords>(path, preamble, verify_weights);
    }
    if model == Some(InklingRecords::MODEL) {
        return inspect_slot_file::<InklingRecords>(path, preamble, verify_weights);
    }
    let (preamble, header) = inspect_converted_rank(path)?;
    if verify_weights {
        verify_converted_file(path)?;
    }
    Ok(vec![format!(
        "sparkflash convert inspect {}: rank {}/{}, {} tensors ({} B12x, {} 640-padded MoE), data_offset={}, allocated_bytes={}, padded_data_bytes={}, header_hash={:#018x}, file_digest={:#018x}, weights_verified={verify_weights}",
        path.display(),
        header.rank,
        header.world,
        header.tensors.len(),
        header.tiled_tensors,
        header.padded_moe_tensors,
        preamble.data_offset,
        header.allocated_bytes,
        header.padded_data_bytes,
        preamble.header_hash,
        header.file_digest,
    )])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_tiny_safetensors(dir: &Path) {
        let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            (
                "layers.0.attn.wq_a.weight",
                "F8_E4M3",
                vec![32, 32],
                vec![3u8; 1024],
            ),
            (
                "layers.0.attn.wq_a.scale",
                "F8_E8M0",
                vec![1, 1],
                vec![0x7f],
            ),
            ("norm.weight", "BF16", vec![32], vec![1u8; 64]),
        ];
        let shard_name = "model-00001-of-00001.safetensors";
        let mut header = String::from("{");
        let mut offset = 0u64;
        for (idx, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
            if idx > 0 {
                header.push(',');
            }
            let begin = offset;
            offset += bytes.len() as u64;
            let shape_text = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_text}],\"data_offsets\":[{begin},{offset}]}}"
            ));
        }
        header.push('}');
        let mut header_bytes = header.into_bytes();
        while (8 + header_bytes.len()) % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        for (_, _, _, bytes) in &tensors {
            file_bytes.extend_from_slice(bytes);
        }
        fs::write(dir.join(shard_name), file_bytes).expect("write shard");
        let mut weight_map = String::new();
        for (idx, (name, _, _, _)) in tensors.iter().enumerate() {
            if idx > 0 {
                weight_map.push(',');
            }
            weight_map.push_str(&format!("\"{name}\":\"{shard_name}\""));
        }
        let index_text = format!("{{\"metadata\":{{}},\"weight_map\":{{{weight_map}}}}}");
        fs::write(dir.join("model.safetensors.index.json"), index_text).expect("write index");
    }

    #[test]
    fn convert_cli_writes_and_inspects_rank_file() {
        let ckpt = tempfile::tempdir().expect("ckpt");
        let out = tempfile::tempdir().expect("out");
        write_tiny_safetensors(ckpt.path());

        let lines = run_lines(&[
            "--checkpoint",
            ckpt.path().to_str().unwrap(),
            "--output-dir",
            out.path().to_str().unwrap(),
            "--tp-world-size",
            "4",
            "--tp-rank",
            "0",
        ])
        .expect("convert rank 0");
        assert!(lines.iter().any(|l| l.contains("rank 0/4")));

        let rank0 = out.path().join("rank-0-of-4.bin");
        let inspect_lines = run_lines(&["--inspect", rank0.to_str().unwrap(), "--verify-weights"])
            .expect("inspect rank 0");
        assert!(inspect_lines[0].contains("weights_verified=true"));
    }

    /// `--base` sends a Qwen checkpoint through the base's converter (W1): the base's rank files
    /// and manifest, planned from the layout's stated splits, at the world the flag names. It
    /// names a conversion's converter, so `--inspect` refuses it.
    #[test]
    fn base_converts_a_qwen_checkpoint_through_the_base_converter() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        let config = sparkflash_model_qwen4_exp::Qwen4ExpConfig {
            num_key_value_heads: 4,
            linear_num_key_heads: 4,
            linear_num_value_heads: 4,
            // The MTP stage's FP8 experts split in 128-row tiles (doc 09 D1): two ranks need two.
            moe_intermediate_size: 256,
            ..sparkflash_model_qwen4_exp::Qwen4ExpConfig::tiny()
        };
        sparkflash_model_qwen4_exp::write_synthetic_checkpoint(directory.path(), &config, 7)
            .expect("the fixture writes");
        let output = tempfile::tempdir().expect("an output directory");
        let lines = run_lines(&[
            "--checkpoint",
            directory.path().to_str().unwrap(),
            "--output-dir",
            output.path().to_str().unwrap(),
            "--tp-world-size",
            "2",
            "--base",
        ])
        .expect("the Qwen fixture converts through the base");
        assert!(lines[0].contains("rank 0/2"), "{}", lines[0]);
        assert!(
            lines.iter().any(|line| line.contains("manifest")),
            "{lines:?}"
        );
        assert!(output.path().join("rank-1-of-2.bin").is_file());
        assert!(
            output
                .path()
                .join(sparkflash_device::converted::CONVERTED_MANIFEST_NAME)
                .is_file()
        );
        let error = run_lines(&[
            "--inspect",
            output.path().join("rank-0-of-2.bin").to_str().unwrap(),
            "--base",
        ])
        .expect_err("--inspect reads the file's own converter");
        assert!(
            error.contains("--base names a conversion's converter"),
            "{error}"
        );
    }

    /// `--base` sends an Inkling checkpoint through the base's converter too (doc 09 W): the
    /// tiny written from its description with the release's quantization groups converts at
    /// worlds 1, 2 and 4, every rank's file and the manifest written, and an `--expert-split`
    /// (the crate's rank-file layout) is not the base's.
    #[test]
    fn base_converts_an_inkling_checkpoint_through_the_base_converter() {
        const CONFIG: &str = include_str!(
            "../../sparkflash-model-deepseek-v41/tests/fixtures/inkling-tiny/config.json"
        );
        const QUANT: &str =
            include_str!("../../sparkflash-model-inkling2/config/inkling2_small.hf_quant.json");
        let directory = tempfile::tempdir().expect("a temporary directory");
        // The tiny's 32-wide experts hold one MXFP8 scale column a down row, which no split
        // past one rank divides; 128 gives four ranks one each.
        let mut config: serde_json::Value = serde_json::from_str(CONFIG).expect("the tiny parses");
        config["text_config"]["intermediate_size"] = 128.into();
        std::fs::write(directory.path().join("config.json"), config.to_string())
            .expect("the config writes");
        std::fs::write(directory.path().join("hf_quant_config.json"), QUANT)
            .expect("the groups write");
        let architecture = sparkflash_model::Architecture::from_checkpoint_dir(directory.path())
            .expect("Inkling parses");
        sparkflash_model_deepseek_v41::checkpoint::write_described_checkpoint(
            directory.path(),
            &architecture,
            7,
            2,
        )
        .expect("the tiny writes");
        for world in [1usize, 2, 4] {
            let output = tempfile::tempdir().expect("an output directory");
            let world_text = world.to_string();
            let lines = run_lines(&[
                "--checkpoint",
                directory.path().to_str().unwrap(),
                "--output-dir",
                output.path().to_str().unwrap(),
                "--tp-world-size",
                &world_text,
                "--base",
            ])
            .unwrap_or_else(|error| panic!("world {world}: {error}"));
            assert!(
                lines.iter().any(|line| line.contains("manifest")),
                "{lines:?}"
            );
            for rank in 0..world {
                assert!(
                    output
                        .path()
                        .join(format!("rank-{rank}-of-{world}.bin"))
                        .is_file(),
                    "world {world} rank {rank}"
                );
            }
        }
    }

    /// A checkpoint whose `config.json` names Qwen4-Exp is the Qwen pack's to convert: TP=1 by
    /// default, and one file a rank of the world `--tp-world-size` names. `--inspect` reads a
    /// rank file by the model and layout its own index names.
    #[test]
    fn a_qwen_checkpoint_and_rank_file_go_to_the_qwen_pack() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        // Four heads, four key-value heads and a 128-wide expert split over 1, 2 and 4 ranks.
        let config = sparkflash_model_qwen4_exp::Qwen4ExpConfig {
            num_key_value_heads: 4,
            linear_num_key_heads: 4,
            linear_num_value_heads: 4,
            moe_intermediate_size: 128,
            ..sparkflash_model_qwen4_exp::Qwen4ExpConfig::tiny()
        };
        sparkflash_model_qwen4_exp::write_synthetic_checkpoint(directory.path(), &config, 7)
            .expect("the fixture writes");
        let output = tempfile::tempdir().expect("an output directory");
        let lines = run_lines(&[
            "--checkpoint",
            directory.path().to_str().unwrap(),
            "--output-dir",
            output.path().to_str().unwrap(),
        ])
        .expect("the Qwen fixture converts");
        assert!(lines[0].contains("qwen4-exp rank 0/1"), "{}", lines[0]);
        let error = run_lines(&[
            "--checkpoint",
            directory.path().to_str().unwrap(),
            "--output-dir",
            output.path().to_str().unwrap(),
            "--no-pad-moe-640",
        ])
        .expect_err("Qwen4-Exp has no 640-wide padding");
        assert!(error.contains("this checkpoint is Qwen4-Exp"), "{error}");
        let file = output.path().join("rank-0-of-1.bin");
        assert!(file.is_file());
        let inspected = run_lines(&["--inspect", file.to_str().unwrap(), "--verify-weights"])
            .expect("the rank file inspects");
        assert!(inspected[0].contains("qwen4-exp"), "{}", inspected[0]);
        assert!(
            inspected[0].contains("weights_verified=true"),
            "{}",
            inspected[0]
        );

        let sharded = tempfile::tempdir().expect("a sharded output directory");
        let lines = run_lines(&[
            "--checkpoint",
            directory.path().to_str().unwrap(),
            "--output-dir",
            sharded.path().to_str().unwrap(),
            "--tp-world-size",
            "2",
            "--tp-rank",
            "1",
        ])
        .expect("rank 1 of 2 converts");
        assert!(lines[0].contains("qwen4-exp rank 1/2"), "{}", lines[0]);
        let error = run_lines(&[
            "--checkpoint",
            directory.path().to_str().unwrap(),
            "--tp-world-size",
            "0",
        ])
        .expect_err("a world of no ranks");
        assert!(
            error.contains("--tp-world-size: 0 is not a positive integer"),
            "{error}"
        );
        let error = run_lines(&[
            "--checkpoint",
            directory.path().to_str().unwrap(),
            "--output-dir",
            sharded.path().to_str().unwrap(),
            "--tp-world-size",
            "2",
            "--ranks",
            "1,2",
        ])
        .expect_err("rank 2 of a world of 2");
        assert!(
            error.contains("Qwen4-Exp: rank 2 is outside world_size 2"),
            "{error}"
        );
        let rank = sharded.path().join("rank-1-of-2.bin");
        assert!(rank.is_file());
        let inspected = run_lines(&["--inspect", rank.to_str().unwrap(), "--verify-weights"])
            .expect("the sharded rank file inspects");
        assert!(inspected[0].contains("rank 1/2"), "{}", inspected[0]);
        assert!(
            inspected[0].contains("weights_verified=true"),
            "{}",
            inspected[0]
        );
    }
}
