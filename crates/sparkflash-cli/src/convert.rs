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
//! - Routed MoE down-projection (`w2`) weights and scales keep their stored rows; the 640-wide
//!   padding this converter once wrote is retired, and a padded file is refused at load (doc 11
//!   W3a). So is `--no-pad-moe-640`, which chose it: naming it is refused.
//! - Scales are stored immediately next to their weights.
//! - A 4096-byte-aligned header block at the start of the file holds the tensor index
//!   (`name -> offset, length`), `header_hash`, and `file_digest`.
//!
//! Qwen's, GLM-5.3's and Inkling-2's checkpoints convert through the base's converter, the same
//! walk over the description's stated splits, and so does a checkpoint no registration names: its
//! layout is derived from its headers when no file describes it (doc 11 C3a). Dory's arm reads
//! its safetensors, so its checkpoint has nothing to convert and is refused by name. `--inspect`
//! refuses the retired formats (the Qwen crate's, Inkling-2's, the shared walk's) by the model a
//! file's index names.
//!
//! `--model ORG/REPO` resolves the snapshot through the hub cache. Dispatch is the checkpoint's
//! own layout: the world its `[release]` converts at, and its schedule (a recurrent release reads
//! its safetensors; doc 11 S2b).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::Value;
use sparkflash_device::converted::{
    ConvertOptions, convert_checkpoint, inspect_converted_rank, read_index, verify_converted_file,
};
use sparkflash_model::{Architecture, Schedule, Target};
use sparkflash_ops::engine_plan::EnginePlan;

/// Prints one job-progress line for the web control plane and flushes it so the reader sees it
/// while the conversion is still running.
fn emit_progress(done: u64, total: u64, detail: &str) {
    let line = serde_json::json!({"done": done, "total": total, "detail": detail});
    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(stdout, "@progress {line}");
    let _ = stdout.flush();
}

/// Usage string for `sparkflash convert`.
pub const USAGE: &str = "sparkflash convert (--checkpoint DIR | --model ORG/REPO) [--output-dir DIR] [--tp-world-size W] [--tp-rank R | --ranks 0,1,2,3] [--base] [--no-verify] | sparkflash convert --inspect FILE [--verify-weights]";

/// The refusal `--no-pad-moe-640` gets. The flag turned off the 640-wide routed down-projection
/// rows; no served body reads those rows, so the converter writes only the stored ones (doc 11 W3a)
/// and the flag has nothing to turn off.
const NO_PAD_RETIRED: &str = "--no-pad-moe-640 is retired: the converter always writes the routed down projections at their stored rows (the 640-wide padding is retired); drop the flag";

/// The refusal `--expert-split` gets. The flag chose how Inkling-2's own rank files divided the
/// routed experts; its family converts through the base's converter now, whose rank files split
/// the experts by the share the checkpoint's layout states, so the flag has nothing to choose.
const EXPERT_SPLIT_RETIRED: &str = "--expert-split is retired: Inkling-2 converts through the base's converter, whose rank files split the routed experts by the share the layout states";

/// The model name Inkling-2's retired plan-ordered rank files recorded in their index.
const RETIRED_INKLING_MODEL: &str = "inkling2";

/// The model name the Qwen3.8 crate's retired walk-ordered rank files recorded in their index.
const RETIRED_QWEN_MODEL: &str = "qwen4-exp";

/// The model name the shared walk's retired raw-tensor rank files recorded in their index.
const RETIRED_DYNAMIC_MODEL: &str = "dynamic";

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
    // The registration's world unless the operator names one.
    let mut world_size: Option<usize> = None;
    let mut ranks: Vec<usize> = Vec::new();
    let mut verify = true;
    // States the converter every described family already goes through (the base's).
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
            "--no-pad-moe-640" => return Err(NO_PAD_RETIRED.to_owned()),
            // Inkling-2's retired rank-file layout: refused by name, never accepted and dropped.
            "--expert-split" => return Err(EXPERT_SPLIT_RETIRED.to_owned()),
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
        if base {
            return Err(
                "--base names a conversion's converter; --inspect reads the file's own".to_owned(),
            );
        }
        return inspect_file(&path, verify_weights);
    }
    // The world a described checkpoint's conversion writes (the flag's, else its release's).
    let mut described_world: Option<usize> = None;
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
    let out_dir = output_dir
        .unwrap_or_else(|| sparkflash_weights::home::default_converted_dir(&checkpoint_dir));
    if checkpoint_config(&checkpoint_dir)?.is_some() {
        described = true;
        let unparsed =
            |error: String| format!("{}: {error}", checkpoint_dir.join("config.json").display());
        // The plan is the dispatch: the checkpoint's own architecture is matched to its layout.
        // A document that does not parse is a refusal naming the file, never a silent
        // fall-through to DeepSeek's loader, and a family with two releases its layouts do not
        // tell apart is refused before it converts as either (D199).
        let architecture = Architecture::from_checkpoint_dir(&checkpoint_dir)
            .map_err(|error| unparsed(error.to_string()))?;
        sparkflash_model::find_model_for(&architecture).map_err(&unparsed)?;
        // The layout states how the checkpoint converts: the world its release shards at, and
        // whether it converts at all. A checkpoint no shipped layout describes is a novel one:
        // it converts on the base, from the layout derived from its headers (doc 11 C3a, D205).
        let layout = sparkflash_model::layout::matching(&architecture)
            .map_err(|error| unparsed(error.to_string()))?;
        let release = layout.as_ref().and_then(|layout| layout.release.as_ref());
        if let Some(layout) = layout.as_ref()
            && layout.schedule == Schedule::Recurrence
        {
            return Err(format!(
                "{} is a {} checkpoint, whose release reads its safetensors directly (its layout \
                 {} states the recurrence schedule): there is nothing to convert; serve it from \
                 the checkpoint",
                checkpoint_dir.display(),
                release.map_or(architecture.family.as_str(), |release| release
                    .label
                    .as_str()),
                layout.id
            ));
        }
        if release.is_none() {
            let value: Value =
                serde_json::from_str(&checkpoint_config(&checkpoint_dir)?.unwrap_or_default())
                    .map_err(|error| unparsed(error.to_string()))?;
            let source = sparkflash_weights::safetensors::open_checkpoint(&checkpoint_dir)
                .map_err(|error| format!("{}: {error}", checkpoint_dir.display()))?;
            let refused = |reason: String| {
                let unsupported = crate::dynamic::unsupported_parts(&architecture);
                let host = if unsupported.is_empty() {
                    "the host reference serves it from its safetensors with no conversion \
                     (SPARKFLASH_DENSE_DEVICE=0)"
                        .to_owned()
                } else {
                    let names: Vec<String> = unsupported.iter().map(ToString::to_string).collect();
                    format!(
                        "nor does the host reference run it: it names parts the host reference \
                         does not support: {}",
                        names.join(", ")
                    )
                };
                format!(
                    "{} (model_type {:?}) does not convert on the base: {reason}; {host}",
                    checkpoint_dir.display(),
                    architecture.family
                )
            };
            sparkflash_ops::derived_layout::register(&architecture, &value, &source)
                .map_err(&refused)?;
            sparkflash_device::converted::described_classes(&architecture).map_err(&refused)?;
        }
        // A novel checkpoint converts at one Spark unless the operator names its group's world.
        let world = world_size.unwrap_or(release.map_or(1, |release| release.world));
        let config_path = checkpoint_dir.join("config.json");
        let _plan = EnginePlan::from_path(&config_path, Target::Sm121, world, 0)
            .map_err(|error| unparsed(format!("the execution plan: {error}")))?;
        // Every described checkpoint converts through the base's converter, with or without
        // --base: the flag states what it already does. Inkling's expert stacks split by the
        // layout's stated intermediate share, read in their stored order.
        described_world = Some(world);
    }
    if base && !described {
        return Err(format!(
            "--base converts a described checkpoint through the base's converter, and {} has no config.json naming one",
            checkpoint_dir.display()
        ));
    }
    let world_size = described_world.or(world_size).unwrap_or(4);
    let options = ConvertOptions {
        checkpoint_dir,
        output_dir: out_dir.clone(),
        world_size,
        ranks,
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
    let tables = out_dir.join(sparkflash_weights::rank_file::TABLES_DIR);
    for table in &manifest.tables {
        lines.push(format!(
            "sparkflash convert: paged table: {} ({} bytes, {})",
            tables.join(&table.shard).display(),
            table.bytes,
            table.placed,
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

fn inspect_file(path: &Path, verify_weights: bool) -> Result<Vec<String>, String> {
    let (_, index): (_, Value) = read_index(path)?;
    let model = index.get("model").and_then(Value::as_str);
    // The Qwen3.8 crate's walk-ordered format went with its crate (doc 11 C-del): both releases
    // convert on the base, so a file from that format is refused by name.
    if model == Some(RETIRED_QWEN_MODEL) {
        return Err(format!(
            "{} is a Qwen3.8 rank file in the retired crate's walk-ordered format; reconvert the checkpoint (sparkflash convert), which writes the base's ranks",
            path.display()
        ));
    }
    // The shared walk's raw-tensor format went with the walk (doc 11 C3a): nothing served from
    // it, and a novel checkpoint converts on the base, so a file from it is refused by name.
    if model == Some(RETIRED_DYNAMIC_MODEL) {
        return Err(format!(
            "{} is a rank file in the retired dynamic walk format, which nothing serves from; reconvert the checkpoint (sparkflash convert), which writes the base's ranks, or serve it from its safetensors",
            path.display()
        ));
    }
    // Inkling-2's plan-ordered format went with its crate: its family converts on the base now,
    // so a file from that format is refused by name rather than misread as the base's.
    if model == Some(RETIRED_INKLING_MODEL) {
        return Err(format!(
            "{} is an Inkling-2 rank file in the retired plan-ordered format; reconvert the checkpoint (sparkflash convert), which writes the base's ranks",
            path.display()
        ));
    }
    let (preamble, header) = inspect_converted_rank(path)?;
    if verify_weights {
        verify_converted_file(path)?;
    }
    Ok(vec![format!(
        "sparkflash convert inspect {}: rank {}/{}, {} tensors ({} B12x, {} 640-padded MoE), data_offset={}, allocated_bytes={}, padded_data_bytes={}, header_hash={:#018x}, file_digest={:#018x}, weights_verified={verify_weights}, plan_hash={:#018x}, layout_digest={:#018x}",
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
        header.plan_hash,
        header.layout_digest(),
    )])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// The tiny Qwen3.8 documents, NVFP4 and FP8 (the deleted crate's fixtures, carried as
    /// configurations: the base writes their tensors from the layout).
    const QWEN_TINY: &str =
        include_str!("../../sparkflash-model-deepseek-v41/tests/fixtures/qwen38-tiny/config.json");
    const QWEN_TINY_FP8: &str = include_str!(
        "../../sparkflash-model-deepseek-v41/tests/fixtures/qwen38-tiny-fp8/config.json"
    );

    /// Write a tiny Qwen3.8 checkpoint into `directory`: `document` with its `text_config`
    /// fields overridden, every tensor its layout plans (`write_described_checkpoint`).
    fn qwen_tiny(directory: &std::path::Path, document: &str, overrides: &[(&str, u64)]) {
        let mut config: serde_json::Value =
            serde_json::from_str(document).expect("the tiny parses");
        for (field, value) in overrides {
            config["text_config"][*field] = (*value).into();
        }
        fs::write(directory.join("config.json"), config.to_string()).expect("the config writes");
        let architecture = sparkflash_model::Architecture::from_checkpoint_dir(directory)
            .expect("the tiny Qwen parses");
        sparkflash_model_deepseek_v41::checkpoint::write_described_checkpoint(
            directory,
            &architecture,
            7,
            1,
        )
        .expect("the tiny writes");
    }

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
        // The released configuration, so each tensor is planned by the class its layout row
        // states (doc 11 W2b): a checkpoint with no description has no rows.
        fs::write(
            dir.join("config.json"),
            include_str!(
                "../../sparkflash-model-deepseek-v41/config/deepseek_v41_flash.released.json"
            ),
        )
        .expect("write config.json");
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
        assert!(inspect_lines[0].contains("plan_hash=0x"));
        assert!(inspect_lines[0].contains("layout_digest=0x"));
    }

    /// `--base` sends a Qwen checkpoint through the base's converter (W1): the base's rank files
    /// and manifest, planned from the layout's stated splits, at the world the flag names. It
    /// names a conversion's converter, so `--inspect` refuses it.
    #[test]
    fn base_converts_a_qwen_checkpoint_through_the_base_converter() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        // The MTP stage's FP8 experts split in 128-row tiles (doc 09 D1): two ranks need two.
        qwen_tiny(
            directory.path(),
            QWEN_TINY,
            &[
                ("num_key_value_heads", 4),
                ("linear_num_key_heads", 4),
                ("linear_num_value_heads", 4),
                ("moe_intermediate_size", 256),
            ],
        );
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

    /// An Inkling checkpoint converts through the base's converter (doc 09 W), as GLM's does:
    /// the tiny written from its description with the release's quantization groups converts at
    /// worlds 1, 2 and 4, every rank's file and the manifest written, with or without `--base`
    /// (the flag states what the family already does). `--expert-split`, the deleted crate's
    /// rank-file layout, is refused by name rather than accepted and dropped.
    #[test]
    fn an_inkling_checkpoint_converts_through_the_base_converter() {
        const CONFIG: &str = include_str!(
            "../../sparkflash-model-deepseek-v41/tests/fixtures/inkling-tiny/config.json"
        );
        const QUANT: &str = include_str!("../../../models/configs/inkling2_small.hf_quant.json");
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
        // World 1 says --base; world 4 is the registration's, so it names no world at all.
        for (world, named, base) in [(1usize, true, true), (2, true, false), (4, false, false)] {
            let output = tempfile::tempdir().expect("an output directory");
            let world_text = world.to_string();
            let mut args = vec![
                "--checkpoint",
                directory.path().to_str().unwrap(),
                "--output-dir",
                output.path().to_str().unwrap(),
            ];
            if named {
                args.extend(["--tp-world-size", world_text.as_str()]);
            }
            if base {
                args.push("--base");
            }
            let lines = run_lines(&args).unwrap_or_else(|error| panic!("world {world}: {error}"));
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
        let error = run_lines(&[
            "--checkpoint",
            directory.path().to_str().unwrap(),
            "--expert-split",
            "rows",
        ])
        .expect_err("the retired layout flag is refused");
        assert!(
            error.contains("--expert-split is retired"),
            "the refusal should name the flag: {error}"
        );
    }

    /// The Qwen3.8 NVFP4 release converts through the base's converter (doc 11 C1): its
    /// registration names the base, so the rank file is the base's, with its plan hash.
    #[test]
    fn the_qwen_nvfp4_release_converts_on_the_base() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        qwen_tiny(
            directory.path(),
            QWEN_TINY,
            &[
                ("num_key_value_heads", 4),
                ("linear_num_key_heads", 4),
                ("linear_num_value_heads", 4),
            ],
        );
        let output = tempfile::tempdir().expect("an output directory");
        let lines = run_lines(&[
            "--checkpoint",
            directory.path().to_str().unwrap(),
            "--output-dir",
            output.path().to_str().unwrap(),
            "--tp-world-size",
            "1",
        ])
        .expect("the NVFP4 fixture converts on the base");
        assert!(
            lines[0].starts_with("sparkflash convert: rank 0/1: wrote"),
            "{}",
            lines[0]
        );
        let file = output.path().join("rank-0-of-1.bin");
        let inspected =
            run_lines(&["--inspect", file.to_str().unwrap()]).expect("the base rank file inspects");
        assert!(inspected[0].contains("plan_hash="), "{}", inspected[0]);
    }

    /// The Qwen3.8 FP8 release converts through the base's converter too (doc 11 C2a): the rank
    /// files are the base's at the world `--tp-world-size` names, the retired padding flag and a
    /// world of no ranks are refused by name, and a rank outside the world is refused.
    #[test]
    fn the_qwen_fp8_release_converts_on_the_base() {
        let directory = tempfile::tempdir().expect("a temporary directory");
        // Four heads, four key-value heads and a 256-wide expert split over 1 and 2 ranks of
        // whole 128-column FP8 tiles.
        qwen_tiny(
            directory.path(),
            QWEN_TINY_FP8,
            &[
                ("num_key_value_heads", 4),
                ("linear_num_key_heads", 4),
                ("linear_num_value_heads", 4),
                ("moe_intermediate_size", 256),
            ],
        );
        let output = tempfile::tempdir().expect("an output directory");
        let lines = run_lines(&[
            "--checkpoint",
            directory.path().to_str().unwrap(),
            "--output-dir",
            output.path().to_str().unwrap(),
            "--tp-world-size",
            "1",
        ])
        .expect("the FP8 fixture converts on the base");
        assert!(
            lines[0].starts_with("sparkflash convert: rank 0/1: wrote"),
            "{}",
            lines[0]
        );
        let file = output.path().join("rank-0-of-1.bin");
        let inspected = run_lines(&["--inspect", file.to_str().unwrap(), "--verify-weights"])
            .expect("the base rank file inspects");
        assert!(inspected[0].contains("plan_hash="), "{}", inspected[0]);
        assert!(
            inspected[0].contains("weights_verified=true"),
            "{}",
            inspected[0]
        );
        let error = run_lines(&[
            "--checkpoint",
            directory.path().to_str().unwrap(),
            "--output-dir",
            output.path().to_str().unwrap(),
            "--no-pad-moe-640",
        ])
        .expect_err("the retired padding flag is refused by name");
        assert!(error.contains("--no-pad-moe-640 is retired"), "{error}");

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
        assert!(lines[0].contains("rank 1/2"), "{}", lines[0]);
        assert!(sharded.path().join("rank-1-of-2.bin").is_file());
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
        assert!(error.contains("rank 2"), "{error}");
    }
}
