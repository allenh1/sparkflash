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

//! Writes a synthetic checkpoint from a configuration document.
//!
//! `write-synthetic-checkpoint CONFIG.json OUT_DIR [SEED] [SHARDS]` writes every tensor the
//! DeepSeek text plan names for that configuration, in the released storage formats. A
//! description that stores its tensors under its own spelling (a layout slot named apart from its
//! stored name) is written in that spelling instead, every tensor its layout plans.

use std::path::Path;

use sparkflash_engine::checkpoint::{write_described_checkpoint, write_synthetic_checkpoint};
use sparkflash_engine::config::ModelConfig;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let config = args
        .next()
        .ok_or("usage: write-synthetic-checkpoint CONFIG.json OUT_DIR [SEED] [SHARDS]")?;
    let out = args
        .next()
        .ok_or("usage: write-synthetic-checkpoint CONFIG.json OUT_DIR [SEED] [SHARDS]")?;
    let seed: u64 = args
        .next()
        .map_or(Ok(7), |v| v.parse())
        .map_err(|error| format!("seed: {error}"))?;
    let shards: usize = args
        .next()
        .map_or(Ok(4), |v| v.parse())
        .map_err(|error| format!("shards: {error}"))?;
    let config_path = Path::new(&config).to_path_buf();
    let text =
        std::fs::read_to_string(&config_path).map_err(|error| format!("{config}: {error}"))?;
    // A release that writes its per-layer split only in its quantization groups keeps them in
    // `hf_quant_config.json` beside `config.json`; the architecture is then read from the
    // directory, as the loader reads it, and the groups are copied beside the weights.
    let quant = config_path.with_file_name("hf_quant_config.json");
    let architecture = if quant.is_file() {
        if config_path
            .file_name()
            .is_none_or(|name| name != "config.json")
        {
            return Err(format!(
                "{config}: hf_quant_config.json sits beside it, so the config must be named \
                 config.json for the directory to read as one checkpoint"
            ));
        }
        let parent = config_path.parent().unwrap_or(Path::new("."));
        sparkflash_model::Architecture::from_checkpoint_dir(parent)
    } else {
        sparkflash_model::Architecture::from_json(&text)
    }
    .map_err(|error| format!("config: {error}"))?;
    let own_spelling = sparkflash_model::layout::described_tensors(&architecture)
        .map_err(|error| format!("layout: {error}"))?
        .is_some_and(|tensors| {
            tensors.iter().any(|tensor| {
                tensor
                    .slot
                    .as_ref()
                    .is_some_and(|slot| *slot != tensor.name)
            })
        });
    std::fs::create_dir_all(&out).map_err(|error| format!("{out}: {error}"))?;
    // The writer does not write config.json (the checkpoint's own document); copy it beside the
    // weights so the loader reads the same document the tensors were planned from. A document
    // already in place is left alone: a copy onto itself truncates it.
    let place = |from: &Path, name: &str| -> Result<(), String> {
        let to = Path::new(&out).join(name);
        let same = match (from.canonicalize(), to.canonicalize()) {
            (Ok(from), Ok(to)) => from == to,
            _ => false,
        };
        if !same {
            std::fs::copy(from, &to).map_err(|error| format!("{name}: {error}"))?;
        }
        Ok(())
    };
    place(&config_path, "config.json")?;
    if quant.is_file() {
        place(&quant, "hf_quant_config.json")?;
    }
    if own_spelling {
        write_described_checkpoint(Path::new(&out), &architecture, seed, shards)?;
    } else {
        let config = ModelConfig::from_json(&text).map_err(|error| format!("config: {error}"))?;
        write_synthetic_checkpoint(Path::new(&out), &config, seed, shards)?;
    }
    println!("{out}: synthetic checkpoint written");
    Ok(())
}
