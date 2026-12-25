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

//! Each registered configuration states the description its release's checkpoint presents
//! (doc 11 S4, D232: a registry row is held to its description).
//!
//! A serve keys the numerics registry on its served id and the fingerprint of the description
//! its layout reads from `config.json`. Each row's `description` is the fingerprint of its
//! release's carried configuration, so a release served from its own checkpoint claims its
//! version and a checkpoint read otherwise does not. `SPARKFLASH_RELEASE_CONFIGS=DIR` also checks
//! each release's deployed `config.json` at `DIR/<stem>.json`, where one is present.

use sparkflash_model::Architecture;
use sparkflash_model::numerics::Registry;

/// Every registered model, its carried configuration and the stem its deployed copy is read by.
const RELEASES: &[(&str, &str, &str)] = &[
    (
        "nvidia/Qwen3.8-Flash-Next-NVFP4",
        "qwen38_flash_next_nvfp4",
        include_str!("../../../models/configs/qwen38_flash_next_nvfp4.hf.json"),
    ),
    (
        "Qwen/Qwen3.8-Flash-Next-FP8",
        "qwen38_flash_next_fp8",
        include_str!("../../../models/configs/qwen38_flash_next_fp8.hf.json"),
    ),
    (
        "Qwen/Qwen3.6-35B-A3B-FP8",
        "qwen36_35b_a3b_fp8",
        include_str!("../../../models/configs/qwen36_35b_a3b_fp8.hf.json"),
    ),
    (
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "deepseek_v41_flash",
        include_str!("../../sparkflash-engine/config/deepseek_v41_flash.released.json"),
    ),
    (
        "zai-org/GLM-5.3-Flash",
        "glm53_flash",
        include_str!("../../../models/configs/glm53_flash.hf.json"),
    ),
    (
        "thinkingmachines/Inkling-2-Small",
        "inkling2_small",
        include_str!("../../../models/configs/inkling2_small.hf.json"),
    ),
    (
        "Qwen/Qwen4-35B-A3B-FP8",
        "qwen4_35b_a3b_fp8",
        include_str!("../../../models/configs/qwen4_35b_a3b_fp8.hf.json"),
    ),
    (
        "poolside/Laguna-S-2.1",
        "laguna_s_2_1",
        include_str!("../../../models/configs/laguna_s_2_1.hf.json"),
    ),
    (
        "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
        "dory1_0_4b_bf16",
        include_str!(
            "../../sparkflash-model-dory/config/nvidia_nemotron_labs_dory1_0_4b_bf16.hf.json"
        ),
    ),
];

/// The description fingerprint the serve computes for a checkpoint with this `config.json`.
fn fingerprint(text: &str) -> Result<String, String> {
    let architecture = Architecture::from_json(text).map_err(|error| error.to_string())?;
    let layout = sparkflash_model::layout::matching(&architecture)
        .map_err(|error| error.to_string())?
        .ok_or("no shipped layout describes it")?;
    let root: serde_json::Value = serde_json::from_str(text).map_err(|error| error.to_string())?;
    layout
        .description_fingerprint(&root)
        .map_err(|error| error.to_string())
}

#[test]
fn every_registered_description_is_its_releases() {
    let registry = Registry::embedded().expect("the embedded registry parses");
    let mut wrong = Vec::new();
    for entry in &registry.config {
        let Some((_, stem, text)) = RELEASES.iter().find(|(model, _, _)| *model == entry.model)
        else {
            wrong.push(format!(
                "{}: no carried configuration is listed",
                entry.model
            ));
            continue;
        };
        let found = fingerprint(text).unwrap_or_else(|error| panic!("{stem}: {error}"));
        if found != entry.description {
            wrong.push(format!(
                "{} world={}: registered {}, its release reads {found}",
                entry.model, entry.world, entry.description
            ));
        }
        if let Ok(directory) = std::env::var("SPARKFLASH_RELEASE_CONFIGS") {
            let path = std::path::Path::new(&directory).join(format!("{stem}.json"));
            if let Ok(deployed) = std::fs::read_to_string(&path) {
                let deployed =
                    fingerprint(&deployed).unwrap_or_else(|error| panic!("{stem}: {error}"));
                if deployed != entry.description {
                    wrong.push(format!(
                        "{}: {} reads {deployed}, registered {}",
                        entry.model,
                        path.display(),
                        entry.description
                    ));
                }
                eprintln!("{stem}: deployed {} reads {deployed}", path.display());
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The fingerprint reads what the layout reads and nothing else: a key it does not read and a
/// key it reads as ignored leave it, and a value it reads moves it.
#[test]
fn the_fingerprint_moves_only_with_what_the_layout_reads() {
    let (_, _, text) = RELEASES
        .iter()
        .find(|(_, stem, _)| *stem == "glm53_flash")
        .expect("GLM is listed");
    let base = fingerprint(text).expect("GLM is described");
    let mut root: serde_json::Value = serde_json::from_str(text).expect("parses");
    root["an_unread_key"] = serde_json::json!("anything");
    root["text_config"]["initializer_range"] = serde_json::json!(0.5);
    assert_eq!(fingerprint(&root.to_string()).expect("described"), base);
    root["vision_config"]["image_size"] = serde_json::json!(224);
    assert_ne!(fingerprint(&root.to_string()).expect("described"), base);
}
