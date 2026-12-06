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

//! The shared host reference's logits for a checkpoint, as the producer capture reads them.
//!
//! `dump-host-logits [--boundaries DIR] CHECKPOINT_DIR OUT.json [TOKEN ...]` opens the
//! checkpoint through its description (the same open the forward uses), runs the default prompt
//! when no tokens are given, and writes every position's f32 logit row and its argmax. With
//! `--boundaries DIR` it also writes every layer's boundary tensors (`L<n>-<name>.f32` and
//! `shapes.json`) so a miss against the producer can be localised to a layer and sublayer.
//!
//! Two parity modes measure the types' share alone (doc 08 rule 2): `--types wide` keeps every
//! value the producer narrows to BF16 in f32 (the deleted GLM crate's type map), and
//! `--activations none` reads every FP8 linear's input unquantised. Neither is a serving mode.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use sparkflash_model_deepseek_v41::described::host_config;
use sparkflash_model_deepseek_v41::forward::{InferenceEngine, SequenceState};

/// Twenty tokens: five complete pools of four, past the tiny budget of two pools, so the ranking
/// and the tail both decide what a query reads (the described-GLM host test's prompt).
const TOKENS: [u32; 20] = [
    3, 17, 42, 5, 63, 0, 28, 9, 11, 200, 7, 33, 21, 60, 14, 90, 2, 150, 77, 8,
];

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1).peekable();
    let mut boundaries_dir: Option<PathBuf> = None;
    // D125's parity mode: `expanded` runs the producer's own order in the host reference, so the
    // absorbed form's distance from it is measured on the same inputs. A rank serves `absorbed`.
    let mut mla_form: Option<bool> = None;
    let mut wide_types = false;
    let mut quantised_activations = true;
    while let Some(flag) = args.peek() {
        if flag == "--boundaries" {
            args.next();
            let dir = args.next().ok_or("--boundaries needs a directory path")?;
            boundaries_dir = Some(PathBuf::from(dir));
        } else if flag == "--mla-form" {
            args.next();
            let form = args.next().ok_or("--mla-form needs absorbed or expanded")?;
            mla_form = Some(match form.as_str() {
                "absorbed" => false,
                "expanded" => true,
                other => {
                    return Err(format!(
                        "--mla-form {other}: the host reference knows absorbed and expanded"
                    ));
                }
            });
        } else if flag == "--types" {
            args.next();
            let types = args.next().ok_or("--types needs producer or wide")?;
            wide_types = match types.as_str() {
                "producer" => false,
                "wide" => true,
                other => {
                    return Err(format!(
                        "--types {other}: the host reference knows producer and wide"
                    ));
                }
            };
        } else if flag == "--activations" {
            args.next();
            let scheme = args.next().ok_or("--activations needs stated or none")?;
            quantised_activations = match scheme.as_str() {
                "stated" => true,
                "none" => false,
                other => {
                    return Err(format!(
                        "--activations {other}: the host reference knows stated and none"
                    ));
                }
            };
        } else {
            break;
        }
    }
    const USAGE: &str = "usage: dump-host-logits [--boundaries DIR] [--mla-form absorbed|expanded] \
                         [--types producer|wide] [--activations stated|none] CHECKPOINT_DIR \
                         OUT.json [TOKEN ...]";
    let checkpoint = args.next().ok_or(USAGE)?;
    let out = args.next().ok_or(USAGE)?;
    let tokens: Vec<u32> = args
        .map(|token| {
            token
                .parse()
                .map_err(|error| format!("token {token}: {error}"))
        })
        .collect::<Result<_, _>>()?;
    let tokens = if tokens.is_empty() {
        TOKENS.to_vec()
    } else {
        tokens
    };
    let directory = Path::new(&checkpoint);
    let text = std::fs::read_to_string(directory.join("config.json"))
        .map_err(|error| format!("{checkpoint}/config.json: {error}"))?;
    let mut config = host_config(&text).map_err(|error| format!("the description: {error}"))?;
    if let Some(expanded) = mla_form {
        let latent = config.absorbed_latent.as_mut().ok_or_else(|| {
            "--mla-form: the description states no absorbed latent to run either way".to_owned()
        })?;
        latent.expanded = expanded;
    }
    if wide_types || !quantised_activations {
        let wiring = config
            .wiring
            .as_mut()
            .filter(|wiring| wiring.bf16_stream)
            .ok_or(
                "--types and --activations: the description states no BF16 type map to depart from",
            )?;
        if !quantised_activations {
            wiring.activation_tile = 0;
        }
    }
    sparkflash_model_deepseek_v41::quant::set_wide_types(wide_types);
    let source = sparkflash_model::layout::open_checkpoint(
        directory,
        &directory.join("model.safetensors.index.json"),
    )
    .map_err(|error| format!("the checkpoint: {error}"))?;
    let engine = InferenceEngine::new(
        config.clone(),
        Box::new(source),
        sparkflash_weights::linalg::REFERENCE_TENSOR_LIMIT,
    )
    .map_err(|error| format!("the engine: {error}"))?;
    let positions: Vec<usize> = (0..tokens.len()).collect();
    let mut state = SequenceState::new(&config);
    let rows = engine
        .prefill_with_position_logits(&mut state, &tokens, &positions)
        .map_err(|error| format!("the prompt: {error}"))?
        .rows;
    if let Some(dir) = boundaries_dir {
        std::fs::create_dir_all(&dir)
            .map_err(|error| format!("create {}: {error}", dir.display()))?;
        let mut observed_state = SequenceState::new(&config);
        let observed = engine
            .prefill_observed(&mut observed_state, &tokens)
            .map_err(|error| format!("observed prompt: {error}"))?;
        let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for row in observed.boundary.rows() {
            for tensor in row.tensors() {
                if let Some(values) = tensor.data().as_f32() {
                    let file = format!("L{}-{}.f32", row.layer(), tensor.name());
                    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                    std::fs::write(dir.join(&file), &bytes)
                        .map_err(|error| format!("write {file}: {error}"))?;
                    shapes.insert(file, tensor.shape().to_vec());
                }
            }
        }
        std::fs::write(
            dir.join("shapes.json"),
            serde_json::to_vec_pretty(&shapes).map_err(|error| error.to_string())?,
        )
        .map_err(|error| format!("write shapes.json: {error}"))?;
    }
    let ids: Vec<usize> = rows
        .iter()
        .map(|row| {
            (0..row.len())
                .max_by(|a, b| row[*a].total_cmp(&row[*b]))
                .expect("a logit row")
        })
        .collect();
    let body = serde_json::json!({
        "schema": "sparkflash-host-logits/1",
        "tokens": tokens,
        "vocab": rows.first().map_or(0, Vec::len),
        "ids": ids,
        "logits": rows,
    });
    std::fs::write(
        &out,
        serde_json::to_vec(&body).map_err(|error| error.to_string())?,
    )
    .map_err(|error| format!("{out}: {error}"))?;
    println!(
        "{out}: {} positions, {} values a row",
        rows.len(),
        body["vocab"]
    );
    Ok(())
}
