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

//! Inkling's description on the base's host forward, at tiny widths (doc 09 W).
//!
//! The checkpoint is the shared writer's `inkling` variant: every tensor the layout plans, in
//! the release's own stored names, classes and files, written from the description
//! (`write_described_checkpoint`) beside the release's own `hf_quant_config.json`. The tiny keeps
//! the release's 48 layers, so both expert formats are written as the release states them (the
//! NVFP4 layers 0-39 with their per-expert amax and outer denominator, the MXFP8 layers 40-47 with
//! their row scales), both relative layer kinds, the six-layer block residual and the drafter's
//! own `mtp.safetensors`; only the widths are small. The base opens it through the target's
//! description alone (`described::target_from_architecture`) and runs the walk whole, token by
//! token and in chunks.

use std::path::PathBuf;

use sparkflash_engine::checkpoint::write_described_checkpoint;
use sparkflash_engine::described;
use sparkflash_engine::forward::{InferenceEngine, SequenceState};
use sparkflash_model::Architecture;
use sparkflash_model::format::{NvFp4Wide, StoredFormat};

const CONFIG: &str = include_str!("fixtures/inkling-tiny/config.json");
/// The release's own quantization groups: the tiny keeps its 48 layers, so every group names a
/// tensor the tiny stores.
const QUANT: &str = include_str!("../../../models/configs/inkling2_small.hf_quant.json");

/// Sixteen ids under the tiny's cut of 250: past the windowed layers' eight positions and the
/// log scaling's floor of four, so the window trims and tau moves.
const TOKENS: [u32; 16] = [3, 17, 42, 5, 63, 0, 28, 9, 11, 200, 7, 33, 21, 60, 14, 90];

/// Every position's greedy id under the writer's recipes (the head's first rows are drawn wider,
/// so the argmax is decided by a margin), the release's expert activation rules (D127: activations follow the release's recipe)
/// and the producer's types (D128: BF16 module outputs and layer boundaries, f32 inside the
/// layer). The BF16 roundings move a random tiny's narrow margins.
const PINNED: [usize; 16] = [6, 6, 4, 1, 6, 3, 4, 1, 5, 2, 0, 3, 6, 3, 0, 7];

/// The ids with the type map taken off (every value f32, the stated BF16 stream unset): the release's activation recipe's (D127)
/// pin, exactly. With the activation rules off too (`SPARKFLASH_ACTIVATIONS=wide`) they are the
/// earlier `[2, 3, 4, 7, 6, 3, 4, 3, 6, 2, 0, 0, 5, 3, 0, 6]`.
const PINNED_F32: [usize; 16] = [3, 6, 6, 7, 1, 2, 4, 1, 5, 5, 5, 0, 7, 3, 5, 5];

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The tiny written into a scratch directory of its own (`tag` keeps two tests apart).
fn written(tag: &str) -> (Scratch, Architecture) {
    let directory = std::env::temp_dir().join(format!("inkling-tiny-{}-{tag}", std::process::id()));
    let scratch = Scratch(directory.clone());
    std::fs::create_dir_all(&directory).expect("a scratch directory");
    std::fs::write(directory.join("config.json"), CONFIG).expect("the config writes");
    std::fs::write(directory.join("hf_quant_config.json"), QUANT).expect("the groups write");
    let architecture = Architecture::from_checkpoint_dir(&directory).expect("Inkling parses");
    write_described_checkpoint(&directory, &architecture, 7, 2).expect("the checkpoint writes");
    (scratch, architecture)
}

fn engine() -> (Scratch, InferenceEngine) {
    engine_typed("engine", true)
}

/// The engine with the description's type map (`typed`), or with every value f32.
fn engine_typed(tag: &str, typed: bool) -> (Scratch, InferenceEngine) {
    let (scratch, architecture) = written(tag);
    let mut config = described::target_from_architecture(architecture).expect("the target stack");
    let wiring = config.wiring.as_mut().expect("Inkling states its wiring");
    assert!(wiring.bf16_stream && wiring.wide_norm_product);
    if !typed {
        wiring.bf16_stream = false;
        wiring.wide_norm_product = false;
    }
    let source = sparkflash_model::layout::open_checkpoint(
        &scratch.0,
        &scratch.0.join("model.safetensors.index.json"),
    )
    .expect("the checkpoint opens");
    let engine = InferenceEngine::new(
        config,
        Box::new(source),
        sparkflash_weights::linalg::REFERENCE_TENSOR_LIMIT,
    )
    .expect("the engine opens");
    (scratch, engine)
}

fn argmax(row: &[f32]) -> usize {
    (0..row.len())
        .max_by(|a, b| row[*a].total_cmp(&row[*b]))
        .expect("a row")
}

fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    rows.iter()
        .map(|row| row.iter().map(|value| value.to_bits()).collect())
        .collect()
}

#[test]
fn the_inkling_variant_writes_the_release_s_classes_and_files() {
    let (scratch, architecture) = written("files");
    let config = described::target_from_architecture(architecture).expect("the target stack");
    assert_eq!(config.n_layers, 48);
    assert_eq!(config.dense_format(), StoredFormat::BF16);
    assert_eq!(
        config
            .expert_format_at(39)
            .map(|format| format.tensor_wide()),
        Some(NvFp4Wide::Outer)
    );
    assert_eq!(
        config.expert_format_at(40),
        Some(StoredFormat::of(
            sparkflash_model::architecture::WeightFormat::MxFp8Row { block: 32 }
        ))
    );
    // The drafter's tensors are in their own file, outside the index, as the release stores them.
    let index: serde_json::Value = serde_json::from_slice(
        &std::fs::read(scratch.0.join("model.safetensors.index.json")).expect("the index"),
    )
    .expect("the index parses");
    let weight_map = index["weight_map"].as_object().expect("a weight map");
    assert!(scratch.0.join("mtp.safetensors").is_file());
    assert!(weight_map.values().all(|file| file != "mtp.safetensors"));
    let stacked = "model.llm.layers.0.mlp.experts.w13_weight";
    assert!(weight_map.contains_key(stacked), "{stacked}");
    assert!(weight_map.contains_key("model.llm.layers.47.mlp.experts.w2_weight_scale"));
}

#[test]
fn inkling_runs_from_its_description_whole_chunked_and_by_token_alike() {
    let (_scratch, engine) = engine();
    let config = engine.config().clone();
    let scored = config.unpadded_vocab;
    assert_eq!((scored, config.vocab_size), (250, 256));
    let positions: Vec<usize> = (0..TOKENS.len()).collect();

    let mut state = SequenceState::new(&config);
    let whole = engine
        .prefill_with_position_logits(&mut state, &TOKENS, &positions)
        .expect("the whole prompt runs")
        .rows;
    for row in &whole {
        assert!(
            row[..scored]
                .iter()
                .all(|value| value.is_finite() && value.abs() <= 30.0)
        );
        assert!(
            row[scored..]
                .iter()
                .all(|value| *value == f32::NEG_INFINITY)
        );
    }
    let ids: Vec<usize> = whole.iter().map(|row| argmax(row)).collect();
    assert_eq!(ids, PINNED);

    let mut by_token = SequenceState::new(&config);
    let tokens: Vec<Vec<f32>> = TOKENS
        .iter()
        .map(|token| {
            engine
                .prefill(&mut by_token, &[*token])
                .expect("a token runs")
                .logits
        })
        .collect();
    assert_eq!(bits(&tokens), bits(&whole), "token by token");

    // The cuts fall inside the first window and past it.
    let mut chunked = SequenceState::new(&config);
    let mut rows = Vec::new();
    for (start, end) in [(0, 3), (3, 11), (11, TOKENS.len())] {
        rows.extend(
            engine
                .prefill_with_position_logits(
                    &mut chunked,
                    &TOKENS[start..end],
                    &positions[..end - start],
                )
                .expect("a chunk runs")
                .rows,
        );
    }
    assert_eq!(bits(&rows), bits(&whole), "in chunks");
}

/// The type map (BF16 where the producer is BF16, D128) is the only change: with it taken off, the walk is the activation recipe's (D127) to the id.
#[test]
fn the_type_map_off_is_the_f32_walk() {
    let (_scratch, engine) = engine_typed("f32", false);
    let mut state = SequenceState::new(engine.config());
    let positions: Vec<usize> = (0..TOKENS.len()).collect();
    let rows = engine
        .prefill_with_position_logits(&mut state, &TOKENS, &positions)
        .expect("the whole prompt runs")
        .rows;
    let ids: Vec<usize> = rows.iter().map(|row| argmax(row)).collect();
    assert_eq!(ids, PINNED_F32);
}
