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

//! Inkling's whole-model seam gate on the host (doc 09 M): the base's host walk against the
//! Inkling crate's f32 host forward, on one checkpoint directory.
//!
//! The crate is the reference. For each prompt it prefills the prompt and decodes `--steps`
//! greedy ids; the base prefills the prompt and the reference's ids in one pass and returns the
//! logits at every scored position (the prompt's last and each decoded one). The bar is written
//! before the run (doc 07 section 3): at every position the base's argmax is the reference's
//! id, or, at a divergence, one of the reference's eight best ids at most `--tie-band` nats under
//! its choice (the regrouping band, `B = 0.2`, since the base multiplies the routing weight
//! before `w2` and the crate after it). The relative L2 of the scored logits is reported beside
//! each position. The drafter is not run: the target is described alone
//! (`described::target_from_architecture`).
//!
//! ```text
//! cargo run --release --example inkling_seam -- CHECKPOINT_DIR [--steps 8] [--tie-band 0.2]
//!     --prompt 1,2,3 [--prompt 4,5,6 ...]
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use sparkflash_model::Architecture;
use sparkflash_model_deepseek_v41::described;
use sparkflash_model_deepseek_v41::forward::{InferenceEngine, SequenceState};
use sparkflash_model_inkling2::config::Inkling2Config;
use sparkflash_model_inkling2::forward::{Inkling2State, Inkling2Weights};

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

fn log_softmax(values: &[f32]) -> Vec<f64> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = values.iter().map(|value| (*value as f64 - max).exp()).sum();
    let log_sum = sum.ln() + max;
    values.iter().map(|value| *value as f64 - log_sum).collect()
}

fn relative_l2(left: &[f32], right: &[f32]) -> f64 {
    let (mut diff, mut norm) = (0.0f64, 0.0f64);
    for (a, b) in left.iter().zip(right) {
        diff += (*a as f64 - *b as f64).powi(2);
        norm += (*b as f64).powi(2);
    }
    (diff / norm.max(f64::MIN_POSITIVE)).sqrt()
}

fn main() {
    if let Err(error) = run() {
        eprintln!("inkling_seam: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let directory = PathBuf::from(
        args.next()
            .ok_or("usage: inkling_seam CHECKPOINT_DIR ...")?,
    );
    let (mut steps, mut band, mut prompts) = (8usize, 0.2f64, Vec::<Vec<u32>>::new());
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--steps" => steps = value.parse().map_err(|error| format!("--steps: {error}"))?,
            "--tie-band" => {
                band = value
                    .parse()
                    .map_err(|error| format!("--tie-band: {error}"))?
            }
            "--prompt" => prompts.push(
                value
                    .split(',')
                    .map(|id| id.trim().parse::<u32>())
                    .collect::<Result<_, _>>()
                    .map_err(|error| format!("--prompt: {error}"))?,
            ),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if prompts.is_empty() {
        return Err("give at least one --prompt".to_owned());
    }

    // The reference: the crate over the stored names.
    let started = Instant::now();
    let crate_config =
        Inkling2Config::from_checkpoint_dir(&directory).map_err(|error| error.to_string())?;
    let crate_source = Arc::new(
        sparkflash_weights::safetensors::open_checkpoint(&directory)
            .map_err(|error| format!("the crate's source: {error}"))?,
    );
    let reference = Inkling2Weights::load(crate_config.clone(), crate_source)?;
    // The base: the target described alone, over the layout's slots and expert views.
    let architecture =
        Architecture::from_checkpoint_dir(&directory).map_err(|error| error.to_string())?;
    let config = described::target_from_architecture(architecture)?;
    let source = sparkflash_model::layout::open_checkpoint(
        &directory,
        &directory.join("model.safetensors.index.json"),
    )
    .map_err(|error| format!("the base's source: {error}"))?;
    let base = InferenceEngine::new(config.clone(), Box::new(source), 1 << 30)
        .map_err(|error| format!("the base engine: {error}"))?;
    let scored = match config.unpadded_vocab {
        0 => config.vocab_size,
        unpadded => unpadded,
    };
    eprintln!(
        "opened in {:.1} s: {} scored ids of {}",
        started.elapsed().as_secs_f64(),
        scored,
        config.vocab_size
    );

    let (mut exact, mut ties, mut failures, mut worst_tie) = (0usize, 0usize, 0usize, 0.0f64);
    for (index, prompt) in prompts.iter().enumerate() {
        // The reference's prompt logits and greedy continuation.
        let clock = Instant::now();
        let mut state = Inkling2State::new(&crate_config);
        let mut rows = Vec::with_capacity(steps + 1);
        let mut logits = Vec::new();
        for token in prompt {
            logits = reference.forward_token(*token, &mut state)?;
        }
        let mut sequence = prompt.clone();
        for step in 0..=steps {
            let id = argmax(&logits) as u32;
            rows.push(logits);
            if step == steps {
                break;
            }
            sequence.push(id);
            logits = reference.forward_token(id, &mut state)?;
        }
        let reference_time = clock.elapsed().as_secs_f64();
        // The base over the prompt and the reference's ids, every scored position in one pass.
        let clock = Instant::now();
        let positions: Vec<usize> = (prompt.len() - 1..sequence.len()).collect();
        let mut base_state = SequenceState::new(&config);
        let output = base
            .prefill_with_position_logits(&mut base_state, &sequence, &positions)
            .map_err(|error| format!("prompt {index}: the base: {error}"))?;
        let base_time = clock.elapsed().as_secs_f64();
        for (step, (reference_row, base_row)) in rows.iter().zip(&output.rows).enumerate() {
            if reference_row.len() != scored || base_row.len() != config.vocab_size {
                return Err(format!(
                    "prompt {index} step {step}: {} reference and {} base logits for {scored} scored of {}",
                    reference_row.len(),
                    base_row.len(),
                    config.vocab_size
                ));
            }
            if let Some(padding) = base_row[scored..]
                .iter()
                .find(|value| **value != f32::NEG_INFINITY)
            {
                return Err(format!(
                    "prompt {index} step {step}: a padding id scores {padding}"
                ));
            }
            let base_row = &base_row[..scored];
            let want = argmax(reference_row);
            let got = argmax(base_row);
            let distance = relative_l2(base_row, reference_row);
            let verdict = if got == want {
                exact += 1;
                "exact".to_owned()
            } else {
                let logprobs = log_softmax(reference_row);
                let mut order: Vec<usize> = (0..scored).collect();
                order.sort_by(|a, b| logprobs[*b].total_cmp(&logprobs[*a]));
                let gap = logprobs[want] - logprobs[got];
                if order[..8].contains(&got) && gap <= band {
                    ties += 1;
                    worst_tie = worst_tie.max(gap);
                    format!("tie {got} for {want} at {gap:.4} nats")
                } else {
                    failures += 1;
                    format!("FAIL {got} for {want} at {gap:.4} nats")
                }
            };
            println!("prompt {index} step {step}: {verdict}, relative L2 {distance:.3e}");
        }
        eprintln!(
            "prompt {index}: reference {reference_time:.1} s, base {base_time:.1} s for {} tokens",
            sequence.len()
        );
    }
    let verdict = if failures == 0 { "PASS" } else { "FAIL" };
    println!(
        "{verdict}: {exact} exact, {ties} ties (largest {worst_tie:.4} nats, band {band}), {failures} failures"
    );
    if failures == 0 {
        Ok(())
    } else {
        Err(format!("{failures} positions outside the bar"))
    }
}
