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

//! What the vision goldens share: reading a golden's bytes, bf16 values off the device, and the
//! one comparison line every tower harness prints (equal share, largest and mean absolute
//! difference, relative L2 error, cosine similarity).
//!
//! Each tower's harness had its own copy; the shared one keeps their lines comparable.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};
use std::path::Path;

/// The release's image front end, resolved from the checkpoint as the server resolves it: its
/// layout's `[image]` section and the processor documents beside it.
pub fn front(checkpoint: &Path) -> Result<sparkflash_vision::front_end::ImageFrontEnd, String> {
    let architecture = sparkflash_model::Architecture::from_checkpoint_dir(checkpoint)
        .map_err(|error| format!("{}: {error}", checkpoint.display()))?;
    sparkflash_vision::front_end::ImageFrontEnd::served(&architecture)?
        .ok_or_else(|| format!("{} states no image processor", checkpoint.display()))
}

/// The release's sample table (doc 11 V1e), from its tower's side of the front end, which needs
/// no tokenizer.
pub fn samples(checkpoint: &Path) -> Result<sparkflash_vision::front_end::SampleTable, String> {
    let architecture = sparkflash_model::Architecture::from_checkpoint_dir(checkpoint)
        .map_err(|error| format!("{}: {error}", checkpoint.display()))?;
    Ok(
        sparkflash_vision::front_end::TowerSide::served(&architecture)?
            .ok_or_else(|| format!("{} states no image processor", checkpoint.display()))?
            .samples()
            .clone(),
    )
}

/// A golden file's bytes, the path named in the error.
pub fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))
}

/// Little-endian bf16 words.
pub fn bf16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

/// `values` bf16 words from the device at `src`.
pub fn download(cuda: &Cuda, src: Deviceptr, values: usize) -> Result<Vec<u16>, String> {
    let mut bytes = vec![0u8; values * 2];
    cuda.copy_dtoh(&mut bytes, &src)?;
    Ok(bf16s(&bytes))
}

/// Little-endian f32 values, widened to f64.
pub fn f32s(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f64::from(f32::from_le_bytes(*b)))
        .collect()
}

/// Relative L2 error and cosine similarity of `got` against `want`, or an infinite error and a
/// cosine of -1 when the lengths differ, so no bar passes them.
pub fn closeness(got: &[f64], want: &[f64]) -> (f64, f64) {
    if got.len() != want.len() {
        return (f64::INFINITY, -1.0);
    }
    let (mut dot, mut got_sq, mut want_sq, mut diff_sq) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in got.iter().zip(want) {
        dot += x * y;
        got_sq += x * x;
        want_sq += y * y;
        diff_sq += (x - y) * (x - y);
    }
    (
        (diff_sq / want_sq).sqrt(),
        dot / (got_sq.sqrt() * want_sq.sqrt()),
    )
}

/// A bf16 word as f64.
pub fn widen(v: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(v) << 16))
}

/// One line comparing a device tensor with the reference's, answering its relative L2 error and
/// cosine similarity. Tensors of different lengths print their lengths and answer an infinite
/// error and a cosine of -1, so no bar passes them.
pub fn report(stage: &str, got: &[u16], want: &[u16]) -> (f64, f64) {
    if got.len() != want.len() {
        println!("  {stage}: {} values, reference {}", got.len(), want.len());
        return (f64::INFINITY, -1.0);
    }
    let (mut equal, mut max_abs, mut sum_abs) = (0usize, 0f64, 0f64);
    let (mut dot, mut got_sq, mut want_sq, mut diff_sq) = (0f64, 0f64, 0f64, 0f64);
    for (&a, &b) in got.iter().zip(want) {
        equal += usize::from(a == b);
        let (x, y) = (widen(a), widen(b));
        let d = (x - y).abs();
        max_abs = max_abs.max(d);
        sum_abs += d;
        dot += x * y;
        got_sq += x * x;
        want_sq += y * y;
        diff_sq += d * d;
    }
    let count = got.len() as f64;
    let cos = dot / (got_sq.sqrt() * want_sq.sqrt());
    let rel_l2 = (diff_sq / want_sq).sqrt();
    println!(
        "  {stage}: equal {:.4}  max abs {max_abs:.4}  mean abs {:.6}  rel L2 {rel_l2:.6}  cos {cos:.8}",
        equal as f64 / count,
        sum_abs / count,
    );
    (rel_l2, cos)
}
