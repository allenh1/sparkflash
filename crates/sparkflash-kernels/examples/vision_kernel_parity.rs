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

//! The shared vision kernels, bit for bit, between two cubin builds.
//!
//! A change to `opt_vision_sm121.cu` recompiles every image that carries its entries (the released
//! tower's, GLM's temporal and axial towers', Inkling's stack), and a recompiled entry can schedule
//! or contract differently without a source change to its own arithmetic. This harness runs each
//! shared entry the old images carry, from both builds, on the same seeded inputs at the shapes
//! those towers launch (1,024 wide, 16 heads of 64; partial row, column and key tiles included),
//! and requires every output word to be equal.
//!
//! Usage (on a CUDA node):
//!
//! ```text
//! cargo run --release -p sparkflash-kernels --example vision_kernel_parity -- --old DIR --new DIR
//! ```

#![forbid(unsafe_code)]

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel, Module};
use std::path::{Path, PathBuf};

#[path = "support/golden.rs"]
mod golden;
use golden::{download, read};

/// The images that carried the shared entries before the change, with whether each carries the
/// two-frame patchify.
const IMAGES: &[(&str, bool)] = &[
    ("opt_vision_sm121", false),
    ("opt_vision_sm121_s2", false),
    ("axial_vision_sm121", false),
    ("temporal_vision_sm121", true),
    ("relative_stack_sm121", false),
];

/// The old towers' width and heads (every old image's attention instance).
const DIM: usize = 1024;
const HEADS: usize = 16;
/// The two-frame patchify's patch side in the temporal image, and its padded feature row.
const PATCH: usize = 14;
const PATCH_STRIDE: usize = (2 * 3 * PATCH * PATCH).div_ceil(32) * 32;

fn main() {
    if let Err(error) = run() {
        eprintln!("vision_kernel_parity: {error}");
        std::process::exit(1);
    }
}

/// splitmix64, so both builds see the same inputs on every run.
struct Seeded(u64);

impl Seeded {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// `count` bf16 values uniform in `[-scale, scale)`, as little-endian bytes.
    fn bf16_bytes(&mut self, count: usize, scale: f32) -> Vec<u8> {
        (0..count)
            .flat_map(|_| {
                let unit = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
                let value = (unit * 2.0 - 1.0) * scale;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    fn bytes(&mut self, count: usize) -> Vec<u8> {
        (0..count).map(|_| self.next() as u8).collect()
    }
}

struct Pair {
    _modules: Vec<Module>,
    old: Kernel,
    new: Kernel,
}

fn pair(cuda: &Cuda, old: &[u8], new: &[u8], name: &'static str) -> Result<Pair, String> {
    let (old_module, old_kernel) = cuda.load_named(old, name)?;
    let (new_module, new_kernel) = cuda.load_named(new, name)?;
    Ok(Pair {
        _modules: vec![old_module, new_module],
        old: old_kernel,
        new: new_kernel,
    })
}

fn upload(cuda: &Cuda, bytes: &[u8], total: &mut usize) -> Result<Deviceptr, String> {
    let ptr = cuda.alloc(bytes.len(), total)?;
    cuda.copy_htod(&ptr, bytes)?;
    Ok(ptr)
}

/// Runs `launch` once per build into `out` (reset to `initial` first) and answers the number of
/// output words that differ.
fn compare(
    cuda: &Cuda,
    pair: &Pair,
    out: Deviceptr,
    initial: &[u8],
    launch: &dyn Fn(Kernel) -> Result<(), String>,
) -> Result<(usize, usize), String> {
    let mut results = Vec::new();
    for kernel in [pair.old, pair.new] {
        cuda.copy_htod(&out, initial)?;
        launch(kernel)?;
        cuda.synchronize()?;
        results.push(download(cuda, out, initial.len() / 2)?);
    }
    let differing = results[0]
        .iter()
        .zip(&results[1])
        .filter(|(a, b)| a != b)
        .count();
    Ok((differing, results[0].len()))
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let (mut old_dir, mut new_dir) = (None, None);
    while let Some(arg) = args.next() {
        let value = args.next().ok_or_else(|| format!("{arg} needs a value"))?;
        match arg.as_str() {
            "--old" => old_dir = Some(PathBuf::from(value)),
            "--new" => new_dir = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown flag {arg}")),
        }
    }
    let old_dir = old_dir.ok_or("--old is required")?;
    let new_dir = new_dir.ok_or("--new is required")?;
    let cuda = Cuda::load()?;
    let mut seeded = Seeded(0x5eed_f00d);
    let mut failures = Vec::new();
    let mut checked = 0usize;
    for &(image, temporal) in IMAGES {
        let cubin = |dir: &Path| read(&dir.join(format!("{image}.cubin")));
        let (old, new) = (cubin(&old_dir)?, cubin(&new_dir)?);
        let mut total = 0usize;
        let mut buffers = Vec::new();
        let mut verdict = |what: String, (differing, words): (usize, usize)| {
            checked += 1;
            println!("{image} {what}: {differing} of {words} words differ");
            if differing != 0 {
                failures.push(format!("{image} {what}"));
            }
        };

        // The GEMM at a partial row and column tile, every flag the old towers pass.
        let gemm = pair(&cuda, &old, &new, "opt_vision_gemm")?;
        let (m, n, k) = (300usize, 1000usize, 1024usize);
        let a = upload(&cuda, &seeded.bf16_bytes(m * k, 1.0), &mut total)?;
        let w = upload(&cuda, &seeded.bf16_bytes(n * k, 0.05), &mut total)?;
        let bias = upload(&cuda, &seeded.bf16_bytes(n, 0.5), &mut total)?;
        let initial = seeded.bf16_bytes(m * n, 1.0);
        let out = cuda.alloc(initial.len(), &mut total)?;
        buffers.extend([a, w, bias, out]);
        for flags in 0u64..4 {
            let launch = |kernel| {
                cuda.launch(
                    kernel,
                    (n.div_ceil(128) as u32, m.div_ceil(128) as u32, 1),
                    (256, 1, 1),
                    &[
                        a.0, w.0, bias.0, out.0, m as u64, n as u64, k as u64, k as u64, n as u64,
                        flags,
                    ],
                )
            };
            verdict(
                format!("opt_vision_gemm flags {flags}"),
                compare(&cuda, &gemm, out, &initial, &launch)?,
            );
        }

        // The attention over a partial last key tile.
        let attn = pair(&cuda, &old, &new, "opt_vision_attn")?;
        let tokens = 308usize;
        let qkv = upload(&cuda, &seeded.bf16_bytes(tokens * 3 * DIM, 2.0), &mut total)?;
        let initial = vec![0u8; tokens * DIM * 2];
        let out = cuda.alloc(initial.len(), &mut total)?;
        buffers.extend([qkv, out]);
        let launch = |kernel| {
            cuda.launch(
                kernel,
                (tokens.div_ceil(64) as u32, HEADS as u32, 1),
                (128, 1, 1),
                &[qkv.0, out.0, tokens as u64],
            )
        };
        verdict(
            "opt_vision_attn".to_string(),
            compare(&cuda, &attn, out, &initial, &launch)?,
        );

        if temporal {
            // GLM's two-frame patchify over a 5 x 7 cell canvas.
            let patchify = pair(&cuda, &old, &new, "opt_vision_patchify_temporal")?;
            let (height, width) = (5 * 2 * PATCH, 7 * 2 * PATCH);
            let tokens = (height / PATCH) * (width / PATCH);
            let canvas = upload(&cuda, &seeded.bytes(height * width * 3), &mut total)?;
            let initial = vec![0u8; tokens * PATCH_STRIDE * 2];
            let out = cuda.alloc(initial.len(), &mut total)?;
            buffers.extend([canvas, out]);
            let launch = |kernel| {
                cuda.launch(
                    kernel,
                    ((tokens * PATCH_STRIDE).div_ceil(256) as u32, 1, 1),
                    (256, 1, 1),
                    &[
                        canvas.0,
                        out.0,
                        height as u64,
                        width as u64,
                        (width / (2 * PATCH)) as u64,
                        tokens as u64,
                    ],
                )
            };
            verdict(
                "opt_vision_patchify_temporal".to_string(),
                compare(&cuda, &patchify, out, &initial, &launch)?,
            );
        }
        let refs: Vec<&Deviceptr> = buffers.iter().collect();
        cuda.free_buffers(&refs);
    }
    if !failures.is_empty() {
        return Err(format!("outputs differ: {}", failures.join(", ")));
    }
    println!("{checked} launches bit-identical between the builds");
    Ok(())
}
