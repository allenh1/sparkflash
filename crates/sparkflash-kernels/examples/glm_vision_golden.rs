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

//! The GLM tower against the checkpoint's own vision stack.
//!
//! The goldens are the producer's: the checkpoint's vision module run under torch on the same
//! canvas this harness feeds the device. Per name, `<name>.json` holds the canvas sides and the
//! grid, `<name>.canvas.bin` the canvas bytes (`height * width * 3`, RGB rows) and
//! `<name>.rows.bin` the tower's rows (BF16 `[groups, 4096]`).
//!
//! The canvas is dumped rather than re-prepared here on purpose: the front end is checked against
//! the processor in `sparkflash-vision`'s own goldens, and this harness is about the tower. Every
//! stage sums in the device's own order, so the comparison reports the share of equal values, the
//! largest and mean absolute difference, the relative L2 error and the cosine similarity; the
//! patches are not exposed by the tower's encode, so the rows are the whole comparison.
//!
//! With `--local`, every block starts from the reference's own input (the directory's
//! `<name>.patches.bin` and `<name>.blockNN.bin`), so each block's line is that block's error
//! alone and the rows are the tail's (post norm, merge, downsample, merger) from the reference's
//! last block. The stack amplifies a rounding-scale difference by orders of magnitude over its
//! late blocks, a one-ULP change at its input included, so the end-to-end rows cannot tell an
//! implementation defect from the stack's own conditioning; the local lines can. `--max-block-rel`
//! and `--max-rows-rel` are the bars the local run is held to (the cosine bar is `--min-cos`).
//!
//! Usage (on a node with the checkpoint):
//!
//! ```text
//! cargo run --release -p sparkflash-kernels --example glm_vision_golden -- \
//!     --checkpoint DIR --cubins DIR --gold DIR [--min-cos 0.999] \
//!     [--local --max-block-rel 0.005 --max-rows-rel 0.05] NAME...
//! ```

#![forbid(unsafe_code)]

use sparkflash_engine::safetensors::SafeTensorsSource;
use sparkflash_kernels::cuda_driver::Cuda;
use sparkflash_kernels::glm_tower::{GlmTower, LAYERS, OUT_HIDDEN};
use std::path::{Path, PathBuf};
use std::time::Instant;

struct Args {
    checkpoint: PathBuf,
    cubins: PathBuf,
    gold: PathBuf,
    min_cos: f64,
    local: bool,
    max_block_rel: f64,
    max_rows_rel: f64,
    names: Vec<String>,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("glm_vision_golden: {error}");
        std::process::exit(1);
    }
}

fn parse() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let (mut checkpoint, mut cubins, mut gold) = (None, None, None);
    let mut min_cos = 0.0f64;
    let (mut local, mut max_block_rel, mut max_rows_rel) = (false, f64::INFINITY, f64::INFINITY);
    let mut names = Vec::new();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--checkpoint" => checkpoint = Some(PathBuf::from(value()?)),
            "--cubins" => cubins = Some(PathBuf::from(value()?)),
            "--gold" => gold = Some(PathBuf::from(value()?)),
            "--min-cos" => {
                min_cos = value()?
                    .parse()
                    .map_err(|error| format!("--min-cos: {error}"))?
            }
            "--local" => local = true,
            "--max-block-rel" => {
                max_block_rel = value()?
                    .parse()
                    .map_err(|error| format!("--max-block-rel: {error}"))?
            }
            "--max-rows-rel" => {
                max_rows_rel = value()?
                    .parse()
                    .map_err(|error| format!("--max-rows-rel: {error}"))?
            }
            _ if arg.starts_with("--") => return Err(format!("unknown flag {arg}")),
            _ => names.push(arg),
        }
    }
    let need = |v: Option<PathBuf>, flag: &str| v.ok_or_else(|| format!("{flag} is required"));
    Ok(Args {
        checkpoint: need(checkpoint, "--checkpoint")?,
        cubins: need(cubins, "--cubins")?,
        gold: need(gold, "--gold")?,
        min_cos,
        local,
        max_block_rel,
        max_rows_rel,
        names,
    })
}

fn run() -> Result<(), String> {
    let args = parse()?;
    let cuda = Cuda::load()?;
    let index = args.checkpoint.join("model.safetensors.index.json");
    let source = SafeTensorsSource::open(&args.checkpoint, &index)
        .map_err(|error| format!("checkpoint source: {error}"))?;
    let cubin = read(&args.cubins.join("temporal_vision_sm121.cubin"))?;
    let span_rows = read(&args.cubins.join("opt_vision_span_rows_4096_sm121.cubin"))?;
    let started = Instant::now();
    let tower = GlmTower::load(&cuda, &cubin, &span_rows, &source)?;
    println!(
        "loaded {:.0} MB of weights in {:.1} s",
        tower.arena_bytes as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );

    if !args.local && (args.max_block_rel.is_finite() || args.max_rows_rel.is_finite()) {
        return Err("--max-block-rel and --max-rows-rel hold a --local run only".into());
    }
    let mut worst = f64::INFINITY;
    let mut failures = Vec::new();
    for name in &args.names {
        let meta_text = std::fs::read_to_string(args.gold.join(format!("{name}.json")))
            .map_err(|error| format!("{name}.json: {error}"))?;
        let meta: serde_json::Value =
            serde_json::from_str(&meta_text).map_err(|error| format!("{name}.json: {error}"))?;
        let field = |key: &str| {
            meta[key]
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| format!("{name}.json: no {key}"))
        };
        let (height, width) = (field("height")?, field("width")?);
        let (groups, cells_w) = (field("groups")?, field("cells_w")?);
        let canvas = read(&args.gold.join(format!("{name}.canvas.bin")))?;
        if canvas.len() != height * width * 3 {
            return Err(format!(
                "{name}: a {width} x {height} canvas is {} bytes, the golden is {}",
                canvas.len(),
                height * width * 3
            ));
        }
        println!(
            "{name}: {width} x {height} canvas, {groups} rows of {OUT_HIDDEN} (reference cells {cells_w})"
        );
        let patch = sparkflash_kernels::glm_tower::PATCH;
        let tokens = (height / patch) * (width / patch);
        let mut total = 0usize;
        let out = cuda.alloc(groups * OUT_HIDDEN * 2, &mut total)?;
        let patch_stage = cuda.alloc(tokens * 1024 * 2, &mut total)?;
        let block_stage = cuda.alloc(tokens * 1024 * 2, &mut total)?;
        let vit_stage = cuda.alloc(groups * OUT_HIDDEN * 2, &mut total)?;
        let merger_proj = cuda.alloc(groups * OUT_HIDDEN * 2, &mut total)?;
        let merger_gelu = cuda.alloc(groups * OUT_HIDDEN * 2, &mut total)?;
        let blocks = cuda.alloc(LAYERS * tokens * 1024 * 2, &mut total)?;
        let stage_bytes = tokens * 1024 * 2;
        let seeds = if args.local {
            let seeds = cuda.alloc((LAYERS + 1) * stage_bytes, &mut total)?;
            for stage in 0..=LAYERS {
                let path = if stage == 0 {
                    args.gold.join(format!("{name}.patches.bin"))
                } else {
                    args.gold.join(format!("{name}.block{:02}.bin", stage - 1))
                };
                let bytes = read(&path)?;
                if bytes.len() != stage_bytes {
                    return Err(format!(
                        "{}: {} bytes, a stage is {stage_bytes}",
                        path.display(),
                        bytes.len()
                    ));
                }
                cuda.copy_htod(&seeds.offset(stage * stage_bytes), &bytes)?;
            }
            println!("  local: every block seeded from the reference's own input");
            Some(seeds)
        } else {
            None
        };
        let mut times = Vec::new();
        for _ in 0..3 {
            cuda.synchronize()?;
            let started = Instant::now();
            tower.encode(&cuda, &canvas, height, width, 10.0, out)?;
            cuda.synchronize()?;
            times.push(started.elapsed().as_secs_f64() * 1e3);
        }
        let probes = sparkflash_kernels::glm_tower::Probes {
            patches: Some(patch_stage),
            block0: Some(block_stage),
            vit: Some(vit_stage),
            merger_proj: Some(merger_proj),
            merger_gelu: Some(merger_gelu),
            blocks: Some(blocks),
            seeds,
        };
        tower.encode_probed(&cuda, &canvas, height, width, 10.0, out, &probes)?;
        cuda.synchronize()?;
        // The reference's processor lays its tokens out block-major (a merge cell's four patches
        // adjacent, block column outside block row), which is the order the tower keeps, so a
        // token-major stage is compared row for row with no reordering.
        for (stage, pointer, values, permuted) in [
            ("patches", patch_stage, tokens * 1024, false),
            ("block0", block_stage, tokens * 1024, false),
            ("vit", vit_stage, groups * OUT_HIDDEN, false),
            ("merger_proj", merger_proj, groups * OUT_HIDDEN, false),
            ("merger_gelu", merger_gelu, groups * OUT_HIDDEN, false),
        ] {
            let path = args.gold.join(format!("{name}.{stage}.bin"));
            if !path.exists() {
                continue;
            }
            let got = download(&cuda, pointer, values)?;
            let want = bf16s(&read(&path)?);
            if want.len() != got.len() {
                println!("  {stage}: {} values, reference {}", got.len(), want.len());
                continue;
            }
            let _ = permuted;
            stats(stage, &got);
            report(stage, &got, &want);
        }
        // The per-block reference, when the directory carries one: a table of 24 lines says
        // which block the divergence starts at, which the five stages above cannot.
        if args.gold.join(format!("{name}.block00.bin")).exists() {
            let all = download(&cuda, blocks, LAYERS * tokens * 1024)?;
            let mut first_over = None;
            for layer in 0..LAYERS {
                let path = args.gold.join(format!("{name}.block{layer:02}.bin"));
                if !path.exists() {
                    continue;
                }
                let want = bf16s(&read(&path)?);
                let got = &all[layer * tokens * 1024..(layer + 1) * tokens * 1024];
                if want.len() != got.len() {
                    println!(
                        "  block{layer:02}: {} values, reference {}",
                        got.len(),
                        want.len()
                    );
                    continue;
                }
                let (rel_l2, cos) = report_at(&format!("block{layer:02}"), got, &want);
                if rel_l2 > 5e-3 && first_over.is_none() {
                    first_over = Some((layer, rel_l2, cos));
                }
                if args.local && rel_l2 > args.max_block_rel {
                    failures.push(format!(
                        "{name} block{layer:02}: local rel L2 {rel_l2:.6} over {}",
                        args.max_block_rel
                    ));
                }
            }
            if let Some((layer, rel_l2, cos)) = first_over {
                println!(
                    "  first block past 5e-3: block{layer:02} rel L2 {rel_l2:.6} cos {cos:.8}"
                );
            }
        }
        let got = download(&cuda, out, groups * OUT_HIDDEN)?;
        if let Some(seeds) = seeds {
            cuda.free_buffers(&[&seeds]);
        }
        cuda.free_buffers(&[
            &out,
            &patch_stage,
            &block_stage,
            &vit_stage,
            &merger_proj,
            &merger_gelu,
            &blocks,
        ]);
        let want = bf16s(&read(&args.gold.join(format!("{name}.rows.bin")))?);
        if want.len() != groups * OUT_HIDDEN {
            return Err(format!(
                "{name}.rows.bin: {} values, the grid says {}",
                want.len(),
                groups * OUT_HIDDEN
            ));
        }
        let (rel_l2, cos) = report_at("rows", &got, &want);
        worst = worst.min(cos);
        if args.local && rel_l2 > args.max_rows_rel {
            failures.push(format!(
                "{name} rows: local rel L2 {rel_l2:.6} over {}",
                args.max_rows_rel
            ));
        }
        println!(
            "  encode ms: {}",
            times
                .iter()
                .map(|t| format!("{t:.1}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    tower.free(&cuda);
    if !failures.is_empty() {
        return Err(format!("over the local bars: {}", failures.join("; ")));
    }
    if worst < args.min_cos {
        return Err(format!(
            "the tower's rows are cos {worst:.8}, below the stated {:.8}",
            args.min_cos
        ));
    }
    Ok(())
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))
}

fn bf16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

fn download(
    cuda: &Cuda,
    src: sparkflash_kernels::cuda_driver::Deviceptr,
    values: usize,
) -> Result<Vec<u16>, String> {
    let mut bytes = vec![0u8; values * 2];
    cuda.copy_dtoh(&mut bytes, &src)?;
    Ok(bf16s(&bytes))
}

/// The device stage's own distribution: a stage that should have been normalized but was not
/// shows it here, before any comparison with the golden.
fn stats(stage: &str, got: &[u16]) {
    let n = got.len() as f64;
    let (mut sum, mut sq, mut lo, mut hi) = (0.0f64, 0.0f64, f64::INFINITY, f64::NEG_INFINITY);
    for &v in got {
        let x = widen(v);
        sum += x;
        sq += x * x;
        lo = lo.min(x);
        hi = hi.max(x);
    }
    let mean = sum / n;
    let var = (sq / n - mean * mean).max(0.0);
    println!(
        "  {stage} device: mean {mean:+.6} std {:.6} min {lo:+.5} max {hi:+.5}",
        var.sqrt()
    );
}

fn widen(v: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(v) << 16))
}

/// One line comparing the device's rows with the reference's, answering the cosine similarity.
fn report(stage: &str, got: &[u16], want: &[u16]) -> f64 {
    report_at(stage, got, want).1
}

/// The same line, returning the relative L2 error beside the cosine: a stage's own distance is
/// what says where a divergence starts, and the two numbers are not interchangeable.
fn report_at(stage: &str, got: &[u16], want: &[u16]) -> (f64, f64) {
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
