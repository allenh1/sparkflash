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
//! Usage (on a node with the checkpoint):
//!
//! ```text
//! cargo run --release -p sparkflash-kernels --example glm_vision_golden -- \
//!     --checkpoint DIR --cubins DIR --gold DIR [--min-cos 0.999] NAME...
//! ```

#![forbid(unsafe_code)]

use sparkflash_engine::safetensors::SafeTensorsSource;
use sparkflash_kernels::cuda_driver::Cuda;
use sparkflash_kernels::glm_tower::{GlmTower, OUT_HIDDEN};
use std::path::{Path, PathBuf};
use std::time::Instant;

struct Args {
    checkpoint: PathBuf,
    cubins: PathBuf,
    gold: PathBuf,
    min_cos: f64,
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
        names,
    })
}

fn run() -> Result<(), String> {
    let args = parse()?;
    let cuda = Cuda::load()?;
    let index = args.checkpoint.join("model.safetensors.index.json");
    let source = SafeTensorsSource::open(&args.checkpoint, &index)
        .map_err(|error| format!("checkpoint source: {error}"))?;
    let cubin = read(&args.cubins.join("glm_vision_sm121.cubin"))?;
    let span_rows = read(&args.cubins.join("opt_vision_span_rows_4096_sm121.cubin"))?;
    let started = Instant::now();
    let tower = GlmTower::load(&cuda, &cubin, &span_rows, &source)?;
    println!(
        "loaded {:.0} MB of weights in {:.1} s",
        tower.arena_bytes as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );

    let mut worst = f64::INFINITY;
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
        };
        tower.encode_probed(&cuda, &canvas, height, width, 10.0, out, &probes)?;
        cuda.synchronize()?;
        // The tower runs its tokens block-major (a merge cell's four patches adjacent) while the
        // reference's patch_embed and block 0 are a plain raster grid, so a token-major stage is
        // mapped back to the reference's row order before it is compared.
        let grid_w = width / patch;
        let cell = sparkflash_kernels::glm_tower::MERGE;
        let cells_w = grid_w / cell;
        let raster = |row: usize| -> usize {
            let block = row / (cell * cell);
            let inner = row % (cell * cell);
            let cell_row = block / cells_w;
            let cell_col = block % cells_w;
            (cell_row * cell + inner / cell) * grid_w + cell_col * cell + inner % cell
        };
        for (stage, pointer, values, permuted) in [
            ("patches", patch_stage, tokens * 1024, true),
            ("block0", block_stage, tokens * 1024, true),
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
            if permuted {
                let width = 1024;
                let mut reordered = vec![0u16; got.len()];
                for (row, chunk) in got.chunks_exact(width).enumerate() {
                    let at = raster(row) * width;
                    reordered[at..at + width].copy_from_slice(chunk);
                }
                report(stage, &reordered, &want);
            } else {
                report(stage, &got, &want);
            }
        }
        let got = download(&cuda, out, groups * OUT_HIDDEN)?;
        cuda.free_buffers(&[
            &out,
            &patch_stage,
            &block_stage,
            &vit_stage,
            &merger_proj,
            &merger_gelu,
        ]);
        let want = bf16s(&read(&args.gold.join(format!("{name}.rows.bin")))?);
        if want.len() != groups * OUT_HIDDEN {
            return Err(format!(
                "{name}.rows.bin: {} values, the grid says {}",
                want.len(),
                groups * OUT_HIDDEN
            ));
        }
        let cos = report("rows", &got, &want);
        worst = worst.min(cos);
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

fn widen(v: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(v) << 16))
}

/// One line comparing the device's rows with the reference's, answering the cosine similarity.
fn report(stage: &str, got: &[u16], want: &[u16]) -> f64 {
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
    println!(
        "  {stage}: equal {:.4}  max abs {max_abs:.4}  mean abs {:.6}  rel L2 {:.6}  cos {cos:.8}",
        equal as f64 / count,
        sum_abs / count,
        (diff_sq / want_sq).sqrt(),
    );
    cos
}
