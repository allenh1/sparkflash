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

//! Qwen's device tower against the checkpoint's own vision model.
//!
//! The goldens are the producer's: the checkpoint's vision model run under torch on the pixel
//! values its own image processor cuts from the same canvas this harness feeds the device (no
//! resize, so the processor's normalisation and patch order are checked with the tower). Per name,
//! `<name>.json` holds the canvas sides and the cell grid, `<name>.canvas.bin` the canvas bytes
//! (`height * width * 3`, RGB rows) and `<name>.rows.bin` the merger's rows (bf16
//! `[cells, out_hidden]`). `<name>.rows32.bin`, when present, is the same model's rows in f32: the
//! bf16 golden's own distance from it is the noise band a bf16 tower lives in, and `--band R`
//! requires the device's distance to be at most `R` times the producer's (a golden without its
//! f32 rows is then refused, not skipped).
//!
//! Usage (on a node with the checkpoint):
//!
//! ```text
//! cargo run --release -p sparkflash-kernels --example qwen_vision_golden -- \
//!     --checkpoint DIR --cubins DIR --gold DIR [--min-cos 0.996] [--band 1.0] NAME...
//! ```

#![forbid(unsafe_code)]

use sparkflash_engine::safetensors::SafeTensorsSource;
use sparkflash_kernels::cuda_driver::Cuda;
use sparkflash_kernels::qwen_tower::{QwenGeometry, QwenTower};
use std::path::PathBuf;
use std::time::Instant;

#[path = "support/golden.rs"]
mod golden;
use golden::{bf16s, closeness, download, f32s, read, report, samples, widen};

struct Args {
    checkpoint: PathBuf,
    cubins: PathBuf,
    gold: PathBuf,
    min_cos: f64,
    band: Option<f64>,
    names: Vec<String>,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("qwen_vision_golden: {error}");
        std::process::exit(1);
    }
}

fn parse() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let (mut checkpoint, mut cubins, mut gold) = (None, None, None);
    let mut min_cos = 0.0f64;
    let mut band = None;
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
            "--band" => {
                band = Some(
                    value()?
                        .parse()
                        .map_err(|error| format!("--band: {error}"))?,
                )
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
        band,
        names,
    })
}

/// The tower's geometry from the checkpoint's `vision_config`. The rope base and the LayerNorms'
/// epsilon are the producer's modelling code's (`theta = 10000`, `nn.LayerNorm(eps=1e-6)`), not
/// config keys.
fn geometry(checkpoint: &std::path::Path) -> Result<QwenGeometry, String> {
    let text = std::fs::read_to_string(checkpoint.join("config.json"))
        .map_err(|error| format!("config.json: {error}"))?;
    let config: serde_json::Value =
        serde_json::from_str(&text).map_err(|error| format!("config.json: {error}"))?;
    let vision = &config["vision_config"];
    let key = |name: &str| {
        vision[name]
            .as_u64()
            .map(|value| value as usize)
            .ok_or_else(|| format!("config.json: vision_config.{name} is not an integer"))
    };
    let geometry = QwenGeometry {
        depth: key("depth")?,
        hidden: key("hidden_size")?,
        heads: key("num_heads")?,
        intermediate: key("intermediate_size")?,
        patch: key("patch_size")?,
        temporal: key("temporal_patch_size")?,
        merge: key("spatial_merge_size")?,
        positions: key("num_position_embeddings")?,
        eps: 1e-6,
        rope_theta: 10_000.0,
        out_hidden: key("out_hidden_size")?,
    };
    geometry.check()?;
    Ok(geometry)
}

fn run() -> Result<(), String> {
    let args = parse()?;
    let geometry = geometry(&args.checkpoint)?;
    let cuda = Cuda::load()?;
    let index = args.checkpoint.join("model.safetensors.index.json");
    let source = SafeTensorsSource::open(&args.checkpoint, &index)
        .map_err(|error| format!("checkpoint source: {error}"))?;
    let cubin = read(&args.cubins.join("centred_vision_sm121.cubin"))?;
    let started = Instant::now();
    let tower = QwenTower::load(
        &cuda,
        &geometry,
        &cubin,
        &source,
        &samples(&args.checkpoint)?,
    )?;
    println!(
        "loaded {:.0} MB of weights in {:.1} s",
        tower.device_bytes() as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );
    let out_hidden = geometry.out_hidden;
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
        let (cells_h, cells_w) = (field("cells_h")?, field("cells_w")?);
        let canvas = read(&args.gold.join(format!("{name}.canvas.bin")))?;
        let want = bf16s(&read(&args.gold.join(format!("{name}.rows.bin")))?);
        let cells = cells_h * cells_w;
        println!("{name}: {width} x {height} canvas, {cells_h} x {cells_w} cells of {out_hidden}");
        let mut total = 0usize;
        let out = cuda.alloc(cells * out_hidden * 2, &mut total)?;
        let mut times = Vec::new();
        let mut grid = (0, 0);
        for _ in 0..3 {
            cuda.synchronize()?;
            let started = Instant::now();
            grid = tower.encode(&cuda, &canvas, height, width, out)?;
            cuda.synchronize()?;
            times.push(started.elapsed().as_secs_f64() * 1e3);
        }
        let got = download(&cuda, out, cells * out_hidden)?;
        cuda.free_buffers(&[&out]);
        if grid != (cells_h, cells_w) {
            return Err(format!(
                "{name}: the tower made a {} x {} cell grid, the reference {cells_h} x {cells_w}",
                grid.0, grid.1
            ));
        }
        println!(
            "  encode {:.1} ms (then {:.1}, {:.1})",
            times[0], times[1], times[2]
        );
        let (_, cos) = report("rows", &got, &want);
        worst = worst.min(cos);
        let wide_path = args.gold.join(format!("{name}.rows32.bin"));
        if !wide_path.is_file() {
            if args.band.is_some() {
                return Err(format!(
                    "{name}: --band needs {}, which is missing",
                    wide_path.display()
                ));
            }
            continue;
        }
        let wide = f32s(&read(&wide_path)?);
        let device: Vec<f64> = got.iter().map(|&v| widen(v)).collect();
        let producer: Vec<f64> = want.iter().map(|&v| widen(v)).collect();
        let (device_rel, device_cos) = closeness(&device, &wide);
        let (producer_rel, producer_cos) = closeness(&producer, &wide);
        let ratio = device_rel / producer_rel;
        println!(
            "  against f32: device rel L2 {device_rel:.6} cos {device_cos:.8}, reference bf16 rel L2 \
             {producer_rel:.6} cos {producer_cos:.8} (ratio {ratio:.3})"
        );
        if let Some(band) = args.band
            && (ratio.is_nan() || ratio > band)
        {
            failures.push(format!(
                "{name}: the device is {ratio:.3}x the reference bf16's distance from f32, past the stated {band}"
            ));
        }
    }
    if !failures.is_empty() {
        return Err(failures.join("; "));
    }
    if worst < args.min_cos {
        return Err(format!(
            "the tower's rows are cos {worst:.8}, below the stated {:.8}",
            args.min_cos
        ));
    }
    Ok(())
}
