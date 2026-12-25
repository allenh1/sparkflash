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

//! The seeded stage gate of the low-rank hyper-connection (milestone 5 H1, H2): the base's
//! [LowRankMixer] on the tiled projection, held against the host oracle the hyper arm runs
//! (`sparkflash_weights::lowrank_hyper`), and beside the arm's own fused decode kernels
//! (`token_hyper_down`, `token_hyper_up`) where they take the rows.
//!
//! The mixer is replicated, so the world does not enter its arithmetic: a rank mixes the rows
//! every rank mixes, and the branch it injects is the group's sum on the BF16 wire (the
//! `wire_bf16` leave, checked here on BF16 branch rows).
//!
//! The bar, written before the run: each row's relative L2 distance to the host oracle at most
//! 1e-4 for the mix and the injection weights, and 1e-5 for the streams after the leave. The
//! differences allowed are the device's `__expf` against `exp` and the dot products' summation
//! order; nothing in the part rounds below f32.
//!
//! The typed mixer (doc 09 N3: the producer's BF16 stream) is held against `mix_rounded` and
//! `inject_rounded` under BF16 rounding, on BF16 streams, at 2^-8 a row for every check (bar
//! written before the run): one BF16 ulp on every value of the row, the most a value rounded
//! from inputs the summation order moved by a few f32 ulps can move. A wiring fault (a missed
//! stream, a wrong scale or weight) moves a row by far more.
//!
//! `cargo run --release -p sparkflash-ops --example lowrank-hyper-gate` on a GB10 (the kernels are
//! the build's embedded Token image). The shapes are a release's (`--hidden`, `--streams`,
//! `--lowrank`, `--eps`); the default is Qwen3.8-Flash-Next's (2560, 4, 320, 1e-6).

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_kernels::images::Image;
use sparkflash_model::TpPlan;
use sparkflash_model::architecture::HyperConnection;
use sparkflash_model::backend::BackendError;
use sparkflash_ops::plan::Precision;
use sparkflash_ops::roles::{
    DeviceCx, KernelTable, Launcher, LowRankMixer, LowRankRows, LowRankWeights, SegmentRows,
};
use sparkflash_ops::tiled::{TiledMatrix, TiledProjection, TiledScratch};
use sparkflash_weights::lowrank_hyper;

const GATE: &str = "lowrank-hyper-gate";
const MIX_BAR: f64 = 1e-4;
const STREAM_BAR: f64 = 1e-5;
const TYPED_BAR: f64 = 1.0 / 256.0;
const ROWS: [usize; 6] = [1, 3, 8, 9, 40, 128];

struct GateCx<'a> {
    cuda: &'a Cuda,
    rows: usize,
    tiled: &'a TiledProjection,
    scratch: &'a TiledScratch,
}

impl Launcher for GateCx<'_> {
    fn launch(
        &self,
        kernel: impl Into<Kernel>,
        (grid, block): ((u32, u32, u32), (u32, u32, u32)),
        args: &[u64],
    ) -> Result<(), BackendError> {
        self.cuda
            .launch(kernel.into(), grid, block, args)
            .map_err(|error| BackendError::new(GATE, error))
    }
}

impl DeviceCx for GateCx<'_> {
    type Linear = TiledMatrix;

    fn rows(&self) -> usize {
        self.rows
    }

    fn segments(&self) -> impl Iterator<Item = SegmentRows<'_>> + '_ {
        std::iter::empty()
    }

    fn share(&self) -> Option<TpPlan> {
        None
    }

    fn project(
        &self,
        linear: &TiledMatrix,
        input: Deviceptr,
        output: Deviceptr,
        rows: usize,
    ) -> Result<(), BackendError> {
        self.tiled.project(
            self,
            self.scratch,
            linear,
            (input, output),
            rows,
            (false, false),
        )
    }

    fn sum(&self, _partial: Deviceptr, _rows: usize, _width: usize) -> Result<(), BackendError> {
        Err(BackendError::new(
            GATE,
            "the mixer is replicated; it sums nothing",
        ))
    }

    fn upload(&self, to: Deviceptr, bytes: &[u8]) -> Result<(), BackendError> {
        self.cuda
            .copy_htod(&to, bytes)
            .map_err(|error| BackendError::new(GATE, error))
    }
}

/// A seeded uniform stream in `[-scale, scale)`.
struct Seeded(u64);

impl Seeded {
    fn next(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
        (unit * 2.0 - 1.0) * scale
    }

    fn values(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.next(scale)).collect()
    }
}

/// A BF16 copy's words and its exact f32 widening.
fn bf16(values: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let words: Vec<half::bf16> = values.iter().map(|&v| half::bf16::from_f32(v)).collect();
    (
        words
            .iter()
            .flat_map(|word| word.to_bits().to_le_bytes())
            .collect(),
        words.iter().map(|word| word.to_f32()).collect(),
    )
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn relative_l2(got: &[f32], want: &[f32]) -> f64 {
    let (mut error, mut norm) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        error += f64::from(g - w).powi(2);
        norm += f64::from(w).powi(2);
    }
    (error / norm.max(f64::MIN_POSITIVE)).sqrt()
}

/// The worst row's distance of `got` from `want`, `width` floats a row.
fn worst(got: &[f32], want: &[f32], width: usize) -> f64 {
    got.chunks(width)
        .zip(want.chunks(width))
        .map(|(g, w)| relative_l2(g, w))
        .fold(0.0, f64::max)
}

/// The gate's buffers; the process frees them when it exits.
struct Device<'a> {
    cuda: &'a Cuda,
}

impl Device<'_> {
    fn upload(&mut self, bytes: &[u8]) -> Result<Deviceptr, String> {
        let mut total = 0;
        let pointer = self.cuda.alloc(bytes.len().max(16), &mut total)?;
        self.cuda.copy_htod(&pointer, bytes)?;
        Ok(pointer)
    }

    fn zeros(&mut self, floats: usize) -> Result<Deviceptr, String> {
        self.upload(&vec![0u8; floats.max(4) * 4])
    }

    fn read(&self, pointer: Deviceptr, floats: usize) -> Result<Vec<f32>, String> {
        self.cuda.synchronize()?;
        let mut bytes = vec![0u8; floats * 4];
        self.cuda.copy_dtoh(&mut bytes, &pointer)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }
}

#[derive(Clone, Copy)]
struct Shape {
    hidden: usize,
    streams: usize,
    lowrank: usize,
    eps: f32,
}

fn arg<T: std::str::FromStr>(name: &str, default: T) -> Result<T, String> {
    let args: Vec<String> = std::env::args().collect();
    match args.iter().position(|arg| arg == name) {
        Some(at) => args
            .get(at + 1)
            .ok_or_else(|| format!("{name} takes a value"))?
            .parse()
            .map_err(|_| format!("{name}: not a value")),
        None => Ok(default),
    }
}

fn main() -> Result<(), String> {
    let widened = Shape {
        hidden: arg("--hidden", 2560)?,
        streams: arg("--streams", 4)?,
        lowrank: arg("--lowrank", 320)?,
        eps: arg("--eps", 1e-6)?,
    };
    let cuda = Cuda::load()?;
    let mut failures = 0;
    for shape in [
        widened,
        // H2: one stream with no bottleneck, Qwen3.6's plain residual.
        Shape {
            streams: 1,
            lowrank: 0,
            ..widened
        },
    ] {
        for typed in [false, true] {
            failures += gate(&cuda, shape, typed).map_err(|error| format!("{GATE}: {error}"))?;
        }
    }
    if failures == 0 {
        println!("{GATE}: PASS");
        Ok(())
    } else {
        Err(format!("{GATE}: FAIL ({failures} checks over the bar)"))
    }
}

/// Runs every row count of `shape` and returns the checks over the bar.
#[allow(clippy::too_many_lines)]
fn gate(cuda: &Cuda, shape: Shape, typed: bool) -> Result<usize, String> {
    let Shape {
        hidden,
        streams,
        lowrank,
        eps,
    } = shape;
    let width = streams * hidden;
    let plain = lowrank == 0;
    let hyper = (!plain).then_some(HyperConnection {
        streams,
        lowrank: Some(lowrank),
        manifold: false,
        sinkhorn_iters: 0,
        epsilon: 0.0,
        ihc: false,
        magnitude: None,
    });
    let geometry = LowRankMixer::geometry(hyper.as_ref(), hidden, eps)?;
    let mixer = LowRankMixer::open(cuda, geometry, typed)?;
    let round = move |value: f32| {
        if typed {
            half::bf16::from_f32(value).to_f32()
        } else {
            value
        }
    };
    let (mix_bar, stream_bar) = if typed {
        (TYPED_BAR, TYPED_BAR)
    } else {
        (MIX_BAR, STREAM_BAR)
    };
    let tiled = TiledProjection::open(cuda, false, TiledProjection::default_activation(false))?;
    let [fused_down, fused_up] = KernelTable {
        image: Image::Token,
        symbols: [
            ("token_hyper_down", Precision::Bf16),
            ("token_hyper_up", Precision::Bf16),
        ],
    }
    .load(cuda)?;
    let mut device = Device { cuda };
    let max_rows = *ROWS.iter().max().expect("rows");
    let (partials, counters) = TiledScratch::gemv_bytes();
    let (codes, code_scales) = TiledScratch::code_bytes(max_rows * width.next_multiple_of(128));
    let scratch = TiledScratch {
        partials: device.zeros(partials.div_ceil(4))?,
        counters: device.zeros(counters.div_ceil(4))?,
        codes: device.zeros(codes.div_ceil(4))?,
        code_scales: device.zeros(code_scales.div_ceil(4))?,
        code_capacity: max_rows * width,
    };

    let mut seeded = Seeded(0x005e_ed0f_4ab1_u64 + width as u64);
    let (norm_words, norm) = bf16(&seeded.values(width, 0.1));
    let (down_words, down) = bf16(&seeded.values(lowrank * width, 0.02));
    let (up_words, up) = bf16(&seeded.values(width * lowrank, 0.05));
    let (inject_words, inject) = bf16(&seeded.values(streams * width, 0.02));
    let norm_d = device.upload(&norm_words)?;
    let matrix = |device: &mut Device, words: &[u8], rows, columns| {
        Ok::<_, String>(TiledMatrix::whole(
            device.upload(words)?,
            None,
            rows,
            columns,
        ))
    };
    let (down_d, up_d, inject_d) = if plain {
        (None, None, None)
    } else {
        (
            Some(matrix(&mut device, &down_words, lowrank, width)?),
            Some(matrix(&mut device, &up_words, width, lowrank)?),
            Some(matrix(&mut device, &inject_words, streams, width)?),
        )
    };
    let host_weights = lowrank_hyper::LowRankWeights {
        norm: &norm,
        mix: (!plain).then_some((&down[..], &up[..])),
        inject: (!plain).then_some(&inject[..]),
    };

    let mut failures = 0;
    let mut check = |what: &str, distance: f64, bar: f64| {
        let verdict = if distance <= bar { "ok" } else { "OVER" };
        if distance > bar {
            failures += 1;
        }
        println!("  {what:<44} {distance:.3e} (bar {bar:.0e}) {verdict}");
    };
    println!(
        "{GATE}: hidden {hidden}, {streams} streams, low rank {lowrank}{}{}",
        if plain { " (plain residual)" } else { "" },
        if typed { ", typed (BF16 stream)" } else { "" }
    );
    for rows in ROWS {
        // A typed mix reads a BF16 stream.
        let input: Vec<f32> = seeded
            .values(rows * width, 1.0)
            .into_iter()
            .map(round)
            .collect();
        let branch = seeded.values(rows * hidden, 0.5);
        let (branch_words, branch_bf16) = bf16(&branch);
        // The host oracle, row by row.
        let mut want_mixed = Vec::with_capacity(rows * hidden);
        let mut want_injection = Vec::with_capacity(rows * streams);
        let mut want_streams = Vec::with_capacity(rows * width);
        let mut want_streams_bf16 = Vec::with_capacity(rows * width);
        for row in 0..rows {
            let stream = &input[row * width..(row + 1) * width];
            let (mixed, injection) = lowrank_hyper::mix_rounded(
                &host_weights,
                stream,
                (streams, hidden),
                eps,
                true,
                round,
            );
            let branch_row = &branch[row * hidden..(row + 1) * hidden];
            let branch_row_bf16 = &branch_bf16[row * hidden..(row + 1) * hidden];
            want_streams.extend(lowrank_hyper::inject_rounded(
                stream, branch_row, &injection, hidden, round,
            ));
            want_streams_bf16.extend(lowrank_hyper::inject_rounded(
                stream,
                branch_row_bf16,
                &injection,
                hidden,
                round,
            ));
            want_mixed.extend(mixed);
            want_injection.extend(injection);
        }

        let streams_d = device.upload(&f32_bytes(&input))?;
        let out = device.zeros(rows * hidden)?;
        let lanes = LowRankRows {
            normed: device.zeros(rows * width)?,
            raw: device.zeros(rows * width)?,
            low: device.zeros(rows * lowrank)?,
            injection: device.zeros(rows * streams)?,
        };
        let cx = GateCx {
            cuda,
            rows,
            tiled: &tiled,
            scratch: &scratch,
        };
        let weights = LowRankWeights {
            norm: norm_d,
            mix: down_d.as_ref().zip(up_d.as_ref()),
            inject: inject_d.as_ref(),
            up_interleaved: None,
            bf16_normed: false,
        };
        mixer
            .enter(&cx, &weights, lanes, (streams_d, out))
            .map_err(|error| error.to_string())?;
        let mixed = device.read(out, rows * hidden)?;
        check(
            &format!("rows {rows:>3}: mix"),
            worst(&mixed, &want_mixed, hidden),
            mix_bar,
        );
        let injection = if plain {
            None
        } else {
            let got = device.read(lanes.injection, rows * streams)?;
            check(
                &format!("rows {rows:>3}: injection"),
                worst(&got, &want_injection, streams),
                mix_bar,
            );
            Some(lanes.injection)
        };

        // The arm's fused decode kernels on the same rows, a group of eight at a time (f32 only).
        if !plain && !typed {
            let fused = device.zeros(rows * hidden)?;
            let low = device.zeros(rows * lowrank)?;
            let injection_fused = device.zeros(rows * streams)?;
            let mut first = 0;
            while first < rows {
                let count = (rows - first).min(8);
                let normed = lanes.normed.offset(first * width * 4);
                let low_at = low.offset(first * lowrank * 4);
                cx.launch(
                    fused_down,
                    (((lowrank + streams).div_ceil(8) as u32, 1, 1), (256, 1, 1)),
                    &[
                        normed.0,
                        down_d.as_ref().expect("bottleneck").weight.0,
                        inject_d.as_ref().expect("injection").weight.0,
                        low_at.0,
                        injection_fused.offset(first * streams * 4).0,
                        streams as u64,
                        width as u64,
                        lowrank as u64,
                        count as u64,
                    ],
                )
                .map_err(|error| error.to_string())?;
                cx.launch(
                    fused_up,
                    ((hidden.div_ceil(8) as u32, 1, 1), (256, 1, 1)),
                    &[
                        normed.0,
                        up_d.as_ref().expect("bottleneck").weight.0,
                        low_at.0,
                        fused.offset(first * hidden * 4).0,
                        streams as u64,
                        hidden as u64,
                        lowrank as u64,
                        count as u64,
                    ],
                )
                .map_err(|error| error.to_string())?;
                first += count;
            }
            let fused = device.read(fused, rows * hidden)?;
            println!(
                "  rows {rows:>3}: the arm's fused kernels: {:.3e} from the oracle, {:.3e} from the mixer",
                worst(&fused, &want_mixed, hidden),
                worst(&fused, &mixed, hidden)
            );
        }

        // The leave, on f32 branch rows and on the BF16 wire's words.
        let branch_d = device.upload(&f32_bytes(&branch))?;
        mixer
            .leave(&cx, (streams_d, branch_d, injection), false)
            .map_err(|error| error.to_string())?;
        let after = device.read(streams_d, rows * width)?;
        check(
            &format!("rows {rows:>3}: streams after the leave"),
            worst(&after, &want_streams, width),
            stream_bar,
        );
        let streams_d = device.upload(&f32_bytes(&input))?;
        let wire_d = device.upload(&branch_words)?;
        mixer
            .leave(&cx, (streams_d, wire_d, injection), true)
            .map_err(|error| error.to_string())?;
        let after = device.read(streams_d, rows * width)?;
        check(
            &format!("rows {rows:>3}: streams after the BF16-wire leave"),
            worst(&after, &want_streams_bf16, width),
            stream_bar,
        );
        // The head's fold: the mix with no injection.
        if !plain {
            let folded = device.zeros(rows * hidden)?;
            let weights = LowRankWeights {
                inject: None,
                ..weights
            };
            let streams_d = device.upload(&f32_bytes(&input))?;
            mixer
                .enter(&cx, &weights, lanes, (streams_d, folded))
                .map_err(|error| error.to_string())?;
            let folded = device.read(folded, rows * hidden)?;
            check(
                &format!("rows {rows:>3}: head fold"),
                worst(&folded, &want_mixed, hidden),
                mix_bar,
            );
        }
    }
    Ok(failures)
}
