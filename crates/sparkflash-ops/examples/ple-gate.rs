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

//! The seeded stage gate of the PLE branch on the device (milestone 5 P2): the base's
//! [PleLayer] on the tiled projection, held against the shared host body
//! (`sparkflash_weights::ple::ple_branch`), which the crate's own test holds bit-equal to the
//! crate's branch (`the_ple_branch_is_the_shared_body_s_arithmetic`).
//!
//! The branch is replicated, so the world does not enter its arithmetic: every rank adds the
//! same branch to the widened residual it keeps.
//!
//! The bar, written before the run:
//! * the table rows widened on the device (E4M3 times the one scale) equal the host's bit for bit;
//! * each row's relative L2 distance to the host body at most 1e-4 for the branch's gain and the
//!   convolution history (and each verify snapshot of it), and 1e-5 for the streams after the add;
//! * a pass split into pieces, each resuming from the history the one before left, is within the
//!   stream bar of the host (its bit-equality with the whole pass is reported).
//!
//! The differences allowed are the device's `__expf` against `exp` and the dot products' and
//! norms' summation order; nothing in the part rounds below f32.
//!
//! The typed branch (doc 09 N3, a BF16 producer's types) runs the same checks against
//! `sparkflash_weights::ple::ple_branch_rounded` on BF16 input rows, the projections held. Its
//! bar, written before its first run: the widened table rows, now rounded, still equal the
//! host's bit for bit, and every other check is within one BF16 ulp (1/256 relative L2), where
//! an accurate f32 function or a sum's order lands an ulp apart and a rounding turns it into a
//! BF16 step. Window m5qs24 measured 4.8e-3 on a 2560-wide stream: each stream's gate is one
//! BF16 scalar (the rounded dot of 2560 rounded products, then the rounded sigmoid), the device
//! sums the dot in a tree where the host sums it in order, so the gate lands one ulp apart (up to
//! 1/256 of a gate near 0.5) and scales the whole stream, and each element's rounding of
//! `gate * value` then moves again. One ulp of a row-wide scalar plus the re-rounding it causes
//! is up to two ulps of relative L2, so the bar is restated as [TYPED_BAR], 2/256 (the PLE gate's two-ulp bar, D141, to be
//! reviewed); the wide branch's 1e-4 and 1e-5 hold the wiring itself.
//!
//! `cargo run --release -p sparkflash-ops --example ple-gate` on a GB10 (the kernels are the
//! build's embedded Token image). The shape is a release's (`--dim`, `--streams`, `--embed`,
//! `--taps`, `--dilation`, `--eps`); a second, narrower shape with another dilation always runs.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_model::TpPlan;
use sparkflash_model::backend::BackendError;
use sparkflash_ops::roles::{
    DeviceCx, Launcher, Norm, PleGeometry, PleKernels, PleLayer, PleRows, SegmentRows,
};
use sparkflash_ops::tiled::{TiledMatrix, TiledProjection, TiledScratch};
use sparkflash_weights::ple::{PleBranch, ple_branch_rounded};

const GATE: &str = "ple-gate";
const BRANCH_BAR: f64 = 1e-4;
const STREAM_BAR: f64 = 1e-5;
/// Two BF16 ulps, relative: the typed branch's bar for every check but the widening, one ulp of
/// a stream's rounded gate and the re-rounding of each element it scales (D141).
const TYPED_BAR: f64 = 2.0 / 256.0;
const ROWS: [usize; 6] = [1, 3, 8, 9, 40, 128];
/// The rows of the verify-like pass after each whole one, keeping a snapshot after each row.
const VERIFY_ROWS: usize = 4;

struct GateCx<'a> {
    cuda: &'a Cuda,
    rows: usize,
    tiled: &'a TiledProjection,
    scratch: &'a TiledScratch,
    regions: &'a [Deviceptr],
    snapshots: &'a [Deviceptr],
    position: usize,
    /// The projections' outputs rounded to BF16 (the typed branch).
    held: bool,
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
        std::iter::once(SegmentRows {
            first: 0,
            rows: self.rows,
            position: self.position,
            regions: self.regions,
            snapshots: self.snapshots,
            rotary: None,
        })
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
        // The stated walk's route for the branch: the row GEMV to its batch, the bulk GEMM past
        // it, held on a typed branch.
        self.tiled.project(
            self,
            self.scratch,
            linear,
            (input, output),
            rows,
            (false, self.held),
        )
    }

    fn sum(&self, _partial: Deviceptr, _rows: usize, _width: usize) -> Result<(), BackendError> {
        Err(BackendError::new(
            GATE,
            "the branch is replicated; it sums nothing",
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
    let release = PleGeometry {
        streams: arg("--streams", 4)?,
        dim: arg("--dim", 2560)?,
        embed: arg("--embed", 2560)?,
        taps: arg("--taps", 4)?,
        dilation: arg("--dilation", 3)?,
    };
    let eps = arg("--eps", 1e-6f32)?;
    let cuda = Cuda::load()?;
    let mut failures = 0;
    for geometry in [
        release,
        PleGeometry {
            streams: 2,
            dim: 512,
            embed: 384,
            taps: 4,
            dilation: 2,
        },
    ] {
        for typed in [false, true] {
            failures +=
                gate(&cuda, geometry, eps, typed).map_err(|error| format!("{GATE}: {error}"))?;
        }
    }
    if failures == 0 {
        println!("{GATE}: PASS");
        Ok(())
    } else {
        Err(format!("{GATE}: FAIL ({failures} checks over the bar)"))
    }
}

/// Runs every row count of `geometry` and returns the checks over the bar.
#[allow(clippy::too_many_lines)]
fn gate(cuda: &Cuda, geometry: PleGeometry, eps: f32, typed: bool) -> Result<usize, String> {
    let round = move |value: f32| {
        if typed {
            half::bf16::from_f32(value).to_f32()
        } else {
            value
        }
    };
    let (branch_bar, stream_bar) = if typed {
        (TYPED_BAR, TYPED_BAR)
    } else {
        (BRANCH_BAR, STREAM_BAR)
    };
    let PleGeometry {
        streams,
        dim,
        embed,
        taps,
        dilation,
    } = geometry;
    let width = geometry.width();
    let history_floats = geometry.history_rows() * width;
    let [contiguous, strided] = Norm::TABLE.load(cuda)?;
    let kernels = PleKernels::new(
        PleKernels::TABLE.load(cuda)?,
        Norm::new(contiguous, Some(strided))?,
    )?;
    let tiled = TiledProjection::open(cuda, false, TiledProjection::default_activation(false))?;
    let mut device = Device { cuda };
    let max_rows = *ROWS.iter().max().expect("rows");
    let (partials, counters) = TiledScratch::gemv_bytes();
    let columns = width.max(embed);
    let (codes, code_scales) = TiledScratch::code_bytes(max_rows * columns.next_multiple_of(128));
    let scratch = TiledScratch {
        partials: device.zeros(partials.div_ceil(4))?,
        counters: device.zeros(counters.div_ceil(4))?,
        codes: device.zeros(codes.div_ceil(4))?,
        code_scales: device.zeros(code_scales.div_ceil(4))?,
        code_capacity: max_rows * columns,
    };
    let rows_d = PleRows {
        embedding: device.zeros(max_rows * embed)?,
        key: device.zeros(max_rows * width)?,
        value: device.zeros(max_rows * dim)?,
        query: device.zeros(max_rows * width)?,
        gated: device.zeros(max_rows * width)?,
        normed: device.zeros(max_rows * width)?,
        out: device.zeros(max_rows * width)?,
    };

    let mut seeded = Seeded(0x0091_e5ee_d000_u64 + (width * 31 + embed) as u64);
    let (key_words, key) = bf16(&seeded.values(width * embed, 0.03));
    let (value_words, value) = bf16(&seeded.values(dim * embed, 0.03));
    let (norm_key_words, norm_key) = bf16(&seeded.values(width, 0.2));
    let (norm_query_words, norm_query) = bf16(&seeded.values(width, 0.2));
    let (norm_conv_words, norm_conv) = bf16(&seeded.values(width, 0.2));
    let (conv_words, conv) = bf16(&seeded.values(width * taps, 0.5));
    let body_key = TiledMatrix::whole(device.upload(&key_words)?, None, width, embed);
    let body_value = TiledMatrix::whole(device.upload(&value_words)?, None, dim, embed);
    let body = PleLayer {
        key: &body_key,
        value: &body_value,
        norm_key: device.upload(&norm_key_words)?,
        norm_query: device.upload(&norm_query_words)?,
        norm_conv: device.upload(&norm_conv_words)?,
        conv: device.upload(&conv_words)?,
        typed,
    };
    let host = PleBranch {
        key_proj: &key,
        value_proj: &value,
        norm_key: &norm_key,
        norm_query: &norm_query,
        norm_conv: &norm_conv,
        conv: &conv,
        streams,
        dim,
        taps,
        dilation,
        eps,
    };
    let scale = 0.013_671_875f32;

    let mut failures = 0;
    let mut check = |what: &str, distance: f64, bar: f64| {
        let verdict = if distance <= bar { "ok" } else { "OVER" };
        if distance > bar {
            failures += 1;
        }
        println!("  {what:<48} {distance:.3e} (bar {bar:.0e}) {verdict}");
    };
    println!(
        "{GATE}: {streams} streams of {dim}, embed {embed}, {taps} taps at dilation {dilation}{}",
        if typed { ", typed" } else { "" }
    );
    // A pass's run: `rows` rows whose codes and streams start at `first` of the buffers.
    let run = |cx: &GateCx<'_>, codes: Deviceptr, stream: Deviceptr| {
        body.run(
            cx,
            &kernels,
            &geometry,
            &rows_d,
            (codes, scale, stream),
            eps,
        )
        .map_err(|error| error.to_string())
    };
    for rows in ROWS {
        let total = rows + VERIFY_ROWS;
        // Table rows as stored: E4M3 codes the host decodes times the one scale.
        let codes: Vec<u8> = seeded
            .values(total * embed, 300.0)
            .into_iter()
            .map(sparkflash_weights::quant::e4m3_encode)
            .collect();
        let embeddings: Vec<f32> =
            sparkflash_weights::nvfp4::dequantize_fp8(&codes, scale, codes.len())
                .map_err(|error| error.to_string())?
                .into_iter()
                .map(round)
                .collect();
        // A typed stream holds BF16 values.
        let input: Vec<f32> = seeded
            .values(total * width, 1.0)
            .into_iter()
            .map(round)
            .collect();

        // The host body: the whole pass, then the verify rows one at a time (each row's history).
        let mut history = Vec::new();
        let gain = ple_branch_rounded(
            &host,
            &input[..rows * width],
            &embeddings[..rows * embed],
            &mut history,
            round,
        );
        let want_streams: Vec<f32> = input[..rows * width]
            .iter()
            .zip(&gain)
            .map(|(&x, &g)| round(x + g))
            .collect();
        let want_history: Vec<f32> = history.concat();
        let mut want_verify = Vec::with_capacity(VERIFY_ROWS * width);
        let mut want_snapshots = Vec::with_capacity(VERIFY_ROWS * history_floats);
        for row in rows..total {
            let gain = ple_branch_rounded(
                &host,
                &input[row * width..(row + 1) * width],
                &embeddings[row * embed..(row + 1) * embed],
                &mut history,
                round,
            );
            want_verify.extend(
                input[row * width..(row + 1) * width]
                    .iter()
                    .zip(&gain)
                    .map(|(&x, &g)| round(x + g)),
            );
            want_snapshots.extend(history.concat());
        }

        // The device: the whole pass from a fresh history.
        let codes_d = device.upload(&codes)?;
        let streams_d = device.upload(&f32_bytes(&input))?;
        let history_d = device.zeros(history_floats)?;
        let regions = [history_d];
        let cx = GateCx {
            cuda,
            rows,
            tiled: &tiled,
            scratch: &scratch,
            regions: &regions,
            snapshots: &[],
            position: 0,
            held: typed,
        };
        run(&cx, codes_d, streams_d)?;
        let widened = device.read(rows_d.embedding, rows * embed)?;
        let unequal = widened
            .iter()
            .zip(&embeddings[..rows * embed])
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        check(
            &format!("rows {rows:>3}: widened table rows (unequal values)"),
            unequal as f64,
            0.0,
        );
        let gained = device.read(rows_d.gated, rows * width)?;
        check(
            &format!("rows {rows:>3}: branch gain"),
            worst(&gained, &gain, width),
            branch_bar,
        );
        let after = device.read(streams_d, rows * width)?;
        check(
            &format!("rows {rows:>3}: streams after the add"),
            worst(&after, &want_streams, width),
            stream_bar,
        );
        let kept = device.read(history_d, history_floats)?;
        check(
            &format!("rows {rows:>3}: convolution history"),
            relative_l2(&kept, &want_history),
            branch_bar,
        );

        // A verify pass after it, keeping the history after each of its rows.
        let slab = device.zeros(VERIFY_ROWS * history_floats)?;
        let slabs = [slab];
        let cx = GateCx {
            rows: VERIFY_ROWS,
            snapshots: &slabs,
            position: rows,
            ..cx
        };
        run(
            &cx,
            Deviceptr(codes_d.0 + (rows * embed) as u64),
            Deviceptr(streams_d.0 + (rows * width * 4) as u64),
        )?;
        let verify = device.read(
            Deviceptr(streams_d.0 + (rows * width * 4) as u64),
            VERIFY_ROWS * width,
        )?;
        check(
            &format!("rows {rows:>3}: verify rows' streams"),
            worst(&verify, &want_verify, width),
            stream_bar,
        );
        let snapshots = device.read(slab, VERIFY_ROWS * history_floats)?;
        check(
            &format!("rows {rows:>3}: verify snapshots"),
            worst(&snapshots, &want_snapshots, history_floats.max(1)),
            branch_bar,
        );

        // The whole pass again in pieces, each resuming from the history the one before left.
        if rows > 1 {
            let streams_d = device.upload(&f32_bytes(&input))?;
            let history_d = device.zeros(history_floats)?;
            let regions = [history_d];
            let piece = rows.div_ceil(2);
            let mut first = 0;
            while first < rows {
                let count = (rows - first).min(piece);
                let cx = GateCx {
                    cuda,
                    rows: count,
                    tiled: &tiled,
                    scratch: &scratch,
                    regions: &regions,
                    snapshots: &[],
                    position: first,
                    held: typed,
                };
                run(
                    &cx,
                    Deviceptr(codes_d.0 + (first * embed) as u64),
                    Deviceptr(streams_d.0 + (first * width * 4) as u64),
                )?;
                first += count;
            }
            let pieces = device.read(streams_d, rows * width)?;
            let equal = pieces
                .iter()
                .zip(&after)
                .all(|(got, whole)| got.to_bits() == whole.to_bits());
            check(
                &format!(
                    "rows {rows:>3}: in pieces of {piece} ({})",
                    if equal {
                        "bit-equal to the whole pass"
                    } else {
                        "not bit-equal to the whole pass"
                    }
                ),
                worst(&pieces, &want_streams, width),
                stream_bar,
            );
        }
    }
    Ok(failures)
}
