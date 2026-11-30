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

//! The seeded stage gate of the typed softmax route's experts on the device (doc 09 N3, Qwen's
//! W4A4 NVFP4 release in its producer's BF16 types): [TokenExperts]' held form under the static
//! activation rule ([StaticInputs]) and `token_combine_held` with the gated shared expert, held
//! stage by stage against a host walk of the same stored values in the producer's order
//! (sparkflash-model-deepseek-v41 forward/moe.rs `stated_expert_body` and `stated_ffn_forward`).
//!
//! Each case routes a few rows to experts chosen with repeats across the rows (so a run groups
//! slots), at a small shape and a rank's share of a wide one. Both device walks run each case:
//! the token passes (a decode step's and a short chunk's) and [HeldGroupedExperts], the grouped
//! MMA a prompt chunk takes, whose sums run in the tile's order; one bar holds both. The static rule's input scales are
//! calibrated from the case's own values, as the release's are from its calibration set, so the
//! rule's blocks span its E4M3 range instead of saturating.
//!
//! The bar, written before the first run. Each stage takes the device's previous stage as its
//! input, so a stage is held to its own arithmetic:
//! - every value the passes and the combine write is a BF16 value;
//! - the activations after the down input's rule: at least [EQUAL_SHARE] equal the host's bit
//!   for bit, and a differing value is within two of its block's steps (a gate or up one BF16 ulp
//!   apart, from a sum's order, moves a value to the next E2M1 code or its block's E4M3 scale one
//!   code; it never moves it further);
//! - the down rows (unweighted) and the combined rows: at least [EQUAL_SHARE] bit-equal, and the
//!   worst row within [ROW_BAR] (one BF16 ulp) relative L2 of the host's;
//! - end to end, the combined rows against the host's whole walk from the same inputs at a
//!   cosine of at least [END_COSINE].
//!
//! `cargo run --release -p sparkflash-ops --example token-experts-typed-gate` on a GB10.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_kernels::images::Image;
use sparkflash_model::backend::BackendError;
use sparkflash_ops::calls;
use sparkflash_ops::plan::Precision;
use sparkflash_ops::roles::{
    Bound, ExpertRows, ExpertShape, HeldGroupedExperts, HeldGroupedRows, KernelTable, Launcher,
    StaticInputs, TokenExperts,
};
use sparkflash_weights::quant::{self, f4e2m1_to_f32, f8e4m3_to_f32};

const GATE: &str = "token-experts-typed-gate";
/// The share of values that must equal the host's bit for bit.
const EQUAL_SHARE: f64 = 0.95;
/// One BF16 ulp, relative.
const ROW_BAR: f64 = 1.0 / 256.0;
/// The end-to-end cosine.
const END_COSINE: f64 = 0.999;

struct GateCx<'a> {
    cuda: &'a Cuda,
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

/// A seeded stream.
struct Seeded(u64);

impl Seeded {
    fn word(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn uniform(&mut self, scale: f32) -> f32 {
        let unit = (self.word() >> 7) as f32 / (1u64 << 24) as f32;
        (unit * 2.0 - 1.0) * scale
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.word() % bound as u64) as usize
    }
}

fn bf16(value: f32) -> f32 {
    half::bf16::from_f32(value).to_f32()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

struct Device<'a> {
    cuda: &'a Cuda,
}

impl Device<'_> {
    fn upload(&self, bytes: &[u8]) -> Result<Deviceptr, String> {
        let mut total = 0;
        let pointer = self.cuda.alloc(bytes.len().max(16), &mut total)?;
        self.cuda.copy_htod(&pointer, bytes)?;
        Ok(pointer)
    }

    fn zeros(&self, words: usize) -> Result<Deviceptr, String> {
        self.upload(&vec![0u8; words.max(4) * 4])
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

    fn read_bf16(&self, pointer: Deviceptr, count: usize) -> Result<Vec<f32>, String> {
        self.cuda.synchronize()?;
        let mut bytes = vec![0u8; count * 2];
        self.cuda.copy_dtoh(&mut bytes, &pointer)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| f32::from_bits(u32::from(u16::from_le_bytes(*word)) << 16))
            .collect())
    }
}

#[derive(Clone, Copy)]
struct Case {
    experts: usize,
    top_k: usize,
    hidden: usize,
    intermediate: usize,
    rows: usize,
}

/// One expert matrix's stored NVFP4 bytes and its decoded values (`[rows][columns]`), the
/// global folded into each block scale as the token passes fold it.
struct Stored {
    codes: Vec<u8>,
    scales: Vec<u8>,
    values: Vec<f32>,
}

fn stored(seeded: &mut Seeded, (rows, columns): (usize, usize), global: f32) -> Stored {
    let count = rows * columns;
    let groups = columns / 16;
    let codes: Vec<u8> = (0..count / 2)
        .map(|_| (seeded.word() & 0xFF) as u8)
        .collect();
    let scales: Vec<u8> = (0..rows * groups)
        .map(|_| 0x20 + seeded.below(0x20) as u8)
        .collect();
    let values = (0..count)
        .map(|at| {
            let (row, column) = (at / columns, at % columns);
            let byte = codes[at / 2];
            let nibble = if at % 2 == 1 { byte >> 4 } else { byte & 0x0F };
            f4e2m1_to_f32(nibble) * (f8e4m3_to_f32(scales[row * groups + column / 16]) * global)
        })
        .collect();
    Stored {
        codes,
        scales,
        values,
    }
}

/// `rows` of `columns` decoded values against `x` (`columns` wide): the f32 dots, rounded to BF16
/// as the producer's projection returns them.
fn project(values: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
    let columns = x.len();
    (0..rows)
        .map(|row| {
            let dot: f64 = values[row * columns..][..columns]
                .iter()
                .zip(x)
                .map(|(w, x)| f64::from(*w) * f64::from(*x))
                .sum();
            bf16(dot as f32)
        })
        .collect()
}

/// The static rule over a row in the producer's types: the rule, then BF16.
fn static_rule(row: &[f32], scale: f32) -> Result<Vec<f32>, String> {
    let mut out = row.to_vec();
    quant::nvfp4_static_row(&mut out, scale).map_err(|error| error.to_string())?;
    Ok(out.into_iter().map(bf16).collect())
}

/// The static rule's step of each 16-value block of `row` under `scale`.
fn steps(row: &[f32], scale: f32) -> Vec<f32> {
    row.chunks(16)
        .map(|block| {
            let wanted = quant::row_amax(block) / (6.0 * scale);
            f8e4m3_to_f32(quant::e4m3_encode(wanted.min(448.0))) * scale
        })
        .collect()
}

fn distance(got: &[f32], want: &[f32]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        num += (f64::from(*g) - f64::from(*w)).powi(2);
        den += f64::from(*w).powi(2);
    }
    (num / den.max(1e-300)).sqrt()
}

fn cosine(got: &[f32], want: &[f32]) -> f64 {
    let (mut dot, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        dot += f64::from(*g) * f64::from(*w);
        a += f64::from(*g).powi(2);
        b += f64::from(*w).powi(2);
    }
    dot / (a.sqrt() * b.sqrt()).max(1e-300)
}

/// Counts a stage's failures: a value that is not BF16, a bit-equal share under the bar, and a
/// row (`width` values) past the row bar when `row_bar` is given.
fn held_stage(what: &str, got: &[f32], want: &[f32], width: usize, row_bar: bool) -> usize {
    let mut failures = 0;
    let unheld = got
        .iter()
        .filter(|value| bf16(**value).to_bits() != value.to_bits())
        .count();
    if unheld != 0 {
        println!(
            "{GATE}: {what}: {unheld} of {} values are not BF16",
            got.len()
        );
        failures += 1;
    }
    let equal = got
        .iter()
        .zip(want)
        .filter(|(g, w)| g.to_bits() == w.to_bits())
        .count();
    let share = equal as f64 / got.len().max(1) as f64;
    let worst = got
        .chunks(width)
        .zip(want.chunks(width))
        .map(|(g, w)| distance(g, w))
        .fold(0.0f64, f64::max);
    let row_ok = !row_bar || worst <= ROW_BAR;
    println!(
        "{GATE}: {what}: {:.4} bit-equal (bar {EQUAL_SHARE}), worst row {worst:.3e}{}",
        share,
        if row_bar {
            format!(" (bar {ROW_BAR:.3e})")
        } else {
            String::new()
        }
    );
    if share < EQUAL_SHARE || !row_ok {
        failures += 1;
    }
    failures
}

fn main() -> Result<(), String> {
    let cuda = Cuda::load()?;
    let mut failures = 0;
    for case in [
        Case {
            experts: 8,
            top_k: 4,
            hidden: 256,
            intermediate: 128,
            rows: 5,
        },
        Case {
            experts: 64,
            top_k: 8,
            hidden: 2048,
            intermediate: 256,
            rows: 9,
        },
        // A rank's quarter of a 640-wide expert at four ranks (the grouped MMA's tail form), and
        // enough rows that an expert's slots fill more than one item.
        Case {
            experts: 512,
            top_k: 10,
            hidden: 2560,
            intermediate: 160,
            rows: 72,
        },
    ] {
        failures += gate(&cuda, case).map_err(|error| format!("{GATE}: {error}"))?;
    }
    if failures == 0 {
        println!("{GATE}: PASS");
        Ok(())
    } else {
        Err(format!("{GATE}: FAIL ({failures} checks past the bar)"))
    }
}

#[allow(clippy::too_many_lines)]
fn gate(cuda: &Cuda, case: Case) -> Result<usize, String> {
    let Case {
        experts,
        top_k,
        hidden,
        intermediate,
        rows,
    } = case;
    println!("{GATE}: {experts} experts, top {top_k}, {hidden} x {intermediate}, {rows} rows");
    let cx = GateCx { cuda };
    let device = Device { cuda };
    let mut seeded = Seeded(0x7e57_0003 + (experts * 31 + hidden) as u64);
    // Each expert's gate, up and down, and its three folded globals.
    let mut weights = Vec::with_capacity(experts);
    let mut globals = Vec::with_capacity(experts * 3);
    for _ in 0..experts {
        let mut matrices = Vec::with_capacity(3);
        for shape in [
            (intermediate, hidden),
            (intermediate, hidden),
            (hidden, intermediate),
        ] {
            let global = 0.05 + seeded.uniform(0.02);
            globals.push(global);
            matrices.push(stored(&mut seeded, shape, global));
        }
        weights.push(matrices);
    }
    let mut table = Vec::with_capacity(experts * 6);
    for matrices in &weights {
        for matrix in matrices {
            table.push(device.upload(&matrix.codes)?.0);
            table.push(device.upload(&matrix.scales)?.0);
        }
    }
    let table_d = device.upload(
        &table
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let globals_d = device.upload(&f32_bytes(&globals))?;
    // The rows (BF16 values, as the typed stream holds them), each row's distinct experts with
    // repeats across rows, and its renormalised weights over the first slots of a row of
    // `experts` (the softmax route's layout).
    let x: Vec<f32> = (0..rows * hidden)
        .map(|_| bf16(seeded.uniform(1.0)))
        .collect();
    let mut indices = Vec::with_capacity(rows * top_k);
    let mut weight_rows = vec![0.0f32; rows * experts];
    for row in 0..rows {
        let mut picked: Vec<i32> = Vec::with_capacity(top_k);
        while picked.len() < top_k {
            let expert = seeded.below(experts.min(top_k + 3)) as i32;
            if !picked.contains(&expert) {
                picked.push(expert);
            }
        }
        let raw: Vec<f32> = (0..top_k).map(|_| 0.2 + seeded.uniform(0.15)).collect();
        let total: f32 = raw.iter().sum();
        for (slot, value) in raw.iter().enumerate() {
            weight_rows[row * experts + slot] = value / total;
        }
        indices.extend(picked);
    }
    let shared: Vec<f32> = (0..rows * hidden)
        .map(|_| bf16(seeded.uniform(0.5)))
        .collect();
    let logits: Vec<f32> = (0..rows).map(|_| seeded.uniform(3.0)).collect();
    // The rule's scales, calibrated: the gate/up input's largest block over 6 x 448, a third
    // past it; the down input's from the host's activations below.
    let gate_up_scale = quant::row_amax(&x) / (6.0 * 448.0) * 1.33;
    let xq: Vec<f32> = x
        .chunks(hidden)
        .map(|row| static_rule(row, gate_up_scale))
        .collect::<Result<Vec<_>, _>>()?
        .concat();
    // The host's gate/up and activation per slot, before the down rule.
    let silu = sparkflash_weights::linalg::silu;
    let mut act = vec![0.0f32; rows * top_k * intermediate];
    for row in 0..rows {
        let input = &xq[row * hidden..][..hidden];
        for slot in 0..top_k {
            let expert = indices[row * top_k + slot] as usize;
            let g = project(&weights[expert][0].values, input, intermediate);
            let u = project(&weights[expert][1].values, input, intermediate);
            for (column, out) in act[(row * top_k + slot) * intermediate..][..intermediate]
                .iter_mut()
                .enumerate()
            {
                *out = bf16(bf16(silu(g[column])) * u[column]);
            }
        }
    }
    let down_scale = quant::row_amax(&act) / (6.0 * 448.0) * 1.33;

    // The device: the plan, the held passes under the rule, the held combine.
    let stage = sparkflash_ops::moe::token::stage_bytes(hidden, intermediate)?;
    let staged = |symbol: &'static str| {
        Bound::shared(
            cuda,
            Image::TokenExperts,
            Image::TokenExperts.bytes(),
            symbol,
            Precision::NvFp4,
            stage,
        )
    };
    let [plan] = KernelTable {
        image: Image::MoePlan,
        symbols: [("moe_plan", Precision::Bf16)],
    }
    .load(cuda)?;
    let passes = TokenExperts::new(
        plan,
        staged("token_expert_gate_up_held")?,
        None,
        staged("token_expert_down_held")?,
    )?;
    let [combine] = KernelTable {
        image: Image::Token,
        symbols: [("token_combine_held", Precision::Bf16)],
    }
    .load(cuda)?;
    let [rule_kernel] = StaticInputs::TABLE.load(cuda)?;
    let grouped = HeldGroupedExperts::open(cuda)?;
    let slots = rows * top_k;
    let x_d = device.upload(&f32_bytes(&x))?;
    let indices_d = device.upload(&i32_bytes(&indices))?;
    let weights_d = device.upload(&f32_bytes(&weight_rows))?;
    let shared_d = device.upload(&f32_bytes(&shared))?;
    let logits_d = device.upload(&f32_bytes(&logits))?;
    let ones_d = device.upload(&f32_bytes(&vec![1.0f32; top_k]))?;
    let shape = ExpertShape {
        experts,
        top_k,
        hidden,
        intermediate,
        weight_stride: experts,
    };
    let mut failures = 0;
    // Both walks under the one bar: the token passes (a decode step's and a short chunk's) and
    // the grouped MMA (a prompt chunk's), each from the same rows to the held combine.
    for walk in [Walk::Token, Walk::Grouped] {
        let activated_d = device.zeros(slots * intermediate)?;
        let partials_d = device.zeros(slots * hidden)?;
        let out_d = device.zeros(rows * hidden)?;
        let rule = StaticInputs {
            kernel: rule_kernel,
            gate_up: device.upload(&f32_bytes(&[gate_up_scale]))?,
            down: device.upload(&f32_bytes(&[down_scale]))?,
            staged: device.zeros(rows * hidden)?,
        };
        match walk {
            Walk::Token => passes.run(
                &cx,
                (table_d, globals_d),
                &ExpertRows {
                    indices: indices_d,
                    weights: weights_d,
                    input: x_d,
                    sorted: device.zeros(slots)?,
                    runs: device.zeros(2 * slots)?,
                    activated: activated_d,
                    partials: partials_d,
                },
                shape,
                rows,
                (None, Some(&rule)),
            ),
            Walk::Grouped => grouped.run(
                &cx,
                (table_d, globals_d),
                &HeldGroupedRows {
                    indices: indices_d,
                    input: x_d,
                    staged: rule.staged,
                    sorted: device.zeros(slots)?,
                    items: device.zeros(4 * sparkflash_ops::moe::grouped::items(slots, experts))?,
                    item_count: device.zeros(1)?,
                    activated: activated_d,
                    partials: partials_d,
                    ones: ones_d,
                },
                shape,
                rows,
                &rule,
            ),
        }
        .map_err(|error| error.to_string())?;
        cx.call(
            combine,
            calls::combine_held_gated(
                (partials_d.0, weights_d.0, shared_d.0),
                (logits_d.0, indices_d.0, experts),
                out_d.0,
                (rows, top_k, hidden),
            ),
        )
        .map_err(|error| error.to_string())?;
        // The token passes write f32 words holding BF16 values; the grouped MMA writes its
        // rule's rows and activations as BF16 words and its down rows unrounded, which the held
        // combine rounds on the read: each is held as the combine sees it.
        let (staged_x, activated, partials) = match walk {
            Walk::Token => (
                device.read(rule.staged, rows * hidden)?,
                device.read(activated_d, slots * intermediate)?,
                device.read(partials_d, slots * hidden)?,
            ),
            Walk::Grouped => (
                device.read_bf16(rule.staged, rows * hidden)?,
                device.read_bf16(activated_d, slots * intermediate)?,
                device
                    .read(partials_d, slots * hidden)?
                    .into_iter()
                    .map(bf16)
                    .collect(),
            ),
        };
        let out = device.read_bf16(out_d, rows * hidden)?;
        println!("{GATE}: the {} walk", walk.name());
        failures += hold(
            &Host {
                case,
                xq: &xq,
                act: &act,
                down_scale,
                weights: &weights,
                indices: &indices,
                weight_rows: &weight_rows,
                shared: &shared,
                logits: &logits,
            },
            (&staged_x, &activated, &partials, &out),
        )?;
    }
    Ok(failures)
}

/// Which device walk a pass of the gate runs.
#[derive(Clone, Copy)]
enum Walk {
    Token,
    Grouped,
}

impl Walk {
    const fn name(self) -> &'static str {
        match self {
            Self::Token => "token passes'",
            Self::Grouped => "grouped MMA's",
        }
    }
}

/// The host's side of a case: the rule's gate/up rows, the activations before the down rule,
/// the weights and the routing.
struct Host<'a> {
    case: Case,
    xq: &'a [f32],
    act: &'a [f32],
    down_scale: f32,
    weights: &'a [Vec<Stored>],
    indices: &'a [i32],
    weight_rows: &'a [f32],
    shared: &'a [f32],
    logits: &'a [f32],
}

/// One walk's device stages against the host: the staged gate/up input, the activations after
/// the down rule, the down rows and the combined rows. Returns the checks past the bar.
#[allow(clippy::too_many_lines)]
fn hold(
    host: &Host<'_>,
    (staged_x, activated, partials, out): (&[f32], &[f32], &[f32], &[f32]),
) -> Result<usize, String> {
    let Host {
        case:
            Case {
                experts,
                top_k,
                hidden,
                intermediate,
                rows,
            },
        xq,
        act,
        down_scale,
        weights,
        indices,
        weight_rows,
        shared,
        logits,
    } = *host;
    let slots = rows * top_k;
    let mut failures = 0;
    // The gate/up input's rule: the rule kernel's own test holds it bit for bit; here it is the
    // wiring (the staged rows the passes read).
    if staged_x
        .iter()
        .zip(xq)
        .any(|(g, w)| g.to_bits() != w.to_bits())
    {
        println!("{GATE}: the staged gate/up input is not the rule's rows bit for bit");
        failures += 1;
    }
    // The activations after the down rule, against the host's from the same input.
    let mut act_q = Vec::with_capacity(act.len());
    let mut act_steps = Vec::with_capacity(act.len() / 16);
    for row in act.chunks(intermediate) {
        act_q.extend(static_rule(row, down_scale)?);
        act_steps.extend(steps(row, down_scale));
    }
    failures += held_stage("activations", activated, &act_q, intermediate, false);
    let far = activated
        .iter()
        .zip(&act_q)
        .enumerate()
        .filter(|(at, (g, w))| {
            g.to_bits() != w.to_bits() && (*g - *w).abs() > 2.0 * act_steps[at / 16]
        })
        .count();
    if far != 0 {
        println!(
            "{GATE}: activations: {far} values differ by more than two of their block's steps"
        );
        failures += 1;
    }
    // The down rows from the device's activations, unweighted.
    let mut down_want = Vec::with_capacity(slots * hidden);
    for row in 0..rows {
        for slot in 0..top_k {
            let expert = indices[row * top_k + slot] as usize;
            let pair = row * top_k + slot;
            down_want.extend(project(
                &weights[expert][2].values,
                &activated[pair * intermediate..][..intermediate],
                hidden,
            ));
        }
    }
    failures += held_stage("down rows", partials, &down_want, hidden, true);
    // The combine from the device's down rows, and the host's whole walk end to end.
    let combine_host = |down: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; rows * hidden];
        for row in 0..rows {
            let mut order: Vec<usize> = (0..top_k).collect();
            order.sort_by_key(|slot| (indices[row * top_k + slot], *slot));
            let scale = bf16(1.0 / (1.0 + (-bf16(logits[row])).exp()));
            for column in 0..hidden {
                let mut sum = 0.0f32;
                for &slot in &order {
                    let weight = bf16(weight_rows[row * experts + slot]);
                    sum += bf16(down[(row * top_k + slot) * hidden + column] * weight);
                }
                let at = row * hidden + column;
                out[at] = bf16(bf16(sum) + bf16(shared[at] * scale));
            }
        }
        out
    };
    failures += held_stage("combined rows", out, &combine_host(partials), hidden, true);
    let mut down_end = Vec::with_capacity(slots * hidden);
    for row in 0..rows {
        for slot in 0..top_k {
            let expert = indices[row * top_k + slot] as usize;
            let pair = row * top_k + slot;
            down_end.extend(project(
                &weights[expert][2].values,
                &act_q[pair * intermediate..][..intermediate],
                hidden,
            ));
        }
    }
    let end = cosine(out, &combine_host(&down_end));
    println!("{GATE}: end to end cosine {end:.7} (bar {END_COSINE})");
    if end < END_COSINE {
        failures += 1;
    }
    Ok(failures)
}
