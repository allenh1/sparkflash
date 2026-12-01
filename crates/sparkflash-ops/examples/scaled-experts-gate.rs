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

//! The seeded stage gate of the scaled routed experts on the device (milestone 5, Inkling M):
//! [ScaledExperts] (the release's NVFP4 experts under the outer convention and its MXFP8 ones,
//! the softcapped SwiGLU and the shares' mix) held against an f64 host walk of the same stored
//! values, and its two walks against each other.
//!
//! Each case routes a few rows to experts chosen with repeats across the rows (so the item walk
//! groups slots), through interleaved gate/up rows, at a small shape and a rank's share of the
//! release's (4608 wide, 576 intermediate columns: 2304 over four ranks). Every expert is its own
//! 256-byte-aligned run, a stride apart, as the base's arena holds them.
//!
//! The bar, written before the run: every slot's gate/up rows and down row within a relative L2
//! distance of 1e-5 of the host's, every activation and every row's mix within 1e-4 (the
//! device's tanh and sigmoid go through `expf`); and a pass of five or more rows (the item walk)
//! equals the same rows run one at a time (the band walk) bit for bit, slot rows and mixes.
//!
//! `cargo run --release -p sparkflash-ops --example scaled-experts-gate` on a GB10.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_model::backend::BackendError;
use sparkflash_ops::roles::{
    Launcher, ScaledExperts, ScaledForm, ScaledLayer, ScaledMatrix, ScaledRows, ScaledShape,
};
use sparkflash_weights::quant::{f4e2m1_to_f32, f8e4m3_to_f32, f8e8m0_to_f32};

const GATE: &str = "scaled-experts-gate";
const BAR_LINEAR: f64 = 1e-5;
const BAR_ACTIVATED: f64 = 1e-4;
/// The release's SwiGLU softcaps' order of size.
const CAPS: (f32, f32) = (15.0, 20.0);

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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// `bytes` (`experts` equal runs) laid out as an arena holds per-expert tensors: each run padded
/// to the arena's 256-byte alignment, and the stride between runs.
fn arena_stacked(bytes: &[u8], experts: usize) -> (Vec<u8>, u64) {
    let run = bytes.len() / experts;
    let stride = run.next_multiple_of(256);
    let mut laid = vec![0u8; stride * experts];
    for (expert, chunk) in bytes.chunks(run).enumerate() {
        laid[expert * stride..][..run].copy_from_slice(chunk);
    }
    (laid, stride as u64)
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

    fn write(&self, pointer: Deviceptr, bytes: &[u8]) -> Result<(), String> {
        self.cuda.synchronize()?;
        self.cuda.copy_htod(&pointer, bytes)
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
struct Case {
    experts: usize,
    top_k: usize,
    hidden: usize,
    intermediate: usize,
    mxfp8: bool,
}

/// One matrix's stored bytes for every expert and its decoded values, `[experts][rows][columns]`.
struct Stored {
    codes: Vec<u8>,
    scales: Vec<u8>,
    values: Vec<f32>,
}

fn stored(
    seeded: &mut Seeded,
    (experts, rows, columns): (usize, usize, usize),
    mxfp8: bool,
) -> Stored {
    let count = experts * rows * columns;
    let mut values = vec![0.0f32; count];
    if mxfp8 {
        let blocks = columns / 32;
        let codes: Vec<u8> = (0..count)
            .map(|_| {
                let byte = (seeded.word() & 0xFF) as u8;
                if byte & 0x7F == 0x7F { byte ^ 1 } else { byte }
            })
            .collect();
        let scales: Vec<u8> = (0..experts * rows * blocks)
            .map(|_| 118 + seeded.below(6) as u8)
            .collect();
        for (at, value) in values.iter_mut().enumerate() {
            let (row, column) = (at / columns, at % columns);
            *value = f8e4m3_to_f32(codes[at]) * f8e8m0_to_f32(scales[row * blocks + column / 32]);
        }
        return Stored {
            codes,
            scales,
            values,
        };
    }
    let groups = columns / 16;
    let codes: Vec<u8> = (0..count / 2)
        .map(|_| (seeded.word() & 0xFF) as u8)
        .collect();
    let scales: Vec<u8> = (0..experts * rows * groups)
        .map(|_| 0x20 + seeded.below(0x20) as u8)
        .collect();
    for (at, value) in values.iter_mut().enumerate() {
        let (row, column) = (at / columns, at % columns);
        let byte = codes[at / 2];
        let nibble = if at % 2 == 1 { byte >> 4 } else { byte & 0x0F };
        // The kernel's product: the code times its block scale, rounded once in f32.
        *value = f4e2m1_to_f32(nibble) * f8e4m3_to_f32(scales[row * groups + column / 16]);
    }
    Stored {
        codes,
        scales,
        values,
    }
}

fn distance(got: &[f32], want: &[f64]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        num += (f64::from(*g) - w).powi(2);
        den += w.powi(2);
    }
    (num / den.max(1e-300)).sqrt()
}

fn cap(value: f64, cap: f32) -> f64 {
    if cap > 0.0 {
        (value / f64::from(cap)).tanh() * f64::from(cap)
    } else {
        value
    }
}

fn main() -> Result<(), String> {
    let cuda = Cuda::load()?;
    let experts = ScaledExperts::open(&cuda)?;
    let mut failures = 0;
    for mxfp8 in [false, true] {
        for case in [
            Case {
                experts: 8,
                top_k: 4,
                hidden: 256,
                intermediate: 64,
                mxfp8,
            },
            Case {
                experts: 48,
                top_k: 8,
                hidden: 4608,
                intermediate: 576,
                mxfp8,
            },
        ] {
            failures += gate(&cuda, &experts, case).map_err(|error| format!("{GATE}: {error}"))?;
        }
    }
    if failures == 0 {
        println!("{GATE}: PASS");
        Ok(())
    } else {
        Err(format!("{GATE}: FAIL ({failures} checks past the bar)"))
    }
}

#[allow(clippy::too_many_lines)]
fn gate(cuda: &Cuda, body: &ScaledExperts, case: Case) -> Result<usize, String> {
    let Case {
        experts,
        top_k,
        hidden,
        intermediate,
        mxfp8,
    } = case;
    const MAX_ROWS: usize = 13;
    let cx = GateCx { cuda };
    let device = Device { cuda };
    let mut seeded = Seeded(0x5ca1_ed00 + (experts * 7 + hidden + usize::from(mxfp8)) as u64);
    let gate_up = stored(&mut seeded, (experts, 2 * intermediate, hidden), mxfp8);
    let down = stored(&mut seeded, (experts, hidden, intermediate), mxfp8);
    let factors: Vec<f32> = (0..2 * experts)
        .map(|_| 0.5 + seeded.uniform(0.25))
        .collect();
    let (gate_up_factor, down_factor) = factors.split_at(experts);
    let form = if mxfp8 {
        ScaledForm::Mxfp8
    } else {
        ScaledForm::Nvfp4 {
            gate_up: device.upload(&f32_bytes(gate_up_factor))?,
            down: device.upload(&f32_bytes(down_factor))?,
        }
    };
    // Each expert its own aligned run, as the base's arena holds them (the crate's dense stack is
    // the stride-zero case of the same address).
    let matrix = |stored: &Stored| -> Result<ScaledMatrix, String> {
        let (codes, code_stride) = arena_stacked(&stored.codes, experts);
        let (scales, scale_stride) = arena_stacked(&stored.scales, experts);
        Ok(ScaledMatrix {
            codes: device.upload(&codes)?,
            scales: device.upload(&scales)?,
            code_stride,
            scale_stride,
        })
    };
    let layer = ScaledLayer {
        form,
        gate_up: matrix(&gate_up)?,
        down: matrix(&down)?,
        // The gate holds the band and item walks; the MMA walk's check is the serve's
        // SPARKFLASH_EXPERT_WALK=check.
        mma: None,
        activation: None,
    };
    let slots = MAX_ROWS * top_k;
    let buffers = ScaledRows {
        input: device.zeros(MAX_ROWS * hidden)?,
        indices: device.zeros(slots)?,
        shares: device.zeros(slots)?,
        mix_shares: device.zeros(slots)?,
        local: device.zeros(slots)?,
        sorted: device.zeros(slots)?,
        items: device.zeros(4 * experts.min(slots))?,
        item_count: device.zeros(1)?,
        band: device.zeros(slots * 2 * intermediate)?,
        activated: device.zeros(slots * intermediate)?,
        down: device.zeros(slots * hidden)?,
        down_columns: hidden,
        mix: device.zeros(MAX_ROWS * hidden)?,
        amax: device.zeros(slots)?,
        wire: Deviceptr(0),
    };
    let shape = ScaledShape {
        experts,
        top_k,
        hidden,
        intermediate,
        caps: CAPS,
    };
    // Rows, each with its distinct experts (drawn from a small pool so rows share experts) and
    // positive shares.
    let input: Vec<f32> = (0..MAX_ROWS * hidden)
        .map(|_| seeded.uniform(1.0))
        .collect();
    let pool = (top_k + 3).min(experts);
    let mut indices = Vec::with_capacity(slots);
    for _ in 0..MAX_ROWS {
        let mut picked: Vec<i32> = Vec::with_capacity(top_k);
        while picked.len() < top_k {
            let expert = (seeded.below(pool) * experts / pool) as i32;
            if !picked.contains(&expert) {
                picked.push(expert);
            }
        }
        indices.extend(picked);
    }
    let shares: Vec<f32> = (0..slots)
        .map(|_| 0.05 + seeded.uniform(0.04).abs())
        .collect();
    let factor = |table: &[f32], expert: usize| if mxfp8 { 1.0 } else { f64::from(table[expert]) };
    // The host walk in f64 over the stored values.
    let mut want_band = vec![0.0f64; slots * 2 * intermediate];
    let mut want_activated = vec![0.0f64; slots * intermediate];
    let mut want_down = vec![0.0f64; slots * hidden];
    let mut want_mix = vec![0.0f64; MAX_ROWS * hidden];
    for slot in 0..slots {
        let (row, expert) = (slot / top_k, indices[slot] as usize);
        let x = &input[row * hidden..][..hidden];
        for out in 0..2 * intermediate {
            let weights = &gate_up.values[(expert * 2 * intermediate + out) * hidden..][..hidden];
            let dot: f64 = weights
                .iter()
                .zip(x)
                .map(|(w, v)| f64::from(*w) * f64::from(*v))
                .sum();
            want_band[slot * 2 * intermediate + out] = dot * factor(gate_up_factor, expert);
        }
        for column in 0..intermediate {
            let g = want_band[slot * 2 * intermediate + 2 * column];
            let u = want_band[slot * 2 * intermediate + 2 * column + 1];
            want_activated[slot * intermediate + column] =
                cap(g, CAPS.0) * (1.0 / (1.0 + (-g).exp())) * cap(u, CAPS.1);
        }
        let activated = &want_activated[slot * intermediate..][..intermediate];
        for out in 0..hidden {
            let weights = &down.values[(expert * hidden + out) * intermediate..][..intermediate];
            let dot: f64 = weights
                .iter()
                .zip(activated)
                .map(|(w, v)| f64::from(*w) * v)
                .sum();
            let value = dot * factor(down_factor, expert);
            want_down[slot * hidden + out] = value;
            want_mix[row * hidden + out] += f64::from(shares[slot]) * value;
        }
    }
    let label = format!(
        "{} experts {experts} top {top_k}, {hidden} x {intermediate}",
        if mxfp8 { "mxfp8" } else { "nvfp4" }
    );
    let mut failures = 0;
    let mut worst = [0.0f64; 4];
    // A pass over `rows` rows from `first`: its slot rows and mixes.
    let pass = |first: usize, rows: usize| -> Result<[Vec<f32>; 4], String> {
        let span = first * top_k..(first + rows) * top_k;
        device.write(
            buffers.input,
            &f32_bytes(&input[first * hidden..(first + rows) * hidden]),
        )?;
        device.write(buffers.indices, &i32_bytes(&indices[span.clone()]))?;
        device.write(buffers.shares, &f32_bytes(&shares[span.clone()]))?;
        body.run(&cx, &layer, &buffers, shape, rows, None)
            .map_err(|error| error.to_string())?;
        let count = rows * top_k;
        Ok([
            device.read(buffers.band, count * 2 * intermediate)?,
            device.read(buffers.activated, count * intermediate)?,
            device.read(buffers.down, count * hidden)?,
            device.read(buffers.mix, rows * hidden)?,
        ])
    };
    for rows in [1, 3, 4, 5, 8, 13] {
        let got = pass(0, rows)?;
        let widths = [2 * intermediate, intermediate, hidden];
        let wants = [&want_band, &want_activated, &want_down];
        for slot in 0..rows * top_k {
            for (which, (width, want)) in widths.iter().zip(wants).enumerate() {
                let off = distance(
                    &got[which][slot * width..][..*width],
                    &want[slot * width..][..*width],
                );
                worst[which] = worst[which].max(off);
                let bar = if which == 1 {
                    BAR_ACTIVATED
                } else {
                    BAR_LINEAR
                };
                if off.is_nan() || off > bar {
                    failures += 1;
                    println!(
                        "  {label} rows {rows} slot {slot} stage {which}: relative L2 {off:.3e}"
                    );
                }
            }
        }
        for row in 0..rows {
            let off = distance(
                &got[3][row * hidden..][..hidden],
                &want_mix[row * hidden..][..hidden],
            );
            worst[3] = worst[3].max(off);
            if off.is_nan() || off > BAR_ACTIVATED {
                failures += 1;
                println!("  {label} rows {rows} mix row {row}: relative L2 {off:.3e}");
            }
        }
        if rows >= ScaledExperts::PLANNED_ROWS {
            // The item walk against the band walk a row at a time, bit for bit.
            for row in 0..rows {
                let one = pass(row, 1)?;
                let slots_of = |values: &[f32], width: usize| {
                    values[row * top_k * width..(row + 1) * top_k * width].to_vec()
                };
                let same = slots_of(&got[2], hidden) == one[2]
                    && got[3][row * hidden..][..hidden] == one[3][..]
                    && slots_of(&got[0], 2 * intermediate) == one[0];
                if !same {
                    failures += 1;
                    println!(
                        "  {label} rows {rows} row {row}: the item walk differs from the band walk"
                    );
                }
            }
        }
    }
    println!(
        "{GATE}: {label}: worst relative L2 gate/up {:.2e}, activation {:.2e}, down {:.2e}, mix {:.2e}",
        worst[0], worst[1], worst[2], worst[3]
    );
    Ok(failures)
}
