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

//! Times the scaled routed experts' prompt walk on the device at a rank's share of
//! Inkling-2-Small's shape (384 experts, top 8, 4608 wide, 576 intermediate columns) over seeded
//! weights and rows, each launch on its own, and writes or compares the slot rows and mixes so a
//! retiled pass can be held to the pass it replaces bit for bit.
//!
//! `native-experts-bench nvfp4|mxfp8 ROWS ITERS [--bands N] [--dump FILE] [--compare FILE]` on a
//! GB10, with `SPARKFLASH_CUBINS` naming the cubins and `SPARKFLASH_EXPERT_WALK` the walk (default
//! `mma`). `--bands N` runs the down pass and mix over N column bands ([ScaledRows::down_columns]);
//! the slot rows then hold the last band only, so its dump and compare are the mix alone (a
//! whole-row file's mix is its tail). `--wire` mixes onto the BF16 wire as a serve's prompt pass
//! does (the dump is then the wire's rows widened, alone), `--slot-rows bf16` carries the
//! per-slot rows as BF16 (D160: no value wider than the producer's; it implies the wire), and `--distance FILE` prints how far the
//! mix is from a dumped one where `--compare` demands every bit.

use std::time::Instant;

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_model::backend::BackendError;
use sparkflash_model::format::ActivationRule;
use sparkflash_ops::roles::{
    Launcher, ScaledExperts, ScaledForm, ScaledLayer, ScaledMatrix, ScaledRows, ScaledShape,
    ScaledTable,
};

const BENCH: &str = "native-experts-bench";
const EXPERTS: usize = 384;
const TOP_K: usize = 8;
const HIDDEN: usize = 4608;
const INTERMEDIATE: usize = 576;

/// Synchronizes after each launch and keeps its time by its place in the walk.
struct TimedCx<'a> {
    cuda: &'a Cuda,
    times: std::cell::RefCell<Vec<f64>>,
    at: std::cell::Cell<usize>,
}

impl Launcher for TimedCx<'_> {
    fn launch(
        &self,
        kernel: impl Into<Kernel>,
        (grid, block): ((u32, u32, u32), (u32, u32, u32)),
        args: &[u64],
    ) -> Result<(), BackendError> {
        let start = Instant::now();
        self.cuda
            .launch(kernel.into(), grid, block, args)
            .map_err(|error| BackendError::new(BENCH, error))?;
        self.cuda
            .synchronize()
            .map_err(|error| BackendError::new(BENCH, error))?;
        let mut times = self.times.borrow_mut();
        let at = self.at.get();
        if times.len() <= at {
            times.resize(at + 1, 0.0);
        }
        times[at] += start.elapsed().as_secs_f64();
        self.at.set(at + 1);
        Ok(())
    }
}

struct Seeded(u64);

impl Seeded {
    fn word(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn uniform(&mut self, scale: f32) -> f32 {
        ((self.word() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
}

fn alloc(cuda: &Cuda, bytes: usize) -> Result<Deviceptr, String> {
    let mut total = 0;
    let pointer = cuda.alloc(bytes.max(16), &mut total)?;
    cuda.copy_htod(&pointer, &vec![0u8; bytes.max(16)])?;
    Ok(pointer)
}

fn upload(cuda: &Cuda, bytes: &[u8]) -> Result<Deviceptr, String> {
    let mut total = 0;
    let pointer = cuda.alloc(bytes.len().max(16), &mut total)?;
    cuda.copy_htod(&pointer, bytes)?;
    Ok(pointer)
}

/// One matrix of every expert, `rows` x `columns`, each expert's run 256-byte aligned, filled an
/// expert at a time.
fn matrix(
    cuda: &Cuda,
    seeded: &mut Seeded,
    (rows, columns): (usize, usize),
    mxfp8: bool,
) -> Result<ScaledMatrix, String> {
    let (code_bytes, scale_bytes) = if mxfp8 {
        (rows * columns, rows * columns / 32)
    } else {
        (rows * columns / 2, rows * columns / 16)
    };
    let code_stride = code_bytes.next_multiple_of(256);
    let scale_stride = scale_bytes.next_multiple_of(256);
    let mut total = 0;
    let codes = cuda.alloc(code_stride * EXPERTS, &mut total)?;
    let scales = cuda.alloc(scale_stride * EXPERTS, &mut total)?;
    let mut run = vec![0u8; code_stride];
    let mut block = vec![0u8; scale_stride];
    for expert in 0..EXPERTS {
        for byte in &mut run[..code_bytes] {
            let value = (seeded.word() >> 32) as u8;
            // No E4M3 NaN codes.
            *byte = if mxfp8 && value & 0x7F == 0x7F {
                value ^ 1
            } else {
                value
            };
        }
        for byte in &mut block[..scale_bytes] {
            let pick = (seeded.word() >> 40) as u8;
            *byte = if mxfp8 {
                118 + pick % 6
            } else {
                0x20 + pick % 0x20
            };
        }
        cuda.copy_htod(&Deviceptr(codes.0 + (expert * code_stride) as u64), &run)?;
        cuda.copy_htod(
            &Deviceptr(scales.0 + (expert * scale_stride) as u64),
            &block,
        )?;
    }
    Ok(ScaledMatrix {
        codes,
        scales,
        code_stride: code_stride as u64,
        scale_stride: scale_stride as u64,
    })
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn read(cuda: &Cuda, pointer: Deviceptr, floats: usize) -> Result<Vec<f32>, String> {
    cuda.synchronize()?;
    let mut bytes = vec![0u8; floats * 4];
    cuda.copy_dtoh(&mut bytes, &pointer)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

#[allow(clippy::too_many_lines)]
fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let usage = || {
        format!(
            "{BENCH}: nvfp4|mxfp8 ROWS ITERS [--bands N] [--wire] [--slot-rows f32|bf16] \
             [--dump FILE] [--compare FILE] [--distance FILE]"
        )
    };
    let mxfp8 = match args.get(1).map(String::as_str) {
        Some("nvfp4") => false,
        Some("mxfp8") => true,
        _ => return Err(usage()),
    };
    let rows: usize = args.get(2).and_then(|v| v.parse().ok()).ok_or_else(usage)?;
    let iters: usize = args.get(3).and_then(|v| v.parse().ok()).ok_or_else(usage)?;
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|at| args.get(at + 1).cloned())
    };
    let cuda = Cuda::load()?;
    let slot_rows = match flag("--slot-rows").as_deref() {
        None | Some("f32") => sparkflash_model::profile::SlotRows::F32,
        Some("bf16") => sparkflash_model::profile::SlotRows::Bf16,
        Some(other) => return Err(format!("{BENCH}: --slot-rows {other}: f32 or bf16")),
    };
    let wired = slot_rows == sparkflash_model::profile::SlotRows::Bf16
        || args.iter().any(|a| a == "--wire");
    let body = ScaledExperts::open_rows(&cuda, true, slot_rows)?;
    let mut seeded = Seeded(0x9e37_79b9_7f4a_7c15 ^ u64::from(mxfp8));
    let gate_up = matrix(&cuda, &mut seeded, (2 * INTERMEDIATE, HIDDEN), mxfp8)?;
    let down = matrix(&cuda, &mut seeded, (HIDDEN, INTERMEDIATE), mxfp8)?;
    let factors: Vec<f32> = (0..2 * EXPERTS)
        .map(|_| 0.5 + seeded.uniform(0.25))
        .collect();
    let form = if mxfp8 {
        ScaledForm::Mxfp8
    } else {
        ScaledForm::Nvfp4 {
            gate_up: upload(&cuda, &bytes_of(&factors[..EXPERTS]))?,
            down: upload(&cuda, &bytes_of(&factors[EXPERTS..]))?,
        }
    };
    // The grouped MMA's table as the base lays it out.
    let (code_row, scale_row) = if mxfp8 {
        (HIDDEN, HIDDEN / 32)
    } else {
        (HIDDEN / 2, HIDDEN / 16)
    };
    let mut pointers = Vec::with_capacity(EXPERTS * ScaledTable::ENTRIES);
    let mut outer = Vec::with_capacity(EXPERTS * ScaledTable::SCALES);
    for expert in 0..EXPERTS as u64 {
        let codes = gate_up.codes.0 + expert * gate_up.code_stride;
        let block = gate_up.scales.0 + expert * gate_up.scale_stride;
        pointers.extend([
            codes,
            block,
            codes + code_row as u64,
            block + scale_row as u64,
            down.codes.0 + expert * down.code_stride,
            down.scales.0 + expert * down.scale_stride,
        ]);
        let (g, d) = if mxfp8 {
            (1.0, 1.0)
        } else {
            (factors[expert as usize], factors[EXPERTS + expert as usize])
        };
        outer.extend([g, g, d]);
    }
    let ones_at = outer.len().next_multiple_of(2);
    outer.resize(ones_at, 0.0);
    outer.extend(std::iter::repeat_n(1.0f32, EXPERTS));
    let table_scales = upload(&cuda, &bytes_of(&outer))?;
    let table = ScaledTable {
        table: upload(
            &cuda,
            &pointers
                .iter()
                .flat_map(|p| p.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?,
        scales: table_scales,
        ones: Deviceptr(table_scales.0 + (ones_at * 4) as u64),
    };
    let layer = ScaledLayer {
        form,
        gate_up,
        down,
        mma: Some(table),
        activation: Some(if mxfp8 {
            ActivationRule::Mxfp8
        } else {
            ActivationRule::Nvfp4FourOverSix
        }),
    };
    let slots = rows * TOP_K;
    let items = sparkflash_ops::moe::grouped::items(slots, EXPERTS);
    let bands = match flag("--bands") {
        Some(value) => value
            .parse::<usize>()
            .ok()
            .filter(|bands| *bands > 0 && HIDDEN.is_multiple_of(*bands))
            .ok_or_else(|| format!("{BENCH}: --bands {value} does not divide {HIDDEN}"))?,
        None => 1,
    };
    let down_columns = HIDDEN / bands;
    let buffers = ScaledRows {
        input: alloc(&cuda, rows * HIDDEN * 4)?,
        indices: alloc(&cuda, slots * 4)?,
        shares: alloc(&cuda, slots * 4)?,
        mix_shares: alloc(&cuda, slots * 4)?,
        local: alloc(&cuda, slots * 4)?,
        sorted: alloc(&cuda, slots * 4)?,
        items: alloc(&cuda, items * 16)?,
        item_count: alloc(&cuda, 4)?,
        band: alloc(&cuda, slots * 2 * INTERMEDIATE * 4)?,
        activated: alloc(&cuda, slots * INTERMEDIATE * 4)?,
        down: alloc(&cuda, slots * down_columns * 4)?,
        down_columns,
        mix: alloc(&cuda, rows * HIDDEN * 4)?,
        amax: alloc(&cuda, slots * 4)?,
        wire: if wired {
            alloc(&cuda, rows * HIDDEN * 2)?
        } else {
            Deviceptr(0)
        },
    };
    let input: Vec<f32> = (0..rows * HIDDEN).map(|_| seeded.uniform(2.0)).collect();
    cuda.copy_htod(&buffers.input, &bytes_of(&input))?;
    let mut indices = Vec::with_capacity(slots);
    for _ in 0..rows {
        let mut picked: Vec<i32> = Vec::with_capacity(TOP_K);
        while picked.len() < TOP_K {
            let expert = (seeded.word() % EXPERTS as u64) as i32;
            if !picked.contains(&expert) {
                picked.push(expert);
            }
        }
        indices.extend(picked);
    }
    let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
    cuda.copy_htod(&buffers.indices, &index_bytes)?;
    let shares: Vec<f32> = (0..slots)
        .map(|_| 0.05 + seeded.uniform(0.04).abs())
        .collect();
    cuda.copy_htod(&buffers.shares, &bytes_of(&shares))?;
    let shape = ScaledShape {
        experts: EXPERTS,
        top_k: TOP_K,
        hidden: HIDDEN,
        intermediate: INTERMEDIATE,
        caps: (15.0, 20.0),
    };
    let cx = TimedCx {
        cuda: &cuda,
        times: std::cell::RefCell::new(Vec::new()),
        at: std::cell::Cell::new(0),
    };
    // One pass to warm, then the timed ones.
    body.run_mma(&cx, &layer, &buffers, shape, rows, None)
        .map_err(|error| error.to_string())?;
    cx.times.borrow_mut().clear();
    let start = Instant::now();
    for _ in 0..iters {
        cx.at.set(0);
        body.run_mma(&cx, &layer, &buffers, shape, rows, None)
            .map_err(|error| error.to_string())?;
    }
    let wall = start.elapsed().as_secs_f64() / iters as f64;
    let names = [
        "shares",
        "pack in",
        "plan",
        "gate/up",
        "pack down",
        "down",
        "mix",
    ];
    let times = cx.times.borrow();
    let label = if mxfp8 { "mxfp8" } else { "nvfp4" };
    println!(
        "{BENCH}: {label} rows {rows} items {items} bands {bands}: {:.3} ms a pass",
        wall * 1e3
    );
    for (at, time) in times.iter().enumerate() {
        let name = if times.len() == names.len() {
            names[at]
        } else {
            "launch"
        };
        println!("  {at} {name:<10} {:8.3} ms", time / iters as f64 * 1e3);
    }
    let got_mix = if wired {
        let mut bytes = vec![0u8; rows * HIDDEN * 2];
        cuda.copy_dtoh(&mut bytes, &buffers.wire)?;
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
            .collect()
    } else {
        read(&cuda, buffers.mix, rows * HIDDEN)?
    };
    let mut out = if bands == 1 && !wired {
        bytes_of(&read(&cuda, buffers.down, slots * HIDDEN)?)
    } else {
        Vec::new()
    };
    out.extend(bytes_of(&got_mix));
    let finite = got_mix.iter().all(|v| v.is_finite());
    println!("  mix finite {finite}, rms {:.4e}", {
        let sum: f64 = got_mix.iter().map(|v| f64::from(*v).powi(2)).sum();
        (sum / got_mix.len() as f64).sqrt()
    });
    if let Some(path) = flag("--dump") {
        std::fs::write(&path, &out).map_err(|error| format!("{path}: {error}"))?;
    }
    if let Some(path) = flag("--distance") {
        let want = std::fs::read(&path).map_err(|error| format!("{path}: {error}"))?;
        let tail = want.len().saturating_sub(got_mix.len() * 4);
        let want: Vec<f32> = want[tail..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        if want.len() != got_mix.len() {
            return Err(format!(
                "{BENCH}: {path} holds {} mix values, the pass {}",
                want.len(),
                got_mix.len()
            ));
        }
        let (mut differ, mut gap2, mut norm2, mut worst) = (0usize, 0f64, 0f64, 0f64);
        for (a, b) in want.iter().zip(&got_mix) {
            let gap = f64::from(a - b).abs();
            differ += usize::from(a.to_bits() != b.to_bits());
            gap2 += gap * gap;
            norm2 += f64::from(*a).powi(2);
            worst = worst.max(gap);
        }
        println!(
            "  distance {path}: {differ} of {} values differ, relative L2 {:.3e}, largest gap {worst:.3e}",
            want.len(),
            (gap2 / norm2.max(f64::MIN_POSITIVE)).sqrt()
        );
    }
    if let Some(path) = flag("--compare") {
        let mut want = std::fs::read(&path).map_err(|error| format!("{path}: {error}"))?;
        // A banded pass holds the mix alone: a whole-row file's mix is its tail.
        if bands > 1 && want.len() > out.len() {
            want.drain(..want.len() - out.len());
        }
        if want.len() != out.len() {
            return Err(format!(
                "{BENCH}: {path} holds {} bytes, the pass {}",
                want.len(),
                out.len()
            ));
        }
        let differ = want
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "  compare {path}: {differ} of {} words differ",
            out.len() / 4
        );
        if differ != 0 {
            return Err(format!("{BENCH}: FAIL, {differ} words differ"));
        }
    }
    Ok(())
}
