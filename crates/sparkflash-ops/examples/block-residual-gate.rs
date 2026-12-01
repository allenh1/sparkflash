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

//! The seeded stage gate of the block-attention residual on the device (milestone 5, Inkling R):
//! the base's [BlockResidualMixer] held against the shared host body
//! (`sparkflash_weights::block_residual::{mix, leave}`), which the crate's own test holds
//! bit-equal to the crate's residual (R1).
//!
//! A pass walks a stack the way the base's walk does: each layer's attention entry (none at
//! layer 0, which reads the stream; three queries on every sixth layer, a full relative layer's
//! query, key and value inputs; one otherwise), its leave (a push and restart at a block start,
//! an add otherwise), the FFN's one-query entry and its add, then the head's entry. Each sublayer's
//! output is seeded, not computed, so the host's and the device's streams take the same values at
//! every leave and each entry is compared on its own inputs.
//!
//! The bar, written before the run:
//! * the stream and every summary equal the host's bit for bit after every leave (the leave is an
//!   f32 add or a copy, rounded as the host rounds it; the FFN's add held to BF16 on its store,
//!   as a BF16 stream's is, the host's sum rounded to nearest even);
//! * each entry's inputs within relative L2 1e-5 of the host's, row by row (the differences
//!   allowed are the device's thread-strided dot and square sums, its score scaled by
//!   `1 / sqrt(hidden)` where the host divides, and `expf` against `exp`);
//! * where the chained entry runs ([BlockResidualMixer::chains]), its inputs equal the two-launch
//!   form's bit for bit twice: reading every stack row (and scoring the summary rows for the
//!   same queries, as for a next entry), then taking those scores from the carry.
//!
//! `cargo run --release -p sparkflash-ops --example block-residual-gate` on a GB10 (the kernels
//! are the build's embedded relative-stack image). The shape is a release's (`--hidden`,
//! `--layers`, `--block`, `--eps`); a narrow shape and one wider than the statistics kernel's held
//! rows always run.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_model::backend::BackendError;
use sparkflash_ops::calls::BLOCK_RESIDUAL_MAX_BLOCKS;
use sparkflash_ops::roles::{BlockResidualMixer, BlockResidualRows, Launcher};
use sparkflash_weights::block_residual::{leave, mix};

const GATE: &str = "block-residual-gate";
const ENTRY_BAR: f64 = 1e-5;
const ROWS: [usize; 4] = [1, 3, 8, 40];
/// The most queries an entry takes: a full relative layer's query, key and value inputs.
const MAX_QUERIES: usize = 3;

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

    fn write(&self, pointer: Deviceptr, values: &[f32]) -> Result<(), String> {
        self.cuda.synchronize()?;
        self.cuda.copy_htod(&pointer, &f32_bytes(values))
    }

    /// `count` BF16 values, widened (exactly) to f32.
    fn read_bf16(&self, pointer: Deviceptr, count: usize) -> Result<Vec<f32>, String> {
        self.cuda.synchronize()?;
        let mut bytes = vec![0u8; count * 2];
        self.cuda.copy_dtoh(&mut bytes, &pointer)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16))
            .collect())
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

/// One stack's shape: the stream's width, its layers and the layers a block.
#[derive(Clone, Copy)]
struct Shape {
    hidden: usize,
    layers: usize,
    block: usize,
}

fn main() -> Result<(), String> {
    let release = Shape {
        hidden: arg("--hidden", 4608)?,
        layers: arg("--layers", 48)?,
        block: arg("--block", 6)?,
    };
    let eps = arg("--eps", 1e-6f32)?;
    let cuda = Cuda::load()?;
    let refused = BlockResidualMixer::open(&cuda, release.hidden, false, true, eps)
        .expect_err("a raw mix must be refused");
    println!("{GATE}: normalize = false refused: {refused}");
    let refused = BlockResidualMixer::open(&cuda, release.hidden, true, false, eps)
        .expect_err("an f32 stream must be refused");
    println!("{GATE}: an f32 stream refused: {refused}");
    let mut failures = 0;
    for shape in [
        release,
        Shape {
            hidden: 512,
            layers: 10,
            block: 3,
        },
        // Wider than block_residual_stats' held rows (32 floats a thread of 256): the
        // statistics take the one-block form's row body.
        Shape {
            hidden: 10_240,
            layers: 7,
            block: 2,
        },
    ] {
        failures += gate(&cuda, shape, eps).map_err(|error| format!("{GATE}: {error}"))?;
    }
    if failures == 0 {
        println!("{GATE}: PASS");
        Ok(())
    } else {
        Err(format!("{GATE}: FAIL ({failures} checks over the bar)"))
    }
}

/// The host's state of one pass: each row's partial stream and summary stack.
struct HostPass {
    partials: Vec<Vec<f32>>,
    summaries: Vec<Vec<Vec<f32>>>,
}

#[allow(clippy::too_many_lines)]
fn gate(cuda: &Cuda, shape: Shape, eps: f32) -> Result<usize, String> {
    let Shape {
        hidden,
        layers,
        block,
    } = shape;
    if layers.div_ceil(block) > BLOCK_RESIDUAL_MAX_BLOCKS {
        return Err(format!(
            "{layers} layers of {block} push more summaries than the stack's {BLOCK_RESIDUAL_MAX_BLOCKS}"
        ));
    }
    let mixer = BlockResidualMixer::open(cuda, hidden, true, true, eps)?;
    let cx = GateCx { cuda };
    let mut device = Device { cuda };
    let max_rows = *ROWS.iter().max().expect("rows");
    let rows_d = BlockResidualRows {
        summaries: device.zeros(
            BlockResidualRows::summary_bytes(max_rows, hidden, BLOCK_RESIDUAL_MAX_BLOCKS) / 4,
        )?,
        stats: device.zeros(BlockResidualRows::stats_bytes(max_rows, MAX_QUERIES) / 4)?,
        depth: BLOCK_RESIDUAL_MAX_BLOCKS,
    };
    let stream_d = device.zeros(max_rows * hidden)?;
    let output_d = device.zeros(max_rows * hidden)?;
    let inputs_d = device.zeros(max_rows * MAX_QUERIES * hidden)?;
    let chained_d = device.zeros(max_rows * MAX_QUERIES * hidden)?;
    let queries_d = device.zeros(MAX_QUERIES * hidden)?;

    let mut seeded = Seeded(0x00b1_0c4e_5000_u64 + (hidden * 131 + layers * 7 + block) as u64);
    let mut failures = 0;
    let mut worst_entry = 0.0f64;
    let mut chained = 0usize;
    let mut chain_breaks = 0usize;
    let mut check = |what: &str, distance: f64, bar: f64| {
        if distance > bar {
            failures += 1;
            println!("  {what:<56} {distance:.3e} (bar {bar:.0e}) OVER");
        }
    };
    println!("{GATE}: hidden {hidden}, {layers} layers of {block} a block");
    for rows in ROWS {
        // The stream starts held, as a BF16 stream's embedding is: every block start then
        // pushes a BF16 value, which the BF16 summaries store exactly.
        let mut host = HostPass {
            partials: (0..rows)
                .map(|_| {
                    seeded
                        .values(hidden, 1.0)
                        .into_iter()
                        .map(bf16_held)
                        .collect()
                })
                .collect(),
            summaries: vec![Vec::new(); rows],
        };
        device.write(stream_d, &host.partials.concat())?;
        let mut blocks = 0usize;
        let mut leaves = 0usize;
        let mut entries = 0usize;
        // One entry: `nq` queries (none for layer 0's attention), compared row by row.
        let mut chain_counts = (0usize, 0usize);
        let mut entry = |host: &HostPass,
                         blocks: usize,
                         nq: usize,
                         query: bool,
                         seeded: &mut Seeded,
                         what: &str|
         -> Result<f64, String> {
            let bank = seeded.values(nq * hidden, 1.0);
            if query {
                device.write(queries_d, &bank)?;
            }
            mixer
                .enter(
                    &cx,
                    rows_d,
                    (stream_d, query.then_some(queries_d), inputs_d),
                    (blocks, nq, rows),
                )
                .map_err(|error| format!("{what}: {error}"))?;
            let got = device.read(inputs_d, rows * nq * hidden)?;
            // The chained form, bit for bit: every row read (scoring the summary rows for these
            // queries as a next entry's), then the summary rows' statistics from that carry.
            if query && mixer.chains(blocks, nq, nq, rows) {
                for (carried, next) in [(0, Some((queries_d, nq))), (blocks, None)] {
                    mixer
                        .enter_chained(
                            &cx,
                            rows_d,
                            (stream_d, queries_d, chained_d),
                            (blocks, nq, rows),
                            (carried, next),
                        )
                        .map_err(|error| format!("{what} chained: {error}"))?;
                    let have = device.read(chained_d, rows * nq * hidden)?;
                    let same = have
                        .iter()
                        .zip(&got)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    chain_counts.0 += 1;
                    if !same {
                        chain_counts.1 += 1;
                        println!("  {what} chained ({carried} carried) differs from two launches");
                    }
                }
            }
            let mut worst = 0.0f64;
            for row in 0..rows {
                let want = if query {
                    let stack: Vec<&[f32]> =
                        host.summaries[row].iter().map(Vec::as_slice).collect();
                    mix(&host.partials[row], &stack, &bank, true, eps)
                } else {
                    host.partials[row].repeat(nq)
                };
                let have = &got[row * nq * hidden..][..nq * hidden];
                let distance = if query {
                    relative_l2(have, &want)
                } else if have == want.as_slice() {
                    0.0
                } else {
                    f64::INFINITY
                };
                worst = worst.max(distance);
            }
            Ok(worst)
        };
        // One leave: a seeded output, compared bit for bit after.
        let leave_both = |host: &mut HostPass,
                          blocks: &mut usize,
                          (block_start, held): (bool, bool),
                          seeded: &mut Seeded,
                          what: &str|
         -> Result<bool, String> {
            let outputs: Vec<Vec<f32>> = (0..rows).map(|_| seeded.values(hidden, 0.5)).collect();
            device.write(output_d, &outputs.concat())?;
            mixer
                .leave(
                    &cx,
                    rows_d,
                    (stream_d, output_d),
                    (*blocks, block_start, rows),
                    held,
                )
                .map_err(|error| format!("{what}: {error}"))?;
            for (row, output) in outputs.iter().enumerate() {
                leave(
                    &mut host.partials[row],
                    &mut host.summaries[row],
                    output,
                    block_start,
                );
                if held && !block_start {
                    for value in &mut host.partials[row] {
                        *value = bf16_held(*value);
                    }
                }
            }
            if block_start {
                *blocks += 1;
            }
            let stream = device.read(stream_d, rows * hidden)?;
            let summaries = device.read_bf16(
                rows_d.summaries,
                BlockResidualRows::summary_bytes(rows, hidden, BLOCK_RESIDUAL_MAX_BLOCKS) / 2,
            )?;
            let mut same = stream == host.partials.concat();
            for (row, stack) in host.summaries.iter().enumerate() {
                for (slot, summary) in stack.iter().enumerate() {
                    let at = (row * BLOCK_RESIDUAL_MAX_BLOCKS + slot) * hidden;
                    same &= summaries[at..at + hidden] == summary[..];
                }
            }
            Ok(same)
        };
        for layer in 0..layers {
            let nq = if layer % 6 == 5 { MAX_QUERIES } else { 1 };
            let distance = entry(
                &host,
                blocks,
                nq,
                layer > 0,
                &mut seeded,
                &format!("layer {layer} attention entry"),
            )?;
            check(
                &format!("rows {rows} layer {layer} attention entry ({nq} queries)"),
                distance,
                ENTRY_BAR,
            );
            worst_entry = worst_entry.max(distance);
            entries += 1;
            let same = leave_both(
                &mut host,
                &mut blocks,
                (layer % block == 0, false),
                &mut seeded,
                &format!("layer {layer} attention leave"),
            )?;
            check(
                &format!("rows {rows} layer {layer} attention leave (bits)"),
                if same { 0.0 } else { 1.0 },
                0.0,
            );
            leaves += 1;
            let distance = entry(
                &host,
                blocks,
                1,
                true,
                &mut seeded,
                &format!("layer {layer} ffn entry"),
            )?;
            check(
                &format!("rows {rows} layer {layer} ffn entry"),
                distance,
                ENTRY_BAR,
            );
            worst_entry = worst_entry.max(distance);
            entries += 1;
            let same = leave_both(
                &mut host,
                &mut blocks,
                (false, true),
                &mut seeded,
                &format!("layer {layer} ffn leave"),
            )?;
            check(
                &format!("rows {rows} layer {layer} ffn leave (bits)"),
                if same { 0.0 } else { 1.0 },
                0.0,
            );
            leaves += 1;
        }
        let distance = entry(&host, blocks, 1, true, &mut seeded, "head entry")?;
        check(&format!("rows {rows} head entry"), distance, ENTRY_BAR);
        worst_entry = worst_entry.max(distance);
        entries += 1;
        drop(entry);
        chained += chain_counts.0;
        chain_breaks += chain_counts.1;
        println!(
            "  rows {rows}: {entries} entries, {leaves} leaves, {blocks} summaries; worst entry \
             relative L2 {worst_entry:.3e}"
        );
    }
    println!("  chained entries: {chained} run, {chain_breaks} differing from two launches");
    Ok(failures + chain_breaks)
}

/// `value` rounded to BF16, to nearest even (`__float2bfloat16_rn` on a finite value).
fn bf16_held(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(rounded)
}
