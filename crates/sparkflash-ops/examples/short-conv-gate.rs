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

//! The seeded stage gate of the residual short convolutions on the device (milestone 5,
//! Inkling C): the chunk conv's residual forms ([ChunkConv] on `bulk_residual_conv` and
//! `bulk_residual_conv_dynamic`) held against the shared host bodies
//! (`sparkflash_weights::short_conv::{static_conv, dynamic_conv}`).
//!
//! A sequence is walked in chunks of uneven sizes, single rows among them (a decode step is a
//! one-row chunk), the history carried between them in the row form the linear-attention mixers'
//! conv keeps; every chunk keeps a verify's snapshots of the history after each of its rows.
//!
//! The stream form ([StreamConv], `bulk_residual_conv_stream`) reads BF16 rows and stores into a
//! seeded stream; its chunks cycle through the stores the block walk makes (a held value added,
//! a held restart, an added sum held, a plain add), each mirrored on the host after the static
//! body.
//!
//! The bar, written before the run: every convolved row, the carried history after every chunk
//! and every snapshot equal the host's bit for bit. Each product and sum is rounded on its own in
//! the host body's order, so there is no tolerance.
//!
//! `cargo run --release -p sparkflash-ops --example short-conv-gate` on a GB10 (the scan image the
//! build embeds).

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_kernels::images::Image;
use sparkflash_model::backend::BackendError;
use sparkflash_ops::gdn::{ChunkConv, ConvRows, StreamConv, StreamStore};
use sparkflash_ops::plan::Precision;
use sparkflash_ops::roles::{KernelTable, Launcher};
use sparkflash_weights::short_conv::{dynamic_conv, static_conv};

const GATE: &str = "short-conv-gate";
/// The chunk sizes a sequence is walked in, repeated until it ends.
const CUTS: [usize; 8] = [1, 5, 1, 1, 13, 2, 1, 9];
const LENGTH: usize = 61;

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

    fn upload_into(&self, pointer: Deviceptr, bytes: &[u8]) -> Result<(), String> {
        self.cuda.synchronize()?;
        self.cuda.copy_htod(&pointer, bytes)
    }

    fn zeros(&mut self, floats: usize) -> Result<Deviceptr, String> {
        self.upload(&vec![0u8; floats.max(4) * 4])
    }

    fn write(&self, pointer: Deviceptr, values: &[f32]) -> Result<(), String> {
        self.cuda.synchronize()?;
        self.cuda.copy_htod(&pointer, &f32_bytes(values))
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

/// One convolution's shape: its channels, taps and (for the dynamic form) head width.
#[derive(Clone, Copy)]
struct Shape {
    width: usize,
    taps: usize,
    head_dim: Option<usize>,
}

fn main() -> Result<(), String> {
    let cuda = Cuda::load()?;
    let [residual, dynamic, history] = KernelTable {
        image: Image::BulkScan,
        symbols: [
            (ChunkConv::RESIDUAL_SYMBOLS[0], Precision::Bf16),
            (ChunkConv::RESIDUAL_SYMBOLS[1], Precision::Bf16),
            (ChunkConv::SYMBOLS[1], Precision::Bf16),
        ],
    }
    .load(&cuda)?;
    let [stream_rows, stream_history] = KernelTable {
        image: Image::BulkScan,
        symbols: [
            (StreamConv::SYMBOLS[0], Precision::Bf16),
            (StreamConv::SYMBOLS[1], Precision::Bf16),
        ],
    }
    .load(&cuda)?;
    let forms = (
        ChunkConv::new(residual, history)?,
        ChunkConv::new(dynamic, history)?,
        StreamConv::new(stream_rows, stream_history)?,
    );
    let mut failures = 0;
    for shape in [
        // A branch output's static convolution over the whole stream, and a rank's key or value
        // heads at worlds 1 and 4, static and dynamic; then odd widths and other tap counts.
        Shape {
            width: 4608,
            taps: 4,
            head_dim: None,
        },
        Shape {
            width: 1024,
            taps: 4,
            head_dim: Some(128),
        },
        Shape {
            width: 256,
            taps: 4,
            head_dim: Some(128),
        },
        Shape {
            width: 200,
            taps: 2,
            head_dim: Some(8),
        },
        Shape {
            width: 333,
            taps: 8,
            head_dim: Some(37),
        },
    ] {
        failures += gate(&cuda, forms, shape).map_err(|error| format!("{GATE}: {error}"))?;
    }
    if failures == 0 {
        println!("{GATE}: PASS");
        Ok(())
    } else {
        Err(format!("{GATE}: FAIL ({failures} checks not bit-equal)"))
    }
}

/// The host's history after `rows`: the last `taps - 1` rows, zero rows in front of a short run.
fn host_history(rows: &[Vec<f32>], taps: usize, width: usize) -> Vec<f32> {
    let keep = taps - 1;
    let mut history = vec![0.0f32; keep * width];
    let have = rows.len().min(keep);
    for (slot, row) in rows[rows.len() - have..].iter().enumerate() {
        history[(keep - have + slot) * width..][..width].copy_from_slice(row);
    }
    history
}

#[allow(clippy::too_many_lines)]
fn gate(
    cuda: &Cuda,
    (residual, dynamic, stream): (ChunkConv, ChunkConv, StreamConv),
    shape: Shape,
) -> Result<usize, String> {
    let Shape {
        width,
        taps,
        head_dim,
    } = shape;
    let cx = GateCx { cuda };
    let mut device = Device { cuda };
    let mut seeded = Seeded(0x5c0_4e11 + (width * 17 + taps) as u64);
    let rows: Vec<Vec<f32>> = (0..LENGTH).map(|_| seeded.values(width, 1.0)).collect();
    let max_chunk = *CUTS.iter().max().expect("cuts");
    let history_floats = (taps - 1) * width;
    let raw_d = device.zeros(max_chunk * width)?;
    let out_d = device.zeros(max_chunk * width)?;
    let history_d = device.zeros(history_floats)?;
    let snapshot_d = device.zeros(max_chunk * history_floats)?;
    let mut failures = 0;
    let mut forms: Vec<(&str, bool)> = vec![("static", false)];
    if head_dim.is_some() {
        forms.push(("dynamic", true));
    }
    failures += stream_gate(cuda, stream, (width, taps), &mut seeded)?;
    for (form, is_dynamic) in forms {
        let heads = head_dim.map_or(1, |dim| width / dim);
        // The static form's taps are channel-major and oldest first; the dynamic form's are
        // lag-major, lag 0 the current row, as the release stores each.
        let (tap_bytes, tap_values) = bf16(&seeded.values(width * taps, 0.6));
        let weight_d = device.upload(&tap_bytes)?;
        let dynamic_taps: Vec<Vec<f32>> = (0..LENGTH)
            .map(|_| seeded.values(heads * taps, 0.4))
            .collect();
        let dynamic_d = device.zeros(max_chunk * heads * taps)?;
        device.write(history_d, &vec![0.0; history_floats])?;
        let mut done = 0;
        let mut chunks = 0;
        let mut checks = 0;
        let mut cut = CUTS.iter().cycle();
        while done < LENGTH {
            let count = (*cut.next().expect("cycle")).min(LENGTH - done);
            let chunk = &rows[done..done + count];
            device.write(raw_d, &chunk.concat())?;
            let conv = ConvRows {
                raw: raw_d,
                history: history_d,
                weight: weight_d,
                out: out_d,
            };
            let snapshot = (snapshot_d.0, count, history_floats as u64);
            let host_past: Vec<Vec<f32>> = rows[done.saturating_sub(taps - 1)..done].to_vec();
            let want = if is_dynamic {
                let dim = head_dim.expect("dynamic");
                device.write(dynamic_d, &dynamic_taps[done..done + count].concat())?;
                dynamic
                    .run_dynamic(&cx, &conv, (dynamic_d, dim), (width, taps), count, snapshot)
                    .map_err(|error| error.to_string())?;
                dynamic_conv(
                    chunk,
                    &host_past,
                    &tap_values,
                    &dynamic_taps[done..done + count],
                    width,
                    taps,
                    dim,
                )
            } else {
                residual
                    .run(&cx, &conv, (width, taps), count, snapshot)
                    .map_err(|error| error.to_string())?;
                static_conv(chunk, &host_past, &tap_values, width, taps)
            };
            let got = device.read(out_d, count * width)?;
            let label = format!(
                "width {width} taps {taps} {form} rows {done}..{}",
                done + count
            );
            if got != want.concat() {
                failures += 1;
                let first = got
                    .iter()
                    .zip(want.concat())
                    .position(|(g, w)| g.to_bits() != w.to_bits())
                    .unwrap_or(0);
                println!("  {label}: rows differ (first at float {first})");
            }
            let snapshots = device.read(snapshot_d, count * history_floats)?;
            for at in 0..count {
                let host = host_history(&rows[..done + at + 1], taps, width);
                if snapshots[at * history_floats..][..history_floats] != host[..] {
                    failures += 1;
                    println!("  {label}: the snapshot after row {} differs", done + at);
                }
            }
            done += count;
            let carried = device.read(history_d, history_floats)?;
            if carried != host_history(&rows[..done], taps, width) {
                failures += 1;
                println!("  {label}: the carried history differs");
            }
            chunks += 1;
            checks += count + 2;
        }
        println!(
            "{GATE}: width {width}, {taps} taps, {form}: {chunks} chunks over {LENGTH} rows, \
             {checks} checks"
        );
    }
    Ok(failures)
}

/// The stream form over one shape: BF16 rows convolved into a seeded stream, each chunk's store
/// one of the walk's, against the static host body and the store on the host.
fn stream_gate(
    cuda: &Cuda,
    stream: StreamConv,
    (width, taps): (usize, usize),
    seeded: &mut Seeded,
) -> Result<usize, String> {
    let cx = GateCx { cuda };
    let mut device = Device { cuda };
    let held = |value: f32| half::bf16::from_f32(value).to_f32();
    // The rows as the BF16 wire carries them, and their exact widening.
    let wire: Vec<(Vec<u8>, Vec<f32>)> = (0..LENGTH)
        .map(|_| bf16(&seeded.values(width, 1.0)))
        .collect();
    let rows: Vec<Vec<f32>> = wire.iter().map(|(_, values)| values.clone()).collect();
    let (tap_bytes, tap_values) = bf16(&seeded.values(width * taps, 0.6));
    let max_chunk = *CUTS.iter().max().expect("cuts");
    let history_floats = (taps - 1) * width;
    let raw_d = device.zeros(max_chunk * width)?;
    let stream_d = device.zeros(max_chunk * width)?;
    let history_d = device.zeros(history_floats)?;
    let snapshot_d = device.zeros(max_chunk * history_floats)?;
    let weight_d = device.upload(&tap_bytes)?;
    let stores = [
        StreamStore {
            hold: true,
            add: true,
            hold_sum: false,
        },
        StreamStore {
            hold: true,
            add: false,
            hold_sum: false,
        },
        StreamStore {
            hold: true,
            add: true,
            hold_sum: true,
        },
        StreamStore {
            hold: false,
            add: true,
            hold_sum: false,
        },
    ];
    let mut failures = 0;
    let mut done = 0;
    let mut chunks = 0;
    let mut cut = CUTS.iter().cycle();
    while done < LENGTH {
        let count = (*cut.next().expect("cycle")).min(LENGTH - done);
        let store = stores[chunks % stores.len()];
        let bytes: Vec<u8> = wire[done..done + count]
            .iter()
            .flat_map(|(words, _)| words.iter().copied())
            .collect();
        device.upload_into(raw_d, &bytes)?;
        let before = seeded.values(count * width, 2.0);
        device.write(stream_d, &before)?;
        stream
            .run(
                &cx,
                &ConvRows {
                    raw: raw_d,
                    history: history_d,
                    weight: weight_d,
                    out: stream_d,
                },
                (width, taps),
                count,
                (snapshot_d.0, count, history_floats as u64),
                store,
            )
            .map_err(|error| error.to_string())?;
        let host_past: Vec<Vec<f32>> = rows[done.saturating_sub(taps - 1)..done].to_vec();
        let convolved = static_conv(
            &rows[done..done + count],
            &host_past,
            &tap_values,
            width,
            taps,
        )
        .concat();
        let want: Vec<f32> = convolved
            .iter()
            .zip(&before)
            .map(|(&value, &stream)| {
                let value = if store.hold { held(value) } else { value };
                let value = if store.add { stream + value } else { value };
                if store.hold_sum { held(value) } else { value }
            })
            .collect();
        let got = device.read(stream_d, count * width)?;
        let label = format!(
            "width {width} taps {taps} stream {store:?} rows {done}..{}",
            done + count
        );
        if got
            .iter()
            .zip(&want)
            .any(|(g, w)| g.to_bits() != w.to_bits())
        {
            failures += 1;
            println!("  {label}: the stream differs");
        }
        let snapshots = device.read(snapshot_d, count * history_floats)?;
        for at in 0..count {
            let host = host_history(&rows[..done + at + 1], taps, width);
            if snapshots[at * history_floats..][..history_floats] != host[..] {
                failures += 1;
                println!("  {label}: the snapshot after row {} differs", done + at);
            }
        }
        done += count;
        if device.read(history_d, history_floats)? != host_history(&rows[..done], taps, width) {
            failures += 1;
            println!("  {label}: the carried history differs");
        }
        chunks += 1;
    }
    println!("{GATE}: width {width}, {taps} taps, stream: {chunks} chunks over {LENGTH} rows");
    Ok(failures)
}
