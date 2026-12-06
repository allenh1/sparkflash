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

//! The seeded stage gate of relative attention on the device (milestone 5, Inkling A):
//! [RelativeAttention] (the BF16 cache store, the exact walk a warp a head and row, and the
//! output's f32 widening) held against the shared host body
//! (`sparkflash_weights::relative_attention::attention`) fed the same BF16-rounded caches.
//!
//! A sequence is walked in chunks of uneven sizes, single rows among them (a decode step is a
//! one-row chunk), over a sliding layer on a ring of the window plus the widest chunk less one
//! (the relative bank covering the window) and a full layer on a linear cache whose bank covers
//! fewer distances than the walk reaches, its rows each at their own log-scaling tau. The clips
//! bite (the seeded queries, keys and relative states are longer than the clips), the values are
//! RMS-normalised and every row has its own sink, as the release runs.
//!
//! The bar, written before the run: every row's attention within a relative L2 distance of
//! 4e-3 of the host's (the output is rounded to BF16, at most 2^-9 a value, and the warp's
//! reductions are not the host's serial order). The distance to the host's output rounded to
//! BF16 is reported beside it.
//!
//! `cargo run --release -p sparkflash-ops --example relative-attention-gate` on a GB10 (the
//! relative stack image the build embeds).

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_model::backend::BackendError;
use sparkflash_ops::calls::RelativeGeometry;
use sparkflash_ops::roles::{
    Launcher, RelativeAttention, RelativeCache, RelativeLayer, RelativeRows,
};
use sparkflash_weights::relative_attention::{AttentionParams, attention};

const GATE: &str = "relative-attention-gate";
/// The chunk sizes a sequence is walked in, repeated until it ends.
const CUTS: [usize; 8] = [1, 5, 1, 1, 13, 2, 1, 9];
const LENGTH: usize = 61;
/// The bar on each row's relative L2 distance to the host.
const BAR: f64 = 4e-3;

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

    fn upload_f32(&mut self, values: &[f32]) -> Result<Deviceptr, String> {
        self.upload(&f32_bytes(values))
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

/// One layer the gate walks: its rank's heads, its window (0: full) and its bank's reach.
#[derive(Clone, Copy)]
struct Layer {
    heads: usize,
    kv_heads: usize,
    window: usize,
    rel_extent: usize,
    /// The log scaling's floor and alpha on a full layer.
    log_scaling: Option<(usize, f32)>,
}

fn main() -> Result<(), String> {
    let cuda = Cuda::load()?;
    let mut failures = 0;
    for layer in [
        // A rank's heads at world 4 and at world 1, sliding and full; then a sliding window
        // shorter than a chunk and a full layer whose bank stops early.
        Layer {
            heads: 12,
            kv_heads: 2,
            window: 24,
            rel_extent: 24,
            log_scaling: None,
        },
        Layer {
            heads: 12,
            kv_heads: 2,
            window: 0,
            rel_extent: 16,
            log_scaling: Some((8, 0.1)),
        },
        Layer {
            heads: 48,
            kv_heads: 8,
            window: 20,
            rel_extent: 20,
            log_scaling: None,
        },
        Layer {
            heads: 48,
            kv_heads: 8,
            window: 0,
            rel_extent: 32,
            log_scaling: Some((16, 0.25)),
        },
        Layer {
            heads: 6,
            kv_heads: 3,
            window: 4,
            rel_extent: 4,
            log_scaling: None,
        },
    ] {
        failures += gate(&cuda, layer).map_err(|error| format!("{GATE}: {error}"))?;
    }
    if failures == 0 {
        println!("{GATE}: PASS");
        Ok(())
    } else {
        Err(format!("{GATE}: FAIL ({failures} rows past the bar)"))
    }
}

/// `values` rounded to BF16 and widened back.
fn rounded(values: &[f32]) -> Vec<f32> {
    bf16(values).1
}

fn distance(got: &[f32], want: &[f32]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        num += (f64::from(*g) - f64::from(*w)).powi(2);
        den += f64::from(*w).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

#[allow(clippy::too_many_lines)]
fn gate(cuda: &Cuda, layer: Layer) -> Result<usize, String> {
    const HEAD_DIM: usize = 128;
    const D_REL: usize = 16;
    let Layer {
        heads,
        kv_heads,
        window,
        rel_extent,
        log_scaling,
    } = layer;
    let geometry = RelativeGeometry {
        heads,
        kv_heads,
        head_dim: HEAD_DIM,
        d_rel: D_REL,
        qk_clip: 6.0,
        rel_clip: 2.0,
        value_norm: true,
        eps: 1e-6,
    };
    let cx = GateCx { cuda };
    let mut device = Device { cuda };
    let role = RelativeAttention::open(cuda, geometry)?;
    let mut seeded = Seeded(0x0e1a_7e00 + (heads * 131 + window * 7 + rel_extent) as u64);
    let q_width = heads * HEAD_DIM;
    let kv_width = kv_heads * HEAD_DIM;
    let rel_width = heads * D_REL;
    let max_chunk = *CUTS.iter().max().expect("cuts");
    // Per position: the query, gate, relative state, sink, key and value rows.
    let q: Vec<Vec<f32>> = (0..LENGTH).map(|_| seeded.values(q_width, 1.0)).collect();
    let gates: Vec<Vec<f32>> = (0..LENGTH).map(|_| seeded.values(q_width, 2.0)).collect();
    let rel: Vec<Vec<f32>> = (0..LENGTH).map(|_| seeded.values(rel_width, 1.0)).collect();
    let sinks: Vec<Vec<f32>> = (0..LENGTH).map(|_| seeded.values(heads, 3.0)).collect();
    let keys: Vec<Vec<f32>> = (0..LENGTH).map(|_| seeded.values(kv_width, 1.0)).collect();
    let values: Vec<Vec<f32>> = (0..LENGTH).map(|_| seeded.values(kv_width, 1.5)).collect();
    let (bank_bytes, bank) = bf16(&seeded.values(D_REL * rel_extent, 1.0));
    let q_scale: Vec<f32> = seeded
        .values(q_width, 0.5)
        .iter()
        .map(|v| 1.0 + v)
        .collect();
    let rel_scale: Vec<f32> = seeded
        .values(rel_width, 0.5)
        .iter()
        .map(|v| 1.0 + v)
        .collect();
    let tau_at = |position: usize| match log_scaling {
        Some((floor, alpha)) => {
            let ratio = ((position + 1) as f32 / floor as f32).max(1.0);
            1.0 + alpha * ratio.ln()
        }
        None => 1.0,
    };
    let cache_rows = if window > 0 {
        window + max_chunk - 1
    } else {
        0
    };
    let slots = if window > 0 { cache_rows } else { LENGTH };
    let tensors = RelativeLayer {
        bank: device.upload(&bank_bytes)?,
        rel_extent,
        q_scale: device.upload_f32(&q_scale)?,
        rel_scale: device.upload_f32(&rel_scale)?,
    };
    let cache = RelativeCache {
        keys: device.zeros(slots * kv_width / 2)?,
        values: device.zeros(slots * kv_width / 2)?,
        cache_rows,
    };
    let pass = RelativeRows {
        q: device.zeros(max_chunk * q_width)?,
        gate: device.zeros(max_chunk * q_width)?,
        rel: device.zeros(max_chunk * rel_width)?,
        sink: device.zeros(max_chunk * heads)?,
        attended: device.zeros(max_chunk * q_width / 2)?,
        out: device.zeros(max_chunk * q_width)?,
    };
    let key_rows = device.zeros(max_chunk * kv_width)?;
    let value_rows = device.zeros(max_chunk * kv_width)?;
    let taus = device.zeros(max_chunk)?;
    let host_keys: Vec<Vec<f32>> = keys.iter().map(|key| rounded(key)).collect();
    let host_values: Vec<Vec<f32>> = values.iter().map(|value| rounded(value)).collect();
    let mut failures = 0;
    let (mut worst, mut worst_rounded) = (0.0f64, 0.0f64);
    let mut done = 0;
    let mut chunks = 0;
    let mut cut = CUTS.iter().cycle();
    while done < LENGTH {
        let count = (*cut.next().expect("cycle")).min(LENGTH - done);
        let span = done..done + count;
        device.write(pass.q, &q[span.clone()].concat())?;
        device.write(pass.gate, &gates[span.clone()].concat())?;
        device.write(pass.rel, &rel[span.clone()].concat())?;
        device.write(pass.sink, &sinks[span.clone()].concat())?;
        device.write(key_rows, &keys[span.clone()].concat())?;
        device.write(value_rows, &values[span.clone()].concat())?;
        let row_taus: Vec<f32> = span.clone().map(tau_at).collect();
        device.write(taus, &row_taus)?;
        role.store(&cx, cache, (key_rows, value_rows), (count, done))
            .map_err(|error| error.to_string())?;
        role.attend(
            &cx,
            (tensors, cache),
            pass,
            (count, done, window),
            (1.0, log_scaling.map(|_| taus)),
        )
        .map_err(|error| error.to_string())?;
        let got = device.read(pass.out, count * q_width)?;
        for (row, position) in span.clone().enumerate() {
            let first = if window > 0 {
                (position + 1).saturating_sub(window)
            } else {
                0
            };
            let want = attention(
                &q[position],
                &gates[position],
                &host_keys[first..=position],
                &host_values[first..=position],
                &rel[position],
                &bank,
                &sinks[position],
                &q_scale,
                None,
                &rel_scale,
                &AttentionParams {
                    heads,
                    kv_heads,
                    head_dim: HEAD_DIM,
                    d_rel: D_REL,
                    rel_extent,
                    qk_clip: geometry.qk_clip,
                    rel_clip: geometry.rel_clip,
                    tau: tau_at(position),
                    value_norm: true,
                    eps: f64::from(geometry.eps),
                },
            )?;
            let row_got = &got[row * q_width..][..q_width];
            let off = distance(row_got, &want);
            worst = worst.max(off);
            worst_rounded = worst_rounded.max(distance(row_got, &rounded(&want)));
            if off.is_nan() || off > BAR {
                failures += 1;
                println!(
                    "  heads {heads}/{kv_heads} window {window} row {position}: relative L2 {off:.3e}"
                );
            }
        }
        done += count;
        chunks += 1;
    }
    println!(
        "{GATE}: heads {heads}/{kv_heads}, window {window}, bank {rel_extent}: {chunks} chunks \
         over {LENGTH} rows, worst relative L2 {worst:.3e} (to the host rounded {worst_rounded:.3e})"
    );
    Ok(failures)
}
