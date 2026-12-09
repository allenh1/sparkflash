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

//! The GLM bulk prefill and routed-expert (MoE) images: the block-scaled FP8 dense GEMMs (over
//! the f32 activation and over its dynamic E4M3 codes), the routed-expert plan/MMA/SwiGLU and the
//! skinny BF16 projection against a host reference, the wide BF16 GEMM against the 128-column
//! one, and the bulk indexer scores and the exact projection against the decode step's kernels,
//! on an sm_121a node. The MoE symbols live in their own image
//! (kernels/block_routed_experts_sm121.cu); block_quantise_rows stays in the prefill image.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};
use sparkflash_kernels::images::Image;
use sparkflash_kernels::test_io::{self, download, upload};
use sparkflash_weights::quant;

fn open() -> Option<Cuda> {
    let missing = !Image::Token.available()
        || Image::BlockPrefill.bytes().is_empty()
        || Image::BlockRoutedExperts.bytes().is_empty();
    test_io::cuda_or_skip(missing.then_some("GLM prefill or routed-expert cubin"))
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn values(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.next()).collect()
    }
    fn code(&mut self) -> u8 {
        let code = ((self.next() + 1.0) * 128.0) as u8;
        if code & 0x7F == 0x7F { code - 1 } else { code }
    }
}

fn assert_close(what: &str, host: &[f32], device: &[f32], tolerance: f32) {
    assert_eq!(host.len(), device.len(), "{what}: lengths");
    let scale = host
        .iter()
        .map(|v| v.abs())
        .fold(0.0f32, f32::max)
        .max(1e-3);
    let worst = host
        .iter()
        .zip(device)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "{what}: worst {worst:.3e} scale {scale:.3} relative {:.3e}",
        worst / scale
    );
    assert!(device.iter().all(|v| v.is_finite()), "{what}: non-finite");
    assert!(
        worst / scale < tolerance,
        "{what}: relative {} exceeds {tolerance}",
        worst / scale
    );
}

/// The release's dynamic activation of row-major `x` (rows of whole 128-column blocks): the host's
/// own quantiser, which every device quantiser of such a tile must equal bit for bit.
fn quantised(x: &[f32]) -> (Vec<u8>, Vec<f32>) {
    quant::quantize_activation_fp8_tiles(x, 128).expect("whole 128-wide tiles")
}

/// [quantised]'s codes times their block's scale.
fn dequantised(x: &[f32]) -> Vec<f32> {
    quant::dequantized_activation_fp8_tiles(x, 128).expect("whole 128-wide tiles")
}

/// The E4M3 x E4M3 GEMMs' dynamic shared memory (BLOCK_Q8_SHARED).
const Q8_SHARED: u32 = 68_608;
/// The wide BF16 GEMM's dynamic shared memory (BLOCK_WIDE_SHARED).
const WIDE_SHARED: u32 = 98_304;

fn launch(cuda: &Cuda, name: &'static str, grid: (u32, u32, u32), threads: u32, args: &[u64]) {
    // The routed-expert family has its own image. block_quantise_rows stays in the prefill image
    // because the dense q8 path uses it too.
    let image = if name == "moe_plan" {
        sparkflash_kernels::images::moe_plan_cubin()
    } else if name.starts_with("block_experts_") {
        Image::BlockRoutedExperts.bytes()
    } else if name.starts_with("sparse_mla_heads_")
        || name.starts_with("sparse_mla_attend")
        || name == "sparse_mla_index_scores"
    {
        sparkflash_kernels::images::sparse_mla_cubin()
    } else if name.starts_with("token_sparse_")
        || name.starts_with("token_gemv_tiled_")
        || name == "token_quantise_e4m3_blocks"
    {
        sparkflash_kernels::images::decode_cubin()
    } else {
        Image::BlockPrefill.bytes()
    };
    let loaded = if name.ends_with("_q8_mma") || name.ends_with("_q8_mma_held") {
        cuda.load_named_shared(image, name, Q8_SHARED)
    } else if name.starts_with("block_prefill_bf16_wide") {
        cuda.load_named_shared(image, name, WIDE_SHARED)
    } else {
        cuda.load_named(image, name)
    };
    let (_module, kernel) = loaded.unwrap_or_else(|error| panic!("{name}: {error}"));
    cuda.launch(kernel, grid, (threads, 1, 1), args)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
}

/// The rounding pass's (draft_round's) BF16 of `value`: round to nearest even, NaN kept quiet.
fn bf16_held(value: f32) -> f32 {
    let bits = value.to_bits();
    if value.is_nan() {
        return f32::from_bits((bits | 0x0040_0000) & 0xFFFF_0000);
    }
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
    f32::from_bits(rounded & 0xFFFF_0000)
}

/// Each bulk body's `_held` entry stores its plain entry's sums rounded to BF16, bit for bit: the
/// rounding pass a held projection ran after the tile, folded into the tile's store. Over a
/// partial row tile (200 rows) and two column tiles of the wide body.
#[test]
fn the_held_bulk_bodies_store_their_sums_rounded_to_bf16() {
    let Some(cuda) = open() else { return };
    let (cols, inner, tokens) = (512usize, 512usize, 200usize);
    let mut rng = Lcg(0x686c_6431);
    let x = rng.values(tokens * inner);
    let bf16: Vec<u8> = (0..cols * inner)
        .flat_map(|_| (((rng.next() * 0.05).to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let codes: Vec<u8> = (0..cols * inner).map(|_| rng.code()).collect();
    let scales: Vec<f32> = (0..(cols / 128) * (inner / 128))
        .map(|_| (0.5 + rng.next().abs()) * 1e-3)
        .collect();
    let (x_codes, x_scales) = quantised(&x);
    let w16 = upload::<u8>(&cuda, &bf16);
    let w8 = upload::<u8>(&cuda, &codes);
    let ws = upload::<f32>(&cuda, &scales);
    let a = upload::<f32>(&cuda, &x);
    let q = upload::<u8>(&cuda, &x_codes);
    let qs = upload::<f32>(&cuda, &x_scales);
    let shape = [cols as u64, inner as u64, tokens as u64];
    let wide_grid = ((cols / 256) as u32, tokens.div_ceil(128) as u32, 1);
    let tile_grid = ((cols / 128) as u32, tokens.div_ceil(128) as u32, 1);
    // One row per body: the kernel's name, its grid, and the argument words it takes.
    type Case<'a> = (&'a str, (u32, u32, u32), Vec<u64>);
    let cases: [Case<'_>; 5] = [
        ("block_prefill_bf16_wide", wide_grid, vec![w16.0, a.0]),
        ("block_prefill_bf16_wide_bf16a", wide_grid, vec![w16.0, a.0]),
        (
            "block_prefill_fp8b128_mma",
            tile_grid,
            vec![w8.0, ws.0, a.0],
        ),
        (
            "block_prefill_fp8b128_mma_bf16a",
            tile_grid,
            vec![w8.0, ws.0, a.0],
        ),
        (
            "block_prefill_q8_mma",
            tile_grid,
            vec![w8.0, ws.0, q.0, qs.0],
        ),
    ];
    for (name, grid, inputs) in cases {
        let held_name: &'static str = Box::leak(format!("{name}_held").into_boxed_str());
        let plain = upload::<f32>(&cuda, &vec![f32::NAN; tokens * cols]);
        let held = upload::<f32>(&cuda, &vec![f32::NAN; tokens * cols]);
        for (kernel, out) in [(name, &plain), (held_name, &held)] {
            let mut args = inputs.clone();
            args.push(out.0);
            args.extend(shape);
            launch(&cuda, kernel, grid, 256, &args);
        }
        let plain = download::<f32>(&cuda, &plain, tokens * cols);
        let held = download::<f32>(&cuda, &held, tokens * cols);
        assert!(
            plain.iter().all(|v| v.is_finite()) && plain.iter().any(|v| *v != 0.0),
            "{name}: an output it did not write"
        );
        for (at, (plain, held)) in plain.iter().zip(&held).enumerate() {
            assert_eq!(
                held.to_bits(),
                bf16_held(*plain).to_bits(),
                "{held_name}: row {} output {} is {held} against {plain} rounded",
                at / cols,
                at % cols
            );
        }
    }
}

#[test]
fn the_bulk_fp8_dense_gemm_matches_the_host_block_scaled_linear() {
    let Some(cuda) = open() else { return };
    let (cols, inner, tokens) = (128usize, 256usize, 32usize);
    let mut rng = Lcg(0x676c_6d31);
    let codes: Vec<u8> = (0..cols * inner).map(|_| rng.code()).collect();
    let scales: Vec<f32> = (0..(cols / 128) * (inner / 128))
        .map(|_| (0.5 + rng.next().abs()) * 1e-3)
        .collect();
    let x = rng.values(tokens * inner);
    let weights: Vec<f32> = codes
        .iter()
        .map(|code| quant::f8e4m3_to_f32(*code))
        .collect();
    let mut host = vec![0.0f32; tokens * cols];
    for t in 0..tokens {
        for c in 0..cols {
            let mut sum = 0.0f32;
            for k in 0..inner {
                let scale = scales[(c / 128) * (inner / 128) + k / 128];
                sum += weights[c * inner + k] * scale * x[t * inner + k];
            }
            host[t * cols + c] = sum;
        }
    }
    let w = upload::<u8>(&cuda, &codes);
    let ws = upload::<f32>(&cuda, &scales);
    let a = upload::<f32>(&cuda, &x);
    let out = upload::<f32>(&cuda, &vec![0.0; tokens * cols]);
    launch(
        &cuda,
        "block_prefill_fp8b128_mma",
        (1, 1, 1),
        256,
        &[
            w.0,
            ws.0,
            a.0,
            out.0,
            cols as u64,
            inner as u64,
            tokens as u64,
        ],
    );
    let got = download::<f32>(&cuda, &out, tokens * cols);
    assert_close("bulk fp8 dense", &host, &got, 5e-3);
    // The bf16-activation form drops the split's low half: the same block-scaled sum to the
    // precision a bf16 activation carries, which is finer than the FP8 the model quantises its
    // activations with.
    let out = upload::<f32>(&cuda, &vec![0.0; tokens * cols]);
    launch(
        &cuda,
        "block_prefill_fp8b128_mma_bf16a",
        (1, 1, 1),
        256,
        &[
            w.0,
            ws.0,
            a.0,
            out.0,
            cols as u64,
            inner as u64,
            tokens as u64,
        ],
    );
    let got = download::<f32>(&cuda, &out, tokens * cols);
    assert_close("bulk fp8 dense, bf16 activation", &host, &got, 5e-2);
}

/// The per-head projection groups its weight and scale strides: head h's tile scales start
/// ws_grp_stride *elements* on, not bytes (the byte-addressed tile-scale regression). Two heads make an f32 stride read
/// as four times too far, so heads >= 2 read the wrong tile scale; the test holds head 1 to the
/// host block-scaled linear over its own codes.
///
/// The layout is the host's: kv_b's [head][nope + value][latent] rows, the weight pointer at the
/// first value row, and one f32 scale a 128 x 128 block over the head's key and value blocks.
#[test]
fn the_head_tiled_fp8_projection_strides_its_per_head_scales_as_elements() {
    let Some(cuda) = open() else { return };
    let (heads, nope, value, latent, tokens) = (2usize, 128usize, 128usize, 512usize, 40usize);
    let per_head = nope + value;
    let blocks = latent / 128;
    let mut rng = Lcg(0x676c_6d68);
    // kv_b's codes as the checkpoint stores them, every head whole.
    let codes: Vec<u8> = (0..heads * per_head * latent).map(|_| rng.code()).collect();
    // One f32 tile scale a 128 x 128 block of each head: the key row block (nope rows) then the
    // value row block, each with one scale a K block. The host passes the value block of head 0
    // and an eight-element head stride; a byte stride reads head 1 two elements on instead of
    // eight, which is the wrong tile scale.
    let scales: Vec<f32> = (0..heads * 2 * blocks)
        .map(|index| ((1 + index % 3) as f32 * 0.5 + rng.next().abs()) * 1e-3)
        .collect();
    // The absorbed query as [tokens][heads][latent]; the output as [tokens][heads][value].
    let x = rng.values(tokens * heads * latent);
    let w = upload::<u8>(&cuda, &codes);
    let ws = upload::<f32>(&cuda, &scales);
    let a = upload::<f32>(&cuda, &x);
    let out = upload::<f32>(&cuda, &vec![0.0; tokens * heads * value]);
    launch(
        &cuda,
        "sparse_mla_heads_fp8b128_mma",
        (
            (value / 128) as u32,
            tokens.div_ceil(128) as u32,
            heads as u32,
        ),
        256,
        &[
            // The host points at the first value row of head 0 and strides whole heads.
            w.offset(nope * latent).0,
            ws.offset(4 * (nope / 128) * blocks).0,
            a.0,
            out.0,
            value as u64,
            latent as u64,
            tokens as u64,
            (heads * latent) as u64,
            (heads * value) as u64,
            latent as u64,
            value as u64,
            (per_head * latent) as u64,
            ((per_head / 128) * blocks) as u64,
        ],
    );
    let got = download::<f32>(&cuda, &out, tokens * heads * value);
    let mut host = vec![0.0f32; tokens * heads * value];
    for t in 0..tokens {
        for head in 0..heads {
            let first = head * 2 * blocks + blocks;
            for column in 0..value {
                let row = (head * per_head + nope + column) * latent;
                let mut sum = 0.0f32;
                for k in 0..latent {
                    sum += quant::f8e4m3_to_f32(codes[row + k])
                        * scales[first + (column / 128) * blocks + k / 128]
                        * x[(t * heads + head) * latent + k];
                }
                host[(t * heads + head) * value + column] = sum;
            }
        }
    }
    assert_close("head-tiled fp8 projection", &host, &got, 5e-3);
}

#[test]
fn the_bulk_q8_gemm_matches_the_host_dynamic_activation_linear() {
    let Some(cuda) = open() else { return };
    // Three K blocks (an odd count of 128-column folds), two column tiles and a partial row tile.
    let (cols, inner, tokens) = (256usize, 384usize, 200usize);
    let mut rng = Lcg(0x676c_6d33);
    let codes: Vec<u8> = (0..cols * inner).map(|_| rng.code()).collect();
    let scales: Vec<f32> = (0..(cols / 128) * (inner / 128))
        .map(|_| (0.5 + rng.next().abs()) * 1e-3)
        .collect();
    let mut x = rng.values(tokens * inner);
    // A zero block quantises to zero codes under a zero scale.
    x[..128].fill(0.0);
    let (x_codes, x_scales) = quantised(&x);
    let input = upload::<f32>(&cuda, &x);
    let q = upload::<u8>(&cuda, &vec![0u8; tokens * inner]);
    let qs = upload::<f32>(&cuda, &vec![1.0; tokens * inner / 128]);
    launch(
        &cuda,
        "block_quantise_rows",
        ((tokens * inner / 128 * 32).div_ceil(256) as u32, 1, 1),
        256,
        &[input.0, q.0, qs.0, tokens as u64, inner as u64],
    );
    assert_eq!(
        download::<u8>(&cuda, &q, tokens * inner),
        x_codes,
        "the device's codes are the host's"
    );
    let got_scales = download::<f32>(&cuda, &qs, tokens * inner / 128);
    assert!(
        got_scales
            .iter()
            .zip(&x_scales)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the device's scales are the host's"
    );
    let x = dequantised(&x);
    let mut host = vec![0.0f32; tokens * cols];
    for t in 0..tokens {
        for c in 0..cols {
            let mut sum = 0.0f64;
            for k in 0..inner {
                let scale = scales[(c / 128) * (inner / 128) + k / 128];
                sum += f64::from(quant::f8e4m3_to_f32(codes[c * inner + k]) * scale)
                    * f64::from(x[t * inner + k]);
            }
            host[t * cols + c] = sum as f32;
        }
    }
    let w = upload::<u8>(&cuda, &codes);
    let ws = upload::<f32>(&cuda, &scales);
    let out = upload::<f32>(&cuda, &vec![f32::NAN; tokens * cols]);
    launch(
        &cuda,
        "block_prefill_q8_mma",
        ((cols / 128) as u32, tokens.div_ceil(128) as u32, 1),
        256,
        &[
            w.0,
            ws.0,
            q.0,
            qs.0,
            out.0,
            cols as u64,
            inner as u64,
            tokens as u64,
        ],
    );
    let got = download::<f32>(&cuda, &out, tokens * cols);
    assert_close("bulk q8 dense", &host, &got, 1e-5);
}

#[test]
fn the_skinny_bf16_projection_matches_the_host() {
    let Some(cuda) = open() else { return };
    // An odd row count (a warp's second row past the end) and columns past the last whole
    // 256-column round.
    let (rows, columns) = (37usize, 1032usize);
    let mut rng = Lcg(0x676c_6d34);
    let x = rng.values(rows * columns);
    let input = upload::<f32>(&cuda, &x);
    for outs in [24usize, 16, 5, 32] {
        let weights: Vec<u16> = (0..outs * columns)
            .map(|_| (rng.next().to_bits() >> 16) as u16)
            .collect();
        let widened = |i: usize| f32::from_bits(u32::from(weights[i]) << 16);
        let mut host = vec![0.0f32; rows * outs];
        for r in 0..rows {
            for j in 0..outs {
                let sum: f64 = (0..columns)
                    .map(|k| f64::from(widened(j * columns + k)) * f64::from(x[r * columns + k]))
                    .sum();
                host[r * outs + j] = sum as f32;
            }
        }
        let w = upload::<u8>(
            &cuda,
            &weights
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let out = upload::<f32>(&cuda, &vec![f32::NAN; rows * outs]);
        let name = match outs.div_ceil(8) {
            1 => "block_prefill_skinny_bf16_1",
            2 => "block_prefill_skinny_bf16_2",
            3 => "block_prefill_skinny_bf16_3",
            _ => "block_prefill_skinny_bf16_4",
        };
        let held = upload::<f32>(&cuda, &vec![f32::NAN; rows * outs]);
        for (out, round) in [(&out, 0u64), (&held, 1)] {
            launch(
                &cuda,
                name,
                (rows.div_ceil(16) as u32, 1, 1),
                256,
                &[
                    w.0,
                    input.0,
                    out.0,
                    outs as u64,
                    columns as u64,
                    rows as u64,
                    round,
                ],
            );
        }
        let got = download::<f32>(&cuda, &out, rows * outs);
        assert_close(&format!("skinny bf16, {outs} outputs"), &host, &got, 1e-5);
        // Held, each sum is the rounding pass's BF16 of the same sum.
        for (at, held) in download::<f32>(&cuda, &held, rows * outs)
            .iter()
            .enumerate()
        {
            assert_eq!(
                held.to_bits(),
                bf16_held(got[at]).to_bits(),
                "skinny bf16, {outs} outputs, held: value {at}"
            );
        }
        // And the kernel's own chain to the bit: lane l's fmaf over its eight columns of each
        // 256-column round in column order from 0.0, then the xor butterfly, output j from lane j.
        for r in 0..rows {
            for j in 0..outs {
                let mut lanes = [0.0f32; 32];
                for (l, sum) in lanes.iter_mut().enumerate() {
                    for k in (l * 8..columns).step_by(256) {
                        for c in k..k + 8 {
                            *sum = widened(j * columns + c).mul_add(x[r * columns + c], *sum);
                        }
                    }
                }
                for offset in [16, 8, 4, 2, 1] {
                    let before = lanes;
                    for (l, sum) in lanes.iter_mut().enumerate() {
                        *sum = before[l] + before[l ^ offset];
                    }
                }
                assert_eq!(
                    got[r * outs + j].to_bits(),
                    lanes[j].to_bits(),
                    "skinny bf16, {outs} outputs: row {r} output {j} is not the lane chain"
                );
            }
        }
    }
}

#[test]
fn the_bulk_routed_experts_match_the_host_swiglu_and_down() {
    // 150 rows of two picks: each expert's 150 slots are a whole 128-row item and a partial
    // one, so the plan splits an expert and the MMA skips a partial item's empty row tiles.
    let picks: Vec<[u32; 2]> = (0..150)
        .map(|t| if t % 3 == 0 { [1, 0] } else { [0, 1] })
        .collect();
    routed_experts(2, 128, 128, &picks, false);
    routed_experts(2, 128, 128, &picks, true);
}

#[test]
fn the_bulk_routed_experts_hold_a_skewed_chunk() {
    // Expert 0 takes every row (two items, one partial past 64 rows) and experts 1 and 2 split
    // the second pick, over two FP8 blocks of K and several column tiles.
    let picks: Vec<[u32; 2]> = (0..200).map(|t| [0, 1 + (t % 2) as u32]).collect();
    routed_experts(3, 256, 256, &picks, false);
    routed_experts(3, 256, 256, &picks, true);
}

/// The plan, gate/up GEMM, SwiGLU and down GEMM of `picks` (a row's two experts) against the
/// host's slot-by-slot SwiGLU and down projection; with `q8`, over the release's dynamic
/// activations (the input rows and the activated slots quantised as the decode GEMV does).
fn routed_experts(experts: usize, hidden: usize, width: usize, picks: &[[u32; 2]], q8: bool) {
    let Some(cuda) = open() else { return };
    let (rows, topk) = (picks.len(), 2usize);
    let limit = 10.0f32;
    let mut rng = Lcg(0x676c_6d32);
    let x = rng.values(rows * hidden);
    let route: Vec<f32> = (0..rows * topk).map(|_| 0.5 + rng.next().abs()).collect();
    let mut gate_up_codes = Vec::new();
    let mut gate_up_scales = Vec::new();
    let mut down_codes = Vec::new();
    let mut down_scales = Vec::new();
    for _ in 0..experts {
        gate_up_codes.extend((0..2 * width * hidden).map(|_| rng.code()));
        gate_up_scales.extend(
            (0..(2 * width / 128) * (hidden / 128)).map(|_| (0.5 + rng.next().abs()) * 1e-3),
        );
        down_codes.extend((0..hidden * width).map(|_| rng.code()));
        down_scales
            .extend((0..(hidden / 128) * (width / 128)).map(|_| (0.5 + rng.next().abs()) * 1e-3));
    }
    // Host reference, slot by slot.
    let f8 = |code: u8| quant::f8e4m3_to_f32(code);
    let gu = |e: usize, r: usize, k: usize| {
        f8(gate_up_codes[e * 2 * width * hidden + r * hidden + k])
            * gate_up_scales
                [e * (2 * width / 128) * (hidden / 128) + (r / 128) * (hidden / 128) + k / 128]
    };
    let dn = |e: usize, r: usize, k: usize| {
        f8(down_codes[e * hidden * width + r * width + k])
            * down_scales[e * (hidden / 128) * (width / 128) + (r / 128) * (width / 128) + k / 128]
    };
    let mut expected = vec![0.0f32; rows * topk * hidden];
    let x_host = if q8 { dequantised(&x) } else { x.clone() };
    for token in 0..rows {
        let x = &x_host;
        let mut act = vec![0.0f32; width];
        for (slot, &pick) in picks[token].iter().enumerate() {
            let e = pick as usize;
            for (column, value) in act.iter_mut().enumerate() {
                let mut gate = 0.0f32;
                let mut up = 0.0f32;
                for k in 0..hidden {
                    gate += gu(e, column, k) * x[token * hidden + k];
                    up += gu(e, width + column, k) * x[token * hidden + k];
                }
                let gate = gate.min(limit);
                let up = up.clamp(-limit, limit);
                *value = gate / (1.0 + (-gate).exp()) * up;
            }
            if q8 {
                act = dequantised(&act);
            }
            let at = token * topk + slot;
            for (c, out) in expected[at * hidden..(at + 1) * hidden]
                .iter_mut()
                .enumerate()
            {
                let mut sum = 0.0f32;
                for (k, value) in act.iter().enumerate() {
                    sum += dn(e, c, k) * value;
                }
                *out = sum * route[at];
            }
        }
    }
    // The device buffers.
    let mut gu_tables = Vec::new();
    let mut dn_tables = Vec::new();
    let mut keep = Vec::new();
    for e in 0..experts {
        let gw = upload::<u8>(
            &cuda,
            &gate_up_codes[e * 2 * width * hidden..(e + 1) * 2 * width * hidden],
        );
        let gs = upload::<f32>(
            &cuda,
            &gate_up_scales[e * (2 * width / 128) * (hidden / 128)
                ..(e + 1) * (2 * width / 128) * (hidden / 128)],
        );
        let dw = upload::<u8>(
            &cuda,
            &down_codes[e * hidden * width..(e + 1) * hidden * width],
        );
        let ds = upload::<f32>(
            &cuda,
            &down_scales
                [e * (hidden / 128) * (width / 128)..(e + 1) * (hidden / 128) * (width / 128)],
        );
        gu_tables.extend([gw.0.to_le_bytes(), gs.0.to_le_bytes()].concat());
        dn_tables.extend([dw.0.to_le_bytes(), ds.0.to_le_bytes()].concat());
        keep.extend([gw, gs, dw, ds]);
    }
    let gu_table = upload::<u8>(&cuda, &gu_tables);
    let dn_table = upload::<u8>(&cuda, &dn_tables);
    let indices: Vec<i32> = picks.iter().flatten().map(|v| *v as i32).collect();
    let indices = upload::<u8>(
        &cuda,
        &indices
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    // block_prefill_sm121.cu's GLM_MOE_ROWS: one expert's slots a 128-row item.
    let item_rows = 128usize;
    let max_items = (rows * topk).div_ceil(item_rows) + experts.min(rows * topk) + 1;
    let moe_rows = max_items * item_rows;
    let slot_of = upload::<f32>(&cuda, &vec![0.0; moe_rows]); // overwritten with ints by the plan
    let items = upload::<u8>(&cuda, &vec![0u8; max_items * 16]);
    let item_count = upload::<u8>(&cuda, &[0u8; 4]);
    let input = upload::<f32>(&cuda, &x);
    let gate_up = upload::<f32>(&cuda, &vec![0.0; moe_rows * 2 * width]);
    let activated = upload::<f32>(&cuda, &vec![0.0; moe_rows * width]);
    let route_dev = upload::<f32>(&cuda, &route);
    let out = upload::<f32>(&cuda, &vec![0.0; rows * topk * hidden]);
    // The shared plan (kernels/moe_plan_sm121.cu) writes `sorted` and the item list; the MMA
    // bodies read an item's slots from `sorted` at the item's first rank.
    launch(
        &cuda,
        "moe_plan",
        (1, 1, 1),
        1024,
        &[
            indices.0,
            slot_of.0,
            items.0,
            item_count.0,
            0,
            (rows * topk) as u64,
            experts as u64,
            topk as u64,
            item_rows as u64,
            max_items as u64,
            0,
            2,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
    );
    let plan_count = download::<i32>(&cuda, &item_count, 1)[0].max(0) as usize;
    let plan_items = download::<i32>(&cuda, &items, max_items * 4);
    let plan_slots = download::<i32>(&cuda, &slot_of, moe_rows);
    let want_items: usize = (0..experts)
        .map(|e| {
            picks
                .iter()
                .flatten()
                .filter(|v| **v as usize == e)
                .count()
                .div_ceil(item_rows)
        })
        .sum();
    assert_eq!(plan_count, want_items, "plan item count");
    for item in 0..plan_count {
        let expert = plan_items[item * 4] as usize;
        let count = plan_items[item * 4 + 2] as usize;
        assert!(
            (1..=item_rows).contains(&count),
            "plan item {item} holds {count} slots"
        );
        let first = plan_items[item * 4 + 1] as usize;
        for k in 0..count {
            let slot = plan_slots[first + k] as usize;
            assert_eq!(
                picks[slot / topk][slot % topk] as usize,
                expert,
                "slot {slot}"
            );
        }
    }
    for item in plan_count..max_items {
        assert_eq!(
            plan_items[item * 4 + 2],
            0,
            "unused item {item} runs nothing"
        );
    }
    if q8 {
        let codes = upload::<u8>(&cuda, &vec![0u8; rows * hidden]);
        let scales = upload::<f32>(&cuda, &vec![0.0; rows * hidden / 128]);
        let act_codes = upload::<u8>(&cuda, &vec![0u8; moe_rows * width]);
        let act_scales = upload::<f32>(&cuda, &vec![0.0; moe_rows * width / 128]);
        launch(
            &cuda,
            "block_quantise_rows",
            ((rows * hidden / 128 * 32).div_ceil(256) as u32, 1, 1),
            256,
            &[input.0, codes.0, scales.0, rows as u64, hidden as u64],
        );
        launch(
            &cuda,
            "block_experts_q8_mma",
            ((2 * width).div_ceil(128) as u32, 1, max_items as u32),
            256,
            &[
                gu_table.0,
                items.0,
                codes.0,
                scales.0,
                gate_up.0,
                (2 * width) as u64,
                hidden as u64,
                slot_of.0,
                topk as u64,
                0,
            ],
        );
        launch(
            &cuda,
            "block_experts_swiglu_q8",
            ((moe_rows * width / 128 * 32).div_ceil(256) as u32, 1, 1),
            256,
            &[
                gate_up.0,
                width as u64,
                moe_rows as u64,
                u64::from(limit.to_bits()),
                act_codes.0,
                act_scales.0,
            ],
        );
        launch(
            &cuda,
            "block_experts_q8_mma",
            (hidden.div_ceil(128) as u32, 1, max_items as u32),
            256,
            &[
                dn_table.0,
                items.0,
                act_codes.0,
                act_scales.0,
                out.0,
                hidden as u64,
                width as u64,
                slot_of.0,
                topk as u64,
                route_dev.0,
            ],
        );
        let got = download::<f32>(&cuda, &out, rows * topk * hidden);
        // A device gate/up sum a rounding away from the host's can land its activation on the
        // neighbouring code, so the down projection's tolerance is the FP8 step's, not f32's.
        assert_close("bulk routed experts, q8", &expected, &got, 5e-3);
        return;
    }
    launch(
        &cuda,
        "block_experts_fp8b128_mma",
        ((2 * width).div_ceil(128) as u32, 1, max_items as u32),
        256,
        &[
            gu_table.0,
            items.0,
            input.0,
            gate_up.0,
            (2 * width) as u64,
            hidden as u64,
            slot_of.0,
            topk as u64,
            0,
        ],
    );
    launch(
        &cuda,
        "block_experts_swiglu",
        ((moe_rows * width).div_ceil(256) as u32, 1, 1),
        256,
        &[
            gate_up.0,
            width as u64,
            moe_rows as u64,
            u64::from(limit.to_bits()),
            activated.0,
        ],
    );
    launch(
        &cuda,
        "block_experts_fp8b128_mma",
        (hidden.div_ceil(128) as u32, 1, max_items as u32),
        256,
        &[
            dn_table.0,
            items.0,
            activated.0,
            out.0,
            hidden as u64,
            width as u64,
            slot_of.0,
            topk as u64,
            route_dev.0,
        ],
    );
    let got = download::<f32>(&cuda, &out, rows * topk * hidden);
    assert_close("bulk routed experts", &expected, &got, 5e-3);
}

#[test]
fn the_bulk_swiglu_reads_gate_and_up_halves() {
    let Some(cuda) = open() else { return };
    let width = 4usize;
    let gate = [1.0f32, -2.0, 3.0, -4.0];
    let up = [5.0f32, 6.0, -7.0, -8.0];
    let mut source = Vec::new();
    source.extend_from_slice(&gate);
    source.extend_from_slice(&up);
    let input = upload::<f32>(&cuda, &source);
    let out = upload::<f32>(&cuda, &vec![0.0; width]);
    launch(
        &cuda,
        "block_experts_swiglu",
        (1, 1, 1),
        256,
        &[
            input.0,
            width as u64,
            1,
            u64::from(10.0f32.to_bits()),
            out.0,
        ],
    );
    let got = download::<f32>(&cuda, &out, width);
    let want: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    assert_close("bulk swiglu", &want, &got, 1e-5);
}

/// `value` rounded to the nearest BF16 (ties to even) and widened back, as `__float2bfloat16_rn`
/// rounds a finite value.
fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

/// The decode step's index score of one row against one pool, as token_sparse_index_scores computes
/// it: lane l's fmaf chain over channels l, l + 32, l + 64, l + 96 from 0.0, token_warp_sum's
/// shuffle-down fold (lane 0's value), and the head-ordered sum of w_h max(dot * score_scale, 0).
fn decode_index_score(
    query: &[f32],
    weights: &[f32],
    key: &[f32],
    score_scale: f32,
    head_scale: f32,
) -> f32 {
    let mut score = 0.0f32;
    for head in 0..32 {
        let q = &query[head * 128..head * 128 + 128];
        let mut lanes = [0.0f32; 32];
        for (l, part) in lanes.iter_mut().enumerate() {
            for step in 0..4 {
                *part = q[l + 32 * step].mul_add(key[l + 32 * step], *part);
            }
        }
        for offset in [16, 8, 4, 2, 1] {
            let before = lanes;
            for (l, part) in lanes.iter_mut().enumerate().take(32 - offset) {
                *part = before[l] + before[l + offset];
            }
        }
        let weight = (weights[head] * head_scale) * 1.0;
        score += weight * (lanes[0] * score_scale).max(0.0);
    }
    score
}

#[test]
fn the_bulk_index_scores_are_the_decode_kernels_bit_for_bit() {
    let Some(cuda) = open() else { return };
    if sparkflash_kernels::images::sparse_mla_cubin().is_empty()
        || sparkflash_kernels::images::decode_cubin().is_empty()
    {
        eprintln!("skipped: this build embeds no GLM attention or decode cubin");
        return;
    }
    let (heads, dim, pool) = (32usize, 128usize, 4usize);
    let score_scale = 1.0 / (dim as f32).sqrt();
    let head_scale = 1.0 / (heads as f32).sqrt();
    let mut rng = Lcg(0x676c_6978);
    // A first chunk (the triangle, a partial row tile), a run starting off a pool boundary over
    // a partial pool tile, and a short run behind a long context; each on f32 inputs and on the
    // BF16 values a stated stack's projections return (`stated`).
    for (position, rows, stated) in [
        (0usize, 77usize, 0u64),
        (4093, 300, 0),
        (1000, 33, 0),
        (0, 77, 1),
        (4093, 300, 1),
        (1000, 33, 1),
    ] {
        let pools = (position + rows) / pool;
        // Past the last pool, keys the kernels must not read into a score.
        let mut keys = rng.values((pools + 70) * dim);
        let mut query = rng.values(rows * heads * dim);
        let weights = rng.values(rows * heads);
        // Signed zeros, whose sums the chain order decides.
        for (i, value) in query.iter_mut().enumerate().step_by(97) {
            *value = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
        for value in keys.iter_mut().step_by(89) {
            *value = -0.0;
        }
        let score_stride = pools + 70;
        let sentinel = f32::from_bits(0x7FC0_1234);
        let (q, w, k) = (
            upload::<f32>(&cuda, &query),
            upload::<f32>(&cuda, &weights),
            upload::<f32>(&cuda, &keys),
        );
        let decode = upload::<f32>(&cuda, &vec![sentinel; rows * score_stride]);
        let bulk = upload::<f32>(&cuda, &vec![sentinel; rows * score_stride]);
        launch(
            &cuda,
            "token_sparse_index_scores",
            (pools.div_ceil(64).max(1) as u32, rows as u32, 1),
            256,
            &[
                q.0,
                w.0,
                k.0,
                decode.0,
                position as u64,
                heads as u64,
                dim as u64,
                pool as u64,
                u64::from(score_scale.to_bits()),
                u64::from(head_scale.to_bits()),
                score_stride as u64,
                stated,
            ],
        );
        launch(
            &cuda,
            "sparse_mla_index_scores",
            (
                pools.div_ceil(64).max(1) as u32,
                rows.div_ceil(32) as u32,
                1,
            ),
            128,
            &[
                q.0,
                w.0,
                k.0,
                bulk.0,
                position as u64,
                pool as u64,
                u64::from(score_scale.to_bits()),
                u64::from(head_scale.to_bits()),
                score_stride as u64,
                rows as u64,
                stated,
            ],
        );
        let expected = download::<f32>(&cuda, &decode, rows * score_stride);
        let got = download::<f32>(&cuda, &bulk, rows * score_stride);
        for row in 0..rows {
            let own = (position + row + 1) / pool;
            for p in 0..score_stride {
                let at = row * score_stride + p;
                assert_eq!(
                    got[at].to_bits(),
                    expected[at].to_bits(),
                    "position {position} stated {stated}: row {row} pool {p} (of {own}) is {} against {}",
                    got[at],
                    expected[at]
                );
                if p >= own {
                    assert_eq!(
                        got[at].to_bits(),
                        sentinel.to_bits(),
                        "row {row} wrote pool {p}"
                    );
                }
            }
            // And the decode kernel's own order, on a sample of the row's pools. A stated stack's
            // query and head weights are the BF16 values its projections return, which both
            // kernels round to before they score.
            let held = |values: &[f32]| -> Vec<f32> {
                values
                    .iter()
                    .map(|&value| {
                        if stated == 1 {
                            bf16_round(value)
                        } else {
                            value
                        }
                    })
                    .collect()
            };
            let row_query = held(&query[row * heads * dim..(row + 1) * heads * dim]);
            let row_weights = held(&weights[row * heads..(row + 1) * heads]);
            for p in (row % 7..own).step_by(53) {
                let host = decode_index_score(
                    &row_query,
                    &row_weights,
                    &keys[p * dim..(p + 1) * dim],
                    score_scale,
                    head_scale,
                );
                assert_eq!(
                    got[row * score_stride + p].to_bits(),
                    host.to_bits(),
                    "position {position} stated {stated}: row {row} pool {p} is not the decode order"
                );
            }
        }
    }
}

#[test]
fn the_wide_bf16_gemm_is_the_128_column_tiles_bit_for_bit() {
    let Some(cuda) = open() else { return };
    // Whole and partial 256-column tiles (a 128-column remainder, a 96-column part), partial row
    // tiles and a 17-row chunk, each with the split activation and its head alone.
    let mut rng = Lcg(0x7769_6465);
    for (rows, outs, columns) in [
        (300usize, 384usize, 512usize),
        (130, 96, 256),
        (17, 2048, 128),
        (513, 640, 1024),
    ] {
        // Rows spanning magnitudes, so the remainder is often far below the head, and signed
        // zeros among them.
        let mut x: Vec<f32> = (0..rows * columns)
            .map(|i| rng.next() * f32::powi(2.0, (i / columns % 41) as i32 - 20))
            .collect();
        for (i, value) in x.iter_mut().enumerate().step_by(97) {
            *value = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
        let weights: Vec<u16> = (0..outs * columns)
            .map(|_| ((rng.next() * 0.05).to_bits() >> 16) as u16)
            .collect();
        let w = upload::<u8>(
            &cuda,
            &weights
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let input = upload::<f32>(&cuda, &x);
        let sentinel = f32::from_bits(0x7FC0_4321);
        for (narrow, wide) in [
            ("block_prefill_bf16_mma", "block_prefill_bf16_wide"),
            (
                "block_prefill_bf16_mma_bf16a",
                "block_prefill_bf16_wide_bf16a",
            ),
        ] {
            // A row past the last, which neither kernel may write.
            let expected = upload::<f32>(&cuda, &vec![sentinel; (rows + 1) * outs]);
            let got = upload::<f32>(&cuda, &vec![sentinel; (rows + 1) * outs]);
            let args = |out: &Deviceptr| {
                [
                    w.0,
                    input.0,
                    out.0,
                    outs as u64,
                    columns as u64,
                    rows as u64,
                ]
            };
            launch(
                &cuda,
                narrow,
                (outs.div_ceil(128) as u32, rows.div_ceil(128) as u32, 1),
                256,
                &args(&expected),
            );
            launch(
                &cuda,
                wide,
                (outs.div_ceil(256) as u32, rows.div_ceil(128) as u32, 1),
                256,
                &args(&got),
            );
            let expected = download::<f32>(&cuda, &expected, (rows + 1) * outs);
            let got = download::<f32>(&cuda, &got, (rows + 1) * outs);
            assert!(
                expected[..rows * outs]
                    .iter()
                    .any(|v| *v != 0.0 && v.is_finite()),
                "{narrow} {rows} x {outs} x {columns}: no output"
            );
            for (at, (got, expected)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "{wide} {rows} x {outs} x {columns}: row {} output {} is {got} against \
                     {expected}",
                    at / outs,
                    at % outs
                );
            }
        }
    }
}

/// On rows whose every value is a BF16 already (a typed stream's activations), the split body's
/// low plane is zero and its second chain adds exact zeros: the one-plane `_bf16a` bodies give
/// the split bodies' bits, plain and held. Signed zeros among the rows, partial row and
/// column tiles.
#[test]
fn the_one_plane_bodies_are_the_split_bits_on_bf16_rows() {
    let Some(cuda) = open() else { return };
    let mut rng = Lcg(0x6266_3161);
    for (rows, outs, columns) in [
        (300usize, 512usize, 512usize),
        (17, 768, 2048),
        (513, 256, 1024),
    ] {
        let mut x: Vec<f32> = (0..rows * columns)
            .map(|i| bf16_held(rng.next() * f32::powi(2.0, (i / columns % 17) as i32 - 8)))
            .collect();
        for (i, value) in x.iter_mut().enumerate().step_by(89) {
            *value = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
        let weights: Vec<u8> = (0..outs * columns)
            .flat_map(|_| (((rng.next() * 0.05).to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let w = upload::<u8>(&cuda, &weights);
        let input = upload::<f32>(&cuda, &x);
        let grid = (outs.div_ceil(256) as u32, rows.div_ceil(128) as u32, 1);
        for held in ["", "_held"] {
            let run = |name: String| {
                let name: &'static str = Box::leak(name.into_boxed_str());
                let out = upload::<f32>(&cuda, &vec![f32::NAN; rows * outs]);
                let args = [
                    w.0,
                    input.0,
                    out.0,
                    outs as u64,
                    columns as u64,
                    rows as u64,
                ];
                launch(&cuda, name, grid, 256, &args);
                download::<f32>(&cuda, &out, rows * outs)
            };
            let split = run(format!("block_prefill_bf16_wide{held}"));
            let one = run(format!("block_prefill_bf16_wide_bf16a{held}"));
            assert!(
                split.iter().all(|v| v.is_finite()) && split.iter().any(|v| *v != 0.0),
                "{rows} x {outs} x {columns}{held}: an output the split body did not write"
            );
            for (at, (one, split)) in one.iter().zip(&split).enumerate() {
                assert_eq!(
                    one.to_bits(),
                    split.to_bits(),
                    "{rows} x {outs} x {columns}{held}: row {} output {} is {one} against the \
                     split's {split}",
                    at / outs,
                    at % outs
                );
            }
        }
    }
}

#[test]
fn the_exact_projection_is_the_tiled_gemvs_bit_for_bit() {
    let Some(cuda) = open() else { return };
    if sparkflash_kernels::images::decode_cubin().is_empty() {
        eprintln!("skipped: this build embeds no GLM decode cubin");
        return;
    }
    use sparkflash_ops::gemv::{TILED_GEMV_ROUND, tiled_gemv_splits};
    // The router's shape, a partial output tile over four rounds, and one round (no split sum),
    // each at the tiled GEMV's own split count (one round a split); then shapes it splits fewer
    // ways (eight of 16 rounds, three of 24) and the router's over one split, three, and five
    // (the last of which holds no round). 600 rows run the tiled GEMV as a 512-row group and a
    // partial one, as gemv_chunked does.
    let rows = 600usize;
    let mut rng = Lcg(0x676c_6578);
    for (outs, columns, splits) in [
        (288usize, 4096usize, None),
        (40, 1024, None),
        (32, 256, None),
        (512, 4096, None),
        (2048, 6144, None),
        (288, 4096, Some(1usize)),
        (288, 4096, Some(3)),
        (288, 4096, Some(5)),
    ] {
        let tiles = outs.div_ceil(32);
        let rounds = columns / TILED_GEMV_ROUND;
        let splits = splits.unwrap_or_else(|| tiled_gemv_splits(tiles, columns));
        let share = rounds.div_ceil(splits);
        let mut x = rng.values(rows * columns);
        for (i, value) in x.iter_mut().enumerate().step_by(101) {
            *value = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
        let mut weights: Vec<u16> = (0..outs * columns)
            .map(|_| (rng.next().to_bits() >> 16) as u16)
            .collect();
        for value in weights.iter_mut().step_by(83) {
            *value = 0x8000;
        }
        let widened = |i: usize| f32::from_bits(u32::from(weights[i]) << 16);
        let w = upload::<u8>(
            &cuda,
            &weights
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let input = upload::<f32>(&cuda, &x);
        let sentinel = f32::from_bits(0x7FC0_1234);
        // A row past the last, which neither kernel may write.
        let tiled = upload::<f32>(&cuda, &vec![sentinel; (rows + 1) * outs]);
        let exact = upload::<f32>(&cuda, &vec![sentinel; (rows + 1) * outs]);
        let groups = 64usize;
        let mut total = 0;
        let partials = cuda
            .alloc(groups * rounds * 8 * tiles * 32 * 4, &mut total)
            .expect("alloc");
        let counters = upload::<u8>(&cuda, &vec![0u8; groups * tiles * 4]);
        for done in (0..rows).step_by(512) {
            let count = 512.min(rows - done);
            launch(
                &cuda,
                "token_gemv_tiled_bf16_parts",
                (tiles as u32, splits as u32, count.div_ceil(8) as u32),
                256,
                &[
                    w.0,
                    input.0 + (done * columns * 4) as u64,
                    tiled.0 + (done * outs * 4) as u64,
                    outs as u64,
                    columns as u64,
                    count as u64,
                    partials.0,
                    counters.0,
                    outs as u64,
                    outs as u64,
                    outs as u64,
                ],
            );
        }
        launch(
            &cuda,
            "block_prefill_exact_bf16",
            (tiles as u32, rows.div_ceil(32) as u32, 1),
            128,
            &[
                w.0,
                input.0,
                exact.0,
                outs as u64,
                columns as u64,
                rows as u64,
                splits as u64,
                0,
            ],
        );
        let held = upload::<f32>(&cuda, &vec![sentinel; (rows + 1) * outs]);
        launch(
            &cuda,
            "block_prefill_exact_bf16",
            (tiles as u32, rows.div_ceil(32) as u32, 1),
            128,
            &[
                w.0,
                input.0,
                held.0,
                outs as u64,
                columns as u64,
                rows as u64,
                splits as u64,
                1,
            ],
        );
        let held = download::<f32>(&cuda, &held, (rows + 1) * outs);
        let expected = download::<f32>(&cuda, &tiled, (rows + 1) * outs);
        let got = download::<f32>(&cuda, &exact, (rows + 1) * outs);
        for (at, (got, expected)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "{outs} x {columns} over {splits} splits: row {} output {} is {got} against \
                 {expected}",
                at / outs,
                at % outs
            );
        }
        assert!(
            got[rows * outs..]
                .iter()
                .chain(&held[rows * outs..])
                .all(|v| v.to_bits() == sentinel.to_bits()),
            "{outs} x {columns}: a write past the last row"
        );
        for (at, held) in held[..rows * outs].iter().enumerate() {
            assert_eq!(
                held.to_bits(),
                bf16_held(got[at]).to_bits(),
                "{outs} x {columns} over {splits} splits, held: value {at}"
            );
        }
        // And the tiled GEMV's own chain on a sample: lane l's fmaf over its eight columns of
        // each of a split's rounds from 0.0, the xor butterfly, and the splits' partials added in
        // order from 0.0.
        for at in (0..rows * outs).step_by(173) {
            let (r, j) = (at / outs, at % outs);
            let mut sum = 0.0f32;
            for split in 0..splits {
                let mut lanes = [0.0f32; 32];
                for round in split * share..rounds.min((split + 1) * share) {
                    for (l, lane) in lanes.iter_mut().enumerate() {
                        for c in round * 256 + l * 8..round * 256 + l * 8 + 8 {
                            *lane = widened(j * columns + c).mul_add(x[r * columns + c], *lane);
                        }
                    }
                }
                for offset in [16, 8, 4, 2, 1] {
                    let before = lanes;
                    for (l, lane) in lanes.iter_mut().enumerate() {
                        *lane = before[l] + before[l ^ offset];
                    }
                }
                sum = if splits > 1 { sum + lanes[0] } else { lanes[0] };
            }
            assert_eq!(
                got[at].to_bits(),
                sum.to_bits(),
                "{outs} x {columns} over {splits} splits: row {r} output {j} is not the tiled \
                 chain"
            );
        }
    }
}

/// The packed form's tiled GEMV (token_gemv_tiled_packed_parts) gives the BF16 one's bits over
/// every walk shape the layout holds - whole quads, a pair, single chunks, a pair then a single -
/// with escapes (zeros and weights far under their neighbours), one split and many, four parts,
/// and one to sixteen rows.
#[test]
fn the_packed_tiled_gemv_is_the_bf16_ones_bits() {
    use sparkflash_ops::gemv::tiled_gemv_splits;
    use sparkflash_ops::packed::{Form, Kernels, PackedSet, Placement};
    let Some(cuda) = open() else { return };
    let kernels = Kernels::load(&cuda).expect("packed kernels");
    let bf16 = |value: f32| (value.to_bits() >> 16) as u16;
    for (outs, columns) in [
        (300, 4096),
        (64, 2560),
        (40, 1536),
        (33, 256),
        (50, 1792),
        (96, 7424),
    ] {
        let mut lcg = Lcg((outs * 31 + columns) as u64);
        let words: Vec<u16> = (0..outs * columns)
            .map(|i| match (i % 97, i % 89) {
                (0, _) => 0,
                (_, 0) => bf16(lcg.next() * 1e-7),
                _ => bf16(lcg.next()),
            })
            .collect();
        let w = upload::<u16>(&cuda, &words);
        let mut set = PackedSet::new(Form::Packed, Placement::Beside).tiled();
        set.pack(&cuda, &kernels, &[(w, outs, columns)], 0)
            .expect("the packed copy unpacks to the BF16 rows");
        let packed = set.get(w).expect("packed");
        let tiles = outs.div_ceil(32);
        let rounds = columns / 256;
        let parts = [outs / 4, outs / 2, outs - 3];
        for rows in [1usize, 3, 8, 16] {
            let input = upload::<f32>(&cuda, &Lcg(rows as u64).values(rows * columns));
            for splits in [tiled_gemv_splits(tiles, columns), rounds] {
                let groups = rows.div_ceil(8);
                let mut total = 0;
                let partials = cuda
                    .alloc(groups * splits * 8 * tiles * 32 * 4, &mut total)
                    .expect("alloc");
                let counters = upload::<u8>(&cuda, &vec![0u8; groups * tiles * 4]);
                let mut outputs = Vec::new();
                for (name, mut args) in [
                    ("token_gemv_tiled_bf16_parts", vec![w.0]),
                    ("token_gemv_tiled_packed_parts", packed.planes().to_vec()),
                ] {
                    let y = upload::<f32>(&cuda, &vec![f32::NAN; rows * outs]);
                    args.extend([
                        input.0,
                        y.0,
                        outs as u64,
                        columns as u64,
                        rows as u64,
                        partials.0,
                        counters.0,
                    ]);
                    args.extend(parts.map(|start| start as u64));
                    if name.contains("packed") {
                        args.push(packed.row_bytes() as u64);
                    }
                    launch(
                        &cuda,
                        name,
                        (tiles as u32, splits as u32, groups as u32),
                        256,
                        &args,
                    );
                    outputs.push(download::<u32>(&cuda, &y, rows * outs));
                }
                let differ = outputs[0]
                    .iter()
                    .zip(&outputs[1])
                    .filter(|(a, b)| a != b)
                    .count();
                assert!(
                    outputs[0]
                        .iter()
                        .all(|bits| f32::from_bits(*bits).is_finite()),
                    "{outs} x {columns}, {rows} rows, {splits} splits: an output left unwritten"
                );
                assert_eq!(
                    differ, 0,
                    "{outs} x {columns}, {rows} rows, {splits} splits: {differ} sums differ"
                );
            }
        }
        eprintln!("{outs} x {columns}: packed tiled sums equal the BF16 ones");
    }
}

/// The tensor-core row GEMV over the packed form (token_gemv_tiled_packed_mma_n{1,2,4}) gives the
/// BF16 tensor-core kernel's bits: every walk shape the tiled layout holds, with escapes (zeros
/// and weights far under their neighbours), a partial tile, one split and many, four parts, held
/// and not, and batches on each of the n8 forms.
#[test]
fn the_packed_tensor_core_gemv_is_the_bf16_ones_bits() {
    use sparkflash_ops::gemv::tiled_gemv_splits;
    use sparkflash_ops::packed::{Form, Kernels, PackedSet, Placement};
    let Some(cuda) = open() else { return };
    if sparkflash_kernels::images::decode_cubin().is_empty() {
        eprintln!("skipped: this build embeds no decode cubin");
        return;
    }
    let kernels = Kernels::load(&cuda).expect("packed kernels");
    let bf16 = |value: f32| (value.to_bits() >> 16) as u16;
    for (outs, columns) in [
        (300, 4096),
        (64, 2560),
        (40, 1536),
        (33, 256),
        (50, 1792),
        (96, 7424),
    ] {
        let mut lcg = Lcg((outs * 37 + columns) as u64);
        let words: Vec<u16> = (0..outs * columns)
            .map(|i| match (i % 97, i % 89) {
                (0, _) => 0,
                (_, 0) => bf16(lcg.next() * 1e-7),
                _ => bf16(lcg.next()),
            })
            .collect();
        let w = upload::<u16>(&cuda, &words);
        let mut set = PackedSet::new(Form::Packed, Placement::Beside).tiled();
        set.pack(&cuda, &kernels, &[(w, outs, columns)], 0)
            .expect("the packed copy unpacks to the BF16 rows");
        let packed = set.get(w).expect("packed");
        let tiles = outs.div_ceil(32);
        let rounds = columns / 256;
        let parts = [outs / 4, outs / 2, outs - 3];
        for rows in [1usize, 3, 8, 13, 32] {
            let input = upload::<f32>(&cuda, &Lcg(rows as u64).values(rows * columns));
            let (plain, over_packed) = match rows {
                0..=8 => (
                    "token_gemv_tiled_bf16_mma_n1",
                    "token_gemv_tiled_packed_mma_n1",
                ),
                9..=16 => (
                    "token_gemv_tiled_bf16_mma_n2",
                    "token_gemv_tiled_packed_mma_n2",
                ),
                _ => (
                    "token_gemv_tiled_bf16_mma_n4",
                    "token_gemv_tiled_packed_mma_n4",
                ),
            };
            // The dispatcher's splits, a split a round, and three: a split that opens in the
            // middle of one of the form's 1024-column steps.
            for splits in [tiled_gemv_splits(tiles, columns), rounds, rounds.min(3)] {
                let mut total = 0;
                let partials = cuda
                    .alloc(splits * tiles * 32 * 32 * 4, &mut total)
                    .expect("alloc");
                let counters = upload::<u8>(&cuda, &vec![0u8; tiles * 4]);
                for hold in [false, true] {
                    let mut outputs = Vec::new();
                    for (name, mut args) in
                        [(plain, vec![w.0]), (over_packed, packed.planes().to_vec())]
                    {
                        let y = upload::<f32>(&cuda, &vec![f32::NAN; rows * outs]);
                        args.extend([
                            input.0,
                            y.0,
                            outs as u64,
                            columns as u64,
                            rows as u64,
                            partials.0,
                            counters.0,
                        ]);
                        args.extend(parts.map(|start| start as u64));
                        args.push(u64::from(hold));
                        if name.contains("packed") {
                            args.push(packed.row_bytes() as u64);
                        }
                        launch(&cuda, name, (tiles as u32, splits as u32, 1), 256, &args);
                        outputs.push(download::<u32>(&cuda, &y, rows * outs));
                    }
                    let differ = outputs[0]
                        .iter()
                        .zip(&outputs[1])
                        .filter(|(a, b)| a != b)
                        .count();
                    assert!(
                        outputs[0]
                            .iter()
                            .all(|bits| f32::from_bits(*bits).is_finite()),
                        "{outs} x {columns}, {rows} rows, {splits} splits: an output left \
                         unwritten"
                    );
                    assert_eq!(
                        differ, 0,
                        "{outs} x {columns}, {rows} rows, {splits} splits, held {hold}: {differ} \
                         sums differ"
                    );
                }
            }
        }
        eprintln!("{outs} x {columns}: packed tensor-core sums equal the BF16 ones");
    }
}

/// A measurement, not a check: the tiled row GEMVs' rates at a decode step's three rows, over
/// enough copies of a matrix (a gibibyte of BF16) that none is read from a cache, each form over
/// the same weights. Prints microseconds a launch and the BF16 gibibytes a second it stands for.
/// `cargo test --release -p sparkflash-ops --test block_prefill_device -- --ignored
/// measure_the_tiled_row_gemvs --nocapture`.
#[test]
#[ignore = "a measurement on a quiet device, not a check"]
fn measure_the_tiled_row_gemvs() {
    use sparkflash_ops::gemv::tiled_gemv_splits;
    use sparkflash_ops::packed::{Form, Kernels, PackedSet, Placement};
    let Some(cuda) = open() else { return };
    let decode = sparkflash_kernels::images::decode_cubin();
    if decode.is_empty() {
        eprintln!("skipped: this build embeds no decode cubin");
        return;
    }
    let kernels = Kernels::load(&cuda).expect("packed kernels");
    let named = |name: &'static str| cuda.load_named(decode, name).expect(name).1;
    let forms = [
        (
            "bf16 mma",
            named("token_gemv_tiled_bf16_mma_n1"),
            false,
            true,
        ),
        (
            "packed mma",
            named("token_gemv_tiled_packed_mma_n1"),
            true,
            true,
        ),
        (
            "bf16 fma",
            named("token_gemv_tiled_bf16_parts"),
            false,
            false,
        ),
        (
            "packed fma",
            named("token_gemv_tiled_packed_parts"),
            true,
            false,
        ),
    ];
    let rows = 3usize;
    let bf16 = |value: f32| (value.to_bits() >> 16) as u16;
    for (outs, columns) in [
        (8192usize, 2048usize),
        (4096, 2048),
        (2048, 4096),
        (512, 2048),
        (256, 8192),
        (8192, 256),
    ] {
        let mut lcg = Lcg((outs * 41 + columns) as u64);
        // A real projection's escapes are a few a row: here one weight in 449.
        let words: Vec<u16> = (0..outs * columns)
            .map(|i| if i % 449 == 0 { 0 } else { bf16(lcg.next()) })
            .collect();
        let bytes = outs * columns * 2;
        let copies = ((1usize << 30) / bytes).clamp(4, 256);
        let weights: Vec<Deviceptr> = (0..copies).map(|_| upload::<u16>(&cuda, &words)).collect();
        let mut set = PackedSet::new(Form::Packed, Placement::Beside).tiled();
        let list: Vec<(Deviceptr, usize, usize)> =
            weights.iter().map(|w| (*w, outs, columns)).collect();
        set.pack(&cuda, &kernels, &list, 0).expect("packs");
        let tiles = outs.div_ceil(32);
        let splits = tiled_gemv_splits(tiles, columns);
        let input = upload::<f32>(&cuda, &Lcg(7).values(rows * columns));
        let y = upload::<f32>(&cuda, &vec![0.0f32; rows * outs]);
        let mut total = 0;
        let partials = cuda
            .alloc(splits * tiles * 32 * 32 * 4, &mut total)
            .expect("alloc");
        let counters = upload::<u8>(&cuda, &vec![0u8; tiles * 4]);
        let mut line = format!("{outs} x {columns} ({copies} copies, {splits} splits):");
        for (what, kernel, packed, mma) in forms {
            let pass = || {
                for w in &weights {
                    let copy = set.get(*w).expect("packed");
                    let mut args = if packed {
                        copy.planes().to_vec()
                    } else {
                        vec![w.0]
                    };
                    args.extend([
                        input.0,
                        y.0,
                        outs as u64,
                        columns as u64,
                        rows as u64,
                        partials.0,
                        counters.0,
                        outs as u64,
                        outs as u64,
                        outs as u64,
                    ]);
                    if mma {
                        args.push(0);
                    }
                    if packed {
                        args.push(copy.row_bytes() as u64);
                    }
                    cuda.launch(kernel, (tiles as u32, splits as u32, 1), (256, 1, 1), &args)
                        .expect("launch");
                }
                cuda.synchronize().expect("sync");
            };
            pass();
            let passes = 8;
            let started = std::time::Instant::now();
            for _ in 0..passes {
                pass();
            }
            let seconds = started.elapsed().as_secs_f64();
            let launches = (passes * copies) as f64;
            line.push_str(&format!(
                " {what} {:.1} us {:.0} GiB/s;",
                seconds / launches * 1e6,
                launches * bytes as f64 / seconds / (1u64 << 30) as f64
            ));
        }
        eprintln!("{line}");
        let mut held: Vec<Deviceptr> = set.allocations().collect();
        held.extend(weights);
        held.extend([input, y, partials, counters]);
        cuda.free_buffers(&held.iter().collect::<Vec<_>>());
    }
}

/// The tiled BF16 GEMV's tensor-core form (token_gemv_tiled_bf16_mma_n{1,2,4}): within the
/// two-plane activation's error of the f64 product, a row's bits the same whatever the batch, the
/// n8 tiles and the token's slot, every output written once into TokenTgPartStore's layout
/// (four parts), and nothing past the batch. Over a partial tile, one split and several (one of
/// them empty), and batches of one to 600 rows (a 512-row launch and a partial one).
#[test]
fn the_tensor_core_tiled_gemv_keeps_a_rows_bits_whatever_the_batch() {
    let Some(cuda) = open() else { return };
    if sparkflash_kernels::images::decode_cubin().is_empty() {
        eprintln!("skipped: this build embeds no GLM decode cubin");
        return;
    }
    use sparkflash_ops::gemv::tiled_gemv_splits;
    let mut rng = Lcg(0x6d6d_6120);
    for (outs, columns, splits, parts) in [
        (288usize, 4096usize, None, [288usize; 3]),
        (40, 1024, None, [40; 3]),
        (512, 4608, None, [128, 200, 384]),
        (2048, 4608, None, [2048; 3]),
        (288, 4096, Some(1usize), [288; 3]),
        (288, 4096, Some(5), [96, 288, 288]),
        (1152, 1160, None, [1152; 3]),
    ] {
        let tiles = outs.div_ceil(32);
        let splits = splits.unwrap_or_else(|| tiled_gemv_splits(tiles, columns));
        let most = 600usize;
        let x = rng.values(most * columns);
        let weights: Vec<u16> = (0..outs * columns)
            .map(|_| (rng.next().to_bits() >> 16) as u16)
            .collect();
        let widened = |i: usize| f32::from_bits(u32::from(weights[i]) << 16);
        let w = upload::<u8>(
            &cuda,
            &weights
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let input = upload::<f32>(&cuda, &x);
        let mut total = 0;
        let partials = cuda
            .alloc(16 * splits * tiles * 32 * 32 * 4, &mut total)
            .expect("alloc");
        let counters = upload::<u8>(&cuda, &vec![0u8; 16 * tiles * 4]);
        let sentinel = f32::from_bits(0x7FC0_1234);
        // The part-store index of output `j` of token `r` of a batch of `batch`.
        let index = |j: usize, r: usize, batch: usize| {
            let starts = [0, parts[0], parts[1], parts[2], outs];
            let part = (0..4).rev().find(|&p| j >= starts[p]).unwrap();
            let (start, end) = (starts[part], starts[part + 1]);
            batch * start + r * (end - start) + j - start
        };
        let run = |batch: usize, hold: bool| -> Vec<f32> {
            let out = upload::<f32>(&cuda, &vec![sentinel; (batch + 1) * outs]);
            let name = match batch {
                0..=8 => "token_gemv_tiled_bf16_mma_n1",
                9..=16 => "token_gemv_tiled_bf16_mma_n2",
                _ => "token_gemv_tiled_bf16_mma_n4",
            };
            for done in (0..batch).step_by(512) {
                let count = 512.min(batch - done);
                assert!(
                    done == 0 || parts == [outs; 3],
                    "a multi-part batch past 512 runs a part at a time"
                );
                launch(
                    &cuda,
                    name,
                    (tiles as u32, splits as u32, count.div_ceil(32) as u32),
                    256,
                    &[
                        w.0,
                        input.0 + (done * columns * 4) as u64,
                        out.0 + (done * outs * 4) as u64,
                        outs as u64,
                        columns as u64,
                        count as u64,
                        partials.0,
                        counters.0,
                        parts[0] as u64,
                        parts[1] as u64,
                        parts[2] as u64,
                        u64::from(hold),
                    ],
                );
            }
            let got = download::<f32>(&cuda, &out, (batch + 1) * outs);
            assert!(
                got[batch * outs..]
                    .iter()
                    .all(|v| v.to_bits() == sentinel.to_bits()),
                "{outs} x {columns}: a write past the batch of {batch}"
            );
            got
        };
        let batches: &[usize] = if parts == [outs; 3] {
            &[1, 3, 8, 13, 32, 40, 600]
        } else {
            &[1, 3, 8, 13, 32, 40]
        };
        let single: Vec<Vec<f32>> = (0..3)
            .map(|r| {
                // Row r alone: a launch over x shifted to row r.
                let out = upload::<f32>(&cuda, &vec![sentinel; 2 * outs]);
                launch(
                    &cuda,
                    "token_gemv_tiled_bf16_mma_n1",
                    (tiles as u32, splits as u32, 1),
                    256,
                    &[
                        w.0,
                        input.0 + (r * columns * 4) as u64,
                        out.0,
                        outs as u64,
                        columns as u64,
                        1,
                        partials.0,
                        counters.0,
                        parts[0] as u64,
                        parts[1] as u64,
                        parts[2] as u64,
                        0,
                    ],
                );
                download::<f32>(&cuda, &out, outs)
            })
            .collect();
        for &batch in batches {
            let got = run(batch, false);
            // Held: every output is the unheld one rounded to BF16, as the rounding pass
            // (draft_round) leaves it.
            let held = run(batch, true);
            for (index, (plain, held)) in got.iter().zip(&held).take(batch * outs).enumerate() {
                assert_eq!(
                    held.to_bits(),
                    bf16_held(*plain).to_bits(),
                    "{outs} x {columns} batch {batch}: held output {index}"
                );
            }
            for (r, alone) in single.iter().enumerate().take(batch) {
                for j in 0..outs {
                    let value = got[index(j, r, batch)];
                    assert_eq!(
                        value.to_bits(),
                        alone[index(j, 0, 1)].to_bits(),
                        "{outs} x {columns} over {splits} splits: token {r} output {j} in a \
                         batch of {batch} is not its bits alone"
                    );
                }
            }
            // Within the two planes' error of the f64 product, on a sample.
            let mut host = Vec::new();
            let mut device = Vec::new();
            for at in (0..batch * outs).step_by(61) {
                let (r, j) = (at / outs, at % outs);
                let exact: f64 = (0..columns)
                    .map(|c| f64::from(widened(j * columns + c)) * f64::from(x[r * columns + c]))
                    .sum();
                host.push(exact as f32);
                device.push(got[index(j, r, batch)]);
            }
            assert_close(
                &format!("mma {outs} x {columns} batch {batch} splits {splits}"),
                &host,
                &device,
                2e-4,
            );
        }
    }
}

/// A BF16 matrix quantised on the device (token_quantise_e4m3_blocks) is the host's block-scaled
/// E4M3 form of it (quant::quantize_weight_fp8_tiles), codes and scales bit for bit, a block of
/// zeros and a short last band included; and the tensor-core row GEMV over that form
/// (token_gemv_tiled_e4m3_block_mma_n{1,2,4}) is within the two-plane activation's error of the
/// f64 product of the codes times their scales, a row's bits the same whatever the batch, every
/// output written once into the part store's layout, held outputs the plain ones rounded to BF16.
#[test]
fn the_tensor_core_e4m3_gemv_reads_a_matrix_quantised_on_the_device() {
    let Some(cuda) = open() else { return };
    if sparkflash_kernels::images::decode_cubin().is_empty() {
        eprintln!("skipped: this build embeds no GLM decode cubin");
        return;
    }
    use sparkflash_ops::gemv::tiled_gemv_splits;
    let mut rng = Lcg(0x6538_6d6d);
    for (outs, columns, splits, parts) in [
        (288usize, 4096usize, None, [288usize; 3]),
        (40, 1024, None, [40; 3]),
        (512, 4608, None, [128, 256, 384]),
        (2048, 4608, None, [2048; 3]),
        (288, 4096, Some(1usize), [288; 3]),
        (288, 4096, Some(5), [128, 288, 288]),
        (1100, 256, None, [1100; 3]),
        (200, 9728, None, [200; 3]),
    ] {
        let tiles = outs.div_ceil(32);
        let splits = splits.unwrap_or_else(|| tiled_gemv_splits(tiles, columns));
        let across = columns / 128;
        let bands = outs.div_ceil(128);
        let most = 600usize;
        let x = rng.values(most * columns);
        // Each block at its own magnitude, and the second block of the first band all zeros.
        let mut weights: Vec<u16> = (0..outs * columns)
            .map(|at| {
                let block = (at / columns / 128) * across + at % columns / 128;
                let value = rng.next() * (1.0 + (block % 7) as f32) * 0.03;
                (value.to_bits() >> 16) as u16
            })
            .collect();
        for row in 0..outs.min(128) {
            weights[row * columns + 128..row * columns + 256].fill(0);
        }
        let widened: Vec<f32> = weights
            .iter()
            .map(|bits| f32::from_bits(u32::from(*bits) << 16))
            .collect();
        let bf16 = upload::<u8>(
            &cuda,
            &weights
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let w = upload::<u8>(&cuda, &vec![0xA5u8; outs * columns]);
        let scales = upload::<f32>(&cuda, &vec![f32::NAN; bands * across]);
        launch(
            &cuda,
            "token_quantise_e4m3_blocks",
            (across as u32, bands as u32, 1),
            256,
            &[bf16.0, w.0, scales.0, outs as u64, columns as u64],
        );
        let codes = download::<u8>(&cuda, &w, outs * columns);
        let block_scales = download::<f32>(&cuda, &scales, bands * across);
        let (host_codes, host_scales) =
            quant::quantize_weight_fp8_tiles(&widened, outs, columns).expect("host quantiser");
        assert_eq!(
            block_scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            host_scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{outs} x {columns}: block scales"
        );
        assert_eq!(block_scales[1], 0.0, "{outs} x {columns}: the zero block");
        let differ = codes
            .iter()
            .zip(&host_codes)
            .filter(|(device, host)| device != host)
            .count();
        assert_eq!(differ, 0, "{outs} x {columns}: {differ} codes differ");
        let value = |j: usize, c: usize| {
            f64::from(quant::f8e4m3_to_f32(codes[j * columns + c]))
                * f64::from(block_scales[(j / 128) * across + c / 128])
        };

        let input = upload::<f32>(&cuda, &x);
        let mut total = 0;
        let partials = cuda
            .alloc(16 * splits * tiles * 32 * 32 * 4, &mut total)
            .expect("alloc");
        let counters = upload::<u8>(&cuda, &vec![0u8; 16 * tiles * 4]);
        let sentinel = f32::from_bits(0x7FC0_1234);
        // The part-store index of output `j` of token `r` of a batch of `batch`.
        let index = |j: usize, r: usize, batch: usize| {
            let starts = [0, parts[0], parts[1], parts[2], outs];
            let part = (0..4).rev().find(|&p| j >= starts[p]).unwrap();
            let (start, end) = (starts[part], starts[part + 1]);
            batch * start + r * (end - start) + j - start
        };
        // `batch` rows from row `first` of the input.
        let run = |first: usize, batch: usize, hold: bool| -> Vec<f32> {
            let out = upload::<f32>(&cuda, &vec![sentinel; (batch + 1) * outs]);
            let name = match batch {
                0..=8 => "token_gemv_tiled_e4m3_block_mma_n1",
                9..=16 => "token_gemv_tiled_e4m3_block_mma_n2",
                _ => "token_gemv_tiled_e4m3_block_mma_n4",
            };
            for done in (0..batch).step_by(512) {
                let count = 512.min(batch - done);
                assert!(
                    done == 0 || parts == [outs; 3],
                    "a multi-part batch past 512 runs a part at a time"
                );
                launch(
                    &cuda,
                    name,
                    (tiles as u32, splits as u32, count.div_ceil(32) as u32),
                    256,
                    &[
                        w.0,
                        scales.0,
                        input.0 + ((first + done) * columns * 4) as u64,
                        out.0 + (done * outs * 4) as u64,
                        outs as u64,
                        columns as u64,
                        count as u64,
                        partials.0,
                        counters.0,
                        parts[0] as u64,
                        parts[1] as u64,
                        parts[2] as u64,
                        u64::from(hold),
                    ],
                );
            }
            let got = download::<f32>(&cuda, &out, (batch + 1) * outs);
            assert!(
                got[batch * outs..]
                    .iter()
                    .all(|v| v.to_bits() == sentinel.to_bits()),
                "{outs} x {columns}: a write past the batch of {batch}"
            );
            got
        };
        let batches: &[usize] = if parts == [outs; 3] {
            &[1, 3, 8, 13, 32, 40, 600]
        } else {
            &[1, 3, 8, 13, 32, 40]
        };
        // Rows 0..3 each alone.
        let single: Vec<Vec<f32>> = (0..3).map(|r| run(r, 1, false)).collect();
        for &batch in batches {
            let got = run(0, batch, false);
            let held = run(0, batch, true);
            for (index, (plain, held)) in got.iter().zip(&held).take(batch * outs).enumerate() {
                assert_eq!(
                    held.to_bits(),
                    bf16_held(*plain).to_bits(),
                    "{outs} x {columns} batch {batch}: held output {index}"
                );
            }
            for (r, alone) in single.iter().enumerate().take(batch) {
                for j in 0..outs {
                    assert_eq!(
                        got[index(j, r, batch)].to_bits(),
                        alone[index(j, 0, 1)].to_bits(),
                        "{outs} x {columns} over {splits} splits: token {r} output {j} in a \
                         batch of {batch} is not its bits alone"
                    );
                }
            }
            let mut host = Vec::new();
            let mut device = Vec::new();
            for at in (0..batch * outs).step_by(61) {
                let (r, j) = (at / outs, at % outs);
                let exact: f64 = (0..columns)
                    .map(|c| value(j, c) * f64::from(x[r * columns + c]))
                    .sum();
                host.push(exact as f32);
                device.push(got[index(j, r, batch)]);
            }
            assert_close(
                &format!("e4m3 mma {outs} x {columns} batch {batch} splits {splits}"),
                &host,
                &device,
                2e-4,
            );
        }
        eprintln!("{outs} x {columns} over {splits} splits: quantised and multiplied");
    }
}

/// Timing only (`--ignored --nocapture`): the tiled GEMV's FMA and tensor-core forms, over BF16
/// and over block-scaled E4M3, at decode and verify row counts, on weights well past L2. The
/// last two shapes are a head slice and a Markov fold.
#[test]
#[ignore]
fn tiled_gemv_fma_against_mma_timing() {
    let Some(cuda) = open() else { return };
    use sparkflash_ops::gemv::{tiled_gemv_e4m3_splits, tiled_gemv_splits};
    let mut rng = Lcg(7);
    for (outs, columns) in [
        (4608usize, 4608usize),
        (16384, 4608),
        (4608, 12288),
        (50256, 4608),
        (50256, 256),
    ] {
        let tiles = outs.div_ceil(32);
        let splits = tiled_gemv_splits(tiles, columns);
        let splits8 = tiled_gemv_e4m3_splits(tiles, columns);
        let weights: Vec<u8> = (0..outs * columns * 2)
            .map(|_| (rng.code() & 0x3F) | 0x80)
            .collect();
        let w = upload::<u8>(&cuda, &weights);
        // The E4M3 forms read normal codes (a quantised weight has next to no others), at scale
        // one.
        let codes: Vec<u8> = weights[..outs * columns].iter().map(|v| v | 0x08).collect();
        let w8 = upload::<u8>(&cuda, &codes);
        let scales = upload::<f32>(&cuda, &vec![1.0f32; outs.div_ceil(128) * (columns / 128)]);
        let input = upload::<f32>(&cuda, &rng.values(64 * columns));
        let out = upload::<f32>(&cuda, &vec![0f32; 64 * outs]);
        let mut total = 0;
        let partials = cuda
            .alloc(64 * splits.max(splits8) * tiles * 32 * 32 * 4, &mut total)
            .expect("alloc");
        let counters = upload::<u8>(&cuda, &vec![0u8; 64 * tiles * 4]);
        for batch in [1usize, 4, 8, 16, 32, 64] {
            let mut line = format!("{outs} x {columns} rows {batch:2}:");
            let tail = [
                input.0,
                out.0,
                outs as u64,
                columns as u64,
                batch as u64,
                partials.0,
                counters.0,
            ];
            let parts = [outs as u64; 3];
            let n = match batch {
                0..=8 => 0,
                9..=16 => 1,
                _ => 2,
            };
            let mma = [
                "token_gemv_tiled_bf16_mma_n1",
                "token_gemv_tiled_bf16_mma_n2",
                "token_gemv_tiled_bf16_mma_n4",
            ][n];
            let mma8 = [
                "token_gemv_tiled_e4m3_block_mma_n1",
                "token_gemv_tiled_e4m3_block_mma_n2",
                "token_gemv_tiled_e4m3_block_mma_n4",
            ][n];
            // Form, kernel, z-blocks, splits, arguments, bytes a weight. The tensor-core kernels
            // end on `hold`; the E4M3 FMA kernel takes `quantise` before its parts.
            // One form: its name, the body's symbol, its z-block and split counts, the
            // concatenated argument words, and the parts a weight it reads.
            type Form = (&'static str, &'static str, usize, usize, Vec<u64>, usize);
            let forms: [Form; 4] = [
                (
                    "fma",
                    "token_gemv_tiled_bf16_parts",
                    batch.div_ceil(8),
                    splits,
                    [&[w.0][..], &tail, &parts].concat(),
                    2,
                ),
                (
                    "mma",
                    mma,
                    batch.div_ceil(32),
                    splits,
                    [&[w.0][..], &tail, &parts, &[0]].concat(),
                    2,
                ),
                (
                    "fma8",
                    "token_gemv_tiled_e4m3_block",
                    batch.div_ceil(8),
                    splits8,
                    [&[w8.0, scales.0][..], &tail, &[0], &parts].concat(),
                    1,
                ),
                (
                    "mma8",
                    mma8,
                    batch.div_ceil(32),
                    splits,
                    [&[w8.0, scales.0][..], &tail, &parts, &[0]].concat(),
                    1,
                ),
            ];
            for (form, name, grid_z, splits, args, element) in forms {
                let grid = (tiles as u32, splits as u32, grid_z as u32);
                for _ in 0..3 {
                    launch(&cuda, name, grid, 256, &args);
                }
                cuda.synchronize().expect("sync");
                let runs = 50;
                let start = std::time::Instant::now();
                for _ in 0..runs {
                    launch(&cuda, name, grid, 256, &args);
                }
                cuda.synchronize().expect("sync");
                let us = start.elapsed().as_secs_f64() * 1e6 / runs as f64;
                let gbs = (outs * columns * element) as f64 / us / 1e3;
                line += &format!("  {form} {us:7.1} us ({gbs:5.0} GB/s)");
            }
            eprintln!("{line}");
        }
        cuda.free_buffers(&[&w, &w8, &scales, &input, &out, &partials, &counters]);
    }
}
