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

//! The typed GQA parts on the device (doc 09 N3: a BF16 producer's types, Qwen's
//! modeling_qwen4_exp.py) against the host's typed GQA (sparkflash-engine
//! forward/grouped.rs) on the same rows: the rounded head norm (`token_rmsnorm`'s rounded bit
//! against `lowrank_hyper::grouped_norm_rounded`), the typed turn (`token_rope` against
//! `gqa::rotate_half_rounded`), the typed mean pool (`token_qsa_pool`: the rounded mean, the
//! rounded normed key and the typed turn at the block's first position) and the typed attention
//! (`token_attn` and the grouped bodies against `gqa::attend_rounded` and the rounded sigmoid
//! gate).
//!
//! The bar, written before the first run: every value the device writes is a BF16 value (a part
//! that forgot its last rounding fails here); at least [EQUAL_SHARE] of the values equal the
//! host's bit for bit (a part that forgot an inner rounding moves most of them); and the worst
//! row is within one BF16 ulp, [ROW_BAR] relative L2, of the host's. The two sides differ only
//! where an accurate f32 function (powf, sincosf, expf, rsqrtf) or a sum's order lands an ulp
//! apart and a rounding turns it into a BF16 step.

use half::bf16;
use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};
use sparkflash_kernels::images::Image;
use sparkflash_kernels::test_io::{self, download, upload};
use sparkflash_ops::attention::{
    GQA_GROUP_KERNELS, GQA_GROUP_SELECTED, GQA_MMA_HEADS, GQA_MMA_KERNEL, gqa_group_shared_bytes,
    gqa_mma_shared_bytes, gqa_mma_takes,
};
use sparkflash_ops::calls::{Call, RmsNorm, Rope};
use sparkflash_ops::indexer::MAX_SELECTED_TOKENS;
use sparkflash_weights::{gqa, lowrank_hyper};

/// The share of values that must equal the host's bit for bit.
const EQUAL_SHARE: f64 = 0.95;
/// One BF16 ulp, relative.
const ROW_BAR: f64 = 1.0 / 256.0;
/// Qwen3.8's head (256 floats, the first 64 turn) and rotary base.
const HEAD_DIM: usize = 256;
const ROTARY: usize = 64;
const THETA: f32 = 10_000_000.0;
const EPS: f32 = 1e-6;

fn open() -> Option<Cuda> {
    test_io::cuda_or_skip(
        (Image::Token.bytes().is_empty() || Image::TokenAttention.bytes().is_empty())
            .then_some("token images"),
    )
}

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    fn next(&mut self) -> f32 {
        ((self.next_u64() >> 7) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
    }
    /// A BF16 value in [-scale, scale): what a typed producer's tensors hold.
    fn bf16(&mut self, scale: f32) -> f32 {
        round(scale * self.next())
    }
}

fn round(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

fn launch<const N: usize>(cuda: &Cuda, image: Image, name: &'static str, call: &Call<N>) {
    let (_module, kernel) = cuda
        .load_named(image.bytes(), name)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    cuda.launch(kernel, call.grid, call.block, &call.args)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
}

fn relative_l2(got: &[f32], want: &[f32]) -> f64 {
    let (mut error, mut norm) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        error += f64::from(g - w).powi(2);
        norm += f64::from(w).powi(2);
    }
    (error / norm.max(f64::MIN_POSITIVE)).sqrt()
}

/// The bar over `device` against `host`, `width` floats a row.
fn assert_bar(what: &str, host: &[f32], device: &[f32], width: usize) {
    assert_bar_within(what, host, device, width, ROW_BAR);
}

/// [assert_bar] with the worst row held within `row_bar` relative L2.
fn assert_bar_within(what: &str, host: &[f32], device: &[f32], width: usize, row_bar: f64) {
    assert_eq!(host.len(), device.len(), "{what}: lengths");
    if let Some(at) = device
        .iter()
        .position(|&value| round(value).to_bits() != value.to_bits())
    {
        panic!("{what}: value {at} ({}) is not a BF16 value", device[at]);
    }
    let equal = host
        .iter()
        .zip(device)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    let share = equal as f64 / host.len() as f64;
    let (row, worst) = host
        .chunks(width)
        .zip(device.chunks(width))
        .map(|(h, d)| relative_l2(d, h))
        .enumerate()
        .fold((0, 0.0f64), |best, (row, distance)| {
            if distance > best.1 {
                (row, distance)
            } else {
                best
            }
        });
    println!(
        "{what}: {equal} of {} values equal ({:.4}), worst row {row} at {worst:.3e} ({:.2} of the bar)",
        host.len(),
        share,
        worst / row_bar
    );
    assert!(
        share >= EQUAL_SHARE,
        "{what}: {:.4} of the values equal the host's, under {EQUAL_SHARE}",
        share
    );
    assert!(
        worst <= row_bar,
        "{what}: row {row} is {worst:.3e} from the host's, past {row_bar:.3e}"
    );
}

/// A per-head norm with the head's own gains, rounded: Qwen's q and k norms.
#[test]
fn the_rounded_head_norm_holds_the_bar() {
    let Some(cuda) = open() else { return };
    let (rows, heads) = (5usize, 8usize);
    let width = heads * HEAD_DIM;
    let mut rng = Lcg(0x6e6f_726d);
    let x: Vec<f32> = (0..rows * width).map(|_| rng.bf16(3.0)).collect();
    let gains: Vec<f32> = (0..HEAD_DIM).map(|_| rng.bf16(0.5)).collect();
    let weight: Vec<bf16> = gains.iter().map(|&w| bf16::from_f32(w)).collect();
    let host: Vec<f32> = x
        .chunks(width)
        .flat_map(|row| {
            let tiled: Vec<f32> = gains.iter().copied().cycle().take(width).collect();
            lowrank_hyper::grouped_norm_rounded(row, &tiled, HEAD_DIM, EPS, round)
        })
        .collect();
    let x_d = upload(&cuda, &x);
    let w_d = upload(&cuda, &weight);
    let y_d: Deviceptr = upload(&cuda, &vec![f32::NAN; x.len()]);
    let norm = RmsNorm::new(x_d.0, w_d.0, y_d.0, width, EPS)
        .groups(HEAD_DIM, true)
        .zero_centred(true)
        .rounded(true);
    launch(&cuda, Image::Token, "token_rmsnorm", &norm.call(rows));
    let device: Vec<f32> = download(&cuda, &y_d, x.len());
    assert_bar("rounded head norm", &host, &device, HEAD_DIM);
}

/// The typed turn over rows near the start and deep into a context.
#[test]
fn the_typed_turn_holds_the_bar() {
    let Some(cuda) = open() else { return };
    let (tokens, heads) = (4usize, 8usize);
    let width = heads * HEAD_DIM;
    let mut rng = Lcg(0x726f_7065);
    for position in [0usize, 37, 8190] {
        let x: Vec<f32> = (0..tokens * width).map(|_| rng.bf16(2.0)).collect();
        let mut host = x.clone();
        for (token, row) in host.chunks_mut(width).enumerate() {
            gqa::rotate_half_rounded(
                row,
                (heads, HEAD_DIM),
                ROTARY,
                (THETA, 1.0),
                position + token,
                round,
            );
        }
        let x_d = upload(&cuda, &x);
        let rope = Rope {
            rows: x_d.0,
            heads,
            head_dim: HEAD_DIM,
            rotary: ROTARY,
            position,
            theta: THETA,
            row_stride: width,
            tokens,
        };
        launch(&cuda, Image::Token, "token_rope", &rope.typed_call(true));
        let device: Vec<f32> = download(&cuda, &x_d, x.len());
        assert_bar(
            &format!("typed turn at {position}"),
            &host,
            &device,
            HEAD_DIM,
        );
    }
}

/// The typed mean pool: the f32 mean of the block's BF16 keys rounded, normed and rounded, then
/// turned in types at the block's first position.
#[test]
fn the_typed_mean_pool_holds_the_bar() {
    let Some(cuda) = open() else { return };
    let (dim, ratio, blocks) = (128usize, 16usize, 600usize);
    let mut rng = Lcg(0x706f_6f6c);
    let keys: Vec<f32> = (0..blocks * ratio * dim).map(|_| rng.bf16(2.0)).collect();
    let gains: Vec<f32> = (0..dim).map(|_| rng.bf16(0.5)).collect();
    let mut host = Vec::with_capacity(blocks * dim);
    for block in 0..blocks {
        let mean: Vec<f32> = (0..dim)
            .map(|channel| {
                let sum = (0..ratio)
                    .map(|token| keys[(block * ratio + token) * dim + channel])
                    .fold(0.0f32, |sum, key| sum + key);
                round(sum / ratio as f32)
            })
            .collect();
        let mut pooled = lowrank_hyper::grouped_norm_rounded(&mean, &gains, dim, EPS, round);
        gqa::rotate_half_rounded(
            &mut pooled,
            (1, dim),
            ROTARY,
            (THETA, 1.0),
            block * ratio,
            round,
        );
        host.extend(pooled);
    }
    let keys_d = upload(
        &cuda,
        &keys.iter().map(|&k| bf16::from_f32(k)).collect::<Vec<_>>(),
    );
    let w_d = upload(
        &cuda,
        &gains.iter().map(|&w| bf16::from_f32(w)).collect::<Vec<_>>(),
    );
    let pooled_d = upload(&cuda, &vec![f32::NAN; blocks * dim]);
    let call = Call {
        grid: (blocks as u32, 1, 1),
        block: (128, 1, 1),
        args: [
            keys_d.0,
            w_d.0,
            pooled_d.0,
            dim as u64,
            ratio as u64,
            ROTARY as u64,
            u64::from(THETA.to_bits()),
            u64::from(EPS.to_bits()),
            1,
        ],
    };
    launch(&cuda, Image::TokenAttention, "token_qsa_pool", &call);
    let device: Vec<f32> = download(&cuda, &pooled_d, blocks * dim);
    assert_bar("typed mean pool", &host, &device, dim);
}

/// The typed attention over selected positions, gated: the per-head kernel, each grouped body
/// that divides the query groups and the tensor-core body where it takes the configuration
/// (Qwen4-35B-A3B's 16 over 2), at a full head's share and a four-rank one.
#[test]
fn the_typed_attention_holds_the_bar() {
    let Some(cuda) = open() else { return };
    for (heads, kv_heads) in [(24usize, 2usize), (6, 1), (16, 2)] {
        let (context, groups) = (9000usize, heads / kv_heads);
        let counts = [1usize, 33, 700, 2047, GQA_GROUP_SELECTED];
        let tokens = counts.len();
        let width = heads * HEAD_DIM;
        let mut rng = Lcg(0x6174_746e ^ heads as u64);
        let q: Vec<f32> = (0..tokens * width).map(|_| rng.bf16(4.0)).collect();
        let gate: Vec<f32> = (0..tokens * width).map(|_| rng.bf16(3.0)).collect();
        let keys: Vec<f32> = (0..context * kv_heads * HEAD_DIM)
            .map(|_| rng.bf16(1.0))
            .collect();
        let values: Vec<f32> = (0..context * kv_heads * HEAD_DIM)
            .map(|_| rng.bf16(1.0))
            .collect();
        let mut selected = vec![0i32; tokens * MAX_SELECTED_TOKENS];
        let mut host = Vec::with_capacity(tokens * width);
        for (token, &count) in counts.iter().enumerate() {
            let picks: Vec<usize> = (0..count)
                .map(|_| (rng.next_u64() % context as u64) as usize)
                .collect();
            for (slot, &pick) in picks.iter().enumerate() {
                selected[token * MAX_SELECTED_TOKENS + slot] = pick as i32;
            }
            let attended = gqa::attend_rounded(
                &q[token * width..(token + 1) * width],
                (&keys, &values),
                (heads, kv_heads, HEAD_DIM),
                Some(&picks),
                round,
            );
            host.extend(
                attended
                    .iter()
                    .zip(&gate[token * width..(token + 1) * width])
                    .map(|(&out, &g)| round(out * round(1.0 / (1.0 + (-g).exp())))),
            );
        }
        let count: Vec<i32> = counts.iter().map(|&count| count as i32).collect();
        let to_bf16 = |v: &[f32]| v.iter().map(|&x| bf16::from_f32(x)).collect::<Vec<_>>();
        let (q_d, gate_d) = (upload(&cuda, &q), upload(&cuda, &gate));
        let (keys_d, values_d) = (
            upload(&cuda, &to_bf16(&keys)),
            upload(&cuda, &to_bf16(&values)),
        );
        let (selected_d, count_d) = (upload(&cuda, &selected), upload(&cuda, &count));
        let run = |name: &'static str, group: usize, shared: Option<u32>| {
            let out = upload(&cuda, &vec![f32::NAN; tokens * width]);
            let (_module, kernel) = match shared {
                Some(bytes) => cuda.load_named_shared(Image::TokenAttention.bytes(), name, bytes),
                None => cuda.load_named(Image::TokenAttention.bytes(), name),
            }
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            cuda.launch(
                kernel,
                ((heads / group) as u32, tokens as u32, 1),
                (256, 1, 1),
                &[
                    q_d.0,
                    gate_d.0,
                    keys_d.0,
                    values_d.0,
                    selected_d.0,
                    count_d.0,
                    out.0,
                    heads as u64,
                    kv_heads as u64,
                    HEAD_DIM as u64,
                    groups as u64,
                    MAX_SELECTED_TOKENS as u64,
                    1,
                ],
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            download::<f32>(&cuda, &out, tokens * width)
        };
        let device = run("token_attn", 1, None);
        assert_bar(
            &format!("typed token_attn, {heads}/{kv_heads} heads"),
            &host,
            &device,
            HEAD_DIM,
        );
        let mut checked = 0;
        for (group, name) in GQA_GROUP_KERNELS {
            if !groups.is_multiple_of(group) {
                continue;
            }
            checked += 1;
            let grouped = run(name, group, Some(gqa_group_shared_bytes(group)));
            assert_bar(
                &format!("typed {name}, {heads}/{kv_heads} heads"),
                &host,
                &grouped,
                HEAD_DIM,
            );
        }
        assert!(checked > 0, "no grouped body divides {groups} query groups");
        if gqa_mma_takes(true, groups, HEAD_DIM, GQA_GROUP_SELECTED) {
            let device = run(GQA_MMA_KERNEL, GQA_MMA_HEADS, Some(gqa_mma_shared_bytes()));
            assert_bar(
                &format!("typed {GQA_MMA_KERNEL}, {heads}/{kv_heads} heads"),
                &host,
                &device,
                HEAD_DIM,
            );
        }
    }
}

/// The typed bodies' times over a 128-row prompt chunk at Qwen4-35B-A3B's shape (16 over 2 heads,
/// 2,048 picked positions of a 33,661-token context in 512 blocks of four), the rows' picks
/// sharing none, half or nine tenths of their blocks. Run with `cargo test --release -p
/// sparkflash-ops --test gqa_typed_device -- --ignored measure_the_typed_attention_bodies
/// --nocapture`.
#[test]
#[ignore = "a timing, not a check"]
fn measure_the_typed_attention_bodies() {
    let Some(cuda) = open() else { return };
    let (heads, kv_heads, tokens, context) = (16usize, 2usize, 128usize, 33_661usize);
    let (groups, width, pools) = (heads / kv_heads, heads * HEAD_DIM, context / 4);
    let mut rng = Lcg(0x6d65_6173);
    let q: Vec<f32> = (0..tokens * width).map(|_| rng.bf16(4.0)).collect();
    let gate: Vec<f32> = (0..tokens * width).map(|_| rng.bf16(3.0)).collect();
    let keys: Vec<bf16> = (0..context * kv_heads * HEAD_DIM)
        .map(|_| bf16::from_f32(rng.next()))
        .collect();
    let (q_d, gate_d) = (upload(&cuda, &q), upload(&cuda, &gate));
    let keys_d = upload(&cuda, &keys);
    let values_d = upload(&cuda, &keys);
    let out = upload(&cuda, &vec![0.0f32; tokens * width]);
    for overlap in [0.0f64, 0.5, 0.9] {
        let common: Vec<usize> = {
            let mut set: Vec<usize> = (0..512)
                .map(|_| (rng.next_u64() % pools as u64) as usize)
                .collect();
            set.sort_unstable();
            set.dedup();
            set
        };
        let mut selected = vec![0i32; tokens * MAX_SELECTED_TOKENS];
        let mut count = vec![0i32; tokens];
        for token in 0..tokens {
            let mut set: Vec<usize> = common
                .iter()
                .copied()
                .filter(|_| (rng.next_u64() % 1000) as f64 / 1000.0 < overlap)
                .collect();
            while set.len() < 512 {
                set.push((rng.next_u64() % pools as u64) as usize);
                set.sort_unstable();
                set.dedup();
            }
            for (slot, position) in set.iter().flat_map(|&p| 4 * p..4 * p + 4).enumerate() {
                selected[token * MAX_SELECTED_TOKENS + slot] = position as i32;
            }
            count[token] = (set.len() * 4) as i32;
        }
        let (selected_d, count_d) = (upload(&cuda, &selected), upload(&cuda, &count));
        let mut line = format!("overlap {overlap:.1}:");
        let mut bodies: Vec<(usize, &'static str, u32)> = GQA_GROUP_KERNELS
            .iter()
            .filter(|&&(group, _)| groups.is_multiple_of(group))
            .map(|&(group, name)| (group, name, gqa_group_shared_bytes(group)))
            .collect();
        bodies.push((GQA_MMA_HEADS, GQA_MMA_KERNEL, gqa_mma_shared_bytes()));
        for (group, name, bytes) in bodies {
            let (_module, kernel) = cuda
                .load_named_shared(Image::TokenAttention.bytes(), name, bytes)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pass = || {
                cuda.launch(
                    kernel,
                    ((heads / group) as u32, tokens as u32, 1),
                    (256, 1, 1),
                    &[
                        q_d.0,
                        gate_d.0,
                        keys_d.0,
                        values_d.0,
                        selected_d.0,
                        count_d.0,
                        out.0,
                        heads as u64,
                        kv_heads as u64,
                        HEAD_DIM as u64,
                        groups as u64,
                        MAX_SELECTED_TOKENS as u64,
                        1,
                    ],
                )
                .expect("launch");
            };
            pass();
            cuda.synchronize().expect("sync");
            let runs = 20;
            let started = std::time::Instant::now();
            for _ in 0..runs {
                pass();
            }
            cuda.synchronize().expect("sync");
            let us = started.elapsed().as_secs_f64() / f64::from(runs) * 1e6;
            line.push_str(&format!(" {name} {us:.0} us;"));
        }
        println!("{line}");
    }
}

/// The typed index scores on tensor cores (`token_qsa_scores_mma`) against the scalar body
/// and an f64 host sum, on BF16 queries and pooled keys at Qwen4's indexer (four heads of 128,
/// pools of four). The bar, written before the first run: both bodies write exactly the pools
/// each row sees and nothing past them; every score is within 2^-20 of its terms' magnitude of
/// the host's (each dot's f32 sum is the only difference: the head fold and the divide are the
/// scalar body's); and the tensor-core body is no further from the host than four times the
/// scalar body's worst.
#[test]
fn the_typed_index_scores_on_tensor_cores_hold_the_host() {
    use sparkflash_ops::indexer::{
        IndexerPass, QSA_MMA_DIM, QSA_MMA_HEADS, QSA_MMA_KERNEL, qsa_mma_takes,
    };
    let Some(cuda) = open() else { return };
    let (heads, dim, ratio) = (QSA_MMA_HEADS, QSA_MMA_DIM, 4usize);
    assert!(qsa_mma_takes(true, heads, dim) && !qsa_mma_takes(false, heads, dim));
    let mut rng = Lcg(0x0071_7361_5f6d_6d61);
    let (_, scalar) = cuda
        .load_named(Image::TokenAttention.bytes(), "token_qsa_scores")
        .expect("token_qsa_scores");
    let (_, mma) = cuda
        .load_named(Image::TokenAttention.bytes(), QSA_MMA_KERNEL)
        .expect(QSA_MMA_KERNEL);
    for (position, rows) in [(4000usize, 128usize), (0, 77), (8190, 33), (130, 128)] {
        let pass = IndexerPass::new(position, rows, ratio);
        let pools = pass.pools().max(1);
        let stride = pools.next_multiple_of(64) + 64;
        let queries: Vec<f32> = (0..rows * heads * dim).map(|_| rng.bf16(1.5)).collect();
        let keys: Vec<f32> = (0..(pools + 16) * dim).map(|_| rng.bf16(1.5)).collect();
        let q = upload::<f32>(&cuda, &queries);
        let k = upload::<f32>(&cuda, &keys);
        let sentinel = f32::from_bits(0x7FC0_1234);
        let run =
            |kernel, launch: ((u32, u32, u32), (u32, u32, u32)), args: &dyn Fn(u64) -> Vec<u64>| {
                let out = upload::<f32>(&cuda, &vec![sentinel; rows * stride]);
                cuda.launch(kernel, launch.0, launch.1, &args(out.0))
                    .expect("score launch");
                download::<f32>(&cuda, &out, rows * stride)
            };
        let scalar_out = run(scalar, pass.scores(), &|out| {
            vec![
                q.0,
                k.0,
                out,
                position as u64,
                heads as u64,
                dim as u64,
                ratio as u64,
                stride as u64,
            ]
        });
        let mma_out = run(mma, pass.scores_mma(), &|out| {
            vec![
                q.0,
                k.0,
                out,
                position as u64,
                rows as u64,
                ratio as u64,
                stride as u64,
            ]
        });
        let (mut worst_scalar, mut worst_mma, mut equal, mut written) = (0.0f64, 0.0f64, 0, 0);
        for row in 0..rows {
            let sees = (position + row + 1) / ratio;
            for pool in 0..stride {
                let (s, m) = (
                    scalar_out[row * stride + pool],
                    mma_out[row * stride + pool],
                );
                if pool >= sees {
                    assert!(
                        s.to_bits() == sentinel.to_bits() && m.to_bits() == sentinel.to_bits(),
                        "row {row} pool {pool}: written past the {sees} pools the row sees"
                    );
                    continue;
                }
                written += 1;
                let (mut score, mut magnitude) = (0.0f64, 0.0f64);
                for head in 0..heads {
                    let query = &queries[(row * heads + head) * dim..][..dim];
                    let key = &keys[pool * dim..][..dim];
                    let dot: f64 = query
                        .iter()
                        .zip(key)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    magnitude += query
                        .iter()
                        .zip(key)
                        .map(|(&a, &b)| f64::from(a * b).abs())
                        .sum::<f64>();
                    score += dot.max(0.0);
                }
                let root = (dim as f64).sqrt();
                let (score, bar) = (score / root, magnitude / root * f64::powi(2.0, -20));
                let (es, em) = (
                    (f64::from(s) - score).abs() / bar,
                    (f64::from(m) - score).abs() / bar,
                );
                assert!(
                    es <= 1.0 && em <= 1.0,
                    "row {row} pool {pool}: scalar {s}, tensor cores {m}, host {score} (bar {bar:.3e})"
                );
                worst_scalar = worst_scalar.max(es);
                worst_mma = worst_mma.max(em);
                equal += usize::from(s.to_bits() == m.to_bits());
            }
        }
        println!(
            "{rows} rows at {position}: {written} scores, {equal} equal the scalar body's; worst \
             {worst_scalar:.3} (scalar) and {worst_mma:.3} (tensor cores) of the bar"
        );
        assert!(written > 0, "{rows} rows at {position}: nothing scored");
        assert!(
            worst_mma <= 4.0 * worst_scalar.max(1e-3),
            "the tensor-core scores sit {worst_mma:.3} of the bar from the host's, the scalar \
             body's {worst_scalar:.3}"
        );
    }
}

/// The shared tensor-core body's arithmetic on the host (shared_attn_mma_sm121.cuh with
/// PLANES = 1 and CHUNKED, Laguna's attention held to its FlashAttention arithmetic, D242, and doc 12 L5): the FlashAttention-2 recurrence over
/// the 32-key tiles at absolute multiples of 32 from the tile holding a row's first key, the
/// rescale and the f32 denominator of the unrounded weights (each thread's quarter folded in
/// pairs at the end of a chunk), and the value sum over the weights narrowed to BF16; each
/// [GROUPED_MMA_CHUNK_KEYS] chunk from an empty state, the chunks merged in ascending order
/// (products and sums rounded one at a time, a chunk with no live key skipped), then divided.
/// One row of `heads` heads at position `at`; the f32 sum orders of the MMAs are the host's own.
///
/// [GROUPED_MMA_CHUNK_KEYS]: sparkflash_ops::calls::GROUPED_MMA_CHUNK_KEYS
fn attend_tiles(
    query: &[f32],
    (keys, values): (&[f32], &[f32]),
    (heads, kv_heads, head_dim): (usize, usize, usize),
    (at, window): (usize, usize),
) -> Vec<f32> {
    const KEYS: usize = 32;
    let chunk_keys = sparkflash_ops::calls::GROUPED_MMA_CHUNK_KEYS;
    let kv_width = kv_heads * head_dim;
    let scale = (head_dim as f32).sqrt().recip();
    let first = if window > 0 && at + 1 > window {
        at + 1 - window
    } else {
        0
    };
    let mut out = vec![0.0f32; heads * head_dim];
    for head in 0..heads {
        let kv_head = head / (heads / kv_heads);
        let q = &query[head * head_dim..(head + 1) * head_dim];
        let (mut merged_max, mut merged_sum) = (f32::NEG_INFINITY, 0.0f32);
        let mut merged = vec![0.0f32; head_dim];
        let mut base = first / KEYS * KEYS;
        while base <= at {
            // One chunk from an empty state.
            let (mut max, mut quarters) = (f32::NEG_INFINITY, [0.0f32; 4]);
            let mut sum = vec![0.0f32; head_dim];
            let end = (base / chunk_keys + 1) * chunk_keys;
            while base <= at && base < end {
                let mut scores = [f32::NEG_INFINITY; KEYS];
                for (slot, score) in scores.iter_mut().enumerate() {
                    let key = base + slot;
                    if key <= at && (window == 0 || key + window > at) {
                        let row = &keys[key * kv_width + kv_head * head_dim..][..head_dim];
                        *score = q.iter().zip(row).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                }
                let next = scores.iter().copied().fold(max, f32::max);
                let shift = if next == f32::NEG_INFINITY { 0.0 } else { next };
                let rescale = (max - shift).exp();
                let weights = scores.map(|score| (score - shift).exp());
                for (t4, quarter) in quarters.iter_mut().enumerate() {
                    let mut part = 0.0f32;
                    for n in 0..4 {
                        part += weights[8 * n + 2 * t4] + weights[8 * n + 2 * t4 + 1];
                    }
                    *quarter = *quarter * rescale + part;
                }
                for slot in &mut sum {
                    *slot *= rescale;
                }
                for (slot, &weight) in weights.iter().enumerate() {
                    let key = base + slot;
                    if weight == 0.0 || key > at {
                        continue;
                    }
                    let row = &values[key * kv_width + kv_head * head_dim..][..head_dim];
                    let weight = round(weight);
                    for (out, value) in sum.iter_mut().zip(row) {
                        *out += weight * value;
                    }
                }
                max = next;
                base += KEYS;
            }
            if max == f32::NEG_INFINITY {
                continue;
            }
            let denominator = (quarters[0] + quarters[1]) + (quarters[2] + quarters[3]);
            if merged_max == f32::NEG_INFINITY {
                (merged_max, merged_sum) = (max, denominator);
                merged.copy_from_slice(&sum);
                continue;
            }
            let top = merged_max.max(max);
            let (a, b) = ((merged_max - top).exp(), (max - top).exp());
            merged_sum = merged_sum * a + denominator * b;
            for (merged, value) in merged.iter_mut().zip(&sum) {
                *merged = *merged * a + value * b;
            }
            merged_max = top;
        }
        for (out, value) in out[head * head_dim..(head + 1) * head_dim]
            .iter_mut()
            .zip(&merged)
        {
            *out = round(value / merged_sum);
        }
    }
    out
}

/// Laguna's tensor-core attention (`gqa_attn_mma{D}`, doc 12 L3): the release's full and
/// sliding layers at world 4 (12 and 18 query heads over 2, head 128, a 512-key window), the head
/// gate and the channel gate, the tiny's head of 16 and the body's widest group (16), each a
/// prompt chunk behind a cached prefix and one decode row, so the window cuts into the cache and
/// the causal edge falls inside a chunk. The body holds the share bar against its own arithmetic
/// on the host ([attend_tiles], then the own gate's narrowed softplus), every row within two BF16
/// ulps: the MMA sums a score in its own order, an f32 ulp from the host's, and where that tips a
/// large weight across a BF16 step its whole head row moves by up to that step (the first ulp),
/// before the output's own rounding (the second). Against the host engine's eager arithmetic
/// (`gqa::attend_rounded`, the normalised weights narrowed) every row stays within the same two
/// ulps: the two narrow different weights, so their bits part on about half the values (D242: Laguna's attention held to its FlashAttention arithmetic).
#[test]
fn the_laguna_tensor_core_attention_holds_the_bar() {
    use sparkflash_ops::calls::{GroupedMma, grouped_mma_shared_bytes, grouped_mma_symbol};
    let Some(cuda) = open() else { return };
    let softplus = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
    // (head, heads, kv heads, window, gate span in channels: the head's own or 1)
    let cases = [
        (128usize, 18usize, 2usize, 512usize, 128usize),
        (128, 12, 2, 0, 128),
        (128, 18, 2, 512, 1),
        (16, 6, 2, 16, 16),
        (64, 32, 2, 0, 64),
        (128, 32, 2, 0, 128),
    ];
    for (head_dim, heads, kv_heads, window, span) in cases {
        for (position, tokens) in [(600usize, 40usize), (1500, 1), (0, 33), (2040, 20)] {
            let rows = position + tokens;
            let width = heads * head_dim;
            let gate_width = width / span;
            let mut rng = Lcg(0x6c61_6775 ^ (heads * head_dim + position) as u64);
            let q: Vec<f32> = (0..tokens * width).map(|_| rng.bf16(4.0)).collect();
            let gate: Vec<f32> = (0..tokens * gate_width).map(|_| rng.bf16(3.0)).collect();
            let keys: Vec<f32> = (0..rows * kv_heads * head_dim)
                .map(|_| rng.bf16(1.0))
                .collect();
            let values: Vec<f32> = (0..rows * kv_heads * head_dim)
                .map(|_| rng.bf16(1.0))
                .collect();
            let gated = |token: usize, attended: Vec<f32>| {
                attended
                    .into_iter()
                    .enumerate()
                    .map(|(channel, out)| {
                        let g = gate[token * gate_width + channel / span];
                        round(out * round(softplus(g)))
                    })
                    .collect::<Vec<_>>()
            };
            let (mut tiled, mut eager) = (Vec::new(), Vec::new());
            for token in 0..tokens {
                let at = position + token;
                let query = &q[token * width..(token + 1) * width];
                let shape = (heads, kv_heads, head_dim);
                let attended = attend_tiles(query, (&keys, &values), shape, (at, window));
                tiled.extend(gated(token, attended));
                let first = if window == 0 {
                    0
                } else {
                    (at + 1).saturating_sub(window)
                };
                let picks: Vec<usize> = (first..=at).collect();
                let attended =
                    gqa::attend_rounded(query, (&keys, &values), shape, Some(&picks), round);
                eager.extend(gated(token, attended));
            }
            let to_bf16 = |v: &[f32]| v.iter().map(|&x| bf16::from_f32(x)).collect::<Vec<_>>();
            let (q_d, gate_d) = (upload(&cuda, &q), upload(&cuda, &gate));
            let (keys_d, values_d) = (
                upload(&cuda, &to_bf16(&keys)),
                upload(&cuda, &to_bf16(&values)),
            );
            let out = upload(&cuda, &vec![f32::NAN; tokens * width]);
            let name = grouped_mma_symbol(head_dim).expect("a tensor-core head");
            let (_module, kernel) = cuda
                .load_named_shared(
                    Image::TokenAttention.bytes(),
                    name,
                    grouped_mma_shared_bytes(heads / kv_heads, head_dim),
                )
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let call = GroupedMma {
                query: q_d.0,
                keys: keys_d.0,
                values: values_d.0,
                gate: gate_d.0,
                out: out.0,
                position,
                tokens,
                heads,
                kv_heads,
                window,
                q_stride: width,
                out_stride: width,
                gate_stride: gate_width,
                gate_span: span,
                partials: 0,
                splits: 0,
            }
            .call();
            cuda.launch(kernel, call.grid, call.block, &call.args)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let device = download::<f32>(&cuda, &out, tokens * width);
            let what = format!(
                "{name}, {heads}/{kv_heads} heads, window {window}, span {span}, {tokens} rows \
                 at {position}"
            );
            assert_bar_within(&what, &tiled, &device, head_dim, 2.0 * ROW_BAR);
            let worst = eager
                .chunks(head_dim)
                .zip(device.chunks(head_dim))
                .map(|(e, d)| relative_l2(d, e))
                .fold(0.0f64, f64::max);
            println!("{what}: worst row {worst:.3e} from the eager host's");
            assert!(
                worst <= 2.0 * ROW_BAR,
                "{what}: a row is {worst:.3e} from the eager host's, past two BF16 ulps"
            );
        }
    }
}

/// Laguna's tensor-core attention takes a row's bits from its keys alone (doc 12 L5): over a
/// context of four key chunks, with and without a window, a prompt launch of 40 rows, each row
/// decoded alone with every chunk merged in its block, each row decoded alone a block a chunk
/// and the combine, and a verify block of 16 rows a block a chunk give every row the same bits.
#[test]
fn the_laguna_tensor_core_attention_takes_the_same_bits_however_it_is_launched() {
    use sparkflash_ops::calls::{
        GROUPED_MMA_CHUNK_KEYS, GroupedMma, grouped_mma_combine_symbol, grouped_mma_shared_bytes,
        grouped_mma_symbol,
    };
    let Some(cuda) = open() else { return };
    // (head, heads, kv heads, window, gate span)
    let cases = [
        (128usize, 18usize, 2usize, 0usize, 128usize),
        (128, 18, 2, 1500, 1),
        (16, 6, 2, 700, 16),
        (256, 8, 2, 0, 256),
    ];
    let (position, tokens) = (3 * GROUPED_MMA_CHUNK_KEYS + 600 - 40, 40usize);
    for (head_dim, heads, kv_heads, window, span) in cases {
        let rows = position + tokens;
        let (width, gate_width) = (heads * head_dim, heads * head_dim / span);
        let mut rng = Lcg(0x6c35_0000 ^ (heads * head_dim + window) as u64);
        let q: Vec<f32> = (0..tokens * width).map(|_| rng.bf16(4.0)).collect();
        let gate: Vec<f32> = (0..tokens * gate_width).map(|_| rng.bf16(3.0)).collect();
        let cache = |rng: &mut Lcg| {
            (0..rows * kv_heads * head_dim)
                .map(|_| bf16::from_f32(rng.bf16(1.0)))
                .collect::<Vec<_>>()
        };
        let (keys, values) = (cache(&mut rng), cache(&mut rng));
        let (q_d, gate_d) = (upload(&cuda, &q), upload(&cuda, &gate));
        let (keys_d, values_d) = (upload(&cuda, &keys), upload(&cuda, &values));
        let name = grouped_mma_symbol(head_dim).expect("a tensor-core head");
        let combine_name = grouped_mma_combine_symbol(head_dim).expect("a combine");
        let (_module, kernel) = cuda
            .load_named_shared(
                Image::TokenAttention.bytes(),
                name,
                grouped_mma_shared_bytes(heads / kv_heads, head_dim),
            )
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let (_combine_module, combine) = cuda
            .load_named(Image::TokenAttention.bytes(), combine_name)
            .unwrap_or_else(|error| panic!("{combine_name}: {error}"));
        let chunks = GroupedMma::chunks(position, 16, window);
        let partials = upload(
            &cuda,
            &vec![f32::NAN; GroupedMma::partial_floats(16, heads, head_dim, chunks.max(1))],
        );
        // `count` rows from row `from` of the prompt, split or walked.
        let run = |from: usize, count: usize, split: bool| {
            let out = upload(&cuda, &vec![f32::NAN; count * width]);
            let splits = if split {
                GroupedMma::chunks(position + from, count, window)
            } else {
                0
            };
            let call = GroupedMma {
                query: q_d.0 + (from * width * 4) as u64,
                keys: keys_d.0,
                values: values_d.0,
                gate: gate_d.0 + (from * gate_width * 4) as u64,
                out: out.0,
                position: position + from,
                tokens: count,
                heads,
                kv_heads,
                window,
                q_stride: width,
                out_stride: width,
                gate_stride: gate_width,
                gate_span: span,
                partials: if split { partials.0 } else { 0 },
                splits,
            };
            let body = call.call();
            cuda.launch(kernel, body.grid, body.block, &body.args)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            if split {
                let merge = call.combine(head_dim);
                cuda.launch(combine, merge.grid, merge.block, &merge.args)
                    .unwrap_or_else(|error| panic!("{combine_name}: {error}"));
            }
            (download::<f32>(&cuda, &out, count * width), splits)
        };
        let (prompt, _) = run(0, tokens, false);
        let what = format!("{name}, {heads}/{kv_heads} heads, window {window}, span {span}");
        assert!(
            prompt.iter().all(|x| x.is_finite()),
            "{what}: the prompt launch left a row unwritten"
        );
        let (verify, verify_splits) = run(tokens - 16, 16, true);
        assert!(verify_splits > 1, "{what}: the verify block took one chunk");
        let mut differ = Vec::new();
        for token in 0..tokens {
            let want = &prompt[token * width..(token + 1) * width];
            let (walked, _) = run(token, 1, false);
            let (split, splits) = run(token, 1, true);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            if bits(&walked) != bits(want) {
                differ.push(format!("row {token} walked"));
            }
            if bits(&split) != bits(want) {
                differ.push(format!("row {token} split over {splits}"));
            }
            if let Some(at) = token.checked_sub(tokens - 16)
                && bits(&verify[at * width..(at + 1) * width]) != bits(want)
            {
                differ.push(format!("row {token} in the verify block"));
            }
        }
        println!("{what}: {tokens} rows at {position}, verify over {verify_splits} chunks");
        assert!(
            differ.is_empty(),
            "{what}: bits differ from the prompt's: {differ:?}"
        );
    }
}
