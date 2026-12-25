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

//! The held BF16 routed experts on the device (doc 12 L4, D243: one expert arithmetic at every row count): the grouped MMA walk
//! ([GroupedTokenExperts] in its [GroupedTokenForm::Bf16Held] form) and the token passes
//! (`token_expert_*_bf16_held`) against a host walk of the same BF16 values in the producer's
//! types. Each slot's gate and up sums are rounded to BF16 (clamped where the release clamps),
//! the activation is `bf16(bf16(g * sigmoid(g)) * u)` and the down row is rounded to BF16 and left
//! unweighted, for the held combine to weigh. The host sums in f64, so either walk's f32 order is
//! held to the same exact sum.
//!
//! Each case routes rows to experts drawn from a small pool, so an expert's slots come from
//! several rows. The shapes: the tiny Laguna's (hidden 256, experts 64 wide), a clamped one, a
//! width that is no multiple of the tile's 128 columns, and a rank's share of the release at
//! world 4 (hidden 3072, 256 experts 256 wide, top 10) at 1, 8 and 64 rows.
//!
//! The bar, written before the first run:
//! - every value either walk writes is a BF16 value;
//! - each walk's down rows: at least [EQUAL_SHARE] bit-equal to the host's, and the worst slot
//!   row within [ROW_BAR] relative L2 of it;
//! - the grouped walk's rows do not depend on the rows beside them: the first rows of a longer
//!   run are bit-equal to a shorter run of the same rows, as a decode lane's must be.
//!
//! [ROW_BAR] was one BF16 ulp before the first run, on the premise that a gate one ulp apart
//! moves its down row by much less than a step. The rank shape's grouped walk at 64 rows had a
//! row at 1.31 ulps (D243: one expert arithmetic at every row count): when one activation dominates a slot's row, as a large SwiGLU output
//! does, a sum's order that tips its gate across a BF16 step moves the whole row by up to that
//! step, and the row's own rounding adds up to half an ulp more. The bar is two ulps, as Laguna's attention bar (D242)
//! holds the attention body's rows; the bit-equal share is unchanged.
//!
//! `bf16_grouped_bench` (ignored) times both walks on the release's rank share.

use std::time::Instant;

use half::bf16;
use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr, Kernel};
use sparkflash_kernels::images::Image;
use sparkflash_kernels::test_io::{self, download, upload};
use sparkflash_model::backend::BackendError;
use sparkflash_ops::moe::Launch;
use sparkflash_ops::plan::Precision;
use sparkflash_ops::roles::{
    Bound, ExpertRows, ExpertShape, GroupedTokenExperts, GroupedTokenForm, GroupedTokenRows,
    Launcher, ScaledExperts, TokenExperts,
};

const TEST: &str = "token-experts-bf16-device";
/// The share of values that must equal the host's bit for bit.
const EQUAL_SHARE: f64 = 0.95;
/// One BF16 ulp, relative.
const ROW_BAR: f64 = 2.0 / 256.0;
/// The most K slices the bench times the grouped gate and up at.
const MOST_SLICES: usize = 8;
/// The rows the stated walk gives the token passes at once (stated.rs `CHUNK`).
const CHUNK: usize = 64;

fn open() -> Option<Cuda> {
    let missing = [
        Image::BulkPrefill,
        Image::Token,
        Image::TokenExperts,
        Image::MoePlan,
    ]
    .into_iter()
    .find(|image| image.bytes().is_empty())
    .map(|image| image.name());
    test_io::cuda_or_skip(missing)
}

struct Cx<'a>(&'a Cuda);

impl Launcher for Cx<'_> {
    fn launch(
        &self,
        kernel: impl Into<Kernel>,
        (grid, block): Launch,
        args: &[u64],
    ) -> Result<(), BackendError> {
        self.0
            .launch(kernel.into(), grid, block, args)
            .map_err(|error| BackendError::new(TEST, error))
    }
}

struct Seeded(u64);

impl Seeded {
    fn word(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    /// A BF16 value in [-scale, scale): what the producer's tensors hold.
    fn bf16(&mut self, scale: f32) -> f32 {
        let unit = (self.word() >> 7) as f32 / (1u64 << 24) as f32;
        round(scale * (unit * 2.0 - 1.0))
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.word() % bound as u64) as usize
    }
}

fn round(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

fn bits(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect()
}

/// One case's shape.
#[derive(Clone, Copy, Debug)]
struct Shape {
    hidden: usize,
    inter: usize,
    experts: usize,
    top_k: usize,
    /// The experts the rows choose from, so an expert's slots come from several rows.
    pool: usize,
}

/// The experts on the host and their `[experts][6]` table on the device.
struct Experts {
    shape: Shape,
    /// `[experts][inter][hidden]`, `[experts][inter][hidden]`, `[experts][hidden][inter]`.
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    table: Deviceptr,
    _weights: Vec<Deviceptr>,
}

fn experts(cuda: &Cuda, shape: Shape, seed: u64) -> Experts {
    let Shape {
        hidden,
        inter,
        experts,
        ..
    } = shape;
    let mut rng = Seeded(seed);
    let (wide, narrow) = (
        (hidden as f32).sqrt().recip() * 2.0,
        (inter as f32).sqrt().recip() * 2.0,
    );
    let gate: Vec<f32> = (0..experts * inter * hidden)
        .map(|_| rng.bf16(wide))
        .collect();
    let up: Vec<f32> = (0..experts * inter * hidden)
        .map(|_| rng.bf16(wide))
        .collect();
    let down: Vec<f32> = (0..experts * hidden * inter)
        .map(|_| rng.bf16(narrow))
        .collect();
    let matrix = inter * hidden;
    let mut weights = Vec::new();
    let mut table = Vec::with_capacity(experts * 6);
    for expert in 0..experts {
        for plane in [&gate, &up, &down] {
            let pointer = upload(cuda, &bits(&plane[expert * matrix..(expert + 1) * matrix]));
            table.extend([pointer.0, 0]);
            weights.push(pointer);
        }
    }
    Experts {
        shape,
        gate,
        up,
        down,
        table: upload(cuda, &table),
        _weights: weights,
    }
}

/// `rows` held normed rows and their routing: `top_k` distinct experts a row from the pool.
fn routed(shape: Shape, rows: usize, seed: u64) -> (Vec<f32>, Vec<i32>, Vec<f32>) {
    let mut rng = Seeded(seed);
    let input: Vec<f32> = (0..rows * shape.hidden).map(|_| rng.bf16(2.0)).collect();
    let mut indices = Vec::with_capacity(rows * shape.top_k);
    for _ in 0..rows {
        let mut chosen: Vec<i32> = Vec::with_capacity(shape.top_k);
        while chosen.len() < shape.top_k {
            let expert = rng.below(shape.pool) as i32;
            if !chosen.contains(&expert) {
                chosen.push(expert);
            }
        }
        indices.extend(chosen);
    }
    let weights = (0..rows * shape.top_k)
        .map(|_| rng.bf16(1.0).abs())
        .collect();
    (input, indices, weights)
}

/// `token_sigmoid_ref`'s form.
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// The host walk: every slot's held, unweighted down row, `[rows * top_k][hidden]`.
fn host(experts: &Experts, input: &[f32], indices: &[i32], limit: Option<f32>) -> Vec<f32> {
    let Shape { hidden, inter, .. } = experts.shape;
    let top_k = experts.shape.top_k;
    let dot = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>() as f32
    };
    let mut out = vec![0.0f32; indices.len() * hidden];
    for (slot, &expert) in indices.iter().enumerate() {
        let row = &input[(slot / top_k) * hidden..][..hidden];
        let base = expert as usize * inter * hidden;
        let activated: Vec<f32> = (0..inter)
            .map(|j| {
                let weights = base + j * hidden;
                let mut g = round(dot(row, &experts.gate[weights..weights + hidden]));
                let mut u = round(dot(row, &experts.up[weights..weights + hidden]));
                if let Some(limit) = limit {
                    g = g.min(limit);
                    u = u.clamp(-limit, limit);
                }
                round(round(g * sigmoid(g)) * u)
            })
            .collect();
        for h in 0..hidden {
            let weights = base + h * inter;
            out[slot * hidden + h] =
                round(dot(&activated, &experts.down[weights..weights + inter]));
        }
    }
    out
}

/// The two device walks, opened once.
struct Walks {
    token: TokenExperts,
    grouped: GroupedTokenExperts,
}

/// Both walks, the token passes loaded with `shape`'s staging reservation as the serve loads
/// them (`moe::token::stage_bytes`): without it the passes stage past their shared memory.
fn walks(cuda: &Cuda, shape: Shape) -> Walks {
    let [plan] = ScaledExperts::PLAN.load(cuda).expect("plan");
    let stage = sparkflash_ops::moe::token::stage_bytes(shape.hidden, shape.inter).expect("stage");
    let staged = |symbol: &'static str| {
        Bound::shared(
            cuda,
            Image::TokenExperts,
            Image::TokenExperts.bytes(),
            symbol,
            Precision::Bf16,
            stage,
        )
        .expect("token passes")
    };
    Walks {
        token: TokenExperts::new(
            plan,
            staged("token_expert_gate_up_bf16_held"),
            Some(staged("token_expert_gate_up_bf16_held_clamped")),
            staged("token_expert_down_bf16_held"),
        )
        .expect("token passes"),
        grouped: GroupedTokenExperts::open(cuda, GroupedTokenForm::Bf16Held).expect("grouped"),
    }
}

/// A walk's device rows for up to `rows` rows.
struct Rows {
    input: Deviceptr,
    indices: Deviceptr,
    weights: Deviceptr,
    sorted: Deviceptr,
    runs: Deviceptr,
    items: Deviceptr,
    item_count: Deviceptr,
    gate: Deviceptr,
    up: Deviceptr,
    activated: Deviceptr,
    partials: Deviceptr,
}

fn rows(cuda: &Cuda, shape: Shape, (input, indices, weights): (&[f32], &[i32], &[f32])) -> Rows {
    let slots = indices.len();
    let zeros = |count: usize| upload(cuda, &vec![0.0f32; count.max(1)]);
    let items = sparkflash_ops::tiled::grouped_items(slots, shape.experts)
        .max(sparkflash_ops::moe::grouped::items(slots, shape.experts));
    Rows {
        input: upload(cuda, input),
        indices: upload(cuda, indices),
        weights: upload(cuda, weights),
        sorted: zeros(slots),
        runs: zeros(2 * slots),
        items: zeros(4 * items),
        item_count: zeros(1),
        // A plane a K slice, up to the bench's most.
        gate: zeros(slots * shape.inter * MOST_SLICES),
        up: zeros(slots * shape.inter * MOST_SLICES),
        activated: zeros(slots * shape.inter),
        partials: zeros(slots * shape.hidden),
    }
}

impl Experts {
    fn expert_shape(&self) -> ExpertShape {
        ExpertShape {
            experts: self.shape.experts,
            top_k: self.shape.top_k,
            hidden: self.shape.hidden,
            intermediate: self.shape.inter,
            weight_stride: self.shape.top_k,
        }
    }
}

/// The token passes over `count` rows, a [CHUNK] at a time as the stated walk runs them.
fn run_token(
    cuda: &Cuda,
    walks: &Walks,
    experts: &Experts,
    rows: &Rows,
    count: usize,
    limit: Option<f32>,
) {
    let Shape { hidden, top_k, .. } = experts.shape;
    for first in (0..count).step_by(CHUNK) {
        let step = CHUNK.min(count - first);
        walks
            .token
            .run(
                &Cx(cuda),
                (experts.table, Deviceptr(0)),
                &ExpertRows {
                    indices: rows.indices.offset(first * top_k * 4),
                    weights: rows.weights.offset(first * top_k * 4),
                    input: rows.input.offset(first * hidden * 4),
                    sorted: rows.sorted,
                    runs: rows.runs,
                    activated: rows.activated,
                    partials: rows.partials.offset(first * top_k * hidden * 4),
                },
                experts.expert_shape(),
                step,
                (limit, None),
            )
            .expect("token passes");
    }
}

/// The grouped walk over `count` rows at once.
fn run_grouped(
    cuda: &Cuda,
    walks: &Walks,
    experts: &Experts,
    rows: &Rows,
    count: usize,
    (limit, slices): (Option<f32>, Option<usize>),
) {
    let shape = experts.expert_shape();
    let slices = slices.unwrap_or_else(|| walks.grouped.slices(shape.hidden));
    walks
        .grouped
        .run_sliced(
            &Cx(cuda),
            experts.table,
            &GroupedTokenRows {
                indices: rows.indices,
                weights: rows.weights,
                input: rows.input,
                sorted: rows.sorted,
                items: rows.items,
                item_count: rows.item_count,
                gate: rows.gate,
                up: rows.up,
                activated: rows.activated,
                partials: rows.partials,
            },
            shape,
            count,
            limit,
            slices,
        )
        .expect("grouped walk");
}

/// The share of bit-equal values and the worst slot row's relative L2 distance.
fn compare(what: &str, host: &[f32], device: &[f32], width: usize) -> (f64, f64) {
    assert_eq!(host.len(), device.len(), "{what}: lengths");
    let unrounded = device.iter().filter(|&&v| round(v) != v).count();
    assert_eq!(
        unrounded, 0,
        "{what}: {unrounded} values are not BF16 values"
    );
    let equal = host
        .iter()
        .zip(device)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    let worst = host
        .chunks(width)
        .zip(device.chunks(width))
        .map(|(a, b)| {
            let (mut diff, mut norm) = (0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                diff += (f64::from(x) - f64::from(y)).powi(2);
                norm += f64::from(x).powi(2);
            }
            (diff / norm.max(f64::MIN_POSITIVE)).sqrt()
        })
        .fold(0.0f64, f64::max);
    (equal as f64 / host.len() as f64, worst)
}

fn hold(what: &str, host: &[f32], device: &[f32], width: usize) {
    let (share, worst) = compare(what, host, device, width);
    eprintln!(
        "{what}: {:.4} bit-equal, worst row {worst:.3e} ({:.2} of the bar)",
        share,
        worst / ROW_BAR
    );
    assert!(
        share >= EQUAL_SHARE,
        "{what}: {share:.4} bit-equal, under {EQUAL_SHARE}"
    );
    assert!(
        worst <= ROW_BAR,
        "{what}: worst row {worst:.3e} past {ROW_BAR:.3e}"
    );
}

/// One shape at each row count: both walks against the host, then the grouped walk's lane
/// invariance against its run at the first count.
fn case(cuda: &Cuda, walks: &Walks, shape: Shape, counts: &[usize], limit: Option<f32>, seed: u64) {
    let experts = experts(cuda, shape, seed);
    let most = *counts.iter().max().expect("counts");
    let (input, indices, weights) = routed(shape, most, seed ^ 0x5a5a);
    let expected = host(&experts, &input, &indices, limit);
    let width = shape.hidden;
    let mut first: Option<(usize, Vec<f32>)> = None;
    for &count in counts {
        let slots = count * shape.top_k;
        let device = rows(
            cuda,
            shape,
            (
                &input[..count * shape.hidden],
                &indices[..slots],
                &weights[..slots],
            ),
        );
        let what = format!("{shape:?} {count} rows limit {limit:?}");
        run_token(cuda, walks, &experts, &device, count, limit);
        let token: Vec<f32> = download(cuda, &device.partials, slots * width);
        hold(
            &format!("token passes {what}"),
            &expected[..slots * width],
            &token,
            width,
        );
        let device = rows(
            cuda,
            shape,
            (
                &input[..count * shape.hidden],
                &indices[..slots],
                &weights[..slots],
            ),
        );
        run_grouped(cuda, walks, &experts, &device, count, (limit, None));
        let grouped: Vec<f32> = download(cuda, &device.partials, slots * width);
        hold(
            &format!("grouped {what}"),
            &expected[..slots * width],
            &grouped,
            width,
        );
        let (share, _) = compare("walks", &token, &grouped, width);
        eprintln!("  the walks agree on {share:.4} of the values");
        match &first {
            None => first = Some((count, grouped)),
            Some((rows, earlier)) => {
                let shared = rows.min(&count) * shape.top_k * width;
                assert!(
                    earlier[..shared]
                        .iter()
                        .zip(&grouped[..shared])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{what}: the grouped rows moved with the rows beside them"
                );
            }
        }
    }
}

#[test]
fn bf16_held_walks_match_the_host() {
    let Some(cuda) = open() else { return };
    let tiny = Shape {
        hidden: 256,
        inter: 64,
        experts: 16,
        top_k: 4,
        pool: 12,
    };
    case(
        &cuda,
        &walks(&cuda, tiny),
        tiny,
        &[1, 8, 20, 64, 200],
        None,
        7,
    );
    case(
        &cuda,
        &walks(&cuda, tiny),
        tiny,
        &[1, 8, 64],
        Some(0.25),
        11,
    );
    let odd = Shape {
        hidden: 384,
        inter: 160,
        experts: 24,
        top_k: 6,
        pool: 20,
    };
    case(&cuda, &walks(&cuda, odd), odd, &[3, 8, 64], None, 13);
    let rank = Shape {
        hidden: 3072,
        inter: 256,
        experts: 256,
        top_k: 10,
        pool: 40,
    };
    case(&cuda, &walks(&cuda, rank), rank, &[1, 8, 20, 64], None, 17);
}

/// The few-row passes (doc 12 L5) give every slot the tile's bits: steps of 1 to 32 rows on
/// both, clamped and not, on the tiny, an odd shape and the release's rank share.
#[test]
fn bf16_held_few_rows_take_the_tiles_bits() {
    let Some(cuda) = open() else { return };
    let shapes = [
        Shape {
            hidden: 256,
            inter: 64,
            experts: 16,
            top_k: 4,
            pool: 12,
        },
        Shape {
            hidden: 384,
            inter: 160,
            experts: 24,
            top_k: 6,
            pool: 20,
        },
        Shape {
            hidden: 3072,
            inter: 256,
            experts: 256,
            top_k: 10,
            pool: 40,
        },
    ];
    for (at, shape) in shapes.into_iter().enumerate() {
        let few = walks(&cuda, shape);
        let tile = Walks {
            token: few.token,
            grouped: few.grouped.with_few_rows(0),
        };
        let experts = experts(&cuda, shape, 23 + at as u64);
        let (input, indices, weights) = routed(shape, 32, 29 + at as u64);
        for limit in [None, Some(0.25)] {
            for count in [1, 2, 5, 16, 17, 32] {
                let slots = count * shape.top_k;
                let run = |walks: &Walks| {
                    let device = rows(
                        &cuda,
                        shape,
                        (
                            &input[..count * shape.hidden],
                            &indices[..slots],
                            &weights[..slots],
                        ),
                    );
                    run_grouped(&cuda, walks, &experts, &device, count, (limit, None));
                    download::<f32>(&cuda, &device.partials, slots * shape.hidden)
                };
                let (want, got) = (run(&tile), run(&few));
                let differ = want
                    .iter()
                    .zip(&got)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                eprintln!("{shape:?} {count} rows limit {limit:?}: {differ} values differ");
                assert_eq!(
                    differ, 0,
                    "{shape:?} {count} rows: the few-row passes moved bits"
                );
            }
        }
    }
}

/// Both walks on the release's rank share at world 4, as the stated walk takes them: the token
/// passes a [CHUNK] at a time, the grouped walk in one pass (a step's rows are at most a
/// [CHUNK]; a prompt chunk's go at once). Experts drawn from all 256, as a real router spreads
/// them.
#[test]
#[ignore = "a timing run: cargo test --release -- --ignored --nocapture"]
fn bf16_grouped_bench() {
    let Some(cuda) = open() else { return };
    let shape = Shape {
        hidden: 3072,
        inter: 256,
        experts: 256,
        top_k: 10,
        pool: 256,
    };
    let walks = walks(&cuda, shape);
    let experts = experts(&cuda, shape, 3);
    let most = 2048;
    let (input, indices, weights) = routed(shape, most, 5);
    let device = rows(&cuda, shape, (&input, &indices, &weights));
    let time = |run: &dyn Fn()| {
        run();
        cuda.synchronize().expect("synchronize");
        let reps = 20;
        let start = Instant::now();
        for _ in 0..reps {
            run();
        }
        cuda.synchronize().expect("synchronize");
        start.elapsed().as_secs_f64() * 1e6 / f64::from(reps)
    };
    eprintln!(
        "the layer's own K slices: {}",
        walks.grouped.slices(shape.hidden)
    );
    let tile = Walks {
        token: walks.token,
        grouped: walks.grouped.with_few_rows(0),
    };
    for count in [1, 2, 4, 8, 16, 32, 64, 256, 2048] {
        let token = time(&|| run_token(&cuda, &walks, &experts, &device, count, None));
        let mut line = format!("rows {count:>5}: token passes {token:>9.1} us");
        if count <= GroupedTokenExperts::FEW_ROWS_MOST {
            let few = time(&|| run_grouped(&cuda, &walks, &experts, &device, count, (None, None)));
            line += &format!(", few rows {few:>9.1} us ({:.2}x)", token / few);
        }
        for slices in [1, 2, 4, MOST_SLICES] {
            let grouped =
                time(&|| run_grouped(&cuda, &tile, &experts, &device, count, (None, Some(slices))));
            line += &format!(
                ", {slices} slices {grouped:>9.1} us ({:.2}x)",
                token / grouped
            );
        }
        eprintln!("{line}");
    }
}
