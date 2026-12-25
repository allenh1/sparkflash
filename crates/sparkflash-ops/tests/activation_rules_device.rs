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

//! The experts' activation rules on the device (D127: activations follow the release's recipe) equal the host's bit for bit on the
//! same rows: `epilogue_quantize_nvfp4_rows` against `sparkflash_weights::quant::four_over_six_row`
//! (the row's own maximum and a folded one), `epilogue_quantize_mxfp8_rows` against
//! `mxfp8_activation_row`, `epilogue_quantize_nvfp4_static_rows` against `nvfp4_static_row`
//! (doc 09 N3, wide and typed), the MMA's two BF16 planes, and `epilogue_amax_fold` against the
//! maximum. The second shape holds Inkling's seams with the rule off on both sides (D133: Inkling's seams held with wide expert activations), where
//! a BF16 ulp the rule turns into a whole FP4 step cannot hide a wiring fault; this test is what
//! holds the rule itself.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};
use sparkflash_kernels::images::Image;
use sparkflash_kernels::test_io::{self, download, upload};
use sparkflash_weights::quant;

/// The quantizers' block (`EPILOGUE_QUANT_BLOCK`).
const BLOCK: u32 = 256;
/// Inkling's hidden width: whole 16- and 32-element blocks.
const WIDTH: usize = 4608;
const ROWS: usize = 3;

fn open() -> Option<Cuda> {
    test_io::cuda_or_skip(
        Image::RelativeStack
            .bytes()
            .is_empty()
            .then_some("relative stack"),
    )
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
}

/// Rows whose blocks span a wide range of magnitudes (so both four-over-six candidates win
/// somewhere and the MXFP8 exponents vary), with one all-zero block a row.
fn rows() -> Vec<f32> {
    let mut rng = Lcg(0x4163_7431);
    let mut values = Vec::with_capacity(ROWS * WIDTH);
    for row in 0..ROWS {
        for block in 0..WIDTH / 16 {
            let exponent = ((rng.next() + 1.0) * 6.0) as i32 - 6;
            let scale = 2f32.powi(exponent);
            for _ in 0..16 {
                let value = if block == 7 + row {
                    0.0
                } else {
                    rng.next() * scale
                };
                values.push(value);
            }
        }
    }
    values
}

fn launch(cuda: &Cuda, name: &'static str, blocks: u32, args: &[u64]) {
    let (_module, kernel) = cuda
        .load_named(Image::RelativeStack.bytes(), name)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    cuda.launch(kernel, (blocks, 1, 1), (BLOCK, 1, 1), args)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
}

fn null() -> u64 {
    0
}

fn assert_bits(what: &str, host: &[f32], device: &[f32]) {
    assert_eq!(host.len(), device.len(), "{what}: lengths");
    let differing = host
        .iter()
        .zip(device)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let first = host
        .iter()
        .zip(device)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    assert_eq!(
        differing,
        0,
        "{what}: {differing} of {} values differ, the first at {first:?}: host {:?} device {:?}",
        host.len(),
        first.map(|at| host[at]),
        first.map(|at| device[at]),
    );
}

/// `value`'s BF16 bits, round to nearest even (the kernels' `__float2bfloat16_rn`).
fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

fn widen(half: u16) -> f32 {
    f32::from_bits(u32::from(half) << 16)
}

/// The NVFP4 four-over-six rule over f32 rows: each row's own maximum, then a folded one (twice
/// the row's, as a rank whose peer holds the row's largest column folds).
#[test]
fn the_four_over_six_rows_equal_the_host_bit_for_bit() {
    let Some(cuda) = open() else { return };
    let x = rows();
    for folded in [false, true] {
        let maxima: Vec<f32> = x
            .chunks(WIDTH)
            .map(|row| quant::row_amax(row) * if folded { 2.0 } else { 1.0 })
            .collect();
        let mut host = x.clone();
        for (row, &amax) in host.chunks_mut(WIDTH).zip(&maxima) {
            quant::four_over_six_row(row, amax).expect("whole blocks");
        }
        let x_d: Deviceptr = upload(&cuda, &x);
        let y_d: Deviceptr = upload(&cuda, &vec![0f32; x.len()]);
        let amax_d = upload(&cuda, &maxima);
        launch(
            &cuda,
            "epilogue_quantize_nvfp4_rows",
            ROWS as u32,
            &[
                x_d.0,
                0,
                y_d.0,
                0,
                if folded { amax_d.0 } else { null() },
                ROWS as u64,
                WIDTH as u64,
                1,
                1,
            ],
        );
        let device: Vec<f32> = download(&cuda, &y_d, x.len());
        assert_bits(
            if folded {
                "four-over-six, folded maximum"
            } else {
                "four-over-six"
            },
            &host,
            &device,
        );
    }
}

/// The static NVFP4 rule (doc 09 N3) over f32 rows under a calibrated input scale, wide and
/// typed (each value rounded to BF16 after the rule), in place on the typed side as the down
/// input's pass runs it.
#[test]
fn the_static_rows_equal_the_host_bit_for_bit() {
    let Some(cuda) = open() else { return };
    let x = rows();
    // A scale that puts the rows' largest blocks near the top of the E4M3 range and leaves the
    // small ones on its subnormals, as a calibrated one does.
    let scale = quant::row_amax(&x) / (6.0 * 448.0) * 1.33;
    for typed in [false, true] {
        let mut host = x.clone();
        for row in host.chunks_mut(WIDTH) {
            quant::nvfp4_static_row(row, scale).expect("whole blocks");
            if typed {
                for value in row.iter_mut() {
                    *value = widen(bf16_bits(*value));
                }
            }
        }
        let x_d = upload(&cuda, &x);
        let scale_d = upload(&cuda, &[scale]);
        let y_d = if typed {
            x_d
        } else {
            upload(&cuda, &vec![0f32; x.len()])
        };
        launch(
            &cuda,
            "epilogue_quantize_nvfp4_static_rows",
            ROWS as u32,
            &[
                x_d.0,
                0,
                y_d.0,
                0,
                scale_d.0,
                ROWS as u64,
                WIDTH as u64,
                1,
                1,
                u64::from(typed),
            ],
        );
        let device: Vec<f32> = download(&cuda, &y_d, x.len());
        assert_bits(
            if typed { "static, typed" } else { "static" },
            &host,
            &device,
        );
    }
}

/// The MXFP8 rule over f32 rows, in place (`y` aliases `x`, as the down input's pass runs).
#[test]
fn the_mxfp8_rows_equal_the_host_bit_for_bit() {
    let Some(cuda) = open() else { return };
    let x = rows();
    let mut host = x.clone();
    for row in host.chunks_mut(WIDTH) {
        quant::mxfp8_activation_row(row).expect("whole blocks");
    }
    let x_d = upload(&cuda, &x);
    launch(
        &cuda,
        "epilogue_quantize_mxfp8_rows",
        ROWS as u32,
        &[x_d.0, 0, x_d.0, 0, ROWS as u64, WIDTH as u64, 1, 1],
    );
    let device: Vec<f32> = download(&cuda, &x_d, x.len());
    assert_bits("mxfp8", &host, &device);
}

/// The grouped MMA's form: the rule written as two BF16 planes `plane` elements apart, the head
/// the value's BF16 and the remainder the BF16 of what the head leaves.
#[test]
fn the_rules_write_the_mmas_two_planes() {
    let Some(cuda) = open() else { return };
    let x = rows();
    let elements = x.len();
    for (name, nvfp4) in [
        ("epilogue_quantize_nvfp4_rows", true),
        ("epilogue_quantize_mxfp8_rows", false),
    ] {
        let mut host = x.clone();
        for row in host.chunks_mut(WIDTH) {
            if nvfp4 {
                let amax = quant::row_amax(row);
                quant::four_over_six_row(row, amax).expect("whole blocks");
            } else {
                quant::mxfp8_activation_row(row).expect("whole blocks");
            }
        }
        let x_d = upload(&cuda, &x);
        let y_d = upload(&cuda, &vec![0u16; 2 * elements]);
        let shape = [ROWS as u64, WIDTH as u64, 1, 2];
        let args: Vec<u64> = if nvfp4 {
            [x_d.0, 0, y_d.0, elements as u64, null()]
                .into_iter()
                .chain(shape)
                .collect()
        } else {
            [x_d.0, 0, y_d.0, elements as u64]
                .into_iter()
                .chain(shape)
                .collect()
        };
        launch(&cuda, name, ROWS as u32, &args);
        let planes: Vec<u16> = download(&cuda, &y_d, 2 * elements);
        let (head, rest) = planes.split_at(elements);
        let want_head: Vec<f32> = host.iter().map(|&v| widen(bf16_bits(v))).collect();
        let want_rest: Vec<f32> = host
            .iter()
            .map(|&v| widen(bf16_bits(v - widen(bf16_bits(v)))))
            .collect();
        let got_head: Vec<f32> = head.iter().map(|&h| widen(h)).collect();
        let got_rest: Vec<f32> = rest.iter().map(|&h| widen(h)).collect();
        assert_bits(&format!("{name}: head plane"), &want_head, &got_head);
        assert_bits(&format!("{name}: remainder plane"), &want_rest, &got_rest);
    }
}

/// The group's fold: this rank's maxima against every other rank's slot, its own slot unread.
#[test]
fn the_fold_takes_the_groups_maximum() {
    let Some(cuda) = open() else { return };
    let (count, world, rank) = (300usize, 4usize, 2usize);
    let mut rng = Lcg(0x666f_6c64);
    let local: Vec<f32> = (0..count).map(|_| rng.next().abs()).collect();
    let mut gather: Vec<f32> = (0..world * count).map(|_| rng.next().abs()).collect();
    // This rank's own slot holds a larger value the fold must not read.
    for value in &mut gather[rank * count..(rank + 1) * count] {
        *value = 9.0;
    }
    let want: Vec<f32> = (0..count)
        .map(|index| {
            (0..world)
                .filter(|&peer| peer != rank)
                .map(|peer| gather[peer * count + index])
                .fold(local[index], f32::max)
        })
        .collect();
    let local_d = upload(&cuda, &local);
    let gather_d = upload(&cuda, &gather);
    launch(
        &cuda,
        "epilogue_amax_fold",
        count.div_ceil(BLOCK as usize) as u32,
        &[
            local_d.0,
            gather_d.0,
            local_d.0,
            count as u64,
            rank as u64,
            world as u64,
        ],
    );
    let device: Vec<f32> = download(&cuda, &local_d, count);
    assert_bits("amax fold", &want, &device);
}
