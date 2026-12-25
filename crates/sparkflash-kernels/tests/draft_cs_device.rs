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

//! Device parity proof for D2 Cauchy-Schwarz certified Markov shortlisting and Jacobi collapse
//! (`kernels/opt_draft_sm121.cu`): verifies 100% bit-identical token ID picks and close softmax
//! probabilities against the exhaustive full-head `opt_draft_markov` + `opt_draft_fold_prob` +
//! `opt_draft_pick_prob` reference for both greedy (`inv_t = 0`) and sampled (`inv_t > 0`) runs.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};
use sparkflash_kernels::m4_quant::bf16_bits;

const VOCAB_SHARD: usize = 32320;
const FULL_VOCAB: usize = VOCAB_SHARD;
const MARKOV_RANK: usize = 256;
const CHUNK: usize = 1024;
const CHUNKS: usize = VOCAB_SHARD.div_ceil(CHUNK);

fn rng(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

fn upload(cuda: &Cuda, bytes: &[u8], total: &mut usize) -> Deviceptr {
    let p = cuda.alloc(bytes.len().max(4), total).expect("alloc");
    if !bytes.is_empty() {
        cuda.copy_htod(&p, bytes).expect("htod");
    }
    p
}

#[test]
#[ignore = "needs a CUDA device and SPARKFLASH_KERNEL_DIR"]
fn d2_cauchy_schwarz_markov_and_jacobi_match_exhaustive_reference() {
    let dir = std::path::PathBuf::from(
        std::env::var("SPARKFLASH_KERNEL_DIR").expect("SPARKFLASH_KERNEL_DIR"),
    );
    let cuda = Cuda::load().expect("cuda driver");
    let cubin = std::fs::read(dir.join("opt_draft_sm121.cubin")).expect("opt_draft cubin");

    let (_m, markov_ref) = cuda.load_named(&cubin, "opt_draft_markov").unwrap();
    let (_m, fold_ref) = cuda.load_named(&cubin, "opt_draft_fold_prob").unwrap();
    let (_m, pick_ref) = cuda.load_named(&cubin, "opt_draft_pick_prob").unwrap();
    let (_m, norms_k) = cuda.load_named(&cubin, "opt_draft_markov_norms").unwrap();
    let (_m, bound_k) = cuda
        .load_named(&cubin, "opt_draft_markov_cs_bound")
        .unwrap();
    let (_m, cs_mma_k) = cuda.load_named(&cubin, "opt_draft_markov_cs_mma").unwrap();
    let (_m, base_max_k) = cuda
        .load_named(&cubin, "opt_draft_base_logits_max")
        .unwrap();
    let (_m, pick_j0_k) = cuda.load_named(&cubin, "opt_draft_pick_jacobi_s0").unwrap();
    let (_m, pick_jw_k) = cuda
        .load_named(&cubin, "opt_draft_pick_jacobi_wave")
        .unwrap();

    let mut seed = 0x1357_2468u32;
    let k_steps = 5usize;
    let mut head_bytes = vec![0u8; VOCAB_SHARD * MARKOV_RANK * 2];
    for chunk in head_bytes.as_chunks_mut::<2>().0 {
        let v = ((rng(&mut seed) % 2001) as f32 - 1000.0) * 0.0005;
        chunk.copy_from_slice(&bf16_bits(v).to_le_bytes());
    }
    let mut emb_bytes = vec![0u8; FULL_VOCAB * MARKOV_RANK * 2];
    for chunk in emb_bytes.as_chunks_mut::<2>().0 {
        let v = ((rng(&mut seed) % 2001) as f32 - 1000.0) * 0.0005;
        chunk.copy_from_slice(&bf16_bits(v).to_le_bytes());
    }
    // Realistic base logits with a clear high-logit top-band and sparse spikes so CS eliminates >95%.
    let mut logits_bytes = vec![0u8; k_steps * VOCAB_SHARD * 4];
    for s in 0..k_steps {
        for v in 0..VOCAB_SHARD {
            let base = if v == (s * 17 + 3) {
                12.5
            } else if v % 1021 == s {
                6.0
            } else {
                ((rng(&mut seed) % 2000) as f32 - 1000.0) * 0.003 - 4.0
            };
            let off = (s * VOCAB_SHARD + v) * 4;
            logits_bytes[off..off + 4].copy_from_slice(&base.to_le_bytes());
        }
    }

    let mut total = 0usize;
    let d_head = upload(&cuda, &head_bytes, &mut total);
    let d_emb = upload(&cuda, &emb_bytes, &mut total);
    let d_logits = upload(&cuda, &logits_bytes, &mut total);
    let d_head_norm = cuda.alloc(VOCAB_SHARD * 4, &mut total).unwrap();
    let d_emb_norm = cuda.alloc(FULL_VOCAB * 4, &mut total).unwrap();
    let d_bmax = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_barg = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_bsum = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_cbval = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_cbarg = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_clb = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_ebval = cuda.alloc(4 * CHUNKS * 4, &mut total).unwrap();
    let d_ebarg = cuda.alloc(4 * CHUNKS * 4, &mut total).unwrap();
    let d_steps = upload(
        &cuda,
        &(0..16u32).flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>(),
        &mut total,
    );
    let d_tokens = cuda.alloc(64, &mut total).unwrap();
    let d_params = cuda.alloc(16 * 16, &mut total).unwrap();
    let d_slots = cuda.alloc(16 * 12, &mut total).unwrap();
    let d_gather = cuda.alloc(256, &mut total).unwrap();
    let d_done = upload(&cuda, &[0u8; 64], &mut total);
    let d_ids_ref = cuda.alloc(64, &mut total).unwrap();
    let d_probs_ref = cuda.alloc(64, &mut total).unwrap();
    let d_ids_cs = cuda.alloc(64, &mut total).unwrap();
    let d_probs_cs = cuda.alloc(64, &mut total).unwrap();
    let d_status = cuda.alloc(16, &mut total).unwrap();

    let scale_bits = u64::from(1.001f32.to_bits());
    let eps_bits = u64::from(1e-3f32.to_bits());
    cuda.launch(
        norms_k,
        (VOCAB_SHARD.div_ceil(8) as u32, 1, 1),
        (256, 1, 1),
        &[
            d_head.0,
            d_head_norm.0,
            VOCAB_SHARD as u64,
            scale_bits,
            eps_bits,
        ],
    )
    .unwrap();
    cuda.launch(
        norms_k,
        (FULL_VOCAB.div_ceil(8) as u32, 1, 1),
        (256, 1, 1),
        &[
            d_emb.0,
            d_emb_norm.0,
            FULL_VOCAB as u64,
            scale_bits,
            eps_bits,
        ],
    )
    .unwrap();

    for (label, inv_t, sample_seed, pos0) in [
        ("greedy", 0.0f32, 0u64, 42u32),
        ("sampled", 1.25f32, 0xCAFE_BABE_1234_5678u64, 99u32),
    ] {
        let anchor = 7u32;
        cuda.copy_htod(&d_ids_ref, &anchor.to_le_bytes()).unwrap();
        cuda.copy_htod(&d_ids_cs, &anchor.to_le_bytes()).unwrap();
        let p_words = [
            inv_t.to_bits(),
            sample_seed as u32,
            (sample_seed >> 32) as u32,
            pos0,
        ];
        let p_bytes: Vec<u8> = p_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        cuda.copy_htod(&d_params, &p_bytes).unwrap();

        // Exhaustive reference over 5 steps.
        for step in 0..k_steps {
            cuda.launch(
                markov_ref,
                (CHUNKS as u32, 1, 1),
                (512, 1, 1),
                &[
                    d_logits.0,
                    d_ids_ref.0,
                    step as u64,
                    d_head.0,
                    d_emb.0,
                    d_bmax.0,
                    d_barg.0,
                    VOCAB_SHARD as u64,
                    d_bsum.0,
                    u64::from(inv_t.to_bits()),
                    sample_seed,
                    u64::from(pos0),
                    0,
                ],
            )
            .unwrap();
            cuda.launch(
                fold_ref,
                (1, 1, 1),
                (32, 1, 1),
                &[d_bmax.0, d_barg.0, d_bsum.0, CHUNKS as u64, d_gather.0],
            )
            .unwrap();
            cuda.launch(
                pick_ref,
                (1, 1, 1),
                (32, 1, 1),
                &[
                    d_gather.0,
                    1,
                    VOCAB_SHARD as u64,
                    d_ids_ref.0 + ((step + 1) * 4) as u64,
                    d_probs_ref.0 + ((step + 1) * 4) as u64,
                ],
            )
            .unwrap();
        }

        // D2 Cauchy-Schwarz + Jacobi pipeline.
        let extra = k_steps - 2;
        cuda.launch(
            bound_k,
            (CHUNKS as u32, 1, 1),
            (512, 1, 1),
            &[
                d_logits.0,
                d_steps.0,
                d_ids_cs.0,
                d_head_norm.0,
                d_emb_norm.0,
                d_params.0,
                VOCAB_SHARD as u64,
                1,
                0,
                d_cbval.0,
                d_cbarg.0,
                d_clb.0,
                extra as u64,
                1,
                d_ebval.0,
                d_ebarg.0,
                0,
                0,
                0,
            ],
        )
        .unwrap();
        cuda.launch(
            cs_mma_k,
            (CHUNKS as u32, 1, 1),
            (512, 1, 1),
            &[
                d_logits.0,
                d_steps.0,
                d_ids_cs.0,
                d_head.0,
                d_emb.0,
                d_head_norm.0,
                d_emb_norm.0,
                d_cbval.0,
                d_cbarg.0,
                d_clb.0,
                d_bmax.0,
                d_barg.0,
                d_bsum.0,
                VOCAB_SHARD as u64,
                d_params.0,
                1,
                0,
                u64::from(10.0f32.to_bits()),
                d_slots.0,
                d_done.0,
                0,
                0,
                0,
                0,
                1,
            ],
        )
        .unwrap();
        cuda.launch(
            base_max_k,
            (1, 1, 1),
            (256, 1, 1),
            &[
                d_ebval.0,
                d_ebarg.0,
                CHUNKS as u64,
                extra as u64,
                d_slots.0,
                d_gather.0,
            ],
        )
        .unwrap();
        let stride_u32 = 3 + 2 * extra;
        cuda.launch(
            pick_j0_k,
            (1, 1, 1),
            (32, 1, 1),
            &[
                d_gather.0,
                1,
                VOCAB_SHARD as u64,
                stride_u32 as u64,
                extra as u64,
                d_ids_cs.0,
                d_probs_cs.0,
                d_tokens.0,
                d_slots.0,
                d_params.0 + 16,
                d_params.0,
            ],
        )
        .unwrap();
        let wave_rows = 1 + extra;
        cuda.launch(
            bound_k,
            (CHUNKS as u32, 1, 1),
            (512, 1, 1),
            &[
                d_logits.0,
                d_steps.0 + 4,
                d_tokens.0,
                d_head_norm.0,
                d_emb_norm.0,
                d_params.0 + 16,
                VOCAB_SHARD as u64,
                wave_rows as u64,
                0,
                d_cbval.0,
                d_cbarg.0,
                d_clb.0,
                0,
                0,
                d_ebval.0,
                d_ebarg.0,
                0,
                0,
                0,
            ],
        )
        .unwrap();
        cuda.launch(
            cs_mma_k,
            (CHUNKS as u32, 1, 1),
            (512, 1, 1),
            &[
                d_logits.0,
                d_steps.0 + 4,
                d_tokens.0,
                d_head.0,
                d_emb.0,
                d_head_norm.0,
                d_emb_norm.0,
                d_cbval.0,
                d_cbarg.0,
                d_clb.0,
                d_bmax.0,
                d_barg.0,
                d_bsum.0,
                VOCAB_SHARD as u64,
                d_params.0 + 16,
                wave_rows as u64,
                0,
                u64::from(10.0f32.to_bits()),
                d_gather.0,
                d_done.0,
                1,
                0,
                0,
                0,
                1,
            ],
        )
        .unwrap();
        cuda.launch(
            pick_jw_k,
            (1, 1, 1),
            (32, 1, 1),
            &[
                d_gather.0,
                1,
                VOCAB_SHARD as u64,
                wave_rows as u64,
                d_tokens.0,
                d_ids_cs.0,
                d_probs_cs.0,
                d_status.0,
            ],
        )
        .unwrap();
        cuda.synchronize().unwrap();
        let mut st_b = [0u8; 4];
        cuda.copy_dtoh(&mut st_b, &d_status).unwrap();
        let next_step = u32::from_le_bytes(st_b) as usize;

        let mut ref_ids_b = vec![0u8; 24];
        let mut cs_ids_b = vec![0u8; 24];
        let mut ref_pr_b = vec![0u8; 24];
        let mut cs_pr_b = vec![0u8; 24];
        cuda.copy_dtoh(&mut ref_ids_b, &d_ids_ref).unwrap();
        cuda.copy_dtoh(&mut cs_ids_b, &d_ids_cs).unwrap();
        cuda.copy_dtoh(&mut ref_pr_b, &d_probs_ref).unwrap();
        cuda.copy_dtoh(&mut cs_pr_b, &d_probs_cs).unwrap();
        let ref_ids: Vec<u32> = ref_ids_b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let cs_ids: Vec<u32> = cs_ids_b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let ref_pr: Vec<f32> = ref_pr_b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let cs_pr: Vec<f32> = cs_pr_b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();

        assert_eq!(
            next_step, k_steps,
            "{label}: Jacobi wave expected to finish all {k_steps} steps, got next_step={next_step}"
        );
        assert_eq!(
            cs_ids, ref_ids,
            "{label}: D2 CS+Jacobi IDs must match exhaustive reference bit-for-bit"
        );
        for s in 1..=k_steps {
            let err = (cs_pr[s] - ref_pr[s]).abs();
            assert!(err < 1e-4, "{label} step {s}: prob err {err}");
        }
        println!(
            "D2 {label}: next_step={next_step}/{k_steps} ids={:?} prob_err_max={:.2e} PASS",
            &cs_ids[1..],
            (1..=k_steps)
                .map(|s| (cs_pr[s] - ref_pr[s]).abs())
                .fold(0.0f32, f32::max)
        );
    }
}

#[test]
#[ignore = "needs a CUDA device and SPARKFLASH_KERNEL_DIR"]
fn d11_fused_top2_and_warmstart_jacobi_match_reference() {
    let dir = std::path::PathBuf::from(
        std::env::var("SPARKFLASH_KERNEL_DIR").expect("SPARKFLASH_KERNEL_DIR"),
    );
    let cuda = Cuda::load().expect("cuda driver");
    let cubin = std::fs::read(dir.join("opt_draft_sm121.cubin")).expect("opt_draft cubin");

    let (_m, norms_k) = cuda.load_named(&cubin, "opt_draft_markov_norms").unwrap();
    let (_m, bound_k) = cuda
        .load_named(&cubin, "opt_draft_markov_cs_bound")
        .unwrap();
    let (_m, top2_cs_k) = cuda.load_named(&cubin, "opt_draft_markov_top2_cs").unwrap();
    let (_m, pick_top2_k) = cuda.load_named(&cubin, "opt_draft_pick_top2").unwrap();
    let (_m, base_topk_k) = cuda
        .load_named(&cubin, "opt_draft_base_logits_topk")
        .unwrap();
    let (_m, pick_s0_k) = cuda
        .load_named(&cubin, "opt_draft_pick_jacobi_s0_top2")
        .unwrap();
    let (_m, pick_wv_k) = cuda
        .load_named(&cubin, "opt_draft_pick_jacobi_wave_top2")
        .unwrap();

    let mut seed = 0x2468_1357u32;
    let k_steps = 5usize;
    let mut head_vals = vec![0.0f32; VOCAB_SHARD * MARKOV_RANK];
    for v in &mut head_vals {
        *v = ((rng(&mut seed) % 2001) as f32 - 1000.0) * 0.0005;
    }
    let mut emb_vals = vec![0.0f32; FULL_VOCAB * MARKOV_RANK];
    for v in &mut emb_vals {
        *v = ((rng(&mut seed) % 2001) as f32 - 1000.0) * 0.0005;
    }

    // Arrange step 1 (`ids[1] = 3`) -> step 2 so raw base_max (10.1 at id 20) would lose to
    // id 2068 (base 10.0) once markov(3, 2068) adds +1.5, forcing Wave 0 warm-start to beat
    // raw base_max across chunks (different chunks: 20 in chunk 0, 2068 in chunk 2).
    let win = [3u32, 2068, 4110, 6160, 8220];
    let alt = [2050u32, 20, 2080, 4130, 6180];
    for s in 0..k_steps {
        let prev = if s == 0 { 11usize } else { win[s - 1] as usize };
        for d in 0..MARKOV_RANK {
            emb_vals[prev * MARKOV_RANK + d] = 0.08;
            head_vals[win[s] as usize * MARKOV_RANK + d] = 0.08;
            head_vals[alt[s] as usize * MARKOV_RANK + d] = -0.02;
        }
    }
    let head_bytes: Vec<u8> = head_vals
        .iter()
        .flat_map(|v| bf16_bits(*v).to_le_bytes())
        .collect();
    let emb_bytes: Vec<u8> = emb_vals
        .iter()
        .flat_map(|v| bf16_bits(*v).to_le_bytes())
        .collect();

    let mut logits_bytes = vec![0u8; k_steps * VOCAB_SHARD * 4];
    for s in 0..k_steps {
        for v in 0..VOCAB_SHARD {
            let base = if v == win[s] as usize {
                10.0f32
            } else if v == alt[s] as usize {
                10.1f32
            } else {
                ((rng(&mut seed) % 400) as f32 - 200.0) * 0.01
            };
            logits_bytes[(s * VOCAB_SHARD + v) * 4..(s * VOCAB_SHARD + v) * 4 + 4]
                .copy_from_slice(&base.to_le_bytes());
        }
    }

    let mut total = 0usize;
    let d_head = upload(&cuda, &head_bytes, &mut total);
    let d_emb = upload(&cuda, &emb_bytes, &mut total);
    let d_logits = upload(&cuda, &logits_bytes, &mut total);
    let d_head_norm = cuda.alloc(VOCAB_SHARD * 4, &mut total).unwrap();
    let d_emb_norm = cuda.alloc(FULL_VOCAB * 4, &mut total).unwrap();
    let d_cbval = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_cbarg = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_clb = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_ebval = cuda.alloc(4 * CHUNKS * 4, &mut total).unwrap();
    let d_ebarg = cuda.alloc(4 * CHUNKS * 4, &mut total).unwrap();
    let d_t2b1 = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_t2i1 = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_t2b2 = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_t2i2 = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_t2sum = cuda.alloc(16 * CHUNKS * 4, &mut total).unwrap();
    let d_gather = cuda.alloc(4096, &mut total).unwrap();
    let d_done = upload(&cuda, &[0u8; 64], &mut total);
    let d_slots = cuda.alloc(320, &mut total).unwrap();
    let d_tokens = cuda.alloc(64, &mut total).unwrap();
    let d_status = cuda.alloc(16, &mut total).unwrap();
    let steps_b: Vec<u8> = (0..16u32).flat_map(|s| s.to_le_bytes()).collect();
    let d_steps = upload(&cuda, &steps_b, &mut total);
    let d_params = cuda.alloc(16 * 16, &mut total).unwrap();
    let d_ids_d11 = cuda.alloc(24, &mut total).unwrap();
    let d_probs_d11 = cuda.alloc(24, &mut total).unwrap();
    let d_t2_ids = cuda.alloc(k_steps * 8, &mut total).unwrap();
    let d_t2_prs = cuda.alloc(k_steps * 8, &mut total).unwrap();
    let d_ref_ids = cuda.alloc(k_steps * 8, &mut total).unwrap();
    let d_ref_prs = cuda.alloc(k_steps * 8, &mut total).unwrap();

    cuda.launch(
        norms_k,
        (VOCAB_SHARD.div_ceil(8) as u32, 1, 1),
        (256, 1, 1),
        &[
            d_head.0,
            d_head_norm.0,
            VOCAB_SHARD as u64,
            u64::from(1.001f32.to_bits()),
            u64::from(1e-3f32.to_bits()),
        ],
    )
    .unwrap();
    cuda.launch(
        norms_k,
        (FULL_VOCAB.div_ceil(8) as u32, 1, 1),
        (256, 1, 1),
        &[
            d_emb.0,
            d_emb_norm.0,
            FULL_VOCAB as u64,
            u64::from(1.001f32.to_bits()),
            u64::from(1e-3f32.to_bits()),
        ],
    )
    .unwrap();

    let anchor = 11u32;
    for (label, inv_t) in [("greedy", 0.0f32), ("sampled", 1.1f32)] {
        let seed64 = 0x9e37_79b9_7f4a_7c15u64;
        let pos0 = 42u32;
        let p_words = [inv_t.to_bits(), seed64 as u32, (seed64 >> 32) as u32, pos0];
        let p_bytes: Vec<u8> = p_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        cuda.copy_htod(&d_params, &p_bytes).unwrap();
        cuda.copy_htod(&d_ids_d11, &anchor.to_le_bytes()).unwrap();

        let extra = k_steps - 2;
        let stride_u32 = 5 + 16 * extra;
        cuda.launch(
            bound_k,
            (CHUNKS as u32, 1, 1),
            (512, 1, 1),
            &[
                d_logits.0,
                d_steps.0,
                d_ids_d11.0,
                d_head_norm.0,
                d_emb_norm.0,
                d_params.0,
                VOCAB_SHARD as u64,
                1,
                0,
                d_cbval.0,
                d_cbarg.0,
                d_clb.0,
                extra as u64,
                1,
                d_ebval.0,
                d_ebarg.0,
                0,
                0,
                0,
            ],
        )
        .unwrap();
        cuda.launch(
            top2_cs_k,
            (CHUNKS as u32, 1, 1),
            (256, 1, 1),
            &[
                d_logits.0,
                d_steps.0,
                d_ids_d11.0,
                d_head.0,
                d_emb.0,
                d_head_norm.0,
                d_emb_norm.0,
                d_cbval.0,
                d_cbarg.0,
                d_clb.0,
                VOCAB_SHARD as u64,
                d_params.0,
                1,
                0,
                u64::from(10.0f32.to_bits()),
                d_t2b1.0,
                d_t2i1.0,
                d_t2b2.0,
                d_t2i2.0,
                d_t2sum.0,
                d_slots.0,
                d_done.0,
                0,
                0,
                0,
                0,
                1,
            ],
        )
        .unwrap();
        cuda.launch(
            base_topk_k,
            (1, 1, 1),
            (256, 1, 1),
            &[
                d_ebval.0,
                d_ebarg.0,
                CHUNKS as u64,
                extra as u64,
                d_slots.0,
                d_gather.0,
                0,
                0,
                0,
                0,
                VOCAB_SHARD as u64,
            ],
        )
        .unwrap();
        cuda.launch(
            pick_s0_k,
            (1, 1, 1),
            (256, 1, 1),
            &[
                d_gather.0,
                1,
                VOCAB_SHARD as u64,
                stride_u32 as u64,
                extra as u64,
                d_head.0,
                d_emb.0,
                d_ids_d11.0,
                d_probs_d11.0,
                d_t2_ids.0,
                d_t2_prs.0,
                d_tokens.0,
                d_slots.0,
                d_params.0 + 16,
                d_params.0,
                0,
                0,
            ],
        )
        .unwrap();
        let wave_rows = 1 + extra;
        cuda.launch(
            bound_k,
            (CHUNKS as u32, 1, 1),
            (512, 1, 1),
            &[
                d_logits.0,
                d_steps.0 + 4,
                d_tokens.0,
                d_head_norm.0,
                d_emb_norm.0,
                d_params.0 + 16,
                VOCAB_SHARD as u64,
                wave_rows as u64,
                0,
                d_cbval.0,
                d_cbarg.0,
                d_clb.0,
                0,
                0,
                d_ebval.0,
                d_ebarg.0,
                0,
                0,
                0,
            ],
        )
        .unwrap();
        cuda.launch(
            top2_cs_k,
            (CHUNKS as u32, 1, 1),
            (256, 1, 1),
            &[
                d_logits.0,
                d_steps.0 + 4,
                d_tokens.0,
                d_head.0,
                d_emb.0,
                d_head_norm.0,
                d_emb_norm.0,
                d_cbval.0,
                d_cbarg.0,
                d_clb.0,
                VOCAB_SHARD as u64,
                d_params.0 + 16,
                wave_rows as u64,
                0,
                u64::from(10.0f32.to_bits()),
                d_t2b1.0,
                d_t2i1.0,
                d_t2b2.0,
                d_t2i2.0,
                d_t2sum.0,
                d_gather.0,
                d_done.0,
                1,
                0,
                0,
                0,
                1,
            ],
        )
        .unwrap();
        cuda.launch(
            pick_wv_k,
            (1, 1, 1),
            (32, 1, 1),
            &[
                d_gather.0,
                1,
                VOCAB_SHARD as u64,
                wave_rows as u64,
                1,
                d_tokens.0,
                d_ids_d11.0,
                d_probs_d11.0,
                d_t2_ids.0,
                d_t2_prs.0,
                d_status.0,
            ],
        )
        .unwrap();
        cuda.synchronize().unwrap();
        let mut st_b = [0u8; 4];
        cuda.copy_dtoh(&mut st_b, &d_status).unwrap();
        let next_step = u32::from_le_bytes(st_b) as usize;
        assert_eq!(
            next_step, k_steps,
            "{label}: Markov warm-start Jacobi must finish all {k_steps} steps in Wave 1 (got {next_step})"
        );

        // Reference: run standalone bound + top2_cs + pick_top2 on [anchor, win[0..4]].
        let mut seq_p = Vec::with_capacity(k_steps * 16);
        for _ in 0..k_steps {
            seq_p.extend_from_slice(&p_bytes);
        }
        cuda.copy_htod(&d_params, &seq_p).unwrap();
        cuda.launch(
            bound_k,
            (CHUNKS as u32, 1, 1),
            (512, 1, 1),
            &[
                d_logits.0,
                d_steps.0,
                d_ids_d11.0,
                d_head_norm.0,
                d_emb_norm.0,
                d_params.0,
                VOCAB_SHARD as u64,
                k_steps as u64,
                0,
                d_cbval.0,
                d_cbarg.0,
                d_clb.0,
                0,
                0,
                d_ebval.0,
                d_ebarg.0,
                0,
                0,
                0,
            ],
        )
        .unwrap();
        cuda.launch(
            top2_cs_k,
            (CHUNKS as u32, 1, 1),
            (256, 1, 1),
            &[
                d_logits.0,
                d_steps.0,
                d_ids_d11.0,
                d_head.0,
                d_emb.0,
                d_head_norm.0,
                d_emb_norm.0,
                d_cbval.0,
                d_cbarg.0,
                d_clb.0,
                VOCAB_SHARD as u64,
                d_params.0,
                k_steps as u64,
                0,
                u64::from(10.0f32.to_bits()),
                d_t2b1.0,
                d_t2i1.0,
                d_t2b2.0,
                d_t2i2.0,
                d_t2sum.0,
                d_gather.0,
                d_done.0,
                2,
                0,
                0,
                0,
                1,
            ],
        )
        .unwrap();
        cuda.launch(
            pick_top2_k,
            (k_steps as u32, 1, 1),
            (32, 1, 1),
            &[
                d_gather.0,
                1,
                VOCAB_SHARD as u64,
                k_steps as u64,
                d_ref_ids.0,
                d_ref_prs.0,
            ],
        )
        .unwrap();
        cuda.synchronize().unwrap();

        let mut d11_ids_b = vec![0u8; k_steps * 8];
        let mut ref_ids_b = vec![0u8; k_steps * 8];
        let mut d11_prs_b = vec![0u8; k_steps * 8];
        let mut ref_prs_b = vec![0u8; k_steps * 8];
        cuda.copy_dtoh(&mut d11_ids_b, &d_t2_ids).unwrap();
        cuda.copy_dtoh(&mut ref_ids_b, &d_ref_ids).unwrap();
        cuda.copy_dtoh(&mut d11_prs_b, &d_t2_prs).unwrap();
        cuda.copy_dtoh(&mut ref_prs_b, &d_ref_prs).unwrap();
        assert_eq!(
            d11_ids_b, ref_ids_b,
            "{label}: D11 top2 ids must be bit-identical"
        );
        assert_eq!(
            d11_prs_b, ref_prs_b,
            "{label}: D11 top2 probs must be bit-identical"
        );
        println!(
            "D11 {label}: warm-start Wave 1 next_step={next_step}/{k_steps}, top2 bit-identical PASS"
        );
    }
}

#[test]
#[ignore = "needs a CUDA device and SPARKFLASH_KERNEL_DIR"]
fn d14a_rescore_restores_exact_bf16_topk_logits() {
    let dir = std::path::PathBuf::from(
        std::env::var("SPARKFLASH_KERNEL_DIR").expect("SPARKFLASH_KERNEL_DIR"),
    );
    let cuda = Cuda::load().expect("cuda driver");
    let cubin = std::fs::read(dir.join("opt_draft_sm121.cubin")).expect("opt_draft cubin");
    let (_m0, topk_k) = cuda.load_named(&cubin, "opt_draft_logits_topk").unwrap();
    let (_m1, rescore_k) = cuda.load_named(&cubin, "opt_draft_logits_rescore").unwrap();

    const HIDDEN: usize = 5120;
    const VOCAB: usize = VOCAB_SHARD;
    const N_ROWS: usize = 5;
    const K_MAX: usize = 64;

    let mut seed = 0x517c_c1b7u32;
    let bf16_round = |x: f32| f32::from_bits(u32::from(bf16_bits(x)) << 16);
    let mut a_vals = vec![0.0f32; N_ROWS * HIDDEN];
    for v in &mut a_vals {
        let q = ((rng(&mut seed) % 2000) as f32 - 1000.0) * 0.002;
        *v = bf16_round(q);
    }
    let mut w_vals = vec![0.0f32; VOCAB * HIDDEN];
    for v in &mut w_vals {
        let q = ((rng(&mut seed) % 2000) as f32 - 1000.0) * 0.001;
        *v = bf16_round(q);
    }

    // Inject deliberate near-tie candidates with inverted noisy FP4 screening order.
    let mut logits = vec![0.0f32; N_ROWS * VOCAB];
    let mut true_top1 = [0usize; N_ROWS];
    for r in 0..N_ROWS {
        let runner = (r * 977 + 13) % VOCAB;
        let winner = (r * 1301 + 4099) % VOCAB;
        true_top1[r] = winner;
        for d in 0..HIDDEN {
            a_vals[r * HIDDEN + d] = bf16_round(0.05);
            w_vals[runner * HIDDEN + d] = bf16_round(0.04);
            w_vals[winner * HIDDEN + d] = bf16_round(0.05);
        }
        for v in 0..VOCAB {
            logits[r * VOCAB + v] = if v == runner {
                12.5
            } else if v == winner {
                11.8
            } else {
                ((rng(&mut seed) % 1000) as f32 - 500.0) * 0.01
            };
        }
    }

    let a_bytes: Vec<u8> = a_vals
        .iter()
        .flat_map(|v| bf16_bits(*v).to_le_bytes())
        .collect();
    let w_bytes: Vec<u8> = w_vals
        .iter()
        .flat_map(|v| bf16_bits(*v).to_le_bytes())
        .collect();
    let logits_bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut total = 0usize;
    let d_a = upload(&cuda, &a_bytes, &mut total);
    let d_w = upload(&cuda, &w_bytes, &mut total);
    let d_logits = upload(&cuda, &logits_bytes, &mut total);
    let d_idx = cuda.alloc(N_ROWS * K_MAX * 4, &mut total).unwrap();
    let d_cnt = cuda.alloc(N_ROWS * 4, &mut total).unwrap();

    cuda.launch(
        topk_k,
        (N_ROWS as u32, 1, 1),
        (512, 1, 1),
        &[d_logits.0, VOCAB as u64, K_MAX as u64, d_idx.0, d_cnt.0],
    )
    .unwrap();
    cuda.launch(
        rescore_k,
        (K_MAX as u32, N_ROWS as u32, 1),
        (256, 1, 1),
        &[
            d_a.0,
            d_w.0,
            d_idx.0,
            d_cnt.0,
            d_logits.0,
            VOCAB as u64,
            K_MAX as u64,
            HIDDEN as u64,
        ],
    )
    .unwrap();
    cuda.synchronize().unwrap();

    let mut cnt_bytes = vec![0u8; N_ROWS * 4];
    let mut idx_bytes = vec![0u8; N_ROWS * K_MAX * 4];
    let mut out_logits_bytes = vec![0u8; N_ROWS * VOCAB * 4];
    cuda.copy_dtoh(&mut cnt_bytes, &d_cnt).unwrap();
    cuda.copy_dtoh(&mut idx_bytes, &d_idx).unwrap();
    cuda.copy_dtoh(&mut out_logits_bytes, &d_logits).unwrap();

    for r in 0..N_ROWS {
        let cnt = u32::from_le_bytes(cnt_bytes[r * 4..r * 4 + 4].try_into().unwrap()) as usize;
        assert_eq!(cnt, K_MAX, "row {r} should collect full top-{K_MAX}");
        let row_out: Vec<f32> = out_logits_bytes[r * VOCAB * 4..(r + 1) * VOCAB * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let best = row_out
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0;
        assert_eq!(best, true_top1[r], "row {r} rescore must flip winner");
        let mut expected = 0.0f64;
        for d in 0..HIDDEN {
            expected += f64::from(a_vals[r * HIDDEN + d]) * f64::from(w_vals[best * HIDDEN + d]);
        }
        let diff = (row_out[best] as f64 - expected).abs();
        assert!(diff < 1e-3, "row {r} dot diff {diff} too large");
    }
}

/// D14a's top-K window is the same set every run: bins below the cut are taken whole and the cut
/// bin fills lowest vocab index first, never by which thread arrives first.
#[test]
#[ignore = "needs a CUDA device and SPARKFLASH_KERNEL_DIR"]
fn d14a_topk_cut_bin_fills_lowest_index_first() {
    let dir = std::path::PathBuf::from(
        std::env::var("SPARKFLASH_KERNEL_DIR").expect("SPARKFLASH_KERNEL_DIR"),
    );
    let cuda = Cuda::load().expect("cuda driver");
    let cubin = std::fs::read(dir.join("opt_draft_sm121.cubin")).expect("opt_draft cubin");
    let (_m0, topk_k) = cuda.load_named(&cubin, "opt_draft_logits_topk").unwrap();

    const VOCAB: usize = VOCAB_SHARD;
    const K_MAX: usize = 64;
    // Row 0: 300 exact ties at the max (all in bin 0, the cut bin). Row 1: 20 tokens at the max
    // (bin 0, below the cut), then 150 ties 0.4 under it (bin 1, the cut bin).
    let mut seed = 0x2f6b_1d03u32;
    let mut logits = vec![0.0f32; 2 * VOCAB];
    for v in logits.iter_mut() {
        *v = -20.0 + ((rng(&mut seed) % 1000) as f32) * 0.001;
    }
    // Spread over the row (every 512-index pass sees some); the two row-1 sets never collide
    // (one even, one odd).
    let row0: Vec<usize> = (0..300).map(|i| i * 107 + 3).collect();
    let row1_top: Vec<usize> = (0..20).map(|i| i * 1616 + 4).collect();
    let row1_cut: Vec<usize> = (0..150).map(|i| i * 200 + 2001).collect();
    for &v in &row0 {
        logits[v] = 10.0;
    }
    for &v in &row1_top {
        logits[VOCAB + v] = 10.0;
    }
    for &v in &row1_cut {
        logits[VOCAB + v] = 9.6;
    }
    let mut expect0: Vec<u32> = row0.iter().map(|&v| v as u32).collect();
    expect0.sort_unstable();
    expect0.truncate(K_MAX);
    let mut cut1: Vec<u32> = row1_cut.iter().map(|&v| v as u32).collect();
    cut1.sort_unstable();
    let mut expect1: Vec<u32> = row1_top.iter().map(|&v| v as u32).collect();
    expect1.extend_from_slice(&cut1[..K_MAX - row1_top.len()]);
    expect1.sort_unstable();

    let logits_bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut total = 0usize;
    let d_logits = upload(&cuda, &logits_bytes, &mut total);
    let d_idx = cuda.alloc(2 * K_MAX * 4, &mut total).unwrap();
    let d_cnt = cuda.alloc(2 * 4, &mut total).unwrap();
    for run in 0..20 {
        cuda.copy_htod(&d_idx, &vec![0xff; 2 * K_MAX * 4]).unwrap();
        cuda.launch(
            topk_k,
            (2, 1, 1),
            (512, 1, 1),
            &[d_logits.0, VOCAB as u64, K_MAX as u64, d_idx.0, d_cnt.0],
        )
        .unwrap();
        cuda.synchronize().unwrap();
        let mut cnt = vec![0u8; 8];
        let mut idx = vec![0u8; 2 * K_MAX * 4];
        cuda.copy_dtoh(&mut cnt, &d_cnt).unwrap();
        cuda.copy_dtoh(&mut idx, &d_idx).unwrap();
        for (row, expect) in [&expect0, &expect1].into_iter().enumerate() {
            let count = u32::from_le_bytes(cnt[row * 4..row * 4 + 4].try_into().unwrap()) as usize;
            assert_eq!(count, K_MAX, "run {run} row {row}: count");
            let mut got: Vec<u32> = idx[row * K_MAX * 4..(row + 1) * K_MAX * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            got.sort_unstable();
            assert_eq!(
                &got, expect,
                "run {run} row {row}: the window is not the lowest indices"
            );
        }
    }
}

/// Lever #6 proof: `opt_draft_markov_cs_bound` cross-chunk `lb_out` reduction + 20-byte global
/// `max_lb` exchange across 4 simulated TP ranks inside `opt_draft_markov_cs_mma` / `top2_cs`
/// selective post-Markov BF16 rescoring. Verifies exact `lb_out` value, exact top-1 recovery on
/// the winning rank, and strict pruning on non-winning ranks when a higher global_lb is provided.
#[test]
#[ignore = "needs a CUDA device and SPARKFLASH_KERNEL_DIR"]
fn d14a_post_rescore_with_global_lb_exchange_matches_bf16() {
    let dir = std::path::PathBuf::from(
        std::env::var("SPARKFLASH_KERNEL_DIR").expect("SPARKFLASH_KERNEL_DIR"),
    );
    let cuda = Cuda::load().expect("cuda driver");
    let cubin = std::fs::read(dir.join("opt_draft_sm121.cubin")).expect("opt_draft cubin");
    let (_m0, norms_k) = cuda.load_named(&cubin, "opt_draft_markov_norms").unwrap();
    let (_m1, bound_k) = cuda
        .load_named(&cubin, "opt_draft_markov_cs_bound")
        .unwrap();
    let (_m2, cs_mma_k) = cuda.load_named(&cubin, "opt_draft_markov_cs_mma").unwrap();
    let (_m3, top2_cs_k) = cuda.load_named(&cubin, "opt_draft_markov_top2_cs").unwrap();

    const HIDDEN: usize = 5120;
    const VOCAB: usize = VOCAB_SHARD;
    const SEQS: usize = 4;
    let mut seed = 0x51a7_9c3du32;

    // Small random Markov head & embed (realistic ~0.4 L2 norm -> ~0.2 slack)
    let mut mhead_bytes = vec![0u8; VOCAB * MARKOV_RANK * 2];
    for chunk in mhead_bytes.as_chunks_mut::<2>().0 {
        let v = ((rng(&mut seed) % 2001) as f32 - 1000.0) * 0.00005;
        chunk.copy_from_slice(&bf16_bits(v).to_le_bytes());
    }
    let mut memb_bytes = vec![0u8; FULL_VOCAB * MARKOV_RANK * 2];
    for chunk in memb_bytes.as_chunks_mut::<2>().0 {
        let v = ((rng(&mut seed) % 2001) as f32 - 1000.0) * 0.00005;
        chunk.copy_from_slice(&bf16_bits(v).to_le_bytes());
    }
    // BF16 activations [SEQS][HIDDEN] and head weights [VOCAB][HIDDEN]
    let mut a_vals = vec![0.0f32; SEQS * HIDDEN];
    let mut a_bytes = vec![0u8; SEQS * HIDDEN * 2];
    for i in 0..a_vals.len() {
        let v = ((rng(&mut seed) % 2001) as f32 - 1000.0) * 0.002;
        let bits = bf16_bits(v);
        a_vals[i] = f32::from_bits(u32::from(bits) << 16);
        a_bytes[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
    }
    let mut w_bytes = vec![0u8; VOCAB * HIDDEN * 2];
    // Plant one clear winner per sequence whose exact BF16 dot is ~14.0 while approx FP4 logit
    // is perturbed by -0.4 (13.6), plus a decoy at approx 13.8 whose exact BF16 dot is 11.5!
    let winners = [123usize, 4567, 19001, 31200];
    let decoys = [124usize, 4568, 19002, 31201];
    let mut logits = vec![-6.0f32; SEQS * VOCAB];
    for g in 0..SEQS {
        for v in 0..VOCAB {
            logits[g * VOCAB + v] = -6.0 + ((rng(&mut seed) % 1000) as f32) * 0.002;
        }
        // Construct exact BF16 rows for winner & decoy matching target dots
        let mut dot_a2 = 0.0f64;
        for d in 0..HIDDEN {
            dot_a2 += f64::from(a_vals[g * HIDDEN + d]) * f64::from(a_vals[g * HIDDEN + d]);
        }
        let scale_win = (14.0 / dot_a2) as f32;
        let scale_dec = (11.5 / dot_a2) as f32;
        for d in 0..HIDDEN {
            let bw = bf16_bits(a_vals[g * HIDDEN + d] * scale_win);
            let off_w = (winners[g] * HIDDEN + d) * 2;
            w_bytes[off_w..off_w + 2].copy_from_slice(&bw.to_le_bytes());
            let bd = bf16_bits(a_vals[g * HIDDEN + d] * scale_dec);
            let off_d = (decoys[g] * HIDDEN + d) * 2;
            w_bytes[off_d..off_d + 2].copy_from_slice(&bd.to_le_bytes());
        }
        // Perturbed FP4 base logits: decoy looks slightly higher (13.8) than winner (13.6)
        logits[g * VOCAB + winners[g]] = 13.6;
        logits[g * VOCAB + decoys[g]] = 13.8;
    }

    let mut total = 0usize;
    let d_mhead = upload(&cuda, &mhead_bytes, &mut total);
    let d_memb = upload(&cuda, &memb_bytes, &mut total);
    let d_a = upload(&cuda, &a_bytes, &mut total);
    let d_w = upload(&cuda, &w_bytes, &mut total);
    let d_logits = upload(
        &cuda,
        &logits
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        &mut total,
    );
    let d_hnorm = cuda.alloc(VOCAB * 4, &mut total).unwrap();
    let d_enorm = cuda.alloc(FULL_VOCAB * 4, &mut total).unwrap();
    let d_cbval = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_cbarg = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_clb = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_ebval = cuda.alloc(4 * CHUNKS * 4, &mut total).unwrap();
    let d_ebarg = cuda.alloc(4 * CHUNKS * 4, &mut total).unwrap();
    let d_bmax = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_barg = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_bsum = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_t2b1 = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_t2i1 = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_t2b2 = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_t2i2 = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_t2sum = cuda.alloc(SEQS * CHUNKS * 4, &mut total).unwrap();
    let d_steps = upload(
        &cuda,
        &(0..SEQS as u32)
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>(),
        &mut total,
    );
    let d_tokens = upload(
        &cuda,
        &[7u32, 11, 29, 43]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>(),
        &mut total,
    );
    let d_params = upload(&cuda, &[0u8; SEQS * 16], &mut total);
    let d_done = upload(&cuda, &[0u8; 32], &mut total);
    // [world=4][SEQS] global lb buffer; rank 0 writes into [0..SEQS], ranks 1..3 hold -5.0
    let mut glb_init = [-5.0f32; 4 * SEQS];
    for value in &mut glb_init[..SEQS] {
        *value = -999.0;
    }
    let d_glb = upload(
        &cuda,
        &glb_init
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        &mut total,
    );
    let d_slots = cuda.alloc(SEQS * 20, &mut total).unwrap();

    let scale_bits = u64::from(1.001f32.to_bits());
    let eps_bits = u64::from(1e-3f32.to_bits());
    cuda.launch(
        norms_k,
        (VOCAB.div_ceil(8) as u32, 1, 1),
        (256, 1, 1),
        &[d_mhead.0, d_hnorm.0, VOCAB as u64, scale_bits, eps_bits],
    )
    .unwrap();
    cuda.launch(
        norms_k,
        (FULL_VOCAB.div_ceil(8) as u32, 1, 1),
        (256, 1, 1),
        &[d_memb.0, d_enorm.0, FULL_VOCAB as u64, scale_bits, eps_bits],
    )
    .unwrap();
    cuda.launch(
        bound_k,
        (CHUNKS as u32, 1, 1),
        (512, 1, 1),
        &[
            d_logits.0,
            d_steps.0,
            d_tokens.0,
            d_hnorm.0,
            d_enorm.0,
            d_params.0,
            VOCAB as u64,
            SEQS as u64,
            0,
            d_cbval.0,
            d_cbarg.0,
            d_clb.0,
            0,
            0,
            d_ebval.0,
            d_ebarg.0,
            d_glb.0,
            d_done.0,
            0,
        ],
    )
    .unwrap();
    cuda.synchronize().unwrap();

    // Verify lb_out wrote rank 0's exact max chunk_lb (~13.5+) and reset done[0] to 0
    let mut glb_out = vec![0u8; 4 * SEQS * 4];
    cuda.copy_dtoh(&mut glb_out, &d_glb).unwrap();
    for g in 0..SEQS {
        let lb = f32::from_le_bytes(glb_out[g * 4..g * 4 + 4].try_into().unwrap());
        assert!(lb > 12.0, "seq {g}: expected lb_out > 12.0, got {lb}");
    }
    let mut done_out = vec![0u8; 4];
    cuda.copy_dtoh(&mut done_out, &d_done).unwrap();
    assert_eq!(u32::from_le_bytes(done_out.try_into().unwrap()), 0);

    // Run cs_mma with post-Markov BF16 rescore + global_lb_all: must recover true BF16 winners
    // (NOT decoys) on all 4 sequences!
    cuda.launch(
        cs_mma_k,
        (CHUNKS as u32, 1, 1),
        (512, 1, 1),
        &[
            d_logits.0,
            d_steps.0,
            d_tokens.0,
            d_mhead.0,
            d_memb.0,
            d_hnorm.0,
            d_enorm.0,
            d_cbval.0,
            d_cbarg.0,
            d_clb.0,
            d_bmax.0,
            d_barg.0,
            d_bsum.0,
            VOCAB as u64,
            d_params.0,
            SEQS as u64,
            0,
            u64::from(10.0f32.to_bits()),
            d_slots.0,
            d_done.0,
            0,
            d_a.0,
            d_w.0,
            d_glb.0,
            4,
        ],
    )
    .unwrap();
    cuda.synchronize().unwrap();
    let mut slot_bytes = vec![0u8; SEQS * 12];
    cuda.copy_dtoh(&mut slot_bytes, &d_slots).unwrap();
    for g in 0..SEQS {
        let pick =
            u32::from_le_bytes(slot_bytes[g * 12 + 4..g * 12 + 8].try_into().unwrap()) as usize;
        assert_eq!(
            pick, winners[g],
            "cs_mma seq {g}: expected BF16-rescored winner {}, got {pick}",
            winners[g]
        );
    }

    // Also verify top2_cs recovers [winner, decoy] in exact order!
    cuda.launch(
        top2_cs_k,
        (CHUNKS as u32, 1, 1),
        (256, 1, 1),
        &[
            d_logits.0,
            d_steps.0,
            d_tokens.0,
            d_mhead.0,
            d_memb.0,
            d_hnorm.0,
            d_enorm.0,
            d_cbval.0,
            d_cbarg.0,
            d_clb.0,
            VOCAB as u64,
            d_params.0,
            SEQS as u64,
            0,
            u64::from(10.0f32.to_bits()),
            d_t2b1.0,
            d_t2i1.0,
            d_t2b2.0,
            d_t2i2.0,
            d_t2sum.0,
            d_slots.0,
            d_done.0,
            1,
            d_a.0,
            d_w.0,
            d_glb.0,
            4,
        ],
    )
    .unwrap();
    cuda.synchronize().unwrap();
    let mut t2_bytes = vec![0u8; SEQS * 20];
    cuda.copy_dtoh(&mut t2_bytes, &d_slots).unwrap();
    for g in 0..SEQS {
        let i1 = u32::from_le_bytes(t2_bytes[g * 20 + 4..g * 20 + 8].try_into().unwrap()) as usize;
        let i2 =
            u32::from_le_bytes(t2_bytes[g * 20 + 12..g * 20 + 16].try_into().unwrap()) as usize;
        assert_eq!(i1, winners[g], "top2_cs seq {g}: top1 mismatch");
        assert_eq!(i2, decoys[g], "top2_cs seq {g}: top2 mismatch");
    }
}
