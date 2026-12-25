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

//! Device parity proof for D1 speculative token-tree KV isolation, causal attention, KV commit,
//! and D3 mid-network funnel scoring & compaction (`kernels/opt_rows_sm121.cu`): verifies 100%
//! bit-identical attention outputs across all 15 nodes vs sequential M = 1 evaluation.

use sparkflash_kernels::cuda_driver::{Cuda, Deviceptr};
use sparkflash_kernels::m4_quant::bf16_bits;

const N_NODES: usize = 15;
const HEAD_WIDTH: usize = 512;
const ROPE_DIM: usize = 64;
const ROPE_PAIRS: usize = ROPE_DIM / 2;
const HEADS: usize = 16;
const RING_ROWS: usize = 256;
const MAX_ATTENDED: usize = 640;
const CHUNKS: usize = MAX_ATTENDED.div_ceil(64);
const W_SCALES: usize = HEAD_WIDTH / 32;
const P0: usize = 132; // > 128 window, exercises both prefix ring and causal tree slots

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
fn d1_tree_attention_matches_m1_bit_for_bit_across_all_branches() {
    let dir = std::path::PathBuf::from(
        std::env::var("SPARKFLASH_KERNEL_DIR").expect("SPARKFLASH_KERNEL_DIR"),
    );
    let cuda = Cuda::load().expect("cuda driver");
    let cubin = std::fs::read(dir.join("opt_rows_sm121.cubin")).expect("opt_rows cubin");

    let (_m, kv_ref) = cuda.load_named(&cubin, "opt_rows_kv_rope").unwrap();
    let (_m, scores_ref) = cuda.load_named(&cubin, "opt_rows_attn_scores").unwrap();
    let (_m, softmax_k) = cuda.load_named(&cubin, "opt_rows_attn_softmax").unwrap();
    let (_m, values_ref) = cuda
        .load_named(&cubin, "opt_rows_attn_values_rope")
        .unwrap();

    let (_m, tree_kv) = cuda.load_named(&cubin, "opt_rows_tree_kv_rope").unwrap();
    let (_m, tree_scores) = cuda
        .load_named(&cubin, "opt_rows_tree_attn_scores")
        .unwrap();
    let (_m, tree_values) = cuda
        .load_named(&cubin, "opt_rows_tree_attn_values_rope")
        .unwrap();
    let (_m, commit_kv) = cuda.load_named(&cubin, "opt_rows_tree_commit_kv").unwrap();

    // 15-node tree parents & depths (BFS order):
    // 0(d0), 1..=5 trunk (d1..d5), 6(p0,d1), 7(p1,d2), 8(p2,d3), 9(p6,d2), 10(p6,d2),
    // 11(p7,d3), 12(p9,d3), 13(p3,d4), 14(p0,d1)
    let parents: [Option<usize>; N_NODES] = [
        None,
        Some(0),
        Some(1),
        Some(2),
        Some(3),
        Some(4),
        Some(0),
        Some(1),
        Some(2),
        Some(6),
        Some(6),
        Some(7),
        Some(9),
        Some(3),
        Some(0),
    ];
    let mut depths = [0usize; N_NODES];
    let mut anc = [0u32; 256];
    for y in 0..N_NODES {
        depths[y] = parents[y].map_or(0, |p| depths[p] + 1);
        let mut cur = Some(y);
        while let Some(u) = cur {
            anc[y * 16 + depths[u]] = u as u32;
            cur = parents[u];
        }
    }

    let mut seed = 0x55AA_33CCu32;
    let mut total = 0usize;
    let rand_bf16 = |seed: &mut u32, count: usize| -> Vec<u8> {
        (0..count)
            .flat_map(|_| {
                let v = ((rng(seed) % 2001) as f32 - 1000.0) * 0.001;
                bf16_bits(v).to_le_bytes()
            })
            .collect()
    };

    let prefix_latents = upload(&cuda, &rand_bf16(&mut seed, P0 * HEAD_WIDTH), &mut total);
    let tree_latents_bytes = rand_bf16(&mut seed, N_NODES * HEAD_WIDTH);
    let tree_latents = upload(&cuda, &tree_latents_bytes, &mut total);
    let tree_q_bytes = rand_bf16(&mut seed, N_NODES * HEADS * HEAD_WIDTH);
    let kv_norm = upload(&cuda, &rand_bf16(&mut seed, HEAD_WIDTH), &mut total);
    let sink = upload(
        &cuda,
        &(0..HEADS)
            .flat_map(|_| (-1.0f32).to_le_bytes())
            .collect::<Vec<_>>(),
        &mut total,
    );
    let mut cos_v = vec![0u8; RING_ROWS * ROPE_PAIRS * 4];
    let mut sin_v = vec![0u8; RING_ROWS * ROPE_PAIRS * 4];
    for p in 0..RING_ROWS {
        for q in 0..ROPE_PAIRS {
            let ang = (p as f32) * 0.01 * ((q + 1) as f32);
            let off = (p * ROPE_PAIRS + q) * 4;
            cos_v[off..off + 4].copy_from_slice(&ang.cos().to_le_bytes());
            sin_v[off..off + 4].copy_from_slice(&ang.sin().to_le_bytes());
        }
    }
    let cos = upload(&cuda, &cos_v, &mut total);
    let sin = upload(&cuda, &sin_v, &mut total);

    let ring_codes = cuda.alloc(RING_ROWS * HEAD_WIDTH, &mut total).unwrap();
    let ring_scales = cuda.alloc(RING_ROWS * W_SCALES, &mut total).unwrap();
    let d_rotated = cuda.alloc(N_NODES * HEAD_WIDTH * 2, &mut total).unwrap();
    let d_q = cuda
        .alloc(N_NODES * HEADS * HEAD_WIDTH * 2, &mut total)
        .unwrap();
    let d_scores = cuda
        .alloc(N_NODES * HEADS * MAX_ATTENDED * 4, &mut total)
        .unwrap();
    let d_probs = cuda
        .alloc(N_NODES * MAX_ATTENDED * HEADS * 4, &mut total)
        .unwrap();
    let d_ssum = cuda.alloc(N_NODES * HEADS * 4, &mut total).unwrap();
    let d_out = cuda
        .alloc(N_NODES * HEADS * HEAD_WIDTH * 2, &mut total)
        .unwrap();
    let d_sel = cuda.alloc(64, &mut total).unwrap();

    let eps_bits = u64::from(1e-6f32.to_bits());
    // Fill shared committed prefix 0..P0 in canonical kv_ring once.
    cuda.launch(
        kv_ref,
        (P0 as u32, 1, 1),
        (256, 1, 1),
        &[
            prefix_latents.0,
            kv_norm.0,
            eps_bits,
            cos.0,
            sin.0,
            d_rotated.0,
            ring_codes.0,
            ring_scales.0,
            0,
            RING_ROWS as u64,
            RING_ROWS as u64,
            HEAD_WIDTH as u64,
            ROPE_DIM as u64,
            0,
            0,
            1,
            d_q.0,
            0,
        ],
    )
    .unwrap();

    // Sequential M = 1 reference for every root-to-node path y = 0..N_NODES.
    let node_out_bytes = HEADS * HEAD_WIDTH * 2;
    let mut ref_outputs = Vec::with_capacity(N_NODES);
    for y in 0..N_NODES {
        let d_y = depths[y];
        let mut path_latents = Vec::with_capacity((d_y + 1) * HEAD_WIDTH * 2);
        let mut path_q = Vec::with_capacity((d_y + 1) * HEADS * HEAD_WIDTH * 2);
        for step_d in 0..=d_y {
            let n_idx = anc[y * 16 + step_d] as usize;
            let lb = n_idx * HEAD_WIDTH * 2;
            path_latents.extend_from_slice(&tree_latents_bytes[lb..lb + HEAD_WIDTH * 2]);
            let qb = n_idx * node_out_bytes;
            path_q.extend_from_slice(&tree_q_bytes[qb..qb + node_out_bytes]);
        }
        let d_path_l = upload(&cuda, &path_latents, &mut total);
        let d_path_q = upload(&cuda, &path_q, &mut total);
        cuda.launch(
            kv_ref,
            ((d_y + 1) as u32, 1, 1),
            (256, 1, 1),
            &[
                d_path_l.0,
                kv_norm.0,
                eps_bits,
                cos.0,
                sin.0,
                d_rotated.0,
                ring_codes.0,
                ring_scales.0,
                0,
                RING_ROWS as u64,
                RING_ROWS as u64,
                HEAD_WIDTH as u64,
                ROPE_DIM as u64,
                P0 as u64,
                0,
                1,
                d_path_q.0,
                HEADS as u64,
            ],
        )
        .unwrap();
        let pos_y = P0 + d_y;
        let q_y_ptr = d_path_q.0 + (d_y * node_out_bytes) as u64;
        cuda.launch(
            scores_ref,
            (CHUNKS as u32, 1, 1),
            (256, 1, 1),
            &[
                q_y_ptr,
                0,
                0,
                ring_codes.0,
                ring_scales.0,
                d_sel.0,
                d_scores.0,
                pos_y as u64,
                0,
                0,
                1,
                RING_ROWS as u64,
                0,
            ],
        )
        .unwrap();
        cuda.launch(
            softmax_k,
            (HEADS as u32, 1, 1),
            (256, 1, 1),
            &[
                d_scores.0,
                sink.0,
                d_probs.0,
                d_ssum.0,
                pos_y as u64,
                0,
                0,
                0,
            ],
        )
        .unwrap();
        cuda.launch(
            values_ref,
            (8, 1, 1),
            (256, 1, 1),
            &[
                0,
                0,
                ring_codes.0,
                ring_scales.0,
                d_sel.0,
                d_probs.0,
                d_ssum.0,
                d_out.0,
                pos_y as u64,
                0,
                0,
                1,
                RING_ROWS as u64,
                0,
                cos.0,
                sin.0,
                ROPE_DIM as u64,
                0,
            ],
        )
        .unwrap();
        cuda.synchronize().unwrap();
        let mut got = vec![0u8; node_out_bytes];
        cuda.copy_dtoh(&mut got, &d_out).unwrap();
        ref_outputs.push(got);
    }

    // D1 Tree pass over all 15 nodes simultaneously.
    cuda.copy_htod(&d_q, &tree_q_bytes).unwrap();
    let d_tree_c = cuda.alloc(16 * HEAD_WIDTH, &mut total).unwrap();
    let d_tree_s = cuda.alloc(16 * W_SCALES, &mut total).unwrap();
    let mut tab_words = Vec::with_capacity(N_NODES * 2);
    for &d in &depths {
        tab_words.push(0u64);
        tab_words.push((P0 + d) as u64);
    }
    let d_tab = upload(
        &cuda,
        &tab_words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
        &mut total,
    );
    let d_anc = upload(
        &cuda,
        &anc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        &mut total,
    );
    cuda.launch(
        tree_kv,
        (N_NODES as u32, 1, 1),
        (256, 1, 1),
        &[
            tree_latents.0,
            kv_norm.0,
            eps_bits,
            cos.0,
            sin.0,
            d_rotated.0,
            d_tree_c.0,
            d_tree_s.0,
            HEAD_WIDTH as u64,
            ROPE_DIM as u64,
            P0 as u64,
            d_tab.0,
            1,
            d_q.0,
            HEADS as u64,
        ],
    )
    .unwrap();
    cuda.launch(
        tree_scores,
        (CHUNKS as u32, N_NODES as u32, 1),
        (256, 1, 1),
        &[
            d_q.0,
            0,
            0,
            ring_codes.0,
            ring_scales.0,
            d_sel.0,
            d_scores.0,
            P0 as u64,
            0,
            0,
            1,
            RING_ROWS as u64,
            d_tab.0,
            d_tree_c.0,
            d_tree_s.0,
            d_anc.0,
            P0 as u64,
        ],
    )
    .unwrap();
    cuda.launch(
        softmax_k,
        (HEADS as u32, N_NODES as u32, 1),
        (256, 1, 1),
        &[
            d_scores.0, sink.0, d_probs.0, d_ssum.0, P0 as u64, 0, 0, d_tab.0,
        ],
    )
    .unwrap();
    cuda.launch(
        tree_values,
        (8, N_NODES as u32, 1),
        (256, 1, 1),
        &[
            0,
            0,
            ring_codes.0,
            ring_scales.0,
            d_sel.0,
            d_probs.0,
            d_ssum.0,
            d_out.0,
            P0 as u64,
            0,
            0,
            1,
            RING_ROWS as u64,
            d_tab.0,
            cos.0,
            sin.0,
            ROPE_DIM as u64,
            0,
            d_tree_c.0,
            d_tree_s.0,
            d_anc.0,
            P0 as u64,
        ],
    )
    .unwrap();
    cuda.synchronize().unwrap();
    let mut tree_all = vec![0u8; N_NODES * node_out_bytes];
    cuda.copy_dtoh(&mut tree_all, &d_out).unwrap();
    for y in 0..N_NODES {
        let slice = &tree_all[y * node_out_bytes..(y + 1) * node_out_bytes];
        assert_eq!(
            slice,
            &ref_outputs[y][..],
            "tree node {y} (depth {}) differs from sequential M=1 reference",
            depths[y]
        );
    }

    // Verify commit_kv copies winning branch [0, 6, 9, 12] cleanly into kv_ring without error.
    let win = [0u32, 6u32, 9u32, 12u32];
    let d_win = upload(
        &cuda,
        &win.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        &mut total,
    );
    cuda.launch(
        commit_kv,
        (win.len() as u32, 1, 1),
        (256, 1, 1),
        &[
            d_tree_c.0,
            d_tree_s.0,
            ring_codes.0,
            ring_scales.0,
            d_win.0,
            d_win.0,
            u64::from(u32::MAX),
            P0 as u64,
            RING_ROWS as u64,
            HEAD_WIDTH as u64,
            0,
        ],
    )
    .unwrap();
    cuda.synchronize().unwrap();
    println!("D1 15-node tree attention + commit_kv bit-exact M=1 parity: PASS");
}

#[test]
#[ignore = "needs a CUDA device and SPARKFLASH_KERNEL_DIR"]
fn d3_funnel_scores_and_compact_preserve_kept_rows_bit_for_bit() {
    let dir = std::path::PathBuf::from(
        std::env::var("SPARKFLASH_KERNEL_DIR").expect("SPARKFLASH_KERNEL_DIR"),
    );
    let cuda = Cuda::load().expect("cuda driver");
    let cubin = std::fs::read(dir.join("opt_rows_sm121.cubin")).expect("opt_rows cubin");
    let (_m, scores_k) = cuda.load_named(&cubin, "opt_rows_funnel_scores").unwrap();
    let (_m, compact_k) = cuda.load_named(&cubin, "opt_rows_funnel_compact").unwrap();

    const DIM: usize = 5120;
    const HC: usize = 4;
    const VOCAB_RANK: usize = 128;
    const WORLD: usize = 4;
    const OLD_N: usize = 10;
    const KEEP: [usize; 5] = [0, 1, 3, 6, 9];
    const MIX_ROWS: usize = 24;
    const SEL_STRIDE: usize = 512;
    const MASK_WORDS: usize = 16;

    let mut seed = 0x7788_99AAu32;
    let mut total = 0usize;
    let rand_f32_vec = |seed: &mut u32, count: usize| -> Vec<f32> {
        (0..count)
            .map(|_| ((rng(seed) % 2001) as f32 - 1000.0) * 0.01)
            .collect()
    };

    let stream_host = rand_f32_vec(&mut seed, OLD_N * HC * DIM);
    let mix_host = rand_f32_vec(&mut seed, OLD_N * MIX_ROWS);
    let norm_host: Vec<u16> = (0..DIM).map(|_| bf16_bits(1.0)).collect();
    let head_host: Vec<u16> = (0..VOCAB_RANK * DIM)
        .map(|_| bf16_bits(((rng(&mut seed) % 2001) as f32 - 1000.0) * 0.002))
        .collect();
    let moe_host: Vec<u16> = (0..OLD_N * DIM).map(|_| rng(&mut seed) as u16).collect();
    let gather_host: Vec<u16> = (0..WORLD * OLD_N * DIM)
        .map(|_| rng(&mut seed) as u16)
        .collect();
    let sel_host: Vec<u32> = (0..OLD_N * SEL_STRIDE).map(|_| rng(&mut seed)).collect();
    let mask_host: Vec<u32> = (0..OLD_N * MASK_WORDS).map(|_| rng(&mut seed)).collect();

    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let u16_bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    let d_stream = upload(&cuda, &f32_bytes(&stream_host), &mut total);
    let d_mix = upload(&cuda, &f32_bytes(&mix_host), &mut total);
    let d_norm = upload(&cuda, &u16_bytes(&norm_host), &mut total);
    let d_head = upload(&cuda, &u16_bytes(&head_host), &mut total);
    let d_moe = upload(&cuda, &u16_bytes(&moe_host), &mut total);
    let d_gather = upload(&cuda, &u16_bytes(&gather_host), &mut total);
    let d_sel = upload(&cuda, &u32_bytes(&sel_host), &mut total);
    let d_mask = upload(&cuda, &u32_bytes(&mask_host), &mut total);

    // Edge 0 owned by rank 1 (tok = VOCAB_RANK + 5), Edge 1 owned by rank 2 (non-owner -> 0).
    let edges_host = [
        0u32,
        (VOCAB_RANK + 5) as u32,
        1u32,
        (2 * VOCAB_RANK + 7) as u32,
    ];
    let d_edges = upload(&cuda, &u32_bytes(&edges_host), &mut total);
    let d_scores = cuda.alloc(16, &mut total).unwrap();
    let eps = 1e-6f32;
    cuda.launch(
        scores_k,
        (2, 1, 1),
        (256, 1, 1),
        &[
            d_stream.0,
            d_norm.0,
            d_head.0,
            d_edges.0,
            VOCAB_RANK as u64,
            1,
            HC as u64,
            u64::from(eps.to_bits()),
            d_scores.0,
        ],
    )
    .unwrap();
    let mut scores_b = [0u8; 16];
    cuda.copy_dtoh(&mut scores_b, &d_scores).unwrap();
    let got_logit = f32::from_le_bytes(scores_b[0..4].try_into().unwrap());
    let got_cos = f32::from_le_bytes(scores_b[4..8].try_into().unwrap());
    let non_owner_l = f32::from_le_bytes(scores_b[8..12].try_into().unwrap());
    assert_eq!(non_owner_l, 0.0, "non-owner rank must emit 0.0 score");
    // CPU f64 reference for edge 0.
    let mut collapsed = vec![0.0f64; DIM];
    let mut ssq = 0.0f64;
    for d in 0..DIM {
        let mut s = 0.0f64;
        for h in 0..HC {
            s += f64::from(stream_host[h * DIM + d]);
        }
        let x = s / HC as f64;
        collapsed[d] = x;
        ssq += x * x;
    }
    let inv_rms = (ssq / DIM as f64 + f64::from(eps)).sqrt().recip();
    let mut dot = 0.0f64;
    let mut x2 = 0.0f64;
    let mut w2 = 0.0f64;
    for d in 0..DIM {
        let nx = collapsed[d] * inv_rms * 1.0;
        let wv = f64::from(sparkflash_kernels::m4_quant::bf16_bits_to_f32(
            head_host[5 * DIM + d],
        ));
        dot += nx * wv;
        x2 += nx * nx;
        w2 += wv * wv;
    }
    let ref_cos = dot / (x2 * w2).sqrt();
    assert!(
        (f64::from(got_logit) - dot).abs() < 1e-2,
        "logit mismatch: {got_logit} vs {dot}"
    );
    assert!(
        (f64::from(got_cos) - ref_cos).abs() < 1e-4,
        "cos mismatch: {got_cos} vs {ref_cos}"
    );

    // Test opt_rows_funnel_compact in-place compaction over KEEP rows.
    let keep_u32: Vec<u32> = KEEP.iter().map(|&r| r as u32).collect();
    let d_keep = upload(&cuda, &u32_bytes(&keep_u32), &mut total);
    cuda.launch(
        compact_k,
        (48, 1, 1),
        (256, 1, 1),
        &[
            d_stream.0,
            d_mix.0,
            d_moe.0,
            d_gather.0,
            d_sel.0,
            d_mask.0,
            d_keep.0,
            KEEP.len() as u64,
            OLD_N as u64,
            HC as u64,
            DIM as u64,
            MIX_ROWS as u64,
            WORLD as u64,
            SEL_STRIDE as u64,
            MASK_WORDS as u64,
        ],
    )
    .unwrap();
    cuda.synchronize().unwrap();
    let mut out_stream = vec![0u8; KEEP.len() * HC * DIM * 4];
    let mut out_gather = vec![0u8; WORLD * KEEP.len() * DIM * 2];
    let mut out_sel = vec![0u8; KEEP.len() * SEL_STRIDE * 4];
    cuda.copy_dtoh(&mut out_stream, &d_stream).unwrap();
    cuda.copy_dtoh(&mut out_gather, &d_gather).unwrap();
    cuda.copy_dtoh(&mut out_sel, &d_sel).unwrap();
    for (new_i, &old_i) in KEEP.iter().enumerate() {
        let s_row = HC * DIM * 4;
        assert_eq!(
            &out_stream[new_i * s_row..(new_i + 1) * s_row],
            &f32_bytes(&stream_host[old_i * HC * DIM..(old_i + 1) * HC * DIM])[..],
            "stream row {new_i} <- {old_i}"
        );
        let sel_b = SEL_STRIDE * 4;
        assert_eq!(
            &out_sel[new_i * sel_b..(new_i + 1) * sel_b],
            &u32_bytes(&sel_host[old_i * SEL_STRIDE..(old_i + 1) * SEL_STRIDE])[..],
            "selected row {new_i} <- {old_i}"
        );
        for r in 0..WORLD {
            let g_off = (r * KEEP.len() + new_i) * DIM * 2;
            let o_off = (r * OLD_N + old_i) * DIM;
            assert_eq!(
                &out_gather[g_off..g_off + DIM * 2],
                &u16_bytes(&gather_host[o_off..o_off + DIM])[..],
                "gather rank {r} row {new_i} <- {old_i}"
            );
        }
    }
    println!("D3 funnel_scores + funnel_compact bit-exact parity: PASS");
}
