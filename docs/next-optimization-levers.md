# Next 20 Optimization Levers: 10 Decode + 10 Prefill

This document records the roadmap for breaking **100+ tok/s on single-stream prose** and substantially accelerating both short-turn and long-context prefill on `deepseek-ai/DeepSeek-V4.1-Flash` across the four-node DGX Spark cluster (`sm_121a`, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X per node, TP=4 with RoCE direct-RDMA write exchange).

## Baseline Profile Summary (`.80` Cluster, Post First-10-Levers)

From steady-state Nsight Systems captures on `.80:18000` (`/tmp/nsys_final_c1.sqlite` and `/tmp/nsys_final_c8.sqlite`) and HTTP serving benchmarks (`tokens=256`, `rounds=3`):

- **GPU Utilization**: `98.15%` busy at `c=1` (`<50 µs` gap ratio `1.02%`, `6302.97 ms` total kernel time captured), `97.69%` busy at `c=8` (`<50 µs` gap ratio `0.71%`, `13959.72 ms` total kernel time captured).
- **`bench_serving.py` medians**: `c=1: 88.53 agg / 89.13 per`, `c=2: 165.91 agg / 83.80 per`, `c=4: 202.45 agg / 53.71 per`, `c=8: 283.13 agg / 38.49 per`.
- **`bench_ds`**: `c=1 prose: 77.80 tok/s` (`accept=2.476`, `step=31.82 ms`), `c=1 code: 91.08 tok/s` (`accept=3.173`, `step=34.84 ms`), `c=8 code: 31.03 per / 209.07 agg tok/s` (`accept=2.574`, `step=83.14 ms`).
- **Top `c=1` kernel breakdown** (`6302.97 ms` total):
  - `opt_gemv_mma_fp8a_bf16o_m1`: `24.46%` (`1541.57 ms`, `20762` calls, `74.25 µs/call`)
  - `opt_moe_gate_up_dedup_sm121`: `13.47%` (`849.08 ms`, `3520` calls, `241.22 µs/call`)
  - `opt_moe_down_dedup_sm121`: `8.89%` (`560.34 ms`, `3787` calls, `147.97 µs/call`)
  - `opt_exchange_stage_bf16`: `5.18%` (`326.54 ms`, `8536` calls, `38.25 µs/call`)
  - `opt_rows_mhc_post_partials_ranks_rb2`: `4.49%` (`282.81 ms`) + `opt_rows_mhc_tail`: `3.35%` (`210.92 ms`) + `opt_rows_mhc_partials_rb2`: `0.68%` (`42.62 ms`) + `opt_rows_mhc_post_ranks`: `0.65%` (`40.81 ms`) = **`9.17%` in mHC seams/posts**
  - `opt_gemv_mma_fp8a_f32o_m1`: `4.24%` (`267.51 ms`, `3600` calls)
  - `opt_rows_shared_swiglu_fp8`: `3.36%` (`211.93 ms`)
  - `opt_rmsnorm_quant_bf16`: `3.30%` (`208.00 ms`)
  - `opt_gemv_mma_bf16a_fp8q_m1`: `3.23%` (`203.39 ms`)
  - `opt_router_stage1_sm121` (`2.62%`) + `opt_router_stage2_sm121` (`2.22%`) = `4.84%`
  - Attention (`scores` `1.16%` + `softmax` `0.89%` + `values_rope` `1.21%`) = `3.26%`
  - Drafter (`markov_fold_seqs_mma` `1.31%` + `pick_prob` `0.71%` + `head_fp8t` `1.07%` + ...)

Because GPU utilization is already `98.15%`, hitting **100+ tok/s on prose** requires algorithmic and architectural work on *both* factors of:
$$\text{tok/s} = \frac{\mathbb{E}[\text{accepted} + 1]}{\mathbb{E}[\text{step\_ms}]}$$
while preserving **100% bit-exactness** relative to single-row (`M = 1`) execution on every target emission.

---

## Next 10 Decode Levers (`D1`–`D10`)

### D1. Speculative Token-Tree Verification in Unused `m16` MMA Lanes
- **Target impact**: `+30–45%` prose tok/s via higher expected accepted length per verify step (`~2.48 -> ~3.6–4.2`), zero extra dense or LM-head weight reads at `c=1`.
- **Observation**: Prose step wall-clock (`31.82 ms`) is actually lower than code (`34.84 ms`); prose trails solely on linear acceptance length (`2.476` vs `3.173+`). Meanwhile, DSpark (`crates/sparkflash-forward/src/tp4_forward/draft.rs`) computes base logits `draft.logits[0..5][vocab]` for `[anchor, noise × 4]` in **one parallel forward pass**. Furthermore, `opt_gemv_mma_tile` (`MT=1`) and `opt_head_screen_mma` execute `m16` Tensor-Core tiles where rows `5..15` are currently zero-padded at `c=1`.
- **Design**:
  1. During the Markov drafting phase, retain top-$B$ candidates at low-confidence slots (`k <= 2` top-2/top-3 fanout) to build a **probability-optimal candidate tree of `<= 15` nodes** (fitting in `1` `m16` tile: `[anchor, up to 14 tree nodes]`) with **zero extra MTP layer passes** and **zero extra `draft_head_logits` passes**.
  2. Assign each tree node `u` its `depth(u)` for RoPE (`p0 + depth(u)`), an ancestor mask `anc_mask[u]` (16-bit mask of active ancestors + own compressed window/store writes), and an isolated tree-scratch slot in `kv_ring` and `seam_ring` (`compressor`), extending `opt_rows_attn_scores` / `opt_rows_attn_softmax` / `opt_rows_attn_values_rope` and the compressor/indexer seam to evaluate tree attention against exact prefix ancestors.
  3. On verification, walk greedy longest-match path (or multi-branch residual speculative sampling when `T > 0`), commit only the winning path's KV/compressor/recurrent state into the canonical sequence positions, and rewind the rest. All dense GEMMs and the screened head execute identically per row; only the extra `m16` lanes are populated (`~2–3 ms` marginal routed-MoE read cost from sibling expert collapse).

### D2. Cauchy-Schwarz Certified Shortlisting + 1-Pass Jacobi Collapse of the 5-Step Markov Head
- **Target impact**: `-1.1 to -1.3 ms/step` at `c=1` (`opt_draft_markov_fold_seqs_mma` `82.7 ms`, `opt_draft_pick_prob` `44.6 ms`, plus 5 RDMA barrier rounds per step).
- **Observation**: `draft_head` executes `k = 5` sequential Markov steps (`opt_draft_markov_fold_seqs_mma`), reading the entire `markov_head` (`[32320][256]` BF16 = `16.5 MB/rank`) and exchanging across all 4 ranks **5 times per step** (`82.7 MB` DRAM reads + 5 network round-trips).
- **Design**:
  1. Precompute static per-row 64-dim block L2 norms $\|H_{v,b}\|_2$ (`517 KB/rank`) of `markov_head` once at open.
  2. Emit step-0 argmax + greedy speculative warm-start `t_hat[1..k]` directly or via a **single batched `m16` Jacobi MMA pass** over `[anchor, t_hat[1..k-1]]` (reading `markov_head` **once** for all `k` steps, analogous to `dfly2.rs` Jacobi iterations), OR compute a certified Cauchy-Schwarz upper bound per vocab entry on step 0 while logits sit in shared memory / L2 to shortlist `<= 256` candidate vocab IDs/rank whose upper bound $\ell_{s,v}^{\text{base}} + \sum_b \|H_{v,b}\|_2 \|e_b(t_s)\|_2$ can exceed the best lower bound.
  3. Any step whose Jacobi prediction matches (`t_new[s] == t_hat[s]`, the common sequential agreement case) needs **0 additional DRAM passes over `markov_head`**; mismatched suffixes resolve over the tiny `<128 KB` shortlist in L1/L2, or verify in one converged tail pass.

### D3. Mid-Network "Funnel Verification" (Causal Prefix Truncation of Doomed Drafts at Layer 19)
- **Target impact**: `-1.5 to -3.0 ms/step` on rejected tails and unchosen `D1` tree branches, **100% bit-identical to `M = 1`**.
- **Mathematical Proof**: Because causal (and tree-masked) attention at row $r$ never attends to rows $r' > r$ (or non-ancestors), dropping tail rows $r > k'$ (or dead tree subtrees) at Layer 19 (end of the encoder half) changes **zero** bits for surviving prefix rows $0..k'$ through Layers `20..39` and the LM head. Dropping a draft that would have been rejected saves 20 layers of 384-expert MoE reads (`~1.0–1.5 ms` per pruned branch) at zero cost in emitted tokens; a false positive only caps that step's acceptance at $k' + 1$ exact target tokens, never altering the sequence.
- **Design**: Add a lightweight deterministic L19 early-exit check (`SPARKFLASH_FUNNEL_L19`) gated on `hidden` / tap projection divergence (or low drafter confidence + L19 norm/logit margin on the last accepted anchor vs draft), reducing a unified active row mask before Layer 20 (`run_layer_attn_seam`) and syncing a single shared truncation mask/count across TP=4 ranks inside Layer 19's existing exchange so collectives stay locked.

### D4. Algebraic Projection Concatenation + 48-SM Wave De-Quantization + Split-PDL Weight Prefetch
- **Target impact**: `-2.8 to -3.8 ms/step` at `c=1` (`opt_gemv_mma_*` currently accounts for `31.93%` of `c=1` decode time).
- **Observation**:
  1. `wq_a` (`cols=1280` -> `40` CTAs) and `wkv` (`cols=512` -> `16` CTAs) run sequentially behind a grid barrier despite consuming identical `(act_codes, act_scales)`, leaving 8 and 32 of GB10's **48 SMs idle** per launch.
  2. `wo_a` (`8 groups × o_lora_rank(1024)/32` with `n16` = `64` CTAs on `48` SMs -> `48 + 16` = 33% utilization in wave 2), `wo_b` (`160` CTAs -> `96 + 64`), and `shared gate/up` (`36` CTAs -> 12 SMs idle) suffer severe **48-SM tail-wave quantization**.
  3. All `opt_gemv_mma_*` entries use `OPT_PDL_ENTRY()`, blocking global weight prefetch until the prior kernel finishes rather than using `OPT_PDL_LAUNCH()` + weight prefetch + `OPT_PDL_WAIT()`.
- **Design**:
  1. **Concatenated `[wq_a; wkv]` fusion**: Add a dual-output / concatenated-weight launch path (or fused dual-matrix GEMV reading `act_codes` once and dispatching CTAs `0..40` to `wq_a` and `40..56` to `wkv`, plus optional Split-K=2 -> `112` CTAs keeping fixed 8-warp reduction order when `n <= 8`). Also concatenate `[wq_b; indexer_wq_b]` on the 8 index layers (`256 + 128 = 384 = 8 × 48` CTAs, zero tail wave).
  2. **Wave-balanced persistent/split-tile `N`-mapping** for `wo_a` (`64` -> `48`-aligned or `n8`/`K`-split CTAs preserving the exact per-column 8-warp reduction tree) and `shared_down`/`wo_b`.
  3. **Split-PDL Weight Prefetch**: Move `OPT_PDL_LAUNCH()` to kernel entry, issue the first `OPT_G_DEPTH` weight + scale loads (`wt`, `st`) first, and execute `OPT_PDL_WAIT()` only before reading activation pointers (`a`, `a_scales`).

### D5. Lossless BF16 Compaction of `fn_w` + Unrestricted `rb4`/`rb8` Fused `post_partials_ranks` + Single-Launch Tail
> **Status (2026-12-09):** `D5.3` and `D5.2` were implemented, proven bit-exact and **reverted** (`-0.47%` at
> `c=1`); see [Measured & Reverted: `D5`](#measured--reverted-d5-seam-tail-widening-2026-12-09-80-cluster).
> **Challenged & revised:** `D5.3` retries are **dropped** (`opt_rows_mhc_tail`'s `35 µs` CUPTI average is ~`27.5 µs`
> of `OPT_PDL_ENTRY()` overlap during `partials_rb2`'s tail wave + `~7.0 µs` true wall cost = `~0.60 ms/step`),
> while **`D5.1` (standalone BF16 `fn_w` compaction) is restored** at a corrected `-0.35 to -0.55 ms/step` target
> because 1-warp `opt_rows_prefetch_l2` (`4.0 µs` avg, `~1.1 MB` max) cannot hide `3.93 MB/layer` (`157.3 MB/step`)
> on a `98.15%`-busy unified memory bus; see [Critical Review & Revised Plan](#critical-review-challenged-results--revised-plan-to-100-toks-prose).
- **Target impact**: `-1.4 ms/step` at `c=1`, `-4.5 ms/step` (`4.3%`) at `c=8`.
- **Observation**: `mHC` seams and posts take `9.17%` of `c=1` and `8.0%` of `c=8`:
  1. `hc_attn_fn` and `hc_ffn_fn` (`[24][20480]` FP32 = `3.93 MB/layer` = `157.3 MB/step`) originate from a `"dtype": "bfloat16"` model and only fill BF16-exact values, wasting `2x` DRAM bandwidth (`78.6 MB/step`).
  2. `post_partials_ranks` only compiles `rb1/rb2` and fuses only when `n < 16`, forcing `n = 4..8` at `c=1` to re-read `fn_w` 2–4x per seam and forcing `c=8` (`n >= 16`) onto the unfused `opt_rows_mhc_post_ranks` path (`600.26 ms` in `nsys_final_c8`).
  3. `opt_rows_mhc_tail` adds 80 separate launches (`210.92 ms` in `c=1`) and writes/re-reads `row_buf` in global memory.
- **Design**: Verify BF16 exactness (`(bits & 0xFFFF) == 0`) at model open, store `fn_w` as BF16 and shift `<< 16` in registers; compile `rb4`/`rb6`/`rb8` variants of `post_partials_ranks` and lift the `n < 16` cap; fold `or_seam_tail` into the final finishing CTA of each row via atomic ticket (`s_last`).

### D6. Backbone Fusion Parity + Lossy-Licenced MXFP8 `main_proj` & MXFP4 Head in DSpark
> **Status (2026-12-10): bugs fixed and re-measured; fusions ON by default, MXFP4 head opt-in**
> (`18d8c1af`, `69561d5a`, `bd11edc1`, plus the D6 fix commit).
>
> The earlier `-31.2%` regression (`/tmp/sf_d6/20261210T004336Z`) had two bugs: (1) `draft_moe`
> launched `OptKind::Fp8aBf16o` into the `f32` `b.shared_out` buffer instead of calling
> `launch_decode_mma_fp8a_f32o`, corrupting every stage's shared-expert output; and (2)
> `opt_draft_head_fp4t` used `ex - 3 + 127`, clipping blocks with mantissa `> 0.75`.
>
> **Re-measured after fixing both (`/tmp/sf_d6/20261210T013627Z`, 4 ranks, 8 diverse
> prompts, greedy, A/B/C/A/B/C):**
>
> | arm | tok/s | accept | step |
> |---|---|---|---|
> | `a1-base` / `a2-base` | 79.59 / 79.36 | 2.7434 | 34.81 / 34.84 ms |
> | `b1-d6-fuse` / `b2-d6-fuse` | 79.64 / 79.63 | 2.7434 | 34.85 / 34.82 ms |
> | `c1-d6-both` / `c2-d6-both` | 79.14 / 79.16 | 2.6176 | 33.81 / 33.81 ms |
>
> - **`D6-FUSE` (`79.63` vs `79.47 tok/s`, `+0.20%`, spread `0.01`)**: acceptance is `2.7434`
>   on all 8 prompts, `8/8` byte-identical text, `435/435` forward lib tests pass. Now **on
>   by default** (`SPARKFLASH_DRAFT_FUSE=0` disables).
> - **`D6-FUSE+FP4` (`79.15 tok/s`, `-0.61%` vs `D6-FUSE`)**: the ceiling-scaled MXFP4 head
>   saves `~1.0 ms/step` (`34.82 -> 33.81 ms`) and wins on 4/8 prompts (`prose`, `code`,
>   `dialog`, `summary`), but drops median acceptance `2.7434 -> 2.6176` (`-4.6%`). Kept **off
>   by default** (`SPARKFLASH_DRAFT_HEAD_FP4=1` enables).
> - Sub-item 2 (`main_proj` in `Fp8aBf16o`) remains skipped (no dense row fp8 variant, norm
>   reads f32, small A-traffic vs `19.7 MB` weight).
- **Target impact**: `-1.4 to -1.9 ms/step`.
- **Observation**: `draft.rs` (`draft_seed`, `draft_stages`, `draft_head`) still runs unfused `row_norm + quantise_bf16`, `rope + draft_kv`, `attn + inv_rope`, `wo_a (Bf16aBf16o) + quantise_bf16`, `swiglu_released + F32aF32o shared down`, `opt_sum_ranks_bf16 + rows_post + rows_seam`, and `F32aF32o` on `main_proj` (`19.7 MB/rank`). Meanwhile `draft_head_logits` streams `165.5 MB/rank` of FP8 head weights (`opt_mma_head_fp8t_f32o`, `759.7 µs/step`).
- **Design**:
  1. Port `rmsnorm_quant`, `kv_rope`, `wo_a_fp8q`, `shared_swiglu_fp8` + `fp8a_f32o`, and `post_ranks`/`post_partials_ranks` into `draft_stages`.
  2. Fuse MXFP8 quant into `opt_draft_taps` and run `draft_seed` (`main_proj`) in `Fp8aBf16o`.
  3. Quantize DSpark's private head copy (`draft.head_fp8`) into **MXFP4 (`E2M1 × UE8M0`, `~88 MB/rank`)** using `kind::mxf8f6f4` (allowed under DSpark's lossy-drafter rule), cutting draft head bandwidth nearly in half (`~760 µs -> ~390 µs`).

### D7. Split `post` / `wait` Direct-RDMA Pipelining Around `fn_w`, Taps & Engram
> **Status (2026-12-09):** Consumer-side wait split **deferred** (`~0.4–0.8 ms/step` ceiling vs ABI/fence risk).
> **Challenged & revised (`D7-lite`):** Replace with 4-warp `opt_rows_prefetch_l2` + `<= 9.5 MB` span cap (drop
> `10.49 MB` `wq_b` from `prefetch_attention` so it stops overflowing the `4–15 µs` RDMA window / evicting `fn_w + wq_a + wkv`);
> `opt_exchange_collect`'s `116.4 µs` CUPTI duration is resolved as `OPT_PDL_ENTRY()` overlap on 1-CTA `stage`, not copy cost.
- **Target impact**: `-1.0 to -1.5 ms/step` at `c=1`, `-2.0 ms/step` at `c=8`.
- **Observation**: `opt_exchange_stage_bf16` (`5.18%` of `c=1`, `6.44%` of `c=8`, `~25 µs/round × 93 rounds`) stalls the compute stream spin-waiting on NIC arrival flags.
- **Design**: Keep the exact synchronous global round ordering (`seq` queue unchanged, zero desync risk), but split staging into `opt_exchange_post` (GPU-to-slab copy + `__threadfence_system()` + `doorbell = seq`, returning in `~6 µs`) and move the `control[lane] >= seq` poll inside the consuming `or_seam_partials_rb` warp *after* issuing `opt_draft_taps`, `rows_engram` (CPU-NVMe/WKV), and loading `fn_w` (`1.97 MB`), overlapping RDMA wire latency with useful compute on all 80 layer seams.

### D8. Right-Sized (`4–6 MiB`) Hardware L2 Persistence Pinning + Submodular Expert-Collapse Batch Pricing
> **Revised (2026-12-09):** Capped L2 persistence target from `18 MiB` down to **`4–6 MiB`**. Hot decode state
> (`b.stream` `~0.57 MB` + 40-layer 128-row SWA rings `~2.95 MB` + quantized activations) is only `~3.6 MB`; pinning
> `18 MiB` of GB10's `24 MiB` L2 would leave just `6 MiB` for `opt_moe_gate_up_dedup` sibling weight reuse and `prefetch_l2`, thrashing L2.
- **Target impact**: `+4%` at `c=1`, `+10–15%` at `c=8..16`.
- **Design**: Configure `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` to `18 MiB` on GB10 and set `CU_ACCESS_PROPERTY_PERSISTING` windows on `b.stream`, the 40 sliding-window KV rings (`2.7 MB`), and compressed activation slabs, keeping streaming weights on `.cs` / `.nc.L1::no_allocate` so weight sweeps never evict hot activations. In `batch.rs::share_rows`, replace linear row pricing with calibrated submodular expert-collapse marginal pricing across lanes (`5.9 * rows^0.34` intra-lane vs `29.5 * rows^0.24` inter-lane).

### D9. Zero-Weight Prompt/History Suffix-Automaton Hybridized with DSpark
- **Target impact**: `+0.3–0.7` accepted tokens/step on multi-turn chat, prose, RAG, and agentic tool calls.
- **Design**: Generalize `Openings` into an `O(1)`-update CPU Suffix Automaton built asynchronously over prompt + cached history + emitted prefix during the `31 ms` GPU verify pass. When a high-specificity n-gram match (`>= 3` tokens) exists, either extend DSpark's linear chain to depth `7–10` (within `R_MAX = 64`, 0 extra MTP passes) or inject the suffix continuation as a 2nd branch in `D1` tree verification when DSpark confidence `< 0.75`.

### D10. Tensor-Core `m16`-Head Decode MLA + Persistent FP4-Packed Decode Indexer
- **Target impact**: `2.5x–6x` faster long-context (`64K–1M`) decode on `.247`-resumed sessions.
- **Design**:
  1. In decode (`rows.rs`), replace uncompressed FP32 `ring.index_keys` scoring (`512 B/key` + `fp4_round_trip_bf16_to_f32` taking `70.35 ms` at `c=8`) by appending completed decode groups directly into the fragment-ordered FP4+UE8M0 store (`68 B/key`, **7.5x smaller**) and running Tensor-Core `opt_mma_index_scores` (`kind::mxf4nvf4`).
  2. Reformulate `opt_rows_attn_scores` (`16` query heads sharing `num_key_value_heads = 1`, `head_dim = 512`) as a Split-K `m16n8k16` / `mxf8f6f4` Tensor-Core Flash-Decoding kernel across the `640` attended slots, saturating all 48 SMs at `c=1`.

---

## Next 10 Prefill Levers (`P1`–`P10`)

### P1. Exact Causal-Cone "Staircase" Horizon Pruning Across Decoder Layers `L21..L39`
- **Impact**: `~50%` fewer token-layers executed in the `L21..L39` decoder tail (`1.35x–1.55x` faster `2.5K–8K` prefill), **100% bit-identical**.
- **Design**: `decoder_warm()` (`2,541` tokens) currently executes all 19 upper layers as a flat rectangle (`19 × 2,541`). Since layers `21..39` only attend to their `W = 128` sliding window plus `L20`'s compressed KV, layer $\ell \in \{21..39\}$ only affects final logits and live state within its causal horizon $(39 - \ell)(W - 1) + W_{\text{mtp}}$ (`2,541` at `L21` tapering linearly to `256` at `L39`). Pruning outside this staircase cuts `L21..L39` token-layers in half with zero numerical delta.

### P2. Certified Cauchy-Schwarz Super-Block Pruning for All-Pairs Indexer Scoring + Verified Owner-3 Dedupe
- **Impact**: `25–40%` faster `32K–209K` prefill, exact `selected` parity.
- **Design**: Maintain a 32-key super-block centroid + L2 radius $(\bar{k}_B, r_B)$; score centroids via $U(q,B) = \sum_h w_h \max(0, \langle q_h, \bar{k}_B\rangle + \|q_h\|_2 r_B)$ at 1/32nd cost and skip super-blocks whose upper bound falls below the running `topk` threshold (preserving bit-exact selection). Compact `mask_mode == 1` (`L24..36`) to Layer 20's surviving `candidate_topk_blocks × 8` keys (`<= 16,384`) instead of allocating full `P_history` score buffers, and enable verified `SPARKFLASH_INDEX_PACK_DEDUPE=1` for the 4 redundant owner-3 layers.

### P3. Cooperative 4-Token Union-Key Tiling + Double-Buffered `cp.async` in `opt_bulk_attn`
- **Impact**: `2.2x–3.0x` faster prefill sparse attention (`opt_bulk_attn`).
- **Design**: Group 4 consecutive prompt tokens (`M = 64` query rows = `4 tokens × 16 heads`) per CTA in `opt_bulk_attn`, loading the deduplicated union $\mathcal{U} = \bigcup_{r=0}^3 (\text{win}_r \cup \text{sel}_r)$ (`2.5x–3.4x` fewer redundant KV reads and FP4 decodes across adjacent tokens), masking non-member slots per token in softmax, and overlapping raw compressed tile `cp.async` transfers with Tensor-Core `S = QK^T` / `O += PV` math.

### P4. Fix Bulk Prefill's `F32aF32o` Fallback on `shared_down` & `Bf16aBf16o` on `wo_a`
- **Impact**: `+8–12%` prefill throughput across all prompt lengths.
- **Observation**: In `crates/sparkflash-forward/src/tp4_forward/rows.rs`, `use_shared_fp8` gates on `n <= R_MAX` (`64`), forcing all bulk chunks (`n > 64`) onto slow head+tail `OptKind::F32aF32o` (`opt_mma_f32a_f32o`) even though `opt_mma_fp8_f32o` is compiled in `opt_mma_sm121.cu`. Similarly `rows_output` runs `opt_mma_bf16a_bf16o` + `quantise_bf16` instead of `opt_mma_fp8_bf16o` after quantized `inv_rope`.
- **Design**: Enable `opt_mma_fp8_f32o` for `shared_down` and MXFP8-quantized `wo_a` -> `opt_mma_fp8_bf16o` for `n > R_MAX`.

### P5. Column-Panel L2-Resident Fusion of `opt_mma_moe_down` + `opt_mma_moe_combine`
- **Impact**: Eliminates `~20.1 GB` of intermediate `slot` DRAM round-trips per 4,096-token chunk (`+12–18%` prefill speed).
- **Design**: `slot[tokens × 6][5120]` BF16 totals `251.7 MB` written and re-read per layer at `N = 4096`. Tile `opt_mma_moe_down` + deterministic ascending-expert-ID `opt_mma_moe_combine` in independent `128`-column L2-persisting panels (`6.29 MB` per panel, fitting inside GB10's 18 MiB L2 persistence window).

### P6. Adaptive `BM=32/64` Dense Tiles & `OMM_ROWS=16` Compact MoE Tiles for `65..512`-Token Prompts
- **Impact**: `1.8x–2.8x` faster short/chat TTFT; drops `bulk_min` from `96` to `32`.
- **Design**: Add smaller `BM=32/64, BN=64` (2-way Split-K when `< 48` CTAs) dense MMA tiles and an `OMM_ROWS=16` compact grouped MoE MMA kernel so `65..512`-token prompts avoid 80–90% SM underutilization (`wkv` 4 CTAs, `wq_a` 10 CTAs) and 64-row MoE tile padding waste.

### P7. Collapse the 12-Launch `bulk_compress` Seam Chain into 4 Fused Kernels
- **Impact**: Eliminates 8 kernel barriers + `ring.index_keys` DRAM bounce across `kv_source` layers `L2, L8, L14, L20`.
- **Design**: Concatenate `[wkv; wgate]` (`cols = 1024`), fuse `pool_rows + narrow + compressor_norm`, tile `wk` at `BN=32` across 48 SMs, and fuse `k_norm + rope + fp4_round_trip + frag=1 pack` (writing `bulk.k_codes[owner]` directly in the same pass as `ring.index_keys`), plus `rope + widen + compressed_append`.

### P8. Whole-Prompt Admission-Time Engram LBA Sorting, Extent Coalescing & Unified-RAM Hot-2M N-Gram Cache
- **Impact**: Eliminates `7–8.4 s` cold 32K TTFT NVMe random-I/O outliers.
- **Design**: At admission, hash and globally deduplicate all 4-grams across `0..target` (`35–60%` Zipf deduplication), sort `(file_id, byte_offset)` monotonically by LBA, coalesce contiguous 4 KB pages into batched `io_uring` extents streaming ahead of chunks, and pin a `~528 MB` top-2M Zipf n-gram cache in host LPDDR5X (`60–75%` cold-prose hit rate).

### P9. Layer-Pipelined `.247` KV-Pool Hydration + Fragment-Packed FP4 Indexer Keys in `StateImage`
- **Impact**: `7.5x` smaller indexer payload in `.247` (`68 B/key` vs `512 B/key`), near-zero resume hydration stall.
- **Design**: Store/transfer `index_keys` in `StateImage` directly as MMA fragment-packed FP4+UE8M0 (`68 B/key`) so resumed sequences skip full-history re-packing; stream the `2.7 MB` sliding windows + Owner 0 (`L2`) first and begin suffix prefill `L0..L1` while Owners 1–3 (`L8, L14, L20`) finish streaming over `.247`.

### P10. "Zero-Pause" Mixed Prefill + Speculative-Decode Piggybacking
- **Impact**: Cuts active-decoder interleave pause from `~1.17 s` (`served-gate.py interleave`) by `4.5x`, `+15–25%` mixed throughput.
- **Design**: Append active decoders' `6..48` `[anchor, d1..dk]` verify rows onto the tail of `busy_chunk` (`2048 + R_decode`), piggybacking all dense GEMMs, routers, and 384 grouped MoE experts inside the single weight pass of the prefill chunk (`<2%` marginal cost) while isolating attention/KV updates by `Seg`.

---

## Implemented & Verified Results (`D1`–`D4` on `.80` Cluster)

All changes were verified locally (`sm_120a`: `scripts/instances.py --check`, `sparkflash-ops` `125 passed; 0 failed; 1 ignored`, `kernel_instances` `14/14`, `pdl_entry` `1/1`, `decode_mma_device` `1/1`, `draft_cs_device` `1/1`, `tree_attn_device` `2/2`) and benchmarked on `.80:18000` (`sm_121a`, TP=4 via RoCE) with bit-exact parity (`SAME AS HERETIC BASELINE` on `smoke.json`):

### What Landed & Tuning Findings
- **D1 (`crates/sparkflash-forward/src/tp4_forward/draft.rs`, `batch.rs`, `rows.rs`, `kernels/opt_rows_sm121.cu`)**: Speculative token-tree verification up to `max_nodes = 7` (`SPARKFLASH_TREE_MAX_NODES`, default `7`) with exact probability upper-bound short-circuit (`p_joint_upper = tree.nodes[s].joint_prob * min(p1, 1 - p1) < min_joint`, `SPARKFLASH_TREE_MIN_JOINT=0.18`, `SPARKFLASH_TREE_ALT1_MIN_JOINT=0.24`), `ratio <= 2` compressed KV/seam scratch isolation (`seam_wkv`/`seam_wgate`), and batched index selection (`opt_select_scores_seg` + `opt_rows_tree_idx_extra` + `opt_select_rows_tab` + multi-row `opt_rows_tree_remap_selected`), eliminating per-row `ref_select` / `copy_dtod` loops.
- **D2 (`kernels/opt_draft_sm121.cu`, `crates/sparkflash-forward/src/tp4_forward/draft.rs`)**: Single-pass Cauchy-Schwarz bound + 1-pass Jacobi Markov MMA drafting (`opt_draft_markov_cs_bound` + `opt_draft_markov_cs_mma`).
- **D3 (`kernels/opt_rows_sm121.cu`, `crates/sparkflash-forward/src/tp4_forward/rows.rs`, `spec.rs`)**: Mid-network Layer-32 funnel pruning (`opt_rows_funnel_scores`, `opt_rows_funnel_compact`) implemented and parity-verified; kept opt-in (`SPARKFLASH_FUNNEL=1`, `SPARKFLASH_FUNNEL_MIN_ROWS=7`, `SPARKFLASH_FUNNEL_BRANCH_MARGIN=6.0`) because selectively bounded `<= 7`-node trees already run faster without the Layer-32 collective synchronization (`87.89 -> 93.91 tok/s` on `bench_serving c=1`).
- **D4 (`kernels/opt_gemv_sm121.cu`, `crates/sparkflash-forward/src/tp4_forward/rows.rs`)**: Measured `[wq_a; wkv]` `dual` at `n32` (`56` CTAs) and `shared_gate_up` at `n32` (`36` CTAs) with `wo_a` Split-PDL off (`OPT_PDL_ENTRY()` + `SPLIT_PDL = false`), reverting earlier `n8` / `concat_n16` / `wo_a Split-PDL` slowdowns (`-2.05 ms/step` recovered).

### Observed `.80:18000` Comparison (Heretic Baseline vs `D1`+`D2`+`D4`)

| Workload / Benchmark | Pre-D1–D4 Baseline | `D1`+`D2`+`D4` Verified | Delta |
| --- | --- | --- | --- |
| `smoke.json` parity | Baseline | `SAME AS HERETIC BASELINE` | Bit-exact |
| `bench_ds` `c=1 prose` (`tok/s`) | `77.80` (pre-ablation) / `75.80` (`D2+D4`) | **`79.76 tok/s`** (`accept=2.753`, `step=34.51 ms`) | **`+1.96` vs pre / `+3.96` vs `D2+D4`** |
| `bench_ds` `c=1 code` (`tok/s`) | `79.49` (`D2+D4`) | **`87.70 tok/s`** (`accept=3.173`, `step=36.18 ms`) | **`+8.21 tok/s` (`+10.3%`)** |
| `bench_ds` `c=8 code` (`per / agg`) | `31.03 / 209.07` | **`31.48 / 209.30 tok/s`** (`accept=2.609`) | **`+0.45 / +0.23 tok/s`** |
| `bench_serving` `c=1` (`agg / per`) | `88.53 / 89.13` | **`93.28 / 93.91 tok/s`** (`tokens/step=3.51`) | **`+4.75 / +4.78 tok/s`** |
| `bench_serving` `c=2` (`agg / per`) | `165.91 / 83.80` | **`168.71 / 85.18 tok/s`** | **`+2.80 / +1.38 tok/s`** |
| `bench_serving` `c=4` (`agg / per`) | `202.45 / 53.71` | **`205.12 / 54.31 tok/s`** | **`+2.67 / +0.60 tok/s`** |
| `bench_serving` `c=8` (`agg / per`) | `283.13 / 38.49` | **`284.32 / 38.64 tok/s`** | **`+1.19 / +0.15 tok/s`** |

---

## Measured & Reverted: `D5` Seam-Tail Widening (`2026-12-09`, `.80` cluster)

`D5.3` (split `opt_rows_mhc_tail` over 8 blocks per row) and `D5.2` (add
`opt_rows_mhc_post_partials_ranks_rb4`) were implemented, proven bit-exact, measured, and **reverted**:
they cost `-0.47%` at `c=1` on both prose and code. `D5.1` (`fn_w` BF16 compaction) was not attempted;
see the ceiling note below.

### Parity (bit-exact, so the revert is about speed only)

Four greedy completions, `temperature 0`, `max_tokens 256` (`smoke` 400): `smoke`, `prose`, `code` and a
multi-step `chat` prompt all came back `SAME` character for character between the baseline (`d14`) and the
`D5` build (`d5`) on `:18000`, same checkpoint (`heretic-12d58ad0`), TP=4 over RoCE.

### Measurement (order-balanced `A,B,A,B`, one window, server restarted per arm)

Each arm is the median of 3 completions of 256 tokens; the two `A` arms and the two `B` arms are
independent runs of the same binary, so their agreement bounds the harness's reproducibility.

| Arm | prose `tok/s` | code `tok/s` |
| --- | ---: | ---: |
| `A` (`d14`) | `72.20` | `91.90` |
| `B` (`d5`) | `71.91` | `91.41` |
| `A2` (`d14`) | `72.24` | `91.84` |
| `B2` (`d5`) | `71.86` | `91.45` |
| **mean `A` vs `B`** | `72.22` vs `71.88` | `91.87` vs `91.43` |
| **delta** | **`-0.47%`** | **`-0.47%`** |

Within-arm agreement is `0.06%` (`A` vs `A2`) and `0.07%` (`B` vs `B2`), so the gap is ~7x the
reproducibility: this is a real regression, not drift.

The **absolute** numbers are prompt-dependent and must not be compared across harnesses: this table's
prompt carries an `[abab-prose-<i>]` tag and reads `72.2 tok/s`, while the same `d14` binary on the
`[mid1-prose]` tag of `bench_d14.sh` reads `79.76 tok/s` (`accept 2.75` vs `2.42`). A six-character
tag moves a single 256-token greedy completion by ~`10%`, so only a same-suite `A,V,A,V` run is a
measurement; the `A`/`B` comparison above is sound because both arms share the prompt. An earlier single-shot `A` then `B` window had shown
the same sign, but a one-shot ordering cannot separate a code effect from monotone drift, so it was rerun
order-balanced rather than believed.

### Why it failed (a logic error, not a tuning miss)

`opt_rows_mhc_tail` is a **per-row global reduction followed by a broadcast**:

1. sum `80 blocks x 26` partial words into 26 totals, in a fixed order;
2. one warp turns `tot[0..24]` into the mix table (the Sinkhorn chain);
3. scale and quantise `20,480` columns against `inverse = 1/sqrt(tot[25]/HIDDEN + eps)`.

Every column consumes a value from stage 1, so **a column slice cannot compute its own part of the
reduction**. The implementation computed all 26 totals in each of the 8 slices: `2,080 -> 16,640` partial
loads per row (`8x` the traffic), and every slice then blocks on the same `__syncthreads()`. Only stage 3 is
splittable, and stage 3 was already 31 warps wide in the 1024-thread launch.

The split also *lowered* the memory-level parallelism it was meant to raise, because
`PER_WARP = ceil(PER_SLICE / NORM_WARPS)` divides the **sliced** block count:

| | warps/block | column-blocks/warp | loads in flight per row |
| --- | ---: | ---: | ---: |
| old (`1 x 1024`) | 31 | 6 | `31 x 6 = 186` |
| new (`8 x 256`) | 7 | 3 | `8 x 7 x 3 = 168` |

So the change traded `8x` more reduction traffic and the same barriers for `10%` *fewer* loads in flight.

### The profile that corroborates it

From the `c=1` Nsight capture of the `d5` build (`/tmp/nsys_d5nsys_r0`), `opt_rows_mhc_tail` is
`13,454` calls, `475.69 ms`, `35.4 us` average, **`7.0 us` minimum**. The baseline build's capture
(`/tmp/nsys_d14_r0`) is `1,628` calls, `56.2 ms`, `34.5 us` average, **`7.0 us` minimum**:

- The **minimum is identical**, so the kernel's arithmetic floor never moved: stage 3 was not the limiter.
- `8x` the CTAs (`4 -> 32` blocks at `n ~ 4`) bought `+2.6%` per call instead of a speedup.
- ~~The kernel moves ~`0.2 MB` per row in `35 us` (`~6 GB/s`, `~2%` of the node's `273 GB/s`), and runs
  `5x` slower than its own best case: it is stall-bound.~~ **Retracted (see [Critical Review](#critical-review-challenged-results--revised-plan-to-100-toks-prose)):
  every opt kernel launches with `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`, so its CTAs are
  dispatched early and park at `griddepcontrol.wait` inside the previous kernel. The `35.4 us` CUPTI average
  therefore bills the park, not the work; the `7.0 us` minimum is the real cost. Summed kernel durations run
  up to `2.0x` the wall time of the same window in this capture, which is the same overlap seen as `1.67x`
  in `nsys_tree_r0`. Nothing here is a bandwidth measurement, and the D5 verdict rests on the end-to-end
  `A,B,A,B` numbers above, not on this bullet.**
- At `c=8`, where the grid was already `>= 48` blocks, the same change measured `-1.2%`: pure overhead.

This is the `D4` reasoning applied to the wrong kind of kernel. `D4` worked because a GEMV is a
**throughput** kernel, where an idle SM is lost bandwidth. Here the cost was a short dependent chain, so the
CTA count was never the lever: it is pinned by the **row** count, not by the hidden width.

### Two secondary findings

- **`D5`'s headline number never belonged to this work.** `opt_rows_mhc_tail` is `3.7%` of `c=1` GPU time
  (`475.69 ms` of `~12.7 s`), so a perfect `2x` on it is under `2%` of step time. The `-1.4 ms/step` the
  roadmap attached to `D5` belonged to **`D5.1`** (`fn_w` BF16 compaction, halving `157 MB/step`), which was
  deferred independently: `prefetch_attention` already stages the layer's `hc_*_fn` into L2 before the seam,
  so the compaction's saving is L2 footprint rather than the DRAM traffic the estimate assumed.
- **`rb4` never executed.** At `c=1` a step is ~4 rows (accept `2.5` -> anchor + 3), and the selector sends
  `2..=7` rows to `rb2`; `rb4` only fires at `8..=15`. The profile shows `opt_rows_mhc_post_partials_ranks_rb2`
  (`10,783` calls) and no `_rb4` symbol at all, so that half of the change contributed nothing in either
  direction and must not be credited or blamed.

### What a retry would have to look like

Not a thread-count change. Either

1. split the dependency as it actually falls: a one-warp-per-row kernel producing the 26 totals and the mix
   table, then a genuinely wide kernel that only scales against a precomputed `tot[25]` (removes the
   replicated reduction, costs one launch), or
2. fuse stage 3 into the consumer that already reads those bytes (the q/kv prologue quantise), which deletes
   a launch and an `80 KB` round-trip instead of widening one.

Both are bounded by the same `3.7%`, which is why the better next step is `D7` (the `5.0%` direct-RDMA stage
stall) rather than another pass at the seam.

---

## Checked & Deferred: `D7` Direct-RDMA Stage Split (`2026-12-09`)

`D7` assumes `opt_exchange_stage_bf16` (`5.0%` of `c=1` GPU time) is exposed dead time that the compute
stream could spend on other work. Measurement says most of it is already covered, and the rest is a wire
round-trip that cannot be shortened, only filled:

| Kernel | Calls | Total | Avg |
| --- | ---: | ---: | ---: |
| `opt_exchange_stage_bf16` | `14,906` | `639.15 ms` | `42.9 us` |
| `opt_rows_prefetch_l2` (runs concurrently, side stream) | `12,379` | `49.96 ms` | `4.0 us` |
| `opt_exchange_collect` | `1,453` | `169.15 ms` | `116.4 us` |

- The prefetch kernel **already polls the same control words** (`rdma_done()` in
  `kernels/opt_rows_sm121.cu`) and returns as soon as the round lands, so the next layer's weights are
  already being pulled through L2 *during* the wait. `D7`'s design - "move the poll into the consumer so the
  wire latency overlaps compute" - is therefore half-landed already.
- What the wait actually is: `42.9 us` per round minus the ~6 us copy-and-doorbell, i.e. the NIC round-trip.
  Moving the poll into `or_seam_partials_rb` buys only the consumer's pre-work that can run before it reads
  the slab - the `fn_w` load, ~1.97 MB - which is ~10-20 us of the ~37 us, and only for the deferred
  rank-sum path. The realistic headroom is **~0.4-0.8 ms/step (`1.2-2.4%`)**, not the `-1.0` to
  `-1.5 ms/step` the roadmap states.
- It also needs an ABI change to `opt_rows_mhc_post_partials_ranks_rb{1,2}` plus a `__threadfence_system()`
  acquire in the consumer (kernel completion is what orders the slab today), a kernel-baseline regen, and a
  desync risk in exactly the place `docs/rdma-exchange.md` records as having changed every token of a
  1536-token run when the fence was wrong.

Verdict: **not worth a window at its measured headroom.** If it is revisited, the cheap version is to give
the side stream *more* to do during the round (the prefetch span list) rather than to move the wait.

`opt_exchange_collect`'s `116.4 us` for a `world x bytes` copy is the odd entry in this group - it performs
no wait and moves a few tens of KB - and is worth a look before any of the above: `1.3%` of `c=1` GPU time
for pure copies is unexplained.

---

## Critical Review, Challenged Results & Revised Plan to 100+ tok/s Prose

Auditing the `D1`–`D4`, `D5`, and `D7` measurements against the kernel sources (`kernels/opt_rows_sm121.cu`, `kernels/opt_exchange_sm121.cuh`, `crates/sparkflash-forward/src/tp4_forward/rows.rs`, `draft.rs`) exposes six flaws in our earlier interpretations and forces a structural revision to reach **100+ tok/s on general prose**.

### 1. Six Challenges to the Existing Measurements & Designs

1. **PDL CUPTI Overlap Inflation (`1.67x`) Explains Both `opt_rows_mhc_tail` (`35.4 µs` avg vs `7.0 µs` min) and `opt_exchange_collect` (`116.4 µs`)**:
   - In `nsys_tree_r0`, summed CUPTI kernel durations (`74.54 ms/step`) are **`1.67x` larger** than wall-clock step time (`44.70 ms/step`) because kernels starting with `OPT_PDL_ENTRY()` (`griddepcontrol.wait`) launch their CTAs onto idle SMs *while the upstream primary kernel is still running*.
   - **Challenge to `D5`'s "stall-bound at `6 GB/s`" diagnosis**: `opt_rows_mhc_tail` launches `n` (`~4`) CTAs immediately behind `opt_rows_mhc_post_partials_ranks_rb2` (`160` CTAs = `3 × 48 + 16` tail wave on 48 SMs, leaving `32` SMs idle). Those `4` CTAs schedule onto 4 free SMs `~27.5 µs` early, park at `OPT_PDL_ENTRY()` (`opt_rows_sm121.cu:754`), and execute `or_seam_tail` in **`~7.0 µs`** once `partials_rb2` finishes. True critical-path wall cost is **`80 × ~7.5 µs ≈ 0.60 ms/step` (`~1.8%`)**, not `3.7%`. Widening to `8 × n = 32..56` CTAs regressed because it **overflowed the `32` idle tail-wave SMs** while multiplying L2 partial reads `8x`. Consequently, **both `D5.3` retry options above are dropped** (`< 0.4 ms/step` ceiling).
   - **Resolution of `D7`'s "unexplained `116.4 µs` `opt_exchange_collect`"** (`opt_exchange_sm121.cuh:144-161`): `opt_exchange_stage_bf16` is a **1-CTA** kernel (`47` SMs free). `opt_exchange_collect` (`OPT_PDL_ENTRY()`, 1 CTA) dispatches concurrently onto an idle SM and waits in `griddepcontrol.wait` through `stage`'s entire cross-rank arrival skew (`80–120+ µs` on host/drafter/Engram-initiated slot gathers). CUPTI bills that wait to *both* kernels simultaneously; the copy itself takes **`< 3 µs`**. (One real minor cleanup: drafter `exchange_slots` payloads of `12 B`, `20 B`, `36 B`, `60 B` in `draft.rs` fall back to `unit = 1` byte-wise `__ldcg` and should be padded to 16 bytes so `unit = 16`).

2. **Challenge to Dismissing `D5.1` (`fn_w` BF16 Compaction)**:
   - `D5` dismissed `D5.1` assuming `prefetch_attention` already stages `3.93 MB/layer` (`157.3 MB/step`) into L2 for free.
   - In `opt_rows_prefetch_l2` (`opt_rows_sm121.cu:3648-3682`, `rows.rs:4839`), prefetch runs as **a single warp (`(1,1,1), (32,1,1)`)** checking `if (rdma_done()) return;` every `256 KB`. Its measured average duration in the `D7` table is **`4.0 µs`**, whereas `prefetch_attention` (`rows.rs:4898-4907`) requests **`21.63 MB`** (`1.97 MB attn_fn + 6.55 MB wq_a + 2.62 MB wkv + 10.49 MB wq_b`).
     *(Precision on the arithmetic: `cp.async.bulk.prefetch.L2` is asynchronous, so a `4.0 µs` kernel duration does not bound the bytes in flight and "at `273 GB/s`, `4.0 µs` transfers at most `1.09 MB`" does not hold. The conclusion survives on the stronger ground that the loop returns on the first `rdma_done()`, so it stops issuing long before `21.63 MB` is asked for - and what it does not issue is not staged.)* Moreover, on a `98.15%`-utilized unified LPDDR5X bus, moving `78.6 MB/step` of zero-padded FP32 halfwords still consumes physical memory bandwidth and L2 capacity.
   - **Revision**: Restore **`D5.1` standalone** (store verified BF16-exact `hc_attn_fn` / `hc_ffn_fn` as BF16, widen via `<< 16` in `opt_rows_sm121.cu:491,543`), with a realistic target of **`-0.35 to -0.55 ms/step` at `c=1`** (`-0.8+ ms/step` at `c=8`).

3. **Challenge to `D7`'s Side-Stream Recommendation**:
   - Deferring the consumer-side `__threadfence_system()` split is right, but giving `opt_rows_prefetch_l2` *more* spans would backfire: `21.63 MB` already approaches the entire `24 MiB` L2 cache! If `wq_b` (`10.49 MB`) finished prefetching, it would evict `attn_fn` + `wq_a` + `wkv` before Layer entry reads them.
   - **Revision (`D7-lite`)**: Widen `opt_rows_prefetch_l2` from `1` warp to `4` warps (`128` threads) so it saturates DRAM during the actual `10–25 µs` wire wait, and **drop `wq_b` from `prefetch_attention`** so prefetched bytes stay bounded to `attn_fn + wq_a + wkv` (`10.16 MB` with BF16 `fn_w`).

4. **Challenge to Our Own `D1`–`D4` Single-Prompt Prose Numbers (`79.76` vs `72.22 tok/s`)**:
   - The exact same `d14` binary measured **`79.76 tok/s` prose / `87.70 tok/s` code** in `bench_d14.sh` (`[mid1-prose]` prefix, warm PLE) vs **`72.22 tok/s` prose / `91.87 tok/s` code** in `D5`'s order-balanced `A,B,A,B` harness (unprefixed `PROSE`, `0.06%` within-arm repeatability).
   - A 6-character prompt tag shifted deterministic greedy acceptance on a single 256-token prose completion by **`10.4%`** (`accept ≈ 2.42 -> 2.753`).
   - **Revision**: Every future decode claim must use an **order-balanced `A,B,A,B` multi-prompt suite (`>= 8` diverse prose prompts, explicit PLE warm-up before measurement)** so single-prompt trajectory variance is never mistaken for kernel or algorithmic progress.

5. **Challenge to `D8`'s `18 MiB` L2 Persistence Window**:
   - Hot decode working state (`b.stream` `~0.57 MB` + 40-layer 128-row SWA KV windows `~2.95 MB` + activation codes `< 0.1 MB`) is **`~3.6 MB`**, not `18 MiB`. Reserving `18 MiB` of GB10's `24 MiB` L2 would starve `opt_moe_gate_up_dedup` sibling-row expert reuse and `prefetch_l2`. Cap `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` at **`4–6 MiB`**.

6. **Challenge to the `100+ tok/s` Prose Budget — Latency Levers Alone Peak Around `~85–90 tok/s`**:
   - At `72.2–79.8 tok/s` (`step ≈ 33.5–34.5 ms`, $\mathbb{E}[\text{emit}] \approx 2.45–2.75$), summing every realistic short-context latency lever left:
     - `D6` (DSpark stage fusion + `[wq_a; wkv]` dual + `Fp8aBf16o` `main_proj` + lossy-licenced MXFP4 head): **`-1.2 to -1.6 ms/step`**
     - `D5.1` (BF16 `fn_w`): **`-0.35 to -0.55 ms/step`**
     - `D8` (`4–6 MiB` L2 persistence): **`-0.3 to -0.6 ms/step`**
     - `D7-lite` (4-warp bounded prefetch): **`-0.2 to -0.4 ms/step`**
     - `D10` (short-context prose impact): **`< 0.3 ms/step`** (attention is `3.26%` at short context; `D10` targets `64K–1M` `.247` sessions)
   - Total latency reduction is **`~2.1–3.4 ms/step`** (`step -> ~30.5–31.8 ms`), yielding **`~83–89 tok/s`** at current prose acceptance — while `D9` (Suffix Automaton) gives near-zero lift on cold open-ended prose where prompt n-grams do not repeat. Breaking **`100+ tok/s` on general prose** requires `>= 3.05–3.15` emitted tokens/step at `~30 ms/step`, which demands two algorithmic additions (`D11` and `D12` below).

---

### 2. New Algorithmic Levers Required for `100+ tok/s` Prose (`D11`–`D12`)

#### D11. Fused Top-2 Markov-Seeded Jacobi + Dynamic-Programming `OPT-Tree` (`depth 1..4`)
- **Problem observed in `nsys_tree_r0`**: `opt_draft_markov_cs_mma` still executed **`4.4` calls/step (`1.45 ms/step` with `cs_bound`)** because (a) Wave 0 seeds Jacobi guesses $\hat{t}_2..\hat{t}_4$ from raw base logits *without* the Markov transition term, causing frequent Wave 1 prefix mismatches, and (b) `draft_tree_expand` launches separate `cs_bound + top2_cs + alt1` passes while only exploring depth-1 forks plus a single depth-2 twig.
- **Design**:
  1. Cache a tiny static top-16 Markov transition table (or top-1 bigram shift) per vocab token so Wave 0's Jacobi guesses incorporate the dominant Markov transition before Wave 1 runs.
  2. Emit **top-2 `(id, prob)` directly from Wave 1's `cs_mma` pass** (eliminating `draft_tree_expand`'s duplicate `cs_bound + top2_cs + exchange_slots` round).
  3. Build the candidate verification tree via **Eagle-2-style dynamic programming (`OPT-Tree`)** maximizing expected accepted tokens $\sum_{u \in T} P_{\text{joint}}(u)$ across depths `1..4` under the step's node budget.

#### D12. MoE Expert-Fanout-Priced Tree Sizing
> **Status (2026-12-10): `D11`/`D12` measured on the `.80` window and landed in a reduced
> form.** The tree-validation design below was built and proven correct (the fused top-2 Jacobi
> matches the exhaustive reference bit-for-bit on device,
> `d11_fused_top2_and_warmstart_jacobi_match_reference`), but it does not pay on GB10 and is
> **not on by default**. `DepthPolicy::verify_depth` was later removed during the 2026-12-10
> audit: `DepthPolicy::depth` already compounds calibrated joint probabilities via `self.chain`,
> and the committed `verify_depth` was a literal no-op (`ceiling.max(deepest)` with `deepest <= ceiling`).
> See [Measured & Reverted: `D11`/`D12` tree verification](#measured--reverted-d11d12-tree-verification-2026-12-09--2026-12-10-80-cluster).

- **Problem observed in `nsys_tree_r0`**: Expanding `c=1` verification from `~3.1` linear rows (`D2+D4`, `30.86 ms/step`) to `~4.3–5.2` tree rows (`34.51–37.29 ms/step`) added **`+3.6 to +6.4 ms/step`**, driven almost entirely by disjoint routed MoE experts (`opt_moe_gate_up_dedup` + `opt_moe_down_dedup` = `17.84 ms/step` summed).
- **Design**: Replace the fixed `max_nodes = 7` / static `min_joint = 0.18` threshold with **online marginal throughput pricing**: add candidate tree node $u$ (sorted by $P_{\text{joint}}(u)$) iff
  $$\frac{P_{\text{joint}}(u)}{\mathbb{E}[\text{emit}]} > \frac{\Delta \text{ms}_{\text{MoE}}(|T|)}{\mathbb{E}[\text{step\_ms}]}$$
  calibrated online from the sequence's observed `(rows, step_ms)` curve (`~0.85–1.1 ms` marginal MoE cost per added tree node), automatically expanding to `7–9` nodes on structured forks while staying at `3–4` nodes on high-entropy or ultra-confident prose steps.

---

### 3. Revised Execution Plan & Priority Order

| Priority | Item | Scope & Gate | Expected `c=1` Prose Impact |
| --- | --- | --- | --- |
| **Step 0** | **Fix 5 Stale Host CI Gates + Multi-Prompt Harness** | Fix the 5 pre-existing test failures left by `D1`–`D4` (head-screen format mask, DeepSeek symbol manifest, kernel-lookup table, CLI line-count gate, router plan) until `python3 ci/host-gates.py` is 100% green; build an 8-prompt order-balanced `A,B,A,B` prose benchmark. | **Mandatory baseline gate** (eliminates `10%` single-prompt noise) |
| **Step 1** | **`D6` DSpark Fusion + MXFP4 Head** | In `draft.rs`, fuse `[wq_a; wkv]` dual, `rmsnorm_quant`, `kv_rope`, `wo_a_fp8q`, `shared_swiglu_fp8`, `post_partials_ranks`; fuse MXFP8 quant into `opt_draft_taps` (`Fp8aBf16o` `main_proj`); quantize private `draft.head_fp8` (`165.5 MB/rank`) to lossy-licenced MXFP4 (`~88 MB/rank`). | **`-1.2 to -1.6 ms/step`** (`+3.5–5.0 tok/s`) |
| **Step 2** | **`D11` + `D12` Fused Top-2 `OPT-Tree` + MoE Cost Pricing** | Fold top-2 extraction into Jacobi Wave 1, warm-start Wave 0 guesses with top Markov transitions, build depth `1..4` DP `OPT-Tree` priced against online marginal MoE row cost. | **`-0.5 ms/step` + `+0.30–0.50` accepted tok/step** (`+10–16 tok/s`, crosses **100+ tok/s**) |
| **Step 3** | **`D5.1` + `D8` (`4–6 MiB`) + `D7-lite`** | Lossless BF16 `fn_w` compaction (`78.6 MB/step` saved); `4–6 MiB` persisting L2 window for `b.stream` + SWA KV rings; 4-warp `opt_rows_prefetch_l2` without `wq_b` + 16B-padded drafter slot exchanges. | **`-0.8 to -1.4 ms/step`** (`+3–5 tok/s`) |
| **Step 4** | **`D9` & `D10` (Workload-Targeted) + Prefill `P1, P4, P6, P3, P2`** | `D9` CPU suffix automaton for multi-turn/code/RAG; `D10` FP4 decode indexer + Tensor-Core MLA for `64K–1M` `.247` pool sessions; then staircase decoder horizon pruning (`P1`) and bulk FP8/tile fixes (`P4`, `P6`, `P3`, `P2`). | Multi-turn `+10–20%`, `64K+` decode `2.5x–6x`, prefill `1.5x–2.8x` |

---

## Measured & Reverted: `D11`/`D12` Tree Verification (2026-12-09 → 2026-12-10, `.80` Cluster)

All runs below are the order-balanced 8-prompt suite (`prose`, `code`, `math`, `dialog`, `list`,
`sql`, `translate`, `summary`; 256 tokens, greedy, PLE warm-up first), launched through
`/tmp/d5/d5_launch.sh` on `.80:18000` with production stopped for the window and restored after
every run. `D6-BASE` is `2c54d015` (`SPARKFLASH_DRAFT_FUSE=1 SPARKFLASH_DRAFT_HEAD_FP4=0`).

### What was built

- `kernels/opt_draft_sm121.cu`: `opt_draft_base_logits_topk` (top-8 base logits per chunk),
  `opt_draft_pick_jacobi_s0_top2` (Wave 0's Jacobi seeds scored on the full Markov head, top-2
  carried forward) and `opt_draft_pick_jacobi_wave_top2` (top-2 `(id, prob)` emitted from Wave 1's
  own `top2_cs` exchange, which the old path then recomputed in `draft_tree_expand`).
- `crates/sparkflash-forward/src/tp4_forward/draft.rs`: warm-started Wave 0, fused top-2 capture
  (`DSparkState::last_spine_top2`), `select_opt_tree` (DP over a candidate DAG, priced per row),
  batched off-spine expansion (`expand_frontier`, one `cs_bound + top2_cs + p_t2 + exchange` round
  per frontier) and the `D12` marginal-row price.
- `crates/sparkflash-kernels/tests/draft_cs_device.rs`: `d11_fused_top2_and_warmstart_jacobi_match_reference`
  and `d2_cauchy_schwarz_markov_and_jacobi_match_exhaustive_reference` **pass**: the fused top-2 is
  bit-identical to exhaustive top-2, and the warm start reaches `5/5` on both the greedy and the
  sampled path. (The one flake was a test-vector bug - `alt[2] = 4120` sat in the same 2048-token
  chunk as `win[2] = 4110`, so the chunked base-logit shortlist could not hold both. `alt` now
  falls in distinct chunks.)

### What it measured

| run | arm | tok/s | accept | vrows | step | parity |
|---|---|---|---|---|---|---|
| `031846Z` | `D6-BASE` | 79.31 | 2.7434 | 4.25 | 34.93 ms | - |
| `031846Z` | `D11+D12` (initial) | 72.54 | 2.6326 | 4.70 | 36.65 ms | 8/8 |
| `034002Z` | `D6-BASE` | 79.19 / 79.69 | 2.7434 | 4.25 | 34.92 / 34.78 ms | - |
| `034002Z` | `D11+D12` (spine + tree policy) | 74.99 | 2.8088 | 5.16 | 38.18 ms | 8/8 |
| `035205Z` | `D11+D12` (calibrated) | 78.45 | 2.7000 | 4.07 | 34.73 ms | 8/8 |
| `040203Z` | `D11+D12` (`f1_cap=1`) | 79.34 | 2.7581 | 4.28 | 35.11 ms | 8/8 |
| `041238Z` | `D11+D12` (`f1_cap=1`, `can_branch` exit) | 79.70 / 79.56 | 2.7581 | 4.28 / 4.30 | 34.94 / 34.97 ms | 8/8 |

The first run's `+0.35` accepted tokens/step (`math` 4.83, `sql` 5.00) came with `+18.4 ms/step`.
The diagnosis was arithmetic, not speculative: `D6-BASE` pays `~3.2-3.5 ms` per extra verify row
(`dialog` `3.48` rows at `32.4 ms` against `sql` `5.53` rows at `39.2 ms`), while the tree's rows
were priced at `~0.8-1.5 ms` - so the DP packed `~15` nodes into every step and bought `~0.35`
accepted tokens for `~13-15 ms`. Re-pricing the rows at their measured cost and capping the off-spine
expansion at one batched round brings the arm back to break-even: `79.6-79.7 tok/s` against
`79.4-79.9`, with the same `4.25 -> 4.28` rows.

### Why it does not pay, and what shipped instead

A verify row on GB10 costs `~3.2-3.5 ms` of routed MoE and seams, and an off-spine branch at the
`0.18-0.24` joint probability the `D12` floor admits converts only `~0.18` of a token that the
spine was not already going to earn. Break-even therefore sits at a joint probability of roughly
`0.35` on the very best batches, which is where the drafter already agrees with itself. The tree
buys its tokens at exactly the price it pays for them, and every arm above lands inside the
`±0.4%` run-to-run noise of the baseline. The remaining tree code (`opt_tree`, `CandNode`,
`d12_marginal_moe_ms`) and its kernel instances stay in the tree, `#[allow(dead_code)]` and off by
default, as the substrate a wider-`m16` verification (see `D1`) would need; `SPARKFLASH_DRAFT_FUSED_TOP2=0`
disables the fused top-2 capture.

On re-audit (2026-12-10), `DepthPolicy::verify_depth` was removed: `DepthPolicy::depth` already
compounds calibrated joint probabilities via `self.chain` and stops when marginal gain falls below
`rate * row_ms`; the `b1-r2` cut (`vrows 4.25 -> 3.25`, `-0.36%`) came only from clamping the floor
to a hardcoded `0.55`, and the committed `verify_depth` had flipped `.min(deepest)` to
`.max(deepest)` (making it a literal no-op). `DepthPolicy::depth` is used directly.

### Audit & Reverts (2026-12-10)

A forensic audit of commits landed after `2c54d015` identified and removed four flawed changes:

1. **Rank-sum rule (`0ff5682f`, `a2d0ee0d`, `a9eaaab0`) — reverted**:
   - `spec_layers_gathered_funnel` called `rows_post_rank_sum` unconditionally after Layer 39,
     which ran a second `rows_post` reading stale `b.moe_reduced` into `b.stream` on every decode
     step even when `SPARKFLASH_SLICE` was unset. That silently corrupted target outputs (collapsing
     the 8-prompt suite from `79.87 tok/s, accept=2.743` to `57.32 tok/s, accept=1.442`) and
     invalidated all measurements taken after `10:51 UTC` (`SLICE`, `LANES`, `DECODE_CONCAT`,
     `FP4` rerun, `PREFILL_BULK_MIN`, `notree`, `sweep_phase`).
   - `SPARKFLASH_SLICE=sum` itself never executed (`rank_sum_rule` required `rows.bulk.is_none()`
     and `prefill_sp.is_none()`, both false in `tp4-serve`) and is mathematically invalid for TP=4
     (distinct per-rank FFN partial sums cannot be replaced by broadcasting two ranks).
2. **Batched drafter gather (`35df403f`) — reverted**:
   - Dead at `c=1` (DeepSeek single-stream decode uses `draft_head` / `markov_cs` Jacobi, never
     `draft_blocks`). On `c > 1`, it launched all `k` sequential Markov steps before exchanging or
     picking `draft.ids`, overflowed `cs.step_slots` by `4x`, mismatched kernel vs exchange buffer
     layouts, and passed round `0` to `collect_slots` for every step.
3. **Leader `End` frame hack (`c5f5b47e`) — reverted**:
   - Called `end_epoch()` before `device_chain::run` rather than on shutdown and wrote raw ASCII
     `b"end"` instead of a framed `ControlMessage::End`.
4. **`DepthPolicy::verify_depth` (`e68dba61`) — removed**:
   - Redundant with `DepthPolicy::depth` and committed as a no-op (`ceiling.max(deepest)`).
5. **`device_phase` telemetry — fixed**:
   - Exposed `draft_ms` alongside `phase_ms` on `DeviceOutcome` and corrected the labels to
     `draft_ms_per_step`, `gather_ms_per_step`, `plan_ms_per_step`, `verify_head_ms_per_step`,
     `engram_wait_ms_per_step`.

---

## Post-Audit Baseline Roofline & Next 10 Decode Levers (`92038db0`)

### Hardware Roofline & Step Budget (`92038db0`, Clean `.80` Cluster)

On the clean, verified `92038db0` baseline (**`79.95 tok/s`** suite median, **`77.02 tok/s`**
prose, **`75.01 tok/s`** at `ctx~2048`, **`94.50 tok/s`** at `ctx~8192`), the **`34.72 ms/step`**
budget (`vrows = 4.25`, `accept = 2.743`) breaks down as:

| Component | Est. DRAM / Rounds per Rank | Measured Time | Share |
|---|---:|---:|---:|
| **Target Routed MoE** (`~19.5` unique experts/layer × `4.70 MB` × `40` layers) | `~3.67 GB` | **`~12.5–13.5 ms`** | **38%** |
| **Target Dense GEMVs + Shared MLP** (`40` layers) | `~2.00 GB` | **`~9.5–10.0 ms`** | **28%** |
| **Drafter** (3 MTP layers + `165.5 MB` FP8 head + CS Markov Jacobi + 10 exchanges) | `~0.40 GB` | **`3.12 ms`** | **9%** |
| **RDMA Collectives** (`~80` layer AR + `~10` draft/head exchanges × `~35 µs`) | `~90` rounds | **`~2.8–3.4 ms`** | **9%** |
| **Target Attention + Router + Norms + Engram** | `~0.35 GB` | **`~3.0–3.5 ms`** | **9%** |
| **Target mHC Seams / Posts** (`hc_attn_fn` + `hc_ffn_fn` FP32 = `157 MB`) | `~0.16 GB` | **`~1.6–2.0 ms`** | **5%** |
| **Target LM Head** (`opt_head_screen_mma` + `exact`) | `~0.17 GB` | **`~0.8–1.0 ms`** | **2.5%** |
| **Total** | **`~6.75 GB`** | **`34.72 ms`** | **100%** |

At **273 GB/s** LPDDR5X per GB10 rank, `6.75 GB / 273 GB/s = 24.7 ms` is the pure DRAM-read floor
before `~3.1 ms` of RDMA round-trip latency and attention/sync work (`~29 ms` physical floor for
`4.25` full 40-layer verify rows):

- Every extra unique verify row reads `~4–5` new experts/layer × `4.70 MB` × `40` layers ≈ **`850 MB`**
  → **`~3.1 ms/row`** of hard DRAM physics.
- Micro-tuning kernels alone while keeping `4.25` full 40-layer rows and `accept = 2.74` tops out
  around **`~90–93 tok/s`**.
- Breaking **`100+ tok/s`** on single-stream prose requires all three together: (1) cutting non-MoE
  overhead (`-4.5 to -6.0 ms/step`), (2) stopping 40-layer MoE execution on doomed tail rows
  (`-2.0 to -3.2 ms/step`), and (3) raising accepted tokens/step without paying `3.1 ms/row`
  (`accept 2.74 → 3.1–3.5+`).

### Next 10 Decode Levers (`D13`–`D22`, Ranked by ROI × Feasibility)

1. **`D13` — Mid-Network Causal Prefix Pruning (Early-Exit Funnel at Layers 16–20)**
   - *Target*: **`-2.0 to -3.2 ms/step` (`+7–11%`)**, 100% bit-exact.
   - *Rationale*: With `vrows = 4.25` and `accept = 2.74`, `~1.5` rows/step are doomed rejected tails
     burning `~4.6 ms/step` of routed MoE DRAM traffic. Earlier `D3` (`SPARKFLASH_FUNNEL=1`) failed
     because it ran at Layer 32 (only 8 layers left) and paid a full vocab-wide LM head + AllReduce.
   - *Design*: At Layer 16–20, score only the drafted token IDs (plus a small top-K competitor slice
     or lightweight exit probe—no full 128K vocab GEMV) and drop rows past the first rejected draft
     for the remaining 20–24 layers using a conservative calibrated margin (`< 1%` false-prune rate).
2. **`D14` — Drafter Compression + Async Overlap (`3.12 ms → ~1.2–1.5 ms`)**
   - *Target*: **`-1.5 to -2.2 ms/step` (`+5–7%`)**, 100% bit-exact target.
   - *Rationale*: Fixed `device_phase` telemetry showed `draft_ms_per_step = 3.12 ms` (`9%` of the
     step), completely serialized on the critical path after target `head_rows_multi_c`.
   - *Design*: (a) Cauchy-Schwarz early exit in `opt_draft_markov_cs_bound` to skip
     `opt_draft_markov_cs_mma` (`0.47 ms/step`) when `best_base_logit - second_base_logit > 2 *
     embed_norm * max_head_norm`; (b) speculatively launch `draft_block` on a side stream for
     high-confidence tail tokens (`P_joint(tail) > 0.5`) while target Layer 39 + `head_rows_multi_c`
     runs, discarding on mismatch; (c) fuse MTP MoE/down/combine and test MXFP4 screening +
     selective FP8 top-64 rescoring to recover the `-1.0 ms/step` speed of `DRAFT_HEAD_FP4=1` without
     losing acceptance (`2.743 → 2.618`).
3. **`D15` — Tensor-Core `mxf8f6f4` MMA + Fused Down-Combine in Routed MoE (`kernels/opt_moe_sm121.cu`)**
   - *Target*: **`-1.2 to -2.0 ms/step` (`+4–6%`)**, 100% bit-exact.
   - *Rationale*: `opt_moe_gate_up_dedup_sm121` and `opt_moe_down_dedup_sm121` still run SIMT
     FP16, write intermediate `slot_val` partials to global memory, and launch `opt_moe_combine_sm121`
     40 times/step.
   - *Design*: Fuse `opt_moe_down_dedup` + `opt_moe_combine` deterministically into `delta_bf16`,
     dispatch `opt_moe_gate_up_dedup_mma_sm121` / `opt_moe_down_dedup_mma_sm121` (`m16n8k64`
     `mxf8f6f4`) for deduped expert groups with `members >= 2` (keeping SIMT/split-K for
     `members == 1`), and verify zero wasted DRAM reads on `intermediate=576` vs `padded=640`.
4. **`D16` — Dense GEMV 48-SM Wave Alignment + Epilogue Fusion (`kernels/opt_gemv_sm121.cu`)**
   - *Target*: **`-1.0 to -1.6 ms/step` (`+3–5%`)**, 100% bit-exact.
   - *Rationale*: Dense GEMVs + shared MLP take `~9.8 ms/step` on `~2.0 GB/step` (`~204 GB/s` vs
     `273 GB/s` peak = `75%` bandwidth efficiency), with grids like `56` CTAs (`dual`) and `36` CTAs
     (`shared_gate_up`) suffering tail-wave underutilization on 48 SMs.
   - *Design*: Profile per-projection achieved GB/s, align CTA grids to multiples of `48` (split-K
     where `N`-tiles `< 48`), fuse `opt_rows_shared_swiglu_fp8` (`~0.5 ms/step`) into the
     `shared_gate_up` epilogue, and fuse `opt_rmsnorm_quant_bf16` into `wq_a`/`wkv` where safe.
5. **`D17` — Overlap & Compress RoCEv2 Collective Latency (`crates/sparkflash-kernels/src/write_exchange.rs`)**
   - *Target*: **`-1.0 to -1.8 ms/step` (`+3–5.5%`)**, 100% bit-exact.
   - *Rationale*: `~90` RDMA rounds/step cost `~3.0 ms/step` (`~35 µs/round`), whereas `40 KB` at
     `200 GbE` is only `1.6 µs` of wire serialization—`95%` is doorbell/fence/poll overhead.
   - *Design*: Fuse `opt_exchange_stage_bf16` into preceding producer epilogues (`wo_b` /
     `moe_down_combine` writing directly to registered RDMA send buffers), cut host/IB fence
     latency, and split FFN work (`shared_down` or Wave-0 `routed_down`) so Wave 0 is in flight on
     RoCE while Wave 1 computes on GPU.
6. **`D18` — TMA L2 Prefetch During RDMA Idle Gaps + Bounded L2 Persistence**
   - *Target*: **`-0.8 to -1.5 ms/step` (`+2.5–4.5%`)**, 100% bit-exact.
   - *Rationale*: During each `~35 µs` RoCEv2 wait (`80` times/step), LPDDR5X sits idle (`9.5 MB`
     of free bandwidth per wait). Earlier `D5` failed by prefetching `10.5 MB` `wq_b` and
     thrashing the `24 MiB` L2.
   - *Design*: Issue single-instruction `cp.async.bulk.prefetch.L2` for only `4–6 MB` of immediately
     upcoming weights (`wq_a` + `wkv` during FFN AR; `router` + `shared_gate_up` during Attn AR)
     and mark streaming MoE weight loads with `L2::evict_first` while pinning hot KV/head/activations
     (`4–8 MiB` `CU_ACCESS_PROPERTY_PERSISTING`).
7. **`D19` — Prompt/History Suffix Automaton (`D9`) + Dynamic Horizon `k = 7..8`**
   - *Target*: **`+8–20%` on `ctx~2048..8192` / code / RAG / summaries; `+3–6%` on open prose**, 100% bit-exact.
   - *Design*: Run a CPU Suffix Automaton (`< 10 µs/step`) on prompt + history; on exact matches
     of length `>= 4`, bypass DSpark completely (saving `3.12 ms`) and verify `k = 6..8` tokens.
     On non-suffix high-confidence steps (`p_4 > 0.85`), allow `k = 7` governed by
     `DepthPolicy::depth`.
8. **`D20` — Compact mHC Seam Weights (`hc_attn_fn` / `hc_ffn_fn` FP32 → BF16) + Fused `rmsnorm_quant + router`**
   - *Target*: **`-0.8 to -1.3 ms/step` (`+2.5–4%`)**.
   - *Design*: Convert `hc_attn_fn` and `hc_ffn_fn` (`157.3 MB/step` FP32 → `78.6 MB/step` BF16,
     gated on `8/8` parity vs frozen reference) and fuse `opt_rmsnorm_quant_bf16` with
     `opt_router_stage1_sm121` across all 40 layers.
9. **`D21` — Provably Exact MXFP4 Coarse Screening for Target LM Head**
   - *Target*: **`-0.35 to -0.55 ms/step` (`+1–2%`)**, 100% bit-exact.
   - *Design*: Store the coarse screening table in MXFP4 (`~170 MB → ~85 MB`) and add a rigorous
     per-row quantization error bound `eps` to the screening threshold so `opt_head_screen_exact`
     receives every candidate that could possibly win.
10. **`D22` — Re-enable Priced Speculative Trees Once MoE Row Cost < `2.0 ms/row` + Audit Engram Gate**
    - *Target*: **`+8–15%` on prose** (unlocked after `D13` & `D15`), 100% bit-exact.
    - *Design*: Audit the `inputs.engram.is_none_or(|e| e.ple.is_empty())` tree gate in
      `crates/sparkflash-forward/src/tp4_forward/batch.rs`, and re-enable priced off-spine branches
      (`P_joint = 0.20–0.28`) once `D13` + `D15` cut marginal MoE row cost below `~1.8–2.0 ms/row`.

### Concrete Path to `100+ tok/s`

| Stage | Levers Applied | Target `step_ms` (prose / suite / `ctx8192`) | Target `accept` | Projected `tok/s` (prose / suite / `ctx8192`) |
|---|---|---:|---:|---:|
| **Baseline (`92038db0`)** | Clean `D1`+`D2`+`D4`+`D6-FUSE` | `34.3 / 34.7 / 36.8 ms` | `2.64 / 2.74 / 3.47` | **`77.0 / 80.0 / 94.5`** |
| **Phase 1: Low-risk bandwidth & drafter wins** | `D14` + `D15` + `D16` + `D18` | `29.3 / 29.7 / 31.8 ms` (`-5.0 ms`) | `2.64 / 2.74 / 3.47` | **`90.1 / 92.3 / 109.1`** |
| **Phase 2: Prune wasted MoE + hide RDMA** | `D13` + `D17` + `D20` + `D21` | `25.0 / 25.4 / 27.4 ms` (`-4.3 ms`) | `2.60 / 2.70 / 3.45` | **`104.0 / 106.3 / 125.9`** |
| **Phase 3: Acceptance multipliers** | `D19` + `D22` | `26.2 / 26.7 / 28.2 ms` | `3.05 / 3.20 / 4.10` | **`116.4 / 119.9 / 145.4`** |

### Non-Negotiable Execution Discipline

1. **Frozen-reference parity gate**: Every cluster window checks `8/8` byte-identical greedy text
   against the frozen clean baseline (`/tmp/sf_d11/20261210T061723Z/arm_a1-d6/bench.json`), never
   only A vs. B of the same binary.
2. **Activation proof before benchmarking**: Verify via `stage_timing` or counters that a new
   kernel/path actually executed (`calls > 0`) before spending a full A/B/A cluster window.
3. **Roofline-first profiling**: Measure achieved GB/s (`bytes / kernel_ns`) on `.80` before
   rewriting a kernel; run all A/B/A throughput benchmarks with `SPARKFLASH_STAGE_TIMING=0`.

---

## Measured: `D13` Funnel Probe (Closed) & `D14a` MXFP4 Draft Head + Top-K BF16 Rescore (`2026-12-10`, `.80` Cluster)

### `D13` Early-Exit Funnel Probe — Closed / Non-Viable

- Probed `13,896` edge rows across Layers `16, 18, 20, 24, 28, 32` (`/tmp/sf_d11/funnel_probe_20261210T134829Z/probe.txt`).
- Single-token `opt_rows_funnel_scores` (`dot`/`cos` against final `head_weight`) has **AUC ≈ 0.50** at Layers 16–28
  (Row 1 median `cos` accepted vs rejected: `0.0173 vs 0.0208` at L16, `0.0219 vs 0.0260` at L20, `0.0435 vs 0.0439` at L24).
- Rejected DSpark drafts are plausible runner-up tokens (median `draft_p = 0.779` vs `0.992` accepted); separating rank-1
  from rank-2 requires scoring the full vocabulary (`~0.75 ms`) + a trained mid-layer exit head, which is absent from the checkpoint.

### `D14a` MXFP4 Draft Head + Exact Top-K BF16 Rescore — Landed (On by Default)

- Added `opt_draft_logits_topk` (`25.7 µs`, zero tail-bin atomics) and `opt_draft_logits_rescore` (`20.4 µs` at `K=64`,
  `opt_dot8_fma`) to `kernels/opt_draft_sm121.cu` and wired them behind `opt_mma_head_fp4t_f32o` (`411.3 µs` vs `731.3 µs` FP8)
  in `crates/sparkflash-forward/src/tp4_forward/draft.rs` (`SPARKFLASH_DRAFT_HEAD_FP4=0` disables; `SPARKFLASH_DRAFT_HEAD_FP4_RESCORE_K`
  defaults to `64`).
- Two independent order-balanced A/B/A sweeps on `.80` (`d11_bench.py`, 8 prompts × 256 tokens, greedy):
  - `a1-fp8` / `a2-fp8`: `79.99 / 80.00` (run 1) and `79.88 / 79.90 tok/s` (run 2), `accept=2.7434`, `vrows=4.25`, `step=34.72 ms`
  - `b1-fp4-k64` / `c1-fp4-k64` / `d14a-default`: **`80.59 / 80.59 / 80.62 tok/s`** (`+0.65 tok/s` vs `79.95`), `accept=2.7144`, `vrows=4.15`, `step=34.32–34.40 ms`, **`8/8` parity**
  - `d1-k0` (raw FP4): `79.38 tok/s` (`accept=2.6176`, regression); `K=32`: `79.73–80.15 tok/s`; `K=128`: `78.39 tok/s` (`step=34.63 ms`).
- Context sweep (`ctx_bench.py`, `d14a-default` vs `SPARKFLASH_DRAFT_HEAD_FP4=0`):
  - `ctx~512`: `76.56 → 77.87 tok/s` (`+1.31 tok/s`, 100% text parity)
  - `ctx~2048`: `75.29 → 77.32 tok/s` (`+2.03 tok/s`, 100% text parity)
  - `ctx~8192`: `94.59 → 95.95 tok/s` (`+1.36 tok/s`, 100% text parity)

### Closed Probes (`2026-12-10`, `.80:18000`)

- **`D15` existing MMA flags**: `SPARKFLASH_ROUTER_MMA_MIN=1` (`77.08 tok/s`, `0/8` parity),
  `SPARKFLASH_MOE_DEDUP_MMA=gu` (`76.42 tok/s`, `0/8`), `SPARKFLASH_MOE_DEDUP_MMA=1` (`75.34 tok/s`, `0/8`) vs
  `80.70 tok/s` (`8/8`) baseline — closed.
- **`D16` existing wave-balance flags**: `SPARKFLASH_DECODE_N8=1` (`80.57`), `+CONCAT_N16=1` (`80.15`),
  `+PREFETCH_WQB=0` (`80.61`) vs `80.65 tok/s` (`8/8`) — neutral/slightly slower, closed.
- **`D20` `hc_*_fn` BF16 compaction**: Verified directly in checkpoint shards (`layers.*.hc_{attn,ffn}_fn`:
  `99.999%` of entries have nonzero low-16 mantissa bits) — lossless BF16 widening is non-viable.
- **`D21` INT4/MXFP4 target LM head Cauchy-Schwarz screen**: Measured exact `||w - w_hat||_2` on `head.weight`
  (`INT8` med `0.1025`, `2*bound≈3.1` logits vs `INT4`/`MXFP4` med `1.03–1.86`, `2*bound≈31–56` logits) — bound
  exceeds logit dynamic range and defeats exact screening, closed.

### `D14b` Fused Top-2 + Markov-Warm-Started Jacobi Collapse — Landed (On by Default)

- Wired the existing compiled `opt_draft_base_logits_topk`, `opt_draft_pick_jacobi_s0_top2`,
  `opt_draft_pick_jacobi_wave_top2`, and `opt_draft_markov_top2_cs` kernels in
  `crates/sparkflash-forward/src/tp4_forward/draft.rs` (keeping `draft_tree_expand`'s exact D1 tree policy,
  without D11's regressive OPT-Tree; `SPARKFLASH_DRAFT_FUSED_TOP2=0` disables) and bumped `argmax_gather`
  in `rows.rs` to hold `GATHER_WORLD * 72 * 4` bytes.
- Eliminates the redundant `draft_tree_expand` `bound + top2_cs + RDMA AllGather + pick_top2` pass and
  warm-starts Jacobi Wave 1 with exact `markov_head_full · markov_embed` over top-8 base logits per rank.
- Measured A/B/A on `.80:18000` (`d14b_aba_20261210T161805Z`, `8/8` bit-exact parity + `3/3` `ctx_bench` parity):
  - `a1-off` / `a2-off` (`SPARKFLASH_DRAFT_FUSED_TOP2=0`): `79.81` / `80.48 tok/s` (`prose 79.74`, `step 34.37 ms`)
  - `b-d14b` (default ON): **`80.89 tok/s`** (`+0.41 tok/s`, every prompt 8/8 faster: **`prose 80.19 tok/s`**,
    `code 84.44`, `math 113.91`, `sql 112.00`, `step 34.19 ms`, `accept 2.7144`, `vrows 4.15`)
  - `ctx_bench`: `ctx~512` `77.68 → 77.72`, `ctx~2048` `77.13 → 77.22`, `ctx~8192` `95.87 → 95.81` (`3/3` parity).

### `D23` Fused Compressed-KV Group Write (`opt_rows_group_fused`) — Landed (On by Default)

- Added `opt_rows_group_fused` (`kernels/opt_misc_sm121.cu`, registered across all 5 `opt_misc_sm121*`
  compile groups in `kernels/instances.toml`, `baseline/kernel_baseline.txt` updated) fusing a
  compressed-KV `kv_source` layer's entire 11-kernel completed-group chain (`pool + narrow + exact
  8-warp opt_rmsnorm_bf16 + widen + B12x wk_proj + k_norm + RoPE(key, latent) + FP4 round-trip
  index_keys + MXFP4 compressed_append`) into one 256-thread CTA per completed group (`~3 KB` smem).
- Wired into both linear steps (`rows_groups`, including `ratio == 1` and `ratio >= 2`) and D1 tree
  steps (`rows_tree_groups_fused`, zero-alloc stack descriptor written into `TreeScratch::remap_buf`,
  eliminating per-node synchronous `cuMemcpyDtoD` + `pool_group` + `seam_write_group_at`) in
  `crates/sparkflash-forward/src/tp4_forward/rows.rs` (`SPARKFLASH_GROUP_FUSED=0` disables).
- Activation proof (`d23prof`): eliminates 100% of decode `pool_group_f32`, `k_norm_f32_to_bf16`,
  `compressed_append_sm121`, and `b12x_hostw_gemv_m1_bf16w_f32o_sm121` calls (`opt_rows_group_fused`:
  `25.7 µs` mean, `90 µs/step` total vs `~590 µs/step` unfused).
- Measured A/B/A on `.80:18000` (`d23_final_20261210T174911Z`, `8/8` frozen-reference parity + `3/3` `ctx_bench` parity):
  - `a1-off` / `a2-off` (`SPARKFLASH_GROUP_FUSED=0`): `80.58` / `80.71 tok/s` (`prose 79.87 / 80.01`, `step 34.33 / 34.25 ms`, `verify 31.07 / 31.01 ms`)
  - `b1-d23` (default ON): **`81.33 tok/s`** (`+0.68 tok/s` vs A-midpoint, **11/11 prompts faster**:
    **`prose 80.50`**, `code 85.13`, `math 114.68`, `dialog 67.93`, `list 79.21`, `sql 112.71`,
    `translate 82.16`, `summary 64.37`, `step 34.00 ms`, `verify 30.76 ms`, `accept 2.7144`, `vrows 4.15`)
  - `ctx_bench`: `ctx~512` `77.51 → 78.16 tok/s` (`+0.66`), `ctx~2048` `77.14 → 77.75 tok/s` (`+0.61`),
    `ctx~8192` `95.70 → 96.30 tok/s` (`+0.60`), `3/3` bit-exact parity.

## Audited: `D24` Multi-Row Host-Weight Projections (`2026-12-11`, `.80` Cluster)

`D24` replaced the compressor's per-row `wkv`/`wgate` launches (`opt_rows_hostw_bf16w_f32o_ring`, grid
`cols/32 x rows`) with one launch that reads each weight tile once for every verify row
(`opt_rows_hostw_bf16w_f32o_mr`), and fused the indexer's `weights_proj` with its scale. The A/B/A
(`d24_aba_20261211T153512Z`) read `80.44 / 75.00 / 80.96 tok/s` with `8/8` parity, the same
acceptance on every prompt and `+2.49 ms/step` (`34.30 -> 36.79 ms`). The kernels stay in, off by
default (`SPARKFLASH_HOSTW_MR=1` enables them).

### The regression is an implementation defect

`scripts/probes/gb10-hostw-multirow.cu` times the two kernels at the real shapes (`inner 5120`,
`512` columns each, L2 flushed before each launch) on one GB10, together with a corrected multi-row
kernel. Every variant is bit-identical to today's path:

| rows | today (`m1`, 2 launches) | `D24` as committed | `D24` corrected (`P=8`) | DRAM floor |
| ---: | ---: | ---: | ---: | ---: |
| 1 | `147.5 us` | `387.1 us` | `107.5 us` | `58.5 us` |
| 2 | `149.1 us` | `528.1 us` | `110.5 us` | |
| 4 | `149.5 us` | `800.8 us` | `122.6 us` | |
| 5 | `151.4 us` | `940.0 us` | `151.4 us` | |
| 8 | `151.7 us` | `1292.3 us` | `169.0 us` | |

The committed kernel adds `~135 us` per row. The `y` loop that stages each K block's activations
issues one scalar `__ldg` per row, stores it to shared memory and only then moves on. That puts
`rows` dependent L2 round trips in front of each of the `160` K blocks, on a warp that has nothing
else to run. The M = 1 body stages its whole activation row once with 16 B loads, and the corrected
kernel stages a 32-block chunk of every row the same way.

The profile counts confirm the arithmetic. `nsys_tree_r0` shows `7.6` compressor projections a step
(`572` calls over `75` steps), that is `3.8` `wkv`+`wgate` pairs. `3.8 x (800.8 - 149.5) us = 2.48 ms`
against the `+2.49 ms/step` measured. The commit's stated reason ("`n` times the work on `1/n` the
blocks") does not hold: the corrected kernel uses the same grid and beats today's path.

### The ceiling of a correct `D24` is about `0.1 ms/step`

- **The saving is L2 traffic, not DRAM traffic.** Today's per-row CTAs read the same tile at about
  the same moment, so rows after the first are L2 hits; one launch a row costs DRAM once either way.
  On its own, the corrected kernel saves `27 us` a pair at 4 rows, which is `~0.10 ms/step`
  (`0.3%`), and nothing from 5 rows up.
- **Bit-exactness caps parallelism.** Each output column is one ascending-K chain of `10,240`
  rounded multiply-adds, so parallelism exists only across columns and rows: `32` warps for the
  pair in one launch. A dependent `__fadd_rn` chain that long is `~17-20 us` on its own, and
  `16-64` single-warp CTAs cannot keep enough bytes in flight to reach the `58 us` DRAM floor. Both
  paths sit about `2x` above it.
  - A deeper weight pipeline (`P=16`) is slower than `P=8` on both paths (`164-180 us` for today's
    path).
  - Split-K would reach the floor but re-associates the chain, so it is excluded. The committed
    `weights_proj` split-K was dropped for the same reason.
- **`weights_proj` gains nothing.** Its final form is one warp a row in the M = 1 order. The only
  saving is the scale launch, `1.1 us x ~8` a step.

**Verdict:** the measured `-7.1%` was an implementation defect, and a correct `D24` is worth
`~0.3%`, inside the A/B noise band. It is closed; `rows.rs` keeps the kernels off and records why.
The probe stays as the template for any future host-weight batching claim.

## Audited: Landed Levers `D1`-`D23` (`2026-12-11`, Code Reading)

These findings come from reading `D1`, `D2`, `D3`, `D4`, `D6`, `D14a`, `D14b` and `D23` at
`079fd15d`. Nothing below was built or run. None of them can change greedy text on the
default serving path (one sequence, DSpark, lanes on, default diagnostics). The `D1` span
guard, the `D23` bounds check and both `D14a` defects are fixed in `a2ac724c`; see "Fixes and
checks" at the end of this section. The rest are still open.

### Target arithmetic changed without a check (`D4`, `06d1ffef`)

- **`shared_down` moved from the FMA chain to an FP8 MMA.**
  - `use_shared_fp8` (`rows.rs`, `SPARKFLASH_SHARED_FP8`, default on) runs `w2` on E4M3 codes
    through `opt_gemv_mma_fp8a_f32o_m1`. Before, it took the dequantised f32 activation down the
    `F32aF32o` FMA chain.
  - The quantiser is unchanged, so only the reduction order differs. `shared_out` bits change, and
    so does every later layer.
- **The bf16 MMA body regroups K for `wo_a`.**
  - `opt_gemv_mma_bf16_n16_body` feeds k `0..15` to the first `m16n8k16` and k `16..31` to the
    second. The old `opt_gemv_mma_tile` lane load fed k `{0-3, 8-11, 16-19, 24-27}` first.
  - Tensor-core accumulation does not reassociate exactly, so `wo_a` (and `o_codes`, `wo_b`) may
    differ in the last bit.
- **Neither change is wrong at M = 1.** Every row count still agrees with its own M = 1 run. But
  the `8/8` text gate cannot see last-bit drift, and no bit record or drift check was taken against
  the pre-`06d1ffef` build.
- **Owed:** a bit record of both paths against the parent build, then either a ruling or a
  restore.
- **Latent:** if `launch_decode_mma_fp8a_f32o` declines, the fallback is `OptKind::Fp8aBf16o`,
  which writes bf16 into the f32 `shared_out`. It cannot be reached at `dim % 32 == 0` today, and
  it should refuse instead.

### `D1` tree verification

- **The tree is off past about `472` tokens.**
  - `tree_eligible` refuses when `pos + 40 > capacity_rows`. With lanes planned, `capacity_rows` is
    `EXPANDED_ROWS.min(max_positions) = 512`, and the tree needs `kv_cache_off`, which only lanes
    set.
  - So every `ctx_bench` row at `ctx >= 512` ran linear. Those rows say nothing about `D1`.
  - The guard also measures the wrong span. The tree's scratch writes reach `pos + 61` (ratio 2,
    15 nodes; see `D23` below), so swapping in `max_positions` with the same `+40` would let them
    overflow into the next owner's store near the end of the context.
- **Diagnostics switches give wrong tokens instead of refusing.** `tree_eligible` checks neither
  `rows.kernels.attn_split` nor whether the seam prepare will run.
  - `diagnostics.attn_split=false`: tree rows take `opt_rows_attn` without the row table, so they
    use positions `p0+row` and a KV ring that holds no tree KV.
  - `diagnostics.rows_indexer=false`: completing groups pool stale scratch, and `reference_seam`
    writes sibling nodes into the canonical ring.
- **The ratio guard checks only the largest ratio.** For a stack such as `{4, 128}`, ratio-4 groups
  could complete inside a tree. The fused path then declines (ratio > 2) and the fallback pools the
  wrong rows. DeepSeek-V4.1 ratios are `{0, 1, 2}`, so this is not live.
- **The `D3` funnel with a split at or before layer 20 breaks the tree.** The compaction does not
  remap `meta.parents`, and `commit_rows` reads `win_orig`. It is opt-in only; the default split,
  layer 32, comes after every kv-source layer.
- **The sampled top-2 uses the wrong noise position on the recompute path.**
  - `batch.rs` passes `pos` as `draft_tree_expand`'s `index0`, but the chain drafts at `pos + 1`.
  - Since `D14b` the cached top-2 uses the chain's own noise, so this bites only where the cache is
    off (`k <= 2`, `SPARKFLASH_DRAFT_FUSED_TOP2=0`, older cubins). At `temperature > 0` that makes
    fused-on and fused-off trees differ. Acceptance only.

### `D23` fused group write (`62f8aecf`)

- **Tree scratch writes have no bounds check.**
  - Non-root rows write `(base_comp + 16 + orig) * ratio`, up to about `p0 + 63`.
  - The replaced `seam_append_group_at` refused an overflow of the owner span. The fused kernel
    writes unchecked, and the only host guard is `p0 + n <= max_positions`.
  - Today the `D1` guard above hides this.
- **The tree path skips the rmsnorm-mode check.** With `SPARKFLASH_OPT_MISC=0`,
  `rows_tree_groups_fused` still runs the tree-reduction rmsnorm, while the unfused chain falls
  back to the serial `rmsnorm_sm121`. That is a diagnostic configuration only.
- **`SPARKFLASH_GROUP_FUSED` misreads off values.** It is turned off only by `0`/`off`; `false` and
  `no` leave it on.

### `D14a` FP4 head rescore

- **The rescored set is nondeterministic.** In `opt_draft_logits_topk`, tokens in the cut bin race
  on `atomicAdd(&s_cut_fill)` for the remaining slots. A different subset gets exact BF16 values
  from run to run, so draft probabilities (and with them verify depth) vary between identical runs.
  The ranks still agree. Owed: a lowest-index tie-break in the cut bin.
- **Rescore is skipped above 64 draft rows.** The guard is `n <= R_MAX` and the buffers are sized
  `R_MAX * 128`, but the FP4 head still runs. Multi-lane passes with 13 or more lanes at `k = 5`
  therefore draft on raw FP4 logits, the configuration measured at `2.6176` acceptance against
  `2.7144`. Nothing logs it.
- **The rescore width is compiled in and never checked.** `OD_RESCORE_HIDDEN` (5120) is used, and
  the runtime `dim` is never compared with it. Not live: the 4096-wide cubin has no rescore entry.
  Owed: an assert at load time.

### `D2` and `D14b` drafter probabilities (acceptance only)

- **The `D2` mass leaves out pruned entries.**
  - `opt_draft_markov_cs_mma` folds the softmax mass only over entries that survive the bound.
  - Each pruned entry is at most `e^-10`, but about `32k` of them on a flat row can add up to order
    1.
  - So `prob = 1/mass` reads high and pushes verify depth deeper.
- **`D14b` probabilities are not bit-identical to the old path.** The draft ids match, but the mass
  folds in a different order (`od_fold_top2` against `od_fold_warp`). A rare depth or tree choice
  near a threshold can therefore differ between fused-on and fused-off.
- **Doc fix:** the cache flag is `CsMarkovState::top2_valid`. `DSparkState::last_spine_top2` does
  not exist.

### Checked and clean

- **`D6`:** the fused post and the shared-expert `fp8a` down layout.
- **MXFP4:** encode and decode (nibble order, scale rule, padding).
- **`D2`:** bound validity and argument lists. Jacobi is lossless against sequential CS.
- **`D3`:** inert when off.
- **`D4`:** the dual linearisation, the `n8`/`n16` tiles and split-PDL ordering.
- **`D14b`:** gather layouts and cross-rank merges.
- **`D23`:** pool, norm, RoPE and FP4 stages against the kernels they replace, with linear and tree
  placement.
- **`D1`:** the tree masks, row tables, index-score extras, commit and rewind.

### Fixes and checks (`a2ac724c`, `b06e4ba3`, `.80` cluster)

- **`D1` span guard.**
  - `tree_eligible` now asks `tree_scratch_fits`, which checks the tree's positions and every
    compressed-group scratch slot (`(p0 + 1) / ratio + 16 + orig`) at each layer's ratio against
    the owner's index keys (`max_positions` groups) and store (`seam_store_owner_bytes` rows).
    The old check compared against the lanes' 512-row token cache.
  - `arm_rows_tree` refuses a tree that does not fit.
- **`D23` bounds check.** The fused tree writer checks each non-root slot with the same helper
  (`check_group_slot`) and refuses one past the spans, as `seam_append_group_at` did.
- **`D14a`, two fixes.**
  - The cut bin fills lowest vocab index first, from a per-pass block prefix over warp ballots
    (one barrier a 512-index pass, only until the bin is full).
  - The rescore scratch holds a full multi-lane pass (`draft_rows()`), and a pass past it is
    refused. The rescore takes its row width from the launch.
  - The new device test `d14a_topk_cut_bin_fills_lowest_index_first` returns the same window on 20
    launches over 300 exact ties, and over a cut bin under 20 strict winners. All four
    `draft_cs_device` tests pass.
- **Cluster A/B against `d24_aba_20261211T153512Z/arm_a1-off`** (same harness, private port,
  heretic overlay):

  | Bench | Base tok/s | Base vrows | Base accept | Fix tok/s | Fix vrows | Fix accept | Text |
  |---|---|---|---|---|---|---|---|
  | `d11` median | `80.44` | | | `81.68` | | | `8/8` vs the frozen reference |
  | ctx `512` | `77.42` | `3.81` | `2.667` | `76.29` | `4.75` | `2.824` | identical |
  | ctx `2048` | `76.86` | `4.13` | `2.743` | `78.38` | `4.88` | `2.954` | identical |
  | ctx `8192` | `95.51` | `4.33` | `3.537` | `95.26` | `5.00` | `3.673` | identical |

  - The tree now runs at long context: verify rows rise by about 0.7 and acceptance by 4-8%,
    with identical text.
  - Throughput moves within the A/B noise band (-1.5% to +2%). The extra accepted tokens pay
    for the wider verify, and no more.
- **`D4` arithmetic, kernel probe against the pre-`D4` build (`f167958d`).** Inputs are
  deterministic, run through the launch routing the decode step takes.
  - **`wo_a` (bf16 tensor-core form):** about 1 output in 6,000 differs. The largest difference is
    12 bf16 ulp, and the largest difference over the largest `|output|` is `1.8e-3`. At 1-2 rows,
    two of three operand sets are byte-identical.
  - **`shared_down`:** the FP8 tensor-core form and the f32 FMA chain it replaced disagree on about
    70% of f32 outputs, the reduction order showing in the low bits.
  - So `D4` did change target arithmetic. Tensor-core forms are allowed without a ruling, but
    the drift check they owe (a held-out perplexity or drift record against `f167958d`) was
    never taken.


## Closed by Records: `D17` and `D18` (`2026-12-11`)

Both were checked against the code and `docs/rdma-exchange.md` before any build. Neither has the
headroom its entry gives it, so neither was built.

- **`D18`'s prefetch has already landed.**
  - `D4` added `opt_rows_prefetch_l2`, which polls the exchange's arrival flags and returns when
    the round lands.
  - During the attention exchange it prefetches the FFN seam's mix weights, the router gate and
    the shared gate/up slices (`prefetch_ffn`).
  - During the MoE exchange it prefetches the next layer's mix weights, `wq_a`, `wkv` and `wq_b`
    (`prefetch_attention`).
  - Only the cache-policy half is new: evict-first hints on streamed expert weights, and a pinned
    `4-6 MiB` L2 window. No kernel uses either today.
  - What a step reuses across layers is about `3 MB` of sliding-window KV plus the activations.
    Keeping it in L2 saves `~10-50 us` a step (`< 0.2%`). The `+2.5-4.5%` estimate assumed the
    prefetch did not exist.
- **`D17`'s round is already at its floor.**
  - `docs/rdma-exchange.md` breaks a c1 round into:
    - the wire: `11.3 us`, both rails busy;
    - the spread of the ranks' compute: `10.7 us`, not a transport cost;
    - the system fence: `6 us`. The bit-exact gate shows it cannot be weakened.
    - the first read of NIC-written rows: `5 us`, which the collective group pays too.
  - Already measured and retired:
    - a two-shot split (ceiling a fraction of 1%);
    - waiting on the host (`-1%` at c16);
    - post order (no change).
  - The one untried piece is letting the producer write into the send slot, which deletes the
    stage copy. That is `~1-3 us x ~80` rounds, `0.3-0.7%` of a step. That is inside the A/B noise
    band, and it needs a system-scope fence in every producer variant.
  - The entry's "`95%` doorbell/fence/poll overhead" is not what the pump's trace measured.

## Prefill Levers Checked Against Records (`2026-12-11`)

The cost basis is the stage ledger from `2026-11-10`: rank 0, `SPARKFLASH_STAGE_TIMING=1`, one 8K
and one 32K prompt, `6.3 s` of prefill kernels. Its largest items:

| Kernels | ms | Share |
|---|---:|---:|
| `opt_mma_moe_gate_up` + `down` + `combine` | `2,430` | `39%` |
| `opt_mma_fp8_bf16o` (dense FP8) | `621` | `10%` |
| `opt_bulk_mhc_post_partials` | `579` | `9%` |
| `opt_bulk_attn` | `530` | `8.5%` |
| `opt_mma_bf16a_f32o` + `bf16a_bf16o` | `480` | `7.5%` |
| `opt_mma_f32a_f32o` (bulk `shared_down`) | `186` | `3%` |

The routed MoE passes are byte-bound. Each pass reads nearly every expert's slice whatever its row
count: `1.75 GB` a rank, about `2x` the DRAM floor. Cutting rows does not shrink them.

- **`P1` staircase:** bit-identical by construction.
  - Decoder layer `k` (0-based from the first decoder layer) only has correct inputs from row
    `start + k(W-1)` on. Rows below that feed nothing the prompt keeps.
  - Running each layer from there cuts the decoder's token-layers by `45%` (`127 x 171` of
    `19 x 2,541`).
  - Only the non-MoE work shrinks. That is about `10%` of TTFT at `~2.5K`, `~6%` at 8K and `~2%` at
    32K, not `1.35-1.55x`.
  - Split seams (`prefill_sp`, on whenever `ways > 1`) keep each rank's slice of the chunk's rows
    between layers. A per-layer row range inside one chunk therefore moves rows between ranks.
  - The cheaper form splits the decoder extent into up to four chunks, each running a prefix of
    the decoder layers, with their routed experts merged into one pass. It moves chunk boundaries,
    so its text is not today's: the same class of change as the `2026-11-02` decoder split.
- **`P4`:** bulk `shared_down` is already an MMA (`opt_mma_f32a_f32o`, `3%`).
  - FP8 codes would save part of that `3%`, and move the arithmetic to a different tensor-core
    form, which needs a drift check.
  - Using FP8 activations for `wo_a` would add a quantisation decode does not have, so it is out
    (D124).
- **`P5`:** combine is `5.7%` of prefill. A fused down+combine saves part of that and part of
  down's slot writes, which is `~3-6%`, not `12-18%`.
- **`P8`:** Engram reads are exposed only on the first Engram layer. Dedupe and `io_uring` were
  measured null in `2026-11` (`docs/optimization-strategy.md`, "Measured and not kept").
- **Not on the list, with the strongest evidence: more rows per routed-expert pass.**
  - A 32K prompt makes `82` passes at `ways = 3`.
  - The bit-neutral form is a tick that carries several virtual ticks of `ways` chunks.
  - `MAX_BULK_SEGMENTS = 4` caps a merged pass today.

## Landed: `P1` Exact Decoder Staircase (`2026-12-11`, `.80` Cluster)

The exact form keeps the split seams and narrows only the middle of each decoder layer.

- **What runs narrowed:** in a split bulk chunk that runs the decoder, decoder layer `k` runs its
  projections, attention, routed experts and shared expert only from chunk row `skip_k` on.
  - `skip_k = start + k(W-1) - p0`, rounded down to a `64`-row step, at most `2,240` rows, and
    leaving the split's rank shares valid.
  - The rows are placed at row 0 of the layer's buffers, so every kernel sees an ordinary
    shorter chunk.
- **What stays over the whole chunk:** the seams (`mhc` pre/post, norms) and the collectives.
  - The all-gather writes the whole chunk `skip_k` rows ahead of `ffn_x`, into headroom carved in
    front of it.
  - The reduce-scatters read `attn_out` and `delta_bf16` from the same offset. Their headroom is
    zero, so a skipped row's residual is carried unchanged.
- **Layers that are not narrowed:** layers that own keys (kv or index sources, `24/28/32/36`
  among the decoder), Engram layers, and layers off the fused block path.
  - The index layers therefore still write selections and candidate masks for every chunk row.
    Narrowed layers read their selections from row `skip_k`.
  - This keeps the index pack's scope bookkeeping on the chunk's own `(p0, n)`.
- **Why bits stay:** every narrowed kernel is row-independent: one attention block per row,
  MMA GEMMs, FP8 scales per row block. The last `W` rows of every layer, which decode and the
  drafter read, are computed from the same inputs as today.
- **Switch:** `prefill.decoder_stair` / `SPARKFLASH_PREFILL_DECODER_STAIR`, on by default.
  - An explicit `true` is refused when the decoder skip or the split seams are off.
- **Checked so far:** the release build, and the `batch` unit tests on a worker (`16/16`,
  including the per-layer skip bounds).
- **First window attempt refused at warm-up:** `rows kv` checks that a layer's cache holds
  exactly the rows before the step. A narrowed layer now counts its skipped rows as appended,
  as `skip_rows` does for a decoder-skipped chunk (`60f7ac8e`).
- **Cluster A/B (`60f7ac8e`, binary `afbaa7ba5f19`):** one binary, arms off/on/off on the
  private port, uncached prompts, three of each size. Median TTFT:

| Prompt | off | on | off | Change | Text |
|---|---:|---:|---:|---:|---|
| 2.6K | `1.076 s` | `0.950 s` | `1.076 s` | `-11.7%` | `9/9` identical |
| 4K | `1.295 s` | `1.143 s` | `1.306 s` | `-12.1%` | `9/9` |
| 8K | `2.028 s` | `1.880 s` | `2.043 s` | `-7.6%` | `9/9` |
| 16K | `3.925 s` | `3.559 s` | `3.985 s` | `-10.0%` | `9/9` |
| 32K | `7.022 s` | `6.603 s` | `7.122 s` | `-6.6%` | `9/9` |

- The decode prompt set is identical on vs off (`8/8`), and decode speed is unchanged
  (`81.18` vs `81.11 tok/s`).
- The gain at 16K-32K is above the estimate (`~2%` at 32K) and was not profiled. A likely
  cause: a long prompt's decoder chunk shares its tick with other chunks, so its rows also
  lengthened the merged expert passes and the collectives the whole tick waits on.

## Measured & Not Kept: Virtual Ticks and `P5` Fused Down+Combine (`2026-12-11`, `.80` Cluster)

Both levers were built on their own branches over `P1` and A/B'd in one window with the
staircase on in every arm. Neither is merged.

### First boot refused: catalogue order

- **What happened:** both binaries refused at boot with `cuModuleGetFunction(...)` not finding a
  kernel that was in its cubin.
- **Cause:** `KernelHandles::from_plan` reads 23 handles by their position in a part's catalogue
  list (`symbol_at`), and each branch inserted its new symbol mid-list.
  - Virtual ticks put `moe_plan_wide` before `opt_moe_plan_sm121`, so the drafter's plan handle
    named `moe_plan_wide` and was looked up in a cubin that lacks it.
  - The fused combine put `opt_mma_moe_down_combine` before `moe_expert_stage_sm121`, which moved
    the `Moe` handles at positions 8, 9 and 11.
- **Fix:** append new symbols at the end of the list (`levers/pf-moe-ticks` `7782c871`,
  `levers/pf-down-combine` `39f44f19`).
- **Guard:** `the_positional_handles_name_their_kernels` (`de3d8d35`) pins every positional handle
  to its exact kernel name against the embedded released plan, so it needs no checkpoint.
  - The older check only asked that a handle be some `_sm121` catalogue symbol, so it would have
    missed the fused-combine shift.
  - With either old insert put back, the pin fails (`mtp_plan` for ticks, `mtp_down_dedup` for
    the fused combine).

### Virtual ticks: never more than one group on this cluster

- **Switch:** `prefill.virtual_ticks` / `SPARKFLASH_PREFILL_VIRTUAL_TICKS`. When unset, boot sizes
  it from the memory left free.
- **Measured at production settings** (8 lanes, `15,872 MiB` lane memory): the sizing chose
  `1` group a tick, which is the same as off.
  - The first group of 3 states of `4,096` rows took about `23.7 GB` on rank 0 (`41.3` →
    `17.6 GB` available), about `7.9 GB` a state.
  - A second group would need another `23.7 GB` past the lanes' unmapped `15.5 GB` and the
    `6 GiB` reserve. That is more than the node holds free even with no lane memory at all.
- **Verdict:** the lever cannot run here as built. Merging more chunks per routed pass would need
  a state that does not carry a full chunk's buffers.
- The A/B was cut after the off arm and the on arm's boot, because both arms ran the same
  configuration.

### `P5` fused down+combine: identical output, `1-2%` slower

- **Switch:** `prefill.moe_down_combine_fused` / `SPARKFLASH_PREFILL_MOE_DOWN_COMBINE_FUSED`.
- **Isolated kernel test:** bytes identical over 3 runs, `1-9%` faster.
- **Cluster A/B** (`39f44f19`, binary `a371a3e09648`): one binary, arms off/on/off on the private
  port, uncached prompts, three of each size. Median TTFT:

| Prompt | off | on | off | Change | Text vs first off |
|---|---:|---:|---:|---:|---|
| 2.6K | `0.949 s` | `0.949 s` | `0.949 s` | `0.0%` | `6/6` identical |
| 8K | `1.868 s` | `1.893 s` | `1.873 s` | `+1.2%` | `6/6` |
| 32K | `6.724 s` | `6.739 s` | `6.626 s` | `+1.0%` | `6/6` |
| 64K | `11.775 s` | `11.921 s` | `11.644 s` | `+1.8%` | `6/6` |
| 128K | `23.244 s` | `23.748 s` | `23.280 s` | `+2.1%` | `6/6` |

- Both off arms are faster than the on arm at every size from 8K up, so the loss is not drift.
- The decode prompt set is identical on vs off (`8/8`), and decode speed is unchanged
  (`80.42` vs `80.14 tok/s`).
- **Verdict:** not kept. The kernel's isolated gain does not survive in the serve. The cause was
  not profiled.

## Measured: `P10` Echoes, a Copied Continuation in the Drafter's Place (`2026-12-12`, `.80` Cluster)

`docs/decode-math.tex` Proposal 10 (open levers D9/D19). When a decoding sequence's last eight
tokens occurred earlier in its prompt or reply, a step may verify up to 15 of the tokens that
followed that occurrence, instead of drafting. It does so when the copy's expected tokens per
modelled ms beat the drafter's rate.

- **Switch:** `speculation.echoes` / `SPARKFLASH_SPEC_ECHOES`, off by default. Only the DSpark
  chain accepts it; other drafters refuse it at start.
- **Premise check, from token logs** (13 production replies at temperature 0):
  - Replies that quote, edit or extract from their prompt had a match on `41-96%` of positions.
    The copy continued `0.84-0.99` of the time.
  - Open-ended prompts had a match on `1-21%` of positions, and the copy continued `0-0.83` of the
    time.
- **First cluster run** (`42d89298`): only `code_edit` copied (`+33%`). The rule started from an
  estimate of `0.8`, which a drafter keeping 4-5 tokens a step always beat, so no other reply
  ever tried a copy and learnt its real rate. The estimate now starts at `0.95` (`ab391440`); one
  copy that breaks at once is enough to go back to the drafter.
- **Cluster A/B** (`ab391440`, binary `eeced6d13633`): one binary, arms off/on/off on the private
  port, temperature 0. Context-heavy replies are up to 768 tokens with the prompt cached; the
  number in brackets is tokens a step.

| Reply | off | on | off | Change vs mean off |
|---|---:|---:|---:|---:|
| `code_edit` | `122.12` (5.14) | `169.04` (10.75) | `123.65` (5.14) | `+37%` |
| `rewrite` | `108.68` (4.49) | `185.63` (12.27) | `111.84` (4.49) | `+68%` |
| `revise` | `107.77` (4.10) | `115.10` (4.81) | `108.96` (4.10) | `+6%` |
| `quote_qa` | `102.10` (4.21) | `104.01` (4.46) | `104.90` (4.21) | `0%` |
| `extract` | `120.31` (5.15) | `121.48` (5.15) | `123.89` (5.15) | `0%` |
| Context median | `108.68` | `121.48` | `111.84` | `+10%` |
| 8 open prompts, median | `78.08` | `79.96` | `80.67` | `0%` |
| 5 context replies together, mean per stream | `46.7` | `56.8` | `47.7` | `+21%` |
| 5 together, all tokens / time the last one finished | `193.83` | `192.78` | `197.89` | `-1%` |

- **Five replies together, per stream:** the replies that copy finish sooner (`code_edit` `11.5` →
  `8.0 s`, `rewrite` `15.9` → `9.7 s`, at `73.3` and `79.3 tok/s` against `49-50`). Those that
  don't copy run `0-6%` slower (`extract` `53.9`/`55.0` → `50.8`, `quote_qa` `45.3`/`46.2` →
  `44.2`), because the copy rows lengthen the shared steps. The aggregate line above is flat only
  because it divides by the time the last stream, `quote_qa`, finished, and that stream doesn't
  copy.

- **Output text:** identical to the first off arm in every arm (`8/8` open, `5/5` alone, `5/5`
  together).
- **Verdict:** kept. A large gain where the reply repeats its context, and no loss at one stream
  elsewhere. With several streams the copying streams gain and the others pay a few percent.
- **Deployed** on production `2026-12-12` (binary `eeced6d13633`, built on `levers/m7`, with
  `SPARKFLASH_SPEC_ECHOES=1`). The smoke reply (`rewrite`) ran at `184-189 tok/s` (`12.3-12.5`
  tokens a step), with text identical to the previous build's.

### Cost fixes: a short first copy, and a cap on a copy's shared rows (`41634b5c`)

Two changes to how many echo tokens a step verifies. Neither changes which tokens are emitted.

- **Short first copy:** at a match length with no copy outcome yet, a step verifies at most
  `ECHO_FIRST` (4) tokens of the echo. Whether to copy is still decided on the whole echo; once
  that match length has an outcome, the full depth applies.
- **Cap on shared rows:** in a batched step, the copying sequences' rows beyond `ECHO_FIRST` are
  trimmed, deepest first, until the step's modelled time is at most `ECHO_SHARE_GROWTH` (5%) above
  the same step with every copy held to `ECHO_FIRST` (`share::cap_rows`).
- **Cluster A/B:** arms on the private port, in this order: the fix binary with echoes off, the
  production binary (`706d815fb546`), the fix binary (`88ecbcc437d8`), then the production binary
  again. Each arm runs the same five context replies alone (mean below) and all five together
  (all tokens / wall time).

| Mode | off | before | fixed | before (again) |
|---|---:|---:|---:|---:|
| Temperature 0, alone | `112.5` | `139.0` | `137.9` | `138.9` |
| Temperature 0, together | `198.3` | `187.0` | `201.2` | `192.8` |
| Temperature 1, alone | `110.1` | `133.9` | `137.5` | `137.7` |
| Temperature 1, together | `187.6` | `186.4` | `185.1` | `182.2` |
| Temperature 1 with thinking, alone | `87.3` | `94.8` | `107.1` | `85.7` |
| Temperature 1 with thinking, together | `169.7` | `160.0` | `178.5` | `162.9` |

- **Alone:** the copying replies keep their gain (`code_edit` `169.2` vs `169.5-169.7`,
  `rewrite` `181.6` vs `186.1`). The others are unchanged.
- **Together, temperature 0:** the copying streams run at `51.4`/`58.0 tok/s`, down from
  `68.1-77.8`; the non-copying streams run at `34.2`/`52.8`/`47.0`, against `37.2`/`55.2`/`46.3`
  with echoes off. The aggregate returns to the echoes-off level.
- **Thinking rows:** these vary with the sampled text. In the fixed arm, `extract` reasoning
  quoted its prompt and ran at `164.9 tok/s`; in the other arms the same case ran at `80-123`. The
  thinking rows are not evidence for or against the fixes.
- **Output text:** at temperature 0, identical between the fixed and production binaries (`5/5`).
- **Verdict:** kept. Deployed on production `2026-12-12` (binary `88ecbcc437d8`, cubins
  unchanged, `SPARKFLASH_SPEC_ECHOES=1`), with the KV pool on rank 0.

## Measured: `P4` Index Keys Scored on the Tensor Cores (`2026-12-12`, `.80` Cluster)

`docs/decode-math.tex` Proposal 4. The decode select scored every row against every index key
with a scalar dot product over the f32 keys (`opt_select_scores_seg`). At `87K` context this cost
`2.0 ms` of a `41.7 ms` step, and it grows with the context.
`opt_mma_index_scores_cert` scores the same keys on the tensor cores instead, from a packed FP4
copy (the keys are FP4 values already, so the copy loses nothing).

- **How the copy is kept:** each lane packs its keys on first use, above a per-lane watermark of
  positions already packed. Rewinding a lane lowers the watermark. Releasing, attaching or
  importing a lane, copying a prefix, or skipping rows resets it to 0. Every forward starts at or
  above the watermark, so a packed key is never stale.
  - Packing checks that every value is exactly its code times the block scale. A block that is not
    gets the scale `0xFF`.
  - The packed copy costs `17 B` a position per owner, against `512 B` for the f32 keys. A lane
    state store does not carry it; a restored lane packs again.
- **Exact sums:** a key's 512 products are summed exactly in binary32 when its block exponents
  differ by at most 9 (exponents within `±50`).
  - This was proved by bounding the spread, and confirmed on GB10 for the bf16 and nvf4 MMA
    (`scripts/probes/gb10-hmma-exact.cu`): no misses up to spread 12.
  - Keys outside the bound get their score from the scalar kernel's own chain of operations.
- **Switches:** `diagnostics.index_mma` / `SPARKFLASH_INDEX_MMA`, on by default since the A/B
  where the indexer is the 32-head, 128-wide one with the rows select (`SPARKFLASH_INDEX_MMA=0`
  turns it off; asking for it on a run it cannot serve is refused).
  `diagnostics.index_mma_check` / `SPARKFLASH_INDEX_MMA_CHECK` also runs the scalar scorer on
  every select and compares the two on the host. Both are bit-neutral.
- **Check arm** (`0270feb9`, binary `f45c30728a9d`, echoes on): 8000 selects on every rank, across
  8K and 87K replies and five streams together. `138,655,951` scores compared, `0` differ, and `5`
  keys took the scalar chain.
- **Cluster A/B:** off/on/off on the private port, echoes on in every arm, prompts cached,
  600-token replies.

| Reply | off | on | off | Change vs mean off |
|---|---:|---:|---:|---:|
| `8K` prompt (8,339 tokens) | `83.77` | `85.22` | `83.98` | `+1.6%` |
| `87K` prompt (86,765 tokens) | `78.75` | `84.03` | `79.25` | `+6.4%` |
| Context replies, median | `120.93` | `121.50` | `120.87` | `0%` |
| 5 context replies together, aggregate | `194.70` | `193.90` | `192.51` | `0%` |

- **Output text:** identical to the first off arm in every arm and reply; tokens per step unchanged
  (`3.17` at 8K, `3.31` at 87K).
- **Verdict:** kept. Exact, and the gain grows with context, as the profile predicted.

## Measured: `P1` Expert Scale Planes as Row Records (`2026-12-12`, `.80` Cluster)

`docs/decode-math.tex` Proposal 1. The multi-row routed kernels (`opt_moe_gate_up_dedup`,
`opt_moe_down_dedup`) read one ue8m0 scale byte per 32 weights. Those bytes are about `5.9%` of an
expert's bytes, and the codes of one row rarely span more than four values.

- **Records:** at load, `opt_moe_scale_records_sm121` stores each row as its largest code and every
  code's two-bit difference from it: `41 B` for a gate or up row of 160 codes, `6 B` for a down row
  of 18 codes, instead of 160 and 18.
  - A row whose codes span more than four values, or whose largest code is `0xFF`, is marked. The
    kernels read it from the raw plane, which stays resident because the prefill and single-row
    kernels read it.
  - The same kernel then reads every code back through `opt_moe_scale_at`, the dedup kernels'
    reader, and compares it with the raw plane. The run refuses to start on any difference.
- **What it costs:** `1.20 GB` per rank for 40 layers x 384 experts x 3 matrices. Only about
  `3,000` of `96,337,920` rows per rank are marked raw.
  - The memory does not fit beside production's `15872 MiB` lane budget on the rank with the least
    free memory. That rank refused at start with the budget check's own message. Production now
    runs at `14592 MiB`, which still backs one sequence of 1,048,592 positions (`4412 MiB`).
- **Switch:** `diagnostics.moe_scale_records` / `SPARKFLASH_MOE_SCALE_RECORDS`, off by default
  because of the memory. Production turns it on. The drafter keeps its raw planes. Bit-neutral.
- **Cluster A/B** (`93368be2`, binary `29a6ee0376f9`): off/on/off on the private port, with
  production's config in every arm (echoes, the tensor-core index scorer, `14592 MiB` lanes).
  Prompts cached, 600-token replies.

| Reply | off | on | off | Change vs mean off |
|---|---:|---:|---:|---:|
| `8K` prompt (8,339 tokens) | `79.98` | `82.18` | `80.35` | `+2.6%` |
| `87K` prompt (86,765 tokens) | `79.58` | `82.32` | `79.89` | `+3.3%` |
| Context replies, median | `113.13` | `116.50` | `114.44` | `+2.4%` |
| 5 context replies together, aggregate | `182.00` | `190.60` | `181.91` | `+4.8%` |

- **Output text:** identical to the first off arm in every arm and reply; tokens per step unchanged.
- **Window-to-window drift:** the off arms here are `4-6%` below the `P4` window's on arm, the same
  build and config, hours earlier. Only the comparison inside a window counts.
- **Per kernel** (stage timing, the same 8K prompt, records off/on/off in one window,
  `/tmp/prof_20261212T073452Z` on the lead):

| Kernel, ms per step | off | on | off |
|---|---:|---:|---:|
| `opt_moe_gate_up_dedup_sm121` | `12.51` | `10.80` | `12.55` |
| `opt_moe_down_dedup_sm121` | `5.68` | `5.63` | `5.68` |
| all decode kernels | `41.35` | `39.64` | `41.41` |

  - The gate/up kernel is `13.8%` faster although scales are about `6%` of its bytes: its scale
    loads, not its byte count, were what held it back.
  - The down records gain under `1%` of their kernel and hold about `0.47 GB` of the `1.20 GB`.
    Dropping them would give back most of that memory for about `0.05 ms` a step.
- **Verdict:** kept and deployed. The gain is larger than the proposal's estimate of about 2%, for
  the reason in the per-kernel table.

## Checked Before Building: Decode-Math Proposals 3, 5 and 6 (`2026-12-12`)

### Proposal 5, the index select: survives its kill check

Stage timing with production's build and config (`levers/p1-scale-records`), one cached prompt per
context, 600-token replies (`/tmp/prof_20261212T072755Z` on the lead). The index group is every
decode kernel whose name has `index`, `select`, `topk_idx` or `idx`.

| Context | All decode kernels, ms/step | Index group, ms/step | Share |
|---|---:|---:|---:|
| `8K` | `39.64` | `0.29` | `0.7%` |
| `87K` | `40.92` | `0.92` | `2.3%` |
| `334K` | `42.45` | `2.16` | `5.1%` |

- At `334K` the group is the scorer `0.64`, `opt_select_rows` `0.54`, the table `0.45` and
  `opt_select_scores` `0.41` ms a step. At `87K` the scorer, `select_rows` and the table are
  `0.24` each.
- The kill criterion (over 2% of a step from `10^5` positions on) holds. Since the tensor-core
  scorer landed, the selection costs more than the scoring.
- **Next:** one 1024-thread block selects a whole row. With about five rows a step, most of the
  48 SMs idle (`opt_select_rows` `127 us` a call at `334K`, `61 us` at `87K`). The step to build is
  a segmented select on the rank: a top-K per segment, then a merge. It is exact by the same lemma,
  with no collective. Estimate: `0.8%` at `87K`, `1.8%` at `334K`, nothing at short contexts.

### Proposal 6: not built

It applies only while a context is under 1,025 tokens. Production contexts pass that within their
first turn, so the gain would not reach the replies that matter.

### Proposal 3, seven-bit dense planes: passes its kill check in layout B2

`scripts/probes/gb10-fp8-seven-bit.cu` on one GB10 beside idle production. One dense E4M3 decode
GEMV (10240 columns, inner 1024, 4 tokens) reads a `10.49 MB` plane from ten rotating copies, so no
launch hits L2. Synthetic codes follow the exponent histogram of `docs/decode-math.tex`: `87.89%` of
the eight-code groups are regular.

- **Layout B, dependent loads:** `7.28` bits a weight and bit-exact output, but `5.7-11.5%` slower
  than the 8-bit tiles. Each lane needed its record's flags before it could find its group.
- **Layout B2, warp-staged:**
  - Format: each 32x32 tile becomes a record of 16 flag bytes, then its 128 groups in order.
  - Read path: a warp loads its whole record coalesced into shared memory, and each lane finds its
    group from the flags' population count.
  - Result: `9.565 MB` against `10.486 MB` (`7.33` bits a weight with the directory), and none of
    the `40,960` outputs differs.
  - Rounds: `-5.33%`, `-5.29%`, `-7.62%`, `-6.90%`, `-6.42%`; the ideal is `-8.8%`.
- The kill criterion (at least 3% on the kernel) holds. The engine build is `levers/p3-seven-bit`.

## Measured & Not Kept: `P3` Seven-Bit Dense Planes and `P5` Segmented Select (`2026-12-12`, `.80` Cluster)

Both are built on `levers/p3-seven-bit` (`0252f802`, binary `1940add6c8a8`) behind switches that
default off: `diagnostics.dense_seven_bit` / `SPARKFLASH_DENSE_SEVEN_BIT` and
`diagnostics.select_segments` / `SPARKFLASH_SELECT_SEGMENTS`. Each arm used production's config
(echoes, the tensor-core index scorer, expert scale records), prompts were cached and replies were
600 tokens.

### `P3`: identical output, no faster end to end, slower per kernel

- **Copies:** after warm-up each rank builds layout-B2 records for every whole dense E4M3 decode
  plane: `183` planes, `1.236 GB` of `1.347 GB`. The build reads every group back and refuses to
  start on any difference.
- **Memory:** the copies stay resident, so production's `14592 MiB` lane budget no longer fits on
  the rank with the least free memory. That rank refused with the budget check's own message (at
  most `14274 MiB`), and the arm ran at `12288 MiB`.
- **Cluster A/B** (binary `5b2033edd587`, `/tmp/p3-go.log` on the lead):

| Reply | off | on | off |
|---|---:|---:|---:|
| `8K` prompt (8,339 tokens) | `84.08` | `84.09` | `81.09` |
| `87K` prompt (86,765 tokens) | `83.63` | `83.48` | `83.46` |
| Context replies, median | `120.66` | `120.36` | `120.59` |
| 5 context replies together, aggregate | `192.22` | `189.40` | `192.81` |

- **Output text:** identical to the first off arm in every arm and reply.
- **Per kernel** (stage timing, `334K` prompt, `/tmp/sf_d11/p5_ab_20261212T084058Z` on the lead):

| Kernel | off, ms/step | on, ms/step | us a call, off → on |
|---|---:|---:|---:|
| `opt_gemv_mma_fp8a_bf16o_m1` (+ `_p7`), planes with copies | `4.03` | `4.11` | `46.9` → `47.9` |
| the same kernel, planes without copies | `1.41` | `1.41` | `31.9` |
| `opt_gemv_mma_dual_fp8a_bf16o_m1` (+ `_p7`) | `2.20` | `2.42` | `45.9` → `50.5` |
| `opt_gemv_mma_fp8a_f32o_m1` (+ `_p7`) | `0.88` | `0.88` | `20.4` → `20.5` |

- **Why the probe's `-6%` did not carry over:** the copies save `8.6%` of the plane bytes, but the
  real decode GEMVs are not at the DRAM floor the probe was built to reach. At `46.9 us` a
  `10.5 MB`-class plane runs well under the bandwidth bound, so staging the record through shared
  memory and decoding it adds more time than the bytes save. The dual form, with two planes in
  flight per warp, pays the staging twice.
- **Verdict:** not kept. The switch stays off by default, and the copies' `1.24 GB` stays free for
  lanes.

### `P5`: identical output, `0.04 ms` a step at `334K`

- **What runs:** a row whose reach is over `12288` positions is split into `4096`-position
  segments. `opt_select_rows_seg` takes a top-K per segment, then `opt_select_rows_merge` takes the
  top-K of the candidates. Shorter rows keep `opt_select_rows`. Layer 20's candidate pass
  (mask mode 2) and the verify tree's `opt_select_rows_tab` are unchanged.
- **Device probe** (`scripts/probes/gb10-select-segments.cu`): `54` cases, `0` differing slots. A
  lone `83,500`-position row goes from `110.6` to `34.2 us`.
- **Per kernel at `334K`:** the select kernels the switch touches go from `0.263` to `0.223 ms` a
  step. That is `1.6` long rows at about `98 → 75 us`, plus `2.4` short rows unchanged. The index
  group goes from `1.435` to `1.401 ms` of `41.7 ms`.
  - In a decode step the long rows are no longer lone rows on an idle GPU. The merge's `22 us` and
    the segment launch take most of what the probe saved.
  - The tree path's `opt_select_rows_tab`, at `0.27 ms` a step, is now the larger select cost.
    Moving it too would save under `0.1 ms` (`0.2%`).
- **Cluster A/B** (binary `1940add6c8a8`, `/tmp/p5-go2.log` on the lead), with the seven-bit copies
  off in every arm:

| Reply | off | on | off |
|---|---:|---:|---:|
| `8K` prompt (8,339 tokens) | `83.23` | `83.89` | `84.12` |
| `87K` prompt (86,765 tokens) | `81.79` | `83.37` | `83.44` |
| `334K` prompt (334,439 tokens) | `79.89` | `79.87` | `79.81` |
| Context replies, median | `120.44` | `120.13` | `120.33` |
| 5 context replies together, aggregate | `192.47` | `193.08` | `192.12` |

- **Output text:** identical to the first off arm in every arm and reply, the `334K` reply included.
- **Verdict:** not kept. A `0.1%` gain at `334K` and nothing below `12288` positions does not pay
  for two more kernels on the decode path. The switch stays off by default.

### `P9`'s token-only check: not run

Its proxy needs the served tokenizer applied to replies and prompts. The lead has no tokenizer
library, and its absence was not worth an install overnight. The check stays as written in
`docs/decode-math.tex`.


## Landed: `P2` Seam Row Split (`2026-12-12`, `.80` Cluster)

Built on `levers/p2-seam-split` (`cf4a3fa9`, binary `706d815fb546`, cubins `3d747462f2bc`) behind
`diagnostics.seam_row_split` / `SPARKFLASH_SEAM_ROW_SPLIT`, default off. Production sets it.

- **What runs:** each mHC seam's stream predictor has `24` rows. With the switch on, rank `r` takes
  rows `6r` to `6r + 5` of each decode seam and computes its six dots and the stream's sum of
  squares. The eight floats ride behind the rank's rows in the exchange the seam already waits on
  (`16` bf16 values a row).
  - The post after that exchange gathers the `24` dots in rank order and runs the coefficient map
    (`or_coefficient_tail_warp`, the tail's own) in one warp a row. Then it expands the stream as
    before.
  - Every dot keeps its butterfly order, so every rank sees the full seam's sums bit for bit.
  - Prefill chunks, sequence-parallel chunks and posts that do not fold the ranks keep the whole
    seam. A split seam's mixes that reach any other path stop the run with an error.
- **Kill test** (`6` of `24` rows loaded, wrong text by design): `opt_rows_mhc_post_partials_ranks_rb2`
  went from `11.9` to `7.2 us` a call, and the seam kernels from `1.795` to `1.366 ms` a step. The
  coefficient map costs `4593` cycles (`1.90 us`) a row on one warp.
- **First boot faulted (CUDA 700) in `opt_rows_mhc_post_partials_ranks_splitin_rb2`.**
  - `compute-sanitizer` showed a 2-byte read at an address below `4 GiB`.
  - The SASS showed the cause. nvcc `13.0.88` folded `gather_all + 2 * gather_stride` into a 32-bit
    uniform `ULEA` with a zero high word when the stride was a `uint32_t` parameter, so the
    pointer's high half was dropped.
  - The stride is now a 64-bit parameter (`cf4a3fa9`); the host already passed it in a 64-bit
    cell. The rebuilt kernel forms each peer address with `LEA`/`LEA.HI.X`.
- **Per kernel** (stage timing, `334K` prompt, `/tmp/sf_d11/p2s2_ab_20261212T102100Z` on the lead):

| Kernel | off, ms/step | on, ms/step |
|---|---:|---:|
| `opt_rows_mhc_post_partials_ranks_rb2` → `_split_rb2` | `0.919` (76 calls) | `0.839` (65 calls) |
| `opt_rows_mhc_tail` → `_tail_split` | `0.776` (86 calls) | `0.545` (73 calls) |
| `opt_exchange_stage_bf16` | `2.776` | `2.977` |
| all kernels | `41.71` | `41.78` |

  - The seam saves about `0.3 ms` a step. The exchange stage, whose time includes waiting for the
    slowest rank, grows by `0.2 ms`.
  - The kernel sum hides the overlap. End to end the split is faster.
- **Cluster A/B** (same binary in every arm, production's config, `/tmp/p2s2-go.out` on the lead):

| Reply | off | on | off |
|---|---:|---:|---:|
| `8K` prompt (8,339 tokens) | `83.72` | `84.34` | `83.80` |
| `87K` prompt (86,765 tokens) | `82.90` | `83.28` | `83.09` |
| `334K` prompt (334,439 tokens) | `79.33` | `79.84` | `79.38` |
| Context replies, median | `119.10` | `120.06` | `119.94` |
| 5 context replies together, aggregate | `192.01` | `192.17` | `190.26` |

- **Output text:** identical to the first off arm in every arm and reply, the context replies
  alone and together included.
- **Verdict:** kept. It is `+0.3` to `+0.7%` on every reply, above both off arms each time, which is
  the `0.5-0.8%` the kill test and the coefficient map's cost predicted. Production runs it with
  the switch on (binary `706d815fb546`; rollback: the `P1` build, `/tmp/deploy-p1-cmds.sh`).

## The Night's Full Battery (`2026-12-12`)

The deployed tip (`44f3841b`) ran the whole workspace's tests with the forward's CUDA and RDMA
features: 217 suites passed and 9 failed.
- **The stack's own**, fixed in `e164fb1f`:
  - `P4`'s certified scorer moved the `ref_select` handle's position.
  - `P1`'s scale-records instance stated bf16 under an MxFp4 mask.
  - The baseline manifest did not name `P4`'s and `P1`'s new symbols.
  - Six rebuilt cubins were not yet in the kernel baseline. Every membar count is unchanged.
  - `P5`'s segment was a shape literal.
  - Four lever kernels are loaded by name past the lookup exemptions.
  - After the fix each of these targets passes, and clippy shows no errors.
- **Red at the stack's base as well** (m7/main `0992eaed`, the same targets rerun there):
  - `serve_http`'s 8 (the drain test among them);
  - the engine boundary's layer-17 `wo_a` delta;
  - web's three fit and HF tests;
  - the forward's source inventory. Its counts at the tip are the base's line for line.

## Landed: the Compressor Ring's Rows and Copies From the Whole History (`2026-12-22`, TP=4 Cluster)

Ten decode levers, picked from two days of served requests (11,759: agent sessions, contexts of
`570K` tokens typical, replies of 500-600). Five are on in production, one of them (5)
without a gain that can be told from noise; five are built and off.

| # | Lever | Result | Production |
|---|---|---|---|
| 1 | Compressor ring `16` → `128` rows | an `87`-row tail at `121K`: `1,050` → `255 ms` to the first token | on |
| 2 | An index of the whole history's 4-token ends, for copies | with 3, `+4 to 5%` alone | on |
| 3 | Learnt odds of a copy by match length, depth by tokens a ms | see 2 | on |
| 4 | Copies in steps of several sequences (`shared`) | `+7 to 8%` with 2, 3 or 5 together | on |
| 5 | Row price and the reply's recent token rate (`cost`) | within noise (`0 to +0.5%`) | on |
| 6 | A copy after any prefix of the draft (`splice`) | `-1 to 2%` | off |
| 7 | No draft where a copy is nearly sure (`lead`) | null | off |
| 8 | Draft and copy that agree raise each other's odds (`fuse`) | null | off |
| 9 | The path the plan leaves out, beside it in the tree (`branch`) | null | off |
| 10 | Start from what the last sequence learnt (`warm`) | null | off |

### The ring: a tail of more than 15 rows scanned the index a row at a time

`rows_seam_prepare` refuses a segment that would lap the compressor ring, and the ring held `16`
rows. A step of more than `15` rows (compress ratio 2) then took the per-row compressor and select, each row
scanning the context's index alone. In the production log (4,978 prompts with under 96 uncached
tokens) that is `7 ms` a row under `50K` tokens, `23` at `275K` and `41-48` at `550K` and up:
`57` rows at `571,859` tokens took `2,381 ms`. An agent's turn often ends in such a tail.

First token after a cached `121K` context, one binary, each arm from a fresh boot:

| Uncached rows | 16-row ring | 128-row ring |
|---:|---:|---:|
| `14` | `85 ms` | `86 ms` |
| `26` | `353 ms` | `117 ms` |
| `42` | `530 ms` | `145 ms` |
| `62` | `752 ms` | `184 ms` |
| `87` | `1,057 ms` | `255 ms` |

- **It changes a long tail's numbers.** Against the 16-row ring, `3` of `5` tails were identical and
  two differed (first logprob by `0.03` and `0.08`; one reply's text split after `16` tokens). Two
  boots of the 16-row ring were identical, so this is the ring and not noise.
- **What it changes them to is decode's own arithmetic.** Ten tails of `14-87` rows, run whole and
  run in steps of at most `15` rows (which every build has batched), gave the same `48` tokens and
  logprobs to the bit. The path that differed was the per-row one, which only these tails took. It
  computes the index query with the scalar GEMV where the batched path uses the tensor cores; that
  this is the difference was read from the code, not isolated by a run.
- Not measured: the gain at `500K` tokens and up on this build.

### Copies (`speculation.copies` / `SPARKFLASH_SPEC_COPIES`, off by default)

`on` is the index, its odds, `shared` and `cost`; `all` is every part; a comma list names parts, and
`-part` takes one off `all`. It takes the place of the suffix search and of `echoes`.

One binary, a `121K` context of source files, temperature 0 unless said, `tok/s`:

| Replies | off | on | off | Change vs mean off |
|---|---:|---:|---:|---:|
| 12 tasks alone, mean | `99.6` | `105.4` | `101.2` | `+5.0%` |
| the same at temperature 1 | `93.9` | `98.8` | `95.1` | `+4.6%` |
| 2 together, repeats | `174.1` | `185.4` | `173.1` | `+6.8%` |
| 3 together, repeats | `195.8` | `212.7` | `197.4` | `+8.2%` |
| 5 together, repeats | `227.1` | `243.6` | `227.1` | `+7.2%` |
| 5 together at temperature 1 | `226.6` | `244.8` | `225.6` | `+8.3%` |

- Alone, the gain is in replies that repeat their context: an edit `127` → `172` (`+35%`), moving a
  function `132` → `158` (`+19%`), doc comments `102` → `114`. Reasoning, review and prose move by
  `-1 to +4%`.
- The first run of a group size after a boot is slow in either arm (5 together: `201` off, `192`
  on, then `227` and `244`), so those rows leave the first pass out.
- **Output text:** identical to the first off arm in every arm, alone and together, at both
  temperatures.
- **Parts, each left out in turn** (`all` less `splice`, `104.7-105.1`): less `branch` `105.7`, less
  `lead` `105.4`, less `fuse` `105.2`, less `warm` `105.9`. None pays, so `on` leaves them out.
  Less `cost`, with 2 and 5 together: `190.2` and `245.5`, against `190.2` and `246.0` with it.
  `all` itself is `103.5`.
