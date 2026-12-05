# GLM-5.3-Flash's DFly2 block-6 drafter (`AngelSlim/GLM-5.3-Flash-DFly2-B6`)

Status: **drafts served GLM-5.3-Flash at TP=4, lossless; below the DFlash 2 bar (§6-§7).**
Written 2026-12-01 from the release's own files (snapshot `d714f8ed`) and AngelSpec at `9f11dd0`
(the producer). The arm is `crates/sparkflash-deepseek-forward/src/tp4_forward/stated_dfly2.rs`;
the document parser and its refusals are `StatedDfly2Config` in `crates/sparkflash-model/src/dfly2.rs`.
The DeepSeek release of the same family is [ds41-dfly2-b6.md](ds41-dfly2-b6.md).

Path abbreviations: `HF/` = the release's files; `AS/` = AngelSpec at `9f11dd0`.

## 0. What it is

DFly2 is Tencent Hunyuan's block drafter for natively sparse targets. Each of its three layers is
paired with one of the target's DeepSeek Sparse Attention layers and reads **that layer's own KV
cache at the positions that layer's indexer already picked** for the row before the anchor (KV and
index sharing): the drafter keeps no KV cache of its own and runs no indexer. A block is the
anchor and five mask slots; the block's first slot also takes an MTP-style fusion of the anchor's
embedding and the target's last hidden, and a correction stage refines the five drafts slot by
slot. The release ships no embedding and no LM head: both are the target's.

License: Apache-2.0. The weights are loaded from the user's copy; this tree redistributes none
(NOTICE §11).

## 1. Constants

From `HF/config.json` (top level: the drafter's layers; `dflash_config`: the drafting facts).
`StatedDfly2Config` refuses, by name, a release whose numbers differ from the ones the arm runs by.

| symbol | value | |
|---|---|---|
| hidden / vocabulary | 4096 / 154880 | the target's |
| draft layers | 3, paired with target layers 35, 39, 43 | `target_kv_layers`; GLM's DSA layers are 3, 7, ..., 43 (`layer_types`) |
| heads, q_lora, latent, nope, value | 64, 1536, 512, 256, 256; no rope | GLM's absorbed MLA; scale 1/16 |
| experts | 128 routed, top-3, sigmoid noaux, route scale 2.5, one shared | `swiglu_limit` 10 on routed and shared (`shared_expert_swiglu_clamp`) |
| mHC | 4 copies, 20 Sinkhorn iterations, eps 1e-6 | the drafter's own `hc_{attn,ffn}_{fn,scale,base}` |
| norm eps | 1e-5 | DFlashRMSNorm (normalise in f32, round, times the BF16 weight) |
| block | 6 (anchor + 5 drafts), mask id 154821, causal | |
| context read | the paired layer's top-2048 selection (kpool 4, tail kept) at the anchor's previous row | `target_index_topk` 2048 |
| fusion | `slot0` | |
| correction | SwiGLU 4096 + attentive (source layer -1 = target 43, gated block read, `block_kv_in` hidden_embed) | `dflash_config.hidden_correction` |

## 2. The checkpoint and the form it runs in

20 GB of BF16 in four shards, every name under `model.`. The release ships **BF16 only**; a BF16
copy does not fit beside the served target, so the arm quantises at load to the target's own FP8
form:

- routed and shared experts, attention, correction and fusion projections: **E4M3 over
  128 x 128 tiles with f32 scales `amax * (1/448)`** (the rule D-numbered for GLM's own tiles);
- kept BF16 as released: the router, the correction's `block_gate`, the fusion's `gate` vector and
  every norm; the mHC `fn` projections are narrowed from F32 to BF16 (the target's form);
- widened to f32: the noaux bias, `block_gate_bias`, `block_rel_bias`, `block_sink`;
- `kv_b` (layers and correction) goes into the absorbed attention's f32 layout.

2574 MiB resident a rank at TP=4. Keeping the attention, correction and fusion matrices BF16 as
released (2754 MiB a rank, experts still E4M3) was measured at fixed depth 5 on the bench of §6:
the same tokens a step on every prompt (1.980 / 1.980, 2.116 / 2.116, 3.200 / 3.226, 2.703 /
2.632, 2.733 / 2.714, 2.347 / 2.375 for E4M3 / BF16) and 1.2 ms a step slower drafting, so the
arm quantises them.

## 3. One block

1. `noise = embed([a, mask x 5])`; slot 0 adds `gate * eh_proj([enorm(embed(a)); hnorm(h)])`,
   `h` the target's final-normed hidden at `a - 1` (the target's own head fold).
2. Three layers on the mHC streams, staggered as `AS/draft/dflash.py:1434-1442`: the attention
   reads `hc_pre(streams, previous ffn_pre)` (copy 0 at the first layer), the MoE reads
   `hc_pre(streams after attention, attn_pre)`. Each layer's attention writes the block's latents
   into its paired target layer's cache at the block's positions (at and past the anchor, which
   the verify rewrites) and reads the selection plus the block's own positions up to each row's.
3. `final_norm(hc_pre(streams, last ffn_pre))`, then the uncorrected head's picks start the
   correction.
4. The correction: `[hidden_norm(h); embed_norm(embed(prev))]` through a SwiGLU and an absorbed
   attention over target layer 43's cache at the same selection, joined by a gated causal read of
   the block's own `kv_in` latents (sink, relative bias, `tanh` gate). Served, it is a sequential
   chain (slot k's `prev` is slot k-1's pick); the arm runs it as a Jacobi iteration over the
   block, which reaches the same chain: a pass that left the first i drafts unchanged makes the
   first i + 1 exact.
5. The target's LM head (an E4M3 copy, a scale a row) over the corrected rows.

## 4. Fidelity

A diagnostic dump of three served blocks, rerun through a torch port of AngelSpec's forward in
BF16 (2026-12-01): every stage tracks the reference at cosine 0.995-0.999, about the 3-5 %
relative error E4M3 weights and the target's E4M3 latent cache predict; occasional rows step to
0.97-0.99 at a layer where noise flips a routed expert. The first correction pass's picks matched
the reference on all fifteen drafts. No structural difference was found.

## 5. Switches

| switch | effect |
|---|---|
| `SPARKFLASH_DRAFTER=<dir>` | a directory whose `config.json` names `DFlyGlm53DraftModel` loads this arm |
| `SPARKFLASH_DRAFT_POLICY` / `SPARKFLASH_DSPARK_K` | the shared speculator's depth policy (`adaptive` by default) and fixed depth |
| `SPARKFLASH_SPEC_TRACE=1` | a request's steps, tokens a step, draft and verify time, and acceptance by depth |

## 6. Measurements

Four Sparks, converted ranks, greedy, the six-prompt bench (400 tokens, reasoning on), mean of the
per-prompt medians; every drafted run's output hashes equal the plain run's.

| arm | c1 tok/s | c4 aggregate |
|---|---:|---:|
| plain | 29.02 | |
| DFlash 2, adaptive (the bar) | 45.1 | 55.4 / 56.4 |
| DFly2 E4M3, adaptive | 39.76 | 48.3 / 48.9 |
| DFly2 E4M3, fixed depth 5 | 31.54 | |
| DFly2 E4M3, fixed depth 3 | 36.38 | |

At fixed depth 5 the acceptance of each draft given the ones before it is flat, 50-70% at every
depth (the spec trace's `taken by depth`), about 2.5 tokens a verify step against 3.2 for DFlash 2
at its depth 7.

**The card's setting.** Fourteen short questions rendered with an empty reasoning block
(`<|assistant|><think></think>`, thinking disabled) through `/v1/completions`, greedy, fixed
depth 5 for both drafters, up to 512 tokens; both drafters' outputs hash equal. τ counts the bonus
token, as the card's does.

| set | DFly2 τ | DFlash 2 τ | DFly2 tok/s | DFlash 2 tok/s |
|---|---:|---:|---:|---:|
| six GSM8K-style word problems | 3.95 | 4.52 | 49.3 | 57.5 |
| four HumanEval-style functions | 4.00 | 4.78 | 49.2 | 60.5 |
| four MT-Bench-style chat prompts | 2.38 | 2.51 | 29.8 | 32.2 |

The card gives 4.53 (GSM8K), 4.36 (HumanEval) and 2.96 (MT-Bench) at T = 0 on BF16 vLLM: the
served arm is 10-20% short of it, on its own questions and an E4M3 target, and DFlash 2 out-accepts
it on every set.

**Long prompts.** 32k tokens of this tree's sorted Rust sources from their start and 100k from a
million tokens in (no shared prefix, so each prefills cold), "explain what this code does",
reasoning on, 400 tokens, adaptive depth, one request at a time; every arm's outputs hash equal.

| arm | 32k tok/s | tokens a step | draft / verify ms | 100k tok/s | tokens a step | draft / verify ms |
|---|---:|---:|---:|---:|---:|---:|
| plain | 27.27 | 1 | | 25.94 | 1 | |
| DFly2 | 41.09 | 2.96 | 8.53 / 63.39 | 35.26 | 2.67 | 8.56 / 66.32 |
| DFlash 2 | 40.38 | 3.10 | 6.31 / 70.98 | 37.81 | 3.02 | 6.26 / 73.83 |

At 32k the two tie (DFly2's acceptance by depth rises to 79-82% on this text); at 100k DFlash 2
leads by 7%. DFly2's fixed read keeps its draft cost flat with context, as designed, but DFlash 2's
is lower at both lengths.

**Retest after the decoder-skip fix (183366f2, at b0126295).** GLM's prompts never took the
decoder skip: its ledger already read "every prompt row runs the decoder layers" (the Kimi Delta
Attention block 22 sits among them) in the windows above. The rerun of every arm reproduced them:
the same output hashes on every prompt, the 32k and 100k first tokens within noise (20.5 s,
73.7 s plain), c1 28.87 plain / 45.03 DFlash 2 / 39.60 DFly2, c4 54.75-55.35 against 47.35-47.94,
long 40.31 / 37.76 against 40.84 / 36.21 tok/s, and the card setting's τ identical to the third
decimal.

## 7. Verdict

The bar was DFlash 2's 45.1 tok/s at one stream and about 56 aggregate at four. DFly2 does not reach
the one-stream bar, and engine work cannot get it there. Its draft is about 12% of a step (6.5-7 ms
against 50-53 ms of verify), so free drafting would put the bench at about 45 tok/s, a tie at best.
Drafting cannot be free: the three MoE layers and the head take about 5 ms before the first pass's
read. The gap is acceptance. DFlash 2 out-accepts DFly2 with reasoning on, with reasoning off (the
card's own setting), and at 100k.

At four lanes the draft is about 23% of a step (four blocks drafted one after another, 31-36 ms of
about 145 ms). Drafting the lanes' blocks in one pass, with a head that reads its weights once for
twenty rows, would lift the aggregate to about 57, just past 56. That is not built, since the
one-stream bar fails regardless.

The arm stays opt-in (`SPARKFLASH_DRAFTER`), lossless, and refuses a release whose numbers differ
from the ones above. What would change the verdict: a release distilled on GLM-5.3-Flash's own
reasoning, or a workload where DFlash 2's acceptance falls further than DFly2's. The 32k-100k pair
did not show one.
