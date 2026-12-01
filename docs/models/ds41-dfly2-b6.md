# DeepSeek-V4.1-Flash's DFly2 block-6 drafter (`AngelSlim/DS-V4.1-Flash-DFly2-B6`)

Status (2026-12-01): **drafts served DeepSeek at TP=4, lossless; paused on a target mismatch.**
The device body landed after this document was written (291c83fe..47b64b85,
`tp4_forward/dfly2.rs`). The release names the original DeepSeek-V4.1-Flash as its target, while
the cluster serves the post-trained `-1017`; there its first draft is accepted 61.5% of the time
(68.6% for the plan's DSpark, about 85% by the card), and it reaches 61.4 tok/s at one stream
against DSpark's 77. No engine change recovers acceptance lost to a different target. The GLM
release of the same family has its own arm on the stated stack:
[glm53-dfly2-b6.md](glm53-dfly2-b6.md).
§7-§8 below record the intake as of 2026-11-27.

Written 2026-11-27 from the release's own files and AngelSpec at `9f11dd0` (the producer).

Path abbreviations below:

- `HF/` = the release's files in the snapshot `d08e55a6` (`config.json`,
  `model.safetensors.index.json`, the four shards' headers, `LICENSE`);
- `AS/` = Tencent Hunyuan's AngelSpec at commit `9f11dd0` (the producer; hyperparameters at
  `AS/angelspec/config/dfly2_dsv41_flash_draft_config.json`).

Line numbers are those files' at those versions.

## 0. What it is, and what it is not

DFly2 is Tencent Hunyuan's block drafter for natively sparse targets: it drafts a whole block in
one parallel pass, and it keeps **no KV cache of its own**. Each of its three layers is paired
with one of the target's sparse layers and reads the KV that layer has already cached, at the
positions that layer's indexer has already selected, plus the target's near window. The read set
is a fixed 646 rows at any context length (§4), which is the paper's claim (arXiv:2611.34776) and
the reason it is worth trying on this tree: our dense-window DSpark drafter's cost grows with the
window, and a constant read set is what a 100 tok/s target needs.

Three things it is not:

- **Not a DSpark stage.** No Markov head and no confidence head (`AS/draft/dfly2.py:16-21`), so it
  proposes 5 tokens a step and reports no per-token confidence of its own. The engine's DSpark arm
  is a different block (3 stages, block 5, own 128-token window KV, Markov head).
- **Not self-contained.** The release ships **no embedding and no LM head**: both are the
  target's, passed in at serving (`AS/models/dflash.py:2144-2149, 2385-2389`;
  `HF` has no `embed_tokens.weight` and no `lm_head.weight`). It also ships no KV of its own
  to load: `wkv`/`kv_norm` are projections, not a cache.
- **Not exported by `convert_to_hf.py`.** The release's tensor names are the *target's*
  (`attn.wq_a`, `ffn.experts.e.w1`, `hc_attn_fn`) and the `architectures` entry
  `DFlyDeepseekV41DraftModel` exists nowhere in AngelSpec: the serving packer
  (`AS/tools/export_dfly_to_target.py:1-13, 59-75`) wrote it, and the class name is pinned by
  `AS/tests/test_release_config_names.py:47-56`. The producer is therefore
  `DFlashDraftModel` + `DFly2Config` (`AS/draft/dfly2.py:11-25`), i.e. the DFlash backbone with
  the two DSpark heads switched off — which is also why the config carries the plain DFlash
  features `hidden_correction` and `mtp_fusion` (`AS/draft/dflash.py:1791-1799`).

License: Apache-2.0 (`HF/LICENSE`). The weights are loaded from the user's copy; this tree
redistributes none.

## 1. Constants

From `HF/config.json` (`dfly_config` and the target's `text_config`), cross-checked against
`AS/angelspec/config/dfly2_dsv41_flash_draft_config.json`, whose numbers are identical.

| symbol | value | source |
|---|---|---|
| d (hidden) | 5120 | text_config.hidden_size, must equal the target's |
| V (vocabulary) | 129280 | text_config.vocab_size |
| D (draft layers) | 3 | text_config.num_nextn_predict_layers; the checkpoint's layer ids are exactly {0,1,2} |
| H / d_h | 64 / 512 | text_config.num_attention_heads / head_dim |
| q_lora | 1280 | text_config.q_lora_rank (wq_a [1280,5120]) |
| o_groups / o_lora | 8 / 1024 | text_config.o_groups / o_lora_rank (wo_a [8192,4096]) |
| d_ff (expert) | 2304 | text_config.moe_intermediate_size |
| routed experts / top-k | 128 / 3 | the drafter's own: 128 is the row count of ffn.gate.weight [128,5120]; 128 and top-3 are stated by AS/angelspec/config/dfly2_dsv41_flash_draft_config.json (text_config.n_routed_experts is the **target's** 384) |
| shared experts | 1, SwiGLU(5120,2304), no gate | shared_experts tensors; AS/draft/mtp.py:986-999 |
| eps | 1e-20 | text_config.rms_norm_eps |
| SwiGLU clamp | 10 | text_config.swiglu_limit; AS/draft/mtp.py:879-887 |
| W (near window) | 128 | text_config.sliding_window; the reference's own context_local_window, absent from dfly_config (§9) |
| K (selected) | 512 | dfly_config.index_topk == text_config.index_topk |
| B (block) | 6 | dfly_config.block_size; 1 anchor + 5 drafts |
| mask token | 128799 | dfly_config.mask_token_id |
| paired layers | 28, 32, 36 | dfly_config.target_kv_layers == target_index_layers |
| RoPE | theta 160000, factor 16, original 65536, beta 32/1 | dfly_config.rope; theta == text_config.compress_rope_theta |
| correction width | 5120 | dfly_config.hidden_correction.intermediate_size |
| block slots | 16 | dfly_config.attentive_correction.max_block_slots (a validated upper bound on B) |
| expert block | 32 | quantization_config.weight_block_size, scale_fmt ue8m0 |

Reading a draft layer's block: `block_size - 1` tokens per step, `index_topk + sliding_window +
block_size` = **646** keys a query (§4).

## 2. The checkpoint

8.24 GiB, 2392 tensors, every name under `model.`.

Shapes are logical: an FP4 expert is stated at its unpacked width, `[2304, 5120]`, and stored
`I8 [2304, 2560]`. The classes are the weight map's own report
(`crates/sparkflash-ops/src/dfly2.rs`), and they sum to 8,437 MiB against the four shards'
8,847,525,344 bytes, the rest being the headers.

| group | bytes | contents |
|---|---|---|
| routed experts | 6885 MiB (6480 FP4 codes + 405 E8M0 scales) | 3 layers x 128 experts x {w1 [2304,5120], w2 [5120,2304], w3 [2304,5120]} |
| attention and mHC | 739 MiB | 3 x {wq_a [1280,5120], wq_b [32768,1280], wkv [512,5120], q_norm [1280], kv_norm [512], wo_a [8192,4096], wo_b [5120,8192], attn_sink f32 [64], hc_attn/ffn_{fn f32 [24,20480], base f32 [24], scale f32 [3]}} |
| hidden_correction | 510 MiB | hidden_norm, embed_norm, gate/up [5120,10240], down [5120,5120], attention.{q_in [1280,10240], kv_in [512,10240], q_norm, kv_norm, wq_b, wo_a, wo_b, attn_sink, block_gate [64,10240], block_gate_bias [64,16], block_rel_bias [64,16], block_sink [64]} |
| shared_experts | 202 MiB | 3 x {w1 [2304,5120], w2 [5120,2304], w3 [2304,5120]} |
| mtp_fusion | 100 MiB | enorm, hnorm, eh_proj [5120,10240], gate [5120] |
| final_norm | 0.01 MiB | [5120], plus ffn_norm/attn_norm, ffn.gate.weight [128,5120], ffn.gate.bias / bias_vl f32 [128] |

Types (`AS`: the loader's casts, `AS/target_mlp_init.py:280-281` and `AS/draft/dflash.py:1027-1032`):
everything dense is bf16; the six `hc_*` per layer, `attn_sink`, `ffn.gate.bias`, the correction's
`attn_sink`/`block_sink`/`block_rel_bias`/`block_gate_bias` are f32; the experts are FP4
E2M1 packed in I8 with one F8_E8M0 scale per 32 inputs, **low nibble first**
(`AS/block_quant.py:37-43`, packing side `AS/tests/test_dflash_target_mlp_init.py:334`).

Absent, each confirmed by searching all 2392 keys: `embed_tokens.weight`, `lm_head.weight`,
`markov_head.*`, `confidence_head.*`, any `indexer.*` or `attn.compressor.*`, any
`k_cache`/`kv_cache`, `context_proj`/`context_norm`, `mtp_layers.*`, and every HF-style
`mlp.*`/`self_attn.*` name. `ffn.gate.bias_vl` is carried but has no consumer in AngelSpec
(the only reader is a test fixture, `AS/tests/test_dflash_target_mlp_init.py:352`).

## 3. One decode step

Inputs: the anchor token a, `mask_token_id` at slots 1..5, the target's embed table, the target's
final hidden at a-1 (through the target's final norm), and the paired layers' cached latents.

1. `noise = embed([a, mask x 5])`.
2. `noise[0] += mtp_fusion`: `f = eh_proj(cat([enorm(embed(a)), hnorm(target_final_norm(h_{a-1}))]))`,
   then `delta[j] = slot_gates[j] * f` with `slot_gates = [gate, 0, 0, 0, 0, 0]`, added to the
   block's **input embedding at slot 0 only** (`AS/models/dflash.py:1378-1385, 1410`;
   `AS/draft/dflash.py:1655-1670`). `gate` is a trained per-channel 5120-wide gate.
3. `h = noise` expanded to the mHC copies; `collapsed = noise` (`AS/draft/dflash.py:1869-1872`).
4. Three draft layers, each: mHC pre-mix -> `input_layernorm` of the **previous** layer's
   collapsed stream -> MLA -> mHC post -> mHC pre-mix -> `post_attention_layernorm` -> MoE ->
   mHC post; the next `collapsed` is the layer's `hc_pre(h, ffn_pre)` (`AS/draft/dflash.py:1434-1442`).
5. After layer 2: `draft_hidden = collapsed` = `hc_pre(h, ffn_pre)`, then `final_norm`
   (`AS/draft/dflash.py:1903-1909`).
6. `hidden_correction`: `h_norm = hidden_norm(h)`, `e_norm = embed_norm(e_prev)`
   (`e_prev` is the token at a+k-1 — the anchor for slot 1), `gate_in = cat([h_norm, e_norm])` =
   10240, `delta = down_proj(silu(gate_proj(gate_in)) * up_proj(gate_in))` **plus** the gated
   prefix attention (§4), returned as `h + delta` (`AS/draft/dflash.py:1568-1582`) with
   `down_proj` zero-initialised (`:1544`): a fresh drafter's correction starts at zero and is
   trained up.
7. The **target's** LM head over the 6 corrected hiddens, fp32 argmax per slot: slot k predicts
   a+k, and the served proposals are the argmaxes of slots 1..5 (`AS/models/dflash.py:2390,
   2620-2623`).

**Step 6 is sequential at serving, not parallel.** For slot k >= 2, `e_prev` is the drafter's own
proposal for slot k-1 (`AS/angelspec/attentive_correction.py:16-17`,
`AS/models/dflash.py:2086-2121`), so the correction and head run five times in a chain. That is
the drafting cost to budget: 3 block layers in parallel, then 5 x (correction + 129280-wide head).

## 4. The read set: 646 keys a query

A draft layer's attention (`AS/dsv41_mla.py:225-261`) builds its KV as
`cat([ctx_latent, block_latent])` and its per-query index list as three groups
(`AS/models/dflash.py:270-302, 1683-1699`):

- **(a) 512 selected**: the paired target layer's indexer picks, in the *global* (compressed) copy,
  valid only where `0 <= pos < anchor`;
- **(b) 128 window**: `anchor-128 .. anchor` in the *window* copy — a separate cache from (a);
- **(c) 6 block keys**: the block's own latents, at `2 * ctx_len + 0..5`.

512 + 128 + 6 = 646, padded to 704 for the tilelang kernel (`AS/tilelang_dsa.py:14`). Two details
that decide the device body:

- `causal_block: false` is **bidirectional inside the block** (`AS/models/dflash.py:299-302`): every
  slot reads all 6 block latents, later slots included. Context is still strictly before the
  anchor, and other blocks are invisible.
- K and V are the **same** 512-wide latent for every head (`AS/dsv41_mla.py:187`); the query is
  `apply_rope(wq_b(q_norm(wq_a(x))))` and the output takes an **inverse** RoPE on the last 64
  channels before `wo_a`/`wo_b` (`AS/dsv41_mla.py:152-156`). The learned `attn_sink` [64] enters
  as an extra logit with value 0, which is `out *= sigmoid(lse - sink)` (`AS/latent_attention.py:51-86`).

The correction's attention (`AS/models/dflash.py:1776-1782`,
`AS/dsv41_attentive_correction.py:82-105`) is two reads in one output: the source layer's list
(`source_layer: -1` = the last draft layer = target layer 36) with the block keys stripped, plus a
**gated** block read that *is* causal inside the block — `logits = q.kv/512^.5 +
block_rel_bias[:, q-k]`, masked where `q < k`, then `logaddexp` with `block_sink`,
`gate = tanh(block_gate([h_norm;e_norm]) + block_gate_bias)`, `read = sum exp(logits-total) * keys`,
scaled by `gate` (zero-initialised, `:70-75`). Then `read = where(alive, ctx_read, 0) + block_read`.

## 5. What the target has to hand out, and what this tree already has

The drafter is a *reader*: it never writes the target's caches, and it has none of its own.

| what a draft layer reads | where the target keeps it | this tree |
|---|---|---|
| 128 window latents of layer L | one 128-row window KV per layer | **has**: `LanePointers::kv_ring` per lane (`lanes.rs:122`), `WindowRingLayout` (`tp4_forward.rs:11724`), E4M3 codes + one E8M0 scale per 32 (`kv_path_ref.rs:23-52`) |
| 512 selected latents of layer L | layer L's compressed store: the newest KV-source layer at or below L, which is layer 20 for 28/32/36 | **has**: `LanePointers::store_codes`/`store_scales` (`lanes.rs:125-126`), FP4 E2M1 + E4M3 scales per 16 (`compressed_cache_ref.rs:17-57`), one contiguous run an owner (`lanes.rs:405-414`), appended by the seam (`tp4_forward.rs:14896-14972`) |
| layer L's **selection** (which 512 positions) | a per-step scratch: `RowsBuffers::selected` (`rows.rs:246`), overwritten by *every* index-source layer's select (`rows.rs:4179-4202`); only the last layer's count survives (`rows.rs:4204`) | **does not have**: no per-layer ring, nothing saved across steps |
| the target's final hidden at a-1 | `rows.b.stream` (f32, `[rows][hc_mult][dim]`) plus the head's fold/norm | **has**: DSpark and the stated MTP both read it (`draft.rs:959`, `stated_draft.rs:1038`-1045) |
| the embed table | the tail's | **has**: `resolve_embed_table` / `replicate_embedding` |
| the LM head | the tail's | **has**: `TailStage`, already used by the GLM MTP drafter |

So the honest gap is **one buffer**: the per-layer selection ids. The window and the compressed
store are already resident, laid out per lane and per owner; a draft layer's read is the same
`[window ; selected]` pair the target's own attention reads (`rows_attn`/`opt_rows_attn`
already run "grid heads x rows" over multi-row operands, `kernels/opt_rows_sm121.cu`).

## 6. A fidelity question this tree must answer before trusting acceptance

The reference records the target's latent as **e4m3 on 448 channels** plus the rope channels
(`AS/dsv41_target.py:259-267`). This tree's target cache is **FP4** for the compressed store and
**E4M3** for the window. A drafter reading a more quantised cache than it was trained to read can
still only propose tokens — the target verifies every draft, so output cannot be corrupted — but
acceptance is exactly what we are measuring, and a drop here would be invisible except as "DFly2
is not faster". Capture the reference's own draft on the same prompt (§8, stage 7) and compare
acceptance, not just drafts.

## 7. What landed today

`crates/sparkflash-model/src/dfly2.rs` (host only, no device, no cuda feature):

- parses `config.json` into [`Dfly2Config`] and the target geometry into [`Dfly2Target`];
- refuses by name what this arm does not run: another architecture class, `causal_block`,
  a dense dtype other than bf16, `mtp_fusion` other than slot0, a block mode other than gated
  `hidden_embed` keys, a correction source other than the last draft layer, a block size
  outside 2..=8, a paired layer that is not a ratio-1 index source, an `index_topk` that is not
  the target's, a rope base that is not the target's, a mask token outside the vocabulary;
- [`Dfly2Config::check_target`] refuses a drafter paired with a different target (width,
  vocabulary, layer count, MLA geometry, window, top-k, or a paired layer whose role differs);
- [`Dfly2Config::unsourced`] names the two facts the release does **not** state — the drafter's
  routed-expert count and top-k — instead of reading the target's 384/top-6, with the training
  config's 128/top-3 as the citation a layout must carry;
- 9 unit tests over a synthetic document of the release's shape, including the mutation tests
  `a_block_the_arm_does_not_run_is_refused` and `a_pairing_that_is_not_a_ratio_one_index_source_is_refused`.
- the **weight map** (`crates/sparkflash-ops/src/dfly2.rs`, with the release's `config.json`
  vendored at `models/configs/dfly2_dsv41_flash.hf.json`): every tensor the release stores, by
  name, dtype and logical shape, with the container's packed-FP4 spelling, a per-group byte
  total, and `audit` against a directory's index. Against the real snapshot it is clean: 2,392 of
  2,392 tensors, 8,437 MiB. It earned that run: the audit caught two shapes a paper-level reading
  gets wrong — the correction's `block_gate_bias`/`block_rel_bias` are `[64, 16]`, the validated
  `max_block_slots` and not the block's 6 rows, and `hc_*_scale` is `[3]`, three mix groups and
  not `hc_mult`.

Verified on the aarch64 build host: `cargo test -p sparkflash-model --lib dfly2` (8 passed) and
`cargo clippy -p sparkflash-model --lib --tests` with no warning from this file.

Two traps are closed with it, both of which would have produced a wrong *measurement* rather
than a wrong output:

- **The reader** (`Architecture::from_value_with_coverage_and_tensor_names`) now names a
  drafter-only checkpoint before it tries to describe it. Without that, `sparkflash onboard`
  read the copied `text_config` as a 40-layer backbone and failed on a fact this drafter has no
  reason to state (§9.2): an error about the target's layout, for a file that is not the target.
- **The plan's own drafter wins.** Selection (`tp4_forward.rs:18691`) prefers the plan's DSpark
  whenever `plan::dspark_block_size() > 0`, which the released DeepSeek plan always declares. So
  `SPARKFLASH_DRAFTER` naming this directory would have been **ignored**: the run would have
  drafted with DSpark while the caller believed it was measuring DFly2. It is now refused, and
  the refusal carries the directory's own geometry:

  ```
  speculation.drafter names <snapshot>, but this release's plan drafts with its own DSpark
  block (block 5, which wins the choice); it is a DFly2 drafter for a 40-layer target with 3
  layers drafting blocks of 6 (5 drafts), and this tree has no body to run it. Unset
  SPARKFLASH_DRAFTER to draft with DSpark.
  ```

## 8. What is missing, in the onboarding stages' order

**Stage 2 (layout) — not needed, and that is the point.** A drafter is a side-loaded artifact.
DFlash 2 is one today: `speculation.drafter` names a directory, `GpuDflash2::load` reads it, and
the target's layout is untouched. DFly2 takes the same route, so the released DeepSeek plan, its
layout, its baseline manifest and the DeepSeek guard stay byte-identical whether or not a drafter
is named. (An earlier revision of this note called this a layout problem — a draft-only
checkpoint that no layout could describe. That reading was wrong: the file is not a model, which
is exactly why the reader refuses it, and the drafter never goes through a layout at all.)

**Stage 1 (intake) — landed.** The weight map (§7) addresses every tensor, so the arithmetic has
no unnamed input left.

**Stage 3/4 (kernels) — the drafter's own bodies, in its own ops module.** No new `Part` and no
position in `parts.rs`: DFlash 2 sets the precedent (`kernels/dflash2_sm121.cu` plus its own
loader in `sparkflash-ops/src/dflash.rs`), and `mtp_fusion`/`hidden_correction` are the drafter's
modules, not plan parts. What is needed: MLA over `[646 cached rows ; 6 block rows]` with the
block appendix bidirectional, the mHC mixes at `hc_mult 4` (the target's own shapes), a
128-expert FP4 MoE at top-3 with sqrtsoftplus routing and the 1.5 scale, the gated causal prefix
attention, and the correction's SwiGLU.

**Stage 5 (target port).** A `DraftState::Dfly2` arm beside `DraftState::DSpark`
(`draft.rs:183`, with `DraftState::open` / `open_stated` as the two entry points today), the
seven methods `DraftState` forwards (`draft.rs:684-698, 930-1418`), its own per-lane scratch, and
the selection rings of §5. It cannot be a `StatedDraftKind` variant: that enum belongs to the
stated stack, and the released DeepSeek plan is not one (`plan::stated_stack()` is false for a
release). Selection then reads: on the released plan, a DFly2 directory wins over DSpark, which
is the branch §7's refusal stands in front of today.

**Stage 7 (numerics).** Capture the reference's drafts for a fixed prompt set (§10) and compare
ids and probabilities before acceptance is quoted.

**Stage 8 (serve).** The refusal of `speculation.drafter` beside a released DSpark plan has
landed (§7). What is still missing is the arm itself: `StatedDraftKind` has no DFly2 variant,
and the released DeepSeek plan is not a stated stack, so the arm also needs a place beside
`DraftState::DSpark` rather than beside `DraftState::Stated`.

**Stage 10 (DeepSeek guard).** The conformance profile `ArmProfile::new("DeepSeek", ...)`
`drafting(5, DraftBudget::OnePass(VERIFY_ROWS))` (`serve/device.rs:2163-2185`) hardcodes a
block of 5; DFly2's block is 6 (5 drafts), so the profile's depth follows `set_stated_draft_block`.
`DraftedEqualsPlain` must hold with the new arm before any speed number is quoted.

## 9. Open questions, with the evidence that settles them

1. **`context_local_window` is missing from `dfly_config`.** The training config, the target's
   `sliding_window` (128, also a hard cap in `AS/dsv41_target.py:170-179`) and the release
   README's "646 keys" all say 128; take it as 128 and note it (done in §1).
2. **The scan refuses the checkpoint, and the first refusal is the whole stage-2 problem.**
   `sparkflash onboard AngelSlim/DS-V4.1-Flash-DFly2-B6` (on the build host, over the Hub cache)
   answers:

   Before §7's reader change it answered with the *target's* layout resolving vars:

   ```
   unsupported configuration: layout deepseek-v41-flash: var markov_rank needs
   text_config.dspark_markov_rank, but the checkpoint does not state it
   ```

   Now it answers:

   ```
   unsupported configuration: DFlyDeepseekV41DraftModel is a DFly2 drafter for a 40-layer
   target: 3 draft layers drafting blocks of 6 (5 drafts); a drafter is not a servable
   checkpoint, and no layout describes a drafter-only checkpoint yet
   (docs/models/ds41-dfly2-b6.md)
   ```

   Either way the substance is the same: the match sends this checkpoint to the *target's* layout
   because the release copies the target's `model_type` and `text_config`; the layout then reads
   40 backbone layers that are not in the file (3 are) and asks for the one DSpark fact the file
   cannot have (the Markov rank — the head whose absence makes it DFly2). Naming the document as
   a drafter is the right answer and the end of it: it is not a model, and a drafter never needs
   a layout.
3. **Which layers are the window owners** for 28/32/36: the target's window cache is per layer
   (`01-csa2-attention.md:16, 101-103`) while the compressed store is shared, so the window read
   is the paired layer's *own* ring and the selected read is layer 20's store. Confirm against the
   reference's `context_latents` pair (`AS/dsv41_target.py:639-650, 720-767`).

## 10. Sources

- Release: https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6 (snapshot `d08e55a6`,
  Apache-2.0, tags `arxiv:2611.34776`).
- Paper: "DFly2: Turbocharging Long-Context Speculative Decoding by Sharing the Target's
  Sparsity", arXiv:2611.34776.
- Producer: https://github.com/Tencent/AngelSpec at `9f11dd0` — `angelspec/draft/dfly2.py`,
  `angelspec/draft/dflash.py`, `angelspec/draft/dspark.py`, `angelspec/dsv41_mla.py`,
  `angelspec/dsv41_attentive_correction.py`, `angelspec/models/dflash.py`,
  `angelspec/tools/export_dfly_to_target.py`,
  `angelspec/config/dfly2_dsv41_flash_draft_config.json`.
- Target: [01-csa2-attention.md](../architecture/01-csa2-attention.md) (the compressed store, the
  ratio-1 Reindex layers, the window), [05-dspark.md](../architecture/05-dspark.md) (the drafter
  this one would replace).
