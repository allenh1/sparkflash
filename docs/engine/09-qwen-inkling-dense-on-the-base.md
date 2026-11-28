# Milestone 5: Qwen, Inkling and dense run on the base, and their crates are deleted

Status: **planned**, 2026-11-28. This is the breakdown of milestone 5 of
[05-runtime-models.md](05-runtime-models.md) (section 6, item 5: "Qwen, Inkling, dense, one at a
time, each with its own bit change and A/B"). Dory is not part of it (doc 05 decision 6). It
follows [milestone 4](08-glm-on-the-base.md), which moved GLM-5.3-Flash onto DeepSeek's forward and
deleted its crate; the shape of each move here is that one's, and its lessons are written into the
order below.

The decisions in section 1 were taken without the owner, who asked for the milestone to proceed
overnight (2026-11-28). Each is recorded as the decision it is, with its reason, so the owner can
overrule any of them; none of them is a bit change that ships unreviewed, because every bit change
still lands as a registered numerics version held by a bar written before the run.

Line numbers are the tree's at `m3/finish` `560e10a5`.

## 0. What moves

| Model | Crate | Lines | Releases | Served today |
|---|---|---|---|---|
| Qwen | `sparkflash-model-qwen4-exp` | 32,427 | Qwen3.8-Flash-Next NVFP4, Qwen3.8 FP8, Qwen3.6-35B-A3B FP8 | TP 1/2/4 (3.6: TP 1, dynamic arm) |
| Inkling | `sparkflash-model-inkling2` | 29,761 | Inkling-2-Small (NVFP4 0-39, MXFP8 40-47, vision) | TP 4, four fused lanes |
| Dense | `sparkflash-model-dense` | 6,896 | every grouped-query decoder no pack transcribes | TP 1, TP 4 (step 24) |

A move is the same four things as GLM's (doc 05 section 5.2): the model's description runs on the
base; every operation the base has uses the base's body; the model's own parts come across as
shared part kinds; the crate is deleted. Qwen moves first, because it supplies most of what
Inkling's move reuses (section 4); dense moves last, because by then it has nothing of its own.

## 1. Decisions taken for this milestone (D127-D131)

They are recorded in `docs/DECISIONS.md`.

* **D127. NVFP4 and FP8 activations follow the release's recipe.** Qwen3.8-Flash-Next NVFP4 is a
  ModelOpt W4A4 export: its activations are FP4 under the static global `input_scale`, and its
  FP8 releases quantize activations dynamically per 128. The crate runs W4A16 and W8A16 with f32
  activations (`device.rs:47-52`, `qwen4_exp_sm121.cu:936-940`) and ignores the quantizer keys
  (`models/layouts/qwen38.toml:105-125`). D124 says a model computes in its producer's types; GLM
  took the same step for FP8 (`amax * (1/448)` on device, `0601a1a7`). So the base reads the
  quantizer keys as values and applies them: W4A4 with `input_scale` for NVFP4, the base's
  `Fp8Per128` for FP8. Inkling likewise takes its release's four-over-six NVFP4 activations on
  layers 0-39 and MXFP8 on 40-47. The step is part of each model's one bit change and is held by
  the producer comparison of section 5; if the producer comparison shows the recipe further from
  the producer than the crate's wide activations, the bar records the miss and the owner decides,
  as D126 did. The opt-out is a profile value (`numerics.activations = "wide"`), refused by name on
  any model whose release has no quantizer.
* **D128. Streams, module outputs and the TP wire are BF16 where the producer is BF16.** Both
  producers are BF16 (`torch_dtype`); f32 stays where the producer casts (norm statistics,
  softmax, router logits, recurrent state, the indexer's scores, Inkling's block-residual softmax
  and queries), each cited to the producer's line as doc 08 V1 did for GLM. The crate's f32 wire
  (`sparkflash_ops::tp::RowSums`, `Wire::F32`) retires with it; the rank sum takes the base's BF16
  wire and the RDMA exchange.
* **D129. A sharded group drafts with the MTP stack held whole on every rank.** The crate refuses
  MTP on a sharded rank ("a sharded rank has no MTP", `tp.rs`); the base already holds GLM's MTP
  stack whole on every rank (doc 08 D1). Qwen's MTP runs the same way at TP 2 and 4. Which drafter
  is the default at each world (MTP or DFlash 2) is measured, and the faster one wins.
* **D130. Qwen3.6 moves in this milestone.** It is a config branch of the same crate (plain
  residual, full attention, no PLE, no QSA); the crate cannot be deleted while it needs it, and doc
  08's rule is that a milestone takes all its pieces at once. Its hyper part is the degenerate
  one-stream case, not a branch (H2).
* **D131. Inkling stays on the intermediate expert split.** D122 is served and approved; the base's
  expert split is the same rule. The `rows` split is not carried over.

## 2. Rules that bind

The rules of doc 08 section 2 hold unchanged. In short:

1. **Nothing changes for the released DeepSeek.** Every step is checked by `open-manifest-ab.py`
   against the pre-milestone build on the released cubins, and by the bit record tool. A step that
   cannot be made free for DeepSeek is reverted, measured and brought to the owner (doc 08 section
   7). GLM's version 4 bits are held the same way.
2. **The model keeps its own architecture and its producer's types** (D124). Qwen keeps its
   low-rank hyper mixer (no mHC in its place), Inkling its block residual, relative attention and
   short convolutions. A reorder onto a shared body is allowed (D125) and is part of the one bit
   change.
3. **The faster body wins.** Where the crate and the base both have a body for an operation, both
   are measured at the model's shapes and the faster becomes the shared one; the other is deleted.
4. **Reuse and centralize.** A shared body grows an argument; it is not copied. No model name in a
   kernel file, symbol or image (`one_stack` counts the `q4e_`/`q4p_` prefixes from R4 on).
5. **No model moves another's bits.** Every shared-body change runs the bit records of every model
   that uses the body.
6. **A model fact in Rust is a bug.** Every fact the move needs comes from the layout or the
   release's config; every refusal names its fact and its opt-out.
7. **One bit change a model,** registered as a numerics version, with the bar written before the
   run (section 5). Until that step, every stage lands at the crate's bits within the seam tie band,
   which keeps wiring bugs apart from the arithmetic move.

## 3. Qwen

The crate's parts, their base status and the gaps are surveyed part by part (the survey is in the
milestone's working notes; its findings are folded in here). Summary: the base already has GQA
(ungated), GDN (whole, not split), the softmax router, the shared-gated combine, the NVFP4-Qwen and
FP8 tiled bodies, DFlash 2 and the runtime. It lacks the low-rank hyper mixer, PLE, the GDN head
split, gated and partially rotated GQA in the stated walk, QSA feeding GQA, the NVFP4 activation
quantizer and the layout's stated facts.

### V. Values and description

* **V1.** `[[stacks.language.parts]]` stated facts for `qwen38`, `qwen38-fp8` and `qwen36`, on the
  model of `glm5-next.toml:219-300`: norm forms (zero-centred, plain for the GDN gated norm), the
  hyper form (low rank, streams 4, rank 320; streams 1 for 3.6), GQA (gated, rotary fraction 0.25,
  mRoPE sections, theta), the QSA pool form, the GDN state type, the router rule (softmax,
  renormalized, zero bias), the shared gate, and the activation recipe per format (D127).
* **V2.** `GqaGeometry` (`sparkflash-model-deepseek-v41/src/config.rs:200-226`) gains `gated`,
  `rotary_fraction` and `zero_centred`, read from the layout; DeepSeek's and GLM's plans stay
  byte-identical.
* **V3.** The quantizer keys are read as values (D127).
* Done when the base's plan for the three releases builds from the layouts alone, the stated facts
  round-trip in an `engine_plan` test, and DeepSeek's and GLM's plans are unchanged.
* **Status (2026-11-28).** V1 and V3 are in the layouts. Each fact is cited to the producer's
  lines (`transformers` `qwen4_exp` for 3.8, `qwen3_5_moe` for 3.6): the norms, the low-rank
  hyper (3.8), gated GQA, the QSA pool (3.8), the GDN types, the router with its shared gate, and
  `quantize` per release. The NVFP4 release's activation recipe is read from
  `config_groups.group_0.input_activations` as values, and a document without it is refused by
  key. The FP8 releases read `activation_scheme`. V2 gives `GqaGeometry` `gated`, `zero_centred`
  and `mrope_section` (absent from serialization when off, so DeepSeek's and GLM's plans are
  untouched; neither release has a GQA layer). The base's grouped bodies refuse all three by
  name until Q1 builds them. The device walk refuses every stated Qwen form it does not run, by
  fact name. Only the three Qwen parse digests moved; with the new facts removed, each hashes to
  its earlier pin. Five readings were made along the way:
  * The rotary stays a count of rotated floats (64 of 256 for both releases), not a fraction:
    the parser already resolves `partial_rotary_factor` into it.
  * Qwen3.8's GDN output norm gates through `output_gate_type`, sigmoid (`modeling_qwen4_exp.py`
    517-518), not `hidden_act`. The parser reads it; Qwen3.6 has no such key and gates through
    silu.
  * The MTP experts are `FP8_PB_WO`, weight-only, so the draft's expert inputs stay BF16 (D127
    does not reach them).
  * The family rule in `Architecture::zero_centered_norms` stays until the BF16 checkpoints have
    layouts (N1). Today they match none, so reading only the fact would silently go plain.
  * Qwen's GQA layers do not yet count as the "foreign" GQA of `facts.rs`, whose `gqa_*` facts
    describe GQA blocks inside an MLA stack. Where a GQA-plus-GDN hybrid keeps its geometry is
    Q1's to decide, together with the stack-wide facts that read the same layers.

### R. Renames (first, pure)

* **R1.** `Image::Qwen4{Exp,Attn,Moe,Prefill,Scan}` and the `q4e_`/`q4p_` symbols take role names
  (`gqa_`, `gdn_scan_`, `router_softmax`, `hyper_lowrank_`, ...).
* **R2.** The 23 qwen-named instances in `kernels/instances.toml` and the routed-format names take
  format names (`nvfp4-qwen` becomes the format's own name, e.g. `nvfp4-g16-wide`).
* **R3.** The `SPARKFLASH_QWEN4_*_CUBIN` build paths are renamed with the images.
* **R4.** `one_stack.rs` counts the abbreviation prefixes; `MODEL_NAMED_KERNELS` qwen goes to 0.
* Done when every model's bit record is unchanged (a rename moves no bits) and the cubins are
  byte- or SASS-identical, proved as GLM's `17befaae`.

### W. Weights

* **W1.** Qwen converts through `sparkflash_device::converted` into
  `~/.cache/sparkflash/converted/<model--hash>/`; folding `weight_scale_2` into the group scale
  stays a load step; the PLE shards are staged as host-paged files.
* **W2.** The resident wide leaves cover the Qwen16 form.
* Done when the three releases load from base-converted files at worlds 1/2/4 (3.6 at 1), load
  time not regressed.

### H. The low-rank hyper-connection

* **H1.** A stated hyper kind beside `ManifoldMixer`: mix `down -> silu(x/hc) -> up -> sigmoid`,
  averaged over streams; inject `2 * sigmoid(inject * normed / hc)`; widen and narrow at the stack
  ends. The shared body is the crate's `q4e_hyper_mix` epilogue and `hyper_up_rows`, renamed.
* **H2.** One stream (Qwen3.6) is the degenerate case of the same kind.
* Done when the seeded stage-by-stage seam gate holds the part against the crate oracle at worlds
  1/2/4 and the mHC models are unmoved.

### G. GDN split by heads

* **G1.** `GdnScan` joins `STATED_PARTS` and `StatedMixer::Gdn`.
* **G2.** The head split follows KDA's (`rows.rs:2314-2396`): `in_proj` rows, `out_proj` columns,
  conv per head, `A_log`/`dt_bias` as vectors; the "GDN whole" assumption at `rows.rs:441-537`
  retires.
* **G3.** Chunked prefill (`gdn_chunk`, `gdn_recurrence`) as the shared scan body; GDN interleaves.
* **G4.** Commit, rollback and replay of the recurrent state on the base frame, on KDA's
  checkpoint and rewind (runtime step 9).
* Done when the m3 `gdn-*` variants keep their bits, Qwen's GDN stages match the crate per stage at
  1/2/4, and a continued turn equals cold prefill.

### Q. Gated GQA and QSA

* **Q1.** The base's grouped rows run `GqaLayer` gated, zero-centred and partially rotated when the
  layout says so; the m3 `gqa-dense` variant keeps its bits.
* **Q2.** `GqaAttention` joins `STATED_PARTS` and `StatedMixer::Gqa`; GQA interleaves.
* **Q3.** Qwen's pool (mean of 4, RMSNorm, block-start RoPE) as a `PooledIndexer` option feeding a
  GQA mixer (`top_pools` plus the tail, `selected_tokens`); score and pick stay GLM's shared DSA
  bodies.
* Done when sparse and full attention match the crate per stage and GLM's DSA seam gate is
  bit-unchanged.

### P. PLE

* **P1.** A base body for `Part::Ple` (in `forward_has_body` and `STATED_PARTS`): key and value
  projections, the sign-sqrt gate per stream, the dilated conv (dilation = n-gram size, four taps),
  added to the widened residual before attention at the layer the layout names.
* **P2.** The host-paged table (51.2 GiB FP8, 128 shards) on the shared Engram serving path, one
  reader, no second copy of the paging code.
* Done when the stage matches the crate (seeded and real checkpoint) and DeepSeek's Engram reads
  are bit- and speed-unchanged (c1 and c8 within noise).

### M. MoE, head and the sum

* **M1.** `stated_ffn` takes the router rule from the layout.
* **M2.** The shared expert's sigmoid gate through the shared combine's `shared_gate`.
* **M3.** NVFP4-Qwen16 experts in the stated FFN on the shared FP4 tile and the routed-format
  bodies; activations per D127.
* **M4.** FP8 128-tile experts and dense for `qwen38-fp8` and `qwen36` on the tiled path.
* **M5.** The expert split (EXPERT_TILE 64 pad, FP8 uneven tiles) as layout split facts; the sum
  on the BF16 wire (D128).
* Done when MoE stages match the crate per stage (before the bit change) and the `nvfp4-qwen@0-3`
  variants and GLM's stated FFN keep their bits.

### D. Drafting

* **D1.** Qwen's MTP as a stated draft stack on the GLM D1 machinery (fc_embedding, fc_hidden,
  pre-norms, its own hyper, a QSA layer, FP8-tile MoE), whole on every rank (D129).
* **D2.** DFlash 2 through `SPARKFLASH_DRAFTER` with its target taps, at worlds 1/2/4.
* Done when drafted equals plain, the drafter is lossless, and acceptance matches the crate within
  noise (TP 1: MTP 28.3, DFlash 2 46.0 tok/s).

### N. Numerics

* **N1.** `scripts/producer-capture.py` learns Qwen (HF BF16 for 3.8 and 3.6; the ModelOpt NVFP4
  path for D127). Captures send temperature 0.
* **N2.** First registrations for Qwen3.8 FP8 and Qwen3.6; monitors decided.
* **N3.** The bar and the report are written before the bit change (section 5).

### S. Serving and the deletion

* **S1.** The three arms take `Route::Base`; the `SPARKFLASH_QWEN4_*` aliases map onto the base's
  fields; `QWEN4_PREFILL_PARTS` becomes a profile field or goes with the crate's prefill; the stale
  `QWEN4_FUSE_SPEC` leaves `bench_serving.py`.
* **S2.** The codec and the dynamic arm's codec move to model-neutral homes; the device keeps
  refusing images (Qwen's tower was never served).
* **S3.** Lanes, fusion, rewind, prefix reuse and `served-gate.py` on the base.
* **S4.** Identity (the serve's numerics line and ledger name Qwen), the numerics registration and
  the monitors, before S5 (doc 08's lesson).
* **S5.** The 43 outside references go; `onboard-gate.sh` moves to a base-generated tiny checkpoint;
  the crate is deleted.
* Done when nothing names the crate, the served gate passes for the three releases, and speed
  equals or beats the crate's record (TP 1 decode 21.5 / 28.3 / 46.0 tok/s; TP 4 prefill
  2.0-2.4k tok/s).

### Order

V and R first (R is pure, proved by bit records). Then W. Then H, G, Q, P and M, each seam-gated
at the crate's arithmetic. Then D and S at the crate's bits. Then the one bit change (N3, then the
move). Then the end battery.

## 4. Inkling

The base lacks Inkling's three own parts (block residual, relative attention, short
convolutions), its softcaps, its four-over-six activations, its `rnn_hidden` draft head and its
tower's specifics. Qwen's move supplies the NVFP4 MoE body with the convention argument, gated GQA
plumbing on the stated walk, the recurrent region and rewind on a lane model (re-proved by GDN),
the MTP/DFlash attachment for a second model, a third residual kind's seam, the tower template's
codec home and `Route::Base` for a lane-pool model.

Version 3 of Inkling is its one bit change: D127's recipe, D128's types, the reorders onto shared
bodies, the BF16 wire and the base's decode body, together. Each bit-neutral step is held by
device equals host on an `inkling` synthetic variant at worlds 1, 2 and 4; the real checkpoint is
world 4 only.

* **V. Values.** The value table reads Inkling's parts (block residual, relative attention, short
  conv, router rule, softcaps, `final_logit_softcapping`, `unpadded_vocab_size`, `embed_norm`, the
  w13 interleave), none of which is in `models/layouts/inkling2.toml` today: they are parsed in Rust
  (`sparkflash-model/src/architecture.rs`, the crate's `config.rs`). The per-range format list
  (`nvfp4@0..=39`, `mxfp8-row@40..=47`) and the expert split become layout statements.
* **R. Block-attention residual.** A residual axis on the stated steps {manifold, low rank, block
  attention}; the seam's entry is the softmax mix over the summaries and the partial, its leave the
  sum, the whole-width conv and the add or the reset-and-push at a block start. The per-row summary
  workspace lives in rows scratch. Inkling's forms join the host runs, so the base has a host
  reference; the crate's forward checks the twin bit-equal at f32.
* **A. Relative attention** as a part kind on the rows path: fused projections, the clips, tau, the
  bias bank, the sink, the value norm, the gate, `wo` into the base reduce. Prompt on the shared
  MMA attention body; decode measured against the base's decode attention at 1, 4, 8 rows and
  2k/13k/100k/1M, faster wins. KV regions: BF16 K/V, sliding rings and full caches with the key
  scale tables, as positional lane regions.
* **C. Short convolutions.** Static and dynamic as one depthwise-causal template with the epilogue
  and tap source as arguments; histories in the recurrent region with the rewind point at prompt
  ends. GDN's and KDA's bit records unchanged.
* **M. MoE, head and the sum.** The router on the shared `Router` (folded into an existing rule only
  if bit-equal); routed experts on the base's format axis with the softcapped SwiGLU as the
  activation argument, w13 de-interleaved in the converter, activations per D127; `embed_norm`, the
  head's softcap and the unpadded cut; the BF16 wire and the RDMA exchange; decode on the base's
  projection body.
* **D. Drafting.** The DFlare block on the GLM D2 attachment with Inkling's fusion and windows; the
  `rnn_hidden` head as a draft part kind; adaptive depth and joint rounds on the shared speculator.
  Done when drafted equals plain and acceptance is at least the crate's (93K d3 21.4 vs plain 29.6
  ms a token; repeat d7 12.0 vs 26.1 ms).
* **I. Vision.** Inkling's tower as instance arguments of the tower template (patch 20 with the
  temporal fold, learned grid and axial RoPE, layer scale, qkv bias, erf-GELU, the concat merger);
  rank-0 tower and the summed-rows hand-off. Held by D118's bar on the base and the nine image
  probes.
* **W. Weights.** Ranks through `sparkflash_device::converted`; the shared writer gains an
  `inkling` variant with both expert formats, both layer kinds, a six-layer block and a tiny
  drafter.
* **S. Serving and the deletion.** `Route::Base`; every `SPARKFLASH_INKLING_*` refused by name with
  its replacement; the codecs to the shared homes; kernels renamed by operation (`one_stack`
  inkling 79 to 0); identity and version 3 registered before the deletion.

Order: V, then R, then A, C, M beside I and W; D after R, A and M; one four-node window for the
producer capture, the version 3 capture and the speed table; S last.

## 5. Each move's bit change and the check that holds it

For each model, written before the run, as doc 08 section 2 did for GLM's version 4:

1. Coherent greedy and sampled output on `served-gate.py`'s turns (plain, drafted, continued) and
   the model's recorded known answers.
2. A producer comparison against the BF16 capture (and the quantized release's own path for
   D127), which decides faithfulness: the move must sit no further from the producer than the
   crate's current version, or the report says why.
3. Teacher-forced drift against the model's registered references and anchor: at least 98% top-1
   agreement and at most 0.02 nat mean |delta NLL| for Qwen (scale-checked against its recorded TP
   floor, 1 flip and mean KL 2.3e-04); for Inkling, inside its recorded KL of 1.2-1.55e-2 nats per
   decision.
4. Rule 4's speed table against the crate on alternated fresh boots.

A missed bar is recorded as missed and brought to the owner (D126's precedent), never loosened.

## 6. Dense

The dense arm already reads the shared architecture, resolves names through
`sparkflash_ops::naming` and launches the shared token bodies; it has no part the base lacks. Its
move is the base's GQA (from Q1/Q2), the dense FFN on the stated walk, `Route::Base` at TP 1 and 4,
and the deletion. Its bit change is the type move (BF16 streams where the producer is BF16) and the
base's tiled bodies, held by the same four checks on the families it serves today.

## 7. Out of scope

Dory (doc 05 decision 6). Qwen's vision tower (never served; the device keeps refusing images).
New releases. Speed work beyond rule 3's "faster body wins" and the speed table's no-regression
bar.

## 8. Stopping

As doc 08 section 7: a step that cannot be made free for the released DeepSeek is reverted,
measured and brought to the owner. A slower model after its move needs the owner's OK; a slower
DeepSeek is not acceptable.
