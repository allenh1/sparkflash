# Milestone 5: Qwen, Inkling and dense run on the base, and their crates are deleted

Status: **closed for Inkling**, 2026-12-02 (D159): Inkling-2-Small serves from the base, images
included, and its crate is deleted. Qwen3.8 NVFP4 runs on the base behind
`SPARKFLASH_ON_BASE=1` and dense on its crate; both move in a follow-up milestone (section 9).
Planned 2026-11-28. This is the breakdown of milestone 5 of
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

## 1. Decisions taken for this milestone 

They are recorded in `docs/DECISIONS.md`.

* **D127. NVFP4 and FP8 activations follow the release's recipe.** Qwen3.8-Flash-Next NVFP4 is a
  ModelOpt W4A4 export: its activations are FP4 under the static global `input_scale`, and its
  FP8 releases quantize activations dynamically per 128. The crate runs W4A16 and W8A16 with f32
  activations (`device.rs:47-52`, `qwen4_exp_sm121.cu:936-940`) and ignores the quantizer keys
  (`models/layouts/qwen38.toml:105-125`). A model computes in its producer's types (D124); GLM
  took the same step for FP8 (`amax * (1/448)` on device, `0601a1a7`). So the base reads the
  quantizer keys as values and applies them: W4A4 with `input_scale` for NVFP4, the base's
  `Fp8Per128` for FP8. Inkling likewise takes its release's four-over-six NVFP4 activations on
  layers 0-39 and MXFP8 on 40-47. The step is part of each model's one bit change and is held by
  the producer comparison of section 5; if the producer comparison shows the recipe further from
  the producer than the crate's wide activations, the bar records the miss and the owner decides,
  as GLM's version 4 registration did (D126). The opt-out is a profile value (`numerics.activations = "wide"`), refused by name on
  any model whose release has no quantizer.
* **D128. Streams, module outputs and the TP wire are BF16 where the producer is BF16.** Both
  producers are BF16 (`torch_dtype`); f32 stays where the producer casts (norm statistics,
  softmax, router logits, recurrent state, the indexer's scores, Inkling's block-residual softmax
  and queries), each cited to the producer's line as doc 08 V1 did for GLM. The crate's f32 wire
  (`sparkflash_ops::tp::RowSums`, `Wire::F32`) retires with it; the rank sum takes the base's BF16
  wire and the RDMA exchange.
* **D129. A sharded group drafts with the MTP stage run on every rank.** The crate refuses
  MTP on a sharded rank ("a sharded rank has no MTP", `tp.rs`); the base already runs GLM's MTP
  stage on every rank, its tensors split and reduced as a language layer's (doc 08 D1). Qwen's MTP
  runs the same way at TP 2 and 4 (read overnight as "run on every rank, split as a layer", not
  "held whole": see D1's shape below). Which drafter
  is the default at each world (MTP or DFlash 2) is measured, and the faster one wins.
* **Qwen3.6 moves in this milestone.** It is a config branch of the same crate (plain
  residual, full attention, no PLE, no QSA); the crate cannot be deleted while it needs it, and doc
  08's rule is that a milestone takes all its pieces at once. Its hyper part is the degenerate
  one-stream case, not a branch (H2).
* **Inkling stays on the intermediate expert split.** The split (D122) is served and approved; the base's
  expert split is the same rule. The `rows` split is not carried over.
* **D133, D134.** Inkling's second-shape seams: the activation rules held on their own, the
  held-row bar grown with depth (section 4, m5qs22 and m5qs23).
* **D136, with the static input-scale rule.** Qwen's static rule reads one input scale per matrix kind a layer, and a rank's
  held expert combine rounds its own partial (section 3, N3 on the device).
* **D137, D138, with the base route and parity suite.** Dense moves through a derived layout whose arithmetic is a shipped template's,
  takes `Route::Base`, and its parity suite becomes the base's (section 6.1).
* **D141.** The typed PLE branch's device gate holds two BF16 ulps, one of a stream's rounded
  gate and the re-rounding it causes (window m5qs24).
* FP8 key/value heads that share a 128-row scale block load as the blocks a rank's
  heads fall in (section 6.1).
* Qwen's PLE projections keep the row GEMV's bits on a decode or verify pass at any row
  count; only a prompt chunk takes the bulk tile (N3, window m5qs26).
* Qwen's low-rank mix takes the bulk tiles on a prompt chunk, as the crate's mixer did,
  and keeps the row GEMV's bits on a decode or verify pass (N3, the m5qs26 prefill ledger).
* A lane that resumes a prefix carries its drafter's lane state (DFlash 2's rings,
  MTP's latents), and DFlash 2's block attention reads no ring slot before the first position
  its lane holds for its sequence (D, window m5qs27).
* The base opens a checkpoint holding a lone `model.safetensors` from that file's
  header (6.1, window m5qs27).
* **D147.** Inkling's crate is deleted before its version 3 capture and its served gate, which
  run on the base alone against the crate-captured version 2 reference and anchor (4, S).
* A dense FP8 tile release's dynamic activations run on the stated stream's 128-wide
  tile, as the producer computes them; the crate kept them f32. It is the dense move's one bit
  change (6.1, window m5qs28).
* **D149 (the owner's).** Qwen3.8 NVFP4's drift bar is taken as met at 97.43% top-1 against the
  crate's reference (97.67% against the anchor): "Close enough" (3, N).
* **The owner's.** Qwen3.8 FP8 and Qwen3.6 FP8 are skipped in this
  milestone, with no checkpoint downloads. Qwen3.8 NVFP4 moves; the Qwen crate keeps the two FP8
  releases' route, so its deletion waits for their move (section 7).
* **A widened low-rank residual's prompt chunks split by rows over the ranks.** The base's
  sequence-parallel split (`sp_rows`, each rank's own rows of a chunk, reduce-scatter and
  all-gather in place of the all-reduce) ran for GLM's manifold residual only. It now runs for a
  low-rank residual of more than one stream (Qwen3.8's): the mix runs on each rank's own rows
  and the normed rows are gathered before the projections. A plain one-stream residual (dense,
  Qwen3.6) and Inkling's block residual keep their chunks whole, so only Qwen's bits move: a
  chunk's sums reassociate, held by drift and the producer comparison. `SPARKFLASH_PREFILL_SP=0`
  keeps them whole.
* **D152 (the owner's).** Qwen3.8 NVFP4 prefills in 8192-row chunks on the base (m5qs33: 8192
  about 4% over 4096, 16256 no better). The crate's chunk stays 4096, its scratch's cap.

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
  renormalized, zero bias), the shared gate, and the activation recipe per format (D127: activations follow the release's recipe).
* **V2.** `GqaGeometry` (`sparkflash-model-deepseek-v41/src/config.rs:200-226`) gains `gated`,
  `rotary_fraction` and `zero_centred`, read from the layout; DeepSeek's and GLM's plans stay
  byte-identical.
* **V3.** The quantizer keys are read as values (D127: activations follow the release's recipe).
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
  * The MTP experts are `FP8_PB_WO`, weight-only, so the draft's expert inputs stay BF16 (activations follow the release's recipe, D127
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
* **Status (2026-11-28).** R1-R4 are one commit (`b5b4d11f`): the images, sources, symbols, macros,
  types, build paths and the folded NVFP4 convention take role names, and `one_stack`'s
  `MODEL_NAMED_KERNELS` for Qwen is 0. Its proof (cubins SASS-identical, every model's bit record
  unchanged) runs on the lead after milestone 4's end battery. One assertion the rename left behind
  (`qwen4_moe` in `a_shared_checkpoint_is_not_replaced_by_a_loadable_cross_image`, which runs only
  where the image is not embedded) is fixed in `743630df`.

### W. Weights

* **W1.** Qwen converts through `sparkflash_device::converted` into
  `~/.cache/sparkflash/converted/<model--hash>/`; folding `weight_scale_2` into the group scale
  stays a load step; the PLE shards are staged as host-paged files.
* **W2.** The resident wide leaves cover the Qwen16 form.
* Done when the three releases load from base-converted files at worlds 1/2/4 (3.6 at 1), load
  time not regressed.
* **Status (2026-11-28).** The base's value table opens all three releases (`743630df`). A fact
  that only an unplanned part reads is now read where its part is planned, as the rotary base and
  the indexer's widths already were: the query's low rank (MLA), the stream count (a hyper
  residual), the Sinkhorn schedule (a manifold one), and YaRN's bounds (a YaRN-scaled rotation;
  a plain one carries zero, which the base reads as no correction). A stated null `swiglu_limit`
  is the reference's unclamped zero. DeepSeek and GLM state every one of these facts, so their
  values are read as before. The language tensors take the base's slots (`e0235136`): the
  low-rank hyper as `hc_{attn,ffn}_{norm,down,up,inject}` and `hc_head_{norm,down,up}`, the GDN
  and GQA blocks on `GDN_TENSORS` and `GQA_TENSORS` (with per-head norms
  `attn.{q,k}_head_norm`), the QSA indexer as `attn.indexer.{wqk,q_norm,k_norm}`, and the MoE on
  DeepSeek's names with `ffn.shared_gate`. PLE, MTP and the tower keep their stored names until
  P, D and the tower's move. The NVFP4 release's scale planes now take the base's names beside
  their slot (`88ab4f3b`): `sparkflash_model::layout::SCALE_COMPANIONS` maps each stored suffix
  (`weight_scale_inv` and `weight_scale` to `.scale`; `weight_scale_2`, `input_scale`,
  `weight_amax` and `weight_outer_scale_denominator` to themselves) for every dense or expert
  slot, the checkpoint opener keeps only the pairs the index holds, and `plan_tensors` reads the
  scale slot through the same table. `the_qwen_nvfp4_scale_planes_take_the_base_names` holds it
  on the first MoE layer's expert. Still open in W: the converter and the load.
* **Status (2026-11-28, W1 plan).** The base's resident plan now plans the whole Qwen3.8 NVFP4
  checkpoint (299,545 header entries, the real release's headers) at worlds 1, 2 and 4, and
  GLM-5.3's plan is byte-for-byte unchanged at all three. What it took:
  * The tower takes `vision.*` slots, as GLM's does, so the plan leaves the unserved tower out
    the same way (S2: the device keeps refusing images).
  * The MTP stage takes the base's `mtp.{stage}.*` slots, mirroring the language block's (the
    attention, its QSA indexer, the MoE, the low-rank hyper pair and its own `hc_head` mixer;
    `fc_embedding`/`fc_hidden` as `e_proj`/`h_proj`, the pre-norms as `enorm`/`hnorm`;
    Qwen3.6's single `fc` as `eh_proj`). W1 stated the MTP experts whole; D1's shape (below)
    revised that to the FP8 run split a language layer's experts take (`f2c83c3e`).
  * Inside a block (`layers.N`, `mtp.N`) the layout's stated split governs the name's default.
    The embedding and head keep the base's vocabulary split, which computes each logit whole on
    one rank. On GLM the two agree everywhere but the embedding, so nothing of GLM's moves.
  * New base tails: `hc_head_{norm,down,up}` (the low-rank head mixer), the per-head
    `attn.{q,k}_head_norm`, `ffn.shared_gate`, `e_proj`/`h_proj`, and `ple.*`. The PLE table
    shards page from disk on the Engram table's placement (P2's one reader), and its projections,
    norms, convolution, scale and hash constants are whole.
  * A rank-0 tensor (the NVFP4 `input_scale`) is one row of one element, and I64/U64 have a width.
  * Left for the FP8 release: its language experts are `tile_rows`/`tiles` on 128-row tiles of a
    640-wide intermediate (5 tiles, uneven over 2 or 4 ranks), which needs the shared plan's
    padded tile split (`TpPlan::split_tiles`) in the resident plan and the converter.
* **Status (2026-11-28, W1 converter).** `sparkflash convert --base` sends a Qwen checkpoint
  through the base's converter (`353d6ee9`); without it the crate's pack converts, which the crate
  still serves from until S1. DeepSeek and GLM already convert through the base; Inkling, a novel
  architecture and `--inspect` refuse the flag by name. The expert share is now held the way the
  launch reads it (`8b1302dd`): the description gives each tiled expert weight and its block
  scale the layout's tile over the split axis's logical length (`SplitTile`), and past one rank
  the resident plan holds the even share rounded up to the tile in the tensor's own units —
  w1/w3 `[192, 1280]` with scales `[192, 160]`, w2 `[2560, 96]` with its scale `[2560, 12]` at
  TP 4 — reading the even 160 columns and zero filling the rest (`ShareFill`,
  `TensorLayout::PaddedShare`), the crate's `Shard::expert_width` placement. The converter and
  the streaming load pad through the one `ShareFill::pad`. An unpadded plan hashes as before, so
  GLM's plan is byte-identical at worlds 1, 2 and 4 and DeepSeek's converted files are
  untouched. Decision (overnight): the fill is a property of the planned share, not a converter
  layout chosen by name. The FP8 release's experts take the other kind beside it, a run of whole
  tiles (`ShareKind::Run`): `tile_rows` and `tiles` give each tensor its own tile (128 for the
  weights, one block for the `weight_scale_inv` planes), `TpPlan::split_tiles` cuts the five
  128-row blocks of a 640-wide intermediate 2/1/1/1 at TP 4 (3/2 at TP 2), the crate's
  `expert_tiles`, nothing padded, and `ShardPlan` reads the run by the same geometry
  (`insert_run`). The layout's stated axis travels with the tile, so a plan that splits the other
  axis is refused by name. Proved on a patterned container at every rank, the header-only plan
  and the verified read byte for byte; no FP8 release is on the cluster, so its load proof waits
  for a download.
* **Status (2026-11-28, W2 on the lead).** `convert --base` writes the real Qwen3.8 NVFP4
  release at TP 4 (381 s, 100 GB) and TP 2 (326 s, 80 GB). The first resident loads of those files
  (`tp4-resident --upload`) were refused at the plan: the stage builds its own header entries from
  the open plan, and they carried neither the share tiles nor, for a tensor the plan does not
  claim, the layout's stated split. The MTP experts (the release keeps them FP8 at 128-blocks,
  scales `[5, 20]`, then stated whole) fell to the expert name rule and split five blocks over
  four ranks, and the NVFP4 experts would have planned the even share the conversion did not
  write. The stage now takes the converter's description (`converted::described_shares`): the
  tiles always, the stated split where the plan claims none (`007db554`, `4215ce42`). The plan's
  own splits are unchanged, and the window diffs the released DeepSeek's resident plan against
  the build before. The loads at both worlds rerun in that window.

### H. The low-rank hyper-connection

* **H1.** A stated hyper kind beside `ManifoldMixer`: mix `down -> silu(x/hc) -> up -> sigmoid`,
  averaged over streams; inject `2 * sigmoid(inject * normed / hc)`; widen and narrow at the stack
  ends. The shared body is the crate's `q4e_hyper_mix` epilogue and `hyper_up_rows`, renamed.
* **H2.** One stream (Qwen3.6) is the degenerate case of the same kind.
* Done when the seeded stage-by-stage seam gate holds the part against the crate oracle at worlds
  1/2/4 and the mHC models are unmoved.
* **Status (2026-11-28).** The part is built (`44b75142`) and is not yet in the stated walk.
  * `sparkflash_weights::lowrank_hyper` is the host arithmetic (f32, each dot product summed in
    column order). The crate's host forward now calls it, so the crate is its own oracle.
  * `sparkflash_ops::roles::LowRankMixer` is the device role: the grouped zero-centred norm, the
    down (and inject) projections on the base's tiled projection, a new `token_hyper_gates`
    epilogue (silu of low / streams, and 2 * sigmoid of the injection / streams), the up
    projection, and the crate's `token_hyper_mix`.
  * `token_inject` grew a BF16-branch flag, and a null injection now means weight one, so the
    plain residual (H2, Qwen3.6) is the same kernel rather than a copy.
  * The crate's fused `token_hyper_down`/`token_hyper_up` stay as speed-table candidates (rule 3).
  * Reading of the gate (decided overnight): the mixer is replicated on every rank, and the world
    reaches it only through the base's reduce, which is already gated. The stage gate is
    therefore a seeded part-level device check against the oracle
    (`examples/lowrank-hyper-gate.rs`, bars written before the run: mix and injection 1e-4 per-row
    relative L2, streams 1e-5), at rows 1, 3, 8, 9, 40 and 128 and the plain case. The
    whole-model Qwen seam gate at worlds 1/2/4 comes once G, Q and M put a Qwen block on the
    stated walk.
* **Status (2026-11-28, the host walk).** The host forward runs the low-rank residual from the
  description (`914dc930`): `StatedWiring::low_rank` (from `hyper_connection.form`) enters each
  sublayer through its connection's mix on `sparkflash_weights::lowrank_hyper`, leaves it through
  the per-stream injection, and folds the streams at the head through `hc_head` with no final
  norm. `HOST_RUNS` gains the form, `widen = repeat`, `collapse = own_mix`, `inject =
  two_sigmoid` and `head_fold = mixer`. The stream-typed coefficients
  (`hyper_connection.coefficients = bfloat16`) are N3's and stay refused. A low-rank residual on a
  BF16 stream is refused by name, so the device keeps refusing it until its stated walk has the
  mixer. Zero-centred norm gains are a stated fact as well (`11829361`, `rms_norm.weight =
  zero_centred` multiplying by `1 + w` in f32 on an f32 stream).
* **Status (2026-11-28, the device walk).** The stated walk's residual is now
  `StatedResidual::{Manifold, LowRank}`. A low-rank stack attaches `LowRankMixer` with each
  sublayer's `hc_attn`/`hc_ffn` connection (gains, down, up, inject; the bottleneck's width read
  from `down`'s rows and held equal across the stack) and the head's `hc_head` (no injection).
  Each sublayer enters through the connection (its own norm is the sublayer's, so no
  `attn_norm`/`ffn_norm` is read), runs the mixer or FFN, reduces on the base's wire and leaves
  through the per-stream injection; the head folds through `hc_head` into the rows the LM head
  reads, with no final norm (the tail binds no `norm.weight` on a low-rank stack, and the paths
  that norm under it refuse by name). The projections are the tiled body's, f32 out (`held =
  false`), as the manifold mix's are. The MTP seed's manifold fold refuses a low-rank stack by
  name until D.
  * Decision (overnight, recorded for the owner): the low-rank leave reads the sum on the BF16
    wire (the BF16 wire, D128) while the stream stays f32 (`bf16_stream` is refused beside
    `low_rank`; the stream's type moves with N3). The walk has one reduce, so a second f32 wire
    for the crate's bits is not built; the seam gate's bars carry the wire's rounding.
  * Qwen3.6's plain residual (one stream, no hyper part) is not on the walk yet: its layout states
    no `hyper_connection`, so the attach still refuses it by name (`own_mix`).
* **Status (2026-11-28, H2).** The plain residual is the mixer's one-stream case on both walks.
  * The description sets `StatedWiring::plain_residual` when every layer keeps
    `Residual::Plain` and the gains are zero-centred (Qwen3.6), and gives such a stack one
    stream (`hc_mult = 1`, was 0). A plain stack with plain gains keeps its own path and states
    no wiring, so no other model's manifest moves. A low-rank form stated on plain layers is
    refused by name.
  * `StatedWiring::low_rank_mixer` (low rank or plain) routes the host walk's entries, leaves and
    head through the low-rank helpers. On a plain stack the connection is the sublayer's own norm
    (`attn_norm`, `ffn_norm`, the final `norm` at the head) with no bottleneck, which the shared
    body (`lowrank_hyper::mix`) already runs as the plain residual: the zero-centred norm, and the
    branch added back with weight one. This is the crate's own arithmetic (its plain residual is
    `lowrank_hyper` at one stream).
  * The device's `LowRankMix` holds an optional bottleneck. A plain stack opens `LowRankMixer`
    at one stream and no bottleneck, enters through the sublayer's norm, leaves with no
    injection (weight one) and folds at the head through the final norm. The walk refuses a
    low-rank mixer whose gains are plain, by name.
  * Decision (overnight): the plain residual is not its own residual kind. It is the low-rank
    kind's degenerate geometry, so the walk has one more branch of data, not a third mixer.
  * Left for Qwen3.6 on the device: the rows image's embedding gather writes four streams
    (`OR_S_HC`), and `RowsState` refuses any other count by name. That moves with Qwen3.6's
    device instances (M4), since its shapes have no rows cubin yet and no FP8 Qwen release is on
    the cluster.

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
* **Status (2026-11-28).** One gap closed on the host (`c307f601`): the described path built the
  GDN geometry from the facts alone and would have gated Qwen3.8's output norm by SiLU, where its
  `output_gate_type` says sigmoid (the released config path already refused a non-SiLU gate). The
  gate is now the architecture's, `StatedWiring::gdn_sigmoid_gate`; a stack whose blocks
  disagree, or that names another activation, is refused. Stating it leaves the release's
  wiring, so the device takes its stated walk, which refuses the stack until G1. The
  `gdn_scan.*` facts stay refused on the host: `beta` and `output_norm_weight_multiply` are
  stream-typed (`input`), which is N3's move, and the rest are held there with them so the part's
  facts open together.
* **Status (2026-11-28, G1 and G2 on the device).** The fused `in_proj_qkv` stacks three runs (q,
  k, v), and a contiguous `rows` split would hand rank 0 all of q and half of k. The layout now
  states them: `sections = ["gdn_key_width", "gdn_key_width", "gdn_value_width"]` on the fused
  projection and its conv (Qwen3.6's block scale states them in 128-row blocks). Decision: a
  stated `sections` fact, not a stored view. A rank's slice is its share of each run, in order, so
  its rows keep the fused layout the shared `GdnLayer` body reads, and its shape is the even
  split's; only the read ranges differ. The fact travels layout → claim → plan tensor → the
  resident header → the shard plan, which reads one range a run (`ShardPlan::insert_sections`);
  the plan refuses runs that do not add up to the axis or that the world does not split, and a
  sectioned tensor states no single rank run. `GdnScan` joins `STATED_PARTS` as
  `StatedMixer::Gdn`: the shared body at this rank's heads (`gdn_split`, a fused projection split
  as one run refused by name), its gate the stack's (`gdn_sigmoid_gate`), its partial summed by
  the walk's reduce. A GDN stated whole at a world above one is refused on the stated walk (its
  reduce would sum the copies); the rows path sums a split GDN and copies a whole one, so the
  base's own `gdn-*` variants (stated whole) keep their bits. Proved so far by unit tests (the
  sectioned read on two ranks, the layout's refusals, the mixer choice); the device gate is
  Qwen's stage seam once H puts its blocks on the stated walk.

### Q. Gated GQA and QSA

* **Q1.** The base's grouped rows run `GqaLayer` gated, zero-centred and partially rotated when the
  layout says so; the m3 `gqa-dense` variant keeps its bits.
* **Q2.** `GqaAttention` joins `STATED_PARTS` and `StatedMixer::Gqa`; GQA interleaves.
* **Q3.** Qwen's pool (mean of 4, RMSNorm, block-start RoPE) as a `PooledIndexer` option feeding a
  GQA mixer (`top_pools` plus the tail, `selected_tokens`); score and pick stay GLM's shared DSA
  bodies.
* Done when sparse and full attention match the crate per stage and GLM's DSA seam gate is
  bit-unchanged.
* **Status (2026-11-28, Q1).** The base's grouped body runs Qwen's attention on the host and on
  the device rows path. It is not yet in the stated walk, which is Q2.
  * Where a hybrid's geometry lives (decided overnight): a stack that mixes attention kinds
    gives each GQA, GDN and KDA layer its own `gqa_*`/`gdn_*`/`kda_*` facts, as an MLA stack
    already did. Its stack-wide attention facts stay its first layer's, so a stack of one kind
    (DeepSeek, GLM, the dense arm) carries the facts it carried.
  * The q/k norm is a stated fact, `gqa_attention.qk_norm = rms` (producer 855-856/886-887 for
    3.8, 783-786/805-806 for 3.6). A gated geometry whose layout states none is refused by name,
    not run without norms. This keeps the BF16 checkpoints, which match no layout yet (N1), from
    running without their norms. Their zero-centring is read through
    `Architecture::zero_centered_norms`, as V's reading said.
  * The gated query is planned at twice the query rows, each head followed by its gate head.
    A rank's even row split is therefore whole pairs. The head norms are planned BF16 and bound
    whole.
  * The multimodal rotary turns a text position as the plain rotary does, since a text token's
    three positions are equal. An epoch that opens vision on such a stack is refused at its
    vision open: the base carries no per-axis positions.
  * `HOST_RUNS` gains the sigmoid gate, the RMS q/k norm and the f32 softmax. The producer's
    query-typed rotation and probabilities stay refused until N3.
  * The host is held to the crate's arithmetic, written out in
    `a_gated_normed_block_is_the_oracle_s_arithmetic` (bar written before the run: 2e-3
    relative L2 on the BF16 output).
* **Status (2026-11-28, Q2).** `GqaAttention` joins `STATED_PARTS` as `StatedMixer::Gqa
  { indexed }`. The stated walk attaches the layer's q (twice the query rows on a gated layer),
  k, v and o at this rank's heads (the rows path's `grouped_shape`) and the head norms where
  `qk_norm` is stated, and runs the shared `GqaLayer` on the rows state's grouped rows into the
  walk's f32 branch, each projection held in BF16 as the walk's others are, with each sequence's
  key/value cache from its lane (`grouped_segments`, now the rows path's helper too). A layer
  that carries Qwen's sparse indexer is refused at attach by name until Q3's device half.
  * GQA interleaves: `interleaves` no longer excludes `GqaAttention`. A grouped-query layer's
    chunks write and read their lane's cache in layer order, as the MLA's do. A Gated DeltaNet
    stack (Qwen3.8) still keeps one prefill way through `GdnScan`.
* **Status (2026-11-28, Q3 on the host).** The host's grouped body runs QSA from the description.
  * `sparse_indexer.pool = mean` becomes `StatedWiring::index_mean_pool`, and the recipe's other
    facts must be the ones the host runs, each refused by name otherwise: `pool_accumulate = f32`,
    `pool_rotation = block_start`, `score = relu_sum`, `scores = f32` and
    `selection = blocks_and_tail`. All five join `HOST_RUNS`.
  * The pool width and the key-head count are the architecture's. The indexers must agree, pool
    two or more keys and read one key head. The tail comes from the stated selection, not from
    GLM's `index_kpool_always_select_tail`, which Qwen's config does not carry.
  * A mean pool beside GLM's compressed pool, or on a BF16 stream, is refused.
  * The plan reads `attn.indexer.{wqk,q_norm,k_norm}` BF16 on an indexed grouped layer. A grouped
    layer used to inherit MLA's indexer tensors here; it now plans none when no pool is stated,
    and its forward refuses the layer by name.
  * The arithmetic, in the crate's order: each index query head is normed and turned at its
    position. The raw key narrows to BF16 into the cache. Each completed block becomes the f32
    mean of its keys, normed and turned at its first position, cached once. Each pool scores the
    sum over heads of `relu(q . k)`, divided by `sqrt(index_dim)`.
  * The pick is the shared `topk::top_pools` (budget `index_topk / pool`, 512 for 3.8) plus the
    tail. Attention runs over those positions through `gqa::attend_selected`, which is the same
    body as `attend` given a list of positions (the full-attention bits are unchanged).
  * Decided overnight: the score stays Qwen's own and does not reuse GLM's DSA score. GLM weights
    each head and scales before the rectifier, which is a different calculus (D124: a model keeps its own architecture and its producer's types). Only the pick
    is shared.
* **Status (2026-11-28, Q3 on the device).** The stated walk runs a sparse grouped-query block.
  * `GqaLayer` grows an optional `GqaIndex`: the shared `MeanPoolIndexer` (ops `roles`), its
    weights and the pass's scratch. The index projection runs with q, k and v. After each
    sequence's append, the indexer runs in place of the causal attention, using the crate's
    kernels in the crate's order:
    * the strided zero-centred norm and the rotary of the index queries;
    * `token_cache_rows_bf16` of the raw key into the lane's index-key cache;
    * `token_qsa_pool` over every whole pool the pass sees;
    * then 128 rows at a time, `token_qsa_scores`, `token_qsa_pick` and `token_attn` (or the
      grouped body `GqaBody::choose` names) over the pick, with the gate.
  * The pick launch is one helper (`pick_pools`), shared with GLM's `PooledIndexer`. The
    arguments are the same, so GLM's launches are unchanged.
  * A lane carries one BF16 index-key region per sparse block (`grouped_index`), and a segment
    hands it after the key and value caches. The projection and both gains are whole on every
    rank, as planned, so every rank picks the same positions and attends its own heads.
  * The dense format route refuses a sparse block by name. It attends every position.
  * Open, recorded overnight: before a sequence's first whole pool, the crate's device pick
    (`tail_alone` off, which the kernel says is Qwen's reference) attends no position. The
    crate's host and the base's host attend the tail there. Positions 0 to pool-2 therefore
    differ between the hosts and the device. The device keeps the crate's bits. Which one is the
    producer's is N3's question, against the reference.
  * Not yet run on the device. The gate is Qwen's stage seam with M3 and P2.
  * Held by `a_mean_pooled_indexed_block_is_the_oracle_s_arithmetic`. Its bar, written before the
    run, is Q1's 2e-3 relative L2 on each BF16 row. It uses ten rows over pools of two with a
    two-pool budget, so the pick drops positions, and a run split into chunks equals the whole run
    bit for bit. The device's mixer is Q2.

### P. PLE

* **P1.** A base body for `Part::Ple` (in `forward_has_body` and `STATED_PARTS`): key and value
  projections, the sign-sqrt gate per stream, the dilated conv (dilation = n-gram size, four taps),
  added to the widened residual before attention at the layer the layout names.
* **P2.** The host-paged table (51.2 GiB FP8, 128 shards) on the shared Engram serving path, one
  reader, no second copy of the paging code.
* Done when the stage matches the crate (seeded and real checkpoint) and DeepSeek's Engram reads
  are bit- and speed-unchanged (c1 and c8 within noise).
* **Status (2026-11-28, P1 on the host).** One shared body, `sparkflash_weights::ple`
  (`a40e8df9`): the bucket layout, the per-shift multipliers, the EOS-segment hash (stateless over
  the token history, so a prefill and its decode steps hash alike) and the gated, convolved branch.
  It is pinned to the released layout, the reference multipliers and the crate's 5x16 reference
  rows. The base reads it from the description: `ModelConfig.ple` (a `PleStack`) is built from the
  layers that carry a `Side::Ple`, and every PLE layer must state one geometry (refused by name
  otherwise). The segment id is the first stated end-of-sequence id. The layouts give the PLE
  tensors base slots (`layers.N.ple.*`, the table as `ple.table.shard_{s}.weight` and
  `ple.table.scale`), and the base plans each in its stored dtype and shape (`engine_plan`
  `the_qwen_ple_tensors_are_planned_under_their_slots`). The host walk (`forward/ple.rs`) adds the
  branch to the widened rows before the block, as the Engram write does. It pages only the rows a
  chunk names, decodes them as E4M3 times the one scale (unrounded, as the crate does), and keeps
  the convolution history in the sequence state. Decisions:
  * The stored hash constants are compared with the derived ones on every pass, and a mismatch is
    refused by name. The checkpoint's statement of the hash is the stronger check, and a silent
    difference would read the wrong rows.
  * The PLE's norms are the stack's zero-centred RMSNorm. A stack whose layout states plain gains
    is refused, never run over plain gains.
  * The hybrid-chain seams (DeepSeek's device-chained host paths) refuse a stack with a PLE. Only
    the whole-model walk runs it.

  Gates: the crate test `the_ple_branch_is_the_shared_body_s_arithmetic` holds the crate's private
  branch bit-equal to the shared one over a chunked sequence. The base's tests hold the pass equal
  to an oracle written from the hash, the stored bytes and the shared body. They also check that
  paged and whole reads agree, that any chunking equals the whole pass, and that a whole-walk
  prefill split anywhere (an EOS inside) equals the whole one and continues into decode. Both
  crates' tests run on the lead. P2 (the device's paged table on the Engram serving path) is next
  with the device stated walk.
* **Status (2026-11-28, P2 on the device, decided overnight).** The branch is one ops body,
  `roles::PleLayer` (`PleKernels`, `PleGeometry`, `PleRows`), run by the stated walk before the
  block's first mix at each layer the layout names (`run_ple_stated`). The table pages on the
  shared Engram reader: `EngramReader` holds the PLE tables beside the Engram slots (`PleTable`,
  its hash and scale from `forward::ple::table_hash`, the host walk's function), and `ple_plan`
  builds an ordinary `EngramGather`, so the reads, the dedupe, the direct windows and the cache are
  Engram's own code. Decisions:
  * The rows are read at the Engram sites of each pass (`ple_set_rows`, beside `engram_set_rows`
    and each `engram_plan`), into a pinned staging, then copied on the run's stream into the rows
    state's codes. The read blocks the launch thread before the pass's layers are queued, as the
    crate reads them inside its step. Overlapping the read with the draft (as Engram's read-ahead
    does) is a speed lever for later, not part of the move.
  * The codes widen on the device: `token_decode_f8e4m3` grows its scale argument (E4M3 times the
    table's one scale, unrounded, the host's `dequantize_fp8`), rather than a second kernel. At
    scale 1 it is the crate test's seam, as before.
  * The projections take the tiled projection's route at the pass's rows (the row GEMV to its
    batch, the bulk GEMM past it), unheld f32, as the crate's `gemv` does.
  * The convolution history rides the recurrent regions: one region per PLE layer after the
    recurrent pairs, so the lane checkpoint, the verify snapshots and the commit carry it with no
    new code. A PLE stack with no recurrent block is refused by name (its history would have no
    rewind). A stack whose layout states plain norm gains is refused, as on the host.
  * A pass whose rows were never staged is refused by name, never run over stale codes. The
    interleaved bulk chunks refuse a PLE stack (they stage nothing yet; a Gated DeltaNet stack is
    refused there already). A bulk pass longer than 256 rows runs the branch 256 rows at a time,
    each piece resuming from the lane's history; a piece that keeps snapshots is refused.
  * Only a PLE stack opens the reader for PLE: DeepSeek's reader, its sites and its bits are
    unchanged (its stack names no PLE layer, so every PLE call returns before reading).

  Gates: `examples/ple-gate.rs` (ops) is the seeded stage gate, with its bar written before the
  run: widened rows bit-equal, the gain and the history (each verify snapshot too) within 1e-4
  relative L2 a row of the shared host body, the streams within 1e-5, and a pass in pieces within
  the stream bar (its bit-equality with the whole pass reported). The real-checkpoint half is the
  whole-model Qwen seam, which opens at N3. DeepSeek's Engram reads are held by the window's
  production A/B (c1 and c8).

### M. MoE, head and the sum

* **M1.** `stated_ffn` takes the router rule from the layout.
* **M2.** The shared expert's sigmoid gate through the shared combine's `shared_gate`.
* **M3.** NVFP4-Qwen16 experts in the stated FFN on the shared FP4 tile and the routed-format
  bodies; activations per the release's recipe (D127).
* **M4.** FP8 128-tile experts and dense for `qwen38-fp8` and `qwen36` on the tiled path.
* **M5.** The expert split (EXPERT_TILE 64 pad, FP8 uneven tiles) as layout split facts; the sum
  on the BF16 wire (D128: BF16 where the producer is BF16).
* Done when MoE stages match the crate per stage (before the bit change) and the `nvfp4-qwen@0-3`
  variants and GLM's stated FFN keep their bits.
* **Status (2026-11-28, M1-M2 on the host, `a0342c12`).** `moe.router = softmax`,
  `router_softmax = f32` and `shared_gate = sigmoid` join `HOST_RUNS`. The architecture's
  `selection_bias` becomes `StatedWiring::unbiased_router`: no `ffn.gate.bias` is planned or read,
  and the noaux selection runs over a zero bias, which is the plain top-k and the crate's own
  arithmetic. A stack that biases some routers and not others is refused. `shared_gate` plans and
  reads `ffn.shared_gate.weight` and scales the shared expert's row by `sigmoid(gate . x)` before
  the sum. Both are refused on a BF16 stream, where only the device walk runs.
  `moe.router_weights = logits` (the top-k weights cast to the logits' type) is N3's and stays
  refused.
* **Status (2026-11-28, M5's split facts).** The FP8 uneven-tile rule was already the layouts'
  fact (`qwen38-fp8` states `tile_rows`/`tiles` with `tile = 128`; GLM's `expert` dtype takes the
  quantizer's block). The NVFP4 pad was a Rust literal (`next_multiple_of(64)` in the tensor
  plan) and the engine plan launched the even 160-column share at TP 4, which is not the 192
  columns the rank holds. The `expert` tensors' split now takes a `tile` (`qwen38.toml` states
  `tile = 64`, the FP4 expert body's MMA tile): past one rank the share rounds up to it, zero
  filled, in both the tensor plan's rank shape and the MoE launch width
  (`layout::expert_tile`), so 640 columns are 192 a rank at TP 4, 320 at TP 2 and 640 at TP 1,
  the crate's `Shard::expert_width`. Decisions: an FP4 expert split over ranks whose layout
  states no tile is refused by name; a tile on an FP8 or BF16 expert is refused (they split on
  their own blocks); expert tensors that state different tiles are refused. The rank run of a
  padded share is still reported as none (W's loader decides how the fill is written). No other
  layout states the tile, so DeepSeek, GLM and Inkling plan as before. The BF16-wire sum (D128: BF16 where the producer is BF16)
  is device work and moves with M3.
* **Status (2026-11-28, M3 on the device, `89164c54`).** A routed layer picks its route from the
  description's score. The softmax top-k (Qwen's) runs the shared token router, the NVFP4 token
  expert passes from one `[experts][6]` pointer table with `[experts][3]` folded weight globals,
  the BF16 shared expert under its sigmoid gate and the f32 MoE combine, at the crate's arithmetic
  (W4A16 until N3). Any other score keeps the noaux choice and the block-scaled expert GEMV, so
  GLM's route is unchanged. Past one rank a padded expert share launches at the plan's padded width
  (`layout::expert_tile`), and the factor read for the folded global is one helper shared with the
  routed-format attach. Decided overnight, each refused by name on the softmax route: a selection
  bias, no top-k renormalisation, a route scale other than one, an ungated shared expert,
  quantised expert input and a SwiGLU clamp; the noaux route refuses a gated shared expert. The
  softmax route is held at the crate's arithmetic by the stage seam; no numerics probe is
  registered for it until N2 registers Qwen's configurations.
* **Status (2026-11-28, M4 on the device).** The softmax route carries its experts' form
  (`ExpertForm`): NVFP4 with the folded globals (M3), or E4M3 with the BF16 128 x 128
  inverse-scale grid, which is every expert of the FP8 release and the MTP stage of the NVFP4 one.
  The FP8 table is the crate's (six pointers an expert, codes then the scale grid, no globals), and
  the walk opens the token passes of each form its layers store once, on the shared
  `TokenExperts` role (`token_expert_{gate_up,down}_fp8`, the crate's own bodies), so the
  arithmetic is the crate's. A 128-tile FP8 share past one rank is its run of whole tiles, which
  the plan states (`split_tiles`), and the launch now reads that width rather than the even one;
  GLM's experts are sixteen tiles, whole at every world, so its width does not move. The dense
  FP8 projections already run on the tiled path (GLM's). The load and the run wait for an FP8
  release on the cluster; the MTP stage (D1) is the first FP8 expert the cluster can run.
* **D1's shape (decided overnight).** The whole-stack drafting rule (D129) is read as GLM runs it: every rank runs the stage, and
  its tensors split as a language layer's do (GLM's MTP heads and experts are split and reduced;
  doc 08 D1). So the MTP experts take the FP8 run split (`tile_rows`/`tiles`, 128), not `whole`
  as W1 stated, and the stage runs on the stated block body as one more stated layer with its own
  lane regions, between an entry (fold the streams, the two pre-norms, `fc_hidden` plus
  `fc_embedding`, widen) and an exit (its own head mixer, the shared head). The architecture's
  `replicated = false` for Qwen (the crate drafts with DFlash 2 at TP>1 and refuses MTP on a
  sharded rank) is a crate behaviour read from a config marker; the base route states the stage
  on every rank, and the crate keeps its refusal until S1. The base reads the stage's tensors from
  the plan's tensor list, which plans it at every world (`ArchitectureTensorPlan::
  served_and_stages`); the boot globals and the KV plan keep the crate's world gate until S1, and
  the crate's own served set (`served_and_mtp`) is unchanged.

### D. Drafting

* **D1.** Qwen's MTP as a stated draft stack on the GLM D1 machinery (fc_embedding, fc_hidden,
  pre-norms, its own hyper, a QSA layer, FP8-tile MoE), run on every rank and split as a layer
  (D129).
* **D2.** DFlash 2 through `SPARKFLASH_DRAFTER` with its target taps, at worlds 1/2/4.
* Done when drafted equals plain, the drafter is lossless, and acceptance matches the crate within
  noise (TP 1: MTP 28.3, DFlash 2 46.0 tok/s).
* **Status (2026-11-28, D1 built, `02da9c55`; not yet run on the device).** The stage is a copy
  of the language stack's sparse grouped-query block at its own index past the language blocks
  (`StageDraft` on `StatedDraftState`, chosen when no DFlash 2 directory is set). Its entry is one
  ops body, `StreamEntry` (the main row's streams normed over the whole width under the
  zero-centred `hnorm`, folded, the token's embedding normed under `enorm`, `e_proj + h_proj`,
  widened), replicated on every rank; the block runs split as a layer through the walk's own
  `run_block_stated`, which now takes the pass's segments and the stream it runs on; the exit
  folds through the stage's own `hc_head` into the greedy LM head. Decisions taken overnight:
  1. The fold is a layout fact, `draft_fold = "mean"` (the crate's default `1 / hc`; `"sum"` is
     the opt-out, and `speculation.mtp_fold_scale` still overrides). It is unverified against the
     producer: N1's capture checks it.
  2. A verify seeds the stage over the pass's rows, where the crate seeded only prompt chunks. The
     positions a chain drafted then hold the model's rows rather than the stage's own guesses
     (the crate leaves the second draft's position uncached), which can only change acceptance,
     never the output; the acceptance row against the crate decides whether it stays.
  3. A segment whose previous row the lane's ring no longer holds (a reused or rewound prefix)
     enters on a zero row, as position 0 does.
  4. The chain's depth is `speculation.depth`, else two (the crate's chain). Drafts carry no
     confidence (1.0): the chain is greedy, as the crate's.
  Left for D1: the device gate (drafted equals plain, lossless, acceptance against the crate),
  which needs S1's base route for Qwen.
* **Status (2026-11-29, the release's U8 codes, `1d81849a`).** Window qd7, the first Qwen3.8
  NVFP4 serve on the base at TP 4, refused in the combine. The routed experts' ModelOpt codes
  are stored as `U8`, and the checkpoint-header binding gave that dtype no format. The shard then
  read as a format of None, and `geometry_from_plan` reads None as the released MXFP4 (group-32
  E8M0 scales), which disagrees with the plan's NVFP4 group-16 bytes. The shared
  `sparkflash_device::converted::stored_format` now maps the ModelOpt stored dtype to the expert's
  routed format, and only when that format's values are E2M1. `tp4_resident::tensor_format` calls
  the same function, so the two bindings cannot drift. A `U8` outside a routed expert still has
  no format. Test: `modelopt_u8_codes_bind_in_their_routed_format`. The crate leg of qd7 passed
  (6 of 6 greedy, 72.6 tok/s). The base legs run again in qd8 (TP 4) and qd13 (TP 1).
* **Status (2026-11-29, windows qd8 and qd13).** The crate's reference rows on the same tip:
  TP 4 greedy 6 of 6, 69.6 tok/s (qd8); TP 1 plain 17.8, "MTP" 48.7 and DFlash 2 48.9 tok/s, the
  drafted turns identical to plain on 6 of 6 (qd13). The "MTP" leg drafted with DFlash 2: the crate
  takes the DFlash 2 snapshot from the hub cache on its own when `SPARKFLASH_QWEN4_DFLASH2` is
  unset (laptop run l4's trace, below). The base legs did not reach a turn:
  * TP 4 (qd8) refused at the bind: `layers.0.ffn.experts.0.w1.weight: arena slice is 245760
    bytes but this rank's planned payload is 204800`. Once the codes' format was known, the plan
    padded each expert share to its tile (160 columns read, 192 held), and the bind's byte rule
    expected the bytes read. Fixed in `9c895d4f`: one helper, `planned_slice_bytes`, takes a
    padded share at its fill's bytes and refuses a plan that holds the share as read.
  * TP 1 (qd13) panicked at the open: `block 0 claims no tensor ending .ffn.gate.bias`. A softmax
    router has no bias, and the bind claimed one for every routed block. Fixed in `bf8517cd`: the
    bias is claimed, and `attach_router` reads it, only when the description's
    `unbiased_router` fact is false.

  Both legs run again in window gd7c (at `8b2ba89b`): TP 4 plain and MTP, then TP 1 plain, MTP and
  DFlash 2 against qd13's crate rows.
* **Status (2026-11-29, window gd7c).** Neither leg reached a turn, on two new refusals:
  * TP 4 refused at the NCCL bootstrap: `the bootstrap gather's plan digest differs by rank
    (rank 0 sent 0xe1c5eecb, rank(s) [1, 2, 3] differ)`. The MTP stage's FP8 experts split as
    runs of whole tiles (`tile_rows`/`tiles`), five tiles 2/1/1/1 over four ranks, and
    `plan_hash` hashed each rank's `(first, count)`, which is that rank's slice, not the plan.
    The hash now covers a run by its presence only. Test: `an_fp8_expert_share_is_a_run_of_whole_tiles`
    asserts one digest on all four ranks. Plans without runs (DeepSeek, GLM) hash as before.
  * TP 1 refused in the forward loop: `the rank plan does not carry norm.weight`. A low-rank
    stack states no final norm (its head folds through `hc_head`, and `bind_rank_tail` binds
    none), but the loop's run-scope cache read it for any head. It now reads it only where the
    stack is not low-rank. The release seam's head, which norms, refuses by name when none is
    cached.
* **Status (2026-11-29, Inkling in window gd7c).** The release converted through the base at
  world 4 (512 s, 93 GB a node). Both base legs, and the second shape at worlds 1, 2 and 4,
  refused at the forward loop's open: `the plan states no stored format for layer 0's shared
  expert`. The loop gathered a shared expert for every layer, though Inkling has none and the
  device staging beside it already stages none for such a stack. The gather now follows the same
  condition (`n_shared_experts >= 1`), and the release seam's per-layer read still refuses a
  layer without one by name.

* **Status (2026-11-29, window m5qb2, at `c12e6785`).** Every Qwen base leg (TP 4 plain and
  MTP, TP 1 plain, MTP and DFlash 2) panicked at the layer device's open: `forward open: block 0
  claims no tensor ending .attn_norm.weight`. The open checked each block norm's encoding for the
  release seam's kernel, and a low-rank stack claims its sublayer norms as `hc_attn_norm` and
  `hc_ffn_norm`, with no `attn_norm`. A stated stack runs no seam kernel over a block norm; its
  walk reads each norm under its own claim and `stated_vector` refuses one that is not BF16. The
  check now runs over the release walk's layers only (none for a stated stack, as the seam cache
  beside it decodes none). `layer_root`, which cut a block's root from its `attn_norm` claim, now
  cuts it from any of the block's claims.
* **Status (2026-11-29, TP 1 on the laptop, runs l1-l3, at `d13c9c14`).** The owner offered the
  laptop (one RTX Spark N1X, CUDA 13.4) for TP 1, so the cluster windows no longer carry the TP 1
  legs. Both sides ran on the laptop, so the compares lean on no cluster record. The checkpoint
  converted at world 1 in 583 s (76 GB).
  * l1 ran the crate's legs: plain 19.3, "MTP" 53.9 and DFlash 2 54.1 tok/s, the drafted turns
    identical to plain on 6 of 6. The base's legs did not boot. Since `5601d7f2` a one-rank base
    opens an NCCL communicator over the one-rank transport, and the laptop's server had no NCCL on
    its library path. The console sets the path itself. l2 and l3 point it at the laptop's own
    copy (2.32.3, the cluster's file). Follow-up: a one-rank group should not need the library.
  * l2: the base refused a kernel image at the open. The laptop's CUDA 13.4 compiles
    `b12x_mxfp8_gemv_m1_sm121` to bytes other than the cluster-built baseline pins. This is the
    known laptop-only `kernel_baseline` gap. l3 sets the code's explicit escape,
    `SPARKFLASH_UNPINNED_SECOND_SHAPE=1`, and the open manifest still records each image's
    sha256.
  * l3, the base: "plain" 26.2 tok/s, MTP 26.0, DFlash 2 47.1. MTP and DFlash 2 equal the
    "plain" leg on 6 of 6 turns. The "plain" leg drafted with MTP: it ran 70 steps for about 140
    tokens, an accept length of 2.0. The device serve's epoch set `SPARKFLASH_DSPARK=1`
    unconditionally and overwrote the window's `SPARKFLASH_DSPARK=0` (fixed in `a0db3b85`: the
    epoch sets it only when the caller set neither drafting switch). l8 ran the true plain leg as
    `SPARKFLASH_DRAFT=0`: 19.7 tok/s, accept length 1.000 on every turn, against the crate's 19.3.
    So the base is level with the crate on plain decode. The true plain turns equal l3's MTP and
    DFlash 2 turns on 6 of 6, so both drafters are lossless on the base.
  * The base's turns are not the crate's: 0 of 6 match. Two turns differ by a word inside the
    reasoning after a few hundred characters ("maybe" against "common"). Section 2 rule 7 holds
    each stage within the seam tie band, not at the crate's exact bits, so this is inside the
    bar. The served gate decides it.
  * The base streamed its reasoning and `</think>` as answer text. The device driver started a
    reply in the reasoning channel only when the prompt ended on `<think>`, and Qwen's template
    opens the block as `<think>\n`. Fixed in `ce62e307`: `PromptCodec::opens_thinking`. The
    default is the old test, so GLM, DeepSeek, Inkling and Dory are unchanged. Qwen's codec
    matches its own spelling. Test:
    `a_thinking_prompt_opens_the_reasoning_channel_and_a_closed_one_does_not`.
  * MTP. Over 662 steps at depth 2 the base accepted 1.01 drafts a step (0, 1 and 2 accepted on
    219, 220 and 223 steps), so the first draft lands about 67% of the time. l1's crate "MTP" 53.9
    drafted with DFlash 2: the crate's loader takes the DFlash 2 snapshot from the hub cache when
    `SPARKFLASH_QWEN4_DFLASH2` is unset (l4's trace showed the block's seven drafts). l5 ran the
    crate's real MTP head (an empty `HF_HUB_CACHE`, so it logs "no draft head"): 27.5 tok/s
    against its plain 19.3, 6 of 6 turns equal to plain, and 697 of 1394 drafts accepted. That is
    50% a draft at depth 2, the base's rate. So the base's acceptance matches the crate's, and the
    done-when bar holds for MTP. Speed: the base's MTP 26.0 against the crate's 27.5 (-5%), with
    plain level (19.7 against 19.3).
  * DFlash 2: the base 47.1 tok/s against the crate's 53.5-54.1 (l1, l6; -12%) on adaptive depth.
    Acceptance is the crate's: the base 2.68 drafts a step (977 over 365 traced steps), the crate
    2.74 (1019 over about 372, l6). The base's step is about 78 ms against the crate's 70.
  * Where the drafted step goes (l7, l8: `SPARKFLASH_STAGE_TIMING=1`, which itself costs about
    15%, 16.8 against 19.7 tok/s plain). Decode milliseconds a step on the base:

    | kernel | plain (l8) | MTP (l7) | DFlash 2 (l7) |
    | --- | --- | --- | --- |
    | `token_gemv_tiled_bf16_parts` | 38.3 | 52.9 | 43.7 |
    | `token_expert_gate_up` | 4.3 | 9.4 | 13.2 |
    | `token_expert_down` | 2.6 | 6.4 | 10.1 |
    | `token_gemv_tiled_e4m3` (the drafter) | - | - | 5.3 |
    | `bulk_gdn_scan` | 0.8 | 1.8 | 3.0 |

    The routed experts grow with the verified rows (each row reads its own experts), which is
    inherent. MTP's BF16 GEMV grows 14.6 ms over plain: two sequential draft passes, each a
    projection pass of its own, where DFlash 2 drafts its block in one. Rule 4's no-regression bar
    is the four-node speed table (section 5); this TP 1 gap is recorded as a lever, not a miss:
    the per-row expert GEMV at verify widths (16 rows for DFlash 2) is where a grouped MMA would
    pay.
  * DFlash 2: the base 47.1 tok/s against l1's crate 54.1 (-13%), on adaptive depth. The base
    accepted 2.68 drafts a step over 365 traced steps (0 on 90, all 7 on 70). l6 traces the
    crate's DFlash 2 acceptance on the same prompts.
* **Drafter lane state (2026-11-30, window m5qs27).** A drafter's lane state that lives beside the lane's
  memory follows prefix reuse. DFlash 2 accepted 2.3-5.2 a step at four lanes until one
  22,131-token prompt wrapped a lane's ring (2,056 positions: the 2,047-position window, one, and
  a block); afterwards every turn accepted nothing (29.6 tok/s). An adopted lane took the source
  lane's target memory but not its rings, and a commit from a position past 0 resets nothing, so
  the block's attention read slots another turn wrote. Each lane now keeps the span its rings
  hold for its sequence (`RingSpan`: from the last commit's end back one ring, never before the
  position the sequence resumed from); an adoption copies the source's rings and span, and
  `q4d_attn` takes the span's floor and reads no slot before it. A lane resumed past another
  turn's slots drafts from its own positions only, and refills its window as it goes. GLM's MTP
  latents (position-indexed, beside the lane's memory) are copied the same way; MTP resumes no
  later than the latents the source holds, and its seed writes no latent before an adopted start.
  Lossless; a floor of 0 is the old launch's bits.
* **Status (2026-11-30, windows m5qs29-m5qs31: the bulk plan's items).** After the drafter lane state moved with the lane, DFlash 2
  still stopped drafting for good (every draft 0, its probabilities NaN, each token verified
  alone: 29.6 tok/s) once any prompt chunk ran more than about half the bulk state's rows. At
  4096-row chunks a 2,038-row pass left it drafting and 2,159 rows did not; at 1024-row chunks
  the warm-up's 1,024-row pass broke it from the first turn; at 2048-row chunks a 3,696-row
  prompt failed in `block_prefill_bf16_wide` (CUDA 700). The ring clamp of `f1494608`
  (`Dflash2Config::ring_commit`: a pass longer than the rings commits only the positions they
  keep) is a correct bound, but its commit message is wrong to call it the cure: acceptance did
  not move. m5qs31 ran rank 0 under compute-sanitizer memcheck, and `moe_plan` wrote past a
  9,488-byte list: the main model's bulk plan, not the drafter. The plan's items were reserved
  for the q8 tile's 128-slot cut (`tiled::grouped_items`: 593 items for 1,024 rows of ten slots
  over 512 experts), while Qwen's held NVFP4 walk cuts 32-slot items and tells the kernel it may
  write `moe::grouped::items` of them (832). A chunk wide enough to need more than 593 items
  wrote the rest over `item_count` and the allocations after it, the drafter's among them.
  `plan_items` now reserves the larger cut; m5qs32 checks DFlash 2 after long prompts and at
  1024- and 2048-row chunks.

### N. Numerics

* **N1.** `scripts/producer-capture.py` learns Qwen (HF BF16 for 3.8 and 3.6; the ModelOpt NVFP4
  path for the release's activation recipe, D127). Captures send temperature 0.
* **Status (2026-11-29, N1 built: `364fc2ff`, `2589fa60`; the capture runs in window nc1).**
  The script takes the producer's class from a table of the model types it runs (`glm5_next`,
  `qwen4_exp`) and refuses any other by name. The ModelOpt NVFP4 release has no loader in the
  producer's `transformers` for its class, and widened to BF16 its routed experts (126.6 GiB) and
  n-gram table (95.4 GiB) fit no node, so `--modelopt w4a4|w4a16` (`scripts/modelopt_stream.py`)
  builds the producer's own model on the meta device, loads the other 9.2 GiB as stored (cast to
  BF16, as `from_pretrained` would) and replaces two modules:
  * each layer's experts by the producer's own loop (one-hot hit list, `linear`, chunk,
    `act(gate) * up`, `linear`, `* top_k_weights`, `index_add_`), each hit expert read from the
    memory-mapped checkpoint and dequantized as E2M1 code x E4M3 group scale x `weight_scale_2`.
    The GEMMs run in f32 and round to BF16, the producer's linear output type;
  * the n-gram table by a gather over its 128 FP8 shards, a row `fp8 x weight_scale` rounded
    once to BF16, so a prompt reads its few hundred rows and nothing else is resident.

  `w4a4` is the release's recipe (D127): every expert GEMM input takes ModelOpt's NVFP4 fake quantization with
  the stored `input_scale` (block scale `amax / (6 x input_scale)` held as E4M3, E2M1 rounding
  ties to even), and blocks whose scale clamps at 448 are counted. `w4a16` reads the inputs
  unquantized, which measures the recipe's own share. Gate and up keep their own stored input
  scales. A ModelOpt checkpoint without the flag is refused by name, and so is any tensor the
  build leaves on the meta device outside the vision tower.

  Decision (overnight): the device's logit rows are not available for this capture, since TP 4
  refuses prompt logprobs. So the comparison is a served greedy turn teacher-forced through the
  producer (`--capture-served` writes a `sparkflash-served-tokens/1` document). Its verdict is the
  producer's argmax at every completion position against the served id, and the report records
  that L2 and NLL were not measured. That is a weaker check than the GLM capture's rows, and it is
  labelled as weaker rather than presented as the rule-2 bar. The rows bar needs a device logit
  dump at TP 4, which is not built. The helpers' tests are `scripts/tests/test_modelopt_stream.py`
  (8 pass in the producer venv). The first capture is window nc1, served ids from the base and
  from the crate.
* **N2.** First registrations for Qwen3.8 FP8 and Qwen3.6; monitors decided.
* **N3.** The bar and the report are written before the bit change (section 5).
* **Status (2026-11-30, N3's host oracle).** The host runs Qwen3.8's stated facts in the
  producer's types (`described::host_typed_runs`: HOST_RUNS and the fifteen CRATE_ARITHMETIC
  facts); the device plan still runs them the crate's way and opens them only under
  `SPARKFLASH_CRATE_ARITHMETIC=1`, which the device move retires. The type map, from
  `$ref/modeling_qwen4_exp.py`:
  * The stream is BF16 (`hyper_connection.stream_update = text_config.dtype`, 1305-1315): the
    low-rank mix, fold and injection round where the producer's ops return BF16; the mean pool
    sums in f32 and rounds once (1017-1048). The GDN's beta is `bf16(sigmoid)`, its convolution
    and SiLU BF16; the GQA rotary BF16, its scores f32 and probabilities BF16.
  * The PLE branch is a BF16 chain (1197-1272), and the per-layer table's rows round to BF16 on
    a typed stream.
  * The router's linear returns BF16 logits; softmax, top-k and the renormalized shares run in
    f32 and each selected weight returns to BF16 (`.to(logits.dtype)`, 984-990; `typed_router`,
    keyed on `router_weights = logits`). The shared expert is `bf16(sigmoid(bf16(gate x)))` times
    its BF16 output (1003-1014).
  * The experts' NVFP4 inputs take ModelOpt's static W4A4 rule (`ActivationRule::Nvfp4Static`,
    `quant::nvfp4_static_row`): per 16-block `e4m3(min(amax / (6 x input_scale), 448))` times
    `input_scale` steps the E2M1 codes, a zero step writes zero, and the output returns to BF16.
    Gate, up and down read their own `input_scale` (`{base}.w1/.w3/.w2.input_scale`); split
    gate/up scales on an interleaved `w13` are refused by name. The MTP's FP8 experts (group 1)
    take no activation rule.
  * The head's logits are BF16 (`lm_head.logits = text_config.dtype`, 2530).

  Decided here, under the producer's-types rule (D124) and the release's activation recipe (D127):
  * f32 attention scores with BF16 probabilities; the expert sum in f32, rounded once (the
    producer's `index_add_` on a BF16 buffer rounds per add, which order-dependent hardware
    atomics do not reproduce either); the producer's QSA tail as written.
  * Qwen3.6 states neither new fact: its stream's home is step 6's decision (it has no
    hyper-connection fact to carry it).
  * Under the opt-out the host and device both keep the crate's f32 stream and W4A16, so a
    crate-arithmetic run compares like with like.

  Tests: `nvfp4_static_steps_by_the_block_scale_times_the_input_scale`,
  `a_static_activation_reads_three_scales_and_rounds_on_a_typed_walk`, and the value table's
  `bf16_stream`/`typed_router`/`bf16_logits`/static-layer counts in `engine_plan.rs`; the
  Qwen3.8 parse pins moved by the two layout facts alone. Left: the producer comparison at the
  release's shapes (the N1 capture with `--modelopt w4a4`), then the device kernels.
* **Status (2026-11-30, N3 on the device: `d7b28bb5`, `2e017cec`, `e25eab52`, `46da110e` and the
  open commit).** The stated walk runs the fifteen facts in the producer's types, and the device
  opens Qwen3.8 without `SPARKFLASH_CRATE_ARITHMETIC=1` (the opt-out still runs the crate's way on
  both walks). The device's pieces:
  * the low-rank mix, injection and fold round where the host's do; the GDN chunk takes the BF16
    beta, convolution and SiLU (`d7b28bb5`);
  * GQA's BF16 rotary and probabilities over f32 scores, and the typed mean pool (`2e017cec`);
  * the PLE chain in BF16 (`e25eab52`);
  * the router's held logits, the held gate/up (`bf16(bf16(silu(g)) x u)`) and down passes, the
    static rule on both expert inputs (`epilogue_quantize_nvfp4_static_rows`), and the held
    combine: each output times its BF16 weight, summed in ascending expert order in f32, plus
    `bf16(shared x bf16(sigmoid(bf16(gate))))` (`46da110e`);
  * the head's BF16 logits on the width-free head; the rows-family head refuses `bf16_logits` by
    name (it has no held projection);
  * the MTP stage's FP8 experts on held FP8 passes, no activation rule. The stage's entry (norms,
    fold, eh projection) stays on the hyper arm's f32 kernels: the host oracle runs no draft
    stage, drafting is lossless, and the entry's types move acceptance only.

  Decided here (recorded for the owner):
  * The release states one input scale per matrix kind a layer (every expert's gate/up scale is
    its up scale, and the down scales agree); a layer whose experts' scales differ is refused by
    name, since the kernel reads one scale a pass.
  * **D136.** At TP > 1 each rank's held combine rounds its own partial before the reduce, as GLM's held
    combine does (the BF16 wire, D128): one more BF16 rounding than the producer's single sum, measured
    by the drift check below and not separately.

  The bar, written before the run (section 5, unchanged):
  1. `served-gate.py` coherent, plain and drafted, greedy and sampled, the crate's own failures
     only.
  2. The producer comparison (`producer-capture.py --modelopt w4a4`, teacher-forced on served
     greedy ids from the base and from the crate): the base's served ids sit no further from the
     producer's argmax than the crate's do.
  3. Drift against `qwen38-tp4-sm121a.json` and the anchor: top-1 at least 98 %, mean |delta NLL|
     at most 0.02 nat.
  4. Speed on alternated fresh boots against the crate: prefill at about 18k tokens and decode,
     the base at or above the crate.

  Device gates before the serve: `activation_rules_device` (the static rule bit for bit, wide and
  typed), `gqa_typed_device`, `ple-gate`, `lowrank-hyper-gate` and `token-experts-typed-gate`
  (each with its bar in its header).
* **Status (2026-11-30, window m5qs25, `0c0a1afb`, the grouped held prefill).** Both device gates
  pass (`token-experts-typed-gate`, `activation_rules_device`). Against the bar:
  1. Served gate. Greedy 6 of 6 coherent under MTP (44.5 tok/s), true plain (33.8) and DFlash 2
     (29.5); plain, MTP and DFlash 2 identical on all six turns. Plain lanes pass (78.6 tok/s four
     at once). MTP lanes fail: three of four lanes differ from their alone runs, and two runs of
     four differ (768 against 706 tokens), under crate arithmetic too, so the cause is in the
     multi-lane verify, not the bit change. A verify pass of four lanes at depth 3 holds 16 rows,
     the first width that reaches the two-shot all-reduce (`TWO_SHOT_ROWS`) and the grouped GEMV
     past 8 rows; plain four (4 rows) and one lane at depth 3 (4 rows) reach neither. m5qs26
     splits it. Turns and interleave fail as they do on the crate.
  2. Producer comparison (`--modelopt w4a4`, served greedy ids, 24 positions each): the base's
     capital prompt 24 of 24, count 23 of 24. The crate's capture answered 503: its group engine
     reports no generated ids. The capture now re-tokenizes the served text in that case and says
     so in its line and document; m5qs26 takes the crate's side.
  3. Drift over 972 teacher-forced tokens against `qwen38-tp4-sm121a.json`: top-1 96.71%
     (m5qs24: 96.91%), mean |delta NLL| 0.0334 nat (mean delta +0.0068), mean KL lower bound
     6.9e-3; the anchor gives 96.66% and 6.8e-3. **Both bars are missed (98%, 0.02 nat)**,
     recorded for the owner and not moved.
  4. Speed (alternated boots; crate boots draft with DFlash 2 from the hub cache):

     | row | base | crate |
     |---|---|---|
     | prefill, ~20-25k uncached | 1,083-1,119 tok/s | 1,521-1,563 |
     | greedy decode, MTP | 44.5 tok/s | |
     | greedy decode, DFlash 2 | 29.5-29.7 | 74.3-75.6 |
     | greedy decode, true plain | 33.8 | |
     | four lanes at once (plain / MTP / DFlash 2) | 78.6 / 80.0 / 61.2 | 79.8 (DFlash 2) |

     The base's DFlash 2 accepted nothing at TP 4 (accept length 1.000 on every request), so it
     ran under plain; MTP accepted 2.0-2.6 a step. Both speed rows miss the bar; m5qs26 takes the
     decode and prefill ledgers and the crate's true plain row.
* **Status (2026-11-30, window m5qs26, `585a24ee`, the lanes split and the ledgers).**
  * Lanes. Four MTP lanes with the two-shot all-reduce off still failed (lanes 0, 1 and 3 differ
    from their alone runs; two runs of four agree with each other; 44.6 tok/s alone, 82.8-83.8
    four at once). Depth 1 (eight verify rows) passed at 43.6 and 85.7-88.1. The reduce is
    row-invariant; the PLE branch's key and value projections were not: built `exact = false`,
    they took the FP8-input bulk tile past eight rows. Decided here: a decode or verify pass keeps the row GEMV's bits.
  * DFlash 2. Booted without m5qs25's opening one-token 20k request, DFlash 2 accepts 2.3-5.7 a
    step under crate arithmetic (greedy 83.5 tok/s, four lanes) and typed (78.9 at one lane;
    the crate 74-76). Both m5qs25 boots opened with that request and accepted nothing after it;
    m5qs27 sends it mid-boot to name the trigger.
  * Ledgers, base true plain with stage timing: decode 25.2 tok/s (timing costs ~25%; m5qs25
    without it 33.8), 48% of decode kernel time in `token_gemv_tiled_bf16_parts`. Prefill of a
    22,131-token uncached prompt 1,151 tok/s; of 16.9 s of kernel time, 4.6 s in
    `token_gemv_tiled_bf16_parts` and 2.8 s in `block_prefill_exact_bf16`: the low-rank mix's
    projections kept the row GEMV's bits inside the chunk, the up projection (320 columns) a
    grouped GEMV at a time. Decided here: a prompt chunk takes the bulk tiles.
  * The crate, true plain: greedy 6 of 6 at 30.0 tok/s, the same prompt 1,619.7 tok/s.
  * Producer comparison, the crate's side (`--modelopt w4a4`, its served text re-tokenized):
    capital 24 of 24, count 21 of 24; the base's (m5qs25) 24 and 23. The base sits no further
    from the producer than the crate: bar 2 passes.
* **Status (2026-11-30, window m5qs27, `0df5b007`, the PLE row rule and the bulk low-rank mix).**
  * MTP (typed, four lanes): greedy 6 of 6 coherent at 48.2 tok/s; lanes pass greedy (45.7 alone,
    80.2 and 85.7 four at once) and sampled (41.8; 74.9 and 73.9). The row GEMV rule holds.
  * Turns fail, as they do for every crate reference in the m4 battery (GLM, Inkling, dense) and
    for the Qwen crate (m5qs24); only Dory passes. Recorded gate-wide. On the base, plain's second
    turn equals its cold run; reuse covers the first turn's prompt (36 of 109 cached) where the
    crate hits 84 on "four"; "think four" differs from cold in two of four, the bulk-against-row
    bit split the bulk mix keeps.
  * Drift (bar 3), teacher-forced, the base typed against the crate's reference: top-1 97.43%,
    mean KL 6.158e-3; against the anchor 97.67%, 6.246e-3. The 98% bar is missed; recorded for the
    owner, not loosened. The owner took it as met on 2026-11-30 (D149: Qwen3.8 NVFP4's 97.43% drift accepted).
  * Speed (bar 4), true plain: decode base 33.6 tok/s against the crate's 30.8 (passes); prefill
    of a 22,131-token uncached prompt 1,578 and 1,563 tok/s against the crate's 1,562 and 1,974
    (offset 0 ties; offset 480,000 trails). Prefill is not met. MTP prefill 1,546 and 1,540.
  * DFlash 2 (four lanes): greedy 78.9 tok/s at accept 2.3-5.2, unchanged after a one-token
    request (79.6), and accept 1.000 everywhere after the 22,131-token prompt (29.6; lanes 61.3).
    Prefix reuse did not carry the drafter's rings, and a commit past 0 never reset them: the
    lane drafted from another turn's slots. Decided here: a resumed lane carries its drafter's lane state; m5qs28 re-checks.
* **Status (2026-11-30, windows m5qs32 to m5qs34: DFlash 2, the chunk width and the row split).**
  * DFlash 2 after `386af9f8` (the bulk plan's items): one lane accepts 2.46 a step (56.4-57.4
    tok/s) fresh and after prompts of 6,600 to 30,000 characters, at 1024-, 2048-, 4096- and
    8192-row chunks, split or whole. At four lanes greedy is 6 of 6 at 78.9 tok/s before a
    22,131-token prompt and 79.6 after it, accepting 2.3-5.2 a step after it; lanes pass (67.9
    alone, 100.6 and 112.6 four at once). The plan's items were the whole cause.
  * Chunk width, plain, whole chunks (24.6k / 22.1k / 19.2k-token prompts, tok/s): 2048 1,457 /
    1,456 / 1,409; 4096 about 1,563 on the 22.1k; 8192 1,620-1,629 / 1,570; 16256 1,620 / 1,627 /
    1,525. 8192 is Qwen's width (D152: Qwen3.8 NVFP4's 8192-row chunks); 16256 buys nothing.
  * Why the base trailed the crate: the crate splits a prompt chunk's rows over the ranks (its
    sequence-parallel prefill, MR !205), and the base ran Qwen's chunks whole on every rank. The
    base has the same split, but it was keyed to GLM's manifold residual (`stated_splits_rows`),
    and the paired walk is refused by Qwen's GDN scan, so Qwen fell off both. The lesson is the
    owner's: a model moving onto the base takes its crate's speed features up front, by widening
    the base's own mechanism; a base gate keyed to one model's shape is a bug, not a fallback.
  * The row split (`05aee0de`), m5qs34 at 8192-row chunks, same window: split 2,006 /
    1,993 / 1,924 and again 1,983 / 1,992 / 1,903, whole 1,614 / 1,611 / 1,545: +24%. The crate
    took 1,562 and 1,974 on the 22.1k prompt in m5qs27 (4096 rows, its cap). Bar 4's prefill is
    met; decode was met in m5qs27 (33.6 against 30.8 tok/s).
  * The split's bits: greedy 6 of 6 identical to m5qs27's plain (these prompts take the row
    walk, below the split); MTP 6 of 6 identical to plain; lanes pass (greedy 45.3 alone, 83.5
    and 83.3 four at once; sampled 41.3, 72.0 and 76.6). Drift against the crate's reference
    97.53% top-1, mean KL 6.222e-3 (m5qs27: 97.43%); against the anchor 97.77%, 6.293e-3 (the
    crate's reference: 97.67%). Bars 2 and 3 hold. Turns fail as before, gate-wide.
  * Not ported: the crate's overlapped halves (one half of a chunk's rows on an urgent stream
    while the other half's collective runs). The bar is met without them.

### S. Serving and the deletion

* **S1.** The three arms take `Route::Base`; the `SPARKFLASH_QWEN4_*` aliases map onto the base's
  fields; `QWEN4_PREFILL_PARTS` becomes a profile field or goes with the crate's prefill; the stale
  `QWEN4_FUSE_SPEC` leaves `bench_serving.py`.
  * Status (2026-11-28, overnight): `QWEN4_FUSE_SPEC` is gone from `bench_serving.py` and the
    model doc (a733b30c). The aliases already map onto the base's fields (`ENV_OVERRIDES` in
    `profile.rs`: `PREFILL_CHUNK`, `PREFILL_MMA`, `MTP_FOLD`, `DFLASH2`, `PROF`, `PROBE`).
    Decision: `QWEN4_PREFILL_PARTS` goes with the crate's prefill at S5; the base's prefill has no
    parts switch to map it onto. The route flip waits for the device gate (D1): flipping the
    three arms empties `TYPED_PACKS`, which retires the crate's serving, so it lands once the base
    serves Qwen coherently. Until then the base serves Qwen through `SPARKFLASH_ON_BASE=1`.
* **S2.** The codec and the dynamic arm's codec move to model-neutral homes; the device keeps
  refusing images (Qwen's tower was never served).
  * Status (2026-11-28, overnight): done. The ChatML codec is `sparkflash_api::qwen_codec` and its
    image front end `sparkflash_api::qwen_vision`, beside GLM's; both take the checkpoint's
    `Architecture` from the caller, so the two constructors that read the crate's carried
    configuration went. The dynamic arm (Qwen and Dory's ChatML) and the pack build the codec from
    there. The image key keeps its prefix and the plan its budget (65,536 pixels to 576 cells), so
    a canvas plans and keys as before. The crate keeps only the host tower and its patchify. The
    two released descriptions moved to `models/configs/` with GLM's, so no outside test names the
    crate's directory for them.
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

Version 3 of Inkling is its one bit change: the release's activation recipe (D127), BF16 where the producer is BF16 (D128), the reorders onto shared
bodies, the BF16 wire and the base's decode body, together. Each bit-neutral step is held by
device equals host on an `inkling` synthetic variant at worlds 1, 2 and 4; the real checkpoint is
world 4 only.

* **V. Values.** The value table reads Inkling's parts (block residual, relative attention, short
  conv, router rule, softcaps, `final_logit_softcapping`, `unpadded_vocab_size`, `embed_norm`, the
  w13 interleave), none of which is in `models/layouts/inkling2.toml` today: they are parsed in Rust
  (`sparkflash-model/src/architecture.rs`, the crate's `config.rs`). The per-range format list
  (`nvfp4@0..=39`, `mxfp8-row@40..=47`) and the expert split become layout statements.
* **Status (2026-11-28, V's values).** The layout already applied the block residual's query
  counts and normalisation, the relative attention's bias, sink, gate, width, extent and clips,
  the conv kernel and the softcaps. It now also applies the value norm
  (`use_value_norm_no_gamma`), the log scaling (`log_scaling_n_floor` with
  `log_scaling_alpha`, refused as a slope without a floor), the head's softcap
  (`final_logit_softcapping`) and the unpadded cut (refused outside the vocabulary), and carries
  as wiring: the conv kinds (sliding keys and values static, full ones dynamic, the branch
  outputs static), the router (`sigmoid`, a learned selection-only bias, the selected scores'
  shares under `route_scale`), w13's interleaved gate/up rows, the softcapped SiLU's sigmoid
  over the uncapped gate, the embedding's RMSNorm and log scaling on full layers only. Each is
  cited to the crate's reference lines, the only published reference for this producer. The
  released parse moved by the ten carried facts alone.
* **Status (2026-11-28, V's expert split).** The layout states the served intermediate split
  with two new stacked split kinds, `stacked_rows` (axis 1) and `stacked_columns` (the
  last axis): every rank holds every expert's even run of the 2,304 intermediate columns, w13 on
  its interleaved gate/up rows in whole pairs (`tile = 2`), w2 and its block scales on their last
  axis in whole contraction blocks (`tile = 8` packed NVFP4 bytes, `tile = 32` MXFP8 columns), the
  amax vectors and outer scales whole. Decisions: a stacked split's tile is the block a run must
  be whole multiples of, and a run that is not is refused by name rather than rounded (the
  crate's config check, per tensor); no world the 48 heads divide over reaches that refusal for
  the released widths. The crate's layout equality test now compares against the arm's
  `ExpertSplit::Intermediate` plan (it ran against the expert-parallel default before); it builds
  on the lead.
* **Status (2026-11-28, V's format ranges).** The moe part states
  `expert_formats = "nvfp4-inkling@0..=39, mxfp8-row@40..=47"` in the joint spelling DeepSeek's
  joint declaration already uses (`quantization.expert_formats`, the plan's authority above the
  dtype container), and the stacked expert tensors select by `when.expert_format` instead of
  literal layer lists. Decisions: the statement fills the per-layer list, the expert format and
  the range list at parse, so a config-only parse no longer reads every layer as folded NVFP4;
  a gap, an overlap, a range past the stack or a name that does not read back as the same stored
  format is refused by name; `hf_quant_config.json`'s groups are checked against the statement
  and a disagreement is refused, not followed; and the NVFP4 tensor-wide convention is read from
  the group's own `weight_scale_format` (`amax_denominator`), not from whether the stack is
  Inkling's. The released parse moved by those fields alone (with them reset to the config-only
  reading it hashes to the previous pin). A group's tensor is a layer's routed experts when the
  layout describes that name as the language stack's `experts` role, which retires the
  `model.llm.layers.` prefix `apply_quant_config` held, and the attention tensors in the BF16 group
  no longer touch the per-layer list. V is complete.
* **R. Block-attention residual.** A residual axis on the stated steps {manifold, low rank, block
  attention}; the seam's entry is the softmax mix over the summaries and the partial, its leave the
  sum, the whole-width conv and the add or the reset-and-push at a block start. The per-row summary
  workspace lives in rows scratch. Inkling's forms join the host runs, so the base has a host
  reference; the crate's forward checks the twin bit-equal at f32.
* **Status (2026-11-28, R1).** The mix and the leave are one host body,
  `sparkflash_weights::block_residual::{mix, leave}`: f32, each dot product in index order from
  zero over `sqrt(hidden)`, the softmax over the stack in the summaries' order then the partial's,
  the optional gain-free RMS on every entry first. The crate's `block_residual` stays as the frozen
  twin (it is the reference the base is held to, so it is not rewritten onto the shared body), and
  a crate test holds the two bit-equal over depths 0-8, banks of one and three rows, and both
  normalize settings. Two readings the walk must keep: layer 0's attention input is the raw stream
  (there is no bank `-1`, and a mix over a lone entry would be its normed copy, not the stream),
  and the stack is one token's, cleared before each token's walk. R2 is the base host walk's axis.
* **Status (2026-11-28, R2, the host walk).** The base's host walk runs the block residual from
  the description. `ModelConfig::block_residual` (`BlockResidualStack`: layers a block, normalize,
  each layer's attention query count) comes from the layers' `Residual::BlockAttention` and the
  part's schedule; the stream is one row a position (`hc_mult = 1`). Each attention entry mixes
  under `layers.{l}.attn_res_query` (none at layer 0, which reads the stream), then
  `attn_norm`; the FFN entry under `layers.{l}.ffn_res_query`, then `ffn_norm`; the head under
  `head_res_query`, then the final norm. The attention leave pushes and restarts at a block start
  and adds otherwise; the FFN leave adds. The summaries live in the chunk's scratch, chunk-wide
  entries whose rows are each position's own. `HOST_RUNS` gains `normalize = true`. Inkling's
  layout gives the three slots (bank `b` takes `layers.{b+1}.attn_res_query`).

  Decided overnight, each refused by name: a block residual beside a widened residual, a BF16
  stream or a draft stage; one carried by some layers only; FFN or head entries of more than one
  query; and an attention entry of more than one query (a full Inkling layer's three, the query,
  key and value inputs), since no base mixer takes three inputs until relative attention (A). The
  sharded and device seams refuse it as they refuse stated wiring, and the device refuses the
  part (no body). Held by a tiny grouped stack on the residual: chunked prefill and the decode
  after it equal one whole pass at blocks of one and two layers, normalize moves the logits, and
  the plan holds the banks in place of the hyper mixers; Inkling's slots by name, shape and bank
  offset. The whole-model proof against the crate is the seam gate once A, C and M put an Inkling
  block on the walk.
* **A. Relative attention** as a part kind on the rows path: fused projections, the clips, tau, the
  bias bank, the sink, the value norm, the gate, `wo` into the base reduce. Prompt on the shared
  MMA attention body; decode measured against the base's decode attention at 1, 4, 8 rows and
  2k/13k/100k/1M, faster wins. KV regions: BF16 K/V, sliding rings and full caches with the key
  scale tables, as positional lane regions.
* **C. Short convolutions.** Static and dynamic as one depthwise-causal template with the epilogue
  and tap source as arguments; histories in the recurrent region with the rewind point at prompt
  ends. GDN's and KDA's bit records unchanged.
* **Status (2026-11-28, A1 and C1, the shared host bodies).** The relative attention's host
  arithmetic is one body, `sparkflash_weights::relative_attention::attention` (the clips, tau, the
  relative bank, the sink, the value norm and the gate), moved from the crate's reference as it
  stood. The short convolutions are `sparkflash_weights::short_conv`: the static one runs on the
  linear-attention causal convolution, which grows an epilogue argument (`causal_conv_with`; the
  GDN and KDA calls pass their own epilogue and keep their bits), and the dynamic one sums in the
  crate's decode order (the past lags newest first, then the current row), so the prompt and the
  decode share one order. The crate keeps its own bodies as the frozen twin, and twin tests in
  its reference hold them bit-equal over positions, extents, clips, splits and both value-norm
  settings, as R1 does for the residual.
* **Status (2026-11-28, A2 and C2, the host walk).** The base's host walk runs relative
  attention and the short convolutions from the description. A layer whose attention is
  `Inkling` is a `Mixer::Relative` with the stack's one `RelativeGeometry` (heads, widths, d_rel,
  rel_extent, the clips, the log scaling, the value norm) and, on a sliding layer, the stack's one
  window; a stack with relative layers carries a `ShortConvStack` (the taps). The body
  (`forward/relative.rs`) is the crate's arithmetic on the shared bodies: six projections from
  the inputs, the key and value convolutions (static on a windowed layer, dynamic on a full one,
  each history the last `kernel - 1` projected rows), an f32 cache trimmed to the window on a
  windowed layer, tau on the full layers only, the windowed layer's bank as wide as its window
  (the crate's `rel_extent` there), and `wo` in f32; nothing narrows to BF16. Every sublayer's
  output passes its static convolution before the leave. A full relative layer's entry reads
  three block-residual queries (R2's refusal now stands for every other layer), and its key and
  value inputs take their own norms; the query input takes `attn_norm`. The facts the host now
  runs: `relative_attention.log_scaling_layers = full`, `short_conv.branch_outputs = static`,
  `short_conv.full_kv = dynamic`, `short_conv.sliding_kv = static`. Refused by name: a relative
  layer with a rotary, relative layers of differing geometry or windows, the bias, sink or gate
  stated off, fewer than two taps, a window reading past the bank, a relative layer outside the
  block residual's entry or on a device backend. The Inkling layout gives every tensor a base
  slot (`attn.wq`/`wk`/`wv`/`wo`/`wr`/`gate`/`sink`, `attn.rel_bank`, `attn.q_clip_gain`,
  `attn.rel_clip_gain`, `attn.{k,v}_conv`, `attn.{k,v}_conv_taps`, `attn.{k,v}_conv_proj`,
  `attn_key_input_norm`, `attn_value_input_norm`, `attn_out_conv`, `ffn_out_conv`, and
  `attn_norm`/`ffn_norm` for the norms). Held by a tiny relative stack (windowed layer 0, full
  layer 1 on three inputs): chunked prefills at three cuts and the decode after them equal one
  whole pass, and the window is read; and by the layout's slots at Inkling's layers 0 and 5. The
  whole-model proof against the crate is the seam gate once M puts the MoE and the head on the
  walk.
* **M. MoE, head and the sum.** The router on the shared `Router` (folded into an existing rule only
  if bit-equal); routed experts on the base's format axis with the softcapped SwiGLU as the
  activation argument, w13 de-interleaved in the converter, activations per the release's recipe (D127); `embed_norm`, the
  head's softcap and the unpadded cut; the BF16 wire and the RDMA exchange; decode on the base's
  projection body.
* **Status (2026-11-28, M on the host walk).** The base's host walk runs Inkling's MoE and head
  from the description. The stacked experts are read one tensor an expert: the safetensors source
  serves stored views (a `Slice` is one expert's even run of a stacked tensor, a `Whole` the
  stored tensor under another name), and a layout slot carrying `{expert}` expands a tensor whose
  leading axis is the routed count into one slot an expert, a `[1]` tensor (the NVFP4 amax and
  outer denominator) into a view each expert shares; any other shape is refused. The drafter's
  tensors state `file = "mtp.safetensors"`, so its `norm.weight` no longer clashes with the base's
  final norm (the clash check skips a tensor read from its own file; nothing is loosened). The
  router is the base's: `score_func = sigmoid`, the stored `ffn.gate.bias` selecting only,
  `norm_topk_prob` and `route_scale` (the crate's `router_topk` is that rule). The facts are
  checked against the value table and a disagreement is refused by name (`moe.router` against
  the score function, `moe.selection_bias = learned` against the router's bias,
  `moe.router_weights = selected_share` against the normalisation). The routed expert reads the
  interleaved `w13` (`moe.gate_up = interleaved`: row `2c` the gate, `2c + 1` the up) into the
  gate-branch scratch and parts it in place, so the host body reads the checkpoint as stored; the
  device converter de-interleaves later (W). The activation argument is the softcapped SwiGLU,
  `tanh(g / c_g) c_g * sigmoid(g) * tanh(u / c_u) c_u` with the sigmoid over the uncapped gate
  (`softcapped_activation.sigmoid_input = uncapped_gate`, required when softcaps are stated); an
  uncapped side is the identity. Zero shared experts are allowed (Inkling has none; more than one
  is refused), and every shared path returns the routed sum alone. `embedding.norm = rms` runs
  the stack's RMSNorm over each looked-up row at the stack's epsilon (the crate's `embed_norm`).
  The head applies `tanh(v / 30) 30` to the scored ids and scores the padding ids past
  `unpadded_vocab_size` negative infinity, so rows stay vocab-long and the sampled distribution
  is the crate's cut one. Refused by name: softcaps beside a clamped SwiGLU, softcaps without the
  sigmoid's input, a cut that keeps nothing or more than the head computes, interleaved rows, an
  embedding norm, softcaps or a cut on a BF16 stream, and the rank-local logit screen under a
  softcap or a cut. Held by a tiny Inkling stack (the relative stack with a sigmoid router,
  interleaved rows, softcaps, no shared expert, the embedding norm and a cut at 120 of 128 ids):
  the plan holds w13 and `embed_norm` and no w1, w3 or shared expert; chunked prefill and the
  decode after it keep one pass's bits; every scored logit is inside the cap and every padding id
  is negative infinity; other caps move the logits and an uncapped gate stays finite (lead-run).
  Decided overnight: the routing weight multiplies before w2 as the base's body does (the crate
  after it), a reorder the seam's tie band holds. The whole-model proof against the crate is the
  seam gate.
* **Status (2026-11-28, M's whole-stack open).** Inkling's target stack opens on the base's value
  table and every tensor the base plans for it is a slot or an expert view the layout gives, and
  every slot is planned (an `engine_plan` test over the released config and its
  `hf_quant_config.json`). Decided overnight, each a reading the release states:
  * The drafter is D's. Its five layers are a DFlare block in `mtp.safetensors`, not stages the
    base walks, so `from_config` still refuses the block residual beside them and now names the
    way out: `described::target_from_config` / `target_from_architecture` describe the target
    alone, for a caller that states it serves without drafting (the seam gate, a plain host walk).
  * The value table reads the stated expert ranges: a layout's `expert_formats` with no range
    list of the release's own spells `expert_dtype` as its ranges
    (`NVFP4-INKLING@0..=39,MXFP8-ROW@40..=47`), so each layer reads its own format and the NVFP4
    layers plan `weight_amax` and `weight_outer_scale_denominator`, not ModelOpt's folded globals.
    A release that spells its own list (DeepSeek's joint declaration) is unchanged.
  * A release whose quantization groups name every dense weight in a BF16 group stores its dense
    class BF16 (Inkling's attention), whatever the producer's one method word (`NVFP4`) says; the
    value table then reads `dtype` as BF16. A release with any quantized dense group is unchanged.
  * The router's image-span bias (`ffn.gate.bias_vl`) is planned where the layout declares it
    (DeepSeek's), not wherever a tower exists: Inkling and GLM declare none.
    `ModelConfig::no_image_routing_bias` carries it, false (the released reading) by default.
  * The router facts' consistency checks cover only the values M adds (`selection_bias = learned`,
    `router_weights = selected_share`, and `router` against the score function); Qwen's
    `router_weights = logits` stays its own wiring.
* **Status (2026-11-28, M's whole-model seam gate on the release).** `inkling_seam` (9d819ef3)
  ran the base's host walk against the crate's f32 host forward on the released checkpoint
  (window m5t4c, lead): two prompts, eight greedy steps each, the bar written first (the
  reference's id, or one of its eight best within the 0.2-nat tie band). PASS: 18 of 18 positions
  exact, no ties, relative L2 of the scored logits 8.5e-7 to 1.6e-6, every padding id negative
  infinity. The base's host walk took 74-78 s against the crate's 167-171 s for 13-15 tokens. R,
  A, C and M are proved on the host; the device arm (each part's body on the stated walk, held by
  device equals host on the `inkling` tiny at worlds 1, 2 and 4) is next.
* **Status (2026-11-28, the device arm, `4cbe9817`; built, not yet run on a GPU).** The stated
  walk runs the block-attention stack on the device, in its own module
  (`tp4_forward/stated_block.rs`) beside the stated walk's other parts: the block residual's
  enter and leave (`BlockResidualMixer`), the relative attention's store and attend
  (`RelativeAttention`) with the key and value short convolutions (`ChunkConv`, static and
  dynamic), the branch outputs' convolutions, the scaled experts (`ScaledExperts`, NVFP4 and
  MXFP8 by layer) on the base's `noaux_tc`-shaped router (`RouterRule::NoauxAscending` over the
  sigmoid scores, the stored bias selecting only), and the capped head
  (`logit_softcap_scores`, the cut ids negative infinity). Decided overnight:
  * The experts read the arena's stride and w13 interleaved as stored; no gather and no
    de-interleaving copy. The converter's per-rank files (W) keep the stored order.
  * The device arm sums on the base's BF16 wire. The branch's output convolution runs after the
    reduce: the convolution is linear, so it commutes with the sum, and moving it is part of
    version 3's wire change, not a new bit change of its own.
  * The block stack's projections stay f32 (`held: false`) until version 3 changes the types
    (D128: BF16 where the producer is BF16); the router is `NoauxAscending`, not a second Inkling-only rule.
  * The relative caches are position-addressed lane parts (`Layout::part`), windowed layers too:
    the window bounds what the attend reads, not what is kept. Sliding a windowed layer's cache
    below the lane floor is S's lever, measured there. This revises the plan's window-region
    reading. (Revised again after m5qs20: every layer's cache backed for every position cost
    rank 0 ~48 KiB a token, six times what the crate's one-1M budget of 8,320 MiB holds, so a
    windowed layer's cache is now a window ring that slides; see the m5qs20 status.)
  * The conv histories ride the lanes' recurrent regions, so a rewind and a prefix reuse restore
    them with the other recurrent state, checkpointed after PLE's. A stack with recurrent and
    relative blocks together is refused by name (no release has one).
  * Verify and the draft stage on the block stack are refused by name until D; the target serves
    plain.
  * The scaled experts' scratch is carved for 512 rows and a longer pass walks it in chunks.
  * A capped head always takes the full head (logits, then the cap), and the rank-local head
    screen is off under a cap or a cut: the screen's bound does not hold past `tanh`.
  * The block summaries are large at the release's width (a lane holds every finished block's
    row); their memory is S's to measure.
* **Status (2026-11-28, the device check, `a8f43da4`).** The second shape gains an `inkling`
  variant: the `inkling-tiny` fixture at the second shape's width and vocabulary (4,096 and
  32,768, unpadded 32,000), the release's head width and group ratio (24 query heads of 128 on 4
  key heads, both attentions), `d_rel` 16 and the second shape's expert intermediate (512, 128 a
  rank at world 4), with the release's `hf_quant_config.json` beside it and no drafter. The writer
  and the host reference read the checkpoint directory as the loader does
  (`described::host_config_dir`), so the per-layer split reaches both. The bar, written before the
  run: the device's greedy ids equal the whole-model host reference's at worlds 1, 2 and 4 (the
  stack is a stated one, so every world is held to the unsplit sum). It is queued on the lead
  (window m5is3, after the Qwen and GLM windows).
* **Status (2026-11-29, version 3's activations, the release's activation recipe, D127, on Inkling).** The quantize groups'
  `required_activation_quantization` is read per expert layer (`ActivationRule`:
  `nvfp4_four_over_six` on 0-39, `mxfp8` on 40-47; any other object is refused by name), and both
  expert projections' inputs take it: the gate/up input and the SwiGLU output before w2. The host
  rule is `sparkflash_weights::quant::{four_over_six_row, mxfp8_activation_row}`; the device rule
  is `epilogue_quantize_{nvfp4,mxfp8}_rows` on the shared quantize part (the unused
  `epilogue_nvfp4_quantize_4_6` retires), launched by `ScaledExperts` on the item, band and MMA
  walks alike (on the MMA walk the quantizer writes the BF16 head and remainder planes in place of
  the split). Decisions taken here, under the release's activation recipe (D127):
  * The four-over-six row global is the whole intermediate row's maximum. A rank holding a run of
    the columns sends its row maxima to every peer through the slot exchange and folds them
    by maximum (`epilogue_row_amax`, `epilogue_amax_fold`), so the bits do not depend on the
    world. The gate/up input is replicated, so its maximum is local; MXFP8 blocks are 32 columns
    inside one rank's run, so they need no exchange. The host rule refuses a sliced row.
  * The quantized value carries the outer scale (`r * s * amax / 1536`), a reassociation of the
    producer's post-GEMM row scale (an allowed reorder, as absorbing is, D125).
  * `numerics.activations = "wide"` (`SPARKFLASH_ACTIVATIONS`) keeps f32 inputs; it is refused on
    a release that states no rule. A config-only Inkling parse (no quantize groups read) is
    refused unless wide.
  * The tiny synthetic's described pin moved with the rule (`described_inkling.rs`); its old pin
    holds exactly under `wide`, which is the proof the rule is the only change.
* **Status (2026-11-30, version 3's types, BF16 where the producer is BF16, D128, on Inkling).** The layout states the stream's
  type (`block_attention_residual.stream_update = text_config.torch_dtype`, BF16) and the norm's
  f32 product (`rms_norm.weight_multiply = "f32"`, `StatedWiring::wide_norm_product`). The type
  map, from `modeling_inkling2.py` (transformers 5.24.0.dev0; eager, since the model declares no
  other attention backend):
  * The stream is BF16: a layer's output is `(residual + h).to(dtype)` after the FFN (792, 855);
    the attention's leave stays f32 (785). The block summaries hold the BF16 layer inputs.
  * A norm computes in f32 and multiplies the f32 row by the widened gain, rounding once
    (105-110): the embedding norm, each sublayer's input norms and the head's.
  * The attention's projections (q, k, v, relative state, gate, sink, the dynamic taps) return
    BF16; the static and dynamic key/value convolutions are f32 modules whose outputs round
    (135-136, 148-151); the query clip rounds, then its tau product (583), the relative state's
    likewise (589); the key clip (456) and the value norm (586) round; the attention output rounds
    (eager BF16 probabilities against BF16 values), then the gate's product (615). The output
    convolution rounds (728-737).
  * The experts' gate/up outputs are BF16, the softcapped activation computes in f32 and rounds
    (638-640), the down output times the routing weight is summed in f32 in ascending expert
    order and rounded once (676); there is no shared expert.
  * f32 stays where the producer keeps it: norm statistics, the router (1157-1167's
    `_keep_in_fp32_modules_strict`), the block-residual softmax and queries, the head's logits.

  Decisions taken here, under BF16 where the producer is BF16 (D128):
  * The head's logits stay f32: the release's unembed group states `fwd_output_dtype: float32`,
    which outranks the eager reference's BF16 `lm_head` output.
  * The attention's interior (the scores, the relative bias, the softmax with its sink and the
    value-mix weights) stays f32, as the model's own fused kernel keeps it; the eager path
    materializes BF16 scores only because no other backend takes the score modifier (1150-1156).
    The modules around it are typed as listed.
  * A device rank's partial sums are not rounded before the BF16 wire, at every world: the output
    projection's and each slot's down output. The wire's narrowing is the rounding, so world 1
    rounds where the producer does and a split world rounds the sum, not its parts.
  * The release's group 1 lists the router, the convolutions and the norms as `bf16`: those are
    the weights' storage, compatible with the producer's f32 modules over them.
  * No opt-out (GLM's precedent, doc 08 V1): `dump-host-logits --types wide` is the f32 host mode.

  Host: `stated::rms_norm` (one rounding under `wide_norm_product`), `stated::hold` on the
  projections, convolutions and the FFN's leave, `relative_attention::attention_typed`, and the
  experts' rounded gate/up and activation (`stated_expert_body`; with no shared expert the routed
  sum rounds once). The described pin moved (`described_inkling.rs`); with the type map cleared
  the walk gives the activation recipe's pin (D127) exactly (`the_type_map_off_is_the_f32_walk`), which proves the types
  are the only change. The block-residual refusal of a BF16 stream is lifted on both walks.

  Device: `BlockStack::hold` rounds the norms' outputs, the output convolutions and the stream
  after the FFN's leave; the relative projections except the output one are held. The relative
  attention opens typed (`RelativeAttention::open_typed`): `relative_typed_rows` rounds the
  convolutions' outputs, clips the keys and norms the values (each rounded) before the store, and
  clips, rounds, scales by tau and rounds the queries and relative states; every walk then runs
  with no gain, clip, tau, value norm or gate, and `relative_gate_rows` multiplies the BF16
  output by the gate's sigmoid and rounds. The kernels' gate is nullable (`relative_attn_gate`),
  the same arithmetic where it is present. The experts open typed (`ScaledExperts::open_typed`):
  the band and item walks round the gate/up outputs and the activation; the grouped MMA takes
  `bulk_moe_gate_up_capped{,_mx8}_typed` (`BulkSoftcapSwigluTyped`), whose BF16 activation leaves
  a zero remainder plane for the unchanged down pass.
* **Status (2026-11-30, window m5qs22, `082fa1f7`, version 3 whole).** The served turns are
  coherent on the release at four ranks: plain 6/6 greedy turns at 31.4 tok/s mean decode (TTFT
  0.31-0.44 s), drafted 6/6 at 45.9 tok/s (0.42-0.52 s). The second shape (`inkling`, prompt 3,
  bar 3e-2) failed at world 1: the held row 8 of layer 0 is 1.325e-1 from the host's. Worlds 2
  and 4 never started: ranks 1-3 `cd` into the lead's `/tmp` worktree, which the reboot had
  removed from the workers (`serve-four-node.sh` now starts a rank in its log directory where the
  node has no checkout). The stage dumps place the gap at the experts:
  * Layer 0's FFN input is 2.8e-3 from the host's (median row); its FFN output is 9.3e-2 from the
    ruled host and 1.56e-1 from a host run with `SPARKFLASH_ACTIVATIONS=wide`, which is itself
    1.56e-1 from the ruled host. So the device applies the rule.
  * One four-over-six pass over the two hosts' FFN inputs takes them from 2.8e-3 to 2.5e-2 apart
    (each pass quantizes at 8.8e-2 relative error); an expert takes two passes. So the gap is the
    rule's amplification of the BF16 stream's rounding, not wiring. The host and device
    quantizers are the same arithmetic in the same order
    (`four_over_six_row`, `epilogue_quantize_nvfp4_rows`).
  * **D133** (decided here; a stronger check, not a looser bar). The `inkling` seam gate runs both
    sides with `SPARKFLASH_ACTIVATIONS=wide` (`SEAM_GATED["inkling"]["activations"]`, forwarded to
    every rank; an operator's other value is refused). That keeps the 3e-2 bar and its power: the
    widened bank fault (3.3e-2 at layer 0) would hide under the rule's 9e-2. The rule itself is
    held bit for bit on the device's own rows (`crates/sparkflash-ops/tests/activation_rules_device.rs`:
    four-over-six with a row's own and a folded maximum, MXFP8 in place, the MMA's two BF16
    planes, and the group's maximum fold). The served turns hold the rule end to end.
* **Status (2026-11-30, window m5qs23, `44d16ddb`, D133 measured).** The activation rules
  test passes on the lead (4 of 4, none skipped), so the device's quantizers equal the host's bit
  for bit. The second shape ran under wide activations at worlds 1, 2 and 4, with drafting off
  and on (the two legs dump the same seams). Worlds 1 and 4 held: largest held row 1.39e-2 and
  1.55e-2, with rows let go at layers 4, 6 and 7 where the host's own router margin was 1.1e-4 to
  1.7e-3. World 2 flipped later (layers 4 and 13), so for the first time rows were held past layer
  30, and its row 5 of layer 25 measured 3.033e-2 against the flat 3e-2. Its held rows climb
  smoothly with depth on every row, with no layer stepping: 8.4e-3 at layer 0, 1.9e-2 at 10,
  3.0e-2 at 25, and 4.0e-2 at 45 (row 0, never flipped). That is the BF16 stream's rounding
  adding up, not wiring. A wiring fault steps at the first layer of its kind, and every kind has
  run by layer 5 (local from 0, global from 5).
  * **D134** (decided here, measured, not chosen). The `flips` bar grows with depth:
    `bar + per_layer * layer`, with 2.4e-2 and 2e-3. That is twice the envelope every world
    measured, 1.2e-2 + 1e-3 a layer.
    * It is tighter than the flat 3e-2 through layer 2 and equal to it near layer 3. At layer 5,
      the bar is 3.4e-2.
    * The widened bank fault (3.3e-2 at layer 0) still fails it.
    * Re-gated offline on m5qs23's own dumps, every world of both legs holds, at most 0.49 of
      its layer's bar (world 2, layers 7 and 12). Every row let go is a flip under the host's
      margin of 1.2e-2.
* **D. Drafting.** The DFlare block on the GLM D2 attachment with Inkling's fusion and windows; the
  `rnn_hidden` head as a draft part kind; adaptive depth and joint rounds on the shared speculator.
  Done when drafted equals plain and acceptance is at least the crate's (93K d3 21.4 vs plain 29.6
  ms a token; repeat d7 12.0 vs 26.1 ms).
* **Status (2026-11-29, D on the base: `d5277594`, `8132b927`, `71b2f0c6`; gate in window
  m5dg2).** The DFlare block is one body in `sparkflash-ops::dflare` (`d5277594`), which the crate
  runs as well. The base attaches it as a draft kind of the stated drafter (`stated_dflare.rs`).
  The block-residual stack keeps verify snapshots (`8132b927`). Decided overnight:
  * Which drafter: the profile's DFlash2 first, then a checkpoint's DFlare (an `mtp_config`
    beside an `mtp.safetensors`; one without the other is refused by name), then a stated stage,
    then MTP.
  * The walk plans the target alone. A drafter that the layout keeps in a file of its own is not
    planned as draft stages (`sparkflash_model::layout::walked`). The base's plan
    (`EnginePlan::walk_from_path`) and the host reference (`host_config_dir`) open through that one
    rule, and every other checkpoint plans as it did.
  * Lane state. Each lane owns a drafter state. The full-layer rings are lane parts: they are
    position-linear, so prefix reuse carries them. The local rings and the feature rows are lane
    state regions appended to the checkpoint after the recurrent ones, so resume, save and adopt
    carry them; recurrent commits still use the recurrent regions alone.
  * The verify's overshoot. A local ring holds window + block - 1 rows, because the batched
    verify injects every row it scores. Align moves the state to the accepted position from the
    feature row kept for every position (depth + 1 rows).
  * Exact routes: every drafter projection takes the row-GEMV bits, never FP8 bulk
    quantisation, as the crate's drafter does.
  * The sums go through the shared slot exchange (`token_sum_slots`), a no-op at world 1. The
    embedding is the full table's row, normed by the stack's embedding norm.
  * The `inkling` second shape keeps its drafter at the target's widths, so the device group
    drafts on the tiny model against the host's plain walk.
  * Width-free head and embedding (`03c2eaee`). A stated walk's only launches bound to the rows
    family's compiled widths (5120 released, 4096 GLM) are the head and the embedding; every other
    stated launch runs on runtime-dimension images. At a width the family has no build for (Qwen
    2560, Inkling 4608) the head widens to f32 and runs the tiled exact projection, then the shared
    softcap-scores epilogue (cap 0 is none), and the embedding runs the shared `Embed` role over
    the replica table. Widths the family builds keep their images and bits.
  * The `inkling` second shape is at the release's width, 4608 (`da0e86a6`), because the
    relative stack's bodies and Inkling's NVFP4 prefill body are compiled at that width.
  * Until N3 the base refuses the crate's arithmetic facts (Qwen's gdn scan, gqa, hyper,
    router and static NVFP4 facts) unless `SPARKFLASH_CRATE_ARITHMETIC=1`; the windows set it.
  * Describing a plan no longer moves the installed plan's world (`26cc546a`); the forward lib's
    five order-dependent failures were that.
* **I. Vision.** Inkling's tower as instance arguments of the tower template (patch 20 with the
  temporal fold, learned grid and axial RoPE, layer scale, qkv bias, erf-GELU, the concat merger);
  rank-0 tower and the summed-rows hand-off. Held by the image tower's f32 host-reference bar on the base and the nine image
  probes.
* **Status (2026-11-28, I1 `bfa299e9`, I2a).** I1: the image plan (cells, the merge-block patch
  order, the normalized samples, the half-pixel resampling taps and the axial RoPE tables) is
  `sparkflash_vision::plan::inkling`, beside GLM's; the crate re-exports it, and its one cast,
  every patch value rounded to bf16, stays the tower's (the shared plan answers f32), so the
  crate's bits are unchanged. I2a: the four stages Inkling's ViT does not share with DeepSeek's
  are bodies of the shared vision source named by operation - `opt_vision_patchify_padded` (the
  patch side an instance key, each patch padded to the GEMM's K step), `opt_vision_layernorm_bias`
  (two-pass, kept rather than merged into the one-pass LayerNorm GLM's merger runs, so the bits
  stay), `opt_vision_rope_axial` (heads an instance key) and `opt_vision_layer_scale_add` - and
  `kernels/inkling_vision_sm121.cu` is gone; `kernels/inkling_sm121.cu` states their instances
  (patch 20, width 1024, 16 heads) beside the DeepSeek ones it already composed. The bodies are the
  old ones verbatim, so the composed image's code is unchanged (`one_stack` inkling 79 to 74).
  Decided overnight: the base's splice (the tower's rank writes the rows, the group's exchange
  carries them) replaces the crate's summed-rows hand-off when the device arm lands, as it did for
  GLM; the plan's "summed-rows" is the crate's mechanism, not a fact of the model.
* **Status (2026-11-29, I2b and the tower's spelling).** I2b landed as `90a0fe10` and `c8d17ba3`:
  `sparkflash_kernels::inkling_tower` is the one driver the crate and the base run, the base
  builds `axial_vision_sm121` from the shared bodies, and its splice binds `Tower::Axial` when the
  source stores the backbone's patch projection. Once W wrote the tower under its slots
  (`vision.*`, 214a5c5e), the driver's one spelling (`model.visual.*`) would have missed the base's
  converted ranks, and the splice would have fallen through to a text-only serve. The two
  spellings are now one shared rule (`vision_tower::stored_prefix`, which GLM's tower constants
  and the base's tower pick also read): a tower reads the spelling its source holds, and a source
  holding neither is refused by name. Left for I3: the image probes on the base
  (`inkling-image-probe.py`) against the crate's, at the tower's f32 host-reference bar.
* **Status (2026-12-01, images served).** The base never found Inkling's image rows: the
  placeholder id lives in `processor_config.json`, not `config.json`, so the plan now resolves it
  there through the tokenizer (`36eb46ee`), and the splice needed the exchanged gather that only
  5,120- and 4,096-wide stacks have. At 4,608 every rank now runs the tower and widens its own
  image rows after its embedding (`db4f630c`). On the four-node group a red-left, blue-right test
  image is answered correctly; text turns are unchanged. The crate is gone, so I3's probe against
  it is moot; the served turn is the check.
* **W. Weights.** Ranks through `sparkflash_device::converted`; the shared writer gains an
  `inkling` variant with both expert formats, both layer kinds, a six-layer block and a tiny
  drafter.
* **Status (2026-11-28, W's writer variant, `49caace4`).** `write_described_checkpoint` writes
  Inkling from its description: every tensor the layout plans, in the release's stored names,
  classes and files (a tensor whose slot states `file` lands in that file, outside the index:
  the drafter's `mtp.safetensors`). The NVFP4 layers' packed nibbles and E4M3 block scales are
  written with a per-expert amax and outer denominator whose product puts the decoded weights on
  the writer's usual scale; the MXFP8 layers' UE8M0 row scales sit at `2^0` and `2^-1`.
  Decided overnight, each a reading the release states:
  * The layout states what a `u8` tensor's bytes are: `reads_as = "f4e2m1"` (two values a byte)
    or `"f8e8m0"` (ModelOpt stores both as `U8`). The source serves such a tensor through a
    `StoredView::Reads` view with the logical dtype, so an expert's packed weight is
    `[rows, cols]` FP4, not `[rows, cols / 2]` bytes. Only `u8` expert slots may say it; any other
    pairing is refused by name.
  * The base's attention-geometry checks (`q_lora_rank`, `o_groups`, a grouped output's window)
    apply only to a stack that runs MLA somewhere, and the Sinkhorn iteration count only to a
    stack without a block residual: Inkling's relative stack states neither and is no longer
    refused for values it does not use. A stack that runs MLA is checked as before.
  * The tiny (`tests/fixtures/inkling-tiny`) keeps the release's 48 layers at small widths, so the
    release's own `hf_quant_config.json` names every tensor the tiny stores: both expert formats,
    both relative kinds and the six-layer block are the release's, not a tiny's guess.
  * The tinies (`InklingConfig::tiny`, `tiny_world`) are 64 wide in the hidden and intermediate
    axes, the MMA tiles' smallest (`a47961ae`): a row of NVFP4 block scales is a whole four-byte
    word and an MXFP8 row whole 64-column stages, which the crate's device table requires. The
    fixture writes the NVFP4 block scales as E4M3 codes, the release's dtype, where it had written
    BF16 ones; the host reads the raw scale bytes, so both arms read the same values.
  Held by `described_inkling`: the classes, formats and files are the release's, and the base
  opens the written checkpoint through the target's description alone and keeps one pass's bits
  whole, token by token and in chunks across the window, with every scored logit inside the cap,
  the padding negative infinity and the greedy ids pinned. The ranks through
  `sparkflash_device::converted` come with the device arm.
* **Status (2026-11-29, W's ranks, `010242a2`).** `sparkflash convert --base` takes an Inkling
  checkpoint as it takes Qwen's: one rank file a rank and the base's manifest, planned from the
  layout's stated splits. Decided overnight:
  * The resident plan names Inkling's tensors without restating their splits: the block
    residual's queries, the branch outputs' short convolutions, the key and value input norms and
    the relative block's own tensors take the split the layout states
    (`Classification::stated`); the embedding norm and the closing residual query are whole; the
    interleaved `w13` splits by its output rows as w1 and w3 do, an even share keeping each gate
    row beside its up row.
  * A stacked expert tensor is planned through its views' per-expert names; the index's own
    entry for it is skipped (`SafeTensorsSource::viewed`).
    The converter was the only walk that skipped it: the serve's resident plan
    (`tp4_resident`) and the gate's (`tp4_operands`) walked the whole index, so the `inkling`
    second shape did not start at any world (window r4f: `model.llm.layers.0.mlp.experts.w13_weight:
    not a tensor name the resident plan knows`). All three walks call
    `SafeTensorsSource::planned_names` now, and `viewed` spells a stored tensor as the index does,
    so a renamed one is skipped too (`506ad4e6`; rerun in window dpab2).
  * A routed weight takes the format of the `expert_formats` range its block is in, so the MXFP8
    layers 40-47 are not labelled NVFP4.
  * A down projection's scale plane pads to the 640-wide MXFP4 row only beside a weight that pads.
    At world 4 the release's MXFP8 down scales are 18 bytes a row, the same as DeepSeek's MXFP4
    ones, and the name-and-row rule would have padded them.
  * The crate's MMA table asks an MXFP8 scale row for a two-byte boundary, not four (`a5364117`):
    its only reader, the bulk tile's `_mx8` form, takes the half-word the row's address names.
    This admits the 48-layer tinies' four device tests.
  Held by `base_converts_an_inkling_checkpoint_through_the_base_converter` at worlds 1, 2 and 4
  (its experts 128 wide, so each rank holds an MXFP8 scale column), and on the device by the
  `inkling` second shape (window m5is3, which replaced m5is2 to carry these commits).
* **Status (2026-11-29, W's tower and the release through the converter).** The release's own
  convert at world 4 (window m5dg2) refused on every rank at the tower's first tensor
  (`model.visual.backbone.embeddings.class_embedding: not a tensor name the resident plan
  knows`): the plan skips a tower by the name it plans a tensor under, the slot or else the name,
  and Inkling's 26 tower tensors stated no slot. Decided overnight:
  * They state `vision.<rest>` slots, GLM's spelling of its tower (`model.visual.` becomes
    `vision.`). The crate reads its tower by checkpoint name and never reads a slot, so it does
    not move; the base's tower (I) reads the slots.
  * The prefixes the plan skips are one list, `layout::TOWER_PREFIXES` (`vision.`, `aligner.`),
    which `classify` reads; `every_shipped_tower_tensor_is_planned_under_a_tower_name` holds every
    shipped layout's `role = "vision"` tensors to it, so a tower spelled another way fails a test,
    not a convert.
  * The crate's tinies group six layers a residual block, the release's grouping. With 48 layers
    at one a block (since `02fc5ced`) the device walk's stack grew past the chained form's eight
    summaries and the unchained residual refused at 18 rows, past its kernels' 17, so three of
    the four device tests failed; no device test had passed since `02fc5ced`.
  * A description indexes at its world on its own thread (a thread-local `plan::world` reads
    first). `26cc546a` swapped the process's world while indexing, and a test on another thread
    read the other plan's world meanwhile: on the lead, where the checkpoint-backed tests run, six
    forward-lib tests failed (the embedding owner at world 1, the combine geometry at a quarter of
    its row).
  * The Qwen3.8 pins follow `02da9c55`'s stated `draft_fold` (each hashes to its earlier pin with
    the fact removed).
  Window m5dg3 converts the release, serves it on the base plain and drafted (greedy equal, the
  93K and repeat rows with acceptance, lanes) and serves the crate on the same tip plain and
  DSpark-drafted for same-boot reference rows.
* **Status (2026-11-29, window m5dg5, the base's tower plan).** The release converts at world 4,
  and both base serves (plain and drafted) refused at boot: `vision_patch_embed ...
  relative_stack_sm121: temporal patch 2 does not equal the kernel's 1`. The serve's plan walk
  read the patch kernel's frames from `temporal_patch_size: 2`, the processor's frame count;
  the release folds the pair into its projection, stored as `[1024, 1200]` (3 x 20 x 20, one
  frame). The scan already read the frames from the stored projection (`apply_patch_temporal`);
  the walk did not. Fixed: `EnginePlan::walk_from_path` reads the shards beside the document
  and takes the stored frames the same way, so the serve's plan and the scan agree. Every other
  release on the lead stores the frames its config states (DeepSeek `[1024, 588]` at 1, GLM
  `[1024, 3, 2, 14, 14]` and Qwen3.8 `[1152, 3, 2, 16, 16]` at 2), so their plans do not move.
  Test: `the_walk_takes_the_patch_frames_from_the_stored_projection`. Same-boot crate rows
  (m5dg5): plain greedy 6 of 6 at 30.5 tok/s, image probe 7 answered; 117K first token 113.9 s
  and 38.9 ms a token, repeat 34.3 ms a token. DSpark drafted (adaptive to 7): greedy 6 of 6 at
  40.5 tok/s; 117K 110.1 s and 28.6 ms a token (297 of 366 accepted); repeat 14.5 ms a token (636
  of 649).
* **Status (2026-11-29, window m5dpab2, the second shape's open).** With `2e0efecf`'s end token
  the Inkling second shape reached the open, and every rank at every world panicked: `forward open:
  block 0 claims no tensor ending .ffn.experts.0.w13.weight`. The release stores each layer's
  experts stacked (`experts.w13_weight`), so the layout's slot keeps `{expert}` and the opener
  serves one view an expert (`SlotExperts::Stacked`). The device description took the claim as
  the template, and the forward asks for each expert by name. Fixed: the description's claim table
  stands a stacked claim for its every view (`0..n_routed_experts`), so no claim keeps the
  placeholder. No other release stores a stacked expert, so their claims do not move. Test:
  `a_stacked_expert_claim_stands_for_every_view`. The real release would have stopped at the same
  open once past the tower's boot check.
* **Status (2026-11-29, window m5qb2, at `c12e6785`).** Past the shared-expert gather, both base
  legs and the second shape at worlds 1, 2 and 4 refused at the layer device's open: `q_lora_rank
  is zero, so the GEMV has no output`. The open refused a zero width for each of the release
  walk's MLA projections, and Inkling's relative attention (like Qwen's gated GQA) states no
  low-rank query. A stated stack never launches that projection, so the zero is refused only for
  the release walk; the head widths, which size the stated walk too, stay refused, and a zero
  shape that reached `launch_projection` is still refused by its launcher.
* **Status (2026-11-29, window m5qs1, at `1cb41071`).** One step further, the second shape at
  worlds 1, 2 and 4 and Qwen at TP 4 refused at the same open: `layer device seams: layer 0: no
  hc_attn_fn for layer 0 in the resolved set`. The open resolved the release seam's mix weights
  for every layer, and a plain or low-rank stack claims none. The stated walk
  (`run_block_stated`) reads its residual's tensors under its own claims, so a stated stack now
  resolves none, as the seam cache beside it decodes none; a release stage that reached one
  refuses by name (`seam_layer`). Qwen's boot also notes `text only, images are refused: the base's
  grouped-query body does not run the multimodal rotary over image positions (gqa_mrope_section)`.
* **Status (2026-11-29, window m5qs2, at `edbca386`).** Every leg opened past the seams and
  refused at the stated walk's first top-level read, or before position 0:
  * Inkling (second shape at worlds 1, 2 and 4, and the release at TP 4): `stated: the plan claims
    no tensor head_res_query`. Qwen at TP 4: the same for `hc_head_down.weight`. The plan took a
    slot only from a block's claim or a scale companion, so the tensors no block claims (the final
    norm, the head, the embedding, the head mixer) kept their stored names, while the opener
    serves them by slot and the walk asks for the slot. An unclaimed tensor now takes its slot
    from `layout::checkpoint_names`, the opener's own map (`b40a14f4`); DeepSeek's layout names
    none. Test: `a_top_level_tensor_is_named_by_its_slot` (Inkling, Qwen, GLM).
  * Qwen at TP 1: `the device arm's per-layer collectives need the run's reduce handle, but the
    chain's bootstrap opened none`. A one-rank group has no peers, so the chain opened no
    communicator. It now opens one over the forward's one-rank transport, whose rendezvous returns
    its own words, so every collective runs on the same handle at every width (`5601d7f2`).
  * GLM at the tip, as a guard: 6 of 6 greedy at 37.8 tok/s.
  * The crate's Inkling rows, for D and S (window m5dg5, 117k prompt): plain first token 113.9 s
    and 38.92 ms a token, repeat 34.29 ms; drafted 110.1 s and 28.64 ms a token (297 of 366
    accepted), repeat 14.49 ms (636 of 649).
* **Status (2026-11-29, window m5qs3, at `5601d7f2`).** The walk got past the top-level reads and
  refused four more seams, each fixed in `fc4c9bce`:
  * Qwen at TP 4: `2 key/value heads over 4 ranks; the shard plan holds no shared key/value
    head`. The base's loaders split `kv_rows` by the name rule, an even row split that hands a
    rank half a head. A layout tensor split by key/value heads now states its `kv_heads`
    (refused by name when the binding states none, or when the first axis is not whole heads), and
    the shard plan reads a whole head where the world does not divide them (`ShareKind::Heads`,
    the crate's `Shard::kv_heads` rule: rank r reads head `r * heads / world`). Where the world
    divides the heads (Inkling's 8, GLM, DeepSeek) no run is added and the plan's hash is the same.
    Test: `a_key_value_split_reads_whole_heads` (TP 4 runs, TP 2 and 1 unchanged, a partial head
    refused).
  * Qwen at TP 4: `stated layer 48: the plan states no expert format for layer 48`. The draft
    stage's experts are claimed under `Part::Mtp` (FP8 E4M3, BF16 128 tiles), the language blocks'
    under `Part::Moe` (NVFP4); the format lookup now asks the stage's part for the stage's block
    (`Description::routed_expert_format`). Test: in `only_a_grouped_query_copy_is_a_stated_stage`.
  * Inkling (second shape and release): `layer 1 claims no tensor ending .attn_res_query`. A
    per-block tensor the layout names by slot and no part claims is found beside the block's
    claimed names (`Description::block_tensor`). Test: `a_block_names_a_slotted_tensor_no_part_claims`.
  * Inkling release at TP 4: `the scaled route's gate/up codes are not a uniform stride apart`.
    The plan sorted its shards by name, so the 384 views of the stacked `experts.w13_weight` sat in
    lexical order (0, 1, 10, 100, ...). Shards are now placed by (stored tensor, run), which is the
    stored order; a plan without stacked views sorts as before. Test:
    `a_stacked_tensor_s_runs_are_placed_in_run_order`.
  * Both changes alter rank files (Qwen TP 4's attention shards, Inkling's expert slab order), and
    `bind_plan_pair` refuses a stale file by its bytes, so window m5qs4 reconverts both.
  * GLM at the tip, as a guard: 6 of 6 greedy at 37.9 tok/s.
* **Status (2026-11-29, window m5qs11, at `d13c9c14`).** The first window where every leg
  reached its turns or its own failure:
  * Qwen at TP 4 on the base: 6 of 6 greedy turns, 0 of 6 equal to the crate's (inside rule 7's
    tie band, as at TP 1; the served gate decides). Its "plain" leg drafted (the epoch's
    `SPARKFLASH_DSPARK=1`, fixed in `a0db3b85`), so the window's plain-against-MTP 6 of 6 compared
    two drafted legs. Images are refused by name (`gqa_mrope_section`, section 7).
  * Qwen's crate conformance: 6 PASS, 1 SKIP.
  * Inkling's second shape (`inkling`, plain) fails at worlds 1, 2 and 4, and not at host
    near-ties. At world 1 prompt 0's first id is 3 where the host gives 2 (host 2 at -7.10, 25300
    at -8.09; 3 is not close). Prompt 1 leaves at position 2. At world 4 prompt 0 holds five ids
    and prompt 1 leaves at position 4. The first token differing at one rank puts the fault in
    the stated walk itself, not the split. Laptop run i1 runs the world 1 leg with the seam report
    on prompt 0 to find the first layer that leaves the host.
  * Inkling-2-Small at TP 4 on the base converted (518 s, 93 GB a node) and its plain leg did not
    boot: ranks 1 and 3 gave up at the direct-RDMA exchange's bring-up meeting after 5 s, before
    rank 0 (which also loads the tower) arrived. The base opens the exchange at the first round
    that reaches it, not at a barrier. `626e0144` gives the meeting its own deadline
    (`SPARK_COMM_RENDEZVOUS_MS`, five minutes; a round keeps 5 s). The drafted leg was skipped.
  * The crate's Inkling rows on the same window (117K prompt): plain first token 113.9 s and
    38.9 ms a token, repeat 34.3 ms; DSpark 110.1 s and 28.6 ms a token (297 of 366), repeat
    14.5 ms (636 of 649), as in m5dg5.
* **Decision (2026-11-29, overnight): the crate's device test allows a tie inside its bound.**
  `the_device_prefill_and_decode_agree_with_the_host` failed in m5dg5 at decode: the device chose
  122 (1.0781) and the host 156 (1.0773), with every logit inside the bound (largest difference
  0.00285 against 0.0108). The tinies regroup six layers a block since `f3deec3d`, and the new
  random row holds two candidates closer than the bound. Logits each within the bound can swap two
  candidates that the host holds closer than twice the bound, so the argmax added nothing there.
  The test now takes a different choice only when the host's own row holds the two within twice
  the bound, and prints the tie. A flip past that gap still fails, and the logit bound is
  unchanged.
* **Status (2026-11-29, laptop runs i1-i7, world 1).** The seam report and per-sublayer dumps
  (`8a7521c1`: `L<n>-s<k>-{normed,out,conv}` under `SPARKFLASH_ROWS_DUMP`) found two faults and
  then the fixture's ties:
  * The device widened the relative bank to f32 while the attention kernels read it as stored,
    BF16: every even slot read the low half of a value, zero, so the distance-0 bias was dropped
    (layer 0's median row 3.3e-2). `76fadcd2` reads it as stored; layer 0 is 3.3e-3 and layer 47
    1.2e-2.
  * A description with no image placeholder took token 0 as its placeholder, so any prompt
    holding id 0 was refused as a bad image span. `cf7b6208` makes it an `Option`: none means no
    image span is taken, and an image is refused by name.
  * A numpy rebuild of row 0 through layer 0 from the checkpoint matched the host to 1.7e-6, so the
    host is the reference the device is held to.
  * What is left is the fixture: top-2 of 8 sigmoid routers, with host gaps between the second and
    third expert as small as 2e-5 (prompt 2, layer 30, row 1) and 4.2e-4 (the 40-row prompt, layer
    4, row 16). The BF16 stream's faithful drift (3e-3 to 1.2e-2) flips those rows' experts; on the
    40-row prompt the flip reaches every later row through full attention (median 0.75 at layer
    44), while rows before it stay at 5e-3. Ids follow the flips, as for `glm-wiring`.
* **Decision (2026-11-29, overnight): Inkling's second shape holds every row before an explained
  flip.** A median gate (glm-wiring's form) does not hold this stack. The output convolution carries
  a flip to the next three rows at once, and full attention to every later one: on six rows one
  flip at layer 35 (host margin 5.7e-5) put the median at 0.10. Near-ties are dense (top-2 of 8,
  sigmoid plus bias), so neither a short prompt nor a prompt chosen by the host's margins holds
  enough rows: a 1.2e-2 margin leaves 7 of 1,872 cells. Widening the fixture does not help either,
  since a router's gap and its error scale together. The `inkling` variant's gate (`flips` in
  `SEAM_GATED`), on the 40-row prompt:
  * A row whose FFN output is ten times the layer's median from the host's is a flip only where
    the host's own router margin there, from its FFN input and the checkpoint's router, is under
    1.2e-2. That is twice the 5.8e-3 the largest measured score error (2.9e-3) can close, rounded
    up. Any other such row fails the world.
  * The flipped row and every later one stop being held, since attention and the convolutions
    reach later rows only.
  * Every held row's stream stays under 3e-2: twice the largest held row measured, 1.34e-2,
    rounded up.
  * Measured on the laptop's four runs (3, 5, 5 and 39 rows), every flip had a host margin of
    8.8e-4 or less. The gate holds 144 of 144, 218 of 240, 188 of 240 and 697 of 1,872 rows, and it
    fails the widened-bank run at layer 0 (3.30e-2).
  * Worlds 2 and 4 (window m5qs12b, `770b3424`) hold too: the largest held rows are 1.71e-2
    and 1.74e-2, over 1,328 and 1,640 of 1,872 rows. Every flip has a host margin of 9.6e-4 or
    less. The rule would give 4e-2, but the bar stays 3e-2: every world holds under it with 1.7x
    headroom, and it fails the widened bank at layer 0 where 4e-2 only fails it at layer 7. Ids
    are reported, not gated.
  * At more than one rank the sublayer dump first held rank 0's partial sum, so in m5qs12 the
    detector let no flip go at worlds 2 and 4 and the gate failed there. `770b3424` dumps the
    reduced output that every rank holds.
* **Status (2026-11-29, windows m5qs12 at `ec961e7f` and m5qs12b at `770b3424`).**
  * kda-dense (the 128-head fixture, `a9ad4c4e`) opens and serves at worlds 2 and 4. Exact ids
    part at host near-ties, so it runs under the foreign-part tie band 0.2, as in doc 07, and
    passes at both. The ties are at gaps 0.00028, 0.0037 and 0.019.
  * Inkling's second shape passes at worlds 1, 2 and 4 (decision above).
  * Qwen3.8 NVFP4 at TP 4 on the base (qs11's conversion): true plain (`SPARKFLASH_DRAFT=0`)
    gives 6 of 6 greedy turns at 34.6 tok/s, and MTP 6 of 6 at 48.6 tok/s. Plain and MTP are 6 of
    6 identical, so the drafted path is lossless at TP 4. Against the crate it is 0 of 6
    identical, inside rule 7's tie band as at TP 1; the served gate decides.
  * Inkling-2-Small at TP 4 on the base now boots, so the rendezvous deadline (`626e0144`)
    works. Its plain turns are not coherent: three of the six repeat a fragment of the prompt
    ("0.9 0.9 ...", "iteratively, then explain it."). On the fourth turn ranks 1 and 3 gave up
    after 5 s waiting on a peer, while rank 0 (which also holds the tower) had taken 4.9 s to
    prefill 31 tokens. Neither shows on the second shape, which now holds at every world. So
    the fault is in what only the release has: log-scaling from position 8,192 (the fixture's
    floor is 4), a relative extent and window of 1,024, two key heads a rank at TP 4, 384 experts
    top-8, the tower, and the chat template's ids. The next window compares the release's
    device prefill with the host walk's boundary table, layer by layer.
* **Status (2026-11-29/30, windows m5qs13 to m5qs15).**
  * m5qs13 put the fault at layer 0's routed FFN. A numpy reading of the checkpoint matched the
    host walk (cosine 1.0000), but the device's FFN output did not (cosine ~0.01). The converter
    applied DeepSeek's MXFP4 rule, which pads 288-byte down-projection rows to the 640-wide
    kernel's 320, to every I8 `w2.weight` with 288-byte rows. Inkling's NVFP4 `w2` at TP 4 is
    also 288 bytes a row, so 15,360 tensors were padded, while their E4M3 scales (36 bytes) were
    not.
  * Decision: a down projection is padded only beside the scale the rule pads with it
    (`faada13b`). The scaled route also refuses a padded down projection by name ("reconvert the
    checkpoint"). The pinned conversion digests are unchanged, and a new fixture test holds an
    NVFP4 `w2` unpadded.
  * m5qs14 (reconverted, padded tensors 0): layer 0's stage output is at 3.4e-3 of the host
    (was 1.3), and layer 47's stream median is at 2.7e-2. Plain greedy gives 6 of 6 coherent
    turns at 23.6 tok/s, and drafted 6 of 6 at 35.7 tok/s. Drafted is 6 of 6 identical to plain,
    so drafting is lossless. Against the crate, plain first differs at character 62 of one turn,
    and both texts are coherent. The 93k speed prompt failed: "paired prefill: 4096 rows are
    not a bulk chunk".
  * Decision: a stated stack prefills one chunk a tick (`3e42c8f9`). Its rows states hold no
    bulk chunk state, so the scheduler pairs chunks only when every state it would pair has one.
  * m5qs15: plain greedy 6 of 6 at 22.7 tok/s. The 93k speed prompt then drove rank 0 out of
    memory. The kernel log shows NVRM out-of-memory from load onward, and the device loop
    stalled with the lead unreachable until a reboot. After the release's weights, rank 0 has
    ~20 GiB available. The lanes' default budget, a cap the pool maps up to as sequences grow,
    is 24 GiB, sized for DeepSeek, which has ~41 GiB left after its weights. Inkling's stack
    also opened two more prefill rows states and the shared routed rows for chunk pairing it
    never does.
  * Decision (`fc5c90cc`): a stated stack opens one prefill rows state. After warm-up, every
    rank refuses a lane budget whose unmapped part exceeds MemAvailable, by name, with the
    largest budget that fits (runtime.lane_memory_mb). DeepSeek's default is unchanged. Inkling
    serves at the crate's own budget, one whole 1M context (8,320 MiB). The arena's allocation
    of the release's rank 0 file is 2.3 GB over its stored bytes (per-tensor alignment over
    ~74k expert tensors); that is the converted format every model shares, left as it is.
* **Status (2026-11-30, windows m5qs16 and m5qs17).**
  * m5qs16 (`fc5c90cc`, lanes at 8,320 MiB): plain and drafted greedy 6 of 6, drafted identical
    to plain on all six turns, drafted 40.4 tok/s (crate 40.5), plain 25.0 (crate 30.5). The 117k
    speed prompt gave no first token in 22 minutes (crate 113.9 s).
  * m5qs17, the stage ledger on three uncached prompts (6.7k, 18.7k and 42.3k tokens): 229, 294
    and 268 prompt tok/s. Of 250 s of prefill GPU time, the experts' item walk took 128 s (51%)
    and the exact relative attention 95 s (38%). The base ran the crate's exact walks; the crate
    serves faster ones by the owner's decisions: the tensor-core prompt walk (D117), the fast attention walks (D119) and the grouped MMA for the MXFP8 experts.
  * Decision: the base takes those walks as its defaults, with the crate's opt-outs, in shared
    homes (`sparkflash_ops::relative_walk`, `ScaledExperts::run_mma`).
    * Attention (D119: Inkling's fast attention walks by default). A prompt pass runs on the tensor cores (`relative_attn_mma`). A decode or
      verify row runs split by keys, each row in its own run order, so its bits do not depend on
      the pass's width or lanes: drafted = plain still holds. A full layer keeps per-key gains and
      value scales in two lane regions a kv head, stored as its keys are.
      `SPARKFLASH_RELATIVE_ATTENTION=exact` keeps the exact walk; `check` runs both and prints
      each layer's largest difference.
    * Experts (D117: Inkling's tensor-core prompt walk by default). A prompt pass's routed experts run the grouped MMA (`bulk_moe_*_capped`,
      their `_mx8` forms on layers 40-47), 2,048 rows a launch on a bulk state; decode and
      verify keep the band and item walks. An MXFP8 layer whose scale codes would not stay exact
      in BF16 is refused at load by name. `SPARKFLASH_EXPERT_WALK=items` keeps the item walk;
      `check` runs both.
* **Status (2026-11-30, windows m5qs18 and m5qs19).**
  * m5qs18 (`5432f711`): every rank refused at the first lane save. The checkpoint took a
    relative block's regions from 2 on, which with the key tables was 288 regions for 192.
    `5aa241f0` saves the four convolution histories (regions 2-5); the tables, like the caches,
    are stores a position addresses.
  * m5qs19 (`5aa241f0`), the check walks on a 6.7k prompt and 16-token turns, 6 of 6:

    | walk | passes | max \|fast - exact\| | max \|exact\| | values that differ |
    |---|---|---|---|---|
    | experts, prompt | 1,008 | 5.0e-4 (L35) | 40.7 | almost all (f32 sum order) |
    | attention, prompt | 912 | 1.6e-2 (L05) | 9.56 | 0.17% |
    | attention, decode rows | 4,992 | 7.8e-3 (L04) | 5.59 | 450 of 7.7M |

    Each attention gap is under one BF16 step at its magnitude.
  * Plain greedy 6 of 6 (35.2 tok/s); drafted 6 of 6 (47.7 tok/s), identical to plain on all six
    turns. Fast plain differs from the crate's plain and from the base's exact walk in wording,
    the drift the owner accepted for these walks (D117, D119 and the MXFP8 experts' grouped MMA); every turn stays coherent.
  * Speed, plain, against the crate (dg5): 117k first token 59.4 s (crate 113.9 s), 33.63 ms a
    token (38.92), repeat 29.12 ms a token (34.29).
  * The drafted 117k prompt tripped the window's 3 GiB guard on rank 0 (2,473 MiB left): drafted
    setup leaves 9,766 MiB with 7,156 MiB of lanes unmapped, plain 11,110 and 7,208.
* **Status (2026-11-30, window m5qs20, `5aa241f0`, rank 0 sampled each second).**
  * Plain at 8,320 MiB: rank 0 fell from 10.9 to 5.5 GiB over the 117k prompt and the serve's RSS
    stayed at 3.9 GiB, so the growth was lane chunks: ~48 KiB a token, one KiB of BF16 keys and
    values for each of the 48 layers. Every relative layer's cache was a position-addressed part,
    windowed ones too. The crate's budget of 8,320 MiB is one 1M context (~8 KiB a token).
  * Drafted at 8,320 MiB (this time above the guard, low 3.6 GiB): 117k first token 59.3 s (crate
    110.1 s), 25.96 ms a token (28.64), repeat 14.82 (14.49). Drafted at 4,096 MiB refused the
    117k prompt by name ("does not fit the device's lane memory") and ran the repeat at 13.40.
  * Acceptance. The crate's counters do not add up (297 accepted + 140 verify steps is 437 of
    512 tokens), so its rates are not the base's measure. On the comparable one, decode speed on
    the same six greedy turns, the base's drafted turns beat the crate's on each (41.4/57.2/45.3/
    44.6/57.0/40.8 tok/s against 33.8/49.0/37.6/38.7/48.3/35.5). Drafting's gain over plain is
    1.36x on the base and 1.33x on the crate.
  * Decision: a windowed relative layer's keys and values are a window ring that slides
    (`Layout::window`, `relative_full_layers`), as DeepSeek's window rings do: the attend reads
    the last 1,024 rows, the floor stays 16,384 behind, and a prefix adoption below a slid floor
    is already declined (`slid_past`). Memory layout only; no arithmetic changes.
* **Status (2026-11-30, window m5qs21, `c4936817`).**
  * A fixed 39,832-token greedy prompt (windows slid to row 20,480 during its prefill) gives
    identical text on the unslid `5aa241f0` binary and the slid one, plain and drafted; plain
    greedy is identical to m5qs19's on all six turns, drafted identical to plain on all six.
  * Rank 0 over the 117k prompt now loses ~0.8 GiB (~7 KiB a token, was ~48); a whole plain leg's
    low is 7.8 GiB (m5qs20: 4.9), a drafted leg's at 4,096 MiB 6.9 GiB.
  * Speed against the crate (dg5):

    | row | base, m5qs21 | crate |
    |---|---|---|
    | plain 117k first token | 55.8 s | 113.9 s |
    | plain 117k decode | 33.91 ms a token | 38.92 |
    | plain repeat | 29.37 ms a token | 34.29 |
    | drafted 117k first token (4,096 MiB lanes) | 55.6 s | 110.1 s |
    | drafted 117k decode | 21.67 ms a token | 28.64 |
    | drafted repeat | 13.40 ms a token | 14.49 |

    The base's drafted 117k turn took 149 verify steps for 512 tokens (3.4 a step).

    Corrected 2026-11-30: the base's first-token rows are not a prefill. DeepSeek's
    decoder skip was on for Inkling, so every prompt row but the last 3,176 ran layers 0-23 only
    and the upper half's caches kept an earlier sequence's rows; the halved first token is that
    skip. The 117k answer shows it: it quotes "a Python function that returns the n-th Fibonacci
    number", the greedy turn run before it on the same server, which the long prompt never
    contains. The decode rows' timings stand; their text does not.
* **S. Serving and the deletion.** `Route::Base`; every `SPARKFLASH_INKLING_*` refused by name with
  its replacement; the codecs to the shared homes; kernels renamed by operation (`one_stack`
  inkling already 0, by I2b's role names); identity and version 3 registered before the deletion.
* **Status (2026-11-30, the codec and the carried configuration).** The message/content codec is
  `sparkflash_api::inkling_codec` and its image front end `sparkflash_api::inkling_vision`, beside
  GLM's and Qwen's. The codec takes the checkpoint's `Architecture` from the caller: its end ids,
  and the tower's cells from the shared `VisionGeometry` (patch 20, merge 2 for the release, the
  same numbers the crate's typed config read). The placeholder's id is the tokenizer's id for the
  template's `<|unused_200054|>`, refused when the checkpoint names a different `image_token_id`
  (the release names none), so the crate's `IMAGE_TOKEN_ID` constant no longer gates the codec.
  The image key keeps its prefix, so a canvas keys as before. The crate keeps the host tower, the
  plan's bf16 patchify and `SpanCheck`, which its own device and group read and which go with it.
  The three carried files moved to `models/configs/` and `models/profiles/`, so no outside test
  names the crate's directory. The `SPARKFLASH_INKLING_*` refusals land with the route flip: the
  crate still reads those names until then, and refusing them first would break its serve.
* **Status (2026-11-30, the route flip and the deletion, D147: Inkling's crate deleted before its version 3 capture).** `Route::Base` on the release's
  arm (`sparkflash-model-deepseek-v41`, world size 4, the group's lanes, cubins required, no
  switches). `sparkflash-model-inkling2`, the CLI's `inkling_tp4`, its group server, seam example
  and tests, and `scripts/inkling-{env,batch,serve-group}.sh` are deleted; `serve-four-node.sh`
  serves Inkling as a TP4 group. Every `SPARKFLASH_INKLING_*` name is refused by name with its
  replacement (three read "nothing (unset it)"). `one_stack` 34,548 -> 34,465. Version 3, the
  lanes and turns of the served gate and the drafted legs run in window m5qs28.
* **Status (2026-11-30, 1M context and the device reply layer, D153).** The four-rank device
  driver went to HTTP without the Inkling response layer, so on the device arm a thinking
  message, the answer and a call's JSON reached the client as one content string and no call
  was ever returned (the layer had also inherited the client's `skip_special_tokens`, which
  drops every marker). `respond_device` puts the layer over the driver for Inkling only, and the
  layer asks for the markers whatever the client asked. Window m5ik2 (`3307cd72`): reasoning in
  `reasoning_content` plain and streamed, `get_weather` returned with `finish_reason: tool_calls`
  plain and streamed, and the result turn answered from the tool. The profile defaults to 1M:
  `speculation.draft_window = 65536` (the drafter's full layer becomes a ring), 2048-row prompt
  chunks and a 10240 MiB lane budget. Lane setup logs the bytes a position adds (8,608) and
  what a 1K sequence holds (830 MiB).
  * A lane's peak comes at the last row of a slide step, not at its last row (`4f9412ef`): one of
    1,048,592 positions holds up to 10,652 MiB on its way, so 10240 MiB backs one of up to
    1,001,472 positions alone. Admission now checks that peak, and a sequence that outgrew the
    budget while it ran alone is refused by name instead of being preempted and recomputed
    forever. About 2.5 GiB stays on the lead rank with the pool full.
  * Window m5ik3: reasoning and calls pass again; a 993,715-token needle prefilled in ~956 s
    (with the decoder skip below) and then failed in its first 8-row verify with CUDA 700,
    reported at layer 20's `epilogue_kv_store` on every rank. Open; to be rerun with the skip off
    and a core dump on the exception.
  * **The owner's agent turns hallucinated and failed their calls** (~120k-142k tokens, each
    resuming the last turn's prefix). Cause: the prompt's decoder skip. It is DeepSeek's:
    rows before the last `decoder_warm` stop after the "encoder" layers, which on DeepSeek own
    the compressed keys every later layer reads, the rest keeping a 128-row window. Inkling owns
    no compressed keys, so the encoder fell back to half the stack, and its upper 24 layers,
    whose relative attention reads every position, attended over rows an earlier sequence left.
    Prompts under 3,176 tokens never skipped, which is why the short checks passed. Fixed: the
    skip needs a layer that owns compressed keys, and asking for it without one is refused.
  * Window m5ik4 (`183366f2`, 2026-12-01): a short Fibonacci turn first, then a 145,725-token
    "main subject" turn: first token 174.8 s, an accurate summary with no trace of the earlier
    turn. A 149,743-token turn named three real topics; its cached follow-up (first token 1.2 s)
    quoted the notes' first sentence exactly; a 149,941-token tool turn made two well-formed
    parallel `search_notes` calls. The follow-up replayed cold on a fresh boot gave the same quote
    and topic, its wording parting from the cached one at a near tie in the reasoning's first
    words: the cached resume chunks the prompt at other boundaries, so its bits are not the cold
    bits (the resume drift DeepSeek has too), not stale caches.
* **Status (2026-12-01, prefill, D155 and D157, numerics version 3).** The base's Inkling prefill
  doubles at the profile's defaults (windows ipf1-ipf13, `2e09432a`): 8K 1,120 -> 2,048, 32K
  984 -> 2,030, 89.6K 884 -> 1,804 tok/s. The levers: single-plane BF16 activations for the
  relative attention and dense GEMMs (D155; the device serve never installed a profile, so the
  device arm now installs the carried prefill section for Inkling only), the experts' block
  scales read by the MMA itself, DeepSeek's 4096-row prompt chunks (D157, replacing
  the 2048 rows of the 1M default, D153), and bit-neutral moves (NVFP4 128-column stages, chained block-residual entries,
  the expert mix on the BF16 wire, BF16-held block summaries, the reduced rows convolved
  straight into the stream, and `prefill.expert_down_bands = 4`, which cuts the down
  projection's per-slot buffer from 604 to 151 MiB). The lead keeps 11.5 GiB after setup and
  ~3.2 GiB with the lane pool full; 10240 MiB backs up to 991,232 positions. Version 3 is
  registered ([report](../numerics/inkling2/v3-base-prefill.md)); a card is captured cold
  (`SPARKFLASH_PREFIX_CACHE=0`), since a held prefix resumes one id short. Open: the
  block-residual gate's entry-accuracy bar (1.032e-5 against 1e-5 on the BF16-held seed), and
  the 6k goal: at these shapes the experts are weight-read bound and the attention grows with
  the prompt, so ~2.5-3k is the honest ceiling without a further arithmetic ruling.

Order: V, then R, then A, C, M beside I and W; D after R, A and M; one four-node window for the
producer capture, the version 3 capture and the speed table; S last.

## 5. Each move's bit change and the check that holds it

For each model, written before the run, as doc 08 section 2 did for GLM's version 4:

1. Coherent greedy and sampled output on `served-gate.py`'s turns (plain, drafted, continued) and
   the model's recorded known answers.
2. A producer comparison against the BF16 capture (and the quantized release's own path for
   activations follow the release's recipe, D127), which decides faithfulness: the move must sit no further from the producer than the
   crate's current version, or the report says why.
3. Teacher-forced drift against the model's registered references and anchor: at least 98% top-1
   agreement and at most 0.02 nat mean |delta NLL| for Qwen (scale-checked against its recorded TP
   floor, 1 flip and mean KL 2.3e-04); for Inkling, inside its recorded KL of 1.2-1.55e-2 nats per
   decision.
4. Rule 4's speed table against the crate on alternated fresh boots.

A missed bar is recorded as missed and brought to the owner (the precedent of GLM's version 4, D126), never loosened.

## 6. Dense

The dense arm already reads the shared architecture, resolves names through
`sparkflash_ops::naming` and launches the shared token bodies; it has no part the base lacks. Its
move is the base's GQA (from Q1/Q2), the dense FFN on the stated walk, `Route::Base` at TP 1 and 4,
and the deletion. Its bit change is the type move (BF16 streams where the producer is BF16) and the
base's tiled bodies, held by the same four checks on the families it serves today.

### 6.1 Breakdown (D137, D138)

The base reads a checkpoint through its layout ([layout.rs](../../crates/sparkflash-model/src/layout.rs)):
`[[tensor]]` rows map stored names to the base's slots, and `[stacks.language.parts]` state the
producer's arithmetic. A family no pack transcribes has no layout, so the dense arm's one real
asset is `sparkflash_ops::naming`, which spells every tensor of a grouped-query decoder from the
checkpoint's own headers. The move turns that into a layout.

* **D137. A checkpoint no layout matches is read through a derived layout.** The shared naming
  probes the checkpoint and writes the same TOML a shipped layout holds (its `[[tensor]]` rows,
  with slots, dtypes, shapes and splits from the planned tensors); `LayoutSet::load` takes it as a
  source of this process, after the shipped and cached files, so every base reader (the plan,
  the loader, the converter) reads it the one way. A shipped or cached layout that also matches
  is an ambiguity refusal, as two files are today. Nothing is derived for a checkpoint the naming
  refuses; the refusal is the naming's.
* **D138. The derived layout's arithmetic is the Hugging Face decoder's, stated in data.** The
  derived rows say nothing about arithmetic. Its `[stacks.language.parts]` come from one shipped
  template, `models/templates/hf-decoder.toml`, which states the calculus every decoder the dense
  arm serves shares in its producer (`modeling_llama` and its copies): the norm accumulates in
  f32 and its weight multiplies the input-typed value, the softmax runs in f32 and its
  probabilities return to the query's type, RoPE rotates in the query's type, routing follows
  the config's score function. The template matches no checkpoint by itself. A family whose
  producer computes otherwise needs its own layout (`sparkflash onboard` writes the derived one
  to `~/.cache/sparkflash/layouts/` for editing), never a branch in Rust.
* **Such a checkpoint takes `Route::Base` at TP 1 and TP 4.** `serve --checkpoint` sends a
  checkpoint that no pack detects and whose derived layout and description open to the base's
  engine, as GLM's; `SPARKFLASH_DENSE_DEVICE=0` still keeps the host reference, and `=1` now
  requires the base (a checkpoint it refuses is a boot refusal naming why).
* **The dense parity suite becomes the base's.** `dense_parity.rs` holds the dense arm
  against the host reference on in-memory fixtures; its base form writes the same fixtures to a
  temporary checkpoint and holds the base's forward against the host on the same rows (BF16
  stream, the base's tiled bodies), at worlds 1 and 2. `sparkflash onboard` emits the derived
  layout instead of a crate.
* **FP8 key/value heads may share a scale block; a rank reads the blocks its heads fall
  in.** A key/value split cuts whole heads. Its inverse scales' rows are 128-row blocks, which
  two 64-row heads share (the battery's dense checkpoint: four such heads). The derived plane
  states its block on the split (`split = "kv_rows"`, `tile = 128`), the layout checks its rows
  are the blocks of `kv_heads x head_dim` and carries the heads' rows (`kv_head_rows`), and the
  converter plans the plane as `ShareKind::HeadBlocks`: the heads split as `TpAxis::KvHeads`, and
  a rank reads the blocks its heads' rows fall in (four heads over four ranks: ranks 0/1 block 0,
  2/3 block 1; a share the even split already gives states no run and keeps its plan hash).
  Since the base reads a share's local row i at block i / 128, a share that starts inside a
  block and runs past it is refused by name at load (six 64-row heads over two ranks). No
  arithmetic changes: each row reads the scale its producer stored for it. All eleven fixtures
  derive and open on the base at worlds 1 and 2 with their own heads.

* **Status (2026-11-30, window m5qs27, `0df5b007`).** The crate's device arm at TP 4: prefill
  of 4,096 tokens 11,642 and 11,670 tok/s, decode 246.0 and 229.0 tok/s. Every base leg (TP 1, 2
  and 4) failed to open: the dense checkpoint is a lone `model.safetensors`, and the base's
  workers required an index, so the base now opens a lone `model.safetensors` from its header. The host reference timed out (15 minutes for five
  prompts of 32 tokens) and the crate reports no generated token ids, so m5qs28 compares the
  base against the crate's text and logprobs.

* **Status (2026-11-30, window m5qs28, `6f087a1f`).** The host reference (world 0) wrote its
  logprobs for three prompts. The crate at TP 4: prefill 11,695 and 11,708 tok/s, decode 272.5
  and 264.3 tok/s; at TP 1, 6,763 and 298.9. The crate refuses a token-logprob request (503: no
  logits), so the base is held against the host reference's logprobs and against the crate's
  served text. Every base leg refused the checkpoint by name: `language.quantize.activations =
  dynamic`, which the derivation states and the device's stated runs did not name. Decided here:
  the stated walk runs it, each 128-wide input tile quantised at run time; a derived stack whose
  facts the stated runs do not all name is now a failing test
  (`every_derived_stack_opens_on_the_stated_device_runs`).

Steps: (1) the description of an all-grouped-query stack (its `gqa_*` geometry, the routed facts
only where a layer routes); (2) the derived layout and the template; (3) the route; (4) the
parity suite on the base, run on the device; (5) onboard; (6) the deletion with Qwen's and
Inkling's.

## 7. Out of scope

Dory (doc 05 decision 6). Qwen3.8 FP8 and Qwen3.6 FP8 (skipped for now; the Qwen crate
keeps their route). Qwen's vision tower (never served; the device keeps refusing images).
New releases. Speed work beyond rule 3's "faster body wins" and the speed table's no-regression
bar.

## 8. Stopping

As doc 08 section 7: a step that cannot be made free for the released DeepSeek is reverted,
measured and brought to the owner. A slower model after its move needs the owner's OK; a slower
DeepSeek is not acceptable.

## 9. Carried to the follow-up milestone (D159: milestone 5 closes with Inkling on the base)

* **Qwen3.8-Flash-Next NVFP4.** The flip to `Route::Base` (S1), S3 to S5 and the crate's outside
  references. The base meets the bars (drift as accepted in D149, prefill in 8192-row chunks per D152, decode m5qs27). The FP8
  releases keep the crate until they move, so the crate itself stays.
* **Dense.** Section 6.1 steps 3 to 6: the route, the parity suite on the device,
  onboard and the deletion. The description, the derived layout and the template are built.
* **Inkling.** The block-residual gate's entry-accuracy bar (1.032e-5 against 1e-5) and the
  prefill ceiling noted in section 4's last status.

