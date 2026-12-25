# Milestone 7: Laguna-S-2.1 and its DFlash drafter on the base

Status: **done 2026-12-07 (D242-D254 in the register): L1-L7 2026-12-06, L8, the battery, 2026-12-07.** The owner picked the release: Laguna-S-2.1 with its DFlash drafter,
served on the KV pool. The owner gave autonomous authority for milestones 6 and 7 on 2026-12-05.
Each decision below is recorded in `docs/DECISIONS.md`, to be reviewed.

This is item 7 of [05-runtime-models.md](05-runtime-models.md) section 6: "a model the owner picks,
onboarded with zero Rust unless it has a new part kind". Milestone 6
([11](11-no-model-dispatch.md)) left one serving path and one weight path. So the release is a
layout file, plus Rust only where Laguna has a part no served model has had.

## 0. Where it starts

* **The tree.** `m7/main` branches from `m6/main` once doc 11's S7 end battery is recorded.
* **The checkpoints.** Both are in the lead's hub cache, which is the pool host's bulk store mounted
  on every node:
  * `poolside/Laguna-S-2.1` at `00af5a51`: 46 shards, 219 GB, all BF16, OpenMDW-1.1;
  * `poolside/Laguna-S-2.1-DFlash` at `b0486d15`: one 2.1 GB file.
* **The producer reference.** transformers `models/laguna` (5.24, in the lead's
  `glm-producer-gpu2` venv). The modular file builds Laguna from Afmoe's attention, Gemma 3's
  per-type rotary, Qwen3.5's partial rotation and top-k router, Qwen3's experts and GLM-4-MoE-Lite's
  decoder layer. The drafter's reference is vLLM's `laguna_dflash` (the drafter's README); no copy of
  it is on the lead, so line D reads it before anything is built.
* **What the scan says.** `sparkflash onboard poolside/Laguna-S-2.1` at `2669e65b` derives a
  description with no layout. Every part resolves to a kernel at sm121, but the description is wrong
  in four ways the scan names:
  * 16 config keys are unknown: `gating`, `gating_types`, `num_attention_heads_per_layer`,
    `moe_routed_scaling_factor`, `moe_router_logit_softcapping`, `moe_apply_router_weight_on_input`,
    `rope_parameters.full_attention.attention_factor`, `rope_parameters.sliding_attention.rope_type`,
    `mlp_only_layers`, `decoder_sparse_step`, `router_aux_loss_coef`, `attention_dropout`,
    `use_cache` and `auto_map` (three keys);
  * every sliding layer's `q_proj` and `o_proj` hold 72 heads where the plan expects 48;
  * the plan expects Qwen2-MoE's `shared_expert_gate`, which Laguna does not have;
  * `g_proj` and `e_score_correction_bias` are claimed by no part.

## 1. The release

| | Laguna-S-2.1 |
|---|---|
| Layers | 48: layer 0 dense (SwiGLU 12,288), 1-47 routed |
| Width | hidden 3072, vocabulary 100,352, untied head, RMSNorm eps 1e-6, pre-norm residual |
| Attention | grouped-query, 8 key/value heads of 128. Every fourth layer (0, 4, ..., 44) is full attention with 48 query heads. The other 36 layers slide over 512 positions with 72 query heads |
| Query and key norms | per-head RMSNorm over 128, before the rotation |
| Rotary | full layers: theta 500,000, the first 64 of 128 dimensions, YaRN (factor 128 over 8,192, beta 32/1, attention factor 1.4852 on cos and sin). Sliding layers: theta 10,000, all 128 dimensions, unscaled. NeoX half rotation |
| Output gate | `softplus(g_proj(x))`, one value per head (`g_proj` is hidden to heads), in f32 then cast, times the head's attention output before `o_proj` |
| Router | BF16 logits over 256 experts, sigmoid in f32, plus a BF16 selection bias, top 10, the chosen scores renormalised and cast to BF16 |
| Experts | 256 SwiGLU experts of 1,024 plus one ungated shared expert of 1,024. The routed sum is multiplied by 2.5, then the shared row is added. transformers sums the weighted expert rows in BF16 in ascending expert order |
| Window | 1,048,576 positions |
| Sampling | `generation_config.json`: temperature 1.0, top_k 20, top_p 1.0, min_p 0. End ids 2 and 24 |
| Prompt | `chat_template.jinja` with `{% generation %}` tags, thinking on by default. Tool calls are `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`, the format GLM's replies already use |

The drafter (`DFlashLagunaForCausalLM`) has 6 sliding layers (512) of the same attention, with
72 heads, a fused `qkv_proj` and the per-head softplus gate, and a dense SwiGLU of 12,288. It reads
the target's hidden rows after layers 1, 10, 19, 29, 38 and 47. Each tap has its own RMSNorm, then
`fc` (18,432 to 3,072) and `hidden_norm`. It drafts blocks of 16 from mask id 12, with
`causal = true` inside the block. It shares the target's embedding and head. The release's
`generation_config.json` names it with 15 speculative tokens.

## 2. What the base does not have

Each item is a new part kind or a new fact on an existing one. Everything else in section 1 is
already served:

* grouped-query attention with query and key norms, on Qwen;
* sigmoid routing with a learned selection bias, on GLM and Inkling;
* the BF16 token route with its held combine;
* the dense SwiGLU layer;
* the chat-template engine with `{% generation %}` tags;
* the arg-key tool-call reply format;
* sliding windows over a ring cache, on Dory and Inkling's attention bodies.

| Id | Gap | Where |
|---|---|---|
| G1 | **Per-layer query heads.** The architecture already carries `heads` on each layer; the reader takes one count for the whole stack | architecture reader, layout shapes |
| G2 | **The per-head softplus output gate** from its own projection. Today's grouped-query gate is Qwen's: sigmoid, one value per channel, folded into `q_proj` | description fact, host body, device kernels |
| G3 | **A sliding window on the grouped-query body**, with each layer type's own rotary. The per-type rotary already parses (Dory's looped release keys it the same way); the base's host and device run one rotary for the stack. The sliding layers also need a **query group of 9** (72 query heads over 8 key/value heads, 18 over 2 at world 4): `token_attention_sm121` serves groups 1, 2, 3, 4, 6, 8 and 12, so the scan's only unresolved rows at sm121 are those layers' attention | host body, device attention (decode, verify, prefill) and its group-9 tiles, cache sizing |
| G4 | **YaRN's attention factor on the rotated dimensions only.** DeepSeek's YaRN scales the softmax. Laguna's multiplies cos and sin, so only the first 64 dimensions of each query and key are scaled | rotary fact, host and device rotary |
| G5 | **The routed scale, the ungated shared expert and BF16 router logits.** The token route has a route scale (Inkling's). Laguna applies it to the routed sum before the shared row is added. Its router rounds the logits to BF16 before the f32 sigmoid (`F.linear` in BF16, then `.float()`); the layout states that as the new fact `language.moe.router_logits = "bfloat16"`, which the host runs since L2 and the device since L3. Softcapping and weights-on-input are refused by name unless they are 0 and false | description facts, token route, combine |
| G6 | **BF16 routed experts on the tensor cores**, for prefill chunks and for decode and verify rows. The shared token route owes this: the BF16 token route runs row passes | kernels, the stated route |
| G7 | **Laguna's DFlash drafter**: a block drafter over tapped target rows, with Laguna's own layers | drafter kind, device drafter |
| G8 | **The KV pool for sliding layers.** A sliding layer needs only its last 512 rows, but a pool page must still give a resumed lane exactly what a cold prefill would have built | KV layout, the pool leg |

## 3. The lines of work

Each line ends with its tests passing. The cluster gate runs once per line that moves device
bits, in one window.

* **L1. The layout and the reader.** `models/layouts/laguna.toml` states the release: the `[release]`
  card, every config key read or ignored with a reason, the parts and their facts, and every tensor.
  The reader learns the generic spellings: `num_attention_heads_per_layer`, `gating` and
  `gating_types`, `mlp_layer_types`, and the rotary `attention_factor`. Laguna's skeleton (its
  config, index and shard headers, with no weights) joins the lead's skeleton set. Done when the scan
  of the real checkpoint shows no unknown key, no unclaimed tensor and no shape mismatch, and
  `tests/plan_pins.rs` pins its plan.

  What L1 found:
  * Laguna's config names no routing rule (no `scoring_func`, no `topk_method`), so `onboard --emit`
    cannot derive one. The layout states it as facts (`language.moe.router = "sigmoid"`,
    `language.moe.selection_bias = "learned"`), which the layout applies to the typed stack. A
    config that states either key is checked against the fact and refused when they disagree.
  * `mlp_only_layers` and `decoder_sparse_step` are Qwen2-MoE's spellings; transformers' Laguna
    does not read them, and `mlp_layer_types` decides. The reader reads both and refuses a document
    where they disagree with `mlp_layer_types`, so neither is ignored.
  * The release states no output limit, so `max_output_tokens` is the window, as Inkling's is.
  * The scan of the real checkpoint's headers is clean: every config key read or ignored with a
    reason, every tensor claimed, every shape as planned. Until L2 and L3 run them, the base
    refuses what it does not build by name. Since L2 the host runs them, and only the device's
    stated walk refuses them (L2 below).
* **L2. The host reference.** The host forward runs G1-G5 in the producer's types. A tiny Laguna
  (random weights, two full and two sliding layers, a 16-position window, 8 experts) is generated
  by transformers on the lead. Its logits for a fixed prompt are committed as a fixture. Done when
  the host matches the fixture inside the served gate's 0.05-nat near-tie band (D206), and the derived parity gate serves it.

  What L2 found:
  * Each grouped-query layer takes its own geometry through `ModelConfig::mixer`. The description
    carries two: the full layers' (`gqa`) and the sliding layers' (`gqa_windowed`, from the
    `gqa_windowed_*` facts), each with its heads, window, rotary and YaRN scaling. A sliding
    layer's own YaRN scaling is stated as `gqa_windowed_rope_scaled`, which no release states yet.
  * The YaRN frequencies follow transformers' arithmetic (`truncate`, f64 band edges, f32 tensor
    steps). The attention factor multiplies cos and sin before they narrow to BF16. A stated
    scaling without `attention_factor` is refused by name, since the producer's default for it
    reads fields the description does not carry.
  * The gate's form is stated by `gqa_gate_form`. Qwen's query-carried gate stays `gated`; an own
    projection (`attn.wg`, one row a head or a channel) is `own_gate`. Its softplus uses torch's
    threshold of 20 and narrows before the multiply. A stated activation that is not its form's
    (sigmoid for the query-carried gate, softplus for an own one) is refused by name.
  * The MoE steps are three new layout facts. `moe.router_logits = bfloat16` rounds the logits
    before the score function. `moe.combine = bfloat16` adds each weighted expert row into a BF16
    row in ascending expert order. `moe.route_scale = routed_sum` scales the combined row in BF16
    rather than each weight. Each needs a BF16 stream, so a stack that states one without a stream
    type is refused by name.
  * Until L3 the device refused what the host ran ahead of it, by name: the wiring sat on its own
    list (`described::HOST_AHEAD`), which the device's stated walk did not read, and
    `ModelConfig::host_only_forms` named the geometry. L3 folded both away.
  * The host engine's validation required Sinkhorn passes of every stack without a block residual.
    A plain residual has none, so no plain-residual stack could open the host engine. It is exempt
    now.
  * The fixture (`crates/sparkflash-engine/tests/fixtures/laguna-tiny`) is the config and the
    producer's top eight log-probabilities at each of 24 positions. The weights are the shared
    writer's at seed 7 in one shard, which the test writes again; transformers 5.24 ran them on the
    lead's CPU with its default SDPA attention. Every argmax agrees. The largest log-probability
    gap over the top eight is 0.05 nats, a few BF16 steps of the head's logits. Eager attention
    gives the same spread. Token by token and in chunks across the window, the host's logits are
    bit-identical to the whole prompt's.
  * The argmax alone does not see the geometry: the random head's wide rows decide every position.
    So the test also bounds the log-probability gap at 0.1 nats. Dropping the window moves it to
    0.41, the YaRN scaling to 0.33 and the softplus gate to 1.65.
  * The derived parity gate compares the device with the host. The device refuses Laguna until L3,
    so the tiny joins the gate's fixtures with L3.
* **L3. The device's attention.** G2-G4 on the grouped-query body, in all three passes. The
  softplus gate fuses into the attention output as Qwen's sigmoid gate does. The window and the
  per-layer rotary come from the stated walk's layer rows. Tensor cores everywhere: the MMA decode
  and prefill bodies take the window. Done when the tiny Laguna serves on the device and agrees with
  the host.
  * Every pass attends on the tensor cores through the shared prompt body that Dory and Inkling
    use (`shared_attn_mma_body`), under Laguna's own policy (`gqa_attn_mma16/64/128/256`):
    each head's value is narrowed, then multiplied by the narrowed softplus of its own gate, as
    the host does. The body already takes a window and a group up to 16, so the sliding layers'
    group of 9 needs no new tile. Qwen's split bodies keep their records: a layer with a window
    or an own gate is refused by name there, so nothing is served on a body that ignores either.
  * Each grouped-query layer opens with its own shape (12 query heads on a full layer and 18 on a
    sliding one at world 4), its own rotary and its window. The rows carve the widest. A YaRN
    layer's frequencies are computed on the host by the same function the host forward uses and
    uploaded once (`token_rope_table`), and the attention factor multiplies cos and sin before
    they narrow, as on the host.
  * The own gate is projected beside the query (`attn.wg`), one value a head or a channel.
  * G5 moved here from L4, since the tiny cannot serve on the device without it. The router's
    projection rounds its logits when `moe.router_logits = bfloat16`. The weights take the typed
    router's rounding. A new combine (`token_combine_held_summed`) rounds the routed sum after
    every add in ascending expert order and multiplies the rounded sum by the route scale in BF16
    before the shared row is added. The router then scales each weight by one. A stack that
    rounds or scales its sum over f32 weights is refused by name.
  * The cache stays linear until L6 gives the sliding layers rings: the window masks keys, and
    nothing is evicted.
  * Decode over a long context launches one block per key/value head and has no split over keys,
    so a 1M-position decode would be slow. L5 adds the split before it measures the real release.
  * The tiny Laguna joins the base parity gate (`DESCRIBED`), written by the described writer at
    the host reference's seed, with the gate's lanes and pool legs. The device's dense kernels
    take a hidden width in steps of 128, so the gate writes the tiny at device widths (hidden
    256, intermediate 512, expert and shared widths 64, head 64). The serve opens its host
    reference only for a layout that states one, so the gate takes Laguna's host answers from the
    host engine in the test's own process: greedy, until the tokenizer's turn ends. Its template
    reads the thinking switch the layout names, as the serve requires. All 12 fixtures pass on a
    GB10, the tiny Laguna with its lanes and pool legs.
  * The tensor-core body runs the FlashAttention-2 recurrence: it narrows each tile's unnormalised
    weights to BF16 and divides by the f32 denominator at the end. The host engine runs the eager
    arithmetic: it narrows the normalised weights. Both are BF16 attention as the producer runs
    it (the fixture's SDPA and eager attention gave the same spread). They part on about half the
    values, every row within two BF16 ulps. So the device test holds the body against its own
    arithmetic on the host (`attend_tiles`): 99.4% to 100% of the values are bit-equal over every
    shape. The rest come from the MMA's own order in a score's sum: an f32 ulp that tips one large
    weight across a BF16 step moves its head row by up to that step. So rows are held within two
    ulps, against both the tiled and the eager arithmetic. The host engine stays eager, as L2
    checked it against the producer (D242: Laguna's attention held to its FlashAttention arithmetic).
* **L4. The device's experts.** G6 (G5 went with L3): a BF16 grouped MMA body for chunks, and BF16
  MMA expert passes for decode and verify rows. The combine stays L3's summed held combine. Done
  when the tiny Laguna agrees with the host at 1, 8 and 64 rows, and the BF16 passes beat the row
  passes on the real shapes.
  * One body serves every row count: the held BF16 experts run the shared grouped tile
    (`GroupedTokenExperts`, form `Bf16Held`) in prompt chunks, verify blocks and decode steps.
    A prompt chunk reads each expert's weights once per 128 of its slots. A row's result does not
    depend on the rows beside it, so lanes, chunking and a pool resume keep a cold prefill's bits.
  * Gate and up run in one launch over K slices fixed by the shape (4 on the release's rank
    share), which put more blocks on a step's few items. `token_swiglu_held_parts` adds the
    slices in order before the held SwiGLU. The slices never depend on the rows, which is what
    keeps the arithmetic one.
  * A held layer the tile does not cover (an expert width that is not a multiple of 32) keeps the
    token passes, logged once at open.
  * The device test holds both walks to an f64 host walk: the grouped walk is 99.4-100% bit-equal,
    every row within two BF16 ulps. The bar was one ulp before the first run (the one-arithmetic rule, D243, says why it
    moved). The base parity gate's 12 fixtures pass with lanes and pool legs.
  * On the release's rank share the tile beats the token passes from 64 rows up (1.06x at 64,
    3.7x at 256, 18x at 2048) and is 8-18% slower at 1-32 rows. The decode sizes' gap goes to
    L5 (D243: one expert arithmetic at every row count).
* **L5. The real release.** Convert at world 4 and serve on 8011.
  * Decode's experts at the DRAM floor: a few-row form of the grouped tile whose weight stream
    reaches the floor (about 175 us a layer at 1 row on the rank share), with L4's arithmetic
    kept, so it beats the token passes at 1-32 rows as well (D243: one expert arithmetic at every row count).
  * Known answers.
  * Teacher-forced agreement with the producer over the numerics corpus. The producer runs
    transformers layer by layer on one node, because 219 GB does not fit in one node's memory.
  * `numerics.py capture` twice, then register version 1 with a report.
  * The served gate and decode at 1, 4 and 8.
  * Done so far: group 9 in the catalogue, the template's self-read `set`, the
    release's vLLM-only generation keys waived by name, keys cut at fixed positions so a
    decode step splits its keys with a chunk's bits (D247: tiles at absolute key positions), the few-row expert form at 1-32 rows
   , rank files on every node's own disk, and prompt chunks at an exact step's bits
    so a resumed prompt answers as the whole one does (D250).
  * Done 2026-12-06. Version 1 is registered (D251, `docs/numerics/laguna/v1-base.md`): two free
    captures bit-identical, known answers 3 of 3, and teacher-forced on the producer's own
    arithmetic (the release's model class streamed one decoder layer at a time) at 98.94% top-1
    and 1.69e-02 mean absolute NLL over 941 positions. Plain decode on build `d01d2850`, 256
    tokens a stream: 30.0-31.2 tok/s alone, 66.8-66.9 four at once, 73.1-76.0 eight at once.
    Eight at once is six: beside production the window's lanes get 2,572 MiB a rank (0.82 of
    the tightest node), and each running sequence is promised a 4,096-row reply in 2 MiB chunks
    over 48 layers, so the seventh and eighth wait for a stream to end (about 19 s to first
    token). A serve with the node to itself has several times the budget.
* **L6. The pool.** G8, and the pool leg of the parity gate (D221: the KV pool is global) on the tiny Laguna and the real
  release. The cache sizes each layer by its own reach: a sliding layer holds a ring of 512 rows
  (plus the verify block), a full layer the whole window. At 1M positions the 12 full layers'
  keys and values are 12 x 2 x 8 x 128 x 2 bytes = 48 KiB a position before sharding, so the
  sliding layers' rings are what keep the window inside memory. A pool page keeps the full layers'
  rows and the sliding layers' last 512, which is everything a resumed lane's cold prefill would
  have left in its rings.
  * Done 2026-12-06. The sliding grouped-query layers' keys and values are window rings,
    as a relative block's windowed layer's are, and a resume point carries their window (the
    window plus the first key tile's rows). A sequence now adds 12,576 bytes a position past its
    windows, against 49,440 with every position kept: one of 262,160 positions holds up to
    4,106 MiB on its way instead of 12,290, and a 2,572 MiB lane budget backs one of 126,976
    positions instead of 51,200.
  * The base parity gate passes 12/12 with lanes, the pool and the partial-resume leg, the tiny
    Laguna included (window w11).
  * On the release (window w11c), a 30,063-id prompt whose rings slid past 16,384 rows answers
    bit for bit as the build that keeps every position. A 30,093-id prompt that resumes 30,062
    positions from the pool (1,486 MiB in 0.91 s) answers bit for bit as the same prompt whole,
    in 2.8 s against 19.8 s.
* **L7. The drafter.** Read vLLM's `laguna_dflash` and write the drafter's facts into
  `models/drafters/`. Run its forward on the host against a transformers-style reference of the
  drafter, then on the device. Done when it serves losslessly: greedy output equals the undrafted
  output. Report its acceptance and the speed it buys at 1 and 8.
  * Done 2026-12-06 (D252: the drafter's sliding layers on the top-level rotary base). The drafter runs on the DFlash 2 arm in Laguna's form: the six tap
    rows normed per tap before `fc`, each layer's context normed before its keys and values,
    `qkv_proj`'s fused rows read as q, k and v, the per-head softplus gate after attention, no
    convolutions and no selector (each mask row takes its head's argmax). The host reference
    `scripts/laguna-dflash-reference.py` runs it in torch on the streamed producer's taps.
  * Its sliding layers take the release's top-level rotary base, 500,000, as vLLM serves them.
    The greedy walk over version 1's free capture accepts 2.43 drafts a step at 500,000 and 2.13
    at 10,000 (Laguna's own sliding base, which a transformers read of the file would give).
  * The carried profile names it by kind (`speculation.drafter = "dflash"`) and enables
    drafting; a missing cached drafter is refused by name.
  * Lossless: drafted greedy text captures of the numerics corpus (no logprobs, since a scored
    request takes the plain step) equal version 1 on every prompt, at both bases, and again on a
    prompt resumed from the pool. The undrafted serve on the same build answers version 1's
    fingerprint bit for bit.
  * Acceptance on the device: 3.25-3.30 tokens a step against the reference's 3.43 (2.97
    against 3.13 at 10,000). Five of eight prompts land within two steps of the reference walk;
    retrieval and the short raw continuation take 4-7 more steps on the device.
  * Speed (window w14, 256 tokens a stream, the probe's essay prompt): 40.6-42.2 tok/s alone
    against 34.8-35.2 undrafted, 71.1-73.0 four at once against 66.7-67.4, and 73.7-76.2 eight at
    once against 69.7-70.6.
* **L8. The battery.** Every registered release, as doc 11 S7, plus Laguna with and without the
  drafter and with the pool. Ran 2026-12-07 on the closing build (window s8b, then a speed window).
  * The parity gate passes on all 12 fixtures, Laguna's included. Device suites: forward 435 of
    435; the ops `one_stack` CLI line gate and the plans router test fail as they did before the
    milestone (pre-existing). The forward suites pass again (435 of 435) at the fix that carries a bulk prompt's last-row block summaries.
  * Numerics checks pass: GLM v6, Qwen3.8 NVFP4 v2, Qwen3.8 FP8 v1, Qwen3.6 FP8 v1, Laguna v1.
    The Qwen4, Inkling and DeepSeek fingerprints equal milestone 6's captures (DeepSeek's at the released-boundaries
    build; DeepSeek's version 2 is taken on the official checkpoint, see the close-out below). That block-summary fix then moves Inkling's (85de14cb), as
    a fix to its first-token head must; on that build GLM and Qwen3.8 NVFP4 pass their checks and
    Qwen4's capture is unchanged.
  * Known answers 3 of 3 on every release but DeepSeek's 2 of 3: the no-BOS "capital of France"
    prompt, the knife edge recorded with the released boundaries (D254). Lanes, sampled lanes and interleave pass everywhere but
    DeepSeek's lanes and interleave (NUMERICS section 7's open item); the turns gate fails on every
    release, as before.
  * Laguna drafted: both captures' texts equal the undrafted text on all 8 prompts; 3.25 and 3.30
    tokens a step against the reference's 3.43.
  * Speed (256 tokens a stream, three rounds): Laguna undrafted 32.8 tok/s alone, 78.8 four at once,
    99.5 eight at once; drafted 41.0, 87.2 and 95.6. DeepSeek undrafted at the released-boundaries build (D254) against
    the build before it, twice each: 47.3 and 46.7 against 47.6 and 47.3 alone, 188.7 and 189.2
    against 188.0 and 188.7 eight at once, so the released arithmetic costs no measurable decode speed.
  * The producer comparisons the released-boundaries work began: GLM holds. Inkling holds once a bulk prompt's last
    row carries its block summaries to the head: the prefill's last row read the decode
    rows' stale summaries, so the first token after a long prompt depended on earlier requests.
    The served gate's new `first` check fails that build and passes the fixed one, DeepSeek, GLM,
    Qwen4 and Qwen3.8 NVFP4.
  * The close-out, 2026-12-08, at the fix (99bc35a5). `first` passes on Laguna (0.000 nats),
    Qwen3.8 FP8 (0.000) and Qwen3.6 FP8 (0.014), and each passes its numerics check. DeepSeek's
    cold text capture equals the build before the fix (84a69782) with the same known answers, so
    production serves the fixed build since 2026-12-08, `first` 0.114 on the pool.
  * DeepSeek version 2, on the official checkpoint (D257: DeepSeek's numerics held to the
    release's own `inference/model.py`). The cluster's production DeepSeek is a fine-tune that
    shares the official description (doc 11 S4e), so its captures (84a69782) are not the
    release's bits; every node still holds the official 1017 snapshot, and version 2 is captured
    on it at the fix's binary. Logprobs evidence, two boots bit-identical (1a9b7103), known
    answers 3 of 3, `first` 0.120. The anchor is the release's own `inference/model.py` and
    `engram.py` on the CPU (`scripts/deepseek-anchor.py`); teacher-forced on its 958 tokens the
    device holds 97.70% top-1 and 3.69e-02 nat mean abs NLL
    ([report](../numerics/deepseek/v2-official-logprobs.md)). Production went back to the
    fine-tune on the fixed build with the pool after the window.
  * Inkling is not registered at 85de14cb: that capture is the cluster's fine-tune, and no node
    holds the official Inkling-2-Small checkpoint (only converted rank files without a
    manifest, which cannot be served). Registering the release's bits needs the official
    checkpoint downloaded; otherwise the fine-tune needs a row of its own.

## 4. Checks

* **Bits.** Laguna is new, so there is nothing to keep equal. Its version 1 is its first capture,
  held to the producer by teacher-forced agreement. The other releases must not move: a line that
  touches a shared body reruns their numerics check. G3 and G6 extend shared bodies, so a layer
  without a window, or an FP8 expert, must take today's code path.
* **The producer comparison** is what a new release has instead of a crate to match. The bars are
  NUMERICS.md section 5's: the known answers, the release's own NLL on its free tokens, and
  teacher-forced top-1 and mean absolute NLL against the producer. The producer runs in BF16 as
  released.
* **Lossless drafting.** A drafted greedy run must equal the undrafted one token for token.

## 5. Decisions taken under the mandate

* **The demonstration does not take production.** Production stays on Qwen4 at port 8000. Laguna
  serves on 8011 inside windows, and production is restored after each one.
* **Rank files on every node's own disk.** A serve never reads weights over the bulk-store
  mount: at ~25 MB/s a world-4 window spent about 40 minutes on rank 0's 55 GB alone, and every
  window would pay it again. The checkpoint lives on node0's own disk (copied once over the
  inter-node link, ~2 minutes), is converted there at world 4 one rank at a time, and each rank
  file goes over the link to its node's local disk. The serve names that home with
  `SPARKFLASH_CONVERTED_DIR`; `--checkpoint` names node0's local snapshot, and a worker without
  one reads only the config, tokenizer and tensor headers from the mount's. The owner freed room
  on node0 rather than have anything served from the mount. Boot is about 30 s.
* **Sampling and thinking defaults** follow the release, as the sampling-defaults order (D174) and the checkpoint's own template (D173) say: temperature 1.0 and
  top_k 20, and thinking on unless the request turns it off.

## 6. Out of scope

* Laguna's other releases (XS.2, the GGUF builds).
* FP8 or NVFP4 Laguna. The release is BF16, and the engine does not quantise a release by itself
  (D124: a model keeps its own architecture and its producer's types).
* Switching production to Laguna. That is the owner's call after the report.
