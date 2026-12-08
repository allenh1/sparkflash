<!--
Copyright (c) 2026 Hunter L. Allen

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# GLM-5.3-Flash, numerics version 4: the base, on the producer's types

**Registry state: retired by version 5** ([v5-bulk-prefill.md](v5-bulk-prefill.md), 2026-11-29: "the
base's prompt chunks run on the bulk bodies and split by rows"). Registered as version 4
(`numerics/references/glm53-tp4-sm121a-v4.json`, `a903ff5e…`, captured 2026-11-27 on build
`2ef0a277`, binary `f216c40d`). Version 3 is retired with "the GLM crate is deleted; version 4
serves GLM on the base engine, on the producer's types"; its reference stays committed as the card
this report measures against.

Version 4 is milestone 4's move ([08-glm-on-the-base.md](../../engine/08-glm-on-the-base.md)):
GLM-5.3-Flash runs on the shared base engine, built from its description, and the GLM crate is
deleted. Two things move the bits at once, as rule 2 of that document declares:

* **The types (D124: a model keeps its own architecture and its producer's types).** Each value takes the type the producer computes it in: BF16 streams and
  module outputs (the config's `dtype`), f32 only where `modeling_glm5_next.py` casts to it.
  The crate (version 3) ran f32 throughout, wider than the model.
* **The reorders.** The absorbed MLA (an allowed reorder, D125: the same linear map in another order, held by the
  host reference's expanded mode), the stated bodies' sum orders, and the FP8 activation scale
  in the producer's `amax * (1/448)` form (`309061a9`, `0601a1a7`).

What does not move: the dynamic FP8 activation scheme on 128-column tiles, the E4M3 latent cache
of the attention window (version 1's served trade, `v1-e4m3-window.md`), the row GEMV decode, the
KDA body, the DFlash 2 drafter and the converted file.

## The verdict, and the bar it misses

Rule 2 named three checks. Two pass; the drift bar is **missed**, and the owner registered
version 4 with the miss recorded (2026-11-28, D126). The bar is not raised.

| check | bar (written before the move) | measured | verdict |
| :-- | :-- | :-- | :-- |
| coherent output, greedy and sampled | the served gate's prompts | coherent (below) | pass |
| producer comparison: version 4 no further from the producer than version 3 | v4 <= v3 | 3.206e-02 against 3.318e-02 nat (median rel L2 1.695e-02 against 1.915e-02) | pass |
| teacher-forced drift against the version-3 reference | top-1 >= 98%, mean abs NLL <= 0.02 nat | 97.89%, 2.851e-02 nat | **missed** |
| teacher-forced drift against the anchor | the same | 96.60%, 5.244e-02 nat (version 3 itself: 96.70%, 4.63e-02) | **missed** |

The miss has one cause, measured below. The ceiling sits under the dynamic FP8 scheme's own
noise. Any change to a value's rounding re-draws E4M3 activation codes, about 12x a layer. So no
type map that is faithful to the producer lands within 0.02 nat of version 3's particular codes.
The producer itself, run three ways on one checkpoint, scatters by more than the ceiling.

## The served model (run `v4d-20261128T034843Z`, build `2ef0a277`)

The released checkpoint at four ranks, the served defaults with drafting and warm-up off, the
reference suite's eight prompts at 128 tokens each (997 scored positions).

* **Reproducible.** Two free captures are bit-identical (`numerics.py check` of the second
  against the first: PASS `a903ff5e…`). The first is the committed card.
* **Against version 3, teacher-forced** (`numerics/captures/glm53/v4-v3-forced.json`): top-1 97.894%, mean abs
  NLL delta 2.851e-02, mean delta +6.18e-03, max 1.212.
* **Against the anchor** (the f32 latent cache, `numerics/captures/glm53/v4-anchor-forced.json`): top-1 96.598%, mean abs 5.244e-02. Version 3
  against the same anchor is 96.70% / 4.63e-02, the E4M3 cache trade.
* **The cache held equal.** With `SPARKFLASH_LATENT_CACHE=f32` on version 4 (run
  `v4f-20261128T042254Z`), against version 3: 97.593% / 2.893e-02; against the anchor 97.010% /
  4.645e-02. Without the raw-continuation prompt, against version 3: 98.10% / 2.31e-02. That
  prompt sits about 0.2 nat from the anchor whatever the cache form (version 3: 0.185 nat mean,
  4.83 max). So version 4's own move is about one E4M3 cache trade, and the bar asked for half
  of one.
* **Nothing switchable causes it** (run `v4f-20261128T042254Z`). `SPARKFLASH_DECODE_MMA=off` and
  `SPARKFLASH_OPT_{ROUTER,SEAMS,SELECT,HEAD,MOE,MISC}=0`, one boot each, are bit-identical to the
  default. GLM's stated walk decodes on its own tiled row GEMV and its own FP8 expert body.
  Those six and `SPARKFLASH_OPT_{GEMV,ATTN}` name images the stated walk never launches (only the
  one-shot collective is reached, through the stated reduce), so asking for one (`=1`) on a
  stated stack is now refused at open by name; `=0` stays accepted
  (`refuse_stated_unreached_images`).
* **The floor** (the card's `floor`): the forced comparison above, the reference's own mean NLL
  0.1276 a token, and three known answers (France: " Paris", gold: " Au", 2 + 2: " 4").
* **Coherent output.** Chat on the served defaults answers "Paris" to the one-word capital
  question with its reasoning in `reasoning_content`, and drafted turns stay coherent (run
  `v4g-20261128T045153Z`, and doc 08 section 3's served-gate rows).

## The cause, separated on the synthetic

Rule 2 asked for the types' share alone, measured on the synthetic where the host reference runs
both type maps. `dump-host-logits --types wide` keeps every value the host would narrow to BF16
in f32 (the crate's type map), and `--activations none` reads FP8 inputs unquantised (`2d2f9234`).
Run `v4g-20261128T045153Z`: `glm-tiny` on the release's scheme (`quant_method: fp8`,
`activation_scheme: dynamic`, `weight_block_size [128, 128]`), the decisive fixture's recipe,
seeds 7, 11 and 23, three prompts each (the pinned 20 tokens and two 64-token draws): 444
positions.

| what changes | top-1 | mean abs NLL | rel L2 |
| :-- | --: | --: | --: |
| the types, quantiser on (version 3 to version 4) | 98.87% | 4.979e-02 | 3.289e-02 |
| the types alone, no quantiser | 98.42% | 2.227e-02 | 2.193e-02 |
| the quantiser alone, on version 3's types | 98.20% | 4.747e-02 | 3.265e-02 |
| the quantiser alone, on the producer's types | 98.65% | 5.493e-02 | 3.501e-02 |

The BF16 roundings alone move 0.022 nat. Through the quantiser, version 3 to version 4 is the
size of the quantiser's own effect: the roundings re-draw the activation codes, and they do not
add on top of them. The synthetic shows that the ceiling cannot be met by the producer's types.
It was not measured before the move, because the wide mode did not exist yet, and the measurement
went to the owner before this registration.

## The producer, the check that decides faithfulness

A.3's checkpoint (`a3d-fp8-ckpt`: the release's dynamic scheme, the decisive fixture, 20
positions), scored against the producer's eager logits (`transformers` on the GPU, doc 08
section 3). The version-4 rows reproduce A.3's published numbers exactly:

| host reference | top-1 | mean abs NLL | largest rel L2 | median rel L2 |
| :-- | --: | --: | --: | --: |
| version 4's types, absorbed (the served form) | 20 of 20 | 3.206e-02 | 2.442e-02 | 1.695e-02 |
| version 4's types, expanded (the producer's order) | 20 of 20 | 2.311e-02 | 2.389e-02 | 1.462e-02 |
| version 3's types (absorbed and expanded agree) | 20 of 20 | 3.318e-02 | 2.433e-02 | 1.915e-02 |

The producer against itself on the same checkpoint and GPU (A.3): eager against its token loop
2.210e-02, eager against sdpa 3.020e-02, token loop against sdpa 2.396e-02. Version 4 is closer
to the producer than version 3 is. The margin is small on NLL and clearer on the median distance,
and everything sits inside the producer's own kernel-to-kernel spread.

## The monitor pair

The monitor dumps of version 3 (the crate) and version 4, on the same probe (`decode-position-31`,
42 layers), exceed the committed pair's 0.5 bars in five places: layer 21 at 5.018e-01, and
experts at layers 23, 29, 34 and 36 up to 6.515e-01. Nine of the 42 layers route one row to a
different expert. This is the same re-drawn codes. The committed `[[monitors]]` pair (version 1
against version 2) is unchanged. A version-3-to-version-4 pair would only pass at raised bars,
so none is committed. This approved bump needs no monitors row (docs/NUMERICS.md section 5).

## The neutral field this change adds: `diagnostics.group_trace`

`SPARKFLASH_GROUP_TRACE` (`9465d756`) is read in one place,
`crates/sparkflash-runtime/src/group.rs` `TextWire::trace` (the `GroupWire::trace` default is
`false`). Every caller (`group.rs` 382-519 on rank 0 and 641-704 on the workers) guards an
`eprintln!` of the frame it is about to send or has just replayed. The frame, its send and its
replay run identically on both sides of the branch. So the setting prints and computes nothing.
Gate: code argument at those lines. No value it holds reaches a kernel, a frame or a sampler.

## Coverage

The coverage member is [v4-coverage.md](v4-coverage.md): 12,096 of 12,096 routed slots on the
base at four ranks.
