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
# Inkling-2-Small, numerics version 3: the base engine and its prompt chunks

**Registry state: version 3** (`numerics/references/inkling2-tp4-sm121a-v3.json`, `906a2445…`,
captured 2026-12-01 on build `2e09432a`, binary `39b2fff9`). Version 2 is retired with "the
Inkling crate is deleted; version 3 serves Inkling on the base with BF16 prompt activations,
block-scaled expert MMA and 4096-row prompt chunks". Its reference stays committed as the card this
report measures against.

Version 2 was the crate's arithmetic (`b62e2fcb`). Since then Inkling moved to the base engine and
its crate was deleted (milestone 5, D147), and its prefill was rebuilt for speed. Every change
below is either a declared bit change or held bit for bit by its own check:

* **The bits move.**
  * The base move: the release's activation rules on the experts (D127: activations follow the release's recipe) and its producer's types,
    BF16 streams and module outputs (D128), on the base's bodies; the decoder skip runs only on a
    stack with an encoder half (a bug fix).
  * **D155 (the owner's).** A prompt chunk's attention and dense projections take one BF16 copy of
    their inputs, the release's compute dtype, instead of a BF16 head and remainder
    (`prefill.activation = "bf16"`; `SPARKFLASH_PREFILL_ACTIVATION=split` keeps two planes).
  * **Block-scaled prompt experts.** Under the default expert walk a prompt chunk's experts multiply the activation
    rule's own codes and block scales on the block-scaled tensor cores (NVFP4 `ue4m3`, MXFP8
    `ue8m0`), the per-row outer scale on the f32 sum: the planes walk's values in another f32 sum
    order (`SPARKFLASH_EXPERT_WALK=planes` keeps the old body).
  * **D157 (the owner's).** Prompt chunks take DeepSeek's 4096 rows instead of the 2048 that came with the 1M default (D153). A
    prompt longer than one chunk attends across chunk boundaries in another order.
* **The bits do not move** (each held against the build before it by the long-prompt greedy
  check and the teacher-forced logprobs): the chained block-residual entries, BF16 values held
  in their producers, reduced rows convolved straight into the stream, the expert mix rounding
  onto the BF16 wire, BF16 block summaries (the summaries are held BF16 values on this stream),
  the expert down pass in column bands ([v1-expert-down-bands-neutral.md](../v1-expert-down-bands-neutral.md))
  and a bulk chunk carving no release rows.

The suite's prompts are all shorter than one chunk (the longest is 575 tokens), so the card
measures D155, the block-scaled experts and the base move; D157 is measured on long prompts below.

## The verdict

| check (doc 09 section 5) | bar | measured | verdict |
| :-- | :-- | :-- | :-- |
| reproducible | two free captures bit-identical | `906a2445…` on two free captures, the card and its check (prefix reuse off); a fresh boot's first pass with reuse on matches | pass |
| known answers and own NLL (the floor) | NUMERICS.md section 5 | Paris and the opener pass; `2+2=` decodes `5`, as on version 2; own NLL 0.1655 nat a token (version 2: 0.1806) | pass, as version 2 |
| teacher-forced against version 2 | inside Inkling's recorded KL, 1.2-1.55e-2 nats | 970 positions: top-1 97.938%, mean abs NLL 2.604e-02, mean KL lower bound 4.441e-03 (max 0.235) | pass on the mean |
| teacher-forced against the anchor | no further than version 2 | 128 positions: top-1 98.438%, mean KL 3.572e-03; version 2 scores 0 (the anchor is version 2's build) | not informative |
| producer comparison | no further than the crate | no producer (BF16 host) capture exists for Inkling | **not available** |
| served turns | coherent | plain, drafted and continued turns coherent; `served-gate.py turns` reports its reuse expectations missed (MISS, a cold replay after 56 evicting prompts); the deployed m5ik4 build (`183366f2`) misses the same checks in the same window (ipf13) | see below |

The recorded KL figures are per-decision maxima over twelve teacher-forced cuts (Inkling's tensor-core prompt walk by default, D117; its intermediate expert split, D122);
the suite's mean sits well inside them and its maximum (0.235 at one position) above. Every
top-1 flip examined is a near-tie.

### 4096-row chunks (D157) on long prompts

Teacher-forced on the served build (`tf-check.py`, greedy 160 tokens, top-5 logprobs), 4096-row
chunks against 2048-row chunks on the same build otherwise (window ipf11 against ipf8):

| prompt | tokens | result |
| :-- | --: | :-- |
| short-sky, short-math, short-code | 27-30 | identical tokens and logprobs |
| notes-26000 | 10,624 | parts at 77: the old token is rank 3, gap 0.37; drift mean 0.026, max 0.19 |
| notes-100000 | 31,172 | parts at 21: rank 2, gap 0.16; drift mean 0.013, max 0.16 |
| needle-90k | 91,474 | parts at 12: rank 2, gap 0.12; drift mean 0.040, max 0.12; needle found in both |

## The resume drift

The first card did not reproduce (window ipf11): one value differed, the first logprob of the
575-token `retrieval` prompt, by 0.038, with every later position identical. A prompt that a lane
already holds is resumed one id short and its last id runs as a token step, whose head reads the
row GEMV's sum rather than the bulk chunk's last row; only prompts of at least
`diagnostics.prefix_reuse_min_rows` (256) rows reuse. This is the resume invariance break
NUMERICS.md records for DeepSeek, and the card follows that precedent: it is the cold bits,
captured with `SPARKFLASH_PREFIX_CACHE=0`, and a check must be the first pass on a freshly booted
server or run with reuse off. Window ipf12: cold captures 4 of 4 identical, a fresh boot's first
pass with reuse on equal to the card, its warm second pass `6d46c0ee…` (that one value).

## Speed (the reason for D155 and D157)

Four ranks, the served configuration (four lanes, drafting on, 10240 MiB lanes), one prompt at a
time, cold:

| prompt | version 2's crate-era base (m5ik4) | version 3 |
| :-- | --: | --: |
| 10,294 tokens | 1,120 tok/s | 2,048 tok/s |
| 32,080 tokens | 984 tok/s | 2,030 tok/s |
| 89,641 tokens | 884 tok/s | 1,804 tok/s |

The lead rank keeps 11,788 MiB after setup with 8,580 MiB left for lanes to map (2,048-row chunks:
11,251), so about 3.2 GiB with the pool full; the budget backs one sequence of up to 991,232
positions (2,048-row chunks: 1,001,472).

## Open

* The producer comparison needs a BF16 producer capture for Inkling, which does not exist.
* Coverage and monitors rows are still missing for Inkling, as at version 2.
* `block-residual-gate`'s entry accuracy check measured 1.032e-5 against its 1e-5 bar on the BF16
  summaries' seed (window ipf9); the bit-for-bit stream, summary and chained-entry checks pass.
  Not loosened.

```bash
python3 scripts/numerics.py check --url http://127.0.0.1:8000 \
    --reference numerics/references/inkling2-tp4-sm121a-v3.json
```
(on a freshly booted server, or one started with `SPARKFLASH_PREFIX_CACHE=0`)
