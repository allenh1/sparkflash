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

# GLM-5.3-Flash, numerics version 6: plain BF16 matrices decode on the tensor cores

**Registry state: version 6** (`numerics/references/glm53-tp4-sm121a-v6.json`, `bd7e781c…`,
captured 2026-12-06 on build `aff20cfb`, binary `7bf3f820`). Version 5 is retired with "GLM's plain
BF16 matrices decode on the tensor cores". Its reference stays committed as the card this report
measures against.

## How the bits moved unregistered

Milestone 6's recapture window (doc 11 S4) found GLM serving bits that were not version 5's. The
production build (`bin10`, from the Qwen4 branch at `962c28ac`) and m6's head agreed on
`bd7e781c…`, not version 5's `b01c4c97…`. Nothing in the registry changed, because the Qwen4
branch did not gate GLM's bits. Its gate was Qwen4's, and the commits below changed GLM's decode
path as a side effect of a shared kernel. Production served these bits from 2026-12-05 until
this registration.

Window s4y bisected `c12e6785` (version 5's build) to `962c28ac`. Each step took one free capture
of GLM at world 4 and compared its fingerprint:

| step | fingerprint | verdict |
| :-- | :-- | :-- |
| `1578cc4c`, `14ae49ee`, `8acb81e1` | `b01c4c97…` (version 5) | good |
| `27ca11ea`, `199ac838` | `04742875…` | bad |
| `9da807ef`, `214a56bc` | `bd7e781c…` (production, m6) | bad |

So there were two changes, not one:

1. **`27ca11ea`** ("Tiled BF16 row GEMV on the tensor cores; Inkling decodes on MMA") moved
   `b01c4c97` to `04742875`. `TiledProjection` takes `token_gemv_tiled_bf16_mma_n{1,2,4}` for
   every plain BF16 matrix (`decode.tensor_cores = false` opts out). Each 32-column step runs on
   `mma.sync` m16n8k16, with the f32 activation split into a BF16 head and remainder. That is a
   different summation order over the same values, and the activation's split keeps its f32
   precision. No type GLM was not trained with is added (D124: a model keeps its own architecture and its producer's types). It is the owner's rule that decode
   and verify run on the tensor cores on every model, which needs no ruling but still a drift
   check.
2. **`214a56bc`** ("Recurrent lanes: resume a continued turn at the live state, one forward for
   short prompts") moved `04742875` to `bd7e781c`. Window s4z bisected `199ac838..214a56bc` with
   `04742875` as good: `7e3a47a4` (the MMA GEMV staging its weights through shared memory) kept
   `04742875`, as its commit says it does, so `e20aee98` did too. GLM carries recurrent state
   (its Kimi Delta Attention block), so the change reaches it. A prompt that one forward covers is
   no longer cut at the resume boundary one step before its end, and a continued turn resumes at
   the lane's live state instead of re-running the reply from the saved point. The same rows now
   run in one chunk where they ran in two. The bodies and the types are unchanged, but a row's
   bits depend on the chunk it runs in (the bulk tiles against the row GEMV), as version 5's report
   measured. This is a lever, not an arithmetic change: it reorders which body a prompt's last
   rows take.

## The verdict

| check | bar | measured | verdict |
| :-- | :-- | :-- | :-- |
| reproducible | two free captures bit-identical | `bd7e781c…` from m6's head (s4x and s4y) and from two bisect builds (`9da807ef`, `214a56bc`); the card checks against itself | pass |
| known answers and own NLL (the floor) | NUMERICS.md section 5 | 3 of 3 (Paris, Au, 4); 0.1282 nat a token (version 5: 0.1231) | pass |
| teacher-forced against the anchor | no further than version 5 | 97.216% top-1, 4.151e-02 mean abs NLL (version 5: 97.010%, 4.524e-02) | pass |
| teacher-forced against version 5 | rule 2's drift bar: top-1 >= 98%, mean abs NLL <= 0.02 nat | 98.697%, 2.231e-02 | top-1 met; NLL **missed** by 0.0023 nat |

Against the anchor (`6de4f3ab…`, the f32 latent cache) version 6 is closer than version 5 on
top-1 (97.22% against 97.01%), on mean abs NLL (4.151e-02 against 4.524e-02) and on the mean KL
lower bound (1.525e-02 against 1.733e-02), over 970 positions. Its tail is wider: p99 0.626
against 0.576, and the largest single position 6.05 against 4.03. That is one position in 970
whose pick changes inside a near-tie. The mean signed delta is +2.35e-02, against version 5's
+2.94e-02.

Against version 5 this is the smallest step GLM's registry has taken since it left the crate:
98.70% top-1 and 2.231e-02 nat. Version 5 moved 97.50% / 3.140e-02 from version 4, and version 4
moved 97.89% / 2.851e-02 from version 3. Top-1 meets rule 2's bar. The NLL half misses it by about
a tenth, for the reason versions 4 and 5 measured: any change to a value's summation order
re-draws the dynamic E4M3 activation codes downstream, and that noise is about 0.02-0.05 nat on
GLM.

**Decision (2026-12-06, recorded for the owner, D234: GLM version 6: BF16 decode on the tensor cores).** Version 6 is registered with the NLL
half of the drift bar recorded as missed, on the precedent of versions 4 and 5 (D126, D132). The two changes are
the tensor-core decode the owner's standing rule asks for on every model, and a prompt lever
that saves a forward. Both reorder version 5's types. Together they move GLM closer to its anchor
on every mean, and the known answers and floor hold. Keeping version 5's bits would mean opting
GLM out of the MMA GEMV (`decode.tensor_cores = false`), against that rule, and cutting short
prompts in two again.

## The measurements

* **Reproducible.** m6's head (`aff20cfb`, binary `7bf3f820`) captured `bd7e781c…` in window s4y,
  as it and production's `bin10` did in s4x. The bisect builds `9da807ef` and `214a56bc` captured
  the same bits, and `numerics.py check` of the card against a fresh serve passes.
* **Against version 5, teacher-forced** (`numerics/captures/glm53/v6-v5-forced.json`): top-1
  98.697%, mean abs NLL 2.231e-02, mean delta +3.90e-03, p99 0.304, max 0.663, mean KL lower bound
  5.13e-03, over 998 positions.
* **Against the anchor, teacher-forced** (`numerics/captures/glm53/v6-anchor-forced.json`): top-1
  97.216%, mean abs 4.151e-02, mean delta +2.35e-02, p99 0.626, max 6.05, mean KL lower bound
  1.525e-02.
* **Known answers** 3 of 3, own NLL 0.1282 nat a token on its free tokens.

## The monitor pair

The committed `[[monitors]]` pair (version 1 against version 2) is unchanged. This bump reorders
the same types, and no new monitor dump was taken, so none is committed. An approved bump needs
no monitors row (docs/NUMERICS.md section 5).

## What this asks of the gate

The Qwen4 branch changed GLM's bits with no version bump because its battery captured only the
model it was for. Doc 11 S7's end battery recaptures every registered configuration at the
milestone's head, which catches a shared kernel's side effect before a deploy. A shared kernel
change should name the configurations whose bits it moves in its commit, as `27ca11ea` named
Inkling's.
