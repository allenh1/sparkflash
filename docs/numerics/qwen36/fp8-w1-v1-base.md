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
# Qwen3.6-35B-A3B FP8, world 1, numerics version 1: the base engine

**Registry state: version 1** (`numerics/references/qwen36-fp8-tp1-sm121a.json`, `df2933ed…`,
captured 2026-12-05 on build `f30c9832`, binary `b1e3b3fc`). The release never had a registered
version on its crate, so its first version is the base's (doc 11 C2b). Its anchor is the crate's
own world-4 capture (`numerics/references/qwen36-fp8-anchor.json`, `036341f7…`), taken before the
release moved.

## What the arithmetic is

The official FP8 release stores E4M3 codes with one BF16 inverse scale a 128 by 128 tile on every
projection; the base computes them weight-only (`Architecture::weight_only_fp8`), as the crate
did. The routed experts take the grouped FP8 tile for prompt chunks (D95, carried from the crate)
and the token FP8 bodies for decode rows. The hybrid stack's Gated DeltaNet blocks and its
grouped-query blocks are the base's stated bodies; the MTP stage drafts on a plain residual
(doc 11 C2e).

The capture runs with `SPARKFLASH_PREFIX_CACHE=0` (a neutral field), so every capture is a cold
prefill, and with drafting and warm-up off.

## The verdict

| check | bar | measured | verdict |
| :-- | :-- | :-- | :-- |
| reproducible | two free captures bit-identical | `df2933ed…` twice | pass |
| known answers and own NLL (the floor) | NUMERICS.md section 5 | 3 of 3; 0.0619 nat a token (the anchor's 0.0598) | pass |
| teacher-forced against the anchor | top-1 >= 98%, mean abs NLL <= 0.02 nat | 99.805% (1024 positions), 5.246e-03, p99 1.014e-01, max 2.735e-01, mean KL 8.076e-04 | **pass** |

The forced capture is `numerics/captures/qwen36/fp8-w1-v1-anchor-forced.json`.

## The served model

Windows C2e (build `f30c9832`) and C2f (build `25a21598`), one rank, port 8011:

* Plain decode, 256 tokens a stream: 41.0 tok/s alone, 105.1 four at once (27.2 a stream).
* MTP (the defaults, C2f): lanes pass greedy and sampled, interleave passes; 58.6 tok/s alone
  (accept 0.64), 135.8 four at once (35.7 a stream, accept 0.69).
* Turns fail on reuse, not on text. Every second turn is equal to the same prompt prefilled cold,
  but none resumes from the first turn's state (cached 0). The stack holds recurrent state, so
  `BaseWalk::rewind_point` keeps its checkpoint at the prompt's end. The template then renders
  the first reply's turn differently in the history (the reasoning dropped, the generation prompt
  closed), and the second prompt diverges from the first before that checkpoint. Inkling's
  version 3 records the same miss on its deployed build. Keeping the checkpoint where the history
  render stops would need the gate changed with it; it is recorded in doc 11, not fixed here.
