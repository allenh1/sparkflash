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
# Qwen3.8-Flash-Next FP8, world 4, numerics version 1: the base engine

**Registry state: version 1** (`numerics/references/qwen38-fp8-tp4-sm121a.json`, `4a0e118c…`,
captured 2026-12-05 on build `92791461`, binary `77a8100c`). The release never had a registered
version on the crate, so its first version is the base's (doc 11 C2a, D203). Its anchor is the
crate's capture (`numerics/references/qwen38-fp8-anchor.json`, `1ba8dfc1…`).

## What the arithmetic is

The official FP8 release stores E4M3 codes with one BF16 inverse scale a 128 by 128 tile on the
routed experts (the MTP stage's included) and on the PLE table's shards; every other tensor is
BF16. On the base those experts take Qwen4's tile route (`StatedRoute::SoftmaxTiled`, D162) and
the rest of the walk is the NVFP4 release's (`w4-v2-base.md`): the same bodies, prompt chunks and
row split.

## The anchor

The crate's own world-4 capture of the release, taken in the C1c window before the flip (top-20
logprobs, drafting, warm-up and the prefix cache off). The base's capture is teacher-forced on its
tokens and judged at the drift bar, top-1 at least 98% and mean absolute NLL at most 0.02 nat; a
miss is recorded for the owner, not loosened.

## The verdict

| check | bar | measured | verdict |
| :-- | :-- | :-- | :-- |
| reproducible | two free captures bit-identical | `4a0e118c…` twice; `check` against the card passes | pass |
| known answers and own NLL (the floor) | NUMERICS.md section 5 | 3 of 3; 0.1974 nat a token (the anchor's 0.2224) | pass |
| teacher-forced against the anchor | top-1 >= 98%, mean abs NLL <= 0.02 nat | 98.398% (999 positions), 1.638e-02, p99 1.584e-01, max 2.838e-01, mean KL 1.818e-03 | **pass** |

Both bars hold, which the NVFP4 release's move did not (`w4-v2-base.md`, 97.53%): the FP8 experts
keep the release's own E4M3 codes and tile scales on the base's tile route, so the only movement
is the base's summation order around them.

## The served model

Window C2a (build `92791461`), four ranks, port 8011:

* Images are refused at the request (the base builds no vision tower for the release), as the
  served card states.
* MTP (the profile's defaults): lanes pass greedy (44.4 tok/s alone, 81.3 and 83.0 four at once)
  and sampled (44.0; 79.8 and 81.4); interleave passes (a 60k-character prompt pauses the
  decoders 1.26 s); turns fail, as they do gate-wide (doc 09, m5qs27).
* DFlash 2: lanes pass (62.2 tok/s alone, 94.8 and 99.3 four at once).
* Decode, 256 tokens a stream:

  | mode | c1 tok/s | c4 tok/s | acceptance c1 / c4 |
  | :-- | --: | --: | :-- |
  | plain | 33.13 | 90.20 | |
  | MTP | 38.74 | 92.02 | 0.37 / 0.52 |
  | DFlash 2 | 63.54 | 121.31 | 0.74 / 0.81 |

* Prefill, about 23,960 uncached tokens: capture boot 2,189 tok/s, plain 2,368 and 2,436, MTP
  2,226.

## Capture

Captured at temperature 0 on a freshly booted group, cold prefill (`SPARKFLASH_PREFIX_CACHE=0`, a
neutral field), with drafting and warm-up off, at the shipped profile. The teacher-forced run
(`numerics/captures/qwen38/fp8-w4-v1-anchor-forced.json`) takes top-20 logprobs on the anchor's
tokens.
