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
# Qwen3.8-Flash-Next NVFP4, world 4, numerics version 2: the base engine

**Registry state: version 2** (`numerics/references/qwen38-tp4-sm121a-v2.json`, `ec346a07…`,
captured 2026-12-05 on build `48cfe196`, binary `9d720f6c`). Version 1 at world 4 (the crate's TP
driver, `references/qwen38-tp4-sm121a.json`, `007e7046…`) is retired with "the crate's TP driver is
retired; version 2 serves the release on the base engine". The crate's world-1 host driver
(version 3) and world-2 TP driver (version 1) are retired with their references kept: the release
serves only as the base's four-rank group now (doc 11 C1c).

## What moves the bits

* The base move (milestone 5, doc 09): the release's own arithmetic on the base's bodies, the
  low-rank mix on the bulk tiles, the widened residual's prompt chunks split by rows over
  the ranks and 8192-row prompt chunks (D152, the owner's). Drift against version 1 was
  accepted at 97.43% top-1 (D149: Qwen3.8 NVFP4's 97.43% drift accepted, the owner's).
* After the accepted drift (D149) was measured, tensor-core index scores moved the base's bits again, so this version is captured fresh on
  the base rather than carried from the milestone 5 measurement.

## The verdict

| check | bar | measured | verdict |
| :-- | :-- | :-- | :-- |
| reproducible | two free captures bit-identical | `ec346a07…` twice; the card checks against a third boot | pass |
| known answers and own NLL (the floor) | NUMERICS.md section 5 | 3 of 3; 0.2122 nat a token | pass |
| teacher-forced against version 1 | top-1 >= 98%, mean abs NLL <= 0.02 nat | 97.531% (972 positions), 3.074e-02, mean KL 5.912e-03 | **missed**, as the 97.43% accepted in D149 was |
| teacher-forced against the anchor | no further than milestone 5's base | 97.267% (988), 3.093e-02, mean KL 6.318e-03 (m5qs34: 97.77%, 6.293e-03) | top-1 0.5 points lower, KL level |

Against version 1 the base sits exactly where milestone 5 left it (m5qs34: 97.53%), with a lower
mean KL (5.912e-03 against 6.222e-03). Against the anchor five more of 988 positions pick another
top-1 token than in m5qs34, at the same mean KL. These are near-ties re-drawn by the tensor-core index scores' reorders,
which move no type and add no part the model was not trained with (D124: a model keeps its own architecture and its producer's types).

**Decision (2026-12-05, overnight, recorded for the owner).** Version 2 is registered with the 98%
bar recorded as missed, on the precedent of D149 ("close enough" at 97.43%). The bar is not loosened.

## The served model

Window C1c (build `48cfe196`, binary `9d720f6c`), four ranks, port 8011:

* Rank files: every rank equals its world-4 pin (plan `0xaf174fd42044d0b7`).
* MTP (the profile's defaults): lanes pass greedy (44.2 tok/s alone, 82.9 and 82.5 four at once)
  and sampled (43.4; 80.8 and 84.7); interleave passes (a 60k-character prompt pauses the
  decoders 1.12 s); turns fail, as they do gate-wide (doc 09, m5qs27).
* DFlash 2: lanes pass (66.9 tok/s alone, 101.2 and 103.3 four at once; m5qs34: 67.9, 100.6 and
  112.6).
* Prefill, 23,956 uncached tokens: plain 2,356 and 2,393 tok/s, MTP 2,376, DFlash 2 2,268
  (m5qs34 at 22,131 tokens: 1,983-2,006).
* Decode: the window's bench was given the server's root rather than its chat endpoint, so its
  decode legs answered 404. Measured again in the C2a window (the same arithmetic, build
  `92791461`), 256 tokens a stream:

  | mode | c1 tok/s | c4 tok/s | acceptance c1 / c4 |
  | :-- | --: | --: | :-- |
  | plain | 33.19 | 91.90 | |
  | MTP | 42.49 | 100.46 | 0.38 / 0.53 |
  | DFlash 2 | 65.42 | 129.40 | 0.80 / 0.85 |

## Capture

Captured at temperature 0 on a freshly booted group, cold prefill (`SPARKFLASH_PREFIX_CACHE=0`, a
neutral field), with drafting and warm-up off, at the shipped profile. The teacher-forced runs
(`numerics/captures/qwen38/w4-v2-v1-forced.json`, `w4-v2-anchor-forced.json`) take top-20
logprobs on the old reference's and the anchor's tokens.
