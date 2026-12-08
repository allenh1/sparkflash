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
# DeepSeek-V4.1-Flash, world 4, numerics version 2: logprobs on the official checkpoint

**Registry state: version 2** (`numerics/references/deepseek-v41-tp4-sm121a-v2.json`, `1a9b7103…`,
captured 2026-12-08 on build `99bc35a5` with a dirty tree, binary `3e0d9db7`). Version 1
(`4e513949…`) was greedy text, taken when the device path served no logprobs, so DeepSeek had no
anchor and could not bump (docs/NUMERICS.md §4). Version 2 ends that exemption: the evidence is
logprobs, and the model's anchor is the release's own reference forward
(`numerics/references/deepseek-v41-anchor.json`, `61c3817e…`). The move is decision D257,
DeepSeek's numerics held to the release's own `inference/model.py`.

## What changed since version 1

Version 1's text predates the release's rounding boundaries: the served paths now round where the
released checkpoint's `inference/model.py` rounds, at its five BF16 and FP8 boundaries (D254), and
every build after that fails version 1's fingerprint. The base's device path also serves logprobs
now, so the reference can carry them. The launch is otherwise production's, drafting included,
with the KV pool off so the capture is the cold prefill: temperature 0, 128 tokens a prompt, top-8
logprobs.

## Which checkpoint the row describes

A row is keyed by the served id and the layout's description fingerprint (D232: a registry row is
held to its description), and the description is the layout's, not the weights'. A fine-tune of
the same layout matches this row. Version 2 is captured on the official
`DeepSeek-V4.1-Flash-1017` checkpoint, so `numerics.py check` against a server running a
fine-tune of it reports a fingerprint mismatch. That is the expected answer: the row pins the
release's bits.

## The anchor

`scripts/deepseek-anchor.py` builds the release's own model from the checkpoint's
`inference/model.py` and `inference/engram.py`, run unchanged on the CPU
(`scripts/deepseek_reference.py`). Only `kernel.py`'s six tilelang kernels are replaced by plain
torch with the same arithmetic contract: block scales, FP8 and FP4 rounding to nearest even, the
attention sink and the split Sinkhorn. Routed experts and Engram rows are read from the snapshot
when a token selects them. The anchor scores the tokens of the base's first free capture, one
forward a prompt, and keeps the top-8 logprobs at every position. A prompt takes about 500 s on
the lead's CPU (one pass, about 70 minutes).

The noised yardstick (the reference with a faithful implementation's local error added, at several
seeds) was not run: each seed is another 70-minute pass. GLM-5.3's anchor comparison is the
nearest yardstick: 97.22% top-1 and 4.15e-02 nat mean abs NLL for its version 6.

## The verdict

| check | bar | measured | verdict |
| :-- | :-- | :-- | :-- |
| reproducible | two free captures bit-identical | `1a9b7103…` on two separate boots | pass |
| known answers and own NLL (the floor) | NUMERICS.md section 5 | 3 of 3; 0.1548 nat a token (the anchor's 0.1623) | pass |
| teacher-forced against the release's reference | top-1 >= 90%, mean abs NLL <= 1.0, max <= 20 | 97.70% (958 positions), 3.691e-02, p99 3.430e-01, max 1.005, mean KL 1.107e-02 | **pass** |
| served gate `first` | mean within 0.20 nat | 0.1201 over 16 probes (max 0.5095) | pass |

Per prompt, teacher-forced on the anchor's tokens:

| prompt | tokens | top-1 | mean abs NLL | max abs NLL | own NLL | anchor NLL |
| :-- | --: | --: | --: | --: | --: | --: |
| arithmetic | 128 | 100.00% | 2.236e-02 | 0.237 | 0.1322 | 0.1318 |
| code | 128 | 97.66% | 4.268e-02 | 0.280 | 0.2325 | 0.2301 |
| tool-json | 128 | 96.88% | 3.325e-02 | 0.723 | 0.1322 | 0.1404 |
| translation | 128 | 97.66% | 2.561e-02 | 0.419 | 0.0716 | 0.0864 |
| logic | 128 | 96.88% | 4.541e-02 | 0.261 | 0.2346 | 0.2423 |
| retrieval | 78 | 98.72% | 1.395e-02 | 0.235 | 0.0836 | 0.0811 |
| summary | 128 | 96.88% | 5.170e-02 | 0.818 | 0.1354 | 0.1493 |
| raw-continuation | 112 | 97.32% | 5.339e-02 | 1.005 | 0.1935 | 0.2117 |

The forced capture is `numerics/captures/deepseek/v2-anchor-forced.json`. The mean signed delta is
-7.50e-03 nat a token: the device is not systematically less confident than the reference. The
anchor's own argmax equals the device's greedy token at the same 97.70% of positions (22 of 958
differ).

Known answers on the same boot: "The capital of France is" gives " Paris.", "The chemical symbol
for gold is" gives " Au. …", and the 2 + 2 question gives "4".

## What the reference is and is not

- The capture is the suite's first pass on a freshly booted server. DeepSeek's greedy text still
  depends on the server's history (docs/NUMERICS.md §7), so `numerics.py check` needs a freshly
  booted server too.
- The build's card carries the `-dirty` marker of the tree it was built from; `server.commit`
  keeps it, so the build it names is not an exact tree. The binary's sha256 is recorded.
- Coverage and monitors have no DeepSeek rows. The bump is approved under the owner's 2026-12-08
  request to finish milestone 7, which waives both for this bump only (docs/NUMERICS.md §5); the
  anchor and the forced capture are required and committed.
