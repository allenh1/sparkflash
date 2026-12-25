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
# Laguna-S-2.1, world 4, numerics version 1: the base engine

**Registry state: version 1** (`numerics/references/laguna-s21-tp4-sm121a.json`, `4b5c250f…`,
captured 2026-12-06 on build `d01d2850`, binary `1c511774`). No other engine here ever served the
release, so its first version is the base's (doc 12 L5), and it is held to the producer itself.
Its anchor is the producer's own arithmetic (`numerics/references/laguna-s21-anchor.json`,
`32e08b6e…`).

## What the arithmetic is

The release is BF16 throughout. The base runs it as doc 12 states it: per-type rotary (partial on
the full layers), the sliding window on the sliding layers, the per-head softplus output gate,
BF16 router logits before the f32 sigmoid (`language.moe.router_logits = "bfloat16"`), the routed
sum scaled by 2.5 before the ungated shared row is added, and the held BF16 experts on the grouped
MMA tile for every row count (L4). The capture runs with drafting and warm-up off, at temperature 0.

## The anchor

The release is 219 GB of BF16 and a node holds about 120 GB, so `from_pretrained` cannot load it.
`scripts/producer-capture.py --anchor-from CAPTURE --stream-layers` builds the release's own
`LagunaForCausalLM` (transformers 5.24.0.dev0) on the meta device and materializes one decoder
layer at a time from the checkpoint (`scripts/layer_stream.py`), each sequence alone through each
layer with the model's own masks and rotary tables. It scores the tokens of the base's first free
capture, top-20 logprobs at every position, and refuses any checkpoint tensor no module read.

## The verdict

| check | bar | measured | verdict |
| :-- | :-- | :-- | :-- |
| reproducible | two free captures bit-identical | `4b5c250f…` twice | pass |
| known answers and own NLL (the floor) | NUMERICS.md section 5 | 3 of 3; 0.1212 nat a token (the anchor's 0.1325) | pass |
| teacher-forced against the producer | top-1 >= 98%, mean abs NLL <= 0.02 nat | 98.94% (941 positions), 1.686e-02, p99 2.068e-01, max 7.793e-01, mean KL 2.918e-03 | **pass** |

The forced capture is `numerics/captures/laguna/v1-anchor-forced.json`. The mean signed delta is
+7.95e-04 nat a token: the base is not systematically less confident than the producer.

## The served model

Window w10 (build `d01d2850`), world 4, port 8011, plain decode, 256 tokens a stream:

* 30.0 and 31.2 tok/s alone; 66.8 and 66.9 four at once (16.7 a stream); 73.1 and 76.0 eight at once.
* Known answers 3 of 3 (thinking off).
