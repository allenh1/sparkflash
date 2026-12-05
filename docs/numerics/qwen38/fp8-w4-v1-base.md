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

**Registry state: registered, uncaptured** (2026-12-05). The release never had a registered
version on the crate, so its first version is the base's (doc 11 C2a, D203).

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
