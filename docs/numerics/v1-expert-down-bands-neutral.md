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
# Version 1: the expert down bands and the drafter window

This report is the evidence the declaration check asks for when a serving side adds a field to
`sparkflash_model::numerics::NEUTRAL_FIELDS` (section 5 of [docs/NUMERICS.md](../NUMERICS.md)). It
covers `prefill.expert_down_bands`, which joined the list when the block-scaled expert walk's down
pass learned to run in column bands, and `speculation.draft_window`, which joined it when
Inkling-2-Small took a windowed drafter for 1M contexts (D153: Inkling's 1M default context).

### `prefill.expert_down_bands`

Read by `down_band` (`crates/sparkflash-deepseek-forward/src/tp4_forward/stated_block.rs`), which
sizes the scaled experts' per-slot f32 down rows (`ScaledRows::down_columns`) for a bulk prompt
pass on the block-scaled MMA walk; `SPARKFLASH_EXPERT_DOWN_BANDS` is its override. Every other
walk (decode, verify, the item and planes walks, the check walk) carves whole rows and refuses a
band (`ScaledRows::run`, the planes arm of `run_mma`). Unset is 1.

With `n` bands of width `hidden / n` (whole 128-column panels), `ScaledRows::run_native` runs the
gate/up pass once and then, for each band in column order, the down pass over that band's columns
(`bulk_moe_down_{nvf4,mxf8}` with `column_base` and `band`) and the expert mix over the same
columns (`epilogue_expert_mix[_wire]` with the output stride). Nothing else changes:

- The down pass's grid is the same panels; a block's columns are `column_base + blockIdx.x *
  BULK_BN`, so each output column is computed by the same block body over the same K loop in the
  same order as in the whole-row launch. Only the column it stores to in the band's scratch moves.
- The mix reads each row's eight slots for a column in the same top-k order, with the same
  weights, and rounds once to the same output type; it is launched over the band's columns with
  `out` offset to the band and the row stride left at `hidden`.
- No sum crosses a band: a down column's contraction runs over the intermediate dimension, and the
  mix's over the row's slots.

Gate: `native-experts-bench` (`crates/sparkflash-ops/examples/native-experts-bench.rs`) dumps the
whole-row mix and compares a banded run word for word (`--bands N --compare`). Window ipf10 on the
release's shapes at 4096 rows: NVFP4 and MXFP8 at 4 and 9 bands, 0 of 18,874,368 words different.
Served, four bands against whole rows: the long-prompt greedy check (three prompts of 2,352 to
17,643 tokens) is identical 3 of 3, and windows ipf11/ipf12 at the carried profile's four bands
reproduce the whole-row build's teacher-forced logprobs on the short prompts bit for bit.

### `speculation.draft_window`

Read at the drafter's open: past this many positions the drafter's full-attention layer reads a
ring of its last `draft_window` keys instead of the whole context. It changes only the drafter's
proposals. Verification decides every emitted id with the target's own logits, so drafted ids
equal plain ids whatever the drafter proposes (the speculation invariance gate, docs/NUMERICS.md
section 1: `served-gate.py`'s drafted legs against plain, and the 1M default's check (D153) that drafted equals
plain at the window). A smaller window can lower acceptance past 65,536 positions; that is speed,
not output.
