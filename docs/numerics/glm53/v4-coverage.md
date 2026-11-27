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

# GLM-5.3-Flash, version 4: the coverage dump

**This is version 4's coverage member, not the version itself.** Version 3 is the registered
state (`v3-gemv.md`, on the reference version 1 declared). Version 4 is the move onto the base
engine: its report owes the one declared bit change (the moved sums and the producer's types), a
monitor pair and this coverage dump. The bit change is described in
[08-glm-on-the-base.md](../../engine/08-glm-on-the-base.md); the monitor pair is open, because the
base's routed body fuses a layer's experts into one pass and has no per-slot row for the monitor
format to compare. What is here is the coverage evidence, captured on the base at four ranks.

## What was measured

One build, `526d07cb`, serving the released checkpoint on the base at four ranks:

```
sparkflash serve: plan glm5_next on sm121 TP0/4: 45 layers, 202 part instances, dense Fp8E4M3, experts Fp8E4M3
```

The service ran with `SPARKFLASH_PREFILL_EXACT=1`, `SPARKFLASH_NUMERICS_MODEL=zai-org/GLM-5.3-Flash`
and `SPARKFLASH_NUMERICS_COVERAGE=<run>/coverage-rank<r>.json`, one file a rank, and was driven by
`scripts/numerics.py coverage-sweep` (`--generate 2000 --seed 20261119 --order shuffled --batch 32
--max-candidates 96`). The sweep died after four prompts on a host out-of-memory (`cuMemAlloc
2147516416 failed: 2`, and the kernel OOM killer took the web control plane with it; production
restored itself and answered the same id and build). The four prompts still produced a suite:
1,896 prompt tokens, recorded as 55 content-addressed inputs.

## The result

**The suite reached every routed slot (2026-11-27, `04aa8dc4`, run `c4-20261127T152914Z`).** A later
window let the sweep run to exhaustion against the same bar:

```
PASS coverage: achieved 100.00% of routed (layer, expert) slots over 560 input(s)
              at or above the declared 93.00% bar; 0 of 12096 slot(s) unreached.
```

`coverage-gaps` agrees ("0 missing (100.00% covered)") and the sweep reported "the dump now reaches
every routed expert of every layer" after 38 prompts and 24 selections.

## The first result

```
python3 scripts/numerics.py coverage --dump coverage-rank0.json \
    --layout numerics/layouts/glm53.json --min-inputs 8
PASS coverage: achieved 99.05% of routed (layer, expert) slots over 55 input(s), at or above
the declared 93.00% bar; 115 of 12096 slot(s) unreached.
```

`scripts/numerics.py coverage-gaps` agrees: "45 layer(s), 12096 routed slot(s): 115 missing
(99.05% covered); layout numerics/layouts/glm53.json". Every routed layer (3-44) has a non-empty
hit list; layers 0-2 are dense and route no experts. The largest gaps are layer 21 (19 slots), 22
(14), 20 (11), 23 (10) and 27 (7); 26 of the 42 routed layers have at least one. Ranks 1-3 wrote
byte-identical dumps (`md5 8630e6b0ad817b61118ffe753b600fed`), which is the expected result: the
router's chosen ids are the same view of the layer on every rank.

## What it is evidence for

Coverage says the dump exercised the experts the layout declares, so a bit-level comparison of this
build against another would be comparing the same arithmetic. It is not a quality measurement: it
does not say the experts were *right*, only that 99.05% of the routed slots were reached by the
suite that was sent. The per-position and top-1 rows that would say more are in section 3 of
[08-glm-on-the-base.md](../../engine/08-glm-on-the-base.md), measured against the producer's own
capture.

## Where the artifacts are

`/home/allenh1/cluster-tests/c4-20261127T081817Z/` on the four-rank head node: `coverage-rank0..3.json`
and their `.seen.json` files, `coverage-check.log`, `gaps.log`/`gaps.json`, `sweep.log`, the four
`serve-rank*.log`s, `window.log`, `build.log`, `cubins.log` and `report.md`. The dump is not
committed: it is a measurement of one build, and the registry keeps its numbers rather than its
bytes.
