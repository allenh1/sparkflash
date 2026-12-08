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

# GLM-5.3-Flash, numerics version 5: prompt chunks on the bulk bodies

**Registry state: retired by version 6** ([v6-tc-gemv.md](v6-tc-gemv.md), 2026-12-06: "GLM's plain
BF16 matrices decode on the tensor cores"). Registered as version 5
(`numerics/references/glm53-tp4-sm121a-v5.json`, `b01c4c97…`, captured 2026-11-29 on build
`c12e6785`, binary `364813c4`). Version 4 is retired with "the base's prompt
chunks run on the bulk bodies and split by rows". Its reference stays committed as the card this
report measures against.

Version 5 is rule 4 of [08-glm-on-the-base.md](../../engine/08-glm-on-the-base.md): GLM on the
base must be no slower than it was on the crate. Version 4 was captured (`2ef0a277`) before the
base's GLM prefill took the crate's bulk forms, so a prompt chunk then ran most of its projections
on the row GEMV and its attention by row count. Since then:

* **The bits move (the reorders).** A prompt chunk's mixer projections take the bulk tiles, as
  both crates' `gemv` did past the row tile (`e26333d2`), as does the manifold mix's projection
  (`7be5ad1d`). Its pool scores take the run body (`ed91dba4`). A prompt chunk takes the chunk
  attention body and a decode row never does (`d8413c99`, which also makes a row's bits independent
  of how many lanes share its step). A chunk's rows split over the ranks (`bca75277`, `ad53e883`).
  Each is a different summation order over the same values in the same types. No type changes,
  and nothing GLM was not trained with is added (D124: a model keeps its own architecture and its producer's types).
* **The bits do not move (bit-equal speed fixes).** The exact projection at any split count
  (`20a74c35`), the held parts rounding on the tile's store (`2f398be9`), KDA's held values rounding
  on their stores (`5a514cde`), the pooled indexer projecting a chunk's queries once (`2c2801f3`),
  and the MTP seed caching a pass's rows at once (`778e7070`). Each one's test holds it to the
  bits of the pass it replaces.

What does not move: the types of version 4 (BF16 streams and module outputs, f32 only where the
producer casts), the absorbed MLA (D125: absorbing a low-rank projection is an allowed reorder), the producer's `amax * (1/448)` FP8 scale, the E4M3
latent cache, the row GEMV decode, the KDA body, the drafters and the converted file.

## The verdict

| check | bar | measured | verdict |
| :-- | :-- | :-- | :-- |
| reproducible | two free captures bit-identical | PASS `b01c4c97…` (nv5, and nv6 on a clean build); the card reproduces (nv6) | pass |
| known answers and own NLL (the floor) | NUMERICS.md section 5 | 3 of 3 known answers; 0.1231 nat a token (version 4: 0.1276) | pass |
| teacher-forced against the anchor | no further than version 4 | 97.010% top-1, 4.524e-02 mean abs NLL (version 4: 96.598%, 5.244e-02) | pass |
| teacher-forced against version 4 | rule 2's drift bar: top-1 >= 98%, mean abs NLL <= 0.02 nat | 97.495%, 3.140e-02 | **missed** |

The anchor (`6de4f3ab…`, the f32 latent cache) is the most precise card GLM has. Version 5 is
closer to it than version 4 on every summary: top-1 97.01% against 96.60%, mean abs NLL 4.524e-02
against 5.244e-02, p99 0.576 against 0.865, max 4.03 against 5.56, mean KL lower bound 1.733e-02
against 2.037e-02 (970 positions, both recomputed in the same window). Its own NLL on its free
tokens is lower too.

The drift bar against version 4 is missed, as version 4 missed it against version 3 (D126: GLM version 4 registered with its drift miss). The
cause is the one version 4's report measured on the synthetic: any change to a value's summation
order re-draws the dynamic E4M3 activation codes. That noise is about 0.05 nat on GLM, above the
0.02 nat bar. The bar is recorded as missed and not raised.

**Decision (2026-11-29, overnight, recorded for the owner).** Version 5 is registered with the
drift bar recorded as missed, on the precedent of version 4 (D126). It is a pure reorder of version 4's types,
which the producer comparison of version 4's report already holds (3.206e-02 against version 3's
3.318e-02). It moves GLM closer to its anchor, and rule 4 requires its speed. The crate's prefill
took these bulk forms too, and they are what bring the base level with it (window gd7c, 9k
prefill: 971-1,362 tok/s on the crate against 1,335-1,570 on the base). Keeping version 4's bits
would mean returning a prompt chunk to the row GEMV (31 of 77 kernel seconds at 6.6k before
`e26333d2`).

## The served model

Window nv5 (`m5nv5-20261129T103000Z`, build `8b2ba89b`, binary `b233dfe3`): the released checkpoint
at four ranks, served defaults (split prefill), drafting and warm-up off, the reference suite's
eight prompts at 128 tokens each.

* **Reproducible.** Two free captures are bit-identical (`b01c4c97…`), and `numerics.py check` of
  the second against the first passes. That build was marked `-dirty`, but only by an untracked test
  dump in the build tree (the build script counts untracked files). The card was therefore taken
  again in window nv6 (`m5nv6-20261129T130000Z`) from a clean build at `c12e6785` (binary
  `364813c4`), and it is the same: its free capture checks against nv5's bit for bit (`b01c4c97…`),
  its teacher-forced comparison against version 4 is the same 97.495% over 998 positions, and the
  card checks against itself. Known answers 3 of 3 (Paris, Au, 4). GLM's bits do not move between
  the two commits: `bc54a27d` and `c12e6785` touch a tile run's hash and stacks without a final norm
  or a shared expert, and the nv6 check of its build against nv5's capture passes bit for bit.
* **Against version 4, teacher-forced** (`numerics/captures/glm53/v5-v4-forced.json`):
  top-1 97.495%, mean abs NLL 3.140e-02, mean delta +1.59e-02, p99 0.481, max 1.098.
* **Against the anchor, teacher-forced** (`numerics/captures/glm53/v5-anchor-forced.json`):
  top-1 97.010%, mean abs 4.524e-02, mean delta +2.94e-02, max 4.03. Version 4's committed
  capture against the same anchor, recompared in the same window: 96.598%, 5.244e-02.
* **Split against whole** (doc 08, window gd7c): the default split and `SPARKFLASH_PREFILL_SP=0`
  agree on 99.90% of top-1 picks with KL 8.35e-05, and sit at the same distance from version 4.
* **Coherent output.** The served gate's greedy, drafted and sampled turns stay coherent, and
  drafted equals plain at the stated depth of 3 (doc 08, window gd7c).

## The monitor pair

The committed `[[monitors]]` pair (version 1 against version 2) is unchanged. This bump is a
reorder of the same types, and no new monitor dump was taken, so none is committed. This approved
bump needs no monitors row (docs/NUMERICS.md section 5).
