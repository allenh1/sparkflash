# GLM-5.3-Flash, numerics version 2: decode on the FP8 E4M3 token body

**Registry state: version 2, declared on 2026-11-19 under the owner's approval of 2026-11-18**
("tensor-core decode on every arm is an approved arithmetic change"). The entry names
`references/glm53-tp4-sm121a-v2.json` (`451be41b…`), the served world-4 capture of 2026-11-19,
which replaced `references/glm53-tp4-sm121a.json` (`827ec5f6…`). The bump uses the registry's
approval path, so `coverage` and `monitors` do not gate it; GLM-5.3's own `[[anchor]]` and the
captures teacher-forced from it are in place. The anchor comparison itself is owed (see below).
The forced capture under `numerics/captures/glm53/`
remains the evidence behind this page, and the separation below is what attributes the delta.

Version 2 of the world-4 sm_121a configuration moves GLM's one-to-eight-row block-scaled FP8
projections from the tiled row GEMV (`q4e_gemv_tiled_e4m3_block`) to the shared tile's few-row
body (`glm_decode_fp8b128_rows`) under `decode.tensor_cores`'s on default, which the shipped
`glm53_flash.toml` implies. It is the first declared change to GLM's arithmetic after the
shipped version 1 (the E4M3 attention window, [v1-e4m3-window.md](v1-e4m3-window.md)).

## What changed

A decode step, a speculative verify and any FP8 projection of at most eight rows now launch the
body on the same E4M3 codes, the same f32 128 x 128 block scales and the same f32 activations the
GEMV read. Nothing is converted: the body takes the GEMV's operands and writes its part-by-part
output layout, one launch for each part of a fused projection. The body runs the prompt tile's
chain - the E4M3 codes widened to bf16, the activation split into a bf16 head and remainder, two
MMAs a 16-column step with K ascending, and the 128-column block scale folded in ascending block
order - so its row is the prompt tile's row bit for bit. That tile is `glm_prefill_fp8b128_mma`,
which takes f32 activations; the shipped release's bulk prefill takes `glm_prefill_q8_mma` for its
dynamic E4M3 activations, so this change does not by itself make a continued turn equal a cold q8
prefill.

The routing boundary is the arm's existing one, now gated by the decode switch:
`decode.tensor_cores` (`SPARKFLASH_DECODE_MMA`), on by default and left unset by the shipped
`glm53_flash.toml`, routes a one-to-eight-row FP8 part to the body; `off` puts it back on the
tiled GEMV (`gemv_small`). `MAX_ROWS` is eight and a larger batch keeps the bulk tensor-core
GEMM whatever the switch says. Projections whose shape the body does not take (a BF16 weight, a
K run that is not whole 128-column blocks, or a part that is not whole eight-column outputs)
keep the tiled GEMV in both switch states. The routed experts'
`q4e_expert_gemv_e4m3_block` is outside this change and still serves the token rows.

## What was measured before the cluster

- **The body is the tile's row.** On the sm_121a device, for every token count from 1 to 8, a
  two-part fused projection launched through the arm's own body path is bit-equal, row by row, to
  `glm_prefill_fp8b128_mma` over the same weights, scales and activations
  (`device::tests::a_decode_step_on_the_token_body_is_the_prefill_tiles_row`, ignored unless a
  CUDA device is present). The kernel-level harness
  (`crates/sparkflash-kernels/tests/token_bodies_device.rs`) also holds the body to the tile at
  1, 2, 4 and 8 rows, on a 256 x 512 shape and a 96 x 384 partial tile.
- **The routing boundary.** A CPU test holds the band to one through eight rows and the ninth to
  the bulk path, and rejects a BF16 weight, a part that is not whole eight-column writes, and a
  part whose block scale does not start on a 128-row boundary
  (`device::tests::the_fp8_token_body_takes_one_to_eight_rows`). The switch test covers both
  values: on routes the FP8 parts to the body, off to the tiled GEMV, and a BF16 part or a shape
  the body does not fit stays on the tiled GEMV either way
  (`the_decode_switch_picks_the_token_body_or_the_tiled_gemv`); the shipped profile's unset
  field is pinned to the row GEMV's route (`the_shipped_profile_decodes_on_the_row_gemv`).

The device arm's device-versus-host fixture moves with the declared change: with the FP8 weights'
inputs unquantised, the three worlds' worst seams are 1.3e-5, 1.8e-5 and 1.3e-5
(`TOKEN_BODY_REL_L2_BAR` is 2e-5); with the release's activation scheme the host quantises each
input per 128 columns and the body takes the f32 row, so the median seam is 4.8e-2
(`TOKEN_BODY_QUANTISED_MEDIAN_BAR` is 6e-2) and the test now asserts rank agreement rather than
host parity. These are fixture distances, not the served model's.

## Measured on the cluster, 2026-11-19

Served at world 4 on the four DGX Sparks from the branch built at `f1f86bf4` (release,
`5a092d5a`), GLM-5.3-Flash over 1,048,576 tokens, the shipped `glm53_flash.toml` profile. The
four ranks agreed on the plan agreement word before the gather (`5b3e9a9f0b067407`, context
`1048576`, configuration `bc832624869ede08`), all four carried the same binary before the swap,
and `/readyz` answered in 21 s.

The free capture was taken twice and both runs gave the same bits, so the served configuration is
deterministic at this tip (one copy is committed):

```text
451be41bb5fbe34db4646d2167647fad282be34b2f144523fe4549d101be30fa  e4m3-token-body-v2.json
451be41bb5fbe34db4646d2167647fad282be34b2f144523fe4549d101be30fa  the same capture, second run
41dc724dd71ca2b8e5df1dd2fc32c48a12987042bf5c88657763ea9458d44011  e4m3-token-body-v2-forced.json
```

The forced capture is teacher-forced on version 1's tokens, top-8 logprobs, and compared against
the version 1 reference (`827ec5f682d512cc`):

| metric | value |
| :-- | --: |
| tokens scored | 997 |
| version 1 NLL / token | 0.1504 |
| mean NLL delta | +1.373e-01 |
| mean absolute NLL delta | 1.559e-01 |
| p99 absolute NLL delta | 4.780e+00 |
| max absolute NLL delta | 1.446e+01 |
| top-1 agreement | 93.3801 % |
| mean KL lower bound | 1.075e-01 |

Per prompt the delta is not uniform: retrieval is on the floor (+4.2e-03 mean NLL, top-1 100 %),
logic +6.8e-03 (98.4 %), tool-json +6.4e-02 (96.9 %), summary +1.0e-01 (95.3 %), arithmetic
+1.2e-01 (94.5 %), code +1.6e-01 (89.8 %), translation +2.0e-01 (97.7 %) and raw continuation
+4.1e-01 (75.8 %).

**The anchor comparison is owed.** [docs/NUMERICS.md section 2](../../NUMERICS.md) asks a
declared change for a report against the frozen anchor, and section 4 measures every version
against it rather than its predecessor. This version's measured evidence is the delta against
version 1 above; no capture teacher-forced from `numerics/references/glm53-anchor.json` exists for
it, and the anchor's own tokens differ from version 1's, so the anchor comparison is not in this
report. The owner's recorded approval of 2026-11-18 approved this arithmetic change; the capture
above was taken the next day, and the approval does not supply the anchor comparison this report
lacks. The version-2 anchor comparison is owed with the next cluster window.

The served gate's lanes check also passed on the same boot: 41.4 tok/s for a prompt alone, 54.7
and 54.8 tok/s with four at once, and every together answer equal to its alone answer.

**What this number is.** It is the tip against version 1, not this body's share. Version 1's
reference predates the arm's move onto `Runtime<Walk>` (phase 1) and this decode body (phase 5),
so the delta is the sum of those changes. For scale: Qwen's tensor-core decode moved +7.0e-04
mean NLL with 99.39 % top-1 agreement ([../qwen38/v1-tc-decode.md](../qwen38/v1-tc-decode.md)),
two orders of magnitude less. Two causes are consistent with the per-prompt pattern and neither
is established: the body's accumulation order (the 128-column block scale folded in ascending
block order, two MMAs a 16-column step) against the row GEMV's, and the arm's prefill chunking
at the profile's 4,096 rows where version 1's build ran the code default.

**The separation capture taken in that window is not evidence.** The same window served the build
once with `SPARKFLASH_DECODE_MMA` unset and once with it set to `off`, and the two captures were
**bit-identical**. That is the defect the window found, not the body agreeing with the row GEMV:
on that build the switch was inert. Nothing in the decode path read it; `DeviceRank::gemv` chose
the tile's few-row body by shape alone (`fp8_token_body_fits`), so `off` served exactly the same
kernel. This change gates the route on the switch, and the retaken separation below attributes
the delta.

## The separation: the whole delta is the body

The first v2 window could not attribute the delta: it compared the tip against version 1, and the
tip also carried the arm's move onto `Runtime<Walk>` and its 4,096-row prefill chunking. The
switch that separates them (`SPARKFLASH_DECODE_MMA=off`) was **inert** on that build - the arm
chose the body by shape and never read the switch, while its ledger declared "row GEMV" - so the
window's "off" capture was bit-identical to "on" and proved nothing. That declaration defect is
fixed in this change: the switch now selects the tiled GEMV, the ledger states the
FP8 parts on the tile body and the BF16 parts on the GEMV, and `decode.tensor_cores = true` is
accepted.

The retaken separation, on one build, same launcher, same prompts, both teacher-forced from
version 1's reference:

| capture | mean NLL delta | top-1 agreement | positions differing |
| :-- | --: | --: | --: |
| `SPARKFLASH_DECODE_MMA=off` (tiled GEMV) | **+0.000e+00** | **100.0000 %** | 0 of 997 |
| shipped default (tile body) | +1.3731e-01 | 93.3801 % | 989 of 997 |

Off reproduces version 1 bit for bit, so the arm's other changes did not move the arithmetic:
**version 1 is the tiled row GEMV, and the entire delta above is the FP8 token body's.**

**The tail, and why it is precision rather than a defect.** The 20 worst positions were listed
and inspected. They spread across six of the eight prompts (raw continuation contributes ten
of the twenty, the hardest prompt at 75.8 % top-1); their positions carry no shape or boundary
pattern (the body routes every 1-to-8-row FP8 part the body fits, so a position has no tile,
column or block identity to differ on); and the free-running capture's text stays coherent where
the flips land, so the body chooses plausible alternatives rather than garbage. The three largest
are translation position 80 (+1.446e+01), summary position 68 (+1.145e+01) and translation
position 83 (+8.833e+00), each a position where version 1 was nearly certain and the body chose a
different, still plausible token. Eight positions sit above 5 nats and 21 above 1. That is a
wide but unstructured tail, which is what an accumulation-order change on saturated logits looks
like; it is not the signature of a broken part. It is recorded here so a later change that makes
it *structured* can be told apart.

**Known and accepted: decode is not the bulk prefill's arithmetic.** A decode row takes f32
activations on the tile, where the release's bulk prefill takes `glm_prefill_q8_mma`'s dynamic
E4M3 activations, so a continued turn does not equal a cold q8 prefill. That is a property of the
shipped release's two paths, not a defect of this change, and it is why the generated checks do
not claim continued-equals-cold on GLM.

## What is still not measured

- **Version 2's distance from the frozen anchor.** The evidence above is version-relative; the
  anchor-forced comparison is owed with the cluster window.
- **The separation as a committed artifact.** The retaken pair above is recorded from the
  window; only the free and forced captures are committed under `numerics/captures/glm53/`, and
  a later recapture commits both arms of the pair.
- **The speed A/B.** Whether the one-row step is flat or slightly slower and whether the
  several-row step is faster are both **unmeasured**. The expected shape from the plan is flat or
  slightly slower at one row and faster at several, as on DeepSeek and Qwen; that expectation is
  not evidence. The lanes check above is a functional gate, not a speed comparison.
- **Greedy-text flips.** The committed free capture differs from version 1's at 644 of 997
  tokens, and its greedy text parts from version 1's on 7 of 8 prompts (retrieval is identical;
  first divergence at raw continuation position 5, code 12, arithmetic 25, tool-json 32, summary
  43, logic 47 and translation 75). The table's 93.3801 % is the teacher-forced top-1 agreement, a
  per-position score, not the count of changed greedy tokens.

## Reading

The device tests establish that a GLM decode step on the body is the prompt tile's row, not a
second arithmetic image. The cluster capture establishes something the device tests could not: on
the released checkpoint the tip's bits are deterministic, they are measurably different from
version 1's, and the difference is large enough that it is a served change and not a rounding
note. Retrieval is essentially unchanged; the raw continuation is the worst prompt at 75.8 %
top-1.

The capture, the approval and this report are the record; version 2 is the registry's entry.

The body covers the FP8 precision of GLM's decode while `decode.tensor_cores` is on (the
shipped default); `off` puts those parts on the same tiled GEMV the BF16 projections always take,
and the `WAIVERS` lines in `crates/sparkflash-ops/src/parts.rs` say so and cite
`glm_decode_fp8b128_rows`.

## Version 3: the speed rule holds the body back

The speed A/B this report left unmeasured was taken under the written rule (served concurrency
four lanes, drafting as served) on one build, `18a76075` (binary `102d216d`), alternating
`SPARKFLASH_DECODE_MMA` across four fresh boots. The body is **slower on both axes in both
pairs**: ON 42.06 single / 56.22 four-lane against OFF 46.20 / 61.50, and ON 41.78 / 47.93
against OFF 46.35 / 61.42 tok/s. The clean ON/OFF ratios are about 0.91 single and 0.91 four-lane
(the loaded ON boot's four-lane median was 0.78), against a +2% four-lane bar and a -3% single
guard. So the +1.373e-01 mean NLL quality shift buys nothing in speed.

GLM returns to the tiled row GEMV as **version 3** (`docs/numerics/glm53/v3-gemv.md`), whose
reference is version 1's own card; this version is retired with that reason and the committed
monitor pair stays as the body's evidence. The full numbers are in the version 3 report.
