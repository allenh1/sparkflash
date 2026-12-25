# Decisions

**This file is the decision register, not a journal.** A row is a choice that had a credible
alternative and a lasting consequence: an architecture fork, an acceptance bar, a policy, or an
owner's ruling. Bug fixes, measurements, refactors and plan steps carried out are not rows; they
live in commit messages, the milestone documents under `docs/engine/` and the numerics reports.

- IDs are stable and never renumbered. A gap is a record that was withdrawn because it was a
  note, not a decision.
- Source that leans on a row says what the row decided and keeps the ID as a pointer, for example
  "activations follow the release's recipe (D127)". An ID alone is not a citation.
- A row that is superseded or amended names its replacement.
- *Owner* marks the owner's ruling; *Unreviewed* marks a call taken without the owner under a
  standing mandate and still open to review.

| # | Question | Decision |
| --- | --- | --- |
| D1 | KV storage layout | Store the compressed form, dequantise on read |
| D3 | `reasoning_effort` scale | Two tables, one per surface, both tested |
| D4 | Engram row layout | Dense 264-byte rows, no padded stride |
| D5 | `max_seq_len` | Explicit `SPARK_MAX_SEQ_LEN`, default 1,048,576 |
| D6 | DSpark speculative loop | Implement the paper's loop; the reference code is not wired |
| D7 | CED prefill bypass | Implement it: encoder layers 0-20 run over the whole prompt and decoder layers 21-39 only over the window; it needs no extra weights |
| D8 | Hash layers (`tid2eid`) | Out of scope: not derivable from the checkpoint |
| D9 | Trace request targeting | Thread-local binding plus a process-wide filter; an unbound thread loses spans, it never mis-attributes them, and the engine re-binds the request id at each step |
| D10 | CPU span ring shape | 48-byte records behind a per-thread mutex; the GPU ABI stays byte-exact at 32 bytes, and the CPU shape is internal |
| D11 | RoCEnante peer wait | Bounded 1 ms `%globaltimer` deadline with `__nanosleep` backoff; a timeout yields a quiet-NaN result plus one timeout trace record, so a straggler is a visible wrong answer, not a hung node (`RoCEnante` one-shot RoCE collective name and design adapted from [`b12x`](https://github.com/local-inference-lab/b12x), [NVIDIA Flare](https://github.com/NVIDIA/flare-local-inference), and [`dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking); see [NOTICE](../NOTICE)) |
| D12 | Rail device selection | Enumerate the fabric and require an ACTIVE 200 Gb/s function; a down or 40 Gb/s link is a hard startup error, with the spec's device names as a fallback and an operator override |
| D13 | Dual-rail byte accounting | Keep the spec's truncating counter formula and pin the undercount with a test; the exact byte figure is the plan's, not the counter's |
| D14 | MoE expert GEMM activation format | W4A8: FP8 E4M3 activations with per-32 ue8m0 scales against FP4 weights; the spec's "W4A4" is a defect |
| D18 | Where the engine lives and what its plan describes | A crate of its own (`sparkflash-engine`); the plan describes the checkpoint as stored, derived from the configuration and checked against the index, and load-time conversions belong to the loader |
| D19 | `panic = "abort"` in the release profile | Kept: a release build aborts on an engine panic, so the per-request `catch_unwind` guard protects dev/test builds only, and its module doc says so |
| D20 | Which configuration document `serve` reads | The released HF `config.json`, mapped key by key onto the runtime fields (every key mapped, checked or ignored with a reason); the runtime document is still accepted and must derive equal |
| D21 | The determinism contract | **D-a: kernel determinism.** One kernel launch is deterministic for fixed input bytes, launch configuration and device. **D-b: reduction determinism.** A collective over ranks in canonical order is deterministic. **D-c: no assumed cross-boundary equality.** A host/device or rank/rank boundary is byte-equal only where a test proves it |
| D22 | Which mHC arithmetic the reference, kernel and harness model | The released arithmetic end to end (projection rstd, `mix*scale+base`, sigmoid pre/post, released split-Sinkhorn, raw C, `X_hat` block norm, released predictor) |
| D23 | Rounding rule of the device activation quantiser | The reference ceil rule: the smallest power of two at or above `amax/448` after the 1e-4 amax floor; the checkpoint weight-grid rule stays floor-log2, and the two helpers are named apart |
| D24 | What CSA attention attends | The window/compressed union: the window rows, then the selected compressed ids, causal, with the sink first in the denominator |
| D25 | Reference truth for the device sequence path | The real-checkpoint golden fixture (`e6df8290...`); device output is compared token-first, then logits at 2e-2, and the fixture is never regenerated to accommodate a device change |
| D26 | Can the m4 ABI source-text lint grow? | No: it is frozen. No new scanner, parser or lint in the `m4_abi` family; new kernel invariants are checked on compiled artifacts (cubin/PTX baseline) or by device assertions, and `ci/check-m4-abi-size.sh` pins the family's line count |
| D30 | How routed experts are sharded | Over the intermediate width (576 per rank, padded to 640), the only layout the device had run; the shared expert stays whole and replicated (corrects the whole-expert rule first recorded) |
| D38 | When is a vLLM comparison valid? | Only on the same weights: record the served `root` and prove it equals the snapshot under test. The deployed vLLM served a fine-tune, so its answers were not a parity target |
| D39 | What the device chain computes, and how it is accepted | The checkpoint's native arithmetic (32-element ue8m0-ceil activations, FP4/FP8 weights, f32 accumulate), not f32/BF16-class activations; acceptance is numeric at declared tolerances, vLLM is the behavioural oracle, and token equality with vLLM is not a criterion. DeepSeek's BF16/fp8 boundaries are amended by D254 |
| D42 | The engine's KV/attention seam | A KV store trait (Option B), recorded but not implemented; an in-path diagnostic mirror is rejected |
| D43 | Freeze a paged-read attention entry now? | No: the staging it removes is cheap at current windows. Revisit at a measured context above 512, and then freeze the main+HSI variant |
| D44 | Which oracle governs what | vLLM's `encoding.py` governs prompt rendering; `deepseek-recipe` 0.2 governs API contracts; the surface picks the oracle |
| D46 | API-surface parity with the recipe | One effort table (25/50/75/100, default 50); `max_tokens` defaults 8192 / 65536 / 131072 by mode, capped at 393216; Anthropic `input_tokens` excludes cache reads; thinking samples at temperature 1.0, `top_p >= 0.95` |
| D47 | How much of `deepseek-recipe` 0.2 to adopt | The protocol layer only (converters, streaming, constraints, tool-call ids, SSE shapes); its renderer and bundled tokenizer are never adopted |
| D48 | Device acceptance target | 50-60 tokens/s single stream with DSpark (vLLM parity), personal target 90; every stage is judged against the derived 42 ms verify-step budget |
| D49 | KV ring capacity vs attention window | A new kernel symbol carries the ring's capacity (134 slots) apart from the window (128); the frozen entry is not mutated |
| D50 | Which drafter is the draft contract | The MTP drafter; `dspark.rs` is scheduler policy only, and accepted-token counts come from the real acceptance rule |
| D51 | May performance kernels reassociate? | Yes: bit-exactness binds the reference arm only. A performance kernel keeps the native quantisation and may reorder reductions if it passes its per-kernel tolerance |
| D54 | The speed row's correctness gate | Numerical, not byte-identical: each rank against a frozen CPU-twin reference at declared bars; byte identity is the strict mode for slices that claim it |
| D55 | Are the gate's bars fixed or relative? | Relative: both arms run teacher-forced against the frozen reference, and the device arm is judged against the host arm's measured distance |
| D56 | Perplexity and noise floor of the whole-layer gate | Perplexity is teacher-forced over the reference sequence, and the device bars rest on the measured 40-layer device noise floor (amends D54, D55) |
| D57 | Clock protocol of the collectives gate | Native boost clocks, no lock; ceilings at 1.5x a provenanced floor; the GPU-direct clause binds only where the platform reports support |
| D58 | Build full-step CUDA graph capture now? | No: kernel time alone exceeds the 35 ms target, so kernel work comes first and capture waits |
| D59 | The vision path | Images are prepared on the host, Pillow-exact; the prompt carries each image's token span; `vision` is a capability only an engine with the tower loaded declares; every conversation route reads images, `/v1/completions` refuses them, and an image the parsers did not take is refused, never answered from its text |
| D60 | How models are identified | A registry descriptor names each model (id, family, weights, context, output ceiling, capabilities); a model's pack owns its architecture; weights and runtime are separate selectors |
| D61 | What the HTTP surface claims | Only what it does: the card names the weights that answered (`root`, `checkpoint`, `build`), the capability block names the modes the seam enforces, and spec-decode counters use the names spec tooling reads |
| D64 | How structured output is enforced | On every rank: the constraint reaches each rank, the mask is a per-rank slice maximum over the tokenizer's vocabulary, and a constraint a rank cannot enforce fails the sequence instead of running unmasked |
| D65 | What a constrained sequence does at a dead end | It ends alone with its own error, not the batch's; and the automaton matches what a JSON parser reads back (escaped spellings, exact numeric bounds) |
| D66 | Prefix reuse in the generic host driver | Reuse a session's prefix across requests, append-only, and report the hit; a prompt that diverges before the end prefills whole |
| D67 | The numerics policy | A served configuration's arithmetic changes only by declaration: a versioned entry in `numerics/registry.toml`, checked against an independent reference and a frozen anchor; an undeclared change must pass the bit gate. See `docs/NUMERICS.md` |
| D68 | Qwen3.8-Flash-Next's decode arithmetic | Every forward runs on the tensor-core image, so a continued chat turn has the bits of a cold one; `SPARKFLASH_DECODE_MMA=off` is the opt-out |
| D69 | What a model is | A released config plus a set of named parts, not a Rust module |
| D70 | Whose kernel is canonical for a part | DeepSeek's, for every part it implements; another model's body may sit beside it, but one that can use DeepSeek's resolves to it |
| D81 | Chase GLM's four-rank decode past ~81 tok/s? | No: the FP8 expert bytes are its floor; accept ~81 tok/s as this checkpoint's ceiling. *Owner* |
| D105 | Where the depth policy's per-row cost comes from | A static per-shape profile constant, never a rank's own clock, so every rank picks the same depth |
| D117 | Inkling-2-Small's default prompt walk | The tensor-core walk; the exact walk stays as the opt-out. *Owner* |
| D119 | Inkling-2-Small's default attention walks | Prompt chunks on the tensor cores and a decode row split by keys; the exact walk stays as the opt-out. *Owner* |
| D122 | Inkling-2-Small's expert split | Every rank holds all experts at a quarter of their intermediate width. *Owner* |
| D123 | Inkling-2-Small's sampler | DeepSeek's Gumbel-max sampler, and DSpark drafts with the target's noise |
| D124 | What a model on the shared base keeps | Its own architecture (no part it was not trained with) and its producer's types (each value in the smallest type faithful to the producer's calculus). *Owner* |
| D125 | Is absorbing a low-rank projection allowed? | Yes: it is a reorder, held by an expanded host reference |
| D126 | Register GLM-5.3-Flash version 4 although its drift bar is missed? | Yes, with the miss recorded. *Owner* |
| D127 | Activations of NVFP4 and FP8 releases | They follow the release's recipe (static FP4 or dynamic per-128 FP8), not wide f32 inputs. *Unreviewed* |
| D128 | Width of streams, module outputs and the TP wire | BF16 where the producer is BF16; f32 only where the producer casts. *Unreviewed* |
| D129 | Drafting in a sharded group | The MTP stack runs whole on every rank; the measured faster drafter is the default. *Unreviewed* |
| D132 | Register GLM-5.3-Flash version 5 although its drift bar is missed? | Yes, with the miss recorded. *Unreviewed* |
| D133 | How Inkling's second-shape seams are held | With the experts' activations wide on both sides; the activation rule is held bit for bit on its own. *Unreviewed* |
| D134 | Inkling's second-shape held-row bar | Grows with depth: 2.4e-2 at layer 0 plus 2e-3 a layer. *Unreviewed* |
| D136 | Qwen's held expert combine at TP > 1 | Each rank's partial rounds to BF16 before the reduce, as GLM's does. *Unreviewed* |
| D137 | Reading a checkpoint no layout matches | Through a layout derived from the shared tensor naming. *Unreviewed* |
| D138 | Arithmetic of a derived layout | One shipped template, the Hugging Face decoder's; a family that computes otherwise gets its own layout, never a branch in Rust. *Unreviewed* |
| D141 | Bar of the typed PLE branch's device gate | Two BF16 ulps of relative L2, not one. *Unreviewed* |
| D147 | Delete Inkling's crate before its version 3 capture? | Yes: the base alone takes the capture and the served gate. *Unreviewed* |
| D149 | Qwen3.8-Flash-Next NVFP4's drift at 97.43% top-1 against a 98% bar | Accepted as met for this move; the bar is not loosened for other models. *Owner* |
| D152 | Qwen3.8 NVFP4's prompt chunk on the base | 8192 rows. *Owner* |
| D153 | Inkling-2-Small's default context and memory levers | 1M context by default, with a 65,536-position drafter window and a 10,240 MiB lane budget. *Owner* |
| D155 | Inkling-2-Small's prompt attention and dense projection inputs | One BF16 copy, the release's compute dtype; `SPARKFLASH_PREFILL_ACTIVATION=split` keeps the old bits. *Owner* |
| D157 | Inkling-2-Small's prompt chunk | 4096 rows, DeepSeek's default (replaces D153's 2048). *Owner* |
| D159 | What milestone 5 closes with | Inkling on the base; Qwen and the dense arm keep their crates for a later milestone. *Owner* |
| D160 | Inkling-2-Small's prompt experts' per-slot rows | BF16: no value wider than the producer carries it. *Owner* |
| D161 | Shape of the remote KV pool | Content-named pages on a two-tier daemon (`kvpd`), used by the serve path for record, spill and resume; several models share one pool. *Owner* |
| D170 | How the base device group uses the pool | Through the runtime's one shared `Keep`, with rank 0 carrying every rank's share. *Owner* |
| D171 | Qwen3.8 FP8 and Qwen3.6 FP8 | Move to the base in milestone 6, and the Qwen crate is deleted. *Owner* |
| D172 | Does Dory move to the base in milestone 6? | No: Dory keeps its crate, serve path, prompt codec, sampling defaults and drafting. *Owner* |
| D173 | What builds a prompt | The checkpoint's own chat template wherever one ships; a layout-named dialect only where none ships. *Owner* |
| D174 | Order of sampling defaults | The request, then `generation_config.json`, then DeepSeek's defaults. *Owner* |
| D175 | A request member the schema does not read | Refused by name, except members a census table marks ignored, each with its reason. *Owner* |
| D176 | When the DeepSeek-named crates are renamed | As milestone 6's last commit. *Owner* |
| D177 | Inkling's block-residual entry bar (1.032e-5 against 1e-5) | Stays open, outside milestone 6. *Owner* |
| D178 | The chat-template engine | `minijinja`, as a dependency. *Owner* |
| D179 | Which encoder builds a DeepSeek prompt | The one its checkpoint ships, recognised by the sha256 of `encoding/encoding.py`. *Owner* |
| D180 | Qwen3.8 and effort names its template does not know | Refused with the template's list, not mapped to a near name. *Owner* |
| D181 | When production's request member names are captured | In a later cluster window; the unknown-member refusal waits for it. *Owner* |
| D182 | May a DeepSeek request continue its final assistant message? | Yes: `continue_final_message` and `add_generation_prompt` are read as the template path reads them. *Unreviewed* |
| D183 | When a reply's call syntax becomes tool calls | Only when the request offered tools; otherwise the text stays content. *Unreviewed* |
| D185 | How a DeepSeek turn without thinking is built | As the encoder builds it (chat mode), not by closing the thinking prompt in place. *Unreviewed* |
| D188 | How a forced tool call opens | In the model's own call syntax, checked against its template at load; Inkling's `required` over several tools is refused. *Unreviewed* |
| D189 | Reasoning split on a vocabulary without the format's close token | Served without the split, not refused; the split uses the reply format's own close token. *Unreviewed* |
| D192 | Where the thinking sampling recipe lives | In DeepSeek's profile data; other models take their `generation_config.json` and a thinking request's named values, as vLLM does. *Unreviewed* |
| D193 | Order of `min_p` among the samplers | vLLM v1's: temperature, `min_p` against the best token, `top_k`, then `top_p` over the renormalised survivors; engines that cannot apply it refuse it. *Unreviewed* |
| D194 | Hash of the converted home's path marker | SipHash-1-3 (keys zero) spelled out in `sparkflash-weights`, not a new hashing crate. *Unreviewed* |
| D200 | Bar of Qwen4's device image tower | An f32 noise band of 1.35x the measured floor, and the old towers' kernels bit for bit. *Unreviewed* |
| D206 | Parity gate for checkpoints no release names | Served, not in-process: base and host reference greedy answers must agree, parting only at a near tie of 0.05 nat. *Unreviewed* |
| D208 | Fork on the pool for releases that move to the base | Dropped: they take resume, record and spill, and fork is refused by name. *Unreviewed* |
| D210 | How a drafter is chosen | By what it is: `speculation.drafter` names a kind, a directory or a cached hub id, with no per-model drafter order; the ranks agree before any load. *Unreviewed* |
| D219 | What builds a DeepSeek prompt now the hand-written codecs go | Its encoder, by the layout's `ignore_template`, pending the owner's ruling on the fine-tune's template. *Unreviewed* |
| D221 | Which lanes use the KV pool | Every lane the base serves, with the MTP drafter's state and the absorbed and relative-attention caches; onboarding a release requires the gate's pool leg. *Owner's direction* |
| D222 | Size of the lanes' memory budget | Sized to the node after setup, at a vLLM-style memory utilization (0.95 by default); the ranks take the tightest. *Owner's direction* |
| D225 | Transparency on GLM and Qwen images | Composited onto white, as their producers' `convert_to_rgb` does; other differences from the producers are listed, not followed. *Unreviewed* |
| D228 | What a carried profile states | Only what the device serve applies, plus departures a ruling names; what it never applied is dropped, not switched on. *Unreviewed* |
| D231 | The served model id | The checkpoint's hub id unless the operator names one (`--served-model-name`); the shipped layouts state each release's facts. *Unreviewed* |
| D232 | What a numerics registry row is tied to | A served id together with the fingerprint of the description its bits were captured on. *Unreviewed* |
| D233 | Register Qwen3.8 NVFP4 world-4 version 2? | Yes, under a recorded approval resting on D149's accepted drift. *Unreviewed* |
| D234 | GLM-5.3-Flash world-4 version 6 | Registered: plain BF16 matrices decode on the tensor cores. *Unreviewed* |
| D239 | Register Qwen4-35B-A3B FP8 without a producer floor? | Registered uncaptured at world 4; version 1 waits for a forced comparison against the producer. *Unreviewed* |
| D242 | Bar of Laguna's tensor-core attention | Held against its own FlashAttention-2 arithmetic at 2 ulps. *Unreviewed* |
| D243 | One arithmetic or the faster split for Laguna's experts | One arithmetic at every row count on the shared grouped tile, over 8-18% decode speed. *Unreviewed* |
| D247 | Where a row's attention tiles start | At absolute key positions, so a decode step's key split has a prompt chunk's bits; Laguna only. *Unreviewed* |
| D250 | Do Laguna's prompt chunks keep an exact step's bits? | Yes (`prefill.row_invariant`), so a prompt resumed from the pool answers as the whole prompt does. *Unreviewed* |
| D251 | Laguna-S-2.1's numerics version 1 | The base's world-4 arithmetic, held to the producer streamed one layer at a time. *Unreviewed* |
| D252 | Rotary base of Laguna's DFlash drafter's sliding layers | The release's top-level base (500,000). *Unreviewed* |
| D254 | Where DeepSeek's served paths round | At the released checkpoint's own five BF16/fp8 boundaries, and the native rounding defaults to the model's (amends D39). *Owner's directive* |
| D257 | What DeepSeek-V4.1-Flash's numerics are held to | Logprobs evidence on the official checkpoint, anchored on the release's own `inference/model.py` and `engram.py` run on the CPU; the text exemption ends with version 2. *Unreviewed* |
| D258 | Where a device group leaves a pool state when prompts part | At the last chunk end at or before the fork, on every rank alike, so no prompt is cut and its arithmetic stands; a stack with a recurrent block or a stated drafter leaves none, and a fork named there is refused (amends D208). *Owner's direction* |
| D260 | What names an image's positions in the KV pool | The picture's own content (the key over its canvas and grid), not the placeholder ids; a text's positions keep their ids. *Unreviewed* |
| D261 | Where a finished request's prompt leaves its state in the KV pool | Eight positions before the prompt's end, short of the ids that open the reply, so the next turn shares all of it. *Unreviewed* |
