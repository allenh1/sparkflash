# Milestone 6: one serving path and one weight path, with no model dispatch

Status: **done 2026-12-06 (D171-D239 in the register); section 5's end battery ran as S7.** Planned 2026-12-04.
The owner answered section 6 on 2026-12-04. Q3 is read back to the owner for confirmation, and
Q4 is restated in plainer words.

This is the breakdown of milestone 6 of [05-runtime-models.md](05-runtime-models.md): section 6,
item 6, "Serving and weights have no model dispatch", which covers workstreams 5.3 and 5.4. It
also takes what milestone 5 carried over ([09](09-qwen-inkling-dense-on-the-base.md) section 9,
milestone 5 closed with Inkling on the base, D159). The dispatch cannot go while Qwen3.8 and dense still serve from their crates.

Line numbers are at `8acb81e1`, the end of milestone 5, unless the line names another commit. The
work itself starts from `c31bca5a`, the Qwen4 branch's tip, which holds milestone 5, the MMA decode
work, the KV pool (#103, with the runtime's shared `Keep`, D170) and Qwen4 FP8 (#104).

**Milestone 6 moves no arithmetic.** Every released model computes the same bits before and after
it. What changes is how a checkpoint reaches the engine, that is, who decides each of these:

* its prompt format;
* its reply parsers;
* its sampling defaults;
* its image preprocessing;
* its drafter;
* its converted files;
* its server.

Today Rust decides each one by model, through tables, enums and string comparisons. After
milestone 6 the checkpoint decides, plus its layout where the checkpoint is silent. Section 2's
rules hold the milestone to that. Section 6 lists the owner's decisions the milestone needs. Most
are needed before its lines start.

Words used here:

* **The producer** is whoever released the model. **The producer's render** is the prompt text the
  release's own chat template, or its own encoder code, builds for a conversation.
* **A codec** is today's hand-written Rust that builds a model's prompt (`GlmCodec` and the rest,
  section 1.2).
* **A dialect** is a Rust copy of a release's encoder code, for the two releases that ship code
  instead of a template (P3).

## 0. Where it starts

The tree. Milestone 5 merges into GitHub `main` as the pull-request stack that ends at #99
(`8acb81e1`). Two pull requests stack on it:

* **#103, the remote KV pool** (issue 24, D161).
  * It adds state export to the dense, Dory and Qwen crates' arms and to the tick engine.
  * The owner's pick of 2026-12-04 puts the pool on the base models through a shared `Keep` in
    DeepSeek's scheduler. That work is in progress on the same branch.
* **#104, Qwen4-35B-A3B FP8 on the base** .
  * It is the first release to serve on the base without ever having had a crate.
  * It adds a profile, a layout, and a hand-written prompt dialect: `sparkflash-api/src/qwen4_prompt.rs`,
    940 lines.

The milestone branches from `main` once #99 has merged, and takes #103 and #104 as they merge. Line
C5 waits for the shared `Keep`.

### 0.1 What serves how today

| Release | `Route` (`arms.rs`) | Engine | Converter | Prompt | Replies on the device path | Drafter | Profile the serve installs |
|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | `Reference` (`:353`). `--tp4-device` takes the base | base | `Converter::DeepSeek`, the base converter | `TokenizerSeam`, a Rust port of the release's `encoding.py` (`sparkflash-model-deepseek-v41/src/encoding`, 2,475 lines) | the device driver splits `</think>` and parses DSML itself | DSpark, from the plan | DeepSeek's |
| GLM-5.3-Flash | `Base` (`:617`) | base | `Converter::Glm`, the base converter | `GlmCodec` (885 lines) | **raw**: `respond_device` passes GLM through (`dynamic.rs:896-906`) | the profile's DFlash 2 / DFly2, else MTP | DeepSeek's. `models/profiles/glm53_flash.toml` is installed on no serve path |
| Inkling-2-Small | `Base` (`:768`) | base | `Converter::Inkling`, the base converter | `InklingCodec` (610 lines) | `InklingResponseEngine` | DFlare, from `mtp.safetensors` | DeepSeek's, plus Inkling's prefill section (`CARRIED_PREFILL_FAMILIES`, `device.rs:1491`) |
| Qwen3.8 NVFP4 | `Pack` (`:423`). Base only behind `SPARKFLASH_ON_BASE=1`, which `--model` silently ignores | crate | `Converter::Qwen`, the crate's walk (`--base` selects the base converter) | `QwenCodec` (1,065 lines) | raw | the profile's, else the HF-cache snapshot `incoai/Qwen3.8-Flash-Next-DFlash2`, looked up by family (`qwen4-exp/src/dflash/mod.rs:43`), else MTP | the crate's |
| Qwen3.8 FP8, Qwen3.6 FP8 | `Pack` | crate | `Converter::Qwen`, or `Converter::Walk` for 3.6 | `QwenCodec` | host path only | as above | the crate's |
| Qwen4-35B-A3B FP8 (#104) | `Base` | base | the base converter | the `qwen4_prompt` dialect | `QwenResponseEngine::calls` | the profile's DFlash 2, else the release's MTP stage | DeepSeek's, plus its prefill section |
| dense (any grouped-query decoder) | `Dynamic` (`:831`) | crate, or base behind `SPARKFLASH_DENSE_DEVICE` with `--tp4-rank` | `Converter::Walk`, whose file no serve path reads | `QwenCodec`'s ChatML, or a refusal | n/a | none | the crate's |
| Dory1.0-4B | `Dynamic` (`:691`) | its crate's recurrence ring | `Converter::Walk` (unread) | `DoryCodec` over `sparkflash-model-dory/src/prompt.rs` (1,155 lines) | `QwenResponseEngine` | loop-1 drafting on rank 1 | its crate's |

### 0.2 What each release states for itself

Read from the checkpoints on the lead and the laptop on 2026-12-04.

| Release | Chat template | Prompt encoder in code | `generation_config.json` (sampling keys) | Image processor config |
|---|---|---|---|---|
| DeepSeek V4 / V4.1 (official) | none | `encoding/encoding.py` | temperature 1.0, top_p 1.0 | none |
| the V4.1 fine-tune production serves | `chat_template.jinja`, a community port of `encoding.py` | `encoding/` | none | none |
| GLM-5.3-Flash | `chat_template.jinja` | none | temperature 1.0, top_p 0.95; three eos ids | `processor_config.json`: mean/std, patch, merge, temporal patch, min/max image tokens |
| Inkling-2-Small | `chat_template.jinja` | none | none | `processor_config.json`: mean/std, rescale, size |
| Qwen3.8-Flash-Next (and NVFP4) | `chat_template.jinja` and `tokenizer_config.json` | none | temperature 1.0, top_p 0.95, top_k 20 | `preprocessor_config.json` (and video) |
| Qwen3.6-35B-A3B FP8 | `chat_template.jinja` | none | temperature 1.0, top_p 0.95, top_k 20 | `preprocessor_config.json` |
| Qwen4-35B-A3B FP8 | **none** | `encoding_qwen4.py`, `tokenization_qwen4.py` | temperature 1.0, top_p 0.95, top_k 20 | `preprocessor_config.json` |
| Dory1.0-4B | `chat_template.jinja` | none | temperature 1.0, top_p 0.95, top_k 0 | none |

Two of the eight ship no template, so a template engine alone cannot carry the prompt (P3).
DeepSeek V4.1's image geometry is stated nowhere in its checkpoint (V1).

## 1. What the tree says today

### 1.1 Serving

* **Server construction.**
  * The audit's nine sites ([04-onboarding-audit.md](04-onboarding-audit.md) lines 57-70) are
    seven now: both Inkling sites went in milestone 5.
  * Counted by function there are 13, behind three `AppState` builders and two funnels:
    * the builders are `serve.rs:5113` (the host twin), `serve.rs:5598` (`serve_with_seam`) and
      `device.rs:1782`;
    * the funnels are `serve_with_seam` and `pack::serve_backend`.
  * The builders have drifted. The device builder advertises no settings and no device token
    source, and the twin and device paths apply no output ceiling.
* **`Route`** (`arms.rs:183`) has four variants: `Reference`, `Pack`, `Dynamic` and `Base`.
  * Two switches override it outside the enum: `runtime.on_base` (`serve.rs:746`) and
    `dynamic::base_route` (`dynamic.rs:563`).
  * `Pack::serve`'s `Reference` arm is `unreachable!`, and its `Base` arm is dead.
* **The tables.**
  * `ARMS` (`arms.rs:842`, eight arms behind the `Arm` trait).
  * `MODELS` (`descriptor.rs:393`, seven descriptors).
  * `ARM_LEDGERS` (`ledger.rs:161`).
  * `TYPED_PACKS` (`pack.rs:448`), the `PackArm`/`Release`/`TypedPack` traits, and the `Pack`
    struct with 18 methods (`pack.rs:485-708`).
  * Three engine vocabularies: `arms::engine`, `EngineKind`, and `EngineChoice`.
* **Family comparisons outside the layout reader.** About 40 sites:
  * `sparkflash-cli`: the `"dory"` match at `dynamic.rs:360-510`, `"deepseek_v41"` at
    `dynamic.rs:1020`, `"inkling2"` at `device.rs:1491` and `convert.rs:81`, and codec selection by
    sniffing marker strings in `tokenizer.json` (`dynamic.rs:260-337`).
  * `sparkflash-model`: `architecture.rs` (4 sites), `descriptor.rs:421`, `dfly2.rs` (3) and
    `engine.rs:63`.
  * `sparkflash-ops`: `plan.rs:817` `ModelFamily::from_name`, `parts.rs`, `resolver.rs` and
    `projection.rs`.
  * `sparkflash-web`: about 9, in `fit.rs`, `hf.rs`, `config.rs` and `commands.rs`.
  * The Qwen crate's `HYPER_FAMILY` and the DeepSeek crate's own checks.
  * The family is spelled three ways: `glm5_next` (`model_type`), `glm5-next` (descriptor) and
    `deepseek-v41` (profile).
* **Profiles.** There are six TOML profiles, three of them inside crates.
  * The base path installs DeepSeek's profile for every model (`load_deepseek_profile`,
    `serve.rs:5234`), plus the prefill section of the families in `CARRIED_PREFILL_FAMILIES`
    (Inkling on `8acb81e1`; Qwen4 joins in #104).
  * GLM's profile is installed nowhere.
  * The comment at `device.rs:1485-1490` gives the reason: installing a carried profile "would
    change what that model serves".
* **Per-model environment.**
  * `ENV_OVERRIDES` maps `SPARKFLASH_QWEN4_*` aliases.
  * `REFUSED_ENV` refuses 13 `SPARKFLASH_GLM_*`, 4 `SPARKFLASH_QWEN4_*` and 16 `SPARKFLASH_INKLING_*`
    switches by name.
  * Read directly: `SPARKFLASH_ON_BASE`, `SPARKFLASH_DENSE_DEVICE`, `SPARKFLASH_QWEN_CONVERTED_DIR`,
    `SPARKFLASH_QWEN4_PREFILL_PARTS` and `SPARKFLASH_DORY_CUBIN`.
  * `scripts/serve-four-node.sh:271` forwards the per-model prefixes.
* **Served ids.**
  * The registry ids (`descriptor.rs:22` and the others) and `Arm::model_id`.
  * The Qwen crate's own identity tables (`device.rs:3365-3400`).
  * `served_id_for` on the dynamic path.
  * `MODEL_ID` constants in `sparkflash-api/src/engine.rs:45`, which the `AppState` descriptor
    overrides.
* **The web console.**
  * It re-derives what the CLI decides: `MODEL_PROFILES` from `MODELS` and `Arm::deployment`, and
    the `is_qwen` and `is_glm` predicates (`config.rs:1240-1256`).
  * It adds `--no-pad-moe-640` unless the model is GLM or Qwen (`commands.rs:89`, duplicating
    `Conversion::takes_no_pad`).
  * `SoloDefaults` is hard-coded to Qwen (`api.rs:800`).
  * `fit.rs:443` repeats the Qwen producer corrections, and `SUPPORTED_MODEL_TYPES` is dead
    (`hf.rs:56`).

### 1.2 The prompt

* **The codecs.** `PromptCodec` (`sparkflash-model/src/prompt.rs:125`) has six production
  implementations. Each hand-writes its model's format:
  * DeepSeek's `TokenizerSeam`;
  * `GlmCodec`;
  * `QwenCodec` (`Template::{Qwen38, Qwen4}` in #104);
  * `InklingCodec`;
  * `DoryCodec`;
  * `ByteCodec`, for `--synthetic` only.

  `sparkflash-api/src/prompt.rs` (942 lines) is a heuristic fallback for a server with no codec.
* **Nothing reads a chat template.** No code reads `chat_template` from `tokenizer_config.json`,
  `chat_template.jinja` or `chat_template.json`, and nothing reads `tokenizer_config.json` at all.
  No Jinja engine is a dependency.
* **The tests.** GLM's, Qwen's and Inkling's codecs are held by strings their own tests wrote.
  None is held against the producer's render. DeepSeek's seam is held by the release's five golden
  cases (`sparkflash-api/tests/encoding_golden.rs`).
* **The codecs' recorded departures from their releases:**
  * every renderer folds `developer` onto `system` (`prompt.rs:108-117`);
  * GLM accepts only `low` and `high` as efforts and turns any other value into `max`
    (`glm_codec.rs:229-235`). It sorts keys and does not reproduce the release's tool-result
    reordering (its doc comment, `:43-47`);
  * any ChatML checkpoint that is not Dory gets Qwen3.8's template, with its default system prompt
    and effort text;
  * a dense checkpoint whose tokenizer is neither ChatML nor GLM's is refused (`dynamic.rs:331`).
    That covers every Llama-3, Mistral and Gemma style model.
* **The router is DeepSeek's for every model.**
  * `reasoning::resolve` (`reasoning.rs:140`) checks DeepSeek's effort scale (1-100, or low to max)
    before any codec runs. Inkling's `"none"` and its float efforts are therefore refused, and an
    integer that passes then fails Inkling's [0, 0.99] range.
  * A forced tool call (`tool_choice` required or named) appends a DSML prefix
    (`forced_dsml_prefix_for_tool`, `server.rs:619`). On the device path that happens for GLM and
    Inkling too.
  * The thinking sampling policy (temperature 1.0, top_p at least 0.95) is DeepSeek's model-card
    recipe, applied to every model (`resolve_sampling`, `server.rs:1358`).
* **Unknown request members are ignored silently.** `schema.rs` has no `deny_unknown_fields`,
  against doc 05's rule that every option is applied or refused by name.
* **`/v1/completions` never adds a BOS** (`encode_text(prompt, false)`), whatever the tokenizer's
  `add_bos_token` says.

### 1.3 Sampling and stop ids

* Defaults are temperature 1.0 and top_p 1.0 for every model, plus the thinking recipe above.
* `generation_config.json` is read only for its eos, bos and pad ids (`architecture.rs:1504-1531`).
  No sampling key is read.
* Stop ids:
  * the config's eos set (`Tokens::turn_ends`);
  * a hard-coded DeepSeek end-of-sentence spelling placed first on the device path
    (`device.rs:98`, with a spelling fallback list at `:1697-1730`);
  * the Qwen crate's hard-coded `IM_END_TOKEN = 248_046`.
* `min_p` and `logit_bias` are refused by name (`server.rs:777`).

### 1.4 Images

* **The configs are barely read.** `preprocessor_config.json` is never read. `processor_config.json`
  is read only for Inkling's image token (`architecture.rs:1559-1625`).
* **What is hard-coded** (`sparkflash-vision/src/plan.rs` and `plan/inkling.rs`):
  * GLM's CLIP mean and std, patch 14, merge 2, temporal 2, and 16 to 8,000 tokens;
  * Inkling's `(x - 127.5) / 127.5`, its pad sample and 8,192 merged tokens;
  * Qwen's 65,536 pixels and 576 merged tokens;
  * DeepSeek V4.1's `Geometry::V41`.
* **The front ends.** There are three per-model API front ends: `glm_vision.rs`, `qwen_vision.rs`
  and `inkling_vision.rs`, 973 lines together. Each sits beside the shared `vision.rs`.
* **No audio path exists.** `StackKind::Audio` is only a variant. GLM refuses audio and video parts
  by name.

### 1.5 Drafters

The drafter is decided in code, in order:

* DSpark when the plan states a block size (`tp4_forward.rs:18875-18925`).
* For a stated stack, `StatedDraftState::open` (`stated_draft.rs:2046-2075`) tries, in turn:
  1. the profile's drafter directory: DFly2 (`Dfly2Glm`, named for a model), else DFlash 2;
  2. the checkpoint's DFlare;
  3. the stack's draft stage;
  4. GLM's MTP (`has_stated_mtp`).
* The Qwen crate's own family-keyed snapshot lookup.
* Dory's ring.

The scan only labels draft stacks (`scan_report.rs:1041`). The ledger's per-model strings
(`ledger.rs:181-414`) name what each model drafts with.

### 1.6 Weights

* **Converters.** There is one base converter (`sparkflash-device/src/converted.rs::convert_checkpoint`)
  and two others:
  * the Qwen crate's walk (`qwen4-exp/src/convert.rs`, the default for `qwen4_exp`);
  * the `Converter::Walk` writer (`convert.rs:408`). It writes a file no serve path reads.
  
  The CLI picks one through `Converter` (`arms.rs:110`, five variants), taken from the family
  registry. An unregistered family falls back to `Dense.conversion()`.
* **Classification is by name, not by layout role.** The base converter compares no family string,
  but `classify` (`resident.rs:419-626`) decides each tensor's group, placement and split. It is a
  hand-written match over 140 tensor names in DeepSeek's slot spelling, and families reach it
  through the layout's `slot =` rows.
  * The layout's stated split wins only for recurrent, relative-attention and block-residual
    tensors (`:909-923`).
  * DeepSeek's layout states `whole` for its sinks and scale planes, yet the converter cuts them by
    heads (`:924`).
* **Kernel facts keyed by group or name.**
  * The packed layouts (`arena.rs:105`): B12x tiling for the attention and shared-expert groups
    only (`b12x_group`, `:888`), and MXFP4 padding to 640 on a `.w2.weight` with a 288-byte row
    (`moe_padded_640_layout`, `:985`).
  * The padding is on by default. DeepSeek converts with `--no-pad-moe-640`, and the stated block
    refuses padded `w2` (`stated_block.rs:682`).
* **Paged tables are placed by name** (`engram.embed.*`, `ple.table.shard_*`). The layout's
  `role = "ple_table"` is not consulted.
* **Planners.** Five planners and two split translators remain:
  * `ArchitectureTensorPlan` (`sparkflash-ops/src/tensor_plan.rs`, 3,377 lines);
  * `ResidentPlan`;
  * the DeepSeek crate's `TensorPlan`;
  * the retired family planners, kept under `#[cfg(test)]`;
  * the Qwen walk.

  Split vocabulary is translated twice, at `converted.rs:406` and `tp4_resident.rs:1416`.
* **No hash check at load.** A rank file's header records `plan_hash`, but the load compares only
  rank and world. A stale converted file loads against a changed plan without a word.
* **The cache home.**
  * `converted_scope` hashes the absolute path with `std`'s `DefaultHasher` (`home.rs:109`), whose
    output Rust does not promise to keep across releases.
  * The test named for the pin, `the_scope_keeps_the_marker_the_nodes_already_hold`, compares
    `short_hash` with itself rather than with a written value. A toolchain that changed the hash
    would rename every converted home on the next convert, and the test would still pass.
  * Serve does not compute the home itself. It needs `SPARKFLASH_CONVERTED_DIR`, which the web
    console sets, or the Qwen crate's own variable.
* **Separate packers.** `pack-engram` (`sparkflash-engram/src/packer.rs`) compiles in DeepSeek's
  Engram geometry, and only the reference serve's `--engram-dir` reads its output.

### 1.7 The rules as tests

`sparkflash-ops/tests/one_stack.rs` holds these rules:

* no CUDA;
* no crate depends on another model's crate;
* the stack, scan and plan agree;
* the scan's vocabulary names no family (for `stack.rs` and `scan_report.rs` only);
* the CLI line ratchet (`CLI_SOURCE_LINE_LIMIT = 34_465`);
* vision towers;
* kernel names.

Doc 05 section 7's first two rules have no test: "No crate is named for a model" and "No
comparison against a family or `model_type` string outside the layout reader".

### 1.8 Defects the survey found

They are recorded here because the milestone's lines remove them. Each still needs a reproducer
before its fix lands, under rule 5.

1. **GLM's and Qwen3.8's tool calls on the base are not lifted.** `respond_device` wraps only
   Inkling (and Qwen4 in #104), so a GLM `<tool_call>` reply reaches the client as text. Confirm
   with one served tool turn per model (T1).
2. **A forced tool call on GLM or Inkling writes DeepSeek's DSML prefix** (T2).
3. **Inkling's own effort values are refused** by DeepSeek's effort scale (P5).
4. **GLM turns `medium` and `xhigh` into `max` without saying so** (P5).
5. **GLM or Inkling served without `--tp4-device` falls to the DeepSeek reference path**, with
   DeepSeek's tokenizer seam and DeepSeek's profile (S2).
6. **An FP8 Qwen3.8 checkpoint is detected and served under the NVFP4 descriptor and id.**
   `find_model_by_type("qwen4_exp")` returns the first match (S4).
7. **`SPARKFLASH_ON_BASE=1` is ignored when `--model` is given** (C1, then gone with the switch).
8. **The base never installs GLM's profile.** GLM serves on DeepSeek's profile plus the
   environment that `serve-four-node.sh` forwards (S3).
9. **The load does not compare a converted rank's plan hash** (W5).
10. **The converted-directory name rests on an unstable hash, and its pin test pins nothing** (W6).
11. **GLM's image slot held a quarter of an image.** The processor budgets merge cells
    (`max_image_tokens` 8000, one tower row each), and the device slot was 8000 / 4 rows, so a
    1080p image (2691 rows) wrote past it. Reproduced by `a_glm_slot_holds_the_widest_image`;
    fixed with the slot at the whole budget.
12. **GLM's, Qwen3.8's and Qwen3.6's image spans carried each delimiter twice.** The prompt wrote
    the open and close tokens and the front end wrapped the placeholder in another pair; the
    producers expand only the placeholder. Reproduced by `the_span_has_one_start_and_one_end`
    and the Qwen span test; the front ends now expect the delimiters.

## 2. Rules that bind

The rules of doc 08 section 2 and doc 09 section 2 hold. In addition:

1. **Nothing changes for the released DeepSeek.**
   * Its prompt ids are equal on the corpus (P4).
   * Its registered numerics reference reproduces bit for bit (`numerics.py check`).
   * Its tick trace is identical, and its speed holds on alternated rounds (doc 08 rule 1).
2. **No arithmetic moves.** Every registered numerics version of every model reproduces bit for bit
   at the end. A step that moves bits is not a milestone 6 step. It is reverted, or brought to the
   owner as its own numerics version.
3. **The producer's text is the truth for the prompt.**
   * For a release with a template, the truth is the producer's own render: `transformers`'
     `apply_chat_template`, then its tokenizer.
   * For a release whose prompt is code, it is that code's output (doc 05 decision 5: any machine
     holding the release may run its Python).
   * Today's codecs are not the truth. Where a codec and the producer disagree, the disagreement is
     listed. Section 6 Q4 decides what is served, and nothing flips silently.
4. **No model fact in Rust.** After the milestone, a model fact lives in exactly one of three
   places: the checkpoint, its layout, or its profile. That covers a token spelling, a token id, a
   family name, a drafter's name, an image geometry and a converter choice.
   * The layout states what the checkpoint does not.
   * The profile states measured departures from DeepSeek's defaults.
   * Dory is the one exception (doc 05 decision 6; Q2). It stays as it is, as section 7 states.
5. **Refuse by name.** Every request member, `generation_config.json` key, processor-config key,
   environment variable and profile key is applied or refused at boot or at the request. A refusal
   names the option and its replacement. The retired per-model switches join `REFUSED_ENV` with
   their shared replacements.
6. **One build, one construction.** One function builds every server.
   * The engine is chosen by what the layout states (the schedule) and what the operator asks for
     (device or host reference), never by a model.
   * The `AppState` options are applied once, in one place.
7. **Reuse.** The registry parsers are today's parsers, moved and named by format, not rewritten.
   The template's vision placeholders feed the existing `sparkflash-vision` plan. A new piece of
   code needs a reason that no existing one could grow an argument instead.

## 3. Proof

Most of this milestone is proved on the Mac and the laptop with no cluster window. Only the served
paths and speed need the four nodes.

* **The release text set.** Each release's text files, without weights, are copied once from the
  lead and the laptop into a local directory outside the tree, a few MB a release:
  * `config.json`;
  * the tokenizer files;
  * the template;
  * `generation_config.json`;
  * the processor configs.

  The offline gates below read that directory through one variable.
* **The prompt corpus.** A committed JSON corpus of conversations, about 60, covering:
  * system and developer messages;
  * multi-turn conversations;
  * tool declarations, single and parallel calls, and tool results out of order;
  * reasoning on and off, and every effort value each release names;
  * prefill continuation (`continue_final_message`);
  * image parts;
  * text that spells a control token;
  * the `close_thinking` re-render.

  Three captures are taken per release:
  * **today's codec ids**, from the current binary through a `sparkflash prompt` subcommand that
    prints ids (P4);
  * **the producer's ids**: `apply_chat_template` and the tokenizer for a template release, or the
    release's encoder for a code release, run on any machine that holds the text set and the
    release's Python;
  * **the new path's ids.**

  The gate requires new = producer on every conversation. The table of codec-against-producer
  differences goes to the owner (Q4).
* **The reply corpus.** Every tool call and reasoning block in the corpus, rendered by the
  producer, must parse back to the structured message it came from through the registry's parser
  (T1). This must hold streamed and buffered alike, which extends `tool-call-streaming-census.py`
  past DSML.
* **The image corpus.** About 12 images, chosen to cover:
  * tiny, odd-sized, very large and extreme aspect;
  * grayscale, alpha and palette.

  The gate requires each release's plan (cell counts, span length) and normalised pixel bytes to
  equal today's front end. Where today's differs from the producer's processor run on the same
  image, the difference is listed (V1).
* **Plan hashes.**
  * Every released model's `ResidentPlan::plan_hash` is pinned at worlds 1, 2 and 4 from header
    dumps (`scripts/dump_safetensors_headers.py`). That means DeepSeek, GLM, Inkling, Qwen3.8
    NVFP4, Qwen4 FP8 and the battery's dense checkpoint.
  * Pinned in unit tests on the Mac. Today only a cluster-window diff holds DeepSeek's plan, so the
    pins land first (W0).
  * Each W step keeps every hash.
  * One rank file per model is byte-compared on its node at the end.
* **The served battery,** in one window at the end (doc 08's lean-window lesson). Per model:
  * `served-gate.py all`;
  * `numerics.py check` against its registered reference;
  * the reply census on the device path;
  * load time and first token, which must be no slower;
  * DeepSeek's alternated speed rounds (rule 1).

  Dory runs its own gate on its crate.
* **The rules as tests** (S6): every rule of section 2 that can be stated as a test is added to
  `one_stack.rs` when it can first pass, and its allow-list only shrinks.

## 4. The work

Sizes are relative, S to XL. Lines P, T, G, V and W0 can start at once and are proved offline.
C runs beside them on the cluster. D, W and S follow.

### C. The carried moves (L; the cluster's line)

Serving cannot lose its model dispatch while a released model still serves from a crate.

* **C1. Qwen3.8 NVFP4 takes `Route::Base`.** This is doc 09 S1 and S3 to S5.
  * The device gate's bars are met (Qwen3.8 NVFP4's 97.43% drift accepted, D149; its 8192-row chunks, D152; m5qs27, m5qs34). What is left is the flip,
    lanes, fusion and rewind, the served gate, identity and registration, and the crate's 43
    outside references.
  * `SPARKFLASH_ON_BASE` is refused by name once it selects nothing (defect 7).
  * **C1a/C1b, recorded 2026-12-05.** Both Qwen profiles moved to `models/profiles/`, and
    Qwen3.8 NVFP4's carried chunk is the base's measured 8,192. The two Qwen3.8 releases are now
    told apart by the layout each matches, which names its release (`served_id`), where the
    family lookup used to take whichever came first. A flat text-only checkpoint matches the same
    layouts. Found on the way: since Qwen4's image tower moved to the device arm the base no longer refused Qwen3.8's tower, though no
    2,560-wide merger is built, so a staged vision cubin stopped the boot. The tower refusal now
    asks the catalogue.
  * **C1c, recorded 2026-12-05.** The flip: the NVFP4 arm states `Route::Base`, the base's
    converter at world 4 and a four-rank lane group, and the FP8 and Qwen3.6 releases keep their
    own crate rows. `runtime.on_base` is deleted and `SPARKFLASH_ON_BASE` refused by name. Readers
    with an architecture ask the release (`sparkflash_model::arm_for`), so the carried prefill,
    the converter, the sampling section and the dynamic profile cannot take the FP8 release's
    settings for the NVFP4 one. The release without a rank is refused by name. The web console's
    one-node pack is read from the registration. The numerics registry retires the crate's three
    entries and registers world 4 version 2, captured in the C1c window.
* **C2. The FP8 releases move to the base** (Q1: the owner's answer of 2026-12-04 replaces milestone 5's skip).
  * Qwen3.6 FP8 is on the laptop already. Qwen3.8 FP8 needs a download, which Q1 approves.
  * Their move reuses Qwen4's FP8 tile route (`StatedRoute::SoftmaxTiled`).
  * Qwen3.6 is a config branch of the same crate: plain residual, full attention, no PLE and no
    QSA. Its hyper part is the degenerate one-stream case, not a branch.
  * Each takes its own numerics version and drift bar, as doc 09 section 5 did.
  * **C0, recorded 2026-12-05.** Both FP8 skeletons open on the base's plan at worlds 1, 2 and 4
    with no refusal (`release_open_gate`, lead skeletons `qwen38-fp8` and `qwen36-fp8`). The crate
    captured both releases at world 4 in the C1c window, before either flip, as their anchors.
  * **C2a, recorded 2026-12-05.** The Qwen3.8 FP8 arm states `Route::Base`, the base's converter
    at world 4 and a four-rank lane group. `Converter::Qwen` and its branch are deleted. The
    crate keeps Qwen3.6 alone until C2b. The web console's one-rank converted pack is retired: the
    one-node offer is Qwen3.6 on the dynamic engine.
  * **C2b and C2c, recorded 2026-12-05.** Qwen3.6 FP8 states `Route::Base` at world 1 with a
    one-rank lane group, so no release serves from the Qwen crate. `Route::Pack`, the typed
    pack's serve and the dynamic route's qwen3_5_moe device branch are deleted; the dynamic path
    serves Dory and novel checkpoints only. Flags only the pack read are removed or refused by
    name (`--kv-budget-gib`, `--concurrency` and `--fuse-batch` off the dynamic path, `--synthetic`
    with another model, `SPARKFLASH_QWEN_CONVERTED_DIR`). The web console plans a release's world
    from its registration and launches every base plan through the group launcher with
    `SPARK_WORLD`, so its one-Spark Qwen3.6 offer is a base group of one.
  * **The Qwen crate's deletion, recorded 2026-12-05.** `sparkflash-model-qwen4-exp` is deleted:
    after C2b no release serves from it, so its arm's pool export (C5) serves no model. Its tiny
    documents are carried as configurations (`qwen38-tiny`, `qwen38-tiny-fp8` under the base's
    fixtures) and the base's layout writer writes their tensors, NVFP4 experts and the PLE hash
    tables included. A rank file in the crate's walk-ordered format is refused by name at
    `--inspect`, as Inkling's retired format is. The NOTICE attributions keep their entries,
    pointing at the files that survive.
* **C3. Dense takes `Route::Base`.** This is doc 09 section 6.1, steps 3 to 6:
  * the route at TP 1 and 4;
  * the parity suite on the device;
  * `sparkflash onboard` writing the derived layout;
  * the deletion.

  `SPARKFLASH_DENSE_DEVICE` is refused once the crate's host arm goes. The host reference stays
  reachable through S2.
  * **C3a, recorded 2026-12-05.** The dense arm states `Route::Base` and the base's converter
   . A checkpoint no arm names converts at world 1 (or the world the flag names) and
    serves as a device group when its derived layout registers, its parts' resident groups are
    described and its plan walks. Otherwise the host reference serves it, naming why.
    `SPARKFLASH_DENSE_DEVICE=1` requires the base and `=0` keeps the host reference. The dense
    walk's device group, its `dynamic` rank-file format and `--fuse-batch` are deleted.
    `Converter::Direct` names Dory, which reads safetensors.
    **Window C2j (2026-12-05):** the tied head (`tie_head`, the arena's `alias`) and a head stated
    to return BF16 logits taking the width-free head at 5120 got the AEON Qwen3.6-27B BF16 dense
    checkpoint to boot at TP 1 (369 projections packed, ready in 370 s), and its first step was
    refused because the tail had opened the fused head's screen over the width-free head. The tail
    now opens no screen over a width-free head (`rows_family::head_is_width_free`, one predicate
    for both), and asking for one there is refused at boot. The parity gate passed `acme_dense`
    and `acme_dense_gated` and stopped at `acme_moe`, a BF16 routed layer no route served: the
    token route serves it.
    **Window C2k (2026-12-05):** five fixtures passed (`acme_dense`, `acme_dense_gated`,
    `acme_moe_noaux_fp8`, `acme_dense_fp8`, `acme_hybrid`). Every other routed fixture failed at
    open in the release's own staging, not in a stated route: the release's FP8 shared-expert
    gather ran over a stated stack whose walk runs its own shared expert (it read a BF16 shared
    expert as FP8, or refused a 136-wide one as not whole 32-value blocks), and the routed bind
    claimed a scale plane for BF16 experts. The gather now runs for the release alone, and an
    unscaled expert format claims no scale. C3a booted past the head with its 369 projections
    packed beside the BF16 rows and was refused by the lane memory check (8 GiB left after setup
    on one rank against a 24 GiB lane budget); the refusal names its remedy, and the next window
    gives the 27B BF16 stack an 8 GiB lane budget at TP 1.
    **Window C2l (2026-12-05):** the release's staging no longer ran; six routed fixtures then
    failed in the stated walk. `acme_moe`, `_noaux` and `_softplus` state a BF16 stream, which
    the token route refused (it ran the f32 walk only); `acme_moe_sigmoid`'s 136-wide experts met
    the release's 32-value block rule; and `acme_moe_fp8` and `acme_hybrid_moe_fp8` sized their
    shared expert at a routed expert's width, not the stated `shared_expert_intermediate_size`.
    The token route gets held passes and the producer's weight rule on a BF16 stream,
    binds the block rule to the release's bodies, and sizes the shared expert from the
    architecture.
    The AEON Qwen3.6-27B BF16 checkpoint booted on the base at world 1 (503 s, 369 projections
    packed, 4.8 tok/s at c1) and answered a near-uniform distribution (top logprob -8.8 over
    248,320 ids): its `model_type` is the dense `qwen3_5`, which the zero-centred norm rule did
    not list, so every gain multiplied the stream by about zero. It also answered as
    `deepseek-ai/DeepSeek-V4.1-Flash` under DeepSeek's 1M window and numerics key. A later change adds the
    dense spelling to the rule and serves a checkpoint no family names under its own id and
    position window.
    **Window C2m (2026-12-05):** ten of eleven fixtures passed. The AEON checkpoint served under
    its own id and answered every known prompt (Paris, Au, 4), its lanes bit-equal together and
    alone, at 4.8 tok/s at c1 and 17.6 at c4. `acme_moe_fp8` parted at its first decode step
    with the host's token outside the base's top two (-3.569 and -3.584 nats, a flat step of a
    256-id vocabulary): the gate looked for a near tie between two candidates only. It now reads
    the base's top five and passes a parting only where the host's token is among them within
    the same margin of the base's choice.
  * **C3c, recorded 2026-12-05.** `sparkflash onboard <id> --emit` derives the layout from the
    checkpoint's safetensors headers alone (a local snapshot, `--config` beside its shards, or the
    Hub's headers; the tensor index answers names and specs and refuses bytes) and writes it as
    `<id>.toml` in the layout cache, or under `--into DIR`. The text is what serve derives from the
    opened shards, for every derived fixture. A file there is never overwritten; a checkpoint a
    shipped or cached layout describes needs none; no headers, or a part the derivation lacks, is
    refused by name. The dense crate's crate writer is no longer called.
  * **C-del's dense half and C5a, recorded 2026-12-05.** `sparkflash-model-dense` is deleted:
    nothing served from it after C3a, the base parity gate replaced its parity report (C3b) and
    `onboard --emit` its crate writer (C3c). The shared dense arm's device refusals and kernel
    lists in `sparkflash-ops` went with it; `scripts/onboard-gate.sh dense` runs the base parity
    gate. The moved releases take the base group's pool as Qwen4 does (D208): fork is refused by
    name, and the store's section name changes, so a state the crate arms recorded misses once.
    Their pool resume is proved in a cluster window.
* **C4. Inkling's open bar: not in this milestone.** The block-residual gate's entry accuracy is
  1.032e-5 against a 1e-5 bar (doc 09 section 9). The owner will revisit it later (Q8). Milestone 6
  neither fixes nor accepts it, and Inkling serves as it does today. Inkling's prefill ceiling is
  speed work, not this milestone's.
* **C5. The pool before the deletions.** #103 gave the dense and Qwen crates' arms state export for
  the KV pool. Their deletion must not take pool support from a served model, so C1's and C3's
  deletions wait for the shared `Keep` on the base, the owner's pick of 2026-12-04.
  * **C5b. The pool is global, recorded 2026-12-05 (D221).** The owner asked on 2026-12-05 that
    every serve use the pool. The base's `Keep` now carries an absorbed MLA block's latents,
    scales and pooled keys (GLM-5.3-Flash), a relative-attention block's caches, key tables and
    window rows (Inkling), and the MTP drafter's rows and its hidden at the point; nothing a
    served stack holds is refused any more but fork (since D258 a stack with no recurrent block
    and no stated drafter forks too). The parity gate's pool leg asks each fixture
    twice and requires the resumed answer to equal the cold one, and `onboard-gate.sh` refuses
    to apply without it.
  * **C5b's proof, recorded 2026-12-05 (windows c2n-c2p at e8f6b518 and 17a6e819).** Every
    derived fixture passes the parity gate with its pool leg. Each release served with its own
    drafter and the pool attached: a prompt asked cold, nine others asked to push its lane out,
    then asked again. Every second answer came from a lane resumed from the pool, with the same
    text:

    | Release (drafter) | Prompt ids | Cold TTFT | Pool TTFT |
    |---|---|---|---|
    | Qwen3.6 FP8, one rank (MTP) | 5,459 / 16,048 | 4.45 / 25.21 s | 0.39 / 0.69 s |
    | GLM-5.3-Flash, four ranks (MTP) | 5,117 / 15,192 | 3.11 / 9.01 s | 0.75 / 1.36 s |
    | Inkling-2-Small, four ranks (DFlare) | 5,628 / 16,730 | 2.97 / 9.17 s | 1.22 / 1.92 s |
    | Qwen3.8 NVFP4, four ranks (MTP) | 5,502 | 2.39 s | 0.93 s |

    No rank's digest differed, so the absorbed and MTP rows are the same bytes on every rank,
    as the global pool rule (D221) claims. GLM and Inkling did not boot under the default 24 GiB lane budget: the lead
    has 22 and 11 GiB left after their weights, and the budget check refuses by name. They ran
    at 16 and 8 GiB (`SPARKFLASH_LANE_MEMORY_MB`). Sizing the budget to the node (D222) retires the fixed default: the lanes
    take what the memory utilization (`--memory-utilization`, 0.95 by default) leaves after
    setup on the tightest node.
  * **The node-sized budget's proof, recorded 2026-12-05 (windows c2q and c2r at dac08bd7).** Every derived
    fixture passes the parity gate with its pool leg, each sizing its own lanes. GLM-5.3-Flash and
    Inkling-2-Small booted on four ranks with no budget named: the tightest node gave GLM's lanes
    15,042 MiB and Inkling's 7,986 MiB at the 0.95 default. Each passed the pool proof above, with
    the resumed answer equal to the cold one.
* **Done when:** no released model other than Dory serves from a crate; `sparkflash-model-qwen4-exp`
  and `sparkflash-model-dense` are deleted, with both FP8 releases moved (Q1); and the served gate
  passes for each moved release.

### P. The prompt comes from the checkpoint (L)

* **P1. A chat-template engine.**
  * **The engine.** It is `minijinja`. Its license is Apache-2.0, which `deny.toml` allows; the
    license is verified again at adoption, and the dependency joins `Cargo.toml`. With it come
    `minijinja-contrib`'s Python-compatible methods.
  * **The environment** is configured the way `transformers` compiles a template:
    * trimmed and left-stripped blocks;
    * loop controls;
    * `raise_exception`, `strftime_now` and `namespace`;
    * a `tojson` that matches `transformers`' own (`ensure_ascii=False`, `indent`, key order);
    * the `{% generation %}` tag, accepted and ignored.
  * **Sources, in order:**
    1. `chat_template.jinja`;
    2. `chat_template.json`;
    3. `tokenizer_config.json`'s `chat_template`, as a string or as named templates (`default`,
       `tool_use`).
  * **Variables:**
    * `messages`, `tools`, `documents` and `add_generation_prompt`;
    * the special-token strings from `tokenizer_config.json`;
    * the request's `chat_template_kwargs`, after P5's checks.
  * **Tokenizing.** The rendered string is tokenized the way the producer does it:
    `add_special_tokens=False`, with added tokens recognised. A release whose own encoder does
    otherwise is a dialect (P3).
  * **Proof:** the producer captures of the corpus, offline, for GLM, Inkling, Qwen3.8, Qwen3.6
    and two dense families that are neither ChatML nor GLM. One of those is a Llama-3-style
    template, which is refused today.
* **P2. `tokenizer_config.json` is read.** It supplies `add_bos_token`, the special-token strings
  and the template list. `/v1/completions` then adds a BOS where the tokenizer says to.
* **P3. Dialects, for releases whose prompt is code.**
  * A dialect is a Rust implementation of a release's encoder, named by its protocol and not by a
    model. The two today are DeepSeek's `encoding.py` (the DSML protocol) and Qwen4's segment
    protocol.
  * The layout names the dialect (`[prompt] dialect = "..."`), and the `Dialect` enum declared by
    the arm registry goes.
  * Each dialect is held by its release's encoder on the corpus, which extends DeepSeek's five
    golden cases.
  * **Precedence: a shipped template wins** (Q3, as read back to the owner). A dialect renders only
    for a checkpoint that ships no template. The boot line names the source.
    * One checkpoint has both today: the V4.1 fine-tune production serves ships a
      `chat_template.jinja` that an outside author wrote to imitate `encoding.py`.
    * Rule 1 still binds it: production switches to its template only if the template's ids
      equal `encoding.py`'s on the whole corpus. Any difference goes to the owner first.
* **P4. The equality gate and the switch.**
  * `sparkflash prompt --checkpoint DIR --corpus FILE [--legacy]` prints a corpus's ids. `--legacy`
    exists only until P6.
  * The gate compares the three captures of section 3. Where new = producer, and legacy = producer
    or the owner has ruled on every difference (Q4), the model switches to the new path.
  * DeepSeek's ids may not change on any conversation (rule 1).
  * **P4, recorded 2026-12-05.** The gate is `crates/sparkflash-api/tests/prompt_corpus.rs`: each
    release's template, as the server renders it, equals the producer's rendering on every corpus
    case (`SPARKFLASH_RELEASE_TEXTS`), and it passes on every release in the text set at d8cfd671.
    The planned three-way script (PT7) is not written: P6 removed the legacy capture, so new
    against producer is the whole gate, and DeepSeek's ids stay its encoder's (D179: the encoder the checkpoint ships).
* **P5. Request options become template variables, and are refused by name when the template does
  not read them.**
  * `reasoning::resolve` stops enforcing DeepSeek's scale for every model. The values a release
    accepts are stated in its layout's prompt section, and checked at load against the template
    text or the dialect.
  * An effort, thinking switch or `chat_template_kwargs` key that the template never reads is
    refused, naming the option. `minijinja`'s undeclared-variable set provides the template's
    variables at load.
  * This removes defects 3 and 4.
* **P6. The codecs go.** Once each model is switched these are deleted, with their hand-written
  tests:
  * `GlmCodec`, `QwenCodec`'s chat rendering and `InklingCodec` (`DoryCodec` stays with Dory,
    Q2);
  * the `sparkflash-api` heuristic fallback (`prompt.rs`);
  * the tokenizer-marker sniffing in `dynamic::codec`.

  `PromptCodec` stays as the interface the template engine and the dialects implement. Its
  token-level hooks (`close_thinking`, `opens_thinking`, `reply_markers`) take their ids from
  T1's reasoning delimiters.
  * **P6, recorded 2026-12-05 (D219: DeepSeek keeps its encoder by ignore_template).** `prompt_source::open` is the one way to a prompt: the
    shipped template, unless the layout states `ignore_template` with its reason; else the
    layout's dialect; else a refusal naming the files searched. `GlmCodec`, `InklingCodec`,
    `QwenCodec`'s chat render, the `[prompt] source` switch, `prompt --legacy`, the release
    table's `Dialect` and the marker sniffing in `dynamic::codec` are gone; `qwen4_prompt.rs` is
    `chatml_segments.rs`. DeepSeek states `ignore_template` (its template differs from
    `encoding.py` on 9 of 52 cases, Q3). `one_stack`'s `no_codec_spells_a_models_turn_markers`
    holds the tree to it. Left: the api's heuristic estimator (`prompt.rs`, P6b).
  * **P6b, recorded 2026-12-05.** The router has no prompt path of its own:
    `AppState::new(engine, codec)` takes the served `PromptCodec`, and every route sizes,
    renders and tokenizes through it. The estimator, `PromptSummary`, the placeholder
    normalisers and `EngineRequest.images` (unprepared parts, which only the estimator filled)
    are gone; `prompt.rs` is `image_carrier.rs`, the structural carrier scan alone.
    `MockCodec` (one id a byte) serves weight-free tests. `/v1/completions` finds an image by
    the vision codec's image token in the prompt as the tokenizer reads it, so a raw `<image>`
    tag is text, as the tokenizer makes it; the refusals name a missing vision tower rather
    than DeepSeek's tensor count.
* **P7. Unknown request members.**
  * Every member the schema does not read is refused by name, with one exception: the census
    table may mark a member as ignored, with a reason recorded per member. For example, `user` has
    no effect on output.
  * The table is built from what real clients send: the OpenAI and Anthropic SDKs, and the agents
    production serves.
  * The owner approved refusal on 2026-12-04 (Q6). The table lands with the switch, each
    ignored member with its reason.
* **Done when:** every release's prompt comes from its template or its layout-named dialect, held
  by its producer on the corpus; and nothing in the tree spells a model's prompt.

### T. Replies: one parser registry, on every path (M)

* **T1. Parsers named by format, chosen by what the template emits.**
  * **The registry** holds today's parsers, moved and renamed by format:
    * DSML (`tool_parser.rs`);
    * the XML call with `arg_key` (GLM's, in `glm.rs`);
    * the XML call with `function=` and `parameter=` (Qwen's, in `qwen.rs`);
    * the JSON invocation (Inkling's, in `inkling.rs`);
    * the `<tool_call>` block splitter (`tool_block.rs`);
    * the `</think>` channel;
    * the marker-token channels.
  * **Selection.** At load, the template (or dialect) renders one probe conversation holding a
    tool call and a reasoning block. The parser whose grammar parses the probe back to the same
    call is chosen.
    * If none parses it, the boot refuses by name.
    * If more than one does, the layout names the parser.
  * **Where it applies.** The same layer wraps the host and the device drivers, so `respond` and
    `respond_device` become one function. This removes defect 1.
* **T2. A forced call's prefix comes from the chosen parser.** Each format supplies its own prefix,
  and DSML's stays DeepSeek's (defect 2). Constrained decoding (`constrained.rs`) is unchanged.
* **T3. Reasoning delimiters as ids.** The chosen reasoning format states its open and close
  spellings, resolved to ids in the tokenizer. The device driver's own `</think>` split and P6's
  hooks read them.
* **Done when:** the reply corpus round-trips for every release on the host and the device paths,
  streamed and buffered.

### G. Generation defaults and stop ids come from the checkpoint (S)

* **G1. Stop ids.** They come from `generation_config.json` and the tokenizer.
  * The device path's hard-coded end-of-sentence spelling and its fallback list go.
  * The Qwen crate's `IM_END_TOKEN` goes with the crate.
* **G2. Sampling defaults.** The precedence is: the request, then `generation_config.json`, then
  DeepSeek's defaults (temperature 1.0, top_p 1.0). Doc 05 section 5.3 states this order.
  * This changes the defaults of GLM (top_p 0.95) and Qwen (top_p 0.95, top_k 20) for requests
    that name none. DeepSeek's official config states exactly today's defaults.
  * The served V4.1 fine-tune states none, so DeepSeek's defaults hold.
  * Dory keeps today's defaults (Q2), though its release states top_p 0.95.
  * The owner approved the change on 2026-12-04 (Q5).
* **G3. The thinking recipe becomes DeepSeek's data.** The model-card policy that forces top_p up
  to 0.95 in thinking mode moves from `resolve_sampling` into DeepSeek's profile. A model without
  the policy gets its own defaults in both modes.
* **G4. Unapplicable keys.** A key the sampler cannot apply, such as a non-identity `min_p` or
  `typical_p`, is either implemented or refused at boot by name (rule 5). `min_p` is a few lines in
  the sampler and is implemented. The request-level refusal of `min_p` then goes.
* **Done when:** no sampling default or stop id is spelled in Rust for a model.

### V. Image preprocessing from the processor config (M)

* **V1. One front end, read from the release.**
  * The release's processor config drives the `sparkflash-vision` plan: `preprocessor_config.json`,
    or `processor_config.json`'s image processor. That covers mean and std, rescale factor, patch,
    merge and temporal patch sizes, the pixel or token bounds, resample, RGB conversion and the
    image token.
  * DeepSeek V4.1 states none of these, so its `Geometry::V41` values move into its layout as data.
  * `glm_vision.rs`, `qwen_vision.rs` and `inkling_vision.rs` collapse into the shared `vision.rs`.
    Each image placeholder's spelling comes from the template's render of an image part.
  * **Proof:** the image corpus (section 3), equal to today's front end for each release, with any
    difference from the producer's processor listed.
  * **V1c, recorded 2026-12-05.** `sparkflash_vision::front_end::ImageFrontEnd` is the one front
    end, built from the resolved processor and the template's delimiters; the three
    per-family front ends are deleted and DeepSeek's codec is the same front end over its carried
    release. The corpus (`crates/sparkflash-api/tests/image_front_end.rs`) holds every plan,
    canvas, id list and span equal to the old front ends'; only the non-DeepSeek image keys move
    to the shared content key, a one-time cache miss. The span and refusal behaviour tests
    run once over every release.
  * **V1d, recorded 2026-12-05.** The device towers read the served front end
    (`ImageFrontEnd::served`) for their slot rows, the released tower's widest warm-up
    canvas and the canvas bound; the compiled kernel cell must equal the processor's, and GLM's
    SwiGLU clamp is the description's `swiglu_limit`. The canvas frame is 64 MiB, and a group
    whose widest canvas passes it is refused images at boot by name.
  * **V1f, recorded 2026-12-05 (D219: DeepSeek keeps its encoder by ignore_template).** The template path builds its front end from the
    template's own render of an image part (`TemplateCodec::image_part_ids`): the placeholder and
    delimiters are the ids it writes, and a processor that states other ones is refused at boot
    by name.
  * **V1e, recorded 2026-12-05.** Each tower's patch kernel reads a 771-entry bf16 sample
    table the front end builds from the release's description, so no kernel spells a mean, std,
    rescale or pad. No bit moves: every patchify entry old against new on the device, 31
    launches, every word equal (window c2s); GLM-5.3-Flash four images equal old against new, and
    Qwen4 four images equal to production (window c2t).
  * **c2s's defects, fixed in a6bed640.** The tower read the front end through a path that
    needs the tokenizer, so Inkling's tower served text only; `TowerSide` is the tokenizer-free
    part the tower reads. Qwen4's processor document names its remote-code class in `auto_map`,
    which the resolver refused; it is read as the writer's name.
  * **V1 done, 2026-12-05.** No image geometry, mean, std, fill or placeholder is spelled in Rust
    for a model: the token-budget plan takes every number from its caller, GLM's reference
    constants live with the tests, and `one_stack` holds it (the rules below).
  * **V1's proof: the producer listing (D225: transparency composited onto white).** `scripts/image-producer-diff.py` runs each
    producer's own processor on the corpus the dump test writes and compares the patch input,
    bf16 bit for bit. Inkling: identical on every image but a 16-bit PNG and two JPEGs. GLM and
    Qwen4: every transparent image differed, because the layouts dropped alpha where
    transformers composites onto white; the layouts now blend onto white, and every such image
    is identical. Listed and kept: Pillow 13 clips 16-bit samples where the engine rounds
    `v / 257`; JPEG decoding parts by at most 0.06; Qwen4 plans at most 576 merged tokens an image
    (the engine's limit) where its producer allows more.
  * **Inkling's image answers, 2026-12-05.** On the four c2t images Inkling answered
    wrongly ("red, white, red" for two halves), on production's pre-m6 build too (window c2w).
    `inkling_vision_golden` proves the device tower and projector against transformers' vision
    model (cos 0.9988-0.9999 on five images, within the bf16 reference's own distance from f32).
    The fault was the order: the producer norms the embedded ids and then scatters the image rows
    in, and the base normed the image rows with them. Layer 0 now writes the image runs after its
    norm, and Inkling answers all four images right (window c2x).
* **V2. Unsupported media.** Video and audio stay refused by name for every release. Audio is
  refused from the stack kind; nothing in the tree serves it.
  * **V2, recorded 2026-12-05.** The router refuses a video or audio content part by its
    type and JSON path for every release (chat, Responses and Anthropic shapes), before a codec
    renders the prompt; `SPARKFLASH_IGNORE_UNAPPLIED_OPTIONS=1` removes the parts instead. No
    layout states an audio stack, so the part type is the whole test.
* **The image rules as tests, recorded 2026-12-05.** `one_stack` refuses a model's image
  geometry, normalisation or placeholder in the served part of the image path
  (`no_image_geometry_or_normalisation_in_rust`), a vision module named for a family
  (`no_family_named_vision_modules`), and a layout with a vision stack but no `[image]` section
  (`every_vision_layout_has_an_image_section`).
* **Done when:** no image geometry, mean or std is spelled in Rust for a model.

### D. Draft heads are found by kind, and the profile picks (M)

* **D1. The scan lists draft stacks.** It lists:
  * a checkpoint's own stacks: MTP layers, the DSpark stage and DFlare's `mtp.safetensors`;
  * drafter checkpoints in the HF cache whose config names a drafter architecture
    (`DFlash2DraftModel`, the DFly2 and DSpark kinds) and whose widths and target layers fit the
    target.

  The kind comes from the drafter's own config, never from the target's family.
* **D2. The profile picks among what the scan found.**
  * `speculation.drafter` names a kind or a path. The search order in `StatedDraftState::open`
    becomes that choice plus a stated default.
  * The Qwen crate's family-keyed snapshot lookup goes.
  * `Dfly2Glm` is renamed by what it is.
  * The ledger's per-model strings read the description.
* **D3. Proof.** For each release that drafts today, drafted turns equal plain turns and acceptance
  equals today's, with the same drafter chosen. Dory's loop-1 drafting stays in its crate (Q2).
* **Done when:** no drafter is named in Rust for a model, and the boot line says which drafter was
  attached and why.
* **Taken (D210: a drafter is found by what it is).** `sparkflash_model::drafters::pick` reads `speculation.drafter` as a kind word,
  a directory or a cached hub id; the class strings live in `models/drafters/*.toml`, and the
  parsers check a document with `drafters::require`. Unset, the checkpoint's own stack drafts in
  today's order (DSpark; DFlare, then the draft stage or MTP layer). The ranks gather the pick's
  fingerprint before any drafter loads. Rank 0 prints `sparkflash serve: drafter <kind> (...),
  <why>`, and the ledger's drafting row names the kind. The scan's listing is the refusal: a kind
  with no fitting drafter lists every one the cache holds of that kind and why it does not fit.
  `drafter_order` was not added (one value covers every launch). The Qwen crate's lookup went
  with the crate, so the spec's D2c is void; a model profile's `[speculation]` reaches the base
  with S3, and until then a launch names Qwen3.8's DFlash 2 by kind.

### W. Weights follow the description (L)

* **W0. Pins first.** The plan hashes of section 3 become unit tests before any W step changes
  code.
* **W1. One converter.**
  * The `Converter` enum and `Arm::conversion` go, along with the Qwen crate's walk converter (with
    C1) and the `Converter::Walk` writer, whose files nothing reads.
  * Dense converts through the base converter, with its derived layout registered in `convert` as
    it is in `serve`.
  * A checkpoint the base cannot plan is refused by name, with its first missing part.
  * Dory, which serves from its checkpoint, is refused by `convert` with that reason. Nothing
    reads the file the `Walk` writer makes for it today, so nothing Dory serves changes.
* **W2. Roles, not names.**
  * Each tensor's group, placement and split come from the role and split its layout states.
    `classify`'s 140 names become the layout rows they already map to.
  * Where a layout states what the converter does not do, such as DeepSeek's sinks and scale
    planes, the layout is corrected to the plan the files hold, so the hashes stay put.
  * Paged tables are placed by role (`engram_table`, `ple_table`).
  * The two split translators become one.
* **W3. Packed layouts are what a body reads.**
  * B12x tiling is chosen because the planned body reads B12x tiles, which the kernel catalogue
    states, and not because of a group.
  * The 640 padding is checked against every serve path. If no served body reads it, the layout,
    `--no-pad-moe-640` and the web console's branch go. If one does, that body states it.
* **W4. One planner.** The layout's plan is the plan.
  * `ResidentPlan` reads its rows.
  * The DeepSeek crate's `TensorPlan` and the `#[cfg(test)]` family planners go, along with the
    Qwen walk (C1).
  * `pack-engram`'s compiled geometry comes from the description, or the packer goes with the
    reference serve's `--engram-dir` (S2).
* **W5. The load checks the plan.** A rank file whose `plan_hash` differs from the plan this build
  makes is refused by name, with "reconvert, or serve from the checkpoint" (defect 9).
* **W6. A stable home.**
  * First, the test writes down the marker today's build gives for its placeholder path, and the
    marker of each converted home on the nodes, as literals.
  * Then `short_hash` keeps those values on an explicit SipHash-1-3 with zero keys (the
    `siphasher` crate). It hashes the same bytes `str::hash` feeds today: the string, then `0xff`.
    No converted directory on any node is renamed (defect 10).
  * Serve resolves the converted home from the checkpoint, as `convert` does. `SPARKFLASH_CONVERTED_DIR`
    stays as an override, and the Qwen crate's variable goes with the crate.
* **Done when:** every pinned plan hash holds; one rank file per model is byte-identical on its
  node; load time is no slower; and `convert` dispatches on nothing.
* **W0c, recorded 2026-12-05.** `convert --inspect` ran against every rank file in the four nodes'
  converted homes. Each home's plan hash and layout digest equal its world-4 pin: DeepSeek (the
  release and a fine-tune, 95,818 tensors, 344 B12x), GLM-5.3-Flash (75,761), Inkling-2
  (a fine-tune's home, 136,164) and Qwen4 (63,900). None holds a 640-padded MoE, so W3a's
  retirement leaves every deployed file loadable. One older Inkling-2 home is in the retired
  plan-ordered format; `--inspect` names it as retired, and it is reconverted before it serves
  again. So W5's refusal touches no file that serves today.
* **W2 and W3b, recorded 2026-12-05.** The plan reads each tensor's class from its layout row
  and refuses a tensor no row states; a weight's stored scale companions take its
  row. W3b's B12x choice already follows a row statement once the group is the row's: the group
  is what tells an MTP stage's tiled projections from its stored heads, which share a part
 .
* **W4a, recorded 2026-12-05.** The `#[cfg(test)]` family planners (about 1,550 lines of
  `tensor_plan.rs`) and their two equivalence tests are gone; the layouts are the plan. The Qwen
  walk goes with its crate (C).

### S. One server construction (L; last)

* **S1. The deployment.**
  * The scan builds one value from the checkpoint: the layout, the description, the profile, the
    prompt source, the parsers, the generation defaults, the image front end, the drafter, the
    world and the served id.
  * One function builds the server from it. The three `AppState` builders and two funnels become
    one, and the drift of section 1.1 goes with them.
  * **S1a, recorded 2026-12-06.** `served_state` builds the app state for the seam path, the host
    twin and the device group alike: the device group gained the settings and the debug
    keep-alive, and the twin clamps its card to the output ceiling. A `--tp4-device` group refuses
    the recorded device-token flags, which only the twin replays. `tp4_serve_tests` holds one
    `AppState::new(` in the serve module.
  * **S1b and S1c, recorded 2026-12-06.** `serve/deployment.rs` scans once: `--model ID`
    finds its hub snapshot and routes as `--checkpoint` on it does, and the walk (synthetic, the
    base's lanes, the release's own crate, or the generic host backend) is what every flag check
    and `run`'s one dispatch read. The layout states the recurrence schedule (only Dory's), so
    the serve path compares no family name to reach Dory's crate. The scan lives in the CLI
    because a derived layout needs `sparkflash-ops`. Still to come with S2 and S4: the scan's
    prompt, parsers, generation defaults, image front end, drafter and served id, which today
    are read where each path opens.
* **S2. The engine is a stated schedule and an operator choice.**
  * The engine is the base's lanes. The operator chooses the device or the host reference.
  * Dory keeps its own serve path (Q2). The one dispatch left is a single check, in one place,
    that hands Dory's family to its crate unchanged. S6 allow-lists that check.
  * `Route` goes, along with `ARMS`, `MODELS`, `ARM_LEDGERS`, `TYPED_PACKS`, the `Pack` struct and
    the three engine vocabularies.
  * The host reference opens only for a description its host walk opens. Otherwise it is refused
    by name, so GLM no longer falls onto DeepSeek's reference path (defect 5).
  * **S2b, recorded 2026-12-06.** The ledgers are files (`models/ledgers/*.toml`) that layouts
    name (`ledger = "<stem>"`, default `dense`); `ARM_LEDGERS` is gone. A layout states the rest
    of what `Route`, `Converter`, `Tokenizer` and `GroupDefaults` said: `host_reference = true`
    (only DeepSeek's) says the base's host reference opens the description, and `[release] world`
    is the conversion's default world. The serve walk reads the release (`find_model_for`, the matched layout's
    refusal) and its layout; `serve/pack.rs` and `Pack` are gone, and the dynamic path holds the
    host driver it used. A `--tp4-rank` group without `--tp4-device` on a layout that states no
    host reference is refused by name (defect 5). `sparkflash convert` dispatches on the layout:
    the recurrence schedule has nothing to convert, every other release converts at its world. A
    profile asking tensor-core decode of a ledger whose row states it off is refused by
    `ArmLedger::refuse_profile`, which replaces `arms::check_profile`. The window a group serves
    is its release's, else the checkpoint's `max_position_embeddings`. `ARMS`, `MODELS`, the
    `Arm` trait's console methods and the engine selectors go with S5, when the console reads
    the scan.
* **S3. Profiles are named by the layout.** Each profile holds only measured departures from
  DeepSeek's defaults (the 2026-11-02 rule), and every section of the named profile is installed.
  * **Before that switch:** each carried profile is audited against what the base serves today.
    A value that differs is either dropped or measured. GLM's `glm53_flash.toml` is the first
    (defect 8). This is why `CARRIED_PREFILL_FAMILIES` exists, and it goes after the audit.
  * **S3a, recorded 2026-12-06 (D228: a profile states only what the serve applies).** `tests/profile_audit.rs` lists, per profile, every key
    the device serve did not apply before S3b (the default, plus the carried `[prefill]` of
    Inkling, Qwen4 FP8 and Qwen3.8 NVFP4, drafting on, and `[sampling]`). Every such key was
    dropped except Inkling's lane budget and drafter window, the owner's 1M defaults (D153),
    which are neutral fields. Among the dropped: GLM's one lane, MTP depth 3 and a crate-era
    `row_ms`; Inkling's `decode.tensor_cores = false`, four lanes and sequence switches; every
    depth (Qwen4's equalled its stage default, DFlash 2 reads none); `attention.selected_tokens`,
    which nothing reads; and restated defaults. Each stated context equals its release's window.
  * The profiles inside crates move to `models/profiles/`.
  * **S3b, 2026-12-06.** Each shipped layout names its profile (`profile = "<stem>"`); an unknown
    stem is refused at parse. `sparkflash_model::profiles` compiles every carried profile in
    (Dory's still read from its crate) and is the one installer. The deployment carries the
    stem, and the device group, the host TP4 arm, the reference engine and the dynamic path each
    install it whole through `Deployment::install_profile`, the environment applied last. A
    checkpoint without `config.json` serves the reference profile; a derived layout serves the
    default. Qwen3.8 FP8 gets its own `qwen38_flash_next_fp8.toml` rather than sharing the NVFP4
    release's chunk, which was never measured on FP8. `CARRIED_PREFILL_ARMS`,
    `install_carried_prefill`, `load_deepseek_profile`, `DEEPSEEK_PROFILE_TOML` and
    `profile_toml_for` are gone; the device sampling reads the installed profile, and each arm's
    `profile_toml` answers from the same table until S2b. An environment override the profile
    refuses now stops the serve when it parses its arguments; before, a read of the uninstalled
    profile dropped it.
  * **S3c, 2026-12-06.** Every per-model `ENV_OVERRIDES` alias is refused by name with its
    shared key (the last eight Qwen names; `SPARKFLASH_PREFILL_MMA`, `_MTP_FOLD`, `_PROBE` and
    `_TRACE` are new shared names), and a name under a deleted crate's prefix that no table lists
    is refused as unread. `SPARKFLASH_DENSE_WEIGHTS` is renamed `SPARKFLASH_WEIGHT_FORM`.
    `serve-four-node.sh` runs `sparkflash check-env` before it starts a rank and forwards no
    per-model prefix (`tests/arms.rs` pins both). The numerics recaptures S3b asks for (DeepSeek's
    profile path, GLM, Inkling) run in S4's window, under S4's key.
* **S4. Served ids come from the checkpoint.**
  * The id is the checkpoint's hub id, unless the operator names one (`--served-model-name`, or the
    console's config).
  * Production's launch configuration states its current id, so no client sees a change.
  * The numerics registry keys on the description's fingerprint and the id the operator serves.
  * The registry ids, the Qwen crate's identity tables and the API's `MODEL_ID` constants go
    (defect 6).
  * **S4a, 2026-12-06 (D231: the served id is the checkpoint's hub id).** Each shipped layout states its release (`[release]`: id, console
    selector, family, label, window, output ceiling, vision, reasoning effort); `MODELS` is built
    from them, the per-model descriptor constructors and vocab constants are gone, a catalogue
    card states no vocabulary, and a family or `model_type` names a release only when one release
    has it (`qwen4_exp` names neither Qwen3.8 release).
  * **S4b, 2026-12-06 (D231).** The deployment carries the served id: `--served-model-name`, else
    the checkpoint's hub id, else its directory's name. `--model` beside `--checkpoint` is refused
    by name. `served_descriptor` is the one card builder (`reference_descriptor`,
    `novel_descriptor` and `family_of_checkpoint` are gone). Both launchers refuse
    `SPARKFLASH_MODEL` and pass `SPARKFLASH_SERVED_MODEL_NAME`; the console states `model.id`.
  * **S4c, 2026-12-06 (D232).** The registry key gains the description's fingerprint
    (`Layout::description_fingerprint`); every `[[config]]` row states its release's, pinned by
    `tests/registry_descriptions.rs`, and `numerics.py` reports, looks up and guards it.
  * **S4d, 2026-12-06.** The API's `MODEL_ID`, `MODEL_CONTEXT_TOKENS` and
    `MODEL_MAX_OUTPUT_TOKENS` go, with the V4.1 wrappers that read them (`max_seq_len()`,
    `parse_max_seq_len`, and the router's ceiling-free `resolve_max_tokens`). Every driver answers
    under the card's id, and the router stamps the served id and window onto the cluster
    statistics (`AppState::cluster_stats`), so an engine never states what it is called or how
    long a sequence it serves.
  * **S4e, 2026-12-06: the recapture windows (s4w to s4z).** Each release was served at m6's head
    under the final key (description fingerprint, served id) and compared against production's
    `bin10`:
    * Qwen4 and the Inkling fine-tune are bit-equal to `bin10`.
    * DeepSeek differs only by its shipped encoder's effort line (D179).
    * GLM is not version 5 on either build. Two bisected changes moved it: `27ca11ea` (the tiled
      BF16 MMA GEMV) and `214a56bc` (a recurrent lane's one-forward prompts). It is registered
      as version 6 (D234; [report](../numerics/glm53/v6-tc-gemv.md)).
    * Qwen4 has no registry row yet, and the DeepSeek tokenizer default is still a model name in
      the build. Both are on S7's list.
    * S7: the device serve reads every checkpoint's own tokenizer first, DeepSeek's
      included; the staged file is the fallback. DeepSeek's checkpoints ship the staged bytes.
    * The official DeepSeek and Inkling checkpoints are no longer in the cluster's cache.
      `bin10` serves the fine-tunes under the official ids. Whether to fetch the originals again
      for their registered rows is the owner's call.
* **S5. The console asks the scan.**
  * The model list, the fit, the launch command and the solo defaults come from the scan of the HF
    cache and the deployment of S1.
  * `MODEL_PROFILES`, `is_qwen`, `is_glm`, `SoloDefaults`, `fit.rs`'s Qwen corrections,
    `SUPPORTED_MODEL_TYPES` and `app.js`'s `wasQwen` go.
  * **S5a, 2026-12-06.** The console's facts come from `layout::Serving`: the release a
    shipped layout states, its world, its schedule, its profile and its ledger. A checkpoint
    serves as the release its own `config.json` selects (explicit directory, else cache
    snapshot), and a release id not downloaded yet as itself. Derived from it: the world, a lane
    group (`Serving::lanes`), conversion and cubins (every schedule but the recurrence), the
    conversion manifest (every converting release, GLM's exception gone), the window, and
    drafting by default (the layout's profile). `model.weights` and `engine.kind` are retired and
    refused by name; `engine.device = false` is how a checkpoint no release describes runs on the
    CPU host reference, and it is refused for a release whose layout runs lanes. The browser
    lists one entry a release, the fit reads documents with the shared parser alone (the
    console's Qwen producer corrections are gone), the solo offer is the first lane release of
    world one, the launch always passes `SPARKFLASH_CONTEXT`, and `app.js` shows the release a
    checkpoint serves as instead of two disabled selectors.
  * **S5b, 2026-12-06.** `ARMS`, the `Arm` trait, its engine selectors, `Deployment`,
    `Source`, `arm_for*`, `crate_for` and `numerics_status` are gone. `sparkflash arms --list`
    prints a row a release and the derived row; `--crate` (which `onboard-gate.sh` reads) matches
    a layout id, served id, weight selector or crate name; `sparkflash onboard` names the release
    a checkpoint serves as; `GROUP_LANES` lives in the layout module. `MODELS` stays until S6,
    which `Serving::of_release` and the registry's lookups still read.
* **S6. The rules as tests,** in `one_stack.rs`:
  * no crate named for a model, with an allow-list of Dory's crate (Q2) and the base's crates
    until N;
  * no family or `model_type` comparison outside the layout reader, with an empty allow-list
    except Dory's crate and S2's one check that hands Dory to it;
  * no `Route`, `TYPED_PACKS`, `ARMS` or `MODELS` symbol;
  * no per-model environment name outside `REFUSED_ENV`;
  * no hard-coded token spelling or id outside a dialect;
  * every request member is in the census table.

  The CLI line ratchet falls to what is left.
  * **S6, 2026-12-06.** Five of the six rules are tests in `one_stack.rs`. Each scans served
    Rust (no `tests/`, no test module, no `//` line) and holds a per-file count that only shrinks.
    To pass them, `MODELS` and the per-release constants are gone: cards come from the layouts,
    and Dory's crate spells its own id. The ledger and profile lists come from the build script,
    the zero-centred norm families from `models/families.toml`, and the looped stack from its
    document. The reasoning markers are stated once. The census waits on the deferred production
    capture. The CLI gate is 32,981. Kernel image and attention-kind names, and the
    `x_deepseek_spark_stats` member, wait for N and the census.
* **Done when:** a checkpoint goes from a path or hub id to a served endpoint through one
  construction; and no table, enum or string in Rust names a model, except Dory's crate and the
  one check that reaches it (Q2).

### N. The base's own name (S to M; last, by the owner's timing)

The rule "no crate is named for a model" covers the base too. `sparkflash-deepseek-forward`
(98,137 lines), `sparkflash-model-deepseek-v41` (43,595) and the `sparkflash-engine` facade are
named for DeepSeek.

* By the end of P, W and S, DeepSeek's crate holds no serving or conversion dispatch:
  * its prompt encoder is a dialect (P3);
  * its `TensorPlan` is gone (W4);
  * its host reference joins the shared host references in `sparkflash-weights`, as GLM's did in
    milestone 4.
* What remains is the base and DeepSeek's own config reader. The rename is mechanical, but it
  conflicts with every open branch. The owner has no preference on timing (Q7), so it is this
  milestone's last commit, made when no other branch is open against the renamed crates.
* **N, 2026-12-06.** `sparkflash-deepseek-forward` is `sparkflash-forward`. The model
  crate `sparkflash-model-deepseek-v41` folds into `sparkflash-engine`, the facade that only
  re-exported it, so every `sparkflash_engine::` path still resolves and one crate goes. The crate
  rule in `one_stack.rs` allows Dory's crate alone. The Qwen4 branch, the one branch open against
  the renamed crates, is contained in milestone 6 and rebases over the moves. DeepSeek's host
  reference stays in the engine crate beside its config reader, its encoder a dialect there;
  moving it into `sparkflash-weights` is a move with no rule behind it, so it is left. Milestone
  records (docs/engine/0x, the decisions log, numerics reports) keep the names they were written
  with.

## 5. Order and windows

1. **Offline, from the start, in parallel:** W0's pins; P1, P2 and the corpus captures; T1's
   registry and probe; G1 and G4; V1's corpus. The proof needs no device. The laptop may run what
   needs CUDA at one rank.
2. **On the cluster, from the start:** C1, then C3. C2 starts with Qwen3.8 FP8's download (Qwen3.6
   FP8 is on the laptop now). C5 gates the two deletions.
3. **After their gates:** P3 to P6, T2 and T3, G2 and G3, D, and W1 to W6. Each model's switch
   lands with its corpus gate. DeepSeek switches last on the prompt side, at equal ids.
4. **Last:** S1 to S6, once no released model other than Dory serves from a crate. Then N.
5. **The end battery.** One window runs section 3's served battery for every model. One speed run
   holds rule 1, and nothing in this milestone is meant to move bits. Dry-run it on the Mac first
   (efficient windows).
   * **S7, 2026-12-06: windows s7 and s7b, build `2669e65b` (binary `d0c9efc7`).** Each release
     was booted fresh on 8011 with no KV pool and drafting off. It got its numerics, the known
     answers, `served-gate.py all` and decode at 1 and 4. Production (Qwen4 on 8000) was stopped
     by PID and restored after each window (readyz 200).
     * **Numerics.** GLM version 6, Qwen3.8 NVFP4 version 2, Qwen3.8 FP8 version 1 and Qwen3.6
       FP8 version 1 pass `numerics.py check` under their hub ids. s7 served the three Qwen
       releases under their snapshot names, so their checks found no row; s7b reran them under
       their ids.
     * **The fine-tunes.** The cluster holds DeepSeek's and Inkling's fine-tunes, not the
       official checkpoints their rows were captured on (S4e). Each is bit-equal to its S4
       recapture at m6: DeepSeek's text `d60c0eff…`, Inkling's logprobs `466f4ba5…`.
     * **Qwen4.** Two free captures are bit-identical (`b22d4c59…`) and equal to production's
       `bin10`. It is registered uncaptured (D239): a first reference needs the floor's producer
       comparison, and Qwen4's transformers class is not on the cluster.
     * **Known answers.** 3 of 3 on every release but DeepSeek's fine-tune, which continues "The
       capital of France is" with soup. The m6 note blamed the fine-tune; it was wrong. The
       device departed from the release's arithmetic in five places, and restoring the released boundaries (D254) brings them back.
       After that the no-BOS France prompt still misses, because that prompt sits on a knife
       edge: the reference itself, with noise the size of the device's remaining local error,
       answers blanks on 2 of 16 seeds and something other than " Paris" on 4 (D254: DeepSeek's five released BF16/fp8 boundaries).
     * **The gates.** Lanes, sampled lanes and interleave pass on every release but DeepSeek.
       DeepSeek fails lanes and interleave where a resumed prefix gives different greedy text
       from a cold one, NUMERICS.md section 7's open item. Turns fail on every release, as they
       did before this milestone (doc 09): a continued turn's template render diverges from the
       first turn's before the lane's checkpoint.
     * **Speed (rule 1).** DeepSeek alternated `bin10` and m6, two rounds each, 256 tokens. At
       one stream, `bin10` decoded 47.6 tok/s and m6 47.4 (each request: 47.15-47.82 against
       46.96-47.68). At eight streams, each ran 23.7-24.3 tok/s on both builds. Boot to ready
       took 56-59 s on both builds.

The CLI's serve path has one owner at a time for S. The lines touch the same files, so S starts
only after P, T and D have merged.

## 6. Decisions for the owner

The owner answered on 2026-12-04, recorded as D171-D178. Q3 (D173) is recorded as read back to the
owner, to be confirmed. Q4 is open, restated in plainer words.

* **Q1. The Qwen FP8 releases: move both** (C2; D171). The owner's answer ("Yes, move both") replaces
  milestone 5's skip. Qwen3.8 FP8 and Qwen3.6 FP8 move to the base, Qwen3.8 FP8's download is approved, and the
  Qwen crate is deleted once they and Qwen3.8 NVFP4 serve from the base.
* **Q2. Dory: leave it as it is** (D172: Dory stays as it is; the owner: "Dory is very different. Leave it as is for now").
  Dory keeps its crate, its serve path, its prompt codec, its sampling defaults and its drafting.
  Section 7 lists what that means for each line.
* **Q3. Which prompt source wins when a checkpoint ships a template** (P3; D173). *Read back, to be
  confirmed.*
  * The owner's answer: "If the layout ships a template, use it." A layout (`models/layouts/`)
    carries no template, so this is read as: wherever a checkpoint ships a chat template, the
    template builds the prompt, and a dialect is used only where none ships.
  * It matters for one checkpoint today: the V4.1 fine-tune production serves, which ships a
    `chat_template.jinja` written by an outside author to imitate DeepSeek's `encoding.py`.
    Today that checkpoint's prompt comes from our Rust copy of `encoding.py`.
  * Under this reading it switches to its template only if the template's ids equal today's on
    the whole corpus (rule 1). Any difference goes to the owner first.
* **Q4. Prompts that change when a model switches to its own template** (before each model's
  switch). *Open, restated.*
  * Today our hand-written Rust builds GLM's, Qwen's and Inkling's prompts. In a few places it
    builds a different prompt from the one the model's own template builds. For example:
    * it turns a `developer` message into a `system` message;
    * GLM turns an effort of `medium` or `xhigh` into `max`;
    * GLM sorts the keys of tool arguments, and does not reorder tool results the way its
      template does.
  * When a model switches to its template, those prompts become the template's version.
  * The question: switch to the template's version, with the full list of what changes for each
    model shown to the owner before that model switches? Or keep today's prompts exactly, which
    keeps the hand-written code wherever it differs?
  * *Recommended:* switch, with the list first. The template's prompt is the one the model was
    trained to read. Keeping today's prompts would keep the codecs, so P6 could not finish.
  * The KV pool misses once on prompts that change. It cannot serve a wrong page.
* **Q5. Sampling defaults from `generation_config.json`: yes** (G2; D174). GLM and Qwen take their
  releases' top_p (0.95), and Qwen its top_k (20), on requests that name none. DeepSeek is
  unchanged, and Dory keeps today's defaults (Q2).
* **Q6. Unknown request members: refuse by name** (P7; D175), except the census table's ignored members,
  each with its reason.
* **Q7. Renaming the base's crates** (N; D176). The owner has no preference, so the rename is this
  milestone's last commit, made when no other branch is open against the renamed crates.
* **Q8. Inkling's block-residual entry bar** (C4; D177). The owner will revisit it later. It is not in
  this milestone.
* **Q9. `minijinja` as a dependency: yes** (P1; D178: minijinja is the template engine). Its license is checked again when it is added, and
  it gets an entry in `NOTICE` if the attribution rule asks for one.

## 7. Out of scope

* New releases, and milestone 7's demonstration. Its candidates are already on the lead:
  dense-style and hybrid releases that the scan can read. The owner picks one at milestone 7.
* Speed work beyond "no slower", including Inkling's prefill ceiling and Qwen4's open levers.
* Video and audio, which stay refused by name.
* Qwen3.8's vision tower, which was never served.
* Moving the base onto the runtime's tick engine. It stays open, per the 2026-12-04 KV pool pick.
* Making a converted directory self-sufficient. Serve still reads the config, the headers, the
  tokenizer, the vision tower and the paged tables from the checkpoint.
* Inkling's block-residual entry bar, which the owner will revisit later (Q8, C4).
* **Dory, as a whole** (Q2; doc 05 decision 6). Dory stays as it is:
  * its crate, its ring schedule and its arithmetic;
  * its serve path, reached by S2's one check;
  * `DoryCodec` and its prompt code (P6), its reply handling (T), and its sampling defaults (G2);
  * its loop-1 drafting (D);
  * its own gate (section 3).

  Where a line changes shared code that Dory passes through, Dory's path keeps today's behaviour,
  and its gate proves it. The one change Dory sees is that `convert` refuses it (W1), since
  nothing reads the file the `Walk` writer makes for it.

## 8. Stopping

As doc 08 section 7, with one addition:

* A step that cannot be made free for the released DeepSeek is reverted, measured and brought to
  the owner.
* **The addition:** a step that moves any model's bits is not this milestone's step. It is reverted,
  or brought to the owner as its own numerics version.
* A served prompt that would change is brought to the owner before the switch (Q4), never after.
  The default changes Q5 approved are announced in the switch's notes.
