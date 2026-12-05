# Layout files

A layout states the wiring a checkpoint's `config.json` does not: block order, per-part
facts, tensor name templates and the config keys the description reads. The reader is
`sparkflash-model::layout`. A layout says nothing about kernels, tensor-parallel splits or a
shape the config already gives.

## Where a file is read from

* `models/layouts/*.toml` is embedded at build time.
* `~/.cache/sparkflash/layouts/*.toml` is read on this node.

Two files that match one checkpoint are a refusal naming both. A cache file may replace a
shipped layout only by naming its `id`:

```toml
replaces = "glm5-next-fp8"
```

## Sections

```toml
schema = 1
id = "stable-id"
replaces = "shipped-id"          # only in a cache file

[match]
architectures = ["ProducerClass"] # the config's root architectures entries
model_types = ["producer_type"]   # the config's root model_type
quantization = ["fp8"]            # optional: narrows one release of that family
```

`match` is the only place in the tree that compares a family string.

```toml
[[keys]]
path = "text_config.qk_head_dim"  # full path from the config root
fact = "language.attention.head_dim"

[[keys]]
path = "producer.metadata"
ignore = "the tensor index states every stored dtype"
```

Every key is either read into a fact or listed ignorable with a written reason. A key that
is absent from the checkpoint is skipped; it is not a fact. The shared ignore list holds only
keys about the file's writer (`transformers_version`, `torch_dtype`, `_commit_hash`, and their
kind). A model or training switch belongs in the layout that knows why this family ignores it;
`initializer_range` is a fact where an arm divides by it.

```toml
[vars]
heads = { key = "num_attention_heads" }                 # a scalar fact
engram_rows = { key = "text_config.rows", array = true } # rows[0], rows[1], ... and len(rows)
mtp_targets = { key = "text_config.targets", length = true } # the array's length as a scalar
```

A var may name a config array (`array = true`) or the array's length (`length = true`). An
array var is indexed in a shape or name expression with `rows[list]`; `len(rows)` is the count.

```toml
[stacks.vision]
order = ["vision_patch_embed", "vision_position", "vision_norm"]

[[stacks.vision.parts]]
part = "vision_position"
[[stacks.vision.parts.facts]]
name = "position"
value = "rotary"                 # a literal

[[stacks.vision.parts.facts]]
name = "norm_epsilon"
value = { key = "vision_config.rms_norm_eps", default = 1e-6 } # a config key
```

A stack's `order` is the part vocabulary, not a claim that every block has every part. A fact
the reader does not apply yet is still carried in the description and the scan prints it by
name in its `carried facts` line, separate from unread config keys and without failing the
load. A source can therefore be recorded before the shared field exists.

```toml
[[tensor]]
name = "model.language_model.layers.{layer}.self_attn.q_proj.weight"
part = "kda_scan"                # a Part name
role = "attention"               # the ops tensor role
dtype = "bf16"                   # bf16, f32, f8e4m3, f8e8m0, f4e2m1, u8, i64,
                                 # dense or expert
shape = ["kda_width", "hidden"]  # arithmetic over facts, never a repeated literal
split = "rows"                   # whole, rows, columns, kv_rows, vector, conv,
                                 # expert_rows, expert_columns, expert_axis,
                                 # stacked_rows, stacked_columns, tiles or tile_rows
tile = 128                       # the block width a tiles or tile_rows split cuts on,
                                 # an expert share's round-up, a stacked run's block
repeat = "layers"                # once, layers, listed_layers, experts, mtp, mtp_experts,
                                 # mtp_stages, mtp_stage_experts, ple_shards or vision_blocks
when = { attention = "kda" }     # attention, ffn, indexer, layers, residual, side,
                                 # or array + gt (an array entry above a threshold)
unloaded = "the producer keeps a duplicate for its converter"
paged = true                     # stays on disk and is paged in at serve time
resident = "special-tokens"      # the rank file's group, when role and split don't place it
one_rank = "mhc"                 # one rank holds it whole in this group; past one rank it is
                                 # attention, cut by its split
```

`name` and `shape` may use `{expression}` arithmetic over the tensor's facts, for example
`layers.{2 * layer + 1}.weight`. The reader refuses an expression it cannot evaluate and names
the expression and the unknown fact. `repeat = "listed_layers"` with `layers = "ids"` walks
the layer indices a config array lists; the position in that list is the `list` fact, so
`rows[list]` selects the row count of the same entry. `when = { array = "ratios", gt = 1 }`
keeps only the layers whose entry in that array exceeds the threshold, so a component stored
only above a stated ratio needs no literal layer list. `dtype = "dense"`
takes the checkpoint's dense format and adds its scale tensor; `dtype = "expert"` does the
same for a routed expert. `match.quantization` narrows a file to a release whose parsed
quantization method is one of the strings, so an FP8 and an NVFP4 checkpoint of the same model
type take different files. A `tiles` split is the whole-`tile` columns a rank holds; an
`expert_axis` split cuts a stacked expert tensor on axis 0; `stacked_rows` and
`stacked_columns` give every rank every expert's run of the intermediate axis, on axis 1 or the
last axis, in whole `tile` blocks when a tile is stated.

A rank file files each tensor under a resident group (doc 11 W2a). The row's role and split
give it:
* attention, routed experts and the shared or dense MLP take the group of the split's cut
  (whole, then the output-row splits, then the input-column splits);
* norm, hyper, indexer, router, the n-gram side's `ple_aux` and `ple_table`, and an `mtp` head
  take their role's group;
* the embedding and LM head are vocabulary-parallel on every rank count.

A row that this does not place states one of three keys:
* `paged = true` keeps the tensor on disk (an n-gram table).
* `resident` names its group at every rank count, as the plan spells it: attention-replicated,
  attention-column, attention-row, attention-sink, attention-aux, norms, mhc, router,
  experts-column, experts-row, shared-column, shared-row, embedding, engram-table, engram-other,
  mtp-heads or special-tokens. An MTP stage's attention and FFN rows state theirs, as do the
  final norm, a sink and an NVFP4 expert's tensor-wide factors.
* `one_rank` names the group one rank holds the tensor in, whole; past one rank the plan files
  it as attention by its split. A recurrent scan's tensors (`gdn_scan`, `kda_scan`, `short_conv`)
  take `one_rank = "attention-replicated"` without stating it.

A tower's rows and a drafter's file are not in the rank file. A split states the cut the rank
file holds, so a scale plane takes its weight's split. A block-scaled weight's stored companions
that no row names (an FP8 `weight_scale_inv`, NVFP4's `weight_scale_2` and `input_scale`) are
filed by their weight's row: the block scale cut as the weight, a tensor-wide factor whole in the
weight's group. The plan refuses, by name, a checkpoint tensor that no row states (doc 11 W2b).

## The prompt section

`[prompt]` says how the model's prompt is built (doc 11, D173). A chat template the checkpoint
ships (chat_template.jinja, chat_template.json, or tokenizer_config.json's chat_template, in the
release root only) builds the prompt; the layout names a built-in format only for a checkpoint
that ships none.

```toml
[prompt]
dialect = "dsml"                  # built-in format when no template ships: dsml, chatml-segments
ignore_template = "why"           # use the dialect even though a template ships (needs dialect)
source = "legacy"                 # transitional: today's hand-written codec stays
thinking = "enable_thinking"      # the template variable that turns thinking off when false

[prompt.effort]
variable = "reasoning_effort"     # the template variable for reasoning effort
names = ["low", "high"]           # the names it accepts
range = [0.0, 0.99]               # the numbers it accepts, inclusive
off = ["none"]                    # names that turn thinking off (each one of names)
```

The precedence: `source = "legacy"`, then a shipped template (unless `ignore_template`), then
the dialect, else the model is refused. Each value is read from the release's template or
encoder, never from today's codecs, and carries a comment naming the file and line.

## The reply section

`[reply]` names the reply format (doc 11 T1) only where the load-time probe leaves a choice. At
load the server renders one probe conversation (a reasoning block, an answer and a tool call)
through the model's prompt and parses the reply back with every format it knows (`dsml`,
`tool_call_arg_key`, `tool_call_function`, `typed_messages`). The one that gives the probe's call
back is the model's. When none does the model is refused; when more than one does, the layout
must name one of them:

```toml
[reply]
format = "tool_call_function"     # one of the formats the probe matched
```

A name the probe did not match is refused, so the section cannot override the template.

## The image section

`[image]` states the image processor facts only the producer's code gives (doc 11 V1a, D212):
how the canvas is planned, the normalisation's arithmetic, the fill, the alpha rule and the
span's shape. The tower's patch, merge and frames are `vision_config`'s, never repeated here.

```toml
[image]
plan = "smart_resize"            # pad_to_grid | token_budget | smart_resize | cells
min_pixels = 65536               # budget defaults: min_tokens, max_tokens, min_pixels,
                                 # max_pixels, each a literal or { key = "vision_config.x" }
form = "fused"                   # divide (v/255) | multiply (v*rescale_factor) | fused ((v-127.5)/127.5)
mean = [0.5, 0.5, 0.5]           # the producer's defaults
std = [0.5, 0.5, 0.5]
fill = 0                         # a byte, or a float sample the kernel writes past the image
placement = "none"               # centre | top_left | none
alpha = "drop"                   # blend (with alpha_background) | drop | checkerboard (with checker)
span = "enclosed"                # rows | enclosed (with open and close)
open = { token = "vision_start_token_id" }   # a config id, or a tokenizer spelling
close = { token = "vision_end_token_id" }
```

The processor documents beside a checkpoint (`preprocessor_config.json`, and
`processor_config.json`'s `image_processor`) replace the section's budget, mean and std, as the
producer's processor class takes its saved document over its constructor defaults. Every key in
them is applied, ignored with a reason (the writer's names, the placeholder's spelling, video)
or refused by name; two documents that disagree, or a document that disagrees with
`vision_config`, are refused naming both. A tower with no `[image]` serves no images.

## Sourcing rule

Each wiring fact and key carries a comment naming where it came from: the producer's
reference source and line, a config path, or the tensor evidence. A fact you cannot source is
left out; the scan keeps that row `unknown layout` rather than guessing.

## Proving a file

The layout's checkpoint plan must equal the plan the checkpoint's existing description builds,
name for name and shape for shape, at TP 1, 2 and 4. Use the helper in
`crates/sparkflash-ops/tests/layout_equality.rs`; the worked file's own oracle is
`crates/sparkflash-ops/src/tensor_plan.rs` under `cfg(test)`.
