# Qwen4-35B-A3B (FP8)

Status: **served on the base at one rank.** The checkpoint is `Qwen/Qwen4-35B-A3B-FP8`
(weight selector `qwen4-35b-a3b-fp8`, Apache-2.0), a `qwen4_moe` model. It has no model crate:
the base builds it at load from the checkpoint's own description (decisions D162 to D164).

## The model

It is the Qwen3.8-Flash-Next family at another shape.

| | Qwen4-35B-A3B |
|---|---|
| Blocks | 40: ten groups of three Gated DeltaNet layers and one sparse grouped-query layer |
| Hidden | 2048, four hyper-connection streams mixed through rank 256 |
| Attention | 16 heads of 256, two key heads, an output gate from `q_proj`, a pooled indexer |
| Experts | 256 routed, eight active, 512 wide, softmax router, a sigmoid-gated shared expert |
| Embedding | 248,320 ids, with the n-gram per-layer embedding (128 FP8 shards) |
| Draft | one MTP block (sparse grouped-query) with its own entry and exit mixer |
| Context | 1,048,576 positions |
| Vision | a 27-layer tower, stored and not run |

The routed experts are FP8 E4M3 with one float32 scale per 128 x 128 block, and the producer
quantises an expert's input per 128-wide block at run time. Every other tensor is BF16. The
release is 56 GiB in 33 shards, and the base serves it from the safetensors as they are: there
is no conversion step.

## Where it lives

| What | Where |
|---|---|
| Wiring, each fact cited to the producer's line | `models/layouts/qwen4-moe-fp8.toml` |
| Settings | `models/profiles/qwen4_35b_a3b_fp8.toml` |
| Arm (`Qwen4Moe`, `Route::Base`) | `crates/sparkflash-model/src/arms.rs` |
| Routed experts under run-time activation tiles | `StatedRoute::SoftmaxTiled`, `crates/sparkflash-deepseek-forward/src/tp4_forward/stated.rs` |
| Draft stage entry | `StreamFold::Each`, `crates/sparkflash-ops/src/roles.rs` |
| Chat protocol | `crates/sparkflash-api/src/qwen4_prompt.rs`, `Dialect::Qwen4` |

No kernel is new. The experts run GLM's block-scaled bodies, the dense projections the tiled
BF16 row GEMV, the Gated DeltaNet and attention layers the bodies Qwen3.8 runs on the base.

## Serving

The form measured here is the base's one-rank group, straight from the snapshot directory:

```bash
sparkflash serve --checkpoint <snapshot dir> --tp4-rank 0 --tp4-world-size 1 \
  --tp4-base-port 29601 --tp4-control-port 29701 --tp4-device <kernel images dir> \
  --bind 127.0.0.1:8011
```

The tokenizer is the checkpoint's own `tokenizer-compat/tokenizer.json`; no `--tokenizer` is
needed. On the laptop the kernel images are built by another CUDA than the pinned baseline, so
a serve there sets `SPARKFLASH_UNPINNED_SECOND_SHAPE=1` (the open manifest still records each
image's hash).

### Chat protocol

The release builds its prompt from segments, not from a Jinja template, and the serve follows
it (D164):

- The prompt always opens with a system turn that states the reasoning effort: `xhigh`,
  `high`, `low` or `off`. The API's `reasoning_effort` folds onto those: `low` and `minimal`
  to low, `medium` and `high` to high, `xhigh` and `max` to xhigh. Thinking switched off is
  `off`. `chat_template_kwargs.reasoning_effort` takes the release's four words directly.
- Control tokens are recognised in the scaffolding only. A message's text is tokenised as
  data, so text that spells `<|im_end|>` stays text.
- Tool calls come back in `tool_calls`; tool results are ordered by the calls they answer.
- `preserve_thinking` (on by default) keeps earlier turns' reasoning in the prompt.

## What it refuses

- **Images, video and audio.** The tower is stored, and the base's grouped-query body does not
  run the multimodal rotary, so the serve opens text only and says so at load. The prompt
  builder refuses video and audio parts by name.
- **A DFlash 2 drafter.** None exists at hidden 2048. The release's own MTP block drafts.

## Measured

On the laptop, one rank, four lanes, 2026-12-04. Decode is six greedy turns of 256 tokens at
one stream.

| | Result |
|---|---|
| Ready | about 65 s from the safetensors |
| Plain decode (`SPARKFLASH_DRAFT=0`) | 32.7 tok/s |
| Drafted decode, mean-fold entry (before D163) | 21.4 tok/s, accept length 1.07-1.26 |
| Drafted decode, the producer's entry (D163) | 44.2 tok/s, accept length 1.95-2.44 |
| Drafted decode, drafts scored against the E4M3 head copy (D165) | 48.0 tok/s, 2.22 tokens a step |
| Drafted decode, four drafts a step | 43.4 tok/s, 2.32 tokens a step |
| Drafted against plain | identical on 6 of 6 turns |
| Prompt, 7.6K tokens | 3.8 s (2.0K tok/s) |
| Prompt, 30.4K tokens | 17.8 s (1.7K tok/s) |

A drafted step's device time (45 ms, three rows), by the stage ledger after D165: 21 ms the
dense BF16 row projections (about 3.4 GiB of weights a step), 9.4 ms the routed experts of the
three rows, 4.5 ms the verify rows' LM head (970 MiB), 4.1 ms the two drafts' head passes over
the E4M3 copy, and 6.5 ms the small kernels (norms, mixers, the recurrent scan, the router).

## Not verified

- **Against the producer.** No Transformers reference was run, so there is no teacher-forced
  drift figure and the numerics status is `unregistered`. What holds the walk today is the
  model's own behaviour: coherent, correct greedy replies, a working reasoning split and tool
  call, and a drafted turn equal to its plain turn.
- **More than one rank.** The shape was run at one rank only.
- **Long context.** The longest prompt run is 30.4K tokens.
