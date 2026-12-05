# Qwen4-35B-A3B (FP8)

Status: **served on the base at one rank.** The checkpoint is `Qwen/Qwen4-35B-A3B-FP8`
(weight selector `qwen4-35b-a3b-fp8`, Apache-2.0), a `qwen4_moe` model. It has no model crate:
the base builds it at load from the checkpoint's own description (decisions D162 to D166).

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
| Chat protocol | `crates/sparkflash-api/src/chatml_segments.rs`, the layout's `chatml-segments` prompt format |

The experts run GLM's block-scaled bodies, the dense projections the tiled BF16 row GEMV, the
Gated DeltaNet and attention layers the bodies Qwen3.8 runs on the base. At one rank the
projections of 16 MiB or more and the LM head are also held in the lossless packed form, beside
their rows, and a decode step reads those copies on the tensor cores (D166, 2.8 GB;
`SPARKFLASH_DENSE_WEIGHTS=checkpoint` serves without them, to the same bits). The indexed
attention layers attend over their picked positions on tensor cores (D167,
`token_attn_group_mma`; `SPARKFLASH_TYPED_ATTENTION=scalar` restores the scalar bodies' bits). The prompt projections take one BF16 plane of their inputs,
which are BF16 values already, so the split's second chain is skipped to the same bits (D168,
`SPARKFLASH_PREFILL_ACTIVATION=split` runs it). The indexer's pooled scores take the tensor cores too (D169,
`token_qsa_scores_mma`; `SPARKFLASH_TYPED_INDEX_SCORES=scalar` restores the scalar body's bits). A prompt chunk's n-gram
embedding rows (about 65K random 128-byte reads from the 19 GiB table) are read on the prefill
readers while the chunk before it runs, into one of two pinned buffers; read in line they idled
the device about 0.45 s a 4,096-row chunk. A prompt chunk's hyper-connection mix runs in the up
projection's store (`block_prefill_bf16_wide_bf16a_mix`, over a copy of the up weight with each
column's four streams' rows together), so the four streams' raw sums (32 KiB a row) are never
written or read back; the same bits, `SPARKFLASH_FUSED_MIX=0` projects and mixes apart. A prompt
chunk's routed experts run gate and up in one launch (`block_experts_q8_swiglu_mma`, 64 item rows
over the gate's and the up's same 128 columns), which applies the held SwiGLU and writes the down
projection's E4M3 codes and scales from the accumulators: the gate, up and activation rows
(about 400 MB a 4,096-row chunk) are never written. The same bits, `SPARKFLASH_FUSED_SWIGLU=0`
runs the four launches. The down projection stores each slot's row as BF16 words
(`block_experts_q8_mma_bf16o`, read by `token_combine_held_bf16y`), the value the combine held
on its read of the f32 row, in half the bytes; `SPARKFLASH_BF16_CHOICES=0` stores f32 rows. The
hyper-connection mix's normed streams (typed, so BF16 values already) are stored as BF16 words
(`token_rmsnorm_bf16o`) and read as such by all three of their readers: the bottleneck's down
projection (`block_prefill_bf16_wide_a16`, the words as the tile's fragments), the injection
weights (`block_prefill_skinny_bf16_a16_*`) and the mix in the up projection's store
(`block_prefill_bf16_wide_bf16a_mix16`); 64 KiB a row less traffic, the same bits.
`SPARKFLASH_BF16_NORMED=0` stores f32 rows.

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
- **The DFlash 2 drafter is opt-in.** The release's own MTP block drafts by default;
  `SPARKFLASH_DRAFTER=<snapshot>` of RadixArk/Qwen4-35B-A3B-Dflash2 drafts instead. Its block
  attention is causal (`is_causal: true`, SGLang's decoder attention), which the arm now runs.
  It was trained against the NVFP4 build, and the taps are the mean of the hyper-connection
  streams; the producer's tap build is not public, so that convention is unverified.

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
| Drafted decode, packed copies of the large projections (D166) | 48.6 tok/s (48.0 without them in the same build) |
| Plain decode, packed copies (D166) | 33.4 tok/s |
| Drafted against plain | identical on 6 of 6 turns |
| Prompt, 7.6K tokens | 3.8 s (2.0K tok/s) |
| Prompt, 30.4K tokens | 17.8 s (1.7K tok/s) |
| Cold prose prompt, 8,132 tokens, scalar attention / tensor cores (D167) | 5.41 s / 4.61 s (1.76K tok/s) |
| Cold prose prompt, 33,661 tokens, scalar attention / tensor cores (D167) | 23.24 s / 19.23 s (1.75K tok/s) |
| Held-out NLL, 768 forced tokens, scalar / tensor cores (D167) | 1.4797 / 1.4849 (paired +0.0051 +- 0.0079) |
| Cold prose prompt, 8,132 / 33,661 tokens, one BF16 plane (D168) | 4.46 s / 18.17 s (1.85K tok/s), same bits |
| Cold prose prompt, 8,132 / 33,661 tokens, index scores on tensor cores (D169) | 4.31 s / 16.88 s (1.99K tok/s) |
| Held-out NLL, 1,536 forced tokens after 9K-28K, scalar / tensor-core index scores (D169) | 1.6860 / 1.6875 (paired +0.0015 +- 0.0043) |
| Cold prose prompt, 8,132 / 33,661 tokens, each chunk's PLE rows read under the chunk before | 3.77 s / 14.65 s (2.30K tok/s), same bits |
| Cold prose prompt, 8,132 / 33,661 tokens, the mix in the up projection's store (off / on, back to back) | 3.44 / 3.36 s, 13.98 / 13.45 s (2.50K tok/s), same bits (held-out paired diff 0, same top choice on every token) |
| Cold prose prompt, 8,132 / 33,661 tokens, the experts' gate, up, SwiGLU and quantisation in one launch (off / on, back to back) | 3.39 / 3.15 s, 13.71 / 12.51 s (2.69K tok/s), same bits (held-out paired diff 0, same top choice on every token; greedy turns 6 of 6 identical) |
| Cold prose prompt, 8,132 / 33,661 tokens, the experts' slot rows as BF16 words (off / on, back to back) | 3.16 / 3.11 s, 12.64 / 12.36 s (2.72K tok/s), same bits (held-out paired diff 0, same top choice on every token; greedy turns 6 of 6 identical) |
| Cold prose prompt, 8,132 / 33,661 tokens, the mix's normed streams as BF16 words (off / on, back to back) | 3.13 / 2.92 s, 12.51 / 11.49 s (2.93K tok/s), same bits (held-out paired diff 0, same top choice on every token; greedy turns 6 of 6 identical) |
| Drafted decode, MTP / the DFlash 2 drafter, same build back to back | 51.0 / 55.7-56.1 tok/s, 2.28 / 2.32 tokens a step, both identical to plain on 6 of 6 turns |

A drafted step's device time (47 ms with every launch timed, three rows), by the stage ledger
after D166: 15.4 ms the 118 launches over packed copies (the large projections and the verify
rows' head, 2.8 GB a step), 9.6 ms the routed experts (126 launches, each expert read once a
step), 9.1 ms the 586 small BF16 projections (the residual mixers, the shared expert, the
router, the key and value projections: about 1 GiB, most of the time launch and split overhead),
4.1 ms the two drafts' head passes over the E4M3 copy, and 6.5 ms the 700 small kernels (norms,
mixers, the recurrent scan). The step is bound by the bytes it reads, at 170 to 230 GiB/s.

## Not verified

- **Against the producer.** No Transformers reference was run, so there is no teacher-forced
  drift figure and the numerics status is `unregistered`. What holds the walk today is the
  model's own behaviour: coherent, correct greedy replies, a working reasoning split and tool
  call, and a drafted turn equal to its plain turn.
- **More than one rank.** The shape was run at one rank only.
- **Long context.** The longest prompt run is 30.4K tokens.
