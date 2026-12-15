# DeepSeek-V4.1-Flash-1214

`deepseek-ai/DeepSeek-V4.1-Flash-1214` (MIT license; canonical Hugging Face revision
`1589ebaad349c28fa53ee02584ff0b48c1728522`) is an updated weights release on the exact
DeepSeek-V4.1-Flash architecture. It uses the same kernels, converter, and TP=4 device path as the
1017 release, with no model-crate or kernel changes.

## What differs from 1017

Comparing `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`1589ebaa`) against the vendored 1017 reference in
`reference/`:

- **Identical:** `config.json` (SHA-256
  `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879`), `tokenizer.json`
  (`c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`), `tokenizer_config.json`
  (`6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547`), tensor count (96,085 tensors
  across 48 shards, 510,286,023,000 bytes total), quantization layout (MXFP8 dense, MXFP4 experts),
  and vision/Engram/DSpark geometry.
- **Changed reasoning-effort scale:** 1214's `encoding/encoding.py` (`REASONING_EFFORT_MAPPINGS`)
  and `chat_template.jinja` (`effort_map`) shift the named `reasoning_effort` budgets upward and
  drop `xhigh`:

| Named effort | 1017 (vendored `reference/`) | 1214 |
| :-- | --: | --: |
| `low` / `minimal` | 25 | 50 |
| `high` / `medium` / absent (default) | 50 | 75 |
| `xhigh` | 75 | 75 (aliased to `high`) |
| `max` | 100 | 100 |

SparkFlash keeps `xhigh` as an alias of `high` (75) on 1214 so existing clients sending
`reasoning_effort: "xhigh"` are not refused. Integer values in `1..=100` pass through unchanged on
both revisions.

### Automatic revision detection

Because `config.json` and `tokenizer.json` are byte-identical across revisions,
`sparkflash-model-deepseek-v41` detects the active `ReasoningEffortTable` from the checkpoint
directory when loading `tokenizer.json`:

1. Parse `REASONING_EFFORT_MAPPINGS` from `<checkpoint>/encoding/encoding.py`.
2. If absent, fall back to `effort_map` in `<checkpoint>/chat_template.jinja`.
3. If neither file is present, default to the 1017 table (`25/50/75/100`, default `50`).

`TokenizerSeam` exposes the detected table through `PromptCodec::reasoning_effort_table()`, so both
prompt rendering and the HTTP surface (`sparkflash-api`, including `/v1/models`'s
`capabilities.reasoning_effort.default`) follow the loaded checkpoint without altering 1017
deployments. Keep `--tokenizer` pointed at `<checkpoint>/tokenizer.json` (the default in
[serving.md](../serving.md)) so sibling `encoding/encoding.py` / `chat_template.jinja` are found.

## Conversion

Conversion is unchanged from 1017 ([serving.md](../serving.md#converting-the-weights)). Run once per
rank (or `--ranks 0,1,2,3` on one host and copy), producing one ~77.67 GB file per rank:

```bash
sparkflash convert --checkpoint "$CKPT" --output-dir /data/sparkflash-conv \
    --tp-world-size 4 --tp-rank "$RANK" --no-pad-moe-640 --no-verify
```

## Supported configuration

- **Hardware:** 4x DGX Spark (GB10, `sm_121a`), linux/arm64, TP=4 over dual-rail RoCEv2 (both
  ConnectX-7 halves, MTU 9000).
- **Container image:** `Dockerfile.dsv41-tp4` builds a CUDA 13 (`13.0.2`, Ubuntu 24.04, arm64) TP=4
  device image containing `/opt/sparkflash/bin/sparkflash`, `sm_121a` cubins, and `libnccl.so.2`,
  with `libibverbs-dev` and `SPARKFLASH_RDMA_INCLUDE=/usr/include` so the `rdma` feature links real
  verbs instead of `ENOSYS` stubs.
- **Launch:** Same four-rank launch as 1017 (`scripts/serve-four-node.sh` in
  [serving.md](../serving.md#launching)), or equivalent Kubernetes per-rank pods.
- **Lane memory budget:** On 4x DGX Spark after loading the ~77.67 GB rank file, host
  `MemAvailable` sits around 15-17 GiB. The default `SPARKFLASH_LANE_MEMORY_MB=24576` exceeds that
  headroom; set `SPARKFLASH_LANE_MEMORY_MB=14336` in memory-constrained deployments.

## Verification status

Bring-up and throughput checks on 4x DGX Spark were exercised with
`OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored` (revision
`9b1a13fd6656c47aab4b6e0031e504b1db046ad6`, an abliterated fine-tune of
`deepseek-ai/DeepSeek-V4.1-Flash-1214` with byte-identical `config.json`, `tokenizer.json`,
`chat_template.jinja`, `encoding/encoding.py`, and `model.safetensors.index.json`). Stock
`deepseek-ai/DeepSeek-V4.1-Flash-1214` weights and reference greedy/logit parity runs have not yet
been executed on hardware.
