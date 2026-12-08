# Copyright (c) 2026 Hunter L. Allen
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The producer's forward on a ModelOpt NVFP4 release, streamed from the checkpoint.

`producer-capture.py --modelopt {w4a4,w4a16}` runs this (doc 09 N1, D127: activations follow the release's recipe). The release stores
its routed experts as NVFP4 (group 16: U8 codes `[out, in/2]`, low nibble the even column; an
E4M3 scale per 16 columns; an F32 `weight_scale_2`; an F32 `input_scale` per projection) and its
PLE n-gram table as FP8 shards with one BF16 scale. Widened to BF16 the experts and the table are
~340 GB, past any one node, and `transformers` has no ModelOpt NVFP4 loader for this class. So the
producer's own model is built on the meta device, every other tensor is loaded as stored (cast to
BF16, as `from_pretrained(torch_dtype=bfloat16)` would), and two modules are replaced:

* each layer's `experts` by `StreamedExperts`, which runs the producer's own loop (one-hot hit
  list, `linear` -> chunk -> `act(gate) * up` -> `linear` -> `* top_k_weights` -> `index_add_`)
  with each hit expert's weights read from the memory-mapped checkpoint and dequantized to f32;
* the n-gram table by `ShardedNgramEmbedding`, which gathers only the rows a prompt reads.

`w4a4` applies the release's activation recipe to every expert GEMM input (ModelOpt's NVFP4
fake quantization with the stored `input_scale`); `w4a16` reads the BF16 inputs unquantized. The
GEMMs run in f32 and their outputs round to BF16, the producer's linear output type.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

# The E2M1 code points, indexed by the 4-bit code (sign in bit 3).
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
NVFP4_GROUP = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0
MODES = ("w4a4", "w4a16")


class StreamError(RuntimeError):
    """A checkpoint this producer cannot run faithfully, refused by name."""


def unpack_e2m1(codes: torch.Tensor) -> torch.Tensor:
    """U8 `[out, in/2]` codes to f32 `[out, in]` values; the low nibble is the even column."""
    if codes.dtype != torch.uint8:
        raise StreamError(f"NVFP4 codes are stored as U8, got {codes.dtype}")
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32)
    low = table[(codes & 0x0F).long()]
    high = table[(codes >> 4).long()]
    return torch.stack((low, high), dim=-1).flatten(-2)


def dequant_nvfp4_weight(codes: torch.Tensor, scale: torch.Tensor, scale_2: torch.Tensor) -> torch.Tensor:
    """The f32 weight `[out, in]`: code value x E4M3 group scale x the tensor's F32 scale."""
    values = unpack_e2m1(codes)
    out, width = values.shape
    if scale.shape != (out, width // NVFP4_GROUP):
        raise StreamError(f"an NVFP4 scale of {tuple(scale.shape)} for a [{out}, {width}] weight")
    groups = scale.to(torch.float32).repeat_interleave(NVFP4_GROUP, dim=1)
    return values * groups * scale_2.to(torch.float32).reshape(())


def round_to_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round f32 values onto the E2M1 grid, ties to the even code, saturating at +-6.

    ModelOpt's fake quantization casts with these thresholds: |x| <= 0.25 -> 0, < 0.75 -> 0.5,
    <= 1.25 -> 1, < 1.75 -> 1.5, <= 2.5 -> 2, < 3.5 -> 3, <= 5 -> 4, else 6. That is round to
    nearest with ties to the even mantissa.
    """
    magnitude = x.abs()
    rounded = torch.full_like(magnitude, 6.0)
    for bound, value, inclusive in (
        (5.0, 4.0, True),
        (3.5, 3.0, False),
        (2.5, 2.0, True),
        (1.75, 1.5, False),
        (1.25, 1.0, True),
        (0.75, 0.5, False),
        (0.25, 0.0, True),
    ):
        below = magnitude <= bound if inclusive else magnitude < bound
        rounded = torch.where(below, torch.full_like(magnitude, value), rounded)
    return torch.copysign(rounded, x)


def fake_quant_nvfp4_activation(x: torch.Tensor, input_scale: torch.Tensor) -> tuple[torch.Tensor, int]:
    """ModelOpt's NVFP4 activation recipe on `x` `[rows, width]`, back in f32.

    Each run of 16 columns takes the block scale `amax / (6 * input_scale)`, held as E4M3 (clamped
    to 448); the values divide by `scale * input_scale`, round onto E2M1 and multiply back. A block
    whose scale clamps is saturated: it is counted, since it means the stored `input_scale` was
    calibrated below this prompt's range. An all-zero block stays zero.
    """
    rows, width = x.shape
    if width % NVFP4_GROUP:
        raise StreamError(f"an activation {width} wide is not a whole number of {NVFP4_GROUP}-blocks")
    global_scale = input_scale.to(torch.float32).reshape(())
    blocks = x.to(torch.float32).reshape(rows, width // NVFP4_GROUP, NVFP4_GROUP)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    wanted = amax / (E2M1_MAX * global_scale)
    saturated = int((wanted > E4M3_MAX).sum())
    block_scale = wanted.clamp(max=E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
    step = block_scale * global_scale
    safe = torch.where(step > 0, step, torch.ones_like(step))
    codes = round_to_e2m1(blocks / safe)
    out = torch.where(step > 0, codes * step, torch.zeros_like(blocks))
    return out.reshape(rows, width), saturated


class CheckpointReader:
    """Memory-mapped reads of a safetensors checkpoint by tensor name, through its index."""

    def __init__(self, checkpoint: Path):
        from safetensors import safe_open

        self._safe_open = safe_open
        self.checkpoint = checkpoint
        index = checkpoint / "model.safetensors.index.json"
        if not index.is_file():
            raise StreamError(f"{checkpoint} has no model.safetensors.index.json")
        self.weight_map: dict[str, str] = json.loads(index.read_text())["weight_map"]
        self._handles = {}

    def _handle(self, file: str):
        if file not in self._handles:
            self._handles[file] = self._safe_open(str(self.checkpoint / file), framework="pt")
        return self._handles[file]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str) -> torch.Tensor:
        file = self.weight_map.get(name)
        if file is None:
            raise StreamError(f"the checkpoint holds no {name}")
        return self._handle(file).get_tensor(name)

    def shape(self, name: str) -> list[int]:
        file = self.weight_map.get(name)
        if file is None:
            raise StreamError(f"the checkpoint holds no {name}")
        return list(self._handle(file).get_slice(name).get_shape())


class Counters:
    """What the streamed modules did, for the capture's report."""

    def __init__(self):
        self.expert_reads = 0
        self.saturated_blocks = 0
        self.quantized_blocks = 0
        self.ngram_rows = 0

    def as_dict(self) -> dict:
        return {
            "expert_reads": self.expert_reads,
            "saturated_activation_blocks": self.saturated_blocks,
            "quantized_activation_blocks": self.quantized_blocks,
            "ngram_rows_read": self.ngram_rows,
        }


class StreamedExperts(nn.Module):
    """The producer's expert loop, each hit expert read from the checkpoint as it is needed.

    `load(expert) -> {"gate"|"up"|"down": (weight_f32, input_scale)}` supplies one expert's
    dequantized projections; gate and up stay separate projections, each with its own stored
    input scale, and are concatenated gate first as the producer's fused `gate_up_proj` is.
    """

    def __init__(self, num_experts: int, act_fn, load, mode: str, counters: Counters):
        super().__init__()
        if mode not in MODES:
            raise StreamError(f"--modelopt must be one of {', '.join(MODES)}, got {mode!r}")
        self.num_experts = num_experts
        self.act_fn = act_fn
        self.load = load
        self.mode = mode
        self.counters = counters

    def _linear(self, x: torch.Tensor, weight: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
        wide = x.to(torch.float32)
        if self.mode == "w4a4":
            wide, saturated = fake_quant_nvfp4_activation(wide, input_scale)
            self.counters.saturated_blocks += saturated
            self.counters.quantized_blocks += wide.numel() // NVFP4_GROUP
        return (wide @ weight.T).to(x.dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            weights = self.load(int(expert_idx))
            self.counters.expert_reads += 1
            gate = self._linear(current_state, *weights["gate"])
            up = self._linear(current_state, *weights["up"])
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = self._linear(current_hidden_states, *weights["down"])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


def nvfp4_expert_loader(reader: CheckpointReader, prefix: str):
    """`load(expert)` for the experts under `prefix` (`...layers.N.mlp.experts`)."""

    def load(expert: int) -> dict:
        out = {}
        for part in ("gate", "up", "down"):
            base = f"{prefix}.{expert}.{part}_proj"
            weight = dequant_nvfp4_weight(
                reader.get(f"{base}.weight"),
                reader.get(f"{base}.weight_scale"),
                reader.get(f"{base}.weight_scale_2"),
            )
            out[part] = (weight, reader.get(f"{base}.input_scale"))
        return out

    return load


class ShardedNgramEmbedding(nn.Module):
    """The n-gram table read row by row from its FP8 shards, each row `fp8 x scale` rounded to BF16.

    `shards` are `(rows, read_row)` pairs, `read_row(i)` returning the shard's stored row `i`; a
    prompt reads a few hundred of the table's 320 million rows, so nothing else is resident. It
    keeps a meta `weight` so the producer's forward takes its own "embedding not placed" branch
    (`execution_device = None`) and the ids stay where they are.
    """

    def __init__(self, shards: list, scale: torch.Tensor, rows: int, width: int, counters: Counters):
        super().__init__()
        self.readers = [read for _, read in shards]
        self.offsets = []
        start = 0
        for count, _ in shards:
            self.offsets.append(start)
            start += count
        if start < rows:
            raise StreamError(f"the n-gram shards hold {start} rows; the producer's table has {rows}")
        self.scale = scale.to(torch.float32).reshape(())
        self.weight = nn.Parameter(torch.empty(rows, width, device="meta"), requires_grad=False)
        self.width = width
        self.counters = counters

    def row(self, index: int) -> torch.Tensor:
        shard = max(i for i, start in enumerate(self.offsets) if start <= index)
        raw = self.readers[shard](index - self.offsets[shard]).reshape(-1)
        if raw.dtype != torch.float8_e4m3fn:
            raise StreamError(f"an n-gram row is {raw.dtype}; the release stores its table as FP8")
        if raw.numel() != self.width:
            raise StreamError(f"an n-gram row is {raw.numel()} wide; the producer's table is {self.width}")
        return (raw.to(torch.float32) * self.scale).to(torch.bfloat16)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).tolist()
        self.counters.ngram_rows += len(flat)
        rows = [self.row(int(i)) for i in flat]
        return torch.stack(rows).reshape(*ids.shape, self.width)


def _parent(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    owner, _, leaf = name.rpartition(".")
    return (model.get_submodule(owner) if owner else model), leaf


def build(checkpoint: Path, model_class, config, mode: str):
    """The producer's model on `checkpoint`, its NVFP4 experts and FP8 n-gram table streamed.

    Returns `(model, counters, loaded)`, `loaded` naming what was read as stored. Any tensor the
    model still holds on the meta device after the load, outside the vision tower (a text prompt
    never reaches it), is refused by name: the run would otherwise compute on a tensor it never
    read.
    """
    if mode not in MODES:
        raise StreamError(f"--modelopt must be one of {', '.join(MODES)}, got {mode!r}")
    reader = CheckpointReader(checkpoint)
    counters = Counters()
    quantization = getattr(config, "quantization_config", None)
    if quantization is None:
        raise StreamError("--modelopt names a ModelOpt release and the config declares no quantization")
    try:
        delattr(config, "quantization_config")
    except AttributeError:
        config.quantization_config = None
    with torch.device("meta"):
        model = model_class._from_config(config, torch_dtype=torch.bfloat16, attn_implementation="eager")
    model.eval()

    expert_modules = {
        name: module for name, module in model.named_modules() if type(module).__name__.endswith("TextExperts")
    }
    ngram_modules = {
        name: module for name, module in model.named_modules() if type(module).__name__.endswith("NGramEmbedding")
    }
    # A stored name belongs to an expert or to the n-gram table when it sits under one of them.
    streamed_prefixes = tuple(f"{name}." for name in expert_modules) + tuple(
        f"{name}.ngram_embedding." for name in ngram_modules
    )
    wanted = set(model.state_dict().keys())
    by_file: dict[str, list[str]] = {}
    for name, file in reader.weight_map.items():
        if name.startswith(streamed_prefixes) or name not in wanted:
            continue
        by_file.setdefault(file, []).append(name)
    loaded = 0
    for file, names in sorted(by_file.items()):
        handle = reader._handle(file)
        tensors = {}
        for name in names:
            tensor = handle.get_tensor(name)
            tensors[name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
        model.load_state_dict(tensors, strict=False, assign=True)
        loaded += len(tensors)

    for name, module in expert_modules.items():
        streamed = StreamedExperts(
            module.num_experts, module.act_fn, nvfp4_expert_loader(reader, name), mode, counters
        )
        owner, leaf = _parent(model, name)
        setattr(owner, leaf, streamed)

    for name, module in ngram_modules.items():
        table = f"{name}.ngram_embedding"
        shard_names = sorted(
            (n for n in reader.weight_map if n.startswith(f"{table}.shard_") and n.endswith(".weight")),
            key=lambda n: int(n[len(f"{table}.shard_") :].split(".")[0]),
        )
        if not shard_names:
            raise StreamError(f"the checkpoint holds no shards of {table}")
        shards = []
        for shard_name in shard_names:
            piece = reader._handle(reader.weight_map[shard_name]).get_slice(shard_name)
            count = piece.get_shape()[0]
            shards.append((count, lambda i, piece=piece: piece[i : i + 1]))
        rows, width = module.ngram_embedding.weight.shape
        replacement = ShardedNgramEmbedding(shards, reader.get(f"{table}.weight_scale"), rows, width, counters)
        module.ngram_embedding = replacement

    # Non-persistent buffers (the rotary tables) are computed at construction, never stored: the
    # module is built again on the CPU from its own config.
    for name, module in list(model.named_modules()):
        meta_buffers = [b for b, t in module.named_buffers(recurse=False) if t.is_meta]
        if not meta_buffers:
            continue
        if not hasattr(module, "inv_freq") or not hasattr(module, "config"):
            if name.startswith(("model.visual", "visual")):
                continue
            raise StreamError(f"{name} holds buffers the checkpoint does not store: {', '.join(meta_buffers)}")
        owner, leaf = _parent(model, name)
        setattr(owner, leaf, type(module)(module.config))

    missing = [
        name
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers())
        if tensor.is_meta
        and not name.startswith(("model.visual.", "visual."))
        and not name.endswith(".ngram_embedding.weight")
    ]
    if missing:
        shown = ", ".join(missing[:8])
        raise StreamError(f"{len(missing)} tensors were never read from the checkpoint: {shown}")
    return model, counters, loaded
