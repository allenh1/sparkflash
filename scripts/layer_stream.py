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
"""The producer's forward on a release past one node's memory, one decoder layer at a time.

`producer-capture.py --anchor-from CAPTURE --stream-layers` runs this (doc 12 L5). Laguna-S-2.1
is 219 GB of BF16 and a node holds about 120 GB, so `from_pretrained` cannot load it. The
producer's own model is built on the meta device; its embedding, final norm and head are loaded
as stored. Then each decoder layer in turn is materialized on the device from the checkpoint, run
over every sequence, and released, so the checkpoint is read once whatever the sequence count.

Each sequence runs alone through each layer (batch 1): the layer sees what a one-sequence
`model(input_ids)` would hand it (the model's own masks and per-type rotary tables, built here by
the same calls `LagunaModel.forward` makes), so no padding or batch shape enters the arithmetic.

A layer parameter is loaded from the checkpoint tensor of the same name, or through one of the
release's stored-name rules below (the per-expert tensors a fused 3D parameter stacks, and two
renames). A parameter with no source, or a layer tensor nothing consumed, is refused by name.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch

from modelopt_stream import CheckpointReader, StreamError

# Stored names that differ from the producer's module names: (module suffix, stored suffix).
RENAMES = (
    ("mlp.gate.e_score_correction_bias", "mlp.experts.e_score_correction_bias"),
    ("mlp.shared_experts.", "mlp.shared_expert."),
)


def stored_name(name: str) -> str:
    for module, stored in RENAMES:
        if module in name:
            return name.replace(module, stored, 1)
    return name


def fused_experts(reader: CheckpointReader, prefix: str, field: str, count: int) -> torch.Tensor:
    """A fused expert parameter from the per-expert tensors, in expert order.

    `gate_up_proj[e]` is `gate_proj` then `up_proj` stacked on the output dimension (the
    producer's `chunk(2, dim=-1)` takes the gate half first); `down_proj[e]` is the expert's
    `down_proj`.
    """
    rows = []
    for expert in range(count):
        base = f"{prefix}.{expert}"
        if field == "gate_up_proj":
            rows.append(torch.cat((reader.get(f"{base}.gate_proj.weight"), reader.get(f"{base}.up_proj.weight")), 0))
        elif field == "down_proj":
            rows.append(reader.get(f"{base}.down_proj.weight"))
        else:
            raise StreamError(f"{prefix}.{field}: no stored-name rule for a fused expert {field}")
    return torch.stack(rows)


def layer_state(reader: CheckpointReader, layer: torch.nn.Module, prefix: str, dtype) -> tuple[dict, set]:
    """Every parameter and buffer of `layer` from the checkpoint, and the stored names it read."""
    state, used = {}, set()
    for name, value in list(layer.named_parameters()) + list(layer.named_buffers()):
        full = f"{prefix}.{name}"
        fused = re.fullmatch(r"(.*\.experts)\.(gate_up_proj|down_proj)", full)
        if fused:
            count = value.shape[0]
            tensor = fused_experts(reader, fused.group(1), fused.group(2), count)
            for expert in range(count):
                parts = ("gate_proj", "up_proj") if fused.group(2) == "gate_up_proj" else ("down_proj",)
                used.update(f"{fused.group(1)}.{expert}.{part}.weight" for part in parts)
        else:
            stored = stored_name(full)
            if not reader.has(stored):
                raise StreamError(f"{full}: the checkpoint holds neither it nor {stored}")
            tensor = reader.get(stored)
            used.add(stored)
        if tuple(tensor.shape) != tuple(value.shape):
            raise StreamError(f"{full}: stored {tuple(tensor.shape)}, the producer's {tuple(value.shape)}")
        # from_pretrained(dtype=...) casts every floating tensor to the model's dtype.
        state[name] = tensor.to(dtype) if tensor.is_floating_point() else tensor
    return state, used


def materialize(module: torch.nn.Module, state: dict, device) -> None:
    module.to_empty(device=device)
    module.load_state_dict(state, strict=True)


def release(module: torch.nn.Module) -> None:
    module.to_empty(device="meta")


class StreamedProducer:
    """A causal LM of the producer's class whose decoder layers are read one at a time."""

    def __init__(self, checkpoint: Path, model_class, config, device: str, experts: str | None):
        self.reader = CheckpointReader(checkpoint)
        self.device = torch.device(device)
        dtype = getattr(config, "dtype", None) or "bfloat16"
        self.dtype = dtype if isinstance(dtype, torch.dtype) else getattr(torch, str(dtype).removeprefix("torch."))
        config._attn_implementation = "eager"
        if experts is not None:
            config._experts_implementation = experts
        self.config = config
        # Built under the checkpoint's dtype, as from_pretrained builds it: parameters take the
        # default dtype, and tables a module computes in f32 (the rotary frequencies) stay f32.
        default = torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)
        try:
            with torch.device("meta"):
                self.model = model_class(config)
        finally:
            torch.set_default_dtype(default)
        self.model.eval()
        self.consumed: set[str] = set()
        inner = self.model.model
        for module, prefix in ((inner.embed_tokens, "model.embed_tokens"), (inner.norm, "model.norm"), (self.model.lm_head, "lm_head")):
            state, used = layer_state(self.reader, module, prefix, self.dtype)
            materialize(module, state, self.device)
            self.consumed |= used
        # The rotary module's tables are computed, not stored: rebuild it on the device, under
        # the checkpoint's dtype as above.
        torch.set_default_dtype(self.dtype)
        try:
            inner.rotary_emb = type(inner.rotary_emb)(config=config, device=self.device)
        finally:
            torch.set_default_dtype(default)

    def layer_inputs(self, embeds: torch.Tensor):
        """The masks and rotary tables `model(input_ids)` would hand each layer type."""
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        inner = self.model.model
        position_ids = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
        kwargs = {"config": self.config, "inputs_embeds": embeds, "attention_mask": None, "cache": None, "position_ids": position_ids}
        makers = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
        types = set(self.config.layer_types)
        masks = {kind: makers[kind](**kwargs) for kind in types}
        rotary = {kind: inner.rotary_emb(embeds, position_ids, kind) for kind in types}
        return position_ids, masks, rotary

    @torch.no_grad()
    def logits(self, sequences: list[list[int]], keep, log=print, tap=None, tap_layers=()):
        """`keep(index, logits)` for each sequence's [T, V] logits (the head's dtype), in order.

        `keep` reduces the rows to what the caller stores, so no [T, V] block outlives its call.
        With `tap`, `tap(index, layer, rows)` takes each sequence's [T, hidden] output of every
        decoder layer in `tap_layers` (0-based), as the next layer would read it.
        """
        inner = self.model.model
        hidden = [inner.embed_tokens(torch.tensor([ids], dtype=torch.long, device=self.device)) for ids in sequences]
        inputs = [self.layer_inputs(rows) for rows in hidden]
        layers = inner.layers[: self.config.num_hidden_layers]
        for index, layer in enumerate(layers):
            prefix = f"model.layers.{index}"
            state, used = layer_state(self.reader, layer, prefix, self.dtype)
            materialize(layer, state, self.device)
            del state
            self.consumed |= used
            kind = self.config.layer_types[index]
            for at, (position_ids, masks, rotary) in enumerate(inputs):
                hidden[at] = layer(
                    hidden[at],
                    attention_mask=masks[kind],
                    position_embeddings=rotary[kind],
                    position_ids=position_ids,
                    cache=None,
                )
                if tap is not None and index in tap_layers:
                    tap(at, index, hidden[at][0])
            release(layer)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            log(f"layer-stream: layer {index + 1}/{len(layers)} ({kind}) done")
        unread = sorted(set(self.reader.weight_map) - self.consumed)
        if unread:
            raise StreamError(f"{len(unread)} checkpoint tensor(s) were read by no module, first {unread[:4]}")
        for at, rows in enumerate(hidden):
            keep(at, self.model.lm_head(inner.norm(rows))[0])
