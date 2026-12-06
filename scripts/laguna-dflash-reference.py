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
"""A torch reference of Laguna's DFlash drafter on the release's own weights (doc 12 L7).

    laguna-dflash-reference.py --checkpoint TARGET --drafter DRAFTER --capture FREE.json \\
        --out REFERENCE.json [--block 8] [--sliding-theta 10000 --sliding-theta 500000]

The target runs as the producer, one decoder layer at a time (`layer_stream`), over each prompt
of a free numerics capture followed by its greedy tokens; the outputs of the drafter's tapped
layers are kept. The drafter then runs as vLLM's `laguna_dflash` runs it (vllm-project/vllm,
Apache-2.0; no source is copied): each tapped slice normed by its own `aux_hidden_norms` gains,
`fc`, `hidden_norm`; every layer's context keys and values from its `input_layernorm` of those
rows; a block of the anchor and mask rows through Laguna's sliding layers (fused `qkv_proj`,
per-head query and key norms, NeoX rotary, causal inside the block, a 512-position window, the
per-head softplus gate), the final norm and the target's head.

For each anchor of a prompt's greedy tokens the block's drafts are compared with the tokens that
follow, and the greedy walk a drafted serve takes is replayed: from the first generated token,
each step accepts the drafts' longest agreeing prefix and moves past it and the target's own
next token. A serve whose drafter matches accepts what this walk accepts, up to the E4M3
projections and head the device drafts with.

Each `--sliding-theta` is one run of the drafter with that rotary base on its sliding layers;
the release states 500,000 at its top level and transformers' LagunaConfig gives sliding layers
10,000, so the agreement of each tells which the drafter was trained with.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def fail(message: str):
    print(f"laguna-dflash-reference: {message}", file=sys.stderr)
    raise SystemExit(2)


def rms(rows: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """vLLM's RMSNorm: the mean square in f32, back to the rows' dtype, then the gains."""
    x = rows.to(torch.float32)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x.to(rows.dtype) * weight


def rotate(rows: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """NeoX rotary over the whole head: [T, heads, dim] at `positions`."""
    dim = rows.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=rows.device, dtype=torch.float32) / dim))
    angles = positions.to(torch.float32)[:, None] * inv[None, :]
    cos, sin = angles.cos()[:, None, :].to(rows.dtype), angles.sin()[:, None, :].to(rows.dtype)
    first, second = rows[..., : dim // 2], rows[..., dim // 2 :]
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


class Drafter:
    def __init__(self, directory: Path, device, dtype):
        from safetensors.torch import load_file

        self.config = json.loads((directory / "config.json").read_text())
        self.weights = {name: tensor.to(device=device, dtype=dtype) for name, tensor in load_file(str(directory / "model.safetensors")).items()}
        config = self.config
        self.eps = config["rms_norm_eps"]
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.head_dim = config["head_dim"]
        self.window = config["sliding_window"]
        self.layers = config["num_hidden_layers"]
        self.taps = config["dflash_config"]["target_layer_ids"]
        self.mask = config["dflash_config"]["mask_token_id"]
        if not config["dflash_config"].get("causal"):
            fail("this reference runs a causal block only")

    def w(self, name):
        return self.weights[name]

    def context(self, taps: torch.Tensor) -> torch.Tensor:
        """[T, taps * hidden] tapped rows to the context rows the layers project."""
        rows, width = taps.shape
        slices = taps.view(rows, len(self.taps), width // len(self.taps))
        normed = torch.stack([rms(slices[:, i], self.w(f"aux_hidden_norms.{i}.weight"), self.eps) for i in range(len(self.taps))], 1)
        return rms(normed.reshape(rows, width) @ self.w("fc.weight").T, self.w("hidden_norm.weight"), self.eps)

    def split(self, layer: int, rows: torch.Tensor):
        qkv = rows @ self.w(f"layers.{layer}.self_attn.qkv_proj.weight").T
        q_size, kv_size = self.heads * self.head_dim, self.kv_heads * self.head_dim
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = rms(q.view(-1, self.heads, self.head_dim), self.w(f"layers.{layer}.self_attn.q_norm.weight"), self.eps)
        k = rms(k.view(-1, self.kv_heads, self.head_dim), self.w(f"layers.{layer}.self_attn.k_norm.weight"), self.eps)
        return q, k, v.view(-1, self.kv_heads, self.head_dim)

    def context_kv(self, context: torch.Tensor, theta: float):
        """Every layer's keys (rotated at their positions) and values for the context rows."""
        positions = torch.arange(context.shape[0], device=context.device)
        out = []
        for layer in range(self.layers):
            normed = rms(context, self.w(f"layers.{layer}.input_layernorm.weight"), self.eps)
            _, k, v = self.split(layer, normed)
            out.append((rotate(k, positions, theta), v))
        return out

    @torch.no_grad()
    def block(self, embed, head, anchor: int, base: int, kv, block: int, theta: float) -> list[int]:
        """The drafts of the block after `anchor` at position `base`: one a mask row."""
        device = embed.weight.device
        ids = torch.tensor([anchor] + [self.mask] * (block - 1), device=device)
        hidden = embed(ids)
        positions = torch.arange(base, base + block, device=device)
        residual = None
        group = self.heads // self.kv_heads
        for layer in range(self.layers):
            at = lambda name: self.w(f"layers.{layer}.{name}")
            residual = hidden if residual is None else hidden + residual
            normed = rms(residual, at("input_layernorm.weight"), self.eps)
            q, k, v = self.split(layer, normed)
            q, k = rotate(q, positions, theta), rotate(k, positions, theta)
            context_k, context_v = kv[layer]
            low = max(0, base - self.window + 1)
            keys = torch.cat((context_k[low:base], k), 0)
            values = torch.cat((context_v[low:base], v), 0)
            key_positions = torch.cat((torch.arange(low, base, device=device), positions))
            # Row r at base + r sees keys at most its own position and inside its window.
            distance = positions[:, None] - key_positions[None, :]
            allowed = (distance >= 0) & (distance < self.window)
            keys = keys.repeat_interleave(group, 1)
            values = values.repeat_interleave(group, 1)
            scores = torch.einsum("qhd,khd->hqk", q.float(), keys.float()) * self.head_dim**-0.5
            scores = scores.masked_fill(~allowed[None], float("-inf"))
            attention = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values.float()).to(hidden.dtype)
            gate = torch.nn.functional.softplus((normed @ at("self_attn.g_proj.weight").T).float()).to(hidden.dtype)
            attention = (attention * gate[:, :, None]).reshape(block, -1)
            hidden = attention @ at("self_attn.o_proj.weight").T
            residual = hidden + residual
            normed = rms(residual, at("post_attention_layernorm.weight"), self.eps)
            gate_rows = torch.nn.functional.silu(normed @ at("mlp.gate_proj.weight").T)
            hidden = (gate_rows * (normed @ at("mlp.up_proj.weight").T)) @ at("mlp.down_proj.weight").T
        final = rms(hidden + residual, self.w("norm.weight"), self.eps)
        return head(final[1:]).argmax(-1).tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--drafter", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block", type=int, default=8, help="the block's rows: the anchor and block - 1 drafts")
    parser.add_argument("--sliding-theta", type=float, action="append", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    thetas = args.sliding_theta or [10000.0]

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import importlib.util

    spec = importlib.util.spec_from_file_location("producer_capture", Path(__file__).resolve().parent / "producer-capture.py")
    producer_capture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer_capture)
    import layer_stream
    from transformers import AutoConfig

    capture = json.loads(args.capture.read_text())
    config = AutoConfig.from_pretrained(str(args.checkpoint), trust_remote_code=False)
    model_class = producer_capture.producer_class(getattr(config, "model_type", None))
    producer = layer_stream.StreamedProducer(args.checkpoint, model_class, config, args.device, None)
    drafter = Drafter(args.drafter, producer.device, producer.dtype)
    sequences = [prompt["prompt_ids"] + prompt["tokens"] for prompt in capture["prompts"]]
    taps = [dict() for _ in sequences]
    producer.logits(
        sequences,
        lambda index, logits: None,
        log=lambda line: print(line, file=sys.stderr, flush=True),
        tap=lambda at, layer, rows: taps[at].__setitem__(layer, rows.clone()),
        tap_layers=set(drafter.taps),
    )
    embed, head = producer.model.model.embed_tokens, producer.model.lm_head
    result = {"checkpoint": str(args.checkpoint), "drafter": str(args.drafter), "capture": str(args.capture), "block": args.block, "runs": []}
    for theta in thetas:
        run = {"sliding_theta": theta, "prompts": []}
        for at, (prompt, sequence) in enumerate(zip(capture["prompts"], sequences)):
            rows = torch.cat([taps[at][layer] for layer in drafter.taps], -1)
            context = drafter.context(rows)
            kv = drafter.context_kv(context, theta)
            start, end = len(prompt["prompt_ids"]), len(sequence)
            # The drafts of every anchor: the token at p, drafting p + 1 onward.
            accepted = {}
            for p in range(start, end - 1):
                drafts = drafter.block(embed, head, sequence[p], p, kv, args.block, theta)
                count = 0
                for offset, token in enumerate(drafts):
                    if p + 1 + offset >= end or token != sequence[p + 1 + offset]:
                        break
                    count += 1
                accepted[p] = (count, drafts)
            walk, p = [], start
            while p < end - 1:
                count, drafts = accepted[p]
                walk.append({"anchor": p, "accepted": count, "drafts": drafts})
                p += count + 1
            steps = len(walk)
            run["prompts"].append({
                "name": prompt["name"],
                "anchors": len(accepted),
                "mean_accepted_any_anchor": sum(c for c, _ in accepted.values()) / max(1, len(accepted)),
                "steps": steps,
                "mean_accepted_walk": sum(s["accepted"] for s in walk) / max(1, steps),
                "walk": walk,
            })
            print(f"theta {theta:g} {prompt['name']}: {steps} steps over {end - start} tokens, walk mean accepted {run['prompts'][-1]['mean_accepted_walk']:.2f}", flush=True)
        total_steps = sum(p["steps"] for p in run["prompts"])
        total_accepted = sum(s["accepted"] for p in run["prompts"] for s in p["walk"])
        run["mean_accepted_walk"] = total_accepted / max(1, total_steps)
        print(f"theta {theta:g}: {total_steps} steps, mean accepted {run['mean_accepted_walk']:.3f}, tokens a step {1 + run['mean_accepted_walk']:.3f}", flush=True)
        result["runs"].append(run)
    args.out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
