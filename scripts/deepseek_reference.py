#!/usr/bin/env python3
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
"""deepseek_reference.py SNAPSHOT OUT [--steps N]: DeepSeek-V4.1's own reference forward on the CPU.

The checkpoint's `inference/model.py` and `inference/engram.py` (DeepSeek's reference, MIT) run
unchanged. Only `kernel.py`'s six tilelang kernels are replaced by plain torch with the same
arithmetic contract (block scales, FP8/FP4 rounding to nearest even, the attention sink, Sinkhorn),
and the vision tower is left out (text prompts only). Weights are read from the local snapshot:
backbone tensors at build, a routed expert when a token picks it, an Engram row when a hash names it.

Attribution: the kernel.py replacements below re-implement the arithmetic of DeepSeek's released
inference/kernel.py (Copyright (c) 2023 DeepSeek, MIT License); no source is copied. The
reference files themselves are read from the snapshot and are not part of this repository (NOTICE
section 6). scripts/deepseek-anchor.py builds a numerics anchor on this forward.

Greedy decode as generate.py does it (prefill at start_pos 0, then one token a step), printing the
top five candidates and their probabilities at each step.
"""
import argparse, json, math, os, sys, time, types

import torch
import torch.nn.functional as F
from torch import nn

FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)
FP4_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)


# ---------------------------------------------------------------- kernel.py in plain torch
def _pow2_ceil(t):
    """2^ceil(log2 t) for positive f32 t, as fast_round_scale's bit arithmetic computes it."""
    m, e = torch.frexp(t)  # t = m * 2^e, m in [0.5, 1)
    e = torch.where(m == 0.5, e - 1, e)
    return torch.ldexp(torch.ones_like(t), e)


def _fp4_round(v):
    """Round f32 values already clamped to [-6, 6] onto the E2M1 grid, ties to the even code."""
    a = v.abs()
    lo = torch.bucketize(a, FP4_MIDS, right=False)
    hi = torch.bucketize(a, FP4_MIDS, right=True)
    code = torch.where(lo == hi, lo, torch.where(lo % 2 == 0, lo, hi))
    return torch.copysign(FP4_TABLE[code], v)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    xf = x.float().unflatten(-1, (-1, block_size))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    inv = torch.tensor(1.0 / 448.0, dtype=torch.float32)
    s = _pow2_ceil(amax * inv) if scale_fmt is not None else amax * inv
    y = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((y.float() * s).flatten(-2).to(x.dtype))
        return x
    return y.flatten(-2), s.squeeze(-1).to(scale_dtype)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    if not inplace:
        raise NotImplementedError("model.py only quantizes FP4 activations in place")
    xf = x.float().unflatten(-1, (-1, block_size))
    amax = xf.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        amax = amax.clamp_min(6 * 2.0**-9)
        s = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp_min(6 * 2.0**-126)
        s = _pow2_ceil(amax * torch.tensor(1.0 / 6.0, dtype=torch.float32))
    y = _fp4_round((xf / s).clamp(-6.0, 6.0))
    x.copy_((y * s).flatten(-2).to(x.dtype))
    return x


def _block_scale(s, rows, cols):
    """Expand a [ceil(rows/b), ceil(cols/b)] block scale to [rows, cols]."""
    br = -(-rows // s.size(0)); bc = -(-cols // s.size(1))
    return s.float().repeat_interleave(br, 0)[:rows].repeat_interleave(bc, 1)[:, :cols]


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    K = a.size(-1)
    A = a.float().unflatten(-1, (-1, block_size)) * a_s.float().unsqueeze(-1)
    B = b.float() * _block_scale(b_s, b.size(0), K)
    return (A.flatten(-2) @ B.t()).to(torch.get_default_dtype())


def _fp4_weight(b, b_s):
    u = b.view(torch.uint8)
    w = torch.stack([FP4_TABLE[(u & 0x0F).long()], FP4_TABLE[(u >> 4).long()]], -1).flatten(-2)
    return w * b_s.float().repeat_interleave(32, 1)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    A = a.float().unflatten(-1, (-1, act_block_size)) * a_s.float().unsqueeze(-1)
    return (A.flatten(-2) @ _fp4_weight(b, b_s).t()).to(torch.get_default_dtype())


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Online softmax over 64-index blocks as the kernel runs it: bf16 probabilities into the
    value product, f32 running max and sum, the sink added to the denominator at the end."""
    b, m, h, d = q.shape
    out = torch.empty_like(q)
    qf = q.float()
    for bi in range(b):
        for mi in range(m):
            idx = topk_idxs[bi, mi].long()
            mx = torch.full((h,), -1e30); total = torch.zeros(h); acc = torch.zeros(h, d)
            for t in range(0, idx.numel(), 64):
                ids = idx[t:t + 64]
                valid = ids != -1
                rows = torch.where(valid.unsqueeze(-1), kv[bi, ids.clamp_min(0)], torch.zeros((), dtype=kv.dtype))
                sc = (qf[bi, mi] @ rows.float().t()) * softmax_scale
                sc = sc.masked_fill(~valid.unsqueeze(0), -math.inf)
                prev = mx
                mx = torch.maximum(prev, sc.amax(-1))
                scale = torch.exp(prev - mx)
                p = torch.exp(sc - mx.unsqueeze(-1))
                total = total * scale + p.sum(-1)
                acc = acc * scale.unsqueeze(-1) + p.to(torch.bfloat16).float() @ rows.float()
            total = total + torch.exp(attn_sink.float() - mx)
            out[bi, mi] = (acc / total.unsqueeze(-1)).to(q.dtype)
    return out


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = torch.softmax(comb, -1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def install_stubs():
    kernel = types.ModuleType("kernel")
    for f in (act_quant, fp4_act_quant, fp4_gemm, fp8_gemm, hc_split_sinkhorn, sparse_attn):
        setattr(kernel, f.__name__, f)
    sys.modules["kernel"] = kernel
    vision = types.ModuleType("vision")
    vision.Aligner = vision.ViT = None
    sys.modules["vision"] = vision
    ip = types.ModuleType("image_processor")
    ip.IMAGE, ip.IMAGE_END, ip.IMAGE_NEW_LINE, ip.IMAGE_START, ip.TEXT = 0, 1, 2, 3, -1
    sys.modules["image_processor"] = ip


# ---------------------------------------------------------------- the checkpoint
class Reader:
    def __init__(self, snap):
        from safetensors import safe_open
        self.snap = snap
        self.map = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
        self.files = {}
        self.open = lambda f: self.files.setdefault(f, safe_open(os.path.join(snap, f), "pt", device="cpu"))
        self.read = 0

    def get(self, name):
        t = self.open(self.map[name]).get_tensor(name)
        self.read += t.numel() * t.element_size()
        return t

    def rows(self, name, ids):
        s = self.open(self.map[name]).get_slice(name)
        return torch.cat([s[i:i + 1] for i in ids])


def to_param(stored, like):
    if like.dtype == torch.float4_e2m1fn_x2:
        return stored.view(torch.float4_e2m1fn_x2)
    if like.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
        assert stored.dtype == like.dtype, (stored.dtype, like.dtype)
        return stored
    # a block-scaled tensor cast without its scale would be wrong: only wo_a is dequantized (above)
    assert stored.dtype not in (torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.int8), (stored.dtype, like.dtype)
    return stored.to(like.dtype)


def load_into(module, reader, prefix, skip=()):
    for mname, mod in module.named_modules():
        if any(mname == s or mname.startswith(s + ".") for s in skip):
            continue
        for pname, p in list(mod._parameters.items()):
            if p is None:
                continue
            full = f"{prefix}{mname + '.' if mname else ''}{pname}"
            if full.endswith("wo_a.weight"):  # convert.py: dequantized to bf16 with its block scale
                w = reader.get(full); s = reader.get(full.replace("weight", "scale"))
                t = (w.float() * _block_scale(s, *w.shape)).to(torch.bfloat16)
            else:
                t = to_param(reader.get(full), p)
            assert tuple(t.shape) == tuple(p.shape), (full, tuple(t.shape), tuple(p.shape))
            mod._parameters[pname] = nn.Parameter(t, requires_grad=False)
        if getattr(mod, "scale", None) is not None and isinstance(getattr(mod, "weight", None), torch.Tensor):
            mod.weight.scale = mod.scale


class LazyExperts:
    def __init__(self, M, args, reader, prefix):
        self.M, self.args, self.reader, self.prefix = M, args, reader, prefix

    def __getitem__(self, i):
        with torch.device("meta"):
            e = self.M.Expert(self.args.dim, self.args.moe_inter_dim, dtype=torch.float4_e2m1fn_x2,
                              swiglu_limit=self.args.swiglu_limit)
        load_into(e, self.reader, f"{self.prefix}{i}.")
        return e


class LazyEngramEmbed(nn.Module):
    """ParallelEngramEmbedding at world size 1, reading only the rows the hashes name."""
    def __init__(self, reader, prefix, block):
        super().__init__()
        self.reader, self.prefix, self.block = reader, prefix, block

    def forward(self, indices):
        flat = indices.flatten().tolist()
        uniq = sorted(set(flat))
        w = self.reader.rows(self.prefix + "weight", uniq)
        s = self.reader.rows(self.prefix + "scale", uniq)
        at = {r: k for k, r in enumerate(uniq)}
        pick = torch.tensor([at[r] for r in flat])
        values = w[pick].float().unflatten(-1, (-1, self.block)) * s[pick].float().unsqueeze(-1)
        return values.flatten(-2).to(torch.bfloat16).view(*indices.shape, -1)


def build(snap, max_seq_len):
    install_stubs()
    sys.path.insert(0, os.path.join(snap, "inference"))
    import model as M
    import engram as E
    from transformers import AutoTokenizer

    torch.set_default_dtype(torch.bfloat16)
    args = M.ModelArgs(**json.load(open(os.path.join(snap, "inference", "config.json"))))
    args.max_batch_size, args.max_seq_len, args.temperature = 1, max_seq_len, 0
    args.vision_n_layers, args.dspark_block_size = 0, 0  # text only, no draft head
    tok = AutoTokenizer.from_pretrained(snap)
    reader = Reader(snap)
    with torch.device("meta"):
        model = M.Transformer(args, tok)
    model.engram_hash = E.NgramHashState(args, model.engram_layout, tok)
    for layer_id, blk in enumerate(model.layers):
        del blk.ffn._modules["experts"]
        object.__setattr__(blk.ffn, "experts", LazyExperts(M, args, reader, f"layers.{layer_id}.ffn.experts."))
        if blk.engram is not None:
            blk.engram._modules["embed"] = LazyEngramEmbed(reader, f"layers.{layer_id}.engram.embed.", M.fp8_block_size)
    t0 = time.time()
    load_into(model, reader, "", skip=("engram_hash",))
    # buffers built on meta: caches zeroed, compressor scores -inf, rotary tables recomputed
    for mname, mod in model.named_modules():
        for bname, buf in list(mod._buffers.items()):
            if buf is None or not buf.is_meta:
                continue
            if bname == "freqs_cis":
                ratio = mod.compress_ratio
                orig, theta = (args.original_seq_len, args.compress_rope_theta) if ratio else (0, args.rope_theta)
                mod._buffers[bname] = M.precompute_freqs_cis.__wrapped__(
                    args.rope_head_dim, args.max_seq_len, orig, theta, args.rope_factor, args.beta_fast, args.beta_slow)
            elif bname == "score_state":
                mod._buffers[bname] = torch.full(buf.shape, -math.inf, dtype=buf.dtype)
            else:
                mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype)
    left = [n for n, p in model.named_parameters() if p.is_meta] + [n for n, b in model.named_buffers() if b.is_meta]
    assert not left, left[:5]
    print(f"built in {time.time() - t0:.0f} s, {reader.read / 1e9:.1f} GB read", flush=True)
    return M, model, tok


def topk_line(logits, tok, k=5):
    p = torch.softmax(logits.float(), -1)
    v, i = p.topk(k)
    return [(tok.decode([int(t)]), round(float(x), 4), int(t)) for x, t in zip(v, i)]


@torch.inference_mode()
def run(model, tok, ids, steps):
    """generate.py's loop for one prompt: prefill, then one token a step, greedy."""
    tokens = list(ids)
    out, prev = [], 0
    for step in range(steps):
        t0 = time.time()
        x = torch.tensor([tokens[prev:]], dtype=torch.long)
        _, logits, _ = model.forward(x, prev)
        top = topk_line(logits[0], tok)
        nxt = int(logits[0].argmax())
        out.append({"token": nxt, "text": tok.decode([nxt]), "top": top})
        print(f"   step {step:2d} {tok.decode([nxt])!r:14} | " + ", ".join(f"{t!r} {p:.3f}" for t, p, _ in top)
              + f"   ({time.time() - t0:.0f} s)", flush=True)
        prev = len(tokens)
        tokens.append(nxt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot"); ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    M, model, tok = build(a.snapshot, 256)
    prompts = [("short0", "The capital of France is", False), ("short0-bos", "The capital of France is", True),
               ("short1", "The chemical symbol for gold is", False),
               ("short2", "The following is a careful explanation written for a curious reader who wants the details "
                "right. Topic: how photosynthesis works, told so a ten-year-old can follow it.", False)]
    results = {}
    for tag, text, bos in prompts:
        ids = ([0] if bos else []) + tok.encode(text, add_special_tokens=False)
        print(f"== {tag}: {len(ids)} prompt tokens {ids[:8]}", flush=True)
        # a fresh sequence: every cache this forward writes starts again at position 0
        results[tag] = {"ids": ids, "steps": run(model, tok, ids, a.steps)}
        json.dump(results, open(a.out, "w"), indent=1)
    print("DSREF DONE", flush=True)


if __name__ == "__main__":
    main()
