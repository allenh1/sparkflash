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
"""deepseek-anchor.py SNAPSHOT CAPTURE ANCHOR_OUT [--noise EPS --seeds N --noised-out PREFIX] --checkpoint-name NAME

A numerics anchor for DeepSeek-V4.1 from the release's own reference: the checkpoint's
inference/model.py and engram.py on the CPU (deepseek_reference.build: kernel.py's kernels in plain torch with
the same arithmetic contract), teacher-forced along a free capture's tokens (every prompt's ids
and generated ids, one forward a prompt). Its logprob of each generated token and its top-k (the
capture's k) replace the capture's, as scripts/producer-capture.py --anchor-from writes an anchor.

--noise EPS --seeds N also writes N captures forced from that anchor in which every attention and
FFN output element is multiplied by (1 + EPS * N(0,1)): the reference with a faithful
implementation's local error, scored by numerics.py compare in the same metrics as the device."""
import argparse, datetime, json, os, sys, time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deepseek_reference as dsref
import numerics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot"); ap.add_argument("capture", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--noise", type=float, default=0.0); ap.add_argument("--seeds", type=int, default=0)
    ap.add_argument("--noised-out", default=None)
    ap.add_argument("--checkpoint-name", required=True)
    a = ap.parse_args()

    capture = numerics.load_reference(a.capture)
    assert capture["evidence"] == "logprobs" and not capture.get("forced_from"), "a free logprobs capture"
    k = capture["settings"]["top_logprobs"]
    seqs = [p["prompt_ids"] + p["tokens"] for p in capture["prompts"]]
    torch.set_num_threads(int(os.environ.get("DSANCHOR_THREADS", "16")))
    t0 = time.time()
    M, model, tok = dsref.build(a.snapshot, max(map(len, seqs)) + 8)
    print(f"built in {time.time() - t0:.0f} s; {len(seqs)} prompts, longest {max(map(len, seqs))}", flush=True)
    head_fwd = model.head.forward
    model.head.forward = lambda x, full_logits=True: head_fwd(x, True)
    state = {"eps": 0.0, "gen": None}

    def noisy(m, i, o):
        if state["eps"] == 0.0:
            return o
        n = torch.randn(o.shape, generator=state["gen"], dtype=torch.float32)
        return (o.float() * (1 + state["eps"] * n)).to(o.dtype)

    for blk in model.layers:
        blk.attn.register_forward_hook(noisy)
        blk.ffn.register_forward_hook(noisy)

    def run(seed):
        state["eps"] = 0.0 if seed == 0 else a.noise
        state["gen"] = torch.Generator().manual_seed(seed)
        out = []
        for index, ids in enumerate(seqs):
            t = time.time()
            p = capture["prompts"][index]
            with torch.inference_mode():
                _, logits, _ = model.forward(torch.tensor([ids]), 0)
            rows = torch.log_softmax(logits.reshape(len(ids), -1).float(), -1)
            start, count = len(p["prompt_ids"]), len(p["tokens"])
            rows = rows[start - 1 : start - 1 + count]
            chosen = rows.gather(1, torch.tensor(p["tokens"])[:, None])[:, 0]
            values, ids_k = rows.topk(k, dim=-1)
            top1 = (ids_k[:, 0] == torch.tensor(p["tokens"])).float().mean().item()
            out.append({**p, "logprobs": chosen.tolist(),
                        "top": [[[int(i), float(v)] for i, v in zip(ri, rv)] for ri, rv in zip(ids_k.tolist(), values.tolist())]})
            print(f"seed {seed} {p['name']}: {len(ids)} ids, {count} scored, NLL {-chosen.mean():.4f}, "
                  f"argmax = capture token {top1:.3f} ({time.time() - t:.0f} s)", flush=True)
        return out

    note = (f"DeepSeek's own reference (the release's inference/model.py and engram.py, torch {torch.__version__}, "
            f"CPU, kernel.py's kernels in plain torch with the same arithmetic contract), teacher-forced along "
            f"{capture['fingerprint']} ({a.capture.name})")
    anchor = {"schema": capture["schema"], "captured": datetime.date.today().isoformat(), "evidence": "logprobs",
              "forced_from": None, "key": capture.get("key"), "settings": capture["settings"],
              "server": {"binary_sha256": None, "commit": None,
                         "build": {"id": None, "version": f"inference/model.py, torch {torch.__version__}"},
                         "build_note": note, "checkpoint": a.checkpoint_name},
              "prompts": run(0)}
    anchor["fingerprint"] = numerics.fingerprint(anchor)
    a.out.write_text(numerics.render_reference(anchor))
    print(f"anchor {anchor['fingerprint'][:16]} -> {a.out}", flush=True)
    for seed in range(1, a.seeds + 1):
        noised = dict(anchor, forced_from={"fingerprint": anchor["fingerprint"], "reference": a.out.name},
                      server=dict(anchor["server"], build_note=f"{note}; every attention and FFN output x (1 + {a.noise} N(0,1)), seed {seed}"),
                      prompts=run(seed))
        noised.pop("fingerprint")
        noised["fingerprint"] = numerics.fingerprint(noised)
        path = Path(f"{a.noised_out}-{seed}.json")
        path.write_text(numerics.render_reference(noised))
        print(f"noised seed {seed} {noised['fingerprint'][:16]} -> {path}", flush=True)
    print("DSANCHOR DONE", flush=True)


if __name__ == "__main__":
    main()
