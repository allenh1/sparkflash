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
"""producer-capture.py: the producer's logits on a checkpoint, and the host reference's distance.

Stage 7 of the adding-a-model skill. The producer's own classes (`transformers` at the revision
the layout cites) run the checkpoint in the config's dtype on the same token prompt the host
reference ran; the two logit files are compared inside the tolerance the model doc wrote before
either ran. The tolerance is an argument here, never a constant the script can raise.

  scripts/producer-capture.py --checkpoint DIR --host host-logits.json \
      --out DIR [--revision SHA] [--rel-l2 1e-2] [--nll 0.02] [--device cpu|cuda]

  --modelopt w4a4|w4a16 runs a ModelOpt NVFP4 release (Qwen3.8-Flash-Next NVFP4) through
  `modelopt_stream`: the producer's own model with its routed experts and n-gram table streamed
  from the checkpoint, the experts' inputs under the release's activation recipe (w4a4, doc 09
  D127) or unquantized (w4a16). A ModelOpt checkpoint without the flag is refused: transformers
  has no NVFP4 loader for its class, and a silent widen would compare a different model.

  --host may also be a `sparkflash-served-tokens/1` document (a served greedy turn's prompt and
  completion ids, written by --capture-served): the producer then runs the whole turn and the
  verdict is its argmax at every completion position against the served id. Only top-1 is
  measured there, and the report says so; the L2 and NLL bars need the device's logit rows.

  --capture-served URL --model ID [--max-tokens N] sends --prompt-ids (a JSON list of token ids)
  to URL's /v1/completions at temperature 0 and writes that document to --host, then exits.

  --anchor-from CAPTURE --out ANCHOR.json writes a numerics anchor instead: the producer is run
  teacher-forced over a free capture's tokens (every prompt's ids and generated ids), and its own
  logprob of each generated token and its top-k alternatives (the capture's k) replace the
  capture's. `numerics.py capture --forced-from ANCHOR` then feeds the same tokens through a serve,
  and `numerics.py compare` scores it: the release's floor against its producer (doc 12 L5).
  --stream-layers runs a release past one node's memory one decoder layer at a time
  (`layer_stream`), reading the checkpoint once.

  --device is the device the producer runs on. A checkpoint that declares the release's fp8
  quantization is dequantized to bfloat16 when it loads on a CPU, so a capture of the release's
  dynamic scheme must name cuda: on a CPU the comparison would be the host's quantized arithmetic
  against an unquantized one, and the report says which the run actually got.

The host file is `dump-host-logits`'s `sparkflash-host-logits/1` document. The producer file is
written beside it as `producer-logits.json` with the same shape, and `capture.json` holds the
per-position distances, the verdict and the versions that produced it. Exit 0 only on PASS.
"""

import argparse
import json
import math
import os
import statistics
import sys
import sysconfig
from pathlib import Path


def fail(message: str) -> "NoReturn":
    print(f"producer-capture: {message}", file=sys.stderr)
    raise SystemExit(2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--host", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--anchor-from", type=Path, default=None, help="a free numerics capture: write an anchor from it")
    parser.add_argument(
        "--stream-layers",
        action="store_true",
        help="with --anchor-from: run the producer one decoder layer at a time from the checkpoint",
    )
    parser.add_argument(
        "--experts",
        default="eager",
        help="the producer's experts implementation (transformers' per-expert loop is eager)",
    )
    parser.add_argument(
        "--revision",
        default="42efcfde46e668067a74bbd439d33f107b4a7c6c",
        help="the transformers commit the layout cites (recorded, not fetched)",
    )
    parser.add_argument("--rel-l2", type=float, default=1e-2)
    parser.add_argument("--nll", type=float, default=0.02)
    parser.add_argument("--top1", type=int, default=None, help="defaults to every position")
    parser.add_argument(
        "--boundaries",
        type=Path,
        default=None,
        help="optional dump-host-logits --boundaries directory for same-input per-sublayer checks",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help=(
            "where the producer runs (cpu or cuda). A checkpoint that declares the release's fp8 "
            "quantization is dequantized to bfloat16 on a CPU, so a run of the release's dynamic "
            "scheme needs cuda: it is the device that makes transformers keep the quantizer"
        ),
    )
    parser.add_argument(
        "--modelopt",
        choices=("w4a4", "w4a16"),
        default=None,
        help="run a ModelOpt NVFP4 release streamed, with (w4a4) or without (w4a16) its activation recipe",
    )
    parser.add_argument("--capture-served", default=None, help="a serve's base URL: write --host from it and exit")
    parser.add_argument("--model", default=None, help="the served model id for --capture-served")
    parser.add_argument("--prompt-ids", type=Path, default=None, help="a JSON list of prompt token ids")
    parser.add_argument("--max-tokens", type=int, default=32)
    return parser.parse_args()


def load_f32(path: Path) -> list[float]:
    import numpy as np

    return np.fromfile(path, dtype="<f4").tolist()


def argmax(row: list[float]) -> int:
    return max(range(len(row)), key=row.__getitem__)


def log_softmax(row: list[float]) -> list[float]:
    top = max(row)
    shifted = [value - top for value in row]
    total = sum(math.exp(value) for value in shifted)
    return [value - math.log(total) for value in shifted]


def python_headers_on_the_compile_path() -> None:
    """Make this interpreter's headers findable by the C compiler.

    The Hub's fine-grained FP8 kernel arrives as Triton source that is compiled on first use,
    and the compile shells out to gcc with `-I<sysconfig include>`. On a host whose system
    python ships no development headers (this cluster's `/usr/bin/python3.12`), gcc stops at
    `Python.h: No such file or directory` and triton raises, which reads as a broken kernels
    wheel and is a header path. The interpreter running this script does have its headers, so
    the compiler's include path is pointed at them. Nothing is installed and nothing is
    downloaded.
    """
    include = sysconfig.get_paths().get("include")
    if not include or not (Path(include) / "Python.h").is_file():
        return
    for name in ("C_INCLUDE_PATH", "CPATH"):
        parts = [p for p in os.environ.get(name, "").split(os.pathsep) if p]
        if include not in parts:
            os.environ[name] = os.pathsep.join([include, *parts])

def stored_bf16_modules(checkpoint: Path) -> list[str]:
    """The modules this checkpoint stores without an FP8 scale, from its own index.

    `transformers` builds a fine-grained FP8 model from the quantization config's
    `modules_to_not_convert` list alone: it decides which linears become FP8 modules by name, and
    never reads the checkpoint's stored dtypes. This release stores its KDA projections, `kv_b`,
    the sparse indexer and the whole vision tower in BF16, with no `weight_scale_inv` beside them,
    and its config names none of them. Built as FP8 modules those weights carry a zero inverse
    scale, so every value the producer computes from them is NaN, and the capture measures
    nothing at all.

    The index is the authority, and this reads it rather than a hand-written list: a module whose
    `.weight_scale_inv` is absent is stored unquantised, and its name goes to
    `modules_to_not_convert`. The same reading applies to the real checkpoint, which stores the
    same modules the same way.
    """
    index = checkpoint / "model.safetensors.index.json"
    if not index.is_file():
        return []
    weight_map = json.loads(index.read_text())["weight_map"]
    scales = {name for name in weight_map if name.endswith(".weight_scale_inv")}
    # A norm, an embedding, the head and a bias are not linears a quantizer would take; naming
    # them would be noise in the report. Everything else the index stores without a scale is a
    # BF16 linear.
    not_a_linear = ("norm", "embed_tokens", "ape", "bias")
    bare = {
        name[: -len(".weight")]
        for name in weight_map
        if name.endswith(".weight")
        and name[: -len(".weight")] + ".weight_scale_inv" not in scales
        and not any(part in name for part in not_a_linear)
    }
    return sorted(bare)

# The producers this script runs: the model type a checkpoint's config states, and the class the
# producer's own `transformers` builds it with. A model type outside it is refused by name rather
# than opened through an auto class that might pick another architecture's module.
PRODUCERS = {
    "glm5_next": "Glm5NextForConditionalGeneration",
    "laguna": "LagunaForCausalLM",
    "qwen4_exp": "Qwen4ExpForConditionalGeneration",
}


def producer_class(model_type):
    """The producer's class for `model_type`, or a refusal naming the ones this script runs."""
    import transformers

    name = PRODUCERS.get(model_type)
    if name is None:
        fail(
            f"the checkpoint opens as {model_type!r}; this script runs the producers of "
            f"{', '.join(sorted(PRODUCERS))}"
        )
    found = getattr(transformers, name, None)
    if found is None:
        fail(f"transformers {transformers.__version__} has no {name} for {model_type}")
    return found


def quant_method(config) -> str | None:
    """The quantization method a config declares, or None."""
    quantization = getattr(config, "quantization_config", None)
    if quantization is None:
        return None
    if isinstance(quantization, dict):
        return quantization.get("quant_method")
    return getattr(quantization, "quant_method", None)


def producer_logits(checkpoint: Path, host: dict, dtype_name: str, device: str = "cpu", modelopt=None):
    """The producer's rows for the host's token prompt, from the checkpoint alone."""
    import torch
    from transformers import AutoConfig

    python_headers_on_the_compile_path()
    config = AutoConfig.from_pretrained(str(checkpoint), trust_remote_code=False)
    model_class = producer_class(getattr(config, "model_type", None))
    method = quant_method(config)
    if method == "modelopt" and modelopt is None:
        fail(
            "the checkpoint is a ModelOpt release; name --modelopt w4a4 (the release's activation "
            "recipe) or w4a16 (its weights alone): transformers has no NVFP4 loader for this class"
        )
    if modelopt is not None:
        if method != "modelopt":
            fail(f"--modelopt {modelopt} names a ModelOpt release and the checkpoint declares {method!r}")
        if device != "cpu":
            fail("--modelopt streams the experts from the memory-mapped checkpoint on the CPU; name --device cpu")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import modelopt_stream

        try:
            model, counters, loaded = modelopt_stream.build(checkpoint, model_class, config, modelopt)
        except modelopt_stream.StreamError as error:
            fail(str(error))
        model.streamed = {"mode": modelopt, "loaded_as_stored": loaded, "counters": counters}
        with torch.no_grad():
            ids = torch.tensor([host["tokens"]], dtype=torch.long)
            out = model(input_ids=ids, use_cache=False).logits
        rows = out[0].to(torch.float32).tolist()
        if len(rows) != len(host["tokens"]):
            fail(f"the producer returned {len(rows)} positions for {len(host['tokens'])} tokens")
        return rows, config, model
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype_name]
    # The modules the checkpoint stores unquantised, told to the quantizer by name: without them
    # its FP8 modules carry a zero inverse scale and every value derived from them is NaN.
    stored_bf16 = stored_bf16_modules(checkpoint)
    quantized = False
    if device == "cuda":
        if not torch.cuda.is_available():
            fail("--device cuda was asked for and torch reports no CUDA device")
        device_map = {"": "cuda"}
    elif device == "cpu":
        device_map = None
    else:
        fail(f"--device must be cpu or cuda, got {device!r}")
    if stored_bf16:
        quantization = getattr(config, "quantization_config", None)
        if isinstance(quantization, dict):
            named = list(quantization.get("modules_to_not_convert") or [])
            quantization["modules_to_not_convert"] = sorted(set(named) | set(stored_bf16))
        elif quantization is not None:
            named = list(getattr(quantization, "modules_to_not_convert", None) or [])
            quantization.modules_to_not_convert = sorted(set(named) | set(stored_bf16))
    model = model_class.from_pretrained(
        str(checkpoint),
        config=config,
        torch_dtype=dtype,
        attn_implementation="eager",
        ignore_mismatched_sizes=True,
        low_cpu_mem_usage=True,
        **({"device_map": device_map} if device_map else {}),
    )
    quantized = bool(getattr(model, "is_quantized", False))
    if device == "cuda" and getattr(config, "quantization_config", None) and not quantized:
        fail(
            "the checkpoint declares a quantization this producer loaded unquantized: the run "
            "would compare the host's quantized arithmetic with an unquantized one"
        )
    model.eval()
    # The model's own device, which is the GPU under --device cuda: a CPU id tensor against a
    # CUDA model fails inside the first index_select with `Expected all tensors to be on the same
    # device`, which reads as a producer fault and is the caller's.
    where = next(model.parameters()).device
    tokens = host["tokens"]
    with torch.no_grad():
        ids = torch.tensor([tokens], dtype=torch.long, device=where)
        out = model(input_ids=ids, use_cache=False).logits
    rows = out[0].to(torch.float32).tolist()
    if len(rows) != len(tokens):
        fail(f"the producer returned {len(rows)} positions for {len(tokens)} tokens")
    return rows, config, model


def check_boundaries(model, host: dict, boundaries: Path) -> list[dict]:
    """Compare each layer's attention and MLP on the host's own sublayer inputs."""
    import numpy as np
    import torch

    shapes = json.loads((boundaries / "shapes.json").read_text())
    seq_len = len(host["tokens"])
    where = next(model.parameters()).device
    mask = torch.ones((1, seq_len), dtype=torch.bool, device=where)
    pos = torch.arange(seq_len, device=where).unsqueeze(0)
    results = []
    shared_topk = None
    with torch.no_grad():
        for i, layer in enumerate(model.model.language_model.layers):
            for kind, in_key, out_key in (
                ("attn", f"L{i}-pre_attention_hidden.f32", f"L{i}-attention_out.f32"),
                ("ffn", f"L{i}-pre_ffn_hidden.f32", f"L{i}-ffn_out.f32"),
            ):
                x = torch.from_numpy(
                    np.fromfile(boundaries / in_key, dtype="<f4").reshape(1, *shapes[in_key])
                ).to(device=where, dtype=torch.bfloat16)
                host_out = np.fromfile(boundaries / out_key, dtype="<f4").reshape(shapes[out_key])
                if kind == "attn":
                    if hasattr(layer.self_attn, "conv1d"):
                        prod_t = layer.self_attn(x)
                    else:
                        captured = []
                        handle = None
                        if getattr(layer.self_attn, "indexer", None) is not None:
                            handle = layer.self_attn.indexer.register_forward_hook(
                                lambda _m, _i, o: captured.append(o.detach().clone())
                            )
                        try:
                            prod_t = layer.self_attn(
                                x,
                                position_embeddings=None,
                                attention_mask=mask,
                                position_ids=pos,
                                prev_topk_indices=shared_topk,
                            )[0]
                        finally:
                            if handle is not None:
                                handle.remove()
                        if captured:
                            shared_topk = captured[-1]
                else:
                    prod_t = layer.mlp(x)
                    if isinstance(prod_t, tuple):
                        prod_t = prod_t[0]
                prod_out = prod_t[0].to(torch.float32).cpu().numpy()
                rels = [
                    float(np.linalg.norm(host_out[p] - prod_out[p]) / np.linalg.norm(prod_out[p]))
                    for p in range(seq_len)
                ]
                results.append(
                    {
                        "layer": i,
                        "sublayer": kind,
                        "pos0_rel_l2": rels[0],
                        "median_rel_l2": float(np.median(rels)),
                        "max_rel_l2": max(rels),
                    }
                )
        last = len(model.model.language_model.layers) - 1
        r_key = f"L{last}-residual_out.f32"
        r_last = torch.from_numpy(
            np.fromfile(boundaries / r_key, dtype="<f4").reshape(1, *shapes[r_key])
        ).to(device=where, dtype=torch.bfloat16)
        h = model.model.language_model.norm(model.model.language_model.hc_head(r_last))
        prod_f32_logits = (h.float() @ model.lm_head.weight.float().T)[0].cpu().numpy()
        host_logits = np.array(host["logits"], dtype=np.float32)
        h_rels = [
            float(np.linalg.norm(host_logits[p] - prod_f32_logits[p]) / np.linalg.norm(prod_f32_logits[p]))
            for p in range(seq_len)
        ]
        results.append(
            {
                "layer": last,
                "sublayer": "head_f32",
                "pos0_rel_l2": h_rels[0],
                "median_rel_l2": float(np.median(h_rels)),
                "max_rel_l2": max(h_rels),
            }
        )
    return results


SERVED_SCHEMA = "sparkflash-served-tokens/1"


def capture_served(args: argparse.Namespace) -> int:
    """A served greedy turn's ids, written to --host as a sparkflash-served-tokens/1 document."""
    import urllib.request

    if not args.model or not args.prompt_ids:
        fail("--capture-served needs --model and --prompt-ids")
    prompt = json.loads(args.prompt_ids.read_text())
    if not isinstance(prompt, list) or not all(isinstance(t, int) for t in prompt):
        fail(f"{args.prompt_ids} is not a JSON list of token ids")
    body = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "return_token_ids": True,
    }
    import urllib.error

    def post(route: str, payload: dict) -> dict:
        request = urllib.request.Request(
            args.capture_served.rstrip("/") + route,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read())

    # An engine that reports no generated ids (the deleted Inkling crate's group was one) answers
    # 503 naming `return_token_ids`; its ids are then the serve's own tokenizer over the served
    # text, and the document says so: a re-tokenization can split a word other than the decode
    # did.
    ids_from = "served"
    try:
        reply = post("/v1/completions", body)
    except urllib.error.HTTPError as error:
        reason = error.read().decode("utf-8", "replace")
        if error.code != 503 or "return_token_ids" not in reason:
            raise
        del body["return_token_ids"]
        reply = post("/v1/completions", body)
        ids_from = "retokenized"
    choice = reply["choices"][0]
    if ids_from == "retokenized":
        text = choice.get("text") or ""
        tokens = post("/tokenize", {"model": args.model, "prompt": text, "add_special_tokens": False})
        completion = tokens.get("tokens")
        if choice.get("finish_reason") == "stop" and reply.get("usage", {}).get("completion_tokens", 0) > len(completion or []):
            fail("the serve stopped on an end id its text does not hold; re-tokenizing cannot recover it")
    else:
        completion = choice.get("token_ids")
    if not completion:
        fail("the serve returned no token_ids: it must honour return_token_ids")
    args.host.write_text(
        json.dumps(
            {
                "schema": SERVED_SCHEMA,
                "source": args.capture_served,
                "model": args.model,
                "prompt_len": len(prompt),
                "tokens": prompt + list(completion),
                "finish_reason": choice.get("finish_reason"),
                "text": choice.get("text"),
                "ids_from": ids_from,
            }
        )
    )
    label = " (re-tokenized from the served text)" if ids_from == "retokenized" else ""
    print(f"producer-capture: {len(completion)} served ids{label} after a {len(prompt)}-token prompt -> {args.host}")
    return 0


def served_verdict(args, host: dict, rows: list, loaded, model, dtype_name: str) -> int:
    """The producer's argmax at each completion position against the id the serve chose."""
    prompt_len = host["prompt_len"]
    tokens = host["tokens"]
    table = []
    for position in range(prompt_len - 1, len(tokens) - 1):
        row = rows[position]
        served = tokens[position + 1]
        mine = argmax(row)
        logp = log_softmax(row)
        table.append(
            {
                "position": position,
                "served_id": served,
                "producer_id": mine,
                "same_id": mine == served,
                "served_gap_nats": logp[mine] - logp[served],
            }
        )
    same = sum(1 for row in table if row["same_id"])
    top1_bar = len(table) if args.top1 is None else min(args.top1, len(table))
    passed = bool(table) and same >= top1_bar
    streamed = getattr(model, "streamed", None)
    report = {
        "schema": "sparkflash-producer-capture/1",
        "checkpoint": str(args.checkpoint),
        "host": str(args.host),
        "host_schema": SERVED_SCHEMA,
        "revision": args.revision,
        "config_model_type": loaded.model_type,
        "dtype": dtype_name,
        "device": args.device,
        "producer_mode": f"modelopt-{streamed['mode']}" if streamed else "from_pretrained",
        **(
            {"streamed": {"loaded_as_stored": streamed["loaded_as_stored"], **streamed["counters"].as_dict()}}
            if streamed
            else {}
        ),
        "served_ids_from": host.get("ids_from", "served"),
        "measured": ["top1"],
        "not_measured": ["relative_l2", "nll_delta"],
        "positions": len(table),
        "top1_same": same,
        "top1_bar": top1_bar,
        "largest_served_gap_nats": max((row["served_gap_nats"] for row in table), default=0.0),
        "verdict": "PASS" if passed else "FAIL",
        "positions_table": table,
    }
    (args.out / "capture.json").write_text(json.dumps(report, indent=2))
    print(
        f"producer-capture: {same}/{len(table)} served ids are the producer's argmax "
        f"(bar {top1_bar}; L2 and NLL not measured on a served turn"
        f"{'; ids re-tokenized from the served text' if host.get('ids_from') == 'retokenized' else ''}"
        f"): {'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


def main() -> int:
    args = parse_args()
    if args.capture_served:
        return capture_served(args)
    if args.checkpoint is None:
        fail("--checkpoint is required")
    if args.anchor_from is not None:
        return anchor_from(args)
    if args.stream_layers:
        fail("--stream-layers runs the producer for --anchor-from only")
    if args.host is None:
        fail("--host is required")
    host = json.loads(args.host.read_text())
    if host.get("schema") not in ("sparkflash-host-logits/1", SERVED_SCHEMA):
        fail(f"{args.host} is neither a sparkflash-host-logits/1 nor a {SERVED_SCHEMA} document")
    args.out.mkdir(parents=True, exist_ok=True)
    config_text = (args.checkpoint / "config.json").read_text()
    config = json.loads(config_text)
    dtype_name = config.get("text_config", config).get("dtype", "bfloat16")
    # The same-input sublayer check walks GLM's own modules (its KDA and indexer hooks, the
    # manifold head); another producer has no such walk yet, so it is refused, never skipped.
    if args.boundaries and config.get("model_type") != "glm5_next":
        fail(f"--boundaries walks GLM-5.3-Flash's modules; {config.get('model_type')} has no sublayer walk")
    if host["schema"] == SERVED_SCHEMA and args.boundaries:
        fail("--boundaries needs the host's sublayer tensors; a served turn has none")
    rows, loaded, model = producer_logits(args.checkpoint, host, dtype_name, args.device, args.modelopt)
    if host["schema"] == SERVED_SCHEMA:
        return served_verdict(args, host, rows, loaded, model, dtype_name)
    sublayers = check_boundaries(model, host, args.boundaries) if args.boundaries else None
    (args.out / "producer-logits.json").write_text(
        json.dumps(
            {
                "schema": "sparkflash-host-logits/1",
                "source": "producer",
                "tokens": host["tokens"],
                "vocab": len(rows[0]),
                "ids": [argmax(row) for row in rows],
                "logits": rows,
            }
        )
    )

    ours = host["logits"]
    table = []
    for position, (mine, theirs) in enumerate(zip(ours, rows)):
        if len(mine) != len(theirs):
            fail(f"position {position}: host row is {len(mine)} wide, producer {len(theirs)}")
        difference = math.sqrt(sum((a - b) ** 2 for a, b in zip(mine, theirs)))
        norm = math.sqrt(sum(b * b for b in theirs))
        relative = difference / norm if norm else difference
        mine_nll = -log_softmax(mine)[argmax(theirs)]
        theirs_nll = -log_softmax(theirs)[argmax(theirs)]
        table.append(
            {
                "position": position,
                "token": host["tokens"][position],
                "host_id": argmax(mine),
                "producer_id": argmax(theirs),
                "same_id": argmax(mine) == argmax(theirs),
                "relative_l2": relative,
                "nll_delta": abs(mine_nll - theirs_nll),
            }
        )
    same = sum(1 for row in table if row["same_id"])
    agreement = same / len(table) if table else 0.0
    largest = max(row["relative_l2"] for row in table)
    mean_nll = statistics.fmean(row["nll_delta"] for row in table)
    top1_bar = len(table) if args.top1 is None else min(args.top1, len(table))
    passed = same >= top1_bar and largest <= args.rel_l2 and mean_nll <= args.nll
    report = {
        "schema": "sparkflash-producer-capture/1",
        "checkpoint": str(args.checkpoint),
        "host": str(args.host),
        "revision": args.revision,
        "config_model_type": loaded.model_type,
        "dtype": dtype_name,
        "device": args.device,
        "producer_quantized": bool(getattr(model, "is_quantized", False)),
        "producer_mode": f"modelopt-{args.modelopt}" if args.modelopt else "from_pretrained",
        "stored_unquantised_modules": len(stored_bf16_modules(args.checkpoint)),
        "positions": len(table),
        "top1_agreement": agreement,
        "top1_same": same,
        "top1_bar": top1_bar,
        "largest_relative_l2": largest,
        "rel_l2_bar": args.rel_l2,
        "mean_abs_nll_delta": mean_nll,
        "nll_bar": args.nll,
        "verdict": "PASS" if passed else "FAIL",
        "positions_table": table,
        **({"sublayers": sublayers} if sublayers is not None else {}),
    }
    (args.out / "capture.json").write_text(json.dumps(report, indent=2))
    print(
        f"producer-capture: {same}/{len(table)} positions agree, largest relative L2 "
        f"{largest:.3e} (bar {args.rel_l2:.1e}), mean |NLL delta| {mean_nll:.3e} "
        f"(bar {args.nll:.2f}): {'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


def numerics_module():
    """scripts/numerics.py, for its reference loader, fingerprint and file form."""
    import importlib.util

    path = Path(__file__).resolve().parent / "numerics.py"
    spec = importlib.util.spec_from_file_location("numerics", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["numerics"] = module
    spec.loader.exec_module(module)
    return module


def anchor_from(args: argparse.Namespace) -> int:
    """An anchor: the producer's logprobs along a free capture's tokens (see the module doc)."""
    import datetime

    import torch
    import transformers
    from transformers import AutoConfig

    numerics = numerics_module()
    try:
        capture = numerics.load_reference(args.anchor_from)
    except numerics.NumericsFailure as error:
        fail(str(error))
    if capture["evidence"] != "logprobs":
        fail(f"{args.anchor_from} holds {capture['evidence']} evidence; an anchor needs logprobs")
    if capture.get("forced_from"):
        fail(f"{args.anchor_from} is itself forced; an anchor follows a free capture's own tokens")
    top_k = capture["settings"].get("top_logprobs")
    if not top_k:
        fail(f"{args.anchor_from} records no top_logprobs")
    python_headers_on_the_compile_path()
    config = AutoConfig.from_pretrained(str(args.checkpoint), trust_remote_code=False)
    model_class = producer_class(getattr(config, "model_type", None))
    if quant_method(config) is not None:
        fail("--anchor-from runs an unquantized release; this checkpoint declares a quantization")
    if args.device == "cuda" and not torch.cuda.is_available():
        fail("--device cuda was asked for and torch reports no CUDA device")
    sequences = [prompt["prompt_ids"] + prompt["tokens"] for prompt in capture["prompts"]]
    prompts = [None] * len(sequences)

    def keep(index: int, logits) -> None:
        prompt = capture["prompts"][index]
        start, count = len(prompt["prompt_ids"]), len(prompt["tokens"])
        rows = torch.log_softmax(logits[start - 1 : start - 1 + count].to(torch.float32), dim=-1)
        chosen = rows.gather(1, torch.tensor(prompt["tokens"], device=rows.device)[:, None])[:, 0]
        values, ids = rows.topk(top_k, dim=-1)
        prompts[index] = {
            **prompt,
            "logprobs": chosen.tolist(),
            "top": [[[int(i), float(v)] for i, v in zip(row_ids, row_values)] for row_ids, row_values in zip(ids.tolist(), values.tolist())],
        }

    if args.stream_layers:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import layer_stream

        try:
            producer = layer_stream.StreamedProducer(args.checkpoint, model_class, config, args.device, args.experts)
            producer.logits(sequences, keep, log=lambda line: print(line, file=sys.stderr, flush=True))
        except layer_stream.StreamError as error:
            fail(str(error))
        mode = "layer-stream"
    else:
        model = model_class.from_pretrained(
            str(args.checkpoint),
            config=config,
            torch_dtype=getattr(config, "dtype", None) or torch.bfloat16,
            attn_implementation="eager",
            experts_implementation=args.experts,
            low_cpu_mem_usage=True,
            **({"device_map": {"": "cuda"}} if args.device == "cuda" else {}),
        ).eval()
        where = next(model.parameters()).device
        with torch.no_grad():
            for index, ids in enumerate(sequences):
                keep(index, model(input_ids=torch.tensor([ids], device=where), use_cache=False).logits[0])
        mode = "from_pretrained"
    anchor = {
        "schema": capture["schema"],
        "captured": datetime.date.today().isoformat(),
        "evidence": "logprobs",
        "forced_from": None,
        "key": capture.get("key"),
        "settings": capture["settings"],
        "server": {
            "binary_sha256": None,
            "commit": None,
            "build": {"id": None, "version": f"transformers {transformers.__version__}"},
            "build_note": (
                f"the producer ({model_class.__name__}, transformers {transformers.__version__}, torch "
                f"{torch.__version__}, {args.device}, {mode}, eager attention, {args.experts} experts), "
                f"teacher-forced along {capture['fingerprint']} ({args.anchor_from.name})"
            ),
            "checkpoint": str(args.checkpoint),
        },
        "prompts": prompts,
    }
    anchor["fingerprint"] = numerics.fingerprint(anchor)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(numerics.render_reference(anchor))
    print(f"producer-capture: anchor {anchor['fingerprint'][:16]} over {sum(map(len, (p['tokens'] for p in prompts)))} positions -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
