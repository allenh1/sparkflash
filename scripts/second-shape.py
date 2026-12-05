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

"""second-shape.py: the small second-shape checkpoint through the four-rank chain.

The model is the fixture beside this test (`tests/fixtures/second-shape/config.json`): a
DeepSeek-shaped configuration whose width, heads, experts, top-k, layer count, compression
ratios, Engram layers and drafter taps all differ from the released model. The run has three
parts, all on one host:

  1. write the checkpoint (`write-synthetic-checkpoint`, the crate's own writer) and stage the
     second shape's cubins under the released file names, so the chain's handles keep their
     names;
  2. run the host reference forward (the crate's f32 `InferenceEngine`) on a few token-id
     prompts at temperature 0;
  3. start `scripts/one-host-group.sh deepseek 4 ... --check ...` and compare its greedy token
     ids with the reference's.

    scripts/second-shape.py run --released DIR --out DIR --binary BIN --writer BIN \
        --reference BIN [--tokenizer FILE] [--built DIR] [--build-cubins] [--port 8126]
    scripts/second-shape.py run ... --device --released-cubins DIR
    scripts/second-shape.py compare --url URL --prompts FILE --expected FILE [--model ID]

`run` needs a GPU host. `compare` is what `--check` calls while the group is up; it is also
usable alone against a group someone else started.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "crates/sparkflash-deepseek-forward/tests/fixtures/second-shape/config.json"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
# The end-of-sequence id the configuration names; the host reference stops after writing it.
EOS = 1
PROMPTS = [[100, 101, 102, 103], [200, 201, 202], [300, 301, 302, 303, 304, 305]]


def fail(message: str) -> "NoReturn":
    print(f"second-shape: {message}", file=sys.stderr)
    raise SystemExit(1)


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("second-shape:", " ".join(command), flush=True)
    return subprocess.run(command, check=False, **kwargs)


def stage_cubins(released: Path, built: Path, out: Path) -> None:
    """Every released cubin, then the second shape's over its released name."""
    out.mkdir(parents=True, exist_ok=True)
    for cubin in released.glob("*.cubin"):
        shutil.copy2(cubin, out / cubin.name)
    staged = 0
    for cubin in built.glob("*_s2.cubin"):
        target = out / (cubin.name[: -len("_s2.cubin")] + ".cubin")
        shutil.copy2(cubin, target)
        staged += 1
    if staged == 0:
        fail(f"no second-shape cubins under {built}; run scripts/build-cubins.sh first")
    print(f"second-shape: staged {staged} second-shape cubins under {out}")


def wait_ready(url: str, seconds: int = 600) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/readyz", timeout=3) as answer:
                if answer.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
    fail(f"the group at {url} never became ready")


def generated_ids(choice: dict) -> list[int]:
    logprobs = choice.get("logprobs") or {}
    tokens = logprobs.get("tokens") or []
    ids: list[int] = []
    for token in tokens:
        if isinstance(token, str) and token.startswith("token_id:"):
            ids.append(int(token[len("token_id:") :]))
        else:
            fail(f"the server did not return token ids (got {token!r})")
    return ids


def compare(args: argparse.Namespace) -> int:
    prompts = json.loads(Path(args.prompts).read_text())
    expected = json.loads(Path(args.expected).read_text())
    wait_ready(args.url, args.ready_timeout)
    passed = True
    for index, prompt in enumerate(prompts):
        body = json.dumps(
            {
                "model": args.model,
                "prompt": prompt,
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "logprobs": 1,
                "return_tokens_as_token_ids": True,
            }
        ).encode()
        request = urllib.request.Request(
            args.url + "/v1/completions",
            data=body,
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=600) as answer:
            reply = json.loads(answer.read())
        got = generated_ids(reply["choices"][0])
        # The server may generate past the end-of-sequence marker; the reference stops there.
        if EOS in got:
            got = got[: got.index(EOS) + 1]
        want = expected[index]
        status = "ok" if got == want else "MISMATCH"
        if got != want:
            passed = False
        print(f"second-shape: prompt {index} {status} ({len(got)} tokens)")
        if got != want:
            print(f"  reference {want}")
            print(f"  device    {got}")
    print(f"second-shape: VERDICT {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def run_test(args: argparse.Namespace) -> int:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint"
    cubins = out / "cubins"
    if checkpoint.exists():
        shutil.rmtree(checkpoint)
    result = run(
        [args.writer, str(FIXTURE), str(checkpoint), "7", "4"],
    )
    if result.returncode != 0:
        fail("the synthetic checkpoint did not write")
    if args.build_cubins:
        result = run([str(ROOT / "scripts/build-cubins.sh"), str(out / "built")])
        if result.returncode != 0:
            fail("the cubins did not build")
    group_env = {
        **os.environ,
        "SPARKFLASH_BIN": args.binary,
        "ONE_HOST_LOGS": str(out / "logs"),
        # The fixture streams its 2.8 GB checkpoint; the default 6 GiB a rank reserve would
        # refuse a host whose page cache is holding the released model.
        "ONE_HOST_SKIP_MEMORY": "1",
        # The second shape's cubins are built from the instance list, not pinned in the
        # released baseline; enable the open manifest (one file per rank) so a run that loads
        # one records its sha256 rather than leaving the run's only integrity record unset.
        "SPARKFLASH_UNPINNED_SECOND_SHAPE": "1",
        "SPARKFLASH_OPEN_MANIFEST": str(out / "manifest-r{rank}.jsonl"),
    }
    if args.device:
        if not args.released_cubins:
            fail("--device needs --released-cubins: the staged directory keeps the released names")
        built = Path(args.built) if args.built else out / "built"
        stage_cubins(Path(args.released_cubins), built, cubins)
        # The device arm has no stored combine at this shape, so the four-rank group must refuse
        # rank 0 at boot rather than serve. The group exits 1 on that death; the assertion is the
        # named refusal in rank 0's log, not the exit status alone.
        result = run(
            [
                str(ROOT / "scripts/one-host-group.sh"),
                "deepseek",
                "4",
                "--model",
                MODEL,
                "--checkpoint",
                str(checkpoint),
                "--tokenizer",
                args.tokenizer or str(Path(args.released) / "tokenizer.json"),
                "--cubins",
                str(cubins),
                "--port",
                str(args.port),
                "--apply",
            ],
            env=group_env,
        )
        rank0 = out / "logs" / "rank0.log"
        log = rank0.read_text(errors="replace") if rank0.is_file() else ""
        expected = "the device arm's stored combine still compiles the released"
        if expected not in log:
            print(log[-4000:], file=sys.stderr)
            fail("the device arm did not refuse the second shape at boot")
        if result.returncode == 0:
            fail("the group reported success for a run that must refuse at boot")
        print("second-shape: the device arm refused the second shape at boot (expected)")
        print("second-shape: VERDICT PASS")
        return 0

    prompts_file = out / "prompts.json"
    expected_file = out / "host-reference.json"
    prompts_file.write_text(json.dumps(PROMPTS))
    result = run(
        [args.reference, str(checkpoint), str(prompts_file), str(args.max_tokens)],
        stdout=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        fail("the host reference failed")
    expected_file.write_text(result.stdout)
    print(f"second-shape: host reference {result.stdout.strip()}")

    tokenizer = args.tokenizer or str(Path(args.released) / "tokenizer.json")
    url = f"http://127.0.0.1:{args.port}"
    compare_cmd = (
        f"{sys.executable} {Path(__file__).resolve()} compare --url {url} "
        f"--prompts {prompts_file} --expected {expected_file} --max-tokens {args.max_tokens} "
        f"--ready-timeout 60"
    )
    result = run(
        [
            str(ROOT / "scripts/one-host-group.sh"),
            "deepseek",
            "4",
            "--model",
            MODEL,
            "--checkpoint",
            str(checkpoint),
            "--tokenizer",
            tokenizer,
            *(("--cubins", str(cubins)) if args.device else ()),
            "--port",
            str(args.port),
            "--check",
            compare_cmd,
            "--apply",
        ],
        env=group_env,
    )
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    run_parser = subs.add_parser("run")
    run_parser.add_argument("--released", required=True, help="the released checkpoint (tokenizer + cubins)")
    run_parser.add_argument(
        "--released-cubins", help="the released cubin directory (--device only)"
    )
    run_parser.add_argument("--out", required=True)
    run_parser.add_argument("--binary", required=True, help="the release sparkflash binary")
    run_parser.add_argument("--writer", required=True, help="the write-synthetic-checkpoint example")
    run_parser.add_argument("--reference", required=True, help="the host-reference example")
    run_parser.add_argument("--built", help="the second-shape cubin directory (default OUT/built)")
    run_parser.add_argument("--tokenizer", help="tokenizer.json (default RELEASED/tokenizer.json)")
    run_parser.add_argument("--build-cubins", action="store_true")
    run_parser.add_argument(
        "--device",
        action="store_true",
        help=(
            "boot-refusal test: stage the second-shape cubins under the released names and select "
            "the device arm, which refuses the shape at boot because its stored combine still "
            "compiles the released A8 row layout; it launches no device kernel, and the default "
            "four-rank host arm is the proof"
        ),
    )
    run_parser.add_argument("--port", type=int, default=8126)
    run_parser.add_argument("--max-tokens", type=int, default=8)
    run_parser.set_defaults(func=run_test)

    compare_parser = subs.add_parser("compare")
    compare_parser.add_argument("--url", required=True)
    compare_parser.add_argument("--prompts", required=True)
    compare_parser.add_argument("--expected", required=True)
    compare_parser.add_argument("--model", default=MODEL)
    compare_parser.add_argument("--max-tokens", type=int, default=8)
    compare_parser.add_argument("--ready-timeout", type=int, default=600)
    compare_parser.set_defaults(func=compare)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
