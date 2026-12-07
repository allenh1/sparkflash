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

"""served-gate.py: the runtime's served checks, for any model behind an OpenAI-style server.

Every arm on the shared runtime (docs/engine/03-runtime.md) owes the same served behaviour, so a
new model is gated by these checks as they stand, not by a copy written for it:

  lanes PORT [--sampled]       four prompts alone, then all four at once twice: each together
                               answer equals its alone answer (fused lanes compute each row as it
                               would alone; a seeded sample is a function of the row too).
  interleave PORT --long FILE  three decoders stream while a long prompt arrives: the decoders'
                               longest pause while it fills (prompt parts), and each decoder's
                               answer equals its answer alone.
  turns PORT [--strict]        conversations alone and four at once, thinking off and on: each
                               continued turn is served from its kept lane (cached past its first
                               prompt) and a rerun of it runs cold (cached 0; an arm that rewinds
                               a repeated prompt, as Dory's does, has its kept lanes evicted by
                               unrelated prompts first). Whether the
                               continued answer equals the cold one is reported; --strict fails
                               on a difference (a continued turn forwards its suffix in other
                               chunks than a cold prompt, which may move greedy bits). A first
                               turn cut at the token limit may instead go back to the end of its
                               prompt (REWOUND, cached exactly its first prompt), and so must
                               every turn of the think-dropped conversations, whose client sends
                               the reply back without its reasoning: the lane rewinds to the end
                               of the first prompt rather than starting cold. A template whose
                               next turn merges the first prompt's last id with what follows
                               (Qwen's <think>\n\n after a held <think>, \n) rewinds by text
                               (REWOUND+, cached one short of the first prompt); its answer reads
                               the held ids and may differ from cold. A thinking turn whose
                               template writes the reply back without its reasoning (Dory's)
                               is judged as think-dropped. Dory's lanes keep their point one id
                               before the prompt's end (its reply opener's last id is not written
                               back), so they rewind as REWOUND+.
  first PORT --long FILE       16 cold prompts of 200 ids, each past a rows step: the id after
                               each prompt scored from its prefill's last row is within 0.3 nats
                               on average of the same id scored from a decode step (a prefill head
                               that reads another row's inputs misses by whole nats). Skipped, by
                               name, on a server that scores no forced tokens.
  all PORT --long FILE         first, lanes, lanes --sampled, interleave and turns.

--out FILE writes a check's digests as JSON; --baseline FILE fails the check unless they equal a
file an earlier run wrote (the bit-neutral comparison against the last deployed build). Prints
RESULT and CHECK lines and one VERDICT line a check; exits non-zero when any check fails.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

TOPICS = [
    "Explain how a hash table handles collisions, with a small Python example.",
    "Summarize the causes of the French Revolution in two paragraphs.",
    "List the prime numbers below 100, one per line.",
    "Describe how photosynthesis works to a ten year old.",
]
DECODERS = [
    "Write a long, detailed essay on the history of the printing press.",
    "Explain, step by step and at length, how a compiler turns source code into machine code.",
    "Describe in detail the water cycle and every stage of it, with examples.",
]
TURN_TOPICS = [
    "Describe a sunset over the sea in two sentences.",
    "Name three uses of a hash table, one line each.",
    "Explain in two sentences why the sky is blue.",
    "Give two tips for writing clear commit messages.",
]
FOLLOW = "Now say the same thing in one short sentence."
SAMPLED = {"temperature": 1.0, "top_p": 0.95, "seed": 12345}


class Server:
    def __init__(self, port):
        self.base = "http://127.0.0.1:%d" % port
        models = json.load(urllib.request.urlopen(self.base + "/v1/models", timeout=60))
        self.model = models["data"][0]["id"]

    def post(self, body, timeout=1800):
        body = dict(body, model=self.model)
        request = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=timeout)

    def ask(self, messages, tokens, extra=None):
        """One answer, not streamed: its digest, usage and timing, or its error."""
        body = {"messages": messages, "max_tokens": tokens, "temperature": 0}
        body.update(extra or {})
        started = time.time()
        try:
            with self.post(body) as response:
                answer = json.load(response)
        except urllib.error.HTTPError as error:
            return {"error": "%s %s" % (error.code, error.read()[:300]),
                    "wall": time.time() - started}
        except Exception as error:  # a dropped connection fails the check too
            return {"error": str(error), "wall": time.time() - started}
        message = answer["choices"][0]["message"]
        usage = answer.get("usage", {})
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        content = message.get("content") or ""
        return {
            "digest": digest(reasoning, content),
            "said": (reasoning, content),
            "tokens": usage.get("completion_tokens", 0),
            "prompt": usage.get("prompt_tokens", -1),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", -1),
            "cut": answer["choices"][0].get("finish_reason") == "length",
            "wall": time.time() - started,
            "head": (content or reasoning)[:60].replace("\n", " "),
        }

    def stream(self, content, tokens, record):
        """One streamed greedy answer into `record`, with each delta's arrival time."""
        record.update({"sent": time.time(), "times": [], "reasoning": "", "content": ""})
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": tokens,
                "temperature": 0, "stream": True}
        try:
            with self.post(body, timeout=3600) as response:
                for line in response:
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    event = json.loads(data)
                    if "error" in event:
                        record["error"] = str(event["error"])[:300]
                        break
                    for choice in event.get("choices", []):
                        delta = choice.get("delta", {})
                        if (delta.get("reasoning_content") or "") + (delta.get("content") or ""):
                            record["times"].append(time.time())
                        record["reasoning"] += delta.get("reasoning_content") or ""
                        record["content"] += delta.get("content") or ""
        except Exception as error:
            record["error"] = str(error)
        record["done"] = time.time()
        record["digest"] = digest(record["reasoning"], record["content"])


def digest(reasoning, content):
    return hashlib.sha256((reasoning + "\0" + content).encode()).hexdigest()[:12]


def show(label, answer):
    if "error" in answer:
        print("RESULT %s: ERROR %s" % (label, answer["error"]), flush=True)
        return
    print("RESULT %s: %d tokens %.1f s (%.1f tok/s), prompt %d, cached %d%s %r %s" % (
        label, answer["tokens"], answer["wall"], answer["tokens"] / max(answer["wall"], 1e-9),
        answer["prompt"], answer["cached"], " (cut)" if answer["cut"] else "", answer["head"],
        answer["digest"]), flush=True)


def against(name, digests, args):
    """Writes `digests` to --out and compares them with --baseline; true when they agree."""
    if args.out:
        with open(args.out, "w") as out:
            json.dump(digests, out)
    if not args.baseline:
        return True
    with open(args.baseline) as baseline:
        old = json.load(baseline)
    same = old == digests
    print("CHECK %s equals the baseline %s: %s%s" % (
        name, args.baseline, same, "" if same else " (%s vs %s)" % (old, digests)), flush=True)
    return same


# The first check's probes: FIRST_PROBES cold prompts of FIRST_IDS ids each, past a rows step
# (64 rows), so each prompt prefills as a bulk chunk. The prefill's last row and a decode step
# round apart, so they agree to FIRST_TOLERANCE nats on average over the probes, not to the bit.
# Measured 2026-12-07 (D256): Qwen4 and Qwen3.8 0.000 (their chunks keep a step's bits), Inkling
# 0.046, GLM 0.089, DeepSeek 0.142; Inkling's head reading another row's block summaries 0.868.
FIRST_PROBES = 16
FIRST_IDS = 200
FIRST_TOLERANCE = 0.3


def complete(server, path, body):
    """One answer of `path` on the server, or its error."""
    request = urllib.request.Request(
        server.base + path,
        data=json.dumps(dict(body, model=server.model)).encode(),
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=1800) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        return {"error": "%s %s" % (error.code, error.read()[:300])}
    except Exception as error:  # a dropped connection fails the check too
        return {"error": str(error)}


def first(server, args):
    """A prompt's first token from its prefill's last row against the same token from a decode
    step: each probe's prompt scores the id after it from the prefill's last row, and the prompt
    less its last id, forced through that id and the next, scores the same id from a decode step.
    Each probe opens with a line of its own, so no probe's prefix is cached."""
    with open(args.long, errors="replace") as text:
        long = text.read()
    if len(long) < 4000:
        print("CHECK first: the --long file holds %d characters, fewer than a probe's 4000" %
              len(long), flush=True)
        return False
    gaps = []
    for probe in range(FIRST_PROBES):
        start = (probe * 1500) % (len(long) - 3000)
        prompt = "Passage %s:\n%s" % (uuid.uuid4().hex, long[start:start + 3000])
        tokens = complete(server, "/tokenize", {"prompt": prompt})
        ids = tokens.get("tokens", [])
        if "error" in tokens or len(ids) <= FIRST_IDS:
            print("CHECK first probe %d: %d ids from /tokenize, %s" % (
                probe, len(ids), tokens.get("error", "too few")), flush=True)
            return False
        ids = ids[:FIRST_IDS + 1]
        prefill = complete(server, "/v1/completions", {
            "prompt": ids[:FIRST_IDS], "forced_tokens": [ids[FIRST_IDS]], "max_tokens": 1,
            "temperature": 0, "logprobs": 1})
        decode = complete(server, "/v1/completions", {
            "prompt": ids[:FIRST_IDS - 1], "forced_tokens": ids[FIRST_IDS - 1:],
            "max_tokens": 2, "temperature": 0, "logprobs": 1})
        if "error" in prefill or "error" in decode:
            error = prefill.get("error") or decode.get("error")
            if probe == 0 and "forced_tokens" in error:
                print("RESULT first: SKIP, the server scores no forced tokens: %s" % error,
                      flush=True)
                return True
            print("CHECK first probe %d: %s" % (probe, error), flush=True)
            return False
        a = prefill["choices"][0]["logprobs"]["token_logprobs"][0]
        b = decode["choices"][0]["logprobs"]["token_logprobs"][1]
        gaps.append(abs(a - b))
        print("RESULT first probe %d: prefill %.4f decode %.4f" % (probe, a, b), flush=True)
    mean = sum(gaps) / len(gaps)
    ok = mean <= FIRST_TOLERANCE
    print("CHECK first: mean |prefill - decode| %.4f nats over %d probes (max %.4f), within %.2f: %s"
          % (mean, len(gaps), max(gaps), FIRST_TOLERANCE, ok), flush=True)
    return ok


def lanes(server, args, sampled):
    name = "lanes sampled" if sampled else "lanes"
    extra = SAMPLED if sampled else None
    ask = lambda i: server.ask([{"role": "user", "content": TOPICS[i]}], 192, extra)
    ok = True
    ask(0)  # warm up
    alone = []
    for i in range(len(TOPICS)):
        answer = ask(i)
        show("%s alone c%d" % (name, i), answer)
        alone.append(answer)
        ok &= "error" not in answer
    rate = sum(a.get("tokens", 0) for a in alone) / max(sum(a["wall"] for a in alone), 1e-9)
    print("RESULT %s alone: %.1f tok/s" % (name, rate), flush=True)
    for run in (1, 2):
        started = time.time()
        with cf.ThreadPoolExecutor(len(TOPICS)) as pool:
            together = list(pool.map(ask, range(len(TOPICS))))
        wall = time.time() - started
        for i, answer in enumerate(together):
            show("%s together%d c%d" % (name, run, i), answer)
            same = answer.get("digest") == alone[i].get("digest")
            print("CHECK %s together%d c%d equals alone: %s" % (name, run, i, same), flush=True)
            ok &= same
        total = sum(a.get("tokens", 0) for a in together)
        print("RESULT %s four at once run %d: %d tokens in %.1f s = %.1f tok/s" % (
            name, run, total, wall, total / wall), flush=True)
    ok &= against(name, [a.get("digest") for a in alone], args)
    return ok


def pause(times, lo, hi):
    """The longest gap between deltas over [lo, hi], the gaps spanning its ends included."""
    points = [t for t in times if t < lo][-1:] + [t for t in times if lo <= t <= hi]
    points += [t for t in times if t > hi][:1]
    return max((b - a for a, b in zip(points, points[1:])), default=0.0)


def interleave(server, args):
    with open(args.long, errors="replace") as text:
        prompt = text.read()[: args.chars] + "\n\nIn two sentences, what is the text above about?"
    ok = True
    server.stream("Say hello.", 4, {})  # warm up
    records = [{} for _ in DECODERS]
    threads = [threading.Thread(target=server.stream, args=(p, 320, r))
               for p, r in zip(DECODERS, records)]
    for thread in threads:
        thread.start()
    started = time.time()
    while time.time() - started < 600 and not all(
            len(r.get("times", [])) >= 8 or "error" in r for r in records):
        time.sleep(0.05)
    long = {}
    server.stream(prompt, 48, long)
    for thread in threads:
        thread.join()
    first = long["times"][0] if long.get("times") else long["done"]
    ttft = first - long["sent"]
    print("RESULT interleave long: %d chars, first token %.2f s, %r %s %s" % (
        len(prompt), ttft, long.get("content", "")[:60].replace("\n", " "), long.get("digest"),
        long.get("error", "")), flush=True)
    ok &= "error" not in long
    worst = 0.0
    for i, record in enumerate(records):
        gap = pause(record.get("times", []), long["sent"], first)
        worst = max(worst, gap)
        print("RESULT interleave d%d: %d deltas, longest pause while the long prompt filled "
              "%.2f s %s %s" % (i, len(record.get("times", [])), gap, record.get("digest"),
                                record.get("error", "")), flush=True)
        ok &= "error" not in record
    print("RESULT interleave pause: %.2f s (the long prompt's first token %.2f s)" % (worst, ttft),
          flush=True)
    alone = []
    for i, content in enumerate(DECODERS):
        record = {}
        server.stream(content, 320, record)
        same = record.get("digest") == records[i].get("digest")
        print("CHECK interleave d%d together equals alone: %s" % (i, same), flush=True)
        ok &= same
        alone.append(record.get("digest"))
    ok &= against("interleave", {"long": long.get("digest"),
                                 "together": [r.get("digest") for r in records],
                                 "alone": alone}, args)
    return ok


def turns(server, args):
    ok = True
    for thinking, mode in ((False, "plain"), (True, "think"), (True, "think-dropped")):
        dropped = mode == "think-dropped"
        extra = {"chat_template_kwargs": {"thinking": thinking, "enable_thinking": thinking}}
        for shape, count in (("alone", 1), ("four", len(TURN_TOPICS))):
            label = "turns %s %s" % (mode, shape)

            def first(i):
                opening = {"role": "user",
                           "content": "Run %s. %s" % (uuid.uuid4().hex[:12], TURN_TOPICS[i])}
                return opening, server.ask([opening], 1024, extra)

            def second(pair):
                (opening, answer), suffix = pair
                reply = {"role": "assistant", "content": answer["said"][1]}
                if answer["said"][0] and not dropped:
                    reply["reasoning_content"] = answer["said"][0]
                return server.ask([opening, reply, {"role": "user", "content": FOLLOW}], 1024,
                                  extra)

            with cf.ThreadPoolExecutor(count) as pool:
                firsts = list(pool.map(first, range(count)))
            if any("error" in answer for _, answer in firsts):
                print("CHECK %s: a first turn failed => FAIL" % label, flush=True)
                ok = False
                continue
            with cf.ThreadPoolExecutor(count) as pool:
                continued = list(pool.map(second, [(f, None) for f in firsts]))
            with cf.ThreadPoolExecutor(count) as pool:
                cold = list(pool.map(second, [(f, None) for f in firsts]))
            # A rerun is cold only if no kept lane serves it. An arm whose point sits short of
            # its prompt's end (Dory's) rewinds a repeated prompt onto its own lane, so evict the
            # kept lanes with unrelated prompts (the pool renews its oldest) and ask again.
            evicted = 0
            for flood in (2 * len(TURN_TOPICS), 4 * len(TURN_TOPICS), 8 * len(TURN_TOPICS)):
                warm = [i for i, c2 in enumerate(cold) if c2.get("cached", 0) > 0]
                if not warm:
                    break
                for _ in range(flood):
                    server.ask([{"role": "user", "content": "Evict %s." % uuid.uuid4().hex}], 1,
                               extra)
                evicted += flood
                with cf.ThreadPoolExecutor(len(warm)) as pool:
                    again = list(pool.map(second, [(firsts[i], None) for i in warm]))
                for i, c2 in zip(warm, again):
                    cold[i] = c2
            notes, passed = [], True
            for i, ((_, a1), a2, c2) in enumerate(zip(firsts, continued, cold)):
                for turn, answer in (("t1", a1), ("t2", a2), ("t2 cold", c2)):
                    show("%s c%d %s" % (label, i, turn), answer)
                if "error" in a2 or "error" in c2:
                    passed = False
                    notes.append("c%d ERROR" % i)
                    continue
                # Past the first prompt: the lane held the reply too. Exactly the first prompt: it
                # went back to that prompt's end, which a re-rendered reply asks for. One short:
                # it went back there and the next turn's rendering merged the prompt's last id
                # with the text after it, which the host forwards as its own ids (by text).
                extended = a2["cached"] > a1["prompt"]
                exact = a1["prompt"] > 0 and a2["cached"] == a1["prompt"]
                merged = a1["prompt"] > 1 and a2["cached"] == a1["prompt"] - 1
                rewound = exact or merged
                # A template that writes a past reply back without its reasoning (Dory's
                # truncate_history_thinking) makes a thinking turn a think-dropped one: the next
                # prompt is shorter than the first prompt and the reply it would hold whole.
                trimmed = bool(a1["said"][0]) and a2["prompt"] < a1["prompt"] + a1["tokens"]
                hit = extended or (rewound and (dropped or trimmed or a1["cut"]))
                equal = a2["said"] == c2["said"]
                passed &= hit and c2["cached"] == 0 and (equal or not args.strict)
                verdict = (
                    "HIT" if extended else "REWOUND" if exact else "REWOUND+" if merged else "MISS"
                )
                notes.append("c%d %s cached %d of %d (t1 %d%s), cold cached %d, %s" % (
                    i, verdict if hit else verdict + " (MISS)", a2["cached"], a2["prompt"],
                    a1["prompt"],
                    ", cut" if a1["cut"] else ", reasoning dropped by the template"
                    if trimmed and not dropped else "", c2["cached"],
                    "equal to cold" if equal else "differs from cold"))
                if not hit:
                    # The first reply's edges, where a re-rendering most often parts from the
                    # ids the server holds (stripped whitespace, an unfinished character).
                    reasoning, content = a1["said"]
                    print("MISS %s c%d: reasoning tail %r, content head %r, tail %r" % (
                        label, i, (reasoning or "")[-40:], content[:40], content[-40:]),
                        flush=True)
            if evicted:
                notes.append("cold after %d evicting prompts" % evicted)
            print("CHECK %s: %s => %s" % (label, "; ".join(notes), "PASS" if passed else "FAIL"),
                  flush=True)
            ok &= passed
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("check", choices=["first", "lanes", "interleave", "turns", "all"])
    parser.add_argument("port", type=int)
    parser.add_argument("--sampled", action="store_true", help="lanes: seeded sampling")
    parser.add_argument("--long", help="first, interleave: the long prompt's text file")
    parser.add_argument("--chars", type=int, default=60000, help="interleave: its length")
    parser.add_argument("--strict", action="store_true",
                        help="turns: a continued answer must equal the cold one")
    parser.add_argument("--out", help="write the check's digests here (one check only)")
    parser.add_argument("--baseline", help="the digests an earlier run wrote (one check only)")
    args = parser.parse_args()
    if args.check in ("first", "interleave", "all") and not args.long:
        parser.error("%s needs --long" % args.check)
    if args.check == "all" and (args.out or args.baseline):
        parser.error("--out and --baseline name one check's digests; run the checks one by one")
    server = Server(args.port)
    print("RESULT model %s on port %d" % (server.model, args.port), flush=True)
    runs = {
        "first": [("first", lambda: first(server, args))],
        "lanes": [("lanes", lambda: lanes(server, args, args.sampled))],
        "interleave": [("interleave", lambda: interleave(server, args))],
        "turns": [("turns", lambda: turns(server, args))],
    }
    runs["all"] = [
        ("first", lambda: first(server, args)),
        ("lanes", lambda: lanes(server, args, False)),
        ("lanes sampled", lambda: lanes(server, args, True)),
        ("interleave", lambda: interleave(server, args)),
        ("turns", lambda: turns(server, args)),
    ]
    every = True
    for name, run in runs[args.check]:
        ok = run()
        print("VERDICT %s %s" % (name, "PASS" if ok else "FAIL"), flush=True)
        every &= ok
    sys.exit(0 if every else 1)


if __name__ == "__main__":
    main()
