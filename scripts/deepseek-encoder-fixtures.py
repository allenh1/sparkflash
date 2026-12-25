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

"""Prompts each DeepSeek-V4.1 release's own encoder builds for a set of chat requests.

Every release ships its own encoding/encoding.py (reference/encoding for the first release,
reference/encoding-1017 for 1017), and the server's prompt port follows the one its checkpoint
ships. This script runs a release's encoder on chat requests the way the server's seam reads them
(the vLLM deepseek_v41 wrapper's rules: string content, tools on the first system message,
reasoning_effort from chat_template_kwargs or the top level, "none" turns thinking off) and writes
each request with the prompt text the encoder builds, or the encoder's refusal.

    python3 -I scripts/deepseek-encoder-fixtures.py reference/encoding-1017 \
        --out proof/prompt/deepseek-encoder/v41-1017.json

Standard library only; the encoder is loaded from the given directory by path.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


def load_encoder(directory: Path):
    spec = importlib.util.spec_from_file_location("deepseek_encoding", directory / "encoding.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

READ_FILE = {
    "type": "function",
    "namespace": {"name": "fs", "description": "Files on the user's machine."},
    "function": {
        "name": "read",
        "description": "Read a file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def call(call_id, name, arguments, **extra):
    entry = {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }
    entry.update(extra)
    return entry


AGENT_LOOP = [
    {"role": "user", "content": "What should I wear in Paris and Oslo today?"},
    {
        "role": "assistant",
        "reasoning_content": "I need the weather in both cities.",
        "content": "",
        "tool_calls": [
            call("c1", "get_weather", {"city": "Paris"}),
            call("c2", "get_weather", {"city": "Oslo"}),
        ],
    },
    {"role": "tool", "tool_call_id": "c2", "content": "Oslo: 2C, snow"},
    {"role": "tool", "tool_call_id": "c1", "content": "Paris: 14C, cloudy"},
    {
        "role": "assistant",
        "reasoning_content": "Paris is mild, Oslo is cold.",
        "content": "A light coat for Paris and a heavy one for Oslo.",
    },
    {"role": "user", "content": "And tomorrow?"},
    {
        "role": "assistant",
        "reasoning_content": "Check tomorrow for Paris first.",
        "content": "",
        "tool_calls": [call("c3", "get_weather", {"city": "Paris"})],
    },
    {"role": "tool", "tool_call_id": "c3", "content": "Paris tomorrow: 9C, rain"},
]

CASES = [
    ("default effort", {"messages": [{"role": "user", "content": "Hello"}]}),
    (
        "system prompt and effort low",
        {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hello"},
            ],
            "reasoning_effort": "low",
        },
    ),
    ("effort high", {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "high"}),
    ("effort max", {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "max"}),
    ("effort xhigh", {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "xhigh"}),
    ("effort medium", {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "medium"}),
    ("effort 33", {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": 33}),
    (
        "effort in kwargs",
        {"messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"reasoning_effort": "low"}},
    ),
    ("effort none", {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "none"}),
    (
        "chat mode multi-turn",
        {
            "messages": [
                {"role": "user", "content": "One"},
                {"role": "assistant", "content": "Two", "reasoning_content": "count"},
                {"role": "user", "content": "Three"},
            ],
            "chat_template_kwargs": {"thinking": False},
        },
    ),
    (
        "thinking multi-turn drops earlier reasoning",
        {
            "messages": [
                {"role": "user", "content": "One"},
                {"role": "assistant", "content": "Two", "reasoning_content": "count"},
                {"role": "user", "content": "Three"},
            ]
        },
    ),
    ("agent loop without tools offered", {"messages": AGENT_LOOP}),
    ("agent loop with tools offered", {"messages": AGENT_LOOP, "tools": [WEATHER]}),
    (
        "agent loop keeping thinking",
        {"messages": AGENT_LOOP, "chat_template_kwargs": {"drop_thinking": False}},
    ),
    (
        "agent loop then a mid-conversation system message",
        {"messages": AGENT_LOOP + [{"role": "system", "content": "Answer in French."}]},
    ),
    (
        "namespaced tool",
        {
            "messages": [
                {"role": "user", "content": "Read notes.txt"},
                {
                    "role": "assistant",
                    "reasoning_content": "Read it.",
                    "content": "",
                    "tool_calls": [call("r1", "fs::read", {"path": "notes.txt"})],
                },
                {"role": "tool", "tool_call_id": "r1", "content": "buy milk"},
            ],
            "tools": [READ_FILE],
        },
    ),
    (
        "namespace on the call",
        {
            "messages": [
                {"role": "user", "content": "Read notes.txt"},
                {
                    "role": "assistant",
                    "reasoning_content": "Read it.",
                    "content": "",
                    "tool_calls": [call("r1", "read", {"path": "notes.txt"}, namespace="fs")],
                },
                {"role": "tool", "tool_call_id": "r1", "content": "buy milk"},
            ],
            "tools": [READ_FILE],
        },
    ),
    (
        "string namespace on a tool",
        {
            "messages": [{"role": "user", "content": "Weather?"}],
            "tools": [dict(WEATHER, namespace="wx")],
        },
    ),
    (
        "tool name with two separators",
        {
            "messages": [{"role": "user", "content": "Weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": dict(WEATHER["function"], name="a::b::get_weather"),
                }
            ],
        },
    ),
    (
        "conflicting namespaces on a call",
        {
            "messages": [
                {"role": "user", "content": "Read notes.txt"},
                {
                    "role": "assistant",
                    "reasoning_content": "Read it.",
                    "content": "",
                    "tool_calls": [call("r1", "fs::read", {"path": "notes.txt"}, namespace="web")],
                },
                {"role": "tool", "tool_call_id": "r1", "content": "buy milk"},
            ],
            "tools": [READ_FILE],
        },
    ),
]


def truthy(value):
    return bool(value)


def normalize(request):
    """The seam's reading of a request (TokenizerSeam::encode_chat before the encoder)."""
    messages = []
    for message in request["messages"]:
        entry = {"role": message["role"]}
        if message.get("content") is not None:
            entry["content"] = message["content"]
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if isinstance(reasoning, str):
            entry["reasoning_content"] = reasoning
        if message.get("tool_calls") is not None:
            entry["tool_calls"] = copy.deepcopy(message["tool_calls"])
        if isinstance(message.get("tool_call_id"), str):
            entry["tool_call_id"] = message["tool_call_id"]
        messages.append(entry)
    tools = request.get("tools")
    if tools:
        for message in messages:
            if message["role"] == "system":
                message["tools"] = copy.deepcopy(tools)
                break
        else:
            messages.insert(0, {"role": "system", "content": "", "tools": copy.deepcopy(tools)})
    kwargs = dict(request.get("chat_template_kwargs") or {})
    if request.get("reasoning_effort") is not None:
        effort = request["reasoning_effort"]
        kwargs["reasoning_effort"] = effort
        kwargs.setdefault("enable_thinking", effort != "none")
    if "thinking" not in kwargs and "enable_thinking" not in kwargs:
        thinking = True
    else:
        thinking = truthy(kwargs.get("thinking")) or truthy(kwargs.get("enable_thinking"))
    drop_thinking = truthy(kwargs["drop_thinking"]) if "drop_thinking" in kwargs else True
    effort = kwargs.get("reasoning_effort")
    if effort == "none":
        thinking = False
        effort = None
    return messages, thinking, drop_thinking, effort


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("encoder", type=Path, help="directory holding the release's encoding.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    encoder = load_encoder(args.encoder)
    digest = hashlib.sha256((args.encoder / "encoding.py").read_bytes()).hexdigest()
    cases = []
    for name, request in CASES:
        messages, thinking, drop_thinking, effort = normalize(request)
        case = {"name": name, "request": request}
        try:
            case["prompt"] = encoder.encode_messages(
                messages,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=drop_thinking,
                reasoning_effort=effort,
            )
        except (AssertionError, ValueError, KeyError, TypeError) as error:
            case["refused"] = f"{type(error).__name__}: {error}"
        cases.append(case)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"encoder_sha256": digest, "cases": cases}, ensure_ascii=False, indent=1) + "\n"
    )
    print(f"{args.out}: {len(cases)} cases, encoder {digest[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
