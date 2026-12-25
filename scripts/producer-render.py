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
#
# The Jinja environment, the tojson filter, the {% generation %} tag, the template search order,
# the named-template choice and continue_final_message's trimming below reproduce Hugging Face
# Transformers' chat-template path (src/transformers/utils/chat_template_utils.py and
# tokenization_utils_base.py at revision 42efcfde46e668067a74bbd439d33f107b4a7c6c, the revision
# scripts/producer-capture.py cites; Copyright The HuggingFace Team, Apache License 2.0; see
# NOTICE). It is written for this repository, not copied, so it runs with jinja2 alone on a host
# without transformers.
"""producer-render.py: a checkpoint's own chat template, rendered over the prompt corpus.

Milestone 6, line P (D173): a checkpoint that ships a chat template is served with it. This
script is the producer's side of the proof. It renders every case of proof/prompt/corpus.json with
the checkpoint's template, the way the producer's tooling renders it, and writes one JSON line per
case: {"id", "text"} or {"id", "refused"}. Text only: the Rust tokenizer turns text into ids, so
both sides share one tokenizer.

  scripts/producer-render.py render --checkpoint DIR --corpus proof/prompt/corpus.json \
      [--now EPOCH_SECONDS] [--out FILE]
  scripts/producer-render.py fixture --checkpoint DIR --corpus proof/prompt/corpus.json \
      --release NAME [--now EPOCH_SECONDS] --out proof/prompt/producer/NAME.json
  scripts/producer-render.py selftest

`fixture` writes the committed form the gate (crates/sparkflash-api/tests/prompt_corpus.rs)
holds the server to: each case's text as a SHA-256, or its refusal, with the template's and
tokenizer_config.json's hashes naming which release files it was rendered from.

The request-to-template mapping (which request members reach the template, and how messages are
normalised) is the server's contract, stated once in proof/prompt/request-mapping.json and read
here; the Rust side (crates/sparkflash-api/src/template_codec.rs) reads the same file.

Needs jinja2 (3.1.x). It refuses without it rather than fall back.
"""

import argparse
import copy
import datetime
import hashlib
import json
import os
import sys

try:
    import jinja2
    from jinja2 import nodes
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment
except ImportError:  # pragma: no cover - the refusal is the behaviour
    sys.exit("producer-render.py needs jinja2 3.1 (pip install 'jinja2>=3.1,<3.2'); it never falls back")

HERE = os.path.dirname(os.path.abspath(__file__))
MAPPING = os.path.join(HERE, "..", "proof", "prompt", "request-mapping.json")
TEMPLATE_FILES = ["chat_template.jinja", "chat_template.json", "tokenizer_config.json"]
SPECIAL_TOKEN_KEYS = ["bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"]


class Refused(Exception):
    """The request is refused: the template raised, or the mapping refuses it by name."""


class AssistantTracker(Extension):
    """{% generation %}...{% endgeneration %}: renders its body unchanged."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def environment(now):
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[AssistantTracker, loopcontrols]
    )

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def strftime_now(fmt):
        return datetime.datetime.fromtimestamp(now, datetime.timezone.utc).strftime(fmt)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env


def token_text(value):
    if isinstance(value, dict):
        return value.get("content")
    return value


def read_templates(directory):
    """(default, named, file) from the first template source present, as the producer reads it."""
    for name in TEMPLATE_FILES:
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        if name.endswith(".jinja"):
            with open(path, encoding="utf-8") as f:
                default = f.read()
            named = {}
            extra = os.path.join(directory, "additional_chat_templates")
            if os.path.isdir(extra):
                for entry in sorted(os.listdir(extra)):
                    if entry.endswith(".jinja"):
                        with open(os.path.join(extra, entry), encoding="utf-8") as f:
                            named[entry[: -len(".jinja")]] = f.read()
            return default, named, path
        with open(path, encoding="utf-8") as f:
            value = json.load(f).get("chat_template")
        if value is None:
            continue
        if isinstance(value, str):
            return value, {}, path
        default, named = None, {}
        for entry in value:
            if entry["name"] == "default":
                default = entry["template"]
            else:
                named[entry["name"]] = entry["template"]
        return default, named, path
    return None, {}, None


def special_tokens(directory):
    path = os.path.join(directory, "tokenizer_config.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    out = {}
    for key in SPECIAL_TOKEN_KEYS:
        text = token_text(config.get(key))
        if text is not None:
            out[key] = text
    extra = config.get("additional_special_tokens")
    if extra:
        out["additional_special_tokens"] = [token_text(t) for t in extra]
    return out


def select(default, named, requested, tools):
    if requested is not None:
        if requested == "default" and default is not None:
            return default
        if requested in named:
            return named[requested]
        raise Refused(f"chat template {requested!r} is not shipped")
    if tools and "tool_use" in named:
        return named["tool_use"]
    if default is None:
        raise Refused("the checkpoint ships no default chat template")
    return default


def content_format(template, env):
    """'parts' when the template renders text from a list of parts, else 'text'.

    A template that prints the list whole (its Python repr) reads content as text."""
    probe = [{"role": "user", "content": [{"type": "text", "text": "PROBE"}]}]
    try:
        out = env.from_string(template).render(messages=probe, tools=None, documents=None, add_generation_prompt=True)
    except Exception:
        return "text"
    return "parts" if "PROBE" in out and "'type'" not in out else "text"


def normalise_messages(messages, template, fmt, mapping):
    names_developer = "developer" in template
    out = []
    for message in copy.deepcopy(messages):
        if message.get("role") == "developer" and not names_developer:
            message["role"] = mapping["developer_role_without_template_support"]
        for alias, field in mapping["message_aliases"].items():
            if alias in message and field not in message:
                message[field] = message[alias]
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    function["arguments"] = json.loads(arguments)
                except ValueError:
                    pass
        content = message.get("content")
        if isinstance(content, list):
            texts, parts = [], []
            for part in content:
                kind = part.get("type")
                if kind in mapping["text_part_types"]:
                    texts.append(part.get("text", ""))
                    parts.append({"type": "text", "text": part.get("text", "")})
                elif kind in mapping["image_part_types"]:
                    if fmt == "text":
                        raise Refused("image content needs a template that reads content parts")
                    parts.append({"type": "image"})
                else:
                    raise Refused(f"content part type {kind!r} is not supported")
            message["content"] = parts if fmt == "parts" else "\n".join(texts)
        out.append(message)
    return out


def render_case(directory, body, now, mapping):
    default, named, _ = read_templates(directory)
    kwargs = dict(body.get("chat_template_kwargs") or {})
    tools = body.get("tools")
    template = select(default, named, kwargs.pop("chat_template", None), tools)
    env = environment(now)
    fmt = content_format(template, env)
    add_generation_prompt = kwargs.pop("add_generation_prompt", body.get("add_generation_prompt", True))
    continue_final = kwargs.pop("continue_final_message", body.get("continue_final_message", False))
    if continue_final and add_generation_prompt:
        raise Refused(
            "continue_final_message and add_generation_prompt are not compatible. Use continue_final_message "
            "when you want the model to continue the final message, and add_generation_prompt when you want to "
            "add a header that will prompt it to start a new assistant message instead."
        )
    variables = special_tokens(directory)
    for member in mapping["request_members_as_variables"]:
        if member in body and body[member] is not None:
            variables[member] = body[member]
    variables.update(kwargs)
    messages = normalise_messages(body["messages"], template, fmt, mapping)
    try:
        text = env.from_string(template).render(
            messages=messages,
            tools=tools,
            documents=body.get("documents"),
            add_generation_prompt=add_generation_prompt,
            **variables,
        )
    except jinja2.exceptions.TemplateError as error:
        if type(error) is jinja2.exceptions.TemplateError:
            raise Refused(str(error))
        raise
    if continue_final:
        final = messages[-1]["content"]
        if isinstance(final, list):
            final = next((p["text"] for p in reversed(final) if "text" in p), None)
            if final is None:
                raise Refused("continue_final_message is set but the final message has no text to continue")
        if final.strip() not in text:
            raise Refused("continue_final_message is set but the final message does not appear in the rendered chat")
        at = text.rindex(final.strip())
        if text[at : at + len(final.lstrip())] == final:
            text = text[: at + len(final.lstrip())]
        else:
            text = text[: at + len(final.strip())]
    return text


def load_mapping():
    with open(MAPPING, encoding="utf-8") as f:
        mapping = json.load(f)
    if mapping.get("schema") != "sparkflash-request-mapping/1":
        sys.exit(f"{MAPPING}: unknown schema {mapping.get('schema')!r}")
    return mapping


def cmd_render(args):
    mapping = load_mapping()
    with open(args.corpus, encoding="utf-8") as f:
        corpus = json.load(f)
    if corpus.get("schema") != "sparkflash-prompt-corpus/1":
        sys.exit(f"{args.corpus}: unknown schema {corpus.get('schema')!r}")
    _, _, source = read_templates(args.checkpoint)
    if source is None:
        sys.exit(f"{args.checkpoint} ships no chat template (searched {', '.join(TEMPLATE_FILES)})")
    out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
    print(json.dumps({"template": os.path.basename(source), "jinja2": jinja2.__version__, "now": args.now}), file=sys.stderr)
    for case in corpus["cases"]:
        try:
            record = {"id": case["id"], "text": render_case(args.checkpoint, case["body"], args.now, mapping)}
        except Refused as refusal:
            record = {"id": case["id"], "refused": str(refusal)}
        print(json.dumps(record, ensure_ascii=False), file=out)
    if out is not sys.stdout:
        out.close()


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def cmd_fixture(args):
    mapping = load_mapping()
    with open(args.corpus, encoding="utf-8") as f:
        corpus = json.load(f)
    if corpus.get("schema") != "sparkflash-prompt-corpus/1":
        sys.exit(f"{args.corpus}: unknown schema {corpus.get('schema')!r}")
    _, _, source = read_templates(args.checkpoint)
    if source is None:
        sys.exit(f"{args.checkpoint} ships no chat template (searched {', '.join(TEMPLATE_FILES)})")
    config = os.path.join(args.checkpoint, "tokenizer_config.json")
    cases = []
    for case in corpus["cases"]:
        try:
            text = render_case(args.checkpoint, case["body"], args.now, mapping)
            cases.append({"id": case["id"], "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()})
        except Refused as refusal:
            cases.append({"id": case["id"], "refused": str(refusal)})
    fixture = {
        "schema": "sparkflash-prompt-producer/1",
        "release": args.release,
        "template": os.path.basename(source),
        "template_sha256": sha256_file(source),
        "tokenizer_config_sha256": sha256_file(config) if os.path.isfile(config) else None,
        "renderer": f"scripts/producer-render.py, jinja2 {jinja2.__version__}",
        "now": args.now,
        "cases": cases,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(fixture, f, ensure_ascii=False, indent=1)
        f.write("\n")


def cmd_selftest(_args):
    import tempfile

    mapping = load_mapping()
    checks = []

    def check(name, got, want):
        checks.append((name, got == want, got, want))

    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "chat_template.jinja"), "w") as f:
            f.write(
                "{% for m in messages %}\n  {% if m.role == 'user' %}\n<u>{{ m.content }}</u>\n  {% else %}\n"
                "{% generation %}<a>{{ m.content }}</a>{% endgeneration %}\n  {% endif %}\n{% endfor %}\n"
                "{%- if add_generation_prompt %}<a>{% endif %}{% if bad is defined %}{{ raise_exception('bad: ' ~ bad) }}{% endif %}"
                "{% for i in range(5) %}{% if i == 2 %}{% break %}{% endif %}{% endfor %}"
            )
        body = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
        # trim_blocks also eats the newline after {% endgeneration %}.
        check("trim-lstrip-generation", render_case(d, body, 0, mapping), "<u>hi</u>\n<a>yo</a><a>")
        try:
            render_case(d, dict(body, chat_template_kwargs={"bad": 1}), 0, mapping)
            check("raise-exception", "rendered", "refused")
        except Refused as refusal:
            check("raise-exception", str(refusal), "bad: 1")
        cont = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo "}],
                "continue_final_message": True, "add_generation_prompt": False}
        # The template kept the trailing space, so the cut keeps it too.
        check("continue-final", render_case(d, cont, 0, mapping), "<u>hi</u>\n<a>yo ")
    env = environment(0)
    check("tojson", env.from_string("{{ x | tojson }}").render(x={"é": [1.0, None]}), '{"é": [1.0, null]}')
    check("strftime", env.from_string("{{ strftime_now('%Y-%m-%d') }}").render(), "1970-01-01")
    failed = [c for c in checks if not c[1]]
    for name, ok, got, want in checks:
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": got {got!r}, want {want!r}"))
    sys.exit(1 if failed else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    render = sub.add_parser("render")
    render.add_argument("--checkpoint", required=True)
    render.add_argument("--corpus", required=True)
    render.add_argument("--now", type=int, default=0, help="the instant strftime_now reads, seconds since the epoch (UTC)")
    render.add_argument("--out")
    render.set_defaults(run=cmd_render)
    fixture = sub.add_parser("fixture")
    fixture.add_argument("--checkpoint", required=True)
    fixture.add_argument("--corpus", required=True)
    fixture.add_argument("--release", required=True)
    fixture.add_argument("--now", type=int, default=0, help="the instant strftime_now reads, seconds since the epoch (UTC)")
    fixture.add_argument("--out", required=True)
    fixture.set_defaults(run=cmd_fixture)
    selftest = sub.add_parser("selftest")
    selftest.set_defaults(run=cmd_selftest)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
