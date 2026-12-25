#!/usr/bin/env bash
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

# The first-reference gate for one serving arm.
#
# The arm's generated conformance checks run first, then its served checks
# (scripts/served-gate.py all), then the first numerics reference is captured with
# scripts/numerics.py. The numerics tool writes the reference the registry expects from the
# server's numerics identity; this script does not duplicate the registry rules.
#
# The served gate takes a port and the numerics capture takes a URL. --port N and
# --url http://127.0.0.1:N name the same server; passing two that disagree is refused, so the
# verdict and the written reference always describe one process.
#
# An arm with an unwaived PartExec gap is NOT refused here yet: neither this script nor
# scripts/numerics.py reads the arm's catalogue, so a capture succeeds for such an arm.
# docs/engine/04-onboarding.md mechanism 6 describes the refusal as planned, not built.
#
# The conformance checks boot the arm's own fixture, not a served server:
#   dense     a checkpoint no arm names: the base parity gate (sparkflash-cli tests/base_parity.rs)
#             serves every derived fixture on the base beside the host reference and needs
#             SPARKFLASH_CUBINS and SPARKFLASH_GATE_KV_POOL (the pool, host:port, each fixture
#             resumes from; "off" skips that leg by name). The served checks then run against
#             SPARKFLASH_CONFORMANCE_CHECKPOINT, or the synthetic checkpoint this script writes
#             with scripts/dense-synthetic-checkpoint.py from SPARKFLASH_TOKENIZER_DIR (or
#             --fixture), served on the base by the operator. A named path that is not a
#             directory is refused
#   GLM       the synthetic small checkpoint the arm writes
#   Qwen      the synthetic tiny checkpoint the arm writes
#   Inkling   the tiny source fixture the device tests share
# A check with no fixture on this host prints NEEDS-FIXTURE and fails the gate; it never passes
# silently. TP 1 = TP 2 = TP 4 runs each arm's TP 2 and TP 4 as an in-process group on this one
# host (sparkflash_runtime::local_group); an arm whose fixture cannot split prints SKIP with the
# reason. A served group on one host is scripts/one-host-group.sh.
#
# The conformance command runs every test target of the crate, not only its lib: a released arm
# writes its generated checks in its lib (the conformance! invocation), an emitted crate in
# tests/conformance.rs, and --lib would run none of an emitted crate's.
#
# The default is --dry-run on every host: the script prints the exact commands it would run and
# touches nothing. Pass --apply on the serving host to execute them.
#
# Device-test recipe on the CUDA host (this is what made the one real device test runnable):
#
#   # the build emits PTX, not every cubin; assemble what it produced into a scratch directory
#   for ptx in $(find target -name '*.ptx'); do
#       ptxas -arch=sm_121a "$ptx" -o "<scratch>/$(basename "${ptx%.ptx}").cubin"
#   done
#   export SPARKFLASH_KERNEL_DIR="<scratch>"
#   # The gate runs the arm's generated conformance checks above; this recipe only
#   # assembles the cubins they load.
#
#   scripts/onboard-gate.sh <arm> [--url URL] [--port N] [--long FILE]
#                            [--reference FILE] [--model ORG/REPO] [--world N]
#                            [--evidence logprobs|text] [--strict]
#                            [--crate CRATE] [--fixture PATH]
#                            [--apply] [--force]

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# The served gate takes a port (it is loopback-only); the numerics capture takes a URL. Both are
# derived after the flags are read, so the two halves always name one server.
ARM=""
URL=""
PORT=""
LONG="$ROOT/docs/engine/04-onboarding.md"
REFERENCE=""
MODEL=""
WORLD=""
EVIDENCE="logprobs"
STRICT=""
APPLY=0
FORCE=0
CRATE=""
CRATE_GIVEN=0
FIXTURE=""

usage() {
    awk '/^# The first-reference gate/ { on = 1 } on && /^#/ { sub(/^# ?/, ""); print; next } on { exit }' "${BASH_SOURCE[0]}"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --url) URL="${2:?--url needs a value}"; shift 2 ;;
        --port) PORT="${2:?--port needs a value}"; shift 2 ;;
        --long) LONG="${2:?--long needs a path}"; shift 2 ;;
        --reference) REFERENCE="${2:?--reference needs a path}"; shift 2 ;;
        --model) MODEL="${2:?--model needs a value}"; shift 2 ;;
        --world) WORLD="${2:?--world needs a value}"; shift 2 ;;
        --evidence) EVIDENCE="${2:?--evidence needs a value}"; shift 2 ;;
        --crate) CRATE="${2:?--crate needs a crate}"; CRATE_GIVEN=1; shift 2 ;;
        --fixture) FIXTURE="${2:?--fixture needs a path}"; shift 2 ;;
        --strict) STRICT="--strict"; shift ;;
        --apply) APPLY=1; shift ;;
        --dry-run) APPLY=0; shift ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "onboard-gate: unknown option $1" >&2; usage >&2; exit 2 ;;
        *)
            if [ -n "$ARM" ]; then
                echo "onboard-gate: one arm, not two ($ARM and $1)" >&2
                exit 2
            fi
            ARM="$1"
            shift
            ;;
    esac
done

# The served gate addresses this host by port; the numerics capture addresses a URL. Derive each
# from the other so the verdict and the written reference describe the same server.
if [ -n "$URL" ]; then
    host_port="$(printf '%s' "$URL" | sed -n 's#^[A-Za-z][A-Za-z0-9+.-]*://\([^/:]*\):\([0-9]\{1,\}\)/\{0,1\}$#\1 \2#p')"
    if [ -z "$host_port" ]; then
        echo "onboard-gate: --url must be http://HOST:PORT with an explicit port" >&2
        exit 2
    fi
    url_host="${host_port% *}"
    url_port="${host_port#* }"
    case "$url_host" in
        127.0.0.1|localhost) ;;
        *)
            echo "onboard-gate: --url host $url_host is not loopback; served-gate.py reaches only this host" >&2
            exit 2
            ;;
    esac
    if [ -n "$PORT" ] && [ "$PORT" != "$url_port" ]; then
        echo "onboard-gate: --url $URL and --port $PORT name different servers" >&2
        exit 2
    fi
    PORT="$url_port"
else
    PORT="${PORT:-8000}"
    URL="http://127.0.0.1:$PORT"
fi

if [ -z "$ARM" ]; then
    usage >&2
    exit 2
fi

# The binary the gate reads ARMS through. Without a build the conformance crate must be named
# directly (`--crate`), because the crate is read from the registration; the arm is its own
# slug unless --model is supplied.
BIN="${SPARKFLASH_BIN:-}"
if [ -z "$BIN" ]; then
    if [ -x "$ROOT/target/release/sparkflash" ]; then
        BIN="$ROOT/target/release/sparkflash"
    elif [ -x "$ROOT/target/debug/sparkflash" ]; then
        BIN="$ROOT/target/debug/sparkflash"
    fi
fi

# The arm's conformance crate, read from the registration (`sparkflash arms --crate`, which
# matches a release's layout id, its served id or weight selector, or a crate's name). --crate
# names one directly, for a release no layout states yet; `runtime` is the runtime's own toy
# walk. The dense arm is a checkpoint no layout releases, whose layout the base derives: its
# conformance is the base parity gate.
RUNTIME_WALK=0
DERIVED=0
lower="$(printf '%s' "$ARM" | tr '[:upper:]' '[:lower:]')"
if [ "$lower" = "runtime" ]; then
    RUNTIME_WALK=1
fi
if [ "$lower" = "dense" ]; then
    DERIVED=1
fi
if [ -z "$CRATE" ]; then
    if [ "$RUNTIME_WALK" -eq 1 ]; then
        CRATE="sparkflash-runtime"
    elif [ -n "$BIN" ] && [ -x "$BIN" ]; then
        CRATE="$("$BIN" arms --crate "$ARM")" || {
            echo "onboard-gate: no registered arm named \"$ARM\"; pass --crate CRATE for one the" \
                "registration does not carry yet" >&2
            exit 2
        }
    else
        echo "onboard-gate: no sparkflash binary to read arm \"$ARM\"'s crate from;" \
            "build it, set SPARKFLASH_BIN, or pass --crate" >&2
        exit 2
    fi
fi

if [ -z "$MODEL" ] && [ "$RUNTIME_WALK" -eq 0 ] && [ -n "$BIN" ] && [ -x "$BIN" ]; then
    row="$("$BIN" arms --list 2>/dev/null | awk -F'|' -v want="$ARM" '
        { for (i = 1; i <= NF; i++) { gsub(/^ +| +$/, "", $i) }
          if (tolower($2) == tolower(want)) print $3 }')"
    if [ -n "$row" ]; then
        MODEL="$row"
    elif [ "$CRATE_GIVEN" -eq 0 ]; then
        # --crate already names the arm's crate; only a lookup the operator did not replace has
        # to find the arm, and only that one needs the model.
        echo "onboard-gate: no registered arm named $ARM; pass --model ORG/REPO" >&2
        exit 2
    fi
fi
MODEL="${MODEL:-$ARM}"
# The route's conversion default is not its serving width (Dory converts at TP1 and serves the
# four-rank group), so the first reference is taken at the group's world unless --world says
# otherwise.
WORLD="${WORLD:-4}"

if [ -z "$REFERENCE" ]; then
    slug="$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]' | sed 's#[^a-z0-9]\+#-#g; s#^-\+##; s#-\+$##')"
    REFERENCE="$ROOT/numerics/references/${slug}-tp${WORLD}-sm121a.json"
elif [ "${REFERENCE#/}" = "$REFERENCE" ]; then
    REFERENCE="$ROOT/$REFERENCE"
fi

if [ ! -f "$LONG" ]; then
    echo "onboard-gate: --long $LONG is not a file" >&2
    exit 2
fi
if [ "$EVIDENCE" != "logprobs" ] && [ "$EVIDENCE" != "text" ]; then
    echo "onboard-gate: --evidence is logprobs or text" >&2
    exit 2
fi

# The dense arm's served fixture is a checkpoint, not a type: write the one the script has always
# used when the caller did not name a path. The tokenizer only fixes the vocabulary; the checks
# read token ids, not words.
FIXTURE_DEFAULTED=0
if [ -z "$FIXTURE" ] && [ "$DERIVED" -eq 1 ]; then
    if [ -n "${SPARKFLASH_CONFORMANCE_CHECKPOINT:-}" ]; then
        FIXTURE="$SPARKFLASH_CONFORMANCE_CHECKPOINT"
    else
        FIXTURE="$ROOT/target/conformance/dense-synthetic"
        FIXTURE_DEFAULTED=1
    fi
fi
if [ -n "$FIXTURE" ]; then
    export SPARKFLASH_CONFORMANCE_CHECKPOINT="$FIXTURE"
fi

SERVED=(python3 "$ROOT/scripts/served-gate.py" all "$PORT" --long "$LONG" --chars 60000)
if [ -n "$STRICT" ]; then
    SERVED+=("$STRICT")
fi
NUMERICS=(python3 "$ROOT/scripts/numerics.py" capture --url "$URL" --out "$REFERENCE" --evidence "$EVIDENCE")
if [ "$DERIVED" -eq 1 ]; then
    if [ -z "${SPARKFLASH_CUBINS:-}" ] && [ "$APPLY" -eq 1 ]; then
        echo "onboard-gate: the base parity gate serves on the device; set SPARKFLASH_CUBINS" >&2
        exit 2
    fi
    if [ -z "${SPARKFLASH_GATE_KV_POOL:-}" ] && [ "$APPLY" -eq 1 ]; then
        echo "onboard-gate: the base parity gate resumes each fixture from the KV pool; set SPARKFLASH_GATE_KV_POOL=host:port (or off)" >&2
        exit 2
    fi
    CONFORMANCE=(cargo test --release -p sparkflash-cli --test base_parity -- --ignored --nocapture --test-threads=1)
else
    # Every test target: the arm's lib and an emitted crate's tests/ alike (an emitted crate
    # writes its checks in tests/conformance.rs, which --lib does not build).
    CONFORMANCE=(cargo test -p "$CRATE" --tests "conformance::" -- --ignored --nocapture --test-threads=1)
fi

# The runtime's toy walk is no serving arm: it has no checkpoint, port or registry model, so its
# conformance checks are the whole gate. Naming it used to stop at the registry lookup instead.
if [ "$RUNTIME_WALK" -eq 1 ]; then
    SERVED=()
    NUMERICS=()
fi

# A partial or missing served fixture is rewritten here. A directory that already holds both
# files is reused, which is what keeps repeated gate runs cheap.
FIXTURE_CMD=()
if [ "$DERIVED" -eq 1 ] &&
    { [ ! -f "$FIXTURE/config.json" ] || [ ! -f "$FIXTURE/model.safetensors" ]; }; then
    if [ "$FIXTURE_DEFAULTED" -eq 0 ] && [ ! -d "$FIXTURE" ]; then
        echo "onboard-gate: fixture $FIXTURE is not a directory; a path the caller named is never replaced with a synthetic checkpoint" >&2
        exit 2
    fi
    TOKENIZER="${SPARKFLASH_TOKENIZER_DIR:-$ROOT/reference}"
    FIXTURE_CMD=(python3 "$ROOT/scripts/dense-synthetic-checkpoint.py" "$TOKENIZER" "$FIXTURE"
        --layers 2 --hidden 1024 --intermediate 2816 --context 512)
fi

echo "onboard-gate: arm $ARM, model $MODEL, world $WORLD, crate $CRATE"
if [ -n "$FIXTURE" ]; then
    echo "onboard-gate: fixture $FIXTURE"
fi
echo "onboard-gate: device tests need SPARKFLASH_KERNEL_DIR pointed at a scratch cubin dir assembled with ptxas -arch=sm_121a from the build's .ptx (see --help)"
if [ "$RUNTIME_WALK" -eq 0 ] && [ -e "$REFERENCE" ] && [ "$FORCE" -ne 1 ]; then
    echo "onboard-gate: $REFERENCE exists; a first reference would be a recapture (pass --force)" >&2
    if [ "$APPLY" -eq 1 ]; then
        exit 1
    fi
fi
echo "onboard-gate: conformance checks:"
printf '  '; printf '%q ' "${CONFORMANCE[@]}"; printf '\n'
if [ "${#FIXTURE_CMD[@]}" -gt 0 ]; then
    echo "onboard-gate: writes the dense fixture first:"
    printf '  '; printf '%q ' "${FIXTURE_CMD[@]}"; printf '\n'
fi
if [ "$DERIVED" -eq 1 ]; then
    echo "onboard-gate: the served checks expect $FIXTURE served on the base at $URL" \
        "(sparkflash serve --checkpoint $FIXTURE, a group of one)"
fi
if [ "$RUNTIME_WALK" -eq 1 ]; then
    echo "onboard-gate: the runtime's toy walk has no served path; the conformance checks are the gate"
else
    echo "onboard-gate: served checks:"
    printf '  '; printf '%q ' "${SERVED[@]}"; printf '\n'
    echo "onboard-gate: first numerics reference:"
    printf '  '; printf '%q ' "${NUMERICS[@]}"; printf '\n'
fi

if [ "$APPLY" -eq 0 ]; then
    echo
    echo "dry run; would run exactly:"
    if [ "${#FIXTURE_CMD[@]}" -gt 0 ]; then
        printf '%q ' "${FIXTURE_CMD[@]}"; printf '\n'
    fi
    printf '%q ' "${CONFORMANCE[@]}"; printf '\n'
    if [ "$RUNTIME_WALK" -eq 0 ]; then
        printf '%q ' "${SERVED[@]}"; printf '\n'
        printf '%q ' "${NUMERICS[@]}"; printf '\n'
    fi
    exit 0
fi

if [ "${#FIXTURE_CMD[@]}" -gt 0 ]; then
    echo
    echo "+ "; printf '%q ' "${FIXTURE_CMD[@]}"; printf '\n'
    "${FIXTURE_CMD[@]}"
fi

echo
echo "+ "; printf '%q ' "${CONFORMANCE[@]}"; printf '\n'
conformance_log="$(mktemp)"
set +e
"${CONFORMANCE[@]}" >"$conformance_log" 2>&1
conformance_exit=$?
set -e
cat "$conformance_log"

echo
echo "onboard-gate: conformance result (crate $CRATE):"
report="$(grep -E 'conformance: .*: (PASS|SKIP|FAIL|NEEDS-FIXTURE)(: |$)' "$conformance_log" || true)"
if [ -z "$report" ]; then
    echo "  FAIL  the conformance target produced no check result (exit $conformance_exit); see the log above"
    conformance_exit=1
else
    printf '%s\n' "$report" | sed -e 's/^.*conformance: /conformance: /' -e 's/^conformance: //' -e 's/: PASS$/  PASS/' \
        -e 's/: SKIP: /  SKIP  /' -e 's/: FAIL: /  FAIL  /' \
        -e 's/: NEEDS-FIXTURE: /  NEEDS-FIXTURE  /' | awk '{ printf "  %s\n", $0 }'
    if printf '%s\n' "$report" | grep -qE ': (FAIL|NEEDS-FIXTURE)(: |$)'; then
        conformance_exit=1
    fi
fi
if [ "$conformance_exit" -ne 0 ]; then
    echo "onboard-gate: conformance checks failed or need a fixture; the first reference was not captured" >&2
    exit "$conformance_exit"
fi

# The bits record is a separate artifact: without the variable the record check skips, and a
# PASS here is the checks' verdict, not the record's.
if [ -z "${SPARKFLASH_BITS_RECORD:-}" ]; then
    echo "onboard-gate: SPARKFLASH_BITS_RECORD is unset, so bits_equal_the_record SKIPped; set it to the record directory to include the bits evidence"
fi

if [ "$RUNTIME_WALK" -eq 0 ]; then
    echo
    echo "+ "; printf '%q ' "${SERVED[@]}"; printf '\n'
    "${SERVED[@]}"
    echo "+ "; printf '%q ' "${NUMERICS[@]}"; printf '\n'
    "${NUMERICS[@]}"
fi

exit "$conformance_exit"
