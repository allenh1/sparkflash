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

# Single-command four-node TP=4 serving launcher.
#
# This is the host-side command builder and process launcher for the four-rank serving topology:
# one sparkflash serve process per node, rank 0 owning HTTP, the tokenizer and the control
# channel, ranks 1-3 running the resident forward. It does not make a measurement and does not
# claim one: the print mode is offline, and a launch only starts what the operator staged.
#
# The binary must be built with the tp4-serve feature (and cuda for the device path):
#   cargo build --release -p sparkflash-cli --features cuda,tp4-serve
#
# Usage:
#   scripts/serve-four-node.sh print     print the four commands (default; no network access)
#   scripts/serve-four-node.sh launch    start four ranks over ssh, one per node
#   scripts/serve-four-node.sh collect   copy every node's run log directory to ONE_HOST_LOGS
#   scripts/serve-four-node.sh stop      send SIGTERM to every rank (the graceful-drain signal)
#   scripts/serve-four-node.sh status    report whether each rank process is running
#
# Environment (required for launch; print only needs the paths):
#   SPARK_NODES            4 node addresses in rank order (space separated)
#   SPARKFLASH_RUN_ID      run directory under SPARKFLASH_LOG_ROOT (default a UTC stamp;
#                          collect must repeat the launch's value)
#   ONE_HOST_LOGS          collect destination (default SPARKFLASH_LOG_ROOT/RUN_ID-collected);
#                          each node's files land under node-<rank>/
#   SPARKFLASH_CHECKPOINT  sharded checkpoint directory, same path on every node
#   SPARKFLASH_TOKENIZER   tokenizer.json path, same path on every node
# Device path (what makes it fast; leave SPARKFLASH_CUBINS unset for the CPU reference engine):
#   SPARKFLASH_CUBINS      V4.1 cubin directory on every node (scripts/build-cubins.sh): --tp4-device
#   SPARK_PEERS            the four RoCE addresses the collectives use, in rank order
#                          (default: SPARK_NODES)
#   SPARKFLASH_NCCL_LIB    directory holding libnccl.so.2 on every node (prepended to LD_LIBRARY_PATH);
#                          used for V4.1 and for a packed model such as GLM that always runs on device
#   SPARK_COMM_REDUCE      forwarded to every rank for a packed model (nccl / tcp); a V4.1 device
#                          image always runs nccl, so it sets this itself
#   SPARKFLASH_CONVERTED_DIR  directory of `sparkflash convert` rank files on every node; it must hold
#                          each rank's file. Unset, each rank looks in the checkpoint's own home
#                          under ~/.cache/sparkflash/converted, where `sparkflash convert` writes by
#                          default, and streams the checkpoint when that holds none
#   SPARKFLASH_SERVED_MODEL_NAME  the id the group answers as: adds --served-model-name. Unset,
#                          the group answers as the checkpoint's hub id (its directory's name
#                          outside the hub cache). The checkpoint alone names the weights
#                          (doc 11 S4, D231); SPARKFLASH_MODEL, which named them a second way,
#                          is refused by name
#   SPARKFLASH_CONTEXT     the window every rank allocates: adds --context (else the release's)
#   SPARKFLASH_CONCURRENCY retired with the packs' fused lanes: every group is the base's, whose
#                          lanes are SPARKFLASH_LANES; naming it is refused
#   SPARKFLASH_GROUP_FORM  tp4, the only form: every group, GLM's and Inkling's on the base
#                          included, is a `--tp4-rank` group. `rank` formed the retired Inkling
#                          device group and is refused by name
#   SPARK_COMM_TOPOLOGY    fabric topology: switched (default) or ring4 (switchless 4-node ring;
#                          sets safe ring-only NCCL defaults unless explicitly overridden)
#   SPARKFLASH_RING_PORT_DEVICES  optional explicit ring4 port devices (`port0_r0,port0_r1;port1_r0,port1_r1`)
#   NCCL_*                 every NCCL_ variable set here is passed to every rank (NCCL_IB_HCA,
#                          NCCL_SOCKET_IFNAME, NCCL_IB_GID_INDEX, ...)
# Options:
#   SPARKFLASH_BIN         binary on every node (default <repo>/target/release/sparkflash)
#   SPARKFLASH_HTTP_BIND   rank-0 HTTP bind (default 0.0.0.0:8000)
#   SPARKFLASH_TP4_BASE_PORT     collective base port (default 29601; rank R gets base+R)
#   SPARKFLASH_TP4_CONTROL_PORT  rank-0 control port (default base + 100)
#   SPARKFLASH_LOG_ROOT    remote log directory (default <repo>/target/serve-tp4)
#   SPARKFLASH_DRAIN_DELAY_MS    rank-0 pre-stop delay (default 5000)
#   SPARKFLASH_DRAIN_TIMEOUT_MS  rank-0 drain deadline (default 30000)
#   SPARK_MAX_SEQ_LEN      served sequence window (forwarded to every rank; the web UI sets it)
#   SPARKFLASH_LANES       concurrent sequence slots (forwarded to every rank; the web UI sets it)
#   SPARKFLASH_PREFILL_*, SPARKFLASH_BATCH_*, SPARKFLASH_DECODE_*  scheduler knobs (forwarded to
#                          every rank: the ranks must agree on every tick)
#   SPARKFLASH_DEVICE_TOKEN_DIR  token window (or live window parent) served by rank 0
#   SPARKFLASH_DEVICE_TOKEN_LIVE=1        follow that directory as a live window directory (W5)
#   SPARKFLASH_DEVICE_TOKEN_DERIVED_CLAIM=1  accept a window without the device's claim assertion
#   SSH_USER, SSH_OPTS     ssh user and options (defaults: current user, BatchMode)
#   SPARK_LOCAL_RANKS      ranks that run on this node without ssh (space separated, e.g. "0";
#                          the web UI sets it from `local = true`), for a lead that cannot ssh to
#                          itself
#   SPARKFLASH_TICK_TRACE, SPARKFLASH_LAUNCH_TRACE, SPARKFLASH_OPEN_MANIFEST
#                          diagnostics. A path may spell {rank}; the chain expands it per process,
#                          so all four ranks can share one value without sharing one file. The tick
#                          trace remains rank 0's file.
#   SPARKFLASH_DRY_RUN=1   same as print, for scripts that want one code path
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${1:-print}"
[ "${SPARKFLASH_DRY_RUN:-0}" = "1" ] && MODE=print
SSH_USER="${SSH_USER:-${USER:-}}"
SSH_OPTS="${SSH_OPTS:--o BatchMode=yes -o ConnectTimeout=8}"
NODES_RAW="${SPARK_NODES:-}"
CHECKPOINT="${SPARKFLASH_CHECKPOINT:-}"
TOKENIZER="${SPARKFLASH_TOKENIZER:-}"
SERVED_NAME="${SPARKFLASH_SERVED_MODEL_NAME:-}"
CONTEXT="${SPARKFLASH_CONTEXT:-}"
BIN="${SPARKFLASH_BIN:-$REPO_ROOT/target/release/sparkflash}"
HTTP_BIND="${SPARKFLASH_HTTP_BIND:-0.0.0.0:8000}"
BASE_PORT="${SPARKFLASH_TP4_BASE_PORT:-29601}"
CONTROL_PORT="${SPARKFLASH_TP4_CONTROL_PORT:-$((BASE_PORT + 100))}"
LOG_ROOT="${SPARKFLASH_LOG_ROOT:-$REPO_ROOT/target/serve-tp4}"
RUN_ID="${SPARKFLASH_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
DRAIN_DELAY_MS="${SPARKFLASH_DRAIN_DELAY_MS:-5000}"
DRAIN_TIMEOUT_MS="${SPARKFLASH_DRAIN_TIMEOUT_MS:-30000}"
DEVICE_TOKEN_DIR="${SPARKFLASH_DEVICE_TOKEN_DIR:-}"
DEVICE_TOKEN_LIVE="${SPARKFLASH_DEVICE_TOKEN_LIVE:-0}"
DEVICE_TOKEN_DERIVED_CLAIM="${SPARKFLASH_DEVICE_TOKEN_DERIVED_CLAIM:-0}"
CUBINS="${SPARKFLASH_CUBINS:-}"
NCCL_LIB="${SPARKFLASH_NCCL_LIB:-}"
CONVERTED_DIR="${SPARKFLASH_CONVERTED_DIR:-}"

read -r -a NODES <<< "$NODES_RAW"
read -r -a LOCAL_RANKS <<< "${SPARK_LOCAL_RANKS:-}"
die() { printf 'serve-four-node: %s\n' "$*" >&2; exit 1; }

# The group's rank count. Four is the deployed shape; two and one are the synthetic checkpoint's
# other worlds, where the same launcher starts the same process on each of the first `world` nodes.
WORLD="${SPARK_WORLD:-4}"
case "$WORLD" in
    1|2|4) ;;
    *) die "SPARK_WORLD must be 1, 2 or 4, got '$WORLD'" ;;
esac
[ "${#NODES[@]}" -eq "$WORLD" ] || die "SPARK_NODES needs exactly $WORLD addresses in rank order (world $WORLD), got ${#NODES[@]}"
# The group's ranks: rank r runs on NODES[r], for r below the world. Every mode that walks the
# ranks walks this list, so a one- or two-rank group never reads a node past its last.
RANKS=()
for ((_rank = 0; _rank < WORLD; _rank++)); do RANKS+=("$_rank"); done
unset _rank
# Every group is a `--tp4-rank` group: Inkling-2 serves on the base, as GLM does. The Inkling
# device group's form (`--rank R --peer host:port,... --world 4 --converted DIR`) went with its
# crate, and naming it is refused rather than launched as something else.
case "${SPARKFLASH_GROUP_FORM:-tp4}" in
    tp4) ;;
    rank) die "SPARKFLASH_GROUP_FORM=rank is retired: it formed the Inkling device group, and Inkling serves as a --tp4-rank group on the base; unset it" ;;
    *) die "SPARKFLASH_GROUP_FORM must be tp4, got '$SPARKFLASH_GROUP_FORM'" ;;
esac
# The packs' fused lanes (--concurrency N --fuse-batch) are gone (doc 11 C3a): every group is the
# base's, which steps SPARKFLASH_LANES, so the old knob is refused rather than dropped.
# The checkpoint names the weights and the layout it matches names the model; a selector beside it
# could only disagree (doc 11 S4, D231), so the old one is refused rather than dropped.
[ -z "${SPARKFLASH_MODEL:-}" ] || die "SPARKFLASH_MODEL is retired: SPARKFLASH_CHECKPOINT names the weights and SPARKFLASH_SERVED_MODEL_NAME the id they answer as; unset it"
[ -z "${SPARKFLASH_CONCURRENCY:-}" ] || die "SPARKFLASH_CONCURRENCY is retired: every group serves on the base, whose lanes are SPARKFLASH_LANES; set that instead"
# Only a start reads the weights; collect, stop and status work without them.
if [ "$MODE" = print ] || [ "$MODE" = launch ]; then
    [ -n "$CHECKPOINT" ] || die "SPARKFLASH_CHECKPOINT is required"
    [ -n "$TOKENIZER" ] || die "SPARKFLASH_TOKENIZER is required"
fi
for rank in ${LOCAL_RANKS[@]+"${LOCAL_RANKS[@]}"}; do
    case "$rank" in ''|*[!0-9]*) die "SPARK_LOCAL_RANKS entries must be ranks, got '$rank'" ;; esac
    [ "$rank" -lt "$WORLD" ] || die "SPARK_LOCAL_RANKS entry $rank is not a rank of a $WORLD-rank group"
done
PEERS="$(IFS=,; printf '%s' "${NODES[*]}")"
if [ -n "${SPARK_PEERS:-}" ]; then
    # Both spellings are accepted. The ranks join these into one comma-separated --tp4-peers
    # value, so an operator who copies that value back here is the common case; it used to be
    # read as a single address and refused with "got 1".
    read -r -a PEER_LIST <<< "${SPARK_PEERS//,/ }"
    [ "${#PEER_LIST[@]}" -eq "$WORLD" ] || die "SPARK_PEERS needs exactly $WORLD addresses in rank order (world $WORLD), got ${#PEER_LIST[@]}"
    PEERS="$(IFS=,; printf '%s' "${PEER_LIST[*]}")"
fi
# The exchange's control plane reads its own table. Derived after the collectives' table so the
# two cannot drift: with SPARK_PEERS set - which is the case where the NCCL bootstrap lives on
# different addresses, as the deployed launcher does - deriving this earlier gave the exchange a
# table the operator never chose, and only entry 0 is ever dialled. A launch that names SPARK_NODES
# and nothing else used to configure no exchange at all, so every rank stood down together and the
# "default" arm was never the arm that ran.
if [ -z "${SPARK_COMM_PEERS:-}" ]; then
    SPARK_COMM_PEERS="$PEERS"
    export SPARK_COMM_PEERS
fi

# Switchless 4-node ring defaults: when SPARK_COMM_TOPOLOGY selects ring4, require world 4 and
# populate ring-safe NCCL defaults (without overriding anything the operator already exported) so
# NCCL never attempts to connect non-neighbor Tree/PAT links across opposite ranks.
case "${SPARK_COMM_TOPOLOGY:-switched}" in
    ""|switched) ;;
    ring4|ring|switchless-ring|switchless)
        [ "$WORLD" -eq 4 ] || die "SPARK_COMM_TOPOLOGY=${SPARK_COMM_TOPOLOGY} requires SPARK_WORLD=4, got '$WORLD'"
        export NCCL_ALGO="${NCCL_ALGO:-Ring}"
        export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-1}"
        export NCCL_CUMEM_HOST_ENABLE="${NCCL_CUMEM_HOST_ENABLE:-0}"
        export NCCL_RUNTIME_CONNECT="${NCCL_RUNTIME_CONNECT:-1}"
        export NCCL_PAT_ENABLE="${NCCL_PAT_ENABLE:-0}"
        export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
        export NCCL_COLLNET_ENABLE="${NCCL_COLLNET_ENABLE:-0}"
        export NCCL_MNNVL_ENABLE="${NCCL_MNNVL_ENABLE:-0}"
        export NCCL_RMA_DISABLE="${NCCL_RMA_DISABLE:-1}"
        export NCCL_GIN_ENABLE="${NCCL_GIN_ENABLE:-0}"
        export NCCL_NET="${NCCL_NET:-IB}"
        export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
        export NCCL_IB_MERGE_NICS="${NCCL_IB_MERGE_NICS:-1}"
        export NCCL_IB_SUBNET_AWARE_ROUTING="${NCCL_IB_SUBNET_AWARE_ROUTING:-1}"
        export NCCL_IB_SUBNET_PREFIX_LEN="${NCCL_IB_SUBNET_PREFIX_LEN:-24}"
        export NCCL_IB_ADDR_FAMILY="${NCCL_IB_ADDR_FAMILY:-AF_INET}"
        export NCCL_IB_ROCE_VERSION_NUM="${NCCL_IB_ROCE_VERSION_NUM:-2}"
        export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
        export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
        ;;
    *)
        die "SPARK_COMM_TOPOLOGY must be switched or ring4, got '${SPARK_COMM_TOPOLOGY}'"
        ;;
esac

# The environment every rank starts with. The drain knobs only matter on rank 0, which owns the
# HTTP surface, but exporting them uniformly keeps the four command lines identical apart from the
# rank-specific flags.
rank_env() {
    printf 'SPARKFLASH_SERVE_DRAIN_DELAY_MS=%s SPARKFLASH_SERVE_DRAIN_TIMEOUT_MS=%s' \
        "$DRAIN_DELAY_MS" "$DRAIN_TIMEOUT_MS"
    # The two settings the control plane owns. They are forwarded from the launcher environment
    # rather than hard-coded so a web-driven launch and a hand-written one run the same flags.
    [ -n "${SPARK_MAX_SEQ_LEN:-}" ] && printf ' SPARK_MAX_SEQ_LEN=%s' "$SPARK_MAX_SEQ_LEN"
    [ -n "${SPARKFLASH_LANES:-}" ] && printf ' SPARKFLASH_LANES=%s' "$SPARKFLASH_LANES"
    # Every rank checks that it can back its lane budget, so a budget set on the launching shell
    # alone left the workers refusing the default one.
    [ -n "${SPARKFLASH_LANE_MEMORY_MB:-}" ] && printf ' SPARKFLASH_LANE_MEMORY_MB=%s' "$SPARKFLASH_LANE_MEMORY_MB"
    [ -n "${SPARKFLASH_SERVE_API_KEY:-}" ] && printf ' SPARKFLASH_SERVE_API_KEY=%q' "$SPARKFLASH_SERVE_API_KEY"
    # The build identifier the model card reports, so a served card names the binary that
    # answered and not just the package version (D61).
    [ -n "${SPARKFLASH_BUILD_ID:-}" ] && printf ' SPARKFLASH_BUILD_ID=%s' "$SPARKFLASH_BUILD_ID"
    # V4.1's external kernels are the only path that turns on the lean head; a packed model
    # (GLM) carries its kernels in the binary but still needs the NCCL library and fabric values.
    if [ -n "$CUBINS" ]; then
        # The boot gate reads SPARKFLASH_CUBINS, not --tp4-device. A rank started over ssh
        # inherits only the environment this function prints, so leaving it out made every
        # remote rank refuse deepseek_ptx as "not loadable under runtime availability".
        printf ' SPARKFLASH_CUBINS=%q SPARK_COMM_REDUCE=nccl SPARKFLASH_LEAN_HEAD=1' "$CUBINS"
    elif [ -n "${SPARK_COMM_REDUCE:-}" ]; then
        # A packed four-rank arm carries its own kernels, so it sets neither of the two V4.1
        # device flags above - but it still has to say which collective it wants, and the
        # operator's choice was the one thing this launcher silently dropped.
        printf ' SPARK_COMM_REDUCE=%s' "$SPARK_COMM_REDUCE"
    fi
    # Every group runs on device over NCCL (doc 11 C2b), so the library and fabric values go to
    # every rank whatever the model.
    [ -n "$NCCL_LIB" ] && printf ' LD_LIBRARY_PATH=%s${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}' "$NCCL_LIB"
    local var
    for var in $(compgen -e | grep '^NCCL_' || true); do
        printf ' %s=%s' "$var" "${!var}"
    done
    # The collective's own knobs. A rank started over ssh inherits only what this function
    # prints, so an exchange configured on the launching shell and not here reaches rank 0 alone -
    # which is exactly what happened: rank 0 opened the exchange and waited for three peers that
    # had stood down to the NCCL group. Forwarded wholesale because the set grows with the backend.
    #
    # SPARK_COMM_REDUCE is the one exception: the V4.1 device path above pins it to nccl on
    # purpose, and the last assignment on the command line wins, so forwarding the operator's copy
    # here would silently undo that pin. The packed arm keeps its own branch above.
    local var
    for var in $(compgen -e | grep -E '^SPARK_COMM_' || true); do
        [ "$var" = "SPARK_COMM_REDUCE" ] && continue
        printf ' %s=%q' "$var" "${!var}"
    done
    [ -n "${SPARKFLASH_EXCHANGE:-}" ] && printf ' SPARKFLASH_EXCHANGE=%q' "$SPARKFLASH_EXCHANGE"
    # Every family serves on the base, which reads the one shared name.
    [ -n "$CONVERTED_DIR" ] && printf ' SPARKFLASH_CONVERTED_DIR=%s' "$CONVERTED_DIR"
    # The scheduler's knobs: every rank runs the same ticks, so a prefill or batching setting
    # that only a local rank 0 inherited would split the group's collectives. Every rank reads
    # its own Engram tables, so their knobs go to every rank too.
    #
    # The model's own knobs belong here for the same reason, and their absence was a real hang: a
    # drafter one rank loads and its peers do not makes every rank a different program, and the
    # group's first collective blocks with no error instead of disagreeing out loud
    # (a per-model drafter switch was set for rank 0 only, and a request never produced a step).
    # The per-model names (GLM_, QWEN4_, QWEN_, INKLING_) are not forwarded: every family serves on
    # the base, each such name is refused with its shared name or as a name no switch reads
    # (profile.rs's REFUSED_ENV and RETIRED_PREFIXES), and `sparkflash check-env` refuses it on
    # this host before any rank starts, so no rank can stop alone on one (doc 11 S3c).
    local knob
    #
    # The collective topology belongs here too: SPARKFLASH_RAIL_DEVICES picks the devices the
    # exchange opens, and SPARKFLASH_DEVICE_GATHER and SPARKFLASH_TWO_SHOT_ROWS choose whether a
    # rank takes the exchange's slot path at all. A value that reaches rank 0 alone makes one rank
    # a different program from its peers, which is the same split as a rank that stood down.
    # The lanes' shared cache pool and joint drafting rounds (GLM and Inkling) are the same kind
    # of knob: a rank that walked a different schedule from its
    # peers would meet them at the wrong collective. SPARKFLASH_TICK_TRACE is the one diagnostic
    # here: every rank may carry it, and only rank 0 writes the file.
    #
    # The launch trace and open manifest are diagnostics too. Their path may spell `{rank}`; the
    # chain expands it before opening, so all four ranks can share one environment value without
    # sharing one file. The tick trace stays rank 0's file, as it always was.
    #
    # An arm's own switches (the dense route's DENSE_DEVICE) are the ones its registration states
    # (sparkflash_model::ARMS, Source::switches); a test in crates/sparkflash-model/tests/arms.rs
    # fails when an arm states a switch this pattern does not forward. The shared names the Qwen
    # crate's aliases became (MTP_FOLD, PROF, PROBE, TRACE) and the packed-weights form
    # (WEIGHT_FORM) were forwarded under QWEN4 and DENSE before, and still are.
    #
    # SPARKFLASH_NUMERICS_* are diagnostics too (the coverage and monitor dumps): a rank that
    # wrote its dump while its peers did not is a suite with missing inputs, and leaving them out
    # made a GLM coverage sweep produce no file at all (the recorders are constructed per rank).
    # SPARKFLASH_UNPINNED_SECOND_SHAPE is the one escape a synthetic second-shape run needs: its
    # cubins are compiled for the fixture's shapes and staged under the released names, so they are
    # not the bytes the baseline pins. It must reach every rank (a rank that refused the staged
    # cubin while its peers loaded it is the same split as a rank that stood down).
    # The decode levers' names (SEAM, SUFFIX, PREFETCH, TREE, HOSTW, ROUTER, SHARED_FUSED) choose
    # the kernels a step launches and the tokens it verifies: one rank without them is a different
    # program from its peers.
    # RUST_BACKTRACE is a diagnostic: a rank's open refusal that panics names its frames.
    # SPARKFLASH_ACTIVATIONS (the experts' activation rule, D127: activations follow the release's recipe) changes a rank's bits, so a
    # value one rank alone took would split the group's sums.
    # SPARKFLASH_ROWS_DUMP (the first prefill pass's per-layer rows) and SPARKFLASH_WARMUP are a
    # seam check's pair: warm-up is a collective walk, so a rank that skipped it while its peers
    # ran it would hang the group, and the dump is only the client's pass with warm-up off.
    # SPARKFLASH_VISION decides whether an epoch opens the vision path, and the tower rank binds
    # the tower's weights when it does: a value that reached rank 0 alone left the tower rank
    # binding a tower the synthetic second-shape checkpoint does not store.
    for knob in $(compgen -e | grep -E '^SPARKFLASH_(PREFILL|BATCH|DECODE|ENGRAM|DENSE_DEVICE|WEIGHT_FORM|MTP_FOLD|PROF|PROBE|TRACE|SPEC|DRAFT|RAIL_DEVICES|RING_PORT_DEVICES|DEVICE_GATHER|TWO_SHOT_ROWS|ONESHOT|HEAD_SCREEN|MOE|INDEX|SEAM|SUFFIX|PREFETCH|TREE|HOSTW|ROUTER|SHARED_FUSED|LANE_MEMORY_MB|JOINT_ROUNDS|REUSE_BY_TEXT|TICK_TRACE|GROUP_TRACE|LAUNCH_TRACE|OPEN_MANIFEST|SETUP_TRACE|NUMERICS|UNPINNED_SECOND_SHAPE|ACTIVATIONS|ROWS_DUMP|WARMUP|VISION)' || true) $(compgen -e | grep -x RUST_BACKTRACE || true); do
        printf ' %s=%q' "$knob" "${!knob}"
    done
    return 0
}

# The one command line per rank. Rank 0 binds the public HTTP address; ranks 1-3 keep a loopback
# bind because they never serve HTTP. The device token window flags are rank-0 only: workers never
# detokenize, so a window on a worker would be an unused second copy.
rank_command() {
    local rank="$1"
    printf '%s serve --checkpoint %s --tokenizer %s' "$BIN" "$CHECKPOINT" "$TOKENIZER"
    # The checkpoint's layout selects the model; the operator may name the id it answers as.
    [ -n "$SERVED_NAME" ] && printf ' --served-model-name %q' "$SERVED_NAME"
    [ -n "$CONTEXT" ] && printf ' --context %s' "$CONTEXT"
    printf ' --tp4-rank %s --tp4-world-size %s --tp4-peers %s' "$rank" "$WORLD" "$PEERS"
    printf ' --tp4-base-port %s --tp4-control-port %s' "$BASE_PORT" "$CONTROL_PORT"
    [ -n "$CUBINS" ] && printf ' --tp4-device %s' "$CUBINS"
    if [ "$rank" -eq 0 ]; then
        printf ' --bind %s' "$HTTP_BIND"
        if [ -n "$DEVICE_TOKEN_DIR" ]; then
            printf ' --device-token-dir %s' "$DEVICE_TOKEN_DIR"
            [ "$DEVICE_TOKEN_LIVE" = "1" ] && printf ' --device-token-live'
            [ "$DEVICE_TOKEN_DERIVED_CLAIM" = "1" ] && printf ' --device-token-derived-claim'
        fi
    else
        printf ' --bind 127.0.0.1:0'
    fi
}

is_local() {
    local rank="$1" entry
    for entry in ${LOCAL_RANKS[@]+"${LOCAL_RANKS[@]}"}; do
        [ "$entry" = "$rank" ] && return 0
    done
    return 1
}

# Runs a command for one rank: on this node for a local rank, over ssh otherwise.
remote() {
    local rank="$1"; shift
    if is_local "$rank"; then
        bash -c "$*" < /dev/null
    else
        ssh -n ${SSH_OPTS} "${SSH_USER:+$SSH_USER@}${NODES[$rank]}" "$*"
    fi
}

# The detached start for one rank. `exec` replaces the backgrounded shell with the rank, so
# nothing keeps the caller's stdout open: without it ssh (and a web job) waits until the rank
# exits, and `$!` is the rank's own pid. A rank starts in this checkout where its node has one and
# in its log directory where it does not: a worker needs only the binary and the files its
# arguments name, and a checkout under /tmp (a window's worktree) is gone from every worker after
# a reboot (window m5qs22: ranks 1-3 exited on the cd).
start_line() {
    local rank="$1"
    printf "mkdir -p '%s/%s' && { cd '%s' 2>/dev/null || cd '%s/%s'; } && exec nohup env %s %s > '%s/%s/rank%s.log' 2>&1 &" \
        "$LOG_ROOT" "$RUN_ID" "$REPO_ROOT" "$LOG_ROOT" "$RUN_ID" "$(rank_env)" \
        "$(rank_command "$rank")" "$LOG_ROOT" "$RUN_ID" "$rank"
}

print_plan() {
    printf 'serve-four-node: run %s\n' "$RUN_ID"
    printf 'serve-four-node: nodes %s\n' "$NODES_RAW"
    printf 'serve-four-node: peers %s\n' "$PEERS"
    local rank
    for rank in "${RANKS[@]}"; do
        if is_local "$rank"; then
            printf 'serve-four-node: rank %s -> %s (this node)\n' "$rank" "${NODES[$rank]}"
            printf '  bash -c "%s"\n' "$(start_line "$rank")"
        else
            printf 'serve-four-node: rank %s -> %s\n' "$rank" "${NODES[$rank]}"
            printf '  ssh -n %s@%s "%s"\n' "$SSH_USER" "${NODES[$rank]}" "$(start_line "$rank")"
        fi
    done
    printf 'serve-four-node: rank 0 serves http://%s/health, /readyz and /metrics\n' "$HTTP_BIND"
}

case "$MODE" in
    print)
        print_plan
        ;;
    launch)
        [ -x "$BIN" ] || printf 'serve-four-node: local binary %s is not executable; the remote nodes must have it staged\n' "$BIN" >&2
        # A binary built without the serving feature accepts no --tp4-rank and exits in the
        # background, which used to look like a successful launch. Refuse before starting.
        help_text=$("$BIN" serve --help 2>&1 || true)
        case "$help_text" in
            *--tp4-rank*) ;;
            *) die "$BIN was built without the tp4-serve feature" ;;
        esac
        # Every rank refuses the same environment at boot, but a refusal one rank met before its
        # peers left them waiting at the first collective. Check this host's environment, which
        # is what every rank is given, before any rank starts.
        "$BIN" check-env || die "the environment above is refused; no rank was started"
        local_plan="$LOG_ROOT/$RUN_ID/local-commands.txt"
        mkdir -p "$LOG_ROOT/$RUN_ID"
        print_plan > "$local_plan"
        for rank in "${RANKS[@]}"; do
            remote "$rank" "$(start_line "$rank") echo \$!" \
                | sed "s/^/rank $rank pid /"
        done
        # The ranks are detached, so the launcher must check that the processes survived their
        # first second. Otherwise an argument or startup error is reported as a successful launch.
        sleep 2
        failed=0
        for rank in "${RANKS[@]}"; do
            if ! remote "$rank" "pgrep -f '[s]parkflash[^ ]* serve --checkpoint .*-rank $rank ' >/dev/null" >/dev/null 2>&1; then
                printf 'serve-four-node: rank %s exited immediately\n' "$rank" >&2
                remote "$rank" "tail -n 25 '$LOG_ROOT/$RUN_ID/rank$rank.log'" >&2 || true
                failed=1
            fi
        done
        if [ "$failed" != 0 ]; then
            for rank in "${RANKS[@]}"; do
                remote "$rank" "pkill -TERM -f '[s]parkflash[^ ]* serve --checkpoint .*-rank $rank ' >/dev/null 2>&1 || true" >/dev/null 2>&1 || true
            done
            die "one or more ranks failed to start"
        fi
        printf 'serve-four-node: launched; commands in %s\n' "$local_plan"
        printf 'serve-four-node: rank 0 health endpoint http://%s/health\n' "$HTTP_BIND"
        ;;
    stop)
        for rank in "${RANKS[@]}"; do
            # SIGTERM is the drain signal: rank 0 turns /readyz 503, finishes in-flight requests and
            # exits 0. The pattern is the exact rank flag (`--tp4-rank R` or `--rank R`), so no
            # other serve process is matched.
            # The bracket keeps the pattern from matching the shell that carries it.
            remote "$rank" "pkill -TERM -f '[s]parkflash[^ ]* serve --checkpoint .*-rank $rank ' >/dev/null 2>&1 || true" || true
            printf 'serve-four-node: rank %s SIGTERM sent\n' "$rank"
        done
        printf 'serve-four-node: in-flight requests drain for up to %s ms\n' "$DRAIN_TIMEOUT_MS"
        ;;
    status)
        # Name the order this report is read in. Two operators have now read a status from the
        # wrong SPARK_NODES order and concluded a live rank was down: the ranks are positional, so
        # the order is part of the answer.
        printf 'serve-four-node: ranks in this order: %s\n' "$NODES_RAW"
        for rank in "${RANKS[@]}"; do
            # Ask the host which rank its process actually holds rather than whether it holds the
            # rank this slot names. A status read with the wrong order used to report a live rank
            # down; now it says where that rank really runs, so the mismatch is visible instead of
            # being mistaken for a dead worker. The running/not-running phrases are unchanged
            # because scripts count them.
            held="$(remote "$rank" "pgrep -af '[s]parkflash[^ ]* serve' | sed -n 's/.*--tp4-rank \\([0-9][0-9]*\\) .*/\\1/p;s/.*--rank \\([0-9][0-9]*\\) .*/\\1/p' | head -1" 2>/dev/null || true)"
            held="$(printf '%s' "${held:-}" | tr -d '[:space:]')"
            if [ -n "$held" ]; then
                if [ "$held" = "$rank" ]; then
                    printf 'serve-four-node: rank %s running on %s\n' "$rank" "${NODES[$rank]}"
                else
                    printf 'serve-four-node: rank %s running on %s, and that host holds --tp4-rank %s (the configured order is not the served one)\n' "$rank" "${NODES[$rank]}" "$held"
                fi
            else
                printf 'serve-four-node: rank %s not running on %s\n' "$rank" "${NODES[$rank]}"
            fi
        done
        ;;
    collect)
        # Every worker writes its own log on its own node. A head-only read keeps rank 0's file
        # and has already hidden a worker failure, so pull the whole run directory from each node
        # and keep it under node-<rank>/. An unreachable node is named and does not fail the
        # command: losing a log is not a reason to lose the result that was just measured.
        DEST="${ONE_HOST_LOGS:-$LOG_ROOT/$RUN_ID-collected}"
        mkdir -p "$DEST"
        missed=()
        for rank in $(seq 0 $((WORLD - 1))); do
            node="${NODES[$rank]}"
            mkdir -p "$DEST/node-$rank"
            archive="$(mktemp "${TMPDIR:-/tmp}/serve-four-node-collect.XXXXXX")"
            if remote "$rank" "tar -C $(printf '%q' "$LOG_ROOT") -cf - $(printf '%q' "$RUN_ID")" >"$archive" 2>/dev/null \
                && tar -C "$DEST/node-$rank" --strip-components=1 -xf "$archive" 2>/dev/null; then
                printf 'serve-four-node: collected rank %s logs from %s\n' "$rank" "$node"
            else
                printf 'serve-four-node: could not collect rank %s logs from %s\n' "$rank" "$node" >&2
                missed+=("$node")
            fi
            rm -f "$archive"
        done
        if [ "${#missed[@]}" -gt 0 ]; then
            printf 'serve-four-node: could not collect logs from: %s\n' "${missed[*]}" >&2
        fi
        ;;
    *)
        die "unknown mode '$MODE' (expected print, launch, collect, stop or status)"
        ;;
esac
