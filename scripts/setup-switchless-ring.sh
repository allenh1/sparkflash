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

# Read-only helper for configuring and checking a switchless 4-node DGX Spark ring.
#
# Nothing in this script modifies a host. `print` emits the per-rank netplan and sysctl files for
# four point-to-point /24 cables (`10.200.{1,2,3,4}.0/24`, MTU 9000, arp_ignore=1, arp_announce=2);
# `check` inspects all four nodes over SSH and verifies that all four ConnectX-7 RDMA devices are
# ACTIVE at 200 Gb/s with MTU 9000.
#
# Usage:
#   SPARK_NODES="spark0 spark1 spark2 spark3" scripts/setup-switchless-ring.sh print
#   SPARK_NODES="spark0 spark1 spark2 spark3" scripts/setup-switchless-ring.sh check

set -euo pipefail

MODE="${1:-print}"
SSH_USER="${SSH_USER:-${USER:-}}"
SSH_OPTS="${SSH_OPTS:--o BatchMode=yes -o ConnectTimeout=8}"
SUBNET_PREFIX="${SPARK_RING_SUBNET_PREFIX:-10.200}"
NODES_RAW="${SPARK_NODES:-spark0 spark1 spark2 spark3}"
read -r -a NODES <<< "$NODES_RAW"

die() { printf 'setup-switchless-ring: %s\n' "$*" >&2; exit 1; }
[ "${#NODES[@]}" -eq 4 ] || die "SPARK_NODES must name exactly 4 nodes in ring order, got ${#NODES[@]}"

print_rank() {
    local rank="$1"
    local node="${NODES[$rank]}"
    # Cable k connects rank k (port f1 -> .1 / .11) to rank (k+1)%4 (port f0 -> .2 / .12).
    # Note: WriteExchange matches ports by /24 subnet automatically, so physical port swaps are safe
    # as long as both ends of each cable share that cable's /24 subnet.
    local prev_cable=$(( (rank + 3) % 4 + 1 ))
    local next_cable=$(( rank + 1 ))
    cat <<EOF
# === Rank $rank ($node) ===
# /etc/netplan/60-sparkflash-ring.yaml
network:
  version: 2
  ethernets:
    enp1s0f0np0:
      mtu: 9000
      addresses: [${SUBNET_PREFIX}.${prev_cable}.2/24]
    enP2p1s0f0np0:
      mtu: 9000
      addresses: [${SUBNET_PREFIX}.${prev_cable}.12/24]
    enp1s0f1np1:
      mtu: 9000
      addresses: [${SUBNET_PREFIX}.${next_cable}.1/24]
    enP2p1s0f1np1:
      mtu: 9000
      addresses: [${SUBNET_PREFIX}.${next_cable}.11/24]

# /etc/sysctl.d/60-sparkflash-ring.conf
net.ipv4.conf.all.arp_ignore = 1
net.ipv4.conf.all.arp_announce = 2
net.ipv4.conf.default.arp_ignore = 1
net.ipv4.conf.default.arp_announce = 2

EOF
}

check_rank() {
    local rank="$1"
    local node="${NODES[$rank]}"
    printf '=== Rank %s (%s) ===\n' "$rank" "$node"
    ssh -n ${SSH_OPTS} "${SSH_USER:+$SSH_USER@}${node}" '
        active=0
        bad=0
        for dev in /sys/class/infiniband/*; do
            [ -d "$dev/ports/1" ] || continue
            name=${dev##*/}
            state=$(cat "$dev/ports/1/state" 2>/dev/null || echo unknown)
            rate=$(cat "$dev/ports/1/rate" 2>/dev/null || echo 0)
            netdev=$(ls "$dev/device/net" 2>/dev/null | head -n 1 || true)
            mtu=$([ -n "$netdev" ] && cat "/sys/class/net/$netdev/mtu" 2>/dev/null || echo 0)
            problems=
            case "$state" in
                *ACTIVE*)
                    active=$((active + 1))
                    rate_gbps=${rate%% *}
                    case "$rate_gbps" in
                        ""|*[!0-9]*) problems="$problems rate=$rate" ;;
                        *) [ "$rate_gbps" -ge 200 ] || problems="$problems rate=$rate" ;;
                    esac
                    [ "$mtu" = 9000 ] || problems="$problems mtu=$mtu"
                    ;;
                *) problems="$problems state=$state" ;;
            esac
            printf "  %-14s %-16s state=%-12s rate=%-22s mtu=%s\n" "$name" "${netdev:--}" "$state" "$rate" "$mtu"
            if [ -n "$problems" ]; then
                echo "  ERROR: $name:$problems" >&2
                bad=$((bad + 1))
            fi
        done
        if [ "$active" -lt 4 ]; then
            echo "  WARNING: expected 4 ACTIVE ConnectX-7 RDMA devices for switchless ring4, found $active" >&2
            exit 1
        fi
        [ "$bad" -eq 0 ] || exit 1
    '
}

case "$MODE" in
    print)
        for r in 0 1 2 3; do
            print_rank "$r"
        done
        ;;
    check)
        failed=0
        for r in 0 1 2 3; do
            check_rank "$r" || failed=1
        done
        [ "$failed" -eq 0 ] || die "one or more nodes failed the switchless ring check"
        printf 'setup-switchless-ring: all 4 nodes report 4 ACTIVE >= 200 Gb/s RDMA devices at MTU 9000\n'
        ;;
    *)
        die "unknown mode '$MODE' (expected print or check)"
        ;;
esac
