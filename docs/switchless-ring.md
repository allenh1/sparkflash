# Switchless 4-node ring (`ring4`)

Four DGX Sparks can run SparkFlash at tensor parallelism 4 without a 200 GbE switch by cabling
them directly into a closed loop:

```text
rank 0 <── cable 0-1 (10.200.1.0/24) ──> rank 1
  ^                                         |
  |                                         v
cable 3-0 (10.200.4.0/24)          cable 1-2 (10.200.2.0/24)
  |                                         |
  v                                         v
rank 3 <── cable 2-3 (10.200.3.0/24) ──> rank 2
```

Every Spark uses **both** QSFP ports (`f0` and `f1`), one to its previous neighbor
`(rank + 3) % 4` and one to its next neighbor `(rank + 1) % 4`. All four ConnectX-7 RDMA devices
(`rocep1s0f0`, `roceP2p1s0f0`, `rocep1s0f1`, `roceP2p1s0f1`) are `ACTIVE` at `200 Gb/s`.

## How it works

- **Automatic port-to-neighbor matching:** During bring-up (`open_ring_star`), every rank
  publishes the RoCEv2 IPv4 GIDs of both physical ports. Each rank matches its local ports to its
  `prev` and `next` neighbors by shared `/24` point-to-point subnet (`match_ring_ports`). You do
  not need to match `f0` to `f1` consistently across cables or export per-rank device maps.
- **Zero-kernel-change 2-hop bidirectional relay (`WriteExchange`):**
  - **Hop 1:** On each decode collective, rank `r` writes its row directly to `prev` and `next`
    over both PCIe rails (`rail 0` and `rail 1`).
  - **Hop 2:** As soon as `prev`'s rail-0 arrival flag lands, `r`'s pump forwards `prev`'s rail-0
    segment and published length word clockwise to `next`. In parallel, as soon as `next`'s rail-1
    arrival flag lands, `r`'s pump forwards `next`'s rail-1 segment counter-clockwise to `prev`.
  - Every rank's GPU kernel (`opt_exchange_stage_bf16`) sees the exact same per-rail arrival flags,
    published length words, and canonical `0 + 1 + 2 + 3` rank-order fold as in switched mode.
- **Bulk prefill collectives (NCCL):** Setting `SPARK_COMM_TOPOLOGY=ring4` (or
  `topology = "ring4"` in `sparkflash.toml`) configures NCCL with ring-only, subnet-aware routing
  (`NCCL_ALGO=Ring`, `NCCL_IB_SUBNET_AWARE_ROUTING=1`, `NCCL_RUNTIME_CONNECT=1`, `NCCL_PAT_ENABLE=0`,
  etc.) so NCCL never attempts to connect non-neighbor Tree/PAT paths across opposite ranks.

## 1. Configure the four point-to-point links

Each direct cable uses its own `/24` subnet (with both PCIe halves on that port sharing the cable's
subnet and `arp_ignore=1` / `arp_announce=2`, MTU 9000). Use the read-only helper script to print
the exact netplan and sysctl files for each rank:

```bash
export SPARK_NODES="spark0 spark1 spark2 spark3"
scripts/setup-switchless-ring.sh print
```

Apply the printed `/etc/netplan/60-sparkflash-ring.yaml` and
`/etc/sysctl.d/60-sparkflash-ring.conf` on each node, run `sudo netplan apply && sudo sysctl --system`,
and verify link state and MTU across all four nodes:

```bash
scripts/setup-switchless-ring.sh check
```

## 2. Launch SparkFlash in `ring4` mode

Use your management network addresses for `SPARK_NODES` / `SPARK_PEERS` (so rank 0's control plane
and NCCL bootstrap reach all four ranks), list all four active RoCE devices in `NCCL_IB_HCA`, and
set `SPARK_COMM_TOPOLOGY=ring4`:

```bash
export SPARK_NODES="spark0 spark1 spark2 spark3"
export SPARK_PEERS="192.168.1.10 192.168.1.11 192.168.1.12 192.168.1.13"
export SPARK_COMM_TOPOLOGY=ring4
export NCCL_IB_HCA="=rocep1s0f0,roceP2p1s0f0,rocep1s0f1,roceP2p1s0f1"
export NCCL_SOCKET_IFNAME="<management-netdev>"
export NCCL_IB_GID_INDEX=3

export SPARKFLASH_CHECKPOINT=/data/DeepSeek-V4.1-Flash
export SPARKFLASH_TOKENIZER=$SPARKFLASH_CHECKPOINT/tokenizer.json
export SPARKFLASH_CUBINS=/opt/sparkflash/cubins
export SPARKFLASH_NCCL_LIB=/opt/nccl/lib
export SPARKFLASH_CONVERTED_DIR=/data/sparkflash-conv

scripts/serve-four-node.sh print
scripts/serve-four-node.sh launch
```

Or in `sparkflash.toml` for the web console:

```toml
[network]
topology = "ring4"
nccl_ib_hca = "=rocep1s0f0,roceP2p1s0f0,rocep1s0f1,roceP2p1s0f1"
nccl_socket_ifname = "<management-netdev>"
nccl_ib_gid_index = 3
```

## Explicit port override (optional)

By default `RingPortSelection` discovers both ACTIVE `200 Gb/s` physical ports (`f0` and `f1`) from
`/sys/class/infiniband`. To pin them explicitly:

```bash
export SPARKFLASH_RING_PORT_DEVICES="rocep1s0f0,roceP2p1s0f0;rocep1s0f1,roceP2p1s0f1"
```
