# 09 — The remote KV pool: what milestone 1 builds

Issue 24 asks for a small server, `kvpd`, that lets an always-on machine contribute disk (and
later RAM) to the KV cache, so that a serving node can spill global-KV pages past its own NVMe,
record a context so it survives the node's reboots, and keep several models' caches side by side.

This document records what the first milestone implements and how, so that the later milestones
have something exact to build on. It is written from the code, not ahead of it. Where the issue
left a choice open and this milestone made it, the choice is listed in section 9 and in
[DECISIONS.md](../DECISIONS.md) D161.

Code: `crates/sparkflash-kv/src/pool/` (naming, wire protocol, consumer), `crates/sparkflash-kvpd/`
(the daemon), `crates/sparkflash-kvpd/tests/loopback.rs` (the gating tests).

---

## 1. Two rules everything else follows from

**The pool can only lose cache hits.** A pool that is away, full, slow, restarted, or has lost a
page makes a prompt prefill that could have been resumed. It never makes a request fail and never
supplies a byte that was not checked. Every consumer path below ends in either a verified page or
"not cached".

**The decode step never touches the network.** `TieredPageStore::read` refuses a pool-resident
page with `KvError::PageRemote` instead of fetching it. Pages come back from the pool only at
admission (`KvCache::begin_sequence`) and on an explicit resume (`KvCache::resume_prefix`), both
before a request's first step.

---

## 2. Names

All three are the first 128 bits of a BLAKE3 hash, each under its own derive-key context
(`pool/uid.rs`).

| Name | Covers | Used for |
| :--- | :--- | :--- |
| `ModelFingerprint` | arm kind, `config.json` bytes, tokenizer bytes, `KV_LAYOUT_VERSION` (each input length-prefixed) | selects a section; carried in every frame |
| `PageUid` | `blake3(fingerprint, uid of the page before, this page's 64 token ids)`; the page before the first is all zero | the pool's only address for a page |
| `PageDigest` | a page's 56,960 payload bytes | travels with the page both ways; checked on both sides |

The chain makes a uid a name for the whole prefix up to and including its page, so two sessions
that share a prefix share its uids and its pool pages, and the pool never sees a token id.
`KV_LAYOUT_VERSION` is 1; raising it retires every page written under the old layout without a
migration, because their fingerprints stop matching.

---

## 3. Wire protocol

TCP, one request and one response at a time on a connection, all integers little-endian
(`pool/wire.rs`). A frame is a 32-byte header and a body:

```text
offset  size  field
     0     4  magic, "KVP1"
     4     1  operation
     5     1  status (zero in a request)
     6     2  reserved, zero
     8     4  request id, echoed in the response
    12     4  body length, at most 64 MiB
    16    16  model fingerprint
```

| Operation | Request body | Response body |
| :--- | :--- | :--- |
| 1 `Hello` | protocol version, layout version, page bytes (16 B) | section pages, pool pages, capacity (32 B); or the section's own geometry under `GeometryMismatch` |
| 2 `Probe` | n uids (at most 65,536) | n bytes, 1 = held |
| 3 `Get` | n uids | per uid: one byte, then digest and payload when it is 1 |
| 4 `Put` | n times (uid, digest, payload) | n bytes: 0 stored, 1 exists, 2 full, 3 digest mismatch |
| 5 `Delete` | n uids | u32, pages removed |
| 6 `Stat` | empty | twelve u64 counters |
| 7 `Sync` | empty | empty, once every removal so far is durable |

`Get` and `Put` carry at most 256 pages a frame (fewer if 64 MiB would not hold them). Statuses:
0 `Ok`, 1 `GeometryMismatch`, 2 `BadRequest`, 3 `Unsupported` (another protocol version),
4 `Internal`; the body of the last three is a message.

A connection opens with `Hello`, which binds it to one section. Any other operation first, or a
later frame naming another fingerprint, is answered `BadRequest`; the connection stays usable. A
frame that is not of this protocol closes the connection.

**Geometry is refused on both sides.** The pool writes a section's page size and layout version
when the section is created and refuses a `Hello` that declares anything else, answering with what
it holds. The consumer checks the page size and protocol version in the reply for itself, so a
pool that answered `Ok` for another geometry is not believed either. This is the hot-swap safety
rule of the issue.

---

## 4. The daemon's storage

```text
<root>/sections/<fingerprint hex>/
    section.toml     page_bytes, layout_version, slots_per_slab; written once
    manifest.wal     64-byte records
    slab-000000.dat  slots_per_slab pages back to back (1 GiB a slab by default)
    slab-000001.dat  ...
```

A manifest record:

```text
offset  size  field
     0     4  magic, "KVWL"
     4     1  kind: 1 admit, 2 remove
     8     8  slot
    16    16  uid
    32    16  payload digest (zero in a remove)
    56     8  check: BLAKE3 of bytes 0..56, first 8 bytes
```

**A page is in the pool exactly when the manifest says so.** A put:

1. checks every payload against the digest sent with it (a mismatch is answered per page and
   reaches no slot);
2. reserves a slot for each new uid, and makes every removal recorded so far durable, so a freed
   slot is never rewritten while the manifest could still name its old page;
3. writes the payloads and `fdatasync`s the slab files;
4. appends the admit records and `fdatasync`s the manifest;
5. updates the in-memory index and answers.

So an acknowledged page is durable, and `kvpd` has no shutdown step: stopping it, killing it and
losing power are the same case. At start each section's manifest is replayed:

* replay stops at the first record that is short or fails its check, and cuts the file back to
  the last whole record, so later appends land on a record boundary;
* a payload with no record is not a page, and its slot is free;
* a record whose slot lies past the end of its slab file is refused, since no payload can be there;
* if two records claim one slot the later wins.

Replay does not read payloads (that is the size of the tier). What it takes on trust is checked at
the only place it matters: every `Get` reads the payload, digests it and compares with the
manifest before sending, and a page that fails is removed and answered as a miss
(`digest_mismatches`). The consumer checks the same digest again on arrival.

A manifest write that fails part way is cut back to the last whole record; if that fails, or an
`fdatasync` of the manifest fails, the section refuses writes until `kvpd` is restarted (reads
continue). The manifest is rewritten as one admit per live page, oldest use first, once it holds
more than twice as many records as there are live pages (and at least 4,096 more).

Buffered I/O with `fdatasync`, no `O_DIRECT`: the daemon is meant for whatever always-on machine
has spare disk, and the page cache of that machine is the read cache.

**Space.** `disk_bytes` bounds what the slab files occupy across all sections. A section grows
until the pool's allocation reaches the budget; from then on a put into it evicts that section's
least-recently-used page and takes its slot. One put at a time runs in a section; gets run
alongside it. Section 9 lists what this leaves out.

**Configuration** (`kvpd --config kvpd.toml`, or `--root` and `--disk-bytes`; flags override the
file; an unknown key is refused):

```toml
listen = "127.0.0.1:7424"   # default; loopback
root = "/var/lib/kvpd"
disk_bytes = "400GiB"       # a byte count, or a count with KiB, MiB, GiB, TiB
slab_bytes = "1GiB"         # optional
```

**Trust.** The listener is unauthenticated and unencrypted, like the links inside a serving group.
It binds to loopback unless told otherwise, and belongs on a trusted network only. The digests
catch accidents (a torn write, a failing disk, a slot reused under a reader), not an adversary: a
pool that wanted to could send any bytes with a digest to match. A consumer trusts the pool it is
pointed at as far as it trusts its own disk.

---

## 5. The consumer

`PoolClient` holds one lazily opened connection. Every connection starts with `Hello`. A failure
drops the connection, marks the pool away (`PoolSnapshot::degraded`) and makes calls fail fast
for `retry_interval` (5 s) instead of waiting out a timeout on each; a stream that was open
before the failing request earns one retry on a fresh connection. Defaults: 2 s to connect, 30 s
per read or write. Errors are two kinds, and callers treat them differently:
`KvError::PoolUnavailable` (away: carry on without it) and `KvError::PoolRefused` (it answered
and said no: a configuration error, surfaced).

`PoolDiskBackend` is a `TierBackend` for the new `Tier::PoolDisk`, the optional fourth tier of
`TieredPageStore` below NVMe:

* **spill.** When NVMe is full its victim is written to the pool. If the pool is away, refuses
  or is full, the spill reports `CapacityExceeded` exactly as a full terminal tier does, and the
  cache evicts as it would with no pool (`pool_refusals`).
* **promote.** At admission a pooled page is fetched, checked and placed in UMA. A pool that is
  away ends the usable prefix there and leaves the index alone. A pool that answers and no longer
  has the page is final: the page and everything under it in the radix tree leave the index
  (`RadixTree::remove_subtree`), and the next prefill writes them again.
* **remove.** Evicting a pooled page forgets it locally and leaves the pool's copy, which is
  named by content and may be wanted by another session or a later boot.
* **replay guard.** The pool is a publish path like any tier: a write from a thread inside a
  bounded replay is refused before anything leaves the machine.

`KvCache` binds every page it writes to its uid (`PageUidBook`), and adds two calls:

* `archive_prefix(tokens)` copies a prompt's cached pages to the pool (a record, not a spill: the
  pages stay local). Synchronous in this milestone: when it returns, what it counted is durable.
* `resume_prefix(tokens)` chains the prompt into uids, probes the ones past the locally cached
  prefix, fetches the unbroken run from the first, and imports each page into NVMe and then into
  the radix index, in that order. A missing page or a failed digest ends the run, because a
  prefix is usable only up to its first gap. `begin_sequence` then plans the prompt against local
  residency as always, including the bounded replay of the SWA tail, which the pool does not hold.

Both report a pool that is away in their outcome (`pool_away`) instead of failing.

**Configuration.** `KvCacheConfig::pool` takes a `PoolConfig`. `PoolConfig::from_env` reads
`SPARKFLASH_POOL` (`host:port`) and `SPARKFLASH_POOL_PAGES` (the consumer's cap on pages it keeps
in the pool's disk tier, default 512 GiB of pages); an unusable value, or a cap with no pool, is
refused rather than ignored.

---

## 6. Telemetry

| Where | Counters |
| :--- | :--- |
| `KvStoreSnapshot` | `pool_spills`, `pool_reads`, `pool_refusals` |
| `KvCacheSnapshot` | `pool_disk_pages`, and `pool` (below) when the cache has one |
| `PoolSnapshot` (consumer) | `puts`, `put_dedups`, `put_refusals`, `gets`, `get_hits`, `get_misses`, `digest_mismatches`, `probes`, `failures`, `connects`, `bytes_sent`, `bytes_received`, `degraded` |
| `PoolStat` (daemon, by `Stat`) | `section_pages`, `pool_pages`, `capacity_bytes`, `used_bytes`, `puts`, `put_dedups`, `put_refusals`, `gets`, `get_hits`, `digest_mismatches`, `evictions`, `deletes` |

---

## 7. Gating tests

All in `crates/sparkflash-kvpd/tests/loopback.rs`, against a real `kvpd` on a loopback socket.

| The issue's gate | Test |
| :--- | :--- |
| byte-exact loopback roundtrip | `a_page_comes_back_byte_for_byte_across_the_wire_and_a_restart` |
| WAL crash replay admits nothing unflushed | `a_crash_admits_nothing_the_manifest_did_not_make_durable` (payload without a record, torn record, damaged record, record past the slab's end); `killing_the_daemon_loses_no_acknowledged_page` (SIGKILL of the binary) |
| mismatched `page_bytes` refused both sides | `a_section_refuses_another_page_size_on_both_sides` |
| replay guard holds through the pool backend | `the_replay_guard_holds_through_the_pool_backend` |

And beyond the four: stored bytes that rot are never served; out-of-order and foreign frames are
refused; a full pool evicts its least recently used page; a recorded prefix is resumed by a fresh
cache through a restart of the pool; a hole ends a resume at the hole; a pool that is away costs
hits and nothing else; a spilled page is promoted back whole and a lost one is prefilled again.

---

## 8. What does not use it yet

`sparkflash serve` does not. The served engines keep their KV in device rings and lane memory and
reuse prefixes through the runtime; none of them goes through `KvCache`, which today has no user
outside its own crate. So `SPARKFLASH_POOL` is read by `PoolConfig::from_env` for whoever builds a
`KvCache`, and setting it on a serving node changes nothing until the serve path is given a host
page export and import at the `KvCache` seam. That work is not part of this milestone and is the
precondition for the boot-resume behaviour being visible in production.

---

## 9. Choices this milestone made, and what is left

Made here where the issue was silent, to be reviewed (D161):

* **One pool tier.** Only `Tier::PoolDisk`. `PoolRam` and its watermark are milestone 2.
* **Eviction is per section.** The issue asks for a global LRU across models with an optional
  fair share. Sections have different slot sizes, so taking room from one for another means
  reclaiming whole slabs, which is not built. Today a section evicts only its own pages, and a
  model that arrives when the budget is already allocated is answered `Full`.
* **No retention.** `SEAL`, `PIN` and `keep_until` are milestone 2; until then nothing protects a
  recorded context from the section's own LRU.
* **Record is synchronous.** Write-behind is milestone 2.
* **No scrubber.** Stored pages are verified when read, not in the background.
* **Slots are never returned to the filesystem.** A section's slab files only grow.
* **BLAKE3** is a new workspace dependency.
* **Port 7424**, loopback by default.

Left for the later milestones as the issue lists them: `PREPARE` and the `pool` CLI (2), several
contributors (3), an RDMA `Get` (4).
