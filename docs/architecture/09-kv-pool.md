# 09 — The remote KV pool

Issue 24 asks for a small server, `kvpd`, that lets an always-on machine contribute memory and
disk to the KV cache, so that a serving node can spill cached state past its own tiers, record a
conversation so it survives the node's restarts, and keep several models' caches side by side.

This document records what is built and how. It is written from the code, not ahead of it. The
choices the issue left open are listed in section 11 and in [DECISIONS.md](../DECISIONS.md) D161, the remote KV pool.

Code:

* `crates/sparkflash-kv/src/pool/`: names (`uid.rs`), the wire protocol (`wire.rs`), the shared
  secret (`auth.rs`), the consumer (`client.rs`), and the serve path's state store (`state.rs`);
* `crates/sparkflash-kvpd/`: the daemon;
* `crates/sparkflash-model/src/state.rs`: what a sequence's state is, and the `StateStore` an
  engine hands it to;
* `crates/sparkflash-runtime/src/keep.rs` and `engine.rs`: the tick engine's record, spill and
  resume;
* `crates/sparkflash-cli/src/serve/kv_pool.rs`: the `sparkflash serve` flags.

---

## 1. Two rules everything else follows from

**The pool can only lose cache hits.** A pool that is away, full, slow, restarted, or has lost a
page makes a prompt forward rows it could have taken up. It never makes a request fail and never
supplies a byte that was not checked. Every consumer path below ends in either a verified state
or "not cached".

**The decode step never touches the network.** Writes are queued and sent by another thread.
The one read that waits on the pool is a request's own thread asking for its prompt's state,
before the prompt is handed to the engine. In `sparkflash-kv`, `TieredPageStore::read` refuses a
pool-resident page with `KvError::PageRemote` instead of fetching it.

---

## 2. Names

All are the first 128 bits of a BLAKE3 hash, each under its own derive-key context
(`pool/uid.rs`).

| Name | Covers | Used for |
| :--- | :--- | :--- |
| `ModelFingerprint` | arm kind, `config.json` bytes, tokenizer bytes, `KV_LAYOUT_VERSION` (each input length-prefixed); `derive(label, detail)` makes another from it | selects a section; carried in every frame |
| `PageUid` | `blake3(fingerprint, uid of the page before, this page's 64 token ids)`; the page before the first is all zero | the pool's only address for a page |
| `PageDigest` | a page's payload bytes | travels with the page both ways; checked on both sides |

The chain makes a uid a name for the whole prefix up to and including its page, so two sessions
that share a prefix share its uids and its pool pages, and the pool never sees a token id.

A served model's section is derived in two steps. `sparkflash serve` derives the model's from
the arm, the checkpoint's `config.json` and `tokenizer.json`, the names and sizes of its
`*.safetensors` files and the operator's `--kv-pool-namespace`. The store then derives two from
it and the arm's `StateShape` (a spelled-out layout and the bytes a position takes): one for
rows, one for tails. Two arms, two layouts of one arm, two fine-tunes or two namespaces never
read each other's bytes. The build is not part of the name: a change to what an arm's rows hold
raises the layout number in that arm's signature. A drafter is not part of it either: its rings
ride in the recurrent state, speculation is lossless, and a state recorded with another drafter
costs acceptance and nothing else.

---

## 3. Wire protocol

TCP, one request and one response at a time on a connection, all integers little-endian
(`pool/wire.rs`). Protocol version 2. A frame is a 32-byte header and a body:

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
| 8 `Challenge` | the consumer's 32-byte nonce | the pool's 32-byte nonce, then one byte: 1 when the pool asks for a secret |
| 1 `Hello` | protocol version, layout version, page bytes, then a 32-byte proof | section pages, pool pages, disk and RAM capacity, then a 32-byte proof; or the section's own geometry under `GeometryMismatch` |
| 2 `Probe` | n uids (at most 65,536) | n bytes: 0 absent, else the tier holding the page (1 disk, 2 RAM) |
| 3 `Get` | n uids | per uid: one byte as for a probe, then digest and payload when it is not 0 |
| 4 `Put` | one byte, the tier asked for, then n times (uid, digest, payload) | n bytes: 0 stored, 1 exists, 2 full, 3 digest mismatch |
| 5 `Delete` | n uids | u32, pages removed |
| 6 `Stat` | empty | sixteen u64 counters |
| 7 `Sync` | empty | empty, once everything acknowledged so far is durable |
| 9 `Prepare` | u64, bytes of the section to have in the RAM tier | u64, the pages moved up |

`Get` and `Put` carry at most 256 pages a frame (fewer if 64 MiB would not hold them). Statuses:
0 `Ok`, 1 `GeometryMismatch`, 2 `BadRequest`, 3 `Unsupported` (another protocol version),
4 `Internal`, 5 `Unauthorized`; the body of the last four is a message.

A connection opens with `Challenge` and then `Hello`, which binds it to one section. Any other
operation first, or a later frame naming another fingerprint, is answered `BadRequest`. A frame
that is not of this protocol closes the connection.

**Geometry is refused on both sides.** The pool writes a section's page size and layout version
when the section is created and refuses a `Hello` that declares anything else, answering with
what it holds. The consumer checks the page size and protocol version in the reply for itself.

**The secret is proven, never sent** (`pool/auth.rs`). The hello carries a BLAKE3 keyed hash,
under a key derived from the secret, of both nonces, the section's fingerprint and the hello
itself; the pool answers with a proof of its own, so a consumer also knows it is talking to a
pool that holds the secret. The frames after the hello are neither encrypted nor authenticated:
the secret keeps out everything that can only connect, not something that can alter traffic
between the two machines.

TCP was kept (decision 5 of section 11): the pool's work is bulk transfers of megabyte pages,
where a framed stream over several connections runs at the link's rate (section 10).

---

## 4. The daemon's storage

```text
<root>/sections/<fingerprint hex>/
    section.toml     page size, slot size, layout version and slots per slab; written once
    manifest.wal     64-byte records: which uid lives in which slot, with which digest
    slab-000000.dat  slots_per_slab slots back to back (1 GiB a slab by default)
    slab-000001.dat  ...
```

**Two tiers, one budget each across every model.** The RAM tier is a map from uid to bytes. It
is what a read is quickest from, and it holds what was used last: a spill lands there alone,
and a page stored on disk or read from it leaves a copy there (a recording goes to disk at
once, so without the copies the tier stays empty). When it is over `ram_bytes` the pool's least
recently used RAM pages, whichever model they belong to, are dropped from memory, those the disk
tier does not hold once they are written to it. The disk tier is slab files of fixed-size slots; `disk_bytes` counts the
slots that hold pages. When a put needs a slot and the budget is spent, the pool's least
recently used disk page gives way, again whichever model it belongs to. A slot freed in one
section is handed back to the filesystem (a hole is punched in the slab file) so another
section's pages can use the space; a slot is the page rounded up to 4096 bytes, which is what
lets a hole give all of it back.

**A page is in the disk tier when the manifest says so and the bytes in its slot match the
record's digest.** The second half is checked on every read, before a byte is sent; a page that
fails is removed and answered as a miss. The consumer checks the same digest again on arrival.

**Durability** is `background` by default: a put is acknowledged once its payload and its
record are written, and a thread makes both durable about once a second. A crash of the machine
can lose pages that were acknowledged. It cannot make the pool serve a wrong page: a record
whose payload never reached the disk fails the digest check, and a torn record fails its own
check, at which replay stops and cuts the manifest back. Killing the daemon alone loses nothing
that was written. `strict` makes the payload durable, then the record, and only then
acknowledges. A pool stopped with a signal moves its RAM tier down to disk and syncs first; a
pool that dies loses its RAM tier, and that is a cache miss.

Replay at start does not read payloads (that is the size of the disk tier). It stops at the
first record that is short or fails its check and cuts the file back to the last whole record;
a record whose slot lies past the end of its slab file is refused; if two records claim one
slot the later wins.

**Configuration** (`kvpd --config kvpd.toml`, or flags; flags override the file; an unknown key
is refused):

```toml
listen = "192.0.2.20:7424"       # default 127.0.0.1:7424
root = "/var/lib/kvpd"
disk_bytes = "200GiB"            # a byte count, or a count with KiB, MiB, GiB, TiB
ram_bytes = "20GiB"              # optional; absent or 0: no RAM tier
slab_bytes = "1GiB"              # optional
durability = "background"        # optional; or "strict"
sync_interval_ms = 1000          # optional
secret_file = "/etc/kvpd.secret" # owner-only file, at least 16 bytes
allow = ["192.0.2.10"]           # optional; addresses or networks that may connect
allow_unauthenticated = false    # optional; true lets a non-loopback pool run with no secret
```

**Trust.** A pool cannot check that a page's bytes belong to the uid they were stored under, so
whoever can store pages can plant state a model will attend over, and whoever can read them
holds a prompt's cached state. A pool that listens beyond loopback therefore refuses to start
without a secret (unless `allow_unauthenticated` says that is meant), and a peer the allow-list
does not name is dropped before a byte is read. The link is not encrypted, as the links inside a
serving group are not.

---

## 5. The consumer

`PoolClient` holds one lazily opened connection. A failure drops the connection, marks the pool
away (`PoolSnapshot::degraded`) and makes calls fail fast for `retry_interval` (5 s) instead of
waiting out a timeout on each; a stream that was open before the failing request earns one
retry on a fresh connection. Defaults: 2 s to connect, 30 s per read or write. Errors are two
kinds: `KvError::PoolUnavailable` (away: carry on without it) and `KvError::PoolRefused` (it
answered and said no: a configuration error, surfaced).

Two things use it.

### 5.1 `KvCache` (the paged store of `sparkflash-kv`)

`PoolDiskBackend` is a `TierBackend` for `Tier::PoolDisk`, the optional fourth tier of
`TieredPageStore` below NVMe: NVMe's victim spills to the pool, a pooled page is promoted at
admission, an evicted pooled page is forgotten locally and left in the pool, and the replay
guard holds through it. `KvCache::archive_prefix` copies a prompt's cached pages to the pool
and `KvCache::resume_prefix` brings an unbroken run back. No served engine goes through
`KvCache` today; this path is exercised by its tests.

### 5.2 The serve path

The served engines keep each sequence's state in device memory and reuse prefixes through the
runtime. `PoolStateStore` (`pool/state.rs`) is the pool as that runtime's `StateStore`, and
section 6 describes it.

---

## 6. The serve path

### 6.1 What a state is

A sequence's state is handed out at its rewind point, the end of its last prompt: the rows
below it are positional and never rewritten, and the arm kept its recurrent state there. The
arm exports three things through `PlanLane` (`state_shape`, `export_rows`, `import_rows`,
`export_point`, `import_point`):

* **rows**: the bytes every position added, region after region; 64 positions make a page;
* **the point**: the recurrent state at the position (and, for a sliding window, the rows a
  continued prompt still reads);
* **a shape**: the bytes a position takes and a signature spelling the layout out.

| Arm | Rows a position | Point |
| :--- | :--- | :--- |
| base device group (`--tp4-rank`, a group of one included) | each lane part a position addresses, in lane order, sharded by rank | the rewind checkpoint and each sliding window's recent rows (D170: the pool through the runtime's shared Keep) |
| Dory single-process arm (`sparkflash-model-dory`) | the full-attention K and V planes | for each sliding plane, the window's rows and one prompt tile more, in position order |

An arm whose sequences cannot hand their state out has no shape, and an engine given a store
refuses to start over it. That is today's state of the base walk of `deepseek-forward`
(DeepSeek, GLM, Inkling and Qwen3.8 on the base), of a tensor-parallel group, and of a walk
that skips the prompt decoder.

An arm whose point is always empty says so in its shape (`StateShape::rows_alone`): the dense
arm for a model with no recurrent layer, Dory with no sliding plane. Its rows are its whole
state, so any whole page boundary below which the pool holds every page is a position it can
be resumed at.

### 6.2 Record, spill, resume, fork

The tick engine (`keep.rs`) uses the store four ways, each of which `--kv-pool-uses` can turn
off:

* **record.** When a request ends, its lane's state at the rewind point is handed over: the
  tail is copied at once, the pages a few a turn of the engine's loop (4 MiB a turn while a
  request waits on a tick, 64 MiB while the engine is idle). A conversation that stays on its
  lane hands over only the pages it added.
* **spill.** A lane about to be given to another conversation hands its state over whole
  first, to the RAM tier, or drops it when the store's queue has no room.
* **resume.** A prompt's thread asks the store for the state of the longest beginning of the
  prompt that ends past what the engine holds itself: past where the prompt would resume on the
  lane it is about to be placed on, or by a copy from another lane. A lane that shares the
  prompt and cannot go on from it (its window rings slid past the place) counts for nothing. The
  lane imports the state and forwards the rest. A state the lane cannot take costs the hit and
  nothing else. The state is written into the lane's own sequence, cleared in place as a prompt
  from the start clears it, so a resume opens no sequence.

* **fork.** A prompt that shares whole pages with a recorded sequence, and no state, leaves
  one where they end (below).

A lane the engine does give up (an idle one evicted for room, or one whose prompt failed
before it ran) gets a fresh sequence, and the runtime's `release_slot` gives the old one up
before it opens the next. It used to open first, and a sequence holds buffers of its own
(2.2 GiB on Qwen3.6, about twice that on Qwen3.8), so at each release a process held one
sequence more than it has lanes. The Qwen arm keeps a dropped sequence's buffers for the next
one opened, and held that extra one for good from its first eviction on; in the new order the
fresh sequence takes the old one's buffers.

A state is whole in the pool or not there: pages are named by the chained uid of their ids, a
tail (the rows past the last whole page, then the point, in 1 MiB parts) is written only once
the pool holds every page under it, and its first part, which is what a resume looks for, goes
last.

**A tail is named by the ids before its last**, and says its last id itself. A chat template
may end a prompt on an id that its next turn merges into another: a generation prompt that
ends on `<think>` and `\n` is written `<think>` and `\n\n` once the turn is history. The next
turn's ids then part from the recorded state at that one id, and a name over all of them would
never be found. Within a process the serving host already handles this for a held sequence:
it spells the prompt with the held ids where they spell the same bytes (`respelled_prompt` in
`sparkflash-serve`). For a fresh sequence it now asks the store the same question
(`ModelSession::stored_spelling`, `StateStore::spelling`): the store names the ids of the
longest state that agrees with the prompt up to its last id, the host spells the prompt with
them, and asks again, once for every turn of the conversation, until the store names nothing
longer. The sequence is handed that spelling and takes the state up by its exact ids. A state
that the sequence then leaves in the pool costs the hit and nothing else: it forwards the
conversation's own spelling. This needs the host's reuse by text, which is on by default.

**An image is named by its content.** Its positions hold one placeholder id whatever the
picture, so whoever hands the store ids hands it their names (`sparkflash_model::state::state_ids`):
a token is its id, and an image's positions, its delimiters too, are words of the key over the
image's canvas and grid. A conversation about a picture is recorded, found and forked like any
other, and the same words about another picture are another conversation. A text's names are its
ids, so the states recorded before images had names are still found.

**A group's prompt leaves its state short of its end.** A chat prompt ends on the ids that open
the reply, and the next turn writes them another way, at times with the last id of the user's own
text. The base device group keeps no spelling of its own to go back to, so a state at the
prompt's very end would be no beginning of the next turn. Its scheduler leaves the state at the
last resume boundary eight positions before the end (`sparkflash_runtime::tick::prompt_point`),
and the turn that takes it up forwards those few rows again.

**Where prompts part.** Two prompts often share a beginning and no turn: one system prompt or
document, then another question. The states recorded for the first end past the place they
part at, so by name alone the second finds nothing. The pages are another matter: a page's
uid is chained over the ids before and in it, so the second prompt's own page names are the
first's as far as the two agree. The pool is therefore already the index of what prompts
share, and no tree of ids is kept beside it, in the consumer or in the daemon (which never
sees an id). A resume probes the prompt's page uids once; the leading run the pool holds is
the shared part, and where it ends is the prompt's **fork**.

What the fork is worth depends on the arm:

* An arm whose rows are its whole state is resumed there from the pages alone, with an empty
  tail, when no longer state of the prompt is held.
* Any other arm needs its recurrent state at the fork, which nobody kept: the first prompt
  passed that position in the middle of a chunk. The store answers the fork with the resume
  (`Resumed::fork`) when it is at least `min_gain` positions past every state the pool holds
  of the prompt and past what the engine holds itself, and when a state there would pay
  (below). The engine then ends a part of the prompt exactly at the fork
  (`TickEngine::fork_at`; the runtime calls the position a waypoint and keeps the rewind point
  there, `Runtime::mark_waypoint`), exports the point, and hands it over as a tail with no
  rows (`Keep::fork`): the pages under it are in the pool by definition, so nothing else is
  sent. The prompt then goes on, and its rewind point moves to its end as always. The next
  prompt that begins the same way finds that tail by name, like any recorded turn.
* A device group is not cut at the fork (D258: a group leaves its state at a chunk end). Every
  rank leaves the prompt's state at the last position its own chunks end at before the fork,
  with the rows past the last whole page in the tail: the prompt that leaves it runs the chunks
  it would have, and the one that takes it up runs the rest in those same chunks. Its point is
  the window rows before the position, so this holds for a stack with no recurrent block and no
  drafter with a lane state of its own (DeepSeek); the others use the pool without forks. A
  state left in mid-prompt has no decoder windows, so a prompt that ends fewer rows past it than
  the decoder layers need is answered from the next shorter state.

A waypoint costs the prompt that leaves it one part boundary (the chunks before and after it
are the sizes they would have been, cut once) and one export of the point, and the pool one
tail, the size of the point: 63 MiB on Qwen3.6, 193 MiB on Qwen3.8 (section 10 has what that
came to on the test bed). The drafter of the Qwen arm commits the rows
of its sliding window before the prompt's end as the prompt is forwarded; a pass now carries
the distance to a waypoint too (`PlanPass::rows_to_point`), so the window before the waypoint
is committed and the point kept there holds the rings a resumed prompt drafts from.

Nothing forks where it could not help. A conversation's next turn shares its pages up to its
own recorded tail, so it has no fork past it. A prompt forwarded whole in one pass leaves none,
nor does the single-process engine at a fork inside an image, whose rows it forwards together. A
fork whose tail would be slower to fetch than its
positions are to forward is not left once both rates are measured (the size of the last tail
seen stands for the one to come), so a link on which no state pays costs at most the first
waypoint of a process. `--kv-pool-uses resume,record,spill` turns forks off.

**Write-behind.** `put_pages` and `put_tail` push onto a queue bounded in bytes
(`--kv-pool-queue-mib`, 1024 by default) and return; one thread drains it. A page or a tail the
pool already holds is not sent again. What does not fit is dropped, counted, and recorded again
by the next request. The writer sends nothing while a resume reads from the pool, and looks
every 8 MiB: a request waits on its resume and nothing waits on a recording, and on a link
whose two directions share the air an upload beside a fetch takes a third of its rate
(section 10).

**Weighing a resume.** Carrying a state over the link can take longer than forwarding its
positions again. A resume therefore compares the bytes to fetch at the link's measured rate
with the positions it would save at the engine's measured prompt rate (the engine reports the
rate of every prompt that forwards at least 1,024 positions). A process that has measured
neither uses the rate stamped into the tail when it was recorded and the time the tail's first
part took. A process that resumes its prompts forwards too few positions to measure a rate of
its own: it keeps the rate of the last tail it read, weighs with that, and stamps it into the
tails it records, so the process after it weighs too. A state that loses is left in the pool,
the prompt is forwarded, and one line says so with both estimates. `--kv-pool-resume always`
takes every state regardless.

### 6.3 `sparkflash serve`

| Flag | Environment | Meaning |
| :--- | :--- | :--- |
| `--kv-pool HOST:PORT` | `SPARKFLASH_POOL` | the pool; without it nothing below is accepted |
| `--kv-pool-secret-file FILE` | `SPARKFLASH_POOL_SECRET_FILE` | the shared secret (owner-only file) |
| `--kv-pool-pages N` | `SPARKFLASH_POOL_PAGES` | this consumer's cap on disk-tier pages |
| `--kv-pool-uses LIST` | `SPARKFLASH_POOL_USES` | any of `resume`, `record`, `spill`, `fork`; default all |
| `--kv-pool-queue-mib N` | `SPARKFLASH_POOL_QUEUE_MIB` | the write queue, default 1024 |
| `--kv-pool-namespace NAME` | `SPARKFLASH_POOL_NAMESPACE` | keeps deployments apart |
| `--kv-pool-resume WHEN` | `SPARKFLASH_POOL_RESUME` | `faster` (default) or `always` |

A pool flag is never accepted and ignored. One given without `--kv-pool`, an address that is
not `host:port`, a secret file others can read, or a use that is not one is refused at the
parse. So is `--kv-pool` with `--synthetic`, `--tp4-rank` or `--recurrence-rank`. A serve that
was given a pool and starts no engine that binds it is refused before it listens, with the
serves that do: the single-process Dory arm and a base device group of any world. A device
group does not stop a prompt at a fork: a pool given no `--kv-pool-uses` serves resume, record
and spill, and one that names fork is refused (D208: no fork on the pool for moved releases).

```text
sparkflash serve --model <id> --kv-pool 192.0.2.20:7424 --kv-pool-secret-file ~/.config/kvpool.secret
```

---

## 7. Telemetry

| Where | Counters |
| :--- | :--- |
| `KvStoreSnapshot` | `pool_spills`, `pool_reads`, `pool_refusals` |
| `KvCacheSnapshot` | `pool_disk_pages`, and `pool` (below) when the cache has one |
| `PoolSnapshot` (consumer) | `puts`, `put_dedups`, `put_refusals`, `gets`, `get_hits`, `get_misses`, `digest_mismatches`, `probes`, `failures`, `connects`, `bytes_sent`, `bytes_received`, `degraded` |
| `PoolStat` (daemon, by `Stat`) | `section_pages`, `pool_pages`, `capacity_bytes`, `used_bytes`, `puts`, `put_dedups`, `put_refusals`, `gets`, `get_hits`, `digest_mismatches`, `evictions`, `deletes`, `ram_capacity_bytes`, `ram_used_bytes`, `ram_hits`, `demotions` |
| `PoolStateTelemetry` (serve path) | `pages_queued`, `pages_stored`, `pages_already_held`, `dropped`, `tails_stored`, `tails_withheld`, `resumes`, `resumed_tokens`, `resume_misses`, `resume_skips`, `resumed_bytes`, `forks` |
| `KeepCounts` (tick engine) | `recorded`, `spilled`, `forked`, `dropped`, `resumed`, `refused` |

A serving process logs one line when its write queue empties (bytes, seconds, pages stored and
already held, positions resumable), one for each resume (positions, bytes, seconds), one
for each state left in the pool, and one for each fork answered (the pages held, the furthest
state, where the prompt leaves one).

---

## 8. Gating tests

`crates/sparkflash-kvpd/tests/loopback.rs`, against a real `kvpd` on a loopback socket:

| The issue's gate | Test |
| :--- | :--- |
| byte-exact loopback roundtrip | `a_page_comes_back_byte_for_byte_across_the_wire_and_a_restart` |
| crash replay admits nothing unflushed | `a_crash_admits_nothing_the_manifest_did_not_make_durable`; `killing_the_daemon_loses_no_acknowledged_page`; `asking_the_daemon_to_stop_keeps_every_page_and_killing_it_serves_no_wrong_one` |
| mismatched `page_bytes` refused both sides | `a_section_refuses_another_page_size_on_both_sides` |
| replay guard holds through the pool backend | `the_replay_guard_holds_through_the_pool_backend` |

And beyond the four: stored bytes that rot are never served; out-of-order and foreign frames
are refused; a full pool makes room from whichever model was used longest ago; the RAM tier
fills and moves its oldest pages to disk; a pool with a secret serves only a consumer that
proves it; an address off the allow-list is dropped; a recorded prefix is resumed by a fresh
cache; a hole ends a resume at the hole; a pool that is away costs hits and nothing else.

`crates/sparkflash-kvpd/tests/state_store.rs` holds the serve path's store against the same
daemon: a recorded position is resumed whole by another process and shares its beginning; a
position with a page missing is neither resumed nor made resumable; a spill goes to the RAM
tier and comes back; a state slower to fetch than to forward is left in the pool, and a
process that only resumed hands the recorded rate on; a pool that
is away or a full queue costs the recording and nothing else; a prompt that parts from a
recorded one is answered its fork, a tail put there with no page is found by a third process,
and no fork is answered below a held state, to a store not asked for forks, or where the fetch
would not pay; an arm whose rows are its whole state is resumed at the fork from the pages
alone. A unit test beside the store
(`the_writer_stands_aside_until_no_resume_reads`) holds the writer's wait.

`crates/sparkflash-runtime/tests/tick_engine_state.rs` holds the engine: a finished request is
recorded and another engine goes on from it; a conversation that stays on its lane hands over
only its new pages; a lane given to another conversation spills first, and the state that
comes back is written into the lane's own sequence with no other opened; a state the lane
cannot take costs the hit; an engine that cannot use a store refuses it; a served session records at
its park and the next process resumes; a prompt that parts from a recorded one ends a part at
the fork on both prompt paths, hands a lone tail over there, and a third prompt resumes from
it with every byte checked; a fork is left only where the prompt passes and only when asked
for; served sessions fork where their prompts part.

---

## 9. What does not use it yet

* **The base walk.** DeepSeek, GLM, Inkling and Qwen3.8 on the base are served by
  `deepseek-forward`'s walk, whose sequences do not hand their state out. A serve of one of
  them with `--kv-pool` is refused. This is the precondition for the pool in production.
* **Groups.** A tensor-parallel or recurrence group's ranks each hold a share of a state; the
  pool keeps one process's.

---

## 10. Measured on the test bed

One model host (a 48-SM GB10 laptop on Wi-Fi) and one pool host (x86-64, ZFS, 1 GbE), 200 GiB
of disk and 20 GiB of RAM tier, a secret and a one-address allow-list.

**The link.** The laptop's radio and the regulatory domain allow 160 MHz channels, but the
access point's 5 GHz radio it joined announces 40 MHz ones, and nothing of that network was
seen in the 6 GHz band: the radio reports 344 Mbit/s towards the laptop and 206 Mbit/s from
it. Measured back to back, 256 MiB each way:

| | to the pool | from the pool |
| :--- | ---: | ---: |
| a plain TCP stream, one connection | 16.0 to 16.9 MiB/s | 31.7 to 32.2 MiB/s |
| plain TCP, four connections | 16.3 to 17.0 MiB/s | 30.7 to 31.9 MiB/s |
| the pool's pages, one connection | 16.3 to 16.9 MiB/s | 28.8 to 29.9 MiB/s |
| the pool's pages, four connections | 16.7 MiB/s | 31.0 to 31.6 MiB/s |

The pool rows are the `pool_link` example of `sparkflash-kv` (2,560 KiB pages of noise written
to the disk tier, read back, compared and removed). The pool moves pages at the rate the link
moves bytes, so what bounds every figure below is the link and not the protocol; the several
connections of a resume are worth the last few percent, the gap of one connection being the
pause between a frame and the next request.

Each model served one conversation of three turns over a 6.5k-token document (greedy, 96
tokens a turn) with the pool, was restarted and asked turn 3 again with the default weighing,
restarted and asked it with `--kv-pool-resume always`, and restarted and asked it with no pool.

The Qwen arms ran with `--fuse-batch --concurrency 2`, Qwen3.8 with a 16,384-token context so
that two lanes fit beside its weights.

| | Dory1.0-4B (single-process arm) | Qwen3.6-35B-A3B FP8 | Qwen3.8-Flash-Next NVFP4 |
| :--- | ---: | ---: | ---: |
| state a position | 56 KiB | 19.5 KiB | 29 KiB |
| tail a recorded position | 172 MiB | 63 MiB | 193 MiB |
| first token, nothing held | 2.83 to 2.99 s | 6.2 to 6.9 s | 7.3 to 8.5 s |
| first token, restarted, default | 2.97 to 3.00 s, state left in the pool | 6.6 s, state left in the pool | 8.5 s, state left in the pool |
| first token, restarted, `always` | 23.9 s: 6,593 of 6,594 positions, 531 MiB | 6.6 to 7.1 s: 6,527 of 6,558 positions, 190 MiB | 15.7 s: 6,527 of 6,558 positions, 379 MiB |
| the weighing's estimate | | fetch 9.6 s, forward 6.2 s | fetch 18.3 s, forward 7.3 s |
| reply after the resume | equal to the in-process turn and to no pool | equal to forwarding the same ids from nothing | equal to forwarding the same ids from nothing and to the in-process turn |

On both Qwen models the restart was also asked turn 3 after two other conversations had taken
both lanes, so the state was written into a lane that had held another conversation: the reply
was the same again.

That run is also where a recording and a resume meet on the link, the two other conversations'
255 MiB still going up while turn 3's state comes down. Beside an upload, a 256 MiB read from
the pool ran at 22.2 MiB/s against 31. Qwen3.6's resume took 9.28 s there (first token
10.2 s) while the writer kept sending, and 6.31 s (7.0 s) once it stood aside (section 6.2),
which is what a resume with the link to itself takes (6.23 s); the recording was done in the
same 18.3 s either way.

The weighing's first estimate reads the link low here: it times the tail's first 1 MiB part
on a connection that has carried only probes, and got 19.9 to 26.5 MiB/s where the fetches
that followed ran at 29 to 30.5. It errs towards forwarding, and a process that has fetched
once uses the fetch's own rate.

Qwen's template merges a prompt's last id (section 6.2): the restarted turn 3 was found
through two spellings, the first turn's state and then the second's. Qwen3.6's reply differs from the no-pool run's, as an in-process continuation's does, because the
conversation's spelling is other ids than the template's; forwarding that spelling from
nothing gives the resumed reply token for token.

A prompt that is exactly a recorded prompt, with nothing after it, is resumed only by an arm
whose point lies before the prompt's last id (Dory's does). An arm whose point is the prompt's
end has no row to read the first token from and forwards the prompt.

On this link the pool is correct and not worth using for these models: fetching a state is
as slow as forwarding it on Qwen3.6 and slower on the other two, and the default leaves it in
the pool at a cost of about a tenth of a second. The arithmetic turns on the link, and the
link is what the access point's 40 MHz channel gives. These prompts break even at about
30 MiB/s for Qwen3.6, 52 MiB/s for Qwen3.8 and 180 MiB/s for Dory, which a wired 2.5 GbE link
passes for the Qwen models and a 10 GbE link for all three several times over.

Memory is the other cost, and Qwen3.8 is where it shows: its weights leave this host about
7.5 GiB. A resume lowered the host's available memory by 1.0 GiB on Qwen3.6 and 1.7 GiB on
Qwen3.8 at its lowest (the fetched state, its copies on the way into the lane, and the lane's
own rows), against 1.4 GiB for forwarding the same prompt on Qwen3.8 with no pool. The first
build took 3.1 GiB on Qwen3.6 and more than the host had left on Qwen3.8, because the engine
released the lane before it wrote the state (section 6.2); a gating test now counts the
sequences an engine opens across a resume.

The same order cost every eviction, pool or no pool, and is fixed in the runtime (section
6.2). Two 19.5k-token conversations taking turns on Qwen3.6's two lanes, which cannot hold
both, with no pool bound:

| Server resident memory, GiB | Old order | New order |
|---|---|---|
| after the first conversation | 38.93 | 38.93 |
| after the second (first eviction) | 41.05 | 38.93 |
| after four more evictions | 41.05 | 38.94 |

Each reply equals its conversation's first in both builds, and the first tokens are level
(45.2 s for the first prompt, then 47.7 to 48.6 s). A gating test counts the sequences alive
at once across evictions. The change is in the path every model's lanes take; what was run
for it is the runtime crate's tests and this Qwen3.6 run, and the cluster's models (base
walk, groups of ranks) wait for the battery at the merge.

**Forks.** One 6.5k-token document and four questions about it, each a conversation of its
own (greedy, 96 tokens). A first process was asked questions 1 and 2: the first is recorded,
and the second finds the document's 101 pages under its own names with no state past them and
leaves one at the fork. A second process, started with `--kv-pool-resume always`, was asked
questions 3 and 4. A third, with no pool, was asked 2, 3 and 4.

| | Dory1.0-4B | Qwen3.6-35B-A3B FP8 | Qwen3.8-Flash-Next NVFP4, drafting |
| :--- | ---: | ---: | ---: |
| the fork | 6,464 of 6,518 | 6,464 of 6,502 | 6,464 of 6,502 |
| the tail left there | 170.6 MiB | 62.8 MiB | 192.9 MiB |
| question 2, first token: leaving the state / no pool | 2.97 / 2.82 s | 6.43 / 6.21 s | 9.25 / 8.48 s |
| questions 3 and 4, first token: resumed at the fork | 29.9, 30.4 s | 10.9, 10.9 s | 26.5, 27.2 s |
| the same, no pool | 2.84, 3.38 s | 6.57, 7.36 s | 7.82, 7.96 s |
| fetched for each | 524 MiB | 189 MiB in 10.6 s | 378 MiB in 24.5 to 25.8 s |
| replies | equal | equal | equal |

Every reply is, token for token, the one the same prompt gets from a process with no pool:
question 2, whose prompt was cut at the fork, and questions 3 and 4, which began there. On the
drafting arm the decode steps are equal in number too (20, 24 and 17 for the three questions
either way), so the point kept at the fork holds the drafter's window as the prompt's end
would. The engine's trace shows the cut and nothing else moved: question 2 forwards 4,096,
2,368 and 38 positions where the run with no pool forwards 4,096 and 2,406, and questions 3
and 4 forward 34 and 39.

A fork is found and left as designed, and on this link it is not worth resuming, as no state
is (above; the link carried 14 to 18 MiB/s from the pool that night). With the default
weighing the second process leaves the fork's state in the pool and forwards: "fetching
187.0 MiB at 20.5 MiB/s would take 9.11 s, forwarding 6400 positions at 1005 a second 6.37 s"
on Qwen3.6, first token 6.7 s. On Dory that run first showed the gap the handed-on rate closes
(section 6.2): a process that only resumes had stamped no rate into its tails, so the next one
fetched 528 MiB in 23 s to save 3.4 s of forwarding. With the rate handed on it leaves the
state (34.8 s to fetch against 2.82 s to forward) and answers in 2.99 s.

What the waypoint costs the prompt that leaves it: the checkpoint itself took 0.00, 0.12 and
0.03 s (Dory, Qwen3.6, Qwen3.8), and the point is read out for the pool on the engine's
thread once the device has reached the fork. First tokens came 0.15 s later on Dory and
0.22 s on Qwen3.6. On Qwen3.8 three runs read 0.8, 1.7 and 5.8 s later (the middle one
against the question before it in the same process, the others against no pool); that host
has 4 to 6 GiB left under its weights and its timings move by seconds between runs with no
pool at all, so the figure is not a clean one. The 193 MiB point is read out through one buffer (it was two
before this run: `Checkpoint::read` now packs its regions in place).

Not measured: the retired shared dense arm (no checkpoint for it on the model host), so the
rows-alone resume at a fork was held by the gating tests only. Its crate and the Qwen crate are
deleted (doc 11 C-del); the releases they served take the base group's store, whose section
name (`base device group of N`) differs from theirs, so a state recorded by those arms misses
once.

---

## 11. Choices, and what is left

The owner's picks of 2026-12-03 (D161: the remote KV pool):

1. Several models are exercised against one pool.
2. The serve path uses the pool both ways: resume and record, and spill.
3. The pool's disk tier is 200 GiB under the pool user's home on the test bed.
4. The RAM tier is built now, 20 GiB on the test bed.
5. The wire stays framed TCP, tuned (several connections for a resume, probes before sends).
6. Durability is acknowledge after the write, sync in the background; `strict` is the switch.
7. Eviction is a global least-recently-used across models, in both tiers.
8. A pool beyond loopback binds its LAN address, proves a shared secret at the hello without
   sending it, and takes a client allow-list.
9. Recording is write-behind, so the request that triggers it never waits on the network.
10. A pool that is away, or a page that is lost, costs the hit and nothing else.
11. `sparkflash serve` takes flags as well as the environment variables.
12. BLAKE3 stays.

Added while building, to be reviewed:

* a resume is weighed against forwarding and skipped when it would be slower
  (`--kv-pool-resume always` opts out);
* a tail is named by the ids before its last, and the host spells a fresh sequence's prompt
  with a stored state's ids (section 6.2). Two states that differ in their last id alone share
  a name; the pool keeps the first and the second costs its own hits;
* a prompt that shares whole pages with a recorded sequence, and no state, leaves one where
  they end, found by probing the prompt's own page names (section 6.2). It is a use of its
  own, `fork`, on by default.

Left:

* state export for the base walk (section 9), then for a group's ranks;
* a fork inside one process: a lane holds its sequence at its prompt's end, so a second prompt
  over the same document is forwarded from the start unless the pool's state at the fork pays
  for the fetch. A waypoint kept on the lane, or copied between lanes, would serve it with no
  network at all;
* a drain at shutdown: a state still on the write queue when the process stops is lost, so a
  conversation's last turn is resumable only once its tail has reached the pool;
* a device-side gather for an arm's rows: today each region of each page is its own copy off
  the device;
* retention (`SEAL`, `PIN`, `keep_until`): nothing protects a recorded conversation from the
  pool's LRU;
* a scrubber: stored pages are verified when read, not in the background;
* the `pool` CLI, several contributors, an RDMA `Get`, as the issue lists them.
