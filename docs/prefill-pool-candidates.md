# Prefill and KV pool candidates (unverified)

Thirteen candidate levers for prompt processing and the KV pool, written down on 2026-12-19 so they are not lost. They came out of one analysis pass over the tree at `levers/echo-cost` (84d2f5b1): ten readers mapped the prefill schedule, the expert, dense and attention kernels, the Engram reads, the exchange, the pool client, the pool daemon, the state tiers and the measurement records; four analysts proposed levers from those maps, each from one angle (linear algebra, monoids and categories, cost algebra, information and systems); one pass merged their proposals.

**Nothing under [Candidates](#candidates) has been reviewed.** The pass was stopped before any candidate was checked against the code. Every premise, file and line reference, exactness class and figure below is the analysts' own. Treat a candidate as a lead to check, not as a record. Before building one: confirm its premises in the code, confirm the measurement it leans on in [next-optimization-levers.md](next-optimization-levers.md) or [performance.md](performance.md), and run the check its exactness class asks for.

Seven more candidates from the same pass (the resume test by the layers' cone, the three forms of a tail where shared documents part, the layer 20 cut on encoder-only chunks, the index scoring split and light per-chunk state for merged expert passes) were checked by hand afterwards; what the check found is under [Checked candidates](#checked-candidates).

## Exactness classes

- **Bit-identical**: every served output bit is the same as today's for every request. The bit record on the registered configurations is the check.
- **Bit-identical to the recording run**: a resume returns what the run that recorded the state would have returned; cold arithmetic is untouched.
- **Text can change, arithmetic the same**: no kernel computes a different value on the same inputs, but a request may take a different path (a different chunk plan or decoder start), and DeepSeek's greedy text depends on both. This needs the owner's ruling and the pool equalities: pool cold equals cold without the pool, and a pool resume equals the lane replay.

## Summary

Ordered by the estimated gain, largest first. "Gain" is the analysts' estimate.

| Id | Candidate | Area | Claimed class | Estimated gain |
|---|---|---|---|---|
| C07 | Pool image in packed form | pool | bit-identical | 2,432 to 890 bytes a position |
| C19 | One chunk plan under load | prefill | text can change for busy prefills | 1.4-2.2 s at a busy 32K (no measurement) |
| C04 | Feed-forward seam gathers codes, not BF16 rows | prefill | bit-identical | -12% wire a rank; floor about 0.11 s at 32K |
| C05 | Attention seam gathers a factored row | prefill | bit-identical | -10% to -17% wire; floor 0.09-0.15 s at 32K |
| C13 | Lane-to-host row moves a range at a time | pool | bit-identical | 1,248 to 48 device copies a pump; time unmeasured |
| C16 | Tail-only import when rows are intact | pool | bit-identical | deep edit at 100K: about 18 s to tens of ms |
| C02 | Second tail and head-input replay | pool | bit-identical to the recording run | about -0.9 s a 32.5K hit when T is even |
| C17 | Weigh a pool resume by its full cost | pool | no arithmetic change | avoids net-loss hits |
| C10 | Drop the zero-remainder multiply in shared-expert down | prefill | bit-identical | about 0.1 s at 32K |
| C14 | Issue Engram reads when the pool answers | prefill | bit-identical | 40-90 ms a prompt |
| C15 | Fetch only pages past what the lane holds | pool | bit-identical with a provenance guard | 0.04-0.1 s a hit |
| C18 | Stream the pool import in slices | pool | bit-identical | estimates only |
| C20 | Daemon get as a view, not a copy | pool | bit-identical | 0.015 s at 32.5K; more for large states |

## Unknowns that would change the order

- No stage split (fetch, cut, scatter, device copy, rerun) is recorded for a DeepSeek pool hit.
- The index scoring share of a long prefill is not measured; the superlinear term is a two-point fit.
- No time to first token is recorded for a prefill that runs beside decoders.
- How often production prompts share a prefix but part before the end (forks, edits) is not recorded.

## Candidates

### C07: Pool image in packed form

Area: pool. Analysts' title: Pool image in canonical coordinates: packed FP4 keys and no structurally-zero store rows (2,432 -> 890 B a position).

**Mechanism.** A stored state row is 2,432 B a position: four stores at 288 B addressed by expanded position, so every other row of the three ratio-2 owners is zeros, and f32 index keys at 512 B a key (crates/sparkflash-forward/src/tp4_forward/lanes.rs:418-451, 1157-1186); the lane's packed key copy is skipped (lanes.rs:386-388). Change the stored layout (not the lane's): (a) keys as packed E2M1 codes + ue8m0 scales, 64 + 4 = 68 B a key, in the fragment order the scorer loads, produced on the device by the verifying pack opt_bulk_fp4_pack with its exactness bit (kernels/opt_mma_sm121.cu:1091-1145); (b) ratio-2 store rows only at multiples of the ratio. A row becomes 890 B a position (stores 3 x 144 + 288 = 720; keys 68 x 2.5 = 170); keys alone give 1,322 B. On import: write the packed keys straight into the lane's packed region and set the index_packed watermark to the imported rows instead of 0 (lanes.rs:2253-2267); regenerate the f32 keys with a small unpack kernel (or, monoid-category analyst's alternative, let the bulk pack copy from the lane's packed region); leave or re-zero the odd store rows. Page bytes stay fixed per section, so a page whose pack reports any inexact block is not recorded (the pool only loses a hit; the monoid-category analyst's 'or fall back to f32' is ruled out by the fixed page size). Bump KV_LAYOUT_VERSION and the shape signature.

**Argument.** Definitions. D: (codes, scale) -> f32 block, D(c, sigma) = dec(c) * 2^sigma; E the pack. E . D = id on codes (opt_mma_sm121.cu:1091-1096), so pi = D . E is an idempotent on f32 key blocks and (D, E) is a section/retraction pair onto im(pi). Claim 1: every key the bulk path stores lies in im(D), because the compressor writes the FP4 round trip (launch_fp4_round_trip, bulk.rs:1115-1124), so D(E(f)) = f: restricted to reachable keys the pair is an adjoint equivalence with identity unit and counit, the 68 B form is an isomorphic coordinate system for the 512 B form, and either side may be the stored one. The proof is the kernel's own certificate: with scale 2^(E-2) every value is a code times the scale, the E2M1 grid being closed under doubling, and frag bit 1 checks it per block; the certificate is a decidable test of membership, so the codec never relies on Claim 1 silently. Claim 2 (zeros): a ratio-2 owner's store is S = iota(S_c), where iota inserts a zero row at every position not a multiple of the ratio (rows are written at (first_row + i) * ratio, compressed_append_sm121.cu:24-28; untouched rows keep zeros, compressed_cache_ref.rs:28-40). Under the split into even and odd positions the region is V (+) 0, projection onto V is injective on reachable states, and restore . compact = id by the append-only invariant. Claim 3 (pack is a homomorphism for concatenation at 8-key boundaries): the fragment address depends only on the absolute key index from a multiple of 8 (bulk.rs:229-242), and a 64-position page holds 32 or 64 keys, both multiples of 8, so pack(page_1 ++ page_2) = pack(page_1) ++ pack(page_2) and pack(prefix) is a prefix of pack(whole). Pages stay independent, positional and prefix-closed; the uid chain keeps its meaning; shipping the pack equals re-packing after import. Byte bound: content = 2.5 entries a token x (288 + 68) = 890 B (crates/sparkflash-kv/src/layout.rs:22-25) against 4 x 288 + (3 x 256 + 512) = 2,432 B exported: a 2.73x quotient with no information lost.

**Exactness.** bit-identical (all four analysts agree). The restored lane bytes equal the exported ones: stores are copied, zeros are structural, and f32 keys satisfy D(E(f)) = f wherever the per-block certificate passes; a lane with a failing block is not recorded. The certificate should compare bit patterns, not values, so the sign of zero is covered. No arithmetic on any serving path changes. The rank digest (batch/keep.rs:303-316) is taken over the compact bytes on every rank, which is as discriminating since lane -> compact is injective on certified pages. Check: export -> import -> export digest equality on every rank, then the parity gate's pool leg.

**Estimated impact.** Bytes (analysts' arithmetic, consistent): 32.5K positions 79.0 -> 28.9 MB of rows (with the 5.4 MB point either way 84.4 -> 34.3 MB, 2.46x); 100K 243 -> 89 MB; 209K 510 -> 187 MB; 1M 2.55 -> 0.93 GB. Time, scaling recorded per-byte rates (no DeepSeek fetch/import split is recorded): at the Qwen4 kvpd rate of about 600 MB/s the 100K fetch goes 0.41 -> 0.15 s and cut + scatter 0.14 -> 0.05 s; per-hit estimates are -0.11 s (monoid-category) to -0.15 s (information-systems) at 32.5K, and -0.35 s to -0.45 s at 100K; conservative: -0.11 s and -0.35 s. That is about a third of the roughly 0.3 s a resume has left once C01 removes the decoder re-run. Rank 0's scatter moves 3x the image on RoCE: 746 -> 283 MB at 100K. The engine-thread stall of every lane during cut + scatter shrinks by the same factor. Save side: a 4 MiB busy pump carries 73 pages instead of 26, so a 100K state records in about 22-23 busy ticks instead of 61. The pool holds 2.73x more positions per GB in both kvpd tiers, which is retention and therefore hit rate; no hit rate is recorded, so no number. The post-import re-pack (1,280 B a position read, 128 MB at 100K) disappears; by record pack traffic does not move TTFT, so nothing is claimed for it.

**Build cost.** Medium to large: stored-layout description in kept_layout, strided export and import of the ratio-2 store rows, an unpack kernel appended at the end of the catalogue (or reuse of the round-trip kernel's decode half), layout version bump, round-trip test and pool leg of the gate. About 1-2 weeks. Existing pool contents become misses once.

**Risks.** A key path that writes f32 keys not in the image of D (the 0xFF escape exists for a reason) turns into unrecorded pages; count them. The fixed page size means the failing-certificate case has to be a refusal, not a variable-size escape. The lane's packed-store layout (the decode scorer's frag order with verify) must be the one imported, or the import must permute. Readers of the f32 keys after import must be fed (unpack launch or packed readers). Odd store rows must be re-zeroed on a reused lane. More pages per busy pump means more per-page collectives per tick unless C13 lands. The whole section moves to the new geometry at once.

**Relation to the records.** This is the storage half of prefill-P9 ('packed keys in the state, layer-pipelined hydration'), listed as proposed and never measured: open, not null. It adds what P9 lacked: the exactness argument and membership certificate, the zero-row quotient (432 of the 1,542 B removed), the proof that pack commutes with paging so the uid chain and partial tails need no redesign, a fixed-page-size escape policy, and a gain argument that rests on bytes through fetch, cut, scatter and device import rather than on pack traffic (recorded null for TTFT). P9's other half (layer-pipelined hydration) is left out on purpose: a lazy limit only pays while forward work remains, and C01 removes that work. The index-pack dedupe that ships off is unrelated (repeated packs inside one prefill).

**Evidence cited.**

- crates/sparkflash-forward/src/tp4_forward/lanes.rs:384-388 (packed keys are a copy; a restored lane packs again) and 418-451 (keys one row per ratio positions, stores one row per position)
- crates/sparkflash-forward/src/tp4_forward/lanes.rs:886-887 (re-read in this fold: a compressed store keeps a row a position, group k's at row k times its ratio; index keys one row a group)
- crates/sparkflash-forward/src/tp4_forward/lanes.rs:1157-1186 (store parts, f32 key bytes index_head_dim*4, packed copy 64 + 4 B a key)
- crates/sparkflash-forward/src/tp4_forward/lanes.rs:2253-2267 (import zeroes index_packed)
- crates/sparkflash-forward/src/tp4_forward/bulk.rs:1115-1124 (keys written by the FP4 round trip), 229-242 and 519-531 (fragment addressing), 735-738 (bulk states' per-owner copies)
- kernels/opt_mma_sm121.cu:1088-1145 (pack is exact: every value is a code times the scale; exact flag; scale 0xFF when not)
- kernels/compressed_append_sm121.cu:24-28 and crates/sparkflash-kernels/src/compressed_cache_ref.rs:28-40 (zero/skip invariant)
- crates/sparkflash-kv/src/layout.rs:22-25 (designed entry 356 B, 890 B a token)
- crates/sparkflash-forward/src/tp4_forward.rs:12404-12405
- crates/sparkflash-forward/src/tp4_forward/batch/keep.rs:186-224 and 737-776 (rank 0 packs every rank's share and scatters)
- docs/next-optimization-levers.md 'Measured: P4 Index Keys' (a lane state store does not carry the pack; 0xFF escape)
- the 2026-12-05 pool measurements: Qwen4 at 40.1K, 2.49 GB state: fetch 3.72 s at about 600 MB/s, import 1.53 s (cut 0.39, scatter about 1.0, device 0.17)
- docs/engine/12-laguna.md L6: 1,486 MiB fetched in 0.91 s

### C19: One chunk plan under load

Area: prefill. Analysts' title: One chunk plan under load: yield to decoders between layers instead of shrinking chunks to 2,048 rows.

**Mechanism.** While anything decodes, a prompt runs one 2,048-row chunk a tick with no merge: pairs() is false when decoding (crates/sparkflash-forward/src/tp4_forward/batch.rs:1899-1906), ways = 1 (batch.rs:2712-2731), the busy chunk is 2,048 rows (batch.rs:139-148; bulk_budget, crates/sparkflash-runtime/src/tick.rs:721-740). So each chunk pays its own routed pass at every layer and decoders stall for a whole chunk. Replace the policy with a resumable walk: keep the idle plan (4,096-row chunks, 3 ways, merged pass, the T - warm split) and return to the scheduler after every g layers of prefill_layers_paired so the tick's decode step runs, then continue the same chunks at the next layer. The walk already loops over layers and re-enters each chunk's lane and seam weights per layer (spec.rs:2143-2214); it needs a start layer, a saved cursor in place of prefill_next, a drain of the chunks' queued reduces at each yield, and the share clock counting layer slices rather than chunks. bulk_budget stops reading `decoding`.

**Argument.** The work is the poset of nodes (chunk c, layer l, half) with edges (c, l) <- (c-1, l) for the attention caches and (c, l) <- (c, l-1); a decode step of another lane is a node incomparable to all of them (different lane memory, exact-step rows state; the bulk states are separate, batch.rs:3219-3222). Values are a function of the plan Pi (the chunk cuts) and are invariant under the choice of linear extension (spec.rs:2073-2078; chunks 'compute what they would one after the other', tick.rs:301-303). Two cost functionals on an extension: total = sum over merged FFN blocks of (alpha + beta rows) plus per-chunk-layer fixed terms, a (+) quantity; and stall = the largest gap between decode nodes, a (max,+) quantity. Today the scheduler lowers stall by refining Pi (2,048-row cuts, antichain width 1), which raises the fixed term: 32K busy = 14 x 21 + 2 x 40 = 374 chunk-layers, each a pass, against 82 passes idle. Claim: the extension 'g layers of the idle tick, then the decode step' has the idle plan's values exactly and stall <= g t_layer, so stall and fixed cost decouple. Proof: it is a linear extension of the same poset with the same Pi, and decode nodes commute with prefill nodes. Corollary: the plan no longer depends on `decoding`, so the token prefix determines the bits more often and the cache key gets closer to the bit class (fewer first-writer-wins mixtures in the pool, more resumes equal to cold).

**Exactness.** text-changing-same-arithmetic. Idle prompts: bit-identical (same plan, same order within the prefill). Prompts that prefill while others decode get the idle plan's bits instead of the 2,048-row plan's, so their text can change (the ledger already records that busy and idle chunking differ). Decoding lanes are unchanged: their rows stay exact-step rows. Check: a new equality test, busy prefill == idle prefill bit for bit on the same prompt, which is stronger than what exists; the existing concurrent byte-identity check for the decoding lanes; the pool leg (resume == lane replay).

**Estimated impact.** Analyst's estimates; no busy-prefill TTFT and no pause measurement exist in the records (ledger section F). Fixed cost per unmerged chunk-layer F = 5 ms (from the measured sweep, 1.6 s over 320 chunk-layers) to 7.5 ms (0.3 s / 40 layers). Busy 32K: 374 x F = 1.9-2.8 s of fixed cost against about 82 x F = 0.4-0.6 s idle, so 1.4-2.2 s less compute; plus the busy plan runs 4,096 decoder rows where idle runs 2,541 (1,555 x 19 = 29.5K row-layers, 4% of 736K, about 0.26 s). Total 1.7-2.5 s of a 6.6 s prefill, and that compute is further stretched by the decoders' share. Decoder stall per pause: about 1 s (code comment) down to 1,782 / 21 = 85 ms at g = 1, or 340 ms at g = 4.

**Build cost.** Medium to large: a resumable walk state (chunks, next layer, Engram read tasks), yield points every rank takes identically, the share clock, the tick trace. The rows states and collective stream already persist between layers.

**Risks.** A drain of queued collectives at each yield loses the overlap of the last reduce (estimated 5-10 ms a yield at line rate; choose g to bound it). Decode steps between layers evict the chunk's working set from the 24 MiB L2 each time. Three full bulk rows states stay bound to one prompt for the whole tick while decoders run, so memory and lane availability under load must be checked. Newly arrived short prompts must still bypass a long tick (PREFILL_BYPASS, tick.rs:49-51). The staircase's and Engram reads' per-chunk state must survive the pause. Text of prompts that prefill under load changes once.

**Relation to the records.** Differs from P10 (decode rows riding a prefill chunk), which would put decode rows through the bulk pass and change their arithmetic class. Differs from the nulls 'shared expert on a side stream' and the Qwen 'prefill on its own thread': those ran kernels concurrently and lost to DRAM and SM contention; this is strict time slicing with nothing concurrent. Consistent with the null 'chunk 2048/1024 lose': it moves load toward more rows per pass.

**Evidence cited.**

- crates/sparkflash-forward/src/tp4_forward/batch.rs:139-148 (busy chunk 2,048: 'stall them about a second at a time'; confirmed by grep in this fold)
- crates/sparkflash-forward/src/tp4_forward/batch.rs:1899-1906 (pairs: no several-chunk ticks while decoding; fn pairs at 1904 confirmed in this fold) and 2712-2731 (ways, split)
- crates/sparkflash-runtime/src/tick.rs:721-740 (tick_rows, bulk_budget), 49-51 (PREFILL_BYPASS), 59 and 559-561 (the hold for decoders above 16,384 rows left)
- crates/sparkflash-forward/src/tp4_forward/spec.rs:2132-2157 (merge needs chunks.len() > 1) and 2143-2227 (layer loop, end barrier; re-read in this fold)
- crates/sparkflash-forward/src/tp4_forward.rs:8277-8287 (sweep: 32K 15.2 s at 2,048 vs 13.6 s at 4,096)
- crates/sparkflash-forward/src/tp4_forward/spec.rs:63-67 (a bulk chunk about 0.3 s almost flat)
- the 2026-11-02 decode floor measurements (2026-11-02): 16K tick 1 = 1,782 ms for three 4,096-row chunks over 21 layers
- docs/next-optimization-levers.md:181-184 (P10 proposal: 1.17 s interleave pause)

### C04: Feed-forward seam gathers codes, not BF16 rows

Area: prefill. Analysts' title: FFN seam: quantise and route on the owner's rows, gather codes + scales + expert ids + weights (5,328 B a row) instead of the bf16 row (10,240 B).

**Mechanism.** On a split chunk each rank writes its own rows' bf16 normed rows, AllGathers 10,240 B a row (rows.rs:4694-4703), and then every rank re-derives FP8 codes for all n rows (sp_derive, rows.rs:4766) and runs the router on all n rows (bulk.rs:1570-1609 reads b.ffn_x). In release arithmetic the only readers of the gathered FFN rows are the derive (-> ffn_codes, read by the shared expert, rows.rs:9311-9320, and by the routed experts) and the router. Make the seam tail emit codes and scales for its own rows (its `codes != nullptr` branch with quant_narrow already computes them from the bf16-rounded value, kernels/opt_rows_sm121.cu:433-447), run bulk_router on the owner's rows (first, count), and gather act codes and scales (5,120 + 160 = 5,280 B) plus router ids and weights (24 + 24 = 48 B) = 5,328 B a row on every layer. The merged-pass share's code, id and weight buffers become the gather targets. The two ReduceScatters stay bf16. sp_collective already takes a byte count; the form is decided by layer, identically on every rank. Split out from the attention-seam half (C05) because the two land and are measured separately and both analysts agree on this half exactly.

**Argument.** Definitions. G = AllGather, a product-of-blocks isomorphism prod_r X^{n_r} -> X^n that does no arithmetic. q: bf16^5120 -> E4M3^5120 x ue8m0^160 is the per-row quantiser; rho is the per-row router (dots against the replicated gate, top-6, weights). Both are row-local maps with rank-independent parameters: f = prod_j f_j. Naturality: G . (f|own_0 + ... + f|own_3) = f . G, i.e. q^n . G = G . prod_r q^{n_r} and likewise for rho. Proof: G only places blocks; q and rho act on one row at a time with no per-rank data (the derive kernel, opt_rows_sm121.cu:1133-1177, is the same function of the bf16 row as the tail's branch at 433-447; router row independence is what the staircase's exactness already relies on). FFN half in release arithmetic: sum_r D_r sigma((G_r (+) U_r) c) and the shared expert read only c = q(x) (rows.rs:9311-9320), and the route is top6(G_router x) with a replicated gate, so the cross-rank message factors through (c, route): every consumer cons that factors through q or rho sees identical inputs, cons . q^n . G = cons . G . prod_r q^{n_r}. The quantiser is idempotent on its image, so codes computed once equal codes re-derived four times. Cost: the gather's payload falls from |X| = 10,240 B to |q(X)| + |rho(X)| = 5,328 B, and q and rho run on n/4 rows a rank instead of n. The split seams already use this square for the norm; it is extended one map further down the consumer chain.

**Exactness.** bit-identical (both analysts agree). Codes, scales, ids and weights are the same per-row functions of the same bf16 rows, computed on a different rank; the gather copies bytes. No quantisation point is added or moved (the codes sent are the codes every rank derives today), so the released rounding boundaries are unchanged and the wire-stays-bf16 concern about wo_a does not arise. ReduceScatters are untouched, so the cross-rank sum order is unchanged. One condition (linear-algebra analyst): a row's position inside a kernel tile may change when a rank runs only its quarter, so the own-row launch must keep each row's tile-relative offset or rely on the per-row independence the staircase already relies on. Check: bit gate on a split chunk plus a per-layer compare of gathered codes/ids against locally derived ones in a debug build.

**Estimated impact.** Wire per rank per row-layer today: 4 collectives x 0.75 x 10,240 = 30,720 B. This half saves 0.75 x (10,240 - 5,328) = 3,684 B on every row-layer (both analysts). For a 32K cold prompt (736,407 row-layers) that is 2.71 GB of the 22.6 GB egress a rank, -12% (this fold's arithmetic from the analysts' per-row figures). At the 25 GB/s line rate that is a floor of about 0.11 s of the 6.60 s TTFT; the real bulk collective rate is unmeasured and part of the wire time hides under other chunks' compute. Compute: three quarters of one derive a layer and of the router dots (linear-algebra analyst: router about 25 ms at 32K; information-systems analyst: about 0.08 s at 32K for both seams' derives, so roughly half of that here). Estimate for this half: 0.15-0.2 s at 32K (2-3%), scaling linearly with prompt length. No measured collective time exists for DeepSeek bulk prefill.

**Build cost.** Medium: tail argument wiring for own-row codes, a router launch on (first, count), a second gather payload shape, the merged-pass share's ids/weights buffers as gather targets. No new kernel. About 3-4 days including a bit-gate run.

**Risks.** A dense-route shared expert reads ffn_x (rows.rs:8866-8868), so the change must be gated to release arithmetic. Any other reader of the bf16 FFN row on non-own rows would see stale data. Gather shapes now differ by seam; every rank must pick the same by layer (a mismatch hangs the communicator, device_reduce.rs:62-65). Byte gathers on a bf16-typed collective need even byte counts or a byte datatype. The staircase offsets (gathered = b.ffn_x - stair*dim*2, rows.rs:4416, 4649) must be mirrored for the code buffers. If collectives are not a material share of TTFT (unmeasured), the gain is the floor only.

**Relation to the records.** Not in the ledger's kept or null lists. It differs from the ruled-out FP8 wo_a activations (D124): no new quantisation is introduced. The NCCL channel/algorithm nulls were on decode's point-to-point path at <= 302 KB and say nothing about bulk payload size. It extends the kept split seams, which stop the naturality square at the norm. The exchange map's wastes 'sp_derive runs four times' and 'router runs four times' are the compute half of this.

**Evidence cited.**

- crates/sparkflash-forward/src/tp4_forward/rows.rs:4483-4495 (split seam writes own rows' bf16 for the gather; f32 readers take the gathered rows)
- crates/sparkflash-forward/src/tp4_forward/rows.rs:4694-4703 (the FFN AllGather of part*dim bf16) and 4766 (sp_derive over all rows on every rank)
- crates/sparkflash-forward/src/tp4_forward/rows.rs:5029-5045 (sp_derive launch: grid (dim/1024, n))
- crates/sparkflash-forward/src/tp4_forward/bulk.rs:1570-1609 (router reads b.ffn_x for all n rows)
- crates/sparkflash-forward/src/tp4_forward/rows.rs:9311-9320 (released shared gate/up reads ffn_codes) and 8866-8868 (a dense-route shared expert reads ffn_x)
- kernels/opt_rows_sm121.cu:433-447 and 1133-1177 (tail's code branch and the derive are the same quantiser)
- crates/sparkflash-forward/src/tp4_forward/spec.rs:2187-2203 (FFN seams, then ffn_rest_inputs, merged pass, combine; re-read in this fold)
- docs/architecture/03-moe.md:119-121
- docs/optimization-strategy.md section 3 'Network' (200 Gb/s line rate)

### C05: Attention seam gathers a factored row

Area: prefill. Analysts' title: Attention seam on non-owner layers: gather a factored image of the row (act codes, or q_lora + kv_latent, or q codes + finished window row) instead of the bf16 row.

**Mechanism.** After the attention seam every rank gathers all n normed rows as bf16 (10,240 B a row, rows.rs:4538-4547) and then every rank runs sp_derive (rows.rs:4581) and the replicated projections wq_a and wkv (rows.rs:6338-6341) on all n rows. On layers where nothing else reads the bf16 row, run that prefix on the rank's own rows before the gather and gather its result. The three analysts stop at three depths, which verification should treat as one lever with a choice: (A, information-systems) gather act codes + scales, 5,280 B a row: derive on own rows only, wq_a/wkv still on all rows; no new kernel. (B, cost-semiring) gather q_lora and kv_latent, 2,560 + 1,024 = 3,584 B a row: derive, wq_a and wkv on own rows; the q norm and quantise stay per rank on all rows. (C, linear-algebra) gather q_codes (1,280 B + 40 B scales) and the finished window row (512 B E4M3 + 16 B scales) = 1,848 B a row: the whole replicated prefix once, with ring rows placed from gathered bytes. Layers that keep the bf16 gather: the KV owners 2, 8, 14, 20, because bulk_compress reads x for all rows (bulk.rs:852-858, 994-1010). Disagreement on the rest: the linear-algebra and information-systems analysts also exclude the index layers 24, 28, 32, 36 (index head weights read the bf16 row, bulk.rs:1192-1193), leaving 32 eligible layers; the cost-semiring analyst excludes the owners and the Engram layers instead and cites the index query as reading q_normed (bulk.rs:1217-1253).

**Argument.** Definitions. Split seams partition a chunk's rows X = disjoint union of X_r; G = AllGather is the copy that makes X present on every rank. A map g is row-local and rank-invariant if g = prod_rows g_row with replicated parameters. Naturality: G . (g|X_r)_r = g . G, bit for bit, because G performs no arithmetic and g's value at a row does not depend on which rank evaluates it or which other rows share its launch (the recorded basis of the staircase). On a non-owner layer rank r's attention work is psi_r . phi with phi(x) = (Q(N(W_qa c)), R(N(W_kv c))), c = Q_in(x), and W_qa, W_kv replicated on every rank. The linear part of phi has rank <= 1,280 + 512 = 1,792 < 5,120, so the cross-rank message factors through a smaller space: x -> c (depth A, 5,280 B) -> (W_qa c, W_kv c) (depth B, 3,584 B) -> phi(x) (depth C, 1,848 B) is a chain of row-local rank-invariant maps, and by naturality the gather may be moved past any prefix of the chain with the same operands arriving on every rank. The quantiser is idempotent on its image, so codes computed once equal codes re-derived four times. Cost: compute for the moved prefix falls from n to n/4 rows a rank; wire changes from (3/4) n |x| to (3/4) n |g(x)|, saving 0.75 x 4,960 = 3,720 B (A), 0.75 x 6,656 = 4,992 B (B) or 0.75 x 8,392 = 6,294 B (C) per eligible row-layer.

**Exactness.** bit-identical (all three analysts agree). Each transported value is computed by the same kernel on the same row from the same operands; only the evaluating rank changes, and bytes travel verbatim through a gather. No quantiser is added or moved in the dataflow, so the released rounding boundaries are unchanged; collectives stay identical in count and order on every rank (decided from n and layer). One condition: when a rank runs only its quarter, a row's position inside a kernel tile may change, so the own-row launch must keep each row's tile-relative offset or rely on per-row independence. Check: bit gate plus a direct comparison of the gathered buffers (codes, or q_lora/kv_latent, or q codes and ring rows) against locally computed ones on one chunk.

**Estimated impact.** Eligible row-layers at 32K, by the 32-layer count: 17 x 32,768 + 15 x 2,541 = 595,171 (the cost-semiring analyst counts 598K with a different exclusion). Wire saved a rank each way (this fold's arithmetic from the analysts' per-row figures): depth A 2.2 GB, depth B 3.0 GB, depth C 3.7 GB of 22.6 GB, i.e. -10% to -17%; at the 25 GB/s line rate a floor of 0.09-0.15 s. Compute: derive, three quarters of one a layer (depth A, B, C); wq_a + wkv on non-own rows (depth B, C): the cost-semiring analyst prices them at 9.17M of 36.1M multiply-adds of the 621 ms kernel, three quarters of 90% of 158 ms = 107 ms per 6.3 s (1.7%); the linear-algebra analyst cites the dense map's 118 ms. Estimates for this half at 32K: about 0.13 s (A), about 0.25 s (B, cost-semiring analyst's own total, 3.8%), about 0.3 s (C). Bulk collective time is unmeasured, so the wire part is a floor and the compute part an estimate.

**Build cost.** Depth A: small to medium (own-row derive wiring, one new gather size). Depth B: medium (reorder the attention seam around the gather, a new gathered buffer on eligible layers). Depth C: medium to large (own-row variants of derive and query/KV, ring-row placement from gathered bytes, two payloads), about one week with a state-digest and bit-gate run.

**Risks.** Any reader of the bf16 row on non-own rows that was missed sees stale data: the eligible-layer set is disputed between the analysts (index layers and Engram layers), so the readers of b.ffn_x after the attention gather must be enumerated per layer before building. KV-owner layers must stay on the x gather. Three gather shapes on one communicator; every rank must choose the same. Byte gathers on a bf16-typed collective need even byte counts. The staircase's offset gathers (stair_room) must be carried through the new buffers. Depth C moves the window-ring write from a local kernel to placement of gathered bytes, which touches lane state directly.

**Relation to the records.** Not in the ledger. It differs from the ruled-out FP8 wo_a activations (D124): the codes sent are the codes each rank derives today. The kept split seams apply this naturality square only to the norm; this extends it. The side-stream null concerned concurrent kernels, not fewer rows per rank.

**Evidence cited.**

- crates/sparkflash-forward/src/tp4_forward/rows.rs:4538-4547 (attention AllGather of part*dim bf16) and 4564-4591 (after the gather: sp_derive, rows_query_kv, bulk_seam_select over all rows)
- crates/sparkflash-forward/src/tp4_forward/rows.rs:6292-6296, 6338-6366, 6419 (bulk wq_a and wkv as launches over all rows; query norm/quantise; ring append)
- crates/sparkflash-forward/src/tp4_forward/rows.rs:1823-1831 (act_codes, q_lora, q_normed, q_codes, kv_latent buffers; re-read in this fold)
- crates/sparkflash-forward/src/tp4_forward/bulk.rs:852-858, 994-1010 (compressor reads the gathered bf16 rows) and 1192-1193, 1217-1253 (index head weights / index query inputs: the two analysts' cites disagree on which buffer the index layers read)
- crates/sparkflash-forward/src/tp4_forward/lanes.rs:244-251 (replicated: every rank holds the same bytes)
- docs/next-optimization-levers.md, 'Prefill Levers Checked Against Records' (opt_mma_fp8_bf16o 621 ms of 6.3 s)
- docs/optimization-strategy.md section 3 'Network' (200 Gb/s)

### C13: Lane-to-host row moves a range at a time

Area: pool. Analysts' title: Move rows between lane and host a range at a time: one collective triple, one synchronize and 12 device copies per pump (and per import) instead of per page.

**Mechanism.** Save: Keep::advance calls source.export_rows once per 64-position page (crates/sparkflash-runtime/src/keep.rs:433-444). On a group each call is GroupSource::copy: a headers all-gather, the export with a digest all-gather, and a status all-gather (batch/keep.rs:360-390, 256-321), and on every rank a cuda.synchronize plus one copy_dtoh per layout part (lanes.rs:2102-2127, 938-959; 12 parts). The header already carries (first, count) and export_lane_rows accepts any aligned count; every part is contiguous in position (offset + first/per*row), so a run of k pages is 12 contiguous device spans. Export the pump's whole budgeted range in one group operation into a part-major buffer and transpose to page-major pages on rank 0's host (a memcpy) for the per-page uids; the spill at placement (keep.rs:360-394, which drains the job with advance(usize::MAX)) uses the same ranged call. Rank check: either a vector of per-page digests in the one gather (monoid-category), or one digest over the range per rank (cost-semiring, information-systems). Restore (information-systems only): import_lane loops pages and does 12 copy_htod each (lanes.rs:2216-2218, 964-986); transpose the fetched pages to 12 part-major runs and issue 12 copies. Second step (monoid-category only): hash on the device so the three non-storing ranks send digests without copying bytes to the host.

**Argument.** Below the rewind point rows are immutable and positional (keep.rs:51-53), so page exports E_i are pure reads: they commute, are idempotent, and the monoid they generate acts trivially on lane state. Export is a monoid homomorphism from position intervals under concatenation to byte strings under page-wise concatenation, E([a, b)) = E([a, m)) . E([m, b)). So any word E_a E_{a+1} ... E_{b-1} has the normal form E_[a,b), a single read of a contiguous range per layout part. A lane's positional state over [a, c) is an element of prod_{j=1..12} A_j^{[a,c)}; the image stores it page-major, (prod_j A_j^64)^k; the transpose theta: prod_j A_j^{64k} -> (prod_j A_j^64)^k is a canonical isomorphism (a permutation of bytes, a host memcpy). Claim: per-page export equals theta applied to one ranged part-major export, and the device/collective cost is a function of the number of calls and contiguous spans, not of bytes: a call has fixed cost f (three rounds, one synchronize) and byte cost c, so k calls over B bytes cost k f + c B; page-major costs 12k spans and 3k collectives, part-major 12 spans and 3 collectives, for the same bytes. Proof: the homomorphism gives equality of bytes for any partition of the interval; contiguity of each A_j in position gives one span per part per interval. The group protocol is a map from export words to collective sequences; since the result of a word is determined by the range alone it may be evaluated on the normal form. The replication check is an equaliser: the state is the diagonal S -> S^4 and the check asks that the four projections agree; agreement on the range implies agreement on every page, so the predicate is the same whether digests travel one page or 26 pages a gather, and it needs no bytes from the three ranks whose copy is dropped (batch/keep.rs:651).

**Exactness.** bit-identical (all three analysts agree). The exported and imported bytes are the same bytes at the same positions; only the number of device copies, synchronizes and collectives changes. Page uids and page digests stay per page, computed on rank 0 after the transpose, so the pool's contents and names are byte-for-byte what they are today. The rank-digest check still fails the copy on any mismatch (with a per-page digest vector it still names the page; with one range digest a mismatch discards the range). Check: export of a range equals the concatenation of today's page exports (unit test); page digests at the pool (BLAKE3 by uid) unchanged for a recorded prompt between arms; the parity gate's pool leg.

**Estimated impact.** Counts are exact from the code; times are estimates, none measured. Busy pump: 4 MiB / 155,648 B = 26 pages, so 78 gathers, 104 synchronizes and 1,248 copy_dtoh group-wide become 3, 4 and 48. A 32.5K state is 507-508 pages: about 1,521 gathers become about 60 over 20 busy pumps or 6 on idle ones. A 100K spill at placement is 1,562 pages, 4,686 gathers on the engine thread, becoming 3 (unbounded range) to about 12 (64 MiB steps). A 32.5K import is 508 x 12 = 6,096 copy_htod a rank, becoming 12 (+80 for the window rows either way). Time floor (cost-semiring, at the 43 us small-round figure): at least 3.4 ms a busy tick and at least 0.2 s of spill stall at 100K. Estimates with host copies and synchronizes: 10-28 ms a busy tick today (0.4-1 ms a page) falling to 1-2 ms, against a 35 ms single-stream decode step, for about 20 ticks after every 32K prompt parks; 100K spill stall 0.8-1.2 s falling to tens of ms to 0.1 s; import -0.05 s on a 32.5K pool hit and -0.15 s at 100K. With the per-page term gone the busy budget can rise, so a state becomes resumable sooner (100K takes about 61 busy ticks today). Device hashing would further cut host copies from 4x to 1x the kept bytes.

**Build cost.** Small to medium: the loop in Keep::advance, a ranged form of KeptSource::export_rows / OP_ROWS with a part-major buffer, a host transpose both ways, the digest per range or per-page vector. No kernel, wire or pool format change. Device hashing is a separate kernel and can wait.

**Risks.** A larger range holds the engine thread for one longer copy instead of many short ones (the 64 MiB idle budget is about 0.3 s of dtoh at worst); keep the byte budget as the bound and cap the range. A range must end on a multiple of every part's `per`. With one range digest a mismatch discards a range rather than a page; the gather payload grows with a digest vector. The per-call cost estimates are the analysts' own: if device copies are already cheap the gain is the collectives only; time the pump per tick before and after.

**Relation to the records.** The ledger's pool import fix replaced about 3,000 full-mesh rounds with a 2 MiB scatter (5.6 -> 1.53 s); the export side still has the per-page shape and no measurement. docs/architecture/09-kv-pool.md section 11 lists 'a device-side gather for an arm's rows' as left and unbuilt; this reaches the same call count without a new kernel by transposing on the host, and adds the save-path and spill counts no record quantifies. It is not the replaced full-mesh import (that was the read side's network shape).

**Evidence cited.**

- crates/sparkflash-runtime/src/keep.rs:420-448 (advance: count pages from the budget, then one export_rows per page; re-read in this fold), 44-54 (4 MiB busy, 64 MiB idle; rows below the point stay as they are), 360-394 (spill drains the whole job synchronously at placement)
- crates/sparkflash-forward/src/tp4_forward/batch/keep.rs:360-390 (GroupSource::copy: headers, export, statuses per call), 256-321 (export: every rank copies and digests), 115-125 (digest), 651
- crates/sparkflash-forward/src/tp4_forward/lanes.rs:2102-2127 and 938-959 (synchronize, then one copy_dtoh per part at offset + first/per*row), 2216-2218 and 964-986 (import: per page, one copy_htod per part)
- crates/sparkflash-forward/src/tp4_forward/batch.rs:1465-1478 (the pump runs before the tick returns its emissions; BUSY_BUDGET at 1469 confirmed by grep in this fold)
- docs/architecture/09-kv-pool.md section 11 (a device-side gather of rows is listed as left)
- docs/vendor-survey-spark-ds41f.md section 6.0.3: NCCL p50 43.2 us at 10,240 B (used as a floor for one small round)
- the 2026-12-05 pool measurements: Qwen4 device import 0.17 s at 40.1K; the 2026-11-02 decode floor measurements: 35 ms single-stream decode step
- ledger section F: record and spill cost on a serving group is unmeasured

### C16: Tail-only import when rows are intact

Area: pool. Analysts' title: Point-only import when a lane's rows are intact but its window rings have slid: fetch the tail alone (about 6 MiB) instead of prefilling from 0.

**Mechanism.** When a lane's window rings have slid past the resume point the lane is forgotten and the prompt starts at 0 (crates/sparkflash-forward/src/tp4_forward/batch.rs:2020-2033). Because lanes_hold reports the raw common prefix of any lane (crates/sparkflash-forward/src/device_link.rs:271-285), `resume` sees limit < above + 256 and asks the pool for nothing (crates/sparkflash-kv/src/pool/state.rs:1105-1113): a 100K conversation regenerated or edited more than 16,384 rows back (lanes.rs:51) runs fully cold even though the lane still holds every store row and the pool holds a tail there. Change: give `resume` the scheduler's reachable start as well as the held rows; when the pool has a tail at a position whose rows the lane holds, fetch the tail only (point + partial rows, about 6 MiB) and import it over the lane's rows without the forget. Split from C15 because the mechanism (point factor alone, no pages) and the size of the per-event gain differ.

**Argument.** A state at position p is a product S_p = R_[0,a) x R_[a,p) x P_p: rows below a, rows from a to p, and the point (window slice and lane word). The factors are independent: rows are positional and immutable below the rewind point, and P_p is a function of positions [p-256, p) only. Claim: if the lane holds R_[0,p) for the same token prefix but not P_p, importing P_p alone yields the same lane bytes as importing all three factors; the projection onto the missing factor is a section of the full import. The proviso is byte equality of the lane's rows with the pool's pages below p, which holds when this lane's own pages for that prefix are the ones in the pool (first writer wins; Keep's kept.sent / kept.whole record exactly this, keep.rs:268-283), and the tail's word must agree with the lane's skip_end or the import must adopt the word as it does today. Cost: bytes moved fall from p r + |P| to |P|, r = 2,432 B a position.

**Exactness.** bit-identical to a full import under the ownership proviso (the lane's Keep record says its own pages for that prefix are the pool's); otherwise fall back to the full import, which is today's behaviour for a hit, or to cold. Relative to today's behaviour for this case (cold from 0) the text can differ in the way every prefix reuse differs from cold. Check: full import versus point-only import compared on exported lane bytes on every rank, plus the pool leg.

**Estimated impact.** Per event: a regenerate or edit more than 16,384 rows back in a 100K conversation today prefills from 0, roughly 18 s by the about 5.5k tok/s long-prompt rate (analyst's arithmetic on the December 64K/128K rows); with a tail-only fetch it is about 6 MiB over the link plus one point import, tens of milliseconds, then the suffix. Frequency is unknown (deep edits and agent rewinds); the analyst calls it a correctness-of-reuse hole more than a steady gain and ranks it below levers that apply to every hit. Fold note: it only fires when a tail exists at a position at or below the fork, which today is one position per parked lane, so its reach grows with C11 or C12.

**Build cost.** Medium: a second argument to `resume`, a tail-only fetch path, an import that skips `forget` and writes the point only, the ownership test against Keep's record.

**Risks.** The ownership proviso is essential; without it the lane mixes a point from one chunking with rows from another. The lane's skip_end must agree with the tail's word. With a single recorded tail per state the useful cases are narrow (the tail must sit at or below the fork and satisfy the decoder_resume rule for the new target).

**Relation to the records.** Not in the ledger. The pool-client map lists the forget-then-restart on slid rings and the raw lanes_hold as wastes. The second is fixed since (2026-12-23): `lanes_hold` answers by the scheduler's own resume rule, so such a prompt asks the pool and takes the full import; what this candidate would still save is the rows' share of it. The first has not been built or measured. The weighing of a resume on the base path (listed open, see C17) is adjacent. C09 serves the same case by replaying the cone with no stored tail.

**Evidence cited.**

- crates/sparkflash-forward/src/tp4_forward/batch.rs:2020-2033 (slid rings: forget, start = 0)
- crates/sparkflash-forward/src/device_link.rs:271-285 (lanes_hold: raw prefix over every lane)
- crates/sparkflash-kv/src/pool/state.rs:1105-1113 (limit < above + min_gain returns nothing; DEFAULT_MIN_GAIN = 256 at state.rs:83 confirmed in this fold)
- crates/sparkflash-cli/src/serve/device.rs:558-562 (resume called with lanes_hold)
- crates/sparkflash-runtime/src/keep.rs:268-283 (sent / whole: which of this lane's pages the store holds)
- crates/sparkflash-forward/src/tp4_forward/lanes.rs:51 (rings keep 16,384 rows; confirmed in this fold) and 772-783 (window_need, window_slack; re-read in this fold)
- crates/sparkflash-forward/src/tp4_forward/batch.rs:641-665 (kept_point: once the rings slid past the point the kept point is the last resume boundary; re-read in this fold)
- docs/next-optimization-levers.md P5 table: 128K cold 23.2 s

### C02: Second tail and head-input replay

Area: pool. Analysts' title: Tails that need no predicate change: a second tail at the first resume boundary at or after T, and head-input replay so an exact repeat runs zero rows.

**Mechanism.** Split out of three analysts' optional variants of C01 because the change and its exactness class differ. (a) q-tail (information-systems): besides today's one point per park (crates/sparkflash-runtime/src/keep.rs:240-298), record a second tail at q = the first resume boundary >= T. It passes today's wholeness test unchanged, since q >= T = skip_end + warm, so no rule changes; it serves continuations (prompts that extend past q), not exact repeats, because a repeat's lane start is resume_boundary(min(shared, target - 1)) <= T - 1 (batch.rs:2000-2013). Needs a second job in Keep and a second tail put. (b) head-input replay (monoid-category and cost-semiring): also store the last prompt row's head input, stream + pre_mix = 81,936 B, the bytes bulk_first copies (batch.rs:3208-3249), together with the state at T; an identical prompt imports the state, replays the head over the stored input and runs no row at all. Needs 82 KB more in the tail and one placement path for a prompt with nothing left to run.

**Argument.** Definitions as in C01: s = skip_end = T - warm for the split plan, S(p) = lane state at position p, and the first token is tok = h(x_L(T-1)), a function of the last prompt row's head input only (batch.rs:3208-3249). (a) The legality predicate today is P(a) = [s == 0 or a >= s + warm or T' - a >= warm]. For q >= T, q >= s + warm, so P(q) holds for every target T' > q: the tail at q lies in the already-legal part of the poset of prefixes and the lookup functor (longest recorded prefix below the prompt, the left Kan extension of the memo table along the inclusion of recorded prefixes) simply gains one more object. Residual cost for a continuation is prefill(T' - q) with no row below q re-run. For T' = T no legal start >= T exists (a resume must leave the last row to run), which is why (a) cannot serve a repeat. (b) Cold computes the pair (S(T), tok) = (pi_state, h . pi_head)(prefill(t)). Both components are values, not processes: storing (S(T), x_L(T-1)) and evaluating h on the stored bytes is the same composite with the middle value memoised, so for an identical token string the replayed (state, first token) equals the recording run's bit for bit. If the recording run was cold, replay == cold. No wholeness condition is involved, because no row reads a window.

**Exactness.** (b) bit-identical to the recording run for an identical prompt, hence to cold when the recorder ran cold; the cost-semiring analyst restricts this to step-aligned lengths, since a state is taken only at a resume boundary (save_point's step, tick.rs:620-627). (a) text-changing-same-arithmetic only in the sense every prefix reuse already is: a continuation's rows [q, T') are chunked from q instead of from 0; nothing about cold or about existing hits changes and no rule is restated. Checks: the parity gate's pool leg for both; for (b) a direct equality test, cold first token and state digest == replayed, on the official checkpoint.

**Estimated impact.** (a): the information-systems analyst states it gives C01's gain for continuations when T is even (half of prompts), about -0.9 s per pool hit at 32.5K by the measured 1.22 s against 0.33 s pair, at the cost of one more tail (6 MiB padded) per state; when T is odd q = T + 1 includes a generated id, so only continuations that carry that id benefit (this fold's reading of the tail uid rule). (b): an exact repeat costs fetch + import + one head evaluation: about 0.096 s + 9.5 us x 32.5K = 0.40 s by the cost-semiring analyst's fit, against 1.22 s measured today, and keeps the 'resume == cold' property that C01 gives up. How often prompts repeat exactly is not recorded.

**Build cost.** Medium: a second job and tail put in Keep for (a); for (b) 82 KB in the tail format (tail format version bump) and a placement path for a prompt with nothing left to run, plus the equality test.

**Risks.** (a) serves no exact repeat and, for odd T, only continuations that include the first generated id. (b) with no row run the drafter is not seeded at all after the import (take_state calls draft_forget, batch.rs:1741), so acceptance over the first tokens must be measured or the drafter rows carried as in C01 form (ii). Both add tails and therefore pool bytes and tail probes. Neither helps a lane regenerate unless the lane keeps the same head input.

**Relation to the records.** Not in the ledger. These are the rule-preserving alternatives to C01: they keep the recorded equality 'pool resume == cold when the decoder start is even' ((b) strengthens it to all step-aligned repeats) and do not touch the reverted prompt_warm path.

**Evidence cited.**

- crates/sparkflash-runtime/src/keep.rs:240-298 (one state point per parked lane)
- crates/sparkflash-forward/src/tp4_forward/batch.rs:3208-3249 (bulk_first: the first token needs only the last row's stream and pre_mix)
- crates/sparkflash-forward/src/tp4_forward/batch.rs:2000-2013 (lane start = resume_boundary(min(shared, target-1)))
- crates/sparkflash-runtime/src/tick.rs:592-598 (decoder_resume: start >= skip_end + warm is accepted today; re-read in this fold) and 620-627 (save_point granularity)
- crates/sparkflash-kv/src/pool/state.rs:376-396 (tail uid names ids[..p-1] and p)
- the 2026-12-05 pool measurements (2026-12-05): 32.5K pool 1.22 s; build with a whole point 0.33 s

### C17: Weigh a pool resume by its full cost

Area: pool. Analysts' title: Weigh a pool resume with the full cost expression instead of a fixed 256-row minimum gain.

**Mechanism.** The base path never declines a resume except by DEFAULT_MIN_GAIN = 256 (crates/sparkflash-kv/src/pool/state.rs:83; resume floor = above + gain, state.rs:1105-1116), although a hit today fetches and imports [0, at) whatever the lane holds (state.rs:857-862; take_state forgets the lane and imports from 0, batch.rs:1697-1705). Replace the constant with the break-even inequality below, fed by a forward-rate report on the base path and the measured per-byte stage rates (the import already prints cut, handed and taken times, batch/keep.rs:812-822). `above` must be the scheduler's own start for the chosen lane, not lanes_hold's raw prefix (device_link.rs:271-283). Split from the rest of the cost-semiring pool proposal because it is a decision rule, not a byte or copy change, and it is small.

**Argument.** Cost of a hit in the (min,+) semiring: T_hit(a, at) = c_fix + mu_h (at - a') + T_run(n - at), with mu_h = r * sum over stages s of 1/B_s (fetch, cut, scatter x3, device copy, re-pack), r = 2,432 B a position, a = positions the lane already holds, a' = 0 today (the whole image is fetched and imported) and a' = a with gluing (C15). Cost of not taking it: T_run(n - a) = T_run(n - at) + (at - a) mu_c. Claim (break-even): a hit beats running the rows iff (at - a) mu_c > c_fix + mu_h (at - a'). Proof: subtract T_run(n - at) from both sides; rows are prefix-closed, so the lane's [0, a) is already a section of the same presheaf. Today (a' = 0): at - a > (c_fix + mu_h at) / mu_c, a threshold that grows with the state's size; with gluing: at - a > c_fix / (mu_c - mu_h), independent of at. With the fitted values (c_fix 0.096 s, mu_h 9.5 us and mu_c 131.9 us a token) the thresholds are 728 + 0.072 at tokens today (7,900 tokens at at = 100K) and 784 tokens with gluing; the shipped threshold is 256.

**Exactness.** bit-identical in arithmetic: no kernel, layout or imported byte changes. It changes which admitted hits are taken, so a prompt that would have resumed from the pool may instead continue from its lane (or the reverse), which can change that prompt's text in the way pool resume and lane continuation already may differ; pool resume == lane replay is recorded as holding, so the observable is timing. Check: the gate's pool leg, and a unit test of the threshold against the formula.

**Estimated impact.** The fit is two points from one day (the analyst's arithmetic): c_fix 0.096 s, mu_h 9.5 us a token, of which the fetch at Qwen4's measured 600 MB/s is 2,432 B / 600 MB/s = 4.05 us. Under it, every hit whose gain over the lane lies between 256 and 728 + 0.072 at tokens is a net loss today: at at = 100K a hit with a 1K-token gain moves 243 MB (about 1.05 s) to save 0.13 s, a loss of about 0.9 s that the weigh would decline. Before C01 the break-even prefix for any pool hit is n > about 3,350 tokens (same analyst), which matches the measured 0.23 s gain at 5.2K. How often such marginal hits occur is not recorded. The lever prevents losses rather than adding speed, and its value shrinks once C15 makes hits cost only their missing interval.

**Build cost.** Small: a forward-rate report on the base path and the formula in the resume floor; logging of DeepSeek's own fetch, scatter and import split first (unmeasured, ledger section F).

**Risks.** c_fix and mu_h come from a two-point fit on one day; a wrong fit declines hits that would have paid. The rates differ by release (Qwen4's state is 30x larger per token), so the constants must be per shape or measured online. Interacts with C01 (which removes T_cold(2,541) from every hit) and C07 (which scales mu_h), so the formula must be re-fitted after either lands.

**Relation to the records.** The ledger lists the weigh as missing on the base path ('the base never declines a resume'). This supplies the closed form and the corrected threshold. It does not repeat the replaced full-mesh import or the 1 GbE arms.

**Evidence cited.**

- crates/sparkflash-kv/src/pool/state.rs:80-86 (8 connections, min gain 256, 4 tries; line 83 confirmed in this fold), 793-868 (fetch_weighed), 1105-1116 (resume floor = above + gain)
- crates/sparkflash-forward/src/tp4_forward/batch.rs:1688-1745 (take_state: forget, then import the whole image)
- crates/sparkflash-forward/src/tp4_forward/batch/keep.rs:733-800 (cut every share, scatter, then import, timed serially) and 812-822 (prints cut, handed, taken times)
- crates/sparkflash-forward/src/device_link.rs:271-283 (lanes_hold)
- the 2026-12-05 pool measurements: DeepSeek 32.5K 4.79 -> 1.22 s, 5.2K 1.19 -> 0.96 s; Qwen4 40.1K fetch 3.72 s at about 600 MB/s, import 1.53 s
- ledger section D: the base never declines a resume

### C10: Drop the zero-remainder multiply in shared-expert down

Area: prefill. Analysts' title: Shared-expert down in bulk: drop the multiply by a zero remainder (bf16 operand, f32 output).

**Mechanism.** In bulk the released shared expert writes e4m3_decode(code) * scale as f32 (kernels/opt_rows_sm121.cu:4251) and the down projection runs OptKind::F32aF32o (crates/sparkflash-forward/src/tp4_forward/rows.rs:9332). That kernel splits each f32 into a bf16 head and bf16(v - head) and runs a second tensor-core multiply on the remainder (kernels/opt_mma_bf16_sm121.cuh:165-177, 256-260). Have the SwiGLU kernel write bf16 and run the existing bf16-operand, f32-output form (bf16a_f32o, already used at rows.rs:9246), which performs the head multiply alone with the same weight operand and tile order.

**Argument.** Definitions. v = dec(c) * 2^sigma with c an E4M3 code (4 significant bits) and 2^sigma a ue8m0 scale; h = bf16(v), l = bf16(v - h). The kernel computes W v as W h + W l by distributivity. Claim: h = v and l = 0 for every operand, so W v = W h and the second product is the zero map. Proof: bf16 has an 8-bit significand and the f32 exponent range, so any E4M3 value times a power of two is representable; then v - h = 0 exactly. The f32 -> (head, remainder) split is a section followed by a retraction whose complementary component vanishes on the image of the E4M3 decoder.

**Exactness.** bit-identical. The head multiply keeps its accumulation order; the removed multiply adds products of exact zeros, which leaves a nonzero accumulator unchanged. The one case to pin is the sign of an exactly zero accumulator (a sum of signed zeros can turn -0 into +0), so the kernel test must compare output bit patterns on real activations and, if any differ, add the same canonicalising +0.0f. Subnormal scales would break representability; assert l == 0 in a debug build. If the bf16-operand kernel tiles the weight operand differently from the split kernel's head pass, sums reorder and the change becomes arithmetic-changing.

**Estimated impact.** opt_mma_f32a_f32o is 186 ms of 6.3 s (3%) in the 2026-11-10 stage ledger (docs/next-optimization-levers.md). Half its multiplies take an all-zero operand, and the input shrinks from 2,304 to 1,152 B a row. Analyst's estimate: about half of the 186 ms goes, roughly 90 ms, 1.5% of prefill kernels, about 0.1 s at 32K. Small but nearly free.

**Build cost.** Small: a bf16 output switch on the released SwiGLU, a kernel selection change, a bit-pattern test. About 1-2 days.

**Risks.** The bf16-operand kernel must tile the weight operand exactly as the split kernel's head pass does. The decode path's FP8 form is separate and untouched. The signed-zero case needs the bit-pattern test, not a value compare.

**Relation to the records.** Prefill-P4's remainder proposed FP8 codes for bulk shared_down, which changes the tensor-core form and owes a drift check. This keeps the f32-output head multiply and removes only the zero half, so no drift check is owed if the bit test passes.

**Evidence cited.**

- kernels/opt_rows_sm121.cu:4200-4253
- kernels/opt_mma_bf16_sm121.cuh:161-177 and 250-260
- crates/sparkflash-forward/src/tp4_forward/rows.rs:9311-9333 (F32aF32o down at line 9332; confirmed by grep in this fold)
- crates/sparkflash-forward/src/tp4_forward/rows.rs:9235-9246 (bf16a_f32o use at line 9246; confirmed by grep in this fold)
- docs/next-optimization-levers.md 'Prefill Levers Checked Against Records' (opt_mma_f32a_f32o 186 ms, 3%)

### C14: Issue Engram reads when the pool answers

Area: prefill. Analysts' title: Issue Engram reads when the pool answers, not when the tick starts.

**Mechanism.** Engram reads for a prompt's first chunk are submitted at tick start (crates/sparkflash-forward/src/tp4_forward/batch.rs:2747, 3125) and the launch thread then waits for slot 0 before layer 1 (reads.wait in the layer walk, spec.rs:2169-2174); short suffixes read synchronously inside the exact step (spec.rs:63-67, engram_set_rows at spec.rs:1689). Both waits are exposed. The read set needs only tokens and the start row. Change: on the request thread, right after store.resume returns (crates/sparkflash-cli/src/serve/device.rs:555-571, where state_at and the lane prefix are known), compute the provisional start and submit the first chunk's (or the exact steps') reads into a per-sequence pinned staging buffer; submit_chunk_reads adopts that task when the tick reaches the same (p, n) and falls back to today's path when placement chose another start. The reads then run under the queue wait, the group import and the previous tick.

**Argument.** Engram bucket ids are a sliding-window map: e(t)_p = h(t[p-3..p]) (ngram hashes over history[..p0+n] from p0, spec.rs:1246-1256). So for prompts a ++ b the ids on b depend on a only through its last three tokens: the read set R(t, [p0, p0+n)) is a function of the token string alone and is independent of every cache state. Lane placement and pool import act on state and never on tokens. Hence the square commutes: (place, then plan and read) = (plan and read, then place) whenever the chunk (p0, n) is the same, and reads are idempotent and commute with each other (the settle step is idempotent and only slot order matters). A commuting square is a scheduling freedom: the read may be moved before the place with the same bytes landing in the arena.

**Exactness.** bit-identical. The same table bytes are read for the same rows and uploaded by the same launches; only the submit time moves. A mis-predicted start discards the task and reads again, as today. Check: the bit gate.

**Estimated impact.** The measured exposed wait is 39-60 ms at 8K, 60-87 ms at 16K and 63-82 ms at 32K (docs/optimization-strategy.md, 'Measured and not kept'). Hiding it saves at most that per prompt: about 4-9% of the 0.950 s 2.6K TTFT, 2-3% at 8K, about 1% at 32K (analyst's arithmetic against the P1 table). For a resumed prompt with a short new suffix the synchronous read is most of the 3.6 ms a row; a 64-row suffix is up to 6,144 reads a rank, about 58 ms at queue depth 32 and 0.3 ms a read (the Engram map's estimate), nearly all of which would land before the step. After C01 short-suffix resumes become the common hit shape, which raises the relative value of this lever.

**Build cost.** Moderate: a per-sequence staging buffer and task hand-over, the start prediction on every rank (admission already reaches every rank), and the unsharded exact-step path.

**Risks.** Speculative reads compete for the drive with decoders' reads; cap in-flight speculative reads. Pinned staging per waiting sequence costs memory (52 MB for a 4,096-row chunk's two slots). A mis-predicted start wastes the reads.

**Relation to the records.** Engram dedupe and io_uring were null because only the first Engram layer's reads are exposed and the wait is drive latency, not submission cost. This lever does not reduce reads or submission overhead; it moves the exposed wait itself under time the request already spends, which neither null tested. Prefill-P8 (sort, coalesce, hot cache) stays closed.

**Evidence cited.**

- crates/sparkflash-forward/src/tp4_forward/spec.rs:1246-1256 (hashes are a function of history[..p0+n] from p0)
- crates/sparkflash-forward/src/tp4_forward/batch.rs:2747, 3125 and 4323-4346 (the submit sites; bulk reads bypass the entry cache)
- crates/sparkflash-forward/src/tp4_forward/spec.rs:2167-2175 (each chunk's reads are waited for and uploaded just before its slot's layer; re-read in this fold)
- crates/sparkflash-forward/src/tp4_forward/spec.rs:63-67 (exact step: a synchronous Engram read per 64-row step, about 3.6 ms a row)
- crates/sparkflash-cli/src/serve/device.rs:555-571 (lanes_hold, then store.resume, on the request thread)
- docs/optimization-strategy.md, 'Measured and not kept' (io_uring row: exposed read wait 39-87 ms, 2-5% of a first tick)

### C15: Fetch only pages past what the lane holds

Area: pool. Analysts' title: Glue instead of replace: fetch and import only the pages past what the lane provably holds, and check the lane word before fetching.

**Mechanism.** `resume` fetches every page of the state (fetch_pages(uids[..whole]), crates/sparkflash-kv/src/pool/state.rs:853-866) and take_state forgets the lane before importing from position 0 (crates/sparkflash-forward/src/tp4_forward/batch.rs:1688-1705), even when the lane already holds the first `above` positions; `above` is passed only to the weigh and the tail floor. A refusal by the word check comes after the full fetch and the forget (batch/keep.rs:706-721; batch.rs:1733-1737), so the lane's own prefix is lost too. Changes: (1) keep per lane a provenance mark w = the number of leading pages known byte-equal to the pool's pages of the same uids: pages this lane Put with status Stored, or pages it imported, lowered on any rewind below, forget, eviction notice or daemon restart (the runtime Keep already tracks kept.sent / kept.whole, crates/sparkflash-runtime/src/keep.rs:256-283, 411-416). resume(prompt, above) receives w and fetches pages [w, at/64) plus the tail; a ranged import_lane (the mirror of export_lane_rows(first, count)) keeps rows [0, 64w) on the device and writes the rest. Without provenance the full import runs. (2) copy the 8-byte lane word into the tail header so `resume` can evaluate decoder_resume before any page is fetched and try the next lower tail instead. (3) `above` must be the scheduler's own start for the lane it would pick, not lanes_hold's raw prefix over any lane (crates/sparkflash-forward/src/device_link.rs:271-285). The cost-semiring analyst proposes the same interval fetch without the provenance guard.

**Argument.** Rows form a presheaf on the chain of prefixes with restriction = truncation (rewind_rows is a counter move, rows.rs:3503), and a state at position n is the tuple (rows on [0, n), point over [n-256, n)), i.e. S_n = R_[0,a) x R_[a,n) x P_n with independent factors, because rows are addressed by position and immutable below the rewind point and P_n is a function of positions [n-256, n) only. Gluing lemma: if A (the lane) and B (the pool image) agree on [0, w), then glue(A|[0,w), B|[w,n), point_B) = B: the projection onto the missing factors is a section of the full import. Agreement must be equality of bytes, not of token prefixes: a page uid identifies a token prefix (a left fold, uid.rs:180-209), and rows computed under another chunk history can differ in last bits, so the uid alone is too coarse a quotient to justify gluing (the information-systems analyst's sketch 'same uid chain implies same bytes' is corrected by its own exactness note and by the monoid-category analyst). Provenance supplies the missing equality: a Put answered Stored makes the pool's bytes this lane's bytes (first writer wins, crates/sparkflash-kvpd/src/store.rs:1213-1217), and an imported page is the pool's bytes by construction. So on pages below w the lane and the image are equal and the glued lane is byte-identical to a full import; the state is a torsor-style increment over the lane and only B|[w,n) and the point travel. Cost: bytes moved fall from n r + |P| to (n - 64w) r + |P|, r = 2,432 B a position. Break-even with gluing (cost-semiring): a hit beats running the rows iff (at - a) mu_c > c_fix + mu_h (at - a'), a' = 0 today and a' = a glued, so the threshold changes from at - a > (c_fix + mu_h at) / mu_c to at - a > c_fix / (mu_c - mu_h), independent of at.

**Exactness.** bit-identical with the provenance guard (monoid-category and information-systems): by the gluing lemma the lane after a partial import holds exactly the bytes a full import would have written; without provenance the lever does not apply and the full import runs. The early word check evaluates the same predicate on the same 8 bytes, earlier. Without the guard (the cost-semiring analyst's form) it is text-changing-same-arithmetic: the lane's rows on [0, a) and the pool's pages for the same tokens may come from different chunk plans and differ in last bits, the same kind of mixture the pool already makes (first writer wins per page uid, no payload comparison). Check: export digests after glued and full imports of the same state are equal on every rank; the gate's pool leg, restated as glued resume == lane replay from the same start for the unguarded form.

**Estimated impact.** Bytes fetched, scattered (3x on RoCE) and copied to the device fall by the fraction 64w / at. Examples (analysts' arithmetic): a lane that still holds a 20K-token shared system-and-tools prefix it recorded, resuming a 60K conversation: 146 -> 97 MB, a third of fetch + import, about 0.1 s at the Qwen4 rates; a lane holding a 5K prefix of a 32.5K state: 15% of about 0.26 s, about 0.04 s. By the cost-semiring fit (c_fix 0.096 s, mu_h 9.5 us a token), a lane holding 99K of a 100K state today moves 243 MB (about 1.05 s) to save 1K tokens worth 0.13 s, a net loss the 256 threshold admits; with gluing that hit costs about 0.11 s. The early word check saves a whole wasted fetch plus the loss of the lane prefix in the refusal case (a non-whole tail and a new prompt with fewer than 2,541 rows past it); how often that occurs is not recorded. Small unless shared prefixes are long and common; no counter reports the traffic shape.

**Build cost.** Moderate: provenance bookkeeping, a ranged fetch and import, a resume signature that carries the lane's start, a tail header field (tail format version bump).

**Risks.** A stale provenance mark would glue unequal bytes; it must be dropped on every rewind, forget, eviction notice (`lost`) and daemon restart. Without the guard the lane mixes rows from two chunkings, which is the mixed-state case the equality check cannot cover. Gains depend on traffic shape no counter reports yet.

**Relation to the records.** Not in the ledger. The scatter fix (D170) made import cheaper per byte; this reduces the bytes. It deliberately does not rely on the page uid as proof of equality, which is the point where the current key is coarser than the state. The pool-client map lists forget-then-import-from-0 and the raw lanes_hold as wastes; neither has been built or measured.

**Evidence cited.**

- crates/sparkflash-kv/src/pool/state.rs:793-868 (fetch_weighed: tail, weigh, then all pages from 0), 889-913 (fetch_pages), 1105-1130 (resume: above, min gain 256)
- crates/sparkflash-forward/src/tp4_forward/batch.rs:1688-1745 (take_state: forget, import, forget again on refusal) and 2037-2046 (state taken only when ahead of the lane's start)
- crates/sparkflash-forward/src/tp4_forward/batch/keep.rs:64-66, 706-721 (lane word at the end of the point; checked at import)
- crates/sparkflash-runtime/src/keep.rs:256-283 (per-lane record of pages sent and states taken) and 411-416 (took(): sent/whole set on import; re-read in this fold)
- crates/sparkflash-kvpd/src/store.rs:1213-1217 (first writer wins)
- crates/sparkflash-forward/src/device_link.rs:271-285 (lanes_hold: raw prefix over every lane)
- crates/sparkflash-cli/src/serve/device.rs:555-571 (resume called with lanes_hold on the request thread)
- the 2026-12-05 pool measurements (Qwen4 fetch and import rates; DeepSeek 32.5K 4.79 -> 1.22 s, 5.2K 1.19 -> 0.96 s)

### C18: Stream the pool import in slices

Area: pool. Analysts' title: Stream the pool import: pipeline fetch -> cut -> scatter -> device copy in tick-bounded slices instead of whole-image serial stages.

**Mechanism.** Today the fetch completes on the request thread before the job is queued (crates/sparkflash-cli/src/serve/device.rs:555-571); cut, scatter and device import then run whole-image and serially on the engine thread (crates/sparkflash-forward/src/tp4_forward/batch/keep.rs:733-800; scatter in one-shot frames, 186-224), stalling every lane for their sum. Change: hand page ranges to cut -> scatter -> copy_htod as they arrive, in tick-bounded slices driven by an import pump beside the keep pump, so the stall per tick is bounded and the stages overlap. Streamed ranges are polled, not awaited, so the engine never blocks on the network. Rank 0 still carries every rank's share (D170). Split from the rest of the cost-semiring pool proposal because it changes scheduling of the same bytes and is independent of the interval fetch (C15), the weigh (C17) and the format (C07).

**Argument.** The import is a tandem of stages s with rates B_s acting on the same byte string; because rows are positional and pages independent, the stage maps are monoid homomorphisms on concatenation of page ranges, so the composite may be evaluated range by range in any interleaving that preserves per-range stage order. In (max,+): serially the tandem costs sum over s of bytes / B_s; pipelined with frames of size F it costs bytes / min_s B_s + sum over s of F / B_s. So time moves from the sum of the stages to the slowest stage plus one frame's latency per stage, and the largest uninterrupted engine-thread stall moves from sum over engine stages of bytes / B_s to the per-tick slice budget.

**Exactness.** bit-identical: the imported bytes, their positions, the digests and the word check are unchanged; only when each range is cut, scattered and copied changes. The lane must not be placed or stepped until the last range and the point have landed and verified. Check: export digests after streamed and whole-image imports of the same state are equal on every rank; the gate's pool leg.

**Estimated impact.** No stage split is recorded for DeepSeek, so this is an estimate. The cost-semiring analyst gives only a combined figure with the format change: after C01 a 128K hit costs about 0.096 + 9.5 us x 128K = 1.31 s and a 32.5K hit about 0.40 s; with the format at 0.37-0.54 of the bytes and the stages overlapped, 0.4-0.6 s at 128K and 0.2-0.25 s at 32.5K. This fold's arithmetic for streaming alone, from that analyst's fit: fetch is 4.05 of the 9.5 us a token, so a perfect pipeline bounded by the slowest stage moves mu_h from 9.5 toward 4-5.5 us a token: about 1.31 -> 0.6-0.8 s at 128K and 0.40 -> 0.23-0.28 s at 32.5K. For Qwen4's recorded split the bound is max(3.72, 1.53) = 3.72 s against 5.25 s serial, -1.5 s. The second effect is the stall: today every lane waits for the whole cut + scatter + device copy (1.53 s for Qwen4 at 40.1K; about 0.2 s by per-GB scaling for DeepSeek at 32.5K); streamed, the stall is the per-tick slice.

**Build cost.** Medium: an import pump beside the keep pump, range-wise cut/scatter/copy, polling of arrived ranges on the engine thread, placement held until the point verifies. Easier after C13's ranged import exists.

**Risks.** The engine must never block on the network (ledger rule 8), so arrived ranges must be polled. A failed or mismatching late range leaves a partly written lane that must be forgotten. D170 stays, so the 3x relay on RoCE remains the likely slowest engine-side stage. With DeepSeek's small states the absolute gain is tenths of a second; it is larger for the releases with big states that share the pool.

**Relation to the records.** Layer-pipelined hydration is the open, unmeasured half of prefill-P9; this is a simpler byte-stream pipeline that does not depend on forward work remaining (C01 removes that work). It does not repeat the replaced full-mesh import: the scatter stays.

**Evidence cited.**

- crates/sparkflash-cli/src/serve/device.rs:555-571 (fetch before the request is queued)
- crates/sparkflash-forward/src/tp4_forward/batch/keep.rs:733-800 (cut every share, scatter, then import, timed serially), 186-224 (scatter in one-shot frames), 812-822 (prints cut, handed, taken)
- crates/sparkflash-kv/src/pool/state.rs:889-913 (fetch_pages) and 80-86 (8 connections)
- the 2026-12-05 pool measurements: Qwen4 40.1K, 2.49 GB: fetch 3.72 s, import 1.53 s (cut 0.39, scatter about 1.0, device 0.17); link 14.9 Gb/s on eight streams
- ledger section F: DeepSeek's own fetch, scatter and import split is unmeasured

### C20: Daemon get as a view, not a copy

Area: pool. Analysts' title: Daemon get as a view, not a copy: vectored replies from the held buffers, promotion of recorded pages on read, and a slot generation check in place of the read-side hash.

**Mechanism.** get_reply allocates a zeroed Vec of n(17 + P) bytes, copies each RAM page into it or preads each disk page and hashes it, closes up misses with copy_within, and only then writes (crates/sparkflash-kvpd/src/server.rs:187-245; store.rs:1110-1116). Recorded states are written with StateTier::Durable, which maps to the disk tier (crates/sparkflash-runtime/src/keep.rs:303-307; crates/sparkflash-kv/src/pool/state.rs:361-365), and a disk hit is never promoted (store.rs:1090-1100; `prepare` has no caller outside the daemon handler and tests), so every resume of a recorded state takes the pread + BLAKE3 path. Three changes: (1) reply with a vectored write of [lead, payload] pieces straight from the Arc<[u8]>s for RAM hits (write_frame already takes pieces, wire.rs:286-305); (2) on a disk hit that passes, insert the page in the RAM tier under the existing budget and LRU, so a conversation's second resume is RAM-served; (3) guard the unlocked slab read with a per-slot generation read before and after the pread instead of hashing P bytes, leaving the digest check to the client, which already verifies every page (client.rs:764).

**Argument.** A reply is rep(u_1..u_n) = the concatenation over i of rec(u_i) in the free monoid of byte strings, with rec(u) = tier . digest . payload for a held page. Claim 1: writing the reply is a monoid homomorphism into the socket stream, write(x_1 ++ ... ++ x_n) = write(x_1); ...; write(x_n); materialising the concatenation first is the composite of the homomorphism with a copy that is the identity on content. One pass over the bytes (user to kernel) remains instead of three (zero-fill, memcpy, user to kernel). Claim 2: the page digest d = H(payload) is a function of immutable content; integrity is the equaliser of (stored digest, H(received bytes)) and needs to be evaluated once, at the consumer. The daemon's read-side hash protects a different property, that the slot was not reused during the unlocked read; a generation counter g with the test g_before = g_after decides exactly that property in O(1). Proof: slot reuse increments g under the lock (reserve and evict already run under it), so equal generations imply the bytes read are the bytes admitted under that uid, whose digest was verified at put. Claim 3: demote and promote form a section/retraction pair between tiers that preserves content names, so promotion on read changes no answer, only its cost.

**Exactness.** bit-identical. Pages are opaque and byte-exact end to end; the wire format, the uids, the digests and the client's verification are unchanged. Framed TCP and BLAKE3 stay as decided. A reused slot is still reported as a miss. The only observable change is latency and RAM-tier occupancy. Check: the kvpd loopback suite plus a reuse-race test for the generation guard.

**Estimated impact.** For DeepSeek the state is small, so the gain is small (the analyst says so): 84 MB at 32.5K is about 0.05 s at the Laguna rate and about 0.035 s at link rate, about -0.015 s per hit; 249 MB at 100K, about -0.05 s; 2.55 GB at 1M, about -0.45 s. The pool is shared by every release, and there the bytes are large: Qwen4's 2.49 GB at 40.1K took 3.72 s at about 600 MB/s and would take about 1.3 s at the measured 1.9 GB/s eight-stream link rate if the daemon were not the bound, about -2.4 s (analyst's arithmetic on the recorded figures; the later fetch speed-up's result is unrecorded, so part of this may already be taken). Memory traffic per served byte on a RAM hit falls from about 3 passes to 1.

**Build cost.** Medium: a vectored reply with the miss encoding handled per record, promotion under the existing budgets, a generation word per slot, a reuse-race test.

**Risks.** The reply length depends on which pages are held and intact; with the generation guard a disk page can still fail after the header is sent, so the frame needs the per-record status the client already parses (tier byte 0) and a fixed record length for a late miss, or disk pages must be read before the header. Promotion competes with spills for the RAM budget. The bond may cap one flow at 10G regardless (mode unverified). Dropping the read-side hash removes the daemon's detection of on-disk corruption at read time; the client still detects it, but the daemon would no longer be the one to report it.

**Relation to the records.** Kept levers (pipelined get, 8 connections, 4 readers, writer standing aside) raised the rate to the Laguna figure; none removed the materialisation, the read-side hash or the missing promotion. 'Framed TCP stays, BLAKE3 stays' is respected. An RDMA Get is on the 'left' list and is a different, larger change.

**Evidence cited.**

- crates/sparkflash-kvpd/src/server.rs:187-245 (reply Vec zero-filled, filled by up to 4 readers, closed up, then written) and :361 (the only non-test caller of prepare is the daemon's own handler)
- crates/sparkflash-kvpd/src/store.rs:1074-1101 (find: RAM hit clones the Arc; disk hit returns a slot, no promotion) and 1110-1116 (unlocked pread then digest; reuse shows as a mismatch)
- crates/sparkflash-kv/src/pool/state.rs:361-365 (Durable -> Disk) and crates/sparkflash-runtime/src/keep.rs:303-307 (parked states are Durable)
- crates/sparkflash-kvpd/src/wire.rs:286-305 (write_frame takes pieces) and client.rs:764 (client verifies every page)
- docs/engine/12-laguna.md L6: 1,486 MiB in 0.91 s (1,633 MiB/s, 68% of 20 Gbit/s by the daemon map's arithmetic)
- the 2026-12-05 pool measurements: Qwen4 fetch about 600 MB/s against 1.9 GB/s on eight streams; 40.1K fetch 3.72 s

## Checked candidates

Checked by hand on 2026-12-19 against the tree at `levers/echo-cost` (84d2f5b1) and the records. "Checked" means the premises were read in the code and the figures traced to a record. Nothing was built, run or measured, and no exactness claim was tested.

| Id | Candidate | Premises | What the check changed |
|---|---|---|---|
| C01 | Resume test by the layers' cone | hold | The gain on pool hits depends on the drafter, whose rings are not in the point; that cost is unmeasured |
| C09, C11, C12 | A tail where shared documents part | hold | The fork machinery already exists in the runtime and is refused on device groups by a decision marked unreviewed |
| C03 | Stop layer 20 after its cache writes on encoder-only chunks | hold | Nothing; the cleanest of the five |
| C06 | Split index scoring by rows across ranks | hold | The gain cannot be sized: the scoring share of prefill is not measured |
| C08 | Light per-chunk state for merged expert passes | hold | Memory, not the kernel, is the limit: the virtual ticks record leaves about 2 GB a rank |

### C01: resume test by the layers' cone

**Confirmed.**

- Three places apply one test, `at >= skip_end + decoder_warm()`: the point a lane keeps (`kept_point`, `tp4_forward/batch.rs`), the lane's own resume (`decoder_resume`, `sparkflash-runtime/src/tick.rs`) and the import check in `take_state`.
- `decoder_warm()` is `(W - 1) * 19 + W = 2,541`. Its own comment gives the two terms: the layers carry a wrong row `W - 1` further each, and "the drafter's window needs W more".
- The staircase already uses the layers' bound alone: decoder layer `k` starts at `needed + k(W - 1)` (`stair_skip`). So the last layer's rows are the full run's from `skip_end + 2,413` on, and a resume at `at` reads only window rows from `at - (W - 1)` up. The layers need `at >= skip_end + 2,413`.
- A prompt whose decoder chunk is cut at exactly `T - 2,541` saves its point at `T - 1` or `T - 2`, which fails today's test by one or two rows. `kept_point` then falls back to the decoder start, and `decoder_resume` sends an exact repeat back to `T - 2,541`.
- The drafter's term is a condition on the target, not on the start: its window is the `W` rows before the first drafted position. For any prompt that reaches the recorded prompt's end, those rows are the full run's.

**What the check adds.**

- On the same lane the drafter's rings are the lane's memory, so the relaxed test costs the drafter nothing. The rule is: resume at `start` toward `T'` when `skip_end == 0`, or `T' - start >= 2,541`, or (`start >= skip_end + 2,413` and `T' >= skip_end + 2,541`).
- On a pool hit the drafter's stage rings are left behind by the export (the point carries the layers' window rows only), and `take_state` drops the drafter's record of the lane. A hit resumed at `T - 1` therefore drafts from one or two seeded rows where today's hit, which reruns 2,541 rows, drafts from a full window. Acceptance over the first 128 tokens after such a hit is not recorded anywhere. It has to be measured before the time to first token is counted as a gain, or the drafter's `W` rows have to ride in the point (a layout change).
- The scope is wider than exact repeats. A next turn resumed from the pool also starts at the decoder start today and reruns 2,541 rows plus the reply; with the point whole it runs the reply and the new message.
- The 0.33 s figure is a measured pair from the reverted build that made the point whole by moving the decoder start (2026-12-05, 32.5K prompt, against 1.22 s). It is not in the repo's docs.

**Still owed.** The owner's ruling: today a pool hit's text equals cold's when the decoder start is even, and this gives that up for the prompts it speeds up, because the last rows run as exact steps over stored windows. Then the lane-replay equality on the new rule, and the acceptance measurement above.

### C09, C11, C12: a tail where shared documents part

**Confirmed.**

- The pool already finds where a prompt parts from a recorded one (`Resumed::fork`), and the runtime already has the operation: `TickEngine::fork_at`, `Runtime::mark_waypoint`, `Keep::fork`. It ends a part of the prompt at the fork and hands the point over as a tail.
- A device group refuses it by name: its scheduler's `waypoint()` returns `None`, and `--kv-pool-uses fork` is refused at the parse. The decision that dropped fork for releases on the base (D208) is marked unreviewed in the register, so it is not yet the owner's ruling.
- For this stack a point below the decoder start is the encoder layers' window rows and a lane word. The lane keeps 16,384 window rows behind its position, so a point at a boundary a tick has just passed can be exported without ending a part there (the premise of C12 and C11).
- The import check admits such a tail whenever the new prompt runs at least 2,541 rows past it (`decoder_resume`'s third clause), which is why C12 puts the tail at the page boundary at or below `shared - 2,541`.

**What the check adds.**

- These are three ways to place one tail, not three levers. C12 reuses the store's fork answer as built and adds one tail per meeting; C11 adds a tail every 12,288 rows of every long prompt; C09 stores nothing and replays about 5,080 rows a hit through a new encoder staircase. C12 is the smallest change and the one that reuses the most.
- The existing operation ends a part at the fork. On this model that moves a chunk cut, and the text depends on chunk cuts, so the recording prompt's own reply could change. Exporting from the rings without a cut avoids that, and it is the reason to prefer C12's form over switching the existing waypoint on.
- The first prompt to meet a recorded document still pays in full and leaves the tail; the gain starts with the next one.
- Today a second question about a document hits only when it is at least as long as the first, because the only tail sits at the first prompt's decoder start.
- How often production prompts part before the end of a shared prefix is not recorded. The gain per hit is large (the analysts estimate 6.6 s to about 1.3 s at 32K) and its frequency is unknown.

**Still owed.** The owner's ruling on fork for device groups, then the pool equalities with a forked state.

### C03: stop layer 20 after its cache writes on encoder-only chunks

**Confirmed.**

- The paired prefill walk runs every chunk through layers 0 to 20 and drops the encoder-only chunks only from layer 21 on (`tp4_forward/spec.rs`, the `chunks[encoder_only..]` suffix).
- The encoder half ends at layer 20 because layer 20 is the last owner of compressed keys (`plan.rs`).
- In the attention half (`run_layer_attn_rest`) the order is: query and key-value rows and the window ring append, then the compressor, then the index select, attention, output projection and reduce. Everything a later row or a later prompt reads of an encoder-only row at layer 20 (its window row, store row and index key) is written before the index select.
- The drafter is seeded only by a walk that ran every layer, so it reads nothing of these rows.

**What the check adds.** Nothing against it. The arithmetic of the estimate holds: 30,227 encoder-only rows at 32K out of 736,407 row-layers, and two ticks that lose their layer-20 expert pass (82 to 80). The share of a layer that the cut removes (0.80 to 0.88) is the analysts' reading of the 2026-11-10 stage ledger and was not re-derived.

**Still owed.** The build and the bit record; a reader of the layer-20 tail that the reading missed would show there.

### C06: split index scoring by rows across ranks

**Confirmed.**

- `bulk_index` loops over all `n` rows of the chunk on every rank, with no rank term in the loop, and its select runs locally with no collective. Every rank therefore scores every (row, key) pair.
- `sp_rows` gives a rank its block of rows from `n` alone, the same answer on every rank.
- Layers that own keys or an index keep every row under the staircase (`stair_rows`), so the partition does not move between index layers of one chunk.

**What the check adds.**

- No record gives the scoring share of a prefill. The 2026-11-10 stage ledger names attention and the expert kernels; scoring is not a line in it. The quoted range (0.05 to 0.25 s at 32K, 0.6 to 10 s at 209K) spans a memory-traffic floor and a two-point fit of the long-context table, one of whose points is a single run.
- The roadmap's own untried lever on the same cost (certified pruning of the all-pairs scoring, prefill `P2` in the roadmap list) composes with this one: pruning cuts the pairs, the split divides what is left by four.
- Not checked: that the index queries are equal byte for byte on every rank before the split, and that a row's scores do not depend on its neighbours in a tile beyond the 8-row alignment.

**Still owed.** One stage timing of a 32K and a 128K prompt with the scoring and select kernels broken out. That measurement decides whether this is a 1% or a 20% lever at length, and it comes before any build.

### C08: light per-chunk state for merged expert passes

**Confirmed.**

- The virtual ticks record (2026-12-11) ends on this exact requirement: more chunks per routed pass "would need a state that does not carry a full chunk's buffers". A full state of 4,096 rows was about 7.9 GB.
- A merged pass is capped at `MAX_BULK_SEGMENTS = 4` and a tick runs three chunks. The `levers/pf-moe-ticks` branch already carries a wider plan kernel.
- The pass counts hold with today's cuts: 9 chunks at 32K give `21 * ceil(9 / w) + 19` passes, so 82 at `w = 3` and `w = 4`, 61 from `w = 5` to `8`.

**What the check adds.**

- Memory is the limit. The same record measured 17.6 GB available on rank 0 after the first group of three states, against 15.5 GB of lane memory not yet mapped and a 6 GiB reserve. That leaves about 2 GB before the reserve and nothing after it. At the analysts' 0.8 to 0.94 GB a light chunk, `w = 5` (two more chunks) is at the edge and `w = 8` does not fit without giving up lane memory.
- The gain is the fixed cost of the passes removed: 21 passes at 32K at 5 to 13 ms each, 0.11 to 0.27 s of 6.6 s. It is a 2 to 4% lever at 32K for a rewrite of the rows state, and C03 takes two of those passes for far less work.
- Not checked: the classification of each rows buffer as persistent, waiting on the pass, or scratch. A buffer classed wrongly corrupts silently.

**Still owed.** A liveness audit of the rows buffers, and a decision on where the memory comes from.
