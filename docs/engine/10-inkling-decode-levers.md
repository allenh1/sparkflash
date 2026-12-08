# Inkling-2-Small: decode latency and throughput levers

Twenty levers for Inkling-2-Small on the 4-rank tensor-parallel group, ten for a single stream and
ten for many. Order of work: the single-stream list first, then the concurrency list. Each entry
keeps its status here as it lands.

## Baseline (2026-12-02, tensor-core decode build, 4 lanes, DSpark adaptive depth up to 7)

| Case | Decode | Step | Accepted per step |
|---|---|---|---|
| One stream, short prompt | 47.6 tok/s | 65 ms | 3.07 |
| One stream, 117k context | 34.9 tok/s | 65 ms | 2.28 |
| One stream, easy text, 137k | 65.8 tok/s | 103 ms | 6.76 |
| Four streams, each | 14.7-17.3 tok/s | ~115-140 ms | 1.66-2.44 |

- A step costs about 35 ms fixed plus about 10 ms per extra accepted token; context length does
  not move it.
- Four streams sum to 65 tok/s of decode (54.8 wall-clock aggregate): the step doubles and each
  stream accepts about 30% fewer tokens.
- First token: a 25-token prompt prefills in 201 ms (289 ms to the first token); a continued turn
  at 120k+ takes 0.7-1.5 s; a cold 117k prompt takes 67 s (1,743 tok/s).

Gains below are estimates until measured. "Bits" says whether a lever changes output bits;
tensor-core moves are ruled (no separate ruling needed), other bit changes need one.

## Cost model (2026-12-02, measured undrafted so every step has a known row count)

| Rows a step | Step | Aggregate |
|---|---|---|
| 1 (one stream) | 33.7 ms | 29.7 tok/s |
| 4 (four streams) | 69.9 ms | 57.2 tok/s |
| 8 (eight streams) | 111.5 ms | 71.7 tok/s |

- A step is about 22 ms fixed plus 10-12 ms a row. A row is a stream's next token or a draft being
  verified; they cost the same.
- Where an undrafted step goes (stage ledger, one stream and four):

  | Part | 1 row | 3.3 rows | Grows with |
  |---|---|---|---|
  | Dense projections (401 launches) | 14.7 ms | 15.3 ms | nothing: the kernel bench's 14.8 ms, the bytes at the device's memory speed |
  | Experts (96 launches) | 10.8 ms | 31.0 ms | rows: 8.8 ms each, 8 experts in each of 48 layers, about 1.4 GB a rank (7 ms of bytes) |
  | Attention and convolution state (about 750 launches a lane) | 3.8 ms | 12.9 ms | lanes: a lane's rows share them, each lane launches its own |
  | Group exchange | 2.2 ms | 2.8 ms | little |
  | Norms, router, plans, packing | 6 ms | 6.5 ms | nothing |

  The ledger brackets every launch, which overstates the small kernels about threefold: unbracketed,
  a lane's state kernels come to 2-2.6 ms, about half of it the attention window's reads.
- A drafted step also runs the drafter: 5 layers, the head slice and the Markov fold, 1.47 GB a
  rank, 7 ms. It ran once a lane (T11).
- Drafting pays for one stream (44 against 30 tok/s) because a drafted row is accepted more often
  than its cost share. With a drafter pass a lane, drafted and undrafted were level in aggregate at
  four and eight streams (56 against 56, 67 against 70). With one drafter round a step (T11)
  drafting pays there too: 65 against 56 at four, 81 against 70 at eight.
  Drafted streams are uneven (17-20 tok/s each at four), undrafted ones are level (14.2).
- A drafted four-stream step is 101 ms on the ledger (was 117 ms): experts 50 ms at 7.7 rows,
  dense projections 15 ms, the drafter 7 ms, state kernels about 10 ms, exchange 5.4 ms.
- Throughput therefore tops out near 1 / (a row's cost), about 85-90 tok/s however many lanes (a
  drafted step yields about 0.85 tokens a row at four streams, so drafting shares the fixed cost
  but does not lift the bound); past that the lever is the bytes a row reads (T3), not scheduling.

## Single-stream latency

| # | Lever | Bits | Status |
|---|---|---|---|
| L1 | Re-fit the adaptive draft depth to the tensor-core step cost | same | null: a verify row is not cheap (about 7 ms of expert weights each, see the cost model). Cheaper and dearer row costs in the depth policy both lost to the default (40.8/32.5/38.9 and 40.9/31.2/40.7 against 42.7/34.1/41.9 tok/s on three prompts) |
| L2 | Raise drafter acceptance: the drafter was trained against the original checkpoint, not the uncensored one; measure the gap on the v4 numerics capture | same | not measurable here: the original checkpoint is not on the cluster's store, so neither the acceptance gap nor a numerics capture against it can be taken |
| L3 | Close the 1-4 row tensor-core GEMV deficit (was 7-18% slower than the FMA kernel at the rows one stream uses): each round's weights are loaded in the FMA kernel's pattern (four whole rows a warp) and staged through shared memory; the multiply order is unchanged | same | done: equal to FMA at 1-4 rows in the kernel bench (4608 x 4608, 198 us), 15-25% faster than the old tensor-core kernel on large matrices; served, one stream gained about 1% (44.2 against 43.7 tok/s) |
| L4 | Find and cut the fixed step cost (launch count, per-layer exchanges, host tick); profile with `SPARKFLASH_STAGE_TIMING=1` first | same | done as far as it pays: the fixed part is the dense weights' read at the kernel bench's speed (cost model), not launches. The rounding pass after a held projection moved onto the tensor-core kernel's store (220 launches a step fewer, the same bits): +0.4% (43.2/34.5/42.2 against 43.0/34.3/42.1 tok/s). A removed small launch is worth about 1 us, so fusing the rest (the convolution's kernel pairs, the typed rows) would give under 1% |
| L5 | Short-prompt prefill: a 25-token prompt ran two forwards, the second only to cut the prompt at its save point one row before the end. A prompt one forward covers now saves nothing (a prompt that shares it runs that forward again) | same | done: a 24-26 token prompt prefills in 139-208 ms (was 212-237 ms) |
| L6 | Continued-turn cost: every continued turn resumed at the previous prompt's saved point and ran the whole previous reply again (500-2,100 rows, 0.75-1.7 s at 70-110k). A sequence that ends now leaves its lane's live state one past its last anchor, and the next turn resumes there. A turn that resumes and adds at most 1,024 rows keeps the lane's saved point at the row it resumed from, so its prefill is not cut before its end (one forward fewer) and the last message asked again or edited resumes at the turn's start. Reply rows keep the bits decode gave them, as on the arms with no recurrent state | same per row kernel; resumed turns keep decode rows | done: at 46k a continued turn reaches its first token in 156-174 ms (was 0.75-1.7 s), the last message asked again in 157 ms, edited in 205 ms (was a cold prefill of the whole prompt, 21.6 s). Decode speed and the cold 46k prefill are unchanged (42.9/34.3/42.0 against 43.0/34.3/42.1 tok/s; 20.8 s both). Replies are the same run to run. A first turn's reply is the same as before; a continued turn's can differ after some tens of tokens, because its prefix now holds decode's rows where it held the prompt walk's (the same holds between drafted and undrafted serving, which resume a few rows apart) |
| L7 | Emit the first token from the prompt's last row (87 ms between prefill end and the first token, one drafted step): the tick that ends a prompt's prefill with nothing else decoding returns before the decode step | same | done: first token at prefill end (139-208 ms for a short prompt, was 242-326 ms). Beside other streams the tick now hands a prompt's first token to the lead's link before its decode step for the others: served, the server's first token is at prefill end there too (105-125 ms sooner beside three streams). A client sees no change from either: the first token is a channel marker the stream parser shows nothing for, so the first visible text is the first decode step's (about 290 ms alone, 430 ms beside three streams, the same before and after). What looked like one slow first step (165 ms) is two: every reply opens with two markers, the role's from the prompt's last row and the content type's from the first decode step, and that step kept none of its drafts (L12) |
| L8 | Cold long-prompt prefill. Profiled at 198K tokens: a 4,096-row chunk costs a constant 1.71 s (experts 36%, the rank exchange 15% at the link's floor, the wide dense GEMM 10.6%, the residual chain 6.4%) plus the eight full-attention layers' walk over every earlier position, 0.78 ms a thousand positions a layer a chunk (28% of the 198K prompt). That walk ran one block an SM (one kv head, 16 positions, six warps): 61 KB of shared memory and 219 registers a thread left no room for a second. The block's bias tile now holds half its rows at a time (the second half's products wait in registers until the first half's logits are taken, the policy's `rows` hook) and the one-plane entry is bound to 168 registers, so two blocks share an SM. Each element's arithmetic and order are unchanged | same | done: in the kernel bench a full layer's chunk at 145K positions takes 73 ms against 112 ms and a windowed layer's 0.88 ms against 1.37 ms, outputs equal word for word on nine cases (Dory's entry of the same body is unchanged). Served cold, two launches a build in turn: 198K tokens in 105.4-105.5 s against 116.2-117.0 s (-9.6%, 1,879 tok/s), 99.8K in 48.9-49.0 s against 52.0-52.2 s (-6.1%), 32K in 15.2-15.3 s against 15.6 s (-2.3%); the replies, one stream and four streams are the same. The window before had one run of the new build at 66.8 s and 131.4 s on the two long prompts (the first long prompts after a build on the lead); three later runs did not repeat it. Tried and dropped: a 32- or 48-row block (the 48-row one spills registers, the 32-row one is 5% behind two blocks), three blocks an SM (needs under 113 registers a thread; the accumulators alone are 64). No one cost dominates the block: without the key and value loads it is 9% faster, without the exponentials 5%, with half the value products 10%. What is left of a chunk at the same bits is at a floor (experts at memory speed, the exchange at the link's and already BF16, T9). The deleted crate's head-only expert planes have nothing to act on here: the prompt experts already multiply the activation rule's codes and attention and the dense projections one BF16 plane (D155: one BF16 copy of Inkling's prompt inputs). The next step changes bits: L13 |
| L9 | Screen the verify head: an int8 pre-screen of the vocabulary projection, lossless on DeepSeek for -1.7% a step | same | sized, not built: the head is 463 MB a rank a step (about 2.2 ms of 65); the screen's bodies are built at hidden 4096 only and do not cover a softcapped head, so it needs a width-free body and a bound through the cap for at most 1-2% |
| L10 | Longer drafter context window: long-context acceptance (2.3-2.8) trails short (3.1); the drafter-window change was built and never deployed | same | open |
| L11 | The drafter's weights as E4M3 on the tensor cores: its dense matrices (5 layers, the recurrent head, the Markov fold) are quantised at load to block-scaled E4M3, a scale a 128 x 128 block (`drafter.weights_fp8`), and its base logits read an E4M3 copy of the head slice (`drafter.head_fp8`); both go through the tensor-core row kernel with the codes staged as BF16. A drafted step read 1.47 GB a rank for the drafter | drafts only: an emitted token is the verify row's | done: the kernel reads the head slice at 8 rows in 0.99 ms against 1.84 ms and a 16,384 x 4,608 matrix in 0.34 against 0.62. Served, one stream 45.0/36.1/43.7 tok/s against 43.1/34.4/42.1 with the BF16 drafter (+4.3%); acceptance is level (894 drafts kept of 1,725 against 897 of 1,735 over four replies), first-turn replies and a six-turn conversation are the same as the BF16 drafter's and the build before; four streams 64.8-66.3 tok/s against 64.5-64.7. The layers alone give 45.9/36.0/43.4: the head copy is worth about 0.45 ms a step and costs 231 MB a rank |
| L12 | A reply's first step kept none of its drafts: after the reply's first token (the role marker) the drafter offers the text marker at 0.85-0.99 where the model opens with the thinking marker, so the step verified up to seven drafts (80 ms) for one hidden token and the first visible text waited for a second step. The scheduler now remembers, by a reply's first token, the token the model picked after it and whether the drafter's own first draft was that pick; where the drafter missed last time, a reply's first step offers the remembered token as its first draft (`speculation.opening_memo`). The drafter's later drafts stand: they were right but for the marker | same: a draft is kept only if the verify row picks it | done: the first visible text of a short prompt at 207-208 ms against 286 ms (-27%); a reply's first step keeps 1-7 drafts (about 3 on average) where it kept none. One stream 46.0/36.8/44.2 tok/s against 45.0/36.1/43.7 on the build before (a step or more fewer a reply); first-turn replies and a six-turn conversation are the same with the memo on, off and on the build before; four streams 66.9-67.2 tok/s against 65.5-66.5 with it off. Left of the 207 ms: the prompt's walk (about 130 ms) and one drafted step |
| L13 | Nothing wider than the producer between a prompt chunk's passes (the owner's rule, 2026-12-03: "no wider than the producer"). What the walk carried wider than the release's reference code does: the experts' per-slot rows (the activation the gate/up pass hands the down pass, 75 MB a 4,096-row chunk, and the down pass's row a slot, 604 MB a layer written and read back, more than the down weights a pass reads), both BF16 in the producer (`modeling_inkling2.py` 638-640, 671-672) before its fp32 accumulation. Not wider than the producer, so not under the rule: the stream between a layer's attention leave and its expert leave, which the producer holds in f32 (783-792). The normed rows are BF16 values already, in an f32 container. | changes (D160) | slot rows done, `prefill.expert_slot_rows = "bf16"`: the activation is the same value in a narrower container, each slot's down row is rounded once before the mix. Kernel bench at 4,096 rows: a down band 1.68 -> 1.26 ms (NVFP4) and 2.11 -> 1.66 ms (MXFP8), a mix band 0.68 -> 0.36 ms; the mixed rows move by 2.6e-3 relative. Served cold, the same binary with f32 and BF16 rows in turn: 198K tokens 105.1-105.3 -> 99.0 s (-5.9%, 2,000 tok/s), 99.8K 49.7-50.4 -> 45.6-45.8 s (-8.7%), 32K 15.2-16.0 -> 13.9-14.0 s (-10.6%); f32 rows give the build before's replies. Quality: held-out text, 5,632 forced tokens after contexts of 2K-90K tokens, scores NLL 1.6143 with f32 rows and 1.6153 with BF16 rows (paired difference +0.0010 +- 0.0022, one standard error; no bucket outside 1.4 standard errors); teacher-forced through f32's own tokens the top token agrees at 97.8% of 971 positions (short prompts) and 96.6% of 384 (7K-88K-token prompts), mean KL 5.7e-3 and 6.9e-3, f32 against itself exactly zero; greedy turns part at near-ties with the old token second; the 88K needle is found. Nothing else in the walk is wider than the producer. A BF16 stream would need the attention leave rounded, which is narrower than the producer's own f32 there: outside the rule, not built (residual chain, stream convolution, norm and narrow are 15% of a chunk's constant part, perhaps a third of it recoverable). Left at the same bits, about 1% each, not built: a BF16 container for the normed rows, and the narrow fused into the attention store |

## Lane memory (several long conversations at once)

A client with sub-agents holds four long conversations at once (188K, 80K, 62K and 52K tokens in
the log that started this). They did not fit the lanes' 10,240 MiB budget, and the server spent
its time on prompts it had already run: `make_room` took the newest running sequence's lane at
the end of its prefill, the sequence was placed again at once and lost its lane again (28
preemptions, one sequence six times), idle lanes' prefixes were forgotten (turns with nothing
cached, 40-295 s prefills, 2-5 tok/s beside them), and the 188K prompt never finished inside the
client's 300 s timeout, each retry from the start.

| # | Lever | Bits | Status |
|---|---|---|---|
| M1 | A lane laid out a packed window ring (codes and scales, 528 bytes a kept row) for every layer; only the fused and latent-attention blocks write one. A stack of stated blocks backed 25,344 bytes a kept row and a chunk a region for rings nothing touches. A stated layer's ring now keeps its place in the reservation with no region over it | same | done: a lane of 1K positions holds 638 MiB (was 830) |
| M2 | Window rings kept 16,384-20,480 rows behind a lane's position (the base's policy for a 128-row window); a recurrent stack resumes only at its saved or live point, so its relative layers' rings keep two windows (2,048 rows) behind min(saved point, position), sliding 1,024 rows at a time. A saved point more than 16,384 rows back is let go. A resume asks for the stack's own window behind it (1,024 rows; it asked for the base's 256) | same | done: with M1 a long lane's rings fall from about 1.3 GiB to a reply's rows plus two windows. Four conversations (193K, 83K, 64K, 54K tokens, three turns each) leave the lead 7,042 MiB at the lowest against 3,060 MiB; one sequence of the whole 1M context fits the budget (9,868 MiB on its way, was 10,710 and short of it) |
| M3 | A waiting prompt is placed only when the budget holds its promised chunks beside every running sequence's (`Batch::admits`); it waits rather than take a running sequence's memory mid-run | same | done: no preemption in either build on the test conversations (they fit the old policy too, barely). Alone (before M1/M2 made the promises small) it made the test slower, 338 s against 261 s: the longest prompt waited. With M1/M2 the four are admitted together |
| M4 | A prefill the client gave up on left its lane with no live point, so the prompt asked again ran from the start. Between ticks a prefilling sequence's state stands at its position: the lane keeps it and the next ask resumes there | same per row kernel | done: a 62K prompt dropped after 12 s and asked again answers in 17.0 s with 28,672 tokens cached (30.0 s and nothing cached before; 30.1 s cold) |

Window 18 (2026-12-03): one stream 45.9/36.8/44.2 tok/s against 46.0/36.7/44.1, first visible
text 206 ms, four streams 66.6-67.0 tok/s, first-turn replies, a six-turn conversation and the
four long conversations' replies the same as the build before. The four long conversations took
288 s against 261 s (one run each; the 62K prompt alone prefills in 30.1 s against 31.9 s, so the
rings' sliding is not slower and the difference is how the turns happened to interleave; not
measured again). While several long prompts prefill, a decoding stream gets 2-6 tok/s: the
decoders' share falls to a step a tick once the prompts are behind their deadline (T8).

## Throughput (many streams)

| # | Lever | Bits | Status |
|---|---|---|---|
| T1 | Move the shared-step draft floor (`speculation.batch_spec_floor`, 0.2 chain probability for a verify row) | same | null: 0.35 and 0.5 give 55.5/56.2 and 55.4/55.7 tok/s at four streams against 55.8/56.0 at 0.2; fewer rows and fewer accepted tokens cancel. Joint drafter rounds (T11) do not move it: a verify row still costs about 10 ms and a token about 15 ms at four streams, so a row pays above a chain probability of about 0.65 and rows between the floor and there return about what they cost |
| T2 | Raise lanes from 4 to 8-16 to share the fixed step cost; memory is the limit | same | measured at 8 lanes: eight streams sum to 80-82 tok/s drafted with joint drafter rounds (T11; 67 before, 70 undrafted) against 65 at four (+25%), each stream at about 10 tok/s. Eight lanes need a 16K drafter window and leave about 8 GiB a rank on short prompts. Not made the default: each stream gets slower and the drafter sees a quarter of the context |
| T3 | Cut expert bytes per verify row: each extra row routes to new experts | changes (needs ruling) | nothing left at the release's types: the intermediate expert split is already what is served (D122), a row's experts read at memory speed. Fewer bytes a row would take a narrower type than the release's (MXFP8 experts to FP4), which needs a ruling |
| T4 | Prefill concurrent short prompts together (four queued 25-token prompts: 244, 320, 693, 1,121 ms) | same | sized, not built: a short prompt is bound by expert bytes (25 rows route to about 155 of a layer's 384 experts, about 135 ms of its 140-200 ms), so two prompts in one forward share only the dense read (15 ms) and the first one waits for the second's rows. Prompts over 64 rows already end together. What a queued prompt can save is the wait for the others' decode step (L7) |
| T5 | Keep the generated reply's state so the next turn does not prefill it again (1-1.8k tokens, ~1.3 s that stalls other streams): the same change as L6 | same | done with L6 |
| T6 | Tensor-core decode attention: negligible at one stream, grows with rows x context | ruled | sized, not built: the sliding layers' window kernel is 2.8 ms of a 101 ms four-stream step on the ledger (about 1 ms a lane unbracketed), most of it reading the window's keys and values, and the step does not grow with context (65 ms at 25 tokens and at 117k). At most 1-2% |
| T7 | Faster long-prompt prefill: a prefilling prompt takes up to half the device from decoders | same, then no value wider than the producer's (D160) | done with L8 as far as the same bits go (6-10% on prompts of 100K-200K tokens); L13's BF16 slot rows add 6-11% |
| T8 | Tune the prefill/decode share (2,048 rows a tick, decoder share 0.5) | same | not a throughput lever: the share (`prefill.decode_share`) trades a prompt's first token against the decoders' speed while it prefills; the sum does not move. Left at the default |
| T9 | Shrink the per-layer rank exchange; a half-width payload | - | void: the exchange is already half width. Every per-layer collective carries BF16 rows (`ncclBfloat16`), and the row above that called it floats was wrong. It runs at the link's rate; a narrower payload than BF16 would be narrower than the release's compute type |
| T10 | Free memory headroom: cap prompts below 1M positions to return ~3.6 GB a rank (avoids reclaim stalls, pays for more lanes) | same | open: needs a decision on the position cap |
| T11 | One drafter round a step: every lane's block ran the drafter's 5 layers, head slice and Markov fold on its own (1.47 GB a rank, 7 ms, 60 launches and a wait each). The lanes' blocks now go through each projection together (up to 16 blocks a round, 32 rows a weight read); attention and the Markov gates stay a block's own. A row's bits do not depend on the rows it shares a launch with | same | done: drafts are the same (one stream: the same step counts and acceptance, 43.2/34.4/42.2 tok/s). Four streams 65.0-65.9 tok/s against 55.1-57.0 (+17%), each stream 16.6-20.5 against 14.2-17.5; eight streams 80.3/81.8 against 66.0/66.9 (+22%) |
| T12 | One launch for every lane's attention and convolution state kernels (about 750 launches a lane a step, 2-2.6 ms unbracketed, about 1 ms of it launch cost) | same | sized, not built: about 4% at four streams and 6% at eight for a change to some 13 kernels (each would take a per-lane segment table) |
