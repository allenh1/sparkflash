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

## Single-stream latency

| # | Lever | Bits | Status |
|---|---|---|---|
| L1 | Re-fit the adaptive draft depth to the tensor-core step cost (rows are now nearly flat to 32; deeper drafts pay: 66 tok/s at 6.8 accepted vs 48 at 3.1) | same | open |
| L2 | Raise drafter acceptance: the drafter was trained against the original checkpoint, not the uncensored one; measure the gap on the v4 numerics capture | same | open |
| L3 | Close the 1-4 row tensor-core GEMV deficit (was 7-18% slower than the FMA kernel at the rows one stream uses): each round's weights are loaded in the FMA kernel's pattern (four whole rows a warp) and staged through shared memory; the multiply order is unchanged | same | done: equal to FMA at 1-4 rows on the device (4608 x 4608, 198 us), 15-25% faster than the old tensor-core kernel on large matrices |
| L4 | Find and cut the ~35 ms fixed step cost (launch count, per-layer exchanges, host tick); profile with `SPARKFLASH_STAGE_TIMING=1` first | depends | open |
| L5 | Short-prompt prefill: a 25-token prompt ran two forwards, the second only to cut the prompt at its save point one row before the end. A prompt one forward covers now saves nothing (a prompt that shares it runs that forward again) | same | built, to measure |
| L6 | Continued-turn cost: every continued turn resumed at the previous prompt's saved point and ran the whole previous reply again (500-2,100 rows, 0.75-1.7 s at 70-110k). A sequence that ends now leaves its lane's live state one past its last anchor, and the next turn resumes there; a prompt that shares less still goes back to the saved point. Reply rows keep the bits decode gave them, as on the arms with no recurrent state | same per row kernel; resumed turns keep decode rows | built, to measure |
| L7 | Emit the first token from the prompt's last row (87 ms between prefill end and the first token, one drafted step) | same | open |
| L8 | Cold long-prompt prefill: 117k in 67 s; the current design's ceiling is ~40-45 s (head-only planes, wide rounds) | depends | open |
| L9 | Screen the verify head: an int8 pre-screen of the vocabulary projection, lossless on DeepSeek for -1.7% a step | same | open |
| L10 | Longer drafter context window: long-context acceptance (2.3-2.8) trails short (3.1); the drafter-window change was built and never deployed | same | open |

## Throughput (many streams)

| # | Lever | Bits | Status |
|---|---|---|---|
| T1 | Lower the shared-step draft floor (`speculation.batch_spec_floor`, 0.2 chain probability for a verify row) now that rows are cheap; this is where four-stream acceptance drops | same | open |
| T2 | Raise lanes from 4 to 8-16 to share the fixed step cost; memory is the limit | same | open |
| T3 | Cut expert bytes per verify row: each extra row routes to new experts; the intermediate expert split exists | changes (needs ruling) | open |
| T4 | Prefill concurrent short prompts together (four queued 25-token prompts: 244, 320, 693, 1,121 ms) | same | open |
| T5 | Keep the generated reply's state so the next turn does not prefill it again (1-1.8k tokens, ~1.3 s that stalls other streams): the same change as L6 | same | built with L6 |
| T6 | Tensor-core decode attention: negligible at one stream, grows with rows x context | ruled | open |
| T7 | Faster long-prompt prefill: a prefilling prompt takes up to half the device from decoders | depends | open |
| T8 | Tune the prefill/decode share (2,048 rows a tick, decoder share 0.5) | same | open |
| T9 | Shrink the per-layer rank exchange (rows x 4,608 floats); a half-width payload | changes (needs ruling) | open |
| T10 | Free memory headroom: cap prompts below 1M positions to return ~3.6 GB a rank (avoids reclaim stalls, pays for more lanes) | same | open |
