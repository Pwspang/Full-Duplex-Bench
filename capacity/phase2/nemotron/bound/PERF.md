# Nemotron thinker batching: controlled parity and measured capacity

**The existing perception batch hook passes the calibrated numerical controls. Four-row thinker step p50 falls from 70.68 to 34.68 ms (2.04×), and the rows 1–4 endpoint increment falls from 13.62 to 1.35 ms/row (90% lower).** At four rows, the 35.87 ms saving in CPU outside identified host reads matches the 35.86 ms wall-time saving; CPU inside those reads stays near 10 ms. This supports eager-dispatch amortization as the source of the gain.

| Headline metric | Scalar | Batched perception |
| --- | ---: | ---: |
| Four actual rows: thinker step p50 | 70.68 ms | 34.68 ms |
| Rows 1–4 endpoint increment | 13.62 ms/row | 1.35 ms/row |
| Largest tested all-call passing N, 120 s random phase | 4 in seeds 1 and 2 | 8 in seeds 1 and 2 |
| Device GPU utilization at that seed-1 point | 74.41% | 94.16% |
| Next tested random-phase failure | N=5, 0/5 pass | N=10, 0/10 pass |

These are **phase-conditioned bounds**: aligned N=4 scalar and N=8 batched both fail. Random-phase N=9 was not tested. The new overload at N=10 sits in the talker: thinker throughput remains 12.5 frames/s/session, talker throughput falls to 11.0, and a full ten-row talker step takes 89.17 ms p50 against the 80 ms input period. N=12 confirms the overload; N=16 was skipped under the planned stop rule.

The original token-only gate was inconclusive. Scalar repetition changes 50/1,700 IDs; a fresh batched capture changes 44/24 IDs against the two scalar references. The offline same-shape reference reproduces batch-four embeddings bit-exactly, and full FP32 tests pass all 375 frames for aligned and mixed-age streams. BF16 batch-shape numerical sensitivity is recorded separately below. Offline reply-audio word disagreement is 14.81% for scalar repetition versus 4.32%/14.56% for batched against those references, with an ASR negation ambiguity explicitly retained. All jobs are cancelled and experimental sources restored.

## A. Scalar versus scalar

Two fresh N=4 sessions sets used the same warmed scalar server, ceiling 5, seed 42, aligned phases, recorded inputs/offsets below, 30 s real input and 4 s paced-zero drain. Both admitted all four sessions, reported no errors, acknowledged closure and passed the client lateness gate (p99 1.406 and 1.076 ms). Each produced all 1,700 token positions, with no conflicting records.

| Client | Compared | Different IDs | First differing sequence |
| --- | ---: | ---: | ---: |
| s00000 | 425 | 26 | 67 |
| s00001 | 425 | 0 | — |
| s00002 | 425 | 0 | — |
| s00003 | 425 | 24 | 213 |
| Total | 1,700 | 50 (2.94%) | 67 |

All 50 differences are within the 1,500 real-input positions (3.33%); drain tokens match. The earlier scalar-versus-batched difference was 164/1,700 (9.65%, 3.28 times this control), involving the same two sessions. Notably s00000 first flips at sequence 67 in both comparisons, with the same two token IDs 5449 and 7357. A timing-dependent greedy near-tie followed by autoregressive divergence is consistent with these observations; no logits were captured to prove a near-tie directly. See [scalar_control.json](scalar_control.json).

## B. Offline evolving-cache perception

The harness constructs only the checkpoint perception and deterministic float32 streaming preprocessor, loads the perception weights, and invokes the exact production `_duplex_stable_frames` methods on GPU without a server or language model. It feeds 375 recorded 80 ms frames per session at the same four offsets as A. Separate caches evolve for scalar, repeated scalar, batch-four and mathematically equivalent duplicate-row references. Final embeddings, full/sliced mel, BF16 encoder input, encoder output, adapter and projection tensors are compared. Caches are checked at 11 milestones.

Two regimes cover aligned stream starts and different stream ages [0,1,5,17], with prior recorded frames used to establish the latter states. The mixed-age case exercises distinct initial drop counts and rolling-window lengths; it is an additional diagnostic, not a replacement for the exact aligned input test.

| Regime / comparison against scalar | Positions | Minimum cosine | Maximum absolute error | Maximum relative error |
| --- | ---: | ---: | ---: | ---: |
| Aligned / repeated scalar | 1,500 | ~1 | 0 | 0 |
| Aligned / batch-four | 1,500 | 0.99566882 | 0.01660156 | 1,670.54 |
| Aligned / duplicate batch-two noise | 1,500 | 0.99588670 | 0.00891113 | 2,502.11 |
| Mixed ages / repeated scalar | 1,500 | ~1 | 0 | 0 |
| Mixed ages / batch-four | 1,500 | 0.99507602 | 0.01733398 | 2,479.82 |
| Mixed ages / duplicate batch-two noise | 1,500 | 0.99608377 | 0.01245117 | 2,044.38 |

Relative error divides by max(abs(scalar element), 1e-6); near-zero embedding elements make it large. It should be interpreted with absolute error and cosine. Repeated scalar is bit-exact at all 3,000 positions. Duplicate copies within each batch-two noise control are also bit-exact. All sampled cache-length tensors match scalar exactly.

Bit differences begin at step 1. The first aligned embedding below 0.9999 is session s00002, step/sequence 5 (frame index 4, window column 8, mel width 17, drop 2, waveform window 5,120 samples). Float32 mel differs by at most 9.54e-7, and the cast BF16 encoder input is **exactly equal**. The first substantial difference is the Conformer encoder output (max abs 0.00585938, cosine 0.99974529), then projection (0.00146484, 0.99985793). Mixed ages first crosses at global step 3, s00001, stream frame index 3, with the same pattern: identical BF16 encoder input, differing encoder output. These are numerical threshold crossings, not established cache bugs.

Error does not grow through 375 steps. Aligned mean embedding RMS error falls from 0.000400 (steps 1–25) to 0.000198 (251–375); the batch-two reference ends at 0.000198 as well. Mixed-age error falls from 0.000453 to 0.000198, versus 0.000200 for the noise reference at the end. Differences occur with aligned starts too, so they are not confined to mixed drop counts or window lengths.

A stronger reference duplicates each session four times and processes it independently of other utterances. For aligned starts, **the mixed-utterance batch-four output and this reference are bit-exact at all 1,500 session/step positions** (max abs 0, cosine ~1). Thus the aligned scalar-versus-batch difference is reproduced without combining distinct sessions. The mixed-age duplicate-batch-four reference reaches minimum scalar cosine 0.99566882 and max abs 0.01660156, again comparable to batching. Its trajectory differs from the mixed-session trajectory because early group sizes differ; this is a numerical control, not an expectation of bit parity for different shapes.

FP32 diagnostics widen the already BF16-quantized perception weights to float32, use float32 encoder/projection computations, and disable cuDNN TF32. Over all 375 frames, minimum scalar-versus-batch cosine is **0.99999999999596 aligned / 0.99999999999335 mixed**, with max absolute error **3.65e-7 / 5.74e-7**. Mean RMS error decreases from 1.57e-8 to 9.19e-9 aligned and 1.91e-8 to 9.26e-9 mixed. These pass the coordinator’s revised cosine ≥0.99999 and no-growth gate.

**Separate numerical finding for an upstream issue:** changing the BF16 perception encoder batch shape changes its outputs, including projected-frame cosine as low as ~0.995 versus scalar. An independent batch-four duplicate-row reference reproduces every aligned mixed-session frame exactly, and FP32 removes the difference to roundoff. This is a shape-dependent BF16 numerical-sensitivity finding; the measured evidence does not establish a second cache-alignment bug in #8597.

The coordinator’s explicit approval (`msg_9ff676538e6b`) replaced the originally uncalibrated 0.9999 BF16 cutoff with this measured reference and the FP32 check. The approved gate is recorded in [control_decision.json](control_decision.json); full precision and same-shape summaries are in [offline_fp32_summary.json](offline_fp32_summary.json) and [offline_d4_summary.json](offline_d4_summary.json).

Artifacts: [perception_parity.py](perception_parity.py), [offline_summary.json](offline_summary.json), [offline_detail.json](offline_detail.json), [offline_metadata.json](offline_metadata.json). Complete per-step metrics, cache metrics, intermediate threshold-crossing tensors and embedding tensors remain under `ccds-ai:~/fdb/capacity_runs/phase2/nemotron-bound/controls/offline{,-d4,-fp32}/`.

## C. Performance and semantic results

All new performance runs use the same single GPU allocation, 16 server physical cores, 8 separate client physical cores (with no shared physical cores or SMT siblings), MPS 100%, ceiling 24, no send jitter and the unchanged serving/warm/load tools. Capacity calls last 120 s; the central interval excludes the first 10 s. Native phase loads are aligned and last 45 s; their timer windows begin after the client lead. No torch.profiler capture runs in these performance servers.

### Actual-row thinker timings

These are actual rows in each productive thinker step, pooled across phase loads. Configured N can split into multiple cohorts (often one row and N−1 rows). Other stages share the GPU, so load mix can affect a row’s timing. Counts below 30 are not used for slope claims. GPU event spans include launch gaps and waits on the stream; they are **not kernel-busy time**. See THINKER_BOUND.md for the separate CUPTI busy-time study.

| Actual rows | Scalar steps | Scalar p50/p95 ms | Batched steps | Batched p50/p95 ms | Batched thread CPU mean ms | Batched GPU event span mean ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 622 | 29.83/30.89 | 4727 | 30.62/32.26 | 30.39 | 30.64 |
| 2 | 491 | 43.27/44.39 | 494 | 32.25/33.09 | 32.07 | 32.34 |
| 3 | 150 | 56.98/58.65 | 491 | 33.36/34.23 | 33.15 | 33.43 |
| 4 | 323 | 70.68/72.08 | 486 | 34.68/35.88 | 34.62 | 34.81 |
| 5 | 432 | 85.98/88.15 | 487 | 37.12/38.14 | 36.94 | 37.21 |
| 6 | 0 | —/— | 483 | 40.44/41.56 | 40.17 | 40.42 |
| 7 | 0 | —/— | 472 | 40.60/42.01 | 40.45 | 40.70 |
| 8 | 0 | —/— | 463 | 41.84/43.15 | 41.71 | 41.95 |

Each phase cell below is **wall / main-thread CPU / GPU event span**, in ms (means). `Reuse/fusion` is the remaining scalar `preprocess` call, which reuses the committed perception frame.

| Rows | Batched perception | Reuse/fusion | Backbone | Logits | Sampler | Other |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 13.67/13.64/13.70 | 0.13/0.13/0.14 | 5.99/5.97/11.93 | 0.09/0.08/1.54 | 7.87/7.86/0.08 | 2.88/2.70/3.25 |
| 2 | 14.45/14.39/14.47 | 0.21/0.21/0.23 | 6.12/6.10/11.93 | 0.09/0.09/1.46 | 8.37/8.36/0.09 | 3.09/2.92/4.16 |
| 3 | 14.58/14.51/14.61 | 0.28/0.28/0.31 | 6.08/6.06/11.98 | 0.09/0.09/1.46 | 9.21/9.21/0.10 | 3.17/3.01/4.99 |
| 4 | 14.81/14.76/14.84 | 0.35/0.35/0.39 | 6.13/6.11/12.19 | 0.09/0.09/1.47 | 10.12/10.12/0.11 | 3.28/3.19/5.82 |
| 5 | 15.03/14.97/15.06 | 0.43/0.42/0.47 | 6.21/6.19/13.10 | 0.09/0.09/1.49 | 11.75/11.75/0.13 | 3.68/3.53/6.97 |
| 6 | 15.13/15.06/15.16 | 0.50/0.49/0.55 | 6.26/6.24/15.20 | 0.09/0.09/1.51 | 14.60/14.59/0.14 | 3.82/3.69/7.86 |
| 7 | 15.10/15.04/15.13 | 0.57/0.56/0.63 | 6.15/6.13/14.48 | 0.09/0.09/1.53 | 14.84/14.83/0.16 | 3.93/3.80/8.77 |
| 8 | 15.10/15.04/15.12 | 0.64/0.63/0.71 | 6.21/6.20/14.78 | 0.09/0.09/1.51 | 15.76/15.74/0.17 | 4.13/4.01/9.65 |

| Fitted rows | Scalar OLS ms/row | Batched OLS ms/row | Scalar endpoint ms/row | Batched endpoint ms/row |
| --- | ---: | ---: | ---: | ---: |
| 1-4 | 13.63 | 1.33 | 13.62 | 1.35 |
| 1-5 | 13.97 | 1.54 | 14.04 | 1.62 |
| 1-8 | — | 1.71 | — | 1.60 |

### Matched capacity and upward sweep

D160 measures lag above each session’s 5th-percentile lag floor, not absolute end-to-end latency. The known talker speaker-prefill scheduling artifact adds about 3 s / 37 queued frames per session; it is not model lookahead. Raw real-end backlog includes that fixed queue and ordinary in-flight work. A call passes only when D160 <1%, B160 <1 virtual stall/min, lag slope <1 ms/s, no right-censored real frames and a valid client run; a supported N requires all N calls to pass. D160/B160 below are pooled, while the slope is the worst session. The per-call pass count enforces the individual thresholds. Main-thread CPU 100% means one core; GPU utilization is whole-device busy utilization, not SM occupancy. Seed/phase repeats are labeled separately.

| Variant | N | Phase/seed | Valid | Passing calls | D160 % | B160/min | Worst lag slope ms/s | Right-censored | Backlog at real end | Codec fps/session | GPU mean % |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 3 | random/1 | True | 3/3 | 0.00 | 0.00 | 0.04 | 0 | 113 | 12.50 | 73.97 |
| baseline | 4 | random/1 | True | 4/4 | 0.00 | 0.00 | 0.06 | 0 | 153 | 12.50 | 74.41 |
| baseline | 4 | random/2 | True | 4/4 | 0.00 | 0.00 | 0.06 | 0 | 152 | 12.50 | 74.46 |
| baseline | 4 | aligned/1 | True | 0/4 | 28.62 | 9.00 | 4.91 | 0 | 168 | 12.47 | 74.49 |
| baseline | 5 | random/1 | True | 0/5 | 93.26 | 547.20 | 92.19 | 584 | 815 | 11.47 | 72.28 |
| baseline | 5 | aligned/1 | True | 0/5 | 93.03 | 513.05 | 82.87 | 559 | 794 | 11.55 | 73.00 |
| patched | 3 | random/1 | True | 3/3 | 0.00 | 0.00 | 0.01 | 0 | 112 | 12.50 | 72.23 |
| patched | 4 | random/1 | True | 4/4 | 0.00 | 0.00 | 0.09 | 0 | 150 | 12.50 | 84.30 |
| patched | 5 | random/1 | True | 5/5 | 0.00 | 0.00 | 0.06 | 0 | 190 | 12.50 | 88.43 |
| patched | 6 | random/1 | True | 6/6 | 0.00 | 0.00 | 0.09 | 0 | 228 | 12.50 | 90.36 |
| patched | 8 | random/1 | True | 8/8 | 0.00 | 0.00 | 0.73 | 0 | 314 | 12.50 | 94.16 |
| patched | 8 | random/2 | True | 8/8 | 0.00 | 0.00 | 0.07 | 0 | 321 | 12.50 | 94.95 |
| patched | 8 | aligned/1 | True | 0/8 | 39.91 | 12.82 | 7.89 | 0 | 374 | 12.46 | 91.92 |
| patched | 9 | aligned/1 | True | 0/9 | 72.17 | 108.06 | 81.44 | 605 | 1027 | 11.84 | 94.72 |
| patched | 10 | random/1 | True | 0/10 | 92.71 | 567.33 | 156.27 | 1668 | 2114 | 10.99 | 94.50 |
| patched | 12 | random/1 | True | 0/12 | 94.34 | 529.18 | 391.28 | 4847 | 5278 | 9.04 | 94.23 |

| Variant / N / phase / seed | Thinker p50/p95 ms; median rows; steps | Talker p50/p95 ms; median rows; steps | Codec p50/p95 ms; median rows; steps | Main CPU % (thinker/talker/codec means) |
| --- | --- | --- | --- | --- |
| baseline / 3 / random / 1 | 41.96/44.76; 2.0; 2751 | 14.94/18.23; 1.5; 2752 | 6.98/16.62; 1.0; 2923 | 91.97/31.90/33.14 |
| baseline / 4 / random / 1 | 58.03/72.24; 3.0; 1944 | 17.49/24.03; 2.0; 2676 | 7.17/15.14; 2.0; 2865 | 98.43/33.49/27.89 |
| baseline / 4 / random / 2 | 57.53/72.56; 3.0; 1985 | 17.64/34.44; 2.0; 2708 | 6.88/16.48; 2.0; 3033 | 98.39/33.88/27.76 |
| baseline / 4 / aligned / 1 | 57.57/72.63; 3.0; 1957 | 17.57/40.10; 2.0; 2633 | 6.95/12.11; 2.0; 2967 | 97.53/32.92/26.63 |
| baseline / 5 / random / 1 | 86.70/88.76; 5.0; 1262 | 23.13/35.14; 3.0; 2265 | 6.93/9.03; 2.0; 2662 | 98.26/32.68/22.97 |
| baseline / 5 / aligned / 1 | 86.14/87.95; 5.0; 1270 | 22.80/30.20; 3.0; 2426 | 6.89/9.03; 2.0; 2872 | 98.27/33.37/24.34 |
| patched / 3 / random / 1 | 31.75/33.28; 2.0; 2751 | 14.63/17.47; 1.5; 2752 | 6.75/17.35; 1.0; 2938 | 78.10/31.97/33.85 |
| patched / 4 / random / 1 | 32.02/34.43; 2.0; 3383 | 17.35/29.53; 1.0; 3699 | 11.20/17.85; 1.0; 3936 | 97.24/37.90/46.10 |
| patched / 5 / random / 1 | 33.17/36.19; 2.0; 3253 | 17.69/39.68; 1.0; 3794 | 11.17/18.11; 1.0; 4242 | 96.81/40.91/49.74 |
| patched / 6 / random / 1 | 35.77/38.13; 3.0; 3093 | 22.54/39.29; 2.0; 3932 | 9.56/17.64; 2.0; 4626 | 97.75/43.53/49.35 |
| patched / 8 / random / 1 | 37.89/40.16; 4.0; 2892 | 38.70/45.77; 4.0; 2881 | 13.19/20.34; 3.0; 4032 | 97.51/42.76/51.25 |
| patched / 8 / random / 2 | 37.41/39.80; 4.0; 2951 | 37.96/51.86; 4.0; 2939 | 12.52/20.29; 3.0; 4093 | 97.79/43.68/51.55 |
| patched / 8 / aligned / 1 | 38.37/40.90; 5.0; 2749 | 65.91/79.66; 7.0; 2035 | 8.22/17.06; 3.0; 3149 | 88.90/38.92/31.71 |
| patched / 9 / aligned / 1 | 40.35/43.61; 7.0; 2747 | 79.68/84.74; 9.0; 1377 | 10.06/20.62; 4.0; 2639 | 90.77/37.29/33.32 |
| patched / 10 / random / 1 | 39.47/41.52; 5.0; 2766 | 88.75/99.78; 10.0; 1222 | 11.42/19.75; 5.0; 2411 | 97.21/40.41/31.50 |
| patched / 12 / random / 1 | 40.42/43.10; 6.0; 2696 | 111.34/118.38; 12.0; 996 | 12.00/21.17; 6.0; 1976 | 97.07/37.96/28.35 |

Baseline: largest tested all-call passing random/seed-1 point is **4**; tested failing points: 5. Untested N values are not inferred to pass.

Patched: largest tested all-call passing random/seed-1 point is **8**; tested failing points: 10, 12. Untested N values are not inferred to pass.

Stage completion rates and queue growth separate the known startup queue from the overloaded stage. Queues are totals across sessions; `to talker` subtracts the documented 37-frame startup queue per session, while small positive counts can still be ordinary in-flight work.

| Variant / N / phase / seed | Frames/s/session (thinker/talker/codec) | Pending input→thinker | Pending thinker→talker above startup | Pending talker→codec |
| --- | --- | ---: | ---: | ---: |
| baseline / 3 / random / 1 | 12.50/12.50/12.50 | 0 | 1 | 1 |
| baseline / 4 / random / 1 | 12.50/12.50/12.50 | 3 | 1 | 1 |
| baseline / 4 / random / 2 | 12.50/12.50/12.50 | 4 | 0 | 0 |
| baseline / 4 / aligned / 1 | 12.50/12.47/12.47 | 4 | 16 | 0 |
| baseline / 5 / random / 1 | 11.47/11.47/11.47 | 628 | 2 | 0 |
| baseline / 5 / aligned / 1 | 11.55/11.55/11.55 | 605 | 4 | 0 |
| patched / 3 / random / 1 | 12.50/12.50/12.50 | 0 | 0 | 1 |
| patched / 4 / random / 1 | 12.50/12.50/12.50 | 0 | 2 | 0 |
| patched / 5 / random / 1 | 12.50/12.50/12.50 | 0 | 3 | 2 |
| patched / 6 / random / 1 | 12.50/12.50/12.50 | 0 | 5 | 1 |
| patched / 8 / random / 1 | 12.50/12.50/12.50 | 0 | 18 | 0 |
| patched / 8 / random / 2 | 12.50/12.50/12.50 | 0 | 24 | 1 |
| patched / 8 / aligned / 1 | 12.50/12.46/12.46 | 0 | 70 | 8 |
| patched / 9 / aligned / 1 | 12.50/11.84/11.84 | 0 | 694 | 0 |
| patched / 10 / random / 1 | 12.50/10.99/10.99 | 0 | 1740 | 4 |
| patched / 12 / random / 1 | 12.50/9.04/9.04 | 2 | 4832 | 0 |

At the first zero-pass patched point N=10, queue growth is concentrated at **thinker→talker (above startup)** (1740 frames). Thinker/talker/codec completion rates are 12.50/10.99/10.99 frames/s/session. This localizes the limiting service stage; the stage-0 profiling evidence does not determine the GPU/CPU/synchronization split inside the talker.

Workload caveat: the unchanged fdb_clips load generator pads exhausted clips with zeros; per-session padding fractions span 61.4–98.8% in these 120 s runs. Matched runs use identical files, offsets and phase schedules (see paired_input_checks in perf_summary.json). Capacity claims are limited to this workload and horizon.

### Offline reply-audio agreement

Whisper base.en runs locally on cuda after all performance and model-server activity stops. Its fixed greedy decoder processes independent 25 s chunks; all three reply sets use ceiling 5 and identical seeded input files, offsets and aligned phases. Lowercase word-edit distance preserves internal apostrophes. These WERs compare generated replies with one another, not with human ground truth; ASR errors and valid paraphrases can contribute.

| Session | Scalar1→scalar2 edits/ref words (WER) | Scalar1→batch edits/ref words (WER) | Scalar2→batch edits/ref words (WER) |
| --- | ---: | ---: | ---: |
| s00000 | 24/53 (45.28%) | 6/53 (11.32%) | 22/49 (44.90%) |
| s00001 | 0/18 (0.00%) | 0/18 (0.00%) | 0/18 (0.00%) |
| s00002 | 0/18 (0.00%) | 0/18 (0.00%) | 0/18 (0.00%) |
| s00003 | 0/73 (0.00%) | 1/73 (1.37%) | 1/73 (1.37%) |

scalar1_vs_scalar2: **24/162 word edits (14.81%)**.

scalar1_vs_batched: **7/162 word edits (4.32%)**.

scalar2_vs_batched: **23/158 word edits (14.56%)**.

The fresh matched ceiling-5 audio capture also compares all 1,700 text-token positions: scalar1→scalar2 differs at **50 (2.94%)**, scalar1→batched at **44 (2.59%)**, and scalar2→batched at **24 (1.41%)**. These are a new batched realization, distinct from the earlier 164-position difference.

The paired word disagreements are 14.81% for the scalar control versus 4.32%/14.56% for batched against the two references. This small fixed-input sample shows variation of the same order as scalar repetition; it does not certify identical spoken meaning. In s00000, all variants offer general help with system updates, with different wording.

**ASR negation caveat:** full-window Whisper renders s00003 as “I cannot check…” for scalar and “I can check…” for batched. The committed scalar2/batched text streams are bit-identical at all 425 positions and both decode to “I cannot check…”. A separate CPU-only Whisper check recognizes “I can’t…” on the first 8 s of the batched audio, but “I can…” on 12 s and 20 s crops. This is context-sensitive ASR/acoustic ambiguity with unchanged intended text; strict audio-level semantic parity is not established. The original full-window WER results are retained unchanged. See [semantic_negation_check.json](semantic_negation_check.json) and [semantic_committed_text.json](semantic_committed_text.json).

Full per-session transcripts and audio hashes: [semantic_transcripts.json](semantic_transcripts.json); decoding and comparisons: [semantic_summary.json](semantic_summary.json). Audio stays on the cluster.

### Coverage, limitations and cleanup

Coverage: patched actual rows 1–8 and all six matched random/seed-1 N=3/4/5 runs completed. The upward grid collected N=6/8/10/12; N=16 was skipped after N=12 confirmed the severe N=10 failure, following the predeclared one-point-beyond-severe-overload stop rule. Aligned knee/knee+1 and second-seed knee repeats completed for each variant. Random-phase N=9 was not tested; the largest tested random-phase passing point is a measured bound rather than an exhaustive integer knee.

Raw performance data is under `ccds-ai:~/fdb/capacity_runs/phase2/nemotron-bound/perf/{baseline,patched}/`; controls, offline tensors and reply audio are under `controls/`. Compact metrics are in [perf_summary.json](perf_summary.json). Native CUDA events were collected without adding synchronizations; their spans are not substituted for the baseline CUPTI kernel-busy attribution. The original profiling-patch calibration observed +2.56% at N=1, with restart variance. The batching variant adds one phase boundary pair, which was not independently recalibrated. Both new variants use the same collector code, with timers off during all capacity calls.

The single GPU job 74285 and CPU-only client job 74286 were cancelled; remaining owned jobs: 0. Original source hashes all match: **True**; opt-in module removed: **True**. [allocation_cleanup.json](allocation_cleanup.json) records teardown; no resubmission, commits or external publication occurred.

Allocation wall time was **119.88 min**, below the 180 min limit; 294 account audits observed at most **1 GPU** against the allowed maximum of three. Actual Slurm parameters and CPU topology are in [job_config.json](job_config.json), [cpu_isolation.json](cpu_isolation.json) and [resource_audit.json](resource_audit.json). Required coverage, numerical gates and cleanup checks passed in [verification.json](verification.json).

## Earlier token-only study (historical)

The original scalar-versus-batched run changed 164/1,700 committed token IDs (9.65%), all during real input. s00000 changed 24 positions, first at sequence 67; s00003 changed 140, first at 91; s00001 and s00002 matched exactly. The required token-only stop was respected at that point. The controls above supersede its interpretation as a correctness failure; they do not alter that original observation. An even earlier 1,700/1,700 match came from a guard that excluded all one-token rows tagged prefill and therefore made **zero batch calls**; that no-op result is invalid as batching validation.

The corrected [counterfactual.patch](counterfactual.patch) calls the existing `preprocess_batch(req_ids, model_intermediate_buffer, device)` once before scalar fusion for eligible one-token rows, regardless of the MRv2 prefill tag. Subsequent scalar calls reuse frames committed for the same source sequence. The genuine N=4 invocation audit covers source sequences 126–375, with 1,000 positions and zero violations:

| Actual rows | Audited steady steps | Batch calls/step | New entries/call | Subsequent scalar cache hits/step | Scalar recomputes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 246 | 1 | 1 | 1 | 0 |
| 3 | 246 | 1 | 3 | 3 | 0 |
| 4 | 4 | 1 | 4 | 4 | 0 |

All one-token appends in that audit were tagged prefill. Token logging uses CPU integers already obtained by the sampler; the audit adds no GPU reads. Native request IDs encode session IDs in base64, which the reducer decodes before matching client/session/source-sequence keys. There were no conflicting repeated records or missing real-input positions.

| Client | Input cache file | Starting frame offset | Phase offset |
| --- | --- | ---: | ---: |
| s00000 | `fdb_clips_7ef95be7ae10.npy` | 114 | 0 |
| s00001 | `fdb_clips_7f7349d06da2.npy` | 431 | 0 |
| s00002 | `fdb_clips_c8467bbd9c95.npy` | 609 | 0 |
| s00003 | `fdb_clips_01329db5a30b.npy` | 277 | 0 |

MRv2’s missing legacy generic hook was inspected directly. The coordinator’s history review attributes removal of the V1 caller to PR #10365 / commit `709dc427`; this cap copy has no Git metadata to independently replay that history. Details are in [THINKER_BOUND.md](THINKER_BOUND.md).

The counterfactual patch applies **on top of** [prof.patch](prof.patch), and is retained as a reversible experimental artifact. Evidence: [batch_audit_rewired.json](batch_audit_rewired.json), [token_parity_rewired.json](token_parity_rewired.json), [token_parity_detail.json](token_parity_detail.json). Earlier raw comparisons remain under `ccds-ai:~/fdb/capacity_runs/phase2/nemotron-bound/compare-tokens/` and `stretch-{scalar,batch-rewired}-n4/`.
