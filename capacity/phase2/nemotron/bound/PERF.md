# Batched perception: performance study stopped at correctness gate

**The active batch-hook prototype is not text-token equivalent. No validated before/after speedup or capacity result is available.**

On one RTX PRO 6000 Blackwell Max-Q (node08, 2026-11-30), a fixed-input N=4 comparison changed **164 of 1,700 committed text-token IDs (9.65%)**. All differences occurred during the 1,500 real-input token positions (10.93%); all 200 drain positions matched. Inputs, source offsets, aligned frame phases and seed 42 were identical, and both runs had complete token coverage, exact admission, no session errors, acknowledged closure and client p99 send lateness below 1.3 ms. These are per-frame token-ID comparisons, not an assessment of semantic text similarity.

The coordinator required stopping performance collection if tokens differed materially. The patched rows 1–8 phase sweep and the matched 120 s capacity study were therefore **not run**. Raw timings incidentally recorded during correctness checking are not presented as a validated speedup.

## Headline table for an upstream issue

| Metric | Before: scalar perception | After: batch-hook prototype |
| --- | --- | --- |
| Max sessions/GPU meeting the requested same-day 120 s criteria | Not measured in the new matrix | Not measured; correctness gate failed |
| Thinker step p50 at 4 actual rows | **70.21 ms** | No validated result |
| Thinker step p50 slope, rows 1→4 | **13.54 ms/added row** | No validated result |
| GPU utilization at validated capacity | Not measured in the new matrix | Not measured |
| Fixed-input N=4 text-token agreement | Reference: 1,700 positions | **1,536/1,700 (90.35%)** |

The before step/slope figures come from the completed native timer study with session ceiling 5, random phase, no jitter and seed 42; see [THINKER_BOUND.md](THINKER_BOUND.md). They are not a new 120 s capacity result. Historical capacity results are not substituted for the requested same-day matched comparison.

## The hook genuinely ran

The final prototype calls the existing `preprocess_batch(req_ids, model_intermediate_buffer, device)` once before scalar fusion for eligible one-token rows. Its scalar `_duplex_stable_frame` route then reuses the frame committed for that `source_input_seq`. The audit records batch-call count, entries, new-frame entries and every subsequent scalar cache hit; it performs no extra GPU reads. All audited one-token rows were tagged as prefill by MRv2. This explains why the first prototype’s `not is_prefill` filter produced no batch calls.

| Actual rows/step | Audited steady steps | Batch calls/step | Entries/call | Scalar cache hits/step | Scalar frame recomputes |
| --- | --- | --- | --- | --- | --- |
| 1 | 246 | 1 | 1 | 1 | 0 |
| 3 | 246 | 1 | 3 | 3 | 0 |
| 4 | 4 | 1 | 4 | 4 | 0 |

The audited steady interval is source sequence 126–375 (the 10–30 s real-input window): 1,000 token positions across four sessions, with **zero audit violations**. Each step prepared N new frames in one batched call, followed by N scalar calls with zero new-frame entries. Public and private hooks were present; the runtime and cached batch flags were enabled. This verifies execution and cache reuse, independently of the failed output-equivalence result.

## Fixed-input token comparison

| Client | Compared positions | Different IDs | Difference % | First differing source sequence | Real-input differences | Drain differences |
| --- | --- | --- | --- | --- | --- | --- |
| s00000 | 425 | 24 | 5.65 | 67 | 24 | 0 |
| s00001 | 425 | 0 | 0.00 | — | 0 | 0 |
| s00002 | 425 | 0 | 0.00 | — | 0 | 0 |
| s00003 | 425 | 140 | 32.94 | 91 | 140 | 0 |

| Client | Input cache file | Starting frame offset | Phase offset |
| --- | --- | --- | --- |
| s00000 | `fdb_clips_7ef95be7ae10.npy` | 114 | 0 |
| s00001 | `fdb_clips_7f7349d06da2.npy` | 431 | 0 |
| s00002 | `fdb_clips_c8467bbd9c95.npy` | 609 | 0 |
| s00003 | `fdb_clips_01329db5a30b.npy` | 277 | 0 |

Both sides used 30 s real input plus 4 s paced-zero drain, four client processes, 16 server physical cores, 8 physically separate client cores, MPS 100% and the same GPU UUID `b1386899-3dde-35b6-2f35-050792e216b1`. Text tokens were logged as CPU integers already obtained by the existing sampler `.item()` calls; comparison required matching source-sequence keys and complete real-input coverage. Native request IDs use base64-encoded session IDs, so the reducer decodes them before joining to client sessions. There were no conflicting repeated token records or missing real-input positions.

Example: client s00000 first differs at source sequence 67, scalar token 7357 versus batched token 5449; client s00003 first differs at 91. The cause of the divergence remains unresolved: the test changes perception execution and the downstream batching pattern. The logged frame-reuse proof does not establish numerical or token equivalence.

## Requested performance matrix: skipped

| Requested work | Status |
| --- | --- |
| Patched native step/phase tables at actual rows 1–8 and before/after phase slopes | Skipped after failed token gate |
| Baseline 120 s N={3,4,5}, random phase, seed 1 | Not collected in the expanded study |
| Patched 120 s N={3,4,5,6,8,10,12,16}, stop one point beyond severe failure | Skipped after failed token gate |
| Aligned phase at knee/knee+1 and seed-2 knee repeat | Skipped; validated new knee unavailable |
| Per-run D160, B160, lag slope, per-stage steps/rows, codec fps, backlog, GPU and thread CPU | No expanded-study runs available |
| New bottleneck stage and first N crossing 80 ms | Not established for an output-equivalent fix |

The prepared single-GPU controller [run_perf_serial.py](run_perf_serial.py) gates on both token equivalence and the batch/reuse audit, then prioritizes patched phase coverage, matched N=3/4/5 capacity, upward patched points and finally alignment/seed repeats. It reuses the unchanged serving, warm-up, load-generation and DESIGN.md analysis tools. It was not launched after this failed gate. The brief unvalidated performance-server startups were cancelled and are excluded from all results.

## Revision history and cleanup

The initial counterfactual excluded one-token rows tagged prefill, so it made zero `preprocess_batch` calls. Its apparent 1,700/1,700 token match was a **no-op control**, not proof of batching, and was rejected by the invocation audit. The corrected version includes one-token appends regardless of that backend tag, audits one batched call and scalar reuse, and produced the material token differences above. The raw no-op patch, logs and rejected result remain on the cluster for traceability.

An extra GPU/client pair (74277/74278) was initially allocated for the requested parallel study and cancelled immediately after the revised one-GPU instruction. All subsequent validation used only 74262 with CPU client 74263. Those remaining jobs were cancelled after the failed gate; no renewal or further GPU job was submitted. Other sessions’ jobs were not stopped. Both experimental patches were reverted in the isolated cap copy, and all four modified original files match their pre-experiment SHA256 hashes.

Compact evidence: [token_parity_rewired.json](token_parity_rewired.json), [batch_audit_rewired.json](batch_audit_rewired.json), [token_parity_detail.json](token_parity_detail.json), [source_restoration.json](source_restoration.json), [resource_cleanup.json](resource_cleanup.json). The experimental [counterfactual.patch](counterfactual.patch) applies on top of [prof.patch](prof.patch); it is retained for diagnosis and is not an output-validated production fix.

Raw artifacts remain at `ccds-ai:~/fdb/capacity_runs/phase2/nemotron-bound/`, especially `compare-tokens/{scalar,batch-rewired}/`, `stretch-scalar-n4/`, `stretch-batch-rewired-n4/`, `rewired.log`, the audit/cleanup JSON files and the primary CUDA traces. No commits or external publication were made.
