# Nemotron B4: thinker step profiling

The four-row measurements reproduce **about 13.47 ms per added row**. Python stack observations identify per-request perception and synchronizing sampling/feedback as substantial paths outside the batched language-model replay. The experiment does **not** resolve how much of that increment is Python/CPU dispatch, GPU kernel execution, or GPU waiting.

## Measurements

Same node07 GPU `bf8918ac-9895-2d77-4c95-c4cc2f546724`, 16 server physical cores, ceiling 4, MPS 100%, contender duty 0 with its process/buffers present, physically separate client cores. Fresh calls ran for 60 seconds after throwaway warm-up; trace/CPU statistics below use ages 10–60 s. Both final profiled runs had exact admission, no session errors, healthy residual lateness and acknowledged closure.

| N | Capture | Thinker step p50/p95 ms | Rows p50/p95 | Main thinker thread mean CPU % | Largest other thread mean CPU % |
|---|---|---:|---:|---:|---:|
| 1 | Unprofiled control | 29.592/30.809 | 1/1 | 37.20 | 0.38 |
| 1 | Python-only profile | 31.144/31.823 | 1/1 | 38.80 | 0.42 |
| 4 | Unprofiled control | 56.671/71.248 | 3/4 | 97.90 | 0.90 |
| 4 | Python-only profile | 58.934/73.250 | 3/4 | 97.46 | 1.00 |

CPU uses 100% = one core, sampled per thread every 200 ms. The main thread is already close to one full core at N=4 despite 16 allocated server cores. This includes time spent inside native calls or spinning waits and is not a measurement of Python interpreter execution alone.

Conditioning on the actual thinker rows within each N=4 call set removes much of the aggregate-median row-mixture effect:

| Rows | Control steps | Control p50/p95 ms | Profiled steps | Profiled p50/p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 298 | 30.130/31.035 | 202 | 31.234/32.431 |
| 2 | 20 | 44.057/46.400 | 62 | 45.276/48.029 |
| 3 | 298 | 56.674/58.211 | 202 | 58.254/59.718 |
| 4 | 317 | 70.525/71.656 | 392 | 71.639/73.702 |

The endpoint slope `(row4 median − row1 median)/3` is 13.465 ms/row in the control and 13.468 ms/row with profiling. The profiled N=1 median is 5.2% above its control; the N=4 four-row median is 1.6% higher. This single pair includes restart/run variance, so those percentages are observed differences rather than an isolated overhead calibration. B1's five-row medians of 86.7–89.3 ms exceed the 80 ms input period, consistent with this near-linear cost becoming limiting near five calls.

## What was observed in the core

The usable recording ran `py-spy record --subprocesses --idle --nonblocking --rate 49 --format chrometrace` with the server launched as the profiler's child. No native C/C++ unwinding was used in this final capture. Its exporter reported 713,495 thread-samples and 3,645 extraction errors across startup, warm-up and all server processes; these are not independent engine-step counts.

Analysis uses central session ages 12–58 s. Chrome closing events sometimes carry the next subprocess PID, while thread identities recur across subprocesses. `profile_samples.py` reconstructs stacks from their explicit `process PID:` marker bursts instead of grouping closing events by PID. It recovered 2,086 N=1 and 1,623 N=4 main-thread snapshots, versus 2,254 nominal 49 Hz ticks in each 46-second window. Coalescing, extraction failures and reconstruction therefore limit coverage, especially at N=4. These omissions can bias the frequencies; use them to identify paths rather than estimate component runtimes. The following numbers are **qualitative frequencies among reconstructed step-containing snapshots**, not exclusive wall time or GPU occupancy; ancestor categories overlap.

| Enclosing path | N=1 step snapshots % | N=4 step snapshots % |
|---|---:|---:|
| Per-request preprocessing | 37.5 | 56.9 |
| `_duplex_stable_frames` perception | 36.6 | 55.9 |
| Perception `cache_aware_stream_step` | 33.8 | 51.6 |
| Nemotron custom sampler | 36.0 | 26.5 |
| CUDA graph replay | 12.5 | 6.6 |

There were 642 reconstructed step-containing snapshots at N=1 and 1,435 at N=4. The largest individual observed leaf was `NemotronVoiceChatThinkerForConditionalGeneration.sample`, line 595: 231/642 and 374/1435 snapshots, respectively. That line performs `function_tokens = functions.tolist()`, a host read of the function-token tensor after GPU work. Other recurring leaves include Conformer attention, convolution, layer normalization, padding and linear operators. Python-only samples cannot distinguish time doing native operator work from time waiting inside the same call.

The source supplies a concrete per-row path:

1. MRv2's `worker_v2/model_states/omni_model_state.py` loops over `preprocess_entries` and invokes `self.model.preprocess(...)` for each remaining request (around lines 899–905).
2. Nemotron's `preprocess` calls `_preprocess_duplex`, which calls `_duplex_stable_frame`.
3. `_duplex_stable_frame` invokes `_duplex_stable_frames([(session, duplex)], device)` (around lines 731–738): a single-entry perception call on this scalar route. Its preprocessor, Conformer cache-aware encoder, adapter, projection and state copies are therefore repeated per request. The model also defines a `preprocess_batch` hook; that is not the scalar call demonstrated by this route.
4. The custom sampler reads function decisions with `.tolist()` at line 595, then commits previous text tokens with `sampled[row_idx].item()` in its per-row loop around line 626. These host feedback points can synchronize preceding device work.

Together, the row-conditioned timing curve, saturated main host thread, observed perception stacks, and host-read sampling point support **serialized per-session perception/feedback work** as an explanation for poor batch amortization. A small replay sample fraction does not imply that backbone GPU kernels take only that fraction: asynchronous GPU work can be charged later at a host read. The evidence does not justify labeling the entire 13.5 ms as pure Python overhead or exclusive GPU compute. CUDA-event/profiler timing would be needed for that partition; it was not obtained in this bounded block.

## Collection failures and budget

- Direct N=1/N=4 attaches both exited with `Permission Denied: Try running again with elevated permissions...`. Their load measurements remain usable unprofiled controls.
- A child-launched native 100 Hz capture reported 60.52 seconds behind and was aborted before measured calls.
- A native 10 Hz attempt stopped advancing engine step traces during warm-up while thinker/talker processes were observed in `tracing-stop`; the interrupted subsequent N=1 load attempt is invalid. Native collection was excluded from timing attribution. Both aborted controllers used their alarm cleanup path; any “30 minute cap” exception text reflects the manual cleanup signal, not actual exhaustion of that limit.
- The final Python-only nonblocking method completed both requested call sets. All B4 collection attempts and their teardown ran from **16:49:23 to 17:27:22 UTC: 37.98 minutes**, below the 45-minute cap.

## Artifacts

All large artifacts remain on `ccds-ai:~/fdb/capacity_runs/phase2/nemotron-b4/`:

- `servers/profile-child-python/child-profile.chrome.json` — 826 MiB raw recording, retained on the cluster.
- `profile-child-python-n{1,4}/` — client data, exact step/completion traces, samplers, 200 ms thread CPU and per-run summaries.
- `profile-n{1,4}/` — unprofiled controls; `pyspy-n{1,4}.log` — attach denials.
- `servers/profile-child-pyspy/` and `servers/profile-child-pyspy-r10/` — preserved failed native methods; `profiling-retry.json` and `profiling-native10-failure.json` explain exclusions.
- `profile_summary.json` — process-marker reconstruction; `profile-child-python-metadata.json` — lifecycle/cleanup times. The earlier PID-grouped reduction is explicitly invalid and unused.

Compact local evidence is in [profile_summary.json](profile_summary.json), [all_metrics.json](all_metrics.json), and [profile_capture_metadata.json](profile_capture_metadata.json). `profile_summary.json` records SHA256 hashes of the inspected model and MRv2 source files. Only the requested experiment/helper files were edited; serving, loadgen and analysis sources were reused.
