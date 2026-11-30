# Live frame_done validation: Nemotron N=16

The parser was run against Task A's real N=16 trace, not a mock:

```bash
~/fdb/omni-venv/bin/python ~/fdb/capacity/analysis/summarize_run.py \
  ~/fdb/capacity_runs/phase1/nemo-n16-v2 \
  --server-trace ~/fdb/capacity_runs/phase1/nemo-n16-v2/trace \
  --samplers ~/fdb/capacity_runs/phase1/nemo-n16-v2
```

The serving probe uses a different client schema. `import_smoke.py` normalizes
its original frames, events, clock anchors, summary and reply WAVs into the
new `analysis_loadgen/` subdirectory, preserving the originals. No input index
is inferred from Nemotron audio. The importer records its own/source summary
hashes, labels unknown original CPU seconds and socket close codes as unknown,
and retains the measured input clocks. Derived summaries are in
`ccds-ai:~/fdb/capacity_runs/phase1/nemo-n16-v2/analysis_loadgen/`; compact local
copies are in `/home/ws/fdb_data/runs/capacity/live_frame_validation/n16/`.

All 16 calls were admitted and started, with 750 appends each (12,000 total).
Pooled client lateness p99 was 0.0841 ms (max 0.5990 ms). The exact join is
`frame_done.sid == sessions.sid_server`, `frame_done.seq == frames.k`, with
stage kept separate. These counts independently match Task A's
`frame_validation.json`; no duplicate stage/frame completion keys were found.

| Stage | Completions per call | Total completions | Offered frames/s | Processed frames/s | Pending frames at end | Max observed-completion lag slope ms/s |
| --- | --- | --- | --- | --- | --- | --- |
| 0 / thinker | 113 | 1,808 | 200.00 | 30.13 | 10,192 | 670.96 |
| 1 / talker | 76 | 1,216 | 200.00 | 20.27 | 10,784 | 671.09 |
| 2 / codec | 76 | 1,216 | 200.00 | 20.27 | 10,784 | 665.66 |

Rates are aggregate across calls, over the 60 s offered window. Backlog is
cumulative appends minus completed codec frames, including warmup, sampled at
the end of each one-second bin:

| Bin (seconds from first input) | Codec backlog |
| --- | --- |
| 0 | 208 |
| 10 | 2,096 |
| 20 | 3,440 |
| 30 | 4,992 |
| 40 | 6,992 |
| 50 | 8,992 |
| 59 | 10,784 |

The steady-window fitted backlog growth is 181.72 frames/s. These data show
severe processing collapse/stalling; they do not by themselves attribute its
cause to GPU, host scheduling, context growth or an engine failure. Consult the
server logs and stage/sampler timeline before making that attribution.

**Window distinction matters:** every completed input originated before input
age 10 s, so the design's steady-*input*-window lag percentile and slope are
unavailable (null), with 10,000 scheduled steady inputs still right-censored.
The table reports the supplementary `completion_window_max_session_lag_slope_ms_per_s`:
fit lag against completion wall time for completions arriving at session age
10–60 s. Codec lag grows about 666 ms per second over that observed segment.
This is explicitly a different estimator, not an invented steady-input slope.
The processing summary also contains completion-window lag p50/p99, and the
per-frame file retains scheduled and completed timestamps for independent
analysis. Missing completions are conservatively counted as misses; observed
lag percentiles never replace them with fabricated times.

`timeline.csv` has offered/processed frames per second, codec `backlog`, and
per-stage counts/backlog/lag. Wire end-to-end `passes_capacity` remains false
because Nemotron audio is sparse and has no input-frame index. Server completion
lag excludes egress and client receive time; virtual completion stalls are not
listener playout stalls. No processing-capacity criterion passes this run.
