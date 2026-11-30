# Phase 2: controlled factor and capacity-knob experiments

Read `capacity/DESIGN.md` (definitions) and `capacity/serving/FEASIBILITY.md` (phase-1 results, protocol,
warm-up rule, paced-zero drain, CPU and GPU knobs) first. Everything here builds on them.

## Phase-1 facts this plan relies on

- Nemotron (3 stages, 80 ms frames): strict pass at N≤3, grey at N=4 (3 of 4 calls pass), collapse from N=5.
  The thinker step grows about 13 ms per added row (29 ms at N=1, 241 ms at N=16), so the work is not
  batch-amortised. Server cores 16→2 at N=4 raise thinker p50 from 57 to 78 ms. An MPS SM cap of 25% at N=5
  raises it only about 6%. At N=4, rows per thinker step have p50 = 3, not 4, so batches are fragmented.
- Haru (1 engine stage, 133⅓ ms frames): strict pass at N≤32, grey zone at N=40–52 with non-monotone pass
  counts (36/40, 23/44, 47/48, 2/52), collapse from N=56. Rows per step have p50 = 4 at N=32. Batch formation is
  unstable. Server cores 16→2 have a weak effect. A GPU neighbour at 25% duty drops N=48 from 47/48 to 1/48. MPS < 100%
  crashes Haru, so use the contender (`capacity/serving/gpu_contender.py`).
- Phase-1 calls all started simultaneously, with zero phase offsets and the same looped clip in every session.
  Phase 2 varies exactly those things.

## Hypotheses

- H1 (arrival alignment): at fixed N, frame-phase alignment and send jitter change how batches form (rows per step,
  steps per frame period). That changes the deadline-miss rate at the same N, and explains the grey zone.
- H2 (call age): at fixed N, older calls (longer context) raise step time, so capacity falls with call age. Test this
  with long calls and with a fresh call joining aged ones.
- H3 (stage attribution): CPU starvation and GPU contention leave different signatures (host wait from ws_recv to
  step start, versus step time, versus rows per step), and those signatures appear before deadline misses.
- H4 (model difference): Nemotron's knee is host-sensitive and Haru's is GPU-sensitive. Test both with the same two
  knobs: server cores and the GPU contender.

## Common run rules

- Same node for client and server, client on physically disjoint cores, all timestamps `time.monotonic_ns()`.
  The client p99 send lateness must stay below 2 ms, otherwise the run is invalid; rerun it once.
- One server per configuration, with `max_sessions` set to the largest N used on it. Warm it with the phase-1 rule
  (5-minute cap). Before each measured run, wait until no sessions are leased.
- Nemotron: `silence_continuation=false` throughout, then a paced-zero drain of at least 4 s. Haru: as in phase 1.
- Audio: unless a block says otherwise, `fdb_clips` with a different clip and a random start offset per session
  (seeded).
- Measured window: frames with t_sched in [10 s, end of real audio]. Pending frames are right-censored.
- Every run directory gets `run.json` with all factors, and an entry appended to the pool manifest
  `~/fdb/capacity_runs/phase2/<pool>/runs.csv` with columns `run_dir, model, block, N, phase, jitter, start, audio,
  duration_s, server_cores, contender_duty, seed, valid, note`. Run `summarize_run.py` with server trace and samplers
  right after each run. A run that fails is recorded with `valid=0` and a note, not dropped.
- Code ownership: runners own only `capacity/phase2/<model>/`. Do not edit `capacity/loadgen`, `capacity/analysis`
  or `capacity/serving`. If a change is needed there, ask the coordinator.

## Blocks (per model)

Knee sets: Nemotron K = {3, 4, 5}; Haru K = {40, 44, 48}. Knee point: Nemotron N* = 4, Haru N* = 44.

- **B1, arrival jitter and phase (GPU 1, one server at full cores, contender off):** N ∈ K × phase {aligned, random}
  × jitter {none, gauss:10, burst:10:200} × seed {1, 2}, 120 s each. That is 36 runs.
- **B2, call age and speaking fraction (GPU 1, same server, after B1):**
  (a) N*, 480 s, simultaneous start, `busy` audio;
  (b) N*, 480 s, simultaneous start, `mostly_silent` audio;
  (c) late join: N*−1 sessions start together, one fresh session joins at 300 s, run to 420 s;
  (d) control for (c): N* fresh sessions, 120 s (reuse a B1 aligned/none run if identical).
  Report step time and lag against session age.
- **B3, capacity knobs (GPU 2, a server restart per configuration):** configurations
  {cores 16, 4, 2, 1 with contender 0%} ∪ {contender 25%, 50% at 16 cores} ∪ {cores 2 + contender 25%}. That is 7
  configurations. For each one run N ∈ {N*−1, N*} with phase aligned and jitter none, 120 s, plus a repeat of N* (seed 2).
  Pin the contender to its own allocated host core and use the same calibration procedure as phase 1. For 1 core,
  pin the whole server tree to one core. Also record per-thread CPU (psutil, 200 ms) for the stage engine processes in
  every B3 run.
- **B4, Nemotron only, profiling (GPU 2, after B3, cap 45 min):** at N=1 and N=4 (warm, 60 s), record what the thinker
  engine-core process does in a step. Use `py-spy record` (you may pip-install py-spy into `~/fdb/capacity/venv`) and
  per-thread CPU. If cheap, also add CUDA-event GPU-busy time inside the step, or use the torch profiler for about 20 steps.
  Goal: explain the roughly 13 ms per added row. Is it per-session Python or CPU work (perception, audio encoding,
  per-request loops), GPU kernels that grow with rows, or synchronisation? Write `capacity/phase2/nemotron/PROFILE.md`.

Budget per model is about 4–5 GPU-hours, run as two GPUs in parallel. Account limit: 4 GPUs in total across both
runners, so each runner gets at most 2. Check `squeue -u $USER`.

## Analysis (separate worker; see its spec)

Features per 1 s window and per session; outcomes = deadline-miss, stall and lag-slope events. Questions:
Q1 what separates passing from failing calls at the same N; Q2 can count-only, age-projection, single-stage and
multi-stage predictors forecast misses H = 5/10/30 s ahead (leave-one-run-out); Q3 can stage signatures identify the
knob-induced cause; Q4 what N cap would each admission policy pick, and with how many failing calls.
