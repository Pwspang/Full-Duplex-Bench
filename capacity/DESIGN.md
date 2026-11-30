# Frame-deadline capacity study: shared design

Research question: can signals from different stages (host/media handling vs GPU inference vs
load imbalance) predict that a full-duplex voice replica will miss frame deadlines, early enough
to choose the right action (scale host workers, add GPU, or route new calls elsewhere)?

First experiment: replay calls at real-time pace while varying concurrency (N), call age,
and arrival jitter. Measure host queueing, GPU service time, KV occupancy and playback stalls.
Find runs with similar N and utilisation but different deadline-miss rates. Then vary CPU and GPU
capacity separately to identify the cause.

## Testbeds (vLLM-Omni on ccds-ai, RTX PRO 6000 Blackwell 96 GB)

- **Nemotron VoiceChat 11B** (`nvidia/NVIDIA-NemotronLabs-VoiceChat-11B`). Three stages
  (thinker / EAR-TTS talker / codec), 80 ms frames. The shipped duplex deploy allows one session
  (`max_sessions: 1`, `max_num_seqs: 1`). Multi-session in one engine is to be tested; otherwise
  co-locate K single-session servers on one GPU under MPS.
- **PersonaPlex 7B** (if weights are obtainable). 80 ms frames; documented at 64 concurrent
  sessions per 141 GB GPU with `max_sessions` and `max_num_seqs` raised together.

## Clock rule

Client and server run on the **same compute node**, on disjoint CPU sets. Every timestamp
(client and server) is `time.monotonic_ns()`. These values are system-wide on Linux, so they
compare directly with no offset correction. Also record one `time.time_ns()` /
`time.monotonic_ns()` pair per process at start, so logs can be joined to wall-clock samplers.

## Per-frame definitions

For session `s` with start time `T_s` and phase offset `φ_s`, input frame `k` is
**scheduled** at `t_sched(s,k) = T_s + φ_s + k·80 ms`. The client sends it at `t_sent ≥ t_sched`
on an absolute clock. It never sleeps a fixed interval after each send.

- `send_lateness = t_sent − t_sched` is client health. Discard a run if p99 > 2 ms.
- Output for frame k is the server's per-frame output packet or event matched to input frame k.
  How that matching is done is model-specific and must be documented, e.g. one
  `response.output_audio.delta` or transcript delta per processed frame, or a server frame
  counter.
- `lag(s,k) = t_recv(out_k) − t_sched(s,k)`. Steady-state lag must not grow: lag slope
  > 1 ms per s of session time means throughput collapse (backlog builds without limit).
- **Playout and stall** (computed offline from arrivals): playback starts at
  `t_recv(out_0) + B`. Packet k is due at `start + k·80 ms`. A packet that arrives after its due
  time causes a stall of (arrival − due) ms, and the schedule then shifts by that amount.
  Report stalls per minute and stall ms per minute for B ∈ {80, 160, 320} ms.
- **Deadline miss** for frame k: `lag(s,k) − lag_floor(s) > D`, where `lag_floor(s)` is the
  session's 5th-percentile lag (pipeline depth) and D ∈ {80, 160} ms. Report the miss rate.
- **Capacity** of a configuration is the largest N such that, over the steady-state window
  (excluding the first 10 s of each session): deadline-miss rate (D = 160) < 1%, stalls
  (B = 160) < 1 per session-minute, and lag slope < 1 ms/s.

## Server trace schema (JSONL, one file per process, `$CAP_TRACE_DIR/<role>-<pid>.jsonl`)

Every record has `ts` (monotonic ns), `ev` and `pid`. Minimum events:

- `ws_recv`: `sid` (server session id), `seq` (append index within the session), `bytes`.
  Written when the API server receives an `input_audio_buffer.append`.
- `ws_send`: `sid`, `type` (event type), `seq` if known, `bytes`. Written for each outbound
  audio or transcript delta.
- `step`: `stage`, `t0`, `t1` (monotonic ns for engine step start and end), `rows` (sequences
  in the batch), `tokens` (scheduled tokens), `sids` or `req_ids` when cheap,
  `kv_used_blocks` / `kv_total_blocks` when cheap. Written for each engine step of each stage.
- Optional: orchestrator-level per-frame forward timestamps (`fwd`: `stage`, `sid`, `seq`).

Tracing is enabled only when `CAP_TRACE_DIR` is set. Writes are buffered and never block the
event loop for long.

## Client output schema (per run directory)

- `frames.csv`: `sid_client, sid_server, k, t_sched, t_sent, send_lateness_ns`.
- `outputs.csv`: `sid_client, k_out, t_recv, type, bytes, matched_k` (matched_k is the input
  frame this output is attributed to).
- `sessions.csv`: client and server session ids, start, end, phase offset, audio source,
  close code, errors.
- `client_health.json`: send-lateness percentiles, client CPU, number of processes.
- `run.json`: every factor value and seed, URL(s), git/code hashes.

## Samplers (wall-clock `time.time_ns()` plus a monotonic anchor)

- GPU: `nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm --format=csv -lms 100`.
- Host: per-process CPU % and thread count for every server process (API server, orchestrator,
  each stage engine core / worker) every 200 ms, via psutil. Also per-core utilisation of the
  server cpuset.
- vLLM `/metrics` scrape every 1 s (KV usage, running/waiting, per-stage counters).

## Factors (experiment matrix is set in phase 2)

- N: concurrent sessions per replica (or per GPU for co-located single-session servers).
- Call age: session start schedule. `simultaneous`, or `stagger:U` (uniform over U s) for a
  steady-state mix of ages. Session duration up to about 9 minutes.
- Arrival jitter: (a) frame phase across sessions, `aligned` (all `φ_s = 0`) or `random`
  (uniform in [0, 80) ms); (b) network send jitter per frame, none, gaussian σ = 10 ms
  (sends kept in order), or bursts (every ~10 s, hold 200 ms then flush).
- Audio content (affects speaking fraction): `busy` vs `mostly_silent` long recordings from
  `~/fdb_data/runs/long_session/inputs/`, and individual FDB-v3 clips.
- Capacity knobs: server CPU cores (taskset/cpuset inside the Slurm allocation, e.g. 2 / 4 / 8 / 16);
  GPU share (MPS `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`, e.g. 100 / 50 / 25).

## Layout

- `capacity/serving/`: launchers, deploy yamls, instrumentation patch, samplers (worker A).
- `capacity/loadgen/`: load generator, audio prep, mock server (worker B).
- `capacity/analysis/`: per-run summariser, capacity finder, decomposition (worker B).
- Raw run data goes under `~/fdb/capacity_runs/` on the cluster. Only summaries go to
  `~/fdb_data/runs/capacity/` on the workstation (workstation disk quota is tight).
