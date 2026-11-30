# Same-node integration smoke

N=2 completed for 60 seconds on node07 in Slurm allocation 73917, against the
Nemotron max_sessions=8 listener on port 8091. The client used logical CPUs
256-259, P=2; the server used 0-7,16-23. Both processes used the same node's
`time.monotonic_ns()` clock. These CPU sets are disjoint logical CPUs but share
physical cores through SMT; phase 2 needs physical-core isolation.

| Check | Result |
| --- | --- |
| Requested / admitted / started | 2 / 2 / 2 |
| Inputs | 750 per call, 1,500 total; absolute 80 ms schedule |
| Audio outputs | 745 and 746 packets |
| Non-silent outputs (RMS > -40 dBFS) | 211 and 46 packets |
| Saved output WAVs | PCM16 mono, 22,050 Hz; 59.60 and 59.68 seconds |
| Session errors / close codes | None / both 1000 |
| Send lateness p50 / p99 / max | 0.244 / 1.149 / 9.914 ms |
| Client health | Valid under p99 <=2 ms |
| Exact input-to-wire-audio matches | 0; matched_k remains blank |
| Ingress trace joins | 1,500; p50 0.106 ms, p99 1.503 ms, max 2.683 ms |
| Output egress joins | 1,491; p50 0.039 ms, p99 0.102 ms, max 0.142 ms |
| Summary / timeline | Generated, 63 timeline rows with server samplers and per-stage step aggregates |

Raw data and WAVs:
`ccds-ai:~/fdb/capacity_runs/loadgen-smoke-n2-r2/`.
Server trace/samplers:
`/export/home4/wspang/fdb/capacity_runs/phase1/nemo-n8-v2/`.
Compact local summaries:
`/home/ws/fdb_data/runs/capacity/real_smoke/n2/`.
The recorded run.json contains the exact runtime code hashes. This run precedes
the explicit session-close acknowledgement and partial-admission fixes below.

Wire audio is sparse and has no input index. Consequently, this successful
integration smoke does **not** certify model capacity: client-output lag,
deadline and frame-playout metrics are unavailable. Input ingress and individual
output egress are exact joins. The held server had no `frame_done` instrumentation,
so that smoke cannot validate the frame_done path. The parser was subsequently
validated against Task A’s separate live N=16 trace; see
[the live validation report](../analysis/LIVE_VALIDATION.md). The parser follows the final schema in the serving worker's
FEASIBILITY.md and reports stage-2 server completion lag separately from client
receive/audio lag.

An optional N=8 follow-up was **not a completed load run**: six sessions opened,
two received `resource_exhausted: limit=8`, and the old all-session barrier timed
out before audio was sent. The N=2 calls had only disconnected their sockets,
leaving two resume leases. Raw failure data is preserved at
`~/fdb/capacity_runs/loadgen-smoke-n8/`; local summaries are under
`/home/ws/fdb_data/runs/capacity/real_smoke/n8-admission-failure/`. This is an
admission lifecycle failure, not evidence of GPU capacity at N=8.

The final client now sends `session.close`, waits up to 5 seconds for
`session.closed`, and records acknowledgement failure. This happens on success
and error paths before socket teardown. Admission rejection records the code,
limit and monotonic time; admitted sessions continue even when other sessions
reject or the opening barrier expires. Requested/admitted/started counts appear
in the summary. An automated subprocess test verifies 2-of-4 admission,
continued frame sending, closure acknowledgement and immediate slot reuse.

The final preflight waits for exposed active/leased-session gauges to reach
zero and records `preflight_idle.json`. This deployment's `/metrics` has request
running/waiting gauges but **no session/lease gauge**, so auto mode reports
`unavailable` and required mode blocks. Zero running requests cannot prove idle
admission slots. For this deployment, start a fresh server per sweep point or
verify explicit close acknowledgements; following a plain disconnect, the
serving report documents 30 s grace plus up to 5 s reaper cadence.

An earlier N=2 attempt raced server teardown and recorded connection refusal;
that failure remains at `~/fdb/capacity_runs/loadgen-smoke-n2/`.

## Rerun

Code and both model caches are synced to `~/fdb/capacity/` on ccds-ai. The
cluster `~/fdb/omni-venv` contains numpy/websockets. Obtain the current stable
listener/allocation and inspect its actual CPU mask; do not reuse a finished
job ID or run alongside another study client.

```bash
rsync -az --exclude __pycache__ capacity/loadgen/ ccds-ai:~/fdb/capacity/loadgen/
rsync -az --exclude __pycache__ capacity/analysis/ ccds-ai:~/fdb/capacity/analysis/
ssh ccds-ai
export PATH=/cm/local/apps/slurm/24.11/bin:$PATH
export SLURM_CONF=/cm/shared/apps/slurm/etc/slurm/slurm.conf
squeue -u "$USER"
# Example for allocation 73917's CPU mask; substitute a currently owned allocation:
srun --jobid=73917 --overlap -w node07 --ntasks=1 --cpus-per-task=32 --cpu-bind=none bash -lc '
  ~/fdb/omni-venv/bin/python ~/fdb/capacity/loadgen/run_load.py \
    --url "ws://127.0.0.1:8091/v1/realtime?duplex=1&autostart=0" \
    --sessions 2 -P 2 --client-cpus 256-259 --duration 60 --model nemotron \
    --audio busy --cache ~/fdb/capacity/cache --phase random \
    --matching explicit --save-audio-sessions 2 --open-timeout 10 --drain 3 \
    --idle-check auto --output ~/fdb/capacity_runs/loadgen-smoke-n2-NEW
'
# Substitute the matching server run directory:
~/fdb/omni-venv/bin/python ~/fdb/capacity/analysis/summarize_run.py \
  ~/fdb/capacity_runs/loadgen-smoke-n2-NEW \
  --server-trace SERVER_RUN/trace --samplers SERVER_RUN
```

For Haru use `--model haru --cache ~/fdb/capacity/cache/haru --matching model`;
its native configuration is 24 kHz float32 input, 3,200 samples per frame, 24 kHz
PCM16 output, and a silent first append. No GPU jobs were submitted by Task B.
