# Direct duplex capacity client

All study timestamps are `time.monotonic_ns()`. Client and server must share a Linux
compute node and use disjoint CPU sets. Follow [DESIGN.md](../DESIGN.md) and the
server worker's [feasibility report](../serving/FEASIBILITY.md) before real runs.
No LiveKit, turn commits, response.create, reconnection, or fixed post-send sleeps
are used. Teardown sends `session.close` and waits up to 5 seconds for `session.closed`
before closing the socket, including error paths, so disconnected sessions do not remain leased for resume. The session's first update opens the native duplex model.

Dependencies: Python >=3.10, numpy, scipy (audio prep), websockets >=12; optional
uvloop. Analysis also needs matplotlib, and tests need pytest. Install in your
existing study environment; runtime does not download anything. Linux `fork`
shares the pre-encoded audio copy-on-write between worker processes.

## Audio cache

```bash
python capacity/loadgen/prep_audio.py --output /tmp/capacity-cache --model nemotron --rate 16000
ssh ccds-ai 'mkdir -p ~/fdb/capacity/cache'
rsync -az /tmp/capacity-cache/ ccds-ai:~/fdb/capacity/cache/
```

The manifest includes content class, source path/hash, sample rate and frame
count. Each `.npy` is mono int16 with shape `(frames, frame_samples)`; padding is
silence. Integer and floating WAVs and multichannel averaging are supported;
polyphase resampling happens once at preparation. The client expands int16 to
float32 only when pre-encoding for a float32 model. Source audio is never looped:
each session selects a seeded random file and offset, plays to its end, then
sends silence for the remainder of its requested duration. The full local cache
has 102 files (two long recordings and 100 FDB clips); it was copied to
`ccds-ai:~/fdb/capacity/cache/` (Nemotron) and a 24 kHz/3,200-sample
Haru variant at `ccds-ai:~/fdb/capacity/cache/haru/`.

Prep flags: `--output` (required destination), `--data-root` (default
`/home/ws/fdb_data`), `--rate` (16000 Nemotron / 24000 Haru), `--model` (`nemotron` default,
`haru` selects its native frame width), `--frame-samples` (override width),
`--limit` (maximum files per content class, 0/all). Hidden `.DS_Store` entries
are ignored. Cache input rate must match the run; model labels do not change
wire configuration automatically. Nemotron uses 1,280 samples at 16 kHz (80 ms); Haru uses 3,200 samples
at 24 kHz (133⅓ ms). Preparation stores the exact frame sample count in the
manifest. Use `prep_audio.py --model haru --output HARU_CACHE` for Haru.

## Run

```bash
python capacity/loadgen/run_load.py \
  --url 'ws://127.0.0.1:8091/v1/realtime?duplex=1' \
  --sessions 64 -P 4 --client-cpus 8-11 --duration 60 \
  --audio busy --cache /path/to/cache --phase random \
  --session-config /path/to/session.json --output /path/to/new-run
python capacity/analysis/summarize_run.py /path/to/new-run \
  --server-trace /path/to/server/trace --samplers /path/to/server/run
```

The output directory must not exist. CPU numbers must belong to the Slurm step's
allowed cpuset, which can include high-numbered SMT threads. Read
`os.sched_getaffinity(0)` on the compute node; do not assume 0-31. A client using
SMT siblings of server CPUs has a disjoint logical cpuset but still shares
physical-core resources; record that limitation.

| Flag | Default / meaning |
| --- | --- |
| `--url` | Required one or more WebSocket URLs, space or comma separated; adds `autostart=0` |
| `--idle-check` | `auto`: before connecting, poll exposed active/leased session gauges until all report zero; `required` blocks if gauges are unavailable, `off` disables the check |
| `--idle-timeout` | 60 seconds per server; a known-busy timeout blocks launch |
| `--idle-endpoint` | Repeat HTTP metrics/health URLs; defaults to each server origin plus `/metrics` |
| `--idle-metric` | Repeat regex patterns selecting current-session gauges; cumulative counters are always excluded |
| `--routing` | `round-robin` or `least-sessions`; admission assignment balances planned active lifetimes, excluding expired sessions; failures do not cause reassignment |
| `--sessions` | Required number of calls |
| `-P`, `--processes` | 4; one asyncio loop per worker, capped at session count |
| `--start` | `simultaneous`, `stagger:U` (uniform 0..U seconds), or `poisson:RATE` (calls/second) |
| `--phase` | `random` (uniform over one native frame period) or `aligned` |
| `--send-jitter` | `none`, `gauss:SIGMA_MS` (negative draws clamped to zero), or `burst:PERIOD_S:HOLD_MS` (hold at each period start then flush); per-call sends retain order |
| `--duration` | 60 seconds per call, measured from frame epoch |
| `--audio` | `busy`, `mostly_silent`, `fdb_clips`; `synthetic` is silent mock-test input |
| `--cache` | Prepared cache directory, required except synthetic |
| `--seed` | 42; reproduces arrivals, phases, source and frame offsets, jitter |
| `--session-config` | JSON file containing a session object or session.update; overrides defaults; format/rate must agree with flags |
| `--playback-ack-ms` | Off; when set, simulate this initial buffer in ms and ACK completed audio playback via `playback.ack`, only if session capabilities advertise support |
| `--client-cpus` | Inherited affinity if omitted; comma/range list, partitioned among workers; parent pinned too |
| `--save-audio-sessions` | 0; write PCM16 WAV for the first K session indices |
| `--model` | `nemotron` default, `haru`, or `custom`; selects native input/output rates, frame width and matching policy |
| `--frame-samples` | Native default 1280 Nemotron / 3200 Haru; custom override supported (Haru verified matching requires 3200 at 24 kHz) |
| `--input-rate` | 16000 Hz Nemotron / 24000 Hz Haru |
| `--input-format` | `pcm_f32le` (Nemotron); `pcm16` also supported |
| `--output-rate` | 22050 Hz Nemotron / 24000 Hz Haru; used for WAV and PCM duration, must match model output |
| `--output-event` | `response.output_audio.delta`; select a different event only with a verified matching rule |
| `--matching` | `model` default: explicit indices for Nemotron, verified append ordinal for Haru; `explicit` requires markers; `ordinal` is an uncertified fallback for custom models and is rejected for sparse Nemotron |
| `--open-timeout` | 10 s; handshake timeout and common simultaneous start lead |
| `--drain-s` / `--drain` | Nemotron: paced zero-audio appends after the real-input phase, default 4 s / 50 frames; Haru/custom: receive-only drain, default 2 s |
| `--no-uvloop` | Use standard asyncio even if uvloop is installed |
| `--output` | Required new run directory |

All sockets connect before the global launch epoch. For simultaneous sessions,
opening updates occur together and frames start at a common future time after
the handshake barrier; rejections and barrier timeouts are recorded while admitted sessions continue.
Rejected sessions record the error code, advertised capacity limit and monotonic
rejection time. Reports distinguish requested, admitted and started N. For staggered
and Poisson calls, the session opens at its requested arrival; its frame epoch
is handshake completion. Actual start and planned start are recorded separately.
The frame schedule is `start + phase + floor(k*frame_samples*1e9/input_rate)`,
which keeps Haru’s fractional-nanosecond period exact over long runs. Haru’s
first append is silence at k=0; recorded audio starts at k=1. `t_sent` is captured
immediately before awaited `ws.send`; `t_send_done` also records send completion,
so socket backpressure is visible. This is a userspace send boundary, not a NIC
timestamp. Gaussian jitter is one-sided after clamping because early sends are
forbidden by the design. Intentional jitter contributes to raw send lateness
and may invalidate a run under the design's strict 2 ms client-health gate.

## Frame matching: what the wire can prove

Explicit matching accepts only `input_frame_index`, `input_seq`, or `matched_k`
on an event or its metadata. It does **not** treat `server_event_seq`, output
indices, or an arbitrary `seq` as an input index. The mock emits an explicit
input frame index on every output and matching `frame_done` trace records. Unmatched events remain in outputs and the
compact event log; their `matched_k` is blank.

For Nemotron, inspection of the native projection in
`engine/duplex/realtime_events.py` shows that an audio delta requires nonempty
audio; a transcript delta requires nonempty text OR audio. Text-only outputs
therefore produce transcripts without audio. Listening/initialization steps
also need not produce either. Neither event is guaranteed once per input frame.
`events_nv.jsonl` has 1,275 transcript vs 1,167 audio deltas, `events_fixed.jsonl`
has 1,264 vs 1,167, and A..F also have unequal counts. The first audio in NV
arrives at 3.128 s; the first transcript is at 2.368 s. None of those output
events contains an input-specific frame index. Response/item/epoch counters and
`server_event_seq` cannot repair this mismatch.

For a custom model, `--matching ordinal` can record an uncertified ordered
packet proxy. Nemotron prohibits this fallback and leaves `matched_k` blank. A fixed startup offset is absorbed by lag_floor,
but skipped audio steps or split/coalesced packets create a changing index
error of `80 ms * (true input index - output ordinal)`; the wire alone places
no finite bound on it. The NV transcript/audio count difference is 108 units
(8.64 seconds at 80 ms), illustrating why the channels are not interchangeable;
that is not a measured input/audio error bound. Custom ordinal proxy lags/slopes and playout **cannot certify capacity**.
For Haru, the measured one-output-per-append rule allows `--matching model`
to use append ordinal with quality `verified_model_ordinal`, at its native
133⅓ ms period (including the first silent initialization append). Phase 2 needs an
explicit processed-input marker on every frame or an independently verified
server input/output mapping. Keep the serving worker's live confirmation with
the run.

## Output files

- `run.json`: all flags, URLs, effective configuration, seed, source code hashes,
  git HEAD, wall/monotonic anchor. Configuration/code must be saved with every run.
- `frames.csv.gz`: design columns `sid_client,sid_server,k,t_sched,t_sent,send_lateness_ns`
  plus `t_send_done` and `is_drain` (0 for real-prefix frames, 1 for paced drain appends).
- `outputs.csv.gz`: design columns `sid_client,k_out,t_recv,type,bytes,matched_k`
  plus matching quality, non-silent PCM flag, audio duration, response ID and server event sequence. Only
  the selected output event is in this table (avoids double counting channels).
- `sessions.csv.gz`: IDs, actual start/end, phase, source and offset, close code,
  JSON errors, planned start, admission status/code/limit/time, barrier timeout, close acknowledgement. Errors in one session do not cancel the others.
- `preflight_idle.json`: each endpoint’s gauge values, wait duration and
  status. If the server exposes no session gauges, auto mode records
  `unavailable`; it never claims idle from GPU utilization or a generic healthy
  response. Use required mode plus appropriate metrics for a strict sweep gate.
- `client_health.json`: lateness p50/p99/max in ms, CPU seconds, CPU% (100 = one
  core), process count and exit codes, worker affinity and monotonic/wall anchors.
  CPU covers worker lifetime including setup/drain, excludes the parent and
  pre-encoding. `cpu_percent_active_estimate` uses active sending exposure and
  therefore includes setup CPU in the numerator; it is a conservative estimate.
- `worker-NNN/events.jsonl.gz`: **all** received event types, timestamp, wire
  bytes, server sequence/metadata fields, and error details, without deltas or
  audio payloads. Worker CSV shards remain as recovery artifacts.
- `audio-sNNNNN.wav`: optional listening outputs; PCM16 at output rate.

## Mock

```bash
python capacity/loadgen/mock_server.py --cpus 16-23 --port 8765 \
  --a-ms 2 --b-ms 1.3 --c-ms 0 --trace /tmp/mock-trace
python capacity/loadgen/run_load.py --url ws://127.0.0.1:8765/v1/realtime \
  --sessions 64 -P 4 --client-cpus 0-3 --duration 30 --audio synthetic \
  --open-timeout 3 --output /tmp/mock-n64
```

The GPU simulator takes at most one queued frame per session per batch. It
sleeps for `a_ms + b_ms*rows + c_ms*sum(context_frames)` while API input can
continue queueing, then emits one indexed output per row. It is a queueing
simulator, not a performance model calibrated to Nemotron. `--cpu-us` adds
busy-loop API time per append. Other flags: `--max-sessions` (0/unlimited, useful for rejection testing),
`--frame-ms` (80, set 133.333333333333 for Haru mock tests), `--host` (127.0.0.1), `--port` (8765),
`--cpus` (inherit), `--trace` (off), `--output-rate` (22050), `--speaking` (emit
non-silent constant test samples; default silence). a/b/c defaults are 2/1/0.

Demo artifacts: `/home/ws/fdb_data/runs/capacity/mock_demo/capacity_curve.png`,
CSV and per-run summaries. N=16/32 pass; N=64/96 fail, largest tested passing
N=32. The theoretical full-batch service crossing for this configuration is
about `(80-2)/1.3 = 60` sessions. The sweep does not narrow the 32..64 interval.
[OVERHEAD.md](OVERHEAD.md) records the 60 s client self-overhead study.

The real same-node integration results and exact rerun commands are in
[REAL_SMOKE.md](REAL_SMOKE.md). Server-side per-input `frame_done` lag is
reported separately from wire/audio lag; see the analysis README.

The measured server exposes request gauges but no session/lease gauges.
`--idle-check required` therefore blocks on that deployment; use a fresh
replica per sweep point or verified close acknowledgements, as explained in
the serving feasibility report. Never substitute request-running=0 for an
empty session lease pool.

For Nemotron, opening configuration forces `extra_body.auto_response=true` and
`silence_continuation=false`, including when a session-config file specifies
otherwise. Synthetic continuation remains disabled for the entire session.
After the `--duration` real-input phase, the client sends pre-encoded zero-audio
appends on the same absolute 80 ms clock for `--drain-s` (default 4 s, 50 frames),
then closes explicitly and waits for acknowledgement. Drain sends keep the same
session append index k and are marked `is_drain=1`; injected jitter applies only
to the real-input phase. A fractional drain period rounds up to whole frames.
`run.json` records `drain_s`, `drain_frames` and `effective_drain_s`, while
`sessions.csv` records `real_end_sched`. Haru keeps its receive-only drain.
Analysis excludes marked drain frames from lag, misses, stalls and slope, and
joins completion counters only to the non-drain input prefix.
