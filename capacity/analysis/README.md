# Capacity analysis

```bash
python capacity/analysis/summarize_run.py RUN_DIR --server-trace TRACE_DIR --samplers SAMPLER_DIR
python capacity/analysis/capacity_curve.py SWEEP_DIR
pytest capacity -q
```

The summarizer accepts `--warmup-s` / `--warmup` (default 10 seconds from each session's first
scheduled frame) and optional `--steady-end` (session age in seconds). It writes
`summary.json`, `per_session.csv`, per-frame `lags.csv.gz`, and 1 s `timeline.csv`.
`--server-trace` and `--samplers` are optional; missing data stays blank.

Lag is output receive minus scheduled input time, independent of send lateness.
The floor is the 5th percentile of each session's steady-state lags. Deadline
misses are strictly `lag-floor > 80/160 ms`; an additional native-frame deadline
column uses the selected model’s exact frame period. Only non-drain sent frames whose `t_sched` falls in `[warmup, real_end_sched)`
enter capacity metrics. Deadline denominators contain only observed completions;
frames still pending when observation ends are reported separately as
`right_censored`, never as deadline misses. Lag percentiles
and fitted slopes use only observed matches, and missing coverage is reported
separately. Duplicated frame matches keep the first output. Ordered offline
playout starts at first output + 80/160/320 ms, advances the native sample-clock period per frame, and
shifts after each late arrival by that stall. The simulation includes warmup;
only stalls attributed to steady-state frame slots contribute to rates.
Missing terminal audio is censored for playout, so inspect missing counts along
with stalls. Rates are divided by steady session-time, not overall run time.

The capacity gate requires healthy sending (run-wide p99 <=2 ms), exact frame
matching, completed session records without errors, and observed steady output
for every session, with no right-censored frames. Censoring does not inflate
miss rates but prevents certification from incomplete data. It applies pooled D160 miss rate <1%, pooled B160 stalls <1
per session-minute, and maximum per-session lag slope <1 ms/s (a conservative
interpretation ensuring no individual backlog grows). Summary also reports
mean session slope. Custom ordinal proxies can produce plots but never pass this gate. Haru’s
measured one-packet-per-append rule is labeled `verified_model_ordinal` and is
accepted; Nemotron audio remains unmatched. With no wire frame attribution,
deadline and frame-playout metrics are null, not fabricated misses/stalls.
See the [matching rule and limitations](../loadgen/README.md#frame-matching-what-the-wire-can-prove).

With server trace records, exact `sid,seq` ingress matches produce ingress; outbound `sid,seq` or
`sid,server_event_seq` matches produce egress. Either component is retained
when the other endpoint cannot be matched. Steps need a `sid,seq` pair or parallel `sids,seqs` arrays for per-frame
host wait and stage service sums. Only steps between that frame's ingress and
egress are attributed. Request membership without frame sequences does not
prove a frame was processed; it is reported only in per-step aggregates. Stage
service is host-observed step wall duration; it is not CUDA kernel timing.
An interstage/postprocessing residual closes the wall-clock budget; overlapping
stages can make it negative. `decomposition.csv.gz` records the available
components and attribution quality; the summary states the fallback used.

Timeline columns include active calls, average age, steady lag p50/p99 and miss
rates, B160 stall counts/ms, speaking fraction, GPU util, CPU by role, KV blocks
or usage fraction, and per-stage step p50 and mean rows per step. Lag/miss/stall
bins use scheduled input time; speaking bins use received audio time, with a
session considered speaking if any received PCM is above -40 dBFS RMS in the
bin. This is an observed one-second activity fraction; delayed audio and missing
outputs limit its interpretation.

Samplers accept JSONL and CSV. A monotonic `ts`/`monotonic_ns` is preferred;
wall-ns records and nvidia-smi timestamp CSV map using the run's clock anchor.
Task A's `host.jsonl` nested process arrays and Prometheus text in
`metrics.jsonl` are supported. Explicit process roles are preferred; otherwise
the root process is API, a child named orchestrator is orchestrator, and other
children are engine (a documented heuristic). CPU sums per-process mean CPU%
in each second; 100% means one core. GPU values average per-device samples.
Prometheus `kv_cache_usage`/`gpu_cache_usage` series are kept as fractions, apart
from trace KV block counts. Run samplers on the same node and keep the initial
anchors. First psutil CPU samples initialize counters and should be omitted
from substantive CPU conclusions.

The sweep command finds immediate child run directories, reuses their existing
summaries or computes them, and writes `capacity.json`, `capacity_curve.csv` and
`capacity_curve.png` (matplotlib). Flags: only positional `SWEEP_DIR`; it never
interpolates untested N. Four panels show lag p99, D160 misses, B160 stalls, and
the median of each run's one-second stage step medians (labeled as such, not a
raw-step median). The largest tested passing N is reported. Red crosses mark
invalid runs. Use one consistent model/configuration/factor combination per
sweep; repetitions should be evaluated before claiming a robust capacity.

## Per-input server completion traces

`frame_done` uses the serving worker’s schema `{ev,stage,sid,seq,ts,pid,req_id,seq_mapping}`.
The exact join is `sid == sessions.sid_server`, `seq == frames.k`; this is only
valid for fresh single-epoch sessions with one native frame per append. No
renumbering or inference from sparse audio is performed. For Nemotron, stage 2
is codec completion; stages 0 and 1 measure earlier pipeline completions.
`summary.json.processing.stages[STAGE]` contains each stage’s per-session and
pooled `frame_done.ts - t_sched` statistics, 80/160/native deadline rates,
missing/right-censored completions, slopes and virtual completion stalls. The
latter simulate a hypothetical complete per-input stream; they are **not audio
playout stalls**. Pending completions are right-censored in lag percentiles and
are excluded from deadline numerators and denominators.

`frame_done_lags.csv.gz` records every joined input’s scheduled/completed time,
lag and window flag. Per-session and timeline CSVs gain clearly prefixed
processing columns. `passes_processing_criterion` applies the numerical study
thresholds to this server-completion stream, while the end-to-end
`passes_capacity` still requires client output attribution. Completion timestamps
omit egress and client receive latency; do not combine the two capacity domains.

`decomposition.csv.gz` retains exact ingress even if audio cannot match an input.
`output_egress.csv.gz` independently joins wire events on server event sequence,
providing exact per-output egress without inventing input-frame attribution.
`summary.json.admission` and pooled counts distinguish requested, admitted,
started and rejected calls. Rejected/unstarted calls have zero steady exposure;
a sweep point with rejections cannot certify capacity at requested N.

For the serving worker's feasibility-probe format, pass its server run directory
directly. If `client/smoke.json` exists and `run.json` does not, `import_smoke.py`
creates normalized files and analysis outputs under `RUN_DIR/analysis_loadgen/`
and automatically uses the source run's trace/samplers. Originals remain intact.

When completion traces exist, timeline `offered_frames_per_s` counts actual
client sends in each wall-time bin; `processed_frames_per_s` and `backlog` use
codec stage 2, or the available final stage for a mock. Per-stage columns retain
all stages. Backlog is cumulative appends minus completions, including warmup.
Summary processing metrics report both total completions and processed/offered
rates over the offered wall-time window. If no steady-input frame finishes,
lag slopes remain null. Supplementary completion-window slopes also require
in-window real input and arrivals in the steady session-time window; warmup
inputs and drain appends never enter capacity slope estimates. See
[LIVE_VALIDATION.md](LIVE_VALIDATION.md) for the N=16 real validation and results.

Final validation from the repository root:

```text
$ pytest capacity -q
....................                                                     [100%]
20 passed in 8.59s
```

The workstation used its existing Python environment plus locally cached
pytest/websockets/uvloop modules via PYTHONPATH; no dependency downloads were
needed. The suite includes actual client/mock subprocess runs for partial
admission, continued sending, close acknowledgements, idle checks and immediate
slot reuse, alongside sample-clock, matching, playout, decomposition, importer
and censored-backlog calculations.

Nemotron’s paced post-input zero appends are marked `is_drain=1`. Both the direct
client schema and imported serving-probe JSONL preserve that flag. Drain frames
and their completions are excluded from all capacity statistics, counts and
backlog; the real-end boundary comes from `real_end_sched` or the first marked
drain frame. Older files without a drain flag are treated as entirely real input.

`censored_frames.csv.gz` records each unobserved in-window real frame, its source
(client wire or server completion), stage, schedule and censoring timestamp.
`right_censored` appears per session and pooled; `missing` remains a compatibility
alias, and `deadline_denominator` is the observed sample count. When wire/input
attribution is unavailable, unobserved wire records do not prove server loss.

`stalls.csv` lists observed stalls for B=80/160/320 with source, stage, frame k,
scheduled input time, actual stall start/end timestamps, size in milliseconds,
actual session-relative `time_s` and originating `frame_age_s`. Window inclusion
uses the originating non-drain frame’s scheduled time; a late arrival can occur
after the real-input phase ends. Warmup arrivals initialize playout state but
warmup/drain stalls do not enter capacity rates. Server-completion virtual
stalls are explicitly distinguished from client audio playout stalls.
