# Phase-1 serving feasibility

<!-- capacity-summary -->
Nemotron: native batching admitted 16 calls/GPU; strict all-session pass through the largest tested N=3; Haru: native batching admitted 64 calls/GPU; strict all-session pass through the largest tested N=32. These are 60-second bounds, with a three-second baseline latency artifact in Nemotron.
<!-- /capacity-summary -->

## Wire protocol for the study client

Run clients on the compute node on disjoint allocated cores. Use `time.monotonic_ns()` throughout and record a wall/monotonic anchor.

- URL: `ws://127.0.0.1:8091/v1/realtime?duplex=1&autostart=0` (alias `/v1/duplex`); no token needed on this loopback test server.
- Start with `{"type":"session.update","session":{"model":"nvidia/NVIDIA-NemotronLabs-VoiceChat-11B","input_audio_format":"pcm_f32le","output_audio_format":"pcm16","sample_rate_hz":16000,"audio":{"input":{"sample_rate_hz":16000},"output":{"sample_rate_hz":22050}},"modalities":["audio","text"],"instructions":"You are a helpful conversational assistant.","turn_detection":null,"extra_body":{"auto_response":true,"silence_continuation":false}}}`. Wait for `session.created` and read `session.id` as sid_server. `autostart=0` is important when a `model` query parameter is also supplied: it prevents the server from opening an unconfigured default session before reading session.update. The official DuplexClient adds `duplex=1`, the URL-encoded model query, and `autostart=0` automatically.
- Nemotron append: `{"type":"input_audio_buffer.append","audio":"<base64>","format":"pcm_f32le","sample_rate_hz":16000,"duration_ms":80,"audio_end_ms":80*(k+1)}`. One mono little-endian float32 frame = 1,280 samples = 5,120 decoded bytes. No commit or response.create.
- Nemotron output audio uses `response.output_audio.delta`, base64 `delta`, PCM16 mono at 22,050 Hz, 1,764 samples / 3,528 bytes per decoded 80 ms frame in the measured profile. **Correction to the initial sparse-wire inference:** 283 packets for 750 appends alone did not establish dropped/suppressed audio frames. The new N=16 completion trace shows an ordered pipeline prefix: each session received 750 appends, completed 113 thinker frames and 76 talker/codec frames, and sent exactly 76 audio packets, with no gaps or duplicates. All wire packet ordinals matched codec completion ordinals causally. Unfinished frames are pending/right-censored, not missing indices. Use the server `frame_done` join below as the authoritative per-input mapping; only use wire ordinal j→append j when this fresh-session one-frame/chunk contract has been validated. Transcript/listen deltas are not one-per-frame, and `server_event_seq` counts all server events.

- Haru uses model `higurashi-ai/Haru-4B`, 24,000 Hz float32 input, 3,200 samples/frame (133⅓ ms), PCM16 output at 24,000 Hz in `response.output_audio.delta`: 3,200 samples / 6,400 decoded bytes per frame. Use the same session.update/append shape with the Haru model name and 24 kHz rates; no reference audio override was supplied. The recipe says the first append initializes the session and its audio is ignored; send silence first. Measured N=2 returned exactly 450 audio packets/session for 450 appends/session. Packet ordinal j matches append ordinal j (both zero-based); internal model frame numbering differs from append numbering, so keep the study matched_k in append coordinates. Treat this model's deadline as 133⅓ ms, and separately report the requested 80 ms crossing.

**Required for exact counters under jitter:** keep `extra_body.silence_continuation=false` throughout. After 60 seconds of real audio, append **50 zero-audio frames on the same absolute 80 ms clock** (four seconds), with ordinary consecutive k and server receive indices, then close explicitly. Log these as drain appends (`is_drain=true` in this probe); they are excluded from capacity by their input schedule age ≥60 s, but their output work flushes earlier real frames. Remaining real frames are right-censored. Haru is input-clocked and uses a three-second wait after real input instead.

The earlier synthetic-tail toggle is **not a reliable drain**: a low-N call returned only six additional codec frames after real input ended, leaving 31 of 750 real frames pending. At N=1 the first tail packet arrived at age 60.217 s after a 242 ms gap; the next five had ~80 ms gaps, then output stopped. Their ~160 ms extra lag created an artificial 6/594=1.0101% D160 miss rate. The server continuation scheduler adds a jitter margin when anchoring its first synthetic append; its subsequent stop condition was not isolated. Earlier strict points using this tail are summarized with output-age censoring at 60 s, as directed by the coordinator; they are not rerun. New client processes use paced logged zero appends.

## Nemotron server-side frame matching (validated at N=16)

The extended trace emits `{ev:"frame_done",stage:"0"|"1"|"2",sid,seq,ts,pid,req_id,seq_mapping}`. `seq` is the zero-based input append index for a fresh, unreconnected, single-epoch session with exactly one 80 ms frame per append. Join `frame_done.sid` to `sessions.csv.sid_server` and `frame_done.seq` to `frames.csv.k`; server-side frame lag is `frame_done(stage=2).ts - frames.t_sched`. An input without a completion before teardown remains pending/right-censored; never renumber it or invent a completion.

- Thinker: count newly sampled output tokens from successful EngineCore steps, excluding intermediate prefill and dummy steps. One sampled token is one consumed input frame; this is an ordered per-request completion counter starting at 0.
- Native talker: only live `pending_step` generations count, excluding speaker prefill and KV replay. Sequence is `pending_step - logical_prompt_len`; duplex logical_prompt_len is the one anchor PAD, so the first live timeline step 1 is append 0.
- Codec: count actual newly decoded PCM frames, including all-zero frames, after prompt trimming and before any wire filtering. Sequence is an ordered per-codec-request completion counter starting at 0. Multi-frame chunks produce one event per 1,764 samples, with a shared engine completion timestamp.

Live validation at N=16 found contiguous zero-based completion prefixes for all 16 sessions, no duplicates, and no missing/negative causal edges for input receive → thinker → talker → codec. Each session had 750 received frames, thinker prefix 0–112, and talker/codec prefixes 0–75 before teardown; every codec completion corresponded to one 3,528-byte wire audio packet. Raw `frame_validation.json` and `wire_validation.json` are in `~/fdb/capacity_runs/phase1/nemo-n16-v2/`.

Model hooks queue completion identities; the synchronous UniProc engine flushes them with its completed-step `t1`, after GPU model work has completed. No extra CUDA synchronization is introduced. This mapping applies to the measured native Nemotron duplex profile (one 1,280-sample frame per append, codec_chunk_frames=1, synchronous stages, fresh epoch, no resume/retry). Request resource IDs contain the server session ID; the existing decoder recovers it. Do not reuse these counters for chunked appends, epoch resets or alternate talkers without revalidation.

## Admission leases and metrics

A plain socket disconnect retains its slot for `disconnect_grace_s=30` (plus the 5 s reaper cadence). Explicitly send `session.close` and wait for `session.closed`; the official DuplexClient context manager does this. Final warm sweeps reuse one server with a fixed ceiling, explicitly close every session, and wait over 35 s whenever closure is unacknowledged. Earlier cold exploratory trials started a fresh server for each point. The temporary integration listener was reused only after the coordinator confirmed Task B finished; our following eight-session barrier verified all eight slots were admitted.

The measured `/metrics` endpoint exposes `vllm_omni:num_requests_running`, `vllm_omni:num_requests_waiting`, and per-stage vLLM gauges, but **no active/reserved-session or leased-slot gauge** (no metric with “session” in its name was present). Running requests are not the same as reserved sessions: zero running requests does not prove admission slots are free. Use explicit closure acknowledgements, a fresh replica, or wait over 35 s after disconnect, rather than treating the running-request gauge as an admission gauge. Task B observed 6/8 admission when two prior sessions remained leased; this is admission lifecycle behavior, not an engine memory limit.

## Early CPU topology limitation and final correction

Early cold trials requested 32 Slurm logical CPUs. On these SMT nodes the allocation masks contain 16 physical cores plus their sibling threads: node07 server `0-7,16-23`, clients `256-263,272-279`. Thus server/client Linux CPU sets are disjoint, as required by the clock rule, but share physical cores through SMT. Client send-lateness checks remain mandatory; those early exploratory snapshots do not establish isolation from client SMT contention. The final warm sweeps use CPU-only Slurm allocations on the same node, selecting one logical CPU per physical core, fully disjoint from server physical cores. The delivered job template requests 160 logical CPUs and selects distinct physical cores for future server/client runs. CPU-count comparisons below refer to pinned server logical CPUs (one per server physical core).

## Access checks

PersonaPlex `hf_hub_download('nvidia/personaplex-7b-v1','config.json')` on the cluster returned `huggingface_hub.errors.GatedRepoError: 401 Client Error`, `Cannot access gated repo ... Access to model nvidia/personaplex-7b-v1 is restricted`. No credentials were requested or created. Haru config and all seven repository files downloaded successfully to `~/fdb/capacity_runs/phase1/models/Haru-4B`.

## Priority: is Nemotron real time at N=1 and N=2?

Fresh 120-second calls show that Nemotron **can sustain real time at N=1 and N=2 after transient cold work** on this RTX PRO 6000. Earlier 60-second counts alone conflated a delayed cold step with sustained overload. Raw runs are `nemo-priority-n1` (node07) and `nemo-priority-n2-node08` (node08), both MPS 100%, server 16 logical CPUs, fresh replicas/sessions, 12.5 appends/s/session, and p99 send lateness <0.58 ms.

- N=1: thinker frame 113's step lasted **45,041.48 ms**, from session age 9.04 to 54.08 s. It then processed about 34 frames/s to catch up. During ages 90–120 s, every stage completed exactly **12.5 frames/s**, while the append-minus-codec backlog stayed **37 frames**, rather than growing. The cold run itself violates capacity deadlines; the late stable window establishes that the hardware can sustain one session once the delayed work is finished.
- N=2: no comparable 45-second step occurred (largest thinker step 98.27 ms). During ages 90–120 s, every stage completed **12.4–12.5 frames/s/session**, with a stable **37–38 frame** backlog. Codec lag slopes over input ages ≥10 s were **+0.023 and −0.054 ms/s**, below the 1 ms/s collapse threshold.
- Step p50/p95 ms, ages 10–120: N=1 thinker **29.40/31.33**, talker **11.46/12.38**, codec **15.47/16.36**, median rows 1 throughout. N=2 thinker **30.77/32.29**, talker **11.90/13.74**, codec **7.11/16.67**, median rows 1 throughout (phase/interleaving prevents full batching here).
- Engine-step wall intervals overlap across stages: **21.8%** of the 10–120 s window at N=1, **37.3%** at N=2. Thus async-chunk work is pipelined across frames; these are overlapping host engine intervals, not a claim of simultaneous GPU kernel execution. The same-frame stage timestamps include queue/pipeline depth, so adding three median step durations does not predict end-to-end lag.
- Logs verify **PIECEWISE CUDA graphs actually captured** for thinker and native talker; MRv2 explicitly excludes FULL graphs for Omni models. Codec is eager by configuration. The delayed step has concrete CUDA-driver JIT cache evidence: a **32,956,327-byte** file `~/.nv/ComputeCache/0/d/e20ee46144e97c`, containing FlashAttention split-KV kernel symbols/PTX, was written at **12:35:19.719902 UTC**, about **34 ms before** the 45-second step returned. No Triton cache JSON was written during that interval. A subsequent fresh-process/session N=1 run (`nemo-n1-stackdiag`) had worst thinker step **89.36 ms**, stable 12.5 frames/s, and late lag slope **0.0029 ms/s**. The persistent warm server then ran a throwaway call followed by a second fresh N=1 call (`warm-nemo-phys-n1`): worst thinker/talker/codec steps were **41.66/39.86/8.72 ms**, with no 45-second recurrence. Thus the cost is not mandatory per new session; occurrence varies between fresh server processes. This strongly identifies a cold FlashAttention/CUDA module specialization/cache cost; no kernel cache was deleted or modified to force a repeat. Startup's two silent frames do not cover the frame-113 boundary.
- The later trace-off N=1 throwaway warm-up also hit a **45,591.83 ms** thinker step even with the persistent CUDA cache already populated. Its following fresh measured call had worst thinker **41.14 ms**, talker **28.49 ms** and codec **8.66 ms**. The writer is therefore not the source of the cold stall, and a populated driver cache does not guarantee its absence after restart. The exact module/cache-key condition for recurrence remains unresolved; every replica must pass the full throwaway warm-up.
- No-MPS structural probe: on the exclusive-process GPU, the first owned CUDA process allocated successfully and its second owned child failed with `torch.AcceleratorError: CUDA error: CUDA-capable device(s) is/are busy or unavailable`, driver `CUDA_ERROR_DEVICE_UNAVAILABLE` (46). Nemotron requires three stage PIDs, so a full no-MPS serving comparison cannot run in this compute mode. No compute-mode change was attempted. Raw log: `no-mps-probe.log`.

### Where the 37-frame backlog sits

The thinker keeps up with input after catch-up; the **37 frames are between thinker and talker**, while codec follows talker within about one small step. In the traced N=1 run, the first **37 talker scheduler steps each schedule exactly one token**, at ages 0.04, 0.113, …, 2.912 s, with no acoustic completion. Native talker state uses `init_len=37` speaker-prefill positions and starts live timeline step 1 only after those positions. The first talker/codec completion for input 0 appears at ~3.005/~3.012 s. Thereafter one new thinker frame drips one new talker position, so the talker remains 37 input frames behind at a 12.5 Hz arrival rate. These are **queued/undrained startup-prefill positions, not a documented acoustic lookahead** and not appends waiting for thinker execution. Silence continuations after mic input ends can drain the queued prefix.

The profile comments intend the 37-position speaker prompt to prefill in a chunk (`talker_init_len` and `async_chunk_prewarm_prompt_len` both 37), but the measured native MRv2 path schedules it one position per drip. This is an implementation latency artifact of this build; it was not changed during the capacity measurements. Warm N=1 measured codec lag p50/p99 **3011.37/3014.46 ms** (`warm-nemo-phys-n1`). End-to-end lag includes the ~2.96 s queue floor plus model/transport work. DESIGN's per-session lag floor subtracts this fixed depth for excess-lag deadlines; it must still be reported as baseline latency. Fixing the first native downstream placeholder/prefill accounting is a separate follow-up, not a measured optimization here. **At sustainable low N, every response is heard about three seconds late because of this offset**, so good excess-lag capacity does not imply good conversational interactivity.

Per-session 10-second processed-rate and backlog series are recorded in each run's `frame_rates.json`. Counts after the final client append may include server silence continuations; do not join sequence indices beyond the client's sent-frame range. The final strict-protocol matrix below supersedes exploratory counts for capacity interpretation.

## Measurements
Hardware: RTX PRO 6000 Blackwell **Max-Q Workstation Edition**, 97,887 MiB reported device memory, 188 visible SMs at MPS 100%. Nemotron ran on node07 GPU UUID `23e34029-4dde-79d6-64c5-9edee8296fdd`; Haru baseline/CPU trials used node08 `63d33329-85fa-bbd2-6be9-185c4267833a`, and replacement-allocation MPS/overhead/contender trials used node08 `d5631308-81f2-06f5-c32a-b83394d5178f`. GPU-share comparisons use a new 100% baseline on the same replacement device. Software: Python 3.12.3, vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.22.2, numpy 2.3.5, psutil 7.2.2. All source modifications are confined to the isolated cap copy.

The final warm runs use simultaneous aligned starts (zero phase offsets), the same looped FDB-v3 ecommerce input clip in each session, and a fixed configured ceiling (Nemotron 16, Haru 64), use fresh calls at each active N, send real FDB-v3 audio for 60 seconds, and compute stage/cadence statistics over ages 10–60 seconds. Each step percentile counts engine steps equally; it is not weighted by batch rows. Cadence columns give the **range of per-session percentiles**, not a pooled packet percentile. Per-call aggregates, errors, client health, rows and memory are in [results.json](results.json); raw traces/audio and complete stall-event lists remain on the cluster. The repository summary retains all low-N stall events and only the largest five when an overloaded call has more than ten events.

Warm-ups are discarded N=1 and target-N calls. N=1 requires 30 consecutive seconds without a step over 200 ms; target N requires 30 seconds without an isolated step over max(200 ms, twice its stage median). Every attempt is bounded to five minutes and logs duration, worst/median times, cap hits and closure acknowledgements in `phases.json`, `phase.json` and `run.json`. An intrinsic N=16 median over 200 ms is recorded rather than mistaken for compilation. Clients use separate CPU-only allocations on the same node and one thread per distinct physical core; all final scaling calls must have worst-session p99 send lateness below 2 ms.

### Concurrency and scope

Nemotron: largest tested admission is **16 concurrent sessions on one GPU in one batched engine**; largest tested N passing all three criteria in every session is **3**. Higher generated profiles are candidates, not evidence of support or a memory limit.

Haru: largest tested admission is **64 concurrent sessions on one GPU in one batched engine**; largest tested N passing all three criteria in every session is **32**. Higher generated profiles are candidates, not evidence of support or a memory limit.

PersonaPlex is unavailable with the existing credential environment (401 gated repository). Haru is the second testbed. No co-located single-session fallback was needed: native engine multi-session serving worked. Nemotron N=32 was intentionally interrupted during the earlier diagnostic phase; `nemo-n32-v2/failure.txt` records launcher exit 143, not a model admission limit. N=24/32+ was omitted from final measurements by the coordinator.

### Nemotron scaling

| N | Thinker p50/p95 ms | Talker p50/p95 ms | Codec p50/p95 ms | Rows p50: 0/1/2 | All-criteria pass calls |
| --- | --- | --- | --- | --- | --- |
| 1 | 29.44/30.78 | 11.60/12.39 | 6.22/6.55 | 1.00/1.00/1.00 | 1/1 |
| 2 | 29.25/30.54 | 11.54/12.57 | 6.60/16.23 | 1.00/1.00/1.00 | 2/2 |
| 3 | 37.11/43.94 | 12.31/17.85 | 8.37/16.69 | 1.50/1.00/1.00 | 3/3 |
| 4 | 56.22/70.91 | 22.17/39.97 | 6.42/9.10 | 3.00/3.00/2.00 | 3/4 |
| 5 | 84.61/85.86 | 22.66/33.73 | 6.78/8.95 | 5.00/3.00/2.00 | 0/5 |
| 6 | 99.13/101.00 | 23.54/39.25 | 6.82/8.49 | 6.00/3.00/2.00 | 0/6 |
| 8 | 127.40/129.08 | 28.51/44.52 | 7.19/8.58 | 8.00/4.00/3.00 | 0/8 |
| 12 | 182.17/185.74 | 40.31/66.94 | 7.42/8.52 | 12.00/6.00/4.00 | 0/12 |
| 16 | 241.00/246.51 | 50.78/88.94 | 7.47/9.09 | 16.00/8.00/4.00 | 0/16 |

| N | Gap p50 ms | Gap p95 ms | Gap p99 ms | Lag slope range ms/s | Worst D160 miss % | Worst B160 stalls/min |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 79.51 | 84.50 | 86.46 | 0.00 | 0.00 | 0.00 |
| 2 | 79.92–79.98 | 96.35–96.68 | 101.22–101.31 | -0.09–0.14 | 0.00 | 0.00 |
| 3 | 79.55–79.68 | 137.64–140.02 | 141.07–142.66 | -0.32–0.30 | 0.00 | 0.00 |
| 4 | 79.73–84.32 | 93.25–156.49 | 152.39–160.48 | -0.01–15.97 | 61.28 | 43.20 |
| 5 | 84.31–84.68 | 91.01–109.70 | 94.00–113.43 | 61.52–61.61 | 88.83 | 585.60 |
| 6 | 99.14–99.41 | 104.68–125.69 | 108.89–132.63 | 238.15–238.30 | 93.21 | 528.00 |
| 8 | 126.84–127.55 | 131.04–162.96 | 134.96–171.27 | 596.39–596.77 | 93.83 | 369.60 |
| 12 | 182.55–183.07 | 187.33–241.53 | 191.05–251.33 | 1289.45–1290.09 | 94.12 | 224.40 |
| 16 | 241.18–242.67 | 249.26–334.18 | 310.03–340.95 | 2053.36–2056.69 | 94.06 | 122.40 |

| N | Final 10 s codec rate range Hz/session | Backlog at 60 s frames | Codec lag p50 range ms | Codec lag p99 range ms |
| --- | --- | --- | --- | --- |
| 1 | 12.50 | 37.00 | 3011.44 | 3016.46 |
| 2 | 12.50 | 37.00–38.00 | 3023.88–3038.61 | 3049.31–3050.10 |
| 3 | 12.50 | 37.00–38.00 | 3064.55–3065.72 | 3073.18–3076.93 |
| 4 | 12.10–12.60 | 37.00–49.00 | 3085.53–3417.79 | 3097.21–3977.04 |
| 5 | 11.80–11.90 | 78.00–79.00 | 5018.53–5029.42 | 6299.60–6306.99 |
| 6 | 10.10 | 183.00 | 10476.31–10489.27 | 14567.05–14596.97 |
| 8 | 7.80–7.90 | 317.00 | 18064.99–18093.90 | 25164.67–25203.45 |
| 12 | 5.40–5.50 | 460.00 | 28293.11–28343.18 | 36584.90–36642.43 |
| 16 | 4.10–4.20 | 540.00–541.00 | 36387.11–36484.68 | 42987.82–43197.64 |

Nemotron frame-prefix validation and per-session 10-second rates/backlogs are retained in each `warm-nemo-final-nN/frame_validation.json` and `frame_rates.json`. N=4 is already uneven: one call ends at 12.1 codec frames/s with a 49-frame backlog, versus 12.5–12.6 frames/s and 37–38 frames for the other calls; all five N=5 calls fall to about 11.8–11.9 frames/s. The three-second fixed talker offset described above is included in absolute lag, then removed by the per-session floor for excess-lag deadlines. Inputs without a completion remain right-censored. Deadline percentages on overloaded calls condition on matched outputs; growing backlog independently violates the capacity criterion. N=1–8 used the legacy tail and are output-censored at 60 s; N=12/16 use 50 paced logged zero appends, with capacity restricted to real inputs scheduled before 60 s. Step/cadence windows remain 10–60 s for every N.

### Low-N playout stalls and excluded legacy tails

| N | Call | k | Input age s | Output age s | Stall ms | Treatment |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | events-0.jsonl | 713 | 57.04 | 60.25 | 2.66 | excluded: legacy output after 60 s |
| 3 | events-1.jsonl | 713 | 57.04 | 60.27 | 10.42 | excluded: legacy output after 60 s |
| 3 | events-1.jsonl | 714 | 57.12 | 60.35 | 0.13 | excluded: legacy output after 60 s |
| 3 | events-2.jsonl | 713 | 57.04 | 60.27 | 57.69 | excluded: legacy output after 60 s |
| 3 | events-2.jsonl | 714 | 57.12 | 60.35 | 0.08 | excluded: legacy output after 60 s |

The corrected N=1–3 real-stream windows contain no B160 playout stalls. The previously reported tiny low-N stalls occur only after real input ends under the legacy synthetic-tail toggle; their times/sizes above are retained for audit and excluded from capacity as directed.

### Haru scaling

| N | Step p50/p95 ms | Rows p50/p95 | Gap p50 ms | Gap p95 ms | Gap p99 ms | All-criteria pass calls | Lag slope range ms/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 12.38/12.89 | 1.00/1.00 | 133.51 | 134.93 | 135.43 | 1/1 | -0.01 |
| 2 | 12.00/12.79 | 1.00/1.00 | 132.98–133.04 | 134.89–135.21 | 135.54–135.83 | 2/2 | 0.00 |
| 4 | 15.32/17.52 | 2.00/3.00 | 133.30–133.46 | 135.60–151.21 | 149.95–152.42 | 4/4 | -0.03–0.05 |
| 8 | 20.97/26.77 | 4.00/7.00 | 133.30–133.50 | 136.66–161.30 | 138.84–163.70 | 8/8 | -0.11–0.24 |
| 16 | 29.98/44.90 | 8.00/15.00 | 133.20–133.58 | 136.91–179.49 | 138.85–182.08 | 16/16 | -0.30–0.27 |
| 32 | 19.72/80.89 | 4.00/31.00 | 133.46–134.09 | 142.72–216.76 | 152.43–224.76 | 32/32 | -0.45–0.60 |
| 40 | 34.50/96.55 | 10.00/38.00 | 132.44–139.96 | 163.77–251.13 | 181.35–270.13 | 36/40 | -1.27–1.34 |
| 44 | 50.83/104.87 | 17.00/41.60 | 130.11–134.86 | 148.73–251.28 | 185.83–275.09 | 23/44 | -1.46–2.01 |
| 48 | 70.35/120.34 | 25.00/48.00 | 132.48–137.04 | 149.56–238.00 | 188.31–259.55 | 47/48 | -1.00–1.15 |
| 52 | 132.53/134.42 | 52.00/52.00 | 133.01–133.17 | 136.41–138.96 | 177.78–180.25 | 2/52 | 0.21–0.23 |
| 56 | 141.24/144.42 | 56.00/56.00 | 141.43–141.88 | 156.61–168.04 | 198.36–213.02 | 0/56 | 67.70–67.75 |
| 64 | 160.53/164.48 | 64.00/64.00 | 161.05–161.52 | 183.77–191.12 | 205.14–262.67 | 0/64 | 217.59–217.70 |

Haru is strict-pass through N=32 in the measured grid. N=40–52 is a grey zone: some calls violate the strict slope/miss/stall thresholds while others at the same N pass; N=36 was not measured. N=52 had one steady-window playout stall in 50 of 52 calls (1.2/min, above the <1/min criterion), despite small overall lag slopes. N=56 and N=64 show sustained overload (approximately 68 and 218 ms/s lag growth respectively). The coordinator reserved finer grey-zone factor analysis for phase 2; all per-session raw data are retained.

Nemotron first tested thinker/stage-0 p50 crossing of 80 ms: **5**. Nemotron first tested thinker/stage-0 p95 crossing of 80 ms: **5**. 

Haru first tested thinker/stage-0 p50 crossing of 80 ms: **52**. Haru first tested thinker/stage-0 p95 crossing of 80 ms: **32**. 

Haru's native frame period is 133⅓ ms: the 80 ms crossing is a requested comparison, not its actual real-time deadline.

### Server CPU control

| Model | N | Cores | Stage-0 p50/p95 ms | Receive→step start p50/p99 ms | API CPU p95 % | Tree CPU p95 % |
| --- | --- | --- | --- | --- | --- | --- |
| haru | 48 | 16 | 72.47/120.39 | 28.47/114.64 | 75.05 | 180.06 |
| haru | 48 | 4 | 68.97/112.97 | 30.51/106.52 | 70.10 | 174.80 |
| haru | 48 | 2 | 68.88/120.47 | 26.35/111.29 | 64.95 | 165.20 |
| haru | 49 | 16 | 70.92/121.36 | 21.62/111.45 | 70.10 | 174.91 |
| haru | 49 | 4 | 76.29/122.64 | 20.18/113.34 | 65.00 | 169.86 |
| haru | 49 | 2 | 77.91/123.61 | 23.80/118.84 | 65.16 | 166.43 |
| nemotron | 4 | 16 | 56.80/72.65 | 8.97/47.34 | 19.90 | 191.71 |
| nemotron | 4 | 4 | 71.78/74.98 | 10.54/49.19 | 20.00 | 201.45 |
| nemotron | 4 | 2 | 77.77/84.68 | 32.47/94.68 | 20.00 | 185.00 |
| nemotron | 5 | 16 | 84.96/86.85 | 2037.72/3403.40 | 15.10 | 192.63 |
| nemotron | 5 | 4 | 88.92/90.92 | 3533.42/6049.77 | 20.00 | 199.56 |
| nemotron | 5 | 2 | 94.67/101.80 | 5510.17/9353.75 | 20.00 | 180.40 |

Affinity snapshots confirm every server thread is repinned. CPU percentages use one CPU = 100%; a two-core server has a 200% total budget. Nemotron clearly slows and queues more at two cores; the API process alone is not saturated. Haru shows a much weaker, non-monotone effect over 16/4/2 cores, especially at N=48; propose a one-core or cgroup CPU-quota intervention for a stronger host bottleneck. Early Nemotron CPU controls used default silence continuation, but their recorded completion-prefix validation passed with no causal/sequence errors; final strict-protocol scaling and MPS controls explicitly disable it during input.

### GPU-share control

MPS reports 188/94/46 visible SMs for 100/50/25%. This is a per-CUDA-client active-SM cap, not a reservation of aggregate GPU time across all three Nemotron stages. Non-100% shares use separate vLLM/Triton/Inductor caches. Phase-1 100% controls used existing user caches; the final launcher now places every share’s compiler/driver/extension caches inside the isolated cap copy and disables bytecode writes. This changes future cold-cache locations, with the same required discarded warm-ups before measurements.

At N=5 (five-row batches), reducing the exposed SMs to 25% raises thinker median from 84.61 to 89.81 ms, about 6.2%; the effect is modest compared with a time quota. N=4 medians also reflect changing batch-row mixtures.

| Nemotron MPS % | N | SMs/client | Thinker p50/p95 ms | Receive→step p99 ms | Audio gap p99 ms |
| --- | --- | --- | --- | --- | --- |
| 100 | 4 | 188 | 56.22/70.91 | 31.24 | 152.39–160.48 |
| 100 | 5 | 188 | 84.61/85.86 | 3218.04 | 94.00–113.43 |
| 50 | 4 | 94 | 71.38/73.89 | 35.69 | 144.44–153.58 |
| 50 | 5 | 94 | 87.85/89.82 | 5499.19 | 95.00–115.67 |
| 25 | 4 | 46 | 73.59/74.88 | 49.75 | 136.14–160.31 |
| 25 | 5 | 46 | 89.81/91.51 | 6661.64 | 100.91–123.77 |

Haru at both 50% and 25% fails before READY, including with fresh per-share compiler caches: `RuntimeError: Triton Error [CUDA]: an illegal memory access was encountered` at `vllm/model_executor/layers/mamba/ops/causal_conv1d.py:1251`, `_causal_conv1d_update_kernel`, reached through GatedDeltaNet compile/warmup. Raw `knobs-haru-mps50/server.log` and `knobs-haru-mps25/server.log` preserve full stacks and launcher exit 1. This is an unsupported model/knob configuration, not a multi-session admission failure.

Haru replacement GPU intervention: same GPU and MPS 100%, 15 fixed server cores plus one separate allocated host core for the contender. Each duty level starts a fresh server, calibrates an idle 2048² FP16 GEMM, then warms N=1/N=48 before fresh measured N=48 calls. All levels retain the same neighbour process and buffers, including duty 0.

| Duty target/rounded offered % | Rows p50/p95 | Step p50/p95 ms | GPU util p50 % | SM clock p50 MHz | All-criteria pass calls | Lag slope range ms/s |
| --- | --- | --- | --- | --- | --- | --- |
| 0/0.00 | 16.00/44.00 | 46.22/108.51 | 87.00 | 2287.00 | 47/48 | -1.40–0.87 |
| 25/24.74 | 48.00/48.00 | 128.70/132.40 | 91.00 | 2160.00 | 1/48 | -1.37–-0.53 |
| 50/50.24 | 48.00/48.00 | 149.26/151.35 | 96.00 | 1890.00 | 0/48 | 125.29–125.35 |

At target 0/25/50%, the rounded offered loads are 0/24.74/50.24%; observed event-span p50 values are 0/29.27/64.84%. GPU power p50 rises 213/271/300 W while SM clocks fall 2287/2160/1890 MHz. This is a noisy-neighbour intervention with scheduling and power/clock coupling, not a pure reserved-time quota. Step medians also reflect batch formation: 16 rows at duty 0 versus 48 rows at 25/50.

Calibration and achieved event spans/late slots are in each pool’s `contender.jsonl`. Offered duty is rounded calibrated work per absolute 10 ms slot. Under contention CUDA-event spans include delays between competing streams; these are not exclusive GPU occupancy percentages. The direct evidence is the change in Haru step/cadence at fixed N.

Clock-lock permission probe using the full GPU UUID (owned GPU only, after priority measurements; raw `clock_probe_valid.txt`; the earlier bare-UUID selector attempt is not the permission result):

```text
The current user does not have permission to change clocks for GPU 00000000:E3:00.0.
Terminating early due to previous errors.
```

### Tracing overhead

Independent in-memory timing triples are retained for both A/B sides (`CAP_BENCH_DIR`), with no periodic dumps during measured calls. Trace-off disables event writes; trace-on enables step, frame and WebSocket writes. Each side is a warm fresh N=1 call with identical session ceilings/CPU/MPS settings on the same physical GPU. This is one A/B pair, so small signed differences include run-to-run variance. The model/scheduler interval ends before post-step enqueue/serialization, so the table is engine-step overhead, with background interference included indirectly; raw output cadence and process CPU capture wider effects.

| Model | Stage | Off p50/p95 ms | On p50/p95 ms | p50 change % | p95 change % |
| --- | --- | --- | --- | --- | --- |
| Nemotron | 0 | 29.106/30.400 | 29.436/30.781 | +1.13 | +1.25 |
| Nemotron | 1 | 11.657/12.467 | 11.597/12.389 | -0.52 | -0.62 |
| Nemotron | 2 | 6.174/6.513 | 6.217/6.549 | +0.70 | +0.56 |
| Haru | 0 | 11.613/11.984 | 11.627/12.987 | +0.12 | +8.37 |

These are completed synchronous engine wall-step times, including scheduling/model processing, not isolated GPU kernel latency. The patch uses a background buffered writer and no added CUDA synchronization. Multiprocess/TP model execution and async `step_with_batch_queue` are not validated by this hook. Gated PersonaPlex candidates preserve an async codec and have incomplete step tracing.

### Memory and model/audio feasibility

| Model | Low N | Resident peak MiB | High N | Resident peak MiB | Observed resident slope MiB/added session |
| --- | --- | --- | --- | --- | --- |
| Nemotron | 1 | 73589.00 | 16 | 74005.00 | 27.73 |
| Haru | 1 | 19756.00 | 64 | 20244.00 | 7.75 |

This resident slope includes model caches/graph buffers left by throwaway warm-ups; it is not true marginal KV memory per call. The GPU pools are preallocated: Nemotron inherits stage memory-utilization budgets 0.62/0.12/0.06 (thinker profiling reported ~37.5 GiB available KV); Haru uses a fixed 8 GiB KV cache. Therefore weights+reserved KV dominate total memory, and already-warmed idle→active changes can be zero. Raw KV block counters are retained when the scheduler exposes a cheap block pool. Maximum context age/long-call KV growth was not measured. No OOM established a hardware admission maximum in this phase.

Haru initially failed `triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 147456, Hardware limit: 101376`. The isolated `haru_blackwell.patch` changes only the codec window kernel `num_stages=3` to 1; startup and multi-session audio then work. PersonaPlex returned `huggingface_hub.errors.GatedRepoError: 401 Client Error` / restricted repository. No token was requested or created.

Every admitted final session returned nonzero PCM and its errors/closure status is preserved in results/raw smoke summaries. Offline CPU-only Whisper-base.en spot-checks used locally downloaded HF weights, with no audio sent to any service: Nemotron reply RMS 0.004776, peak 0.11987, nonzero fraction 0.7147, transcript “I can check on that for you. Let me look up order ID ABC 123”; Haru RMS 0.05097, peak 0.97266, nonzero 0.9235, intelligible conversational speech including “Thank you” and “I’ll send it to you right now”. These are two representative intelligibility checks, not semantic correctness ratings for every high-N call. Raw `audio-check/results.json` names the source reply WAVs.

### Raw provenance, verification and teardown

Raw root: `~/fdb/capacity_runs/phase1/` on ccds-ai. Authoritative scaling pools: `warm-nemo-final` and `warm-haru-phys`; per-point folders append `-nN`. CPU pools: `knobs-{nemo,haru}-cpu`; MPS pools: `knobs-{nemo,haru}-mps{50,25}`; same-device Haru reference: `knobs-haru-newgpu100`; independent trace-off controls: `overhead-{nemo,haru}-off`. `environment.json` records package versions. Each pool contains server/launcher logs, trace/bench, host/metrics/GPU samplers, monotonic/wall anchors, warm records and owned PID files. Each measured point has fresh-session frames/events, reply WAVs, smoke health, settings and source hashes where recorded. Earlier SMT/cold runs remain exploratory and are not merged into final scaling capacity claims.

The trace patch applies cleanly and idempotently to the unmodified base copy; all changed Python source compiles, derived YAML session/stage limits agree, and shell syntax checks pass. The full job template is exercised with a real Haru warm-up/client/teardown (`template-smoke-v2`); it reserves physical client cores, waits for engine readiness, warms throwaway sessions, and runs the client hook. The first direct-shell template check failed with exit127 (`leep: command not found`) because its source was replaced while Bash read it; the immutable-copy retry passed. Future warm-driver launches snapshot their serving files before executing a shell.

Final cleanup record: `{"completed_utc": "2026-11-27T14:49:50.169572+00:00", "owned_jobs": {"73917": "CANCELLED by 2030", "73918": "CANCELLED by 2030", "73940": "CANCELLED by 2030", "73941": "CANCELLED by 2030", "73949": "CANCELLED by 2030", "73950": "COMPLETED"}, "active_owned_jobs": [], "remaining_owned_serving_processes": 0, "remaining_owned_samplers_and_mps": 0, "clock_lock_changed": false}`. No owned jobs, server/client processes, samplers or MPS daemons remain. No other user jobs or source clones were modified.
