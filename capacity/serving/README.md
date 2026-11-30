# Capacity serving testbed

Read [FEASIBILITY.md](FEASIBILITY.md) for measured limits and protocol caveats, and [../DESIGN.md](../DESIGN.md) for clocks and study definitions. Generated concurrency profiles are candidates; only the feasibility report establishes tested support.

## Install on ccds-ai

Use `~/fdb/omni-venv` with vLLM 0.34.0. Copy `~/fdb/vllm-omni-fix` to `~/fdb/vllm-omni-cap` once; leave the source clones unchanged. Copy this directory to `~/fdb/vllm-omni-cap/capacity/serving/`, then:

```bash
bash ~/fdb/vllm-omni-cap/capacity/serving/apply_trace.sh
# Haru on the RTX PRO 6000 requires the separately documented codec adjustment:
patch -d ~/fdb/vllm-omni-cap -p1 < ~/fdb/vllm-omni-cap/capacity/serving/haru_blackwell.patch
```

`apply_trace.sh` checks the whole patch before applying it and accepts already-applied patches. `trace.patch` is against the unmodified `vllm-omni-fix` copy. Haru's kernel adjustment is independent of tracing and reduces `num_stages` from 3 to 1 to fit shared memory; it needs separate correctness/performance qualification.

## Launch one GPU

```bash
export PATH=/cm/local/apps/slurm/24.11/bin:$PATH
export SLURM_CONF=/cm/shared/apps/slurm/etc/slurm/slurm.conf
squeue -u "$USER"
export MODEL=nemotron MAX_SESSIONS=4 MPS_PCT=100
export RUN_DIR=$HOME/fdb/capacity_runs/phase1/example
export CAP_TRACE_DIR=$RUN_DIR/trace
export CLIENT_CMD='$HOME/fdb/omni-venv/bin/python $HOME/fdb/vllm-omni-cap/capacity/serving/smoke.py --n 4 --seconds 60 --wav $HOME/fdb/capacity_runs/phase1/input.wav --out "$RUN_DIR/client"'
sbatch --export=ALL ~/fdb/vllm-omni-cap/capacity/serving/job_template.sbatch
```

The template requests 160 logical CPUs and selects one logical CPU per distinct physical core, separating server and client physical cores on SMT hosts.

Submit no more than two GPUs for phase 1, with four total across the account. Cancel only your own recorded job IDs on completion. For a cold exploratory admission probe in a reusable allocation, invoke `run_trial.py` through `srun --jobid=<owned allocation> --overlap`; e.g. `--model nemotron --n 4 --tag nemo-n4`. The phase-1 `run_trial.py` selects 16 server logical CPUs and the remaining client logical CPUs from its allocation, waits for health, runs the smoke client, and tears down the launcher even on failures. It records `failure.txt`; inspect this and `client/smoke.json`, since a completed driver is not proof of model success.

## Knobs

| Variable | Meaning / default |
| --- | --- |
| `MODEL` | `nemotron` (default), `haru`, or `personaplex`; gated PersonaPlex weights must already exist |
| `MAX_SESSIONS` | 4; selects a matching deployment YAML; see `deploy/` for dense Nemotron/Haru profiles and gated PersonaPlex candidates |
| `SERVER_CPUS` | Actual Linux cpuset list, e.g. `0-7,16-23`; all descendants inherit `taskset` affinity; unset means inherit allocation |
| `CLIENT_CPUS` | Job template only: disjoint client core list; defaults to allocated physical cores outside the server mask |
| `MPS_PCT` | 100; sets `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` before daemon/client CUDA initialization; restart for each comparison |
| `PORT` | 8091; loopback listener, intentionally same-node clients |
| `CAP_TRACE_DIR` | Unset disables event tracing; set to a run-local directory for per-process JSONL |
| `RUN_DIR` | `~/fdb/capacity_runs/phase1/run-<epoch>`; logs and samplers |
| `MODEL_PATH` | Override checkpoint path; default Nemotron snapshot or phase-1 Haru download |
| `DEPLOY_CONFIG` | Override full profile path (use for memory-budget experiments) |
| `CAP_SOURCE`, `CAP_VENV` | Defaults `~/fdb/vllm-omni-cap`, `~/fdb/omni-venv` |
| `GPU_SAMPLE_INDEX` | Override selected nvidia-smi device; defaults to CUDA_VISIBLE_DEVICES (single GPU) |
| `CAP_CACHE_ROOT` | Compiler/driver cache root; defaults to CAP_SOURCE/.cache/mps-$MPS_PCT for every share, including 100%; separates kernels compiled for different visible SM counts |
| `MPS_EXTERNAL` | 0; use 1 only with an explicitly managed, shared daemon for co-located replicas |
| `CAP_BENCH_DIR` | Optional independent timing baseline: retain engine-step timing triples in memory, write on SIGUSR1 or graceful exit; no WebSocket tracing; `run_trial.py` sets it |

`run_trial.py` options `--cpus 2`, `--mps 25`, and `--no-trace` implement the capacity and tracing comparisons. It dumps owned stage processes' aggregate timing samples with SIGUSR1 after the smoke test, before teardown. Benchmark timers run on both sides of the trace A/B. Traced stage processes register SIGUSR2 for an explicit signal-safe Python stack dump to server.log. Timings are **engine wall service time**, including scheduling/processing/completed model work, not CUDA-event kernel durations. Only synchronous engine `step()` is instrumented; Nemotron/Haru profiles use `async_scheduling: false`. PersonaPlex candidates preserve the upstream asynchronous codec stage and therefore do not have complete step tracing; its weights were gated, so these profiles remain untested. Do not apply these measurements to `step_with_batch_queue` deployments without adding equivalent hooks.

## Traces and samplers

Each `CAP_TRACE_DIR/<role>-<pid>.jsonl` contains monotonic timestamps and a wall/monotonic anchor. `ws_recv` records decoded input bytes and a zero-based append index per connection. `ws_send` records outbound deltas and decoded audio bytes. It includes the wire's `server_event_seq` when present; this is not an input frame index. `step` records stage, start/end, rows, scheduled tokens, request IDs and inexpensive KV block counts when exposed. Nemotron (all stages) and Haru (stage 0) also emit `frame_done` for each thinker/talker/codec completion; see FEASIBILITY for the exact counter and timeline mapping. A background thread serializes buffered records and flushes every 200 ms; SIGKILL may lose the tail. No tracing thread/file is created when CAP_TRACE_DIR is unset. Resumed sockets restart the connection-local receive index, so study clients should disable reconnect and use fresh sessions.

- `gpu.csv`: requested nvidia-smi fields every 100 ms; `gpu_anchor.json` maps wall time to monotonic time. Cluster nvidia-smi text timestamps use local UTC+08:00; Python wall_ns is an epoch timestamp. New anchors record this UTC offset explicitly.
- `host.jsonl`: entire server process tree CPU%, RSS, thread count and affinity, plus per-core server cpuset utilisation every 200 ms. Ignore first CPU sample, which initializes counters.
- `metrics.jsonl`: `/metrics` text and time anchors every second, including errors before startup. Model-specific missing metrics remain missing rather than synthesized.
- `server_anchor.json`, `trial.json`: settings, clocks and selected cores.

## Readiness and teardown

The job template accepts `Duplex warmup finished` or a successful `/health`, then requires `/health`. It warms throwaway N=1 and target-N calls, explicitly closes them, and only then runs `CLIENT_CMD`; `WARMUP_CMD` can replace this warm-up. `run_trial.py` uses `/health`. Both time out after 1,200 seconds, preserve failures, and stop their own launcher. `serve_cap.sh` tracks sampler PIDs, terminates its server descendants by PID with psutil, waits, and sends `quit` to its private MPS control socket. MPS socket/log directories are unique per Slurm job under the phase-1 run root. Co-located servers must share one externally managed MPS daemon and use distinct ports/run directories, otherwise one launcher's teardown could stop another server's daemon.

Raw audio, traces, and sampler output stay on the cluster under `~/fdb/capacity_runs/phase1/`. Only summaries belong in this repository. `smoke.py` is a feasibility tool, not the study load generator: it loops the real FDB clip, uses absolute deadlines, saves reply WAVs and raw events, and reports admission/errors/nonzero audio and cadence. A run with client p99 lateness above 2 ms is invalid for capacity claims under DESIGN.md.

## Warm sweeps

`run_warm_matrix.py` runs one persistent server with a configured session ceiling and varies active clients across fresh-session measurement points. It first warms N=1, then each target N, requires a quiet/stable 30 s step window, caps each warm attempt at five minutes, records worst steps and cap hits, explicitly closes every warm session, and waits 36 s if any close acknowledgement is missing. For N=1 the threshold is 200 ms; overloaded target N uses max(200 ms, twice the per-stage rolling median), as agreed for this phase. `run.json` stores both ceiling and actual active N, warm metadata, CPU masks and client allocation ID. A measurement is a fresh set of sessions after the warm set is discarded.

Optional `--client-job-id` and `--client-job-cpus` run clients in an owned CPU-only allocation pinned to the same node as the server. This keeps monotonic clocks identical while providing physically separate client cores. The controller uses `--cpu-bind=none` to clear a parent Slurm binding, then explicitly pins to one CPU per allocated physical core. All raw process traces/samplers belong to the pool directory; per-point directories link to those same files and isolate their own clients and run metadata. Cancel the CPU-only jobs along with GPU jobs at the end.

The template uses `run_warm_matrix.py --attach-run-dir "$RUN_DIR" --only-warm` to warm the existing listener without restarting or stopping it. Warm-up needs `~/fdb/capacity_runs/phase1/input.wav`; `WARMUP_CMD` overrides this step for other inputs. Supply `--url` to `smoke.py` when changing PORT. The warm controller honors PORT automatically. `--cpu-sweep 16,4,2` repins every existing server thread, warms again, and measures each target N; `--extra-n1` adds a fixed-N timing baseline.

Nemotron smoke clients disable synthetic silence during microphone input, keep it disabled after real input, append 50 logged zero frames on the same absolute 80 ms clock to drain for four seconds, and await explicit session closure. This preserves frame identities under jitter and drains the measured three-second talker queue. Drain appends have their own k and `is_drain=true`; capacity excludes their scheduled input ages beyond the real-audio window. The older synthetic-tail toggle emitted only six extra frames and must be censored at 60 s. Fresh sessions and no reconnect are required for these frame counters.

## GPU contender alternative

Haru's GatedDeltaNet warm-up fails with an illegal CUDA memory access at MPS 50% and 25% in this software build. Use `GPU_CONTENDER_DUTY=0|25|50` with the server kept at `MPS_PCT=100` to offer paced competing GEMMs under the same daemon. Set `GPU_CONTENDER_CPU` to one allocated physical core outside the server/client sets; the job template reserves this core automatically. `GPU_CONTENDER_MPS_PCT` optionally caps the neighbour's own visible SMs (default 100).

`gpu_contender.py` waits for server health, allocates the same 2048×2048 FP16 matrices even at duty 0, measures an idle 100-GEMM calibration, and offers a fixed calibrated count of GEMMs every absolute 10 ms slot. It skips missed slots. `contender.jsonl` records requested/rounded offered duty, calibration cost, event spans, late slots, anchors and PID; `contender.ready` gates warm-up. CUDA-event spans can include competing stream delays, so they are not exclusive kernel occupancy. This is a calibrated noisy-neighbour intervention, not a guaranteed GPU-time reservation. The launcher owns and stops the contender alongside its samplers.

For an owned 16-physical-core GPU allocation and a separate same-node client allocation, reserve one server-allocation core for the neighbour:

```bash
python run_warm_matrix.py --model haru --max-sessions 64 --ns 48 --cpus 15 \
  --contender-duty 25 --tag contender-haru-25 \
  --client-job-id YOUR_OWN_CPU_JOB --client-job-cpus 128
```

Repeat at duty 0 and 50. All three controls use the same 15 server cores; the neighbour uses the spare physical core. Run these sequentially on the same GPU, with throwaway N=1 and N=48 warm-ups before each fresh measured call set.

Use unique run tags. New warm-driver launches snapshot their serving files under the run directory before starting a shell; do not overwrite a shell script while it is executing. Slurm itself spools the submitted job template, and the integration check likewise uses a frozen copy.

Compiler, CUDA driver, and extension caches now default inside the isolated cap copy, with bytecode writes disabled. Phase-1 100% trials used the pre-existing user compiler/driver caches; non-100% trials used isolated per-share caches. The final launcher confines future cache outputs as well, so its first launch can need a fresh compile before the same required call warm-up. [source_manifest.json](source_manifest.json) records exact base/patched engine hashes; raw run snapshots preserve the executed launcher versions.
