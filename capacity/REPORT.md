# Frame-deadline capacity of full-duplex voice serving: first experiment

*2026-11-27. Testbed: vLLM-Omni (vLLM 0.34.0) on ccds-ai, one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB) per
replica. 173 analysed runs, 4,134 calls. About 8.7 GPU-hours in phase 2.*

## Question and answer in brief

Can signals from several pipeline stages predict that a replica will miss frame deadlines early enough to act, and
tell which stage causes it?

1. **Same call count, different capacity: yes, and the main reason is how arrivals line up with batches.**
   At a fixed number of calls, whether all calls pass or most fail depends on whether the calls' 80/133 ms frame clocks are
   lined up (aligned) or spread out (random phase). Batch formation explains it. KV occupancy and call age explain much less.
2. **Early warning: partly.** For Haru, the multi-stage signal set beats a call-count rule and a single step-time
   (Metronome-like) rule by about 0.18–0.19 AUROC at a 10 s horizon, and the 95% confidence intervals exclude zero.
   It still warns only 30 of 85 first-miss onsets, about 7 s ahead, at a 10% false-alarm rate. For Nemotron, no predictor
   beats the call count.
3. **Cause attribution: the two causes look different, but classification is not reliable yet.** CPU starvation and GPU
   contention leave different signatures (engine-thread saturation versus GPU power, utilisation and clock). A classifier
   that has to label configurations it never saw is right on only 13 of 21 (Haru) and 8 of 21 (Nemotron) runs.
4. **The two models are limited by different resources.** Nemotron is host-bound at its knee: per-call perception runs
   serially on one CPU thread. Haru is GPU-bound. So a stage-aware scaler has a real decision to make. Whether acting on it
   beats a simple policy was not tested, because no scaling or routing action was executed.

## Testbed and method

| | Nemotron VoiceChat 11B | Haru-4B |
|---|---|---|
| Pipeline | thinker → talker → codec (3 engine stages) | 1 engine stage |
| Frame period | 80 ms | 133⅓ ms |
| Multi-session | one batched engine; works up to 16 sessions (shipped config allows 1) | one batched engine; up to 64 sessions |
| Strict capacity (phase-1 baseline) | **3** calls | **32** calls (phase 1); see the content caveat below |

PersonaPlex was the intended second model, but it is gated (401), so Haru replaced it.

- **Client** (`capacity/loadgen`): replays calls at real-time pace on an absolute clock, over a direct WebSocket with no
  LiveKit, on the same node as the server and on separate physical cores. Client p99 send lateness is below 2 ms in every
  valid run. The old LiveKit harness paced frames with relative sleeps, so it drifted and could not be used.
- **Server tracing** (`capacity/serving/trace.patch`): records when each frame is received, every engine step (rows,
  tokens, KV) and when each frame finishes each stage. Client and server share one monotonic clock. Overhead is ≤1.3% on
  step p50.
- **Definitions** (`capacity/DESIGN.md`):
  - lag(k) is the time a frame's output completes minus its scheduled input time.
  - A deadline miss is lag more than 160 ms above that session's lag floor.
  - A stall is computed by simulating a 160 ms playout buffer.
  - A replica has capacity for N calls if every call has <1% misses, <1 stall per minute, and a lag slope <1 ms/s.
- **Factors** (`capacity/PHASE2.md`):
  - Concurrency around each knee.
  - Frame phase: aligned or random.
  - Send jitter: none, Gaussian (σ = 10 ms), or 200 ms bursts.
  - Call age: 8-minute calls, and a fresh call joining calls that are already 5 minutes old.
  - Audio content.
  - Server CPU cores: 16, 4, 2, 1.
  - A GPU-contender process at 0, 25 or 50% duty.

## Findings

### 1. Capacity cliffs are sharp, and the knee sits where the bottleneck stage's step reaches the frame period

![step time vs N](phase2/analysis/figures/step_time_vs_N.png)

- **Nemotron thinker step:** 29 ms at N=1, 56 ms at N=4, 85 ms at N=5 and 241 ms at N=16. Each added call costs about
  **13.5 ms**, almost linearly, so batching gives little saving.
- **Nemotron throughput:** at N=5, 11.8 of 12.5 frames/s per call complete. At N=16 only 4.1 do, and lag grows by
  2 s per second of call.
- **Haru:** the step reaches its 133 ms period at about N=52. Above that, lag grows by 68 ms/s at N=56 and 218 ms/s at N=64.

### 2. Same N, different outcome: frame-phase alignment changes how batches form

| Model, N | Aligned frame phase | Random frame phase |
|---|---|---|
| Nemotron, N=4 (no jitter + Gaussian runs) | 6/16 calls pass | **16/16 pass** |
| Haru, N=32 | 1/32 pass, 1.70% misses | **30/32 pass**, 0.84% misses |
| Haru, N=44 (all fail; miss %) | 12.8% | 6.1% |

![batch rows by phase](phase2/analysis/figures/batch_rows_knee_by_phase.png)

**Batch sizes.** When the calls' frames all arrive at the same instant, the batches become bimodal. Many steps carry a
single straggler row (42% of Haru steps at N=32) and the rest carry the full batch. With random phases, batches are
mid-sized and steady.

**What separates passing from failing.** Within each N, the full-batch fraction and the rows per step separate passing
from failing windows best: about 1.7–1.8 SD for both models, with run-bootstrap CIs that exclude zero. Fewer steps per
period goes with failure.

**Jitter.** Small Gaussian send jitter helps or is neutral, probably because it breaks up alignment. 200 ms bursts hurt.

**Implication.** Call count and KV occupancy cannot see this effect, but rows-per-step and steps-per-period can.

**Cause unknown.** The data do not establish whether the straggler pattern comes from the scheduler's wake-up policy or
from per-request preprocessing ordering.

### 3. Call age matters less than arrival alignment, at least up to 8 minutes

- **Nemotron, N=4:**
  - Over 8 minutes, the four-row thinker step rose from 71.7 to 74.5 ms, and the talker from 24.4 to 28.3 ms.
  - Lag growth (up to 14.5 ms/s) first appeared at the talker, not the thinker.
  - A fresh call joining three 5-minute-old calls left all 4 calls passing.
- **Haru, N=44:** over 8 minutes, the full-batch step rose from 111 to 119 ms, KV blocks from 221 to about 620–820, and
  lag p99 from 0.5 to 1.5 s.
- **Confound:** content and batch makeup also changed over those minutes, so context growth is not isolated. Both models
  are hybrid Mamba or linear-attention designs, so call age should matter less for them than for a pure-attention model.

### 4. The two models are bound by different resources

![cause signatures](phase2/analysis/figures/cause_signature.png)

**Nemotron is host-bound.**
- At N=4, the thinker engine's main thread runs at **98% of one core**, even with 16 cores allocated.
- Cutting the server to 2 cores raises thinker p50 from 57 to 78 ms. One core leaves the GPU 36–43% busy while frames wait
  37–58 s.
- Taking away GPU capacity barely matters:
  - An MPS cap at 25% of SMs adds only about 6% to step time at N=5.
  - A GPU contender at 50% duty mainly raises GPU power and utilisation.
  - N=3 passes under every setting except one core.

**Why Nemotron is host-bound (profiling, `phase2/nemotron/PROFILE.md`).**
- MRv2's `omni_model_state.py` calls `model.preprocess` once per request. For Nemotron this runs a single-entry
  `_duplex_stable_frames` call: Conformer perception encoding repeated per call, even though a `preprocess_batch` hook exists.
- The custom sampler forces host syncs with `.tolist()` and per-row `.item()`.
- Together these explain why each call costs about 13.5 ms and why that cost doesn't batch. This is a concrete,
  fixable inefficiency. The profile cannot split the 13.5 ms between CPU execution and GPU waiting.

**Haru is GPU-bound.**
- Cutting server cores 16 → 4 → 2 has a weak effect. One core does cause overload, at 121 ms/s lag growth with the GPU 65% busy.
- A 25%-duty GPU contender drops N=48 from 47/48 passing to 1/48. At 50% duty it collapses, with the GPU 97% busy.
- An MPS share below 100% crashes Haru at startup (an illegal memory access in the Triton `causal_conv1d` kernel), so the
  contender is the only GPU knob that works on it.

### 5. Early warning (10 s horizon, held-out runs, false-alarm thresholds calibrated in nested training folds)

| Model | Predictor | AUROC | Realised FPR | Warned / eligible first onsets | Median lead |
|---|---|---|---|---|---|
| Haru | call count | 0.69 | 5.6% | 7/85 | 9.1 s |
| Haru | stage-0 step p95 (Metronome-like) | 0.70 | 9.1% | 27/85 | 6.0 s |
| Haru | count + age projection | 0.73 | 10.3% | 19/85 | 9.0 s |
| Haru | **multi-stage** | **0.88** | 10.2% | **30/85** | 6.9 s |
| Nemotron | call count | 0.65 | 1.4% | 22/53 | 9.4 s |
| Nemotron | stage-0 step p95 | 0.64 | 10.0% | 29/53 | 9.3 s |
| Nemotron | multi-stage | 0.66 | 10.5% | 28/53 | 8.8 s |

- **Haru:** multi-stage minus count is +0.19 AUROC [0.12, 0.27], and minus stage-0 is +0.18 [0.13, 0.25]. The gain holds
  with jitter runs removed and with at least 15 s of history required.
- **Nemotron:** the difference versus count is +0.005 [−0.09, 0.10], so there is no demonstrated gain. With only 3–5
  calls per replica, the count already carries most of the information.
- Simple fixed rules ("backlog slope > 0", "step p95 > 0.8 × period") catch more onsets, but their false-alarm rates are
  26–48%.

### 6. Admission policies (what the measured grid can support)

- **KV or utilisation thresholds don't work as admission rules.** KV is preallocated, so its occupancy says little about a
  new call. Under a KV/utilisation rule, Haru accepted cohorts in which 2,752 calls failed, and Nemotron 212.
- **Fixed count caps** (3 and 32) are safe on the baseline replica. They are unsafe on degraded replicas: Nemotron with
  one core fails even at N=3. They are wasteful on random-phase traffic: Nemotron N=4 random passes 16/16.
- **No new cap can be recommended.** A safe multi-stage cap for each degraded replica would need an admission
  intervention or a dense N sweep for each configuration, which this experiment did not run.

## Answer to "does a stage-aware scaler have enough information to beat a simpler policy?"

**What supports it.** The information needed to tell host-bound from GPU-bound replicas exists:
- Nemotron and Haru fail for opposite reasons.
- Engine-thread busy fraction, GPU power, utilisation and SM clock separate the two causes in the B3 interventions.
- For a GPU-bound, many-session model (Haru), multi-stage signals forecast misses measurably better than count or
  step time.

**What doesn't.** Three things fall short of a policy:
- The cause classifier is unreliable on held-out configurations.
- Warning coverage is about a third of onsets, with roughly 7 s of lead. That is enough for routing a new call, not for
  starting a GPU replica, which takes minutes to load and warm up.
- No action was tested.

**What to build first.** The biggest effect found here is not a scaling signal. It is the **arrival-phase/batch-formation
effect**. A server that de-synchronises frame arrivals across calls, or forms batches on a fixed cadence, could move the
knee without new hardware. For example, Nemotron N=4 goes from 6/16 to 16/16 passing, and Haru N=32 from 1/32 to 30/32.
A stage-aware router should at least use rows-per-step and steps-per-period, not count or KV.

## Follow-up (2026-11-30): what bounds the Nemotron thinker, and the fix

Details are in `phase2/nemotron/bound/THINKER_BOUND.md` and `PERF.md`.

**What bounds each part of the thinker step:**
- **Per-session perception (Conformer encoder) is launch-bound.** Each call launches about 1,160 kernels, which keep the GPU
  busy for only about 3.5 ms of the ~12.5 ms the call takes. The rest is eager PyTorch dispatch on one CPU thread.
- **The backbone is memory-bandwidth-bound and flat with rows.** It reads weights at about 1.41 TB/s, 79% of spec.
- **The sampler is mostly host waiting** at `.tolist()` and `.item()`.

**The cause is in vLLM-Omni, not the model.** Batched perception (#8597) is never called on vLLM-Omni's MRv2 runner. #10365
removed the only caller, the V1 runner's generic `preprocess_batch` call.

**Effect of restoring that call** (random frame phase; same GPU, day and inputs):
- 4-row thinker step: 70.7 → 34.7 ms.
- Per-row increment: 13.6 → 1.35 ms.
- Sessions per GPU meeting all deadlines: **4 → 8**.
- GPU utilisation: 74% → 94%.

**The bottleneck moves to the talker.** Its 10-row step is 88.8 ms, over the 80 ms frame period.

**Aligned frame clocks still break it.** With aligned clocks, N=8 fails even with the fix, so the arrival-phase effect from
finding 2 still holds.

**Correctness.** Batched and scalar perception agree to fp32 roundoff. In bf16, the outputs depend on batch shape (cosine
about 0.995). The resulting end-to-end token and transcript differences are the same size as two scalar runs differ from each
other.

**Revised baseline.** On this same-day baseline, scalar N=4 with random phase passed in both seeds. The phase-1 limit of 3
came from aligned starts.

An upstream issue is drafted at `~/fdb_data/handoff/issue_nemotron_perception_batching.md`.

## Other findings worth acting on

- **A fixed 3 s response delay in Nemotron on vLLM-Omni.** The talker drips its 37-position speaker prefill at one
  position per input frame, so every output trails its input by about 3.0 s at any load. This is an implementation
  artifact (FEASIBILITY.md, "Where the 37-frame backlog sits"), not model lookahead, and is worth an upstream issue.
- **A 45 s cold-start stall** on the first session of a new process. The CUDA driver JIT-compiles FlashAttention split-KV
  PTX into `~/.nv/ComputeCache`. It does not recur per call once warm. Production replicas need a warm-up that covers it
  (the shipped `warmup_frames: 2` does not).
- **Leased sessions block admission.** A disconnected session stays reserved for `disconnect_grace_s` (30 s). A client
  that drops without `session.close` makes the replica refuse new calls during that window.
- **Haru on Blackwell** needed the codec window kernel changed to `num_stages=1`, because shared memory is 101 KB versus
  the 147 KB requested (`serving/haru_blackwell.patch`).

## Limitations

- **Hardware and models:** one GPU type and two models, with short calls except three 8-minute trajectories per model.
- **Unexplained shift:** Haru's grey zone moved between phase 1 and phase 2. N=40 had 36/40 passing in phase 1 and 0/40
  in phase 2, even with phase-1 audio on the same GPU. Configured session ceilings and client process layout differ
  between the phases, so treat Haru's absolute capacity as uncertain to within about 10 sessions. The phase effect was
  measured within phase 2 and does not depend on this shift.
- **Imperfect knobs:** the GPU contender also changes power and clock, so it is not a clean share. MPS is a different cap
  again. One server core is an extreme setting.
- **Lag domains:** Nemotron lag is measured at codec completion on the server, and Haru lag at the client wire.
- **No action tested:** warning lead time does not show that any action would have helped.

## Where everything is

- **Plan and definitions:** `capacity/DESIGN.md`, `capacity/PHASE2.md`.
- **Serving, knobs and protocol:** `capacity/serving/` (`FEASIBILITY.md`, `README.md`, `trace.patch`, deploy yamls).
- **Client and analysis code:** `capacity/loadgen/`, `capacity/analysis/` (`OVERHEAD.md`, `LIVE_VALIDATION.md`).
- **Per-run results:** `capacity/phase2/{nemotron,haru}/RESULTS.md`, `capacity/phase2/nemotron/PROFILE.md`.
- **Statistics and figures:** `capacity/phase2/analysis/ANALYSIS.md` and `figures/`.
- **Raw data (42 GB, on the cluster):** `ccds-ai:~/fdb/capacity_runs/{phase1,phase2}`.
- **Re-running:** see the "Reproduction" sections of ANALYSIS.md and the serving README. The workers reported 35 passing
  tests (`pytest capacity -q`).
