# Phase-2 capacity analysis

Final snapshot after both runners completed their reports; all available completed attempts and exclusions are inventoried below.

## Data inventory

180 discovered runs; 173 included; 20141 usable 1 s windows; 4134 sessions.

Full run-by-run paths, factors, validity, exclusions, exact-host-wait counts and censoring counts are in `inventory.csv`. Raw data stayed on ccds-ai; only compact derived CSV/PNG files were copied.

| Model | Runs | Sessions | Observed-pass calls | Observed-fail calls | Censored inputs |
|---|---:|---:|---:|---:|---:|
| nemotron | 80 | 336 | 118 | 218 | 36674 |
| haru | 93 | 3798 | 558 | 3240 | 21031 |

Completed-run coverage by block:

| Model | Block | Included runs |
|---|---|---:|
| haru | B1 | 36 |
| haru | B1x | 8 |
| haru | B2 | 3 |
| haru | B3 | 21 |
| haru | phase1 | 25 |
| nemotron | B1 | 36 |
| nemotron | B2 | 3 |
| nemotron | B3 | 21 |
| nemotron | B4 | 0 |
| nemotron | phase1 | 20 |

Excluded runs: age-latejoin: admitted != requested; session errors; age-latejoin-retry: admitted != requested; session errors; profile-n1: B4 profiler instrumentation; descriptive evidence only, excluded from forecasting/capacity fits; profile-n4: B4 profiler instrumentation; descriptive evidence only, excluded from forecasting/capacity fits; profile-child-pyspy-r10-n1: ValueError: no real input frames; profile-child-python-n1: B4 profiler instrumentation; descriptive evidence only, excluded from forecasting/capacity fits; profile-child-python-n4: B4 profiler instrumentation; descriptive evidence only, excluded from forecasting/capacity fits

Only `warm-nemo-final-n*`, `warm-haru-phys-n*`, measured `knobs-*-n*`, and `contender-haru-*-n*` are eligible phase-1 sources. Cold/SMT exploratory runs, warm-up calls, trace-off runs and Haru MPS startup crashes are outside this inventory; unsupported startup configurations are not capacity failures. Manifest-valid phase-2 jitter runs use runner residual-lateness validity, keeping intended jitter in nominal-clock outcomes.

### Measurement contract

Features are available at the end of each wall-clock bin. Step durations are binned by completed t1, never their start; preceding-5 s feature summaries are causal. Load/count and session-age values use the latest completed bin, while service/sampler summaries use the trailing five bins; a late join therefore changes the count baseline immediately. Legacy phase-1 Nemotron runs without paced drain are output-censored at 60 s as required by FEASIBILITY.md; inputs unobserved by that boundary stay right-censored. Outcome frames are binned by actual completion time and stalls by actual playout due-time onset, with nominal schedule determining steady-input inclusion (age ≥10 s). D80/D160 use each session’s retrospective steady lag 5th-percentile floor only for labels, never as a feature. Stall B160 uses the full observed prefix to initialize playout. Rolling growth fits observed completed lag against scheduled input time, using completions available over the preceding 5 s. It therefore uses the same input-time units as the session capacity slope. A separate completion-clock rolling slope is retained as a diagnostic.

Nemotron outcomes use exact final codec frame_done timestamps (server-processing domain, excluding egress); Haru consistently uses verified per-input wire ordinals (client-audio domain). These domains are not pooled across models. Right-censored frames never become fabricated misses or negative future labels; horizon labels are unknown if there is no positive event and any future bin lacks observed steady completions for any active session. An observed-pass session meets D160 <1%, B160 <1/min and slope <1 ms/s on observed data; it is **not certified capacity** when any input is censored.

Exact host wait requires a frame_done joined to its step by identical stage/t1 and a known ws_recv; without frame identity, it remains missing. Host wait includes all upstream queuing/pipeline delay and alone cannot isolate host CPU service. CPU uses 100%=one core; process roles use trace PIDs and a documented fallback (root API, named orchestrator, otherwise engine). Missing role telemetry remains missing. GPU CSV local timezone offsets are explicitly applied before monotonic alignment. KV/utilisation policy occupancy uses stage-0 blocks; other real cache pools are separate per-stage features, and one-block codec placeholders are not treated as occupied GPU KV. Per-session backlog range/CV and minimum/CV completion rates are causal load-imbalance signatures, including intrinsic pipeline offsets (age mix can therefore change them without unfair scheduling). B4 instrumented profiling cohorts are inventoried but excluded from forecasting/capacity fits.

Reference N=1 lag floors are 3009.945 ms (Nemotron codec) and 15.565 ms (Haru audio). Nemotron includes the approximately three-second pipeline artifact described in FEASIBILITY.md; meeting excess-lag criteria does not establish low absolute conversational latency.

## Q1 — Same N, different outcome

Window failure means any D160 excess/stall event; session failure means violation of any of the three numerical criteria; a run fails if any observed session fails. Window effects below are standardized fail-minus-pass differences within each model/N, pooled by sample count; intervals resample whole runs (500 draws), not independent seconds. Partial first/last input bins are omitted from Q1 so a phase-offset tail does not masquerade as a load change. Window matching uses actual active N, including the pre/post late-join change. Variable-N runs and late-join whole-session summaries are excluded from fixed-N run/session contrasts and retained in condition tables. These are associations across controls, not causal effects of a single factor. Session/run effect samples and run-level factor logistic coefficients are in `q1_effects.csv` / `q1_factor_regression.csv`.

| Model | Feature | Difference (SD) | 95% run-bootstrap CI | Runs |
|---|---|---:|---:|---:|
| nemotron | stage0_full_batch_fraction | 1.675 | [1.008, 2.613] | 55 |
| nemotron | stage2_full_batch_fraction | 1.621 | [0.868, 2.570] | 55 |
| nemotron | stage1_full_batch_fraction | 1.618 | [0.824, 2.472] | 55 |
| nemotron | stage2_rows_mean | 1.566 | [0.798, 2.186] | 55 |
| nemotron | stage1_rows_mean | 1.563 | [0.793, 2.303] | 55 |
| nemotron | stage0_step_p50_ms | 1.558 | [0.712, 2.001] | 55 |
| nemotron | stage1_steps_per_period | -1.543 | [-2.080, -0.723] | 55 |
| nemotron | stage2_steps_per_period | -1.541 | [-2.044, -0.734] | 55 |
| haru | stage0_full_batch_fraction | 1.813 | [1.661, 1.972] | 84 |
| haru | stage0_rows_mean | 1.589 | [1.505, 1.838] | 84 |
| haru | stage0_rows_p50 | 1.550 | [1.456, 1.633] | 84 |
| haru | stage0_steps_per_period | -1.536 | [-1.778, -1.463] | 84 |
| haru | stage0_step_p50_ms | 1.531 | [1.439, 1.616] | 84 |
| haru | host_wait_p99_ms | 1.183 | [1.041, 1.646] | 79 |
| haru | stage0_step_p95_ms | 1.138 | [1.058, 1.385] | 84 |
| haru | thread_busy_fraction | -1.100 | [-1.371, -0.628] | 21 |

Within-N window contrasts at the knee (largest absolute effects; same run-bootstrap method):

| Model | Active N | Feature | Difference (SD) | 95% run-bootstrap CI | Runs |
|---|---:|---|---:|---:|---:|
| nemotron | 3 | engine_cpu_percent | -3.673 | [-4.805, -2.507] | 21 |
| nemotron | 3 | stage0_full_batch_fraction | 3.587 | [2.491, 5.202] | 21 |
| nemotron | 3 | stage1_rows_mean | 3.585 | [2.374, 4.658] | 21 |
| nemotron | 4 | stage1_trailing5_step_p95_ms | 0.881 | [0.635, 1.143] | 35 |
| nemotron | 4 | mean_age_s | 0.867 | [0.084, 1.159] | 35 |
| nemotron | 4 | session_backlog_cv | 0.864 | [0.633, 1.192] | 35 |
| haru | 24 | host_wait_p99_ms | 4.551 | [3.627, 9.129] | 2 |
| haru | 24 | stage0_full_batch_fraction | 4.546 | [4.307, 4.546] | 2 |
| haru | 24 | api_cpu_percent | 4.228 | [4.061, 6.133] | 2 |
| haru | 32 | stage0_full_batch_fraction | 3.909 | [3.153, 6.762] | 3 |
| haru | 32 | host_wait_p50_ms | 3.106 | [2.689, 5.136] | 2 |
| haru | 32 | host_wait_p99_ms | 2.884 | [2.284, 5.537] | 2 |
| haru | 36 | stage0_full_batch_fraction | 2.395 | [2.146, 2.826] | 2 |
| haru | 36 | api_cpu_percent | 2.345 | [2.276, 3.028] | 2 |
| haru | 36 | host_wait_p99_ms | 2.287 | [2.077, 3.755] | 2 |
| haru | 40 | host_wait_p99_ms | 2.051 | [1.874, 2.328] | 14 |
| haru | 40 | stage0_rows_mean | 1.901 | [1.737, 2.133] | 15 |
| haru | 40 | stage0_full_batch_fraction | 1.884 | [1.703, 2.084] | 15 |
| haru | 44 | stage0_full_batch_fraction | 1.671 | [1.604, 1.730] | 30 |
| haru | 44 | stage0_rows_mean | 1.648 | [1.577, 1.707] | 30 |
| haru | 44 | stage0_rows_p50 | 1.634 | [1.565, 1.699] | 30 |
| haru | 48 | stage0_steps_per_period | -1.593 | [-1.754, -1.396] | 20 |
| haru | 48 | stage0_full_batch_fraction | 1.493 | [1.296, 1.647] | 20 |
| haru | 48 | stage0_rows_mean | 1.493 | [1.302, 1.650] | 20 |
| haru | 52 | api_cpu_percent | 2.388 | [NA, NA] | 1 |
| haru | 52 | session_backlog_cv | 1.569 | [NA, NA] | 1 |
| haru | 52 | mean_age_s | 1.505 | [NA, NA] | 1 |

In the single phase-1 Nemotron N=4 grey-zone run (3/4 observed passing calls), maximum session-backlog spread is 1.000 frame at thinker stage 0 versus 12.000/12.000 frames at talker/codec stages 1/2. The uneven queue growth therefore emerges downstream of the thinker in this run; it does not by itself identify the scheduling or model-code mechanism. This is a case study, not an independent-replicate effect estimate.

Authoritative baseline knee check (observed pass / calls):

| Model | Run | Pass/calls |
|---|---|---:|
| nemotron | warm-nemo-final-n1 | 1/1 |
| nemotron | warm-nemo-final-n2 | 2/2 |
| nemotron | warm-nemo-final-n3 | 3/3 |
| nemotron | warm-nemo-final-n4 | 3/4 |
| nemotron | warm-nemo-final-n5 | 0/5 |
| haru | warm-haru-phys-n1 | 1/1 |
| haru | warm-haru-phys-n2 | 2/2 |
| haru | warm-haru-phys-n32 | 32/32 |
| haru | warm-haru-phys-n4 | 4/4 |
| haru | warm-haru-phys-n40 | 36/40 |
| haru | warm-haru-phys-n44 | 23/44 |
| haru | warm-haru-phys-n48 | 47/48 |
| haru | warm-haru-phys-n52 | 2/52 |
| haru | warm-haru-phys-n56 | 0/56 |

Phase-1 phase/jitter/content are constant, so their coefficients are unidentifiable. Phase-1 session age spans only short calls; simultaneous starts confound age with elapsed run time. Batch distributions count every completed raw step from compact per-bin row histograms; phase comparisons require B1 random-phase runs. Session-specific batch/step aggregates use decoded request membership (not frame identity); their within-N effects are available in the session rows of q1_effects.csv.


Run-level factor regression (ridge log odds per training SD; descriptive, with no causal identification from pooled phase-1/phase-2 differences):

| Model | Factor | Standardized log odds | Runs |
|---|---|---:|---:|
| nemotron | N | 2.644 | 80 |
| nemotron | random_phase | -0.603 | 80 |
| nemotron | jitter_gauss | -0.133 | 80 |
| nemotron | jitter_burst | 1.180 | 80 |
| nemotron | silent | 0.204 | 80 |
| nemotron | busy | 0.204 | 80 |
| nemotron | heterogeneous_clips | 0.129 | 80 |
| nemotron | late_join | -0.447 | 80 |
| nemotron | mean_session_age_s | 0.157 | 80 |
| nemotron | server_cores | -0.132 | 80 |
| nemotron | contender_duty | -0.004 | 80 |
| nemotron | mps_pct | 0.284 | 80 |
| haru | N | 1.554 | 93 |
| haru | random_phase | 0.026 | 93 |
| haru | jitter_gauss | 0.467 | 93 |
| haru | jitter_burst | 0.467 | 93 |
| haru | silent | 0.041 | 93 |
| haru | busy | 0.041 | 93 |
| haru | heterogeneous_clips | 0.810 | 93 |
| haru | late_join | 0.018 | 93 |
| haru | mean_session_age_s | 0.728 | 93 |
| haru | server_cores | -0.710 | 93 |
| haru | contender_duty | 0.502 | 93 |

Condition-level pass/miss/step summaries, including audio, phase, jitter, start pattern and server knobs, are in q1_condition_summary.csv. Haru B1x diagnostics were added by the coordinator after the strict-pass shift, including audio-matched N=40 and lower N=24/32/36 phase comparisons. They are exploratory and have fewer repeats. Audio mixture, call duration, source period and context age may be confounded; coefficients indicate association, not isolated causal effects.

Phase-2 knee and long-call conditions:

| Model | Block | N | Phase/jitter | Audio/start | Runs | Observed pass/calls | Mean D160 % | Mean session stage-0 p95 (ms) |
|---|---|---:|---|---|---:|---:|---:|---:|
| haru | B1 | 44 | aligned/burst:10:200 | fdb_clips/simultaneous | 2 | 0/88 | 21.632 | 112.400 |
| haru | B1 | 44 | aligned/gauss:10 | fdb_clips/simultaneous | 2 | 0/88 | 15.129 | 113.693 |
| haru | B1 | 44 | aligned/none | fdb_clips/simultaneous | 2 | 0/88 | 12.760 | 113.723 |
| haru | B1 | 44 | random/burst:10:200 | fdb_clips/simultaneous | 2 | 0/88 | 11.070 | 111.729 |
| haru | B1 | 44 | random/gauss:10 | fdb_clips/simultaneous | 2 | 0/88 | 5.905 | 108.991 |
| haru | B1 | 44 | random/none | fdb_clips/simultaneous | 2 | 0/88 | 6.112 | 110.575 |
| haru | B1x | 24 | aligned/none | fdb_clips/simultaneous | 1 | 24/24 | 0.141 | 63.966 |
| haru | B1x | 24 | random/none | fdb_clips/simultaneous | 1 | 24/24 | 0.045 | 21.336 |
| haru | B1x | 32 | aligned/none | fdb_clips/simultaneous | 1 | 1/32 | 1.701 | 82.047 |
| haru | B1x | 32 | random/none | fdb_clips/simultaneous | 1 | 30/32 | 0.845 | 29.293 |
| haru | B1x | 36 | aligned/none | fdb_clips/simultaneous | 1 | 0/36 | 3.017 | 92.294 |
| haru | B1x | 36 | random/none | fdb_clips/simultaneous | 1 | 0/36 | 1.246 | 32.555 |
| haru | B1x | 40 | aligned/none | phase1_looped/simultaneous | 2 | 0/80 | 8.123 | 102.961 |
| haru | B2 | 44 | aligned/none | fdb_clips/late_join:300 | 1 | 0/44 | 30.698 | 118.527 |
| haru | B2 | 44 | aligned/none | busy/simultaneous | 1 | 0/44 | 34.854 | 119.347 |
| haru | B2 | 44 | aligned/none | mostly_silent/simultaneous | 1 | 0/44 | 35.839 | 119.410 |
| nemotron | B1 | 4 | aligned/burst:10:200 | fdb_clips/simultaneous | 2 | 0/8 | 18.664 | 74.420 |
| nemotron | B1 | 4 | aligned/gauss:10 | fdb_clips/simultaneous | 2 | 3/8 | 4.036 | 73.035 |
| nemotron | B1 | 4 | aligned/none | fdb_clips/simultaneous | 2 | 3/8 | 20.236 | 75.725 |
| nemotron | B1 | 4 | random/burst:10:200 | fdb_clips/simultaneous | 2 | 1/8 | 5.791 | 73.975 |
| nemotron | B1 | 4 | random/gauss:10 | fdb_clips/simultaneous | 2 | 8/8 | 0.000 | 72.951 |
| nemotron | B1 | 4 | random/none | fdb_clips/simultaneous | 2 | 8/8 | 0.000 | 75.774 |
| nemotron | B2 | 4 | aligned/none | fdb_clips/late_join | 1 | 4/4 | 0.000 | 75.518 |
| nemotron | B2 | 4 | aligned/none | busy/simultaneous | 1 | 0/4 | 66.268 | 74.924 |
| nemotron | B2 | 4 | aligned/none | mostly_silent/simultaneous | 1 | 1/4 | 29.721 | 73.693 |


B4 provides complementary implementation evidence, excluded from forecasting fits: the unprofiled Nemotron thinker row-conditioned endpoint slope is 13.465 ms/added row, its N=4 main thread averages 97.9% of one core, and Python-only samples expose per-request perception and synchronizing host feedback. This supports serialized per-session work but does not partition CPU execution, GPU kernels and GPU waiting. Native profiling failed; see [the runner profile](../nemotron/PROFILE.md). Haru audio-matched N=40 diagnostics still fail strict criteria (including their first-60-second comparison), so the phase-1/phase-2 shift cannot be attributed to audio content or duration alone. Configured ceilings, client/process implementation and other source differences remain confounded; see [the Haru report](../haru/RESULTS.md).

## Q2 — Early warning

Each outer fold holds out an entire run. Inside its training runs, nested leave-one-run-out predictions produce calibration scores; every inner fit excludes both the outer test run and the inner calibration run. Negative inner out-of-fold scores set a strict >90th-percentile alarm threshold (ties may reduce alarm rate). The final model fits all outer training runs; outer test data never choose a threshold. Medians/scales are fit separately inside every inner/outer fit, and one-class fitting folds use a constant prevalence score. The primary count score is raw active N (a monotone, non-learned workload signal) with training-only alarm calibration; count_logistic is an additional unconstrained logistic sensitivity, so a fitted sign reversal cannot make the main count baseline artificially weak. The age projection fits stage-0 p95 = intercept + N + age + N×age on fitting runs and scores predicted step/native period. Stage-0 uses its pooled preceding-5 s completed-step p95 alone; multi-stage uses count, age, all stage batching/step, GPU, host, CPU, KV and queue features available in that model. Factors/cause, observed lag/floors, outcomes and future values are excluded from predictors. The primary deadline_event target is a proven D160 miss placed at scheduled input + retrospective session floor +160 ms, plus actual playout stall onset. Only observed matched frames prove misses; censored frames do not become fabricated events. Negative deadline bins require observed matches for every steady input whose deadline falls in that bin (bins before any eligible deadline are known negatives); unknown floors or pending eligible frames cannot certify negatives. Primary predictions begin after five completed feature bins, allowing startup history to predict the first steady miss. deadline_event_steady applies the same deadline clock but requires ≥15 s of history, isolating the startup-history choice. The legacy event target retains arrival-time labels and the ≥15 s history restriction as a separate sensitivity; their metrics/differences remain in the full CSVs. growth_event is separate. Two additional non-learned baselines alarm at backlog slope >0 frames/s over the preceding 5 s, or at the pooled completed-step p95 over the preceding 5 s >0.8×native frame period; their fixed-threshold realised FPR is reported directly.

Evaluation uses only currently event-free, observed windows, with complete future H-bin labels (positive events are known from any observed session; negatives require every active session observed in every bin). This tests future onset rather than persistent-event detection. Entire runs remain grouped, but leave-configuration-out robustness remains future work. AUROC/AP aggregate held-out predictions; AP should be compared with positive fraction. q2_metrics.csv also reports mean within-run ranking metrics to expose between-run load separation. Primary lead is the exact first deadline-crossing/stall-onset time minus the first alarm-bin end (growth events use bin-end time) within H seconds **before the first event**; report eligible/warned run counts to expose selection and missed warnings. Alarm and growth-event timing resolution is 1 s; deadline/stall onset retains its raw timestamp.

| Model | Target clock | H (s) | Predictor | Runs/windows | Positive fraction | AUROC | AUPRC | Test FPR | Recall | Median lead (s) | Eligible/warned onsets |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nemotron | deadline_event | 5 | count | 80/5086 | 0.138 | 0.634 | 0.201 | 0.036 | 0.157 | 4.421 | 53/22 |
| nemotron | deadline_event | 5 | count_logistic | 80/5086 | 0.138 | 0.498 | 0.175 | 0.036 | 0.157 | 4.421 | 53/22 |
| nemotron | deadline_event | 5 | count_age_projection | 80/5086 | 0.138 | 0.656 | 0.253 | 0.119 | 0.271 | 4.410 | 53/25 |
| nemotron | deadline_event | 5 | stage0 | 80/5086 | 0.138 | 0.564 | 0.198 | 0.111 | 0.216 | 4.387 | 53/28 |
| nemotron | deadline_event | 5 | multi_stage | 80/5086 | 0.138 | 0.651 | 0.242 | 0.105 | 0.280 | 4.256 | 53/31 |
| nemotron | deadline_event | 5 | backlog_slope_rule | 80/5086 | 0.138 | 0.561 | 0.167 | 0.302 | 0.437 | 4.213 | 53/49 |
| nemotron | deadline_event | 5 | stage0_ratio_rule | 80/5086 | 0.138 | 0.630 | 0.210 | 0.507 | 0.703 | 4.287 | 53/48 |
| nemotron | deadline_event | 10 | count | 80/4914 | 0.252 | 0.653 | 0.381 | 0.014 | 0.176 | 9.387 | 53/22 |
| nemotron | deadline_event | 10 | count_logistic | 80/4914 | 0.252 | 0.501 | 0.336 | 0.014 | 0.176 | 9.387 | 53/22 |
| nemotron | deadline_event | 10 | count_age_projection | 80/4914 | 0.252 | 0.673 | 0.439 | 0.127 | 0.345 | 9.295 | 53/27 |
| nemotron | deadline_event | 10 | stage0 | 80/4914 | 0.252 | 0.636 | 0.391 | 0.100 | 0.248 | 9.295 | 53/29 |
| nemotron | deadline_event | 10 | multi_stage | 80/4914 | 0.252 | 0.658 | 0.397 | 0.105 | 0.294 | 8.816 | 53/28 |
| nemotron | deadline_event | 10 | backlog_slope_rule | 80/4914 | 0.252 | 0.574 | 0.330 | 0.285 | 0.444 | 9.267 | 53/49 |
| nemotron | deadline_event | 10 | stage0_ratio_rule | 80/4914 | 0.252 | 0.681 | 0.406 | 0.483 | 0.699 | 9.277 | 53/48 |
| nemotron | deadline_event | 30 | count | 80/4168 | 0.389 | 0.737 | 0.594 | 0.002 | 0.157 | 9.479 | 53/22 |
| nemotron | deadline_event | 30 | count_logistic | 80/4168 | 0.389 | 0.596 | 0.533 | 0.002 | 0.157 | 9.479 | 53/22 |
| nemotron | deadline_event | 30 | count_age_projection | 80/4168 | 0.389 | 0.753 | 0.662 | 0.117 | 0.365 | 9.540 | 53/28 |
| nemotron | deadline_event | 30 | stage0 | 80/4168 | 0.389 | 0.742 | 0.673 | 0.099 | 0.346 | 10.012 | 53/33 |
| nemotron | deadline_event | 30 | multi_stage | 80/4168 | 0.389 | 0.727 | 0.659 | 0.117 | 0.388 | 9.529 | 53/36 |
| nemotron | deadline_event | 30 | backlog_slope_rule | 80/4168 | 0.389 | 0.601 | 0.536 | 0.244 | 0.483 | 15.212 | 53/53 |
| nemotron | deadline_event | 30 | stage0_ratio_rule | 80/4168 | 0.389 | 0.779 | 0.690 | 0.396 | 0.795 | 14.172 | 53/48 |
| nemotron | growth_event | 5 | count | 56/1788 | 0.775 | 0.748 | 0.877 | 0.000 | 0.001 | 1.000 | 1/1 |
| nemotron | growth_event | 5 | count_logistic | 56/1788 | 0.775 | 0.601 | 0.825 | 0.000 | 0.001 | 1.000 | 1/1 |
| nemotron | growth_event | 5 | count_age_projection | 56/1788 | 0.775 | 0.718 | 0.874 | 0.112 | 0.292 | 1.000 | 1/1 |
| nemotron | growth_event | 5 | stage0 | 56/1788 | 0.775 | 0.688 | 0.860 | 0.084 | 0.149 | 1.000 | 1/1 |
| nemotron | growth_event | 5 | multi_stage | 56/1788 | 0.775 | 0.804 | 0.934 | 0.047 | 0.573 | NA | 1/0 |
| nemotron | growth_event | 5 | backlog_slope_rule | 56/1788 | 0.775 | 0.493 | 0.789 | 0.079 | 0.237 | 1.000 | 1/1 |
| nemotron | growth_event | 5 | stage0_ratio_rule | 56/1788 | 0.775 | 0.786 | 0.892 | 0.161 | 0.589 | 1.000 | 1/1 |
| nemotron | growth_event | 10 | count | 56/1691 | 0.850 | 0.821 | 0.944 | 0.035 | 0.559 | 1.000 | 1/1 |
| nemotron | growth_event | 10 | count_logistic | 56/1691 | 0.850 | 0.669 | 0.920 | 0.035 | 0.559 | 1.000 | 1/1 |
| nemotron | growth_event | 10 | count_age_projection | 56/1691 | 0.850 | 0.781 | 0.945 | 0.055 | 0.562 | 1.000 | 1/1 |
| nemotron | growth_event | 10 | stage0 | 56/1691 | 0.850 | 0.826 | 0.956 | 0.035 | 0.745 | 1.000 | 1/1 |
| nemotron | growth_event | 10 | multi_stage | 56/1691 | 0.850 | 0.829 | 0.967 | 0.035 | 0.638 | NA | 1/0 |
| nemotron | growth_event | 10 | backlog_slope_rule | 56/1691 | 0.850 | 0.453 | 0.851 | 0.051 | 0.233 | 1.000 | 1/1 |
| nemotron | growth_event | 10 | stage0_ratio_rule | 56/1691 | 0.850 | 0.924 | 0.977 | 0.035 | 0.574 | 1.000 | 1/1 |
| nemotron | growth_event | 30 | count | 55/1316 | 0.894 | 0.815 | 0.960 | 0.000 | 0.526 | 1.000 | 1/1 |
| nemotron | growth_event | 30 | count_logistic | 55/1316 | 0.894 | 0.638 | 0.949 | 0.000 | 0.526 | 1.000 | 1/1 |
| nemotron | growth_event | 30 | count_age_projection | 55/1316 | 0.894 | 0.747 | 0.965 | 0.043 | 0.526 | 1.000 | 1/1 |
| nemotron | growth_event | 30 | stage0 | 55/1316 | 0.894 | 0.817 | 0.976 | 0.000 | 0.695 | 1.000 | 1/1 |
| nemotron | growth_event | 30 | multi_stage | 55/1316 | 0.894 | 0.778 | 0.971 | 0.000 | 0.616 | 1.000 | 1/1 |
| nemotron | growth_event | 30 | backlog_slope_rule | 55/1316 | 0.894 | 0.458 | 0.894 | 0.043 | 0.226 | 1.000 | 1/1 |
| nemotron | growth_event | 30 | stage0_ratio_rule | 55/1316 | 0.894 | 0.958 | 0.995 | 0.000 | 0.538 | 1.000 | 1/1 |
| haru | deadline_event | 5 | count | 93/6926 | 0.578 | 0.642 | 0.649 | 0.050 | 0.026 | 4.330 | 85/7 |
| haru | deadline_event | 5 | count_logistic | 93/6926 | 0.578 | 0.606 | 0.604 | 0.050 | 0.026 | 4.330 | 85/7 |
| haru | deadline_event | 5 | count_age_projection | 93/6926 | 0.578 | 0.657 | 0.667 | 0.109 | 0.182 | 4.070 | 85/10 |
| haru | deadline_event | 5 | stage0 | 93/6926 | 0.578 | 0.660 | 0.644 | 0.095 | 0.081 | 4.306 | 85/18 |
| haru | deadline_event | 5 | multi_stage | 93/6926 | 0.578 | 0.774 | 0.791 | 0.098 | 0.336 | 4.200 | 85/23 |
| haru | deadline_event | 5 | backlog_slope_rule | 93/6926 | 0.578 | 0.488 | 0.597 | 0.287 | 0.353 | 3.832 | 85/68 |
| haru | deadline_event | 5 | stage0_ratio_rule | 93/6926 | 0.578 | 0.661 | 0.646 | 0.320 | 0.555 | 4.322 | 85/43 |
| haru | deadline_event | 10 | count | 93/6612 | 0.750 | 0.693 | 0.823 | 0.056 | 0.028 | 9.110 | 85/7 |
| haru | deadline_event | 10 | count_logistic | 93/6612 | 0.750 | 0.650 | 0.779 | 0.056 | 0.028 | 9.110 | 85/7 |
| haru | deadline_event | 10 | count_age_projection | 93/6612 | 0.750 | 0.729 | 0.853 | 0.103 | 0.223 | 9.017 | 85/19 |
| haru | deadline_event | 10 | stage0 | 93/6612 | 0.750 | 0.701 | 0.817 | 0.091 | 0.105 | 5.954 | 85/27 |
| haru | deadline_event | 10 | multi_stage | 93/6612 | 0.750 | 0.883 | 0.956 | 0.102 | 0.657 | 6.892 | 85/30 |
| haru | deadline_event | 10 | backlog_slope_rule | 93/6612 | 0.750 | 0.463 | 0.764 | 0.267 | 0.348 | 8.262 | 85/73 |
| haru | deadline_event | 10 | stage0_ratio_rule | 93/6612 | 0.750 | 0.705 | 0.821 | 0.263 | 0.519 | 7.581 | 85/46 |
| haru | deadline_event | 30 | count | 93/5375 | 0.928 | 0.881 | 0.978 | 0.098 | 0.188 | 15.086 | 85/27 |
| haru | deadline_event | 30 | count_logistic | 93/5375 | 0.928 | 0.870 | 0.964 | 0.098 | 0.188 | 15.086 | 85/27 |
| haru | deadline_event | 30 | count_age_projection | 93/5375 | 0.928 | 0.883 | 0.974 | 0.098 | 0.527 | 11.735 | 85/38 |
| haru | deadline_event | 30 | stage0 | 93/5375 | 0.928 | 0.839 | 0.965 | 0.106 | 0.201 | 13.145 | 85/46 |
| haru | deadline_event | 30 | multi_stage | 93/5375 | 0.928 | 0.974 | 0.998 | 0.119 | 0.923 | 15.553 | 85/79 |
| haru | deadline_event | 30 | backlog_slope_rule | 93/5375 | 0.928 | 0.433 | 0.934 | 0.140 | 0.349 | 14.298 | 85/73 |
| haru | deadline_event | 30 | stage0_ratio_rule | 93/5375 | 0.928 | 0.844 | 0.968 | 0.114 | 0.483 | 15.081 | 85/60 |
| haru | growth_event | 5 | count | 75/2533 | 0.856 | 0.748 | 0.923 | 0.055 | 0.219 | 3.000 | 9/2 |
| haru | growth_event | 5 | count_logistic | 75/2533 | 0.856 | 0.698 | 0.902 | 0.055 | 0.219 | 3.000 | 9/2 |
| haru | growth_event | 5 | count_age_projection | 75/2533 | 0.856 | 0.620 | 0.833 | 0.071 | 0.007 | NA | 9/0 |
| haru | growth_event | 5 | stage0 | 75/2533 | 0.856 | 0.620 | 0.832 | 0.000 | 0.000 | NA | 9/0 |
| haru | growth_event | 5 | multi_stage | 75/2533 | 0.856 | 0.975 | 0.996 | 0.101 | 0.932 | 1.000 | 9/9 |
| haru | growth_event | 5 | backlog_slope_rule | 75/2533 | 0.856 | 0.455 | 0.834 | 0.077 | 0.174 | 1.000 | 9/5 |
| haru | growth_event | 5 | stage0_ratio_rule | 75/2533 | 0.856 | 0.672 | 0.886 | 0.392 | 0.608 | 1.000 | 9/4 |
| haru | growth_event | 10 | count | 74/2363 | 0.927 | 0.957 | 0.994 | 0.163 | 0.990 | 1.000 | 9/9 |
| haru | growth_event | 10 | count_logistic | 74/2363 | 0.927 | 0.948 | 0.993 | 0.163 | 0.990 | 1.000 | 9/9 |
| haru | growth_event | 10 | count_age_projection | 74/2363 | 0.927 | 0.923 | 0.978 | 0.145 | 0.965 | 1.000 | 9/9 |
| haru | growth_event | 10 | stage0 | 74/2363 | 0.927 | 0.931 | 0.980 | 0.163 | 0.991 | 1.000 | 9/9 |
| haru | growth_event | 10 | multi_stage | 74/2363 | 0.927 | 0.991 | 0.999 | 0.093 | 0.985 | 1.000 | 9/9 |
| haru | growth_event | 10 | backlog_slope_rule | 74/2363 | 0.927 | 0.224 | 0.883 | 0.058 | 0.169 | 1.000 | 9/5 |
| haru | growth_event | 10 | stage0_ratio_rule | 74/2363 | 0.927 | 0.938 | 0.990 | 0.070 | 0.618 | 1.000 | 9/4 |
| haru | growth_event | 30 | count | 69/1802 | 0.964 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 9/9 |
| haru | growth_event | 30 | count_logistic | 69/1802 | 0.964 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 9/9 |
| haru | growth_event | 30 | count_age_projection | 69/1802 | 0.964 | 0.992 | 1.000 | 0.281 | 0.983 | 1.000 | 9/9 |
| haru | growth_event | 30 | stage0 | 69/1802 | 0.964 | 1.000 | 1.000 | 0.172 | 1.000 | 1.000 | 9/9 |
| haru | growth_event | 30 | multi_stage | 69/1802 | 0.964 | 0.999 | 1.000 | 0.000 | 0.995 | 1.000 | 9/9 |
| haru | growth_event | 30 | backlog_slope_rule | 69/1802 | 0.964 | 0.194 | 0.942 | 0.000 | 0.172 | 1.000 | 9/5 |
| haru | growth_event | 30 | stage0_ratio_rule | 69/1802 | 0.964 | 1.000 | 1.000 | 0.000 | 0.617 | 1.000 | 9/4 |

Literal physical-rule operating points at H10 (no false-alarm calibration):

| Model | Rule | Realised FPR | Recall | Median lead (s) | Warned/eligible first onsets |
|---|---|---:|---:|---:|---:|
| nemotron | Predicted step > native frame period | 0.014 | 0.176 | 9.387 | 22/53 |
| nemotron | Observed stage-0 p95 >0.8 × native period | 0.483 | 0.699 | 9.277 | 48/53 |
| nemotron | Backlog slope >0 | 0.285 | 0.444 | 9.267 | 49/53 |
| haru | Predicted step > native frame period | 0.000 | 0.002 | 8.000 | 1/85 |
| haru | Observed stage-0 p95 >0.8 × native period | 0.263 | 0.519 | 7.581 | 46/85 |
| haru | Backlog slope >0 | 0.267 | 0.348 | 8.262 | 73/85 |

For learned predictors, the target is a **nominal 10% nested-calibration false-alarm rate**, not a guarantee of 10% on shifted held-out configurations; each lead time is reported beside its realised test FPR (fraction of negative 1 s windows, not independent paging episodes). Fixed heuristic thresholds have no nominal FPR. The lead-versus-FPR curve in q2_lead_fpr_curve.csv varies training-only target FPR from 0 to 100%, then plots the realised held-out FPR; no test labels set thresholds. No claim of advantage at a common *test* 10% FPR is supported unless those rates agree. Some first misses precede enough observed steady history, so no predictor can supply a measured lead for those runs under this protocol. AUROC uses each heuristic’s continuous backlog-slope or step/period score; its default alarm is the fixed >0 or >0.8 rule. No gradient-boosted ceiling was added.


Paired AUROC differences (multi-stage minus each baseline; 1,000 whole-run bootstrap draws):

| Model | Target clock | H (s) | Baseline | AUROC difference | 95% run-bootstrap CI | Paired runs/windows |
|---|---|---:|---|---:|---:|---:|
| nemotron | deadline_event | 5 | backlog_slope_rule | 0.090 | [-0.011, 0.196] | 80/5086 |
| nemotron | deadline_event | 5 | count | 0.018 | [-0.084, 0.114] | 80/5086 |
| nemotron | deadline_event | 5 | count_age_projection | -0.005 | [-0.108, 0.096] | 80/5086 |
| nemotron | deadline_event | 5 | count_logistic | 0.153 | [0.027, 0.259] | 80/5086 |
| nemotron | deadline_event | 5 | stage0 | 0.088 | [-0.030, 0.208] | 80/5086 |
| nemotron | deadline_event | 5 | stage0_ratio_rule | 0.021 | [-0.087, 0.131] | 80/5086 |
| nemotron | deadline_event | 10 | backlog_slope_rule | 0.084 | [-0.035, 0.212] | 80/4914 |
| nemotron | deadline_event | 10 | count | 0.005 | [-0.087, 0.095] | 80/4914 |
| nemotron | deadline_event | 10 | count_age_projection | -0.015 | [-0.109, 0.078] | 80/4914 |
| nemotron | deadline_event | 10 | count_logistic | 0.157 | [0.032, 0.267] | 80/4914 |
| nemotron | deadline_event | 10 | stage0 | 0.022 | [-0.080, 0.126] | 80/4914 |
| nemotron | deadline_event | 10 | stage0_ratio_rule | -0.023 | [-0.123, 0.085] | 80/4914 |
| nemotron | deadline_event | 30 | backlog_slope_rule | 0.126 | [0.012, 0.243] | 80/4168 |
| nemotron | deadline_event | 30 | count | -0.010 | [-0.083, 0.070] | 80/4168 |
| nemotron | deadline_event | 30 | count_age_projection | -0.026 | [-0.102, 0.054] | 80/4168 |
| nemotron | deadline_event | 30 | count_logistic | 0.130 | [0.016, 0.248] | 80/4168 |
| nemotron | deadline_event | 30 | stage0 | -0.015 | [-0.091, 0.068] | 80/4168 |
| nemotron | deadline_event | 30 | stage0_ratio_rule | -0.052 | [-0.133, 0.035] | 80/4168 |
| nemotron | growth_event | 5 | backlog_slope_rule | 0.312 | [0.141, 0.441] | 56/1788 |
| nemotron | growth_event | 5 | count | 0.056 | [-0.025, 0.180] | 56/1788 |
| nemotron | growth_event | 5 | count_age_projection | 0.086 | [0.007, 0.208] | 56/1788 |
| nemotron | growth_event | 5 | count_logistic | 0.204 | [0.105, 0.341] | 56/1788 |
| nemotron | growth_event | 5 | stage0 | 0.116 | [0.022, 0.278] | 56/1788 |
| nemotron | growth_event | 5 | stage0_ratio_rule | 0.018 | [-0.094, 0.255] | 56/1788 |
| nemotron | growth_event | 10 | backlog_slope_rule | 0.376 | [0.202, 0.532] | 56/1691 |
| nemotron | growth_event | 10 | count | 0.008 | [-0.050, 0.093] | 56/1691 |
| nemotron | growth_event | 10 | count_age_projection | 0.048 | [-0.007, 0.142] | 56/1691 |
| nemotron | growth_event | 10 | count_logistic | 0.161 | [0.008, 0.310] | 56/1691 |
| nemotron | growth_event | 10 | stage0 | 0.003 | [-0.051, 0.104] | 56/1691 |
| nemotron | growth_event | 10 | stage0_ratio_rule | -0.095 | [-0.194, 0.085] | 56/1691 |
| nemotron | growth_event | 30 | backlog_slope_rule | 0.320 | [0.170, 0.552] | 55/1316 |
| nemotron | growth_event | 30 | count | -0.037 | [-0.105, 0.039] | 55/1316 |
| nemotron | growth_event | 30 | count_age_projection | 0.031 | [-0.014, 0.107] | 55/1316 |
| nemotron | growth_event | 30 | count_logistic | 0.140 | [-0.002, 0.249] | 55/1316 |
| nemotron | growth_event | 30 | stage0 | -0.039 | [-0.173, 0.042] | 55/1316 |
| nemotron | growth_event | 30 | stage0_ratio_rule | -0.180 | [-0.325, 0.005] | 55/1316 |
| haru | deadline_event | 5 | backlog_slope_rule | 0.286 | [0.226, 0.347] | 93/6926 |
| haru | deadline_event | 5 | count | 0.132 | [0.082, 0.184] | 93/6926 |
| haru | deadline_event | 5 | count_age_projection | 0.117 | [0.068, 0.168] | 93/6926 |
| haru | deadline_event | 5 | count_logistic | 0.168 | [0.114, 0.228] | 93/6926 |
| haru | deadline_event | 5 | stage0 | 0.114 | [0.076, 0.160] | 93/6926 |
| haru | deadline_event | 5 | stage0_ratio_rule | 0.113 | [0.074, 0.159] | 93/6926 |
| haru | deadline_event | 10 | backlog_slope_rule | 0.421 | [0.356, 0.474] | 93/6612 |
| haru | deadline_event | 10 | count | 0.191 | [0.122, 0.269] | 93/6612 |
| haru | deadline_event | 10 | count_age_projection | 0.155 | [0.099, 0.217] | 93/6612 |
| haru | deadline_event | 10 | count_logistic | 0.233 | [0.155, 0.319] | 93/6612 |
| haru | deadline_event | 10 | stage0 | 0.182 | [0.129, 0.251] | 93/6612 |
| haru | deadline_event | 10 | stage0_ratio_rule | 0.178 | [0.125, 0.246] | 93/6612 |
| haru | deadline_event | 30 | backlog_slope_rule | 0.540 | [0.477, 0.589] | 93/5375 |
| haru | deadline_event | 30 | count | 0.092 | [0.016, 0.233] | 93/5375 |
| haru | deadline_event | 30 | count_age_projection | 0.091 | [0.022, 0.225] | 93/5375 |
| haru | deadline_event | 30 | count_logistic | 0.103 | [0.022, 0.247] | 93/5375 |
| haru | deadline_event | 30 | stage0 | 0.135 | [0.051, 0.272] | 93/5375 |
| haru | deadline_event | 30 | stage0_ratio_rule | 0.129 | [0.050, 0.265] | 93/5375 |
| haru | growth_event | 5 | backlog_slope_rule | 0.520 | [0.305, 0.695] | 75/2533 |
| haru | growth_event | 5 | count | 0.227 | [0.060, 0.425] | 75/2533 |
| haru | growth_event | 5 | count_age_projection | 0.355 | [0.078, 0.662] | 75/2533 |
| haru | growth_event | 5 | count_logistic | 0.276 | [0.078, 0.508] | 75/2533 |
| haru | growth_event | 5 | stage0 | 0.355 | [0.087, 0.665] | 75/2533 |
| haru | growth_event | 5 | stage0_ratio_rule | 0.303 | [0.072, 0.591] | 75/2533 |
| haru | growth_event | 10 | backlog_slope_rule | 0.767 | [0.672, 0.814] | 74/2363 |
| haru | growth_event | 10 | count | 0.034 | [-0.010, 0.160] | 74/2363 |
| haru | growth_event | 10 | count_age_projection | 0.068 | [-0.001, 0.265] | 74/2363 |
| haru | growth_event | 10 | count_logistic | 0.043 | [-0.009, 0.185] | 74/2363 |
| haru | growth_event | 10 | stage0 | 0.060 | [-0.009, 0.253] | 74/2363 |
| haru | growth_event | 10 | stage0_ratio_rule | 0.053 | [-0.009, 0.236] | 74/2363 |
| haru | growth_event | 30 | backlog_slope_rule | 0.805 | [0.746, 0.851] | 69/1802 |
| haru | growth_event | 30 | count | -0.001 | [-0.007, 0.000] | 69/1802 |
| haru | growth_event | 30 | count_age_projection | 0.006 | [-0.002, 0.019] | 69/1802 |
| haru | growth_event | 30 | count_logistic | -0.001 | [-0.007, 0.000] | 69/1802 |
| haru | growth_event | 30 | stage0 | -0.001 | [-0.007, 0.000] | 69/1802 |
| haru | growth_event | 30 | stage0_ratio_rule | -0.001 | [-0.007, 0.000] | 69/1802 |

No-jitter H10 sensitivity (same fitted predictors; held-out windows restricted to jitter=none):

| Model | Predictor | Runs/windows | AUROC | AUPRC | Realised FPR | Median lead (s) | Warned/eligible first onsets |
|---|---|---:|---:|---:|---:|---:|---:|
| nemotron | count | 56/3314 | 0.801 | 0.358 | 0.017 | 9.350 | 14/35 |
| nemotron | count_logistic | 56/3314 | 0.722 | 0.329 | 0.017 | 9.350 | 14/35 |
| nemotron | count_age_projection | 56/3314 | 0.815 | 0.415 | 0.125 | 9.287 | 18/35 |
| nemotron | stage0 | 56/3314 | 0.821 | 0.397 | 0.127 | 9.276 | 21/35 |
| nemotron | multi_stage | 56/3314 | 0.751 | 0.311 | 0.134 | 8.620 | 19/35 |
| nemotron | backlog_slope_rule | 56/3314 | 0.714 | 0.315 | 0.285 | 9.276 | 35/35 |
| nemotron | stage0_ratio_rule | 56/3314 | 0.820 | 0.399 | 0.491 | 9.277 | 34/35 |
| haru | count | 69/4806 | 0.707 | 0.793 | 0.064 | 9.110 | 7/61 |
| haru | count_logistic | 69/4806 | 0.678 | 0.748 | 0.064 | 9.110 | 7/61 |
| haru | count_age_projection | 69/4806 | 0.754 | 0.824 | 0.118 | 9.023 | 16/61 |
| haru | stage0 | 69/4806 | 0.729 | 0.789 | 0.092 | 6.766 | 17/61 |
| haru | multi_stage | 69/4806 | 0.914 | 0.961 | 0.089 | 6.954 | 28/61 |
| haru | backlog_slope_rule | 69/4806 | 0.469 | 0.728 | 0.259 | 8.716 | 58/61 |
| haru | stage0_ratio_rule | 69/4806 | 0.734 | 0.794 | 0.263 | 9.012 | 34/61 |

No-jitter H10 paired AUROC differences (multi-stage minus baseline):

| Model | Baseline | Difference | 95% run-bootstrap CI |
|---|---|---:|---:|
| nemotron | backlog_slope_rule | 0.036 | [-0.068, 0.138] |
| nemotron | count | -0.051 | [-0.151, 0.054] |
| nemotron | count_age_projection | -0.064 | [-0.151, 0.028] |
| nemotron | count_logistic | 0.028 | [-0.109, 0.170] |
| nemotron | stage0 | -0.070 | [-0.187, 0.050] |
| nemotron | stage0_ratio_rule | -0.069 | [-0.180, 0.045] |
| haru | backlog_slope_rule | 0.444 | [0.379, 0.502] |
| haru | count | 0.206 | [0.134, 0.301] |
| haru | count_age_projection | 0.160 | [0.097, 0.236] |
| haru | count_logistic | 0.235 | [0.154, 0.342] |
| haru | stage0 | 0.184 | [0.121, 0.269] |
| haru | stage0_ratio_rule | 0.179 | [0.118, 0.263] |

All pairwise differences are in q2_auc_differences.csv. Resampling holds fitted out-of-fold predictions fixed and resamples entire runs with replacement, paired across policies on common windows. This captures run clustering conditional on the fitted models, not the additional uncertainty of refitting models or changing configurations. A CI containing zero does not support a ranking advantage; multiple comparisons are exploratory and unadjusted.
H10 positive-run support: Nemotron 53 runs (0 one-class fitting folds); Haru 85 runs. A single positive run cannot train and independently test its failure signature in the same fold.

### Forecasting with at least 15 seconds of history

The following sensitivity excludes startup predictions. Thresholds still use nested training-only calibration; lead medians condition on warned onsets.

| Model | Predictor | AUROC | AUPRC | Realised FPR | Warned/eligible first onsets | Median lead (s) |
|---|---|---:|---:|---:|---:|---:|
| nemotron | count | 0.605 | 0.291 | 0.006 | 6/36 | 3.390 |
| nemotron | stage0 | 0.574 | 0.304 | 0.101 | 15/36 | 8.512 |
| nemotron | multi_stage | 0.574 | 0.293 | 0.106 | 12/36 | 5.964 |
| haru | count | 0.757 | 0.894 | 0.051 | 5/59 | 7.110 |
| haru | stage0 | 0.773 | 0.891 | 0.095 | 14/59 | 7.758 |
| haru | multi_stage | 0.862 | 0.957 | 0.100 | 16/59 | 6.212 |

| Model | Multi-stage minus baseline | AUROC difference | 95% run-bootstrap CI |
|---|---|---:|---:|
| nemotron | count | -0.032 | [-0.142, 0.074] |
| nemotron | stage0 | -0.001 | [-0.131, 0.117] |
| haru | count | 0.105 | [0.059, 0.168] |
| haru | stage0 | 0.089 | [0.056, 0.132] |

## Q3 — Cause attribution

Labels are induced interventions (baseline, ≤4 server cores = host-starved, contender >0 = GPU-contended, combination = both), not independently proven bottlenecks. B3 results are separate from exploratory phase-1 proxies. One feature mean per run is classified while holding out every run with the same cores/duty configuration. The flat model uses one-vs-rest four-class ridge logistic regression; missing held-out classes are marked unsupported. The compositional model fits separate host-intervention and GPU-intervention logistic signatures and maps the two predicted bits to four causes. It can test a held-out combined intervention learned from host-only and GPU-only configurations, but assumes signatures compose. Its support flag requires the held-out bit values to exist in training. Early diagnoses require the same predicted cause with uncalibrated score ≥0.7 for three consecutive 1 s decisions on trailing 5 s features; only the first sustained diagnosis counts, even if wrong, so truth never chooses a favorable lead time; this is intervention recognition, not proof that the intervention was the limiting resource.


**B3 haru / four_class**

| True cause → Predicted | Baseline | Host | GPU | Both | Unsupported |
|---|---:|---:|---:|---:|---:|
| baseline | 0 | 3 | 0 | 0 | 3 |
| host-starved | 3 | 6 | 0 | 0 | 0 |
| GPU-contended | 1 | 0 | 3 | 2 | 0 |
| both | 0 | 0 | 3 | 0 | 3 |

**B3 haru / host_gpu_bits**

| True cause → Predicted | Baseline | Host | GPU | Both | Unsupported |
|---|---:|---:|---:|---:|---:|
| baseline | 0 | 3 | 0 | 0 | 0 |
| host-starved | 3 | 6 | 0 | 0 | 0 |
| GPU-contended | 0 | 0 | 6 | 0 | 0 |
| both | 0 | 0 | 2 | 1 | 0 |

**B3 nemotron / four_class**

| True cause → Predicted | Baseline | Host | GPU | Both | Unsupported |
|---|---:|---:|---:|---:|---:|
| baseline | 0 | 3 | 0 | 0 | 3 |
| host-starved | 6 | 0 | 0 | 3 | 0 |
| GPU-contended | 3 | 0 | 2 | 1 | 0 |
| both | 0 | 3 | 0 | 0 | 3 |

**B3 nemotron / host_gpu_bits**

| True cause → Predicted | Baseline | Host | GPU | Both | Unsupported |
|---|---:|---:|---:|---:|---:|
| baseline | 1 | 2 | 0 | 0 | 0 |
| host-starved | 3 | 1 | 0 | 5 | 0 |
| GPU-contended | 1 | 0 | 5 | 0 | 0 |
| both | 0 | 2 | 0 | 1 | 0 |

All confusion matrices, including the phase-1 proxy, are in q3_confusion.csv. Unsupported flat-model rows remain in the matrix and are separately counted; they cannot demonstrate unseen-class generalization.

| Model | Source | Classifier | Supported/all runs | Accuracy on supported runs |
|---|---|---|---:|---:|
| haru | B3 | four_class | 15/21 | 0.600 |
| haru | B3 | host_gpu_bits | 21/21 | 0.619 |
| haru | phase1_proxy | four_class | 13/13 | 0.462 |
| haru | phase1_proxy | host_gpu_bits | 13/13 | 0.462 |
| nemotron | B3 | four_class | 15/21 | 0.133 |
| nemotron | B3 | host_gpu_bits | 21/21 | 0.381 |
| nemotron | phase1_proxy | four_class | 4/7 | 0.500 |
| nemotron | phase1_proxy | host_gpu_bits | 4/7 | 0.500 |

Largest mean absolute standardized logistic weights (descriptive, across held-configuration fits):

| Model | Source | Classifier | Cause | Leading features |
|---|---|---|---|---|
| haru | B3 | four_class | GPU-contended | thread_busy_fraction (1.449), gpu_power_w (0.860), gpu_util (0.773) |
| haru | B3 | four_class | baseline | thread_busy_fraction (2.011), gpu_power_w (0.717), sm_clock_mhz (0.510) |
| haru | B3 | four_class | both | thread_busy_fraction (1.672), gpu_power_w (0.879), min_session_processed_fps (0.525) |
| haru | B3 | four_class | host-starved | thread_busy_fraction (1.625), gpu_power_w (0.825), min_session_processed_fps (0.733) |
| haru | B3 | host_gpu_bits | GPU_signature | gpu_power_w (1.220), gpu_util (0.894), sm_clock_mhz (0.828) |
| haru | B3 | host_gpu_bits | host_signature | thread_busy_fraction (2.497), engine_cpu_percent (0.478), api_cpu_percent (0.444) |
| haru | phase1_proxy | four_class | GPU-contended | stage0_step_p50_ms (0.447), stage0_rows_p50 (0.441), gpu_power_w (0.417) |
| haru | phase1_proxy | four_class | baseline | session_processed_fps_cv (1.133), stage0_steps_per_period (0.843), stage0_rows_p50 (0.779) |
| haru | phase1_proxy | four_class | host-starved | session_processed_fps_cv (1.609), gpu_power_w (0.883), stage0_session_backlog_range (0.698) |
| haru | phase1_proxy | host_gpu_bits | GPU_signature | stage0_step_p50_ms (0.447), stage0_rows_p50 (0.441), gpu_power_w (0.417) |
| haru | phase1_proxy | host_gpu_bits | host_signature | session_processed_fps_cv (1.609), gpu_power_w (0.883), stage0_session_backlog_range (0.698) |
| nemotron | B3 | four_class | GPU-contended | sm_clock_mhz (1.267), gpu_power_w (1.177), gpu_util (0.858) |
| nemotron | B3 | four_class | baseline | thread_busy_fraction (1.204), gpu_power_w (0.824), sm_clock_mhz (0.824) |
| nemotron | B3 | four_class | both | thread_busy_fraction (1.110), gpu_power_w (0.965), stage0_session_backlog_range (0.505) |
| nemotron | B3 | four_class | host-starved | gpu_power_w (1.181), thread_busy_fraction (1.031), api_cpu_percent (0.981) |
| nemotron | B3 | host_gpu_bits | GPU_signature | gpu_power_w (1.590), sm_clock_mhz (1.267), gpu_util (0.960) |
| nemotron | B3 | host_gpu_bits | host_signature | thread_busy_fraction (1.559), api_cpu_percent (0.729), sm_clock_mhz (0.653) |
| nemotron | phase1_proxy | four_class | baseline | stage2_step_p50_ms (0.551), stage2_trailing5_step_p95_ms (0.442), stage2_step_p95_ms (0.400) |
| nemotron | phase1_proxy | four_class | host-starved | stage2_step_p50_ms (0.551), stage2_trailing5_step_p95_ms (0.442), stage2_step_p95_ms (0.400) |
| nemotron | phase1_proxy | host_gpu_bits | GPU_signature | host_wait_p50_ms (0.000), host_wait_p99_ms (0.000), api_cpu_percent (0.000) |
| nemotron | phase1_proxy | host_gpu_bits | host_signature | stage2_step_p50_ms (0.551), stage2_trailing5_step_p95_ms (0.442), stage2_step_p95_ms (0.400) |

Pre-miss cause timing (correct supported diagnoses / all eligible observed-onset runs, including unsupported folds):

| Model | Source | Classifier | Correct / eligible pre-miss first diagnoses | Median lead (s) |
|---|---|---|---:|---:|
| nemotron | B3 | four_class | 4/16 | 63.636 |
| nemotron | B3 | host_gpu_bits | 6/16 | 50.293 |
| nemotron | phase1_proxy | four_class | 1/3 | 8.335 |
| nemotron | phase1_proxy | host_gpu_bits | 1/3 | 8.335 |
| haru | B3 | four_class | 7/21 | 16.337 |
| haru | B3 | host_gpu_bits | 7/21 | 19.694 |
| haru | phase1_proxy | four_class | 0/11 | NA |
| haru | phase1_proxy | host_gpu_bits | 5/11 | 10.752 |

## Q4 — Policy back-of-envelope

Baseline fixed count caps: Nemotron N=3; Haru N=32.
The fixed count cap is the largest tested authoritative-baseline N for which every session passes the **observed-data** thresholds (censoring caveat above). A replay point admits/refuses the whole offered cohort at its measured N; it does not simulate partially admitting the cohort or interpolate a new N. Step admission uses pooled stage-0 step p95 over the first five steady seconds <0.8×native period. Illustrative KV/util thresholds are KV<0.9 and GPU utilization<90%; these are assumptions, not tuned optimal thresholds. These pilot rules require running the cohort and are diagnostics for a future admission decision, not counterfactual measurements of a new call.

| Model | Policy | Measured cohorts | Admitted cohorts | Failing calls in accepted cohorts | Passing calls in refused cohorts |
|---|---|---:|---:|---:|---:|
| nemotron | fixed_count | 80 | 23 | 14 | 68 |
| nemotron | stage0_pilot | 80 | 22 | 11 | 67 |
| nemotron | KV_util_pilot | 80 | 77 | 212 | 5 |
| nemotron | multi_stage | 56 | 48 | 76 | 9 |
| haru | fixed_count | 93 | 12 | 33 | 414 |
| haru | stage0_pilot | 93 | 53 | 1703 | 339 |
| haru | KV_util_pilot | 93 | 82 | 2752 | 1 |
| haru | multi_stage | 76 | 60 | 1833 | 90 |

Per-replica-type/N details are in `q4_policy_replay.csv`; `q4_replica_caps.csv` gives the largest measured N accepted per rule/replica type, not an interpolated capacity. A KV cap is weakly supported because GPU pools are preallocated and occupancy is not a per-session admission measure. The multi-stage pilot diagnostic uses no alarms across five held-out H10 forecasts at seconds 14–18; it is unknown unless all five event-free forecasts exist. It covers only a selected subset of cohorts. Multi-stage optimal caps and B3 per-replica counterfactual call counts are **not identified** by these observational forecasts: no measured admission intervention or sufficiently dense per-configuration N sweep exists yet. Reporting a chosen N or saved/refused calls for that rule would invent unsupported counterfactuals.


B3 per-replica cap choices or measured bounds:

| Model | Cores / contender % | Offered N | Fixed count | KV/util pilot | Stage-0 pilot | Multi-stage pilot |
|---|---|---:|---|---|---|---|
| haru | 1 / 0.0 | 44 | 32 | 44 | <43 under monotone-cap assumption; lower N unmeasured | unknown; pilot unavailable |
| haru | 16 / 0.0 | 44 | 32 | 44 | 44 | 43 |
| haru | 16 / 25.0 | 44 | 32 | <43 under monotone-cap assumption; lower N unmeasured | <43 under monotone-cap assumption; lower N unmeasured | 43 |
| haru | 16 / 50.0 | 44 | 32 | <43 under monotone-cap assumption; lower N unmeasured | <43 under monotone-cap assumption; lower N unmeasured | unknown; pilot unavailable |
| haru | 2 / 0.0 | 44 | 32 | 44 | 44 | <43 under monotone-cap assumption; lower N unmeasured |
| haru | 2 / 25.0 | 44 | 32 | <43 under monotone-cap assumption; lower N unmeasured | <43 under monotone-cap assumption; lower N unmeasured | 44 |
| haru | 4 / 0.0 | 44 | 32 | 44 | 44 | <43 under monotone-cap assumption; lower N unmeasured |
| nemotron | 1 / 0.0 | 4 | 3 | 4 | <3 under monotone-cap assumption; lower N unmeasured | <3 under monotone-cap assumption; lower N unmeasured |
| nemotron | 16 / 0.0 | 4 | 3 | 4 | 3 | 3 |
| nemotron | 16 / 25.0 | 4 | 3 | 4 | 3 | 3 |
| nemotron | 16 / 50.0 | 4 | 3 | <3 under monotone-cap assumption; lower N unmeasured | <3 under monotone-cap assumption; lower N unmeasured | 4 |
| nemotron | 2 / 0.0 | 4 | 3 | 4 | 3 | 4 |
| nemotron | 2 / 25.0 | 4 | 3 | 4 | 3 | 4 |
| nemotron | 4 / 0.0 | 4 | 3 | 4 | 3 | 3 |

Pilot caps are the largest tested N accepted in every available repeat; a rejected minimum tested load supplies only an upper bound under an explicit monotone hard-cap abstraction; non-monotone pilot decisions leave the sequential cap unidentified, and missing pilots remain unknown. The fixed cap is exact as a policy parameter, but its outcomes are unknown when that load was not measured on the replica (notably Haru cap 32 versus B3 loads 43/44). q4_b3_supported_bounds.csv gives mean failing calls at the chosen load only when that exact load was measured, the number refused under an explicit hard-cap assumption, and bounds on unnecessary refusals. A refusal is demonstrably unnecessary only when all measured full-load calls pass; otherwise the bound is 0 to the number refused. These comparisons assume exchangeable clips/seeds and stationary replicas, and do not identify individual-call counterfactuals.

## What this means for the research question

The measured answer is model-dependent. At H=10 s, Haru's combined host/queue/batching/service predictor improves held-run AUROC over count by 0.191 [0.122, 0.269] and over stage-0 p95 by 0.182 [0.129, 0.251] (95% paired run-bootstrap intervals); its AUROC/AUPRC is 0.883/0.956. At realised negative-window FPR 10.16%, it warns 30/85 eligible first onsets with median lead 6.89 s among warned runs; the no-jitter sensitivity retains a positive ranking difference. Nemotron's corresponding AUROC differences are 0.005 [-0.087, 0.095] versus count and 0.022 [-0.080, 0.126] versus stage 0, so these data do not demonstrate a ranking gain; its multi-stage FPR is 10.45% and coverage 28/53 with conditional median lead 8.82 s. Stage-resolved queues localize downstream imbalance in the phase-1 Nemotron grey-zone case, but held-configuration four-cause classification remains unreliable: the compositional classifier gets 13/21 Haru and 8/21 Nemotron B3 runs correct. These results support useful warning information beyond count or one step-time summary for Haru on this measured distribution, with incomplete onset coverage; they do not establish reliable cross-model cause diagnosis or successful corrective action. The measured policy grid cannot identify a safe new cap for every degraded replica, and no action was executed or timed.

## Limitations

Phase-1 offers mostly one short call cohort per configuration; seconds and sessions are correlated, bootstrap intervals are unreliable with few contributing runs, and validation does not erase hardware/configuration confounding. Configured session ceilings also change across source pools (phase-1 Nemotron 16 / Haru 64 versus phase-2 block-specific ceilings), so a pooled same-active-N comparison does not isolate audio or arrival factors. One RTX PRO 6000 Blackwell GPU type and two models do not establish broader generality. B1 injected 200 ms bursts directly contribute nominal-clock deadline violations; predicting those events does not alone establish resource-exhaustion prediction or that extra GPU capacity would help. The no-jitter sensitivity retains the same fitted predictors and changes only held-out evaluation. Completed-frame selection and substantial right-censoring limit failure visibility; session-floor labels are retrospective and processing vs audio domains differ. Host wait can include intrinsic pipeline depth; engine wall steps include CPU scheduling and synchronization, not isolated GPU kernels. Batch composition changes with the knob. The contender couples scheduling to power and clock (not a pure GPU share), MPS is a different cap and Haru lower-MPS startup fails. Incomplete per-thread/role tracing and missing Haru exact frame-step identities constrain attribution. Phase-1 short calls cannot identify long-context capacity decline; B2 longer calls remain a small number of trajectories. No routing, migration or scaling action was executed or timed, so warning lead does not by itself establish successful intervention. 


Haru has one inference engine; the multi-stage name denotes the combined media/host/GPU/queue feature set, so this comparison does not isolate the value of adding another GPU stage. The stage-0 baseline uses p95 alone: a gain may come from host wait, batching, load age or queue information rather than stage multiplicity. Bootstrap intervals condition on fitted predictions and this shared set of runs; reused phase-1 reference pools are not independent deployment replications. Long B2 streams include clip exhaustion/zero padding, and the two GPU lanes can use different physical devices of the same type. An event is any individual D160 miss/stall, which is stricter than the session capacity gate of <1% misses. Retrospective per-session floors make the target useful for this study but require an independently specified floor estimator in a deployed controller.

## Reproduction

CPU-only extraction: `srun -p 4RTXq -c 16 --mem=64G --time=01:00:00 ~/fdb/omni-venv/bin/python features.py --root ~/fdb/capacity_runs --out DERIVED`.
Analysis: `python analyze.py --data DERIVED --out REPORT_DIR`; add `--figures` where matplotlib is available. Only derived CSVs and PNGs need transfer. No GPU jobs are submitted by this pipeline.

Figures: [step time vs N](figures/step_time_vs_N.png), [raw batch rows at the knee](figures/batch_rows_knee_by_phase.png), [H10 ROC](figures/early_warning_ROC.png), [warning lead times](figures/warning_lead_times.png), [lead vs realised FPR](figures/lead_time_vs_FPR.png), [cause signatures](figures/cause_signature.png), [call-age step time](figures/call_age_step_time.png), [knee backlog imbalance](figures/knee_backlog_imbalance.png).

Validation: `pytest capacity -q` — 35 passed. Final statistical fitting ran in a CPU-only Slurm allocation; raw data and per-run caches remained on ccds-ai. `finalize_report.py --out REPORT_DIR` adds this cross-question interpretation from the compact final results.
