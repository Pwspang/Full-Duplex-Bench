# Frame deadline forecasting analysis

Run raw extraction on ccds-ai in a CPU-only allocation. The existing Omni venv needs only NumPy for extraction and NumPy/SciPy for statistics; matplotlib is optional and can render compact derived data on the workstation.

```bash
export PATH=/cm/local/apps/slurm/24.11/bin:$PATH
export SLURM_CONF=/cm/shared/apps/slurm/etc/slurm/slurm.conf
export CAP_ANALYSIS_WORKERS=12 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
srun -p 4RTXq -c 16 --mem=64G --time=01:00:00 \
  ~/fdb/omni-venv/bin/python ~/fdb/capacity/phase2/analysis/features.py \
  --reuse --root ~/fdb/capacity_runs --out ~/fdb/capacity_runs/phase2_derived
srun -p 4RTXq -c 16 --mem=64G --time=01:00:00 \
  ~/fdb/omni-venv/bin/python ~/fdb/capacity/phase2/analysis/analyze.py \
  --data ~/fdb/capacity_runs/phase2_derived --out ~/fdb/capacity_runs/phase2_derived
```

Copy only derived `.csv`, `.csv.gz`, `.md` and `.png` files. Render figures with:

```bash
python analyze.py --data DERIVED --out REPORT_DIR --figures-only
pytest capacity -q
```

`features.py` discovers only authoritative phase-1 scaling/knob cohorts and phase-2 `*/runs.csv` entries. Reused B1/B2 control paths are deduplicated to prevent cross-validation leakage. Run manifest validity overrides raw-lateness checks so intended jitter is retained. Both runners' trace and sampler layouts are supported, including the Haru original-pool GPU power/clock and B3 thread files.

`features.csv.gz` has 1 s windows, `sessions.csv.gz` has session outcomes and request-membership batch/step aggregates, and `inventory.csv` records raw paths and exclusions. A session `observed_pass` is conditional on completed inputs; `certifiable` additionally requires no right-censored frames. Legacy phase-1 Nemotron without paced drain is output-censored at 60 s according to FEASIBILITY.md. Haru always uses client-audio outcomes; Nemotron uses codec-processing outcomes. Host wait is missing unless a frame completion can be joined to its exact step.

The report separates measured forecasting, induced-cause classification, and retrospective policy diagnostics. A diagnostic replay is not a measured counterfactual capacity curve. Missing horizons and unsupported held-out cause classes are retained as unknown, not scored as successes.

Q2 now uses nested leave-one-run-out calibration within each outer held-run fold. The final outer model fits every training run; only inner out-of-fold negative scores choose its thresholds. `q2_thresholds.csv.gz` preserves training-only operating points, and `q2_lead_fpr_curve.csv` reports lead and onset coverage beside the realised held-out FPR across target rates. Fixed `backlog_slope_rule` (>0 frames/s over the preceding 5 s) and `stage0_ratio_rule` (>0.8×native period) are additional non-learned baselines.

`q2_auc_differences.csv` contains every pairwise AUROC difference with paired 1,000-draw whole-run bootstrap intervals on common test windows. These are conditional on fitted out-of-fold predictions, rather than a refit bootstrap. Intervals containing zero do not support an advantage.

Q3 reports both flat four-class and compositional host/GPU signature classifiers. All runs in a cores/duty configuration are held out together. A compositional classifier can infer the combined intervention from host-only and GPU-only training configurations; the flat model explicitly marks unseen classes unsupported. Pre-miss cause lead uses the first sustained (three decisions, score ≥0.7) alarm regardless of whether it is correct, avoiding truth-selected alarm times.

`--reuse` caches derived completed-run records under the cluster output `.run_cache/` using a source-path, manifest-factor and extractor-code hash. Do not copy this cache to the workstation. Only refresh manifests every 15–20 minutes.

The stage-time predictor and fixed step/period heuristic use the exact pooled completed-step p95 from the last five seconds. That quantile is computed in `features.py` from raw step durations and is not averaged again. `kv_usage_fraction` refers to stage 0; other real cache pools have separate stage fields, and codec one-block placeholders are excluded. Per-session backlog spread and completion-rate dispersion provide additional causal imbalance signals. B4 profiling runs remain in the inventory but are excluded from primary forecasting/capacity fits.

For a complete refresh in one CPU allocation, run `run_snapshot.py --root ~/fdb/capacity_runs --out DERIVED` with the same environment variables. It enforces the minimum 15-minute manifest interval and records code/data provenance in `SNAPSHOT.json`; add `--final` after both runners finish. Plot eight figures with `analyze.py --data DERIVED --out REPORT_DIR --figures-only`. B3 policy bounds and known/unknown call risks are in `q4_b3_supported_bounds.csv`; loads below the measured grid are never extrapolated.

The primary `deadline_event_in_next_H` target places a proven observed D160 miss at `t_sched + lag_floor + 160 ms` and a stall at actual playout onset. This avoids borrowing warning time from the packet's later arrival. Startup features can predict from the first completed five-second history, while target frames still exclude the first 10 s. Negative labels require complete observed matches for the inputs whose deadlines fall in a bin; right-censored inputs and unknown floors cannot certify healthy labels. `deadline_event_steady` restricts the same clock to ≥15 s of history, and `event` retains arrival-clock labels as separate sensitivities. Both remain in the full Q2 CSVs.

The main count predictor scores raw current N monotonically; `count_logistic` is an unconstrained sensitivity, so an accidental fitted sign reversal cannot weaken the main baseline. Current count and age react immediately to a late join; service and sampler statistics summarize the preceding five seconds. The literal analytic rule `predicted step > native frame period` is also reported in `q2_physical_operating_points.csv`, alongside the fixed backlog and 0.8×period rules.

Rolling growth uses lag versus scheduled-input time, fitted from completions available during the last five seconds, matching DESIGN.md's ms/s units. The completion-time slope remains a separately named diagnostic. `SNAPSHOT.json` records the analysis environment, source hashes, CPU affinity and owned Slurm job ID; no GPU is requested by these commands.

After the final snapshot, run `python finalize_report.py --out REPORT_DIR` once to add the cross-question interpretation and bounded B4/source-pool discussion. This uses only compact derived tables, preserves the statistical source hashes, and records the discussion source/report hashes separately in `SNAPSHOT.json`. Regenerate the statistical report before reapplying this final editorial pass. The submitted report was checked with `pytest capacity -q` (35 tests).

`source_sha256` identifies the code executed for the final statistical fit. `plot_source_sha256` identifies the subsequently rendered plotting source; its only subsequent change suppresses nonexistent all-missing Haru stage legend entries. `report_source_sha256` identifies the final narrative/table pass.
