# Client self-overhead, workstation

Each case sends 60 s of real-time 80 ms float32 input, random frame phases, no injected jitter, seed 42, and receives one PCM16 output per processed frame. The client uses P=4 or P=8 worker processes pinned one per CPU (0-3 / 0-7); the mock uses disjoint CPUs 16-23, a=0.2 ms, b=c=0, no trace or API busy loop. uvloop and gzip level 1 compact event/CSV logging are enabled. Input is synthetic silence, so pre-encoding is negligible; recorded audio cache expansion occurs before the run and is excluded from the CPU measurement.

| Client cores | Sessions | Send lateness p50 ms | p99 ms | max ms | Worker CPU % | CPU s |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 16 | 0.472 | 1.710 | 6.635 | 11.0 | 7.01 |
| 4 | 64 | 0.351 | 1.531 | 7.512 | 32.2 | 20.48 |
| 4 | 128 | 0.340 | 1.393 | 12.676 | 57.7 | 36.75 |
| 4 | 256 | 0.307 | 1.455 | 9.340 | 103.5 | 65.90 |
| 8 | 16 | 0.414 | 1.730 | 11.421 | 11.9 | 7.60 |
| 8 | 64 | 0.356 | 1.524 | 6.002 | 37.7 | 24.01 |
| 8 | 128 | 0.343 | 1.421 | 8.566 | 66.0 | 42.02 |
| 8 | 256 | 0.337 | 1.417 | 9.726 | 117.9 | 75.06 |

CPU % is the sum of worker process CPU seconds divided by elapsed worker lifetime (100% = one CPU). The denominator includes about 3.3 s of connection/start lead and 0.3 s drain; CPU during the 60 s send interval is therefore roughly 6% higher than shown. Parent preparation/merge CPU and mock CPU are excluded. Each worker health record contains wall/monotonic anchors and actual affinity. The recorded runtime code hashes are in the archived per-run run.json files; subsequent changes added timeout/close-code robustness and an explicit active-send CPU estimate without changing the normal send path.

All eight cases meet the design p99 <2 ms condition, though rare maxima exceed 2 ms. Four cores suffice for the largest tested N=256: **one client core per 64 sessions is a demonstrated ratio at N=256**. Reserve at least four client cores for up to 256 sessions with this tested configuration; this experiment does not establish that a single-core N=64 run meets the threshold. Eight cores do not improve p99 materially at these loads, and no minimum below four cores was tested. Repeat with real audio, session configuration, selected phase/jitter and event traffic before phase 2; do not infer a linear minimum-core scaling law from these two CPU allocations.

Environment: Linux workstation, 32 allowed logical CPUs, Python 3.12.3. The trials are sequential, one sample per point. The mock knee sweep ran concurrently on separate CPUs 8-11 (client) and 24-27 (mock), so these results include ordinary shared-host contention.

Reproduce each point (replace N, CORES, and the new output path):

```bash
python capacity/loadgen/mock_server.py --port 18765 --cpus 16-23 --a-ms .2 --b-ms 0
python capacity/loadgen/run_load.py --url ws://127.0.0.1:18765/v1/realtime \
  --sessions N -P CORES --client-cpus 0-$((CORES-1)) --duration 60 \
  --audio synthetic --phase random --seed 42 --open-timeout 3 --drain .3 --output NEW_RUN
```

Compact measurements are saved as `overhead_results.json` next to this report. Raw compressed logs are archived on the cluster at `~/fdb/capacity_runs/client_overhead/`; temporary workstation copies are under `/tmp/capacity-overhead/`. They are not committed or required by the analysis.
