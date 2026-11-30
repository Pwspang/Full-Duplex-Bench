# Haru phase 2 results

Completed: 68 measured attempts across 68 authorized configurations; 68 valid, 0 invalid.

Haru frame period is 133⅓ ms. D160 and B160 retain the requested 160 ms threshold/buffer. All clients and servers share node08 monotonic time and use physically disjoint allocated cores. MPS remains 100%; GPU factors use the calibrated neighbour. Raw data stays at `ccds-ai:~/fdb/capacity_runs/phase2/haru-b{1,2,3}/`. See [RUN_NOTES.md](RUN_NOTES.md) for exact protocol, authorized residual-jitter validity, warm-ups, and attribution.

A “valid” experiment has residual client p99 ≤2 ms, full admission, no session errors, and worker exit codes of zero. Pending frames are reported separately and prevent a call from passing capacity. Shared analysis retains its raw-lateness client gate for injected jitter; the tables use the coordinator-approved residual health gate. “Pass” counts session D160 <1%, B160 <1/min, slope <1 ms/s, and zero steady censoring; invalid experiments are descriptive only. Pass/N is a per-call count; the pooled run gate in summary.json can differ. CPU percentages use 100% per physical core. Engine CPU is all non-API descendants; step timing is host wall service. Backlog is appends minus engine completions at real-end / each session’s observation end; wire right-censor counts are retained separately in compact metrics.

## B1

| Run | Factors (N; phase; jitter; start; audio; seconds; cores; duty%; seed) | Valid | Admitted | Pass/N | D160 miss % | B160 stalls/min | Slope min/max ms/s | Step p50/p95 ms | Rows p50/p95 | Host wait p50/p99 ms | API / engine CPU p95 % | GPU util p50 % | Backlog real/observed | Wire right-censored | Raw/residual lateness p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b1-n40-aligned-none-fdb_clips-c16-d0-s1-a1 | 40; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 40 | 0/40 | 7.21 | 0.00 | 0.51/0.77 | 45.02/99.67 | 15.00/39.00 | 23.67/251.01 | 45.21/104.90 | 79.00 | 2/0 | 0 | 1.38/1.38 |
| b1-n40-aligned-none-fdb_clips-c16-d0-s2-a1 | 40; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 40 | 0/40 | 8.01 | 0.00 | 0.62/0.79 | 42.27/99.80 | 14.00/39.00 | 21.90/232.53 | 45.60/104.90 | 77.00 | 0/0 | 0 | 1.34/1.34 |
| b1-n40-aligned-gauss_10-fdb_clips-c16-d0-s1-a1 | 40; aligned; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 40 | 0/40 | 3.95 | 0.00 | 0.10/0.27 | 35.47/84.19 | 11.00/33.00 | 11.79/170.61 | 40.30/103.55 | 81.00 | 0/0 | 0 | 23.35/1.27 |
| b1-n40-aligned-gauss_10-fdb_clips-c16-d0-s2-a1 | 40; aligned; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 40 | 0/40 | 4.47 | 0.00 | 0.18/0.35 | 36.14/90.95 | 11.00/35.95 | 12.46/174.17 | 45.16/100.70 | 77.00 | 0/0 | 0 | 23.65/1.28 |
| b1-n40-aligned-burst_10_200-fdb_clips-c16-d0-s1-a1 | 40; aligned; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 40 | 0/40 | 10.70 | 0.00 | 0.23/0.49 | 44.66/100.80 | 15.00/40.00 | 24.28/213.28 | 45.85/104.95 | 78.00 | 0/0 | 0 | 200.28/1.39 |
| b1-n40-aligned-burst_10_200-fdb_clips-c16-d0-s2-a1 | 40; aligned; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 40 | 0/40 | 11.27 | 0.00 | 0.44/0.68 | 44.53/101.12 | 15.00/40.00 | 23.95/269.53 | 45.47/105.10 | 78.00 | 100/0 | 0 | 200.24/1.33 |
| b1-n40-random-none-fdb_clips-c16-d0-s1-a1 | 40; random; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 40 | 0/40 | 3.04 | 0.00 | 0.19/0.27 | 35.36/38.29 | 11.00/12.00 | 17.97/148.91 | 40.20/109.95 | 85.00 | 0/0 | 0 | 1.17/1.17 |
| b1-n40-random-none-fdb_clips-c16-d0-s2-a1 | 40; random; none; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 40 | 0/40 | 2.11 | 0.00 | 0.11/0.18 | 33.96/43.30 | 10.00/14.00 | 19.54/121.37 | 45.10/109.90 | 83.00 | 0/0 | 0 | 1.13/1.13 |
| b1-n40-random-gauss_10-fdb_clips-c16-d0-s1-a1 | 40; random; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 40 | 0/40 | 2.92 | 0.00 | 0.13/0.24 | 33.94/40.31 | 10.00/13.00 | 18.31/132.19 | 44.65/109.90 | 84.00 | 0/0 | 0 | 23.49/1.22 |
| b1-n40-random-gauss_10-fdb_clips-c16-d0-s2-a1 | 40; random; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 40 | 0/40 | 2.67 | 0.00 | 0.08/0.17 | 33.13/41.98 | 10.00/14.00 | 18.23/138.55 | 45.10/110.00 | 85.00 | 0/0 | 0 | 23.63/1.21 |
| b1-n40-random-burst_10_200-fdb_clips-c16-d0-s1-a1 | 40; random; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 40 | 0/40 | 6.45 | 0.00 | 0.10/0.24 | 35.69/52.58 | 11.00/18.00 | 19.43/161.14 | 45.10/110.00 | 84.00 | 0/0 | 0 | 200.00/1.15 |
| b1-n40-random-burst_10_200-fdb_clips-c16-d0-s2-a1 | 40; random; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 40 | 0/40 | 6.48 | 0.00 | 0.02/0.12 | 33.72/50.95 | 10.00/17.55 | 20.34/162.07 | 40.10/109.90 | 84.00 | 0/0 | 0 | 200.00/1.15 |
| b1-n44-aligned-none-fdb_clips-c16-d0-s1-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 44 | 0/44 | 13.41 | 0.00 | 0.34/0.60 | 66.00/113.40 | 24.00/44.00 | 31.04/275.69 | 60.00/105.90 | 85.00 | 42/0 | 0 | 1.32/1.32 |
| b1-n44-aligned-none-fdb_clips-c16-d0-s2-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 44 | 0/44 | 12.11 | 0.00 | 0.40/0.57 | 64.21/112.92 | 23.00/44.00 | 28.10/218.97 | 50.66/105.91 | 84.00 | 23/0 | 0 | 1.33/1.33 |
| b1-n44-aligned-gauss_10-fdb_clips-c16-d0-s1-a1 | 44; aligned; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 44 | 0/44 | 16.28 | 0.00 | 0.76/1.16 | 59.80/112.88 | 21.00/44.00 | 30.83/348.06 | 60.20/105.50 | 85.00 | 87/0 | 0 | 23.49/1.30 |
| b1-n44-aligned-gauss_10-fdb_clips-c16-d0-s2-a1 | 44; aligned; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 44 | 0/44 | 13.98 | 0.00 | 0.33/0.66 | 59.46/112.71 | 21.00/44.00 | 31.07/269.92 | 60.10/106.46 | 85.00 | 28/0 | 0 | 23.64/1.29 |
| b1-n44-aligned-burst_10_200-fdb_clips-c16-d0-s1-a1 | 44; aligned; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 44 | 0/44 | 21.42 | 0.00 | 0.50/0.96 | 67.86/111.65 | 25.00/44.00 | 31.83/311.77 | 58.03/106.45 | 86.00 | 0/0 | 0 | 200.39/1.37 |
| b1-n44-aligned-burst_10_200-fdb_clips-c16-d0-s2-a1 | 44; aligned; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 44 | 0/44 | 21.84 | 0.00 | 0.62/1.02 | 67.93/112.08 | 25.00/44.00 | 32.03/317.90 | 59.72/106.10 | 86.00 | 56/0 | 0 | 200.29/1.39 |
| b1-n44-random-none-fdb_clips-c16-d0-s1-a1 | 44; random; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 44 | 0/44 | 6.12 | 0.00 | 0.21/0.47 | 44.30/54.36 | 15.00/19.00 | 22.62/238.85 | 45.10/110.00 | 87.00 | 0/0 | 0 | 1.19/1.19 |
| b1-n44-random-none-fdb_clips-c16-d0-s2-a1 | 44; random; none; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 44 | 0/44 | 6.10 | 0.00 | 0.39/0.62 | 43.97/54.48 | 15.00/19.00 | 24.69/236.49 | 45.00/109.90 | 86.00 | 4/0 | 0 | 1.14/1.14 |
| b1-n44-random-gauss_10-fdb_clips-c16-d0-s1-a1 | 44; random; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 44 | 0/44 | 5.23 | 0.00 | 0.21/0.43 | 44.71/54.51 | 15.00/19.00 | 24.62/176.27 | 45.00/110.10 | 86.00 | 99/0 | 0 | 23.44/1.23 |
| b1-n44-random-gauss_10-fdb_clips-c16-d0-s2-a1 | 44; random; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 44 | 0/44 | 6.58 | 0.00 | 0.19/0.27 | 42.77/54.40 | 14.00/19.00 | 24.21/236.56 | 50.00/110.00 | 87.00 | 115/0 | 0 | 23.68/1.20 |
| b1-n44-random-burst_10_200-fdb_clips-c16-d0-s1-a1 | 44; random; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 44 | 0/44 | 10.45 | 0.00 | 0.24/0.44 | 44.95/92.95 | 15.00/36.00 | 27.11/234.46 | 45.40/110.00 | 86.00 | 87/0 | 0 | 200.01/1.17 |
| b1-n44-random-burst_10_200-fdb_clips-c16-d0-s2-a1 | 44; random; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 44 | 0/44 | 11.69 | 0.00 | 0.29/0.43 | 44.92/100.38 | 15.00/39.00 | 27.51/231.73 | 45.10/110.00 | 86.00 | 0/0 | 0 | 200.01/1.16 |
| b1-n48-aligned-none-fdb_clips-c16-d0-s1-a1 | 48; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 48 | 0/48 | 32.12 | 0.00 | 1.45/1.99 | 77.56/121.61 | 29.00/48.00 | 47.59/371.59 | 63.97/107.70 | 86.00 | 36/0 | 0 | 1.47/1.47 |
| b1-n48-aligned-none-fdb_clips-c16-d0-s2-a1 | 48; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 48 | 0/48 | 29.33 | 0.00 | 0.59/1.07 | 85.79/122.17 | 33.00/48.00 | 40.30/313.96 | 59.95/105.80 | 86.00 | 33/0 | 0 | 1.35/1.35 |
| b1-n48-aligned-gauss_10-fdb_clips-c16-d0-s1-a1 | 48; aligned; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 48 | 0/48 | 31.38 | 0.00 | 1.18/1.63 | 107.33/124.60 | 42.00/48.00 | 53.66/348.31 | 64.39/107.15 | 84.00 | 48/0 | 0 | 23.52/1.26 |
| b1-n48-aligned-gauss_10-fdb_clips-c16-d0-s2-a1 | 48; aligned; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 48 | 0/48 | 35.31 | 0.00 | 1.27/1.93 | 94.84/122.85 | 37.00/48.00 | 52.03/383.96 | 78.63/107.75 | 85.00 | 33/0 | 0 | 23.70/1.28 |
| b1-n48-aligned-burst_10_200-fdb_clips-c16-d0-s1-a1 | 48; aligned; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 48 | 0/48 | 42.89 | 0.00 | 0.92/1.39 | 100.40/122.83 | 40.00/48.00 | 63.40/322.40 | 70.68/108.25 | 85.00 | 38/0 | 0 | 200.44/1.42 |
| b1-n48-aligned-burst_10_200-fdb_clips-c16-d0-s2-a1 | 48; aligned; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 48 | 0/48 | 38.98 | 0.00 | 0.93/1.45 | 91.51/121.52 | 36.00/48.00 | 55.17/342.35 | 68.82/107.80 | 86.00 | 192/0 | 0 | 200.40/1.42 |
| b1-n48-random-none-fdb_clips-c16-d0-s1-a1 | 48; random; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 48 | 0/48 | 15.09 | 0.00 | 0.96/1.28 | 66.29/121.50 | 24.00/48.00 | 40.74/370.24 | 50.00/110.00 | 86.00 | 0/0 | 0 | 1.14/1.14 |
| b1-n48-random-none-fdb_clips-c16-d0-s2-a1 | 48; random; none; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 48 | 0/48 | 14.88 | 0.00 | 0.65/1.13 | 67.10/121.78 | 24.00/48.00 | 39.43/297.50 | 54.95/110.00 | 86.00 | 0/0 | 0 | 1.13/1.13 |
| b1-n48-random-gauss_10-fdb_clips-c16-d0-s1-a1 | 48; random; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 48 | 0/48 | 16.09 | 0.00 | 0.82/1.19 | 65.29/121.39 | 24.00/48.00 | 40.56/332.80 | 50.00/110.05 | 86.00 | 0/0 | 0 | 23.52/1.21 |
| b1-n48-random-gauss_10-fdb_clips-c16-d0-s2-a1 | 48; random; gauss:10; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 48 | 0/48 | 20.74 | 0.00 | 1.27/1.63 | 71.90/123.73 | 26.00/48.00 | 49.07/412.51 | 54.90/110.00 | 85.00 | 0/0 | 0 | 23.66/1.22 |
| b1-n48-random-burst_10_200-fdb_clips-c16-d0-s1-a1 | 48; random; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 48 | 0/48 | 24.93 | 0.00 | 1.20/1.58 | 69.43/122.04 | 25.50/48.00 | 48.59/401.11 | 50.05/109.80 | 86.00 | 125/0 | 0 | 200.01/1.14 |
| b1-n48-random-burst_10_200-fdb_clips-c16-d0-s2-a1 | 48; random; burst:10:200; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 48 | 0/48 | 20.96 | 0.00 | 0.52/0.72 | 63.62/120.43 | 23.00/48.00 | 42.48/289.50 | 50.10/109.90 | 87.00 | 0/0 | 0 | 200.01/1.16 |

## B1x

| Run | Factors (N; phase; jitter; start; audio; seconds; cores; duty%; seed) | Valid | Admitted | Pass/N | D160 miss % | B160 stalls/min | Slope min/max ms/s | Step p50/p95 ms | Rows p50/p95 | Host wait p50/p99 ms | API / engine CPU p95 % | GPU util p50 % | Backlog real/observed | Wire right-censored | Raw/residual lateness p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b1x-n40-aligned-none-phase1_looped-c16-d0-s1-a1 | 40; aligned; none; simultaneous; phase1_looped; 120; 16; 0; 1 | 1 | 40 | 0/40 | 9.72 | 0.00 | 0.60/0.81 | 43.32/102.34 | 14.00/40.00 | 25.41/264.17 | 49.95/105.00 | 80.00 | 38/0 | 0 | 1.36/1.36 |
| b1x-n40-aligned-none-phase1_looped-c16-d0-s2-a1 | 40; aligned; none; simultaneous; phase1_looped; 120; 16; 0; 2 | 1 | 40 | 0/40 | 6.52 | 0.00 | 0.39/0.56 | 39.91/98.96 | 13.00/39.00 | 14.31/228.96 | 44.60/101.25 | 77.00 | 0/0 | 0 | 1.32/1.32 |
| b1x-n24-aligned-none-fdb_clips-c16-d0-s1-a1 | 24; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 24 | 24/24 | 0.14 | 0.00 | -0.04/0.13 | 38.71/63.74 | 11.00/23.00 | 10.90/24.86 | 25.35/70.10 | 50.50 | 0/0 | 0 | 1.37/1.37 |
| b1x-n24-random-none-fdb_clips-c16-d0-s1-a1 | 24; random; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 24 | 24/24 | 0.05 | 0.00 | -0.01/0.01 | 17.31/22.22 | 3.00/5.00 | 9.30/20.74 | 30.00/105.30 | 82.00 | 0/0 | 0 | 1.17/1.17 |
| b1x-n32-aligned-none-fdb_clips-c16-d0-s1-a1 | 32; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 32 | 1/32 | 1.70 | 0.00 | -0.04/0.22 | 31.71/81.49 | 9.00/31.00 | 11.30/116.14 | 40.00/90.20 | 65.00 | 0/0 | 0 | 1.35/1.35 |
| b1x-n32-random-none-fdb_clips-c16-d0-s1-a1 | 32; random; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 32 | 30/32 | 0.84 | 0.15 | 0.07/0.10 | 22.80/33.20 | 5.00/10.00 | 12.06/35.81 | 35.10/105.45 | 83.00 | 32/0 | 0 | 1.15/1.15 |
| b1x-n36-aligned-none-fdb_clips-c16-d0-s1-a1 | 36; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 36 | 0/36 | 3.02 | 0.00 | 0.10/0.28 | 24.50/90.49 | 5.00/35.00 | 11.22/149.77 | 40.16/99.90 | 70.00 | 0/0 | 0 | 1.25/1.25 |
| b1x-n36-random-none-fdb_clips-c16-d0-s1-a1 | 36; random; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 36 | 0/36 | 1.25 | 0.00 | 0.03/0.07 | 28.62/35.29 | 8.00/11.00 | 15.24/69.65 | 40.00/109.05 | 84.00 | 0/0 | 0 | 1.17/1.17 |

B1x diagnostics were authorized by the coordinator after the N=40 strict-pass shift. They use the same node08 GPU UUID `63d33329-85fa-bbd2-6be9-185c4267833a` as the phase-1 reference; the audio-matched runs retain the phase-2 client. The phase-1 N=40 reference used max_sessions=64 and 60 s calls; B1/B1x/B2 use max_sessions=48 as PHASE2 requires, and B3 uses 44. Client implementation and process grouping also differ from phase 1, so the audio diagnostic does not reproduce the complete phase-1 configuration.

| Shared-audio diagnostic | Full 10–120 s pass/N | Full D160 miss % | 10–60 s pass/N | 10–60 s D160 miss % |
| --- | --- | --- | --- | --- |
| b1x-n40-aligned-none-phase1_looped-c16-d0-s1-a1 | 0/40 | 9.72 | 0/40 | 3.59 |
| b1x-n40-aligned-none-phase1_looped-c16-d0-s2-a1 | 0/40 | 6.52 | 1/40 | 1.90 |

## B2

| Run | Factors (N; phase; jitter; start; audio; seconds; cores; duty%; seed) | Valid | Admitted | Pass/N | D160 miss % | B160 stalls/min | Slope min/max ms/s | Step p50/p95 ms | Rows p50/p95 | Host wait p50/p99 ms | API / engine CPU p95 % | GPU util p50 % | Backlog real/observed | Wire right-censored | Raw/residual lateness p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b2-n44-aligned-none-busy-c16-d0-s1-a1 | 44; aligned; none; simultaneous; busy; 480; 16; 0; 1 | 1 | 44 | 0/44 | 34.85 | 2.36 | 0.86/1.01 | 76.20/118.43 | 28.00/44.00 | 40.39/1044.49 | 89.56/107.40 | 85.00 | 62/0 | 0 | 1.35/1.35 |
| b2-n44-aligned-none-mostly_silent-c16-d0-s1-a1 | 44; aligned; none; simultaneous; mostly_silent; 480; 16; 0; 1 | 1 | 44 | 0/44 | 35.84 | 1.65 | 0.79/0.94 | 76.16/118.89 | 28.00/44.00 | 42.60/1017.88 | 88.25/106.40 | 84.00 | 367/0 | 0 | 1.29/1.29 |
| b2-n44-aligned-none-fdb_clips-c16-d0-s1-latejoin-a1 | 44; aligned; none; late_join:300; fdb_clips; 420; 16; 0; 1 | 1 | 44 | 0/44 | 30.39 | 2.23 | 0.77/1.52 | 69.40/117.66 | 25.00/44.00 | 35.89/854.92 | 86.20/106.50 | 84.00 | 0/0 | 0 | 1.42/1.42 |

Age tables bin steps by step-start time and lag by scheduled-input time, relative to the original group. Speaking fraction is the mean of one-second received non-silent-PCM activity fractions. B2(d) control reuses B1 N=44, aligned, no jitter, fdb_clips, seed 1, 120 s with the same persistent server.

| Run | Original-group age window s | Step p50/p95 ms | Rows p50 | Rows=44 step p50/p95 ms (count) | KV used p50 / total | Lag p50/p99 ms | Speaking fraction mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b2-n44-aligned-none-busy-c16-d0-s1-a1 | 10–120 | 60.57/111.24 | 22.00 | 111.17/112.40 (181) | 221.00/819.00 | 159.90/497.64 | 0.31 |
| b2-n44-aligned-none-busy-c16-d0-s1-a1 | 120–240 | 84.42/113.36 | 32.00 | 112.39/115.31 (394) | 353.00/819.00 | 168.62/850.89 | 0.25 |
| b2-n44-aligned-none-busy-c16-d0-s1-a1 | 240–300 | 78.65/114.43 | 29.00 | 113.58/115.12 (226) | 441.00/819.00 | 171.56/990.52 | 0.25 |
| b2-n44-aligned-none-busy-c16-d0-s1-a1 | 300–360 | 71.44/116.14 | 26.00 | 114.35/118.32 (213) | 485.00/819.00 | 172.14/1183.36 | 0.25 |
| b2-n44-aligned-none-busy-c16-d0-s1-a1 | 360–420 | 83.41/119.96 | 31.00 | 117.38/121.44 (244) | 573.00/819.00 | 211.55/1340.06 | 0.25 |
| b2-n44-aligned-none-busy-c16-d0-s1-a1 | 420–480 | 101.60/120.51 | 37.00 | 118.91/120.97 (282) | 617.00/819.00 | 456.27/1497.62 | 0.31 |
| b2-n44-aligned-none-mostly_silent-c16-d0-s1-a1 | 10–120 | 62.49/111.27 | 22.00 | 110.80/113.27 (210) | 221.00/819.00 | 160.02/507.11 | 0.42 |
| b2-n44-aligned-none-mostly_silent-c16-d0-s1-a1 | 120–240 | 76.31/115.49 | 28.00 | 112.18/117.21 (393) | 353.00/819.00 | 168.69/839.13 | 0.49 |
| b2-n44-aligned-none-mostly_silent-c16-d0-s1-a1 | 240–300 | 72.44/117.31 | 26.00 | 115.91/118.11 (202) | 441.00/819.00 | 177.63/1018.57 | 0.47 |
| b2-n44-aligned-none-mostly_silent-c16-d0-s1-a1 | 300–360 | 88.82/119.45 | 33.00 | 118.35/120.34 (238) | 485.00/819.00 | 239.30/1158.31 | 0.45 |
| b2-n44-aligned-none-mostly_silent-c16-d0-s1-a1 | 360–420 | 88.24/119.41 | 33.00 | 117.97/120.39 (249) | 573.00/819.00 | 213.04/1272.37 | 0.44 |
| b2-n44-aligned-none-mostly_silent-c16-d0-s1-a1 | 420–480 | 97.56/120.15 | 36.00 | 119.13/120.82 (253) | 617.00/819.00 | 245.24/1472.77 | 0.45 |
| b2-n44-aligned-none-fdb_clips-c16-d0-s1-latejoin-a1 | 10–120 | 58.02/107.73 | 21.00 | —/— (0) | 216.00/819.00 | 158.71/494.83 | 0.38 |
| b2-n44-aligned-none-fdb_clips-c16-d0-s1-latejoin-a1 | 120–240 | 67.52/109.76 | 25.00 | —/— (0) | 345.00/819.00 | 163.24/768.21 | 0.51 |
| b2-n44-aligned-none-fdb_clips-c16-d0-s1-latejoin-a1 | 240–300 | 62.99/113.99 | 22.00 | —/— (0) | 431.00/819.00 | 169.73/976.30 | 0.47 |
| b2-n44-aligned-none-fdb_clips-c16-d0-s1-latejoin-a1 | 300–360 | 85.23/118.42 | 31.00 | 117.54/119.10 (226) | 478.00/819.00 | 208.93/1099.14 | 0.46 |
| b2-n44-aligned-none-fdb_clips-c16-d0-s1-latejoin-a1 | 360–420 | 86.15/119.55 | 32.00 | 118.46/120.07 (244) | 566.00/819.00 | 245.55/1295.38 | 0.46 |

### Late-join session comparison

| Session group | Actual start after original epoch s | Steady exposure s | Lag p50 ms | Lag p99 ms | D160 miss % | Lag slope ms/s |
| --- | --- | --- | --- | --- | --- | --- |
| Fresh `s00043` | 300.82 | 110.0 | 286.91 | 1275.07 | 48.97 | 1.52 |
| 43 aged calls (range) | 0 | 410.00–410.00 | 165.70–169.14 | 1091.11–1171.66 | 29.59–30.83 | 0.77–0.92 |
Matched steady observation window, original ages 310.823–420.000 s: fresh lag p50/p99 293.57/1275.13 ms; aged calls pooled 209.76/1266.48 ms. The fresh call was scheduled to open at 300 s; its first input followed handshake completion, so its real-input end was 420.823 s versus the aged group’s 420 s.

## B3

| Run | Factors (N; phase; jitter; start; audio; seconds; cores; duty%; seed) | Valid | Admitted | Pass/N | D160 miss % | B160 stalls/min | Slope min/max ms/s | Step p50/p95 ms | Rows p50/p95 | Host wait p50/p99 ms | API / engine CPU p95 % | GPU util p50 % | Backlog real/observed | Wire right-censored | Raw/residual lateness p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b3-n43-aligned-none-fdb_clips-c16-d0-s1-a1 | 43; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 43 | 0/43 | 5.58 | 0.00 | 0.17/0.36 | 51.20/106.20 | 18.00/42.00 | 25.99/165.42 | 49.95/105.36 | 84.00 | 81/0 | 0 | 1.32/1.32 |
| b3-n44-aligned-none-fdb_clips-c16-d0-s1-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 1 | 1 | 44 | 0/44 | 6.26 | 0.00 | 0.10/0.28 | 58.56/109.00 | 21.00/43.60 | 26.93/169.28 | 45.05/105.20 | 85.00 | 43/0 | 0 | 1.32/1.32 |
| b3-n44-aligned-none-fdb_clips-c16-d0-s2-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 16; 0; 2 | 1 | 44 | 0/44 | 7.07 | 0.00 | 0.07/0.26 | 57.75/109.23 | 21.00/44.00 | 26.91/149.37 | 45.10/105.10 | 85.00 | 18/0 | 0 | 1.36/1.36 |
| b3-n43-aligned-none-fdb_clips-c4-d0-s1-a1 | 43; aligned; none; simultaneous; fdb_clips; 120; 4; 0; 1 | 1 | 43 | 0/43 | 5.92 | 0.00 | 0.08/0.32 | 48.38/104.54 | 17.00/42.00 | 26.56/150.13 | 45.30/105.00 | 85.00 | 42/0 | 0 | 1.29/1.29 |
| b3-n44-aligned-none-fdb_clips-c4-d0-s1-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 4; 0; 1 | 1 | 44 | 0/44 | 6.17 | 0.00 | 0.05/0.27 | 53.18/107.02 | 19.00/43.00 | 28.11/171.21 | 50.10/105.05 | 85.00 | 43/0 | 0 | 1.34/1.34 |
| b3-n44-aligned-none-fdb_clips-c4-d0-s2-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 4; 0; 2 | 1 | 44 | 0/44 | 8.37 | 0.00 | 0.12/0.38 | 57.13/108.27 | 20.00/44.00 | 28.49/180.28 | 49.72/105.00 | 86.00 | 44/0 | 0 | 1.29/1.29 |
| b3-n43-aligned-none-fdb_clips-c2-d0-s1-a1 | 43; aligned; none; simultaneous; fdb_clips; 120; 2; 0; 1 | 1 | 43 | 0/43 | 6.71 | 0.00 | 0.18/0.37 | 42.04/105.39 | 14.00/42.00 | 28.07/176.76 | 45.40/105.00 | 84.00 | 42/0 | 0 | 1.34/1.34 |
| b3-n44-aligned-none-fdb_clips-c2-d0-s1-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 2; 0; 1 | 1 | 44 | 0/44 | 7.78 | 0.00 | 0.15/0.34 | 45.84/107.95 | 15.00/43.00 | 28.95/170.83 | 45.10/105.00 | 86.00 | 33/0 | 0 | 1.31/1.31 |
| b3-n44-aligned-none-fdb_clips-c2-d0-s2-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 2; 0; 2 | 1 | 44 | 0/44 | 7.25 | 0.00 | 0.09/0.39 | 47.12/107.74 | 16.00/43.00 | 29.49/185.99 | 45.10/105.10 | 84.00 | 0/0 | 0 | 1.31/1.31 |
| b3-n43-aligned-none-fdb_clips-c1-d0-s1-a1 | 43; aligned; none; simultaneous; fdb_clips; 120; 1; 0; 1 | 1 | 43 | 0/43 | 93.07 | 308.55 | 120.69/120.73 | 144.29/168.35 | 43.00/43.00 | 6750.89/12814.93 | 45.00/80.10 | 65.00 | 4171/2941 | 3182 | 1.33/1.33 |
| b3-n44-aligned-none-fdb_clips-c1-d0-s1-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 1; 0; 1 | 1 | 44 | 0/44 | 93.65 | 318.67 | 154.49/154.55 | 148.34/180.59 | 44.00/44.00 | 8615.21/16249.48 | 45.10/80.20 | 63.00 | 5412/4258 | 4444 | 1.34/1.34 |
| b3-n44-aligned-none-fdb_clips-c1-d0-s2-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 1; 0; 2 | 1 | 44 | 0/44 | 93.69 | 319.50 | 155.07/155.13 | 148.47/174.07 | 44.00/44.00 | 8463.36/16018.88 | 45.00/80.10 | 64.00 | 5324/4092 | 4356 | 1.29/1.29 |
| b3-n43-aligned-none-fdb_clips-c16-d25-s1-a1 | 43; aligned; none; simultaneous; fdb_clips; 120; 16; 25; 1 | 1 | 43 | 0/43 | 7.71 | 0.00 | 0.15/0.38 | 64.49/116.86 | 21.00/43.00 | 23.80/176.98 | 45.10/105.30 | 92.00 | 43/0 | 0 | 1.35/1.35 |
| b3-n44-aligned-none-fdb_clips-c16-d25-s1-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 16; 25; 1 | 1 | 44 | 0/44 | 7.03 | 0.00 | 0.17/0.44 | 67.58/119.22 | 23.00/44.00 | 25.38/180.75 | 44.85/105.36 | 92.00 | 9/0 | 0 | 1.32/1.32 |
| b3-n44-aligned-none-fdb_clips-c16-d25-s2-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 16; 25; 2 | 1 | 44 | 0/44 | 7.03 | 0.00 | 0.16/0.40 | 70.02/120.11 | 23.00/44.00 | 23.67/167.33 | 40.10/106.20 | 92.00 | 44/0 | 0 | 1.34/1.34 |
| b3-n43-aligned-none-fdb_clips-c16-d50-s1-a1 | 43; aligned; none; simultaneous; fdb_clips; 120; 16; 50; 1 | 1 | 43 | 0/43 | 88.03 | 276.27 | 29.00/29.01 | 136.71/138.50 | 43.00/43.00 | 1886.09/3639.12 | 42.82/105.45 | 97.00 | 1161/177 | 301 | 1.33/1.33 |
| b3-n44-aligned-none-fdb_clips-c16-d50-s1-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 16; 50; 1 | 1 | 44 | 0/44 | 91.16 | 338.36 | 50.27/50.27 | 139.56/141.17 | 44.00/44.00 | 3229.68/6046.04 | 44.95/105.75 | 97.00 | 1980/981 | 1100 | 1.34/1.34 |
| b3-n44-aligned-none-fdb_clips-c16-d50-s2-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 16; 50; 2 | 1 | 44 | 0/44 | 91.04 | 305.63 | 49.31/49.32 | 139.48/141.07 | 44.00/44.00 | 3181.46/5916.67 | 40.16/105.40 | 97.00 | 1936/909 | 1056 | 1.32/1.32 |
| b3-n43-aligned-none-fdb_clips-c2-d25-s1-a1 | 43; aligned; none; simultaneous; fdb_clips; 120; 2; 25; 1 | 1 | 43 | 0/43 | 7.26 | 0.00 | 0.12/0.34 | 61.11/116.81 | 20.00/43.00 | 27.94/145.16 | 44.90/105.20 | 91.00 | 20/0 | 0 | 1.30/1.30 |
| b3-n44-aligned-none-fdb_clips-c2-d25-s1-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 2; 25; 1 | 1 | 44 | 0/44 | 8.85 | 0.00 | 0.34/0.53 | 69.30/120.18 | 23.00/44.00 | 30.06/192.94 | 45.00/105.36 | 91.00 | 44/0 | 0 | 1.29/1.29 |
| b3-n44-aligned-none-fdb_clips-c2-d25-s2-a1 | 44; aligned; none; simultaneous; fdb_clips; 120; 2; 25; 2 | 1 | 44 | 0/44 | 7.96 | 0.00 | 0.27/0.57 | 69.67/120.26 | 23.00/44.00 | 27.73/189.91 | 45.10/105.20 | 92.00 | 36/0 | 0 | 1.33/1.33 |

The neighbour is calibrated on the idle listener, then warm-up and measured calls run with it active. CUDA-event spans include scheduling delays and are not exclusive GPU occupancy.

| Server cores | Requested duty % | Rounded offered duty % | Idle GEMM ms | GEMMs/10 ms slot | Measured event-span p50 range % |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.00 | 0.00 | 0.07 | 0 | 0.00–0.00 |
| 16 | 0.00 | 0.00 | 0.07 | 0 | 0.00–0.00 |
| 16 | 25.00 | 24.95 | 0.07 | 37 | 30.70–30.79 |
| 16 | 50.00 | 50.14 | 0.07 | 74 | 66.28–66.65 |
| 2 | 0.00 | 0.00 | 0.07 | 0 | 0.00–0.00 |
| 2 | 25.00 | 24.97 | 0.07 | 37 | 30.68–30.73 |
| 4 | 0.00 | 0.00 | 0.07 | 0 | 0.00–0.00 |

## Hypotheses

H1: At fixed N=32, aligned/no-jitter input gave 1/32 passing calls and 1.70% pooled D160 misses; random phases gave 30/32 and 0.84%, with healthy clients and full admission in both. These seed-1 diagnostics show phase-sensitive outcomes at the same call count; the main two-seed matrix supplies additional comparisons. The shared-audio diagnostics did not reproduce phase-1 passing behavior, including over 10–60 s on the same node/GPU, so the phase-1 shift remains unresolved.

H2: Across both 480 s cases, full 44-row step medians rose from about 111 to 119 ms and median KV use from 221 to 617/819 blocks between the early and late windows. Lag p99 grew from about 0.50 to 1.47–1.50 s. In the matched 310.823–420 s late-join window, fresh versus aged pooled lag p50/p99 was 293.57/1275.13 versus 209.76/1266.48 ms. Activity and batch composition also changed, so context-length cost is not isolated.

H3: At N=43, one server core produced approximately 121 ms/s lag growth with 65% median GPU utilization; the 50%-duty contender at 16 cores produced approximately 29 ms/s growth with 97% GPU utilization. Both increased receive-to-step waiting and left censored tails, so host wait alone does not uniquely identify the cause. The combined signatures differ, but advance prediction is not established by these per-run comparisons.

H4: Haru showed strong degradation under both one-core starvation and 50%-duty GPU contention; across 16/4/2 server cores, smaller median batches accompanied lower median step times while misses and queueing changed much more modestly. Relative comparison with Nemotron requires its separate phase-2 results, and the host and GPU interventions are not equal resource reductions.

## Invalid attempts and mapping checks

No invalid attempts recorded.

Per-run `compact_metrics.json` contains completion-prefix, duplicate, causal-order, and completion/wire-count checks. `threads.jsonl` under each B3 server pool records stage-engine per-thread CPU every 200 ms. Exact host wait uses completion→step timestamps and ordered input mapping; it is not an arbitrary next-step proxy.

## GPU hours and cleanup

Allocated GPU-hours: **4.022**, including startup, discarded warm-ups, measured calls, the coordinator decision pause, and idle allocation time.

| Owned job | Role | Final state | Elapsed seconds | GPU-hours |
| --- | --- | --- | --- | --- |
| 73953 | B1/B1x/B2 GPU | CANCELLED by 2030 | 9100 | 2.528 |
| 73954 | B1/B2 client CPU | CANCELLED by 2030 | 9267 | 0.000 |
| 73955 | B3 GPU | CANCELLED by 2030 | 5379 | 1.494 |
| 73956 | B3 client / final analysis CPU | CANCELLED by 2030 | 9267 | 0.000 |

Cleanup verified at 2026-11-27T17:40:54.971950+00:00: all four owned allocations cancelled; no owned serving, client, sampler, contender, or MPS processes remain. Both private MPS control probes returned `Cannot find MPS control daemon process`; no owned login controllers remain.

B3 per-thread coverage passed for 21/21 measured runs, with zero observed process-affinity mismatches. Per-run median sampling intervals were 200.000–200.000 ms; worst p99 was 200.058 ms and maximum gap 200.111 ms.

Raw Slurm Start/End strings use cluster local UTC+08; elapsed seconds determine GPU-hours. Raw evidence: `ccds-ai:~/fdb/capacity_runs/phase2/haru-final-accounting.json`, `haru-cleanup-processes.json`, `haru-matrix-validation.json`, `haru-sacct.txt`, and `haru-b3/thread_coverage.csv`. Per-pool launcher cleanup records and full raw traces remain under the three Haru pools.
