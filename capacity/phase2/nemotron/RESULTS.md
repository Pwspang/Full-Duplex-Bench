# Nemotron phase 2 results

Raw root: `ccds-ai:~/fdb/capacity_runs/phase2/nemotron-b{1,2,3,4}/`. This report is generated from the per-run manifests and exact frame completion summaries; raw traces remain on the cluster.

D160 and B160 below use **server codec completion**, including virtual completion stalls rather than measured audio playout stalls. Native Nemotron wire packets have no explicit input index, so end-to-end audio capacity is not certified. Pass calls require each call to meet D160 <1%, B160 <1/session-minute, lag slope <1 ms/s, complete observed real-input coverage, and valid admission/client health. The parenthesized observed-only count applies numerical thresholds while ignoring run validity and censored terminal coverage; inspect backlog with these counts.

Input-age window is [10 s, real end); paced drain appends are excluded. Steps use engine wall time and count each step once. Host wait joins each thinker `frame_done(sid,seq)` to its completing step by identical `(pid,t1)` and to `ws_recv(sid,seq)`; it includes queueing before that completing step. CPU p95 is the sampled aggregate (100% = one core); GPU util includes the run/drain interval.

All runs use MPS 100%. The contender uses its own physical core and the same calibrated 2048² FP16 GEMM procedure at 0/25/50% offered duty, with identical buffers/process at duty 0. Run metadata saves CPU masks and source hashes. Client validity uses residual p99 ≤2 ms against the exact seeded intended send schedule, as authorized by the coordinator; nominal schedule remains the lag/deadline basis. Raw and residual send lateness are preserved in each run.json and runs.csv. Stock summary.json retains its raw-lateness health flag; phase2_metrics.json and the manifest use the approved residual gate. Lag/deadline arrays keep the nominal schedule.

The manifests contain **68 entries / 67 unique attempted load-run directories**: 64 valid unique runs, three invalid attempts, and one reused B1 control entry. Every valid run admitted exactly the requested N and had residual send-lateness p99 ≤1.3775 ms. All calls used `silence_continuation=false` and 50 paced zero drain appends (4 s). B1's full 36-cell matrix and B3's full 21-run matrix were verified.

Absolute codec lag at sustainable low N remains about three seconds; the D160 floor subtraction does not remove that conversational delay. End backlog counts real inputs still unfinished **after drain**, unlike phase-1 tables that often sampled backlog at real-input end. Pending inputs are excluded from deadline denominators and prevent a strict processing pass. Age-bin service medians attribute a completing step to each session's explicit frame completion; the main run table counts engine steps once.

FDB clips play once from seeded offsets and then become zero padding. These are not 120 seconds of continuous speech. In the 480-second busy run, per-call padding fractions were 0–68.2%; in mostly-silent, 0–71.6%. Audio-class comparisons therefore describe these seeded streams, not stationary speaking fractions. B1/B2 used GPU `23e34029-4dde-79d6-64c5-9edee8296fdd`; B3/B4 used `bf8918ac-9895-2d77-4c95-c4cc2f546724`, both on node07. Comparisons within B3 use the same physical GPU.

## B1

| Run / factors | Admit N | Pass/N (observed only) | D160 % | B160 /min | Slope min/max ms/s | Thinker step p50/p95 ms | Rows p50/p95 | Host wait p50/p99 ms | API/engine CPU p95 % | GPU p50 % | End backlog | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| n3-aligned-none-s1: N=3, aligned, none, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | -0.047/0.041 | 36.524/43.516 | 1.500/2.000 | 29.860/31.172 | 15.000/175.055 | 74.000 | 0 | 1 |
| n3-aligned-none-s2: N=3, aligned, none, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | -0.031/0.075 | 42.302/43.206 | 2.000/2.000 | 29.741/31.065 | 15.000/175.100 | 74.000 | 0 | 1 |
| n3-aligned-gauss_10-s1: N=3, aligned, gauss:10, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | 0.013/0.036 | 30.941/43.680 | 1.000/2.000 | 21.658/31.105 | 15.000/170.400 | 73.000 | 0 | 1 |
| n3-aligned-gauss_10-s2: N=3, aligned, gauss:10, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | 0.009/0.050 | 31.910/43.557 | 1.000/2.000 | 21.849/31.348 | 15.000/175.000 | 74.000 | 0 | 1 |
| n3-aligned-burst_10_200-s1: N=3, aligned, burst:10:200, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 0/3 (0) | 3.491 | 1.091 | -0.055/0.042 | 42.726/44.269 | 2.000/2.000 | 30.198/145.503 | 15.000/175.200 | 74.000 | 0 | 1 |
| n3-aligned-burst_10_200-s2: N=3, aligned, burst:10:200, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 0/3 (0) | 3.491 | 2.000 | -0.043/0.001 | 42.943/44.410 | 2.000/2.000 | 30.139/145.861 | 15.000/175.000 | 74.000 | 0 | 1 |
| n3-random-none-s1: N=3, random, none, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | 0.008/0.030 | 30.650/43.389 | 1.000/2.000 | 8.883/19.632 | 15.000/175.400 | 74.000 | 0 | 1 |
| n3-random-none-s2: N=3, random, none, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | 0.010/0.059 | 35.917/43.787 | 1.000/2.000 | 25.925/27.857 | 15.000/170.100 | 73.000 | 0 | 1 |
| n3-random-gauss_10-s1: N=3, random, gauss:10, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | 0.008/0.040 | 30.488/43.971 | 1.000/2.000 | 11.853/34.947 | 15.000/187.370 | 76.000 | 0 | 1 |
| n3-random-gauss_10-s2: N=3, random, gauss:10, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | -0.028/0.073 | 31.656/44.326 | 1.000/2.000 | 20.772/31.155 | 15.000/175.000 | 75.000 | 0 | 1 |
| n3-random-burst_10_200-s1: N=3, random, burst:10:200, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 1/3 (1) | 2.061 | 1.091 | -0.008/0.028 | 43.086/45.130 | 2.000/2.000 | 9.786/125.324 | 15.000/175.400 | 74.000 | 0 | 1 |
| n3-random-burst_10_200-s2: N=3, random, burst:10:200, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 0/3 (0) | 2.570 | 1.455 | 0.002/0.027 | 43.389/58.162 | 2.000/3.000 | 26.910/150.080 | 15.000/179.600 | 73.000 | 0 | 1 |
| n4-aligned-none-s1: N=4, aligned, none, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 2/4 (2) | 20.982 | 4.227 | -0.028/2.730 | 70.984/75.939 | 4.000/4.000 | 10.146/49.469 | 19.955/180.500 | 72.000 | 0 | 1 |
| n4-aligned-none-s2: N=4, aligned, none, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 1/4 (1) | 19.491 | 7.500 | -0.056/7.605 | 59.863/74.753 | 3.000/4.000 | 10.183/49.348 | 15.000/184.900 | 73.000 | 0 | 1 |
| n4-aligned-gauss_10-s1: N=4, aligned, gauss:10, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 0/4 (0) | 1.327 | 3.818 | 0.095/0.720 | 59.004/73.765 | 3.000/4.000 | 14.361/115.373 | 15.000/185.100 | 73.000 | 0 | 1 |
| n4-aligned-gauss_10-s2: N=4, aligned, gauss:10, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 3/4 (3) | 6.745 | 2.318 | 0.023/2.124 | 57.400/71.809 | 3.000/4.000 | 13.305/57.950 | 15.000/185.000 | 75.000 | 0 | 1 |
| n4-aligned-burst_10_200-s1: N=4, aligned, burst:10:200, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 0/4 (0) | 24.782 | 3.136 | 0.212/2.188 | 70.945/73.128 | 4.000/4.000 | 11.162/201.605 | 15.000/180.000 | 73.000 | 0 | 1 |
| n4-aligned-burst_10_200-s2: N=4, aligned, burst:10:200, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 0/4 (0) | 12.545 | 2.045 | -0.008/1.072 | 71.708/75.459 | 4.000/4.000 | 13.338/204.157 | 15.000/179.600 | 72.000 | 0 | 1 |
| n4-random-none-s1: N=4, random, none, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 4/4 (4) | 0.000 | 0.000 | -0.013/0.049 | 59.522/74.802 | 3.000/4.000 | 26.813/60.708 | 15.100/184.900 | 73.000 | 0 | 1 |
| n4-random-none-s2: N=4, random, none, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 4/4 (4) | 0.000 | 0.000 | 0.006/0.046 | 60.364/75.898 | 3.000/4.000 | 25.814/60.958 | 15.000/182.595 | 72.000 | 0 | 1 |
| n4-random-gauss_10-s1: N=4, random, gauss:10, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 4/4 (4) | 0.000 | 0.000 | -0.086/-0.021 | 57.718/72.155 | 3.000/4.000 | 25.598/58.429 | 15.000/184.900 | 74.000 | 0 | 1 |
| n4-random-gauss_10-s2: N=4, random, gauss:10, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 4/4 (4) | 0.000 | 0.000 | 0.068/0.130 | 57.960/72.943 | 3.000/4.000 | 25.480/58.770 | 15.000/182.280 | 74.000 | 0 | 1 |
| n4-random-burst_10_200-s1: N=4, random, burst:10:200, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 1/4 (1) | 5.236 | 0.818 | -0.063/0.014 | 59.534/74.120 | 3.000/4.000 | 34.043/183.224 | 15.000/185.055 | 72.000 | 0 | 1 |
| n4-random-burst_10_200-s2: N=4, random, burst:10:200, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 0/4 (0) | 6.345 | 0.818 | -0.072/0.018 | 59.104/73.534 | 3.000/4.000 | 28.538/198.465 | 15.000/180.400 | 74.000 | 0 | 1 |
| n5-aligned-none-s1: N=5, aligned, none, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 92.993 | 545.345 | 87.957/88.041 | 86.967/88.227 | 5.000/5.000 | 5056.841/9955.101 | 15.000/175.100 | 72.000 | 567 | 1 |
| n5-aligned-none-s2: N=5, aligned, none, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.309 | 553.527 | 106.111/106.178 | 87.820/90.495 | 5.000/5.000 | 6335.558/11449.772 | 15.000/175.000 | 71.000 | 658 | 1 |
| n5-aligned-gauss_10-s1: N=5, aligned, gauss:10, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.140 | 549.382 | 88.196/88.265 | 86.897/88.259 | 5.000/5.000 | 5769.367/10180.258 | 15.000/174.900 | 72.000 | 578 | 1 |
| n5-aligned-gauss_10-s2: N=5, aligned, gauss:10, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.084 | 552.655 | 100.705/100.787 | 87.646/89.839 | 5.000/5.000 | 5655.627/10955.310 | 15.100/175.255 | 72.000 | 629 | 1 |
| n5-aligned-burst_10_200-s1: N=5, aligned, burst:10:200, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.150 | 554.618 | 106.802/106.848 | 88.124/89.927 | 5.000/5.000 | 6085.668/11649.829 | 15.000/175.100 | 71.000 | 671 | 1 |
| n5-aligned-burst_10_200-s2: N=5, aligned, burst:10:200, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.207 | 551.673 | 106.337/106.426 | 88.310/89.847 | 5.000/5.000 | 6103.577/11753.019 | 15.000/175.000 | 71.000 | 677 | 1 |
| n5-random-none-s1: N=5, random, none, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.319 | 554.836 | 94.569/94.638 | 87.468/88.687 | 5.000/5.000 | 6066.919/10808.908 | 15.000/175.100 | 71.000 | 618 | 1 |
| n5-random-none-s2: N=5, random, none, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.192 | 545.782 | 87.383/87.452 | 86.744/87.801 | 5.000/5.000 | 5374.012/9857.096 | 15.000/175.200 | 72.000 | 559 | 1 |
| n5-random-gauss_10-s1: N=5, random, gauss:10, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.294 | 559.636 | 114.431/114.494 | 88.684/91.570 | 5.000/5.000 | 6958.839/12343.352 | 15.000/175.000 | 71.000 | 716 | 1 |
| n5-random-gauss_10-s2: N=5, random, gauss:10, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.113 | 547.855 | 96.084/96.151 | 87.441/88.969 | 5.000/5.000 | 5798.969/10752.682 | 19.665/177.285 | 72.000 | 617 | 1 |
| n5-random-burst_10_200-s1: N=5, random, burst:10:200, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.168 | 547.745 | 100.225/100.283 | 87.741/89.252 | 5.000/5.000 | 6107.394/11334.293 | 15.000/175.455 | 72.000 | 654 | 1 |
| n5-random-burst_10_200-s2: N=5, random, burst:10:200, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 5 | 0/5 (0) | 93.768 | 571.309 | 115.300/115.365 | 89.279/92.748 | 5.000/5.000 | 7533.205/13521.721 | 20.000/175.100 | 70.000 | 793 | 1 |

## B2

| Run / factors | Admit N | Pass/N (observed only) | D160 % | B160 /min | Slope min/max ms/s | Thinker step p50/p95 ms | Rows p50/p95 | Host wait p50/p99 ms | API/engine CPU p95 % | GPU p50 % | End backlog | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| age-busy: N=4, aligned, none, seed=1, c=16, duty=0, busy, 480s, simultaneous | 4 | 0/4 (0) | 66.203 | 16.500 | 1.054/14.505 | 61.259/74.720 | 3.000/4.000 | 10.310/49.076 | 15.100/190.100 | 75.000 | 66 | 1 |
| age-mostly_silent: N=4, aligned, none, seed=1, c=16, duty=0, mostly_silent, 480s, simultaneous | 4 | 1/4 (1) | 29.604 | 12.128 | 0.182/11.781 | 59.496/73.487 | 3.000/4.000 | 10.226/48.817 | 15.200/191.455 | 75.000 | 57 | 1 |
| age-latejoin: N=4, aligned, none, seed=1, c=16, duty=0, fdb_clips, 420s, late_join | 3 | 0/4 (3) | 0.000 | 0.000 | 0.012/0.017 | 42.537/45.188 | 2.000/2.000 | 30.143/32.696 | 15.000/179.700 | 75.000 | 0 | 0 |
| age-latejoin-corrected: N=4, aligned, none, seed=1, c=16, duty=0, fdb_clips, 420s, late_join | 4 | 4/4 (4) | 0.000 | 0.000 | 0.084/0.214 | 43.785/74.739 | 2.000/4.000 | 30.018/53.964 | 15.200/188.050 | 74.000 | 0 | 1 |
| age-latejoin-retry: N=4, aligned, none, seed=1, c=16, duty=0, fdb_clips, 420s, late_join | 3 | 0/4 (3) | 0.000 | 0.000 | 0.007/0.011 | 42.877/44.802 | 2.000/2.000 | 28.709/31.469 | 15.000/180.055 | 74.000 | 0 | 0 |
| n4-aligned-none-s1: N=4, aligned, none, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 2/4 (2) | 20.982 | 4.227 | -0.028/2.730 | 70.984/75.939 | 4.000/4.000 | 10.146/49.469 | 19.955/180.500 | 72.000 | 0 | 1 |

Age bins, `age-busy` (30-second bins; per-session p50):

| Session | Age bin s | Codec lag p50 ms | Thinker step p50 ms | Thinker rows p50 | Talker step p50 ms | Codec step p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| s00000 | 0 | 3088.650 | 71.663 | 4.000 | 24.362 | 7.479 |
| s00000 | 60 | 3326.199 | 71.227 | 4.000 | 23.885 | 7.340 |
| s00000 | 150 | 3497.362 | 71.188 | 4.000 | 24.487 | 7.227 |
| s00000 | 300 | 3576.834 | 72.283 | 4.000 | 26.209 | 7.459 |
| s00000 | 390 | 4230.178 | 73.522 | 4.000 | 27.495 | 7.364 |
| s00000 | 450 | 4460.871 | 74.529 | 4.000 | 28.332 | 7.201 |
| s00001 | 0 | 3087.642 | 71.663 | 4.000 | 24.337 | 7.447 |
| s00001 | 60 | 3088.726 | 71.227 | 4.000 | 23.790 | 7.304 |
| s00001 | 150 | 3168.320 | 71.188 | 4.000 | 24.472 | 7.447 |
| s00001 | 300 | 3493.387 | 72.283 | 4.000 | 26.272 | 7.511 |
| s00001 | 390 | 3497.436 | 73.522 | 4.000 | 27.568 | 7.478 |
| s00001 | 450 | 3498.353 | 74.529 | 4.000 | 28.269 | 7.646 |
| s00002 | 0 | 3087.312 | 71.663 | 4.000 | 24.204 | 7.526 |
| s00002 | 60 | 3116.143 | 71.227 | 4.000 | 23.749 | 7.383 |
| s00002 | 150 | 3166.582 | 71.188 | 4.000 | 24.334 | 7.700 |
| s00002 | 300 | 3168.357 | 72.283 | 4.000 | 25.968 | 8.050 |
| s00002 | 390 | 3474.372 | 73.522 | 4.000 | 27.373 | 7.802 |
| s00002 | 450 | 3654.463 | 74.529 | 4.000 | 28.194 | 7.821 |
| s00003 | 0 | 3089.656 | 71.663 | 4.000 | 24.393 | 7.393 |
| s00003 | 60 | 3328.794 | 71.227 | 4.000 | 23.859 | 7.180 |
| s00003 | 150 | 3492.132 | 71.188 | 4.000 | 24.376 | 6.958 |
| s00003 | 300 | 5745.773 | 72.283 | 4.000 | 25.810 | 6.805 |
| s00003 | 390 | 8224.335 | 73.522 | 4.000 | 27.454 | 7.068 |
| s00003 | 450 | 9025.094 | 74.529 | 4.000 | 28.072 | 7.179 |

Age bins, `age-mostly_silent` (30-second bins; per-session p50):

| Session | Age bin s | Codec lag p50 ms | Thinker step p50 ms | Thinker rows p50 | Talker step p50 ms | Codec step p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| s00000 | 0 | 3085.919 | 71.115 | 4.000 | 23.359 | 7.554 |
| s00000 | 60 | 3086.230 | 71.257 | 4.000 | 23.738 | 7.427 |
| s00000 | 150 | 3086.412 | 71.774 | 4.000 | 24.365 | 7.674 |
| s00000 | 300 | 3085.721 | 71.872 | 4.000 | 25.857 | 8.075 |
| s00000 | 390 | 3166.860 | 72.463 | 4.000 | 21.587 | 8.153 |
| s00000 | 450 | 3171.990 | 73.187 | 4.000 | 28.035 | 7.911 |
| s00001 | 0 | 3087.903 | 71.115 | 4.000 | 23.438 | 7.234 |
| s00001 | 60 | 3087.724 | 71.257 | 4.000 | 24.058 | 7.258 |
| s00001 | 150 | 3171.659 | 71.774 | 4.000 | 24.706 | 7.329 |
| s00001 | 300 | 3175.589 | 71.872 | 4.000 | 25.983 | 7.168 |
| s00001 | 390 | 3338.643 | 72.463 | 4.000 | 27.281 | 7.158 |
| s00001 | 450 | 3577.721 | 73.187 | 4.000 | 28.444 | 7.312 |
| s00002 | 0 | 3165.371 | 71.115 | 4.000 | 23.359 | 7.328 |
| s00002 | 60 | 3166.152 | 71.257 | 4.000 | 23.798 | 7.285 |
| s00002 | 150 | 3167.674 | 71.774 | 4.000 | 24.568 | 7.425 |
| s00002 | 300 | 3250.511 | 71.872 | 4.000 | 26.169 | 7.930 |
| s00002 | 390 | 3332.017 | 72.463 | 4.000 | 27.425 | 8.153 |
| s00002 | 450 | 3417.794 | 73.187 | 4.000 | 28.496 | 7.620 |
| s00003 | 0 | 3087.546 | 71.115 | 4.000 | 23.212 | 7.234 |
| s00003 | 60 | 3117.910 | 71.257 | 4.000 | 23.920 | 7.056 |
| s00003 | 150 | 3571.732 | 71.774 | 4.000 | 24.491 | 7.062 |
| s00003 | 300 | 4861.465 | 71.872 | 4.000 | 25.809 | 6.898 |
| s00003 | 390 | 7019.210 | 72.463 | 4.000 | 27.032 | 6.955 |
| s00003 | 450 | 8613.114 | 73.187 | 4.000 | 28.157 | 7.075 |

Age bins, `age-latejoin-corrected` (30-second bins; per-session p50):

| Session | Age bin s | Codec lag p50 ms | Thinker step p50 ms | Thinker rows p50 | Talker step p50 ms | Codec step p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| s00000 | 0 | 3070.948 | 43.447 | 2.000 | 17.324 | 16.269 |
| s00000 | 60 | 3071.948 | 44.291 | 2.000 | 17.515 | 16.129 |
| s00000 | 150 | 3072.334 | 44.248 | 2.000 | 18.041 | 15.689 |
| s00000 | 300 | 3094.697 | 72.787 | 4.000 | 26.116 | 7.072 |
| s00000 | 390 | 3099.156 | 75.247 | 4.000 | 27.306 | 6.996 |
| s00001 | 0 | 3070.946 | 43.369 | 2.000 | 17.237 | 15.808 |
| s00001 | 60 | 3072.057 | 44.183 | 2.000 | 17.461 | 15.903 |
| s00001 | 150 | 3072.466 | 44.155 | 2.000 | 17.993 | 15.266 |
| s00001 | 300 | 3095.417 | 72.787 | 4.000 | 26.116 | 7.019 |
| s00001 | 390 | 3099.438 | 75.247 | 4.000 | 27.306 | 6.959 |
| s00002 | 0 | 3012.904 | 29.988 | 1.000 | 11.813 | 6.323 |
| s00002 | 60 | 3013.284 | 30.307 | 1.000 | 11.862 | 6.275 |
| s00002 | 150 | 3014.057 | 30.395 | 1.000 | 12.220 | 6.396 |
| s00002 | 300 | 3095.754 | 72.787 | 4.000 | 26.059 | 6.948 |
| s00002 | 390 | 3099.881 | 75.247 | 4.000 | 27.305 | 6.922 |
| s00003 | 0 | 3111.800 | 73.422 | 4.000 | 13.101 | 7.300 |
| s00003 | 60 | 3113.294 | 74.701 | 4.000 | 13.546 | 7.143 |

## B3

| Run / factors | Admit N | Pass/N (observed only) | D160 % | B160 /min | Slope min/max ms/s | Thinker step p50/p95 ms | Rows p50/p95 | Host wait p50/p99 ms | API/engine CPU p95 % | GPU p50 % | End backlog | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| cpu16-duty0-n3-s1: N=3, aligned, none, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | -0.015/0.040 | 37.510/45.184 | 1.500/2.000 | 30.350/32.519 | 15.000/179.555 | 74.000 | 0 | 1 |
| cpu16-duty0-n4-s1: N=4, aligned, none, seed=1, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 1/4 (1) | 32.436 | 6.273 | 0.078/5.123 | 59.507/73.726 | 3.000/4.000 | 10.428/49.029 | 15.000/180.000 | 72.000 | 0 | 1 |
| cpu16-duty0-n4-s2: N=4, aligned, none, seed=2, c=16, duty=0, fdb_clips, 120s, simultaneous | 4 | 1/4 (1) | 17.455 | 2.591 | 0.805/2.568 | 59.894/73.827 | 3.000/4.000 | 10.094/48.750 | 15.000/180.055 | 72.000 | 0 | 1 |
| cpu4-duty0-n3-s1: N=3, aligned, none, seed=1, c=4, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | -0.077/0.046 | 42.508/44.742 | 2.000/2.000 | 30.135/32.473 | 15.000/180.555 | 73.000 | 0 | 1 |
| cpu4-duty0-n4-s1: N=4, aligned, none, seed=1, c=4, duty=0, fdb_clips, 120s, simultaneous | 4 | 2/4 (2) | 21.509 | 3.818 | 0.007/2.387 | 60.464/74.635 | 3.000/4.000 | 10.251/48.844 | 19.855/187.760 | 74.000 | 0 | 1 |
| cpu4-duty0-n4-s2: N=4, aligned, none, seed=2, c=4, duty=0, fdb_clips, 120s, simultaneous | 4 | 2/4 (2) | 9.927 | 3.409 | 0.204/1.878 | 61.143/75.636 | 3.000/4.000 | 10.273/47.815 | 19.900/189.600 | 74.000 | 0 | 1 |
| cpu2-duty0-n3-s1: N=3, aligned, none, seed=1, c=2, duty=0, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.073 | 0.000 | 0.044/0.874 | 46.100/63.132 | 2.000/3.000 | 5.379/50.071 | 15.000/169.600 | 69.000 | 0 | 1 |
| cpu2-duty0-n4-s1: N=4, aligned, none, seed=1, c=2, duty=0, fdb_clips, 120s, simultaneous | 4 | 3/4 (3) | 12.127 | 0.136 | 0.075/1.055 | 75.106/82.154 | 4.000/4.000 | 15.723/68.008 | 20.000/174.600 | 70.000 | 0 | 1 |
| cpu2-duty0-n4-s2: N=4, aligned, none, seed=2, c=2, duty=0, fdb_clips, 120s, simultaneous | 4 | 2/4 (2) | 4.945 | 2.182 | 0.459/1.655 | 75.403/82.446 | 4.000/4.000 | 14.910/52.047 | 20.000/170.155 | 71.000 | 0 | 1 |
| cpu1-duty0-n3-s1: N=3, aligned, none, seed=1, c=1, duty=0, fdb_clips, 120s, simultaneous | 3 | 0/3 (0) | 94.463 | 502.364 | 439.675/439.696 | 112.776/127.796 | 3.000/3.000 | 20213.099/36958.682 | 10.100/100.500 | 43.000 | 1362 | 1 |
| cpu1-duty0-n4-s1: N=4, aligned, none, seed=1, c=1, duty=0, fdb_clips, 120s, simultaneous | 4 | 0/4 (0) | 94.635 | 366.000 | 875.924/875.978 | 146.707/163.430 | 4.000/4.000 | 32222.386/56768.109 | 15.000/100.155 | 38.000 | 2816 | 1 |
| cpu1-duty0-n4-s2: N=4, aligned, none, seed=2, c=1, duty=0, fdb_clips, 120s, simultaneous | 4 | 0/4 (0) | 94.620 | 354.818 | 917.058/917.215 | 150.167/167.813 | 4.000/4.000 | 33286.558/58362.899 | 15.000/100.100 | 36.000 | 2898 | 1 |
| cpu16-duty25-n3-s1: N=3, aligned, none, seed=1, c=16, duty=25, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | -0.036/0.076 | 43.428/45.984 | 2.000/2.000 | 32.186/35.147 | 15.000/179.655 | 87.000 | 0 | 1 |
| cpu16-duty25-n4-s1: N=4, aligned, none, seed=1, c=16, duty=25, fdb_clips, 120s, simultaneous | 4 | 2/4 (2) | 19.855 | 7.227 | -0.032/4.946 | 60.186/73.245 | 3.000/4.000 | 10.800/34.031 | 15.100/179.255 | 84.000 | 0 | 1 |
| cpu16-duty25-n4-s2: N=4, aligned, none, seed=2, c=16, duty=25, fdb_clips, 120s, simultaneous | 4 | 3/4 (3) | 10.073 | 1.909 | 0.019/3.287 | 70.416/73.115 | 4.000/4.000 | 10.654/35.106 | 15.000/175.610 | 85.000 | 0 | 1 |
| cpu16-duty50-n3-s1: N=3, aligned, none, seed=1, c=16, duty=50, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | 0.005/0.042 | 48.248/63.942 | 2.000/3.000 | 6.896/38.805 | 15.000/170.400 | 95.000 | 0 | 1 |
| cpu16-duty50-n4-s1: N=4, aligned, none, seed=1, c=16, duty=50, fdb_clips, 120s, simultaneous | 4 | 0/4 (0) | 10.509 | 9.000 | 1.583/1.845 | 76.343/79.904 | 4.000/4.000 | 15.991/209.717 | 15.000/180.510 | 96.000 | 0 | 1 |
| cpu16-duty50-n4-s2: N=4, aligned, none, seed=2, c=16, duty=50, fdb_clips, 120s, simultaneous | 4 | 2/4 (2) | 18.400 | 0.136 | 0.061/3.321 | 75.726/78.427 | 4.000/4.000 | 13.333/53.132 | 15.100/184.355 | 96.000 | 0 | 1 |
| cpu2-duty25-n3-s1: N=3, aligned, none, seed=1, c=2, duty=25, fdb_clips, 120s, simultaneous | 3 | 3/3 (3) | 0.000 | 0.000 | 0.012/0.077 | 47.645/64.221 | 2.000/3.000 | 5.773/50.313 | 15.000/165.200 | 81.000 | 0 | 1 |
| cpu2-duty25-n4-s1: N=4, aligned, none, seed=1, c=2, duty=25, fdb_clips, 120s, simultaneous | 4 | 2/4 (2) | 1.545 | 1.636 | 0.402/1.262 | 77.141/83.913 | 4.000/4.000 | 18.940/90.776 | 15.000/174.655 | 82.000 | 0 | 1 |
| cpu2-duty25-n4-s2: N=4, aligned, none, seed=2, c=2, duty=25, fdb_clips, 120s, simultaneous | 4 | 2/4 (2) | 9.727 | 2.182 | 0.227/1.965 | 77.370/83.660 | 4.000/4.000 | 18.288/75.475 | 15.100/170.500 | 82.000 | 0 | 1 |

## B4

| Run / factors | Admit N | Pass/N (observed only) | D160 % | B160 /min | Slope min/max ms/s | Thinker step p50/p95 ms | Rows p50/p95 | Host wait p50/p99 ms | API/engine CPU p95 % | GPU p50 % | End backlog | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| profile-n1: N=1, aligned, none, seed=1, c=16, duty=0, fdb_clips, 60s, simultaneous | 1 | 1/1 (1) | 0.000 | 0.000 | 0.008/0.008 | 29.592/30.809 | 1.000/1.000 | 1.010/1.219 | 10.000/85.000 | 33.000 | 0 | 1 |
| profile-n4: N=4, aligned, none, seed=1, c=16, duty=0, fdb_clips, 60s, simultaneous | 4 | 2/4 (2) | 14.440 | 4.500 | -0.037/8.257 | 56.671/71.248 | 3.000/4.000 | 9.103/34.138 | 15.000/180.000 | 73.000 | 0 | 1 |
| profile-child-pyspy-r10-n1: N=1, aligned, none, seed=1, c=16, duty=0, fdb_clips, 60s, simultaneous | — | —/1 (—) | — | — | —/— | —/— | —/— | —/— | —/— | — | — | 0 |
| profile-child-python-n1: N=1, aligned, none, seed=1, c=16, duty=0, fdb_clips, 60s, simultaneous | 1 | 1/1 (1) | 0.000 | 0.000 | 0.004/0.004 | 31.144/31.823 | 1.000/1.000 | 1.172/1.371 | 10.000/85.355 | 33.000 | 0 | 1 |
| profile-child-python-n4: N=4, aligned, none, seed=1, c=16, duty=0, fdb_clips, 60s, simultaneous | 4 | 1/4 (1) | 22.720 | 1.500 | -0.080/4.653 | 58.934/73.250 | 3.000/4.000 | 10.405/49.970 | 15.100/179.855 | 71.000 | 0 | 1 |

## Comparison with phase-1 MPS SM caps

The [phase-1 report](../../serving/FEASIBILITY.md#gpu-share-control) gives:

| MPS cap | SMs/client | N=4 thinker p50/p95 ms | N=5 thinker p50/p95 ms |
|---|---:|---:|---:|
| 100% | 188 | 56.22/70.91 | 84.61/85.86 |
| 50% | 94 | 71.38/73.89 | 87.85/89.82 |
| 25% | 46 | 73.59/74.88 | 89.81/91.51 |

At N=5, where all steps had five rows, the 25% SM cap increased the median by about 6.2%. N=4 aggregate medians also changed with row mixtures. Phase 2 kept all server clients at MPS 100% / 188 SMs and added calibrated competing GEMMs instead:

| Offered duty | N=4 pass calls, seeds 1/2 | N=4 aggregate thinker p50 ms, range | N=4 four-row thinker p50 ms, range | GPU util p50 % | SM clock p50 MHz | Power p50 W |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 1/4, 1/4 | 59.51–59.89 | 72.10–72.45 | 72 | 2280–2287 | 208.1–208.8 |
| 25.29% | 2/4, 3/4 | 60.19–70.42 | 71.89–71.96 | 84–85 | 2115–2122 | 277.3–279.8 |
| 49.97% | 0/4, 2/4 | 75.73–76.34 | 76.35–76.94 | 96 | 1770–1777 | 300.0–300.1 |

Thus the 50% neighbour raised matched four-row service by roughly 6%, while 25% did not show a consistent penalty. N=4 pass counts remained non-monotone. N=3 passed all calls at both duties. A per-client active-SM cap and calibrated offered GEMMs constrain different resources; neither percentage is an aggregate GPU-time reservation. The contender also changed power and clock state. The phase-1 and phase-2 tables differ in GPU, ceiling, input streams, and duration, so they are not a paired causal estimate across phases.

## Hypotheses

**H1 — arrival alignment.** At N=4, all 16 calls across random-phase/no-jitter and random-phase/Gaussian runs passed, versus 6/16 in their aligned counterparts. Burst runs usually failed even with approximately flat lag: holding input directly contributes to deadline lag, in addition to changing batch formation. N=3 passed all non-burst cells; every N=5 cell overloaded, with five-row thinker medians above 80 ms and codec slope ranges of roughly 87–115 ms/s. Arrival phase changes outcomes at fixed N, but a median batch size alone does not explain the per-call imbalance.

**H2 — call age.** The 480-second busy and mostly-silent runs passed 0/4 and 1/4 calls, respectively, with 66 and 57 real codec completions still censored after drain. In busy call s00000, early versus age-450-second medians were 71.66→74.53 ms for four-row thinker steps and 24.36→28.33 ms for three-row talker steps; codec service stayed near 7 ms. Thinker completion slopes stayed below 0.018 ms/s while lag growth first appeared at talker completion and persisted through codec (maximum ≈14.51 ms/s). The corrected late join admitted the fresh call at 300.119 s, after three older calls, and all four passed their prescribed per-call windows. This is evidence of modest service growth and downstream accumulation in the long simultaneous runs, not an inevitable age-only capacity drop; joining also changes load, content, and frame alignment.

**H3 — stage attribution.** One-core runs combined ≈100% engine CPU p95 with GPU utilization of only 36–43%, host-wait p99 of 37–58 seconds, and severe lag growth. The contender instead increased GPU utilization, power, and reduced clocks; its step-time effects were much smaller, with variable N=4 deadline outcomes. The busy long run adds a separate counterexample: thinker ingress/service remained bounded while downstream completion lag grew. Multiple stages and resource signals distinguish these observations better than N or thinker median alone. These descriptive runs do not establish a forecasting lead time.

**H4 — model difference.** In B3, Nemotron N=3 passed with every tested configuration except one core; the exact one-core capacity below N=3 was not measured. N=4 remained a mixed region under all CPU counts above one and both contender duties, so the data do not support a monotone pass-count response to either knob. Within this grid, severe host restriction was more disruptive than the GPU neighbour, consistent with the weak phase-1 SM-cap response. A direct model-difference claim still needs the separate Haru phase-2 results; the phase-1 Haru neighbour result is context, not a substitute for that comparison.

## Protocol repairs and profiling collection

B2(c)'s original attempt and automatic retry admitted only 3/4 calls: the fourth WebSocket had been opened at trial start and was closed before its delayed `session.update` (`ConnectionClosedError: no close frame received or sent`, code 1006). These are client transport failures, not server admission limits. The fix in `client_wrapper.py` joins the launch barrier without opening that socket, then opens it at its actual 300-second arrival. The coordinator explicitly approved one corrected attempt beyond the retry limit (message `msg_561d0e830035`); both invalid attempts remain. The corrected run admitted 4/4, returned closure acknowledgements, and passed all four processing windows. The controller was paused to preserve the same server and subsequently resumed; `late_join_repair.json` records this. `client_wrapper.before_transport_fix.py` preserves the loaded pre-fix code and its verified hash.

B4 direct attaches failed with permission denied. A native 100 Hz child capture fell 60.52 s behind and was aborted before measurement. A native 10 Hz attempt stopped making engine-trace progress while engines were observed in tracing-stop; its interrupted N=1 load attempt is invalid. The usable capture is Python-only, nonblocking 49 Hz sampling of child processes at N=1 and N=4. All collection attempts fit within the 45-minute B4 budget; collection methods, observer overhead and interpretation limits are in [PROFILE.md](PROFILE.md). Native C/C++ timing and exclusive CUDA-event busy time were not obtained.

## Invalid attempts and block failures

- B2 `age-latejoin`: admitted != requested; session errors
- B2 `age-latejoin-retry`: admitted != requested; session errors
- B4 `profile-child-pyspy-r10-n1`: Aborted native 10 Hz profiling attempt: engine traces stopped advancing and stage processes observed tracing-stop; controller cleanup interrupted this measured call

## Resource use and cleanup

Total allocated GPU time was **4.7128 GPU-hours**, calculated as `(8493 + 8473) / 3600`, one GPU per allocation. This includes startup, discarded warm-ups, drain, invalid calls, failed profiling methods and idle allocation time; CPU-only jobs are excluded. At most two GPUs were allocated to this worker at once.

| Owned job | Purpose | Final state | Allocation elapsed s |
|---|---|---|---:|
| 73957 | B1/B2 GPU | CANCELLED by 2030 | 8493 |
| 73958 | B3/B4 GPU | CANCELLED by 2030 | 8473 |
| 73959 | B1/B2 CPU clients | CANCELLED by 2030 | 8987 |
| 73960 | B3/B4 CPU clients | CANCELLED by 2030 | 9601 |

The final node07 process audit at `2026-11-27T17:47:08.751831+00:00` found **zero remaining owned server, sampler, contender, MPS, client or controller processes** under the experiment paths/private job pipes. All four jobs were cancelled, and a subsequent `squeue` query for precisely these IDs returned no entries. The paused B1/B2 controller was resumed by the repair helper before normal teardown; no SIGSTOPped controller remains. Other jobs were not cancelled.

Cleanup evidence: [cleanup_record.json](cleanup_record.json), [job_accounting.psv](job_accounting.psv), and [late_join_repair.json](late_join_repair.json). Raw records are `~/fdb/capacity_runs/phase2/nemotron-{b12,b34}-cleanup.json`, `nemotron-final-cleanup.json`, `nemotron-job-accounting.psv`, and the B4 per-method lifecycle records on ccds-ai. Slurm's displayed Start/End timestamps are UTC+08; elapsed seconds and monotonic run clocks are unaffected.
