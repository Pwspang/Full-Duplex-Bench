#!/usr/bin/env python3
import csv,json
from pathlib import Path
ROOT=Path.home()/'fdb/capacity_runs/phase2';HERE=Path(__file__).resolve().parent
metrics=json.loads((ROOT/'haru-compact-metrics.json').read_text());by_path={r['run_dir']:r for r in metrics}
def num(x):return '—' if x is None else f'{x:.2f}'
def pair(r,a,b):return num(r.get(a))+'/'+num(r.get(b))
lines=['# Haru phase 2 results','', 'Status: experiments in progress; tables include completed attempts only.','', 'Haru frame period is 133⅓ ms. D160 and B160 retain the requested 160 ms threshold/buffer. All clients and servers share node08 monotonic time and use physically disjoint allocated cores. MPS remains 100%; GPU factors use the calibrated neighbour. Raw data stays at `ccds-ai:~/fdb/capacity_runs/phase2/haru-b{1,2,3}/`. See [RUN_NOTES.md](RUN_NOTES.md) for exact protocol, authorized residual-jitter validity, warm-ups, and attribution.','', 'A “valid” experiment has residual client p99 ≤2 ms, full admission, no session errors, and worker exit codes of zero. Pending frames are reported separately and prevent a call from passing capacity. Shared analysis retains its raw-lateness client gate for injected jitter; the tables use the coordinator-approved residual health gate. “Pass” counts session D160 <1%, B160 <1/min, slope <1 ms/s, and zero steady censoring; invalid experiments are descriptive only. Pass/N is a per-call count; the pooled run gate in summary.json can differ. CPU percentages use 100% per physical core. Engine CPU is all non-API descendants; step timing is host wall service. Backlog is appends minus engine completions at real-end / each session’s observation end; wire right-censor counts are retained separately in compact metrics.','']
for block in ['B1','B1x','B2','B3']:
    lines += [f'## {block}', '', '| Run | Factors (N; phase; jitter; start; audio; seconds; cores; duty%; seed) | Valid | Admitted | Pass/N | D160 miss % | B160 stalls/min | Slope min/max ms/s | Step p50/p95 ms | Rows p50/p95 | Host wait p50/p99 ms | API / engine CPU p95 % | GPU util p50 % | Backlog real/observed | Wire right-censored | Raw/residual lateness p99 ms |','| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    path=ROOT/('haru-b1' if block=='B1x' else f'haru-{block.lower()}')/'runs.csv'
    if not path.exists():continue
    with path.open() as f:entries=list(csv.DictReader(f))
    for entry in entries:
        if entry['block']!=block:continue
        r=by_path.get(entry['run_dir']);name=Path(entry['run_dir']).name
        factors='; '.join(entry[k] for k in ['N','phase','jitter','start','audio','duration_s','server_cores','contender_duty','seed'])
        if r:
            lines.append(f"| {name} | {factors} | {int(r['valid'])} | {r['admitted']} | {r['pass_calls']}/{r['N']} | {num(r['d160_miss_pct'])} | {num(r['b160_stalls_min'])} | {pair(r,'lag_slope_min','lag_slope_max')} | {pair(r,'step_p50_ms','step_p95_ms')} | {pair(r,'rows_p50','rows_p95')} | {pair(r,'host_wait_p50_ms','host_wait_p99_ms')} | {pair(r,'api_cpu_p95','engine_cpu_p95')} | {num(r['gpu_util_p50'])} | {r['backlog_real_end']}/{r['backlog_observation_end']} | {r['wire_right_censored']} | {pair(r,'raw_lateness_p99_ms','residual_lateness_p99_ms')} |")
        else:lines.append(f"| {name} | {factors} | 0 | — | — | — | — | — | — | — | — | — | — | — | — | — |")
    lines+=['']
    if block=='B1x':
        lines+=['B1x diagnostics were authorized by the coordinator after the N=40 strict-pass shift. They use the same node08 GPU UUID `63d33329-85fa-bbd2-6be9-185c4267833a` as the phase-1 reference; the audio-matched runs retain the phase-2 client. The phase-1 N=40 reference used max_sessions=64 and 60 s calls; B1/B1x/B2 use max_sessions=48 as PHASE2 requires, and B3 uses 44. Client implementation and process grouping also differ from phase 1, so the audio diagnostic does not reproduce the complete phase-1 configuration.','', '| Shared-audio diagnostic | Full 10–120 s pass/N | Full D160 miss % | 10–60 s pass/N | 10–60 s D160 miss % |','| --- | --- | --- | --- | --- |']
        for r in metrics:
            if r['block']!='B1x' or r['audio']!='phase1_looped':continue
            early=r.get('window_10_60',{});pooled=early.get('pooled',{})
            lines.append(f"| {Path(r['run_dir']).name} | {r['pass_calls']}/{r['N']} | {num(r['d160_miss_pct'])} | {early.get('pass_calls','—')}/{r['N']} | {num(pooled.get('miss_rate_160')*100 if pooled.get('miss_rate_160') is not None else None)} |")
        lines+=['']
    if block=='B3':
        lines+=['The neighbour is calibrated on the idle listener, then warm-up and measured calls run with it active. CUDA-event spans include scheduling delays and are not exclusive GPU occupancy.','', '| Server cores | Requested duty % | Rounded offered duty % | Idle GEMM ms | GEMMs/10 ms slot | Measured event-span p50 range % |','| --- | --- | --- | --- | --- | --- |']
        for pool in sorted((ROOT/'haru-b3').glob('server-c*-d*')):
            if not (pool/'contender.ready').exists():continue
            calibration=json.loads((pool/'contender.ready').read_text());settings=json.loads((pool/'settings.json').read_text());cores=len(settings['server_cpus']);duty=calibration['requested_duty_pct']
            spans=[r.get('contender_event_span_p50_pct') for r in metrics if r['block']=='B3' and r['server_cores']==cores and r['contender_duty']==duty and r.get('contender_event_span_p50_pct') is not None]
            span=(num(min(spans))+'–'+num(max(spans))) if spans else ('0.00' if duty==0 else '—')
            lines.append(f"| {cores} | {num(duty)} | {num(calibration['offered_duty_pct'])} | {num(calibration['gemm_ms'])} | {calibration['iterations_per_period']} | {span} |")
        lines+=['']
    if block=='B2':
        lines+=['Age tables bin steps by step-start time and lag by scheduled-input time, relative to the original group. Speaking fraction is the mean of one-second received non-silent-PCM activity fractions. B2(d) control reuses B1 N=44, aligned, no jitter, fdb_clips, seed 1, 120 s with the same persistent server.','', '| Run | Original-group age window s | Step p50/p95 ms | Rows p50 | Rows=44 step p50/p95 ms (count) | KV used p50 / total | Lag p50/p99 ms | Speaking fraction mean |','| --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in metrics:
            if r['block']!='B2':continue
            for w in r['age_windows']:lines.append(f"| {Path(r['run_dir']).name} | {w['lo']}–{w['hi']} | {pair(w,'step_p50_ms','step_p95_ms')} | {num(w['rows_p50'])} | {pair(w,'full_batch_step_p50_ms','full_batch_step_p95_ms')} ({w.get('full_batch_step_count',0)}) | {pair(w,'kv_used_p50','kv_total')} | {pair(w,'lag_p50_ms','lag_p99_ms')} | {num(w.get('speaking_fraction_mean'))} |")
        lines+=['']
    if block=='B2':
        for r in metrics:
            if r['block']=='B2' and r.get('late_join') and r.get('late_join_per_session'):
                lines+=['### Late-join session comparison','', '| Session group | Actual start after original epoch s | Steady exposure s | Lag p50 ms | Lag p99 ms | D160 miss % | Lag slope ms/s |','| --- | --- | --- | --- | --- | --- | --- |']
                for record in r['late_join_per_session']:
                    if record['sid_client']!='s00043' or not record.get('lag_p50_ms') or not record.get('lag_slope_ms_per_s'):continue
                    sid=record['sid_client'];start=r['session_start_range_s'][sid]
                    lines.append(f"| Fresh `{sid}` | {num(start)} | {record['steady_seconds']} | {num(float(record['lag_p50_ms']))} | {num(float(record['lag_p99_ms']))} | {num(float(record['miss_rate_160'])*100)} | {num(float(record['lag_slope_ms_per_s']))} |")
                old=[x for x in r['late_join_per_session'] if x['sid_client']!='s00043']
                def bounds(key,scale=1):
                    values=[float(x[key])*scale for x in old if x.get(key)]
                    return num(min(values))+'–'+num(max(values)) if values else '—'
                lines.append(f"| 43 aged calls (range) | 0 | {bounds('steady_seconds')} | {bounds('lag_p50_ms')} | {bounds('lag_p99_ms')} | {bounds('miss_rate_160',100)} | {bounds('lag_slope_ms_per_s')} |")
                shared=r.get('late_join_shared_window')
                if shared:
                    lines.append(f"Matched steady observation window, original ages {shared['lo_s']:.3f}–{shared['hi_s']:.3f} s: fresh lag p50/p99 {pair(shared['fresh'],'lag_p50_ms','lag_p99_ms')} ms; aged calls pooled {pair(shared['aged'],'lag_p50_ms','lag_p99_ms')} ms. The fresh call was scheduled to open at 300 s; its first input followed handshake completion, so its real-input end was {r['late_join_real_input_end_s']:.3f} s versus the aged group’s 420 s.")
                lines+=['']
lines+=['## Hypotheses','','H1: At fixed N=32, aligned/no-jitter input gave 1/32 passing calls and 1.70% pooled D160 misses; random phases gave 30/32 and 0.84%, with healthy clients and full admission in both. These seed-1 diagnostics show phase-sensitive outcomes at the same call count; the main two-seed matrix supplies additional comparisons. The shared-audio diagnostics did not reproduce phase-1 passing behavior, including over 10–60 s on the same node/GPU, so the phase-1 shift remains unresolved.','','H2: Across both 480 s cases, full 44-row step medians rose from about 111 to 119 ms and median KV use from 221 to 617/819 blocks between the early and late windows. Lag p99 grew from about 0.50 to 1.47–1.50 s. In the matched 310.823–420 s late-join window, fresh versus aged pooled lag p50/p99 was 293.57/1275.13 versus 209.76/1266.48 ms. Activity and batch composition also changed, so context-length cost is not isolated.','','H3: At N=43, one server core produced approximately 121 ms/s lag growth with 65% median GPU utilization; the 50%-duty contender at 16 cores produced approximately 29 ms/s growth with 97% GPU utilization. Both increased receive-to-step waiting and left censored tails, so host wait alone does not uniquely identify the cause. The combined signatures differ, but advance prediction is not established by these per-run comparisons.','','H4: Haru showed strong degradation under both one-core starvation and 50%-duty GPU contention; across 16/4/2 server cores, smaller median batches accompanied lower median step times while misses and queueing changed much more modestly. Relative comparison with Nemotron requires its separate phase-2 results, and the host and GPU interventions are not equal resource reductions.','','## Invalid attempts and mapping checks','']
invalid_count=0
for block in ['b1','b2','b3']:
    path=ROOT/f'haru-{block}'/'runs.csv'
    if not path.exists():continue
    with path.open() as f:
        for r in csv.DictReader(f):
            if r['valid']=='0':
                invalid_count+=1
                lines.append(f"- `{Path(r['run_dir']).name}`: {r['note']}")
if invalid_count==0:lines.append('No invalid attempts recorded.')
lines+=['', 'Per-run `compact_metrics.json` contains completion-prefix, duplicate, causal-order, and completion/wire-count checks. `threads.jsonl` under each B3 server pool records stage-engine per-thread CPU every 200 ms. Exact host wait uses completion→step timestamps and ordered input mapping; it is not an arbitrary next-step proxy.','','## GPU hours and cleanup','','Pending final accounting and teardown.','']
accounting_path=ROOT/'haru-final-accounting.json'
if accounting_path.exists():
    accounting=json.loads(accounting_path.read_text());matrix=accounting['matrix']
    lines[2]=f"Completed: {matrix['attempts']} measured attempts across {matrix['expected_configurations']} authorized configurations; {matrix['valid_attempts']} valid, {matrix['invalid_attempts']} invalid."
    pending=lines.index('Pending final accounting and teardown.')
    replacement=[f"Allocated GPU-hours: **{accounting['gpu_hours_total']:.3f}**, including startup, discarded warm-ups, measured calls, the coordinator decision pause, and idle allocation time.",'', '| Owned job | Role | Final state | Elapsed seconds | GPU-hours |','| --- | --- | --- | --- | --- |']
    roles={'73953':'B1/B1x/B2 GPU','73954':'B1/B2 client CPU','73955':'B3 GPU','73956':'B3 client / final analysis CPU'}
    for job in ['73953','73954','73955','73956']:
        record=accounting['jobs'][job]
        replacement.append(f"| {job} | {roles[job]} | {record['state']} | {record['elapsed_s']} | {accounting['gpu_hours_by_job'].get(job,0):.3f} |")
    replacement+=['',f"Cleanup verified at {accounting['completed_utc']}: all four owned allocations cancelled; no owned serving, client, sampler, contender, or MPS processes remain. Both private MPS control probes returned `Cannot find MPS control daemon process`; no owned login controllers remain.",'',f"B3 per-thread coverage passed for {accounting['thread_runs_covered']}/21 measured runs, with zero observed process-affinity mismatches. Per-run median sampling intervals were {accounting['thread_interval_p50_range_ms'][0]:.3f}–{accounting['thread_interval_p50_range_ms'][1]:.3f} ms; worst p99 was {accounting['thread_worst_p99_ms']:.3f} ms and maximum gap {accounting['thread_worst_gap_ms']:.3f} ms.",'', 'Raw Slurm Start/End strings use cluster local UTC+08; elapsed seconds determine GPU-hours. Raw evidence: `ccds-ai:~/fdb/capacity_runs/phase2/haru-final-accounting.json`, `haru-cleanup-processes.json`, `haru-matrix-validation.json`, `haru-sacct.txt`, and `haru-b3/thread_coverage.csv`. Per-pool launcher cleanup records and full raw traces remain under the three Haru pools.']
    lines[pending:pending+1]=replacement
(HERE/'RESULTS.md').write_text('\n'.join(lines));print(HERE/'RESULTS.md')
