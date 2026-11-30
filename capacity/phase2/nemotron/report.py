#!/usr/bin/env python3
"""Build compact review tables without copying raw traces to the workstation."""
import sys,json,csv,collections
from pathlib import Path
RAW=Path.home()/'fdb/capacity_runs/phase2';OUT=Path(__file__).resolve().parent

def fmt(v):
    if v is None:return '—'
    if isinstance(v,int):return str(v)
    if isinstance(v,(list,tuple)):return '/'.join(fmt(x) for x in v)
    return f'{v:.3f}'

def read(path):return json.loads(path.read_text()) if path.exists() else {}
allruns=[];lines=['# Nemotron phase 2 results','', 'Raw root: `ccds-ai:~/fdb/capacity_runs/phase2/nemotron-b{1,2,3,4}/`. This report is generated from the per-run manifests and exact frame completion summaries; raw traces remain on the cluster.','', 'D160 and B160 below use **server codec completion**, including virtual completion stalls rather than measured audio playout stalls. Native Nemotron wire packets have no explicit input index, so end-to-end audio capacity is not certified. Pass calls require each call to meet D160 <1%, B160 <1/session-minute, lag slope <1 ms/s, complete observed real-input coverage, and valid admission/client health. The parenthesized observed-only count ignores censored terminal frames; inspect backlog with these counts.','', 'Input-age window is [10 s, real end); paced drain appends are excluded. Steps use engine wall time and count each step once. Host wait joins each thinker `frame_done(sid,seq)` to its completing step by identical `(pid,t1)` and to `ws_recv(sid,seq)`; it includes queueing before that completing step. CPU p95 is the sampled aggregate (100% = one core); GPU util includes the run/drain interval.','', 'All runs use MPS 100%. The contender uses its own physical core and the same calibrated 2048² FP16 GEMM procedure at 0/25/50% offered duty, with identical buffers/process at duty 0. Run metadata saves CPU masks and source hashes. Client validity uses residual p99 ≤2 ms against the exact seeded intended send schedule, as authorized by the coordinator; nominal schedule remains the lag/deadline basis. Raw and residual send lateness are preserved in each run.json and runs.csv.','']
for b in [1,2,3,4]:
    manifest=RAW/f'nemotron-b{b}/runs.csv';records=list(csv.DictReader(manifest.open())) if manifest.exists() else []
    lines += [f'## B{b}','', '| Run / factors | Admit N | Pass/N (observed only) | D160 % | B160 /min | Slope min/max ms/s | Thinker step p50/p95 ms | Rows p50/p95 | Host wait p50/p99 ms | API/engine CPU p95 % | GPU p50 % | End backlog | Valid |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in records:
        d=Path(r['run_dir']);m=read(d/'phase2_metrics.json');p=m.get('processing',{});step=m.get('stages',{}).get('0',{});host=m.get('host_wait',{});sam=m.get('samplers',{});admit=m.get('admission',{}).get('admitted');v=read(d/'validity.json');factors=f"{d.name}: N={r['N']}, {r['phase']}, {r['jitter']}, seed={r['seed']}, c={r['server_cores']}, duty={r['contender_duty']}, {r['audio']}, {r['duration_s']}s, {r['start']}"
        vals=[factors,fmt(admit),f"{p.get('strict_pass_calls','—')}/{r['N']} ({p.get('observed_threshold_pass_calls','—')})",fmt(p.get('D160_miss_percent')),fmt(p.get('B160_virtual_stalls_per_minute')),fmt([p.get('slope_min'),p.get('slope_max')]),fmt([step.get('step_p50_ms'),step.get('step_p95_ms')]),fmt([step.get('rows_p50'),step.get('rows_p95')]),fmt([host.get('p50_ms'),host.get('p99_ms')]),fmt([sam.get('api_cpu_p95'),sam.get('engine_cpu_p95')]),fmt(sam.get('gpu_util_p50')),fmt(p.get('backlog_at_end')),r['valid']]
        lines.append('| '+' | '.join(vals)+' |');allruns.append((b,r,m))
    lines.append('')
    if b==2:
        for _,r,m in [x for x in allruns if x[0]==2 and x[1]['valid']=='1' and (x[1]['audio'] in ['busy','mostly_silent'] or x[1]['start']=='late_join')]:
            lines += [f"Age bins, `{Path(r['run_dir']).name}` (30-second bins; per-session p50):",'', '| Session | Age bin s | Codec lag p50 ms | Thinker step p50 ms | Thinker rows p50 | Talker step p50 ms | Codec step p50 ms |','|---|---:|---:|---:|---:|---:|---:|']
            for a in m.get('age_bins',[]):
                if a['age_bin_s'] in [0,60,150,300,390,450]:lines.append('| '+' | '.join([a['sid'],str(a['age_bin_s']),fmt(a['lag_p50_ms']),fmt(a['thinker_step_p50_ms']),fmt(a['rows_p50']),fmt(a.get('stage1_step_p50_ms')),fmt(a.get('stage2_step_p50_ms'))])+' |')
            lines.append('')
lines += ['## Hypotheses','', '<Factual interpretation added after all runs complete.>','', '## Invalid attempts and block failures','']
invalid=[(b,r) for b,r,m in allruns if r['valid']!='1']
lines += [f"- B{b} `{Path(r['run_dir']).name}`: {r['note']}" for b,r in invalid] or ['None recorded.']
lines += ['','## Resource use and cleanup','']
for stream in ['b12','b34']:
    clean=read(RAW/f'nemotron-{stream}-cleanup.json')
    lines += [f"`{stream}`: `{json.dumps(clean,sort_keys=True)}`",'']
(OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
(OUT/'all_metrics.json').write_text(json.dumps([dict(block=b,manifest=r,metrics=m) for b,r,m in allruns],indent=2)+'\n')
