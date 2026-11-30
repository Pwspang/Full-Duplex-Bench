#!/usr/bin/env python3
"""Per-session processed rates, backlog and lag from frame_done prefixes."""
import argparse,collections,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run);sm=json.loads((root/'client/smoke.json').read_text());duration=sm['seconds'];wanted={s['sid']:s['t_start'] for s in sm['sessions'] if s.get('sid') and s.get('t_start')};recv=collections.defaultdict(list);done=collections.defaultdict(dict);steps=[]
for file in (root/'trace').glob('*.jsonl'):
    for line in file.open():
        r=json.loads(line);sid=r.get('sid')
        if r.get('ev')=='ws_recv' and sid in wanted:recv[sid].append(r['ts'])
        elif r.get('ev')=='frame_done' and sid in wanted:done[(sid,str(r['stage']))][r['seq']]=r['ts']
        elif r.get('ev')=='step':steps.append(r)
report=[]
for sid,start in wanted.items():
    windows=[]
    for t in range(0,int(duration),10):
        lo=start+t*10**9;hi=min(start+int(duration*10**9),lo+10*10**9);secs=(hi-lo)/1e9
        counts={stage:sum(lo<=ts<hi for ts in done[(sid,stage)].values()) for stage in ['0','1','2']}
        windows.append(dict(t0_s=t,t1_s=t+secs,received=sum(lo<=ts<hi for ts in recv[sid]),rate_hz={k:v/secs for k,v in counts.items()},backlog=sum(ts<hi for ts in recv[sid])-sum(ts<hi for ts in done[(sid,'2')].values())))
    steady=[(k,ts) for k,ts in sorted(done[(sid,'2')].items()) if k*.08>=10 and ts<=start+int(duration*1e9)]
    all_after_warm=[(k,ts) for k,ts in sorted(done[(sid,'2')].items()) if ts>=start+10*10**9 and ts<=start+int(duration*1e9)]
    def slope(pairs):
        if len(pairs)<2:return None
        x=np.array([k*.08 for k,ts in pairs]);lag=np.array([(ts-start-k*80_000_000)/1e6 for k,ts in pairs]);return float(np.polyfit(x,lag,1)[0])
    late=[(k,ts) for k,ts in sorted(done[(sid,'2')].items()) if k*.08>=duration-30 and ts<=start+int(duration*1e9)]
    lag_values=[(ts-start-k*80_000_000)/1e6 for k,ts in steady]
    lag_stats=dict(p50=float(np.percentile(lag_values,50)),p99=float(np.percentile(lag_values,99))) if lag_values else {}
    report.append(dict(lag_ms=lag_stats,late_lag_slope_ms_per_s=slope(late),sid=sid,windows=windows,lag_slope_ms_per_input_s=slope(steady),lag_slope_after_completion_age_10s=slope(all_after_warm),completed={stage:len(done[(sid,stage)]) for stage in ['0','1','2']}))
start=min(wanted.values());lo=start+10*10**9;hi=start+int(duration*1e9);edges=[];by_stage=collections.defaultdict(list)
for r in steps:
    t0=max(lo,r['t0']);t1=min(hi,r['t1'])
    if t1>t0:
        edges.extend([(t0,1),(t1,-1)]);by_stage[str(r['stage'])].append(dict(ms=(r['t1']-r['t0'])/1e6,rows=r['rows']))
active=0;previous=lo;overlap=0;busy=0
for ts,delta in sorted(edges):
    if active:busy+=ts-previous
    if active>=2:overlap+=ts-previous
    active+=delta;previous=ts
stages={stage:dict(step_ms_p50=float(np.percentile([r['ms'] for r in rows],50)),step_ms_p95=float(np.percentile([r['ms'] for r in rows],95)),rows_p50=float(np.percentile([r['rows'] for r in rows],50)),rows_p95=float(np.percentile([r['rows'] for r in rows],95))) for stage,rows in by_stage.items()}
result=dict(run=root.name,seconds=duration,sessions=report,stages=stages,engine_overlap_pct=100*overlap/(hi-lo),engine_any_busy_pct=100*busy/(hi-lo))
(root/'frame_rates.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
