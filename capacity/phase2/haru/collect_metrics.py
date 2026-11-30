#!/usr/bin/env python3
"""Compact per-run metrics and live mapping checks; raw data stays on cluster."""
import collections,csv,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.home()/'fdb'))
from capacity.loadgen.common import rows
ROOT=Path.home()/'fdb/capacity_runs/phase2'
def q(values,p):return float(np.percentile(values,p)) if values else None
def jsonlines(path):
    if not path.exists():return []
    result=[]
    with path.open() as f:
        for line in f:
            try:result.append(json.loads(line))
            except json.JSONDecodeError:pass
    return result

def collect(dest):
    run=json.loads((dest/'run.json').read_text());summary=json.loads((dest/'summary.json').read_text());valid=json.loads((dest/'validity.json').read_text());sessions=rows(dest,'sessions');per=rows(dest,'per_session');frames=rows(dest,'frames');outputs=rows(dest,'outputs')
    times={s['sid_client']:int(s['start'])+int(s['phase_offset']) for s in sessions};ends={s['sid_client']:int(s['real_end_sched']) for s in sessions};server_to_client={s['sid_server']:s['sid_client'] for s in sessions};observation_ends={s['sid_server']:int(s['end']) for s in sessions};lo=min(times.values())+10*10**9;hi=max(ends.values())
    trace=[]
    for path in (dest/'server_trace').glob('*.jsonl'):trace+=jsonlines(path)
    steps=[r for r in trace if r.get('ev')=='step' and lo<=r['t0']<hi];lookup={(r['pid'],r['t1']):r for r in trace if r.get('ev')=='step'}
    received={(r['sid'],r['seq']):r['ts'] for r in trace if r.get('ev')=='ws_recv'}
    completions=[r for r in trace if r.get('ev')=='frame_done' and r.get('sid') in server_to_client and r['ts']<=observation_ends[r['sid']]];wait=[];causal_bad=0;duplicates=0;seen=set();by_sid=collections.defaultdict(list)
    for r in completions:
        key=(r['sid'],r['seq']);duplicates+=int(key in seen);seen.add(key);by_sid[r['sid']].append(r['seq'])
        sid=server_to_client[r['sid']];sched=times[sid]+r['seq']*400_000_000//3
        step=lookup.get((r['pid'],r['ts']));recv=received.get(key)
        if step is not None and recv is not None:
            if step['t0']<recv:causal_bad+=1
            elif times[sid]+10*10**9<=sched<ends[sid]:wait.append((step['t0']-recv)/1e6)
    prefix_bad=sum(sorted(seq)!=list(range(max(seq)+1)) for seq in by_sid.values() if seq)
    completion_lookup={(r['sid'],r['seq']):r['ts'] for r in completions}
    client_to_server={s['sid_client']:s['sid_server'] for s in sessions};wire_before_completion=0;wire_without_completion=0
    for output in outputs:
        if output.get('matched_k') in ('',None):continue
        completed=completion_lookup.get((client_to_server[output['sid_client']],int(output['matched_k'])))
        if completed is None:wire_without_completion+=1
        elif int(output['t_recv'])<completed:wire_before_completion+=1
    wire_by_sid=collections.Counter(o['sid_client'] for o in outputs);completion_wire_count_differences={sid:len(by_sid.get(s['sid_server'],[]))-wire_by_sid[sid] for s in sessions for sid in [s['sid_client']]}
    slopes=[float(r['lag_slope_ms_per_s']) for r in per if r.get('lag_slope_ms_per_s')]
    passing=sum(bool(r.get('miss_rate_160') and float(r['miss_rate_160'])<.01 and r.get('stalls_per_minute_160') and float(r['stalls_per_minute_160'])<1 and r.get('lag_slope_ms_per_s') and float(r['lag_slope_ms_per_s'])<1 and int(r['right_censored'])==0 and r['errors'] in ('[]','')) for r in per)
    api=[];engine=[]
    for r in jsonlines(dest/'samplers/host.jsonl'):
        if lo<=r['ts']<hi and r.get('processes'):
            api.append(r['processes'][0]['cpu_pct']);engine.append(sum(x['cpu_pct'] for x in r['processes'][1:]))
    gpu=[r['gpu_utilization'] for r in jsonlines(dest/'samplers/gpu.jsonl') if lo<=r['ts']<hi]
    backlog_end=sum(int(f['t_sched'])<hi for f in frames)-sum(r['ts']<hi for r in completions)
    backlog_observed=max(0,len(frames)-len(seen));p=summary['pooled']
    metrics=dict(metrics_schema=2,run_dir=str(dest),block=run['block'],N=run['N'],phase=run['phase'],jitter=run['jitter'],audio=run['audio'],duration_s=run['duration_s'],server_cores=run['server_cores'],contender_duty=run['contender_duty'],seed=run['seed'],late_join=run.get('late_join',False),admitted=valid['admitted'],valid=valid['valid'],pass_calls=passing,d160_miss_pct=p['miss_rate_160']*100 if p['miss_rate_160'] is not None else None,b160_stalls_min=p['stalls_per_minute_160'],lag_slope_min=min(slopes) if slopes else None,lag_slope_max=max(slopes) if slopes else None,step_p50_ms=q([(r['t1']-r['t0'])/1e6 for r in steps],50),step_p95_ms=q([(r['t1']-r['t0'])/1e6 for r in steps],95),rows_p50=q([r['rows'] for r in steps],50),rows_p95=q([r['rows'] for r in steps],95),host_wait_p50_ms=q(wait,50),host_wait_p99_ms=q(wait,99),api_cpu_p95=q(api,95),engine_cpu_p95=q(engine,95),gpu_util_p50=q(gpu,50),backlog_real_end=backlog_end,backlog_observation_end=backlog_observed,raw_lateness_p99_ms=valid['raw_lateness_p99_ms'],residual_lateness_p99_ms=valid['residual_lateness_p99_ms'],wire_right_censored=p['right_censored'],mapping_validation=dict(completion_duplicates=duplicates,nonprefix_sessions=prefix_bad,causal_violations=causal_bad,wire_before_completion=wire_before_completion,wire_without_completion=wire_without_completion,completion_minus_wire_count_by_session=completion_wire_count_differences),age_windows=[])
    neighbour=jsonlines(Path(run['server_pool'])/'contender.jsonl')
    calibration=next((r for r in neighbour if r.get('ev')=='calibration'),{})
    duty_records=[r for r in neighbour if r.get('ev')=='duty' and lo<=r.get('ts',0)<hi]
    metrics['contender_calibration']=calibration
    metrics['contender_event_span_p50_pct']=q([r['event_span_pct'] for r in duty_records if r.get('event_span_pct') is not None],50)
    metrics['contender_late_slots']=sum(r.get('late_slots',0) for r in duty_records)
    # Fixed global-age bins for B2 (age measured from the original simultaneous group).
    if run['block']=='B2':
        metrics['age_schema']=2
        timeline=rows(dest,'timeline');lag_rows=rows(dest,'lags');origin=min(times.values())
        for lower,upper in [(10,120),(120,240),(240,300),(300,360),(360,420),(420,480)]:
            if lower>=run['duration_s']:continue
            selected=[r for r in steps if lower<=(r['t0']-origin)/1e9<upper]
            bins=[r for r in timeline if lower<=int(r['second'])<upper]
            lags=[float(r['lag_ms']) for r in lag_rows if lower<=(int(r['t_sched'])-origin)/1e9<upper and r.get('steady')=='1']
            metrics['age_windows'].append(dict(lo=lower,hi=upper,step_p50_ms=q([(r['t1']-r['t0'])/1e6 for r in selected],50),step_p95_ms=q([(r['t1']-r['t0'])/1e6 for r in selected],95),rows_p50=q([r['rows'] for r in selected],50),kv_used_p50=q([r['kv_used_blocks'] for r in selected if r.get('kv_used_blocks') is not None],50),kv_total=q([r['kv_total_blocks'] for r in selected if r.get('kv_total_blocks') is not None],50),full_batch_step_count=sum(r['rows']==run['N'] for r in selected),full_batch_step_p50_ms=q([(r['t1']-r['t0'])/1e6 for r in selected if r['rows']==run['N']],50),full_batch_step_p95_ms=q([(r['t1']-r['t0'])/1e6 for r in selected if r['rows']==run['N']],95),lag_p50_ms=q(lags,50),lag_p99_ms=q(lags,99),speaking_fraction_mean=float(np.mean([float(r['speaking_fraction']) for r in bins if r.get('speaking_fraction')])) if any(r.get('speaking_fraction') for r in bins) else None))
        metrics['session_start_range_s']={sid:(start-origin)/1e9 for sid,start in times.items()}
        if run.get('late_join'):
            metrics['late_join_per_session']=per
            fresh_id=f"s{run['N']-1:05d}";common_lo=times[fresh_id]+10_000_000_000;common_hi=min(end for sid,end in ends.items() if sid!=fresh_id)
            shared={}
            for group,fresh in [('fresh',True),('aged',False)]:
                values=[float(r['lag_ms']) for r in lag_rows if (r['sid_client']==fresh_id)==fresh and common_lo<=int(r['t_sched'])<common_hi and r.get('steady')=='1']
                shared[group]=dict(frames=len(values),lag_p50_ms=q(values,50),lag_p99_ms=q(values,99))
            metrics['late_join_shared_window']=dict(lo_s=(common_lo-origin)/1e9,hi_s=(common_hi-origin)/1e9,**shared)
            metrics['late_join_real_input_end_s']=(max(ends.values())-origin)/1e9
    if (dest/'window_10_60/summary.json').exists():
        early=json.loads((dest/'window_10_60/summary.json').read_text());early_per=rows(dest/'window_10_60','per_session')
        metrics['window_10_60']=dict(pooled=early['pooled'],pass_calls=sum(float(r['miss_rate_160'])<.01 and float(r['stalls_per_minute_160'])<1 and float(r['lag_slope_ms_per_s'])<1 and int(r['right_censored'])==0 for r in early_per if r.get('miss_rate_160') and r.get('lag_slope_ms_per_s')))
    (dest/'compact_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');return metrics

all_metrics=[]
for pool in ['haru-b1','haru-b2','haru-b3']:
    path=ROOT/pool/'runs.csv'
    if not path.exists():continue
    with path.open() as f:manifest=list(csv.DictReader(f))
    for entry in manifest:
        dest=Path(entry['run_dir'])
        if not (dest/'summary.json').exists():continue
        try:
            cached=json.loads((dest/'compact_metrics.json').read_text()) if (dest/'compact_metrics.json').exists() else {}
            current=cached.get('metrics_schema')==2 and (cached.get('block')!='B2' or cached.get('age_schema')==2)
            all_metrics.append(cached if current else collect(dest))
        except Exception as e:print(str(dest)+': '+repr(e),file=sys.stderr)
(ROOT/'haru-compact-metrics.json').write_text(json.dumps(all_metrics,indent=2)+'\n');print(json.dumps(dict(runs=len(all_metrics),valid=sum(r['valid'] for r in all_metrics))))
