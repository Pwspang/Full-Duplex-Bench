#!/usr/bin/env python3
"""Reduce opt-in timings and CUPTI Chrome traces; raw traces stay on cluster."""
import bisect
import collections
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'fdb/capacity_runs/phase2/nemotron-bound'

def stats(xs):
    return dict(n=len(xs),mean=float(np.mean(xs)),p50=float(np.median(xs)),p95=float(np.percentile(xs,95))) if xs else dict(n=0)
def union(intervals):
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(out[-1][1],b))
        else:out.append((a,b))
    return out
def length(intervals):return sum(b-a for a,b in union(intervals))
def read_steps():
    rows=[]
    for path in ROOT.glob('servers/*/prof/steps-*.jsonl'):
        for line in path.open():
            try:r=json.loads(line)
            except ValueError:continue
            if r.get('rows'):rows.append(r)
    return rows
TIMERS=read_steps()
# Primary latency curve: process not previously touched by torch.profiler.
CLEAN_TIMERS=[s for s in TIMERS if s['tag'].startswith('clean-timer-')]
bytag=collections.defaultdict(list)
for r in TIMERS:bytag[r['tag']].append(r)
result=dict(timer={},profiler={},overhead={},timer_by_tag={})
for tag,steps in bytag.items():
    result['timer_by_tag'][tag]={str(rows):dict(wall_ms=stats([s['wall_ms'] for s in steps if s['rows']==rows]),cpu_ms=stats([s['cpu_ms'] for s in steps if s['rows']==rows])) for rows in sorted(set(s['rows'] for s in steps))}
for rows in range(1,6):
    steps=[s for s in CLEAN_TIMERS if s['mode']=='timer' and s['rows']==rows]
    phases=collections.defaultdict(lambda:collections.defaultdict(list))
    reads=collections.defaultdict(list)
    for s in steps:
        accum=collections.defaultdict(lambda:collections.defaultdict(float))
        for p in s['phases']:
            name=p['name'];idx=p['idx']
            accum[name]['wall_ms']+=p['wall_ms'];accum[name]['cpu_ms']+=p['cpu_ms']
            accum[name]['event_ms']+=s['gpu_event_ms'][f'{idx}:end']-s['gpu_event_ms'][f'{idx}:start']
        for key in ['wall_ms','cpu_ms']:
            accum['other'][key]=s[key]-sum(v[key] for v in accum.values())
        accum['other']['event_ms']=s['gpu_event_ms']['step:end']-sum(v['event_ms'] for k,v in accum.items() if k!='other')
        for name,vals in accum.items():
            for key,value in vals.items():phases[name][key].append(value)
        for p in s.get('host_reads',[]):reads[p['name']].append(p['wall_ms'])
    result['timer'][rows]=dict(wall_ms=stats([s['wall_ms'] for s in steps]),cpu_ms=stats([s['cpu_ms'] for s in steps]),event_ms=stats([s['gpu_event_ms']['step:end'] for s in steps]),phases={n:{k:stats(v) for k,v in d.items()} for n,d in phases.items()},host_reads_per_call_ms={k:stats(v) for k,v in reads.items()},host_read_total_ms=stats([sum(p['wall_ms'] for p in s.get('host_reads',[])) for s in steps]),host_read_cpu_total_ms=stats([sum(p['cpu_ms'] for p in s.get('host_reads',[])) for s in steps]))

    result['timer'][rows]['perception_by_position']={str(i):{key:stats([([p for p in step['phases'] if p['name']=='perception'][i][key] if key!='event_ms' else (lambda p:step['gpu_event_ms'][f"{p['idx']}:end"]-step['gpu_event_ms'][f"{p['idx']}:start"])([p for p in step['phases'] if p['name']=='perception'][i])) for step in steps if len([p for p in step['phases'] if p['name']=='perception'])>i]) for key in ['wall_ms','cpu_ms','event_ms']} for i in range(rows)}

for path in ROOT.glob('servers/*/prof/*.chrome.json'):
    print('TRACE',path,flush=True)
    raw=json.loads(path.read_text());events=raw.get('traceEvents',raw) if isinstance(raw,dict) else raw
    events=[e for e in events if e.get('ph')=='X' and 'dur' in e]
    steps=sorted([e for e in events if e.get('name')=='CAP/step' and e.get('cat')=='user_annotation'],key=lambda e:e['ts'])
    if not steps:continue
    phases=[e for e in events if e.get('name','').startswith('CAP/') and e['name']!='CAP/step' and e.get('cat')=='user_annotation']
    # Empty scheduling polls have no recorded timer row or perception call.
    perception_ts=sorted(e['ts'] for e in phases if e['name'].startswith('CAP/perception/'))
    steps=[e for e in steps if (lambda k: k<len(perception_ts) and perception_ts[k]<e['ts']+e['dur'])(bisect.bisect_left(perception_ts,e['ts']))]
    starts=[e['ts'] for e in steps]
    runtime=[e for e in events if e.get('cat') in ['cuda_runtime','cuda_driver']]
    kernels=[e for e in events if e.get('cat')=='kernel']
    copies=[e for e in events if e.get('cat') in ['gpu_memcpy','gpu_memset']]
    cpuops=[e for e in events if e.get('cat')=='cpu_op']
    sync_annotations=[e for e in events if e.get('name','').startswith('CAP_SYNC/') and e.get('cat')=='user_annotation']
    stepdata=[]
    runtime_map={}
    for e in runtime:
        corr=e.get('args',{}).get('correlation')
        if corr is not None:runtime_map[corr]=e
    def cpu_owner(e):
        j=bisect.bisect_right(starts,e['ts'])-1
        if j>=0 and e['ts']<=steps[j]['ts']+steps[j]['dur'] and e.get('pid')==steps[j].get('pid') and e.get('tid')==steps[j].get('tid'):return j
    ops_by_step=collections.defaultdict(list)
    runtime_by_step=collections.defaultdict(list)
    for event in cpuops:
        index=cpu_owner(event)
        if index is not None:ops_by_step[index].append(event)
    for event in runtime:
        index=cpu_owner(event)
        if index is not None:runtime_by_step[index].append(event)
    sync_by_step=collections.defaultdict(list)
    for event in sync_annotations:
        index=cpu_owner(event)
        if index is not None:sync_by_step[index].append(event)
    phase_by_step=collections.defaultdict(list)
    for e in phases:
        j=cpu_owner(e)
        if j is not None:phase_by_step[j].append(e)
    def owner_phase(e,j):
        for p in phase_by_step[j]:
            if p['ts']<=e['ts']<=p['ts']+p['dur']:return p['name'].split('/')[1]
        return 'other'
    dtoh_by_step=collections.defaultdict(list)
    copy_api_by_step=collections.defaultdict(list)
    assigned=collections.defaultdict(list);unassigned=0
    for e in kernels+copies:
        launch=runtime_map.get(e.get('args',{}).get('correlation'))
        if launch is None:
            unassigned+=1;continue
        j=cpu_owner(launch)
        if j is None:continue
        assigned[j].append((e,owner_phase(launch,j),launch.get('name')))
        if e.get('cat')=='gpu_memcpy':
            copy_api_by_step[j].append(launch)
            if 'DtoH' in e['name']:dtoh_by_step[j].append(launch)
    tag=path.name.rsplit('-',1)[0]
    recorded=bytag[tag]
    if len(recorded)!=len(steps):
        print('COUNT MISMATCH',tag,len(recorded),len(steps),flush=True)
    for j,s in enumerate(steps):
        if j>=len(recorded):continue
        r=recorded[j]
        phases_out={}
        for name in ['perception','backbone','logits','sampler','other']:
            entries=[e for e,n,_ in assigned[j] if n==name]
            ks=[e for e in entries if e.get('cat')=='kernel']
            intervals=[(e['ts'],e['ts']+e['dur']) for e in ks]
            graph=[e for e,n,launch in assigned[j] if n==name and e.get('cat')=='kernel' and launch and 'GraphLaunch' in launch]
            ops=[e for e in ops_by_step[j] if owner_phase(e,j)==name]
            rt=[e for e in runtime_by_step[j] if owner_phase(e,j)==name]
            sync=[e for e in rt if 'Synchronize' in e['name'] or e['name'] in ['cudaMemcpy','cuMemcpyDtoH','cuMemcpyDtoH_v2']]
            eventspan=sum(r['gpu_event_ms'][f"{p['idx']}:end"]-r['gpu_event_ms'][f"{p['idx']}:start"] for p in r['phases'] if p['name']==name)
            if name=='other':eventspan=r['gpu_event_ms']['step:end']-sum(r['gpu_event_ms'][f"{p['idx']}:end"]-r['gpu_event_ms'][f"{p['idx']}:start"] for p in r['phases'])
            wall_ms=sum(p['wall_ms'] for p in r['phases'] if p['name']==name)
            thread_cpu_ms=sum(p['cpu_ms'] for p in r['phases'] if p['name']==name)
            if name=='other':
                wall_ms=r['wall_ms']-sum(p['wall_ms'] for p in r['phases'])
                thread_cpu_ms=r['cpu_ms']-sum(p['cpu_ms'] for p in r['phases'])
            phases_out[name]=dict(dtoh_api_ms=length([(e['ts'],e['ts']+e['dur']) for e in dtoh_by_step[j] if owner_phase(e,j)==name])/1000,all_copy_api_ms=length([(e['ts'],e['ts']+e['dur']) for e in copy_api_by_step[j] if owner_phase(e,j)==name])/1000,wall_ms=wall_ms,thread_cpu_ms=thread_cpu_ms,host_read_ms=length([(e['ts'],e['ts']+e['dur']) for e in sync_by_step[j] if owner_phase(e,j)==name])/1000,kernels=len(ks),kernel_busy_ms=length(intervals)/1000,kernel_sum_ms=sum(e['dur'] for e in ks)/1000,event_ms=eventspan,gpu_gap_ms=eventspan-length(intervals)/1000,graph_kernel_ms=length([(e['ts'],e['ts']+e['dur']) for e in graph])/1000,cpu_op_union_ms=length([(e['ts'],e['ts']+e['dur']) for e in ops])/1000,runtime_sync_ms=length([(e['ts'],e['ts']+e['dur']) for e in sync])/1000,runtime_total_ms=length([(e['ts'],e['ts']+e['dur']) for e in rt])/1000)
        ks=[e for e,_,_ in assigned[j] if e.get('cat')=='kernel']
        intervals=union([(max(e['ts'],s['ts']),min(e['ts']+e['dur'],s['ts']+s['dur'])) for e in ks if e['ts']<s['ts']+s['dur'] and e['ts']+e['dur']>s['ts']])
        busy=length(intervals)/1000
        gaps=[];previous=s['ts']
        for a,b in intervals:
            if a>previous:gaps.append((a-previous)/1000)
            previous=b
        if previous<s['ts']+s['dur']:gaps.append((s['ts']+s['dur']-previous)/1000)
        all_sync=[e for e in runtime_by_step[j] if ('Synchronize' in e['name'] or e['name'] in ['cudaMemcpy','cuMemcpyDtoH','cuMemcpyDtoH_v2'])]
        sync_intervals=union([(e['ts'],e['ts']+e['dur']) for e in sync_by_step[j]])
        sync_busy=length([(max(a,c),min(b,d)) for a,b in intervals for c,d in sync_intervals if max(a,c)<min(b,d)])/1000
        sync_ms=length(sync_intervals)/1000
        stepdata.append(dict(identified_wait_ms=length([(e['ts'],e['ts']+e['dur']) for e in sync_by_step[j]+dtoh_by_step[j]+all_sync])/1000,all_copy_api_ms=length([(e['ts'],e['ts']+e['dur']) for e in copy_api_by_step[j]])/1000,host_read_ms=sync_ms,named_runtime_sync_ms=length([(e['ts'],e['ts']+e['dur']) for e in all_sync])/1000,sync_gpu_busy_overlap_ms=sync_busy,gpu_busy_outside_sync_ms=busy-sync_busy,neither_gpu_nor_sync_ms=s['dur']/1000-busy-sync_ms+sync_busy,rows=r['rows'],wall_ms=s['dur']/1000,cpu_ms=r['cpu_ms'],kernel_busy_ms=busy,gpu_idle_in_cpu_step_ms=s['dur']/1000-busy,largest_idle_gap_ms=max(gaps,default=0),idle_gaps_over_10us=sum(g>.01 for g in gaps),phases=phases_out))
    summary={}
    for rows in range(1,6):
        group=[r for r in stepdata if r['rows']==rows]
        if not group:continue
        fields=['identified_wait_ms','all_copy_api_ms','host_read_ms','named_runtime_sync_ms','sync_gpu_busy_overlap_ms','gpu_busy_outside_sync_ms','neither_gpu_nor_sync_ms','wall_ms','cpu_ms','kernel_busy_ms','gpu_idle_in_cpu_step_ms','largest_idle_gap_ms','idle_gaps_over_10us']
        summary[rows]={k:stats([r[k] for r in group]) for k in fields}
        summary[rows]['phases']={n:{k:stats([r['phases'][n][k] for r in group]) for k in group[0]['phases'][n]} for n in group[0]['phases']}
    top=collections.defaultdict(lambda:[0,0])
    for e in kernels:top[e['name']][0]+=e['dur']/1000;top[e['name']][1]+=1
    rt_top=collections.defaultdict(lambda:[0,0])
    for e in runtime:
        if cpu_owner(e) is not None:rt_top[e['name']][0]+=e['dur']/1000;rt_top[e['name']][1]+=1
    result['profiler'][tag]=dict(runtime_top15=[dict(name=k,total_ms=v[0],count=v[1]) for k,v in sorted(rt_top.items(),key=lambda kv:-kv[1][0])[:15]],trace=str(path),steps=len(steps),recorded_steps=len(recorded),kernels=len(kernels),unassigned_gpu_activities=unassigned,by_rows=summary,top15=[dict(name=k,total_ms=v[0],count=v[1]) for k,v in sorted(top.items(),key=lambda kv:-kv[1][0])[:15]],category_counts=dict(collections.Counter(e.get('cat') for e in events)))
    (ROOT/(tag+'-steps-summary.json')).write_text(json.dumps(stepdata,indent=2)+'\n')

for tag in ['control-n1','timer-n1','clean-timer-n1']:
    dest=ROOT/tag
    if not dest.exists():continue
    run=json.loads((dest/'run.json').read_text())
    rows=[]
    for path in dest.glob('sessions.csv.gz'):
        with gzip.open(path,'rt') as f:rows=list(csv.DictReader(f))
    if not rows:
        for path in dest.glob('worker-*/sessions.csv.gz'):
            with gzip.open(path,'rt') as f:rows.extend(csv.DictReader(f))
    if not rows:continue
    lo=max(int(s['start'])+int(s['phase_offset']) for s in rows)+10_000_000_000
    hi=min(int(s['real_end_sched']) for s in rows)
    durations=[]
    for path in (dest/'trace').glob('0-*.jsonl'):
        for line in path.open():
            r=json.loads(line)
            if r.get('ev')=='step' and lo<=r['t0']<hi and r['rows']==1:durations.append((r['t1']-r['t0'])/1e6)
    result['overhead'][tag]=stats(durations)
(ROOT/'bound_summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='profiler'},indent=2))
