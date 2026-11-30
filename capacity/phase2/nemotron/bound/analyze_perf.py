#!/usr/bin/env python3
"""Compact actual-row native phase and matched capacity evidence."""
import collections,csv,gzip,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'fdb/capacity_runs/phase2/nemotron-bound'
owned_job=json.loads((ROOT/'controls/owned_jobs.json').read_text())['gpu_job']
def stat(v):
 return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95))) if v else dict(n=0)
result=dict(phases={},capacity=[])
for role in ['baseline','patched']:
 by=collections.defaultdict(list)
 for path in (ROOT/'perf'/role).glob('servers/*/prof/steps-*.jsonl'):
  provenance=path.parent.parent/'orchestration.json'
  if not provenance.exists() or str(json.loads(provenance.read_text())['job'])!=str(owned_job):continue
  for line in path.open():
   try:r=json.loads(line)
   except ValueError:continue
   if r.get('mode')=='timer' and r.get('tag','').startswith('phase-n') and r.get('rows'):by[r['rows']].append(r)
 out={}
 for rows,steps in sorted(by.items()):
  phases=collections.defaultdict(lambda:collections.defaultdict(list))
  for step in steps:
   values=collections.defaultdict(lambda:collections.defaultdict(float))
   for p in step['phases']:
    n=p['name'];i=p['idx'];values[n]['wall_ms']+=p['wall_ms'];values[n]['cpu_ms']+=p['cpu_ms'];values[n]['gpu_event_ms']+=step['gpu_event_ms'][f'{i}:end']-step['gpu_event_ms'][f'{i}:start']
   values['other']['wall_ms']=step['wall_ms']-sum(x['wall_ms'] for n,x in values.items() if n!='other')
   values['other']['cpu_ms']=step['cpu_ms']-sum(x['cpu_ms'] for n,x in values.items() if n!='other')
   values['other']['gpu_event_ms']=step['gpu_event_ms']['step:end']-sum(x['gpu_event_ms'] for n,x in values.items() if n!='other')
   for name,d in values.items():
    for k,v in d.items():phases[name][k].append(v)
  out[rows]=dict(wall_ms=stat([s['wall_ms'] for s in steps]),cpu_ms=stat([s['cpu_ms'] for s in steps]),gpu_event_ms=stat([s['gpu_event_ms']['step:end'] for s in steps]),phases={n:{k:stat(v) for k,v in values.items()} for n,values in phases.items()},host_read_wall_ms=stat([sum(x['wall_ms'] for x in s.get('host_reads',[])) for s in steps]),host_read_cpu_ms=stat([sum(x['cpu_ms'] for x in s.get('host_reads',[])) for s in steps]),tags=dict(collections.Counter(s['tag'] for s in steps)))
 result['phases'][role]=out
 result[role+'_slope']={}
 for lo,hi in [(1,4),(1,5),(1,8)]:
  keys=list(range(lo,hi+1))
  if all(k in out and out[k]['wall_ms']['n']>=30 for k in keys):
   ys=[out[k]['wall_ms']['p50'] for k in keys];p=np.polyfit(keys,ys,1)
   result[role+'_slope'][f'{lo}-{hi}']=dict(ols_ms_per_row=float(p[0]),endpoint_ms_per_row=(ys[-1]-ys[0])/(hi-lo),intercept_ms=float(p[1]))
 for path in sorted((ROOT/'perf'/role).glob('capacity-*/perf_metrics.json')):
  m=json.loads(path.read_text());run=json.loads((path.parent/'run.json').read_text())
  provenance=Path(run['server_pool'])/'orchestration.json'
  if str(json.loads(provenance.read_text())['job'])!=str(owned_job):continue
  f=run['phase2_factors'];c=m['central_window'];p=m['processing']
  result['capacity'].append(dict(role=role,N=f['N'],phase=f['phase'],seed=f['seed'],duration=f['duration'],valid=m['validity']['valid'],validity=m['validity'],processing=p,stages=m['stages'],gpu_util=c['gpu_util_pct'],stage_main_cpu_pct=c['stage_main_cpu_pct'],codec_frames_per_s=c['codec_frames_per_s'],codec_throughput_per_session=c['codec_throughput_per_session'],backlog_above_known_startup_total=c.get('backlog_above_known_startup_total'),backlog_at_real_end_total=c['backlog_at_real_end_total'],backlog_at_real_end=c['backlog_at_real_end'],stage_frames_per_s=c.get('stage_frames_per_s'),queue_components_at_real_end=c.get('queue_components_at_real_end'),host_wait=m['host_wait'],input_source_exposure=m.get('input_source_exposure'),path=str(path.parent)))
result['capacity'].sort(key=lambda c:(c['role'],c['N'],0 if c['phase']=='random' else 1,c['seed']))
pairs=collections.defaultdict(dict)
for c in result['capacity']:
 with gzip.open(Path(c['path'])/'sessions.csv.gz','rt') as f:
  inputs={s['sid_client']:[s['audio_source'],s['audio_offset_frames'],s['phase_offset']] for s in csv.DictReader(f)}
 pairs[(c['N'],c['phase'],c['seed'])][c['role']]=inputs
result['paired_input_checks']=[dict(N=n,phase=phase,seed=seed,input_identical=v['baseline']==v['patched'],inputs=v['baseline']) for (n,phase,seed),v in pairs.items() if set(v)=={'baseline','patched'}]
(ROOT/'perf_summary.json').write_text(json.dumps(result,indent=2)+'\n')
for role,data in result['phases'].items():print('PHASE',role,{r:dict(n=v['wall_ms']['n'],p50=v['wall_ms']['p50']) for r,v in data.items()})
for c in result['capacity']:print('CAPACITY',c['role'],c['N'],c['phase'],c['seed'],c['processing']['strict_pass_calls'],c['processing']['D160_miss_percent'],c['processing']['B160_virtual_stalls_per_minute'],c['processing']['slope_max'])
