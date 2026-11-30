#!/usr/bin/env python3
"""Add central-window GPU/CPU/codec rates to the existing phase-2 metrics."""
import collections,csv,gzip,json,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]);m=json.loads((root/'phase2_metrics.json').read_text())
def rows(name):
    with gzip.open(root/f'{name}.csv.gz','rt') as f:return list(csv.DictReader(f))
ss=rows('sessions');lo=min(int(s['start'])+int(s['phase_offset']) for s in ss)+10_000_000_000;hi=max(int(s['real_end_sched']) for s in ss)
def stat(v):return dict(mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95)),n=len(v)) if v else dict(n=0)
gpu=[]
anchor=json.loads((root/'gpu_anchor.json').read_text())
with (root/'gpu.csv').open() as f:
 for row in csv.DictReader(f):
  row={k.strip():v.strip() for k,v in row.items() if k and v}
  try:
   w=int(datetime.strptime(row['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()*1e9)-int(anchor.get('local_utc_offset_s',0)*1e9)
   t=w-anchor['wall_ns']+anchor['ts']
   if lo<=t<hi:gpu.append(float(row['utilization.gpu [%]'].split()[0]))
  except (KeyError,ValueError):pass
cpus=collections.defaultdict(list)
for line in (root/'threads.jsonl').open():
 try:r=json.loads(line)
 except ValueError:continue
 if not lo<=r.get('ts',0)<hi:continue
 for t in r.get('threads',[]):
  if t['pid']!=t['tid'] or t['cpu_pct'] is None:continue
  for stage in ['0','1','2']:
   if f'stage{stage}_' in t['name']:cpus[stage].append(t['cpu_pct'])
complete=collections.defaultdict(dict)
for path in (root/'trace').glob('*.jsonl'):
 for line in path.open():
  try:r=json.loads(line)
  except ValueError:continue
  if r.get('ev')=='frame_done' and str(r.get('stage'))=='2':complete[str(r['sid'])][r['seq']]=r['ts']
through=[];backlog=[]
for s in ss:
 start=int(s['start'])+int(s['phase_offset']);end=int(s['real_end_sched']);low=start+10_000_000_000
 done=complete[s['sid_server']];seconds=(end-low)/1e9
 count=sum(low<=t<end for t in done.values())
 # Real append k is zero based in the completion-counter trace.
 offered=round((end-start)/80_000_000)
 backlog.append(dict(sid_client=s['sid_client'],frames=max(0,offered-sum(k<offered and t<=end for k,t in done.items()))))
 through.append(dict(sid_client=s['sid_client'],codec_frames_per_s=count/seconds if seconds else None))
m['central_window']=dict(start_ns=lo,end_ns=hi,gpu_util_pct=stat(gpu),stage_main_cpu_pct={k:stat(v) for k,v in cpus.items()},codec_throughput_per_session=through,codec_frames_per_s=stat([v['codec_frames_per_s'] for v in through if v['codec_frames_per_s'] is not None]),backlog_at_real_end=backlog,backlog_at_real_end_total=sum(v['frames'] for v in backlog))
(root/'perf_metrics.json').write_text(json.dumps(m,indent=2)+'\n')
print(json.dumps(dict(pass_calls=m['processing']['strict_pass_calls'],N=m['processing']['N'],slope_max=m['processing']['slope_max'],gpu=m['central_window']['gpu_util_pct']),indent=2))
