"""Add small native/control metadata without rereading multi-GB traces."""
import collections,csv,json,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
R=Path(sys.argv[1]);D=json.loads((R/'occupancy_summary.json').read_text());captures=json.loads((R/'captures.json').read_text())
def stat(v):return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95))) if v else dict(n=0)
for cap in captures:
 if cap['tag'] not in D:continue
 d=D[cap['tag']];pool=Path(cap['pool']);anchor=json.loads((pool/'gpu_anchor.json').read_text());nw=cap['windows']['native'];lo=nw['start_wall_ns']/1000;hi=lo+(nw['end_mono_ns']-nw['start_mono_ns'])/1000;values=[]
 with (pool/'gpu.csv').open() as f:
  for raw in csv.DictReader(f):
   row={k.strip():v.strip() for k,v in raw.items() if k and v}
   try:ts=datetime.strptime(row['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()*1e6-anchor.get('local_utc_offset_s',0)*1e6
   except (KeyError,ValueError):continue
   if lo<=ts<hi:values.append(float(row['utilization.gpu [%]'].split()[0]))
 d['native_nvidia_smi_util_pct']=stat(values);d['min_session_age_s_at_common_window']=(d['window_epoch_us'][0]*1000-anchor['wall_ns']+anchor['ts']-max(cap['validity']['session_starts']))/1e9
 # Actual phase-timer-off service-time control, before timer-only sampling
 # and before CUPTI has ever run in this fresh server.
 control_steps=collections.defaultdict(list);clo=max(cap['validity']['session_starts'])+15_000_000_000;chi=cap['windows']['native']['start_mono_ns']-500_000_000
 for fp in (R/cap['tag']/'trace').glob('*.jsonl'):
  for line in fp.open():
   try:x=json.loads(line)
   except ValueError:continue
   if x.get('ev')=='step' and x.get('rows',0)>0 and clo<=x['t0'] and x['t1']<=chi:control_steps[str(x['stage'])].append(x)
 d['timer_off_native_window_mono_ns']=[clo,chi]
 for st,s in d['stages'].items():
  ss=control_steps[st];s['native_uninstrumented_wall_ms']=stat([(x['t1']-x['t0'])/1e6 for x in ss]);s['native_uninstrumented_by_rows']={str(n):stat([(x['t1']-x['t0'])/1e6 for x in ss if x['rows']==n]) for n in sorted(set(x['rows'] for x in ss))}

  pp=pool/'prof';s['context_flags']=[json.loads(x) for x in (pp/f'metadata-{s["pid"]}.jsonl').read_text().splitlines()];steps=[json.loads(x) for x in (pp/f'steps-{s["pid"]}.jsonl').read_text().splitlines()];steps=[x for x in steps if x['tag']==cap['tag']+'-native'];s['native_cpu_ms']=stat([x['cpu_ms'] for x in steps]);s['native_rows']=stat([x['rows'] for x in steps]);s['profile_rows']=stat([int(row) for row,b in s['by_rows'].items() for _ in range(b['wall_ms']['n'])]);s['native_phases']={}
  for phase in set(p['name'] for x in steps for p in x['phases']):
   wall=[];cpu=[]
   for x in steps:
    wall.append(sum(p['wall_ms'] for p in x['phases'] if p['name']==phase));cpu.append(sum(p['cpu_ms'] for p in x['phases'] if p['name']==phase))
   s['native_phases'][phase]=dict(wall_ms=stat(wall),cpu_ms=stat(cpu))
  data=json.loads((R/(cap['tag']+'-profile-stage'+st+'-steps.json')).read_text());s['attributed_kernels']=sum(x['kernels'] for x in data)
(R/'occupancy_summary.json').write_text(json.dumps(D,indent=2));print('ENRICHED',list(D))
