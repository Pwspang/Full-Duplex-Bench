"""Reduce all-stage Kineto traces on their absolute epoch clock; no GPU needed."""
import bisect,collections,csv,gc,json,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
R=Path(sys.argv[1])
def stat(v):
 return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(max(v))) if v else dict(n=0)
def union(intervals):
 out=[]
 for a,b in sorted((a,b) for a,b in intervals if b>a):
  if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(out[-1][1],b))
  else:out.append((a,b))
 return out
def length(x):return sum(b-a for a,b in union(x))
def clip(x,lo,hi):return [(max(a,lo),min(b,hi)) for a,b in x if a<hi and b>lo]
def gaps(xs,lo,hi):
 out=[];p=lo
 for a,b in union(clip(xs,lo,hi)):
  if a>p:out.append((p,a))
  p=b
 if hi>p:out.append((p,hi))
 return out

def reduce_process(path,tag):
 raw=json.loads(path.read_text());base=raw.get('baseTimeNanoseconds',0)/1000
 ev=[e for e in raw['traceEvents'] if e.get('ph')=='X' and 'dur' in e]
 for e in ev:e['ts']+=base
 ks=[e for e in ev if e.get('cat')=='kernel'];cpus=[e for e in ev if e.get('cat') in ['cpu_op','cuda_runtime','cuda_driver','user_annotation']]
 steps=sorted((e for e in ev if e.get('cat')=='user_annotation' and e.get('name','').startswith('CAP/step/')),key=lambda e:e['ts'])
 timers=[]
 for p in path.parent.glob('steps-*.jsonl'):
  for line in p.open():
   s=json.loads(line)
   if s['tag']==tag and s['pid']==int(path.name.rsplit('-',1)[-1].split('.')[0]) and s.get('rows'):timers.append(s)
 timer_map={s['wall0_ns']:s for s in timers}
 productive=[s for s in steps if int(s['name'].split('/')[-1]) in timer_map]
 runtime=[e for e in ev if e.get('cat') in ['cuda_runtime','cuda_driver']]
 dtoh_corr={e.get('args',{}).get('correlation') for e in ev if e.get('cat')=='gpu_memcpy' and 'DtoH' in e.get('name','')}
 corr={e.get('args',{}).get('correlation'):e for e in runtime if e.get('args',{}).get('correlation') is not None}
 starts=[s['ts'] for s in productive];assigned=collections.defaultdict(list);launches=collections.defaultdict(list)
 def owner(e):
  i=bisect.bisect_right(starts,e['ts'])-1
  if i>=0:
   s=productive[i]
   if e['ts']<s['ts']+s['dur'] and e.get('pid')==s.get('pid') and e.get('tid')==s.get('tid'):return i
 cpu_ops_by_step=collections.defaultdict(list)
 for e in cpus:
  if e.get('cat')=='cpu_op':
   i=owner(e)
   if i is not None:cpu_ops_by_step[i].append(e)
 for e in runtime:
  i=owner(e)
  if i is not None:launches[i].append(e)
 unmapped=0
 for k in ks:
  rt=corr.get(k.get('args',{}).get('correlation'))
  if rt is None:unmapped+=1;continue
  i=owner(rt)
  if i is not None:assigned[i].append((k,rt))
 phases=[e for e in ev if e.get('cat')=='user_annotation' and e.get('name','').startswith('CAP/') and not e['name'].startswith('CAP/step/')]
 byphase=collections.defaultdict(list)
 for e in phases:
  i=owner(e)
  if i is not None:byphase[i].append(e)
 def phase(rt,i):
  contained=[p for p in byphase[i] if p['ts']<=rt['ts']<=p['ts']+p['dur']]
  return min(contained,key=lambda p:p['dur'])['name'].split('/')[1] if contained else 'other'
 perstep=[];validation=[];top=collections.defaultdict(lambda:[0,0]);rttop=collections.defaultdict(lambda:[0,0])
 for k in ks:top[k['name']][0]+=k['dur']/1000;top[k['name']][1]+=1
 for e in runtime:rttop[e['name']][0]+=e['dur']/1000;rttop[e['name']][1]+=1
 for i,s in enumerate(productive):
  t=timer_map[int(s['name'].split('/')[-1])];validation.append((s['ts']*1000-t['epoch0_ns'])/1000)
  own=assigned[i];ints=[(k['ts'],k['ts']+k['dur']) for k,rt in own];sy=[(e['ts'],e['ts']+e['dur']) for e in launches[i] if 'Synchronize' in e['name'] or e['name'] in ['cudaMemcpy','cuMemcpyDtoH','cuMemcpyDtoH_v2'] or e.get('args',{}).get('correlation') in dtoh_corr]
  graph=[(k['ts'],k['ts']+k['dur']) for k,rt in own if 'GraphLaunch' in rt['name']]
  row=dict(gpu_first_epoch_us=min((a for a,b in ints),default=None),gpu_last_epoch_us=max((b for a,b in ints),default=None),rows=t['rows'],start_epoch_us=s['ts'],end_epoch_us=s['ts']+s['dur'],mono0_ns=t['wall0_ns'],mono1_ns=t['wall1_ns'],request_ids=t.get('request_ids',[]),wall_ms=t['wall_ms'],cpu_ms=t['cpu_ms'],kernel_busy_ms=length(clip(ints,s['ts'],s['ts']+s['dur']))/1000,kernels=len(own),graph_kernels=sum('GraphLaunch' in rt['name'] for k,rt in own),graph_busy_ms=length(graph)/1000,graph_launches=sum('GraphLaunch' in e['name'] for e in launches[i]),cpu_op_union_ms=length([(e['ts'],e['ts']+e['dur']) for e in cpu_ops_by_step[i]])/1000,runtime_total_ms=length([(e['ts'],e['ts']+e['dur']) for e in launches[i]])/1000,graph_launch_host_ms=length([(e['ts'],e['ts']+e['dur']) for e in launches[i] if 'GraphLaunch' in e['name']])/1000,runtime_sync_ms=length(sy)/1000,phases={})
  for name in set([p['name'] for p in t['phases']]+['other']):
   phaseks=[k for k,rt in own if phase(rt,i)==name];tp=[p for p in t['phases'] if p['name']==name]
   def exclusive(p):
    children=[q for q in t['phases'] if q is not p and p['wall0_ns']<=q['wall0_ns'] and q['wall1_ns']<=p['wall1_ns']]
    direct=[q for q in children if not any(z is not q and z['wall0_ns']<=q['wall0_ns'] and q['wall1_ns']<=z['wall1_ns'] for z in children)]
    return p['wall_ms']-sum(q['wall_ms'] for q in direct),p['cpu_ms']-sum(q['cpu_ms'] for q in direct)
   wall=sum(exclusive(p)[0] for p in tp);cpu=sum(exclusive(p)[1] for p in tp)
   if name=='other':wall=t['wall_ms']-length([(p['wall0_ns'],p['wall1_ns']) for p in t['phases']])/1e6;cpu=t['cpu_ms']-sum(exclusive(p)[1] for p in t['phases'])
   row['phases'][name]=dict(wall_ms=wall,cpu_ms=cpu,kernels=len(phaseks),kernel_busy_ms=length([(k['ts'],k['ts']+k['dur']) for k in phaseks])/1000)
  perstep.append(row)
 stage=str(timers[0]['stage']) if timers else path.name.split('-stage')[1][0]
 summary=dict(stage=stage,pid=int(path.name.rsplit('-',1)[-1].split('.')[0]),trace=str(path),base_time_ns=raw.get('baseTimeNanoseconds'),kernel_count=len(ks),unmapped_kernels=unmapped,clock_error_us=stat(validation),productive_steps=len(productive),timer_steps=len(timers),top15=[dict(name=k,total_ms=v[0],count=v[1]) for k,v in sorted(top.items(),key=lambda kv:-kv[1][0])[:15]],runtime_top15=[dict(name=k,total_ms=v[0],count=v[1]) for k,v in sorted(rttop.items(),key=lambda kv:-kv[1][0])[:15]])
 (R/(tag+'-stage'+stage+'-steps.json')).write_text(json.dumps(perstep))
 result=dict(summary=summary,steps=perstep,kernels=ks,cpu=cpus,start=min(s['ts'] for s in steps),end=max(s['ts']+s['dur'] for s in steps))
 del raw,ev;gc.collect();return result

def summarize_steps(steps):
 out={}
 for n in sorted(set(s['rows'] for s in steps)):
  group=[s for s in steps if s['rows']==n];fields=['wall_ms','cpu_ms','kernel_busy_ms','kernels','graph_kernels','graph_busy_ms','runtime_sync_ms','runtime_total_ms','graph_launch_host_ms','graph_launches','cpu_op_union_ms'];d={k:stat([s[k] for s in group]) for k in fields};d['phases']={}
  for phase in set(p for s in group for p in s['phases']):d['phases'][phase]={k:stat([s['phases'].get(phase,{}).get(k,0) for s in group]) for k in ['wall_ms','cpu_ms','kernel_busy_ms','kernels']}
  out[str(n)]=d
 return out

result=json.loads((R/'occupancy_summary.json').read_text()) if (R/'occupancy_summary.json').exists() else {}
for capture in json.loads((R/'captures.json').read_text()):
 tag=capture['tag']
 if tag in result and '--force' not in sys.argv:continue
 pool=Path(capture['pool']);procs={}
 for p in sorted((pool/'prof').glob('*-profile-stage*.chrome.json')):
  print('REDUCE',p,flush=True);proc=reduce_process(p,tag+'-profile');procs[proc['summary']['stage']]=proc
 if len(procs)!=3:raise RuntimeError(('need all three stages',tag,list(procs)))
 lo=max(p['start'] for p in procs.values())+250000;hi=min(p['end'] for p in procs.values())-250000;assert hi-lo>8e6,(lo,hi)
 clocks_ok=all(p['summary']['clock_error_us'].get('n',0)>0 and abs(p['summary']['clock_error_us']['p50'])<1000 and abs(p['summary']['clock_error_us']['max'])<5000 for p in procs.values())
 stageints={st:union(clip([(k['ts'],k['ts']+k['dur']) for k in p['kernels']],lo,hi)) for st,p in procs.items()};device=union([i for ints in stageints.values() for i in ints]);idle=gaps(device,lo,hi)
 sweep=[]
 for st,ints in stageints.items():
  for a,b in ints:sweep.extend([(a,1),(b,-1)])
 at=lo;active=0;occupancy=collections.defaultdict(float)
 for ts,delta in sorted(sweep):occupancy[active]+=ts-at;at=ts;active+=delta
 occupancy[active]+=hi-at
 largest=[]
 for a,b in sorted(idle,key=lambda x:x[1]-x[0],reverse=True)[:10]:
  info={}
  for st,p in procs.items():
   overlapping=[e for e in p['cpu'] if e['ts']<b and e['ts']+e['dur']>a]
   totals=collections.defaultdict(float)
   for e in overlapping:totals[e['name']]+=max(0,min(b,e['ts']+e['dur'])-max(a,e['ts']))/1000
   info[st]=[dict(name=k,overlap_ms=v) for k,v in sorted(totals.items(),key=lambda kv:-kv[1])[:10]]
  largest.append(dict(start_epoch_us=a,duration_ms=(b-a)/1000,cpu=info))
 gpu=[];native_gpu=[];anchor=json.loads((pool/'gpu_anchor.json').read_text())
 with (pool/'gpu.csv').open() as f:
  for raw in csv.DictReader(f):
   row={k.strip():v.strip() for k,v in raw.items() if k and v}
   try:ts=datetime.strptime(row['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()*1e6-anchor.get('local_utc_offset_s',0)*1e6
   except (KeyError,ValueError):continue
   value=float(row['utilization.gpu [%]'].split()[0])
   if lo<=ts<hi:gpu.append(value)
   nw=capture['windows']['native'];nlo=nw['start_wall_ns']/1000;nhi=nlo+(nw['end_mono_ns']-nw['start_mono_ns'])/1000
   if nlo<=ts<nhi:native_gpu.append(value)
 native=collections.defaultdict(list)
 for p in (pool/'prof').glob('steps-*.jsonl'):
  for line in p.open():
   s=json.loads(line)
   if s['tag']==tag+'-native' and s.get('rows'):native[str(s['stage'])].append(s)
 stages={}
 for st,p in procs.items():
  selected=[s for s in p['steps'] if s['start_epoch_us']>=lo and s['end_epoch_us']<=hi]
  summary=p['summary'];summary.update(busy_pct=length(stageints[st])/(hi-lo)*100,by_rows=summarize_steps(selected),native_by_rows={str(n):dict(wall_ms=stat([s['wall_ms'] for s in native[st] if s['rows']==n]),cpu_ms=stat([s['cpu_ms'] for s in native[st] if s['rows']==n])) for n in sorted(set(s['rows'] for s in native[st]))},profile_wall_ms=stat([s['wall_ms'] for s in selected]),native_wall_ms=stat([s['wall_ms'] for s in native[st]]));stages[st]=summary
 # Match native frame counters to the instrumented engine steps and test
 # the producer GPU completion -> consumer GPU start edge on Kineto clocks.
 frames={st:{} for st in ['0','1','2']};profiles={}
 for st,p in procs.items():
  ordered=sorted(p['steps'],key=lambda s:s['mono0_ns']);profiles[st]=(ordered,[s['mono0_ns'] for s in ordered])
 for fp in (R/tag/'trace').glob('*.jsonl'):
  for line in fp.open():
   try:f=json.loads(line)
   except ValueError:continue
   st=str(f.get('stage'))
   if f.get('ev')!='frame_done' or st not in profiles:continue
   ordered,starts=profiles[st];i=bisect.bisect_right(starts,f['ts'])-1
   if i>=0 and ordered[i]['mono0_ns']<=f['ts']<=ordered[i]['mono1_ns']:frames[st][(f['sid'],f['seq'])]=ordered[i]
 causal={}
 for producer,consumer in [('0','1'),('1','2')]:
  delays=[]
  for key,a in frames[producer].items():
   b=frames[consumer].get(key)
   if b and a['gpu_last_epoch_us'] is not None and b['gpu_first_epoch_us'] is not None:delays.append((b['gpu_first_epoch_us']-a['gpu_last_epoch_us'])/1000)
  causal[producer+'->'+consumer]=dict(matched_frames=len(delays),violations_over_0_1ms=sum(v<-.1 for v in delays),gpu_edge_delay_ms=stat(delays))
 d=dict(causal_clock_validation=causal,clock_alignment_validated_by_host_markers=clocks_ok,window_epoch_us=[lo,hi],window_s=(hi-lo)/1e6,device_busy_pct=length(device)/(hi-lo)*100 if clocks_ok else None,device_idle_pct=length(idle)/(hi-lo)*100 if clocks_ok else None,overlap_multiplicity_pct={str(k):v/(hi-lo)*100 for k,v in occupancy.items()},idle=dict(total_ms=length(idle)/1000,gaps_ms=stat([(b-a)/1000 for a,b in idle]),over_1ms=dict(count=sum(b-a>1000 for a,b in idle),total_ms=sum(b-a for a,b in idle if b-a>1000)/1000),over_5ms=dict(count=sum(b-a>5000 for a,b in idle),total_ms=sum(b-a for a,b in idle if b-a>5000)/1000),largest=largest),nvidia_smi_util_pct=stat(gpu),native_nvidia_smi_util_pct=stat(native_gpu),stages=stages,validity=capture['validity'])
 result[tag]=d;(R/'occupancy_summary.json').write_text(json.dumps(result,indent=2));print(tag,d['device_busy_pct'],d['nvidia_smi_util_pct'],flush=True)
 del procs;gc.collect()
