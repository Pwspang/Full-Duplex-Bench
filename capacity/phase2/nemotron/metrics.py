#!/usr/bin/env python3
"""Compact per-run report metrics, computed only from explicit frame/step joins."""
import sys,json,csv,gzip,collections
from pathlib import Path
import numpy as np
BASE=Path.home()/'fdb';sys.path.insert(0,str(BASE/'capacity/loadgen'))
from common import rows
root=Path(sys.argv[1]);summary=json.loads((root/'summary.json').read_text());run=json.loads((root/'run.json').read_text());valid=json.loads((root/'validity.json').read_text());sessions=rows(root,'sessions');frames=rows(root,'frames');by_sid={s['sid_server']:s for s in sessions}
def pct(x,q):return float(np.percentile(x,q)) if x else None
def window(t,s):return int(s['start'])+int(s['phase_offset'])+10_000_000_000<=t<int(s['real_end_sched'])
trace=[]
for path in (root/'trace').glob('*.jsonl'):
    with path.open() as f:
        for line in f:
            try:trace.append(json.loads(line))
            except ValueError:pass
steps=[r for r in trace if r.get('ev')=='step'];start=min([int(s['start']) for s in sessions if int(s['start'])] or [0]);end=max([int(s['real_end_sched']) for s in sessions] or [0]);stepindex={(r['pid'],r['t1']):r for r in steps}
metrics=dict(admission=summary.get('admission'),validity=valid,stages={},raw_data=str(root),host_wait_basis='exact frame_done(stage0, sid,seq) → its engine step via equal pid/t1; minus exact ws_recv(sid,seq), includes queueing before the completing thinker step')
for stage in ['0','1','2']:
    group=[r for r in steps if str(r['stage'])==stage and start+10_000_000_000<=r['t0']<end];times=[(r['t1']-r['t0'])/1e6 for r in group];counts=[r['rows'] for r in group]
    metrics['stages'][stage]=dict(step_p50_ms=pct(times,50),step_p95_ms=pct(times,95),rows_p50=pct(counts,50),rows_p95=pct(counts,95),steps=len(group))
    metrics['stages'][stage]['by_rows']={str(n):dict(steps=sum(r['rows']==n for r in group),step_p50_ms=pct([(r['t1']-r['t0'])/1e6 for r in group if r['rows']==n],50),step_p95_ms=pct([(r['t1']-r['t0'])/1e6 for r in group if r['rows']==n],95)) for n in sorted(set(counts))}
    metrics['stages'][stage]['longest_steps']=[dict(age_s=(r['t0']-start)/1e9,duration_ms=(r['t1']-r['t0'])/1e6,rows=r['rows']) for r in sorted(group,key=lambda r:r['t1']-r['t0'],reverse=True)[:5]]
ingress={(str(r['sid']),r['seq']):r['ts'] for r in trace if r.get('ev')=='ws_recv'};wait=[];negative=0
for r in trace:
    if r.get('ev')!='frame_done' or str(r.get('stage'))!='0':continue
    sid=str(r['sid']);s=by_sid.get(sid);step=stepindex.get((r['pid'],r['ts']));recv=ingress.get((sid,r['seq']))
    if not s or not step or recv is None:continue
    sched=int(s['start'])+int(s['phase_offset'])+r['seq']*80_000_000
    if window(sched,s):
        v=(step['t0']-recv)/1e6
        if v>=0:wait.append(v)
        else:negative+=1
metrics['host_wait']=dict(p50_ms=pct(wait,50),p99_ms=pct(wait,99),matched=len(wait),negative=negative)
pooled=summary.get('processing',{}).get('stages',{}).get('2',{}).get('pooled',{});per=summary.get('processing',{}).get('stages',{}).get('2',{}).get('per_session',[])
stalls=rows(root,'stalls');cnt=collections.Counter(r['sid_client'] for r in stalls if r['source']=='server_completion' and r['stage']=='2' and r['buffer_ms']=='160')
passes=[];observedpasses=[]
for p in per:
    rate=cnt[p['sid_client']]*60/p['steady_seconds'] if p['steady_seconds'] else None
    obs=bool(p['matched']>1 and p['miss_rate_160']<.01 and rate<1 and p['lag_slope_ms_per_s'] is not None and p['lag_slope_ms_per_s']<1)
    observedpasses.append(obs);passes.append(bool(obs and p['right_censored']==0 and valid['valid']))
    p['virtual_stalls_160_per_minute']=rate;p['observed_thresholds_pass']=obs;p['strict_processing_pass']=passes[-1]
slopes=[p['lag_slope_ms_per_s'] for p in per if p['lag_slope_ms_per_s'] is not None]
metrics['processing']=dict(strict_pass_calls=sum(passes),observed_threshold_pass_calls=sum(observedpasses),N=run['sessions'],D160_miss_percent=pooled.get('miss_rate_160',0)*100 if pooled.get('miss_rate_160') is not None else None,B160_virtual_stalls_per_minute=pooled.get('virtual_completion_stalls_per_minute_160'),slope_min=min(slopes) if slopes else None,slope_max=max(slopes) if slopes else None,backlog_at_end=pooled.get('backlog_frames'),right_censored=pooled.get('right_censored'),per_session=per)
api=[];engine=[];samples=[];gpu_extra=collections.defaultdict(list)
for line in (root/'host.jsonl').read_text().splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if not start+10_000_000_000<=r.get('ts',0)<end:continue
    procs=r.get('processes',[])
    if not procs:continue
    rootpid=int(run.get('api_pid') or (Path(run['server_pool'])/'server.pid').read_text());api.append(sum(p['cpu_pct'] for p in procs if p['pid']==rootpid));engine.append(sum(p['cpu_pct'] for p in procs if 'StageEngineCore' in p['name']))
with (root/'gpu.csv').open() as f:
    for r in csv.DictReader(f):
        clean={k.strip():v.strip() for k,v in r.items() if k and v}
        for key in ['power.draw [W]','clocks.current.sm [MHz]','memory.used [MiB]']:
            try:gpu_extra[key].append(float(clean[key].split()[0]))
            except (KeyError,ValueError):pass
        try:samples.append(float(clean['utilization.gpu [%]'].replace('%','')))
        except (KeyError,ValueError):pass
metrics['samplers']=dict(api_cpu_p95=pct(api,95),engine_cpu_p95=pct(engine,95),gpu_util_p50=pct(samples,50))
metrics['samplers']['gpu_power_p50_w']=pct(gpu_extra['power.draw [W]'],50);metrics['samplers']['gpu_sm_clock_p50_mhz']=pct(gpu_extra['clocks.current.sm [MHz]'],50);metrics['samplers']['gpu_memory_p50_mib']=pct(gpu_extra['memory.used [MiB]'],50)
# Thread CPU: keep compact summaries while raw 200 ms records stay on cluster.
tv=collections.defaultdict(list);thread_names={};main_stage0=[];total_stage0=[]
if (root/'threads.jsonl').exists():
    with (root/'threads.jsonl').open() as f:
        for line in f:
            try:r=json.loads(line)
            except ValueError:continue
            if not start+10_000_000_000<=r.get('ts',0)<end:continue
            total=0.;main=None
            for t in r.get('threads',[]):
                if 'stage0_' not in t['name'] or t['cpu_pct'] is None:continue
                key=(t['pid'],t['tid']);tv[key].append(t['cpu_pct']);thread_names[key]=t['name'];total+=t['cpu_pct']
                if t['pid']==t['tid']:main=t['cpu_pct']
            total_stage0.append(total)
            if main is not None:main_stage0.append(main)
metrics['thinker_thread_cpu']=dict(main_p50=pct(main_stage0,50),main_p95=pct(main_stage0,95),total_p50=pct(total_stage0,50),total_p95=pct(total_stage0,95),top_threads=sorted([dict(pid=k[0],tid=k[1],mean_cpu_pct=float(np.mean(v)),p95_cpu_pct=pct(v,95)) for k,v in tv.items()],key=lambda r:r['mean_cpu_pct'],reverse=True)[:10])
# Session-age bins preserve call mix for B2 and support later predictive analysis.
ages=collections.defaultdict(lambda:dict(lags=[],durations=[],rows=[],stage1_durations=[],stage1_rows=[],stage2_durations=[],stage2_rows=[]))
for r in trace:
    if r.get('ev')=='frame_done' and str(r.get('stage'))=='2' and str(r['sid']) in by_sid:
        s=by_sid[str(r['sid'])];sched=int(s['start'])+int(s['phase_offset'])+r['seq']*80_000_000
        if window(sched,s):ages[(s['sid_client'],int(r['seq']*.08)//30*30)]['lags'].append((r['ts']-sched)/1e6)
    if r.get('ev')=='frame_done' and str(r.get('stage'))=='0':
        s=by_sid.get(str(r['sid']));step=stepindex.get((r['pid'],r['ts']))
        if s and step:
            sched=int(s['start'])+int(s['phase_offset'])+r['seq']*80_000_000
            if window(sched,s):
                age=int(r['seq']*.08)//30*30;ages[(s['sid_client'],age)]['durations'].append((step['t1']-step['t0'])/1e6);ages[(s['sid_client'],age)]['rows'].append(step['rows'])
    if r.get('ev')=='frame_done' and str(r.get('stage')) in ['1','2']:
        s=by_sid.get(str(r['sid']));step=stepindex.get((r['pid'],r['ts']))
        if s and step:
            sched=int(s['start'])+int(s['phase_offset'])+r['seq']*80_000_000
            if window(sched,s):
                age=int(r['seq']*.08)//30*30;ages[(s['sid_client'],age)]['stage'+str(r['stage'])+'_durations'].append((step['t1']-step['t0'])/1e6);ages[(s['sid_client'],age)]['stage'+str(r['stage'])+'_rows'].append(step['rows'])
records=[]
for (sid,age),values in sorted(ages.items()):
    item=dict(sid=sid,age_bin_s=age,lag_p50_ms=pct(values['lags'],50),lag_p95_ms=pct(values['lags'],95),thinker_step_p50_ms=pct(values['durations'],50),thinker_step_p95_ms=pct(values['durations'],95),rows_p50=pct(values['rows'],50))
    for stage in ['1','2']:
        item['stage'+stage+'_step_p50_ms']=pct(values['stage'+stage+'_durations'],50);item['stage'+stage+'_step_p95_ms']=pct(values['stage'+stage+'_durations'],95);item['stage'+stage+'_rows_p50']=pct(values['stage'+stage+'_rows'],50)
    records.append(item)
metrics['age_bins']=records
cache=BASE/'capacity/cache';cachemeta=json.loads((cache/'manifest.json').read_text());source_by_path={x['path']:x for x in cachemeta['files']};exposure=[]
for s in sessions:
    real_count=sum(f['sid_client']==s['sid_client'] and f['is_drain']!='1' for f in frames)
    source=s['audio_source'];remaining=max(0,len(np.load(cache/source,mmap_mode='r'))-int(s['audio_offset_frames'])) if source in source_by_path else 0
    exposure.append(dict(sid=s['sid_client'],source=source,offset_frames=int(s['audio_offset_frames']),real_frames=real_count,source_frames_remaining=remaining,padding_fraction=max(0,1-min(remaining,real_count)/real_count) if real_count else None))
metrics['input_source_exposure']=exposure
(root/'phase2_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
