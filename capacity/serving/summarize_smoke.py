#!/usr/bin/env python3
"""Summarize measured smoke windows; this does not certify DESIGN capacity."""
import argparse,json,collections,datetime
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('root'); p.add_argument('--prefix', action='append', default=[]); a=p.parse_args()
def pct(x,ps=(50,95,99)):
    return dict(zip([f'p{p}' for p in ps],map(float,np.percentile(x,ps)))) if x else {}
results=[]
for run in sorted(Path(a.root).iterdir()):
    if a.prefix and not any(run.name.startswith(prefix) for prefix in a.prefix):continue
    summary=run/'client/smoke.json'
    if not summary.exists():continue
    sm=json.loads(summary.read_text()); wanted={s.get('sid') for s in sm['sessions']}; starts=[s.get('t_start',0) for s in sm['sessions'] if s.get('t_start')]; low=min(starts)+10_000_000_000 if starts else 0; high=min(starts)+60_000_000_000 if starts else 0
    stages=collections.defaultdict(list);batch=collections.defaultdict(list); receives=collections.defaultdict(list); steps=collections.defaultdict(list); kv=collections.defaultdict(list); completion=[];step_starts={}
    for file in (run/'trace').glob('*.jsonl'):
        for line in file.open():
            try:r=json.loads(line)
            except ValueError:continue
            if r.get('ev')=='step': step_starts[(r['pid'],r['t1'])]=r['t0']
            if r.get('ev')=='frame_done' and str(r.get('stage'))=='0':completion.append(r)
            if r.get('ev')=='ws_recv' and r.get('sid') in wanted: receives[r.get('sid')].append((r['seq'],r['ts']))
            if r.get('ev')=='step' and low<=r['t0']<=high:
                if 'kv_used_blocks' in r:kv[str(r['stage'])].append(r['kv_used_blocks'])
                stages[str(r['stage'])].append((r['t1']-r['t0'])/1e6);batch[str(r['stage'])].append(r['rows'])
    if not stages:
        for file in (run/'bench').glob('*.json'):
            for t0,t1,rows in json.loads(file.read_text()):
                if low<=t0<=high:
                    key=file.name.split('-')[0];stages[key].append((t1-t0)/1e6);batch[key].append(rows)
    bysession=[]
    for file in sorted((run/'client').glob('events-*.jsonl')):
        last=None;gaps=[];types=collections.Counter();texts=[];packets=0;arrivals=[]
        for line in file.open():
            e=json.loads(line);typ=e.get('type');types[typ]+=1
            if typ=='response.output_audio_transcript.delta' and e.get('delta'):texts.append(e['delta'])
            if typ=='response.output_audio.delta': arrivals.append(e['_ts'])
            if typ=='response.output_audio.delta' and low<=e['_ts']<=high:
                packets+=1
                if last is not None:gaps.append((e['_ts']-last)/1e6)
                last=e['_ts']
        capacity = {}
        if sm['model'] in {'haru','nemotron'}:
            period_ns=round(3200/24000*1e9) if sm['model']=='haru' else 80_000_000
            frames_file=file.with_name(file.name.replace('events-','frames-'))
            fs=[json.loads(line) for line in frames_file.open()]
            legacy_tail=sm['model']=='nemotron' and sm.get('protocol',{}).get('tail_mode')!='paced_zero_appends'
            pairs=list(zip(fs,arrivals));all_pairs=pairs
            if legacy_tail:pairs=[(fr,ts) for fr,ts in pairs if ts<=high]
            real_fs=[fr for fr in fs if not fr.get('is_drain',False)]
            real_pairs=[(fr,ts) for fr,ts in pairs if not fr.get('is_drain',False)]
            steady=[(fr,ts) for fr,ts in real_pairs if low<=fr['t_sched']<high]
            if steady:
                ages=np.array([(fr['t_sched']-(low-10_000_000_000))/1e9 for fr,ts in steady]);lags=np.array([(ts-fr['t_sched'])/1e6 for fr,ts in steady]);floor=float(np.percentile(lags,5));slope=float(np.polyfit(ages,lags,1)[0]) if len(ages)>1 else None
                due=arrivals[0]+160_000_000;stalls=[];stall_events=[]
                for fr,ts in pairs:
                    delta=max(0,ts-due)
                    if delta and not fr.get('is_drain',False) and low<=fr['t_sched']<high:
                        stalls.append(delta/1e6)
                        stall_events.append(dict(k=fr['k'],ts=ts,input_age_s=(fr['t_sched']-(low-10_000_000_000))/1e9,output_age_s=(ts-(low-10_000_000_000))/1e9,stall_ms=delta/1e6))
                    due+=delta+period_ns
                excluded=[]
                if legacy_tail:
                    full_due=arrivals[0]+160_000_000
                    for fr,ts in all_pairs:
                        delay=max(0,ts-full_due)
                        if delay and ts>high and low<=fr['t_sched']<high:
                            excluded.append(dict(k=fr['k'],ts=ts,input_age_s=(fr['t_sched']-(low-10_000_000_000))/1e9,output_age_s=(ts-(low-10_000_000_000))/1e9,stall_ms=delay/1e6))
                        full_due+=delay+period_ns
                capacity=dict(excluded_legacy_after60_stalls_B160=excluded,matched_frames=len(real_pairs),sent_frames=len(real_fs),right_censored_frames=max(0,len(real_fs)-len(real_pairs)),total_wire_appends=len(fs),drain_appends=len(fs)-len(real_fs),legacy_output_censor_age_s=60 if legacy_tail else None,lag_ms=pct(list(lags)),lag_floor_ms=floor,lag_slope_ms_per_s=slope,miss_D160=float(np.mean(lags-floor>160)),stalls_B160_per_min=len(stalls)*60/50,stall_ms_B160_per_min=sum(stalls)*60/50,stall_events_B160=stall_events)
        bysession.append(dict(capacity=capacity,file=file.name,gap_ms=pct(gaps),packets=packets,types=dict(types),text=''.join(texts)[:1000]))
    gpu=[];gpu_window=[];gpu_before=[];gpu_active=[];gpu_metrics=collections.defaultdict(list)
    gpu_anchor=json.loads((run/"gpu_anchor.json").read_text())
    file=run/'gpu.csv'
    if file.exists():
        for line in file.read_text().splitlines()[1:]:
            try:
                fields=line.split(',');mem=float(fields[3].strip().split()[0]);gpu.append(mem)
                stamp=datetime.datetime.strptime(fields[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone(datetime.timedelta(seconds=gpu_anchor.get('local_utc_offset_s',28800))))
                mono=round(stamp.timestamp()*1e9)-gpu_anchor['wall_ns']+gpu_anchor['ts']
                if low<=mono<=high:
                    gpu_window.append(mem)
                    for name,index in [('gpu_util_pct',1),('memory_util_pct',2),('power_w',4),('sm_clock_mhz',5)]:
                        try:gpu_metrics[name].append(float(fields[index].strip().split()[0]))
                        except (ValueError,IndexError):pass
                if low-15_000_000_000<=mono<low-10_000_000_000:gpu_before.append(mem)
                if low+40_000_000_000<=mono<=high:gpu_active.append(mem)
            except (ValueError,IndexError):pass
    queues=[]
    receive_map={sid:dict(items) for sid,items in receives.items()}
    for r in completion:
        if r['sid'] not in wanted:continue
        tick=step_starts.get((r['pid'],r['ts']))
        receive=receive_map.get(r['sid'],{}).get(r['seq'])
        if tick is not None and receive is not None and low<=tick<=high:queues.append((tick-receive)/1e6)
    api=[];tree=[];rootpid=int((run/'server.pid').read_text())
    for line in (run/'host.jsonl').open():
        h=json.loads(line)
        if low<=h['ts']<=high and 'processes' in h:
            tree.append(sum(pr['cpu_pct'] for pr in h['processes']))
            api.extend(pr['cpu_pct'] for pr in h['processes'] if pr['pid']==rootpid)
    memory=dict(idle_mib=float(np.median(gpu_before)) if gpu_before else None,active_mib=float(np.median(gpu_active)) if gpu_active else None)
    if gpu_before and gpu_active: memory['incremental_mib_per_session']=float((np.median(gpu_active)-np.median(gpu_before))/sm['n'])
    metadata_path=run/'run.json'
    metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    gpu_path=run/'gpu_capacity.json'
    gpu_capacity=json.loads(gpu_path.read_text()) if gpu_path.exists() else {}
    rate_path=run/'frame_rates.json'
    frame_rates=json.loads(rate_path.read_text()) if rate_path.exists() else {}
    contender_path=run/'contender.ready'
    contender_calibration=json.loads(contender_path.read_text()) if contender_path.exists() else {}
    contender_spans=[];late_slots=0
    contender_log=run/'contender.jsonl'
    if contender_log.exists():
        for line in contender_log.open():
            sample=json.loads(line)
            if sample.get('ev')=='duty' and low<=sample['ts']<=high:
                contender_spans.append(sample['event_span_pct']);late_slots+=sample['late_slots']
    row=dict(contender_calibration=contender_calibration,contender_event_span_pct=pct(contender_spans),contender_late_slots=late_slots,gpu_metrics={key:pct(values,(50,95)) for key,values in gpu_metrics.items()},protocol=sm.get('protocol'),frame_rates=frame_rates,metadata=metadata,gpu_capacity=gpu_capacity,memory=memory,queue_ms=pct(queues),api_cpu_pct=pct(api),tree_cpu_pct=pct(tree),kv_used_blocks={k:pct(v,(50,95)) for k,v in kv.items()},step_count={k:len(v) for k,v in stages.items()},run=run.name,model=sm['model'],n=sm['n'],step_ms={s:pct(v,(50,95)) for s,v in stages.items()},rows={s:pct(v,(50,95)) for s,v in batch.items()},sessions=sm['sessions'],outputs=bysession,gpu_peak_mib=max(gpu_window) if gpu_window else None,gpu_pool_peak_mib=max(gpu) if gpu else None)
    results.append(row)
print(json.dumps(results,indent=2))
