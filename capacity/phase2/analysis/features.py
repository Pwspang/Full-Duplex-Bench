#!/usr/bin/env python3
"""Stream raw cluster runs into causal 1-second features (NumPy only).

python features.py --root ~/fdb/capacity_runs --out /tmp/phase2-derived
Raw records remain on the cluster. Windows are [second,second+1); step
statistics become available at t1, outcomes at actual completion/arrival time.
"""
import argparse
import base64
import csv
import gzip
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


def read_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else ({} if default is None else default)


def records(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)) as f:
        if '.jsonl' in str(path):
            for line in f:
                if line.strip():
                    try: yield json.loads(line)
                    except json.JSONDecodeError:
                        if not line.endswith('\n'): break
                        raise
        else:
            yield from csv.DictReader(f, skipinitialspace=True)


def write_csv(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (gzip.open(path, 'wt') if str(path).endswith('.gz') else open(path, 'w')) as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def quantile(x, p):
    return float(np.percentile(x, p)) if len(x) else None


def truth(v):
    return str(v).lower() in ('1', 'true', 'yes')


def slope(x, y):
    if len(x) < 3 or np.ptp(x) == 0:
        return None
    x = np.asarray(x, float); y = np.asarray(y, float); x -= x.mean()
    return float(x @ (y-y.mean()) / (x @ x))


def add_forward_labels(windows, horizons=(5, 10, 30)):
    """Strictly future bins; incomplete horizons are unknown, never negatives."""
    for i, row in enumerate(windows):
        for h in horizons:
            future = windows[i+1:i+h+1]
            for event in ('event', 'deadline_event', 'growth_event'):
                row[f'{event}_in_next_{h}'] = (1 if len(future)==h and any(r.get(event)==1 for r in future) else 0
                    if len(future)==h and all(r.get('deadline_outcome_observed',r.get('outcome_observed')) if event=='deadline_event' else r.get('outcome_observed') for r in future) else None)
    return windows


def discover(root):
    """Only authoritative scaling/knob pools; no exploratory/cold runs."""
    found = {}
    p1 = root/'phase1'
    for pattern in ('warm-nemo-final-n*', 'warm-haru-phys-n*', 'knobs-*-n*', 'contender-haru-*-n*'):
        for p in sorted(p1.glob(pattern)):
            if (p/'client/smoke.json').exists():
                found[str(p.resolve())] = (p, {'block':'phase1','phase':'aligned','jitter':'none','start':'simultaneous','audio':'looped_clip'})
    for manifest in sorted((root/'phase2').glob('*/runs.csv')):
        for attempt,r in enumerate(records(manifest)):
            p = Path(r['run_dir']).expanduser()
            if not p.is_absolute():
                p = manifest.parent/p
            key=str(p.resolve())
            if key in found and truth(r.get('valid')):
                # A reused B1 control can also appear in B2; keep its original block.
                continue
            if key in found:key+=f'#{manifest.parent.name}:{attempt}'
            found[key] = (p, dict(r))
    return list(found.values())


def load_client(path):
    smoke = read_json(path/'client/smoke.json')
    if smoke:
        model = smoke['model']; sessions = []; frames = []; audio = []
        for s in smoke['sessions']:
            sid = s.get('sid',''); idx = s['client']; start = int(s.get('t_start',0))
            shard = read_json(path/f'client/smoke-{idx}.json')
            end = int(shard.get('anchor',{}).get('ts', start+int((smoke['seconds']+5)*1e9)))
            sessions.append(dict(sid=sid, start=start, end=end, errors=s.get('errors',[]), client=str(idx)))
            fp = path/f'client/frames-{idx}.jsonl'
            if fp.exists():
                for f in records(fp):
                    frames.append(dict(sid=sid, k=int(f['k']), sched=int(f['t_sched']), sent=int(f['t_sent']), drain=truth(f.get('is_drain',0))))
            ep = path/f'client/events-{idx}.jsonl'
            if ep.exists():
                k = 0
                for e in records(ep):
                    if e.get('type') == 'response.output_audio.delta':
                        audio.append(dict(sid=sid, k=k, ts=int(e['_ts']))); k += 1
        return model, sessions, frames, audio, smoke
    run = read_json(path/'run.json'); sessions=[]; frames=[]; audio=[]
    def table(name):
        for suffix in ('.csv', '.csv.gz'):
            if (path/(name+suffix)).exists():
                return list(records(path/(name+suffix)))
        return []
    for s in table('sessions'):
        sessions.append(dict(sid=s['sid_server'], client=s['sid_client'], start=int(s['start']), end=int(s['end']), errors=json.loads(s.get('errors') or '[]')))
    ids = {s['client']:s['sid'] for s in sessions}
    for f in table('frames'):
        frames.append(dict(sid=f.get('sid_server') or ids[f['sid_client']], k=int(f['k']), sched=int(f['t_sched']), sent=int(f['t_sent']), drain=truth(f.get('is_drain',0))))
    for o in table('outputs'):
        if o.get('matched_k') not in (None,'') and o.get('type') == 'response.output_audio.delta':
            audio.append(dict(sid=ids[o['sid_client']], k=int(o['matched_k']), ts=int(o['t_recv'])))
    return run.get('model',''), sessions, frames, audio, run


def process_run(path, factors):
    meta = read_json(path/'run.json'); model,sessions,allframes,audio,client = load_client(path)
    model = 'haru' if 'haru' in model.lower() else 'nemotron'
    period = 1/7.5 if model == 'haru' else .08
    frames = {(f['sid'],f['k']):f for f in allframes if not f['drain']}
    if not frames:
        raise ValueError('no real input frames')
    starts = {s['sid']:min((f['sched'] for f in frames.values() if f['sid']==s['sid']),default=s['start']) for s in sessions}
    ends = {s['sid']:max((f['sched']+int(period*1e9) for f in frames.values() if f['sid']==s['sid']),default=s['start']) for s in sessions}
    origin = min(f['sched'] for f in frames.values()); finish=max(ends.values()); count=int(math.ceil((finish-origin)/1e9))
    observation_ends={s['sid']:s['end'] for s in sessions}
    obs_end = max(s['end'] for s in sessions)
    legacy_cutoff = model=='nemotron' and factors.get('block')=='phase1' and not any(f['drain'] for f in allframes)
    late=[(f['sent']-f['sched'])/1e6 for f in allframes]
    # Intended jitter is not client lateness: runner manifest validity overrides raw health.
    health=read_json(path/'client_health.json')
    if 'valid' in factors and factors['valid'] != '':
        valid=truth(factors['valid']); reason=factors.get('note','') if not valid else ''
    else:
        valid=bool(quantile(late,99) is not None and quantile(late,99)<=2 and not any(s['errors'] for s in sessions))
        reason='' if valid else 'unhealthy client or session errors'
    cores = factors.get('server_cores') or meta.get('server_cores') or len(meta.get('server_cpus',[])) or None
    duty = factors.get('contender_duty') or meta.get('contender_duty_pct') or 0
    cause = ('both' if float(duty)>0 and cores and int(cores)<=4 else 'GPU-contended' if float(duty)>0 else 'host-starved' if cores and int(cores)<=4 else 'baseline')
    if float(meta.get('mps_pct',100))<100 and cause=='baseline':cause='GPU-SM-capped'
    base=dict(run=path.name,model=model,N=int(factors.get('N') or meta.get('active_sessions') or client.get('n') or client.get('sessions',len(sessions))),
        block=factors.get('block','phase1'),phase=factors.get('phase','aligned'),jitter=factors.get('jitter','none'),
        start=factors.get('start','simultaneous'),audio=factors.get('audio','looped_clip'),seed=factors.get('seed',meta.get('seed','')),
        server_cores=cores,contender_duty=float(duty),mps_pct=meta.get('mps_pct',100),cause=cause,valid=int(valid),
        analysis_included=int(valid and str(factors.get('block','')).lower() not in ('b4','4')))
    windows=[]; buckets=defaultdict(lambda:defaultdict(list))
    def sec(ts): return (int(ts)-origin)//1_000_000_000
    for i in range(count):
        t=origin+i*10**9; active=[s for s in sessions if starts[s['sid']]<t+10**9 and ends[s['sid']]>t and s['sid']]
        ages=[max(0,(t-starts[s['sid']])/1e9) for s in active]
        windows.append(dict(base,second=i,monotonic_ns=t,active_N=len(active),mean_age_s=float(np.mean(ages)) if ages else None,
            max_age_s=max(ages,default=None),full_input_window=int(bool(active) and all(starts[s['sid']]<=t and ends[s['sid']]>=t+10**9 for s in active)),admitted_N=sum(bool(s['sid']) and s['start']<t+10**9 for s in sessions),frame_period_ms=period*1000))
    ingress={}; done={}; steps={}; stages=set(); pids={}
    trace=path/('server_trace' if (path/'server_trace').is_dir() else 'trace')
    pool=Path(meta.get('server_pool',meta.get('pool',str(path)))).expanduser()
    sample_dir=path/'samplers' if (path/'samplers').is_dir() else path
    for fp in sorted(trace.glob('*.jsonl*')):
        for e in records(fp):
            ev=e.get('ev'); t=int(e.get('t1',e.get('ts',0)))
            if t<origin or t>obs_end: continue
            if ev=='ws_recv' and (str(e.get('sid')),e.get('seq')) in frames:
                ingress.setdefault((str(e['sid']),e['seq']),int(e['ts']))
            elif ev=='frame_done' and (str(e.get('sid')),e.get('seq')) in frames:
                if int(e['ts'])>observation_ends.get(str(e['sid']),-1):continue
                key=(str(e['stage']),str(e['sid']),int(e['seq'])); done[key]=min(done.get(key,10**30),int(e['ts']))
            elif ev=='step':
                stage=str(e['stage']); stages.add(stage); pids[e.get('pid')]='engine'
                # Engine completion time is the only time at which step duration is known.
                steps[(stage,int(e['t1']))]=e
                if 0<=sec(t)<count:
                    b=buckets[sec(t)]; dur=(int(e['t1'])-int(e['t0']))/1e6
                    b[f'step_ms_{stage}'].append(dur); b[f'rows_{stage}'].append(float(e['rows']))
                    b[f'full_{stage}'].append(int(e['rows'])==sum(starts[s['sid']]<=t<ends[s['sid']] for s in sessions if s['sid']))
                    if e.get('kv_total_blocks',0)>1:
                        ratio=float(e.get('kv_used_blocks',0))/e['kv_total_blocks']
                        b[f'kv_usage_fraction_{stage}'].append(ratio)
                        if stage=='0':b['kv_usage_fraction'].append(ratio)
            elif ev=='ws_recv': pids[e.get('pid')]='api'
    # Exact completion->step join (same stage/t1); request membership alone is insufficient.
    host_joined=0; session_waits=defaultdict(list)
    for (stage,sid,k),t in done.items():
        if stage!='0': continue
        step=steps.get((stage,t)); recv=ingress.get((sid,k))
        if step and recv is not None and int(step['t0'])>=recv:
            i=sec(t)
            if 0<=i<count:
                buckets[i]['host_wait_ms'].append((int(step['t0'])-recv)/1e6); host_joined+=1
                if starts[sid]+10**10<=t<ends[sid]: session_waits[sid].append((int(step['t0'])-recv)/1e6)
    final_stage='2' if model=='nemotron' else '0'
    # Haru has no frame_done in phase 1. Verified wire ordinal is authoritative there.
    completed={(sid,k):t for (stage,sid,k),t in done.items() if stage==final_stage}
    domain='server_codec' if model=='nemotron' else 'client_audio'
    if model=='haru':
        completed={}
        for e in audio:
            key=(e['sid'],e['k'])
            if key in frames:completed[key]=min(completed.get(key,10**30),e['ts'])
    if model=='haru' and not host_joined:
        # No explicit frame/step association: preserve missing values, never guess FIFO.
        pass
    if legacy_cutoff:
        completed={key:t for key,t in completed.items() if t<ends[key[0]]}
    session_steps=defaultdict(list)
    for (stage,t),e in steps.items():
        members=set(e.get('sids',[]))
        for req in e.get('req_ids',[]):
            match=re.search(r'duplex-s\.([A-Za-z0-9_-]+)\.e\.',str(req))
            if match:
                try: members.add(base64.urlsafe_b64decode(match[1]+'='*(-len(match[1])%4)).decode())
                except (ValueError,UnicodeDecodeError): pass
        for sid in members:
            if sid in starts and starts[sid]+10**10<=t<ends[sid]: session_steps[(sid,stage)].append(e)
    session_rows=[]; lag_series=defaultdict(list)
    for s in sessions:
        sid=s['sid']; observed=sorted([(k,t) for (ss,k),t in completed.items() if ss==sid],key=lambda x:x[0])
        steady=[(k,t) for k,t in observed if frames[(sid,k)]['sched']>=starts[sid]+10**10]
        lags=[(t-frames[(sid,k)]['sched'])/1e6 for k,t in steady]; floor=quantile(lags,5)
        stalls=[]; shift=0
        if observed:
            k0,t0=observed[0]; playout_start=t0+160_000_000-int(k0*period*1e9)
            for k,t in observed:
                due=playout_start+int(k*period*1e9)+shift
                if t>due:
                    shift+=t-due
                    if frames[(sid,k)]['sched']>=starts[sid]+10**10:
                        stalls.append((t,(t-due)/1e6)); i=sec(due)
                        if 0<=i<count:
                            buckets[i]['stalls'].append((t-due)/1e6);buckets[i]['event_times'].append(due);buckets[i]['deadline_times'].append(due)
        if floor is None:
            for i in range(count):
                if origin+(i+1)*10**9>starts[sid]+10**10+160_000_000:buckets[i]['deadline_unknown'].append(sid)
        else:
            for (ss,k),f in frames.items():
                if ss!=sid or f['sched']<starts[sid]+10**10:continue
                due=f['sched']+int(round((floor+160)*1e6));j=sec(due)
                if 0<=j<count:
                    buckets[j]['deadline_expected'].append(1)
                    if (sid,k) in completed:buckets[j]['deadline_observed'].append(1)
        for k,t in steady:
            lag=(t-frames[(sid,k)]['sched'])/1e6; i=sec(t)
            if 0<=i<count:
                b=buckets[i]; b['lag_ms'].append(lag); b['excess_ms'].append(lag-floor);b['observed_sid'].append(sid)
                lag_series[sid].append((i,(frames[(sid,k)]['sched']-origin)/1e9,lag,(t-origin)/1e9))
                if lag-floor>160: b['event_times'].append(t)
            if lag-floor>160:
                due=frames[(sid,k)]['sched']+int(round((floor+160)*1e6));j=sec(due)
                if 0<=j<count:buckets[j]['deadline_times'].append(due);buckets[j]['deadline_misses'].append(1)
        sl=slope([(frames[(sid,k)]['sched']-starts[sid])/1e9 for k,t in steady],lags)
        exposure=max(0,(ends[sid]-starts[sid])/1e9-10)
        missing=sum(ss==sid and f['sched']>=starts[sid]+10**10 and (ss,k) not in completed for (ss,k),f in frames.items())
        miss=float(np.mean(np.asarray(lags)-floor>160)) if lags else None
        passed=(miss<.01 and len(stalls)/exposure*60<1 and sl<1) if miss is not None and exposure and sl is not None else None
        session_stats={}
        for stage in sorted(stages):
            es=session_steps[(sid,stage)]
            durations=[(e['t1']-e['t0'])/1e6 for e in es];batch=[e['rows'] for e in es]
            for p in (50,95,100):session_stats[f'stage{stage}_step_p{p}_ms']=quantile(durations,p)
            session_stats[f'stage{stage}_rows_mean']=float(np.mean(batch)) if batch else None
            session_stats[f'stage{stage}_rows_p50']=quantile(batch,50)
            session_stats[f'stage{stage}_steps_per_period']=len(es)*period/exposure if exposure else None
        session_rows.append(dict(base,**session_stats,sid=sid,outcome_domain=domain,
            session_age_s=float(np.mean([(e['t1']-starts[sid])/1e9 for e in session_steps[(sid,'0')]])) if session_steps[(sid,'0')] else None,
            session_rows_mean=float(np.mean([e['rows'] for e in session_steps[(sid,'0')]])) if session_steps[(sid,'0')] else None,
            session_step_p95_ms=quantile([(e['t1']-e['t0'])/1e6 for e in session_steps[(sid,'0')]],95),
            session_host_wait_p99_ms=quantile(session_waits[sid],99),observed_frames=len(lags),right_censored=missing,lag_floor_ms=floor,
            lag_slope_ms_per_s=sl,miss_rate_160=miss,miss_rate_80=float(np.mean(np.asarray(lags)-floor>80)) if lags else None,stalls_per_minute_160=len(stalls)/exposure*60 if exposure else None,
            observed_pass=int(passed) if passed is not None else None,certifiable=int(passed and missing==0) if passed is not None else 0))
    for sid,series in lag_series.items():
        for i in range(count):
            recent=[v for v in series if i-4<=v[0]<=i]
            sl=slope([v[1] for v in recent],[v[2] for v in recent])
            if sl is not None: buckets[i]['lag_slope'].append(sl)
            completion_slope=slope([v[3] for v in recent],[v[2] for v in recent])
            if completion_slope is not None:buckets[i]['completion_lag_slope'].append(completion_slope)
    # Samplers are often symlinks to whole warm pools: stream and time-filter them.
    host=sample_dir/'host.jsonl'
    if host.exists():
        previous={}
        for e in records(host):
            i=sec(e.get('ts',0))
            if not 0<=i<count: continue
            for idx,p in enumerate(e.get('processes',[])):
                pid=p['pid']; role=p.get('role') or pids.get(pid) or ('api' if idx==0 else 'orchestrator' if 'orchestr' in p.get('name','').lower() else 'engine')
                buckets[i][f'{role}_cpu_pid_{pid}'].append(float(p.get('cpu_pct',p.get('cpu_percent',0))))
                threads=p.get('thread_cpu') or p.get('threads_cpu') or p.get('thread_cpu_times') or []
                if isinstance(threads,list):
                    for th in threads:
                        if isinstance(th,dict) and 'cpu_percent' in th:
                            buckets[i]['thread_cpu_percent'].append(float(th['cpu_percent']))
                # Optional cumulative per-thread times from B3 samplers.
                for th in threads if isinstance(threads,list) else []:
                    if not isinstance(th,dict) or 'user_time' not in th: continue
                    key=(pid,th.get('id',th.get('tid'))); value=float(th['user_time'])+float(th.get('system_time',0)); ts=int(e['ts'])
                    if key in previous and ts>previous[key][0]:
                        buckets[i]['thread_cpu_percent'].append(100*(value-previous[key][1])/((ts-previous[key][0])/1e9))
                    previous[key]=(ts,value)
    thread_path=path/'threads.jsonl' if (path/'threads.jsonl').exists() else pool/'threads.jsonl'
    if thread_path.exists():
        for e in records(thread_path):
            i=sec(e.get('ts',0))
            if not 0<=i<count: continue
            for th in e.get('threads',[]):
                if th.get('cpu_pct') is not None: buckets[i]['thread_cpu_percent'].append(float(th['cpu_pct']))
    anchor=read_json(path/'gpu_anchor.json') or read_json(pool/'gpu_anchor.json')
    gpu=path/'gpu.csv' if (path/'gpu.csv').exists() else pool/'gpu.csv'
    if gpu.exists() and anchor:
        for e in records(gpu):
            e={k.strip():v.strip() for k,v in e.items() if k is not None}
            try:
                wall=int(datetime.strptime(e['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()*1e9)-int(anchor.get('local_utc_offset_s',0))*10**9
                i=sec(wall-int(anchor['wall_ns'])+int(anchor['ts']))
            except (ValueError,KeyError): continue
            if not 0<=i<count: continue
            for key,col in [('gpu_util','utilization.gpu [%]'),('gpu_power_w','power.draw [W]'),('sm_clock_mhz','clocks.current.sm [MHz]')]:
                try: buckets[i][key].append(float(e[col].split()[0]))
                except (KeyError,ValueError): pass
    if not gpu.exists() and (sample_dir/'gpu.jsonl').exists():
        for e in records(sample_dir/'gpu.jsonl'):
            i=sec(e.get('ts',0))
            if 0<=i<count and e.get('gpu_utilization') is not None: buckets[i]['gpu_util'].append(float(e['gpu_utilization']))
    # Backlog is actual API receives minus real-input completions, not offered schedule.
    recv_times=sorted(ingress.values()); comp_times=sorted(completed.values())
    received_by_sid=defaultdict(list);completed_by_sid=defaultdict(list);completion_bins=defaultdict(Counter)
    for (sid,k),t in ingress.items():received_by_sid[sid].append(t)
    for (sid,k),t in completed.items():completed_by_sid[sid].append(t);completion_bins[sec(t)][sid]+=1
    for values in received_by_sid.values():values.sort()
    for values in completed_by_sid.values():values.sort()
    stage_times=defaultdict(list);stage_sid_times=defaultdict(list);stage_bins=defaultdict(Counter)
    for (stage,sid,k),t in done.items():
        if legacy_cutoff and t>=ends[sid]:continue
        stage_times[stage].append(t);stage_sid_times[(stage,sid)].append(t);stage_bins[(stage,sec(t))][sid]+=1
    for values in stage_times.values():values.sort()
    for values in stage_sid_times.values():values.sort()
    for f in frames.values():
        i=sec(f['sent'])
        if 0<=i<count: buckets[i]['offered'].append(1)
    for t in comp_times:
        i=sec(t)
        if 0<=i<count: buckets[i]['processed'].append(1)
    for i,row in enumerate(windows):
        b=buckets[i]; end=origin+(i+1)*10**9
        active_sids={s['sid'] for s in sessions if starts[s['sid']]<end and ends[s['sid']]>end-10**9 and s['sid']}
        session_backlogs=[int(np.searchsorted(received_by_sid[sid],end)-np.searchsorted(completed_by_sid[sid],end)) for sid in active_sids] if ingress else []
        session_rates=[completion_bins[i][sid] for sid in active_sids]
        row['session_backlog_range']=max(session_backlogs)-min(session_backlogs) if session_backlogs else None
        row['session_backlog_max']=max(session_backlogs,default=None)
        row['session_backlog_cv']=float(np.std(session_backlogs)/np.mean(session_backlogs)) if session_backlogs and np.mean(session_backlogs)>0 else 0. if session_backlogs else None
        row['min_session_processed_fps']=min(session_rates,default=None)
        row['session_processed_fps_cv']=float(np.std(session_rates)/np.mean(session_rates)) if session_rates and np.mean(session_rates)>0 else 0. if session_rates else None
        row.update(outcome_domain=domain,outcome_observed=int(bool(active_sids) and active_sids.issubset(set(b['observed_sid']))),
            lag_p50_ms=quantile(b['lag_ms'],50),lag_excess_p50_ms=quantile(b['excess_ms'],50),lag_excess_p99_ms=quantile(b['excess_ms'],99),
            lag_excess_max_ms=max(b['excess_ms'],default=None),observed_frames=len(b['excess_ms']),observed_sessions=len(set(b['observed_sid'])),
            miss_rate_80=float(np.mean(np.asarray(b['excess_ms'])>80)) if b['excess_ms'] else None,
            miss_rate_160=float(np.mean(np.asarray(b['excess_ms'])>160)) if b['excess_ms'] else None,
            miss80_count=sum(x>80 for x in b['excess_ms']),miss160_count=sum(x>160 for x in b['excess_ms']),
            stalls160=len(b['stalls']),stall_ms160=sum(b['stalls']),
            event=int(any(x>160 for x in b['excess_ms']) or bool(b['stalls'])),
            event_first_time_s=(min(b['event_times'])-origin)/1e9 if b['event_times'] else None,
            deadline_event=int(bool(b['deadline_times'])),deadline_first_time_s=(min(b['deadline_times'])-origin)/1e9 if b['deadline_times'] else None,
            deadline_outcome_observed=int(not b['deadline_unknown'] and len(b['deadline_expected'])==len(b['deadline_observed'])),
            deadline_miss160_count=len(b['deadline_misses']),deadline_observed_frames=len(b['deadline_observed']),deadline_expected_frames=len(b['deadline_expected']),
            rolling_lag_slope_ms_s=max(b['lag_slope'],default=None),completion_clock_rolling_lag_slope_ms_s=max(b['completion_lag_slope'],default=None),growth_event=int(any(x>1 for x in b['lag_slope'])),
            offered_fps=len(b['offered']),processed_fps=len(b['processed']),
            backlog=int(np.searchsorted(recv_times,end)-np.searchsorted(comp_times,end)) if recv_times else None,
            host_wait_p50_ms=quantile(b['host_wait_ms'],50),host_wait_p99_ms=quantile(b['host_wait_ms'],99))
        for stage in sorted(stages):
            row[f'stage{stage}_completed_fps']=sum(stage_bins[(stage,i)].values()) if stage in stage_times else None
            row[f'stage{stage}_backlog']=int(np.searchsorted(recv_times,end)-np.searchsorted(stage_times[stage],end)) if recv_times and stage in stage_times else None
            imbalance=[int(np.searchsorted(received_by_sid[sid],end)-np.searchsorted(stage_sid_times[(stage,sid)],end)) for sid in active_sids] if ingress and stage in stage_times else []
            row[f'stage{stage}_session_backlog_range']=max(imbalance)-min(imbalance) if imbalance else None
            for p in (50,95,100): row[f'stage{stage}_step_p{p}_ms']=quantile(b[f'step_ms_{stage}'],p)
            row[f'stage{stage}_kv_usage_fraction']=float(np.mean(b[f'kv_usage_fraction_{stage}'])) if b[f'kv_usage_fraction_{stage}'] else None
            row[f'stage{stage}_trailing5_step_p95_ms']=quantile([v for j in range(max(0,i-4),i+1) for v in buckets[j][f'step_ms_{stage}']],95)
            row[f'stage{stage}_rows_mean']=float(np.mean(b[f'rows_{stage}'])) if b[f'rows_{stage}'] else None
            row[f'stage{stage}_rows_p50']=quantile(b[f'rows_{stage}'],50)
            row[f'stage{stage}_row_histogram']=json.dumps({str(int(v)):int(b[f'rows_{stage}'].count(v)) for v in set(b[f'rows_{stage}'])},sort_keys=True)
            row[f'stage{stage}_full_batch_fraction']=float(np.mean(b[f'full_{stage}'])) if b[f'full_{stage}'] else None
            row[f'stage{stage}_steps_per_period']=len(b[f'rows_{stage}'])*period
        for key in ('gpu_util','gpu_power_w','sm_clock_mhz','kv_usage_fraction'):
            row[key]=float(np.mean(b[key])) if b[key] else None
        for role in ('api','engine','orchestrator'):
            vals=[float(np.mean(v)) for k,v in b.items() if k.startswith(role+'_cpu_pid_') and v]
            row[role+'_cpu_percent']=sum(vals) if vals else None
        row['thread_cpu_p95_percent']=quantile(b['thread_cpu_percent'],95)
        row['thread_cpu_max_percent']=max(b['thread_cpu_percent'],default=None)
        row['thread_busy_fraction']=float(np.mean(np.asarray(b['thread_cpu_percent'])>=80)) if b['thread_cpu_percent'] else None
    for row in session_rows:
        sid=row['sid'];ww=[w for w in windows if starts[sid]+10**10<=w['monotonic_ns']<ends[sid]]
        for key in ('gpu_util','gpu_power_w','sm_clock_mhz','api_cpu_percent','engine_cpu_percent','orchestrator_cpu_percent','thread_cpu_p95_percent','thread_cpu_max_percent','thread_busy_fraction'):
            values=[w[key] for w in ww if w.get(key) is not None]
            row['shared_'+key+'_mean']=float(np.mean(values)) if values else None
    add_forward_labels(windows)
    if valid and not base['analysis_included']:reason='B4 profiler instrumentation; descriptive evidence only, excluded from forecasting/capacity fits'
    inventory=dict(base,path=str(path),included=base['analysis_included'],exclusion_reason=reason,seconds=count,sessions=len(sessions),
        host_wait_exact_frames=host_joined,outcome_domain=domain,raw_send_lateness_p99_ms=quantile(late,99),
        observed_pass_sessions=sum(s['observed_pass']==1 for s in session_rows),observed_fail_sessions=sum(s['observed_pass']==0 for s in session_rows),
        right_censored=sum(s['right_censored'] for s in session_rows),legacy_output_cutoff_s=60 if legacy_cutoff else None,trace_stages=','.join(sorted(stages)))
    return windows,session_rows,inventory


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--reuse',action='store_true',help='Reuse immutable completed-run derived caches on the cluster');ap.add_argument('--run',type=Path); args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    windows=[];sessions=[];inventory=[]
    cache=args.out/'.run_cache';version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.reuse:cache.mkdir(exist_ok=True)
    for p,f in ([(args.run,{'block':'manual'})] if args.run else discover(args.root)):
        print(p.name,flush=True)
        try:
            key=hashlib.sha256(json.dumps([str(p.resolve()),f,version],sort_keys=True).encode()).hexdigest()
            cached=cache/(key+'.json.gz')
            if args.reuse and cached.exists():
                with gzip.open(cached,'rt') as handle:w,s,r=json.load(handle)
            else:
                w,s,r=process_run(p,f)
                if args.reuse:
                    with gzip.open(cached,'wt') as handle:json.dump([w,s,r],handle)
            windows.extend(w);sessions.extend(s);inventory.append(r)
        except Exception as e:
            inventory.append(dict(f,run=p.name,path=str(p),included=0,exclusion_reason=f'{type(e).__name__}: {e}'))
            print('EXCLUDED',p,e,flush=True)
    write_csv(args.out/'features.csv.gz',windows); write_csv(args.out/'sessions.csv.gz',sessions);write_csv(args.out/'inventory.csv',inventory)
    print(f'{len(inventory)} runs, {len(windows)} windows, {len(sessions)} sessions',flush=True)

if __name__=='__main__': main()
