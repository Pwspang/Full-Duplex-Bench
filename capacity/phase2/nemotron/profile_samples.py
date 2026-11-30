#!/usr/bin/env python3
"""Reconstruct process-labelled stack snapshots from py-spy Chrome marker bursts.

Closing events may carry the next subprocess PID while Python thread identities
are shared across subprocesses. A target process-marker B event and its following
B frames identify one unambiguous target stack, finished by the first E event.
"""
import json,csv,gzip,collections,hashlib
from pathlib import Path
raw=Path.home()/'fdb/capacity_runs/phase2/nemotron-b4';pool=raw/'servers/profile-child-python';anchor=json.loads((pool/'profile_clock_anchor.json').read_text())['monotonic_ns'];meta=json.loads((raw/'profile-child-python-metadata.json').read_text());pid=None
for file in (pool/'trace').glob('*.jsonl'):
    for line in file.open():
        try:r=json.loads(line)
        except ValueError:continue
        if r.get('ev')=='step' and str(r['stage'])=='0':pid=r['pid'];break
    if pid:break
points=[]
for point in meta['points']:
    d=Path(point['run_dir']);m=json.loads((d/'phase2_metrics.json').read_text())
    with gzip.open(d/'sessions.csv.gz','rt') as f:ss=list(csv.DictReader(f))
    lo=(max(int(s['start'])+int(s['phase_offset']) for s in ss)+12_000_000_000-anchor)/1000;hi=(min(int(s['real_end_sched']) for s in ss)-2_000_000_000-anchor)/1000;points.append(dict(N=point['N'],run_dir=str(d),lo=lo,hi=hi,metrics=m,samples=[]))
print('loading Chrome trace',flush=True);events=json.loads((pool/'child-profile.chrome.json').read_text());active={};prefix='process '+str(pid)+':'
def finish(tid):
    sample=active.pop(tid,None)
    if sample:
        for p in points:
            if p['lo']<=sample['ts']<p['hi']:p['samples'].append(sample)
for ev in events:
    tid=ev.get('tid');ph=ev.get('ph');name=ev.get('name','')
    if ph=='B' and name.startswith(prefix):
        finish(tid);active[tid]=dict(tid=tid,ts=ev['ts'],frames=[])
    elif ph=='B' and tid in active:active[tid]['frames'].append((name,ev.get('args',{}).get('filename',''),ev.get('args',{}).get('line',0)))
    elif ph=='E':finish(tid)
for tid in list(active):finish(tid)
result=dict(profile_mode='49 Hz Python-only nonblocking subprocess sampling',thinker_pid=pid,anchor_monotonic_ns=anchor,method='Process-marker B bursts reconstruct stack snapshots; percentages are sample frequencies, not exclusive CPU/GPU durations; central session ages 12..58 seconds.',measurements=[])
for p in points:
    bytid=collections.Counter(s['tid'] for s in p['samples'] if any('stage_engine_core_proc.py' in f and n.split('.')[-1]=='step' for n,f,l in s['frames']))
    assert bytid, 'No thinker step snapshots reconstructed'
    main_tid=bytid.most_common(1)[0][0];allmain=[s for s in p['samples'] if s['tid']==main_tid];step=[s for s in allmain if any('stage_engine_core_proc.py' in f and n.split('.')[-1]=='step' for n,f,l in s['frames'])];cats=collections.Counter();leaf=collections.Counter();idle=collections.Counter()
    for s in allmain:
        if s['frames']:idle[s['frames'][-1]]+=1
    for s in step:
        names='\n'.join(x[0] for x in s['frames']);files='\n'.join(x[1] for x in s['frames']);leaf[s['frames'][-1]]+=1
        for label,yes in [('run_preprocess','run_preprocess' in names),('perception_stable_frames','_duplex_stable_frames' in names),('perception_encoder','cache_aware_stream_step' in names),('preprocess_duplex','_preprocess_duplex' in names),('sampler','NemotronVoiceChatThinkerForConditionalGeneration.sample' in names),('postprocess','postprocess' in names),('language_model_backbone','nemotron_h.py' in files),('cudagraph_replay','CUDAGraph' in names or 'cudagraph.py' in files or ('replay' in names and 'torch/cuda/graphs.py' in files))]:
            if yes:cats[label]+=1
    m=p['metrics'];result['measurements'].append(dict(N=p['N'],run_dir=p['run_dir'],profiler_window_us=[p['lo'],p['hi']],window_s=(p['hi']-p['lo'])/1e6,main_thread_id=main_tid,main_snapshots=len(allmain),expected_snapshots_at_49hz=(p['hi']-p['lo'])/1e6*49,step_snapshots=len(step),step_sample_percent=100*len(step)/len(allmain),category_step_sample_percent={k:100*v/len(step) for k,v in cats.items()},top_step_leaves=[dict(name=k[0],file=k[1],line=k[2],samples=v,step_sample_percent=100*v/len(step)) for k,v in leaf.most_common(20)],top_all_main_leaves=[dict(name=k[0],file=k[1],line=k[2],samples=v) for k,v in idle.most_common(5)],thinker_steps=m['stages']['0'],thread_cpu=m['thinker_thread_cpu']))
source=Path.home()/'fdb/vllm-omni-cap/vllm_omni';result['source_sha256']={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source/'worker_v2/model_states/omni_model_state.py',source/'worker_v2/omni_model_runner.py',source/'model_executor/models/nemotron_voicechat/nemotron_voicechat_thinker.py']}
(raw/'profile_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
