"""Normalize Task A's immutable feasibility-probe artifacts for the summarizer."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import wave
import numpy as np
from capacity.loadgen.common import json_write, write_csv


def normalize_serving_run(root):
    root=Path(root); client=root/'client'
    smoke=json.loads((client/'smoke.json').read_text())
    model=smoke['model']; rate=16000 if model=='nemotron' else 24000
    width=1280 if model=='nemotron' else 3200
    dest=root/'analysis_loadgen';dest.mkdir(exist_ok=True)
    sessions=[];frames=[];outputs=[];late=[];anchors=[]
    for session in smoke['sessions']:
        i=session['client'];sid=f's{i:05d}';server_sid=session.get('sid','');real_count=0
        start=int(session.get('t_start',0));end=start+int(smoke['seconds']*1e9)
        if len(smoke['sessions'])==1:
            end=max(end,int(smoke.get('anchor',{}).get('ts',end)))
        anchor_path=client/f'anchor-{i}.json'
        if anchor_path.exists():anchors.append(json.loads(anchor_path.read_text()))
        shard=client/f'smoke-{i}.json'
        if shard.exists():end=int(json.loads(shard.read_text()).get('anchor',{}).get('ts',end))
        frame_path=client/f'frames-{i}.jsonl'
        if frame_path.exists():
            for line in frame_path.open():
                f=json.loads(line);lateness=int(f['t_sent'])-int(f['t_sched']);late.append(lateness/1e6)
                drain=str(f.get('is_drain','0')).lower() in ('1','true')
                if not drain:real_count=max(real_count,int(f['k'])+1)
                frames.append({'sid_client':sid,'sid_server':server_sid,'k':f['k'],'t_sched':f['t_sched'],
                               't_sent':f['t_sent'],'send_lateness_ns':lateness,'t_send_done':'','is_drain':int(drain)})
        ordinal=0;closed=False
        wav_path=client/f'reply-{i}.wav'
        audio=wave.open(str(wav_path)) if wav_path.exists() else None
        try:
            event_path=client/f'events-{i}.jsonl'
            if event_path.exists():
                for line in event_path.open():
                    event=json.loads(line)
                    if event.get('type')=='session.closed':closed=True
                    if event.get('type')!='response.output_audio.delta':continue
                    size=int(event.get('delta_bytes',0))
                    data=audio.readframes(size//2) if audio else b''
                    pcm=np.frombuffer(data,dtype='<i2').astype(np.float32)
                    speaking=int(bool(pcm.size and np.mean(pcm**2)>(32768*.01)**2))
                    outputs.append({'sid_client':sid,'k_out':ordinal,'t_recv':event['_ts'],'type':event['type'],
                                    'bytes':size,'matched_k':ordinal if model=='haru' else '',
                                    'matching':'verified_model_ordinal' if model=='haru' else 'unmatched',
                                    'speaking':speaking,'duration_ms':size/2/(24000 if model=='haru' else 22050)*1000,
                                    'response_id':event.get('response_id',''),'server_event_seq':event.get('server_event_seq','')})
                    ordinal+=1
        finally:
            if audio:audio.close()
        sessions.append({'sid_client':sid,'sid_server':server_sid,'start':start,'end':end,'phase_offset':0,
                         'audio_source':str(root.parent/'input.wav'),'audio_offset_frames':0,
                         'close_code':'', 'errors':json.dumps(session.get('errors',[])),
                         'planned_start':start,'admitted':int(bool(server_sid)),'close_acknowledged':int(closed),
                         'real_end_sched':start+real_count*width*1000000000//rate if start else 0})
    anchor=anchors[0] if anchors else {'ts':min((f['t_sched'] for f in frames),default=0),'wall_ns':0}
    run={'model':model,'sessions':smoke['n'],'duration':smoke['seconds'],'processes':smoke.get('processes',1),
         'input_rate':rate,'frame_samples':width,'period_num_ns':width*1000000000,'period_den':rate,
         'frame_ns':width/rate*1e9,'monotonic_ns':anchor['ts'],'wall_ns':anchor['wall_ns'],
         'source_run':str(root),'source_format':'capacity/serving/smoke.py',
         'source_smoke_sha256':hashlib.sha256((client/'smoke.json').read_bytes()).hexdigest(),
         'normalizer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'limitations':['Original probe CPU seconds and runtime code hashes were not recorded; preserve original artifacts.']}
    q=np.percentile(late,[50,99,100]).tolist() if late else [None]*3
    health={'send_lateness_ms':dict(zip(['p50','p99','max'],q)),'processes':run['processes'],'cpu_seconds':None,
            'valid_client':bool(q[1] is not None and q[1]<=2), 'source_format':run['source_format']}
    write_csv(dest/'frames.csv.gz',frames,['sid_client','sid_server','k','t_sched','t_sent','send_lateness_ns','t_send_done','is_drain'])
    write_csv(dest/'outputs.csv.gz',outputs,['sid_client','k_out','t_recv','type','bytes','matched_k','matching','speaking','duration_ms','response_id','server_event_seq'])
    write_csv(dest/'sessions.csv.gz',sessions)
    json_write(dest/'run.json',run);json_write(dest/'client_health.json',health)
    return dest
