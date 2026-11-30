import importlib.util
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from capacity.loadgen.common import FRAME_NS, scheduled, jitter_target, match_frame, write_csv, json_write
from capacity.analysis.summarize_run import playout, lag_slope, decompose, summarize


def test_absolute_schedule_does_not_accumulate_send_time():
    assert [scheduled(100,7,k) for k in range(3)] == [107,80000107,160000107]
    # A late previous send does not change the next schedule.
    assert scheduled(100,7,2) == 160000107


def test_jitter_burst_holds_and_flushes_without_reordering():
    rng=random.Random(1)
    targets=[jitter_target(k*FRAME_NS,0,'burst:10:200',rng) for k in range(6)]
    assert targets[:3] == [200000000]*3
    assert targets == sorted(targets)
    assert jitter_target(10,0,'gauss:0',rng)==10


def test_matching_does_not_confuse_event_sequence_with_input_frame():
    assert match_frame({'server_event_seq':19},3) == (None,'unmatched')
    assert match_frame({'metadata':{'input_frame_index':4}},3) == (4,'explicit')
    assert match_frame({'input_seq':0},3,'ordinal') == (0,'explicit')
    assert match_frame({},3,'ordinal') == (3,'ordinal_proxy')


def test_playout_shifts_after_stall_and_buffer_covers_burst():
    arrivals=[(0,0),(1,100000000),(2,300000000),(3,310000000),(4,600000000)]
    assert playout(arrivals,80) == [(2,60000000),(4,140000000)]
    assert playout(arrivals,320) == []
    assert playout([],80) == []


def test_slope():
    assert abs(lag_slope([0,1000000000,2000000000],[80,82,84])-2)<1e-9
    assert lag_slope([0],[80]) is None


def test_lag_decomposition_closes_clock_budget():
    frame={'k':0,'t_sent':1000000}
    output={'type':'response.output_audio.delta','t_recv':10000000}
    trace=[{'ev':'ws_recv','sid':'a','seq':0,'ts':2000000},
           {'ev':'step','stage':'thinker','t0':3000000,'t1':6000000,'sids':['a'],'seqs':[0]},
           {'ev':'ws_send','sid':'a','seq':0,'ts':8000000,'type':output['type']}]
    d=decompose(frame,output,'a',trace)
    assert d['ingress_ms']==1 and d['host_wait_ms']==1 and d['gpu_ms_by_stage']=={'thinker':3}
    assert d['egress_ms']==2 and d['interstage_and_post_ms']==2
    trace[1].pop('seqs')
    assert decompose(frame,output,'a',trace)['attribution']=='endpoint_only'


def fixture_run(tmp_path,missing=False,proxy=False):
    json_write(tmp_path/'run.json',{'sessions':1,'duration':12,'wall_ns':0,'monotonic_ns':0})
    json_write(tmp_path/'client_health.json',{'valid_client':True})
    write_csv(tmp_path/'sessions.csv',[{'sid_client':'s','sid_server':'a','start':1000000000,
              'end':14000000000,'phase_offset':0,'errors':'[]','close_code':1000}])
    fs=[]; os=[]
    for k in range(150):
        t=1000000000+k*FRAME_NS
        fs.append({'sid_client':'s','sid_server':'a','k':k,'t_sched':t,'t_sent':t,'send_lateness_ns':0})
        if missing and k==149: continue
        os.append({'sid_client':'s','k_out':k,'matched_k':k,'t_recv':t+40000000,
                   'type':'response.output_audio.delta','matching':'ordinal_proxy' if proxy else 'explicit','speaking':0})
    write_csv(tmp_path/'frames.csv',fs); write_csv(tmp_path/'outputs.csv',os)


def test_summary_and_missing_outputs(tmp_path):
    fixture_run(tmp_path)
    result=summarize(tmp_path)
    assert result['passes_capacity']
    assert result['pooled']['frames']==25
    assert result['pooled']['lag_p99_ms']==40
    fixture_run(tmp_path,missing=True)
    result=summarize(tmp_path)
    assert result['pooled']['missing']==1
    assert result['pooled']['miss_rate_160']==0
    assert result['pooled']['right_censored']==1
    assert result['pooled']['deadline_denominator']==24
    assert not result['passes_capacity']


def test_proxy_cannot_certify_capacity(tmp_path):
    fixture_run(tmp_path,proxy=True)
    result=summarize(tmp_path)
    assert not result['valid_for_capacity']


def test_sampler_nested_host_and_prometheus_join(tmp_path):
    fixture_run(tmp_path)
    samplers=tmp_path/'samplers';samplers.mkdir()
    (samplers/'host.jsonl').write_text('{"ts":11000000000,"processes":[{"pid":1,"cpu_pct":40},{"pid":2,"cpu_pct":90}]}\n')
    (samplers/'metrics.jsonl').write_text('{"ts":11000000000,"metrics":"vllm:kv_cache_usage_perc{model=\\"test\\"} 0.5"}\n')
    summarize(tmp_path,samplers=samplers)
    from capacity.loadgen.common import rows
    row=next(r for r in rows(tmp_path,'timeline') if r['second']=='10')
    assert float(row['api_cpu_percent'])==40
    assert float(row['engine_cpu_percent'])==90
    assert float(row['kv_usage_fraction'])==.5


def test_partial_endpoint_decomposition_with_event_sequence():
    f={'k':2,'t_sent':1000000}
    o={'type':'response.output_audio.delta','t_recv':9000000,'server_event_seq':'40'}
    trace=[{'ev':'ws_recv','sid':'a','seq':2,'ts':2000000},
           {'ev':'ws_send','sid':'a','type':o['type'],'server_event_seq':40,'ts':8000000}]
    d=decompose(f,o,'a',trace)
    assert d=={'attribution':'endpoint_only','ingress_ms':1,'egress_ms':1}
    assert decompose(f,o,'a',trace[:1])=={'attribution':'endpoint_only','ingress_ms':1}


def test_fractional_sample_clock_has_no_accumulated_drift():
    from capacity.loadgen.common import frame_offset_ns, frame_count
    num,den=3200*1000000000,24000
    assert frame_count(60000000000,num,den)==450
    assert frame_offset_ns(450,num,den)==60000000000
    assert scheduled(10,3,3,num,den)==400000013
    assert playout([(0,0),(1,133333333),(2,266666666)],80,num,den)==[]


def test_processing_trace_matches_input_without_matching_wire_audio(tmp_path):
    fixture_run(tmp_path)
    # Nemotron's audio packets retain no input attribution.
    from capacity.loadgen.common import rows
    outputs=rows(tmp_path,'outputs')
    for output in outputs:
        output['matched_k']='';output['matching']='unmatched'
    write_csv(tmp_path/'outputs.csv',outputs)
    trace=tmp_path/'trace';trace.mkdir()
    events=[]
    for frame in rows(tmp_path,'frames'):
        events.append({'ev':'frame_done','sid':'a','seq':int(frame['k']),'stage':0,'ts':int(frame['t_sched'])+30000000})
    import json
    # Drain ticks have no real append k and must not enter rates or lag statistics.
    events.extend([{'ev':'frame_done','sid':'a','seq':150,'stage':0,'ts':13000000000},
                   {'ev':'frame_done','sid':'a','seq':151,'stage':0,'ts':13100000000},
                   {'ev':'frame_done','sid':'another-session','seq':0,'stage':0,'ts':13200000000}])
    (trace/'frames.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    summary=summarize(tmp_path,server_trace=trace)
    assert summary['pooled']['lag_p99_ms'] is None
    assert summary['pooled']['miss_rate_160'] is None
    stage=summary['processing']['stages']['0']['pooled']
    assert stage['lag_p99_ms']==30 and stage['matched']==25
    assert stage['completed_total']==150 and stage['backlog_frames']==0
    assert len(rows(tmp_path,'frame_done_lags'))==150
    assert stage['passes_processing_criterion']
    assert not summary['passes_capacity']
    assert not summary['processing']['certifies_audio_playout_capacity']


def test_idle_gauges_ignore_lifetime_counters():
    from capacity.loadgen.run_load import idle_values
    text='''# TYPE duplex_sessions_active gauge
    duplex_sessions_active 0
    capacity_duplex_leased_sessions{replica="a"} 2
    duplex_active_sessions_total 999
    '''
    values=idle_values(text.strip().replace('    ',''))
    assert sum(values.values())==2 and len(values)==2
    assert idle_values('{"healthy":true}')=={}
    assert idle_values('{"active_sessions":0,"leased_sessions":1}')=={'active_sessions':0,'leased_sessions':1}


def test_haru_silence_initialization_preserves_first_recorded_frame():
    from capacity.loadgen.run_load import audio_message
    assert audio_message(['a','b','c'],'silence',1,0,'haru')=='silence'
    assert audio_message(['a','b','c'],'silence',1,1,'haru')=='b'
    assert audio_message(['a','b','c'],'silence',1,0,'nemotron')=='b'
    assert audio_message(['a','b','c'],'silence',1,3,'haru')=='silence'


def test_real_client_continues_admitted_calls_and_explicitly_closes(tmp_path):
    import csv,gzip,json,signal,socket,subprocess
    from capacity.loadgen.common import rows
    repo=Path(__file__).resolve().parents[2]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    trace=tmp_path/'trace'
    server=subprocess.Popen([sys.executable,str(repo/'capacity/loadgen/mock_server.py'),
                             '--port',str(port),'--max-sessions','2','--a-ms','0','--b-ms','0',
                             '--trace',str(trace)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        assert json.loads(server.stdout.readline())['ready']
        out=tmp_path/'run'
        config=tmp_path/'session.json'
        config.write_text(json.dumps({'extra_body':{'auto_response':False,'silence_continuation':True}}))
        subprocess.run([sys.executable,str(repo/'capacity/loadgen/run_load.py'),'--url',f'ws://127.0.0.1:{port}/v1/realtime',
                        '--sessions','4','-P','2','--duration','.4','--audio','synthetic','--phase','aligned',
                        '--open-timeout','.5','--idle-check','required','--session-config',str(config),'--output',str(out)],
                       check=True,capture_output=True,text=True,timeout=15)
        sessions=rows(out,'sessions')
        assert sum(s['admitted']=='1' for s in sessions)==2
        assert sum(s['admission_error_code']=='resource_exhausted' for s in sessions)==2
        rejected=[s for s in sessions if s['admitted']=='0']
        assert all(s['admission_limit']=='2' and int(s['admission_error_time_ns'])>0 for s in rejected)
        frames=rows(out,'frames')
        assert sum(f['is_drain']=='0' for f in frames)==10
        assert sum(f['is_drain']=='1' for f in frames)==100
        meta=json.loads((out/'run.json').read_text())
        assert meta['drain_s']==4 and meta['drain_frames']==50
        for server_sid in {f['sid_server'] for f in frames}:
            stream=sorted((f for f in frames if f['sid_server']==server_sid),key=lambda f:int(f['k']))
            assert [int(f['t_sched'])-int(stream[0]['t_sched']) for f in stream]==[k*80000000 for k in range(55)]
        assert all(s['errors']=='[]' and s['close_acknowledged']=='1' for s in sessions if s['admitted']=='1')
        result=summarize(out,warmup=0)
        assert result['admission']=={'requested':4,'admitted':2,'started':2,'rejected':2}
        assert result['pooled']['frames']==10
        # Reuse the same server immediately: explicit close must release both slots.
        haru=tmp_path/'haru'
        subprocess.run([sys.executable,str(repo/'capacity/loadgen/run_load.py'),'--url',f'ws://127.0.0.1:{port}/v1/realtime',
                        '--sessions','2','-P','2','--duration','.4','--audio','synthetic','--phase','aligned','--model','haru',
                        '--open-timeout','.5','--drain','.05','--idle-check','required','--output',str(haru)],
                       check=True,capture_output=True,text=True,timeout=15)
        assert all(s['errors']=='[]' for s in rows(haru,'sessions'))
        assert len(rows(haru,'frames'))==6
        assert all(o['matching']=='explicit' for o in rows(haru,'outputs'))  # Mock has stronger explicit indices.
    finally:
        server.send_signal(signal.SIGINT)
        try:server.communicate(timeout=5)
        except subprocess.TimeoutExpired:server.terminate();server.communicate(timeout=5)
    records=[json.loads(line) for path in trace.glob('*.jsonl') for line in path.read_text().splitlines()]
    assert sum(r['ev']=='session_close' for r in records)==4
    updates={}
    for r in records:
        if r['ev']=='session_update':updates.setdefault(r['sid'],[]).append(r)
    closed_ids={r['sid'] for r in records if r['ev']=='session_close'}
    successful=[u for sid,u in updates.items() if sid in closed_ids]
    assert len(successful)==4 and all(len(u)==1 for u in successful)
    assert sum(u[0]['extra_body']=={'auto_response':True,'silence_continuation':False} for u in successful)==2
    assert sum('silence_continuation' not in u[0]['extra_body'] for u in successful)==2


def test_idle_check_waits_for_leased_sessions_to_clear():
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    import threading
    from capacity.loadgen.run_load import wait_for_idle
    class Handler(BaseHTTPRequestHandler):
        requests=0
        def do_GET(self):
            Handler.requests+=1
            body=f'capacity_duplex_active_sessions 0\ncapacity_duplex_leased_sessions {1 if Handler.requests==1 else 0}\n'.encode()
            self.send_response(200);self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        result=wait_for_idle([f'http://127.0.0.1:{server.server_port}/metrics'],timeout=2,mode='required')
        assert result['status']=='reported_zero' and Handler.requests>=2
        assert result['endpoints'][0]['wait_ms']>=400
    finally:
        server.shutdown();server.server_close();thread.join()


def test_collapse_visible_when_no_steady_input_frame_completes(tmp_path):
    fixture_run(tmp_path)
    from capacity.loadgen.common import rows
    outputs=rows(tmp_path,'outputs')
    for o in outputs:o.update(matched_k='',matching='unmatched')
    write_csv(tmp_path/'outputs.csv',outputs)
    trace=tmp_path/'trace';trace.mkdir()
    import json
    events=[{'ev':'frame_done','sid':'a','seq':k,'stage':'2','ts':11200000000+k*1000000000} for k in range(2)]
    (trace/'frames.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    result=summarize(tmp_path,server_trace=trace)
    pooled=result['processing']['stages']['2']['pooled']
    assert pooled['matched']==0 and pooled['completed_total']==2
    assert pooled['backlog_frames']==148 and pooled['offered_frames_per_s']==12.5
    assert pooled['completion_window_max_session_lag_slope_ms_per_s'] is None
    assert pooled['right_censored']==25 and pooled['miss_rate_160'] is None
    assert not pooled['passes_processing_criterion']
    assert max(int(r['backlog']) for r in rows(tmp_path,'timeline'))==148


def test_normalize_serving_probe_preserves_unmatched_audio(tmp_path):
    import json
    from capacity.analysis.import_smoke import normalize_serving_run
    from capacity.loadgen.common import rows
    client=tmp_path/'client';client.mkdir()
    (client/'smoke.json').write_text(json.dumps({'model':'nemotron','n':1,'seconds':1,'anchor':{'ts':3000000000},'sessions':[{'client':0,'sid':'a','t_start':1000000000,'errors':[]}]}))
    (client/'anchor-0.json').write_text('{"ts":900000000,"wall_ns":9000000000}')
    (client/'frames-0.jsonl').write_text('{"k":0,"t_sched":1000000000,"t_sent":1000000001,"is_drain":false}\n{"k":1,"t_sched":1080000000,"t_sent":1080000001,"is_drain":true}\n')
    (client/'events-0.jsonl').write_text('{"type":"response.output_audio.delta","_ts":1100000000,"delta_bytes":3528,"server_event_seq":2}\n')
    dest=normalize_serving_run(tmp_path)
    assert rows(dest,'outputs')[0]['matched_k']==''
    assert rows(dest,'frames')[0]['sid_server']=='a'
    assert [f['is_drain'] for f in rows(dest,'frames')]==['0','1']
    assert int(rows(dest,'sessions')[0]['real_end_sched'])==1080000000
    assert int(rows(dest,'sessions')[0]['end'])==3000000000
    assert json.loads((dest/'run.json').read_text())['source_format']=='capacity/serving/smoke.py'


def test_model_specific_output_drain():
    from capacity.loadgen.run_load import drain_frame_count
    assert drain_frame_count('nemotron',4,1280*1000000000,16000)==50
    assert drain_frame_count('nemotron',.16,1280*1000000000,16000)==2
    assert drain_frame_count('nemotron',0,1280*1000000000,16000)==0
    assert drain_frame_count('haru',4,3200*1000000000,24000)==0


def test_drain_excluded_pending_censored_and_stalls_saved(tmp_path):
    import json
    from capacity.loadgen.common import rows
    fixture_run(tmp_path)
    frames=rows(tmp_path,'frames')
    for f in frames:f['is_drain']=int(f['k'])>=140
    write_csv(tmp_path/'frames.csv',frames)
    sessions=rows(tmp_path,'sessions');sessions[0]['real_end_sched']=12200000000
    write_csv(tmp_path/'sessions.csv',sessions)
    outputs=rows(tmp_path,'outputs')
    outputs=[o for o in outputs if int(o['matched_k'])!=139]
    for o in outputs:
        k=int(o['matched_k'])
        if k==138:o['t_recv']=12380000000
        if k>=140:o['t_recv']=50000000000+k*80000000
    write_csv(tmp_path/'outputs.csv',outputs)
    trace=tmp_path/'trace';trace.mkdir()
    events=[{'ev':'frame_done','sid':'a','seq':int(o['matched_k']),'stage':'2','ts':int(o['t_recv'])} for o in outputs]
    events.append({'ev':'frame_done','sid':'a','seq':139,'stage':'2','ts':15000000000})  # After observation ended.
    (trace/'frames.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    result=summarize(tmp_path,server_trace=trace)
    assert result['pooled']['frames']==15 and result['pooled']['matched']==14
    assert result['pooled']['right_censored']==1
    assert abs(result['pooled']['miss_rate_160']-1/14)<1e-10
    stage=result['processing']['stages']['2']['pooled']
    assert stage['right_censored']==1 and abs(stage['miss_rate_160']-1/14)<1e-10
    assert stage['completed_total']==139  # No drain completions in counts or rates.
    assert stage['offered_frames_per_s']==12.5
    assert all(int(r['k'])<140 for r in rows(tmp_path,'lags'))
    assert all(int(r['k'])<140 for r in rows(tmp_path,'frame_done_lags'))
    stalls=rows(tmp_path,'stalls')
    wire=[s for s in stalls if s['source']=='client_wire']
    assert [(int(s['buffer_ms']),int(s['k']),float(s['stall_ms'])) for s in wire]==[(80,138,220),(160,138,140)]
    assert int(wire[1]['t_start'])==12240000000 and int(wire[1]['t_end'])==12380000000
    assert all(10<=float(s['frame_age_s'])<11.2 for s in stalls)
    assert {int(r['k']) for r in rows(tmp_path,'censored_frames')}=={139}
    assert not result['passes_capacity']  # Censoring cannot accidentally certify capacity.
