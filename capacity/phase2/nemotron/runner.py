#!/usr/bin/env python3
"""Owned two-pool phase-2 Nemotron runner; never edits serving/client/analysis."""
import os,sys,time,json,csv,gzip,random,shutil,subprocess,signal,urllib.request,traceback,collections
from pathlib import Path
import numpy as np,psutil
HERE=Path(__file__).resolve().parent
BASE=Path.home()/'fdb';RAW=BASE/'capacity_runs/phase2';SERVE=BASE/'vllm-omni-cap/capacity/serving';PY=BASE/'omni-venv/bin/python'
sys.path.insert(0,str(BASE/'capacity/loadgen'))
from common import rows,jitter_target
STREAM=sys.argv[1];CJ=sys.argv[2]
STOP=False

def stopping(*a):
    global STOP;STOP=True
signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
def dump(path,data):Path(path).write_text(json.dumps(data,indent=2,default=str)+'\n')
def physical(cpus):
    seen=set();chosen=[]
    for c in cpus:
        p=Path(f'/sys/devices/system/cpu/cpu{c}/topology');key=((p/'physical_package_id').read_text(),(p/'core_id').read_text())
        if key not in seen:seen.add(key);chosen.append(c)
    return chosen
CPUS=physical(sorted(os.sched_getaffinity(0)));assert len(CPUS)>=17,CPUS
PREFIX=['srun',f'--jobid={CJ}','--overlap','--cpu-bind=none','--ntasks=1','--cpus-per-task=16']
CC=list(map(int,subprocess.check_output(PREFIX+[str(PY),'-c',"import os;from pathlib import Path;seen=set();cs=[]\nfor c in sorted(os.sched_getaffinity(0)):\n p=Path(f'/sys/devices/system/cpu/cpu{c}/topology');k=((p/'physical_package_id').read_text(),(p/'core_id').read_text())\n if k not in seen:seen.add(k);cs.append(c)\nprint(','.join(map(str,cs)))"],text=True).strip().split(',')))
assert not set(physical(CC))&set(CPUS)
launcher=None;threader=None;pool=None;started=time.time();owned=[]

def start_server(block,label,cores,duty,ceiling):
    global launcher,threader,pool
    pool=RAW/f'nemotron-b{block}'/'servers'/label;pool.mkdir(parents=True,exist_ok=True)
    snap=pool/'serving_snapshot';shutil.copytree(SERVE,snap)
    env=os.environ.copy();env.update(MODEL='nemotron',MAX_SESSIONS=str(ceiling),SERVER_CPUS=','.join(map(str,CPUS[:cores])),MPS_PCT='100',RUN_DIR=str(pool),CAP_TRACE_DIR=str(pool/'trace'),CAP_BENCH_DIR=str(pool/'bench'),PORT='8191' if STREAM=='b12' else '8192',GPU_CONTENDER_DUTY=str(duty),GPU_CONTENDER_CPU=str(CPUS[16]))
    dump(pool/'orchestration.json',dict(job=os.environ['SLURM_JOB_ID'],client_job=CJ,server_cpus=CPUS[:cores],contender_cpu=CPUS[16],client_cpus=CC,env={k:env[k] for k in ['PORT','CUDA_VISIBLE_DEVICES','MAX_SESSIONS']},start_wall=time.time()))
    launcher=subprocess.Popen(['bash',str(snap/'serve_cap.sh')],env=env,stdout=open(pool/'launcher.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
    owned.append(dict(pool=str(pool),launcher=launcher.pid,start=time.time()))
    for _ in range(1200):
        if STOP:raise InterruptedError('runner stopped')
        if launcher.poll() is not None:raise RuntimeError(f'launcher exited {launcher.returncode}; see {pool}/server.log')
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{env['PORT']}/health",timeout=.5) as r:
                if r.status==200 and (pool/'contender.ready').exists():break
        except Exception:pass
        time.sleep(1)
    else:raise TimeoutError('readiness 1200 s')
    threader=subprocess.Popen([str(PY),str(HERE/'threads.py'),(pool/'server.pid').read_text().strip(),str(pool/'threads.jsonl')])
    return env

def stop_server():
    global launcher,threader
    if threader:
        threader.terminate()
        try:threader.wait(timeout=5)
        except subprocess.TimeoutExpired:threader.kill();threader.wait()
        threader=None
    if launcher:
        launcher.terminate()
        try:launcher.wait(timeout=90)
        except subprocess.TimeoutExpired:
            subprocess.run([str(PY),str(SERVE/'stop_tree.py'),str(launcher.pid)],check=False)
            launcher.wait(timeout=20)
        owned[-1].update(end=time.time(),returncode=launcher.returncode)
        launcher=None

def warm(env,ns,ceiling,cores):
    cmd=[str(PY),str(SERVE/'run_warm_matrix.py'),'--model','nemotron','--max-sessions',str(ceiling),'--ns',','.join(map(str,ns)),'--cpus',str(cores),'--tag',pool.name,'--attach-run-dir',str(pool),'--only-warm','--client-job-id',CJ,'--client-job-cpus','16']
    with open(pool/f'warm-{time.time_ns()}.log','w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=f,check=True,timeout=1200)

def offsets():
    paths=list((pool/'trace').glob('*.jsonl'))+[pool/name for name in ['host.jsonl','metrics.jsonl','gpu.csv','threads.jsonl']]
    return {p:p.stat().st_size for p in paths if p.exists()}
def samples(dest,before):
    time.sleep(.6);(dest/'trace').mkdir()
    for p,offset in before.items():
        target=dest/'trace'/p.name if p.parent.name=='trace' else dest/p.name
        with p.open('rb') as source,target.open('wb') as out:
            if p.name=='gpu.csv':out.write(source.readline())
            source.seek(offset);shutil.copyfileobj(source,out)
    for p in (pool/'trace').glob('*.jsonl'):
        if p not in before:shutil.copyfile(p,dest/'trace'/p.name)
    for name in ['gpu_anchor.json','server_anchor.json','gpu_capacity.json','contender.jsonl']:
        if (pool/name).exists():shutil.copyfile(pool/name,dest/name)

def validity(dest):
    run=json.loads((dest/'run.json').read_text());ss=rows(dest,'sessions');fs=rows(dest,'frames');manifest=json.loads((BASE/'capacity/cache/manifest.json').read_text())
    sources=[f for f in manifest['files'] if f['kind']==run['audio']];rngs={};previous={};res=[];raw=[]
    for s in ss:
        idx=int(s['sid_client'][1:]);rng=random.Random(run['seed']+idx*104729);source=sources[rng.randrange(len(sources))];data=np.load(BASE/'capacity/cache'/source['path'],mmap_mode='r');off=rng.randrange(len(data))
        assert source['path']==s['audio_source'] and off==int(s['audio_offset_frames']),(source,s)
        rngs[s['sid_client']]=(rng,int(s['start'])+int(s['phase_offset']))
    for f in sorted(fs,key=lambda r:(r['sid_client'],int(r['k']))):
        sid=f['sid_client'];rng,epoch=rngs[sid];ts=int(f['t_sched']);target=ts if f['is_drain']=='1' else jitter_target(ts,epoch,run['send_jitter'],rng);target=max(previous.get(sid,0),target);previous[sid]=target
        raw.append((int(f['t_sent'])-ts)/1e6);res.append((int(f['t_sent'])-target)/1e6)
    rawp=float(np.percentile(raw,99)) if raw else None;resp=float(np.percentile(res,99)) if res else None
    reasons=[]
    if resp is None or resp>2:reasons.append(f'residual client lateness p99={resp}')
    if len(ss)!=run['sessions'] or sum(bool(s['sid_server']) for s in ss)!=run['sessions']:reasons.append('admitted != requested')
    if any(json.loads(s['errors']) for s in ss):reasons.append('session errors')
    if any(s['handshake_barrier_timeout']=='1' for s in ss):reasons.append('handshake barrier timeout')
    if any(not int(s['close_acknowledged'] or 0) for s in ss):time.sleep(36)
    d=dict(valid=not reasons,reasons=reasons,raw_lateness_p99_ms=rawp,residual_lateness_p99_ms=resp,intended_schedule='max(previous intended send, nominal t_sched + seeded injected jitter); exact source/offset RNG draws verified',admitted=sum(bool(s['sid_server']) for s in ss),requested=run['sessions'],close_ack_all=all(int(s['close_acknowledged'] or 0) for s in ss))
    run['phase2_validity']=d;dump(dest/'run.json',run);dump(dest/'validity.json',d);return d

FIELDS='run_dir model block N phase jitter start audio duration_s server_cores contender_duty seed valid note raw_lateness_p99_ms residual_lateness_p99_ms'.split()
def manifest(block,factors,dest,v,note=''):
    path=RAW/f'nemotron-b{block}'/'runs.csv';exists=path.exists()
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if not exists:w.writeheader()
        w.writerow(dict(run_dir=str(dest),model='nemotron',block=f'B{block}',N=factors['N'],phase=factors.get('phase','aligned'),jitter=factors.get('jitter','none'),start=factors.get('start','simultaneous'),audio=factors.get('audio','fdb_clips'),duration_s=factors.get('duration',120),server_cores=factors['cores'],contender_duty=factors['duty'],seed=factors.get('seed',1),valid=int(v.get('valid',False)),note=note or '; '.join(v.get('reasons',[])),raw_lateness_p99_ms=v.get('raw_lateness_p99_ms'),residual_lateness_p99_ms=v.get('residual_lateness_p99_ms')))

def measured(block,env,factors,tag):
    for attempt in [1,2]:
        if STOP:raise InterruptedError('runner stopped')
        dest=RAW/f'nemotron-b{block}'/(tag+('' if attempt==1 else '-retry'))
        before=offsets();cmd=PREFIX+[str(PY),str(HERE/'client_wrapper.py'),'--model','nemotron','--url',f"ws://127.0.0.1:{env['PORT']}/v1/realtime?duplex=1",'--sessions',str(factors['N']),'-P','4','--client-cpus',','.join(map(str,CC)),'--duration',str(factors.get('duration',120)),'--audio',factors.get('audio','fdb_clips'),'--cache',str(BASE/'capacity/cache'),'--phase',factors.get('phase','aligned'),'--send-jitter',factors.get('jitter','none'),'--seed',str(factors.get('seed',1)),'--drain-s','4','--idle-check','off','--output',str(dest)]
        if factors.get('start')=='late_join':cmd+=['--late-join']
        print('START',dest,flush=True)
        with open(pool/(dest.name+'.client.log'),'w') as f:
            result=subprocess.run(cmd,stdout=f,stderr=f,timeout=factors.get('duration',120)+200)
        if not dest.exists():dest.mkdir()
        samples(dest,before)
        try:
            r=json.loads((dest/'run.json').read_text());r['phase2_factors']=factors;r['server_pool']=str(pool);r['server_cpus']=CPUS[:factors['cores']];r['client_cpus']=CC;r['client_job']=CJ
            if factors.get('start')=='late_join':r['phase2_late_join']=dict(offsets_s=[0,0,0,300],durations_s=[420,420,420,120],schedule_adapter_sha256=__import__('hashlib').sha256((HERE/'client_wrapper.py').read_bytes()).hexdigest())
            dump(dest/'run.json',r);v=validity(dest)
            if result.returncode:v['valid']=False;v['reasons'].append(f'client exit {result.returncode}');dump(dest/'validity.json',v)
            with open(dest/'analysis.log','w') as log:subprocess.run([str(PY),str(BASE/'capacity/analysis/summarize_run.py'),str(dest),'--server-trace',str(dest/'trace'),'--samplers',str(dest)],stdout=log,stderr=log,check=True,timeout=180)
            subprocess.run([str(PY),str(HERE/'metrics.py'),str(dest)],check=True,timeout=120)
        except Exception as e:
            (dest/'failure.txt').write_text(traceback.format_exc());v=dict(valid=False,reasons=[str(e)])
        manifest(block,factors,dest,v);print('DONE',dest,v,flush=True)
        if v['valid']:return dest


def failed(block,label,factors,error):
    dest=RAW/f'nemotron-b{block}'/(label+'-failed');dest.mkdir(parents=True,exist_ok=True);(dest/'failure.txt').write_text(error);manifest(block,factors,dest,{},error)

def profile(env):
    profile_start=time.monotonic();prof=RAW/'nemotron-b4';prof.mkdir(exist_ok=True)
    root=psutil.Process(int((pool/'server.pid').read_text()));stages=[]
    for p in root.children(recursive=True):
        try:
            if 'StageEngineCore' in p.name():stages.append(p.pid)
        except psutil.NoSuchProcess:pass
    # Stage identities are authoritatively mapped by the trace's per-process events.
    stage_pids={}
    for p in (pool/'trace').glob('*.jsonl'):
        for line in p.read_text().splitlines():
            try:r=json.loads(line)
            except ValueError:continue
            if r.get('ev')=='step':stage_pids[str(r['stage'])]=r['pid'];break
    dump(prof/'stage_pids.json',stage_pids)
    spy=BASE/'capacity/venv/bin/py-spy';recorders=[]
    for n in [1,4]:
        if time.monotonic()-profile_start>2600:break
        warm(env,[n],4,16)
        out=prof/f'pyspy-n{n}.svg'
        command=[str(spy),'record','--pid',str(stage_pids['0']),'--duration','90','--rate','100','--native','--output',str(out)]
        log=open(prof/f'pyspy-n{n}.log','w')
        try:rec=subprocess.Popen(command,stdout=log,stderr=log);recorders.append(rec)
        except Exception as e:(prof/f'pyspy-n{n}-error.txt').write_text(str(e));rec=None
        measured(4,env,dict(N=n,cores=16,duty=0,duration=60),f'profile-n{n}')
        if rec:
            try:rec.wait(timeout=30)
            except subprocess.TimeoutExpired:rec.terminate();rec.wait(timeout=10)
        log.close()
    dump(prof/'profiling.json',dict(stage_pids=stage_pids,elapsed_s=time.monotonic()-profile_start,recorder_exits=[p.returncode for p in recorders]))

try:
    if STREAM=='b12':
        env=start_server(1,'full-cpu16-duty0',16,0,5)
        warm(env,[3,4,5],5,16)
        for n in [3,4,5]:
            for phase in ['aligned','random']:
                for jitter in ['none','gauss:10','burst:10:200']:
                    for seed in [1,2]:measured(1,env,dict(N=n,phase=phase,jitter=jitter,seed=seed,cores=16,duty=0),f'n{n}-{phase}-{jitter.replace(":","_")}-s{seed}')
        (RAW/'nemotron-b2').mkdir(exist_ok=True)
        for audio in ['busy','mostly_silent']:measured(2,env,dict(N=4,cores=16,duty=0,duration=480,audio=audio),f'age-{audio}')
        measured(2,env,dict(N=4,cores=16,duty=0,duration=420,start='late_join'), 'age-latejoin')
        control=RAW/'nemotron-b1/n4-aligned-none-s1'
        manifest(2,dict(N=4,cores=16,duty=0),control,json.loads((control/'validity.json').read_text()),'B2(d) reuses identical B1 aligned/none 120s fdb_clips seed1')
    else:
        for cores,duty in [(16,0),(4,0),(2,0),(1,0),(16,25),(16,50),(2,25)]:
            label=f'cpu{cores}-duty{duty}'
            try:
                env=start_server(3,label,cores,duty,4);warm(env,[3,4],4,cores)
                for n,seed in [(3,1),(4,1),(4,2)]:measured(3,env,dict(N=n,cores=cores,duty=duty,seed=seed),f'{label}-n{n}-s{seed}')
            except Exception:failed(3,label,dict(N=4,cores=cores,duty=duty),traceback.format_exc())
            finally:stop_server()
        try:
            env=start_server(4,'profile-cpu16-duty0',16,0,4);warm(env,[1,4],4,16);profile(env)
        except Exception:failed(4,'profiling',dict(N=4,cores=16,duty=0,duration=60),traceback.format_exc())
except Exception:
    failure=traceback.format_exc();print(failure,flush=True);(RAW/f'nemotron-{STREAM}-failure.txt').write_text(failure)
finally:
    stop_server();dump(RAW/f'nemotron-{STREAM}-cleanup.json',dict(start_wall=started,end_wall=time.time(),owned_servers=owned,job=os.environ['SLURM_JOB_ID'],client_job=CJ,runner_pid=os.getpid(),launcher_stopped=launcher is None,thread_sampler_stopped=threader is None))
