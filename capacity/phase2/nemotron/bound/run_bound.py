#!/usr/bin/env python3
"""One owned GPU job, separate owned CPU client allocation; fresh warmed calls."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
import psutil
import numpy as np
BASE=Path.home()/'fdb'
ROOT=Path(os.getenv('BOUND_RAW_ROOT',str(BASE/'capacity_runs/phase2/nemotron-bound')))
CEILING=int(os.getenv('BOUND_CEILING','5'))
SERVE=BASE/'vllm-omni-cap/capacity/serving'
PY=BASE/'omni-venv/bin/python'
CJ=sys.argv[1]
ROOT.mkdir(parents=True,exist_ok=True)

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')
def physical():
    seen=set();out=[]
    for c in sorted(os.sched_getaffinity(0)):
        p=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
        key=((p/'physical_package_id').read_text(),(p/'core_id').read_text())
        if key not in seen:seen.add(key);out.append(c)
    return out
CPUS=physical()
PREFIX=['srun',f'--jobid={CJ}','--overlap','--cpu-bind=none','--ntasks=1','--cpus-per-task=16']
client_code="import os;from pathlib import Path;seen=set();out=[]\nfor c in sorted(os.sched_getaffinity(0)):\n p=Path(f'/sys/devices/system/cpu/cpu{c}/topology');key=((p/'physical_package_id').read_text(),(p/'core_id').read_text())\n if key not in seen:seen.add(key);out.append(c)\nprint(','.join(map(str,out)))"
CC=subprocess.check_output(PREFIX+[str(PY),'-c',client_code],text=True).strip()
assert len(CPUS)>=16
assert not set(CPUS)&set(map(int,CC.split(',')))
def core_key(c):
    p=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
    return ((p/'physical_package_id').read_text().strip(),(p/'core_id').read_text().strip())
assert not {core_key(c) for c in CPUS[:16]} & {core_key(c) for c in map(int,CC.split(','))}, 'server/client share SMT siblings'
launcher=None
pool=None
owned=[]
points=[]
started=time.time()
PORT=os.getenv('BOUND_PORT','8193')

def stop(*a):
    raise InterruptedError('controller signal/budget')
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)
signal.signal(signal.SIGALRM,stop)
signal.alarm(7800)

def start_server(tag,enabled):
    global launcher,pool
    pool=ROOT/'servers'/tag
    pool.mkdir(parents=True,exist_ok=False)
    snap=pool/'serving_snapshot'
    shutil.copytree(SERVE,snap)
    env=os.environ.copy()
    env.pop('CAP_PROF_DIR',None)
    env.update(MODEL='nemotron',MAX_SESSIONS=str(CEILING),SERVER_CPUS=','.join(map(str,CPUS[:16])),MPS_PCT='100',RUN_DIR=str(pool),CAP_TRACE_DIR=str(pool/'trace'),CAP_BENCH_DIR=str(pool/'bench'),PORT=PORT)
    if enabled:
        env['CAP_PROF_DIR']=str(pool/'prof')
        Path(env['CAP_PROF_DIR']).mkdir()
    dump(pool/'orchestration.json',dict(job=os.environ['SLURM_JOB_ID'],client_job=CJ,server_cpus=CPUS[:16],client_cpus=CC,enabled=enabled,start_wall=time.time()))
    launcher=subprocess.Popen(['bash',str(snap/'serve_cap.sh')],env=env,stdout=(pool/'launcher.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
    owned.append(dict(pool=str(pool),launcher=launcher.pid,start=time.time()))
    for _ in range(1200):
        if launcher.poll() is not None:raise RuntimeError('launcher exited; see '+str(pool))
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health',timeout=.5) as r:
                if r.status==200:break
        except Exception:pass
        time.sleep(1)
    else:raise TimeoutError('health 20 min')
    return env

def stop_server():
    global launcher
    if launcher:
        launcher.terminate()
        try:launcher.wait(timeout=90)
        except subprocess.TimeoutExpired:
            subprocess.run([str(PY),str(SERVE/'stop_tree.py'),str(launcher.pid)],check=False)
            launcher.wait(timeout=30)
        owned[-1].update(end=time.time(),returncode=launcher.returncode)
        launcher=None

def control(tag='',mode='off',limit=100000):
    path=pool/'prof'
    if path.exists():
        dump(path/'control.tmp',dict(tag=tag,mode=mode,limit=limit,profile_steps=20))
        (path/'control.tmp').replace(path/'control.json')
        time.sleep(.3)

def warm(env,n):
    control()
    warm_pool=pool/f'warm-controller-{time.time_ns()}'
    warm_pool.mkdir()
    for name in ['server.pid','trace','bench']:
        (warm_pool/name).symlink_to(pool/name)
    cmd=[str(PY),str(SERVE/'run_warm_matrix.py'),'--model','nemotron','--max-sessions',str(CEILING),'--ns',str(n),'--cpus','16','--tag',pool.name,'--attach-run-dir',str(warm_pool),'--only-warm','--client-job-id',CJ,'--client-job-cpus','16']
    with (pool/f'warm-n{n}-{time.time_ns()}.log').open('w') as f:
        subprocess.run(cmd,env=env,stdout=f,stderr=f,check=True,timeout=1000)

def measure(env,n,tag,duration,mode='off',phase='random',seed=42,save_audio=0):
    dest=ROOT/tag
    before={p:p.stat().st_size for p in (pool/'trace').glob('*.jsonl')}
    # Enable profiling only after the load client's admission/start lead.
    cmd=PREFIX+[str(PY),str(BASE/'capacity/loadgen/run_load.py'),'--model','nemotron','--url',f'ws://127.0.0.1:{PORT}/v1/realtime?duplex=1','--sessions',str(n),'-P','4','--client-cpus',CC,'--duration',str(duration),'--audio','fdb_clips','--cache',str(BASE/'capacity/cache'),'--phase',phase,'--send-jitter','none','--seed',str(seed),'--drain-s','4','--idle-check','off','--output',str(dest),'--save-audio-sessions',str(save_audio)]
    print('START',tag,flush=True)
    control()
    with (pool/(tag+'.client.log')).open('w') as f:
        client=subprocess.Popen(cmd,stdout=f,stderr=f)
        time.sleep(23) # 10 s handshake lead plus >10 s warm session age
        control(tag,mode,1200 if mode=='timer' else 20)
        rc=client.wait(timeout=duration+180)
    control()
    time.sleep(.5)
    (dest/'trace').mkdir(exist_ok=True)
    for p,offset in before.items():
        with p.open('rb') as src,(dest/'trace'/p.name).open('wb') as out:
            src.seek(offset);shutil.copyfileobj(src,out)
    for p in (pool/'trace').glob('*.jsonl'):
        if p not in before:shutil.copyfile(p,dest/'trace'/p.name)
    run=json.loads((dest/'run.json').read_text())
    import gzip,csv
    sessions=[];frames=[]
    for filename,target in [('sessions',sessions),('frames',frames)]:
        files=[dest/f'{filename}.csv.gz'] if (dest/f'{filename}.csv.gz').exists() else list(dest.glob(f'worker-*/{filename}.csv.gz'))
        for p in files:
            with gzip.open(p,'rt') as f:target.extend(csv.DictReader(f))
    lateness=[int(r['send_lateness_ns'])/1e6 for r in frames]
    validity=dict(client_exit=rc,admitted=sum(bool(s['sid_server']) for s in sessions),requested=n,errors=[s['errors'] for s in sessions if json.loads(s['errors'])],close_ack_all=all(s['close_acknowledged']=='1' for s in sessions),send_lateness_p99_ms=float(np.percentile(lateness,99)) if lateness else None)
    validity['valid']=rc==0 and validity['admitted']==n and not validity['errors'] and validity['send_lateness_p99_ms'] is not None and validity['send_lateness_p99_ms']<=2
    run.update(bound=dict(server_pool=str(pool),mode=mode,tag=tag,validity=validity))
    dump(dest/'run.json',run)
    points.append(dict(tag=tag,N=n,mode=mode,validity=validity))
    dump(ROOT/'points.json',points)
    print('DONE',tag,validity,flush=True)
    if not validity['close_ack_all']:time.sleep(36)
    if not validity['valid']:raise RuntimeError('invalid load '+tag)

try:
    if '--resume' not in sys.argv:
        env=start_server('control-unset',False)
        warm(env,1)
        measure(env,1,'control-n1',45)
        stop_server()
    clean='--clean' in sys.argv
    prefix='clean-' if clean else ''
    env=start_server('instrumented-clean' if clean else 'instrumented',True)
    warm(env,1)
    measure(env,1,prefix+'timer-n1',55,'timer')
    for n in [2,3,4,5]:
        warm(env,n)
        measure(env,n,prefix+f'timer-n{n}',85 if n==4 else 45,'timer')
    for n in [1,2,3,4,5]:
        warm(env,n)
        measure(env,n,prefix+f'profiler-n{n}',40,'profiler')
except Exception:
    failure=traceback.format_exc()
    print(failure,flush=True)
    (ROOT/'failure.txt').write_text(failure)
finally:
    stop_server()
    dump(ROOT/'cleanup.json',dict(start_wall=started,end_wall=time.time(),owned=owned,launcher_stopped=launcher is None,job=os.environ['SLURM_JOB_ID'],client_job=CJ))
