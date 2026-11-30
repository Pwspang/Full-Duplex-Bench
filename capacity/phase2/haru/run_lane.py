#!/usr/bin/env python3
"""Owned Slurm lane orchestration; no shared source modifications."""
import argparse,csv,gzip,hashlib,json,os,shutil,signal,subprocess,sys,time,urllib.request,traceback
from pathlib import Path
import numpy as np
import psutil
HOME=Path.home();ROOT=HOME/'fdb/capacity_runs/phase2';HERE=Path(__file__).resolve().parent
SERVE=HOME/'fdb/vllm-omni-cap/capacity/serving';PY=HOME/'fdb/omni-venv/bin/python';SPY=HOME/'fdb/omni-venv/bin/python'
sys.path.insert(0,str(HOME/'fdb'))
from capacity.loadgen.common import rows
p=argparse.ArgumentParser();p.add_argument('--lane',choices=['b12','b3'],required=True);p.add_argument('--client-job',required=True);a=p.parse_args()
stop=False

def stopping(*_):
    global stop
    stop=True
signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)

def physical(cpus):
    seen=set();chosen=[];keys=[]
    for cpu in sorted(cpus):
        d=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology');key=((d/'physical_package_id').read_text().strip(),(d/'core_id').read_text().strip())
        if key not in seen:seen.add(key);chosen.append(cpu);keys.append(key)
    return chosen,keys
server_allowed,server_keys=physical(os.sched_getaffinity(0));assert len(server_allowed)>=17
prefix=['srun',f'--jobid={a.client_job}','--overlap','--cpu-bind=none','-n1','-c64']
topocode="import os,json;from pathlib import Path;seen=set();out=[];keys=[]\nfor c in sorted(os.sched_getaffinity(0)):\n d=Path(f'/sys/devices/system/cpu/cpu{c}/topology');k=((d/'physical_package_id').read_text().strip(),(d/'core_id').read_text().strip())\n if k not in seen:seen.add(k);out.append(c);keys.append(k)\nprint(json.dumps([out,keys]))"
client_cpus,client_keys=json.loads(subprocess.check_output(prefix+[str(PY),'-c',topocode],text=True));assert not set(server_keys)&set(map(tuple,client_keys))
client_mask=','.join(map(str,client_cpus));launcher=None;threads=None;pool=None
fields='run_dir model block N phase jitter start audio duration_s server_cores contender_duty seed valid note raw_lateness_p99_ms residual_lateness_p99_ms'.split()

def writej(path,data):path.write_text(json.dumps(data,indent=2)+'\n')
def manifest(block,record):
    path=ROOT/f'haru-{block.lower()}'/'runs.csv';path.parent.mkdir(parents=True,exist_ok=True)
    exists=path.exists()
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); 
        if not exists:w.writeheader()
        w.writerow({k:record.get(k,'') for k in fields})

def shutdown():
    global launcher,threads
    if threads:
        threads.terminate()
        try:threads.wait(timeout=10)
        except subprocess.TimeoutExpired:threads.kill();threads.wait()
        threads=None
    if launcher:
        launcher.terminate()
        try:launcher.wait(timeout=90)
        except subprocess.TimeoutExpired:
            subprocess.run([str(SPY),str(SERVE/'stop_tree.py'),str(launcher.pid)],check=False);launcher.wait(timeout=15)
        launcher=None
    if pool:writej(pool/'cleanup.json',dict(utc=time.time(),launcher_stopped=True,thread_sampler_stopped=True))

def launch(cores,duty,block):
    global launcher,threads,pool
    pool=ROOT/f'haru-{block.lower()}'/f'server-c{cores}-d{duty}'
    pool.mkdir(parents=True,exist_ok=False)
    snapshot=pool/'serving_snapshot';shutil.copytree(SERVE,snapshot,ignore=shutil.ignore_patterns('__pycache__'))
    env=os.environ.copy();env.update(MODEL='haru',MAX_SESSIONS='48' if block=='B1' else '44',MPS_PCT='100',PORT='8191' if a.lane=='b12' else '8192',RUN_DIR=str(pool),CAP_TRACE_DIR=str(pool/'trace'),SERVER_CPUS=','.join(map(str,server_allowed[:cores])),GPU_CONTENDER_DUTY=str(duty),GPU_CONTENDER_CPU=str(server_allowed[16]),CAP_BENCH_DIR=str(pool/'bench'))
    # Keep the daemon and CUDA helper threads off the dedicated server cores too.
    writej(pool/'settings.json',dict(server_cpus=server_allowed[:cores],contender_cpu=server_allowed[16],client_cpus=client_cpus,server_physical_keys=server_keys,client_physical_keys=client_keys,client_job=a.client_job,job=os.environ['SLURM_JOB_ID'],env={k:env[k] for k in ['MODEL','MAX_SESSIONS','PORT','MPS_PCT','GPU_CONTENDER_DUTY']},started_wall=time.time()))
    launcher=subprocess.Popen(['bash',str(snapshot/'serve_cap.sh')],env=env,stdout=open(pool/'launcher.log','w'),stderr=subprocess.STDOUT)
    deadline=time.monotonic()+1200
    while time.monotonic()<deadline:
        if stop:raise InterruptedError('stop')
        if launcher.poll() is not None:raise RuntimeError(f'launcher exited {launcher.returncode}: '+(pool/'server.log').read_text()[-2000:] if (pool/'server.log').exists() else 'launcher failed')
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{env['PORT']}/health",timeout=1).status==200 and (pool/'contender.ready').exists():break
        except Exception:pass
        time.sleep(1)
    else:raise TimeoutError('readiness exceeded 1200s')
    if block=='B3':threads=subprocess.Popen([str(SPY),str(HERE/'thread_sample.py'),(pool/'server.pid').read_text().strip(),str(pool/'threads.jsonl')])
    cmd=prefix+[str(SPY),str(snapshot/'run_warm_matrix.py'),'--model','haru','--max-sessions',env['MAX_SESSIONS'],'--ns','43,44' if block=='B3' else '40,44,48','--cpus',str(cores),'--tag',pool.name,'--attach-run-dir',str(pool),'--only-warm','--client-cpu-list',client_mask]
    # Warm controller must run inside GPU allocation; it dispatches clients itself.
    cmd=[str(SPY),str(snapshot/'run_warm_matrix.py'),'--model','haru','--max-sessions',env['MAX_SESSIONS'],'--ns','43,44' if block=='B3' else '40,44,48','--cpus',str(cores),'--tag',pool.name,'--attach-run-dir',str(pool),'--only-warm','--client-job-id',a.client_job,'--client-job-cpus','64']
    with (pool/'warm.log').open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1700)
    return env

def validate(dest,spec):
    sessions=rows(dest,'sessions');health=json.loads((dest/'client_health.json').read_text());frames=rows(dest,'frames')
    targets={}
    for file in dest.glob('jitter-targets-*.jsonl.gz'):
        with gzip.open(file,'rt') as f:
            for line in f:
                r=json.loads(line);targets[(r['sid_client'],r['t_sched'])]=r['target']
    residual=[(int(f['t_sent'])-targets[(f['sid_client'],int(f['t_sched']))])/1e6 for f in frames]
    raw=health['send_lateness_ms']['p99'];rp=float(np.percentile(residual,99)) if residual else None
    admitted=sum(bool(s['sid_server']) for s in sessions);errors=[s['errors'] for s in sessions if s['errors'] not in ('[]','')]
    valid=bool(rp is not None and rp<=2 and admitted==spec['N'] and len(sessions)==spec['N'] and not errors and all(x==0 for x in health['exitcodes']))
    record=dict(valid=valid,admitted=admitted,requested=spec['N'],raw_lateness_p99_ms=raw,residual_lateness_p99_ms=rp,errors=errors,missing_jitter_targets=len(frames)-len(residual),closed_ack_all=all(s['close_acknowledged']=='1' for s in sessions))
    writej(dest/'validity.json',record)
    meta=json.loads((dest/'run.json').read_text());meta.update(spec,server_pool=str(pool),server_cpus=server_allowed[:spec['server_cores']],client_cpus=client_cpus,client_job=a.client_job,slurm_job=os.environ['SLURM_JOB_ID'],phase2_validity=record,validity_rule='residual lateness p99 <=2ms; coordinator authorized jitter residual; nominal schedule retained for outcomes',runner_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in HERE.glob('*.py')});writej(dest/'run.json',meta)
    return record

def measure(spec,env):
    for attempt in [1,2]:
        if stop:raise InterruptedError('stop')
        label=f"{spec['block'].lower()}-n{spec['N']}-{spec['phase']}-{spec['jitter'].replace(':','_')}-{spec['audio']}-c{spec['server_cores']}-d{spec['contender_duty']}-s{spec['seed']}"
        if spec.get('late_join'):label+='-latejoin'
        dest=ROOT/f"haru-{spec['block'].lower()}"/(label+f'-a{attempt}')
        cmd=prefix+[str(PY),str(HERE/'client_entry.py'),'--url',f"ws://127.0.0.1:{env['PORT']}/v1/realtime?duplex=1",'--model','haru','--sessions',str(spec['N']),'-P','8','--client-cpus',client_mask,'--duration',str(spec['duration_s']),'--audio',spec['audio'],'--cache',str(HOME/'fdb/capacity/cache/haru'),'--phase',spec['phase'],'--send-jitter',spec['jitter'],'--seed',str(spec['seed']),'--drain-s','3','--output',str(dest)]
        runenv=env.copy();runenv['HARU_LATE_JOIN']='1' if spec.get('late_join') else '0'
        dest.parent.mkdir(parents=True,exist_ok=True)
        log=dest.parent/(dest.name+'.client.log')
        try:
            with log.open('w') as f:subprocess.run(cmd,env=runenv,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=spec['duration_s']+180)
            validity=validate(dest,spec)
            # Restrict trace and sampler inputs to this run, keeping summaries small and time-correct.
            fs=rows(dest,'frames');lo=min(int(f['t_sched']) for f in fs);hi=time.monotonic_ns()
            trace=dest/'server_trace';trace.mkdir()
            for src in (pool/'trace').glob('*.jsonl'):
                with src.open() as fi,(trace/src.name).open('w') as fo:
                    for line in fi:
                        try:r=json.loads(line)
                        except json.JSONDecodeError:continue
                        ts=r.get('t0',r.get('ts',0))
                        if lo<=ts<=hi:fo.write(line)
            samples=dest/'samplers';samples.mkdir()
            for name in ['host.jsonl','metrics.jsonl']:
                with (pool/name).open() as fi,(samples/name).open('w') as fo:
                    for line in fi:
                        try:r=json.loads(line)
                        except json.JSONDecodeError:continue
                        if lo<=r.get('ts',0)<=hi:fo.write(line)
            # GPU CSV requires wall clock conversion with explicit local UTC+08 anchor.
            from datetime import datetime,timezone
            anchor=json.loads((pool/'gpu_anchor.json').read_text());gpu=[]
            with (pool/'gpu.csv').open() as f:
                for r in csv.DictReader(f,skipinitialspace=True):
                    try:wall=int(datetime.strptime(r['timestamp'].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()*1e9)-anchor['local_utc_offset_s']*10**9;ts=wall-anchor['wall_ns']+anchor['ts']
                    except (ValueError,KeyError):continue
                    if lo<=ts<=hi:gpu.append(dict(ts=ts,gpu_utilization=float(r['utilization.gpu [%]'].split()[0])))
            with (samples/'gpu.jsonl').open('w') as f:
                for r in gpu:f.write(json.dumps(r)+'\n')
            with (dest/'analysis.log').open('w') as f:subprocess.run([str(PY),str(HOME/'fdb/capacity/analysis/summarize_run.py'),str(dest),'--server-trace',str(trace),'--samplers',str(samples)],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240)
            note='; '.join(validity['errors']) or ('healthy' if validity['valid'] else 'residual client lateness or admission/exit failure')
            manifest(spec['block'],dict(spec,run_dir=str(dest),valid=int(validity['valid']),note=note,raw_lateness_p99_ms=validity['raw_lateness_p99_ms'],residual_lateness_p99_ms=validity['residual_lateness_p99_ms']))
            print(json.dumps(dict(run=str(dest),**validity)),flush=True)
            if not validity['closed_ack_all']:time.sleep(36)
            if validity['valid']:return
        except Exception as e:
            dest.mkdir(exist_ok=True);(dest/'failure.txt').write_text(traceback.format_exc());manifest(spec['block'],dict(spec,run_dir=str(dest),valid=0,note=str(e)));print(traceback.format_exc(),flush=True);time.sleep(36)

def spec(block,n,cores=16,duty=0,phase='aligned',jitter='none',seed=1,audio='fdb_clips',duration=120,**kw):return dict(block=block,model='haru',N=n,phase=phase,jitter=jitter,start='late_join:300' if kw.get('late_join') else 'simultaneous',audio=audio,duration_s=duration,server_cores=cores,contender_duty=duty,seed=seed,**kw)

try:
    if a.lane=='b12':
        try:
            env=launch(16,0,'B1')
            for n in [40,44,48]:
                for phase in ['aligned','random']:
                    for jitter in ['none','gauss:10','burst:10:200']:
                        for seed in [1,2]:measure(spec('B1',n,phase=phase,jitter=jitter,seed=seed),env)
            # Same persistent server, same max_sessions ceiling.
            for audio in ['busy','mostly_silent']:measure(spec('B2',44,audio=audio,duration=480),env)
            measure(spec('B2',44,duration=420,late_join=True),env)
            # B2(d) is B1 n44 aligned/none seed1, identical fresh-session fdb_clips.
            writej(ROOT/'haru-b2/control.json',dict(reuse=str(ROOT/'haru-b1/b1-n44-aligned-none-fdb_clips-c16-d0-s1-a1')))
        finally:shutdown()
    else:
        for cores,duty in [(16,0),(4,0),(2,0),(1,0),(16,25),(16,50),(2,25)]:
            try:
                env=launch(cores,duty,'B3')
                for n,seed in [(43,1),(44,1),(44,2)]:measure(spec('B3',n,cores,duty,seed=seed),env)
            except Exception as e:
                (pool/'failure.txt').write_text(traceback.format_exc())
                for n,seed in [(43,1),(44,1),(44,2)]:manifest('B3',dict(spec('B3',n,cores,duty,seed=seed),run_dir=str(pool),valid=0,note=f'configuration failed: {e}'))
                print(traceback.format_exc(),flush=True)
            finally:shutdown()
finally:
    shutdown();writej(ROOT/f'haru-{a.lane}-finished.json',dict(wall=time.time(),job=os.environ['SLURM_JOB_ID'],stopped=stop))
