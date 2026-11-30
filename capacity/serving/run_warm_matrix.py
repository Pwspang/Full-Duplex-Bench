#!/usr/bin/env python3
"""One owned server, bounded adaptive warmups, fresh-session measured sweep."""
import argparse,collections,hashlib,json,os,shutil,signal,subprocess,sys,time,urllib.request
from pathlib import Path
import numpy as np
import psutil
p=argparse.ArgumentParser();p.add_argument('--model',default='nemotron');p.add_argument('--max-sessions',type=int,default=16);p.add_argument('--ns',default='1,2,3,4,5,6,8,12,16');p.add_argument('--cpus',type=int,default=16);p.add_argument('--mps',type=int,default=100);p.add_argument('--seconds',type=float,default=60);p.add_argument('--tag',required=True);p.add_argument('--no-trace',action='store_true');p.add_argument('--contender-duty',type=float);p.add_argument('--attach-run-dir');p.add_argument('--only-warm',action='store_true');p.add_argument('--client-cpu-list');p.add_argument('--extra-n1',action='store_true');p.add_argument('--cpu-sweep');p.add_argument('--client-job-id');p.add_argument('--client-job-cpus',type=int,default=32);a=p.parse_args();ns=[int(n) for n in a.ns.split(',')]
here=Path(__file__).resolve().parent;raw=Path.home()/'fdb/capacity_runs/phase1';pool=Path(a.attach_run_dir) if a.attach_run_dir else raw/a.tag;pool.mkdir(parents=True,exist_ok=True)
cpus=sorted(os.sched_getaffinity(0));server_cpus=cpus[:a.cpus];client_cpus=cpus[16:]
client_prefix=[]
if a.client_cpu_list:
    client_cpus=[]
    for chunk in a.client_cpu_list.split(','):
        ends=chunk.split('-');client_cpus.extend(range(int(ends[0]),int(ends[-1])+1))
if a.client_job_id:
    client_prefix=['srun',f'--jobid={a.client_job_id}','--overlap','--cpu-bind=none','--ntasks=1',f'--cpus-per-task={a.client_job_cpus}']
    topology="import os; from pathlib import Path; seen=set(); chosen=[]\nfor c in sorted(os.sched_getaffinity(0)):\n p=Path(f'/sys/devices/system/cpu/cpu{c}/topology'); k=((p/'physical_package_id').read_text(),(p/'core_id').read_text())\n if k not in seen: seen.add(k); chosen.append(c)\nprint(','.join(map(str,chosen)))"
    client_cpus=list(map(int,subprocess.check_output(client_prefix+[sys.executable,'-c',topology],text=True).strip().split(',')))
if a.attach_run_dir:server_cpus=psutil.Process(int((pool/'server.pid').read_text())).cpu_affinity()
assert client_cpus and not set(server_cpus)&set(client_cpus)
env=os.environ.copy();env.update(MODEL=a.model,MAX_SESSIONS=str(a.max_sessions),SERVER_CPUS=','.join(map(str,server_cpus)),MPS_PCT=str(a.mps),RUN_DIR=str(pool),CAP_BENCH_DIR=str(pool/'bench'))
if a.no_trace:env.pop('CAP_TRACE_DIR',None)
else:env['CAP_TRACE_DIR']=str(pool/'trace')
if a.contender_duty is not None:
    assert not a.attach_run_dir and not a.cpu_sweep, 'Use a dedicated fixed-CPU server for a contender trial'
    def core_key(c):
        path=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
        return ((path/'physical_package_id').read_text(),(path/'core_id').read_text())
    server_keys={core_key(c) for c in server_cpus}
    spare=next((c for c in cpus if core_key(c) not in server_keys),None)
    assert spare is not None, 'Reserve an allocated physical core for the contender (e.g. --cpus 15)'
    env.update(GPU_CONTENDER_DUTY=str(a.contender_duty),GPU_CONTENDER_CPU=str(spare))
phases=[];stop=False

def on_stop(*args):
    global stop
    stop=True
signal.signal(signal.SIGTERM,on_stop);signal.signal(signal.SIGINT,on_stop)
class Tail:
    def __init__(self):self.offsets={};self.pending={}
    def steps(self):
        rows=[]
        for path in (pool/'trace').glob('*.jsonl'):
            with path.open() as f:
                f.seek(self.offsets.get(path,0));text=self.pending.get(path,'')+f.read();self.offsets[path]=f.tell()
            lines=text.split('\n');self.pending[path]=lines.pop()
            for line in lines:
                if not line:continue
                r=json.loads(line)
                if r.get('ev')=='step':rows.append(r)
        return rows
tail=Tail()
bench_counts={}
def bench_steps(refresh=True):
    if refresh:
        try:
            for pr in psutil.Process(launcher.pid).children(recursive=True):
                if 'StageEngineCore' in pr.name():pr.send_signal(signal.SIGUSR1)
            time.sleep(.15)
        except psutil.NoSuchProcess:pass
    rows=[]
    for file in (pool/'bench').glob('*.json'):
        try:samples=json.loads(file.read_text())
        except (ValueError,OSError):continue
        stage=file.name.split('-')[0];previous=bench_counts.get(file,0)
        rows.extend(dict(ev='step',stage=stage,t0=t0,t1=t1,rows=count) for t0,t1,count in samples[previous:])
        bench_counts[file]=len(samples)
    return rows

def signal_client(process):
    try:
        rootpid=process.pid
        pidfile=getattr(process,'_client_pid_path',None)
        if a.client_job_id:
            if pidfile is None or not pidfile.exists():return
            rootpid=int(pidfile.read_text())
            if str(pidfile.parent) not in ' '.join(psutil.Process(rootpid).cmdline()):raise RuntimeError('client PID no longer matches owned command')
        rootpr=psutil.Process(rootpid)
        for pr in [rootpr]+rootpr.children(recursive=True):
            if 'smoke.py' in ' '.join(pr.cmdline()):pr.send_signal(signal.SIGUSR1)
    except psutil.NoSuchProcess:pass

def stack_dump():
    try:
        for pr in psutil.Process(launcher.pid).children(recursive=True):
            if 'StageEngineCore' in pr.name():pr.send_signal(signal.SIGUSR2)
    except psutil.NoSuchProcess:pass

def run_client(n,duration,dest,warming=False,strict=False):
    dest.mkdir(parents=True,exist_ok=True);before=time.monotonic_ns();phase_start=None;recent=collections.deque();all_steps=[];dumped=False;hit_cap=False;stable=False
    cmd=client_prefix+['taskset','-c',','.join(map(str,client_cpus)),sys.executable,str(here/'smoke.py'),'--model',a.model,'--url',f"ws://127.0.0.1:{env.get('PORT','8091')}/v1/realtime?duplex=1",'--n',str(n),'--seconds',str(duration),'--wav',str(raw/'input.wav'),'--out',str(dest/'client')]
    with open(dest/'smoke.log','w') as log:
        process=subprocess.Popen(cmd,env=env,stdout=log,stderr=log);process._client_pid_path=dest/'client/client.pid'
        try:
            while process.poll() is None:
                if stop:signal_client(process)
                if launcher.poll() is not None:raise RuntimeError(f'server exited {launcher.poll()}')
                now=time.monotonic_ns();new=(bench_steps() if a.no_trace and warming else tail.steps() if warming else []);all_steps.extend(r for r in new if r['t0']>=before);recent.extend(r for r in new if r['t0']>=before)
                while recent and recent[0]['t1']<now-30_000_000_000:recent.popleft()
                frames=dest/'client/frames-0.jsonl'
                if phase_start is None and frames.exists():
                    with frames.open() as f:
                        line=f.readline()
                    if line:phase_start=json.loads(line)['t_sched']
                if phase_start is not None:
                    expected=['0','1','2'] if a.model=='nemotron' else ['0']
                    groups={stage:[r for r in recent if str(r['stage'])==stage] for stage in expected}
                    age=(now-phase_start)/1e9
                    if warming and age>=30:
                        stable=all(len(g)>=10 and now-g[-1]['t1']<3_000_000_000 for g in groups.values())
                        for stage,g in groups.items():
                            if not g:stable=False;continue
                            times=[(r['t1']-r['t0'])/1e6 for r in g];threshold=200 if strict else max(200,2*float(np.median(times)))
                            if max(times)>threshold:stable=False
                        if stable:signal_client(process);break
                    if warming and (now-before)/1e9>=296:hit_cap=True;signal_client(process);break
                    if not a.no_trace and not dumped and age>5 and (warming or age<duration-1) and all_steps and now-max(r['t1'] for r in all_steps)>3_000_000_000:
                        stack_dump();dumped=True
                time.sleep(1)
            process.wait(timeout=65)
        except BaseException:
            signal_client(process)
            try:process.wait(timeout=40)
            except subprocess.TimeoutExpired:subprocess.run([sys.executable,str(here/'stop_tree.py'),str(process.pid)],check=False)
            raise
    all_steps.extend(r for r in (bench_steps() if a.no_trace else tail.steps()) if r['t0']>=before)
    last=time.monotonic_ns();worst={};med={}
    for stage in ['0','1','2']:
        values=[(r['t1']-r['t0'])/1e6 for r in all_steps if str(r['stage'])==stage]
        if values:worst[stage]=max(values);med[stage]=float(np.median(values))
    summary=dest/'client/smoke.json';sm=json.loads(summary.read_text()) if summary.exists() else {}
    closed=bool(sm.get('sessions')) and all(s.get('closed_ack') for s in sm.get('sessions',[]));lease_wait=0
    if not closed:lease_wait=36;time.sleep(lease_wait)
    record=dict(admitted=sum(bool(s.get('sid')) for s in sm.get('sessions',[])),client_errors=sum(len(s.get('errors',[])) for s in sm.get('sessions',[])),max_send_lateness_p99_ms=max((s.get('late_ms',{}).get('p99',float('inf')) for s in sm.get('sessions',[])),default=None),n=n,warming=warming,strict_200ms=strict,stable_30s=stable,hit_5min_cap=hit_cap,started=before,load_started=phase_start,ended=last,wall_duration_s=(last-before)/1e9,load_duration_s=(last-phase_start)/1e9 if phase_start else None,worst_step_ms=worst,median_step_ms=med,intrinsic_median_over_200ms=any(v>200 for v in med.values()),closed_ack_all=closed,lease_wait_s=lease_wait,stack_dump_sent=dumped,client_exit=process.returncode)
    (dest/'phase.json').write_text(json.dumps(record,indent=2));phases.append(record);(pool/'phases.json').write_text(json.dumps(phases,indent=2));print(a.tag,n,'warm' if warming else 'measure',record,flush=True)
    return record

def link_samples(dest):
    for name in ['trace','bench','host.jsonl','metrics.jsonl','gpu.csv','gpu_anchor.json','gpu_capacity.json','server.pid','server_anchor.json','contender.jsonl','contender.ready']:
        source=pool/name;target=dest/name
        if source.exists() and not target.exists():target.symlink_to(source)

if a.attach_run_dir:
    class ExistingServer:
        def __init__(self,pid):self.pid=pid;self.process=psutil.Process(pid)
        def poll(self):
            try:return None if self.process.is_running() and self.process.status()!=psutil.STATUS_ZOMBIE else 0
            except psutil.NoSuchProcess:return 0
    launcher=ExistingServer(int((pool/'server.pid').read_text()));log=None
    if a.no_trace and not launcher.process.environ().get('CAP_BENCH_DIR'):
        raise RuntimeError('Trace-off attached warm-up requires CAP_BENCH_DIR on the existing server')
else:
    snapshot=pool/'serving_snapshot';shutil.copytree(here,snapshot,ignore=shutil.ignore_patterns('__pycache__'))
    log=open(pool/'launcher.log','w');launcher=subprocess.Popen(['bash',str(snapshot/'serve_cap.sh')],env=env,stdout=log,stderr=log)
try:
    for _ in range(1200):
        if stop:raise InterruptedError('stopped during readiness')
        if launcher.poll() is not None:raise RuntimeError('launcher failed')
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{env.get('PORT','8091')}/health",timeout=.5) as response:
                if response.status==200:break
        except Exception:pass
        time.sleep(1)
    else:raise TimeoutError('not ready after 1200 s')
    if a.contender_duty is not None:
        for _ in range(180):
            if stop:raise InterruptedError('stopped during contender calibration')
            if (pool/'contender.ready').exists():break
            if launcher.poll() is not None:raise RuntimeError('server failed before contender calibration')
            time.sleep(1)
        else:raise TimeoutError('contender calibration did not complete')
    cpu_counts=[int(c) for c in a.cpu_sweep.split(',')] if a.cpu_sweep else [a.cpus]
    for cpu_count in cpu_counts:
        if stop:break
        server_cpus=cpus[:cpu_count]
        rootpr=psutil.Process(int((pool/'server.pid').read_text()))
        if a.attach_run_dir and not a.cpu_sweep:server_cpus=rootpr.cpu_affinity()
        if set(server_cpus)&set(client_cpus):raise RuntimeError('Server/client CPU masks overlap')
        pinned=[]
        for pr in [rootpr]+rootpr.children(recursive=True):
            try:
                for thread in pr.threads():
                    try:os.sched_setaffinity(thread.id,server_cpus)
                    except ProcessLookupError:pass
                pinned.append(pr.pid)
            except psutil.NoSuchProcess:pass
        with open(pool/'affinity_changes.jsonl','a') as af:
            af.write(json.dumps(dict(ts=time.monotonic_ns(),cpus=server_cpus,pids=pinned))+'\n')
        cpu_label=f'-cpu{cpu_count}' if a.cpu_sweep else ''
        base=run_client(1,300,pool/f'warm-base{cpu_label}-n1',warming=True,strict=True)
        points=([1]+ns) if a.extra_n1 and cpu_count==cpu_counts[0] and 1 not in ns else ns
        for i,n in enumerate(points):
            if stop:break
            warm=base if i==0 and n==1 else run_client(n,300,pool/f'warm{cpu_label}-n{n}',warming=True,strict=(n==1))
            if a.only_warm:continue
            dest=raw/f'{a.tag}{cpu_label}-n{n}';dest.mkdir(parents=True,exist_ok=True);link_samples(dest)
            hashes={name:hashlib.sha256((here/name).read_bytes()).hexdigest() for name in ['smoke.py','trace.patch','serve_cap.sh','run_warm_matrix.py','gpu_contender.py']}
            metadata=dict(contender_duty_pct=a.contender_duty,hostname=os.uname().nodename,code_sha256=hashes,model=a.model,active_sessions=n,max_sessions=a.max_sessions,server_cpus=server_cpus,client_cpus=client_cpus,client_job_id=a.client_job_id,mps_pct=a.mps,trace=not a.no_trace,warmup=warm,base_warmup=base,pool=str(pool),seconds=a.seconds)
            (dest/'run.json').write_text(json.dumps(metadata,indent=2));(dest/'trial.json').write_text(json.dumps(metadata,indent=2))
            run_client(n,a.seconds,dest)
            if a.model=='nemotron' and not a.no_trace:
                for tool in ['validate_frames.py','frame_rates.py']:
                    with open(dest/tool.replace('.py','.log'),'w') as report:subprocess.run([sys.executable,str(here/tool),str(dest)],stdout=report,stderr=report)

finally:
    if not a.attach_run_dir:
        try:
            for pr in psutil.Process(launcher.pid).children(recursive=True):
                if 'StageEngineCore' in pr.name():pr.send_signal(signal.SIGUSR1)
            time.sleep(1)
        except psutil.NoSuchProcess:pass
        launcher.terminate()
        try:launcher.wait(timeout=60)
        except subprocess.TimeoutExpired:launcher.kill();launcher.wait()
        log.close()
