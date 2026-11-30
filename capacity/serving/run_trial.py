#!/usr/bin/env python3
"""Same-node phase-1 driver: own one launcher, wait ready, run smoke, always teardown."""
import argparse,json,os,subprocess,sys,time,urllib.request,signal
import psutil
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--model',default='nemotron');p.add_argument('--n',type=int,default=2);p.add_argument('--cpus',type=int,default=16);p.add_argument('--mps',type=int,default=100);p.add_argument('--no-trace',action='store_true');p.add_argument('--seconds',type=float,default=60);p.add_argument('--tag',required=True); a=p.parse_args()
here=Path(__file__).resolve().parent; root=Path.home()/'fdb/capacity_runs/phase1'; run=root/a.tag;run.mkdir(parents=True,exist_ok=True)
cpus=sorted(os.sched_getaffinity(0)); server=cpus[:a.cpus];client=cpus[16:]; assert client and set(client).isdisjoint(server)
env=os.environ.copy(); env.update(MODEL=a.model,MAX_SESSIONS=str(a.n),SERVER_CPUS=','.join(map(str,server)),MPS_PCT=str(a.mps),RUN_DIR=str(run))
env['CAP_BENCH_DIR']=str(run/'bench')
if not a.no_trace:env['CAP_TRACE_DIR']=str(run/'trace')
else:env.pop('CAP_TRACE_DIR',None)
(run/'trial.json').write_text(json.dumps(dict(args=vars(a),server_cpus=server,client_cpus=client,ts=time.monotonic_ns(),wall_ns=time.time_ns()),indent=2))
with open(run/'launcher.log','w') as log:
    launcher=subprocess.Popen(['bash',str(here/'serve_cap.sh')],env=env,stdout=log,stderr=log)
    try:
        for i in range(1200):
            if launcher.poll() is not None: raise RuntimeError(f'launcher exited {launcher.returncode}')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8091/health',timeout=.5) as r:
                    if r.status==200:break
            except Exception:pass
            time.sleep(1)
        else:raise TimeoutError('server not healthy after 1200 seconds')
        with open(run/'smoke.log','w') as sl:
            subprocess.run(['taskset','-c',','.join(map(str,client)),sys.executable,str(here/'smoke.py'),'--model',a.model,'--n',str(a.n),'--seconds',str(a.seconds),'--wav',str(root/'input.wav'),'--out',str(run/'client')],env=env,stdout=sl,stderr=sl,timeout=a.seconds+400,check=True)
    except Exception as e:
        (run/'failure.txt').write_text(repr(e));print(a.tag,repr(e),flush=True)
    finally:
        try:
            for pr in psutil.Process(launcher.pid).children(recursive=True):
                if 'StageEngineCore' in pr.name(): os.kill(pr.pid,signal.SIGUSR1)
            time.sleep(1)
        except psutil.NoSuchProcess: pass
        launcher.terminate()
        try:launcher.wait(timeout=60)
        except subprocess.TimeoutExpired:launcher.kill();launcher.wait()
print(a.tag,'finished',flush=True)
