#!/usr/bin/env python3
"""Fallback for Yama: py-spy is ancestor of its instrumented server tree."""
import os,sys,json,time,signal,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
profile_tag=sys.argv[2] if len(sys.argv)>2 else 'profile-child-pyspy'
sys.argv=[str(here/'runner.py'),'b34',sys.argv[1]]
namespace={'__file__':str(here/'runner.py'),'__name__':'child_profile_helpers'}
exec(compile((here/'runner.py').read_text().split('\ntry:\n    if STREAM')[0],str(here/'runner.py'),'exec'),namespace)
os.environ['CAP_VENV']=str(here/'profile_proxy')
os.environ['CAP_PROFILE_RATE']='49' if profile_tag=='profile-child-python' else '10'
os.environ['CAP_PROFILE_NATIVE']='0' if profile_tag=='profile-child-python' else '1'
def budget_alarm(*a):raise TimeoutError('child profiling reached 30 minute cap')
signal.signal(signal.SIGALRM,budget_alarm)
block_start=json.loads((namespace['RAW']/'nemotron-b4/servers/profile-cpu16-duty0/orchestration.json').read_text())['start_wall']
signal.alarm(max(1,min(1800,int(block_start+2700-time.time()-60))))
RAW=namespace['RAW'];beg=time.monotonic_ns();dest=RAW/'nemotron-b4';dest.mkdir(exist_ok=True);points=[];api_pid=None;profile_children=[]
try:
    env=namespace['start_server'](4,profile_tag,16,0,4)
    import psutil,subprocess
    profile_children=[(pr.pid,pr.create_time()) for pr in psutil.Process(int((namespace['pool']/'server.pid').read_text())).children(recursive=True)]
    for pr in psutil.Process(int((namespace['pool']/'server.pid').read_text())).children(recursive=True):
        if 'vllm_omni.entrypoints.cli.main' in ' '.join(pr.cmdline()):api_pid=pr.pid;break
    namespace['warm'](env,[1,4],4,16)
    for n in [1,4]:
        point=namespace['measured'](4,env,dict(N=n,cores=16,duty=0,duration=60),f'{profile_tag}-n{n}')
        points.append(dict(N=n,run_dir=str(point)))
        if point:
            meta=json.loads((point/'run.json').read_text());meta['api_pid']=api_pid;namespace['dump'](point/'run.json',meta)
            subprocess.run([str(namespace['PY']),str(here/'metrics.py'),str(point)],check=True)

    pool=namespace['pool'];pid=int((pool/'server.pid').read_text());os.kill(pid,signal.SIGINT)
    for _ in range(60):
        try:
            pr=psutil.Process(pid)
            if not pr.is_running() or pr.status()==psutil.STATUS_ZOMBIE:break
        except psutil.NoSuchProcess:break
        time.sleep(1)
    else:raise TimeoutError('py-spy did not finish saving within 60 seconds')
except Exception:
    (dest/(profile_tag+'-error.txt')).write_text(traceback.format_exc())
finally:
    # The recording parent can exit before the server, so retain exact descendant identities.
    if api_pid:
        namespace['subprocess'].run([str(namespace['PY']),str(namespace['SERVE']/'stop_tree.py'),str(api_pid)],check=False)
    for pid,created in reversed(profile_children):
        try:
            pr=namespace['psutil'].Process(pid)
            if pr.create_time()==created:
                pr.terminate()
                try:pr.wait(timeout=5)
                except namespace['psutil'].TimeoutExpired:pr.kill()
        except namespace['psutil'].NoSuchProcess:pass
    namespace['stop_server']()
    namespace['dump'](dest/(profile_tag+'-metadata.json'),dict(start_monotonic_ns=beg,end_monotonic_ns=time.monotonic_ns(),points=points,owned_servers=namespace['owned']))
