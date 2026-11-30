#!/usr/bin/env python3
"""Coordinator-authorized B1x diagnostics on the paused B1 server."""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
# Reuse only our runner's setup/helpers, without executing either lane main.
source=(here/'run_lane.py').read_text().split("\ntry:\n    if a.lane=='b12':")[0]
source=source.replace('ROOT/f"haru-{spec[\'block\'].lower()}"','ROOT/\'haru-b1\'')
source=source.replace("'--audio',spec['audio']","'--audio','fdb_clips' if spec['audio']=='phase1_looped' else spec['audio']")
namespace={'__file__':str(here/'run_lane.py'),'__name__':'haru_b1x_helpers'}
sys.argv=['run_lane.py','--lane','b12','--client-job','73954']
exec(compile(source,str(here/'run_lane.py'),'exec'),namespace)
root=namespace['ROOT'];pool=root/'haru-b1/server-c16-d0';namespace['pool']=pool
fields=namespace['fields']
def manifest(block,record):
    path=root/'haru-b1/runs.csv'
    with path.open('a',newline='') as f:
        w=namespace['csv'].DictWriter(f,fieldnames=fields);w.writerow({k:record.get(k,'') for k in fields})
namespace['manifest']=manifest
control=here/'control_lane.py';spy=namespace['SPY'];env=os.environ.copy();env['PORT']='8191';env['HARU_PHASE1_AUDIO']='0'
record=dict(started_wall=time.time(),node=os.uname().nodename,gpu=json.loads((pool/'gpu_capacity.json').read_text()),phase1_reference='node08 GPU 63d33329-85fa-bbd2-6be9-185c4267833a',requested_by='coordinator msg_4826dab3a078')
try:
    paused=json.loads((root/'haru-b12-paused.json').read_text());main=namespace['psutil'].Process(paused['pids'][0]);deadline=time.monotonic()+240
    while True:
        live=[]
        for p in main.children(recursive=True):
            try:
                if str(here/'client_entry.py') in p.cmdline() and p.status()!=namespace['psutil'].STATUS_ZOMBIE:live.append(p.pid)
            except namespace['psutil'].NoSuchProcess:pass
        if not live:break
        if time.monotonic()>deadline:raise TimeoutError(f'original B1 clients still live: {live}')
        time.sleep(1)
    time.sleep(3)
    for seed in [1,2]:
        env['HARU_PHASE1_AUDIO']='1'
        namespace['measure'](namespace['spec']('B1x',40,audio='phase1_looped',seed=seed),env)
    env['HARU_PHASE1_AUDIO']='0'
    warm=[str(spy),str(pool/'serving_snapshot/run_warm_matrix.py'),'--model','haru','--max-sessions','48','--ns','24,32,36','--cpus','16','--tag','b1x-lower-knee','--attach-run-dir',str(pool),'--only-warm','--client-job-id','73954','--client-job-cpus','64']
    with (root/'haru-b1/b1x-warm.log').open('w') as f:subprocess.run(warm,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1700)
    for n in [24,32,36]:
        for phase in ['aligned','random']:namespace['measure'](namespace['spec']('B1x',n,phase=phase),env)
    record['completed']=True
except BaseException:
    record['completed']=False;record['failure']=traceback.format_exc();print(record['failure'],flush=True)
finally:
    record['ended_wall']=time.time();(root/'haru-b1/b1x-diagnostics.json').write_text(json.dumps(record,indent=2)+'\n')
    subprocess.run([str(spy),str(control),'resume'],check=True)
