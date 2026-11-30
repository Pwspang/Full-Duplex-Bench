#!/usr/bin/env python3
"""Read-only audit restricted to these experiment paths and recorded job IDs."""
import os,json,time,psutil
from pathlib import Path
raw=Path.home()/'fdb/capacity_runs/phase2';ours=[]
for p in psutil.process_iter(['pid','uids','name','status','cmdline']):
    try:
        if p.info['uids'].real!=os.getuid() or p.pid==os.getpid() or p.info['status']==psutil.STATUS_ZOMBIE:continue
        cmd=' '.join(p.info['cmdline']);env=p.environ();run=env.get('RUN_DIR','');pipe=env.get('CUDA_MPS_PIPE_DIRECTORY','')
        match=any(run.startswith(str(raw/f'nemotron-b{b}')) for b in [1,2,3,4]) or any(f'mps-{j}/' in pipe for j in ['73957','73958']) or any(f'/capacity/phase2/nemotron/{n}' in cmd for n in ['runner.py','profile_child.py','client_wrapper.py','threads.py','correct_latejoin.py'])
        if match:ours.append(dict(pid=p.pid,name=p.info['name'],status=p.info['status'],command=cmd,run_dir=run,mps_pipe=pipe))
    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
record=dict(utc_wall_ns=time.time_ns(),node=os.uname().nodename,owned_gpu_jobs=[73957,73958],owned_cpu_jobs=[73959,73960],remaining_owned_processes=ours,remaining_count=len(ours))
(raw/'nemotron-cleanup-audit.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))
