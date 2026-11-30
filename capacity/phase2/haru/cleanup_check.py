#!/usr/bin/env python3
"""Read-only final owned-process audit, executed in retained CPU allocation."""
import datetime,json,os,time,subprocess,argparse
from pathlib import Path
import psutil
parser=argparse.ArgumentParser();parser.add_argument('--gpu-jobs',default='73953,73955');parser.add_argument('--client-jobs',default='73954,73956');parser.add_argument('--output',default='haru-cleanup-processes.json');args=parser.parse_args()
jobs=set(args.gpu_jobs.split(','));client_jobs=set(args.client_jobs.split(','));records=[]
for proc in psutil.process_iter(['pid','uids','cmdline','name','status']):
    try:
        if proc.info['uids'].real!=os.getuid() or proc.pid==os.getpid():continue
        env=proc.environ();command=' '.join(proc.info['cmdline'] or [])
        owned=env.get('SLURM_JOB_ID') in jobs
        own_client='/capacity/phase2/haru/client_entry.py' in command and env.get('SLURM_JOB_ID') in jobs|client_jobs
        own_warm='smoke.py' in command and '/capacity_runs/phase2/haru-' in command and env.get('SLURM_JOB_ID') in jobs|client_jobs
        own_client_python=env.get('SLURM_JOB_ID') in client_jobs and 'python' in proc.info['name'].lower() and 'cleanup_check.py' not in command
        own_mps=any(f'/phase1/mps-{job}/' in env.get('CUDA_MPS_PIPE_DIRECTORY','') for job in jobs)
        if owned or own_client or own_warm or own_client_python or own_mps:records.append(dict(pid=proc.pid,name=proc.info['name'],status=proc.info['status'],command=command,slurm_job=env.get('SLURM_JOB_ID'),mps_pipe=env.get('CUDA_MPS_PIPE_DIRECTORY')))
    except (psutil.NoSuchProcess,psutil.AccessDenied,ProcessLookupError):pass
probes={}
for job in sorted(jobs):
    try:
        result=subprocess.run(['nvidia-cuda-mps-control'],input='get_server_list\n',env={**os.environ,'CUDA_MPS_PIPE_DIRECTORY':str(Path.home()/f'fdb/capacity_runs/phase1/mps-{job}/p')},capture_output=True,text=True,timeout=5)
        probes[job]=dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
    except Exception as error:probes[job]=dict(error=str(error))
record=dict(mps_control_probes=probes,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),ts=time.monotonic_ns(),hostname=os.uname().nodename,owned_gpu_jobs=sorted(jobs),remaining_owned_processes=records,count=len(records))
out=Path.home()/'fdb/capacity_runs/phase2'/args.output;out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
