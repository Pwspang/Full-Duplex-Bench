#!/usr/bin/env python3
"""Final accounting after complete data validation and compute-node cleanup audit."""
import csv,datetime,getpass,json,os,subprocess,time
from pathlib import Path
import psutil
root=Path.home()/'fdb/capacity_runs/phase2';here=Path(__file__).resolve().parent
os.environ['PATH']='/cm/local/apps/slurm/24.11/bin:'+os.environ['PATH'];os.environ['SLURM_CONF']='/cm/shared/apps/slurm/etc/slurm/slurm.conf'
matrix=json.loads((root/'haru-matrix-validation.json').read_text());cleanup=json.loads((root/'haru-cleanup-processes.json').read_text());assert matrix['complete'] and cleanup['count']==0
for job in ['73953','73955']:assert 'Cannot find MPS control daemon' in cleanup['mps_control_probes'][job].get('stderr','')
for lane in ['b12','b3']:assert not json.loads((root/f'haru-{lane}-finished.json').read_text())['stopped']
assert json.loads((root/'haru-b1/b1x-diagnostics.json').read_text())['completed']
active=[];controller_paths={str(here/name) for name in ['run_lane.py','run_b1x.py','finish_watch.py','collect_metrics.py','control_lane.py','thread_sample.py']}
for process in psutil.process_iter(['pid','uids','cmdline','status']):
    try:
        if process.pid!=os.getpid() and process.info['uids'].real==os.getuid() and process.info['status']!=psutil.STATUS_ZOMBIE and controller_paths.intersection(process.info['cmdline'] or []):active.append(dict(pid=process.pid,command=process.info['cmdline']))
    except psutil.NoSuchProcess:pass
assert not active,active
subprocess.run(['scancel','73954','73956'],check=True,capture_output=True,text=True)
jobs=['73953','73954','73955','73956'];accounting={}
for attempt in range(30):
    running=subprocess.check_output(['squeue','-h','-u',getpass.getuser(),'-o','%i'],text=True).split()
    raw=subprocess.check_output(['sacct','-j',','.join(jobs),'--format=JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End','--parsable2','--noheader'],text=True)
    (root/'haru-sacct.txt').write_text(raw)
    for line in raw.splitlines():
        values=line.split('|')
        if values[0] in jobs:accounting[values[0]]=dict(state=values[1],elapsed_s=int(values[2]),allocated_tres=values[3],start=values[4],end=values[5])
    if not set(jobs)&set(running) and len(accounting)==4 and all(v['state'].startswith('CANCELLED') for v in accounting.values()):break
    time.sleep(2)
else:raise RuntimeError(f'owned job accounting not settled: {accounting}')
for job in ['73953','73955']:assert 'gres/gpu=1' in accounting[job]['allocated_tres']
for job in ['73954','73956']:assert 'gres/gpu' not in accounting[job]['allocated_tres']
with (root/'haru-b3/thread_coverage.csv').open() as f:thread_rows=list(csv.DictReader(f))
assert len(thread_rows)==21 and all(r['covered']=='True' for r in thread_rows)
report=dict(completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=accounting,gpu_hours_by_job={job:accounting[job]['elapsed_s']/3600 for job in ['73953','73955']},gpu_hours_total=sum(accounting[job]['elapsed_s']/3600 for job in ['73953','73955']),matrix=matrix,remaining_owned_processes=cleanup['count'],mps_control_probes=cleanup['mps_control_probes'],active_login_controllers=active,thread_runs_covered=len(thread_rows),thread_interval_p50_range_ms=[min(float(r['interval_p50_ms']) for r in thread_rows),max(float(r['interval_p50_ms']) for r in thread_rows)],thread_worst_p99_ms=max(float(r['interval_p99_ms']) for r in thread_rows),thread_worst_gap_ms=max(float(r['interval_max_ms']) for r in thread_rows),all_owned_allocations_cancelled=True)
(root/'haru-final-accounting.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
