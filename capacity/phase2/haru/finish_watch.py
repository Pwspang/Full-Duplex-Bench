#!/usr/bin/env python3
"""Release recorded owned allocations only after lane cleanup marker exists."""
import json,os,subprocess,time
from pathlib import Path
root=Path.home()/'fdb/capacity_runs/phase2';pending={'b12':[73953,73954],'b3':[73955,73956]}
os.environ['PATH']='/cm/local/apps/slurm/24.11/bin:'+os.environ['PATH'];os.environ['SLURM_CONF']='/cm/shared/apps/slurm/etc/slurm/slurm.conf'
while pending:
    for lane,jobs in list(pending.items()):
        marker=root/f'haru-{lane}-finished.json'
        if marker.exists():
            record=json.loads(marker.read_text());assert int(record['job'])==jobs[0]
            result=subprocess.run(['scancel',str(jobs[0])],capture_output=True,text=True)
            (root/f'haru-{lane}-release.json').write_text(json.dumps(dict(wall=time.time(),jobs=[jobs[0]],held_cpu_job=jobs[1],returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)))
            if result.returncode==0:del pending[lane]
    if pending:time.sleep(30)
