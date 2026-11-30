#!/usr/bin/env python3
"""One CPU allocation: rate-limited manifest refresh, cached features, analysis.

Use --final only after both runner reports declare completion. This driver
never requests resources; launch it inside a CPU-only srun allocation.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import os
import platform
import socket
import json
from pathlib import Path
import subprocess
import sys
import time
from features import records


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--final',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent;now=time.time();stamp=args.out/'.last_manifest_poll.json'
    previous=json.loads(stamp.read_text()) if stamp.exists() else {}
    refresh=now-float(previous.get('wall_s',0))>=900
    if args.final and not refresh:raise SystemExit('Final refresh must wait until 15 minutes after the last manifest poll.')
    hashes={name:hashlib.sha256((here/name).read_bytes()).hexdigest() for name in ('features.py','analyze.py','forecast.py','run_snapshot.py')}
    if refresh:
        stamp.write_text(json.dumps(dict(wall_s=now,utc=datetime.now(timezone.utc).isoformat()))+'\n')
        subprocess.run([sys.executable,str(here/'features.py'),'--reuse','--root',str(args.root),'--out',str(args.out)],check=True)
    else:
        old=json.loads((args.out/'SNAPSHOT.json').read_text()) if (args.out/'SNAPSHOT.json').exists() else {}
        hashes['features.py']=old.get('source_sha256',{}).get('features.py',hashes['features.py'])
        print('Reusing existing features; manifest polling is limited to once per 15 minutes.',flush=True)
    cmd=[sys.executable,str(here/'analyze.py'),'--data',str(args.out),'--out',str(args.out)]
    if args.final:cmd.append('--final')
    subprocess.run(cmd,check=True)
    inventory=list(records(args.out/'inventory.csv'));included=[r for r in inventory if r.get('included')=='1']
    payload=dict(status='final' if args.final else 'partial',generated_utc=datetime.now(timezone.utc).isoformat(),
        last_manifest_poll=json.loads(stamp.read_text()),raw_root=str(args.root),runs_discovered=len(inventory),runs_included=len(included),
        included_by_model_block=dict(Counter(f"{r['model']}/{r['block']}" for r in included)),
        feature_windows=sum(1 for _ in records(args.out/'features.csv.gz')),sessions=sum(1 for _ in records(args.out/'sessions.csv.gz')),
        source_sha256=hashes,features_reused=not refresh,raw_transfer=False,
        analysis_environment=dict(python=platform.python_version(),numpy=importlib.metadata.version('numpy'),scipy=importlib.metadata.version('scipy'),
            hostname=socket.gethostname(),slurm_job_id=os.environ.get('SLURM_JOB_ID'),allocated_cpus=os.environ.get('SLURM_CPUS_PER_TASK'),
            slurm_job_gpus=os.environ.get('SLURM_JOB_GPUS'),cpu_affinity=sorted(os.sched_getaffinity(0))),nested_calibration='outer leave-one-run-out; inner leave-one-run-out thresholds',
        uncertainty='1000 paired whole-run bootstrap draws conditional on fitted out-of-fold predictions')
    (args.out/'SNAPSHOT.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload),flush=True)

if __name__=='__main__':main()
