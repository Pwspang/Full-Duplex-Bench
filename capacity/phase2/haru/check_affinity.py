#!/usr/bin/env python3
"""Read-only snapshot of owned B3 server threads and expected physical masks."""
import json,os,time
from pathlib import Path
import psutil
root=Path.home()/'fdb/capacity_runs/phase2/haru-b3'
for pool in root.glob('server-c*-d*'):
    if not (pool/'server.pid').exists() or not (pool/'settings.json').exists():continue
    settings=json.loads((pool/'settings.json').read_text());expected=set(settings['server_cpus']);records=[]
    try:
        proc=psutil.Process(int((pool/'server.pid').read_text()));assert str(pool) in ' '.join(proc.cmdline()) or 'vllm_omni.entrypoints.cli.main' in ' '.join(proc.cmdline())
        for pr in [proc]+proc.children(recursive=True):
            try:
                for thread in pr.threads():
                    try:records.append(dict(pid=pr.pid,tid=thread.id,cpus=sorted(os.sched_getaffinity(thread.id))))
                    except ProcessLookupError:pass
            except psutil.NoSuchProcess:pass
    except (psutil.NoSuchProcess,AssertionError):continue
    record=dict(ts=time.monotonic_ns(),expected_cpus=sorted(expected),threads=records,mismatched_threads=sum(set(r['cpus'])!=expected for r in records))
    with (pool/'affinity_checks.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    print(pool.name,'threads',len(records),'mismatched',record['mismatched_threads'])
