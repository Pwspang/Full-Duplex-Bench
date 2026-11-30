import csv,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.home()/'fdb'))
from capacity.loadgen.common import rows
root=Path.home()/'fdb/capacity_runs/phase2';cache={};records=[]
with (root/'haru-b3/runs.csv').open() as f:entries=list(csv.DictReader(f))
for entry in entries:
    dest=Path(entry['run_dir'])
    if not (dest/'run.json').exists():continue
    run=json.loads((dest/'run.json').read_text());pool=Path(run['server_pool'])
    if pool not in cache:
        samples=[]
        with (pool/'threads.jsonl').open() as f:
            for line in f:
                try:r=json.loads(line)
                except json.JSONDecodeError:continue
                samples.append((r['ts'],len(r.get('threads',[]))))
        cache[pool]=samples
    frames=rows(dest,'frames');sessions=rows(dest,'sessions');lo=min(int(x['t_sched']) for x in frames);hi=max(int(x['end']) for x in sessions)
    selected=[(ts,n) for ts,n in cache[pool] if lo<=ts<=hi];times=[ts for ts,n in selected];diff=np.diff(times)/1e6
    expected=set(run['server_cpus']);affinity_bad=0;host_count=0
    with (dest/'samplers/host.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            for process in r.get('processes',[]):host_count+=1;affinity_bad+=int(set(process['affinity'])!=expected)
    record=dict(run_dir=str(dest),server_cores=entry['server_cores'],contender_duty=entry['contender_duty'],samples=len(times),nonempty_samples=sum(n>0 for ts,n in selected),first_gap_ms=(times[0]-lo)/1e6 if times else None,last_gap_ms=(hi-times[-1])/1e6 if times else None,interval_p50_ms=float(np.percentile(diff,50)) if len(diff) else None,interval_p99_ms=float(np.percentile(diff,99)) if len(diff) else None,interval_max_ms=float(max(diff)) if len(diff) else None,host_process_affinity_observations=host_count,host_process_affinity_mismatches=affinity_bad)
    record['covered']=bool(times and record['first_gap_ms']<1000 and record['last_gap_ms']<1000 and record['nonempty_samples']==len(times) and affinity_bad==0)
    records.append(record)
with (root/'haru-b3/thread_coverage.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(records[0]) if records else []);writer.writeheader();writer.writerows(records)
print(json.dumps(dict(runs=len(records),covered=sum(r['covered'] for r in records),affinity_mismatches=sum(r['host_process_affinity_mismatches'] for r in records))))
