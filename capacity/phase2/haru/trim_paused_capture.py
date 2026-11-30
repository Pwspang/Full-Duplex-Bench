#!/usr/bin/env python3
"""Remove observations accumulated while controller was paused; keep pool originals."""
import csv,json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.home()/'fdb'))
from capacity.loadgen.common import rows
root=Path.home()/'fdb/capacity_runs/phase2/haru-b1'
with (root/'runs.csv').open() as f:entries=list(csv.DictReader(f))
for entry in entries:
    if entry['block']!='B1' or entry['N']!='44' or entry['phase']!='aligned' or entry['jitter']!='none':continue
    dest=Path(entry['run_dir']);sessions=rows(dest,'sessions')
    if not sessions or (dest/'trace_capture_trim.json').exists():continue
    hi=max(int(s['end']) for s in sessions)+1_000_000_000;removed={}
    paths=list((dest/'server_trace').glob('*.jsonl'))+list((dest/'samplers').glob('*.jsonl'))
    for path in paths:
        temporary=path.with_suffix('.trimmed');count=0
        with path.open() as fi,temporary.open('w') as fo:
            for line in fi:
                r=json.loads(line)
                if r.get('t0',r.get('ts',0))<=hi:fo.write(line)
                else:count+=1
        if count:temporary.replace(path);removed[str(path.relative_to(dest))]=count
        else:temporary.unlink()
    (dest/'trace_capture_trim.json').write_text(json.dumps(dict(capture_end_ns=hi,removed_records=removed,reason='bounded to original client observation after coordinator decision pause; complete pool traces preserved'),indent=2)+'\n')
    print(dest.name,removed)
