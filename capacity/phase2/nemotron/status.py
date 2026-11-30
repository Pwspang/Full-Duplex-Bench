#!/usr/bin/env python3
import csv,json
from pathlib import Path
raw=Path.home()/'fdb/capacity_runs/phase2'
for b in [1,2,3,4]:
    p=raw/f'nemotron-b{b}/runs.csv'
    if not p.exists():continue
    rr=list(csv.DictReader(p.open()));invalid=[r for r in rr if r['valid']!='1']
    print(f'B{b}: {len(rr)} attempts, {len(invalid)} invalid')
    for r in rr[-1:]:
        p=Path(r['run_dir'])/'phase2_metrics.json'
        if not p.exists():print(Path(r['run_dir']).name,r['note']);continue
        m=json.loads(p.read_text());d=m['processing'];s=m['stages']['0'];print(Path(r['run_dir']).name,'pass',d['strict_pass_calls'],'observed',d['observed_threshold_pass_calls'],'miss%',round(d['D160_miss_percent'],3),'slope',round(d['slope_min'],3),round(d['slope_max'],3),'step',round(s['step_p50_ms'],2),'rows',s['rows_p50'],'late',round(m['validity']['residual_lateness_p99_ms'],3))
