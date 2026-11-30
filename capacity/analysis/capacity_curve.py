#!/usr/bin/env python3
"""Summarize a sweep of run directories and plot its measured capacity knee."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from capacity.loadgen.common import write_csv, json_write, rows
from capacity.analysis.summarize_run import summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sweep_dir')
    a=p.parse_args(); root=Path(a.sweep_dir)
    records=[]
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not (path/'run.json').exists():
            continue
        run=json.loads((path/'run.json').read_text())
        summary=json.loads((path/'summary.json').read_text()) if (path/'summary.json').exists() else summarize(path)
        pooled=summary['pooled']; steps=[]
        for row in rows(path,'timeline'):
            steps.extend(float(v) for k,v in row.items() if k.startswith('step_p50_ms_') and v)
        records.append({'run':path.name,'sessions':run['sessions'],'lag_p99_ms':pooled['lag_p99_ms'],
                        'miss_rate_160':pooled['miss_rate_160'],'stalls_per_minute_160':pooled['stalls_per_minute_160'],
                        'lag_slope_ms_per_s':pooled['max_session_lag_slope_ms_per_s'],
                        'step_p50_ms':float(np.median(steps)) if steps else None,
                        'valid_for_capacity':summary['valid_for_capacity'],'passes_capacity':summary['passes_capacity']})
    if not records:
        p.error('no runs found')
    records.sort(key=lambda r:(r['sessions'],r['run']))
    capacity=max((r['sessions'] for r in records if r['passes_capacity']),default=None)
    write_csv(root/'capacity_curve.csv',records)
    json_write(root/'capacity.json',{'capacity':capacity,'criterion':'D160 <1%; B160 <1 stall/session-minute; maximum session lag slope <1 ms/s; client p99 <=2 ms; exact mapping; no session errors',
                                     'observed_only':True,'runs':len(records)})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,key,label,threshold in zip(axes.flat,
        ['lag_p99_ms','miss_rate_160','stalls_per_minute_160','step_p50_ms'],
        ['Lag p99 (ms)','Deadline miss rate (D=160 ms)','Stalls / session minute (B=160 ms)','Median of 1 s step medians (ms)'],
        [None,.01,1,80]):
        ax.plot([r['sessions'] for r in records],[r[key] for r in records],'o-')
        invalid=[r for r in records if not r['valid_for_capacity'] and r[key] is not None]
        ax.scatter([r['sessions'] for r in invalid],[r[key] for r in invalid],marker='x',color='red',label='Invalid client/mapping')
        if threshold is not None: ax.axhline(threshold,color='gray',linestyle='--')
        ax.set(xlabel='Sessions',ylabel=label); ax.grid(alpha=.25)
    fig.suptitle(f'Measured capacity: {capacity if capacity is not None else "not established"} sessions')
    fig.savefig(root/'capacity_curve.png',dpi=160); plt.close(fig)
    print(json.dumps({'capacity':capacity,'runs':len(records)}))

if __name__=='__main__': main()
