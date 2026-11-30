#!/usr/bin/env python3
"""Additional 10–60 s view for audio diagnostics, preserving primary summaries."""
import csv,json,subprocess
from pathlib import Path
root=Path.home()/'fdb/capacity_runs/phase2';py=Path.home()/'fdb/omni-venv/bin/python';analysis=Path.home()/'fdb/capacity/analysis/summarize_run.py'
with (root/'haru-b1/runs.csv').open() as f:entries=list(csv.DictReader(f))
for entry in entries:
    if entry['block']!='B1x' or entry['audio']!='phase1_looped':continue
    dest=Path(entry['run_dir']);window=dest/'window_10_60'
    if not (dest/'summary.json').exists() or (window/'summary.json').exists():continue
    window.mkdir(exist_ok=True)
    for name in ['run.json','client_health.json','frames.csv.gz','outputs.csv.gz','sessions.csv.gz']:
        target=window/name
        if not target.exists():target.symlink_to(dest/name)
    with (window/'analysis.log').open('w') as f:subprocess.run([str(py),str(analysis),str(window),'--server-trace',str(dest/'server_trace'),'--samplers',str(dest/'samplers'),'--steady-end','60'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240)
    (dest/'compact_metrics.json').unlink(missing_ok=True)
    print(window,flush=True)
