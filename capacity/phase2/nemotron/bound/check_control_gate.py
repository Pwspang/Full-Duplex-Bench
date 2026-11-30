#!/usr/bin/env python3
"""Enforce the coordinator's measured-noise gate (msg_9ff676538e6b)."""
import json,time
from pathlib import Path
root=Path.home()/'fdb/capacity_runs/phase2/nemotron-bound/controls'
scalar=json.loads((root/'scalar_control.json').read_text())
full=json.loads((root/'offline-fp32/summary.json').read_text())
complete=json.loads((root/'offline-fp32/complete.json').read_text())['complete']
assert complete and set(full)=={'aligned','heterogeneous'}
assert scalar['valid'] and scalar['mismatches']>0
checks={}
for regime,v in full.items():
 b=v['comparisons']['batch'];bins=v['bins'];early=bins[0]['comparisons']['batch']['mean_rms'];late=bins[-1]['comparisons']['batch']['mean_rms']
 # An unchanged FP32 roundoff floor is harmless; reject accumulating errors.
 checks[regime]=dict(min_cosine=b['min_cosine'],max_abs=b['max_abs'],early_mean_rms=early,late_mean_rms=late,cosine_pass=b['min_cosine']>=.99999,no_growth=late<=max(early*1.2,1e-7))
rows=[json.loads(line) for line in (root/'offline-d4/metrics.jsonl').open()]
aligned=[r for r in rows if r['regime']=='aligned']
exact=len(aligned)==1500 and all(r['batch_vs_duplicate']['exact'] for r in aligned)
result=dict(performance_allowed=exact and all(c['cosine_pass'] and c['no_growth'] for c in checks.values()),coordinator_approval_message='msg_9ff676538e6b',revised_gate='measured BF16 duplicate-batch-four reference, scalar control, full FP32 cosine >=0.99999 and no growth',scalar_control_mismatches=scalar['mismatches'],same_shape_aligned_bit_exact=exact,fp32=checks,wall=time.time())
(root/'decision.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));assert result['performance_allowed'],result
