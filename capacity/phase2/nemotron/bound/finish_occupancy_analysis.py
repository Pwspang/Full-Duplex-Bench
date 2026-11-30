"""Finish owned CPU reductions after collection; no allocations or GPU access."""
import json,os,subprocess,time,traceback
from pathlib import Path
import psutil
B=Path.home()/'fdb';H=B/'capacity/phase2/nemotron/bound';R=B/'capacity_runs/phase2/nemotron-bound/occupancy12';PY=B/'omni-venv/bin/python';result=dict(start=time.time())
try:
 for p in psutil.process_iter(['pid','cmdline']):
  if p.pid!=os.getpid() and any(str(H/'analyze_occupancy.py')==s for s in p.info['cmdline'] or []):
   print('WAIT',p.pid,flush=True)
   try:p.wait(timeout=1200)
   except psutil.NoSuchProcess:pass
 subprocess.run([str(PY),str(H/'analyze_occupancy.py'),str(R)],check=True)
 subprocess.run([str(PY),str(H/'enrich_occupancy.py'),str(R)],check=True)
 d=json.loads((R/'occupancy_summary.json').read_text());assert set(d)=={'patched-n8','patched-n10','scalar-n4'}
 for c in d.values():
  assert c['clock_alignment_validated_by_host_markers'] and c['min_session_age_s_at_common_window']>15
  assert all(x['violations_over_0_1ms']==0 for x in c['causal_clock_validation'].values())
  assert c['causal_clock_validation']['0->1']['matched_frames']>0
  for s in c['stages'].values():assert s['productive_steps']==s['timer_steps'] and s['unmapped_kernels']==0
 result['passed']=True
except Exception:result.update(passed=False,failure=traceback.format_exc());print(result['failure'],flush=True)
finally:
 result['end']=time.time();(R/'analysis_verification.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
