#!/usr/bin/env python3
"""Export compact evidence after allocation teardown; large tensors stay on cluster."""
import json,shutil,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=Path.home()/'fdb/capacity_runs/phase2/nemotron-bound';C=ROOT/'controls'
cleanup=json.loads((C/'allocation_cleanup.json').read_text());assert not cleanup['remaining_owned_jobs'] and cleanup['all_source_hashes_match'] and cleanup['new_module_removed']
subprocess.run([sys.executable,str(HERE/'analyze_perf.py'),str(ROOT)],check=True)
audit=[json.loads(line) for line in (C/'account-gpu-audit.jsonl').open()]
resource=dict(checks=len(audit),initial_account_gpu_count=cleanup['jobs']['account_gpus_before'],max_gpu_count=max([cleanup['jobs']['account_gpus_before']]+[r['gpu_count'] for r in audit]),first_audit_wall=audit[0]['wall'],last_audit_wall=audit[-1]['wall'],queue_after=cleanup['queue_after'],remaining_owned_jobs=cleanup['remaining_owned_jobs'],gpu_job=cleanup['jobs']['gpu_job'],client_job=cleanup['jobs']['client_job'],no_resubmission=cleanup['no_resubmission'],allocation_elapsed_s=cleanup['end_wall']-cleanup['jobs']['submitted_wall'])
(C/'resource_audit.json').write_text(json.dumps(resource,indent=2)+'\n')
mapping={
 ROOT/'perf_summary.json':'perf_summary.json',
 C/'allocation_cleanup.json':'allocation_cleanup.json',C/'resource_audit.json':'resource_audit.json',C/'cpu_isolation.json':'cpu_isolation.json',C/'job_config.json':'job_config.json',C/'decision.json':'control_decision.json',C/'scalar_control.json':'scalar_control.json',
 C/'offline/summary.json':'offline_summary.json',C/'offline/metadata.json':'offline_metadata.json',C/'offline_detail.json':'offline_detail.json',C/'offline-d4/summary.json':'offline_d4_summary.json',C/'offline-d4/metadata.json':'offline_d4_metadata.json',C/'offline-fp32/summary.json':'offline_fp32_summary.json',C/'offline-fp32/metadata.json':'offline_fp32_metadata.json',
 C/'semantic/summary.json':'semantic_summary.json',C/'semantic/transcripts.json':'semantic_transcripts.json',C/'semantic/negation_check.json':'semantic_negation_check.json',C/'semantic/committed_text_check.json':'semantic_committed_text.json',C/'semantic_capture_cleanup.json':'semantic_capture_cleanup.json',C/'asr_smoke.json':'asr_smoke.json',
}
for src,name in mapping.items():
 if src.exists():shutil.copyfile(src,HERE/name)
print('EXPORTED',[name for src,name in mapping.items() if src.exists()]);print('RESOURCE',resource)
