#!/usr/bin/env python3
"""Check completed measurement coverage, numerical gates and teardown evidence."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text())
a=read('scalar_control.json');d=read('control_decision.json');m=read('perf_summary.json');s=read('semantic_summary.json');c=read('allocation_cleanup.json');masks=read('cpu_isolation.json');jobs=read('job_config.json');audit=read('resource_audit.json')
checks={}
checks['scalar_control_complete']=a['valid'] and a['complete'] and a['compared']==1700 and a['mismatches']>0
checks['approved_numerical_gate']=d['performance_allowed'] and d['same_shape_aligned_bit_exact'] and set(d['fp32'])=={'aligned','heterogeneous'} and all(v['min_cosine']>=.99999 and v['no_growth'] for v in d['fp32'].values())
checks['patched_actual_rows_1_to_8']=all(m['phases']['patched'].get(str(n),{}).get('wall_ms',{}).get('n',0)>=30 for n in range(1,9))
checks['matched_120s_capacity_complete']=all(any(v['role']==role and v['N']==n and v['phase']=='random' and v['seed']==1 and v['valid'] and v['duration']==120 for v in m['capacity']) for role in ['baseline','patched'] for n in [3,4,5])
checks['matched_input_schedules']=all(any(v['N']==n and v['phase']=='random' and v['seed']==1 and v['input_identical'] for v in m['paired_input_checks']) for n in [3,4,5]) and all(v['input_identical'] for v in m['paired_input_checks'])
keys=['scalar1_vs_scalar2','scalar1_vs_batched','scalar2_vs_batched']
checks['semantic_controls_complete']=s['inputs_identical'] and s['session_ceiling_all']==5 and all(len(s['comparisons'][k]['by_session'])==4 and s['comparisons'][k]['reference_words']>0 for k in keys) and all(v['compared']==1700 for v in s['token_variation'].values())
checks['physical_cpu_isolation']=masks['physical_isolation'] and not masks['overlap'] and len(masks['server_physical'])==16 and len(masks['client_physical'])==8
checks['one_gpu_three_hour_allocation']=jobs['gpu']['TimeLimit']=='03:00:00' and jobs['gpu']['Partition']=='4RTXq' and jobs['gpu']['TresPerNode']=='gres/gpu:1' and 'gres/gpu' not in jobs['client']['AllocTRES'] and c['no_resubmission']
checks['account_gpu_limit']=audit['max_gpu_count']<=3
checks['owned_jobs_cancelled']=not c['remaining_owned_jobs']
checks['sources_restored']=c['all_source_hashes_match'] and c['new_module_removed']
checks['driver_completed_without_failure']='failure' not in c and 'semantic_check.py' in c
out=dict(passed=all(checks.values()),checks=checks,patched_phase_counts={str(n):m['phases']['patched'][str(n)]['wall_ms']['n'] for n in range(1,9)},capacity_points=len(m['capacity']),allocation_elapsed_s=c['end_wall']-c['jobs']['submitted_wall'])
(HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2));assert out['passed'],checks
