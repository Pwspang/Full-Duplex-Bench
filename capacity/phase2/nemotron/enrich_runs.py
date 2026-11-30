#!/usr/bin/env python3
"""Make server configuration metadata self-contained and refresh compact metrics."""
import csv,json,hashlib,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;raw=Path.home()/'fdb/capacity_runs/phase2';base=Path.home()/'fdb/vllm-omni-cap';seen=set()
model_files=['vllm_omni/engine/stage_engine_core_proc.py','vllm_omni/cap_trace.py','vllm_omni/worker_v2/omni_model_runner.py','vllm_omni/worker_v2/model_states/omni_model_state.py','vllm_omni/model_executor/models/nemotron_voicechat/nemotron_voicechat_thinker.py']
model_hashes={p:hashlib.sha256((base/p).read_bytes()).hexdigest() for p in model_files}
for b in [1,2,3,4]:
    manifest=raw/f'nemotron-b{b}/runs.csv'
    if not manifest.exists():continue
    for row in csv.DictReader(manifest.open()):
        path=Path(row['run_dir'])
        if path in seen or not (path/'run.json').exists():continue
        seen.add(path);r=json.loads((path/'run.json').read_text())
        if 'server_pool' not in r:
            if path.name=='profile-child-pyspy-r10-n1':
                r.update(server_pool=str(raw/'nemotron-b4/servers/profile-child-pyspy-r10'),phase2_factors=dict(N=1,cores=16,duty=0,duration=60),profiling_aborted=True)
            else:continue
        if path.name in ['age-latejoin','age-latejoin-retry']:
            r.setdefault('phase2_late_join',{})['schedule_adapter_sha256']=hashlib.sha256((here/'client_wrapper.before_transport_fix.py').read_bytes()).hexdigest()
            r['late_join_transport_fault']='Fourth WebSocket opened five minutes before session.update; snapshot hash records code actually loaded before the fix'
        pool=Path(r['server_pool']);config=json.loads((pool/'orchestration.json').read_text());gpu=json.loads((pool/'gpu_capacity.json').read_text())
        r.update(max_sessions=int(config['env']['MAX_SESSIONS']),mps_pct=100,contender_duty_pct=r['phase2_factors']['duty'],contender_cpu=config['contender_cpu'],gpu_uuid=gpu['uuid'],hostname='node07',model_source_sha256=model_hashes)
        r['warmup_logs']=[str(p) for p in sorted(pool.glob('warm-*.log'))]
        snapshot=pool/'serving_snapshot';r['serving_code_sha256']={p:hashlib.sha256((snapshot/p).read_bytes()).hexdigest() for p in ['serve_cap.sh','run_warm_matrix.py','gpu_contender.py','smoke.py','sample.py','trace.patch']}
        (path/'run.json').write_text(json.dumps(r,indent=2)+'\n')
        if (path/'summary.json').exists() and (path/'validity.json').exists():subprocess.run([sys.executable,str(here/'metrics.py'),str(path)],check=True)
print('enriched',len(seen),'unique run directories')
