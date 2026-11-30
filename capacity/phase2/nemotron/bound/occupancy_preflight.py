"""CPU-only path/import preflight, before submitting the replacement allocation."""
import hashlib,json,os,subprocess,time,traceback
from pathlib import Path
B=Path.home()/'fdb';H=B/'capacity/phase2/nemotron/bound';R=B/'capacity_runs/phase2/nemotron-bound/occupancy12';C=B/'vllm-omni-cap';PY=B/'omni-venv/bin/python'
R.mkdir(exist_ok=True);out=dict(passed=False,start_wall=time.time())
try:
 deploy=(C/'capacity/serving/deploy/nemotron_duplex_12.yaml').resolve(strict=True)
 assert deploy.is_file();out['deploy']=str(deploy)
 subprocess.run([str(PY),str(H/'occupancy_setup.py')],check=True)
 modules=['vllm_omni.cap_bound','vllm_omni.engine.stage_engine_core_proc','vllm_omni.worker_v2.omni_model_runner','vllm_omni.worker_v2.model_states.omni_model_state','vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_thinker','vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_talker']
 env=os.environ.copy();env.update(PYTHONPATH=str(C),CAP_PROF_DIR=str(R/'preflight-prof'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
 code='import importlib; modules='+repr(modules)+'\nfor m in modules:\n importlib.import_module(m);print("IMPORTED",m,flush=True)'
 with (R/'imports.log').open('w') as f:r=subprocess.run([str(PY),'-c',code],env=env,stdout=f,stderr=f,timeout=240)
 assert r.returncode==0,'patched imports failed; inspect imports.log'
 out.update(passed=True,modules=modules,patched_hashes={p:hashlib.sha256((C/p).read_bytes()).hexdigest() for p in json.loads((R/'original_hashes.json').read_text())})
except Exception:
 out['failure']=traceback.format_exc()
 import shutil
 if (R/'original_hashes.json').exists():
  for p in json.loads((R/'original_hashes.json').read_text()):shutil.copyfile(R/'originals'/p,C/p)
  (C/'vllm_omni/cap_bound.py').unlink(missing_ok=True)
finally:
 out['end_wall']=time.time();(R/'preflight.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if not out['passed']:raise SystemExit(1)
