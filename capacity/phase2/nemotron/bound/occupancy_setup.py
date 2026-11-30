"""Apply the reviewed patches and reversible all-stage markers to the cap copy."""
import difflib,hashlib,json,shutil,subprocess
from pathlib import Path
B=Path.home()/'fdb';H=B/'capacity/phase2/nemotron/bound';C=B/'vllm-omni-cap';R=B/'capacity_runs/phase2/nemotron-bound/occupancy12';O=R/'originals';O.mkdir(exist_ok=True)
paths={}
for m in ['patch_manifest.json','counterfactual_manifest.json']:
 for p,v in json.loads((H/m).read_text()).items():paths.setdefault(p,v['before_sha256'])
paths.pop('vllm_omni/cap_bound.py',None)
extras=['vllm_omni/model_executor/models/nemotron_voicechat/nemotron_voicechat_talker.py']
for p in extras:paths[p]=hashlib.sha256((C/p).read_bytes()).hexdigest()
for p,h in paths.items():
 assert hashlib.sha256((C/p).read_bytes()).hexdigest()==h,p
 out=O/p;out.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(C/p,out)
(R/'original_hashes.json').write_text(json.dumps(paths,indent=2))
for p in ['prof.patch','counterfactual.patch']:subprocess.run(['patch','-d',str(C),'-p1','-i',str(H/p)],check=True)
before=(C/'vllm_omni/cap_bound.py').read_text();after=(H/'cap_occupancy.py').read_text()+before[before.index('\n\n# Counterfactual parity capture'):];patch=list(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/vllm_omni/cap_bound.py',tofile='b/vllm_omni/cap_bound.py'))
(C/'vllm_omni/cap_bound.py').write_text(after)
for p in extras:
 before=(C/p).read_text();after=before.replace('from __future__ import annotations','from __future__ import annotations\n\nfrom vllm_omni import cap_bound')
 for fn,phase in [('preprocess','preprocess'),('compute_logits','logits'),('make_omni_output','postprocess')]:after=after.replace('    def '+fn+'(',f'    @cap_bound.timed("{phase}")\n    def '+fn+'(')
 (C/p).write_text(after);patch+=list(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+p,tofile='b/'+p))
(H/'occupancy.patch').write_text(''.join(patch));print('APPLIED',len(paths),'original hashes preserved')
