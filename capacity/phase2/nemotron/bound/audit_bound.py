#!/usr/bin/env python3
"""Record exact patched sources, CPU topology and capture integrity."""
import hashlib,json,os
from pathlib import Path
root=Path.home()/'fdb/capacity_runs/phase2/nemotron-bound'
source=Path.home()/'fdb/vllm-omni-cap'
here=Path(__file__).resolve().parent
manifest=json.loads((here/'patch_manifest.json').read_text())
hashes={}
for name,expected in manifest.items():
    actual=hashlib.sha256((source/name).read_bytes()).hexdigest()
    hashes[name]=dict(sha256=actual,expected=expected['after_sha256'],matches=actual==expected['after_sha256'])
hashes['vllm_omni/cap_bound.py']=dict(sha256=hashlib.sha256((source/'vllm_omni/cap_bound.py').read_bytes()).hexdigest(),matches=(source/'vllm_omni/cap_bound.py').read_bytes()==(here/'cap_bound.py').read_bytes())
placements={}
def key(c):
    p=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
    return (int((p/'physical_package_id').read_text()),int((p/'core_id').read_text()))
for p in root.glob('servers/*/orchestration.json'):
    r=json.loads(p.read_text());server=r['server_cpus'];client=list(map(int,r['client_cpus'].split(',')))
    a=set(map(key,server));b=set(map(key,client))
    placements[p.parent.name]=dict(server_physical_cores=len(a),client_physical_cores=len(b),physical_overlap=sorted(a&b),server_cpus=server,client_cpus=client)
traces=[]
for p in root.glob('servers/*/prof/*.chrome.json'):
    traces.append(dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
result=dict(sources=hashes,cpu_placements=placements,traces=traces,host=os.uname().nodename)
(root/'capture_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
assert all(v['matches'] for v in hashes.values())
assert all(not v['physical_overlap'] and v['server_physical_cores']==16 for v in placements.values())
