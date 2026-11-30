"""Checkpoint header counts; no tensor reads or GPU access."""
import collections,json,math,struct
from pathlib import Path
R=Path.home()/'fdb/capacity_runs/phase2/nemotron-bound/occupancy12'
root=next((Path.home()/'.cache/huggingface/hub/models--nvidia--NVIDIA-NemotronLabs-VoiceChat-11B/snapshots').iterdir());groups=collections.defaultdict(lambda:dict(numel=0,matrix_numel=0,bf16_bytes=0,tensors=0));shapes={}
for path in root.glob('*.safetensors'):
 with path.open('rb') as f:n=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(n))
 for name,m in header.items():
  if name=='__metadata__':continue
  n=math.prod(m['shape']);shapes[name]=dict(shape=m['shape'],numel=n,dtype=m['dtype'])
  for depth in [1,2,3,4]:
   group='.'.join(name.split('.')[:depth]);g=groups[group];g['numel']+=n;g['bf16_bytes']+=2*n;g['tensors']+=1
   if len(m['shape'])>=2:g['matrix_numel']+=n
(R/'model_sizes.json').write_text(json.dumps(dict(checkpoint=str(root),groups=dict(groups),shapes=shapes),indent=2))
print(json.dumps({k:v for k,v in groups.items() if k.count('.')<=1},indent=2))
