#!/usr/bin/env python3
"""Read safetensors headers only; no tensor data or device allocation."""
import collections,json,math,struct
from pathlib import Path
root=next((Path.home()/'.cache/huggingface/hub/models--nvidia--NVIDIA-NemotronLabs-VoiceChat-11B/snapshots').iterdir())
groups=collections.defaultdict(lambda:dict(numel=0,bf16_bytes=0,matrix_numel=0,tensors=0))
shapes={}
for path in root.glob('*.safetensors'):
    with path.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(size))
    for name,meta in header.items():
        if name=='__metadata__':continue
        if name.startswith('stt_model.llm.'):group='backbone_forward'
        elif name=='stt_model.lm_head.weight':group='lm_head'
        elif name=='stt_model.function_head.weight':group='function_head'
        elif name=='stt_model.embed_tokens.weight':group='embedding_bypassed_in_forward'
        elif name.startswith('stt_model.perception.'):group='perception'
        else:continue
        n=math.prod(meta['shape']);entry=groups[group];entry['numel']+=n;entry['bf16_bytes']+=n*2;entry['tensors']+=1
        if len(meta['shape'])>=2:entry['matrix_numel']+=n
        shapes[name]=dict(shape=meta['shape'],source_dtype=meta['dtype'])
out=dict(checkpoint=str(root),groups=dict(groups),shapes=shapes)
print(json.dumps(out,indent=2))
