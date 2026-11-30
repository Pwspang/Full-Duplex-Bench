#!/usr/bin/env python3
"""Decode captured thinker text locally; no model weights or GPU are needed."""
import json
from pathlib import Path
from transformers import AutoTokenizer
from compare_tokens import sessions,load_tokens
root=Path.home()/'fdb/capacity_runs/phase2/nemotron-bound/controls';p=next((Path.home()/'.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2/snapshots').iterdir());tok=AutoTokenizer.from_pretrained(p,local_files_only=True,trust_remote_code=False)
out=dict(tokenizer=str(p),session='s00003',variants={});recorded={}
for label,tag,log in [('scalar1','scalar-1','scalar-control'),('scalar2','scalar-2','scalar-control'),('batched','batched-semantic-n4','batched-semantic')]:
 t,conflicts=load_tokens(root/'compare-tokens'/log,sessions(root/tag));assert not conflicts
 ids=[t[('s00003',seq)] for seq in range(1,426)];recorded[label]=ids
 out['variants'][label]=dict(tokens=len(ids),text=tok.decode(ids,skip_special_tokens=True))
out['scalar2_batched_ids_identical']=recorded['scalar2']==recorded['batched']
(root/'semantic/committed_text_check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
