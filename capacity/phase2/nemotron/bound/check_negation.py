#!/usr/bin/env python3
"""Targeted CPU-only ASR context check; preserves the canonical GPU transcripts."""
import json,math,time,wave
from pathlib import Path
import numpy as np,torch
from scipy.signal import resample_poly
from transformers import WhisperProcessor,WhisperForConditionalGeneration
root=Path.home()/'fdb/capacity_runs/phase2/nemotron-bound/controls';ckpt=Path.home()/'fdb/capacity_runs/phase1/models/whisper-base.en'
torch.set_num_threads(2);torch.manual_seed(42)
p=WhisperProcessor.from_pretrained(ckpt,local_files_only=True);model=WhisperForConditionalGeneration.from_pretrained(ckpt,local_files_only=True,dtype=torch.float32).eval()
out=dict(device='cpu',model=str(ckpt),session='s00003',note='Targeted prefix crops, independent of canonical full-window GPU ASR; no new GPU job.',transcripts={})
with torch.inference_mode():
 for tag in ['scalar-1','scalar-2','batched-semantic-n4']:
  with wave.open(str(root/tag/'audio-s00003.wav'),'rb') as f:rate=f.getframerate();a=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
  a=resample_poly(a,16000//math.gcd(rate,16000),rate//math.gcd(rate,16000)).astype(np.float32);out['transcripts'][tag]={}
  for seconds in [8,12,20]:
   inputs=p(a[:seconds*16000],sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
   ids=model.generate(**inputs,do_sample=False,num_beams=1,max_new_tokens=160)
   text=p.batch_decode(ids,skip_special_tokens=True)[0];out['transcripts'][tag][seconds]=text;print(tag,seconds,text,flush=True)
   (root/'semantic/negation_check.json').write_text(json.dumps(out,indent=2)+'\n')
out['complete']=True;out['completed_wall']=time.time();(root/'semantic/negation_check.json').write_text(json.dumps(out,indent=2)+'\n')
