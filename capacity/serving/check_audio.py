#!/usr/bin/env python3
"""Offline speech intelligibility spot-check; weights must already be local."""
import argparse,json,math,os,wave
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import torch
from transformers import AutoProcessor,AutoModelForSpeechSeq2Seq
p=argparse.ArgumentParser();p.add_argument('--model-path',required=True);p.add_argument('--out',required=True);p.add_argument('wavs',nargs='+');a=p.parse_args();torch.set_num_threads(min(8,len(os.sched_getaffinity(0))))
processor=AutoProcessor.from_pretrained(a.model_path,local_files_only=True);model=AutoModelForSpeechSeq2Seq.from_pretrained(a.model_path,local_files_only=True).to('cpu').eval();result=[]
for filename in a.wavs:
    with wave.open(filename) as w:
        sr=w.getframerate();x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768
    block=max(1,sr//10);rms=np.array([np.sqrt(np.mean(x[i:i+block]**2)) for i in range(0,len(x),block)]);active=np.flatnonzero(rms>.01);start=max(0,int(active[0]*block)-sr) if active.size else 0;clip=x[start:start+20*sr];g=math.gcd(sr,16000);clip=resample_poly(clip,16000//g,sr//g)
    inputs=processor(clip,sampling_rate=16000,return_tensors='pt')
    with torch.inference_mode():ids=model.generate(inputs['input_features'],max_new_tokens=160)
    text=processor.batch_decode(ids,skip_special_tokens=True)[0];result.append(dict(path=filename,crop_start_s=start/sr,peak=float(np.max(np.abs(x))),rms=float(np.sqrt(np.mean(x*x))),nonzero_fraction=float(np.mean(x!=0)),offline_asr=text));print(filename,text,flush=True)
Path(a.out).write_text(json.dumps(result,indent=2))
