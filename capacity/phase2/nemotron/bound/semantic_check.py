#!/usr/bin/env python3
"""Offline Whisper base.en transcripts and pairwise word-edit distances.

No audio or text leaves the compute node. Word errors use another generated
reply as the reference, so they measure agreement rather than ASR accuracy.
"""
import hashlib,json,math,os,re,sys,time,wave
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample_poly
from transformers import WhisperProcessor,WhisperForConditionalGeneration
ROOT=Path.home()/'fdb/capacity_runs/phase2/nemotron-bound'
OUT=ROOT/'controls/semantic';OUT.mkdir(exist_ok=True)
# Match A's ceiling as well as its input/session settings. This runs only
# after the performance server has stopped, before loading Whisper on GPU.
BATCHED=ROOT/'controls/batched-semantic-n4'
if not all((BATCHED/f'audio-s{i:05d}.wav').exists() for i in range(4)):
 here=Path(__file__).resolve().parent
 os.environ.update(BOUND_RAW_ROOT=str(ROOT/'controls'),BOUND_CEILING='5',BOUND_PORT='8193',CAP_BATCH_PERCEPTION='1')
 os.environ['CAP_COMPARE_DIR']=str(ROOT/'controls/compare-tokens/batched-semantic')
 cj=json.loads((ROOT/'controls/owned_jobs.json').read_text())['client_job']
 args=sys.argv;sys.argv=[str(here/'run_bound.py'),cj]
 ns={'__file__':str(here/'run_bound.py'),'__name__':'semantic_capture_helpers'}
 exec(compile((here/'run_bound.py').read_text().split('\ntry:\n    if')[0],str(here/'run_bound.py'),'exec'),ns)
 sys.argv=args
 if (ROOT/'controls/points.json').exists():ns['points']=json.loads((ROOT/'controls/points.json').read_text())
 try:
  env=ns['start_server']('batched-semantic',True)
  ns['warm'](env,4)
  ns['measure'](env,4,'batched-semantic-n4',30,phase='aligned',seed=42,save_audio=4)
 finally:
  ns['stop_server']()
  ns['dump'](ROOT/'controls/semantic_capture_cleanup.json',dict(owned=ns['owned'],server_stopped=ns['launcher'] is None,end_wall=time.time()))
CKPT=ROOT.parent.parent/'phase1/models/whisper-base.en'
torch.set_num_threads(8);torch.manual_seed(42)
ASR_DEVICE=os.getenv('CAP_ASR_DEVICE','cuda')
processor=WhisperProcessor.from_pretrained(CKPT,local_files_only=True)
model=WhisperForConditionalGeneration.from_pretrained(CKPT,local_files_only=True,dtype=torch.float32).to(ASR_DEVICE).eval()
variants={'scalar1':ROOT/'controls/scalar-1','scalar2':ROOT/'controls/scalar-2','batched':BATCHED}
from compare_tokens import sessions,load_tokens
input_map=lambda ss:{r['sid_client']:[r['audio_source'],r['audio_offset_frames'],r['phase_offset']] for r in ss}
input_maps={v:input_map(sessions(d)) for v,d in variants.items()}
assert input_maps['scalar1']==input_maps['scalar2']==input_maps['batched'],input_maps
token_sets={}
for v,d in variants.items():
 token_sets[v],conflicts=load_tokens(ROOT/('controls/compare-tokens/batched-semantic' if v=='batched' else 'controls/compare-tokens/scalar-control'),sessions(d))
 assert not conflicts and len(token_sets[v])==1700,(v,len(token_sets[v]),conflicts)
token_variation={}
for a,b in [('scalar1','scalar2'),('scalar1','batched'),('scalar2','batched')]:
 common=token_sets[a].keys()&token_sets[b].keys();different=[k for k in common if token_sets[a][k]!=token_sets[b][k]]
 token_variation[a+'_vs_'+b]=dict(compared=len(common),different=len(different),fraction=len(different)/len(common),by_session={f's{i:05d}':sum(k[0]==f's{i:05d}' for k in different) for i in range(4)})
transcripts={}
with torch.inference_mode():
 for variant,directory in variants.items():
  transcripts[variant]={}
  for i in range(4):
   sid=f's{i:05d}';path=directory/f'audio-{sid}.wav'
   with wave.open(str(path),'rb') as f:
    assert f.getsampwidth()==2
    rate=f.getframerate();channels=f.getnchannels();data=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
   if channels>1:data=data.reshape(-1,channels).mean(axis=1)
   data=resample_poly(data,16000//math.gcd(rate,16000),rate//math.gcd(rate,16000)).astype(np.float32)
   parts=[]
   for start in range(0,len(data),25*16000):
    chunk=data[start:start+25*16000]
    if not len(chunk) or np.sqrt(np.mean(chunk**2))<1e-4:continue
    inputs=processor(chunk,sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
    ids=model.generate(**{k:v.to(ASR_DEVICE) for k,v in inputs.items()},do_sample=False,num_beams=1,max_new_tokens=440)
    parts.append(dict(start_s=start/16000,text=processor.batch_decode(ids,skip_special_tokens=True)[0]))
   text=' '.join(x['text'].strip() for x in parts).strip()
   transcripts[variant][sid]=dict(text=text,parts=parts,audio=str(path),audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),duration_s=len(data)/16000,rate_original=rate)
   (OUT/'transcripts.json').write_text(json.dumps(transcripts,indent=2)+'\n');print('ASR',variant,sid,text,flush=True)
def words(text):return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?",text.lower())
def edits(a,b):
 row=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  new=[i]
  for j,y in enumerate(b,1):new.append(min(row[j]+1,new[-1]+1,row[j-1]+(x!=y)))
  row=new
 return row[-1]
comparisons={}
for ref,hyp in [('scalar1','scalar2'),('scalar1','batched'),('scalar2','batched')]:
 by={}
 for sid in transcripts[ref]:
  a=words(transcripts[ref][sid]['text']);b=words(transcripts[hyp][sid]['text']);e=edits(a,b)
  by[sid]=dict(reference_words=len(a),hypothesis_words=len(b),word_edits=e,wer=e/len(a) if a else None,exact=a==b)
 n=sum(v['reference_words'] for v in by.values());e=sum(v['word_edits'] for v in by.values())
 comparisons[ref+'_vs_'+hyp]=dict(by_session=by,reference_words=n,word_edits=e,wer=e/n if n else None)
result=dict(token_variation=token_variation,inputs_identical=True,inputs=input_maps['scalar1'],session_ceiling_all=5,model=str(CKPT),device=ASR_DEVICE,dtype='float32',decoding='greedy beam1 deterministic seed42; independent 25s chunks',normalization='lowercase alphanumeric words preserving internal apostrophes',caveat='Pairwise transcript WER is output agreement, not accuracy against human ground truth; Whisper base.en can make transcription errors.',comparisons=comparisons,completed_wall=time.time())
(OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
