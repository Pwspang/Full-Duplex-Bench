#!/usr/bin/env python3
"""Offline evolving-cache parity: scalar, repeated scalar, batch4, duplicate batch2.

Uses the exact production thinker methods, constructing only its perception modules.
All synchronization here is diagnostic; none of these timings are performance data.
"""
import base64,copy,hashlib,json,os,time,traceback
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from omegaconf import DictConfig
from safetensors import safe_open
import vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_thinker as tm
from vllm_omni.model_executor.models.nemotron_voicechat.nemo_vendored.perception import AudioPerceptionModule
ROOT=Path.home()/'fdb/capacity_runs/phase2/nemotron-bound/controls'
ROOT.mkdir(exist_ok=True)
OUT=ROOT/os.getenv('CAP_PARITY_LABEL','offline');OUT.mkdir(exist_ok=True)
DUPLICATES=int(os.getenv('CAP_PARITY_DUPLICATES','2'))
assert DUPLICATES in [2,4]
torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42)
DEVICE=torch.device('cuda:0')
CKPT=next((Path.home()/'.cache/huggingface/hub/models--nvidia--NVIDIA-NemotronLabs-VoiceChat-11B/snapshots').iterdir())
config=json.loads((CKPT/'config.json').read_text())
cls=tm.NemotronVoiceChatThinkerForConditionalGeneration
model=cls.__new__(cls);torch.nn.Module.__init__(model);model._dtype=torch.bfloat16
model.perception=AudioPerceptionModule(DictConfig(config['model']['stt']['model']['perception']))
scfg=copy.deepcopy(model.perception.cfg.preprocessor);scfg.dither=0.;scfg.pad_to=0
model._streaming_preprocessor=model.perception.from_config_dict(scfg)
state={}
for p in CKPT.glob('*.safetensors'):
 with safe_open(p,framework='pt',device='cpu') as f:
  for key in f.keys():
   if key.startswith('stt_model.perception.'):state[key.removeprefix('stt_model.perception.')]=f.get_tensor(key)
missing,unexpected=model.perception.load_state_dict(state,strict=False)
assert not missing,(missing,unexpected)
del state
model.perception.to(DEVICE,dtype=torch.bfloat16).eval()
model._streaming_preprocessor.to(DEVICE,dtype=torch.float32).eval()
if os.getenv('CAP_PARITY_FP32')=='1':
 model.perception.to(dtype=torch.float32);model._dtype=torch.float32;torch.backends.cudnn.allow_tf32=False
model.eval()
FILES=['fdb_clips_7ef95be7ae10.npy','fdb_clips_7f7349d06da2.npy','fdb_clips_c8467bbd9c95.npy','fdb_clips_01329db5a30b.npy'];OFFSETS=[114,431,609,277]
audio=[np.load(Path.home()/'fdb/capacity/cache'/f,mmap_mode='r') for f in FILES]

def payload(i,k,seq):
 x=audio[i][OFFSETS[i]+k] if 0<=OFFSETS[i]+k<len(audio[i]) else np.zeros(1280,dtype='<i2')
 x=(x.astype('<f4')/32768).astype('<f4')
 return dict(source_input_seq=seq,payload=dict(format='pcm_f32le',sample_rate_hz=16000,audio=base64.b64encode(x.tobytes()).decode()))

def score(a,b):
 a=a.detach().double().cpu().reshape(-1);b=b.detach().double().cpu().reshape(-1);d=(a-b).abs()
 return dict(max_abs=float(d.max()),max_relative=float((d/a.abs().clamp_min(1e-6)).max()),cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)),rms=float(d.square().mean().sqrt()),reference_rms=float(a.square().mean().sqrt()),exact=bool(torch.equal(a,b)))

# Capture exact group membership without changing any model computation.
CTX={};orig_prepare=model._prepare_perception_frame;orig_slice=tm.slice_perception_streaming_mel
orig_encoder=model.perception.encoder.cache_aware_stream_step

def prepare(session,duplex,device,seq):
 f=orig_prepare(session,duplex,device,seq);CTX['prepared'].append((session['_sid'],f));return f
model._prepare_perception_frame=prepare

def pre_hook(module,args,kwargs,output):
 groups=defaultdict(list)
 for sid,f in CTX['prepared']:groups[f.audio.numel()].append(sid)
 ids=list(groups.values())[CTX['audio_group']];CTX['audio_group']+=1;CTX['slice_ids']=iter(ids)
 for row,sid in enumerate(ids):CTX['stages'][sid]['mel_full']=output[0][row].detach().cpu()
model._streaming_preprocessor.register_forward_hook(pre_hook,with_kwargs=True)

def sliced(processed,frame_idx,streaming_cfg,**kwargs):
 mel,drop=orig_slice(processed,frame_idx,streaming_cfg,**kwargs);sid=next(CTX['slice_ids'])
 CTX['groups'][(mel.shape[-1],drop)].append(sid)
 CTX['geometry'][sid]=dict(frame_idx=frame_idx,window_col0=kwargs['window_col0'],mel_width=int(mel.shape[-1]),drop=int(drop))
 CTX['stages'][sid]['mel_chunk']=mel[0].detach().cpu()
 return mel,drop
tm.slice_perception_streaming_mel=sliced

def encoded(**kw):
 ids=list(CTX['groups'].values())[CTX['encoder_group']];CTX['encoder_group']+=1;CTX['active_ids']=ids
 out=orig_encoder(**kw)
 for row,sid in enumerate(ids):
  CTX['stages'][sid]['encoder_input']=kw['processed_signal'][row].detach().cpu()
  CTX['stages'][sid]['encoder_output']=out[0][row].detach().cpu()
 return out
model.perception.encoder.cache_aware_stream_step=encoded

def adapter_hook(module,args,kwargs,output):
 for row,sid in enumerate(CTX['active_ids']):CTX['stages'][sid]['adapter_output']=output[0][row].detach().cpu()
model.perception.modality_adapter.register_forward_hook(adapter_hook,with_kwargs=True)

def proj_hook(module,args,output):
 for row,sid in enumerate(CTX['active_ids']):CTX['stages'][sid]['projection']=output[row].detach().cpu()
model.perception.proj.register_forward_hook(proj_hook)

def invoke(entries):
 global CTX
 CTX=dict(prepared=[],audio_group=0,encoder_group=0,groups=defaultdict(list),stages=defaultdict(dict),geometry={})
 model._duplex_stable_frames(entries,DEVICE)
 for sid,f in CTX['prepared']:CTX['geometry'][sid]['audio_samples']=int(f.audio.numel())
 return dict(stages=dict(CTX['stages']),geometry=CTX['geometry'])

def clone_session(session):
 return {k:v.clone() if isinstance(v,torch.Tensor) else copy.deepcopy(v) for k,v in session.items()}

meta=dict(checkpoint=str(CKPT),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,dtype=str(model._dtype),duplicates=DUPLICATES,seed=42,steps=375,files=FILES,offsets=OFFSETS,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,unexpected_weights=unexpected,streaming_cfg=str(model.perception.encoder.streaming_cfg),source_sha256=hashlib.sha256(Path(tm.__file__).read_bytes()).hexdigest())
(OUT/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
results={}
try:
 with torch.inference_mode(),(OUT/'metrics.jsonl').open('w') as logfile:
  for regime,ages in [('aligned',[0,0,0,0]),('heterogeneous',[0,1,5,17])]:
   initial=[dict(_sid=i,last_input_seq=0) for i in range(4)]
   for i,age in enumerate(ages):
    for k in range(-age,0):invoke([(initial[i],payload(i,k,k+age+1))])
   routes={key:[clone_session(s) for s in initial] for key in ['scalar','repeat','batch','duplicate']+[f'duplicate{j}' for j in range(2,DUPLICATES+1)]}
   vectors={key:[] for key in ['scalar','repeat','batch','duplicate']};records=[];first_bad=None;cache_records=[];first_stages={}
   for step in range(375):
    inputs=[payload(i,step,ages[i]+step+1) for i in range(4)];snap={}
    for key in ['scalar','repeat']:
     merged=dict(stages={},geometry={})
     for i in range(4):
      v=invoke([(routes[key][i],inputs[i])]);merged['stages'].update(v['stages']);merged['geometry'].update(v['geometry'])
     snap[key]=merged
    snap['batch']=invoke([(routes['batch'][i],inputs[i]) for i in range(4)])
    merged=dict(stages={},geometry={})
    for i in range(4):
     dups=[routes['duplicate'][i]]+[routes[f'duplicate{j}'][i] for j in range(2,DUPLICATES+1)]
     for j,s in enumerate(dups):s['_sid']=i+j*4
     v=invoke([(s,inputs[i]) for s in dups]);merged['stages'].update(v['stages']);merged['geometry'].update(v['geometry'])
    snap['duplicate']=merged
    for key in vectors:vectors[key].append(torch.stack([s['duplex_frame'].cpu() for s in routes[key]]))
    for i in range(4):
     row=dict(regime=regime,step=step+1,session=i,source_input_seq=ages[i]+step+1,geometry=snap['batch']['geometry'][i],comparisons={})
     for key in ['repeat','batch','duplicate']:
      comp=score(routes['scalar'][i]['duplex_frame'],routes[key][i]['duplex_frame']);row['comparisons'][key]=comp
     row['batch_vs_duplicate']=score(routes['batch'][i]['duplex_frame'],routes['duplicate'][i]['duplex_frame'])
     row['duplicate_copies']=score(routes['duplicate'][i]['duplex_frame'],routes['duplicate2'][i]['duplex_frame'])
     # Intermediate outputs expose the first stage where batch shape changes numerics.
     row['stages']={name:score(t,snap['batch']['stages'][i][name]) for name,t in snap['scalar']['stages'][i].items()}
     row['stage_noise']={name:score(t,snap['duplicate']['stages'][i][name]) for name,t in snap['scalar']['stages'][i].items()}
     if row['comparisons']['batch']['cosine']<.9999 and first_bad is None:
      first_bad=copy.deepcopy(row)
      torch.save(dict(scalar=snap['scalar']['stages'][i],batch=snap['batch']['stages'][i],duplicate=snap['duplicate']['stages'][i]),OUT/f'{regime}-first-divergence.pt')
     if step in [0,1,2,3,7,15,31,63,127,255,374] or (first_bad and first_bad['step']==step+1):
      cr=dict(regime=regime,step=step+1,session=i,tensors={})
      for key in ['repeat','batch','duplicate']:
       cr['tensors'][key]={k:score(routes['scalar'][i][k],routes[key][i][k]) for k in ['perception_cache_last_channel','perception_cache_last_time','perception_cache_last_channel_len']}
      cache_records.append(cr)
     records.append(row);logfile.write(json.dumps(row)+'\n')
    if step%25==0:logfile.flush();print('OFFLINE',regime,step+1,[(key,min(r['comparisons'][key]['cosine'] for r in records[-4:])) for key in ['repeat','batch','duplicate']],flush=True)
   torch.save({k:torch.stack(v) for k,v in vectors.items()},OUT/f'{regime}-embeddings.pt')
   (OUT/f'{regime}-cache-metrics.json').write_text(json.dumps(cache_records,indent=2)+'\n')
   summary=dict(ages=ages,first_below_cosine_threshold=first_bad,comparisons={},bins=[])
   for key in ['repeat','batch','duplicate']:
    xs=[r['comparisons'][key] for r in records]
    summary['comparisons'][key]=dict(min_cosine=min(x['cosine'] for x in xs),max_abs=max(x['max_abs'] for x in xs),max_relative=max(x['max_relative'] for x in xs),max_rms=max(x['rms'] for x in xs),exact_positions=sum(x['exact'] for x in xs),positions=len(xs))
   for lo,hi in [(1,25),(26,75),(76,150),(151,250),(251,375)]:
    ss=[r for r in records if lo<=r['step']<=hi]
    summary['bins'].append(dict(steps=[lo,hi],comparisons={key:dict(min_cosine=min(r['comparisons'][key]['cosine'] for r in ss),mean_rms=float(np.mean([r['comparisons'][key]['rms'] for r in ss])),max_abs=max(r['comparisons'][key]['max_abs'] for r in ss)) for key in ['repeat','batch','duplicate']}))
   results[regime]=summary;(OUT/'summary.json').write_text(json.dumps(results,indent=2)+'\n');print('REGIME_DONE',regime,summary,flush=True)
except Exception:
 (OUT/'failure.txt').write_text(traceback.format_exc());raise
finally:
 (OUT/'complete.json').write_text(json.dumps(dict(regimes=list(results),complete=len(results)==2,end_wall=time.time()),indent=2)+'\n')
