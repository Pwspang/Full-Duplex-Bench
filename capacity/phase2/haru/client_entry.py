#!/usr/bin/env python3
"""Run unchanged study client with audited jitter targets and optional late join."""
import contextvars, copy, gzip, json, os, sys, base64, math, wave, hashlib
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path.home()/'fdb'))
from capacity.loadgen import run_load as client
ctx=contextvars.ContextVar('session'); previous={}; logs={}
original_jitter=client.jitter_target
original_session=client.session
original_encode=client.encode_audio
original_audio_message=client.audio_message
phase1_frames=[]
def encode_audio(a):
    if os.getenv('HARU_PHASE1_AUDIO')!='1':return original_encode(a)
    import numpy as np
    from scipy.signal import resample_poly
    path=Path.home()/'fdb/capacity_runs/phase1/input.wav'
    with wave.open(str(path)) as w:
        rate,channels,width=w.getframerate(),w.getnchannels(),w.getsampwidth()
        pcm=np.frombuffer(w.readframes(w.getnframes()),dtype={2:'<i2',4:'<i4'}[width]).astype(np.float32)/(1<<(8*width-1));pcm=pcm.reshape(-1,channels)[:,0]
    g=math.gcd(rate,24000);pcm=resample_poly(pcm,24000//g,rate//g).astype('<f4')
    def encode(frame):return json.dumps(dict(type='input_audio_buffer.append',format='pcm_f32le',sample_rate_hz=24000,duration_ms=3200/24,audio=base64.b64encode(frame).decode()),separators=(',',':'))
    silent=encode(bytes(3200*4));phase1_frames.clear()
    for k in range(math.ceil(a.duration*7.5)):
        data=bytes(3200*4) if k==0 else pcm[(np.arange(3200)+k*3200)%len(pcm)].tobytes()
        phase1_frames.append(encode(data))
    # One placeholder makes the unchanged client's seeded offset exactly zero.
    return [(str(path)+':looped-offset0-sha256='+hashlib.sha256(path.read_bytes()).hexdigest(),[silent])],silent

def audio_message(messages,silence,offset,k,model):
    return phase1_frames[k] if os.getenv('HARU_PHASE1_AUDIO')=='1' else original_audio_message(messages,silence,offset,k,model)


def jitter(sched, epoch, spec, rng):
    sid, output=ctx.get(); target=max(previous.get(sid,0),original_jitter(sched,epoch,spec,rng)); previous[sid]=target
    if os.getpid() not in logs:
        logs[os.getpid()]=gzip.open(Path(output)/f'jitter-targets-{os.getpid()}.jsonl.gz','wt',compresslevel=1)
    logs[os.getpid()].write(json.dumps(dict(sid_client=f's{sid:05d}',t_sched=sched,target=target))+'\n'); logs[os.getpid()].flush()
    return target

async def session(a,index,url,offset,phase,sources,silence,config,log,epoch,frame_epoch,ready):
    token=ctx.set((index,a.output))
    try:
        if os.getenv('HARU_LATE_JOIN')=='1':
            a=copy.copy(a)
            if index==a.sessions-1:
                ready[index]=1  # Parent may launch the original group immediately.
                while not frame_epoch.value: await client.asyncio.sleep(.01)
                await client.until(frame_epoch.value+300_000_000_000)
                epoch=SimpleNamespace(value=frame_epoch.value+300_000_000_000)
                a.start='stagger:0'; a.duration=120
            else:
                a.duration=420; ready=ReadyPrefix(ready,a.sessions-1)
        return await original_session(a,index,url,offset,phase,sources,silence,config,log,epoch,frame_epoch,ready)
    finally:ctx.reset(token)

class ReadyPrefix:
    def __init__(self,values,n):self.values,self.n=values,n
    def __iter__(self):return (self.values[i] for i in range(self.n))
    def __setitem__(self,i,v):self.values[i]=v
    def __getitem__(self,i):return self.values[i]

original_worker=client.worker
def worker(*args,**kwargs):
    try:return original_worker(*args,**kwargs)
    finally:
        for output in logs.values():output.close()

client.encode_audio=encode_audio
client.audio_message=audio_message
client.worker=worker
client.jitter_target=jitter
client.session=session
if __name__=='__main__':client.main()
