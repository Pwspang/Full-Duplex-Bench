#!/usr/bin/env python3
"""Short real-time concurrent-session feasibility probe, independent of study loadgen."""
import argparse,asyncio,base64,json,math,time,wave,multiprocessing as mp,os,signal
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from vllm_omni.clients.duplex import DuplexClient,SessionConfig,AudioFormat
PROCESS_ANCHOR=dict(ts=time.monotonic_ns(),wall_ns=time.time_ns(),pid=os.getpid(),hostname=os.uname().nodename)
stop_requested=False
def request_stop(*args):
    global stop_requested
    stop_requested=True
signal.signal(signal.SIGUSR1,request_stop)
p=argparse.ArgumentParser(); p.add_argument('--model',default='nemotron'); p.add_argument('--url',default='ws://127.0.0.1:8091/v1/realtime?duplex=1'); p.add_argument('--n',type=int,default=2); p.add_argument('--seconds',type=float,default=60); p.add_argument('--wav',required=True); p.add_argument('--out',required=True); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); (out/'client.pid').write_text(str(os.getpid()))
sr=16000 if a.model=='nemotron' else 24000; samples=1280 if a.model=='nemotron' else 3200; period=samples/sr
with wave.open(a.wav) as w:
    rate=w.getframerate(); channels=w.getnchannels(); width=w.getsampwidth(); pcm=np.frombuffer(w.readframes(w.getnframes()),dtype={2:'<i2',4:'<i4'}[width]).astype(np.float32)/(1<<(8*width-1)); pcm=pcm.reshape(-1,channels)[:,0]
g=math.gcd(rate,sr); pcm=resample_poly(pcm,sr//g,rate//g).astype('<f4'); frames=[]
for k in range(math.ceil(a.seconds/period)):
    idx=(np.arange(samples)+k*samples)%len(pcm); frames.append(pcm[idx].tobytes())
if a.model=='haru': frames[0]=bytes(samples*4)
name='nvidia/NVIDIA-NemotronLabs-VoiceChat-11B' if a.model=='nemotron' else 'higurashi-ai/Haru-4B'
config=SessionConfig(input_audio=AudioFormat('pcm_f32le',sr),output_audio=AudioFormat('pcm16',22050 if a.model=='nemotron' else 24000),instructions='You are a helpful conversational assistant. Respond naturally and briefly.',idle_timeout_s=300,extra_body={'silence_continuation': False} if a.model=='nemotron' else {})
barrier = None
start_clock = None
worker_index = None
async def main():
    ready=asyncio.Event(); admitted=0; results=[]
    async def session(i):
        nonlocal admitted
        (out/f'anchor-{i}.json').write_text(json.dumps(dict(ts=time.monotonic_ns(),wall_ns=time.time_ns(),pid=os.getpid(),hostname=os.uname().nodename)))
        result=dict(client=i,closed_ack=False,errors=[],audio_packets=0,audio_bytes=0,nonzero_samples=0); late=[]; gaps=[]; previous=None
        c=DuplexClient(a.url,model=name,config=config,reconnect=None,heartbeat_interval_s=None,handshake_timeout_s=180)
        with open(out/f'events-{i}.jsonl','w',buffering=1) as ef,open(out/f'frames-{i}.jsonl','w',buffering=1) as ff:
            audio=bytearray()
            async def consume():
                nonlocal previous
                async for e in c.events():
                    raw=dict(e.raw); now=time.monotonic_ns(); raw['_ts']=now
                    if raw.get('type')=='session.created': result['sid']=raw.get('session',{}).get('id') or raw.get('session_id')
                    if raw.get('type')=='session.closed': result['closed_ack']=True
                    if raw.get('type')=='error': result['errors'].append(raw)
                    if raw.get('type')=='response.output_audio.delta':
                        data=base64.b64decode(raw.get('delta','')); audio.extend(data); result['audio_packets']+=1; result['audio_bytes']+=len(data); result['nonzero_samples']+=int(np.count_nonzero(np.frombuffer(data,dtype='<i2')))
                        if previous is not None: gaps.append((now-previous)/1e6)
                        previous=now; raw['delta_bytes']=len(data); raw.pop('delta',None)
                    ef.write(json.dumps(raw)+'\n')
            consumer=asyncio.create_task(consume()); await asyncio.sleep(0)
            try:
                async with c:
                    admitted+=1
                    if admitted==a.n: ready.set()
                    await asyncio.wait_for(ready.wait(),timeout=180)
                    if barrier is not None:
                        barrier.wait(timeout=180)
                        start=start_clock.value
                    else: start=time.monotonic_ns()+500_000_000
                    result['t_start']=start
                    sent_count=0
                    for k,frame in enumerate(frames):
                        if stop_requested: break
                        sched=start+round(k*period*1e9); await asyncio.sleep(max(0,(sched-time.monotonic_ns())/1e9-.0015))
                        while time.monotonic_ns()<sched: pass
                        sent=time.monotonic_ns(); await c.append_audio(frame); late.append((sent-sched)/1e6); ff.write(json.dumps(dict(k=k,t_sched=sched,t_sent=sent,is_drain=False))+'\n'); sent_count=k+1
                    result['real_frames']=sent_count;result['drain_frames']=0
                    if a.model=='nemotron':
                        zero=bytes(samples*4)
                        for j in range(50):
                            k=sent_count+j;sched=start+round(k*period*1e9)
                            await asyncio.sleep(max(0,(sched-time.monotonic_ns())/1e9-.0015))
                            while time.monotonic_ns()<sched:pass
                            sent=time.monotonic_ns();await c.append_audio(zero)
                            ff.write(json.dumps(dict(k=k,t_sched=sched,t_sent=sent,is_drain=True))+'\n')
                            result['drain_frames']+=1
                        await asyncio.sleep(.2)
                    else:await asyncio.sleep(3)
            except Exception as e:
                result['errors'].append(repr(e)); ready.set()
            finally:
                consumer.cancel()
                try: await consumer
                except asyncio.CancelledError: pass
                except Exception as e: result['errors'].append(repr(e))
            with wave.open(str(out/f'reply-{i}.wav'),'wb') as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050 if a.model=='nemotron' else 24000); w.writeframes(audio)
            result['late_ms']=dict(zip(['p50','p95','p99'],map(float,np.percentile(late,[50,95,99])))) if late else {}
            result['gap_ms']=dict(zip(['p50','p95','p99'],map(float,np.percentile(gaps,[50,95,99])))) if gaps else {}
            results.append(result)
    await asyncio.gather(*(session(i if worker_index is None else worker_index) for i in range(a.n)))
    summary=dict(protocol=dict(silence_continuation_during_input=False,tail_mode='paced_zero_appends' if a.model=='nemotron' else 'input_clocked_wait',tail_s=4.2 if a.model=='nemotron' else 3,drain_frames=50 if a.model=='nemotron' else 0),model=a.model,n=a.n,seconds=a.seconds,anchor=dict(ts=time.monotonic_ns(),wall_ns=time.time_ns()),sessions=results)
    (out/('smoke.json' if worker_index is None else f'smoke-{worker_index}.json')).write_text(json.dumps(summary,indent=2)); print(json.dumps(summary),flush=True)
if a.n == 1:
    asyncio.run(main())
else:
    total=a.n; start_clock=mp.Value('q',0)
    def set_clock(): start_clock.value=time.monotonic_ns()+500_000_000
    barrier=mp.Barrier(total,action=set_clock)
    def worker(i):
        global worker_index
        worker_index=i; a.n=1
        asyncio.run(main())
    children=[mp.Process(target=worker,args=(i,)) for i in range(total)]
    for child in children: child.start()
    for child in children: child.join(timeout=a.seconds+400)
    combined=[]
    for i,child in enumerate(children):
        if child.is_alive():child.terminate();child.join()
        path=out/f'smoke-{i}.json'
        if path.exists():combined.extend(json.loads(path.read_text())['sessions'])
        else:combined.append(dict(client=i,errors=[f'worker exit={child.exitcode}'],audio_packets=0))
    summary=dict(protocol=dict(silence_continuation_during_input=False,tail_mode='paced_zero_appends' if a.model=='nemotron' else 'input_clocked_wait',tail_s=4.2 if a.model=='nemotron' else 3,drain_frames=50 if a.model=='nemotron' else 0),anchor=PROCESS_ANCHOR,model=a.model,n=total,seconds=a.seconds,processes=total,sessions=combined)
    (out/'smoke.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
