#!/usr/bin/env python3
"""Paced GPU neighbour; duty is offered kernel time, not a reserved GPU quota."""
import argparse,json,os,signal,time,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--duty',type=float,required=True);p.add_argument('--cpu',type=int,required=True);p.add_argument('--out',required=True);p.add_argument('--ready-url',required=True);p.add_argument('--period-ms',type=float,default=10);a=p.parse_args()
assert 0<=a.duty<=100 and a.period_ms>0
def core_key(c):
    path=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
    return ((path/'physical_package_id').read_text(),(path/'core_id').read_text())
server=[]
for chunk in os.getenv('SERVER_CPUS','').split(','):
    if chunk:
        ends=chunk.split('-');server.extend(range(int(ends[0]),int(ends[-1])+1))
assert core_key(a.cpu) not in {core_key(c) for c in server}, 'Contender and server physical cores overlap'
os.sched_setaffinity(0,{a.cpu});running=True
def stop(*args):
    global running
    running=False
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
for _ in range(1200):
    if not running:raise SystemExit(143)
    try:
        with urllib.request.urlopen(a.ready_url,timeout=.5) as r:
            if r.status==200:break
    except Exception:pass
    time.sleep(1)
else:raise TimeoutError('server health unavailable')
import torch
torch.set_num_threads(1)
x=torch.randn((2048,2048),device='cuda',dtype=torch.float16);y=torch.randn_like(x);z=torch.empty_like(x)
for _ in range(30):torch.mm(x,y,out=z)
torch.cuda.synchronize();begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
begin.record()
for _ in range(100):torch.mm(x,y,out=z)
end.record();end.synchronize();gemm_ms=begin.elapsed_time(end)/100
# Fixed offered work per absolute 10 ms slot, calibrated on the idle server.
iters=0 if a.duty==0 else max(1,round(a.period_ms*a.duty/100/gemm_ms))
path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
with path.open('w',buffering=1) as f:
    anchor=dict(ev='calibration',ts=time.monotonic_ns(),wall_ns=time.time_ns(),pid=os.getpid(),hostname=os.uname().nodename,cpu=a.cpu,requested_duty_pct=a.duty,period_ms=a.period_ms,gemm_ms=gemm_ms,iterations_per_period=iters,offered_duty_pct=100*iters*gemm_ms/a.period_ms,mps_pct=os.getenv('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'),visible_sms=torch.cuda.get_device_properties(0).multi_processor_count)
    f.write(json.dumps(anchor)+'\n');path.with_suffix('.ready').write_text(json.dumps(anchor))
    origin=time.monotonic_ns();slot=0;last=origin;bursts=0;elapsed_ms=0.;late_slots=0
    while running:
        due=origin+round(slot*a.period_ms*1e6);now=time.monotonic_ns()
        if now<due:time.sleep((due-now)/1e9)
        started=time.monotonic_ns()
        if started>due+round(a.period_ms*1e6):late_slots+=1
        if iters:
            begin.record()
            for _ in range(iters):torch.mm(x,y,out=z)
            end.record();end.synchronize();elapsed_ms+=begin.elapsed_time(end)
        bursts+=1;slot+=1;now=time.monotonic_ns()
        # Skip missed slots instead of accumulating an unbounded work queue.
        slot=max(slot,int((now-origin)/(a.period_ms*1e6)))
        if now-last>=1_000_000_000:
            f.write(json.dumps(dict(ev='duty',ts=now,wall_ns=time.time_ns(),window_s=(now-last)/1e9,bursts=bursts,event_elapsed_ms=elapsed_ms,event_span_pct=100*elapsed_ms/((now-last)/1e6),late_slots=late_slots))+'\n')
            last=now;bursts=0;elapsed_ms=0.;late_slots=0
