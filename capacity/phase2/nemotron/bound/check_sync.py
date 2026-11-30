#!/usr/bin/env python3
"""Default-context CUDA host-read wait: CPU versus wall (outside serving)."""
import ctypes,json,time,torch
x=torch.tensor([1.],device='cuda')
torch.cuda.synchronize()
flags=ctypes.c_uint();rc=ctypes.CDLL('libcuda.so.1').cuCtxGetFlags(ctypes.byref(flags))
rows=[]
for op in ['item','tolist','device_sync']:
    for _ in range(5):
        torch.cuda._sleep(20_000_000)
        w0,c0=time.perf_counter_ns(),time.thread_time_ns()
        result=x.item() if op=='item' else x.tolist() if op=='tolist' else torch.cuda.synchronize()
        c1,w1=time.thread_time_ns(),time.perf_counter_ns()
        rows.append(dict(op=op,wall_ms=(w1-w0)/1e6,cpu_ms=(c1-c0)/1e6))
print(json.dumps(dict(flags=flags.value,flags_result=rc,samples=rows),indent=2))
