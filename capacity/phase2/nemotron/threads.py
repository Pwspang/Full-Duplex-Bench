#!/usr/bin/env python3
import sys,json,time,psutil,signal
from pathlib import Path
root=psutil.Process(int(sys.argv[1]));stop=False;prev={}
def halt(*a):
    global stop;stop=True
signal.signal(signal.SIGTERM,halt)
with open(sys.argv[2],'a',buffering=1) as f:
    deadline=time.monotonic()
    while not stop:
        now=time.monotonic_ns();out=[]
        try:members=[root]+root.children(recursive=True)
        except psutil.NoSuchProcess:break
        for p in members:
            try:
                if 'StageEngineCore' not in p.name():continue
                for t in p.threads():
                    key=(p.pid,t.id);cpu=t.user_time+t.system_time;old=prev.get(key)
                    out.append(dict(pid=p.pid,tid=t.id,name=p.name(),cpu_pct=100*(cpu-old[1])/((now-old[0])/1e9) if old else None,user_s=t.user_time,system_s=t.system_time))
                    prev[key]=(now,cpu)
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        f.write(json.dumps(dict(ts=now,wall_ns=time.time_ns(),threads=out))+'\n')
        deadline+=.2;time.sleep(max(0,deadline-time.monotonic()))
