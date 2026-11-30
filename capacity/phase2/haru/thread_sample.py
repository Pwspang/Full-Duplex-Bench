#!/usr/bin/env python3
import json,sys,time
from pathlib import Path
import psutil
root=psutil.Process(int(sys.argv[1])); previous={}; deadline=time.monotonic()
with open(sys.argv[2],'a',buffering=1) as out:
    while root.is_running():
        now=time.monotonic_ns(); records=[]
        try:members=[root]+root.children(recursive=True)
        except psutil.NoSuchProcess:break
        for proc in members:
            try:
                if 'StageEngineCore' not in proc.name():continue
                for thread in proc.threads():
                    total=thread.user_time+thread.system_time; key=(proc.pid,thread.id); old=previous.get(key); previous[key]=(now,total)
                    records.append(dict(pid=proc.pid,tid=thread.id,user_s=thread.user_time,system_s=thread.system_time,cpu_pct=100*(total-old[1])/((now-old[0])/1e9) if old else None))
            except (psutil.NoSuchProcess,psutil.AccessDenied):continue
        out.write(json.dumps(dict(ts=now,wall_ns=time.time_ns(),threads=records))+'\n');deadline+=.2;time.sleep(max(0,deadline-time.monotonic()))
