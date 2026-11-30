#!/usr/bin/env python3
"""Host and metrics samplers; process-tree discovery includes stage workers."""
import argparse,json,os,time,urllib.request
from pathlib import Path
import psutil
p=argparse.ArgumentParser(); p.add_argument('kind',choices=['host','metrics']); p.add_argument('--pid',type=int,required=True); p.add_argument('--out',required=True); p.add_argument('--port',type=int,default=8091); a=p.parse_args()
root=psutil.Process(a.pid); cache={}; cpus=root.cpu_affinity()
with open(a.out,'a',buffering=1) as f:
    f.write(json.dumps(dict(ev='anchor',ts=time.monotonic_ns(),wall_ns=time.time_ns(),pid=os.getpid()))+'\n')
    deadline=time.monotonic()
    while True:
        try:
            if not root.is_running() or root.status()==psutil.STATUS_ZOMBIE: break
        except psutil.NoSuchProcess: break
        ts=time.monotonic_ns(); wall=time.time_ns()
        if a.kind=='host':
            rows=[]
            try: members=[root]+root.children(recursive=True)
            except psutil.NoSuchProcess: break
            for member in members:
                try:
                    pr=cache.setdefault(member.pid,member)
                    rows.append(dict(pid=pr.pid,ppid=pr.ppid(),cpu_pct=pr.cpu_percent(),threads=pr.num_threads(),rss=pr.memory_info().rss,affinity=pr.cpu_affinity(),name=pr.name()))
                except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            try: cpus=root.cpu_affinity()
            except psutil.NoSuchProcess: break
            core=psutil.cpu_percent(percpu=True)
            row=dict(ts=ts,wall_ns=wall,processes=rows,cores={str(c):core[c] for c in cpus})
            interval=.2
        else:
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/metrics',timeout=.8) as response: metrics=response.read().decode()
                row=dict(ts=ts,wall_ns=wall,status=200,metrics=metrics)
            except Exception as e: row=dict(ts=ts,wall_ns=wall,error=str(e))
            interval=1
        f.write(json.dumps(row)+'\n'); deadline+=interval; time.sleep(max(0,deadline-time.monotonic()))
