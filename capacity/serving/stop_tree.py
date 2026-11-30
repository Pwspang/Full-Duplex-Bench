#!/usr/bin/env python3
"""Gracefully stop the owned API, then terminate remaining descendants by PID."""
import sys,psutil
try:
    root=psutil.Process(int(sys.argv[1])); members=[root]+root.children(recursive=True)
except psutil.NoSuchProcess: sys.exit(0)
try: root.terminate(); root.wait(timeout=8)
except (psutil.NoSuchProcess,psutil.TimeoutExpired): pass
for p in reversed(members):
    try: p.terminate()
    except psutil.NoSuchProcess: pass
_,alive=psutil.wait_procs(members,timeout=10)
for p in alive:
    try: p.kill()
    except psutil.NoSuchProcess: pass
