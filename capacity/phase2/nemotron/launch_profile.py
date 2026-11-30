#!/usr/bin/env python3
import os,sys,json,time
from pathlib import Path
root=Path(os.environ['RUN_DIR']);home=Path.home()
(root/'profile_clock_anchor.json').write_text(json.dumps(dict(monotonic_ns=time.monotonic_ns(),wall_ns=time.time_ns(),note='before exec py-spy; Chrome trace microseconds use profiler-relative origin with a small launch offset; analysis trims measurement boundaries')))
spy=home/'fdb/capacity/venv/bin/py-spy'
args=[str(spy),'record','--output',str(root/'child-profile.chrome.json'),'--format','chrometrace','--rate',os.environ.get('CAP_PROFILE_RATE','10'),'--subprocesses','--idle',*(['--native'] if os.environ.get('CAP_PROFILE_NATIVE','1')=='1' else ['--nonblocking']),'--full-filenames','--',str(home/'fdb/omni-venv/bin/python'),*sys.argv[1:]]
os.execv(str(spy),args)
