import json,os,signal,sys,time
from pathlib import Path
import psutil
root=Path.home()/'fdb/capacity_runs/phase2';target=str(Path.home()/'fdb/capacity/phase2/haru/run_lane.py')
if sys.argv[1]=='pause':
    matched=[]
    for p in psutil.process_iter():
        try:
            c=p.cmdline()
            if target in c and 'b12' in c and p.environ().get('SLURM_JOB_ID')=='73953':p.send_signal(signal.SIGSTOP);matched.append(p.pid)
        except psutil.NoSuchProcess:pass
    assert len(matched)==1,matched
    (root/'haru-b12-paused.json').write_text(json.dumps(dict(pids=matched,wall=time.time())))
    print('Paused',matched)
else:
    record=json.loads((root/'haru-b12-paused.json').read_text())
    for pid in record['pids']:
        proc=psutil.Process(pid);assert target in proc.cmdline() and proc.environ().get('SLURM_JOB_ID')=='73953';proc.send_signal(signal.SIGCONT)
    print('Resumed',record['pids'])
