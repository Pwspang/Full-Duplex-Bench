#!/usr/bin/env python3
"""Coordinator-approved single corrected attempt on the preserved B1/B2 server."""
import os,sys,time,json,signal,traceback,psutil
from pathlib import Path
here=Path(__file__).resolve().parent;raw=Path.home()/'fdb/capacity_runs/phase2';control=psutil.Process(122388);created=control.create_time();started=time.time();record=dict(approval_message='msg_561d0e830035',reason='Open fourth WebSocket at actual 300-second arrival; previous idle socket had closed',started_wall=started,paused_controller=control.pid)
try:
    assert 'runner.py' in ' '.join(control.cmdline()) and 'b12' in control.cmdline()
    sys.argv=[str(here/'runner.py'),'b12','73959'];ns={'__file__':str(here/'runner.py'),'__name__':'latejoin_repair_helpers'}
    source=(here/'runner.py').read_text().split('\ntry:\n    if STREAM')[0].replace('for attempt in [1,2]:','for attempt in [1]:')
    exec(compile(source,str(here/'runner.py'),'exec'),ns)
    retry=raw/'nemotron-b2/age-latejoin-retry';deadline=time.monotonic()+900
    print('Waiting for original automatic retry to finish; controller remains paused',flush=True)
    while not (retry/'client_health.json').exists():
        if time.monotonic()>deadline or ns['STOP']:raise TimeoutError('original retry did not settle')
        time.sleep(1)
    time.sleep(36)
    ns['pool']=raw/'nemotron-b1/servers/full-cpu16-duty0'
    env=os.environ.copy();env.update(PORT='8191',MAX_SESSIONS='5')
    record['corrected_started_wall']=time.time()
    dest=ns['measured'](2,env,dict(N=4,cores=16,duty=0,duration=420,start='late_join'),'age-latejoin-corrected')
    record.update(corrected_run_dir=str(dest) if dest else None,corrected_valid=bool(dest))
except Exception:
    record['error']=traceback.format_exc()
finally:
    try:
        check=psutil.Process(control.pid)
        if check.create_time()==created:check.send_signal(signal.SIGCONT);record['controller_resumed']=True
    except psutil.NoSuchProcess:record['controller_resumed']=False
    record['ended_wall']=time.time();(raw/'nemotron-b2/late_join_repair.json').write_text(json.dumps(record,indent=2)+'\n');print(record,flush=True)
