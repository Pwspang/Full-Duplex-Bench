#!/usr/bin/env python3
"""One GPU only: patched phases, matched N3/4/5 capacity, upward, repeats."""
import json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
CJ=sys.argv[1];PARENT=Path.home()/'fdb/capacity_runs/phase2/nemotron-bound';START=time.time();DEADLINE=time.monotonic()+max(0,float(os.getenv('BOUND_DEADLINE_WALL',str(time.time()+10540)))-time.time()-900)
assert json.loads((PARENT/'controls/decision.json').read_text())['performance_allowed']
assert json.loads((PARENT/'batch_audit_rewired.json').read_text())['validated']
prefix=(HERE/'perf_run.py').read_text();marker='\ntry:\n env='
assert marker in prefix
prefix=prefix.split(marker)[0]
def context(role):
 args=sys.argv;sys.argv=[str(HERE/'perf_run.py'),role,CJ]
 ctx={'__file__':str(HERE/'perf_run.py'),'__name__':'serial_'+role}
 exec(compile(prefix,str(HERE/'perf_run.py'),'exec'),ctx);sys.argv=args
 ctx['random_points']=[];return ctx
patched=context('patched');baseline=context('baseline');contexts=[patched,baseline]
signal.alarm(max(1,int(DEADLINE-time.monotonic())))
active=None;all_records=[];skipped=[]
def check():
 if time.monotonic()+360>DEADLINE:raise TimeoutError('allocation cleanup reserve reached')
def start(c,tag):
 global active
 check();assert active is None
 if c['ROLE']=='patched':os.environ['CAP_BATCH_PERCEPTION']='1'
 else:os.environ.pop('CAP_BATCH_PERCEPTION',None)
 os.environ.pop('CAP_COMPARE_DIR',None)
 c['warmed'].clear();active=c;c['env']=c['ns']['start_server'](tag,True)
 pool=c['ns']['pool'];py=c['PY'];base=c['BASE']
 c['threader']=subprocess.Popen([str(py),str(base/'capacity/phase2/nemotron/threads.py'),(pool/'server.pid').read_text().strip(),str(pool/'threads.jsonl')])
 c['ns']['dump'](pool/'variant.json',dict(role=c['ROLE'],ceiling=24,job=os.environ['SLURM_JOB_ID'],client_job=CJ,batch_flag=c['ROLE']=='patched',start_wall=time.time()))
def stop():
 global active
 if active is None:return
 c=active;thread=c.get('threader')
 if thread:
  thread.terminate()
  try:thread.wait(timeout=10)
  except subprocess.TimeoutExpired:thread.kill();thread.wait()
  c['threader']=None
 c['ns']['stop_server']();active=None
 c['ns']['dump'](c['ROOT']/'cleanup.json',dict(role=c['ROLE'],owned=c['ns']['owned'],launcher_stopped=True,thread_sampler_stopped=True,job=os.environ['SLURM_JOB_ID'],client_job=CJ,end_wall=time.time()))
def case(c,n,phase='random',seed=1):
 check();r=c['capacity'](n,phase,seed);r['role']=c['ROLE'];all_records.append(r)
 c['ns']['dump'](PARENT/'perf/serial_results.json',all_records)
 if phase=='random' and seed==1:c['random_points'].append(r)
 return r
def phase(c,n):check();c['phase_point'](n)
def coverage(c):
 import collections
 out=collections.Counter()
 for p in c['ROOT'].glob('servers/*/prof/steps-*.jsonl'):
  for line in p.open():
   try:r=json.loads(line)
   except ValueError:continue
   if r.get('mode')=='timer' and r['tag'].startswith('phase-n'):out[r['rows']]+=1
 return out

def repeats(c):
 passing=[r['N'] for r in c['random_points'] if r['pass_calls']==r['N']]
 knee=max(passing) if passing else None
 c['ns']['dump'](c['ROOT']/'knee.json',dict(knee=knee,random_points=c['random_points']))
 if knee is not None:
  case(c,knee,'aligned',1);case(c,knee+1,'aligned',1);case(c,knee,'random',2)
try:
 # Priority 1: genuine patched native phase coverage, before capacity sweeps.
 start(patched,'server-phases')
 for n in [1,2,3,4,5,6,7,8,9]:phase(patched,n)
 cov=coverage(patched)
 for row in range(1,9):
  if cov[row]<30:
   target=next((n for n in range(row,17) if n not in patched['phase_done']),None)
   if target is None:continue
   phase(patched,target);cov=coverage(patched)
 patched['ns']['dump'](patched['ROOT']/'phase_coverage.json',dict(cov))
 # Save identical seeded reply audio for an offline semantic comparison.
 patched['ns']['measure'](patched['env'],4,'semantic-fixed-n4',30,phase='aligned',seed=42,save_audio=4)
 # Priority 2: complete N3/4/5 on each side before widening the patched sweep.
 for n in [3,4,5]:case(patched,n)
 stop()
 start(baseline,'server-capacity')
 for n in [3,4,5]:case(baseline,n);phase(baseline,n)
 stop()
 # Priority 3: upward patched sweep, one point beyond first severe failure.
 start(patched,'server-upward')
 severe=any(r['pass_calls']==0 or (r['slope_max'] is not None and r['slope_max']>50) for r in patched['random_points'])
 for n in [6,8,10,12,16]:
  r=case(patched,n)
  if severe:break
  severe=r['pass_calls']==0 or (r['slope_max'] is not None and r['slope_max']>50)
 # Priority 4: alignment and second-seed checks.
 repeats(patched);stop()
 start(baseline,'server-repeats');repeats(baseline);stop()
except Exception:
 error=traceback.format_exc();print(error,flush=True);(PARENT/'perf/serial_failure.txt').write_text(error)
finally:
 stop()
 (PARENT/'perf/serial_cleanup.json').write_text(json.dumps(dict(start_wall=START,end_wall=time.time(),elapsed_s=time.time()-START,owned={c['ROLE']:c['ns']['owned'] for c in contexts},all_servers_stopped=active is None,job=os.environ['SLURM_JOB_ID'],client_job=CJ,skipped=skipped),indent=2)+'\n')
