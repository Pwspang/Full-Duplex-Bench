#!/usr/bin/env python3
"""Owned baseline/patched server; matched 120s capacity and native phase sweeps."""
import json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROLE,CJ=sys.argv[1:3];assert ROLE in ['baseline','patched']
PARENT=Path.home()/'fdb/capacity_runs/phase2/nemotron-bound'
assert json.loads((PARENT/'controls/decision.json').read_text())['performance_allowed'],'offline parity and scalar-noise gate is required'
assert json.loads((PARENT/'batch_audit_rewired.json').read_text())['validated'],'batch call and scalar-reuse proof is required'
os.environ.update(BOUND_RAW_ROOT=str(PARENT/'perf'/ROLE),BOUND_CEILING='24',BOUND_PORT='8194' if ROLE=='baseline' else '8193')
os.environ.pop('CAP_COMPARE_DIR',None)
if ROLE=='patched':os.environ['CAP_BATCH_PERCEPTION']='1'
else:os.environ.pop('CAP_BATCH_PERCEPTION',None)
args=sys.argv;sys.argv=[str(HERE/'run_bound.py'),CJ]
ns={'__file__':str(HERE/'run_bound.py'),'__name__':'perf_helpers'}
exec(compile((HERE/'run_bound.py').read_text().split('\ntry:\n    if')[0],str(HERE/'run_bound.py'),'exec'),ns)
sys.argv=args
ROOT=ns['ROOT'];PY=ns['PY'];BASE=ns['BASE'];started=time.time();threader=None;warmed=set();results=[]
signal.alarm(10200)
class PauseAfterPoint(Exception):pass
def checkpoint():
 if (ROOT/'pause_after_point').exists():raise PauseAfterPoint('requested between-point migration')
phase_done=set(json.loads((ROOT/'phase_points.json').read_text())) if (ROOT/'phase_points.json').exists() else set()
if (ROOT/'capacity_results.json').exists():results=json.loads((ROOT/'capacity_results.json').read_text())

def snapshot():
 pool=ns['pool'];paths=list((pool/'trace').glob('*.jsonl'))+[pool/n for n in ['host.jsonl','metrics.jsonl','gpu.csv','threads.jsonl']]
 return {p:p.stat().st_size for p in paths if p.exists()}
def samples(dest,before):
 time.sleep(.3)
 for p,offset in before.items():
  if p.parent.name=='trace':continue # exact per-load traces already copied by measure()
  with p.open('rb') as f:
   header=f.readline() if p.name=='gpu.csv' else b'';f.seek(offset);data=f.read();end=data.rfind(b'\n')+1
  (dest/p.name).write_bytes(header+data[:end])
 for name in ['gpu_anchor.json','server_anchor.json','gpu_capacity.json']:
  import shutil;shutil.copyfile(ns['pool']/name,dest/name)
def warm(n):
 if n in warmed:return
 ns['warm'](env,n);warmed.add(n);warmed.add(1)
def capacity(n,phase='random',seed=1):
 checkpoint()
 for candidate in [ROOT/f'capacity-n{n}-{phase}-s{seed}',ROOT/f'capacity-n{n}-{phase}-s{seed}-retry']:
  if (candidate/'perf_metrics.json').exists():
   old=json.loads((candidate/'perf_metrics.json').read_text())
   if old['validity']['valid']:return dict(N=n,phase=phase,seed=seed,path=str(candidate),valid=True,pass_calls=old['processing']['strict_pass_calls'],slope_max=old['processing']['slope_max'])
 warm(n)
 for attempt in [1,2]:
  tag=f'capacity-n{n}-{phase}-s{seed}'+('' if attempt==1 else '-retry')
  dest=ROOT/tag;before=snapshot();error=None
  try:ns['measure'](env,n,tag,120,phase=phase,seed=seed)
  except RuntimeError as exc:error=str(exc)
  if not (dest/'run.json').exists():raise RuntimeError(error or 'client produced no run')
  samples(dest,before)
  run=json.loads((dest/'run.json').read_text());valid=run['bound']['validity']
  run.update(server_pool=str(ns['pool']),api_pid=int((ns['pool']/'server.pid').read_text()),server_cpus=ns['CPUS'][:16],client_cpus=list(map(int,ns['CC'].split(','))),client_job=CJ,max_sessions=24,phase2_factors=dict(N=n,phase=phase,seed=seed,cores=16,duty=0,duration=120),performance_variant=ROLE)
  ns['dump'](dest/'run.json',run);ns['dump'](dest/'validity.json',valid)
  with (dest/'analysis.log').open('w') as f:
   subprocess.run([str(PY),str(BASE/'capacity/analysis/summarize_run.py'),str(dest),'--server-trace',str(dest/'trace'),'--samplers',str(dest)],stdout=f,stderr=f,check=True,timeout=300)
   subprocess.run([str(PY),str(BASE/'capacity/phase2/nemotron/metrics.py'),str(dest)],stdout=f,stderr=f,check=True,timeout=180)
   subprocess.run([str(PY),str(HERE/'perf_metrics.py'),str(dest)],stdout=f,stderr=f,check=True,timeout=180)
  m=json.loads((dest/'perf_metrics.json').read_text());item=dict(N=n,phase=phase,seed=seed,path=str(dest),valid=valid['valid'],pass_calls=m['processing']['strict_pass_calls'],slope_max=m['processing']['slope_max'])
  results.append(item);ns['dump'](ROOT/'capacity_results.json',results);print('CAPACITY',item,flush=True)
  if valid['valid']:return item
 raise RuntimeError('two invalid attempts: '+tag)
def phase_point(n):
 checkpoint()
 if n in phase_done:return
 warm(n)
 dest=ROOT/f'phase-n{n}'
 if dest.exists():
  archive=ROOT/'aborted';archive.mkdir(exist_ok=True);dest.rename(archive/f'{dest.name}-{time.time_ns()}')
 ns['measure'](env,n,f'phase-n{n}',45,'timer',phase='aligned',seed=1)
 phase_done.add(n);ns['dump'](ROOT/'phase_points.json',sorted(phase_done))

try:
 env=ns['start_server'](os.getenv('PERF_POOL_TAG','server'),True)
 pool=ns['pool'];ns['dump'](pool/'variant.json',dict(role=ROLE,ceiling=24,job=os.environ['SLURM_JOB_ID'],client_job=CJ,batch_flag=ROLE=='patched',source_patch_sha256=__import__('hashlib').sha256((HERE/'counterfactual.patch').read_bytes()).hexdigest()))
 threader=subprocess.Popen([str(PY),str(BASE/'capacity/phase2/nemotron/threads.py'),(pool/'server.pid').read_text().strip(),str(pool/'threads.jsonl')])
 ns_to_run=[3,4,5] if ROLE=='baseline' else [3,4,5,6,8,10,12,16]
 first_bad=None;random=[]
 for index,n in enumerate(ns_to_run):
  item=capacity(n);random.append(item)
  if n<=10:phase_point(n);phase_done.add(n)
  if first_bad is not None and index>first_bad:break
  if first_bad is None and (item['pass_calls']==0 or (item['slope_max'] is not None and item['slope_max']>50)):first_bad=index
 passing=[r['N'] for r in random if r['pass_calls']==r['N']]
 knee=max(passing) if passing else None
 ns['dump'](ROOT/'knee.json',dict(knee=knee,random_points=random,stop_rule='one grid point after first zero-pass or worst-session lag slope >50 ms/s'))
 if knee is not None:
  capacity(knee,'aligned',1);capacity(knee+1,'aligned',1);capacity(knee,'random',2)
 # Complete the actual-row phase coverage. Additional N=9/10 loads supply
 # 8-row cohorts when aligned traffic splits into a singleton and the rest.
 phase_ns=[1,2] if ROLE=='baseline' else [1,2,7,9]
 for n in phase_ns:
  if n not in phase_done:phase_point(n);phase_done.add(n)
except PauseAfterPoint as exc:
 print('PAUSED',str(exc),flush=True)
except Exception:
 error=traceback.format_exc();print(error,flush=True);(ROOT/'failure.txt').write_text(error)
finally:
 if threader:
  threader.terminate()
  try:threader.wait(timeout=10)
  except subprocess.TimeoutExpired:threader.kill();threader.wait()
 ns['stop_server']()
 ns['dump'](ROOT/'cleanup.json',dict(role=ROLE,start_wall=started,end_wall=time.time(),elapsed_s=time.time()-started,owned=ns['owned'],launcher_stopped=ns['launcher'] is None,thread_sampler_stopped=threader is None or threader.poll() is not None,job=os.environ['SLURM_JOB_ID'],client_job=CJ))
