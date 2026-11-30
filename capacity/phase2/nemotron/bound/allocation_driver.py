#!/usr/bin/env python3
"""Use the single existing 3h allocation, then restore sources and cancel it."""
import hashlib,json,os,re,subprocess,time,traceback
from pathlib import Path
BASE=Path.home()/'fdb';HERE=BASE/'capacity/phase2/nemotron/bound';ROOT=BASE/'capacity_runs/phase2/nemotron-bound';C=ROOT/'controls';PY=BASE/'omni-venv/bin/python'
jobs=json.loads((C/'owned_jobs.json').read_text());GJ,CJ=jobs['gpu_job'],jobs['client_job'];deadline=jobs['submitted_wall']+10800
result=dict(jobs=jobs,start_wall=time.time(),no_resubmission=True);active=None

def queue_check():
 q=subprocess.check_output(['squeue','-u',os.environ['USER'],'-h','-o','%i|%j|%T|%D|%b|%N'],text=True,timeout=30)
 count=0
 for line in q.splitlines():
  f=line.split('|');count+=int(f[3])*sum(map(int,re.findall(r'gpu(?::[^:,|]+)?:([0-9]+)',f[4])))
 with (C/'account-gpu-audit.jsonl').open('a') as f:f.write(json.dumps(dict(wall=time.time(),gpu_count=count,queue=q))+'\n')
 if count>3:raise RuntimeError(f'account GPU count {count} exceeds 3; stopping our allocation')

def stage(script,log,extra=None,timeout=0):
 global active
 env=os.environ.copy();env['PYTHONPATH']=str(BASE/'vllm-omni-cap');env['BOUND_DEADLINE_WALL']=str(deadline)
 if extra:env.update(extra)
 cmd=['srun','--input=none',f'--jobid={GJ}','--overlap','--cpu-bind=none','--ntasks=1','--cpus-per-task=32',str(PY),str(HERE/script)]
 if script=='run_perf_serial.py':cmd.append(CJ)
 start=time.time()
 with log.open('w') as f:
  active=subprocess.Popen(cmd,env=env,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
  while active.poll() is None:
   queue_check()
   if time.time()>deadline-180 or (timeout and time.time()-start>timeout):active.terminate();raise TimeoutError(script+' budget')
   time.sleep(20)
  rc=active.returncode;active=None
 assert rc==0,(script,rc)
 result[script]=dict(returncode=rc,elapsed_s=time.time()-start)

try:
 while not (C/'offline-fp32/complete.json').exists():queue_check();time.sleep(10)
 with (C/'gate.log').open('w') as f:subprocess.run([str(PY),str(HERE/'check_control_gate.py')],stdout=f,stderr=f,check=True)
 stage('run_perf_serial.py',ROOT/'perf/serial.log')
 assert json.loads((ROOT/'perf/serial_cleanup.json').read_text())['all_servers_stopped']
 if all((ROOT/f'perf/patched/semantic-fixed-n4/audio-s{i:05d}.wav').exists() for i in range(4)):
  stage('semantic_check.py',C/'semantic.log',timeout=600)
 else:result['semantic_skipped']='no complete patched reply audio'
except Exception:result['failure']=traceback.format_exc();print(result['failure'],flush=True)
finally:
 if active:
  active.terminate()
  try:active.wait(timeout=30)
  except subprocess.TimeoutExpired:active.kill();active.wait()
 subprocess.run(['scancel',GJ,CJ],check=False)
 for _ in range(30):
  q=subprocess.check_output(['squeue','-u',os.environ['USER'],'-h','-o','%i|%j|%T|%D|%b|%N'],text=True)
  remaining=[line for line in q.splitlines() if line.split('|')[0] in [GJ,CJ]]
  if not remaining:break
  time.sleep(2)
 result['remaining_owned_jobs']=remaining;result['queue_after']=q
 cap=BASE/'vllm-omni-cap'
 with (C/'restore.log').open('w') as f:
  for patch in ['counterfactual.patch','prof.patch']:
   rc=subprocess.run(['patch','-R','-d',str(cap),'-p1','-i',str(HERE/patch)],stdout=f,stderr=f).returncode
   result['restore_'+patch]=rc
 expected={}
 for manifest in ['patch_manifest.json','counterfactual_manifest.json']:
  for path,value in json.loads((HERE/manifest).read_text()).items():expected.setdefault(path,value['before_sha256'])
 expected.pop('vllm_omni/cap_bound.py',None)
 restored={path:dict(expected_sha256=h,actual_sha256=hashlib.sha256((cap/path).read_bytes()).hexdigest()) for path,h in expected.items()}
 result['source_restoration']=restored;result['all_source_hashes_match']=all(v['expected_sha256']==v['actual_sha256'] for v in restored.values());result['new_module_removed']=not (cap/'vllm_omni/cap_bound.py').exists();result['end_wall']=time.time()
 (C/'allocation_cleanup.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
