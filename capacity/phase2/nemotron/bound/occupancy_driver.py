"""One allocation only; account audit, bounded capture, guaranteed restoration."""
import hashlib,json,os,re,signal,subprocess,sys,time,traceback
from pathlib import Path
B=Path.home()/'fdb';H=B/'capacity/phase2/nemotron/bound';R=B/'capacity_runs/phase2/nemotron-bound/occupancy12';PY=B/'omni-venv/bin/python';GJ,CJ=sys.argv[1:3];active=None;out=dict(gpu_job=GJ,client_job=CJ,no_resubmission=True,start_wall=time.time())
def audit():
 q=subprocess.check_output(['squeue','-u',os.environ['USER'],'-h','-o','%i|%j|%T|%D|%b|%N'],text=True);n=0
 for line in q.splitlines():
  f=line.split('|');n+=int(f[3])*sum(map(int,re.findall(r'gpu(?::[^:,|]+)?:([0-9]+)',f[4])))
 with (R/'account_gpu_audit.jsonl').open('a') as f:f.write(json.dumps(dict(wall=time.time(),gpu_count=n,queue=q))+'\n')
 assert n<=3,n
try:
 assert json.loads((R/'preflight.json').read_text())['passed'],'patched imports/deploy preflight required'
 audit()
 for j in [GJ,CJ]:
  text=subprocess.check_output(['scontrol','show','job',j,'-o'],text=True)
  with (R/'jobs.txt').open('a') as f:f.write(text)
  assert 'TimeLimit=01:30:00' in text and 'Restarts=0' in text

 prefix=['srun','--input=none',f'--jobid={GJ}','--overlap','--cpu-bind=none','--ntasks=1','--cpus-per-task=32']
 query="nvidia-smi --query-gpu=name,uuid,memory.total,power.limit,clocks.max.sm,clocks.max.memory --format=csv; command -v nsys; command -v ncu; command -v dcgmi; true"
 with (R/'hardware.txt').open('w') as f:subprocess.run(prefix+['bash','-c',query],stdout=f,stderr=f)
 env=os.environ.copy();env['PYTHONPATH']=str(B/'vllm-omni-cap')
 with (R/'capture.log').open('w') as f:
  active=subprocess.Popen(prefix+[str(PY),str(H/'run_occupancy.py'),CJ],env=env,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
  while active.poll() is None:
   audit()
   if time.time()-out['start_wall']>4500:active.terminate();raise TimeoutError('75 minute collection budget')
   time.sleep(20)
  out['capture_exit']=active.returncode;active=None
 if (R/'capture_failure.txt').exists():out['failure']=(R/'capture_failure.txt').read_text()
except Exception:out['failure']=traceback.format_exc();print(out['failure'],flush=True)
finally:
 if active:
  active.terminate()
  try:active.wait(timeout=40)
  except subprocess.TimeoutExpired:active.kill();active.wait()
 subprocess.run(['scancel',GJ,CJ],check=False)
 for _ in range(30):
  q=subprocess.check_output(['squeue','-u',os.environ['USER'],'-h','-o','%i|%j|%T|%D|%b|%N'],text=True);remaining=[l for l in q.splitlines() if l.split('|')[0] in [GJ,CJ]]
  if not remaining:break
  time.sleep(2)
 out['remaining_owned_jobs']=remaining;out['queue_after']=q
 C=B/'vllm-omni-cap';manifest=R/'original_hashes.json';out['restored']={}
 if manifest.exists():
  import shutil
  for p,h in json.loads(manifest.read_text()).items():
   shutil.copyfile(R/'originals'/p,C/p);out['restored'][p]=dict(expected=h,actual=hashlib.sha256((C/p).read_bytes()).hexdigest())
  (C/'vllm_omni/cap_bound.py').unlink(missing_ok=True)
 out['all_hashes_match']=all(x['actual']==x['expected'] for x in out['restored'].values());out['module_removed']=not(C/'vllm_omni/cap_bound.py').exists();out['end_wall']=time.time()
 (R/'cleanup.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
