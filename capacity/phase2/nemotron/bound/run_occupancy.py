"""Fresh native-before-CUPTI captures; three engines share a ten-second trigger."""
import csv,gzip,json,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
H=Path(__file__).resolve().parent;B=Path.home()/'fdb';R=B/'capacity_runs/phase2/nemotron-bound/occupancy12';CJ=sys.argv[1]
deploy=B/'vllm-omni-cap/capacity/serving/deploy/nemotron_duplex_12.yaml'
assert deploy.is_file(),deploy
os.environ.update(BOUND_RAW_ROOT=str(R),BOUND_CEILING='12',BOUND_PORT='8193',DEPLOY_CONFIG=str(deploy))
ns={'__file__':str(H/'run_bound.py'),'__name__':'occupancy_helpers'}
exec(compile((H/'run_bound.py').read_text().split('\ntry:\n    if')[0],str(H/'run_bound.py'),'exec'),ns)
signal.alarm(4800);PY=ns['PY'];captures=[];threader=None

def control(tag,mode):
 p=ns['pool']/'prof';x=dict(tag=tag,mode=mode,limit=100000,profile_duration_s=10)
 ns['dump'](p/'control.tmp',x);(p/'control.tmp').replace(p/'control.json')
def capture(n,batched):
 global threader
 tag=('patched' if batched else 'scalar')+f'-n{n}'
 if batched:os.environ['CAP_BATCH_PERCEPTION']='1'
 else:os.environ.pop('CAP_BATCH_PERCEPTION',None)
 os.environ.pop('CAP_COMPARE_DIR',None)
 env=ns['start_server'](tag,True);pool=ns['pool'];print('SERVER',tag,flush=True)
 threader=subprocess.Popen([str(PY),str(B/'capacity/phase2/nemotron/threads.py'),(pool/'server.pid').read_text().strip(),str(pool/'threads.jsonl')])
 ns['warm'](env,1);ns['warm'](env,n)
 dest=R/tag;before={p:p.stat().st_size for p in (pool/'trace').glob('*.jsonl')}
 cmd=ns['PREFIX']+[str(PY),str(B/'capacity/loadgen/run_load.py'),'--model','nemotron','--url','ws://127.0.0.1:8193/v1/realtime?duplex=1','--sessions',str(n),'-P','4','--client-cpus',ns['CC'],'--duration','95','--audio','fdb_clips','--cache',str(B/'capacity/cache'),'--phase','random','--send-jitter','none','--seed','1','--drain-s','4','--idle-check','off','--output',str(dest),'--save-audio-sessions','0']
 windows={};control('', 'off');t=time.monotonic()
 with (pool/'capture.client.log').open('w') as f:
  client=subprocess.Popen(cmd,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
  time.sleep(37)
  windows['native']={'start_mono_ns':time.perf_counter_ns(),'start_wall_ns':time.time_ns()};control(tag+'-native','timer');time.sleep(12);control('','off');windows['native']['end_mono_ns']=time.perf_counter_ns()
  time.sleep(3)
  windows['profile']={'trigger_mono_ns':time.perf_counter_ns(),'trigger_wall_ns':time.time_ns()};control(tag+'-profile','profiler')
  time.sleep(15)
  for _ in range(90):
   files=list((pool/'prof').glob('capture_done-*.jsonl'))
   if len(files)==3:break
   if client.poll() is not None:break
   time.sleep(1)
  windows['profile']['done_files']=[str(p) for p in files]
  rc=client.wait(timeout=180)
 control('','off');time.sleep(.5)
 (dest/'trace').mkdir(exist_ok=True)
 for p in (pool/'trace').glob('*.jsonl'):
  with p.open('rb') as f,(dest/'trace'/p.name).open('wb') as out:f.seek(before.get(p,0));shutil.copyfileobj(f,out)
 with gzip.open(dest/'sessions.csv.gz','rt') as f:sessions=list(csv.DictReader(f))
 with gzip.open(dest/'frames.csv.gz','rt') as f:frames=list(csv.DictReader(f))
 import numpy as np
 validity=dict(client_exit=rc,admitted=sum(bool(s['sid_server']) for s in sessions),errors=[s['errors'] for s in sessions if json.loads(s['errors'])],send_lateness_p99_ms=float(np.percentile([int(r['send_lateness_ns'])/1e6 for r in frames],99)),session_starts=[int(s['start'])+int(s['phase_offset']) for s in sessions])
 record=dict(tag=tag,n=n,batched=batched,pool=str(pool),windows=windows,validity=validity,client_command=cmd,server_cpus=ns['CPUS'][:16],client_cpus=ns['CC'],end_wall=time.time())
 ns['dump'](dest/'capture.json',record);captures.append(record);ns['dump'](R/'captures.json',captures);print('CAPTURE',tag,validity,flush=True)
 assert rc==0 and validity['admitted']==n and not validity['errors'],validity
 assert len(files)==3,('missing stage captures',files)
 threader.terminate();threader.wait(timeout=10);threader=None;ns['stop_server']()
try:
 capture(8,True)
 capture(10,True)
 capture(4,False)
except Exception:
 (R/'capture_failure.txt').write_text(traceback.format_exc());print(traceback.format_exc(),flush=True)
 raise
finally:
 if threader:threader.terminate();threader.wait(timeout=10)
 ns['stop_server']();ns['dump'](R/'capture_cleanup.json',dict(owned=ns['owned'],all_servers_stopped=ns['launcher'] is None,end_wall=time.time()))
