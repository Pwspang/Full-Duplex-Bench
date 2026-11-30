#!/usr/bin/env python3
"""Two identical scalar calls with fresh sessions and one warmed server."""
import json,os,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ['BOUND_RAW_ROOT']=str(Path.home()/'fdb/capacity_runs/phase2/nemotron-bound/controls')
os.environ['BOUND_CEILING']='5'
os.environ['CAP_BATCH_PERCEPTION']='0'
os.environ['CAP_COMPARE_DIR']=str(Path(os.environ['BOUND_RAW_ROOT'])/'compare-tokens/scalar-control')
ns={'__file__':str(HERE/'run_bound.py'),'__name__':'controls_helpers'}
exec(compile((HERE/'run_bound.py').read_text().split('\ntry:\n    if')[0],str(HERE/'run_bound.py'),'exec'),ns)
root=ns['ROOT'];result={}
try:
 env=ns['start_server']('scalar-control',True)
 ns['warm'](env,4)
 for i in [1,2]:ns['measure'](env,4,f'scalar-{i}',30,phase='aligned',seed=42,save_audio=4)
 from compare_tokens import sessions,load_tokens
 sa,sb=[sessions(root/f'scalar-{i}') for i in [1,2]]
 a,ca=load_tokens(root/'compare-tokens/scalar-control',sa);b,cb=load_tokens(root/'compare-tokens/scalar-control',sb)
 inputs=lambda ss:{s['sid_client']:[s['audio_source'],s['audio_offset_frames'],s['phase_offset']] for s in ss}
 common=a.keys()&b.keys();diff=[dict(client=k[0],seq=k[1],a=a[k],b=b[k]) for k in sorted(common) if a[k]!=b[k]]
 by={sid:dict(compared=sum(k[0]==sid for k in common),mismatches=sum(d['client']==sid for d in diff),first_difference=next((d['seq'] for d in diff if d['client']==sid),None)) for sid in inputs(sa)}
 result=dict(inputs_identical=inputs(sa)==inputs(sb),inputs=inputs(sa),a_tokens=len(a),b_tokens=len(b),compared=len(common),mismatches=len(diff),fraction=len(diff)/len(common),real_mismatches=sum(d['seq']<=375 for d in diff),by_session=by,conflicts=ca+cb,differences=diff,complete=len(a)==len(b)==len(common)==1700)
 result['valid']=result['complete'] and result['inputs_identical'] and not ca and not cb
 print('SCALAR_CONTROL',result,flush=True)
except Exception:result['failure']=traceback.format_exc();print(result['failure'],flush=True)
finally:
 ns['stop_server']();ns['dump'](root/'scalar_control.json',result);ns['dump'](root/'scalar_cleanup.json',dict(owned=ns['owned'],server_stopped=ns['launcher'] is None,end_wall=time.time()))
