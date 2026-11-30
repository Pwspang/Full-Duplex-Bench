#!/usr/bin/env python3
"""<=40 minute optional counterfactual, reusing the exact warm/load controllers."""
import json,os,signal,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
ns={'__file__':str(HERE/'run_bound.py'),'__name__':'counterfactual_helpers'}
exec(compile((HERE/'run_bound.py').read_text().split('\ntry:\n    if')[0],str(HERE/'run_bound.py'),'exec'),ns)
ROOT=ns['ROOT'];started=time.time();ns['points']=json.loads((ROOT/'points.json').read_text())
signal.alarm(2400)
result={}
try:
    os.environ['CAP_COMPARE_DIR']=str(ROOT/'compare-tokens/scalar')
    os.environ.pop('CAP_BATCH_PERCEPTION',None)
    env=ns['start_server']('compare-scalar',True)
    ns['warm'](env,4)
    ns['measure'](env,4,'stretch-scalar-n4',30,phase='aligned')
    ns['stop_server']()
    os.environ['CAP_COMPARE_DIR']=str(ROOT/'compare-tokens/batch')
    os.environ['CAP_BATCH_PERCEPTION']='1'
    env=ns['start_server']('compare-batch',True)
    ns['warm'](env,4)
    ns['measure'](env,4,'stretch-batch-n4',30,phase='aligned')
    from compare_tokens import compare
    result['parity']=compare(ROOT)
    ns['dump'](ROOT/'token_parity.json',result['parity'])
    print('PARITY',result['parity'],flush=True)
    # Performance collection is handled only by run_perf_serial.py,
    # which additionally requires the explicit batch/reuse audit.
    result['timing_trusted']=False

except Exception:
    result['failure']=traceback.format_exc();print(result['failure'],flush=True)
finally:
    ns['stop_server']()
    result.update(start_wall=started,end_wall=time.time(),elapsed_s=time.time()-started,owned=ns['owned'],launcher_stopped=ns['launcher'] is None)
    ns['dump'](ROOT/'counterfactual_cleanup.json',result)
