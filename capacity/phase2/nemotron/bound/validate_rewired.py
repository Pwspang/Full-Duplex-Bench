#!/usr/bin/env python3
"""Repeat only the genuinely batched half; preserve the fixed scalar reference."""
import json,os,signal,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
ns={'__file__':str(HERE/'run_bound.py'),'__name__':'rewired_helpers'}
exec(compile((HERE/'run_bound.py').read_text().split('\ntry:\n    if')[0],str(HERE/'run_bound.py'),'exec'),ns)
ROOT=ns['ROOT'];ns['points']=json.loads((ROOT/'points.json').read_text());started=time.time();result={}
signal.alarm(1200)
try:
 os.environ['CAP_COMPARE_DIR']=str(ROOT/'compare-tokens/batch-rewired')
 os.environ['CAP_BATCH_PERCEPTION']='1'
 env=ns['start_server']('compare-batch-rewired',True)
 ns['warm'](env,4)
 ns['measure'](env,4,'stretch-batch-rewired-n4',30,phase='aligned')
 from compare_tokens import compare
 result['parity']=compare(ROOT,batch_tag='stretch-batch-rewired-n4',batch_tokens='batch-rewired')
 ns['dump'](ROOT/'token_parity_rewired.json',result['parity'])
 print('PARITY_REWIRED',result['parity'],flush=True)
except Exception:
 result['failure']=traceback.format_exc();print(result['failure'],flush=True)
finally:
 ns['stop_server']()
 result.update(start_wall=started,end_wall=time.time(),owned=ns['owned'],launcher_stopped=ns['launcher'] is None)
 ns['dump'](ROOT/'rewired_cleanup.json',result)
