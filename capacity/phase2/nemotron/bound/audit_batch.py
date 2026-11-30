#!/usr/bin/env python3
"""Prove one batch call per steady one-frame step and no scalar recompute."""
import base64,collections,csv,gzip,json,sys
from pathlib import Path
root=Path(sys.argv[1]);run=root/'stretch-batch-rewired-n4'
with gzip.open(run/'sessions.csv.gz','rt') as f:ss=list(csv.DictReader(f))
allowed={s['sid_server'] for s in ss}
def sid(rid):
 e=rid.split('.')[1];return base64.urlsafe_b64decode(e+'='*(-len(e)%4)).decode()
allrecords=[]
for p in (root/'compare-tokens/batch-rewired').glob('*.jsonl'):
 for line in p.open():allrecords.append(json.loads(line))
tokens=collections.defaultdict(list)
for r in allrecords:
 if r.get('kind')=='token' and sid(r['request_id']) in allowed:tokens[r['step']].append(r)
groups=collections.defaultdict(list);violations=[]
for r in allrecords:
 if r.get('kind')!='step_audit':continue
 ts=tokens.get(r['step'],[])
 if not ts or any(not 126<=int(t['source_input_seq'])<=375 for t in ts):continue
 n=len(ts);bs=r['batch_calls'];fs=r['frame_calls']
 ok=len(bs)==1 and bs[0]['entries']==n and len(fs)==n+1 and fs[0]['entries']==n and fs[0]['new_entries']==n and all(v['entries']==1 and v['new_entries']==0 for v in fs[1:])
 if not ok:violations.append(r)
 groups[n].append(dict(batch_calls=len(bs),entries=bs[0]['entries'] if bs else None,scalar_calls=len(fs)-1,new_entries=sum(v['new_entries'] for v in fs),prefill_flags=bs[0].get('prefill_flags') if bs else None))
result=dict(validated=bool(groups) and any(n>1 for n in groups) and not violations,steady_source_seq=[126,375],by_rows={str(n):dict(steps=len(rs),batch_calls_per_step=sorted(set(r['batch_calls'] for r in rs)),entries_per_batch=sorted(set(r['entries'] for r in rs)),scalar_cache_hits_per_step=sorted(set(r['scalar_calls'] for r in rs)),new_frames_per_step=sorted(set(r['new_entries'] for r in rs)),all_tagged_prefill=all(all(r['prefill_flags']) for r in rs)) for n,rs in groups.items()},violations=violations[:10],model_diagnostics=[r for r in allrecords if r.get('kind')=='model'])
(root/'batch_audit_rewired.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
