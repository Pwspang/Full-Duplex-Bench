#!/usr/bin/env python3
"""Reduce offline parity records without collapsing stream-age cases."""
import collections,json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]);out={}
for line in (root/'offline/metrics.jsonl').open():
 r=json.loads(line);out.setdefault(r['regime'],[]).append(r)
result={}
for regime,rows in out.items():
 d=dict(records=len(rows),by_session={},intermediate={},duplicate_copies_exact=all(r['duplicate_copies']['exact'] for r in rows))
 for sid in range(4):
  rr=[r for r in rows if r['session']==sid];s={}
  for key in ['repeat','batch','duplicate']:
   xs=[r['comparisons'][key] for r in rr];s[key]=dict(min_cosine=min(x['cosine'] for x in xs),max_abs=max(x['max_abs'] for x in xs),max_relative=max(x['max_relative'] for x in xs),max_rms=max(x['rms'] for x in xs),exact=sum(x['exact'] for x in xs),first_inexact=next((r['step'] for r in rr if not r['comparisons'][key]['exact']),None),first_below_threshold=next((r['step'] for r in rr if r['comparisons'][key]['cosine']<.9999),None))
   s[key]['rms_by_bin']=[dict(steps=[lo,hi],mean_rms=float(np.mean([r['comparisons'][key]['rms'] for r in rr if lo<=r['step']<=hi]))) for lo,hi in [(1,25),(26,75),(76,150),(151,250),(251,375)]]
  s['geometries_first_8']=[dict(step=r['step'],**r['geometry']) for r in rr[:8]]
  d['by_session'][sid]=s
 for name in rows[0]['stages']:
  d['intermediate'][name]={key:dict(min_cosine=min(r[key][name]['cosine'] for r in rows),max_abs=max(r[key][name]['max_abs'] for r in rows),max_rms=max(r[key][name]['rms'] for r in rows)) for key in ['stages','stage_noise']}
 cache=json.loads((root/f'offline/{regime}-cache-metrics.json').read_text())
 d['cache_lengths_exact']={key:all(r['tensors'][key]['perception_cache_last_channel_len']['exact'] for r in cache) for key in ['repeat','batch','duplicate']}
 d['cache_channel']={key:dict(max_abs=max(r['tensors'][key]['perception_cache_last_channel']['max_abs'] for r in cache),min_cosine=min(r['tensors'][key]['perception_cache_last_channel']['cosine'] for r in cache)) for key in ['repeat','batch','duplicate']}
 result[regime]=d
(root/'offline_detail.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:dict(records=v['records'],duplicate_copies_exact=v['duplicate_copies_exact'],cache_lengths_exact=v['cache_lengths_exact'],sessions={i:{key:{metric:data[metric] for metric in ['min_cosine','max_abs','max_rms','first_below_threshold']} for key,data in s.items() if key in ['repeat','batch','duplicate']} for i,s in v['by_session'].items()}) for k,v in result.items()},indent=2))
