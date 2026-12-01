"""Validate measured coverage, attribution accounting, and observer controls."""
import ast
import json
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
summary = json.loads((root/'summary.json').read_text())
result = {}
for name in ('duopra','venus'):
    def rows(kind):
        return list(map(json.loads,(root/f'{name}-{kind}'/'chunks.jsonl').read_text().splitlines()))
    native, prof, control = rows('native'), rows('profile'), rows('control')
    assert len(native)==120
    assert [x['chunk'] for x in native]==list(range(120))
    byindex = {x['chunk']:x for x in native}
    selected = summary[name+'-profile']['captures']
    assert {s:sum(x['state']==s for x in selected) for s in ('listen','speak')} == dict(listen=10,speak=10)
    pindex = {x['chunk']:x for x in prof}
    matches = []
    for row in selected:
        assert row['kernels']==sum(p['kernels'] for p in row['phases'].values())
        assert 0 < row['kernel_busy_percent'] <= 100
        assert row['phases'].get('unattributed',{}).get('kernels',0)==0
        assert row['graph_launches']==0
        a,b = byindex[row['chunk']],pindex[row['chunk']]
        matches.append(all(a[k]==b[k] for k in ('state','text','text_tokens','speech_tokens')))
    controls = {}
    for state in ('listen','speak'):
        c = [x for x in control if x['state']==state]
        n = [byindex[x['chunk']] for x in c]
        exact = [all(a[k]==b[k] for k in ('state','text','text_tokens','speech_tokens')) for a,b in zip(n,c)]
        t,c0 = np.median([x['wall_ms'] for x in n]),np.median([x['wall_ms'] for x in c])
        controls[state] = dict(n=len(c),native_phase_timers_p50_ms=float(t),timers_off_p50_ms=float(c0),
            timers_change_percent=float((t/c0-1)*100),exact_output_matches=sum(exact))
    result[name] = dict(native_chunks=len(native),profiled_selected_chunks=len(selected),
        native_vs_profile_exact_outputs=sum(matches),kernel_attribution='all assigned; phase counts sum to chunk counts',
        graph_launches=0,control=controls,max_native_rtf=max(x['wall_ms']/1000 for x in native),
        max_native_lateness_ms=max(x['lateness_ms'] for x in native))
for p in Path(__file__).parent.glob('*.py'):
    ast.parse(p.read_text())
result['python_parse']='passed'
(root/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
