#!/usr/bin/env python3
"""Validate fresh-session completion prefixes and causal stage timestamp order."""
import argparse,collections,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();root=Path(a.run)
sm=json.loads((root/'client/smoke.json').read_text());wanted={s['sid'] for s in sm['sessions'] if s.get('sid')};done=collections.defaultdict(dict);recv=collections.defaultdict(dict);duplicates=[]
for file in (root/'trace').glob('*.jsonl'):
    for line in file.open():
        r=json.loads(line);sid=r.get('sid')
        if sid not in wanted:continue
        if r['ev']=='ws_recv':recv[sid][r['seq']]=r['ts']
        elif r['ev']=='frame_done':
            key=(sid,str(r['stage']))
            if r['seq'] in done[key]:duplicates.append((sid,r['stage'],r['seq']))
            done[key][r['seq']]=r['ts']
errors=[];out=[]
for sid in sorted(wanted):
    counts={};virtual={}
    for stage in ('0','1','2'):
        rows=done[(sid,stage)];seqs=sorted(rows);counts[stage]=sum(k<len(recv[sid]) for k in seqs);virtual[stage]=sum(k>=len(recv[sid]) for k in seqs)
        if seqs!=list(range(len(seqs))):errors.append([sid,stage,'not contiguous from zero'])
        for seq,ts in rows.items():
            if seq>=len(recv[sid]):continue
            prior=recv[sid] if stage=='0' else done[(sid,str(int(stage)-1))]
            if seq not in prior:errors.append([sid,stage,seq,'missing preceding stage/input'])
            elif ts<prior[seq]:errors.append([sid,stage,seq,'causal timestamp violation',ts-prior[seq]])
    out.append(dict(sid=sid,received=len(recv[sid]),completed=counts,virtual_tail_completions=virtual))
report=dict(valid=not errors and not duplicates,duplicates=duplicates,errors=errors,sessions=out)
(root/'frame_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
raise SystemExit(0 if report['valid'] else 1)
