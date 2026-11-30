"""Compare committed text-token IDs for the same seeded input sessions."""
import base64,csv,gzip,json
from pathlib import Path

def sessions(path):
    with gzip.open(path/'sessions.csv.gz','rt') as f:return list(csv.DictReader(f))

def load_tokens(directory,ss):
    matched={};conflicts=[]
    for p in Path(directory).glob('compare-*.jsonl'):
        for line in p.open():
            r=json.loads(line)
            if r.get('kind')!='token' or r.get('source_input_seq') is None:continue
            rid=r['request_id']
            encoded=rid.split('.')[1] if rid.startswith('duplex-s.') else ''
            decoded=base64.urlsafe_b64decode(encoded+'='*(-len(encoded)%4)).decode() if encoded else rid
            ids=[s['sid_client'] for s in ss if s['sid_server']==decoded]
            if not ids:continue
            assert len(ids)==1,r
            key=(ids[0],int(r['source_input_seq']))
            if key in matched and matched[key]!=r['token']:conflicts.append(dict(key=key,before=matched[key],after=r['token']))
            matched[key]=r['token']
    return matched,conflicts

def compare(root,batch_tag='stretch-batch-n4',batch_tokens='batch'):
    root=Path(root);a=root/'stretch-scalar-n4';b=root/batch_tag
    sa,sb=sessions(a),sessions(b)
    inputs_a={s['sid_client']:(s['audio_source'],s['audio_offset_frames'],s['phase_offset']) for s in sa}
    inputs_b={s['sid_client']:(s['audio_source'],s['audio_offset_frames'],s['phase_offset']) for s in sb}
    ta,ca=load_tokens(root/'compare-tokens/scalar',sa);tb,cb=load_tokens(root/'compare-tokens'/batch_tokens,sb)
    both=ta.keys()&tb.keys();diff=[dict(client=k[0],seq=k[1],scalar=ta[k],batched=tb[k]) for k in sorted(both) if ta[k]!=tb[k]]
    run=json.loads((a/'run.json').read_text());real_frames=round(run['duration']/0.08) if 'duration' in run else 375
    coverage={}
    for sid in inputs_a:
        qa=sorted(seq for (s,seq) in ta if s==sid);qb=sorted(seq for (s,seq) in tb if s==sid)
        expected=set(range(qa[0],qa[0]+real_frames)) if qa else set()
        coverage[sid]=dict(scalar=len(qa),batched=len(qb),first_scalar=qa[0] if qa else None,first_batched=qb[0] if qb else None,missing_real_scalar=sorted(expected-set(qa)),missing_real_batched=sorted(expected-set(qb)))
    result=dict(input_identical=inputs_a==inputs_b,inputs=inputs_a,scalar_tokens=len(ta),batch_tokens=len(tb),compared=len(both),mismatches=len(diff),first_mismatches=diff[:20],conflicts=ca+cb,coverage=coverage)
    result['validated']=result['input_identical'] and len(sa)==len(sb)==4 and len(both)>=4*real_frames and not diff and not ca and not cb and all(v['first_scalar']==v['first_batched'] and not v['missing_real_scalar'] and not v['missing_real_batched'] for v in coverage.values())
    return result

if __name__=='__main__':
    import sys
    out=compare(Path(sys.argv[1]));print(json.dumps(out,indent=2))
