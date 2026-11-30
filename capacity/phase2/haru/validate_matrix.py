#!/usr/bin/env python3
import collections,csv,itertools,json,gzip
from pathlib import Path
root=Path.home()/'fdb/capacity_runs/phase2'
fields=['block','N','phase','jitter','start','audio','duration_s','server_cores','contender_duty','seed']
def key(block,n,phase='aligned',jitter='none',start='simultaneous',audio='fdb_clips',duration=120,cores=16,duty=0,seed=1):return (block,int(n),phase,jitter,start,audio,float(duration),int(cores),float(duty),int(seed))
def fromrow(r):return key(r['block'],r['N'],r['phase'],r['jitter'],r['start'],r['audio'],r['duration_s'],r['server_cores'],r['contender_duty'],r['seed'])
expected={key('B1',n,phase,jitter,seed=seed) for n,phase,jitter,seed in itertools.product([40,44,48],['aligned','random'],['none','gauss:10','burst:10:200'],[1,2])}
expected|={key('B1x',40,audio='phase1_looped',seed=s) for s in [1,2]}
expected|={key('B1x',n,phase) for n,phase in itertools.product([24,32,36],['aligned','random'])}
expected|={key('B2',44,audio=a,duration=480) for a in ['busy','mostly_silent']}
expected.add(key('B2',44,start='late_join:300',duration=420))
for cores,duty in [(16,0),(4,0),(2,0),(1,0),(16,25),(16,50),(2,25)]:
    for n,seed in [(43,1),(44,1),(44,2)]:expected.add(key('B3',n,cores=cores,duty=duty,seed=seed))
observed=collections.defaultdict(list);issues=[];packet_sizes=collections.Counter()
for pool in ['haru-b1','haru-b2','haru-b3']:
    path=root/pool/'runs.csv'
    if not path.exists():continue
    with path.open() as f:
        for row in csv.DictReader(f):observed[fromrow(row)].append(row)
for factors,attempts in observed.items():
    if len(attempts)>2:issues.append(dict(factors=factors,issue='more than one retry'))
    if len(attempts)==2 and attempts[0]['valid']=='1':issues.append(dict(factors=factors,issue='retry after a valid attempt'))
    for attempt in attempts:
        if attempt['valid']!='1':continue
        dest=Path(attempt['run_dir'])
        for name in ['run.json','client_health.json','sessions.csv.gz','frames.csv.gz','outputs.csv.gz','summary.json','validity.json','compact_metrics.json']:
            if not (dest/name).exists():issues.append(dict(run=str(dest),issue='missing '+name))
        validity=json.loads((dest/'validity.json').read_text());meta=json.loads((dest/'run.json').read_text());metrics=json.loads((dest/'compact_metrics.json').read_text())
        if not validity['valid'] or validity['admitted']!=int(attempt['N']) or validity['errors'] or validity['residual_lateness_p99_ms']>2:issues.append(dict(run=str(dest),issue='stored validity mismatch'))
        if abs(meta['frame_ns']-400_000_000/3)>1 or meta['input_rate']!=24000 or meta['frame_samples']!=3200:issues.append(dict(run=str(dest),issue='native-frame settings mismatch'))
        bad_packets=0
        with gzip.open(dest/'outputs.csv.gz','rt',newline='') as stream:
            for packet in csv.DictReader(stream):
                size=int(packet['bytes']);packet_sizes[size]+=1
                bad_packets+=int(size!=6400 or packet.get('matching') not in ('verified_model_ordinal','explicit'))
        if bad_packets:issues.append(dict(run=str(dest),issue='non-native audio width or unsupported matching',count=bad_packets))
        audit=metrics['mapping_validation']
        for flag in ['completion_duplicates','nonprefix_sessions','causal_violations','wire_before_completion','wire_without_completion']:
            if audit.get(flag):issues.append(dict(run=str(dest),issue=flag,count=audit[flag]))
report=dict(received_audio_packet_sizes=dict(packet_sizes),expected_configurations=len(expected),observed_configurations=len(observed),attempts=sum(map(len,observed.values())),valid_attempts=sum(r['valid']=='1' for attempts in observed.values() for r in attempts),invalid_attempts=sum(r['valid']!='1' for attempts in observed.values() for r in attempts),missing=sorted(expected-set(observed)),unexpected=sorted(set(observed)-expected),issues=issues,counts_by_block=dict(collections.Counter(f[0] for f in observed)))
report['complete']=not report['missing'] and not report['unexpected'] and not report['issues']
(root/'haru-matrix-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));assert report['complete']
