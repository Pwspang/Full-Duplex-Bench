"""Reduce native timers and correlation-attributed CUPTI traces; retain raw traces remotely."""
import collections
import csv
import json
from pathlib import Path
import sys
import numpy as np


def stats(xs):
    if not xs:
        return {'n': 0}
    return dict(n=len(xs), mean=float(np.mean(xs)), p50=float(np.median(xs)),
                p95=float(np.percentile(xs, 95)), max=float(max(xs)))


def union_ms(events):
    result = 0
    end = -float('inf')
    for a, b in sorted((e['ts'], e['ts']+e['dur']) for e in events):
        result += max(0, b-max(a,end))
        end = max(end,b)
    return result/1000


def main():
    root = Path(sys.argv[1])
    result = {}
    for directory in sorted(root.glob('*')):
        if not (directory/'chunks.jsonl').exists():
            continue
        rows = [json.loads(x) for x in (directory/'chunks.jsonl').read_text().splitlines()]
        for row in rows:
            for key in ('wall_ms','cpu_ms'):
                row['other_'+key] = row[key]-sum(p['exclusive_'+key] for p in row['phases'])
            row['decode_host_ms'] = sum(p['wall_ms'] for p in row['phases'] if p['phase'] in ('decode_feed','sampling'))
            row['decode_span_ms'] = sum(p['cuda_span_ms'] for p in row['phases'] if p['phase'] in ('decode_feed','sampling'))
            row['real_time_factor'] = row['wall_ms']/1000
        fields = ['chunk','state','wall_ms','real_time_factor','cpu_ms','cuda_span_ms','text_tokens',
                  'speech_tokens','lateness_ms','profiled','allocated_bytes','reserved_bytes']
        with (directory/'chunk-summary.csv').open('w') as f:
            writer = csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        metadata = json.loads((directory/'metadata.json').read_text())
        top = collections.defaultdict(lambda: dict(ms=0, calls=0))
        captures = []
        selected_traces = sorted([p for state in ('listen','speak')
            for p in sorted(directory.glob(f'chunk-*-{state}.json'))[:10]])
        for trace in selected_traces:
            print(trace, flush=True)
            raw = json.loads(trace.read_text())
            events = [x for x in raw['traceEvents'] if x.get('ph') == 'X' and 'dur' in x]
            ranges = [x for x in events if x.get('name','').startswith('fdb_phase|')]
            chunk = next(x for x in events if x.get('name','').startswith('fdb_chunk|'))
            index = int(chunk['name'].split('|')[-1])
            row = next(x for x in rows if x['chunk'] == index)
            runtime_all = [x for x in events if x.get('cat') in ('cuda_runtime','cuda_driver')]
            correlation = {x.get('args',{}).get('correlation'): x for x in runtime_all}
            def within_chunk(x):
                return x is not None and chunk['ts'] <= x['ts'] < chunk['ts']+chunk['dur']
            # Profiler shutdown has synchronization APIs outside the measured chunk.
            runtime = [x for x in runtime_all if within_chunk(x) and
                       (x['pid'],x['tid']) == (chunk['pid'],chunk['tid'])]
            kernels = [x for x in events if x.get('cat') == 'kernel' and
                       within_chunk(correlation.get(x.get('args',{}).get('correlation')))]
            phases = collections.defaultdict(list)
            owner_cache = {}
            def owner(launch):
                if launch is None:
                    return 'unattributed'
                if id(launch) in owner_cache:
                    return owner_cache[id(launch)]
                matches = [r for r in ranges if r['tid']==launch['tid'] and
                    r['ts'] <= launch['ts'] <= r['ts']+r['dur']]
                name = min(matches, key=lambda x:x['dur'])['name'].split('|')[1] if matches else 'other'
                owner_cache[id(launch)] = name
                return name
            graph_calls = sum('GraphLaunch' in x['name'] for x in runtime)
            dtoh = [correlation.get(x.get('args',{}).get('correlation')) for x in events
                    if x.get('cat')=='gpu_memcpy' and 'DtoH' in x['name']]
            dtoh = [x for x in dtoh if within_chunk(x) and
                    (x['pid'],x['tid']) == (chunk['pid'],chunk['tid'])]
            for kernel in kernels:
                launch = correlation.get(kernel.get('args',{}).get('correlation'))
                phases[owner(launch)].append(kernel)
                top[kernel['name']]['ms'] += kernel['dur']/1000
                top[kernel['name']]['calls'] += 1
            phase_data = {}
            for name in set(phases) | {x['phase'] for x in row['phases']}:
                timers = [x for x in row['phases'] if x['phase']==name]
                api = [x for x in runtime if owner(x)==name]
                reads = [x for x in dtoh if owner(x)==name]
                waits = reads + [x for x in api if 'Synchronize' in x['name']]
                phase_data[name] = dict(kernels=len(phases[name]), kernel_busy_ms=union_ms(phases[name]),
                    exclusive_wall_ms=sum(x['exclusive_wall_ms'] for x in timers),
                    exclusive_cpu_ms=sum(x['exclusive_cpu_ms'] for x in timers),
                    cuda_span_ms=sum(x['cuda_span_ms'] for x in timers),
                    sync_api_ms=union_ms([x for x in api if 'Synchronize' in x['name']]),
                    dtoh_api_ms=union_ms(reads), identified_wait_ms=union_ms(waits),
                    memcpy_api_ms=union_ms([x for x in api if 'Memcpy' in x['name']]))
            phase_data.setdefault('other', dict(kernels=0,kernel_busy_ms=0))
            phase_data['other'].update(
                exclusive_wall_ms=row['wall_ms']-sum(p['exclusive_wall_ms'] for p in row['phases']),
                exclusive_cpu_ms=row['cpu_ms']-sum(p['exclusive_cpu_ms'] for p in row['phases']))
            busy = union_ms(kernels)
            decode = phases['decode_backbone']
            decode_calls = [x for x in row['phases'] if x['phase']=='decode_backbone']
            # Only matrix weights read by Qwen backbone forward; excludes embeddings and LM head.
            matrix = [(n,c,b) for n,c,b,d in metadata['weights'] if n.startswith('model.layers.') and
                      any(k in n for k in ('q_proj.weight','k_proj.weight','v_proj.weight','o_proj.weight',
                                           'gate_proj.weight','up_proj.weight','down_proj.weight'))]
            weight_bytes = sum(c*b for n,c,b in matrix)*len(decode_calls)
            flops = 2*sum(c for n,c,b in matrix)*sum(x.get('rows') or 1 for x in decode_calls)
            decode_ms = union_ms(decode)
            bw = weight_bytes/(decode_ms/1000)/1e12 if decode_ms else None
            tflops = flops/(decode_ms/1000)/1e12 if decode_ms else None
            captures.append(dict(chunk=index,state=row['state'],wall_ms=row['wall_ms'],cpu_ms=row['cpu_ms'],
                kernel_busy_ms=busy,kernel_busy_percent=100*busy/row['wall_ms'],kernels=len(kernels),
                graph_launches=graph_calls,phases=phase_data,decode_calls=len(decode_calls),
                decode_weight_bytes=weight_bytes,decode_TBs=bw,decode_bw_percent=bw/1.79*100 if bw else None,
                decode_TFLOPs=tflops,decode_compute_percent=tflops/438.9*100 if tflops else None))
            del raw, events
        groups = {}
        native_path = root / directory.name.replace('-profile','-native') / 'chunks.jsonl'
        reference = {x['chunk']:x for x in map(json.loads,native_path.read_text().splitlines())} if native_path.exists() else {}
        for state in ('listen','speak'):
            native = [x for x in rows if x['state']==state and not x['profiled']]
            profiled = [x for x in captures if x['state']==state]
            phase_names = sorted({p['phase'] for x in native for p in x['phases']})
            groups[state] = dict(native={k:stats([x[k] for x in native]) for k in
                ('wall_ms','cpu_ms','cuda_span_ms','text_tokens','speech_tokens','lateness_ms','other_wall_ms','other_cpu_ms','decode_host_ms','decode_span_ms')},
                profiled={k:stats([x[k] for x in profiled if x.get(k) is not None]) for k in
                    ('wall_ms','cpu_ms','kernel_busy_ms','kernel_busy_percent','kernels','decode_bw_percent','decode_compute_percent')},
                native_phases={name:{key:stats([sum(p[key] for p in x['phases'] if p['phase']==name) for x in native])
                    for key in ('exclusive_wall_ms','exclusive_cpu_ms','cuda_span_ms')} for name in phase_names},
                profiled_phases={name:{key:stats([x['phases'].get(name,{}).get(key,0) for x in profiled])
                    for key in ('exclusive_wall_ms','exclusive_cpu_ms','kernel_busy_ms','kernels','sync_api_ms','dtoh_api_ms','identified_wait_ms','memcpy_api_ms')}
                    for name in sorted({name for x in profiled for name in x['phases']})})
            matched = [reference[x['chunk']] for x in profiled if x['chunk'] in reference and reference[x['chunk']]['state']==state]
            groups[state]['matched_native_wall_ms'] = stats([x['wall_ms'] for x in matched])
            groups[state]['matched_native_tokens'] = [dict(chunk=x['chunk'],text_tokens=x['text_tokens'],speech_tokens=x['speech_tokens']) for x in matched]
            if native and native[0]['phases']:
                estimates = {}
                for quantile in (50,95):
                    t = float(np.percentile([x['wall_ms'] for x in native],quantile))
                    representative = min(native,key=lambda x:abs(x['wall_ms']-t))
                    d = representative['decode_span_ms']
                    residual = t-d
                    estimates[str(quantile)] = dict(chunk=representative['chunk'],total_ms=t,
                        decode_ms=d,residual_ms=residual,serial=int(1000//t),
                        batched=int(max(0,(1000-d)//residual)) if residual>0 else None)
                groups[state]['session_estimates'] = estimates
        result[directory.name] = dict(groups=groups,captures=captures,
            memory={key:max(x[key] for x in rows) for key in ('allocated_bytes','reserved_bytes','peak_allocated_bytes','peak_reserved_bytes')},
            top10=sorted([dict(name=k,**v) for k,v in top.items()],key=lambda x:-x['ms'])[:10])
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
