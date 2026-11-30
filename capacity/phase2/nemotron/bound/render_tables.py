#!/usr/bin/env python3
"""Render compact evidence tables; interpretation lives in THINKER_BOUND.md."""
import json,sys
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'fdb/capacity_runs/phase2/nemotron-bound'
d=json.loads((root/'bound_summary.json').read_text())
lines=[]
def table(headers,rows):
    lines.append('| '+' | '.join(headers)+' |');lines.append('| '+' | '.join('---' for _ in headers)+' |')
    for row in rows:lines.append('| '+' | '.join(f'{v:.3f}' if isinstance(v,float) else str(v) for v in row)+' |')
    lines.append('')
def mean(x):return x.get('mean',float('nan'))
lines+=['## Native timer captures','']
table(['Rows','Steps','Wall p50','Wall mean','Thread CPU','Host-read wall','Host-read CPU','CPU outside reads','CUDA event span'],[(n,r['wall_ms']['n'],r['wall_ms'].get('p50'),mean(r['wall_ms']),mean(r['cpu_ms']),mean(r['host_read_total_ms']),mean(r['host_read_cpu_total_ms']),mean(r['cpu_ms'])-mean(r['host_read_cpu_total_ms']),mean(r['event_ms'])) for n,r in d['timer'].items()])
lines+=['## Native phase captures (means, ms)','']
table(['Rows','Phase','Wall','Thread CPU','CUDA span'],[(n,p,mean(v['wall_ms']),mean(v['cpu_ms']),mean(v['event_ms'])) for n,r in d['timer'].items() for p,v in r['phases'].items()])
lines+=['## Profiler totals (means, ms)','']
selected={}
for n in range(1,6):
    cap=d['profiler'].get(f'clean-profiler-n{n}')
    if cap and str(n) in cap['by_rows']:selected[n]=(cap,cap['by_rows'][str(n)])
table(['Rows','Steps','Wall','Thread CPU','Kernel busy','Idle in CPU step','Host reads','Busy overlaps reads','Max idle gap','Gaps >10us'],[(n,r['wall_ms']['n'],mean(r['wall_ms']),mean(r['cpu_ms']),mean(r['kernel_busy_ms']),mean(r['gpu_idle_in_cpu_step_ms']),mean(r['host_read_ms']),mean(r['sync_gpu_busy_overlap_ms']),mean(r['largest_idle_gap_ms']),mean(r['idle_gaps_over_10us'])) for n,(cap,r) in selected.items()])
lines+=['## Profiler phases (means)','']
table(['Rows','Phase','Wall ms','Thread CPU ms','Kernels','Kernel busy ms','CUDA span ms','GPU gap ms','CPU-op union ms','Host read ms','Graph kernels ms'],[(n,p,mean(v['wall_ms']),mean(v['thread_cpu_ms']),mean(v['kernels']),mean(v['kernel_busy_ms']),mean(v['event_ms']),mean(v['gpu_gap_ms']),mean(v['cpu_op_union_ms']),mean(v['host_read_ms']),mean(v['graph_kernel_ms'])) for n,(cap,r) in selected.items() for p,v in r['phases'].items()])
lines+=['## Weight-bandwidth estimates','']
sizes=json.loads((root/'model_sizes.json').read_text())['groups']['backbone_forward'];byte_count=sizes['bf16_bytes'];params=sizes['matrix_numel']
table(['Rows','Backbone kernel ms','Weight bandwidth TB/s','Fraction of 1.79 TB/s','Logical-row TFLOP/s'],[(n,mean(r['phases']['backbone']['kernel_busy_ms']),byte_count/mean(r['phases']['backbone']['kernel_busy_ms'])/1e9,byte_count/mean(r['phases']['backbone']['kernel_busy_ms'])/1e9/1.79,2*params*n/mean(r['phases']['backbone']['kernel_busy_ms'])/1e9) for n,(cap,r) in selected.items()])
for n in [1,4]:
    if n not in selected:continue
    cap,r=selected[n];lines += [f'## Top 15 kernels, N={n}','']
    table(['Kernel (abbreviated; full name in JSON)','Total ms','Calls'],[(v['name'].replace('|','/').replace('\n',' ')[:160],v['total_ms'],v['count']) for v in cap['top15']])
    lines += [f'## CUDA APIs, N={n}','']
    table(['API','Total ms','Calls'],[(v['name'],v['total_ms'],v['count']) for v in cap.get('runtime_top15',[])])
(root/'report_tables.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
