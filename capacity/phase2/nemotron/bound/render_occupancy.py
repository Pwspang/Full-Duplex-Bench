"""Render compact measured evidence; raw traces remain on the cluster."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent;D=json.loads((H/'occupancy_summary.json').read_text());M=json.loads((H/'occupancy_model_sizes.json').read_text())['groups']
F=json.loads((H/'occupancy_findings.json').read_text())
P=[]
def add(s=''):P.append(s)
def fmt(x,d=2):return '—' if x is None else f'{x:.{d}f}'
def weighted(stage,key,phase=None):
 total=n=0
 for row,d in stage['by_rows'].items():
  v=d['phases'].get(phase,{}).get(key) if phase else d.get(key)
  if v and v.get('n'):total+=v['mean']*v['n'];n+=v['n']
 return total/n if n else None

def resource(stage,st):
 group=M['stt_model.llm' if st=='0' else 'tts_model.tts_model.backbone'];ms=weighted(stage,'kernel_busy_ms','backbone');totalrows=sum(int(n)*d['wall_ms']['n'] for n,d in stage['by_rows'].items());count=sum(d['wall_ms']['n'] for d in stage['by_rows'].values());rows=totalrows/count
 bytes_read=group['numel']*(2 if st=='0' else 4);peak=438.9 if st=='0' else 109.7
 return dict(ms=ms,gb=bytes_read/1e9,tbs=bytes_read/ms/1e9,bw_pct=bytes_read/ms/1e9/1.79*100,tflops=2*group['matrix_numel']*rows/ms/1e9,compute_pct=2*group['matrix_numel']*rows/ms/1e9/peak*100,floor_ms=bytes_read/1.79e9,rows=rows)
add('| Capture | Device busy / idle % | Thinker / talker / codec busy % | Backbone BW % (thinker / talker) | Compute % (thinker BF16 / talker FP32) |')
add('|---|---:|---:|---:|---:|')
for tag,c in D.items():
 r=[resource(c['stages'][st],st) for st in ['0','1']]
 add(f"| {tag} | {fmt(c['device_busy_pct'])} / {fmt(c['device_idle_pct'])} | "+' / '.join(fmt(c['stages'][st]['busy_pct']) for st in ['0','1','2'])+' | '+' / '.join(fmt(x['bw_pct']) for x in r)+' | '+' / '.join(fmt(x['compute_pct']) for x in r)+' |')
add();add(F['verdict']);add()
add('All occupancy percentages above describe **CUPTI-profiled execution**. Busy means at least one recorded kernel interval is open; it does not measure SM utilization. Backbone BW/FLOP percentages are model-based estimates while those kernels run, and do not describe the whole device. Per-stage busy percentages overlap under MPS and must not be added.');add()
add('The replacement used GPU job 74299 and CPU-only client job 74300, one GPU on node07, 16 server physical cores plus separate client physical cores, MPS 100%, and the existing ceiling-12 deployment. Serving, phase-1 warm-up, and loadgen tools were reused: fdb_clips, random phase, seed 1, no jitter, four client workers, 95 seconds of real input and four seconds of paced-zero drain. Each case used a fresh server, throwaway N=1/target-N warm-up, a 12-second timer-only native window, then one ten-second CPU+CUDA profiler per stage engine. No other profiler ran.');add()
for tag,c in D.items():
 add(f"**{tag}: device timeline and clock validation.**")
 add()
 add(f"The common window is {c['window_s']:.3f} s, epoch μs [{c['window_epoch_us'][0]:.3f}, {c['window_epoch_us'][1]:.3f}], trimming 250 ms from both ends of the three-process intersection. Kineto baseTimeNanoseconds plus event timestamps align with independent per-step epoch/monotonic markers: "+'; '.join(f"stage {st}, median error {c['stages'][st]['clock_error_us'].get('p50',0):.2f} μs, maximum {c['stages'][st]['clock_error_us'].get('max',0):.2f} μs" for st in ['0','1','2'])+'.')
 add('Causal same-frame checks: '+ '; '.join(f"{edge}: {v['matched_frames']} matching frames, {v['violations_over_0_1ms']} violations beyond 0.1 ms" for edge,v in c['causal_clock_validation'].items())+'.')
 add(f"nvidia-smi utilization over the identical window: {c['nvidia_smi_util_pct'].get('mean',0):.2f}% mean ({c['nvidia_smi_util_pct']['n']} samples), versus {fmt(c['device_busy_pct'])}% kernel union. MPS time with exactly one/two/three stage processes busy: "+' / '.join(fmt(c['overlap_multiplicity_pct'].get(str(i),0))+'%' for i in [1,2,3])+'.')
 idle=c['idle'];add(f"Total kernel-idle time {idle['total_ms']:.2f} ms; gaps >1 ms: {idle['over_1ms']['count']}, totaling {idle['over_1ms']['total_ms']:.2f} ms; gaps >5 ms: {idle['over_5ms']['count']}, totaling {idle['over_5ms']['total_ms']:.2f} ms. Gap p50/p95/max: {idle['gaps_ms'].get('p50',0):.4f}/{idle['gaps_ms'].get('p95',0):.4f}/{idle['gaps_ms'].get('max',0):.4f} ms.")
 add()
 add('Native nvidia-smi utilization: '+fmt(c['native_nvidia_smi_util_pct']['mean'])+'%; profiled utilization: '+fmt(c['nvidia_smi_util_pct']['mean'])+'%. Minimum session age at the common capture start: '+fmt(c['min_session_age_s_at_common_window'])+' s.');add()
 add('| Stage | Native p50 ms | Profiled p50 ms | Change % | Profiled mean wall / thread CPU / kernel busy ms | Kernels / step | Graph GPU share % |')
 add('|---|---:|---:|---:|---:|---:|---:|')
 for st,label in [('0','Thinker'),('1','Talker'),('2','Codec')]:
  s=c['stages'][st];a=s['native_uninstrumented_wall_ms'].get('p50');b=s['profile_wall_ms'].get('p50');kb=weighted(s,'kernel_busy_ms');gb=weighted(s,'graph_busy_ms')
  add(f"| {label} | {fmt(a)} | {fmt(b)} | {fmt((b/a-1)*100 if a and b else None)} | {fmt(weighted(s,'wall_ms'))} / {fmt(weighted(s,'cpu_ms'))} / {fmt(kb)} | {fmt(weighted(s,'kernels'),1)} | {fmt(gb/kb*100 if kb else None)} |")
 add();add('These aggregate p50 changes include changes in batch composition. Actual-row conditioning follows; native latency is from the existing service trace with phase timing and CUPTI both off, at session ages 15 s until 0.5 s before timer-only sampling. Native thread CPU and phase details come from the subsequent 12-second timer-only window. CPU time can include spinning CUDA waits.');add()
 add('| Stage / rows | Steps profiled | Native / profiled wall p50 ms | Main-thread CPU mean ms | Kernel busy mean ms | Kernels / step | Main-thread sync API mean ms |')
 add('|---|---:|---:|---:|---:|---:|---:|')
 for st in ['0','1','2']:
  s=c['stages'][st]
  for row,d in s['by_rows'].items():
   native=s['native_uninstrumented_by_rows'].get(row,{}).get('p50')
   add(f"| {st} / {row} | {d['wall_ms']['n']} | {fmt(native)} / {fmt(d['wall_ms']['p50'])} | {d['cpu_ms']['mean']:.2f} | {d['kernel_busy_ms']['mean']:.2f} | {d['kernels']['mean']:.1f} | {d['runtime_sync_ms']['mean']:.2f} |")
 add();add('Native main-thread CPU per step mean: '+', '.join('stage '+st+' '+fmt(c['stages'][st]['native_cpu_ms']['mean'])+' ms' for st in ['0','1','2'])+'. Context flags have scheduling bits `flags & 7 == 0` (CUDA Auto) in all three stages; thread CPU includes spin waits, while off-CPU time includes blocking and descheduling.');add()
 add('Timer-only native phase means (wall / main-thread CPU ms), sampled before CUPTI: '+ '; '.join('stage '+st+': '+', '.join(p+' '+fmt(v['wall_ms']['mean'])+'/'+fmt(v['cpu_ms']['mean']) for p,v in c['stages'][st]['native_phases'].items()) for st in ['0','1'])+'; codec has no inner phase hook.');add()
 add('| Stage / phase | Exclusive host wall ms | Main-thread CPU ms | Kernel busy ms | Kernels / step |');add('|---|---:|---:|---:|---:|')
 for st in ['0','1','2']:
  s=c['stages'][st]
  for phase in sorted(set(p for d in s['by_rows'].values() for p in d['phases'])):
   add(f"| {st} / {phase} | {fmt(weighted(s,'wall_ms',phase))} | {fmt(weighted(s,'cpu_ms',phase))} | {fmt(weighted(s,'kernel_busy_ms',phase))} | {fmt(weighted(s,'kernels',phase),1)} |")
 add();add('Talker process-wide CUDA waits, including its non-main output thread: '+ '; '.join(x['name']+' '+fmt(x['total_ms']/x['count'])+' ms per call ('+str(x['count'])+' calls)' for x in c['stages']['1']['runtime_top15'] if 'Synchronize' in x['name'])+'. The row table counts main-thread APIs only; these process-wide waits can overlap the main engine step and GPU work.');add()
 add('Host phase times are exclusive if annotations nest. Kernel phases follow the launching CPU operation via CUPTI correlation IDs and the innermost phase annotation; asynchronous kernel execution can overlap host phases. Step CPU, kernel time, and synchronization time overlap and are not an additive decomposition.');add()
 add('| Backbone | Forward weights GB (0: BF16; 1: FP32) | Kernel busy ms / step | Weight-read floor ms | Weight BW TB/s (% of 1.79) | Logical TFLOP/s (% of dtype peak) |');add('|---|---:|---:|---:|---:|---:|')
 for st in ['0','1']:
  r=resource(c['stages'][st],st);add(f"| {st} | {r['gb']:.4f} | {r['ms']:.3f} | {r['floor_ms']:.3f} | {r['tbs']:.3f} ({r['bw_pct']:.1f}%) | {r['tflops']:.3f} ({r['compute_pct']:.2f}%) |")
 add();add('Largest device-kernel gaps and overlapping CPU activity (inclusive annotation/runtime overlap, not exclusive CPU execution):');add()
 for g in idle['largest'][:3]:
  add(f"- {g['duration_ms']:.3f} ms at epoch μs {g['start_epoch_us']:.3f}: "+'; '.join('stage '+st+': '+', '.join(x['name']+f" ({x['overlap_ms']:.3f} ms)" for x in [x for x in vals if not x['name'].startswith('CAP/step/')][:3]) for st,vals in g['cpu'].items())+'.')
 add()
 for st,label in [('0','thinker'),('1','talker'),('2','codec')]:
  add(f"Top {15 if st=='1' else 5} {label} kernels by summed GPU duration (entire process capture):");add();add('| Kernel | Calls | GPU ms |');add('|---|---:|---:|')
  for k in c['stages'][st]['top15'][:15 if st=='1' else 5]:add(f"| `{(k['name'] if len(k['name'])<=160 else k['name'][:130]+' … '+k['name'][-25:]).replace('|','/').replace('`','')}` | {k['count']} | {k['total_ms']:.3f} |")
  add()
add('Kernel signatures above are abbreviated; all stages’ full top-15 signatures and durations are in [occupancy_summary.json](occupancy_summary.json).');add()
add('Bandwidth uses exact checkpoint header counts: thinker forward 7,713,822,208 parameters / 15.427644416 GB BF16; talker Gemma forward 594,676,800 parameters / 2.378707200 GB FP32. Their embedding tables are bypassed by inputs_embeds; the talker dummy embedding, MoG head and codec are excluded from the backbone estimate. Bytes divided by the sum of per-step backbone kernel-busy unions estimates weight bandwidth. Actual DRAM traffic, cache residency, activation/KV traffic, quantization overhead and MPS interference are not hardware-counter measurements here. FLOPs use 2 × matrix parameters × logical rows; graph padding and non-matmul work make this a useful-work proxy, not an instruction count.');add()
add('The assumed thinker peak is **438.9 dense BF16 Tensor TFLOP/s with FP32 accumulation**, FMA counting as two operations, at GPU boost clock. The talker remains **FP32** in the inherited serving YAML, including the native Gemma backbone and MoG; its leading kernels are FP32 GEMV/elementwise, so its compute normalization uses **109.7 FP32 CUDA-core TFLOP/s**, not the BF16 Tensor peak. NVIDIA lists 438.9/877.9 dense/sparse for the Max-Q card in [RTX PRO Blackwell Architecture v1.1, Appendix A Table 4, pp. 46–48](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf). The same table lists 1.792 TB/s; percentages here use the requested rounded **1.79 TB/s**. Real clocks/power may be below the specified boost peak.');add()
add(F['caveats'])
(H/'GPU_OCCUPANCY.md').write_text('\n'.join(P)+'\n')
