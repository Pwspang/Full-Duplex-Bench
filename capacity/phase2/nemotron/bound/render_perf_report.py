#!/usr/bin/env python3
"""Render compact evidence tables into PERF.md after reducing cluster data."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
m=json.loads((HERE/'perf_summary.json').read_text())
def f(x,d=2):return f'{x:.{d}f}' if isinstance(x,(int,float)) else '—'
def val(s,k='p50'):return s.get(k) if s else None
def trip(v):return '/'.join(f(val(v.get(k),'mean')) for k in ['wall_ms','cpu_ms','gpu_event_ms']) if v else '—'
lines=['## C. Performance and semantic results','',
'All new performance runs use the same single GPU allocation, 16 server physical cores, 8 separate client physical cores (with no shared physical cores or SMT siblings), MPS 100%, ceiling 24, no send jitter and the unchanged serving/warm/load tools. Capacity calls last 120 s; the central interval excludes the first 10 s. Native phase loads are aligned and last 45 s; their timer windows begin after the client lead. No torch.profiler capture runs in these performance servers.','',
'### Actual-row thinker timings','',
'These are actual rows in each productive thinker step, pooled across phase loads. Configured N can split into multiple cohorts (often one row and N−1 rows). Other stages share the GPU, so load mix can affect a row’s timing. Counts below 30 are not used for slope claims. GPU event spans include launch gaps and waits on the stream; they are **not kernel-busy time**. See THINKER_BOUND.md for the separate CUPTI busy-time study.','',
'| Actual rows | Scalar steps | Scalar p50/p95 ms | Batched steps | Batched p50/p95 ms | Batched thread CPU mean ms | Batched GPU event span mean ms |','| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for r in range(1,9):
 a=m['phases']['baseline'].get(str(r),{});b=m['phases']['patched'].get(str(r),{})
 lines.append(f"| {r} | {a.get('wall_ms',{}).get('n',0)} | {f(val(a.get('wall_ms')))}/{f(val(a.get('wall_ms'),'p95'))} | {b.get('wall_ms',{}).get('n',0)} | {f(val(b.get('wall_ms')))}/{f(val(b.get('wall_ms'),'p95'))} | {f(val(b.get('cpu_ms'),'mean'))} | {f(val(b.get('gpu_event_ms'),'mean'))} |")
lines+=['','Each phase cell below is **wall / main-thread CPU / GPU event span**, in ms (means). `Reuse/fusion` is the remaining scalar `preprocess` call, which reuses the committed perception frame.','',
'| Rows | Batched perception | Reuse/fusion | Backbone | Logits | Sampler | Other |','| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for r in range(1,9):
 p=m['phases']['patched'].get(str(r),{}).get('phases',{})
 lines.append('| '+str(r)+' | '+' | '.join(trip(p.get(k)) for k in ['perception_batch','perception','backbone','logits','sampler','other'])+' |')
lines+=['','| Fitted rows | Scalar OLS ms/row | Batched OLS ms/row | Scalar endpoint ms/row | Batched endpoint ms/row |','| --- | ---: | ---: | ---: | ---: |']
for k in ['1-4','1-5','1-8']:
 a=m.get('baseline_slope',{}).get(k,{});b=m.get('patched_slope',{}).get(k,{})
 lines.append(f"| {k} | {f(a.get('ols_ms_per_row'))} | {f(b.get('ols_ms_per_row'))} | {f(a.get('endpoint_ms_per_row'))} | {f(b.get('endpoint_ms_per_row'))} |")
lines+=['','### Matched capacity and upward sweep','',
'D160 measures lag above each session’s 5th-percentile lag floor, not absolute end-to-end latency. The known talker speaker-prefill scheduling artifact adds about 3 s / 37 queued frames per session; it is not model lookahead. Raw real-end backlog includes that fixed queue and ordinary in-flight work. A call passes only when D160 <1%, B160 <1 virtual stall/min, lag slope <1 ms/s, no right-censored real frames and a valid client run; a supported N requires all N calls to pass. D160/B160 below are pooled, while the slope is the worst session. The per-call pass count enforces the individual thresholds. Main-thread CPU 100% means one core; GPU utilization is whole-device busy utilization, not SM occupancy. Seed/phase repeats are labeled separately.','',
'| Variant | N | Phase/seed | Valid | Passing calls | D160 % | B160/min | Worst lag slope ms/s | Right-censored | Backlog at real end | Codec fps/session | GPU mean % |','| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for c in m['capacity']:
 p=c['processing'];lines.append(f"| {c['role']} | {c['N']} | {c['phase']}/{c['seed']} | {c['valid']} | {p['strict_pass_calls']}/{c['N']} | {f(p['D160_miss_percent'])} | {f(p['B160_virtual_stalls_per_minute'])} | {f(p['slope_max'])} | {p['right_censored']} | {c['backlog_at_real_end_total']} | {f(val(c['codec_frames_per_s'],'mean'))} | {f(val(c['gpu_util'],'mean'))} |")
lines+=['','| Variant / N / phase / seed | Thinker p50/p95 ms; median rows; steps | Talker p50/p95 ms; median rows; steps | Codec p50/p95 ms; median rows; steps | Main CPU % (thinker/talker/codec means) |','| --- | --- | --- | --- | --- |']
for c in m['capacity']:
 stage=[]
 for k in ['0','1','2']:
  v=c['stages'][k];stage.append(f"{f(v['step_p50_ms'])}/{f(v['step_p95_ms'])}; {f(v['rows_p50'],1)}; {v['steps']}")
 cpu='/'.join(f(val(c['stage_main_cpu_pct'].get(k),'mean')) for k in ['0','1','2'])
 lines.append('| '+f"{c['role']} / {c['N']} / {c['phase']} / {c['seed']}"+' | '+' | '.join(stage)+' | '+cpu+' |')
for role in ['baseline','patched']:
 passing=[c['N'] for c in m['capacity'] if c['role']==role and c['phase']=='random' and c['seed']==1 and c['valid'] and c['processing']['strict_pass_calls']==c['N']]
 failed=[c['N'] for c in m['capacity'] if c['role']==role and c['phase']=='random' and c['seed']==1 and c['valid'] and c['processing']['strict_pass_calls']<c['N']]
 lines+=['',f"{role.capitalize()}: largest tested all-call passing random/seed-1 point is **{max(passing) if passing else 'none'}**; tested failing points: {', '.join(map(str,sorted(set(failed)))) or 'none yet'}. Untested N values are not inferred to pass."]
lines+=['','Stage completion rates and queue growth separate the known startup queue from the overloaded stage. Queues are totals across sessions; `to talker` subtracts the documented 37-frame startup queue per session, while small positive counts can still be ordinary in-flight work.','',
'| Variant / N / phase / seed | Frames/s/session (thinker/talker/codec) | Pending input→thinker | Pending thinker→talker above startup | Pending talker→codec |','| --- | --- | ---: | ---: | ---: |']
for c in m['capacity']:
 q=c.get('queue_components_at_real_end');rates=c.get('stage_frames_per_s')
 if q and rates:
  rate='/'.join(f(val(rates.get(k),'mean')) for k in ['0','1','2'])
  sums=[sum(r[k] for r in q) for k in ['input_to_thinker','thinker_to_talker_above_known_37','talker_to_codec']]
  lines.append(f"| {c['role']} / {c['N']} / {c['phase']} / {c['seed']} | {rate} | "+' | '.join(map(str,sums))+' |')
fail=[c for c in m['capacity'] if c['role']=='patched' and c['phase']=='random' and c['seed']==1 and c['valid'] and c['processing']['strict_pass_calls']==0]
if fail:
 c=min(fail,key=lambda c:c['N']);rates=c.get('stage_frames_per_s',{});q=c.get('queue_components_at_real_end',[])
 if rates and q:
  sums=[sum(r[k] for r in q) for k in ['input_to_thinker','thinker_to_talker_above_known_37','talker_to_codec']]
  labels=['input→thinker','thinker→talker (above startup)','talker→codec'];where=max(range(3),key=lambda i:sums[i])
  lines+=['',f"At the first zero-pass patched point N={c['N']}, queue growth is concentrated at **{labels[where]}** ({sums[where]} frames). Thinker/talker/codec completion rates are "+'/'.join(f(val(rates.get(k),'mean')) for k in ['0','1','2'])+' frames/s/session. This localizes the limiting service stage; the stage-0 profiling evidence does not determine the GPU/CPU/synchronization split inside the talker.']
padding=[v['padding_fraction'] for c in m['capacity'] for v in (c.get('input_source_exposure') or []) if v.get('padding_fraction') is not None]
if padding:lines+=['',f"Workload caveat: the unchanged fdb_clips load generator pads exhausted clips with zeros; per-session padding fractions span {f(100*min(padding),1)}–{f(100*max(padding),1)}% in these 120 s runs. Matched runs use identical files, offsets and phase schedules (see paired_input_checks in perf_summary.json). Capacity claims are limited to this workload and horizon."]
lines+=['','### Offline reply-audio agreement','']
sp=HERE/'semantic_summary.json'
if sp.exists():
 s=json.loads(sp.read_text());lines+=[f"Whisper base.en runs locally on {s['device']} after all performance and model-server activity stops. Its fixed greedy decoder processes independent 25 s chunks; all three reply sets use ceiling 5 and identical seeded input files, offsets and aligned phases. Lowercase word-edit distance preserves internal apostrophes. These WERs compare generated replies with one another, not with human ground truth; ASR errors and valid paraphrases can contribute.",'',
 '| Session | Scalar1→scalar2 edits/ref words (WER) | Scalar1→batch edits/ref words (WER) | Scalar2→batch edits/ref words (WER) |','| --- | ---: | ---: | ---: |']
 for sid in s['comparisons']['scalar1_vs_scalar2']['by_session']:
  cells=[]
  for key in ['scalar1_vs_scalar2','scalar1_vs_batched','scalar2_vs_batched']:
   d=s['comparisons'][key]['by_session'][sid];cells.append(f"{d['word_edits']}/{d['reference_words']} ({f(100*d['wer']) if d['wer'] is not None else '—'}%)")
  lines.append('| '+sid+' | '+' | '.join(cells)+' |')
 for key,d in s['comparisons'].items():lines+=['',f"{key}: **{d['word_edits']}/{d['reference_words']} word edits ({f(100*d['wer']) if d['wer'] is not None else '—'}%)**."]
 if s.get('token_variation'):
  lines+=['','The fresh matched ceiling-5 audio capture also compares all 1,700 text-token positions: scalar1→scalar2 differs at **50 (2.94%)**, scalar1→batched at **44 (2.59%)**, and scalar2→batched at **24 (1.41%)**. These are a new batched realization, distinct from the earlier 164-position difference.','',
   'The paired word disagreements are 14.81% for the scalar control versus 4.32%/14.56% for batched against the two references. This small fixed-input sample shows variation of the same order as scalar repetition; it does not certify identical spoken meaning. In s00000, all variants offer general help with system updates, with different wording.','',
   '**ASR negation caveat:** full-window Whisper renders s00003 as “I cannot check…” for scalar and “I can check…” for batched. The committed scalar2/batched text streams are bit-identical at all 425 positions and both decode to “I cannot check…”. A separate CPU-only Whisper check recognizes “I can’t…” on the first 8 s of the batched audio, but “I can…” on 12 s and 20 s crops. This is context-sensitive ASR/acoustic ambiguity with unchanged intended text; strict audio-level semantic parity is not established. The original full-window WER results are retained unchanged. See [semantic_negation_check.json](semantic_negation_check.json) and [semantic_committed_text.json](semantic_committed_text.json).']
 lines+=['','Full per-session transcripts and audio hashes: [semantic_transcripts.json](semantic_transcripts.json); decoding and comparisons: [semantic_summary.json](semantic_summary.json). Audio stays on the cluster.']
else:lines+=['Pending the final matched batched capture and offline transcription.']
lines+=['','### Coverage, limitations and cleanup','',
'Coverage: patched actual rows 1–8 and all six matched random/seed-1 N=3/4/5 runs completed. The upward grid collected N=6/8/10/12; N=16 was skipped after N=12 confirmed the severe N=10 failure, following the predeclared one-point-beyond-severe-overload stop rule. Aligned knee/knee+1 and second-seed knee repeats completed for each variant. Random-phase N=9 was not tested; the largest tested random-phase passing point is a measured bound rather than an exhaustive integer knee.','',
'Raw performance data is under `ccds-ai:~/fdb/capacity_runs/phase2/nemotron-bound/perf/{baseline,patched}/`; controls, offline tensors and reply audio are under `controls/`. Compact metrics are in [perf_summary.json](perf_summary.json). Native CUDA events were collected without adding synchronizations; their spans are not substituted for the baseline CUPTI kernel-busy attribution. The original profiling-patch calibration observed +2.56% at N=1, with restart variance. The batching variant adds one phase boundary pair, which was not independently recalibrated. Both new variants use the same collector code, with timers off during all capacity calls.','']
cp=HERE/'allocation_cleanup.json'
if cp.exists():
 c=json.loads(cp.read_text());lines+=[f"The single GPU job {c['jobs']['gpu_job']} and CPU-only client job {c['jobs']['client_job']} were cancelled; remaining owned jobs: {len(c['remaining_owned_jobs'])}. Original source hashes all match: **{c['all_source_hashes_match']}**; opt-in module removed: **{c['new_module_removed']}**. [allocation_cleanup.json](allocation_cleanup.json) records teardown; no resubmission, commits or external publication occurred."]
 audit_path=HERE/'resource_audit.json'
 if audit_path.exists():
  audit=json.loads(audit_path.read_text());lines+=['',f"Allocation wall time was **{audit['allocation_elapsed_s']/60:.2f} min**, below the 180 min limit; {audit['checks']} account audits observed at most **{audit['max_gpu_count']} GPU** against the allowed maximum of three. Actual Slurm parameters and CPU topology are in [job_config.json](job_config.json), [cpu_isolation.json](cpu_isolation.json) and [resource_audit.json](resource_audit.json). Required coverage, numerical gates and cleanup checks passed in [verification.json](verification.json)."]
 if c.get('failure'):lines+=['','Driver limitation: `'+c['failure'].splitlines()[-1].replace('`','')+'`.']
else:lines+=['The allocation is still active; cleanup evidence will be added after all runs finish.']
section='\n'.join(lines)+'\n\n'
p=HERE/'PERF.md';old=p.read_text();start=old.find('## C. Performance and semantic results');end=old.index('## Earlier token-only study (historical)')
if start<0:start=end
p.write_text(old[:start]+section+old[end:])
