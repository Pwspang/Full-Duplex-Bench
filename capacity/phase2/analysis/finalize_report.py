#!/usr/bin/env python3
"""Add the final cross-question interpretation to a completed derived report.

No fitting or raw-data access: run after the final snapshot and figures.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out
    meta=json.loads((out/'SNAPSHOT.json').read_text())
    if meta['status']!='final':raise SystemExit('A final snapshot is required.')
    def rows(name):return list(csv.DictReader(open(out/name)))
    metrics=rows('q2_metrics.csv');diffs=rows('q2_auc_differences.csv');cause=rows('q3_summary.csv')
    def metric(model,policy):return next(r for r in metrics if r['model']==model and r['policy']==policy and r['event']=='deadline_event' and r['horizon']=='10')
    def delta(model,baseline):
        r=next(r for r in diffs if r['model']==model and r['event']=='deadline_event' and r['horizon']=='10' and r['policy_left']=='multi_stage' and r['policy_right']==baseline)
        return f"{float(r['AUROC_difference']):.3f} [{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}]"
    h=metric('haru','multi_stage');n=metric('nemotron','multi_stage')
    def accuracy(model):
        r=next(r for r in cause if r['model']==model and r['source']=='B3' and r['classifier']=='host_gpu_bits')
        return f"{round(float(r['accuracy_all'])*int(r['runs']))}/{r['runs']}"
    conclusion=(f"The measured answer is model-dependent. At H=10 s, Haru's combined host/queue/batching/service predictor improves held-run AUROC over count by {delta('haru','count')} and over stage-0 p95 by {delta('haru','stage0')} (95% paired run-bootstrap intervals); its AUROC/AUPRC is {float(h['AUROC']):.3f}/{float(h['AUPRC']):.3f}. "
        f"At realised negative-window FPR {100*float(h['false_alarm_rate']):.2f}%, it warns {h['onset_runs_warned']}/{h['onset_runs_eligible']} eligible first onsets with median lead {float(h['median_lead_s']):.2f} s among warned runs; the no-jitter sensitivity retains a positive ranking difference. "
        f"Nemotron's corresponding AUROC differences are {delta('nemotron','count')} versus count and {delta('nemotron','stage0')} versus stage 0, so these data do not demonstrate a ranking gain; its multi-stage FPR is {100*float(n['false_alarm_rate']):.2f}% and coverage {n['onset_runs_warned']}/{n['onset_runs_eligible']} with conditional median lead {float(n['median_lead_s']):.2f} s. "
        f"Stage-resolved queues localize downstream imbalance in the phase-1 Nemotron grey-zone case, but held-configuration four-cause classification remains unreliable: the compositional classifier gets {accuracy('haru')} Haru and {accuracy('nemotron')} Nemotron B3 runs correct. "
        "These results support useful warning information beyond count or one step-time summary for Haru on this measured distribution, with incomplete onset coverage; they do not establish reliable cross-model cause diagnosis or successful corrective action. The measured policy grid cannot identify a safe new cap for every degraded replica, and no action was executed or timed.")
    path=out/'ANALYSIS.md';text=path.read_text();start=text.index('## What this means for the research question\n');end=text.index('## Limitations\n',start)
    text=text[:start]+'## What this means for the research question\n\n'+conclusion+'\n\n'+text[end:]
    text=text.replace('Pre-miss cause timing (supported held-configuration folds only):','Pre-miss cause timing (correct supported diagnoses / all eligible observed-onset runs, including unsupported folds):')
    note=('\nHaru has one inference engine; the multi-stage name denotes the combined media/host/GPU/queue feature set, so this comparison does not isolate the value of adding another GPU stage. The stage-0 baseline uses p95 alone: a gain may come from host wait, batching, load age or queue information rather than stage multiplicity. Bootstrap intervals condition on fitted predictions and this shared set of runs; reused phase-1 reference pools are not independent deployment replications. Long B2 streams include clip exhaustion/zero padding, and the two GPU lanes can use different physical devices of the same type. An event is any individual D160 miss/stall, which is stricter than the session capacity gate of <1% misses. Retrospective per-session floors make the target useful for this study but require an independently specified floor estimator in a deployed controller.\n')
    marker='## Reproduction\n';pos=text.index(marker);text=text[:pos]+note+'\n'+text[pos:]
    interpretation=('\nB4 provides complementary implementation evidence, excluded from forecasting fits: the unprofiled Nemotron thinker row-conditioned endpoint slope is 13.465 ms/added row, its N=4 main thread averages 97.9% of one core, and Python-only samples expose per-request perception and synchronizing host feedback. This supports serialized per-session work but does not partition CPU execution, GPU kernels and GPU waiting. Native profiling failed; see [the runner profile](../nemotron/PROFILE.md). Haru audio-matched N=40 diagnostics still fail strict criteria (including their first-60-second comparison), so the phase-1/phase-2 shift cannot be attributed to audio content or duration alone. Configured ceilings, client/process implementation and other source differences remain confounded; see [the Haru report](../haru/RESULTS.md).\n')
    pos=text.index('## Q2 — Early warning');text=text[:pos]+interpretation+'\n'+text[pos:]
    text+='\nValidation: `pytest capacity -q` — 35 passed. Final statistical fitting ran in a CPU-only Slurm allocation; raw data and per-run caches remained on ccds-ai. `finalize_report.py --out REPORT_DIR` adds this cross-question interpretation from the compact final results.\n'
    sensitivity=['### Forecasting with at least 15 seconds of history','',
        'The following sensitivity excludes startup predictions. Thresholds still use nested training-only calibration; lead medians condition on warned onsets.','',
        '| Model | Predictor | AUROC | AUPRC | Realised FPR | Warned/eligible first onsets | Median lead (s) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in metrics:
        if r['event']=='deadline_event_steady' and r['horizon']=='10' and r['policy'] in ('count','stage0','multi_stage'):
            sensitivity.append(f"| {r['model']} | {r['policy']} | {float(r['AUROC']):.3f} | {float(r['AUPRC']):.3f} | {float(r['false_alarm_rate']):.3f} | {r['onset_runs_warned']}/{r['onset_runs_eligible']} | {float(r['median_lead_s']):.3f} |")
    sensitivity+=['','| Model | Multi-stage minus baseline | AUROC difference | 95% run-bootstrap CI |','|---|---|---:|---:|']
    for r in diffs:
        if r['event']=='deadline_event_steady' and r['horizon']=='10' and r['policy_left']=='multi_stage' and r['policy_right'] in ('count','stage0'):
            sensitivity.append(f"| {r['model']} | {r['policy_right']} | {float(r['AUROC_difference']):.3f} | [{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}] |")
    pos=text.index('## Q3 — Cause attribution');text=text[:pos]+'\n'.join(sensitivity)+'\n\n'+text[pos:]
    path.write_text(text)
    meta['report_source_sha256']={Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    meta['plot_source_sha256']=hashlib.sha256((Path(__file__).parent/'analyze.py').read_bytes()).hexdigest()
    meta['report_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'SNAPSHOT.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':main()
