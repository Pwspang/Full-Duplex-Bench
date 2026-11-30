#!/usr/bin/env python3
"""Q1--Q4 analysis, using run-grouped validation and training-only calibration.

Requires NumPy/SciPy; matplotlib only for --figures. No raw data access needed.
python analyze.py --data DERIVED --out REPORT_DIR [--figures]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import json
import math
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
sys.path.insert(0,str(Path(__file__).resolve().parent))
from features import records, write_csv


def number(value):
    try: return float(value)
    except (ValueError,TypeError): return np.nan


def load(path):
    return list(records(path))


def numeric(rows,columns):
    return np.asarray([[number(r.get(k)) for k in columns] for r in rows],float)


def mean(values):
    a=np.asarray(values,float); a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan


def fmt(v):
    return 'NA' if v is None or not np.isfinite(number(v)) else f'{number(v):.3f}'


class Logistic:
    """Small, ridge-regularized, class-balanced logistic regression.

    Medians, scales and available columns are fit on training runs only.
    """
    def fit(self,X,y):
        X=np.asarray(X,float); y=np.asarray(y,float)
        self.keep=np.any(np.isfinite(X),axis=0)
        X=X[:,self.keep]
        self.median=np.asarray([np.median(c[np.isfinite(c)]) for c in X.T])
        X=np.where(np.isfinite(X),X,self.median)
        self.scale=np.std(X,axis=0);self.scale[self.scale<1e-6]=1
        Z=np.column_stack([np.ones(len(X)),(X-self.median)/self.scale])
        self.constant=None
        if len(np.unique(y))<2:
            self.constant=float(np.mean(y)) if len(y) else .5;self.beta=np.zeros(Z.shape[1]);return self
        weights=np.where(y==1,.5/y.mean(),.5/(1-y.mean()))
        def loss(b):
            p=expit(Z@b)
            value=np.mean(weights*(np.logaddexp(0,Z@b)-y*(Z@b)))+.02*np.sum(b[1:]**2)/2
            grad=Z.T@(weights*(p-y))/len(y);grad[1:]+=.02*b[1:]
            return value,grad
        self.beta=minimize(loss,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':150}).x
        return self
    def predict(self,X):
        X=np.asarray(X,float)[:,self.keep]; X=np.where(np.isfinite(X),X,self.median)
        if self.constant is not None:return np.full(len(X),self.constant)
        return expit(np.column_stack([np.ones(len(X)),(X-self.median)/self.scale])@self.beta)


def ranking(y,p):
    """AUROC and average precision; score ties enter PR as a group."""
    y=np.asarray(y,int);p=np.asarray(p,float)
    pos=int(y.sum());neg=len(y)-pos
    auroc=(float((rankdata(p)[y==1].sum()-pos*(pos+1)/2)/(pos*neg)) if pos and neg else np.nan)
    order=np.argsort(-p,kind='stable'); y=y[order];p=p[order]
    ends=np.r_[np.flatnonzero(np.diff(p)!=0),len(p)-1] if len(p) else []
    tp=np.cumsum(y)[ends] if len(ends) else np.array([])
    ap=float(np.sum(np.diff(np.r_[0,tp])/pos*tp/(np.asarray(ends)+1))) if pos else np.nan
    return auroc,ap


def cluster_difference(rows,column,label,seed=42,reps=500):
    """Within-N standardized fail-minus-pass difference; bootstrap whole runs."""
    groups=defaultdict(list)
    for r in rows:
        if np.isfinite(number(r.get(column))) and np.isfinite(number(r.get(label))):groups[str(r['N'])].append(r)
    eligible=[g for g in groups.values() if {int(number(r[label])) for r in g}=={0,1}]
    def effect(data):
        effects=[];weights=[]
        for g in data:
            a=[number(r[column]) for r in g if number(r[label])==1];b=[number(r[column]) for r in g if number(r[label])==0]
            if not a or not b:continue
            sd=np.std(a+b,ddof=1)
            if sd>0:effects.append((np.mean(a)-np.mean(b))/sd);weights.append(len(a)+len(b))
        return np.average(effects,weights=weights) if effects else np.nan
    estimate=effect(eligible); runs=sorted({r['run'] for g in eligible for r in g})
    rng=np.random.default_rng(seed); boot=[]
    if len(runs)>=2:
        by_run={run:[r for g in eligible for r in g if r['run']==run] for run in runs}
        for _ in range(reps):
            sample=defaultdict(list)
            for run in rng.choice(runs,len(runs),replace=True):
                for r in by_run[run]:sample[str(r['N'])].append(r)
            value=effect(list(sample.values()))
            if np.isfinite(value):boot.append(value)
    return dict(feature=column,effect_fail_minus_pass_sd=estimate,ci_low=float(np.percentile(boot,2.5)) if boot else None,
                ci_high=float(np.percentile(boot,97.5)) if boot else None,runs=len(runs),matched_N_groups=len(eligible),rows=sum(map(len,eligible)))


_Q1_SCOPES={}

def _q1_effect_task(task):
    model,unit,column=task;rows=_Q1_SCOPES[(model,unit)]
    result=[dict(model=model,unit=unit,N='pooled',**cluster_difference(rows,column,'fail'))]
    for n in sorted({str(r['N']) for r in rows}):
        selected=[r for r in rows if str(r['N'])==n]
        if {int(number(r['fail'])) for r in selected if np.isfinite(number(r.get(column)))}=={0,1}:
            result.append(dict(model=model,unit=unit,N=n,**cluster_difference(selected,column,'fail')))
    return result


def q1(windows,sessions,out):
    global _Q1_SCOPES
    _Q1_SCOPES={};tasks=[];result=[];coeff=[]
    last_second={run:max(number(r['second']) for r in windows if r['run']==run) for run in {r['run'] for r in windows}}
    for model in ('nemotron','haru'):
        w=[dict(r,N=int(number(r['active_N'])),fail=int(number(r['event']))) for r in windows if r['model']==model and number(r.get('outcome_observed'))==1 and number(r['second'])>=10 and (number(r.get('full_input_window'))==1 if 'full_input_window' in r else number(r['second'])<last_second[r['run']])]
        columns=feature_columns(w)
        _Q1_SCOPES[(model,'window')]=w
        tasks.extend((model,'window',column) for column in columns)
        run_rows=[]
        for run in sorted({r['run'] for r in w}):
            g=[r for r in w if r['run']==run]
            if len({r['N'] for r in g})>1:continue
            row=dict(g[0]);outcomes=[number(r.get('observed_pass')) for r in sessions if r['run']==run and np.isfinite(number(r.get('observed_pass')))]
            if not outcomes:continue
            row['fail']=int(any(v==0 for v in outcomes))
            for c in columns:row[c]=mean([number(r.get(c)) for r in g])
            run_rows.append(row)
        _Q1_SCOPES[(model,'run')]=run_rows
        tasks.extend((model,'run',column) for column in columns)
        ss=[dict(r,fail=1-int(number(r['observed_pass']))) for r in sessions if r['model']==model and np.isfinite(number(r.get('observed_pass')))]
        session_columns=['session_age_s','session_rows_mean','session_step_p95_ms','session_host_wait_p99_ms']+sorted({c for r in ss for c in r if c.startswith(('stage','shared_'))})
        fixed_sessions=[r for r in ss if not str(r.get('start','')).startswith('late_join')]
        _Q1_SCOPES[(model,'session')]=fixed_sessions
        tasks.extend((model,'session',column) for column in session_columns)
        # A factor regression is descriptive, with one row per run to avoid pseudoreplication.
        rr=[]
        for run in sorted({r['run'] for r in ss}):
            g=[r for r in ss if r['run']==run];base=dict(g[0]);base['fail']=int(any(number(r['observed_pass'])==0 for r in g))
            base['random_phase']=int(base.get('phase')=='random');base['jitter_gauss']=int(str(base.get('jitter','')).startswith('gauss'));base['jitter_burst']=int(str(base.get('jitter','')).startswith('burst'))
            base['heterogeneous_clips']=int(base.get('audio')=='fdb_clips');base['silent']=int(base.get('audio')=='mostly_silent');base['busy']=int(base.get('audio')=='busy');base['late_join']=int(base.get('start') not in ('simultaneous',''));base['mean_session_age_s']=mean([number(r.get('session_age_s')) for r in g])
            rr.append(base)
        factors=['N','random_phase','jitter_gauss','jitter_burst','silent','busy','heterogeneous_clips','late_join','mean_session_age_s','server_cores','contender_duty','mps_pct']
        if rr:
            m=Logistic().fit(numeric(rr,factors),[r['fail'] for r in rr]); j=0
            for col,keep in zip(factors,m.keep):
                if keep:
                    varied=len({number(r.get(col)) for r in rr if np.isfinite(number(r.get(col)))})>1
                    coeff.append(dict(model=model,feature=col,standardized_log_odds=float(m.beta[j+1]) if varied else None,identifiable=int(varied),runs=len(rr)));j+=1
    workers=min(int(os.environ.get('CAP_ANALYSIS_WORKERS','1')),len(tasks)) if tasks else 1
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:
            for rows in pool.map(_q1_effect_task,tasks):result.extend(rows)
    else:
        for task in tasks:result.extend(_q1_effect_task(task))
    conditions=defaultdict(list)
    keys=('model','block','N','phase','jitter','start','audio','server_cores','contender_duty','mps_pct')
    for r in sessions:conditions[tuple(str(r.get(k,'')) for k in keys)].append(r)
    rows=[]
    for key,g in sorted(conditions.items()):
        known=[r for r in g if np.isfinite(number(r.get('observed_pass')))];passed=sum(number(r['observed_pass'])==1 for r in known)
        rows.append(dict(zip(keys,key),runs=len({r['run'] for r in g}),sessions=len(g),observed_pass=passed,observed_fail=len(known)-passed,unknown=len(g)-len(known),
            mean_miss_rate_160=mean([number(r.get('miss_rate_160')) for r in g]),mean_stalls_per_minute_160=mean([number(r.get('stalls_per_minute_160')) for r in g]),
            mean_stage0_step_p95_ms=mean([number(r.get('session_step_p95_ms')) for r in g]),mean_stage0_rows=mean([number(r.get('session_rows_mean')) for r in g])))
    write_csv(out/'q1_condition_summary.csv',rows)
    write_csv(out/'q1_effects.csv',result);write_csv(out/'q1_factor_regression.csv',coeff)
    return result,coeff


def feature_columns(rows):
    candidates=['active_N','mean_age_s','max_age_s','admitted_N','host_wait_p50_ms','host_wait_p99_ms','api_cpu_percent','engine_cpu_percent',
        'orchestrator_cpu_percent','thread_cpu_p95_percent','thread_cpu_max_percent','thread_busy_fraction','gpu_util','gpu_power_w','sm_clock_mhz','kv_usage_fraction','backlog','session_backlog_range','session_backlog_max','session_backlog_cv','min_session_processed_fps','session_processed_fps_cv','offered_fps','processed_fps']
    candidates+=sorted({k for r in rows for k in r if k.startswith('stage')})
    return [c for c in candidates if any(np.isfinite(number(r.get(c))) for r in rows)]


def preceding_features(windows):
    """Feature mean over preceding five completed bins, with no forward fill."""
    result=[]
    byrun=defaultdict(list)
    for r in windows:byrun[r['run']].append(r)
    for run,g in byrun.items():
        g=sorted(g,key=lambda r:number(r['second'])); cols=feature_columns(g)
        for i in range(4,len(g)):
            if number(g[i]['second'])-number(g[i-4]['second'])!=4:continue
            r=dict(g[i]);past=g[i-4:i+1]
            for c in cols:r[c]=number(g[i].get(c)) if c in ('active_N','admitted_N','mean_age_s','max_age_s') or c.endswith('_trailing5_step_p95_ms') else mean([number(x.get(c)) for x in past])
            backlog=numeric(past,['backlog']).ravel()
            r['backlog_slope_5s_fps']=float(np.dot(np.array([-2.,-1.,0.,1.,2.]),backlog)/10) if np.all(np.isfinite(backlog)) else np.nan
            # Never use any outcome-derived columns or retrospective session floor as a predictor.
            result.append(r)
    return result


def q2(windows,out):
    from forecast import run_forecasts
    return run_forecasts(windows,out)


def q3(windows,out):
    """Held-configuration signatures: flat four-class and compositional logits."""
    results=[];coeff=[]
    bit_causes={(False,False):'baseline',(True,False):'host-starved',(False,True):'GPU-contended',(True,True):'both'}
    for model in ('nemotron','haru'):
        for source in ('B3','phase1_proxy'):
            data=[r for r in windows if r['model']==model and ((str(r.get('block')).lower() in ('b3','3')) if source=='B3' else r.get('block')=='phase1') and number(r['second'])>=14]
            if source=='phase1_proxy':data=[r for r in data if ('knobs-' in r['run'] or 'contender-' in r['run']) and number(r.get('mps_pct',100))==100]
            agg=[]
            for run in sorted({r['run'] for r in data}):
                g=[r for r in data if r['run']==run];row=dict(g[0])
                for col in feature_columns(g):row[col]=mean([number(r.get(col)) for r in g])
                row['config']=f"{row['server_cores']}c/{row['contender_duty']}pct";agg.append(row)
            labels=sorted({r['cause'] for r in agg});cols=[c for c in feature_columns(agg) if c not in ('active_N','admitted_N','mean_age_s','max_age_s')]
            for conf in sorted({r['config'] for r in agg}):
                train=[r for r in agg if r['config']!=conf];test=[r for r in agg if r['config']==conf]
                if not train:continue
                for classifier in ('four_class','host_gpu_bits'):
                    targets=labels if classifier=='four_class' else ['host_signature','GPU_signature']
                    models=[];ys=[]
                    for target in targets:
                        yy=[r['cause']==target if classifier=='four_class' else r['cause'] in ('host-starved','both') if target=='host_signature' else r['cause'] in ('GPU-contended','both') for r in train]
                        clf=Logistic().fit(numeric(train,cols),yy);models.append(clf);ys.append(yy)
                        for col,b in zip([c for c,k in zip(cols,clf.keep) if k],clf.beta[1:]):coeff.append(dict(model=model,source=source,classifier=classifier,held_config=conf,cause=target,feature=col,weight=float(b)))
                    def classify(row):
                        pp=[m.predict(numeric([row],cols))[0] for m in models]
                        if classifier=='four_class':return labels[int(np.argmax(pp))],max(pp)
                        host,gpu=pp[0]>=.5,pp[1]>=.5
                        return bit_causes[(bool(host),bool(gpu))],min(pp[0] if host else 1-pp[0],pp[1] if gpu else 1-pp[1])
                    for row in test:
                        prediction,_=classify(row)
                        if classifier=='four_class':supported=row['cause'] in {r['cause'] for r in train}
                        else:
                            bits=[row['cause'] in ('host-starved','both'),row['cause'] in ('GPU-contended','both')]
                            supported=all(bit in set(y) for bit,y in zip(bits,ys))
                        run_windows=sorted([r for r in windows if r['run']==row['run']],key=lambda r:number(r['second']))
                        target='deadline_event' if any('deadline_event' in v for v in run_windows) else 'event'
                        timing='deadline_first_time_s' if target=='deadline_event' else 'event_first_time_s'
                        first_event=min([(number(v.get(timing)) if np.isfinite(number(v.get(timing))) else number(v['second'])+1) for v in run_windows if number(v.get(target))==1],default=math.inf)
                        alarm_time=None;alarm_cause=None;streak=[];early_prediction=None
                        # Predeclared alarm: same label with score >=.7 for 3 consecutive decisions.
                        # Stop at the first alarm even if it is wrong; truth never selects its time.
                        for end in range(4,len(run_windows)):
                            history=run_windows[end-4:end+1];decision=number(history[-1]['second'])+1
                            if decision>=first_event:break
                            er=dict(history[-1])
                            for c in cols:er[c]=mean([number(r.get(c)) for r in history])
                            name,strength=classify(er)
                            if early_prediction is None:early_prediction=name
                            streak.append((name,strength,decision));streak=streak[-3:]
                            if len(streak)==3 and len({v[0] for v in streak})==1 and min(v[1] for v in streak)>=.7 and streak[-1][2]-streak[0][2]==2:
                                alarm_time=decision;alarm_cause=name;break
                        correct=bool(supported and alarm_cause==row['cause'])
                        lead=first_event-alarm_time if correct and alarm_time is not None and np.isfinite(first_event) else None
                        results.append(dict(model=model,source=source,classifier=classifier,run=row['run'],held_config=conf,true_cause=row['cause'],predicted_cause=prediction,
                            supported=int(supported),early_prediction=early_prediction,early_window_seconds=sum(number(r['second'])+1<first_event for r in run_windows),
                            first_event_time_s=first_event if np.isfinite(first_event) else None,
                            pre_miss_eligible=int(np.isfinite(first_event) and sum(number(r['second'])+1<first_event for r in run_windows)>=7),
                            first_correct_cause_second=alarm_time if correct else None,cause_lead_s=lead,cause_alarm_time_s=alarm_time,cause_alarm_label=alarm_cause,cause_alarm_correct=int(correct)))
    write_csv(out/'q3_predictions.csv',results);write_csv(out/'q3_coefficients.csv',coeff)
    matrices=[];summary=[];causes=('baseline','host-starved','GPU-contended','both')
    for key in sorted({(r['model'],r['source'],r['classifier']) for r in results}):
        rr=[r for r in results if (r['model'],r['source'],r['classifier'])==key];ss=[r for r in rr if r['supported']]
        for cause in causes:
            gg=[r for r in rr if r['true_cause']==cause]
            matrices.append(dict(model=key[0],source=key[1],classifier=key[2],true_cause=cause,**{p:sum(r['predicted_cause']==p for r in gg) for p in causes},unsupported_runs=sum(not r['supported'] for r in gg)))
        summary.append(dict(model=key[0],source=key[1],classifier=key[2],runs=len(rr),supported_runs=len(ss),
            accuracy_all=mean([r['predicted_cause']==r['true_cause'] for r in rr]),accuracy_supported=mean([r['predicted_cause']==r['true_cause'] for r in ss]),
            first_diagnoses=sum(r['cause_alarm_label'] is not None for r in rr),correct_first_diagnoses=sum(r['cause_alarm_correct'] for r in rr),
            correct_pre_miss_diagnoses=sum(r['cause_lead_s'] is not None for r in rr),pre_miss_eligible_runs=sum(r['pre_miss_eligible'] for r in rr),
            pre_miss_eligible_supported_runs=sum(r['pre_miss_eligible'] for r in ss),median_cause_lead_s=mean([]) if not any(r['cause_lead_s'] is not None for r in rr) else float(np.median([r['cause_lead_s'] for r in rr if r['cause_lead_s'] is not None]))))
    write_csv(out/'q3_confusion.csv',matrices);write_csv(out/'q3_summary.csv',summary)
    return results

def q4(windows,sessions,out,predictions=()):
    """Replay only measured run loads; no extrapolated calls/capacities."""
    results=[]
    for model in ('nemotron','haru'):
        ss=[r for r in sessions if r['model']==model]
        baseline=[r for r in ss if r['run'].startswith('warm-nemo-final') or r['run'].startswith('warm-haru-phys')]
        caps=[]
        for n in sorted({int(number(r['N'])) for r in baseline}):
            g=[r for r in baseline if int(number(r['N']))==n]
            if g and all(number(r.get('observed_pass'))==1 for r in g):caps.append(n)
        cap=max(caps,default=0)
        for run in sorted({r['run'] for r in ss}):
            g=[r for r in ss if r['run']==run];w=[r for r in windows if r['run']==run and number(r['second'])>=10];
            if not w:continue
            # The first 5 steady seconds provide a measured diagnostic, not a pre-admission oracle.
            pilot=sorted(w,key=lambda r:number(r['second']))[:5]
            stage=number(pilot[-1].get('stage0_trailing5_step_p95_ms'))
            if not np.isfinite(stage):stage=max([number(r.get('stage0_step_p95_ms')) for r in pilot if np.isfinite(number(r.get('stage0_step_p95_ms')))],default=np.nan)
            util=mean([number(r.get('gpu_util')) for r in pilot]);kv=mean([number(r.get('kv_usage_fraction')) for r in pilot])
            rules={'fixed_count':number(g[0]['N'])<=cap,'stage0_pilot':stage<number(w[0]['frame_period_ms'])*.8,
                'KV_util_pilot':(kv<.9 if np.isfinite(kv) else True) and util<90 if np.isfinite(util) else None}
            # Multi-stage needs a held-out calibrated policy and is deliberately not inferred from outcomes.
            forecasts=[r for r in predictions if r['model']==model and r['run']==run and r['event']=='deadline_event' and r['horizon']==10 and r['policy']=='multi_stage' and 14<=r['second']<=18]
            rules['multi_stage']=not any(r['alarm'] for r in forecasts) if len(forecasts)==5 else None
            for policy,admit in rules.items():
                fail=sum(number(r.get('observed_pass'))==0 for r in g);passed=sum(number(r.get('observed_pass'))==1 for r in g)
                results.append(dict(model=model,run=run,block=g[0]['block'],cause=g[0]['cause'],server_cores=g[0]['server_cores'],contender_duty=g[0]['contender_duty'],mps_pct=g[0].get('mps_pct',100),N=g[0]['N'],policy=policy,baseline_cap=cap,
                    admit=int(admit) if admit is not None else None,observed_calls_failing_if_admitted=fail if admit else 0 if admit is False else None,
                    passing_calls_refused=passed if admit is False else 0 if admit else None,
                    deadline_violating_calls_in_accepted_cohort=sum(number(r.get('miss_rate_160'))>=.01 for r in g) if admit else 0 if admit is False else None,
                    calls_with_any_D160_miss_in_accepted_cohort=sum(number(r.get('miss_rate_160'))>0 for r in g) if admit else 0 if admit is False else None,unknown_calls=len(g)-fail-passed,
                    stage0_pilot_p95_ms=stage,gpu_util_pilot=util,kv_pilot=kv))
    write_csv(out/'q4_policy_replay.csv',results)
    caprows=[]
    for key in sorted({(r['model'],r['policy'],r['cause'],str(r['server_cores']),str(r['contender_duty']),str(r['mps_pct'])) for r in results}):
        rs=[r for r in results if (r['model'],r['policy'],r['cause'],str(r['server_cores']),str(r['contender_duty']),str(r['mps_pct']))==key];accepted=[number(r['N']) for r in rs if r['admit']==1]
        caprows.append(dict(model=key[0],policy=key[1],replica_type=key[2],server_cores=key[3],contender_duty=key[4],mps_pct=key[5],fixed_baseline_cap=rs[0]['baseline_cap'],largest_measured_N_accepted=max(accepted,default=None),
            evaluated_cohorts=sum(r['admit'] is not None for r in rs),failing_calls_admitted=sum(r['observed_calls_failing_if_admitted'] or 0 for r in rs),passing_calls_refused=sum(r['passing_calls_refused'] or 0 for r in rs)))
    write_csv(out/'q4_replica_caps.csv',caprows)
    supported=[]
    b3=[r for r in results if str(r['block']).lower()=='b3']
    for key in sorted({(r['model'],str(r['server_cores']),str(r['contender_duty']),r['policy']) for r in b3}):
        rr=[r for r in b3 if (r['model'],str(r['server_cores']),str(r['contender_duty']),r['policy'])==key]
        ns=sorted({int(number(r['N'])) for r in rr});offered=max(ns)
        robust=[n for n in ns if all(r['admit']==1 for r in rr if int(number(r['N']))==n)]
        rejected=[n for n in ns if any(r['admit']==0 for r in rr if int(number(r['N']))==n)]
        non_monotone=bool(key[3]!='fixed_count' and robust and rejected and max(robust)>min(rejected))
        chosen=int(rr[0]['baseline_cap']) if key[3]=='fixed_count' else None if non_monotone else max(robust,default=None)
        bound='non-monotone; cap unidentified' if non_monotone else str(chosen) if chosen is not None else f'<{min(ns)} under monotone-cap assumption; lower N unmeasured' if any(r['admit']==0 for r in rr) else 'unknown; pilot unavailable'
        measured=[r for r in rr if chosen is not None and int(number(r['N']))==chosen and r['admit']==1]
        failure=mean([number(r['observed_calls_failing_if_admitted']) for r in measured]) if measured else None
        refused=max(0,offered-chosen) if chosen is not None else None
        full=[r for r in sessions if r['model']==key[0] and str(r.get('block')).lower()=='b3' and str(r['server_cores'])==key[1]
            and str(r['contender_duty'])==key[2] and int(number(r['N']))==offered]
        proven_full_pass=bool(full) and all(number(r.get('observed_pass'))==1 for r in full)
        supported.append(dict(model=key[0],server_cores=key[1],contender_duty=key[2],policy=key[3],offered_N=offered,cap_or_bound=bound,
            chosen_cap=chosen,non_monotone=int(non_monotone),cap_load_measured=int(bool(measured)),mean_failing_calls_at_chosen_load=failure,
            mean_deadline_violating_calls_at_chosen_load=mean([number(r.get('deadline_violating_calls_in_accepted_cohort')) for r in measured]) if measured else None,
            refused_calls_if_cap_applied=refused,
            unnecessary_refusal_lower_bound=refused if refused is not None and proven_full_pass else 0 if refused is not None else None,
            unnecessary_refusal_upper_bound=refused))
    write_csv(out/'q4_b3_supported_bounds.csv',supported)
    return results


def figures(windows,q2metrics,predictions,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,model in zip(axs,('nemotron','haru')):
        base=[r for r in windows if r['model']==model and r['run'].startswith(('warm-nemo-final','warm-haru-phys')) and number(r['second'])>=10]
        stages=sorted({k for r in base for k in r if k.startswith('stage') and k.endswith('_step_p50_ms') and np.isfinite(number(r.get(k)))})
        for c in stages:
            ns=sorted({number(r['N']) for r in base});ys=[mean([number(r.get(c)) for r in base if number(r['N'])==n]) for n in ns]
            ax.plot(ns,ys,'o-',label=c.split('_')[0])
        ax.axhline(80 if model=='nemotron' else 1000/7.5,color='k',ls='--',label='native frame period')
        ax.set(title=model,xlabel='Concurrent sessions N',ylabel='Mean of 1 s step medians (ms)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'step_time_vs_N.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(16,4))
    for ax,model,knee,block in zip(axs,('nemotron','haru','haru'),(4,44,32),('b1','b1','b1x')):
        data=[r for r in windows if r['model']==model and number(r['N'])==knee and number(r['second'])>=10]
        controlled=[r for r in data if str(r.get('block')).lower()==block]
        data=controlled if controlled else [r for r in data if r['run'].startswith(('warm-nemo-final','warm-haru-phys'))]
        groups=sorted({r.get('phase','aligned') for r in data})
        for phase in groups:
            hist=defaultdict(int)
            for r in data:
                if r.get('phase')==phase:
                    for value,count in json.loads(r.get('stage0_row_histogram') or '{}').items():hist[int(value)]+=int(count)
            if hist:
                total=sum(hist.values());ax.bar(list(hist),[hist[k]/total for k in hist],alpha=.5,label=phase)
        ax.set(title=f'{model}, N={knee}'+(' (B1x diagnostic)' if block=='b1x' else ''),xlabel='Rows per completed stage-0 step',ylabel='Fraction of completed steps');ax.legend()
    fig.tight_layout();fig.savefig(out/'batch_rows_knee_by_phase.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,model in zip(axs,('nemotron','haru')):
        for policy in ('count','count_age_projection','stage0','multi_stage','backlog_slope_rule','stage0_ratio_rule'):
            data=[r for r in predictions if r['model']==model and r['policy']==policy and r['event']=='deadline_event' and r['horizon']==10]
            if not data:continue
            y=np.array([r['y'] for r in data]);p=np.array([r['score'] for r in data]);idx=np.argsort(-p);yy=y[idx];pp=p[idx];ends=np.r_[np.flatnonzero(np.diff(pp)!=0),len(pp)-1]
            if y.sum() and (1-y).sum():ax.plot(np.r_[0,np.cumsum(1-yy)[ends]/(1-y).sum()],np.r_[0,np.cumsum(yy)[ends]/y.sum()],label=policy)
        ax.plot([0,1],[0,1],'k--',alpha=.5);ax.set(title=f'{model}, H=10 s (deadline crossing)',xlabel='False-positive fraction',ylabel='True-positive fraction')
        if len(ax.lines)>1:ax.legend(fontsize=8)
        else:ax.text(.5,.4,'Insufficient independent event runs',ha='center',transform=ax.transAxes)
    fig.tight_layout();fig.savefig(out/'early_warning_ROC.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,model in zip(axs,('nemotron','haru')):
        for cause in ('baseline','host-starved','GPU-contended','both'):
            data=[r for r in windows if r['model']==model and r.get('cause')==cause and number(r['second'])>=10 and (str(r.get('block')).lower()=='b3' or r['run'].startswith(('knobs-','contender-'))) and number(r.get('mps_pct',100))==100]
            x=[number(r.get('host_wait_p99_ms')) for r in data];y=[number(r.get('stage0_step_p95_ms')) for r in data]
            mask=np.isfinite(x)&np.isfinite(y)
            if mask.any():ax.scatter(np.asarray(x)[mask],np.asarray(y)[mask],s=8,alpha=.3,label=cause)
        if not ax.collections:ax.text(.5,.5,'Exact host wait unavailable\n(no frame→step identity)',ha='center',va='center',transform=ax.transAxes)
        ax.set(title=model+' capacity controls',xlabel='Exact host wait p99 (ms)',ylabel='Stage-0 step p95 (ms)');
        if ax.collections:ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'cause_signature.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,model in zip(axs,('nemotron','haru')):
        policies=('count','count_age_projection','stage0','multi_stage');x=np.arange(len(policies))
        for j,h in enumerate((5,10,30)):
            rr=[next((r for r in q2metrics if r['model']==model and r['policy']==p and r['event']=='deadline_event' and r['horizon']==h),{}) for p in policies]
            ys=[number(r.get('median_lead_s')) for r in rr];ax.bar(x+(j-1)*.23,ys,width=.23,label=f'H={h} s')
        ax.set(title=model,xlabel='Predictor',ylabel='Median first-event warning lead (s)',xticks=x,xticklabels=['Count','Count+age','Stage 0','Multi-stage']);ax.legend()
        if not any(np.isfinite(number(r.get('median_lead_s'))) for r in q2metrics if r['model']==model and r['event']=='deadline_event'):ax.text(.5,.5,'No eligible warned first onsets',ha='center',transform=ax.transAxes)
    fig.tight_layout();fig.savefig(out/'warning_lead_times.png',dpi=150);plt.close(fig)
    curve_path=out.parent/'q2_lead_fpr_curve.csv'
    if curve_path.exists():
        curves=load(curve_path);fig,axs=plt.subplots(1,2,figsize=(12,4))
        for ax,model in zip(axs,('nemotron','haru')):
            for policy in ('count','count_age_projection','stage0','multi_stage','backlog_slope_rule','stage0_ratio_rule'):
                rr=sorted([r for r in curves if r['model']==model and r['event']=='deadline_event' and int(r['horizon'])==10],key=lambda r:number(r['false_alarm_rate']))
                rr=[r for r in rr if r['policy']==policy and np.isfinite(number(r.get('median_lead_s')))]
                if rr:ax.plot([number(r['false_alarm_rate']) for r in rr],[number(r['median_lead_s']) for r in rr],'o-',ms=3,label=policy)
            ax.set(title=f'{model}, H=10 s (deadline crossing)',xlabel='Realised held-out false-alarm fraction',ylabel='Median lead among warned first onsets (s)',xlim=(0,1))
            if ax.lines:ax.legend(fontsize=7)
            else:ax.text(.5,.5,'No eligible warned first onsets',ha='center',transform=ax.transAxes)
        fig.tight_layout();fig.savefig(out/'lead_time_vs_FPR.png',dpi=150);plt.close(fig)


    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,model in zip(axs,('nemotron','haru')):
        rr=[r for r in windows if r['model']==model and str(r.get('block')).lower()=='b2']
        for run in sorted({r['run'] for r in rr}):
            gg=[r for r in rr if r['run']==run and number(r['second'])>=10];bins=defaultdict(list)
            for r in gg:
                if np.isfinite(number(r.get('stage0_step_p50_ms'))):bins[int(number(r['second']))//15].append(number(r['stage0_step_p50_ms']))
            if bins:ax.plot([k*15+7.5 for k in sorted(bins)],[mean(bins[k]) for k in sorted(bins)],label=f"{gg[0]['audio']}, {gg[0]['start']}")
        if not ax.lines:ax.text(.5,.5,'B2 long calls pending',ha='center',transform=ax.transAxes)
        else:ax.legend(fontsize=7)
        ax.set(title=model,xlabel='Elapsed time from first input (s)',ylabel='Mean stage-0 1 s step median (ms)')
    fig.tight_layout();fig.savefig(out/'call_age_step_time.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,model,run in zip(axs,('nemotron','haru'),('warm-nemo-final-n4','warm-haru-phys-n44')):
        rr=[r for r in windows if r['run']==run and np.isfinite(number(r.get('session_backlog_range')))];rr=sorted(rr,key=lambda r:number(r['second']))
        if rr:
            ax.plot([number(r['second'])+1 for r in rr],[number(r['session_backlog_range']) for r in rr],label='Session backlog range')
            if model=='nemotron':
                for stage,name,style in (('0','Thinker','--'),('1','Talker',':')):
                    key=f'stage{stage}_session_backlog_range';ss=[r for r in rr if np.isfinite(number(r.get(key)))]
                    if ss:ax.plot([number(r['second'])+1 for r in ss],[number(r[key]) for r in ss],style,label=name+' backlog range')
            bad=[r for r in rr if number(r.get('event'))==1]
            ax.scatter([number(r['second'])+1 for r in bad],[number(r['session_backlog_range']) for r in bad],s=15,color='red',label='Observed D160/stall window');ax.legend(fontsize=7)
        else:ax.text(.5,.5,'Imbalance signals pending refresh',ha='center',transform=ax.transAxes)
        ax.set(title=model+' baseline knee',xlabel='Time from first input (s)',ylabel='Maximum − minimum session backlog (frames)')
    fig.tight_layout();fig.savefig(out/'knee_backlog_imbalance.png',dpi=150);plt.close(fig)


def report(inventory,windows,sessions,effects,coeff,metrics,q3rows,policies,out,final=False):
    lines=['# Phase-2 capacity analysis'+('' if final else ' — PARTIAL'),'',
        'This snapshot uses the authoritative phase-1 pools and any completed phase-2 manifest entries available at extraction. Full B1–B3 conclusions require both runner RESULTS.md files and a final rerun; current availability is listed below.','',
        '## Data inventory','',f'{len(inventory)} discovered runs; {sum(number(r.get("included"))==1 for r in inventory)} included; {len(windows)} usable 1 s windows; {len(sessions)} sessions.',
        '','Full run-by-run paths, factors, validity, exclusions, exact-host-wait counts and censoring counts are in `inventory.csv`. Raw data stayed on ccds-ai; only compact derived CSV/PNG files were copied.','',
        '| Model | Runs | Sessions | Observed-pass calls | Observed-fail calls | Censored inputs |','|---|---:|---:|---:|---:|---:|']
    for model in ('nemotron','haru'):
        ss=[r for r in sessions if r['model']==model];rr=[r for r in inventory if r.get('model')==model and number(r.get('included'))==1]
        lines.append(f'| {model} | {len(rr)} | {len(ss)} | {sum(number(r.get("observed_pass"))==1 for r in ss)} | {sum(number(r.get("observed_pass"))==0 for r in ss)} | {sum(int(number(r.get("right_censored",0))) for r in ss)} |')
    lines+=['','Completed-run coverage by block:','', '| Model | Block | Included runs |','|---|---|---:|']
    for key in sorted({(r.get('model','unknown'),r.get('block','unknown')) for r in inventory}):
        lines.append(f'| {key[0]} | {key[1]} | {sum(r.get("model")==key[0] and r.get("block")==key[1] and number(r.get("included"))==1 for r in inventory)} |')
    excluded=[r for r in inventory if number(r.get('included'))!=1]
    lines+=['','Excluded runs: '+('; '.join(r['run']+': '+r.get('exclusion_reason','unknown') for r in excluded) if excluded else 'none discovered.'),'',
        'Only `warm-nemo-final-n*`, `warm-haru-phys-n*`, measured `knobs-*-n*`, and `contender-haru-*-n*` are eligible phase-1 sources. Cold/SMT exploratory runs, warm-up calls, trace-off runs and Haru MPS startup crashes are outside this inventory; unsupported startup configurations are not capacity failures. Manifest-valid phase-2 jitter runs use runner residual-lateness validity, keeping intended jitter in nominal-clock outcomes.','',
        '### Measurement contract','',
        'Features are available at the end of each wall-clock bin. Step durations are binned by completed t1, never their start; preceding-5 s feature summaries are causal. Load/count and session-age values use the latest completed bin, while service/sampler summaries use the trailing five bins; a late join therefore changes the count baseline immediately. Legacy phase-1 Nemotron runs without paced drain are output-censored at 60 s as required by FEASIBILITY.md; inputs unobserved by that boundary stay right-censored. Outcome frames are binned by actual completion time and stalls by actual playout due-time onset, with nominal schedule determining steady-input inclusion (age ≥10 s). D80/D160 use each session’s retrospective steady lag 5th-percentile floor only for labels, never as a feature. Stall B160 uses the full observed prefix to initialize playout. Rolling growth fits observed completed lag against scheduled input time, using completions available over the preceding 5 s. It therefore uses the same input-time units as the session capacity slope. A separate completion-clock rolling slope is retained as a diagnostic.','',
        'Nemotron outcomes use exact final codec frame_done timestamps (server-processing domain, excluding egress); Haru consistently uses verified per-input wire ordinals (client-audio domain). These domains are not pooled across models. Right-censored frames never become fabricated misses or negative future labels; horizon labels are unknown if there is no positive event and any future bin lacks observed steady completions for any active session. An observed-pass session meets D160 <1%, B160 <1/min and slope <1 ms/s on observed data; it is **not certified capacity** when any input is censored.','',
        'Exact host wait requires a frame_done joined to its step by identical stage/t1 and a known ws_recv; without frame identity, it remains missing. Host wait includes all upstream queuing/pipeline delay and alone cannot isolate host CPU service. CPU uses 100%=one core; process roles use trace PIDs and a documented fallback (root API, named orchestrator, otherwise engine). Missing role telemetry remains missing. GPU CSV local timezone offsets are explicitly applied before monotonic alignment. KV/utilisation policy occupancy uses stage-0 blocks; other real cache pools are separate per-stage features, and one-block codec placeholders are not treated as occupied GPU KV. Per-session backlog range/CV and minimum/CV completion rates are causal load-imbalance signatures, including intrinsic pipeline offsets (age mix can therefore change them without unfair scheduling). B4 instrumented profiling cohorts are inventoried but excluded from forecasting/capacity fits.','',
        '## Q1 — Same N, different outcome','',
        'Window failure means any D160 excess/stall event; session failure means violation of any of the three numerical criteria; a run fails if any observed session fails. Window effects below are standardized fail-minus-pass differences within each model/N, pooled by sample count; intervals resample whole runs (500 draws), not independent seconds. Partial first/last input bins are omitted from Q1 so a phase-offset tail does not masquerade as a load change. Window matching uses actual active N, including the pre/post late-join change. Variable-N runs and late-join whole-session summaries are excluded from fixed-N run/session contrasts and retained in condition tables. These are associations across controls, not causal effects of a single factor. Session/run effect samples and run-level factor logistic coefficients are in `q1_effects.csv` / `q1_factor_regression.csv`.','',
        '| Model | Feature | Difference (SD) | 95% run-bootstrap CI | Runs |','|---|---|---:|---:|---:|']
    for model in ('nemotron','haru'):
        es=[r for r in effects if r['model']==model and r['unit']=='window' and r.get('N','pooled')=='pooled' and np.isfinite(number(r.get('effect_fail_minus_pass_sd')))];es=sorted(es,key=lambda r:abs(number(r['effect_fail_minus_pass_sd'])),reverse=True)[:8]
        for r in es:lines.append(f'| {model} | {r["feature"]} | {fmt(r["effect_fail_minus_pass_sd"])} | [{fmt(r["ci_low"])}, {fmt(r["ci_high"])}] | {r["runs"]} |')
    lines+=['','Within-N window contrasts at the knee (largest absolute effects; same run-bootstrap method):','',
        '| Model | Active N | Feature | Difference (SD) | 95% run-bootstrap CI | Runs |','|---|---:|---|---:|---:|---:|']
    for model,ns in (('nemotron',(3,4,5)),('haru',(24,32,36,40,44,48,52))):
        for n in ns:
            rr=[r for r in effects if r['model']==model and r['unit']=='window' and number(r.get('N'))==n and np.isfinite(number(r.get('effect_fail_minus_pass_sd')))]
            for r in sorted(rr,key=lambda r:abs(number(r['effect_fail_minus_pass_sd'])),reverse=True)[:3]:
                lines.append(f"| {model} | {n} | {r['feature']} | {fmt(r['effect_fail_minus_pass_sd'])} | [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | {r['runs']} |")
    case=[r for r in windows if r['run']=='warm-nemo-final-n4' and number(r['second'])>=10]
    values={stage:[number(r.get(f'stage{stage}_session_backlog_range')) for r in case if np.isfinite(number(r.get(f'stage{stage}_session_backlog_range')))] for stage in ('0','1','2')}
    if all(values.values()):
        lines+=['',f"In the single phase-1 Nemotron N=4 grey-zone run (3/4 observed passing calls), maximum session-backlog spread is {fmt(max(values['0']))} frame at thinker stage 0 versus {fmt(max(values['1']))}/{fmt(max(values['2']))} frames at talker/codec stages 1/2. The uneven queue growth therefore emerges downstream of the thinker in this run; it does not by itself identify the scheduling or model-code mechanism. This is a case study, not an independent-replicate effect estimate."]
    lines+=['','Authoritative baseline knee check (observed pass / calls):','', '| Model | Run | Pass/calls |','|---|---|---:|']
    for r in inventory:
        if r['run'].startswith(('warm-nemo-final-n','warm-haru-phys-n')) and number(r.get('N')) in (1,2,3,4,5,32,40,44,48,52,56):
            lines.append(f'| {r["model"]} | {r["run"]} | {r["observed_pass_sessions"]}/{r["sessions"]} |')
    lines+=['','Phase-1 phase/jitter/content are constant, so their coefficients are unidentifiable. Phase-1 session age spans only short calls; simultaneous starts confound age with elapsed run time. Batch distributions count every completed raw step from compact per-bin row histograms; phase comparisons require B1 random-phase runs. Session-specific batch/step aggregates use decoded request membership (not frame identity); their within-N effects are available in the session rows of q1_effects.csv.','',
        '## Q2 — Early warning','',
        'Each outer fold holds out an entire run. Inside its training runs, nested leave-one-run-out predictions produce calibration scores; every inner fit excludes both the outer test run and the inner calibration run. Negative inner out-of-fold scores set a strict >90th-percentile alarm threshold (ties may reduce alarm rate). The final model fits all outer training runs; outer test data never choose a threshold. Medians/scales are fit separately inside every inner/outer fit, and one-class fitting folds use a constant prevalence score. The primary count score is raw active N (a monotone, non-learned workload signal) with training-only alarm calibration; count_logistic is an additional unconstrained logistic sensitivity, so a fitted sign reversal cannot make the main count baseline artificially weak. The age projection fits stage-0 p95 = intercept + N + age + N×age on fitting runs and scores predicted step/native period. Stage-0 uses its pooled preceding-5 s completed-step p95 alone; multi-stage uses count, age, all stage batching/step, GPU, host, CPU, KV and queue features available in that model. Factors/cause, observed lag/floors, outcomes and future values are excluded from predictors. The primary deadline_event target is a proven D160 miss placed at scheduled input + retrospective session floor +160 ms, plus actual playout stall onset. Only observed matched frames prove misses; censored frames do not become fabricated events. Negative deadline bins require observed matches for every steady input whose deadline falls in that bin (bins before any eligible deadline are known negatives); unknown floors or pending eligible frames cannot certify negatives. Primary predictions begin after five completed feature bins, allowing startup history to predict the first steady miss. deadline_event_steady applies the same deadline clock but requires ≥15 s of history, isolating the startup-history choice. The legacy event target retains arrival-time labels and the ≥15 s history restriction as a separate sensitivity; their metrics/differences remain in the full CSVs. growth_event is separate. Two additional non-learned baselines alarm at backlog slope >0 frames/s over the preceding 5 s, or at the pooled completed-step p95 over the preceding 5 s >0.8×native frame period; their fixed-threshold realised FPR is reported directly.','',
        'Evaluation uses only currently event-free, observed windows, with complete future H-bin labels (positive events are known from any observed session; negatives require every active session observed in every bin). This tests future onset rather than persistent-event detection. Entire runs remain grouped, but leave-configuration-out robustness remains future work. AUROC/AP aggregate held-out predictions; AP should be compared with positive fraction. q2_metrics.csv also reports mean within-run ranking metrics to expose between-run load separation. Primary lead is the exact first deadline-crossing/stall-onset time minus the first alarm-bin end (growth events use bin-end time) within H seconds **before the first event**; report eligible/warned run counts to expose selection and missed warnings. Alarm and growth-event timing resolution is 1 s; deadline/stall onset retains its raw timestamp.','',
        '| Model | Target clock | H (s) | Predictor | Runs/windows | Positive fraction | AUROC | AUPRC | Test FPR | Recall | Median lead (s) | Eligible/warned onsets |',
        '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        if r['event'] not in ('deadline_event','growth_event'):continue
        lines.append('| '+ ' | '.join([r['model'],r['event'],str(r['horizon']),r['policy'],f'{r["runs"]}/{r["windows"]}',fmt(r.get('positive_fraction')),fmt(r.get('AUROC')),fmt(r.get('AUPRC')),fmt(r.get('false_alarm_rate')),fmt(r.get('recall')),fmt(r.get('median_lead_s')),f'{r.get("onset_runs_eligible",0)}/{r.get("onset_runs_warned",0)}'])+' |')
    if (out/'q2_physical_operating_points.csv').exists():
        lines+=['','Literal physical-rule operating points at H10 (no false-alarm calibration):','', '| Model | Rule | Realised FPR | Recall | Median lead (s) | Warned/eligible first onsets |','|---|---|---:|---:|---:|---:|']
        for r in load(out/'q2_physical_operating_points.csv'):
            if r['event']=='deadline_event' and int(r['horizon'])==10:
                name={'count_age_projection':'Predicted step > native frame period','stage0_ratio_rule':'Observed stage-0 p95 >0.8 × native period','backlog_slope_rule':'Backlog slope >0'}[r['policy']]
                lines.append(f"| {r['model']} | {name} | {fmt(r['false_alarm_rate'])} | {fmt(r['recall'])} | {fmt(r['median_lead_s'])} | {r['onset_runs_warned']}/{r['onset_runs_eligible']} |")
    lines+=['','For learned predictors, the target is a **nominal 10% nested-calibration false-alarm rate**, not a guarantee of 10% on shifted held-out configurations; each lead time is reported beside its realised test FPR (fraction of negative 1 s windows, not independent paging episodes). Fixed heuristic thresholds have no nominal FPR. The lead-versus-FPR curve in q2_lead_fpr_curve.csv varies training-only target FPR from 0 to 100%, then plots the realised held-out FPR; no test labels set thresholds. No claim of advantage at a common *test* 10% FPR is supported unless those rates agree. Some first misses precede enough observed steady history, so no predictor can supply a measured lead for those runs under this protocol. AUROC uses each heuristic’s continuous backlog-slope or step/period score; its default alarm is the fixed >0 or >0.8 rule. No gradient-boosted ceiling was added.','',
        '## Q3 — Cause attribution','',
        'Labels are induced interventions (baseline, ≤4 server cores = host-starved, contender >0 = GPU-contended, combination = both), not independently proven bottlenecks. B3 results are separate from exploratory phase-1 proxies. One feature mean per run is classified while holding out every run with the same cores/duty configuration. The flat model uses one-vs-rest four-class ridge logistic regression; missing held-out classes are marked unsupported. The compositional model fits separate host-intervention and GPU-intervention logistic signatures and maps the two predicted bits to four causes. It can test a held-out combined intervention learned from host-only and GPU-only configurations, but assumes signatures compose. Its support flag requires the held-out bit values to exist in training. Early diagnoses require the same predicted cause with uncalibrated score ≥0.7 for three consecutive 1 s decisions on trailing 5 s features; only the first sustained diagnosis counts, even if wrong, so truth never chooses a favorable lead time; this is intervention recognition, not proof that the intervention was the limiting resource.','',
        '| Model | Source | Classifier | True cause | Predicted cause | Runs | Supported folds |','|---|---|---|---|---|---:|---:|']
    # The preceding long-form header is replaced with wide held-configuration matrices.
    lines=lines[:-2]
    if (out/'q3_confusion.csv').exists():
        matrix=load(out/'q3_confusion.csv')
        for key in sorted({(r['model'],r['classifier']) for r in matrix if r['source']=='B3'}):
            lines+=['',f'**B3 {key[0]} / {key[1]}**','', '| True cause → Predicted | Baseline | Host | GPU | Both | Unsupported |','|---|---:|---:|---:|---:|---:|']
            for r in matrix:
                if r['source']=='B3' and (r['model'],r['classifier'])==key:
                    lines.append('| '+' | '.join([r['true_cause'],r['baseline'],r['host-starved'],r['GPU-contended'],r['both'],r['unsupported_runs']])+' |')
        lines+=['','All confusion matrices, including the phase-1 proxy, are in q3_confusion.csv. Unsupported flat-model rows remain in the matrix and are separately counted; they cannot demonstrate unseen-class generalization.','',
            '| Model | Source | Classifier | Supported/all runs | Accuracy on supported runs |','|---|---|---|---:|---:|']
        for r in load(out/'q3_summary.csv'):lines.append(f"| {r['model']} | {r['source']} | {r['classifier']} | {r['supported_runs']}/{r['runs']} | {fmt(r['accuracy_supported'])} |")
    if not any(r['source']=='B3' for r in q3rows):lines+=['','**B3 cause comparisons are unavailable in this snapshot: the completed B3 subset has insufficient induced classes for a four-cause confusion matrix or confirmatory cause lead time.** Phase-1 proxy classes are incomplete and configurations have one/few runs; absent-class folds cannot establish generalization. Early-only classifications in `q3_predictions.csv` are diagnostic; they do not certify a lead time and can have no observed pre-miss period. Feature weights are in `q3_coefficients.csv`.']
    lines+=['','Largest mean absolute standardized logistic weights (descriptive, across held-configuration fits):','', '| Model | Source | Classifier | Cause | Leading features |','|---|---|---|---|---|']
    weights=load(out/'q3_coefficients.csv')
    for key in sorted({(r['model'],r['source'],r.get('classifier','four_class'),r['cause']) for r in weights}):
        byfeature=defaultdict(list)
        for r in weights:
            if (r['model'],r['source'],r.get('classifier','four_class'),r['cause'])==key:byfeature[r['feature']].append(abs(number(r['weight'])))
        top=sorted(byfeature,key=lambda f:mean(byfeature[f]),reverse=True)[:3]
        lines.append('| '+' | '.join((*key,', '.join(f'{f} ({fmt(mean(byfeature[f]))})' for f in top)))+' |')
    lines+=['','Pre-miss cause timing (supported held-configuration folds only):','', '| Model | Source | Classifier | Correct / eligible pre-miss first diagnoses | Median lead (s) |','|---|---|---|---:|---:|']
    for model in ('nemotron','haru'):
        for source in ('B3','phase1_proxy'):
            for classifier in ('four_class','host_gpu_bits'):
                leads=[number(r.get('cause_lead_s')) for r in q3rows if r['model']==model and r['source']==source and r.get('classifier','four_class')==classifier and r['supported'] and np.isfinite(number(r.get('cause_lead_s')))]
                eligible=sum(number(r.get('pre_miss_eligible'))==1 for r in q3rows if r['model']==model and r['source']==source and r.get('classifier','four_class')==classifier)
                lines.append(f'| {model} | {source} | {classifier} | {len(leads)}/{eligible} | {fmt(np.median(leads) if leads else None)} |')
    lines+=['','## Q4 — Policy back-of-envelope','',
        'The fixed count cap is the largest tested authoritative-baseline N for which every session passes the **observed-data** thresholds (censoring caveat above). A replay point admits/refuses the whole offered cohort at its measured N; it does not simulate partially admitting the cohort or interpolate a new N. Step admission uses pooled stage-0 step p95 over the first five steady seconds <0.8×native period. Illustrative KV/util thresholds are KV<0.9 and GPU utilization<90%; these are assumptions, not tuned optimal thresholds. These pilot rules require running the cohort and are diagnostics for a future admission decision, not counterfactual measurements of a new call.','',
        '| Model | Policy | Measured cohorts | Admitted cohorts | Failing calls in accepted cohorts | Passing calls in refused cohorts |','|---|---|---:|---:|---:|---:|']
    for model in ('nemotron','haru'):
        for policy in ('fixed_count','stage0_pilot','KV_util_pilot','multi_stage'):
            rs=[r for r in policies if r['model']==model and r['policy']==policy and r['admit'] is not None]
            lines.append(f'| {model} | {policy} | {len(rs)} | {sum(r["admit"]==1 for r in rs)} | {sum(r["observed_calls_failing_if_admitted"] or 0 for r in rs)} | {sum(r["passing_calls_refused"] or 0 for r in rs)} |')
    lines+=['','Per-replica-type/N details are in `q4_policy_replay.csv`; `q4_replica_caps.csv` gives the largest measured N accepted per rule/replica type, not an interpolated capacity. A KV cap is weakly supported because GPU pools are preallocated and occupancy is not a per-session admission measure. The multi-stage pilot diagnostic uses no alarms across five held-out H10 forecasts at seconds 14–18; it is unknown unless all five event-free forecasts exist. It covers only a selected subset of cohorts. Multi-stage optimal caps and B3 per-replica counterfactual call counts are **not identified** by these observational forecasts: no measured admission intervention or sufficiently dense per-configuration N sweep exists yet. Reporting a chosen N or saved/refused calls for that rule would invent unsupported counterfactuals.','',
        '## What this means for the research question','',
        'The data establish workload-sensitive step/batch and queue signatures, and the grouped validation above quantifies forecasting on the measured runs. Whether multi-stage signals provide actionable warning better than count or stage-0 alone must be judged jointly by held-out ranking, achieved false-alarm rate, onset coverage and measured lead; high AUROC alone does not establish an operational advantage. Controlled phase, long-age, host/GPU combination and repeated held-configuration evidence remain necessary for a final causal and policy conclusion.','',
        '## Limitations','',
        'Phase-1 offers mostly one short call cohort per configuration; seconds and sessions are correlated, bootstrap intervals are unreliable with few contributing runs, and validation does not erase hardware/configuration confounding. Configured session ceilings also change across source pools (phase-1 Nemotron 16 / Haru 64 versus phase-2 block-specific ceilings), so a pooled same-active-N comparison does not isolate audio or arrival factors. One RTX PRO 6000 Blackwell GPU type and two models do not establish broader generality. B1 injected 200 ms bursts directly contribute nominal-clock deadline violations; predicting those events does not alone establish resource-exhaustion prediction or that extra GPU capacity would help. The no-jitter sensitivity retains the same fitted predictors and changes only held-out evaluation. Completed-frame selection and substantial right-censoring limit failure visibility; session-floor labels are retrospective and processing vs audio domains differ. Host wait can include intrinsic pipeline depth; engine wall steps include CPU scheduling and synchronization, not isolated GPU kernels. Batch composition changes with the knob. The contender couples scheduling to power and clock (not a pure GPU share), MPS is a different cap and Haru lower-MPS startup fails. Incomplete per-thread/role tracing and missing Haru exact frame-step identities constrain attribution. Phase-1 short calls cannot identify long-context capacity decline; B2 longer calls remain a small number of trajectories. No routing, migration or scaling action was executed or timed, so warning lead does not by itself establish successful intervention. Phase-2 runner outputs and a final rerun are still required.','',
        '## Reproduction','',
        'CPU-only extraction: `srun -p 4RTXq -c 16 --mem=64G --time=01:00:00 ~/fdb/omni-venv/bin/python features.py --root ~/fdb/capacity_runs --out DERIVED`.',
        'Analysis: `python analyze.py --data DERIVED --out REPORT_DIR`; add `--figures` where matplotlib is available. Only derived CSVs and PNGs need transfer. No GPU jobs are submitted by this pipeline.']
    if final:
        lines[2]='Final snapshot after both runners completed their reports; all available completed attempts and exclusions are inventoried below.'
        lines=[line.replace('Phase-2 runner outputs and a final rerun are still required.','') for line in lines]
    floors={}
    for model,prefix in (('nemotron','warm-nemo-final-n1'),('haru','warm-haru-phys-n1')):
        gg=[number(r.get('lag_floor_ms')) for r in sessions if r['model']==model and r['run']==prefix]
        floors[model]=mean(gg)
    idx=lines.index('## Q1 — Same N, different outcome')
    lines[idx:idx]=[f"Reference N=1 lag floors are {fmt(floors['nemotron'])} ms (Nemotron codec) and {fmt(floors['haru'])} ms (Haru audio). Nemotron includes the approximately three-second pipeline artifact described in FEASIBILITY.md; meeting excess-lag criteria does not establish low absolute conversational latency.",'']
    factor_lines=['','Run-level factor regression (ridge log odds per training SD; descriptive, with no causal identification from pooled phase-1/phase-2 differences):','',
        '| Model | Factor | Standardized log odds | Runs |','|---|---|---:|---:|']
    for r in coeff:
        if number(r.get('identifiable'))==1:factor_lines.append(f"| {r['model']} | {r['feature']} | {fmt(r['standardized_log_odds'])} | {r['runs']} |")
    factor_lines+=['','Condition-level pass/miss/step summaries, including audio, phase, jitter, start pattern and server knobs, are in q1_condition_summary.csv. Haru B1x diagnostics were added by the coordinator after the strict-pass shift, including audio-matched N=40 and lower N=24/32/36 phase comparisons. They are exploratory and have fewer repeats. Audio mixture, call duration, source period and context age may be confounded; coefficients indicate association, not isolated causal effects.']
    if (out/'q1_condition_summary.csv').exists():
        factor_lines+=['','Phase-2 knee and long-call conditions:','', '| Model | Block | N | Phase/jitter | Audio/start | Runs | Observed pass/calls | Mean D160 % | Mean session stage-0 p95 (ms) |','|---|---|---:|---|---|---:|---:|---:|---:|']
        for r in load(out/'q1_condition_summary.csv'):
            knee=4 if r['model']=='nemotron' else 44
            if str(r['block']).lower() in ('b2','b1x') or (str(r['block']).lower()=='b1' and number(r['N'])==knee):
                factor_lines.append(f"| {r['model']} | {r['block']} | {r['N']} | {r['phase']}/{r['jitter']} | {r['audio']}/{r['start']} | {r['runs']} | {r['observed_pass']}/{r['sessions']} | {fmt(100*number(r['mean_miss_rate_160']))} | {fmt(r['mean_stage0_step_p95_ms'])} |")
    idx=lines.index('## Q2 — Early warning');lines[idx:idx]=factor_lines+['']
    lookup={(r['model'],r['policy']):r for r in metrics if r['event']=='deadline_event' and int(r['horizon'])==10}
    h=lookup.get(('haru','multi_stage'),{});c=lookup.get(('haru','count'),{});s0=lookup.get(('haru','stage0'),{});n=lookup.get(('nemotron','multi_stage'),{})
    finding=(f"At H=10 s on the available Haru runs using the deadline-crossing clock, multi-stage/count/stage-0 held-out AUROC is {fmt(h.get('AUROC'))}/{fmt(c.get('AUROC'))}/{fmt(s0.get('AUROC'))}, and AUPRC is {fmt(h.get('AUPRC'))}/{fmt(c.get('AUPRC'))}/{fmt(s0.get('AUPRC'))}. "
        f"Their achieved test false-alarm fractions are {fmt(h.get('false_alarm_rate'))}/{fmt(c.get('false_alarm_rate'))}/{fmt(s0.get('false_alarm_rate'))}; multi-stage warns {h.get('onset_runs_warned',0)}/{h.get('onset_runs_eligible',0)} eligible first onsets with median lead {fmt(h.get('median_lead_s'))} s among warned runs. "
        f"Nemotron contributes {n.get('positive_runs_available',0)} independent H10-positive run(s) after causal-history/event-free filtering, with {n.get('one_class_training_folds',0)} one-class training folds, so the independent-run support must be considered before interpreting its estimate. "
        "Ranking differences at unequal achieved false-alarm rates do not establish an actionable multi-stage advantage; the reported controlled-factor, age and held-configuration results determine the scope of the claim.")
    if (out/'q4_b3_supported_bounds.csv').exists():
        supported=load(out/'q4_b3_supported_bounds.csv')
        q4lines=['','B3 per-replica cap choices or measured bounds:','',
            '| Model | Cores / contender % | Offered N | Fixed count | KV/util pilot | Stage-0 pilot | Multi-stage pilot |',
            '|---|---|---:|---|---|---|---|']
        for key in sorted({(r['model'],r['server_cores'],r['contender_duty']) for r in supported}):
            rr=[r for r in supported if (r['model'],r['server_cores'],r['contender_duty'])==key];lookup4={r['policy']:r for r in rr}
            q4lines.append('| '+' | '.join([key[0],key[1]+' / '+key[2],rr[0]['offered_N']]+[lookup4[p]['cap_or_bound'] for p in ('fixed_count','KV_util_pilot','stage0_pilot','multi_stage')])+' |')
        q4lines+=['','Pilot caps are the largest tested N accepted in every available repeat; a rejected minimum tested load supplies only an upper bound under an explicit monotone hard-cap abstraction; non-monotone pilot decisions leave the sequential cap unidentified, and missing pilots remain unknown. The fixed cap is exact as a policy parameter, but its outcomes are unknown when that load was not measured on the replica (notably Haru cap 32 versus B3 loads 43/44). q4_b3_supported_bounds.csv gives mean failing calls at the chosen load only when that exact load was measured, the number refused under an explicit hard-cap assumption, and bounds on unnecessary refusals. A refusal is demonstrably unnecessary only when all measured full-load calls pass; otherwise the bound is 0 to the number refused. These comparisons assume exchangeable clips/seeds and stationary replicas, and do not identify individual-call counterfactuals.']
        idx=lines.index('## What this means for the research question');lines[idx:idx]=q4lines+['']
    differences=load(out/'q2_auc_differences.csv') if (out/'q2_auc_differences.csv').exists() else []
    ci_lines=['','Paired AUROC differences (multi-stage minus each baseline; 1,000 whole-run bootstrap draws):','',
        '| Model | Target clock | H (s) | Baseline | AUROC difference | 95% run-bootstrap CI | Paired runs/windows |','|---|---|---:|---|---:|---:|---:|']
    for r in differences:
        if r['policy_left']!='multi_stage' or r['event'] not in ('deadline_event','growth_event'):continue
        ci_lines.append(f"| {r['model']} | {r['event']} | {r['horizon']} | {r['policy_right']} | {fmt(r['AUROC_difference'])} | [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | {r['paired_runs']}/{r['paired_windows']} |")
    if (out/'q2_metrics_by_jitter.csv').exists():
        ci_lines+=['','No-jitter H10 sensitivity (same fitted predictors; held-out windows restricted to jitter=none):','',
            '| Model | Predictor | Runs/windows | AUROC | AUPRC | Realised FPR | Median lead (s) | Warned/eligible first onsets |','|---|---|---:|---:|---:|---:|---:|---:|']
        for r in load(out/'q2_metrics_by_jitter.csv'):
            if r['jitter_stratum']=='none' and r['event']=='deadline_event' and int(r['horizon'])==10:
                ci_lines.append(f"| {r['model']} | {r['policy']} | {r['runs']}/{r['windows']} | {fmt(r['AUROC'])} | {fmt(r['AUPRC'])} | {fmt(r['false_alarm_rate'])} | {fmt(r['median_lead_s'])} | {r['onset_runs_warned']}/{r['onset_runs_eligible']} |")
        ci_lines+=['','No-jitter H10 paired AUROC differences (multi-stage minus baseline):','', '| Model | Baseline | Difference | 95% run-bootstrap CI |','|---|---|---:|---:|']
        for r in load(out/'q2_auc_differences_by_jitter.csv'):
            if r['jitter_stratum']=='none' and r['event']=='deadline_event' and int(r['horizon'])==10 and r['policy_left']=='multi_stage':
                ci_lines.append(f"| {r['model']} | {r['policy_right']} | {fmt(r['AUROC_difference'])} | [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] |")
    ci_lines+=['','All pairwise differences are in q2_auc_differences.csv. Resampling holds fitted out-of-fold predictions fixed and resamples entire runs with replacement, paired across policies on common windows. This captures run clustering conditional on the fitted models, not the additional uncertainty of refitting models or changing configurations. A CI containing zero does not support a ranking advantage; multiple comparisons are exploratory and unadjusted.']
    idx=lines.index('## Q3 — Cause attribution');lines[idx:idx]=ci_lines+['']
    def ci_description(baseline):
        r=next((r for r in differences if r['model']=='haru' and r['event']=='deadline_event' and int(r['horizon'])==10 and r['policy_left']=='multi_stage' and r['policy_right']==baseline),None)
        return f"{baseline}: {fmt(r['AUROC_difference'])} [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]" if r else baseline+': NA'
    finding+=' Haru H10 paired AUROC difference and 95% run-bootstrap CI: '+ci_description('count')+'; '+ci_description('stage0')+'. Any interval including zero is inconclusive.'
    lines[lines.index('## What this means for the research question')+2]=finding
    caps={model:next((r['baseline_cap'] for r in policies if r['model']==model),None) for model in ('nemotron','haru')}
    lines.insert(lines.index('## Q4 — Policy back-of-envelope')+2,f"Baseline fixed count caps: Nemotron N={caps['nemotron']}; Haru N={caps['haru']}.")
    lines+=['','Figures: [step time vs N](figures/step_time_vs_N.png), [raw batch rows at the knee](figures/batch_rows_knee_by_phase.png), [H10 ROC](figures/early_warning_ROC.png), [warning lead times](figures/warning_lead_times.png), [lead vs realised FPR](figures/lead_time_vs_FPR.png), [cause signatures](figures/cause_signature.png), [call-age step time](figures/call_age_step_time.png), [knee backlog imbalance](figures/knee_backlog_imbalance.png).']
    lines.insert(lines.index('## Q3 — Cause attribution')-1,
        f"H10 positive-run support: Nemotron {n.get('positive_runs_available',0)} runs ({n.get('one_class_training_folds',0)} one-class fitting folds); Haru {h.get('positive_runs_available',0)} runs. A single positive run cannot train and independently test its failure signature in the same fold.")
    (out/'ANALYSIS.md').write_text('\n'.join(lines)+'\n')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--figures',action='store_true');ap.add_argument('--figures-only',action='store_true');ap.add_argument('--final',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    inventory=load(args.data/'inventory.csv');windows=[r for r in load(args.data/'features.csv.gz') if number(r.get('analysis_included',r.get('valid')))==1];sessions=[r for r in load(args.data/'sessions.csv.gz') if number(r.get('analysis_included',r.get('valid')))==1]
    if args.figures_only:
        metrics=load(args.data/'q2_metrics.csv');pred=load(args.data/'q2_predictions.csv.gz')
        for r in metrics:r['horizon']=int(r['horizon'])
        for r in pred:
            for k in ('horizon','y','second','alarm'):r[k]=int(r[k])
            r['score']=float(r['score'])
        figures(windows,metrics,pred,args.out/'figures');return
    effects,coeff=q1(windows,sessions,args.out);print('Q1 done',flush=True)
    metrics,pred=q2(windows,args.out);print('Q2 done',flush=True)
    cause=q3(windows,args.out);policies=q4(windows,sessions,args.out,pred);report(inventory,windows,sessions,effects,coeff,metrics,cause,policies,args.out,final=args.final)
    if args.figures:figures(windows,metrics,pred,args.out/'figures')
    print('Analysis written',args.out,flush=True)

if __name__=='__main__':main()
