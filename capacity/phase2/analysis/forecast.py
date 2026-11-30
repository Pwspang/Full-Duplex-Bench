"""Nested, run-grouped forecasting, heuristic baselines and paired uncertainty.

Outer held runs never enter fitting or threshold selection. For each outer
fold, inner leave-one-run-out scores on the remaining runs calibrate alarms.
Pair fits exclude both outer and inner runs; symmetric pairs share a fit.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import math
import multiprocessing as mp
import os
import numpy as np
from analyze import Logistic, number, mean, numeric, ranking, preceding_features
from features import write_csv

POLICIES=('count','count_logistic','count_age_projection','stage0','multi_stage','backlog_slope_rule','stage0_ratio_rule')
ALPHAS=(0.,.01,.025,.05,.10,.20,.30,.50,1.)


def threshold_at_fpr(negative_scores,alpha):
    x=np.asarray(negative_scores,float);x=x[np.isfinite(x)]
    if not len(x):return np.nan
    if alpha<=0:return np.inf
    if alpha>=1:return -np.inf
    return float(np.quantile(x,1-alpha,method='higher'))


def projected_steps(X,train,test):
    # Columns are N, mean age, frame period, observed stage-0 p95.
    def design(idx):
        n=np.nan_to_num(X[idx,0]);age=np.nan_to_num(X[idx,1])
        return np.column_stack((np.ones(len(idx)),n,age,n*age))
    good=train[np.isfinite(X[train,3])]
    if len(good)<4:return np.full(len(test),np.nan)
    A=design(good);beta=np.linalg.solve(A.T@A+np.diag([0,1e-4,1e-4,1e-4]),A.T@X[good,3])
    return design(test)@beta/X[test,2]


def nested_scores(X,y,groups,policy,columns):
    """Return outer test and inner-OOF calibration scores for each held run.

    This is intentionally exposed so tests can audit every pair's boundaries.
    """
    runs=sorted(set(groups));groups=np.asarray(groups);indices={r:np.flatnonzero(groups==r) for r in runs}
    if len(runs)<3:return []
    stage_col='stage0_trailing5_step_p95_ms' if 'stage0_trailing5_step_p95_ms' in columns else 'stage0_step_p95_ms'
    if policy=='count':scores=X[:,columns.index('active_N')]
    elif policy=='backlog_slope_rule':scores=X[:,columns.index('backlog_slope_5s_fps')]
    elif policy=='stage0_ratio_rule':scores=X[:,columns.index(stage_col)]/X[:,columns.index('frame_period_ms')]
    else:scores=None
    chosen=([columns.index('active_N')] if policy=='count_logistic' else [columns.index(stage_col)] if policy=='stage0'
            else [i for i,c in enumerate(columns) if c!='frame_period_ms'])
    projection_columns=[columns.index(c) for c in ('active_N','mean_age_s','frame_period_ms',stage_col)]
    def score(fit,test):
        if scores is not None:return scores[test],None
        if policy=='count_age_projection':return projected_steps(X[:,projection_columns],fit,test),None
        model=Logistic().fit(X[np.ix_(fit,chosen)],y[fit])
        return model.predict(X[np.ix_(test,chosen)]),model
    # Inner model for (outer A, inner B) fits the same data as (outer B, inner A).
    pair={};pair_one_class={}
    for a,b in combinations(runs,2):
        train=np.flatnonzero((groups!=a)&(groups!=b));test=np.r_[indices[a],indices[b]]
        p,_=score(train,test)
        pair[(a,b)]=p[:len(indices[a])];pair[(b,a)]=p[len(indices[a]):]
        pair_one_class[(a,b)]=len(np.unique(y[train]))<2
    result=[]
    for held in runs:
        fit=np.flatnonzero(groups!=held);test=indices[held];tp,model=score(fit,test)
        cal_idx=[];cal_score=[]
        for inner in runs:
            if inner==held:continue
            # Pair entry (inner,held) predicts inner on a fit excluding both.
            cal_idx.extend(indices[inner]);cal_score.extend(pair[(inner,held)])
        cal_idx=np.asarray(cal_idx,int);cal_score=np.asarray(cal_score,float)
        result.append(dict(held=held,test_idx=test,test_score=tp,cal_idx=cal_idx,cal_score=cal_score,
            one_class=int(len(np.unique(y[fit]))<2),model=model,chosen=chosen,
            inner_one_class=sum(pair_one_class[tuple(sorted((held,r)))] for r in runs if r!=held)))
    return result


def first_events(windows,event):
    result={}
    for r in windows:
        if number(r.get(event))!=1:continue
        t=number(r.get('deadline_first_time_s' if event=='deadline_event' else 'event_first_time_s')) if event in ('event','deadline_event') else np.nan
        if not np.isfinite(t):t=number(r['second'])+1
        result[r['run']]=min(result.get(r['run'],math.inf),t)
    return result


def alarm_metrics(pred,first,horizon,thresholds=None):
    y=np.asarray([r['y'] for r in pred]);
    alarm=np.asarray([r['score']>(thresholds[r['run']] if thresholds is not None else r['threshold']) for r in pred])
    eligible=warned=0;leads=[];byrun=defaultdict(list)
    for r,a in zip(pred,alarm):byrun[r['run']].append((r,a))
    for run,rows in byrun.items():
        t=first.get(run)
        if t is None:continue
        candidates=[(r,a) for r,a in rows if t-horizon<=r['second']+1<t]
        if not candidates:continue
        eligible+=1;times=[r['second']+1 for r,a in candidates if a]
        if times:warned+=1;leads.append(t-min(times))
    return dict(false_alarm_rate=float(alarm[y==0].mean()) if np.any(y==0) else None,
        recall=float(alarm[y==1].mean()) if np.any(y==1) else None,
        median_lead_s=float(np.median(leads)) if leads else None,onset_runs_eligible=eligible,onset_runs_warned=warned)


def paired_auc_intervals(predictions,reps=1000,seed=42):
    """Paired bootstrap of entire held-out runs, conditional on OOF predictions.

    Weighted tied-score U-statistics avoid sorting/duplicating all windows in
    every resample. Every comparison uses exactly the same paired windows.
    """
    bypolicy=defaultdict(dict)
    for r in predictions:bypolicy[r['policy']][(r['run'],r['second'])]=r
    policies=sorted(bypolicy)
    if len(policies)<2:return [],{}
    keys=sorted(set.intersection(*(set(bypolicy[p]) for p in policies)))
    if not keys:return [],{}
    runs=sorted({k[0] for k in keys});ridx={r:i for i,r in enumerate(runs)}
    group=np.asarray([ridx[k[0]] for k in keys]);y=np.asarray([bypolicy[policies[0]][k]['y'] for k in keys],int)
    caches={};point={};draws={p:[] for p in policies}
    for p in policies:
        scores=np.asarray([bypolicy[p][k]['score'] for k in keys]);order=np.argsort(scores,kind='stable');sp=scores[order]
        starts=np.r_[0,np.flatnonzero(np.diff(sp)!=0)+1]
        caches[p]=(order,starts);point[p]=ranking(y,scores)[0]
    rng=np.random.default_rng(seed)
    for _ in range(reps):
        counts=rng.multinomial(len(runs),np.full(len(runs),1/len(runs)));w=counts[group]
        pos=float(w@y);neg=float(w@(1-y))
        if not pos or not neg:continue
        for p,(order,starts) in caches.items():
            wp=np.add.reduceat((w*y)[order],starts);wn=np.add.reduceat((w*(1-y))[order],starts)
            draws[p].append(float(wp@(np.cumsum(wn)-.5*wn)/(pos*neg)))
    individual={}
    for p in policies:
        a=np.asarray(draws[p]);individual[p]=dict(paired_AUROC=point[p],paired_AUROC_windows=len(keys),paired_AUROC_ci_low=float(np.percentile(a,2.5)) if len(a) else None,
            paired_AUROC_ci_high=float(np.percentile(a,97.5)) if len(a) else None,bootstrap_valid_draws=len(a))
    differences=[]
    for a,b in combinations(policies,2):
        if a=='multi_stage':left,right=a,b
        elif b=='multi_stage':left,right=b,a
        else:left,right=a,b
        delta=np.asarray(draws[left])-np.asarray(draws[right]);lo=float(np.percentile(delta,2.5)) if len(delta) else None;hi=float(np.percentile(delta,97.5)) if len(delta) else None
        differences.append(dict(policy_left=left,policy_right=right,AUROC_difference=point[left]-point[right],ci_low=lo,ci_high=hi,
            excludes_zero=int(lo is not None and (lo>0 or hi<0)),paired_runs=len(runs),paired_windows=len(keys),bootstrap_valid_draws=len(delta)))
    return differences,individual


def forecast_case(task):
    model,event,horizon,data,windows=task;target='deadline_event' if event=='deadline_event_steady' else event;label=f'{target}_in_next_{horizon}'
    columns=sorted(set(c for r in data for c in r if c in ('active_N','mean_age_s','max_age_s','admitted_N','host_wait_p50_ms','host_wait_p99_ms',
        'api_cpu_percent','engine_cpu_percent','orchestrator_cpu_percent','thread_cpu_p95_percent','thread_cpu_max_percent','thread_busy_fraction','gpu_util','gpu_power_w','sm_clock_mhz','kv_usage_fraction',
        'backlog','backlog_slope_5s_fps','session_backlog_range','session_backlog_max','session_backlog_cv','min_session_processed_fps','session_processed_fps_cv','offered_fps','processed_fps','frame_period_ms') or c.startswith('stage')))
    columns=[c for c in columns if any(np.isfinite(number(r.get(c))) for r in data)]
    # Keep missing heuristic columns for honest unscorable windows, never replace them with zero.
    for c in ('backlog_slope_5s_fps','stage0_step_p95_ms','frame_period_ms','active_N','mean_age_s'):
        if c not in columns:columns.append(c)
    X=numeric(data,columns);y=np.asarray([int(number(r[label])) for r in data]);groups=[r['run'] for r in data]
    first=first_events(windows,target);metrics=[];predictions=[];curves=[];threshold_rows=[];weights=[]
    common=dict(model=model,event=event,horizon=horizon)
    for policy in POLICIES:
        pred=[];folds=nested_scores(X,y,groups,policy,columns);thresholds_by_alpha={a:{} for a in ALPHAS}
        for fold in folds:
            held=fold['held'];neg=fold['cal_score'][y[fold['cal_idx']]==0];neg=neg[np.isfinite(neg)]
            if not len(neg) and not policy.endswith('_rule'):continue
            for alpha in ALPHAS:
                threshold=threshold_at_fpr(neg,alpha)
                if np.isnan(threshold):continue
                thresholds_by_alpha[alpha][held]=threshold
                threshold_rows.append(dict(common,policy=policy,held_run=held,target_calibration_FPR=alpha,threshold=threshold,
                    inner_negative_windows=len(neg),inner_runs=len(set(groups))-1,inner_one_class_folds=fold['inner_one_class']))
            default=0. if policy=='backlog_slope_rule' else .8 if policy=='stage0_ratio_rule' else thresholds_by_alpha[.1][held]
            for idx,score in zip(fold['test_idx'],fold['test_score']):
                if not np.isfinite(score):continue
                r=data[idx];pred.append(dict(common,policy=policy,run=held,second=int(number(r['second'])),y=int(y[idx]),score=float(score),
                    threshold=default,alarm=int(score>default)))
            if event=='deadline_event' and horizon==10 and fold['model'] is not None:
                m=fold['model'];kept=[columns[c] for c,k in zip(fold['chosen'],m.keep) if k]
                for c,b in zip(kept,m.beta[1:]):weights.append(dict(model=model,policy=policy,held_run=held,feature=c,standardized_log_odds=float(b)))
        predictions.extend(pred)
        if not pred:
            metrics.append(dict(common,policy=policy,windows=0,runs=0));continue
        yy=np.array([r['y'] for r in pred]);pp=np.array([r['score'] for r in pred]);auc,ap=ranking(yy,pp)
        within=[ranking([r['y'] for r in pred if r['run']==run],[r['score'] for r in pred if r['run']==run]) for run in sorted({r['run'] for r in pred})]
        metrics.append(dict(common,policy=policy,windows=len(pred),runs=len({r['run'] for r in pred}),AUROC=auc,AUPRC=ap,positive_fraction=float(yy.mean()),
            mean_within_run_AUROC=mean([x[0] for x in within]),mean_within_run_AUPRC=mean([x[1] for x in within]),
            positive_runs_available=len({r['run'] for r in pred if r['y']}),one_class_training_folds=sum(f['one_class'] for f in folds),
            stage0_signal='exact_5s_p95' if 'stage0_trailing5_step_p95_ms' in columns else 'legacy_mean_1s_p95',
            nominal_FPR=None if policy.endswith('_rule') else .1,**alarm_metrics(pred,first,horizon)))
        for alpha,thresholds in thresholds_by_alpha.items():
            if all(r['run'] in thresholds for r in pred):curves.append(dict(common,policy=policy,target_calibration_FPR=alpha,**alarm_metrics(pred,first,horizon,thresholds)))
    differences,individual=paired_auc_intervals(predictions)
    for r in differences:r.update(common)
    for r in metrics:r.update(individual.get(r['policy'],{}))
    sensitivity=[];sensitivity_differences=[]
    jitter_by_run={r['run']:str(r.get('jitter','none')).split(':')[0] for r in data}
    for jitter in ('none','gauss','burst'):
        subset=[r for r in predictions if jitter_by_run.get(r['run'])==jitter]
        if not subset:continue
        dd,_=paired_auc_intervals(subset)
        for r in dd:r.update(common,jitter_stratum=jitter)
        sensitivity_differences.extend(dd)
        for policy in POLICIES:
            pp=[r for r in subset if r['policy']==policy]
            if not pp:continue
            yy=np.asarray([r['y'] for r in pp]);auc,ap=ranking(yy,[r['score'] for r in pp])
            sensitivity.append(dict(common,jitter_stratum=jitter,policy=policy,runs=len({r['run'] for r in pp}),windows=len(pp),
                positive_fraction=float(yy.mean()),AUROC=auc,AUPRC=ap,**alarm_metrics(pp,first,horizon)))
    return metrics,predictions,curves,threshold_rows,weights,differences,sensitivity,sensitivity_differences


def run_forecasts(windows,out):
    rows=preceding_features(windows);tasks=[]
    for model in ('nemotron','haru'):
        ww=[r for r in windows if r['model']==model]
        for event in ('deadline_event','deadline_event_steady','event','growth_event'):
            for h in (5,10,30):
                target='deadline_event' if event=='deadline_event_steady' else event
                data=[r for r in rows if r['model']==model and number(r['second'])>=(4 if event=='deadline_event' else 14) and number(r.get(target))==0 and number(r.get('deadline_outcome_observed' if target=='deadline_event' else 'outcome_observed'))==1
                    and np.isfinite(number(r.get(f'{target}_in_next_{h}')))]
                tasks.append((model,event,h,data,ww))
    workers=min(int(os.environ.get('CAP_ANALYSIS_WORKERS','1')),len(tasks))
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork')) as pool:results=list(pool.map(forecast_case,tasks))
    else:results=[forecast_case(t) for t in tasks]
    combined=[sum((r[i] for r in results),[]) for i in range(8)]
    for filename,rows in zip(('q2_metrics.csv','q2_predictions.csv.gz','q2_lead_fpr_curve.csv','q2_thresholds.csv.gz','q2_coefficients.csv.gz','q2_auc_differences.csv','q2_metrics_by_jitter.csv','q2_auc_differences_by_jitter.csv'),combined):write_csv(out/filename,rows)
    physical=[]
    for model,event,h,_,_ in tasks:
        target='deadline_event' if event=='deadline_event_steady' else event;first=first_events([r for r in windows if r['model']==model],target)
        for policy,threshold in (('count_age_projection',1.),('stage0_ratio_rule',.8),('backlog_slope_rule',0.)):
            pred=[r for r in combined[1] if r['model']==model and r['event']==event and r['horizon']==h and r['policy']==policy]
            if pred:physical.append(dict(model=model,event=event,horizon=h,policy=policy,fixed_threshold=threshold,runs=len({r['run'] for r in pred}),windows=len(pred),
                **alarm_metrics(pred,first,h,{r['run']:threshold for r in pred})))
    write_csv(out/'q2_physical_operating_points.csv',physical)
    for legacy in ('q2_thresholds.csv','q2_coefficients.csv'):(out/legacy).unlink(missing_ok=True)
    return combined[0],combined[1]
