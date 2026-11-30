"""Protect causality, right-censoring, tie handling and frame identity."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from features import add_forward_labels, process_run
from analyze import Logistic, preceding_features, ranking


def test_future_labels_exclude_current_and_censor_incomplete_horizons():
    rows=[dict(event=int(i==2),growth_event=0,outcome_observed=1) for i in range(8)]
    add_forward_labels(rows,(2,))
    assert rows[0]['event_in_next_2']==1
    assert rows[2]['event_in_next_2']==0
    assert rows[-2]['event_in_next_2'] is None
    rows[3]['outcome_observed']=0
    add_forward_labels(rows,(2,))
    assert rows[2]['event_in_next_2'] is None


def test_trailing_features_do_not_read_future_or_cross_run_boundaries():
    rows=[dict(run=run,second=i,active_N=i,engine_cpu_percent=i,event=int(i==5),event_in_next_5=0) for run in ('a','b') for i in range(7)]
    before=preceding_features(rows)
    rows[5]['active_N']=10000
    after=preceding_features(rows)
    assert before[0]['active_N']==after[0]['active_N']==4
    assert before[0]['engine_cpu_percent']==after[0]['engine_cpu_percent']==2
    assert after[3]['run']=='b' and after[3]['active_N']==4
    assert before[0]['event']==0


def test_ranking_groups_ties_and_imputer_uses_training_only():
    auc,ap=ranking([0,1,0,1],[.5,.5,.5,.5])
    assert auc==ap==.5
    model=Logistic().fit([[0,np.nan],[1,np.nan],[2,np.nan],[3,np.nan]],[0,0,1,1])
    assert model.keep.tolist()==[True,False]
    assert model.median.tolist()==[1.5]
    assert model.predict([[3,999]])[0]>model.predict([[0,999]])[0]
    model.predict([[1e6,0]])
    assert model.median.tolist()==[1.5]


def test_step_feature_available_at_completion_and_exact_host_wait(tmp_path):
    run=dict(model='nemotron',sessions=1,duration=20)
    (tmp_path/'run.json').write_text(json.dumps(run))
    def table(name,rows):
        import csv
        with (tmp_path/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    table('sessions',[dict(sid_client='a',sid_server='s',start=10**9,end=30*10**9,errors='[]')])
    # A long step starts in bin 10 and completes in bin 11.
    table('frames',[dict(sid_client='a',sid_server='s',k=i,t_sched=10**9+i*80_000_000,t_sent=10**9+i*80_000_000,is_drain=0) for i in range(250)])
    trace=tmp_path/'trace';trace.mkdir()
    events=[dict(ev='ws_recv',sid='s',seq=125,ts=11*10**9),
        dict(ev='step',stage='0',pid=1,t0=11*10**9+100_000_000,t1=12*10**9+100_000_000,rows=1,ts=12*10**9+100_000_000),
        dict(ev='frame_done',stage='0',sid='s',seq=125,ts=12*10**9+100_000_000),
        dict(ev='frame_done',stage='2',sid='s',seq=125,ts=12*10**9+200_000_000)]
    (trace/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    w,s,inventory=process_run(tmp_path,{'block':'test','valid':'1'})
    assert w[10]['stage0_step_p95_ms'] is None
    assert w[11]['stage0_step_p95_ms']==1000
    assert w[11]['host_wait_p50_ms']==100
    assert inventory['host_wait_exact_frames']==1
    assert s[0]['right_censored']>0 and s[0]['certifiable']==0


def test_haru_runner_layout_and_thread_pool_fallback(tmp_path):
    import csv
    def write(name, rows):
        with (tmp_path/name).open('w') as f:
            writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
    pool=tmp_path/'pool';pool.mkdir()
    (tmp_path/'run.json').write_text(json.dumps(dict(model='haru',sessions=1,server_pool=str(pool))))
    write('sessions.csv',[dict(sid_client='a',sid_server='s',start=10**9,end=25*10**9,errors='[]')])
    write('frames.csv',[dict(sid_client='a',sid_server='s',k=i,t_sched=10**9+i*400000000//3,t_sent=10**9+i*400000000//3) for i in range(150)])
    write('outputs.csv',[dict(sid_client='a',matched_k=0,t_recv=2*10**9,type='response.output_audio.delta')])
    trace=tmp_path/'server_trace';trace.mkdir();samples=tmp_path/'samplers';samples.mkdir()
    (trace/'engine.jsonl').write_text(json.dumps(dict(ev='step',stage='0',pid=2,t0=2*10**9,t1=2*10**9+10000000,ts=2*10**9+10000000,rows=1))+'\n')
    (pool/'threads.jsonl').write_text(json.dumps(dict(ts=2*10**9,threads=[dict(pid=2,tid=3,cpu_pct=72)]))+'\n')
    (samples/'gpu.jsonl').write_text(json.dumps(dict(ts=2*10**9,gpu_utilization=83))+'\n')
    w,ss,inv=process_run(tmp_path,{'block':'B3','valid':'1'})
    assert w[1]['stage0_step_p95_ms']==10
    assert w[1]['gpu_util']==83
    assert w[1]['thread_cpu_p95_percent']==72
    assert inv['outcome_domain']=='client_audio'
    assert inv['host_wait_exact_frames']==0


def test_nested_thresholds_never_use_outer_run_and_pair_fits_are_disjoint(monkeypatch):
    import forecast
    calls=[]
    class AuditModel:
        def fit(self,X,y):
            self.training=set(X[:,0]);calls.append(self.training.copy());return self
        def predict(self,X):
            assert self.training.isdisjoint(set(X[:,0]))
            return X[:,0]/10
    monkeypatch.setattr(forecast,'Logistic',AuditModel)
    X=np.array([[g,0,80,20,0] for g in range(1,5) for _ in range(2)],float)
    groups=np.repeat(['a','b','c','d'],2);y=np.tile([0,1],4)
    cols=['active_N','mean_age_s','frame_period_ms','stage0_step_p95_ms','backlog_slope_5s_fps']
    folds=forecast.nested_scores(X,y,groups,'count_logistic',cols)
    assert len(calls)==6+4  # unordered inner pairs + final outer models
    for f in folds:
        assert set(groups[f['cal_idx']])==set(groups)-{f['held']}
        assert set(groups[f['test_idx']])=={f['held']}
        assert set(f['cal_idx']).isdisjoint(set(f['test_idx']))
    assert forecast.threshold_at_fpr([0,0,0],.1)==0
    assert np.isinf(forecast.threshold_at_fpr([0],0))


def test_run_bootstrap_auc_difference_is_paired_and_handles_ties():
    from forecast import paired_auc_intervals
    pred=[]
    for run in ('a','b','c','d'):
        for second,y in enumerate([0,1]):
            for policy,score in [('multi_stage',y),('other',1-y),('tied',.5)]:
                pred.append(dict(run=run,second=second,y=y,policy=policy,score=score))
    differences,individual=paired_auc_intervals(pred,reps=100)
    row=next(r for r in differences if r['policy_left']=='multi_stage' and r['policy_right']=='other')
    assert row['AUROC_difference']==row['ci_low']==row['ci_high']==1
    assert row['excludes_zero']==1 and row['paired_runs']==4
    assert individual['tied']['paired_AUROC_ci_low']==individual['tied']['paired_AUROC_ci_high']==.5


def test_backlog_slope_heuristic_is_causal():
    rows=[dict(run='a',second=i,backlog=i*2,active_N=1) for i in range(7)]
    before=preceding_features(rows)
    rows[5]['backlog']=99999
    after=preceding_features(rows)
    assert abs(before[0]['backlog_slope_5s_fps']-2)<1e-10
    assert before[0]['backlog_slope_5s_fps']==after[0]['backlog_slope_5s_fps']


def test_compositional_cause_generalizes_to_held_combination(tmp_path):
    from analyze import q3
    windows=[]
    configurations=[(16,0),(4,0),(2,0),(1,0),(16,25),(16,50),(2,25)]
    for cores,duty in configurations:
        host=cores<=4;gpu=duty>0;cause='both' if host and gpu else 'host-starved' if host else 'GPU-contended' if gpu else 'baseline'
        for second in range(14,26):
            windows.append(dict(run=f'c{cores}-d{duty}',model='haru',block='B3',server_cores=cores,contender_duty=duty,N=44,
                cause=cause,second=second,event=int(second==23),event_first_time_s=23.5 if second==23 else None,
                active_N=44,stage0_step_p95_ms=20+100*gpu,host_wait_p99_ms=1+100*host,gpu_util=30+50*gpu,engine_cpu_percent=100+100*host))
    results=q3(windows,tmp_path)
    bits=next(r for r in results if r['run']=='c2-d25' and r['classifier']=='host_gpu_bits')
    flat=next(r for r in results if r['run']=='c2-d25' and r['classifier']=='four_class')
    assert bits['supported']==1 and bits['predicted_cause']=='both'
    assert bits['cause_alarm_correct']==1 and bits['cause_lead_s']>0
    assert flat['supported']==0


def test_flat_backlog_is_exactly_zero_not_roundoff_alarm():
    rows=[dict(run='a',second=i,backlog=37,active_N=1) for i in range(5)]
    assert preceding_features(rows)[0]['backlog_slope_5s_fps']==0

def test_true_trailing_step_quantile_is_not_smoothed_twice():
    rows=[dict(run='a',second=i,active_N=1,stage0_step_p95_ms=10,stage0_trailing5_step_p95_ms=i*10) for i in range(5)]
    assert preceding_features(rows)[0]['stage0_trailing5_step_p95_ms']==40


def test_policy_does_not_invent_failure_counts_at_unmeasured_cap(tmp_path):
    from analyze import q4
    sessions=[];windows=[]
    for run,n,block,passed in [('warm-haru-phys-n32',32,'phase1',1),('b3-n43',43,'B3',0),('b3-n44',44,'B3',0)]:
        for i in range(n):
            sessions.append(dict(run=run,model='haru',block=block,N=n,observed_pass=passed,miss_rate_160=0 if passed else .02,
                server_cores=16,contender_duty=0,mps_pct=100,cause='baseline'))
        for second in range(10,20):
            windows.append(dict(run=run,model='haru',second=second,stage0_trailing5_step_p95_ms=80,stage0_step_p95_ms=80,frame_period_ms=1000/7.5,gpu_util=80,kv_usage_fraction=.1))
    q4(windows,sessions,tmp_path)
    from features import records
    bounds=list(records(tmp_path/'q4_b3_supported_bounds.csv'))
    cap=next(r for r in bounds if r['policy']=='fixed_count')
    assert cap['chosen_cap']=='32' and cap['cap_load_measured']=='0'
    assert cap['mean_failing_calls_at_chosen_load']=='' and cap['refused_calls_if_cap_applied']=='12'
    stage=next(r for r in bounds if r['policy']=='stage0_pilot')
    assert stage['chosen_cap']=='44' and stage['mean_failing_calls_at_chosen_load']=='44.0'
    learned=next(r for r in bounds if r['policy']=='multi_stage')
    assert learned['chosen_cap']=='' and learned['cap_or_bound'].startswith('unknown')
    for r in windows:
        if r['run']=='b3-n43':r['stage0_trailing5_step_p95_ms']=120
    q4(windows,sessions,tmp_path)
    stage=next(r for r in records(tmp_path/'q4_b3_supported_bounds.csv') if r['policy']=='stage0_pilot')
    assert stage['non_monotone']=='1' and stage['chosen_cap']==''
    assert stage['cap_or_bound'].startswith('non-monotone')


def test_deadline_target_precedes_late_arrival_and_uses_early_history(tmp_path):
    import csv
    (tmp_path/'run.json').write_text(json.dumps(dict(model='nemotron',sessions=1)))
    def write(name,rows):
        with (tmp_path/(name+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
    write('sessions',[dict(sid_client='a',sid_server='s',start=10**9,end=30*10**9,errors='[]')])
    frames=[dict(sid_client='a',sid_server='s',k=k,t_sched=10**9+k*80_000_000,t_sent=10**9+k*80_000_000) for k in range(250)]
    write('frames',frames);trace=tmp_path/'trace';trace.mkdir()
    events=[dict(ev='frame_done',stage='2',sid='s',seq=f['k'],ts=f['t_sched']+(100_000_000 if f['k']<150 else 1_500_000_000)) for f in frames]
    (trace/'codec.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    windows,session,inv=process_run(tmp_path,{'valid':'1','block':'test'})
    # Frame 150 is scheduled at absolute 13 s: floor=100 ms, due=13.260 s,
    # and its actual arrival is 14.500 s. A forecast must not borrow 1.24 s of lead.
    assert session[0]['lag_floor_ms']==100
    assert abs(windows[12]['deadline_first_time_s']-12.26)<1e-9
    assert windows[12]['deadline_miss160_count']>0 and windows[12]['miss160_count']==0
    assert windows[4]['deadline_event_in_next_10']==1
    assert windows[4]['deadline_outcome_observed']==1


def test_nested_forecast_case_emits_heuristics_curves_and_paired_differences():
    from forecast import forecast_case
    data=[];windows=[]
    for n in (2,3,4,5):
        run=f'n{n}'
        for second in range(4,8):
            data.append(dict(run=run,model='nemotron',N=n,second=second,active_N=n,mean_age_s=second+1,frame_period_ms=80,
                stage0_step_p95_ms=n*10,stage0_trailing5_step_p95_ms=n*10,backlog_slope_5s_fps=n-3,jitter='none',deadline_event_in_next_5=int(n>=4)))
        windows.append(dict(run=run,second=9,deadline_event=int(n>=4),deadline_first_time_s=9.5 if n>=4 else None))
    metrics,pred,curve,thresholds,weights,differences,by_jitter,by_jitter_differences=forecast_case(('nemotron','deadline_event',5,data,windows))
    assert len(metrics)==7 and len(pred)==16*7
    backlog=next(r for r in metrics if r['policy']=='backlog_slope_rule')
    assert backlog['false_alarm_rate']==0 and backlog['recall']==1
    assert backlog['median_lead_s']==4.5
    assert {r['target_calibration_FPR'] for r in curve}>={0,.1,1}
    assert len(differences)==21 and len(by_jitter_differences)==21
    assert all(r['jitter_stratum']=='none' for r in by_jitter)


def test_rolling_growth_matches_design_input_time_units(tmp_path):
    import csv
    (tmp_path/'run.json').write_text(json.dumps(dict(model='nemotron',sessions=1)))
    def write(name,rows):
        with (tmp_path/(name+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
    write('sessions',[dict(sid_client='a',sid_server='s',start=10**9,end=30*10**9,errors='[]')])
    frames=[dict(sid_client='a',sid_server='s',k=k,t_sched=10**9+k*80_000_000,t_sent=10**9+k*80_000_000) for k in range(250)]
    write('frames',frames);trace=tmp_path/'trace';trace.mkdir()
    events=[dict(ev='frame_done',stage='2',sid='s',seq=k,ts=1_100_000_000+k*100_000_000) for k in range(250)]
    (trace/'codec.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    windows,_,_=process_run(tmp_path,{'valid':'1','block':'test'})
    # Each 80 ms of input adds 20 ms lag: 250 ms/s in DESIGN units.
    # Against 100 ms completion spacing the diagnostic would be 200 ms/s.
    assert abs(windows[17]['rolling_lag_slope_ms_s']-250)<1e-6
    assert abs(windows[17]['completion_clock_rolling_lag_slope_ms_s']-200)<1e-6
