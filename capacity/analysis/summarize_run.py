#!/usr/bin/env python3
"""Compute frame lag, deadlines, offline playout and trace/sampler joins."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from capacity.loadgen.common import FRAME_NS, frame_offset_ns, frame_count, rows, write_csv, json_write, open_text


def percentile(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def is_drain(frame):
    return str(frame.get('is_drain','0')).lower() in ('1','true')


def capacity_window(session, run, warmup, steady_end):
    start = int(session['start']) + int(session.get('phase_offset') or 0)
    lo = start + int(warmup*1e9)
    real_end = int(session.get('real_end_sched') or 0) or start+int(run['duration']*1e9)
    hi = min(real_end,int(session['end']))
    if steady_end is not None:
        hi = min(hi,start+int(steady_end*1e9))
    if not int(session['start']):
        hi = lo
    return start,lo,hi


def playout_events(arrivals, buffer_ms, frame_ns=FRAME_NS, period_den=1):
    """Observed stalls; do not invent arrivals for right-censored packets."""
    if not arrivals:
        return []
    first_k, first_t = arrivals[0]
    start = first_t+int(buffer_ms*1e6)-frame_offset_ns(first_k,frame_ns,period_den)
    shift=0; events=[]
    for k,arrival in arrivals:
        due=start+frame_offset_ns(k,frame_ns,period_den)+shift
        if arrival>due:
            events.append({'k':k,'t_start':due,'t_end':arrival,'stall_ns':arrival-due})
            shift+=arrival-due
    return events


def playout(arrivals, buffer_ms, frame_ns=FRAME_NS, period_den=1):
    return [(e['k'],e['stall_ns']) for e in playout_events(arrivals,buffer_ms,frame_ns,period_den)]


def stall_row(event, sid, source, stage, buffer_ms, start, period_num, period_den):
    return {'sid_client':sid,'source':source,'stage':stage,'buffer_ms':buffer_ms,'k':event['k'],
            't_sched':start+frame_offset_ns(event['k'],period_num,period_den),
            't_start':event['t_start'],'t_end':event['t_end'],'stall_ms':event['stall_ns']/1e6,
            'time_s':(event['t_start']-start)/1e9,
            'frame_age_s':frame_offset_ns(event['k'],period_num,period_den)/1e9}


def lag_slope(times_ns, lags_ms):
    if len(times_ns) < 2 or max(times_ns) == min(times_ns):
        return None
    x = (np.asarray(times_ns, dtype=np.float64) - times_ns[0]) / 1e9
    y = np.asarray(lags_ms, dtype=np.float64)
    return float(np.dot(x-x.mean(), y-y.mean()) / np.dot(x-x.mean(), x-x.mean()))


def load_jsonl(directory, recursive=True):
    if not directory:
        return []
    records = []
    for path in sorted(Path(directory).rglob('*.jsonl*') if recursive else Path(directory).glob('*.jsonl*')):
        with open_text(path) as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    return records


def decompose(frame, output, server_sid, trace):
    """Exact only with seq on both endpoints and per-step seqs (or sid/seq)."""
    k = int(frame['k'])
    recvs = [r for r in trace if r.get('ev') == 'ws_recv' and r.get('sid') == server_sid and r.get('seq') == k]
    event_seq = output.get('server_event_seq')
    sends = [r for r in trace if r.get('ev') == 'ws_send' and r.get('sid') == server_sid
             and r.get('type') == output['type'] and
             (r.get('seq') == k or (event_seq not in ('', None) and str(r.get('server_event_seq')) == str(event_seq)))]
    recv = recvs[0]['ts'] if len(recvs) == 1 else None
    send = sends[0]['ts'] if len(sends) == 1 else None
    if recv is None and send is None:
        return None
    result = {'attribution': 'endpoint_only'}
    if recv is not None:
        result['ingress_ms'] = (recv-int(frame['t_sent']))/1e6
    if send is not None:
        result['egress_ms'] = (int(output['t_recv'])-send)/1e6
    steps = []
    for r in trace:
        if recv is None or r.get('ev') != 'step' or r.get('t0', 0) < recv or r.get('t1', 0) > (send or int(output['t_recv'])):
            continue
        explicit = r.get('sid') == server_sid and r.get('seq') == k
        if isinstance(r.get('seqs'), list) and isinstance(r.get('sids'), list):
            explicit |= (server_sid, k) in zip(r['sids'], r['seqs'])
        if explicit:
            steps.append(r)
    if steps:
        result['host_wait_ms'] = (min(s['t0'] for s in steps)-recv)/1e6
        gpu = defaultdict(float)
        for step in steps:
            gpu[str(step['stage'])] += (step['t1']-step['t0']) / 1e6
        result['gpu_ms_by_stage'] = dict(gpu)
        if send is not None:
            result['interstage_and_post_ms'] = (send-recv)/1e6 - result['host_wait_ms'] - sum(gpu.values())
        result['attribution'] = 'explicit_step_sequences'

    return result


def sampler_records(directory, run):
    """Normalize JSONL/CSV sampler records onto the shared monotonic clock."""
    if not directory:
        return []
    records = load_jsonl(directory, recursive=False)
    for path in sorted(Path(directory).glob('*.csv*')):
        with open_text(path) as f:
            records.extend(dict(r) for r in csv.DictReader(f, skipinitialspace=True))
    expanded = []
    for record in records:
        if isinstance(record.get('processes'), list):
            for i, process in enumerate(record['processes']):
                name = str(process.get('name', '')).lower()
                role = process.get('role') or ('api' if i == 0 else 'orchestrator' if 'orchestr' in name else 'engine')
                expanded.append({**record, **process, 'role': role})
        else:
            expanded.append(record)
    result = []
    for record in expanded:
        r = {str(k).strip(): v for k, v in record.items() if k is not None}
        ts = r.get('monotonic_ns') or r.get('mono_ns') or r.get('t_mono_ns') or r.get('ts')
        if ts is None:
            wall = r.get('wall_ns') or r.get('time_ns') or r.get('wall_time_ns')
            if wall is None and r.get('timestamp'):
                try:
                    wall = int(datetime.strptime(r['timestamp'].strip(), '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()*1e9)
                except ValueError:
                    continue
            if wall is not None:
                ts = int(wall) - run['wall_ns'] + run['monotonic_ns']
            elif r.get('ts'):
                ts = int(r['ts'])
        if ts is None:
            continue
        r['ts'] = int(ts); result.append(r)
    return result


def processing_metrics(run, sessions, frames, trace, warmup, steady_end, health, root, session_metrics, timeline_rows, stall_records, censored_records):
    """Exact model-frame completion lag; never masquerades as client audio arrival."""
    frames = [f for f in frames if not is_drain(f)]
    known_frames = {(str(f.get('sid_server','')), int(f['k'])) for f in frames}
    observation_ends = {str(s['sid_server']):int(s['end']) for s in sessions}
    done = defaultdict(dict)
    duplicate = defaultdict(int)
    for event in trace:
        if event.get('ev') != 'frame_done' or event.get('sid') is None or not isinstance(event.get('seq'), int):
            continue
        stage = str(event.get('stage', 'unknown'))
        key = (str(event['sid']), event['seq'])
        if key not in known_frames or int(event['ts'])>observation_ends.get(key[0],-1):
            continue
        if key in done[stage]:
            duplicate[stage] += 1
        if key not in done[stage] or event['ts'] < done[stage][key]['ts']:
            done[stage][key] = event
    if not done:
        return {'available': False, 'reason': 'No per-input frame_done trace records; wire audio remains unmatched where input indices are absent.'}
    period_num = int(run.get('period_num_ns', run.get('frame_ns', FRAME_NS)))
    period_den = int(run.get('period_den', 1))
    native_ms = period_num/period_den/1e6
    origin = min((int(f['t_sched']) for f in frames), default=run['monotonic_ns'])
    frames_by_session = defaultdict(list)
    for frame in frames:
        frames_by_session[frame['sid_client']].append(frame)
    main_metrics = {s['sid_client']: s for s in session_metrics}
    result = {'available': True, 'lag_basis': 'server_frame_done_ts_minus_input_t_sched',
              'includes_client_receive_or_egress': False, 'certifies_audio_playout_capacity': False,
              'stages': {}}
    lag_records = []
    offered_bins = defaultdict(int)
    for frame in frames:
        offered_bins[(int(frame['t_sent'])-origin)//1_000_000_000] += 1
    live_sessions = [session for session in sessions if int(session['start'])]
    wall_end = max((capacity_window(session,run,0,None)[2] for session in live_sessions),default=origin)
    offered_window_s = max(0,(wall_end-origin)/1e9)
    primary_stage = '2' if '2' in done else sorted(done)[-1]
    for stage, index in sorted(done.items()):
        stage_sessions = []
        all_vals = []
        all_arrival_vals = []
        misses = {80: 0, 160: 0, 'native': 0}
        n_expected = n_missing = 0
        exposure_sum = 0.
        virtual_stalls = {b: 0 for b in (80,160,320)}
        virtual_stall_ns = {b: 0 for b in (80,160,320)}
        per_second = defaultdict(list)
        arrival_second = defaultdict(list)
        completion_bins = defaultdict(int)
        completed_in_offered_window = 0
        for event in index.values():
            completion_bins[(int(event['ts'])-origin)//1_000_000_000] += 1
            completed_in_offered_window += int(origin <= int(event['ts']) < wall_end)
        for session in sessions:
            sid = session['sid_client']; server_sid = session['sid_server']
            start,lo,hi = capacity_window(session,run,warmup,steady_end)
            exposure = max(0,hi-lo)/1e9
            input_end = capacity_window(session,run,0,None)[2]
            input_seconds = max(0,(input_end-start)/1e9)
            expected = sum(lo<=int(f['t_sched'])<hi for f in frames_by_session[sid])
            vals, times, arrivals = [], [], []
            arrival_vals, arrival_times = [], []
            completed_during_offer = 0
            for frame in frames_by_session[sid]:
                k = int(frame['k']); sched = int(frame['t_sched'])
                event = index.get((server_sid, k))
                if event is None:
                    if lo<=sched<hi:
                        censored_records.append({'sid_client':sid,'source':'server_completion','stage':stage,
                                                 'k':k,'t_sched':sched,'t_censor':session['end']})
                    continue
                ts = int(event['ts']); lag = (ts-sched)/1e6
                steady = lo <= sched < hi
                arrivals.append((k,ts))
                completed_during_offer += int(start <= ts < input_end)
                arrival_second[(ts-origin)//1_000_000_000].append(lag)
                if steady and lo <= ts < hi:
                    arrival_vals.append(lag); arrival_times.append(ts)
                lag_records.append({'sid_client': sid, 'sid_server': server_sid, 'k': k, 'stage': stage,
                                    't_sched': sched, 't_done': ts, 'processing_lag_ms': lag, 'steady': int(steady),
                                    'req_id': event.get('req_id',''), 'seq_mapping': event.get('seq_mapping','')})
                if steady:
                    vals.append(lag); times.append(sched)
                    per_second[(sched-origin)//1_000_000_000].append(lag)
            missing = max(0,expected-len(vals)); floor = percentile(vals,5)
            per = {'sid_client': sid, 'frames': expected, 'matched': len(vals), 'missing': missing, 'right_censored':missing,
                   'deadline_denominator':len(vals),
                   'offered_total':len(frames_by_session[sid]), 'completed_total':len(arrivals),
                   'backlog_frames':max(0,len(frames_by_session[sid])-len(arrivals)),
                   'offered_frames_per_s':len(frames_by_session[sid])/input_seconds if input_seconds else None,
                   'processed_frames_per_s':completed_during_offer/input_seconds if input_seconds else None,
                   'completion_window_lag_slope_ms_per_s':lag_slope(arrival_times,arrival_vals),
                   'completion_window_lag_p99_ms':percentile(arrival_vals,99),
                   'steady_seconds': exposure, 'lag_floor_ms': floor, 'lag_p50_ms': percentile(vals,50),
                   'lag_p99_ms': percentile(vals,99), 'lag_slope_ms_per_s': lag_slope(times,vals)}
            for deadline,key in ((80,80),(160,160),(native_ms,'native')):
                count = sum(v-floor > deadline for v in vals) if floor is not None else 0
                misses[key] += count
                per[f'miss_rate_{key}'] = count/len(vals) if vals else None
            for b in (80,160,320):
                events = [e for e in playout_events(sorted(arrivals),b,period_num,period_den)
                          if lo<=start+frame_offset_ns(e['k'],period_num,period_den)<hi]
                stall_records.extend(stall_row(e,sid,'server_completion',stage,b,start,period_num,period_den) for e in events)
                virtual_stalls[b] += len(events); virtual_stall_ns[b] += sum(e['stall_ns'] for e in events)
            for key,value in per.items():
                if key != 'sid_client':
                    main_metrics[sid][f'processing_stage_{stage}_{key}'] = value
            stage_sessions.append(per); all_vals.extend(vals); all_arrival_vals.extend(arrival_vals)
            n_expected += expected; n_missing += missing; exposure_sum += exposure
        slopes = [p['lag_slope_ms_per_s'] for p in stage_sessions if p['lag_slope_ms_per_s'] is not None]
        arrival_slopes = [p['completion_window_lag_slope_ms_per_s'] for p in stage_sessions if p['completion_window_lag_slope_ms_per_s'] is not None]
        pooled = {'offered_total':len(frames), 'completed_total':len(index), 'backlog_frames':max(0,len(frames)-len(index)),
                  'offered_frames_per_s':len(frames)/offered_window_s if offered_window_s else None,
                  'processed_frames_per_s':completed_in_offered_window/offered_window_s if offered_window_s else None,
                  'completion_window_max_session_lag_slope_ms_per_s':max(arrival_slopes) if arrival_slopes else None,
                  'completion_window_lag_p50_ms':percentile(all_arrival_vals,50),
                  'completion_window_lag_p99_ms':percentile(all_arrival_vals,99),
                  'frames': n_expected, 'matched': len(all_vals), 'missing': n_missing, 'right_censored':n_missing,
                  'deadline_denominator':len(all_vals),
                  'steady_session_seconds': exposure_sum, 'lag_p50_ms': percentile(all_vals,50),
                  'lag_p99_ms': percentile(all_vals,99), 'max_session_lag_slope_ms_per_s': max(slopes) if slopes else None,
                  'duplicate_frame_done_records': duplicate[stage]}
        for key,count in misses.items():
            pooled[f'miss_rate_{key}'] = count/len(all_vals) if all_vals else None
        for b in (80,160,320):
            pooled[f'virtual_completion_stalls_per_minute_{b}'] = virtual_stalls[b]*60/exposure_sum if exposure_sum and all_vals else None
            pooled[f'virtual_completion_stall_ms_per_minute_{b}'] = virtual_stall_ns[b]/1e6*60/exposure_sum if exposure_sum and all_vals else None
        observed = bool(n_expected and n_missing==0 and all(s['matched'] > 1 for s in stage_sessions) and all(v>=0 for v in all_vals))
        pooled['passes_processing_criterion'] = bool(observed and health.get('valid_client') and pooled['miss_rate_160']<.01
                                                      and pooled['virtual_completion_stalls_per_minute_160']<1
                                                      and pooled['max_session_lag_slope_ms_per_s']<1)
        result['stages'][stage] = {'pooled': pooled, 'per_session': stage_sessions}
        running_offered = running_done = 0
        backlog_values, backlog_times = [], []
        for second,row in enumerate(timeline_rows):
            running_offered += offered_bins[second]; running_done += completion_bins[second]
            backlog = max(0,running_offered-running_done)
            row['offered_frames_per_s'] = offered_bins[second]
            row[f'processed_frames_per_s_stage_{stage}'] = completion_bins[second]
            row[f'backlog_stage_{stage}'] = backlog
            row[f'completion_lag_p99_ms_stage_{stage}'] = percentile(arrival_second[second],99)
            if stage == primary_stage:
                row['processed_frames_per_s'] = completion_bins[second]
                row['backlog'] = backlog
            if warmup <= second < offered_window_s:
                backlog_values.append(backlog);backlog_times.append(origin+second*1_000_000_000)
            values = per_second[second]
            row[f'processing_lag_p50_ms_stage_{stage}'] = percentile(values,50)
            row[f'processing_lag_p99_ms_stage_{stage}'] = percentile(values,99)
        pooled['backlog_growth_frames_per_s'] = lag_slope(backlog_times,backlog_values)
    result['backlog_stage'] = primary_stage
    write_csv(root/'frame_done_lags.csv.gz',lag_records)
    return result


def summarize(directory, server_trace=None, samplers=None, warmup=10., steady_end=None):
    root = Path(directory)
    if not (root/'run.json').exists() and (root/'client/smoke.json').exists():
        from capacity.analysis.import_smoke import normalize_serving_run
        source = root
        root = normalize_serving_run(source)
        server_trace = server_trace or source/'trace'
        samplers = samplers or source
    for derived_name in ('decomposition.csv.gz','output_egress.csv.gz','frame_done_lags.csv.gz'):
        (root/derived_name).unlink(missing_ok=True)
    run = json.loads((root / 'run.json').read_text())
    health = json.loads((root / 'client_health.json').read_text())
    sessions = rows(root, 'sessions'); all_frames = rows(root, 'frames'); outputs = rows(root, 'outputs')
    for session in sessions:
        drain_times=[int(f['t_sched']) for f in all_frames if f['sid_client']==session['sid_client'] and is_drain(f)]
        if drain_times and not int(session.get('real_end_sched') or 0):
            session['real_end_sched']=min(drain_times)
    frames = [f for f in all_frames if not is_drain(f)]
    stall_records, censored_records = [], []
    period_num = int(run.get('period_num_ns', run.get('frame_ns', FRAME_NS)))
    period_den = int(run.get('period_den', 1))
    frame_ms = period_num / period_den / 1e6
    trace = load_jsonl(server_trace)
    sample = sampler_records(samplers, run)
    by_frame, by_out = defaultdict(list), defaultdict(list)
    for f in frames:
        by_frame[f['sid_client']].append(f)
    for o in outputs:
        by_out[o['sid_client']].append(o)
    session_metrics, lag_records, decomposition, output_egress = [], [], [], []
    timeline = defaultdict(lambda: defaultdict(list))
    all_lags, all_lateness = [], []
    total_frames = total_missing = total_miss80 = total_miss160 = total_miss_native = 0
    total_exposure = 0.
    stall_counts = defaultdict(int); stall_ns = defaultdict(int)
    exact = True
    observed_start = min((int(f['t_sched']) for f in frames), default=run['monotonic_ns'])
    for frame in frames:
        second = (int(frame['t_sent'])-observed_start)//1_000_000_000
        timeline[second]['offered'].append(1)
    # Trace indexing keeps per-frame decomposition linear in run size.
    trace_index = defaultdict(list)
    send_event_index = defaultdict(list)
    for r in trace:
        if r.get('ev') == 'ws_send' and r.get('server_event_seq') is not None:
            send_event_index[(str(r.get('sid')), str(r['server_event_seq']))].append(r)
        if r.get('sid') is not None and r.get('seq') is not None:
            trace_index[(str(r['sid']), int(r['seq']))].append(r)
        if r.get('ev') == 'step' and isinstance(r.get('seqs'), list):
            for sid, k in zip(r.get('sids', []), r['seqs']):
                trace_index[(str(sid), int(k))].append(r)
    for s in sessions:
        sid = s['sid_client']
        fs = sorted(by_frame[sid], key=lambda f: int(f['k']))
        os_ = sorted(by_out[sid], key=lambda o: int(o['k_out']))
        start,lo,hi = capacity_window(s,run,warmup,steady_end)
        exposure = max(0,hi-lo)/1e9
        total_exposure += exposure
        for received in os_:
            sends = send_event_index.get((s['sid_server'], str(received.get('server_event_seq'))), [])
            if len(sends) == 1:
                output_egress.append({'sid_client': sid, 'k_out': received['k_out'], 'server_event_seq': received['server_event_seq'],
                                      't_ws_send': sends[0]['ts'], 't_recv': received['t_recv'],
                                      'egress_ms': (int(received['t_recv'])-sends[0]['ts'])/1e6})
            arrival_sec = (int(received['t_recv'])-observed_start)//1_000_000_000
            timeline[arrival_sec]['speaking'].append((sid, int(received.get('speaking') or 0)))
        matched = {}
        duplicate = 0
        for o in os_:
            if o.get('matched_k') not in ('', None):
                k = int(o['matched_k'])
                if k in matched:
                    duplicate += 1
                else:
                    matched[k] = o
                exact &= o.get('matching', 'explicit') in ('explicit', 'verified_model_ordinal')
        steady_frames = [f for f in fs if lo <= int(f['t_sched']) < hi]
        expected_count = len(steady_frames)
        real_keys = {int(f['k']) for f in fs}
        matched = {k:o for k,o in matched.items() if k in real_keys}
        vals, times = [], []
        late = []
        for f in fs:
            k = int(f['k']); sched = int(f['t_sched']); is_steady = lo <= sched < hi
            sec = (sched-observed_start)//1_000_000_000
            if is_steady:
                late.append(int(f['send_lateness_ns'])/1e6)
            o = matched.get(k)
            if not o:
                if is_steady:
                    censored_records.append({'sid_client':sid,'source':'client_wire','stage':'','k':k,
                                             't_sched':sched,'t_censor':s['end']})
                if server_trace:
                    d = decompose(f, {'type': 'unmatched', 't_recv': f['t_sent']}, s['sid_server'], trace_index.get((s['sid_server'], k), []))
                    if d:
                        decomposition.append({'sid_client': sid, 'k': k, **d})
                continue
            lag = (int(o['t_recv'])-sched)/1e6
            lag_records.append({'sid_client': sid, 'k': k, 't_sched': sched, 't_recv': o['t_recv'],
                                'lag_ms': lag, 'steady': int(is_steady), 'matching': o.get('matching', '')})
            if is_steady:
                vals.append(lag); times.append(sched)
                timeline[sec]['lag'].append(lag)
            if server_trace:
                candidates = list(trace_index.get((s['sid_server'], k), []))
                for candidate in send_event_index.get((s['sid_server'], str(o.get('server_event_seq'))), []):
                    if candidate not in candidates:
                        candidates.append(candidate)
                d = decompose(f, o, s['sid_server'], candidates)
                if d:
                    decomposition.append({'sid_client': sid, 'k': k, **d})
        missing = expected_count-len(vals)
        floor = percentile(vals, 5)
        misses = {d: sum(v-floor > d for v in vals) if floor is not None else 0 for d in (80,160)}
        metrics = {'sid_client': sid, 'sid_server': s['sid_server'], 'steady_seconds': exposure,
                   'frames': expected_count, 'matched': len(vals), 'missing': missing, 'right_censored':missing,
                   'deadline_denominator':len(vals), 'duplicate_outputs': duplicate,
                   'lag_floor_ms': floor, 'lag_p50_ms': percentile(vals,50), 'lag_p99_ms': percentile(vals,99),
                   'lag_max_ms': percentile(vals,100), 'lag_slope_ms_per_s': lag_slope(times, vals),
                   'miss_rate_80': misses[80]/len(vals) if vals else None,
                   'miss_rate_160': misses[160]/len(vals) if vals else None,
                   'miss_rate_native_frame': sum(v-floor>frame_ms for v in vals)/len(vals) if vals and floor is not None else None,
                   'send_lateness_p99_ms': percentile(late,99), 'errors': s.get('errors', '[]')}
        if not vals:
            for key in ('miss_rate_80', 'miss_rate_160', 'miss_rate_native_frame'):
                metrics[key] = None
        arrivals = sorted((k, int(o['t_recv'])) for k,o in matched.items())
        for b in (80,160,320):
            events = [e for e in playout_events(arrivals,b,period_num,period_den)
                      if lo<=start+frame_offset_ns(e['k'],period_num,period_den)<hi]
            stall_records.extend(stall_row(e,sid,'client_wire','',b,start,period_num,period_den) for e in events)
            stalls = [(e['k'],e['stall_ns']) for e in events]
            count, ns = len(stalls), sum(ns for _,ns in stalls)
            metrics[f'stalls_per_minute_{b}'] = count*60/exposure if exposure and arrivals else None
            metrics[f'stall_ms_per_minute_{b}'] = ns/1e6*60/exposure if exposure and arrivals else None
            stall_counts[b] += count; stall_ns[b] += ns
            if b == 160:
                for k,ns in stalls:
                    sec = (start+frame_offset_ns(k,period_num,period_den)-observed_start)//1_000_000_000
                    timeline[sec]['stalls'].append(ns/1e6)
        for t, v in zip(times, vals):
            sec = (t-observed_start)//1_000_000_000
            for d in (80,160):
                timeline[sec][f'miss_{d}'].append(int(v-floor>d))
        total_frames += expected_count; total_missing += missing
        total_miss80 += misses[80]; total_miss160 += misses[160]
        total_miss_native += sum(v-floor>frame_ms for v in vals) if floor is not None else 0
        all_lags.extend(vals); all_lateness.extend(late)
        session_metrics.append(metrics)
    slopes = [s['lag_slope_ms_per_s'] for s in session_metrics if s['lag_slope_ms_per_s'] is not None]
    admitted = sum(bool(s.get('sid_server')) for s in sessions)
    started = sum(bool(by_frame[s['sid_client']]) for s in sessions)
    pooled = {'requested_sessions': run['sessions'], 'admitted_sessions': admitted, 'started_sessions': started,
              'rejected_sessions': len(sessions)-admitted, 'sessions': len(sessions), 'steady_session_seconds': total_exposure, 'frames': total_frames,
              'matched': len(all_lags), 'missing': total_missing, 'right_censored':total_missing,
              'deadline_denominator':len(all_lags), 'matching_exact': exact and bool(all_lags),
              'lag_p50_ms': percentile(all_lags,50), 'lag_p99_ms': percentile(all_lags,99),
              'lag_floor_ms': percentile(all_lags,5),
              'lag_slope_ms_per_s': float(np.mean(slopes)) if slopes else None,
              'max_session_lag_slope_ms_per_s': max(slopes) if slopes else None,
              'miss_rate_80': total_miss80/len(all_lags) if all_lags else None,
              'miss_rate_160': total_miss160/len(all_lags) if all_lags else None,
              'send_lateness_p99_ms': percentile(all_lateness,99),
              'miss_rate_native_frame': total_miss_native/len(all_lags) if all_lags else None,
              'deadline_metrics_available': exact and bool(all_lags)}
    if not pooled['deadline_metrics_available']:
        for key in ('miss_rate_80','miss_rate_160','miss_rate_native_frame'):
            pooled[key] = None
    for b in (80,160,320):
        pooled[f'stalls_per_minute_{b}'] = stall_counts[b]*60/total_exposure if total_exposure and all_lags else None
        pooled[f'stall_ms_per_minute_{b}'] = stall_ns[b]/1e6*60/total_exposure if total_exposure and all_lags else None
    session_errors = any(s.get('errors','[]') not in ('[]','') or str(s.get('close_code','')) not in ('1000','1001') for s in sessions)
    valid = bool(health.get('valid_client') and len(sessions)==run['sessions'] and total_frames and total_missing==0 and exact
                 and all(s['steady_seconds'] > 0 and s['matched'] > 1 for s in session_metrics) and not session_errors)
    passes = bool(valid and pooled['miss_rate_160'] < .01 and pooled['stalls_per_minute_160'] < 1
                  and pooled['max_session_lag_slope_ms_per_s'] < 1)
    max_sec = max(max(timeline, default=0), max(((min(int(s['end']),int(s['start'])+int(run['duration']*1e9))-observed_start)//1_000_000_000 for s in sessions if int(s['start'])),default=0))
    timeline_rows = []
    for second in range(max_sec+1):
        t = observed_start + second*1_000_000_000
        bucket = timeline[second]
        active = [s for s in sessions if int(s['start']) <= t < int(s['start'])+int(run['duration']*1e9) and t < int(s['end'])]
        entry = {'second': second, 'monotonic_ns': t, 'active_sessions': len(active),
                 'offered_frames_per_s':len(bucket['offered']), 'processed_frames_per_s':None, 'backlog':None,
                 'mean_age_s': float(np.mean([(t-int(s['start']))/1e9 for s in active])) if active else None,
                 'lag_p50_ms': percentile(bucket['lag'],50), 'lag_p99_ms': percentile(bucket['lag'],99),
                 'miss_rate_80': float(np.mean(bucket['miss_80'])) if bucket['miss_80'] and pooled['deadline_metrics_available'] else None,
                 'miss_rate_160': float(np.mean(bucket['miss_160'])) if bucket['miss_160'] and pooled['deadline_metrics_available'] else None,
                 'stalls_160': len(bucket['stalls']), 'stall_ms_160': sum(bucket['stalls'])}
        speaking = defaultdict(int)
        for sid, value in bucket['speaking']:
            speaking[sid] = max(speaking[sid],value)
        active_ids = {s['sid_client'] for s in active}
        entry['speaking_fraction'] = sum(value for sid,value in speaking.items() if sid in active_ids)/len(active) if active else None
        for key in ('gpu_util', 'api_cpu_percent', 'orchestrator_cpu_percent', 'engine_cpu_percent', 'kv_used', 'kv_usage_fraction'):
            entry[key] = None
        timeline_rows.append(entry)
    for r in sample:
        second = (int(r['ts'])-observed_start)//1_000_000_000
        if not 0 <= second < len(timeline_rows):
            continue
        aliases = {'utilization.gpu [%]': 'gpu_util', 'utilization.gpu': 'gpu_util',
                   'gpu_utilization': 'gpu_util', 'kv_used_blocks': 'kv_used'}
        metrics_text = r.get('metrics', '')
        if metrics_text:
            import re
            values = []
            for line in metrics_text.splitlines():
                if line.startswith('#'):
                    continue
                if re.search(r'(kv_cache_usage|gpu_cache_usage)', line):
                    try:
                        values.append(float(line.rsplit(None,1)[1]))
                    except (ValueError, IndexError):
                        pass
            if values:
                r['kv_usage_fraction'] = float(np.mean(values))
        for key,value in r.items():
            key = aliases.get(key,key)
            if key in ('cpu_percent','cpu_pct'):
                role = str(r.get('role','engine')).lower()
                key = ('api' if 'api' in role else 'orchestrator' if 'orchestr' in role else 'engine')+'_cpu_percent'
            if key not in ('gpu_util','api_cpu_percent','orchestrator_cpu_percent','engine_cpu_percent','kv_used', 'kv_usage_fraction'):
                continue
            try:
                timeline[second]['sample_'+key].append((r.get('pid',r.get('gpu_index','all')),float(str(value).split()[0])))
            except (ValueError,TypeError):
                pass
    stages = sorted({str(s['stage']) for s in trace if s.get('ev')=='step'})
    for second,entry in enumerate(timeline_rows):
        for key in ('gpu_util','api_cpu_percent','orchestrator_cpu_percent','engine_cpu_percent','kv_used', 'kv_usage_fraction'):
            per_pid=defaultdict(list)
            for pid,value in timeline[second]['sample_'+key]:
                per_pid[pid].append(value)
            if per_pid:
                means=[float(np.mean(v)) for v in per_pid.values()]
                entry[key] = sum(means) if 'cpu_' in key else float(np.mean(means))
        for stage in stages:
            steps=[r for r in trace if r.get('ev')=='step' and str(r['stage'])==stage and
                   (int(r['t0'])-observed_start)//1_000_000_000 == second]
            entry[f'step_p50_ms_{stage}'] = percentile([(s['t1']-s['t0'])/1e6 for s in steps],50)
            entry[f'rows_per_step_{stage}'] = float(np.mean([s['rows'] for s in steps])) if steps else None
            if steps and entry['kv_used'] is None:
                kv=[s['kv_used_blocks'] for s in steps if s.get('kv_used_blocks') is not None]
                entry['kv_used'] = float(np.mean(kv)) if kv else None
    attribution = 'none'
    if trace:
        attribution = 'explicit_step_sequences' if decomposition and all(d['attribution']=='explicit_step_sequences' for d in decomposition) else 'per_step_aggregates; endpoint decomposition where seq is present'
    summary = {'admission': {'requested': run['sessions'], 'admitted': admitted, 'started': started, 'rejected': len(sessions)-admitted},
               'pooled': pooled, 'valid_for_capacity': valid, 'passes_capacity': passes,
               'frame_period_ms': frame_ms, 'lag_basis': 'client_wire_receive',
               'warmup_s': warmup, 'steady_end_s': steady_end, 'client_health': health,
               'attribution': attribution, 'decomposed_frames': len(decomposition), 'matched_output_egress': len(output_egress),
               'limitations': ['Ordinal audio output is a proxy, with unbounded error if units are skipped or split.',
                              'Pending real frames are right-censored, excluded from miss denominators, and prevent capacity certification.',
                              'Capacity uses the maximum session lag slope and pooled session-time stall rate.',
                              'Speaking fraction is fraction active with non-silent received PCM in a 1 s bin.',
                              'GPU step trace measures host-observed engine step duration, not CUDA kernel time.',
                              'Sampler process roles use explicit role or root=API, named orchestrator, remaining children=engine heuristic.']}
    summary['processing'] = processing_metrics(run, sessions, frames, trace, warmup, steady_end, health, root, session_metrics, timeline_rows, stall_records, censored_records)
    write_csv(root/'stalls.csv',stall_records,['sid_client','source','stage','buffer_ms','k','t_sched','t_start','t_end','stall_ms','time_s','frame_age_s'])
    write_csv(root/'censored_frames.csv.gz',censored_records,['sid_client','source','stage','k','t_sched','t_censor'])
    write_csv(root/'per_session.csv',session_metrics, sorted({key for row in session_metrics for key in row}))
    write_csv(root/'lags.csv.gz',lag_records, ['sid_client','k','t_sched','t_recv','lag_ms','steady','matching'])
    write_csv(root/'timeline.csv',timeline_rows)
    if output_egress:
        write_csv(root/'output_egress.csv.gz',output_egress)
    if decomposition:
        flat=[]
        for d in decomposition:
            item=dict(d); item['gpu_ms_by_stage']=json.dumps(item.get('gpu_ms_by_stage',{})); flat.append(item)
        fields=sorted({key for d in flat for key in d})
        write_csv(root/'decomposition.csv.gz',flat,fields)
    json_write(root/'summary.json', summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir')
    p.add_argument('--server-trace')
    p.add_argument('--samplers')
    p.add_argument('--warmup-s','--warmup',dest='warmup',type=float,default=10)
    p.add_argument('--steady-end',type=float)
    a=p.parse_args()
    print(json.dumps(summarize(a.run_dir,a.server_trace,a.samplers,a.warmup,a.steady_end),indent=2))

if __name__=='__main__':
    main()
