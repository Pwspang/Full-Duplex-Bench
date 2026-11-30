"""Shared arithmetic. All clock values are Linux monotonic nanoseconds."""
import csv
import gzip
import json
from pathlib import Path

FRAME_NS = 80_000_000

def frame_offset_ns(k, period_num_ns=FRAME_NS, period_den=1):
    """An exact sample-clock fraction, rounded down only at the final timestamp."""
    return k * period_num_ns // period_den


def frame_count(duration_ns, period_num_ns=FRAME_NS, period_den=1):
    return (duration_ns * period_den + period_num_ns - 1) // period_num_ns


def scheduled(start, phase, k, period_num_ns=FRAME_NS, period_den=1):
    return start + phase + frame_offset_ns(k, period_num_ns, period_den)


def jitter_target(t_sched, epoch, jitter, rng):
    if jitter == 'none':
        return t_sched
    kind, *values = jitter.split(':')
    if kind == 'gauss':
        return t_sched + max(0, int(rng.gauss(0, float(values[0])) * 1e6))
    period, hold = float(values[0]) * 1e9, float(values[1]) * 1e6
    age = (t_sched - epoch) % int(period)
    return t_sched + int(hold - age) if age < hold else t_sched

def match_frame(event, ordinal, mode='explicit'):
    """Only input-specific indices identify frames; server_event_seq is NOT one."""
    for fields in (event, event.get('metadata') or {}):
        for key in ('input_frame_index', 'input_seq', 'matched_k'):
            if isinstance(fields.get(key), int) and fields[key] >= 0:
                return fields[key], 'explicit'
    return (ordinal, 'ordinal_proxy') if mode == 'ordinal' else (None, 'unmatched')

def open_text(path, mode='rt'):
    return gzip.open(path, mode, newline='') if str(path).endswith('.gz') else open(path, mode, newline='')

def rows(directory, name):
    path = Path(directory) / (name + '.csv.gz')
    if not path.exists():
        path = Path(directory) / (name + '.csv')
    if not path.exists():
        return []
    with open_text(path) as f:
        return list(csv.DictReader(f))

def write_csv(path, records, fields=None):
    records = list(records)
    fields = fields or (list(records[0]) if records else [])
    with open_text(path, 'wt') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)

def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
