"""Opt-in thinker profiling; event queries never synchronize the device.

control.json is changed by the measurement controller between fresh call sets.
No CUDA events, profiler objects or file IO are created when CAP_PROF_DIR is unset.
"""
import contextlib
import ctypes
import functools
import json
import os
from pathlib import Path
import time

ROOT = os.getenv('CAP_PROF_DIR')
ACTIVE = None
PENDING = []
CONFIG = {}
LAST_CHECK = 0
COUNT = 0
PROF = None
PROF_COUNT = 0
PROF_TAG = None
PROF_START = 0


def config():
    global CONFIG, LAST_CHECK, COUNT
    now = time.monotonic()
    if now - LAST_CHECK > .2:
        LAST_CHECK = now
        try:
            fresh = json.loads((Path(ROOT) / 'control.json').read_text())
        except (OSError, ValueError):
            fresh = {}
        if fresh.get('tag') != CONFIG.get('tag'):
            COUNT = 0
        CONFIG = fresh
    return CONFIG


def write(name, value):
    path = Path(ROOT)
    path.mkdir(parents=True, exist_ok=True)
    with (path / f'{name}-{os.getpid()}.jsonl').open('a') as f:
        f.write(json.dumps(value, separators=(',', ':')) + '\n')


def drain():
    while PENDING and PENDING[0]['events'][-1][1].query():
        item = PENDING.pop(0)
        events = item.pop('events')
        origin = events[0][1]
        item['gpu_event_ms'] = {name: origin.elapsed_time(event) for name, event in events}
        write('steps', item)


@contextlib.contextmanager
def phase(name):
    step = ACTIVE
    if step is None:
        yield
        return
    import torch
    idx = len(step['phases'])
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    w0, c0 = time.perf_counter_ns(), time.thread_time_ns()
    label = f'CAP/{name}/{idx}'
    record = torch.profiler.record_function(label) if PROF is not None else contextlib.nullcontext()
    with record:
        yield
    c1, w1 = time.thread_time_ns(), time.perf_counter_ns()
    end.record()
    step['events'].extend([(f'{idx}:start', start), (f'{idx}:end', end)])
    step['phases'].append(dict(name=name, idx=idx, wall0_ns=w0, wall1_ns=w1, cpu_ms=(c1-c0)/1e6, wall_ms=(w1-w0)/1e6))


def timed(name):
    def decorate(fn):
        if not ROOT:
            return fn
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            with phase(name):
                return fn(*args, **kwargs)
        return wrapped
    return decorate


def host_read(name, fn):
    if ACTIVE is None:
        return fn()
    import torch
    w0, c0 = time.perf_counter_ns(), time.thread_time_ns()
    record = torch.profiler.record_function('CAP_SYNC/'+name) if PROF is not None else contextlib.nullcontext()
    with record:
        result = fn()
    c1, w1 = time.thread_time_ns(), time.perf_counter_ns()
    ACTIVE.setdefault('host_reads', []).append(dict(name=name, wall0_ns=w0, wall1_ns=w1, wall_ms=(w1-w0)/1e6, cpu_ms=(c1-c0)/1e6))
    return result


def step_wrapper(fn):
    if not ROOT:
        return fn
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        global ACTIVE, COUNT, PROF, PROF_COUNT, PROF_TAG, PROF_START
        import torch
        drain()
        cfg = config()
        mode = cfg.get('mode')
        if mode not in ('timer', 'profiler') or COUNT >= cfg.get('limit', 100000):
            return fn(self, *args, **kwargs)
        if mode == 'profiler' and PROF is None and PROF_TAG != cfg['tag']:
            PROF_TAG = cfg['tag']
            PROF_COUNT = 0
            PROF = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=False, profile_memory=False, with_stack=False)
            PROF.__enter__()
            PROF_START = time.monotonic()
            write('clocks', dict(tag=cfg['tag'], stage=os.getenv('CAP_STAGE_ID'), pid=os.getpid(), wall_ns=time.time_ns(), mono_ns=time.perf_counter_ns(), profiler_start=PROF_START))
        if mode == 'profiler' and PROF is None:
            return fn(self, *args, **kwargs)
        begin = torch.cuda.Event(enable_timing=True)
        finish = torch.cuda.Event(enable_timing=True)
        begin.record()
        w0, c0 = time.perf_counter_ns(), time.thread_time_ns()
        item = dict(tag=cfg['tag'], mode=mode, stage=os.getenv('CAP_STAGE_ID'), pid=os.getpid(), epoch0_ns=time.time_ns(), wall0_ns=w0, phases=[], events=[('step:start', begin)])
        ACTIVE = item
        counts = {}
        schedule = self.scheduler.schedule
        def scheduled(*a, **kw):
            result = schedule(*a, **kw)
            counts.update(rows=len(result.num_scheduled_tokens), tokens=sum(result.num_scheduled_tokens.values()), request_ids=list(result.num_scheduled_tokens))
            return result
        self.scheduler.schedule = scheduled
        record = torch.profiler.record_function(f'CAP/step/{w0}') if PROF is not None else contextlib.nullcontext()
        try:
            with record:
                result = fn(self, *args, **kwargs)
        finally:
            c1, w1 = time.thread_time_ns(), time.perf_counter_ns()
            finish.record()
            self.scheduler.schedule = schedule
            ACTIVE = None
            item.update(counts, wall1_ns=w1, wall_ms=(w1-w0)/1e6, cpu_ms=(c1-c0)/1e6)
            item['events'].append(('step:end', finish))
            if counts.get('tokens'):
                COUNT += 1
                PENDING.append(item)
                if COUNT == 1:
                    flags = ctypes.c_uint()
                    try:
                        rc = ctypes.CDLL('libcuda.so.1').cuCtxGetFlags(ctypes.byref(flags))
                    except Exception as exc:
                        rc = str(exc)
                    write('metadata', dict(tag=cfg['tag'], context_flags=flags.value, flags_result=rc, pid=os.getpid(), tid=__import__('threading').get_native_id()))
            if PROF is not None:
                PROF.step()
                if counts.get('tokens'):
                    PROF_COUNT += 1
                if time.monotonic() - PROF_START >= cfg.get('profile_duration_s', 10):
                    PROF.__exit__(None, None, None)
                    PROF.export_chrome_trace(str(Path(ROOT) / f'{PROF_TAG}-stage{os.getenv("CAP_STAGE_ID")}-{os.getpid()}.chrome.json'))
                    drain()
                    write('capture_done', dict(tag=PROF_TAG, stage=os.getenv('CAP_STAGE_ID'), pid=os.getpid(), wall_ns=time.time_ns(), mono_ns=time.perf_counter_ns(), productive_steps=PROF_COUNT))
                    PROF = None
        return result
    return wrapped
