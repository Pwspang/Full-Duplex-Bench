#!/usr/bin/env python3
"""Absolute-clock, multiprocess OpenAI duplex WebSocket load generator."""
import argparse
import asyncio
import base64
import contextlib
import csv
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import resource
import subprocess
import time
import wave
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import numpy as np

try:
    from .common import FRAME_NS, frame_count, scheduled, jitter_target, match_frame, rows, write_csv, json_write
except ImportError:
    from common import FRAME_NS, frame_count, scheduled, jitter_target, match_frame, rows, write_csv, json_write


def cpus_parse(value):
    result = []
    for part in value.split(','):
        pair = part.split('-')
        result.extend(range(int(pair[0]), int(pair[-1]) + 1))
    return sorted(set(result))


class Log:
    def __init__(self, directory):
        self.files = []
        self.writers = {}
        schemas = {
            'frames': 'sid_client sid_server k t_sched t_sent send_lateness_ns t_send_done is_drain',
            'outputs': 'sid_client k_out t_recv type bytes matched_k matching speaking duration_ms response_id server_event_seq',
            'sessions': 'sid_client sid_server start end phase_offset audio_source audio_offset_frames close_code errors planned_start admitted admission_status admission_error_code admission_limit admission_error_time_ns handshake_barrier_timeout close_acknowledged real_end_sched',
        }
        for name, fields in schemas.items():
            f = gzip.open(directory / (name + '.csv.gz'), 'wt', compresslevel=1, newline='')
            self.files.append(f)
            self.writers[name] = csv.DictWriter(f, fieldnames=fields.split())
            self.writers[name].writeheader()
        self.events = gzip.open(directory / 'events.jsonl.gz', 'wt', compresslevel=1)
        self.files.append(self.events)

    def row(self, name, **record):
        self.writers[name].writerow(record)

    def close(self):
        for f in self.files:
            f.close()


def encode_audio(a):
    width = a.frame_samples
    silence = np.zeros(width, dtype='<i2')
    def encode(frame):
        if a.input_format == 'pcm_f32le':
            frame = (frame.astype('<f4') / 32768).astype('<f4')
        return json.dumps({'type': 'input_audio_buffer.append', 'format': a.input_format,
                           'sample_rate_hz': a.input_rate, 'duration_ms': a.frame_samples / a.input_rate * 1000,
                           'audio': base64.b64encode(frame.tobytes()).decode()}, separators=(',', ':'))
    silent_message = encode(silence)
    if a.audio == 'synthetic':
        return [('synthetic_silence', [silent_message])], silent_message
    if not a.cache:
        raise ValueError('--cache is required for recorded audio (or use --audio synthetic for mock testing)')
    root = Path(a.cache)
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest['sample_rate'] != a.input_rate:
        raise ValueError('cache sample rate differs from --input-rate')
    if manifest.get('frame_samples', round(manifest['frame_ms'] * a.input_rate / 1000)) != a.frame_samples:
        raise ValueError('cache frame width differs from model/--frame-samples')
    sources = []
    for item in manifest['files']:
        if item['kind'] == a.audio:
            data = np.load(root / item['path'], mmap_mode='r', allow_pickle=False)
            sources.append((item['path'], [encode(frame) for frame in data]))
    if not sources:
        raise ValueError('no cache files for ' + a.audio)
    return sources, silent_message


def audio_message(messages, silence, offset, k, model):
    if model == 'haru' and k == 0:
        return silence
    index = offset + k - (1 if model == 'haru' else 0)
    return messages[index] if index < len(messages) else silence


def drain_frame_count(model, duration, period_num_ns, period_den):
    return frame_count(int(duration*1e9),period_num_ns,period_den) if model == 'nemotron' else 0


async def until(target):
    while (remaining := target - time.monotonic_ns()) > 0:
        await asyncio.sleep(remaining / 1e9)


def realtime_url(url):
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query)); query['autostart'] = '0'
    return urlunsplit((parts.scheme, parts.netloc, parts.path or '/v1/realtime', urlencode(query), ''))


async def session(a, index, url, offset, phase, sources, silence, config, log, epoch, frame_epoch, ready):
    import websockets
    rng = random.Random(a.seed + index * 104729)
    source, messages = sources[rng.randrange(len(sources))]
    audio_offset = rng.randrange(len(messages)) if source != 'synthetic_silence' else 0
    sid = f's{index:05d}'
    server_sid, errors, close_code = '', [], ''
    start, planned, count = 0, 0, 0
    rejection = {'code': '', 'limit': '', 'ts': ''}
    barrier_timeout = False
    consumer = None
    ws = None
    ack_tasks = set()
    audio_file = None
    opened = asyncio.Event()
    closed = asyncio.Event()
    capabilities = {}
    playback = {}
    playout_tail = [0]
    def record_event(event, raw, now):
        nonlocal server_sid, capabilities
        typ = event.get('type', '')
        info = event.get('session') or {}
        if typ == 'session.closed':
            closed.set()
        if typ in ('session.created', 'session.updated'):
            server_sid = info.get('id', server_sid)
            capabilities.update(info.get('capabilities') or {})
            opened.set()
        compact = {'sid_client': sid, 't_recv': now, 'type': typ, 'bytes': len(raw)}
        for key in ('input_frame_index', 'input_seq', 'matched_k', 'seq', 'server_event_seq', 'response_id', 'event_id', 'format', 'sample_rate_hz'):
            if key in event:
                compact[key] = event[key]
        if event.get('metadata'):
            compact['metadata'] = event['metadata']
        if typ == 'error':
            compact['error'] = event.get('error'); errors.append(event.get('error'))
            if not server_sid:
                import re
                error = event.get('error') or {}
                rejection['code'] = error.get('code', 'error') if isinstance(error, dict) else 'error'
                limit = re.search(r'limit[=: ]+(\d+)', str(error))
                rejection['limit'] = int(limit.group(1)) if limit else ''
                rejection['ts'] = now
                ready[index] = 3
                opened.set()
        log.events.write(json.dumps(compact, separators=(',', ':')) + '\n')

    async def acknowledge(ws, event, duration, now):
        response_id = event.get('response_id', '')
        state = playback.setdefault(response_id, {'played': 0})
        if not playout_tail[0]:
            playout_tail[0] = now + int(a.playback_ack_ms * 1e6)
        playout_tail[0] = max(playout_tail[0], now) + int(duration * 1e6)
        state['played'] += duration
        due, played = playout_tail[0], state['played']
        await until(due)
        await ws.send(json.dumps({'type': 'playback.ack', 'response_id': response_id, 'played_ms': int(played)}))

    async def consume(ws):
        nonlocal audio_file
        ordinal = 0
        async for raw in ws:
            now = time.monotonic_ns()
            event = json.loads(raw)
            record_event(event, raw, now)
            if event.get('type') != a.output_event:
                continue
            mode = 'ordinal' if a.matching == 'model' and a.model == 'haru' else a.matching
            k, matching = match_frame(event, ordinal, mode)
            if matching == 'ordinal_proxy' and a.matching == 'model' and a.model == 'haru':
                matching = 'verified_model_ordinal'
            data = b''
            if event.get('type', '').endswith('audio.delta'):
                data = base64.b64decode(event.get('delta') or event.get('audio') or '')
            metadata = event.get('metadata') or {}
            # Nemotron's metadata audio_duration_ms can be cumulative per response.
            # Derive this packet's playout duration from its actual PCM bytes.
            rate = event.get('sample_rate_hz') or a.output_rate
            duration = len(data) / (2 * rate) * 1000
            # Silence is determined from received PCM, not the model_speak flag.
            pcm = np.frombuffer(data, dtype='<i2') if data else np.array([], dtype=np.int16)
            speaking = bool(pcm.size and np.mean(pcm.astype(np.float32) ** 2) > (32768 * .01) ** 2)
            log.row('outputs', sid_client=sid, k_out=ordinal, t_recv=now, type=event['type'],
                    bytes=len(data) if data else len(raw), matched_k='' if k is None else k,
                    matching=matching, speaking=int(speaking), duration_ms=duration,
                    response_id=event.get('response_id', ''), server_event_seq=event.get('server_event_seq', ''))
            ordinal += 1
            if data and index < a.save_audio_sessions:
                if audio_file is None:
                    audio_file = wave.open(str(Path(a.output) / f'audio-{sid}.wav'), 'wb')
                    audio_file.setnchannels(1); audio_file.setsampwidth(2); audio_file.setframerate(a.output_rate)
                audio_file.writeframesraw(data)
            if a.playback_ack_ms is not None and capabilities.get('supports_playback_ack'):
                task = asyncio.create_task(acknowledge(ws, event, duration, now))
                ack_tasks.add(task)
                def ack_done(done):
                    ack_tasks.discard(done)
                    if not done.cancelled() and done.exception():
                        errors.append('playback ack: ' + str(done.exception()))
                task.add_done_callback(ack_done)

    try:
        async with websockets.connect(realtime_url(url), compression=None, max_size=16 * 1024**2,
                                      max_queue=4096, ping_interval=None, open_timeout=a.open_timeout) as ws:
            try:
                ready[index] = 1
                while epoch.value == 0:
                    await asyncio.sleep(.002)
                planned = epoch.value + int(offset * 1e9)
                await until(planned)
                consumer = asyncio.create_task(consume(ws))
                await ws.send(json.dumps({'type': 'session.update', 'session': config}))
                await asyncio.wait_for(opened.wait(), timeout=a.open_timeout)
                if not server_sid:
                    return  # Admission rejected: other sessions continue.
                # Simultaneous starts use a common post-handshake barrier, not handshake latency.
                if a.start == 'simultaneous':
                    ready[index] = 2
                    while any(value < 2 for value in ready):
                        if time.monotonic_ns() > epoch.value + int(a.open_timeout * 1e9):
                            barrier_timeout = True
                            break
                        await asyncio.sleep(.002)
                    with frame_epoch.get_lock():
                        if not frame_epoch.value:
                            frame_epoch.value = max(epoch.value + int(a.open_timeout*1e9), time.monotonic_ns()+100_000_000)
                    start = max(frame_epoch.value, time.monotonic_ns())
                else:
                    start = time.monotonic_ns()
                count = frame_count(int(a.duration * 1e9), a.period_num_ns, a.period_den)
                previous = 0
                drain_count = drain_frame_count(a.model,a.drain,a.period_num_ns,a.period_den)
                for k in range(count+drain_count):
                    is_drain = k >= count
                    t_sched = scheduled(start, phase, k, a.period_num_ns, a.period_den)
                    target = max(previous, t_sched if is_drain else jitter_target(t_sched, start + phase, a.send_jitter, rng))
                    previous = target
                    await until(target)
                    message = silence if is_drain else audio_message(messages, silence, audio_offset, k, a.model)
                    t_sent = time.monotonic_ns()
                    await ws.send(message)
                    log.row('frames', sid_client=sid, sid_server=server_sid, k=k, t_sched=t_sched,
                            t_sent=t_sent, send_lateness_ns=t_sent-t_sched, t_send_done=time.monotonic_ns(), is_drain=int(is_drain))
                    if consumer.done():
                        consumer.result()
                        raise RuntimeError('server closed during input')
                if a.model == 'nemotron':
                    await until(scheduled(start,phase,count+drain_count,a.period_num_ns,a.period_den))
                else:
                    await asyncio.sleep(a.drain)
            finally:
                with contextlib.suppress(Exception):
                    if server_sid:
                        await ws.send(json.dumps({'type': 'session.close'}))
                        try:
                            await asyncio.wait_for(closed.wait(), timeout=5)
                        except asyncio.TimeoutError:
                            errors.append('session.close acknowledgement timeout')
                    await ws.close()
                close_code = ws.close_code
    except Exception as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
        close_code = getattr(exc, 'code', close_code)
        if not server_sid and not rejection['code']:
            rejection.update(code=type(exc).__name__, ts=time.monotonic_ns())
    finally:
        close_code = getattr(ws, 'close_code', None) or close_code
        ready[index] = 3
        if consumer:
            consumer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await consumer
        for task in ack_tasks:
            task.cancel()
        if ack_tasks:
            await asyncio.gather(*ack_tasks, return_exceptions=True)
        if audio_file:
            audio_file.close()
        log.row('sessions', sid_client=sid, sid_server=server_sid, start=start, end=time.monotonic_ns(),
                phase_offset=phase, audio_source=source, audio_offset_frames=audio_offset,
                close_code=close_code, errors=json.dumps(errors), planned_start=planned, admitted=int(bool(server_sid)),
                admission_status='admitted' if server_sid else ('rejected' if rejection['code'] else 'not_opened'),
                admission_error_code=rejection['code'], admission_limit=rejection['limit'], admission_error_time_ns=rejection['ts'],
                handshake_barrier_timeout=int(barrier_timeout), close_acknowledged=int(closed.is_set()),
                real_end_sched=scheduled(start,phase,count,a.period_num_ns,a.period_den) if start else 0)


def worker(a, indices, urls, offsets, phases, sources, silence, config, epoch, frame_epoch, ready, worker_index):
    if a.client_cpus:
        cpus = cpus_parse(a.client_cpus)
        os.sched_setaffinity(0, cpus[worker_index::a.processes] or cpus)
    if not a.no_uvloop:
        with contextlib.suppress(ImportError):
            import uvloop
            uvloop.install()
    directory = Path(a.output) / f'worker-{worker_index:03d}'; directory.mkdir()
    log = Log(directory)
    wall, mono = time.time_ns(), time.monotonic_ns()
    cpu_start = time.process_time(); start = time.monotonic()
    async def main():
        await asyncio.gather(*(session(a, i, urls[i], offsets[i], phases[i], sources, silence, config,
                                      log, epoch, frame_epoch, ready) for i in indices))
    try:
        asyncio.run(main())
    finally:
        log.close()
        json_write(directory / 'health.json', {'pid': os.getpid(), 'wall_ns': wall, 'monotonic_ns': mono,
                   'cpu_seconds': time.process_time()-cpu_start, 'elapsed_seconds': time.monotonic()-start,
                   'cpus': sorted(os.sched_getaffinity(0))})


def idle_values(text, custom_patterns=()):
    """Recognize current-session gauges, never cumulative admission counters."""
    import re
    patterns = custom_patterns or (r'(?i)(duplex|realtime).*?(active_sessions|leased_sessions|sessions_active|sessions_leased|sessions_current|session_count)$',)
    values = {}
    try:
        document = json.loads(text)
    except (ValueError, TypeError):
        document = None
    if isinstance(document, dict):
        for key in ('active_sessions', 'leased_sessions'):
            if isinstance(document.get(key), (int, float)):
                values[key] = float(document[key])
        return values
    counters = set()
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('# TYPE ') and line.endswith(' counter'):
            counters.add(line.split()[2])
        if line.startswith('#'):
            continue
        match = re.match(r'([^\s{]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)(?:\s+\d+)?\s*$', line)
        if not match:
            continue
        name, raw = match.groups()
        if name in counters or name.endswith(('_total', '_created')):
            continue
        if any(re.search(pattern, name) for pattern in patterns):
            try:
                value = float(raw)
                if math.isfinite(value) and value >= 0:
                    # Keep labeled gauges distinct: every replica must be idle.
                    values[line[:match.start(2)].strip()] = value
            except ValueError:
                pass
    return values


def wait_for_idle(endpoints, timeout=60., mode='auto', patterns=()):
    """Poll exposed live/leased gauges; absence is explicit, never assumed idle."""
    import urllib.request
    if mode == 'off':
        return {'status': 'disabled', 'endpoints': []}
    checks = []
    for endpoint in endpoints:
        deadline = time.monotonic() + timeout
        first = time.monotonic_ns()
        while True:
            error = None
            try:
                with urllib.request.urlopen(endpoint, timeout=min(2.,max(.1,timeout))) as response:
                    values = idle_values(response.read(4*1024*1024).decode(), patterns)
            except Exception as exc:
                error = str(exc); values = {}
            if not values:
                check = {'endpoint': endpoint, 'status': 'unavailable', 'error': error,
                         'reason': 'No exposed current-session gauges; cannot prove lease cleanup.'}
                checks.append(check)
                break
            if all(value == 0 for value in values.values()):
                checks.append({'endpoint': endpoint, 'status': 'reported_zero', 'gauges': values,
                               'wait_ms': (time.monotonic_ns()-first)/1e6})
                break
            if time.monotonic() >= deadline:
                checks.append({'endpoint': endpoint, 'status': 'busy_timeout', 'gauges': values})
                break
            time.sleep(min(.5,max(0,deadline-time.monotonic())))
    okay = all(c['status']=='reported_zero' for c in checks)
    blocked = any(c['status']=='busy_timeout' for c in checks) or (mode=='required' and not okay)
    return {'status': 'blocked' if blocked else 'reported_zero' if okay else 'unavailable',
            'endpoints': checks, 'covers_only_exposed_gauges': True}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', nargs='+', required=True, help='One or more ws:// URLs; comma lists also accepted')
    p.add_argument('--idle-check', choices=['auto','required','off'], default='auto', help='Wait for exposed live/leased session gauges to reach zero before launch')
    p.add_argument('--idle-timeout', type=float, default=60, help='Seconds to wait per server for zero session gauges')
    p.add_argument('--idle-endpoint', action='append', help='HTTP metrics/health endpoint; repeat per replica, default derived /metrics')
    p.add_argument('--idle-metric', action='append', default=[], help='Regex matching current-session gauges (never cumulative counters)')
    p.add_argument('--routing', choices=['round-robin', 'least-sessions'], default='round-robin')
    p.add_argument('--sessions', type=int, required=True)
    p.add_argument('--processes', '-P', type=int, default=4)
    p.add_argument('--start', default='simultaneous', help='simultaneous, stagger:U seconds, poisson:RATE sessions/s')
    p.add_argument('--phase', choices=['aligned', 'random'], default='random')
    p.add_argument('--send-jitter', default='none', help='none, gauss:SIGMA_MS, burst:PERIOD_S:HOLD_MS')
    p.add_argument('--duration', type=float, default=60)
    p.add_argument('--audio', choices=['busy', 'mostly_silent', 'fdb_clips', 'synthetic'], default='busy')
    p.add_argument('--cache', help='prep_audio output directory')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--session-config', help='JSON file: session object or full session.update')
    p.add_argument('--playback-ack-ms', type=float, help='Simulated initial playout buffer; off by default')
    p.add_argument('--client-cpus', help='CPU list, e.g. 0-3,8; parent and workers are pinned')
    p.add_argument('--save-audio-sessions', type=int, default=0)
    p.add_argument('--model', choices=['nemotron', 'haru', 'custom'], default='nemotron')
    p.add_argument('--frame-samples', type=int, help='Override model input frame width; sample-clock scheduling stays exact')
    p.add_argument('--input-rate', type=int, help='Default 16000 Nemotron, 24000 Haru')
    p.add_argument('--input-format', choices=['pcm16', 'pcm_f32le'], default='pcm_f32le')
    p.add_argument('--output-rate', type=int, help='Default 22050 Nemotron, 24000 Haru')
    p.add_argument('--output-event', default='response.output_audio.delta')
    p.add_argument('--matching', choices=['model', 'explicit', 'ordinal'], default='model')
    p.add_argument('--open-timeout', type=float, default=10, help='Handshake timeout/common simultaneous start lead, seconds')
    p.add_argument('--drain-s', '--drain', dest='drain', type=float, help='Post-input drain seconds: paced silence appends for Nemotron (default 4), receive-only for Haru/custom (default 2)')
    p.add_argument('--no-uvloop', action='store_true')
    p.add_argument('--output', required=True)
    return p


def main():
    p = parser(); a = p.parse_args()
    if a.drain is None:
        a.drain = 4. if a.model == 'nemotron' else 2.
    if a.sessions < 1 or a.processes < 1 or a.duration <= 0 or a.open_timeout <= 0 or a.drain < 0 or a.idle_timeout < 0:
        p.error('sessions/processes/duration/open-timeout must be positive, drain nonnegative')
    a.input_rate = a.input_rate or (24000 if a.model == 'haru' else 16000)
    a.output_rate = a.output_rate or (24000 if a.model == 'haru' else 22050)
    a.frame_samples = a.frame_samples or (3200 if a.model == 'haru' else round(a.input_rate * .08))
    if a.input_rate <= 0 or a.output_rate <= 0 or a.frame_samples <= 0:
        p.error('invalid sample rate/frame width')
    if a.model == 'haru' and a.matching == 'model' and a.output_event != 'response.output_audio.delta':
        p.error('Haru verified ordinal matching applies only to output audio deltas')
    if a.model == 'nemotron' and a.matching == 'ordinal':
        p.error('Nemotron audio is sparse: use --matching model/explicit and server frame_done traces')
    a.period_num_ns, a.period_den = a.frame_samples * 1_000_000_000, a.input_rate
    if a.model == 'haru' and (a.input_rate != 24000 or a.frame_samples != 3200):
        p.error('Haru verified matching requires 3200-sample 24 kHz frames')
    a.processes = min(a.processes, a.sessions)
    if a.client_cpus:
        os.sched_setaffinity(0, cpus_parse(a.client_cpus))
    rng = random.Random(a.seed)
    offsets = [0.] * a.sessions
    if a.start.startswith('stagger:'):
        width = float(a.start.split(':')[1]); assert width >= 0
        offsets = [rng.uniform(0, width) for _ in offsets]
    elif a.start.startswith('poisson:'):
        rate = float(a.start.split(':')[1]); assert rate > 0
        age = 0
        for i in range(a.sessions):
            offsets[i] = age; age += rng.expovariate(rate)
    elif a.start != 'simultaneous':
        p.error('invalid --start')
    if a.send_jitter != 'none':
        parts = a.send_jitter.split(':')
        try:
            if parts[0] == 'gauss' and len(parts) == 2:
                assert float(parts[1]) >= 0
            elif parts[0] == 'burst' and len(parts) == 3:
                assert float(parts[1]) > 0 and 0 <= float(parts[2]) <= float(parts[1]) * 1000
            else:
                raise ValueError()
        except (ValueError, AssertionError):
            p.error('invalid --send-jitter')
    phases = [0 if a.phase == 'aligned' else rng.randrange(a.period_num_ns // a.period_den) for _ in offsets]
    urls = [u for group in a.url for u in group.split(',')]
    # Equal lifetimes make least-active at scheduled admission equivalent to minimum assigned count.
    assigned = [None] * a.sessions; counts = [0] * len(urls)
    endings = []
    for i in sorted(range(a.sessions), key=lambda i: offsets[i]):
        if a.routing == 'least-sessions':
            import heapq
            while endings and endings[0][0] <= offsets[i]:
                _, j = heapq.heappop(endings); counts[j] -= 1
            j = min(range(len(urls)), key=lambda j: (counts[j], j))
            heapq.heappush(endings, (offsets[i] + a.duration, j))
        else:
            j = i % len(urls)
        counts[j] += 1; assigned[i] = urls[j]
    model_id = {'nemotron': 'nvidia/NVIDIA-NemotronLabs-VoiceChat-11B', 'haru': 'higurashi-ai/Haru-4B'}.get(a.model)
    config = {'model': model_id, 'turn_detection': None, 'input_audio_format': a.input_format, 'sample_rate_hz': a.input_rate,
              'output_audio_format': 'pcm16', 'output_modalities': ['text', 'audio'],
              'audio': {'input': {'format': a.input_format, 'sample_rate_hz': a.input_rate},
                        'output': {'format': 'pcm16', 'sample_rate_hz': a.output_rate}},
              'extra_body': {'auto_response': True}, 'instructions': 'You are a helpful voice assistant.', 'tools': []}
    if a.session_config:
        user = json.loads(Path(a.session_config).read_text()); user = user.get('session', user)
        config.update(user)
        config['extra_body'] = {'auto_response': True, **user.get('extra_body', {})}
    if a.model == 'nemotron':
        # Synthetic ticks during real input would invalidate append-to-frame counters.
        config['extra_body'].update(auto_response=True, silence_continuation=False)
    # The config is authoritative: do not encode a different wire format.
    inp = (config.get('audio') or {}).get('input') or {}
    if config.get('input_audio_format') != a.input_format or config.get('sample_rate_hz') != a.input_rate:
        p.error('session config and input format/rate flags disagree')
    if inp.get('format', a.input_format) != a.input_format or inp.get('sample_rate_hz', a.input_rate) != a.input_rate:
        p.error('nested audio.input and input flags disagree')
    sources, silence = encode_audio(a)  # before any worker or session starts; shared copy-on-write
    out = Path(a.output); out.mkdir(parents=True, exist_ok=False)
    hashes = {str(f.relative_to(Path(__file__).parent)): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in Path(__file__).parent.glob('*.py')}
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    json_write(out / 'run.json', {**vars(a), 'urls': urls, 'session_config_effective': config,
                                 'code_hashes': hashes, 'git': git, 'wall_ns': time.time_ns(),
                                 'monotonic_ns': time.monotonic_ns(), 'clock': 'time.monotonic_ns',
                                 'drain_s': a.drain, 'drain_frames': drain_frame_count(a.model,a.drain,a.period_num_ns,a.period_den),
                                 'effective_drain_s': (drain_frame_count(a.model,a.drain,a.period_num_ns,a.period_den)*a.period_num_ns/a.period_den/1e9) if a.model=='nemotron' else a.drain,
                                 'frame_ns': a.period_num_ns/a.period_den, 'period_num_ns': a.period_num_ns,
                                 'period_den': a.period_den, 'matching_rule': a.matching})
    endpoints = a.idle_endpoint or list(dict.fromkeys(urlunsplit(('https' if urlsplit(url).scheme=='wss' else 'http',urlsplit(url).netloc,'/metrics','','')) for url in urls))
    idle = wait_for_idle(endpoints, a.idle_timeout, a.idle_check, a.idle_metric)
    json_write(out / 'preflight_idle.json', idle)
    if idle['status'] == 'blocked':
        raise SystemExit('pre-run session-idle check blocked launch; see preflight_idle.json')
    ctx = mp.get_context('fork')
    epoch = ctx.Value('q', 0); frame_epoch = ctx.Value('q', 0); ready = ctx.Array('i', a.sessions, lock=False)
    workers = [ctx.Process(target=worker, args=(a, list(range(j, a.sessions, a.processes)), assigned,
                offsets, phases, sources, silence, config, epoch, frame_epoch, ready, j)) for j in range(a.processes)]
    for proc in workers:
        proc.start()
    deadline = time.monotonic() + a.open_timeout + 10
    while not all(ready) and time.monotonic() < deadline and any(proc.is_alive() for proc in workers):
        time.sleep(.01)
    epoch.value = time.monotonic_ns() + 250_000_000
    for proc in workers:
        proc.join()
    healths = [json.loads(f.read_text()) for f in out.glob('worker-*/health.json')]
    lateness = []
    first_sched = last_sent = None
    for name in ('frames', 'outputs', 'sessions'):
        fields = None
        with gzip.open(out / (name + '.csv.gz'), 'wt', compresslevel=1, newline='') as f:
            writer = None
            for directory in sorted(out.glob('worker-*')):
                with gzip.open(directory / (name + '.csv.gz'), 'rt', newline='') as source:
                    reader = csv.DictReader(source)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=reader.fieldnames); writer.writeheader()
                    for row in reader:
                        writer.writerow(row)
                        if name == 'frames':
                            lateness.append(int(row['send_lateness_ns']) / 1e6)
                            sched, sent = int(row['t_sched']), int(row['t_sent'])
                            first_sched = sched if first_sched is None else min(first_sched, sched)
                            last_sent = sent if last_sent is None else max(last_sent, sent)
    q = np.percentile(lateness, [50, 99, 100]).tolist() if lateness else [None] * 3
    cpu = sum(h['cpu_seconds'] for h in healths)
    elapsed = max((h['elapsed_seconds'] for h in healths), default=0)
    active_seconds = (last_sent-first_sched+a.period_num_ns/a.period_den)/1e9 if first_sched is not None else 0
    health = {'send_lateness_ms': dict(zip(['p50', 'p99', 'max'], q)), 'cpu_seconds': cpu,
              'active_send_seconds': active_seconds, 'cpu_percent_active_estimate': 100*cpu/active_seconds if active_seconds else None,
              'elapsed_seconds': elapsed, 'cpu_percent': 100 * cpu / elapsed if elapsed else None,
              'processes': a.processes, 'workers': healths, 'exitcodes': [p.exitcode for p in workers],
              'valid_client': bool(q[1] is not None and q[1] <= 2 and all(p.exitcode == 0 for p in workers))}
    json_write(out / 'client_health.json', health)
    print(json.dumps(health, indent=2))
    if not all(p.exitcode == 0 for p in workers):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
