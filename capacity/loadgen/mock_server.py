#!/usr/bin/env python3
"""One shared batched GPU simulator speaking the duplex realtime subset."""
import argparse
import asyncio
import base64
from collections import deque
import contextlib
import json
import os
from pathlib import Path
import time
import uuid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--a-ms', type=float, default=2, help='Step base time')
    p.add_argument('--b-ms', type=float, default=1, help='Step time per active row')
    p.add_argument('--c-ms', type=float, default=0, help='Step time per summed context frame')
    p.add_argument('--cpu-us', type=float, default=0, help='Busy-loop API handling cost per append')
    p.add_argument('--cpus', help='CPU affinity list')
    p.add_argument('--trace', help='Server JSONL directory')
    p.add_argument('--output-rate', type=int, default=22050)
    p.add_argument('--frame-ms', type=float, default=80)
    p.add_argument('--max-sessions', type=int, default=0, help='Admission cap; 0 is unlimited')
    p.add_argument('--speaking', action='store_true', help='Emit non-silent test audio')
    a = p.parse_args()
    if min(a.a_ms, a.b_ms, a.c_ms, a.cpu_us) < 0:
        p.error('costs must be nonnegative')
    if a.cpus:
        try:
            from .run_load import cpus_parse
        except ImportError:
            from run_load import cpus_parse
        os.sched_setaffinity(0, cpus_parse(a.cpus))
    import websockets
    with contextlib.suppress(ImportError):
        import uvloop
        uvloop.install()
    trace_file = None
    if a.trace:
        Path(a.trace).mkdir(parents=True, exist_ok=True)
        trace_file = open(Path(a.trace) / f'mock-{os.getpid()}.jsonl', 'w', buffering=256*1024)
    def trace(ev, **fields):
        if trace_file:
            trace_file.write(json.dumps({'ts': time.monotonic_ns(), 'ev': ev, 'pid': os.getpid(), **fields},
                                        separators=(',', ':')) + '\n')
    trace('anchor', wall_ns=time.time_ns(), monotonic_ns=time.monotonic_ns())
    pending = {}; changed = asyncio.Event()
    samples = round(a.output_rate * a.frame_ms / 1000)
    audio = base64.b64encode((b'\x00\x20' if a.speaking else b'\0\0') * samples).decode()
    async def gpu():
        while True:
            await changed.wait(); changed.clear()
            batch = [(sid, state, state['queue'].popleft()) for sid, state in list(pending.items()) if state['queue']]
            if not batch:
                continue
            t0 = time.monotonic_ns()
            for _, state, _ in batch:
                state['context'] += 1
            cost = a.a_ms + a.b_ms * len(batch) + a.c_ms * sum(s['context'] for _, s, _ in batch)
            await asyncio.sleep(cost / 1000)
            t1 = time.monotonic_ns()
            for sid, state, k in batch:
                trace('frame_done', sid=sid, seq=k, stage='mock_gpu')
            trace('step', stage='mock_gpu', t0=t0, t1=t1, rows=len(batch), tokens=len(batch),
                  sids=[sid for sid, _, _ in batch], seqs=[k for _, _, k in batch],
                  kv_used_blocks=sum(s['context'] for _, s, _ in batch), kv_total_blocks=1000000)
            async def emit(sid, state, k):
                event = {'type': 'response.output_audio.delta', 'response_id': 'resp-' + sid,
                         'delta': audio, 'metadata': {'input_frame_index': k, 'audio_duration_ms': a.frame_ms,
                                                     'model_speak': a.speaking}}
                raw = json.dumps(event, separators=(',', ':'))
                trace('ws_send', sid=sid, seq=k, type=event['type'], bytes=len(raw))
                with contextlib.suppress(websockets.exceptions.ConnectionClosed):
                    await state['ws'].send(raw)
            await asyncio.gather(*(emit(*entry) for entry in batch))
            if any(s['queue'] for s in pending.values()):
                changed.set()
    async def handler(ws, path=None):
        sid = 'mock-' + uuid.uuid4().hex
        state = {'queue': deque(), 'context': 0, 'ws': ws}; seq = 0
        try:
            async for raw in ws:
                event = json.loads(raw)
                if event.get('type') == 'session.update':
                    trace('session_update', sid=sid, extra_body=event.get('session',{}).get('extra_body',{}))
                    if sid in pending:
                        await ws.send(json.dumps({'type':'session.updated','session':{'id':sid}}))
                        continue
                    if a.max_sessions and len(pending) >= a.max_sessions:
                        await ws.send(json.dumps({'type':'error','error':{'type':'rate_limit_error','code':'resource_exhausted','message':f'duplex_session_capacity_exhausted: limit={a.max_sessions}'}}))
                        continue
                    pending[sid] = state
                    await ws.send(json.dumps({'type': 'session.created', 'session': {
                        'id': sid, 'capabilities': {'supports_playback_ack': True}}}))
                elif event.get('type') == 'input_audio_buffer.append':
                    trace('ws_recv', sid=sid, seq=seq, bytes=len(raw))
                    end = time.perf_counter_ns() + int(a.cpu_us * 1000)
                    while time.perf_counter_ns() < end:
                        pass
                    state['queue'].append(seq); seq += 1; changed.set()
                elif event.get('type') == 'session.close':
                    trace('session_close', sid=sid)
                    pending.pop(sid,None)
                    await ws.send(json.dumps({'type':'session.closed','session_id':sid}))
                    await ws.close(); break
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            pending.pop(sid, None)
    async def process_request(connection, request):
        path = getattr(request, 'path', connection)
        if path == '/metrics':
            from http import HTTPStatus
            text = f'capacity_duplex_active_sessions {len(pending)}\ncapacity_duplex_leased_sessions 0\n'
            if hasattr(connection, 'respond'):
                return connection.respond(HTTPStatus.OK, text)
            return HTTPStatus.OK, [('Content-Type','text/plain')], text.encode()
        return None
    async def serve():
        task = asyncio.create_task(gpu())
        try:
            async with websockets.serve(handler, a.host, a.port, compression=None, max_queue=4096,
                                        max_size=16*1024**2, ping_interval=None, process_request=process_request):
                print(json.dumps({'ready': True, 'pid': os.getpid(), 'port': a.port, 'cpus': sorted(os.sched_getaffinity(0))}), flush=True)
                await asyncio.Future()
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass
    finally:
        if trace_file:
            trace_file.close()

if __name__ == '__main__':
    main()
