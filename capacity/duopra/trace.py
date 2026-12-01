"""Single-session native duplex trace. Run only in the isolated Duopra venv."""
import argparse
import contextlib
import functools
import json
import os
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--audio', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--seconds', type=int, default=120)
    p.add_argument('--preserve-fp32', action='store_true')
    p.add_argument('--timers-off', action='store_true')
    args = p.parse_args()
    import numpy as np
    import librosa
    import torch
    from transformers import AutoModel, set_seed
    set_seed(42)
    torch.set_num_threads(8)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    profile_indices = None
    reference_rows = out.parent / out.name.replace('-profile', '-native') / 'chunks.jsonl'
    if args.profile and reference_rows.exists():
        rows = [json.loads(x) for x in reference_rows.read_text().splitlines()]
        profile_indices = {x['chunk'] for state in ('listen','speak')
                           for x in [r for r in rows if r['state']==state][:10]}
    model = AutoModel.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        attn_implementation='sdpa', torch_dtype=torch.bfloat16,
        init_vision=False, init_audio=True, init_tts=True).eval().cuda()
    if args.preserve_fp32:
        from safetensors import safe_open
        model.llm.float()
        model.tts.projector_semantic.float()
        # Restore saved FP32 tensors directly, without widening BF16-rounded bytes.
        restored = []
        params = dict(model.named_parameters())
        for shard in sorted(Path(args.model).glob('*.safetensors')):
            with safe_open(shard, framework='pt', device='cpu') as sf:
                for name in sf.keys():
                    if name in params and sf.get_slice(name).get_dtype() == 'F32':
                        params[name].data = sf.get_tensor(name).cuda()
                        restored.append(name)
        (out/'restored_fp32.json').write_text(json.dumps(restored))
    model.requires_grad_(False)
    duplex = model.as_duplex(generate_audio=True)
    if args.preserve_fp32:
        feed = duplex.decoder.feed
        def precision_feed(embeds, *a, **kw):
            return feed(embeds.float(), *a, **kw)
        duplex.decoder.feed = precision_feed
        convert = duplex._convert_results_to_tts_input
        def precision_bridge(results):
            return convert(results).to(model.tts.emb_text.weight.dtype)
        duplex._convert_results_to_tts_input = precision_bridge
    reference = str(Path(args.model) / 'assets/HT_ref_audio.wav')
    audio, _ = librosa.load(args.audio, sr=16000, mono=True)
    audio = np.pad(audio, (0, max(0, args.seconds * 16000 - len(audio))))
    active = False
    mode = 'prefill'
    records = []
    stack = []
    sequence = 0

    def wrap(owner, method, phase):
        original = getattr(owner, method)
        @functools.wraps(original)
        def call(*a, **kw):
            nonlocal sequence
            if not active:
                return original(*a, **kw)
            name = phase() if callable(phase) else phase
            sequence += 1
            tag = f'fdb_phase|{name}|{sequence}'
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            entry = dict(phase=name, id=sequence, child_wall=0, child_cpu=0)
            if name == 'decode_backbone':
                x = kw.get('inputs_embeds', kw.get('input_ids'))
                entry['rows'] = int(x.shape[-2] if x.ndim == 3 else x.shape[-1]) if x is not None else None
            stack.append(entry)
            start.record()
            with torch.profiler.record_function(tag):
                t0, c0 = time.perf_counter_ns(), time.thread_time_ns()
                try:
                    result = original(*a, **kw)
                finally:
                    c1, t1 = time.thread_time_ns(), time.perf_counter_ns()
            end.record()
            stack.pop()
            wall, cpu = (t1-t0)/1e6, (c1-c0)/1e6
            entry.update(wall_ms=wall, cpu_ms=cpu,
                         exclusive_wall_ms=wall-entry['child_wall'],
                         exclusive_cpu_ms=cpu-entry['child_cpu'])
            if stack:
                stack[-1]['child_wall'] += wall
                stack[-1]['child_cpu'] += cpu
            records.append((entry, start, end))
            return result
        setattr(owner, method, call)

    wrap(model.apm, 'forward', 'audio_encoder')
    wrap(model.llm.model, 'forward', lambda: 'llm_prefill' if mode == 'prefill' else 'decode_backbone')
    wrap(model.llm.lm_head, 'forward', 'llm_logits')
    wrap(duplex.decoder, 'feed', lambda: 'prefill_feed' if mode == 'prefill' else 'decode_feed')
    wrap(duplex.decoder, 'decode', 'sampling')
    wrap(model.tts, 'generate_chunk', 'talker_s3')
    wrap(duplex, '_convert_results_to_tts_input', 'talker_prepare')
    wrap(duplex, '_generate_waveform_from_tokens', 'token2wav')
    token2wav = model.tts.audio_tokenizer
    wrap(token2wav.flow, 'inference_chunk', 'flow_matching')
    wrap(token2wav.hift, 'forward', 'hift')
    weights = [(n, v.numel(), v.element_size(), str(v.dtype)) for n, v in model.llm.named_parameters()]
    (out/'metadata.json').write_text(json.dumps(dict(
        model=args.model, torch=torch.__version__, cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(), weights=weights,
        token2wav_type=str(type(token2wav)), profile=args.profile,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        duplex_defaults=duplex._default_duplex_params), indent=2, default=str))

    def session(label, seconds, measure):
        nonlocal active, mode, records
        model.reset_session()
        duplex.prepare(prompt_wav_path=reference)
        torch.cuda.synchronize()
        epoch = time.monotonic()
        counts = {'listen': 0, 'speak': 0}
        for i in range(seconds):
            delay = epoch + i - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            records = []
            active = measure and not args.timers_off
            profile_this = args.profile and measure and (
                i in profile_indices if profile_indices is not None else min(counts.values()) < 10)
            profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) if profile_this else contextlib.nullcontext()
            with profiler as prof:
                with torch.profiler.record_function(f'fdb_chunk|{label}|{i}'):
                    first = torch.cuda.Event(enable_timing=True)
                    last = torch.cuda.Event(enable_timing=True)
                    first.record()
                    t0, c0 = time.perf_counter_ns(), time.thread_time_ns()
                    mode = 'prefill'
                    pre = duplex.streaming_prefill(audio_waveform=audio[i*16000:(i+1)*16000])
                    if not pre['success']:
                        raise RuntimeError(str(pre))
                    mode = 'decode'
                    result = duplex.streaming_generate(max_new_speak_tokens_per_chunk=20,
                        decode_mode='sampling', temperature=0.7, top_k=20, top_p=0.8, listen_prob_scale=1.0)
                    last.record()
                    last.synchronize()
                    c1, t1 = time.thread_time_ns(), time.perf_counter_ns()
            active = False
            state = 'listen' if result['is_listen'] else 'speak'
            if profile_this:
                counts[state] += 1
                prof.export_chrome_trace(str(out/f'chunk-{i:03d}-{state}.json'))
            if measure:
                phases = []
                for entry, start, end in records:
                    entry['cuda_span_ms'] = start.elapsed_time(end)
                    phases.append(entry)
                row = dict(chunk=i, state=state, wall_ms=(t1-t0)/1e6,
                    cpu_ms=(c1-c0)/1e6, cuda_span_ms=first.elapsed_time(last),
                    lateness_ms=max(0,(t0/1e9-epoch-i)*1000), profiled=profile_this,
                    text=result['text'], text_tokens=result['n_tokens'], speech_tokens=result['n_tts_tokens'],
                    phases=phases, prefill=pre,
                    allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
                with (out/'chunks.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
                print(label, i, state, round(row['wall_ms'],2), result['text'], flush=True)
                if args.profile and min(counts.values()) >= 10:
                    break
                if args.profile and profile_indices and i >= max(profile_indices):
                    break
    with torch.inference_mode():
        session('warmup', 30, False)
        session('measured', args.seconds, True)


if __name__ == '__main__':
    main()
