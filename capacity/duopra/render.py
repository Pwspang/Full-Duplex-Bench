"""Render the compact measured tables from summary.json."""
import json
from pathlib import Path
import sys

root = Path(__file__).parent
data = json.loads((root/'summary.json').read_text())
lines = []
add = lines.append


def f(x, digits=2):
    return f'{x:.{digits}f}'


def mean(d, key):
    return d.get(key,{}).get('mean',0)


add('| Model / state | Native compute p50 / p95 ms | RTF p50 / p95 | CUPTI busy % | Kernels / chunk | Decode BW % / BF16-normalized compute % | Peak allocated / reserved GiB | Estimated sessions: serial / batched |')
add('|---|---:|---:|---:|---:|---:|---:|---:|')
for name, title in [('duopra','Duopra (FP32 thinker)'),('venus','Realtime-Venus-Audio (BF16 proxy)')]:
    native, prof = data[name+'-native'], data[name+'-profile']
    e = native['groups']['speak']['session_estimates']['95']
    memory = native['memory']
    for state in ('listen','speak'):
        n = native['groups'][state]['native']
        p = prof['groups'][state]['profiled']
        add(f'| {title} / {state} | {f(n["wall_ms"]["p50"])} / {f(n["wall_ms"]["p95"])} | {f(n["wall_ms"]["p50"]/1000,3)} / {f(n["wall_ms"]["p95"]/1000,3)} | {f(mean(p,"kernel_busy_percent"),1)} | {f(mean(p,"kernels"),0)} | {f(mean(p,"decode_bw_percent"),1)} / {f(mean(p,"decode_compute_percent"),3)} | {f(memory["peak_allocated_bytes"]/2**30,1)} / {f(memory["peak_reserved_bytes"]/2**30,1)} | **{e["serial"]} / {e["batched"]}** |')
add('')
add('**Verdict.** The native duplex step combines a bandwidth-sensitive Qwen backbone with substantial eager CPU dispatch and scalar synchronization; speaking is not limited by peak tensor compute. Duopra’s FP32 transformer takes **21.90 ms per decode forward**, versus **13.16 ms** for the BF16 proxy (**1.66×**), moving twice the matrix-weight bytes and reaching 70.9% versus 59.0% of the bandwidth specification. Talker/flow launch overhead is material: in the profiled Duopra speaking sample they occupy 240/189 ms of host wall but only 44/49 ms of kernel-busy time. Unlike [Nemotron’s thinker](../phase2/nemotron/bound/THINKER_BOUND.md), whose roughly 11 ms BF16 backbone uses graph replay and reaches 75–79% estimated bandwidth, this Qwen path is fully eager. The native Duopra speaking p95 nearly consumes the one-second budget; its longer text outputs also make the whole-chunk comparison more expensive than the dtype change alone. Profiler slowdown is large, so the profiled busy percentages are not native occupancy estimates.')
add('')
add('Busy and bandwidth/compute figures are from balanced **10 listening + 10 speaking** CUPTI chunks per model. Busy is the mean per-chunk union of kernel intervals divided by compute wall time; it is not SM utilization. Kernels/chunk is a mean. Session estimates use the speaking p95 workload and the optimistic batching model below; they are not measured capacity. Compute percentages use the requested 438.9 TFLOP/s BF16 denominator even for the FP32 thinker, so the FP32 figure is not utilization of its dtype peak.')
add('')
add('## Model, environment, and workload')
add('')
add('Both checkpoints use MiniCPM-o 4.5: **Whisper-medium audio encoder → Qwen3-8B thinker → S3 speech-token talker → streaming flow-matching decoder → HiFT vocoder**, advancing in one-second input units.')
add('')
add('Measured 2026-12-01 on `ccds-ai`, Slurm job **74745**, node08, one **RTX PRO 6000 Blackwell Max-Q Workstation Edition**, GPU `d5631308-81f2-06f5-c32a-b83394d5178f`, driver **615.71.09**, 97,887 MiB reported VRAM, 16 allocated CPU cores and 8 PyTorch intra-op threads. The other `sgl-voice-cap` job was left untouched. Python **3.10.22**, torch/torchaudio **2.8.0+cu128**, torchvision **0.23.0**, Transformers **4.51.0**, and `minicpmo-utils==1.0.5` live in `~/fdb/duopra/venv`. The published torchvision cap conflicts with matching Blackwell torch wheels; the matching trio replaces that cap. Version 1.0.7 of minicpmo-utils expects additional vocoder assets absent from these checkpoints, so 1.0.5 was pinned. CPU-only imports, checkpoint resolution, and script parsing passed before GPU allocation.')
add('')
add('The primary checkpoint is [Chechen123/Duopra](https://huggingface.co/Chechen123/Duopra), revision `4fa4bdd10242b3d1ae2ac99875547e24a5847efc`. Its initial anonymous config download returned gated HTTP 401. Access became available after the user logged in independently; the subsequent config check succeeded and its weights were traced. No access request, terms acceptance, token creation, or credential copying was performed by this worker. The comparison is only the Audio subdirectory of [inclusionAI/Realtime-Venus](https://huggingface.co/inclusionAI/Realtime-Venus), revision `a1d95d3ac61416c8db34736b152241396850a6ed`; Omni weights were not downloaded.')
add('')
add('Both checkpoints have **9,371,820,434 parameters**, and their modeling, processor, tokenizer-code and utility source hashes match. Duopra saves **6,949,812,736 FP32 parameters** and 2,422,007,698 BF16 parameters; the base saves all parameters as BF16. The 6,945,767,424 Qwen layer matrix parameters are identical in shape. The loader first builds in BF16, widens the Duopra LLM and semantic projector, then restores every saved FP32 tensor directly from safetensors, preserving trained FP32 bits. BF16 embedding/head values are exactly widened to FP32 to make the thinker uniform, as in the app. Audio input embeddings are cast to FP32 at the decoder feed boundary, and semantic conditioning is cast once to BF16 before the talker. These casts are needed for mixed checkpoint precision; the first warm-up exposed an attention-mask mismatch without the input cast. Vision is disabled. Matmul TF32 is disabled by the torch default; cuDNN TF32 retains its default.')
add('')
add('The [public Duopra app](https://github.com/cyChen2003/duopra) was cloned to `~/fdb/duopra/app`, commit `331a8904b2dcffda342a586d4d847dd1211c0bdf`, and its prepare/prefill/generate loop and precision boundaries were inspected. Measurements use the [model-card Transformers duplex path](https://huggingface.co/inclusionAI/Realtime-Venus/blob/main/README.md), `as_duplex(generate_audio=True)`, the bundled `HT_ref_audio.wav`, SDPA, seed 42, sampling at temperature 0.7 / top-k 20 / top-p 0.8, **20 maximum speak tokens per chunk**, and the default 10-step flow decoder. Duopra app graph/runtime optimizations and its greedy/max-50 profile are not installed. These are native architectural traces, not optimized app capacity measurements. No external tools or feedback were executed. Text/speech token counts use the native `n_tokens`/`n_tts_tokens` fields; text counts include generated action/private text in this raw API and exclude its control tokens.')
add('')
add('Each fresh process discards a complete **30-second warm-up session**, resets the session, and then feeds a new paced sequence. The native measurement is **120 one-second, 16 kHz chunks**: the first 24 seconds of three real FDB-v3 clips (`ecommerce_01_65e8cf8f4c7424fa062e54a3`, `ecommerce_02_5f4a4da1575d605c43bef871`, `ecommerce_04_6998abd731d2ec50d067d5bd`) separated by 8 seconds of zeros, followed by silence to 120 seconds. Native first-chunk lookahead padding is handled by the model. Different weights produce different turn states and token counts, so aggregate chunk latency is not a controlled dtype-only comparison.')
add('')
add('## Native timing and token workload')
add('')
add('| Model / state | Chunks | Compute max ms | Main-thread CPU mean ms | CUDA event span mean ms | Text / speech tokens mean | Input pacing lateness p95 / max ms |')
add('|---|---:|---:|---:|---:|---:|---:|')
for name in ('duopra','venus'):
    for state,g in data[name+'-native']['groups'].items():
        n = g['native']
        add(f'| {name} / {state} | {n["wall_ms"]["n"]} | {f(n["wall_ms"]["max"])} | {f(mean(n,"cpu_ms"))} | {f(mean(n,"cuda_span_ms"))} | {f(mean(n,"text_tokens"))} / {f(mean(n,"speech_tokens"))} | {f(n["lateness_ms"]["p95"])} / {f(n["lateness_ms"]["max"])} |')
add('')
add('Wall time uses `perf_counter_ns`, CPU uses `thread_time_ns` on the inference thread, and CUDA events bracket the chunk and each hooked phase. A single final event synchronization closes each chunk; nested phase timers add no synchronization. Real-time pacing sleeps and profiler start/stop/export are outside compute timing. CUDA event spans include queue/launch gaps and are not kernel-busy time. Thread CPU includes spinning device waits. Host CPU, GPU work, and synchronization overlap and cannot be added into a disjoint budget. Each chunk’s RTF and counters are in the compact native CSVs.')
add('')
add('| Model / state / phase | Native exclusive host wall ms | Native main-thread CPU ms | CUDA event span ms |')
add('|---|---:|---:|---:|')
for name in ('duopra','venus'):
    for state,g in data[name+'-native']['groups'].items():
        for phase,p in g['native_phases'].items():
            add(f'| {name} / {state} / {phase} | {f(mean(p,"exclusive_wall_ms"))} | {f(mean(p,"exclusive_cpu_ms"))} | {f(mean(p,"cuda_span_ms"))} |')
        add(f'| {name} / {state} / other | {f(mean(g["native"],"other_wall_ms"))} | {f(mean(g["native"],"other_cpu_ms"))} | — |')
add('')
add('`audio_encoder` hooks Whisper; audio feature extraction and the projection/fusion outside that forward are in `other`. `llm_prefill` and `decode_backbone` hook Qwen’s transformer, with vocabulary projection in `llm_logits`. `prefill_feed` and `decode_feed` show exclusive wrapper work, but their CUDA spans include their nested backbone/logit operations; do not add those spans. Sampling is separate. `talker_s3` hooks speech-token generation, `flow_matching` the streaming flow inference, and `hift` the vocoder. `token2wav` is the remaining exclusive waveform wrapper work. `other` includes control flow, scalar host reads and final output synchronization.')
add('')
add('## CUPTI kernel and host split')
add('')
add('| Model / state / phase | Profiled exclusive host wall ms | Main-thread CPU ms | Kernel-busy ms | Identified wait API ms | Kernels / chunk |')
add('|---|---:|---:|---:|---:|---:|')
for name in ('duopra','venus'):
    for state,g in data[name+'-profile']['groups'].items():
        for phase,p in g['profiled_phases'].items():
            add(f'| {name} / {state} / {phase} | {f(mean(p,"exclusive_wall_ms"))} | {f(mean(p,"exclusive_cpu_ms"))} | {f(mean(p,"kernel_busy_ms"))} | {f(mean(p,"identified_wait_ms"))} | {f(mean(p,"kernels"),1)} |')
add('')
add('Kernel phases follow the launching CUDA runtime/driver API through CUPTI correlation IDs and the innermost same-thread phase annotation. Busy time is the interval union, not a sum of overlapping kernels. Identified wait APIs include named synchronization and the runtime APIs associated with device-to-host copies; they are wall spans, not independently measured CPU cycles. The remaining main-thread CPU is an upper bound on dispatch/execution, because undocumented waits may remain. Profiler dispatch substantially changes where the host catches the GPU; profiled wait times must not be subtracted from native CPU to claim a native dispatch budget.')
add('')
add('No `cudaGraphLaunch` was found in either balanced capture; all kernel activities were attributed through a launch correlation. The native Transformers path is eager. Duopra’s extra listening traces remain in raw storage; the table uses the first 10 of each state. The proxy capture selects 10 of each state using the completed native schedule.')
add('')
add('| Model / state | Matched native p50 ms | Profiled p50 ms | Profiler slowdown |')
add('|---|---:|---:|---:|')
for name in ('duopra','venus'):
    for state,g in data[name+'-profile']['groups'].items():
        n,p = g['matched_native_wall_ms']['p50'],g['profiled']['wall_ms']['p50']
        add(f'| {name} / {state} | {f(n)} | {f(p)} | {f(100*(p/n-1),1)}% |')
add('')
add('The slowdown comparison uses the same chunk indices and state in a fresh native process. Generated text and text/speech token counts are checked separately in `validation.json`. CUPTI initialization is retained; collector start/stop/export is excluded from the chunk timer, so these percentages describe compute-timer perturbation rather than total profiler cost. No profiled idle fraction is asserted to be native idle time.')
add('')
validation_path = root/'validation.json'
if validation_path.exists():
    validation = json.loads(validation_path.read_text())
    add('A separate fresh-process 50-chunk control disables phase annotations/events after the same warm-up. The matched comparison below measures observer cost; the chunk boundary timer/event remains enabled in both runs.')
    add('')
    add('| Model / state | Phase timers off p50 ms | Phase timers on p50 ms | Change | Matched outputs |')
    add('|---|---:|---:|---:|---:|')
    for name in ('duopra','venus'):
        for state,c in validation[name]['control'].items():
            add(f'| {name} / {state} | {f(c["timers_off_p50_ms"])} | {f(c["native_phase_timers_p50_ms"])} | {f(c["timers_change_percent"],1)}% | {c["exact_output_matches"]}/{c["n"]} |')
    add('')
    add('The observed timer-on versus timer-off p50 differences are within 0.7% and include fresh-process/run variance. All 100 control chunks and all 40 selected profiler chunks match their native text, state and token counts.')
    add('')
add('## Qwen decode bandwidth and FLOP model')
add('')
add('| Model | Matrix weights read / forward GB | Ideal read floor ms | Measured kernel ms / forward | Weight bandwidth TB/s / % of 1.79 | Logical TFLOP/s / % of 438.9 |')
add('|---|---:|---:|---:|---:|---:|')
for name in ('duopra','venus'):
    captures = data[name+'-profile']['captures']
    calls = sum(x['decode_calls'] for x in captures)
    ms = sum(x['phases']['decode_backbone']['kernel_busy_ms'] for x in captures)
    byte_count = sum(x['decode_weight_bytes'] for x in captures)
    gb = byte_count/calls/1e9
    bw = byte_count/(ms/1000)/1e12
    flop = sum(x['decode_TFLOPs']*x['phases']['decode_backbone']['kernel_busy_ms'] for x in captures)/ms
    add(f'| {name} | {f(gb,4)} | {f(gb/1.79)} | {f(ms/calls)} | {f(bw,3)} / {f(100*bw/1.79,1)} | {f(flop,3)} / {f(100*flop/438.9,3)} |')
add('')
add('The numerator is one read of all Q/K/V/O and gate/up/down layer matrices per one-token forward. It excludes the embedding lookup, vocabulary heads, normalization weights and activation/KV traffic. Logical FLOPs are `2 × matrix parameters × token rows`; attention arithmetic, padding and non-matrix work are omitted. The denominator is correlation-attributed transformer kernel-busy time, including its normalization/attention kernels. This is a weight-traffic estimate, not a measured DRAM byte counter. The pooled comparison normalizes for number of decode forwards; whole-chunk latency also changes with the model’s text/speech workload and context age.')
add('')
add('## Estimated sessions per GPU — not measured')
add('')
add('For serial execution, `N = floor(1000 / T)`. For an optimistic decoder-batched case, `T_batch(N) = D + N × (T − D)`, where `D` is the non-overlapping native event span of decode feed plus sampling in a representative chunk near the stated compute percentile. All other phases remain per-session. The headline uses simultaneous speaking at p95 rather than averaging the listening duty cycle. The estimate assumes decode weight reads and dispatch amortize perfectly across a common token schedule; it ignores batch-dependent attention, padding/divergence, extra activation traffic, memory capacity, and scheduling margin. It is an upper scenario, not an implementation or admission guarantee. Phase spans are not a causal decomposition; this approximation is used only for the estimate.')
add('')
add('| Model / speaking workload | T ms | D ms | Per-session remainder ms | Serial estimate | Batched estimate |')
add('|---|---:|---:|---:|---:|---:|')
for name in ('duopra','venus'):
    for q,e in data[name+'-native']['groups']['speak']['session_estimates'].items():
        add(f'| {name} / p{q} | {f(e["total_ms"])} | {f(e["decode_ms"])} | {f(e["residual_ms"])} | {e["serial"]} | {e["batched"]} |')
add('')
add('The worst Duopra chunks are limited first by a long sequence of FP32 thinker decode forwards. Even with ideal LLM-only batching, its roughly 350 ms/session remainder (chunk prefill plus talker/flow/vocoder and host work) prevents fitting a second p95 session into the remaining budget. At the median workload the estimate rises from one serial to two batched sessions. The BF16 proxy’s roughly 321 ms/session remainder, dominated by the eager speech-generation path, limits this model to two sessions in both cases. These are workload-specific estimates; real concurrency requires an engine that batches the relevant stages and a measured deadline/admission test. Duopra’s 997 ms speaking p95 leaves essentially no scheduling margin.')
add('')
add('## Top 10 kernels per model')
add('')
for name in ('duopra','venus'):
    add(f'**{name}**, balanced 20-chunk capture; names abbreviated here and retained in full in `summary.json`.')
    add('')
    add('| Kernel | Calls | Summed kernel ms |')
    add('|---|---:|---:|')
    for k in data[name+'-profile']['top10']:
        label = k['name'][:140].replace('|','/')
        add(f'| `{label}` | {k["calls"]} | {f(k["ms"])} |')
    add('')
add('## Reproduction and boundaries')
add('')
add('Scripts: `preflight.py`, `inventory.py`, `trace.py`, `run.sh`, `analyze.py`, `validate.py`, and `render.py`. Inside an owned allocation, run `bash ~/fdb/duopra/scripts/run.sh duopra native`, then `duopra profile`, then `venus native` and `venus profile`, each as its own sequential `srun --jobid=JOB_ID --overlap -n1 -c16` step. Controls use `duopra control --seconds 50` and `venus control --seconds 50`. Reduce with `analyze.py RAW_ROOT`, validate with `validate.py RAW_ROOT`, copy the compact summary/validation/CSVs here, then run `render.py`. GPU allocation used partition `4RTXq`, `--gres=gpu:1 --time=02:00:00 --cpus-per-task=16 --mem=128G`, after verifying the existing queue and successful CPU-only preflight. There was no automatic resubmission. Large model files remain in the HF cache; raw traces, timer JSONL, original failure log, warm-up logs, and input audio remain under `ccds-ai:~/fdb/capacity_runs/duopra/`. No git commits were made.')
add('')
add('The optional vLLM-Omni GPU load/smoke test was **not run**. Static inspection found the one-GPU MiniCPM-o 4.5 duplex config with `max_sessions: 16`, but the existing cap runtime is Python 3.12 / torch 2.14, while this task requires remote model code to stay inside the isolated Python 3.10 / torch 2.8 venv. Building a compatible vLLM runtime was outside the 20-minute smoke-test scope. The cap copy was not modified, and there is no checkpoint compatibility conclusion from this inspection.')
add('')
add('Cleanup and final Hugging Face access evidence are recorded in `cleanup.json` and `access_checks.json`. The owned GPU allocation was cancelled after the controls; the unrelated serving job remains running. The environment, public app clone, cached weights and raw artifacts remain for reproduction. This is a short single-GPU study with 18 Duopra and 38 proxy speaking chunks in the native samples, not a universal throughput or speech-quality evaluation.')
(root/'TRACE.md').write_text('\n'.join(lines)+'\n')
