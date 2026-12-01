| Model / state | Native compute p50 / p95 ms | RTF p50 / p95 | CUPTI busy % | Kernels / chunk | Decode BW % / BF16-normalized compute % | Peak allocated / reserved GiB | Estimated sessions: serial / batched |
|---|---:|---:|---:|---:|---:|---:|---:|
| Duopra (FP32 thinker) / listen | 130.43 / 146.50 | 0.130 / 0.147 | 78.4 | 8095 | 76.3 / 0.156 | 37.5 / 44.1 | **1 / 1** |
| Duopra (FP32 thinker) / speak | 658.34 / 997.22 | 0.658 / 0.997 | 47.2 | 60019 | 69.9 / 0.143 | 37.5 / 44.1 | **1 / 1** |
| Realtime-Venus-Audio (BF16 proxy) / listen | 78.56 / 81.06 | 0.079 / 0.081 | 51.3 | 9228 | 59.7 / 0.244 | 22.1 / 22.7 | **2 / 2** |
| Realtime-Venus-Audio (BF16 proxy) / speak | 404.48 / 454.78 | 0.404 / 0.455 | 30.4 | 48494 | 58.7 / 0.239 | 22.1 / 22.7 | **2 / 2** |

**Verdict.** The native duplex step combines a bandwidth-sensitive Qwen backbone with substantial eager CPU dispatch and scalar synchronization; speaking is not limited by peak tensor compute. Duopra’s FP32 transformer takes **21.90 ms per decode forward**, versus **13.16 ms** for the BF16 proxy (**1.66×**), moving twice the matrix-weight bytes and reaching 70.9% versus 59.0% of the bandwidth specification. Talker/flow launch overhead is material: in the profiled Duopra speaking sample they occupy 240/189 ms of host wall but only 44/49 ms of kernel-busy time. Unlike [Nemotron’s thinker](../phase2/nemotron/bound/THINKER_BOUND.md), whose roughly 11 ms BF16 backbone uses graph replay and reaches 75–79% estimated bandwidth, this Qwen path is fully eager. The native Duopra speaking p95 nearly consumes the one-second budget; its longer text outputs also make the whole-chunk comparison more expensive than the dtype change alone. Profiler slowdown is large, so the profiled busy percentages are not native occupancy estimates.

Busy and bandwidth/compute figures are from balanced **10 listening + 10 speaking** CUPTI chunks per model. Busy is the mean per-chunk union of kernel intervals divided by compute wall time; it is not SM utilization. Kernels/chunk is a mean. Session estimates use the speaking p95 workload and the optimistic batching model below; they are not measured capacity. Compute percentages use the requested 438.9 TFLOP/s BF16 denominator even for the FP32 thinker, so the FP32 figure is not utilization of its dtype peak.

## Model, environment, and workload

Both checkpoints use MiniCPM-o 4.5: **Whisper-medium audio encoder → Qwen3-8B thinker → S3 speech-token talker → streaming flow-matching decoder → HiFT vocoder**, advancing in one-second input units.

Measured 2026-12-01 on `ccds-ai`, Slurm job **74745**, node08, one **RTX PRO 6000 Blackwell Max-Q Workstation Edition**, GPU `d5631308-81f2-06f5-c32a-b83394d5178f`, driver **615.71.09**, 97,887 MiB reported VRAM, 16 allocated CPU cores and 8 PyTorch intra-op threads. The other `sgl-voice-cap` job was left untouched. Python **3.10.22**, torch/torchaudio **2.8.0+cu128**, torchvision **0.23.0**, Transformers **4.51.0**, and `minicpmo-utils==1.0.5` live in `~/fdb/duopra/venv`. The published torchvision cap conflicts with matching Blackwell torch wheels; the matching trio replaces that cap. Version 1.0.7 of minicpmo-utils expects additional vocoder assets absent from these checkpoints, so 1.0.5 was pinned. CPU-only imports, checkpoint resolution, and script parsing passed before GPU allocation.

The primary checkpoint is [Chechen123/Duopra](https://huggingface.co/Chechen123/Duopra), revision `4fa4bdd10242b3d1ae2ac99875547e24a5847efc`. Its initial anonymous config download returned gated HTTP 401. Access became available after the user logged in independently; the subsequent config check succeeded and its weights were traced. No access request, terms acceptance, token creation, or credential copying was performed by this worker. The comparison is only the Audio subdirectory of [inclusionAI/Realtime-Venus](https://huggingface.co/inclusionAI/Realtime-Venus), revision `a1d95d3ac61416c8db34736b152241396850a6ed`; Omni weights were not downloaded.

Both checkpoints have **9,371,820,434 parameters**, and their modeling, processor, tokenizer-code and utility source hashes match. Duopra saves **6,949,812,736 FP32 parameters** and 2,422,007,698 BF16 parameters; the base saves all parameters as BF16. The 6,945,767,424 Qwen layer matrix parameters are identical in shape. The loader first builds in BF16, widens the Duopra LLM and semantic projector, then restores every saved FP32 tensor directly from safetensors, preserving trained FP32 bits. BF16 embedding/head values are exactly widened to FP32 to make the thinker uniform, as in the app. Audio input embeddings are cast to FP32 at the decoder feed boundary, and semantic conditioning is cast once to BF16 before the talker. These casts are needed for mixed checkpoint precision; the first warm-up exposed an attention-mask mismatch without the input cast. Vision is disabled. Matmul TF32 is disabled by the torch default; cuDNN TF32 retains its default.

The [public Duopra app](https://github.com/cyChen2003/duopra) was cloned to `~/fdb/duopra/app`, commit `331a8904b2dcffda342a586d4d847dd1211c0bdf`, and its prepare/prefill/generate loop and precision boundaries were inspected. Measurements use the [model-card Transformers duplex path](https://huggingface.co/inclusionAI/Realtime-Venus/blob/main/README.md), `as_duplex(generate_audio=True)`, the bundled `HT_ref_audio.wav`, SDPA, seed 42, sampling at temperature 0.7 / top-k 20 / top-p 0.8, **20 maximum speak tokens per chunk**, and the default 10-step flow decoder. Duopra app graph/runtime optimizations and its greedy/max-50 profile are not installed. These are native architectural traces, not optimized app capacity measurements. No external tools or feedback were executed. Text/speech token counts use the native `n_tokens`/`n_tts_tokens` fields; text counts include generated action/private text in this raw API and exclude its control tokens.

Each fresh process discards a complete **30-second warm-up session**, resets the session, and then feeds a new paced sequence. The native measurement is **120 one-second, 16 kHz chunks**: the first 24 seconds of three real FDB-v3 clips (`ecommerce_01_65e8cf8f4c7424fa062e54a3`, `ecommerce_02_5f4a4da1575d605c43bef871`, `ecommerce_04_6998abd731d2ec50d067d5bd`) separated by 8 seconds of zeros, followed by silence to 120 seconds. Native first-chunk lookahead padding is handled by the model. Different weights produce different turn states and token counts, so aggregate chunk latency is not a controlled dtype-only comparison.

## Native timing and token workload

| Model / state | Chunks | Compute max ms | Main-thread CPU mean ms | CUDA event span mean ms | Text / speech tokens mean | Input pacing lateness p95 / max ms |
|---|---:|---:|---:|---:|---:|---:|
| duopra / listen | 102 | 147.56 | 130.19 | 130.20 | 0.00 / 0.00 | 1.30 / 1.35 |
| duopra / speak | 18 | 997.65 | 690.32 | 691.57 | 9.44 / 21.50 | 1.47 / 2.21 |
| venus / listen | 82 | 82.67 | 77.63 | 77.65 | 0.00 / 0.00 | 1.36 / 1.38 |
| venus / speak | 38 | 496.05 | 400.25 | 400.75 | 2.39 / 23.58 | 1.25 / 1.33 |

Wall time uses `perf_counter_ns`, CPU uses `thread_time_ns` on the inference thread, and CUDA events bracket the chunk and each hooked phase. A single final event synchronization closes each chunk; nested phase timers add no synchronization. Real-time pacing sleeps and profiler start/stop/export are outside compute timing. CUDA event spans include queue/launch gaps and are not kernel-busy time. Thread CPU includes spinning device waits. Host CPU, GPU work, and synchronization overlap and cannot be added into a disjoint budget. Each chunk’s RTF and counters are in the compact native CSVs.

| Model / state / phase | Native exclusive host wall ms | Native main-thread CPU ms | CUDA event span ms |
|---|---:|---:|---:|
| duopra / listen / audio_encoder | 5.77 | 5.76 | 5.87 |
| duopra / listen / decode_backbone | 24.78 | 24.78 | 50.83 |
| duopra / listen / decode_feed | 0.50 | 0.50 | 55.59 |
| duopra / listen / llm_logits | 0.11 | 0.11 | 9.78 |
| duopra / listen / llm_prefill | 30.15 | 30.15 | 60.72 |
| duopra / listen / prefill_feed | 0.69 | 0.69 | 66.16 |
| duopra / listen / sampling | 23.26 | 23.26 | 1.36 |
| duopra / listen / other | 44.94 | 44.94 | — |
| duopra / speak / audio_encoder | 5.79 | 5.79 | 5.90 |
| duopra / speak / decode_backbone | 149.76 | 149.74 | 302.76 |
| duopra / speak / decode_feed | 3.13 | 3.15 | 339.76 |
| duopra / speak / flow_matching | 97.50 | 97.49 | 97.64 |
| duopra / speak / hift | 15.20 | 14.00 | 14.84 |
| duopra / speak / llm_logits | 0.39 | 0.38 | 41.31 |
| duopra / speak / llm_prefill | 29.49 | 29.49 | 58.34 |
| duopra / speak / prefill_feed | 0.68 | 0.68 | 63.78 |
| duopra / speak / sampling | 33.33 | 33.31 | 12.48 |
| duopra / speak / talker_prepare | 13.94 | 13.94 | 0.38 |
| duopra / speak / talker_s3 | 152.29 | 152.28 | 152.43 |
| duopra / speak / token2wav | 0.86 | 0.86 | 113.64 |
| duopra / speak / other | 189.21 | 189.22 | — |
| venus / listen / audio_encoder | 5.79 | 5.79 | 5.88 |
| venus / listen / decode_backbone | 27.81 | 27.80 | 28.90 |
| venus / listen / decode_feed | 0.47 | 0.47 | 31.33 |
| venus / listen / llm_logits | 0.10 | 0.10 | 4.65 |
| venus / listen / llm_prefill | 32.29 | 32.29 | 34.23 |
| venus / listen / prefill_feed | 0.68 | 0.69 | 36.88 |
| venus / listen / sampling | 4.10 | 4.10 | 1.10 |
| venus / listen / other | 6.39 | 6.39 | — |
| venus / speak / audio_encoder | 5.84 | 5.84 | 5.93 |
| venus / speak / decode_backbone | 74.45 | 74.43 | 77.31 |
| venus / speak / decode_feed | 1.30 | 1.31 | 85.18 |
| venus / speak / flow_matching | 86.63 | 86.62 | 86.73 |
| venus / speak / hift | 11.31 | 10.89 | 10.47 |
| venus / speak / llm_logits | 0.20 | 0.20 | 9.86 |
| venus / speak / llm_prefill | 32.26 | 32.26 | 33.64 |
| venus / speak / prefill_feed | 0.69 | 0.69 | 36.29 |
| venus / speak / sampling | 5.90 | 5.90 | 3.62 |
| venus / speak / talker_prepare | 1.42 | 1.42 | 0.31 |
| venus / speak / talker_s3 | 167.33 | 167.28 | 167.47 |
| venus / speak / token2wav | 0.72 | 0.72 | 98.73 |
| venus / speak / other | 12.69 | 12.71 | — |

`audio_encoder` hooks Whisper; audio feature extraction and the projection/fusion outside that forward are in `other`. `llm_prefill` and `decode_backbone` hook Qwen’s transformer, with vocabulary projection in `llm_logits`. `prefill_feed` and `decode_feed` show exclusive wrapper work, but their CUDA spans include their nested backbone/logit operations; do not add those spans. Sampling is separate. `talker_s3` hooks speech-token generation, `flow_matching` the streaming flow inference, and `hift` the vocoder. `token2wav` is the remaining exclusive waveform wrapper work. `other` includes control flow, scalar host reads and final output synchronization.

## CUPTI kernel and host split

| Model / state / phase | Profiled exclusive host wall ms | Main-thread CPU ms | Kernel-busy ms | Identified wait API ms | Kernels / chunk |
|---|---:|---:|---:|---:|---:|
| duopra / listen / audio_encoder | 8.81 | 8.73 | 2.42 | 0.00 | 529.6 |
| duopra / listen / decode_backbone | 48.93 | 48.93 | 40.69 | 0.00 | 3700.0 |
| duopra / listen / decode_feed | 0.63 | 0.64 | 0.00 | 0.00 | 2.0 |
| duopra / listen / llm_logits | 0.16 | 0.15 | 9.73 | 0.00 | 6.0 |
| duopra / listen / llm_prefill | 49.40 | 49.01 | 49.33 | 0.00 | 3768.8 |
| duopra / listen / other | 13.17 | 12.64 | 0.06 | 9.23 | 15.0 |
| duopra / listen / prefill_feed | 0.88 | 0.80 | 0.00 | 0.00 | 3.0 |
| duopra / listen / sampling | 13.76 | 13.69 | 0.36 | 12.26 | 70.9 |
| duopra / speak / audio_encoder | 9.01 | 9.01 | 3.37 | 0.00 | 534.4 |
| duopra / speak / decode_backbone | 328.67 | 328.56 | 257.12 | 0.00 | 21460.0 |
| duopra / speak / decode_feed | 3.83 | 3.85 | 0.01 | 0.00 | 11.6 |
| duopra / speak / flow_matching | 188.94 | 188.88 | 48.61 | 0.05 | 10937.3 |
| duopra / speak / hift | 46.71 | 45.17 | 3.63 | 0.09 | 1297.8 |
| duopra / speak / llm_logits | 0.61 | 0.59 | 38.72 | 0.00 | 24.9 |
| duopra / speak / llm_prefill | 44.78 | 44.77 | 53.26 | 0.00 | 3754.4 |
| duopra / speak / other | 75.99 | 76.02 | 0.08 | 68.26 | 24.6 |
| duopra / speak / prefill_feed | 0.90 | 0.90 | 0.00 | 0.00 | 3.0 |
| duopra / speak / sampling | 29.18 | 29.15 | 3.80 | 13.84 | 1027.9 |
| duopra / speak / talker_prepare | 5.48 | 5.36 | 0.06 | 4.78 | 12.4 |
| duopra / speak / talker_s3 | 240.13 | 240.01 | 43.58 | 0.33 | 20923.8 |
| duopra / speak / token2wav | 1.20 | 1.21 | 0.36 | 0.05 | 7.0 |
| venus / listen / audio_encoder | 8.50 | 8.50 | 2.44 | 0.00 | 529.6 |
| venus / listen / decode_backbone | 51.68 | 51.68 | 25.98 | 0.00 | 4219.2 |
| venus / listen / decode_feed | 0.62 | 0.62 | 0.00 | 0.00 | 2.0 |
| venus / listen / llm_logits | 0.15 | 0.15 | 4.57 | 0.00 | 6.0 |
| venus / listen / llm_prefill | 52.38 | 52.37 | 27.15 | 0.00 | 4388.8 |
| venus / listen / other | 5.12 | 5.13 | 0.06 | 1.89 | 15.0 |
| venus / listen / prefill_feed | 0.77 | 0.77 | 0.00 | 0.00 | 2.0 |
| venus / listen / sampling | 2.41 | 2.41 | 0.30 | 1.05 | 64.9 |
| venus / speak / audio_encoder | 8.85 | 8.85 | 3.48 | 0.00 | 534.4 |
| venus / speak / decode_backbone | 244.78 | 244.73 | 67.42 | 0.00 | 10924.2 |
| venus / speak / decode_feed | 1.65 | 1.66 | 0.00 | 0.00 | 5.1 |
| venus / speak / flow_matching | 125.68 | 125.65 | 41.39 | 0.04 | 9127.8 |
| venus / speak / hift | 43.10 | 42.55 | 2.98 | 0.16 | 1062.0 |
| venus / speak / llm_logits | 0.29 | 0.29 | 9.34 | 0.00 | 12.2 |
| venus / speak / llm_prefill | 52.76 | 52.75 | 28.23 | 0.00 | 4432.0 |
| venus / speak / other | 11.66 | 11.68 | 0.07 | 5.82 | 18.1 |
| venus / speak / prefill_feed | 0.86 | 0.86 | 0.00 | 0.00 | 2.0 |
| venus / speak / sampling | 5.98 | 5.97 | 1.02 | 1.15 | 248.5 |
| venus / speak / talker_prepare | 0.95 | 0.95 | 0.03 | 0.49 | 11.8 |
| venus / speak / talker_s3 | 246.65 | 246.56 | 45.29 | 0.37 | 22108.6 |
| venus / speak / token2wav | 0.96 | 0.97 | 0.60 | 0.05 | 7.0 |

Kernel phases follow the launching CUDA runtime/driver API through CUPTI correlation IDs and the innermost same-thread phase annotation. Busy time is the interval union, not a sum of overlapping kernels. Identified wait APIs include named synchronization and the runtime APIs associated with device-to-host copies; they are wall spans, not independently measured CPU cycles. The remaining main-thread CPU is an upper bound on dispatch/execution, because undocumented waits may remain. Profiler dispatch substantially changes where the host catches the GPU; profiled wait times must not be subtracted from native CPU to claim a native dispatch budget.

No `cudaGraphLaunch` was found in either balanced capture; all kernel activities were attributed through a launch correlation. The native Transformers path is eager. Duopra’s extra listening traces remain in raw storage; the table uses the first 10 of each state. The proxy capture selects 10 of each state using the completed native schedule.

| Model / state | Matched native p50 ms | Profiled p50 ms | Profiler slowdown |
|---|---:|---:|---:|
| duopra / listen | 112.00 | 120.51 | 7.6% |
| duopra / speak | 513.07 | 984.87 | 92.0% |
| venus / listen | 73.01 | 110.27 | 51.0% |
| venus / speak | 398.49 | 648.09 | 62.6% |

The slowdown comparison uses the same chunk indices and state in a fresh native process. Generated text and text/speech token counts are checked separately in `validation.json`. CUPTI initialization is retained; collector start/stop/export is excluded from the chunk timer, so these percentages describe compute-timer perturbation rather than total profiler cost. No profiled idle fraction is asserted to be native idle time.

A separate fresh-process 50-chunk control disables phase annotations/events after the same warm-up. The matched comparison below measures observer cost; the chunk boundary timer/event remains enabled in both runs.

| Model / state | Phase timers off p50 ms | Phase timers on p50 ms | Change | Matched outputs |
|---|---:|---:|---:|---:|
| duopra / listen | 119.09 | 119.06 | -0.0% | 38/38 |
| duopra / speak | 651.20 | 646.78 | -0.7% | 12/12 |
| venus / listen | 75.23 | 75.74 | 0.7% | 37/37 |
| venus / speak | 399.35 | 398.19 | -0.3% | 13/13 |

The observed timer-on versus timer-off p50 differences are within 0.7% and include fresh-process/run variance. All 100 control chunks and all 40 selected profiler chunks match their native text, state and token counts.

## Qwen decode bandwidth and FLOP model

| Model | Matrix weights read / forward GB | Ideal read floor ms | Measured kernel ms / forward | Weight bandwidth TB/s / % of 1.79 | Logical TFLOP/s / % of 438.9 |
|---|---:|---:|---:|---:|---:|
| duopra | 27.7831 | 15.52 | 21.90 | 1.269 / 70.9 | 0.634 / 0.145 |
| venus | 13.8915 | 7.76 | 13.16 | 1.056 / 59.0 | 1.056 / 0.241 |

The numerator is one read of all Q/K/V/O and gate/up/down layer matrices per one-token forward. It excludes the embedding lookup, vocabulary heads, normalization weights and activation/KV traffic. Logical FLOPs are `2 × matrix parameters × token rows`; attention arithmetic, padding and non-matrix work are omitted. The denominator is correlation-attributed transformer kernel-busy time, including its normalization/attention kernels. This is a weight-traffic estimate, not a measured DRAM byte counter. The pooled comparison normalizes for number of decode forwards; whole-chunk latency also changes with the model’s text/speech workload and context age.

## Estimated sessions per GPU — not measured

For serial execution, `N = floor(1000 / T)`. For an optimistic decoder-batched case, `T_batch(N) = D + N × (T − D)`, where `D` is the non-overlapping native event span of decode feed plus sampling in a representative chunk near the stated compute percentile. All other phases remain per-session. The headline uses simultaneous speaking at p95 rather than averaging the listening duty cycle. The estimate assumes decode weight reads and dispatch amortize perfectly across a common token schedule; it ignores batch-dependent attention, padding/divergence, extra activation traffic, memory capacity, and scheduling margin. It is an upper scenario, not an implementation or admission guarantee. Phase spans are not a causal decomposition; this approximation is used only for the estimate.

| Model / speaking workload | T ms | D ms | Per-session remainder ms | Serial estimate | Batched estimate |
|---|---:|---:|---:|---:|---:|
| duopra / p50 | 658.34 | 344.68 | 313.65 | 1 | 2 |
| duopra / p95 | 997.22 | 647.54 | 349.69 | 1 | 1 |
| venus / p50 | 404.48 | 82.69 | 321.79 | 2 | 2 |
| venus / p95 | 454.78 | 133.41 | 321.36 | 2 | 2 |

The worst Duopra chunks are limited first by a long sequence of FP32 thinker decode forwards. Even with ideal LLM-only batching, its roughly 350 ms/session remainder (chunk prefill plus talker/flow/vocoder and host work) prevents fitting a second p95 session into the remaining budget. At the median workload the estimate rises from one serial to two batched sessions. The BF16 proxy’s roughly 321 ms/session remainder, dominated by the eager speech-generation path, limits this model to two sessions in both cases. These are workload-specific estimates; real concurrency requires an engine that batches the relevant stages and a measured deadline/admission test. Duopra’s 997 ms speaking p95 leaves essentially no scheduling margin.

## Top 10 kernels per model

**duopra**, balanced 20-chunk capture; names abbreviated here and retained in full in `summary.json`.

| Kernel | Calls | Summed kernel ms |
|---|---:|---:|
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float, float, false, true, true, false, 6, false, cubla` | 11232 | 1401.32 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float, float, false, true, true, false, 7, false, cubla` | 5629 | 705.18 |
| `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 10, 11, false, cublasGemvTensorStridedBatched<float const>, cublasGemvTensorStridedBatched<float` | 5080 | 583.18 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float, float, false, true, true, false, 9, false, cubla` | 11232 | 495.27 |
| `void gemv2T_kernel_val<int, int, float, float, float, float, 128, 16, 4, 4, false, false, cublasGemvParamsEx<int, cublasGemvTensorStridedBat` | 269 | 412.21 |
| `fmha_cutlassF_f32_aligned_64x128_rf_sm80(PyTorchMemEffAttention::AttentionKernel<float, cutlass::arch::Sm80, true, 64, 128, 128, true, true>` | 6336 | 312.66 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float, float, false, true, true, false, 8, false, cubla` | 11234 | 137.50 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::bi` | 86340 | 119.26 |
| `void cutlass::Kernel2<cutlass_80_simt_sgemm_64x64_8x5_tn_align1>(cutlass_80_simt_sgemm_64x64_8x5_tn_align1::Params)` | 9258 | 107.44 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&):` | 21669 | 80.63 |

**venus**, balanced 20-chunk capture; names abbreviated here and retained in full in `summary.json`.

| Kernel | Calls | Summed kernel ms |
|---|---:|---:|
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false, true, true` | 27189 | 707.34 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false, true, true` | 21367 | 404.34 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_1` | 5849 | 240.38 |
| `void cutlass::Kernel2<cutlass_80_simt_sgemm_64x64_8x5_tn_align1>(cutlass_80_simt_sgemm_64x64_8x5_tn_align1::Params)` | 8048 | 90.89 |
| `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::` | 44006 | 84.60 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_3` | 11600 | 83.26 |
| `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() const:` | 30523 | 70.84 |
| `fmha_cutlassF_f32_aligned_64x64_rf_sm80(PyTorchMemEffAttention::AttentionKernel<float, cutlass::arch::Sm80, true, 64, 64, 64, true, true>::P` | 1440 | 58.93 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, 4, ` | 25402 | 56.03 |
| `void cutlass__5x_cudnn::Kernel<cutlass_tensorop_s1688fprop_optimized_tf32_64x64_16x10_nhwc_align4>(cutlass_tensorop_s1688fprop_optimized_tf3` | 3285 | 53.55 |

## Reproduction and boundaries

Scripts: `preflight.py`, `inventory.py`, `trace.py`, `run.sh`, `analyze.py`, `validate.py`, and `render.py`. Inside an owned allocation, run `bash ~/fdb/duopra/scripts/run.sh duopra native`, then `duopra profile`, then `venus native` and `venus profile`, each as its own sequential `srun --jobid=JOB_ID --overlap -n1 -c16` step. Controls use `duopra control --seconds 50` and `venus control --seconds 50`. Reduce with `analyze.py RAW_ROOT`, validate with `validate.py RAW_ROOT`, copy the compact summary/validation/CSVs here, then run `render.py`. GPU allocation used partition `4RTXq`, `--gres=gpu:1 --time=02:00:00 --cpus-per-task=16 --mem=128G`, after verifying the existing queue and successful CPU-only preflight. There was no automatic resubmission. Large model files remain in the HF cache; raw traces, timer JSONL, original failure log, warm-up logs, and input audio remain under `ccds-ai:~/fdb/capacity_runs/duopra/`. No git commits were made.

The optional vLLM-Omni GPU load/smoke test was **not run**. Static inspection found the one-GPU MiniCPM-o 4.5 duplex config with `max_sessions: 16`, but the existing cap runtime is Python 3.12 / torch 2.14, while this task requires remote model code to stay inside the isolated Python 3.10 / torch 2.8 venv. Building a compatible vLLM runtime was outside the 20-minute smoke-test scope. The cap copy was not modified, and there is no checkpoint compatibility conclusion from this inspection.

Cleanup and final Hugging Face access evidence are recorded in `cleanup.json` and `access_checks.json`. The owned GPU allocation was cancelled after the controls; the unrelated serving job remains running. The environment, public app clone, cached weights and raw artifacts remain for reproduction. This is a short single-GPU study with 18 Duopra and 38 proxy speaking chunks in the native samples, not a universal throughput or speech-quality evaluation.
