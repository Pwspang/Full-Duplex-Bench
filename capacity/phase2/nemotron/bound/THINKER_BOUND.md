# What bounds the Nemotron thinker step?

Measurements on 2026-11-30, node08, one RTX PRO 6000 Blackwell Max-Q, GPU `b1386899-3dde-35b6-2f35-050792e216b1`, MPS 100% (188 SMs), 16 server physical cores and 8 physically separate client cores. The session ceiling was 5 throughout. Raw data and Chrome traces remain at `ccds-ai:~/fdb/capacity_runs/phase2/nemotron-bound/`.

The clean timing curve reproduces the earlier result: the row-conditioned p50 rises from 29.58 to 70.21 ms at 1–4 rows, **13.54 ms per added row**; five rows take 83.63 ms, exceeding the 80 ms input period. Most of the increment occurs in serial per-request perception. Main-thread CPU time includes substantial spinning at host reads, so it cannot by itself establish CPU execution time.

## Collection and definitions

`prof.patch` is against the exact pre-experiment isolated `vllm-omni-cap` copy; `patch_manifest.json` records its source hashes. `CAP_PROF_DIR` enables the new code. With it unset, no events, timer records, profiler objects or profiler file IO are created. The patch changes no tensor values and adds no synchronization in timer mode: boundary events use the current CUDA stream, and completed event pairs are queried lazily on subsequent steps.

The existing `serve_cap.sh`, `run_warm_matrix.py` and `capacity/loadgen/run_load.py` were reused. Every measured load used fresh sessions, seeded random phase, no jitter, real-time 80 ms input, the cached FDB clips and the required throwaway N=1/target warm-up with a stable 30 s window. Timer collection starts after the client launch lead and more than 10 s of session age. All five clean timer loads passed exact admission, zero client/session errors, acknowledged closure, and client p99 send lateness below 1.3 ms. Native rows are pooled across those loads by **actual productive rows in the step**, excluding warm-up and profiler records; counts below are not independent calls.

Wall uses `perf_counter_ns`; CPU uses `thread_time_ns` on the main thinker thread. Each scalar `preprocess` is timed independently; the table aggregates its calls as perception. Backbone wraps the runner forward/replay branch, so it includes graph submission and eager/custom layers. Logits (LM and batched function heads) are split out from sampling. Other is the residual, including scheduling, staging, publication and per-request client function heads. Explicit host-read ranges cover `functions.tolist()`, each sampled-token `.item()` and perception's encoded-length boolean.

**CUDA span is not kernel-busy time.** Event spans include GPU queue/launch gaps. CPU and GPU phase boundaries are asynchronous: for example, the native sampler spends about 7.65 ms on the host while its own device span is only 0.074 ms; much of the wait completes backbone/head work launched earlier. GPU kernel durations below come from CUPTI traces, attributed to their launching CPU phase by CUDA correlation IDs. GPU-idle means absence of this thinker process's kernels; talker/codec work or copies may still use the device. CPU work, GPU execution and host-read waits overlap and must not be added as independent costs.

## Native timer captures

| Rows | Steps | Wall p50 | Wall mean | Thread CPU | Host-read wall | Host-read CPU | CPU outside reads | CUDA event span |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2236 | 29.582 | 29.826 | 29.572 | 7.649 | 7.645 | 21.927 | 29.843 |
| 2 | 886 | 43.281 | 43.325 | 42.934 | 8.517 | 8.511 | 34.423 | 43.343 |
| 3 | 345 | 56.875 | 56.956 | 56.471 | 9.237 | 9.230 | 47.241 | 56.975 |
| 4 | 350 | 70.214 | 70.323 | 69.756 | 10.049 | 10.041 | 59.716 | 70.341 |
| 5 | 445 | 83.625 | 83.736 | 83.089 | 10.907 | 10.894 | 72.195 | 83.754 |

## Native phase captures (means, ms)

| Rows | Phase | Wall | Thread CPU | CUDA span |
| --- | --- | --- | --- | --- |
| 1 | perception | 13.546 | 13.478 | 13.569 |
| 1 | backbone | 5.853 | 5.829 | 11.581 |
| 1 | logits | 0.081 | 0.080 | 1.537 |
| 1 | sampler | 7.650 | 7.648 | 0.074 |
| 1 | other | 2.696 | 2.537 | 3.082 |
| 2 | perception | 25.738 | 25.568 | 25.783 |
| 2 | backbone | 5.987 | 5.966 | 11.889 |
| 2 | logits | 0.087 | 0.085 | 1.468 |
| 2 | sampler | 8.483 | 8.481 | 0.087 |
| 2 | other | 3.030 | 2.833 | 4.116 |
| 3 | perception | 38.161 | 37.965 | 38.229 |
| 3 | backbone | 6.083 | 6.051 | 11.963 |
| 3 | logits | 0.091 | 0.089 | 1.462 |
| 3 | sampler | 9.169 | 9.166 | 0.098 |
| 3 | other | 3.451 | 3.200 | 5.223 |
| 4 | perception | 50.483 | 50.212 | 50.572 |
| 4 | backbone | 6.142 | 6.096 | 12.054 |
| 4 | logits | 0.092 | 0.090 | 1.463 |
| 4 | sampler | 9.948 | 9.945 | 0.107 |
| 4 | other | 3.658 | 3.413 | 6.145 |
| 5 | perception | 62.861 | 62.399 | 62.973 |
| 5 | backbone | 6.254 | 6.203 | 12.227 |
| 5 | logits | 0.092 | 0.090 | 1.464 |
| 5 | sampler | 10.768 | 10.764 | 0.116 |
| 5 | other | 3.761 | 3.633 | 6.973 |

## Individual perception calls at four rows

| Request position within step | Calls | Wall mean ms | Main-thread CPU mean ms | CUDA span mean ms |
| --- | --- | --- | --- | --- |
| 1 | 350 | 12.981 | 12.926 | 13.005 |
| 2 | 350 | 12.513 | 12.490 | 12.534 |
| 3 | 350 | 12.478 | 12.409 | 12.500 |
| 4 | 350 | 12.511 | 12.385 | 12.533 |

Each scalar call has its own recorded wall/thread-CPU clocks and CUDA-event pair in the raw JSONL; individual positions for all 1–5-row cohorts are also retained in `bound_summary.json`.

## CUDA captures and the exposed GPU gaps

The next tables contain **matched profiled steps**, not the native capacity timings above. CUDA profiling slows the CPU launch path substantially: at rows 1/4, wall time rises from 29.83/70.32 ms (native means) to 41.00/112.62 ms. GPU-busy is the union of kernel intervals; phase GPU gaps are the phase CUDA-event span minus its attributed kernel-busy union. The total idle-in-step column clips the union to the CPU step interval. The 1-row and 4-row dedicated captures each have 20 productive steps; the N=2 capture contains only three actual 2-row steps, so that estimate has weaker coverage. All trace/timer step counts align and all GPU activities have launch correlations. Full kernel names are retained in `bound_summary.json`; table labels are abbreviated.

## Profiler totals (means, ms)

| Rows | Steps | Wall | Thread CPU | Kernel busy | Idle in CPU step | Host reads | Busy overlaps reads | Max idle gap | Gaps >10us |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 20 | 41.005 | 40.826 | 16.739 | 24.266 | 5.425 | 5.241 | 0.740 | 871.500 |
| 2 | 3 | 65.786 | 65.520 | 21.500 | 44.286 | 6.023 | 5.682 | 0.819 | 1655.000 |
| 3 | 18 | 88.976 | 88.531 | 26.389 | 62.587 | 6.912 | 6.515 | 0.746 | 2429.000 |
| 4 | 20 | 112.624 | 112.152 | 30.948 | 81.676 | 7.729 | 7.248 | 0.799 | 3222.000 |
| 5 | 20 | 135.281 | 134.536 | 35.614 | 99.667 | 8.814 | 8.244 | 0.872 | 3994.000 |

## Profiler phases (means)

| Rows | Phase | Wall ms | Thread CPU ms | Kernels | Kernel busy ms | CUDA span ms | GPU gap ms | CPU-op union ms | Host read ms | Graph kernels ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | perception | 23.956 | 23.935 | 1160.000 | 3.459 | 23.982 | 20.522 | 17.106 | 0.085 | 0.000 |
| 1 | backbone | 8.088 | 8.077 | 347.000 | 10.936 | 11.706 | 0.770 | 6.991 | 0.000 | 10.646 |
| 1 | logits | 0.139 | 0.138 | 3.000 | 1.529 | 1.534 | 0.005 | 0.055 | 0.000 | 0.000 |
| 1 | sampler | 5.427 | 5.426 | 2.000 | 0.007 | 0.125 | 0.118 | 5.353 | 5.341 | 0.000 |
| 1 | other | 3.432 | 3.250 | 20.000 | 0.808 | 3.713 | 2.905 | 0.628 | 0.000 | 0.000 |
| 2 | perception | 47.804 | 47.700 | 2320.000 | 7.453 | 47.854 | 40.402 | 34.755 | 0.142 | 0.000 |
| 2 | backbone | 8.431 | 8.426 | 355.000 | 11.005 | 11.900 | 0.896 | 7.043 | 0.000 | 10.592 |
| 2 | logits | 0.145 | 0.144 | 3.000 | 1.458 | 1.464 | 0.006 | 0.067 | 0.000 | 0.000 |
| 2 | sampler | 5.981 | 5.948 | 2.000 | 0.008 | 0.189 | 0.181 | 5.854 | 5.882 | 0.000 |
| 2 | other | 3.445 | 3.302 | 24.000 | 1.577 | 4.419 | 2.842 | 0.653 | 0.000 | 0.000 |
| 3 | perception | 69.434 | 69.112 | 3480.000 | 11.369 | 69.508 | 58.139 | 50.491 | 0.217 | 0.000 |
| 3 | backbone | 8.628 | 8.594 | 355.000 | 11.205 | 12.246 | 1.041 | 7.285 | 0.000 | 10.691 |
| 3 | logits | 0.147 | 0.145 | 3.000 | 1.459 | 1.465 | 0.006 | 0.062 | 0.000 | 0.000 |
| 3 | sampler | 6.798 | 6.795 | 2.000 | 0.008 | 0.167 | 0.159 | 6.701 | 6.695 | 0.000 |
| 3 | other | 4.002 | 3.884 | 28.000 | 2.348 | 5.644 | 3.296 | 0.781 | 0.000 | 0.000 |
| 4 | perception | 91.740 | 91.405 | 4640.000 | 15.009 | 91.838 | 76.829 | 66.715 | 0.287 | 0.000 |
| 4 | backbone | 8.817 | 8.777 | 355.000 | 11.354 | 12.465 | 1.111 | 7.448 | 0.000 | 10.742 |
| 4 | logits | 0.151 | 0.150 | 3.000 | 1.459 | 1.465 | 0.006 | 0.064 | 0.000 | 0.000 |
| 4 | sampler | 7.552 | 7.546 | 2.000 | 0.008 | 0.189 | 0.181 | 7.443 | 7.441 | 0.000 |
| 4 | other | 4.401 | 4.275 | 30.000 | 3.118 | 6.725 | 3.607 | 0.821 | 0.000 | 0.000 |
| 5 | perception | 113.177 | 112.588 | 5800.000 | 18.750 | 113.297 | 94.547 | 82.343 | 0.356 | 0.000 |
| 5 | backbone | 8.725 | 8.664 | 355.000 | 11.506 | 12.664 | 1.158 | 7.318 | 0.000 | 10.810 |
| 5 | logits | 0.156 | 0.152 | 3.000 | 1.460 | 1.466 | 0.006 | 0.064 | 0.000 | 0.000 |
| 5 | sampler | 8.573 | 8.571 | 2.000 | 0.008 | 0.207 | 0.198 | 8.452 | 8.457 | 0.000 |
| 5 | other | 4.686 | 4.562 | 33.000 | 3.890 | 7.706 | 3.817 | 0.880 | 0.000 | 0.000 |

## Weight-bandwidth estimates

| Rows | Backbone kernel ms | Weight bandwidth TB/s | Fraction of 1.79 TB/s | Logical-row TFLOP/s |
| --- | --- | --- | --- | --- |
| 1 | 10.936 | 1.411 | 0.788 | 1.411 |
| 2 | 11.005 | 1.402 | 0.783 | 2.804 |
| 3 | 11.205 | 1.377 | 0.769 | 4.130 |
| 4 | 11.354 | 1.359 | 0.759 | 5.435 |
| 5 | 11.506 | 1.341 | 0.749 | 6.703 |

## Top 15 kernels, N=1

| Kernel (abbreviated; full name in JSON) | Total ms | Calls |
| --- | --- | --- |
| std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false, true, true, false, 7, false, c | 128.588 | 2000 |
| void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8 | 78.520 | 1040 |
| std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false, true, true, false, 6, false, c | 47.489 | 1020 |
| void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8 | 11.069 | 1440 |
| void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat16, float, false>(int, float, c10::BFloat16 const*, c10::BFloat16 const*, c10::B | 9.600 | 2880 |
| std::enable_if<true, void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, true, true, true, false, 8, false, cublas | 8.234 | 980 |
| sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x64x64_stage4_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn | 6.597 | 960 |
| void cutlass::Kernel2<cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_64x2_tn_align8>(cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_64x2_tn_align8::Params) | 3.831 | 80 |
| std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false, true, true, false, 8, false, c | 3.250 | 960 |
| _selective_scan_update_kernel | 3.229 | 540 |
| void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul>, false>(int, at::native::CUDAFunctor_add<c1 | 3.045 | 2920 |
| void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::(anonymous namespace)::masked_fill_kernel(at::TensorIterator&, c10::S | 2.781 | 1440 |
| void cutlass::Kernel2<cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1_tn_align8>(cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1_tn_align8::Params) | 2.519 | 80 |
| void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::silu_kernel(at::TensorIteratorBase&)::{lambda()#1}::operator()() const::{la | 2.086 | 1440 |
| void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, float, __nv_bfloat16, false, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, true, fa | 1.936 | 1040 |

## CUDA APIs, N=1

| API | Total ms | Calls |
| --- | --- | --- |
| cudaMemcpyAsync | 121.116 | 2720 |
| cudaLaunchKernel | 61.524 | 21200 |
| cudaGraphLaunch | 10.222 | 640 |
| cuLaunchKernelEx | 5.169 | 1280 |
| cuLaunchKernel | 3.813 | 1500 |
| cudaLaunchKernelExC | 3.198 | 1040 |
| cudaFuncGetAttributes | 2.443 | 1000 |
| cudaStreamSynchronize | 0.609 | 160 |
| cudaEventRecordWithFlags | 0.501 | 266 |
| cudaDeviceGetAttribute | 0.497 | 1720 |
| cudaMemsetAsync | 0.339 | 60 |
| cudaFuncSetAttribute | 0.181 | 80 |
| cudaPeekAtLastError | 0.172 | 2000 |
| cudaStreamIsCapturing | 0.165 | 486 |
| cudaEventQuery | 0.102 | 116 |

## Top 15 kernels, N=4

| Kernel (abbreviated; full name in JSON) | Total ms | Calls |
| --- | --- | --- |
| void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x1_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x1_tn_align8:: | 120.543 | 1040 |
| void cutlass::Kernel2<cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1_tn_align8>(cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1_tn_align8::Params) | 86.976 | 1200 |
| std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false, true, true, false, 6, false, c | 69.010 | 3920 |
| void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8 | 47.728 | 5760 |
| void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat16, float, false>(int, float, c10::BFloat16 const*, c10::BFloat16 const*, c10::B | 41.102 | 11520 |
| std::enable_if<true, void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, true, true, true, false, 8, false, cublas | 35.261 | 3920 |
| std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false, true, true, false, 7, false, c | 31.265 | 3840 |
| void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8 | 29.045 | 40 |
| sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_f32_nhwckrsc_nhwc_tilesize64x64x64_stage4_warpsize2x2x1_g1_tensor16x8x16_execute_kernel__5x_cudnn | 28.965 | 3840 |
| std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false, true, true, false, 8, false, c | 13.975 | 3840 |
| void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul>, false>(int, at::native::CUDAFunctor_add<c1 | 13.583 | 11680 |
| void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::(anonymous namespace)::masked_fill_kernel(at::TensorIterator&, c10::S | 12.607 | 5760 |
| _selective_scan_update_kernel | 9.078 | 540 |
| void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::silu_kernel(at::TensorIteratorBase&)::{lambda()#1}::operator()() const::{la | 9.039 | 5760 |
| void at::native::(anonymous namespace)::conv_depthwise2d_forward_kernel_generic<c10::BFloat16, int>(torch::headeronly::detail::GenericPackedTensorAccessor<torch | 6.174 | 1920 |

## CUDA APIs, N=4

| API | Total ms | Calls |
| --- | --- | --- |
| cudaLaunchKernel | 236.997 | 83500 |
| cudaMemcpyAsync | 196.822 | 9640 |
| cuLaunchKernel | 15.445 | 6040 |
| cudaGraphLaunch | 14.668 | 640 |
| cudaLaunchKernelExC | 13.199 | 4160 |
| cudaFuncGetAttributes | 9.298 | 4000 |
| cuLaunchKernelEx | 5.804 | 1280 |
| cudaStreamSynchronize | 2.353 | 580 |
| cudaDeviceGetAttribute | 1.739 | 6200 |
| cudaEventRecordWithFlags | 0.921 | 424 |
| cudaPeekAtLastError | 0.698 | 8000 |
| cudaMemsetAsync | 0.495 | 120 |
| cudaStreamIsCapturing | 0.335 | 944 |
| cudaFuncSetAttribute | 0.184 | 80 |
| cudaEventQuery | 0.105 | 115 |

## Interpretation and bandwidth floor

There are **1,160 eager perception kernels per request**, versus roughly 347–355 backbone kernels per step. Perception has no CUDA graph kernels. At rows 1/4, the backbone's graph kernels occupy 10.65/10.74 ms: 64%/35% of thinker kernel-busy time, despite only about 0.51 ms per step inside the `cudaGraphLaunch` API at N=1. There are 32 graph launches per step. Graph kernels cover 26.0%/9.54% of the matched profiled step wall at rows 1/4; those percentages describe the profiled launch schedule. Backbone graph-kernel time is 97%/95% of its kernel-busy time; it is not represented by the earlier Python snapshot fraction. The per-request client-output function head remains outside the backbone/logits phases: its repeated GEMV contributes about 0.77 ms of extra GPU work per added row.

The checkpoint headers give 7,713,822,208 backbone-forward parameters, **15.428 GB of BF16 weights**; the embedding table is bypassed by `inputs_embeds`, and the LM/function heads are outside the forward phase. Its ideal weight-read floor at 1.79 TB/s is **8.62 ms**. Measured backbone kernel-busy times of 10.94–11.51 ms imply **1.34–1.41 TB/s (75–79% of peak)**, only 1.27–1.34 times that floor. The logical-row FLOP estimate is `2 × matrix parameters × rows / kernel time`; it excludes padding and small attention/SSM/convolution costs, so row 3 can understate actual padded arithmetic. Intensities of roughly 1–5 FLOP/byte and these bandwidth figures support a memory-bound backbone, rather than a large compute-bound operation. This is a weight-traffic estimate, not a hardware DRAM-byte counter; activation/state traffic and caching are omitted. The supplied approximately 19 GB figure corresponds closely to backbone plus both batched heads plus one separately published function head at row 1 (18.95 GB), rather than the forward phase alone.

`nsys` and `ncu` were absent in PATH and the searched CUDA/system tool locations on the actual compute node. DCGM 4.3 was available and used: `dcgm-fields.txt` records its supported profiling fields and `dcgm-n1.txt` retains 100 ms GR/SM/tensor/DRAM activity samples. Those counters combine all three stages, so they do not establish per-backbone DRAM bandwidth. Their low tensor activity supports only the broad small-batch observation.

## CPU execution, spin waiting, and the increment

The actual thinker context reports flags 24, whose scheduling mask is **Auto (0)**, not explicitly Spin or BlockingSync. More decisive than that setting, the native host-read sections consume almost exactly their full wall time as thread CPU: 7.649/7.645 ms at one row and 10.049/10.041 ms at four rows. These waits **spin**. In the CUDA trace they mostly appear inside `cudaMemcpyAsync`; counting only APIs named `Synchronize` would miss them. Auditing all D-to-H transfers and named sync APIs adds only 0.038/0.113 ms outside the explicit read ranges in the profiled 1/4-row captures. Other host-to-device copy API time includes CPU staging and is not automatically a GPU wait.

**Verdict.** The 1→4-row native mean increment is 13.50 ms/row: 12.60 ms (93.3%) is additional main-thread CPU outside the identified host reads, 0.80 ms (5.9%) is additional CPU in those spinning reads, and 0.10 ms (0.8%) is additional off-CPU time. The first category includes Python, PyTorch native setup/copies and driver dispatch, and is an upper bound on pure execution because undocumented waits cannot be fully excluded. Independently, kernel-busy grows by about 4.74 ms/row (35% of the wall increment); the remaining approximately 8.76 ms/row (65%) is exposed absence of thinker kernels, using profiled busy time as an estimate for native occupancy. These two budgets overlap: GPU work executes while the host dispatches, and sync waits overlap that GPU work. At 1/4 rows, CPU outside explicit reads is 74%/85% of native step wall, spinning reads are 26%/14%, and inferred thinker GPU-busy is 56%/44%. The dominant scaling cost is the serialized eager perception/launch path, with a smaller additional memory-bound function-head cost; the approximately 11 ms bandwidth-bound backbone is mostly fixed per step. Perception's GPU work is a mix of small normalization, GEMM and convolution kernels; no per-kernel hardware counters establish a pure compute-versus-memory classification for that minority of the increment.

## Overhead and limits

The required N=1 existing-engine-timer comparison was 29.324 ms p50 with `CAP_PROF_DIR` unset versus 30.074 ms in the clean enabled run: **+0.750 ms, +2.56%**. An earlier enabled run before any CUDA profiling measured 29.122 ms (−0.69% versus that control). These are observed run/restart differences, not an isolated statistical estimate of intrinsic overhead. Event queries/configuration/JSON draining run just outside the existing engine timer, so that A/B does not cover every collector CPU cycle. Timer mode adds no device synchronization.

A CUDA-profiler preflight was followed by 1-row perception times around 16.2 ms, versus 13.2 ms before it. A fresh server returned them to about 13.8 ms; subsequent clean row-conditioned means were 12.6–13.5 ms/request. The cause of that residual perturbation was not isolated. Consequently **all primary native timing points were repeated in a fresh process before any torch.profiler use**, and the preflight/older timer points are excluded from the primary curve. CPU+CUDA profiling itself greatly expands dispatch gaps and changes the amount of work completed before a host read. Profiled GPU-busy durations are useful workload measurements, but subtracting them from native CUDA spans is an approximation; the report does not present profiled idle gaps as native capacity behavior. The thread clock identifies off-CPU time, not pure Python interpreter time, and Auto-mode spin waits remain CPU time.

The initial control validation accidentally counted both merged and worker CSVs; it was corrected against the single merged session row without rerunning or changing the data. The original validation log and repair record remain on the cluster. GPU, CPU and profiling conclusions use one GPU type and a short, seeded audio workload; there is no claim of universal model throughput.

## Batched perception and upstream history

Nemotron defines `preprocess_batch(req_ids, model_intermediate_buffer, device)` and commits independent cached frames once per `source_input_seq`. Its scalar path then reuses each committed frame. MRv2 dispatches its newer prefill/decode hooks but does not call this legacy generic hook for Nemotron, leaving every decode row on the scalar path. The coordinator's source-history review identifies removal of the V1 generic call (around line 1776 of `vllm_omni/worker/gpu_model_runner.py` at `709dc427^`) in PR **#10365 / commit `709dc427`**. The cap copy has no Git metadata, so this history attribution is supplied by that review; the present missing-hook path and existing batch implementation were inspected directly here. MiniCPM-o and Breeze supply examples of MRv2 adapters, as noted by the coordinator.

`counterfactual.patch` wires the existing hook once for all eligible one-token rows, behind `CAP_BATCH_PERCEPTION=1`, then retains scalar fusion. Duplex one-token appends are tagged as prefill by MRv2, so filtering out prefill rows silently disables this route; the corrected patch includes them. The audit proves one batch call with N entries followed by N scalar cache hits, with no scalar frame recomputation. The earlier 1,700/1,700 token match came from a no-op guard and is invalid as batching validation.

The genuinely batched fixed-input run changed 164/1,700 token positions (9.65%), but a fresh scalar-versus-scalar control also changes 50/1,700 (2.94%), involving the same two sessions. Offline tests then evolved independent perception caches for 375 frames in aligned and mixed-age streams. Repeated scalar is bit-exact; mixed-utterance batch-four and an independent duplicate-row batch-four reference are bit-exact at all 1,500 aligned positions. BF16 encoder inputs match exactly, while batch-shape-dependent encoder output rounding produces projected-frame cosine as low as 0.9951. Cache lengths match and error decreases rather than accumulating. With BF16-quantized weights widened to FP32 and TF32 disabled, scalar/batched minimum cosine is 0.99999999999596 aligned and 0.99999999999335 mixed, with maximum absolute error below 6e-7 over all 375 frames. These controls support mathematical correctness of the hook and supersede the initial token-only stop interpretation; they do not promise bit-identical greedy decoding.

After the coordinator approved the measured numerical reference, native patched timings reached approximately **34.68 ms at four actual rows** and **41.84 ms at eight**, versus the original scalar four-row 70.21 ms. The patched endpoint increment is approximately **1.4 ms/row for rows 1–4** and **1.6 ms/row for rows 1–8**, compared with the scalar 13.54 ms/row. Batched perception itself stays near 14–15 ms across those rows, directly supporting amortization of the eager dispatch cost. Sampler waiting and per-request publication-head work remain. In the fresh ceiling-24 four-row control, mean wall time drops from 70.65 to 34.79 ms and main-thread CPU from 70.34 to 34.62 ms, while CPU inside identified host reads stays essentially unchanged (9.96 versus 10.11 ms). CPU outside those reads drops from 60.38 to 24.51 ms: the 35.87 ms reduction matches the 35.86 ms wall-time saving. This supports dispatch amortization rather than removal of GPU-sync waiting as the source of the gain; CPU outside explicit reads remains an upper bound on pure execution. Fresh matched capacity, detailed phase tables and offline reply-audio comparisons are documented in [PERF.md](PERF.md); capacity is established separately from this step-time improvement. The completed 120 s random-phase study passes all calls at N=4 scalar and N=8 batched in both checked seeds; aligned traffic fails at those respective points. At patched N=10 the thinker still sustains 12.5 frames/s/session, while talker and codec fall to about 11.0; the talker’s full ten-row p50 is 89.17 ms, and its queue grows by 1,740 frames beyond the known 37-frame startup queue per session. The limiting service stage has therefore moved to the talker under this workload. The GPU/CPU/wait split inside that stage was not profiled here.

## Artifacts and reproduction

Compact evidence: [bound_summary.json](bound_summary.json), [model_size_summary.json](model_size_summary.json), [patch_manifest.json](patch_manifest.json), and the reversible [prof.patch](prof.patch). [analyze_bound.py](analyze_bound.py) reduces correlation-attributed traces and [render_tables.py](render_tables.py) renders the tables. The raw `servers/instrumented-clean/prof/clean-profiler-n{1,2,3,4,5}-30210.chrome.json` captures remain on the cluster, along with per-call timing JSONL, input schedules, warm metadata, sampler files, validation records and cleanup records.

For the original measurement on fresh raw directories, reserve one owned GPU plus a same-node CPU-only client allocation, set the documented Slurm PATH/SLURM_CONF, apply `prof.patch` only in `vllm-omni-cap`, and execute `run_bound.py CLIENT_JOB --clean` inside the GPU allocation. It uses the existing serving/warm/load tools. Run `analyze_bound.py RAW_ROOT` and `render_tables.py RAW_ROOT` afterward. The counterfactual patch applies on top of the profiling patch and must be reverted first when restoring source. No commits or external publications were made.

The original profiling allocation was cancelled and restored, as recorded by [source_restoration.json](source_restoration.json) and [resource_cleanup.json](resource_cleanup.json). The later, explicitly authorized single-GPU three-hour allocation completed numerical controls, performance and offline audio checks in 119.88 min, then cancelled GPU job 74285 and CPU-only job 74286. [allocation_cleanup.json](allocation_cleanup.json) verifies all original source hashes and removal of the instrumentation module; [resource_audit.json](resource_audit.json) records a maximum of one account GPU across 294 audits. No resubmission or commits occurred. Detailed final coverage and checks are in [verification.json](verification.json).
