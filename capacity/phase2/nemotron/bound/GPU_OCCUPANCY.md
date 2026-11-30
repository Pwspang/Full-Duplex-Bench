| Capture | Device busy / idle % | Thinker / talker / codec busy % | Backbone BW % (thinker / talker) | Compute % (thinker BF16 / talker FP32) |
|---|---:|---:|---:|---:|
| patched-n8 | 81.71 / 18.29 | 43.49 / 53.72 / 16.39 | 67.07 / 24.60 | 1.53 / 1.32 |
| patched-n10 | 82.29 / 17.71 | 45.73 / 53.83 / 11.44 | 65.99 / 25.43 | 1.91 / 1.98 |
| scalar-n4 | 46.51 / 53.49 | 26.51 / 18.49 / 6.69 | 75.80 / 41.56 | 1.24 / 0.92 |

At the tested capacity points, the profiled device is 81.7% busy at patched N=8 and 82.3% at N=10, versus 46.5% for scalar N=4. About 97% of patched idle time lies in sub-millisecond gaps; none exceeds 5 ms. The N=10 talker now carries a large per-request FP32 MoG graph workload: 13,824 kernels and 39 graph launches per ten-row step; 43.8 of its 57.5 ms of profiled kernel-busy time belongs to MoG postprocessing. Its adjacent native timer window has 84.47 ms mean wall time, 33.34 ms main-thread CPU, and 51.13 ms off-CPU time; GPU/output synchronization is material. The backbones reach about 66% (BF16 thinker) and 25% (FP32 talker) of the bandwidth specification, with useful compute below 2% of their dtype peaks. These are profiled occupancy figures: native nvidia-smi is 94–95%, falling to 84–85% during CUPTI, so 18% is not a precise estimate of native idle time.

All occupancy percentages above describe **CUPTI-profiled execution**. Busy means at least one recorded kernel interval is open; it does not measure SM utilization. Backbone BW/FLOP percentages are model-based estimates while those kernels run, and do not describe the whole device. Per-stage busy percentages overlap under MPS and must not be added.

The replacement used GPU job 74299 and CPU-only client job 74300, one GPU on node07, 16 server physical cores plus separate client physical cores, MPS 100%, and the existing ceiling-12 deployment. Serving, phase-1 warm-up, and loadgen tools were reused: fdb_clips, random phase, seed 1, no jitter, four client workers, 95 seconds of real input and four seconds of paced-zero drain. Each case used a fresh server, throwaway N=1/target-N warm-up, a 12-second timer-only native window, then one ten-second CPU+CUDA profiler per stage engine. No other profiler ran.

**patched-n8: device timeline and clock validation.**

The common window is 9.387 s, epoch μs [1796021195383262.500, 1796021204770615.000], trimming 250 ms from both ends of the three-process intersection. Kineto baseTimeNanoseconds plus event timestamps align with independent per-step epoch/monotonic markers: stage 0, median error 18.43 μs, maximum 240.38 μs; stage 1, median error 19.71 μs, maximum 32.51 μs; stage 2, median error 10.75 μs, maximum 278.53 μs.
Causal same-frame checks: 0->1: 619 matching frames, 0 violations beyond 0.1 ms; 1->2: 923 matching frames, 0 violations beyond 0.1 ms.
nvidia-smi utilization over the identical window: 83.67% mean (93 samples), versus 81.71% kernel union. MPS time with exactly one/two/three stage processes busy: 52.70% / 26.14% / 2.87%.
Total kernel-idle time 1717.06 ms; gaps >1 ms: 25, totaling 55.39 ms; gaps >5 ms: 0, totaling 0.00 ms. Gap p50/p95/max: 0.0003/0.0158/3.9325 ms.

Native nvidia-smi utilization: 93.96%; profiled utilization: 83.67%. Minimum session age at the common capture start: 39.91 s.

| Stage | Native p50 ms | Profiled p50 ms | Change % | Profiled mean wall / thread CPU / kernel busy ms | Kernels / step | Graph GPU share % |
|---|---:|---:|---:|---:|---:|---:|
| Thinker | 38.05 | 53.50 | 40.59 | 53.55 / 52.90 / 24.31 | 1735.1 | 49.23 |
| Talker | 38.39 | 71.81 | 87.04 | 69.10 / 43.45 / 38.32 | 9230.1 | 82.40 |
| Codec | 13.35 | 10.01 | -25.03 | 12.15 / 12.01 / 7.38 | 338.0 | 0.00 |

These aggregate p50 changes include changes in batch composition. Actual-row conditioning follows; native latency is from the existing service trace with phase timing and CUPTI both off, at session ages 15 s until 0.5 s before timer-only sampling. Native thread CPU and phase details come from the subsequent 12-second timer-only window. CPU time can include spinning CUDA waits.

| Stage / rows | Steps profiled | Native / profiled wall p50 ms | Main-thread CPU mean ms | Kernel busy mean ms | Kernels / step | Main-thread sync API mean ms |
|---|---:|---:|---:|---:|---:|---:|
| 0 / 4 | 22 | 38.17 / 50.85 | 50.39 | 22.82 | 1712.0 | 8.63 |
| 0 / 5 | 67 | 39.33 / 52.65 | 52.40 | 23.73 | 1727.0 | 9.60 |
| 0 / 6 | 36 | 39.69 / 53.74 | 53.06 | 24.70 | 1741.0 | 10.58 |
| 0 / 7 | 42 | — / 55.46 | 54.85 | 25.70 | 1755.0 | 11.70 |
| 1 / 4 | 3 | 38.60 / 43.61 | 29.82 | 24.12 | 5722.7 | 0.61 |
| 1 / 5 | 30 | 44.52 / 54.62 | 36.96 | 29.48 | 7100.1 | 3.81 |
| 1 / 6 | 22 | 53.44 / 62.82 | 42.04 | 34.86 | 8448.5 | 4.14 |
| 1 / 7 | 40 | — / 78.14 | 46.37 | 41.90 | 9796.0 | 4.26 |
| 1 / 8 | 36 | — / 79.39 | 47.61 | 45.00 | 11146.2 | 0.81 |
| 2 / 1 | 41 | 12.78 / 8.68 | 11.41 | 7.44 | 278.0 | 5.20 |
| 2 / 2 | 19 | 12.67 / 8.77 | 11.06 | 6.31 | 311.0 | 4.16 |
| 2 / 3 | 23 | 12.72 / 9.00 | 10.96 | 6.76 | 325.0 | 3.99 |
| 2 / 4 | 30 | 14.12 / 9.58 | 10.92 | 6.65 | 347.0 | 3.66 |
| 2 / 5 | 27 | 20.34 / 13.28 | 13.64 | 8.20 | 357.0 | 5.92 |
| 2 / 6 | 28 | 11.16 / 9.90 | 11.40 | 6.95 | 367.0 | 3.43 |
| 2 / 7 | 23 | — / 10.57 | 12.26 | 6.89 | 377.0 | 3.87 |
| 2 / 8 | 16 | — / 16.66 | 16.13 | 10.80 | 387.0 | 7.10 |

Native main-thread CPU per step mean: stage 0 36.34 ms, stage 1 16.28 ms, stage 2 12.28 ms. Context flags have scheduling bits `flags & 7 == 0` (CUDA Auto) in all three stages; thread CPU includes spin waits, while off-CPU time includes blocking and descheduling.

Timer-only native phase means (wall / main-thread CPU ms), sampled before CUPTI: stage 0: sampler 11.91/11.91, backbone 6.25/6.20, logits 0.09/0.09, perception_batch 14.80/14.63, perception 0.35/0.34; stage 1: postprocess 0.76/0.76, backbone 5.04/5.00, preprocess 8.16/8.09, logits 0.07/0.06; codec has no inner phase hook.

| Stage / phase | Exclusive host wall ms | Main-thread CPU ms | Kernel busy ms | Kernels / step |
|---|---:|---:|---:|---:|
| 0 / backbone | 9.26 | 9.18 | 12.85 | 355.0 |
| 0 / logits | 0.16 | 0.16 | 1.50 | 3.0 |
| 0 / other | 5.27 | 5.01 | 4.38 | 35.6 |
| 0 / perception | 0.89 | 0.87 | 0.06 | 39.1 |
| 0 / perception_batch | 27.64 | 27.36 | 5.51 | 1300.3 |
| 0 / sampler | 10.32 | 10.31 | 0.01 | 2.0 |
| 1 / backbone | 7.03 | 6.93 | 5.40 | 336.4 |
| 1 / logits | 0.13 | 0.13 | 0.01 | 6.0 |
| 1 / other | 28.89 | 3.76 | 0.04 | 17.8 |
| 1 / postprocess | 8.36 | 8.32 | 27.55 | 7558.4 |
| 1 / preprocess | 24.69 | 24.30 | 5.31 | 1311.5 |
| 2 / other | 12.15 | 12.01 | 7.38 | 338.0 |

Talker process-wide CUDA waits, including its non-main output thread: cudaEventSynchronize 24.49 ms per call (141 calls); cudaStreamSynchronize 0.04 ms per call (9273 calls). The row table counts main-thread APIs only; these process-wide waits can overlap the main engine step and GPU work.

Host phase times are exclusive if annotations nest. Kernel phases follow the launching CPU operation via CUPTI correlation IDs and the innermost phase annotation; asynchronous kernel execution can overlap host phases. Step CPU, kernel time, and synchronization time overlap and are not an additive decomposition.

| Backbone | Forward weights GB (0: BF16; 1: FP32) | Kernel busy ms / step | Weight-read floor ms | Weight BW TB/s (% of 1.79) | Logical TFLOP/s (% of dtype peak) |
|---|---:|---:|---:|---:|---:|
| 0 | 15.4276 | 12.850 | 8.619 | 1.201 (67.1%) | 6.707 (1.53%) |
| 1 | 2.3787 | 5.403 | 1.329 | 0.440 (24.6%) | 1.448 (1.32%) |

Largest device-kernel gaps and overlapping CPU activity (inclusive annotation/runtime overlap, not exclusive CPU execution):

- 3.933 ms at epoch μs 1796021204221750.250: stage 0: aten::fill_ (0.022 ms), cudaEventQuery (0.014 ms), cudaLaunchKernel (0.014 ms); stage 1: cudaEventSynchronize (0.439 ms), aten::to (0.048 ms), cudaEventQuery (0.016 ms); stage 2: cudaEventRecordWithFlags (0.015 ms), cudaStreamIsCapturing (0.003 ms).
- 3.854 ms at epoch μs 1796021197839123.250: stage 0: aten::fill_ (0.023 ms), cudaLaunchKernel (0.015 ms), cudaEventQuery (0.014 ms); stage 1: cudaEventSynchronize (0.072 ms), cudaEventQuery (0.034 ms), cudaEventRecordWithFlags (0.013 ms); stage 2: aten::slice (0.020 ms), cudaEventRecordWithFlags (0.009 ms), aten::as_strided (0.006 ms).
- 3.584 ms at epoch μs 1796021202000716.000: stage 0: cudaEventQuery (0.017 ms), cudaEventRecordWithFlags (0.009 ms), cudaEventElapsedTime (0.008 ms); stage 1: cudaEventSynchronize (0.043 ms), cudaEventQuery (0.015 ms), aten::to (0.014 ms); stage 2: aten::slice (0.029 ms), cuLaunchKernelEx (0.018 ms), cudaEventRecordWithFlags (0.009 ms).

Top 5 thinker kernels by summed GPU duration (entire process capture):

| Kernel | Calls | GPU ms |
|---|---:|---:|
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x1_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616ge … 2_64x1_tn_align8::Params)` | 9393 | 1173.701 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1_tn_align8>(cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1_tn_align8::Params)` | 10740 | 877.192 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false,  … d<__nv_bfloat16>, float>)` | 1007 | 771.954 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616g … _128x2_tn_align8::Params)` | 17721 | 447.691 |
| `_selective_scan_update_kernel` | 4833 | 115.929 |

Top 15 talker kernels by summed GPU duration (entire process capture):

| Kernel | Calls | GPU ms |
|---|---:|---:|
| `void at::native::(anonymous namespace)::indexSelectSmallIndex<float, long, unsigned int, 2, 2, -2>(at::cuda::detail::TensorInfo<fl …  int, unsigned int, long)` | 202966 | 556.416 |
| `void gemv2T_kernel_val<int, int, float, float, float, float, 128, 16, 4, 4, false, false, cublasGemvParamsEx<int, cublasGemvTensor … t>, float>, float, float)` | 27694 | 520.417 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>, false>(int, at::nati … , std::array<char*, 3ul>)` | 266735 | 429.834 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float, float, false, true, true, false, 7, fa … edBatched<float>, float>)` | 47998 | 384.999 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorItera … const&)::{lambda(int)#1})` | 6986 | 353.743 |
| `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 8, 9, false, cublasGemvTensorStridedBatched<float const>, cublasGemvTensorStridedBatch … edBatched<float>, float>)` | 11514 | 353.233 |
| `batch_matmul_kernel` | 9230 | 274.446 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at:: … const&)::{lambda(int)#1})` | 57156 | 162.034 |
| `void cutlass::Kernel2<cutlass_80_simt_sgemm_128x32_8x5_tn_align1>(cutlass_80_simt_sgemm_128x32_8x5_tn_align1::Params)` | 4659 | 161.662 |
| `kernel_unified_attention` | 3948 | 159.562 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_impl<float, float>(a … , std::array<char*, 2ul>)` | 66436 | 153.336 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char*, 2ul>, false>(int, at … , std::array<char*, 2ul>)` | 84876 | 141.938 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int,  … signed int, float, 4, 4>)` | 37823 | 133.850 |
| `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 6, 7, false, cublasGemvTensorStridedBatched<float const>, cublasGemvTensorStridedBatch … edBatched<float>, float>)` | 4961 | 129.271 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::ArgMinOps<float>, unsigned int, long, 4, 4> >(at::n … nsigned int, long, 4, 4>)` | 28613 | 117.088 |

Top 5 codec kernels by summed GPU duration (entire process capture):

| Kernel | Calls | GPU ms |
|---|---:|---:|
| `void precomputed_convolve_sgemm<float, int, 512, 6, 7, 4, 3, 5, 1, false>(int, int, int, float const*, int, float*, float const*,  … nst*, float const*, int*)` | 2764 | 813.317 |
| `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, false, false, true>(int, int, int, float const*, int, float … t*, bool, bool, int, int)` | 302 | 234.885 |
| `void implicit_convolve_sgemm<float, float, int, 1024, 5, 5, 3, 3, 3, 1, false, false, true>(int, int, int, float const*, int, floa … t*, bool, bool, int, int)` | 982 | 202.908 |
| `void cudnn::detail::dgrad_engine<float, 512, 6, 5, 3, 3, 3, false>(int, int, int, float const*, int, float const*, int, float*, ke … nt, float, int, int, int)` | 660 | 72.903 |
| `void precomputed_convolve_sgemm<float, int, 128, 6, 7, 3, 3, 5, 1, false>(int, int, int, float const*, int, float*, float const*,  … nst*, float const*, int*)` | 132 | 47.177 |

**patched-n10: device timeline and clock validation.**

The common window is 9.417 s, epoch μs [1796021602917843.500, 1796021612335113.250], trimming 250 ms from both ends of the three-process intersection. Kineto baseTimeNanoseconds plus event timestamps align with independent per-step epoch/monotonic markers: stage 0, median error 17.15 μs, maximum 270.85 μs; stage 1, median error 22.53 μs, maximum 209.15 μs; stage 2, median error 12.42 μs, maximum 266.75 μs.
Causal same-frame checks: 0->1: 194 matching frames, 0 violations beyond 0.1 ms; 1->2: 930 matching frames, 0 violations beyond 0.1 ms.
nvidia-smi utilization over the identical window: 85.14% mean (94 samples), versus 82.29% kernel union. MPS time with exactly one/two/three stage processes busy: 55.09% / 25.68% / 1.51%.
Total kernel-idle time 1667.70 ms; gaps >1 ms: 15, totaling 48.55 ms; gaps >5 ms: 0, totaling 0.00 ms. Gap p50/p95/max: 0.0003/0.0152/4.0090 ms.

Native nvidia-smi utilization: 94.69%; profiled utilization: 85.14%. Minimum session age at the common capture start: 39.88 s.

| Stage | Native p50 ms | Profiled p50 ms | Change % | Profiled mean wall / thread CPU / kernel busy ms | Kernels / step | Graph GPU share % |
|---|---:|---:|---:|---:|---:|---:|
| Thinker | 38.40 | 54.35 | 41.54 | 54.42 / 53.77 / 25.94 | 1756.0 | 46.26 |
| Talker | 83.34 | 102.63 | 23.14 | 99.19 / 56.94 / 54.94 | 13226.4 | 83.17 |
| Codec | 11.21 | 9.96 | -11.15 | 11.18 / 10.97 / 6.53 | 352.1 | 0.00 |

These aggregate p50 changes include changes in batch composition. Actual-row conditioning follows; native latency is from the existing service trace with phase timing and CUPTI both off, at session ages 15 s until 0.5 s before timer-only sampling. Native thread CPU and phase details come from the subsequent 12-second timer-only window. CPU time can include spinning CUDA waits.

| Stage / rows | Steps profiled | Native / profiled wall p50 ms | Main-thread CPU mean ms | Kernel busy mean ms | Kernels / step | Main-thread sync API mean ms |
|---|---:|---:|---:|---:|---:|---:|
| 0 / 6 | 50 | 39.53 / 53.15 | 52.73 | 25.00 | 1741.0 | 10.75 |
| 0 / 7 | 59 | — / 54.08 | 53.52 | 25.87 | 1755.0 | 11.70 |
| 0 / 8 | 47 | — / 55.24 | 54.77 | 26.63 | 1768.0 | 12.42 |
| 0 / 9 | 9 | — / 56.49 | 55.86 | 28.12 | 1783.0 | 13.69 |
| 1 / 6 | 1 | — / 75.53 | 43.57 | 37.14 | 8444.0 | 7.76 |
| 1 / 7 | 4 | — / 78.27 | 43.36 | 40.97 | 9791.0 | 2.00 |
| 1 / 8 | 12 | 71.48 / 86.26 | 49.27 | 45.64 | 11143.8 | 3.64 |
| 1 / 9 | 1 | 78.66 / 89.11 | 51.16 | 51.30 | 12493.0 | 0.83 |
| 1 / 10 | 74 | 84.47 / 103.89 | 59.18 | 57.50 | 13824.3 | 4.82 |
| 2 / 1 | 27 | 9.16 / 8.69 | 9.76 | 5.80 | 278.0 | 3.59 |
| 2 / 2 | 16 | 11.79 / 8.99 | 10.28 | 6.37 | 311.0 | 3.75 |
| 2 / 3 | 11 | 13.00 / 9.29 | 11.43 | 6.25 | 325.0 | 4.27 |
| 2 / 4 | 17 | 12.01 / 9.92 | 12.37 | 7.46 | 347.0 | 5.19 |
| 2 / 5 | 15 | 11.51 / 9.27 | 10.81 | 6.19 | 357.0 | 3.33 |
| 2 / 6 | 15 | 10.18 / 10.09 | 10.68 | 6.22 | 367.0 | 2.69 |
| 2 / 7 | 7 | 9.88 / 9.42 | 9.97 | 6.24 | 377.0 | 2.14 |
| 2 / 8 | 15 | 10.94 / 11.15 | 12.25 | 7.38 | 387.0 | 3.84 |
| 2 / 9 | 25 | 10.33 / 10.08 | 11.04 | 6.92 | 397.0 | 2.71 |
| 2 / 10 | 17 | 16.45 / 11.02 | 11.41 | 6.48 | 407.0 | 2.22 |

Native main-thread CPU per step mean: stage 0 37.90 ms, stage 1 33.32 ms, stage 2 12.76 ms. Context flags have scheduling bits `flags & 7 == 0` (CUDA Auto) in all three stages; thread CPU includes spin waits, while off-CPU time includes blocking and descheduling.

Timer-only native phase means (wall / main-thread CPU ms), sampled before CUPTI: stage 0: sampler 12.85/12.85, backbone 6.18/6.11, logits 0.09/0.08, perception_batch 15.21/14.99, perception 0.43/0.43; stage 1: postprocess 1.66/1.66, backbone 4.77/4.67, preprocess 24.00/23.56, logits 0.07/0.07; codec has no inner phase hook.

| Stage / phase | Exclusive host wall ms | Main-thread CPU ms | Kernel busy ms | Kernels / step |
|---|---:|---:|---:|---:|
| 0 / backbone | 8.94 | 8.83 | 13.06 | 355.0 |
| 0 / logits | 0.15 | 0.15 | 1.50 | 3.0 |
| 0 / other | 5.25 | 5.03 | 5.56 | 40.0 |
| 0 / perception | 1.05 | 1.03 | 0.08 | 49.6 |
| 0 / perception_batch | 27.21 | 26.90 | 5.73 | 1306.4 |
| 0 / sampler | 11.82 | 11.81 | 0.01 | 2.0 |
| 1 / backbone | 6.73 | 6.59 | 5.23 | 314.2 |
| 1 / logits | 0.14 | 0.14 | 0.01 | 6.0 |
| 1 / other | 46.02 | 4.69 | 0.04 | 18.0 |
| 1 / postprocess | 10.77 | 10.69 | 41.99 | 10969.4 |
| 1 / preprocess | 35.54 | 34.82 | 7.68 | 1918.8 |
| 2 / other | 11.18 | 10.97 | 6.53 | 352.1 |

Talker process-wide CUDA waits, including its non-main output thread: cudaEventSynchronize 40.48 ms per call (99 calls); cudaStreamSynchronize 0.04 ms per call (9625 calls). The row table counts main-thread APIs only; these process-wide waits can overlap the main engine step and GPU work.

Host phase times are exclusive if annotations nest. Kernel phases follow the launching CPU operation via CUPTI correlation IDs and the innermost phase annotation; asynchronous kernel execution can overlap host phases. Step CPU, kernel time, and synchronization time overlap and are not an additive decomposition.

| Backbone | Forward weights GB (0: BF16; 1: FP32) | Kernel busy ms / step | Weight-read floor ms | Weight BW TB/s (% of 1.79) | Logical TFLOP/s (% of dtype peak) |
|---|---:|---:|---:|---:|---:|
| 0 | 15.4276 | 13.060 | 8.619 | 1.181 (66.0%) | 8.375 (1.91%) |
| 1 | 2.3787 | 5.226 | 1.329 | 0.455 (25.4%) | 2.174 (1.98%) |

Largest device-kernel gaps and overlapping CPU activity (inclusive annotation/runtime overlap, not exclusive CPU execution):

- 4.009 ms at epoch μs 1796021606744367.250: stage 0: aten::fill_ (0.021 ms), cudaEventQuery (0.016 ms), cudaLaunchKernel (0.013 ms); stage 1: cudaEventSynchronize (0.095 ms), cudaEventQuery (0.029 ms), cudaEventElapsedTime (0.013 ms); stage 2: cudaEventRecordWithFlags (0.012 ms), cudaStreamIsCapturing (0.002 ms).
- 4.004 ms at epoch μs 1796021611384393.500: stage 0: aten::fill_ (0.021 ms), cudaLaunchKernel (0.013 ms), cudaEventQuery (0.013 ms); stage 1: cudaEventSynchronize (0.066 ms), cudaEventQuery (0.024 ms), cudaEventElapsedTime (0.009 ms); stage 2: cudaEventRecordWithFlags (0.012 ms), cudaStreamIsCapturing (0.002 ms).
- 3.891 ms at epoch μs 1796021604938982.250: stage 0: cudaEventQuery (0.015 ms), cudaEventRecordWithFlags (0.010 ms), aten::select (0.008 ms); stage 1: cudaEventQuery (0.028 ms), cudaEventElapsedTime (0.012 ms), cudaEventRecordWithFlags (0.011 ms); stage 2: aten::slice (0.039 ms), cuLaunchKernelEx (0.027 ms), aten::as_strided (0.011 ms).

Top 5 thinker kernels by summed GPU duration (entire process capture):

| Kernel | Calls | GPU ms |
|---|---:|---:|
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x1_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616ge … 2_64x1_tn_align8::Params)` | 9327 | 1157.667 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false,  … d<__nv_bfloat16>, float>)` | 1255 | 963.330 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1_tn_align8>(cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1_tn_align8::Params)` | 10560 | 862.814 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616g … _128x2_tn_align8::Params)` | 17424 | 442.367 |
| `_selective_scan_update_kernel` | 4752 | 141.604 |

Top 15 talker kernels by summed GPU duration (entire process capture):

| Kernel | Calls | GPU ms |
|---|---:|---:|
| `void at::native::(anonymous namespace)::indexSelectSmallIndex<float, long, unsigned int, 2, 2, -2>(at::cuda::detail::TensorInfo<fl …  int, unsigned int, long)` | 206445 | 589.757 |
| `void gemv2T_kernel_val<int, int, float, float, float, float, 128, 16, 4, 4, false, false, cublasGemvParamsEx<int, cublasGemvTensor … t>, float>, float, float)` | 28200 | 556.699 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>, false>(int, at::nati … , std::array<char*, 3ul>)` | 271620 | 453.267 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float, float, false, true, true, false, 7, fa … edBatched<float>, float>)` | 48880 | 412.830 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorItera … const&)::{lambda(int)#1})` | 7743 | 372.095 |
| `batch_matmul_kernel` | 9400 | 301.604 |
| `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 6, 7, false, cublasGemvTensorStridedBatched<float const>, cublasGemvTensorStridedBatch … edBatched<float>, float>)` | 10350 | 283.767 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at:: … const&)::{lambda(int)#1})` | 58130 | 170.041 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_impl<float, float>(a … , std::array<char*, 2ul>)` | 67630 | 162.678 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char*, 2ul>, false>(int, at … , std::array<char*, 2ul>)` | 86380 | 148.801 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int,  … signed int, float, 4, 4>)` | 38490 | 140.120 |
| `kernel_unified_attention` | 2772 | 132.247 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::ArgMinOps<float>, unsigned int, long, 4, 4> >(at::n … nsigned int, long, 4, 4>)` | 29140 | 124.513 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<float>, std::array<char*, 1ul>, false>(int, at::native:: … , std::array<char*, 1ul>)` | 13447 | 121.642 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float … signed int, float, 4, 4>)` | 29140 | 114.613 |

Top 5 codec kernels by summed GPU duration (entire process capture):

| Kernel | Calls | GPU ms |
|---|---:|---:|
| `void precomputed_convolve_sgemm<float, int, 512, 6, 7, 4, 3, 5, 1, false>(int, int, int, float const*, int, float*, float const*,  … nst*, float const*, int*)` | 2370 | 604.329 |
| `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, false, false, true>(int, int, int, float const*, int, float … t*, bool, bool, int, int)` | 196 | 131.439 |
| `void implicit_convolve_sgemm<float, float, int, 1024, 5, 5, 3, 3, 3, 1, false, false, true>(int, int, int, float const*, int, floa … t*, bool, bool, int, int)` | 656 | 114.552 |
| `void cudnn::detail::dgrad_engine<float, 512, 6, 5, 3, 3, 3, false>(int, int, int, float const*, int, float const*, int, float*, ke … nt, float, int, int, int)` | 522 | 55.945 |
| `void at::native::(anonymous namespace)::indexSelectSmallIndex<float, long, unsigned int, -1, -1, -1>(at::cuda::detail::TensorInfo< …  int, unsigned int, long)` | 4526 | 29.653 |

**scalar-n4: device timeline and clock validation.**

The common window is 9.392 s, epoch μs [1796022002400148.750, 1796022011792078.000], trimming 250 ms from both ends of the three-process intersection. Kineto baseTimeNanoseconds plus event timestamps align with independent per-step epoch/monotonic markers: stage 0, median error 17.66 μs, maximum 233.47 μs; stage 1, median error 11.52 μs, maximum 231.94 μs; stage 2, median error 9.73 μs, maximum 229.89 μs.
Causal same-frame checks: 0->1: 188 matching frames, 0 violations beyond 0.1 ms; 1->2: 337 matching frames, 0 violations beyond 0.1 ms.
nvidia-smi utilization over the identical window: 50.95% mean (94 samples), versus 46.51% kernel union. MPS time with exactly one/two/three stage processes busy: 41.42% / 5.01% / 0.08%.
Total kernel-idle time 5023.79 ms; gaps >1 ms: 82, totaling 226.81 ms; gaps >5 ms: 0, totaling 0.00 ms. Gap p50/p95/max: 0.0055/0.0278/3.9183 ms.

Native nvidia-smi utilization: 74.13%; profiled utilization: 50.95%. Minimum session age at the common capture start: 40.01 s.

| Stage | Native p50 ms | Profiled p50 ms | Change % | Profiled mean wall / thread CPU / kernel busy ms | Kernels / step | Graph GPU share % |
|---|---:|---:|---:|---:|---:|---:|
| Thinker | 56.69 | 115.40 | 103.56 | 115.32 / 114.53 / 31.31 | 5030.0 | 34.28 |
| Talker | 16.86 | 31.17 | 84.91 | 29.44 / 21.63 / 14.68 | 3971.4 | 86.17 |
| Codec | 7.33 | 7.79 | 6.37 | 7.90 / 7.82 / 4.65 | 310.6 | 0.00 |

These aggregate p50 changes include changes in batch composition. Actual-row conditioning follows; native latency is from the existing service trace with phase timing and CUPTI both off, at session ages 15 s until 0.5 s before timer-only sampling. Native thread CPU and phase details come from the subsequent 12-second timer-only window. CPU time can include spinning CUDA waits.

| Stage / rows | Steps profiled | Native / profiled wall p50 ms | Main-thread CPU mean ms | Kernel busy mean ms | Kernels / step | Main-thread sync API mean ms |
|---|---:|---:|---:|---:|---:|---:|
| 0 / 4 | 78 | 70.30 / 115.40 | 114.53 | 31.31 | 5030.0 | 7.34 |
| 1 / 1 | 37 | 11.80 / 17.46 | 14.43 | 6.69 | 1677.3 | 0.09 |
| 1 / 2 | 2 | 17.15 / 24.10 | 18.19 | 11.78 | 3027.0 | 0.16 |
| 1 / 3 | 37 | 22.70 / 31.15 | 22.54 | 16.31 | 4375.9 | 0.24 |
| 1 / 4 | 41 | — / 38.82 | 27.47 | 20.57 | 5722.8 | 0.31 |
| 2 / 1 | 53 | 7.52 / 7.77 | 7.70 | 4.66 | 278.0 | 2.03 |
| 2 / 2 | 10 | 6.92 / 7.31 | 7.37 | 4.45 | 311.0 | 1.53 |
| 2 / 3 | 41 | 7.06 / 7.64 | 7.58 | 4.51 | 325.0 | 1.26 |
| 2 / 4 | 31 | — / 8.48 | 8.49 | 4.89 | 347.0 | 1.33 |

Native main-thread CPU per step mean: stage 0 55.20 ms, stage 1 12.51 ms, stage 2 8.29 ms. Context flags have scheduling bits `flags & 7 == 0` (CUDA Auto) in all three stages; thread CPU includes spin waits, while off-CPU time includes blocking and descheduling.

Timer-only native phase means (wall / main-thread CPU ms), sampled before CUPTI: stage 0: sampler 9.12/9.12, backbone 6.28/6.24, logits 0.09/0.09, perception 36.75/36.52; stage 1: postprocess 0.44/0.44, backbone 4.95/4.92, preprocess 5.14/5.12, logits 0.07/0.06; codec has no inner phase hook.

| Stage / phase | Exclusive host wall ms | Main-thread CPU ms | Kernel busy ms | Kernels / step |
|---|---:|---:|---:|---:|
| 0 / backbone | 9.09 | 9.03 | 11.37 | 355.0 |
| 0 / logits | 0.16 | 0.16 | 1.46 | 3.0 |
| 0 / other | 4.88 | 4.67 | 3.12 | 30.0 |
| 0 / perception | 93.82 | 93.32 | 15.35 | 4640.0 |
| 0 / sampler | 7.36 | 7.36 | 0.01 | 2.0 |
| 1 / backbone | 6.61 | 6.58 | 3.20 | 309.0 |
| 1 / logits | 0.12 | 0.12 | 0.01 | 5.4 |
| 1 / other | 10.42 | 2.69 | 0.03 | 17.0 |
| 1 / postprocess | 3.14 | 3.13 | 10.01 | 3102.6 |
| 1 / preprocess | 9.14 | 9.11 | 1.43 | 537.5 |
| 2 / other | 7.90 | 7.82 | 4.65 | 310.6 |

Talker process-wide CUDA waits, including its non-main output thread: cudaEventSynchronize 7.71 ms per call (125 calls); cudaStreamSynchronize 0.00 ms per call (3410 calls). The row table counts main-thread APIs only; these process-wide waits can overlap the main engine step and GPU work.

Host phase times are exclusive if annotations nest. Kernel phases follow the launching CPU operation via CUPTI correlation IDs and the innermost phase annotation; asynchronous kernel execution can overlap host phases. Step CPU, kernel time, and synchronization time overlap and are not an additive decomposition.

| Backbone | Forward weights GB (0: BF16; 1: FP32) | Kernel busy ms / step | Weight-read floor ms | Weight BW TB/s (% of 1.79) | Logical TFLOP/s (% of dtype peak) |
|---|---:|---:|---:|---:|---:|
| 0 | 15.4276 | 11.371 | 8.619 | 1.357 (75.8%) | 5.427 (1.24%) |
| 1 | 2.3787 | 3.197 | 1.329 | 0.744 (41.6%) | 1.004 (0.92%) |

Largest device-kernel gaps and overlapping CPU activity (inclusive annotation/runtime overlap, not exclusive CPU execution):

- 3.918 ms at epoch μs 1796022008487582.000: stage 0: cudaEventQuery (0.013 ms), cudaEventRecordWithFlags (0.010 ms), cudaEventSynchronize (0.007 ms); stage 1: aten::fill_ (0.040 ms), cudaLaunchKernel (0.023 ms), aten::slice (0.018 ms); stage 2: cudaEventRecordWithFlags (0.009 ms), cudaStreamIsCapturing (0.002 ms).
- 3.868 ms at epoch μs 1796022008962108.500: stage 0: cudaEventQuery (0.012 ms), cudaEventElapsedTime (0.006 ms), cudaEventRecordWithFlags (0.006 ms); stage 1: aten::fill_ (0.035 ms), cudaLaunchKernel (0.022 ms), aten::slice (0.011 ms); stage 2: cudaEventRecordWithFlags (0.009 ms), cudaStreamIsCapturing (0.002 ms).
- 3.652 ms at epoch μs 1796022005667597.500: stage 0: aten::fill_ (0.022 ms), cudaLaunchKernel (0.014 ms), cudaEventQuery (0.012 ms); stage 1: aten::fill_ (0.019 ms), aten::slice (0.010 ms), cudaEventRecordWithFlags (0.008 ms); stage 2: cudaEventRecordWithFlags (0.009 ms), cudaStreamIsCapturing (0.002 ms).

Top 5 thinker kernels by summed GPU duration (entire process capture):

| Kernel | Calls | GPU ms |
|---|---:|---:|
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x1_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616ge … 2_64x1_tn_align8::Params)` | 4420 | 512.342 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1_tn_align8>(cutlass_80_wmma_tensorop_s161616gemm_bf16_32x32_128x1_tn_align8::Params)` | 5100 | 369.705 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, __nv_bfloat16, __nv_bfloat16, __nv_bfloat16, float, false,  … d<__nv_bfloat16>, float>)` | 16660 | 294.027 |
| `void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8>(cutlass_80_wmma_tensorop_bf16_s161616g … _128x2_tn_align8::Params)` | 24480 | 208.094 |
| `void at::native::(anonymous namespace)::vectorized_layer_norm_kernel<c10::BFloat16, float, false>(int, float, c10::BFloat16 const* … , float*, c10::BFloat16*)` | 48960 | 177.986 |

Top 15 talker kernels by summed GPU duration (entire process capture):

| Kernel | Calls | GPU ms |
|---|---:|---:|
| `void gemv2T_kernel_val<int, int, float, float, float, float, 128, 16, 4, 4, false, false, cublasGemvParamsEx<int, cublasGemvTensor … t>, float>, float, float)` | 12358 | 222.993 |
| `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 4, 4, true, cublasGemvTensorStridedBatched<float const>, cublasGemvTensorStridedBatche … edBatched<float>, float>)` | 9408 | 220.533 |
| `void at::native::(anonymous namespace)::indexSelectSmallIndex<float, long, unsigned int, 2, 2, -2>(at::cuda::detail::TensorInfo<fl …  int, unsigned int, long)` | 75020 | 173.383 |
| `std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int, float, float, float, float, false, true, true, false, 7, fa … edBatched<float>, float>)` | 18796 | 142.831 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>, false>(int, at::nati … , std::array<char*, 3ul>)` | 98549 | 134.000 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorItera … const&)::{lambda(int)#1})` | 2561 | 120.836 |
| `batch_matmul_kernel` | 3410 | 81.673 |
| `kernel_unified_attention` | 3500 | 53.750 |
| `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at:: … const&)::{lambda(int)#1})` | 21142 | 50.029 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_impl<float, float>(a … , std::array<char*, 2ul>)` | 24552 | 49.167 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add<float>, std::array<char*, 2ul>, false>(int, at … , std::array<char*, 2ul>)` | 31372 | 44.722 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int,  … signed int, float, 4, 4>)` | 13981 | 43.133 |
| `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::ArgMinOps<float>, unsigned int, long, 4, 4> >(at::n … nsigned int, long, 4, 4>)` | 10571 | 40.365 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<float>, std::array<char*, 1ul>, false>(int, at::native:: … , std::array<char*, 1ul>)` | 5149 | 40.008 |
| `void gemmSN_TN_kernel<float, 128, 16, 2, 4, 6, 7, false, cublasGemvTensorStridedBatched<float const>, cublasGemvTensorStridedBatch … edBatched<float>, float>)` | 2046 | 32.204 |

Top 5 codec kernels by summed GPU duration (entire process capture):

| Kernel | Calls | GPU ms |
|---|---:|---:|
| `void implicit_convolve_sgemm<float, float, int, 128, 5, 5, 3, 3, 3, 1, false, false, true>(int, int, int, float const*, int, float … t*, bool, bool, int, int)` | 387 | 187.847 |
| `void implicit_convolve_sgemm<float, float, int, 1024, 5, 5, 3, 3, 3, 1, false, false, true>(int, int, int, float const*, int, floa … t*, bool, bool, int, int)` | 1213 | 168.165 |
| `void precomputed_convolve_sgemm<float, int, 512, 6, 7, 4, 3, 5, 1, false>(int, int, int, float const*, int, float*, float const*,  … nst*, float const*, int*)` | 955 | 144.643 |
| `void precomputed_convolve_sgemm<float, int, 128, 6, 7, 3, 3, 5, 1, false>(int, int, int, float const*, int, float*, float const*,  … nst*, float const*, int*)` | 162 | 37.669 |
| `void cudnn::detail::dgrad_engine<float, 512, 6, 5, 3, 3, 3, false>(int, int, int, float const*, int, float const*, int, float*, ke … nt, float, int, int, int)` | 429 | 29.706 |

Kernel signatures above are abbreviated; all stages’ full top-15 signatures and durations are in [occupancy_summary.json](occupancy_summary.json).

Bandwidth uses exact checkpoint header counts: thinker forward 7,713,822,208 parameters / 15.427644416 GB BF16; talker Gemma forward 594,676,800 parameters / 2.378707200 GB FP32. Their embedding tables are bypassed by inputs_embeds; the talker dummy embedding, MoG head and codec are excluded from the backbone estimate. Bytes divided by the sum of per-step backbone kernel-busy unions estimates weight bandwidth. Actual DRAM traffic, cache residency, activation/KV traffic, quantization overhead and MPS interference are not hardware-counter measurements here. FLOPs use 2 × matrix parameters × logical rows; graph padding and non-matmul work make this a useful-work proxy, not an instruction count.

The assumed thinker peak is **438.9 dense BF16 Tensor TFLOP/s with FP32 accumulation**, FMA counting as two operations, at GPU boost clock. The talker remains **FP32** in the inherited serving YAML, including the native Gemma backbone and MoG; its leading kernels are FP32 GEMV/elementwise, so its compute normalization uses **109.7 FP32 CUDA-core TFLOP/s**, not the BF16 Tensor peak. NVIDIA lists 438.9/877.9 dense/sparse for the Max-Q card in [RTX PRO Blackwell Architecture v1.1, Appendix A Table 4, pp. 46–48](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf). The same table lists 1.792 TB/s; percentages here use the requested rounded **1.79 TB/s**. Real clocks/power may be below the specified boost peak.

The thinker backbone reads 15.43 GB in approximately 12.9–13.1 ms at patched N=8/10, about 1.5× its ideal 8.62 ms weight-read floor: a substantial fraction of peak bandwidth, consistent with its memory-heavy decode path. The FP32 talker backbone reads 2.38 GB in approximately 5.2–5.4 ms, about 4× its 1.33 ms floor. It is not close to the DRAM floor; its small kernels and concurrent MPS execution leave considerable bandwidth and compute throughput unused. These estimates do not prove which individual kernels are memory- or latency-limited. No DRAM transaction, SM occupancy, or executed-FLOP counter was collected.

The ten-row talker comparison is especially informative because rows match: native control p50 **84.47 ms** versus profiled **103.89 ms**, an observed **23.0%** increase. In the profiled row-10 steps, means are 102.90 ms wall, 59.18 ms main-thread CPU, and 57.50 ms kernel busy; these overlap. MoG postprocessing contributes **11,481 kernels / 43.80 ms GPU busy**, compared with **309 kernels / 5.22 ms** for Gemma forward and **2,010 kernels / 8.43 ms** for preprocessing. Graph kernels account for **82.6% of kernel-busy time**; the source invokes one MoG replay per request, consistent with ten MoG replays plus 29 backbone graph launches. Its largest kernels include FP32 index selection, GEMV, elementwise addition/copy, and batched matrix multiplication. CUDA graphing already removes much CPU launch work, but it preserves the thousands of GPU nodes executed for each row.

The talker also spends **40.48 ms per cudaEventSynchronize call** over its full N=10 process capture (99 calls). These waits occur on a different trace thread from the main engine step: at N=10 the main trace TID is 2923436 and the event-wait TID is 725616320, both in PID 2923436. Counting only main-thread CUDA APIs misses this output wait. Native main-thread CPU time is an upper bound on CPU execution because CUDA Auto can spin; its 51.13 ms of off-CPU time includes blocking/descheduling and must not all be labeled Python or CPU dispatch. Event waits overlap the GPU work they await. The data resolve the main distinction: the long talker step includes extensive GPU graph work and output waiting, with roughly 33 ms on its main CPU thread, rather than 84 ms of main-thread execution.

The largest patched gaps straddle engine-step boundaries and contain event queries/records, small tensor bookkeeping, and short pieces of talker event waiting. For example, only 1.73 ms of the largest 3.93 ms N=8 gap overlaps thinker step scopes, 1.56 ms overlaps talker step scopes, and 0.37 ms overlaps codec step scopes. The remainder is outside those scopes. The recorded operators shown above are direct observations; the unscoped Python, IPC, OS scheduling, timer-file writes, and profiler housekeeping cannot be separated by this capture. In particular, the traces do not justify attributing every microsecond of device idle to eager dispatch. Codec uses the generation runner, so its complete step is measured but its inner work appears under `other` rather than the AR backbone hook.

Observed slowdown is not a calibrated pure CUPTI cost. Native controls precede profiling in each fresh server, avoiding the previously observed residual profiler slowdown; input/cache age and batch composition still change between windows. Native latency uses phase timers off; native CPU/phase details and native nvidia-smi use the subsequent timer-only window, both before CUPTI. Row-conditioned comparisons remove the largest batching confound. The codec becomes faster in several profiled comparisons as upstream pacing and contention change; this is not negative intrinsic profiler overhead. Concurrent all-stage profiling therefore changes the operating point, and neither the kernel union nor nvidia-smi measures how many SMs are active. Kernel-idle intervals exclude copies/memsets and cover only the three stage clients. The whole device's native kernel union was not directly measured without this observer effect.

The import/deployment preflight passed **before** requesting the replacement GPU: the ceiling-12 YAML resolved and all six patched modules imported with `CUDA_VISIBLE_DEVICES=''`, without hardware stubs. That check caught and fixed preservation of the counterfactual patch's helper functions. Every capture admitted its requested sessions, reported no client errors, and had p99 send lateness below 1.25 ms; all three common windows begin at session age about 40 seconds. Each productive CPU step matches exactly one timer record and every recorded kernel is assigned through a CUDA runtime correlation; same-frame ordering checks pass. CPU annotations were explicitly separated from Kineto's similarly named GPU projection annotations before validating clocks.

GPU job **74299** and CPU-only job **74300** were canceled after **21.1 minutes** of driver operation. The account queue was empty before submission and after cleanup; the audit's maximum was **one GPU**, below the three-GPU cap. All four original patch-target hashes plus the additionally marked talker hash were restored, and the added `vllm_omni/cap_bound.py` was removed. There were no git commits or further allocation submissions. The earlier failed ceiling-10 attempt has no measurements and remains separate under `occupancy/`.

Compact evidence: [occupancy_summary.json](occupancy_summary.json), [occupancy_captures.json](occupancy_captures.json), [occupancy_preflight.json](occupancy_preflight.json), [occupancy_analysis_verification.json](occupancy_analysis_verification.json), [occupancy12_cleanup.json](occupancy12_cleanup.json), and [occupancy12_gpu_audit.jsonl](occupancy12_gpu_audit.jsonl). The exact reversible instrumentation is [occupancy.patch](occupancy.patch), applied on top of `prof.patch` and `counterfactual.patch`; the serving and loadgen tools were unchanged.

Raw traces stay at `ccds-ai:~/fdb/capacity_runs/phase2/nemotron-bound/occupancy12/servers/{patched-n8,patched-n10,scalar-n4}/prof/*-profile-stage{0,1,2}-*.chrome.json`. Per-stage timer records, thread samples, nvidia-smi CSV/anchors, per-step reductions, client results, source backups/hashes, import diagnostics, and complete analysis/cleanup logs are retained under the same cluster run root.
