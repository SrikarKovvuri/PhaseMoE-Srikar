# What the 4060 actually executed

At eight tokens, the stock layer spent 1,471.4 µs in FC1 and 911.1 µs in FC2. Together these were 95.3% of the summed median GPU kernel durations in this trace. Its native metadata builder took 37.3 µs. The guarded replacement took 7.1 µs and kept both expert launches. This is an instrumented layer-0 example with 29 active experts. Use the independent unprofiled, randomized confirmation runs for absolute latency, speedup and deployment decisions.

## Native dispatch and launch geometry

The factory selected `TritonExperts`, `MoEPrepareAndFinalizeNoDPEPModular`, and the standard softmax router on one RTX 4060 Laptop GPU. PyTorch Profiler collected 3,040 CUPTI activities across 420 graph/eager invocations. Five repeats per arm were randomly interleaved inside each capture. The traces use layer 0 and group 2 of the [previous saved HF states](../../retest_vllm/inputs/manifest.json). T1–8 are decode rows from independent requests. Larger shapes use captured prefill rows. The new held-out inputs are reserved for confirmation. All jobs used the stock tile selection at each executed shape. [Raw activities](trace.json.gz) · [Full symbols, timestamps in the archive and launch resources in CSV](kernel_launches.csv) · [Stock dispatch and useful CTA counts](dispatch.csv).

| Executed T | Stock schedule | Active experts | Useful / launched CTAs per projection | Total graph launches |
| ---: | --- | ---: | ---: | ---: |
| 1 | Direct | 8 | 256 / 256 | 7 |
| 2 | Direct | 15 | 512 / 512 | 7 |
| 3 | Small grouped CUDA | 16 | 512 / 768 | 7 |
| 4 | Small grouped CUDA | 20 | 640 / 1,024 | 7 |
| 8 | Small grouped CUDA | 29 | 928 / 2,048 | 7 |
| 16 | Small grouped CUDA | 49 | 1,568 / 2,176 | 8 |
| 32 | Small grouped CUDA | 57 | 1,856 / 2,432 | 8 |
| 64 | Small grouped CUDA | 63 | 2,048 / 2,496 | 8 |
| 128 | General grouped CUDA | 64 | 1,040 / 1,264 | 9 |

The direct path initialized its scalar padded count with a fill kernel. The grouped path ran one 320-thread CTA through T64 and two CUDA kernels at T128. Larger gates sometimes used a separate cuBLASLt split-K reduction. Live tile counts are derived from the captured IDs, the matrix width and the selected BM/BN. Both FCs have 2,048 output columns. Direct counts each assignment once; each such M tile carries one live row. Grouped counts an expert with load `n` as `ceil(n/BM)` live tiles. Each live M tile needs `ceil(2048/BN)` column tiles. The measured grid can be larger because the static, graph-safe bound is independent of device-side counts. Some CTAs return after reading the padded count.

## Stage attribution

| T8 graph stage | Stock A | Historical standalone B | Custom front + separate C | Integrated D | Guarded writer G | DeepEP reuse F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate projection | 51.7 | 51.9 | included below | included below | 51.7 | 51.5 |
| Selection / custom front | 13.5 | 13.5 | 43.7 | 45.0 | 13.6 | 13.5 |
| Metadata | 37.3 | 5.6 | 5.6 | included above | 7.1 | 32.1 |
| FC1 | 1,471.4 | 1,471.4 | 1,483.4 | 1,471.4 | 1,483.3 | 1,471.8 |
| SwiGLU | 7.0 | 6.9 | 7.1 | 7.1 | 7.0 | 7.0 |
| FC2 | 911.1 | 910.9 | 918.2 | 910.9 | 918.0 | 911.5 |
| Sum | 6.8 | 6.7 | 6.8 | 6.8 | 6.9 | 6.8 |
| Launches | 7 | 7 | 6 | 5 | 7 | 8 |

Times are medians in µs. F includes the device conversion of ordered IDs to int64. B and G save 31.7 and 30.2 profiled µs in the targeted stage. Moving the historical C writer inside the custom D router changes the sum of front-stage medians from 49.3 to 45.0 µs. Comparing an individual stage across arms does not test complete-output equivalence or the project's all-groups acceptance rule. The full table retains each trial and both execution modes. [Per-stage CSV](kernel_stages.csv).

At T8 the native builder used 29 registers/thread and 16,900 shared bytes per CTA. B used 40 and 2,048. G used 24 and 256. The integrated D front used 64 and 20,480. The last three used one 128-thread CTA. FC1 and FC2 launched 128 threads per CTA, used 72 and 78 registers/thread and 61,440 shared bytes each. Using one CTA for alignment limits the front to one SM regardless of the chip's total SM count. The profiler’s `est. achieved occupancy %` is a launch-based estimate and is subject to integer rounding. Nsight Compute denied hardware counter access with `ERR_NVGPUCTRPERM`. Measured DRAM traffic/bandwidth, L2 hit rate, Tensor Core utilization, achieved occupancy and warp-stall metrics are unavailable. [Nsight Compute output](ncu.csv).

The T8 expert implementation requests two simultaneous 256 KiB BF16 work regions. FC1 and FC2 reuse a region across disjoint lifetimes, and intermediate data from SwiGLU occupies 128 KiB. The native layer also requires 1,024 bytes of logits, 768 bytes for its three top-k slot buffers, and 4,356 extra bytes for sorted indices, tile owners and padded count. A single layer holds 768 MiB of expert BF16 weights. The 29 selected expert matrices contain 348 MiB. These are logical capacities; allocator rounding, workspace reuse across shapes and traffic through caches change physical memory use. [Source-derived capacities](workspace.csv) · [Pinned Triton workspace sizes](https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L300-L315) · [Allocation and aliasing](https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1346-L1402).

On this T8 case the median first-kernel-start to last-kernel-end gap beyond summed kernel durations was 0.06 µs for graph replay and 15.42 µs for eager. Trace timestamp rounding can give small negative residuals. This gap only measures idle time *between traced device activities*. It omits CPU work before the first kernel and after the last. Event/synchronized host timing in the unprofiled harness measures the complete invocation and the host wait. The profile sweep sampled SM clocks between 555 and 1,890 MHz, so comparisons of absolute durations across shapes mix shape and clock effects. [Intervals and kernel sums](intervals.csv) · [Trace telemetry](trace.json.telemetry.csv).

## Cache-history control

For every measurement we replayed either the same graph or the corresponding pretrained layer-8 block, synchronized, then timed only the target layer-0 graph. Both layer weight banks stayed on the GPU. Each of five held-out real request groups used 50 randomized paired rounds. T2 and T8 used decode, T32 used prefill. This measures sensitivity to the immediately preceding expert weight bank. It cannot establish individual cache lines' residency or their hit rate.

| Stock graph, T | Same layer, µs | After layer 8, µs | Paired group ratio, median [min, max] |
| ---: | ---: | ---: | --- |
| 2 | 841.73 | 841.73 | 1.000 [0.977, 1.002] |
| 8 | 1,529.86 | 1,528.83 | 1.001 [0.999, 1.002] |
| 32 | 3,014.66 | 3,014.66 | 1.000 [1.000, 1.001] |

Times are medians of five group medians. The last column calculates after-layer-8 / same-layer within each group before aggregation. Stock wall-clock ratios across the same groups were 0.999, 1.002 and 1.000. The guarded G writer's event ratios were 1.001 for all three shapes. The D front's ratios were 1.001 at T2 and T8. There was no repeatable large penalty from swapping the preceding weight bank in these paired groups. [Raw ordered samples](cache.json.gz) · [Medians and tails, both clocks](cache_trials.csv) · [Power and clocks](cache.json.telemetry.csv).

## Reproduce

Use the [pinned environment](../environment) from the repository root under Linux/WSL with one local GPU. `SNAPSHOT` must contain pretrained layers 0 and 8 with the checkpoint weight index and configuration. The output directory should be new because the raw archives are append-protected.

```bash
OUT=/tmp/phasemoe-local-profile
INPUTS=retest_vllm/inputs/states.safetensors
python -m vllm_main_integration.benchmarks.profile trace --snapshot "$SNAPSHOT" --inputs "$INPUTS" --out "$OUT"
python -m vllm_main_integration.benchmarks.profile cache --snapshot "$SNAPSHOT" --inputs "$INPUTS" --out "$OUT"
python vllm_main_integration/profiling/summarize.py --dir "$OUT"
ncu --kernel-name regex:fused_moe_kernel --launch-count 1 --csv --log-file "$OUT/ncu.csv" \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active \
    python -m vllm_main_integration.benchmarks.profile counter --snapshot "$SNAPSHOT" --inputs "$INPUTS"
```

The stage reducer uses only Python's standard library and works directly on the archived trace without a GPU.
