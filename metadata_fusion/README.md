# Fused metadata preparation

This experiment replaces the historical grouped pipeline’s routing preparation. The consumer kernels receive the same stable assignment permutation, inverse, per-expert counts, exclusive offsets and inclusive tile ends. Grouped gate/up, SwiGLU, down and weighted combine retain their original input contract.

## Designs and selection protocol

- **F1** uses one Triton CTA. Each assignment's key pairs expert ID with original slot. Sorting by that key preserves stable packing. A 64-bin histogram followed by parallel scans produces offsets and tile ends.
- **F2** uses CUDA C++ with one or a few warps for small assignment counts. Matching expert IDs within a warp produces a peer mask. Popcount of lower peer lanes gives a stable local rank. Warp histograms in shared memory connect ranks across warps.
- **F3** partitions assignments into chunks. Independent blocks histogram fixed-domain IDs and sort or rank within a chunk. Chunk prefixes plus expert offsets determine final positions. All workspace sizes and launch grids follow the input shape.
- Stable order is part of correctness, including non-power-of-two assignment counts, empty experts, 0/63, and repeated use of output buffers with entirely different routes. A graph is captured once per static tensor shape and must reproduce freshly computed metadata when IDs change.
- Compare configurations on training seeds separate from confirmation seeds. Measure original eager and graph preparation alongside the candidates. Primary isolated device score uses graph replay with several complete preparations per replay; eager wall time also includes Python dispatch. Raw paired samples remain available. Full-block comparisons use the same compute configuration across preparation strategies.
- Outputs use int64 throughout for ABI parity with historical int64 routes; temporary ranks and bounded histograms can use int32.

This is an independent implementation of established counting-sort, scan and warp-vote techniques. CUDA documents the peer-mask semantics of warp match and vote operations, CUB documents collective scans, and vLLM tests aligned MoE routing metadata. This implementation emits dense, unpadded historical row indices. [CUDA warp intrinsics](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html) · [CUB BlockScan](https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1BlockScan.html) · [vLLM routing tests](https://github.com/vllm-project/vllm/blob/main/tests/kernels/moe/test_moe_align_block_size.py).

The local WSL environment has the PyTorch 2.9 CUDA 12.8 wheel, Triton 3.5, a host C++ compiler and bundled NVRTC. The system tools `nvcc`, `ncu` and `compute-sanitizer` were absent from PATH. F2 uses NVRTC to compile CUDA C++ without a system development toolkit.

The two-pass F3 variant stores one 64-bin histogram per chunk. Each final CTA reads those histograms and recomputes expert bases. The three-pass variant stores chunk-local assignment ranks and absolute per-chunk bases, then scatters in a third launch. This trades repeated prefix work for global writes and another launch. The output buffer size is `8*(2*A+193)` bytes for `A=8*T` assignments. With `N=ceil(A/chunk_size)`, the two-pass variant uses `256*N` additional bytes and the three-pass variant uses `512*N+4*A`. F1 and F2 need no global scratch. The training record includes compiler register counts, shared memory and reported spill information where available.

The first GPU tests found that feeding ID 64 directly to Triton's 64-bin histogram counted masked lanes in this environment. The final kernel bins masked lanes at expert zero and subtracts the known padding from that bin. The sort key still sends masked positions to the end. All 18 tests passed after this fix on the local GPU. They cover eager execution and captured replay, both tile heights, and assignment counts from 0 through 16,384.

## RTX 4060 Laptop GPU results

Across all 20 tested sizes and all three held-out seeds, the selected kernel reduced the isolated cost of preparing the five metadata outputs. With routes changing between samples, the **smallest** per-trial improvement over the preallocated PyTorch control was **5.97× on the graph event timeline** and **2.02× on the synchronized eager wall clock**. With fixed routes those minima were 4.13× and 1.79×. The [complete-block experiments](../block_study/) measure what those savings buy once the grouped projections and combine are included.

The table shows changing-route graph timings in microseconds per preparation. Each latency is the median of three trial medians. The final column uses paired trial ratios against the preallocated control. The recorded [full results](results.csv) include all sizes, eager and graph, fixed and changing routes, event time, synchronized wall time and host submission time.

| Tokens | Frozen variant | Historical | Preallocated PyTorch | Fused | PyTorch / fused trial range |
|---:|---|---:|---:|---:|---:|
| 1 | F1, 64 threads | 84.22 | 71.81 | 6.78 | 7.31–13.85× |
| 8 | F1, 64 threads | 89.98 | 77.63 | 6.85 | 10.57–11.34× |
| 32 | F2, 256 threads | 163.71 | 150.59 | 8.06 | 18.37–18.82× |
| 64 | F2, 512 threads | 170.37 | 157.18 | 10.82 | 14.46–16.70× |
| 256 | F3, two 128-assignment passes¹ | 191.10 | 177.98 | 16.13 | 11.02–11.21× |
| 2,048 | F3, two 256-assignment passes¹ | 326.98 | 311.04 | 26.88 | 11.52–11.78× |

¹ Each of the two kernel launches uses the indicated number of assignments per chunk. Both kernels use 128 threads per CTA.

The training split selected F1 at T=1–8, F2 at T=12–64 and F3 at T=96–2,048 on the sampled grid. At T=32 the best F1, F2 and two-pass F3 graph medians were 9.28, 7.74 and 13.18 µs. The F2 kernel used 34 registers/thread and 2,560 bytes of static shared memory. At T=256 the best one-block sort took 75.1 µs and used 16 KiB of shared memory on one SM. Splitting the input into 16 chunks took 15.9 µs with the two-pass design. The best three-pass candidate took 19.6 µs. At T=2,048 two-pass used 16 KiB of global scratch and took 26.5 µs. The three-pass version used 96 KiB and took 36.6 µs. These measurements support keeping the extra launch and rank buffers out of the selected implementation throughout this range. Several training choices at adjacent thread counts were close. The held-out experiment tests each frozen winner against both PyTorch controls.

The route pool includes random top-8 IDs, a repeated eight-expert set including IDs 0 and 63, balanced IDs, and rotated slot order. Eight copies of the same preparation run within each graph replay, and the changing case replaces the IDs between replays outside timing. All methods see identical inputs and reuse buffers where their API permits. This measures warmed metadata with a reused allocation. Eager wall samples include event submission and a host synchronization. A submission-only timing for graph replay depends on driver and host scheduling, so the graph event figures are the primary device comparison.

Confirmation sampled 49.7–53.5 °C, 210–1,890 MHz SM clock, 405–8,001 MHz memory clock and 2.04–10.85 W at one-second intervals. The driver did not report a power limit. Some tiny-shape absolute medians varied substantially, especially at T=4. With unlocked clocks and short kernels, per-trial raw samples and same-round comparisons are important. GPU utilization and power samples cannot resolve the clock of every individual kernel. Cold compilation is excluded; the raw first-build measurements include any local compiler-cache hits.

## Reproduce

From the repository root in the validated WSL CUDA environment, select unused output paths:

```sh
python -m pytest -q metadata_fusion/test_fused.py
python metadata_fusion/study.py train --output runs/mf-training.json --frozen runs/mf-frozen.json
python metadata_fusion/study.py confirm --output runs/mf-confirmation.json --frozen runs/mf-frozen.json
python metadata_fusion/summarize.py --confirmation runs/mf-confirmation.json --frozen runs/mf-frozen.json --output runs/mf-results.csv
```

`metadata_fusion.fused.prepare(ids, bm, mode)` binds contiguous CUDA IDs and allocates one int64 output buffer plus variant-specific scratch. It returns `((PackedRouting, tile_ends), launch)`. Call `launch()` after updating IDs in place on the caller’s stream. `mode="auto"` reads the checked-in `metadata_fusion/frozen.json` once and dispatches by host-known assignment count. For shapes absent from the table, it uses the nearest measured token count with a supported configuration. This experiment supports batches through 2,048 tokens. Explicit `block4`, `warp64`, `two256` and `three256` select candidates directly within their supported sizes.
