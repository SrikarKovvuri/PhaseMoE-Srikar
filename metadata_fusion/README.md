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

## Reproduce

From the repository root in the validated WSL CUDA environment, select unused output paths:

```sh
python -m pytest -q metadata_fusion/test_fused.py
python metadata_fusion/study.py train --output runs/mf-training.json --frozen runs/mf-frozen.json
python metadata_fusion/study.py confirm --output runs/mf-confirmation.json --frozen runs/mf-frozen.json
```

`metadata_fusion.fused.prepare(ids, bm, mode)` binds contiguous CUDA IDs and allocates one int64 output buffer plus variant-specific scratch. It returns `((PackedRouting, tile_ends), launch)`. Call `launch()` after updating IDs in place on the caller’s stream. `mode="auto"` reads the checked-in `metadata_fusion/frozen.json` once and dispatches by host-known assignment count. For shapes absent from the table, it uses the nearest measured token count with a supported configuration. This experiment supports batches through 2,048 tokens. Explicit `block4`, `warp64`, `two256` and `three256` select candidates directly within their supported sizes.
