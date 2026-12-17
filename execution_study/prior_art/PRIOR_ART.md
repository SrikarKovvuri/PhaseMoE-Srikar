# Comparator provenance and scope

This directory reproduces the **alignment stage** selected by SGLang's CUDA Triton MoE path for ordinary int32 top-k IDs. It is a source-derived comparison with a common downstream GEMM. SGLang engine performance, model serving, router choice and automatic backend selection require separate tests.

## Which SGLang algorithm actually runs?

SGLang commit [76115e58bc1e0309133714fce838d078b4d93f0d](https://github.com/sgl-project/sglang/tree/76115e58bc1e0309133714fce838d078b4d93f0d) was pinned from main. Its [Triton MoE caller](https://github.com/sgl-project/sglang/blob/76115e58bc1e0309133714fce838d078b4d93f0d/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py#L532-L534) uses default flags. The [CUDA dispatcher](https://github.com/sgl-project/sglang/blob/76115e58bc1e0309133714fce838d078b4d93f0d/python/sglang/srt/layers/moe/moe_runner/triton_utils/moe_align_block_size.py#L110-L164) tries the [single-block histogram](https://github.com/sgl-project/sglang/blob/76115e58bc1e0309133714fce838d078b4d93f0d/python/sglang/kernels/ops/moe/moe_align.py#L20-L48) **before** the pairwise fallback.

For a 32-lane warp and 1,024-thread block limit, let n = T × K, B = E + 1 (including the invalid bucket), M = BLOCK_SIZE_M and S be the four-element-rounded sorted-ID capacity. Its unrounded size is nM for n < B or n + B(M − 1) otherwise. With ordinary non-LoRA CUDA routes and default flags, select the histogram if max(n, B) ≤ 1,024, n² > B and either n > 16 or S > 16n. Otherwise the tiny pairwise sort is eligible up through n = 64. The adapter rejects larger fallback cases.

| E | T | K | M | n | SGLang selection |
|---:|---:|---:|---:|---:|---|
| 256 | 1 | 8 | 16 | 8 | Pairwise Triton |
| 256 | 2 | 8 | 16 | 16 | Pairwise Triton |
| 256 | 4 | 8 | 16 | 32 | Single CUDA block, 288 threads |
| 256 | 8 | 8 | 16 | 64 | Single CUDA block, 288 threads |
| 64 | 2 | 8 | 32 | 16 | Single CUDA block, 96 threads |

Consequently a forced pairwise T8 result alone would be a weak production comparison. The selected path should be the primary SGLang alignment comparison. Forced variants isolate mechanism or give a stronger best-of-two control.

## Reproduction and limits

- Use `prepare(ids, cfg, E, mode="auto")` with `cfg["BLOCK_SIZE_M"]`, CUDA contiguous int32 IDs of shape [T, K], and IDs validated in [0, E) outside timing. Force `mode="single_cta"` or `mode="pairwise"` only for supported shapes. All three descriptors match the grouped reader's format. Check counts, valid indices and expert assignment for every block, including padding up to the published total. Histogram order within an expert can vary with atomic execution. Entries after the total are unspecified.
- Warm up outside capture. Use CUDA Graph replay for fair GPU comparisons. The adapter invokes the single-CTA CUDA kernel through NVRTC and ctypes instead of TVM FFI. Python launch overhead therefore cannot establish SGLang's eager latency. Compiler, preamble and surrounding runtime differ from an installed SGLang build.
- [Single-block CUDA source](https://github.com/sgl-project/sglang/blob/76115e58bc1e0309133714fce838d078b4d93f0d/python/sglang/kernels/jit/csrc/moe/moe_align_kernel.cu#L50-L129) original SHA-256 `61e4648a980021fdcffc64806c24b910db287dd9c838ad31269ef729b5087ee6`. The algorithm body is retained, with a minimal NVRTC preamble for int32 and the [32-lane forward integer sum](https://github.com/sgl-project/sglang/blob/76115e58bc1e0309133714fce838d078b4d93f0d/python/sglang/kernels/jit/include/sgl_kernel/warp.cuh#L179-L203). The launch grid, dynamic shared memory, default flags and sorted-ID padding match the pinned caller. The adapter assumes the selected device is current.
- [Pairwise Triton source](https://github.com/sgl-project/sglang/blob/76115e58bc1e0309133714fce838d078b4d93f0d/python/sglang/kernels/ops/moe/moe_align_small_numel.py) original SHA-256 `13c705aaf024743afa993890200bed88d2eed770d7b51581fa0fe0c871171543`. The kernel body is unchanged. Only the architecture import is replaced by an inline check matching [SGLang's native CUDA PDL predicate](https://github.com/sgl-project/sglang/blob/76115e58bc1e0309133714fce838d078b4d93f0d/python/sglang/kernels/arch/_cuda.py#L43-L44). SM89 disables PDL. Other architectures require separate validation.
- SGLang's sources are distributed under [Apache 2.0](LICENSE-SGLANG). See the change notices in each adapted file. These extracts do not require installation of SGLang.

## Nearby methods and what counts as new

1. **vLLM** — [Triton assignment preparation](https://github.com/vllm-project/vllm/blob/c53584c5214f3d0b41b9f83167bce04294285cb6/vllm/model_executor/layers/fused_moe/fused_moe.py#L1903-L1960) at c53584c5 still selects direct launch with 4TK ≤ E in the standard discrete GPU case with resident unquantized weights and no expert map. Its [native alignment](https://github.com/vllm-project/vllm/blob/c53584c5214f3d0b41b9f83167bce04294285cb6/csrc/moe/moe_align_sum_kernels.cu#L678-L744) has a small-case specialization at E ≤ 64 and n < 1,024. The ordinary E256 grouped path launches alignment and sorting separately. The CUDA source SHA-256 `25bc4b95922a1f710eda3ff8ee657d0b555dae3f386053c5c47e838d1fa71280` matches PhaseMoE's 349acd674 pin exactly. Source inspection also found the BF16 Triton GEMM body and assignment function unchanged. This does not establish identical runtime dispatch across releases.
2. **SGLang** — The single-block CUDA path already builds an explicit schedule in one launch. The pairwise path also designates a first matching assignment to compute bucket offsets. Thus neither single-launch construction nor choosing the first occurrence alone establishes novelty. PhaseMoE's implicit reader uses that owner *inside each projection* to gather peers directly from the router output and bypass separate grouped metadata. The standalone builder must compete with both SGLang paths on their eligible shapes.
3. **[MonoMoE, §§3.1–3.2](https://arxiv.org/pdf/2609.04244)** — Related work on eliminating expert-local materialization during decode uses block-quantized weights and a persistent kernel that streams expert work across both projections. This is a distinct precision and execution contract. Published speedups are unsuitable as head-to-head BF16 controls.
4. **[DA-MoE, §§III–IV](https://arxiv.org/pdf/2607.23099)** — Prior work already studies routing skew and dispatch using per-expert histograms and conditional CUDA graphs. A crossover map is useful evidence but does not by itself establish priority for routing-aware dispatch. The narrow question here is the tradeoff between direct execution, separate alignment and repeated owner discovery at small T.

The comparison tests concrete competing strategies. It does not establish priority over every published or unpublished implementation.
