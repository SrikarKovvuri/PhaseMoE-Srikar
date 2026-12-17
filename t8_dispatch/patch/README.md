# Dispatch-only control for eight-token Triton decode

This diagnostic asks whether stock vLLM should choose native grouped execution at one specific boundary. The [unmodified helper](https://github.com/vllm-project/vllm/blob/6b5f9435bee7b3a2ec187fb79251f28711980432/vllm/model_executor/layers/fused_moe/fused_moe.py#L1903-L1958) permits direct dispatch when 4 × tokens × top-k ≤ expert count and the other guards allow it. Eight tokens, eight routes per token and 256 experts sit exactly at equality.

[native_t8.patch](native_t8.patch) changes two files at vLLM commit `6b5f9435bee7b3a2ec187fb79251f28711980432` with 44 insertions and one deletion. The new keyword-only `prefer_grouped` defaults to false. Only the [modular TritonExperts caller](https://github.com/vllm-project/vllm/blob/6b5f9435bee7b3a2ec187fb79251f28711980432/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L321-L454) opts in. The patch preserves upstream tile selection, alignment kernels, both GEMMs, reduction, legacy calls and backend selection. Neither custom scheduling algorithm is in this patch. Automatic FlashInfer deployments never enter this path. An existing requirement to group, such as host-resident weights or an integrated GPU at T8, still produces grouped execution.

## Eligibility

- The exact TritonExperts class on CUDA sees eight rows, eight int32 contiguous choices per row, FP32 routing weights, and 256 local and global experts. The existing `-1` *expert-count argument* resolves to the local bank size.
- The BF16 tensors have hidden dimension 2,048, fused gate and up weight shape 256 × 1,024 × 2,048 and down weight shape 256 × 2,048 × 512. Standard SiLU, no clamp, no input routing weights, no LoRA, no quantization, no expert biases and no deferred finalization.
- TP, EP, DP, PCP and SP sizes all equal one. No expert map, expert parallelism or expert load balancing.
- Any [reported padding mask](https://github.com/vllm-project/vllm/blob/6b5f9435bee7b3a2ec187fb79251f28711980432/vllm/model_executor/layers/fused_moe/router/base_router.py#L132-L144) keeps stock behavior, even when all bits currently read false. The contents can change during CUDA Graph replay. The decision uses tensor metadata only and never synchronizes to read IDs.

**Routing precondition.** This experiment assumes valid local expert IDs 0–255 from the ordinary router when no padding mask exists. A `-1` *route ID* has different semantics from the expert-count argument. [Native alignment](https://github.com/vllm-project/vllm/blob/6b5f9435bee7b3a2ec187fb79251f28711980432/csrc/moe/moe_align_sum_kernels.cu#L119-L130) drops invalid IDs. The [local reduction](https://github.com/vllm-project/vllm/blob/6b5f9435bee7b3a2ec187fb79251f28711980432/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L824-L838) reads the unmasked output when no expert map is present. Supplying sentinel IDs without the corresponding mask risks reading unwritten rows. Do not deploy this diagnostic on arbitrary externally provided routes. A production change needs a verified routing contract or explicit handling of invalid slots.

## CPU reproduction

Use Python 3.10 or later and Git. From this directory, point at an unmodified checkout or export of the pinned vLLM source. The test needs three Python files under `vllm/model_executor/layers/fused_moe/` including `fused_moe.py`, `modular_kernel.py` and `experts/triton_moe.py`.

~~~sh
python -B test_native_t8.py --source /path/to/pinned-vllm
~~~

The [harness](test_native_t8.py) checks SHA-256 after normalizing line endings. It applies the patch using Git inside a temporary copy. It extracts the actual `_prepare_expert_assignment`, `_weights_host_resident`, `moe_problem_size` and `TritonExperts.apply` through assignment preparation with Python's AST. Tensor metadata, tag values, the padding-mask lookup, tile lookup, CUDA platform and alignment operation are doubles. No production module imports or GPU calls occur. For pytest, set `VLLM_T8_SOURCE` to the unmodified source path. Without this variable pytest skips the module.

The run passed four CPU test groups. Six positive controls changed direct to grouped with identical selected configs. Fifty-four boundary and negative controls preserved the original results, including cases already grouped. Padding and mapped-EP handling are checked separately. Another 3,456 combinations check that omitting the new keyword preserves the unmodified helper.

## Evidence still required

A successful patch application and mocked control flow establish neither numerical correctness nor speed. Build both paths at the same pin and verify the module imports, actual dispatch, and output agreement on GPU. Poison output buffers before alternating valid and masked replays. Confirm no graph captured for masked requests switches to the experimental path. Check default and forced Triton separately. Measure complete blocks and full-model runs using identical prompts, actual executed shapes, warmed balanced deployments, P95 latency, throughput and unchanged routing. If the mask guard disables all activations in the serving environment, report zero coverage and withhold any speedup attribution.
