# Production MoE comparison

The workload starts with contiguous BF16 token activations, 64 resident BF16 expert weight sets, eight int64 expert IDs per token and FP32 routing weights. It ends with the BF16 block output in token order. Every measured call sees the supplied routes. The router linear layer, model loading and attention are outside this boundary.

## Implementations

- **B** is PhaseMoE’s preallocated grouped block using the separately frozen B1 configuration. `graph_B` is its B2 replay.
- **upstream** runs vLLM 0.11.2’s CUDA expert alignment, unmodified Triton BF16 grouped projections, native SwiGLU and CUDA MoE sum. The second projection multiplies the FP32 accumulator by the routing weight, then stores BF16. The [published implementation](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/fused_moe/fused_moe.py) defines this ordering. The driver retains static workspaces for capture.
- **staged** uses the same wheel, configuration, alignment and projection kernels. An independent SwiGLU epilogue reproduces PhaseMoE’s FP32 arithmetic between BF16 stores. The down kernel stores BF16 per assignment, then an eight-slot FP32 weighted combine rounds once to BF16. This is a contract-matched adapter around production kernels. Ordinary tolerance agreement with the stock path cannot prove identical semantics. A scalar counterexample is in [the probe](raw/wheel_probe.json).
- With `--include-research`, **F** and **D** use the same changing routes and paired rounds. D is measured through 32 tokens. Every graph replays both route changes during the correctness checks.

`vllm_backend.py` reads four functions unchanged from the Apache-2.0 licensed vLLM wheel. The SHA-256 check pins the source before importing it into Triton. The CUDA operators come directly from the wheel’s shared libraries. This minimal loader lets the kernel comparison run alongside the project’s existing Torch and Transformers versions. A full server scheduler and attention backend are outside the measured block. The driver records the exact config file or fallback, kernel sequence from a separate profiler call, raw per-round event/wall/submit latency, first-call time, and original route fingerprints.

The upstream input layout is [expert, output, input]. The one-time weight conversion packs gate and up into one tensor and transposes down. It consumes 768 MiB for the full expert bank. Each measured invocation converts the common int64 route IDs into the backend’s int32 workspace and rebuilds alignment. Route replacement before the paired interval models arrival of new inputs. Pre-captured graphs retain stable addresses and repeat the conversion and alignment on every replay.

## Reproduce on WSL

Use the project’s existing CUDA 12.8, PyTorch 2.9.0, Triton 3.5.0 environment. Run from the repository root.

```bash
PY=/home/skovvuri/phasemoe-venv/bin/python
WHEEL=/tmp/phasemoe-prod-0112
$PY -m pip install --no-deps --no-cache-dir --target "$WHEEL" vllm==0.11.2 sglang==0.5.6
CUDA_VISIBLE_DEVICES= $PY production_baseline/probe.py --wheel "$WHEEL" --output /tmp/moe-probe.json
$PY production_baseline/compare.py --wheel "$WHEEL" --include-research --output /tmp/moe-production.json.gz
```

The optional route capture uses checkpoint revision `6d84c48581ece794365f2b8e9cfb043c68ade9c5` of AllenAI OLMoE-1B-7B-0924. The three shards total 13,838,721,960 bytes. The script feeds each greedy model output back as the next input with the KV cache. It records IDs and weights at each layer for actual single-token decode steps. Full inference runs on CPU to fit the model. Stored IDs and weights can subsequently drive GPU block measurements.

```bash
$PY production_baseline/download_ranges.py /path/with/space/olmoe --workers 8
$PY production_baseline/decode_capture.py --snapshot /path/with/space/olmoe --output /tmp/olmoe-decode.json
```

## Related techniques

The tested vLLM version groups assignment indices by expert, pads to the M tile, gathers activation rows in the expert kernel and writes by assignment. SGLang similarly prepares kernel-consumable expert blocks. Its pinned BF16 Triton down path also weights the accumulator before the output store. A second timing of that arithmetic would face the same contract issue. [vLLM alignment](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/fused_moe/moe_align_block_size.py), [SGLang alignment](https://github.com/sgl-project/sglang/blob/v0.5.6/python/sglang/srt/layers/moe/fused_moe_triton/moe_align_block_size.py), [SGLang expert kernel](https://github.com/sgl-project/sglang/blob/v0.5.6/python/sglang/srt/layers/moe/fused_moe_triton/fused_moe_triton_kernels.py).

A histogram over 64 expert IDs and an exclusive scan determine the start of each segment. A stable counting sort additionally needs each assignment’s rank among preceding assignments to that expert. Warp ballots and population counts can compute these ranks locally; a multi-block version also needs preceding block counts. CUB documents shared-memory histogram and scan primitives. CUTLASS distinguishes cooperative device-side searches for grouped tiles from host-precomputed schedules. Dynamic routes require charging for whichever schedule construction runs per inference. [CUDA warp vote primitives](https://docs.nvidia.com/cuda/archive/12.6.1/cuda-c-programming-guide/index.html#warp-vote-functions), [NVIDIA CUB primitives](https://nvidia.github.io/cccl/cub/), [CUTLASS grouped schedulers](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html).

Direct assignment-indexed execution trades the grouping step for repeated expert weight accesses and less reuse. Later vLLM implementations also expose a small-batch path with naive expert-block assignment. PhaseMoE’s contribution here is its independently implemented staging, schedules and matched measurements on this GPU. Histogram/scan packing, direct expert indexing and shape-dependent backend selection are established techniques. [vLLM expert-assignment implementation](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/fused_moe/fused_moe/).
