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

A histogram over 64 expert IDs and an exclusive scan determine the start of each segment. A stable counting sort additionally needs each assignment’s rank among preceding assignments to that expert. Warp ballots and population counts can compute these ranks locally; a multi-block version also needs preceding block counts. CUB documents shared-memory histogram and scan primitives. CUTLASS distinguishes cooperative device-side searches for grouped tiles from host-precomputed schedules. Dynamic routes require charging for whichever schedule construction runs per inference. [CUDA warp vote primitives](https://docs.nvidia.com/cuda/archive/12.6.1/cuda-c-programming-guide/index.html#warp-vote-functions), [NVIDIA CUB primitives](https://github.com/NVIDIA/cccl/tree/main/cub/cub/block), [CUTLASS grouped schedulers](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html).

Direct assignment-indexed execution trades the grouping step for repeated expert weight accesses and less reuse. Later vLLM implementations also expose a small-batch path with naive expert-block assignment. PhaseMoE’s contribution here is its independently implemented staging, schedules and matched measurements on this GPU. Histogram/scan packing, direct expert indexing and shape-dependent backend selection are established techniques. [vLLM expert-assignment implementation](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/fused_moe/fused_moe/).

## Held-out RTX 4060 results

The initial comparison used vLLM’s shipped fallback because version 0.11.2 has no tuning file for this GPU. At T=128, the median paired graph ratio of the staged adapter latency to B was 2.065×. A separate sweep over nine M/N/K/warp configurations selected 16/128/32 with four warps at that shape. With device-specific tuning the same ratio was **0.908×**. All conclusions below use paired trials from the tuned run. Raw default timings remain available for comparison. [Default run](raw/paired.json.gz), [training](raw/tuning.json.gz), [frozen device table](configs), [confirmation](raw/tuned_confirmation.json.gz).

Each cell gives the median of three trial medians, in GPU-event microseconds per entire supplied-routing block. The published API includes its usual workspace allocations; upstream and staged use preallocated buffers. The stock public API and the stock kernel harness returned identical BF16 outputs for both captured input states in all 15 workloads. Against PhaseMoE, stock vLLM differed in 60.3–65.3% of output elements while passing the declared tolerance. The staged adapter matched B bit-for-bit on all 30 state checks.

| Tokens | Mode | B | F | D5 | vLLM public API | vLLM staged adapter | Adapter / F, trial range |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Eager | 1,261 | 647 | 637 | 1,065 | 863 | 1.119–1.454× |
| 1 | Graph | 614 | 542 | 577 | 590 | 570 | 1.042–1.101× |
| 8 | Eager | 3,024 | 2,604 | 4,044 | 2,991 | 2,695 | 1.010–1.041× |
| 8 | Graph | 2,586 | 2,480 | 3,982 | 2,474 | 2,466 | 0.994–1.002× |
| 32 | Eager | 4,297 | 3,840 | 15,544 | 4,331 | 4,003 | 1.042–1.045× |
| 32 | Graph | 3,896 | 3,729 | 15,631 | 3,816 | 3,711 | 0.995–1.020× |
| 128 | Eager | 7,066 | 6,577 | — | 6,817 | 6,279 | 0.952–0.956× |
| 128 | Graph | 6,587 | 6,387 | — | 6,145 | 6,006 | 0.920–0.940× |
| 512 | Eager | 14,757 | 14,311 | — | 14,216 | 13,584 | 0.941–0.949× |
| 512 | Graph | 14,302 | 14,001 | — | 13,512 | 13,315 | 0.942–0.951× |

**The repeatable 5% improvement over the tuned, contract-matched adapter occurs only at T=1 in eager execution** for F and D5. Under graph replay, none of the research methods beat the adapter by 5% in all three trials. At T=8 and 32 the graph results for F and the staged adapter are within about 2% across the individual trials. At T=128 and 512, the tuned adapter is faster. This evidence covers one GPU, one FFN shape, one uniform synthetic routing family and two input states per token count and seed.

Across the two runs, the one-time weight transformation took 96.4 and 150.8 ms. The tuned public API’s first invocations ranged from 0.92 to 537 ms, including any lazy setup or JIT cache loading. These startup measurements precede warmup. The six observed public kernels at T=1 were an int64/int32 copy, a small-batch expert-alignment kernel, two calls to `fused_moe_kernel` with native SwiGLU between them, and a CUDA reduction. B, F and D launched 17, 4 and 3 kernels respectively. The full kernel names, all latency observations, synchronized wall and submission times, and one-second clock/power logs accompany the raw results. [Telemetry](raw/tuned_confirmation.json.telemetry.csv).

### Device-specific tuning and public API reproduction

Train on seeds 101 and 202. Each candidate sees the same complete graph-captured native block. Select by the median of per-trial relative timings across both training seeds. Evaluate on seeds 0, 11 and 22 using separate shuffled paired rounds and alternating inputs. The native API reads the same frozen JSON through `VLLM_TUNED_CONFIG_FOLDER`. Its independent kernel trace and bitwise equality to the preallocated stock harness confirm the actual backend selected.

```bash
$PY production_baseline/tune.py --wheel "$WHEEL" --config-dir /tmp/olmoe-configs --output /tmp/olmoe-tuning.json.gz

# Fresh Linux environment for the complete public serving package
python3.12 -m venv /tmp/olmoe-vllm
RT=/tmp/olmoe-vllm/bin/python
$RT -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
$RT -m pip install vllm==0.11.2 transformers==4.57.1 numpy==2.2.6
SITE=$($RT -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
$RT production_baseline/compare.py --wheel "$SITE" --include-research --public-api --config-dir /tmp/olmoe-configs --output /tmp/olmoe-confirmation.json.gz
$RT production_baseline/summarize.py /tmp/olmoe-confirmation.json.gz
```

### Independent dispatcher check

A second held-out experiment added the trained host dispatcher as another measured callable in each paired round. The eight per-token expert IDs, weights and activations changed between two device-buffer states. The actual host decision selected D5 for T=1 in eager mode and F for the other cases here. Both checkpoint-transfer workers were paused during this run; the earlier default and tuned runs had background network and disk I/O. [Fresh paired measurements](raw/policy_confirmation.json.gz), [clock and power samples](raw/policy_confirmation.json.telemetry.csv).

| Tokens | Eager policy, µs | Eager adapter, µs | Adapter / policy across trials | Graph policy, µs | Graph adapter, µs | Adapter / policy across trials |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 640 | 747 | 1.149–1.167× | 547 | 573 | 1.024–1.049× |
| 8 | 2,771 | 2,833 | 0.998–1.032× | 2,667 | 2,679 | 0.972–1.004× |
| 32 | 3,966 | 4,194 | 1.036–1.121× | 3,868 | 3,981 | 1.016–1.036× |
| 128 | 6,760 | 6,388 | 0.934–0.951× | 6,637 | 6,214 | 0.933–0.936× |
| 512 | 14,131 | 13,493 | 0.948–0.964× | 13,876 | 12,980 | 0.914–0.949× |

Across all three new seeds, only eager T=1 exceeded 1.05× relative to the matched adapter. The range for synchronized wall time at that point was 1.127–1.143×. The native public API’s graph time at T=1 yielded 1.051–1.074× against this policy, under native vLLM rounding. The table uses the staged comparison throughout.

```bash
$RT production_baseline/compare.py --wheel "$SITE" --include-research --public-api --config-dir production_baseline/configs --policy adaptive_execution/frozen.json --seeds 37 53 71 --repetitions 24 --output /tmp/olmoe-policy.json.gz
```

### Hardware counter probe

Nsight Compute 2025.1.1 connected to the grouped T=8 process. The NVIDIA driver denied access to device 0’s performance counters with `ERR_NVGPUCTRPERM`. The exact CLI invocation, GPU process response and exit code are saved. Hardware DRAM traffic, L2 hit rate and active-warp percentages are unavailable under this host setting. [Raw counter probe](raw/nsight_compute.json), [NVIDIA’s counter-permissions reference](https://developer.nvidia.com/ERR_NVGPUCTRPERM).

```bash
$PY production_baseline/profile_counters.py --ncu /path/to/ncu --output /tmp/olmoe-counters.json
```

### Focused single-token tile follow-up

The independent narrow-tile study qualified a T=1 gate tile with N=32. With the checkpoint downloads paused, 64 paired rounds per new seed compared this candidate to public vLLM, the matched adapter and the earlier research kernels. Against the adapter, the narrow path gained **1.218–1.265× in eager event time** and 1.208–1.259× in synchronized wall time. Its graph gain was 1.011–1.028× by events and 1.019–1.042× by wall time. The graph comparison against F ranged from 0.974× to 1.013× by events. The graph results again fall below the 5% all-trial threshold. [Raw T=1 measurements](raw/t1_narrow_confirmation.json.gz), [frozen tile](../direct_indexed/narrow-selected.json).

```bash
$RT production_baseline/compare.py --wheel "$SITE" --include-research --public-api --config-dir production_baseline/configs --narrow-direct direct_indexed/narrow-selected.json --tokens 1 --seeds 907 1009 1103 --repetitions 64 --output /tmp/olmoe-narrow.json.gz
```

## Genuine OLMoE decode capture

CPU prefill took 387.5 seconds while the streamed weights were cold. The four subsequent single-token forwards took 64.2, 46.7, 58.5 and 55.0 seconds. These single observations describe trace collection on WSL-mounted storage. The capture log records the exact command, verified shard digests and checks. [Capture record](raw/capture_record.json).

The complete pinned BF16 checkpoint generated the continuation ` that a CPU is designed` from the prompt `The main difference between a CPU and a GPU is`. Prefill predicted token 326. Four forward passes then consumed tokens 326, 247, 12874 and 310 with the preceding KV cache; the fourth predicted token 4158. Each pass retained the top-eight route at all 16 layers. The first layer used 21 distinct experts across the four steps, and the last used 18. Each individual row contained eight distinct experts. These are four consecutive single-token steps in one request. [Router values and token IDs](raw/decode_routes.json).

All three original weight shards passed the Hub’s SHA-256 checks. Their headers contain 3,072 expert and 147 other parameters, all BF16. Each 64-expert layer in PhaseMoE’s native transposed layout requires 768 MiB. The loader reads one original layer from the external checkpoint. The captured block tensors are the normalized MoE input and the native expert block return before the residual addition, stored losslessly at layers 0 and 15. There are 16 contiguous, finite BF16 tensors of shape [1, 2048]. The measurement artifact is 66,936 bytes with SHA-256 `70e01df830cd6194247a57250d2d8348a503aa76138d4cbf0dd366fbcb430934`. [Captured block inputs and native outputs](raw/decode_io.safetensors), [weight loader](real_inputs.py).

Transformers 4.46.3 selected experts from FP32 softmax values and cast the selected routing weights to BF16 in the model path. The JSON retains both versions. Its `weights` field holds the FP32 values supplied to PhaseMoE, and `weights_as_used_by_transformers` records the BF16 cast. The generated token chain always came from the original model. The CPU capture used the original Transformers layer implementations with their trained BF16 parameters streamed one layer at a time. An offline regression compared this loader to ordinary resident inference and verified three KV-cached token steps, 12 native BF16 block tensors, and every matrix in two small expert banks exactly.

```bash
$PY production_baseline/validate_capture.py
$PY production_baseline/download_ranges.py /path/with/space/olmoe --workers 8
$PY production_baseline/decode_capture.py --snapshot /path/with/space/olmoe --stream-layers --steps 4 --output /tmp/decode_routes.json --tensor-output /tmp/decode_io.safetensors
```
