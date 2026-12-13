# Production runtime controls

## Current vLLM

The primary environment runs the Linux x86-64 vLLM 0.35.0 release, PyTorch 2.14.0+cu132, Triton 3.8.0, Transformers 5.22.0 and FlashInfer 0.7.6.post1. Both entry points use one CUDA device. The experiments run from the package source checkout without replacing the installed vLLM files. The functional and compact readers verify the SHA-256 of the installed fused_moe.py against `42823bace6b83907529adbe6380ac332862e188a4281565f93b8e6057cdd6d5b`. [Pinned release source](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/fused_moe/fused_moe.py)

**Model-selected default.** The vLLM registry routes OlmoeForCausalLM through TransformersMoEForCausalLM. Its MoEBlockFuser matches the pinned Transformers OlmoeSparseMoeBlock as a softmax gate with no renormalization. The model-factory comparator invokes that fuser, creates the official FusedMoEFactory runner and TransformersRoutedExperts class, binds the layer-zero weights, performs native post-load processing and calls the rewritten block forward. A singleton process group and native WorkspaceManager supply the same model interfaces used on one device. Its additional squeezing and reshaping operations are tensor views. The model uses GateLinear, FusedTopKRouter and the unquantized TritonExperts backend on the RTX 4060 Laptop. FlashInfer BF16 TRT-LLM requires the SM100 family. The FlashInfer CUTLASS wrapper permits SM90, SM100-family or SM120-family devices. Both guards exclude SM89 even with FlashInfer installed and its CUDA toolkit available. [Registry](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/registry.py) · [Transformers adapter](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/transformers/moe.py) · [Backend selector](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/fused_moe/oracle/unquantized.py) · [CUTLASS guard](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py) · [TRT-LLM guard](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/fused_moe/experts/trtllm_bf16_moe.py)

**Functional comparator and experimental switch.** The functional routed block composes a BF16 linear projection, the release’s fused_topk and its public fused_experts function. The default invokes the untouched function. The transparent switch temporarily forwards the call to the original assignment helper. Other variants change the assignment producer. P0/P1 also change the row reader of the two expert GEMMs. All hooks are restored after enqueue in the single-host-thread experiment. This entry point retains the public function’s workspace policy. The model-factory control separately retains the model runner’s workspace policy. Both Triton paths call try_get_optimal_moe_config, whose first lookup is vLLM’s override_config when a training or frozen configuration is supplied. [Model-selected Triton execution](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/fused_moe/experts/triton_moe.py) · [Pass-through checks](NATIVE_CONTROLS.md)

The measured WSL checkout used the following environment settings for the current model-default control. Put a working nvcc and ninja on PATH for an equivalent fresh CUDA 13.2 installation. The snapshot directory contains revision `6d84c48581ece794365f2b8e9cfb043c68ade9c5` of allenai/OLMoE-1B-7B-0924.

```bash
export CUDA_HOME=/tmp/phasemoe-audit-toolkit
export PATH="$CUDA_HOME/bin:/tmp/phasemoe-prod-runtime/bin:$PATH"
V035=/tmp/phasemoe-router-v035/env/bin/python
SNAP=/mnt/d/phasemoe-tools/model-ranged
"$V035" -c 'from router_generated_schedule.native import provenance; print(provenance())'
```

A fresh Linux virtual environment can install the official distribution and its matching PyTorch dependency with `python -m pip install vllm==0.35.0 flashinfer-python==0.7.6.post1 transformers==5.22.0`. The measured local installation reused an existing PyTorch 2.14 CUDA 13.2 dependency environment, added that environment's site-packages directory via a .pth file and installed vLLM and FlashInfer into a new venv with `--no-deps`. Each raw modern result includes its versions, source digests and the selected configurations.

## External and historical controls

The external driver runs SGLang 0.5.6 and historical vLLM 0.11.2 in separate CUDA 12.8 processes. The Python dependencies declared by the two releases differ. SGLang uses PyTorch 2.9.1+cu128, Triton 3.5.1, Transformers 4.57.1, sgl-kernel 0.3.18.post2, FlashInfer 0.5.3 and flashinfer-cubin 0.5.3. Historical vLLM uses PyTorch 2.9.0+cu128, Triton 3.5.0 and FlashInfer 0.5.2. Each process runs its own eager and graph calls in shuffled order on the same held-out activations. Raw timing across separate processes is descriptive. [SGLang 0.5.6](https://github.com/sgl-project/sglang/tree/v0.5.6/python/sglang/srt/layers/moe) · [vLLM 0.11.2](https://github.com/vllm-project/vllm/tree/v0.11.2/vllm/model_executor/layers/fused_moe)

Both processes start before router projection. Historical vLLM composes its public fused_topk and fused_experts operators. SGLang builds its released OlmoeMoE class with the original weights, a singleton process group and the checkpoint’s CUDA server settings. The model class owns its gate, TopK routing and FusedMoE runner. SGLang’s default expert path permits writing the result into X. Both drivers restore the original device activation and synchronize before every measured call, outside the event and wall-clock interval. Post-timing CUPTI traces capture kernel names, grids and block dimensions at every T. Each graph also replays on a second captured activation before timing. Both controls use their shipped expert configurations. [SGLang model code](https://github.com/sgl-project/sglang/blob/v0.5.6/python/sglang/srt/models/olmoe.py)

For a fresh environment, install each release in its own Linux CUDA 12.8 environment. The measured local WSL commands use isolated path overlays containing those wheels. The shared base virtual environment supplies its CUDA 12.8 libraries. Use a new output path each time.

```bash
SNAP=/mnt/d/phasemoe-tools/model-ranged
OLD=/tmp/phasemoe-prod-runtime/bin/python
LIBS=/tmp/phasemoe-audit-link:/tmp/phasemoe-audit-numa/usr/lib/x86_64-linux-gnu
env PYTHONPATH=/tmp/phasemoe-audit-py LD_LIBRARY_PATH="$LIBS" \
  "$OLD" -m router_generated_schedule.external --backend historical \
  --snapshot "$SNAP" --rounds 50 --output /tmp/phasemoe-historical.json.gz

SGPATH=/tmp/phasemoe-router-sgl0291:/tmp/phasemoe-router-sgl-triton:/tmp/phasemoe-router-sgl-cubin
SGPATH="$SGPATH":/tmp/phasemoe-audit-sgl-kernel:/tmp/phasemoe-audit-more:/tmp/phasemoe-audit-py
env PYTHONPATH="$SGPATH" LD_LIBRARY_PATH="$LIBS" \
  CUDA_HOME=/home/skovvuri/phasemoe-venv/lib/python3.12/site-packages/nvidia/cuda_runtime \
  "$OLD" -m router_generated_schedule.external --backend sglang \
  --snapshot "$SNAP" --rounds 50 --output /tmp/phasemoe-sglang.json.gz
```

## External measurements

Five held-out trials and 50 paired eager/graph rounds per trial ran for each workload. Every entry below gives the median of the five trial medians for GPU events, in microseconds per complete routed batch. SGLang’s eight kernels include separate align and count/sort launches. At T1 its two Triton GEMM grids each contained 3,968 CTAs. Historical vLLM’s two T1 grids contained 512 CTAs each. Other T values have distinct grids in the raw profiles.

| Input | T | SGLang graph | SGLang eager | Historical vLLM graph | Historical vLLM eager |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent decode | 1 | 586.8 | 969.2 | 583.7 | 988.2 |
| Independent decode | 2 | 667.6 | 1,053.7 | 635.4 | 869.9 |
| Independent decode | 3 | 676.4 | 1,117.7 | 767.5 | 1,129.0 |
| Independent decode | 4 | 632.3 | 1,035.3 | 647.7 | 997.4 |
| Independent decode | 8 | 740.4 | 1,329.7 | 742.4 | 1,091.6 |
| First-layer prefill | 1 | 586.8 | 1,012.2 | 547.3 | 830.0 |
| First-layer prefill | 2 | 958.5 | 1,564.2 | 983.6 | 1,253.4 |
| First-layer prefill | 3 | 1,317.9 | 2,120.7 | 1,385.5 | 1,710.6 |
| First-layer prefill | 4 | 1,567.7 | 2,142.7 | 1,514.5 | 2,092.0 |
| First-layer prefill | 8 | 2,393.1 | 2,951.2 | 2,260.5 | 2,893.8 |

Both methods passed the route-order, probability, FP32 output and changed-input graph checks on all 75 rows per release, including synthetic inputs. The maximum original-input probability difference against full-softmax selection was 5.96 × 10⁻⁸. The raw files also contain synchronized wall and host-submit samples, per-trial ranges, the actual selected slot IDs, kernel names, grids and durations. The SGLang process completed timing, profiling and archive writes, then waited during distributed teardown. It was released before historical timing. The reproduction driver now explicitly tears down the singleton process group. [SGLang results](raw/sglang.json.gz) · [SGLang telemetry](raw/sglang.json.telemetry.csv) · [Historical results](raw/historical.json.gz) · [Historical telemetry](raw/historical.json.telemetry.csv)
