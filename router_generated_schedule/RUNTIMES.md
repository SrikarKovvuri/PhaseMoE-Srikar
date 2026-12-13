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

The external driver measures SGLang 0.5.6 and the earlier vLLM 0.11.2 control together in their CUDA 12.8 environment. It calls their released fused_topk and fused_experts operators, including router projection from the original X on every call. SGLang initializes its ordinary CUDA server settings and a non-inplace MoeRunnerConfig, and supplies StandardTopKOutput to its BF16 Triton expert operator. Its native kernel package is sgl-kernel 0.3.18.post2. Both backends use their shipped configuration, PyTorch 2.9.0+cu128 and Triton 3.5.0. SGLang’s activation requires FlashInfer 0.5.3. External and historical latencies are paired within this environment. Comparisons to the modern suite span processes, software stacks and measurement intervals. [SGLang 0.5.6](https://github.com/sgl-project/sglang/tree/v0.5.6/python/sglang/srt/layers/moe) · [vLLM 0.11.2](https://github.com/vllm-project/vllm/tree/v0.11.2/vllm/model_executor/layers/fused_moe)

Run the command below from the repository root on the measured WSL installation. The isolated environment’s .pth file includes the vLLM/SGLang releases and the base CUDA-enabled PyTorch environment. PYTHONPATH selects the matching sgl-kernel 0.3.18.post2, FlashInfer 0.5.3 and Transformers 4.57.1. The output path must be new.

```bash
SNAP=/mnt/d/phasemoe-tools/model-ranged
env CUDA_HOME=/home/skovvuri/phasemoe-venv/lib/python3.12/site-packages/nvidia/cuda_runtime \
  PYTHONPATH=/tmp/phasemoe-audit-sgl-kernel:/tmp/phasemoe-audit-more:/tmp/phasemoe-audit-py \
  LD_LIBRARY_PATH=/tmp/phasemoe-audit-link:/tmp/phasemoe-audit-numa/usr/lib/x86_64-linux-gnu \
  /tmp/phasemoe-prod-runtime/bin/python -m router_generated_schedule.external \
  --snapshot "$SNAP" --rounds 50 --output /tmp/phasemoe-external.json.gz
```

