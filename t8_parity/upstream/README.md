# SM90 eight-row opt-in patch

The target is [vLLM 6b5f9435](https://github.com/vllm-project/vllm/commit/6b5f9435bee7b3a2ec187fb79251f28711980432). The automatic backend selection and CuTeDSL weight conversion stay in place. Set `VLLM_USE_SM90_IMPLICIT_T8=1` **before model construction** in a fresh process. Leave it unset for the stock control. The default is off.

The patch specializes PhaseMoE’s frozen Y / f7 path. Each warp examines 64 contiguous int32 route IDs with two ballots. The earliest slot for each expert owns its output tile. Eight bits encode one token, so a single set bit selects the output slot. The packed first projection reads groups of eight up and eight gate rows, evaluates FP32 `(gate / (1 + exp(-gate))) * up`, and rounds once to BF16. Both projections use a 64-column input weight tile, K=128, four warps and four stages. The second projection emits unweighted BF16 rows. A one-warp, 128-column reduction applies FP32 router weights by FMA in original slot order.

## Eligibility and scope

* Only the [SM90 CuTeDSL class](https://github.com/vllm-project/vllm/blob/6b5f9435bee7b3a2ec187fb79251f28711980432/vllm/model_executor/layers/fused_moe/experts/flashinfer_cutedsl_sm90_moe.py#L121-L131) selected by the automatic backend can enter. It already requires an available FlashInfer BF16 kernel on SM90. The opt-in applies to equivalent shapes on that architecture across device SKUs and model names.
* The layer factory requires an exact `FusedTopKRouter` and ordinary local execution without expert substitution, EP, EPLB, LoRA, bias, quantization or speculative decoding. The invocation checks unclamped SiLU, unweighted inputs, contiguous tensors, 256 experts, eight routes, 2,048 hidden features and 512 intermediate features. The router and shared path remain untouched.
* This is an **executed** eight-row specialization. It handles graph replay with fewer live rows by discarding negative IDs and zeroing skipped rows. Other row counts run the original implementation. This also permits eight-row prefill or mixed steps. To isolate eight live decode tokens, give both engines the same capture sizes including 7 and 8, then verify actual live and executed counts and phase during a separate replay.
* Valid positive expert IDs must be distinct within each token. The reader relies on the actual router’s top-k contract. It does not scan arbitrary directly supplied IDs or support external route modification after routing. Repeated positive IDs in one token can leave slots unwritten. Do not expose this function as an independent public op. The guard does not assert that a runtime monkeypatch has kept the original router in place.

## Reproduce

Use a clean checkout at the pinned commit and an environment built for it. Run these from the checkout, setting `PORT` to the directory containing this patch.

```bash
git rev-parse HEAD
git apply --check --whitespace=error "$PORT/sm90_implicit_t8.patch"
git apply "$PORT/sm90_implicit_t8.patch"
VLLM_T8_SOURCE="$PWD" python -m pytest -q "$PORT/check_candidate.py"
# On a compatible H100 with vLLM, Triton and FlashInfer installed
python -m pytest -q tests/kernels/moe/test_flashinfer_cutedsl_sm90_moe.py
```

All five original files matched the Git tree objects and patch application reproduced the expected six files. The 54 CPU checks cover the exact factory predicate, dispatch with mocked GPU calls, and arithmetic checks on packed rows and routing masks. The GPU test in the patch compares against packed FlashInfer and replays graphs with changing masks, overlap and activations. It has not been run. This patch has no vLLM performance result of its own. Rebuild and test it on this pin before attributing measurements from the separate experimental integration to it. Check startup, real graph activation, numerical agreement, non-target shapes and end-to-end timing against the same checkout with the flag off.


### Standalone port check

The kernel module extracted from the patch passed [64 local graph replays](../results/port_local.json) against the frozen research kernel, including overlap, disjoint routes, partial masks and completely idle rows. The script verifies the source hash and imports real Triton through a stub for the vLLM import shim. This RTX 4060 comparison checks the translation of the code. It does not exercise production dispatch, SM90 code generation or the native FlashInfer test above.

```bash
python "$PORT/check_kernels.py" "$PWD"
```
