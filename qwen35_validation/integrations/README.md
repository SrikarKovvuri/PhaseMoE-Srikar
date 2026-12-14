# Qwen3.5 capture and serving hooks

Run inside the pinned vLLM image after preparing and verifying the local checkpoint and prompt cache. Keep the state directory outside any public results export. The launcher supplies `PHASE_DEADLINE` as a Unix timestamp and enforces the outer timeout.

```bash
python -m qwen35_validation.integrations.capture \
  --model /weights/model --inputs /weights/prompts/inputs.json \
  --out /out/capture --states /states
```

The default run replays two frozen development groups and five held-out groups. Use `--split dev` followed by `--split heldout` for staged execution with the same directories. A resume requires both directories. Use `--split unseen` with new directories for any independent confirmation. `--length`, `--batch-tokens` and `--memory` default to 2048, 2048 and 0.945. The batch budget must hold the largest complete prompt group. Set `QWEN_LOAD_THREADS` to a positive integer to opt into the pinned multithreaded safetensors loader.

## Synchronized capture

The automatic BF16 engine runs text only at TP1 in eager mode. The client pauses generation, submits eight requests, maps their internal request IDs to the frozen manifest and resumes together. Prefill emits output token 1. Decode step *d* consumes output token *d* and predicts token *d + 1*. We request 129 tokens with EOS ignored to observe 128 decode steps. The worker checks CPU counters, token positions, row boundaries, padding and distinct request IDs on every step. The client checks every recorded decode input against the actual generated prefix using the recorded row order. A partial or desynchronized group fails validation.

[NVIDIA Qwen3.5](https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/vllm/models/qwen3_5/nvidia/model.py#L353-L358) uses [Qwen3NextSparseMoeBlock](https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/vllm/model_executor/models/qwen3_next.py#L208-L300). The worker copies the block input before calling the original module. It observes post-selection weights and ordered IDs at [RoutedExperts.forward_modular](https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/vllm/model_executor/layers/fused_moe/routed_experts.py#L1457-L1492), then copies the complete block output including the gated shared expert. Only the eight routed selections enter occupancy counts. Unobserved layers, malformed IDs and unsupported routes fail closed.

- `/states/index.jsonl` identifies private per-layer files. Each contains CPU tensors `x` and `y` of shape [8, 2048] in BF16 and `ids` and `weights` of shape [8, 8] in INT32 and FP32. Capture covers all 40 layers at steps 1, 16, 64 and 128.
- `cases.jsonl` records file hashes, IDs, row order and occupancy. A histogram entry at index *k* counts experts assigned *k* rows. The number of repeated assignments equals total assignments minus unique experts.
- Each group has a summary, a compressed per-step and per-layer record, and an acceptance receipt. `occupancy.csv` aggregates exact observations by layer, decode window, prompt category and batch size. Category subsets describe rows within one batch. Their repeat fractions exclude sharing across categories.

## Serving

[The worker extension](bridge.py) leaves stock timing unmodified. Serving B selects Triton at load time and retains its native dispatch and configuration. Its operator diagnostic records the geometry actually observed for each executed size. The separate block study tunes its direct control. Arms C–E select Triton at load time and install [the kernel patch](../benchmarks/kernel/patch.py) for eligible calls. A frozen per-arm shape list defaults to T8. Unsupported calls remain on that arm's native backend. The measured comparison with A includes any backend switch.

Scheduler probes temporarily wrap the outer model runner after timing and restore it when the probe ends. Their shape counts are multiplied by 40 and activation is unknown. Separate operator diagnostics capture route IDs and path markers on the GPU in the graphs themselves. The current layer is bound inside the opaque `MoERunner._forward_impl` call at graph capture. Each real forward clears the markers, checks that all 40 layers wrote fresh records and analyzes live rows only. Operator probes synchronize and must stay out of serving timings.
