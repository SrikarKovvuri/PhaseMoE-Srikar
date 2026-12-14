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

## Rebuild the public routing analysis

From the repository root, run the following with NumPy and Matplotlib installed. It reads the public workload and model manifests and capture records. All outputs have the prefix `routing_` in [results/comparison](../results/comparison).

```bash
python -m qwen35_validation.integrations.analyze
```

The [audit](analyze.py) validates membership in frozen groups, generated-token alignment, scheduler row order, step and layer coverage, assignment totals and category histograms. For each saved case it recounts ordered IDs and compares against the corresponding raw summary. The public digest covers canonical JSON after decompression, including references to private tensor hashes. Verifying those tensor bytes requires the private files.

For a uniformly sampled subset of *t* distinct rows from a captured batch of eight, an expert selected by *h* rows is present with probability `1 − C(8−h,t) / C(8,t)`. Summing across the histogram gives the exact expected unique count without sampling noise. The script checks this against every possible subset at steps 1, 16, 64 and 128. Smaller subsets estimate reuse under replay of the same routes. They cannot establish actual smaller-batch serving behavior. The independent uniform baseline gives each token eight distinct selections from 256 experts.

The category table counts reuse within a category. A category with one token cannot have any such reuse. The separate category credit and summary tables include reuse across categories at the four sampled steps. Each token receives a fraction `1 − 1/h` for each of its selections, averaging across the eight slots. This shares credit equally across an expert's tokens and preserves total repeated assignments. Category comparisons are descriptive. Group ranges use complete prompt groups, without treating layers or decode steps as independent trials. In prefill an expert can occupy many tiles, so repeated assignments alone cannot measure tile savings.

The [sensitivity table](../results/comparison/routing_sensitivity.csv) separates the four sampled steps from the full 128-step trajectory and repeats the analysis on the five primary layers. The distinct-input subset requires eight different current token IDs. The EOS subset retains only steps before any member of its original group consumed the end-of-sequence token specified by the model text config. This changes the relative weight of prompt groups and early positions. Neither filter simulates request replacement or natural stopping.
