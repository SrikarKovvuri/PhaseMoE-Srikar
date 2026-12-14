# Phase 2B serving protocol

The client talks directly to the same [AsyncLLM generator](https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/vllm/v1/engine/async_llm.py) used by the pinned vLLM server. A separate production engine-core process executes all 16 pretrained layers, continuous batching, attention, KV-cache management, graph replay and token generation. Latencies include engine input processing, scheduling, detokenization and local stream delivery. They exclude HTTP and external network transport.

Each deployment uses one GPU, BF16, TP1, seed 73, a 2,048-token context, a 2,048-token scheduling budget, 16 sequence slots and a 0.80 memory utilization target. Prefix caching is disabled across arms. Graph behavior is the production default. The startup record saves resolved settings and GPU memory samples. Install the same worker extension on each variant before graph capture. The ordinary production timing path leaves the stock implementation unchanged.

The Modal launcher invokes this module only after block selection and checkpoint preparation. For an already allocated environment, use a fresh output directory or resume the same frozen study.

```bash
python -m cross_hardware_validation.benchmarks.serving.run \
  --snapshot /weights/model --selection /out/l40s/kernel/selection.json \
  --out /out/l40s/serving --seconds 1800
```

Change the output and selection paths together for H100. The seconds limit is local to this subprocess. The Modal controller enforces the overall spending limit.

## Correctness and coverage

1. Start separate diagnostic deployments for the shipped engine, a tuned control if distinct, and the development-selected optimization. If the production backend differs from Triton, retain automatic stock and identify controlled Triton comparisons in `session.json`.
2. Queue independent predetermined prompts together before resuming the scheduler at concurrency 1, 2, 4 and 8. Compare twelve greedy tokens per request, output lengths, selected log probabilities, and aligned routing samples at layers 0, 8 and 15. Repeat the two-request check on stock. A token mismatch disqualifies the variant. Log-probability deltas and route discrepancies remain visible in `gates.json` and the original traces. Agreement is limited to these checks.
3. Run shorter diagnostic traces at normal client arrivals. Collect executed and live counts separately. The optimized paths require positive activation during two-request decode and evidence that T2 graphs captured all 16 layers. The native dispatch candidate can also run as a fallback or secondary arm when eligible and affordable.
4. Before measuring each clean deployment, replay the two-request check without detailed instrumentation. Reject a mismatch. Recheck graph capture on every timed deployment. Keep all generated token IDs for later comparisons. `generated.csv` reports the first difference from automatic stock for each paired timed request. `within_variant.csv` compares identical prompts and generation lengths across reshuffled repetitions within the same implementation. Dynamic batching can change trajectories. Use the controlled checks and within-variant comparisons together when interpreting differences.

The minimal B arm ordinarily changes only dispatch at the tuned control tile. If that tuned control fails the greedy or execution gate, use the shipped geometry for B and label it in `session.json` and `minimal_selection.json`. The original failing control remains in the diagnostics. In this case no transfer estimate uses the unmatched tuned tile.

## Workloads and timing

The [request bank](../../workloads/serving.py) is independent of the tuning and correctness data. On the pinned tokenizer the 24 short prompts span 64–73 tokens and the longer project logs span 518–586. Sample without replacement within each trial. Shuffle per repetition with the same manifest for all arms. Generate greedily with EOS ignored to keep lengths fixed. These completion tests measure system performance, not answer quality.

| Workload | Concurrency | Output tokens | Traffic |
|---|---|---|---|
| Decode | 1, 2, 4, 8 | 256 | Short independent prompts, closed loop |
| Long | 2, 8 | 128 | Fictional field logs, closed loop |
| Mixed | 2, 4, 8 | 32–192 | Staggered fixed arrivals with bounded admission |
| Similar | 2 | 96 | Templated unit conversions for sensitivity only |

The default target is 16 requests per decode cell, eight per secondary cell and three trial repetitions. Before timing, estimate admission from stock diagnostic duration, startup time and the remaining deadline. Drop secondary workloads, then reduce the decode count to eight and finally reduce repetitions if necessary. Keep the resulting `manifest.json` fixed on resume. A reduced repetition count is exploratory. Reverse deployment order on alternate repetitions and keep adjacent identical deployments warm. Each cell also receives its own warmup at the requested concurrency. No diagnostic timers run inside primary timed graphs.

## Reduction

```bash
python -m cross_hardware_validation.benchmarks.serving.reduce --root /out/l40s/serving
python -m pytest -q cross_hardware_validation/benchmarks/serving/test_serving.py
```

- `raw/*.json.gz` contains host-relative token timestamps, chunk sizes, request starts, prompt lengths, generated IDs, errors and per-trial metrics. TTFT runs to the first token. ITL uses consecutive token deliveries, including zero intervals within coalesced chunks. TPOT divides last-minus-first delivery by output length minus one per request. End-to-end latency runs through stream completion. Mixed requests include admission queue time.
- `trials.csv` preserves deployment evidence, failures and coalesced-token counts. `means.csv` averages per-trial statistics. Memory is the largest post-trial device sample, including the KV reservation. It is not a continuous peak measurement.
- `ratios.csv` compares matched trials. Throughput uses variant divided by baseline. Latency uses baseline divided by variant. Each column gives the median paired speedup with its observed range and a descriptive 95% percentile bootstrap from 1,500 whole-trial resamples for at least three repetitions. Three trials provide limited uncertainty resolution. Ratios need not equal ratios of means.
- `coverage.csv` and `trace/` quantify executed shapes, worker activation and sampled routes on separate diagnostic replays. `transfer.csv` uses the eligible fraction of diagnostic model-forward time and the corresponding Phase 2A T2 event speedup. This Amdahl estimate omits frontend and scheduling overhead. Traffic and diagnostic instrumentation can change the mix. The estimate is skipped when changing backends would confound the affected fraction.
- `non_moe_forward_us` includes attention and all other GPU work inside the measured forward interval. `diagnostic_residual_us` is diagnostic wall time minus summed model-forward events. It includes the client, synchronization, data collection, scheduling and other work outside forward execution. Neither residual isolates KV management, attention or scheduling individually.
