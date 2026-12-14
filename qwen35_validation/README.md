# Phase 3 · Does grouping help real Qwen3.5 decoding?

**Complete MoE block, eight live decode rows, one H100.** Each entry is mean GPU event / synchronized wall time in µs. The first run used five groups of eight prompts. A different H100 replayed four new groups with the same frozen settings.

| Implementation | Held out, 100 cases | New prompts, 80 cases | GPU speedup over automatic, first / repeat |
|---|---:|---:|---:|
| A · Automatic FlashInfer CuTeDSL | 154.70 / 169.37 | 144.49 / 158.05 | 1.000× / 1.000× |
| N · Unchanged Triton | 165.40 / 180.10 | 154.77 / 168.28 | 0.935× / 0.934× |
| B · Tuned direct Triton | 160.49 / 175.15 | 147.47 / 160.99 | 0.964× / 0.980× |
| C · Tuned native grouping | 155.98 / 170.65 | 144.73 / 158.24 | 0.992× / 0.998× |
| D · Standalone builder | 152.61 / 167.30 | 142.02 / 155.49 | 1.014× / 1.017× |
| E · Implicit ownership | **151.96 / 166.63** | **141.18 / 154.68** | **1.018× / 1.023×** |

**Complete model, concurrency eight.** Each trial streams 32 requests with 128 generated tokens per request. B here is unchanged Triton, equivalent to N above. Absolute columns average five per-trial statistics. Percentages are medians of paired throughput changes within a run. Parentheses give the observed range. All latency columns are in ms.

| Run and path | Output tok/s | ITL P50 / P95 | TTFT P95 | Completion P95 | Throughput vs unchanged Triton |
|---|---:|---:|---:|---:|---:|
| Held out · A automatic | 875.24 | 8.39 / 8.72 | 118.71 | 1,179.57 | different outputs |
| Held out · B unchanged | 854.88 | 8.60 / 8.83 | 119.70 | 1,208.79 | reference |
| Held out · D builder | 879.89 | 8.31 / 8.59 | 120.09 | 1,176.57 | +2.79% (+2.18 to +3.69%) |
| Repeat · A automatic | 847.88 | 8.38 / 8.84 | 152.65 | 1,217.23 | different outputs |
| Repeat · B unchanged | 828.95 | 8.60 / 8.96 | 151.35 | 1,241.71 | reference |
| Repeat · D builder | 850.57 | 8.30 / 8.70 | 158.11 | 1,210.35 | +2.55% (+2.29 to +2.94%) |
| Repeat · E implicit | **866.29** | **8.13 / 8.56** | 156.04 | **1,189.78** | **+4.62% (+4.17 to +4.86%)** |

The repeat used the frozen 32-prompt validation set and a complete untimed pass at each concurrency on a fresh H100. E appears in the development screen and repeat. The prespecified balanced confirmation selected D only. [The interrupted first attempt](results/serving/replicate/) is reported separately below.

## Decision

1. **Does grouping beat automatic vLLM?** On complete T8 blocks, yes, by a small amount with our specialized methods. E saved 2.74 µs and 3.31 µs per block on two H100s, beating automatic in all nine group means on both clocks. Neither D nor E reached 1.05× against automatic in every group. Both cleared that threshold against unchanged Triton. Native grouping alone trailed automatic on average.
2. **Is implicit ownership worth a new kernel?** It merits a focused follow-up. The builder captured 95% and 94% of the GPU time saved by E over unchanged Triton. E saved an additional 0.65 and 0.84 µs per block. We observed a **1.86% median throughput advantage over D** in one full-model repeat. That is larger than the block comparison predicts and each implementation had just one warm deployment in that repeat. A causal attribution to ownership needs balanced replications.
3. **Did the gain reach serving without regressions?** At concurrency eight we measured higher throughput and faster inter-token delivery within Triton. We cannot claim a regression-free production win. E's P95 first token was 156.04 ms versus 151.35 ms on unchanged Triton. E and Triton matched on the fixed 1,024-token test, but 11 of 160 paired continuous responses differed. Against automatic vLLM, E measured +2.26% throughput, but six of eight fixed responses and 150 of 160 continuous responses differed.

**Upstream recommendation.** Pursue a narrowly scoped Triton change for the 256-expert, top-eight path at seven or eight executed tokens. Keep implicit ownership as an experimental challenger. No upstream submission yet.

![Matched Triton serving trials at concurrency eight](plots/matched_decode.png)

## What we measured

We ran the [original BF16 Qwen3.5-35B-A3B checkpoint](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/2508b2437e382c605eb0fc52b83f5545960f6b4a) in [pinned vLLM](https://github.com/vllm-project/vllm/tree/349acd674cd14ca3e41774ebf9e6b134bb35bd07) on one H100 80 GB at a time. The text model took 64.61 GiB. We used TP1, context 2,048, memory utilization 0.945, 2,048 scheduled tokens, up to 16 sequences and graph sizes 1, 2, 4, 6, 8 and 16. Graph capture used about 0.13 GiB. The original hybrid attention, router, score normalization, shared expert gate, weighted outputs and residual operations remain intact. We disabled prefix caching and speculative decoding. No CPU offload, quantization or custom router was used.

The [request manifest](results/workloads/manifest.json) mixes 44 curated prompts with 44 filtered first turns from a pinned ShareGPT snapshot. We fixed 16 development, 40 held-out and 32 new requests. Those 88 prompts do not represent the population of user traffic. Replays include real pretrained activations, routes and scores. Synchronized T8 groups have eight distinct live requests. The separate end-to-end client streams from the local vLLM AsyncLLM engine with continuous batching, without external HTTP. These two measurements answer different questions.

We measured GPU events and synchronized wall time around complete MoE sublayers, including the native gate, both projections, shared expert and final combination. Within each case, we randomized paired graph replay order, then aggregated medians by whole request group. Latency speedup is reference time divided by candidate time. Throughput speedup reverses that fraction. A 1.09× ratio is a 9% speedup. We report absolute time saved separately.

### What the model and backend change

- A decode row selects eight of 256 routed experts. At T8 there are 64 assignments. Across all 40 layers and 128 decode inputs, **16.57%** of assignments repeated an expert in the first cohort and **16.56%** in the new cohort. Independent uniform selections predict 10.28%. The shared expert is excluded. [Layer and position figure](results/comparison/routing_depth.png) · [capture checks](results/comparison/routing_audit.json)
- Native Triton through T8 gives each assignment a separate weight tile. Grouping makes one tile serve several rows that select the same expert. D constructs vLLM's existing padded schedule in one launch. E finds the first matching assignment in each projection and lets it gather the others. This removes explicit alignment but repeats peer discovery. **Automatic FlashInfer already groups.** It has much less redundant work for us to remove.
- Step one has 53.45% repeats and step 128 has 13.06%. The four sampled positions overweight step one. Even with its high reuse, E lost to automatic by 0.87 µs on step one. Across the other three positions it won by 3.94 µs. Increasing overlap helps more against direct Triton than against an already grouped implementation.
- Qwen's routed intermediate width is 512. The earlier synthetic bank used 1,024. Holding random IDs fixed, halving width cut the owner saving over direct from 11.26 to 2.96 µs in the routed-only diagnostic. Repartitioning the same real rows from low to high overlap increased native grouping's advantage over direct from 0.22 to 7.33 µs. These diagnostic batches use information unavailable to an online scheduler.

The [block investigation](BLOCKS.md) gives all controls, synthetic versus trained weights, exact shape contracts, per-group wins, unmatched cases, alternative explanations and the T1 anomaly. [Scaling](plots/crossover.png) · [early versus late crossover](plots/decode_step.png) · [overlap and speed](plots/overlap.png) · [replication](plots/replication.png)

## What happened in streaming

**Selection.** The [screen](results/serving/screen/) covered all five implementations plus a second stock engine, six concurrencies and four workloads. Each of its 144 cells is a single observation. At concurrency eight, decode throughput was 775.0 tokens/s for A, 758.8 for the second A, 749.7 for B, 760.5 for C, 774.2 for D and 786.2 for E. E's 1.44% advantage over A was smaller than the 2.1% stock repeat difference. Stock varied even more in other cells. The 20% swing at concurrency two and large prefill losses deserve particular caution. At concurrency eight E trailed A by 25.0% on prefill and 3.2% on staggered traffic. The second A itself lost 33.8% on prefill. [Workload heatmap](plots/serving_workloads.png)

The [frozen rule](results/serving/screen/choice.json) combined throughput and median inter-token latency at concurrency 4, 6 and 8. D scored 0.9953 and E 0.9959. Simplicity within 0.5% selected D. This score includes two largely inactive controls. It cannot establish a winner at concurrency eight alone.

**Held-out confirmation.** We alternated A, B, D and the reverse order over two then three repetitions, keeping adjacent D trials on the same deployment. At concurrency eight, D beat B in all five throughput pairs, gaining 2.76%, 2.79%, 3.69%, 3.21% and 2.18%. Median paired speedups for inter-token P50, inter-token P95 and completion P95 were 3.51%, 2.67% and 2.27%. First-token P95 went the other way with a 0.993× ratio. Against automatic, D's median throughput change was +1.07%, ranging from −1.27% to +1.14%. That comparison fails the exact generation check. Because B uses shipped settings, D versus B includes dispatch, tile choice and metadata construction.

**Activation.** In a separate [operator replay](results/serving/confirm/coverage.csv) the patch ran on 3,600 of 4,000 layer calls at concurrency eight. There were 3,520 live T8 calls and 80 padded from seven to eight. The other 400 fell back to the native path. We saw no executed T7 activations despite eligibility. The shorter probe saw 22.77% reuse on live T8 calls. At concurrency four and six the patch ran zero times. Median throughput changes versus B were −0.95% and −1.24% there, with median token gap ratios near one. The probe used 24 generated tokens and was separate from the primary trial. [Coverage figure](plots/serving_coverage.png)

**Independent repeat.** The [first attempt](results/serving/replicate/audit.json) saved 45 trials for A, B and D. E ran out of time loading the model. During the first B trial, throughput at concurrency eight dropped to 285 tokens/s against 836–842 in later trials. Runtime compilation warnings appeared on this allocation. We cannot assign every stall to compilation. The median D/B throughput gain was 3.45% and the first pair alone showed an implausible 3.02×. All observations remain in the [raw trial table](results/serving/replicate/deltas.csv) and [worker excerpt](results/block/unseen/runtime_excerpt.log).

**Full-warmup repeat.** We reran the same 32 previously held-back prompts and all four arms on another H100. We retained the frozen settings and reversed the order of the finalists. Each engine now ran all three workloads once before measured repetitions. A, B, E and D ran sequentially with one warm deployment each. The five trial orders cover four distinct rotations, with rotation one repeated. This is independent hardware with the same replica requests as the incomplete attempt. The original held-out and repeat cohorts are disjoint. [Audit](results/serving/recheck/audit.json) · [warmups](results/serving/recheck/priming/) · [all deltas](results/serving/recheck/deltas.csv)

- At concurrency eight E beat B in all five trials by 4.19%, 4.62%, 4.68%, 4.17% and 4.86%. Median speedups were 5.93% for inter-token P50, 4.38% for inter-token P95 and 4.56% for completion P95. First-token P95 had a 0.967× ratio. Four of five trials produced identical outputs for all 32 requests. The third accounted for all 11 changed responses. All 32 prompts had stable responses across repetitions under E, compared with 21 under B.
- E beat D by 1.71%, 2.28%, 2.08%, 1.31% and 1.86%. The first three trials matched all 32 output hashes. The other two differed on 18 of 64. Measured inter-token and first-token P95 ratios were 1.016× and 1.018×. In the separate scheduler diagnostic both executed T8 on 3,680 of 4,000 calls with 3,520 live T8 calls. Only the operator probe directly measures activation.
- At concurrency four and six E trailed B by about 1% on throughput. The median token gap ratios were within 0.2% of one. We have no evidence of a broad gain at other concurrencies. Five repetitions on the same warm engines cannot resolve device drift, deployment order or changes in request batching. We do not pool these ratios with the interrupted study.
- The completed repeat verified all 60 planned cells and recorded no failed requests. Sampled device use at concurrency eight was 76,837–76,885 MiB. [All means](results/serving/recheck/means.csv) include both latency percentiles. [Whole-trial intervals](results/serving/recheck/ratios.csv) resample repeated requests on these deployments, so they understate uncertainty across new servers and customers.

**Why the serving gap needs another test.** The difference between D and E in average trial P50 token gap was about 170 µs. Multiplying their 0.65–0.84 µs block difference by 40 layers gives only 26–34 µs even if every layer fires. That multiplication checks scale only. It cannot predict concurrent execution. Different layer and position mixes, memory effects, scheduling and deployment order remain possible explanations. Measure the alternatives in counterbalanced order before crediting the entire observed serving difference to the implicit reader.

## Numerical limits and next decision

The isolated blocks reproduced ordered expert IDs and passed the matched projection, padding and independent reference checks. The locked greedy test used eight requests × 128 outputs. Unchanged Triton and its modifications agreed on every token with zero measured log-probability gap on this test. Both stock controls reproduced their own locked outputs. **Six of eight responses differed between automatic vLLM and Triton.** On CHK01 at output three, automatic chose token 3165 and Triton chose 10724. [Teacher-forced replay](results/comparison/forced_prefix.csv) with the common prefix gave 3165 for both in prefill and decode, with nonzero score differences. The original choice has not been reproduced under that intervention. Backend arithmetic and the changed execution shape are possible explanations. The cause is unresolved.

In continuous serving the builder and unchanged Triton produced different completion hashes in 51 of 160 held-out concurrency-eight request pairs. Among the 40 prompts, 30 gave multiple outputs under unchanged Triton and nine under the builder. Each prompt had at least one output in common. In the two trials where all 32 responses matched, throughput still improved by 2.76% and 3.21%. That is a useful check, but selecting those trials after observing the outputs would bias an estimate. [Output agreement](results/comparison/live_agreement.csv) includes every pair.

The next defensible experiment is a narrow **Triton dispatch change plus the standalone builder** for this BF16, single-rank geometry. First compare a dispatch-only patch against the builder with the same tiles in longer, balanced full-model runs. Reproduce the earliest numerical divergence under the exact active and padded batches, and measure first-token tails under sustained arrivals. Validate on additional devices before proposing a default. The current data do not justify replacing FlashInfer or upstreaming the implicit reader.

## Evidence and reproduction

- [Plan](PLAN.md), [commands and pinned environment](REPRODUCE.md), [costs](cost_report.md), [frozen configurations](results/block/selection.json)
- [Capture and routing](integrations/README.md), [benchmark kernel code](benchmarks/kernel/), [runtime hooks](benchmarks/kernel/patch.py), [streaming protocol](benchmarks/serving/README.md)
- [Block timing and group intervals](results/comparison/paired.csv), [all serving means, trials, tails, memory, gates and fallback counts](results/comparison/serving.md), [throughput by concurrency](plots/serving.png), [paired trials including outliers](plots/serving_paired.png)
- Raw results for [blocks](results/block/), [capture](results/capture/), [screen](results/serving/screen/), [confirmation](results/serving/confirm/), [incomplete repeat](results/serving/replicate/) and [full-warmup repeat](results/serving/recheck/). The model, prompt cache and hidden states stay outside Git.
