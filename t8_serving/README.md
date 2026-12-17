# Eight-row MoE serving on a single H100

**A real decode benefit at concurrency eight merits a vLLM design discussion. Keep the implementation experimental.** Qwen3.5-35B-A3B generated 4.8% more tokens per second in the median paired round at eight concurrent requests. All five rounds improved. P95 inter-token latency dropped 5.1%. P95 time to first token rose 3.2%. Only 28 of 160 timed responses matched stock exactly. A default change needs independent replication and output-quality evidence.

| Concurrent requests | Stock tokens/s | Candidate tokens/s | Throughput change | P95 gap between tokens, ms | P95 first token, ms | Exact response pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 878.1 | 918.0 | **+4.80%** | 8.73 → 8.28 | 109.88 → 113.86 | 28/160 |
| 7 | 694.3 | 689.7 | −0.67% | 8.06 → 7.66 | 106.41 → 124.42 | 31/60 |
| 6 | 696.9 | 688.1 | −2.06% | 7.42 → 7.44 | 104.39 → 115.51 | 50/60 |

Values are the medians of five rounds. Changes use the median of the five paired ratios. Dividing two displayed medians gives a different estimate. Each C8 round processes 32 prompts with 128 generated tokens each. C6 and C7 use 12 prompts with 64 generated tokens. Compare within a row. Each round rotates existing requests, so 160 response pairs represent 32 distinct prompts. The request counts differ from the number of live tokens in an individual kernel launch.

![Serving throughput and latency by concurrency](results/paired/serving.png)

## What survived full-model execution?

At C8, [the paired throughput gains](results/paired/pairs.csv) were 5.54%, 4.80%, 4.84%, 4.17% and 4.24%. Three additional stock repetitions in the same process varied between −0.05% and +0.66% versus their matched stock runs. The measured throughput gain exceeds this within-engine variation. The more demanding project rule of at least 1.05× throughput in **every** round is not met. P95 inter-token speedup did clear 1.05× in all five rounds. The P95 total request duration fell from 1,170.43 to 1,122.36 ms.

Both processes served the full 40-layer language model in BF16 on one H100 80GB HBM3. The engine used asynchronous streaming with greedy decoding, continuous refill, cached CUDA Graphs and no HTTP transport. Both selected FlashInfer CuTeDSL in all 40 layers. The [candidate](hook.py) redirected only eligible eight-row computations to a [packed version of the Triton projection](packed.py). It preserved the original gate, shared expert, attention, sampler, scheduling and other shapes. We kept FlashInfer's weight layout, reused the earlier frozen 64×128, four-warp, four-stage settings, and added per-slot zero handling for negative expert IDs. No duplicate weight bank was needed. The remote preflight verified exact projection and routed outputs against the original projection on seven synthetic live/padded patterns.

The captured candidate included all 40 layers. In a **separate post-timing replay**, both C8 engines executed eight-row graphs for 508/508 decode steps. Of these, 504 had eight live requests and four were padded. At C7, 62/126 decode steps executed eight rows, all padded. At C6 both recorded zero eight-row decode steps. These are [replay observations](results/paired/coverage.csv). The timing run has no per-step kernel counter. Both vLLM logs report a GDN normalization JIT during priming, before recorded trials.

C7 reduced P95 inter-token latency by 4.8% but lost 0.7% throughput. C6 inter-token latency changed little. C6 and C7 P95 time to first token increased 12.2% and 15.8% by paired ratios. The C6 drift despite no eight-row calls in its replay makes it especially important to retest process order, CPU scheduling, startup and other sources of noise. The worker wrapper can also introduce overhead on non-specialized calls. This run does not isolate those mechanisms.

## Output agreement is unresolved

- The [two controlled runs](results/paired/quality.json) of each engine agreed with themselves on all eight prequeued prompts. Across implementations six of eight responses matched exactly. The two disagreements first appeared at generated positions 17 and 21. At the latter, stock's two competing token scores were tied. At the former each engine favored its own token by 0.125 log-probability units. These are [same-prefix comparisons](results/paired/divergences.csv) of the two chosen tokens.
- At concurrency eight, timed hashes matched in 28/160 stock-versus-candidate pairs. Repeating identical schedules within stock produced 58/96 identical responses. Repeating within the candidate produced 79/96. Of 32 distinct prompts, 23 had no common timed completion between implementations. [Per-prompt counts](results/paired/output_stability.csv) show that normal variability alone cannot be assumed to explain the differences.
- The 28 exact response pairs cover eight prompts. All 28 had lower mean per-output-token latency on the candidate, with a median speedup of 1.0547×. For the 132 differing response pairs this was 1.0544×. [This exploratory slice](results/paired/matched_requests.csv) conditions on output after execution. Other requests in those batches still differed, so this is not a controlled fixed-route comparison.
- The full execution includes different numerical paths. CuTeDSL fuses the first activation and applies final routing weights during a deterministic combine. This candidate materializes intermediate BF16 values, uses vLLM's standard activation and scales down-projection results before the BF16 store. Changes in rounding can change later routes. Output drift by itself establishes neither quality loss nor equivalent quality. The timed comparisons are exploratory because exact greedy agreement failed.

## Upstream recommendation

**Discuss now, defer a default change.** The immediate upstream question is whether vLLM or FlashInfer maintainers would want a narrowly gated SM90, BF16, top-8 tactic with native weight layout. This measurement used vLLM `349acd674`, FlashInfer 0.7.6.post1 and a worker-local hook. The separate [main-source audit](../t8_dispatch/patch/AUDIT.md) does not turn this into a current-main serving run. It is also not a direct comparison with grouped Frost.

Before proposing a merge, build a native integration and run the following in order.

1. Compare both implementations on **identical continuations**, with the same token IDs submitted at every step. Save aligned logits and expert selections, and isolate activation versus final-reduction rounding. Test a version matching FlashInfer's accumulation and combine order. Compare log-likelihood and task accuracy on held-out evaluation data with an agreed non-inferiority criterion.
2. Repeat on fresh GPUs with reversed and randomized deployment order. Use independent prompt cohorts, staggered arrivals, varied lengths, long prefills and neighboring concurrency values. Evaluate both throughput and latency tails. Keep unchanged-versus-unchanged deployment pairs. Five rotations within one deployment are not five independent model starts.
3. Prove that unsupported shapes, padding, expert parallelism, quantization, router variants and graph replay fall back safely. Add upstream tests and compare current production kernels with a similarly tuned explicit alternative. Only enable dispatch where the benefit survives and meets the project's quality and latency targets.

[Reproduction and limitations](REPRODUCE.md) · [Raw serving archive](results/paired/serving.zip) · [Round-level numbers](results/paired/trials.csv) · [All summary metrics](results/paired/summary.csv) · [Illustrative maintainer note](DISCUSSION.md)

