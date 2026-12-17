# PhaseMoE | Eight-row Qwen decoding on H100

**The decode improvement replicated.** The fused kernel delivered **7.91% and 5.17% higher throughput** than automatic vLLM across two H100 allocations at concurrency eight. All ten paired rounds improved. P95 completion latency fell 7.14% and 4.73%. Time to first token improved in one allocation and regressed in the other. I recommend an upstream design discussion and an opt-in prototype. A default switch would be premature.

| Order on one H100 | Requests in flight | Stock → fused tokens/s | Paired throughput | Round range | P95 token gap | P95 first token | Identical responses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock first | **8** | 841.3 → 908.2 | **+7.91%** | +6.72 to +8.26% | −6.98% | −8.73% | 113/160 |
| Fused first | **8** | 865.4 → 908.8 | **+5.17%** | +4.78 to +6.15% | −6.38% | +14.68% | 125/160 |
| Stock first | 7 | 638.7 → 662.1 | +5.55% | +2.19 to +6.41% | −6.83% | −6.07% | 57/60 |
| Fused first | 7 | 650.3 → 655.1 | +0.82% | −0.25 to +2.55% | −5.41% | +9.10% | 59/60 |
| Stock first | 6 | 635.0 → 652.8 | +3.12% | +2.07 to +4.41% | +0.07% | −13.38% | 52/60 |
| Fused first | 6 | 646.5 → 642.0 | −0.39% | −2.22 to +4.90% | +0.73% | +3.33% | 59/60 |

Five rotations shared one warmed engine per arm on each allocation. Throughput columns show medians. Changes use the median of paired ratios. Positive latency changes are worse. Each C8 round generated 4,096 tokens on 32 requests. C6 and C7 generated 768 tokens on 12 requests. The allocations used 32 and 40 distinct C8 prompts respectively from existing cohorts. The second run changed process order, allocation, prompts and trace capability together. It tests replication under changed conditions and cannot isolate the effect of order. **Eight of ten C8 rounds passed 1.05×**. The strict every-round criterion failed. Three extra stock repetitions varied from −1.25% to +0.49% in the first allocation and −0.60% to −0.18% in the second.

![GPU case speedups, round-level throughput and latency changes](results/comparison.png)

Both arms served the complete pretrained BF16 Qwen3.5-35B-A3B language model through vLLM `349acd674` on one H100 80 GB per deployment. All 40 layers selected FlashInfer CuTeDSL SM90. A worker-local hook installed the candidate before CUDA Graph capture. It changes the expert path only at eight executed rows under a narrow contract. There is no HTTP network in the timings. These measurements do not exercise the separate native source patch or grouped Frost.

[Project evaluation](EVALUATION.md) · [Reproduction](REPRODUCE.md) · [First summary](results/serve_summary.csv) · [Reversed summary](results/repeat_summary.csv) · [First archive](results/serve.zip) · [Reversed archive](results/repeat.zip)

## Complete MoE block, eight executed rows

| Variant | GPU µs | Wall µs | GPU speedup vs stock | Exact output vs stock |
|---|---:|---:|---:|---:|
| A · Automatic CuTeDSL | 142.34 | 157.07 | 1.000× | Reference |
| A2 · Duplicate automatic | 142.32 | 157.05 | 1.000× | 180/180 |
| X · Earlier packed kernel | 133.65 | 148.31 | 1.065× | 0/180 |
| **Y · Fused kernel** | **129.66** | **144.33** | **1.098×** | **180/180** |

These are means of per-case medians from 31 shuffled graph rounds on **one H100 allocation**. The 180 cases come from nine request groups, five layers and four decode positions. The new path saves **12.68 µs** per measured block. Its GPU speedup ranges from 1.066× to 1.130× and wall speedup from 1.054× to 1.121×. Every case clears 1.05× on both clocks. Excluding position one gives 1.0976× GPU speedup. The advantage spans 16 to 62 active experts in these captured batches. The cases are correlated and these historical cohorts have appeared in earlier experiments.

The first projection now computes SwiGLU before rounding and the second leaves router scaling to an ordered FP32 reduction. The owner reads the production weight layout without a second weight bank. On twenty probes we compared the BF16 bit patterns at three stages. **Zero of 3,604,480 elements differed.** A separate FP32 reference also passed its tolerance checks. [Design, arithmetic and controls](DESIGN.md) · [Block cases](results/blocks.csv) · [Sensitivity checks](results/robustness.csv) · [Raw archive](results/blocks.zip)

## What explains the serving result?

The first comparison used stock, then fused, then the previous kernel on one H100. All three used the same automatic Qwen setup. Against the earlier packed kernel on that same deployment sequence, the fused kernel gained another 1.29% median throughput at C8. The earlier kernel gained 6.45% over stock but matched only 29 of 160 timed responses. Comparing against the earlier project's 4.8% result instead would confound the implementation with a change of environment.

In the first C8 run the fused path saved an average of 351 ms per 4,096-token round. About **292 ms came during streaming** and 59 ms during the opening of the four waves. At C6 there were no eight-row calls in the separate replay. Yet throughput rose 3.12% because the openings were faster, while the P95 inter-token gap barely moved. This negative control makes it unsafe to credit the whole throughput gain or any first-token gain to the kernel.

In the reversed C8 run streaming saved **281 ms** while the openings cost 39 ms, leaving 242 ms saved per round on average. The reversed P95 first-token time rose from 147.74 to 167.53 ms. That is the clearest regression. Both stock and fused engines experienced changes in prompt admission. This run cannot isolate an effect from CPU scheduling, compilation, the worker hook or the different prompts.

The first replay separately recorded 508 of 508 C8 decode steps executing eight rows in both main arms, including four padded steps. At C7, 62 of 126 decode steps ran padded to eight rows. The middle of the first seven-request wave sped up 1.074×, while the final five-request wave ran at 1.002×. The optimization follows **executed rows**, which depend on graph padding and current demand. [First replay](results/serve_coverage.csv) · [Reversed replay](results/repeat_coverage.csv) · [First wave timings](results/serve_waves/wave_stats.csv) · [Reversed wave timings](results/repeat_waves/wave_stats.csv)

## Do the answers agree?

**Fixed continuations.** In the stock-first allocation, vLLM replayed the same eight prompts and the same 1,024 continuation tokens in each of five measured rounds following a warm-up. The new path matched all reported top-score dictionaries at all positions on every round. The earlier packed kernel changed 1,009 dictionaries on the first round. The new kernel's paired speedup for the middle token gaps was 1.072×. Forced IDs guarantee token identity, so the score comparison is the meaningful check. These are top-five and selected-token scores along one stored path, not the entire vocabulary. In two independent greedy control passes per engine, stock and fused also agreed on all eight complete responses. The older kernel matched six. [First diagnostics](results/serve_diagnostics.json) · [Reversed diagnostics](results/repeat_diagnostics.json)

**Live scheduling.** Keep the raw 113/160 figure from the first run. The schedules of primaries were not recorded, and the same stock implementation sometimes produced different answers on the same prompt when the wave order changed. On the first allocation's replays with a recorded scheduler, all 516 scheduler entries matched between stock and fused and 32 of 32 responses agreed.

We performed an exploratory check using the gap between the first tokens reaching the client within each wave. A clean gap suggests how many requests entered the first prefill together. The inference agreed with 12 of 12 separately traced waves across A, X and Y. All 60 first-run timing classifications were stable under 0.1, 0.5 and 1 ms thresholds. Only two group sizes were validated in the traced waves. For 36 of the 47 disagreements, a current or historical stock run also produced the fused answer for the corresponding inferred group, ordered wave and position. Eleven lacked comparable stock data. Timing cannot prove the actual execution schedule or identify every cause of divergence. [Per-response comparison](results/serve_matched_stock.csv) · [Proxy checks](results/serve_waves/first_group.json) · [Stock variation](results/serve_stability.csv)

The reversed allocation had 125/160 live matches. Of 35 differences, 16 had a corresponding stock result for the inferred split. Nineteen lacked that control. In two reversed timing rounds with matching inferred initial groups, **64/64 outputs matched**, while throughput still improved by **6.15% and 4.78%**. These are exploratory subsets. The reversed scheduler replay actually had different first groups and matched only 23/32 responses. See [matched rows](results/repeat_matched_stock.csv), [replay and proxy](results/repeat_waves/first_group.json) and [repeated requests](results/repeat_stability.csv).

**Task quality.** Stock and fused generated exactly the same token sequences for all 128 GSM8K prompts on both allocations. Both scored 81/128 (63.3%) under this zero-shot prompt and strict scorer. There were 45 incorrect completed answers, two length cutoffs and no request errors. The same 128 questions were reused, and this small sample does not establish general quality equivalence. The old kernel skipped GSM8K when the run's remaining time fell below its guard. [Scoring](gsm.py) · [First scores](results/serve_math.csv) · [Reversed scores](results/repeat_math.csv) · [Cross-run consistency](results/math_retest.csv)

## Disposition

- The strongest evidence is a repeated reduction in decode time under this exact model, precision, hardware and executed shape. The first-token cost, live scheduling and correctness under other workload distributions deserve separate tests.
- The [default-off vLLM patch](upstream/README.md) targets a different pin, `6b5f9435`. Its 54 CPU contract checks passed and its extracted kernel matched the research kernel in 64 graph replays on a 4060. The native H100 test and full serving through that build remain open.
- The first serving client disconnected after the main processes completed. We recovered the original successful call from Modal, retained its status and verified the archive without relaunching it. The host elapsed time included suspension. The [ledger](results/reservations.json) preserves that invalid estimate separately. Modal reported $1.1463 for that job and a cumulative $16.63 after the second allocation stopped, under the $18 ceiling. No active worker remained at the final check.

