# Phase 2 · Does grouping improve OLMoE on datacenter GPUs?

| GPU | Production control | Tuned vLLM A | Native grouped B | Standalone C | Implicit D | Integrated E |
|---|---:|---:|---:|---:|---:|---:|
| RTX 4060 Laptop, historical | 960.67 | 960.67* | 926.26 | 891.65 | 890.36 | 858.33 |
| L40S | 258.70 | 258.79 | 275.86 | 270.60 | **257.11** | 264.54 |
| H100 | 87.27 | 86.66 | 94.57 | 87.15 | **86.57** | 91.87 |

Complete routed-block GPU µs, mean of case medians on the same 60 pretrained T2 inputs. Smaller is faster. *The [historical laptop comparison](../implicit_grouping/) uses its best unchanged baseline. On L40S the control uses the faster unchanged Triton configuration per case. On H100 it uses automatic FlashInfer. A through E use Triton.

| GPU and arm | Concurrency | Stock tok/s | PhaseMoE tok/s | Throughput gain | P50 ITL improvement |
|---|---:|---:|---:|---:|---:|
| L40S E† | 1 | 256.42 | 256.38 | +0.04% | −0.03% |
| L40S E† | 2 | 333.40 | 337.98 | +1.40% | +1.53% |
| L40S E† | 4 | 448.50 | 448.56 | −0.03% | −0.03% |
| L40S E† | 8 | 631.67 | 631.89 | +0.05% | +0.18% |
| L40S D, follow-up | 2 | 333.77 | 334.75 | **+0.29%** | **+0.27%** |
| H100 C† | 1 | 581.55 | 571.88 | −1.41% | +0.10% |
| H100 C† | 2 | 870.24 | 862.24 | −0.97% | +1.20% |
| H100 C† | 4 | 1309.88 | 1248.81 | −4.61% | −3.03% |
| H100 C† | 8 | 1481.20 | 1969.99 | +58.86%‡ | +0.93% |

Rates average trials. Gains use median paired ratios minus one, candidate/stock for throughput and stock/candidate for latency. † Diagnostic only because greedy output differed. ‡ **Zero patch calls** in the C8 fixed-decode diagnostics. Two first-token outliers depress stock throughput. No credit goes to grouping.

| Implementation | Real T2 layer gain vs production, L40S / H100 | Serving gain at C2 | Regression risk | Upstream recommendation |
|---|---:|---|---|---|
| Native dispatch change | −6.2% / −7.7% | −1.37% L40S, −5.1% within H100 Triton | High on small or disjoint cases | Test a narrower policy at 256 experts |
| Standalone builder | −4.4% / +0.14% | +0.38% within H100 Triton | Alignment savings may not cover grouping | Retain as a control |
| Implicit owner | +0.62% / +0.81% | +0.29% L40S, −0.03% within H100 Triton | Two altered readers and shape guards | Hold |
| Integrated router | −2.2% / −5.0% | +1.40% L40S, failed generation | Changes selected experts | Exclude |

## Decision

**No OLMoE production patch qualifies.** The laptop effect shrank sharply on both datacenter devices. No real T2 cell cleared 1.05× on both clocks in every group. No verified full-model comparison delivered a repeatable 3% gain with acceptable tails. The strongest reproducible block opportunity is synthetic E256/T8. Most of its benefit is available through existing grouped arithmetic.

## Full-model evidence

The primary run used the original BF16 weights, all 16 layers, TP1, no prefix caching and a local streaming vLLM AsyncLLM client. Each fixed decode trial processed 16 requests with 256 generated tokens apiece. We also ran similar prompts, long prompts and mixed arrivals. There were 60 L40S primary, 15 L40S follow-up and 150 H100 trial measurements. The [serving tables](results/comparison/serving.md) report every workload, range, tail, activation rate and memory sample. No timed request failed. Three paired trials in the primary study and five in the follow-up provide limited precision. Thousands of tokens do not turn these into thousands of trials.

- **L40S.** The development choice E passed the short generation check but changed three of eight longer locked sequences. The separate D follow-up matched 1,024 locked output tokens and all 3,048 sampled ordered route rows. All five paired throughput gains fell between 0.12% and 0.41%. P95 ITL improved 0.38% while P95 time to first token worsened 0.75%. Continuous scheduling still changed one D response in 80. Timing-dependent batching also changes repeated stock outputs.
- **H100.** Both unchanged backends reproduced their own locked outputs. Unchanged Triton changed four short and two long sequences relative to automatic FlashInfer. B, C and D exactly matched the unchanged Triton locked outputs and log probabilities. At C2 the standalone builder produced 862.24 tok/s versus 858.42 on tuned Triton and 870.24 on automatic. Its paired throughput change versus Triton was +0.38%, with a **0.61% slower** median ITL. Native grouping cost 5.1% and D was essentially tied. The automatic comparison includes a backend switch.
- **H100 C8.** Stock rates were 1228, 1224 and 1992 tok/s. The first C8 trial on each fresh stock engine had P95 time to first token near 1.30 and 1.33 seconds. The repeat took 47 ms. Median ITL stayed between 3.85 and 3.93 ms. We cannot identify the specific startup cost. C8 had no eligible T2 operation in the diagnostic replay. All observations remain in the results.

For the eligible share `f` of instrumented model-forward time and block ratio `S`, the prediction is `1 / (1 − f + f / S)`. L40S D at C2 affected 68.4% of its control forward time. The resulting prediction was +0.47% versus +0.29% observed. H100 C affected 13.7% of the matched control forward time. Predicted −0.08% versus observed +0.38%. H100 D predicted +0.02% versus observed −0.03%. The small discrepancies cannot isolate a cause. Diagnostic runs include short decodes and different prefill proportions. The [forward breakdown](results/comparison/forwards.csv) separates MoE, other model work and time outside forward. For example, L40S stock C2 follow-up spent 5.01 ms in MoE, 1.14 ms in the remaining forward and 1.85 ms outside per diagnostic step. Routing and metadata are included in MoE. Attention, cache handling, scheduling and other client costs cannot be apportioned further from these measurements.

## What changed across devices

**H1.** The pinned Triton path checks whether four times the number of assignments is at most the number of experts, along with residency and mapping guards. The direct shortcut fires at E64/T2, E128/T4 and E256/T8 with K=8. E64/T8 already uses grouped execution. The [L40S factory](results/l40s/kernel/factory_real_64_0.json) selected Triton. The [H100 factory](results/h100/kernel/factory_real_64_0.json) selected FlashInfer CuTeDSL, which builds routing indices and uses its own grouped expert kernels. H100's Triton results are controlled comparisons unless explicitly compared to automatic execution.

**H2.** At the real T2 boundary native grouping slowed both devices. Matching A's tiles and replacing alignment with the standalone builder recovered 5.68 µs on L40S and 7.57 µs on H100. The recovery did not pay for forcing the grouped path in the first place.

**H3.** D gives the first occurrence of an expert responsibility for that expert's rows. Later occurrences return early. Assignments still land in their original slots for reduction. This avoids a separate permutation but repeats ownership lookup in both projections. The benefit depends on how many expensive weight-tile operations disappear. Across the real T2 set the average active count was 14.17 out of 16 assignments. The exploratory 95% intervals for D's speedup were 1.001–1.014× on L40S and 1.006–1.010× relative to automatic H100. Against tuned Triton on H100, D saved just 0.096 µs. At matched geometry it lost 0.27 µs. Neither GPU produced a qualifying real T2 cell.

**H4.** The parallel router changes the projection and selection as well as schedule preparation. Comparing the same parallel router with a separate writer isolates fusion. That last step saved 0.72 µs on L40S and 0.47 µs on H100. The complete E variant lost 5.84 and 4.59 µs to the respective production controls. E also failed the longer L40S generation check. The [numerical investigation](correctness/numerics.md) records the first changes, near-ties and unchanged-router controls.

## The strongest block result

The first uniform E256/T8 run used 25 route seeds, 25 rounds per seed and BF16 hidden and expert dimensions of 2,048 and 1,024. These are synthetic routes and weights. The numbers do not describe pretrained OLMoE serving or a real 256-expert model.

| H100 path | Event µs | Wall µs | Incremental saving on GPU |
|---|---:|---:|---:|
| Automatic FlashInfer | 274.596 | 288.377 | Production control |
| Tuned direct Triton A | 281.875 | 295.696 | Matched control |
| Native grouping Bm | 265.267 | 279.100 | 16.608 µs over A |
| Standalone Cm | 262.243 | 275.994 | 3.025 µs over Bm |
| Implicit Dm | 261.531 | 275.362 | 0.712 µs over Cm |

Grouping alone accounts for **82% of the matched saving on H100** and approximately **94% on L40S**. Matched H100 Dm reached 1.0778× on events and 1.0738× on wall time relative to A. Relative to automatic execution these become 1.04996× and 1.04727×. Rounding the first ratio to 1.05 would overstate the result. Independently tuned D reached 1.0498× and 1.0472× relative to automatic. Only 9 of 25 seeds passed both clocks. The control with no sharing still showed a 1.050× advantage over automatic and essentially no advantage over Triton. The production gap includes the backend switch.

The [Hopper analysis](profiling/hopper.md) compares actual opcodes, launch geometry, memory movement, tactic selection and operator fusion. Matched Triton used BF16 HMMA and asynchronous global-to-shared copies. The production CuTeDSL code uses warp-group matrix instructions and tensor transfers. A different loading strategy is a plausible research direction. The evidence gives no reliable estimate of the gain from rewriting our kernel around it. [L40S](profiling/l40s.md) also showed [sensitivity to the previous replay](profiling/README.md). Individual kernel medians cannot substitute for measured end-to-end graph time.

## Independent synthetic repeat

We retained the original choices, changed GPU allocations, used 25 unseen uniform seeds in five consecutive groups and increased to 50 paired rounds. Five more seeds each tested disjoint, moderate and identical routes. The [H100](results/h100/replicate/matched.csv) and [L40S](results/l40s/replicate/matched.csv) tables include all seeds' ranges and uncertainty. Each row below compares a fixed reference to a fixed candidate.

| GPU | Uniform E256/T8 comparison | Event | Wall | Event saving | Groups clearing both thresholds |
|---|---|---:|---:|---:|---:|
| H100 | A → Bm | 1.0515× | 1.0491× | 13.815 µs | 3/5 |
| H100 | A → Cm | 1.0615× | 1.0589× | 16.349 µs | 5/5 |
| H100 | A → Dm | 1.0635× | 1.0606× | 16.856 µs | 5/5 |
| H100 | Automatic → D | **1.0580×** | **1.0554×** | 15.363 µs | 5/5 |
| L40S | A → Bm | 1.0549× | 1.0542× | 56.168 µs | 4/5 |
| L40S | A → Cm | 1.0571× | 1.0564× | 58.358 µs | 4/5 |
| L40S | A → Dm | 1.0583× | 1.0576× | 59.486 µs | 4/5 |

On H100 the increment from Cm to Dm was **0.508 µs**. Against automatic execution the new D result passed the practical threshold, while the initial bank narrowly missed it. Even disjoint Dm beat automatic by 5.8% in this second run. A backend difference can look like a grouping gain. On L40S one Dm wall group reached 1.049979×, just below the cutoff. The repeat supports grouping versus direct Triton on uniform traffic. It does not resolve the marginal value of ownership for pretrained requests.

### Hardware counters

The [36 projection records](results/comparison/counters.csv) come from separate Nsight Compute passes with clocks and caches uncontrolled. The synthetic seed 301 had 54 active experts for 64 assignments. Summed DRAM reads across the two H100 projections were 761.2 MB direct, 679.7 MB native grouped and 679.5 MB implicit. L40S reads were 848.9, 779.6 and 779.4 MB respectively. This supports weight reuse as one mechanism for **grouping**. The last two paths moved almost identical read volumes. H100 tensor-active cycles were only 7–9% of peak and long-scoreboard stalls 66–71% on this sample. These counters do not prove the graph's limiting resource. Cache state, launch overhead, writes and resource usage also differ. The counter experiment includes real layers 0 and 8 and excludes automatic CuTeDSL.

## Supporting evidence

- [Protocol](PROTOCOL.md) · [reproduction commands](REPRODUCE.md) · [cost accounting](cost_report.md) · [upstream assessment](upstream_assessment.md)
- [All block comparisons](results/comparison/kernel.md) · [timing and tail metrics](results/comparison/serving.md) · [frozen configurations](configs/README.md)
- [Physical launch profiles](results/comparison/profiles.csv) · [work per projection](results/comparison/tiles.csv) · [instrumented model time](results/comparison/forwards.csv)
- [Block speedups](plots/kernel_real.png) · [overlap sweep](plots/kernel_overlap.png) · [uniform and disjoint routes](plots/kernel_uniform.png)
- [Throughput and ITL](plots/serving.png) · [shapes and activation](plots/coverage.png) · [predicted and observed transfer](plots/transfer.png)
