# When grouping pays

**Best evidence for changing dispatch** — Eight executed BF16 rows, 256 experts and eight routes per row. On the two Qwen3.5-35B-A3B H100 experiments, both custom paths cleared a 1.05× improvement over unchanged Triton in all nine request groups on both clocks. The additional gain from implicit ownership over the standalone builder was 0.43% and 0.60% on GPU. The geometry of the Triton tile mattered more than that final step.

This is an offline reanalysis of 1,463 recorded cases at [PhaseMoE e5be600](https://github.com/SrikarKovvuri/moe-kernel-inference/tree/e5be600). No new GPU runs enter this section. The tables give block measurements. Serving, token generation quality and newly run upstream comparators need separate evidence.

![Qwen3.5 block speedups by executed rows](crossover.png)

## What made the FlashInfer comparison flip?

The table reports mean GPU microseconds per complete Qwen MoE block. Five primary layers and four positions were replayed on two allocations. The first had five request groups and 100 cases, the second four new groups and 80 cases. Each experiment compared all paths using the same inputs. The two allocations used different prompts. CuTeDSL stayed automatic throughout.

| Cohort | Triton tiles | Auto | Shipped Triton | Direct | Native grouped | Builder | Implicit | Auto / implicit | Groups beating auto on both clocks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Held-out | Shipped | 154.70 | 165.40 | 165.43 | 159.63 | 156.21 | 155.41 | 0.9954× | 0/5 |
| Held-out | Selected | 154.70 | 165.40 | 160.49 | 155.98 | 152.61 | 151.96 | 1.0180× | 5/5 |
| Unseen | Shipped | 144.49 | 154.77 | 154.49 | 148.17 | 145.17 | 144.84 | 0.9976× | 1/4 |
| Unseen | Selected | 144.49 | 154.77 | 147.47 | 144.73 | 142.02 | 141.18 | 1.0234× | 4/4 |

With the shipped 16×128×128 tile, implicit ownership beat matched direct by 6.45% and 6.66% while trailing CuTeDSL on average. The frozen 16×64×128 grouped tile, four warps and three stages, reduced implicit time by 3.45 and 3.66 µs. The absolute improvement over automatic was smaller at 2.74 and 3.31 µs. **The advantage over automatic depends on tuning.** Against the selected direct tile, implicit reached 1.0561× then 1.0445×. Against the selected builder, implicit reached 1.0043× then 1.0060×. None of the nine groups cleared 1.05× versus automatic on both clocks. The first position alone changes sign from 0.9926× to 1.0174× versus automatic under selected tiles.

## Where the direct-to-grouped crossover falls

At identical Triton tiles, native grouping first stayed faster than direct across subsequent sampled sizes at T4 in the first-step grid and T7 in the later grid. The T4 early edge was 0.18%. T5 was unsampled. The two grids used different GPUs and reused the held-out requests. Position and allocation cannot be separated. Ratios below are reference divided by candidate, so greater than one favors the candidate.

| T | Matched direct / native grouped at step 1 | Same ratio at step 64 | Selected challenger | Stock / challenger at step 64 | Step 64 groups ≥1.05× both clocks |
|---:|---:|---:|---|---:|---:|
| 2 | 0.942× | 0.937× | Implicit | 1.004× | 0/5 |
| 4 | 1.002× | 0.986× | Implicit | 1.024× | 0/5 |
| 6 | 1.011× | 0.973× | Builder | 0.989× | 0/5 |
| 7 | 1.153× | 1.014× | Builder | 1.063× | 2/5 |
| 8 | 1.145× | 1.013× | Implicit | 1.060× | 4/5 |
| 9 | 1.210× | 1.051× | Both fell back | — | — |
| 16 | 1.318× | 1.170× | Both fell back | — | — |

**Leave direct alone below T7 on this evidence.** The early T6 benefit reversed on step 64 with frozen builder tiles. At late T1, T3 and T4 the largest spread between mean times of separate graphs with the same native path and tile was 43.78%, 5.07% and 3.66%. That exceeds the proposed gains there. T7 deserves another test, particularly with the builder. Implicit was only eligible for T2, T4 and T8. The original implementation grouped from T9 onward, so a large win versus forced direct at high T says little about improving production. T9 wraps across request groups. T12–64 each use one source batch, and T64 also mixes positions. All observations remain in the CSVs.

The scaling study averages layers 0, 19 and 39. Its late T8 endpoint has five groups at one step. The primary endpoint above includes five layers and four steps. Different pass counts are expected. The step-one scaling rows at T8 are a subset of the primary cohort.

## Larger experts and other GPUs

Five supplied-ID Qwen batches shared activations, IDs and routing-score multisets across synthetic weight banks at T8. Only expert operations were timed. With hidden size fixed at 2,048, doubling intermediate width from 512 to 1,024 changed these H100 results.

| Reference / implicit | Width 512 | Width 1,024 | Implicit saving at 512 / 1,024 |
|---|---:|---:|---:|
| Direct | 1.0212× | 1.0425× | 2.96 / 11.26 µs |
| Native grouped | 1.0353× | 1.0174× | 4.95 / 4.60 µs |
| Standalone builder | 1.0166× | 1.0071× | 2.33 / 1.88 µs |
| Automatic | 1.0266× | 1.0172× | 3.72 / 4.55 µs |

More weight data increased the saving against direct. The marginal advantage of eliminating the separate builder shrank. Width alone cannot predict a larger production speedup. These controls do not establish a pretrained 122B result or predict the impact of sharding.

In the earlier routed-block experiments at hidden 2,048 and intermediate 1,024, uniform synthetic routing gave the following matched direct / implicit ratios. Expert count and executed T vary together. Each initial cell has 25 seeds, and the repeat groups 25 new seeds into five sets.

| GPU | 64 experts T2 | 128 experts T4 | 256 experts T8 | T8 repeat, event / wall | Repeat groups ≥1.05× both clocks |
|---|---:|---:|---:|---:|---:|
| H100 | 0.9980× | 1.0030× | 1.0778× | 1.0635× / 1.0606× | 5/5 |
| L40S | 1.0050× | 1.0326× | 1.0653× | 1.0583× / 1.0576× | 4/5 |

On disjoint repeat routes the T8 direct / implicit ratios collapsed to 0.9999× and 1.0002×. H100 automatic / implicit still reached 1.0580× on that control. A backend change can generate a gap without any routes to combine. The T8 repeat builder / implicit ratios on uniform routes were just 1.0019× and 1.0011×. The earlier pretrained OLMoE T2 decode comparison against matched direct reached 1.0001× and 1.0107×. Its prefill comparison reached 0.9938× and 1.0029×. A single overlap threshold would miss these hardware and workload differences.

## Reproduction and interpretation

Use Python 3.10+ from this folder. The numeric reduction needs only the standard library. The independent check reproduced 52 published primary Qwen pairs, 464 Qwen scaling values including shared controls, and 136 matched Phase 2 repeat records. The chart also uses matplotlib.

~~~powershell
python crossover.py --repo "PATH_TO_PHASEMOE" --out .
python check_reduction.py --repo "PATH_TO_PHASEMOE" --out .
python plot.py --out .
~~~

- [Crossover map](crossover.csv) ranks all eligible tested strategies for each geometry and gives an overall minimum including controls. The lowest mean describes these inputs. It is an exploratory ranking with no claim of statistical separation. Group wins count strict wins over every alternative.
- [Pairwise comparisons](pairwise.csv) give latency saved, speedup, ranges, per-group values and both-clock counts. Each case uses the median CUDA Graph replay time per arm. Each group weights its cases equally. Speedup divides the overall reference mean by the candidate mean. The group range shows empirical variability, not a confidence interval. Replays and reused prompts are dependent. The 1.05× screen counts matched groups on both clocks and does not extrapolate from a single group.
- [Geometry](tiles.csv) records M/N/K/group-M/warps/stages. CuTeDSL has no inferred Triton tile. Blank candidates are unavailable or ineligible. Fallback copies only contribute to the same-path spread control. Selected tiles are the frozen choices in each source study. They may be suboptimal for individual sizes.
- [Qwen raw inputs](https://github.com/SrikarKovvuri/moe-kernel-inference/tree/e5be600/qwen35_validation/results/block) use A for CuTeDSL, N for unchanged Triton and B/C/D/E for direct, grouped, builder and implicit. Matched arms use the shipped tile. Natural and scaling include the whole block. Supplied-ID cases omit the router and shared branch. The random, similar, diverse and overlap partitions reuse requests, grouped by layer-position for descriptive ranges.
- [Earlier raw inputs](https://github.com/SrikarKovvuri/moe-kernel-inference/tree/e5be600/cross_hardware_validation/results) use A for tuned stock, B/C/D for grouped, builder and implicit, and the m suffix for geometry matched to A. A becomes stock_tuned at real T8 on OLMoE, where Triton already groups. This comparison retains the original router. Router replacement and its integrated builder are outside the ranking. H100 auto is CuTeDSL. L40S automatically selected Triton and shipped denotes its shipped configuration. Real group IDs pool observations across layers and cohorts. Initial synthetic groups are individual seeds. Controlled T2 overlap groups are generated workloads. Reuse is the fraction of assignments after the first one for each expert.
- The scripts check complete timing permutations, finite positive samples, historical correctness flags, dispatch, route cardinality, primary group coverage and tile matching. They do not independently rerun GPU correctness checks. The 189 summaries and 2,250 pairwise rows share many input cases.

