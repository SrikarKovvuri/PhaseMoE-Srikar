# Phase 1.5 · Implicit expert grouping on the RTX 4060 Laptop

| Experts | Top-k | Tokens | Native direct | Native grouped | Optimized grouped | Implicit grouping | Best speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 8 | 2 | 968.81 | 859.70 | **822.97** | 823.89 | 1.178× |
| 128 | 8 | 4 | 1,749.40 | 1,281.48 | **1,268.45** | 1,273.28 | 1.380× |
| 256 | 8 | 8 | 3,330.94 | 2,167.67 | **2,155.90** | 2,171.27 | 1.545× |

**Synthetic stress test, complete routed block, GPU µs.** [First confirmation](results/mix.csv) averages 30 case medians per shape with equal weight for six routing distributions. The best speedup divides the strongest unchanged vLLM time (969.16, 1,749.88, 3,330.90 µs) by the fastest measured column. Forced direct is timed separately. Optimized grouped means the PhaseMoE standalone metadata builder with native expert GEMMs. The mix deliberately includes extreme sharing. It does not estimate serving traffic.

**Recommendation.** Take the dispatch question and the standalone builder to cross-device testing. Keep the implicit owner as a comparison. **Do not propose the owner for upstream vLLM yet.** It reproduced the two-token improvement and scaled to eight tokens, but an existing builder already delivered essentially the same or better latency. On trained inputs our previous integrated router remained faster.

## Pretrained OLMoE-1B-7B-0924

Each row replays trained BF16 weights and saved hidden states with the native gate. Decode combines two requests. Prefill uses two positions from one prompt. The first six rows each cover five groups at layers 0, 8 and 15. The two original controls cover layer 0 only. Times are GPU µs. Ratios compare the owner with the strongest unchanged control on each clock. [First run](results/mix.csv) · [repeat](results/repeat/mix.csv) · [case results](results/pairs.csv)

| Two-token workload | Unchanged | Native grouped | Builder | Owner | Prior integrated router | Owner GPU / wall | Saved µs | Repeat GPU / wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical decode | 960.24 | 914.43 | 874.77 | 876.48 | 844.08 | 1.096× / 1.085× | 83.76 | 1.088× / 1.080× |
| Historical prefill | 959.21 | 906.34 | 873.40 | 869.65 | 836.64 | 1.103× / 1.089× | 89.57 | 1.102× / 1.090× |
| Templated decode | 956.62 | 893.61 | 857.74 | 858.18 | 827.53 | 1.115× / 1.101× | 98.44 | 1.104× / 1.089× |
| Templated prefill | 966.38 | 988.67 | 957.54 | 952.90 | 921.33 | 1.014× / 1.005× | 13.48 | 1.015× / 1.012× |
| Varied decode | 959.25 | 927.23 | 890.64 | 890.13 | 855.48 | 1.078× / 1.065× | 69.12 | 1.080× / 1.068× |
| Varied prefill | 960.44 | 895.52 | 860.67 | 860.23 | 829.00 | 1.117× / 1.102× | 100.22 | 1.120× / 1.103× |
| Original decode L0 | 938.50 | 639.49 | 603.96 | 621.98 | 575.90 | 1.509× / 1.438× | 316.52 | 1.506× / 1.440× |
| Original prefill L0 | 957.95 | 888.52 | 856.68 | 854.84 | 825.96 | 1.121× / 1.101× | 103.12 | 1.124× / 1.107× |

**1. Did the historical win reproduce?** Yes. The [older owner results](../retest_vllm/01_direct_grouped/repeat_aggregate.csv) were 1.079× GPU / 1.082× wall on decode and 1.093× / 1.082× on prefill. The first two rows above repeat the effect on [pinned main](results/runtime.json).

**2. Did it beat the best existing PhaseMoE path?** No. Across the 60 templated and varied cases the owner saved **70.31 µs** (960.67 → 890.36, **1.079× GPU / 1.067× wall**). On repeat it saved **58.55 µs** (813.01 → 754.46, **1.078× / 1.066×**). It beat forced native grouping by 35.90 and 4.81 µs. Its edge over our standalone builder was +1.29 and −0.76 µs. The parallel integrated router beat it by **32.03 and 5.21 µs**. Comparing only with shipped vLLM (1,475.46 µs initially) would credit the owner for a large tile-tuning gain. [Policy means](results/policies.csv) · [repeat](results/repeat/policies.csv)

Only **varied prefill L0** of the 12 templated/varied layer and workload combinations cleared 1.05× in all five groups on both clocks in both runs. Its first paired median was 1.142× / 1.114×, saving 117.25 GPU µs. Original decode L0 also passed both runs. Historical and templated decode L0 passed only on repeat. All four had already passed with the [Phase 1 complete candidate](../vllm_main_integration/README.md). No newly qualifying real workload emerged. [First thresholds](results/families.csv) · [repeat thresholds](results/repeat/families.csv)

**3. What if tokens share nothing?** The owner removes most of the native grouping penalty. Across 21 disjoint real cases, native grouping cost 42.52 µs above unchanged and the owner cost **4.19 µs** (0.996×). On repeat the costs were 7.73 and **3.61 µs**. Across the other 39 cases the owner saved **110.43 and 92.03 µs** (1.131× both times). Averages depend heavily on this split.

![Complete routed-block speedup as two tokens share more experts](results/overlap.png)

The [controlled sweep](results/raw/matched.json.gz) uses trained layer-0 weights with synthetic activations and the original label permutations. With 0 through 8 shared experts, direct / owner was **0.9995, 1.0458, 1.0905, 1.1503, 1.2255, 1.3092, 1.3761, 1.4217, 1.5337×**. GPU savings ranged from −0.51 to 234.50 µs. Three shared experts were sufficient to clear both clocks in every group at this geometry. The [shipped-tile sweep](results/raw/overlap.json.gz) ranged from 1.025× to 1.837×. The older supplied-route experiment had a different timing boundary.

## Generalization and cost

**4–5. Beyond T2 and 64 experts?** Yes for the tested synthetic shapes. The [15-shape screen](results/mix.csv) observed the [pinned direct predicate](PLAN.md) at all three equality points, where `4 × T × K = E`. The initial screen with precomputed grouping indicated enough headroom to try T4 and T8. The follow-up kept hidden width 2,048, intermediate width 1,024, top-8 and BF16 fixed. The larger models use random expert and gate weights. They establish shape coverage only.

| E / T | Owner GPU / wall vs unchanged | Saved GPU µs | Free grouped µs | Repeat GPU / wall | Repeat saved µs | Disjoint loss µs, first / repeat |
|---|---:|---:|---:|---:|---:|---:|
| 64 / 2 | 1.176× / 1.163× | 145.27 | 819.11 | 1.171× / 1.152× | 116.38 | 1.02 / −1.02 |
| 128 / 4 | 1.374× / 1.336× | 476.60 | 1,263.63 | 1.314× / 1.286× | 354.37 | 6.66 / 15.36 |
| 256 / 8 | 1.534× / 1.496× | 1,159.63 | 2,147.21 | 1.530× / 1.487× | 1,157.85 | 15.36 / 24.58 |

Free grouping supplies native grouped metadata at the owner's tile outside timing. All other methods pay their preparation costs. Disjoint losses are paired medians. Across the synthetic mix the owner beat native grouped by 35.81 µs at T2 and 8.21 µs at T4, then lost by 3.60 µs at T8. Against our builder it lost by 0.92, 4.83 and 15.38 µs. The first matched shipped-tile comparison also favored grouping, with direct / owner of 1.247×, 1.400× and 1.504×.

![Range of group speedups at all three direct-dispatch boundaries](results/boundaries.png)

All 12 moderate, strong, identical and skewed shape/family combinations passed the five-group rule in both runs. None of the six disjoint or uniform combinations did. The **5.42×** median for T8 identical routes is an extreme case where only eight experts serve 64 assignments. Our builder was already faster there.

### Uniform routing

With independent uniform top-8 draws without replacement within a token, expected unique experts are `E × (1 − (1 − 8/E)^T)`. The predicted reduction is in useful row tiles. Actual latency depends on preparation, memory access and which programs execute the dot products. The first uniform groups cleared 5% on both clocks in **1/5, 4/5 and 4/5** cases. We retained those results and checked [25 more seeds per shape](results/mix.csv) at the original common tile, using shipped and that tile as unchanged controls.

| E / T | Expected / observed tile reduction | Owner GPU / wall | Saved GPU µs | Both clocks ≥1.05× | Owner advantage over builder µs |
|---|---:|---:|---:|---:|---:|
| 64 / 2 | 6.25% / 4.25% | 1.033× / 1.029× | 26.85 | 7/25 | 0.37 |
| 128 / 4 | 8.99% / 10.50% | 1.094× / 1.087× | 139.35 | 18/25 | 0.49 |
| 256 / 8 | 10.28% / 10.38% | 1.101× / 1.094× | 296.98 | 24/25 | 1.54 |

**6. How expensive is ownership detection?** Direct indexing gives each assignment an output-row tile. If two tokens select the same expert, two programs can read and multiply the same weight tile. Native grouping pays once to align rows and shares that schedule across both projections. The [T2 owner](01_owner_reproduction/owner.py) searches the other token's eight slots. The [T4 and T8 owner](03_generalized_owner/reader.py) finds the matching flattened slot in each token or a sentinel. Only the lowest matching slot runs the expert math for that column. Each participant keeps its original slot for FC1, FC2 and weighting. Unique top-8 IDs guarantee at most one match per token. Since T fits in a row tile, unused rows can stay masked without a compaction scan.

Every output-column tile repeats the lookup in both projections. At matched geometry, complete owner time exceeded free grouping by **4.78, 9.64 and 24.06 µs** initially and **0.84, 1.69 and 27.58 µs** on repeat. This difference includes addressing, scheduling and direct descriptor setup. It cannot isolate the cost of individual comparisons.

The [T8 profile](results/profile_e256_t8.csv) at the shipped tile illustrates why saving a launch can lose time. For identical choices, 2,048 programs launch per projection and 256 do useful math with grouping. Owner FC1/FC2 took 287.69/159.05 µs versus 279.30/150.84 µs with free grouped metadata. Native grouping spent 3.68 µs preparing rows and our builder spent 1.41 µs. Total kernels were 9 native grouped, 8 builder, 8 owner and 7 free. Owner used 70/72 registers per thread versus 72/78 grouped, both with 61,440 shared bytes per block. These are independent profile medians. The [T2 profile](results/profile_e64_t2.csv) crossed a clock change, so use the paired graphs for comparisons. [T4 profile](results/profile_e128_t4.csv)

**7. Did warp matching help?** No reliable advantage. The [SM89 probe](04_warp_matching/reader.py) makes every lane participate in [PTX match](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-match-sync) through [Triton inline assembly](https://triton-lang.org/main/python-api/generated/triton.language.inline_asm_elementwise.html). At T2 upper lanes use an invalid key with in-bounds loads. A shuffle broadcasts the slot's mask, the lowest bit elects the owner and a population count detects singletons. We checked the emitted instructions before divergence and [instrumented ownership](results/ownership_warp.json). Savings averaged **0.23 µs** at T2 and **0.17 µs** at T4. T4 wall time rose by 1.50 µs.

## Dispatch and integration

**8. Can a static rule help?** Yes, with important regressions. For the nine supported E and T combinations, the first development choices reduce to using the owner on direct shapes and keeping grouped execution elsewhere. We transferred the common tile to six neighboring shapes without retuning. T1 and T16 were screened and tested for fallback only. [Policy comparison](results/policies.csv) averages all 270 synthetic cases, including experiments at different power levels.

| Policy | GPU µs | Wall µs |
|---|---:|---:|
| Strongest unchanged automatic | 1,683.35 | 1,737.14 |
| Always direct | 2,061.53 | 2,101.93 |
| Always native grouped | 1,429.02 | 1,490.73 |
| Always implicit | 1,417.93 | 1,480.11 |
| Shape rule | 1,422.14 | 1,483.32 |
| Free choice among direct, native grouped and implicit | 1,413.03 | 1,473.84 |
| Standalone builder, outside that choice set | **1,409.45** | **1,473.47** |

The static rule gave 1.184× GPU / 1.171× wall versus automatic. Always implicit was slightly quicker. Even free per-case selection recovered just 9.11 µs over the rule and 0.92 µs over always implicit on the real T2 mix. This leaves little room for runtime classification.

**9. Can the optimized router feed the owner?** Yes. In a separate [matched replay](results/raw/router.json.gz) of the same 60 real cases, native direct took 816.27 µs and native owner 753.38 µs. Parallel projection and selection with no grouped schedule took 810.05 µs direct and **747.32 µs** implicit. That saved 6.06 µs over native owner. The integrated router with grouped execution took 748.65 µs and the parallel router with separate builder took 748.19 µs. The combined owner advantage over integrated was only **1.33 µs, 1.002×** (799.25 vs 800.23 µs wall).

**10. What advances?** On [L40S and H100](modal_handoff/README.md), retune automatic and forced native grouping, the standalone writer and the prior integrated T2 path. Carry portable ownership as a research control. Grouping is promising against unchanged dispatch. The owner remains research-only against PhaseMoE. No new candidate meets the strong criterion across the full supported mix.

**11. What should we drop?** Deprioritize warp-specific ownership, a separate mask generator, a runtime overlap classifier and further router/owner fusion for these shapes. Neither the matched tests nor the free policy oracle supports adding that complexity. A separate mask generator was not implemented.

**12. Smallest upstream change?** The [14 added lines](patches/native-boundary.patch) retain native alignment at equality for these SM89 BF16 dimensions, T and K. They preserve other dispatch decisions. [Thirty replay checks](results/boundary_checks.json) verified both inputs at each of 15 shapes. The separate [opt-in reader diff](patches/owner-opt-in.patch) needs 69 additions and 17 deletions plus a caller guaranteeing unique in-range global IDs. Its [45 checks](results/patch_checks.json) cover both projections, opt-out and fallback.

We [applied and timed](patches/measure.py) the small change in a temporary wheel overlay. Both graphs used the same tile. The control restored the upstream predicate. This follow-up reused the real cases and added 90 new synthetic cases. [Raw comparisons](results/boundary/pairs.csv) · [aggregates](results/boundary/mix.csv)

| Real T2 comparison | Automatic → patched GPU µs | GPU / wall | Saved GPU µs |
|---|---:|---:|---:|
| Shipped tile, all 60 | 1,418.25 → 1,327.87 | 1.068× / 1.062× | 90.38 |
| Best unchanged tile, all 60 | 973.56 → 936.91 | 1.039× / 1.035× | 36.65 |
| Best unchanged tile, 39 shared | 966.46 → 888.85 | 1.087× / 1.079× | 77.61 |
| Best unchanged tile, 21 disjoint | 986.75 → 1,026.17 | 0.962× / 0.963× | −39.42 |

All 21 disjoint real cases regressed. The small patch is useful for validation, but changing the default would impose a real cost on low-overlap traffic.

## Evidence and limits

- [Plan](PLAN.md) · [reproduction commands](REPRODUCE.md) · [verified wheel](results/runtime.json) at `349acd674cd14ca3e41774ebf9e6b134bb35bd07`, PyTorch 2.14.0+cu132 and Triton 3.8.0. One resident routed layer on one RTX 4060 Laptop. No attention, network communication or serving measurements.
- The first comparison fixed the shipped 16 × 64 × 128 tile. Each method then searched the same five tiles on separate development prompts or seeds. All initially selected 16 × 64 × 64, four warps, two stages. We froze choices before 50 randomized paired graph rounds per group after warmup. The [new search](results/repeat/comparison.csv) changed several winners. All 190 confirmation cases matched input fingerprints, ordered IDs, probabilities and round permutations across periods.
- Each timed block includes gate projection, native softmax top-8 without renormalization unless explicitly testing the parallel router, preparation, FC1, SwiGLU, FC2 and weighted combination. Controlled activations realize the [target IDs](02_configuration_sweep/routes.py) through BF16 routing. Raw archives include load histograms, padding and useful tiles. Group ratios use paired medians. Aggregate ratios divide sums of equally weighted case medians. The unchanged comparator takes the fastest eligible automatic median per case and clock among shipped, fixed, independently tuned and prior Phase 1 configurations when present.
- [Original](results/manifest.json), [repeat](results/repeat/manifest.json) and [patch](results/boundary/manifest.json) audits covered 559,964 timed calls, 49,978 paired rounds and 25,732 method/input checks. [Checks](benchmarks/checks.py) require exact IDs and native probabilities. The optional parallel router keeps exact IDs and probability tolerances of 2e−6 absolute and 2e−5 relative. Outputs must match stock, FP32 and the staged reference within 0.02 absolute plus 0.03 relative error per element and 0.01 relative L2. We poisoned buffers, changed inputs during graph replay and required bitwise FC1/FC2 agreement with matched grouped execution for the owner.
- [Slot instrumentation](benchmarks/ownership.py) verified 516,096 exact claims plus 57,344 warp claims. Eligibility requires a trusted unique top-8 producer, contiguous global int32 IDs, compatible unsorted layouts, resident BF16 weights, no expert map and supported row heights of 16 or 32. The [fallback tests](results/ownership_e64.json) cover nine rejected contracts and bitwise native results at T1, T3 and T16.
- [Initial](results/clocks.csv) → [repeat](results/repeat/clocks.csv) median power and SM clock on real inputs changed from 25.47 W / 1,650 MHz to 45.23 W / 2,415 MHz. The three synthetic boundaries went from 24.02 / 28.12 / 34.71 W to 49.54 / 50.25 / 34.86 W. **T8 returned to lower power.** The periods are uncontrolled. Some CUDA event intervals exceeded synchronized wall time, including [639 of 1,500](results/clock_check.csv) initial tuned automatic T8 samples and [568](results/repeat/clock_check.csv) on repeat. The cause is unresolved. We retain all observations, require agreement on both clocks and make no inference about host overhead from their difference.

### Does the result survive removing CUDA timing events?

Yes for the overall T8 comparison. A [host-only timing pass](results/wall_only/mix.csv) repeated all 30 T8 cases and 300 numerical checks at the original frozen configurations. With one graph replay per stream synchronization, unchanged took 3,612.28 µs, native grouped 2,459.52, the builder **2,436.67** and the owner 2,480.64. The owner retained **1.456×** over unchanged and lost 43.97 µs to the builder. At three consecutive replays per synchronization it achieved 1.505× and lost 20.12 µs per replay to the builder. Disjoint direct-versus-owner margins changed sign (0.980× single, 1.029× amortized). Use isolated latency for the decision. This check supports the overall ranking while leaving the clock discrepancy unresolved.
