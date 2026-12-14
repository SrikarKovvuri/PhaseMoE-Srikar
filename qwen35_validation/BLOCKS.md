# Qwen3.5-35B-A3B · H100 block study

## What improved at T8

The primary endpoint averages 100 case medians (five groups × five layers × four decode steps), with equal weight per group. A speedup above one favors the second method. The [paired table](results/comparison/paired.csv) includes wall time, worst losses, group ratios and exploratory 95% bootstrap bounds obtained by resampling the five whole request groups. Neither individual graph launches nor tokens constitute independent replicates.

| Change | Event saving per block | Event speedup | Worst individual case, saved µs |
|---|---:|---:|---:|
| Automatic A → implicit E | +2.741 µs | 1.0180× | −5.728 |
| Automatic A → standalone D | +2.092 µs | 1.0137× | −3.616 |
| Automatic A → native grouped C | −1.279 µs | 0.9918× | −7.104 |
| Unchanged Triton N → E | +13.436 µs | 1.0884× | +1.152 |
| Tuned direct B → C | +4.509 µs | 1.0289× | −1.344 |
| C → D | +3.371 µs | 1.0221× | +2.304 |
| D → E | +0.649 µs | 1.0043× | −2.112 |

**Against production**, E won all five grouped comparisons on both clocks. GPU ratios ranged from 1.014 to 1.021 and wall ratios from 1.013 to 1.019. The event bootstrap interval was 1.015–1.021× within this allocation. This is a small block effect. It missed 1.05× in every group.

**Against Triton**, both D and E cleared 1.05× in every group on both clocks relative to unchanged N. Tuning alone reduced direct time from 165.40 to 160.49 µs. With each method tuned, E's event gain over B ranged from 5.03% to 6.41%. Its wall ratio dipped below 1.05 twice. At the same shipped tile the sequence was 165.43 µs direct, 159.63 µs grouped, 156.21 µs standalone and 155.41 µs implicit. That isolates the dispatch benefit from the tile search. At matched geometry, replacing native alignment saved another 3.42 µs. Ownership recovered just 0.80 µs more.

**Choice before confirmation.** We evaluated the shipped geometry and up to seven alternatives on development cases. The [frozen choice](results/block/selection.json) preferred the simplest grouped method within 1% of the best development event time. It picked D. C, D and E all chose 16×64×128 with four warps and three stages. B chose 16×128×64 with eight warps and three stages. Development supported activating D at T7 and T8. The full serving screen has its own gate and selection rule.

## Learned routes and time in the decode

[All 40 layers](results/comparison/routing_depth.png) were observed separately from timing. We issued 129 generated tokens to record 128 autoregressive inputs per request. Decode step one consumes the first generated token. Every synchronized T8 group has eight distinct live request IDs and no padding. The [capture audit](results/comparison/routing_audit.json) checks every layer, step and request mapping. We retained 1,120 selected layer inputs and outputs from development and confirmation plus 640 from the repeat on a private volume. Published cases include hashes, exact ordered expert IDs and occupancy histograms.

| Step | Repeated assignments, all layers | Automatic A µs | Direct B µs | Native C µs | Builder D µs | Owner E µs |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 53.45% | 116.93 | 129.06 | 121.41 | 117.90 | 117.80 |
| 16 | 19.18% | 161.89 | 167.08 | 163.33 | 160.07 | 159.45 |
| 64 | 15.37% | 168.80 | 172.42 | 168.71 | 165.31 | 164.36 |
| 128 | 13.06% | 171.20 | 173.39 | 170.48 | 167.17 | 166.23 |

Timings use the five prespecified layers 0, 9, 19, 29 and 39. The supplemental strata picked on development data were 31, 29 and 6. Layer 29 is already a primary layer. [Per-layer results](results/comparison/blocks.csv) count it once.

- The five held-out groups averaged **53.39 unique experts out of 64 assignments** over all 25,600 decode-layer calls. Reuse was 16.57% (group range 15.16–17.97%). Independent uniform top-eight sampling without replacement gives expected unique count `256 × (1 − (1 − 8/256)^8)`, or 10.28% reuse. Only three calls were disjoint. Reuse ranged from 12.47% on layer 0 to 20.11% on layer 39.
- Taking just the four requested positions overweights the first step. On the five primary layers these positions averaged 24.25% reuse versus 16.28% across all positions. Removing step one from the timed cases gives A 167.29 µs and E 163.35 µs. **More reuse helps against direct execution but does not guarantee a larger advantage over an automatic backend that already groups.** This is why step one can look good against Triton and still lose to FlashInfer.
- The [sensitivity table](results/comparison/routing_sensitivity.csv) retains groups with distinct input token IDs and separately censors at the first configured EOS. Fixed lengths ignore EOS for equal work. Six of 40 held-out generations contained that token. Reuse remained above the uniform prediction under both restrictions. The [prompt categories](results/comparison/routing_category.csv) describe rows within each batch. The [subset analysis](results/comparison/routing_subsets.csv) computes the expected reuse for smaller subsets, separate from actual batch measurements.
- [Prefill](results/comparison/routing_phase.csv) used 226.2 experts on average and had 96.39% repeated assignments. Hundreds of rows can be assigned to one expert, so the repeated fraction alone no longer predicts eliminated tiles.

## Does the block gain repeat?

We kept the [selection](results/block/selection.json) fixed, changed H100s ([original device](results/block/heldout/system.json), [repeat device](results/block/unseen/system.json)) and used four new groups of eight. The repeat verified [80 cases](results/block/unseen/status.json) using the five primary layers at the same four steps. All-layer decode reuse was 16.56% on these requests. These are two allocations with different inputs, so comparisons are paired **within** each allocation.

| Event comparison | First 100 cases | Fresh 80 cases | Fresh group range | Fresh wall ratio |
|---|---:|---:|---:|---:|
| Unchanged Triton N / E | 1.0884× | 1.0963× | 1.0872–1.1143 | 1.0879× |
| Tuned direct B / E | 1.0561× | 1.0445× | 1.0357–1.0552 | 1.0408× |
| Native grouped C / D | 1.0221× | 1.0191× | 1.0185–1.0199 | 1.0176× |
| Standalone D / E | 1.0043× | 1.0060× | 1.0052–1.0065 | 1.0053× |
| Automatic A / E | 1.0180× | 1.0234× | 1.0176–1.0267 | 1.0218× |

E beat N on GPU time in every one of the 180 primary cases. The narrowest win was 0.352 µs. When we compared tuned C, D and E to A, N and B, only N to D and N to E cleared the 5% threshold on both allocations. On the repeat, D saved 12.749 µs against N and E saved another 0.841 µs against D. At shipped geometry D to E saved 0.332 µs and lost one of four group means. The broader Triton result replicated more strongly than the advantage of embedding assignment lookup in the GEMMs.

![Group ranges on each device](plots/replication.png)

## Where to switch Triton dispatch

The [first-step grid](results/comparison/scaling.csv) and [later grid](results/comparison/late_scaling.csv) replay exact executed rows in layers 0, 19 and 39. Forced direct and grouped share the shipped configuration for each T in the comparison below. Automatic FlashInfer already groups across the grid. Unmodified Triton dispatches directly through T8 and groups from T9. D runs for T1–8, E only for T2, T4 and T8. Their other entries measure native Triton fallback. [Raw cases](results/block/controls/) record the dispatch, tile and useful projection counts. A's opaque backend has no inferred Triton tile count.

| Executed T | First-step reuse | Direct / grouped | Step 64 reuse | Direct / grouped | Step 64 N / tuned D |
|---:|---:|---:|---:|---:|---:|
| 2 | 15.8% | 0.942× | 0.8% | 0.937× | 1.003× |
| 4 | 32.7% | 1.002× | 5.6% | 0.986× | 1.014× |
| 6 | 42.2% | 1.011× | 12.9% | 0.973× | 0.989× |
| 7 | 47.0% | 1.153× | 12.7% | 1.014× | 1.063× |
| 8 | 48.9% | 1.145× | 15.0% | 1.013× | 1.057× |
| 9 | 51.9% | 1.210× | 17.2% | 1.051× | fallback |
| 16 | 62.5% | 1.318× | 30.2% | 1.170× | fallback |

The first sustained crossover is T4 at the first step, barely, and T7 later. **T7–8 is the defensible region to investigate.** At T6 the direction changes with position. The step-64 study used the original held-out states on the second GPU, so position and allocation also differ. At T9 and above, beating forced direct says little about improving the native choice. T64 concatenates 40 rows from the target step with 24 from the next captured step (16 or 128). It is a block stress case. The smaller subsets and T9 wraparound reuse requests, so these points do not supply new independent trials.

One counterexample matters. At T1 step 64 there are **zero** repeated assignments, yet grouped looks 1.31× faster. E was disabled and ran the same direct tile as N, but the separate graph medians averaged 48.09 and 66.13 µs. At the first step the same two controls were 59.31 and 59.21 µs. This invalidates a grouping explanation for the T1 outlier. We have no isolated cause for that timing discrepancy. At T7 later, the disabled E control tracked N within 0.3%. At T8 the separate matched direct control tracked N within 0.5%. Treat other small differences near parity cautiously.

At step 64, even the two direct variants using the same tile differed by 2.84% at T3 and 3.66% at T4. Both differences exceed the observed N / D benefits there. The last column also includes tuning the builder's tile. These are additional reasons to leave the small shapes alone.

![Effect of position on the crossover](plots/decode_step.png)

## Fixed-input diagnostics

These [supplied-ID measurements](results/comparison/controls.csv) time the **routed branch alone**. They omit routing and shared-expert operations. The width and routing controls use layer 19 at step 64, five batches each, a single fixed Triton tile and matching per-row score multisets. The [reducer](blocks.py) verifies identical activation and score hashes and the same random IDs across width trials. The two synthetic weight banks have different widths. The trained pair shares the actual layer weights.

| Bank and routing | Reuse | Auto µs | Direct µs | Native grouped µs | Builder µs | Owner µs |
|---|---:|---:|---:|---:|---:|---:|
| Synthetic 1,024, uniform | 11.25% | 269.49 | 276.20 | 269.55 | 266.82 | 264.94 |
| Synthetic 512, uniform | 11.25% | 143.79 | 143.03 | 145.01 | 142.40 | 140.07 |
| Trained 512, uniform | 11.25% | 144.05 | 142.90 | 144.58 | 142.08 | 139.90 |
| Trained 512, learned | 12.50% | 140.91 | 141.95 | 143.38 | 140.67 | 138.83 |

Halving width reduced the owner saving over direct from 11.26 to 2.96 µs. Native grouping went from 6.66 µs ahead to 1.98 µs behind. At width 512 the learned IDs in this slice improved the direct-to-owner saving only from 3.00 to 3.12 µs. These observations fit a smaller opportunity to amortize metadata with narrower projections. They do not establish which memory level or instruction dominates.

## What changes when the same requests share a batch?

For each of five layers and four positions, repartition the same 40 rows into five batches of eight. Every strategy preserves the original per-request expert IDs, probabilities and activation. Each row below therefore covers 100 batch measurements of the same work, with frozen tuned tiles. [All partitions](results/comparison/partition_cases.csv) are available. Similarity uses mean pairwise cosine similarity on centered, inverse-frequency-weighted input-token embeddings as a proxy for topic similarity. That proxy has no semantic guarantee. The high and low overlap partitions use future routing knowledge specific to each layer.

| Partition | Reuse | Direct µs | Native grouped µs | Builder µs | Owner µs | Direct / native |
|---|---:|---:|---:|---:|---:|---:|
| Random | 25.44% | 127.07 | 123.45 | 120.92 | 120.23 | 1.029× |
| Similar | 28.42% | 123.53 | 120.07 | 117.49 | 116.74 | 1.029× |
| Diverse | 24.62% | 128.13 | 124.43 | 121.87 | 121.10 | 1.030× |
| High overlap | 41.95% | 109.09 | 101.76 | 99.31 | 98.63 | 1.072× |
| Low overlap | 15.20% | 138.24 | 138.02 | 135.42 | 134.44 | 1.002× |

Even direct execution became faster with more shared experts. Repeated accesses to the same weights could explain part of that effect, but we did not measure cache hits. The incremental benefit of native grouping increased from 0.22 to 7.33 µs between the extremes. E's savings over D stayed below 1 µs in every partition mean. These replays give no credit for an online scheduler. They exclude queueing delay, scoring and rearrangement.

## How the paths differ

The [verified model](results/environment/manifest.json) has 40 language layers with 30 gated delta-rule and 10 full-attention layers. We loaded the original 14 shards, measuring 71,903,655,008 bytes of tensor payload and 71,903,878,016 bytes on disk including headers. The single H100 loaded 64.61 GiB for text inference. [Engine messages](results/capture/runtime_excerpt.log) report native BF16 loading, including vLLM's cast of small F32 linear-attention normalization weights. No quantization, offload, speculative decoding or tensor parallel sharding was used.

For each row the original softmax router selects eight distinct IDs and normalizes their scores. The separately gated shared MLP contributes to every token and never enters the occupancy count. Direct Triton gives every assignment a separate expert tile. Native grouping writes a padded permutation so multiple assignments use one weight tile. The standalone builder emits that same format for eligible sizes. The implicit reader lets the first slot for an expert gather its peers. Later owners exit early. Each projection must rediscover the peers. Saving the explicit launch only helps if the lookups and inactive programs cost less. Negative padding sentinels require special handling. Unsupported shapes use native execution.

[Factory records](results/block/heldout/factory/qwen_i512_l0.json) and [kernel traces](results/block/heldout/profiles/l0_g0_s1_t8/) verify automatic FlashInfer CuTeDSL with routing indices, two projections and unpermutation. Triton has its own weight layout and reduction. Both retain the auxiliary shared-expert stream. In the layer-0 step-one profile, six shared operations finished before the first routed-stream kernel started. A separate stream alone does not establish useful overlap. A/B/C/D/E launched 13/14/15/14/14 kernels respectively. The batch used 27 experts, giving 432 and 864 useful projection tiles in the selected grouped geometry. C prepared the alignment in two launches and D used one. E still initializes a direct descriptor. The later scaling setup replaced some per-layer warmup logs for layers 0, 19 and 39. The workloads retain dispatch and backend records, with exact T8 tactic records from four other layers. All live timings start before the gate and finish after the shared addition. No sum of stage medians estimates the overlapping execution.

All [257 held-out cases](results/comparison/block_audit.json) passed across 2,456 arm comparisons and 85,960 timed replays. This includes 1,400 capture-route comparisons, 70 changed-input graph and independent FP32 checks, 63 matched FC1/FC2 comparisons and [68 padding and ownership probes](results/block/heldout/safety.json). The ordered IDs and selected scores were exact on saved inputs. Against the full block, only automatic execution reproduced the capture bitwise. The largest normalized L2 error was 0.005315 and the maximum absolute error was 0.03125, within the prespecified tolerances. These checks establish local numerical behavior. Greedy generation gets a separate gate.
