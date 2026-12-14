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

[All 40 layers](results/comparison/routing_depth.png) were observed separately from timing. We issued 129 generated tokens to record 128 autoregressive inputs per request. Decode step one consumes the first generated token. Every synchronized T8 group has eight distinct live request IDs and no padding. The [capture audit](results/comparison/routing_audit.json) checks every layer, step and request mapping. We retained the 1,120 selected layer inputs and outputs on a private volume. Published cases include hashes, exact ordered expert IDs and occupancy histograms.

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

## How the paths differ

The [verified model](results/environment/manifest.json) has 40 language layers with 30 gated delta-rule and 10 full-attention layers. We loaded the original 14 shards, measuring 71,903,655,008 bytes of tensor payload and 71,903,878,016 bytes on disk including headers. The single H100 loaded 64.61 GiB for text inference. [Engine messages](results/capture/runtime_excerpt.log) report native BF16 loading, including vLLM's cast of small F32 linear-attention normalization weights. No quantization, offload, speculative decoding or tensor parallel sharding was used.

For each row the original softmax router selects eight distinct IDs and normalizes their scores. The separately gated shared MLP contributes to every token and never enters the occupancy count. Direct Triton gives every assignment a separate expert tile. Native grouping writes a padded permutation so multiple assignments use one weight tile. The standalone builder emits that same format for eligible sizes. The implicit reader lets the first slot for an expert gather its peers. Later owners exit early. Each projection must rediscover the peers. Saving the explicit launch only helps if the lookups and inactive programs cost less. Negative padding sentinels require special handling. Unsupported shapes use native execution.

[Factory records](results/block/heldout/factory/qwen_i512_l0.json) and [kernel traces](results/block/heldout/profiles/l0_g0_s1_t8/) verify automatic FlashInfer CuTeDSL with routing indices, two projections and unpermutation. Triton has its own weight layout and reduction. Both retain the auxiliary shared-expert stream. In the layer-0 step-one profile, six shared operations finished before the first routed-stream kernel started. A separate stream alone does not establish useful overlap. A/B/C/D/E launched 13/14/15/14/14 kernels respectively. The batch used 27 experts, giving 432 and 864 useful projection tiles in the selected grouped geometry. C prepared the alignment in two launches and D used one. E still initializes a direct descriptor. The later scaling setup replaced some per-layer warmup logs for layers 0, 19 and 39. The workloads retain dispatch and backend records, with exact T8 tactic records from four other layers. All live timings start before the gate and finish after the shared addition. No sum of stage medians estimates the overlapping execution.

All [257 held-out cases](results/comparison/block_audit.json) passed across 2,456 arm comparisons and 85,960 timed replays. This includes 1,400 capture-route comparisons, 70 changed-input graph and independent FP32 checks, 63 matched FC1/FC2 comparisons and [68 padding and ownership probes](results/block/heldout/safety.json). The ordered IDs and selected scores were exact on saved inputs. Against the full block, only automatic execution reproduced the capture bitwise. The largest normalized L2 error was 0.005315 and the maximum absolute error was 0.03125, within the prespecified tolerances. These checks establish local numerical behavior. Greedy generation gets a separate gate.
