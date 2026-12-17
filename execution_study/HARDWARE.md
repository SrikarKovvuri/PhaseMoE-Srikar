# Why grouping helps and what implicit ownership adds

**Grouping explains most of the improvement over direct Triton on the synthetic 256-expert, eight-token workload.** The standalone builder also removes much of native alignment's cost. Implicit ownership adds about 0.5–0.7 µs on H100 and 1.1–1.7 µs on L40S. Its advantage over the builder stays below 0.3% in these matched uniform runs. No hardware counter here establishes a distinct memory-traffic advantage of implicit ownership over the builder.

These are CPU reanalyses of the [saved cross-hardware experiments](https://github.com/SrikarKovvuri/moe-kernel-inference/tree/e5be600/cross_hardware_validation/results), including trained OLMoE and synthetic layers with hidden size 2,048, intermediate size 1,024, BF16 and top eight. Qwen3.5-35B has a different expert width. We use method names because the original cross-hardware records label direct Triton A, native grouping Bm, the standalone builder Cm and implicit ownership Dm. The later Qwen experiment uses different letters. All four methods here use the same projection tiles, warps and stages within each comparison. H100 automatic FlashInfer is a separate backend.

## Whole routed block

Each uniform bank contains 25 seeds with 25 randomized paired CUDA Graph rounds per seed. We average per-seed medians. The three savings columns are adjacent differences in GPU event time, in µs. The first switches direct to native grouped execution, the second changes only the schedule writer and the third changes from an explicit schedule to implicit peer discovery. These describe this specific sequence of changes. They are not independent additive effects in other orders.

| GPU and bank | Direct µs | Native µs | Builder µs | Implicit µs | Grouping saves | Writer saves | Implicit saves | Implicit faster than builder, event / wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H100 first | 281.875 | 265.267 | 262.243 | 261.531 | 16.608 | 3.025 | 0.712 | 23/25 · 24/25 |
| H100 repeat | 282.154 | 268.339 | 265.805 | 265.298 | 13.815 | 2.534 | 0.508 | 21/25 · 20/25 |
| L40S first | 1,075.959 | 1,014.307 | 1,011.690 | 1,009.987 | 61.652 | 2.616 | 1.704 | 25/25 · 25/25 |
| L40S repeat | 1,080.145 | 1,023.977 | 1,021.787 | 1,020.659 | 56.168 | 2.190 | 1.128 | 22/25 · 25/25 |

With disjoint routes in the second bank, implicit and direct effectively tie on both GPUs. Identical routes save 107.4 µs on H100 and 140.7 µs on L40S over direct. Those endpoints have just five seeds each. All 288 case measurements, summarized by family and clock, are in [hardware_deltas.csv](hardware_deltas.csv).

## Mechanism 1 — group duplicate assignments before doing the projection work

Seed 301 selects 54 distinct experts in 64 assignments. Every matched projection launches 2,048 thread blocks. Direct Triton does useful projection work in all 2,048. Each grouping method needs 1,728, a 15.625% reduction. For implicit ownership, the first occurrence of an expert gathers the rows and later occurrences return early. The useful count comes from the routes and tile shape. CUPTI verifies the launch grid.

Nsight Compute recorded these decimal MB across FC1 and FC2 on separate eager passes. The builder itself has no NCU capture. Totals include reads and writes attributed to the projections, without routing, setup and reduction.

| GPU | Method | Read MB | Write MB | Read + write MB |
|---|---|---:|---:|---:|
| H100 | Direct | 761.191 | 9.878 | 771.069 |
| H100 | Native grouped | 679.737 | 9.653 | 689.390 |
| H100 | Implicit | 679.545 | 10.175 | 689.721 |
| L40S | Direct | 848.895 | 12.648 | 861.543 |
| L40S | Native grouped | 779.624 | 111.591 | 891.215 |
| L40S | Implicit | 779.416 | 95.979 | 875.395 |

- **Reads.** Direct to implicit cuts read traffic by 10.7% on H100 and 8.2% on L40S. Native grouping and implicit differ by under 0.03% in read volume on each GPU. This supports reuse from grouping generally.
- **Writes.** On L40S the recorded write increase outweighs the read reduction. The combined counter rises 1.6%. A general claim that fewer total DRAM bytes explain the speedup fails this check. These counters cannot tell us the source of each write.
- **Stalls.** H100 long-scoreboard stalls span 66.06–70.34% across the six projection samples, with tensor-active values of 7.41–8.12% of peak sustained active and achieved occupancy around 29–30%. This is consistent with latency waiting for data. It does not prove DRAM bandwidth saturation.
- **Counterexample.** The fully shared real T2 case halves useful tiles from 512 to 256 but H100 reads are already about 100.7 MB for all three methods. Its direct L2 sector hit rates are 35.34% / 39.63% versus 2.60% / 4.71% for implicit FC1 / FC2. On L40S all three read about 116 MB. The disjoint T2 case also sees negligible read savings. Direct execution can reuse data through caching even when it repeats arithmetic.

[Projection metrics](hardware_ncu.csv) retain the workload labels, all seven requested counters, launch ID and grid for each of 36 records. Each route/method/projection has just one measured launch per GPU. NCU used unmodified clocks and uncontrolled caches. Do not convert these numbers to bandwidth using the separately collected graph timings.

## Mechanism 2 — avoid alignment work and pay for peer discovery

The same synthetic route in five CUPTI graph replays gives the following median metadata times. Launches count all kernels in the routed block. The L40S gate uses an additional reduction kernel.

| GPU | Direct | Native grouping | Standalone builder | Implicit ownership |
|---|---:|---:|---:|---:|
| H100 metadata µs | 0.928 | 4.288 | 1.728 | 0.960 |
| H100 launches | 7 | 8 | 7 | 7 |
| L40S metadata µs | 0.864 | 4.128 | 1.728 | 0.864 |
| L40S launches | 8 | 9 | 8 | 8 |

Native grouping uses alignment and count/sort kernels on this shape. The standalone builder writes compatible metadata in one kernel. The implicit implementation keeps the direct path's integer fill and discovers peers in both projections. **Removing the explicit schedule leaves the same launch count as the builder.** The CUPTI metadata medians exclude that in-projection work. These instrumented stages should not be added to the unprofiled graph results.

H100's recorded native and builder projection cubin hashes match exactly for both projections on each of three inspected shapes. Both use the same grouped GEMMs. All four methods have 16 static HMMA.16816.F32.BF16 sites per projection on the synthetic shape and no reported spills. The implicit path raises PTX bar.sync counts from 5/5 in native grouping to 11/13. This suggests extra coordination work, although static instruction counts cannot determine its dynamic cost. The separate FlashInfer PTX dumps include warp-group MMA and bulk tensor copies. The Triton measurements cannot isolate the cause of a difference against that backend.

See [CUPTI stages and matched unprofiled timing](hardware_stages.csv) and [static code records](hardware_code.csv). Empty counter cells identify uncaptured methods. L40S used the un-suffixed profiles only after verifying the same method and identical configuration as the matched arm.

## Sensitivity to replay history

On L40S the builder trails implicit by 12.98 µs averaged over 60 real OLMoE T2 cases. This apparent margin changes sign depending on the previous replay.

| Preceding graph | Builder µs | Implicit µs | Builder minus implicit µs |
|---|---:|---:|---:|
| Direct | 258.44 | 265.24 | −6.79 |
| Explicit grouping | 271.63 | 256.72 | +14.90 |
| Implicit | 259.88 | 270.11 | −10.23 |

We preserved replay order within each case, including boundaries between rounds, dropped each case's first graph and grouped by the preceding dispatch. Within each stratum, we averaged per-case medians on cases with all four arms. All 60 T2 cases contribute to each row above, but some case/arm strata have a single observation. This is exploratory. Randomized pooled estimates remain primary. The effect may depend on cache history or other factors. For synthetic uniform E256/T8 the small positive mean implicit advantage survives every observed predecessor stratum on both GPUs. [History sensitivity](hardware_history.csv) includes sample coverage.

## Reproduction

Run with Python 3.10+ from the repository root, replacing the example script path as needed. The script has no third-party dependencies. It checks route equality and layer/group across NCU and CUPTI and matches CUPTI input hashes to unprofiled graph cases. It verifies paired trial completeness, recorded correctness gates, dispatch, geometry, and the published CUPTI medians. This rebuilds the five CSVs, leaving source records untouched.

~~~sh
python path/to/reanalyze_hardware.py --repo . --out /tmp/phasemoe-hardware
~~~

Input directories under cross_hardware_validation/results/{h100,l40s} include kernel/raw, kernel/profiles, replicate/raw and replicate/counters. The H100 code evidence is under kernel/instructions. NCU projection identity comes from targets.json and profiler launch order. The logs contain routing IDs but no activation hash for NCU. No new GPU executions were required for this analysis.

