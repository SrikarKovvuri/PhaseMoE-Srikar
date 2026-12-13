# Paired accelerator results

Each speedup divides the baseline latency by the candidate latency in the same round. Tables show the median of five trial medians and their range. The 1.05× criterion requires every eligible trial to reach that threshold for the given mode and clock.

## Controlled expert execution

With 16 boundary crossings, the controlled comparison is static / row. The 64 tokens supply 512 assignments over 32 experts and 48 M16 tiles. These five trials use routing-label permutations of a synthetic layout.

| Region | Graph event ratio [range] | Median µs saved |
| --- | ---: | ---: |
| fc2 | 1.002 [0.979, 1.006] | +1.3 |
| block | 0.999 [0.994, 1.005] | -2.4 |

Development selected 96 workers, then row tile order.

## Compiled kernel resources

Resources are for the profiled 48-row-tile M16 cliff input. Resident warps are the CUDA driver's limit per SM for this binary and launched block size.

| Kernel | Registers / thread | Shared bytes / CTA | Static SASS instructions | Max resident warps / SM |
| --- | ---: | ---: | ---: | ---: |
| column/fc2 | 76 | 5120 | 423 | 24 |
| row/fc2 | 72 | 5120 | 447 | 28 |
| static/fc2 | 56 | 5120 | 349 | 36 |
| static_col/fc2 | 56 | 5120 | 466 | 36 |
| stock/fc1 | 56 | 5120 | 482 | 36 |
| stock/fc2 | 56 | 5120 | 514 | 36 |

The serving policy's configured CUDA Graph sizes were [1, 2, 4, 8, 16]. T64 graphs below are exact-shape isolated replays; the eager measurements retain the shipped dispatch.

## Full routed block

Each T8 input begins at the trained router. X is the short routine or frozen worker pool for this experiment. The four matched cells use identical tiles and output layout. Stock and unchanged model-factory production comparisons use independently frozen complete configurations. A T=64 row has no F0 or FX because the previous fused router supports at most eight tokens. Its strongest native control is selected among shipped and tuned public and model-factory arms.

| Input and layer | N0/NX graph event | F0/FX graph event | Strongest native / candidate event [range] | µs saved | Event target | Graph wall [range] | Wall target |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| decode L0 | 0.994 [0.991, 1.003] | 1.000 [0.994, 1.000] | 1.006 [1.001, 1.007] | +7.8 | miss | 1.002 [1.000, 1.003] | miss |
| decode L8 | 1.005 [0.992, 1.007] | 0.997 [0.996, 1.001] | 0.999 [0.997, 1.006] | -1.7 | miss | 0.998 [0.990, 1.005] | miss |
| decode L15 | 0.995 [0.993, 1.001] | 0.997 [0.990, 1.000] | 1.006 [1.002, 1.009] | +12.6 | miss | 1.007 [0.990, 1.015] | miss |
| old_decode L0 | 0.994 [0.973, 0.997] | 0.998 [0.979, 1.023] | 1.017 [1.003, 1.024] | +9.3 | miss | 1.015 [1.002, 1.031] | miss |
| old_mixed_decode L0 | 0.994 [0.990, 0.998] | 0.996 [0.994, 1.000] | 1.008 [1.003, 1.009] | +10.0 | miss | 0.994 [0.985, 1.005] | miss |
| old_prefill L0 | 0.998 [0.991, 1.001] | 0.998 [0.988, 1.000] | 1.007 [1.000, 1.008] | +11.9 | miss | 1.001 [0.996, 1.014] | miss |
| prefill L0 | 0.998 [0.995, 1.005] | 1.000 [0.997, 1.002] | 1.006 [1.002, 1.009] | +10.7 | miss | 0.999 [0.995, 1.001] | miss |
| prefill L8 | 0.999 [0.981, 1.006] | 1.003 [0.995, 1.007] | 1.005 [0.997, 1.008] | +8.7 | miss | 1.000 [0.989, 1.009] | miss |
| prefill L15 | 0.998 [0.990, 1.006] | 0.996 [0.988, 1.005] | 1.009 [1.005, 1.011] | +12.8 | miss | 1.005 [0.987, 1.010] | miss |
| prefill64 L0 | 1.000 [0.997, 1.001] | — | 0.999 [0.992, 1.002] | -3.5 | miss | 0.993 [0.984, 1.010] | miss |
| prefill64 L8 | 0.996 [0.995, 0.999] | — | 0.998 [0.995, 1.003] | -7.5 | miss | 1.001 [0.988, 1.005] | miss |
| prefill64 L15 | 0.997 [0.995, 0.998] | — | 1.000 [0.996, 1.000] | -1.6 | miss | 0.996 [0.994, 0.999] | miss |

## Router interaction at T8

These graph-event comparisons use the matched tiles. Each interaction gives the extra microseconds saved by X when the fused router supplies the schedule. Positive values favor adding X after the router change.

| Input and layer | N0/F0 | NX/FX | X savings with native, µs | X savings with fused, µs | Interaction, µs [range] | Best correct prior router / tuned FX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decode L0 | 1.013 [1.004, 1.016] | 1.010 [1.007, 1.013] | -8.7 | -0.6 | +2.7 [-20.4, +11.4] | 0.997 [0.992, 0.999] |
| decode L8 | 1.010 [1.007, 1.015] | 1.008 [0.997, 1.020] | +9.0 | -4.6 | -10.9 [-20.8, +20.1] | 0.991 [0.989, 1.000] |
| decode L15 | 1.009 [0.997, 1.019] | 1.006 [1.002, 1.015] | -7.9 | -5.7 | +2.8 [-5.9, +15.2] | 0.999 [0.997, 1.002] |
| old_decode L0 | 1.025 [1.010, 1.031] | 1.021 [1.018, 1.031] | -3.1 | -1.3 | +5.8 [-5.3, +10.5] | 0.992 [0.973, 1.002] |
| old_mixed_decode L0 | 1.006 [1.002, 1.012] | 1.011 [1.001, 1.013] | -8.1 | -5.0 | -3.3 [-21.5, +14.8] | 0.997 [0.992, 1.002] |
| old_prefill L0 | 1.005 [0.997, 1.007] | 1.003 [0.992, 1.012] | -5.0 | -3.6 | +5.7 [-21.8, +29.1] | 0.998 [0.992, 1.000] |
| prefill L0 | 1.005 [1.002, 1.011] | 1.009 [1.005, 1.009] | -4.2 | -0.6 | +1.9 [-13.9, +9.0] | 0.997 [0.995, 0.998] |
| prefill L8 | 1.007 [0.993, 1.010] | 1.007 [1.002, 1.011] | -1.8 | +4.9 | -5.1 [-18.2, +56.9] | 0.997 [0.990, 1.000] |
| prefill L15 | 1.010 [1.007, 1.024] | 1.009 [1.005, 1.014] | -2.6 | -6.6 | -6.2 [-13.0, +12.4] | 0.999 [0.995, 1.007] |

Across T8 and T64, 2,010 of 2,010 routed arm/state checks passed. The changed-input numeric records include the original gates, BF16 bitwise outcomes and precise failure scope. [Numerical checks](numerics.csv)

The routed-trials CSV records the five individual ratios, absolute latencies and signed microseconds. The interactions CSV contains the within-round difference of the two X savings. The fixed-mix CSV uses summed per-cell median latencies on the new T8 decode and prefill layer/group mix. The GPU event encloses the complete operator. The wall interval ends after synchronization. The diagnostic archive includes compiled PTX and SASS. Dynamic hardware counter data were unavailable.

[Controlled timings](diagnostic.csv) · [Native comparisons](routed_trials.csv) · [Differences in savings](interactions.csv) · [Fixed mix](fixed_mix.csv) · [Real routing distributions](real_occupancy.csv)
