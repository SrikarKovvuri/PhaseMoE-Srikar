# Paired accelerator results

Each speedup divides the baseline latency by the candidate latency in the same round. Tables show the median of five trial medians and their range. The 1.05× criterion requires every eligible trial to reach that threshold for the given mode and clock.

## Controlled expert execution

With 16 boundary crossings, the controlled comparison is fixed / short. The 64 tokens supply 512 assignments over 32 experts and 48 M16 tiles. These five trials use routing-label permutations of a synthetic layout.

| Region | Graph event ratio [range] | Median µs saved |
| --- | ---: | ---: |
| fc1 | 0.972 [0.936, 1.095] | -33.5 |
| fc2 | 1.006 [0.987, 1.129] | +3.4 |
| block | 0.983 [0.954, 1.112] | -30.0 |

### Uniform M16 to M17

Each randomized round includes adjacent occupancies at 32 active experts. The M17 batch appends four tokens to M16. Native row height stays at 16. The ratio gives time at M17 divided by time at M16.

| Routine | FC1 slowdown | FC2 slowdown | Expert-block slowdown |
| --- | ---: | ---: | ---: |
| stock | 1.010 [1.007, 1.024] | 1.014 [1.008, 1.026] | 1.016 [1.003, 1.025] |
| fixed | 1.014 [1.005, 1.023] | 1.023 [1.007, 1.029] | 1.016 [1.012, 1.025] |
| dispatch | 1.009 [1.001, 1.027] | 1.020 [1.011, 1.033] | 1.015 [1.011, 1.017] |
| short | 1.154 [1.142, 1.158] | 1.018 [0.999, 1.022] | 1.116 [1.104, 1.120] |

## Compiled kernel resources

Resources are for the profiled 48-row-tile M16 cliff input. Resident warps are the CUDA driver's limit per SM for this binary and launched block size.

| Kernel | Registers / thread | Shared bytes / CTA | Static SASS instructions | Max resident warps / SM |
| --- | ---: | ---: | ---: | ---: |
| dispatch/fc1 | 55 | 10240 | 708 | 36 |
| dispatch/fc2 | 56 | 10240 | 748 | 36 |
| fixed/fc1 | 56 | 5120 | 466 | 36 |
| fixed/fc2 | 56 | 5120 | 490 | 36 |
| short/fc1 | 50 | 5120 | 650 | 36 |
| short/fc2 | 52 | 5120 | 682 | 36 |
| stock/fc1 | 56 | 5120 | 482 | 36 |
| stock/fc2 | 56 | 5120 | 514 | 36 |

The serving policy's configured CUDA Graph sizes were [1, 2, 4, 8, 16]. T64 graphs below are exact-shape isolated replays; the eager measurements retain the shipped dispatch.

## Full routed block

Each T8 input begins at the trained router. X is the short routine or frozen worker pool for this experiment. The four matched cells use identical tiles and output layout. Stock and unchanged model-factory production comparisons use independently frozen complete configurations. A T=64 row has no F0 or FX because the previous fused router supports at most eight tokens. Its strongest native control is selected among shipped and tuned public and model-factory arms.

| Input and layer | N0/NX graph event | F0/FX graph event | Strongest native / candidate event [range] | µs saved | Event target | Graph wall [range] | Wall target |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| decode L0 | 0.985 [0.967, 0.995] | 0.979 [0.962, 0.997] | 0.990 [0.977, 1.000] | -15.3 | miss | 0.988 [0.976, 1.004] | miss |
| decode L8 | 0.965 [0.958, 0.984] | 0.966 [0.952, 0.984] | 0.974 [0.959, 0.985] | -50.2 | miss | 0.971 [0.955, 0.973] | miss |
| decode L15 | 0.969 [0.945, 0.982] | 0.962 [0.946, 0.980] | 0.976 [0.943, 0.988] | -46.9 | miss | 0.968 [0.953, 0.990] | miss |
| old_decode L0 | 1.010 [0.998, 1.016] | 1.000 [0.988, 1.011] | 1.014 [1.008, 1.020] | +7.6 | miss | 1.009 [0.995, 1.025] | miss |
| old_mixed_decode L0 | 0.991 [0.988, 1.003] | 0.993 [0.990, 1.004] | 1.007 [0.991, 1.012] | +9.0 | miss | 1.002 [0.993, 1.012] | miss |
| old_prefill L0 | 0.977 [0.972, 0.989] | 0.978 [0.974, 0.988] | 0.985 [0.970, 0.995] | -31.5 | miss | 0.983 [0.973, 0.987] | miss |
| prefill L0 | 0.975 [0.968, 0.982] | 0.970 [0.967, 0.979] | 0.979 [0.966, 0.984] | -39.4 | miss | 0.976 [0.958, 0.996] | miss |
| prefill L8 | 0.972 [0.961, 0.994] | 0.974 [0.960, 0.990] | 0.983 [0.967, 1.000] | -30.2 | miss | 0.978 [0.951, 0.994] | miss |
| prefill L15 | 0.989 [0.953, 0.994] | 0.987 [0.950, 0.995] | 0.987 [0.969, 1.003] | -19.0 | miss | 0.987 [0.969, 1.014] | miss |
| prefill64 L0 | 0.999 [0.997, 0.999] | — | 0.998 [0.991, 0.999] | -5.1 | miss | 0.994 [0.989, 1.003] | miss |
| prefill64 L8 | 0.998 [0.994, 1.003] | — | 0.994 [0.985, 0.995] | -19.3 | miss | 0.993 [0.985, 0.994] | miss |
| prefill64 L15 | 0.998 [0.992, 1.001] | — | 0.997 [0.995, 0.998] | -8.9 | miss | 0.995 [0.986, 1.000] | miss |

## Router interaction at T8

These graph-event comparisons use the matched tiles. Each interaction gives the extra microseconds saved by X when the fused router supplies the schedule. Positive values favor adding X after the router change.

| Input and layer | N0/F0 | NX/FX | X savings with native, µs | X savings with fused, µs | Interaction, µs [range] | Best correct prior router / tuned FX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decode L0 | 1.008 [1.006, 1.015] | 1.008 [1.003, 1.010] | -23.9 | -33.1 | -0.8 [-3.4, +3.7] | 0.984 [0.965, 0.994] |
| decode L8 | 1.008 [1.002, 1.010] | 1.009 [0.993, 1.015] | -64.1 | -70.7 | -15.0 [-27.2, +15.7] | 0.966 [0.953, 0.977] |
| decode L15 | 1.006 [1.000, 1.011] | 1.007 [0.999, 1.014] | -71.1 | -85.0 | -8.8 [-23.8, +9.9] | 0.963 [0.936, 0.975] |
| old_decode L0 | 1.036 [1.021, 1.075] | 1.032 [1.023, 1.037] | +5.3 | +0.1 | -7.8 [-15.4, +8.7] | 0.995 [0.993, 1.005] |
| old_mixed_decode L0 | 1.010 [0.997, 1.012] | 1.015 [1.009, 1.019] | -12.1 | -9.3 | +11.9 [-16.2, +33.1] | 0.997 [0.978, 1.003] |
| old_prefill L0 | 1.011 [1.003, 1.011] | 1.008 [1.004, 1.011] | -42.9 | -41.6 | -5.6 [-21.2, +5.2] | 0.978 [0.966, 0.991] |
| prefill L0 | 1.007 [1.003, 1.009] | 1.005 [1.000, 1.006] | -46.2 | -55.2 | -4.0 [-30.1, +7.2] | 0.972 [0.962, 0.980] |
| prefill L8 | 1.005 [0.996, 1.011] | 1.008 [1.004, 1.008] | -48.8 | -46.0 | -2.7 [-4.4, +24.1] | 0.980 [0.959, 0.990] |
| prefill L15 | 1.009 [1.003, 1.012] | 1.008 [1.003, 1.019] | -15.5 | -21.7 | +12.0 [-24.5, +32.0] | 0.983 [0.962, 0.997] |

Across T8 and T64, 2,190 of 2,190 routed arm/state checks passed. The changed-input numeric records include the original gates, BF16 bitwise outcomes and precise failure scope. [Numerical checks](numerics.csv)

The routed-trials CSV records the five individual ratios, absolute latencies and signed microseconds. The interactions CSV contains the within-round difference of the two X savings. The fixed-mix CSV uses summed per-cell median latencies on the new T8 decode and prefill layer/group mix. The GPU event encloses the complete operator. The wall interval ends after synchronization. The diagnostic archive includes compiled PTX and SASS. Dynamic hardware counter data were unavailable.

[Controlled timings](diagnostic.csv) · [Native comparisons](routed_trials.csv) · [Differences in savings](interactions.csv) · [Fixed mix](fixed_mix.csv) · [Real routing distributions](real_occupancy.csv)
