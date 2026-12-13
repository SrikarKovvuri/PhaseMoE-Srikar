# Transferring the earlier public vLLM tiles

Each trial times both uniform occupancies and all four policies together. Each row summarizes five trial medians. Columns give paired M17/M16 ratios and their observed range. Four added tokens preserve the 64-row X, expert and probability prefix. Both ends pay for native schedule preparation, FC1, SwiGLU, FC2, weighting and combination. Route IDs are supplied. The functional shipped default uses the native operator without a configuration override. The model factory owns the router and cannot replay these supplied endpoint IDs.

| Tile policy | M16 event µs | M17 event µs | Event slowdown [range] | Increment µs | Graph wall slowdown [range] |
| --- | ---: | ---: | ---: | ---: | ---: |
| current_fixed | 1,708 | 1,731 | 1.015 [1.011, 1.024] | +26 | 1.018 [0.998, 1.037] |
| default | 1,718 | 1,718 | 1.002 [1.001, 1.003] | +3 | 0.991 [0.985, 1.012] |
| historical_per_shape | 1,711 | 1,727 | 1.011 [1.007, 1.013] | +19 | 1.011 [1.004, 1.023] |
| old_m16 | 1,711 | 1,715 | 1.003 [1.001, 1.007] | +5 | 1.007 [1.005, 1.021] |
| old_m17 | 1,722 | 1,727 | 1.003 [1.000, 1.005] | +5 | 1.005 [0.988, 1.023] |

Historical M16 used tile 16×64×64, group 8 and three stages. Historical M17 used 32×64×32, group 1 and two stages. The historical per-shape row uses the former on M16 and the latter on M17. Current fixed uses 16×64×32, group 1 and two stages at both endpoints. Each override uses four warps.

40 of 40 graph outputs passed the shipped-output and independent FP32 checks. Trials use one stream, four warm-ups and 50 randomized graph event/wall rounds for seeds 5–9. [Raw archive](../raw/endpoint_transfer.json.gz) · [Trial values](transfer_trials.csv)
