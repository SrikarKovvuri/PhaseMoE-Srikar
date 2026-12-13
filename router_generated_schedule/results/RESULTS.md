# Routed expert block results

## Decision

The production comparator here is the unchanged public vLLM Triton expert operator, with the router included. Model-factory and SGLang measurements are separate. Five-trial wins on independent decode and contiguous prefill inputs follow. Each win requires at least 1.05× in every eligible trial.

| Comparison | Graph event | Graph wall | Eager event | Eager wall |
| --- | --- | --- | --- | --- |
| A/D | decode T3, decode T4, decode T8 | decode T3, decode T4, decode T8 | decode T3, prefill T3, decode T4, prefill T4, decode T8, prefill T8 | decode T3, prefill T3, decode T4, prefill T4, decode T8, prefill T8 |
| C/D | decode T3, decode T4, decode T8 | decode T3 | decode T8 | none |
| P0/P1 | none | none | none | none |
| production/selected | decode T2, decode T3, prefill T3, decode T4, decode T8 | decode T2, decode T3, prefill T3, decode T4, decode T8 | decode T2, decode T3, prefill T3, decode T4, prefill T4, decode T8 | decode T2, decode T3, prefill T3, decode T4, prefill T4, decode T8 |

## Complete block, CUDA Graph GPU events

Each cell gives the median trial speedup. Parentheses give the five-trial range. A dagger marks a failed numerical eligibility check.

| Input | T | A/D | C/D | P0/P1 | Production / selected | Saved µs vs production |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decode | 1 | — | — | — | 0.977 (0.976–0.980)† | -15.36 |
| decode | 2 | — | — | — | 1.086 (1.072–1.107) | +89.60 |
| decode | 3 | 1.092 (1.081–1.102) | 1.061 (1.052–1.066) | — | 1.100 (1.091–1.189) | +65.54 |
| decode | 4 | 1.095 (1.087–1.103) | 1.064 (1.059–1.066) | — | 1.096 (1.088–1.108) | +71.17 |
| decode | 8 | 1.108 (1.089–1.115) | 1.070 (1.060–1.075) | 1.009 (1.003–1.022) | 1.090 (1.073–1.111) | +74.24 |
| prefill | 1 | — | — | — | 0.977 (0.974–0.978)† | -17.41 |
| prefill | 2 | — | — | — | 1.027 (1.009–1.051) | +25.09 |
| prefill | 3 | 1.053 (1.043–1.055) | 1.031 (1.027–1.034) | — | 1.197 (1.155–1.236) | +217.09 |
| prefill | 4 | 1.047 (1.043–1.055) | 1.033 (1.026–1.036) | — | 1.049 (1.041–1.055) | +62.46 |
| prefill | 8 | 1.035 (1.030–1.039) | 1.022 (1.020–1.024) | 1.005 (1.004–1.006) | 1.042 (1.036–1.045) | +76.80 |

## Where the time changed

Each cell gives independently measured µs saved, complete block / producer only, with frozen downstream settings and graph GPU events. Positive numbers favor the second method. Free-native / free-packed measures the downstream reader difference with both producers free.

| Input | T | A/B | A/C | C/D | P0/P1 | Free-native / free-packed µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decode | 1 | — | -25.60 / -25.60 | — | — | — |
| decode | 2 | — | +25.09 / +20.48 | — | — | — |
| decode | 3 | +39.42 / +34.82 | +26.62 / +23.04 | +41.98 / +37.38 | — | — |
| decode | 4 | +45.57 / +36.86 | +27.14 / +24.06 | +43.52 / +41.47 | — | — |
| decode | 8 | +48.13 / +35.84 | +38.40 / +26.11 | +52.74 / +46.08 | +10.24 / +7.68 | -3.07 |
| prefill | 1 | — | -26.11 / -26.62 | — | — | — |
| prefill | 2 | — | +23.55 / +20.48 | — | — | — |
| prefill | 3 | +33.79 / +36.86 | +23.04 / +24.58 | +42.50 / +38.91 | — | — |
| prefill | 4 | +37.89 / +34.82 | +23.04 / +22.53 | +41.98 / +40.45 | — | — |
| prefill | 8 | +39.94 / +38.91 | +29.18 / +26.11 | +43.01 / +40.96 | +9.73 / +5.12 | -0.51 |

## Frozen head-to-head choices

| T | Strongest native on training | Selected alternative on training |
| ---: | --- | --- |
| 1 | tuned/native | tuned/C_parallel |
| 2 | tuned/native | tuned/C_parallel |
| 3 | tuned/native | tuned/D_parallel |
| 4 | tuned/native | tuned/D |
| 8 | tuned/native | tuned/P1_parallel |

## Upper bound with free routing and metadata

A and free-native use the same grouped or direct downstream kernels. At T8, free-packed uses the packed reader. The budget is the median paired value of `A / 1.05 − free` in µs. A negative value misses the target with the producer free.

| Input | T | Native reduction | Budget µs | Packed reduction | Packed budget µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode | 1 | 4.82% | +0.37 | — | — |
| decode | 2 | 7.62% | +28.72 | — | — |
| decode | 3 | 15.31% | +78.21 | — | — |
| decode | 4 | 16.44% | +90.45 | — | — |
| decode | 8 | 16.86% | +88.72 | 13.98% | +83.55 |
| prefill | 1 | 4.77% | +0.02 | — | — |
| prefill | 2 | 6.82% | +23.36 | — | — |
| prefill | 3 | 8.57% | +48.54 | — | — |
| prefill | 4 | 8.13% | +46.20 | — | — |
| prefill | 8 | 6.17% | +29.21 | 6.26% | +27.50 |

## Reading the paired data

1160 held-out arm/state checks ran. 3 failed. 0 checks had a different expert ID or slot order. An ordered-route or selected-weight failure disqualifies that producer at that T. A full-block failure disqualifies its method/configuration at that T across captures.

- prefill T1, group 4, state 1, matched/C: max BF16 logit difference 0.00390625, max selected-weight difference 6.7800283e-06, exact slot order True.
- prefill T1, group 4, state 1, matched/C_parallel: max BF16 logit difference 0.00390625, max selected-weight difference 6.7800283e-06, exact slot order True.
- prefill T1, group 4, state 1, tuned/C: max BF16 logit difference 0.00390625, max selected-weight difference 6.7800283e-06, exact slot order True.

Ratios and signed deltas are computed within randomized rounds. Each trial contributes one median to the reported median across trials. The CSV includes the complete paired trial range and a 95% percentile bootstrap interval obtained by resampling whole trials. With five clusters the 2.5th and 97.5th percentiles equal the smallest and largest trial medians. Positive deltas give µs saved per block.

The head-to-head selection used only two training groups and complete graph GPU events. The selected pair is fixed for both clocks, both execution modes and all held-out inputs. A/D measures the whole router change, C/D adds scheduling to the same projection/top-k, P0/P1 moves the compact writer into that router, and A/B starts from native logits. Per-round producer and full-block results remain separate.

Earlier PhaseMoE scale-4 stress tests recorded eleven failures against the unrounded FP32 oracle across T1/T8, including the historical grouped baseline. The largest absolute difference was 0.0550. [Earlier stress report](../../block_study/REPORT.md)

The CSVs include all measured clocks, modes and matched contrasts, the parallel designs, the native pass-through, free-reader and T2 forced-group controls. The per-trial CSV includes raw median latency for both methods. If the frozen choice fails on held-out inputs, the secondary contrast selects the first still-eligible method in the frozen training ranking, without consulting held-out latency.
