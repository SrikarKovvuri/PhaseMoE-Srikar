# Reproducing the T8 router result

Times include the complete BF16 routed block unless labeled producer. Each original or newly captured family has five trials with 50 randomized paired rounds. The extra row at three live tokens verifies the shipped balanced graph policy with four executed tokens.

| Inputs | Layer | Contrast | Graph-event ratio [range] | Saved µs | Graph-wall ratio [range] |
|---|---:|---|---:|---:|---:|
| old_decode | 0 | C/split | 1.062 [1.043, 1.073] | +47.1 | 1.054 [1.050, 1.065] |
| old_decode | 0 | split/D | 1.006 [1.005, 1.007] | +6.7 | 1.010 [0.986, 1.022] |
| old_decode | 0 | C/D | 1.072 [1.066, 1.074] | +55.3 | 1.063 [1.043, 1.084] |
| old_decode | 0 | switch/D | 1.105 [1.092, 1.106] | +71.7 | 1.082 [1.077, 1.101] |
| old_decode | 0 | functional_tuned/switch | 1.008 [0.995, 1.014] | +8.0 | 1.009 [0.999, 1.021] |
| old_decode | 0 | five/D | 1.098 [1.092, 1.106] | +76.5 | 1.094 [1.068, 1.101] |
| old_decode | 0 | five/packed | 1.087 [1.084, 1.108] | +76.3 | 1.083 [1.071, 1.096] |
| old_mixed_decode | 0 | C/split | 1.026 [1.021, 1.032] | +38.0 | 1.028 [1.020, 1.041] |
| old_mixed_decode | 0 | split/D | 1.000 [0.996, 1.004] | +0.2 | 1.002 [0.995, 1.008] |
| old_mixed_decode | 0 | C/D | 1.028 [1.024, 1.031] | +39.7 | 1.030 [1.025, 1.032] |
| old_mixed_decode | 0 | switch/D | 1.042 [1.038, 1.047] | +59.1 | 1.043 [1.035, 1.051] |
| old_mixed_decode | 0 | functional_tuned/switch | 0.999 [0.998, 1.001] | -2.2 | 1.000 [0.994, 1.001] |
| old_mixed_decode | 0 | five/D | 1.042 [1.041, 1.046] | +60.1 | 1.043 [1.037, 1.047] |
| old_mixed_decode | 0 | five/packed | 1.048 [1.046, 1.053] | +74.9 | 1.044 [1.040, 1.051] |

C uses vLLM’s general native assignment. Split runs the same fused projection and selection as D, writes the IDs to global memory, then runs a standalone CTA using D’s specialized writer. D builds the schedule in the selection CTA. Both use four warps. The standalone writer reloads eight ordered IDs per token and reconstructs its token/expert matrix; its eight logical token rows compare with 16 masked rows in D. The split/D contrast includes that materialization and launch. Both call the same final four expert kernels.

For each trial, five means the fastest complete unchanged control relative to the candidate. The packed arm uses the earlier frozen tile for P1_parallel. A dagger indicates a numerical failure. The original b656d8f C/D graph-event ratios were 1.070× on original decode and 1.031× on remixed decode.

The CSVs include producer-only effects, every trial, both clocks and both modes. The raw archives also hold exact slot and probability checks, traces, launch orders, and full timing samples.
