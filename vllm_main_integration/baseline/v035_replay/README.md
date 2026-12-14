# Reproducing the T8 router result

Times include the complete BF16 routed block unless labeled producer. Each original or newly captured family has five trials with 50 randomized paired rounds. The extra row at three live tokens verifies the shipped balanced graph policy with four executed tokens.

| Inputs | Layer | Contrast | Graph-event ratio [range] | Saved µs | Graph-wall ratio [range] |
|---|---:|---|---:|---:|---:|
| old_decode | 0 | C/split | 1.050 [1.042, 1.070] | +40.3 | 1.048 [1.037, 1.069] |
| old_decode | 0 | split/D | 1.000 [0.994, 1.007] | +0.2 | 1.004 [0.995, 1.009] |
| old_decode | 0 | C/D | 1.054 [1.042, 1.076] | +46.3 | 1.043 [1.031, 1.082] |
| old_decode | 0 | switch/D | 1.090 [1.074, 1.107] | +63.3 | 1.078 [1.066, 1.102] |
| old_decode | 0 | functional_tuned/switch | 1.003 [0.998, 1.015] | +2.7 | 1.006 [1.002, 1.028] |
| old_decode | 0 | five/D | 1.090 [1.073, 1.099] | +63.0 | 1.075 [1.065, 1.099] |
| old_decode | 0 | five/packed | 1.101 [1.068, 1.109] | +64.1 | 1.092 [1.064, 1.111] |
| old_mixed_decode | 0 | C/split | 1.024 [1.022, 1.027] | +34.2 | 1.024 [1.013, 1.029] |
| old_mixed_decode | 0 | split/D | 1.004 [1.002, 1.007] | +5.6 | 1.009 [0.999, 1.012] |
| old_mixed_decode | 0 | C/D | 1.030 [1.028, 1.033] | +42.2 | 1.029 [1.023, 1.039] |
| old_mixed_decode | 0 | switch/D | 1.046 [1.041, 1.056] | +65.5 | 1.044 [1.038, 1.056] |
| old_mixed_decode | 0 | functional_tuned/switch | 0.997 [0.993, 1.003] | -4.6 | 0.998 [0.990, 1.005] |
| old_mixed_decode | 0 | five/D | 1.046 [1.044, 1.047] | +65.1 | 1.042 [1.038, 1.042] |
| old_mixed_decode | 0 | five/packed | 1.051 [1.043, 1.056] | +70.8 | 1.045 [1.035, 1.051] |

C uses vLLM’s general native assignment. Split runs the same fused projection and selection as D, writes the IDs to global memory, then runs a standalone CTA using D’s specialized writer. D builds the schedule in the selection CTA. Both use four warps. The standalone writer reloads eight ordered IDs per token and reconstructs its token/expert matrix; its eight logical token rows compare with 16 masked rows in D. The split/D contrast includes that materialization and launch. Both call the same final four expert kernels.

For each trial, five means the fastest complete unchanged control relative to the candidate. The packed arm uses the earlier frozen tile for P1_parallel. A dagger indicates a numerical failure. The original b656d8f C/D graph-event ratios were 1.070× on original decode and 1.031× on remixed decode.

The CSVs include producer-only effects, every trial, both clocks and both modes. The raw archives also hold exact slot and probability checks, traces, launch orders, and full timing samples.
