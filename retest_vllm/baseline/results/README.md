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
| decode | 0 | C/split | 1.025 [1.020, 1.032] | +41.2 | 1.024 [1.022, 1.042] |
| decode | 0 | split/D | 1.003 [0.999, 1.005] | +5.1 | 1.000 [0.991, 1.004] |
| decode | 0 | C/D | 1.030 [1.023, 1.032] | +47.7 | 1.025 [1.022, 1.031] |
| decode | 0 | switch/D | 1.040 [1.034, 1.047] | +65.8 | 1.041 [1.034, 1.044] |
| decode | 0 | functional_tuned/switch | 1.002 [0.999, 1.002] | +2.3 | 1.004 [0.995, 1.005] |
| decode | 0 | five/D | 1.040 [1.034, 1.044] | +63.8 | 1.034 [1.032, 1.041] |
| decode | 0 | five/packed | 1.045 [1.042, 1.048] | +74.0 | 1.039 [1.031, 1.042] |
| prefill | 0 | C/split | 1.020 [1.018, 1.024] | +38.6 | 1.021 [1.012, 1.028] |
| prefill | 0 | split/D | 1.001 [0.999, 1.005] | +1.2 | 0.998 [0.994, 1.006] |
| prefill | 0 | C/D | 1.022 [1.016, 1.023] | +39.8 | 1.019 [1.011, 1.024] |
| prefill | 0 | switch/D | 1.035 [1.030, 1.036] | +62.2 | 1.034 [1.024, 1.037] |
| prefill | 0 | functional_tuned/switch | 1.002 [0.995, 1.004] | +4.1 | 0.999 [0.996, 1.012] |
| prefill | 0 | five/D | 1.032 [1.029, 1.035] | +61.4 | 1.028 [1.019, 1.033] |
| prefill | 0 | five/packed | 1.038 [1.035, 1.040] | +71.6 | 1.034 [1.029, 1.039] |
| decode | 8 | C/split | 1.019 [1.015, 1.024] | +37.1 | 1.017 [1.013, 1.025] |
| decode | 8 | split/D | 1.002 [1.001, 1.003] | +4.0 | 1.003 [0.995, 1.008] |
| decode | 8 | C/D | 1.022 [1.016, 1.024] | +40.1 | 1.018 [1.015, 1.029] |
| decode | 8 | switch/D | 1.034 [1.029, 1.041] | +63.5 | 1.031 [1.027, 1.040] |
| decode | 8 | functional_tuned/switch | 1.000 [0.997, 1.007] | +0.8 | 0.999 [0.994, 1.006] |
| decode | 8 | five/D | 1.032 [1.029, 1.037] | +61.4 | 1.029 [1.027, 1.036] |
| decode | 8 | five/packed | 1.038 [1.033, 1.049] | +78.2 | 1.032 [1.025, 1.038] |
| prefill | 8 | C/split | 1.023 [1.019, 1.024] | +39.3 | 1.021 [1.014, 1.023] |
| prefill | 8 | split/D | 1.002 [1.002, 1.004] | +4.5 | 1.003 [1.000, 1.006] |
| prefill | 8 | C/D | 1.025 [1.022, 1.029] | +42.4 | 1.029 [1.018, 1.034] |
| prefill | 8 | switch/D | 1.040 [1.035, 1.045] | +71.7 | 1.040 [1.036, 1.048] |
| prefill | 8 | functional_tuned/switch | 1.000 [0.996, 1.003] | -0.1 | 1.003 [0.993, 1.009] |
| prefill | 8 | five/D | 1.038 [1.032, 1.043] | +64.3 | 1.034 [1.031, 1.038] |
| prefill | 8 | five/packed | 1.044 [1.036, 1.048] | +76.3 | 1.039 [1.027, 1.042] |
| decode | 15 | C/split | 1.019 [1.016, 1.028] | +38.8 | 1.017 [1.012, 1.025] |
| decode | 15 | split/D | 1.001 [0.997, 1.006] | +1.6 | 0.999 [0.994, 1.006] |
| decode | 15 | C/D | 1.022 [1.016, 1.024] | +40.1 | 1.017 [1.015, 1.026] |
| decode | 15 | switch/D | 1.033 [1.026, 1.039] | +68.2 | 1.032 [1.021, 1.034] |
| decode | 15 | functional_tuned/switch | 0.997 [0.996, 1.001] | -5.9 | 0.999 [0.995, 1.002] |
| decode | 15 | five/D | 1.031 [1.028, 1.034] | +63.1 | 1.025 [1.020, 1.029] |
| decode | 15 | five/packed | 1.036 [1.032, 1.039] | +71.7 | 1.034 [1.022, 1.038] |
| prefill | 15 | C/split | 1.022 [1.014, 1.030] | +36.7 | 1.022 [1.015, 1.031] |
| prefill | 15 | split/D | 1.003 [0.998, 1.009] | +3.7 | 1.004 [0.998, 1.010] |
| prefill | 15 | C/D | 1.028 [1.021, 1.030] | +41.3 | 1.026 [1.020, 1.034] |
| prefill | 15 | switch/D | 1.041 [1.033, 1.050] | +63.3 | 1.039 [1.034, 1.049] |
| prefill | 15 | functional_tuned/switch | 1.000 [0.992, 1.007] | +0.6 | 1.002 [0.993, 1.004] |
| prefill | 15 | five/D | 1.037 [1.028, 1.048] | +60.4 | 1.038 [1.034, 1.048] |
| prefill | 15 | five/packed | 1.042 [1.038, 1.049] | +76.6 | 1.033 [1.026, 1.048] |

C uses vLLM’s general native assignment. Split runs the same fused projection and selection as D, writes the IDs to global memory, then runs a standalone CTA using D’s specialized writer. D builds the schedule in the selection CTA. Both use four warps. The standalone writer reloads eight ordered IDs per token and reconstructs its token/expert matrix; its eight logical token rows compare with 16 masked rows in D. The split/D contrast includes that materialization and launch. Both call the same final four expert kernels.

For each trial, five means the fastest complete unchanged control relative to the candidate. The packed arm uses the earlier frozen tile for P1_parallel. A dagger indicates a numerical failure. The original b656d8f C/D graph-event ratios were 1.070× on original decode and 1.031× on remixed decode.

The CSVs include producer-only effects, every trial, both clocks and both modes. The raw archives also hold exact slot and probability checks, traces, launch orders, and full timing samples.
