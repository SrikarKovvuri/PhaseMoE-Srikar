# T8 replay across depths on vLLM 0.35.0

The earlier multi-layer captures gave the standalone builder a 36.7–41.2 µs advantage over general alignment in the complete routed block. With the same release, inputs and ordered schedules, phase 1 measured 1.8–7.1 µs across the same six cells. The additional gain from integration ranged from 0.0 to 3.7 µs. In both runs, zero of six cells cleared 1.05× in every held-out group against the strongest unchanged control.

| Phase | Layer | Original builder savings | Replayed builder savings | Replayed fusion increment | Original complete speedup | Replayed complete speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode | 0 | 41.2 µs | 5.3 µs | 2.6 µs | 1.040× | 1.006× |
| Decode | 8 | 37.1 µs | 6.3 µs | 3.7 µs | 1.032× | 1.005× |
| Decode | 15 | 38.8 µs | 7.1 µs | 0.0 µs | 1.031× | 1.005× |
| Prefill | 0 | 38.6 µs | 6.2 µs | 2.3 µs | 1.032× | 1.004× |
| Prefill | 8 | 39.3 µs | 6.2 µs | 0.6 µs | 1.038× | 1.008× |
| Prefill | 15 | 36.7 µs | 1.8 µs | 3.1 µs | 1.037× | 1.007× |

The builder and integrated schedule use the identical custom projection and top-k selection. Builder savings compare the native general alignment with a separate specialized writer (C/split). The fusion increment compares that writer with emission during selection (split/D). Complete speedup compares D to the strongest of five unchanged native controls per group. Each entry summarizes five held-out groups, each with 50 randomized paired rounds. All 30 pairs of activation fingerprints, ordered assignments, probabilities, metadata and frozen tiles matched the original archive. [All paired contrasts and ranges](t8_cells.csv) · [Group-level eager and CUDA Graph timings](t8_trials.csv) · [Independent rerun](../../results/raw/t8_prior_v035.json.gz) · [Prior release archive](../../../retest_vllm/baseline/raw/new.json.gz).

This control establishes that the historical magnitude can shrink on exactly the same release. The whole-run median reported SM/memory clocks were 210/405 MHz in the earlier archive and 2,550/8,001 MHz in the replay, across 326 and 152 polls respectively. Telemetry includes initialization and idle time. The two runs do not isolate a particular clock, power, cache or software mechanism. The original high-overlap first-layer cases have their own [separate replay](README.md). [Original sensor log](../../../retest_vllm/baseline/raw/new.json.telemetry.csv) · [Phase 1 sensor log](../../results/raw/t8_prior_v035.json.telemetry.csv).

## Shared layer-zero inputs across vLLM builds

| Tokens | Capture | Shipped v0.35.0 model | Shipped pinned-main model |
| ---: | --- | ---: | ---: |
| 2 | Original decode | 781.7 µs | 1,105.1 µs |
| 2 | Original prefill | 844.9 µs | 1,374.2 µs |
| 2 | Prior multi-layer capture, decode | 866.1 µs | 1,399.2 µs |
| 8 | Original decode | 988.4 µs | 517.6 µs |
| 8 | Remixed original decode | 2,426.1 µs | 1,744.0 µs |
| 8 | Prior multi-layer capture, decode | 1,513.7 µs | 2,743.3 µs |

These are equal-weight means of the five within-group graph-event medians for the unchanged default model factory in each release. Both generations selected the same ordered expert IDs. The T8 archives also allow direct matching of both state fingerprints. Each release ran in a separate process and session on this clock-varying laptop. These absolute times describe the runs and cannot establish a performance change caused by upgrading the software. Within-run candidate/control speedups provide the controlled optimization comparisons. [Both modes and clocks per group](matched_release_trials.csv) · [Comparison script](compare.py) · [Commands](../../REPRODUCE.md#reproduce-the-prior-release).
