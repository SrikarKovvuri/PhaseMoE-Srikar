# Metadata construction, launch bounds and independent FC2 work

Times span real top-8 BF16 OLMoE inputs to combined expert output. Positive µs favor the candidate. The tables use CUDA Graph GPU events. See the CSVs for synchronized wall results and all four clock/mode combinations.

| Input / layer | Native prep → standalone specialized | Serial → two streams, native | Serial → two streams, fused | Exact-grid oracle, native |
|---|---:|---:|---:|---:|
| decode/L0 | 1.022× [1.016, 1.032], +36.4 | 1.013× [1.005, 1.018], +27.1 | 1.008× [1.004, 1.015], +14.3 | 1.003× [0.997, 1.006], +4.1 |
| decode/L15 | 1.022× [1.014, 1.031], +50.3 | 1.012× [1.009, 1.021], +26.4 | 1.011× [1.003, 1.020], +20.2 | 1.003× [0.999, 1.011], +5.7 |
| decode/L8 | 1.024× [1.022, 1.028], +50.9 | 1.014× [1.002, 1.026], +27.3 | 1.016× [0.995, 1.033], +30.0 | 1.004× [0.997, 1.009], +9.2 |
| old_decode/L0 | 1.014× [1.010, 1.061], +6.1 | 1.002× [0.994, 1.009], +1.0 | 0.998× [0.992, 1.011], -1.0 | 0.998× [0.992, 1.005], -1.0 |
| old_mixed_decode/L0 | 1.027× [1.020, 1.030], +39.6 | 1.022× [1.012, 1.026], +34.1 | 1.022× [1.014, 1.027], +31.3 | 1.002× [0.999, 1.004], +2.7 |
| old_prefill/L0 | 1.023× [1.017, 1.028], +45.0 | 1.017× [1.007, 1.019], +32.3 | 1.014× [1.009, 1.019], +32.2 | 1.004× [0.994, 1.007], +8.2 |
| prefill/L0 | 1.005× [1.003, 1.019], +8.7 | 1.002× [1.001, 1.016], +3.1 | 1.001× [1.000, 1.022], +1.5 | 1.000× [0.999, 1.008], +0.0 |
| prefill/L15 | 1.025× [1.016, 1.031], +40.9 | 1.018× [1.011, 1.028], +33.6 | 1.016× [1.009, 1.041], +30.4 | 0.995× [0.991, 1.009], -10.3 |
| prefill/L8 | 1.023× [1.014, 1.036], +42.2 | 1.006× [0.994, 1.022], +10.4 | 1.020× [1.002, 1.026], +40.2 | 1.000× [0.994, 1.007], -0.9 |

| Input / layer | Full native: unsplit → parallel split | Full fused: unsplit → parallel split | Difference of these savings, µs | Fastest of five native / tuned fused parallel | Best eligible prior router / tuned fused parallel |
|---|---:|---:|---:|---:|---:|
| decode/L0 | 0.987× [0.982, 0.992], -21.0 | 0.988× [0.984, 0.992], -17.4 | +3.1 | 1.013× [0.998, 1.023], +21.0 | 0.970× [0.959, 0.976], -52.7 |
| decode/L15 | 0.992× [0.980, 0.996], -20.5 | 0.988× [0.983, 0.991], -27.8 | +7.9 | 1.007× [1.000, 1.016], +15.2 | 0.977× [0.959, 0.984], -52.6 |
| decode/L8 | 0.987× [0.979, 1.017], -25.6 | 0.988× [0.982, 0.996], -23.8 | +11.2 | 1.006× [1.002, 1.020], +11.7 | 0.969× [0.959, 0.983], -61.9 |
| old_decode/L0 | 0.979× [0.953, 0.994], -10.8 | 0.977× [0.953, 0.989], -10.2 | -2.0 | 1.013× [1.002, 1.104], +7.2 | 0.984× [0.979, 1.009], -9.2 |
| old_mixed_decode/L0 | 0.984× [0.979, 0.995], -25.4 | 0.985× [0.983, 0.991], -20.8 | +4.4 | 1.012× [1.010, 1.026], +17.1 | 0.964× [0.964, 0.975], -51.2 |
| old_prefill/L0 | 0.988× [0.983, 0.996], -22.2 | 0.989× [0.980, 0.991], -21.1 | -7.1 | 1.008× [0.987, 1.014], +17.2 | 0.965× [0.959, 0.981], -74.3 |
| prefill/L0 | 0.997× [0.995, 1.000], -5.6 | 0.997× [0.996, 1.004], -4.6 | -1.0 | 1.004× [0.996, 1.012], +7.2 | 0.996× [0.984, 0.999], -7.2 |
| prefill/L15 | 0.986× [0.972, 0.991], -24.1 | 0.989× [0.974, 0.994], -20.4 | +6.1 | 1.002× [0.992, 1.023], +3.4 | 0.959× [0.936, 0.988], -62.5 |
| prefill/L8 | 0.983× [0.979, 0.987], -36.5 | 0.993× [0.982, 0.996], -13.9 | +16.0 | 1.005× [0.993, 1.021], +9.2 | 0.958× [0.947, 0.978], -75.7 |

## Interpretation

Across the fixed mix of 30 new phase/layer/groups, standalone preparation sped up its isolated stage 1.956× and the complete native call 1.024×. Concurrent FC2 improved on the same serial split 1.009×, while splitting versus the original FC2 yielded 0.988× with native routing and 0.988× after fusion. Tuned fused overlap achieved 1.009× against the strongest eligible native and 0.973× against the prior router path. These ratios are computed from sums of complete-call median latencies.

- Specialized standalone preparation on full native calls: crossed 1.05× in every graph-event and graph-wall trial on none of the tested workload/layer combinations.
- Overlap versus serial, fixed native router: crossed 1.05× in every graph-event and graph-wall trial on none of the tested workload/layer combinations.
- Splitting and overlapping versus the original FC2, fixed fused router: crossed 1.05× in every graph-event and graph-wall trial on none of the tested workload/layer combinations.
- Tuned fused overlap versus every eligible native control: crossed 1.05× in every graph-event and graph-wall trial on none of the tested workload/layer combinations.

The shape-safe T16 change capped both projection grids at 64 row tiles versus 68 allocated. Graph event: 1.001× [0.997, 1.004], +1.5 µs. Graph wall: 1.002× [0.996, 1.005], +4.3 µs. T8 already uses its worst-case bound of 64. The sharper T8 oracle needs the actual number of live experts. Its bound covers both checked graph states and is supplied free. Its speedup is diagnostic.

## What ran

The guarded old-remixed trace recorded two native expert GEMMs of 2,048 CTAs each. The serial and parallel splits retained this grid on both FC2 launches. CUPTI shows two execution streams only in the parallel variant. Tightening the T16 shape-only bound changed each projection grid from 2,176 to 2,048 CTAs. [Captured launch signatures](launches.csv).

The standalone writer consumes native IDs and writes exactly the existing padded assignment contract. Native and specialized standalone preparation both pay for allocations and launches. The four-cell stream experiment keeps FC1 and activation intact. A live partition kernel classifies singleton versus nonsingleton owner tiles and produces two owner masks. Two stock vLLM FC2 launches use separate BF16 destinations; −1 owners zero the opposite subset. A BF16 add merges disjoint results before native top-8 reduction. Serial and concurrent arms include exactly these operations. The secondary CUDA stream waits for the split and the main stream waits before combination. Both launches still run for empty partitions. Native and fused routes are validated independently. The older packed reader is a separate competitor.

The paired and summary CSVs include eager, graph, GPU events and synchronized wall time. Each speedup and signed saving is the median of within-round pairs, followed by the median across trials. Trial ranges use independent prompt groups; repeated observations on the same group at different layers are correlated.

One positive interaction means that X saved more microseconds after router fusion. Positive full-X savings and a positive incremental gain over the strongest router are separate questions. The strongest native comparison selects one eligible complete native control in each trial. All numerical flags remain in the CSVs. The three candidate tile configurations per complete method were trained on the first two groups before confirmation. [Raw timing, telemetry and frozen choices](raw) · [Per-trial numbers](trials.csv) · [All comparisons](summary.csv) · [Missing C/standalone/D builder control](../baseline).

From the repository root in the pinned vLLM environment:

```bash
python -m retest_vllm.05_metadata.run train --snapshot "$SNAP" --out "$OUT/metadata"
python -m retest_vllm.05_metadata.run confirm --snapshot "$SNAP" --out "$OUT/metadata"
python -m retest_vllm.05_metadata.report --raw "$OUT/metadata/confirm.json.gz" --out "$OUT/report"
```

In the confirmation telemetry, 240 P0 samples spanned 360–2595 MHz SM clock, 10.34–55.15 W and 55.1–68.2 °C. [Fixed-mix total-latency ratios](fixed_mix.csv) · [Measured launch names and grids](launches.csv).
