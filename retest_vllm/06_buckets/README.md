# Does separating expert-count buckets help with vLLM’s FC2?

A executes every expert in one tightly bounded native grouped launch. B splits the same assignments into one launch per nonempty occupancy using A’s configuration. C uses the same launch sequence with individually trained configurations. All three consume identical expert weights, activations, selected probabilities and original slot destinations. All metadata construction is free for these comparisons.

| Routed-ID diagnostic | Active experts | Buckets / launches B or C | A / B / C event, µs | A/B | B/C | A/C graph event | A/C graph wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| first-layer-routes/probe-00-prefill | 60 | 23 | 1388.2 / 2199.2 / 1922.5 | 0.629× [0.627, 0.631], -809.4 | 1.133× [1.123, 1.137], +257.1 | 0.713× [0.712, 0.717], -550.2 | 0.723× [0.718, 0.727], -535.9 |
| first-layer-routes/probe-01-prefill | 64 | 22 | 1396.0 / 2199.5 / 1932.4 | 0.636× [0.635, 0.641], -803.1 | 1.134× [1.128, 1.138], +267.0 | 0.723× [0.722, 0.727], -531.6 | 0.731× [0.728, 0.750], -524.6 |
| first-layer-routes/probe-02-prefill | 62 | 23 | 1481.2 / 2249.9 / 2041.5 | 0.664× [0.662, 0.671], -752.6 | 1.097× [1.091, 1.102], +205.8 | 0.729× [0.728, 0.732], -547.8 | 0.740× [0.736, 0.746], -539.8 |
| homogeneous | 32 | 1 | 657.8 / 668.0 / 661.7 | 0.998× [0.995, 1.004], -1.5 | 1.001× [0.999, 1.004], +0.8 | 1.000× [0.997, 1.000], -0.1 | 1.001× [0.989, 1.003], +0.9 |
| requested | 30 | 4 | 587.8 / 716.3 / 670.2 | 0.824× [0.819, 0.825], -126.7 | 1.068× [1.067, 1.072], +46.0 | 0.880× [0.879, 0.882], -79.9 | 0.891× [0.886, 0.893], -76.4 |
| route_four | 30 | 4 | 600.8 / 681.0 / 681.6 | 0.879× [0.867, 0.883], -96.0 | 1.000× [0.993, 1.005], -0.3 | 0.878× [0.872, 0.882], -91.6 | 0.887× [0.880, 0.901], -90.6 |
| wider | 42 | 6 | 892.6 / 1052.2 / 1015.7 | 0.855× [0.853, 0.856], -150.8 | 1.026× [1.024, 1.034], +26.1 | 0.878× [0.875, 0.885], -123.2 | 0.883× [0.882, 0.886], -119.9 |
| wikitext-routes/probe-00-prefill | 60 | 28 | 1718.8 / 2691.1 / 2354.5 | 0.638× [0.637, 0.639], -972.6 | 1.143× [1.141, 1.146], +333.9 | 0.729× [0.728, 0.731], -636.0 | 0.738× [0.736, 0.742], -616.2 |
| wikitext-routes/probe-01-prefill | 64 | 31 | 1724.0 / 2827.0 / 2455.2 | 0.610× [0.607, 0.613], -1106.4 | 1.149× [1.148, 1.150], +368.3 | 0.702× [0.698, 0.703], -737.2 | 0.712× [0.706, 0.713], -712.0 |
| wikitext-routes/probe-02-prefill | 62 | 32 | 1688.1 / 2820.0 / 2398.0 | 0.598× [0.596, 0.599], -1124.1 | 1.169× [1.166, 1.172], +411.7 | 0.698× [0.695, 0.703], -718.2 | 0.707× [0.700, 0.709], -710.8 |

Cells show median within-round speedup [trial range], then median signed µs per batch. The first three archived synthetic cases reuse the exact original route generators. The six captured ID matrices are first-layer prefill route replays with independently generated FC2 activations. New free-control mixtures cover permutations 5–19. Timing seeds on an old trace are repeated observations of that trace.

| Actual routed inputs | Native A/C | Fused A/C | Interaction, µs | Strongest native / tuned fused C, free | Prior router / tuned fused C, free |
|---|---:|---:|---:|---:|---:|
| decode/L0 | 0.941× [0.915, 0.956], -110.2 | 0.938× [0.914, 0.947], -115.8 | -5.1 | 0.966× [0.943, 0.968], -66.7 | 0.928× [0.897, 0.936], -144.9 |
| decode/L15 | 0.925× [0.921, 0.969], -145.9 | 0.929× [0.904, 0.978], -131.0 | +8.0 | 0.954× [0.934, 0.989], -80.9 | 0.916× [0.896, 0.961], -149.2 |
| decode/L8 | 0.949× [0.909, 0.977], -107.9 | 0.945× [0.902, 0.973], -113.2 | -12.4 | 0.971× [0.927, 0.993], -61.4 | 0.926× [0.893, 0.958], -151.7 |
| old_decode/L0 | 0.950× [0.920, 1.005], -40.3 | 0.947× [0.913, 1.018], -39.2 | +1.4 | 1.050× [0.998, 1.120], +37.9 | 0.947× [0.918, 1.016], -35.0 |
| old_mixed_decode/L0 | 0.928× [0.917, 0.941], -115.3 | 0.924× [0.906, 0.934], -117.9 | -0.5 | 0.963× [0.949, 0.976], -57.8 | 0.919× [0.903, 0.928], -128.7 |
| old_prefill/L0 | 0.921× [0.916, 0.941], -171.9 | 0.919× [0.912, 0.955], -163.9 | +12.8 | 0.943× [0.930, 0.968], -122.6 | 0.908× [0.897, 0.927], -199.8 |
| prefill/L0 | 0.953× [0.938, 0.962], -93.8 | 0.955× [0.936, 0.958], -93.6 | +13.2 | 0.974× [0.966, 0.979], -49.4 | 0.940× [0.929, 0.945], -125.7 |
| prefill/L15 | 0.930× [0.917, 0.945], -112.7 | 0.927× [0.907, 0.943], -121.6 | -3.1 | 0.952× [0.925, 0.978], -68.7 | 0.911× [0.893, 0.932], -130.8 |
| prefill/L8 | 0.944× [0.930, 0.957], -120.4 | 0.947× [0.929, 0.952], -107.2 | +7.8 | 0.972× [0.954, 0.978], -58.4 | 0.929× [0.914, 0.940], -148.1 |

## Decision

Specialized buckets beat the one-launch free-control practicality target on none of the stage workloads.
Within complete routed blocks, buckets reached 1.05× for all five graph-event and graph-wall trials on none of the tested workload/layer combinations when compared to one tightly bounded FC2 launch. A live runtime also pays to form buckets and dispatch. Production comparisons with free metadata are optimistic bounds.

Native and fused real arms execute the live router, FC1, activation, FC2 and original BF16 reduction. The public preparation or fused native writer runs for FC1 in every case. Only FC2 gets free descriptors. Captured graph checks also replay rotated token rows after refreshing each descriptor outside timing. These free descriptors depend on the actual input. A keeps the stock vLLM kernel and tightens the bound to the number of used tiles, distinguishing bucketing from eliminating empty grid work. Input rows never move. The original stock grid, unchanged vendor controls and packed reader are measured separately.

All FC2 methods used the same BF16 vLLM grouped family and M16 tile height. Development tuning swept the same candidate set at every bucket’s actual token count and number of experts. Whole-mix A was tuned independently. Additional complete-method trials independently selected FC1 tiles with the same budget on two development groups, then froze them. See the CSVs for both clocks, execution modes, signed interaction and independent validity checks. Positive interaction means the savings from C over A were greater with router fusion.

[All controlled comparisons](summary.csv) · [Paired trial summaries](trials.csv) · [Raw timing, telemetry and choices](raw) · [Prior grouped-bucketing experiment](../../mixed_batch_bucketing/README.md)

```bash
python -m retest_vllm.06_buckets.run train --snapshot "$SNAP" --out "$OUT/buckets"
python -m retest_vllm.06_buckets.run confirm --snapshot "$SNAP" --out "$OUT/buckets"
python -m retest_vllm.06_buckets.report --raw "$OUT/buckets/confirm.json.gz" --out "$OUT/report"
```


## Free construction budget

Each row gives the smallest within-trial median signed A−C on each graph clock, followed by the smallest A/1.05−C. A positive first pair leaves time to break even in every group. A positive second pair leaves time to retain 1.05×. Timings are microseconds per batch. Injected routes measure FC2 alone.

| Workload | Scope | Break even, event / wall | Retain 1.05×, event / wall |
|---|---|---:|---:|
| first-layer-routes/probe-00-prefill | FC2 | -580.34 / -553.32 | -646.12 / -621.66 |
| first-layer-routes/probe-01-prefill | FC2 | -543.90 / -532.49 | -609.27 / -599.52 |
| first-layer-routes/probe-02-prefill | FC2 | -556.86 / -541.68 | -629.95 / -614.85 |
| homogeneous | FC2 | -1.70 / -7.54 | -36.96 / -42.02 |
| requested | FC2 | -81.36 / -78.76 | -109.58 / -107.87 |
| route_four | FC2 | -119.95 / -122.39 | -156.94 / -184.85 |
| wider | FC2 | -126.18 / -126.42 | -168.52 / -169.15 |
| wikitext-routes/probe-00-prefill | FC2 | -640.99 / -621.99 | -721.81 / -702.20 |
| wikitext-routes/probe-01-prefill | FC2 | -739.97 / -719.14 | -823.30 / -802.08 |
| wikitext-routes/probe-02-prefill | FC2 | -753.62 / -733.61 | -834.24 / -815.78 |
| decode/L0 | Native full | -167.17 / -154.06 | -255.25 / -242.06 |
| decode/L0 | Fused full | -161.70 / -145.95 | -243.67 / -227.27 |
| decode/L15 | Native full | -189.55 / -183.90 | -294.92 / -294.01 |
| decode/L15 | Fused full | -223.71 / -246.20 | -326.28 / -348.43 |
| decode/L8 | Native full | -216.02 / -231.61 | -321.82 / -336.92 |
| decode/L8 | Fused full | -233.36 / -230.37 | -335.11 / -331.52 |
| old_decode/L0 | Native full | -70.50 / -67.48 | -100.51 / -100.10 |
| old_decode/L0 | Fused full | -58.54 / -57.51 | -86.60 / -92.97 |
| old_mixed_decode/L0 | Native full | -146.42 / -146.29 | -219.08 / -219.96 |
| old_mixed_decode/L0 | Fused full | -150.85 / -131.58 | -219.47 / -202.66 |
| old_prefill/L0 | Native full | -186.80 / -188.58 | -295.31 / -289.21 |
| old_prefill/L0 | Fused full | -206.24 / -202.60 | -312.19 / -312.26 |
| prefill/L0 | Native full | -130.24 / -139.48 | -224.61 / -234.86 |
| prefill/L0 | Fused full | -130.74 / -133.61 | -222.35 / -225.90 |
| prefill/L15 | Native full | -162.02 / -187.33 | -246.75 / -275.17 |
| prefill/L15 | Fused full | -176.00 / -181.14 | -257.24 / -263.80 |
| prefill/L8 | Native full | -141.41 / -121.23 | -223.60 / -215.37 |
| prefill/L8 | Fused full | -130.53 / -118.65 | -212.58 / -202.90 |

Five-trial positive break-even headroom on both clocks: none of the tested cases.
These free descriptors leave no repeatable budget to construct occupancy buckets online on the tested requests. The experiment stopped after free construction.

## Comparison with the earlier kernel family

The archived run used the PhaseMoE grouped down kernel in eager mode. The comparisons below use eager synchronized wall time in both studies. The route is the same. The kernel, activation layout and trained weights differ.

| Archived route | Earlier A/C | vLLM reader A/C | Buckets using A's configuration |
|---|---:|---:|---:|
| requested | 0.957× | 0.887× | 0/4 |
| wider | 0.970× | 0.873× | 3/6 |
| homogeneous | 0.998× | 0.996× | 1/1 |
| first-layer-routes/probe-00-prefill | 0.812× | 0.695× | 5/23 |
| first-layer-routes/probe-01-prefill | 0.901× | 0.706× | 4/22 |
| first-layer-routes/probe-02-prefill | 0.903× | 0.717× | 5/23 |
| wikitext-routes/probe-00-prefill | 0.696× | 0.709× | 11/28 |
| wikitext-routes/probe-01-prefill | 0.743× | 0.684× | 10/31 |
| wikitext-routes/probe-02-prefill | 0.838× | 0.653× | 8/32 |

In the confirmation telemetry, 273 P0 samples spanned 330–1890 MHz SM clock, 10.85–35.83 W and 55.9–63.6 °C. [Fixed-mix total-latency ratios](fixed_mix.csv) · [Measured launch names and grids](launches.csv).
