# Reading the GPU traces

The L40S T2 trace labeled `shared` shows **84.74 µs** for tuned vLLM. Its unprofiled CUDA Graph median is **88.06 µs** on the same input. The **258.79 µs** figure averages all 60 case medians. Only two cases share all eight expert IDs, as this example does.

## L40S observations

[Raw T2 traces](../results/l40s/kernel/profiles/) match the [unprofiled samples](../results/l40s/kernel/raw/) by input hash and ordered expert IDs. The shared example is templated decode at layer 0, group 6. The disjoint example is varied decode at layer 8, group 2.

| Input | Arm | FC1 µs | FC2 µs | Sum of GPU activities µs | Graph event µs | Synchronized wall µs |
|---|---|---:|---:|---:|---:|---:|
| All 8 shared | A tuned | 37.82 | 27.68 | 84.74 | 88.06 | 99.21 |
| All 8 shared | D implicit | 28.73 | 21.95 | 69.34 | 72.70 | 82.97 |
| All 8 shared | E integrated | 31.94 | 22.40 | 67.61 | 101.38 | 111.64 |
| Disjoint | A tuned | 186.00 | 94.11 | 299.50 | 306.46 | 318.80 |
| Disjoint | D implicit | 185.84 | 94.11 | 299.12 | 306.30 | 318.43 |
| Disjoint | E integrated | 178.84 | 95.07 | 288.11 | 297.06 | 310.51 |

Stage and activity-sum columns are separate medians of five CUPTI replays. The event and wall columns use 50 unprofiled randomized rounds. The activity sum excludes gaps between kernels. E's profiled sum is particularly sensitive to replay order.

| Shared IDs | Real cases | A event µs | D event µs | E event µs |
|---:|---:|---:|---:|---:|
| 0 | 21 | 298.58 | 298.26 | 301.28 |
| 1 | 11 | 282.08 | 280.77 | 281.15 |
| 2 | 11 | 256.88 | 255.90 | 263.95 |
| 3 | 7 | 235.95 | 235.31 | 247.04 |
| 4 | 3 | 215.13 | 213.42 | 229.58 |
| 5 | 3 | 194.03 | 191.99 | 209.99 |
| 6 | 1 | 157.01 | 152.27 | 189.71 |
| 7 | 1 | 125.34 | 115.38 | 156.21 |
| 8 | 2 | 83.62 | 64.50 | 77.74 |
| All | 60 | 258.79 | 257.11 | 264.54 |

Each BF16 expert has 12 MiB of weights across both projections. The unique expert weights addressed by a batch range from 192 MiB down to 96 MiB. With 64-column tiles, each projection launches 512 thread blocks. Direct execution keeps 512 useful blocks at either endpoint. D has 512 useful blocks on disjoint routes and 256 at full overlap. Direct execution also speeds up as overlap increases. Counting redundant matrix operations alone cannot explain this trend.

The [one-second telemetry](../results/l40s/kernel/telemetry_1797276741465451853.csv) between the first and last T2 timing midpoints contains 47 samples. All report 2,520 MHz SM and 9,001 MHz memory clocks. Temperature ranged from 33.61 to 39.10 °C and power from 84.53 to 206.08 W under a 350 W limit. This window includes other work. Sampling cannot exclude brief clock changes or resolve a single replay.

## Replay history matters

For the fully shared example, E's event median was 69.63 µs after direct execution (10 samples), 68.61 µs after implicit grouping (7) and 104.45 µs after explicit grouping (33). Three of five profiled E replays followed direct or implicit execution. These sample mixes help explain the discrepancy between 67.61 µs of profiled activity and 101.38 µs of unprofiled graph time.

As an exploratory check, classify each preceding graph by its actual dispatch. Preserve transitions across rounds within a case and omit the first graph of each case. Compute a median within each case and preceding class, then average over the same 60 cases.

| Previous dispatch | A µs | D µs | E µs | A / D | A / E |
|---|---:|---:|---:|---:|---:|
| Direct | 266.94 | 265.31 | 252.58 | 1.006× | 1.057× |
| Implicit | 271.88 | 270.17 | 254.04 | 1.006× | 1.070× |
| Explicit grouped | 258.52 | 256.81 | 265.63 | 1.007× | 0.973× |

Seven of eleven timed arms use explicit grouping. The integrated comparison changes sign across these strata. Some strata include as few as one observation for a case. A possible cause is the interaction between producer order and weight reuse in the resident layer's cache. The association alone cannot establish the mechanism. Keep the original randomized comparison as the primary result. Full-model execution changes expert banks between layers, so none of the three strata estimates serving gains.

## Reproduction and counters

Rebuild the [analysis](l40s.json) without a GPU. Use `h100` for the other device.

```bash
python -m cross_hardware_validation.profiling.compare \
  --root cross_hardware_validation/results/l40s/kernel \
  --out cross_hardware_validation/profiling/l40s.json
python -m cross_hardware_validation.plots.kernel
```

CUPTI records kernel duration, launch geometry, registers per thread and shared memory. The trace's occupancy estimate comes from launch resources. An installed Nsight Compute executable alone does not establish counter access. The original L40S timing run used CUPTI without hardware counters.

The separate `python -m cross_hardware_validation.profiling.counters --snapshot /weights/model --out /out/h100/kernel` diagnostic first requests one DRAM metric on a tiny operation. If access succeeds it targets eager Triton A and D, layer 0, templated decode groups 2 and 6. It requests DRAM bytes, L2 hit rate, tensor utilization, occupancy and scoreboard stalls. It leaves clocks and cache controls untouched and stops after about 26 seconds. Inspect `counters/status.json` and the logs before using any metric. These targeted replays may differ from graph timing, particularly when a GPU automatically selects another expert backend.
