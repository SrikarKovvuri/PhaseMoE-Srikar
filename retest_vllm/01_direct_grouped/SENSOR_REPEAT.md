# Frozen two-token rerun with GPU telemetry

The original launcher's PATH omitted WSL's nvidia-smi. This second complete real-input confirmation reused the archived frozen rule and tile selections, identical expert routes in every group, and new paired timing samples. All 40 new and original-capture layer/workload/group cases were replayed at 50 rounds per mode. The initial synthetic sweep stands separately. The second run's [sensor log](raw/confirm_sensor.json.telemetry.csv) records laptop power, frequency and temperature while every real case was executing.

| Workload | Layer | Initial graph event | Rerun graph event [five trials] | Rerun graph wall [five trials] | Both clocks |
|---|---:|---:|---:|---:|---|
| decode | 0 | 1.083 | 1.080 [1.071, 1.298] | 1.084 [1.062, 1.265] | pass |
| decode | 8 | 1.027 | 1.027 [1.016, 1.367] | 1.027 [1.014, 1.330] | miss |
| decode | 15 | 1.124 | 1.113 [1.041, 1.328] | 1.107 [1.047, 1.283] | miss |
| old_decode | 0 | 1.510 | 1.513 [1.478, 1.595] | 1.480 [1.438, 1.545] | pass |
| old_prefill | 0 | 1.130 | 1.126 [1.093, 1.225] | 1.119 [1.081, 1.207] | pass |
| prefill | 0 | 1.080 | 1.063 [1.038, 1.108] | 1.061 [1.036, 1.100] | miss |
| prefill | 8 | 1.083 | 1.079 [1.018, 1.382] | 1.064 [1.011, 1.355] | miss |
| prefill | 15 | 1.267 | 1.284 [1.079, 1.466] | 1.244 [1.072, 1.408] | pass |

The selected complete candidate is `FX`. In the fixed mix of 15 new decode observations the GPU decision was 1.035× versus always grouped and 1.088× versus always direct. The two-row owner achieved 1.041× versus always grouped and 1.095× versus always direct. These implementations change preparation or row addressing along with selection, so their difference from the fixed-policy oracle includes implementation cost. Failed output checks: []. Failed ordered-route/probability gates: [].

On the same new decode mix, changing only the policy mask in the device-dispatch implementation isolates the effect of choosing by overlap. Always grouped divided by the frozen overlap rule was 0.999× initially and 1.005× on repeat by GPU event (1.007× and 1.004× by synchronized wall time). The mix gained less than 5% from choosing by overlap.

The [full comparison](repeat_comparison.csv) preserves original and rerun results for every shape, mode and clock. The [fixed-workload totals](repeat_aggregate.csv) preserve the distinct claims for an entire workload mix. The reported thresholds apply to the isolated routed block.

The fixed-tile synthetic overlap sweep was also repeated completely with [simultaneous clocks and power](raw/overlap_sensor.json.telemetry.csv). Each of the same 180 input matrices was replayed. All repeat numerical checks passed. The ratios compare complete expert calls under supplied routes.

| Shared experts | Initial direct/grouped | Rerun direct/grouped [15 seeds] | Rerun direct/owner |
|---:|---:|---:|---:|
| 0 | 0.954× | 0.953× [0.946, 0.966] | 0.998× |
| 1 | 1.001× | 1.007× [0.997, 1.016] | 1.053× |
| 2 | 1.064× | 1.064× [1.009, 1.078] | 1.106× |
| 3 | 1.113× | 1.120× [1.073, 1.139] | 1.181× |
| 4 | 1.238× | 1.241× [1.180, 1.263] | 1.310× |
| 5 | 1.310× | 1.299× [1.238, 1.341] | 1.366× |
| 6 | 1.386× | 1.385× [1.330, 1.406] | 1.440× |
| 7 | 1.476× | 1.478× [1.403, 1.493] | 1.511× |
| 8 | 1.552× | 1.568× [1.417, 1.613] | 1.681× |

[All initial and repeat diagnostic comparisons](repeat_overlap.csv)

```bash
export PATH=/usr/lib/wsl/lib:$PATH
python -m retest_vllm.01_direct_grouped.repeat --snapshot /path/to/olmoe --out /tmp/t2/raw/confirm_sensor.json.gz
python -m retest_vllm.01_direct_grouped.overlap_repeat --snapshot /path/to/olmoe --out /tmp/t2/raw/overlap_sensor.json.gz
python -m retest_vllm.01_direct_grouped.compare_repeat --original retest_vllm/01_direct_grouped/raw/results.json.gz --repeat /tmp/t2/raw/confirm_sensor.json.gz --overlap /tmp/t2/raw/overlap_sensor.json.gz --output /tmp/t2
```
