# Two-token direct, grouped and owner execution

The development requests selected **always group** as the fixed dispatch policy. On 15 new held-out decode layer/batch observations grouped execution won 10, direct won 5. The ratio of the better fixed policy’s total GPU time to an oracle choosing the lower per-case median was 1.007×. Each observation uses one actual two-request pair and one of four genuine decode steps. The 15 observations reuse the five request groups across three layers.

## Complete routed blocks

The [sensor-logged confirmation](SENSOR_REPEAT.md) compares independent repeats of the complete real and synthetic measurements with the initial measurements below.

The seven downstream tile configurations were swept for every complete strategy on development prefill/decode. The separately selected complete strategy was `tuned_FX`. The increment column compares the matched fused direct router with that same projection/selection algorithm generating a grouped schedule. The next two columns use the frozen tuned candidate. All times include allocation, metadata, both expert GEMMs and combine. Ratios use CUDA Graph GPU events. The final column requires 1.05× on every trial against all five unchanged native alternatives and numerical eligibility.

| Workload | Layer | Effect with native routing | Increment after fusion | Against five native controls | Against prior router | Production target (GPU / wall) |
|---|---:|---:|---:|---:|---:|---|
| decode | 0 | 1.044× (+43 µs) | 1.109× (+93 µs) | 1.083× (+84 µs) [1.077, 1.310] | 1.104× (+98 µs) | pass / pass |
| decode | 8 | 0.970× (-35 µs) | 1.008× (+11 µs) | 1.027× (+26 µs) [1.021, 1.362] | 1.039× (+40 µs) | miss / miss |
| decode | 15 | 1.051× (+48 µs) | 1.096× (+82 µs) | 1.124× (+112 µs) [1.045, 1.326] | 1.109× (+106 µs) | miss / miss |
| old_decode | 0 | 1.444× (+312 µs) | 1.549× (+344 µs) | 1.510× (+316 µs) [1.477, 1.596] | 1.461× (+274 µs) | pass / pass |
| old_prefill | 0 | 1.058× (+68 µs) | 1.110× (+107 µs) | 1.130× (+113 µs) [1.087, 1.228] | 1.132× (+134 µs) | pass / pass |
| prefill | 0 | 1.043× (+40 µs) | 1.083× (+73 µs) | 1.080× (+71 µs) [1.039, 1.125] | 1.049× (+55 µs) | miss / miss |
| prefill | 8 | 1.011× (+13 µs) | 1.053× (+52 µs) | 1.083× (+80 µs) [1.016, 1.371] | 1.096× (+85 µs) | miss / miss |
| prefill | 15 | 1.208× (+168 µs) | 1.259× (+193 µs) | 1.267× (+198 µs) [1.076, 1.427] | 1.232× (+173 µs) | pass / pass |

## Controlled synthetic overlap

Ratios divide direct latency by the variant latency, including preparation, both actual vLLM expert GEMMs, SwiGLU and combination, with fixed activations and probabilities. The range spans 15 held-out permutations. These permutations represent expert relabelings and slot shuffles, not different requests.

| Shared experts | Direct/grouped median [range] | Direct/two-row owner | Frozen device decision |
|---:|---:|---:|---|
| 0 | 0.954 [0.952, 0.967] | 1.000 | direct |
| 1 | 1.001 [0.958, 1.030] | 1.045 | group |
| 2 | 1.064 [1.045, 1.079] | 1.112 | group |
| 3 | 1.113 [1.073, 1.148] | 1.173 | group |
| 4 | 1.238 [1.183, 1.262] | 1.298 | group |
| 5 | 1.310 [1.239, 1.325] | 1.363 | group |
| 6 | 1.386 [1.324, 1.407] | 1.423 | group |
| 7 | 1.476 [1.427, 1.494] | 1.513 | group |
| 8 | 1.552 [1.482, 1.615] | 1.651 | group |

The owner patches the original Triton row-address prefix in both projections. The first token’s slot owning a shared expert also computes its partner’s original row; the second token’s duplicate tile exits. The overlap policy computes a GPU-resident mask, emits either direct or grouped metadata, and branches on that device decision inside both GEMMs. `rule_direct` and `rule_group` run that same implementation with constant policies. Its charged implementation includes every launch, metadata write and GEMM read. Both original fixed policies retain their native preparation. The oracle above is diagnostic only.

Direct execution accepts flattened IDs, so F0 uses fused projection/selection plus direct assignment. FX emits the native grouped schedule during that same projection/selection. `F_group_separate` forces grouping with the original standalone native builder after F0, holding the router fixed for the direct-versus-grouped effect. `F_group_separate/FX` isolates the change in schedule construction in grouped execution. `F_owner` consumes original flattened IDs with the owner reader. The specialized reader cannot consume the grouped schedule unchanged.

Failed real-arm checks: []. Failed producer gates: []. Failed synthetic checks: []. All comparisons and signed per-round microsecond interactions are in [trials](trials.csv), [summary](summary.csv), [interactions](interactions.csv), [fixed-mix totals](aggregate.csv), and [diagnostic observations](diagnostic.csv). Fixed mixes weight each of the 15 new decode or prefill layer/request-group cells once. For regular clock variability [raw measurements](raw/results.json.gz) include both clocks, both modes, 50 paired rounds per real trial, changed-input graph checks, route census and profiler traces. The known T1 failure is outside these T2 runs.

```bash
python -m retest_vllm.01_direct_grouped.run --snapshot /path/to/olmoe --out /tmp/direct/raw/results.json.gz
python -m retest_vllm.01_direct_grouped.report --raw /tmp/direct/raw/results.json.gz --output /tmp/direct
```
