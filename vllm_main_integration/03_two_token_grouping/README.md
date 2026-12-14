# Two tokens sharing experts

The native heuristic dispatches the two-token local BF16 workload directly. Sixteen slots can then trigger 16 expert tiles even when both tokens select the same expert. Grouping packs the two rows that share an expert into one tile and charges the metadata preparation before the GEMMs.

To vary overlap while preserving a real router call, the experiment constructs target logits for each controlled pair of eight distinct experts. A CPU double-precision solve finds synthetic hidden states whose projection under the trained router produces those logits. The inputs are cast to BF16; every intended expert and slot is rechecked on the actual GPU model factory. All complete arms use the same realized activations, weights and unrenormalized selected probabilities. These synthetic latencies characterize the overlap crossover. Genuine prompt frequencies and improvements are measured separately.

| Shared experts | Direct / grouped native | Direct / standalone grouped | Direct / integrated grouped | Direct / device policy |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.958× | 0.983× | 0.998× | 1.011× |
| 1 | 1.023× | 1.047× | 1.068× | 1.065× |
| 2 | 1.082× | 1.112× | 1.133× | 1.131× |
| 3 | 1.146× | 1.179× | 1.206× | 1.203× |
| 4 | 1.239× | 1.277× | 1.308× | 1.299× |
| 5 | 1.328× | 1.371× | 1.406× | 1.399× |
| 6 | 1.426× | 1.477× | 1.516× | 1.507× |
| 7 | 1.569× | 1.630× | 1.679× | 1.660× |
| 8 | 1.718× | 1.791× | 1.849× | 1.822× |

Each entry is the median of 15 seed-specific, within-round graph-event ratios. Seeds 5–9 have 50 paired rounds, and 10–19 have seven. Cases vary expert labels and slot ordering. The historical device-only policy chooses direct at zero overlap and grouped on positive overlap. The mask is computed on the GPU; the original projection kernels consume the signed count without a CPU readback. Compare `policy_group` versus `policy` for the incremental choice using the same implementation. Compare `direct` versus `E` for the pure grouping change. The complete integrated and adaptive paths include additional changes in how metadata is generated or consumed.

All 1,485 numerical method/case checks passed. The per-case oracle selection in the raw data uses observed latency and has no implementation in a serving hot path. [Raw rounds](../results/raw/overlap.json.gz) · [Benchmark and route realization](../benchmarks/overlap.py) · [GPU policy addressing](adaptive_reader.py).

## Primary pretrained decode groups

At layer 8 of the first fresh cohort, the five measured request pairs shared 1, 0, 2, 0 and 8 experts. Their native direct/grouped graph-event speedups were 1.021×, 0.964×, 1.084×, 0.959× and 1.723×. At layer 15 the three zero-overlap groups were between 0.986× and 0.992×, while a seven-expert overlap yielded 1.529×. These cases use five independent request groups per depth, with one generated step chosen for each group. The separate census replays four captured steps per group. Do not count those steps as independent requests. [Per-request timing contrasts](../results/processed/real_two_token_groups.csv) · [Four-step route census](../results/processed/real_two_token_census.csv) · [Reducer](real_routes.py).

In the heterogeneous confirmation cohort, all five timed layer-0 decode pairs shared experts (1, 2, 2, 3 and 5). Direct/grouped ranged from 1.057× to 1.323×. Four of five layer-8 pairs shared zero experts; their ratios ranged from 0.992× to 1.007×. The fifth pair shared four and reached 1.229×. At layer 15 the two zero-overlap pairs gave 0.996× and 0.995×, and the six-overlap pair reached 1.361×. The gain depends on the actual routes and layer. Timed groups from each cohort remain separate. [Heterogeneous cases](../results/raw/external.json.gz).
