# Replaying the controlled expert assignments

Across five held-out label permutations, 63 historical templates spanning the families outside the T2 overlap sweep produced 315 matrices with the intended ordered top-eight selections on the pinned native projection. The templates include the T1 control, T8 singleton and matched-overlap families and the T64 tile-boundary counterfactuals. All 1,035 arm/input output checks passed. Seventy predefined endpoints/anchors also received 50 complete-block paired rounds on both clocks and in both modes. The separate T2 overlap sweep covered 135 cases. [Matrix construction and measurement](../benchmarks/matrices.py) · [Raw trials](../results/raw/matrices.json.gz) · [Every controlled route, check and measured ratio](../results/processed/controlled_matrices.csv).

| T8 anchor | Active experts | Native A / standalone B | Native A / guarded patch |
| --- | ---: | ---: | ---: |
| All eight tokens share experts | 8 | 1.035× | 1.032× |
| Four occupancy buckets | 30 | 1.013× | 1.013× |
| Every assignment uses a different expert | 64 | 1.006× | 1.005× |

Ratios are medians across five label permutations of the within-round graph-event ratios. Both the model factory and trained router ran on every arm. The synthetic activations were solved offline to realize the historical assignments, then rounded to BF16 and checked on the native gate. All candidates used the shipped tile geometry. The four-bucket case executes the 30 experts together in one grouped MoE block.

With 32 active experts, the two T8 singleton extremes produced 1.012× and 1.010× for the standalone builder. The matched-overlap endpoints with 26 active experts each produced 1.014×. At T64 the shipped row tile is 32. Moving an expert's load from 16 to 17 therefore leaves it inside its first tile. Across this matrix the 16/17 counterfactuals had 32 active experts and 32 useful tiles. The guarded patch fell back at T64, producing median event ratios of 0.999–1.001× across the six timed T64 controls. [Stock dispatch and block sizes](../profiling/dispatch.csv) · [Matrix telemetry](../results/raw/matrices.json.telemetry.csv).

To regenerate the reduced table from a completed raw archive:

```bash
python -m vllm_main_integration.baseline.controlled \
  vllm_main_integration/results/raw/matrices.json.gz \
  vllm_main_integration/results/processed/controlled_matrices.csv
```
