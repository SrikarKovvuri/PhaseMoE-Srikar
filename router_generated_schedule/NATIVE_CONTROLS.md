# Native call and allocation controls

The Python pass-through preserved the complete public vLLM GPU launch sequence, grid dimensions, original assignment order, PyTorch CUDA allocator requests, and BF16 output at T=1, 2, 3, 4 and 8. Moving the original native assignment preparation immediately before the public expert call also preserved these properties. All three controls start before the real BF16 OLMoE layer-zero router projection and select the native FP32 top-8 probabilities. The external preparation runs on every call.

| Live tokens | Executed rows | Native assignment | ID / tile-owner / count capacities (int32) | Padded rows on this input | CTAs per projection | Eager allocation requests | Total requested bytes |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | direct | — / 8 / 1 | 128 | 256 | 8 | 53,476 |
| 2 | 2 | direct | — / 16 / 1 | 256 | 512 | 8 | 106,948 |
| 3 | 3 | grouped | 384 / 24 / 1 | 384 | 768 | 10 | 162,052 |
| 4 | 4 | grouped | 512 / 32 / 1 | 448 | 1,024 | 10 | 216,068 |
| 8 | 8 | grouped | 1,024 / 64 / 1 | 624 | 2,048 | 10 | 432,132 |
| 3 | 4 | grouped | 512 / 32 / 1 | 464 | 1,024 | 10 | 216,068 |

Across four guarded CUPTI intervals per control, shape and mode, every eager call and graph replay showed seven GPU activities. These were the router GEMM, top-8, native assignment step, gate/up GEMM, SwiGLU, weighted down GEMM and sum. Each direct assignment uses a view of the IDs and a scalar fill for the padded count. The grouped assignment launches the small-batch align kernel. The two projections both used M16/N64/K128, group 1, four warps and four stages, with a grid based on capacity. The raw trace records every symbol, grid and stream. Assignment checks verified each original slot and its expert. The public eager and graph outputs matched bit for bit in every case. Replays requested zero new PyTorch CUDA allocations. The eager byte counts include transient outputs and workspaces and count requests against the caching allocator.

Across the ten real workload/size cells, the median paired graph-event ratio of untouched vLLM to the pass-through ranged from 0.998 to 1.002 with fixed tuned tiles. The corresponding graph-wall ratios ranged from 0.994 to 1.002. Eager-event cell medians ranged from 0.992 to 1.017. With shipped tiles the graph-event medians ranged from 0.999 to 1.003. The guarded ablation profiles independently verified the downstream symbols and grids for all 43 arm/shape comparisons, including the free consumers. In grouped single-CTA runs A launched seven kernels, C launched six and D launched five. The final four kernels and their grids matched for A/C/D. P0/P1 shared the four packed-reader downstream launches. [All paired pass-through latencies](results/contrasts.csv) · [Per-method launch verification](results/method_launches.csv) · [Guarded CUPTI traces](raw/method_trace.json.gz)

With the checkpoint's actual vLLM 0.35.0 balanced engine configuration initialized at eight maximum sequences and 128 maximum batched tokens, the candidate CUDA Graph sizes were `[1,2,4,8,16]`. The configured serving policy rounds three live tokens up to four for eligible graph dispatch. The main experiment captures the isolated block at exactly three. Appending one all-zero hidden row exercised four real router/expert rows and preserved the first three outputs bit for bit on this diagnostic. It increased the launched projection grid from 768 to 1,024 CTAs. The standalone control does not measure server scheduling, attention or whole-model latency. [Engine capture-size source](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/vllm.py) · [Raw public traces and allocator results](raw/native_calls.json.gz)

```bash
python -m router_generated_schedule.check_native_calls --snapshot /path/to/olmoe --output /tmp/native_calls.json.gz
```

## Model-selected factory path

The registered OLMoE model factory selected `GateLinear`, `FusedTopKRouter`, `TritonExperts`, and the single-rank `MoEPrepareAndFinalizeNoDPEPModular` implementation. The instrumented run used the same checkpoint-backed engine configuration and genuine layer-zero decode inputs from independent requests in held-out group 2. Each factory trace and its public control received identical weights and activations.

For each T, the seven observed device symbols and grids matched between factory and public calls and between eager and graph factory execution. Both projections selected direct assignment at T=1,2 and grouped at T=3,4,8. Hooks confirmed that the default N64 tile and an explicit N32 override reached **both** modular GEMMs. Eager factory, graph factory, the tile override, and public output all matched bit for bit. The factory's relative L2 error against independent FP32 expert execution was 0.00197–0.00305.

The factory reuses its expert workspace. Its eager calls made six caching allocator requests for the direct path and eight for grouped. Across T=1,2,3,4,8 it requested 4,324, 8,644, 14,596, 19,460 and 38,916 bytes respectively. At T=8 this compares with 432,132 requested bytes in the public control. The live factory graphs requested zero new allocations on replay at all five sizes. Matching GPU launches therefore establish device-work equivalence here, while the distinct eager allocation policies warrant measuring these call boundaries independently. [Raw factory traces, tile overrides and parity checks](raw/factory_calls.json.gz)

```bash
python -m router_generated_schedule.check_native_calls --factory --snapshot /path/to/olmoe --output /tmp/factory_calls.json.gz
```
