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

With the checkpoint's actual vLLM 0.35.0 balanced engine configuration initialized at eight maximum sequences and 128 maximum batched tokens, the candidate CUDA Graph sizes were `[1,2,4,8,16]`. The configured serving policy rounds three live tokens up to four for eligible graph dispatch. The main experiment captures the isolated block at exactly three. Appending one all-zero hidden row exercised four real router/expert rows and preserved the first three outputs bit for bit on this diagnostic. It increased the launched projection grid from 768 to 1,024 CTAs. The standalone control does not measure server scheduling, attention or whole-model latency. [Engine capture-size source](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/config/vllm.py) · [Raw public traces and allocator results](raw/native_calls.json.gz)

```bash
python -m router_generated_schedule.check_native_calls --snapshot /path/to/olmoe --output /tmp/native_calls.json.gz
```
