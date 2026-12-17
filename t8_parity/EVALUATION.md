# PhaseMoE project evaluation

**Verdict.** PhaseMoE is a strong experimental GPU systems project with one particularly convincing engineering result. For eight executed rows of BF16 Qwen3.5-35B-A3B on H100, a specialized Triton path can outperform the automatic FlashInfer CuTeDSL path while reproducing the tested BF16 block outputs. The full model makes this more than an isolated GEMM improvement. The best upstream case is a guarded eight-row option. Broad claims about general MoE acceleration or first invention of implicit grouping would weaken that case.

## What progressed

| Stage | What the measurements established | How I would use it |
|---|---|---|
| [Original fusion](../approach_1_individual_kernel_fusion/) and [batch splitting](../mixed_batch_bucketing/results/report.md) | Splitting an already mixed batch lost even with free buckets. Extra launches can outweigh the benefit of a better tile. | A meaningful negative control for a dynamic-execution proposal. |
| [OLMoE schedule study](../retest_vllm/baseline/README.md) | On previously remixed eight-token inputs the separate builder saved 38 µs. Moving it into the router saved just 0.2 µs more. | Credit the right mechanism. Keep the builder as an independent baseline. |
| [Cross-hardware OLMoE](../cross_hardware_validation/) | Large laptop gains did not transfer cleanly. Verified L40S serving improvement at concurrency two was only 0.29%. | Evidence against portability by assumption. |
| [First pretrained Qwen comparison](../qwen35_validation/) | Original implicit ownership won 8.84% and 9.63% versus unchanged Triton. The lead over automatic was only 1.8% and 2.3%. | This motivated the much tougher automatic baseline. |
| [Eight-wide projection](../t8_dispatch/) and [first packed version](../t8_serving/) | The projection won about 6% against automatic on two H100 block runs. In serving, throughput improved but the packed version changed controlled answers. | A performance gain with a real correctness question. |
| [Fused arithmetic and parity](README.md) | The current candidate won all 180 measured blocks, with exact BF16 agreement and stronger full-model evidence. | The lead result, with remaining limits stated up front. |

## How I would judge the work

**Engineering depth is the strongest part.** The implementation coordinates warp votes, ownership, tensor-core geometry, physical weight packing, activation arithmetic, reduction order and CUDA Graph replay. Keeping the original weight bank and router makes an integration realistic. The [earlier matched experiments](../execution_study/README.md) show that a conventional fast grouping pass can be close in speed. The final result belongs to the complete design. It does not isolate implicit grouping as the source of the entire advantage.

**The evidence is strong for a narrow claim.** Real weights, trained routes, a competitive selected backend, a duplicate stock block, held-out inputs relative to tuning, two timing clocks and a fixed continuation are unusually helpful together. The groups are correlated, existing prompts have appeared in previous experiments, the deployments run sequentially, and the 128-question sample tests one type of short answer. Out-of-distribution quality, long-form reasoning, traffic under load and support on other hardware remain open.

**The originality is specific.** [FlashInfer's Frost work](https://github.com/flashinfer-ai/flashinfer/pull/7194) already describes grouping multiple decode routes that select the same expert. Its reported H100 benchmark uses 512 experts and top ten. The [prior-art review](../execution_study/prior_art/PRIOR_ART.md) also identifies a competitive SGLang schedule. PhaseMoE's defensible contribution is the concrete eight-row, top-eight owner and packing scheme, its numerical treatment, and the measured opportunity in a production-selected path. A claim that PhaseMoE beats grouped Frost would need an eligible head-to-head test. This experiment compares against the CuTeDSL path that actually ran.

**Reproducibility is stronger locally than for an outside reader.** The original evaluation was conducted on top of `e5be600`. Reproducing this result requires the later `execution_study`, `t8_dispatch`, `t8_serving` and `t8_parity` material as well. The saved archives allow CPU auditing of most claims. Re-execution still relies on a separate model checkpoint, cached captures, the specific software stack and Modal volumes.

## What I would recommend

1. **Discuss the problem and a gated implementation with maintainers.** The [source patch](upstream/README.md) offers a concrete starting point. Pick one narrow BF16 shape, feature off by default. Demonstrate that the guard actually fires inside the target build and leaves unsupported paths unchanged. A source diff and a worker extension are different types of evidence.
2. **Resolve live-output sensitivity before enabling by default.** Preserve greedy token choices in a prequeued test with scheduler traces and the same admission group sizes, alongside a separate uninstrumented server. Keep stock versus stock across independent process starts. Compare output tokens, actual routed IDs and scores under the same prefixes. A live workload with a changing batch can disagree even with itself.
3. **For a stronger research claim, isolate the scheduling strategy.** Hold the new arithmetic and eight-row tensor-core implementation constant. Compare implicit votes against an explicit schedule feeding exactly the same projections, plus direct and automatic production. Vary overlap, executed shape, workload mix and architecture on genuinely new prompts. Report regressions as prominently as wins.

For a systems course or engineering portfolio I would lead with the actual speed and output evidence. For a research paper I would want the matched ablation and a second model or a principled explanation of where the approach should transfer. For a default-on production change I would first require a native build, independent serving validation under variable traffic and a defined numerical acceptance criterion.


