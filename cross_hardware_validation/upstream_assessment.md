# Phase 2 upstream decision

**Hold the performance PR.** We found a portable reason to benchmark dispatch at 256 experts. We did not establish a generally beneficial replacement for the current small-batch path. No upstream issue, patch submission or maintainer contact was made.

## What the experiments support

1. **L40S reproduction.** The historical 1.079× implicit T2 result shrank to 1.0062× across the same 60 cases. The direction held, the magnitude did not. Shared cases alone averaged 1.010×.
2. **H100 reproduction.** D achieved 1.0081× against automatic FlashInfer and 1.0011× against tuned Triton. Most of that small production gap is present without D.
3. **Architecture versus implementation.** L40S and the RTX 4060 are both SM89 and behaved differently. At the larger E256/T8 boundary grouping helped matched Triton on both datacenter GPUs. The automatic H100 implementation already groups with different arithmetic instructions, transfers, layout, fusion and scheduling. The [instruction study](profiling/hopper.md) separates these mechanisms.
4. **Dispatch alone.** At A's frozen geometry, B cost 16.94 µs on L40S and 8.09 µs on H100 on T2. On the initial uniform E256/T8 bank B recovered most of the useful savings. Simply changing the boundary for every shape would regress real OLMoE.
5. **Builder.** C consistently reduces forced alignment overhead. For a direct shortcut it has to overcome all grouping costs. On H100 T2 it came within one microsecond of A but lost at matched geometry. A blanket metadata replacement lacks evidence.
6. **Ownership.** D was the most robust candidate on real disjoint T2 routes. On H100 synthetic uniform E256/T8, Dm added 0.71 µs over Cm, far less than the gain from grouping. D changes both projection readers, including padding handling. Its extra value needs to exceed that maintenance and correctness burden.
7. **Integrated routing.** E's standalone timings cannot justify its integration cost or changed numerical behavior. The L40S longer check changed three responses. Its independent router arithmetic adds a separate risk from grouping.
8. **Complete serving.** The verified L40S D comparison delivered +0.29% median paired output rate at concurrency two across five trials. On H100 the two unchanged backends themselves disagreed. Cross-backend timings remain diagnostic. Use the [within-Triton contrasts](results/comparison/serving.md) for attribution.
9. **Benefiting workloads.** Uniform synthetic E256/T8 and extreme collision cases show an opportunity to reduce redundant row tiles. The strongest pretrained evidence is a small concurrency-two effect. There is no basis here for claiming a general 256-expert serving speedup.
10. **Regressions.** Native grouping reduced L40S short-prompt throughput by 1.37% in the follow-up. Large overlap alone was no guarantee. On identical E256/T8 routing, tuned D was much faster than direct Triton but slower than the automatic H100 backend. Tail regressions and all non-winning workloads remain in the tables.
11. **Activation.** L40S C2 short-prompt diagnostics used the primary path on 1,472 of 1,568 layer invocations. C1, C4 and C8 used it on zero fixed-decode invocations. Staggered traffic produced intermediate rates. See the [measured breakdown](results/comparison/serving.md) for every deployment.
12. **Smallest candidate.** The prior [14-line native policy change](../implicit_grouping/patches/native-boundary.patch) is the least invasive pattern. Do not ship its present equality rule. It was originally limited to SM89. Phase 2 exercises the decision separately on SM90. First establish an expert-count, intermediate-width and backend regime where a static choice helps without a new runtime classifier.
13. **PR readiness.** No implementation yet meets the practical production bar with adequate regression coverage. The strongest useful upstream artifact today is a portable matched benchmark and its counterexamples. No production-ready patch is designated.
14. **Decision-changing evidence.** Check genuine 256-expert T8 decode states, narrower experts, layers and decode positions beyond the first step. Test the neighboring token counts with the shipped backend intact. If a simple grouped path wins, repeat on fresh requests and compare against the best equally tuned alternative with fixed-output controls before modifying the reader.

## Ranking by evidence for an upstream intervention

The rank weighs potential benefit against support and maintenance cost. It is not a raw latency ranking.

| Rank | Option | Performance and scope | Numerical evidence | Engineering cost and maintenance | Risk and compatibility |
|---|---|---|---|---|---|
| 1 | Narrow native dispatch policy | Most of the E256 benefit, poor at E64 T2 | Native router and arithmetic, passed within-backend generation | Small decision change, maintains one native implementation | Guard by verified device and shape, avoid applying to already grouped paths |
| 2 | Standalone builder | Recovers part of the cost of explicit grouping | Native routing and grouped-output checks | Additional format writer and shape guards | Validate sentinels, maps and capacity for each supported path |
| 3 | Implicit owner | Strongest E64 aggregate among candidates, very small incremental benefit on E256 | Native routing, verified reader and repeated model checks | Two modified projection readers with new row ownership logic | Sensitive to padding, unique top-k and compiler behavior |
| 4 | Integrated router | Lost on both datacenter T2 sets | Long paired generation failed | New projection, selection, schedule and integration code | Numerical and backend-specific risk, poor upstream fit |

The [complete measurements](README.md), [negative results](results/comparison/kernel.md) and [reproduction instructions](REPRODUCE.md) are the proposed handoff.
