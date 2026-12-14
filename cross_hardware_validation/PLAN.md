# Phase 2 · Datacenter validation

We are testing whether replacing redundant expert tiles in one routed block is useful inside a full autoregressive OLMoE deployment. All older experiments stay in their original folders. The [local study](../implicit_grouping/README.md) found a 1.079× aggregate T2 block speedup, but little advantage over a separate schedule builder.

## Decisions made before remote measurements

1. Verify Modal rates, available credits and account usage, then prepare the pinned environment and check all three checkpoint shards on CPU. Use one L40S first and one H100 second. Reserve money for serving on both. No permanent deployment, paid retries or upstream submission.
2. Use OLMoE-1B-7B-0924 revision `6d84c48581ece794365f2b8e9cfb043c68ade9c5` with all BF16 weights and standard top-8 routing. Keep vLLM `349acd674cd14ca3e41774ebf9e6b134bb35bd07` for continuity unless source inspection identifies material changes to the tested execution paths.
3. Inspect automatic backend and dispatch on each GPU. Report any forced Triton comparison separately. A is stock with shipped and tuned tiles. B changes dispatch to native grouping. C uses the standalone builder. D identifies owners in both native projections. E combines parallel routing with schedule generation. Evaluate each at matched geometry and allow equal-budget tuning before confirmation.
4. Choose the serving candidate on development data only. Freeze tiles and preserve failures. Confirm on the two Phase 1 prompt cohorts at layers 0, 8 and 15 in five groups. Require 1.05× on both clocks in all five groups. Include disjoint cases. Use controlled overlap and additional expert counts to probe the mechanism.
5. Require full pretrained generation and a correctness gate before any serving verdict. Measure live and padded tokens separately where observable. Compare identical request schedules, distinguish throughput from latency, and retain tails, failures and raw trials. Look for a repeatable 3% improvement without material unexplained tail regressions. Track the benefit over a competitive unchanged configuration separately from the benefit over shipped defaults.

## Hypotheses

| Question | Contrast |
|---|---|
| H1 · Does the direct shortcut lose reuse at small batch sizes? | B versus A as overlap varies |
| H2 · Can a single specialized writer improve on alignment? | C versus B |
| H3 · Does ownership reduce disjoint cost without losing sharing? | D versus B, C and direct A |
| H4 · Does a parallel integrated router pay for its complexity? | E versus C and A with the same expert tiles |
| H5 · Do the savings reach users? | Full-model stream measurements, measured eligibility and the time share of affected calls |

This study excludes quantization, expert parallelism, bucket scheduling, singleton GEMV, selective fusion, persistent execution, warp-specific ownership and runtime classification. No model weights, credentials or compiled caches belong in Git.
