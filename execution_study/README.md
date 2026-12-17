# When should a Triton MoE kernel group decode assignments?

**At eight live tokens, grouping consistently beats direct Triton on the wider expert shape. Most of that gain is available with an explicit schedule.** On the H100, moving peer discovery inside the GEMMs saved a further 2.13 µs over SGLang alignment with 35B dimensions and 0.96 µs with 122B dimensions. On the 4060 it lost both comparisons. No method beat every eligible competitor by 5% consistently.

| GPU | Hidden × expert width | Implicit vs tuned direct | Groups ≥1.05×¹ | Implicit vs SGLang alignment | Implicit vs our builder | Saved vs direct |
|---|---|---:|---:|---:|---:|---:|
| RTX 4060 Laptop | 2,048 × 512 | +11.63% | 5/5 | −0.70% | −1.93% | 209.4 µs |
| RTX 4060 Laptop | 3,072 × 1,024 | +12.34% | 5/5 | −2.03% | −0.08% | 675.8 µs |
| H100 | 2,048 × 512 | +5.59% | 3/5 | +1.60% | +1.71% | 7.55 µs |
| H100 | 3,072 × 1,024 | +10.65% | 5/5 | +0.27% | +0.40% | 39.09 µs |
| L40S | 2,048 × 512 | +3.36% | 1/5 | +0.21% | +0.43% | 16.90 µs |
| L40S | 3,072 × 1,024 | +10.65% | 5/5 | +0.11% | +0.17% | 156.67 µs |

¹ Per-pair threshold against tuned direct on **both** GPU events and synchronized wall time. Positive numbers favor the original implicit reader. These are median paired speedups and median paired time differences. [All five ratios, observed ranges, wall times and sensitivity without the first trial](results/headline.csv).

![T8 reader against three baselines on three GPUs](three_gpus.png)

**Scope.** These new measurements cover a BF16 expert path from ordered top-8 IDs through alignment, gate/up, SwiGLU, weighted down projection and reduction. All paths use the same downstream Triton GEMM family. We replayed real [Qwen3.5-35B route IDs](../qwen35_validation/results/capture/cases.jsonl) from steps 64 and 128 on synthetic activations, scores and weights. The [35B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json) and [122B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/blob/main/config.json) configurations share 256 experts and top eight. We changed matrix dimensions while holding routes fixed. No pretrained 122B inference, real 122B routing, model sharding or new serving runs are implied. SGLang here means its selected alignment algorithm followed by our common GEMMs. The earlier automatic-vLLM results belong to a separate study below.

## 1. Which prior methods are competitive?

### Metadata alone at T8

| GPU, 35B dimensions | vLLM native forced grouping | PhaseMoE builder | SGLang selected CUDA | SGLang forced pairwise | Direct descriptor fill |
|---|---:|---:|---:|---:|---:|
| RTX 4060 Laptop | 20.85 | 12.37 | **7.18** | 23.99 | 3.10 |
| H100 | 4.16 | 1.75 | **1.67** | 3.48 | 0.91 |
| L40S | 3.83 | 1.52 | **1.43** | 3.55 | 0.78 |

GPU µs per descriptor, common row tile 16, same late routes. The final column supplies a count for direct or implicit execution and performs no grouping. The other columns build a usable grouped schedule. All stages are charged in the full expert-path test.

Our builder improves on the native E256 two-launch implementation. The strongest competing writer is the single-block histogram used by [SGLang at T8](prior_art/PRIOR_ART.md). Choosing only its pairwise fallback would have reversed the ranking. At the H100 and L40S scale the explicit scheduling margin can be under a tenth of a microsecond. Single-launch construction was already available elsewhere.

### Novelty and what FlashInfer runs

[FlashInfer PR 7194](https://github.com/flashinfer-ai/flashinfer/pull/7194) predates this repo's owner implementation. Its [Frost membership helper](https://github.com/flashinfer-ai/flashinfer/blob/cc586412126e42b3a42fd7b2523a0d2f2c320363/flashinfer/fused_moe/backends/frost_low_latency/tc/route_members.py#L9-L52) compares live routes inside the projections, elects leaders and forms bounded groups. Our reader uses the first slot for each expert and one sparse row lane per token. **We cannot claim first invention of on-the-fly expert grouping.** A useful contribution could be extending the technique to the vLLM Triton path for BF16 top-8 shapes, with evidence for when to enable it.

The [grouped Frost tensor-core eligibility checks](https://github.com/flashinfer-ai/flashinfer/blob/cc586412126e42b3a42fd7b2523a0d2f2c320363/flashinfer/fused_moe/backends/frost_low_latency/runner.py#L536-L602) exclude SM89 and require top-10 for the examined 2,048 × 512 Hopper shape. We made no head-to-head Frost claim. [Frontier source review](FRONTIER.md) covers both Frost and the different CuTeDSL automatic path, plus TensorRT-LLM, persistent kernels and distribution-aware dispatch.

### What the earlier real-model runs establish

We [reduced the raw historical records again](archived/README.md). At T8 on 100 + 80 pretrained Qwen blocks, implicit beat **unchanged** Triton by 8.84% and 9.63%. Against **tuned direct** it gained 5.61% and 4.45%. Against automatic CuTeDSL it trailed slightly with the shipped tile (0.9954× and 0.9976×) and led with the selected tile (1.0180× and 1.0234×). The automatic comparison depends on tuning. The previous serving output and tail caveats [remain in force](../qwen35_validation/README.md). No new SG or Frost serving result was measured.

## 2. What explains the gains?

With 8×8 routed assignments, direct execution can issue weight work 64 times. The late sample averaged 56 distinct experts. All eight rows for an expert fit in one 16-row tile, so grouping can eliminate 8 of 64 useful weight-tile operations per output stripe. Wider weights make redundant work more expensive. The two shapes store 6 and 18 MiB per unsharded BF16 expert. The per-expert footprint triples. A GPU need not read those bytes from DRAM on every use.

- **Overlap intervention.** At 35B dimensions on H100, speedup of implicit over direct was 1.011× for disjoint routes, 1.056× for late routes, 1.114× for first-step routes and 2.074× when all eight tokens chose the same eight experts. Corresponding L40S ratios were 0.998×, 1.034×, 1.080× and 3.931×. The endpoint controls are stress cases.
- **[Measured memory traffic](HARDWARE.md).** In a separate archived H100 synthetic sample, 54 distinct experts reduced projection reads from 761.2 MB to 679.7 MB grouped and 679.5 MB implicit. The latter two are effectively equal. L40S reads fell while writes rose. There is no evidence of a unique DRAM advantage for implicit ownership here.
- **[New 4060 CUPTI activities](results/activities.csv).** On one step-64 T8 input, the common 16×64×128 tile spent about 1,132 + 758 µs in direct FC1 and FC2, 981 + 668 µs with SGLang alignment and 991 + 730 µs with ownership. Saving alignment can be overwhelmed by a slower reader. These single-input stage medians illustrate a mechanism. They are separate from the primary rankings. No new local NCU hardware counters are claimed.
- **[Generated instructions and workload counts](READER.md).** At 35B dimensions and 64 output columns per tile, the reader discovers peers 3,072 times across the two projections. About 83% of productive tiles serve singletons across the held-out decode histograms. Repeated membership discovery, barriers, gather instructions and different tile layouts can matter even though the IDs occupy only 256 bytes.

### Did a more specialized reader fix it?

I ran a separate [two-ballot reader](ballot.py) for live T8. Each warp votes twice on 32 IDs, elects the first matching slot, and decodes eight token masks. This replaces the generic reductions and gather in the assignment prefix. A second control caches the immutable padded-count scalar outside graph capture. Direct and original implicit paths get the same caching control. All paths read changing route IDs.

| 35B dimensions, common 16×64×128 tile | Ballots only vs implicit | Cache only vs implicit | Both vs implicit | Both vs SGLang alignment |
|---|---:|---:|---:|---:|
| RTX 4060 Laptop | +3.98% | +0.69% | +4.68% | −0.50% |
| H100 | −0.28% | +0.50% | +0.79% | +2.09% |
| L40S | 0.00% | +0.10% | +0.20% | +0.41% |

At the selected laptop tile the ballot-only advantage dropped to 1.06%. On H100 the original reader with cached count already tracked the precomputed native schedule within 0.12% at 35B dimensions and 0.02% at 122B dimensions. The free schedule is a diagnostic, not a mathematical lower bound. **The reader has implementation headroom on some tiles. The measurements do not indicate a large hidden Hopper gain from changing peer lookup alone.** A reasonable next test would amortize one lookup over two output stripes and compare with an identically tiled explicit path. Reducing the launch grid could cost parallelism.

## 3. Where is the crossover?

![RTX 4060 execution crossover and cost of changing expert width](local.png)

- **RTX 4060, late traces, 35B geometry.** Tuned direct led through two tokens. At three and four, some grouped methods edged ahead but missed the five-pair threshold. At T6, T7 and T8 the builder beat direct by 9.65%, 11.82% and 13.04%, clearing it each time. Implicit is eligible at T2, T4 and T8 only. It first cleared this gate at T8. T5 was unsampled.
- **H100, real pretrained blocks.** The historical grid makes T7–8 the useful follow-up window. The two primary T8 cohorts passed against shipped Triton. Below T7, the evidence varies by decode position and some same-path controls disagree. [Exact grid, controls and limitations](archived/README.md).
- **Above T8.** The pinned BF16 resident-weight vLLM Triton rule uses direct through 4 × T × K ≤ E. At E256/K8 it already groups at T9. We kept both custom paths out of ineligible cells. Local T9–64 uses synthetic uniform routes. These cells cannot establish a custom-kernel win.
- **No universal winner.** The per-cell map ranks eligible methods and separately requires 1.05× versus every competing method in all five groups on both clocks. None of the 174 tuned summaries met that stronger requirement. Some summaries aggregate other rows. They are not independent experiments.

**Recommendation.** Pursue a narrow dispatch improvement against unmodified vLLM Triton, backed by a fast explicit alternative. Keep implicit as a challenger on T8, especially for the H100. A general replacement for SGLang or FlashInfer would exceed the evidence. A shipping decision needs integrated measurements with current backend dispatch, real padding, accuracy and independent deployments.

[Methods, raw data and reproduction](REPRODUCE.md) · [Full map](results/map.csv) · [All paired comparisons](results/pairwise.csv) · [GPU checks and cost](results/checks.json)

