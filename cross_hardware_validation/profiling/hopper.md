# H100 • What the grouping experiment isolates

**The clearest opportunity is E256/T8 uniform routing.** Implicit grouping saved 13.03 µs per complete block against automatic vLLM in this first 25-seed run. Only 0.71 µs separated it from the standalone builder at matched Triton geometry. On pretrained OLMoE, both the two-token and eight-token savings against automatic execution were under 1 µs.

| Workload | Cases | Automatic µs | Tuned Triton A µs | Grouped B µs | Builder C µs | Implicit D µs | Integrated E µs | Automatic / D, event · wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OLMoE T2 | 60 | 87.270 | 86.663 | 94.571 | 87.152 | 86.568 | 91.865 | 1.0081× · 1.0073× |
| OLMoE T8 decode, layer 0 | 10 | 158.915 | 167.421 | 167.125 | 159.862 | 158.702 | 164.080 | 1.0013× · 1.0015× |
| Synthetic E256/T8 uniform | 25 | 274.596 | 281.875 | 265.673 | 262.354 | 261.571 | — | 1.04980× · 1.04715× |

The [primary results](../results/h100/kernel/summary.csv) use means of case medians from randomized whole-block CUDA Graph replays. E supports the 64-expert router only. [All 6,166 numerical checks](../results/h100/kernel/audit.json) passed, including development and alternate inputs. The 60 T2 inputs retained their Phase 1.5 routes.

The [factory](../results/h100/kernel/factory_real_64_0.json) selected **FlashInfer CuTeDSL** on this [H100 80 GB HBM3](../results/h100/kernel/runtime.json). This is the production denominator. A second factory restricted execution to Triton. Both consumed the same trained weights or synthetic bank and BF16 hidden states. Each factory retained its own physical weight layout. The [runner](../benchmarks/kernel/device.py) let FlashInfer autotune on development inputs. All applicable Triton arms searched the same eight tiles per shape. A is the frozen development winner. The separate Triton comparison in `summary.csv` uses the faster of shipped and tuned A per case and clock.

## What survives identical expert geometry?

The suffix m fixes M, N, K, warp count and stage count to A's choices. All timings below are GPU µs. The last three columns partition the change within Triton. A negative saving is a regression.

| Workload | A | Bm | Cm | Dm | A − Bm | Bm − Cm | Cm − Dm |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMoE T2 | 86.663 | 94.748 | 87.183 | 86.934 | −8.085 | +7.565 | +0.249 |
| OLMoE T8 | 167.421 | 167.107 | 159.973 | 158.802 | +0.314 | +7.134 | +1.171 |
| E256/T8 uniform | 281.875 | 265.267 | 262.243 | 261.531 | +16.608 | +3.025 | +0.712 |

- **T2.** The Triton shortcut runs one row tile per assignment. Grouping reduces useful M tiles from 16 to 14.17 on average. Native alignment costs enough to wipe out the gain. Dm trails A by 0.27 µs. Independent tuning moves D ahead of A by just 0.096 µs. Fusing schedule preparation into the parallel router saves 0.47 µs against the same parallel router plus a separate builder, but E still trails automatic execution by 4.59 µs.
- **Real T8.** Triton already groups the 64 assignments across 28.2 active experts on average. A and Bm execute identical expert binaries. The builder recovers 7.13 µs from native alignment. The apparent A/D speedup of 1.055× depends on the development tile. Shipped Triton averaged 160.12 µs and the per-case Triton control 159.55 µs. D reaches just 1.0053× against that stronger control. The [development search](../results/h100/kernel/selection_real_t8.json) favored A's selected geometry 140.64 to 143.17 µs on two inputs. That ordering reversed on confirmation.
- **E256/T8.** The direct shortcut applies at `4 × 8 × 8 = 256`. Grouping reduces useful M tiles from 64 to 57.36, a 10.38% reduction. Forced native grouping accounts for 16.61 of the 20.34 µs matched A-to-Dm gain. Dm saves another 0.71 µs over Cm, with an [exploratory 95% seed-bootstrap speedup interval](../results/h100/kernel/intervals.csv) of 1.0021–1.0033×. Changing D's pipeline depth after development tuning shifts its mean by just 0.04 µs.

These are controlled algorithm comparisons. The automatic backend already builds grouped index maps. Even on the three **disjoint** E256 controls, D delivered 1.0497× against automatic execution and 1.0001× against the Triton control. With **identical** routes, D achieved 2.568× against the Triton control and regressed to 0.969× against automatic execution. These extremes rule out attributing the entire production gap to newly recovered expert reuse.

## Generated Triton instructions

[Instruction collection](instructions.py) intercepted the code objects returned by separate untimed launches and recorded PTX and cubin hashes, instruction samples and `nvdisasm` counts. All inspected expert launches targeted `sm_90a`, with `SWAP_AB`, `USE_TD`, `USE_TMA_A` and `USE_TMA_B` false. This agrees with the [pinned vLLM BF16 launcher](https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/vllm/model_executor/layers/fused_moe/fused_moe.py#L877-L1079). The [owner patch](../../retest_vllm/01_direct_grouped/owner.py) replaces the assignment lookup before the matrix loop. At T8 the [reader](../../implicit_grouping/03_generalized_owner/reader.py) finds one matching slot per token and the lowest slot owns the expert computation. Other slots exit. Both projections repeat the lookup.

| Captured comparison | M×N×K | Warps / stages | Shared KiB per block | Registers/thread FC1, FC2 | Static LDGSTS / HMMA per projection |
|---|---|---|---:|---|---|
| [T2](../results/h100/kernel/instructions/real_t2_shared.json) A, Dm | 16×64×128 | 4 / 3 | 40 | 64, 64 | 30 / 16 |
| T2 tuned D | 16×128×64 | 8 / 3 | 36 | 58, 56 | 15 / 8 |
| [Real T8](../results/h100/kernel/instructions/real_t8.json) A, Dm | 16×128×64 | 8 / 3 | 36 | A 56, 58 · Dm 56, 56 | 15 / 8 |
| [E256/T8](../results/h100/kernel/instructions/e256_t8_uniform.json) A, Dm | 16×64×128 | 4 / 3 | 40 | 64, 64 | 30 / 16 |
| E256/T8 tuned D | 16×64×128 | 4 / 4 | 60 | 64, 64 | 40 / 16 |

All these binaries report zero spills. At the matched E256 geometry, A and Dm both use 30 static `cp.async.cg.shared.global` copies lowered to `LDGSTS.E.BYPASS.128`, 16 `LDSM.16.M88.4` and 16 `HMMA.16816.F32.BF16` instructions per projection. The PTX uses `mma.sync`. The wider 128-column tile uses 12 bypass copies and three `LDGSTS.E.64` copies. There is no observed switch to TMA or warpgroup MMA in the Triton comparisons.

The matched E256 owner adds six `SHFL.BFLY` per projection. Static barriers rise from 5/5 to 11/13 in FC1/FC2, even though its registers and shared bytes match A. Bm and Cm use identical grouped FC1 and FC2 cubins with hash prefixes `3e66d20d` and `a1d098f1`. This isolates the change in metadata preparation. Static counts describe compiled code, while actual work depends on loop iterations and early exits.

## Automatic Hopper execution

The [vLLM adapter](https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/vllm/model_executor/layers/fused_moe/experts/flashinfer_cutedsl_sm90_moe.py) selects deterministic expanded output with `use_fused_finalize=False`. FlashInfer 0.7.6.post1's `fused_moe/cute_dsl/sm90_fused_moe.py` sorts route indices, gathers activations in FC1, fuses SwiGLU, runs FC2, then unpermutes and combines expert outputs. The Hopper gather kernel source describes asynchronous row copies for activations and TMA weight loads. The finalize kernel source describes TMA for both operands and fixed-order reduction in the subsequent unpermute step. Trained weights use a 32-column up/gate interleave.

| [Captured tactics](../results/h100/kernel/factory_real_64_0.json) | FC1 M×N | FC2 M×N | FC2 cluster | CUPTI FC1 / FC2 shared bytes |
|---|---|---|---|---:|
| Real T2 | 64×128 | 64×128 | 1×1 | 214,016 / 216,064 |
| Real T8 | 64×256 | 64×64 | 1×2 | 222,208 / 224,256 |
| [E256/T8](../results/h100/kernel/factory_synthetic_256_0.json) | 64×128 | 64×64 | 1×1 | 214,016 / 224,256 |

Both production projections used 256 threads and 232 registers per thread. Their grids were 1×1×132, except real T8 FC2 at 1×2×66. The [E256 trace](../results/h100/kernel/profiles/e256_t8_uniform.json.gz) shows 2,048 launched Triton blocks per projection at A's tile. On that seed, 54 active experts require only 1,728 useful Dm blocks. CuTeDSL maps work onto a different grid and fuses the activation. Exact geometry matching across these backend families is unavailable.

**Evidence limit.** The [CuTeDSL archive](../results/h100/kernel/instructions/cute.json) records hashes, symbols and counts for two distinct PTX files. The FC1 entry name matches all 20 production replays across four traces, including tactics with different tile widths. The retained FC1 code contains `cp.async.cg`, bulk 3D tensor transfers and `wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16` operations. Symbol agreement alone cannot identify which specialization generated that file. The saved FC2 entry ends in `Src1819201__0`, whereas all 20 live FC2 symbols end in `Src1409601__0`. The saved FC2 multicast and WGMMA instructions cannot be assigned to the live FC2 launches. There is no corresponding verified CuTeDSL SASS record.

## Where to look next

The [four CUPTI samples](../results/h100/kernel/profiles/) each contain five diagnostic replays per arm. The first `nvjet_sm90` launch is consistent with the gate projection. Automatic execution then launches top-k, route indices, fused FC1, FC2 and unpermute. Triton D uses seven launches including the scalar descriptor fill, separate SwiGLU and `moe_sum`.

| Input | Auto FC1 + activation / FC2 µs | Auto unpermute / D reduction µs | Auto / D profiled sums µs | Auto / D unprofiled events µs |
|---|---:|---:|---:|---:|
| T2, all eight shared | 26.24 / 14.98 | 16.64 / 2.02 | 71.04 / 56.16 | 57.49 / 61.07 |
| T2, disjoint | 48.24 / 26.53 | 15.00 / 1.94 | 102.47 / 85.44 | 96.22 / 96.45 |
| Real T8, 18 active | 61.89 / 31.26 | 14.88 / 2.08 | 121.57 / 99.52 | 118.45 / 112.75 |
| E256/T8 seed 301, 54 active | 156.10 / 80.35 | 26.56 / 2.62 | 275.71 / 238.40 | 259.97 / 250.18 |

The unpermute stage merits isolated measurement. It performs a different gather and weighting operation from Triton's sum. Profiler perturbation matters here. For the fully shared T2 example even the ordering reverses between the diagnostic sums and unprofiled events. The 23.94 µs E256 reduction difference cannot be counted as recoverable latency. The activation layouts, bank packing, cache histories and grid schedules all differ. These traces alone establish neither actual DRAM savings nor the limiting hardware resource.

To reach 1.05× against automatic vLLM on average, D would need another **3.45 µs on T2** or **7.35 µs on real T8** in GPU time. On E256 uniform it missed the event target by 0.051 µs and the wall target by 0.747 µs. Only 9/25 seeds passed both clocks. The exploratory 95% intervals are 1.0472–1.0524× for events and 1.0446–1.0497× for wall time. This is evidence for a targeted E256 investigation. The pretrained data provide little support for replacing the automatic Hopper path.
