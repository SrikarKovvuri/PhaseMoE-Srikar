# Why the eight-token Qwen kernel wins on H100

| Distinct experts out of 64 assignments | Stock A, µs | Fresh autotune G, µs | PhaseMoE Y, µs | A/Y | A − Y, µs | Grouping off D, µs | D − Y, µs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 62 | 170.624 | 170.560 | 155.616 | 1.096× | 15.008 | 155.232 | −0.384 |
| 54 | 153.024 | 152.704 | 140.992 | 1.085× | 12.032 | 155.040 | +14.048 |
| 19 | 78.368 | 78.112 | 69.440 | 1.129× | 8.928 | 121.472 | +52.032 |

**At 62 distinct experts, PhaseMoE saves 15.0 µs even though grouping buys essentially nothing.** Just two assignments repeat an expert. Most of the advantage remains after giving stock a free route map and the same weighted sum. With only 19 distinct experts, 45 assignments repeat an expert. There, switching off grouping inside PhaseMoE costs 52.0 µs and makes it slower than stock. FlashInfer already groups experts, so that 52.0 µs is a separate comparison.

[Explore the actual launches offline](results/explore.html) · [Event and wall medians](results/latency.csv) · [Paired comparisons](results/comparisons.csv) · [First GPU capture](results/cupti_timeline.csv) · [Second GPU capture](results/east_timeline.csv)

![CUPTI kernel lifetimes on the least shared case and unprofiled control measurements](results/profile.png)

Open the HTML locally in a browser. Choose **Complete MoE block** to match the table above. **Routed experts** isolates the projections and reduction with the token IDs and scales already supplied. Choose **PhaseMoE · grouping off** to compare the same tile and arithmetic with and without duplicate suppression.

## What was measured

We replayed three actual held-out layer 0 inputs from the [180-case study](../t8_parity/README.md) on NVIDIA H100 80 GB HBM3. Each has eight live decode rows and eight distinct expert choices per row. The group and step pairs are (3, 16), (0, 64) and (2, 1), respectively. These are illustrative cases with different inputs, not an estimate of how often each case occurs. They cannot establish an exact crossover.

The table uses medians of 71 shuffled CUDA Graph rounds per input, without a profiler. The complete MoE block includes the original router and shared expert. Every arm produced bit-identical BF16 output to the reference for each captured full and routed graph. The [reducer](analyze.py) matches input fingerprints, IDs and router weights against the original archive. These are repeated measurements on three fixed inputs, so the rounds do not represent 213 independent requests.

- **A** uses the archived FlashInfer CuTeDSL SM90 tactic selected by vLLM for the original run, pinned here via the autotuner. **A2** recaptures it and differs by at most 0.128 µs in full-block event medians.
- **G** lets the same backend autotune again. The FC2 cluster changed from (1, 1) to (1, 2). Y beat both A and G in all 71 event rounds on each input. A separate [automatic-only baseline run](results/auto_comparisons.csv) also favored Y by 15.168, 12.096 and 8.512 µs. Its A is unpinned.
- **Y** is the [frozen PhaseMoE implementation](../t8_parity/fused.py). Stock-to-Y synchronized wall medians fell from 185.084 to 170.054, 167.444 to 155.283 and 92.442 to 83.302 µs.
- **D** uses [the same 64 × 8 projection tile](direct.py) with one live destination per assignment. Every assignment independently computes its tile, including duplicates. This isolates the net effect of checking ownership and sharing the tile. It does not benchmark a separately optimized singleton kernel. Y won 27/71, 71/71 and 71/71 event rounds against D.

This is a layer replay. The [full-model serving results](../t8_parity/README.md) measured +7.91% and +5.17% throughput at concurrency eight. Those deployments had mixed first-token latency and incomplete response agreement. This study neither profiles the whole server nor compares against grouped FROST.

## Where the time goes

For each output tile, PhaseMoE launches programs for all 64 possible assignments. Two warp ballots find every slot that chose the same expert. Only the first matching slot proceeds to the weight loads. It can serve up to eight tokens in one tile because top-8 IDs are unique within a token. It writes back to the original slots, avoiding a separate route-map launch. FC1 computes the gate and up projections with FP32 SwiGLU before BF16 rounding. FC2 produces BF16 slot outputs. The third kernel accumulates the weighted sum in slot order with FP32 fused multiply-add.

On the 62-expert case, stock launches four routed kernels and PhaseMoE launches three. In the first CUPTI capture the median FC1 lifetimes were 94.369 and 87.073 µs, and FC2 lifetimes were 49.921 and 45.792 µs. Stock's weighted sum lived for 21.888 µs but began while FC2 was still running. Summing stock's lifetimes gives a median 169.313 µs while the median first-start to last-finish span is **149.826 µs**. Overlap can include dependency waits. The timeline alone cannot tell us how much latency each change saves.

We therefore made three sequential changes and measured the complete block with profiling off. Each entry below is a difference of medians along that path.

| Experts | A → M, give stock a free map | M → B, replace the weighted sum | B → Y, replace remaining projection path | Total |
|---:|---:|---:|---:|---:|
| 62 | 2.848 µs | 2.368 µs | 9.792 µs | 15.008 µs |
| 54 | 2.816 µs | 2.464 µs | 6.752 µs | 12.032 µs |
| 19 | 3.328 µs | 2.752 µs | 2.848 µs | 8.928 µs |

**M** precomputes stock maps for this exact input. Reusing them on changing routes would be incorrect. **C** swaps only the weighted sum, and **B** does both. With 62 experts, changing the reduction first (A → C) saves 2.848 µs and then caching the map (C → B) saves 2.368 µs. The order matters. The last 9.792 µs, about 65% of the original margin, includes projection geometry, ownership, layout, activation and synchronization differences together. The D control rules out a large grouping benefit on this input. These controls cannot isolate a single GPU instruction or prove an HBM bandwidth saving.

## What Nsight recorded

The first and second CUDA captures each contain 3,456 kernels in 432 tagged replays. The median routed spans at 62 experts were 149.826 → 134.530 µs and 149.599 → 134.751 µs respectively. Compare the uninstrumented routed event medians of 155.264 → 140.000 µs. Use the uninstrumented results for speedups.

- **Nsight Systems** captured the 432 host NVTX intervals in the second capture. Direct CUDA tracing failed with a GPU timestamp conversion error, including with Systems 2026.5.2. The [exporter](export_nvtx.py) retains the measured host timestamps and labels in `east.zip/nvtx.csv`. Native reports include private process environment data and stay outside Git.
- **NVIDIA CUPTI** via PyTorch Profiler recorded the GPU nodes in both captures. The reducer matches the second capture to the Nsight intervals by unique tag and order. It never subtracts timestamps across clock domains. [First launches](results/cupti_kernels.csv) · [Second launches](results/east_kernels.csv).
- **Nsight Compute** failed driver initialization with `LibraryNotLoaded`, including with Compute 2026.4.1. There are no valid HBM, occupancy or stall counters for these runs. [Tool probes](results/instruments.zip) and failed attempts are retained. A counter-enabled H100 host would be needed to distinguish memory traffic from instruction and scheduling effects.

The [RTX 4060 Nsight Compute follow-up](COMPUTE.md) captured 54 launches with
the original routing IDs and synthetic tensors. Grouping reduced projection DRAM
reads by 53.4% with 19 experts and 2.1% with 62, compared with the direct
PhaseMoE control. H100 hardware counters remain unavailable.

## Reproduction

From the repository root, use Python 3.11+ and Matplotlib. These commands are offline. The tests rebuild the CSV tables in a temporary directory.

```bash
python -m unittest t8_nsight.test_analysis
python t8_nsight/analyze.py
python t8_nsight/plot.py
python t8_nsight/viewer.py
```

The [ledger](results/ledger.json) records archive hashes. [matched.zip](results/matched.zip) holds the initial automatic run, [frozen.zip](results/frozen.zip) the pinned and retuned runs plus the first CUPTI trace, and [east.zip](results/east.zip) the second trace and filtered NVTX export. The ZIP files contain per-round measurements or raw trace events and tool logs. The viewer needs no network connection.

To repeat on a compatible Linux H100 host, follow the [Qwen data preparation](../qwen35_validation/REPRODUCE.md) and [original environment](../t8_parity/REPRODUCE.md). The runs used PyTorch 2.14.0+cu132, Triton 3.8.0, vLLM 349acd674 and FlashInfer 0.7.6.post1. Mount the original weights under `/weights/model` and the captured states under `/states`. Use a fresh output directory, keep Python assertions enabled and protect raw profiler files as private.

```bash
mkdir out
python -m t8_nsight.target events
nsys profile -t nvtx -s none --cpuctxsw=none -o out/ranges python -m t8_nsight.target ranges
nsys export --type sqlite -o out/ranges.sqlite out/ranges.nsys-rep
```

[cloud.py](cloud.py) records the full CUDA-trace and hardware-counter commands and their probes. Running `python t8_nsight/cloud.py` with the Modal SDK installed only builds a local package. Paid execution requires the original volumes, an explicit run flag and budget headroom. New captures go in ignored `.private/`. Never publish a native report or its full SQLite export. For a ranges capture, use `python t8_nsight/export_nvtx.py private.zip filtered.zip` and review the remaining logs before sharing.
