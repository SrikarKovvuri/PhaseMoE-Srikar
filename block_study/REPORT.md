# Routing overhead in the OLMoE expert block on an RTX 4060 Laptop

**Retain fused metadata followed by grouped GEMM as the fixed PhaseMoE strategy for this experiment.** On synchronized wall time it beat tuned grouped execution by 5% in all three trials on 63 of 82 held-out workloads in eager mode and 24 of 82 under graph replay. Direct indexing had a small-batch advantage over the original grouping pipeline, but never beat fused metadata by 5% in all three trials on any of their 52 shared workloads. Adding the measured token-count policy gave essentially the same latency as always using fused metadata. Locally tuning vLLM erased the apparent large graph advantage over its shipped default. [All workload times and ranges](heldout/workloads.csv) · [Decision summary](heldout/decision.json)

### Complete-block results on changing uniform-random routes

Times are microseconds of synchronized wall latency. Each timing cell is a median of per-seed medians. Ratios are computed within a seed first. This matters particularly at T=1, where absolute latency varied considerably as laptop clocks changed. The full CSV also reports GPU-event latency, the allocating baseline B0, D5, the measured policy and the retrospective oracle.

| Tokens | Eager B | Eager F | Eager B/F (three-trial range) | Graph B | Graph F | Graph B/F (three-trial range) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,578 | 1,201 | 1.386× (1.152–1.393) | 1,296 | 1,139 | 1.121× (1.061–1.138) |
| 8 | 3,243 | 2,654 | 1.172× (1.142–1.229) | 2,679 | 2,582 | 1.029× (1.021–1.041) |
| 32 | 4,425 | 3,995 | 1.108× (1.064–1.140) | 4,049 | 3,807 | 1.072× (1.000–1.079) |
| 128 | 6,930 | 6,503 | 1.068× (1.050–1.076) | 6,537 | 6,401 | 1.026× (1.021–1.037) |
| 512 | 14,648 | 13,900 | 1.026× (1.025–1.054) | 13,940 | 13,893 | 1.003× (0.990–1.019) |
| 2,048 | 44,730 | 44,505 | 1.022× (1.005–1.030) | 44,609 | 44,438 | 1.006× (1.000–1.023) |

![Held-out graph wall speedups by routing overlap and token count, showing three-trial ranges](heldout/graph.svg)

On wall time, F reached the 1.05× / 1.10× / 1.25× bars on **63 / 42 / 15** eager and **24 / 8 / 0** graph workloads. No workload showed a repeatable 5% F regression versus B. D5 crossed 1.05× versus B on 13/52 eager and 4/52 graph workloads, but was at least 5% slower on **35/52 eager and 40/52 graph** workloads across every trial. At T=8 with the same eight experts across tokens, the median graph-event B/D5 ratio was about 0.24×; on maximally disjoint routes it was about 1.02×. The six full first-layer prefill replays had 87–128 tokens. None reached a repeatable 5% graph wall improvement for F. The six eight-token prefixes are a separate control. [All trial latencies and occupancy counts](complete_block.csv) · [Direct crossovers](../direct_indexed/CROSSOVER.md)

### Host dispatch and the value of knowing the route

Training selected direct through T=1 and F thereafter for eager, and F throughout for graphs. Confirmation covered 82 workloads on three new seeds. Giving each workload/seed equal weight relative to its paired B, fixed F used 85.39% of B's eager wall time and 94.87% of its graph wall time. Timed P used 85.44% and 95.05%. The same aggregate gave original eager B0/P ratios of 1.341× for eager P and 1.450× for graph P. The latter includes the move to graph replay. On the 52-workload shared direct domain D5 used 2.72× B's normalized eager and 3.30× B's normalized graph wall latency.

The measured policy was 0.55% above the per-workload/per-trial oracle in eager and 0.41% above it in graph wall time. A retrospective selector allowed to choose once per route family and T improved over one allowed to choose once per T by 0.17% eager and 0.10% graph. An oracle sees measured outcomes and can benefit from timing noise. Distinct overlap can dramatically change **D's** time while making little difference to which method wins once **F** is available. These results provide little budget for a runtime routing classifier on this workload mix. [Frozen rules](../adaptive_execution/frozen.json) · [Per-workload decisions and regret](heldout/decision.json)

The predeclared near-threshold follow-up selected eight workloads and added 60 paired rounds per workload on each of two fresh seeds. None of the eight delivered a 1.05× **policy** graph wall gain in all five trials. For example, T=2 skewed ranged from 0.993× to 1.106× and T=96 skewed from 1.033× to 1.063×. Five of the eight cleared 1.05× in eager wall time across all five trials. At T=256 skewed, the two fresh eager trials both cleared 1.05×, but the five-trial minimum was 1.034×. [Selected cases](raw/close-cases.json) · [Additional paired measurements](followup/workloads.csv)

## What was timed

The input is a BF16 token matrix and the top eight distinct expert IDs and original routing probabilities for each token. All 64 experts have BF16 gate, up and down weights with hidden width 2,048 and intermediate width 1,024. Timing ends after the weighted sum in token order. The router, attention and model-level generation are outside these measurements. Synthetic expert weights are used for the timed projections, including route replays.

B is tuned grouped execution with preallocated workspaces. F changes preparation alone and uses B's exact grouped compute tiles. D5 drops preparation, maps each assignment directly to an expert and uses tuned Tensor Core projections. P makes its choice on the host immediately before submission. Eager comparisons include the complete call. Each graph captures the complete strategy and reuses the same addresses when IDs, probabilities and activations change. B0 is the archived allocating grouped implementation. [Measurement boundaries and commands](REPRODUCE.md)

## Where the time goes

- At T=1, precomputing everything about routing reduced the full changing-route graph's device interval by 69–78 µs across the three trials. Eager host submission fell from 255 to 80 µs, while the graph host call stayed around 13–14 µs either way. Kernel time and host overhead both matter. At T=512 the graph headroom was just 1.015–1.032×. [B0–B4 and stage timings](SCALING.md)
- At one assignment per expert, increasing the active count from 8 to 64 raised grouped down projection from 181 to 1,335 µs. With 32 active experts, increasing each expert from 16 to 17 assignments raised it from 717 to 1,164 µs. The second row tile revisits the same 4 MiB down matrix. At fixed E=32 and 384 assignments, skew changed the number of useful tiles from 32 to 41–44. Complete-block time rose from 2.18 to 2.94 ms. [Controlled scaling and analytical metrics](SCALING.md)
- F replaces the preparation chain with one single-block Triton kernel through T=8, one CUDA warp-based kernel at T=12–64, or two hierarchical Triton kernels at the larger trained sizes. Under graph replay with changing routes between replays, T=1 isolated preparation fell from 71.81 to 6.78 µs and T=2048 from 311.04 to 26.88 µs. Isolated repetitions share an input inside a replay. Each end-to-end graph below performs exactly one preparation. [Metadata trials and frozen choices](../metadata_fusion/README.md)
- D5 beats its default-tile, preallocated one-token D0 control by 90–95 µs in graph event time. Reducing the grid from 64 to eight rows saved 15–31 µs alone. Replacing only the expert lookup in D2 regressed. Dropping packing and changing row ownership in D3 saved 83–86 µs over D2. The combine simplification and tuned D5 tiles saved much less. These increments depend on the preceding variant. [D0–D5 ablation](../direct_indexed/README.md)
- A follow-up searched 16- and 32-column direct tiles at T=1/2. Only the T=1 gate qualified on training. The frozen 32-column gate beat D5 by 2.2%, 5.5% and 2.2% in graph event time on fresh seeds. Against F, graph wall ratios ranged from 0.970× to 1.009×. Its eager event advantage over F ranged from 1.063× to 1.111×, but its minimum eager wall ratio was 1.048×. The primary policy and configuration retain their original freeze. [Follow-up decisions and raw rounds](../direct_indexed/NARROW_TILES.md)

## How much a production comparison changes the answer

The shipped vLLM 0.11.2 wheel had no device-specific BF16 configuration for the 4060 Laptop. At T=128 its contract-matched adapter took 2.065× as long as B in the initial graph test. After a nine-configuration search on separate seeds, the adapter took **0.908× as long as B**. Compiler, weight conversion and graph setup were outside both warm timing intervals. The public framework entry point loaded the saved device configuration and agreed bit-for-bit with the native stock-kernel harness on all 30 input states. [Production experiment, configurations and paired raw runs](../production_baseline/README.md)

Stock vLLM weights down-projection accumulators before the BF16 store. PhaseMoE multiplies each rounded BF16 projected assignment by its weight during FP32 combination. Stock passed tolerance while differing in roughly 60–65% of BF16 output elements. The contract-matched adapter matched the baseline bit-for-bit in all 30 comparisons. At one token, F's three eager event speedups over this adapter ranged from 1.119× to 1.454×. The graph range was 1.042×–1.101×, below the required 1.05× in one trial. At T=8/32 the graph times were within about 2%. At T=128/512 the tuned adapter won. [Public API and contract-matched measurements](../production_baseline/README.md)

Three further independent trials (37/53/71) timed the actual host-dispatched policy beside the tuned adapter and stock public API. At T=1, adapter/P was **1.127–1.143× in eager wall time** and **1.023–1.054× in graph wall time**. The graph event ratio was only **1.024–1.049×**. No tested size cleared the all-trials graph threshold over production. At T=128/512 the tuned adapter was consistently faster than P. [Fresh paired samples](../production_baseline/raw/policy_confirmation.json.gz)

## Numerical contract

All **1,296** primary held-out output checks matched the original grouped computation bit-for-bit, passed the staged BF16 comparison, and passed the independent unrounded FP32 criteria at the standard input scale. B and F also matched each other exactly on every graph input state. [Complete primary record](raw/confirm.json.gz)

Preparation tests independently verify stable packed order, its inverse, per-expert counts, exclusive offsets, tile ends and empty experts. Replaying a graph after changing routes and poisoning reusable outputs caught a histogram-padding error before the frozen sweep. D0–D5's 148 held-out checks all matched historical grouped bit-for-bit and passed the staged BF16 reference. Eleven scale-4 checks across T=1 and 8 failed against the unrounded FP32 oracle with the same failures in the historical grouped computation. The maximum absolute discrepancy was 0.0550. The recorded tolerances remained atol=0.02, rtol=0.03 and relative L2≤0.01 throughout. [Metadata checks](../metadata_fusion/test_fused.py) · [Direct stress results](../direct_indexed/README.md)

## Reproduction and scope

The Windows driver recorded software power limiting in 252/322 samples and software thermal slowdown in 11/322 samples during the sampled portion of the primary run. Hardware thermal slowdown appeared in zero samples. Core clocks spanned 390–1,890 MHz, memory clocks 6,001–8,001 MHz and temperatures 57.8–69.2 °C. Host-side checkpoint download and disk activity overlapped some timings. The GPU measurements were serialized within this study. The samples cannot assign a particular slowdown to an individual paired round. [Throttle flags and free memory](raw/confirm-power.csv) · [Full-run telemetry](raw/confirm.json.telemetry.csv)

Nsight Compute 2025.1.1 attached to the WSL process, but the driver denied access to hardware counters with `ERR_NVGPUCTRPERM`. The footprint and achieved-throughput discussion uses analytical bytes and measured elapsed time. Actual DRAM reads, L2 hits, Tensor Core utilization and hardware occupancy remain unmeasured. [Counter command and driver response](../production_baseline/raw/nsight_compute.json)

Use the published frozen tables for replication. Refit from the training records alone to reproduce threshold selection. Raw rounds include the paired order, device-event, synchronized-wall and CPU-submit intervals. Medians and trial ranges below refer to paired within-trial ratios unless otherwise specified. Device timings here characterize one mobile GPU, one precision/layout contract and a supplied-routing block. They cannot establish end-to-end token throughput or performance on datacenter GPUs. [Reproduction commands](REPRODUCE.md) · [GPU snapshot](raw/device.txt)
