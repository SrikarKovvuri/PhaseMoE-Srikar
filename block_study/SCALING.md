# Grouped MoE baseline and active-expert scaling

At one token, making all routing metadata free saved 69–78 µs on the
complete grouped CUDA Graph as routes changed between calls. At 512 tokens
the graph speedup was 1.015–1.032× across three trials, below the 1.05×
target. On the grouped projections, the first row tile for each expert was
expensive. At 32 active experts, down took 640–651 µs at 1–8 assignments
per expert. Going from 16 to 17 assignments per expert added a second tile
and increased down from 717 to 1,164 µs. Gate/up and the complete block
showed the same boundary.

## Complete supplied-routing baseline

Numbers are microseconds per block on the RTX 4060 Laptop. Cells are medians
of three trial medians. Each trial used a different seed, one full shared
768 MiB synthetic expert bank, warmup, randomized paired order and one
stream. The first table uses changing inputs and routes. For the precomputed
controls, the harness installed the correct metadata for each change before
starting the clock. B1/B2 rebuilt it every call. These are graph **replays**
with stable addresses. Router logits/top-k, attention, model loading
and copying the next inputs into place are outside all timed boundaries.
[Measurement harness](baselines.py) · [Per-trial medians](baselines.csv)

| T | Original eager B0 | Tuned old eager | Tuned preallocated eager B1 | Full graph B2 | Free metadata eager B3 | Free metadata graph B4 |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 920 | 891 | 743 | 593 | 552 | 521 |
| 8 | 3,231 | 3,287 | 2,967 | 2,486 | 2,482 | 2,391 |
| 32 | 4,715 | 4,682 | 4,398 | 4,010 | 3,773 | 3,735 |
| 128 | 6,534 | 6,790 | 6,266 | 5,921 | 5,706 | 5,666 |
| 512 | 14,904 | 14,103 | 13,346 | 12,678 | 12,739 | 12,494 |
| 2,048 | 51,996 | 44,576 | 43,777 | 43,492 | 42,268 | 42,563 |

Nine grouped configurations competed on graph event latency using training
seeds 101 and 202. The T=1 selection was M16/N64/K64 with combine width 64.
T=8/32/128 selected the historical M16/N64/K32 and combine width 32. T=512
selected M32/N64/K64, width 64. T=2,048 selected M32/N128/K32, width 128.
All had four warps. Timed arms with identical selected tiles can differ between
trials due to order, route, clocks and host scheduling. Capture plus an untimed
warm invocation took 4.9–14.3 ms for B2 at T=1 and 45–52 ms at T=2,048.
Training also records first invocation times, which can include a disk compiler
cache hit. [Training record and configurations](raw/tune.json.gz)

### Optimistic gain from eliminating metadata

Each range is the minimum–maximum of the three *within-seed* CUDA-event
ratios. The denominators B3/B4 retain the same projection and combine
kernels. A practical builder consumes time and may disturb compute scheduling
or caches. These controls establish the opportunity for this fixed boundary.

| T | Fixed eager B1/B3 | Changing eager B1/B3 | Fixed graph B2/B4 | Changing graph B2/B4 |
|--:|--:|--:|--:|--:|
| 1 | 1.323–1.549× | 1.298–1.399× | 1.132–1.133× | 1.131–1.149× |
| 8 | 1.204–1.219× | 1.187–1.227× | 1.027–1.057× | 1.036–1.060× |
| 32 | 1.116–1.184× | 1.159–1.166× | 1.040–1.096× | 1.056–1.080× |
| 128 | 1.124–1.156× | 1.093–1.119× | 1.051–1.058× | 1.044–1.047× |
| 512 | 1.030–1.115× | 1.031–1.066× | 1.005–1.026× | 1.015–1.032× |
| 2,048 | 1.015–1.051× | 1.024–1.041× | 0.999–1.088× | 1.010–1.088× |

Earlier precompute gains include host submission and GPU work. At T=1 with
changing routes, B1/B3 host submission medians were 255/80 µs. The synchronized
wall medians were 796/589 µs. Under B2/B4 the corresponding values were
14/13 µs for submission and 647/585 µs for wall time. The graph still saves
device-timeline time when both arms require a single host replay. Eager CUDA
events include idle intervals between queued operations. Timing alone cannot
allocate the difference among individual allocations, scheduling gaps and GPU
operations.

| T | Metadata graph | Gate/up graph | Down graph | Combine graph | Full graph B2 |
|--:|--:|--:|--:|--:|--:|
| 1 | 78 | 347 | 181 | 14 | 593 |
| 8 | 111 | 1,523 | 875 | 28 | 2,486 |
| 32 | 224 | 2,350 | 1,340 | 70 | 4,010 |
| 128 | 255 | 3,580 | 1,974 | 221 | 5,921 |
| 512 | 231 | 8,367 | 3,947 | 332 | 12,678 |
| 2,048 | 383 | 28,972 | 12,996 | 685 | 43,492 |

Isolated stages were measured separately, each with its own graph replay.
Gate/up was the largest stage at every anchor. Preallocation also changed the
eager path. At T=1, the incremental PyTorch allocator peak fell from 56,320
bytes for the historical tuned call to 1,024 bytes for B1, which retained
55,624 bytes of explicit workspace. At T=2,048 the peaks were 109,316,096
and 415,232 bytes respectively, and B1 retained 109,709,320 bytes. B3's
incremental peak was zero at these sizes. Allocator peaks measure live PyTorch
storage and can include scratch for sorting. A reduction in live allocations
does not measure driver allocation latency. B3/B4 contain three compute
kernels. The earlier CUPTI investigation counted 16 metadata and three compute
kernels for the original grouped pipeline at T=1, 8 and 512. B1/B2 use a
different PyTorch packing sequence and a graph replay can contain multiple
device kernels. [Baseline raw records](raw/baselines.json.gz) ·
[Historical profiler and launch counts](../investigation/reports/investigation.md)

## Fixed-tile scaling

The 348 measurements cover 116 routing cases in three trials. Every grouped
output matched the historical grouped result bitwise. The controlled sweep
fixed M16/N64/K64 across all cases. Each token selected eight distinct
experts. Each trial generated a new assignment pattern with randomized expert
IDs and slot order. Two warmups and seven randomized samples per variant
covered gate/up, down and complete execution in eager and graph modes.
The following latencies are graph-event medians across trial medians.
[Generator and cost model](scaling.py) · [All scopes, clocks and seeds](scaling.csv)

![Graph down-projection latency with ranges across three trials. At one assignment per expert the median rises from 0.18 to 1.34 ms as active experts increase from 8 to 64. At 32 active experts the latency steps up when occupancy requires a second or third row tile.](scaling.svg)

### Active experts at one assignment each

| Active experts | Down footprint (MiB) | Gate/up (µs) | Down (µs) | Down per expert (µs) | Block (µs) | Useful row grid |
|--:|--:|--:|--:|--:|--:|--:|
| 8 | 32 | 349 | 181 | 22.7 | 604 | 12.5% |
| 16 | 64 | 643 | 326 | 20.4 | 1,032 | 25.0% |
| 24 | 96 | 982 | 493 | 20.5 | 1,537 | 36.9% |
| 32 | 128 | 1,291 | 651 | 20.4 | 2,006 | 49.2% |
| 48 | 192 | 1,904 | 963 | 20.1 | 2,946 | 72.7% |
| 64 | 256 | 2,730 | 1,335 | 20.9 | 4,030 | 95.5% |

Distinct down-weight bytes divided by isolated graph time gave 185–209 GB/s.
The earlier 256 MiB device copy sustained 196 GB/s under its own conditions.
The similar magnitudes, near-linear active-expert scaling and weak latency
response to added assignments *inside a tile* support an active-weight cost
at low occupancy. Individual trials varied, including a 36.8 µs/expert sample
at E=24. Each occupied expert also introduces useful programs, tensor
instructions and address lookups. None of these controls measures actual
DRAM bytes or isolates weight streaming as the sole cost.
[Earlier empirical calibration](../investigation/reports/investigation.md)

### Constant active experts and increasing occupancy

Here all 32 active experts receive the same number of assignments. The down
footprint stays at 128 MiB. Useful tiles U equal the sum of ceil(Mᵢ/16)
over experts. The projected row-grid capacity C is ceil(A/16)+63 for
A assignments. A gate/up grid has 16 output-column tiles per row tile and
down has 32. U/C also gives the useful-program fraction within each projection.
The remaining C−U return before the matrix computation.

| Rows/expert | U / C | Gate/up (µs) | Down (µs) | Block (µs) | Down logical FLOP/byte | Down useful TFLOP/s |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 32 / 65 | 1,291 | 651 | 2,006 | 1.00 | 0.21 |
| 8 | 32 / 79 | 1,335 | 640 | 2,210 | 7.91 | 1.68 |
| 15 | 32 / 93 | 1,330 | 676 | 2,214 | 14.68 | 2.98 |
| 16 | 32 / 95 | 1,349 | 717 | 2,264 | 15.63 | 3.00 |
| 17 | 64 / 97 | 2,265 | 1,164 | 3,656 | 8.40 | 1.96 |
| 31 | 64 / 125 | 2,662 | 1,439 | 4,368 | 15.16 | 2.89 |
| 32 | 64 / 127 | 2,676 | 1,432 | 4,420 | 15.63 | 3.00 |
| 33 | 96 / 129 | 3,424 | 1,818 | 5,517 | 10.83 | 2.44 |
| 64 | 128 / 191 | 4,933 | 2,681 | 7,950 | 15.63 | 3.20 |

At 16→17 and 32→33, the extra row needs an additional weight traversal for
each expert. More programs perform matrix work, and the new rows underfill
their tile. At 16→17, U/C increases from 34% to 66% **while latency rises**.
Reducing excess programs alone cannot explain this result. The D0/D1
experiment separately measures a safe grid reduction with exactly the same
useful work. At 64 rows per expert, down's effective unique-weight throughput
is only 50 GB/s because each expert now spans four row tiles. Useful
throughput has increased to 3.20 TFLOP/s. The data support treating tile
count and within-tile reuse as predictors alongside unique bytes for denser
workloads. [Capacity ablation](../direct_indexed/README.md)

### Constant assignment count and changing overlap

These balanced routes all contain 384 assignments (48 tokens). With fewer
active experts, each expert occurs across more tokens. Mixed distributions
test the same A and E with more or less concentration. At E=8 every token
must choose the same eight experts, so all distributions converge to the
same histogram. No synthetic row repeats an expert within a token.

| E | Mean rows | Balanced U | Balanced gate/up (µs) | Balanced down (µs) | Balanced block (µs) | Random block (µs) | Skewed block (µs) |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 8 | 48 | 24 | 875 | 481 | 1,535 | 1,589 | 1,583 |
| 16 | 24 | 32 | 1,256 | 658 | 2,107 | 1,973 | 2,033 |
| 24 | 16 | 24 | 1,023 | 563 | 1,831 | 2,188 | 2,357 |
| 32 | 12 | 32 | 1,305 | 664 | 2,176 | 2,434 | 2,940 |
| 48 | 8 | 48 | 2,070 | 1,056 | 3,436 | 3,104 | 3,804 |
| 64 | 6 | 64 | 2,601 | 1,349 | 4,081 | 4,432 | 4,432 |

At E=24, balanced uses one tile for each expert. Random used 34–35 useful
tiles and skewed used 34–36, with the same 96 MiB down-weight footprint and
the same useful FLOPs. At E=32 the skewed routes used 41–44 tiles versus
32 balanced. The skewed block rose from 2,176 to 2,940 µs. At E=16,
redistribution sometimes *reduced* useful tile count from 32 to 28–31.
Expert concentration has no universally favorable sign. Even equal-tile
cases varied with clock, route ordering and measurement noise.

### Bytes, rates and hardware evidence

One BF16 down matrix has 1,024×2,048 entries (4 MiB). Gate and up together
have 8 MiB per expert. For down, E×4 MiB is the distinct footprint, U×4 MiB
is the tiled logical weight payload and 2×A×1,024×2,048 is the useful FLOP
count. A multiply-add counts as two operations. Gate/up doubles these three
terms. The three-matrix block triples them. The logical intensity denominator
also includes nominal BF16 activations and intermediate reads and writes.
For the complete block it includes a final output write and charges one
activation read per assignment. These estimates exclude metadata traffic,
routing weights, cache lines, padded instructions and synchronization. The
gate/up kernel can load the same activation in 16 output-column programs
and down can do so in 32. The nominal payload charges the activation once.
Slot weighting, the SwiGLU epilogue and metadata arithmetic also fall outside
the reported useful matrix FLOPs.
Effective GB/s uses decimal units. The export provides counts, bytes and
rates for each trial and stage. [Metric definitions](scaling.py)

The laptop used driver 621.14, PyTorch 2.9.0+cu128, CUDA runtime 12.8 and
Triton 3.5.0 under WSL2. The device snapshot recorded 8,188 MiB total,
7,042 MiB free and a 55 W GPU ceiling. Baseline P0 samples spanned 44.5–52.4 °C,
1,320–1,890 MHz core and 13.1–35.8 W. Scaling P0 samples spanned
50.2–56.3 °C, 765–1,890 MHz and 23.3–34.4 W. Both sampled 7,001–8,001 MHz
memory clocks. The device snapshot reported active software power capping
and inactive hardware/software thermal slowdown. This snapshot and the
roughly one-second telemetry cadence cannot identify throttle reasons at
each launch. The three seeds ran on one machine and weight bank.
[Device state](raw/device.txt) · [Baseline telemetry](raw/baselines.json.telemetry.csv) ·
[Scaling telemetry](raw/scaling.json.telemetry.csv)

These runs provide elapsed CUDA-event time, synchronized wall time, host
submission time and logical work counts. They leave L2 hit rate, actual DRAM
transactions, Tensor Core utilization, achieved SM/warp occupancy, instruction
stalls and grid tails unresolved. The initial WSL PATH probe found
`nvidia-smi` and no `ncu`, `nsys`, `compute-sanitizer` or `nvcc` executable.
The production comparison subsequently extracted NVIDIA's Compute Sanitizer
toolkit separately for memory checks. The available CUPTI activity API
provides kernel timelines. Variable clocks
and isolated graph dispatch affect small differences. The six first-layer
prefill traces come from a model with 64 available experts and are assessed
by the complete-block comparison. [Current tool probe](../production_baseline/raw/wheel_probe.json) ·
[Prior profiler capabilities](../investigation/profiling/README.md) ·
[Full scaling rounds and histograms](raw/scaling.json.gz)

## Reproduce

```bash
python block_study/baselines.py tune --root runs/baseline
python block_study/baselines.py evaluate --root runs/baseline
python block_study/scaling.py --output runs/scaling.json.gz
python block_study/derive.py
python block_study/plot_scaling.py
```

The final two commands regenerate the tracked CSVs from `block_study/raw/`
and the figure from `scaling.csv`. The first three commands use fresh output
paths to preserve the original runs.

The original 13-file source manifest and eight retained route-manifest entries
matched their SHA-256 values after accounting for Git checkout line endings.
The bootstrap selects the preserved implementation explicitly. Each raw run
also records LF-normalized hashes of the experiment sources as they existed
at execution. All three tuning/baseline source files match revision
`ef057bb` and the executed scaling driver matches `21069c3`. These revisions
include files that were in the working tree when timing began. An independent
CPU reconstruction checked all 1,044 scaling stage rows for footprints,
tile counts, payloads, useful FLOPs and graph event medians, and all 108
baseline clock rows for the six measured arms.
[Source manifest](../approach_1_individual_kernel_fusion/source-manifest.json) ·
[Input manifest](../investigation/inputs/manifest.json) · [Package selection](../investigation/bootstrap.py)
