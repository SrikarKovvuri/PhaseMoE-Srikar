# Direct-indexed expert execution

At one token, direct execution cut complete-block CUDA Graph event time from
612 to 517 µs versus the default-tile grouped kernel with preallocated packing.
The three trials saved 90–95 µs each (1.175–1.184×). Eliminating route
preparation accounted for the largest measured step. Changing just the grouped
grid capacity saved 15–31 µs. The cross-workload study compares D5 with the
tuned grouped baseline and tests where repeated experts change the result.
[Complete-block study](../block_study/REPORT.md)

[Expert overlap and held-out crossovers](CROSSOVER.md) includes all six
first-layer prefill traces. The [narrow-tile follow-up](NARROW_TILES.md)
tests whether N=16 or 32 improves the smallest batches.

## One-token measurements

All latencies are microseconds per complete expert block, from supplied routing
to the combined output. Each cell is the median of three trial medians. The
last column gives the smallest and largest graph-event medians. Each trial
used one fixed synthetic top-8 route in 96 paired randomized rounds per mode
after 12 warmups. Independent trials used seeds 0, 11 and 22. The 96 MiB of
logically distinct active weights and the input buffers were reused within
each trial.

| Variant | Row grid | Eager event | Eager wall | Graph event | Graph wall | Graph event range |
|---|---:|---:|---:|---:|---:|---:|
| D0 | 64 | 755.7 | 810.7 | 611.8 | 686.5 | 606.2–612.4 |
| D1 | 8 | 728.6 | 790.8 | 581.6 | 667.1 | 577.0–597.0 |
| D2 | 8 | 749.6 | 814.7 | 604.2 | 682.2 | 602.1–606.2 |
| D3 | 8 | 538.6 | 599.0 | 519.2 | 596.2 | 519.2–520.2 |
| D4 | 8 | 541.2 | 595.5 | 519.2 | 592.6 | 517.6–520.2 |
| D5 | 8 | 525.8 | 585.2 | 517.1 | 593.8 | 516.1–519.2 |

The isolated down-projection graph improved from 176.1 to 143.4 µs in D1.
The corresponding gate/up change was 342.0 to 340.0 µs. D2's packed-order
direct lookup increased complete graph time by 9–27 µs versus D1. Switching
to original-order ownership and dropping the packer in D3 then saved 83–86 µs.
D4's simplified combine saved 0–1.5 µs. D5's tile changes saved an additional
0.5–3.1 µs in graphs and 9–15 µs in eager timings. Eager D0/D5 event speedups
ranged from 1.38× to 1.46×. D5 retained 53,248 bytes for the intermediate,
projected and combined tensors, versus 55,624 bytes of explicit buffers in D0.

The isolated stages were measured through their own graphs in 48 randomized
rounds per trial. Separate graph replay costs and changing GPU state preclude
adding stage medians to reconstruct a block. The GPU sampled P0 during the
ablation, with 1,605–1,740 MHz core, 8,001 MHz memory and 28.6–32.1 W across
sampled P0 observations including the final reading. Clocks were dynamic.
[Raw rounds](raw/ablation.json.gz) · [Telemetry](raw/ablation.json.telemetry.csv)

## Execution

At one token, each of the eight selected experts owns exactly one assignment.
A program can obtain the expert by reading the router slot directly. The gate/up
program reads the token activation, computes two BF16 tensor-matrix products
with FP32 accumulation, rounds each projection to BF16, applies SwiGLU in FP32,
and writes a BF16 intermediate. The down program reads that intermediate and
the selected expert's BF16 down matrix, accumulates in FP32 and writes a BF16
projected row. Weighted combination accumulates the original slots in FP32 and
rounds the token output to BF16. This matches the [historical implementation](../approach_1_individual_kernel_fusion/src/phasemoe/triton_backend.py).

At larger T, every assignment can still own a program row. Each input token
selects eight distinct experts but other tokens can select some of the same
experts. Direct execution issues an expert-weight traversal per assignment.
Grouped execution issues one per occupied row tile. This is a count of logical
weight uses. Cache hits and memory-system traffic require separate measurement.

## Ablations

| Variant | Row grid | Expert lookup and output layout | Preparation and combination |
|---|---|---|---|
| D0 | Historical upper bound | Historical kernels and packed rows | Prepared every call with PyTorch stages |
| D1 | Safe shape-only bound | Identical kernels and packed rows | Same as D0 |
| D2 | One program row per assignment, T=1 | Read the original slot from packed IDs and use it to look up the expert, keeping packed outputs | Same metadata and combine as D1 |
| D3 | One program row per assignment | Load the expert and write the output at the original slot | The historical combine reads a reusable identity index without route preparation |
| D4 | Same as D3 | Same projection math | Combine indexes the original slot directly |
| D5 | Same work with independently tunable program ordering and tiles | Same projection math | Same ordered combine with tunable column width |

For D1, each nonempty tile contains at least one assignment, the original
capacity is already safe, and each expert sees at most T rows because IDs are
unique per token. Thus a safe capacity is the minimum of A,
`ceil(A/BM)+E-1`, and `E*ceil(T/BM)`. At T=1 it is eight rows versus 64 for
the historical OLMoE launch. D0 and D1 execute identical arithmetic and metadata
kernels. D2 is defined at T=1, where each assignment coincides with a full
expert group. D3 changes output ownership together with removing metadata
because the original packed permutation depended on that metadata. D3/D4 then
isolate the combine kernel change. No host decision reads router IDs, counts or
occupancies.

## Tile selection

Use the original tile first, then vary output tile width, K-step, warp count,
program ordering and combine width. Tune gate/up, down and combine separately
on synthetic training routes, then freeze the choices before whole-block
confirmation. Each run measures complete expert-block calls with one copy of the
three weight tensors shared across candidates. Candidate tiles use Tensor Core
`tl.dot`. The compiler record checks for the BF16 MMA instruction. Program
ordering and tile tuning are established techniques. The experiment measures
their effect when row ownership is a routing slot. [Triton matmul tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
and [NVIDIA PTX matrix instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma).

Ten projection candidates covered N=64, 128 and 256, K=32 and 64, four and
eight warps and both grid orderings. Four combine widths covered 32–256.
Two training seeds (101, 202) covered T=1, 4, 8, 16 and 32 with random and
maximum-overlap routing (one routing family at T=1). Stage medians were
normalized to the fastest candidate for that training case. The lowest median
normalized latency across cases determined each anchor's choice. Intermediate
token counts use the closest anchor on a log2 scale.

All five anchors selected four warps, assignment as the fast grid axis, and
M=16. Gate/up chose N=64, K=32 and down chose N=64, K=64. Combine chose 128 at
T=1 and 4, and 256 at T=8, 16 and 32. Compiled gate/up and down contained BF16
`mma.sync` instructions. Both used 52 registers per thread. Shared memory was
17,408 and 18,432 bytes per program respectively. All projection candidates had
zero reported spills. At T=1 the selected gate/up still took 350 µs in its own
graph. The sweep did not establish a global optimum. The raw training artifact
includes per-candidate correctness, compiler resources, initialization times,
round order and stage samples. [Frozen tiles](frozen.json) ·
[Training record](raw/training.json.gz)

## Numerical checks

Every one of the 148 held-out checks matched the historical grouped result
bit-for-bit, passed the independent staged-BF16 tolerance and agreed bit-for-bit
between eager execution and graph replay. The checks changed activations,
expert IDs and routing weights in place between replays, poisoned outputs and
verified guard rows around all intermediate and output buffers. They exercised
empty and repeated experts, ID 0, ID 63 and partial tiles with H=37 and I=53.
Tolerances were `atol=0.02`, `rtol=0.03` and a relative-L2 cap of 0.01.

The unrounded FP32 reference passed 137/148 checks. At four times the usual
input scale, full-size T=1 and T=8 produced 11 failures across the applicable
variants. The historical grouped result failed the same cases, and its output
was identical to the tested variants. The largest absolute FP32 error was
0.0550. Guard checks cover writes to the test sentinels and provide limited
evidence about other addresses. [Correctness rows](raw/correctness.json.gz)

## Reproduce

Run from the repository root with its CUDA/Triton Python environment. A fresh
destination preserves the committed evidence. Training precedes confirmation
for new tiles. To replay the published choices directly, pass
`direct_indexed/frozen.json` to `verify` and `ablate`.

```bash
mkdir -p runs/direct-indexed
python -m direct_indexed.experiments verify --output runs/direct-indexed/preflight.json.gz
python -m direct_indexed.experiments train --frozen runs/direct-indexed/frozen.json --output runs/direct-indexed/training.json.gz
python -m direct_indexed.experiments verify --frozen runs/direct-indexed/frozen.json --output runs/direct-indexed/correctness.json.gz
python -m direct_indexed.experiments ablate --frozen runs/direct-indexed/frozen.json --output runs/direct-indexed/ablation.json.gz
python -m direct_indexed.ablation_summary runs/direct-indexed/ablation.json.gz
```
