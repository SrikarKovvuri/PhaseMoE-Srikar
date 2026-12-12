# Direct-indexed expert execution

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
| D2 | One program row per assignment, T=1 | Read original slot from packed assignment IDs; then load expert directly; keep packed outputs | Same metadata and combine as D1 |
| D3 | One program row per assignment | Load expert from original slot; write original slot row | Zero route preparation; historical combine reads a reusable identity index |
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

## Tuning plan

Use the original tile first, then vary output tile width, K-step, warp count,
program ordering and combine width. Tune gate/up, down and combine separately
on synthetic training routes, then freeze the choices before whole-block
confirmation. Each run measures complete expert-block calls with one copy of the
three weight tensors shared across candidates. Candidate tiles use Tensor Core
`tl.dot`; the compiler record checks for the BF16 MMA instruction. Program
ordering and tile tuning are established techniques. The experiment measures
their effect when row ownership is a routing slot. [Triton matmul tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
and [NVIDIA PTX matrix instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma).
