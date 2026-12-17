# Implicit grouping at T8 — where to look for more speed

**The [GPU study](README.md) tests removing the redundant fill and a warp-local peer mask on live T8 batches. The singleton shortcut and negative-ID extension below are proposals.** Most Qwen3.5 expert tiles that perform matrix work serve a single assignment. A large speedup from changing the reader alone remains uncertain. This chapter separates measured results from projected work and untested GPU code.

## What the compiled path does

The [reader generator](https://github.com/SrikarKovvuri/moe-kernel-inference/blob/e5be600/retest_vllm/01_direct_grouped/owner.py) replaces the assignment prefix of the [pinned Triton kernel](https://github.com/vllm-project/vllm/blob/349acd674cd14ca3e41774ebf9e6b134bb35bd07/vllm/model_executor/layers/fused_moe/fused_moe.py#L425-L478). For T8, [the current implementation](https://github.com/SrikarKovvuri/moe-kernel-inference/blob/e5be600/implicit_grouping/03_generalized_owner/reader.py#L9-L23) follows these steps.

1. Each thread block, or CTA, handles a candidate assignment and one output-column tile. It reads the expert ID at that assignment.
2. Compare the candidate ID to the 8 × 8 routing table. For each token, take the smallest matching assignment or the sentinel 64. Within-token uniqueness guarantees at most one live match.
3. Take a second minimum across tokens. The first matching assignment owns the expert. Every later matching CTA returns.
4. Owners gather the eight per-token slots into the Triton row tile. Rows can contain holes. The GEMM computes the selected rows, preserving original flattened assignment destinations. FC2 repeats the lookup.
5. [Qwen's padded variant](https://github.com/SrikarKovvuri/moe-kernel-inference/blob/e5be600/qwen35_validation/benchmarks/kernel/patch.py#L29-L45) makes each -1 a distinct owner so the existing zero writer runs for every padded slot. Combining all -1 slots would expose stale output during graph replay.

T2 uses a different eight-entry peer search. The evidence below about T8 reductions does not transfer directly to that specialized path.

### Generated instructions and resources

The [saved H100 E256/T8 binaries](https://github.com/SrikarKovvuri/moe-kernel-inference/blob/e5be600/cross_hardware_validation/results/h100/kernel/instructions/e256_t8_uniform.json) target synthetic dimensions 2,048 × 1,024. These numbers precede the Qwen padding change and are **static code counts**. Each cell gives FC1 / FC2.

| Matched path, tile 16×64×128 | PTX bar.sync | SASS HMMA | Total counted SASS opcodes | Registers per thread | Spills |
|---|---:|---:|---:|---:|---:|
| Direct | 5 / 5 | 16 / 16 | 808 / 832 | 64 / 64 | 0 / 0 |
| Native and standalone | 5 / 5 | 16 / 16 | 824 / 872 | 64 / 72 | 0 / 0 |
| Implicit | 11 / 13 | 16 / 16 | 864 / 896 | 64 / 64 | 0 / 0 |

Every path uses four warps, three stages, 40 KiB shared memory and 30 static cp.async.cg.shared.global instructions per projection. Extra barriers and shuffles are a plausible target. Code size alone cannot assign time to a prefix, and the number of barriers actually executed depends on loop structure and control flow. Inspect the new binary before drawing conclusions. The [Hopper audit](https://github.com/SrikarKovvuri/moe-kernel-inference/blob/e5be600/cross_hardware_validation/profiling/hopper.md) also notes that the saved FlashInfer FC2 PTX symbol differs from the live one. Avoid attributing that dump to the timed automatic backend.

## Quantifying repeated work

With A = T × top-k assignments, U distinct experts, expert width I, hidden width H and equal column tile N, each assignment issues L = ceil(2I/N) + ceil(H/N) CTA lookups across FC1 and FC2. For T ≤ row tile and no padding there are A × L launched CTAs, U × L productive owners and (A − U) × L duplicate exits. Explicit grouping can launch a similarly oversized grid, but surplus CTAs can check the padded count and return before gathering the expert rows. The implicit reader discovers ownership in every CTA.

| Geometry, T8 top-8, N64 | FC1 + FC2 column tiles | CTA lookups | Logical ID comparisons in the prefix |
|---|---:|---:|---:|
| Qwen3.5-35B, H2048 I512 | 16 + 32 | 3,072 | 196,608 |
| Synthetic, H2048 I1024 | 32 + 32 | 4,096 | 262,144 |
| Hypothetical unsharded H3072 I1024 | 32 + 48 | 5,120 | 327,680 |

The last column counts 64 comparisons per program in the source. It does not estimate actual memory transactions. One 64-entry int32 routing table occupies only 256 bytes. Different CTAs can hit cache, and lane replication can increase register-level work. Larger experts increase both the value of weight reuse and the number of owner searches. More parameters alone do not guarantee a larger advantage over the standalone writer.

### Applying the Qwen reader to the observed route distribution

The [raw captures](https://github.com/SrikarKovvuri/moe-kernel-inference/tree/e5be600/qwen35_validation/results/capture) used automatic execution. We evaluated the **projected** CTA counts at the frozen implicit tile using all 56,320 real routing histograms across 40 layers. No hypothetical kernel timing enters this table.

| Cohort | Layer calls | Duplicate exits | Singleton owners | Multi-row owners | Singleton share of productive CTAs |
|---|---:|---:|---:|---:|---:|
| Development | 10,240 | 467 | 2,192 | 412 | 84.17% |
| Held out | 25,600 | 509 | 2,130 | 433 | 83.12% |
| Unseen | 20,480 | 509 | 2,128 | 435 | 83.03% |
| Held out, step 1 | 200 | 1,642 | 783 | 647 | 54.76% |
| Held out, steps 2–128 | 25,400 | 500 | 2,141 | 431 | 83.24% |

Counts are rounded per-call means, so sums may differ from 3,072 by one. A singleton shortcut would apply to 69.34% of *launched* CTAs on held-out inputs. It cannot skip discovery altogether. The selected 100 original timing cases overrepresent the first step and would have a lower 60.31% share of launched singleton CTAs. The replay sample should include the full position distribution.

## Two experiments in order

### 1. Remove the scalar fill from the measured owner path

[The direct descriptor](https://github.com/SrikarKovvuri/moe-kernel-inference/blob/e5be600/vllm_main_integration/benchmarks/variants.py#L64-L65) allocates a one-element int32 tensor with the fixed value A × BLOCK_SIZE_M. Implicit execution inherits this allocation. The replacement reader cuts out the corresponding padded-count load. The naive launch extent is derived from the assignment count, and the kernel wrapper still passes a tensor argument. The [seed-301 trace](https://github.com/SrikarKovvuri/moe-kernel-inference/blob/e5be600/cross_hardware_validation/results/h100/kernel/profiles/e256_t8_uniform.json.gz) shows a surviving integer fill, 0.960 µs median on H100. L40S recorded 0.864 µs. These activity times indicate scale only. For our new matched measurement see [the paired ratios](results/pairwise.csv).

Before capture, allocate a correct immutable count per device, assignment count and row tile. Retain it through replay. Test both direct and implicit with this identical change, preserve the stock arms and keep all input contracts. Check for any count writes, pointer aliasing assumptions or graph-lifetime hazards. Confirm the kernel disappears with an instrumented capture. This separates cheap descriptor cleanup from algorithmic gain.

### 2. T8 peer ballots and a singleton shortcut

Test only the row prefix first. Each participating warp independently loads IDs for lanes 0–31 and 32–63, compares both against its CTA's candidate and forms two 32-bit ballots. Perform both ballots before any divergent exit with full valid warp participation. For -1, use the candidate's single bit. Use the lower nonempty half's least significant bit to elect the owner. Duplicates exit. For a single set bit the owner can go directly to a row-zero assignment and sentinel rows. Otherwise decode the eight bytes of the two masks. Each nonzero byte has one bit, yielding a token's unique destination slot. Preserve all guard conditions and the original GEMM arithmetic.

The objective is to avoid cross-warp reduction and gather overhead. Four independent warps may redundantly read four copies of the route table. A scalar Triton value may still be lowered through shared memory. Look for register pressure, extra synchronization, predication and spills in the actual emitted program. The [earlier warp experiment](https://github.com/SrikarKovvuri/moe-kernel-inference/blob/e5be600/implicit_grouping/04_warp_matching/reader.py) used match.any for 16 or 32 slots on SM89. Its gains were only 0.23 and 0.17 µs, with a 1.50 µs wall regression at T4. It does not validate this 64-slot ballot variant.

Run four ablations with fixed tiles and routing histories. Use original ownership, fill cleanup alone, cleanup plus two masks and finally masks plus the singleton shortcut. Include direct with the same cleanup and the strongest explicit writer. Save cold, interleaved and warmed results separately. The cost to beat is tiny. On original H100 synthetic uniform routes implicit already led the builder by only 0.51–0.71 µs. On the laptop at T8 it trailed free grouped metadata by 24.06 and 27.58 µs. Those free-metadata gaps include schedule, pointer and execution-order differences. They do not establish a recoverable time budget on Hopper.

## Verification boundary

[reader_tiles.py](reader_tiles.py) checks every available 8×8 ordered ID matrix from the 1,760-case manifest, plus 768 constructed controls covering all 256 row padding masks on disjoint, identical and cyclic assignments. A CPU two-half mask decoder agrees with direct grouping by expert and writes each slot exactly once. This verifies the address rule only. Before integrating a GPU implementation into serving, also test alternating padded and unpadded graph replays, poison outputs, inspect claims per projection, verify exact outputs against the same-tile native grouped path and reject unsupported IDs and layouts.

Run from the repository root with Python 3.10+ using the script location. [reader_tiles.csv](reader_tiles.csv) contains the complete counts.

~~~sh
python execution_study/reader_tiles.py --repo . --out /tmp/reader_tiles.csv
~~~


