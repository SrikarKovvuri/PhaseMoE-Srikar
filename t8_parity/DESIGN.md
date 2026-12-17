# How the eight-row path works

A decoding step executes eight rows and each row picks eight different experts out of 256. These are 64 assignments. If two requests both select expert 17, the same matrices can serve both requests. Direct execution can fetch and process expert 17 twice. Conventional grouping builds an explicit list of membership before running grouped GEMMs. PhaseMoE discovers the membership inside the programs that use it.

## Find an owner with two warp votes

The 64 contiguous 32-bit expert IDs occupy 256 bytes. Assign slot `8 * token + choice` to every route. Each output tile starts one Triton program per possible slot. Each warp reads the two halves of the ID array, compares them with its slot's expert and ballots the matches. The lowest set bit across the two 32-bit masks identifies the owner. Nonowners return before reading any expert weights. Ownership is per expert **and per output tile**, not a single global thread handling the whole expert.

Because one token cannot choose a live expert twice, each eight-bit group in the masks has at most one set bit. Its location gives the assignment slot. This lets the owner gather one row per participating token and store results in the original order. It also explains the constraint on routers. A token with duplicate valid IDs would violate that invariant and could leave unwritten output slots. Negative padded IDs write zero intermediates, and their scores are masked before combining. Every graph replay re-reads the routes. No CPU check or GPU synchronization is required to count experts.

This trick has costs. The two projections launch 1,024 and 2,048 tile programs and rediscover membership. Most tiles have few useful rows. The method works best when reuse and the savings from removing the schedule justify that work. The earlier [matched reader study](../execution_study/README.md) shows why grouping alone cannot explain the full performance gain. A tuned explicit schedule sometimes does just as well.

## Keep arithmetic close to the reference

1. **Gate and up projection.** Load 64 physical rows of packed weights at a time as four pairs of eight up rows and eight matching gate rows. The underlying packing stays unchanged. Multiply weights by eight token rows with a K tile of 128, four warps and four stages. The accumulators are FP32. Pair each gate with its up value in registers and compute `(gate / (1 + exp(-gate))) * up`. Only then store the BF16 intermediate. The previous design rounded both operands before SwiGLU. Fusing the activation removes one launch and avoids materializing a 64 × 1,024 BF16 tensor, or 128 KiB of intermediate storage per call. This is a buffer-size calculation, not a claim about measured DRAM traffic.
2. **Down projection.** Reuse the ownership rule, now gathering by assignment. Multiply the 512 intermediate features into 2,048 columns and write unweighted BF16 rows. The preceding implementation applied the routing weight before the BF16 store. Even tiny rounding changes can shift a later greedy choice.
3. **Combine.** For each token and each 128-column stripe, visit the eight output slots in router order. Use FP32 fused multiply-add for each FP32 probability and BF16 down value, then round the total to BF16 once. Keep the original gate, top-k normalization, shared expert and other model operations outside this path.

The [production activation](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/flashinfer/fused_moe/cute_dsl/hopper/contiguous_gather_grouped_gemm_act_fusion.py#L1054-L1090), [projection sequence](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/flashinfer/fused_moe/cute_dsl/sm90_fused_moe.py#L237-L271) and [combine implementation](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/csrc/nv_internal/tensorrt_llm/kernels/cuteDslKernels/moeUtils.cu#L199-L225) informed the design. These are different kernels. Output equality is an empirical test on this build and these inputs.

## What the controls establish

The selected implementation ran three kernels for the routed work instead of four in the earlier prototype. Its H100 PTX contains WGMMA and asynchronous copies in both projections. Compilation recorded 83 registers per thread for the first projection, 36 for the second and 73,728 bytes of shared memory in each. Static instruction occurrences are not dynamic instruction counts.

On matched test inputs, f0 and f1 differ in the reduction implementation. The ordered FMA version averaged 129.67 µs per full block versus 132.97 µs with the native expanded-input reducer. That is about 3.29 µs for this pair. The frozen f7 and two neighboring exact variants were within 0.02 µs in their means. There is no evidence of a special advantage from one precise interleave. Two other activation variants failed exact development agreement. The earlier and new kernels also differ in when they round, store and scale values. Their overall difference cannot be assigned entirely to activation fusion.

The independent FP32 reference allowed finite numerical differences and passed all 180 cases. The largest relative L2 error was 0.00491 rounded up. Equality against the production BF16 result is a distinct, stricter observation. Twenty held-out intermediate probes compared raw BF16 storage after aligning the native assignment permutation. They covered 655,360 activation values, 2,621,440 down-projection values and 327,680 combined values without a differing bit pattern.

[Kernel source](fused.py) · [Full block harness](blocks.py) · [Per-case timings](results/blocks.csv) · [Group checks](results/robustness.csv)

