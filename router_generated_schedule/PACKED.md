# Compact grouped reader at eight tokens

The representation uses one contiguous 32-bit word for each of the 64 experts, or 256 bytes total. In expert `e`'s word, nibble `t` is zero for an absent token and `slot + 1` otherwise. One token selects eight distinct experts. Each active lane therefore recovers its original assignment as `8*t + slot`. Loading the word as unsigned preserves slot 7 in the highest nibble, including words whose signed representation is negative.

Both projections launch one row tile per expert and one column tile per output block. Empty experts exit after reading the word. Within a live tile, each of the first eight lanes corresponds to an original token and holes are masked. The native gate/up projection gathers input row `assignment // 8`. The native down projection reads activation row `assignment`, applies the FP32 weight for that slot, and writes to the original assignment location. P0, P1 and the free-packed diagnostic share this reader.

The patch changes schedule decoding and the row-grid bound in the original vLLM source. It keeps the expert tensor layout, tile grouping, MMA, activation, rounding, weighting and combine operations. The two unused native metadata arguments alias the same word buffer. The benchmark reports the complete cost of P0's separate writer and P1's in-router writer. [Source patch](packed_reader.patch) · [Pinned upstream source](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/fused_moe/fused_moe.py)

## Reader correctness

On the RTX 4060 Laptop GPU, vLLM 0.35.0, PyTorch 2.14.0+cu132 and Triton 3.8.0, all four outputs matched native grouped execution bit for bit in eager and captured execution. The checks cover gate/up, SwiGLU, weighted per-assignment down projection and combined output. The four routes used 8, 64, 29 and 42 active experts. Each ran with M16/group1 and M32/group4, both with N64/K32, four warps and three stages. Combined-output relative L2 error against the independent FP32 expert loop ranged from 0.00419 to 0.00435.

This consumer-only check uses a fixed random weight seed and independent CPU word encodings, changes inputs, probabilities and words between replays of the same graph, and poisons all intermediate and final output buffers before checking them. The full-block experiment separately exercises the GPU schedule producers and real OLMoE layer-zero weights. [Raw stage checks](raw/packed_correctness.json)

The supplementary FP32 check follows original token/slot assignments in an independent expert loop. One reference computes every mathematical prefix in FP32 from X. A second applies just the next operation in FP32 to the actual BF16 input presented to that stage. All 64 comparisons passed the project's elementwise tolerance `0.02 + 0.03 * abs(reference)` and the 0.01 relative L2 limit. For the FP32 mathematical prefixes, the largest relative L2 errors over the eight route/tile cases were 0.00167 at gate/up, 0.00364 at SwiGLU, 0.00401 at weighted down and 0.00435 at combine. For those same stages with rounded stage inputs they were 0.00167, 0.00245, 0.00167 and 0.00167. Native and packed outputs remained bitwise identical in all cases. [Raw intermediate FP32 errors](raw/packed_fp32_stages.json)

```bash
python -m router_generated_schedule.check_packed --output /tmp/packed_fp32_stages.json
```
