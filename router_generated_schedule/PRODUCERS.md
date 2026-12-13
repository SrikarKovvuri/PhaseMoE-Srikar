# Router and schedule writers

The input is contiguous BF16 `X[T,2048]` and a BF16 `gate[64,2048]`. The router casts its FP32 accumulated projection back to BF16 before taking a 64-way FP32 softmax. It returns eight FP32 probabilities in descending order and eight int32 expert IDs per token. The lower expert ID wins an exact probability tie. OLMoE's selected probabilities retain the denominator from all 64 experts.

| Variant | Operations before the unchanged expert kernels |
| --- | --- |
| B | Native BF16 linear, then one Triton launch for softmax, selection and grouped assignment. |
| C | One Triton launch for projection, softmax and selection. vLLM prepares the assignment. |
| D | The same projection and selection as C, with grouped assignment in the same CTA. |
| P0 | The same router as C, followed by a launch that writes packed words from the eight selected IDs per token. Both packed variants use the adapted expert reader. |
| P1 | The same router as C with packed words written by the selection CTA. |

In the single-CTA designs all tokens and all 64 experts participate in a common Triton program. Each valid expert/token pair owns its assignment's write. For the native grouped layout, an exclusive prefix sum of expert tile counts gives the expert's first tile and a token-axis scan counts preceding rows belonging to that expert. The program initializes padding with sentinel `8*T` and unused owners with -1, then runs a CTA barrier before overwriting the live positions. These kernels support native tile heights greater than or equal to T, so every live expert occupies exactly one row tile. The program rejects a smaller tile. Gate/up and down can reuse this assignment only for compatible tile heights.

At T8 the compact representation has exactly 64 int32 words (256 bytes). Expert `e` owns word `e`. Bits `4*t` through `4*t+3` encode zero for absence or the original slot plus one. Slot eight uses the value eight. All words, including inactive experts, are written on every invocation. The downstream reader recovers the original assignment as `8*t+slot`. P0 reads the global ID matrix before producing these words. P1 reduces the same slot encodings before its router CTA exits. Smaller T uses the native formats in this experiment.

The parallel alternative launches four projection CTAs of 16 output experts each, with a full 2,048-feature reduction per CTA. They write a BF16 logits matrix. A second kernel on the same stream reads the complete matrix and performs selection plus D/P1 scheduling when applicable. P0 adds its separate packed writer. The kernel boundary provides visibility between CTAs. Every launch and the intermediate write/read belong to these variants. B already gets its projection from the native operator.

## Correctness

`schedule_oracle.py` independently reconstructs the specified wire format with Python and NumPy. The checkout and supplied attachment contained the format description. The companion reference source was unavailable. The checker validates every live assignment exactly once, the expert that owns its tile, the padded count, the sentinel and the packed word, including its high nibble. It permits legal permutations within an expert tile. Changing an owner, losing an assignment or corrupting even an inactive nibble fails the self-test.

`check_producers.py` captures each producer graph once per shape and changes the input activations and router weights between replays. It poisons output buffers before every replay. Inputs include random BF16 data, all 64 experts tied, a rank-8/9 tie across separated expert IDs and a gap of exactly one BF16 ULP. Native vLLM 0.35.0 and every candidate agreed on selected IDs and exact slot order in the 116 recorded fixtures. All 116 BF16 logit tensors were bitwise equal on these fixtures. Selected probabilities were bitwise equal in 29 cases and within the predeclared tolerance in all 116 (maximum absolute difference 5.96e-8). Actual captures, downstream outputs and full-block checks are recorded separately. [Raw producer checks](raw/producer_correctness.json)

From the repository root, use the production Python environment and a fresh output path.

```sh
python router_generated_schedule/schedule_oracle.py
python -m router_generated_schedule.check_producers --output runs/reproduced-producer-checks.json
```
