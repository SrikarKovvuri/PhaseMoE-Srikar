# Qwen3.5 block protocol

Run from the repository root in the pinned Phase 2 environment after capturing states.

```sh
python -m pytest -q qwen35_validation/benchmarks/kernel
python -m qwen35_validation.benchmarks.kernel.smoke
python -m qwen35_validation.benchmarks.kernel.run --model /weights/model --states /states --out /out/block
python -m qwen35_validation.diagnostics --model /weights/model --states /states --out /out/block
python -m qwen35_validation.benchmarks.kernel.run --model /weights/model --states /states --out /out/block --split unseen
```

The smoke check uses random BF16 weights and a local Qwen configuration. It needs CUDA and no checkpoint download. An RTX 4060 Laptop GPU passed the synthetic checks across the 12 token counts, including supplied routes and 68 padding and collision probes. Use the independent repeat command only after capturing the unseen groups. It reads the original selection and has no tuning step for the Triton candidates.

## Measurement boundaries

`factory.py` constructs the exact sparse sublayer from Qwen's native decoder with separate automatic and Triton configurations. At tensor parallel size one, the fused checkpoint expert banks already have the expected gate-first layout. Concatenate the shared gate and up matrices in that order, then run the usual vLLM weight finalization for each backend. Keep the FP32 reference tensors separate from backend packing.

| Label | Executed work |
| --- | --- |
| A | Automatic vLLM, including its own dispatch and packing |
| N | Unmodified vLLM Triton dispatch, including the shipped configuration for this token count |
| B | Direct assignment for each top-eight slot |
| C | Native alignment and native grouped projection kernels |
| D | Standalone builder and native grouped projection kernels for T1 through T8 |
| E | Implicit ownership in both projections at T2, T4 and T8 |

All other D and E shapes run the original Triton path. Each record includes the actual path and activation flag. The suffix `m` means all compatible Triton variants use the same shipped tile for that token count. Unsuffixed B through E carry their independently selected T8 configurations across the size sweep. This separates geometry sensitivity from address selection. `useful_tiles` counts row groups that do useful work times output-column tiles. It excludes early-return programs and does not infer Triton geometry for other backends.

The complete live graph starts at the original input to `Qwen3NextSparseMoeBlock` and ends after the gated shared contribution is joined and added. Preserve the aux stream schedule that vLLM chooses. The separate supplied-route experiments call only `forward_modular` with saved IDs and scores. Their timing excludes both the router and shared expert. Graph replay includes changing device inputs. Event and synchronized wall clocks cover each entire graph. Warm and shuffle within every round, using 35 rounds by default for confirmation.

The development grid uses 15 paired rounds, at most eight tiles per method and two groups at each of layer 0 step 16 and layer 19 step 64. First choose the smallest geometric mean event latency relative to A per arm. In fresh development rounds, prefer C, then D, then E when within 1% of the fastest grouped path. The serving policy tests T8 and adds eligible T4 through T7 cases only for both-clock improvements on development data. T5 is an extra development-only screen for this purpose. Warm FlashInfer on separate development states per exact shape when selected and record available tactics.

## Correctness and replay

Check ordered IDs, selected scores, the full combination and unchanged shared outputs against live automatic execution. For intact groups also compare with the serving capture. Detailed checks poison projection outputs before writes, require bitwise agreement at both projections with direct Triton at the same tile, replay on changed inputs, and compare with a separate FP32 expert loop plus gated shared MLP. Record the same finite, elementwise and relative L2 gates used in earlier phases. The implicit path assumes unique live top-k selections within a row, enforced by native routing or validation of supplied routes. For padding, every negative sentinel owns only itself. The standalone path drops negative routes and uses the native pad-aware reduction during padded captures.

`selection.json` stores the frozen policy. Per-case compressed JSON under `heldout/` or `unseen/` preserves input fingerprints, complete counts, actual routes, dispatch, correctness, randomized orders, synchronized wall and event samples. Representative kernel symbols and streams are from separate profiler replays. `primary.json` aggregates the five original layers only. Average case medians equally within each independent request group, report the paired group speedups, and apply 1.05× on both clocks to every group separately. The additional development-selected overlap strata each have separate layer summaries.

The scaling study uses layers 0, 19 and 39. T1 through T8 take leading rows of each intact group at step 1. T9 rotates a second group into the ninth row. Larger sizes concatenate successive groups. T64 uses all 40 first-step rows plus 24 rows at step 16. These constructed cases can share requests and serve as diagnostics only. Read the source field for row identities. Use a fresh output path for a changed protocol. An unchanged run can resume from completed case files after a deadline.
