# Broader vLLM tuning at the 16-to-17 boundary

This sensitivity test gives the production kernels a larger configuration
search at 32 active experts. Each side uses its own selected configuration.
The 64-token and 68-token top-8 batches share their prefix, weight bank and
active experts. Both replay their complete route at each occupancy. Useful
matrix work increases by 6.25%.

## Search and confirmation

The 57 candidates include every primary down and public-block winner at
M=16/17. A full 3×4×3 grid covers row tiles 16/32/64, output-column tiles
32/64/128/256 and reduction tiles 32/64/128. This grid uses four warps,
program group size one and one or two pipeline stages according to tile
size. The local search around the primary winners also tests four/eight
warps, program group sizes one/four/eight, and two/three/four stages.
All configurations use BF16 and split-K=1.

For each occupancy and each scope, seeds 113 and 227 independently time nine
randomized graph-event rounds per candidate after two warmups. The selection
minimizes the mean of per-seed medians normalized to the fastest candidate
at that seed. The original PhaseMoE tile, prior 4060 public vLLM table,
primary per-shape winners and broader per-shape winners are then measured
together on five fresh seeds (67, 79, 83, 97, 109), in 32 paired rounds per
seed. Every round interleaves occupancies, methods and eager/graph modes.
Both CUDA-event and synchronized wall-clock samples are retained.

The isolated production down projection keeps staged BF16 semantics. Its
input hidden and output activation layouts follow the production kernel
contract. The full production block calls the pinned stock vLLM 0.11.2
public MoE API and builds routing metadata within the timed call. The
historical complete block uses the PhaseMoE rounding contract. Public
bitwise parity checks compare stock vLLM and the stock adapter, while the
reference comparisons to PhaseMoE use the project's numerical tolerances.

## Reproduce

Use the same vLLM 0.11.2 environment and wheel as the primary study. The
examples below keep new outputs separate from the archived run.

```bash
mkdir -p runs/cliff-focused
RT=/tmp/phasemoe-prod-runtime/bin/python
WHEEL=/tmp/phasemoe-prod-0112
$RT -m occupancy_cliff.focused train --wheel "$WHEEL" --output runs/cliff-focused/train.json.gz --frozen runs/cliff-focused/choices.json
$RT -m occupancy_cliff.focused confirm --wheel "$WHEEL" --output runs/cliff-focused/confirm.json.gz --frozen runs/cliff-focused/choices.json
```
