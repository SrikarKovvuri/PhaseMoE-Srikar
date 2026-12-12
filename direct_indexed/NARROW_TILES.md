# Follow-up on narrow output tiles

The primary D5 sweep selected its smallest output tile (N=64) at every
anchor. At T=1 its isolated gate/up graph still cost about 350 µs. Narrower
tiles create more independent output-column programs for the same assignment,
so they may use more of the GPU. They also increase repeated activation
loads and scheduling overhead. This follow-up tests that tradeoff at T=1 and
T=2 while preserving the primary D5 configuration and dispatch policy.

## Selection rule

For both gate/up and down, start with the corresponding frozen D5 tile and
screen seven additional (N,K,warps) choices. The catalog is (16,32,4),
(16,64,4), (32,32,4), (32,64,4), (32,128,4), (16,64,2) and (32,64,2).
Keep M=16, original assignment ordering and the frozen combine configuration.
Verify candidate outputs against the historical grouped, staged-BF16 and
unrounded-FP32 references. Inspect every compiled projection for a BF16 MMA
instruction.

Training uses seeds 401 and 503. T=1 uses random routes. T=2 uses maximum
overlap, minimum overlap and random routes. Each isolated stage uses four
warmups and 24 randomized CUDA Graph rounds per candidate. Select the lowest
median of per-case normalized graph-event times for each stage independently.
Time the resulting full block against D5 on the training populations in 32
paired rounds per execution mode with changing inputs and routes.

A changed tile combination advances only if its training D5/N ratio reaches
1.01× for both graph-event and synchronized wall medians in both seeds,
using the median across routing families within each seed. A qualifying
token count uses new seeds 601, 709 and 811 and 64 paired rounds per mode
against the tuned grouped, fused-metadata and frozen D5 implementations.
The practical confirmation threshold remains 1.05× in all three trials.
The unchanged D5 choices remain in every primary experiment.

## Reproduce

```bash
mkdir -p runs/narrow
python -m direct_indexed.narrow_tiles train --output runs/narrow/training.json.gz --frozen runs/narrow/selected.json
python -m direct_indexed.narrow_tiles confirm --output runs/narrow/confirmation.json.gz --frozen runs/narrow/selected.json
```
