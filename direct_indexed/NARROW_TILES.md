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

## Results

At one token, gate/up selected N32/K64 with four warps. The frozen N64/K64
down and combine width 128 remained best in the resulting pipeline. For two
tokens, both selected projections matched D5, so only one token advanced.
The new gate used 38 registers per thread and 18,432 bytes of shared memory
per program, versus 52 and 17,408 for D5. Both emitted BF16 MMA instructions
and reported zero spills. The N16/K32/four-warp gate took 899 vs 377 µs
and 2,473 vs 900 µs against D5 in the two one-token trials. Doubling grid
parallelism again had a substantial cost. At N32/K64 the corresponding
isolated times were 365 and 796 µs. Whole-block training graph D5/N was
1.031× and 1.057× for CUDA events, and 1.045× and 1.051× for wall time.
[Frozen selection](narrow-selected.json) · [Training trials](raw/narrow-training.json.gz)

**The narrower tile missed the 1.05× practical threshold over D5 on both
clocks across the three new trials.** It saves some gate time, but under
graph replay its complete-block latency remained close to F. All 24
confirmation checks (four methods, two routes, three trials) matched
the original grouped block bit-for-bit and passed the staged BF16 and
unrounded FP32 reference thresholds.

| Seed | N eager event / wall (µs) | B/N eager event / wall | F/N eager event / wall | D5/N eager event / wall |
|--:|--:|--:|--:|--:|
| 601 | 576 / 644 | 1.948 / 1.856 | 1.111 / 1.117 | 1.037 / 1.048 |
| 709 | 567 / 635 | 2.011 / 1.929 | 1.090 / 1.092 | 1.016 / 1.021 |
| 811 | 568 / 641 | 1.905 / 1.777 | 1.063 / 1.048 | 1.007 / 0.982 |

| Seed | N graph event / wall (µs) | B/N graph event / wall | F/N graph event / wall | D5/N graph event / wall |
|--:|--:|--:|--:|--:|
| 601 | 511 / 598 | 1.119 / 1.095 | 0.988 / 0.970 | 1.022 / 1.005 |
| 709 | 491 / 572 | 1.181 / 1.141 | 1.018 / 1.009 | 1.055 / 1.049 |
| 811 | 504 / 574 | 1.172 / 1.156 | 1.004 / 0.976 | 1.022 / 1.024 |

N beat F by 35.8–64.0 µs in all three eager CUDA-event trials. The synchronized
wall advantage was 31.0–75.1 µs, with the smallest at 1.048×. Under graphs
the event difference ranged from a 6.1 µs loss to an 8.7 µs gain. This
follow-up gives no repeatable 1.05× graph advantage over fused metadata.
[Confirmation samples](raw/narrow-confirmation.json.gz) ·
[GPU telemetry](raw/narrow-confirmation.json.telemetry.csv)

## Reproduce

```bash
mkdir -p runs/narrow
python -m direct_indexed.narrow_tiles train --output runs/narrow/training.json.gz --frozen runs/narrow/selected.json
python -m direct_indexed.narrow_tiles confirm --output runs/narrow/confirmation.json.gz --frozen runs/narrow/selected.json
```
