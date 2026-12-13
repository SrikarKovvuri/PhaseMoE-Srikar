# Broader vLLM tuning at the 16-to-17 boundary

**The wider search reduced the public block's graph-event jump from 1,028 to
938 µs. A 41.5% jump remained when useful matrix work grew 6.25%.** All five
new trials put the broader winner above 41% slowdown. The isolated down jump
increased from 288 to 372 µs because wider tuning especially improved the
M=16 endpoint. These comparisons use the same held-out batches and rounds.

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

All 57 configurations ran in each of the eight training cells. Every eager
and graph output check passed in training and confirmation. All 30 public
parity checks in confirmation agreed bit-for-bit with the stock adapter.
[Training rounds](raw/focused_train.json.gz) · [Frozen winners](focused.json) ·
[Confirmation rounds](raw/focused_confirm.json.gz)

| Scope | Occupancy | Row × column × reduction tile | Group size | Warps | Stages |
|---|--:|---|--:|--:|--:|
| Isolated down | 16 | 16 × 64 × 32 | 1 | 4 | 2 |
| Isolated down | 17 | 32 × 64 × 32 | 1 | 4 | 4 |
| Public block | 16 | 16 × 64 × 64 | 8 | 4 | 3 |
| Public block | 17 | 32 × 64 × 32 | 1 | 4 | 2 |

## How much of the boundary remains?

The graph-event endpoint columns are medians of the five seed medians.
For each seed, Δ is the median paired M17−M16 difference, and slowdown is
the median paired latency ratio minus one. Excess is the median of
M17−(17/16)×M16 in microseconds. Each retention divides a trial's Δ or
excess by the corresponding fixed PhaseMoE measurement in the same scope.
The table reports medians across seeds. The separately estimated endpoint
medians can differ from the paired Δ.

| Scope and arm | M16 µs | M17 µs | Δ µs | Slowdown | Excess µs | Δ retained | Excess retained |
|---|--:|--:|--:|--:|--:|--:|--:|
| Down, fixed PhaseMoE | 741 | 1,362 | 617 | 83.2% | 571 | 100% | 100% |
| Down, primary vLLM | 766 | 1,041 | 288 | 38.2% | 242 | 46.3% | 41.9% |
| Down, broader vLLM | 698 | 1,050 | 372 | 52.3% | 327 | 59.6% | 56.8% |
| Block, fixed PhaseMoE | 2,354 | 4,190 | 1,882 | 79.8% | 1,733 | 100% | 100% |
| Block, prior public vLLM | 2,262 | 4,031 | 1,800 | 79.3% | 1,661 | 95.1% | 95.5% |
| Block, primary public vLLM | 2,241 | 3,270 | 1,028 | 45.4% | 886 | 54.1% | 50.6% |
| Block, broader public vLLM | 2,251 | 3,201 | 938 | 41.5% | 796 | 49.6% | 45.5% |

In paired graph events the broader public configuration saved 54–131 µs
against the primary winner at M=17 across the five trials. At M=16 the
change ranged from a 4 µs loss to an 18 µs gain. The broader public jump
retained 85.0–95.4% of the same-trial primary public jump (median 91.7%).
For down, the wider winner saved 37–63 µs at M=16 and cost 8–19 µs at
M=17 versus the primary winner. Minimizing each shape's latency can enlarge
their difference. These data measure distribution sensitivity on one device
with one shared weight bank. The ranges describe variability across route
and input seeds.

### Five fresh trials, both clocks

The entries show the broader winner's median M17−M16 increment in µs
with the empirical range across five trial-level estimates. All increments
exceeded the proportional work increase on both scopes, clocks and modes.

| Mode and clock | Down Δ µs [range] | Public block Δ µs [range] | Down Δ retained vs fixed | Block Δ retained vs fixed |
|---|--:|--:|--:|--:|
| Graph event | 372 [338, 374] | 938 [902, 942] | 59.6% [54.1, 61.0] | 49.6% [48.1, 50.9] |
| Graph wall | 337 [335, 389] | 931 [901, 979] | 53.6% [49.7, 62.0] | 50.4% [47.8, 51.0] |
| Eager event | 357 [347, 368] | 966 [868, 987] | 58.9% [55.1, 60.9] | 49.4% [48.1, 52.6] |
| Eager wall | 354 [322, 365] | 948 [846, 1,055] | 57.7% [50.3, 60.2] | 50.1% [45.5, 53.4] |

| Seed | Broader down Δ (graph µs) | Broader block Δ (graph µs) | Block excess (graph µs) | Block Δ retained vs fixed |
|--:|--:|--:|--:|--:|
| 67 | 372 | 941 | 803 | 50.9% |
| 79 | 359 | 934 | 796 | 49.7% |
| 83 | 374 | 942 | 796 | 49.6% |
| 97 | 338 | 902 | 763 | 48.1% |
| 109 | 372 | 938 | 796 | 48.5% |

The 140 per-trial rows retain absolute microseconds, ratios, useful-work
adjustments, same-round primary-minus-candidate endpoint differences and
retention versus both the fixed and primary arms. The raw archive also records
the individual randomized samples. [Per-trial comparisons](results/focused_trials.csv) ·
[GPU telemetry](raw/focused_confirm.json.telemetry.csv)

## Reproduce

Use the same vLLM 0.11.2 environment and wheel as the primary study. The
examples below keep new outputs separate from the archived run.

```bash
mkdir -p runs/cliff-focused
RT=/tmp/phasemoe-prod-runtime/bin/python
WHEEL=/tmp/phasemoe-prod-0112
$RT -m occupancy_cliff.focused train --wheel "$WHEEL" --output runs/cliff-focused/train.json.gz --frozen runs/cliff-focused/choices.json
$RT -m occupancy_cliff.focused confirm --wheel "$WHEEL" --output runs/cliff-focused/confirm.json.gz --frozen runs/cliff-focused/choices.json
python -m occupancy_cliff.focused_report --raw runs/cliff-focused/confirm.json.gz --out runs/cliff-focused/trials.csv
```
