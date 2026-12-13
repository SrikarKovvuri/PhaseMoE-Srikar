# Occupancy crossings at fixed useful work

The batch always has 64 tokens, 512 assignments and 32 active experts. Each crossing moves one assignment from an expert with 16 rows to another expert with 16 rows. The resulting 15/17 pair adds one occupied BM16 row tile. Weights, activations, assignment count and each arm's configuration stay fixed across the dose series.

Each cell gives the additional microseconds per batch versus zero crossings, as the median across trials [minimum, maximum]. Within each trial, deltas use measurements from the same randomized round. The complete public block uses stock vLLM semantics. The isolated staged vLLM down projection uses matched BF16 rounding.

## CUDA Graph event time

| Expert pairs crossing | BM16 tiles | Fixed down Δµs | vLLM down Δµs | Fixed block Δµs | Public vLLM block Δµs |
|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 0 | 0 | 0 | 0 |
| 1 | 33 | +24.1 [+19.5, +33.8] | +19.5 [+14.8, +28.2] | +76.3 [+1.5, +111.6] | +66.0 [+33.8, +71.7] |
| 4 | 36 | +82.4 [+74.8, +85.5] | +77.8 [+73.2, +91.1] | +242.7 [+221.2, +285.7] | +228.9 [+219.6, +245.8] |
| 8 | 40 | +163.3 [+144.4, +169.0] | +151.0 [+137.2, +158.2] | +497.2 [+473.6, +515.6] | +461.8 [+433.2, +474.6] |
| 16 | 48 | +328.7 [+317.4, +338.9] | +299.5 [+294.4, +331.8] | +960.5 [+944.6, +1043.5] | +920.6 [+889.3, +941.1] |

## Synchronized eager wall time

| Expert pairs crossing | BM16 tiles | Fixed down Δµs | vLLM down Δµs | Fixed block Δµs | Public vLLM block Δµs |
|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 0 | 0 | 0 | 0 |
| 1 | 33 | +26.7 [+20.0, +47.8] | +31.8 [+27.5, +66.0] | +96.5 [-1.6, +179.6] | +55.4 [+0.1, +145.1] |
| 4 | 36 | +98.0 [+62.0, +114.9] | +93.4 [+65.5, +103.8] | +258.4 [+161.3, +291.8] | +221.5 [+145.3, +369.7] |
| 8 | 40 | +164.0 [+137.8, +178.8] | +158.5 [+128.6, +196.6] | +503.7 [+428.1, +651.5] | +447.7 [+371.7, +623.9] |
| 16 | 48 | +332.1 [+300.9, +335.2] | +317.3 [+287.6, +352.3] | +964.1 [+899.1, +1019.7] | +890.5 [+739.3, +1017.2] |

The [per-shape measurements](latencies.csv) record the actual tile size and useful tile count for each arm. The [per-trial contrasts](cliff_trials.csv) and [full summary](cliff_summary.csv) also report ratios, both timing clocks in each mode, and change relative to the simultaneous fixed16 run.
