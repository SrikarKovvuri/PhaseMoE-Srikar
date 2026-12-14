# How sensitive was the complete-block result to laptop operating conditions?

The repeat used the same trained layer 0, ten original decode batches, 20 state fingerprints, frozen tiles, launch sequences and 500 randomized paired round orders. Every full-block numerical check passed (570/570). It began after both CPU pretrained captures had finished. The GPU spent most of this run at 210 MHz SM and 405 MHz memory. Across the five two-token groups, the median latency of the frozen integrated candidate was 19.75–23.93 times its value in the primary run. [Raw repeat](../results/raw/clock.json.gz) · [Exact order and input verification](../benchmarks/clock_compare.py).

| T | Group | Original tuned A / frozen D_parallel | Repeat tuned A / frozen D_parallel | Repeat / original D_parallel latency |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 2 | 1.104× | 1.089× | 23.46× |
| 2 | 3 | 1.082× | 1.075× | 23.84× |
| 2 | 4 | 1.307× | 1.249× | 23.93× |
| 2 | 5 | 1.112× | 1.128× | 23.15× |
| 2 | 6 | 1.682× | 1.650× | 19.75× |
| 8 | 2 | 1.058× | 1.009× | 23.54× |
| 8 | 3 | 1.056× | 1.021× | 24.08× |
| 8 | 4 | 1.045× | 1.016× | 23.95× |
| 8 | 5 | 1.037× | 1.034× | 0.98× |
| 8 | 6 | 1.067× | 1.071× | 0.99× |

Values are median paired CUDA Graph event ratios for each group; the last column divides the candidate's two group-median latencies. The repeat still cleared the 1.05× threshold on both graph clocks in every T2 group against the strongest unchanged control. One of five T8 groups cleared it. Thus the T2 benefit on this real cohort survived a large change in operating conditions; the smaller T8 advantage depended on the regime. Separate eager and wall-clock observations are retained. [Per-group repeat data](../results/processed/clock_repeat.csv) · [Numerical and eligibility audit](../correctness/CONFIRMATION.md).

A 1 Hz NVIDIA telemetry sample nearest each round start placed all 250 T2 rounds below 1,000 MHz. Of 250 T8 rounds, 176 fell in that bin and 74 at or above 1,600 MHz. Round-level bins are coarse, especially during transitions. Windows reported AC online with a low charging battery, rising from 8% to 13% across the probe and the start of the matrix run. Workload order, request data and frozen choices were held fixed. The root cause of the clock transition was not independently measured. [GPU telemetry](../results/raw/clock.json.telemetry.csv) · [Per-bin ratios and counts](../results/processed/clock_strata.csv) · [Timestamped Windows observations](../results/raw/windows_power.csv).
