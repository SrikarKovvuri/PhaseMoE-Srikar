# What would a minimal T8 patch buy?

**A dispatch change alone misses the project gate.** On archived Qwen3.5-35B-A3B H100 measurements, switching Triton from direct to native grouping at the same tile passed 1.05× on both clocks in two of nine groups. Changing the tile as well brought it to seven of nine. The tuned standalone builder and tuned implicit grouping each passed all nine against unchanged Triton. Against tuned direct Triton, they passed one and four of nine. Against automatic FlashInfer, neither passed any group.

This reanalysis of [PhaseMoE e5be600](https://github.com/SrikarKovvuri/moe-kernel-inference/tree/e5be600) uses the archived measurements. Results against Triton apply when Triton runs. The H100 automatic path in these records used FlashInfer CuTeDSL.

## Whole-block benefit against unchanged Triton

T8 denotes eight live decode rows with 64 top-k assignments. The held-out cohort had 100 timed cases across five request groups. The fresh H100 repeat used 80 cases in four new groups. Each cohort sampled layers 0, 9, 19, 29 and 39 and steps 1, 16, 64 and 128 equally. Ratios divide unchanged latency by candidate latency. Both clocks must reach 1.05× in every group for the practical gate. Counts use unrounded values.

| Candidate | Held-out event / wall | Repeat event / wall | Groups passing | Slower event cases out of 180 |
|---|---:|---:|---:|---:|
| Retile direct only · B | 1.031 / 1.028 | 1.050 / 1.045 | 1/9 | 22 |
| Group at shipped tile · Cm | 1.036 / 1.033 | 1.045 / 1.041 | 2/9 | 64 |
| Builder at shipped tile · Dm | 1.059 / 1.054 | 1.066 / 1.060 | 6/9 | 19 |
| Implicit at shipped tile · Em | 1.064 / 1.059 | 1.069 / 1.062 | 8/9 | 11 |
| Retile and group · C | 1.060 / 1.055 | 1.069 / 1.063 | 7/9 | 11 |
| Retile and use builder · D | 1.084 / 1.077 | 1.090 / 1.082 | 9/9 | 2 |
| Retile and use implicit · E | 1.088 / 1.081 | 1.096 / 1.088 | 9/9 | 0 |

The shipped tile is 16×128×128, eight warps and three stages. The frozen direct choice changes K to 64. Frozen grouped variants use 16×64×128, four warps and three stages. The unmodified direct path N is the reference. Bm repeats the direct path on the same tile and landed within 0.2% on average in each cohort. The full attribution table is in [overall.csv](overall.csv).

At frozen grouped geometry, replacing native alignment with the builder saves 3.37 and 2.71 µs. Replacing the builder with implicit ownership saves another 0.65 and 0.84 µs. Neither change alone clears a 5% gate over its predecessor. A narrow builder plus tuned tile is a plausible experiment for the upstream Triton path. The smaller incremental advantage of the implicit reader calls for a separate evaluation.

## Dispatch risk by position and layer

| Unchanged / native grouped at shipped tile | Held-out GPU | Repeat GPU | Slower cases |
|---|---:|---:|---:|
| Step 1 | 1.1549× | 1.1616× | 0/45 |
| Step 16 | 1.0260× | 1.0300× | 17/45 |
| Step 64 | 1.0065× | 1.0058× | 20/45 |
| Step 128 | 0.9918× | 1.0157× | 27/45 |
| All except step 1 | 1.0078× | 1.0170× | 64/135 |

Step 1 gets 25% of these timing cases and just one of 128 positions in each fixed-length route trace. The remaining timed positions give no passing group for dispatch alone. The same restriction gives six of nine passing groups for tuned D and eight of nine for tuned E. These exploratory slices do not estimate throughput over all 128 positions.

All five layers improve on average on each allocation when step 1 is included. Excluding it, layers 0 and 9 regress on the first allocation. Layer 0 at step 64, layer 9 at step 128 and layer 19 at step 128 regress in their mean on both clocks on both allocations. The worst held-out case is layer 19, step 64, group 0 with eight repeated assignments. Native grouping took 4.19% longer. A 5% effect across whole request groups would not guarantee a speedup for every input. [Layer and position cuts](slices.csv) · [individual measurements](case_times.csv)

## Disjoint routing

None of the 180 primary timed blocks had disjoint routes. Minimum duplicate counts were two and three, respectively. The [all-layer captures](route_frequency.csv) include only three disjoint calls among 46,080 live T8 decode calls. There were 14,848 calls with eight or fewer repeated assignments, about 32.2%. In the corresponding low-reuse subset of timed cases native grouping on the shipped tile regressed in 26/28 held-out and 9/23 repeat cases. These descriptive bins do not constitute a tested online rule.

Separate [disjoint controls](disjoint.csv) cover two different experiments.

- Ten deliberately repacked, zero-overlap Qwen batches preserve learned rows. In routed-only timings, tuned native grouping took 3.51 µs longer than tuned direct on average and lost all ten. The tuned builder lost 0.80 µs and implicit gained 0.20 µs. The direct and grouped tiles differ here.
- Earlier Phase 2 synthetic runs used intermediate width 1,024, compared with Qwen's 512, and matched the tuned direct tile. Native grouping lost all eight disjoint seeds per device across H100 and L40S. The five-seed repeats cost 3.61 and 3.38 µs, respectively. The earlier study calls direct A, grouped Bm, builder Cm and implicit Dm. This evidence cannot give the exact cost of an untimed disjoint primary Qwen block.

## Tails and serving

The P95 of the 100 held-out GPU case medians rose from 180.27 to 183.82 µs for dispatch alone. On the repeat it fell from 170.82 to 168.50 µs. This tail over workload cases is distinct from the mean within-case P95 of 35 graph repetitions, which improved in both cohorts. Neither measures request tail latency.

[Recomputed client timings](serving.csv) show only one concurrency-eight screening pair for tuned native grouping, with +1.43% throughput versus stock Triton. There is no repeated serving measurement for dispatch alone. In the five-pair warm repeat the mean per-trial time-to-first-token P95 was 151.35 ms for unchanged Triton, 158.11 ms for the builder and 156.04 ms for implicit. The builder lost this metric in 5/5 and implicit in 4/5 pairs, even though inter-token P95 improved 2.31% and 4.38% by median paired ratios. Completion hashes differed for 29/160 and 11/160 responses against unchanged Triton. One warm deployment per variant limits attribution. Retest counterbalanced deployments before recommending a default.

## Reproduce offline

From this folder, with Python 3.10+ and no GPU packages, run

~~~powershell
python value.py --repo "PATH_TO_PHASEMOE" --out .
~~~

The script reads compressed graph records, all-layer capture histograms and request arrival arrays. It checks case coverage, historical correctness flags, dispatched paths, tile equality, complete timing permutations and request matching. It uses means of case medians for block latency and computes the two-clock threshold from paired group means. Slices can have unequal numbers of cases per group. The overall ratio always weights cases equally. Serving B is unchanged Triton, unlike the block label B. Serving ratios are medians of per-trial ratios. Neither ranking nor serving inference assumes nominal concurrency equals every executed shape.

