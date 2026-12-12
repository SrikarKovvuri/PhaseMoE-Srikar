# When expert overlap matters to direct indexing

**Direct indexing beat the tuned grouped path on some small, low-overlap
batches. Across 52 held-out workload cells, it never beat fused-metadata
grouped execution by 1.05× in every trial on either clock.** With eight
tokens, disjoint routing gave direct and fused-metadata nearly the same
complete graph event time (4.15 vs 4.10 ms). When all tokens selected the
same eight experts, direct took 2.86 ms versus 0.61 ms for fused-metadata.
Both runs had 64 assignments. Concentration reduced the grouped work much
more than it reduced the direct work.

## Comparing weight reuse

D5 gives each routing assignment one output row. For T tokens and top-8
routing, it visits A=8T expert weight matrices per projection, regardless
of overlap. If E experts are active, A−E visits repeat an expert accessed
by another assignment. Each distinct BF16 down matrix is 4 MiB. With the
gate and up matrices, the corresponding footprint is 12E MiB. The logical
projection weight payload for D5 is 12A MiB.

Grouped B and fused-metadata grouped F perform the same matrix work as one
another. They share an expert's weights across each tile of rows and make
U=Σ ceil(count/BLOCK_M) matrix visits. The logical excess for D5 relative
to either alternative is 12(A−U) MiB per block. These counts describe kernel
work. Repeated weight accesses can hit cache, and effective DRAM traffic
requires hardware counters. Complete block timings include routing metadata
when required, gate/up/SwiGLU, down and weighted combination.

Speedups below use comparator latency divided by D5 latency. Values above
one favor D5. Each value applies to paired measurements of the same route,
activations and weights. Synthetic alternating trials use two inputs, so
occupancy ranges include both routes from each seed. A performance threshold
of 1.05× requires every trial to reach it.

## Exploratory training

The primary decisions below use the separately captured confirmation runs.
The training measurements are retained afterwards to show how the
expectations were formed.

## Held-out decision

Seeds 0, 11 and 22 covered 246 complete-block rows. D5 participated in 156
of those rows (52 cases × three seeds) including 40 synthetic cases, six
captured first-layer prefill traces and six eight-token prefixes of those
same traces. All 312 direct-arm checks matched historical grouped
bit-for-bit and passed the numerical thresholds against staged BF16 and
unrounded FP32. The maximum absolute error against unrounded FP32 was
0.00839. Timings exclude reference checks.
[Held-out raw samples](../block_study/raw/confirm.json.gz)

Each cell below gives median **B/D5, F/D5** complete-graph event ratios.
An expert is selected at most once per token. Minimum overlap is entirely
disjoint through T=8 and distributes assignments evenly thereafter.
Random/skewed active-expert ranges include both alternating inputs and all
three seeds. Maximum overlap uses eight experts throughout. Minimum overlap
uses min(8T, 64).

| T | Random active | Skewed active | Maximum overlap | Skewed | Random | Minimum overlap |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 8 | 8 | 1.12, 0.97 | 1.06, 0.99 | 1.15, 1.02 | 1.13, 0.99 |
| 2 | 13–16 | 10–12 | 0.79, 0.70 | 0.89, 0.80 | 1.08, 0.99 | 1.13, 1.05 |
| 3 | 18–24 | 13–14 | 0.49, 0.44 | 0.75, 0.73 | 1.03, 0.98 | 1.06, 0.99 |
| 4 | 22–30 | 14–17 | 0.41, 0.37 | 0.56, 0.53 | 0.98, 0.90 | 1.03, 0.99 |
| 6 | 31–37 | 16–19 | 0.31, 0.28 | 0.44, 0.42 | 0.79, 0.75 | 1.02, 0.99 |
| 8 | 38–44 | 16–21 | 0.24, 0.21 | 0.34, 0.31 | 0.70, 0.68 | 1.02, 0.99 |
| 12 | 46–52 | 19–22 | 0.16, 0.14 | 0.29, 0.27 | 0.53, 0.51 | 0.67, 0.65 |
| 16 | 51–60 | 21–23 | 0.11, 0.10 | 0.25, 0.23 | 0.45, 0.43 | 0.50, 0.49 |
| 24 | 60–62 | 23–24 | 0.12, 0.10 | 0.19, 0.17 | 0.33, 0.31 | 0.34, 0.33 |
| 32 | 61–64 | 23–25 | 0.09, 0.08 | 0.15, 0.14 | 0.26, 0.24 | 0.27, 0.25 |

Under graph replay, D5 exceeded 1.05× over B on *both* event and synchronized
wall clocks in every seed for three cases: T=1 random, T=1 maximum and T=3
minimum. T=2 minimum passed on events alone (1.06–1.14× versus 1.04–1.13×
on the wall). Its median F/D5 event ratio rounds to 1.05×, but the trial
range was 1.00–1.05× and the wall range was 0.99–1.04×. T=1 minimum passed
on wall alone. At T=1 the route families share the same occupancy histogram,
so these different labels do not establish an overlap effect at one token.
Absolute latency varied with the laptop state. Pairing within each trial is
essential.

In eager mode 13 of 52 cells passed both clocks against B: every T=1 family,
T=2 minimum/random/skewed, T=3 minimum/random, T=4 minimum/random, and T=6
and 8 minimum. **None passed against F.** For T=8 disjoint assignments,
B/D5 eager event and wall speedups both ranged 1.09–1.13×. Against F these
ranges were 0.97–1.01× and 0.96–1.03×. The D5 advantage over B in eager
submission therefore offers little guidance for selecting between D5 and F.

At T=8 with maximum overlap, each expert had eight assignments. D5 made
64 projection visits versus eight grouped visits. The unique three-matrix
footprint was 96 MiB, while the D5 logical payload was 768 MiB. The three
graph F/D5 event ratios ranged 0.21–0.23× and the wall ratios 0.23–0.25×.
At T=32 the most even route already has four assignments per active expert.
D5 makes 256 visits versus 64 grouped visits there. The same comparison
gave 0.25–0.27× on both graph clocks. These observations describe a
relationship between weight reuse and timings without assigning a hardware
cache-miss cost to every repeat visit.

### Six first-layer prefill traces

Each source has its own labeled probe numbering. Full traces use the
captured router IDs and weights. Weights and input activations in the expert
block are synthetic. Every cell is a complete-graph event latency in ms
except the occupancy and tile columns. U is grouped row tiles per projection,
and the direct visit count for each entry is 8T.

| Capture | T | Active | Mean per active | Max | U | B (ms) | F (ms) | D5 (ms) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| First-layer probe 00 | 88 | 60 | 11.73 | 71 | 76 | 4.14 | 4.22 | 35.22 |
| First-layer probe 01 | 87 | 64 | 10.88 | 79 | 75 | 4.20 | 4.01 | 34.31 |
| First-layer probe 02 | 93 | 62 | 12.00 | 69 | 81 | 4.35 | 4.31 | 37.35 |
| WikiText probe 00 | 128 | 60 | 17.07 | 90 | 95 | 4.94 | 4.78 | 52.06 |
| WikiText probe 01 | 128 | 64 | 16.00 | 94 | 97 | 4.96 | 4.78 | 51.40 |
| WikiText probe 02 | 128 | 62 | 16.52 | 104 | 96 | 5.04 | 4.88 | 52.19 |

Across full-trace trials, graph F/D5 event ratios were 0.09–0.13× and wall
ratios were 0.09–0.13×. The eight-token prefixes also favored F in every
trial. They used 31–39 of the available experts at mean occupancy 1.64–2.06.
Of 64 direct visits, 25–33 repeated an expert beyond its first assignment.
Graph F/D5 event ratios were 0.49–0.70× and wall ratios were 0.51–0.69×.
These prefixes preserve prefill routing and are distinct from autoregressive
decode. [Captured prefill inputs](../investigation/inputs/manifest.json)

## Exploratory strategy training

There were 120 strategy-training rows, including 60 with D5 at T≤32.
The three training seeds (101, 202, 303) informed the dispatch decision.
On random routes, D5 beat grouped B in the graph at T=1. F removed most of
that advantage. At T=2, random routes showed 1.02–1.07× B/D5 graph event
and 0.96–1.00× F/D5. Maximum overlap moved those ranges to 0.71–0.80×
and 0.63–0.71×, respectively. [Strategy-training raw samples](../block_study/raw/strategy-train.json.gz)

| T | Active experts, random | Grouped row tiles, maximum overlap | B/D5 graph, random | F/D5 graph, random | B/D5 graph, maximum overlap | F/D5 graph, maximum overlap |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 8 | 8 | 1.08 | 0.97 | 1.13 | 1.02 |
| 2 | 13–16 | 8 | 1.06 | 0.98 | 0.75 | 0.65 |
| 3 | 20–23 | 8 | 0.97 | 0.91 | 0.52 | 0.46 |
| 4 | 25–28 | 8 | 0.89 | 0.84 | 0.39 | 0.34 |
| 6 | 32–38 | 8 | 0.82 | 0.79 | 0.28 | 0.25 |
| 8 | 40–45 | 8 | 0.71 | 0.68 | 0.21 | 0.19 |
| 12 | 47–54 | 8 | 0.54 | 0.54 | 0.15 | 0.13 |
| 16 | 53–57 | 8 | 0.44 | 0.43 | 0.12 | 0.11 |
| 24 | 60–64 | 16 | 0.34 | 0.33 | 0.12 | 0.10 |
| 32 | 62–64 | 16 | 0.31 | 0.29 | 0.09 | 0.08 |

All maximum-overlap routes use eight active experts. At T=1 the "random" and
"maximum" labels both mean eight singletons. Different IDs, order, timings
and clocks can still change the trial medians. At T=8, maximum overlap
induces 56 repeat visits beyond the initial eight, with 96 MiB of distinct
weights. Random routes induced 19–24 repeats, 40–45 useful grouped row tiles
and 480–540 MiB of distinct weights. With maximum overlap the block took
2,980 µs on D5, 663 µs on B and 595 µs on F in graph event time. The
synchronized wall equivalents were 3,044, 731 and 659 µs.

Eager execution moves the crossover. At T=2 with maximum overlap, trial
event speedups over B were 1.06–1.26× and synchronized wall speedups were
1.06–1.23×. Against F those dropped to 0.71–0.76× and 0.72–0.78×. At
T=32 with random routing all 256 D5 visits touched just 62–64 distinct
experts. Graph medians were 12,794 µs D5, 3,936 µs B and 3,769 µs F.
The 120 numerical checks for D5 (two inputs from each direct-arm training
row) matched the original grouped output bit-for-bit and passed both the
staged BF16 and unrounded FP32 acceptance tests. Training numbers describe
the observed workload families and require independent confirmation.
