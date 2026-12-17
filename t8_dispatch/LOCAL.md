# Local T8 search on the RTX 4060 Laptop GPU

**Grouping helps against direct execution. No tested variant convincingly improves on the best grouped alternatives.** The tuned stripe kernel has the lowest mean of the 24 GPU case medians at 1,237.33 µs, while SGLang alignment with Triton has the lowest corresponding synchronized wall mean at 1,459.47 µs. Selecting the fastest method on evaluation data is descriptive. Ballot was fastest on the single development input.

Each entry below divides reference time by stripe time for each case, then takes the median of 24 paired ratios. The first number uses GPU events and the second uses synchronized wall time. Matched uses choice 0 for every arm with N=64, K=64, four warps and three stages. Tuned uses each arm's frozen winner from eight choices. Stripe computes a transposed projection over eight rows, using ballots to find and group assignments. Its direct and SGLang controls retain the transposed projection.

| Reference / stripe | Matched GPU / wall | Tuned GPU / wall | Tuned stripe wins on both clocks | Tuned groups ≥1.05× on both |
|---|---:|---:|---:|---:|
| Direct Triton | 1.1295 / 1.1196 | 1.1284 / 1.1164 | 24/24 | 4/4 |
| Direct stripe | 1.1353 / 1.1288 | 1.1267 / 1.1091 | 24/24 | 4/4 |
| Native grouping | 1.0036 / 1.0022 | 1.0081 / 0.9963 | 10/24 | 0/4 |
| Standalone builder | 1.0026 / 0.9965 | 1.0074 / 0.9996 | 11/24 | 0/4 |
| SGLang alignment | 1.0032 / 1.0007 | 1.0048 / 1.0013 | 9/24 | 0/4 |
| Implicit | 1.0035 / 0.9996 | 1.0045 / 1.0013 | 12/24 | 0/4 |
| Ballot | 1.0010 / 0.9970 | 1.0032 / 1.0023 | 9/24 | 0/4 |
| Stripe with SGLang alignment | 1.0007 / 0.9967 | 1.0007 / 0.9992 | 5/24 | 0/4 |
| Singleton shortcut | 1.0007 / 1.0019 | 0.9996 / 0.9938 | 5/24 | 0/4 |

All eight grouped paths cleared 1.05× against direct in each of four request groups using ratios of the means of six paired case medians per group. Tuned stripe cleared that bar in 22 of 24 individual cases against direct. Against tuned SGLang alignment the event ratio ranged from 0.9636× to 1.0337×. Stripe won only one of four group comparisons on both clocks. The transposed shape without grouping was essentially tied with direct at 1.0000× GPU and 1.0024× wall. The matched tile index controls N, K, warps and stages. Stripe's eight-row execution differs from the ordinary 16-row Triton geometry by design.

**Sensitivity.** Excluding step one, tuned direct / stripe falls to 1.1145× GPU and 1.0906× wall. SGLang / stripe is 1.0044× and 1.0087×. Two additional synthetic controls were held separate. Direct / stripe reached only 1.0012× GPU with disjoint assignments and 2.0639× with all tokens selecting the same eight experts. Each control has a single input.

**Checks and limits.** All 574 saved graph validations report bitwise equality to direct/0 for the up projection, weighted down projection and final sum. Maximum relative L2 errors against the separate FP32 computation with BF16 boundaries were 0.001669, 0.001707 and 0.001853 or less. Maximum absolute error was below 0.00782. This checks recorded outcomes. The raw file contains error statistics and equality flags rather than the underlying output tensors.

The study used synthetic BF16 weights, activations and scores with 256 experts, hidden width 2,048 and intermediate width 512. Only expert IDs came from pretrained Qwen3.5 traces, with four groups, layers 9 and 29, and positions 1, 64 and 128. Timing covered metadata, both projections, activation and reduction. Routing, the shared expert, serving, padding and cross-device execution are outside this result. One laptop session, one development input and 13 shuffled replay rounds per evaluation case leave small differences sensitive to noise.

Run from the repository root with Python 3.10+.

~~~sh
python t8_dispatch/local_stats.py t8_dispatch/results/local.jsonl
~~~

The CPU reducer checks the capture hash and exact routes, randomization order, development choices, coverage, graph checks and timing values. [Case medians](results/local_cases.csv) and [paired comparisons](results/local_pairs.csv) include both clocks, per-group ratios and the controls. Use `--out` to change the destination.

