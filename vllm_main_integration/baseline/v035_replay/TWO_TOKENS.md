# Two-token replay on vLLM 0.35.0

The frozen, tuned complete candidate used 7.3% less GPU time than the best unchanged path in the fixed decode mix on vLLM 0.35.0 (1.078×). The original run measured 1.129×, and its sensor-logged repeat measured 1.115×. One of six depth/phase combinations cleared 1.05× on both clocks in every input group, compared with two in the earlier runs. All three measurements used the original input captures.

| Fixed decode mix, 15 request-group/layer observations | Original GPU | Prior sensor GPU | Phase 1 GPU | Phase 1 wall |
| --- | ---: | ---: | ---: | ---: |
| Native routing, direct / forced grouped | 1.057× | 1.049× | 1.082× | 1.074× |
| Fixed custom routing, direct / separate native grouping | 1.058× | 1.058× | 1.077× | 1.070× |
| Fixed custom routing, separate native grouping / integrated schedule | 1.044× | 1.041× | 1.011× | 1.012× |
| Fixed custom routing, direct / integrated grouped | 1.104× | 1.102× | 1.089× | 1.083× |
| Best of five unchanged controls / tuned complete candidate | 1.129× | 1.115× | 1.078× | 1.071× |

Each aggregate divides sums of within-group median latencies across the three layers and five held-out request groups. The 1.102× historical comparison changes the execution policy and emits the grouped schedule during routing. The middle two rows measure those changes separately. The five unchanged native controls include public functional and model paths at default and tuned settings. The strongest comparator is chosen independently per group and clock. [Fixed-mix totals](t2_totals.csv) · [Paired group measurements](t2_trials.csv).

| Phase | Layer | Original GPU | Prior sensor GPU | Phase 1 GPU [5-group range] | Phase 1 wall [range] | Phase 1 GPU saved, µs | Both clocks pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Decode | 0 | 1.083× | 1.080× | 1.062× [1.041, 1.207] | 1.054× [1.052, 1.186] | 49.4 | No |
| Decode | 8 | 1.027× | 1.027× | 1.007× [1.002, 1.236] | 1.004× [0.985, 1.202] | 5.6 | No |
| Decode | 15 | 1.124× | 1.113× | 1.097× [0.992, 1.219] | 1.077× [0.983, 1.194] | 73.1 | No |
| Prefill | 0 | 1.080× | 1.063× | 1.010× [0.997, 1.058] | 1.018× [0.996, 1.057] | 7.2 | No |
| Prefill | 8 | 1.083× | 1.079× | 1.063× [0.997, 1.261] | 1.053× [0.988, 1.238] | 52.1 | No |
| Prefill | 15 | 1.267× | 1.284× | 1.160× [1.064, 1.313] | 1.121× [1.051, 1.262] | 103.6 | Yes |

The cell comparison uses median within-round native/candidate ratios and signed differences, followed by the median across five input groups. Each group has 50 randomized paired rounds per clock and mode. Archived high-overlap demonstrations make up another 10 cases at layer zero and are kept separate. All 40 observed T2 route records and frozen configurations matched the originals. Every tested output and router gate passed on both replay states. The release software and source digests matched. GPU clocks and power were unlocked. The data do not establish why the margin changed. [Cell results](t2_cells.csv) · [Verified checks](t2_checks.csv) · [Raw replay](../../results/raw/t2_v035.json.gz) · [Telemetry](../../results/raw/t2_v035.json.telemetry.csv) · [Commands](../../REPRODUCE.md#reproduce-the-prior-release).

The prior sensor repeat reported a median 1,635 MHz SM clock, 53.1 °C and 28.4 W across 224 polls. The phase-1 repeat reported 2,580 MHz, 73.3 °C and 47.8 W across 236 polls. Both median memory clocks were 8,001 MHz. One isolated 588.21 W reading in the new log is suspect because the next-largest reading was 53.76 W. These whole-run sensor readings include setup and idle time. The uncontrolled operating point is a plausible contributor to the difference between runs. [Previous sensor log](../../../retest_vllm/01_direct_grouped/raw/confirm_sensor.json.telemetry.csv) · [Phase 1 sensor log](../../results/raw/t2_v035.json.telemetry.csv).
