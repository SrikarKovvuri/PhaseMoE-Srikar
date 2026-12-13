# Paired occupancy-boundary measurements

Each trial uses the same randomized round for both occupancy levels and all arms. Ratios and differences are computed within rounds, then summarized by their median per seed. Trial ranges span these per-seed estimates. Differences in microseconds are latency(high) minus latency(low).

Work-normalized excess is `H − wL` in microseconds or `100 × (H/(wL) − 1)` in percent, where w is the ratio of useful assignments. The 16→17 contrast uses w=17/16. The redistributed 16→mixed control preserves assignment count and uses w=1. A linear latency model is a reference for quantifying the jump.

Retention divides the production trial's change by the simultaneous fixed16 trial's change in the same scope, mode and clock. The outputs include raw delta retention, raw percentage-slowdown retention, excess-µs retention and fractional excess retention. A zero or negative fixed16 denominator leaves that trial's retention undefined. Aggregates require defined values in every trial. Negative numerators retain their sign.

## E=32, 16→17 assignments per expert

| Shape | Scope | Arm | Mode | Clock | H/L [range] | Delta µs | Excess µs | Raw delta retained | Raw slowdown retained | Excess µs retained | Excess % retained |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | block | fixed16 | eager | event | 1.680 [1.536, 1.715] | 1877.0 | 1693.1 | 100.0% | 100.0% | 100.0% | 100.0% |
| 17 | block | fixed16 | eager | wall | 1.654 [1.580, 1.693] | 1885.1 | 1712.8 | 100.0% | 100.0% | 100.0% | 100.0% |
| 17 | block | fixed16 | graph | event | 1.773 [1.746, 1.820] | 1869.8 | 1713.8 | 100.0% | 100.0% | 100.0% | 100.0% |
| 17 | block | fixed16 | graph | wall | 1.759 [1.746, 1.778] | 1901.3 | 1747.1 | 100.0% | 100.0% | 100.0% | 100.0% |
| 17 | block | phase | eager | event | 1.416 [1.386, 1.463] | 1159.2 | 984.0 | 62.2% | 61.1% | 58.1% | 57.1% |
| 17 | block | phase | eager | wall | 1.395 [1.372, 1.454] | 1190.1 | 1014.0 | 63.1% | 60.5% | 59.2% | 56.3% |
| 17 | block | phase | graph | event | 1.534 [1.512, 1.557] | 1221.1 | 1074.2 | 64.7% | 67.8% | 61.8% | 65.2% |
| 17 | block | phase | graph | wall | 1.496 [1.455, 1.547] | 1232.3 | 1076.9 | 66.0% | 65.4% | 63.4% | 62.3% |
| 17 | block | public | eager | event | 1.350 [1.335, 1.399] | 1026.6 | 850.3 | 53.5% | 51.9% | 49.3% | 47.0% |
| 17 | block | public | eager | wall | 1.348 [1.323, 1.378] | 1027.4 | 835.3 | 55.1% | 55.6% | 49.7% | 50.7% |
| 17 | block | public | graph | event | 1.461 [1.450, 1.471] | 1055.2 | 912.3 | 56.7% | 59.8% | 53.5% | 56.3% |
| 17 | block | public | graph | wall | 1.438 [1.428, 1.459] | 1072.6 | 921.0 | 56.1% | 58.6% | 52.4% | 54.9% |
| 17 | block | vllm | eager | event | 1.343 [1.331, 1.393] | 900.1 | 740.1 | 49.3% | 52.4% | 45.4% | 47.8% |
| 17 | block | vllm | eager | wall | 1.330 [1.309, 1.381] | 910.3 | 740.6 | 48.2% | 51.3% | 43.6% | 46.5% |
| 17 | block | vllm | graph | event | 1.371 [1.314, 1.395] | 875.0 | 733.1 | 46.2% | 48.2% | 42.0% | 43.9% |
| 17 | block | vllm | graph | wall | 1.333 [1.277, 1.393] | 857.4 | 696.4 | 44.4% | 44.6% | 39.4% | 39.5% |
| 17 | down | fixed16 | eager | event | 1.774 [1.735, 1.791] | 632.8 | 581.0 | 100.0% | 100.0% | 100.0% | 100.0% |
| 17 | down | fixed16 | eager | wall | 1.688 [1.547, 1.736] | 622.6 | 566.0 | 100.0% | 100.0% | 100.0% | 100.0% |
| 17 | down | fixed16 | graph | event | 1.819 [1.791, 1.825] | 615.4 | 568.7 | 100.0% | 100.0% | 100.0% | 100.0% |
| 17 | down | fixed16 | graph | wall | 1.730 [1.662, 1.771] | 638.2 | 583.6 | 100.0% | 100.0% | 100.0% | 100.0% |
| 17 | down | phase | eager | event | 1.538 [1.468, 1.576] | 394.2 | 349.0 | 65.0% | 70.9% | 62.8% | 68.3% |
| 17 | down | phase | eager | wall | 1.478 [1.434, 1.551] | 395.5 | 344.8 | 63.7% | 70.1% | 61.0% | 67.1% |
| 17 | down | phase | graph | event | 1.584 [1.554, 1.601] | 397.8 | 356.2 | 63.5% | 71.3% | 61.8% | 68.9% |
| 17 | down | phase | graph | wall | 1.515 [1.476, 1.549] | 404.7 | 357.1 | 64.0% | 70.4% | 60.7% | 67.6% |
| 17 | down | vllm | eager | event | 1.282 [1.240, 1.402] | 267.3 | 207.6 | 44.1% | 38.3% | 37.4% | 32.6% |
| 17 | down | vllm | eager | wall | 1.250 [1.223, 1.306] | 249.1 | 187.0 | 44.2% | 43.2% | 37.5% | 37.7% |
| 17 | down | vllm | graph | event | 1.395 [1.387, 1.396] | 301.6 | 253.8 | 48.1% | 48.2% | 43.5% | 43.9% |
| 17 | down | vllm | graph | wall | 1.376 [1.332, 1.388] | 323.1 | 270.9 | 51.0% | 50.3% | 46.4% | 46.0% |

The source-isolated staged vLLM down projection and public vLLM block answer different questions. Down-only projections have prepared metadata and inputs. The complete public block includes its native dynamic preparation and combination.

The [per-trial contrasts](cliff_trials.csv) include neighboring slopes on the 15→16 and 17→18 intervals and the paired difference between the boundary slope and available neighboring slopes. The [full summary](cliff_summary.csv) covers every active-expert count, mode, clock, arm and measured boundary. The [per-shape timings](latencies.csv) retain all control arms.

## Neighboring slopes and fixed-work control

Cells give the median [minimum, maximum] over trial-level paired deltas in microseconds per batch for graph event time at E=32.

| Stage and arm | 15→16 | 16→17 | 17→18 | 16→mixed | 31→32 | 32→33 |
|---|---:|---:|---:|---:|---:|---:|
| down fixed16 | 16.9 [-17.9, 22.5] | 615.4 [606.2, 643.1] | 23.6 [-7.7, 40.4] | 320.5 [306.2, 330.2] | 12.8 [-13.3, 13.3] | 578.0 [534.5, 592.4] |
| down vllm | 10.2 [4.6, 25.1] | 301.6 [292.9, 308.2] | -2.0 [-24.6, 4.6] | 172.0 [161.3, 179.7] | 4.1 [-11.3, 8.2] | 716.8 [674.3, 772.1] |
| block fixed16 | 25.1 [-56.8, 78.8] | 1869.8 [1811.5, 1966.1] | 0.5 [-87.6, 60.4] | 927.2 [902.7, 1047.0] | 6.7 [-67.6, 27.1] | 1720.8 [1692.7, 1905.7] |
| block public | 42.0 [25.6, 58.9] | 1055.2 [1049.1, 1090.0] | -73.7 [-100.4, -68.1] | 614.4 [589.3, 629.8] | -21.0 [-68.1, -0.5] | 2131.5 [2076.2, 2266.1] |
