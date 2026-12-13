# Historical E=32 occupancy boundaries

The fixed PhaseMoE kernel used BM16/BN64/BK64 and four warps. Each of 32 active experts received the same number of assignments. The original sweep shuffled shapes independently within each seed. The rows below match shapes by seed and compare per-shape medians from seven samples. The original execution order does not pair individual rounds across occupancies. M=18 was absent.

## Graph event latency in microseconds

| Stage | M15 | M16 | M17 | M18 | M31 | M32 | M33 |
|---|---:|---:|---:|---|---:|---:|---:|
| gate | 1,330.2 | 1,348.6 | 2,265.1 | Missing | 2,662.4 | 2,675.7 | 3,424.3 |
| down | 675.8 | 716.8 | 1,164.3 | Missing | 1,438.7 | 1,431.6 | 1,817.6 |
| total | 2,213.9 | 2,264.1 | 3,655.7 | Missing | 4,368.4 | 4,419.6 | 5,517.3 |

## Matched graph-event changes

Three values in each cell correspond to seeds 0, 11 and 22. Delta is high minus low. Excess subtracts the high latency predicted by scaling the lower latency with useful assignment count. The prediction is a reporting reference.

| Stage | M | Latency ratio | Delta µs | Excess µs |
|---|---|---|---|---|
| gate | 15→16 | 1.014, 0.985, 1.084 | +18.4, -19.5, +111.6 | -70.2, -108.2, +23.0 |
| gate | 16→17 | 1.669, 1.735, 1.572 | +902.1, +964.6, +824.3 | +817.9, +882.6, +734.3 |
| gate | 31→32 | 1.011, 1.036, 0.942 | +29.7, +95.2, -159.7 | -55.7, +9.3, -248.9 |
| gate | 32→33 | 1.253, 1.310, 1.314 | +676.9, +854.0, +819.2 | +593.2, +767.8, +737.8 |
| down | 15→16 | 1.061, 0.983, 1.158 | +41.0, -11.3, +105.5 | -4.1, -56.5, +61.0 |
| down | 16→17 | 1.621, 1.747, 1.570 | +445.4, +497.7, +440.3 | +400.6, +456.0, +392.1 |
| down | 31→32 | 1.022, 1.033, 0.929 | +30.7, +47.1, -106.5 | -14.5, +0.7, -155.2 |
| down | 32→33 | 1.265, 1.297, 1.295 | +378.9, +441.3, +413.7 | +334.1, +394.9, +369.8 |
| total | 15→16 | 1.023, 0.976, 1.143 | +50.2, -54.3, +312.3 | -97.4, -204.0, +166.2 |
| total | 16→17 | 1.605, 1.680, 1.460 | +1370.1, +1490.9, +1152.0 | +1228.6, +1354.0, +995.5 |
| total | 31→32 | 1.023, 1.028, 0.948 | +100.4, +122.9, -238.6 | -39.0, -18.0, -385.4 |
| total | 32→33 | 1.227, 1.313, 1.280 | +1004.5, +1407.0, +1205.2 | +866.4, +1266.6, +1070.5 |

These tile-boundary measurements covered one PhaseMoE configuration. The new experiment measures production and fixed PhaseMoE within the same randomized rounds. [Historical raw rounds](../block_study/raw/scaling.json.gz) · [Historical workload and timing source](../block_study/scaling.py).
