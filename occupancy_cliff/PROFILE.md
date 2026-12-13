# Public vLLM kernel timeline

Four shuffled, device-marker-delimited CUDA Graph replays per arm, with one fresh matched routing seed (1701). Times below are median GPU microseconds from CUPTI. Span runs from the start of the first public activity through the end of the last.
Observed kernel count per replay was 6 across 16 intervals.

| Configuration | Rows/expert | M/N/K, warps | Padded rows | Productive M tiles | Gate/up | Down | Alignment | Other stages¹ | GPU span |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| archived | 16 | 16/64/64, 4 | 512 | 32 | 1297.4 | 689.3 | 43.2 | 85.7 | 2115.8 |
| archived | 17 | 16/64/64, 4 | 1024 | 64 | 1980.5 | 1046.7 | 44.4 | 90.2 | 3162.1 |
| frozen | 16 | 16/64/64, 4 | 512 | 32 | 1298.1 | 690.2 | 43.2 | 85.9 | 2117.3 |
| frozen | 17 | 32/128/32, 4 | 1024 | 32 | 1614.2 | 817.8 | 45.5 | 90.3 | 2568.4 |

¹ Includes route-ID conversion, SwiGLU, output reduction and any helper activities. Kernel durations exclude gaps between launches. The raw trace retains all names, start times, grids, stream IDs, guards and durations. The first projection precedes SwiGLU and computes gate/up. The second follows it and computes down.

- Archived gate/up grid X 2944 → 3008, kernel time 1.527×.
- Archived down grid X 2944 → 3008, kernel time 1.519×.
- Frozen gate/up grid X 2944 → 1264, kernel time 1.243×.
- Frozen down grid X 2944 → 1264, kernel time 1.185×.

The measured public graph launches the stock weighted down epilogue. The separate alignment check uses the same native CUDA operator and configuration, and verifies every assignment against its original expert. The reported grid includes CTAs that can return before doing matrix arithmetic. Productive tiles count the device-produced expert blocks.

Use the paired confirmation for the latency decision. This instrumented single-seed trace describes where GPU time was spent. [Raw guarded trace](raw/public_timeline.json.gz).

```bash
/tmp/phasemoe-prod-runtime/bin/python -m occupancy_cliff.profile_public --wheel /tmp/phasemoe-prod-0112 --output /tmp/timeline.json.gz --report /tmp/PROFILE.md
```
