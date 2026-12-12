# Launch counts and cache controls

Measured on NVIDIA GeForce RTX 4060 Laptop GPU using PyTorch 2.9.0+cu128, Triton 3.5.0, and CUDA runtime 12.8.

## Original one-call kernel census

Each cell counts device kernel activities observed by CUPTI after warm-up. The graph rows count constituent GPU kernels inside a replay. A copy helper called `memcpy32_post` is itself recorded in the kernel category. Ordinary memory-copy and memset activities and host API calls have separate categories.

| Profile | T=1 | T=8 | T=32 | T=128 |
|---|---:|---:|---:|---:|
| Historical grouped | 19 | 19 | 19 | 18 |
| Tuned grouped prep | 11 | 11 | 11 | 10 |
| Fused prep | 1 | 1 | 1 | 1 |
| Tuned grouped, eager | 14 | 14 | 14 | 13 |
| Tuned grouped, graph | 17 | 14 | 14 | 13 |
| Fused grouped, eager | 4 | 4 | 4 | 4 |
| Fused grouped, graph | 4 | 4 | 4 | 4 |
| Direct, eager | 3 | 3 | 3 | — |
| Direct, graph | 3 | 3 | 3 | — |
| Precomputed grouped, eager | 3 | 3 | 3 | 2 |
| Precomputed grouped, graph | 3 | 3 | 3 | 2 |

The kernel census found discrepancies. T=1 graph_B recorded 17, expected 14. T=128 B3 recorded 2, expected 3. T=128 B4 recorded 2, expected 3. T=128 metadata_F recorded 1, expected 2. T=128 B3 has unexpected final grouped kernel names.

The historical call increased peak PyTorch-allocated memory by 56,320 bytes at T=1, 429,056 bytes at T=8, 1,710,080 bytes at T=32, 6,834,176 bytes at T=128. These increments exclude previously allocated weights, workspaces and graph pools.

## Guarded follow-up

A second capture places each invocation between open and close kernels on the execution stream. Each marker's grid dimension identifies its call. Four shuffled repetitions exercised every arm at T=1 and T=128. The table lists algorithm kernels, copy-helper kernels and separate memory activities per call in that order. All four counts agreed for each listed method.

| Method | T=1 | T=128 |
|---|---:|---:|
| Historical grouped | 19 / 0 / 3 | 19 / 0 / 3 |
| Tuned grouped prep | 11 / 0 / 3 | 11 / 0 / 3 |
| Fused prep | 1 / 0 / 0 | 2 / 0 / 0 |
| Tuned grouped, eager | 14 / 0 / 3 | 14 / 0 / 3 |
| Tuned grouped, graph | 14 / 3 / 0 | 14 / 0 / 3 |
| Fused grouped, eager | 4 / 0 / 0 | 5 / 0 / 0 |
| Fused grouped, graph | 4 / 0 / 0 | 5 / 0 / 0 |
| Direct, eager | 3 / 0 / 0 | — |
| Direct, graph | 3 / 0 / 0 | — |
| Precomputed grouped, eager | 3 / 0 / 0 | 3 / 0 / 0 |
| Precomputed grouped, graph | 3 / 0 / 0 | 3 / 0 / 0 |

The observed copy-helper kernel names were `memcpy32_post`. At T=1 graph B has 14 algorithm kernels and 3 copy-helper kernels. At T=128 the guarded trace verifies all 2 kernels from the frozen metadata implementation and all three precomputed grouped stages, beginning with `_gate_up`. Profiling and latency use separate runs.

The [guarded raw data](raw/guarded.json.gz) retain the marker grid, call schedule and all recorded kernel, memcpy and memset activities.

## Cache controls

All cases use a high-overlap route with eight active experts. Each cell reports control latency / fixed latency, as the median of three seed ratios [minimum, maximum]. A ratio above 1 means the control took longer. The fixed column gives the median of the three fixed trial medians in microseconds. B is tuned grouped, F is fused metadata with grouped compute, and D is direct-indexed execution.

Within each round every method sees the same inputs in randomized order. Each seed has 24 paired rounds per control. Controls run in a fixed sequence, so comparisons can include clock or thermal drift. Input changes and synchronization before each method fall outside timing. Every control refreshes its activation buffer before the timed call, which can warm those inputs.

The controls change activation values at a fixed address, routes and routing weights, the input address while keeping the values fixed, or a complete weight bank. All-changed alternates input and weight addresses, input values, and routes. Each input/weight pair also has its own graph and intermediate buffers. Each bank stays selected for the entire randomized method round. Cache contents can persist between method calls.

### Eager synchronized wall latency

| T | Arm | Fixed µs | Values | Route | Input address | Weight bank | All changed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | B | 1033.7 | 1.60 [1.06, 1.60] | 1.05 [0.95, 1.22] | 1.24 [0.89, 1.58] | 1.05 [0.87, 1.12] | 1.27 [1.03, 1.62] |
| 1 | F | 663.0 | 1.87 [1.01, 1.89] | 1.01 [0.97, 1.08] | 1.11 [1.09, 1.79] | 0.97 [0.91, 1.00] | 1.62 [1.02, 1.76] |
| 1 | D | 642.9 | 1.85 [1.02, 1.86] | 1.00 [1.00, 1.07] | 1.07 [0.95, 1.81] | 1.03 [0.94, 1.09] | 1.65 [1.02, 1.75] |
| 8 | B | 1139.2 | 1.04 [0.94, 1.05] | 1.01 [0.88, 1.23] | 1.03 [0.86, 1.04] | 0.98 [0.90, 1.11] | 0.97 [0.92, 0.99] |
| 8 | F | 711.6 | 1.03 [0.97, 1.14] | 1.04 [0.90, 1.21] | 1.03 [0.90, 1.04] | 1.01 [0.97, 1.04] | 0.98 [0.94, 1.00] |
| 8 | D | 3090.9 | 1.01 [0.88, 1.01] | 0.94 [0.91, 1.01] | 0.94 [0.93, 1.02] | 1.01 [0.92, 1.01] | 1.01 [0.88, 1.06] |
| 32 | B | 1583.5 | 1.02 [0.99, 1.03] | 0.99 [0.98, 0.99] | 1.00 [0.98, 1.02] | 1.02 [0.94, 1.19] | 1.00 [0.98, 1.10] |
| 32 | F | 1111.0 | 1.00 [0.99, 1.01] | 1.01 [1.01, 1.02] | 1.02 [1.02, 1.05] | 1.04 [0.97, 1.11] | 1.02 [0.97, 1.09] |
| 32 | D | 11418.9 | 1.00 [0.99, 1.01] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [0.99, 1.00] | 1.00 [1.00, 1.00] |
| 128 | B | 4379.3 | 1.03 [1.02, 1.03] | 0.98 [0.86, 1.01] | 0.96 [0.88, 1.01] | 0.97 [0.81, 0.97] | 0.95 [0.85, 1.05] |
| 128 | F | 3759.4 | 1.01 [0.99, 1.04] | 0.99 [0.95, 1.03] | 0.99 [0.95, 1.01] | 1.00 [0.92, 1.01] | 0.98 [0.96, 1.01] |

### CUDA Graph event latency

| T | Arm | Fixed µs | Values | Route | Input address | Weight bank | All changed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | B | 620.1 | 2.07 [1.01, 2.09] | 1.00 [0.96, 1.02] | 1.06 [1.02, 1.96] | 0.98 [0.96, 1.02] | 1.90 [1.03, 1.92] |
| 1 | F | 533.6 | 2.05 [1.00, 2.12] | 1.00 [0.99, 1.00] | 1.08 [0.97, 1.98] | 1.00 [0.94, 1.02] | 1.85 [1.02, 1.94] |
| 1 | D | 573.2 | 1.92 [0.98, 1.92] | 0.99 [0.97, 1.00] | 1.17 [0.99, 1.81] | 0.98 [0.95, 1.00] | 1.77 [1.01, 1.79] |
| 8 | B | 670.8 | 1.05 [0.97, 1.11] | 1.04 [0.91, 1.11] | 1.01 [0.94, 1.05] | 0.99 [0.98, 1.00] | 1.00 [0.96, 1.00] |
| 8 | F | 597.2 | 1.03 [0.97, 1.11] | 1.04 [0.90, 1.15] | 1.01 [0.91, 1.04] | 0.98 [0.92, 0.98] | 0.98 [0.93, 0.99] |
| 8 | D | 2984.8 | 1.00 [0.89, 1.00] | 0.94 [0.93, 1.00] | 0.95 [0.94, 1.01] | 1.00 [0.95, 1.00] | 1.02 [0.90, 1.06] |
| 32 | B | 1074.2 | 1.00 [1.00, 1.01] | 1.00 [1.00, 1.01] | 1.01 [1.01, 1.01] | 1.01 [1.00, 1.02] | 1.01 [1.00, 1.02] |
| 32 | F | 922.4 | 1.00 [1.00, 1.01] | 1.00 [0.99, 1.00] | 0.99 [0.98, 1.01] | 1.01 [1.01, 1.02] | 1.00 [0.99, 1.02] |
| 32 | D | 11211.5 | 1.00 [1.00, 1.01] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.01] |
| 128 | B | 3506.5 | 1.01 [1.00, 1.02] | 1.01 [1.00, 1.01] | 1.00 [1.00, 1.05] | 1.00 [0.98, 1.03] | 1.01 [1.01, 1.04] |
| 128 | F | 3345.1 | 1.01 [1.00, 1.03] | 1.02 [1.00, 1.02] | 1.02 [1.00, 1.05] | 1.02 [0.99, 1.03] | 1.01 [0.99, 1.05] |

### Does the advantage over tuned grouped survive rotation?

Each cell lists token counts at which all three seeds reach 1.05× over tuned grouped. The comparison uses methods within a control and uses the clock named in its row.

| Clock | Candidate | Fixed | Alternate weights | All changed |
|---|---|---|---|---|
| Eager wall | F | 1, 8, 32, 128 | 1, 8, 32, 128 | 1, 8, 32, 128 |
| Eager wall | D | 1 | 1 | 1 |
| Graph event | F | 1, 8, 32 | 1, 8, 32 | 1, 8, 32 |
| Graph event | D | 1 | 1 | 1 |

## Reproduce

```sh
python block_study/diagnostics.py --output runs/cache.json.gz
python block_study/profile_guarded.py --output runs/guarded.json.gz
python block_study/cache_summary.py --input runs/cache.json.gz --guarded runs/guarded.json.gz --output runs/CACHE.md
```

The [raw result](raw/cache.json.gz) includes each profiled kernel name, launch grid, stream, timestamp and duration, allocator peak increments, paired order and all three timing clocks. The [telemetry](raw/cache.json.telemetry.csv) records the laptop operating state.
