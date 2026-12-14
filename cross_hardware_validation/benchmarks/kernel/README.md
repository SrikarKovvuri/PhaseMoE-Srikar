# Phase 2A • Complete routed MoE blocks

Run from the repository root in the pinned GPU environment. The Modal driver runs this entry point once per GPU.

```bash
python -m cross_hardware_validation.benchmarks.kernel.run \
  --snapshot /weights/model --out /out/l40s/kernel
```

Use a fresh output directory for a new trial. Repeating the command resumes completed data files on the same device type and package versions. The real suites always run first. The default 300-second limit applies only to starting another synthetic bank. Use `--optional-seconds 0` to allow all banks under an external deadline, `--real-only` to omit the synthetic banks, or `--no-profile` to skip diagnostics. The `--smoke` mode exercises all shapes with fewer cases, two tiles and three rounds. It cannot establish a speedup.

## Comparisons

The factory consumes BF16 hidden states and includes projection, top-8 selection, metadata, both expert projections, SwiGLU, weighting and reduction. Timing covers one complete CUDA Graph replay on one stream. Each paired round shuffles all arms. The wall interval spans event recording through synchronization. The GPU interval uses the corresponding CUDA events. Setup, reference checks, warmup, capture and profiling occur outside these intervals.

| Key | Meaning |
| --- | --- |
| `auto` | Unmodified automatic backend, recorded separately when it differs from Triton. FlashInfer can select its own tactics during development warmup. |
| `shipped` | vLLM Triton with its default configuration. |
| A | Unchanged Triton dispatch with the tile selected in development. |
| B | Native grouped alignment and compute. B versus A tests the direct-dispatch shortcut on eligible shapes. |
| C | PhaseMoE standalone builder with native routing and grouped expert arithmetic. |
| D | Implicit grouping inside both projections. Only block heights 16 and 32 are supported. Silent fallback fails the run. |
| E | Parallel projection and integrated top-8 schedule generation on the 64-expert model. |
| Bm, Cm, Dm, Em | Corresponding method at A's geometry, when supported. |
| `separate` | Parallel projection and selection plus separate builder at A's geometry. Comparison with Em isolates the schedule fusion step. |

Inspect `factory_*.json` to distinguish production and controlled comparisons. `controlled=true` means a second factory was restricted to Triton, with both factories using the same checkpoint and each backend's own weight layout. The automatic backend remains in the paired comparison. The production control is `auto` in that case. Otherwise it is the faster eligible result of A and shipped for each case and clock. This conservative envelope can be faster than either single fixed baseline. For fixed tuned A comparisons, read the A contrasts in `intervals.csv`.

## Inputs and selection

- Screening uses real group 0 and controlled seed 101 at shipped geometry. Search uses group 1 and seed 102. Both have 12 paired rounds. Each method gets the device's shipped tile, four Phase 1.5 alternatives and one eight-warp alternative, deduplicated and restricted to supported shapes. On SM90 two additional choices vary the shipped pipeline depth and warp count individually. The matched arms keep the winning unchanged Triton geometry. The H100 diagnostic also inspects compiled instructions outside timing.
- For each real shape the lowest mean event median over development cohorts and phases wins per arm. For synthetic banks the score averages disjoint, uniform and moderate development cases. Failed checks disqualify configurations. The serving ranking puts candidates more than 5% slower than A on disjoint development cases last. Within 0.5% of the best in the same risk group, prefer the earliest letter. `selection.json` records T2 choices and search costs before confirmation. Other shapes have separate selection files.
- Real T2 uses all 60 Phase 1.5 cases across both cohorts, prefill and decode, layers 0, 8 and 15, groups 2 through 6. T8 uses ten layer-0 decode cases. Each receives 50 paired rounds. The exact T2 overlap sweep also uses 50 rounds, with five label permutations at each shared count from zero through eight. Its solved hidden states use the trained layer-0 router.
- Synthetic E64/T2, E128/T4 and E256/T8 use deterministic random expert weights, hidden states solved for prescribed routes and 25 paired rounds per case. Uniform seeds are 301–325. Disjoint, moderate and identical each use seeds 201–203. Moderate shares two expert labels across all tokens. Every synthetic token has eight distinct IDs and the real router must reproduce the ordered labels.

Each method must pass the [Phase 1.5 checks](../../../implicit_grouping/benchmarks/checks.py) on the timed input and a changed input. These include poisoned graph outputs, eager versus replay agreement, IDs, probability checks, native, staged BF16 and FP32 references. C and D additionally require bitwise agreement with native grouped intermediate and final outputs at matched geometry. Full-model equivalence requires separate serving checks.

## Local audit and reduction

These commands only read existing archives and regenerate derived files. They use the Python standard library and this repository.

```bash
dir=cross_hardware_validation/results/l40s/kernel
for cmd in audit reduce uncertainty; do
  python -m cross_hardware_validation.benchmarks.kernel.$cmd --root "$dir"
done
```

- `raw/*.json.gz` stores paired samples, order, gate results, IDs, probabilities, input hashes, occupancy and dispatch. `launch_from_dispatch` derives Triton grid and useful tiles from actual dispatch, routes and geometry. CUPTI records physical launch dimensions separately in `profiles/` where available. Five diagnostic replays per method give stage medians, launch counts, registers and shared memory. Occupancy estimates in trace metadata are estimates. Stage times from a profiler can differ from event timing. Unknown backend events retain their kernel symbols.
- `audit.json` checks raw hashes, paired timing structure, selection replay, development separation, numerical flags and the Phase 1.5 T2 input hashes. Inspect failed checks and any changed route IDs before interpreting results.
- `cases.csv` and `summary.csv` report case medians and equal-case arithmetic means. Speedups divide the sum of control medians by the sum of candidate medians. Use `production_speedup` against the production control. `speedup` always compares against the Triton envelope. Strong results require five distinct groups and at least 50 rounds per group, with median paired production speedup of at least 1.05 on both clocks in every group and valid numerical checks.
- `intervals.csv` contains paired comparisons and exploratory 95% percentile bounds. Cluster resampling retains all cases from the same group index, including the same index across layers, phases and cohorts. It enumerates all ordered samples with replacement for three to five groups and uses 2,000 deterministic resamples for larger samples. It omits bounds below three groups and excludes comparisons with failed gates. Small group counts and multiple comparisons limit inference. The bounds do not replace the five-group criterion.
