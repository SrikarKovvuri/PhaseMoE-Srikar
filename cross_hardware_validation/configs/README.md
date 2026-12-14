# Frozen choices

Each shape has a separate selection file in the corresponding GPU directory. They contain the shipped configuration, each method's tile, development scores and backend controls. These are the inputs used by the actual deployments. Keeping them alongside the raw measurements avoids a second, potentially inconsistent copy.

| Shape | L40S | H100 |
|---|---|---|
| Real T2 and serving | [selection](../results/l40s/kernel/selection.json) | [selection](../results/h100/kernel/selection.json) |
| Real T8 | [selection](../results/l40s/kernel/selection_real_t8.json) | [selection](../results/h100/kernel/selection_real_t8.json) |
| E64 T2 | [selection](../results/l40s/kernel/selection_e64_t2.json) | [selection](../results/h100/kernel/selection_e64_t2.json) |
| E128 T4 | [selection](../results/l40s/kernel/selection_e128_t4.json) | [selection](../results/h100/kernel/selection_e128_t4.json) |
| E256 T8 | [selection](../results/l40s/kernel/selection_e256_t8.json) | [selection](../results/h100/kernel/selection_e256_t8.json) |

See the [configuration search](../benchmarks/kernel/design.py) and [candidate selection protocol](../benchmarks/kernel/README.md). The serving manifest stores a digest of the exact selection and records all prompts, lengths and arrival schedules. Use the [launcher](../modal/launch.py) to change time limits. Run a new development search in a separate campaign when changing hardware or the search space.
