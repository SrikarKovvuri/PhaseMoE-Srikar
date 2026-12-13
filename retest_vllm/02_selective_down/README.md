# Selective down projection

The grouped gate/up projection and native SwiGLU are unchanged throughout. The three interventions add classification, divert the singleton weighted FC2s to vector dot products, and move those same dot products into the slot-ordered combination. Fused and separate singleton variants use the same Triton reduction, multiply by the original routing probability, then cast back to BF16 before combination in FP32. Floating-point differences between the grouped tensor-core FC2 and singleton dot are checked against native and independent FP32 outputs.

The [earlier selective study](../../investigation/README.md) found no repeatable full-block gain, and the [homogeneous FC2 study](../../occupancy_specialized_down/README.md) favored grouped execution. Against the actual vLLM implementation, the number of workload/layer cells clearing 1.05× in all five groups on both graph clocks was **0/9 for this downstream change alone**, **0/9 after native-schedule router fusion**, and **0/9 for the independently tuned complete candidate versus the strongest of five native controls**.

## Real routed block

At each request group the native projection and fused router are crossed with every downstream variant. The increment column isolates grouped versus fused-singleton FC2 with the fused router held fixed. The two comparison columns use the independently selected, separately tuned complete candidate `tuned_F_fused`. A production target requires the event and synchronized wall ratios to reach 1.05× in each of the five request groups.

| Workload | Layer | Effect with native routing | Increment after fusion | Against five native controls | Against prior router | Production target (GPU / wall) |
|---|---:|---:|---:|---:|---:|---|
| decode | 0 | 0.932× (-115 µs) | 0.932× (-124 µs) | 0.956× (-86 µs) [0.949, 0.965] | 0.919× (-143 µs) | miss / miss |
| decode | 8 | 0.924× (-178 µs) | 0.928× (-169 µs) | 0.952× (-114 µs) [0.934, 0.960] | 0.920× (-190 µs) | miss / miss |
| decode | 15 | 0.927× (-166 µs) | 0.930× (-178 µs) | 0.947× (-124 µs) [0.940, 0.955] | 0.916× (-201 µs) | miss / miss |
| old_decode | 0 | 0.902× (-77 µs) | 0.884× (-77 µs) | 1.008× (+6 µs) [1.004, 1.032] | 0.928× (-51 µs) | miss / miss |
| old_mixed_decode | 0 | 0.936× (-103 µs) | 0.927× (-114 µs) | 0.960× (-64 µs) [0.950, 0.965] | 0.922× (-136 µs) | miss / miss |
| old_prefill | 0 | 0.938× (-129 µs) | 0.934× (-152 µs) | 0.954× (-103 µs) [0.937, 0.966] | 0.920× (-181 µs) | miss / miss |
| prefill | 0 | 0.926× (-171 µs) | 0.925× (-167 µs) | 0.954× (-105 µs) [0.942, 0.954] | 0.923× (-167 µs) | miss / miss |
| prefill | 8 | 0.926× (-151 µs) | 0.933× (-133 µs) | 0.943× (-122 µs) [0.933, 0.955] | 0.905× (-200 µs) | miss / miss |
| prefill | 15 | 0.934× (-110 µs) | 0.931× (-110 µs) | 0.951× (-84 µs) [0.931, 0.971] | 0.906× (-154 µs) | miss / miss |

## Affected stage on controlled routes

Stage timing starts at the actual BF16 SwiGLU output and includes classification, grouped FC2, any singleton GEMV and final combination. These example medians summarize 15 held-out expert/slot permutations. The full per-level and per-seed results include every zero-to-six matched-overlap control and zero-to-sixteen singleton intervention.

| Injected IDs | Singletons | Grouped / classification control | Control / separate GEMV | Separate / fused |
|---|---:|---:|---:|---:|
| all_shared | 0 | 0.714× | 1.120× | 0.888× |
| singletons | 0 | 0.874× | 1.050× | 0.952× |
| matched_overlap | 6 | 0.858× | 1.003× | 0.986× |
| singletons | 16 | 0.879× | 0.866× | 1.047× |
| disjoint | 64 | 0.935× | 0.735× | 1.190× |

The no-diversion control still classifies all assignments and runs the fused combination logic with all diversion flags false. A singleton’s original grouped FC2 tile has owner -1: vLLM skips its expert weights and executes its original masked-zero path. A separate singleton grid is launched even when it has zero live rows. With 64 singletons the grouped heavy projection still launches and processes only masked tiles. The fused version removes the separate singleton launch, while its combination grid always executes. Classifier buffers and all launches are charged. Full calls retain vLLM’s original allocation of gate/down workspace and final output, plus the classifier’s two buffers.

Separate-versus-fused singleton outputs agreed bitwise in 540/540 diagnostic stage cases and 540/540 full expert-block cases. Failed real methods: []. Failed diagnostic modes: []. A fused router numerical failure occurred: False. The corpus in [raw/results.json.gz](raw/results.json.gz) includes changed-input and poisoned-output checks, paired event/wall timing, route histograms and guarded launch profiles. The five native controls retain their own stock/frozen tuning contracts. Seven complete tile configurations, paired with 16- or 32-column singleton vectors, were tested per method on development data. The compact reader is timed only as a separate complete comparator.

[Per-request ratios](trials.csv) · [Five-trial thresholds](summary.csv) · [Incremental microseconds](interactions.csv) · [Fixed-mix totals](aggregate.csv) · [Stage latency](stage.csv) · [All diagnostic cases](diagnostic.csv)

All 126 [poisoned selector-workspace replays](raw/poison_checks.json) passed with changed routes under graph capture. Eighteen checked the two-token overlap policy's assignment metadata. The other 108 checked the eight-token classifier's singleton flags and heavy tile owners with diversion on and off.

The benchmark's built-in sensor logger could not find nvidia-smi on PATH. An [independent WSL sampler](raw/external_sensors.csv) began during the synthetic screen and covers all training and real-input confirmation timings. The first synthetic screening intervals lack a simultaneous reading from this sampler.

```bash
python -m retest_vllm.02_selective_down.run --snapshot /path/to/olmoe --out /tmp/selective/raw/results.json.gz
python -m retest_vllm.02_selective_down.report --raw /tmp/selective/raw/results.json.gz --output /tmp/selective
```
