# Reproduction and scope

Run commands from the PhaseMoE root, with Python assertions enabled. Keep the existing [execution study](../execution_study/) next to this directory. All raw comparisons and timing order are included. Git base for this work was `e5be600`.

## Offline, no GPU or Modal account

Use Python 3.12, with Matplotlib for the chart. The following commands validate the records and regenerate the derived CSVs and figure.

```sh
python -B t8_dispatch/test_masks.py
python t8_dispatch/local_stats.py t8_dispatch/results/local.jsonl
python t8_dispatch/summary.py t8_dispatch/results/h100.jsonl.gz t8_dispatch/results/h100_repeat.jsonl.gz t8_dispatch/results/l40s.jsonl.gz t8_dispatch/results/l40s_local_reference.jsonl.gz t8_dispatch/results/l40s_frozen.jsonl.gz
python t8_dispatch/plot.py
python t8_dispatch/history/value.py --repo . --out t8_dispatch/history
python -B t8_dispatch/patch/test_native_t8.py --source /path/to/vllm-6b5f9435
```

The final command requires an unmodified [vLLM source snapshot](https://github.com/vllm-project/vllm/tree/6b5f9435bee7b3a2ec187fb79251f28711980432). See [the patch notes](patch/README.md) for the three required files. The test checks their hashes and only writes to a temporary copy.

## Local GPU

Follow the [Linux environment and source pin](../execution_study/REPRODUCE.md). The local run used Python 3.12, CUDA toolkit 12.6, PyTorch 2.9.0+cu128, Triton 3.5.0 and an RTX 4060 Laptop under WSL. Set `CUDA_HOME` and `PHASE_VLLM` to the toolkit and source snapshot at `349acd674cd14ca3e41774ebf9e6b134bb35bd07`. Use a new filename. The script refuses to overwrite raw outputs.

```sh
PYTHONPATH=. python t8_dispatch/search.py --smoke --out /tmp/t8-smoke.jsonl
PYTHONPATH=. python t8_dispatch/search.py --out /tmp/t8-local.jsonl
python t8_dispatch/local_stats.py /tmp/t8-local.jsonl --out /tmp/t8-stats
```

The local driver searches eight configurations per method. It chooses one tile for both projections using one development workload and retains the first common tile for matched comparisons. [Local report](LOCAL.md) documents exact checks, controls and limitations. Host-side tensor contract checks were strengthened after the local run. A second smoke run passed.

## Remote runs and dependencies

[cloud.py](cloud.py) creates one time-limited Modal application per invocation and returns a compressed JSONL archive. It requires the Phase 3 pretrained checkpoint and captured activation volumes (`phasemoe-3-qwen-2508b24-weights` and `-states`), the Phase 2 compile cache and the [pinned image](../cross_hardware_validation/modal/launch.py). Follow [Phase 3](../qwen35_validation/) to populate missing inputs. The public route JSON alone cannot recreate pretrained activations. The launcher checks per-file SHA-256 on activation load and mounts states and weights read-only. Compile caches can change. Use the existing Git repository with all tracked study sources, plus the adjacent execution study and this directory.

These commands incur charges. Use an authorized account, a **fresh output directory** by setting `T8_OUT`, and check account rates and outstanding usage first. Do not delete the archived ledger. The launcher uses a project-specific USD 15 guard and an USD 1.19 ceiling on the sum of this study’s estimated costs and the next reservation. These are launch-time estimates, not provider-enforced account limits. The first L40S command reproduces the cross-device failure and is optional. The device-reference run timed out after seven complete tiles in this investigation. Its raw data remain available. The recovery allocation selected each method's best of those seven from that archive, then evaluated without retuning. For direct replication of the frozen evaluation, copy only the original `l40s_local_reference.jsonl.gz` into a new output directory and run the final command with that directory as T8_OUT. If your device-reference trial finishes normally, use those results directly. A new development run may cover a different number of tiles depending on compile cache and time limits.

```sh
export T8_OUT="$(mktemp -d)"
python t8_dispatch/cloud.py --pack-only
python t8_dispatch/cloud.py --gpu h100
python t8_dispatch/cloud.py --gpu l40s --source /path/to/vllm-6b5f9435
python t8_dispatch/cloud.py --gpu h100 --repeat
python t8_dispatch/cloud.py --gpu l40s --source /path/to/vllm-6b5f9435 --device-reference
python t8_dispatch/cloud.py --gpu l40s --source /path/to/vllm-6b5f9435 --resume
```

## Reading the archives

- `start` and `factory` record versions, driver, thermal and power snapshots, actual selection, router and autotuning. `compiled` records static PTX counts and resources. These are not dynamic hardware counters.
- `probe` checks integration. `tune` uses layer 19, development group 0, steps 1, 64 and 128. Each method gets the same candidate grid of stock and up to nine alternatives. Pick the lowest mean ratio of case medians to stock Triton across the three inputs. H100 repeat loads the initial `freeze` without another search. Warm up auto on development inputs for each layer on each allocation.
- `test` records the complete pretrained MoE block at layers 0, 9, 19, 29 and 39 and positions 1, 16, 64 and 128. It retains route IDs, checks, per-arm configs, launch order, all event and wall samples and input hashes. The weights hash in a case refers to routing probabilities. The factory loads the model weights from the pinned checkpoint. H100 used 25 rounds per case and 35 on the repeat. `fixed` and `diagnostic` are separate routed-only checks. The same eight requests within a group are reused across layers and positions.
- A and A2 are automatic. N is stock Triton. B is tuned direct, C tuned native grouping, D standalone builder and E the earlier ownership kernel. Cm and Em retain stock geometry. `sg` uses SGLang's source-derived histogram with stock projection code. `stripe`, `stripe_direct`, `stripe_sg` and `singleton` use the new transposed eight-wide projection. Suffixes `_at_stripe` and `_at_E` identify borrowed settings. Compare using `dispatch` and `implementation` rather than the underlying harness action letter alone. `patch` refers to the two method substitutions described in [port.py](port.py). Its actual guard decision is `guard_active`.
- Each `*_cases.csv` contains case medians in µs. The `*_summary.csv` event and wall columns are mean times. Columns such as `A_event` are baseline / candidate speedups. `A_event_wins` counts cases in which the candidate beats automatic. Results are descriptive, with equal weight per case. The historical data under [history](history/) use earlier implementations and separate label conventions.

