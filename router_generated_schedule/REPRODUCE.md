# Reproducing the routed-block measurements

Run from the repository root on Linux or WSL with the RTX 4060 Laptop GPU available to one benchmark process. The [runtime notes](RUNTIMES.md) give the vLLM 0.35.0, SGLang 0.5.6 and historical vLLM environments. Use the full pinned OLMoE checkpoint as the snapshot. The large weights stay outside the repository. The [capture manifest](inputs/layer0.json) identifies the 56 actual requests, original IDs, generated next IDs, first-layer input digest and group splits.

```bash
SNAP=/mnt/d/phasemoe-tools/model-ranged
RT=/tmp/phasemoe-router-v035/env/bin/python
CAP=/home/skovvuri/phasemoe-venv/bin/python
OUT=$(mktemp -d)
export CUDA_HOME=/tmp/phasemoe-audit-toolkit
export PATH="$CUDA_HOME/bin:/tmp/phasemoe-prod-runtime/bin:$PATH"
"$CAP" router_generated_schedule/schedule_oracle.py
"$CAP" -m pytest -q router_generated_schedule/test_analysis.py
```

The repository includes the captured BF16 inputs. To repeat the original CPU capture, use Transformers 4.46.3, PyTorch 2.9.0, safetensors and accelerate in the capture environment. The full pretrained CPU model performs a batched prefill and a real greedy generation step with its KV cache. The benchmark uses its layer-zero inputs.

```bash
"$CAP" -m router_generated_schedule.capture --snapshot "$SNAP" --output "$OUT/layer0.safetensors" --manifest "$OUT/layer0.json"
"$RT" -m router_generated_schedule.check_producers --output "$OUT/producer_checks.json"
"$RT" -m router_generated_schedule.check_packed --output "$OUT/packed_checks.json"
"$RT" -m router_generated_schedule.check_native_calls --snapshot "$SNAP" --output "$OUT/trace.json.gz"
"$RT" -m router_generated_schedule.check_native_calls --factory --snapshot "$SNAP" --output "$OUT/factory_trace.json.gz"
```

To refit and confirm the configurations and the complete-strategy choices, run these steps sequentially. The compact reader is generated from the installed, hash-checked expert source. All ordinary allocations and GPU launches relevant to each method occur within its timed callable. Initial weight transfer, profiler collection and verification run outside the timed intervals.

```bash
"$RT" -m router_generated_schedule.run train --snapshot "$SNAP" --output "$OUT/train.json.gz" --frozen "$OUT/frozen.json"
"$RT" -m router_generated_schedule.select_strategy --snapshot "$SNAP" --frozen "$OUT/frozen.json" --stress "$OUT/producer_checks.json" --output "$OUT/select.json.gz" --selection "$OUT/selection.json"
common=(--snapshot "$SNAP" --frozen "$OUT/frozen.json" --selection "$OUT/selection.json")
"$RT" -m router_generated_schedule.model_compare train "${common[@]}" --output "$OUT/model_train.json.gz" --model-choices "$OUT/model_choices.json"
"$CAP" -m router_generated_schedule.budget --primary-train "$OUT/train.json.gz" --model-train "$OUT/model_train.json.gz" --frozen "$OUT/frozen.json" --model-choices "$OUT/model_choices.json" --out "$OUT/budget_choices.json"
"$RT" -m router_generated_schedule.run confirm "${common[@]}" --output "$OUT/confirm.json.gz"
"$RT" -m router_generated_schedule.model_compare confirm "${common[@]}" --model-choices "$OUT/model_choices.json" --budget-choices "$OUT/budget_choices.json" --output "$OUT/model_confirm.json.gz"
"$RT" -m router_generated_schedule.supplement "${common[@]}" --budget-choices "$OUT/budget_choices.json" --model-choices "$OUT/model_choices.json" --out "$OUT"
"$RT" -m router_generated_schedule.analyze "$OUT/confirm.json.gz" --selection "$OUT/selection.json" --selection-archive "$OUT/select.json.gz" --stress "$OUT/producer_checks.json" --output "$OUT/results"
"$RT" -m router_generated_schedule.model_report --raw "$OUT/model_confirm.json.gz" --choices "$OUT/model_choices.json" --out "$OUT/results"
"$CAP" -m router_generated_schedule.native_sensitivity --raw "$OUT/model_confirm.json.gz" --choices "$OUT/model_choices.json" --out "$OUT/results"
"$RT" -m router_generated_schedule.trace_report --raw "$OUT/method_trace.json.gz" --out "$OUT/results/method_launches.csv"
```

For direct replay use the repository's `frozen.json`, `selection.json`, `model_choices.json` and `budget_choices.json` together. The equal-budget native control uses the first 11 rounds per tile and workload with the public tile sweep's scoring rule. For offline analysis, give the report commands the corresponding archives in [raw](raw). The external comparison runs in a separate process after these measurements. [External runtime and command](RUNTIMES.md).

The supplemental analysis verifies the per-request routes against the original capture groups and compares the frozen candidate with all five native controls. To regenerate the report from the checked-in files into a fresh directory, run the following from the repository root.

```bash
"$CAP" -m router_generated_schedule.analyze_supplement --output "$OUT/supplement-report"
```
