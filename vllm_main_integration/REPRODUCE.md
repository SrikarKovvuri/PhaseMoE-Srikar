# Reproduce the Phase 1 experiment

This runbook starts from the PhaseMoE checkout and the published OLMoE checkpoint. It reproduces the v0.35 control, the pinned-main resident-layer benchmark, schedule correctness checks, guarded production patch, unmerged CUDA comparator, and report tables. Use one local Linux/WSL CUDA device for the measured phases. Run the blocks in order in one Bash shell. Keep the GPU exclusive while measuring.

## Check the runtime and checkpoint

Use Python 3.12, Git, a CUDA-compatible driver, and a toolkit with `nvcc` for the optional CUDA comparator. Set `CUDA_HOME` to the local toolkit. On WSL, include `/usr/lib/wsl/lib` on PATH for telemetry. Create the pinned vLLM environment following the [wheel download and verification commands](environment/README.md). Those commands define `RUN`, `RT`, `PIN` and `WHL`, create an upstream checkout in `$RUN/vllm`, and record the installed Python and binary provenance in `$RUN/provenance.json`. Use a fresh run directory each time. The official wheel SHA-256 must begin `bd2e6ab78835`. Run all Python commands below from the **PhaseMoE repository root**. Record the report revision alongside the measurements.

```bash
set -euo pipefail
ROOT=$PWD
V=vllm_main_integration
RAW="$RUN/results/raw"
PROC="$RUN/results/processed"
PROFILE="$RUN/profiling"
mkdir -p "$RAW" "$PROC"
git rev-parse HEAD > "$RUN/phasemoe-revision.txt"
export PATH="/usr/lib/wsl/lib:$CUDA_HOME/bin:$PATH"
unset PYTHONPATH PHASEMOE_TILES_JSON
nvidia-smi -q > "$RUN/nvidia-smi.txt"
"$RT" -m pip freeze > "$RUN/stock-pip-freeze.txt"
```

The resident factory uses the pinned vLLM runtime and Transformers 5.22.0. CPU capture uses a separate historical Transformers OLMoE implementation. The local CPU capture interpreter had torch 2.9.0+cu128, Transformers 4.46.3, Accelerate 1.1.1, Safetensors 0.8.0, Hugging Face Hub 0.36.2, and tokenizers 0.20.3. CPU capture streams the full checkpoint decoder layers into host memory, computes eight saved prefill positions and four successive greedy decode inputs, and saves BF16 states entering layers 0, 8 and 15. The subsequent benchmark loads only these three layers' MLP weights. [CPU model loader](../production_baseline/streaming.py) · [Capture implementation](../retest_vllm/capture.py).

```bash
python3.12 -m venv "$RUN/capture-env"
CAP="$RUN/capture-env/bin/python"
"$CAP" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0
"$CAP" -m pip install transformers==4.46.3 accelerate==1.1.1 safetensors==0.8.0 huggingface_hub==0.36.2 tokenizers==0.20.3
MODEL_REV=6d84c48581ece794365f2b8e9cfb043c68ade9c5
FULL="$RUN/olmoe-0924"
"$RUN/capture-env/bin/hf" download allenai/OLMoE-1B-7B-0924 --revision "$MODEL_REV" --local-dir "$FULL" \
    --include '*.safetensors' '*.json'
BANK="$RUN/resident-layers"
"$CAP" -m retest_vllm.stage_weights --snapshot "$FULL" --dest "$BANK" --manifest "$RUN/weight-hashes.json"
"$CAP" -c 'import json,sys; a,b=sys.argv[1:]; assert json.load(open(a)) == json.load(open(b))' \
    "$RUN/weight-hashes.json" "$V/environment/layer_weights.json"
```

An existing checkout of the pinned model can be used as `FULL`. Staging compares all 579 tensor byte strings with the source shards. Set `BANK="$FULL"` to use the complete local checkpoint directly. Weight loading and staging run outside the measured interval.

## Reuse or regenerate the request cohorts

The development file holds the original retest's seven groups of eight prompts. Training/selection read only groups 0 and 1. Held-out fresh cohort 1 and the independently chosen heterogeneous cohort use their own manifests; each has five held-out groups numbered 2–6. The oldest first-layer captures have a different file schema and are loaded internally by the `old_*` controls. [Cohort 1 prompts](baseline/capture.py) · [Second cohort rationale](baseline/EXTERNAL.md) · [Heterogeneous prompts](baseline/diverse.py).

```bash
DEV=retest_vllm/inputs/states.safetensors
FRESH="$V/baseline/inputs/states.safetensors"
EXT="$V/baseline/external/states.safetensors"
"$CAP" - "$DEV" "$FRESH" "$EXT" <<'PY'
import hashlib, json, sys
from pathlib import Path
for value in sys.argv[1:]:
    data = Path(value)
    manifest = json.loads(data.with_name("manifest.json").read_text())
    assert hashlib.sha256(data.read_bytes()).hexdigest() == manifest["input_sha256"]
    assert len(set(manifest["prompts"])) == 56
    assert manifest["layers"] == [0, 8, 15]
    print(data, manifest["input_sha256"])
PY
```

To regenerate all four prompt/activation sets from the full model, write to fresh directories. Safetensors container metadata can change between serializers. For independently generated files compare manifest request IDs and greedy outputs, then compare tensor names, shapes, dtypes and contents. Identical file hashes also establish identical contents.

```bash
mkdir -p "$RUN/captures"
"$CAP" -m router_generated_schedule.capture --snapshot "$FULL" --output "$RUN/captures/layer0.safetensors" --manifest "$RUN/captures/layer0.json"
"$CAP" -m retest_vllm.capture --snapshot "$FULL" --output "$RUN/captures/development"
"$CAP" -m vllm_main_integration.baseline.capture --snapshot "$FULL" --output "$RUN/captures/fresh"
"$CAP" -m vllm_main_integration.baseline.diverse --snapshot "$FULL" --output "$RUN/captures/external"
```

## Reproduce the prior release

The independent release replications cover [T2 grouping and the tuned candidate](baseline/v035_replay/TWO_TOKENS.md), [the deeper T8 captures and matched stock paths](baseline/v035_replay/EIGHT_TOKENS.md) and [the original high-overlap T8 workload](baseline/v035_replay/README.md).

The historical control needs a separate `V035` interpreter with `vllm==0.35.0` at `4cc0dd4cb95e7cbe783e2532778520cfda95b914`. That harness verifies its installed source hash. It uses the earlier first-layer routes, tiles and matched native/split/integrated controls; the stored v0.35 result belongs to this release. [Historical environment](../router_generated_schedule/RUNTIMES.md) · [Recorded release replay](baseline/v035_replay/README.md).

```bash
python3.12 -m venv "$RUN/v035-env"
V035="$RUN/v035-env/bin/python"
"$V035" -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 \
    vllm==0.35.0 flashinfer-python==0.7.6.post1 transformers==5.22.0
"$V035" -m retest_vllm.baseline.run --old --snapshot "$BANK" --output "$RAW/replay_v035.json.gz"
"$CAP" -m retest_vllm.baseline.report "$RAW/replay_v035.json.gz" --out "$RUN/v035-replay"
"$V035" -m retest_vllm.01_direct_grouped.repeat --snapshot "$BANK" --out "$RAW/t2_v035.json.gz"
"$V035" -m retest_vllm.baseline.run --layers 0 8 15 --snapshot "$BANK" --output "$RAW/t8_prior_v035.json.gz"
"$CAP" -m vllm_main_integration.baseline.v035_replay.compare t2 "$RAW/t2_v035.json.gz" --out "$RUN/v035-replay"
"$CAP" -m vllm_main_integration.baseline.v035_replay.compare t8 "$RAW/t8_prior_v035.json.gz" --out "$RUN/v035-replay"
```

The two deeper-layer release replays read the original corpus under `retest_vllm/inputs` and its existing frozen configurations. The independent current-main study uses the newly captured states under `vllm_main_integration/baseline/inputs` and a subset of the historical inputs. The comparisons check the old release's provenance and workload identity. After generating `confirm.json.gz` below, build the same-input, unmodified model-factory comparison with `"$CAP" -m vllm_main_integration.baseline.v035_replay.compare versions "$RAW" --out "$RUN/v035-replay"`. For the old 4060 host, `CUDA_HOME=/tmp/phasemoe-audit-toolkit` and prepending `/usr/lib/wsl/lib:$CUDA_HOME/bin:/tmp/phasemoe-prod-runtime/bin` to `PATH` enables compiler and sensor collection on WSL.

## Stage and test the production patch

Use the isolated upstream branch at the pinned base that was created during environment setup. Apply the saved production diff and construct an overlay from its Python files. The official installed wheel supplies the same compiled extensions for both paths. The tests patch the reference entry point temporarily to compare actual schedule tensors. Point pytest at the PhaseMoE copy so upstream-wide test plugins are unnecessary. [Branch diff](patches/small-align.patch) · [Upstream test diff](patches/small_align_tests.patch) · [Guard and invariants](upstream_candidate/DESIGN.md).

```bash
UP="$RUN/vllm"
test "$(git -C "$UP" rev-parse HEAD)" = "$PIN"
git -C "$UP" apply --check "$ROOT/$V/patches/small-align.patch"
git -C "$UP" apply "$ROOT/$V/patches/small-align.patch"
git -C "$UP" apply --check "$ROOT/$V/patches/small_align_tests.patch"
git -C "$UP" apply "$ROOT/$V/patches/small_align_tests.patch"
OVERLAY="$RUN/candidate"
"$RT" "$V/environment/overlay.py" "$UP" "$OVERLAY"
"$RT" -m pip install pytest
PYTHONPATH="$OVERLAY:$ROOT" "$RT" -m pytest -q "$V/upstream_candidate/test_small_align.py"
PYTHONPATH="$OVERLAY:$ROOT" "$RT" -m vllm_main_integration.correctness.schedule_probe \
    --out "$RAW/production_metadata.json.gz"
"$RT" -m vllm_main_integration.correctness.report_schedule \
    "$RAW/production_metadata.json.gz" "$RUN/schedule_trials.csv"
```

With CUDA Compute Sanitizer support, run the same poisoned/changed-input checks under memcheck. The original laptop's WDDM debugger interface rejected instrumentation. A completed Python archive confirms the application checks; a clean sanitizer result additionally requires the tool's successful exit and its error summary. [Local sanitizer output](correctness/memcheck.log).

```bash
PYTHONPATH="$OVERLAY:$ROOT" compute-sanitizer --tool memcheck --error-exitcode 7 \
    --log-file "$RUN/memcheck.log" "$RT" -m vllm_main_integration.correctness.schedule_probe \
    --stress-only --out "$RAW/sanitized_schedule.json.gz"
```

## Tune, freeze and evaluate current main

The [default-off two-token grouping branch](03_two_token_grouping/BRANCH_CONTROL.md) is another upstream source experiment. Follow its separate recipe from a clean copy of the same pin. It has its own overlay and runs the switch off and on in real factory instances using the same weights. Keep the small-alignment and grouping patches in separate checkouts to reproduce the recorded comparisons.

These commands use the **stock interpreter without a candidate PYTHONPATH**. The benchmark stages A through G inside the pinned factory, sharing the same native expert implementation. `G_native` loads exactly the saved branch diff under an alias so the two executions can be interleaved. Three warm-up calls per measured mode precede randomized paired rounds. `train` uses nine development rounds per tile and method; `select` interleaves the chosen tiles in 50 development rounds. `frozen.json` records tile choices. `selected.json` records the independent selection of strategies, including the best native-router strategy. `frozen_native_policy.json` is the earlier ablation based on tile-sweep scores. Preserve all three before confirmation.

```bash
"$RT" -m vllm_main_integration.benchmarks.smoke --snapshot "$BANK"
mainrun() { "$RT" -m vllm_main_integration.benchmarks.run "$1" --snapshot "$BANK" --out "$RAW" "${@:2}"; }
mainrun train --inputs "$DEV" --train-rounds 9
"$RT" -m vllm_main_integration.benchmarks.secondary "$RAW"
mainrun select --inputs "$DEV"
mainrun stress
mainrun overlap --rounds 50
"$RT" -m vllm_main_integration.environment.clock_reasons --out "$RAW/clock_reasons.csv" \
    --until "$RAW/clock.json.gz" --seconds 7200 &
SENSOR_PID=$!
mainrun confirm --inputs "$FRESH" --layers 0 8 15 --rounds 50
mainrun external --inputs "$EXT" --layers 0 8 15 --rounds 50
mainrun shapes --inputs "$FRESH" --rounds 50
mainrun matrices --rounds 50
mainrun clock --inputs "$FRESH" --rounds 50
wait "$SENSOR_PID"
```

The default tile catalog includes the stock settings for the actual shape. To evaluate the **original frozen choices** on another independent sample of the same 4060 configuration, copy the archived `results/raw/frozen.json` and `selected.json` into a new raw directory and start at confirmation. Record that choice and its source hashes. To reproduce the methodology on another architecture, start from training with that device's own tile space. The heterogeneous cohort times a predefined subset of the arms, including the development winners. Its `external_decode` and `external_prefill` labels refer to local runs with different prompts.

The shapes sweep covers executed T=1,2,3,4,5,6,7,8,9,12,16,17,24,32,64,128. T above eight uses packed or repeated prefill rows; padded graph probes record live and executed T separately. The overlap sweep controls shared experts at T2. The matrices sweep checks the older controlled assignment families and times designated anchors. Fresh decode state fingerprints and the full route census distinguish request groups, generation steps and model depths. [Timing implementation](benchmarks/timing.py) · [Case construction and equivalence gates](benchmarks/confirmation.py) · [Controlled matrices](benchmarks/matrices.py).

## Profile the 4060 and test the competing CUDA proposal

On WSL, the supplemental clock repeat can also record line power and battery state without modifying the power plan. From a separate Windows PowerShell terminal in the PhaseMoE checkout, set `$RawWindows` to the Windows path of the same raw directory, then run the following before starting the repeat. The sampler stops when the repeat archive appears. The recorded host-power observations cover only their own timestamps.

```powershell
& .\vllm_main_integration\environment\host_power.ps1 -OutputCsv (Join-Path $RawWindows 'windows_power.csv') -StopAfterFile (Join-Path $RawWindows 'clock.json.gz')
```

The CUPTI diagnostic and alternating-weight controls used the archived development-cohort input **file**, with held-out groups selected by the profiler. Collect them separately from ordinary timing. See the [profile report](profiling/README.md) for the exact optional Nsight Compute command, the counter permission result, and the graph/eager boundary.

```bash
for phase in trace cache; do
    "$RT" -m vllm_main_integration.benchmarks.profile "$phase" --snapshot "$BANK" --inputs "$DEV" --out "$PROFILE"
done
"$RT" "$V/profiling/summarize.py" --dir "$PROFILE"
```

For open vLLM PR #72289, compile the pinned original and the proposed row-stride change with the same nvcc flags, and compare both on identical IDs. The CUDA helper targets SM89. The full-layer diagnostic retains the stock router and replay layout and includes the matched original CUDA compilation and the unmodified wheel as controls. Running the stand-alone stage and full-layer invocations separately preserves a completed stage-only archive if a later test fails. [Source provenance and competing implementations](upstream_audit/README.md) · [Matched compiler inputs](04_upstream_reuse/stride.py).

```bash
STRIDE="$V/04_upstream_reuse"
"$RT" "$STRIDE/stride.py" "$UP" "$RUN/stride"
prbench() { "$RT" -m vllm_main_integration.04_upstream_reuse.compare_stride --overlay "$OVERLAY" --snapshot "$BANK" --inputs "$FRESH" --frozen "$RAW/frozen.json" --dir "$RUN/stride" "$@"; }
prbench --stage-only --out "$RAW/pr_stage.json.gz"
prbench --out "$RAW/pr_full.json.gz"
mkdir -p "$RUN/pr-result"
"$RT" "$STRIDE/report_stride.py" "$RAW/pr_full.json.gz" "$RUN/pr-result"
```

## Rebuild the tables and figures without a GPU

Use a Python interpreter with NumPy, pandas and matplotlib. To audit only the published results, point `RAW` and `PROFILE` at `$ROOT/$V/results/raw` and `$ROOT/$V/profiling` and write derived files to a fresh destination. The table builder reads the telemetry files from the specified raw directory.

```bash
python3.12 -m venv "$RUN/analysis-env"
ANA="$RUN/analysis-env/bin/python"
"$ANA" -m pip install numpy pandas matplotlib
"$ANA" -m vllm_main_integration.results.reduce --raw "$RAW" --out "$PROC"
"$ANA" -m vllm_main_integration.results.report_tables --raw "$RAW" --processed "$PROC"
"$ANA" -m vllm_main_integration.results.figures --raw "$RAW" --processed "$PROC" \
    --stages "$PROFILE/kernel_stages.csv" --out "$RUN/results/plots"
```

The table command writes `primary.csv` and `fixed_mix.csv`. The fixed mix compares sums of case latencies; the primary table preserves each layer's two-clock, every-group decision. The T2 oracle separately compares the best fixed choice with a hypothetical free choice and with the charged device policy. The clock repeat matches layer-0 decode groups, activations and full randomized round ordering against the first confirmation. Set `--timezone` to the timezone used in your NVIDIA-SMI logs. The low-rate sampler records driver-reported cap and thermal reasons alongside wall times. Per-round clock bins use the closest timestamp within two seconds.

```bash
"$ANA" -m vllm_main_integration.03_two_token_grouping.oracle --raw "$RAW" --out "$PROC/decision.csv"
"$ANA" -m vllm_main_integration.03_two_token_grouping.real_routes "$RAW/confirm.json.gz" "$RAW/external.json.gz" --out "$PROC"
"$ANA" -m vllm_main_integration.benchmarks.clock_compare --raw "$RAW" --out "$PROC" --timezone America/New_York
"$ANA" -m retest_vllm.verify_archives --root "$RAW" --out "$RUN/archive-manifest.json"
"$ANA" -m vllm_main_integration.correctness.audit_confirmation --raw "$RAW" --fresh "$FRESH" --external "$EXT" \
    --phases confirm external shapes clock matrices > "$RUN/independent-checks.json"
```

Each compressed raw archive has an invocation, provenance, device/clock metadata, status and rows. Require `status == "complete"` before reducing a timed run. The archive verifier checks sample lengths, nonnegative finite measurements, complete method permutations and compressed hashes. The independent CPU audit rehashes both BF16 inputs for each held-out case and recomputes eligibility from the saved errors. Padded-shape rows retain a separate live-prefix comparison against the unpadded factory on both replay inputs. Each complete-layer case stores its actual live/executed shape, IDs, occupancy, numerical checks, timing order and one event/wall sample per arm, mode and paired round. In confirmation, 50 rounds on one request group estimate that group's median and p95. Five disjoint groups determine the reported range and across-group interval. The complete-block target requires numerical eligibility and at least 1.05× on **both** graph clocks in **all five** groups against the strongest unchanged eligible control. A positive signed saving is baseline minus candidate. Failed setup attempts, failed numerical gates and unavailable hardware counters remain visible in their source archives. [Reduction formulas](results/reduce.py) · [Trial definition](PROTOCOL.md).

## L40, RTX A6000, H100 and full serving

List each device's exact commands without allocating a GPU. The launcher checks the automatic production backend first on a real allocation. On a Triton backend it proceeds through local-device tuning, core and heterogeneous confirmation, shapes, overlap, controlled matrices, profiling and cache sensitivity. The SM89 guard currently falls back on A6000 and H100; feature expansion would require new correctness and timing evidence. On H100 a different automatically selected backend can stop the Triton-specific sequence after the stock measurement.

```bash
for device in l40 rtx-a6000 h100; do
    "$RT" -m vllm_main_integration.phase_2_handoff.run_device --device "$device" \
        --snapshot "$BANK" --output "$RUN/$device" --dry-run > "$RUN/$device-plan.json"
done
```

The [Columbia Slurm guide](phase_2_handoff/SLURM.md) includes environment, device inventory, GPU allocation and submission commands. The [serving protocol](phase_2_handoff/SERVING.md) defines a future stock/candidate full-model comparison with the entire checkpoint, request arrivals, TTFT, inter-token latency, throughput and numerical checks. These are planned experiments; Phase 1 measures local resident-layer calls.
