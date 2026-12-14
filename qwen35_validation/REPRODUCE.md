# Reproducing Phase 3

## Offline review

Use Python 3.12 with NumPy, Matplotlib, pytest and Ruff. Run from the repository root. The CPU checks require no Modal credentials, checkpoint or GPU.

```bash
python -m pip install -e '.[dev,plots]'
python -m ruff check qwen35_validation
python -m pytest -q qwen35_validation
python -m qwen35_validation.integrations.analyze
python -m qwen35_validation.blocks
python -X utf8 -m qwen35_validation.numerics
python -m qwen35_validation.benchmarks.serving.plots
```

The capture audit reads the saved model and request manifests, accepted generation receipts, compressed routing records and snapshot index. The block reducer verifies paired samples, shape coverage, capture agreement and the set of original assignments after rebatching. It writes summaries under `results/comparison/` and plots under `plots/`. The [serving commands](benchmarks/serving/README.md) can also reproduce each intermediate stage reduction. The launcher records UTC epoch times. Relative durations in the artifacts use monotonic CPU clocks or CUDA events.

## Environment and data

- [Pinned image and vLLM wheel](../cross_hardware_validation/modal/launch.py), [package manifest](results/environment/manifest.json), [checkpoint file digests](environment/checkpoint.json), [source prompt identifiers and hashes](results/workloads/manifest.json).
- The original [Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/2508b2437e382c605eb0fc52b83f5545960f6b4a) checkpoint stays private to the workspace. The CPU job verifies LFS SHA-256, Git blob IDs, the tensor index, dtypes, tensor bytes and text configuration before enabling GPU work. The GPU jobs operate offline. Only text is submitted, with the original chat template and thinking disabled.
- [Request construction](workloads/prepare.py) takes a reproducible filtered slice of [ShareGPT](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca) plus [curated prompts](workloads/curated.py). Tokenized requests and per-layer tensors remain on private volumes. The checked-in records contain fingerprints, compact statistics and numerical checks. A fresh run must reconstruct these states. Do not combine snapshots or model weights from different runs.
- Inspect [runtime hooks](integrations/README.md), [block methods and smoke test](benchmarks/kernel/README.md) and the [full-model client](benchmarks/serving/README.md). No upstream source tree is edited. The experiment installs reversible hooks in the selected worker process only.

## Running a new paid reproduction

Use a **new clone** in a funded Modal workspace. Preserve published results and the Phase 2 cost ledger. Set a unique suffix once. The Phase 3 ledger deliberately carries the prior Phase 2 estimate and rejects open reservations, changed rates and projected overruns. The assignment of resources can differ with GPU availability. See [costs](cost_report.md). Re-running on a different workspace consumes that workspace's credits.

```bash
python -m pip install modal==1.7.0
modal billing summary --json
export PHASEMOE_REPLICATION=replica01
python -c "from pathlib import Path; p=Path('qwen35_validation/results'); assert not p.with_name('published').exists(); p.rename(p.with_name('published'))"
python -X utf8 -m qwen35_validation.modal.launch check
python -X utf8 -u -m qwen35_validation.modal.launch prepare --seconds 860
python -X utf8 -u -m qwen35_validation.modal.launch capture --seconds 600
python -X utf8 -u -m qwen35_validation.modal.launch block --seconds 700
python -X utf8 -u -m qwen35_validation.modal.launch all --seconds 2350 --local
python -X utf8 -u -m qwen35_validation.modal.launch validation --seconds 1280 --local
```

In PowerShell use `$env:PHASEMOE_REPLICATION = 'replica01'`. Keep that suffix on resume. The `all` command refers to **serving only**, running the screen and confirmation sequentially. The optional `--local` stages a single temporary model copy for the repeated engine loads on that worker. The other stages use the cached checkpoint directly. Use `screen` or `confirm` separately to resume after a fault. The numerical gate and manifest checks also apply on resume. A worker stops at its deadline. The controller can take longer to commit and download results. If a client disconnects, verify the app is stopped and reconcile any outstanding reservation before another launch. Use `python -X utf8 -m qwen35_validation.modal.launch pull` for artifact recovery without requesting a GPU.

For supplemental diagnostics choose the predeclared stages that fit the budget. The `controls` stage compares identical supplied IDs across synthetic widths and compares original IDs with uniform IDs at width 512. It also runs later-step live scaling and fixed-assignment rebatching. Use `unseen` followed by `repeat` for an independent block repeat with the existing selection. The `replicate` serving stage accepts only previously frozen choices and uses new prompts. Each stage requires an explicit `--seconds` cap. Perform the offline review after downloading the results.

The `followup` stage combines `unseen`, `repeat` and `controls` sequentially on one new GPU with the same frozen configuration. It checkpoints between processes and avoids a separate cold start per diagnostic. The original split stays in place. The runner releases its protected serving window only once primary confirmation finishes, with the cumulative cap, $6 incremental target and contingency still enforced.

The optional `validation` stage adds unseen serving after those three tasks when the remaining window supports it. Its four arms are the automatic and matched controls followed by the two frozen finalists. It uses the same prompts per arm, five rotated request orders and a single warm deployment of each variant. These paired repeated measurements can detect an allocation-specific effect, although deployment order can confound small differences. We reserve a new worker window before the stage, with a separate timeout guard inside the worker. `--local` keeps the local-weight loading mode consistent for all serving deployments.

### Recovering an incomplete serving repeat

The original validation worker ran short of time after the control deployments. No results are joined across workers. Recover the first attempt separately before comparing all four paths together on a fresh worker. The conditional recheck reuses the exact request manifest, runs A, B, E and D sequentially, and adds one complete untimed pass at each concurrency to every warm deployment. It preserves the original frozen selection. Compilation warnings can occur on previously unseen refill shapes even after short warmups.

```bash
python -X utf8 -m qwen35_validation.modal.launch pull --scope capture
python -X utf8 -m qwen35_validation.modal.launch pull --scope block
python -X utf8 -m qwen35_validation.modal.launch pull --scope serving/replicate
python -X utf8 -u -m qwen35_validation.modal.launch recheck --seconds 900 --local --secondary yes --diagnostics no
```

The guard admits one such recovery after a failed validation stage. It checks a $7.20 incremental ceiling for that reservation only, with the same $15 cumulative cap and $1.50 reserve. Skip the recovery after a successful repeat. If using a different spending limit, check the total before launching any worker.

## Timing and interpretation

Qwen uses the letters A through E as defined in the [plan](PLAN.md). In block tables N is unchanged forced Triton, B is tuned direct and suffix m is the same shipped tile across the compatible variants. In serving B is the unchanged forced Triton control. The measured state of the automatic backend takes priority over the name of a candidate. For example, independent attention and shared expert operations stay in the live graph. An isolated routed-only timing excludes the router, shared expert, attention and scheduling. All timing samples from a single replay case remain paired.

Matched serving includes the live router and schedule preparation. Extraction of pre-router states and diagnostic copies to the host runs in a different deployment. Kernel profiling is a separate replay. Instrumented scheduler and operator observations describe the execution of diagnostic traffic. Use identical request and decoding settings for all serving comparisons.
