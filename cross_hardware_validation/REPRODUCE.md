# Reproducing Phase 2

## Verify the archived evidence without a GPU

Use the full Git checkout with its original [captured prompt states](../vllm_main_integration/baseline/) and [Phase 1.5 inputs and results](../implicit_grouping/). Work from the repository root using Python 3.12. A virtual environment is recommended.

```bash
python -m pip install pytest ruff matplotlib
python -m pytest -q cross_hardware_validation
python -m ruff check cross_hardware_validation
python -m cross_hardware_validation.rebuild
```

The last command reconstructs audits, CSV files, tables and plots. Use `--no-plots` to omit Matplotlib. Raw data are never retimed. The block audit checks the original T2 activations and routes. The streaming audit checks manifest identities, generated tokens, replay, deployment evidence, numerical decisions, missing and failed trials. Read the [protocol](PROTOCOL.md) before interpreting a positive number.

A single device can also be inspected separately.

```bash
d=cross_hardware_validation/results/l40s
for t in audit reduce uncertainty; do
    python -m cross_hardware_validation.benchmarks.kernel.$t --root "$d/kernel"
done
for t in reduce audit; do
    python -m cross_hardware_validation.benchmarks.serving.$t --root "$d/serving"
done
```

Replace `l40s` with `h100` for the second device. For supplementary trials replace `serving` in the path only with `boundary`.

## Reproduce on Modal with new compute

Use a dedicated clone and your own authenticated Modal environment. These commands incur charges. Check workspace rates, free allowances, usage and available credits before requesting any compute. The launcher compares live usage with a conservative local ledger and assumes no competing jobs. It refuses higher compute rates, unresolved reservations and insufficient remaining budget. It cannot enforce an account-wide cap across concurrent clients. Use a single launcher and preserve the ledger. No secret belongs in the checkout.

```bash
python -m pip install modal==1.7.0
modal billing summary --json
python -X utf8 -m cross_hardware_validation.modal.launch check
```

The archived run already has a completed ledger. For an independent reproduction only, keep that archive intact in a **new clone** and use a previously unused volume suffix. The following examples use Bash.

```bash
export PHASEMOE_REPLICATION=replica01
python -c "from pathlib import Path; p=Path('cross_hardware_validation/results'); assert not p.with_name('published').exists(); p.rename(p.with_name('published'))"
python -X utf8 -u -m cross_hardware_validation.modal.launch all --resume
```

In PowerShell set `$env:PHASEMOE_REPLICATION = 'replica01'`. Keep the same suffix on resume. Run the rename only once in a new clone containing the published results. Do not move an active ledger. Only tracked source, patches and the two small state archives enter the upload. CPU preparation verifies module hashes and the three full pretrained shards, then marks the persistent model volume ready. GPU workers read it offline. The worker creates a temporary local copy per serving allocation so repeated engine starts do not require repeated downloads. Architecture-specific caches and recorded outputs use separate volumes.

For granular control, replace `all` with individual stages. The main command includes only the five primary stages. For the supplemental check, run its explicit stage after the corresponding primary measurement.

| Stage | Hardware | Timeout in seconds | Purpose |
|---|---|---:|---|
| prepare | CPU | 720 | Environment verification and checkpoint preparation |
| l40s_kernel | L40S | 720 | Development, selection, confirmation and profiles |
| l40s_serving | L40S | 2600 | Full-model serving |
| l40s_boundary | L40S | 1500 | Optional locked-pair follow-up and counter probe |
| h100_kernel | H100 | 1080 | Independent selection, confirmation, profiles and counter probe |
| h100_serving | H100 | 3200 | Full-model serving with automatic and matched controls |
| h100_boundary | H100 | 1500 | Optional locked-pair follow-up |
| h100_replicate | H100 | 480 | Fresh E256/T8 routing cases and targeted counters |
| l40s_replicate | L40S | 360 | Fresh E256/T8 routing cases and targeted counters |

Use `--seconds` on a single stage to change its wall ceiling. Preflight freezes a manifest using the time left and measured startup cost. Hardware availability and cold caches can change that decision. Check the saved manifest before comparing runs. When a job fails, inspect its saved evidence before rerunning. The same command resumes completed raw files. The launcher will skip complete stages with `--resume`. If only download failed, use `python -X utf8 -m cross_hardware_validation.modal.launch pull`. It requests no GPU. An unresolved reservation requires checking Modal app state and charge records before any further allocation.

The app creates one ephemeral, single-use container per stage with no requested retries. Timeouts, cancellation and process-group shutdown bound work. The caller waits for app closure before settling the reservation. The GPU container and local checkpoint copy disappear at shutdown. Persistent volumes end in `-weights`, `-outputs` and `-compile`. Retain the first two for resume and evidence. Check workspace storage limits before retaining the cache.

## Version and device checks

- [Verified package manifest and model revision](results/environment/manifest.json) · [wheel and container definitions](modal/launch.py) · [checkpoint and module hashes](environment/prepare.py).
- [Source comparison](environment/source_review.json) covers six paths at the [pinned commit](https://github.com/vllm-project/vllm/commit/349acd674cd14ca3e41774ebf9e6b134bb35bd07) and [reviewed upstream revision](https://github.com/vllm-project/vllm/commit/5ebc2038b252942fcd2a7c50f688deedf48dea31). Recheck with `python -m cross_hardware_validation.environment.compare` using public network access. The only difference in those paths declared bias support in Triton experts. OLMoE uses bias-free expert projections. This check covers the reviewed files and revisions only.
- [Frozen geometry index](configs/README.md) · [production hooks](integrations/README.md) · [local correctness smoke](correctness/README.md) · [profiling](profiling/README.md) · [block tests](benchmarks/kernel/README.md) · [serving tests](benchmarks/serving/README.md).
