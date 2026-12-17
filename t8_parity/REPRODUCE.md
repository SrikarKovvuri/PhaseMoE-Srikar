# Reproducing the H100 comparison

Run from the PhaseMoE repository root in Python 3.12. The archived measurements are local. The CPU checks do not need Modal, model access or CUDA.

## Audit existing evidence

```bash
python -m unittest t8_parity.test_gsm t8_parity.test_analysis
python t8_parity/summarize_blocks.py
python t8_parity/robustness.py
python t8_parity/analyze.py
python t8_parity/waves.py t8_parity/results/serve.zip --candidate Y --out t8_parity/results/serve_waves
python t8_parity/waves.py t8_parity/results/repeat.zip --candidate Y --out t8_parity/results/repeat_waves
python t8_parity/stability.py
python t8_parity/first_group.py t8_parity/results/serve.zip --prior t8_serving/results/paired/serving.zip --out t8_parity/results/serve_waves
python t8_parity/first_group.py t8_parity/results/repeat.zip --out t8_parity/results/repeat_waves
python t8_parity/match_stock.py
python t8_parity/plot.py
```

The plot requires Matplotlib. The block reducer checks the development selection and raw archive hash against [selection.json](selection.json). Keep Python assertions enabled. [robustness.py](robustness.py) verifies graph comparisons and reaggregates by group, layer, position and omitted group. Each deployment ZIP holds its process log, raw calls, separate scheduler traces and status. [analyze.py](analyze.py) validates request digests, lengths, output hashes, arrival-derived scores, engine options, capture layers, backend and tile. It preserves each pair in CSV. Ratios larger than one favor the second arm. The change percentage is positive when the named metric increases, including latency.

[Historical controls](results/historical) are for the previous packed design. Regenerate in a fresh directory with the commands below.

```bash
python t8_parity/waves.py t8_serving/results/paired/serving.zip --out /tmp/previous
python t8_parity/prefix.py t8_serving/results/paired/serving.zip --out /tmp/previous
```

## Local kernel checks

```bash
python -m t8_parity.test_local
```

The 4060 check uses WSL, PyTorch 2.9.0+cu128 and Triton 3.5.0. The script captures CUDA Graphs on six layouts, changes live slots after capture, poisons unused rows and compares with independent PyTorch FP32 matrix products with TF32 off. See [selected activation results](results/local_selected.jsonl). The earlier [local.jsonl](results/local.jsonl) used activation selector 0. The separate [source port](upstream/README.md) includes its own tests.

## Paid reproduction on H100

Use the [Qwen3.5 preparation guide](../qwen35_validation/REPRODUCE.md) to prepare the original pinned environment, prompt bank, weights, captured states and compiler cache. The archived block result records PyTorch 2.14.0+cu132, Triton 3.8.0, vLLM 0.35.0rc1.dev914+g349acd674 and FlashInfer 0.7.6.post1. The existing Modal runtime and three named volumes are referenced in [cloud.py](cloud.py). The source package also uses [the original eight-row kernel](../t8_dispatch/kernel.py), [packed baseline](../t8_serving/packed.py), [eligibility hook](../t8_serving/hook.py) and a stock control in [the earlier archive](../t8_serving/results/paired/serving.zip). No model weights ship with the harness.

The original run used a cumulative $18 project ceiling. The launch guard reserves at the configured GPU, CPU and RAM limits plus a time allowance. It refuses open reservations, duplicate output paths and inadequate headroom. It is a local estimate, not a provider spending limit. A new output directory does not carry earlier reservations forward. Reconcile the provider meter and outstanding work before any new paid campaign. Use one stage at a time. Without the explicit run switch the command only builds a temporary package.

```bash
export PARITY_OUT="$(mktemp -d)"
python t8_parity/prepare_gsm.py --out "$PARITY_OUT"
cmp t8_parity/gsm_manifest.json "$PARITY_OUT/gsm_manifest.json"
python t8_parity/cloud.py serve --inputs "$PARITY_OUT/gsm_inputs.json"
# Paid runs below. Use the existing frozen configuration for exact replication.
python t8_parity/cloud.py blocks --run
python t8_parity/cloud.py serve --inputs "$PARITY_OUT/gsm_inputs.json" --run
python t8_parity/cloud.py repeat --inputs "$PARITY_OUT/gsm_inputs.json" --run
python t8_parity/analyze.py --out "$PARITY_OUT"
```

A fresh block ZIP has different timing and a different digest. Its selection is independently recorded in the freeze event. Do not replace the historical selection to improve the outcome. For new tuning, isolate the new selection in a separate copy of the experiment and record it before serving. The launcher packs the selection next to its code. Each stage is one single-use H100 with a deadline, no automatic retries and no deployed endpoint.

## What each workload measures

- Block timing uses pretrained activations and weights, with gate, normalization, expert execution, reduction and shared expert included. Host time is synchronized wall time. The stock duplicate and all candidates are shuffled inside each of 31 graph rounds. The first layer-19 development group supplies positions 1, 16, 64 and 128, with 17 tuning rounds each after a three-round feasibility screen. Ten settings span row order, activation, reduction, K tile and stages. Minimize the number of inexact cases, mean relative error and intermediate mismatches before normalized latency. The ten settings are variants of a design, not a global search over all algorithms.
- Full model timing uses one TP1 BF16 40-layer language model per process, asynchronous streaming, greedy decode, prefix caching off, no HTTP, and capture sizes 1, 2, 4, 6, 8 and 16. Only the candidate redirects eligible expert calls. An eight-row graph can have fewer than eight live requests. Evidence about the actual shapes comes from post-timing scheduler replays. The graph capture inventory alone is insufficient.
- Five prompt rotations per engine. Each C8 round streams 32 requests of 128 output tokens. C6 and C7 use 12 requests of 64 tokens. Within each deployment, C8 receives three additional repetitions after the timed trials. These repeats estimate drift. They are not separate GPU allocations. The C7 last wave contains five requests. Wave opening includes client refill through the last first token. Streaming spans the remainder through the last response. That accounting is descriptive and cannot attribute CPU or GPU causes.
- The first deployment enables native trace replay for all engines, but only the separate fixed controls supply forced tokens. One warm replay is excluded, then five use the same 1,024 continuation tokens from an earlier stock run. The reducer checks scores at matched prefixes, including ties and the full reported top-score dictionaries. Center gaps exclude both ends. These are conditional scores on stock-selected paths, not independent quality examples or full-vocabulary logits. The reversed comparison disables the trace option entirely.
- Each quality run uses the same 128 [GSM8K test questions](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data), selected by SHA-256 ranking, with no thinking, no examples, up to 384 generated tokens and concurrency eight. The script uses a 60-second generation limit. Exact numerical answers require a normal stop. Unparsed, timed out and truncated responses score zero. The second run is a sensitivity check on the same questions. No non-inferiority margin was preregistered.
- The preparation script verifies the pinned source hash. Keep the question file out of source control. The archives retain generated token IDs, output hashes, logs and system metadata. Review them before public release.


