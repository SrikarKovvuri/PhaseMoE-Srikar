# Qwen3.5 full-model streaming protocol

Run the CPU step before allocating a GPU. The existing Modal launcher handles accounting, staging, the absolute deadline and checkpointing. These inner commands assume its pinned image and mounted volumes. The CPU-only reduction command also works on a downloaded stage directory.

```bash
python -m qwen35_validation.workloads.prepare \
    --model /weights/model --cache /weights/prompts --out /out/workloads
python -m qwen35_validation.benchmarks.serving.run --stage screen
python -m qwen35_validation.benchmarks.serving.run --stage confirm
python -m qwen35_validation.benchmarks.serving.run --stage replicate --secondary yes --diagnostics no
python -m qwen35_validation.benchmarks.serving.reduce --root /out/serving/screen
python -m qwen35_validation.benchmarks.serving.reduce --root /out/serving/confirm
python -m qwen35_validation.benchmarks.serving.reduce --root /out/serving/replicate
# If the separate full-warmup recheck was run
python -m qwen35_validation.benchmarks.serving.reduce --root /out/serving/recheck
python -m qwen35_validation.benchmarks.serving.plots \
    --root qwen35_validation/results/serving --out qwen35_validation/results/comparison
python -m pytest -q qwen35_validation/benchmarks/serving
```

The default model is `/weights/model`. Set `--model` to a staged local copy when available. The default selection is `/out/block/selection.json`. The serving root is `/out/serving`. A restart verifies the same configuration, prompt manifest and deployment schedule. It rechecks generation and reuses completed cells. `PHASE_DEADLINE` is an absolute Unix timestamp.

## Frozen requests

[Preparation](../../workloads/prepare.py) pairs 44 independently written prompts with 44 first human messages from [a fixed ShareGPT snapshot](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca). It verifies the first 8 MiB by SHA-256, keeps complete records, filters split continuations and common personal identifiers, applies a subject filter and orders candidates by a salted hash of their original IDs. The sample is deliberately small and filtered. It cannot estimate the general distribution of customer traffic.

Each prompt uses the pinned tokenizer’s user chat format with thinking disabled. Chat tokens count toward the 64–256 token window. After the three fixed chat header tokens the first eight tokens must be unique across all 88 prompts. Prefix caching stays off. Public conversation text, the private token cache and streamed completions stay out of the results. The manifest exposes source IDs, token counts and hashes. Numerical prompts are separate and retain all output IDs and scores.

| Cohort | Requests | Purpose |
|---|---:|---|
| Development | 16 | Screen and select |
| Held out | 40 | Five fixed groups of eight |
| Unseen | 32 | Independent allocation if warranted |
| Synthetic field logs | 16 | Long-prefill stress and mixed arrivals |
| Numerical checks | 8 | Fixed greedy replay |

## Numerical gates

The local client submits tokenized prompts directly to vLLM AsyncLLM. Each timing deployment runs two synchronized warmups, then prequeues eight independent checks with 128 greedy output tokens each. A is automatic stock. B selects stock Triton without a tile override. C, D and E retain the production router and shared expert. They additionally require captured T8 evidence on all 40 layers. A and B repeat their own numerical checks. The client compares token IDs and top-five log probabilities on common prefixes.

An optimized method must match A exactly or match a repeatable B exactly. Where only B matches, automatic comparisons remain diagnostic. The `gate_exact` column identifies pairs with matching fixed greedy outputs. It cannot guarantee equivalence for every request. For the first mismatch against A, the screen appends the reference prefix to each input and scores the next token. A second replay backs up one step and generates two tokens, preserving a decode opportunity. Check the first regenerated token before interpreting the second. The second A deployment repeats the same teacher-forced probes. The new prefill boundary can change numerical behavior.

## Workloads and order

The screen uses fresh engine deployments A, B, C, D, E and a second A for stock noise. Each admitted method runs four development workloads at client concurrency 1, 2, 4, 6, 8 and 16. Each cell contains up to two waves capped at 16 requests. The fixed output lengths are 48 for decode, eight for prefill, 8–56 for mixed requests and 16–56 for staggered arrivals with fixed offsets. Staggered latency includes admission waiting. A cell receives two short warmups at its own concurrency before measurement.

For each correct candidate, average six ratios against A. These are throughput and inverse median inter-token latency at C4, C6 and C8 on decode. Prefer A-matching candidates when available, then choose the simplest C, D or E within 0.5% of the highest score. Require an unchanged B comparison if the selected candidate matches only B. Otherwise include a secondary candidate when the time estimate allows it. The selection never uses confirmation measurements.

Confirmation runs five paired trials. Each trial rotates the starting group of held-out requests. C8 uses 32 prompts with 128 generated tokens each. Shorter C4 and C6 controls use eight and twelve requests respectively with 64 outputs. Deployment order reverses after two trials, and adjacent identical engines stay loaded. Trial ranges and descriptive whole-trial bootstrap intervals reflect repeated requests sharing warm deployments. The separate `replicate` stage uses only unseen prompts, under frozen settings on a fresh allocation. Never pool it with confirmation.

Independent serving replication uses one sequential warm deployment per arm, with five request orders per deployment. The original balanced confirmation is the primary serving comparison. Calling `replicate --secondary yes` includes the second correct development finalist. The screen already evaluates all eligible variants. The replication order and smaller prompt set limit inferences about very small performance differences.

The [conditional recheck](../../REPRODUCE.md#recovering-an-incomplete-serving-repeat) preserves the incomplete first attempt under `replicate`. It verifies the identical 32-request replica manifest, switches the order of the two finalists, and runs each full first-round task once before collecting any timed data. Those priming samples are retained outside the trial count in `priming/`. Five repetitions use four distinct group rotations on the unseen split, since the fifth rotation wraps to the initial one.

## Attribution and output

After timing, transient scheduler probes record the live and executed token counts, padding and graph modes. Separate operator telemetry for the winning candidate runs when time permits, or via `--stage diagnose`. Its rows include observed activation, fallback reasons and expert overlap. Scheduler-only rows leave activation empty. Diagnostic decode streams use 24 tokens per request. Their scheduler mix may differ from timing.

- `trials.csv` and `means.csv` hold latency, throughput, failure and device memory samples. The engine boundary includes local token streaming and excludes external HTTP. ITL includes simultaneous token deliveries. TPOT divides the interval from first to last token by one fewer than the number of generated tokens.
- `deltas.csv` records individual matched ratios and counts of differing output hashes. `ratios.csv` reports the median, minimum, maximum and whole-trial percentile bootstrap bounds. Larger ratios always mean faster performance. Each screen cell contributes a single observation.
- `coverage.csv`, `schedule/` and `operator/` separate scheduler observations from actual operator execution. `gates/` and `teacher/` retain numerical evidence. `audit.json` records missing gates, incomplete trials and failed deployments.
