# Reproducing the eight-row serving experiment

This directory is a research harness for Qwen3.5-35B-A3B, TP1, BF16 and H100. The standalone [block experiment](../t8_dispatch/) used separate Triton and automatic models. Here the two deployments both request the automatic MoE backend. The only intended difference is a worker extension on the candidate. The installed vLLM files are untouched.

## Code path

- [hook.py](hook.py) checks the installed CuTeDSL expert source hash, the model contract and compute capability. It installs a worker-local wrapper before graph capture. The original automatic expert method handles shapes other than eight as well as any unsupported configuration. The wrapper only handles local BF16 SiLU projections with the original fused top-k router, 256 experts, hidden size 2,048 and intermediate size 512. The Phase 3 worker rejects quantization, LoRA, speculative decoding and multiple ranks. This test cannot establish their compatibility.
- [packed.py](packed.py) reuses the two-ballot election from the [original eight-wide projection](../t8_dispatch/kernel.py), with 64 columns, reduction tile 128, four warps and four stages frozen from H100 development. Each token contributes eight distinct choices. A warp builds membership from two halves of the 64 assignments. One owner for each expert does the matrix multiply for at most eight real rows. A negative assignment writes zeros at its own position before any expert load. The code does not support duplicate IDs within a single live token.
- The CuTeDSL loader stores interleaved 32-row up and gate groups. The first projection reads that physical layout in sequence and stores gate-first outputs. This avoids keeping two copies of the expert bank or doing a runtime repack. Standard vLLM SiLU and reduction operators surround the two Triton projections. The candidate applies each routing weight before rounding the down projection to BF16. The automatic backend can round and combine in another order. Exact agreement between the candidate and the original Triton implementation on a fixed input does not imply identical autoregressive outputs to automatic vLLM.
- [validate.py](validate.py) checks the official weight packing on the remote GPU, both projections, activation and routed output against the previous implementation. It uses synthetic activations, weights and routes. One CUDA Graph replays changing route assignments with 64, 56, 24, 0, 64, 8 and 48 live slots. Cases include disjoint routes, maximal reuse, entire padded rows and partial padding. Outputs and dead-slot probabilities are poisoned to expose missing writes.
- [serve.py](serve.py) uses the same Phase 3 tokenized inputs and asynchronous vLLM client for both deployments. It verifies that automatic selection is CuTeDSL in every layer and requires candidate capture in all 40 layers. A Python count at capture is not a count of live kernel executions. Scheduler observations use a distinct full-length replay after timing. They record live requests, padded graph sizes and phases. They do not instrument the timed requests.
- [cloud.py](cloud.py) stages the model once, runs the GPU equivalence check and starts two isolated engine processes on the same H100, candidate first. Only the model files and compilation cache are shared across deployments. Raw timings use the in-process streaming client. No HTTP or external network latency enters the measurements.

## Measurement plan

Both engines use seed 73, language-model-only mode, TP1, maximum sequence count 16, maximum length 2,048, maximum batched tokens 2,048, memory utilization 0.945 and prefix caching disabled. Configured CUDA Graph sizes are 1, 2, 4, 6, 8 and 16. Concurrency seven can pad to eight. A kernel specialized to physical rows sees the padded size.

The primary endpoint is the decode-heavy workload at concurrency eight, with five rounds of 32 prompts × 128 generated tokens. Each round rotates the same 32 prompts by eight positions. The first and fifth orders coincide. Concurrencies six and seven use the same 12 prompts and 64 tokens for each round. These controls test bypass and graph padding. They are shorter than the primary endpoint and should be compared within the same concurrency. All requests use greedy decoding, fixed lengths, and ignore EOS. Each arm runs two short warmups, two prequeued quality checks of eight prompts × 128 tokens with log probabilities, then full workload priming. Timing uses an active scheduler and no prequeue. Extra repeats of C8 rounds 0, 2 and 4 estimate within-engine variability.

Compute throughput as total generated tokens divided by elapsed client time. Inter-token latency is the interval between streamed tokens, retaining zero intervals for coalesced deliveries. Time to first token starts at request submission. Quantiles use linear interpolation over individual token gaps or individual request times per round. The summary uses the median of the five within-round ratios. Throughput ratios divide candidate by stock and latency ratios divide stock by candidate, so values above 1 favor the candidate. A median ratio can differ from the ratio of two displayed medians. Do not pool individual tokens as independent deployments.

Quality checks compare generated IDs and per-token log probabilities up to first divergence. [stability.py](stability.py) reports the log-probability margin of each chosen token over the other run's chosen token at the first disagreement, provided both scores appear in that run's top five. The margin need not be the top-two gap. Missing scores remain blank. The script counts unique timed completions per request within each arm. [plot.py](plot.py) uses relative reductions in latency and relative increases in throughput with respect to stock. The remaining performance runs compare response hashes. They can reveal changes but cannot establish which completion is better. If exact greedy equivalence fails, report the timings as exploratory. No change to the acceptance rule is justified by an attractive speedup.

## Commands

From the repository root, use Python 3.12 for offline verification. [analyze.py](analyze.py) recomputes timing metrics from every request's saved arrival times, verifies plans, checks outputs and summarizes post-measurement coverage.

```sh
python t8_serving/analyze.py t8_serving/results/paired/serving.zip
python t8_serving/stability.py t8_serving/results/paired
python t8_serving/matched.py t8_serving/results/paired
python t8_serving/plot.py t8_serving/results/paired
```

For the local CUDA preflight use the Linux Torch and Triton environment in [the local study](../execution_study/REPRODUCE.md).

```sh
python -m t8_serving.validate
```

The installed vLLM check additionally requires the Phase 3 GPU environment. The remote launcher performs it automatically. The initial preflight encountered a Python circular import. The complete log remains in [the first archive](results/serving.zip). Importing the same weight conversion through the fused MoE oracle fixes the initialization order.

A paid reproduction requires Modal, the cached [Phase 3](../qwen35_validation/) checkpoint and prompt volume and the Phase 2 compilation volume. The checkpoint is not shipped in this folder. The launcher packages the tracked Phase 3 and shared Python sources, the eight-wide kernel and the serving files. Use a new directory and reconcile outstanding costs before starting. The guard is project-specific and is not a provider-enforced account ceiling.

```sh
python t8_serving/cloud.py --pack-only
export T8_SERVING_OUT="$(mktemp -d)"
python t8_serving/cloud.py --run
python t8_serving/analyze.py "$T8_SERVING_OUT/serving.zip"
```

The files preserve numerical prompts as hashes, numerical continuations as token IDs and scores, and timed output hashes. The logs may contain model paths, process details and engine configuration. Inspect them before publication.

