# Reproduce the complete-block study

Run from the repository root in Linux or WSL with an NVIDIA CUDA GPU. The recorded system used an RTX 4060 Laptop, PyTorch 2.9.0+cu128, Triton 3.5.0 and driver 621.14. The native warp preprocessor uses the CUDA driver's launch interface and the NVRTC library supplied with the CUDA PyTorch wheel. All commands below use a fresh output directory. The benchmark programs refuse to overwrite raw runs. [Pinned project environment](../requirements/validation-linux.txt) · [Native kernel](../metadata_fusion/warp.cu)

## Replay the published selections

```bash
mkdir -p runs/block-replay
python block_study/comparison.py train --output runs/block-replay/train.json.gz
python adaptive_execution/policy.py runs/block-replay/train.json.gz runs/block-replay/refit.json
python block_study/comparison.py confirm --policy adaptive_execution/frozen.json --output runs/block-replay/confirm.json.gz
python block_study/evaluate.py runs/block-replay/confirm.json.gz runs/block-replay/summary
python block_study/close_cases.py runs/block-replay/confirm.json.gz runs/block-replay/close.json
python block_study/comparison.py confirm --cases runs/block-replay/close.json --seeds 37 53 --rounds 60 --policy adaptive_execution/frozen.json --output runs/block-replay/extra.json.gz
python block_study/diagnostics.py --output runs/block-replay/cache.json.gz
python block_study/profile_guarded.py --output runs/block-replay/guarded.json.gz
compute-sanitizer --tool memcheck --error-exitcode 91 --target-processes all --log-file runs/block-replay/memcheck.log python block_study/sanitizer_smoke.py
```

The confirmation command uses the published token policy so a replication tests the same decision. Pass the newly fitted policy explicitly to evaluate an independent retraining. The comparison binds the accounting block's frozen grouped tiles from `block_study/raw/tune.json.gz`, direct tiles from `direct_indexed/frozen.json`, and metadata kernels from `metadata_fusion/frozen.json`. An edited kernel or different torch/Triton release is a new implementation even if tile names match.

## Replay the actual pretrained layers

Use the SHA-verified checkpoint from the [production capture guide](../production_baseline/README.md). The repository includes the four-step route trace and exact BF16 inputs/outputs for layers 0 and 15. Weight file reads, transposition and GPU transfer run once per layer before timing. Five trial seeds change measurement order while preserving the actual model tensors.

```bash
python block_study/comparison.py confirm --decode production_baseline/raw/decode_routes.json --decode-io production_baseline/raw/decode_io.safetensors --snapshot /path/with/space/olmoe --seeds 0 11 22 37 53 --rounds 64 --policy adaptive_execution/frozen.json --output runs/block-replay/decode.json.gz
python block_study/evaluate.py runs/block-replay/decode.json.gz runs/block-replay/decode
```

## Rebuild the underlying measurements

```bash
python block_study/baselines.py tune --root runs/block-replay/baselines
python block_study/baselines.py evaluate --root runs/block-replay/baselines
python block_study/scaling.py --output runs/block-replay/scaling.json.gz
python -m unittest adaptive_execution.test_policy
python -m pytest -q metadata_fusion/test_fused.py
python approach_1_individual_kernel_fusion/verify_snapshot.py
```

Per-optimization commands cover independent training, correctness, ablations and production weight conversion. [Direct indexing](../direct_indexed/README.md) · [Fused metadata](../metadata_fusion/README.md) · [Production kernels](../production_baseline/README.md)

## Measurement boundaries

- The operator starts with BF16 activations, 64 resident BF16 expert weights per projection, top-8 IDs and their original FP32 selected probabilities on the GPU. Each method returns one BF16 activation per token. Input replacement, weight initialization and reference construction occur outside timing.
- B recomputes stable routing metadata with preallocated PyTorch destinations. F recomputes it in one or two selected GPU launches, then uses identical grouped kernels. D uses one assignment as the program row and skips packing. P selects by host-known T and includes selection in measured wall and submit time. B0 calls the original allocation-owning grouped implementation.
- The device interval starts before the first submission and ends after the last kernel on one stream. Synchronizing the end event bounds wall latency. The nested CPU clock measures the submit call. Host gaps can appear in an eager CUDA-event interval. A graph replay includes every compute and preparation kernel in the captured function.
- For each workload/seed, the same expert bank serves every competitor. Four warmup rounds precede interleaved randomized rounds. Confirmation uses 24 paired rounds at T≤128 and 10 above; independent near-threshold checks use 60. Three primary seeds (0, 11, 22) are disjoint from strategy training (101, 202, 303). Source records retain sample order and the measured values.
- Synthetic runs alternate between two input and route states with IDs, weights and activation copies completed before the timed region. Captured traces retain their exact route on every timed call. Prefixes are the first eight rows of first-layer prefill. Synthetic compute uses the same seeded OLMoE-shaped expert bank, even when the router samples come from a real model.
- The performance decision uses medians within each seed. A repeatable 1.05×, 1.10× or 1.25× claim requires the respective speedup in every primary seed. The held-out threshold learner cannot inspect GPU routing data. The retrospective oracle can use timings for the current row and can therefore benefit from measurement noise.
- Cache controls independently vary activation values, input addresses, routes, and weight-bank addresses. Each input/weight pair has a prebound call or graph executable. All strategies in a round use the same bank. The changes happen outside the timed interval and do not explicitly flush the cache. The byte and FLOP estimates count logical payload. One-second telemetry and kernel timelines have different resolution from per-SM performance counters.
- First-call readings can include cache loading, compilation, lazy initialization and execution. Comparing warm medians does not establish cold-start or serving throughput. CUDA Graph capture requires stable buffers and a separately captured executable for each shape and implementation.
