# Preflight checks

Run from the repo root in the pinned vLLM environment on a single GPU. The first command tests the production extension inside a synthetic one-layer factory. The second builds a temporary one-layer checkpoint from the verified OLMoE snapshot and starts the normal vLLM streaming engine. The checkpoint and generated responses are removed on exit. These are deployment checks only. Only the full-model serving driver can produce Phase 2B results.

```bash
"$RT" -m cross_hardware_validation.correctness.worker_smoke --out /tmp/worker-smoke.json
"$RT" -m cross_hardware_validation.correctness.engine_smoke --snapshot "$FULL" --candidate E --compare
```

`--compare` starts two more fresh EngineCore workers. It compares greedy output IDs and sampled routes to stock at concurrency 1, 2, 4 and 8, then compares the uninstrumented candidate against its diagnostic run at concurrency 2. A pinned CUDA development environment is required for FlashInfer's sampling JIT. On machines with a separate CUDA toolkit and WSL driver, ensure `LIBRARY_PATH` includes the directories containing `libcudart.so` and `libcuda.so` before running the engine test.

The [local SM89 checks](local_worker_smoke.json) compare stock, tuned stock and B–E at T1, T2 and T4. An all-padding mask during graph capture changes to an all-live batch, a single live row and another all-live batch at replay. The test checks the live rows against stock, including exact top-8 IDs, the historical absolute, relative and L2 tolerances, bitwise fallback outputs at T1 and T4, masked IDs and the expected activation count. SM90 still requires independent verification.

Full-model output comparisons are in [the serving correctness gate](../benchmarks/serving/gates.py). A passing one-layer smoke does not grant eligibility for a full-model performance claim.
