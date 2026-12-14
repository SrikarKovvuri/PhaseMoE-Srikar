# L40S and H100 replication

This is a run plan. Phase 1.5 measured one RTX 4060 Laptop. The first cross-device question is whether the **native dispatch rule** leaves the same opportunity on another memory hierarchy. Advance forced native grouping, the standalone writer, and the portable Triton owner as matched controls. Keep the Phase 1 parallel router with its grouped schedule as the real T2 comparator.

Use a fresh single-GPU Linux Modal container for **each** device, one L40S and one H100. Record the Modal GPU SKU, driver, device UUID, clocks, power limit, CUDA, PyTorch, vLLM, Triton, available memory and exact Git revisions. Use the [pinned environment](../../vllm_main_integration/environment/README.md) and [checkpoint preparation](../../vllm_main_integration/REPRODUCE.md). Mount the verified weights read-only, make the repo available as the working directory and mount a separate persistent output directory per GPU. The prompt states ship with the repo. A paid job requires a separate launch.

1. Verify the wheel, then use the Phase 1 [factory smoke](../../vllm_main_integration/benchmarks/smoke.py) on the target. Record automatic backend and actual alignment dispatch. Stop the Triton comparison on a different backend. Measure the native choice separately before any controlled backend experiment.
2. Run the commands below in the allocated container from the repo root. Use `RT` for the verified interpreter, `BANK` for the OLMoE snapshot, and `OUT` for a new persistent results directory. Capture logs alongside the raw files. The optional patch and inline-PTX experiment remain SM89-only. The portable experiments use the isolated source-checked reader with explicit numerical gates.
3. Repeat on another allocation before proposing a default. Retain negative cases. Evaluate each device independently and compare disjoint losses against the benefit on real workloads. Record the *additional* gain over grouped execution as well as the gap to auto dispatch.

```bash
set -euo pipefail
mkdir -p "$OUT/raw"
"$RT" vllm_main_integration/environment/verify.py --checkout "$STOCK" --wheel "$WHL" --out "$OUT/runtime.json"
"$RT" -m vllm_main_integration.benchmarks.smoke --snapshot "$BANK" > "$OUT/backend.txt"
bench() {
    "$RT" -m implicit_grouping.benchmarks.run "$@" --snapshot "$BANK" --out "$OUT"
}
bench train_real
bench real
for e in 64 128 256; do
    "$RT" -m implicit_grouping.benchmarks.ownership --e "$e" --tokens 2 4 8 --out "$OUT/ownership_e$e.json"
    bench screen --e "$e" --rounds 9
    bench train --e "$e" --train-rounds 15
    bench confirm --e "$e"
done
"$RT" -m implicit_grouping.benchmarks.reduce --root "$OUT" real confirm_e64 confirm_e128 confirm_e256
```

The Phase 1 `prior_*` tiles are historical controls. Select all new configurations on target hardware using the same catalog for every arm. Set `PHASEMOE_TILES_JSON` only for a separately identified device-tuning run, before starting train and confirmation. Keep the shipped geometry. If device defaults require unsupported row heights, limit the experiment to verified tiles and record fallbacks. A blank or failed archive cannot establish a speedup. The decision requires five held-out groups, 50 randomized paired rounds, both clocks at ≥1.05× and all numerical checks. End-to-end serving is a later [separate experiment](../../vllm_main_integration/phase_2_handoff/SERVING.md).
