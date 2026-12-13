# Reproducing the ordered retests

Use the pinned model files and WSL environments documented in [the original runtime instructions](../router_generated_schedule/RUNTIMES.md). The checkpoint revision is `6d84c48581ece794365f2b8e9cfb043c68ade9c5`, and vLLM 0.35.0 is pinned to `4cc0dd4cb95e7cbe783e2532778520cfda95b914`. The common harness verifies the installed native operator source hash before running experiments. Run from the repository root on one idle GPU. Use a new output directory for each repeat.

```bash
SNAP=/mnt/d/phasemoe-tools/model-ranged
CAP=/home/skovvuri/phasemoe-venv/bin/python
RT=/tmp/phasemoe-router-v035/env/bin/python
export CUDA_HOME=/tmp/phasemoe-audit-toolkit
export PATH="/usr/lib/wsl/lib:$CUDA_HOME/bin:/tmp/phasemoe-prod-runtime/bin:$PATH"
OUT=$(mktemp -d)
"$CAP" retest_vllm/route_controls.py --seeds 20 --output "$OUT/routes.jsonl"
"$CAP" -m pytest -q retest_vllm/test_routes.py retest_vllm/test_effects.py
"$RT" -m retest_vllm.baseline.run --old --snapshot "$SNAP" --output "$OUT/old.json.gz"
"$RT" -m retest_vllm.baseline.run --layers 0 8 15 --snapshot "$SNAP" --output "$OUT/new.json.gz"
"$RT" -m retest_vllm.baseline.check_layout "$OUT/old.json.gz" "$OUT/new.json.gz" --out "$OUT/general_sort_layout.json"
"$CAP" -m retest_vllm.baseline.report "$OUT/old.json.gz" "$OUT/new.json.gz" --out "$OUT/summary"
```

The repository ships the actual new captured states in `inputs/`. To regenerate them independently, run `"$CAP" -m retest_vllm.capture --snapshot "$SNAP" --output "$OUT/inputs"`. Compare the file digest and manifest before measuring. Each layer uses its own original checkpoint projection and expert weights. Production factory and functional entry points receive the same live or graph-padded tensor. Both logits and the 64-way softmax preserve the original rounding and unnormalized top-8 contract; held-out numerical mismatches are counted explicitly.

See each numbered experiment for its benchmark switches, source patches, frozen choices, raw paired trials, and comparisons.

The original-input replication replays only the earlier first greedy token. Its raw `step` parameter varies with group but the old loader always selects that first-step capture. For new inputs, step 0 is prefill and steps 1–4 are successive greedy decode forwards.

To avoid repeated Windows-to-WSL filesystem reads during the six numbered experiments, the measured runs staged only the three resident MLP weight sets into WSL shared memory. The helper requires a fresh destination. It copies matching model configuration/tokenizer files, reindexes the selected checkpoint tensors and checks each staged tensor's bytes against its original source. The 579 source digests are in [the staging manifest](inputs/weights.json). Use the original full checkpoint for greedy capture. The benchmark can load its layers from either location before timing.

```bash
"$CAP" -m retest_vllm.stage_weights --snapshot "$SNAP" --dest /dev/shm/phasemoe-retest-example --manifest "$OUT/weights.json"
python -c 'import json,sys; a,b=sys.argv[1:]; assert json.load(open(a)) == json.load(open(b))' retest_vllm/inputs/weights.json "$OUT/weights.json"
SNAP=/dev/shm/phasemoe-retest-example
```

## Checking the committed measurements

Run these CPU-only checks from the repository root. The archive verifier replays the saved round ordering, checks both clock arrays and hashes each compressed measurement file. A fresh output directory avoids overwriting the committed results.

```bash
python -m pytest -q retest_vllm
python -m retest_vllm.verify_archives --out "$OUT/results_manifest.json"
python -c 'import json,sys; a,b=sys.argv[1:]; assert json.load(open(a)) == json.load(open(b))' retest_vllm/results_manifest.json "$OUT/results_manifest.json"
```

For GPU reproduction, use the pinned runtime as the `python` executable in each numbered report. Check that `nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv` returns samples in the same WSL shell. The initial two-token run missed those sensors; its frozen real and overlap confirmations were repeated with the driver directory on PATH. The singleton runner's independent WSL sampler covers all development tile tuning and held-out real-input timings. Its early synthetic development screen has partial sensor coverage. The additional Windows sampling file preserves its interrupted final record.
