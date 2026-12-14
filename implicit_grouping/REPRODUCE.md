# Local reproduction

Run from the repository root with an idle RTX 4060 Laptop GPU and the [Phase 1 pinned interpreter and wheel](../vllm_main_integration/environment/README.md). Use an unchanged checkout at `349acd674cd14ca3e41774ebf9e6b134bb35bd07` for `STOCK`. Set `WHL` to the cached official wheel, `RT` to the absolute path to the environment's Python, and `BANK` to the [verified OLMoE snapshot or staged layers](../vllm_main_integration/REPRODUCE.md). Ensure `nvcc`, `git` and `nvidia-smi` are on PATH. Keep the local timezone the same for acquisition and clock reduction. The saved run used WSL and America/New_York. The repository contains all three input cohorts. The GPU measurements use one single-rank factory at a time.

```bash
set -euo pipefail
unset PYTHONPATH PHASEMOE_TILES_JSON
export RT BANK
export OUT="$PWD/runs/implicit-$(date +%s)"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 VLLM_LOGGING_LEVEL=ERROR
mkdir -p "$OUT/raw"
"$RT" vllm_main_integration/environment/verify.py --checkout "$STOCK" --wheel "$WHL" --out "$OUT/runtime.json"
bench() {
    "$RT" -u -m implicit_grouping.benchmarks.run "$@" --snapshot "$BANK" --out "$OUT"
}
probe() {
    "$RT" -u -m implicit_grouping.benchmarks.secondary "$@" --snapshot "$BANK" --out "$OUT"
}
profile() {
    "$RT" -m implicit_grouping.benchmarks.profile --e "$1" --t "$2" --snapshot "$BANK" --out "$OUT"
}

profile 64 2
bench train_real
bench real
bench overlap
for e in 64 128 256; do bench screen --e "$e" --rounds 9; done
for e in 128 256 64; do bench train --e "$e" --train-rounds 15; done
for e in 64 128 256; do
    "$RT" -m implicit_grouping.benchmarks.ownership --e "$e" --tokens 2 4 8 --out "$OUT/ownership_e$e.json"
done
for e in 64 128 256; do bench confirm --e "$e"; done
for e in 64 128 256; do bench neighbors --e "$e"; done
"$RT" -m implicit_grouping.benchmarks.ownership --e 128 --tokens 2 4 --warp --out "$OUT/ownership_warp.json"
"$RT" -m implicit_grouping.patches.check --out "$OUT/patch_checks.json"
probe matched
probe warp4
probe router
for e in 64 128 256; do probe uniform --e "$e"; done
profile 128 4
profile 256 8
bash implicit_grouping/benchmarks/repeat.sh
"$RT" -m implicit_grouping.patches.boundary --snapshot "$BANK" --out "$OUT/boundary_checks.json"
"$RT" -u -m implicit_grouping.patches.measure --snapshot "$BANK" --out "$OUT"
"$RT" -u -m implicit_grouping.benchmarks.wall_probe --root "$OUT" --acquire
```

Use a fresh output directory for a new run. Retain failed archives separately. The secondary probes always use the first period's common 16 × 64 × 64 tile, even when a new search chooses different winners. In those probes the `tuned_*` labels denote this common tile. The repeat trains anew and reuses the original cases and order. The final two commands apply the dispatch diff to temporary wheel overlays, check the source digests and time both predicates. They leave the installed wheel untouched. Laptop power is sampled without locking clocks.

## Rebuild summaries from the archived data

Use Python 3.12 with NumPy and Matplotlib. Set `OUT=implicit_grouping/results` to check the published run, or keep the new output path from above.

```bash
python -m implicit_grouping.benchmarks.audit --root "$OUT"
python -m implicit_grouping.benchmarks.reduce --root "$OUT" real overlap screen_e64 screen_e128 screen_e256 \
    confirm_e64 confirm_e128 confirm_e256 neighbors_e64 neighbors_e128 neighbors_e256 \
    matched warp4 router uniform_e64 uniform_e128 uniform_e256
python -m implicit_grouping.benchmarks.plots --root "$OUT"
python -m implicit_grouping.benchmarks.audit --root "$OUT/repeat"
python -m implicit_grouping.benchmarks.reduce --root "$OUT/repeat" real confirm_e64 confirm_e128 confirm_e256
python -m implicit_grouping.benchmarks.compare_periods --root "$OUT"
python -m implicit_grouping.benchmarks.audit --root "$OUT/boundary"
python -m implicit_grouping.patches.reduce --root "$OUT"
python -m implicit_grouping.benchmarks.evidence --root "$OUT"
python -m implicit_grouping.benchmarks.wall_probe --root "$OUT"
python -m pytest -q implicit_grouping/test_analysis.py
```

In `boundary/mix.csv`, the `shipped` policy compares unmodified and changed dispatch using the default tile. `best_native` picks the lowest upstream case median among shipped and previously frozen automatic configurations for each clock, then uses that same tile in the patched graph. Its disjoint and shared subsets use the measured duplicate count, including any uniform cases with zero overlap.

`policies.csv` combines the two Phase 1 prompt cohorts and gives separate rows for disjoint and shared routes. It selects each arm's independently tuned timing where available. The nine-shape row includes six additional shapes with transferred tiles. In `clock_check.csv`, negative differences flag event times longer than the enclosing host interval. Keep the two measurements separate. The CPU tests use pytest.

The separate `wall_only` archive reuses the 30 original T8 confirmation cases and frozen choices. Each randomized round interleaves the five methods with one and three replays before stream synchronization. Times in both modes are per replay. The three-replay measurement amortizes synchronization, so only the single-replay mode represents isolated latency. Its reducer checks the recorded inputs, gates, permutations and sample counts without expecting CUDA events.

`pairs.csv` has one row per case and clock. Columns named after methods give median microseconds. In `*_over_owner` and `*_minus_owner`, unprefixed fixed configurations compare with the fixed owner, and tuned arms and the best upstream control compare with the tuned owner. In `families.csv` speedups and savings are medians of within-round ratios and differences, then medians across groups. In `mix.csv` each case contributes its own median latency equally. The `vs_*` columns divide the summed best unchanged latency by summed method latency. The free diagnostic supplies precomputed *grouped* descriptors on every shape. Its schedule is refreshed outside timing when inputs change.
