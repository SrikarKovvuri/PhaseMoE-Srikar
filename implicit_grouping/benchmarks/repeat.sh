#!/usr/bin/env bash
# Re-evaluate the same inputs and search space in a separate operating period.
# Run from the PhaseMoE checkout with RT, BANK and OUT set as in the report.
set -euo pipefail
: "${RT:?Set the pinned vLLM Python interpreter}"
: "${BANK:?Set the OLMoE snapshot path}"
: "${OUT:?Set the Phase 1.5 results directory}"
repeat="$OUT/repeat"
mkdir -p "$repeat/raw"
bench() {
    "$RT" -u -m implicit_grouping.benchmarks.run "$@" --snapshot "$BANK" --out "$repeat"
}
bench train_real
bench real
for e in 64 128 256; do
    bench train --e "$e" --train-rounds 15
    bench confirm --e "$e"
done
"$RT" -m implicit_grouping.benchmarks.reduce --root "$repeat" real confirm_e64 confirm_e128 confirm_e256
"$RT" -m implicit_grouping.benchmarks.audit --root "$repeat"
"$RT" -m implicit_grouping.benchmarks.compare_periods --root "$OUT"
