"""CPU audit of eligibility, input bytes, native route counts, coverage and paired samples."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from statistics import median

import numpy as np

from retest_vllm.route_controls import records as route_records
from retest_vllm.verify_archives import audit

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
SHAPES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 32, 64, 128)
METADATA = {"A", "A_shipped", "passthrough", "B", "F", "G", "G_native"}


@cache
def bf16(path, key):
    # A uint16 view is sufficient to hash a BF16 tensor, including its exact bit pattern.
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        entry = json.loads(f.read(n))[key]
    assert entry["dtype"] == "BF16"
    return np.memmap(
        path, "<u2", "r", offset=8 + n + entry["data_offsets"][0], shape=tuple(entry["shape"])
    )


def sample_hashes(row, fresh, external):
    kind, t, g, layer, step = (row[k] for k in ("kind", "live_t", "group", "layer", "step"))
    location = external if kind.startswith("external_") else fresh
    kind = kind.removeprefix("external_")
    if kind == "prior_decode":
        location = ROOT / "retest_vllm/inputs/states.safetensors"
        kind = "decode"
    if kind.startswith("old_"):
        location = ROOT / "router_generated_schedule/inputs/layer0.safetensors"
        kind = kind.removeprefix("old_")
        key = "prefill" if kind == "prefill" else "decode"
    else:
        if kind.startswith("shape"):
            kind = "decode" if t <= 8 else "prefill"
        key = f"l{layer}_s{step if kind == 'decode' else 0}"
    states = bf16(location, key)
    group = states[8 * g : 8 * g + 8]
    result = []
    for i in (0, 1):
        if kind == "mixed_decode":
            indices = [8 * (2 + (g - 2 + topic) % 5) + topic for topic in range(8)]
            x = np.roll(states[indices], i, axis=0)
        elif kind == "decode":
            x = np.roll(group.reshape(8, 2048), i, axis=0)[:t]
        elif t <= 8:
            x = group[i, -t:]
        else:
            candidates = np.roll(group, i, axis=0).reshape(-1, 2048)
            x = np.tile(candidates, (math.ceil(t / len(candidates)), 1))[:t]
        x = np.pad(x, ((0, row["executed_t"] - t), (0, 0)))
        result.append(hashlib.sha256(x.tobytes()).hexdigest())
    return result


def expected_rows(phase, sizes):
    groups = range(2, 7)
    if phase == "shapes":
        base = {("shape", 0, t, g, t) for t in SHAPES for g in groups}
        for t in SHAPES:
            pad = next((n for n in sizes if n >= t), t)
            if pad > t:
                base.add(("shape_padded", 0, t, 2, pad))
        return base
    if phase == "clock":
        return {("decode", 0, t, g, t) for t in (2, 8) for g in groups}
    prefix = "external_" if phase == "external" else ""
    base = {
        (prefix + k, layer, t, g, t)
        for k in ("decode", "prefill")
        for layer in (0, 8, 15)
        for t in (2, 8)
        for g in groups
    }
    if phase == "confirm":
        for k in ("old_decode", "old_mixed_decode", "old_prefill", "prior_decode"):
            base.update(
                (k, 0, t, g, t)
                for t in ((8,) if k == "old_mixed_decode" else (2, 8))
                for g in groups
            )
    return base


def trial_checks(row, counters, worst, failures):
    for label, records in row["checks"].items():
        arm = label.removeprefix("tuned_")
        assert len(records) == 2
        for i, check in enumerate(records):
            counters["arm_inputs"] += 1
            passed = check["replay_bitwise"] and (arm not in METADATA or check["bitwise"])
            counters["replay_bitwise"] += check["replay_bitwise"]
            counters["same_geometry_bitwise_tests"] += arm in METADATA
            counters["same_geometry_bitwise_fail"] += arm in METADATA and not check["bitwise"]
            for ref in ("native", "historical_staged", "fp32"):
                metric = check[ref]
                good = (
                    metric["finite"]
                    and metric["fraction_outside_element_tolerance"] == 0
                    and metric["relative_l2"] <= 0.01
                )
                assert good == metric["passed"]
                if metric["finite"]:
                    assert (metric["atol"], metric["rtol"], metric["relative_l2_limit"]) == (
                        0.02,
                        0.03,
                        0.01,
                    )
                    for key in ("max_abs", "relative_l2", "fraction_outside_element_tolerance"):
                        worst[ref + "_" + key] = max(worst[ref + "_" + key], metric[key])
                counters[ref + "_fail"] += not good
                passed &= good
            if "route_pass" in check:
                counters["custom_order_tests"] += 1
                good = check["exact_slots"] and check["prob_close"] and check["logits_close"]
                assert good == check["route_pass"]
                assert (check["mismatch_slots"] == 0) == check["exact_slots"]
                for field in ("exact_slots", "prob_close", "logits_close"):
                    counters[field + "_fail"] += not check[field]
                passed &= good
            if "exact_live_rows" in check:
                counters[label + "_descriptor_tests"] += 1
                for key in ("exact_live_rows", "exact_live_owners", "exact_padded"):
                    counters[label + "_" + key + "_different"] += not check[key]
            assert bool(passed) == check["passed"]
            if not passed:
                counters["failed_arm_inputs"] += 1
                failures.append(
                    dict(
                        arm=label,
                        input=i,
                        kind=row["kind"],
                        layer=row["layer"],
                        t=row["live_t"],
                        group=row["group"],
                        replay=check["replay_bitwise"],
                        native=check["native"]["passed"],
                        historical=check["historical_staged"]["passed"],
                        fp32=check["fp32"]["passed"],
                        slot_mismatches=check.get("mismatch_slots"),
                        probs=check.get("prob_close"),
                        logits=check.get("logits_close"),
                    )
                )


def frozen_pass(row, selected):
    candidate = "tuned_" + selected[str(row["executed_t"])]["winner"]
    checks = row["checks"]
    if not all(c["passed"] for c in checks[candidate]):
        return False
    samples = row["timing"]["samples_us"]
    for clock in ("event", "wall"):
        target = samples[candidate + "/graph"][clock]
        for name in ("A", "A_shipped", "tuned_A"):
            if all(c["passed"] for c in checks[name]):
                ratios = [
                    a / b for a, b in zip(samples[name + "/graph"][clock], target, strict=True)
                ]
                if median(ratios) < 1.05:
                    return False
    return True


def audited_matrices(data):
    expected = {
        (s, x["family"], x["case"], x["level"]): x["ids"]
        for s in range(5, 10)
        for x in route_records(s)
        if x["family"] != "overlap"
    }
    counts = Counter()
    failures = []
    for row in data["rows"]:
        key = tuple(row[k] for k in ("group", "kind", "case", "level"))
        assert expected.pop(key) == row["ids"], key
        loads = np.bincount(np.asarray(row["ids"]).ravel(), minlength=64).tolist()
        assert loads == row["occupancy"]["loads"], key
        counts["cases"] += 1
        counts["timed"] += row["timed_anchor"]
        assert ("timing" in row) == row["timed_anchor"]
        if row["timed_anchor"]:
            assert len(row["timing"]["orders"]) == 50
        for name, check in row["checks"].items():
            counts["arm_checks"] += 1
            counts["oracle_checks"] += "fp32" in check
            counts["custom_route_checks"] += "route_pass" in check
            if not check["passed"]:
                failures.append(
                    dict(
                        group=row["group"],
                        case=row["case"],
                        level=row["level"],
                        arm=name,
                        check=check,
                    )
                )
    assert not expected and counts["cases"] == 315 and counts["timed"] == 70
    return dict(counts=counts, failures=failures)


def evaluate(phase, src, fresh, external):
    with gzip.open(src, "rt") as f:
        data = json.load(f)
    assert data["status"] == "complete"
    blocks, rounds, calls = audit(data)
    if phase == "matrices":
        return dict(
            timing=dict(blocks=blocks, rounds=rounds, calls=calls), **audited_matrices(data)
        )
    counters, worst = defaultdict(Counter), defaultdict(Counter)
    failures, observed, row_ids = [], set(), {}
    selected = json.loads((src.parent / "selected.json").read_text())
    decision_groups = defaultdict(list)
    census = {}
    for row in data.get("route_census", []):
        key = tuple(row[x] for x in ("layer", "group", "step", "live_t"))
        assert key not in census
        census[key] = row["ids"]
    if phase in {"external", "confirm"}:
        assert set(census) == {
            (layer, g, s, t)
            for layer in (0, 8, 15)
            for g in range(2, 7)
            for s in range(1, 5)
            for t in (2, 8)
        }
    for row in data["rows"]:
        kind, layer, t, g, n = (row[x] for x in ("kind", "layer", "live_t", "group", "executed_t"))
        key = (kind, layer, t, g, n)
        assert key not in observed
        observed.add(key)
        count = counters[kind]
        count["cases"] += 1
        assert row["step"] == 1 + (g - 2) % 4
        assert row["x_sha"] == sample_hashes(row, fresh, external), key
        count["different_input_pairs"] += len(set(row["x_sha"])) == 2
        ids = row["ids"]
        assert len(ids) == n and all(
            len(set(v)) == len(v) == 8 and min(v) >= 0 and max(v) < 64 for v in ids
        )
        row_ids[key] = ids
        if kind in ("decode", "external_decode") and census:
            assert ids == census[layer, g, row["step"], t]
        hist = np.bincount(np.asarray(ids[:t]).ravel(), minlength=64)
        occ = row["occupancy"]
        assert hist.tolist() == occ["loads"] and np.count_nonzero(hist) == occ["active"]
        assert int((hist == 1).sum()) == occ["singletons"]
        bm = row["config"]["BLOCK_SIZE_M"]
        tiles = int(np.ceil(hist / bm).sum())
        assert tiles == occ["tiles"] and math.isclose(
            1 - 8 * t / (tiles * bm), occ["pad_fraction"], abs_tol=1e-12
        )
        expected = {name + "/" + mode for name in row["checks"] for mode in ("eager", "graph")}
        assert set(row["timing"]["samples_us"]) == expected and len(row["timing"]["orders"]) == 50
        trial_checks(row, count, worst[kind], failures)
        if phase != "shapes":
            family = f"{kind}/layer{layer}/T{t}"
            groups = decision_groups[family]
            if frozen_pass(row, selected):
                groups.append(g)
        if kind == "shape_padded":
            assert set(row["live_prefix"]) == {"A", "G_native"}
            for arm, states in row["live_prefix"].items():
                assert len(states) == 2
                for item in states:
                    err = item["live_output"]
                    comparable = (
                        err["finite"]
                        and err["fraction_outside_element_tolerance"] == 0
                        and err["relative_l2"] <= 0.01
                    )
                    assert comparable == err["passed"]
                    matched = (
                        comparable and item["ordered_slots_exact"] and item["probability_close"]
                    )
                    assert matched == item["passed"]
                    count[arm + "_live_prefix_checks"] += 1
                    count[arm + "_live_prefix_passed"] += matched
                    count[arm + "_live_prefix_bitwise"] += item["bitwise_output"]
                    count[arm + "_all_padded_rows_zero"] += item["max_padded_output"] == 0.0
                    for field in ("logits_max_abs", "probability_max_abs", "max_padded_output"):
                        worst[kind][arm + "_" + field] = max(
                            worst[kind][arm + "_" + field], item[field]
                        )
    assert observed == expected_rows(phase, data["serving_capture_sizes"])
    for key, ids in row_ids.items():
        kind, layer, t, g, n = key
        if kind == "shape_padded":
            counters[kind]["first_input_live_route_prefix_matches"] += (
                ids[:t] == row_ids["shape", layer, t, g, t]
            )
    return dict(
        timing=dict(blocks=blocks, rounds=rounds, calls=calls),
        census=len(census),
        counts=counters,
        worst=worst,
        failures=failures,
        passing_groups_by_frozen_family=decision_groups,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=HERE / "results/raw")
    p.add_argument("--fresh", type=Path, default=HERE / "baseline/inputs/states.safetensors")
    p.add_argument("--external", type=Path, default=HERE / "baseline/external/states.safetensors")
    p.add_argument(
        "--phases",
        nargs="+",
        choices=("confirm", "shapes", "external", "clock", "matrices"),
        default=["confirm", "shapes", "external"],
    )
    a = p.parse_args()
    summary = {
        phase: evaluate(phase, a.raw / (phase + ".json.gz"), a.fresh, a.external)
        for phase in a.phases
    }
    print(json.dumps(summary, indent=2))
